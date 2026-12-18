#!/usr/bin/env python3
"""FIORA-PosNeg v2 (Fold 0): Augmented with 100% NIST-Free ExtLib-Mega-Clean (Strictly 0%-Leak).

Imports exact FioraPosNegModel, featurizer, loss, and evaluation from train_fiora_posneg.py
for 100% drop-in fp16 checkpoint compatibility (24.4 MB, 0 extra Kaggle inference latency).

Strict 0%-Leak Filter (NON-NEGOTIABLE):
  Excludes EVERY molecule whose canon_ik14 OR raw ik14 appears in ANY Fold-0 / val set:
    1. packed_spectra/unique_canon_mols.parquet: fold == 0 OR is_enveda_np == True
    2. identity-disjoint-folds/structures.parquet: fold_identity == 0 (raw + mapped canon_ik14)
    3. data_cache_fold0.pkl: all true_ik14 in vg_neg, vg_na, vg_pos, vg_enveda_np
    4. oof_clean_8fam_v10_fold0.parquet: all true_ik14
  Asserts len(train_ik14 & val_ik14) == 0 before training starts.
"""
from __future__ import annotations

import argparse
import collections
import copy
import datetime
import gc
import json
import math
import multiprocessing as mp
import os
import pickle
import random
import re
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, IterableDataset

warnings.filterwarnings("ignore")

sys.path.insert(0, "/workspace/casmi26/src/models")
import train_fiora_posneg as _fp1
import train_iceberg_posneg as _ti

SEED = 20261208
ROOT = Path("/workspace/casmi26")
CACHE_F0 = ROOT / "checkpoints" / "glacier_posneg" / "fold0" / "data_cache_fold0.pkl"
V1_CKPT_F0 = ROOT / "checkpoints" / "fiora_posneg" / "fold0" / "fiora_posneg_fold0_fp16.pt"
EXTLIB_P = ROOT / "external" / "extlib_mega" / "extlib_mega_clean.parquet"
UNIQ_CANON_P = ROOT / "data" / "packed_spectra" / "unique_canon_mols.parquet"
UNIQ_MOLS_CANON_P = ROOT / "data" / "unique_mols_canon.parquet"
TRAIN_META_CANON_P = ROOT / "data" / "train_meta_canon.parquet"
STRUCTURES_P = ROOT / "external" / "kaggle_assets" / "identity-disjoint-folds" / "structures.parquet"
NP_TABLE_P = ROOT / "external" / "kaggle_assets" / "dmitriigluzdov_casmi26-natural-product-knowledge-table" / "natural_products.parquet"
VAL_ENVEDA_GT_P = ROOT / "data" / "cv_benchmark" / "val_enveda_np_gt.parquet"
OOF_CLEAN_P = ROOT / "checkpoints" / "meta_ranker" / "oof_clean_8fam_v10_fold0.parquet"
OUT_DIR_DEFAULT = ROOT / "checkpoints" / "fiora_posneg_v2" / "fold0"

RARE_NEG_ADDUCTS = {"[M+CHO2]-", "[M+Cl]-", "[M-H2O-H]-", "[M+C2H4O2-H]-"}
RARE_POS_ADDUCTS = {"[M+NH4]+", "[M-H2O+H]+", "[M-H4O2+H]+"}

CE_BIN_TO_EV = {0: 15.0, 1: 25.0, 2: 40.0, 3: 60.0}
VALID_ATOMS = {1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 34, 35, 53}

SIZE_BIN_EDGES = (20, 28, 36, 48, 100)
SIZE_BIN_PROBS_V2 = (0.16, 0.28, 0.26, 0.19, 0.11)


def _worker_canon_smiles(chunk: list[tuple[str, str, int]]) -> list[tuple[str, str | None, str | None, int]]:
    """Validate & canonicalize unique ExtLib SMILES in parallel (returns canon_ik14, csmi, raw_ik14, nh)."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    out = []
    for cik, smi, max_ha in chunk:
        try:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                out.append((cik, None, None, 0))
                continue
            ok = True
            for atom in mol.GetAtoms():
                if atom.GetAtomicNum() not in VALID_ATOMS:
                    ok = False
                    break
            if not ok:
                out.append((cik, None, None, 0))
                continue
            mol = Chem.RemoveHs(mol)
            nh = int(mol.GetNumAtoms())
            if nh < 6 or nh > max_ha:
                out.append((cik, None, None, nh))
                continue
            csmi = Chem.MolToSmiles(mol)
            raw_ik = Chem.MolToInchiKey(mol)[:14]
            out.append((cik, csmi, raw_ik, nh))
        except Exception:
            out.append((cik, None, None, 0))
    return out


def _clean_peaks(mzs: Any, ints: Any, prec: float, max_peaks: int = 128) -> np.ndarray | None:
    mz = np.asarray(mzs, dtype=np.float64)
    it = np.asarray(ints, dtype=np.float64)
    if mz.size < 3 or mz.size != it.size:
        return None
    m = np.isfinite(mz) & np.isfinite(it) & (mz >= 40.0) & (mz <= prec + 2.0) & (it > 0.0)
    if not np.any(m):
        return None
    mz, it = mz[m], it[m]
    mx = float(it.max())
    if mx <= 0.0:
        return None
    it = it / mx
    keep = it >= 0.002
    mz, it = mz[keep], it[keep]
    if mz.size < 3:
        return None
    if mz.size > max_peaks:
        idx = np.argpartition(-it, max_peaks - 1)[:max_peaks]
        mz, it = mz[idx], it[idx]
    o = np.argsort(mz, kind="mergesort")
    return np.stack([mz[o], it[o]], axis=-1).astype(np.float32)


def _map_instr(inst_s: Any) -> str:
    s = str(inst_s or "").lower()
    if any(k in s for k in ("orbitrap", "ft", "qft", "exactive", "lumos", "exploris")):
        return "Orbitrap"
    return "QTOF"


def build_strict_val_exclusion_set(dc: dict[str, Any], val_fold: int = 0) -> tuple[set[str], dict[str, int]]:
    """Build complete union of ALL held-out canon_ik14 and raw ik14 across Fold-k & 100% of val_enveda_np."""
    uc = pd.read_parquet(UNIQ_CANON_P, columns=["canon_ik14", "fold", "is_enveda_np"])
    excl_packed_fk = set(uc.loc[(uc["fold"] == val_fold) | (uc["is_enveda_np"]), "canon_ik14"].astype(str))

    st = pd.read_parquet(STRUCTURES_P, columns=["inchikey14", "fold_identity"])
    excl_gluz_raw_fk = set(st.loc[st["fold_identity"] == val_fold, "inchikey14"].astype(str).str[:14])

    umc = pd.read_parquet(UNIQ_MOLS_CANON_P, columns=["orig_inchikey14", "canon_ik14"])
    excl_gluz_canon_fk = set(
        umc.loc[umc["orig_inchikey14"].astype(str).str[:14].isin(excl_gluz_raw_fk), "canon_ik14"].astype(str)
    )
    tmc = pd.read_parquet(TRAIN_META_CANON_P, columns=["inchikey14", "canon_ik14"]).drop_duplicates()
    excl_gluz_canon_fk |= set(
        tmc.loc[tmc["inchikey14"].astype(str).str[:14].isin(excl_gluz_raw_fk), "canon_ik14"].astype(str)
    )

    dc_val_iks: set[str] = set()
    for k in ("vg_neg", "vg_na", "vg_pos", "vg_enveda_np"):
        for gid, _, recs, cands in dc[k]:
            dc_val_iks.add(str(cands[0][0])[:14])
            if k != "vg_enveda_np":
                dc_val_iks.add(str(gid)[:14])
    if VAL_ENVEDA_GT_P.exists():
        enp_gt = pd.read_parquet(VAL_ENVEDA_GT_P, columns=["canon_ik14"])
        dc_val_iks |= set(enp_gt["canon_ik14"].astype(str).str[:14])
    if val_fold == 0 and OOF_CLEAN_P.exists():
        df_c = pd.read_parquet(OOF_CLEAN_P, columns=["true_ik14"])
        dc_val_iks |= set(df_c["true_ik14"].astype(str))

    # Map dc_val_iks through umc/tmc as well (both directions)
    dc_val_extra = set(
        tmc.loc[tmc["inchikey14"].astype(str).str[:14].isin(dc_val_iks), "canon_ik14"].astype(str)
    ) | set(
        tmc.loc[tmc["canon_ik14"].astype(str).isin(dc_val_iks), "inchikey14"].astype(str).str[:14]
    ) | set(
        umc.loc[umc["orig_inchikey14"].astype(str).str[:14].isin(dc_val_iks), "canon_ik14"].astype(str)
    ) | set(
        umc.loc[umc["canon_ik14"].astype(str).isin(dc_val_iks), "orig_inchikey14"].astype(str).str[:14]
    )

    all_excl = excl_packed_fk | excl_gluz_raw_fk | excl_gluz_canon_fk | dc_val_iks | dc_val_extra
    stats = {
        "val_fold": int(val_fold),
        "packed_fk_and_enp": len(excl_packed_fk),
        "gluz_raw_fk": len(excl_gluz_raw_fk),
        "gluz_canon_fk": len(excl_gluz_canon_fk),
        "dc_val_iks": len(dc_val_iks),
        "union_total": len(all_excl),
    }
    return all_excl, stats


def build_clean_extlib_records(
    dc: dict[str, Any],
    val_fold: int = 0,
    max_ha: int = 84,
    cap_neg: int = 6,
    cap_na: int = 6,
    cap_pos: int = 4,
    n_workers: int = 24,
) -> tuple[list[tuple], dict[str, list[tuple[str, str]]], dict[str, Any]]:
    """Load, strictly 0%-leak filter, diversify, and format ExtLib-Mega-Clean for FIORA-PosNeg v2."""
    t0 = time.time()
    all_excl, excl_stats = build_strict_val_exclusion_set(dc, val_fold=val_fold)
    np_keys = set(pd.read_parquet(NP_TABLE_P, columns=["ik14"])["ik14"].astype(str).str[:14])

    ext = pd.read_parquet(
        EXTLIB_P,
        columns=[
            "canon_ik14", "canon_smiles", "formula", "exact_mass", "theo_precursor_mz",
            "precursor_mz", "adduct", "polarity", "ce_bin", "source_bundle", "instrument",
            "in_train_ik14", "ms2_mzs", "ms2_intensities",
        ],
    )
    n_raw = len(ext)
    n_uniq_raw = int(ext["canon_ik14"].nunique())

    # 1. STRICT 0%-LEAK FILTER on canon_ik14
    cik_s = ext["canon_ik14"].astype(str)
    leaked_mask = cik_s.isin(all_excl)
    n_leaked_rows = int(leaked_mask.sum())
    n_leaked_mols = int(cik_s[leaked_mask].nunique())
    ext = ext.loc[~leaked_mask].copy()

    # 2. Supported FIORA adducts
    ext["ad_norm"] = ext["adduct"].astype(str).str.strip().map(lambda a: _fp1.ADDUCT_ALIAS.get(a, a))
    ext = ext[ext["ad_norm"].isin(_fp1.ADDUCT_TO_ID)].copy()
    ext["instr_tok"] = ext["instrument"].map(_map_instr)

    # 3. Parallel RDKit validation + raw_ik14 double-check (catches ANY tautomer/stereo alias!)
    uniq_df = ext.drop_duplicates("canon_ik14")[["canon_ik14", "canon_smiles", "formula"]].reset_index(drop=True)
    items = [(str(r.canon_ik14), str(r.canon_smiles), max_ha) for r in uniq_df.itertuples(index=False)]
    chunk_sz = max(512, len(items) // max(1, n_workers * 4))
    chunks = [items[i : i + chunk_sz] for i in range(0, len(items), chunk_sz)]
    valid_map: dict[str, tuple[str, str, bool]] = {}  # canon_ik14 -> (csmi, form, is_np)
    n_raw_ik_leaks = 0
    form_lookup = dict(zip(uniq_df["canon_ik14"].astype(str), uniq_df["formula"].astype(str)))

    ctx = mp.get_context("fork")
    with ctx.Pool(processes=n_workers) as pool:
        for part in pool.imap_unordered(_worker_canon_smiles, chunks, chunksize=1):
            for cik, csmi, raw_ik, nh in part:
                if csmi is None or raw_ik is None:
                    continue
                if raw_ik in all_excl or cik in all_excl:
                    n_raw_ik_leaks += 1
                    continue
                is_np = (cik in np_keys) or (raw_ik in np_keys)
                valid_map[cik] = (csmi, form_lookup[cik], is_np)

    ext = ext[ext["canon_ik14"].astype(str).isin(valid_map)].copy().reset_index(drop=True)

    # 4. Diverse per-molecule capping by adduct group (neg / na_k / pos) maximizing (adduct, ce_bin, instr)
    is_neg = ext["ad_norm"].isin(_fp1.NEG_ADDUCTS)
    is_na = ext["ad_norm"].isin(_fp1.NA_ADDUCTS)
    is_pos = (~is_neg) & (~is_na)

    def _diverse_cap(sub: pd.DataFrame, cap: int) -> list[int]:
        if len(sub) == 0:
            return []
        # Sort deterministically preferring known CE (ce_bin >= 0), QTOF diversity, distinct source_bundle
        sub_s = sub.assign(
            _has_ce=(sub["ce_bin"] >= 0).astype(np.int8),
            _is_qtof=(sub["instr_tok"] == "QTOF").astype(np.int8),
        ).sort_values(["canon_ik14", "_has_ce", "_is_qtof"], ascending=[True, False, False])
        # Prioritize distinct (canon_ik14, ad_norm, ce_bin, instr_tok, source_bundle), then fill up to cap
        is_first = ~sub_s.duplicated(["canon_ik14", "ad_norm", "ce_bin", "instr_tok", "source_bundle"])
        sub_s = sub_s.assign(_prio=is_first.astype(np.int8)).sort_values(
            ["canon_ik14", "_prio", "_has_ce", "_is_qtof"], ascending=[True, False, False, False]
        )
        return sub_s.groupby("canon_ik14", sort=False).head(cap).index.tolist()

    sel_idx = sorted(set(
        _diverse_cap(ext.loc[is_neg], cap_neg)
        + _diverse_cap(ext.loc[is_na], cap_na)
        + _diverse_cap(ext.loc[is_pos], cap_pos)
    ))
    ext = ext.loc[sel_idx].reset_index(drop=True)

    # 5. Convert to exact FIORA train_records tuple format:
    #    (ik, csmi, form, ad, ce_float, instr, peaks, bucket, weight)
    #    Use negative ce_float (-1.0) sentinel when ce_bin == -1 so dataset can sample timsTOF-like CE diversity!
    ext_records: list[tuple] = []
    ext_isomers: dict[str, dict[str, str]] = collections.defaultdict(dict)
    ext_ik_set: set[str] = set()
    bucket_counts = collections.Counter()
    pol_counts = collections.Counter()

    for r in ext.itertuples(index=False):
        cik = str(r.canon_ik14)
        csmi, form, is_np = valid_map[cik]
        ad = str(r.ad_norm)
        prec = float(r.theo_precursor_mz) if (r.theo_precursor_mz is not None and math.isfinite(float(r.theo_precursor_mz)) and float(r.theo_precursor_mz) > 50.0) else float(r.precursor_mz)
        if not math.isfinite(prec) or prec <= 50.0:
            continue
        peaks = _clean_peaks(r.ms2_mzs, r.ms2_intensities, prec, max_peaks=128)
        if peaks is None:
            continue
        ce_b = int(r.ce_bin)
        ce_val = CE_BIN_TO_EV.get(ce_b, -1.0)  # -1.0 => sample {20, 30, 40, 50} dynamically in dataset!
        instr = str(r.instr_tok)
        novel_mult = 1.25 if (not bool(r.in_train_ik14)) else 1.0

        if ad in _fp1.NEG_ADDUCTS:
            bucket = 0 if is_np else 1
            base_w = 1.65 if ad in RARE_NEG_ADDUCTS else 1.15
            w = base_w * novel_mult
            pol_counts["neg"] += 1
        elif ad in _fp1.NA_ADDUCTS:
            bucket = 2
            base_w = 1.65 if ad == "[M+K]+" else 1.05
            w = base_w * novel_mult
            pol_counts["na_k"] += 1
        else:
            bucket = 4 if is_np else 5
            base_w = 1.25 if ad in RARE_POS_ADDUCTS else 0.85
            w = base_w * novel_mult
            pol_counts["pos"] += 1

        ext_records.append((cik, csmi, form, ad, float(ce_val), instr, peaks, bucket, float(w)))
        ext_ik_set.add(cik)
        ext_isomers[form][cik] = csmi
        bucket_counts[bucket] += 1

    # HARD ZERO-LEAK ASSERTION (NON-NEGOTIABLE)
    overlap_after = ext_ik_set & all_excl
    assert len(overlap_after) == 0, f"CRITICAL LEAK DETECTED: {len(overlap_after)} overlapping canon_ik14!"

    # Also verify core dc train_records have 0 overlap with dc validation
    core_ik_set = {str(r[0]) for r in dc["train_records"]}
    dc_val_only = set()
    for k in ("vg_neg", "vg_na", "vg_pos", "vg_enveda_np"):
        for gid, _, _, cands in dc[k]:
            dc_val_only.add(str(cands[0][0])[:14])
    assert len(core_ik_set & dc_val_only) == 0, f"Core train leak: {len(core_ik_set & dc_val_only)}"

    stats = {
        "extlib_raw_rows": n_raw,
        "extlib_raw_uniq_ik14": n_uniq_raw,
        "excluded_val_union_ik14": excl_stats,
        "leaked_rows_removed": n_leaked_rows,
        "leaked_uniq_ik14_removed": n_leaked_mols,
        "extra_raw_ik14_leaks_removed": n_raw_ik_leaks,
        "clean_extlib_records_added": len(ext_records),
        "clean_extlib_uniq_ik14_added": len(ext_ik_set),
        "clean_extlib_pol_counts": dict(pol_counts),
        "clean_extlib_bucket_counts": {str(k): int(v) for k, v in sorted(bucket_counts.items())},
        "verified_train_val_ik14_overlap": len(overlap_after),
        "build_s": round(time.time() - t0, 1),
    }
    ext_iso_lists = {f: list(d.items()) for f, d in ext_isomers.items()}
    return ext_records, ext_iso_lists, stats


class FioraV2ContrastiveDataset(IterableDataset):
    """DDP-synchronized size-bucketed dataset with timsTOF-like CE diversity & hard isomer decoys."""

    def __init__(
        self,
        train_records,
        idx_by_bucket,
        cdf_by_bucket,
        train_isomers,
        bucket_probs: list[float],
        batch_queries: int = 20,
        n_decoys: int = 5,
        steps_per_rank: int = 450,
        rank: int = 0,
        base_seed: int = SEED,
        ce_jitter_prob: float = 0.40,
    ):
        super().__init__()
        self.train_records = train_records
        self.idx_by_bucket = idx_by_bucket
        self.cdf_by_bucket = cdf_by_bucket
        self.train_isomers = train_isomers
        self.batch_queries = batch_queries
        self.n_decoys = n_decoys
        self.steps_per_rank = steps_per_rank
        self.rank = rank
        self.base_seed = base_seed
        self.ce_jitter_prob = ce_jitter_prob
        self.epoch = 1
        self._iter_calls = 0

        self.avail_buckets = [b for b in range(6) if len(idx_by_bucket[b]) > 0 and bucket_probs[b] > 0.0]
        raw_p = np.asarray([bucket_probs[b] for b in self.avail_buckets], dtype=np.float64)
        self.bucket_cdf = np.cumsum(raw_p / raw_p.sum())

        self.idx_by_bs: dict[tuple[int, int], list[int]] = {}
        self.cdf_by_bs: dict[tuple[int, int], np.ndarray] = {}
        form_sb: dict[str, int] = {}
        tmp_i: dict[tuple[int, int], list[int]] = collections.defaultdict(list)
        tmp_w: dict[tuple[int, int], list[float]] = collections.defaultdict(list)
        for ri, rec in enumerate(train_records):
            form = rec[2]
            sb = form_sb.get(form)
            if sb is None:
                sb = _fp1._size_bin_of(_fp1._heavy_atoms_from_formula(form))
                form_sb[form] = sb
            b = rec[7]
            tmp_i[(b, sb)].append(ri)
            tmp_w[(b, sb)].append(rec[8])
        for key, idxs in tmp_i.items():
            self.idx_by_bs[key] = idxs
            wa = np.asarray(tmp_w[key], dtype=np.float64)
            wa = wa / wa.sum()
            self.cdf_by_bs[key] = np.cumsum(wa)

    def set_epoch(self, ep: int):
        self.epoch = ep

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        wid, nw = (wi.id, wi.num_workers) if wi is not None else (0, 1)
        torch.set_num_threads(1)
        self._iter_calls += 1
        ep_cur = self._iter_calls

        sched_rng = np.random.default_rng(self.base_seed + ep_cur * 7919)
        sb_p = np.asarray(SIZE_BIN_PROBS_V2, dtype=np.float64)
        sb_p = sb_p / sb_p.sum()
        step_size_bins = sched_rng.choice(len(SIZE_BIN_EDGES), size=self.steps_per_rank, p=sb_p)
        my_steps = list(range(wid, self.steps_per_rank, nw))

        seed_w = self.base_seed + ep_cur * 100003 + self.rank * 1009 + wid * 37
        py_rng = random.Random(seed_w)
        np_rng = np.random.default_rng(seed_w)
        unk_ce_choices = (20.0, 30.0, 30.0, 40.0, 50.0)

        for st in my_steps:
            sb = int(step_size_bins[st])
            target_bq = max(10, (self.batch_queries * 2) // 3) if sb == 4 else self.batch_queries
            q_items, d_items, q_peaks, d_counts = [], [], [], []
            attempts = 0
            while len(q_items) < target_bq and attempts < target_bq * 8:
                attempts += 1
                b = self.avail_buckets[min(int(np.searchsorted(self.bucket_cdf, float(np_rng.random()))), len(self.avail_buckets) - 1)]
                bs_idxs = self.idx_by_bs.get((b, sb))
                if bs_idxs:
                    bs_cdf = self.cdf_by_bs[(b, sb)]
                    r_pos = min(int(np.searchsorted(bs_cdf, float(np_rng.random()))), len(bs_idxs) - 1)
                    rec = self.train_records[bs_idxs[r_pos]]
                else:
                    cdf = self.cdf_by_bucket[b]
                    r_pos = min(int(np.searchsorted(cdf, float(np_rng.random()))), len(cdf) - 1)
                    rec = self.train_records[self.idx_by_bucket[b][r_pos]]

                ik, csmi, form, ad_raw, ce, instr, peaks = rec[:7]
                nad = _fp1.norm_adduct(ad_raw)
                aid = _fp1.ADDUCT_TO_ID[nad]
                iid = _fp1.INST_TO_ID.get(instr, 0)
                ce_f = float(ce)
                if ce_f < 0.0:
                    ce_f = unk_ce_choices[int(np_rng.integers(0, len(unk_ce_choices)))]
                elif self.ce_jitter_prob > 0.0 and float(np_rng.random()) < self.ce_jitter_prob:
                    ce_f = float(np.clip(ce_f + float(np_rng.uniform(-5.0, 5.0)), 5.0, 100.0))

                try:
                    q_mf = _fp1.featurize_fiora_mol(csmi)
                except Exception:
                    continue
                if q_mf["n_atoms"] < 3:
                    continue

                decs = []
                iso_list = self.train_isomers.get(form)
                if iso_list and len(iso_list) > 1:
                    k_samp = min(len(iso_list), self.n_decoys + 4)
                    for dk, ds in py_rng.sample(iso_list, k_samp):
                        if dk == ik or ds == csmi:
                            continue
                        try:
                            d_mf = _fp1.featurize_fiora_mol(ds)
                            if d_mf["n_atoms"] >= 3:
                                decs.append((d_mf, aid, iid, ce_f))
                        except Exception:
                            continue
                        if len(decs) >= self.n_decoys:
                            break

                q_items.append((q_mf, aid, iid, ce_f))
                q_peaks.append(peaks)
                d_items.extend(decs)
                d_counts.append(len(decs))

            combined = _fp1.collate_fiora_items(q_items + d_items)
            max_p = max(len(p) for p in q_peaks)
            targ = np.zeros((len(q_peaks), max_p, 2), dtype=np.float32)
            for i, p in enumerate(q_peaks):
                targ[i, : len(p), :] = p
            yield {
                "batch": combined,
                "targ": torch.from_numpy(targ),
                "n_q": len(q_items),
                "d_counts": d_counts,
            }


def parse_args():
    p = argparse.ArgumentParser(description="Train FIORA-PosNeg v2 Fold k (ExtLib-Mega-Clean 0%-Leak Augmented)")
    p.add_argument("--val-fold", type=int, default=0)
    p.add_argument("--out-dir", type=str, default="")
    p.add_argument("--warm-start", type=str, default="")
    p.add_argument("--cache-path", type=str, default="")
    p.add_argument("--cleanup-cache", action="store_true", default=False)
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--steps-per-epoch", type=int, default=450)
    p.add_argument("--eval-every", type=int, default=2)
    p.add_argument("--batch-queries", type=int, default=20)
    p.add_argument("--n-decoys", type=int, default=5)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--wd", type=float, default=1e-2)
    p.add_argument("--ema-decay", type=float, default=0.996)
    p.add_argument("--cos-weight", type=float, default=0.45)
    p.add_argument("--contr-weight", type=float, default=0.42)
    p.add_argument("--contr-tau", type=float, default=0.07)
    p.add_argument("--prec-weight", type=float, default=0.05)
    p.add_argument("--num-workers", type=int, default=6)
    p.add_argument("--bucket-probs", type=str, default="0.30,0.15,0.20,0.14,0.16,0.05")
    p.add_argument("--max-ha", type=int, default=84)
    p.add_argument("--smoke", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    t_start = time.time()
    vf = int(args.val_fold)

    ws = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    lrank = int(os.environ.get("LOCAL_RANK", "0"))
    if ws > 1:
        torch.cuda.set_device(lrank)
        dist.init_process_group("nccl", init_method="env://", timeout=datetime.timedelta(minutes=30))
    device = torch.device(f"cuda:{lrank}" if torch.cuda.is_available() else "cpu")

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    random.seed(SEED + rank + vf * 131)
    np.random.seed(SEED + rank + vf * 131)
    torch.manual_seed(SEED + rank + vf * 131)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED + rank + vf * 131)

    out_dir = Path(args.out_dir) if args.out_dir else (ROOT / "checkpoints" / "fiora_posneg_v2" / f"fold{vf}")
    warm_start = (
        args.warm_start
        if args.warm_start
        else str(ROOT / "checkpoints" / "fiora_posneg" / f"fold{vf}" / f"fiora_posneg_fold{vf}_fp16.pt")
    )
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"[init] FIORA-PosNeg v2 (ExtLib-Mega-Clean 0%-Leak Augmented) | fold={vf} | ws={ws} | "
            f"GPU={torch.cuda.get_device_name(device)} | warm_start={warm_start}",
            flush=True,
        )
    if ws > 1:
        dist.barrier()

    ice_runner = _ti.setup_iceberg_env() if rank == 0 else None

    # 1. Load or build leak-free Fold-k data_cache_fold{k}.pkl
    t_d0 = time.time()
    if args.cache_path:
        cache_path = Path(args.cache_path)
    elif vf == 0 and CACHE_F0.exists():
        cache_path = CACHE_F0
    else:
        cache_path = out_dir / f"data_cache_fold{vf}.pkl"

    dc = None
    if rank == 0 and not cache_path.exists():
        import train_glacier_posneg as _tg
        prep_ns = argparse.Namespace(
            val_fold=vf,
            exclude_enveda_np=True,
            use_massbank=True,
            max_heavy_atoms=68,
            max_targ_peaks=128,
            val_neg_groups=350,
            val_na_groups=200,
            val_pos_groups=250,
        )
        dc = _tg.prepare_all_data(_ti._DataPrepRunnerAdapter(ice_runner), prep_ns)
        tmp_c = cache_path.with_suffix(".tmp.pkl")
        with open(tmp_c, "wb") as f:
            pickle.dump(dc, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_c, cache_path)
        print(
            f"[data] Built leak-free Fold-{vf} cache {cache_path} ({cache_path.stat().st_size/1e6:.1f} MB) in {time.time()-t_d0:.1f}s",
            flush=True,
        )
    if ws > 1:
        dist.barrier()
    if dc is None:
        gc.disable()
        with open(cache_path, "rb") as f:
            dc = pickle.load(f)
        gc.enable()
    if ws > 1:
        dist.barrier()
    if rank == 0 and args.cleanup_cache and cache_path != CACHE_F0 and cache_path.exists():
        cache_path.unlink()
        print(f"[cleanup] Removed temporary cache {cache_path}", flush=True)

    # 2. Build clean 0%-leak ExtLib-Mega-Clean payload ONCE on rank 0, share via tmp file, delete after barrier!
    tmp_ext_p = out_dir / f"_tmp_extlib_f{vf}_clean.pkl"
    ext_stats: dict[str, Any] = {}
    if rank == 0:
        ext_records, ext_iso_lists, ext_stats = build_clean_extlib_records(
            dc, val_fold=vf, max_ha=args.max_ha, cap_neg=6, cap_na=6, cap_pos=4, n_workers=24
        )
        print(f"[extlib-0leak] {json.dumps(ext_stats)}", flush=True)
        with open(tmp_ext_p, "wb") as f:
            pickle.dump((ext_records, ext_iso_lists, ext_stats), f, protocol=pickle.HIGHEST_PROTOCOL)
    if ws > 1:
        dist.barrier()
    if rank != 0:
        gc.disable()
        with open(tmp_ext_p, "rb") as f:
            ext_records, ext_iso_lists, ext_stats = pickle.load(f)
        gc.enable()
    if ws > 1:
        dist.barrier()
    if rank == 0 and tmp_ext_p.exists():
        tmp_ext_p.unlink()

    # 3. Merge core train_records + clean ExtLib-Mega-Clean records & rebuild bucket indices/CDFs
    n_core = len(dc["train_records"])
    all_records = dc["train_records"] + ext_records
    idx_by_bucket = {b: [] for b in range(6)}
    weights_by_bucket = {b: [] for b in range(6)}
    for ri, rec in enumerate(all_records):
        b = int(rec[7])
        idx_by_bucket[b].append(ri)
        weights_by_bucket[b].append(float(rec[8]))
    cdf_by_bucket = {}
    for b in range(6):
        if weights_by_bucket[b]:
            wa = np.asarray(weights_by_bucket[b], dtype=np.float64)
            wa /= wa.sum()
            cdf_by_bucket[b] = np.cumsum(wa)
        else:
            cdf_by_bucket[b] = np.empty(0, dtype=np.float64)

    # Merge clean non-leaked ExtLib structures into train_isomers (deduped by ik14)
    merged_isomers = {f: list(v) for f, v in dc["train_isomers"].items()}
    n_iso_added = 0
    for f, pairs in ext_iso_lists.items():
        if f in merged_isomers:
            seen = {ik for ik, _ in merged_isomers[f]}
            for ik, smi in pairs:
                if ik not in seen:
                    merged_isomers[f].append((ik, smi))
                    seen.add(ik)
                    n_iso_added += 1
        elif len(pairs) >= 2:
            merged_isomers[f] = list(pairs)
            n_iso_added += len(pairs)

    del ext_records, ext_iso_lists
    gc.freeze()

    val_jobs_sorted = _fp1.collect_sorted_val_jobs([dc["vg_neg"], dc["vg_na"], dc["vg_pos"], dc["vg_enveda_np"]])
    if rank == 0:
        b_cnts = {b: len(idx_by_bucket[b]) for b in range(6)}
        print(
            f"[data] Merged dataset ready in {time.time() - t_d0:.1f}s | core={n_core:,} + extlib={len(all_records)-n_core:,} "
            f"= TOTAL {len(all_records):,} | buckets={b_cnts} | iso_added={n_iso_added:,} | val_jobs={len(val_jobs_sorted):,}",
            flush=True,
        )

    # 4. Build exact drop-in FIORA-PosNeg model & warm-start from Fold-k v1
    model = _fp1.FioraPosNegModel(
        d_model=256, d_edge=64, n_heads=8, d_ff=768, n_gnn_layers=8, n_comp_layers=3, dropout=0.08
    ).to(device)
    if warm_start and os.path.isfile(warm_start):
        ws_ck = torch.load(warm_start, map_location="cpu", weights_only=True)
        ws_sd = {k: (v.float() if v.is_floating_point() else v) for k, v in ws_ck["state_dict"].items()}
        model.load_state_dict(ws_sd, strict=True)
        if rank == 0:
            print(f"[warm-start] Loaded {warm_start} (strict=True, comp_mrr={ws_ck.get('comp_mrr')})", flush=True)

    n_params = sum(p.numel() for p in model.parameters())
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    ddp_model = DDP(model, device_ids=[lrank], find_unused_parameters=False) if ws > 1 else model

    # Baseline Epoch-0 eval (v1 exact parity check)
    ev0_map, _ = _fp1.evaluate_all_ddp(ema_model, dc, ice_runner, val_jobs_sorted, device, rank, ws)
    if rank == 0:
        e0 = ev0_map["hybrid"]
        print(
            f"  [eval ep 00 (v1 base)] hyb={e0['comp_mrr']:.5f} (ent={ev0_map['entropy']['comp_mrr']:.5f} cos={ev0_map['cosine']['comp_mrr']:.5f}) | "
            f"neg={e0['neg_np']['mrr']:.5f} na={e0['na_k']['mrr']:.5f} pos={e0['pos_np']['mrr']:.5f} | "
            f"enp={e0['val_enveda_np']['mrr']:.5f} (by_mode={e0['val_enveda_np'].get('by_mode')})",
            flush=True,
        )

    epochs = 1 if args.smoke else args.epochs
    steps_per_epoch = 6 if args.smoke else args.steps_per_epoch
    bucket_probs = [float(x) for x in args.bucket_probs.split(",")]
    ds = FioraV2ContrastiveDataset(
        train_records=all_records,
        idx_by_bucket=idx_by_bucket,
        cdf_by_bucket=cdf_by_bucket,
        train_isomers=merged_isomers,
        bucket_probs=bucket_probs,
        batch_queries=args.batch_queries,
        n_decoys=args.n_decoys,
        steps_per_rank=steps_per_epoch,
        rank=rank,
        base_seed=SEED + 7777 + vf * 1337,
        ce_jitter_prob=0.40,
    )

    total_steps = epochs * steps_per_epoch
    warmup_steps = min(steps_per_epoch, max(1, total_steps // 12))
    decay_p, nodecay_p = [], []
    for name, p in ddp_model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or name.endswith("bias") or "norm" in name.lower() or "emb" in name.lower():
            nodecay_p.append(p)
        else:
            decay_p.append(p)
    opt = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": args.wd}, {"params": nodecay_p, "weight_decay": 0.0}],
        lr=args.lr,
        betas=(0.9, 0.98),
    )

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    ckpt_path = out_dir / f"fiora_posneg_v2_fold{vf}_fp16.pt"
    preds_path = out_dir / f"val_preds_fiora_v2_fold{vf}.pkl"
    metrics_path = out_dir / "metrics.json"

    history: list[dict[str, Any]] = []
    best_comp = -1.0
    best_epoch = 0
    best_sim_mode = "hybrid"
    global_step = 0
    t_train = time.time()

    loader = DataLoader(
        ds,
        batch_size=None,
        num_workers=args.num_workers,
        pin_memory=True,
        prefetch_factor=2 if args.num_workers > 0 else None,
        persistent_workers=(args.num_workers > 0 and not args.smoke),
    )

    for ep in range(1, epochs + 1):
        t_ep = time.time()
        ds.set_epoch(ep)
        ddp_model.train()
        acc_tot = acc_cos = acc_ent = acc_rk = acc_pr = acc_r1 = 0.0
        n_st = 0

        for pack in loader:
            batch = _fp1._to_dev(pack["batch"], device)
            targ = pack["targ"].to(device, non_blocking=True)
            n_q = int(pack["n_q"])
            d_counts = pack["d_counts"]

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = ddp_model(batch)

            q_mz = out["pred_mz"][:n_q]
            q_pr = out["pred_probs"][:n_q]
            q_vg = out["valid_gate"][:n_q]
            q_pmz = out["prec_mz"][:n_q]

            cos_q, ent_q, prec_l1 = _fp1.exact_mass_coalesce_and_sim(
                q_mz, q_pr, q_vg, targ[:, :, 0], targ[:, :, 1], q_pmz
            )
            l_cos = (1.0 - cos_q).mean()
            l_ent = (1.0 - ent_q).mean()
            l_spec = args.cos_weight * l_cos + (1.0 - args.cos_weight) * l_ent
            l_prec = prec_l1.mean()

            l_rank = torch.zeros((), device=device, dtype=torch.float32)
            r1_hit = 0.0
            n_r1 = 0
            if out["pred_mz"].shape[0] > n_q:
                rep_idx = torch.tensor(
                    [qi for qi, cnt in enumerate(d_counts) for _ in range(cnt)],
                    device=device,
                    dtype=torch.long,
                )
                d_mz = out["pred_mz"][n_q:]
                d_pr = out["pred_probs"][n_q:]
                d_vg = out["valid_gate"][n_q:]
                d_pmz = out["prec_mz"][n_q:]
                cos_d, ent_d, _ = _fp1.exact_mass_coalesce_and_sim(
                    d_mz, d_pr, d_vg, targ[rep_idx, :, 0], targ[rep_idx, :, 1], d_pmz
                )
                sim_q = args.cos_weight * cos_q + (1.0 - args.cos_weight) * ent_q
                sim_d = args.cos_weight * cos_d + (1.0 - args.cos_weight) * ent_d

                r_terms = []
                off = 0
                for qi, cnt in enumerate(d_counts):
                    if cnt > 0:
                        sv = torch.cat([sim_q[qi : qi + 1], sim_d[off : off + cnt]], dim=0)
                        logits = (sv / args.contr_tau).unsqueeze(0)
                        r_terms.append(F.cross_entropy(logits, torch.zeros(1, device=device, dtype=torch.long)))
                        if float(sv[0].item()) > float(sv[1:].max().item()):
                            r1_hit += 1.0
                        n_r1 += 1
                        off += cnt
                if r_terms:
                    l_rank = torch.stack(r_terms).mean()

            loss = l_spec + args.contr_weight * l_rank + args.prec_weight * l_prec
            if not torch.isfinite(loss):
                loss = out["pred_probs"].sum() * 0.0
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), 1.0)
            opt.step()
            sched.step()
            global_step += 1
            # Offset step by 500 when warm-starting so EMA decay starts smooth (>= 0.98)
            _fp1.update_ema(ema_model, model, global_step + 500, max_decay=args.ema_decay)

            acc_tot += float(loss.item())
            acc_cos += float(cos_q.mean().item())
            acc_ent += float(ent_q.mean().item())
            acc_rk += float(l_rank.item())
            acc_pr += float(l_prec.item())
            acc_r1 += (r1_hit / max(n_r1, 1)) if n_r1 > 0 else 0.0
            n_st += 1

        dt_ep = time.time() - t_ep
        if rank == 0:
            print(
                f"[ep {ep:02d}/{epochs:02d}] tot={acc_tot/n_st:.4f} | cos_sim={acc_cos/n_st:.4f} "
                f"ent_sim={acc_ent/n_st:.4f} rank={acc_rk/n_st:.4f} tr_r1={acc_r1/n_st:.4f} | "
                f"lr={sched.get_last_lr()[0]:.2e} | {dt_ep:.1f}s ({dt_ep/n_st*1000:.0f} ms/st)",
                flush=True,
            )

        if args.smoke:
            ev_map, _ = _fp1.evaluate_all_ddp(ema_model, dc, ice_runner, val_jobs_sorted, device, rank, ws)
            if rank == 0:
                ev = ev_map["hybrid"]
                print(f"[smoke] PASS! hyb={ev['comp_mrr']:.5f} enp={ev['val_enveda_np']['mrr']:.5f}", flush=True)
            break

        if ep % args.eval_every == 0 or ep == epochs:
            t_ev = time.time()
            ev_map, _ = _fp1.evaluate_all_ddp(ema_model, dc, ice_runner, val_jobs_sorted, device, rank, ws)
            if rank == 0:
                ev_h = ev_map["hybrid"]
                ev_e = ev_map["entropy"]
                ev_c = ev_map["cosine"]
                ep_best_mode = max(("hybrid", "entropy", "cosine"), key=lambda m: ev_map[m]["comp_mrr"])
                ep_best_comp = ev_map[ep_best_mode]["comp_mrr"]
                row = {
                    "epoch": ep,
                    "train_loss": round(acc_tot / n_st, 5),
                    "train_cos_sim": round(acc_cos / n_st, 5),
                    "train_ent_sim": round(acc_ent / n_st, 5),
                    "train_rank": round(acc_rk / n_st, 5),
                    "train_r1": round(acc_r1 / n_st, 5),
                    "eval_s": round(time.time() - t_ev, 1),
                    "hybrid": ev_h,
                    "entropy": ev_e,
                    "cosine": ev_c,
                }
                history.append(row)
                mark = ""
                if ep_best_comp > best_comp:
                    best_comp = ep_best_comp
                    best_epoch = ep
                    best_sim_mode = ep_best_mode
                    mark = f" *BEST({ep_best_mode})*"
                    torch.save(
                        {
                            "model_type": "FIORA-PosNeg",
                            "version": "v2_extlib_mega_clean",
                            "val_fold": vf,
                            "exclude_enveda_np": True,
                            "config": model.cfg,
                            "state_dict": {
                                k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu())
                                for k, v in ema_model.state_dict().items()
                            },
                            "epoch": int(best_epoch),
                            "best_sim_mode": best_sim_mode,
                            "comp_mrr": float(best_comp),
                            "metrics": ev_map,
                        },
                        ckpt_path,
                    )
                bm = ev_h["val_enveda_np"].get("by_mode", {})
                enp_neg = bm.get("neg_only", {}).get("mrr", 0.0)
                enp_pos = bm.get("pos_only", {}).get("mrr", 0.0)
                enp_dual = bm.get("dual_mode", {}).get("mrr", 0.0)
                print(
                    f"  [eval ep {ep:02d}] hyb={ev_h['comp_mrr']:.5f} (ent={ev_e['comp_mrr']:.5f} cos={ev_c['comp_mrr']:.5f}) | "
                    f"neg={ev_h['neg_np']['mrr']:.5f} na={ev_h['na_k']['mrr']:.5f} pos={ev_h['pos_np']['mrr']:.5f} | "
                    f"enp={ev_h['val_enveda_np']['mrr']:.5f} (pos={enp_pos:.4f} neg={enp_neg:.4f} dual={enp_dual:.4f}) ({time.time()-t_ev:.1f}s){mark}",
                    flush=True,
                )
                metrics_path.write_text(
                    json.dumps(
                        {
                            "model": "FIORA-PosNeg-v2",
                            "val_fold": vf,
                            "params": n_params,
                            "extlib_audit": ext_stats,
                            "ep0_v1_baseline": ev0_map,
                            "best_epoch": best_epoch,
                            "best_sim_mode": best_sim_mode,
                            "best_comp_mrr": best_comp,
                            "history": history,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )

    if not args.smoke:
        if ws > 1:
            dist.barrier()
        # Strict fp16 checkpoint verification: weights_only=True, strict=True, 0 NaN/Inf
        if rank == 0:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            bad = sum((~torch.isfinite(v.float())).sum().item() for v in ckpt["state_dict"].values() if v.is_floating_point())
            assert bad == 0, f"Found {bad} NaN/Inf values in {ckpt_path}!"
            ema_model.load_state_dict(
                {k: (v.float() if v.is_floating_point() else v) for k, v in ckpt["state_dict"].items()}, strict=True
            )
            print(f"[verify] {ckpt_path} PASS: weights_only=True, strict=True, nan_inf=0, size={ckpt_path.stat().st_size/1e6:.2f} MB", flush=True)
        if ws > 1:
            for pm in ema_model.parameters():
                dist.broadcast(pm.data, src=0)
            dist.barrier()

        final_eval, final_preds = _fp1.evaluate_all_ddp(ema_model, dc, ice_runner, val_jobs_sorted, device, rank, ws)
        if rank == 0:
            with open(preds_path, "wb") as f:
                pickle.dump(final_preds, f, protocol=pickle.HIGHEST_PROTOCOL)

            ens4 = _fp1.run_4paradigm_ensemble(dc, ice_runner, final_preds["panel_scores"], val_fold=vf)
            if ens4 is not None:
                print("\n[ensemble] 4-Paradigm Ensemble with FIORA-PosNeg v2:", flush=True)
                for tag in ("base3_gl55_ic35_xc10_z", "p4_gl38_ic24_xc10_fi28_z", "p4_gl40_ic25_xc10_fi25_z"):
                    if tag in ens4:
                        r = ens4[tag]
                        print(
                            f"  {tag:28s} | comp={r['comp_mrr']:.5f} | neg={r['neg_np']['mrr']:.5f} | "
                            f"na={r['na_k']['mrr']:.5f} | pos={r['pos_np']['mrr']:.5f} | enp={r['val_enveda_np']['mrr']:.5f}",
                            flush=True,
                        )

            summary = {
                "model": "FIORA-PosNeg-v2",
                "val_fold": vf,
                "params": n_params,
                "ckpt_path": str(ckpt_path),
                "ckpt_size_mb": round(ckpt_path.stat().st_size / 1e6, 2),
                "preds_path": str(preds_path),
                "best_epoch": best_epoch,
                "best_sim_mode": best_sim_mode,
                "train_time_s": round(time.time() - t_train, 1),
                "total_time_s": round(time.time() - t_start, 1),
                "extlib_audit": ext_stats,
                "ep0_v1_baseline": ev0_map,
                "verification": {"weights_only": True, "strict": True, "nan_inf_count": 0},
                "standalone_best": final_eval,
                "ensemble_4paradigm": ens4,
                "history": history,
            }
            metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            ev_b = final_eval["hybrid"]
            print(
                f"\n[DONE] FIORA-PosNeg v2 Fold-{vf} | ckpt={summary['ckpt_size_mb']} MB | best_ep={best_epoch} ({best_sim_mode}) | "
                f"hyb_comp={ev_b['comp_mrr']:.5f} | neg={ev_b['neg_np']['mrr']:.5f} | na={ev_b['na_k']['mrr']:.5f} | "
                f"pos={ev_b['pos_np']['mrr']:.5f} | enp={ev_b['val_enveda_np']['mrr']:.5f}",
                flush=True,
            )

    if ws > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
