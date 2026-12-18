#!/usr/bin/env python3
"""GLACIER-PosNeg v2 (Fold 0): Augmented with 100% NIST-Free ExtLib-Mega-Clean (Strictly 0%-Leak).

Warm-starts from GLACIER-PosNeg v1 Fold 0 (`glacier_posneg_fold0.pt`), preserving the EXACT
`JointModel` architecture for 100% drop-in fp16 replacement in `ace_infer.py` / `gl_runner.py`
with ZERO extra Kaggle inference latency.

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
import datetime
import gc
import json
import math
import multiprocessing as mp
import os
import pickle
import random
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, IterableDataset

warnings.filterwarnings("ignore")

sys.path.insert(0, "/workspace/casmi26/src/models")
import train_glacier_posneg as _tg

SEED = 20261208
ROOT = Path("/workspace/casmi26")
CACHE_F0 = ROOT / "checkpoints" / "glacier_posneg" / "fold0" / "data_cache_fold0.pkl"
V1_CKPT_F0 = ROOT / "checkpoints" / "glacier_posneg" / "fold0" / "glacier_posneg_fold0.pt"
EXTLIB_P = ROOT / "external" / "extlib_mega" / "extlib_mega_clean.parquet"
UNIQ_CANON_P = ROOT / "data" / "packed_spectra" / "unique_canon_mols.parquet"
UNIQ_MOLS_CANON_P = ROOT / "data" / "unique_mols_canon.parquet"
TRAIN_META_CANON_P = ROOT / "data" / "train_meta_canon.parquet"
STRUCTURES_P = ROOT / "external" / "kaggle_assets" / "identity-disjoint-folds" / "structures.parquet"
NP_TABLE_P = ROOT / "external" / "kaggle_assets" / "dmitriigluzdov_casmi26-natural-product-knowledge-table" / "natural_products.parquet"
OOF_CLEAN_P = ROOT / "checkpoints" / "meta_ranker" / "oof_clean_8fam_v10_fold0.parquet"
OUT_DIR_DEFAULT = ROOT / "checkpoints" / "glacier_posneg_v2" / "fold0"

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
    """Build complete union of ALL held-out canon_ik14 and raw ik14 across all Fold-k & val_enveda_np sets."""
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
    if val_fold == 0 and OOF_CLEAN_P.exists():
        df_c = pd.read_parquet(OOF_CLEAN_P, columns=["true_ik14"])
        dc_val_iks |= set(df_c["true_ik14"].astype(str))

    dc_val_extra = set(
        tmc.loc[tmc["inchikey14"].astype(str).str[:14].isin(dc_val_iks), "canon_ik14"].astype(str)
    ) | set(
        tmc.loc[tmc["canon_ik14"].astype(str).isin(dc_val_iks), "inchikey14"].astype(str).str[:14]
    )

    all_excl = excl_packed_fk | excl_gluz_raw_fk | excl_gluz_canon_fk | dc_val_iks | dc_val_extra
    stats = {
        "val_fold": val_fold,
        "packed_fk_and_enp": len(excl_packed_fk),
        "gluz_raw_fk": len(excl_gluz_raw_fk),
        "gluz_canon_fk": len(excl_gluz_canon_fk),
        "dc_val_iks": len(dc_val_iks),
        "union_total": len(all_excl),
    }
    return all_excl, stats


def build_clean_extlib_records_glacier(
    dc: dict[str, Any],
    val_fold: int = 0,
    max_ha: int = 76,
    cap_neg: int = 6,
    cap_na: int = 6,
    cap_pos: int = 4,
    n_workers: int = 24,
) -> tuple[list[tuple], dict[str, list[tuple[str, str]]], dict[str, Any]]:
    """Load, strictly 0%-leak filter, diversify, and format ExtLib-Mega-Clean for GLACIER-PosNeg v2."""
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

    # 2. Supported GLACIER adducts (exact 10 CASMI26 adducts in ms_pred.common.ion2onehot_pos)
    ext["ad_norm"] = ext["adduct"].astype(str).str.strip().map(_tg.ADDUCT_MAP)
    ext = ext[ext["ad_norm"].notna()].copy()
    ext["instr_tok"] = ext["instrument"].map(_map_instr)

    # 3. Parallel RDKit validation + raw_ik14 double-check (catches ANY tautomer/stereo alias!)
    uniq_df = ext.drop_duplicates("canon_ik14")[["canon_ik14", "canon_smiles", "formula"]].reset_index(drop=True)
    items = [(str(r.canon_ik14), str(r.canon_smiles), max_ha) for r in uniq_df.itertuples(index=False)]
    chunk_sz = max(512, len(items) // max(1, n_workers * 4))
    chunks = [items[i : i + chunk_sz] for i in range(0, len(items), chunk_sz)]
    valid_map: dict[str, tuple[str, str, bool]] = {}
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

    # 4. Diverse per-molecule capping by adduct group (neg / na_k / pos)
    is_neg = ext["ad_norm"].isin(_tg.NEG_ADDUCTS)
    is_na = ext["ad_norm"].isin(_tg.NA_ADDUCTS)
    is_pos = (~is_neg) & (~is_na)

    def _diverse_cap(sub: pd.DataFrame, cap: int) -> list[int]:
        if len(sub) == 0:
            return []
        sub_s = sub.assign(
            _has_ce=(sub["ce_bin"] >= 0).astype(np.int8),
            _is_qtof=(sub["instr_tok"] == "QTOF").astype(np.int8),
        ).sort_values(["canon_ik14", "_has_ce", "_is_qtof"], ascending=[True, False, False])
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

    # 5. Format as exact GLACIER train_records tuple:
    #    (ik, csmi, form, ad, ce_float, instr, peaks, bucket, weight)
    #    Use -1.0 sentinel for unknown CE so dataset samples timsTOF-like CE diversity dynamically!
    ext_records: list[tuple] = []
    ext_isomers: dict[str, dict[str, str]] = collections.defaultdict(dict)
    ext_ik_set: set[str] = set()
    bucket_counts = collections.Counter()
    pol_counts = collections.Counter()

    for r in ext.itertuples(index=False):
        cik = str(r.canon_ik14)
        csmi, form, is_np = valid_map[cik]
        ad = str(r.ad_norm)
        prec = (
            float(r.theo_precursor_mz)
            if (r.theo_precursor_mz is not None and math.isfinite(float(r.theo_precursor_mz)) and float(r.theo_precursor_mz) > 50.0)
            else float(r.precursor_mz)
        )
        if not math.isfinite(prec) or prec <= 50.0:
            continue
        peaks = _clean_peaks(r.ms2_mzs, r.ms2_intensities, prec, max_peaks=128)
        if peaks is None:
            continue
        ce_b = int(r.ce_bin)
        ce_val = CE_BIN_TO_EV.get(ce_b, -1.0)
        instr = str(r.instr_tok)
        novel_mult = 1.25 if (not bool(r.in_train_ik14)) else 1.0

        if ad in _tg.NEG_ADDUCTS:
            bucket = 0 if is_np else 1
            base_w = 1.65 if ad in _tg.RARE_NEG_ADDUCTS else 1.15
            w = base_w * novel_mult
            pol_counts["neg"] += 1
        elif ad in _tg.NA_ADDUCTS:
            bucket = 2
            base_w = 1.65 if ad == "[M+K]+" else 1.05
            w = base_w * novel_mult
            pol_counts["na_k"] += 1
        else:
            bucket = 4 if is_np else 5
            base_w = 1.25 if ad in _tg.RARE_POS_ADDUCTS else 0.85
            w = base_w * novel_mult
            pol_counts["pos"] += 1

        ext_records.append((cik, csmi, form, ad, float(ce_val), instr, peaks, bucket, float(w)))
        ext_ik_set.add(cik)
        ext_isomers[form][cik] = csmi
        bucket_counts[bucket] += 1

    # HARD ZERO-LEAK ASSERTION (NON-NEGOTIABLE)
    overlap_after = ext_ik_set & all_excl
    assert len(overlap_after) == 0, f"CRITICAL LEAK DETECTED: {len(overlap_after)} overlapping canon_ik14!"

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


class GlacierV2ContrastiveDataset(IterableDataset):
    """DDP-synchronized size-bucketed GLACIER dataset with timsTOF-like CE diversity & hard decoys."""

    def __init__(
        self,
        train_records,
        idx_by_bucket,
        cdf_by_bucket,
        train_isomers,
        hp: dict[str, Any],
        bucket_probs: list[float],
        batch_queries: int = 12,
        n_decoys: int = 6,
        steps_per_rank: int = 300,
        rank: int = 0,
        base_seed: int = SEED,
        ce_jitter_prob: float = 0.40,
    ):
        super().__init__()
        self.train_records = train_records
        self.idx_by_bucket = idx_by_bucket
        self.cdf_by_bucket = cdf_by_bucket
        self.train_isomers = train_isomers
        self.hp = hp
        self.batch_queries = batch_queries
        self.n_decoys = n_decoys
        self.steps_per_rank = steps_per_rank
        self.rank = rank
        self.base_seed = base_seed
        self.ce_jitter_prob = ce_jitter_prob
        self._iter_calls = 0
        self._worker_fz = None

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
                sb = _tg._size_bin_of(_tg._heavy_atoms_from_formula(form))
                form_sb[form] = sb
            b = int(rec[7])
            tmp_i[(b, sb)].append(ri)
            tmp_w[(b, sb)].append(float(rec[8]))
        for key, idxs in tmp_i.items():
            self.idx_by_bs[key] = idxs
            wa = np.asarray(tmp_w[key], dtype=np.float64)
            wa = wa / wa.sum()
            self.cdf_by_bs[key] = np.cumsum(wa)

    def __iter__(self):
        from ms_pred.glacier import dataset as gl_ds
        collate = gl_ds.IntenDataset.collate_fn

        wi = torch.utils.data.get_worker_info()
        wid, nw = (wi.id, wi.num_workers) if wi is not None else (0, 1)
        torch.set_num_threads(1)
        self._iter_calls += 1
        ep_cur = self._iter_calls

        if self._worker_fz is None:
            self._worker_fz = _tg.WorkerFeaturizer(
                pe_embed_k=self.hp["pe_embed_k"],
                embed_elem_group=self.hp["embed_elem_group"],
                multi_hop_max_dist=self.hp["multi_hop_max_dist"],
                cache_cap=1024,
            )
        fz = self._worker_fz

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
            target_bq = max(6, (self.batch_queries * 2) // 3) if sb == 4 else self.batch_queries

            while True:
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

                    ik, csmi, form, ad, ce, instr, peaks = rec[:7]
                    ce_f = float(ce)
                    if ce_f < 0.0:
                        ce_f = unk_ce_choices[int(np_rng.integers(0, len(unk_ce_choices)))]
                    elif self.ce_jitter_prob > 0.0 and float(np_rng.random()) < self.ce_jitter_prob:
                        # Snap jittered CE to 5 eV buckets matching gl_runner.ce_bucket
                        ce_j = float(np.clip(ce_f + float(np_rng.choice([-5.0, 5.0])), 5.0, 100.0))
                        ce_f = float(np.round(ce_j / 5.0) * 5.0)

                    try:
                        qi = fz.item(csmi, ad, ce_f, instr)
                    except Exception:
                        continue

                    decs = []
                    iso_list = self.train_isomers.get(form)
                    if iso_list and len(iso_list) > 1:
                        k_samp = min(len(iso_list), self.n_decoys + 4)
                        for dk, ds in py_rng.sample(iso_list, k_samp):
                            if dk == ik or ds == csmi:
                                continue
                            try:
                                decs.append(fz.item(ds, ad, ce_f, instr))
                            except Exception:
                                continue
                            if len(decs) >= self.n_decoys:
                                break

                    q_items.append(qi)
                    q_peaks.append(peaks)
                    d_items.extend(decs)
                    d_counts.append(len(decs))

                if len(q_items) >= 2:
                    break

            combined = collate(q_items + d_items)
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


def _score_val_groups_with_scores(gl_runner, val_groups, pred_cache, mode_map=None) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Same exact scoring as train_glacier_posneg._score_val_groups, plus returns per-gid candidate score arrays."""
    mrrs, r1s, sims = [], [], []
    by_mode = collections.defaultdict(lambda: [[], []])
    by_ad_cat = collections.defaultdict(lambda: [[], []])
    per_gid_scores: dict[str, np.ndarray] = {}

    for gid, form, recs, cands in val_groups:
        q_preps = []
        for rec in recs:
            _, _, _, _, ad, ce, instr, prec, peaks, _ = rec
            qm, qp = gl_runner.prep_query(
                peaks[:, 0].astype(np.float64), peaks[:, 1].astype(np.float64),
                gl_runner.FLOOR, gl_runner.TOPK, gl_runner.POWER, gl_runner.ENTW,
            )
            if len(qm) > 0:
                q_preps.append((ad, instr, ce, qm, qp))
        if not q_preps:
            continue

        scores = []
        per_cat_scores = collections.defaultdict(list)
        for c_idx, (ck, csmi) in enumerate(cands):
            ss = []
            cat_ss = collections.defaultdict(list)
            for ad, instr, ce, qm, qp in q_preps:
                pr = pred_cache.get((csmi, ad, instr, ce))
                if pr is not None:
                    s_val = float(gl_runner.entropy_sim(qm, qp, pr[0], pr[1], gl_runner.TOL, gl_runner.PPM))
                    ss.append(s_val)
                    ac = "neg" if ad in _tg.NEG_ADDUCTS else ("na_k" if ad in _tg.NA_ADDUCTS else "pos")
                    cat_ss[ac].append(s_val)
            sc_v = float(np.mean(ss)) if ss else -1.0
            scores.append((ck, sc_v))
            for ac, vals in cat_ss.items():
                per_cat_scores[ac].append((c_idx, float(np.mean(vals))))

        per_gid_scores[str(gid)] = np.asarray([s for _, s in scores], dtype=np.float32)

        true_sc = scores[0][1]
        if true_sc < 0:
            continue
        sims.append(true_sc)
        rank = 1 + sum(1 for _, sc in scores[1:] if sc >= true_sc)
        rr = 1.0 / rank
        r1 = 1.0 if rank == 1 else 0.0
        mrrs.append(rr)
        r1s.append(r1)

        if mode_map is not None and gid in mode_map:
            mg = mode_map[gid]
            by_mode[mg][0].append(rr)
            by_mode[mg][1].append(r1)
            for ac, c_list in per_cat_scores.items():
                c_dict = dict(c_list)
                if 0 in c_dict and len(c_dict) >= 2:
                    t_ac = c_dict[0]
                    rk_ac = 1 + sum(1 for ci, sc in c_dict.items() if ci != 0 and sc >= t_ac)
                    by_ad_cat[ac][0].append(1.0 / rk_ac)
                    by_ad_cat[ac][1].append(1.0 if rk_ac == 1 else 0.0)

    out: dict[str, Any] = {
        "n": len(mrrs),
        "mrr": round(float(np.mean(mrrs)) if mrrs else 0.0, 5),
        "r1": round(float(np.mean(r1s)) if r1s else 0.0, 5),
        "sim": round(float(np.mean(sims)) if sims else 0.0, 5),
    }
    if mode_map is not None:
        out["by_mode"] = {
            k: {
                "n": len(v[0]),
                "mrr": round(float(np.mean(v[0])), 5),
                "r1": round(float(np.mean(v[1])), 5),
            }
            for k, v in sorted(by_mode.items())
            if v[0]
        }
        out["by_adduct_group"] = {
            k: {
                "n": len(v[0]),
                "mrr": round(float(np.mean(v[0])), 5),
                "r1": round(float(np.mean(v[1])), 5),
            }
            for k, v in sorted(by_ad_cat.items())
            if v[0]
        }
    return out, per_gid_scores


@torch.no_grad()
def evaluate_all_ddp_with_scores(
    model: nn.Module,
    gl_runner,
    dc: dict[str, Any],
    device: torch.device,
    rank: int,
    world_size: int,
    val_jobs_sorted: list[tuple[int, str, str, str, float]],
    eval_fz: _tg.WorkerFeaturizer,
) -> tuple[dict[str, Any] | None, dict[str, dict[str, np.ndarray]] | None]:
    """Shard all unique validation forward passes across 4 GPUs, return metrics + per-panel candidate score dicts."""
    from ms_pred.glacier import dataset as gl_ds
    collate = gl_ds.IntenDataset.collate_fn

    model.eval()
    my_jobs = val_jobs_sorted[rank::world_size]
    local_cache: dict[tuple[str, str, str, float], tuple[np.ndarray, np.ndarray]] = {}

    i = 0
    n_jobs = len(my_jobs)
    while i < n_jobs:
        probe_max_ha = my_jobs[min(n_jobs - 1, i + 31)][0]
        bs = gl_runner.batch_size_for(probe_max_ha, bs_max=32, budget=44 * 44 * 32)
        chunk = my_jobs[i : i + bs]
        i += bs

        items, valid_j = [], []
        for j, (_, csmi, ad, instr, ce) in enumerate(chunk):
            try:
                items.append(eval_fz.item(csmi, ad, ce, instr))
                valid_j.append(j)
            except Exception:
                continue
        if not items:
            continue
        try:
            batch = gl_runner._batch_to_device(collate(items), device)
            pred = model.forward(
                batch["graphormer_input"], batch["num_atoms"], batch["adducts"], batch["collision_engs"],
                root_form_vecs=batch["root_form_vecs"], masses=batch["masses"],
                adduct_mass_shifts=batch["adduct_mass_shifts"], atom_form_vecs=batch["atom_form_vecs"],
                adj_matrices=batch["adj_matrices"], atom_hs=batch["atom_hs"], total_hs=batch["total_hs"],
                instruments=batch["instruments"] if model.embed_instrument else None,
                include_magma=False, is_decoy=True,
            )
            raw = model._assemble_spec_frag(pred, batch["adduct_mass_shifts"])["spec"]
            for j, s in zip(valid_j, raw):
                mz_p, it_p = gl_runner.post(s.float().cpu().numpy())
                if len(mz_p) > 0:
                    _, csmi, ad, instr, ce = chunk[j]
                    local_cache[(csmi, ad, instr, ce)] = gl_runner.prep_query(
                        mz_p.astype(np.float64), it_p.astype(np.float64),
                        gl_runner.FLOOR, gl_runner.TOPK, gl_runner.POWER, gl_runner.ENTW,
                    )
        except RuntimeError as err:
            if "out of memory" in str(err).lower():
                torch.cuda.empty_cache()
                for j, (_, csmi, ad, instr, ce) in enumerate(chunk):
                    try:
                        it1 = eval_fz.item(csmi, ad, ce, instr)
                        b1 = gl_runner._batch_to_device(collate([it1]), device)
                        p1 = model.forward(
                            b1["graphormer_input"], b1["num_atoms"], b1["adducts"], b1["collision_engs"],
                            root_form_vecs=b1["root_form_vecs"], masses=b1["masses"],
                            adduct_mass_shifts=b1["adduct_mass_shifts"], atom_form_vecs=b1["atom_form_vecs"],
                            adj_matrices=b1["adj_matrices"], atom_hs=b1["atom_hs"], total_hs=b1["total_hs"],
                            instruments=b1["instruments"] if model.embed_instrument else None,
                            include_magma=False, is_decoy=True,
                        )
                        raw1 = model._assemble_spec_frag(p1, b1["adduct_mass_shifts"])["spec"][0]
                        mz_p, it_p = gl_runner.post(raw1.float().cpu().numpy())
                        if len(mz_p) > 0:
                            local_cache[(csmi, ad, instr, ce)] = gl_runner.prep_query(
                                mz_p.astype(np.float64), it_p.astype(np.float64),
                                gl_runner.FLOOR, gl_runner.TOPK, gl_runner.POWER, gl_runner.ENTW,
                            )
                    except Exception:
                        torch.cuda.empty_cache()
                        continue
            else:
                raise

    if world_size > 1:
        gathered: list[Any] = [None] * world_size if rank == 0 else []
        dist.gather_object(local_cache, gathered if rank == 0 else None, dst=0)
        if rank != 0:
            return None, None
        pred_cache: dict[tuple[str, str, str, float], tuple[np.ndarray, np.ndarray]] = {}
        for d in gathered:
            pred_cache.update(d)
    else:
        pred_cache = local_cache

    ev_neg, sc_neg = _score_val_groups_with_scores(gl_runner, dc["vg_neg"], pred_cache)
    ev_na, sc_na = _score_val_groups_with_scores(gl_runner, dc["vg_na"], pred_cache)
    ev_pos, sc_pos = _score_val_groups_with_scores(gl_runner, dc["vg_pos"], pred_cache)
    ev_enp, sc_enp = _score_val_groups_with_scores(gl_runner, dc["vg_enveda_np"], pred_cache, mode_map=dc["vg_enveda_modes"])
    comp = round(0.55 * ev_neg["mrr"] + 0.25 * ev_na["mrr"] + 0.20 * ev_pos["mrr"], 5)
    ev_res = {
        "comp_mrr": comp,
        "neg_np": ev_neg,
        "na_k": ev_na,
        "pos_np": ev_pos,
        "val_enveda_np": ev_enp,
    }
    panel_scores = {
        "neg_np": sc_neg,
        "na_k": sc_na,
        "pos_np": sc_pos,
        "val_enveda_np": sc_enp,
    }
    return ev_res, panel_scores


def parse_args():
    p = argparse.ArgumentParser(description="Train GLACIER-PosNeg v2 Fold 0 (ExtLib-Mega-Clean 0%-Leak Augmented)")
    p.add_argument("--val-fold", type=int, default=0)
    p.add_argument("--out-dir", type=str, default=str(OUT_DIR_DEFAULT))
    p.add_argument("--warm-start", type=str, default=str(V1_CKPT_F0))
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--steps-per-epoch", type=int, default=300)
    p.add_argument("--eval-every", type=int, default=2)
    p.add_argument("--batch-queries", type=int, default=12)
    p.add_argument("--n-decoys", type=int, default=6)
    p.add_argument("--lr-graphormer", type=float, default=1.5e-5)
    p.add_argument("--lr-inten", type=float, default=7.5e-5)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--warmup-steps", type=int, default=250)
    p.add_argument("--cos-weight", type=float, default=0.30)
    p.add_argument("--contr-weight", type=float, default=0.50)
    p.add_argument("--contr-tau", type=float, default=0.09)
    p.add_argument("--ema-decay", type=float, default=0.996)
    p.add_argument("--max-ha", type=int, default=76)
    p.add_argument("--num-workers", type=int, default=6)
    p.add_argument("--bucket-probs", type=str, default="0.30,0.15,0.20,0.14,0.16,0.05")
    p.add_argument("--smoke", action="store_true")
    return p.parse_args()


def _save_fp16_ckpt(
    ckpt_path: Path,
    ema_sd_cpu: dict[str, torch.Tensor],
    base_hp: dict[str, Any],
    val_fold: int,
    epoch: int,
    comp_mrr: float,
    val_enveda_np_mrr: float,
):
    fp16_sd = {
        k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu())
        for k, v in ema_sd_cpu.items()
    }
    tmp_p = ckpt_path.with_suffix(".tmp.pt")
    torch.save(
        {
            "model_type": "GLACIER-PosNeg",
            "version": "v2_extlib_mega_clean",
            "val_fold": int(val_fold),
            "exclude_enveda_np": True,
            "state_dict": fp16_sd,
            "hyper_parameters": base_hp,
            "epoch": int(epoch),
            "comp_mrr": float(comp_mrr),
            "val_enveda_np_mrr": float(val_enveda_np_mrr),
        },
        tmp_p,
    )
    os.replace(tmp_p, ckpt_path)


def main():
    args = parse_args()
    t_start = time.time()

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

    random.seed(SEED + rank + args.val_fold * 131)
    np.random.seed(SEED + rank + args.val_fold * 131)
    torch.manual_seed(SEED + rank + args.val_fold * 131)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED + rank + args.val_fold * 131)

    out_dir = Path(args.out_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"[init] GLACIER-PosNeg v2 (ExtLib-Mega-Clean 0%-Leak Augmented) | fold={args.val_fold} | ws={ws} | "
            f"GPU={torch.cuda.get_device_name(device)} | warm_start={args.warm_start}",
            flush=True,
        )
    if ws > 1:
        dist.barrier()

    gl_runner = _tg.setup_glacier_env()
    from ms_pred.glacier import joint_model as gl_jm

    # 1. Load GLACIER-PosNeg v1 checkpoint (exact architecture warm-start!)
    raw_ckpt = torch.load(args.warm_start, map_location="cpu", weights_only=True)
    base_hp = {k: v for k, v in dict(raw_ckpt["hyper_parameters"]).items() if not str(k).startswith("_")}
    ws_sd = {k: (v.float() if v.is_floating_point() else v) for k, v in raw_ckpt["state_dict"].items()}
    notes = gl_runner._align_onehot_tables(ws_sd)
    model = gl_jm.JointModel(**base_hp)
    model.load_state_dict(ws_sd, strict=True)
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    if rank == 0:
        print(
            f"[warm-start] Loaded {args.warm_start} (strict=True, params={n_params:,}, "
            f"v1_comp={raw_ckpt.get('comp_mrr')}, v1_enp={raw_ckpt.get('val_enveda_np_mrr')}) | {notes}",
            flush=True,
        )

    # 2. Load Fold-0 base data_cache_fold0.pkl
    t_d0 = time.time()
    gc.disable()
    with open(CACHE_F0, "rb") as f:
        dc = pickle.load(f)
    gc.enable()

    # 3. Build 0%-leak ExtLib-Mega-Clean payload ONCE on rank 0, share via tmp file, delete after barrier
    tmp_ext_p = out_dir / f"_tmp_extlib_f{args.val_fold}_glacier_clean.pkl"
    ext_stats: dict[str, Any] = {}
    if rank == 0:
        ext_records, ext_iso_lists, ext_stats = build_clean_extlib_records_glacier(
            dc, val_fold=args.val_fold, max_ha=args.max_ha, cap_neg=6, cap_na=6, cap_pos=4, n_workers=24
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

    # 4. Merge core train_records + clean ExtLib-Mega-Clean records & rebuild bucket indices/CDFs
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

    val_jobs_sorted = _tg.collect_sorted_val_jobs([dc["vg_neg"], dc["vg_na"], dc["vg_pos"], dc["vg_enveda_np"]])
    eval_fz = _tg.WorkerFeaturizer(
        pe_embed_k=base_hp["pe_embed_k"],
        embed_elem_group=base_hp["embed_elem_group"],
        multi_hop_max_dist=base_hp["multi_hop_max_dist"],
        cache_cap=6000,
    )
    if rank == 0:
        b_cnts = {b: len(idx_by_bucket[b]) for b in range(6)}
        print(
            f"[data] Merged dataset ready in {time.time() - t_d0:.1f}s | core={n_core:,} + extlib={len(all_records)-n_core:,} "
            f"= TOTAL {len(all_records):,} | buckets={b_cnts} | iso_added={n_iso_added:,} | val_jobs={len(val_jobs_sorted):,}",
            flush=True,
        )

    # 5. Epoch-0 baseline check (v1 exact parity!)
    t_ev0 = time.time()
    ep0_res, _ = evaluate_all_ddp_with_scores(model, gl_runner, dc, device, rank, ws, val_jobs_sorted, eval_fz)
    if rank == 0:
        bm0 = ep0_res["val_enveda_np"].get("by_mode", {})
        print(
            f"  [eval ep 00 (v1 base, {time.time()-t_ev0:.1f}s)] comp={ep0_res['comp_mrr']:.5f} | "
            f"neg={ep0_res['neg_np']['mrr']:.5f} na={ep0_res['na_k']['mrr']:.5f} pos={ep0_res['pos_np']['mrr']:.5f} | "
            f"enp={ep0_res['val_enveda_np']['mrr']:.5f} (pos={bm0.get('pos_only',{}).get('mrr',0):.4f} "
            f"neg={bm0.get('neg_only',{}).get('mrr',0):.4f} dual={bm0.get('dual_mode',{}).get('mrr',0):.4f})",
            flush=True,
        )

    # 6. Freeze unused fragmentation-breakpoint modules & setup differential LR optimizer
    graph_decay, graph_nodecay, inten_decay, inten_nodecay = [], [], [], []
    n_trainable, n_frozen = 0, 0
    for name, p in model.named_parameters():
        if any(name.startswith(k) for k in _tg.FROZEN_PREFIXES) or not p.requires_grad:
            p.requires_grad = False
            n_frozen += p.numel()
        else:
            p.requires_grad = True
            n_trainable += p.numel()
            is_nd = (p.ndim <= 1) or name.endswith("bias") or ("norm" in name.lower()) or ("embed" in name.lower())
            is_graph = any(
                name.startswith(k)
                for k in ("root_module", "adduct_embedder", "instrument_embedder", "collision_embed")
            )
            if is_graph:
                (graph_nodecay if is_nd else graph_decay).append(p)
            else:
                (inten_nodecay if is_nd else inten_decay).append(p)

    if rank == 0:
        print(f"[opt] Trainable={n_trainable:,} | Frozen={n_frozen:,} | lr_g={args.lr_graphormer:.1e} lr_i={args.lr_inten:.1e}", flush=True)

    ddp_model: nn.Module = (
        DDP(model, device_ids=[lrank], output_device=lrank, find_unused_parameters=False)
        if ws > 1
        else model
    )
    raw_model = ddp_model.module if isinstance(ddp_model, DDP) else ddp_model

    opt = torch.optim.AdamW([
        {"params": graph_decay, "lr": args.lr_graphormer, "weight_decay": args.weight_decay},
        {"params": graph_nodecay, "lr": args.lr_graphormer, "weight_decay": 0.0},
        {"params": inten_decay, "lr": args.lr_inten, "weight_decay": args.weight_decay},
        {"params": inten_nodecay, "lr": args.lr_inten, "weight_decay": 0.0},
    ])
    all_trainable = graph_decay + graph_nodecay + inten_decay + inten_nodecay

    epochs = 1 if args.smoke else args.epochs
    steps_per_epoch = 6 if args.smoke else args.steps_per_epoch
    total_steps = epochs * steps_per_epoch
    warmup_steps = min(steps_per_epoch, args.warmup_steps)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    # Smooth warm-start EMA: offset num_updates by 500 so decay starts >= 0.980
    ema = _tg.ModelEMA(raw_model, decay=args.ema_decay)
    ema.num_updates = 500

    bucket_probs = [float(x.strip()) for x in args.bucket_probs.split(",")]
    ds = GlacierV2ContrastiveDataset(
        train_records=all_records,
        idx_by_bucket=idx_by_bucket,
        cdf_by_bucket=cdf_by_bucket,
        train_isomers=merged_isomers,
        hp=base_hp,
        bucket_probs=bucket_probs,
        batch_queries=args.batch_queries,
        n_decoys=args.n_decoys,
        steps_per_rank=steps_per_epoch,
        rank=rank,
        base_seed=SEED + 7777 + args.val_fold * 1337,
        ce_jitter_prob=0.40,
    )

    loader = DataLoader(
        ds,
        batch_size=None,
        num_workers=args.num_workers,
        prefetch_factor=2 if args.num_workers > 0 else None,
        persistent_workers=(args.num_workers > 0 and not args.smoke),
    )

    ckpt_path = out_dir / f"glacier_posneg_v2_fold{args.val_fold}_fp16.pt"
    preds_path = out_dir / f"val_preds_glacier_v2_fold{args.val_fold}.pkl"
    metrics_path = out_dir / "metrics.json"

    best_comp = -1.0
    best_enp_mrr = -1.0
    best_epoch = 0
    history: list[dict[str, Any]] = []
    t_train = time.time()

    for ep in range(1, epochs + 1):
        t_ep = time.time()
        ddp_model.train()
        opt.zero_grad(set_to_none=True)

        loss_s_acc = loss_r_acc = loss_ent_acc = loss_cos_acc = 0.0
        n_st = 0

        for pack in loader:
            batch = gl_runner._batch_to_device(pack["batch"], device)
            t_spec = pack["targ"].to(device, non_blocking=True)
            n_q = int(pack["n_q"])
            d_counts = pack["d_counts"]

            try:
                pred = ddp_model(
                    batch["graphormer_input"], batch["num_atoms"], batch["adducts"], batch["collision_engs"],
                    root_form_vecs=batch["root_form_vecs"], masses=batch["masses"],
                    adduct_mass_shifts=batch["adduct_mass_shifts"], atom_form_vecs=batch["atom_form_vecs"],
                    adj_matrices=batch["adj_matrices"], atom_hs=batch["atom_hs"], total_hs=batch["total_hs"],
                    instruments=batch["instruments"] if raw_model.embed_instrument else None,
                    include_magma=False, is_decoy=True,
                )
                all_out = pred["inten_pred_end_to_end"]["output"]
                q_out = all_out[:n_q]
                d_out = all_out[n_q:]

                l_ent_q = raw_model.entropy_loss_sparse(q_out, t_spec)["loss"]
                l_cos_q = raw_model.cos_loss_sparse(q_out, t_spec)["loss"]
                l_spec = (1.0 - args.cos_weight) * l_ent_q.mean() + args.cos_weight * l_cos_q.mean()

                l_rank = torch.zeros((), device=device, dtype=torch.float32)
                if d_out.shape[0] > 0:
                    rep_idx = torch.tensor(
                        [qi_i for qi_i, cnt in enumerate(d_counts) for _ in range(cnt)],
                        device=device,
                        dtype=torch.long,
                    )
                    l_ent_d = raw_model.entropy_loss_sparse(d_out, t_spec[rep_idx])["loss"]
                    r_terms = []
                    off = 0
                    for qi_i, cnt in enumerate(d_counts):
                        if cnt > 0:
                            gl_v = torch.cat([l_ent_q[qi_i : qi_i + 1], l_ent_d[off : off + cnt]], dim=0)
                            logits = (-gl_v / args.contr_tau).unsqueeze(0)
                            r_terms.append(
                                F.cross_entropy(logits, torch.zeros(1, device=device, dtype=torch.long))
                            )
                            off += cnt
                    if r_terms:
                        l_rank = torch.stack(r_terms).mean()

                loss = l_spec + args.contr_weight * l_rank
                if not torch.isfinite(loss):
                    loss = all_out.sum() * 0.0
                loss.backward()

                loss_s_acc += float(l_spec.item())
                loss_r_acc += float(l_rank.item())
                loss_ent_acc += float(l_ent_q.mean().item())
                loss_cos_acc += float(l_cos_q.mean().item())
            except RuntimeError as re_err:
                if "out of memory" in str(re_err).lower():
                    torch.cuda.empty_cache()
                    opt.zero_grad(set_to_none=True)
                    dummy = sum(p.sum() for p in all_trainable) * 0.0
                    dummy.backward()
                else:
                    raise

            torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            sched.step()
            ema.update(raw_model)
            n_st += 1

        dt_ep = time.time() - t_ep
        if rank == 0:
            print(
                f"[ep {ep:02d}/{epochs:02d}] spec={loss_s_acc/max(1,n_st):.4f} "
                f"(ent={loss_ent_acc/max(1,n_st):.4f} cos={loss_cos_acc/max(1,n_st):.4f}) "
                f"rank={loss_r_acc/max(1,n_st):.4f} | lr_g={opt.param_groups[0]['lr']:.2e} "
                f"lr_i={opt.param_groups[2]['lr']:.2e} | {dt_ep:.1f}s ({dt_ep/max(1,n_st)*1000:.0f} ms/st)",
                flush=True,
            )

        if args.smoke:
            live_backup = {k: v.detach().clone() for k, v in raw_model.state_dict().items()}
            raw_model.load_state_dict(ema.state_dict_for(raw_model), strict=True)
            ev_res, _ = evaluate_all_ddp_with_scores(raw_model, gl_runner, dc, device, rank, ws, val_jobs_sorted, eval_fz)
            raw_model.load_state_dict(live_backup, strict=True)
            if rank == 0:
                print(f"[smoke] PASS! comp={ev_res['comp_mrr']:.5f} enp={ev_res['val_enveda_np']['mrr']:.5f}", flush=True)
            break

        if ep % args.eval_every == 0 or ep == epochs:
            t_ev = time.time()
            live_backup = {k: v.detach().clone() for k, v in raw_model.state_dict().items()}
            raw_model.load_state_dict(ema.state_dict_for(raw_model), strict=True)
            ev_res, _ = evaluate_all_ddp_with_scores(raw_model, gl_runner, dc, device, rank, ws, val_jobs_sorted, eval_fz)
            raw_model.load_state_dict(live_backup, strict=True)
            del live_backup

            if rank == 0:
                row = {
                    "epoch": ep,
                    **ev_res,
                    "train_spec": round(loss_s_acc / max(1, n_st), 5),
                    "train_ent": round(loss_ent_acc / max(1, n_st), 5),
                    "train_cos": round(loss_cos_acc / max(1, n_st), 5),
                    "train_rank": round(loss_r_acc / max(1, n_st), 5),
                    "epoch_s": round(dt_ep, 1),
                    "eval_s": round(time.time() - t_ev, 1),
                }
                history.append(row)
                mark = ""
                if ev_res["comp_mrr"] > best_comp:
                    best_comp = ev_res["comp_mrr"]
                    best_enp_mrr = ev_res["val_enveda_np"]["mrr"]
                    best_epoch = ep
                    _save_fp16_ckpt(
                        ckpt_path,
                        ema.cpu_state_dict_for(raw_model),
                        base_hp,
                        args.val_fold,
                        best_epoch,
                        best_comp,
                        best_enp_mrr,
                    )
                    mark = " *BEST EMA FP16*"

                bm = ev_res["val_enveda_np"].get("by_mode", {})
                print(
                    f"  [eval ep {ep:02d}] comp={ev_res['comp_mrr']:.5f} | "
                    f"neg={ev_res['neg_np']['mrr']:.5f} na={ev_res['na_k']['mrr']:.5f} pos={ev_res['pos_np']['mrr']:.5f} | "
                    f"enp={ev_res['val_enveda_np']['mrr']:.5f} (pos={bm.get('pos_only',{}).get('mrr',0):.4f} "
                    f"neg={bm.get('neg_only',{}).get('mrr',0):.4f} dual={bm.get('dual_mode',{}).get('mrr',0):.4f}) "
                    f"({time.time()-t_ev:.1f}s){mark}",
                    flush=True,
                )
                metrics_path.write_text(
                    json.dumps(
                        {
                            "model": "GLACIER-PosNeg-v2",
                            "val_fold": args.val_fold,
                            "params": n_params,
                            "args": vars(args),
                            "extlib_audit": ext_stats,
                            "ep0_v1_baseline": ep0_res,
                            "best_epoch": best_epoch,
                            "best_comp_mrr": best_comp,
                            "best_val_enveda_np_mrr": best_enp_mrr,
                            "history": history,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
            if ws > 1:
                dist.barrier()

    # 7. Strict FP16 Checkpoint Verification + Final Eval from Reloaded FP16 Checkpoint
    if not args.smoke:
        if ws > 1:
            dist.barrier()
        if rank == 0:
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            bad = sum((~torch.isfinite(v.float())).sum().item() for v in ck["state_dict"].values() if v.is_floating_point())
            assert bad == 0, f"Found {bad} NaN/Inf values in {ckpt_path}!"
            float_dtypes = {str(v.dtype) for v in ck["state_dict"].values() if v.is_floating_point()}
            assert float_dtypes == {"torch.float16"}, f"Expected fp16 checkpoint, got {float_dtypes}"
            # Verify drop-in load via gl_runner.load_model (exact ace_infer.py path!)
            m_check = gl_runner.load_model(_tg.GLACIER_PKG, torch.device("cpu"), gl_runner.Log(quiet=True), ckpt=str(ckpt_path))
            del m_check
            raw_model.load_state_dict(
                {k: (v.float() if v.is_floating_point() else v) for k, v in ck["state_dict"].items()},
                strict=True,
            )
            print(
                f"[verify] {ckpt_path} PASS: weights_only=True, strict=True, gl_runner.load_model=OK, "
                f"dtypes={float_dtypes}, nan_inf=0, size={ckpt_path.stat().st_size/1e6:.2f} MB",
                flush=True,
            )
        if ws > 1:
            for pm in raw_model.parameters():
                dist.broadcast(pm.data, src=0)
            for bm_buf in raw_model.buffers():
                dist.broadcast(bm_buf.data, src=0)
            dist.barrier()

        final_eval, final_scores = evaluate_all_ddp_with_scores(
            raw_model, gl_runner, dc, device, rank, ws, val_jobs_sorted, eval_fz
        )
        if rank == 0:
            with open(preds_path, "wb") as f:
                pickle.dump({"panel_scores": final_scores, "eval": final_eval}, f, protocol=pickle.HIGHEST_PROTOCOL)

            summary = {
                "model": "GLACIER-PosNeg-v2",
                "val_fold": args.val_fold,
                "params": n_params,
                "args": vars(args),
                "ckpt_path": str(ckpt_path),
                "ckpt_size_mb": round(ckpt_path.stat().st_size / 1e6, 2),
                "preds_path": str(preds_path),
                "best_epoch": best_epoch,
                "train_time_s": round(time.time() - t_train, 1),
                "total_time_s": round(time.time() - t_start, 1),
                "extlib_audit": ext_stats,
                "ep0_v1_baseline": ep0_res,
                "verification": {
                    "weights_only": True,
                    "strict": True,
                    "gl_runner_load_ok": True,
                    "fp16_only": True,
                    "nan_inf_count": 0,
                },
                "standalone_best_fp16": final_eval,
                "history": history,
            }
            metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print(
                f"\n[DONE] GLACIER-PosNeg v2 Fold-{args.val_fold} | ckpt={summary['ckpt_size_mb']} MB | "
                f"best_ep={best_epoch} | comp={final_eval['comp_mrr']:.5f} (v1={ep0_res['comp_mrr']:.5f}) | "
                f"neg={final_eval['neg_np']['mrr']:.5f} | na={final_eval['na_k']['mrr']:.5f} | "
                f"pos={final_eval['pos_np']['mrr']:.5f} | enp={final_eval['val_enveda_np']['mrr']:.5f} "
                f"(v1={ep0_res['val_enveda_np']['mrr']:.5f}) | total={summary['total_time_s']}s",
                flush=True,
            )

    if ws > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
