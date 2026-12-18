#!/usr/bin/env python3
"""IsomerCross-Pro v2 (Fold 0 Pilot): Augmented with 100% NIST-Free ExtLib-Mega-Clean (Strictly 0%-Leak).

Warm-starts from IsomerCross-Pro v1 Fold 0 (`isomercross_pro_fold0_fp16.pt`), preserving the EXACT
21.48M-param `IsomerCrossPro` architecture for 1:1 drop-in FP16 replacement (~43 MB, zero extra
Kaggle latency) in `ace_infer.py`.

Strict 0%-Leak Filter (NON-NEGOTIABLE):
  Excludes EVERY molecule whose canon_ik14 OR raw ik14 appears in ANY Fold-0 / val set:
    1. packed_spectra/unique_canon_mols.parquet: fold == val_fold OR is_enveda_np == True
    2. identity-disjoint-folds/structures.parquet: fold_identity == val_fold (raw + mapped canon_ik14)
    3. data_cache_fold{k}.pkl: all true_ik14 in vg_neg, vg_na, vg_pos, vg_enveda_np
    4. val_enveda_np_gt.parquet, val_fold0_np_gt.parquet, val_fold0_timstof_gt.parquet
    5. oof_clean_8fam_v10_fold0.parquet (clean223 + val_enveda_np)
  All keys bidirectionally expanded via unique_mols_canon.parquet & train_meta_canon.parquet.
  Asserts len(ext_ik14 & all_excl) == 0 and len(ext_raw_ik14 & all_excl) == 0 before training starts.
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
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, IterableDataset

warnings.filterwarnings("ignore")

sys.path.insert(0, "/workspace/casmi26/src/models")
import train_isomercross_pro as _icx
import train_iceberg_posneg as _ti

SEED = 20261209
ROOT = Path("/workspace/casmi26")
CACHE_F0 = ROOT / "checkpoints" / "glacier_posneg" / "fold0" / "data_cache_fold0.pkl"
V1_CKPT_F0 = ROOT / "submit" / "models_pkg_v5" / "isomercross_pro_fold0_fp16.pt"
EXTLIB_P = ROOT / "external" / "extlib_mega" / "extlib_mega_clean.parquet"
UNIQ_CANON_P = ROOT / "data" / "packed_spectra" / "unique_canon_mols.parquet"
UNIQ_MOLS_CANON_P = ROOT / "data" / "unique_mols_canon.parquet"
TRAIN_META_CANON_P = ROOT / "data" / "train_meta_canon.parquet"
STRUCTURES_P = ROOT / "external" / "kaggle_assets" / "identity-disjoint-folds" / "structures.parquet"
NP_TABLE_P = ROOT / "external" / "kaggle_assets" / "dmitriigluzdov_casmi26-natural-product-knowledge-table" / "natural_products.parquet"
VAL_ENVEDA_GT_P = ROOT / "data" / "cv_benchmark" / "val_enveda_np_gt.parquet"
VAL_FOLD0_NP_GT_P = ROOT / "data" / "cv_benchmark" / "val_fold0_np_gt.parquet"
VAL_FOLD0_TS_GT_P = ROOT / "data" / "cv_benchmark" / "val_fold0_timstof_gt.parquet"
OOF_CLEAN_P = ROOT / "checkpoints" / "meta_ranker" / "oof_clean_8fam_v10_fold0.parquet"
OUT_DIR_DEFAULT = ROOT / "checkpoints" / "isomercross_pro_v2" / "fold0"

RARE_NEG_ADDUCTS = {"[M+CHO2]-", "[M+Cl]-", "[M-H2O-H]-"}
RARE_POS_ADDUCTS = {"[M+NH4]+", "[M-H2O+H]+", "[M-H4O2+H]+"}

CE_BIN_TO_EV = {0: 15.0, 1: 25.0, 2: 40.0, 3: 60.0}
VALID_ATOMS = {1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 34, 35, 53}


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


def build_strict_val_exclusion_set(dc: dict[str, Any], val_fold: int = 0) -> tuple[set[str], set[str], dict[str, int]]:
    """Build complete union of ALL held-out canon_ik14 and raw ik14 across Fold-k & ALL benchmarks.

    Returns:
      - all_excl: full union (packed fold==k | is_enveda_np | fold_identity==k | dc val | clean223 | val_enveda_np | val_fold0_np | val_fold0_timstof, bidirectionally expanded)
      - core_val_excl: union of fold_identity==k | is_enveda_np | dc val | clean223 | val_enveda_np (strictly 0-overlap against core train_records)
      - stats: detailed audit counts
    """
    uc = pd.read_parquet(UNIQ_CANON_P, columns=["canon_ik14", "fold", "is_enveda_np"])
    excl_packed_fk = set(uc.loc[(uc["fold"] == val_fold) | (uc["is_enveda_np"]), "canon_ik14"].astype(str).str[:14])
    excl_enp_flag = set(uc.loc[uc["is_enveda_np"], "canon_ik14"].astype(str).str[:14])

    st = pd.read_parquet(STRUCTURES_P, columns=["inchikey14", "fold_identity"])
    excl_gluz_raw_fk = set(st.loc[st["fold_identity"] == val_fold, "inchikey14"].astype(str).str[:14])

    umc = pd.read_parquet(UNIQ_MOLS_CANON_P, columns=["orig_inchikey14", "canon_ik14"])
    umc_orig = umc["orig_inchikey14"].astype(str).str[:14]
    umc_canon = umc["canon_ik14"].astype(str).str[:14]

    tmc = pd.read_parquet(TRAIN_META_CANON_P, columns=["inchikey14", "canon_ik14"]).drop_duplicates()
    tmc_orig = tmc["inchikey14"].astype(str).str[:14]
    tmc_canon = tmc["canon_ik14"].astype(str).str[:14]

    def _expand_bidir(keys: set[str]) -> set[str]:
        extra = (
            set(tmc_canon[tmc_orig.isin(keys)])
            | set(tmc_orig[tmc_canon.isin(keys)])
            | set(umc_canon[umc_orig.isin(keys)])
            | set(umc_orig[umc_canon.isin(keys)])
        )
        return keys | extra

    excl_gluz_fk = _expand_bidir(excl_gluz_raw_fk)

    dc_val_iks: set[str] = set()
    for k in ("vg_neg", "vg_na", "vg_pos", "vg_enveda_np"):
        for gid, _, _, cands in dc[k]:
            dc_val_iks.add(str(cands[0][0])[:14])
            if k != "vg_enveda_np":
                dc_val_iks.add(str(gid)[:14])

    enp_gt_iks: set[str] = set()
    if VAL_ENVEDA_GT_P.exists():
        enp_gt_iks = set(pd.read_parquet(VAL_ENVEDA_GT_P, columns=["canon_ik14"])["canon_ik14"].astype(str).str[:14])

    f0_np_iks: set[str] = set()
    if val_fold == 0 and VAL_FOLD0_NP_GT_P.exists():
        f0_np_iks = set(pd.read_parquet(VAL_FOLD0_NP_GT_P, columns=["canon_ik14"])["canon_ik14"].astype(str).str[:14])

    f0_ts_iks: set[str] = set()
    if val_fold == 0 and VAL_FOLD0_TS_GT_P.exists():
        f0_ts_iks = set(pd.read_parquet(VAL_FOLD0_TS_GT_P, columns=["canon_ik14"])["canon_ik14"].astype(str).str[:14])

    clean223_iks: set[str] = set()
    if val_fold == 0 and OOF_CLEAN_P.exists():
        df_c = pd.read_parquet(OOF_CLEAN_P, columns=["true_ik14"])
        clean223_iks = set(df_c["true_ik14"].astype(str).str[:14])

    core_val_excl = _expand_bidir(excl_gluz_fk | excl_enp_flag | dc_val_iks | enp_gt_iks | clean223_iks)
    all_excl = _expand_bidir(core_val_excl | excl_packed_fk | f0_np_iks | f0_ts_iks)

    stats = {
        "val_fold": int(val_fold),
        "packed_fk_and_enp": len(excl_packed_fk),
        "gluz_raw_fk": len(excl_gluz_raw_fk),
        "gluz_expanded_fk": len(excl_gluz_fk),
        "dc_val_iks": len(dc_val_iks),
        "val_enveda_np_gt_iks": len(enp_gt_iks),
        "val_fold0_np_gt_iks": len(f0_np_iks),
        "val_fold0_timstof_gt_iks": len(f0_ts_iks),
        "clean223_and_oof_iks": len(clean223_iks),
        "core_val_excl_total": len(core_val_excl),
        "union_total": len(all_excl),
    }
    return all_excl, core_val_excl, stats


def build_clean_extlib_records(
    dc: dict[str, Any],
    val_fold: int = 0,
    max_ha: int = 84,
    cap_neg: int = 6,
    cap_na: int = 6,
    cap_pos: int = 4,
    n_workers: int = 24,
) -> tuple[list[tuple], dict[str, list[tuple[str, str]]], dict[str, Any]]:
    """Load, strictly 0%-leak filter, diversify, and format ExtLib-Mega-Clean for IsomerCross-Pro v2."""
    t0 = time.time()
    all_excl, core_val_excl, excl_stats = build_strict_val_exclusion_set(dc, val_fold=val_fold)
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
    cik_s = ext["canon_ik14"].astype(str).str[:14]
    leaked_mask = cik_s.isin(all_excl)
    n_leaked_rows = int(leaked_mask.sum())
    n_leaked_mols = int(cik_s[leaked_mask].nunique())
    ext = ext.loc[~leaked_mask].copy()

    # 2. Supported IsomerCross-Pro 10 adducts (exact ADDUCT_TO_ID parity!)
    ext["ad_norm"] = ext["adduct"].astype(str).str.strip().map(lambda a: _icx.ADDUCT_ALIAS.get(a, a))
    ext = ext[ext["ad_norm"].isin(_icx.ADDUCT_TO_ID)].copy()
    ext["instr_tok"] = ext["instrument"].map(_map_instr)

    # 3. Parallel RDKit validation + raw_ik14 double-check (catches ANY tautomer/stereo alias!)
    uniq_df = ext.drop_duplicates("canon_ik14")[["canon_ik14", "canon_smiles", "formula"]].reset_index(drop=True)
    items = [(str(r.canon_ik14)[:14], str(r.canon_smiles), max_ha) for r in uniq_df.itertuples(index=False)]
    chunk_sz = max(512, len(items) // max(1, n_workers * 4))
    chunks = [items[i : i + chunk_sz] for i in range(0, len(items), chunk_sz)]
    valid_map: dict[str, tuple[str, str, str, bool]] = {}  # canon_ik14 -> (csmi, raw_ik, form, is_np)
    n_raw_ik_leaks = 0
    form_lookup = dict(zip(uniq_df["canon_ik14"].astype(str).str[:14], uniq_df["formula"].astype(str)))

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
                valid_map[cik] = (csmi, raw_ik, form_lookup[cik], is_np)

    ext["cik14"] = ext["canon_ik14"].astype(str).str[:14]
    ext = ext[ext["cik14"].isin(valid_map)].copy().reset_index(drop=True)

    # 4. Diverse per-molecule capping by adduct group (neg / na_k / pos)
    is_neg = ext["ad_norm"].isin(_icx.NEG_ADDUCTS)
    is_na = ext["ad_norm"].isin(_icx.NA_ADDUCTS)
    is_pos = (~is_neg) & (~is_na)

    def _diverse_cap(sub: pd.DataFrame, cap: int) -> list[int]:
        if len(sub) == 0:
            return []
        sub_s = sub.assign(
            _has_ce=(sub["ce_bin"] >= 0).astype(np.int8),
            _is_qtof=(sub["instr_tok"] == "QTOF").astype(np.int8),
        ).sort_values(["cik14", "_has_ce", "_is_qtof"], ascending=[True, False, False])
        is_first = ~sub_s.duplicated(["cik14", "ad_norm", "ce_bin", "instr_tok", "source_bundle"])
        sub_s = sub_s.assign(_prio=is_first.astype(np.int8)).sort_values(
            ["cik14", "_prio", "_has_ce", "_is_qtof"], ascending=[True, False, False, False]
        )
        return sub_s.groupby("cik14", sort=False).head(cap).index.tolist()

    sel_idx = sorted(set(
        _diverse_cap(ext.loc[is_neg], cap_neg)
        + _diverse_cap(ext.loc[is_na], cap_na)
        + _diverse_cap(ext.loc[is_pos], cap_pos)
    ))
    ext = ext.loc[sel_idx].reset_index(drop=True)

    # 5. Convert to exact train_records tuple format:
    #    (ik, csmi, form, ad, ce_float, instr, peaks, bucket, weight)
    #    ce_float == -1.0 sentinel => sample timsTOF-like CE dynamically in dataset!
    ext_records: list[tuple] = []
    ext_isomers: dict[str, dict[str, str]] = collections.defaultdict(dict)
    ext_ik_set: set[str] = set()
    ext_raw_ik_set: set[str] = set()
    bucket_counts = collections.Counter()
    pol_counts = collections.Counter()

    for r in ext.itertuples(index=False):
        cik = str(r.cik14)
        csmi, raw_ik, form, is_np = valid_map[cik]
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

        if ad in _icx.NEG_ADDUCTS:
            bucket = 0 if is_np else 1
            base_w = 1.65 if ad in RARE_NEG_ADDUCTS else 1.15
            w = base_w * novel_mult
            pol_counts["neg"] += 1
        elif ad in _icx.NA_ADDUCTS:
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
        ext_raw_ik_set.add(raw_ik)
        ext_isomers[form][cik] = csmi
        bucket_counts[bucket] += 1

    # HARD ZERO-LEAK ASSERTIONS (NON-NEGOTIABLE)
    overlap_ext_canon = ext_ik_set & all_excl
    overlap_ext_raw = ext_raw_ik_set & all_excl
    assert len(overlap_ext_canon) == 0, f"CRITICAL EXTLIB CANON LEAK: {len(overlap_ext_canon)}!"
    assert len(overlap_ext_raw) == 0, f"CRITICAL EXTLIB RAW LEAK: {len(overlap_ext_raw)}!"

    # Also verify core train_records has 0 overlap with core_val_excl (fold_identity==k, is_enveda_np, clean223, val_enveda_np, dc val)
    core_ik_set = {str(r[0])[:14] for r in dc["train_records"]}
    overlap_core_val = core_ik_set & core_val_excl
    assert len(overlap_core_val) == 0, f"CRITICAL CORE TRAIN LEAK vs fold_identity=={val_fold}/enp/clean223: {len(overlap_core_val)}!"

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
        "verified_extlib_all_val_canon_overlap": len(overlap_ext_canon),
        "verified_extlib_all_val_raw_overlap": len(overlap_ext_raw),
        "verified_core_fold0_enp_clean223_overlap": len(overlap_core_val),
        "build_s": round(time.time() - t0, 1),
    }
    ext_iso_lists = {f: list(d.items()) for f, d in ext_isomers.items()}
    return ext_records, ext_iso_lists, stats


class IsomerCrossV2Dataset(IterableDataset):
    """Balanced 6-bucket multi-spectrum dataset with ExtLib-Mega-Clean + dynamic CE diversity."""

    def __init__(
        self,
        train_records,
        idx_by_bucket,
        cdf_by_bucket,
        train_isomers,
        bucket_probs,
        n_cands: int = 8,
        batch_queries: int = 16,
        steps_per_epoch: int = 450,
        rank: int = 0,
        world_size: int = 1,
        base_seed: int = SEED,
        ce_jitter_prob: float = 0.35,
    ):
        super().__init__()
        self.recs = train_records
        self.n_cands = n_cands
        self.batch_queries = batch_queries
        self.steps_per_epoch = steps_per_epoch
        self.rank = rank
        self.world_size = world_size
        self.base_seed = base_seed
        self.ce_jitter_prob = ce_jitter_prob
        self.epoch = 0
        self._iter_calls = 0

        self.mol_recs: dict[str, list[int]] = collections.defaultdict(list)
        self.mol_cat_recs: dict[tuple[str, int], list[int]] = collections.defaultdict(list)
        tr_iks: set[str] = set()
        for i, r in enumerate(train_records):
            ik, ad = r[0], _icx.norm_adduct(r[3])
            tr_iks.add(ik)
            self.mol_recs[ik].append(i)
            self.mol_cat_recs[(ik, _icx.ad_category(ad))].append(i)

        # Split each formula pool into in-library isomers (also seen as positives!) vs COCONUT-only
        self.lib_pool: dict[str, list[tuple[str, str]]] = {}
        self.coco_pool: dict[str, list[tuple[str, str]]] = {}
        valid_forms: set[str] = set()
        for form, items in train_isomers.items():
            seen, lp, cp = set(), [], []
            for ik, smi in items:
                if ik in seen:
                    continue
                seen.add(ik)
                (lp if ik in tr_iks else cp).append((ik, smi))
            if len(lp) + len(cp) >= 2:
                self.lib_pool[form], self.coco_pool[form] = lp, cp
                valid_forms.add(form)

        self.valid_idx, self.valid_cdf = {}, {}
        for b in range(6):
            idxs, cdf = idx_by_bucket[b], cdf_by_bucket[b]
            if len(idxs) == 0:
                self.valid_idx[b], self.valid_cdf[b] = np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
                continue
            w = np.diff(np.concatenate(([0.0], cdf)))
            ki, kw = [], []
            for pos, rec_i in enumerate(idxs):
                if train_records[rec_i][2] in valid_forms:
                    ki.append(rec_i)
                    kw.append(w[pos])
            kw_a = np.asarray(kw, dtype=np.float64)
            kw_a /= max(kw_a.sum(), 1e-12)
            self.valid_idx[b], self.valid_cdf[b] = np.asarray(ki, dtype=np.int64), np.cumsum(kw_a)

        probs = np.asarray(bucket_probs, dtype=np.float64)
        self.avail_b = [b for b in range(6) if len(self.valid_idx[b]) > 0 and probs[b] > 0]
        p = np.asarray([probs[b] for b in self.avail_b], dtype=np.float64)
        self.b_cdf = np.cumsum(p / p.sum())

    def set_epoch(self, ep: int):
        self.epoch = ep

    def _sample_query(self, rng: np.random.Generator):
        unk_ce_choices = (20.0, 30.0, 30.0, 40.0, 50.0)
        for _ in range(16):
            b = self.avail_b[min(int(np.searchsorted(self.b_cdf, rng.random())), len(self.avail_b) - 1)]
            pos = min(int(np.searchsorted(self.valid_cdf[b], rng.random())), len(self.valid_idx[b]) - 1)
            rec_i = int(self.valid_idx[b][pos])
            ik, csmi, form, ad_raw, ce, instr, peaks = self.recs[rec_i][:7]
            lib_d = [smi for (dik, smi) in self.lib_pool.get(form, ()) if dik != ik]
            coco_d = [smi for (dik, smi) in self.coco_pool.get(form, ()) if dik != ik]
            if lib_d or coco_d:
                break

        true_feat = _icx.featurize_candidate(csmi)
        exact_mw = true_feat["exact_mw"]

        # Multi-spectrum bundling (1..6 spectra)
        u_s = rng.random()
        n_sp = 1 if u_s < 0.25 else (int(rng.integers(2, 5)) if u_s < 0.75 else int(rng.integers(4, _icx.MAX_SPECS + 1)))
        cat = _icx.ad_category(_icx.norm_adduct(ad_raw))
        cand_recs = self.mol_cat_recs[(ik, cat)] if rng.random() < 0.60 else self.mol_recs[ik]
        chosen = [rec_i]
        if n_sp > 1 and len(cand_recs) > 1:
            others = [x for x in cand_recs if x != rec_i]
            chosen.extend(rng.choice(others, size=min(n_sp - 1, len(others)), replace=False).tolist())

        spec_list = []
        for ri in chosen:
            _, _, _, r_ad, r_ce, r_in, r_pk = self.recs[ri][:7]
            nad = _icx.norm_adduct(r_ad)
            ce_f = float(r_ce)
            if ce_f < 0.0:
                ce_f = unk_ce_choices[int(rng.integers(0, len(unk_ce_choices)))]
            elif self.ce_jitter_prob > 0.0 and float(rng.random()) < self.ce_jitter_prob:
                ce_f = float(np.clip(ce_f + float(rng.uniform(-5.0, 5.0)), 5.0, 100.0))
            spec_list.append((nad, ce_f, r_in, exact_mw + _icx.ADDUCT_SHIFT[nad], r_pk))
        spec_pack = _icx.encode_spectra_pack(spec_list, augment=True, rng=rng)

        # Prioritize in-library same-formula isomers (kills library-vs-COCONUT prior!)
        need = self.n_cands - 1
        max_lib = 6 if rng.random() < 0.85 else 4
        n_lib = min(len(lib_d), max_lib, need)
        sel_smis = [lib_d[j] for j in rng.choice(len(lib_d), size=n_lib, replace=False)] if n_lib > 0 else []
        rem = need - len(sel_smis)
        if rem > 0 and coco_d:
            n_co = min(len(coco_d), rem)
            sel_smis.extend(coco_d[j] for j in rng.choice(len(coco_d), size=n_co, replace=False))
        rem2 = need - len(sel_smis)
        if rem2 > 0 and len(lib_d) > n_lib:
            used = set(sel_smis)
            extra = [s for s in lib_d if s not in used]
            if extra:
                sel_smis.extend(extra[j] for j in rng.choice(len(extra), size=min(len(extra), rem2), replace=False))

        cand_feats = [true_feat] + [_icx.featurize_candidate(s) for s in sel_smis]
        cand_valid = np.zeros(self.n_cands, dtype=np.bool_)
        cand_valid[: len(cand_feats)] = True
        while len(cand_feats) < self.n_cands:
            cand_feats.append(true_feat)
        return spec_pack, cand_feats, cand_valid

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        wid, nw = (wi.id, wi.num_workers) if wi else (0, 1)
        torch.set_num_threads(1)
        self._iter_calls += 1
        rng = np.random.default_rng(self.base_seed + self._iter_calls * 10007 + self.epoch * 99991 + self.rank * 997 + wid * 31)
        for _ in range((self.steps_per_epoch + nw - 1) // nw):
            sp_list, cf_list, cv_list = [], [], []
            for _q in range(self.batch_queries):
                sp, cf, cv = self._sample_query(rng)
                sp_list.append(sp)
                cf_list.extend(cf)
                cv_list.append(cv)
            yield _icx._collate_batch(sp_list, cf_list, cv_list)


@torch.no_grad()
def verify_ckpt_and_t4_fp16(ckpt_path: Path, dc: dict[str, Any], device: torch.device) -> dict[str, Any]:
    """Strict checkpoint verification: weights_only=True, strict=True, fp16-only, 0 NaN/Inf, ace_infer load, T4 FP16 autocast."""
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    sd = ck["state_dict"]
    float_dtypes = {str(v.dtype) for v in sd.values() if v.is_floating_point()}
    assert float_dtypes == {"torch.float16"}, f"Expected fp16-only weights, got {float_dtypes}"
    bad = sum((~torch.isfinite(v.float())).sum().item() for v in sd.values() if v.is_floating_point())
    assert bad == 0, f"Found {bad} NaN/Inf values in {ckpt_path}!"

    # 1. Load into train_isomercross_pro.IsomerCrossPro (strict=True)
    m_train = _icx.IsomerCrossPro(**ck["config"])
    m_train.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}, strict=True)
    m_train = m_train.to(device).eval()

    # 2. Load via production ace_infer.load_isomercross_checkpoint (strict=True)
    sys.path.insert(0, str(ROOT / "submit" / "models_pkg_v5"))
    import ace_infer
    m_ace = ace_infer.load_isomercross_checkpoint(str(ckpt_path), device)

    # 3. T4 FP16 autocast numerical sanity check on real vg_enveda_np queries
    test_groups = dc["vg_enveda_np"][:8]
    diffs_fp16_vs_fp32 = []
    diffs_ace_vs_train = []
    n_scores_checked = 0
    for gid, _, recs, cands in test_groups:
        cf = [_icx.featurize_candidate(csmi) for _, csmi in cands]
        mw = cf[0]["exact_mw"]
        sp = _icx._make_spec_chunks(recs, mw)[0]
        sp_b = {k: torch.from_numpy(v).unsqueeze(0).to(device) for k, v in sp.items()}
        cand_b = _icx._to_dev(
            {
                k: torch.from_numpy(np.stack([c[k] for c in cf], axis=0))
                if isinstance(cf[0][k], np.ndarray)
                else torch.tensor([c[k] for c in cf], dtype=torch.long)
                for k in ("n_atoms", "atom_z", "atom_f", "bond", "spd", "n_cleave", "cleave_mass", "cleave_f", "cleave_ep", "fp")
            },
            device,
        )
        C = len(cf)
        with torch.amp.autocast("cuda", enabled=False):
            out_fp32 = m_train(sp_b, cand_b, n_cands=C).float()
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out_fp16 = m_train(sp_b, cand_b, n_cands=C).float()
            out_ace_fp16 = m_ace(sp_b, cand_b, n_cands=C).float()
        assert torch.isfinite(out_fp16).all(), f"Non-finite output under FP16 autocast for {gid}!"
        assert torch.isfinite(out_ace_fp16).all(), f"Non-finite output in ace_infer FP16 autocast for {gid}!"
        diffs_fp16_vs_fp32.append(float((out_fp16 - out_fp32).abs().max().item()))
        diffs_ace_vs_train.append(float((out_ace_fp16 - out_fp16).abs().max().item()))
        n_scores_checked += C

    del m_train, m_ace
    torch.cuda.empty_cache()

    res = {
        "weights_only": True,
        "strict": True,
        "ace_infer_load_ok": True,
        "fp16_only": True,
        "nan_inf_count": 0,
        "t4_fp16_autocast_finite": True,
        "t4_fp16_scores_checked": n_scores_checked,
        "max_abs_diff_fp16_vs_fp32": round(max(diffs_fp16_vs_fp32), 5),
        "max_abs_diff_ace_vs_train_fp16": round(max(diffs_ace_vs_train), 5),
        "ckpt_size_mb": round(ckpt_path.stat().st_size / 1e6, 2),
    }
    return res


def parse_args():
    p = argparse.ArgumentParser(description="Train IsomerCross-Pro v2 Fold k (ExtLib-Mega-Clean 0%-Leak Augmented)")
    p.add_argument("--val-fold", type=int, default=0)
    p.add_argument("--out-dir", type=str, default=str(OUT_DIR_DEFAULT))
    p.add_argument("--warm-start", type=str, default=str(V1_CKPT_F0))
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--steps-per-epoch", type=int, default=450)
    p.add_argument("--eval-every", type=int, default=2)
    p.add_argument("--batch-queries", type=int, default=16)
    p.add_argument("--n-cands", type=int, default=8)
    p.add_argument("--lr", type=float, default=1.2e-4)
    p.add_argument("--wd", type=float, default=0.02)
    p.add_argument("--ema-decay", type=float, default=0.996)
    p.add_argument("--num-workers", type=int, default=6)
    p.add_argument("--bucket-probs", type=str, default="0.30,0.15,0.20,0.14,0.16,0.05")
    p.add_argument("--max-ha", type=int, default=84)
    p.add_argument("--ce-jitter-prob", type=float, default=0.35)
    p.add_argument("--smoke", action="store_true")
    return p.parse_args()


def _save_fp16_ckpt(
    ckpt_path: Path,
    ema_model: nn.Module,
    val_fold: int,
    epoch: int,
    comp_mrr: float,
    ev: dict[str, Any],
):
    tmp_p = ckpt_path.with_suffix(".tmp.pt")
    torch.save(
        {
            "model_type": "IsomerCross-Pro",
            "version": "v2_extlib_mega_clean",
            "val_fold": int(val_fold),
            "exclude_enveda_np": True,
            "config": ema_model.cfg,
            "state_dict": {
                k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu())
                for k, v in ema_model.state_dict().items()
            },
            "epoch": int(epoch),
            "comp_mrr": float(comp_mrr),
            "metrics": ev,
        },
        tmp_p,
    )
    os.replace(tmp_p, ckpt_path)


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

    out_dir = Path(args.out_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"[init] IsomerCross-Pro v2 (ExtLib-Mega-Clean 0%-Leak Pilot) | fold={vf} | ws={ws} | "
            f"GPU={torch.cuda.get_device_name(device)} | warm_start={args.warm_start}",
            flush=True,
        )
    if ws > 1:
        dist.barrier()

    # 1. Load Fold-0 leak-free data_cache_fold0.pkl
    t_d0 = time.time()
    assert CACHE_F0.exists(), f"Missing base cache {CACHE_F0}"
    gc.disable()
    with open(CACHE_F0, "rb") as f:
        dc = pickle.load(f)
    gc.enable()

    vg_foldk_enveda_np = None
    if rank == 0:
        vg_foldk_enveda_np, foldk_enp_audit = _ti.build_foldk_enveda_np_subset(
            vg_enveda_np=dc["vg_enveda_np"],
            val_fold=vf,
            train_records=dc["train_records"],
        )

    # 2. Build clean 0%-leak ExtLib-Mega-Clean payload ONCE on rank 0, share via tmp file, delete immediately!
    tmp_ext_p = out_dir / f"_tmp_extlib_f{vf}_icx_clean.pkl"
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

    if rank == 0:
        b_cnts = {b: len(idx_by_bucket[b]) for b in range(6)}
        print(
            f"[data] Merged dataset ready in {time.time() - t_d0:.1f}s | core={n_core:,} + extlib={len(all_records)-n_core:,} "
            f"= TOTAL {len(all_records):,} | buckets={b_cnts} | iso_added={n_iso_added:,}",
            flush=True,
        )

    # 4. Build EXACT drop-in IsomerCrossPro model & warm-start from Fold-0 v1
    ws_ck = torch.load(args.warm_start, map_location="cpu", weights_only=True)
    ws_cfg = dict(ws_ck["config"])
    model = _icx.IsomerCrossPro(**ws_cfg).to(device)
    ws_sd = {k: (v.float() if v.is_floating_point() else v) for k, v in ws_ck["state_dict"].items()}
    model.load_state_dict(ws_sd, strict=True)
    n_params = sum(p.numel() for p in model.parameters())
    if rank == 0:
        print(
            f"[warm-start] Loaded {args.warm_start} (strict=True, params={n_params:,} ({n_params/1e6:.2f}M), "
            f"v1_ep={ws_ck.get('epoch')}, v1_comp={ws_ck.get('comp_mrr')})",
            flush=True,
        )

    ema_model = copy.deepcopy(model).eval()
    for pe in ema_model.parameters():
        pe.requires_grad_(False)
    ddp_model = DDP(model, device_ids=[lrank], find_unused_parameters=False) if ws > 1 else model

    # Epoch-0 baseline parity check
    t_ev0 = time.time()
    ev0, _ = _icx.evaluate_all_ddp(ema_model, dc, device, rank, ws, with_breakdown=True, vg_foldk_enveda_np=vg_foldk_enveda_np)
    if rank == 0:
        bm0 = ev0["val_enveda_np"].get("by_mode", {})
        print(
            f"  [eval ep 00 (v1 base, {time.time()-t_ev0:.1f}s)] comp={ev0['comp_mrr']:.5f} | "
            f"neg={ev0['neg_np']['mrr']:.5f} (r1={ev0['neg_np']['r1']:.4f}) | "
            f"na={ev0['na_k']['mrr']:.5f} (r1={ev0['na_k']['r1']:.4f}) | "
            f"pos={ev0['pos_np']['mrr']:.5f} (r1={ev0['pos_np']['r1']:.4f}) | "
            f"enp={ev0['val_enveda_np']['mrr']:.5f} (pos={bm0.get('pos_only',{}).get('mrr',0):.4f} "
            f"neg={bm0.get('neg_only',{}).get('mrr',0):.4f} dual={bm0.get('dual_mode',{}).get('mrr',0):.4f})",
            flush=True,
        )

    epochs = 1 if args.smoke else args.epochs
    steps_per_epoch = 6 if args.smoke else args.steps_per_epoch
    bucket_probs = [float(x) for x in args.bucket_probs.split(",")]
    ds = IsomerCrossV2Dataset(
        all_records, idx_by_bucket, cdf_by_bucket, merged_isomers,
        bucket_probs=bucket_probs,
        n_cands=args.n_cands, batch_queries=args.batch_queries, steps_per_epoch=steps_per_epoch,
        rank=rank, world_size=ws, base_seed=SEED + 7777 + vf * 1337,
        ce_jitter_prob=args.ce_jitter_prob,
    )
    loader = DataLoader(
        ds, batch_size=None, num_workers=args.num_workers, pin_memory=True,
        prefetch_factor=2 if args.num_workers > 0 else None,
        persistent_workers=(args.num_workers > 0 and not args.smoke),
    )

    total_steps = epochs * steps_per_epoch
    warmup_steps = min(steps_per_epoch, max(1, total_steps // 12))
    decay_p, nodecay_p = [], []
    for name, param in ddp_model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim <= 1 or name.endswith("bias") or "norm" in name.lower() or "emb" in name.lower():
            nodecay_p.append(param)
        else:
            decay_p.append(param)
    opt = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": args.wd}, {"params": nodecay_p, "weight_decay": 0.0}],
        lr=args.lr,
        betas=(0.9, 0.98),
    )

    def lr_lambda(s: int) -> float:
        if s < warmup_steps:
            return float(s + 1) / float(warmup_steps)
        prog = (s - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    ckpt_path = out_dir / f"isomercross_pro_v2_fold{vf}_fp16.pt"
    preds_path = out_dir / f"val_preds_isomercross_v2_fold{vf}.pkl"
    metrics_path = out_dir / "metrics.json"

    history: list[dict[str, Any]] = []
    best_comp = -1.0
    best_epoch = 0
    global_step = 0
    t_train = time.time()

    for ep in range(1, epochs + 1):
        ds.set_epoch(ep)
        ddp_model.train()
        ep_l = ep_r = ep_f = ep_s = ep_acc = 0.0
        n_st = 0
        t_ep = time.time()

        for step_i, (spec_cpu, cand_cpu, cvalid_cpu) in enumerate(loader):
            if step_i >= steps_per_epoch:
                break
            spec_b, cand_b = _icx._to_dev(spec_cpu, device), _icx._to_dev(cand_cpu, device)
            cvalid_b = cvalid_cpu.to(device, non_blocking=True)
            true_fp = cand_b["fp"][0::args.n_cands]

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, fp_lg, s_swap, u_pos, v_pos = ddp_model(spec_b, cand_b, n_cands=args.n_cands, return_aux=True)
            loss, r_l, f_l, s_l = _icx.compute_total_loss(logits, cvalid_b, fp_lg, true_fp, s_swap, u_pos, v_pos)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), 1.0)
            opt.step()
            sched.step()
            global_step += 1
            # Smooth warm-start EMA: offset by 500 so decay starts >= 0.982
            _icx.update_ema(ema_model, model, global_step + 500, max_decay=args.ema_decay)

            with torch.no_grad():
                ep_acc += float((logits.masked_fill(~cvalid_b, -1e9).argmax(dim=-1) == 0).float().mean().item())
                ep_l += float(loss.item())
                ep_r += float(r_l.item())
                ep_f += float(f_l.item())
                ep_s += float(s_l.item())
                n_st += 1

        dt_ep = time.time() - t_ep
        if rank == 0:
            print(
                f"[ep {ep:02d}/{epochs:02d}] tot={ep_l/n_st:.4f} rank={ep_r/n_st:.4f} fp={ep_f/n_st:.4f} sym={ep_s/n_st:.4f} | "
                f"tr_r1={ep_acc/n_st:.4f} | lr={sched.get_last_lr()[0]:.2e} | {dt_ep:.1f}s ({dt_ep/n_st*1000:.0f} ms/st)",
                flush=True,
            )

        if args.smoke:
            ev, _ = _icx.evaluate_all_ddp(ema_model, dc, device, rank, ws, vg_foldk_enveda_np=vg_foldk_enveda_np)
            if rank == 0:
                print(
                    f"[smoke] PASS! comp={ev['comp_mrr']:.5f} | neg={ev['neg_np']['mrr']:.5f} | na={ev['na_k']['mrr']:.5f} | "
                    f"pos={ev['pos_np']['mrr']:.5f} | enp={ev['val_enveda_np']['mrr']:.5f}",
                    flush=True,
                )
            break

        if ep % args.eval_every == 0 or ep == epochs:
            t_ev = time.time()
            ev, _ = _icx.evaluate_all_ddp(ema_model, dc, device, rank, ws, vg_foldk_enveda_np=vg_foldk_enveda_np)
            if rank == 0:
                history.append({
                    "epoch": ep,
                    "train_loss": round(ep_l / n_st, 5),
                    "rank_loss": round(ep_r / n_st, 5),
                    "fp_bce": round(ep_f / n_st, 5),
                    "sym_loss": round(ep_s / n_st, 5),
                    "train_r1": round(ep_acc / n_st, 5),
                    "eval_s": round(time.time() - t_ev, 1),
                    **ev,
                })
                mark = ""
                if ev["comp_mrr"] > best_comp:
                    best_comp, best_epoch = ev["comp_mrr"], ep
                    mark = " *BEST EMA FP16*"
                    _save_fp16_ckpt(ckpt_path, ema_model, vf, best_epoch, best_comp, ev)
                bm = ev["val_enveda_np"].get("by_mode", {})
                print(
                    f"  [eval ep {ep:02d}] comp={ev['comp_mrr']:.5f} (d_v1={ev['comp_mrr']-ev0['comp_mrr']:+.5f}) | "
                    f"neg={ev['neg_np']['mrr']:.5f} (r1={ev['neg_np']['r1']:.4f}) | "
                    f"na={ev['na_k']['mrr']:.5f} (r1={ev['na_k']['r1']:.4f}) | "
                    f"pos={ev['pos_np']['mrr']:.5f} (r1={ev['pos_np']['r1']:.4f}) | "
                    f"enp={ev['val_enveda_np']['mrr']:.5f} (pos={bm.get('pos_only',{}).get('mrr',0):.4f} "
                    f"neg={bm.get('neg_only',{}).get('mrr',0):.4f} dual={bm.get('dual_mode',{}).get('mrr',0):.4f}) "
                    f"({time.time()-t_ev:.1f}s){mark}",
                    flush=True,
                )
                metrics_path.write_text(
                    json.dumps(
                        {
                            "model": "IsomerCross-Pro-v2",
                            "val_fold": vf,
                            "params": n_params,
                            "args": vars(args),
                            "extlib_audit": ext_stats,
                            "ep0_v1_baseline": ev0,
                            "best_epoch": best_epoch,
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
        verif: dict[str, Any] = {}
        if rank == 0:
            verif = verify_ckpt_and_t4_fp16(ckpt_path, dc, device)
            print(f"[verify] PASS: {json.dumps(verif)}", flush=True)
            ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
            ema_model.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in ck["state_dict"].items()}, strict=True)
        if ws > 1:
            for pm in ema_model.parameters():
                dist.broadcast(pm.data, src=0)
            for bbuf in ema_model.buffers():
                dist.broadcast(bbuf.data, src=0)
            dist.barrier()

        final_eval, final_preds = _icx.evaluate_all_ddp(
            ema_model, dc, device, rank, ws, with_breakdown=True, vg_foldk_enveda_np=vg_foldk_enveda_np
        )
        if rank == 0:
            with open(preds_path, "wb") as f:
                pickle.dump(final_preds, f, protocol=pickle.HIGHEST_PROTOCOL)

            ens_res = _icx.run_3paradigm_ensemble(dc, final_preds, val_fold=vf)
            if ens_res is not None:
                print("\n[ensemble] 3-Paradigm Ensemble (GLACIER + ICEBERG + IsomerCross-Pro v2):", flush=True)
                for tag in ("gl50_ic50_xc0_z", "gl55_ic35_xc10_z", "gl50_ic35_xc15_z", "gl55_ic30_xc15_z"):
                    if tag in ens_res:
                        r = ens_res[tag]
                        print(
                            f"  {tag:20s} | comp={r['comp_mrr']:.5f} | neg={r['neg_np']['mrr']:.5f} | "
                            f"na={r['na_k']['mrr']:.5f} | pos={r['pos_np']['mrr']:.5f} | enp={r['val_enveda_np']['mrr']:.5f}",
                            flush=True,
                        )

            summary = {
                "model": "IsomerCross-Pro-v2",
                "val_fold": vf,
                "exclude_enveda_np": True,
                "params": n_params,
                "args": vars(args),
                "ckpt_path": str(ckpt_path),
                "ckpt_size_mb": verif["ckpt_size_mb"],
                "preds_path": str(preds_path),
                "best_epoch": best_epoch,
                "train_time_s": round(time.time() - t_train, 1),
                "total_time_s": round(time.time() - t_start, 1),
                "extlib_audit": ext_stats,
                "ep0_v1_baseline": ev0,
                "verification": verif,
                "standalone_best_fp16": final_eval,
                "ensemble_3paradigm": ens_res,
                "history": history,
            }
            metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print(
                f"\n[DONE] IsomerCross-Pro v2 Fold-{vf} | ckpt={verif['ckpt_size_mb']} MB | best_ep={best_epoch} | "
                f"comp={final_eval['comp_mrr']:.5f} (v1={ev0['comp_mrr']:.5f}, delta={final_eval['comp_mrr']-ev0['comp_mrr']:+.5f}) | "
                f"neg={final_eval['neg_np']['mrr']:.5f} | na={final_eval['na_k']['mrr']:.5f} | "
                f"pos={final_eval['pos_np']['mrr']:.5f} | enp={final_eval['val_enveda_np']['mrr']:.5f} "
                f"(v1={ev0['val_enveda_np']['mrr']:.5f}, delta={final_eval['val_enveda_np']['mrr']-ev0['val_enveda_np']['mrr']:+.5f}) | "
                f"total={summary['total_time_s']}s",
                flush=True,
            )

    if ws > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
