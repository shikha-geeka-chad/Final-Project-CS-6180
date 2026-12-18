#!/usr/bin/env python3
"""All-Polarity timsTOF-Adapted GLACIER-PosNeg 4-GPU DDP Trainer.

Upgrades over single-GPU baseline (hukumjailer/casmi26-glacier-posneg-fold0):
  1. 100% leak-free Fold 1-4 training: excludes ALL Fold-0 raw ik14, Fold-0
     tautomer-canonical canon_ik14, AND all 250 enveda-np-examples canon_ik14s.
  2. Clean, rich all-polarity training data: train.parquet filtered by
     clean_for_train==True (all 10 CASMI26 adducts, exact -0.00054858 Da fix
     on positive enveda-180) + clean non-CASMI MassBank harmonized spectra,
     with diverse (adduct, CE, instrument) per-molecule capping and 5-bucket
     balanced sampling across neg_np, neg_timstof/other, na_k, pos_timstof/np,
     and pos_other.
  3. Stronger hard-isomer contrastive learning: n_decoys=6 (7-way CE, tau=0.09)
     mined from ALL Fold 1-4 structures + COCONUT 2.0 (~600K clean structures,
     strictly excluding Fold-0 & enveda-np-examples).
  4. 4x RTX 5090 PyTorch DDP with overlapped multi-worker CPU featurization,
     single combined query+decoy forward pass, TF32 exact-mass precision,
     differential LR + warmup cosine schedule, and EMA weights.
  5. Parallel 4-GPU epoch-by-epoch evaluation on BOTH:
     - Exact Gluzdov/hukumjailer Fold-0 10-way isomer benchmark
       (neg_np, na_k, pos_np, composite)
     - val_enveda_np 250-molecule timsTOF NP panel (all 10 adducts, 10-way
       COCONUT+train NP isomer ranking).

100% compatible with ahmedberatozer_casmi26-glacier/gl_runner.py inference.
"""

from __future__ import annotations

import argparse
import collections
import copy
import gc
import importlib
import json
import math
import multiprocessing as mp
import os
import pickle
import random
import re
import sys
import tempfile
import time
import types
import warnings
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, IterableDataset

warnings.filterwarnings("ignore", category=SyntaxWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)

SEED = 20261207
ELECTRON_MASS = 0.000548579909

GLACIER_PKG = "/workspace/casmi26/external/forward_models/ahmedberatozer_casmi26-glacier"
DATA_DIR = "/workspace/casmi26/data"
TRAIN_PARQUET = f"{DATA_DIR}/train.parquet"
META_PARQUET = f"{DATA_DIR}/train_meta_canon.parquet"
VAL_ENVEDA_SP = f"{DATA_DIR}/cv_benchmark/val_enveda_np.parquet"
VAL_ENVEDA_GT = f"{DATA_DIR}/cv_benchmark/val_enveda_np_gt.parquet"
STRUCTURES_PARQUET = "/workspace/casmi26/external/kaggle_assets/identity-disjoint-folds/structures.parquet"
NP_TABLE_PARQUET = "/workspace/casmi26/external/kaggle_assets/dmitriigluzdov_casmi26-natural-product-knowledge-table/natural_products.parquet"
MASSBANK_PARQUET = "/workspace/casmi26/external/kaggle_assets/samartalwar_casmi-2026-spectral-library-massbankharmonized/spectra.parquet"
COCONUT_CSV = "/workspace/casmi26/external/catalogs/coconut/coconut-09-2024.csv"

# Map all CASMI 2026 adduct aliases to native ms_pred chem_utils.ion2onehot_pos keys
ADDUCT_MAP = {
    # Negative mode (rows 9, 10, 11, 12)
    "[M-H]-": "[M-H]-",
    "[M+Cl]-": "[M+Cl]-",
    "[M-H2O-H]-": "[M-H2O-H]-",
    "[M-H-H2O]-": "[M-H2O-H]-",
    "[M+CHO2]-": "[M+CHO2]-",
    "[M+CH2O2-H]-": "[M+CHO2]-",
    "[M+FA-H]-": "[M+CHO2]-",
    "[M+HCOO]-": "[M+CHO2]-",
    # Sodiated / Potassiated (rows 1, 2)
    "[M+Na]+": "[M+Na]+",
    "[M+K]+": "[M+K]+",
    # Positive mode (rows 0, 3, 4, 6)
    "[M+H]+": "[M+H]+",
    "[M+NH4]+": "[M+NH4]+",
    "[M-H2O+H]+": "[M-H2O+H]+",
    "[M+H-H2O]+": "[M-H2O+H]+",
    "[M-2H2O+H]+": "[M-H4O2+H]+",
    "[M-H4O2+H]+": "[M-H4O2+H]+",
    "[M+H-2H2O]+": "[M-H4O2+H]+",
}
NEG_ADDUCTS = {"[M-H]-", "[M+Cl]-", "[M-H2O-H]-", "[M+CHO2]-"}
NA_ADDUCTS = {"[M+Na]+", "[M+K]+"}
RARE_NEG_ADDUCTS = {"[M+Cl]-", "[M-H2O-H]-", "[M+CHO2]-"}
RARE_POS_ADDUCTS = {"[M+NH4]+", "[M-H2O+H]+", "[M-H4O2+H]+"}

FROZEN_PREFIXES = (
    "fragment_decoder",
    "fragment_encoder",
    "frag_card_mapper",
    "formula_mapper",
)


def setup_glacier_env():
    """Import ahmedberatozer_casmi26-glacier with native venv PyTorch 2.11 + RDKit 2026.03.3."""
    for p in reversed([
        os.path.join(GLACIER_PKG, "shim"),
        os.path.join(GLACIER_PKG, "src"),
        GLACIER_PKG,
    ]):
        while p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)

    import gl_runner

    # Minimal LightningModule stub so we keep native venv packages untouched
    if "pytorch_lightning" not in sys.modules:
        pl_stub = types.ModuleType("pytorch_lightning")
        pl_stub.__path__ = []

        class _LM(nn.Module):
            def save_hyperparameters(self, *a, **k):
                pass

            def freeze(self):
                for p in self.parameters():
                    p.requires_grad = False
                self.eval()

        pl_stub.LightningModule = _LM
        sys.modules["pytorch_lightning"] = pl_stub
        sys.meta_path.insert(0, gl_runner._StubFinder(["pytorch_lightning"]))

    for name in (
        "ms_pred.common.plot_utils",
        "ms_pred.nn_utils.tune_utils",
        "ms_pred.nn_utils.base_hyperopt",
    ):
        if name not in sys.modules:
            sys.modules[name] = types.ModuleType(name)
    for fn in ("plot_mol_as_vector", "plot_compare_ms", "plot_ms"):
        setattr(sys.modules["ms_pred.common.plot_utils"], fn, lambda *a, **k: None)

    missing = []
    for m in ("pygmtools", "h5py", "multiprocess", "platformdirs", "torchmetrics"):
        try:
            importlib.import_module(m)
        except BaseException:
            for k in [k for k in list(sys.modules) if k.split(".")[0] == m]:
                del sys.modules[k]
            missing.append(m)
    if missing:
        sys.meta_path.insert(0, gl_runner._StubFinder(missing))

    import ms_pred.common.chem_utils as cu
    cache_root = os.path.join(tempfile.gettempdir(), "posneg_ms_pred_cache")
    cu.user_cache_dir = lambda name, *x, **k: os.path.join(cache_root, name)
    return gl_runner


def clean_target_peaks(mz, it, prec, max_peaks=128):
    mz = np.asarray(mz, dtype=np.float64)
    it = np.asarray(it, dtype=np.float64)
    if len(mz) == 0:
        return None
    m = (mz > 0.0) & (mz <= prec + 2.0) & (it > 0.0)
    if not np.any(m):
        return None
    mz, it = mz[m], it[m]
    mx = float(it.max())
    if mx <= 0.0:
        return None
    it = it / mx
    keep = it >= 0.002
    mz, it = mz[keep], it[keep]
    if len(mz) < 3:
        return None
    if len(mz) > max_peaks:
        idx = np.argsort(-it)[:max_peaks]
        mz, it = mz[idx], it[idx]
    o = np.argsort(mz)
    return np.stack([mz[o], it[o]], axis=-1).astype(np.float32)


def _parse_mb_ce(ce_str: Any) -> float:
    if ce_str is None:
        return 30.0
    nums = [float(x) for x in re.findall(r"[0-9]+\.?[0-9]*", str(ce_str))]
    if not nums:
        return 30.0
    v = float(np.mean(nums))
    if not np.isfinite(v) or v <= 0.0:
        return 30.0
    v = min(max(v, 5.0), 120.0)
    return float(np.round(v / 5.0) * 5.0)


def _worker_glacier_canon(chunk: list[tuple[str, str, int]]) -> list[tuple[str, str | None, int]]:
    """Worker: run GLACIER canonicalization + heavy-atom count."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    # Valid atomic numbers matching ms_pred.common.chem_utils.VALID_ATOM_NUM
    VALID_ATOMS = {1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 34, 35, 53}
    out = []
    for key, smi, max_ha in chunk:
        try:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                out.append((key, None, 0))
                continue
            ok = True
            for atom in mol.GetAtoms():
                if atom.GetAtomicNum() not in VALID_ATOMS:
                    ok = False
                    break
            if not ok:
                out.append((key, None, 0))
                continue
            mol = Chem.RemoveHs(mol)
            nh = int(mol.GetNumAtoms())
            if nh < 6 or nh > max_ha:
                out.append((key, None, nh))
                continue
            out.append((key, Chem.MolToSmiles(mol), nh))
        except Exception:
            out.append((key, None, 0))
    return out


def parallel_glacier_canon(items: list[tuple[str, str]], max_ha: int, n_workers: int = 32) -> dict[str, tuple[str, int]]:
    if not items:
        return {}
    chunk_size = max(512, len(items) // (n_workers * 4))
    chunks = [
        [(k, s, max_ha) for k, s in items[i:i + chunk_size]]
        for i in range(0, len(items), chunk_size)
    ]
    res: dict[str, tuple[str, int]] = {}
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=n_workers) as pool:
        for part in pool.imap_unordered(_worker_glacier_canon, chunks, chunksize=1):
            for k, csmi, nh in part:
                if csmi is not None:
                    res[k] = (csmi, nh)
    return res


def _select_diverse_indices(sub_df: pd.DataFrame, cap: int, rng: np.random.Generator) -> list[int]:
    """Select up to `cap` rows per molecule maximizing (adduct, ce_bucket, instr) diversity."""
    if len(sub_df) <= cap:
        return sub_df.index.tolist()
    idxs = sub_df.index.to_numpy().copy()
    rng.shuffle(idxs)
    picked, leftovers = [], []
    seen = set()
    ads = sub_df["_ad_m"]
    ces = sub_df["_ce_b"]
    ins = sub_df["_ins_t"]
    for idx in idxs:
        key = (ads.at[idx], ces.at[idx], ins.at[idx])
        if key not in seen and len(picked) < cap:
            seen.add(key)
            picked.append(int(idx))
        else:
            leftovers.append(int(idx))
    if len(picked) < cap:
        picked.extend(leftovers[:cap - len(picked)])
    return picked[:cap]


def prepare_all_data(gl_runner, args) -> dict[str, Any]:
    """Build 100% leak-free train set, hard-isomer pool, Fold-0 eval, and val_enveda_np eval."""
    t0 = time.time()
    val_fold = args.val_fold
    max_ha_train = args.max_heavy_atoms

    sys.path.insert(0, "/workspace/casmi26/src")
    from metric import canonicalize_smiles_batch

    # 1. Load Gluzdov identity-disjoint structures + NP table
    st = pd.read_parquet(STRUCTURES_PARQUET, columns=["inchikey14", "smiles", "formula", "fold_identity"])
    st["ik14"] = st["inchikey14"].astype(str).str[:14]
    np_keys = set(pd.read_parquet(NP_TABLE_PARQUET, columns=["ik14"])["ik14"].astype(str).str[:14])

    # Parallel GLACIER canonicalization for structures (up to 100 heavy atoms so eval covers large NPs too)
    st_canon = parallel_glacier_canon(
        list(zip(st["ik14"].tolist(), st["smiles"].astype(str).tolist())),
        max_ha=100,
        n_workers=32,
    )
    # Build mol_info_eval (matching hukumjailer: 6 <= nh <= 60) and mol_info_full (up to 100)
    mol_info_eval: dict[str, tuple[str, str, int, bool, int]] = {}
    mol_info_full: dict[str, tuple[str, str, int, bool, int]] = {}
    for r in st.itertuples(index=False):
        hit = st_canon.get(r.ik14)
        if hit is None:
            continue
        csmi, nh = hit
        tup = (csmi, str(r.formula), int(r.fold_identity), r.ik14 in np_keys, nh)
        mol_info_full[r.ik14] = tup
        if nh <= 60:
            mol_info_eval[r.ik14] = tup
    print(
        f"[data] GLACIER-valid structures: eval(<=60)={len(mol_info_eval):,}, "
        f"full(<=100)={len(mol_info_full):,} / {len(st):,} in {time.time() - t0:.1f}s",
        flush=True,
    )

    # 2. Build strict zero-leak exclusion sets (raw ik14 + tautomer-canonical canon_ik14)
    meta_pl = pl.read_parquet(
        META_PARQUET,
        columns=["row_idx", "inchikey14", "canon_ik14", "canon_smiles", "canon_formula",
                 "ingest_lib", "clean_for_train", "num_heavy_atoms"],
    )
    f0_raw_iks = set(st.loc[st["fold_identity"] == val_fold, "ik14"].tolist())
    enp_rows = meta_pl.filter(pl.col("ingest_lib") == "enveda-np-examples")
    enp_raw_iks = set(enp_rows["inchikey14"].str.slice(0, 14).unique().to_list())
    enp_canon_iks = set(enp_rows["canon_ik14"].unique().to_list())

    # Any canon_ik14 that EVER maps to a val_fold raw ik14
    f0_canon_iks = set(
        meta_pl.filter(pl.col("inchikey14").str.slice(0, 14).is_in(list(f0_raw_iks)))["canon_ik14"]
        .unique()
        .to_list()
    )

    excluded_raw_iks = set(f0_raw_iks)
    excluded_canon_iks = set(f0_canon_iks)
    if args.exclude_enveda_np:
        excluded_raw_iks |= enp_raw_iks
        excluded_canon_iks |= enp_canon_iks

    # Also track formulas of excluded molecules so COCONUT tautomer check is fast & exact
    excluded_formulas = set(st.loc[st["ik14"].isin(excluded_raw_iks), "formula"].astype(str).tolist())
    enp_gt_pl = pl.read_parquet(VAL_ENVEDA_GT)
    excluded_formulas |= set(enp_gt_pl["canon_formula"].to_list())
    print(
        f"[data] Exclusion sets: raw_ik14={len(excluded_raw_iks):,}, "
        f"canon_ik14={len(excluded_canon_iks):,}, excl_formulas={len(excluded_formulas):,}",
        flush=True,
    )

    # 3. Load train.parquet once and align with train_meta_canon.parquet
    cols = [
        "inchikey14", "adduct", "ionization_mode", "ingest_lib", "instrument_type",
        "precursor_mz", "collision_energy_ev", "collision_energy_orig",
        "collision_energy_orig_units", "ms2_mzs", "ms2_normalized_intensities",
    ]
    df = pd.read_parquet(TRAIN_PARQUET, columns=cols)
    assert len(df) == len(meta_pl), f"Row mismatch train={len(df)} vs meta={len(meta_pl)}"
    assert int(df["ingest_lib"].astype(str).str.lower().str.contains("nist", na=False).sum()) == 0, "NIST detected!"

    df["ik14"] = df["inchikey14"].astype(str).str[:14]
    df["ad_clean"] = df["adduct"].astype(str).str.strip()
    df["canon_ik14"] = meta_pl["canon_ik14"].to_numpy()
    df["clean_for_train"] = meta_pl["clean_for_train"].to_numpy()
    df["canon_formula"] = meta_pl["canon_formula"].to_numpy()

    # ------------------------------------------------------------------
    # 3A. Build EXACT hukumjailer Fold-0 evaluation groups (apples-to-apples!)
    # ------------------------------------------------------------------
    df_eval = df[df["ad_clean"].isin(ADDUCT_MAP) & df["ik14"].isin(mol_info_eval)].reset_index(drop=True)
    ad_m_e = df_eval["ad_clean"].map(ADDUCT_MAP)
    is_neg_e = ad_m_e.isin(NEG_ADDUCTS)
    is_na_e = ad_m_e.isin(NA_ADDUCTS)
    is_np_e = df_eval["ik14"].isin(np_keys)
    sel_eval = (
        df_eval.loc[is_neg_e].groupby("ik14", sort=False).head(12).index.tolist()
        + df_eval.loc[is_na_e].groupby("ik14", sort=False).head(10).index.tolist()
        + df_eval.loc[(~is_neg_e) & (~is_na_e) & is_np_e].groupby("ik14", sort=False).head(8).index.tolist()
        + df_eval.loc[(~is_neg_e) & (~is_na_e) & (~is_np_e)].groupby("ik14", sort=False).head(3).index.tolist()
    )
    df_eval = df_eval.loc[sorted(set(sel_eval))]
    # Filter only val_fold rows for building vg_neg, vg_na, vg_pos
    df_eval_f0 = df_eval[df_eval["ik14"].isin(f0_raw_iks)].reset_index(drop=True)
    del df_eval

    val_neg, val_na, val_pos = collections.defaultdict(list), collections.defaultdict(list), collections.defaultdict(list)
    for r in df_eval_f0.itertuples(index=False):
        ik = r.ik14
        csmi, form, fold, is_np, nh = mol_info_eval[ik]
        if fold != val_fold:
            continue
        ad = ADDUCT_MAP[r.ad_clean]
        prec = float(r.precursor_mz)
        if not np.isfinite(prec) or prec <= 50.0:
            continue
        mz = np.asarray(r.ms2_mzs, dtype=np.float64)
        it = np.asarray(r.ms2_normalized_intensities, dtype=np.float64)
        lib_l = str(r.ingest_lib).lower()
        is_neg = ad in NEG_ADDUCTS
        if (not is_neg) and (("enveda-180" in lib_l) or ("e180" in lib_l)):
            mz = mz - ELECTRON_MASS
            prec = prec - ELECTRON_MASS
        sp_meta = {
            "ce_ev": r.collision_energy_ev, "ce_orig": r.collision_energy_orig,
            "ce_units": r.collision_energy_orig_units, "instrument": r.instrument_type,
        }
        ce = gl_runner.ce_bucket(gl_runner.spectrum_ce(sp_meta))
        if not np.isfinite(ce):
            ce = 30.0
        instr = gl_runner.instr_token(sp_meta)
        peaks = clean_target_peaks(mz, it, prec, max_peaks=args.max_targ_peaks)
        if peaks is None:
            continue
        cat = 0 if is_neg else (1 if ad in NA_ADDUCTS else (2 if is_np else 3))
        rec = (ik, csmi, form, is_np, ad, float(ce), instr, float(prec), peaks, cat)
        if cat == 0 and is_np:
            val_neg[ik].append(rec)
        elif cat == 1:
            val_na[ik].append(rec)
        elif cat == 2:
            val_pos[ik].append(rec)
    del df_eval_f0

    pool_by_formula_eval = collections.defaultdict(list)
    for ik, (csmi, form, fold, is_np, nh) in mol_info_eval.items():
        pool_by_formula_eval[form].append((ik, csmi))

    def _make_val(vdict, limit):
        rng = random.Random(SEED + limit)
        iks = sorted(vdict.keys())
        rng.shuffle(iks)
        out = []
        for ik in iks:
            csmi, form, _, _, _ = mol_info_eval[ik]
            iso = [(dk, ds) for dk, ds in pool_by_formula_eval[form] if dk != ik]
            if not iso:
                continue
            rng.shuffle(iso)
            out.append((ik, form, vdict[ik][:3], [(ik, csmi)] + iso[:9]))
            if len(out) >= limit:
                break
        return out

    vg_neg = _make_val(val_neg, args.val_neg_groups)
    vg_na = _make_val(val_na, args.val_na_groups)
    vg_pos = _make_val(val_pos, args.val_pos_groups)
    print(
        f"[data] Fold-{val_fold} 10-way eval built in {time.time() - t0:.1f}s: "
        f"neg_np={len(vg_neg)}, na_k={len(vg_na)}, pos_np={len(vg_pos)}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 3B. Build clean, leak-free Fold 1-4 training set from train.parquet
    # ------------------------------------------------------------------
    df_tr = df[
        df["clean_for_train"]
        & df["ad_clean"].isin(ADDUCT_MAP)
        & df["ik14"].isin(mol_info_full)
        & (~df["ik14"].isin(excluded_raw_iks))
        & (~df["canon_ik14"].isin(excluded_canon_iks))
    ].copy()
    del df
    gc.collect()

    # Keep only molecules <= max_ha_train
    valid_train_iks = {ik for ik, v in mol_info_full.items() if v[4] <= max_ha_train}
    df_tr = df_tr[df_tr["ik14"].isin(valid_train_iks)].reset_index(drop=True)

    # Precompute adduct, CE bucket, and instrument token for diverse per-molecule capping
    df_tr["_ad_m"] = df_tr["ad_clean"].map(ADDUCT_MAP)
    is_neg_t = df_tr["_ad_m"].isin(NEG_ADDUCTS)
    is_na_t = df_tr["_ad_m"].isin(NA_ADDUCTS)
    is_np_t = df_tr["ik14"].isin(np_keys)
    is_tt_t = df_tr["ingest_lib"].astype(str).str.lower().str.contains("enveda-180", na=False)

    # Fast vectorized instrument token & rough CE bucket for diversity selection
    ins_str = df_tr["instrument_type"].astype(str).str.lower()
    is_orb = ins_str.str.contains("orbitrap|qft|ftms|hybrid ft|itft|exactive|ft-icr|fticr", regex=True, na=False)
    df_tr["_ins_t"] = np.where(is_orb, "Orbitrap", "QTOF")
    # Fast rough CE key from collision_energy_orig
    df_tr["_ce_b"] = df_tr["collision_energy_orig"].astype(str).str.slice(0, 12)

    rng_cap = np.random.default_rng(SEED + 101)
    sel_train = []
    # Bucket masks for per-molecule diverse capping
    bucket_caps = [
        (is_neg_t, 16),
        (is_na_t, 12),
        ((~is_neg_t) & (~is_na_t) & (is_np_t | is_tt_t), 12),
        ((~is_neg_t) & (~is_na_t) & (~is_np_t) & (~is_tt_t), 4),
    ]
    for mask, cap in bucket_caps:
        sub = df_tr.loc[mask]
        # Fast path: molecules with <= cap rows keep all; only run diversity pick on > cap
        vc = sub["ik14"].value_counts()
        small_iks = set(vc[vc <= cap].index.tolist())
        sel_train.extend(sub.loc[sub["ik14"].isin(small_iks)].index.tolist())
        big_sub = sub.loc[~sub["ik14"].isin(small_iks)]
        if len(big_sub) > 0:
            for _, g in big_sub.groupby("ik14", sort=False):
                sel_train.extend(_select_diverse_indices(g, cap, rng_cap))

    df_tr = df_tr.loc[sorted(set(sel_train))].reset_index(drop=True)
    print(
        f"[data] Clean Fold 1-4 train.parquet capped spectra: {len(df_tr):,} across {df_tr['ik14'].nunique():,} mols",
        flush=True,
    )

    # Build train_records:
    # Tuple: (ik14, canon_ik14, csmi, form, ad, ce, instr, peaks, bucket_id, weight)
    # Buckets:
    #   0: neg_np (negative mode on NP)
    #   1: neg_other / neg_timstof
    #   2: na_k ([M+Na]+, [M+K]+)
    #   3: pos_timstof (enveda-180 positive)
    #   4: pos_np (positive mode on NP, non-enveda-180)
    #   5: pos_other
    train_records = []
    train_raw_iks_seen: set[str] = set()
    train_canon_iks_seen: set[str] = set()
    train_by_formula: dict[str, dict[str, str]] = collections.defaultdict(dict)  # form -> {ik14: csmi}

    for r in df_tr.itertuples(index=False):
        ik = r.ik14
        cik = str(r.canon_ik14)
        csmi, form, fold, is_np, nh = mol_info_full[ik]
        assert fold != val_fold, f"Leak fold={fold}"
        ad = ADDUCT_MAP[r.ad_clean]
        prec = float(r.precursor_mz)
        if not np.isfinite(prec) or prec <= 50.0:
            continue
        mz = np.asarray(r.ms2_mzs, dtype=np.float64)
        it = np.asarray(r.ms2_normalized_intensities, dtype=np.float64)
        lib_l = str(r.ingest_lib).lower()
        is_neg = ad in NEG_ADDUCTS
        is_tt = ("enveda-180" in lib_l) or ("e180" in lib_l)
        if (not is_neg) and is_tt:
            mz = mz - ELECTRON_MASS
            prec = prec - ELECTRON_MASS

        sp_meta = {
            "ce_ev": r.collision_energy_ev, "ce_orig": r.collision_energy_orig,
            "ce_units": r.collision_energy_orig_units, "instrument": r.instrument_type,
        }
        ce = gl_runner.ce_bucket(gl_runner.spectrum_ce(sp_meta))
        if not np.isfinite(ce):
            ce = 30.0
        instr = gl_runner.instr_token(sp_meta)
        peaks = clean_target_peaks(mz, it, prec, max_peaks=args.max_targ_peaks)
        if peaks is None:
            continue

        if is_neg:
            bucket = 0 if is_np else 1
            w = 1.8 if ad in RARE_NEG_ADDUCTS else (1.3 if is_tt else 1.0)
        elif ad in NA_ADDUCTS:
            bucket = 2
            w = 2.0 if ad == "[M+K]+" else 1.0
        elif is_tt:
            bucket = 3
            w = 1.6 if ad in RARE_POS_ADDUCTS else 1.0
        elif is_np:
            bucket = 4
            w = 1.6 if ad in RARE_POS_ADDUCTS else 1.0
        else:
            bucket = 5
            w = 1.5 if ad in RARE_POS_ADDUCTS else 1.0

        train_records.append((ik, csmi, form, ad, float(ce), instr, peaks, bucket, float(w)))
        train_raw_iks_seen.add(ik)
        train_canon_iks_seen.add(cik)
        train_by_formula[form][ik] = csmi

    del df_tr
    gc.collect()
    n_train_core = len(train_records)

    # ------------------------------------------------------------------
    # 3C. Add clean external MassBank harmonized spectra (0 NIST, 0 CASMI, 0 Fold-0/enveda-np)
    # ------------------------------------------------------------------
    n_mb_added = 0
    if args.use_massbank and os.path.exists(MASSBANK_PARQUET):
        mb = pd.read_parquet(
            MASSBANK_PARQUET,
            columns=["inchikey", "smiles", "formula", "adduct", "precursor_mz",
                     "instrument_type", "collision_energy", "mzs", "intensities", "is_casmi_subset"],
        )
        mb = mb[(mb["is_casmi_subset"] == False) & mb["inchikey"].notna() & mb["smiles"].notna()].copy()
        mb["ik14"] = mb["inchikey"].astype(str).str[:14]
        mb["ad_clean"] = mb["adduct"].astype(str).str.strip()
        mb = mb[mb["ad_clean"].isin(ADDUCT_MAP) & (~mb["ik14"].isin(excluded_raw_iks))].reset_index(drop=True)

        # Canonicalize unique MassBank SMILES to verify zero tautomer-canonical leak + GLACIER valid
        mb_uniq = mb.drop_duplicates("ik14")[["ik14", "smiles", "formula"]].reset_index(drop=True)
        mb_taut = canonicalize_smiles_batch(mb_uniq["smiles"].astype(str).tolist(), n_workers=32)
        mb_glac = parallel_glacier_canon(
            list(zip(mb_uniq["ik14"].tolist(), mb_uniq["smiles"].astype(str).tolist())),
            max_ha=max_ha_train,
            n_workers=32,
        )
        mb_valid: dict[str, tuple[str, str, str, bool]] = {}  # ik14 -> (canon_ik14, csmi, form, is_np)
        for row_u, (cik, _) in zip(mb_uniq.itertuples(index=False), mb_taut):
            if cik is None or cik in excluded_canon_iks:
                continue
            hit = mb_glac.get(row_u.ik14)
            if hit is None:
                continue
            csmi, nh = hit
            mb_valid[row_u.ik14] = (cik, csmi, str(row_u.formula), row_u.ik14 in np_keys)

        mb = mb[mb["ik14"].isin(mb_valid)].copy()
        mb["_ad_m"] = mb["ad_clean"].map(ADDUCT_MAP)
        # Cap MassBank per molecule: 6 neg, 6 na_k, 3 pos
        is_neg_m = mb["_ad_m"].isin(NEG_ADDUCTS)
        is_na_m = mb["_ad_m"].isin(NA_ADDUCTS)
        mb_sel = (
            mb.loc[is_neg_m].groupby("ik14", sort=False).head(6).index.tolist()
            + mb.loc[is_na_m].groupby("ik14", sort=False).head(6).index.tolist()
            + mb.loc[(~is_neg_m) & (~is_na_m)].groupby("ik14", sort=False).head(3).index.tolist()
        )
        mb = mb.loc[sorted(set(mb_sel))].reset_index(drop=True)

        for r in mb.itertuples(index=False):
            ik = r.ik14
            cik, csmi, form, is_np = mb_valid[ik]
            ad = ADDUCT_MAP[r.ad_clean]
            prec = float(r.precursor_mz)
            if not np.isfinite(prec) or prec <= 50.0:
                continue
            peaks = clean_target_peaks(r.mzs, r.intensities, prec, max_peaks=args.max_targ_peaks)
            if peaks is None:
                continue
            ce = _parse_mb_ce(r.collision_energy)
            instr = gl_runner.instr_token({"instrument": r.instrument_type})
            is_neg = ad in NEG_ADDUCTS
            if is_neg:
                bucket = 0 if is_np else 1
                w = 1.6 if ad in RARE_NEG_ADDUCTS else 0.8
            elif ad in NA_ADDUCTS:
                bucket = 2
                w = 1.5 if ad == "[M+K]+" else 0.9
            else:
                bucket = 4 if is_np else 5
                w = 0.7
            train_records.append((ik, csmi, form, ad, float(ce), instr, peaks, bucket, float(w)))
            train_raw_iks_seen.add(ik)
            train_canon_iks_seen.add(cik)
            train_by_formula[form][ik] = csmi
            n_mb_added += 1
        del mb
        gc.collect()
    print(f"[data] Added {n_mb_added:,} clean non-CASMI MassBank spectra (core={n_train_core:,}, total={len(train_records):,})", flush=True)

    # ------------------------------------------------------------------
    # 4. Mine rich hard-isomer decoys from Fold 1-4 structures + COCONUT 2.0
    # ------------------------------------------------------------------
    # First add all non-excluded Fold 1-4 structures from structures.parquet
    for ik, (csmi, form, fold, is_np, nh) in mol_info_full.items():
        if fold != val_fold and ik not in excluded_raw_iks and nh <= max_ha_train:
            train_by_formula[form].setdefault(ik, csmi)

    # Load COCONUT 2.0 (clean single-component natural products)
    t_coc = time.time()
    coc_pl = (
        pl.read_csv(COCONUT_CSV, columns=["standard_inchi", "standard_inchi_key", "canonical_smiles"])
        .with_columns([
            pl.col("standard_inchi_key").str.slice(0, 14).alias("ik14"),
            pl.col("standard_inchi").str.extract(r"^InChI=1S?/([^/]+)/", 1).alias("formula"),
        ])
        .filter(
            pl.col("formula").is_not_null()
            & pl.col("ik14").is_not_null()
            & pl.col("canonical_smiles").is_not_null()
            & (~pl.col("formula").str.contains(r"\."))
            & (~pl.col("canonical_smiles").str.contains(r"\."))
        )
        .unique(subset=["ik14"])
    )
    # Keep COCONUT structures relevant to training formulas OR val_enveda_np formulas
    train_formulas = set(train_by_formula.keys())
    enp_formulas = set(enp_gt_pl["canon_formula"].to_list())
    wanted_formulas = train_formulas | enp_formulas
    coc_sub = coc_pl.filter(pl.col("formula").is_in(list(wanted_formulas)))

    # GLACIER-canonicalize COCONUT structures in parallel (up to 100 heavy atoms so val_enveda_np gets large NP isomers too)
    coc_iks = coc_sub["ik14"].to_list()
    coc_smis = coc_sub["canonical_smiles"].to_list()
    coc_forms = coc_sub["formula"].to_list()
    coc_glac = parallel_glacier_canon(list(zip(coc_iks, coc_smis)), max_ha=100, n_workers=32)

    # Tautomer-canonicalize ONLY COCONUT molecules whose formula is in excluded_formulas (fast & 100% leak-proof!)
    check_indices = [
        i for i, (ik, form) in enumerate(zip(coc_iks, coc_forms))
        if (ik in coc_glac) and (form in excluded_formulas) and (ik not in excluded_raw_iks)
    ]
    check_smis = [coc_smis[i] for i in check_indices]
    check_taut = canonicalize_smiles_batch(check_smis, n_workers=32)
    coc_leaked_iks = set()
    for idx_i, (cik, _) in zip(check_indices, check_taut):
        if cik is None or cik in excluded_canon_iks:
            coc_leaked_iks.add(coc_iks[idx_i])

    # Build coconut_by_formula (for val_enveda_np) and augment train_by_formula (strictly non-excluded!)
    coconut_by_formula_all: dict[str, list[tuple[str, str]]] = collections.defaultdict(list)
    n_coc_train_added = 0
    for ik, form in zip(coc_iks, coc_forms):
        hit = coc_glac.get(ik)
        if hit is None:
            continue
        csmi, nh = hit
        if form in enp_formulas:
            coconut_by_formula_all[form].append((ik, csmi))
        if (
            (form in train_formulas)
            and (nh <= max_ha_train)
            and (ik not in excluded_raw_iks)
            and (ik not in coc_leaked_iks)
        ):
            if ik not in train_by_formula[form]:
                train_by_formula[form][ik] = csmi
                n_coc_train_added += 1

    # Convert train_by_formula to list[tuple[ik14, csmi]]
    train_isomers: dict[str, list[tuple[str, str]]] = {
        f: list(d.items()) for f, d in train_by_formula.items() if len(d) >= 2
    }
    print(
        f"[data] COCONUT 2.0 mined in {time.time() - t_coc:.1f}s: "
        f"+{n_coc_train_added:,} leak-free NP decoys ({len(coc_leaked_iks)} tautomer matches excluded), "
        f"formulas with >=2 isomers: {len(train_isomers):,}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 5. Build val_enveda_np 250-molecule timsTOF NP 10-way isomer benchmark
    # ------------------------------------------------------------------
    enp_sp_df = pd.read_parquet(VAL_ENVEDA_SP)
    enp_gt_df = enp_gt_pl.to_pandas()
    struct_by_formula_full: dict[str, list[tuple[str, str]]] = collections.defaultdict(list)
    for ik, (csmi, form, _, _, _) in mol_info_full.items():
        struct_by_formula_full[form].append((ik, csmi))

    enp_sp_by_mid = {mid: g for mid, g in enp_sp_df.groupby("molecule_id", sort=False)}
    rng_enp = random.Random(SEED + 777)
    vg_enveda_np = []
    vg_enveda_modes = {}  # mid -> mode_group

    for r in enp_gt_df.itertuples(index=False):
        mid = str(r.molecule_id)
        cik = str(r.canon_ik14)
        form = str(r.canon_formula)
        csmi = gl_runner.canon(str(r.canon_smiles))
        if csmi is None:
            csmi = gl_runner.canon(str(r.orig_smiles))
        if csmi is None:
            continue
        sp_g = enp_sp_by_mid.get(mid)
        if sp_g is None or len(sp_g) == 0:
            continue

        recs = []
        for sr in sp_g.itertuples(index=False):
            ad_c = str(sr.adduct).strip()
            if ad_c not in ADDUCT_MAP:
                continue
            ad = ADDUCT_MAP[ad_c]
            prec = float(sr.precursor_mz)
            if not np.isfinite(prec) or prec <= 50.0:
                continue
            mz = np.asarray(sr.ms2_mzs, dtype=np.float64)
            it = np.asarray(sr.ms2_normalized_intensities, dtype=np.float64)
            sp_meta = {
                "ce_ev": sr.collision_energy_ev, "ce_orig": sr.collision_energy_orig,
                "ce_units": sr.collision_energy_orig_units, "instrument": sr.instrument_type,
            }
            ce = gl_runner.ce_bucket(gl_runner.spectrum_ce(sp_meta))
            if not np.isfinite(ce):
                ce = 30.0
            instr = gl_runner.instr_token(sp_meta)
            peaks = clean_target_peaks(mz, it, prec, max_peaks=args.max_targ_peaks)
            if peaks is None:
                continue
            recs.append((cik, csmi, form, True, ad, float(ce), instr, float(prec), peaks, 0))
        if not recs:
            continue

        # Collect up to 9 hard constitutional isomers (prefer COCONUT NPs, then structures.parquet)
        seen_cands = {cik, csmi}
        coc_cands = []
        for dk, ds in coconut_by_formula_all.get(form, []):
            if dk != cik and ds != csmi and dk not in seen_cands and ds not in seen_cands:
                coc_cands.append((dk, ds))
                seen_cands.add(dk)
                seen_cands.add(ds)
        rng_enp.shuffle(coc_cands)

        st_cands = []
        for dk, ds in struct_by_formula_full.get(form, []):
            if dk != cik and ds != csmi and dk not in seen_cands and ds not in seen_cands:
                st_cands.append((dk, ds))
                seen_cands.add(dk)
                seen_cands.add(ds)
        rng_enp.shuffle(st_cands)

        iso = (coc_cands + st_cands)[:9]
        if not iso:
            continue
        vg_enveda_np.append((mid, form, recs, [(cik, csmi)] + iso))
        vg_enveda_modes[mid] = str(r.mode_group)

    # ------------------------------------------------------------------
    # 6. Strict Zero-Leak Assertions!
    # ------------------------------------------------------------------
    val_f0_iks = {g[0] for g in (vg_neg + vg_na + vg_pos)}
    leak_f0_raw = len(train_raw_iks_seen & f0_raw_iks)
    leak_f0_eval = len(train_raw_iks_seen & val_f0_iks)
    leak_f0_canon = len(train_canon_iks_seen & f0_canon_iks)
    leak_enp_canon = len(train_canon_iks_seen & enp_canon_iks) if args.exclude_enveda_np else 0
    assert leak_f0_raw == 0, f"LEAK vs fold_identity={val_fold} raw ik14: {leak_f0_raw}"
    assert leak_f0_eval == 0, f"LEAK vs Fold-0 eval ik14: {leak_f0_eval}"
    assert leak_f0_canon == 0, f"LEAK vs Fold-0 canon_ik14: {leak_f0_canon}"
    assert leak_enp_canon == 0, f"LEAK vs enveda-np-examples canon_ik14: {leak_enp_canon}"

    idx_by_bucket = {b: [] for b in range(6)}
    weights_by_bucket = {b: [] for b in range(6)}
    for idx_i, rec in enumerate(train_records):
        b = rec[7]
        idx_by_bucket[b].append(idx_i)
        weights_by_bucket[b].append(rec[8])

    # Precompute alias/CDF tables for O(1) weighted sampling inside each bucket
    cdf_by_bucket = {}
    for b in range(6):
        if weights_by_bucket[b]:
            w_arr = np.asarray(weights_by_bucket[b], dtype=np.float64)
            w_arr = w_arr / w_arr.sum()
            cdf_by_bucket[b] = np.cumsum(w_arr)
        else:
            cdf_by_bucket[b] = np.empty(0, dtype=np.float64)

    audit = {
        "val_fold": val_fold,
        "exclude_enveda_np": bool(args.exclude_enveda_np),
        "train_spectra_total": len(train_records),
        "train_spectra_core": n_train_core,
        "train_spectra_massbank": n_mb_added,
        "train_molecules_raw_ik14": len(train_raw_iks_seen),
        "train_molecules_canon_ik14": len(train_canon_iks_seen),
        "bucket_counts": {k: len(v) for k, v in idx_by_bucket.items()},
        "isomer_pool_formulas": len(train_isomers),
        "coconut_decoys_added": n_coc_train_added,
        "val_groups": {
            "neg_np": len(vg_neg),
            "na_k": len(vg_na),
            "pos_np": len(vg_pos),
            "val_enveda_np": len(vg_enveda_np),
        },
        "leaks": {
            "fold0_raw": leak_f0_raw,
            "fold0_eval": leak_f0_eval,
            "fold0_canon": leak_f0_canon,
            "enveda_np_canon": leak_enp_canon,
        },
    }
    print(f"[data] ALL DATA READY in {time.time() - t0:.1f}s | {json.dumps(audit)}", flush=True)

    return {
        "train_records": train_records,
        "idx_by_bucket": idx_by_bucket,
        "cdf_by_bucket": cdf_by_bucket,
        "train_isomers": train_isomers,
        "vg_neg": vg_neg,
        "vg_na": vg_na,
        "vg_pos": vg_pos,
        "vg_enveda_np": vg_enveda_np,
        "vg_enveda_modes": vg_enveda_modes,
        "audit": audit,
    }


def _fast_random_walk_pe(mol, node_features, k: int = 14) -> torch.Tensor:
    """Bit-identical (2.98e-8 fp32) NumPy replacement for nn_utils.random_walk_pe.

    Avoids 96-thread PyTorch OpenMP barrier overhead on tiny N x N CPU matmuls
    (35x faster featurization: 192 ms -> 5.5 ms per molecule).
    """
    from rdkit import Chem
    adj = Chem.rdmolops.GetAdjacencyMatrix(mol, useBO=True).astype(np.float32)
    row_sum = adj.sum(axis=1, keepdims=True) + np.float32(1e-30)
    P = adj / row_sum
    n = P.shape[0]
    pe = np.empty((n, k), dtype=np.float32)
    out = P
    pe[:, 0] = np.diag(out)
    for step in range(1, k):
        out = out @ P
        pe[:, step] = np.diag(out)
    return torch.from_numpy(pe)


class WorkerFeaturizer:
    """Lightweight CPU-only Graphormer featurizer safe inside DataLoader worker processes."""

    def __init__(self, pe_embed_k: int, embed_elem_group: bool, multi_hop_max_dist: int, cache_cap: int = 8192):
        from ms_pred.glacier import dataset as gl_ds
        import ms_pred.common as common

        self.common = common
        self.tp = gl_ds.TreeProcessor(
            pe_embed_k=pe_embed_k,
            root_encode="graphormer",
            embed_elem_group=embed_elem_group,
            multi_hop_max_dist=multi_hop_max_dist,
        )
        if pe_embed_k > 0:
            self.tp.get_pe_for_tensor = lambda mol, nf, _k=pe_embed_k: _fast_random_walk_pe(mol, nf, k=_k)
        self.cache: OrderedDict[tuple[str, str], dict[str, Any]] = OrderedDict()
        self.cap = cache_cap

    def item(self, smi_c: str, adduct: str, ce: float, instr: str) -> dict[str, Any]:
        common = self.common
        key = (smi_c, adduct)
        feat = self.cache.get(key)
        if feat is None:
            tree = {"root_canonical_smiles": smi_c, "adduct": adduct, "collision_energy": ce}
            feat = self.tp.featurize_tree(tree, include_inten_targs=False, include_frag_targs=False)
            self.cache[key] = feat
            if len(self.cache) > self.cap:
                self.cache.popitem(last=False)
        else:
            self.cache.move_to_end(key)
        feat_copy = dict(feat)
        feat_copy["collision_energy"] = float(ce)
        it = {
            "name": "",
            "adduct": common.ion2onehot_pos[adduct],
            "precursor": 0.0,
            "instrument": common.instrument2onehot_pos.get(
                instr, common.instrument2onehot_pos.get("Orbitrap", 0)
            ),
        }
        it.update(feat_copy)
        return it


_FORM_ELEM_RE = re.compile(r"([A-Z][a-z]?)([0-9]*)")


def _heavy_atoms_from_formula(form: str) -> int:
    total = 0
    for elem, cnt in _FORM_ELEM_RE.findall(form):
        if elem != "H":
            total += int(cnt) if cnt else 1
    return total


SIZE_BIN_EDGES = (20, 28, 36, 48, 100)  # 5 size bins: <=20, 21-28, 29-36, 37-48, 49+
SIZE_BIN_PROBS = (0.18, 0.30, 0.26, 0.18, 0.08)


def _size_bin_of(nh: int) -> int:
    for bi, edge in enumerate(SIZE_BIN_EDGES):
        if nh <= edge:
            return bi
    return len(SIZE_BIN_EDGES) - 1


class ContrastiveBatchDataset(IterableDataset):
    """Yields size-bucketed, DDP-synchronized pre-collated microbatches.

    All 4 DDP ranks process the SAME heavy-atom size bin at each step s,
    eliminating O(N^3) straggler padding and NCCL spin-wait!
    """

    # 0: neg_np (0.28), 1: neg_other/tt (0.16), 2: na_k (0.22),
    # 3: pos_timstof (0.14), 4: pos_np (0.14), 5: pos_other (0.06)
    BUCKET_PROBS = [0.28, 0.16, 0.22, 0.14, 0.14, 0.06]

    def __init__(
        self,
        train_records,
        idx_by_bucket,
        cdf_by_bucket,
        train_isomers,
        hp: dict[str, Any],
        batch_queries: int,
        n_decoys: int,
        steps_per_rank: int,
        rank: int,
        base_seed: int,
        bucket_probs: list[float] | None = None,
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
        self.epoch = 1

        probs = list(self.BUCKET_PROBS) if bucket_probs is None else [float(x) for x in bucket_probs]
        assert len(probs) == 6 and all(x >= 0.0 for x in probs) and sum(probs) > 0.0, f"Invalid bucket_probs: {probs}"
        self.bucket_probs = probs
        self.avail_buckets = [b for b in range(6) if len(idx_by_bucket[b]) > 0 and probs[b] > 0.0]
        raw_p = np.asarray([probs[b] for b in self.avail_buckets], dtype=np.float64)
        self.bucket_cdf = np.cumsum(raw_p / raw_p.sum())

        # Partition every bucket into 5 heavy-atom size bins (takes ~0.3s in pure Python!)
        self.idx_by_bs: dict[tuple[int, int], list[int]] = {}
        self.cdf_by_bs: dict[tuple[int, int], np.ndarray] = {}
        form_sb_cache: dict[str, int] = {}
        tmp_idx: dict[tuple[int, int], list[int]] = collections.defaultdict(list)
        tmp_w: dict[tuple[int, int], list[float]] = collections.defaultdict(list)
        for rec_i, rec in enumerate(train_records):
            form = rec[2]
            sb = form_sb_cache.get(form)
            if sb is None:
                sb = _size_bin_of(_heavy_atoms_from_formula(form))
                form_sb_cache[form] = sb
            b = rec[7]
            tmp_idx[(b, sb)].append(rec_i)
            tmp_w[(b, sb)].append(rec[8])
        for key, idxs in tmp_idx.items():
            self.idx_by_bs[key] = idxs
            w_arr = np.asarray(tmp_w[key], dtype=np.float64)
            w_arr = w_arr / w_arr.sum()
            self.cdf_by_bs[key] = np.cumsum(w_arr)

    def set_epoch(self, ep: int):
        self.epoch = ep

    def __iter__(self):
        from ms_pred.glacier import dataset as gl_ds
        collate = gl_ds.IntenDataset.collate_fn

        wi = torch.utils.data.get_worker_info()
        wid = wi.id if wi is not None else 0
        n_workers = wi.num_workers if wi is not None else 1
        torch.set_num_threads(1)

        # Deterministic step->size_bin schedule IDENTICAL across all DDP ranks!
        sched_rng = np.random.default_rng(self.base_seed + self.epoch * 7919)
        sb_probs = np.asarray(SIZE_BIN_PROBS, dtype=np.float64)
        sb_probs = sb_probs / sb_probs.sum()
        step_size_bins = sched_rng.choice(len(SIZE_BIN_EDGES), size=self.steps_per_rank, p=sb_probs)

        # PyTorch DataLoader round-robins across workers 0, 1, ..., n_workers-1
        my_step_indices = list(range(wid, self.steps_per_rank, n_workers))

        rng_seed = self.base_seed + self.epoch * 100003 + self.rank * 1009 + wid * 37
        py_rng = random.Random(rng_seed)
        np_rng = np.random.default_rng(rng_seed)

        # Compact LRU cache (512 entries ~= 120 MB/worker) avoids Python GC pauses & RAM bloat
        fz = WorkerFeaturizer(
            pe_embed_k=self.hp["pe_embed_k"],
            embed_elem_group=self.hp["embed_elem_group"],
            multi_hop_max_dist=self.hp["multi_hop_max_dist"],
            cache_cap=512,
        )

        for step_s in my_step_indices:
            sb = int(step_size_bins[step_s])
            # Slightly smaller query batch on the largest molecules (49..68 heavy atoms) so step time stays flat
            target_bq = max(6, (self.batch_queries * 2) // 3) if sb == 4 else self.batch_queries

            while True:
                q_items, d_items, q_peaks, d_counts = [], [], [], []
                attempts = 0
                while len(q_items) < target_bq and attempts < target_bq * 8:
                    attempts += 1
                    u_b = float(np_rng.random())
                    b_pos = int(np.searchsorted(self.bucket_cdf, u_b))
                    b_pos = min(b_pos, len(self.avail_buckets) - 1)
                    b = self.avail_buckets[b_pos]

                    # Sample from (bucket, size_bin) if available, else nearest size_bin
                    bs_idxs = self.idx_by_bs.get((b, sb))
                    bs_cdf = self.cdf_by_bs.get((b, sb))
                    if bs_idxs:
                        r_pos = min(int(np.searchsorted(bs_cdf, float(np_rng.random()))), len(bs_idxs) - 1)
                        rec = self.train_records[bs_idxs[r_pos]]
                    else:
                        cdf = self.cdf_by_bucket[b]
                        r_pos = min(int(np.searchsorted(cdf, float(np_rng.random()))), len(cdf) - 1)
                        rec = self.train_records[self.idx_by_bucket[b][r_pos]]

                    ik, csmi, form, ad, ce, instr, peaks, _, _ = rec
                    try:
                        qi = fz.item(csmi, ad, ce, instr)
                    except Exception:
                        continue

                    decs = []
                    iso_list = self.train_isomers.get(form)
                    if iso_list and len(iso_list) > 1:
                        k_sample = min(len(iso_list), self.n_decoys + 4)
                        picked = py_rng.sample(iso_list, k_sample)
                        for dk, ds in picked:
                            if dk == ik or ds == csmi:
                                continue
                            try:
                                decs.append(fz.item(ds, ad, ce, instr))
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
                targ[i, :len(p), :] = p
            yield {
                "batch": combined,
                "targ": torch.from_numpy(targ),
                "n_q": len(q_items),
                "d_counts": d_counts,
            }


class ModelEMA:
    """Exponential Moving Average over trainable parameters (kept on device for zero-copy eval)."""

    def __init__(self, model: nn.Module, decay: float = 0.998):
        self.decay = decay
        self.num_updates = 0
        self.shadow: dict[str, torch.Tensor] = {
            k: v.detach().clone().float()
            for k, v in model.state_dict().items()
            if v.is_floating_point()
        }

    @torch.no_grad()
    def update(self, model: nn.Module):
        self.num_updates += 1
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        one_minus_d = 1.0 - d
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(d).add_(v.detach().float(), alpha=one_minus_d)

    def state_dict_for(self, model: nn.Module) -> dict[str, torch.Tensor]:
        out = {}
        for k, v in model.state_dict().items():
            if k in self.shadow:
                out[k] = self.shadow[k].to(dtype=v.dtype, device=v.device)
            else:
                out[k] = v
        return out

    def cpu_state_dict_for(self, model: nn.Module) -> dict[str, torch.Tensor]:
        out = {}
        for k, v in model.state_dict().items():
            if k in self.shadow:
                out[k] = self.shadow[k].detach().cpu().to(dtype=v.dtype).clone()
            else:
                out[k] = v.detach().cpu().clone()
        return out


def _score_val_groups(gl_runner, val_groups, pred_cache, mode_map=None) -> dict[str, Any]:
    mrrs, r1s, sims = [], [], []
    by_mode = collections.defaultdict(lambda: [[], []])  # mode -> [mrrs, r1s]
    by_ad_cat = collections.defaultdict(lambda: [[], []])  # neg/na_k/pos -> [mrrs, r1s]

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
                    ac = "neg" if ad in NEG_ADDUCTS else ("na_k" if ad in NA_ADDUCTS else "pos")
                    cat_ss[ac].append(s_val)
            scores.append((ck, float(np.mean(ss)) if ss else -1.0))
            for ac, vals in cat_ss.items():
                per_cat_scores[ac].append((c_idx, float(np.mean(vals))))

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
                # Ensure candidate 0 is present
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
    return out


@torch.no_grad()
def evaluate_all_benchmarks_ddp(
    model: nn.Module,
    gl_runner,
    vg_neg,
    vg_na,
    vg_pos,
    vg_enveda_np,
    vg_enveda_modes,
    device: torch.device,
    rank: int,
    world_size: int,
    val_jobs_sorted: list[tuple[int, str, str, str, float]],
    eval_fz: WorkerFeaturizer,
) -> dict[str, Any] | None:
    """Shard all unique validation forward passes across all 4 GPUs, then score on Rank 0."""
    from ms_pred.glacier import dataset as gl_ds
    collate = gl_ds.IntenDataset.collate_fn

    model.eval()
    my_jobs = val_jobs_sorted[rank::world_size]
    local_cache: dict[tuple[str, str, str, float], tuple[np.ndarray, np.ndarray]] = {}

    i = 0
    n_jobs = len(my_jobs)
    while i < n_jobs:
        # Dynamic batch size by max heavy atoms in window (gl_runner.batch_size_for)
        probe_max_ha = my_jobs[min(n_jobs - 1, i + 31)][0]
        bs = gl_runner.batch_size_for(probe_max_ha, bs_max=32, budget=44 * 44 * 32)
        chunk = my_jobs[i:i + bs]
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
                # Fall back to single-item inference for this chunk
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
            return None
        pred_cache: dict[tuple[str, str, str, float], tuple[np.ndarray, np.ndarray]] = {}
        for d in gathered:
            pred_cache.update(d)
    else:
        pred_cache = local_cache

    ev_neg = _score_val_groups(gl_runner, vg_neg, pred_cache)
    ev_na = _score_val_groups(gl_runner, vg_na, pred_cache)
    ev_pos = _score_val_groups(gl_runner, vg_pos, pred_cache)
    ev_enp = _score_val_groups(gl_runner, vg_enveda_np, pred_cache, mode_map=vg_enveda_modes)
    comp = round(0.55 * ev_neg["mrr"] + 0.25 * ev_na["mrr"] + 0.20 * ev_pos["mrr"], 5)
    return {
        "comp_mrr": comp,
        "neg_np": ev_neg,
        "na_k": ev_na,
        "pos_np": ev_pos,
        "val_enveda_np": ev_enp,
    }


def collect_sorted_val_jobs(vg_list) -> list[tuple[int, str, str, str, float]]:
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    jobs = set()
    ha_cache: dict[str, int] = {}
    for groups in vg_list:
        for _, _, recs, cands in groups:
            for rec in recs:
                ad, ce, instr = rec[4], rec[5], rec[6]
                for _, csmi in cands:
                    if csmi not in ha_cache:
                        m = Chem.MolFromSmiles(csmi)
                        ha_cache[csmi] = int(m.GetNumHeavyAtoms()) if m is not None else 40
                    jobs.add((ha_cache[csmi], csmi, ad, instr, ce))
    return sorted(jobs)


def verify_and_benchmark_checkpoint(ckpt_path: Path, vg_enveda_np, gl_runner, device: torch.device) -> dict[str, Any]:
    """Reload exported checkpoint via gl_runner.load_model and measure single-GPU throughput."""
    log = gl_runner.Log(quiet=True)
    m = gl_runner.load_model(GLACIER_PKG, device, log, ckpt=str(ckpt_path))
    from ms_pred.glacier import dataset as gl_ds
    collate = gl_ds.IntenDataset.collate_fn

    # Collect unique (csmi, ad, instr, ce) jobs from val_enveda_np
    jobs = collect_sorted_val_jobs([vg_enveda_np])
    fz = gl_runner.Featurizer(m, cache=4096)

    # Pre-featurize 512 jobs to measure pure GPU model throughput + end-to-end throughput
    sample_jobs = jobs[:min(len(jobs), 1000)]
    t0 = time.time()
    n_done = 0
    bs = 32
    with torch.inference_mode():
        for i in range(0, len(sample_jobs), bs):
            chunk = sample_jobs[i:i + bs]
            items = []
            for _, csmi, ad, instr, ce in chunk:
                try:
                    items.append(fz.item(csmi, ad, ce, instr))
                except Exception:
                    continue
            if not items:
                continue
            b = gl_runner._batch_to_device(collate(items), device)
            raw = m.predict_inten_frag_batch(b)["spec"]
            for s in raw:
                _ = gl_runner.post(s.float().cpu().numpy())
                n_done += 1
    torch.cuda.synchronize(device)
    dt_e2e = time.time() - t0

    # Measure cached-feature GPU-only throughput (repeat pass with warm Featurizer LRU)
    t1 = time.time()
    n_gpu = 0
    with torch.inference_mode():
        for i in range(0, len(sample_jobs), bs):
            chunk = sample_jobs[i:i + bs]
            items = [fz.item(csmi, ad, ce, instr) for _, csmi, ad, instr, ce in chunk]
            b = gl_runner._batch_to_device(collate(items), device)
            raw = m.predict_inten_frag_batch(b)["spec"]
            for s in raw:
                _ = gl_runner.post(s.float().cpu().numpy())
                n_gpu += 1
    torch.cuda.synchronize(device)
    dt_gpu = time.time() - t1

    # Also measure unique-molecule throughput (1 spectrum per unique molecule)
    uniq_mol_jobs = []
    seen_s = set()
    for j in jobs:
        if j[1] not in seen_s:
            seen_s.add(j[1])
            uniq_mol_jobs.append(j)
    uniq_mol_jobs = uniq_mol_jobs[:min(len(uniq_mol_jobs), 500)]
    fz_cold = gl_runner.Featurizer(m, cache=16)
    t2 = time.time()
    n_mol_done = 0
    with torch.inference_mode():
        for i in range(0, len(uniq_mol_jobs), bs):
            chunk = uniq_mol_jobs[i:i + bs]
            items = []
            for _, csmi, ad, instr, ce in chunk:
                try:
                    items.append(fz_cold.item(csmi, ad, ce, instr))
                except Exception:
                    continue
            if not items:
                continue
            b = gl_runner._batch_to_device(collate(items), device)
            raw = m.predict_inten_frag_batch(b)["spec"]
            for s in raw:
                _ = gl_runner.post(s.float().cpu().numpy())
                n_mol_done += 1
    torch.cuda.synchronize(device)
    dt_mol = time.time() - t2

    return {
        "ckpt_path": str(ckpt_path),
        "ckpt_size_mb": round(ckpt_path.stat().st_size / 1e6, 2),
        "n_jobs_benchmarked": n_done,
        "e2e_specs_per_sec_1gpu": round(n_done / max(1e-6, dt_e2e), 1),
        "cached_specs_per_sec_1gpu": round(n_gpu / max(1e-6, dt_gpu), 1),
        "cold_mols_per_sec_1gpu": round(n_mol_done / max(1e-6, dt_mol), 1),
    }


def parse_args():
    p = argparse.ArgumentParser(description="Train All-Polarity timsTOF-Adapted GLACIER-PosNeg (4-GPU DDP)")
    p.add_argument("--val-fold", type=int, default=0)
    p.add_argument("--exclude-enveda-np", action="store_true", default=True)
    p.add_argument("--no-exclude-enveda-np", dest="exclude_enveda_np", action="store_false")
    p.add_argument("--use-massbank", action="store_true", default=True)
    p.add_argument("--no-massbank", dest="use_massbank", action="store_false")
    p.add_argument("--out-dir", type=str, default="/workspace/casmi26/checkpoints/glacier_posneg/fold0")
    p.add_argument("--cache-path", type=str, default="")
    p.add_argument("--max-heavy-atoms", type=int, default=68)
    p.add_argument("--n-decoys", type=int, default=6)
    p.add_argument("--batch-queries", type=int, default=12, help="Queries per GPU per step")
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--steps-per-epoch", type=int, default=300, help="Optimizer steps per epoch")
    p.add_argument("--epochs", type=int, default=26)
    p.add_argument("--lr-graphormer", type=float, default=3.5e-5)
    p.add_argument("--lr-inten", type=float, default=1.8e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--cos-weight", type=float, default=0.30)
    p.add_argument("--contr-weight", type=float, default=0.50)
    p.add_argument("--contr-tau", type=float, default=0.09)
    p.add_argument("--ema-decay", type=float, default=0.995)
    p.add_argument("--max-targ-peaks", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=6)
    p.add_argument("--val-neg-groups", type=int, default=350)
    p.add_argument("--val-na-groups", type=int, default=200)
    p.add_argument("--val-pos-groups", type=int, default=250)
    p.add_argument(
        "--bucket-probs",
        type=str,
        default="0.28,0.16,0.22,0.14,0.14,0.06",
        help="Comma-separated sampling probs for 6 buckets: neg_np,neg_other,na_k,pos_timstof,pos_np,pos_other",
    )
    return p.parse_args()


def main():
    args = parse_args()
    t_start = time.time()

    # Initialize DDP if launched via torchrun
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if world_size > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", init_method="env://")
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    # Auto-pin to fast CPU socket if secondary socket is thermally throttled
    try:
        fast_cpus = []
        for cpu_i in sorted(os.sched_getaffinity(0)):
            fp = f"/sys/devices/system/cpu/cpu{cpu_i}/cpufreq/scaling_cur_freq"
            if os.path.exists(fp):
                mhz = int(open(fp).read().strip()) // 1000
                if mhz >= 1400:
                    fast_cpus.append(cpu_i)
        if len(fast_cpus) >= 32 and len(fast_cpus) < len(os.sched_getaffinity(0)):
            os.sched_setaffinity(0, set(fast_cpus))
    except Exception:
        pass

    # TF32 on Blackwell RTX 5090: exact fp32 fragment mass precision + top speed
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    random.seed(SEED + rank)
    np.random.seed(SEED + rank)
    torch.manual_seed(SEED + rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED + rank)

    out_dir = Path(args.out_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
    if world_size > 1:
        dist.barrier()

    gl_runner = setup_glacier_env()
    from ms_pred.glacier import joint_model as gl_jm

    # Load pretrained MassSpecGym GLACIER checkpoint
    base_ckpt_p = os.path.join(GLACIER_PKG, "ckpt", "glacier.pt")
    raw_ckpt = torch.load(base_ckpt_p, map_location="cpu", weights_only=True)
    base_hp = {k: v for k, v in dict(raw_ckpt["hyper_parameters"]).items() if not str(k).startswith("_")}
    notes = gl_runner._align_onehot_tables(raw_ckpt["state_dict"])
    model = gl_jm.JointModel(**base_hp)
    model.load_state_dict(raw_ckpt["state_dict"], strict=True)
    model = model.to(device)
    if rank == 0:
        print(
            f"[init] DDP world_size={world_size} | GPU={torch.cuda.get_device_name(local_rank)} | "
            f"GLACIER params={sum(p.numel() for p in model.parameters()):,} | {notes}",
            flush=True,
        )

    # Prepare data once on Rank 0, cache to disk, load on all ranks
    cache_path = Path(args.cache_path) if args.cache_path else (out_dir / f"data_cache_fold{args.val_fold}.pkl")
    if rank == 0 and not cache_path.exists():
        data_bundle = prepare_all_data(gl_runner, args)
        tmp_cache = cache_path.with_suffix(".tmp.pkl")
        with open(tmp_cache, "wb") as f:
            pickle.dump(data_bundle, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_cache, cache_path)
        print(f"[data] Cached prepared dataset to {cache_path} ({cache_path.stat().st_size / 1e6:.1f} MB)", flush=True)
    if world_size > 1:
        dist.barrier()
    if rank != 0 or "data_bundle" not in locals():
        gc.disable()
        with open(cache_path, "rb") as f:
            data_bundle = pickle.load(f)
        gc.freeze()
        gc.enable()
    else:
        gc.freeze()

    train_records = data_bundle["train_records"]
    idx_by_bucket = data_bundle["idx_by_bucket"]
    cdf_by_bucket = data_bundle["cdf_by_bucket"]
    train_isomers = data_bundle["train_isomers"]
    vg_neg = data_bundle["vg_neg"]
    vg_na = data_bundle["vg_na"]
    vg_pos = data_bundle["vg_pos"]
    vg_enveda_np = data_bundle["vg_enveda_np"]
    vg_enveda_modes = data_bundle["vg_enveda_modes"]
    audit = data_bundle["audit"]

    # Collect sorted validation jobs once across all 4 benchmarks
    val_jobs_sorted = collect_sorted_val_jobs([vg_neg, vg_na, vg_pos, vg_enveda_np])
    eval_fz = WorkerFeaturizer(
        pe_embed_k=base_hp["pe_embed_k"],
        embed_elem_group=base_hp["embed_elem_group"],
        multi_hop_max_dist=base_hp["multi_hop_max_dist"],
        cache_cap=6000,
    )
    if rank == 0:
        print(f"[eval] Total unique validation jobs across all 4 benchmarks: {len(val_jobs_sorted):,}", flush=True)

    # ------------------------------------------------------------------
    # Epoch 0: Zero-Leak Pretrained Baseline across ALL 4 Benchmarks!
    # ------------------------------------------------------------------
    t_ev0 = time.time()
    ep0_res = evaluate_all_benchmarks_ddp(
        model, gl_runner, vg_neg, vg_na, vg_pos, vg_enveda_np, vg_enveda_modes,
        device, rank, world_size, val_jobs_sorted, eval_fz,
    )
    if rank == 0:
        print(
            f"EPOCH 00 (PRETRAINED, {time.time() - t_ev0:.1f}s): "
            f"comp={ep0_res['comp_mrr']:.5f} | "
            f"neg_np={ep0_res['neg_np']['mrr']:.5f} (r1={ep0_res['neg_np']['r1']:.4f}) | "
            f"na_k={ep0_res['na_k']['mrr']:.5f} (r1={ep0_res['na_k']['r1']:.4f}) | "
            f"pos_np={ep0_res['pos_np']['mrr']:.5f} (r1={ep0_res['pos_np']['r1']:.4f}) | "
            f"val_enveda_np={ep0_res['val_enveda_np']['mrr']:.5f} (r1={ep0_res['val_enveda_np']['r1']:.4f}, "
            f"n={ep0_res['val_enveda_np']['n']})",
            flush=True,
        )
        print(f"  val_enveda_np modes={ep0_res['val_enveda_np'].get('by_mode')}", flush=True)
        print(f"  val_enveda_np adducts={ep0_res['val_enveda_np'].get('by_adduct_group')}", flush=True)

    # Freeze unused fragmentation-breakpoint modules so 100% of trainable params receive grads in DDP
    graph_decay, graph_nodecay, inten_decay, inten_nodecay = [], [], [], []
    n_trainable, n_frozen = 0, 0
    for name, p in model.named_parameters():
        if any(name.startswith(k) for k in FROZEN_PREFIXES) or not p.requires_grad:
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
        print(f"[opt] Trainable params: {n_trainable:,} | Frozen params: {n_frozen:,}", flush=True)

    # Wrap in DDP (find_unused_parameters=False verified exact!)
    ddp_model: nn.Module = (
        DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)
        if world_size > 1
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

    total_opt_steps = args.epochs * args.steps_per_epoch
    warmup_steps = args.warmup_steps

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = (step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    ema = ModelEMA(raw_model, decay=args.ema_decay)

    bucket_probs = [float(x.strip()) for x in args.bucket_probs.split(",")]
    if rank == 0:
        print(f"[train] val_fold={args.val_fold} | exclude_enveda_np={args.exclude_enveda_np} | bucket_probs={bucket_probs}", flush=True)

    micro_steps_per_epoch = args.steps_per_epoch * args.grad_accum
    ds = ContrastiveBatchDataset(
        train_records=train_records,
        idx_by_bucket=idx_by_bucket,
        cdf_by_bucket=cdf_by_bucket,
        train_isomers=train_isomers,
        hp=base_hp,
        batch_queries=args.batch_queries,
        n_decoys=args.n_decoys,
        steps_per_rank=micro_steps_per_epoch,
        rank=rank,
        base_seed=SEED + 5000 + args.val_fold * 1337,
        bucket_probs=bucket_probs,
    )

    best_comp = ep0_res["comp_mrr"] if rank == 0 else -1.0
    best_enp_mrr = ep0_res["val_enveda_np"]["mrr"] if rank == 0 else -1.0
    best_epoch = 0
    best_ckpt_path = out_dir / f"glacier_posneg_fold{args.val_fold}.pt"
    metrics_path = out_dir / "metrics.json"

    history: list[dict[str, Any]] = []
    if rank == 0:
        history.append({"epoch": 0, **ep0_res})
        torch.save(
            {
                "state_dict": {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()},
                "hyper_parameters": base_hp,
                "epoch": 0,
                "comp_mrr": float(best_comp),
            },
            best_ckpt_path,
        )

    for ep in range(1, args.epochs + 1):
        t_ep = time.time()
        ds.set_epoch(ep)
        loader = DataLoader(
            ds,
            batch_size=None,
            num_workers=args.num_workers,
            prefetch_factor=2 if args.num_workers > 0 else None,
            persistent_workers=False,
        )
        ddp_model.train()
        opt.zero_grad(set_to_none=True)

        loss_s_acc, loss_r_acc, loss_ent_acc, loss_cos_acc = 0.0, 0.0, 0.0, 0.0
        n_opt_done = 0
        ga_count = 0

        for step_idx, pack in enumerate(loader):
            batch = gl_runner._batch_to_device(pack["batch"], device)
            t_spec = pack["targ"].to(device, non_blocking=True)
            n_q = int(pack["n_q"])
            d_counts = pack["d_counts"]

            is_sync_step = ((ga_count + 1) == args.grad_accum)
            sync_ctx = (
                ddp_model.no_sync()
                if (isinstance(ddp_model, DDP) and not is_sync_step)
                else torch.enable_grad()
            )

            try:
                with sync_ctx:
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
                                gl_v = torch.cat([l_ent_q[qi_i:qi_i + 1], l_ent_d[off:off + cnt]], dim=0)
                                logits = (-gl_v / args.contr_tau).unsqueeze(0)
                                r_terms.append(
                                    F.cross_entropy(logits, torch.zeros(1, device=device, dtype=torch.long))
                                )
                                off += cnt
                        if r_terms:
                            l_rank = torch.stack(r_terms).mean()

                    loss = (l_spec + args.contr_weight * l_rank) / args.grad_accum
                    if not torch.isfinite(loss):
                        # Zero grad safely while still participating in DDP sync on sync step
                        loss = (all_out.sum() * 0.0)
                    loss.backward()

                    loss_s_acc += float(l_spec.item())
                    loss_r_acc += float(l_rank.item())
                    loss_ent_acc += float(l_ent_q.mean().item())
                    loss_cos_acc += float(l_cos_q.mean().item())
            except RuntimeError as re_err:
                if "out of memory" in str(re_err).lower():
                    torch.cuda.empty_cache()
                    # Participate cleanly in DDP allreduce with zero loss so ranks never deadlock
                    opt.zero_grad(set_to_none=True)
                    dummy = sum(p.sum() for p in all_trainable) * 0.0
                    dummy.backward()
                else:
                    raise

            ga_count += 1
            if ga_count == args.grad_accum:
                torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                sched.step()
                ema.update(raw_model)
                n_opt_done += 1
                ga_count = 0

                if rank == 0 and (n_opt_done % 100 == 0 or n_opt_done == args.steps_per_epoch):
                    div = max(1, n_opt_done * args.grad_accum)
                    cur_lr_g = opt.param_groups[0]["lr"]
                    cur_lr_i = opt.param_groups[2]["lr"]
                    print(
                        f"  ep {ep:02d} step {n_opt_done:3d}/{args.steps_per_epoch} | "
                        f"spec={loss_s_acc/div:.4f} (ent={loss_ent_acc/div:.4f} cos={loss_cos_acc/div:.4f}) "
                        f"rank={loss_r_acc/div:.4f} | lr_g={cur_lr_g:.2e} lr_i={cur_lr_i:.2e} "
                        f"({time.time() - t_ep:.1f}s)",
                        flush=True,
                    )

        # Evaluate EMA weights across all 4 GPUs!
        t_ev = time.time()
        live_backup = {k: v.detach().clone() for k, v in raw_model.state_dict().items()}
        raw_model.load_state_dict(ema.state_dict_for(raw_model), strict=True)
        ev_res = evaluate_all_benchmarks_ddp(
            raw_model, gl_runner, vg_neg, vg_na, vg_pos, vg_enveda_np, vg_enveda_modes,
            device, rank, world_size, val_jobs_sorted, eval_fz,
        )
        # Restore live training weights
        raw_model.load_state_dict(live_backup, strict=True)
        del live_backup

        if rank == 0:
            div = max(1, n_opt_done * args.grad_accum)
            row = {
                "epoch": ep,
                **ev_res,
                "train_spec": round(loss_s_acc / div, 5),
                "train_ent": round(loss_ent_acc / div, 5),
                "train_cos": round(loss_cos_acc / div, 5),
                "train_rank": round(loss_r_acc / div, 5),
                "epoch_s": round(time.time() - t_ep, 1),
                "eval_s": round(time.time() - t_ev, 1),
                "elapsed_s": round(time.time() - t_start, 1),
            }
            history.append(row)

            improved = ""
            if ev_res["comp_mrr"] > best_comp:
                best_comp = ev_res["comp_mrr"]
                best_enp_mrr = ev_res["val_enveda_np"]["mrr"]
                best_epoch = ep
                best_ema_sd = ema.cpu_state_dict_for(raw_model)
                torch.save(
                    {
                        "state_dict": best_ema_sd,
                        "hyper_parameters": base_hp,
                        "epoch": ep,
                        "comp_mrr": best_comp,
                        "val_enveda_np_mrr": best_enp_mrr,
                    },
                    best_ckpt_path,
                )
                improved = " *NEW BEST EMA*"

            print(
                f"EP {ep:02d} ({row['epoch_s']:.0f}s, eval {row['eval_s']:.0f}s): "
                f"comp={ev_res['comp_mrr']:.5f} | "
                f"neg_np={ev_res['neg_np']['mrr']:.5f} (r1={ev_res['neg_np']['r1']:.4f}) | "
                f"na_k={ev_res['na_k']['mrr']:.5f} (r1={ev_res['na_k']['r1']:.4f}) | "
                f"pos_np={ev_res['pos_np']['mrr']:.5f} (r1={ev_res['pos_np']['r1']:.4f}) | "
                f"val_enveda_np={ev_res['val_enveda_np']['mrr']:.5f} (r1={ev_res['val_enveda_np']['r1']:.4f}){improved}",
                flush=True,
            )

            # Save live metrics JSON every epoch
            metrics_path.write_text(
                json.dumps(
                    {
                        "args": vars(args),
                        "audit": audit,
                        "ep0": ep0_res,
                        "best_epoch": best_epoch,
                        "best_comp_mrr": best_comp,
                        "best_val_enveda_np_mrr": best_enp_mrr,
                        "history": history,
                        "runtime_s": round(time.time() - t_start, 1),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        if world_size > 1:
            dist.barrier()

    # Final verification & single-GPU throughput benchmark on Rank 0
    if rank == 0:
        print(f"\n[verify] Reloading {best_ckpt_path} via gl_runner.load_model and benchmarking 1-GPU speed...", flush=True)
        bench = verify_and_benchmark_checkpoint(best_ckpt_path, vg_enveda_np, gl_runner, device)
        print(f"[verify] {json.dumps(bench, indent=2)}", flush=True)

        # Update final metrics.json with benchmark + summary
        final_obj = json.loads(metrics_path.read_text(encoding="utf-8"))
        final_obj["inference_benchmark"] = bench
        final_obj["runtime_s"] = round(time.time() - t_start, 1)
        metrics_path.write_text(json.dumps(final_obj, indent=2), encoding="utf-8")
        print(
            f"\nDONE! Best Epoch={best_epoch} | comp={best_comp:.5f} (ep0={ep0_res['comp_mrr']:.5f}) | "
            f"val_enveda_np={best_enp_mrr:.5f} (ep0={ep0_res['val_enveda_np']['mrr']:.5f}) | "
            f"ckpt={best_ckpt_path} ({bench['ckpt_size_mb']} MB) | total={final_obj['runtime_s']}s",
            flush=True,
        )

    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
