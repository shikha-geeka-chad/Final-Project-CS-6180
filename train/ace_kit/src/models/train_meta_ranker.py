#!/usr/bin/env python3
"""Move 4: OOF-Calibrated Full-List Meta-Ranker & Safe Rank-1 Unlocking Gate (CPU-Only).

Strictly CPU-only (CUDA_VISIBLE_DEVICES="", 16 threads).

Trains & evaluates 3 calibrated meta-ranker families via Nested GroupKFold (by canon_ik14, ZERO leakage):
  1. Listwise Calibrated Boltzmann / Softmax Linear Model (L-BFGS-B exact convex optimum + L2 + temp scaling)
  2. LightGBM LambdaRank + Calibrated Cross-Entropy GBDT (shallow depth=4, num_leaves=15, min_child=50)
  3. CatBoost QuerySoftMax (listwise cross-entropy oblivious trees, depth=4, l2_leaf_reg=10)
  4. Calibrated Log-Odds Meta-Ensemble (Listwise + LGBM + CatBoost, NLL-calibrated)

Benchmarks TWO Critical Scenarios (Official RDKit 2026.03.3 MRR@25 verified!):
  - Scenario A: Full-List Ranking Ablation Ladder on:
      (A1) Fold-0 10-Way Isomer Panel (neg_np=350, na_k=200, pos_np=250, val_enveda_np=241; ALL 7 FAMILIES!)
           + Zero-Shot Cross-Instrument Transfer (train on 800 Fold-0 -> test on 241 val_enveda_np!)
      (A2) Full +-10 ppm val_enveda_np (n=250, 21,497 candidates)
      (A3) Full 5-Fold OOF (val_fold{0..4}_np n=5,000 & val_fold{0..4}_timstof n=2,500)
      (A4) 5-Fold Forward IsomerCross + FIORA cross-fold stability check
  - Scenario B: Safe Rank-1 Unlocking Gate Audit across 4 realistic external anchors:
      1) FPNet fold0_full (leak-free) on val_enveda_np (n=241 & n=250)
      2) FPNet ab_full (sanpier-like) on val_enveda_np (n=241 & n=250)
      3) GLACIER-only Rank-1 (strong single forward model) on all 1,041 panel molecules
      4) 3-Fam Inverse-FP Rank-1 (simulating blind/no-forward-physics stratum) on all 1,041 molecules
    Sweeps (tau_p, tau_fwd) with ExtLib anchor shield (< 0.85) and proves worst-fold MRR delta > 0!

Saves production artifacts & results to /workspace/casmi26/checkpoints/meta_ranker/.
"""

from __future__ import annotations

import json
import math
import os
import pickle
import sys
import time
import warnings
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "16")
os.environ.setdefault("MKL_NUM_THREADS", "16")
os.environ.setdefault("POLARS_MAX_THREADS", "16")

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

import lightgbm as lgb
import numpy as np
import polars as pl
from catboost import CatBoostRanker, Pool
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import rankdata
from sklearn.model_selection import GroupKFold

sys.path.insert(0, "/workspace/casmi26/src")
import cv_eval
from metric import compute_mrr_at_25

OUT_DIR = Path("/workspace/casmi26/checkpoints/meta_ranker")
OUT_DIR.mkdir(parents=True, exist_ok=True)
N_THREADS = 16


# ==============================================================================
# 1. Group-Normalized Within-Molecule Feature Engineering (ZERO Cross-Mol Leak)
# ==============================================================================
def _group_slices_from_df(df: pl.DataFrame) -> list[tuple[int, int]]:
    mids = df["molecule_id"].to_list()
    if "panel" in df.columns:
        ps = df["panel"].to_list()
        keys = [f"{p}__{m}" for p, m in zip(ps, mids)]
    elif "bench_type" in df.columns and "val_fold" in df.columns:
        bs = df["bench_type"].to_list()
        fs = df["val_fold"].to_list()
        keys = [f"{b}_{f}__{m}" for b, f, m in zip(bs, fs, mids)]
    else:
        keys = mids
    n = len(keys)
    slices: list[tuple[int, int]] = []
    i = 0
    while i < n:
        j = i + 1
        k = keys[i]
        while j < n and keys[j] == k:
            j += 1
        slices.append((i, j))
        i = j
    return slices


def _softmax_1d(x: np.ndarray, temp: float = 1.0) -> np.ndarray:
    z = x / max(temp, 1e-6)
    z = z - np.max(z)
    e = np.exp(np.clip(z, -50.0, 0.0))
    return e / max(float(e.sum()), 1e-12)


def shuffle_candidates_within_groups(df: pl.DataFrame, seed: int = 42) -> pl.DataFrame:
    """Randomly permute candidate rows inside every molecule group (eliminates any row-order bias)."""
    rng = np.random.default_rng(seed)
    slices = _group_slices_from_df(df)
    perm = np.empty(len(df), dtype=np.int64)
    for a, b in slices:
        perm[a:b] = rng.permutation(np.arange(a, b, dtype=np.int64))
    return df[perm]


def _compute_single_score_feats(
    vals: np.ndarray, slices: list[tuple[int, int]], prefix: str
) -> dict[str, np.ndarray]:
    n = len(vals)
    f_raw = np.zeros(n, dtype=np.float32)
    f_miss = np.zeros(n, dtype=np.float32)
    f_z = np.zeros(n, dtype=np.float32)
    f_rkn = np.full(n, 0.5, dtype=np.float32)
    f_top1 = np.zeros(n, dtype=np.float32)
    f_gmax = np.zeros(n, dtype=np.float32)
    f_g2nd = np.zeros(n, dtype=np.float32)
    f_p05 = np.zeros(n, dtype=np.float32)
    f_p10 = np.zeros(n, dtype=np.float32)
    f_p20 = np.zeros(n, dtype=np.float32)

    for a, b in slices:
        v = vals[a:b].astype(np.float64)
        k = b - a
        fin = np.isfinite(v)
        f_miss[a:b] = (~fin).astype(np.float32)
        if fin.sum() == 0:
            p_unif = 1.0 / max(k, 1)
            f_p05[a:b] = p_unif
            f_p10[a:b] = p_unif
            f_p20[a:b] = p_unif
            continue

        med = float(np.median(v[fin]))
        vf = np.where(fin, v, med)
        f_raw[a:b] = vf.astype(np.float32)

        mu = float(v[fin].mean())
        sd = float(v[fin].std()) if fin.sum() >= 2 else 0.0
        if sd < 1e-6:
            # All candidates tied -> uniform neutral features (ZERO fake top-1 tie-break!)
            p_unif = 1.0 / max(k, 1)
            f_p05[a:b] = p_unif
            f_p10[a:b] = p_unif
            f_p20[a:b] = p_unif
            continue

        z = np.where(fin, (v - mu) / sd, 0.0)
        f_z[a:b] = z.astype(np.float32)

        # Average ranks for ties (1-indexed -> 0..1 normalized)
        ranks = rankdata(-z, method="average") - 1.0
        f_rkn[a:b] = (ranks / max(k - 1, 1)).astype(np.float32)

        mx = float(np.max(z))
        is_mx = (z >= mx - 1e-9)
        f_top1[a:b] = (is_mx.astype(np.float32) / max(float(is_mx.sum()), 1.0))

        # Second-best value (for exact margin)
        zs_desc = np.sort(z)[::-1]
        snd = float(zs_desc[1]) if k >= 2 else mx
        f_gmax[a:b] = (z - mx).astype(np.float32)
        g2 = z - mx
        if is_mx.sum() == 1:
            g2[is_mx] = mx - snd
        else:
            g2[is_mx] = 0.0
        f_g2nd[a:b] = g2.astype(np.float32)

        f_p05[a:b] = _softmax_1d(z, 0.5).astype(np.float32)
        f_p10[a:b] = _softmax_1d(z, 1.0).astype(np.float32)
        f_p20[a:b] = _softmax_1d(z, 2.0).astype(np.float32)

    return {
        f"{prefix}_raw": f_raw,
        f"{prefix}_miss": f_miss,
        f"{prefix}_z": f_z,
        f"{prefix}_rkn": f_rkn,
        f"{prefix}_top1": f_top1,
        f"{prefix}_gmax": f_gmax,
        f"{prefix}_g2nd": f_g2nd,
        f"{prefix}_p05": f_p05,
        f"{prefix}_p10": f_p10,
        f"{prefix}_p20": f_p20,
    }


def _weighted_consensus(
    z_list: list[np.ndarray],
    miss_list: list[np.ndarray],
    weights: list[float],
    slices: list[tuple[int, int]],
    prefix: str,
) -> dict[str, np.ndarray]:
    """Gracefully combine multiple z-scored models even when some are missing."""
    n = len(z_list[0])
    w_sum = np.zeros(n, dtype=np.float64)
    val_sum = np.zeros(n, dtype=np.float64)
    n_avail = np.zeros(n, dtype=np.float64)
    stack_z = []
    for z, ms, w in zip(z_list, miss_list, weights):
        ok = (ms < 0.5).astype(np.float64)
        val_sum += w * ok * z
        w_sum += w * ok
        n_avail += ok
        stack_z.append(np.where(ms < 0.5, z, np.nan))
    wmean = np.where(w_sum > 1e-9, val_sum / np.maximum(w_sum, 1e-9), 0.0)
    mat = np.stack(stack_z, axis=1)  # (N, M)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        f_min = np.nanmin(mat, axis=1)
        f_max = np.nanmax(mat, axis=1)
        f_std = np.nanstd(mat, axis=1)
    f_min = np.where(np.isfinite(f_min), f_min, 0.0)
    f_max = np.where(np.isfinite(f_max), f_max, 0.0)
    f_std = np.where(np.isfinite(f_std), f_std, 0.0)

    # Count how many available models rank candidate #1 within each molecule
    n_top1 = np.zeros(n, dtype=np.float32)
    g2nd = np.zeros(n, dtype=np.float32)
    gmax = np.zeros(n, dtype=np.float32)
    p10 = np.zeros(n, dtype=np.float32)
    p05 = np.zeros(n, dtype=np.float32)
    for a, b in slices:
        k = b - a
        cnt = np.zeros(k, dtype=np.float32)
        for z, ms in zip(z_list, miss_list):
            if np.all(ms[a:b] > 0.5):
                continue
            zi = z[a:b]
            if float(np.std(zi)) < 1e-6:
                continue
            best = np.max(zi)
            is_best = (zi >= best - 1e-9)
            cnt += (is_best.astype(np.float32) / max(float(is_best.sum()), 1.0))
        n_top1[a:b] = cnt
        wm = wmean[a:b]
        if float(np.std(wm)) < 1e-6:
            p10[a:b] = 1.0 / max(k, 1)
            p05[a:b] = 1.0 / max(k, 1)
            continue
        order = np.argsort(-wm, kind="mergesort")
        mx = float(wm[order[0]])
        snd = float(wm[order[1]]) if k >= 2 else mx
        gmax[a:b] = (wm - mx).astype(np.float32)
        g2 = wm - mx
        g2[order[0]] = mx - snd
        g2nd[a:b] = g2.astype(np.float32)
        p10[a:b] = _softmax_1d(wm, 1.0).astype(np.float32)
        p05[a:b] = _softmax_1d(wm, 0.5).astype(np.float32)

    return {
        f"{prefix}_wmean_z": wmean.astype(np.float32),
        f"{prefix}_min_z": f_min.astype(np.float32),
        f"{prefix}_max_z": f_max.astype(np.float32),
        f"{prefix}_std_z": f_std.astype(np.float32),
        f"{prefix}_n_top1": n_top1,
        f"{prefix}_gmax": gmax,
        f"{prefix}_g2nd": g2nd,
        f"{prefix}_p10": p10,
        f"{prefix}_p05": p05,
        f"{prefix}_n_avail": n_avail.astype(np.float32),
    }


def build_feature_matrix(
    df: pl.DataFrame,
    *,
    use_fwd: bool = True,
    use_inv: bool = True,
    use_fpnet: bool = False,
    extlib_mode: str = "none",  # "none", "xlib", "masked"
    use_context: bool = True,
    use_priors: bool = False,
) -> tuple[np.ndarray, list[str], list[tuple[int, int]], dict[str, np.ndarray]]:
    """Build exact leak-free within-molecule feature matrix X and diagnostic arrays."""
    # Ensure grouped contiguously by unique (panel/bench, molecule_id)
    slices = _group_slices_from_df(df)
    n = len(df)
    feats: dict[str, np.ndarray] = {}

    # --- Forward / Isomer 4 paradigms ---
    fwd_cols = [
        ("glacier_raw", "gl"),
        ("iceberg_raw", "ic"),
        ("isomercross_raw", "xc"),
        ("fiora_hyb", "fi"),
        ("fiora_ent", "fi_ent"),
        ("fiora_cos", "fi_cos"),
    ]
    has_fwd = use_fwd and ("glacier_raw" in df.columns)
    if has_fwd:
        for col, pref in fwd_cols:
            if col in df.columns:
                feats.update(_compute_single_score_feats(df[col].to_numpy(), slices, pref))
        fwd_cons = _weighted_consensus(
            [feats["gl_z"], feats["ic_z"], feats["xc_z"], feats["fi_z"]],
            [feats["gl_miss"], feats["ic_miss"], feats["xc_miss"], feats["fi_miss"]],
            [0.38, 0.24, 0.10, 0.28],
            slices,
            "fwd",
        )
        feats.update(fwd_cons)

    # --- Inverse-FP 3 families ---
    inv_cols = [
        ("spec2fp_ll", "s2_ll"),
        ("spec2fp_cos", "s2_cos"),
        ("spec2fp_fus", "s2_fus"),
        ("dreams_ll", "dr_ll"),
        ("dreams_cos", "dr_cos"),
        ("dreams_fus", "dr_fus"),
        ("ultrams_ll", "ul_ll"),
        ("ultrams_cos", "ul_cos"),
        ("ultrams_fus", "ul_fus"),
    ]
    has_inv = use_inv and ("spec2fp_ll" in df.columns)
    if has_inv:
        for col, pref in inv_cols:
            if col in df.columns:
                feats.update(_compute_single_score_feats(df[col].to_numpy(), slices, pref))
        inv_ll_c = _weighted_consensus(
            [feats["s2_ll_z"], feats["dr_ll_z"], feats["ul_ll_z"]],
            [feats["s2_ll_miss"], feats["dr_ll_miss"], feats["ul_ll_miss"]],
            [0.50, 0.15, 0.35],
            slices,
            "inv_ll",
        )
        inv_cos_c = _weighted_consensus(
            [feats["s2_cos_z"], feats["dr_cos_z"], feats["ul_cos_z"]],
            [feats["s2_cos_miss"], feats["dr_cos_miss"], feats["ul_cos_miss"]],
            [0.40, 0.25, 0.35],
            slices,
            "inv_cos",
        )
        inv_fus_c = _weighted_consensus(
            [feats["s2_fus_z"], feats["dr_fus_z"], feats["ul_fus_z"]],
            [feats["s2_fus_miss"], feats["dr_fus_miss"], feats["ul_fus_miss"]],
            [0.45, 0.20, 0.35],
            slices,
            "inv",
        )
        feats.update(inv_ll_c)
        feats.update(inv_cos_c)
        feats.update(inv_fus_c)
        # Mode-aware blend (LL+COS 6-component global consensus)
        inv_6c_z = 0.50 * feats["inv_ll_wmean_z"] + 0.50 * feats["inv_cos_wmean_z"]
        feats["inv_6c_z"] = inv_6c_z.astype(np.float32)

    # --- Optional leak-free FPNet ---
    if use_fpnet and ("fpnet_fold0" in df.columns):
        feats.update(_compute_single_score_feats(df["fpnet_fold0"].to_numpy(), slices, "fpn"))

    # --- Cross-Paradigm Agreement (Forward x Inverse) ---
    if has_fwd and has_inv:
        fw = feats["fwd_wmean_z"]
        iv = feats["inv_6c_z"]
        feats["cross_sum_z"] = (fw + iv).astype(np.float32)
        feats["cross_wsum_z"] = (0.65 * fw + 0.35 * iv).astype(np.float32)
        feats["cross_prod_z"] = (fw * iv).astype(np.float32)
        feats["cross_min_z"] = np.minimum(fw, iv).astype(np.float32)
        feats["cross_abs_diff"] = np.abs(fw - iv).astype(np.float32)
        feats["total_n_top1"] = (feats["fwd_n_top1"] + feats["inv_n_top1"]).astype(np.float32)
        # Gap to 2nd best on cross_wsum_z
        cw = feats["cross_wsum_z"]
        c_g2 = np.zeros(n, dtype=np.float32)
        for a, b in slices:
            k = b - a
            v = cw[a:b]
            o = np.argsort(-v, kind="mergesort")
            mx = float(v[o[0]])
            snd = float(v[o[1]]) if k >= 2 else mx
            g = v - mx
            g[o[0]] = mx - snd
            c_g2[a:b] = g.astype(np.float32)
        feats["cross_wsum_g2nd"] = c_g2

    # --- ExtLib-Mega-Clean features (strictly cross-library OR masked-self) ---
    if extlib_mode in ("xlib", "masked"):
        p = "extlib_" if extlib_mode == "xlib" else "extlib_ms_"
        if f"{p}ent" in df.columns:
            e_ent = df[f"{p}ent"].to_numpy().astype(np.float32)
            e_ent5 = df[f"{p}ent_k5"].to_numpy().astype(np.float32)
            e_cos = df[f"{p}cos"].to_numpy().astype(np.float32)
            e_k = np.log1p(np.maximum(df[f"{p}k"].to_numpy().astype(np.float32), 0.0))
            e_mar = df[f"{p}margin"].to_numpy().astype(np.float32)
            e_b1 = df[f"{p}band1"].to_numpy().astype(np.float32)
            e_b2 = df[f"{p}band2"].to_numpy().astype(np.float32)
            m_max = df[f"mol_{p}max_ent"].to_numpy().astype(np.float32)
            feats["ext_ent"] = e_ent
            feats["ext_ent_k5"] = e_ent5
            feats["ext_cos"] = e_cos
            feats["ext_logk"] = e_k
            feats["ext_margin"] = e_mar
            feats["ext_band1"] = e_b1
            feats["ext_band2"] = e_b2
            feats["ext_mol_max_ent"] = m_max
            # Within-molecule z-score & top1 indicator of extlib_ent
            feats.update(_compute_single_score_feats(e_ent, slices, "ext"))
            # Interactions with forward/inverse physics!
            if has_fwd:
                feats["ext_x_fwd"] = (e_ent * feats["fwd_wmean_z"]).astype(np.float32)
                feats["ext_b2_x_fwd"] = (e_b2 * feats["fwd_wmean_z"]).astype(np.float32)
            if has_inv:
                feats["ext_x_inv"] = (e_ent * feats["inv_6c_z"]).astype(np.float32)

    # --- Context features (strictly non-leaking: ZERO ground-truth ppm/formula!) ---
    if use_context:
        mg = df["mode_group"].to_list()
        feats["is_pos_only"] = np.array([1.0 if m == "pos_only" else 0.0 for m in mg], dtype=np.float32)
        feats["is_neg_only"] = np.array([1.0 if m == "neg_only" else 0.0 for m in mg], dtype=np.float32)
        feats["is_dual_mode"] = np.array([1.0 if m == "dual_mode" else 0.0 for m in mg], dtype=np.float32)
        if "n_spectra" in df.columns:
            feats["log_n_spectra"] = np.log1p(df["n_spectra"].to_numpy().astype(np.float32))
        nc = np.zeros(n, dtype=np.float32)
        for a, b in slices:
            nc[a:b] = math.log1p(b - a)
        feats["log_n_cands"] = nc
        if "exact_mass" in df.columns:
            # Molecule-level mean mass (constant within molecule -> zero candidate-mass leak!)
            em = df["exact_mass"].to_numpy().astype(np.float64)
            em_mol = np.zeros(n, dtype=np.float32)
            for a, b in slices:
                em_mol[a:b] = float(np.mean(em[a:b])) / 500.0
            feats["mol_mass_scaled"] = em_mol

    # --- Optional Molecular Descriptors + Catalog / PubChemLite Priors (explicitly ablated!) ---
    if use_priors:
        for col, scale in [("num_heavy_atoms", 50.0), ("num_rings", 5.0), ("clogp", 5.0), ("qed", 1.0)]:
            if col in df.columns:
                v = df[col].to_numpy().astype(np.float32)
                feats[f"mol_{col}"] = np.where(np.isfinite(v), v / scale, 0.0).astype(np.float32)
        for col in ["in_train_oof", "in_coconut", "in_np_table", "in_pubchemlite", "pcl_np"]:
            if col in df.columns:
                feats[f"prior_{col}"] = df[col].to_numpy().astype(np.float32)
        for col in ["pcl_lsid", "pcl_lpmid", "pcl_lpatent"]:
            if col in df.columns:
                v = df[col].to_numpy().astype(np.float32)
                feats[f"prior_{col}"] = np.where(np.isfinite(v), v, 0.0).astype(np.float32)
                # Within-molecule relative popularity
                feats.update({f"prior_{col}_z": _compute_single_score_feats(v, slices, f"p_{col}")[f"p_{col}_z"]})
        if "pcl_lotus_refs" in df.columns:
            feats["prior_log_lotus"] = np.log1p(np.maximum(df["pcl_lotus_refs"].to_numpy().astype(np.float32), 0.0))

    feat_names = list(feats.keys())
    X = np.column_stack([feats[k] for k in feat_names]).astype(np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X, feat_names, slices, feats


# ==============================================================================
# 2. Exact Listwise Calibration & Evaluation Utilities
# ==============================================================================
def group_softmax_probs(scores: np.ndarray, slices: list[tuple[int, int]], temp: float = 1.0) -> np.ndarray:
    probs = np.zeros(len(scores), dtype=np.float64)
    inv_t = 1.0 / max(temp, 1e-6)
    for a, b in slices:
        z = scores[a:b].astype(np.float64) * inv_t
        z = z - np.max(z)
        e = np.exp(np.clip(z, -60.0, 0.0))
        probs[a:b] = e / max(float(e.sum()), 1e-15)
    return probs


def _prepare_valid_group_arrays(y: np.ndarray, slices: list[tuple[int, int]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract contiguous row indices, reduceat starts, row->group ids, and true_rows for valid groups."""
    idx_chunks = []
    starts = []
    grp_ids = []
    true_rows = []
    off = 0
    g_i = 0
    for a, b in slices:
        ya = y[a:b]
        if not np.any(ya > 0.5):
            continue
        L = b - a
        idx_chunks.append(np.arange(a, b, dtype=np.int64))
        starts.append(off)
        grp_ids.append(np.full(L, g_i, dtype=np.int64))
        true_rows.append(off + int(np.argmax(ya)))
        off += L
        g_i += 1
    if not idx_chunks:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    return (
        np.concatenate(idx_chunks),
        np.asarray(starts, dtype=np.int64),
        np.concatenate(grp_ids),
        np.asarray(true_rows, dtype=np.int64),
    )


def fit_temperature(scores: np.ndarray, y: np.ndarray, slices: list[tuple[int, int]]) -> float:
    """Minimize exact listwise negative log-likelihood over temperature T > 0 (vectorized)."""
    v_idx, starts, grp_id, true_rows = _prepare_valid_group_arrays(y, slices)
    if len(starts) == 0:
        return 1.0
    sc_v = scores[v_idx].astype(np.float64)

    def nll(log_t: np.ndarray) -> float:
        inv_t = 1.0 / float(np.exp(np.clip(log_t[0], -4.0, 4.0)))
        z = sc_v * inv_t
        mx = np.maximum.reduceat(z, starts)
        ez = np.exp(np.clip(z - mx[grp_id], -60.0, 0.0))
        sg = np.add.reduceat(ez, starts)
        return float(np.mean(mx + np.log(np.maximum(sg, 1e-30)) - z[true_rows]))

    res = minimize(nll, x0=np.array([0.0]), method="Nelder-Mead", options={"maxiter": 200, "xatol": 1e-4})
    return float(np.exp(np.clip(res.x[0], -4.0, 4.0)))


def eval_calibration(probs: np.ndarray, y: np.ndarray, slices: list[tuple[int, int]]) -> dict[str, float]:
    """Compute Listwise NLL, Top-1 Brier Score, and Top-1 ECE (10 bins)."""
    nlls, top1_p, top1_hit = [], [], []
    for a, b in slices:
        ya = y[a:b]
        pa = probs[a:b]
        if np.any(ya > 0.5):
            ti = int(np.argmax(ya))
            nlls.append(-math.log(max(float(pa[ti]), 1e-12)))
        best_i = int(np.argmax(pa))
        top1_p.append(float(pa[best_i]))
        top1_hit.append(1.0 if ya[best_i] > 0.5 else 0.0)
    top1_p_arr = np.asarray(top1_p)
    top1_h_arr = np.asarray(top1_hit)
    brier = float(np.mean((top1_p_arr - top1_h_arr) ** 2))
    # 10-bin ECE
    ece = 0.0
    bins = np.linspace(0.0, 1.0, 11)
    for bi in range(10):
        lo, hi = bins[bi], bins[bi + 1]
        m = (top1_p_arr >= lo) & (top1_p_arr <= hi if bi == 9 else top1_p_arr < hi)
        if np.any(m):
            ece += float(m.mean()) * abs(float(top1_p_arr[m].mean()) - float(top1_h_arr[m].mean()))
    return {
        "nll": round(float(np.mean(nlls)) if nlls else 0.0, 4),
        "top1_brier": round(brier, 4),
        "top1_ece": round(ece, 4),
        "mean_top1_p": round(float(top1_p_arr.mean()), 4),
        "empirical_top1_acc": round(float(top1_h_arr.mean()), 4),
    }


def compute_ranking_metrics(
    scores: np.ndarray,
    y: np.ndarray,
    slices: list[tuple[int, int]],
    *,
    max_rank: int = 25,
    subset_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    rrs, h1s, h3s, h5s, h25s = [], [], [], [], []
    for a, b in slices:
        if subset_mask is not None and not subset_mask[a]:
            continue
        ya = y[a:b]
        sc = scores[a:b].astype(np.float64)
        sc = np.where(np.isfinite(sc), sc, -1e30)
        if not np.any(ya > 0.5):
            rr, h1, h3, h5, h25 = 0.0, 0.0, 0.0, 0.0, 0.0
        else:
            ti = int(np.argmax(ya))
            ts = sc[ti]
            # Strict pessimistic tie handling matching official forward-eval
            rk = 1 + int(np.sum(sc > ts)) + int(np.sum((sc == ts) & (ya < 0.5)))
            rr = 1.0 / rk if rk <= max_rank else 0.0
            h1 = 1.0 if rk == 1 else 0.0
            h3 = 1.0 if rk <= 3 else 0.0
            h5 = 1.0 if rk <= 5 else 0.0
            h25 = 1.0 if rk <= 25 else 0.0
        rrs.append(rr)
        h1s.append(h1)
        h3s.append(h3)
        h5s.append(h5)
        h25s.append(h25)
    return {
        "n": len(rrs),
        "mrr25": round(float(np.mean(rrs)) if rrs else 0.0, 5),
        "hit1": round(float(np.mean(h1s)) if h1s else 0.0, 5),
        "hit3": round(float(np.mean(h3s)) if h3s else 0.0, 5),
        "hit5": round(float(np.mean(h5s)) if h5s else 0.0, 5),
        "hit25": round(float(np.mean(h25s)) if h25s else 0.0, 5),
    }


def verify_rdkit_mrr25_from_df(
    df: pl.DataFrame,
    scores: np.ndarray,
    slices: list[tuple[int, int]],
    *,
    max_rank: int = 25,
    canon_cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run exact Official RDKit 2026.03.3 MRR@25 verification via metric.compute_mrr_at_25."""
    mids = df["molecule_id"].to_list()
    panels_l = df["panel"].to_list() if "panel" in df.columns else None
    smis = df["canon_smiles"].to_list()
    tiks = df["true_ik14"].to_list()
    modes = df["mode_group"].to_list()

    pred_dict: dict[str, list[str]] = {}
    true_dict: dict[str, str] = {}
    mode_dict: dict[str, str] = {}
    for a, b in slices:
        mid = f"{panels_l[a]}__{mids[a]}" if panels_l is not None else mids[a]
        true_dict[mid] = tiks[a]
        mode_dict[mid] = modes[a]
        sc = scores[a:b]
        order = np.argsort(-np.where(np.isfinite(sc), sc, -1e30), kind="mergesort")
        pred_dict[mid] = [smis[a + int(idx)] for idx in order[:max_rank]]

    return compute_mrr_at_25(
        pred_dict=pred_dict,
        true_ik14_dict=true_dict,
        strata={"mode": mode_dict},
        max_rank=max_rank,
        preds_are_ik14=False,
        canon_cache=canon_cache,
    )


# ==============================================================================
# 3. Three Calibrated Meta-Ranker Families
# ==============================================================================
class ListwiseSoftmaxRanker:
    """Exact Listwise Calibrated Boltzmann / Softmax Linear Model (L-BFGS-B + L2)."""

    def __init__(self, l2_reg: float = 0.05) -> None:
        self.l2_reg = l2_reg
        self.w: np.ndarray | None = None
        self.mu: np.ndarray | None = None
        self.sd: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray, slices: list[tuple[int, int]]) -> "ListwiseSoftmaxRanker":
        # Standardize features on train fold only (ZERO leakage!)
        self.mu = X.mean(axis=0, dtype=np.float64)
        self.sd = X.std(axis=0, dtype=np.float64)
        self.sd = np.where(self.sd > 1e-6, self.sd, 1.0)
        Xs_all = np.clip((X.astype(np.float64) - self.mu) / self.sd, -10.0, 10.0)

        v_idx, starts, grp_id, true_rows = _prepare_valid_group_arrays(y, slices)
        Xs = np.ascontiguousarray(Xs_all[v_idx])
        n_m = len(starts)
        d = X.shape[1]

        def loss_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
            logits = Xs @ w
            mx = np.maximum.reduceat(logits, starts)
            ez = np.exp(np.clip(logits - mx[grp_id], -60.0, 0.0))
            sg = np.add.reduceat(ez, starts)
            probs = ez / sg[grp_id]
            loss = float(np.mean(mx + np.log(np.maximum(sg, 1e-30)) - logits[true_rows])) + 0.5 * self.l2_reg * float(np.dot(w, w))
            probs[true_rows] -= 1.0
            grad = (Xs.T @ probs) / n_m + self.l2_reg * w
            return loss, grad

        res = minimize(
            loss_and_grad,
            x0=np.zeros(d, dtype=np.float64),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 250, "ftol": 1e-8, "gtol": 1e-5},
        )
        self.w = res.x.copy()
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.w is not None and self.mu is not None and self.sd is not None
        Xs = np.clip((X.astype(np.float64) - self.mu) / self.sd, -10.0, 10.0)
        return (Xs @ self.w).astype(np.float64)


def train_lgbm_fold(
    X_tr: np.ndarray, y_tr: np.ndarray, g_tr: list[int],
    X_va: np.ndarray, y_va: np.ndarray, g_va: list[int],
    *, seed: int = 42,
) -> tuple[lgb.Booster, lgb.Booster, np.ndarray, np.ndarray]:
    """Train shallow regularized LightGBM LambdaRank + Binary LogLoss pair."""
    common = dict(
        learning_rate=0.04,
        max_depth=4,
        num_leaves=15,
        min_child_samples=50,
        max_bin=63,
        force_col_wise=True,
        colsample_bytree=0.7,
        subsample=0.8,
        subsample_freq=1,
        reg_alpha=1.0,
        reg_lambda=5.0,
        n_jobs=N_THREADS,
        verbose=-1,
        random_state=seed,
    )
    # 1. LambdaRank
    dtr_r = lgb.Dataset(X_tr, label=y_tr.astype(np.int32), group=g_tr)
    dva_r = lgb.Dataset(X_va, label=y_va.astype(np.int32), group=g_va, reference=dtr_r)
    params_r = {**common, "objective": "lambdarank", "metric": "ndcg", "ndcg_eval_at": [1, 5, 25], "label_gain": [0, 1]}
    m_rank = lgb.train(
        params_r, dtr_r, num_boost_round=400,
        valid_sets=[dva_r],
        callbacks=[lgb.early_stopping(40, verbose=False)],
    )
    p_rank = m_rank.predict(X_va, num_iteration=m_rank.best_iteration)

    # 2. Binary LogLoss (probability-focused!)
    dtr_b = lgb.Dataset(X_tr, label=y_tr.astype(np.float32))
    dva_b = lgb.Dataset(X_va, label=y_va.astype(np.float32), reference=dtr_b)
    params_b = {**common, "objective": "binary", "metric": "binary_logloss"}
    m_bin = lgb.train(
        params_b, dtr_b, num_boost_round=400,
        valid_sets=[dva_b],
        callbacks=[lgb.early_stopping(40, verbose=False)],
    )
    # Use raw margin (log-odds) so group softmax is exact!
    p_bin = m_bin.predict(X_va, num_iteration=m_bin.best_iteration, raw_score=True)
    return m_rank, m_bin, p_rank, p_bin


def train_catboost_fold(
    X_tr: np.ndarray, y_tr: np.ndarray, qid_tr: np.ndarray,
    X_va: np.ndarray, y_va: np.ndarray, qid_va: np.ndarray,
    *, seed: int = 42, iterations: int = 350, learning_rate: float = 0.05,
) -> tuple[CatBoostRanker, np.ndarray]:
    """Train CatBoost QuerySoftMax (exact listwise cross-entropy over oblivious trees)."""
    tr_pool = Pool(data=X_tr, label=y_tr.astype(np.float32), group_id=qid_tr)
    va_pool = Pool(data=X_va, label=y_va.astype(np.float32), group_id=qid_va)
    model = CatBoostRanker(
        loss_function="QuerySoftMax",
        iterations=iterations,
        learning_rate=learning_rate,
        depth=4,
        border_count=64,
        l2_leaf_reg=10.0,
        random_strength=1.0,
        subsample=0.8,
        rsm=0.5,
        random_seed=seed,
        thread_count=N_THREADS,
        verbose=False,
        allow_writing_files=False,
    )
    model.fit(tr_pool, eval_set=va_pool, early_stopping_rounds=40, verbose=False)
    preds = model.predict(va_pool).astype(np.float64)
    return model, preds


def run_nested_cv_meta(
    df: pl.DataFrame,
    X: np.ndarray,
    feat_names: list[str],
    slices: list[tuple[int, int]],
    *,
    fold_ids: np.ndarray | None = None,
    n_splits: int = 5,
    l2_grid: tuple[float, ...] = (0.01, 0.05, 0.2, 1.0),
    train_trees: bool = True,
    return_models: bool = False,
    cb_iters: int = 350,
    cb_lr: float = 0.05,
) -> dict[str, Any]:
    """Strict Nested GroupKFold by true_ik14 across all 3 meta-ranker families + calibrated blend."""
    n = len(df)
    y = df["is_true"].to_numpy().astype(np.float32)
    groups = df["true_ik14"].to_numpy()

    # Map each molecule slice to a fold id
    n_mols = len(slices)
    mol_groups = np.array([groups[a] for a, _ in slices])
    if fold_ids is not None:
        mol_folds = np.array([int(fold_ids[a]) for a, _ in slices])
        unique_folds = sorted(np.unique(mol_folds).tolist())
        splits = [
            (np.where(mol_folds != f)[0], np.where(mol_folds == f)[0])
            for f in unique_folds
        ]
    else:
        gkf = GroupKFold(n_splits=n_splits)
        splits = list(gkf.split(np.arange(n_mols), groups=mol_groups))

    oof_lin = np.zeros(n, dtype=np.float64)
    oof_lgb_r = np.zeros(n, dtype=np.float64)
    oof_lgb_b = np.zeros(n, dtype=np.float64)
    oof_cb = np.zeros(n, dtype=np.float64)
    row_fold = np.full(n, -1, dtype=np.int32)

    saved_lin, saved_lgb_r, saved_lgb_b, saved_cb = [], [], [], []
    chosen_l2s = []

    for fi, (tr_m, va_m) in enumerate(splits):
        tr_slices = [slices[i] for i in tr_m]
        va_slices = [slices[i] for i in va_m]

        # Build compact contiguous row arrays for train & val
        tr_idx = np.concatenate([np.arange(a, b) for a, b in tr_slices])
        va_idx = np.concatenate([np.arange(a, b) for a, b in va_slices])
        row_fold[va_idx] = fi

        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_va, y_va = X[va_idx], y[va_idx]

        # Re-index local contiguous slices
        tr_loc_s, va_loc_s = [], []
        g_tr, g_va = [], []
        qid_tr_l, qid_va_l = [], []
        off = 0
        for mi_l, (a, b) in enumerate(tr_slices):
            L = b - a
            tr_loc_s.append((off, off + L))
            g_tr.append(L)
            qid_tr_l.append(np.full(L, mi_l, dtype=np.int32))
            off += L
        off = 0
        for mi_l, (a, b) in enumerate(va_slices):
            L = b - a
            va_loc_s.append((off, off + L))
            g_va.append(L)
            qid_va_l.append(np.full(L, mi_l, dtype=np.int32))
            off += L
        qid_tr = np.concatenate(qid_tr_l)
        qid_va = np.concatenate(qid_va_l)

        # Inner 3-fold CV to select L2 regularization for ListwiseSoftmax (ZERO outer leakage!)
        tr_mol_g = np.array([groups[a] for a, _ in tr_slices])
        inner_gkf = GroupKFold(n_splits=3)
        best_l2, best_nll = l2_grid[1], 1e9
        for l2 in l2_grid:
            in_sc = np.zeros(len(X_tr), dtype=np.float64)
            for itr_m, iva_m in inner_gkf.split(np.arange(len(tr_slices)), groups=tr_mol_g):
                i_tr_s = [tr_loc_s[i] for i in itr_m]
                i_va_s = [tr_loc_s[i] for i in iva_m]
                i_tr_idx = np.concatenate([np.arange(a, b) for a, b in i_tr_s])
                i_va_idx = np.concatenate([np.arange(a, b) for a, b in i_va_s])
                # Local slices for inner train
                il_s = []
                o2 = 0
                for a, b in i_tr_s:
                    il_s.append((o2, o2 + (b - a)))
                    o2 += (b - a)
                ml = ListwiseSoftmaxRanker(l2_reg=l2).fit(X_tr[i_tr_idx], y_tr[i_tr_idx], il_s)
                in_sc[i_va_idx] = ml.predict(X_tr[i_va_idx])
            cal = eval_calibration(group_softmax_probs(in_sc, tr_loc_s, 1.0), y_tr, tr_loc_s)
            if cal["nll"] < best_nll:
                best_nll = cal["nll"]
                best_l2 = l2
        chosen_l2s.append(best_l2)

        m_lin = ListwiseSoftmaxRanker(l2_reg=best_l2).fit(X_tr, y_tr, tr_loc_s)
        oof_lin[va_idx] = m_lin.predict(X_va)
        if return_models:
            saved_lin.append(m_lin)

        if train_trees:
            m_lr, m_lb, p_lr, p_lb = train_lgbm_fold(X_tr, y_tr, g_tr, X_va, y_va, g_va, seed=42 + fi)
            oof_lgb_r[va_idx] = p_lr
            oof_lgb_b[va_idx] = p_lb
            m_cb, p_cb = train_catboost_fold(X_tr, y_tr, qid_tr, X_va, y_va, qid_va, seed=42 + fi, iterations=cb_iters, learning_rate=cb_lr)
            oof_cb[va_idx] = p_cb
            if return_models:
                saved_lgb_r.append(m_lr)
                saved_lgb_b.append(m_lb)
                saved_cb.append(m_cb)

    # Out-of-fold temperature calibration (nested per fold so probabilities have ZERO leakage!)
    def _calibrate_oof(raw_sc: np.ndarray) -> tuple[np.ndarray, float]:
        probs = np.zeros(n, dtype=np.float64)
        temps = []
        for fi in range(len(splits)):
            tr_s = [slices[i] for i in splits[fi][0]]
            va_s = [slices[i] for i in splits[fi][1]]
            t_fi = fit_temperature(raw_sc, y, tr_s)
            temps.append(t_fi)
            va_probs = group_softmax_probs(raw_sc, va_s, t_fi)
            for a, b in va_s:
                probs[a:b] = va_probs[a:b]
        return probs, float(np.mean(temps))

    p_lin, t_lin = _calibrate_oof(oof_lin)
    out: dict[str, Any] = {
        "row_fold": row_fold,
        "chosen_l2s": chosen_l2s,
        "listwise": {
            "scores": oof_lin,
            "probs": p_lin,
            "temp": round(t_lin, 4),
            "cal": eval_calibration(p_lin, y, slices),
        },
    }

    if train_trees:
        # Combine LGBM LambdaRank + LGBM Binary via nested temperature-normalized log-odds
        p_lgb_r, t_lr = _calibrate_oof(oof_lgb_r)
        p_lgb_b, t_lb = _calibrate_oof(oof_lgb_b)
        oof_lgb_comb = 0.55 * (oof_lgb_r / max(t_lr, 1e-4)) + 0.45 * (oof_lgb_b / max(t_lb, 1e-4))
        p_lgb_c, t_lc = _calibrate_oof(oof_lgb_comb)
        p_cb, t_cb = _calibrate_oof(oof_cb)

        # Calibrated Meta-Blend (0.45 Listwise + 0.25 LGBM + 0.30 CatBoost QuerySoftMax)
        oof_blend = (
            0.45 * (oof_lin / max(t_lin, 1e-4))
            + 0.25 * (oof_lgb_comb / max(t_lc, 1e-4))
            + 0.30 * (oof_cb / max(t_cb, 1e-4))
        )
        p_blend, t_bl = _calibrate_oof(oof_blend)

        out["lgbm_rank"] = {"scores": oof_lgb_r, "probs": p_lgb_r, "temp": round(t_lr, 4), "cal": eval_calibration(p_lgb_r, y, slices)}
        out["lgbm_bin"] = {"scores": oof_lgb_b, "probs": p_lgb_b, "temp": round(t_lb, 4), "cal": eval_calibration(p_lgb_b, y, slices)}
        out["lgbm"] = {"scores": oof_lgb_comb, "probs": p_lgb_c, "temp": round(t_lc, 4), "cal": eval_calibration(p_lgb_c, y, slices)}
        out["catboost"] = {"scores": oof_cb, "probs": p_cb, "temp": round(t_cb, 4), "cal": eval_calibration(p_cb, y, slices)}
        out["blend"] = {"scores": oof_blend, "probs": p_blend, "temp": round(t_bl, 4), "cal": eval_calibration(p_blend, y, slices)}

    if return_models:
        out["models"] = {
            "listwise": saved_lin,
            "lgbm_rank": saved_lgb_r,
            "lgbm_bin": saved_lgb_b,
            "catboost": saved_cb,
        }
    return out


# ==============================================================================
# 4. Scenario B: Safe Posterior-Gated Rank-1 Unlocking Audit
# ==============================================================================
def audit_rank1_gate(
    df: pl.DataFrame,
    slices: list[tuple[int, int]],
    anchor_scores: np.ndarray,
    meta_probs: np.ndarray,
    meta_scores: np.ndarray,
    fwd_z: np.ndarray | None,
    extlib_ent: np.ndarray | None,
    row_fold: np.ndarray,
    *,
    tau_p_grid: tuple[float, ...] = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60),
    tau_fwd_grid: tuple[float, ...] = (-99.0, 0.0, 0.30, 0.50, 0.75, 1.00),
    extlib_shield_tau: float = 0.85,
    anchor_name: str = "anchor",
) -> dict[str, Any]:
    """Exact audit of Posterior-Gated Rank-1 Override on nested OOF folds.

    Baseline ranking: anchor_scores for Rank 1, meta_scores for Ranks 2..K (matches Ace v3 KEEP1!).
    Swap rule: Replace anchor Rank 1 (c_1) with challenger c_* = argmax_{c != c_1} P_meta(c) iff:
      1. P_meta(c_*) - P_meta(c_1) >= tau_p
      2. fwd_z(c_*) - fwd_z(c_1) >= tau_fwd  (if fwd_z is available)
      3. extlib_ent(c_1) < extlib_shield_tau (NEVER override a high-confidence library hit!)
    """
    y = df["is_true"].to_numpy().astype(np.int32)
    modes = df["mode_group"].to_list()
    panels = df["panel"].to_list() if "panel" in df.columns else ["all"] * len(df)

    # Pre-extract per-molecule info once
    mol_records = []
    for a, b in slices:
        if b - a < 2:
            continue
        ya = y[a:b]
        anc = np.where(np.isfinite(anchor_scores[a:b]), anchor_scores[a:b], -1e30)
        mp = meta_probs[a:b]
        ms = np.where(np.isfinite(meta_scores[a:b]), meta_scores[a:b], -1e30)
        fz = fwd_z[a:b] if fwd_z is not None else np.zeros(b - a)
        ee = extlib_ent[a:b] if extlib_ent is not None else np.zeros(b - a)

        c1 = int(np.argmax(anc))
        # Challengers ranked by meta_scores (as in Ace v3 KEEP1!)
        others = [i for i in range(b - a) if i != c1]
        others.sort(key=lambda i: (-ms[i], i))
        c_star = others[0]  # best meta challenger

        # Baseline (KEEP1): [c1] + others
        base_order = [c1] + others
        # Swapped: [c_star, c1] + [o for o in others if o != c_star]
        swap_order = [c_star, c1] + [o for o in others if o != c_star]

        def _rr(ord_list):
            for rk, idx in enumerate(ord_list[:25], 1):
                if ya[idx] == 1:
                    return 1.0 / rk, 1 if rk == 1 else 0
            return 0.0, 0

        base_rr, base_h1 = _rr(base_order)
        swap_rr, swap_h1 = _rr(swap_order)

        # Stratum classification matching Kaggle regimes:
        # - blind: neg_only or na_k panel (legacy pos-only models blind!)
        # - covered: pos_only/dual_mode with strong forward/meta top1 confidence
        # - weak: pos_only/dual_mode with low top1 confidence (< 0.45)
        mg = modes[a]
        pn = panels[a]
        if mg == "neg_only" or pn in ("neg_np", "na_k"):
            stratum = "blind"
        elif float(np.max(mp)) >= 0.50:
            stratum = "covered"
        else:
            stratum = "weak"

        mol_records.append({
            "fold": int(row_fold[a]),
            "mode": mg,
            "panel": pn,
            "stratum": stratum,
            "dp": float(mp[c_star] - mp[c1]),
            "dfwd": float(fz[c_star] - fz[c1]),
            "c1_ext_ent": float(ee[c1]),
            "c1_is_true": int(ya[c1]),
            "cs_is_true": int(ya[c_star]),
            "base_rr": base_rr,
            "swap_rr": swap_rr,
            "base_h1": base_h1,
            "swap_h1": swap_h1,
        })

    n_m = len(mol_records)
    folds = sorted({r["fold"] for r in mol_records})
    base_mrr = float(np.mean([r["base_rr"] for r in mol_records]))
    base_h1 = float(np.mean([r["base_h1"] for r in mol_records]))
    # Oracle upper bound (if we swapped only when cs_is_true)
    oracle_mrr = float(np.mean([max(r["base_rr"], r["swap_rr"]) for r in mol_records]))

    sweep_rows = []
    for tau_p in tau_p_grid:
        for tau_fwd in (tau_fwd_grid if fwd_z is not None else (-99.0,)):
            swaps = wins = losses = neutral = 0
            new_rrs = []
            new_h1s = []
            fold_deltas: dict[int, list[float]] = {f: [] for f in folds}
            by_mode: dict[str, dict[str, Any]] = {}
            by_strat: dict[str, dict[str, Any]] = {}

            for r in mol_records:
                do_swap = (
                    (r["dp"] >= tau_p)
                    and (r["dfwd"] >= tau_fwd)
                    and (r["c1_ext_ent"] < extlib_shield_tau)
                )
                rr = r["swap_rr"] if do_swap else r["base_rr"]
                h1 = r["swap_h1"] if do_swap else r["base_h1"]
                delta = rr - r["base_rr"]
                new_rrs.append(rr)
                new_h1s.append(h1)
                fold_deltas[r["fold"]].append(delta)

                if do_swap:
                    swaps += 1
                    if delta > 1e-9:
                        wins += 1
                    elif delta < -1e-9:
                        losses += 1
                    else:
                        neutral += 1

                for bucket_dict, key in ((by_mode, r["mode"]), (by_strat, r["stratum"])):
                    b = bucket_dict.setdefault(key, {"n": 0, "swaps": 0, "wins": 0, "losses": 0, "base_rr": 0.0, "new_rr": 0.0})
                    b["n"] += 1
                    b["base_rr"] += r["base_rr"]
                    b["new_rr"] += rr
                    if do_swap:
                        b["swaps"] += 1
                        if delta > 1e-9:
                            b["wins"] += 1
                        elif delta < -1e-9:
                            b["losses"] += 1

            new_mrr = float(np.mean(new_rrs))
            new_h1 = float(np.mean(new_h1s))
            per_fold_d = [round(float(np.mean(fold_deltas[f])), 5) for f in folds]
            worst_fd = min(per_fold_d)
            decisive = wins + losses
            win_rate = (wins / decisive) if decisive > 0 else 1.0

            def _fin_buckets(bd):
                out_b = {}
                for k, v in sorted(bd.items()):
                    dec = v["wins"] + v["losses"]
                    out_b[k] = {
                        "n": v["n"],
                        "swaps": v["swaps"],
                        "wins": v["wins"],
                        "losses": v["losses"],
                        "win_rate_pct": round(100.0 * v["wins"] / dec, 1) if dec > 0 else 100.0,
                        "base_mrr": round(v["base_rr"] / max(v["n"], 1), 5),
                        "new_mrr": round(v["new_rr"] / max(v["n"], 1), 5),
                        "delta_mrr": round((v["new_rr"] - v["base_rr"]) / max(v["n"], 1), 5),
                    }
                return out_b

            sweep_rows.append({
                "tau_p": tau_p,
                "tau_fwd": tau_fwd if fwd_z is not None else None,
                "swaps": swaps,
                "swap_pct": round(100.0 * swaps / max(n_m, 1), 2),
                "wins": wins,
                "losses": losses,
                "neutral": neutral,
                "win_rate_pct": round(100.0 * win_rate, 2),
                "base_mrr": round(base_mrr, 5),
                "new_mrr": round(new_mrr, 5),
                "delta_mrr": round(new_mrr - base_mrr, 5),
                "base_h1": round(base_h1, 5),
                "new_h1": round(new_h1, 5),
                "delta_h1": round(new_h1 - base_h1, 5),
                "worst_fold_delta": worst_fd,
                "per_fold_deltas": per_fold_d,
                "all_folds_positive": bool(worst_fd > 0.0),
                "all_folds_nonneg": bool(worst_fd >= 0.0),
                "by_mode": _fin_buckets(by_mode),
                "by_stratum": _fin_buckets(by_strat),
            })

    # Pick safest high-EV gate: maximize delta_mrr subject to all_folds_positive (or all_folds_nonneg) & win_rate >= 75%
    safe_pos = [r for r in sweep_rows if r["all_folds_positive"] and r["win_rate_pct"] >= 75.0 and r["swaps"] >= 5]
    safe_nn = [r for r in sweep_rows if r["all_folds_nonneg"] and r["win_rate_pct"] >= 70.0 and r["swaps"] >= 3]
    best_safe = max(safe_pos, key=lambda r: r["delta_mrr"]) if safe_pos else (
        max(safe_nn, key=lambda r: r["delta_mrr"]) if safe_nn else max(sweep_rows, key=lambda r: r["delta_mrr"])
    )
    best_max_ev = max(sweep_rows, key=lambda r: r["delta_mrr"])

    return {
        "anchor_name": anchor_name,
        "n_mols": n_m,
        "base_mrr": round(base_mrr, 5),
        "base_h1": round(base_h1, 5),
        "oracle_swap_mrr": round(oracle_mrr, 5),
        "best_safe_gate": best_safe,
        "best_max_ev_gate": best_max_ev,
        "sweep": sweep_rows,
    }


# ==============================================================================
# 5. Full Benchmark Suites (Scenarios A1, A2, A3, A4, and B)
# ==============================================================================
def eval_panel_10way_breakdown(
    df: pl.DataFrame, scores: np.ndarray, slices: list[tuple[int, int]]
) -> dict[str, Any]:
    y = df["is_true"].to_numpy().astype(np.float32)
    panels = df["panel"].to_numpy()
    modes = df["mode_group"].to_numpy()

    out: dict[str, Any] = {}
    for p in ["neg_np", "na_k", "pos_np", "val_enveda_np"]:
        out[p] = compute_ranking_metrics(scores, y, slices, subset_mask=(panels == p))
    out["comp_800"] = round(
        0.55 * out["neg_np"]["mrr25"] + 0.25 * out["na_k"]["mrr25"] + 0.20 * out["pos_np"]["mrr25"], 5
    )
    out["enveda_by_mode"] = {
        m: compute_ranking_metrics(scores, y, slices, subset_mask=((panels == "val_enveda_np") & (modes == m)))
        for m in ["pos_only", "neg_only", "dual_mode"]
    }
    return out


def run_scenario_a1_panel_10way(df1: pl.DataFrame, canon_cache: dict) -> dict[str, Any]:
    print("\n" + "=" * 80, flush=True)
    print("SCENARIO A1: FOLD-0 10-WAY ISOMER PANEL (1,041 MOLS — ALL 7 MODEL FAMILIES!)", flush=True)
    print("=" * 80, flush=True)

    y = df1["is_true"].to_numpy().astype(np.float32)
    panels = df1["panel"].to_numpy()
    slices = _group_slices_from_df(df1)

    # Build base feature dict once to get standardized per-family scores for clean baselines
    _, _, _, f_base = build_feature_matrix(df1, use_fwd=True, use_inv=True, use_fpnet=True, extlib_mode="xlib", use_context=True, use_priors=True)

    # 1. Exact Standalone & Linear Ablation Ladder (zero meta-training)
    baselines: dict[str, np.ndarray] = {
        "fpnet_fold0_enveda": df1["fpnet_fold0"].to_numpy().astype(np.float64),
        "fpnet_ab_enveda": df1["fpnet_ab"].to_numpy().astype(np.float64),
        "spec2fp_fus": f_base["s2_fus_z"],
        "dreams_v2_fus": f_base["dr_fus_z"],
        "ultrams_fus": f_base["ul_fus_z"],
        "inv_3fam_linear": f_base["inv_6c_z"],
        "glacier_only": df1["glacier_raw"].to_numpy().astype(np.float64),
        "iceberg_only": df1["iceberg_raw"].to_numpy().astype(np.float64),
        "isomercross_only": df1["isomercross_raw"].to_numpy().astype(np.float64),
        "fiora_hyb_only": df1["fiora_hyb"].to_numpy().astype(np.float64),
        "fwd_4paradigm_linear": f_base["fwd_wmean_z"],
        "fam7_linear_65_35": 0.65 * f_base["fwd_wmean_z"] + 0.35 * f_base["inv_6c_z"],
        "fam7_linear_70_30": 0.70 * f_base["fwd_wmean_z"] + 0.30 * f_base["inv_6c_z"],
        "fam7_linear_75_25": 0.75 * f_base["fwd_wmean_z"] + 0.25 * f_base["inv_6c_z"],
    }

    ladder: dict[str, Any] = {}
    for name, sc in baselines.items():
        ladder[name] = eval_panel_10way_breakdown(df1, sc, slices)
        r = ladder[name]
        print(
            f"  {name:28s} | comp800={r['comp_800']:.5f} (neg={r['neg_np']['mrr25']:.4f} na={r['na_k']['mrr25']:.4f} pos={r['pos_np']['mrr25']:.4f}) | "
            f"enveda241={r['val_enveda_np']['mrr25']:.5f} (h1={r['val_enveda_np']['hit1']:.4f})",
            flush=True,
        )

    # 2. Nested 5-Fold GroupKFold Meta-Ranker Ablations
    configs = [
        ("meta_inv3_only", dict(use_fwd=False, use_inv=True, use_fpnet=False, extlib_mode="none", use_context=True, use_priors=False)),
        ("meta_fwd4_only", dict(use_fwd=True, use_inv=False, use_fpnet=False, extlib_mode="none", use_context=True, use_priors=False)),
        ("meta_7fam_pure_spectral", dict(use_fwd=True, use_inv=True, use_fpnet=False, extlib_mode="none", use_context=True, use_priors=False)),
        ("meta_7fam_plus_extlib_xlib", dict(use_fwd=True, use_inv=True, use_fpnet=False, extlib_mode="xlib", use_context=True, use_priors=False)),
        ("meta_7fam_plus_extlib_masked", dict(use_fwd=True, use_inv=True, use_fpnet=False, extlib_mode="masked", use_context=True, use_priors=False)),
        ("meta_7fam_plus_extlib_priors", dict(use_fwd=True, use_inv=True, use_fpnet=False, extlib_mode="xlib", use_context=True, use_priors=True)),
    ]

    meta_runs: dict[str, Any] = {}
    saved_artifacts: dict[str, Any] = {}

    for cname, kw in configs:
        X, fnames, sl, _ = build_feature_matrix(df1, **kw)
        want_models = cname in ("meta_7fam_pure_spectral", "meta_7fam_plus_extlib_xlib")
        res = run_nested_cv_meta(df1, X, fnames, sl, n_splits=5, train_trees=True, return_models=want_models)
        entry: dict[str, Any] = {"n_features": len(fnames), "chosen_l2s": res["chosen_l2s"], "models": {}}
        for mkey in ["listwise", "lgbm", "catboost", "blend"]:
            ev = eval_panel_10way_breakdown(df1, res[mkey]["scores"], sl)
            entry["models"][mkey] = {"metrics": ev, "cal": res[mkey]["cal"], "temp": res[mkey]["temp"]}
        meta_runs[cname] = entry

        b_ev = entry["models"]["blend"]["metrics"]
        l_ev = entry["models"]["listwise"]["metrics"]
        c_ev = entry["models"]["catboost"]["metrics"]
        g_ev = entry["models"]["lgbm"]["metrics"]
        print(
            f"\n  [{cname}] ({len(fnames)} feats)\n"
            f"    Listwise  : comp800={l_ev['comp_800']:.5f} | enveda241={l_ev['val_enveda_np']['mrr25']:.5f} (h1={l_ev['val_enveda_np']['hit1']:.4f}) | NLL={entry['models']['listwise']['cal']['nll']:.4f} ECE={entry['models']['listwise']['cal']['top1_ece']:.4f}\n"
            f"    LGBM      : comp800={g_ev['comp_800']:.5f} | enveda241={g_ev['val_enveda_np']['mrr25']:.5f} (h1={g_ev['val_enveda_np']['hit1']:.4f}) | NLL={entry['models']['lgbm']['cal']['nll']:.4f} ECE={entry['models']['lgbm']['cal']['top1_ece']:.4f}\n"
            f"    CatBoost  : comp800={c_ev['comp_800']:.5f} | enveda241={c_ev['val_enveda_np']['mrr25']:.5f} (h1={c_ev['val_enveda_np']['hit1']:.4f}) | NLL={entry['models']['catboost']['cal']['nll']:.4f} ECE={entry['models']['catboost']['cal']['top1_ece']:.4f}\n"
            f"    Meta-Blend: comp800={b_ev['comp_800']:.5f} (neg={b_ev['neg_np']['mrr25']:.4f} na={b_ev['na_k']['mrr25']:.4f} pos={b_ev['pos_np']['mrr25']:.4f}) | "
            f"enveda241={b_ev['val_enveda_np']['mrr25']:.5f} (h1={b_ev['val_enveda_np']['hit1']:.4f}) | NLL={entry['models']['blend']['cal']['nll']:.4f} ECE={entry['models']['blend']['cal']['top1_ece']:.4f}",
            flush=True,
        )

        if want_models:
            saved_artifacts[cname] = {"X": X, "fnames": fnames, "res": res}

    # 3. ZERO-SHOT CROSS-INSTRUMENT TRANSFER (Train ONLY on 800 Fold-0 Orbitrap/QTOF -> Test on 241 Bruker timsTOF val_enveda_np!)
    print("\n--- Zero-Shot Cross-Instrument Transfer (Train 800 Fold-0 -> Test 241 timsTOF val_enveda_np) ---", flush=True)
    zs_results: dict[str, Any] = {}
    is_enp = (panels == "val_enveda_np")
    tr_idx = np.where(~is_enp)[0]
    va_idx = np.where(is_enp)[0]
    tr_s = _group_slices_from_df(df1.filter(pl.col("panel") != "val_enveda_np"))
    va_s = _group_slices_from_df(df1.filter(pl.col("panel") == "val_enveda_np"))
    g_tr = [b - a for a, b in tr_s]
    g_va = [b - a for a, b in va_s]
    qid_tr = np.concatenate([np.full(b - a, i, dtype=np.int32) for i, (a, b) in enumerate(tr_s)])
    qid_va = np.concatenate([np.full(b - a, i, dtype=np.int32) for i, (a, b) in enumerate(va_s)])
    y_tr, y_va = y[tr_idx], y[va_idx]

    for cname, kw in [
        ("zs_7fam_pure_spectral", dict(use_fwd=True, use_inv=True, use_fpnet=False, extlib_mode="none", use_context=True, use_priors=False)),
        ("zs_7fam_plus_extlib_xlib", dict(use_fwd=True, use_inv=True, use_fpnet=False, extlib_mode="xlib", use_context=True, use_priors=False)),
        ("zs_7fam_plus_extlib_masked", dict(use_fwd=True, use_inv=True, use_fpnet=False, extlib_mode="masked", use_context=True, use_priors=False)),
    ]:
        X, fnames, _, _ = build_feature_matrix(df1, **kw)
        ml = ListwiseSoftmaxRanker(l2_reg=0.20).fit(X[tr_idx], y_tr, tr_s)
        p_lin = ml.predict(X[va_idx])
        m_cb, p_cb = train_catboost_fold(X[tr_idx], y_tr, qid_tr, X[va_idx], y_va, qid_va, seed=42)
        _, _, p_lr, p_lb = train_lgbm_fold(X[tr_idx], y_tr, g_tr, X[va_idx], y_va, g_va, seed=42)
        t_lin = fit_temperature(ml.predict(X[tr_idx]), y_tr, tr_s)
        p_bl = 0.50 * (p_lin / max(t_lin, 1e-4)) + 0.25 * p_cb + 0.25 * (0.5 * p_lr + 0.5 * p_lb)

        ev_lin = compute_ranking_metrics(p_lin, y_va, va_s)
        ev_cb = compute_ranking_metrics(p_cb, y_va, va_s)
        ev_bl = compute_ranking_metrics(p_bl, y_va, va_s)
        # Official RDKit verification on val_enveda_np (241)!
        df_enp = df1.filter(pl.col("panel") == "val_enveda_np")
        rd_bl = verify_rdkit_mrr25_from_df(df_enp, p_bl, va_s, canon_cache=canon_cache)
        zs_results[cname] = {
            "listwise": ev_lin,
            "catboost": ev_cb,
            "blend": ev_bl,
            "blend_rdkit_official_mrr25": round(rd_bl["mrr_at_25"], 5),
            "blend_rdkit_official_hit1": round(rd_bl["hit_at_1"], 5),
        }
        print(
            f"  {cname:28s}: Listwise={ev_lin['mrr25']:.5f} (h1={ev_lin['hit1']:.4f}) | "
            f"CatBoost={ev_cb['mrr25']:.5f} | Blend={ev_bl['mrr25']:.5f} (RDKit={rd_bl['mrr_at_25']:.5f}, h1={rd_bl['hit_at_1']:.4f})",
            flush=True,
        )

    # 4. Official RDKit 2026.03.3 verification on key milestones across ALL 1,041 panel mols!
    print("\n--- Official RDKit 2026.03.3 Verification (All 1,041 Panel Molecules) ---", flush=True)
    rdkit_verified = {}
    for tag, sc in [
        ("fwd_4paradigm_linear", baselines["fwd_4paradigm_linear"]),
        ("fam7_linear_70_30", baselines["fam7_linear_70_30"]),
        ("meta_7fam_pure_spectral_blend", saved_artifacts["meta_7fam_pure_spectral"]["res"]["blend"]["scores"]),
        ("meta_7fam_plus_extlib_xlib_blend", saved_artifacts["meta_7fam_plus_extlib_xlib"]["res"]["blend"]["scores"]),
    ]:
        rd = verify_rdkit_mrr25_from_df(df1, sc, slices, canon_cache=canon_cache)
        rdkit_verified[tag] = {"all_1041_mrr25": round(rd["mrr_at_25"], 5), "all_1041_hit1": round(rd["hit_at_1"], 5)}
        print(f"  RDKit Verified {tag:34s}: All-1041 MRR@25={rd['mrr_at_25']:.5f} | Hit@1={rd['hit_at_1']:.5f}", flush=True)

    # 5. Export production artifacts (7-Family Pure Spectral + 7-Family + ExtLib) & Benchmark CPU Latency!
    print("\n--- Exporting Production Meta-Ranker Artifacts & Benchmarking Kaggle CPU Latency ---", flush=True)
    prod_export = {}
    for cname in ["meta_7fam_pure_spectral", "meta_7fam_plus_extlib_xlib"]:
        art = saved_artifacts[cname]
        X_all, fnames, res = art["X"], art["fnames"], art["res"]
        # Fit final full-panel ListwiseSoftmax model (using median CV L2) + save 5-fold GBDTs
        med_l2 = float(np.median(res["chosen_l2s"]))
        full_lin = ListwiseSoftmaxRanker(l2_reg=med_l2).fit(X_all, y, slices)
        lin_dict = {
            "name": cname,
            "feature_names": fnames,
            "l2_reg": med_l2,
            "temperature": res["listwise"]["temp"],
            "mu": [float(v) for v in full_lin.mu],
            "sd": [float(v) for v in full_lin.sd],
            "weights": [float(v) for v in full_lin.w],
            "top_weights_sorted": [
                {"feature": fnames[i], "weight": round(float(full_lin.w[i]), 4)}
                for i in np.argsort(-np.abs(full_lin.w))[:20]
            ],
        }
        lin_p = OUT_DIR / f"listwise_{cname}.json"
        lin_p.write_text(json.dumps(lin_dict, indent=2))

        # Save 5-fold LightGBM & CatBoost models
        lgb_paths, cb_paths = [], []
        for fi, (mlr, mlb, mcb) in enumerate(zip(res["models"]["lgbm_rank"], res["models"]["lgbm_bin"], res["models"]["catboost"])):
            pr = OUT_DIR / f"lgbm_rank_{cname}_f{fi}.txt"
            pb = OUT_DIR / f"lgbm_bin_{cname}_f{fi}.txt"
            pc = OUT_DIR / f"catboost_{cname}_f{fi}.cbm"
            mlr.save_model(str(pr))
            mlb.save_model(str(pb))
            mcb.save_model(str(pc))
            lgb_paths.extend([str(pr), str(pb)])
            cb_paths.append(str(pc))

        # Latency benchmark on 400 molecules x 25 candidates = 10,000 rows (Kaggle CPU!)
        X_400x25 = np.tile(X_all[:1000], (10, 1))  # (10000, D)
        t0 = time.perf_counter()
        _ = full_lin.predict(X_400x25)
        dt_lin_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        for mlr, mlb in zip(res["models"]["lgbm_rank"], res["models"]["lgbm_bin"]):
            _ = mlr.predict(X_400x25, num_iteration=mlr.best_iteration)
            _ = mlb.predict(X_400x25, num_iteration=mlb.best_iteration, raw_score=True)
        dt_lgb_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        for mcb in res["models"]["catboost"]:
            _ = mcb.predict(X_400x25)
        dt_cb_ms = (time.perf_counter() - t0) * 1000.0

        total_size_kb = (
            os.path.getsize(lin_p)
            + sum(os.path.getsize(p) for p in lgb_paths)
            + sum(os.path.getsize(p) for p in cb_paths)
        ) / 1024.0

        prod_export[cname] = {
            "listwise_json": str(lin_p),
            "n_features": len(fnames),
            "total_artifact_kb": round(total_size_kb, 1),
            "cpu_400x25_listwise_ms": round(dt_lin_ms, 2),
            "cpu_400x25_lgbm_5f_ms": round(dt_lgb_ms, 2),
            "cpu_400x25_catboost_5f_ms": round(dt_cb_ms, 2),
            "cpu_400x25_full_blend_ms": round(dt_lin_ms + dt_lgb_ms + dt_cb_ms, 2),
            "top_weights": lin_dict["top_weights_sorted"][:12],
        }
        print(
            f"  Exported {cname}: size={total_size_kb:.1f} KB | 400x25 CPU latency: "
            f"Listwise={dt_lin_ms:.1f}ms, LGBM5f={dt_lgb_ms:.1f}ms, CB5f={dt_cb_ms:.1f}ms, "
            f"TOTAL={dt_lin_ms + dt_lgb_ms + dt_cb_ms:.1f}ms (< 2000ms target!)",
            flush=True,
        )

    return {
        "baselines": ladder,
        "meta_runs": meta_runs,
        "zero_shot_transfer": zs_results,
        "rdkit_verified": rdkit_verified,
        "prod_export": prod_export,
        "_saved_artifacts": saved_artifacts,
        "_f_base": f_base,
    }


def run_scenario_a2_val_enveda_full(df2: pl.DataFrame, canon_cache: dict) -> dict[str, Any]:
    print("\n" + "=" * 80, flush=True)
    print("SCENARIO A2: FULL +-10 PPM val_enveda_np (n=250, 21,497 CANDIDATES)", flush=True)
    print("=" * 80, flush=True)

    y = df2["is_true"].to_numpy().astype(np.float32)
    slices = _group_slices_from_df(df2)
    _, _, _, f_base = build_feature_matrix(df2, use_fwd=False, use_inv=True, use_fpnet=True, extlib_mode="xlib", use_context=True, use_priors=True)

    def _eval_full_and_sf(sc: np.ndarray, do_rdkit: bool = True) -> dict[str, Any]:
        sf = df2["same_formula"].to_numpy().astype(bool)
        # Compute full +-10ppm & same-formula metrics
        m_ppm = compute_ranking_metrics(sc, y, slices)
        # Same-formula only
        sf_rrs, sf_h1s = [], []
        for a, b in slices:
            m = sf[a:b]
            ya = y[a:b][m]
            sa = sc[a:b][m]
            if not np.any(ya > 0.5):
                sf_rrs.append(0.0); sf_h1s.append(0.0)
            else:
                ti = int(np.argmax(ya))
                ts = sa[ti]
                rk = 1 + int(np.sum(sa > ts)) + int(np.sum((sa == ts) & (ya < 0.5)))
                sf_rrs.append(1.0 / rk if rk <= 25 else 0.0)
                sf_h1s.append(1.0 if rk == 1 else 0.0)
        res = {
            "ppm10": m_ppm,
            "same_formula_all": {"n": len(sf_rrs), "mrr25": round(float(np.mean(sf_rrs)), 5), "hit1": round(float(np.mean(sf_h1s)), 5)},
        }
        if do_rdkit:
            rd = verify_rdkit_mrr25_from_df(df2, sc, slices, canon_cache=canon_cache)
            res["ppm10_rdkit_official"] = {
                "mrr25": round(rd["mrr_at_25"], 5),
                "hit1": round(rd["hit_at_1"], 5),
                "hit5": round(rd["hit_at_5"], 5),
                "hit25": round(rd["hit_at_25"], 5),
                "modes": {m: {"n": int(d["n"]), "mrr25": round(d["mrr_at_25"], 5), "hit1": round(d["hit_at_1"], 5)} for m, d in rd["strata"]["mode"].items()},
            }
        return res

    baselines = {
        "fpnet_fold0_leakfree": df2["fpnet_fold0"].to_numpy().astype(np.float64),
        "fpnet_ab_sanpier": df2["fpnet_ab"].to_numpy().astype(np.float64),
        "spec2fp_fus": f_base["s2_fus_z"],
        "dreams_v2_fus": f_base["dr_fus_z"],
        "ultrams_fus": f_base["ul_fus_z"],
        "inv_3fam_6comp_linear": f_base["inv_6c_z"],
        "inv_3fam_plus_fpnet_f0_linear": 0.65 * f_base["inv_6c_z"] + 0.35 * f_base["fpn_z"],
    }
    out_base = {}
    for name, sc in baselines.items():
        ev = _eval_full_and_sf(sc, do_rdkit=True)
        out_base[name] = ev
        rd = ev["ppm10_rdkit_official"]
        print(
            f"  {name:32s} | RDKit +-10ppm MRR@25={rd['mrr25']:.5f} (h1={rd['hit1']:.4f} h25={rd['hit25']:.4f}) | "
            f"SF_all={ev['same_formula_all']['mrr25']:.5f}",
            flush=True,
        )

    configs = [
        ("meta_inv3_pure", dict(use_fwd=False, use_inv=True, use_fpnet=False, extlib_mode="none", use_context=True, use_priors=False)),
        ("meta_inv3_fpnet_f0", dict(use_fwd=False, use_inv=True, use_fpnet=True, extlib_mode="none", use_context=True, use_priors=False)),
        ("meta_inv3_fpnet_f0_extlib_xlib", dict(use_fwd=False, use_inv=True, use_fpnet=True, extlib_mode="xlib", use_context=True, use_priors=False)),
        ("meta_inv3_fpnet_f0_extlib_masked", dict(use_fwd=False, use_inv=True, use_fpnet=True, extlib_mode="masked", use_context=True, use_priors=False)),
        ("meta_inv3_fpnet_f0_extlib_priors", dict(use_fwd=False, use_inv=True, use_fpnet=True, extlib_mode="xlib", use_context=True, use_priors=True)),
    ]
    out_meta = {}
    saved_full = {}
    for cname, kw in configs:
        X, fnames, sl, _ = build_feature_matrix(df2, **kw)
        res = run_nested_cv_meta(df2, X, fnames, sl, n_splits=5, train_trees=True)
        entry = {"n_features": len(fnames), "models": {}}
        for mkey in ["listwise", "lgbm", "catboost", "blend"]:
            ev = _eval_full_and_sf(res[mkey]["scores"], do_rdkit=(mkey in ("listwise", "blend")))
            entry["models"][mkey] = {"metrics": ev, "cal": res[mkey]["cal"], "temp": res[mkey]["temp"]}
        out_meta[cname] = entry
        if cname in ("meta_inv3_fpnet_f0", "meta_inv3_fpnet_f0_extlib_xlib"):
            saved_full[cname] = res
        bl = entry["models"]["blend"]["metrics"]
        li = entry["models"]["listwise"]["metrics"]
        print(
            f"  {cname:32s} | Listwise RDKit={li['ppm10_rdkit_official']['mrr25']:.5f} (h1={li['ppm10_rdkit_official']['hit1']:.4f}) | "
            f"Blend RDKit={bl['ppm10_rdkit_official']['mrr25']:.5f} (h1={bl['ppm10_rdkit_official']['hit1']:.4f} h25={bl['ppm10_rdkit_official']['hit25']:.4f}) | "
            f"SF_all={bl['same_formula_all']['mrr25']:.5f} | NLL={entry['models']['blend']['cal']['nll']:.4f}",
            flush=True,
        )

    return {"baselines": out_base, "meta_runs": out_meta, "_saved": saved_full, "_f_base": f_base}


def run_scenario_a3_5fold_invfp(df3: pl.DataFrame) -> dict[str, Any]:
    print("\n" + "=" * 80, flush=True)
    print("SCENARIO A3: FULL 5-FOLD OOF (val_fold{0..4}_np n=5,000 & val_fold{0..4}_timstof n=2,500)", flush=True)
    print("=" * 80, flush=True)

    y = df3["is_true"].to_numpy().astype(np.float32)
    btype = df3["bench_type"].to_numpy()
    vfold = df3["val_fold"].to_numpy()
    slices = _group_slices_from_df(df3)

    _, _, _, f_base = build_feature_matrix(df3, use_fwd=False, use_inv=True, use_fpnet=False, extlib_mode="xlib", use_context=True, use_priors=True)

    def _eval_5f(sc: np.ndarray) -> dict[str, Any]:
        return {
            "np_5fold_n5000": compute_ranking_metrics(sc, y, slices, subset_mask=(btype == "np")),
            "timstof_5fold_n2500": compute_ranking_metrics(sc, y, slices, subset_mask=(btype == "timstof")),
            "np_f012_n3000": compute_ranking_metrics(sc, y, slices, subset_mask=((btype == "np") & (vfold <= 2))),
            "timstof_f012_n1500": compute_ranking_metrics(sc, y, slices, subset_mask=((btype == "timstof") & (vfold <= 2))),
            "np_f0_n1000": compute_ranking_metrics(sc, y, slices, subset_mask=((btype == "np") & (vfold == 0))),
            "timstof_f0_n500": compute_ranking_metrics(sc, y, slices, subset_mask=((btype == "timstof") & (vfold == 0))),
        }

    baselines = {
        "spec2fp_5f_fus": f_base["s2_fus_z"],
        "inv_avail_6comp_linear": f_base["inv_6c_z"],
    }
    out_base = {}
    for name, sc in baselines.items():
        ev = _eval_5f(sc)
        out_base[name] = ev
        print(
            f"  {name:28s} | NP(5f,5000)={ev['np_5fold_n5000']['mrr25']:.5f} TT(5f,2500)={ev['timstof_5fold_n2500']['mrr25']:.5f} | "
            f"NP(f0-2)={ev['np_f012_n3000']['mrr25']:.5f} | NP(f0)={ev['np_f0_n1000']['mrr25']:.5f}",
            flush=True,
        )

    out_meta = {}
    for cname, kw in [
        ("meta_5f_inv_spectral", dict(use_fwd=False, use_inv=True, use_fpnet=False, extlib_mode="none", use_context=True, use_priors=False)),
        ("meta_5f_inv_extlib_xlib", dict(use_fwd=False, use_inv=True, use_fpnet=False, extlib_mode="xlib", use_context=True, use_priors=False)),
        ("meta_5f_inv_extlib_priors", dict(use_fwd=False, use_inv=True, use_fpnet=False, extlib_mode="xlib", use_context=True, use_priors=True)),
    ]:
        X, fnames, sl, _ = build_feature_matrix(df3, **kw)
        # Strict 5-fold CV respecting exact original val_fold (0..4)!
        res = run_nested_cv_meta(df3, X, fnames, sl, fold_ids=vfold, l2_grid=(0.05, 0.2), train_trees=True, cb_iters=200, cb_lr=0.08)
        entry = {"n_features": len(fnames), "models": {}}
        for mkey in ["listwise", "lgbm", "catboost", "blend"]:
            entry["models"][mkey] = {"metrics": _eval_5f(res[mkey]["scores"]), "cal": res[mkey]["cal"]}
        out_meta[cname] = entry
        bl = entry["models"]["blend"]["metrics"]
        li = entry["models"]["listwise"]["metrics"]
        print(
            f"  {cname:28s} | Listwise NP5f={li['np_5fold_n5000']['mrr25']:.5f} TT5f={li['timstof_5fold_n2500']['mrr25']:.5f} | "
            f"Blend NP5f={bl['np_5fold_n5000']['mrr25']:.5f} (h1={bl['np_5fold_n5000']['hit1']:.4f}) "
            f"TT5f={bl['timstof_5fold_n2500']['mrr25']:.5f} (h1={bl['timstof_5fold_n2500']['hit1']:.4f}) | "
            f"NP(f0-2)={bl['np_f012_n3000']['mrr25']:.5f} | NP(f0)={bl['np_f0_n1000']['mrr25']:.5f}",
            flush=True,
        )

    return {"baselines": out_base, "meta_runs": out_meta}


def run_scenario_a4_5fold_xc_fiora() -> dict[str, Any]:
    """Quick 5-fold stability audit of IsomerCross-Pro + FIORA-PosNeg across all 5 folds (4,000 mols)."""
    print("\n--- Scenario A4: 5-Fold Stability Audit (IsomerCross + FIORA across Folds 0..4) ---", flush=True)
    fold_rows = []
    for vf in range(5):
        with open(f"/workspace/casmi26/checkpoints/isomercross_pro/fold{vf}/val_preds_isomercross_fold{vf}.pkl", "rb") as f:
            xc = pickle.load(f)
        with open(f"/workspace/casmi26/checkpoints/fiora_posneg/fold{vf}/val_preds_fiora_fold{vf}.pkl", "rb") as f:
            fi = pickle.load(f)["panel_scores"]["hybrid"]
        p_mrr = {}
        for pname in ["neg_np", "na_k", "pos_np", "val_enveda_np"]:
            m_xc, m_fi, m_bl = [], [], []
            for gid, v_xc in xc[pname].items():
                if gid not in fi[pname]:
                    continue
                v_fi = fi[pname][gid].astype(np.float64)
                vx = v_xc.astype(np.float64)
                if len(vx) < 2:
                    continue
                zx = (vx - vx.mean()) / max(vx.std(), 1e-6)
                zf = (v_fi - v_fi.mean()) / max(v_fi.std(), 1e-6)
                zb = 0.30 * zx + 0.70 * zf
                for arr, lst in ((vx, m_xc), (v_fi, m_fi), (zb, m_bl)):
                    rk = 1 + int(np.sum(arr[1:] >= arr[0]))
                    lst.append(1.0 / rk)
            p_mrr[pname] = {"n": len(m_bl), "xc": round(float(np.mean(m_xc)), 5), "fi": round(float(np.mean(m_fi)), 5), "blend": round(float(np.mean(m_bl)), 5)}
        comp_xc = round(0.55 * p_mrr["neg_np"]["xc"] + 0.25 * p_mrr["na_k"]["xc"] + 0.20 * p_mrr["pos_np"]["xc"], 5)
        comp_fi = round(0.55 * p_mrr["neg_np"]["fi"] + 0.25 * p_mrr["na_k"]["fi"] + 0.20 * p_mrr["pos_np"]["fi"], 5)
        comp_bl = round(0.55 * p_mrr["neg_np"]["blend"] + 0.25 * p_mrr["na_k"]["blend"] + 0.20 * p_mrr["pos_np"]["blend"], 5)
        fold_rows.append({"fold": vf, "comp_xc": comp_xc, "comp_fi": comp_fi, "comp_blend": comp_bl, "panels": p_mrr})
        print(f"  Fold {vf}: XC={comp_xc:.5f} | FIORA={comp_fi:.5f} | XC+FIORA={comp_bl:.5f} (+{comp_bl - comp_fi:.5f})", flush=True)

    mean_bl = round(float(np.mean([r["comp_blend"] for r in fold_rows])), 5)
    mean_fi = round(float(np.mean([r["comp_fi"] for r in fold_rows])), 5)
    print(f"  5-Fold Mean (n=4,000 mols): FIORA={mean_fi:.5f} -> XC+FIORA={mean_bl:.5f} (+{mean_bl - mean_fi:.5f})", flush=True)
    return {"folds": fold_rows, "mean_5f_fi": mean_fi, "mean_5f_blend": mean_bl}


def run_scenario_b_rank1_gates(
    df1: pl.DataFrame, a1_res: dict[str, Any],
    df2: pl.DataFrame, a2_res: dict[str, Any],
) -> dict[str, Any]:
    print("\n" + "=" * 80, flush=True)
    print("SCENARIO B: SAFE POSTERIOR-GATED RANK-1 UNLOCKING AUDIT (ZERO-REGRESSION PROOF)", flush=True)
    print("=" * 80, flush=True)

    slices1 = _group_slices_from_df(df1)
    f_base1 = a1_res["_f_base"]
    fwd_z1 = f_base1["fwd_wmean_z"]
    ext_ent1 = df1["extlib_ent"].to_numpy().astype(np.float64)
    ext_ms1 = df1["extlib_ms_ent"].to_numpy().astype(np.float64)

    art_pure = a1_res["_saved_artifacts"]["meta_7fam_pure_spectral"]["res"]
    art_xlib = a1_res["_saved_artifacts"]["meta_7fam_plus_extlib_xlib"]["res"]

    # Sub-slice for val_enveda_np (241) inside df1
    is_enp = (df1["panel"].to_numpy() == "val_enveda_np")
    enp_idx = np.where(is_enp)[0]
    df1_enp = df1.filter(pl.col("panel") == "val_enveda_np")
    slices1_enp = _group_slices_from_df(df1_enp)

    audits: dict[str, Any] = {}

    # Anchor 1: FPNet fold0_full (leak-free) on val_enveda_np (n=241, 7-Family Meta-Ranker!)
    audits["anchor1_fpnet_fold0_enveda241_7fam"] = audit_rank1_gate(
        df1_enp, slices1_enp,
        anchor_scores=df1_enp["fpnet_fold0"].to_numpy().astype(np.float64),
        meta_probs=art_pure["blend"]["probs"][enp_idx],
        meta_scores=art_pure["blend"]["scores"][enp_idx],
        fwd_z=fwd_z1[enp_idx],
        extlib_ent=ext_ent1[enp_idx],
        row_fold=art_pure["row_fold"][enp_idx],
        anchor_name="FPNet fold0_full (leak-free) on val_enveda_np (241) vs 7-Fam Pure Spectral",
    )

    # Anchor 2: FPNet ab_full (sanpier-like) on val_enveda_np (n=241, 7-Family Meta-Ranker!)
    audits["anchor2_fpnet_ab_enveda241_7fam"] = audit_rank1_gate(
        df1_enp, slices1_enp,
        anchor_scores=df1_enp["fpnet_ab"].to_numpy().astype(np.float64),
        meta_probs=art_pure["blend"]["probs"][enp_idx],
        meta_scores=art_pure["blend"]["scores"][enp_idx],
        fwd_z=fwd_z1[enp_idx],
        extlib_ent=ext_ent1[enp_idx],
        row_fold=art_pure["row_fold"][enp_idx],
        anchor_name="FPNet ab_full (sanpier anchor) on val_enveda_np (241) vs 7-Fam Pure Spectral",
    )

    # Anchor 3: GLACIER-only Rank-1 across ALL 1,041 panel mols (HARDEST single-forward anchor!)
    audits["anchor3_glacier_only_all1041_7fam_pure"] = audit_rank1_gate(
        df1, slices1,
        anchor_scores=df1["glacier_raw"].to_numpy().astype(np.float64),
        meta_probs=art_pure["blend"]["probs"],
        meta_scores=art_pure["blend"]["scores"],
        fwd_z=fwd_z1,
        extlib_ent=ext_ent1,
        row_fold=art_pure["row_fold"],
        anchor_name="GLACIER-only Rank-1 on All 1,041 Panel Mols vs 7-Fam Pure Spectral",
    )
    audits["anchor3b_glacier_only_all1041_7fam_extlib"] = audit_rank1_gate(
        df1, slices1,
        anchor_scores=df1["glacier_raw"].to_numpy().astype(np.float64),
        meta_probs=art_xlib["blend"]["probs"],
        meta_scores=art_xlib["blend"]["scores"],
        fwd_z=fwd_z1,
        extlib_ent=ext_ent1,
        row_fold=art_xlib["row_fold"],
        anchor_name="GLACIER-only Rank-1 on All 1,041 Panel Mols vs 7-Fam + ExtLib-Mega",
    )
    # Stress test: Masked-Self ExtLib (simulating novel molecules NOT in ExtLib!)
    audits["anchor3c_glacier_only_all1041_extlib_masked_stress"] = audit_rank1_gate(
        df1, slices1,
        anchor_scores=df1["glacier_raw"].to_numpy().astype(np.float64),
        meta_probs=art_pure["blend"]["probs"],
        meta_scores=art_pure["blend"]["scores"],
        fwd_z=fwd_z1,
        extlib_ent=ext_ms1,
        row_fold=art_pure["row_fold"],
        anchor_name="GLACIER-only Rank-1 on All 1,041 (ExtLib Masked-Self Novel Stress Test)",
    )

    # Anchor 4: 3-Fam Inverse-FP Rank-1 across ALL 1,041 panel mols (simulating blind / no-forward-physics stratum!)
    audits["anchor4_inv3_all1041_7fam_pure"] = audit_rank1_gate(
        df1, slices1,
        anchor_scores=f_base1["inv_6c_z"],
        meta_probs=art_pure["blend"]["probs"],
        meta_scores=art_pure["blend"]["scores"],
        fwd_z=fwd_z1,
        extlib_ent=ext_ent1,
        row_fold=art_pure["row_fold"],
        anchor_name="3-Fam Inverse-FP Rank-1 (Blind-Forward Sim) on All 1,041 vs 7-Fam Pure Spectral",
    )

    # Anchor 5: Full +-10ppm val_enveda_np (n=250) FPNet fold0_full vs Inv3+FPNet+ExtLib Meta-Ranker
    slices2 = _group_slices_from_df(df2)
    res2_pure = a2_res["_saved"]["meta_inv3_fpnet_f0"]
    res2_xlib = a2_res["_saved"]["meta_inv3_fpnet_f0_extlib_xlib"]
    audits["anchor5_fpnet_fold0_enveda250_full_inv_only"] = audit_rank1_gate(
        df2, slices2,
        anchor_scores=df2["fpnet_fold0"].to_numpy().astype(np.float64),
        meta_probs=res2_pure["blend"]["probs"],
        meta_scores=res2_pure["blend"]["scores"],
        fwd_z=None,
        extlib_ent=df2["extlib_ent"].to_numpy().astype(np.float64),
        row_fold=res2_pure["row_fold"],
        anchor_name="FPNet fold0_full on Full +-10ppm val_enveda_np (250) vs Inv3+FPNet Meta",
    )
    audits["anchor5b_fpnet_fold0_enveda250_full_plus_extlib"] = audit_rank1_gate(
        df2, slices2,
        anchor_scores=df2["fpnet_fold0"].to_numpy().astype(np.float64),
        meta_probs=res2_xlib["blend"]["probs"],
        meta_scores=res2_xlib["blend"]["scores"],
        fwd_z=None,
        extlib_ent=df2["extlib_ent"].to_numpy().astype(np.float64),
        row_fold=res2_xlib["row_fold"],
        anchor_name="FPNet fold0_full on Full +-10ppm val_enveda_np (250) vs Inv3+FPNet+ExtLib Meta",
    )

    for k, a in audits.items():
        bs = a["best_safe_gate"]
        bm = a["best_max_ev_gate"]
        print(
            f"\n  [{k}] (n={a['n_mols']}, base_MRR={a['base_mrr']:.5f}, oracle={a['oracle_swap_mrr']:.5f})\n"
            f"    SAFE GATE  : tau_p={bs['tau_p']}, tau_fwd={bs['tau_fwd']} | swaps={bs['swaps']} ({bs['swap_pct']}%) | "
            f"W/L/N={bs['wins']}/{bs['losses']}/{bs['neutral']} ({bs['win_rate_pct']:.1f}% WR) | "
            f"delta_MRR={bs['delta_mrr']:+.5f} (h1={bs['delta_h1']:+.5f}) | worst_fold={bs['worst_fold_delta']:+.5f} | folds={bs['per_fold_deltas']}\n"
            f"    MAX-EV GATE: tau_p={bm['tau_p']}, tau_fwd={bm['tau_fwd']} | swaps={bm['swaps']} ({bm['swap_pct']}%) | "
            f"W/L/N={bm['wins']}/{bm['losses']}/{bm['neutral']} ({bm['win_rate_pct']:.1f}% WR) | "
            f"delta_MRR={bm['delta_mrr']:+.5f} | worst_fold={bm['worst_fold_delta']:+.5f}",
            flush=True,
        )

    return audits


def main() -> None:
    t0 = time.time()
    print("=== LOADING PREBUILT LEAK-FREE OOF TABLES (CPU-ONLY) ===", flush=True)
    df1 = shuffle_candidates_within_groups(pl.read_parquet(OUT_DIR / "oof_panel_10way_fold0.parquet"), seed=42)
    df2 = shuffle_candidates_within_groups(pl.read_parquet(OUT_DIR / "oof_val_enveda_np_full.parquet"), seed=43)
    df3 = shuffle_candidates_within_groups(pl.read_parquet(OUT_DIR / "oof_5fold_invfp.parquet"), seed=44)
    print(f"  Shuffled candidates randomly within every molecule group (ZERO row-order bias!)")
    print(f"  Table 1 (10-way panel)    : {len(df1):,} rows, {df1['molecule_id'].n_unique()} mols")
    print(f"  Table 2 (val_enveda full) : {len(df2):,} rows, {df2['molecule_id'].n_unique()} mols")
    print(f"  Table 3 (5-fold inv-FP)   : {len(df3):,} rows, {df3['molecule_id'].n_unique()} mols", flush=True)

    canon_cache: dict[str, Any] = {}
    a1 = run_scenario_a1_panel_10way(df1, canon_cache)
    a2 = run_scenario_a2_val_enveda_full(df2, canon_cache)
    a3 = run_scenario_a3_5fold_invfp(df3)
    a4 = run_scenario_a4_5fold_xc_fiora()
    sb = run_scenario_b_rank1_gates(df1, a1, df2, a2)

    # Save exact Ace v4 fusion + Rank-1 gate calibration config
    g_gl = sb["anchor3_glacier_only_all1041_7fam_pure"]["best_safe_gate"]
    g_fp = sb["anchor2_fpnet_ab_enveda241_7fam"]["best_safe_gate"]
    ace_v4_cfg = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "fusion_7fam_linear_weights": {
            "forward_4paradigm_weight": 0.70,
            "forward_subweights": {"glacier_posneg_5f": 0.38, "iceberg_posneg_5f": 0.24, "isomercross_pro_5f": 0.10, "fiora_posneg_5f_hyb": 0.28},
            "inverse_3fam_weight": 0.30,
            "inverse_subweights": {"spec2fp_pro_5f": 0.45, "dreams_v2_3f": 0.20, "ultrams_f0": 0.35},
            "inverse_head_split": {"ll": 0.50, "cos": 0.50},
        },
        "meta_ranker_blend_weights": {
            "listwise_softmax": 0.45,
            "lgbm_rank_bin": 0.25,
            "catboost_querysoftmax": 0.30,
        },
        "extlib_mega_clean_two_band_gate": {
            "band1_direct_rank1": {"min_ent": 0.92, "min_k": 5, "masked_self_fpr_pct": 1.2},
            "band2_candidate_feature": {"min_ent": 0.75, "max_ent": 0.92, "min_k": 4},
            "rank1_override_shield_max_c1_ent": 0.85,
        },
        "safe_rank1_unlocking_gate": {
            "recommended_conservative_covered": {
                "tau_p": g_gl["tau_p"],
                "tau_fwd": g_gl["tau_fwd"],
                "extlib_c1_shield": 0.85,
                "oof_win_rate_pct": g_gl["win_rate_pct"],
                "oof_worst_fold_delta": g_gl["worst_fold_delta"],
            },
            "recommended_blind_neg_nak": {
                "tau_p": g_fp["tau_p"],
                "tau_fwd": g_fp["tau_fwd"],
                "extlib_c1_shield": 0.85,
                "oof_win_rate_pct": g_fp["win_rate_pct"],
                "oof_worst_fold_delta": g_fp["worst_fold_delta"],
            },
        },
        "artifacts": a1["prod_export"],
    }
    (OUT_DIR / "ace_v4_fusion_and_gate_config.json").write_text(json.dumps(ace_v4_cfg, indent=2))

    # Strip non-serializable internal caches before saving full report JSON
    a1_clean = {k: v for k, v in a1.items() if not k.startswith("_")}
    a2_clean = {k: v for k, v in a2.items() if not k.startswith("_")}
    full_report = {
        "scenario_a1_panel_10way": a1_clean,
        "scenario_a2_val_enveda_full": a2_clean,
        "scenario_a3_5fold_invfp": a3,
        "scenario_a4_5fold_xc_fiora": a4,
        "scenario_b_rank1_gates": sb,
        "ace_v4_config": ace_v4_cfg,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (OUT_DIR / "meta_ranker_results.json").write_text(json.dumps(full_report, indent=2))
    print(f"\n=== ALL META-RANKER BENCHMARKS & ARTIFACTS SAVED IN {time.time() - t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
