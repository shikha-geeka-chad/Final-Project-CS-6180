#!/usr/bin/env python3
"""Ace v12 Gold Breakthrough: Unified 25-Model OOF Table + Leak-Free 5-Fold Ace-MetaRanker
+ 7-Family Calibrated Rank-1 Unlock on COVERED + WEAK + BLIND.

Strict Scientific Discipline:
  - ZERO target leakage: 5-fold StratifiedGroupKFold grouped strictly by `true_ik14` (asserted 0 overlap!).
  - Uses ONLY leak-free OOF columns (`jnliang_v10_cv`, strict 5f/f0 `Ace-MSAlign+`, strict 5f/f0 `Ace-FragCross-GNN`).
  - Evaluates EVERY method on:
      * `clean464 (464)`, `val_enveda_np (241)`, `clean223 (223)`
      * All 4 modes: `pos_only`, `dual_mode`, `neg_only`, `na_k`
      * All 5 folds individually + `worst_fold`!
  - Stress-tests Covered Rank-1 Unlock against 3 progressively harder covered proxies:
      1) `sanpier_6P_cv`  (`0.25*ICE + 0.25*GL + 0.50*V10_cv`)
      2) `sanpier_6P_fn`  (`0.25*ICE + 0.25*GL + 0.50*V10_final`)
      3) `sanpier_6P_pop` (`0.20*ICE + 0.20*GL + 0.45*V10_final + 0.15*pop`)
    plus BOTH realistic `weak_v4g` proxies and BOTH `ALL_BLIND (169)` anchors!

Outputs saved to `/workspace/casmi26/checkpoints/ace_v12_meta/`:
  - `oof464_all25_models.parquet`
  - `ace_v12_meta_report.json`
  - `ace_v12_listwise_ranker.json`
  - `ace_v12_swap_clf_covered.json`
  - `ace_v12_swap_clf_weak.json`
  - `ace_v12_swap_clf_blind.json`
"""

from __future__ import annotations

import json
import math
import sys
import time
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from scipy.optimize import minimize
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
RDLogger.DisableLog("rdApp.*")

ROOT = Path("/workspace/casmi26")
SUBMIT = ROOT / "submit"
OUT_DIR = ROOT / "checkpoints" / "ace_v12_meta"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(SUBMIT))
import ace_v10_ext as av10
import ace_v11_ext as av11

OOF_COSMO_P = Path("/tmp/ace_v10_oof464_with_cosmorin.parquet")
OOF_MSALIGN_P = ROOT / "checkpoints" / "ace_msalign_posneg" / "ace_msalign_5fold_oof_clean464.parquet"
OOF_PRE_MSALIGN_P = ROOT / "checkpoints" / "ace_msalign_posneg" / "pretrained_msalign_clean464.parquet"
OOF_FRAGCROSS_P = ROOT / "checkpoints" / "ace_fragcross_gnn" / "oof464_fragcross.parquet"

COSMO_COLS = list(av10.COSMO_MODEL_NAMES)


def z1d(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    ok = np.isfinite(v)
    if int(ok.sum()) < 2:
        return np.zeros_like(v, dtype=np.float64)
    sd = float(v[ok].std())
    return np.where(ok, (v - float(v[ok].mean())) / sd, 0.0) if sd > 1e-8 else np.zeros_like(v, dtype=np.float64)


def rank_pct(v: np.ndarray) -> np.ndarray:
    """Within-query percentile rank in [0, 1] (1.0 = best)."""
    n = len(v)
    if n <= 1:
        return np.ones(n, dtype=np.float64)
    vv = np.where(np.isfinite(v), v, -1e9)
    order = np.argsort(-vv, kind="mergesort")
    rk = np.empty(n, dtype=np.float64)
    rk[order] = np.arange(n, dtype=np.float64)
    return 1.0 - rk / float(n - 1)


def softmax_np(x: np.ndarray, temp: float = 0.50) -> np.ndarray:
    z = (x - float(np.max(x))) / max(float(temp), 1e-4)
    e = np.exp(np.clip(z, -60.0, 0.0))
    return e / max(float(e.sum()), 1e-12)


def compute_mrr_metrics(df: pd.DataFrame, score_col: str | np.ndarray, q_groups: list[tuple[str, np.ndarray, int, str, str, int]]) -> dict[str, Any]:
    sc_all = df[score_col].to_numpy(dtype=np.float64) if isinstance(score_col, str) else np.asarray(score_col, dtype=np.float64)
    all_m, all_r1 = [], []
    enp_m, enp_r1 = [], []
    c223_m, c223_r1 = [], []
    by_mode: dict[str, list[float]] = defaultdict(list)
    by_fold: dict[int, list[float]] = defaultdict(list)
    for qid, idxs, t_loc, pnl, mg, fld in q_groups:
        sc = sc_all[idxs]
        o = np.argsort(-np.where(np.isfinite(sc), sc, -1e9), kind="mergesort")
        rk = int(np.where(o == t_loc)[0][0]) + 1
        mrr = 1.0 / rk if rk <= 25 else 0.0
        r1 = 1.0 if rk == 1 else 0.0
        all_m.append(mrr)
        all_r1.append(r1)
        by_mode[mg].append(mrr)
        by_fold[fld].append(mrr)
        if pnl == "val_enveda_np":
            enp_m.append(mrr)
            enp_r1.append(r1)
        else:
            c223_m.append(mrr)
            c223_r1.append(r1)
    fold_means = {f"f{k}": round(float(np.mean(by_fold[k])), 5) for k in sorted(by_fold.keys())}
    return {
        "c464_mrr": round(float(np.mean(all_m)), 5),
        "c464_r1": round(float(np.mean(all_r1)), 5),
        "enp241_mrr": round(float(np.mean(enp_m)), 5),
        "enp241_r1": round(float(np.mean(enp_r1)), 5),
        "c223_mrr": round(float(np.mean(c223_m)), 5),
        "c223_r1": round(float(np.mean(c223_r1)), 5),
        "by_mode": {k: round(float(np.mean(v)), 5) for k, v in sorted(by_mode.items())},
        "by_fold": fold_means,
    }


def build_unified_25model_oof() -> pd.DataFrame:
    d1 = pd.read_parquet(OOF_COSMO_P)
    d2 = pd.read_parquet(OOF_MSALIGN_P)[
        ["qid", "canon_ik14", "ace_msalign_v3_bins_lm_strict", "ace_msalign_v4_allpol_hyb_strict"]
    ].drop_duplicates(["qid", "canon_ik14"])
    d3 = pd.read_parquet(OOF_PRE_MSALIGN_P)[
        ["qid", "canon_ik14", "msalign_plus_z"]
    ].drop_duplicates(["qid", "canon_ik14"])
    d4 = pd.read_parquet(OOF_FRAGCROSS_P)[
        [
            "qid", "canon_ik14",
            "ace_fragcross_s2_f0", "ace_fragcross_s1_f0",
            "ace_fragcross_s2_strict", "ace_fragcross_s1_strict",
            "ace_fragcross_s2_z", "ace_fragcross_s1_z", "ace_fragcross_z",
        ]
    ].drop_duplicates(["qid", "canon_ik14"])

    df = (
        d1.merge(d2, on=["qid", "canon_ik14"], how="left")
        .merge(d3, on=["qid", "canon_ik14"], how="left")
        .merge(d4, on=["qid", "canon_ik14"], how="left")
    )
    assert len(df) == len(d1) == 3722, f"Merge row mismatch: {len(df)} vs {len(d1)}"
    assert df["qid"].nunique() == 464

    # Effective 4-way mode (na_k separated cleanly!)
    df["eff_mode"] = np.where(df["panel"] == "na_k", "na_k", df["mode_group"].astype(str))

    # Strict 5-fold StratifiedGroupKFold grouped by true_ik14!
    qdf = df.groupby("qid", sort=False).first().reset_index()[["qid", "panel", "eff_mode", "true_ik14"]]
    strat_y = (qdf["panel"].astype(str) + "|" + qdf["eff_mode"].astype(str)).to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=20261211)
    q_fold_map: dict[str, int] = {}
    for fi, (tr_i, va_i) in enumerate(sgkf.split(qdf, strat_y, groups=qdf["true_ik14"].to_numpy())):
        tr_iks = set(qdf.iloc[tr_i]["true_ik14"].tolist())
        va_iks = set(qdf.iloc[va_i]["true_ik14"].tolist())
        assert len(tr_iks & va_iks) == 0, f"CRITICAL LEAK: fold {fi} shares true_ik14!"
        for q in qdf.iloc[va_i]["qid"].tolist():
            q_fold_map[str(q)] = int(fi)
    df["cv_fold"] = df["qid"].astype(str).map(q_fold_map).astype(np.int32)
    assert df["cv_fold"].isna().sum() == 0

    # Precompute within-query standardized composites + RDKit structural isomer features (zero target leakage!)
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    uniq_smis = df["canon_smiles"].astype(str).unique().tolist()
    fp_lut = {}
    for s in uniq_smis:
        m = Chem.MolFromSmiles(s) if s else None
        fp_lut[s] = gen.GetFingerprint(m) if m is not None else None

    cosmo_w = av10.COSMO_DEFAULT_WEIGHTS
    cfg11 = json.loads((SUBMIT / "v11a_msalign_config.json").read_text(encoding="utf-8"))

    n = len(df)
    cols_new = {
        "cosmo_8arch_z": np.zeros(n, dtype=np.float64),
        "fp3_10226_z": np.zeros(n, dtype=np.float64),
        "ace_msalign_v4v3_z": np.zeros(n, dtype=np.float64),
        "ace_msalign_super_z": np.zeros(n, dtype=np.float64),
        "v11a_23m_z": np.zeros(n, dtype=np.float64),
        "pop_z": np.zeros(n, dtype=np.float64),
        "tan_mean_pool": np.zeros(n, dtype=np.float64),
        "tan_max_other": np.zeros(n, dtype=np.float64),
        "tan_to_v11_top1": np.zeros(n, dtype=np.float64),
        "tan_mean_v11_top5": np.zeros(n, dtype=np.float64),
    }

    for qid, g in df.groupby("qid", sort=False):
        idx = g.index.to_numpy()
        mg = str(g["eff_mode"].iloc[0])

        zv10 = z1d(g["jnliang_v10_cv"].to_numpy())
        zgl = z1d(g["glacier_posneg"].to_numpy())
        zfi = z1d(g["fiora_v2_hyb"].to_numpy())
        zice = z1d(g["iceberg_posneg"].to_numpy())
        zicx = z1d(g["isomercross_pro"].to_numpy())
        zs2 = z1d(g["s2v2_fused"].to_numpy())
        zul = z1d(g["ulv2_fused"].to_numpy())
        zdr = z1d(g["dreams_10226_fused"].to_numpy())
        zv4 = z1d(g["ace_msalign_v4_allpol_hyb_strict"].to_numpy())
        zv3 = z1d(g["ace_msalign_v3_bins_lm_strict"].to_numpy())
        zpre = z1d(g["msalign_plus_z"].to_numpy())

        zcos = z1d(sum(cosmo_w[c] * z1d(g[c].to_numpy()) for c in COSMO_COLS))
        zfp3 = z1d(0.45 * zs2 + 0.15 * zul + 0.40 * zdr)
        zv4v3 = z1d(0.85 * zv4 + 0.15 * zv3)
        zsup = z1d(0.55 * zv4 + 0.45 * zpre) if mg in ("pos_only", "dual_mode") else zv4v3

        w23 = av11.select_v11_23model_weights(
            mg, cfg_fusion=cfg11["fusion"], cfg_cosmo=cfg11["cosmorin_neon"], has_cosmorin=True, has_msalign=True
        )
        mvec = {
            "v10": zv10, "v9": zv10, "cp": zv10, "v11": zv10,
            "orig_gl": zgl, "orig_ice": zice,
            "gl_posneg": zgl, "fiora_posneg": zfi, "ice_posneg": zice,
            "isomercross": zicx, "s2fp_10226": zs2, "ultrams_10226": zul, "dreams_10226": zdr,
            "ace_msalign_v4": zv4, "pretrained_msalign": zpre, "ace_msalign_v4v3": zv4v3,
        }
        for cm in COSMO_COLS:
            mvec[cm] = z1d(g[cm].to_numpy())
        v11_vec = z1d(sum(w * mvec[k] for k, w in w23.items() if w > 0 and k in mvec))

        pop = (
            g["pcl_lsid"].fillna(0).to_numpy(dtype=np.float64)
            + g["pcl_lpmid"].fillna(0).to_numpy(dtype=np.float64)
            + 0.5 * np.log1p(g["pcl_lotus_refs"].fillna(0).to_numpy(dtype=np.float64))
            + 1.0 * (g["pcl_np"].fillna(0).to_numpy(dtype=np.float64) > 0)
        )

        cols_new["cosmo_8arch_z"][idx] = zcos
        cols_new["fp3_10226_z"][idx] = zfp3
        cols_new["ace_msalign_v4v3_z"][idx] = zv4v3
        cols_new["ace_msalign_super_z"][idx] = zsup
        cols_new["v11a_23m_z"][idx] = v11_vec
        cols_new["pop_z"][idx] = z1d(pop)

        # RDKit Morgan-2 Tanimoto matrix (pure structural isomer neighborhood features!)
        smis = g["canon_smiles"].astype(str).tolist()
        k = len(smis)
        fps = [fp_lut[s] for s in smis]
        tmat = np.eye(k, dtype=np.float64)
        for i in range(k):
            if fps[i] is None:
                continue
            for j in range(i + 1, k):
                if fps[j] is not None:
                    ts = float(DataStructs.TanimotoSimilarity(fps[i], fps[j]))
                    tmat[i, j] = tmat[j, i] = ts
        if k > 1:
            t_off = tmat - np.eye(k)
            cols_new["tan_mean_pool"][idx] = t_off.sum(axis=1) / float(k - 1)
            cols_new["tan_max_other"][idx] = t_off.max(axis=1)
        ord11 = np.argsort(-v11_vec, kind="mergesort")
        top1_i = int(ord11[0])
        top5_i = ord11[: min(5, k)]
        cols_new["tan_to_v11_top1"][idx] = tmat[:, top1_i]
        cols_new["tan_mean_v11_top5"][idx] = tmat[:, top5_i].mean(axis=1)

    for k, v in cols_new.items():
        df[k] = v

    out_pq = OUT_DIR / "oof464_all25_models.parquet"
    df.to_parquet(out_pq, index=False)
    print(f"[build] Saved unified 25-model OOF table ({df.shape}) -> {out_pq}", flush=True)
    return df


def build_feature_matrix(df: pd.DataFrame, q_groups: list[tuple[str, np.ndarray, int, str, str, int]]) -> tuple[np.ndarray, list[str]]:
    """Build rich, strictly leak-free per-candidate ranking feature matrix across all 7 model families."""
    # Core 14 model score channels (all strictly 0%-leak OOF!)
    base_models = [
        ("v10_cv", "jnliang_v10_cv"),
        ("gl", "glacier_posneg"),
        ("fi", "fiora_v2_hyb"),
        ("fi_ent", "fiora_v2_ent"),
        ("ice", "iceberg_posneg"),
        ("icx", "isomercross_pro"),
        ("s2fp", "s2v2_fused"),
        ("ums", "ulv2_fused"),
        ("drm", "dreams_10226_fused"),
        ("cos8", "cosmo_8arch_z"),
        ("cos_fd2", "cosmo_fd2"),
        ("ma_v4", "ace_msalign_v4_allpol_hyb_strict"),
        ("ma_sup", "ace_msalign_super_z"),
        ("fc_s2", "ace_fragcross_s2_strict"),
        ("fc_s1", "ace_fragcross_s1_strict"),
    ]
    n = len(df)
    feats: dict[str, np.ndarray] = {}
    for short, _ in base_models:
        feats[f"z_{short}"] = np.zeros(n, dtype=np.float64)
        feats[f"rp_{short}"] = np.zeros(n, dtype=np.float64)
        feats[f"dmax_{short}"] = np.zeros(n, dtype=np.float64)

    # Family composites + consensus agreement + raw forward quality + structural features
    extra_names = [
        "z_v11a_23m", "dmax_v11a_23m", "p_v11a_23m",
        "z_fp3", "z_fwd2", "z_fwd3", "z_non_anchor6",
        "raw_gl", "raw_fi", "raw_ice", "raw_gl_dmax", "raw_fi_dmax",
        "n_fam_top1_7", "n_fam_top3_7", "fam7_z_std", "fam7_z_min", "fam7_z_med",
        "tan_mean_pool", "tan_max_other", "tan_to_v11_top1", "tan_mean_v11_top5",
        "log_n_cands", "is_pos", "is_dual", "is_neg", "is_nak",
        "z_gl_x_neg", "z_fi_x_neg", "z_v10_x_nak", "z_cos8_x_neg", "z_ma_x_pos", "z_fc_x_pos", "z_fc_x_dual",
    ]
    for en in extra_names:
        feats[en] = np.zeros(n, dtype=np.float64)

    for qid, idxs, _, _, mg, _ in q_groups:
        g = df.iloc[idxs]
        zmap = {}
        for short, col in base_models:
            raw_v = g[col].to_numpy(dtype=np.float64)
            zv = z1d(raw_v)
            zmap[short] = zv
            feats[f"z_{short}"][idxs] = zv
            feats[f"rp_{short}"][idxs] = rank_pct(raw_v)
            feats[f"dmax_{short}"][idxs] = zv - float(np.max(zv))

        zv11 = g["v11a_23m_z"].to_numpy(dtype=np.float64)
        feats["z_v11a_23m"][idxs] = zv11
        feats["dmax_v11a_23m"][idxs] = zv11 - float(np.max(zv11))
        feats["p_v11a_23m"][idxs] = softmax_np(zv11, temp=0.50)

        zfp3 = g["fp3_10226_z"].to_numpy(dtype=np.float64)
        zfwd2 = z1d(0.5 * zmap["gl"] + 0.5 * zmap["fi"])
        zfwd3 = z1d((zmap["gl"] + zmap["fi"] + zmap["ice"]) / 3.0) if mg in ("pos_only", "dual_mode") else zfwd2
        zfc = z1d(0.75 * zmap["fc_s2"] + 0.25 * zmap["fc_s1"])
        # 6 non-anchor families: GL, FI, ICE (or FI if blind), FP3, Cosmo8, MSAlign+, FragCross
        fam7_mat = np.vstack([
            zmap["gl"], zmap["fi"],
            zmap["ice"] if mg in ("pos_only", "dual_mode") else zmap["gl"],
            zfp3, zmap["cos8"], zmap["ma_sup"], zfc,
        ])  # [7, K]
        feats["z_fp3"][idxs] = zfp3
        feats["z_fwd2"][idxs] = zfwd2
        feats["z_fwd3"][idxs] = zfwd3
        feats["z_non_anchor6"][idxs] = z1d(fam7_mat.mean(axis=0))

        rgl = np.nan_to_num(g["glacier_posneg"].to_numpy(dtype=np.float64), nan=0.0)
        rfi = np.nan_to_num(g["fiora_v2_hyb"].to_numpy(dtype=np.float64), nan=0.0)
        rice = np.nan_to_num(g["iceberg_posneg"].to_numpy(dtype=np.float64), nan=0.0)
        feats["raw_gl"][idxs] = rgl
        feats["raw_fi"][idxs] = rfi
        feats["raw_ice"][idxs] = rice
        feats["raw_gl_dmax"][idxs] = rgl - float(np.max(rgl))
        feats["raw_fi_dmax"][idxs] = rfi - float(np.max(rfi))

        top1_cnt = (fam7_mat >= (fam7_mat.max(axis=1, keepdims=True) - 1e-6)).sum(axis=0)
        rk_f = np.argsort(np.argsort(-fam7_mat, axis=1), axis=1)
        top3_cnt = (rk_f < 3).sum(axis=0)
        feats["n_fam_top1_7"][idxs] = top1_cnt / 7.0
        feats["n_fam_top3_7"][idxs] = top3_cnt / 7.0
        feats["fam7_z_std"][idxs] = fam7_mat.std(axis=0)
        feats["fam7_z_min"][idxs] = fam7_mat.min(axis=0)
        feats["fam7_z_med"][idxs] = np.median(fam7_mat, axis=0)

        feats["tan_mean_pool"][idxs] = g["tan_mean_pool"].to_numpy(dtype=np.float64)
        feats["tan_max_other"][idxs] = g["tan_max_other"].to_numpy(dtype=np.float64)
        feats["tan_to_v11_top1"][idxs] = g["tan_to_v11_top1"].to_numpy(dtype=np.float64)
        feats["tan_mean_v11_top5"][idxs] = g["tan_mean_v11_top5"].to_numpy(dtype=np.float64)
        feats["log_n_cands"][idxs] = math.log1p(len(idxs))

        ip = 1.0 if mg == "pos_only" else 0.0
        id_ = 1.0 if mg == "dual_mode" else 0.0
        in_ = 1.0 if mg == "neg_only" else 0.0
        ik_ = 1.0 if mg == "na_k" else 0.0
        feats["is_pos"][idxs] = ip
        feats["is_dual"][idxs] = id_
        feats["is_neg"][idxs] = in_
        feats["is_nak"][idxs] = ik_

        feats["z_gl_x_neg"][idxs] = zmap["gl"] * in_
        feats["z_fi_x_neg"][idxs] = zmap["fi"] * in_
        feats["z_v10_x_nak"][idxs] = zmap["v10_cv"] * ik_
        feats["z_cos8_x_neg"][idxs] = zmap["cos8"] * (in_ + ik_)
        feats["z_ma_x_pos"][idxs] = zmap["ma_sup"] * (ip + id_)
        feats["z_fc_x_pos"][idxs] = zfc * ip
        feats["z_fc_x_dual"][idxs] = zfc * id_

    fnames = list(feats.keys())
    X = np.column_stack([feats[c] for c in fnames]).astype(np.float64)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X, fnames


def fit_listwise_pl_linear(
    X_tr: np.ndarray,
    tr_groups: list[tuple[np.ndarray, int]],
    l2_reg: float = 15.0,
) -> np.ndarray:
    """Exact convex L2-regularized Plackett-Luce / Listwise Softmax Cross-Entropy linear ranker!"""
    d = X_tr.shape[1]

    def loss_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        loss = 0.5 * l2_reg * float(np.dot(w, w))
        grad = l2_reg * w.copy()
        n_q = float(len(tr_groups))
        for idxs, t_loc in tr_groups:
            Xg = X_tr[idxs]
            s = Xg @ w
            s_max = float(np.max(s))
            ex = np.exp(np.clip(s - s_max, -60.0, 0.0))
            p = ex / max(float(ex.sum()), 1e-12)
            loss += (-math.log(max(float(p[t_loc]), 1e-12))) / n_q
            p[t_loc] -= 1.0
            grad += (Xg.T @ p) / n_q
        return loss, grad

    res = minimize(loss_and_grad, np.zeros(d, dtype=np.float64), jac=True, method="L-BFGS-B", options={"maxiter": 300})
    return res.x


def eval_c1_keep1(
    df: pd.DataFrame,
    ranker_scores: np.ndarray,
    anchor_scores_by_q: dict[str, np.ndarray],
    q_groups: list[tuple[str, np.ndarray, int, str, str, int]],
) -> dict[str, Any]:
    """Evaluate KEEP1=True (anchor Rank-1 locked, tail 2..25 reranked by ranker_scores)."""
    all_m, enp_m, c223_m = [], [], []
    by_mode: dict[str, list[float]] = defaultdict(list)
    by_fold: dict[int, list[float]] = defaultdict(list)
    for qid, idxs, t_loc, pnl, mg, fld in q_groups:
        base = anchor_scores_by_q[qid]
        ob = np.argsort(-base, kind="mergesort")
        r1 = int(ob[0])
        rest = ob[1:]
        sc = ranker_scores[idxs]
        oc1 = np.concatenate([[r1], rest[np.argsort(-sc[rest], kind="mergesort")]])
        rk = int(np.where(oc1 == t_loc)[0][0]) + 1
        mrr = 1.0 / rk if rk <= 25 else 0.0
        all_m.append(mrr)
        by_mode[mg].append(mrr)
        by_fold[fld].append(mrr)
        if pnl == "val_enveda_np":
            enp_m.append(mrr)
        else:
            c223_m.append(mrr)
    return {
        "c464_mrr": round(float(np.mean(all_m)), 5),
        "enp241_mrr": round(float(np.mean(enp_m)), 5),
        "c223_mrr": round(float(np.mean(c223_m)), 5),
        "by_mode": {k: round(float(np.mean(v)), 5) for k, v in sorted(by_mode.items())},
        "by_fold": {f"f{k}": round(float(np.mean(by_fold[k])), 5) for k in sorted(by_fold.keys())},
    }


def main() -> None:
    t0 = time.time()
    print("=" * 105)
    print("ACE v12 GOLD BREAKTHROUGH: 25-MODEL OOF + LEAK-FREE 5-FOLD META-RANKER + 7-FAMILY RANK-1 UNLOCK")
    print("=" * 105, flush=True)

    df = build_unified_25model_oof()
    cfg11 = json.loads((SUBMIT / "v11a_msalign_config.json").read_text(encoding="utf-8"))

    # Pre-index all 464 queries once for ultra-fast evaluation
    q_groups: list[tuple[str, np.ndarray, int, str, str, int]] = []
    smis_q: dict[str, list[str]] = {}
    q_lib_max: dict[str, float] = {}
    q_extlib_b1: dict[str, int] = {}
    for qid, g in df.groupby("qid", sort=False):
        qs = str(qid)
        idxs = g.index.to_numpy()
        t_loc = int(np.argmax(g["is_true"].to_numpy(dtype=bool)))
        pnl = str(g["panel"].iloc[0])
        mg = str(g["eff_mode"].iloc[0])
        fld = int(g["cv_fold"].iloc[0])
        q_groups.append((qs, idxs, t_loc, pnl, mg, fld))
        smis_q[qs] = g["canon_smiles"].astype(str).tolist()
        q_lib_max[qs] = float(np.nanmax(g["mol_extlib_max_ent"].fillna(0.0).to_numpy(dtype=np.float64)))
        q_extlib_b1[qs] = int(g["extlib_band1"].fillna(0).max())

    # Precompute anchor vectors across all 464 queries (ALL realistic proxies!)
    anchors: dict[str, dict[str, np.ndarray]] = {
        "sanpier_6P_cv": {},
        "sanpier_6P_fn": {},
        "sanpier_6P_pop": {},
        "weak_v4g_pure": {},
        "weak_v4g_hyb": {},
        "V10_cv": {},
        "V10_final": {},
    }
    for qs, idxs, _, _, mg, _ in q_groups:
        g = df.iloc[idxs]
        zv10_cv = z1d(g["jnliang_v10_cv"].to_numpy())
        zv10_fn = z1d(g["jnliang_v10"].to_numpy())
        zgl = z1d(g["glacier_posneg"].to_numpy())
        zice = z1d(g["iceberg_posneg"].to_numpy())
        zpop = g["pop_z"].to_numpy(dtype=np.float64)
        fp_raw = g["fpnet_fold0"].to_numpy(dtype=np.float64)
        zfpb = z1d(fp_raw) if int(np.isfinite(fp_raw).sum()) >= 2 else z1d(g["s2v2_fused"].to_numpy())
        is_cov = mg in ("pos_only", "dual_mode")

        anchors["V10_cv"][qs] = zv10_cv
        anchors["V10_final"][qs] = zv10_fn
        anchors["sanpier_6P_cv"][qs] = (0.25 * zice + 0.25 * zgl + 0.50 * zv10_cv) if is_cov else zv10_cv
        anchors["sanpier_6P_fn"][qs] = (0.25 * zice + 0.25 * zgl + 0.50 * zv10_fn) if is_cov else zv10_fn
        anchors["sanpier_6P_pop"][qs] = (0.20 * zice + 0.20 * zgl + 0.45 * zv10_fn + 0.15 * zpop) if is_cov else (0.85 * zv10_fn + 0.15 * zpop)
        anchors["weak_v4g_pure"][qs] = 0.55 * zfpb + 0.45 * zpop
        anchors["weak_v4g_hyb"][qs] = (0.35 * zfpb + 0.25 * zpop + 0.20 * zgl + 0.20 * zice) if is_cov else (0.55 * zfpb + 0.45 * zpop)

    # ==========================================================================
    # BREAKTHROUGH A: 25-Model Hybrid Z-RRF C1 + Full-Rerank + 5-Fold Meta-Rankers
    # ==========================================================================
    print("\n" + "=" * 105)
    print("BREAKTHROUGH A1: 25-MODEL MODE-AWARE HYBRID Z-RRF (exact rerank_multi_hybrid_zrrf_v10)")
    print("=" * 105, flush=True)

    # Prebuild per-query score dicts once
    dmap_cv: dict[str, dict[str, dict[str, float]]] = {}
    dmap_fn: dict[str, dict[str, dict[str, float]]] = {}
    for qs, idxs, _, _, _, _ in q_groups:
        g = df.iloc[idxs]
        smis = smis_q[qs]
        base_d = {
            "orig_gl": dict(zip(smis, g["glacier_posneg"].to_numpy(float))),
            "orig_ice": dict(zip(smis, g["iceberg_posneg"].to_numpy(float))),
            "gl_posneg": dict(zip(smis, g["glacier_posneg"].to_numpy(float))),
            "fiora_posneg": dict(zip(smis, g["fiora_v2_hyb"].to_numpy(float))),
            "ice_posneg": dict(zip(smis, g["iceberg_posneg"].to_numpy(float))),
            "isomercross": dict(zip(smis, g["isomercross_pro"].to_numpy(float))),
            "s2fp_10226": dict(zip(smis, g["s2v2_fused"].to_numpy(float))),
            "ultrams_10226": dict(zip(smis, g["ulv2_fused"].to_numpy(float))),
            "dreams_10226": dict(zip(smis, g["dreams_10226_fused"].to_numpy(float))),
            "ace_msalign_v4": dict(zip(smis, g["ace_msalign_v4_allpol_hyb_strict"].to_numpy(float))),
            "ace_msalign_v4v3": dict(zip(smis, g["ace_msalign_v4v3_z"].to_numpy(float))),
            "pretrained_msalign": dict(zip(smis, g["msalign_plus_z"].to_numpy(float))),
            "ace_fragcross_s2": dict(zip(smis, g["ace_fragcross_s2_strict"].to_numpy(float))),
            "ace_fragcross_s1": dict(zip(smis, g["ace_fragcross_s1_strict"].to_numpy(float))),
        }
        for cm in COSMO_COLS:
            base_d[cm] = dict(zip(smis, g[cm].to_numpy(float)))
        d1_q = dict(base_d)
        v10cv_d = dict(zip(smis, g["jnliang_v10_cv"].to_numpy(float)))
        for k in ("v10", "v9", "cp", "v11"):
            d1_q[k] = v10cv_d
        dmap_cv[qs] = d1_q

        d2_q = dict(base_d)
        v10fn_d = dict(zip(smis, g["jnliang_v10"].to_numpy(float)))
        for k in ("v10", "v9", "cp", "v11"):
            d2_q[k] = v10fn_d
        dmap_fn[qs] = d2_q

    def eval_25m_zrrf(fc_alpha_by_mode: dict[str, float], s2_ratio: float = 0.75) -> dict[str, Any]:
        res = {}
        for aname, use_fn in (("sanpier_6P_cv", False), ("weak_v4g_pure", False), ("V10_cv", False), ("V10_final", True)):
            dm_src = dmap_fn if use_fn else dmap_cv
            c1_all, c1_enp, fl_all, fl_enp = [], [], [], []
            by_mc1, by_mfl = defaultdict(list), defaultdict(list)
            for qs, idxs, t_loc, pnl, mg, _ in q_groups:
                smis = smis_q[qs]
                true_s = smis[t_loc]
                base = anchors[aname][qs]
                ob = np.argsort(-base, kind="mergesort")
                cur_L = [smis[int(i)] for i in ob[:25]]
                w23 = av11.select_v11_23model_weights(mg, cfg_fusion=cfg11["fusion"], cfg_cosmo=cfg11["cosmorin_neon"], has_cosmorin=True, has_msalign=True)
                afc = float(fc_alpha_by_mode.get(mg, 0.0))
                wmap = {k: v * (1.0 - afc) for k, v in w23.items()}
                if afc > 0.0:
                    wmap["ace_fragcross_s2"] = afc * s2_ratio
                    if s2_ratio < 1.0:
                        wmap["ace_fragcross_s1"] = afc * (1.0 - s2_ratio)
                dmap = dm_src[qs]
                sdicts, lams = [], []
                for nm, w in wmap.items():
                    if w > 0.0 and nm in dmap:
                        sdicts.append(dmap[nm])
                        lams.append(w)

                # C1 (KEEP1=True)
                tail = cur_L[1:]
                ord_t = av10.rerank_multi_hybrid_zrrf_v10(
                    tail, [1.0 / (i + 2) for i in range(len(tail))], ["F"] * len(tail),
                    sdicts, lams, top_n=len(tail), min_covered=2,
                    rrf_alpha=0.25, k_rrf=4.0, weighted_rrf=True, sig_scale=1.55, unit_var_lin=False,
                )
                re_c1 = [cur_L[0]] + [tail[i] for i in ord_t]
                rk1 = (re_c1.index(true_s) + 1) if true_s in re_c1 else 999
                m1 = 1.0 / rk1 if rk1 <= 25 else 0.0

                # Full Rerank (KEEP1=False)
                ord_f = av10.rerank_multi_hybrid_zrrf_v10(
                    cur_L, [1.0 / (i + 1) for i in range(len(cur_L))], ["F"] * len(cur_L),
                    sdicts, lams, top_n=len(cur_L), min_covered=2,
                    rrf_alpha=0.25, k_rrf=4.0, weighted_rrf=True, sig_scale=1.55, unit_var_lin=False,
                )
                re_fl = [cur_L[i] for i in ord_f]
                rkf = (re_fl.index(true_s) + 1) if true_s in re_fl else 999
                mf = 1.0 / rkf if rkf <= 25 else 0.0

                c1_all.append(m1); fl_all.append(mf); by_mc1[mg].append(m1); by_mfl[mg].append(mf)
                if pnl == "val_enveda_np":
                    c1_enp.append(m1); fl_enp.append(mf)
            res[aname] = {
                "c464_c1": round(float(np.mean(c1_all)), 5),
                "enp241_c1": round(float(np.mean(c1_enp)), 5),
                "c464_full": round(float(np.mean(fl_all)), 5),
                "enp241_full": round(float(np.mean(fl_enp)), 5),
                "by_mode_c1": {k: round(float(np.mean(v)), 5) for k, v in sorted(by_mc1.items())},
                "by_mode_full": {k: round(float(np.mean(v)), 5) for k, v in sorted(by_mfl.items())},
            }
        return res

    zrrf_base = eval_25m_zrrf({"pos_only": 0.0, "dual_mode": 0.0, "neg_only": 0.0, "na_k": 0.0})
    print("[v11a 23-Model Hybrid Z-RRF Baseline]:")
    for an, r in zrrf_base.items():
        print(f"  {an:15s} | C1: c464={r['c464_c1']:.5f} enp={r['enp241_c1']:.5f} | Full: c464={r['c464_full']:.5f} enp={r['enp241_full']:.5f} | modes_full={r['by_mode_full']}", flush=True)

    # Per-mode sweep of fragcross alpha
    zrrf_sweep = {"baseline_23m": zrrf_base, "configs": {}}
    test_cfgs = [
        ("u04_s2", {"pos_only": 0.04, "dual_mode": 0.04, "neg_only": 0.04, "na_k": 0.04}, 1.0),
        ("u06_s2", {"pos_only": 0.06, "dual_mode": 0.06, "neg_only": 0.06, "na_k": 0.06}, 1.0),
        ("u08_bl", {"pos_only": 0.08, "dual_mode": 0.08, "neg_only": 0.08, "na_k": 0.08}, 0.75),
        ("mode_p06_d06_n03_k00", {"pos_only": 0.06, "dual_mode": 0.06, "neg_only": 0.03, "na_k": 0.00}, 0.75),
        ("mode_p08_d08_n04_k00", {"pos_only": 0.08, "dual_mode": 0.08, "neg_only": 0.04, "na_k": 0.00}, 0.75),
        ("mode_p08_d10_n04_k00", {"pos_only": 0.08, "dual_mode": 0.10, "neg_only": 0.04, "na_k": 0.00}, 0.75),
        ("mode_p10_d10_n05_k00", {"pos_only": 0.10, "dual_mode": 0.10, "neg_only": 0.05, "na_k": 0.00}, 0.75),
        ("mode_p06_d08_n00_k00", {"pos_only": 0.06, "dual_mode": 0.08, "neg_only": 0.00, "na_k": 0.00}, 0.75),
        ("mode_p10_d12_n00_k00", {"pos_only": 0.10, "dual_mode": 0.12, "neg_only": 0.00, "na_k": 0.00}, 0.75),
    ]
    for cname, amap, s2r in test_cfgs:
        r = eval_25m_zrrf(amap, s2_ratio=s2r)
        zrrf_sweep["configs"][cname] = {"alpha": amap, "s2_ratio": s2r, "results": r}
        r6 = r["sanpier_6P_cv"]; b6 = zrrf_base["sanpier_6P_cv"]
        rw = r["weak_v4g_pure"]; bw = zrrf_base["weak_v4g_pure"]
        print(
            f"  {cname:22s} | 6P_C1={r6['c464_c1']:.5f}({r6['c464_c1']-b6['c464_c1']:+.5f}) enp={r6['enp241_c1']:.5f}({r6['enp241_c1']-b6['enp241_c1']:+.5f}) | "
            f"Full: c464={r6['c464_full']:.5f}({r6['c464_full']-b6['c464_full']:+.5f}) enp={r6['enp241_full']:.5f}({r6['enp241_full']-b6['enp241_full']:+.5f}) | "
            f"Weak_C1={rw['c464_c1']:.5f}({rw['c464_c1']-bw['c464_c1']:+.5f})",
            flush=True,
        )

    # ==========================================================================
    # BREAKTHROUGH A2: Strict 5-Fold OOF Listwise Meta-Rankers
    # ==========================================================================
    print("\n" + "=" * 105)
    print("BREAKTHROUGH A2: STRICT 5-FOLD true_ik14 ZERO-LEAK OOF ACE-METARANKER BENCHMARK")
    print("=" * 105, flush=True)

    X_all, fnames = build_feature_matrix(df, q_groups)
    y_all = df["is_true"].to_numpy(dtype=np.int32)
    f_idx_map = {fn: i for i, fn in enumerate(fnames)}

    # Compact leak-free linear feature subset (22 features -> ultra-low variance on 464 queries!)
    lin_cols = [
        "z_v10_cv", "z_gl", "z_fi", "z_ice", "z_icx",
        "z_s2fp", "z_ums", "z_drm", "z_cos8", "z_cos_fd2",
        "z_ma_v4", "z_ma_sup", "z_fc_s2", "z_fc_s1",
        "raw_gl_dmax", "raw_fi_dmax", "n_fam_top1_7", "fam7_z_min",
        "tan_mean_v11_top5",
        "z_gl_x_neg", "z_fi_x_neg", "z_v10_x_nak", "z_cos8_x_neg", "z_ma_x_pos", "z_fc_x_pos", "z_fc_x_dual",
    ]
    lin_idx = [f_idx_map[c] for c in lin_cols]

    # 25-model linear composite baseline (no ML fitting!)
    sc_v11a = df["v11a_23m_z"].to_numpy(dtype=np.float64)
    sc_v12_lin = np.zeros(len(df), dtype=np.float64)
    fc_a_best = {"pos_only": 0.08, "dual_mode": 0.08, "neg_only": 0.04, "na_k": 0.00}
    for qs, idxs, _, _, mg, _ in q_groups:
        a = fc_a_best[mg]
        z11 = df["v11a_23m_z"].iloc[idxs].to_numpy(float)
        zfc = df["ace_fragcross_z"].iloc[idxs].to_numpy(float)
        sc_v12_lin[idxs] = z1d((1.0 - a) * z11 + a * zfc)

    oof_pl_lin = np.zeros(len(df), dtype=np.float64)
    oof_lgbm = np.zeros(len(df), dtype=np.float64)
    oof_cat = np.zeros(len(df), dtype=np.float64)
    pl_weights_folds = []

    for val_f in range(5):
        tr_qs = [qg for qg in q_groups if qg[5] != val_f]
        va_qs = [qg for qg in q_groups if qg[5] == val_f]

        # Build contiguous train/val arrays & group sizes
        tr_rows = np.concatenate([qg[1] for qg in tr_qs])
        va_rows = np.concatenate([qg[1] for qg in va_qs])
        tr_grp_sz = [len(qg[1]) for qg in tr_qs]
        va_grp_sz = [len(qg[1]) for qg in va_qs]

        # 1. Plackett-Luce Listwise Softmax Linear Ranker (exact convex MLE with L2=12.0!)
        X_tr_lin = X_all[:, lin_idx]
        tr_pl_g = [(qg[1], qg[2]) for qg in tr_qs]
        w_pl = fit_listwise_pl_linear(X_tr_lin, tr_pl_g, l2_reg=12.0)
        pl_weights_folds.append(w_pl)
        for qg in va_qs:
            oof_pl_lin[qg[1]] = z1d(X_tr_lin[qg[1]] @ w_pl)

        # 2. Strongly-Regularized LightGBM LambdaRank (shallow depth=3, num_leaves=6, strong L2!)
        lgb_tr = lgb.Dataset(X_all[tr_rows], label=y_all[tr_rows], group=tr_grp_sz, feature_name=fnames)
        params_lgb = {
            "objective": "lambdarank",
            "metric": "ndcg",
            "ndcg_eval_at": [1, 5],
            "learning_rate": 0.025,
            "num_leaves": 6,
            "max_depth": 3,
            "min_child_samples": 35,
            "subsample": 0.80,
            "subsample_freq": 1,
            "colsample_bytree": 0.60,
            "reg_alpha": 2.0,
            "reg_lambda": 15.0,
            "verbose": -1,
            "seed": 2026 + val_f,
            "n_jobs": 4,
        }
        bst = lgb.train(params_lgb, lgb_tr, num_boost_round=160)
        pred_va_lgb = bst.predict(X_all[va_rows])
        pos = 0
        for qg in va_qs:
            k = len(qg[1])
            oof_lgbm[qg[1]] = z1d(pred_va_lgb[pos : pos + k])
            pos += k

        # 3. Strongly-Regularized CatBoost QuerySoftMax Ranker (depth=4, l2=25.0!)
        tr_gids = np.repeat(np.arange(len(tr_qs)), tr_grp_sz)
        va_gids = np.repeat(np.arange(len(va_qs)), va_grp_sz)
        tr_pool = Pool(data=X_all[tr_rows], label=y_all[tr_rows].astype(np.float32), group_id=tr_gids)
        va_pool = Pool(data=X_all[va_rows], group_id=va_gids)
        cb = CatBoostRanker(
            loss_function="QuerySoftMax",
            iterations=220,
            learning_rate=0.03,
            depth=4,
            l2_leaf_reg=25.0,
            random_seed=2026 + val_f,
            verbose=False,
            thread_count=4,
        )
        cb.fit(tr_pool)
        pred_va_cb = cb.predict(va_pool)
        pos = 0
        for qg in va_qs:
            k = len(qg[1])
            oof_cat[qg[1]] = z1d(pred_va_cb[pos : pos + k])
            pos += k

    # Blended OOF Meta-Ranker variants (strictly OOF!)
    oof_meta_pl_lin = np.zeros(len(df), dtype=np.float64)
    oof_meta_gbdt = np.zeros(len(df), dtype=np.float64)
    oof_meta_super = np.zeros(len(df), dtype=np.float64)
    for _, idxs, _, _, _, _ in q_groups:
        oof_meta_pl_lin[idxs] = z1d(0.50 * sc_v12_lin[idxs] + 0.50 * oof_pl_lin[idxs])
        oof_meta_gbdt[idxs] = z1d(0.50 * oof_lgbm[idxs] + 0.50 * oof_cat[idxs])
        oof_meta_super[idxs] = z1d(0.45 * oof_pl_lin[idxs] + 0.30 * sc_v12_lin[idxs] + 0.15 * oof_cat[idxs] + 0.10 * oof_lgbm[idxs])

    df["oof_v12_lin_z"] = sc_v12_lin
    df["oof_meta_pl_lin_z"] = oof_pl_lin
    df["oof_meta_lgbm_z"] = oof_lgbm
    df["oof_meta_cat_z"] = oof_cat
    df["oof_meta_super_z"] = oof_meta_super

    # Save exact 5-fold averaged Plackett-Luce linear ranker artifact (zero-dependency Kaggle inference!)
    pl_w_mean = np.mean(pl_weights_folds, axis=0)
    pl_artifact = {
        "version": "ace_v12_pl_linear_v1",
        "feature_names": lin_cols,
        "weights_mean": [round(float(x), 6) for x in pl_w_mean],
        "weights_per_fold": [[round(float(x), 6) for x in wf] for wf in pl_weights_folds],
    }
    (OUT_DIR / "ace_v12_listwise_ranker.json").write_text(json.dumps(pl_artifact, indent=2))
    print("\n[Top Plackett-Luce 5-Fold Mean Weights]:")
    for fn, wv in sorted(zip(lin_cols, pl_w_mean), key=lambda x: -abs(x[1]))[:14]:
        print(f"    {fn:20s}: {wv:+.4f}", flush=True)

    meta_results: dict[str, Any] = {}
    print("\n[FULL-RERANK (KEEP1=False) vs C1 (KEEP1=True on sanpier_6P_cv) — STRICT 5-FOLD OOF]:")
    for nm, vec in (
        ("v11a_23m_linear", sc_v11a),
        ("v12_25m_linear", sc_v12_lin),
        ("M1_PL_Listwise_Linear", oof_pl_lin),
        ("M2_LGBM_LambdaRank", oof_lgbm),
        ("M3_CatBoost_QuerySoftMax", oof_cat),
        ("M4_GBDT_Blend(LGB+CB)", oof_meta_gbdt),
        ("M5_PL+v12Linear_50_50", oof_meta_pl_lin),
        ("M6_Ace_MetaRanker_Super", oof_meta_super),
    ):
        mf = compute_mrr_metrics(df, vec, q_groups)
        mc1_6p = eval_c1_keep1(df, vec, anchors["sanpier_6P_cv"], q_groups)
        mc1_wk = eval_c1_keep1(df, vec, anchors["weak_v4g_pure"], q_groups)
        meta_results[nm] = {"full_rerank": mf, "c1_6p_cv": mc1_6p, "c1_weak_pure": mc1_wk}
        print(
            f"  {nm:26s} | FULL: c464={mf['c464_mrr']:.5f} (R1={mf['c464_r1']:.4f}) enp={mf['enp241_mrr']:.5f} c223={mf['c223_mrr']:.5f} | "
            f"modes={mf['by_mode']} | C1_6P={mc1_6p['c464_mrr']:.5f} C1_WK={mc1_wk['c464_mrr']:.5f}",
            flush=True,
        )

    # ==========================================================================
    # BREAKTHROUGH B: 7-FAMILY CALIBRATED RANK-1 UNLOCK (COVERED + WEAK + BLIND)
    # ==========================================================================
    print("\n" + "=" * 105)
    print("BREAKTHROUGH B: 7-FAMILY CALIBRATED RANK-1 UNLOCK — PARETO AUDIT (COVERED / WEAK / BLIND)")
    print("=" * 105, flush=True)

    # Use our strictly OOF Meta-Ranker (`oof_meta_super`) as the challenger selector!
    # Also compare `sc_v12_lin` vs `oof_meta_super`!
    def build_swap_dataset(
        anchor_name: str,
        subset_mode: str,  # "COVERED" (pos+dual), "BLIND" (neg+nak), "ALL"
        ranker_vec: np.ndarray,
        lib_guard: float | None = 0.825,
    ) -> list[dict[str, Any]]:
        rows = []
        for qs, idxs, t_loc, pnl, mg, fld in q_groups:
            is_cov = mg in ("pos_only", "dual_mode")
            if subset_mode == "COVERED" and not is_cov:
                continue
            if subset_mode == "BLIND" and is_cov:
                continue

            g = df.iloc[idxs]
            base = anchors[anchor_name][qs]
            ob = np.argsort(-base, kind="mergesort")
            r1 = int(ob[0])
            rkb = int(np.where(ob == t_loc)[0][0]) + 1
            mb = 1.0 / rkb if rkb <= 25 else 0.0

            # Guard check
            guarded = False
            if lib_guard is not None:
                if q_extlib_b1[qs] == 1 or q_lib_max[qs] >= lib_guard:
                    guarded = True

            sc = ranker_vec[idxs]
            probs = softmax_np(sc, temp=0.50)
            k = len(idxs)
            if k < 2:
                continue
            best_c = int(np.argmax(sc))
            if best_c == r1:
                # Pick runner-up challenger for completeness? No: only swap if ensemble prefers chal != r1!
                rows.append({
                    "qid": qs, "panel": pnl, "mode": mg, "fold": fld,
                    "mb": mb, "mn": mb, "dm": 0.0, "has_chal": False, "guarded": guarded,
                })
                continue

            new_ord = [best_c, r1] + [int(x) for x in ob[1:] if int(x) != best_c]
            rkn = (new_ord.index(t_loc) + 1) if t_loc in new_ord else 999
            mn = 1.0 / rkn if rkn <= 25 else 0.0

            # Compute 7-family deltas (challenger - anchor R1)
            zgl = z1d(g["glacier_posneg"].to_numpy())
            zfi = z1d(g["fiora_v2_hyb"].to_numpy())
            zice = z1d(g["iceberg_posneg"].to_numpy())
            zfp3 = g["fp3_10226_z"].to_numpy(dtype=np.float64)
            zcos = g["cosmo_8arch_z"].to_numpy(dtype=np.float64)
            zma = g["ace_msalign_super_z"].to_numpy(dtype=np.float64)
            zfc = g["ace_fragcross_z"].to_numpy(dtype=np.float64)
            zv10 = z1d(g["jnliang_v10_cv"].to_numpy())
            zicx = z1d(g["isomercross_pro"].to_numpy())

            rgl = np.nan_to_num(g["glacier_posneg"].to_numpy(dtype=np.float64), nan=0.0)
            rfi = np.nan_to_num(g["fiora_v2_hyb"].to_numpy(dtype=np.float64), nan=0.0)
            rice = np.nan_to_num(g["iceberg_posneg"].to_numpy(dtype=np.float64), nan=0.0)

            dz_gl = float(zgl[best_c] - zgl[r1])
            dz_fi = float(zfi[best_c] - zfi[r1])
            dz_ice = float(zice[best_c] - zice[r1]) if is_cov else 0.0
            dz_fp3 = float(zfp3[best_c] - zfp3[r1])
            dz_cos = float(zcos[best_c] - zcos[r1])
            dz_ma = float(zma[best_c] - zma[r1])
            dz_fc = float(zfc[best_c] - zfc[r1])
            dz_v10 = float(zv10[best_c] - zv10[r1])
            dz_icx = float(zicx[best_c] - zicx[r1]) if is_cov else 0.0
            dz_sc = float(sc[best_c] - sc[r1])
            p_gap = float(probs[best_c] - probs[r1])

            fwd_gap = (dz_gl + dz_fi + dz_ice) / 3.0 if is_cov else 0.5 * (dz_gl + dz_fi)
            min_fwd = min(dz_gl, dz_fi)

            # 7 genuinely orthogonal families (no anchor V10 inside!)
            # 1:GLACIER, 2:FIORA_v2, 3:ICEBERG (cov) / V10 (blind), 4:FP3_10226, 5:Cosmo8, 6:Ace-MSAlign+, 7:Ace-FragCross-GNN
            fam7_dzs = [dz_gl, dz_fi, dz_ice if is_cov else dz_v10, dz_fp3, dz_cos, dz_ma, dz_fc]
            n_fam_pos = sum(1 for x in fam7_dzs if x > 0.0)
            n_fam_strong = sum(1 for x in fam7_dzs if x > 0.15)
            # Also 6-fam excluding FragCross (for exact A/B ablation of FragCross!)
            fam6_dzs = fam7_dzs[:6]
            n_fam6_pos = sum(1 for x in fam6_dzs if x > 0.0)

            # Tanimoto between anchor R1 and challenger
            m1 = Chem.MolFromSmiles(smis_q[qs][r1])
            m2 = Chem.MolFromSmiles(smis_q[qs][best_c])
            gen_t = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
            tan_r1_c = float(DataStructs.TanimotoSimilarity(gen_t.GetFingerprint(m1), gen_t.GetFingerprint(m2))) if (m1 and m2) else 0.5

            feat_vec = np.array([
                p_gap, float(probs[best_c]), float(probs[r1]), dz_sc,
                dz_gl, dz_fi, dz_ice, dz_fp3, dz_cos, dz_ma, dz_fc, dz_v10, dz_icx,
                fwd_gap, min_fwd, float(min(fam7_dzs)),
                n_fam_pos / 7.0, n_fam_strong / 7.0,
                float(rgl[r1]), float(rfi[r1]), float(rgl[best_c]), float(rfi[best_c]),
                float(rgl[best_c] - rgl[r1]), float(rfi[best_c] - rfi[r1]),
                tan_r1_c, math.log1p(k),
                1.0 if mg == "dual_mode" else 0.0,
                1.0 if mg == "na_k" else 0.0,
            ], dtype=np.float64)

            rows.append({
                "qid": qs, "panel": pnl, "mode": mg, "fold": fld,
                "mb": mb, "mn": mn, "dm": mn - mb, "has_chal": True, "guarded": guarded,
                "y_win": 1 if (mn > mb + 1e-12) else 0,
                "y_loss": 1 if (mn < mb - 1e-12) else 0,
                "p_gap": p_gap, "dz_sc": dz_sc, "fwd_gap": fwd_gap, "min_fwd": min_fwd,
                "dz_gl": dz_gl, "dz_fi": dz_fi, "dz_ice": dz_ice, "dz_ma": dz_ma, "dz_fc": dz_fc,
                "dz_cos": dz_cos, "dz_fp3": dz_fp3, "dz_v10": dz_v10,
                "raw_r1_gl": float(rgl[r1]), "raw_r1_fi": float(rfi[r1]),
                "raw_c_gl": float(rgl[best_c]), "raw_c_fi": float(rfi[best_c]),
                "n_fam7": n_fam_pos, "n_fam7_strong": n_fam_strong, "n_fam6": n_fam6_pos,
                "tan_r1_c": tan_r1_c,
                "x": feat_vec,
            })
        return rows

    SWAP_FNAMES = [
        "p_gap", "p_chal", "p_lead", "dz_sc",
        "dz_gl", "dz_fi", "dz_ice", "dz_fp3", "dz_cos", "dz_ma", "dz_fc", "dz_v10", "dz_icx",
        "fwd_gap", "min_fwd", "min_fam7_dz",
        "frac_fam7_pos", "frac_fam7_strong",
        "raw_r1_gl", "raw_r1_fi", "raw_c_gl", "raw_c_fi",
        "raw_d_gl", "raw_d_fi",
        "tan_r1_c", "log_n_cands", "is_dual", "is_nak",
    ]

    def summarize_swaps(rows: list[dict[str, Any]], fire_mask: np.ndarray) -> dict[str, Any]:
        n_tot = len(rows)
        w = l = neu = fired = 0
        dm_all = 0.0
        dm_enp, n_enp = 0.0, 0
        dm_223, n_223 = 0.0, 0
        dm_mode: dict[str, float] = defaultdict(float)
        n_mode: dict[str, int] = defaultdict(int)
        dm_fold: dict[int, float] = defaultdict(float)
        n_fold: dict[int, int] = defaultdict(int)

        for i, r in enumerate(rows):
            n_mode[r["mode"]] += 1
            n_fold[r["fold"]] += 1
            if r["panel"] == "val_enveda_np":
                n_enp += 1
            else:
                n_223 += 1
            if fire_mask[i]:
                fired += 1
                dm = r["dm"]
                dm_all += dm
                dm_mode[r["mode"]] += dm
                dm_fold[r["fold"]] += dm
                if r["panel"] == "val_enveda_np":
                    dm_enp += dm
                else:
                    dm_223 += dm
                if dm > 1e-12:
                    w += 1
                elif dm < -1e-12:
                    l += 1
                else:
                    neu += 1
        wr = w / (w + l) if (w + l) > 0 else 1.0
        fold_dm = {f"f{k}": round(dm_fold[k] / max(n_fold[k], 1), 5) for k in sorted(n_fold.keys())}
        n_neg_folds = sum(1 for v in fold_dm.values() if v < -1e-9)
        worst_fold = min(fold_dm.values()) if fold_dm else 0.0
        return {
            "n_sub": n_tot,
            "fired": fired, "W": w, "L": l, "N": neu,
            "WR": round(wr, 4),
            "dMRR_sub": round(dm_all / max(n_tot, 1), 5),
            "dMRR_c464": round(dm_all / 464.0, 5),
            "dMRR_enp": round(dm_enp / max(n_enp, 1), 5) if n_enp else 0.0,
            "dMRR_c223": round(dm_223 / max(n_223, 1), 5) if n_223 else 0.0,
            "by_mode_dMRR": {k: round(dm_mode[k] / max(n_mode[k], 1), 5) for k in sorted(n_mode.keys())},
            "by_fold_dMRR": fold_dm,
            "n_neg_folds": n_neg_folds,
            "worst_fold_dMRR": round(worst_fold, 5),
        }

    def train_oof_swap_classifier(rows: list[dict[str, Any]], reg_c: float = 0.5) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        """Strict 5-fold true_ik14 OOF Swap Probability Classifier P(chal beats R1)."""
        p_lr = np.zeros(len(rows), dtype=np.float64)
        p_gb = np.zeros(len(rows), dtype=np.float64)
        p_bl = np.zeros(len(rows), dtype=np.float64)
        cand_idxs = [i for i, r in enumerate(rows) if r["has_chal"]]
        if len(cand_idxs) < 20:
            return p_lr, p_gb, p_bl, {}

        X_c = np.vstack([rows[i]["x"] for i in cand_idxs])
        # Binary target: strictly 1 if swap WINS (mn > mb), 0 otherwise (losses + neutrals treated as 0 -> high precision!)
        y_c = np.array([rows[i]["y_win"] for i in cand_idxs], dtype=np.int32)
        f_c = np.array([rows[i]["fold"] for i in cand_idxs], dtype=np.int32)

        for vf in range(5):
            tr = f_c != vf
            va = f_c == vf
            if tr.sum() < 10 or va.sum() == 0 or len(np.unique(y_c[tr])) < 2:
                continue
            sc = StandardScaler()
            X_tr_s = sc.fit_transform(X_c[tr])
            X_va_s = sc.transform(X_c[va])

            clf_lr = LogisticRegression(C=reg_c, max_iter=500, class_weight=None)
            clf_lr.fit(X_tr_s, y_c[tr])
            pr_lr = clf_lr.predict_proba(X_va_s)[:, 1]

            clf_gb = GradientBoostingClassifier(
                n_estimators=45, learning_rate=0.05, max_depth=2, min_samples_leaf=8, subsample=0.8, random_state=2026 + vf
            )
            clf_gb.fit(X_tr_s, y_c[tr])
            pr_gb = clf_gb.predict_proba(X_va_s)[:, 1]

            va_orig = [cand_idxs[j] for j in np.where(va)[0]]
            for loc_j, orig_i in enumerate(va_orig):
                p_lr[orig_i] = pr_lr[loc_j]
                p_gb[orig_i] = pr_gb[loc_j]
                p_bl[orig_i] = 0.60 * pr_lr[loc_j] + 0.40 * pr_gb[loc_j]

        # Fit full artifact on all cand_idxs for deployment inspection
        sc_full = StandardScaler()
        X_fs = sc_full.fit_transform(X_c)
        lr_full = LogisticRegression(C=reg_c, max_iter=500).fit(X_fs, y_c)
        art = {
            "feature_names": SWAP_FNAMES,
            "n_pairs": len(cand_idxs),
            "n_wins": int(y_c.sum()),
            "scaler_mean": [round(float(x), 6) for x in sc_full.mean_],
            "scaler_std": [round(float(x), 6) for x in sc_full.scale_],
            "lr_coef": [round(float(x), 6) for x in lr_full.coef_[0]],
            "lr_intercept": round(float(lr_full.intercept_[0]), 6),
        }
        return p_lr, p_gb, p_bl, art

    breakthrough_b_report: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # REGIME 1: COVERED NONWEAK (sanpier_6P_cv, sanpier_6P_fn, sanpier_6P_pop)
    # ------------------------------------------------------------------
    print("\n--- REGIME 1: COVERED NONWEAK (pos_only + dual_mode = 295 queries, lib_guard=0.825) ---")
    breakthrough_b_report["covered"] = {}
    for anc_name in ("sanpier_6P_cv", "sanpier_6P_fn", "sanpier_6P_pop"):
        rows_cov = build_swap_dataset(anc_name, "COVERED", oof_meta_super, lib_guard=0.825)
        p_lr, p_gb, p_bl, art = train_oof_swap_classifier(rows_cov, reg_c=0.35)
        if anc_name == "sanpier_6P_cv":
            (OUT_DIR / "ace_v12_swap_clf_covered.json").write_text(json.dumps(art, indent=2))
        n_cand = sum(1 for r in rows_cov if r["has_chal"] and not r["guarded"])
        n_win = sum(1 for r in rows_cov if r["has_chal"] and not r["guarded"] and r["y_win"] == 1)
        print(f"\n  [Anchor={anc_name}] unguarded chal_mols={n_cand}/295 (true wins available={n_win})", flush=True)

        pareto = []
        # A. 7-Family Consensus Rules (6-fam vs 7-fam ablation!)
        rule_specs = [
            ("6fam_noFC(f>=5,tp=.45,tf=.70)", lambda r, i: r["has_chal"] and not r["guarded"] and r["n_fam6"] >= 5 and r["p_gap"] >= 0.45 and r["fwd_gap"] >= 0.70 and r["dz_gl"] >= 0.30 and r["dz_fi"] >= 0.30),
            ("7fam_ruleA(f>=6,tp=.40,tf=.60,fc>0)", lambda r, i: r["has_chal"] and not r["guarded"] and r["n_fam7"] >= 6 and r["p_gap"] >= 0.40 and r["fwd_gap"] >= 0.60 and r["dz_gl"] >= 0.30 and r["dz_fi"] >= 0.30 and r["dz_fc"] > 0.0),
            ("7fam_ruleB(f>=6,tp=.50,tf=.75,fc>0)", lambda r, i: r["has_chal"] and not r["guarded"] and r["n_fam7"] >= 6 and r["p_gap"] >= 0.50 and r["fwd_gap"] >= 0.75 and r["dz_gl"] >= 0.35 and r["dz_fi"] >= 0.35 and r["dz_fc"] > 0.0),
            ("7fam_ruleC(f==7,tp=.35,tf=.50)", lambda r, i: r["has_chal"] and not r["guarded"] and r["n_fam7"] == 7 and r["p_gap"] >= 0.35 and r["fwd_gap"] >= 0.50 and r["dz_gl"] >= 0.25 and r["dz_fi"] >= 0.25),
            ("7fam_ruleD(f==7,tp=.45,tf=.65)", lambda r, i: r["has_chal"] and not r["guarded"] and r["n_fam7"] == 7 and r["p_gap"] >= 0.45 and r["fwd_gap"] >= 0.65 and r["dz_gl"] >= 0.30 and r["dz_fi"] >= 0.30),
            ("7fam_rawGuard(f>=6,r1_fwd<.55,c_fwd>.50)", lambda r, i: r["has_chal"] and not r["guarded"] and r["n_fam7"] >= 6 and r["p_gap"] >= 0.35 and r["fwd_gap"] >= 0.65 and r["raw_r1_gl"] < 0.55 and r["raw_r1_fi"] < 0.55 and (0.5*(r["raw_c_gl"]+r["raw_c_fi"])) >= 0.45),
            ("OOF_Clf_LR(p>=.65,f>=5)", lambda r, i: r["has_chal"] and not r["guarded"] and p_lr[i] >= 0.65 and r["n_fam7"] >= 5 and r["fwd_gap"] >= 0.40),
            ("OOF_Clf_LR(p>=.75,f>=5)", lambda r, i: r["has_chal"] and not r["guarded"] and p_lr[i] >= 0.75 and r["n_fam7"] >= 5 and r["fwd_gap"] >= 0.40),
            ("OOF_Clf_LR(p>=.80,f>=6)", lambda r, i: r["has_chal"] and not r["guarded"] and p_lr[i] >= 0.80 and r["n_fam7"] >= 6 and r["fwd_gap"] >= 0.40),
            ("OOF_Clf_BL(p>=.65,f>=5)", lambda r, i: r["has_chal"] and not r["guarded"] and p_bl[i] >= 0.65 and r["n_fam7"] >= 5 and r["fwd_gap"] >= 0.40),
            ("OOF_Clf_BL(p>=.75,f>=5)", lambda r, i: r["has_chal"] and not r["guarded"] and p_bl[i] >= 0.75 and r["n_fam7"] >= 5 and r["fwd_gap"] >= 0.40),
            ("OOF_Clf_BL(p>=.80,f>=6)", lambda r, i: r["has_chal"] and not r["guarded"] and p_bl[i] >= 0.80 and r["n_fam7"] >= 6 and r["fwd_gap"] >= 0.40),
        ]
        for label, fn in rule_specs:
            fm = np.array([fn(r, i) for i, r in enumerate(rows_cov)], dtype=bool)
            s = summarize_swaps(rows_cov, fm)
            s["rule"] = label
            pareto.append(s)
            print(
                f"    {label:40s} | fire={s['fired']:2d} {s['W']:2d}W/{s['L']:2d}L/{s['N']:1d}N WR={s['WR']:.3f} | "
                f"dMRR_cov={s['dMRR_sub']:+.5f} (c464={s['dMRR_c464']:+.5f}, enp={s['dMRR_enp']:+.5f}, 223={s['dMRR_c223']:+.5f}) | "
                f"negF={s['n_neg_folds']} worstF={s['worst_fold_dMRR']:+.5f}",
                flush=True,
            )
        breakthrough_b_report["covered"][anc_name] = pareto

    # ------------------------------------------------------------------
    # REGIME 2: WEAK / RESTPOS (weak_v4g_pure & weak_v4g_hyb, 295 covered queries)
    # ------------------------------------------------------------------
    print("\n--- REGIME 2: WEAK / RESTPOS (pos_only + dual_mode = 295 queries, lib_guard=0.825) ---")
    breakthrough_b_report["weak"] = {}
    for anc_name in ("weak_v4g_pure", "weak_v4g_hyb"):
        rows_wk = build_swap_dataset(anc_name, "COVERED", oof_meta_super, lib_guard=0.825)
        p_lr, p_gb, p_bl, art = train_oof_swap_classifier(rows_wk, reg_c=0.35)
        if anc_name == "weak_v4g_pure":
            (OUT_DIR / "ace_v12_swap_clf_weak.json").write_text(json.dumps(art, indent=2))
        print(f"\n  [Anchor={anc_name}] unguarded chal_mols={sum(1 for r in rows_wk if r['has_chal'] and not r['guarded'])}/295", flush=True)
        pareto = []
        rule_specs = [
            ("v11b_6fam(f6>=5,tp=.50,tf=.80,glfi>=.35)", lambda r, i: r["has_chal"] and not r["guarded"] and r["n_fam6"] >= 5 and r["p_gap"] >= 0.50 and r["fwd_gap"] >= 0.80 and r["dz_gl"] >= 0.35 and r["dz_fi"] >= 0.35 and r["dz_ma"] >= 0.0),
            ("v12_7famA(f7>=6,tp=.40,tf=.65,glfi>=.30)", lambda r, i: r["has_chal"] and not r["guarded"] and r["n_fam7"] >= 6 and r["p_gap"] >= 0.40 and r["fwd_gap"] >= 0.65 and r["dz_gl"] >= 0.30 and r["dz_fi"] >= 0.30 and r["dz_fc"] >= 0.0),
            ("v12_7famB(f7>=6,tp=.45,tf=.70,glfi>=.30)", lambda r, i: r["has_chal"] and not r["guarded"] and r["n_fam7"] >= 6 and r["p_gap"] >= 0.45 and r["fwd_gap"] >= 0.70 and r["dz_gl"] >= 0.30 and r["dz_fi"] >= 0.30 and r["dz_fc"] >= 0.0),
            ("v12_7famC(f7>=6,tp=.50,tf=.75,glfi>=.35)", lambda r, i: r["has_chal"] and not r["guarded"] and r["n_fam7"] >= 6 and r["p_gap"] >= 0.50 and r["fwd_gap"] >= 0.75 and r["dz_gl"] >= 0.35 and r["dz_fi"] >= 0.35 and r["dz_fc"] >= 0.0),
            ("v12_7famD(f7==7,tp=.30,tf=.50)", lambda r, i: r["has_chal"] and not r["guarded"] and r["n_fam7"] == 7 and r["p_gap"] >= 0.30 and r["fwd_gap"] >= 0.50 and r["dz_gl"] >= 0.20 and r["dz_fi"] >= 0.20),
            ("OOF_Clf_LR(p>=.65,f>=5)", lambda r, i: r["has_chal"] and not r["guarded"] and p_lr[i] >= 0.65 and r["n_fam7"] >= 5 and r["fwd_gap"] >= 0.40),
            ("OOF_Clf_LR(p>=.75,f>=5)", lambda r, i: r["has_chal"] and not r["guarded"] and p_lr[i] >= 0.75 and r["n_fam7"] >= 5 and r["fwd_gap"] >= 0.40),
            ("OOF_Clf_LR(p>=.85,f>=5)", lambda r, i: r["has_chal"] and not r["guarded"] and p_lr[i] >= 0.85 and r["n_fam7"] >= 5 and r["fwd_gap"] >= 0.40),
            ("OOF_Clf_BL(p>=.70,f>=5)", lambda r, i: r["has_chal"] and not r["guarded"] and p_bl[i] >= 0.70 and r["n_fam7"] >= 5 and r["fwd_gap"] >= 0.40),
            ("OOF_Clf_BL(p>=.80,f>=5)", lambda r, i: r["has_chal"] and not r["guarded"] and p_bl[i] >= 0.80 and r["n_fam7"] >= 5 and r["fwd_gap"] >= 0.40),
            ("OOF_Clf_BL(p>=.85,f>=6)", lambda r, i: r["has_chal"] and not r["guarded"] and p_bl[i] >= 0.85 and r["n_fam7"] >= 6 and r["fwd_gap"] >= 0.40),
        ]
        for label, fn in rule_specs:
            fm = np.array([fn(r, i) for i, r in enumerate(rows_wk)], dtype=bool)
            s = summarize_swaps(rows_wk, fm)
            s["rule"] = label
            pareto.append(s)
            print(
                f"    {label:40s} | fire={s['fired']:2d} {s['W']:2d}W/{s['L']:2d}L/{s['N']:1d}N WR={s['WR']:.3f} | "
                f"dMRR_wk={s['dMRR_sub']:+.5f} (c464={s['dMRR_c464']:+.5f}, enp={s['dMRR_enp']:+.5f}, 223={s['dMRR_c223']:+.5f}) | "
                f"negF={s['n_neg_folds']} worstF={s['worst_fold_dMRR']:+.5f}",
                flush=True,
            )
        breakthrough_b_report["weak"][anc_name] = pareto

    # ------------------------------------------------------------------
    # REGIME 3: BLIND (ALL_BLIND 169 = neg_only + na_k on V10_cv & V10_final)
    # ------------------------------------------------------------------
    print("\n--- REGIME 3: BLIND (ALL_BLIND 169 = neg_only + na_k, lib_guard=0.825) ---")
    breakthrough_b_report["blind"] = {}
    for anc_name in ("V10_cv", "V10_final"):
        rows_bl = build_swap_dataset(anc_name, "BLIND", oof_meta_super, lib_guard=0.825)
        p_lr, p_gb, p_bl, art = train_oof_swap_classifier(rows_bl, reg_c=0.35)
        if anc_name == "V10_cv":
            (OUT_DIR / "ace_v12_swap_clf_blind.json").write_text(json.dumps(art, indent=2))
        print(f"\n  [Anchor={anc_name}] unguarded chal_mols={sum(1 for r in rows_bl if r['has_chal'] and not r['guarded'])}/169", flush=True)
        pareto = []
        rule_specs = [
            ("v11_blind(tp=.35,tf=.50,f6>=4)", lambda r, i: r["has_chal"] and not r["guarded"] and r["p_gap"] >= 0.35 and r["fwd_gap"] >= 0.50 and r["n_fam6"] >= 4),
            ("v12_blind7A(tp=.35,tf=.50,f7>=5)", lambda r, i: r["has_chal"] and not r["guarded"] and r["p_gap"] >= 0.35 and r["fwd_gap"] >= 0.50 and r["n_fam7"] >= 5),
            ("v12_blind7B(tp=.30,tf=.45,f7>=5,fc>0)", lambda r, i: r["has_chal"] and not r["guarded"] and r["p_gap"] >= 0.30 and r["fwd_gap"] >= 0.45 and r["n_fam7"] >= 5 and r["dz_fc"] > 0.0),
            ("v12_blind7C(tp=.40,tf=.55,f7>=5,fc>0)", lambda r, i: r["has_chal"] and not r["guarded"] and r["p_gap"] >= 0.40 and r["fwd_gap"] >= 0.55 and r["n_fam7"] >= 5 and r["dz_fc"] > 0.0),
            ("v12_blind7D(tp=.35,tf=.50,f7>=6)", lambda r, i: r["has_chal"] and not r["guarded"] and r["p_gap"] >= 0.35 and r["fwd_gap"] >= 0.50 and r["n_fam7"] >= 6),
            ("OOF_Clf_LR(p>=.55,tf=.40)", lambda r, i: r["has_chal"] and not r["guarded"] and p_lr[i] >= 0.55 and r["fwd_gap"] >= 0.40),
            ("OOF_Clf_LR(p>=.65,tf=.40)", lambda r, i: r["has_chal"] and not r["guarded"] and p_lr[i] >= 0.65 and r["fwd_gap"] >= 0.40),
            ("OOF_Clf_BL(p>=.55,tf=.40)", lambda r, i: r["has_chal"] and not r["guarded"] and p_bl[i] >= 0.55 and r["fwd_gap"] >= 0.40),
            ("OOF_Clf_BL(p>=.65,tf=.40)", lambda r, i: r["has_chal"] and not r["guarded"] and p_bl[i] >= 0.65 and r["fwd_gap"] >= 0.40),
        ]
        for label, fn in rule_specs:
            fm = np.array([fn(r, i) for i, r in enumerate(rows_bl)], dtype=bool)
            s = summarize_swaps(rows_bl, fm)
            s["rule"] = label
            pareto.append(s)
            print(
                f"    {label:40s} | fire={s['fired']:2d} {s['W']:2d}W/{s['L']:2d}L/{s['N']:1d}N WR={s['WR']:.3f} | "
                f"dMRR_bl={s['dMRR_sub']:+.5f} (c464={s['dMRR_c464']:+.5f}, enp={s['dMRR_enp']:+.5f}, 223={s['dMRR_c223']:+.5f}) | "
                f"negF={s['n_neg_folds']} worstF={s['worst_fold_dMRR']:+.5f}",
                flush=True,
            )
        breakthrough_b_report["blind"][anc_name] = pareto

    # Save enriched OOF table with MetaRanker predictions + full JSON report
    df.to_parquet(OUT_DIR / "oof464_all25_models.parquet", index=False)
    report = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_queries": 464,
        "n_rows": len(df),
        "cv_protocol": "5-fold StratifiedGroupKFold grouped strictly by true_ik14 (0 overlap asserted)",
        "breakthrough_a1_25m_hybrid_zrrf": zrrf_sweep,
        "breakthrough_a2_oof_meta_rankers": meta_results,
        "breakthrough_b_7fam_rank1_unlock": breakthrough_b_report,
        "elapsed_s": round(time.time() - t0, 1),
    }
    rep_p = OUT_DIR / "ace_v12_meta_report.json"
    rep_p.write_text(json.dumps(report, indent=2))
    print(f"\n[DONE] Saved full Ace v12 Meta-Ranker & Unlock report -> {rep_p} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
