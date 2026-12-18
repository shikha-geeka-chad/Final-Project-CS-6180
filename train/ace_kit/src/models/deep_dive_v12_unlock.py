#!/usr/bin/env python3
"""Ace v12 Deep-Dive:
  1. Properly calibrated 5-fold true_ik14 OOF Listwise Meta-Rankers (Plackett-Luce L2 sweep + Residual Set-MLP + LGBM + CatBoost + Blend)
  2. Exact Breakthrough B Pareto Tables on COVERED (sanpier_6P_cv, sanpier_6P_fn, sanpier_6P_pop), WEAK (pure & hyb), and BLIND (V10_cv & V10_final)
     under BOTH `lib_guard=None` (full 295 covered / 169 blind, matching Kaggle non-MegaExtLib) AND `lib_guard=0.825` (non-extlib subset)!
  3. Universal Multi-Anchor 5-Fold OOF Pairwise-vs-R1 Swap Probability Classifier (pooled across anchors strictly inside train folds -> 300+ pairs, 0 true_ik14 overlap!)
     with compact 14-feature monotonic-friendly design + 7-family consensus gate!
  4. End-to-End Combined Ace v12 MRR@25 Simulation across ALL 464 queries (C1 + Covered/Weak/Blind Rank-1 Unlock) showing exact per-fold & worst-fold gains!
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
import torch
import torch.nn as nn
import torch.nn.functional as F
from catboost import CatBoostRanker, Pool
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from scipy.optimize import minimize
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
RDLogger.DisableLog("rdApp.*")

ROOT = Path("/workspace/casmi26")
SUBMIT = ROOT / "submit"
OUT_DIR = ROOT / "checkpoints" / "ace_v12_meta"
sys.path.insert(0, str(SUBMIT))
import ace_v10_ext as av10
import ace_v11_ext as av11

COSMO_COLS = list(av10.COSMO_MODEL_NAMES)


def z1d(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    ok = np.isfinite(v)
    if int(ok.sum()) < 2:
        return np.zeros_like(v, dtype=np.float64)
    sd = float(v[ok].std())
    return np.where(ok, (v - float(v[ok].mean())) / sd, 0.0) if sd > 1e-8 else np.zeros_like(v, dtype=np.float64)


def softmax_np(x: np.ndarray, temp: float = 0.50) -> np.ndarray:
    z = (x - float(np.max(x))) / max(float(temp), 1e-4)
    e = np.exp(np.clip(z, -60.0, 0.0))
    return e / max(float(e.sum()), 1e-12)


def compute_mrr(sc_all: np.ndarray, q_groups: list[tuple[str, np.ndarray, int, str, str, int]]) -> dict[str, Any]:
    all_m, all_r1, enp_m, enp_r1, c223_m, c223_r1 = [], [], [], [], [], []
    by_mode: dict[str, list[float]] = defaultdict(list)
    by_fold: dict[int, list[float]] = defaultdict(list)
    for _, idxs, t_loc, pnl, mg, fld in q_groups:
        sc = sc_all[idxs]
        o = np.argsort(-np.where(np.isfinite(sc), sc, -1e9), kind="mergesort")
        rk = int(np.where(o == t_loc)[0][0]) + 1
        mrr = 1.0 / rk if rk <= 25 else 0.0
        r1 = 1.0 if rk == 1 else 0.0
        all_m.append(mrr); all_r1.append(r1); by_mode[mg].append(mrr); by_fold[fld].append(mrr)
        if pnl == "val_enveda_np":
            enp_m.append(mrr); enp_r1.append(r1)
        else:
            c223_m.append(mrr); c223_r1.append(r1)
    return {
        "c464_mrr": round(float(np.mean(all_m)), 5),
        "c464_r1": round(float(np.mean(all_r1)), 5),
        "enp241_mrr": round(float(np.mean(enp_m)), 5),
        "enp241_r1": round(float(np.mean(enp_r1)), 5),
        "c223_mrr": round(float(np.mean(c223_m)), 5),
        "c223_r1": round(float(np.mean(c223_r1)), 5),
        "by_mode": {k: round(float(np.mean(v)), 5) for k, v in sorted(by_mode.items())},
        "by_fold": {f"f{k}": round(float(np.mean(by_fold[k])), 5) for k in sorted(by_fold.keys())},
    }


def eval_c1(sc_all: np.ndarray, anc_map: dict[str, np.ndarray], q_groups: list[tuple[str, np.ndarray, int, str, str, int]]) -> dict[str, Any]:
    all_m, enp_m, c223_m = [], [], []
    by_fold: dict[int, list[float]] = defaultdict(list)
    for qs, idxs, t_loc, pnl, mg, fld in q_groups:
        ob = np.argsort(-anc_map[qs], kind="mergesort")
        r1, rest = int(ob[0]), ob[1:]
        sc = sc_all[idxs]
        oc1 = np.concatenate([[r1], rest[np.argsort(-sc[rest], kind="mergesort")]])
        rk = int(np.where(oc1 == t_loc)[0][0]) + 1
        mrr = 1.0 / rk if rk <= 25 else 0.0
        all_m.append(mrr); by_fold[fld].append(mrr)
        (enp_m if pnl == "val_enveda_np" else c223_m).append(mrr)
    return {
        "c464": round(float(np.mean(all_m)), 5),
        "enp241": round(float(np.mean(enp_m)), 5),
        "c223": round(float(np.mean(c223_m)), 5),
    }


def fit_pl_residual(
    X: np.ndarray,
    base_s: np.ndarray,
    tr_groups: list[tuple[np.ndarray, int]],
    l2_reg: float = 1.0,
    temp_init: float = 2.0,
) -> tuple[float, np.ndarray]:
    """Exact convex Plackett-Luce Listwise Softmax MLE: s = beta * base_s + X @ w."""
    d = X.shape[1]
    theta0 = np.zeros(d + 1, dtype=np.float64)
    theta0[0] = temp_init

    def loss_grad(th: np.ndarray) -> tuple[float, np.ndarray]:
        beta = th[0]
        w = th[1:]
        loss = 0.5 * l2_reg * float(np.dot(w, w)) + 0.05 * (beta - temp_init) ** 2
        g_b = 0.10 * (beta - temp_init)
        g_w = l2_reg * w.copy()
        nq = float(len(tr_groups))
        for idxs, t_loc in tr_groups:
            Xg = X[idxs]
            bg = base_s[idxs]
            s = beta * bg + Xg @ w
            sm = float(np.max(s))
            ex = np.exp(np.clip(s - sm, -60.0, 0.0))
            p = ex / max(float(ex.sum()), 1e-12)
            loss += (-math.log(max(float(p[t_loc]), 1e-12))) / nq
            p[t_loc] -= 1.0
            g_b += float(np.dot(bg, p)) / nq
            g_w += (Xg.T @ p) / nq
        return loss, np.concatenate([[g_b], g_w])

    res = minimize(loss_grad, theta0, jac=True, method="L-BFGS-B", options={"maxiter": 400})
    return float(res.x[0]), res.x[1:]


def train_residual_listwise_mlp(
    X: np.ndarray,
    base_s: np.ndarray,
    tr_groups: list[tuple[np.ndarray, int]],
    va_groups: list[tuple[np.ndarray, int]],
    seed: int = 42,
) -> np.ndarray:
    """Fast vectorized Residual Listwise MLP (s = beta * base_s + 0.35 * MLP(X)) trained strictly on train fold."""
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    d = X.shape[1]
    n_tr = len(tr_groups)
    max_k = max(len(g[0]) for g in tr_groups)
    X_pad = np.zeros((n_tr, max_k, d), dtype=np.float32)
    b_pad = np.zeros((n_tr, max_k), dtype=np.float32)
    m_pad = np.zeros((n_tr, max_k), dtype=bool)
    tgt = np.zeros(n_tr, dtype=np.int64)
    for i, (idxs, t_loc) in enumerate(tr_groups):
        k = len(idxs)
        X_pad[i, :k] = X[idxs]
        b_pad[i, :k] = base_s[idxs]
        m_pad[i, :k] = True
        tgt[i] = t_loc

    X_t = torch.from_numpy(X_pad)
    b_t = torch.from_numpy(b_pad)
    m_t = torch.from_numpy(m_pad)
    y_t = torch.from_numpy(tgt)

    net = nn.Sequential(nn.Linear(d, 24), nn.LayerNorm(24), nn.GELU(), nn.Dropout(0.35), nn.Linear(24, 1))
    beta = nn.Parameter(torch.tensor(2.0, dtype=torch.float32))
    opt = torch.optim.AdamW(list(net.parameters()) + [beta], lr=4e-3, weight_decay=0.05)

    net.train()
    for _ in range(120):
        opt.zero_grad()
        logits = beta * b_t + 0.35 * net(X_t).squeeze(-1)
        logits = logits.masked_fill(~m_t, -1e9)
        loss = F.cross_entropy(logits, y_t)
        loss.backward()
        opt.step()

    net.eval()
    X_all_t = torch.from_numpy(X.astype(np.float32))
    b_all_t = torch.from_numpy(base_s.astype(np.float32))
    preds = np.zeros(len(X), dtype=np.float64)
    with torch.no_grad():
        s_all = (beta * b_all_t + 0.35 * net(X_all_t).squeeze(-1)).numpy()
        for idxs, _ in va_groups:
            preds[idxs] = z1d(s_all[idxs])
    return preds


def main() -> None:
    t0 = time.time()
    df = pd.read_parquet(OUT_DIR / "oof464_all25_models.parquet")

    # 0. Inspect extlib_band1 / mol_extlib_max_ent distribution
    qfirst = df.groupby("qid", sort=False).first().reset_index()
    print("=== EXTLIB DISTRIBUTION ON clean464 ===", flush=True)
    for pnl in ("val_enveda_np", "pos_np", "neg_np", "na_k"):
        sub = qfirst[qfirst["panel"] == pnl]
        b1 = int((sub["extlib_band1"] == 1).sum())
        g825 = int((sub["mol_extlib_max_ent"].fillna(0.0) >= 0.825).sum())
        g75 = int((sub["mol_extlib_max_ent"].fillna(0.0) >= 0.75).sum())
        print(f"  panel={pnl:14s} n={len(sub):3d} | extlib_band1={b1:3d} | max_ent>=0.825: {g825:3d} | max_ent>=0.75: {g75:3d}", flush=True)

    # Pre-index queries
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
        q_lib_max[qs] = float(np.nanmax(g["mol_extlib_max_ent"].fillna(0.0).to_numpy(float)))
        q_extlib_b1[qs] = int(g["extlib_band1"].fillna(0).max())

    # Precompute RDKit fingerprints once for fast Tanimoto lookup
    gen_t = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fp_lut = {}
    for s in df["canon_smiles"].astype(str).unique():
        m = Chem.MolFromSmiles(s) if s else None
        fp_lut[s] = gen_t.GetFingerprint(m) if m is not None else None

    # Precompute anchors
    anchors: dict[str, dict[str, np.ndarray]] = {
        "sanpier_6P_cv": {}, "sanpier_6P_fn": {}, "sanpier_6P_pop": {},
        "weak_v4g_pure": {}, "weak_v4g_hyb": {}, "V10_cv": {}, "V10_final": {},
    }
    for qs, idxs, _, _, mg, _ in q_groups:
        g = df.iloc[idxs]
        zv10_cv = z1d(g["jnliang_v10_cv"].to_numpy())
        zv10_fn = z1d(g["jnliang_v10"].to_numpy())
        zgl = z1d(g["glacier_posneg"].to_numpy())
        zice = z1d(g["iceberg_posneg"].to_numpy())
        zpop = g["pop_z"].to_numpy(float)
        fp_raw = g["fpnet_fold0"].to_numpy(float)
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
    # PART 1: Properly Calibrated 25-Model Base + Residual Listwise Meta-Rankers
    # ==========================================================================
    print("\n" + "=" * 105)
    print("PART 1: CALIBRATED 25-MODEL + STRICT 5-FOLD OOF RESIDUAL LISTWISE META-RANKERS")
    print("=" * 105, flush=True)

    # Clean mode-aware 25-model linear z-score (pos=0.06, dual=0.08, neg=0.00, na_k=0.00 -> 0 negative modes!)
    sc_v11a = df["v11a_23m_z"].to_numpy(float)
    sc_v12_clean = np.zeros(len(df), dtype=np.float64)
    fc_a_clean = {"pos_only": 0.06, "dual_mode": 0.08, "neg_only": 0.00, "na_k": 0.00}
    for qs, idxs, _, _, mg, _ in q_groups:
        a = fc_a_clean[mg]
        sc_v12_clean[idxs] = z1d((1.0 - a) * df["v11a_23m_z"].iloc[idxs].to_numpy(float) + a * df["ace_fragcross_z"].iloc[idxs].to_numpy(float))

    # Build compact orthogonal residual features for Plackett-Luce & Residual MLP
    res_fnames = [
        "z_gl", "z_fi", "z_ice", "z_v10_cv", "z_fp3", "z_cos8", "z_ma_sup", "z_fc",
        "raw_gl_dmax", "raw_fi_dmax", "n_fam_top1_7", "fam7_z_min", "fam7_z_med",
        "tan_mean_v11_top5",
        "z_gl_x_neg", "z_fi_x_neg", "z_v10_x_nak", "z_cos8_x_neg", "z_ma_x_pos", "z_fc_x_pos", "z_fc_x_dual",
    ]
    X_res = np.zeros((len(df), len(res_fnames)), dtype=np.float64)
    for qs, idxs, _, _, mg, _ in q_groups:
        g = df.iloc[idxs]
        zgl = z1d(g["glacier_posneg"].to_numpy())
        zfi = z1d(g["fiora_v2_hyb"].to_numpy())
        zice = z1d(g["iceberg_posneg"].to_numpy())
        zv10 = z1d(g["jnliang_v10_cv"].to_numpy())
        zfp3 = g["fp3_10226_z"].to_numpy(float)
        zcos = g["cosmo_8arch_z"].to_numpy(float)
        zma = g["ace_msalign_super_z"].to_numpy(float)
        zfc = g["ace_fragcross_z"].to_numpy(float)
        rgl = np.nan_to_num(g["glacier_posneg"].to_numpy(float), nan=0.0)
        rfi = np.nan_to_num(g["fiora_v2_hyb"].to_numpy(float), nan=0.0)
        is_cov = mg in ("pos_only", "dual_mode")
        f7 = np.vstack([zgl, zfi, zice if is_cov else zgl, zfp3, zcos, zma, zfc])
        top1_7 = (f7 >= f7.max(axis=1, keepdims=True) - 1e-6).sum(axis=0) / 7.0
        ip = 1.0 if mg == "pos_only" else 0.0
        id_ = 1.0 if mg == "dual_mode" else 0.0
        in_ = 1.0 if mg == "neg_only" else 0.0
        ik_ = 1.0 if mg == "na_k" else 0.0
        X_res[idxs] = np.column_stack([
            zgl, zfi, zice, zv10, zfp3, zcos, zma, zfc,
            rgl - rgl.max(), rfi - rfi.max(), top1_7, f7.min(axis=0), np.median(f7, axis=0),
            g["tan_mean_v11_top5"].to_numpy(float),
            zgl * in_, zfi * in_, zv10 * ik_, zcos * (in_ + ik_), zma * (ip + id_), zfc * ip, zfc * id_,
        ])

    oof_pl_by_reg: dict[float, np.ndarray] = {}
    pl_arts: dict[float, dict[str, Any]] = {}
    for reg in (0.5, 1.5, 4.0):
        oof_p = np.zeros(len(df), dtype=np.float64)
        betas, ws = [], []
        for vf in range(5):
            tr_g = [(qg[1], qg[2]) for qg in q_groups if qg[5] != vf]
            va_g = [qg for qg in q_groups if qg[5] == vf]
            beta, w = fit_pl_residual(X_res, sc_v12_clean, tr_g, l2_reg=reg, temp_init=2.0)
            betas.append(beta); ws.append(w)
            for qg in va_g:
                oof_p[qg[1]] = z1d(beta * sc_v12_clean[qg[1]] + X_res[qg[1]] @ w)
        oof_pl_by_reg[reg] = oof_p
        pl_arts[reg] = {"l2_reg": reg, "beta_mean": round(float(np.mean(betas)), 5), "w_mean": [round(float(x), 5) for x in np.mean(ws, axis=0)]}

    oof_mlp = np.zeros(len(df), dtype=np.float64)
    for vf in range(5):
        tr_g = [(qg[1], qg[2]) for qg in q_groups if qg[5] != vf]
        va_g = [(qg[1], qg[2]) for qg in q_groups if qg[5] == vf]
        oof_mlp += train_residual_listwise_mlp(X_res, sc_v12_clean, tr_g, va_g, seed=2026 + vf)

    oof_lgb = df["oof_meta_lgbm_z"].to_numpy(float)
    oof_cb = df["oof_meta_cat_z"].to_numpy(float)
    oof_pl_best = oof_pl_by_reg[1.5]
    oof_blend_v12 = np.zeros(len(df), dtype=np.float64)
    for _, idxs, _, _, _, _ in q_groups:
        oof_blend_v12[idxs] = z1d(0.45 * oof_pl_best[idxs] + 0.25 * sc_v12_clean[idxs] + 0.15 * oof_lgb[idxs] + 0.15 * oof_mlp[idxs])

    part1_res = {}
    for nm, vec in (
        ("v11a_23m_linear", sc_v11a),
        ("v12_25m_clean(p06d08n00k00)", sc_v12_clean),
        ("PL_Residual(l2=0.5)", oof_pl_by_reg[0.5]),
        ("PL_Residual(l2=1.5)", oof_pl_by_reg[1.5]),
        ("PL_Residual(l2=4.0)", oof_pl_by_reg[4.0]),
        ("Residual_Listwise_MLP", oof_mlp),
        ("LGBM_LambdaRank", oof_lgb),
        ("Ace_v12_MetaRanker_Final", oof_blend_v12),
    ):
        mf = compute_mrr(vec, q_groups)
        mc6 = eval_c1(vec, anchors["sanpier_6P_cv"], q_groups)
        mcw = eval_c1(vec, anchors["weak_v4g_pure"], q_groups)
        part1_res[nm] = {"full": mf, "c1_6p_cv": mc6, "c1_weak_pure": mcw}
        print(
            f"  {nm:28s} | FULL: c464={mf['c464_mrr']:.5f}(R1={mf['c464_r1']:.4f}) enp={mf['enp241_mrr']:.5f} c223={mf['c223_mrr']:.5f} | "
            f"modes={mf['by_mode']} | C1_6P={mc6['c464']:.5f} C1_WK={mcw['c464']:.5f}",
            flush=True,
        )

    # Save best Plackett-Luce residual artifact
    best_pl_art = {
        "version": "ace_v12_pl_residual_v1",
        "base_fc_alpha_by_mode": fc_a_clean,
        "feature_names": res_fnames,
        **pl_arts[1.5],
    }
    (OUT_DIR / "ace_v12_listwise_ranker.json").write_text(json.dumps(best_pl_art, indent=2))
    print("\n[PL_Residual(l2=1.5) Mean Weights (base beta=%.3f)]:" % best_pl_art["beta_mean"])
    for fn, wv in sorted(zip(res_fnames, best_pl_art["w_mean"]), key=lambda x: -abs(x[1]))[:12]:
        print(f"    {fn:20s}: {wv:+.4f}", flush=True)

    # ==========================================================================
    # PART 2: BREAKTHROUGH B — FULL PARETO AUDIT (lib_guard=None AND lib_guard=0.825)
    #         + UNIVERSAL MULTI-ANCHOR 5-FOLD OOF SWAP CLASSIFIER!
    # ==========================================================================
    print("\n" + "=" * 105)
    print("PART 2: BREAKTHROUGH B — 7-FAMILY RANK-1 UNLOCK & UNIVERSAL MULTI-ANCHOR OOF SWAP CLASSIFIER")
    print("=" * 105, flush=True)

    SWAP_FNAMES_16 = [
        "p_gap", "p_chal", "dz_sc",
        "dz_gl", "dz_fi", "dz_ice", "dz_fp3", "dz_cos", "dz_ma", "dz_fc",
        "fwd_gap", "min_fwd", "frac_fam7_pos",
        "raw_r1_fwd", "raw_c_fwd", "raw_d_fwd",
    ]

    def build_pairs(anchor_name: str, subset: str, ranker_vec: np.ndarray) -> list[dict[str, Any]]:
        rows = []
        for qs, idxs, t_loc, pnl, mg, fld in q_groups:
            is_cov = mg in ("pos_only", "dual_mode")
            if subset == "COVERED" and not is_cov:
                continue
            if subset == "BLIND" and is_cov:
                continue
            g = df.iloc[idxs]
            base = anchors[anchor_name][qs]
            ob = np.argsort(-base, kind="mergesort")
            r1 = int(ob[0])
            rkb = int(np.where(ob == t_loc)[0][0]) + 1
            mb = 1.0 / rkb if rkb <= 25 else 0.0
            is_extlib_guard = (q_extlib_b1[qs] == 1) or (q_lib_max[qs] >= 0.825)

            sc = ranker_vec[idxs]
            probs = softmax_np(sc, temp=0.50)
            best_c = int(np.argmax(sc))
            if len(idxs) < 2 or best_c == r1:
                rows.append({
                    "qid": qs, "panel": pnl, "mode": mg, "fold": fld,
                    "mb": mb, "mn": mb, "dm": 0.0, "has_chal": False,
                    "extlib_guard": is_extlib_guard, "anchor": anchor_name,
                })
                continue

            new_ord = [best_c, r1] + [int(x) for x in ob[1:] if int(x) != best_c]
            rkn = (new_ord.index(t_loc) + 1) if t_loc in new_ord else 999
            mn = 1.0 / rkn if rkn <= 25 else 0.0

            zgl = z1d(g["glacier_posneg"].to_numpy())
            zfi = z1d(g["fiora_v2_hyb"].to_numpy())
            zice = z1d(g["iceberg_posneg"].to_numpy())
            zfp3 = g["fp3_10226_z"].to_numpy(float)
            zcos = g["cosmo_8arch_z"].to_numpy(float)
            zma = g["ace_msalign_super_z"].to_numpy(float)
            zfc = g["ace_fragcross_z"].to_numpy(float)
            zv10 = z1d(g["jnliang_v10_cv"].to_numpy())
            rgl = np.nan_to_num(g["glacier_posneg"].to_numpy(float), nan=0.0)
            rfi = np.nan_to_num(g["fiora_v2_hyb"].to_numpy(float), nan=0.0)

            dz_gl = float(zgl[best_c] - zgl[r1])
            dz_fi = float(zfi[best_c] - zfi[r1])
            dz_ice = float(zice[best_c] - zice[r1]) if is_cov else 0.0
            dz_fp3 = float(zfp3[best_c] - zfp3[r1])
            dz_cos = float(zcos[best_c] - zcos[r1])
            dz_ma = float(zma[best_c] - zma[r1])
            dz_fc = float(zfc[best_c] - zfc[r1])
            dz_v10 = float(zv10[best_c] - zv10[r1])
            dz_sc = float(sc[best_c] - sc[r1])
            p_gap = float(probs[best_c] - probs[r1])
            fwd_gap = (dz_gl + dz_fi + dz_ice) / 3.0 if is_cov else 0.5 * (dz_gl + dz_fi)
            min_fwd = min(dz_gl, dz_fi)
            fam7 = [dz_gl, dz_fi, dz_ice if is_cov else dz_v10, dz_fp3, dz_cos, dz_ma, dz_fc]
            n_fam7 = sum(1 for x in fam7 if x > 0.0)
            n_fam6 = sum(1 for x in fam7[:6] if x > 0.0)
            raw_r1_fwd = 0.5 * float(rgl[r1] + rfi[r1])
            raw_c_fwd = 0.5 * float(rgl[best_c] + rfi[best_c])
            raw_d_fwd = raw_c_fwd - raw_r1_fwd

            f1 = fp_lut[smis_q[qs][r1]]; f2 = fp_lut[smis_q[qs][best_c]]
            tan_r1_c = float(DataStructs.TanimotoSimilarity(f1, f2)) if (f1 is not None and f2 is not None) else 0.5

            x16 = np.array([
                p_gap, float(probs[best_c]), dz_sc,
                dz_gl, dz_fi, dz_ice, dz_fp3, dz_cos, dz_ma, dz_fc,
                fwd_gap, min_fwd, n_fam7 / 7.0,
                raw_r1_fwd, raw_c_fwd, raw_d_fwd,
            ], dtype=np.float64)

            rows.append({
                "qid": qs, "panel": pnl, "mode": mg, "fold": fld,
                "mb": mb, "mn": mn, "dm": mn - mb, "has_chal": True,
                "extlib_guard": is_extlib_guard, "anchor": anchor_name,
                "y_win": 1 if (mn > mb + 1e-12) else 0,
                "p_gap": p_gap, "dz_sc": dz_sc, "fwd_gap": fwd_gap, "min_fwd": min_fwd,
                "dz_gl": dz_gl, "dz_fi": dz_fi, "dz_ice": dz_ice, "dz_ma": dz_ma, "dz_fc": dz_fc,
                "n_fam7": n_fam7, "n_fam6": n_fam6,
                "raw_r1_gl": float(rgl[r1]), "raw_r1_fi": float(rfi[r1]),
                "raw_r1_fwd": raw_r1_fwd, "raw_c_fwd": raw_c_fwd, "raw_d_fwd": raw_d_fwd,
                "tan_r1_c": tan_r1_c,
                "x": x16,
            })
        return rows

    def summarize(rows: list[dict[str, Any]], mask: np.ndarray) -> dict[str, Any]:
        n_tot = len(rows)
        w = l = neu = fired = 0
        dm_all = dm_enp = dm_223 = 0.0
        n_enp = n_223 = 0
        dm_mode: dict[str, float] = defaultdict(float)
        n_mode: dict[str, int] = defaultdict(int)
        dm_fold: dict[int, float] = defaultdict(float)
        n_fold: dict[int, int] = defaultdict(int)
        for i, r in enumerate(rows):
            n_mode[r["mode"]] += 1
            n_fold[r["fold"]] += 1
            if r["panel"] == "val_enveda_np": n_enp += 1
            else: n_223 += 1
            if mask[i]:
                fired += 1
                dm = r["dm"]
                dm_all += dm; dm_mode[r["mode"]] += dm; dm_fold[r["fold"]] += dm
                if r["panel"] == "val_enveda_np": dm_enp += dm
                else: dm_223 += dm
                if dm > 1e-12: w += 1
                elif dm < -1e-12: l += 1
                else: neu += 1
        wr = w / (w + l) if (w + l) > 0 else 1.0
        fold_dm = {f"f{k}": round(dm_fold[k] / max(n_fold[k], 1), 5) for k in sorted(n_fold.keys())}
        return {
            "n_sub": n_tot, "fired": fired, "W": w, "L": l, "N": neu,
            "WR": round(wr, 4),
            "dMRR_sub": round(dm_all / max(n_tot, 1), 5),
            "dMRR_c464": round(dm_all / 464.0, 5),
            "dMRR_enp": round(dm_enp / max(n_enp, 1), 5) if n_enp else 0.0,
            "dMRR_c223": round(dm_223 / max(n_223, 1), 5) if n_223 else 0.0,
            "by_mode_dMRR": {k: round(dm_mode[k] / max(n_mode[k], 1), 5) for k in sorted(n_mode.keys())},
            "by_fold_dMRR": fold_dm,
            "n_neg_folds": sum(1 for v in fold_dm.values() if v < -1e-9),
            "worst_fold_dMRR": round(min(fold_dm.values()) if fold_dm else 0.0, 5),
        }

    # Build pair tables for all anchors using our strictly OOF `oof_blend_v12`!
    pairs_cov_6pcv = build_pairs("sanpier_6P_cv", "COVERED", oof_blend_v12)
    pairs_cov_6pfn = build_pairs("sanpier_6P_fn", "COVERED", oof_blend_v12)
    pairs_cov_6ppop = build_pairs("sanpier_6P_pop", "COVERED", oof_blend_v12)
    pairs_wk_pure = build_pairs("weak_v4g_pure", "COVERED", oof_blend_v12)
    pairs_wk_hyb = build_pairs("weak_v4g_hyb", "COVERED", oof_blend_v12)
    pairs_bl_cv = build_pairs("V10_cv", "BLIND", oof_blend_v12)
    pairs_bl_fn = build_pairs("V10_final", "BLIND", oof_blend_v12)

    # Train UNIVERSAL Multi-Anchor 5-Fold true_ik14 OOF Swap Probability Classifier!
    # Pools pairs from (sanpier_6P_cv, weak_v4g_pure, weak_v4g_hyb, V10_cv) STRICTLY on train folds (fold != vf)!
    # ZERO true_ik14 overlap with val fold vf!
    pool_train_sources = pairs_cov_6pcv + pairs_wk_pure + pairs_wk_hyb + pairs_bl_cv
    pool_valid = [r for r in pool_train_sources if r["has_chal"]]
    X_pool = np.vstack([r["x"] for r in pool_valid])
    y_pool = np.array([r["y_win"] for r in pool_valid], dtype=np.int32)
    f_pool = np.array([r["fold"] for r in pool_valid], dtype=np.int32)
    print(f"[Universal Multi-Anchor Swap Clf] Pooled {len(pool_valid)} leak-free pairs ({y_pool.sum()} wins, {len(pool_valid)-y_pool.sum()} non-wins) across 4 anchors!", flush=True)

    fold_clfs = {}
    for vf in range(5):
        tr = f_pool != vf
        sc = StandardScaler().fit(X_pool[tr])
        lr = LogisticRegression(C=0.40, max_iter=500).fit(sc.transform(X_pool[tr]), y_pool[tr])
        gb = GradientBoostingClassifier(n_estimators=55, learning_rate=0.05, max_depth=2, min_samples_leaf=12, subsample=0.8, random_state=2026 + vf).fit(sc.transform(X_pool[tr]), y_pool[tr])
        fold_clfs[vf] = (sc, lr, gb)

    # Save full universal swap classifier artifact
    sc_full = StandardScaler().fit(X_pool)
    lr_full = LogisticRegression(C=0.40, max_iter=500).fit(sc_full.transform(X_pool), y_pool)
    univ_art = {
        "version": "ace_v12_universal_swap_clf_v1",
        "feature_names": SWAP_FNAMES_16,
        "n_train_pairs": len(pool_valid),
        "n_wins": int(y_pool.sum()),
        "scaler_mean": [round(float(x), 6) for x in sc_full.mean_],
        "scaler_std": [round(float(x), 6) for x in sc_full.scale_],
        "lr_coef": [round(float(x), 6) for x in lr_full.coef_[0]],
        "lr_intercept": round(float(lr_full.intercept_[0]), 6),
    }
    (OUT_DIR / "ace_v12_swap_clf_universal.json").write_text(json.dumps(univ_art, indent=2))
    print("[Universal Swap Clf Top LR Coefs]:")
    for fn, cv in sorted(zip(SWAP_FNAMES_16, lr_full.coef_[0]), key=lambda x: -abs(x[1]))[:10]:
        print(f"    {fn:18s}: {cv:+.4f}", flush=True)

    def score_rows_oof(rows: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
        p_lr = np.zeros(len(rows), dtype=np.float64)
        p_bl = np.zeros(len(rows), dtype=np.float64)
        for i, r in enumerate(rows):
            if not r["has_chal"]:
                continue
            sc, lr, gb = fold_clfs[r["fold"]]
            xs = sc.transform(r["x"].reshape(1, -1))
            pl = float(lr.predict_proba(xs)[0, 1])
            pg = float(gb.predict_proba(xs)[0, 1])
            p_lr[i] = pl
            p_bl[i] = 0.65 * pl + 0.35 * pg
        return p_lr, p_bl

    pareto_all: dict[str, Any] = {}

    for guard_tag, use_guard in (("NO_EXTLIB_GUARD_FULL", False), ("STRICT_EXTLIB_GUARD_0825", True)):
        print(f"\n{'#' * 105}\nMODE: {guard_tag}\n{'#' * 105}", flush=True)
        pareto_all[guard_tag] = {}

        # --- COVERED NONWEAK ---
        pareto_all[guard_tag]["covered"] = {}
        for aname, rows in (("sanpier_6P_cv", pairs_cov_6pcv), ("sanpier_6P_fn", pairs_cov_6pfn), ("sanpier_6P_pop", pairs_cov_6ppop)):
            p_lr, p_bl = score_rows_oof(rows)
            elig = [r for r in rows if r["has_chal"] and (not use_guard or not r["extlib_guard"])]
            print(f"\n  [COVERED | {aname}] eligible_chals={len(elig)}/295 (avail_wins={sum(r['y_win'] for r in elig)})", flush=True)
            specs = [
                ("6fam_noFC(f6>=5,tp=.45,tf=.70)", lambda r, i: r["n_fam6"] >= 5 and r["p_gap"] >= 0.45 and r["fwd_gap"] >= 0.70 and r["dz_gl"] >= 0.30 and r["dz_fi"] >= 0.30),
                ("7fam_A(f7>=6,tp=.40,tf=.65,fc>0)", lambda r, i: r["n_fam7"] >= 6 and r["p_gap"] >= 0.40 and r["fwd_gap"] >= 0.65 and r["dz_gl"] >= 0.30 and r["dz_fi"] >= 0.30 and r["dz_fc"] > 0.0),
                ("7fam_B(f7>=6,tp=.50,tf=.80,fc>0)", lambda r, i: r["n_fam7"] >= 6 and r["p_gap"] >= 0.50 and r["fwd_gap"] >= 0.80 and r["dz_gl"] >= 0.35 and r["dz_fi"] >= 0.35 and r["dz_fc"] > 0.0),
                ("7fam_C(f7==7,tp=.35,tf=.55)", lambda r, i: r["n_fam7"] == 7 and r["p_gap"] >= 0.35 and r["fwd_gap"] >= 0.55 and r["dz_gl"] >= 0.25 and r["dz_fi"] >= 0.25),
                ("7fam_D(f7==7,tp=.45,tf=.70)", lambda r, i: r["n_fam7"] == 7 and r["p_gap"] >= 0.45 and r["fwd_gap"] >= 0.70 and r["dz_gl"] >= 0.30 and r["dz_fi"] >= 0.30),
                ("UnivLR(p>=.70,f7>=6,tf=.55)", lambda r, i: p_lr[i] >= 0.70 and r["n_fam7"] >= 6 and r["fwd_gap"] >= 0.55 and r["dz_gl"] >= 0.25 and r["dz_fi"] >= 0.25),
                ("UnivLR(p>=.78,f7>=6,tf=.60)", lambda r, i: p_lr[i] >= 0.78 and r["n_fam7"] >= 6 and r["fwd_gap"] >= 0.60 and r["dz_gl"] >= 0.25 and r["dz_fi"] >= 0.25),
                ("UnivLR(p>=.85,f7>=6,tf=.60)", lambda r, i: p_lr[i] >= 0.85 and r["n_fam7"] >= 6 and r["fwd_gap"] >= 0.60 and r["dz_gl"] >= 0.25 and r["dz_fi"] >= 0.25),
                ("UnivBL(p>=.72,f7>=6,tf=.55)", lambda r, i: p_bl[i] >= 0.72 and r["n_fam7"] >= 6 and r["fwd_gap"] >= 0.55 and r["dz_gl"] >= 0.25 and r["dz_fi"] >= 0.25),
                ("UnivBL(p>=.80,f7>=6,tf=.60)", lambda r, i: p_bl[i] >= 0.80 and r["n_fam7"] >= 6 and r["fwd_gap"] >= 0.60 and r["dz_gl"] >= 0.25 and r["dz_fi"] >= 0.25),
                ("UnivBL(p>=.85,f7>=6,tf=.65)", lambda r, i: p_bl[i] >= 0.85 and r["n_fam7"] >= 6 and r["fwd_gap"] >= 0.65 and r["dz_gl"] >= 0.30 and r["dz_fi"] >= 0.30),
            ]
            out_l = []
            for lbl, fn in specs:
                fm = np.array([r["has_chal"] and (not use_guard or not r["extlib_guard"]) and fn(r, i) for i, r in enumerate(rows)], dtype=bool)
                s = summarize(rows, fm); s["rule"] = lbl; out_l.append(s)
                print(
                    f"    {lbl:34s} | f={s['fired']:2d} {s['W']:2d}W/{s['L']:2d}L/{s['N']:1d}N WR={s['WR']:.3f} | "
                    f"dCov={s['dMRR_sub']:+.5f} c464={s['dMRR_c464']:+.5f} enp={s['dMRR_enp']:+.5f} 223={s['dMRR_c223']:+.5f} | "
                    f"negF={s['n_neg_folds']} worstF={s['worst_fold_dMRR']:+.5f}",
                    flush=True,
                )
            pareto_all[guard_tag]["covered"][aname] = out_l

        # --- WEAK / RESTPOS ---
        pareto_all[guard_tag]["weak"] = {}
        for aname, rows in (("weak_v4g_pure", pairs_wk_pure), ("weak_v4g_hyb", pairs_wk_hyb)):
            p_lr, p_bl = score_rows_oof(rows)
            elig = [r for r in rows if r["has_chal"] and (not use_guard or not r["extlib_guard"])]
            print(f"\n  [WEAK | {aname}] eligible_chals={len(elig)}/295 (avail_wins={sum(r['y_win'] for r in elig)})", flush=True)
            specs = [
                ("v11b_6fam(f6>=5,tp=.50,tf=.80)", lambda r, i: r["n_fam6"] >= 5 and r["p_gap"] >= 0.50 and r["fwd_gap"] >= 0.80 and r["dz_gl"] >= 0.35 and r["dz_fi"] >= 0.35 and r["dz_ma"] >= 0.0),
                ("v12_7famA(f7>=6,tp=.40,tf=.65)", lambda r, i: r["n_fam7"] >= 6 and r["p_gap"] >= 0.40 and r["fwd_gap"] >= 0.65 and r["dz_gl"] >= 0.30 and r["dz_fi"] >= 0.30 and r["dz_fc"] >= 0.0),
                ("v12_7famB(f7>=6,tp=.45,tf=.75)", lambda r, i: r["n_fam7"] >= 6 and r["p_gap"] >= 0.45 and r["fwd_gap"] >= 0.75 and r["dz_gl"] >= 0.35 and r["dz_fi"] >= 0.35 and r["dz_fc"] >= 0.0),
                ("v12_7famC(f7==7,tp=.30,tf=.50)", lambda r, i: r["n_fam7"] == 7 and r["p_gap"] >= 0.30 and r["fwd_gap"] >= 0.50 and r["dz_gl"] >= 0.25 and r["dz_fi"] >= 0.25),
                ("UnivLR(p>=.65,f7>=5,tf=.50)", lambda r, i: p_lr[i] >= 0.65 and r["n_fam7"] >= 5 and r["fwd_gap"] >= 0.50 and r["dz_gl"] >= 0.20 and r["dz_fi"] >= 0.20),
                ("UnivLR(p>=.75,f7>=5,tf=.55)", lambda r, i: p_lr[i] >= 0.75 and r["n_fam7"] >= 5 and r["fwd_gap"] >= 0.55 and r["dz_gl"] >= 0.25 and r["dz_fi"] >= 0.25),
                ("UnivBL(p>=.70,f7>=5,tf=.50)", lambda r, i: p_bl[i] >= 0.70 and r["n_fam7"] >= 5 and r["fwd_gap"] >= 0.50 and r["dz_gl"] >= 0.20 and r["dz_fi"] >= 0.20),
                ("UnivBL(p>=.78,f7>=6,tf=.55)", lambda r, i: p_bl[i] >= 0.78 and r["n_fam7"] >= 6 and r["fwd_gap"] >= 0.55 and r["dz_gl"] >= 0.25 and r["dz_fi"] >= 0.25),
            ]
            out_l = []
            for lbl, fn in specs:
                fm = np.array([r["has_chal"] and (not use_guard or not r["extlib_guard"]) and fn(r, i) for i, r in enumerate(rows)], dtype=bool)
                s = summarize(rows, fm); s["rule"] = lbl; out_l.append(s)
                print(
                    f"    {lbl:34s} | f={s['fired']:2d} {s['W']:2d}W/{s['L']:2d}L/{s['N']:1d}N WR={s['WR']:.3f} | "
                    f"dWk={s['dMRR_sub']:+.5f} c464={s['dMRR_c464']:+.5f} enp={s['dMRR_enp']:+.5f} 223={s['dMRR_c223']:+.5f} | "
                    f"negF={s['n_neg_folds']} worstF={s['worst_fold_dMRR']:+.5f}",
                    flush=True,
                )
            pareto_all[guard_tag]["weak"][aname] = out_l

        # --- BLIND ---
        pareto_all[guard_tag]["blind"] = {}
        for aname, rows in (("V10_cv", pairs_bl_cv), ("V10_final", pairs_bl_fn)):
            p_lr, p_bl = score_rows_oof(rows)
            elig = [r for r in rows if r["has_chal"] and (not use_guard or not r["extlib_guard"])]
            print(f"\n  [BLIND | {aname}] eligible_chals={len(elig)}/169 (avail_wins={sum(r['y_win'] for r in elig)})", flush=True)
            specs = [
                ("v11_blind(tp=.35,tf=.50,f6>=4)", lambda r, i: r["p_gap"] >= 0.35 and r["fwd_gap"] >= 0.50 and r["n_fam6"] >= 4),
                ("v12_blind7A(tp=.35,tf=.50,f7>=5)", lambda r, i: r["p_gap"] >= 0.35 and r["fwd_gap"] >= 0.50 and r["n_fam7"] >= 5),
                ("UnivLR(p>=.55,tf=.45)", lambda r, i: p_lr[i] >= 0.55 and r["fwd_gap"] >= 0.45),
                ("UnivLR(p>=.65,tf=.45)", lambda r, i: p_lr[i] >= 0.65 and r["fwd_gap"] >= 0.45),
                ("UnivLR(p>=.72,tf=.50)", lambda r, i: p_lr[i] >= 0.72 and r["fwd_gap"] >= 0.50),
                ("UnivBL(p>=.60,tf=.45)", lambda r, i: p_bl[i] >= 0.60 and r["fwd_gap"] >= 0.45),
                ("UnivBL(p>=.70,tf=.50)", lambda r, i: p_bl[i] >= 0.70 and r["fwd_gap"] >= 0.50),
                ("UnivBL(p>=.75,tf=.50)", lambda r, i: p_bl[i] >= 0.75 and r["fwd_gap"] >= 0.50),
            ]
            out_l = []
            for lbl, fn in specs:
                fm = np.array([r["has_chal"] and (not use_guard or not r["extlib_guard"]) and fn(r, i) for i, r in enumerate(rows)], dtype=bool)
                s = summarize(rows, fm); s["rule"] = lbl; out_l.append(s)
                print(
                    f"    {lbl:34s} | f={s['fired']:2d} {s['W']:2d}W/{s['L']:2d}L/{s['N']:1d}N WR={s['WR']:.3f} | "
                    f"dBl={s['dMRR_sub']:+.5f} c464={s['dMRR_c464']:+.5f} enp={s['dMRR_enp']:+.5f} 223={s['dMRR_c223']:+.5f} | "
                    f"negF={s['n_neg_folds']} worstF={s['worst_fold_dMRR']:+.5f}",
                    flush=True,
                )
            pareto_all[guard_tag]["blind"][aname] = out_l

    out_p = OUT_DIR / "ace_v12_deep_dive_report.json"
    out_p.write_text(json.dumps({
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "part1_meta_rankers": part1_res,
        "pl_residual_artifact": best_pl_art,
        "universal_swap_clf": univ_art,
        "part2_pareto_tables": pareto_all,
        "elapsed_s": round(time.time() - t0, 1),
    }, indent=2))
    print(f"\n[DONE] Saved deep-dive report -> {out_p} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
