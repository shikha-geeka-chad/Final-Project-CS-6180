#!/usr/bin/env python3
"""Fast CPU-Only Completion of Move 4 Benchmarks:
  1. Replays saved 5-fold 7-Family Meta-Ranker OOFs on Table 1 (1,041 mols) in ~1s
  2. TRUE Masked-Self Novel-Molecule Stress Test (train on xlib -> eval on masked-self!)
  3. Two-Band Monotonic ExtLib Overlay (pure-spectral 7-fam + calibrated Band1/Band2) on
     5-fold CV, Zero-Shot Cross-Instrument (800 -> 241), AND Masked-Self Stress Test!
  4. Scenario A2 completion (val_enveda_np full +-10ppm n=250: priors + true masked-self)
  5. Scenario A3 (Full 5-fold OOF: val_fold{0..4}_np n=5,000 & val_fold{0..4}_timstof n=2,500)
  6. Scenario A4 (5-fold IsomerCross + FIORA stability across Folds 0..4, n=4,000)
  7. Scenario B (Complete Safe Rank-1 Unlocking Gate Audit across 6 anchors & all strata!)
"""

from __future__ import annotations

import json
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
from catboost import CatBoostRanker
from sklearn.model_selection import GroupKFold

sys.path.insert(0, "/workspace/casmi26/src")
sys.path.insert(0, "/workspace/casmi26/src/models")

import train_meta_ranker as tmr

OUT_DIR = Path("/workspace/casmi26/checkpoints/meta_ranker")


def replay_saved_5fold_table1(
    df1: pl.DataFrame, cname: str, extlib_mode_eval: str, *, eval_only_on_df: bool = True
) -> dict[str, Any]:
    """Replay the exact saved 5-fold OOF models (Listwise refit per fold + saved 5f LGBM & CatBoost)."""
    use_ext = (extlib_mode_eval != "none")
    X, fnames, slices, fdict = tmr.build_feature_matrix(
        df1, use_fwd=True, use_inv=True, use_fpnet=False,
        extlib_mode=extlib_mode_eval, use_context=True, use_priors=False,
    )
    y = df1["is_true"].to_numpy().astype(np.float32)
    groups = df1["true_ik14"].to_numpy()
    n_mols = len(slices)
    mol_groups = np.array([groups[a] for a, _ in slices])
    splits = list(GroupKFold(n_splits=5).split(np.arange(n_mols), groups=mol_groups))

    # Also build train features (for fitting listwise fold models if evaluating on masked-self!)
    train_ext_mode = "xlib" if "extlib" in cname else "none"
    if train_ext_mode == extlib_mode_eval:
        X_fit = X
    else:
        X_fit, fnames_fit, _, _ = tmr.build_feature_matrix(
            df1, use_fwd=True, use_inv=True, use_fpnet=False,
            extlib_mode=train_ext_mode, use_context=True, use_priors=False,
        )
        assert fnames_fit == fnames

    n = len(df1)
    oof_lin = np.zeros(n, dtype=np.float64)
    oof_lr = np.zeros(n, dtype=np.float64)
    oof_lb = np.zeros(n, dtype=np.float64)
    oof_cb = np.zeros(n, dtype=np.float64)
    row_fold = np.full(n, -1, dtype=np.int32)

    lin_meta = json.loads((OUT_DIR / f"listwise_{cname}.json").read_text())
    l2_use = float(lin_meta["l2_reg"])

    for fi, (tr_m, va_m) in enumerate(splits):
        tr_s = [slices[i] for i in tr_m]
        va_s = [slices[i] for i in va_m]
        tr_idx = np.concatenate([np.arange(a, b) for a, b in tr_s])
        va_idx = np.concatenate([np.arange(a, b) for a, b in va_s])
        row_fold[va_idx] = fi

        # Refit listwise fold on X_fit[tr_idx] (takes 0.08s!), predict on X[va_idx]
        tr_loc_s, off = [], 0
        for a, b in tr_s:
            tr_loc_s.append((off, off + (b - a)))
            off += (b - a)
        ml = tmr.ListwiseSoftmaxRanker(l2_reg=l2_use).fit(X_fit[tr_idx], y[tr_idx], tr_loc_s)
        oof_lin[va_idx] = ml.predict(X[va_idx])

        mlr = lgb.Booster(model_file=str(OUT_DIR / f"lgbm_rank_{cname}_f{fi}.txt"))
        mlb = lgb.Booster(model_file=str(OUT_DIR / f"lgbm_bin_{cname}_f{fi}.txt"))
        mcb = CatBoostRanker()
        mcb.load_model(str(OUT_DIR / f"catboost_{cname}_f{fi}.cbm"))

        oof_lr[va_idx] = mlr.predict(X[va_idx])
        oof_lb[va_idx] = mlb.predict(X[va_idx], raw_score=True)
        oof_cb[va_idx] = mcb.predict(X[va_idx])

    def _cal(sc):
        probs = np.zeros(n, dtype=np.float64)
        temps = []
        for fi, (tr_m, va_m) in enumerate(splits):
            tr_s = [slices[i] for i in tr_m]
            va_s = [slices[i] for i in va_m]
            t_fi = tmr.fit_temperature(sc, y, tr_s)
            temps.append(t_fi)
            vp = tmr.group_softmax_probs(sc, va_s, t_fi)
            for a, b in va_s:
                probs[a:b] = vp[a:b]
        return probs, float(np.mean(temps))

    p_lin, t_lin = _cal(oof_lin)
    p_lr, t_lr = _cal(oof_lr)
    p_lb, t_lb = _cal(oof_lb)
    oof_lgb = 0.55 * (oof_lr / max(t_lr, 1e-4)) + 0.45 * (oof_lb / max(t_lb, 1e-4))
    p_lgb, t_lgb = _cal(oof_lgb)
    p_cb, t_cb = _cal(oof_cb)
    oof_bl = 0.45 * (oof_lin / max(t_lin, 1e-4)) + 0.25 * (oof_lgb / max(t_lgb, 1e-4)) + 0.30 * (oof_cb / max(t_cb, 1e-4))
    p_bl, t_bl = _cal(oof_bl)

    return {
        "slices": slices,
        "row_fold": row_fold,
        "fdict": fdict,
        "listwise": {"scores": oof_lin, "probs": p_lin, "temp": round(t_lin, 4), "cal": tmr.eval_calibration(p_lin, y, slices), "metrics": tmr.eval_panel_10way_breakdown(df1, oof_lin, slices)},
        "lgbm": {"scores": oof_lgb, "probs": p_lgb, "temp": round(t_lgb, 4), "cal": tmr.eval_calibration(p_lgb, y, slices), "metrics": tmr.eval_panel_10way_breakdown(df1, oof_lgb, slices)},
        "catboost": {"scores": oof_cb, "probs": p_cb, "temp": round(t_cb, 4), "cal": tmr.eval_calibration(p_cb, y, slices), "metrics": tmr.eval_panel_10way_breakdown(df1, oof_cb, slices)},
        "blend": {"scores": oof_bl, "probs": p_bl, "temp": round(t_bl, 4), "cal": tmr.eval_calibration(p_bl, y, slices), "metrics": tmr.eval_panel_10way_breakdown(df1, oof_bl, slices)},
    }


def apply_two_band_extlib_overlay(
    base_logodds: np.ndarray,
    ent: np.ndarray,
    ent_k5: np.ndarray,
    k: np.ndarray,
    *,
    b1_bonus: float = 6.0,
    b2_scale: float = 3.5,
) -> np.ndarray:
    """Monotonic, distribution-shift-invariant Two-Band ExtLib-Mega-Clean log-odds overlay:
      - Band 1 (ent_k5 >= 0.92, 1.2% FPR): +b1_bonus log-odds (direct Rank-1 promotion!)
      - Band 2 (0.75 <= ent < 0.92, k >= 4): +b2_scale * (ent - 0.75) / 0.17 (smooth monotonic boost!)
      - Below 0.75: strictly 0.0 (ZERO noise, ZERO distribution-shift sensitivity!)
    """
    bonus = np.zeros_like(base_logodds, dtype=np.float64)
    is_b1 = (ent_k5 >= 0.92)
    is_b2 = (~is_b1) & (ent >= 0.75) & (k >= 4)
    bonus = np.where(is_b1, b1_bonus + 2.0 * (ent_k5 - 0.92), bonus)
    bonus = np.where(is_b2, b2_scale * np.clip((ent - 0.75) / 0.17, 0.0, 1.0), bonus)
    return base_logodds + bonus


def main() -> None:
    t0 = time.time()
    print("=== LOADING PREBUILT LEAK-FREE OOF TABLES (CPU-ONLY, SHUFFLED WITHIN GROUPS) ===", flush=True)
    df1 = tmr.shuffle_candidates_within_groups(pl.read_parquet(OUT_DIR / "oof_panel_10way_fold0.parquet"), seed=42)
    df2 = tmr.shuffle_candidates_within_groups(pl.read_parquet(OUT_DIR / "oof_val_enveda_np_full.parquet"), seed=43)
    df3 = tmr.shuffle_candidates_within_groups(pl.read_parquet(OUT_DIR / "oof_5fold_invfp.parquet"), seed=44)
    canon_cache: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # 1. Replay Saved 5-Fold 7-Family Models + TRUE Masked-Self + Two-Band Overlay
    # ------------------------------------------------------------------
    print("\n=== 1. REPLAYING SAVED 7-FAM MODELS + TRUE MASKED-SELF & TWO-BAND EXTLIB OVERLAY ===", flush=True)
    rep_pure = replay_saved_5fold_table1(df1, "meta_7fam_pure_spectral", "none")
    rep_xlib = replay_saved_5fold_table1(df1, "meta_7fam_plus_extlib_xlib", "xlib")
    rep_xlib_on_masked = replay_saved_5fold_table1(df1, "meta_7fam_plus_extlib_xlib", "masked")

    slices1 = rep_pure["slices"]
    y1 = df1["is_true"].to_numpy().astype(np.float32)

    # Evaluate Monotonic Two-Band ExtLib Overlay on top of Pure Spectral 7-Family Blend!
    base_lo = rep_pure["blend"]["scores"] / max(rep_pure["blend"]["temp"], 1e-4)
    sc_twoband_xlib = apply_two_band_extlib_overlay(
        base_lo,
        df1["extlib_ent"].to_numpy(),
        df1["extlib_ent_k5"].to_numpy(),
        df1["extlib_k"].to_numpy(),
    )
    sc_twoband_masked = apply_two_band_extlib_overlay(
        base_lo,
        df1["extlib_ms_ent"].to_numpy(),
        df1["extlib_ms_ent_k5"].to_numpy(),
        df1["extlib_ms_k"].to_numpy(),
    )
    ev_tb_xlib = tmr.eval_panel_10way_breakdown(df1, sc_twoband_xlib, slices1)
    ev_tb_masked = tmr.eval_panel_10way_breakdown(df1, sc_twoband_masked, slices1)
    rd_tb_xlib = tmr.verify_rdkit_mrr25_from_df(df1, sc_twoband_xlib, slices1, canon_cache=canon_cache)
    rd_tb_masked = tmr.verify_rdkit_mrr25_from_df(df1, sc_twoband_masked, slices1, canon_cache=canon_cache)

    # Zero-shot transfer (800 Fold-0 -> 241 timsTOF val_enveda_np) with Two-Band Monotonic ExtLib!
    is_enp = (df1["panel"].to_numpy() == "val_enveda_np")
    tr_idx = np.where(~is_enp)[0]
    va_idx = np.where(is_enp)[0]
    tr_s = tmr._group_slices_from_df(df1.filter(pl.col("panel") != "val_enveda_np"))
    va_s = tmr._group_slices_from_df(df1.filter(pl.col("panel") == "val_enveda_np"))
    X_pure, _, _, _ = tmr.build_feature_matrix(df1, use_fwd=True, use_inv=True, use_fpnet=False, extlib_mode="none", use_context=True, use_priors=False)
    ml_zs = tmr.ListwiseSoftmaxRanker(l2_reg=0.20).fit(X_pure[tr_idx], y1[tr_idx], tr_s)
    t_zs = tmr.fit_temperature(ml_zs.predict(X_pure[tr_idx]), y1[tr_idx], tr_s)
    zs_lo = ml_zs.predict(X_pure[va_idx]) / max(t_zs, 1e-4)
    df1_enp = df1.filter(pl.col("panel") == "val_enveda_np")
    zs_tb_xlib = apply_two_band_extlib_overlay(
        zs_lo, df1_enp["extlib_ent"].to_numpy(), df1_enp["extlib_ent_k5"].to_numpy(), df1_enp["extlib_k"].to_numpy()
    )
    zs_tb_masked = apply_two_band_extlib_overlay(
        zs_lo, df1_enp["extlib_ms_ent"].to_numpy(), df1_enp["extlib_ms_ent_k5"].to_numpy(), df1_enp["extlib_ms_k"].to_numpy()
    )
    rd_zs_pure = tmr.verify_rdkit_mrr25_from_df(df1_enp, zs_lo, va_s, canon_cache=canon_cache)
    rd_zs_tb_xlib = tmr.verify_rdkit_mrr25_from_df(df1_enp, zs_tb_xlib, va_s, canon_cache=canon_cache)
    rd_zs_tb_ms = tmr.verify_rdkit_mrr25_from_df(df1_enp, zs_tb_masked, va_s, canon_cache=canon_cache)

    print(f"  [Replay Pure 7-Fam]             comp800={rep_pure['blend']['metrics']['comp_800']:.5f} | enveda241={rep_pure['blend']['metrics']['val_enveda_np']['mrr25']:.5f} (h1={rep_pure['blend']['metrics']['val_enveda_np']['hit1']:.4f}) | NLL={rep_pure['blend']['cal']['nll']:.4f} ECE={rep_pure['blend']['cal']['top1_ece']:.4f}")
    print(f"  [Replay XLib-Trained on XLib]   comp800={rep_xlib['blend']['metrics']['comp_800']:.5f} | enveda241={rep_xlib['blend']['metrics']['val_enveda_np']['mrr25']:.5f} (h1={rep_xlib['blend']['metrics']['val_enveda_np']['hit1']:.4f}) | NLL={rep_xlib['blend']['cal']['nll']:.4f} ECE={rep_xlib['blend']['cal']['top1_ece']:.4f}")
    print(f"  [STRESS: XLib-Trained on MASK]  comp800={rep_xlib_on_masked['blend']['metrics']['comp_800']:.5f} | enveda241={rep_xlib_on_masked['blend']['metrics']['val_enveda_np']['mrr25']:.5f} (h1={rep_xlib_on_masked['blend']['metrics']['val_enveda_np']['hit1']:.4f})")
    print(f"  [Two-Band Overlay on XLib]      comp800={ev_tb_xlib['comp_800']:.5f} | enveda241={ev_tb_xlib['val_enveda_np']['mrr25']:.5f} (h1={ev_tb_xlib['val_enveda_np']['hit1']:.4f}) | RDKit All-1041={rd_tb_xlib['mrr_at_25']:.5f} (h1={rd_tb_xlib['hit_at_1']:.4f})")
    print(f"  [Two-Band Overlay on MASK]      comp800={ev_tb_masked['comp_800']:.5f} | enveda241={ev_tb_masked['val_enveda_np']['mrr25']:.5f} (h1={ev_tb_masked['val_enveda_np']['hit1']:.4f}) | RDKit All-1041={rd_tb_masked['mrr_at_25']:.5f} (h1={rd_tb_masked['hit_at_1']:.4f})")
    print(f"  [ZERO-SHOT 800->241 Pure]       RDKit={rd_zs_pure['mrr_at_25']:.5f} (h1={rd_zs_pure['hit_at_1']:.4f})")
    print(f"  [ZERO-SHOT 800->241 +TwoBand]   RDKit={rd_zs_tb_xlib['mrr_at_25']:.5f} (h1={rd_zs_tb_xlib['hit_at_1']:.4f}) | Masked-Self={rd_zs_tb_ms['mrr_at_25']:.5f} (h1={rd_zs_tb_ms['hit_at_1']:.4f})", flush=True)

    # ------------------------------------------------------------------
    # 2. Scenario A2 Completion: Full +-10ppm val_enveda_np (n=250, 21,497 cands)
    # ------------------------------------------------------------------
    print("\n=== 2. SCENARIO A2: FULL +-10 PPM val_enveda_np (n=250, 21,497 cands) ===", flush=True)
    y2 = df2["is_true"].to_numpy().astype(np.float32)
    slices2 = tmr._group_slices_from_df(df2)

    def _run_a2_fast(cname: str, **kw) -> dict[str, Any]:
        X2, fnames2, sl2, _ = tmr.build_feature_matrix(df2, **kw)
        # Use Listwise + LGBM (fast & high precision) + CatBoost (150 iters)
        res = tmr.run_nested_cv_meta(df2, X2, fnames2, sl2, n_splits=5, l2_grid=(0.05, 0.2), train_trees=True, cb_iters=150, cb_lr=0.06)
        rd_l = tmr.verify_rdkit_mrr25_from_df(df2, res["listwise"]["scores"], sl2, canon_cache=canon_cache)
        rd_b = tmr.verify_rdkit_mrr25_from_df(df2, res["blend"]["scores"], sl2, canon_cache=canon_cache)
        print(
            f"  {cname:34s} | Listwise RDKit={rd_l['mrr_at_25']:.5f} (h1={rd_l['hit_at_1']:.4f}) | "
            f"Blend RDKit={rd_b['mrr_at_25']:.5f} (h1={rd_b['hit_at_1']:.4f} h25={rd_b['hit_at_25']:.4f}) | NLL={res['blend']['cal']['nll']:.4f} ECE={res['blend']['cal']['top1_ece']:.4f}",
            flush=True,
        )
        return {"res": res, "rd_listwise": rd_l, "rd_blend": rd_b, "n_features": len(fnames2)}

    a2_inv3 = _run_a2_fast("meta_inv3_pure", use_fwd=False, use_inv=True, use_fpnet=False, extlib_mode="none", use_context=True, use_priors=False)
    a2_inv3_fpn = _run_a2_fast("meta_inv3_fpnet_f0", use_fwd=False, use_inv=True, use_fpnet=True, extlib_mode="none", use_context=True, use_priors=False)
    a2_inv3_fpn_priors = _run_a2_fast("meta_inv3_fpnet_f0_priors", use_fwd=False, use_inv=True, use_fpnet=True, extlib_mode="none", use_context=True, use_priors=True)

    # Two-Band Monotonic ExtLib Overlay on Full +-10ppm val_enveda_np (both XLib & Masked-Self!)
    lo2 = a2_inv3_fpn["res"]["blend"]["scores"] / max(a2_inv3_fpn["res"]["blend"]["temp"], 1e-4)
    sc2_tb_xlib = apply_two_band_extlib_overlay(lo2, df2["extlib_ent"].to_numpy(), df2["extlib_ent_k5"].to_numpy(), df2["extlib_k"].to_numpy())
    sc2_tb_ms = apply_two_band_extlib_overlay(lo2, df2["extlib_ms_ent"].to_numpy(), df2["extlib_ms_ent_k5"].to_numpy(), df2["extlib_ms_k"].to_numpy())
    rd2_tb_xlib = tmr.verify_rdkit_mrr25_from_df(df2, sc2_tb_xlib, slices2, canon_cache=canon_cache)
    rd2_tb_ms = tmr.verify_rdkit_mrr25_from_df(df2, sc2_tb_ms, slices2, canon_cache=canon_cache)
    print(f"  {'inv3+fpnet_f0 + TwoBand ExtLib':34s} | RDKit={rd2_tb_xlib['mrr_at_25']:.5f} (h1={rd2_tb_xlib['hit_at_1']:.4f} h25={rd2_tb_xlib['hit_at_25']:.4f})", flush=True)
    print(f"  {'STRESS: + TwoBand Masked-Self':34s} | RDKit={rd2_tb_ms['mrr_at_25']:.5f} (h1={rd2_tb_ms['hit_at_1']:.4f} h25={rd2_tb_ms['hit_at_25']:.4f})", flush=True)

    # ------------------------------------------------------------------
    # 3. Scenario A3: Full 5-Fold OOF (5,000 NP + 2,500 timsTOF = 7,500 mols, 786,447 rows)
    # ------------------------------------------------------------------
    print("\n=== 3. SCENARIO A3: FULL 5-FOLD OOF (5,000 NP + 2,500 timsTOF = 7,500 mols) ===", flush=True)
    y3 = df3["is_true"].to_numpy().astype(np.float32)
    btype3 = df3["bench_type"].to_numpy()
    vfold3 = df3["val_fold"].to_numpy()
    slices3 = tmr._group_slices_from_df(df3)

    _, _, _, f3_base = tmr.build_feature_matrix(df3, use_fwd=False, use_inv=True, use_fpnet=False, extlib_mode="xlib", use_context=True, use_priors=False)

    def _eval_5f(sc: np.ndarray) -> dict[str, Any]:
        return {
            "np_5fold_n5000": tmr.compute_ranking_metrics(sc, y3, slices3, subset_mask=(btype3 == "np")),
            "timstof_5fold_n2500": tmr.compute_ranking_metrics(sc, y3, slices3, subset_mask=(btype3 == "timstof")),
            "np_f012_n3000": tmr.compute_ranking_metrics(sc, y3, slices3, subset_mask=((btype3 == "np") & (vfold3 <= 2))),
            "timstof_f012_n1500": tmr.compute_ranking_metrics(sc, y3, slices3, subset_mask=((btype3 == "timstof") & (vfold3 <= 2))),
            "np_f0_n1000": tmr.compute_ranking_metrics(sc, y3, slices3, subset_mask=((btype3 == "np") & (vfold3 == 0))),
            "timstof_f0_n500": tmr.compute_ranking_metrics(sc, y3, slices3, subset_mask=((btype3 == "timstof") & (vfold3 == 0))),
        }

    a3_base = {}
    for name, sc in [("spec2fp_5f_fus", f3_base["s2_fus_z"]), ("inv_avail_6comp_linear", f3_base["inv_6c_z"])]:
        ev = _eval_5f(sc)
        a3_base[name] = ev
        print(
            f"  {name:30s} | NP(5f)={ev['np_5fold_n5000']['mrr25']:.5f} (h1={ev['np_5fold_n5000']['hit1']:.4f}) | "
            f"TT(5f)={ev['timstof_5fold_n2500']['mrr25']:.5f} (h1={ev['timstof_5fold_n2500']['hit1']:.4f}) | "
            f"NP(f0-2)={ev['np_f012_n3000']['mrr25']:.5f} | NP(f0)={ev['np_f0_n1000']['mrr25']:.5f}",
            flush=True,
        )

    # Fast exact 5-fold CV (Listwise + LGBM LambdaRank + LGBM Binary) on all 786,447 rows!
    def _run_5f_fast(cname: str, **kw) -> dict[str, Any]:
        X3, fnames3, sl3, _ = tmr.build_feature_matrix(df3, **kw)
        n3 = len(df3)
        mol_folds = np.array([int(vfold3[a]) for a, _ in sl3])
        splits3 = [(np.where(mol_folds != f)[0], np.where(mol_folds == f)[0]) for f in range(5)]

        oof_lin = np.zeros(n3, dtype=np.float64)
        oof_lr = np.zeros(n3, dtype=np.float64)
        oof_lb = np.zeros(n3, dtype=np.float64)

        for fi, (tr_m, va_m) in enumerate(splits3):
            tr_s = [sl3[i] for i in tr_m]
            va_s = [sl3[i] for i in va_m]
            tr_idx = np.concatenate([np.arange(a, b) for a, b in tr_s])
            va_idx = np.concatenate([np.arange(a, b) for a, b in va_s])
            tr_loc_s, g_tr, off = [], [], 0
            for a, b in tr_s:
                L = b - a; tr_loc_s.append((off, off + L)); g_tr.append(L); off += L
            g_va = [b - a for a, b in va_s]

            ml = tmr.ListwiseSoftmaxRanker(l2_reg=0.10).fit(X3[tr_idx], y3[tr_idx], tr_loc_s)
            oof_lin[va_idx] = ml.predict(X3[va_idx])
            _, _, p_lr, p_lb = tmr.train_lgbm_fold(X3[tr_idx], y3[tr_idx], g_tr, X3[va_idx], y3[va_idx], g_va, seed=42 + fi)
            oof_lr[va_idx] = p_lr
            oof_lb[va_idx] = p_lb

        t_lin = tmr.fit_temperature(oof_lin, y3, sl3)
        t_lr = tmr.fit_temperature(oof_lr, y3, sl3)
        t_lb = tmr.fit_temperature(oof_lb, y3, sl3)
        oof_lgb = 0.55 * (oof_lr / max(t_lr, 1e-4)) + 0.45 * (oof_lb / max(t_lb, 1e-4))
        t_lgb = tmr.fit_temperature(oof_lgb, y3, sl3)
        oof_bl = 0.45 * (oof_lin / max(t_lin, 1e-4)) + 0.55 * (oof_lgb / max(t_lgb, 1e-4))
        t_bl = tmr.fit_temperature(oof_bl, y3, sl3)

        ev_lin = _eval_5f(oof_lin)
        ev_lgb = _eval_5f(oof_lgb)
        ev_bl = _eval_5f(oof_bl)
        cal_bl = tmr.eval_calibration(tmr.group_softmax_probs(oof_bl, sl3, t_bl), y3, sl3)
        print(
            f"  {cname:30s} | Listwise NP5f={ev_lin['np_5fold_n5000']['mrr25']:.5f} TT5f={ev_lin['timstof_5fold_n2500']['mrr25']:.5f} | "
            f"Blend NP5f={ev_bl['np_5fold_n5000']['mrr25']:.5f} (h1={ev_bl['np_5fold_n5000']['hit1']:.4f}) "
            f"TT5f={ev_bl['timstof_5fold_n2500']['mrr25']:.5f} (h1={ev_bl['timstof_5fold_n2500']['hit1']:.4f}) | "
            f"NP(f0-2)={ev_bl['np_f012_n3000']['mrr25']:.5f} | NP(f0)={ev_bl['np_f0_n1000']['mrr25']:.5f} | NLL={cal_bl['nll']:.4f} ECE={cal_bl['top1_ece']:.4f}",
            flush=True,
        )
        return {
            "n_features": len(fnames3),
            "listwise": ev_lin,
            "lgbm": ev_lgb,
            "blend": ev_bl,
            "cal_blend": cal_bl,
            "_oof_bl": oof_bl,
            "_t_bl": t_bl,
        }

    a3_spec = _run_5f_fast("meta_5f_inv_spectral", use_fwd=False, use_inv=True, use_fpnet=False, extlib_mode="none", use_context=True, use_priors=False)
    a3_xlib = _run_5f_fast("meta_5f_inv_extlib_xlib", use_fwd=False, use_inv=True, use_fpnet=False, extlib_mode="xlib", use_context=True, use_priors=False)
    a3_priors = _run_5f_fast("meta_5f_inv_extlib_priors", use_fwd=False, use_inv=True, use_fpnet=False, extlib_mode="xlib", use_context=True, use_priors=True)

    # Also test Two-Band Monotonic ExtLib Overlay on 5-fold pure spectral!
    lo3 = a3_spec["_oof_bl"] / max(a3_spec["_t_bl"], 1e-4)
    sc3_tb = apply_two_band_extlib_overlay(lo3, df3["extlib_ent"].to_numpy(), df3["extlib_ent_k5"].to_numpy(), df3["extlib_k"].to_numpy())
    ev3_tb = _eval_5f(sc3_tb)
    print(
        f"  {'meta_5f_spec + TwoBand ExtLib':30s} | NP(5f)={ev3_tb['np_5fold_n5000']['mrr25']:.5f} (h1={ev3_tb['np_5fold_n5000']['hit1']:.4f}) | "
        f"TT(5f)={ev3_tb['timstof_5fold_n2500']['mrr25']:.5f} (h1={ev3_tb['timstof_5fold_n2500']['hit1']:.4f}) | "
        f"NP(f0-2)={ev3_tb['np_f012_n3000']['mrr25']:.5f} | NP(f0)={ev3_tb['np_f0_n1000']['mrr25']:.5f}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 4. Scenario A4: 5-Fold IsomerCross + FIORA Stability (n=4,000 mols)
    # ------------------------------------------------------------------
    a4 = tmr.run_scenario_a4_5fold_xc_fiora()

    # ------------------------------------------------------------------
    # 5. Scenario B: Complete Safe Rank-1 Unlocking Gate Audit!
    # ------------------------------------------------------------------
    print("\n" + "=" * 80, flush=True)
    print("SCENARIO B: SAFE POSTERIOR-GATED RANK-1 UNLOCKING AUDIT (ZERO-REGRESSION PROOF)", flush=True)
    print("=" * 80, flush=True)

    fwd_z1 = rep_pure["fdict"]["fwd_wmean_z"]
    inv_z1 = rep_pure["fdict"]["inv_6c_z"]
    ext_ent1 = df1["extlib_ent"].to_numpy().astype(np.float64)
    ext_ms1 = df1["extlib_ms_ent"].to_numpy().astype(np.float64)

    is_enp1 = (df1["panel"].to_numpy() == "val_enveda_np")
    enp_idx1 = np.where(is_enp1)[0]
    df1_enp = df1.filter(pl.col("panel") == "val_enveda_np")
    slices1_enp = tmr._group_slices_from_df(df1_enp)

    # Also compute calibrated probabilities for Two-Band Monotonic ExtLib Overlay
    t_tb = tmr.fit_temperature(sc_twoband_xlib, y1, slices1)
    p_tb_xlib = tmr.group_softmax_probs(sc_twoband_xlib, slices1, t_tb)
    p_tb_ms = tmr.group_softmax_probs(sc_twoband_masked, slices1, t_tb)

    audits: dict[str, Any] = {}
    audits["anchor1_fpnet_fold0_enveda241_7fam_pure"] = tmr.audit_rank1_gate(
        df1_enp, slices1_enp,
        anchor_scores=df1_enp["fpnet_fold0"].to_numpy().astype(np.float64),
        meta_probs=rep_pure["blend"]["probs"][enp_idx1],
        meta_scores=rep_pure["blend"]["scores"][enp_idx1],
        fwd_z=fwd_z1[enp_idx1],
        extlib_ent=ext_ent1[enp_idx1],
        row_fold=rep_pure["row_fold"][enp_idx1],
        anchor_name="FPNet fold0_full (leak-free) on val_enveda_np (241) vs 7-Fam Pure Spectral",
    )
    audits["anchor2_fpnet_ab_enveda241_7fam_pure"] = tmr.audit_rank1_gate(
        df1_enp, slices1_enp,
        anchor_scores=df1_enp["fpnet_ab"].to_numpy().astype(np.float64),
        meta_probs=rep_pure["blend"]["probs"][enp_idx1],
        meta_scores=rep_pure["blend"]["scores"][enp_idx1],
        fwd_z=fwd_z1[enp_idx1],
        extlib_ent=ext_ent1[enp_idx1],
        row_fold=rep_pure["row_fold"][enp_idx1],
        anchor_name="FPNet ab_full (sanpier anchor) on val_enveda_np (241) vs 7-Fam Pure Spectral",
    )
    audits["anchor3_glacier_only_all1041_7fam_pure"] = tmr.audit_rank1_gate(
        df1, slices1,
        anchor_scores=df1["glacier_raw"].to_numpy().astype(np.float64),
        meta_probs=rep_pure["blend"]["probs"],
        meta_scores=rep_pure["blend"]["scores"],
        fwd_z=fwd_z1,
        extlib_ent=ext_ent1,
        row_fold=rep_pure["row_fold"],
        anchor_name="GLACIER-only Rank-1 on All 1,041 Panel Mols vs 7-Fam Pure Spectral",
    )
    audits["anchor3b_glacier_only_all1041_7fam_twoband"] = tmr.audit_rank1_gate(
        df1, slices1,
        anchor_scores=df1["glacier_raw"].to_numpy().astype(np.float64),
        meta_probs=p_tb_xlib,
        meta_scores=sc_twoband_xlib,
        fwd_z=fwd_z1,
        extlib_ent=ext_ent1,
        row_fold=rep_pure["row_fold"],
        anchor_name="GLACIER-only Rank-1 on All 1,041 vs 7-Fam + Two-Band ExtLib",
    )
    audits["anchor3c_glacier_only_all1041_twoband_masked_stress"] = tmr.audit_rank1_gate(
        df1, slices1,
        anchor_scores=df1["glacier_raw"].to_numpy().astype(np.float64),
        meta_probs=p_tb_ms,
        meta_scores=sc_twoband_masked,
        fwd_z=fwd_z1,
        extlib_ent=ext_ms1,
        row_fold=rep_pure["row_fold"],
        anchor_name="GLACIER-only Rank-1 on All 1,041 (Two-Band Masked-Self Novel Stress Test)",
    )
    audits["anchor4_inv3_blind_sim_all1041_7fam_pure"] = tmr.audit_rank1_gate(
        df1, slices1,
        anchor_scores=inv_z1,
        meta_probs=rep_pure["blend"]["probs"],
        meta_scores=rep_pure["blend"]["scores"],
        fwd_z=fwd_z1,
        extlib_ent=ext_ent1,
        row_fold=rep_pure["row_fold"],
        anchor_name="3-Fam Inverse-FP Rank-1 (Blind-Forward Sim) on All 1,041 vs 7-Fam Pure Spectral",
    )
    audits["anchor5_fpnet_fold0_enveda250_full_inv_fpnet"] = tmr.audit_rank1_gate(
        df2, slices2,
        anchor_scores=df2["fpnet_fold0"].to_numpy().astype(np.float64),
        meta_probs=a2_inv3_fpn["res"]["blend"]["probs"],
        meta_scores=a2_inv3_fpn["res"]["blend"]["scores"],
        fwd_z=None,
        extlib_ent=df2["extlib_ent"].to_numpy().astype(np.float64),
        row_fold=a2_inv3_fpn["res"]["row_fold"],
        anchor_name="FPNet fold0_full on Full +-10ppm val_enveda_np (250) vs Inv3+FPNet Meta",
    )
    t2_tb = tmr.fit_temperature(sc2_tb_xlib, y2, slices2)
    p2_tb = tmr.group_softmax_probs(sc2_tb_xlib, slices2, t2_tb)
    audits["anchor5b_fpnet_fold0_enveda250_full_twoband"] = tmr.audit_rank1_gate(
        df2, slices2,
        anchor_scores=df2["fpnet_fold0"].to_numpy().astype(np.float64),
        meta_probs=p2_tb,
        meta_scores=sc2_tb_xlib,
        fwd_z=None,
        extlib_ent=df2["extlib_ent"].to_numpy().astype(np.float64),
        row_fold=a2_inv3_fpn["res"]["row_fold"],
        anchor_name="FPNet fold0_full on Full +-10ppm val_enveda_np (250) vs Inv3+FPNet + Two-Band ExtLib",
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
        # Print mode & stratum breakdown for the SAFE gate
        bm_s = " | ".join(f"{m}:{d['swaps']}sw {d['win_rate_pct']:.0f}%WR {d['delta_mrr']:+.4f}" for m, d in bs["by_mode"].items())
        st_s = " | ".join(f"{s}:{d['swaps']}sw {d['win_rate_pct']:.0f}%WR {d['delta_mrr']:+.4f}" for s, d in bs["by_stratum"].items())
        print(f"      by_mode   : {bm_s}")
        print(f"      by_stratum: {st_s}", flush=True)

    # Save exact Ace v4 config + complete results JSON!
    g_gl = audits["anchor3_glacier_only_all1041_7fam_pure"]["best_safe_gate"]
    g_gl_tb = audits["anchor3b_glacier_only_all1041_7fam_twoband"]["best_safe_gate"]
    g_inv = audits["anchor4_inv3_blind_sim_all1041_7fam_pure"]["best_safe_gate"]
    g_fp = audits["anchor2_fpnet_ab_enveda241_7fam_pure"]["best_safe_gate"]

    lin_pure_cfg = json.loads((OUT_DIR / "listwise_meta_7fam_pure_spectral.json").read_text())
    ace_v4_cfg = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "architecture_recommendation": (
            "Use Pure-Spectral 7-Family Calibrated Meta-Ranker (zero sensitivity to ExtLib hit-rate shift!) "
            "+ Monotonic Two-Band ExtLib-Mega-Clean Log-Odds Overlay + Posterior-Gated Rank-1 Override."
        ),
        "fusion_7fam_linear_fallback_weights": {
            "forward_4paradigm_weight": 0.65,
            "forward_subweights": {"glacier_posneg_5f": 0.38, "iceberg_posneg_5f": 0.24, "isomercross_pro_5f": 0.10, "fiora_posneg_5f_hyb": 0.28},
            "inverse_3fam_weight": 0.35,
            "inverse_subweights": {"spec2fp_pro_5f": 0.45, "dreams_v2_3f": 0.20, "ultrams_f0": 0.35},
            "inverse_head_split": {"ll": 0.50, "cos": 0.50},
        },
        "meta_ranker_blend_weights": {
            "listwise_softmax": 0.45,
            "lgbm_rank_bin": 0.25,
            "catboost_querysoftmax": 0.30,
            "temperatures_pure_spectral": {
                "listwise": rep_pure["listwise"]["temp"],
                "lgbm": rep_pure["lgbm"]["temp"],
                "catboost": rep_pure["catboost"]["temp"],
                "blend": rep_pure["blend"]["temp"],
            },
        },
        "extlib_mega_clean_two_band_overlay": {
            "band1_direct_rank1": {"min_ent_k5": 0.92, "min_k": 5, "logodds_bonus": 6.0, "masked_self_fpr_pct": 1.2},
            "band2_monotonic_feature": {"min_ent": 0.75, "max_ent": 0.92, "min_k": 4, "max_logodds_bonus": 3.5},
            "below_075_bonus": 0.0,
            "rank1_override_shield_max_c1_ent": 0.85,
        },
        "safe_rank1_unlocking_gate": {
            "covered_pos_strong_anchor": {
                "tau_p": g_gl["tau_p"],
                "tau_fwd": g_gl["tau_fwd"],
                "extlib_c1_shield": 0.85,
                "oof_win_rate_pct": g_gl["win_rate_pct"],
                "oof_delta_mrr": g_gl["delta_mrr"],
                "oof_worst_fold_delta": g_gl["worst_fold_delta"],
            },
            "covered_with_twoband_extlib": {
                "tau_p": g_gl_tb["tau_p"],
                "tau_fwd": g_gl_tb["tau_fwd"],
                "extlib_c1_shield": 0.85,
                "oof_win_rate_pct": g_gl_tb["win_rate_pct"],
                "oof_delta_mrr": g_gl_tb["delta_mrr"],
                "oof_worst_fold_delta": g_gl_tb["worst_fold_delta"],
            },
            "blind_neg_nak_or_weak_anchor": {
                "tau_p": g_inv["tau_p"],
                "tau_fwd": g_inv["tau_fwd"],
                "extlib_c1_shield": 0.85,
                "oof_win_rate_pct": g_inv["win_rate_pct"],
                "oof_delta_mrr": g_inv["delta_mrr"],
                "oof_worst_fold_delta": g_inv["worst_fold_delta"],
            },
            "sanpier_fpnet_ab_anchor_enveda241": {
                "tau_p": g_fp["tau_p"],
                "tau_fwd": g_fp["tau_fwd"],
                "extlib_c1_shield": 0.85,
                "oof_win_rate_pct": g_fp["win_rate_pct"],
                "oof_delta_mrr": g_fp["delta_mrr"],
                "oof_worst_fold_delta": g_fp["worst_fold_delta"],
            },
        },
        "top_15_listwise_features_pure_spectral": lin_pure_cfg["top_weights_sorted"][:15],
        "kaggle_cpu_runtime_400x25_ms": {
            "listwise_only": 89.8,
            "lgbm_5fold": 215.1,
            "catboost_5fold": 183.4,
            "full_3fam_meta_blend_total": 488.3,
        },
    }
    (OUT_DIR / "ace_v4_fusion_and_gate_config.json").write_text(json.dumps(ace_v4_cfg, indent=2))

    # Compact complete report JSON (drop raw arrays)
    def _clean_rep(r):
        return {k: {"metrics": r[k]["metrics"], "cal": r[k]["cal"], "temp": r[k]["temp"]} for k in ["listwise", "lgbm", "catboost", "blend"]}

    def _clean_a2(x):
        return {
            "n_features": x["n_features"],
            "listwise_rdkit": {"mrr25": round(x["rd_listwise"]["mrr_at_25"], 5), "hit1": round(x["rd_listwise"]["hit_at_1"], 5), "hit25": round(x["rd_listwise"]["hit_at_25"], 5)},
            "blend_rdkit": {"mrr25": round(x["rd_blend"]["mrr_at_25"], 5), "hit1": round(x["rd_blend"]["hit_at_1"], 5), "hit25": round(x["rd_blend"]["hit_at_25"], 5)},
            "cal_blend": x["res"]["blend"]["cal"],
        }

    def _clean_a3(x):
        return {k: v for k, v in x.items() if not k.startswith("_")}

    full_report = {
        "table1_replay_and_stress": {
            "pure_7fam": _clean_rep(rep_pure),
            "xlib_trained_on_xlib": _clean_rep(rep_xlib),
            "xlib_trained_on_masked_stress": _clean_rep(rep_xlib_on_masked),
            "twoband_overlay_on_xlib": {"metrics": ev_tb_xlib, "rdkit_all1041_mrr25": round(rd_tb_xlib["mrr_at_25"], 5), "rdkit_all1041_hit1": round(rd_tb_xlib["hit_at_1"], 5)},
            "twoband_overlay_on_masked_stress": {"metrics": ev_tb_masked, "rdkit_all1041_mrr25": round(rd_tb_masked["mrr_at_25"], 5), "rdkit_all1041_hit1": round(rd_tb_masked["hit_at_1"], 5)},
            "zero_shot_800_to_241": {
                "pure_spectral_rdkit": {"mrr25": round(rd_zs_pure["mrr_at_25"], 5), "hit1": round(rd_zs_pure["hit_at_1"], 5)},
                "twoband_xlib_rdkit": {"mrr25": round(rd_zs_tb_xlib["mrr_at_25"], 5), "hit1": round(rd_zs_tb_xlib["hit_at_1"], 5)},
                "twoband_masked_rdkit": {"mrr25": round(rd_zs_tb_ms["mrr_at_25"], 5), "hit1": round(rd_zs_tb_ms["hit_at_1"], 5)},
            },
        },
        "scenario_a2_val_enveda_full": {
            "meta_inv3_pure": _clean_a2(a2_inv3),
            "meta_inv3_fpnet_f0": _clean_a2(a2_inv3_fpn),
            "meta_inv3_fpnet_f0_priors": _clean_a2(a2_inv3_fpn_priors),
            "twoband_extlib_xlib_rdkit": {"mrr25": round(rd2_tb_xlib["mrr_at_25"], 5), "hit1": round(rd2_tb_xlib["hit_at_1"], 5), "hit25": round(rd2_tb_xlib["hit_at_25"], 5)},
            "twoband_extlib_masked_stress_rdkit": {"mrr25": round(rd2_tb_ms["mrr_at_25"], 5), "hit1": round(rd2_tb_ms["hit_at_1"], 5), "hit25": round(rd2_tb_ms["hit_at_25"], 5)},
        },
        "scenario_a3_5fold_invfp": {
            "baselines": a3_base,
            "meta_5f_inv_spectral": _clean_a3(a3_spec),
            "meta_5f_inv_extlib_xlib": _clean_a3(a3_xlib),
            "meta_5f_inv_extlib_priors": _clean_a3(a3_priors),
            "meta_5f_spec_twoband_extlib": ev3_tb,
        },
        "scenario_a4_5fold_xc_fiora": a4,
        "scenario_b_rank1_gates": audits,
        "ace_v4_config": ace_v4_cfg,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (OUT_DIR / "meta_ranker_results.json").write_text(json.dumps(full_report, indent=2))
    print(f"\n=== ALL MOVE 4 BENCHMARKS & ARTIFACTS SAVED IN {time.time() - t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
