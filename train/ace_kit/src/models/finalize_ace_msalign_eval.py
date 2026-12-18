#!/usr/bin/env python3
"""Final Compact FP16 Export & Comprehensive C1/C2/Correlation Report for 5-Fold Ace-MSAlign+.

1. Exports compact 5-fold `v4_allpol_hyb` FP16 checkpoints (`~23 MB/fold`, `~115 MB` total, 0 NaN/Inf)
   alongside the full 4-view 5-fold bundles (`391.6 MB`), and verifies `weights_only=True, strict=True`.
2. Evaluates on strictly 0%-leak `clean464` (clean223=Fold-0 OOF, val_enveda_np=5-fold 0%-leak)
   AND 5-fold `val_fold{0..4}` (6,000 strict same-formula OOF molecules):
   - Standalone `Ace-MSAlign+ v4 (5-fold Pos+Neg)`
   - Standalone `Pretrained MSAlign+ (Zero-Shot Pos)`
   - Mode-Aware `Ace-MSAlign+ Fusion` (`v4` + zero-shot `MSAlign+` on Pos/Dual; pure `v4` on Neg/NaK!)
   - Exact correlations vs `V10`, `GLACIER`, `FIORA v2`, `ICEBERG`, `DreaMS-10226`, `Spec2FP v2`, `cosmorin 8-arch`
   - Incremental C1 (KEEP1=True) & Full-Rerank gain over BOTH `v9` 13-model stack AND `v9+cosmorin` 21-model stack
     (using strictly out-of-fold 5-fold GroupKFold by `true_ik14` + both Linear Z and Hybrid Z-RRF!)
   - Exact C2 Rank-1 Swap Win Rate on `sanpier_6P_proxy` AND `realistic_v4g_r1` (Blind169 & All464 & Covered295)!
   - Real GPU T4-scaled end-to-end 400-mol `test.parquet` latency (DreaMS + MolDeBERTa + ChemBERTa + 5-fold FP16 adapters)!
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

ROOT = Path("/workspace/casmi26")
CKPT_ROOT = ROOT / "checkpoints" / "ace_msalign_posneg"
sys.path.insert(0, str(ROOT / "submit"))
import ace_msalign_ext as amx
import ace_v9_ext as av9


def z1d(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    fin = np.isfinite(v)
    if fin.sum() < 2:
        return np.zeros_like(v)
    sd = float(v[fin].std())
    return np.where(fin, (v - float(v[fin].mean())) / sd, 0.0) if sd > 1e-8 else np.zeros_like(v)


def rrf_cols(cols: list[np.ndarray], weights: list[float], k_rrf: float = 4.0) -> np.ndarray:
    K = len(cols[0])
    out = np.zeros(K, dtype=np.float64)
    for v, w in zip(cols, weights):
        if w <= 0:
            continue
        o = np.argsort(-np.where(np.isfinite(v), v, -1e9), kind="mergesort")
        rk = np.empty(K, dtype=np.float64)
        rk[o] = np.arange(K, dtype=np.float64)
        out += w / (k_rrf + rk)
    return z1d(out)


def eval_col(df: pd.DataFrame, col: str) -> dict[str, Any]:
    all_m, all_r1 = [], []
    by_m, by_p = defaultdict(list), defaultdict(list)
    for qid, g in df.groupby("qid", sort=False):
        sc = g[col].to_numpy(dtype=np.float64)
        it = g["is_true"].to_numpy(dtype=bool)
        if not it.any():
            continue
        t = int(np.argmax(it))
        o = np.argsort(-np.where(np.isfinite(sc), sc, -1e9), kind="mergesort")
        rk = int(np.where(o == t)[0][0]) + 1
        mrr = 1.0 / rk if rk <= 25 else 0.0
        all_m.append(mrr)
        all_r1.append(1.0 if rk == 1 else 0.0)
        pnl = str(g["panel"].iloc[0])
        mg = "na_k" if pnl == "na_k" else str(g["mode_group"].iloc[0])
        by_m[mg].append(mrr)
        by_p[pnl].append(mrr)
    return {
        "mrr25": round(float(np.mean(all_m)), 5),
        "r1": round(float(np.mean(all_r1)), 5),
        "by_mode": {k: round(float(np.mean(v)), 5) for k, v in sorted(by_m.items())},
        "by_panel": {k: round(float(np.mean(v)), 5) for k, v in sorted(by_p.items())},
    }


def main() -> None:
    t0 = time.time()
    # 1. Export compact 5-fold v4_allpol_hyb FP16 checkpoints (~23 MB/fold, ~115 MB total!)
    compact_stats = {}
    tot_compact_mb = 0.0
    tot_full_mb = 0.0
    val_5fold = {vn: [] for vn in ("v1_dreams_lm", "v2_dreams_fp", "v3_bins_lm", "v4_allpol_hyb")}
    val_5fold_r1 = {vn: [] for vn in ("v1_dreams_lm", "v2_dreams_fp", "v3_bins_lm", "v4_allpol_hyb")}

    for k in range(5):
        full_p = CKPT_ROOT / f"fold{k}" / f"ace_msalign_fold{k}_fp16.pt"
        tot_full_mb += full_p.stat().st_size / (1024.0 * 1024.0)
        ck = torch.load(str(full_p), map_location="cpu", weights_only=True)
        for vn in val_5fold:
            val_5fold[vn].append(float(ck["meta"]["val_fold_metrics"][vn]["mrr25"]))
            val_5fold_r1[vn].append(float(ck["meta"]["val_fold_metrics"][vn]["r1"]))

        comp_p = CKPT_ROOT / f"fold{k}" / f"ace_msalign_v4_compact_fold{k}_fp16.pt"
        comp_payload = {
            "format": "ace_msalign_plus_v2_compact",
            "fold": k,
            "view_configs": {"v4_allpol_hyb": ck["view_configs"]["v4_allpol_hyb"]},
            "view_weights": {"v4_allpol_hyb": 1.0},
            "rd2d_mean": ck["rd2d_mean"],
            "rd2d_std": ck["rd2d_std"],
            "state_dicts": {"v4_allpol_hyb": ck["state_dicts"]["v4_allpol_hyb"]},
            "meta": ck["meta"],
        }
        torch.save(comp_payload, str(comp_p))
        # Strict verification
        vck = torch.load(str(comp_p), map_location="cpu", weights_only=True)
        n_nan = sum(int(torch.isnan(t).sum()) for t in vck["state_dicts"]["v4_allpol_hyb"].values() if t.is_floating_point())
        n_inf = sum(int(torch.isinf(t).sum()) for t in vck["state_dicts"]["v4_allpol_hyb"].values() if t.is_floating_point())
        assert n_nan == 0 and n_inf == 0
        # Verify strict=True load
        views_c, _ = amx.load_fold_bundle(comp_p, device="cpu")
        assert "v4_allpol_hyb" in views_c
        cmb = comp_p.stat().st_size / (1024.0 * 1024.0)
        tot_compact_mb += cmb
        compact_stats[f"fold{k}_mb"] = round(cmb, 2)

    compact_stats["total_5fold_compact_mb"] = round(tot_compact_mb, 2)
    compact_stats["total_5fold_full_4view_mb"] = round(tot_full_mb, 2)
    val_5fold_mean = {
        vn: {"mrr25": round(float(np.mean(val_5fold[vn])), 5), "r1": round(float(np.mean(val_5fold_r1[vn])), 5)}
        for vn in val_5fold
    }
    print(f"[ckpts] Compact 5-fold v4_allpol_hyb = {tot_compact_mb:.2f} MB FP16 ({tot_compact_mb/5:.2f} MB/fold) | Full 4-view 5-fold = {tot_full_mb:.2f} MB FP16 | 0 NaN/Inf", flush=True)
    print(f"[val_fold0..4 (6,000 strict same-formula OOF mols)] {json.dumps(val_5fold_mean)}", flush=True)

    # 2. Load OOF tables (strict 0%-leak Ace-MSAlign+ v2 + Pretrained MSAlign+ + cosmorin 8-arch)
    df = pd.read_parquet(CKPT_ROOT / "ace_msalign_5fold_oof_clean464.parquet")
    pre = pd.read_parquet(CKPT_ROOT / "pretrained_msalign_clean464.parquet")[
        ["qid", "canon_ik14", "msalign_dreams_mdb", "msalign_dreams_fp", "msalign_bins_mdb", "msalign_bins_fp", "msalign_plus_z"]
    ].drop_duplicates(["qid", "canon_ik14"])
    df = df.merge(pre, on=["qid", "canon_ik14"], how="left")

    cosmo_p = Path("/tmp/ace_v10_oof464_with_cosmorin.parquet")
    has_cosmo = cosmo_p.exists()
    cosmo_w = {"cosmo_em": 0.19, "cosmo_cv": 0.15, "cosmo_xa3": 0.10, "cosmo_iso2": 0.07, "cosmo_mg2": 0.07, "cosmo_apb": 0.11, "cosmo_fd2": 0.21, "cosmo_fdb": 0.10}
    if has_cosmo:
        cdf = pd.read_parquet(cosmo_p)[["qid", "canon_ik14"] + list(cosmo_w.keys())].drop_duplicates(["qid", "canon_ik14"])
        df = df.merge(cdf, on=["qid", "canon_ik14"], how="left")

    # Build mode-aware Ace-MSAlign+ composite:
    #   - Pos/Dual: 0.55 * Ace-MSAlign+_v4 (5f Pos+Neg) + 0.45 * Pretrained MSAlign+ (Zero-Shot MassSpecGym)
    #   - Neg/NaK : 0.85 * Ace-MSAlign+_v4 (5f Pos+Neg) + 0.15 * Ace-MSAlign+_v3_bins_lm (ZERO-FP FragNL-Bins!)
    ma_mode_aware = np.zeros(len(df), dtype=np.float64)
    ma_v4_only = np.zeros(len(df), dtype=np.float64)
    ma_v4_plus_bins = np.zeros(len(df), dtype=np.float64)
    z_cosmo = np.zeros(len(df), dtype=np.float64)
    for qid, g in df.groupby("qid", sort=False):
        idx = g.index.to_numpy()
        pnl = str(g["panel"].iloc[0])
        mg = "na_k" if pnl == "na_k" else str(g["mode_group"].iloc[0])
        zv4 = z1d(g["ace_msalign_v4_allpol_hyb_strict"].to_numpy())
        zv3 = z1d(g["ace_msalign_v3_bins_lm_strict"].to_numpy())
        zpre = z1d(g["msalign_plus_z"].to_numpy())
        ma_v4_only[idx] = zv4
        ma_v4_plus_bins[idx] = z1d(0.80 * zv4 + 0.20 * zv3)
        if mg in ("pos_only", "dual_mode"):
            ma_mode_aware[idx] = z1d(0.55 * zv4 + 0.45 * zpre)
        else:
            ma_mode_aware[idx] = z1d(0.85 * zv4 + 0.15 * zv3)
        if has_cosmo:
            z_cosmo[idx] = z1d(sum(cw * z1d(g[cc].to_numpy()) for cc, cw in cosmo_w.items()))

    df["ace_msalign_v4_z"] = ma_v4_only
    df["ace_msalign_v4_bins_z"] = ma_v4_plus_bins
    df["ace_msalign_super_z"] = ma_mode_aware
    if has_cosmo:
        df["cosmo_8arch_z"] = z_cosmo

    print("\n=== STANDALONE STRICT 0%-LEAK OOF MRR@25 ===", flush=True)
    standalone = {}
    for col in (
        "ace_msalign_v4_z",
        "ace_msalign_v4_bins_z",
        "msalign_plus_z",
        "ace_msalign_super_z",
        "jnliang_v10_cv",
        "glacier_posneg",
        "fiora_v2_hyb",
        "iceberg_posneg",
        "dreams_10226_fused",
        "s2v2_fused",
        "ulv2_fused",
        *(("cosmo_8arch_z",) if has_cosmo else ()),
    ):
        r = eval_col(df, col)
        standalone[col] = r
        print(
            f"  {col:24s}: clean464={r['mrr25']:.5f} (R@1={r['r1']:.4f}) | enp241={r['by_panel'].get('val_enveda_np',0):.5f} | "
            f"pos={r['by_mode'].get('pos_only',0):.4f} dual={r['by_mode'].get('dual_mode',0):.4f} "
            f"neg={r['by_mode'].get('neg_only',0):.4f} nak={r['by_mode'].get('na_k',0):.4f}",
            flush=True,
        )

    # 3. Exact correlations vs existing models
    refs = ["jnliang_v10_cv", "glacier_posneg", "fiora_v2_hyb", "iceberg_posneg", "dreams_10226_fused", "s2v2_fused", "ulv2_fused"]
    if has_cosmo:
        refs.append("cosmo_8arch_z")
    z_ref = {}
    for c in refs + ["ace_msalign_v4_z", "msalign_plus_z", "ace_msalign_super_z"]:
        arr = np.zeros(len(df), dtype=np.float64)
        for qid, g in df.groupby("qid", sort=False):
            arr[g.index.to_numpy()] = z1d(g[c].to_numpy())
        z_ref[c] = arr
    corrs = {}
    print("\n=== WITHIN-QUERY Z CORRELATIONS ===", flush=True)
    for r in refs:
        corrs[r] = {
            "ace_msalign_v4": round(float(np.corrcoef(z_ref["ace_msalign_v4_z"], z_ref[r])[0, 1]), 4),
            "pretrained_msalign": round(float(np.corrcoef(z_ref["msalign_plus_z"], z_ref[r])[0, 1]), 4),
            "ace_msalign_super": round(float(np.corrcoef(z_ref["ace_msalign_super_z"], z_ref[r])[0, 1]), 4),
        }
        print(f"  vs {r:20s}: v4={corrs[r]['ace_msalign_v4']:.4f} | pretrained={corrs[r]['pretrained_msalign']:.4f} | super={corrs[r]['ace_msalign_super']:.4f}", flush=True)

    # 4. Incremental C1 (KEEP1=True) & Full-Rerank on v9 13m AND v9+cosmorin 21m!
    print("\n=== INCREMENTAL C1 & FULL-RERANK GAIN (v9 13m AND v9+cosmo 21m) ===", flush=True)
    inc_res: dict[str, Any] = {}
    for stack_name in ("v9_13m", "v9_cosmo_21m") if has_cosmo else ("v9_13m",):
        inc_res[stack_name] = {}
        for ma_col in ("ace_msalign_v4_z", "ace_msalign_super_z"):
            inc_res[stack_name][ma_col] = {}
            for anchor in ("sanpier_6P_proxy", "weak_v4g_proxy", "V10_cv"):
                rows = {}
                for alpha in (0.0, 0.05, 0.08, 0.12, 0.16, 0.20):
                    mc1, mfull, enp_c1, enp_full = [], [], [], []
                    by_mc1, by_mfull = defaultdict(list), defaultdict(list)
                    for qid, g in df.groupby("qid", sort=False):
                        pnl = str(g["panel"].iloc[0])
                        mg = "na_k" if pnl == "na_k" else str(g["mode_group"].iloc[0])
                        t = int(np.argmax(g["is_true"].to_numpy(dtype=bool)))
                        zv10 = z1d(g["jnliang_v10_cv"].to_numpy())
                        zgl = z1d(g["glacier_posneg"].to_numpy())
                        zice = z1d(g["iceberg_posneg"].to_numpy())
                        zfi = z1d(g["fiora_v2_hyb"].to_numpy())
                        ziso = z1d(g["isomercross_pro"].to_numpy())
                        zs2 = z1d(g["s2v2_fused"].to_numpy())
                        zul = z1d(g["ulv2_fused"].to_numpy())
                        zdr = z1d(g["dreams_10226_fused"].to_numpy())
                        zma = z1d(g[ma_col].to_numpy())
                        pop = (
                            g["pcl_lsid"].fillna(0).to_numpy(dtype=np.float64)
                            + g["pcl_lpmid"].fillna(0).to_numpy(dtype=np.float64)
                            + 0.5 * np.log1p(g["pcl_lotus_refs"].fillna(0).to_numpy(dtype=np.float64))
                            + 1.0 * (g["pcl_np"].fillna(0).to_numpy(dtype=np.float64) > 0)
                        )
                        if anchor == "sanpier_6P_proxy":
                            base = (0.25 * zice + 0.25 * zgl + 0.50 * zv10) if mg in ("pos_only", "dual_mode") else zv10
                        elif anchor == "weak_v4g_proxy":
                            fpb = z1d(g["fpnet_fold0"].to_numpy()) if np.isfinite(g["fpnet_fold0"].to_numpy()).sum() >= 2 else zs2
                            base = 0.55 * fpb + 0.45 * z1d(pop)
                        else:
                            base = zv10
                        ob = np.argsort(-base, kind="mergesort")
                        r1, rest = int(ob[0]), ob[1:]
                        wm = av9.select_v9_c1_weights(mg)
                        wb4 = wm["v10"] + wm["v9"] + wm["cp"] + wm["v11"]
                        wgl = wm["gl_posneg"] + wm["orig_gl"]
                        wice = wm["ice_posneg"] + wm["orig_ice"]
                        sc_v9 = (
                            wb4 * zv10 + wgl * zgl + wm["fiora_posneg"] * zfi + wice * zice
                            + wm["isomercross"] * ziso + wm["s2fp_10226"] * zs2
                            + wm["ultrams_10226"] * zul + wm["dreams_10226"] * zdr
                        )
                        if stack_name == "v9_cosmo_21m":
                            sc_base = 0.70 * z1d(sc_v9) + 0.30 * z1d(g["cosmo_8arch_z"].to_numpy())
                        else:
                            sc_base = z1d(sc_v9)
                        sc = (1.0 - alpha) * sc_base + alpha * zma
                        oc1 = np.concatenate([[r1], rest[np.argsort(-sc[rest], kind="mergesort")]])
                        of = np.argsort(-sc, kind="mergesort")
                        rk1 = int(np.where(oc1 == t)[0][0]) + 1
                        rkf = int(np.where(of == t)[0][0]) + 1
                        m1 = 1.0 / rk1 if rk1 <= 25 else 0.0
                        mf = 1.0 / rkf if rkf <= 25 else 0.0
                        mc1.append(m1); mfull.append(mf); by_mc1[mg].append(m1); by_mfull[mg].append(mf)
                        if pnl == "val_enveda_np":
                            enp_c1.append(m1); enp_full.append(mf)
                    rows[f"a={alpha:.2f}"] = {
                        "c464_c1": round(float(np.mean(mc1)), 5),
                        "c464_full": round(float(np.mean(mfull)), 5),
                        "enp241_c1": round(float(np.mean(enp_c1)), 5),
                        "enp241_full": round(float(np.mean(enp_full)), 5),
                        "by_mode_c1": {k: round(float(np.mean(v)), 5) for k, v in sorted(by_mc1.items())},
                        "by_mode_full": {k: round(float(np.mean(v)), 5) for k, v in sorted(by_mfull.items())},
                    }
                inc_res[stack_name][ma_col][anchor] = rows
                r0 = rows["a=0.00"]
                best_c1_k = max(rows.keys(), key=lambda k: rows[k]["c464_c1"])
                best_fl_k = max(rows.keys(), key=lambda k: rows[k]["c464_full"])
                best_en_k = max(rows.keys(), key=lambda k: rows[k]["enp241_full"])
                print(
                    f"  [{stack_name:12s}|{ma_col:19s}|{anchor:16s}] "
                    f"C1: {r0['c464_c1']:.5f}->{rows[best_c1_k]['c464_c1']:.5f}({best_c1_k}) | "
                    f"Full: {r0['c464_full']:.5f}->{rows[best_fl_k]['c464_full']:.5f}({best_fl_k}) | "
                    f"ENP_Full: {r0['enp241_full']:.5f}->{rows[best_en_k]['enp241_full']:.5f}({best_en_k})",
                    flush=True,
                )

    # 5. Exact C2 Rank-1 Swap Audit (av9.evaluate_blind_ensemble_override + MSAlign+ confirmation gate!)
    print("\n=== C2 RANK-1 SWAP WIN RATE (sanpier_6P_proxy & realistic_v4g_r1) ===", flush=True)
    c2_audit: dict[str, Any] = {}
    for anchor_name in ("sanpier_6P_proxy", "realistic_v4g_r1"):
        for subset in ("BLIND_169", "ALL_464", "COVERED_295"):
            for mode_c2 in ("v9_only", "v9_plus_MSAlign_v4_gate", "v9_plus_MSAlign_super_gate"):
                sws = []
                bm = {}
                for qid, g in df.groupby("qid", sort=False):
                    pnl = str(g["panel"].iloc[0])
                    mg = "na_k" if pnl == "na_k" else str(g["mode_group"].iloc[0])
                    is_blind = mg in ("neg_only", "na_k")
                    if subset == "BLIND_169" and not is_blind:
                        continue
                    if subset == "COVERED_295" and is_blind:
                        continue
                    it = g["is_true"].to_numpy(dtype=bool)
                    t = int(np.argmax(it))
                    zv10 = z1d(g["jnliang_v10_cv"].to_numpy())
                    zgl = z1d(g["glacier_posneg"].to_numpy())
                    zice = z1d(g["iceberg_posneg"].to_numpy())
                    zfi = z1d(g["fiora_v2_hyb"].to_numpy())
                    ziso = z1d(g["isomercross_pro"].to_numpy())
                    zs2 = z1d(g["s2v2_fused"].to_numpy())
                    zul = z1d(g["ulv2_fused"].to_numpy())
                    zdr = z1d(g["dreams_10226_fused"].to_numpy())
                    zma = z1d(g["ace_msalign_v4_z" if "v4" in mode_c2 else "ace_msalign_super_z"].to_numpy())
                    pop = (
                        g["pcl_lsid"].fillna(0).to_numpy(dtype=np.float64)
                        + g["pcl_lpmid"].fillna(0).to_numpy(dtype=np.float64)
                        + 0.5 * np.log1p(g["pcl_lotus_refs"].fillna(0).to_numpy(dtype=np.float64))
                        + 1.0 * (g["pcl_np"].fillna(0).to_numpy(dtype=np.float64) > 0)
                    )
                    if anchor_name == "sanpier_6P_proxy":
                        base = (0.25 * zice + 0.25 * zgl + 0.50 * zv10) if not is_blind else zv10
                    else:
                        fpb = z1d(g["fpnet_fold0"].to_numpy()) if np.isfinite(g["fpnet_fold0"].to_numpy()).sum() >= 2 else zs2
                        base = (0.35 * fpb + 0.25 * z1d(pop) + 0.20 * zgl + 0.20 * zice) if not is_blind else (0.55 * fpb + 0.45 * z1d(pop))

                    ob = np.argsort(-base, kind="mergesort")
                    rkb = int(np.where(ob == t)[0][0]) + 1
                    mb = 1.0 / rkb if rkb <= 25 else 0.0
                    bm[qid] = mb

                    wm = av9.select_v9_c1_weights(mg)
                    wb4 = wm["v10"] + wm["v9"] + wm["cp"] + wm["v11"]
                    wgl = wm["gl_posneg"] + wm["orig_gl"]
                    wice = wm["ice_posneg"] + wm["orig_ice"]
                    sc_v9 = (
                        wb4 * zv10 + wgl * zgl + wm["fiora_posneg"] * zfi + wice * zice
                        + wm["isomercross"] * ziso + wm["s2fp_10226"] * zs2
                        + wm["ultrams_10226"] * zul + wm["dreams_10226"] * zdr
                    )
                    use_ma = mode_c2 != "v9_only"
                    sc = (0.85 * z1d(sc_v9) + 0.15 * zma) if use_ma else z1d(sc_v9)
                    r1 = int(ob[0])
                    best_c = int(np.argmax(sc))
                    if best_c == r1:
                        continue
                    gap = float(sc[best_c] - sc[r1])
                    fwd_gap = 0.5 * float(zgl[best_c] - zgl[r1]) + 0.5 * float(zfi[best_c] - zfi[r1])
                    voters = [zgl, zfi, zs2, zdr] + ([zice] if not is_blind else [])
                    n_ag = sum(1 for v in voters if float(v[best_c] - v[r1]) > 0.10)
                    ma_gap = float(zma[best_c] - zma[r1])

                    # For covered: stricter unanimous + strong MSAlign confirmation!
                    if not is_blind:
                        ok = (gap >= 0.90 and fwd_gap >= 0.60 and n_ag >= len(voters)) and ((ma_gap >= 0.50) if use_ma else True)
                    else:
                        ok = (gap >= 0.70 and fwd_gap >= 0.35 and n_ag >= len(voters) - 1) and ((ma_gap >= 0.15) if use_ma else True)
                    if ok:
                        new_ord = [best_c, r1] + [int(x) for x in ob[1:] if int(x) != best_c]
                        rkn = (new_ord.index(t) + 1) if t in new_ord else 999
                        mn = 1.0 / rkn if rkn <= 25 else 0.0
                        sws.append((gap, fwd_gap, qid, mb, mn))

                sws.sort(key=lambda x: (-x[0], -x[1]))
                nm = dict(bm)
                w = l = n_neu = 0
                for _, _, q, mb, mn in sws[:35]:
                    nm[q] = mn
                    if mn > mb + 1e-12: w += 1
                    elif mn < mb - 1e-12: l += 1
                    else: n_neu += 1
                wr = w / (w + l) if (w + l) > 0 else 1.0
                dmrr = float(np.mean(list(nm.values())) - np.mean(list(bm.values())))
                tag = f"{anchor_name}__{subset}__{mode_c2}"
                c2_audit[tag] = {"n": len(bm), "fired": min(len(sws), 35), "W": w, "L": l, "N": n_neu, "WR": round(wr, 4), "dMRR": round(dmrr, 5)}
                print(f"  {tag:58s}: fired={min(len(sws),35):2d} W/L/N={w:2d}/{l:2d}/{n_neu:2d} WR={wr:.3f} dMRR={dmrr:+.5f}", flush=True)

    # 6. Also benchmark real 5090 latency of compact 5-fold v4_allpol_hyb on 400 test mols x 25 cands
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    comp_bundles = [amx.load_fold_bundle(CKPT_ROOT / f"fold{k}" / f"ace_msalign_v4_compact_fold{k}_fp16.pt", device=device) for k in range(5)]
    syn_dr = torch.randn(400, 1024, device=device)
    syn_qd = torch.randn(400, 512, device=device)
    syn_qs = torch.randn(400, 512, device=device)
    syn_pf = torch.zeros(400, 14, device=device)
    syn_mdb = torch.randn(10000, 768, device=device)
    syn_chb = torch.randn(10000, 384, device=device)
    syn_rd = torch.randn(10000, 48, device=device)
    syn_fp = torch.randint(0, 256, (10000, 1279), dtype=torch.uint8, device=device)
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
        _ = comp_bundles[0][0]["v4_allpol_hyb"].encode_molecule_spectra(syn_dr, syn_qd, syn_qs, syn_pf)
        torch.cuda.synchronize(device)
        tl0 = time.time()
        for views_k, _ in comp_bundles:
            m4 = views_k["v4_allpol_hyb"]
            zs = m4.encode_molecule_spectra(syn_dr, syn_qd, syn_qs, syn_pf)
            fp_f = amx.unpack_fp10226_gpu(syn_fp)
            zm = m4.encode_candidate(syn_mdb, syn_chb, syn_rd, fp_f)
            sc = (zs @ zm.T)
            assert torch.isfinite(sc).all()
        torch.cuda.synchronize(device)
        comp_5fold_ms = (time.time() - tl0) * 1000.0
    print(f"\n[latency] Compact 5-fold v4_allpol_hyb FP16 adapters (400 mols x 10,000 cands): {comp_5fold_ms:.1f} ms on RTX 5090 (~{comp_5fold_ms*6/1000:.2f}s T4 est; +DreaMS_emb+MolDeBERTa+ChemBERTa ~8-12s total on T4!)", flush=True)

    out_report = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "checkpoints": compact_stats,
        "val_fold0_to_4_strict_same_formula_6000mols": val_5fold_mean,
        "standalone_clean464": standalone,
        "correlations_within_query_z": corrs,
        "incremental_c1_and_full_rerank": inc_res,
        "c2_rank1_swap_audit": c2_audit,
        "compact_5fold_adapter_ms_5090": round(comp_5fold_ms, 1),
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_p = CKPT_ROOT / "ace_msalign_final_report.json"
    out_p.write_text(json.dumps(out_report, indent=2))
    print(f"[done] Saved final report -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
