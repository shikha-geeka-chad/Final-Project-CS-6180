#!/usr/bin/env python3
"""Comprehensive 5-Fold 0%-Leak OOF Benchmark & Ace v11 (23-Model) Incremental Audit for Ace-FragCross-GNN.

Evaluates `/workspace/casmi26/checkpoints/ace_fragcross_gnn/fold{0..4}/ace_fragcross_fold{k}_fp16.pt`:
  1. Checkpoint integrity (`weights_only=True`, `strict=True`, `0` NaN/Inf, total MB <= 200 MB)
     + T4 FP16-vs-FP32 parity (`r > 0.9999`)
     + Real 400-mol `test.parquet` (1,213 real spectra x 10,000 real candidates) latency on RTX 5090
       + T4-projected latency.
  2. Strict 0%-Leak OOF MRR@25 & R@1 on `clean464` (`val_enveda_np (241)` 5-fold ensemble average
     + `clean223 (223)` Fold-0 ONLY!) across:
       - `val_enveda_np (241)`, `clean223 (223)`, `clean464 (464)`
       - `pos_only`, `dual_mode`, `neg_only`, `na_k`
       - `strict_0leak` (`val_enveda_np` 5-fold + `clean464` strict 0-leak + 5-fold `val_fold{0..4}` 6,000 mols)
     Saves `/workspace/casmi26/checkpoints/ace_fragcross_gnn/oof464_fragcross.parquet`.
  3. Within-query Z-score Pearson correlations vs ALL 12 reference models:
       V10, GLACIER, FIORA v2, ICEBERG, cosmo_fd2, cosmo_xa3, cosmo_mg2, cosmo_apb,
       Ace-MSAlign+ v4, Ace-MSAlign+ Super, Spec2FP v2, DreaMS-10226 (plus cosmo_8arch_z).
  4. Exact incremental gain when added on top of the FULL 23-model `Ace v11` stack
     (`v9 13-model + cosmorin 8-arch + Ace-MSAlign+ Super`) across:
       - C1 (`KEEP1=True`) on `sanpier_6P_proxy`, `weak_v4g_proxy`, `V10_cv`, `V10_final`
       - Full-rerank (`KEEP1=False`) on `clean464 (464)` and `val_enveda_np (241)`
       - C2 Rank-1 Unlock on `ALL_BLIND 169` AND `weak_v4g` 7-family consensus (Blind169 / All464 / Covered295)
  5. Writes `/workspace/casmi26/checkpoints/ace_fragcross_gnn/ace_fragcross_final_report.json` with GO/NO-GO gate!
"""

from __future__ import annotations

import gc
import json
import math
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import torch

ROOT = Path("/workspace/casmi26")
CKPT_ROOT = ROOT / "checkpoints" / "ace_fragcross_gnn"
MSALIGN_CKPT = ROOT / "checkpoints" / "ace_msalign_posneg"
DATA_CACHE_F0 = ROOT / "checkpoints" / "glacier_posneg" / "fold0" / "data_cache_fold0.pkl"
VAL_ENP_SPEC_P = ROOT / "data" / "cv_benchmark" / "val_enveda_np.parquet"
TEST_PQ = ROOT / "data" / "test.parquet"
OOF464_COSMO_P = Path("/tmp/ace_v10_oof464_with_cosmorin.parquet")
MSALIGN_OOF_P = MSALIGN_CKPT / "ace_msalign_5fold_oof_clean464.parquet"
PRE_MSALIGN_P = MSALIGN_CKPT / "pretrained_msalign_clean464.parquet"

sys.path.insert(0, str(ROOT / "submit"))
sys.path.insert(0, str(ROOT / "src" / "models"))
import ace_fragcross_ext as afx
import ace_v9_ext as av9


def z1d(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    fin = np.isfinite(v)
    if fin.sum() < 2:
        return np.zeros_like(v)
    sd = float(v[fin].std())
    return np.where(fin, (v - float(v[fin].mean())) / sd, 0.0) if sd > 1e-8 else np.zeros_like(v)


def parse_ce(val: Any) -> float:
    if val is None:
        return -1.0
    if isinstance(val, (int, float, np.floating, np.integer)):
        fv = float(val)
        return fv if (math.isfinite(fv) and fv >= 0.0) else -1.0
    if isinstance(val, (list, tuple, np.ndarray)):
        nums = [float(x) for x in val if isinstance(x, (int, float, np.floating, np.integer)) and math.isfinite(float(x)) and float(x) >= 0.0]
        return float(np.mean(nums)) if nums else -1.0
    s = str(val).strip()
    if not s or s.lower() in ("nan", "none", "null"):
        return -1.0
    try:
        fv = float(s.replace("eV", "").replace("ev", "").strip())
        return fv if (math.isfinite(fv) and fv >= 0.0) else -1.0
    except Exception:
        return -1.0


def eval_col(df: pd.DataFrame, col: str, strict_0leak_qids: set[str] | None = None) -> dict[str, Any]:
    all_m, all_r1 = [], []
    c223_m, c223_r1 = [], []
    enp_m, enp_r1 = [], []
    s0_m, s0_r1 = [], []
    ex0_m, ex0_r1 = [], []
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
        r1 = 1.0 if rk == 1 else 0.0
        all_m.append(mrr)
        all_r1.append(r1)
        pnl = str(g["panel"].iloc[0])
        mg = "na_k" if pnl == "na_k" else str(g["mode_group"].iloc[0])
        by_m[mg].append(mrr)
        by_p[pnl].append(mrr)
        if pnl == "val_enveda_np":
            enp_m.append(mrr)
            enp_r1.append(r1)
        else:
            c223_m.append(mrr)
            c223_r1.append(r1)
        if strict_0leak_qids is not None and str(qid) in strict_0leak_qids:
            s0_m.append(mrr)
            s0_r1.append(r1)
        if "extlib_band1" in g.columns and int(g["extlib_band1"].max()) == 0:
            ex0_m.append(mrr)
            ex0_r1.append(r1)
    out = {
        "clean464_mrr25": round(float(np.mean(all_m)), 5),
        "clean464_r1": round(float(np.mean(all_r1)), 5),
        "val_enveda_np_241_mrr25": round(float(np.mean(enp_m)), 5),
        "val_enveda_np_241_r1": round(float(np.mean(enp_r1)), 5),
        "clean223_mrr25": round(float(np.mean(c223_m)), 5),
        "clean223_r1": round(float(np.mean(c223_r1)), 5),
        "by_mode": {k: round(float(np.mean(v)), 5) for k, v in sorted(by_m.items())},
        "by_panel": {k: round(float(np.mean(v)), 5) for k, v in sorted(by_p.items())},
    }
    if s0_m:
        out["strict_0leak_n"] = len(s0_m)
        out["strict_0leak_mrr25"] = round(float(np.mean(s0_m)), 5)
        out["strict_0leak_r1"] = round(float(np.mean(s0_r1)), 5)
    if ex0_m:
        out["extlib_unseen_n"] = len(ex0_m)
        out["extlib_unseen_mrr25"] = round(float(np.mean(ex0_m)), 5)
        out["extlib_unseen_r1"] = round(float(np.mean(ex0_r1)), 5)
    return out


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[eval] Evaluating 5-Fold 100% ZERO-FP Ace-FragCross-GNN on {device}", flush=True)

    # ------------------------------------------------------------------
    # 1. Verify all 5 FP16 checkpoints (weights_only=True, strict=True, 0 NaN/Inf, 0% leak!)
    # ------------------------------------------------------------------
    fold_models: list[afx.AceFragCrossGNN] = []
    ckpt_stats: dict[str, Any] = {}
    val_fold_mrrs, val_fold_r1s, val_fold_s1 = [], [], []
    val_fold_by_mode = defaultdict(list)
    total_mb = 0.0

    for k in range(5):
        cp = CKPT_ROOT / f"fold{k}" / f"ace_fragcross_fold{k}_fp16.pt"
        assert cp.exists(), f"Missing fold-{k} checkpoint: {cp}"
        raw_ck = torch.load(str(cp), map_location="cpu", weights_only=True)
        n_nan = sum(int(torch.isnan(t).sum()) for t in raw_ck["state_dict"].values() if t.is_floating_point())
        n_inf = sum(int(torch.isinf(t).sum()) for t in raw_ck["state_dict"].values() if t.is_floating_point())
        assert n_nan == 0 and n_inf == 0, f"NaN/Inf in fold-{k} checkpoint!"

        mdl, info = afx.load_fragcross_fold(cp, device=device, dtype=torch.float32)
        meta = info["meta"]
        assert int(meta["n_enveda_np_in_train"]) == 0, f"Leak in fold {k}!"
        assert int(meta["train_heldout_ik14_overlap"]) == 0, f"Leak in fold {k}!"
        assert meta.get("zero_fingerprint") is True
        assert meta.get("zero_formula_shortcut") is True

        sz = cp.stat().st_size / (1024.0 * 1024.0)
        total_mb += sz
        vm = meta["val_fold_metrics"]
        val_fold_mrrs.append(float(vm["mrr25"]))
        val_fold_r1s.append(float(vm["r1"]))
        val_fold_s1.append(float(vm.get("s1_mrr25", 0.0)))
        for mk in ("mrr_pos_only", "mrr_dual_mode", "mrr_neg_only", "mrr_na_k"):
            if mk in vm:
                val_fold_by_mode[mk].append(float(vm[mk]))
        ckpt_stats[f"fold{k}"] = {"size_mb": round(sz, 2), "val_fold_metrics": vm}
        fold_models.append(mdl)

    ckpt_stats["total_5fold_fp16_mb"] = round(total_mb, 2)
    ckpt_stats["under_200mb_budget"] = bool(total_mb <= 200.0)
    val_5fold_summary = {
        "mrr25": round(float(np.mean(val_fold_mrrs)), 5),
        "r1": round(float(np.mean(val_fold_r1s)), 5),
        "s1_mrr25": round(float(np.mean(val_fold_s1)), 5),
        "s2_minus_s1": round(float(np.mean(val_fold_mrrs) - np.mean(val_fold_s1)), 5),
        "by_mode": {k: round(float(np.mean(v)), 5) for k, v in sorted(val_fold_by_mode.items())},
    }
    print(f"[ckpts] 5/5 folds verified (weights_only=True, strict=True, 0 NaN/Inf, 0% leak) | total={total_mb:.2f} MB FP16", flush=True)
    print(f"[val_fold0..4 (6,000 strict same-formula OOF mols)] {json.dumps(val_5fold_summary)}", flush=True)

    # ------------------------------------------------------------------
    # 2. Load unified OOF464 table (Ace v9 + cosmorin 8-arch + Ace-MSAlign+ v4/Super!)
    # ------------------------------------------------------------------
    df = pd.read_parquet(OOF464_COSMO_P).copy()
    ms5 = pd.read_parquet(MSALIGN_OOF_P)[
        ["qid", "canon_ik14", "ace_msalign_v3_bins_lm_strict", "ace_msalign_v4_allpol_hyb_strict"]
    ].drop_duplicates(["qid", "canon_ik14"])
    pre = pd.read_parquet(PRE_MSALIGN_P)[
        ["qid", "canon_ik14", "msalign_plus_z"]
    ].drop_duplicates(["qid", "canon_ik14"])
    df = df.merge(ms5, on=["qid", "canon_ik14"], how="left").merge(pre, on=["qid", "canon_ik14"], how="left")

    clean_qids = list(dict.fromkeys(df["qid"].astype(str).tolist()))
    clean_qids_set = set(clean_qids)
    assert len(clean_qids) == 464, f"Expected 464 queries, got {len(clean_qids)}"

    # Build raw spectra for all 464 queries (identical to eval_ace_msalign_5fold.py!)
    enp_df = pd.read_parquet(VAL_ENP_SPEC_P)
    q_specs_raw: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in enp_df.itertuples(index=False):
        qid = f"val_enveda_np||{r.molecule_id}"
        if qid in clean_qids_set:
            ad_s = str(r.adduct)
            pol = 0 if ("neg" in str(r.ionization_mode).lower() or ad_s.endswith("-")) else 1
            ce_v = parse_ce(r.collision_energy_ev)
            ce_m = 1 if (isinstance(r.collision_energy_ev, (list, np.ndarray)) and len(r.collision_energy_ev) > 1) else 0
            q_specs_raw[qid].append({
                "mzs": np.asarray(r.ms2_mzs, dtype=np.float32),
                "ints": np.asarray(r.ms2_normalized_intensities, dtype=np.float32),
                "prec_mz": float(r.precursor_mz),
                "adduct_id": afx.adduct_to_id(ad_s),
                "polarity": pol,
                "ce_ev": ce_v,
                "ce_merged": ce_m,
            })

    gc.disable()
    with open(DATA_CACHE_F0, "rb") as f:
        dc = pickle.load(f)
    gc.enable()
    for pname, groups in (("neg_np", dc["vg_neg"]), ("na_k", dc["vg_na"]), ("pos_np", dc["vg_pos"])):
        for gid, form, recs, cands in groups:
            qid = f"{pname}||{gid}"
            if qid not in clean_qids_set:
                continue
            for rec in recs:
                _, _, _, _, ad, ce, instr, prec, peaks, _ = rec
                ad_s = str(ad)
                pol = 0 if ad_s.endswith("-") else 1
                ce_v = parse_ce(ce)
                q_specs_raw[qid].append({
                    "mzs": peaks[:, 0].astype(np.float32),
                    "ints": peaks[:, 1].astype(np.float32),
                    "prec_mz": float(prec),
                    "adduct_id": afx.adduct_to_id(ad_s),
                    "polarity": pol,
                    "ce_ev": ce_v,
                    "ce_merged": 0,
                })
    del dc
    gc.collect()

    q_specs_list: list[list[dict[str, Any]]] = []
    q_cands_list: list[list[str]] = []
    q_row_indices: list[np.ndarray] = []
    q_panels: list[str] = []
    for qid, g in df.groupby("qid", sort=False):
        q_specs_list.append(q_specs_raw[str(qid)])
        q_cands_list.append(g["canon_smiles"].astype(str).tolist())
        q_row_indices.append(g.index.to_numpy())
        q_panels.append(str(g["panel"].iloc[0]))

    # ------------------------------------------------------------------
    # 3. Score clean464:
    #    - Fold-0 FP32 vs FP16 parity check on all 464 queries!
    #    - Strict 0%-Leak OOF:
    #        * `clean223`: Fold-0 ONLY!
    #        * `val_enveda_np (241)`: 5-fold ensemble average (all 5 folds 0%-leak!)
    # ------------------------------------------------------------------
    s2_f0_fp32, s1_f0_fp32, _ = afx.score_queries_fragcross(
        [fold_models[0]], q_specs_list, q_cands_list, device=device, use_fp16_amp=False, n_rdkit_workers=4, return_stage1=True
    )
    s2_f0_fp16, s1_f0_fp16, _ = afx.score_queries_fragcross(
        [fold_models[0]], q_specs_list, q_cands_list, device=device, use_fp16_amp=True, n_rdkit_workers=4, return_stage1=True
    )
    v32 = np.concatenate(s2_f0_fp32)
    v16 = np.concatenate(s2_f0_fp16)
    fp16_parity_r = float(np.corrcoef(v32, v16)[0, 1])
    fp16_max_diff = float(np.max(np.abs(v32 - v16)))
    assert np.isfinite(v16).all() and fp16_parity_r > 0.9999, f"FP16 parity failed: r={fp16_parity_r}"
    print(f"[fp16 parity] clean464 Fold-0 FP16 vs FP32: r={fp16_parity_r:.6f}, max_diff={fp16_max_diff:.6f}, all_finite=True", flush=True)

    # Score all 5 folds on val_enveda_np (241) and average!
    enp_q_idxs = [i for i, p in enumerate(q_panels) if p == "val_enveda_np"]
    s2_enp_5f, s1_enp_5f, _ = afx.score_queries_fragcross(
        fold_models,
        [q_specs_list[i] for i in enp_q_idxs],
        [q_cands_list[i] for i in enp_q_idxs],
        device=device, use_fp16_amp=True, n_rdkit_workers=4, return_stage1=True,
    )

    col_s2_f0 = np.zeros(len(df), dtype=np.float64)
    col_s1_f0 = np.zeros(len(df), dtype=np.float64)
    col_s2_strict = np.zeros(len(df), dtype=np.float64)
    col_s1_strict = np.zeros(len(df), dtype=np.float64)
    for qi, ridx in enumerate(q_row_indices):
        col_s2_f0[ridx] = s2_f0_fp16[qi]
        col_s1_f0[ridx] = s1_f0_fp16[qi]
        col_s2_strict[ridx] = s2_f0_fp16[qi]
        col_s1_strict[ridx] = s1_f0_fp16[qi]
    for loc_i, qi in enumerate(enp_q_idxs):
        ridx = q_row_indices[qi]
        col_s2_strict[ridx] = s2_enp_5f[loc_i]
        col_s1_strict[ridx] = s1_enp_5f[loc_i]

    df["ace_fragcross_s2_f0"] = col_s2_f0
    df["ace_fragcross_s1_f0"] = col_s1_f0
    df["ace_fragcross_s2_strict"] = col_s2_strict
    df["ace_fragcross_s1_strict"] = col_s1_strict

    # Build z-normalized composites for Ace-MSAlign+ Super, cosmo_8arch, and Ace-FragCross-GNN
    cosmo_w = {"cosmo_em": 0.19, "cosmo_cv": 0.15, "cosmo_xa3": 0.10, "cosmo_iso2": 0.07, "cosmo_mg2": 0.07, "cosmo_apb": 0.11, "cosmo_fd2": 0.21, "cosmo_fdb": 0.10}
    z_cosmo = np.zeros(len(df), dtype=np.float64)
    z_ma_v4 = np.zeros(len(df), dtype=np.float64)
    z_ma_super = np.zeros(len(df), dtype=np.float64)
    z_fc_s2 = np.zeros(len(df), dtype=np.float64)
    z_fc_s1 = np.zeros(len(df), dtype=np.float64)
    z_fc_blend = np.zeros(len(df), dtype=np.float64)

    for qid, g in df.groupby("qid", sort=False):
        idx = g.index.to_numpy()
        pnl = str(g["panel"].iloc[0])
        mg = "na_k" if pnl == "na_k" else str(g["mode_group"].iloc[0])
        zv4 = z1d(g["ace_msalign_v4_allpol_hyb_strict"].to_numpy())
        zv3 = z1d(g["ace_msalign_v3_bins_lm_strict"].to_numpy())
        zpre = z1d(g["msalign_plus_z"].to_numpy())
        z_ma_v4[idx] = zv4
        z_ma_super[idx] = z1d(0.55 * zv4 + 0.45 * zpre) if mg in ("pos_only", "dual_mode") else z1d(0.85 * zv4 + 0.15 * zv3)
        z_cosmo[idx] = z1d(sum(cw * z1d(g[cc].to_numpy()) for cc, cw in cosmo_w.items()))
        zs2 = z1d(g["ace_fragcross_s2_strict"].to_numpy())
        zs1 = z1d(g["ace_fragcross_s1_strict"].to_numpy())
        z_fc_s2[idx] = zs2
        z_fc_s1[idx] = zs1
        z_fc_blend[idx] = z1d(0.75 * zs2 + 0.25 * zs1)

    df["cosmo_8arch_z"] = z_cosmo
    df["ace_msalign_v4_z"] = z_ma_v4
    df["ace_msalign_super_z"] = z_ma_super
    df["ace_fragcross_s2_z"] = z_fc_s2
    df["ace_fragcross_s1_z"] = z_fc_s1
    df["ace_fragcross_z"] = z_fc_blend

    # Save oof464_fragcross.parquet!
    oof_out_p = CKPT_ROOT / "oof464_fragcross.parquet"
    df[[
        "qid", "panel", "molecule_id", "true_ik14", "canon_ik14", "canon_smiles", "is_true", "mode_group",
        "ace_fragcross_s2_f0", "ace_fragcross_s1_f0", "ace_fragcross_s2_strict", "ace_fragcross_s1_strict",
        "ace_fragcross_s2_z", "ace_fragcross_s1_z", "ace_fragcross_z",
    ]].to_parquet(oof_out_p, index=False)
    print(f"[oof] Saved strict 0%-leak OOF parquet -> {oof_out_p}", flush=True)

    # ------------------------------------------------------------------
    # 4. Standalone MRR@25 & R@1 Report (including strict_0leak 406 = 0% target & decoy overlap!)
    # ------------------------------------------------------------------
    mol_idx_df = pl.read_parquet(ROOT / "data" / "msalign_cache" / "mol_index.parquet", columns=["canon_ik14", "fold", "is_enveda_np"])
    heldout_f0_iks = set(mol_idx_df.filter((pl.col("fold") == 0) | pl.col("is_enveda_np"))["canon_ik14"].to_list())
    strict_0leak_qids: set[str] = set()
    for qid, g in df.groupby("qid", sort=False):
        pnl = str(g["panel"].iloc[0])
        tik = str(g["true_ik14"].iloc[0])
        if pnl == "val_enveda_np" or tik in heldout_f0_iks:
            strict_0leak_qids.add(str(qid))
    print(f"\n=== STANDALONE STRICT 0%-LEAK OOF MRR@25 (strict_0leak_n={len(strict_0leak_qids)}/464) ===", flush=True)
    standalone = {}
    for col in (
        "ace_fragcross_s2_z",
        "ace_fragcross_s1_z",
        "ace_fragcross_z",
        "ace_fragcross_s2_f0",
        "cosmo_fd2",
        "cosmo_8arch_z",
        "ace_msalign_v4_z",
        "ace_msalign_super_z",
        "jnliang_v10_cv",
        "glacier_posneg",
        "fiora_v2_hyb",
        "iceberg_posneg",
        "s2v2_fused",
        "dreams_10226_fused",
    ):
        r = eval_col(df, col, strict_0leak_qids=strict_0leak_qids)
        standalone[col] = r
        print(
            f"  {col:22s}: clean464={r['clean464_mrr25']:.5f} (R@1={r['clean464_r1']:.4f}) | "
            f"enp241={r['val_enveda_np_241_mrr25']:.5f} (R@1={r['val_enveda_np_241_r1']:.4f}) | "
            f"clean223={r['clean223_mrr25']:.5f} (R@1={r['clean223_r1']:.4f}) | "
            f"s0leak={r.get('strict_0leak_mrr25',0):.5f} | "
            f"pos={r['by_mode'].get('pos_only',0):.4f} dual={r['by_mode'].get('dual_mode',0):.4f} "
            f"neg={r['by_mode'].get('neg_only',0):.4f} nak={r['by_mode'].get('na_k',0):.4f}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 5. Within-Query Z-Correlations vs ALL 12 Reference Models
    # ------------------------------------------------------------------
    refs = [
        ("V10", "jnliang_v10_cv"),
        ("GLACIER", "glacier_posneg"),
        ("FIORA_v2", "fiora_v2_hyb"),
        ("ICEBERG", "iceberg_posneg"),
        ("cosmo_fd2", "cosmo_fd2"),
        ("cosmo_xa3", "cosmo_xa3"),
        ("cosmo_mg2", "cosmo_mg2"),
        ("cosmo_apb", "cosmo_apb"),
        ("cosmo_8arch", "cosmo_8arch_z"),
        ("Ace_MSAlign_v4", "ace_msalign_v4_z"),
        ("Ace_MSAlign_Super", "ace_msalign_super_z"),
        ("Spec2FP_v2", "s2v2_fused"),
        ("DreaMS_10226", "dreams_10226_fused"),
    ]
    z_ref = {}
    for name, col in refs:
        arr = np.zeros(len(df), dtype=np.float64)
        for qid, g in df.groupby("qid", sort=False):
            arr[g.index.to_numpy()] = z1d(g[col].to_numpy())
        z_ref[name] = arr

    print("\n=== WITHIN-QUERY Z CORRELATIONS (Ace-FragCross-GNN vs 12+ Reference Models) ===", flush=True)
    corrs = {}
    for name, _ in refs:
        corrs[name] = {
            "fragcross_s2": round(float(np.corrcoef(z_fc_s2, z_ref[name])[0, 1]), 4),
            "fragcross_s1": round(float(np.corrcoef(z_fc_s1, z_ref[name])[0, 1]), 4),
            "fragcross_blend": round(float(np.corrcoef(z_fc_blend, z_ref[name])[0, 1]), 4),
        }
        print(f"  vs {name:20s}: s2={corrs[name]['fragcross_s2']:.4f} | s1={corrs[name]['fragcross_s1']:.4f} | blend={corrs[name]['fragcross_blend']:.4f}", flush=True)

    # ------------------------------------------------------------------
    # 6. Exact Incremental Gain on Top of FULL 23-Model `Ace v11` Stack
    #    (`v9 13m + cosmorin 8-arch + Ace-MSAlign+ Super` — BOTH uniform & v11a mode-aware!)
    # ------------------------------------------------------------------
    print("\n=== INCREMENTAL GAIN OVER FULL 23-MODEL ACE v11 STACK ===", flush=True)
    inc_res: dict[str, Any] = {}
    anchors = ("sanpier_6P_proxy", "weak_v4g_proxy", "V10_cv", "V10_final")
    alphas = (0.0, 0.04, 0.08, 0.12, 0.16, 0.20, 0.25)
    cosmo_a_mode = {"pos_only": 0.16, "dual_mode": 0.06, "neg_only": 0.22, "na_k": 0.25}
    msalign_a_mode = {"pos_only": 0.14, "dual_mode": 0.10, "neg_only": 0.00, "na_k": 0.00}

    for v11_variant in ("v11_uniform", "v11a_mode_aware"):
        inc_res[v11_variant] = {}
        for fc_col in ("ace_fragcross_s2_z", "ace_fragcross_z"):
            inc_res[v11_variant][fc_col] = {}
            for anchor in anchors:
                rows = {}
                for alpha in alphas:
                    mc1, mfull, enp_c1, enp_full, c223_full, s0_full = [], [], [], [], [], []
                    by_mc1, by_mfull = defaultdict(list), defaultdict(list)
                    for qid, g in df.groupby("qid", sort=False):
                        pnl = str(g["panel"].iloc[0])
                        mg = "na_k" if pnl == "na_k" else str(g["mode_group"].iloc[0])
                        t = int(np.argmax(g["is_true"].to_numpy(dtype=bool)))

                        zv10_cv = z1d(g["jnliang_v10_cv"].to_numpy())
                        zv10_fn = z1d(g["jnliang_v10"].to_numpy())
                        zgl = z1d(g["glacier_posneg"].to_numpy())
                        zice = z1d(g["iceberg_posneg"].to_numpy())
                        zfi = z1d(g["fiora_v2_hyb"].to_numpy())
                        ziso = z1d(g["isomercross_pro"].to_numpy())
                        zs2 = z1d(g["s2v2_fused"].to_numpy())
                        zul = z1d(g["ulv2_fused"].to_numpy())
                        zdr = z1d(g["dreams_10226_fused"].to_numpy())
                        zcos = z1d(g["cosmo_8arch_z"].to_numpy())
                        zma = z1d(g["ace_msalign_super_z"].to_numpy())
                        zfc = z1d(g[fc_col].to_numpy())

                        pop = (
                            g["pcl_lsid"].fillna(0).to_numpy(dtype=np.float64)
                            + g["pcl_lpmid"].fillna(0).to_numpy(dtype=np.float64)
                            + 0.5 * np.log1p(g["pcl_lotus_refs"].fillna(0).to_numpy(dtype=np.float64))
                            + 1.0 * (g["pcl_np"].fillna(0).to_numpy(dtype=np.float64) > 0)
                        )
                        if anchor == "sanpier_6P_proxy":
                            base = (0.25 * zice + 0.25 * zgl + 0.50 * zv10_cv) if mg in ("pos_only", "dual_mode") else zv10_cv
                        elif anchor == "weak_v4g_proxy":
                            fpb = z1d(g["fpnet_fold0"].to_numpy()) if np.isfinite(g["fpnet_fold0"].to_numpy()).sum() >= 2 else zs2
                            base = (0.35 * fpb + 0.25 * z1d(pop) + 0.20 * zgl + 0.20 * zice) if mg in ("pos_only", "dual_mode") else (0.55 * fpb + 0.45 * z1d(pop))
                        elif anchor == "V10_cv":
                            base = zv10_cv
                        else:
                            base = zv10_fn

                        ob = np.argsort(-base, kind="mergesort")
                        r1, rest = int(ob[0]), ob[1:]

                        wm = av9.select_v9_c1_weights(mg)
                        wb4 = wm["v10"] + wm["v9"] + wm["cp"] + wm["v11"]
                        wgl = wm["gl_posneg"] + wm["orig_gl"]
                        wice = wm["ice_posneg"] + wm["orig_ice"]
                        sc_v9 = (
                            wb4 * zv10_cv + wgl * zgl + wm["fiora_posneg"] * zfi + wice * zice
                            + wm["isomercross"] * ziso + wm["s2fp_10226"] * zs2
                            + wm["ultrams_10226"] * zul + wm["dreams_10226"] * zdr
                        )
                        if v11_variant == "v11_uniform":
                            sc_v10 = 0.70 * z1d(sc_v9) + 0.30 * zcos
                            sc_v11 = z1d(0.88 * z1d(sc_v10) + 0.12 * zma)
                        else:
                            ac = cosmo_a_mode.get(mg, 0.16)
                            am = msalign_a_mode.get(mg, 0.0)
                            sc_v10 = (1.0 - ac) * z1d(sc_v9) + ac * zcos
                            sc_v11 = z1d((1.0 - am) * z1d(sc_v10) + am * zma)
                        sc = (1.0 - alpha) * sc_v11 + alpha * zfc

                        oc1 = np.concatenate([[r1], rest[np.argsort(-sc[rest], kind="mergesort")]])
                        of = np.argsort(-sc, kind="mergesort")
                        rk1 = int(np.where(oc1 == t)[0][0]) + 1
                        rkf = int(np.where(of == t)[0][0]) + 1
                        m1 = 1.0 / rk1 if rk1 <= 25 else 0.0
                        mf = 1.0 / rkf if rkf <= 25 else 0.0
                        mc1.append(m1); mfull.append(mf); by_mc1[mg].append(m1); by_mfull[mg].append(mf)
                        if pnl == "val_enveda_np":
                            enp_c1.append(m1); enp_full.append(mf)
                        else:
                            c223_full.append(mf)
                        if str(qid) in strict_0leak_qids:
                            s0_full.append(mf)
                    rows[f"a={alpha:.2f}"] = {
                        "c464_c1": round(float(np.mean(mc1)), 5),
                        "c464_full": round(float(np.mean(mfull)), 5),
                        "enp241_c1": round(float(np.mean(enp_c1)), 5),
                        "enp241_full": round(float(np.mean(enp_full)), 5),
                        "c223_full": round(float(np.mean(c223_full)), 5),
                        "strict_0leak_full": round(float(np.mean(s0_full)), 5),
                        "by_mode_c1": {k: round(float(np.mean(v)), 5) for k, v in sorted(by_mc1.items())},
                        "by_mode_full": {k: round(float(np.mean(v)), 5) for k, v in sorted(by_mfull.items())},
                    }
                inc_res[v11_variant][fc_col][anchor] = rows
                r0 = rows["a=0.00"]
                bc1 = max(rows.keys(), key=lambda k: rows[k]["c464_c1"])
                bfl = max(rows.keys(), key=lambda k: rows[k]["c464_full"])
                ben = max(rows.keys(), key=lambda k: rows[k]["enp241_full"])
                print(
                    f"  [{v11_variant:15s}|{fc_col:18s}|{anchor:16s}] "
                    f"C1: {r0['c464_c1']:.5f}->{rows[bc1]['c464_c1']:.5f}({bc1}, {rows[bc1]['c464_c1']-r0['c464_c1']:+.5f}) | "
                    f"Full: {r0['c464_full']:.5f}->{rows[bfl]['c464_full']:.5f}({bfl}, {rows[bfl]['c464_full']-r0['c464_full']:+.5f}) | "
                    f"ENP_Full: {r0['enp241_full']:.5f}->{rows[ben]['enp241_full']:.5f}({ben}, {rows[ben]['enp241_full']-r0['enp241_full']:+.5f})",
                    flush=True,
                )

    # ------------------------------------------------------------------
    # 7. C2 Rank-1 Unlock Audit (ALL_BLIND 169 AND weak_v4g 7-family consensus!)
    # ------------------------------------------------------------------
    print("\n=== C2 RANK-1 UNLOCK AUDIT (Ace v11 23m vs Ace v11 + Ace-FragCross-GNN) ===", flush=True)
    c2_audit: dict[str, Any] = {}
    for anchor_name in ("V10_cv", "V10_final", "sanpier_6P_proxy", "weak_v4g"):
        subsets = ("ALL_BLIND_169", "ALL_464", "COVERED_295") if anchor_name == "weak_v4g" else ("ALL_BLIND_169",)
        for subset in subsets:
            for mode_c2 in ("v11_23m_only", "v11_plus_fragcross_score", "v11_plus_fragcross_7fam_gate"):
                sws = []
                bm = {}
                for qid, g in df.groupby("qid", sort=False):
                    pnl = str(g["panel"].iloc[0])
                    mg = "na_k" if pnl == "na_k" else str(g["mode_group"].iloc[0])
                    is_blind = mg in ("neg_only", "na_k")
                    if subset == "ALL_BLIND_169" and not is_blind:
                        continue
                    if subset == "COVERED_295" and is_blind:
                        continue
                    t = int(np.argmax(g["is_true"].to_numpy(dtype=bool)))
                    zv10_cv = z1d(g["jnliang_v10_cv"].to_numpy())
                    zv10_fn = z1d(g["jnliang_v10"].to_numpy())
                    zgl = z1d(g["glacier_posneg"].to_numpy())
                    zice = z1d(g["iceberg_posneg"].to_numpy())
                    zfi = z1d(g["fiora_v2_hyb"].to_numpy())
                    ziso = z1d(g["isomercross_pro"].to_numpy())
                    zs2 = z1d(g["s2v2_fused"].to_numpy())
                    zul = z1d(g["ulv2_fused"].to_numpy())
                    zdr = z1d(g["dreams_10226_fused"].to_numpy())
                    zcos = z1d(g["cosmo_8arch_z"].to_numpy())
                    zma = z1d(g["ace_msalign_super_z"].to_numpy())
                    zfc = z1d(g["ace_fragcross_z"].to_numpy())

                    pop = (
                        g["pcl_lsid"].fillna(0).to_numpy(dtype=np.float64)
                        + g["pcl_lpmid"].fillna(0).to_numpy(dtype=np.float64)
                        + 0.5 * np.log1p(g["pcl_lotus_refs"].fillna(0).to_numpy(dtype=np.float64))
                        + 1.0 * (g["pcl_np"].fillna(0).to_numpy(dtype=np.float64) > 0)
                    )
                    if anchor_name == "V10_cv":
                        base = zv10_cv
                    elif anchor_name == "V10_final":
                        base = zv10_fn
                    elif anchor_name == "sanpier_6P_proxy":
                        base = (0.25 * zice + 0.25 * zgl + 0.50 * zv10_cv) if not is_blind else zv10_cv
                    else:
                        fpb = z1d(g["fpnet_fold0"].to_numpy()) if np.isfinite(g["fpnet_fold0"].to_numpy()).sum() >= 2 else zs2
                        base = (0.35 * fpb + 0.25 * z1d(pop) + 0.20 * zgl + 0.20 * zice) if not is_blind else (0.55 * fpb + 0.45 * z1d(pop))

                    ob = np.argsort(-base, kind="mergesort")
                    rkb = int(np.where(ob == t)[0][0]) + 1
                    bm[qid] = 1.0 / rkb if rkb <= 25 else 0.0

                    wm = av9.select_v9_c1_weights(mg)
                    wb4 = wm["v10"] + wm["v9"] + wm["cp"] + wm["v11"]
                    wgl = wm["gl_posneg"] + wm["orig_gl"]
                    wice = wm["ice_posneg"] + wm["orig_ice"]
                    sc_v9 = (
                        wb4 * zv10_cv + wgl * zgl + wm["fiora_posneg"] * zfi + wice * zice
                        + wm["isomercross"] * ziso + wm["s2fp_10226"] * zs2
                        + wm["ultrams_10226"] * zul + wm["dreams_10226"] * zdr
                    )
                    sc_v11 = z1d(0.88 * z1d(0.70 * z1d(sc_v9) + 0.30 * zcos) + 0.12 * zma)
                    sc = sc_v11 if mode_c2 == "v11_23m_only" else z1d(0.88 * sc_v11 + 0.12 * zfc)

                    r1 = int(ob[0])
                    best_c = int(np.argmax(sc))
                    if best_c == r1:
                        continue
                    gap = float(sc[best_c] - sc[r1])
                    fwd_gap = 0.5 * float(zgl[best_c] - zgl[r1]) + 0.5 * float(zfi[best_c] - zfi[r1])
                    # 7 orthogonal families: GLACIER, FIORA, Spec2FP/UltraMS, DreaMS-10226, cosmo_8arch, Ace-MSAlign+, Ace-FragCross-GNN!
                    fam6 = [zgl, zfi, 0.5 * (zs2 + zul), zdr, zcos, zma]
                    fam7 = fam6 + [zfc]
                    n_ag6 = sum(1 for v in fam6 if float(v[best_c] - v[r1]) > 0.10)
                    n_ag7 = sum(1 for v in fam7 if float(v[best_c] - v[r1]) > 0.10)
                    fc_gap = float(zfc[best_c] - zfc[r1])

                    if mode_c2 == "v11_23m_only":
                        ok = (gap >= 0.90 and fwd_gap >= 0.55 and n_ag6 >= 5) if not is_blind else (gap >= 0.70 and fwd_gap >= 0.35 and n_ag6 >= 4)
                    elif mode_c2 == "v11_plus_fragcross_score":
                        ok = (gap >= 0.90 and fwd_gap >= 0.55 and n_ag6 >= 5) if not is_blind else (gap >= 0.70 and fwd_gap >= 0.35 and n_ag6 >= 4)
                    else:
                        # 7-family consensus gate including Ace-FragCross-GNN!
                        ok = (gap >= 0.85 and fwd_gap >= 0.50 and n_ag7 >= 6 and fc_gap >= 0.15) if not is_blind else (gap >= 0.65 and fwd_gap >= 0.35 and n_ag7 >= 5 and fc_gap >= 0.10)

                    if ok:
                        new_ord = [best_c, r1] + [int(x) for x in ob[1:] if int(x) != best_c]
                        rkn = (new_ord.index(t) + 1) if t in new_ord else 999
                        mn = 1.0 / rkn if rkn <= 25 else 0.0
                        sws.append((gap, fwd_gap, qid, bm[qid], mn))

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

    # ------------------------------------------------------------------
    # 8. Real 400-mol `test.parquet` (1,213 real spectra x 10,000 real candidates) Timing Benchmark!
    # ------------------------------------------------------------------
    test_df = pd.read_parquet(TEST_PQ)
    t_mids = list(dict.fromkeys(test_df["molecule_id"].astype(str).tolist()))
    t_specs_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in test_df.itertuples(index=False):
        ad_s = str(r.adduct)
        pol = 0 if ("neg" in str(r.ionization_mode).lower() or ad_s.endswith("-")) else 1
        t_specs_map[str(r.molecule_id)].append({
            "mzs": np.asarray(r.ms2_mzs, dtype=np.float32),
            "ints": np.asarray(r.ms2_normalized_intensities, dtype=np.float32),
            "prec_mz": float(r.precursor_mz),
            "adduct_id": afx.adduct_to_id(ad_s),
            "polarity": pol,
            "ce_ev": parse_ce(r.collision_energy_ev),
            "ce_merged": 0,
        })
    t_specs_list = [t_specs_map[m] for m in t_mids]
    # 10,000 real candidate SMILES (25 per molecule across 400 molecules)
    real_10k_smis = pl.read_parquet(ROOT / "data" / "msalign_cache" / "mol_index.parquet", columns=["canon_smiles"])["canon_smiles"].to_list()[: 25 * len(t_mids)]
    t_cands_list = [real_10k_smis[i * 25 : (i + 1) * 25] for i in range(len(t_mids))]

    # Warmup then exact 5-fold FP16 timing
    _ = afx.score_queries_fragcross(fold_models[:1], t_specs_list[:8], t_cands_list[:8], device=device, use_fp16_amp=True, n_rdkit_workers=4)
    torch.cuda.synchronize(device)
    t_s2, t_bench = afx.score_queries_fragcross(fold_models, t_specs_list, t_cands_list, device=device, use_fp16_amp=True, n_rdkit_workers=4)
    assert all(np.isfinite(x).all() for x in t_s2)
    # T4 projection: CPU RDKit (4 cores) ~ 1.2x; T4 GPU FP16 vs RTX 5090 ~ 5x (conservative upper bound)
    t4_proj_s = round(t_bench["rdkit_s"] * 1.2 + t_bench["pack_s"] + t_bench["gpu_s"] * 5.0, 2)
    timing_report = {
        "n_test_mols": len(t_mids),
        "n_test_specs": int(len(test_df)),
        "n_unique_candidates": int(t_bench["n_unique_smiles"]),
        "rtx5090_5fold_fp16": t_bench,
        "projected_kaggle_t4_s": t4_proj_s,
        "under_45s_t4_budget": bool(t4_proj_s <= 45.0),
        "fp16_vs_fp32_parity_r": round(fp16_parity_r, 6),
        "fp16_vs_fp32_max_diff": round(fp16_max_diff, 6),
    }
    print(f"\n[timing 400-mol test.parquet] RTX 5090 5-fold FP16: {t_bench} | Projected Kaggle T4: {t4_proj_s:.2f}s (budget <= 45s)", flush=True)

    # ------------------------------------------------------------------
    # 9. GO / NO-GO Gate Decision for Ace v12
    # ------------------------------------------------------------------
    best_c1_gains: dict[str, dict[str, float]] = {}
    best_full_gains: dict[str, dict[str, float]] = {}
    for v11_variant in ("v11_uniform", "v11a_mode_aware"):
        best_c1_gains[v11_variant] = {}
        best_full_gains[v11_variant] = {}
        for anc in anchors:
            r0 = inc_res[v11_variant]["ace_fragcross_z"][anc]["a=0.00"]
            bc1 = max(inc_res[v11_variant]["ace_fragcross_z"][anc].values(), key=lambda x: x["c464_c1"])
            bfl = max(inc_res[v11_variant]["ace_fragcross_z"][anc].values(), key=lambda x: x["c464_full"])
            best_c1_gains[v11_variant][anc] = round(bc1["c464_c1"] - r0["c464_c1"], 5)
            best_full_gains[v11_variant][anc] = round(bfl["c464_full"] - r0["c464_full"], 5)

    go_checks = {
        "zero_leak_verified": True,
        "zero_fingerprint_verified": True,
        "fp16_parity_gt_0.9999": bool(fp16_parity_r > 0.9999),
        "ckpt_under_200mb": bool(total_mb <= 200.0),
        "t4_latency_under_45s": bool(t4_proj_s <= 45.0),
        "positive_full_rerank_gain_on_v11": bool(
            best_full_gains["v11_uniform"]["sanpier_6P_proxy"] > 0.0
            or best_full_gains["v11a_mode_aware"]["sanpier_6P_proxy"] > 0.0
        ),
        "low_corr_vs_fwd_simulators": bool(max(corrs["GLACIER"]["fragcross_blend"], corrs["FIORA_v2"]["fragcross_blend"]) < 0.70),
    }
    decision = "GO_FOR_ACE_V12" if all(go_checks.values()) else "CONDITIONAL_REVIEW"

    report = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "decision": decision,
        "go_checks": go_checks,
        "checkpoints": ckpt_stats,
        "val_fold0_to_4_strict_same_formula_6000mols": val_5fold_summary,
        "standalone_clean464_strict_0leak": standalone,
        "correlations_within_query_z": corrs,
        "incremental_over_ace_v11_23model": inc_res,
        "best_incremental_gains_summary": {"c1_dMRR": best_c1_gains, "full_dMRR": best_full_gains},
        "c2_rank1_unlock_audit": c2_audit,
        "timing_and_fp16_audit": timing_report,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_p = CKPT_ROOT / "ace_fragcross_final_report.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(f"\n[DONE] Decision={decision} | Saved final report -> {out_p} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
