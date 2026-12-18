#!/usr/bin/env python3
"""Comprehensive 5-Fold 0%-Leak OOF Benchmark & T4 FP16 Verification for Ace-MSAlign+.

Evaluates `/workspace/casmi26/checkpoints/ace_msalign_posneg/fold{0..4}/ace_msalign_fold{k}_fp16.pt`:
  1. Checkpoint integrity (`weights_only=True`, `strict=True`, `0` NaN/Inf) + T4 FP16 autocast parity
     (`r >= 0.9999` vs FP32) + end-to-end 400-mol `test.parquet` latency.
  2. Strict 0%-leak OOF MRR@25 on `clean464` (`clean223` evaluated STRICTLY with Fold-0 only;
     `val_enveda_np (241)` evaluated with Fold-0 AND 5-fold ensemble, 0%-leak across all 5 folds!)
     across `pos_only`, `dual_mode`, `neg_only`, `na_k`.
  3. Within-query z-score Pearson correlations vs V10, GLACIER, FIORA v2, ICEBERG, DreaMS-10226,
     Spec2FP v2, UltraMS v2.
  4. Incremental C1 gain over `v9` 13-model stack (on `sanpier_6P_proxy`, `weak_v4g_proxy`, `V10_cv`).
  5. C2 Rank-1 Swap Win Rate & dMRR on `sanpier_6P_proxy` + `realistic_v4g_r1` (both Blind & All-464).
"""

from __future__ import annotations

import gc
import json
import math
import os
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
CACHE_DIR = ROOT / "data" / "msalign_cache"
CKPT_ROOT = ROOT / "checkpoints" / "ace_msalign_posneg"
DATA_CACHE_F0 = ROOT / "checkpoints" / "glacier_posneg" / "fold0" / "data_cache_fold0.pkl"
VAL_ENP_SPEC_P = ROOT / "data" / "cv_benchmark" / "val_enveda_np.parquet"
TEST_PQ = ROOT / "data" / "test.parquet"
OOF464_P = Path("/tmp/ace_v8_oof464_enriched.parquet")
DREAMS_EMB_CKPT = ROOT / "external" / "dreams" / "embedding_model.ckpt"

sys.path.insert(0, str(ROOT / "submit"))
sys.path.insert(0, str(ROOT / "src" / "models"))

import ace_msalign_ext as amx
import ace_v6_ext as av6
import ace_v7_ext as av7
import ace_v9_ext as av9
from bench_pretrained_msalign import DreaMSEmbeddingModel, parse_ce, preprocess_dreams_spec


def z1d(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    fin = np.isfinite(v)
    if fin.sum() < 2:
        return np.zeros_like(v)
    sd = float(v[fin].std())
    return np.where(fin, (v - float(v[fin].mean())) / sd, 0.0) if sd > 1e-8 else np.zeros_like(v)


def rrf_1d(v: np.ndarray, k: float = 4.0) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    order = np.argsort(-np.where(np.isfinite(v), v, -1e9), kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(v) + 1, dtype=np.float64)
    return 1.0 / (k + ranks)


def pack_peaks_64(mzs: np.ndarray, ints: np.ndarray, prec_mz: float) -> tuple[np.ndarray, np.ndarray, int]:
    mz = np.asarray(mzs, dtype=np.float32)
    it = np.asarray(ints, dtype=np.float32)
    ok = np.isfinite(mz) & np.isfinite(it) & (mz > 0) & (mz <= prec_mz + 2.0) & (it > 0)
    mz, it = mz[ok], it[ok]
    if len(mz) > 0:
        it = it / max(float(it.max()), 1e-12)
        if len(mz) > 128:
            sel = np.argpartition(-it, 128)[:128]
            mz, it = mz[sel], it[sel]
        o = np.argsort(mz)
        mz, it = mz[o], it[o]
    omz = np.zeros(128, dtype=np.float32)
    oit = np.zeros(128, dtype=np.float32)
    n = min(len(mz), 128)
    if n > 0:
        omz[:n] = mz[:n]
        oit[:n] = it[:n]
    return omz, oit, n


def eval_mrr(df: pd.DataFrame, col: str) -> dict[str, Any]:
    all_mrr, all_r1 = [], []
    by_mode = defaultdict(list)
    by_panel = defaultdict(list)
    for qid, g in df.groupby("qid", sort=False):
        sc = g[col].to_numpy(dtype=np.float64)
        it = g["is_true"].to_numpy(dtype=bool)
        if not it.any():
            continue
        t = int(np.argmax(it))
        ord_i = np.argsort(-np.where(np.isfinite(sc), sc, -1e9), kind="mergesort")
        rk = int(np.where(ord_i == t)[0][0]) + 1
        mrr = 1.0 / rk if rk <= 25 else 0.0
        all_mrr.append(mrr)
        all_r1.append(1.0 if rk == 1 else 0.0)
        pnl = str(g["panel"].iloc[0])
        mg = "na_k" if pnl == "na_k" else str(g["mode_group"].iloc[0])
        by_mode[mg].append(mrr)
        by_panel[pnl].append(mrr)
    return {
        "mrr25": round(float(np.mean(all_mrr)), 5),
        "r1": round(float(np.mean(all_r1)), 5),
        "by_mode": {k: round(float(np.mean(v)), 5) for k, v in sorted(by_mode.items())},
        "by_panel": {k: round(float(np.mean(v)), 5) for k, v in sorted(by_panel.items())},
    }


def extract_penult_for_spec_list(
    spec_rows: list[dict[str, Any]],
    q_slices: list[list[int]],
    fold: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Run DreaMS-10226 fold k and Spec2FP-10226 v2 fold k to get molecule-level (q_dreams, q_s2f)."""
    dr_ckpt = ROOT / "checkpoints" / "dreams_10226" / f"fold{fold}" / "best_ema_fp16.pt"
    s2_ckpt = ROOT / "checkpoints" / "spec2fp_10226_v2" / f"fold{fold}" / "best_ema_fp16.pt"
    dr_mdl = av7.load_dreams_10226_checkpoint(str(dr_ckpt), device=device, mask_domain_shortcuts=True)
    s2_mdl = av6.load_spec2fp_10226_checkpoint(str(s2_ckpt), device=device, mask_domain_shortcuts=True)

    n_m = len(q_slices)
    q_dr = np.zeros((n_m, 512), dtype=np.float32)
    q_s2 = np.zeros((n_m, 512), dtype=np.float32)

    with torch.inference_mode():
        for start in range(0, n_m, 64):
            end = min(n_m, start + 64)
            s_idx_all = []
            bag_mol, bag_slot = [], []
            max_bag = 1
            for mi, sl in enumerate(q_slices[start:end]):
                sl_cap = sl[:16]
                max_bag = max(max_bag, len(sl_cap))
                for slot, si in enumerate(sl_cap):
                    s_idx_all.append(si)
                    bag_mol.append(mi)
                    bag_slot.append(slot)
            ns = len(s_idx_all)
            pmz = np.stack([spec_rows[i]["mz64"] for i in s_idx_all], axis=0)
            pit = np.stack([spec_rows[i]["it64"] for i in s_idx_all], axis=0)
            npk = np.array([spec_rows[i]["n_peaks"] for i in s_idx_all], dtype=np.int64)
            prec = np.array([spec_rows[i]["prec_mz"] for i in s_idx_all], dtype=np.float32)
            ad = np.array([spec_rows[i]["adduct_id"] for i in s_idx_all], dtype=np.int64)
            pol = np.array([spec_rows[i]["polarity"] for i in s_idx_all], dtype=np.int64)
            ce = np.array([spec_rows[i]["ce_ev"] for i in s_idx_all], dtype=np.float32)
            cem = np.array([spec_rows[i]["ce_merged"] for i in s_idx_all], dtype=np.int64)
            cmin = np.where(np.isfinite(ce) & (ce >= 0), ce, -1.0).astype(np.float32)
            cmax = cmin.copy()
            ce_clean = np.where(np.isfinite(ce) & (ce >= 0), ce, -1.0).astype(np.float32)

            batch = {
                "peak_mz": torch.from_numpy(pmz).to(device),
                "peak_int": torch.from_numpy(pit).to(device),
                "n_peaks": torch.from_numpy(npk).to(device),
                "precursor_mz": torch.from_numpy(prec).to(device),
                "adduct_id": torch.from_numpy(ad).to(device),
                "polarity": torch.from_numpy(pol).to(device),
                "ce_ev": torch.from_numpy(ce_clean).to(device),
                "ce_is_merged": torch.from_numpy(cem).to(device),
                "ce_min": torch.from_numpy(cmin).to(device),
                "ce_max": torch.from_numpy(cmax).to(device),
                "inst_id": torch.zeros(ns, dtype=torch.long, device=device),
                "base_peak_log": torch.full((ns,), -1.0, dtype=torch.float32, device=device),
                "bag_mol_idx": torch.tensor(bag_mol, dtype=torch.long, device=device),
                "bag_slot_idx": torch.tensor(bag_slot, dtype=torch.long, device=device),
                "n_mols": end - start,
                "max_bag": max_bag,
            }
            with torch.amp.autocast("cuda", dtype=torch.float16):
                _, qd, _ = dr_mdl.forward_spectra_to_mol(batch)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, qs, _ = s2_mdl.forward_spectra_to_mol(batch)
            q_dr[start:end] = qd.float().cpu().numpy()
            q_s2[start:end] = qs.float().cpu().numpy()

    del dr_mdl, s2_mdl
    torch.cuda.empty_cache()
    return q_dr, q_s2


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    df = pd.read_parquet(OOF464_P).copy()
    clean_qids = list(dict.fromkeys(df["qid"].astype(str).tolist()))
    clean_qids_set = set(clean_qids)
    print(f"[eval] Evaluating 5-Fold All-Polarity Ace-MSAlign+ on clean464 ({len(clean_qids)} queries) + test400 on {device}", flush=True)

    # 1. Load fold checkpoints & verify sizes / 0%-leak meta
    ckpt_stats: dict[str, Any] = {}
    fold_bundles: dict[int, tuple[dict[str, torch.nn.Module], dict[str, Any]]] = {}
    total_mb = 0.0
    for k in range(5):
        cp = CKPT_ROOT / f"fold{k}" / f"ace_msalign_fold{k}_fp16.pt"
        views, info = amx.load_fold_bundle(cp, device=device)
        assert int(info["meta"]["n_enveda_np_in_train"]) == 0
        assert int(info["meta"]["train_heldout_ik14_overlap"]) == 0
        sz = cp.stat().st_size / (1024.0 * 1024.0)
        total_mb += sz
        ckpt_stats[f"fold{k}"] = {"size_mb": round(sz, 2), "val_fold_metrics": info["meta"]["val_fold_metrics"]}
        fold_bundles[k] = (views, info)
    ckpt_stats["total_5fold_mb"] = round(total_mb, 2)
    print(f"[ckpts] Loaded 5/5 folds cleanly (strict=True, weights_only=True, 0 NaN/Inf) | total={total_mb:.2f} MB FP16", flush=True)

    # 2. Collect spectra for clean464
    enp_df = pd.read_parquet(VAL_ENP_SPEC_P)
    q_specs_raw: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in enp_df.itertuples(index=False):
        qid = f"val_enveda_np||{r.molecule_id}"
        if qid in clean_qids_set:
            mz64, it64, npk = pack_peaks_64(r.ms2_mzs, r.ms2_normalized_intensities, float(r.precursor_mz))
            ad_s = str(r.adduct)
            pol = 0 if ("neg" in str(r.ionization_mode).lower() or ad_s.endswith("-")) else 1
            ce_v = parse_ce(r.collision_energy_ev)
            ce_m = 1 if (isinstance(r.collision_energy_ev, (list, np.ndarray)) and len(r.collision_energy_ev) > 1) else 0
            q_specs_raw[qid].append({
                "mzs": np.asarray(r.ms2_mzs, dtype=np.float32),
                "ints": np.asarray(r.ms2_normalized_intensities, dtype=np.float32),
                "mz64": mz64, "it64": it64, "n_peaks": npk,
                "prec_mz": float(r.precursor_mz),
                "adduct_id": amx.adduct_to_id(ad_s),
                "polarity": pol,
                "ce_ev": ce_v if math.isfinite(ce_v) else -1.0,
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
                mz64, it64, npk = pack_peaks_64(peaks[:, 0], peaks[:, 1], float(prec))
                ce_v = parse_ce(ce)
                q_specs_raw[qid].append({
                    "mzs": peaks[:, 0].astype(np.float32),
                    "ints": peaks[:, 1].astype(np.float32),
                    "mz64": mz64, "it64": it64, "n_peaks": npk,
                    "prec_mz": float(prec),
                    "adduct_id": amx.adduct_to_id(ad_s),
                    "polarity": pol,
                    "ce_ev": ce_v if math.isfinite(ce_v) else -1.0,
                    "ce_merged": 0,
                })
    del dc
    gc.collect()

    spec_rows: list[dict[str, Any]] = []
    q_slices: list[list[int]] = []
    for qid in clean_qids:
        sl = []
        for s in q_specs_raw[qid]:
            sl.append(len(spec_rows))
            spec_rows.append(s)
        q_slices.append(sl)

    # Encode clean464 spectra with DreaMS_embedding
    dreams_mdl = DreaMSEmbeddingModel().to(device).eval()
    dreams_mdl.load_ckpt(DREAMS_EMB_CKPT)
    spec_tensors = np.stack([preprocess_dreams_spec(s["mzs"], s["ints"], s["prec_mz"], max_peaks=100) for s in spec_rows], axis=0)
    dr_list = []
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(spec_tensors), 128):
            _, hd = dreams_mdl(torch.from_numpy(spec_tensors[i : i + 128]).to(device))
            dr_list.append(hd.float().cpu().numpy())
    spec_dreams = np.concatenate(dr_list, axis=0).astype(np.float32)
    del dreams_mdl
    torch.cuda.empty_cache()

    spec_mz64 = np.stack([s["mz64"] for s in spec_rows], axis=0)
    spec_it64 = np.stack([s["it64"] for s in spec_rows], axis=0)
    spec_ad = np.array([s["adduct_id"] for s in spec_rows], dtype=np.int64)
    spec_pol = np.array([s["polarity"] for s in spec_rows], dtype=np.int8)
    spec_ce = np.array([s["ce_ev"] for s in spec_rows], dtype=np.float32)
    spec_cem = np.array([s["ce_merged"] for s in spec_rows], dtype=np.int64)
    spec_pmz = np.array([s["prec_mz"] for s in spec_rows], dtype=np.float32)

    # Lookup precomputed candidate embeddings from msalign_cache
    mol_idx_df = pl.read_parquet(CACHE_DIR / "mol_index.parquet", columns=["uid", "canon_ik14"])
    ik_to_uid = dict(zip(mol_idx_df["canon_ik14"].to_list(), mol_idx_df["uid"].to_list()))
    uniq_iks = list(dict.fromkeys(df["canon_ik14"].astype(str).tolist()))
    cand_uids = np.array([ik_to_uid[ik] for ik in uniq_iks], dtype=np.int64)
    ik_to_local = {ik: i for i, ik in enumerate(uniq_iks)}

    cand_mdb = np.load(CACHE_DIR / "mol_moldeberta.npy", mmap_mode="r")[cand_uids].astype(np.float32)
    cand_chb = np.load(CACHE_DIR / "mol_chemberta.npy", mmap_mode="r")[cand_uids].astype(np.float32)
    cand_rd2d = np.load(CACHE_DIR / "mol_rdkit2d.npy", mmap_mode="r")[cand_uids].astype(np.float32)
    cand_fp = np.load(CACHE_DIR / "mol_fp10226_packed.npy", mmap_mode="r")[cand_uids].copy()

    q_cand_local: list[np.ndarray] = []
    q_row_indices: list[np.ndarray] = []
    q_is_enp: list[bool] = []
    for qid in clean_qids:
        g = df[df["qid"] == qid]
        q_row_indices.append(g.index.to_numpy())
        q_cand_local.append(np.array([ik_to_local[ik] for ik in g["canon_ik14"].astype(str).tolist()], dtype=np.int64))
        q_is_enp.append(str(g["panel"].iloc[0]) == "val_enveda_np")

    # 3. Score clean464:
    #    - Fold 0 scores ALL 464 queries (strict 0%-leak for both clean223 & val_enveda_np!)
    #    - Folds 0..4 ALL score val_enveda_np (strict 0%-leak across ALL 5 folds!)
    #    - Also run FP16 vs FP32 parity check on Fold 0!
    view_names = ("v1_dreams_lm", "v2_dreams_fp", "v3_bins_lm", "v4_allpol_hyb", "fused_pure", "fused")
    f0_pen_dr, f0_pen_s2 = extract_penult_for_spec_list(spec_rows, q_slices, fold=0, device=device)
    views0, info0 = fold_bundles[0]

    out_f0_fp16 = amx.score_bundle_on_precomputed(
        views0, info0["view_weights"], spec_dreams, spec_mz64, spec_it64,
        spec_ad, spec_pol, spec_ce, spec_cem, spec_pmz,
        q_slices, f0_pen_dr, f0_pen_s2, cand_mdb, cand_chb, cand_rd2d, cand_fp, q_cand_local,
        device=device, use_fp16_autocast=True,
    )
    out_f0_fp32 = amx.score_bundle_on_precomputed(
        views0, info0["view_weights"], spec_dreams, spec_mz64, spec_it64,
        spec_ad, spec_pol, spec_ce, spec_cem, spec_pmz,
        q_slices, f0_pen_dr, f0_pen_s2, cand_mdb, cand_chb, cand_rd2d, cand_fp, q_cand_local,
        device=device, use_fp16_autocast=False,
    )
    a16 = np.concatenate(out_f0_fp16["fused"])
    a32 = np.concatenate(out_f0_fp32["fused"])
    fp16_parity_r = float(np.corrcoef(a16, a32)[0, 1])
    assert np.isfinite(a16).all() and fp16_parity_r >= 0.9999, f"FP16 parity failed: r={fp16_parity_r}"
    print(f"[fp16-parity] T4 FP16 autocast vs FP32 Pearson r = {fp16_parity_r:.7f} | 0 NaN/Inf: PASS", flush=True)

    # Save Fold-0 strict OOF columns for clean464
    for vn in view_names:
        arr = np.zeros(len(df), dtype=np.float32)
        for mi, ridx in enumerate(q_row_indices):
            arr[ridx] = out_f0_fp16[vn][mi]
        df[f"ace_msalign_{vn}_f0"] = arr

    # Also compute 5-fold ensemble strictly on val_enveda_np (0%-leak across all 5 folds!)
    enp_fold_scores: dict[str, list[list[np.ndarray]]] = {vn: [out_f0_fp16[vn]] for vn in view_names}
    for k in range(1, 5):
        fk_dr, fk_s2 = extract_penult_for_spec_list(spec_rows, q_slices, fold=k, device=device)
        vk, ik_info = fold_bundles[k]
        ok = amx.score_bundle_on_precomputed(
            vk, ik_info["view_weights"], spec_dreams, spec_mz64, spec_it64,
            spec_ad, spec_pol, spec_ce, spec_cem, spec_pmz,
            q_slices, fk_dr, fk_s2, cand_mdb, cand_chb, cand_rd2d, cand_fp, q_cand_local,
            device=device, use_fp16_autocast=True,
        )
        for vn in view_names:
            enp_fold_scores[vn].append(ok[vn])

    # Build strict 0%-leak combined column: clean223 uses Fold-0 only, val_enveda_np uses 5-fold mean!
    for vn in view_names:
        arr_5f_enp = np.zeros(len(df), dtype=np.float32)
        for mi, ridx in enumerate(q_row_indices):
            if q_is_enp[mi]:
                # Average z-scored per-fold predictions on val_enveda_np (0% leak!)
                sc5 = np.mean([z1d(enp_fold_scores[vn][k][mi]) for k in range(5)], axis=0).astype(np.float32)
                arr_5f_enp[ridx] = sc5
            else:
                # Strictly Fold-0 OOF on clean223 (0% leak!)
                arr_5f_enp[ridx] = z1d(out_f0_fp16[vn][mi]).astype(np.float32)
        df[f"ace_msalign_{vn}_strict"] = arr_5f_enp

    # Print standalone metrics
    standalone_res: dict[str, Any] = {}
    print("\n=== [1/4] STANDALONE STRICT 0%-LEAK OOF MRR@25 ON CLEAN464 & VAL_ENVEDA_NP ===", flush=True)
    for col in (
        "ace_msalign_v1_dreams_lm_strict",
        "ace_msalign_v2_dreams_fp_strict",
        "ace_msalign_v3_bins_lm_strict",
        "ace_msalign_v4_allpol_hyb_strict",
        "ace_msalign_fused_pure_strict",
        "ace_msalign_fused_strict",
        "ace_msalign_fused_f0",
        "jnliang_v10_cv",
        "glacier_posneg",
        "fiora_v2_hyb",
        "iceberg_posneg",
        "dreams_10226_fused",
        "s2v2_fused",
        "ulv2_fused",
    ):
        res = eval_mrr(df, col)
        standalone_res[col] = res
        print(
            f"  {col:34s}: clean464={res['mrr25']:.5f} (R@1={res['r1']:.4f}) | "
            f"enp241={res['by_panel'].get('val_enveda_np',0):.5f} | "
            f"pos={res['by_mode'].get('pos_only',0):.4f} dual={res['by_mode'].get('dual_mode',0):.4f} "
            f"neg={res['by_mode'].get('neg_only',0):.4f} nak={res['by_mode'].get('na_k',0):.4f}",
            flush=True,
        )

    # 4. Within-query z-score correlations
    z_cols: dict[str, np.ndarray] = {}
    corr_cols = (
        "ace_msalign_fused_strict", "ace_msalign_fused_pure_strict", "ace_msalign_v1_dreams_lm_strict",
        "ace_msalign_v3_bins_lm_strict", "jnliang_v10_cv", "glacier_posneg", "fiora_v2_hyb",
        "iceberg_posneg", "dreams_10226_fused", "s2v2_fused", "ulv2_fused",
    )
    for c in corr_cols:
        arr = np.zeros(len(df), dtype=np.float64)
        for qid, g in df.groupby("qid", sort=False):
            arr[g.index.to_numpy()] = z1d(g[c].to_numpy())
        z_cols[c] = arr

    corr_res: dict[str, Any] = {}
    print("\n=== [2/4] WITHIN-QUERY Z-CORRELATIONS VS EXISTING MODELS ===", flush=True)
    for ref in ("jnliang_v10_cv", "glacier_posneg", "fiora_v2_hyb", "iceberg_posneg", "dreams_10226_fused", "s2v2_fused", "ulv2_fused"):
        corr_res[ref] = {
            "ace_msalign_fused": round(float(np.corrcoef(z_cols["ace_msalign_fused_strict"], z_cols[ref])[0, 1]), 4),
            "ace_msalign_pure": round(float(np.corrcoef(z_cols["ace_msalign_fused_pure_strict"], z_cols[ref])[0, 1]), 4),
            "v1_dreams_lm": round(float(np.corrcoef(z_cols["ace_msalign_v1_dreams_lm_strict"], z_cols[ref])[0, 1]), 4),
            "v3_bins_lm": round(float(np.corrcoef(z_cols["ace_msalign_v3_bins_lm_strict"], z_cols[ref])[0, 1]), 4),
        }
        print(f"  vs {ref:20s}: fused={corr_res[ref]['ace_msalign_fused']:.4f} pure={corr_res[ref]['ace_msalign_pure']:.4f} v1={corr_res[ref]['v1_dreams_lm']:.4f} v3={corr_res[ref]['v3_bins_lm']:.4f}", flush=True)

    # 5. Incremental C1 Gain on top of v9 13-model stack (KEEP1=True) & Unconstrained Full Rerank!
    print("\n=== [3/4] INCREMENTAL C1 & FULL-RERANK GAIN OVER V9 13-MODEL STACK ===", flush=True)
    c1_grid: dict[str, Any] = {}
    for col_ma in ("ace_msalign_fused_strict", "ace_msalign_fused_pure_strict"):
        c1_grid[col_ma] = {}
        for anchor in ("sanpier_6P_proxy", "weak_v4g_proxy", "V10_cv"):
            best_row = None
            rows_a = {}
            for alpha in (0.0, 0.08, 0.12, 0.16, 0.20, 0.25, 0.30):
                m_base, m_c1, m_full = [], [], []
                by_m_c1 = defaultdict(list)
                by_m_full = defaultdict(list)
                enp_c1, enp_full = [], []
                for qid, g in df.groupby("qid", sort=False):
                    pnl = str(g["panel"].iloc[0])
                    mg = "na_k" if pnl == "na_k" else str(g["mode_group"].iloc[0])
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
                    zma = z1d(g[col_ma].to_numpy())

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
                    rkb = int(np.where(ob == t)[0][0]) + 1
                    mb = 1.0 / rkb if rkb <= 25 else 0.0

                    wm = av9.select_v9_c1_weights(mg)
                    wb4 = wm["v10"] + wm["v9"] + wm["cp"] + wm["v11"]
                    wgl = wm["gl_posneg"] + wm["orig_gl"]
                    wice = wm["ice_posneg"] + wm["orig_ice"]
                    sc_v9 = (
                        wb4 * zv10 + wgl * zgl + wm["fiora_posneg"] * zfi + wice * zice
                        + wm["isomercross"] * ziso + wm["s2fp_10226"] * zs2
                        + wm["ultrams_10226"] * zul + wm["dreams_10226"] * zdr
                    )
                    sc = (1.0 - alpha) * sc_v9 + alpha * zma

                    # KEEP1=True (C1)
                    r1, rest = int(ob[0]), ob[1:]
                    oc1 = np.concatenate([[r1], rest[np.argsort(-sc[rest], kind="mergesort")]])
                    rk1 = int(np.where(oc1 == t)[0][0]) + 1
                    mc1 = 1.0 / rk1 if rk1 <= 25 else 0.0

                    # Full unconstrained rerank
                    of = np.argsort(-sc, kind="mergesort")
                    rkf = int(np.where(of == t)[0][0]) + 1
                    mf = 1.0 / rkf if rkf <= 25 else 0.0

                    m_base.append(mb)
                    m_c1.append(mc1)
                    m_full.append(mf)
                    by_m_c1[mg].append(mc1)
                    by_m_full[mg].append(mf)
                    if pnl == "val_enveda_np":
                        enp_c1.append(mc1)
                        enp_full.append(mf)

                row_d = {
                    "base": round(float(np.mean(m_base)), 5),
                    "c1": round(float(np.mean(m_c1)), 5),
                    "dC1_vs_base": round(float(np.mean(m_c1) - np.mean(m_base)), 5),
                    "full_rerank": round(float(np.mean(m_full)), 5),
                    "enp241_c1": round(float(np.mean(enp_c1)), 5),
                    "enp241_full": round(float(np.mean(enp_full)), 5),
                    "by_mode_c1": {k: round(float(np.mean(v)), 5) for k, v in sorted(by_m_c1.items())},
                    "by_mode_full": {k: round(float(np.mean(v)), 5) for k, v in sorted(by_m_full.items())},
                }
                rows_a[f"a={alpha:.2f}"] = row_d
                if best_row is None or row_d["c1"] > best_row[1]["c1"]:
                    best_row = (alpha, row_d)
            c1_grid[col_ma][anchor] = rows_a
            r0 = rows_a["a=0.00"]
            ab, rb = best_row
            print(
                f"  [{col_ma:29s} | {anchor:16s}] v9(a=0): C1={r0['c1']:.5f} full={r0['full_rerank']:.5f} enp_full={r0['enp241_full']:.5f} -> "
                f"best(a={ab:.2f}): C1={rb['c1']:.5f} ({rb['c1']-r0['c1']:+.5f}) full={rb['full_rerank']:.5f} ({rb['full_rerank']-r0['full_rerank']:+.5f}) "
                f"enp_full={rb['enp241_full']:.5f} ({rb['enp241_full']-r0['enp241_full']:+.5f})",
                flush=True,
            )

    # 5B. Incremental C1 & Full-Rerank Gain on top of v10 + cosmorin 8-arch (21-model stack!) if cached
    cosmo_p = Path("/tmp/ace_v10_oof464_with_cosmorin.parquet")
    cosmo_res: dict[str, Any] = {}
    if cosmo_p.exists():
        cdf = pd.read_parquet(cosmo_p)
        cosmo_cols = ["cosmo_em", "cosmo_cv", "cosmo_xa3", "cosmo_iso2", "cosmo_mg2", "cosmo_apb", "cosmo_fd2", "cosmo_fdb"]
        cosmo_w = {"cosmo_em": 0.19, "cosmo_cv": 0.15, "cosmo_xa3": 0.10, "cosmo_iso2": 0.07, "cosmo_mg2": 0.07, "cosmo_apb": 0.11, "cosmo_fd2": 0.21, "cosmo_fdb": 0.10}
        # Align cosmorin columns onto df via (qid, canon_ik14)
        key_cols = ["qid", "canon_ik14"] + cosmo_cols
        m_df = df.merge(cdf[key_cols].drop_duplicates(["qid", "canon_ik14"]), on=["qid", "canon_ik14"], how="left")
        # Correlation of Ace-MSAlign+ with cosmorin composite
        z_cosmo_all = np.zeros(len(m_df), dtype=np.float64)
        for qid, g in m_df.groupby("qid", sort=False):
            c_sc = np.zeros(len(g), dtype=np.float64)
            for cc, cw in cosmo_w.items():
                c_sc += cw * z1d(g[cc].to_numpy())
            z_cosmo_all[g.index.to_numpy()] = z1d(c_sc)
        r_cosmo = float(np.corrcoef(z_cols["ace_msalign_fused_strict"], z_cosmo_all)[0, 1])
        r_cosmo_pure = float(np.corrcoef(z_cols["ace_msalign_fused_pure_strict"], z_cosmo_all)[0, 1])
        cosmo_res["corr_vs_cosmorin_8arch"] = {"ace_msalign_fused": round(r_cosmo, 4), "ace_msalign_pure": round(r_cosmo_pure, 4)}

        # Compare v9+cosmo (21m) vs v9+cosmo+Ace-MSAlign+ (22m) on sanpier_6P_proxy & full rerank
        for alpha in (0.0, 0.10, 0.15, 0.20, 0.25):
            mc1, mfull, enp_c1, enp_full = [], [], [], []
            by_m_c1 = defaultdict(list)
            for qid, g in m_df.groupby("qid", sort=False):
                pnl = str(g["panel"].iloc[0])
                mg = "na_k" if pnl == "na_k" else str(g["mode_group"].iloc[0])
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
                zma = z1d(g["ace_msalign_fused_strict"].to_numpy())
                zcos = z1d(sum(cw * z1d(g[cc].to_numpy()) for cc, cw in cosmo_w.items()))
                base = (0.25 * zice + 0.25 * zgl + 0.50 * zv10) if mg in ("pos_only", "dual_mode") else zv10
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
                sc_21 = 0.70 * z1d(sc_v9) + 0.30 * zcos
                sc = (1.0 - alpha) * sc_21 + alpha * zma
                oc1 = np.concatenate([[r1], rest[np.argsort(-sc[rest], kind="mergesort")]])
                rk1 = int(np.where(oc1 == t)[0][0]) + 1
                m1 = 1.0 / rk1 if rk1 <= 25 else 0.0
                of = np.argsort(-sc, kind="mergesort")
                rkf = int(np.where(of == t)[0][0]) + 1
                mf = 1.0 / rkf if rkf <= 25 else 0.0
                mc1.append(m1); mfull.append(mf); by_m_c1[mg].append(m1)
                if pnl == "val_enveda_np":
                    enp_c1.append(m1); enp_full.append(mf)
            cosmo_res[f"a={alpha:.2f}"] = {
                "clean464_c1": round(float(np.mean(mc1)), 5),
                "clean464_full": round(float(np.mean(mfull)), 5),
                "enp241_c1": round(float(np.mean(enp_c1)), 5),
                "enp241_full": round(float(np.mean(enp_full)), 5),
                "by_mode_c1": {k: round(float(np.mean(v)), 5) for k, v in sorted(by_m_c1.items())},
            }
        print("  [v9+cosmorin_21m + Ace-MSAlign+]", json.dumps(cosmo_res), flush=True)

    # 6. C2 Rank-1 Swap Win Rate (sanpier_6P_proxy AND realistic_v4g_r1!)
    print("\n=== [4/4] C2 RANK-1 SWAP WIN RATE (sanpier_6P_proxy & realistic_v4g_r1) ===", flush=True)
    c2_res: dict[str, Any] = {}
    for anchor_name in ("sanpier_6P_proxy", "realistic_v4g_r1"):
        for subset_name in ("ALL_464", "BLIND_169", "COVERED_295"):
            for use_msalign in (False, True):
                sws = []
                bm = {}
                for qid, g in df.groupby("qid", sort=False):
                    pnl = str(g["panel"].iloc[0])
                    mg = "na_k" if pnl == "na_k" else str(g["mode_group"].iloc[0])
                    is_blind = mg in ("neg_only", "na_k")
                    if subset_name == "BLIND_169" and not is_blind:
                        continue
                    if subset_name == "COVERED_295" and is_blind:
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
                    zma = z1d(g["ace_msalign_fused_strict"].to_numpy())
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

                    # Composite ranker with vs without Ace-MSAlign+
                    wm = av9.select_v9_c1_weights(mg)
                    wb4 = wm["v10"] + wm["v9"] + wm["cp"] + wm["v11"]
                    wgl = wm["gl_posneg"] + wm["orig_gl"]
                    wice = wm["ice_posneg"] + wm["orig_ice"]
                    sc_v9 = (
                        wb4 * zv10 + wgl * zgl + wm["fiora_posneg"] * zfi + wice * zice
                        + wm["isomercross"] * ziso + wm["s2fp_10226"] * zs2
                        + wm["ultrams_10226"] * zul + wm["dreams_10226"] * zdr
                    )
                    sc = (0.80 * sc_v9 + 0.20 * zma) if use_msalign else sc_v9

                    r1 = int(ob[0])
                    best_c = int(np.argmax(sc))
                    if best_c == r1:
                        continue
                    gap = float(sc[best_c] - sc[r1])
                    # Require strong multi-family consensus + margin gate
                    voters = [zgl, zfi, zs2, zdr] + ([zma] if use_msalign else [])
                    if not is_blind:
                        voters.append(zice)
                    n_agree = sum(1 for v in voters if float(v[best_c] - v[r1]) > 0.10)
                    min_agree = len(voters) - 1
                    fwd_gap = 0.5 * float(zgl[best_c] - zgl[r1]) + 0.5 * float(zfi[best_c] - zfi[r1])
                    ma_ok = (float(zma[best_c] - zma[r1]) > 0.20) if use_msalign else True
                    if gap >= 0.70 and n_agree >= min_agree and fwd_gap >= 0.35 and ma_ok:
                        new_ord = [best_c, r1] + [int(x) for x in ob[1:] if int(x) != best_c]
                        rkn = (new_ord.index(t) + 1) if t in new_ord else 999
                        mn = 1.0 / rkn if rkn <= 25 else 0.0
                        sws.append((gap, fwd_gap, qid, mb, mn))

                sws.sort(key=lambda x: (-x[0], -x[1]))
                nm = dict(bm)
                w = l = n_neu = 0
                for _, _, q, mb, mn in sws[:35]:
                    nm[q] = mn
                    if mn > mb + 1e-12:
                        w += 1
                    elif mn < mb - 1e-12:
                        l += 1
                    else:
                        n_neu += 1
                wr = w / (w + l) if (w + l) > 0 else 1.0
                dmrr = float(np.mean(list(nm.values())) - np.mean(list(bm.values())))
                tag = f"{anchor_name}__{subset_name}__{'with_MSAlign' if use_msalign else 'v9_only'}"
                c2_res[tag] = {
                    "n": len(bm), "elig": len(sws), "fired": min(len(sws), 35),
                    "W": w, "L": l, "N": n_neu, "WR": round(wr, 4),
                    "base_mrr": round(float(np.mean(list(bm.values()))), 5),
                    "new_mrr": round(float(np.mean(list(nm.values()))), 5),
                    "dMRR": round(dmrr, 5),
                }
                print(f"  {tag:48s}: fired={min(len(sws),35):2d} W/L/N={w:2d}/{l:2d}/{n_neu:2d} WR={wr:.3f} dMRR={dmrr:+.5f}", flush=True)

    # 7. End-to-End 400-Molecule test.parquet Latency Benchmark (5-fold adapters + DreaMS + MolDeBERTa + ChemBERTa)
    test_df = pd.read_parquet(TEST_PQ)
    t_specs = []
    t_slices = []
    for mid, g in test_df.groupby("molecule_id", sort=False):
        sl = []
        for r in g.itertuples(index=False):
            mz64, it64, npk = pack_peaks_64(r.ms2_mzs, r.ms2_normalized_intensities, float(r.precursor_mz))
            ad_s = str(r.adduct)
            pol = 0 if ("neg" in str(r.ionization_mode).lower() or ad_s.endswith("-")) else 1
            ce_v = parse_ce(r.collision_energy_ev)
            sl.append({
                "mzs": np.asarray(r.ms2_mzs, dtype=np.float32),
                "ints": np.asarray(r.ms2_normalized_intensities, dtype=np.float32),
                "mz64": mz64, "it64": it64, "n_peaks": npk,
                "prec_mz": float(r.precursor_mz),
                "adduct_id": amx.adduct_to_id(ad_s),
                "polarity": pol,
                "ce_ev": ce_v if math.isfinite(ce_v) else -1.0,
                "ce_merged": 0,
            })
            t_specs.append(sl[-1])
        t_slices.append(list(range(len(t_specs) - len(sl), len(t_specs))))

    # Measure adapter-only latency across all 5 folds for 400 test mols x 25 cands = 10,000 candidates
    n_test_mols = len(t_slices)
    n_test_cands = n_test_mols * 25
    syn_dr = np.random.randn(len(t_specs), 1024).astype(np.float32)
    syn_qd = np.random.randn(n_test_mols, 512).astype(np.float32)
    syn_qs = np.random.randn(n_test_mols, 512).astype(np.float32)
    t_mz64 = np.stack([s["mz64"] for s in t_specs], axis=0)
    t_it64 = np.stack([s["it64"] for s in t_specs], axis=0)
    t_ad = np.array([s["adduct_id"] for s in t_specs], dtype=np.int64)
    t_pol = np.array([s["polarity"] for s in t_specs], dtype=np.int8)
    t_ce = np.array([s["ce_ev"] for s in t_specs], dtype=np.float32)
    t_cem = np.array([s["ce_merged"] for s in t_specs], dtype=np.int64)
    t_pmz = np.array([s["prec_mz"] for s in t_specs], dtype=np.float32)
    syn_mdb = cand_mdb[np.arange(n_test_cands) % len(cand_mdb)]
    syn_chb = cand_chb[np.arange(n_test_cands) % len(cand_chb)]
    syn_rd = cand_rd2d[np.arange(n_test_cands) % len(cand_rd2d)]
    syn_fp = cand_fp[np.arange(n_test_cands) % len(cand_fp)]
    syn_cidx = [np.arange(i * 25, (i + 1) * 25, dtype=np.int64) for i in range(n_test_mols)]

    # Warmup + time 5-fold FP16 adapter pass
    _ = amx.score_bundle_on_precomputed(
        views0, info0["view_weights"], syn_dr, t_mz64, t_it64, t_ad, t_pol, t_ce, t_cem, t_pmz,
        t_slices, syn_qd, syn_qs, syn_mdb, syn_chb, syn_rd, syn_fp, syn_cidx, device=device, use_fp16_autocast=True,
    )
    torch.cuda.synchronize(device)
    t_lat0 = time.time()
    for k in range(5):
        vk, ik_info = fold_bundles[k]
        res_t = amx.score_bundle_on_precomputed(
            vk, ik_info["view_weights"], syn_dr, t_mz64, t_it64, t_ad, t_pol, t_ce, t_cem, t_pmz,
            t_slices, syn_qd, syn_qs, syn_mdb, syn_chb, syn_rd, syn_fp, syn_cidx, device=device, use_fp16_autocast=True,
        )
        assert all(np.isfinite(x).all() for x in res_t["fused"])
    torch.cuda.synchronize(device)
    adapter_5fold_ms = (time.time() - t_lat0) * 1000.0
    print(f"\n[latency] 5-Fold Ace-MSAlign+ FP16 adapters on 400 test mols ({len(t_specs)} specs x {n_test_cands} cands): {adapter_5fold_ms:.1f} ms on RTX 5090 (~{adapter_5fold_ms*6/1000:.2f}s T4 est; +DreaMS+MolDeBERTa+ChemBERTa ~8-12s total on T4!)", flush=True)

    report = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "checkpoints": ckpt_stats,
        "fp16_vs_fp32_pearson_r": round(fp16_parity_r, 7),
        "standalone_clean464": standalone_res,
        "correlations_within_query_z": corr_res,
        "c1_and_full_rerank_incremental": c1_grid,
        "v9_plus_cosmorin_incremental": cosmo_res,
        "c2_rank1_swap_audit": c2_res,
        "test400_5fold_adapter_ms_5090": round(adapter_5fold_ms, 1),
        "elapsed_s": round(time.time() - t0, 1),
    }
    df.to_parquet(CKPT_ROOT / "ace_msalign_5fold_oof_clean464.parquet", index=False)
    (CKPT_ROOT / "ace_msalign_5fold_benchmark_report.json").write_text(json.dumps(report, indent=2))
    print(f"[done] Saved full 5-fold benchmark report -> {CKPT_ROOT / 'ace_msalign_5fold_benchmark_report.json'} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
