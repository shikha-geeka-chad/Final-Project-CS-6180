#!/usr/bin/env python3
"""Head-to-head b @ z benchmark: Spec2FP-10226 vs leak-free FPNet (+ UltraMS-10226 if ready) & 5-Fold Audit.

Uses Official RDKit 2026.03.3 via `cv_eval.evaluate_reranker_scores(..., verify_with_rdkit=True)`.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from typing import Any

import numpy as np
import polars as pl
import torch

sys.path.insert(0, "/workspace/casmi26/src")
sys.path.insert(0, "/workspace/casmi26/src/models")

from cv_eval import evaluate_reranker_scores, load_val_candidates, load_val_gt
from fp_10226_spec import FP_SELECTED_BITS, unpack_fp_10226_torch
from train_spec2fp_10226 import (
    BENCH_DIR,
    CAND_FP10226_PATH,
    PACKED_DIR,
    PANEL_LOGITS_PATH,
    Spec2FP10226,
    VAL_CANDS_PATH,
    _compute_pool_metrics,
    build_adduct_tables,
    verify_fp16_checkpoint,
)

SPEC2FP_DIR = "/workspace/casmi26/checkpoints/spec2fp_10226"
ULTRAMS_DIR = "/workspace/casmi26/checkpoints/ultrams_10226"


def build_val_enveda_np_fp_cache() -> dict[str, Any]:
    vc = pl.read_parquet(
        VAL_CANDS_PATH,
        columns=["val_name", "molecule_id", "cand_idx", "canon_ik14", "same_formula", "is_true"],
    ).filter(pl.col("val_name") == "val_enveda_np")
    by_mol = vc.partition_by("molecule_id", as_dict=True, maintain_order=True)
    u_cidx = np.array(sorted(vc["cand_idx"].unique().to_list()), dtype=np.int64)
    cidx_to_local = {int(ci): i for i, ci in enumerate(u_cidx.tolist())}
    cand_fp_all = np.load(CAND_FP10226_PATH, mmap_mode="r")
    fp_packed = np.ascontiguousarray(cand_fp_all[u_cidx])
    return {
        "by_mol": by_mol,
        "u_cidx": u_cidx,
        "cidx_to_local": cidx_to_local,
        "fp_packed": fp_packed,
    }


def align_npz_to_gt(npz_path: str, gt_mol_ids: list[str]) -> np.ndarray:
    z = np.load(npz_path, allow_pickle=True)
    mids = [str(x) for x in z["molecule_ids"].tolist()]
    idx_map = {m: i for i, m in enumerate(mids)}
    order = np.array([idx_map[m] for m in gt_mol_ids], dtype=np.int64)
    return z["fp_logits"][order].astype(np.float32)


def score_bz_on_enveda_np(
    mol_ids: list[str],
    logits_np: np.ndarray,
    cache: dict[str, Any],
    device: torch.device,
) -> dict[str, np.ndarray]:
    by_mol = cache["by_mol"]
    cidx_to_local = cache["cidx_to_local"]
    fp_packed = cache["fp_packed"]
    z_t = torch.from_numpy(np.asarray(logits_np, dtype=np.float32)).to(device)

    scores: dict[str, np.ndarray] = {}
    for mi, mid in enumerate(mol_ids):
        mdf = by_mol[(mid,)]
        cidxs = mdf["cand_idx"].to_list()
        local_ids = np.array([cidx_to_local[int(ci)] for ci in cidxs], dtype=np.int64)
        c_fp_t = unpack_fp_10226_torch(torch.from_numpy(fp_packed[local_ids]).to(device))
        scores[mid] = (c_fp_t @ z_t[mi]).cpu().numpy().astype(np.float64)
    return scores


def eval_scores_official_rdkit(
    scores_bz: dict[str, np.ndarray],
    mol_ids: list[str],
    modes_by_mol: dict[str, str],
    by_mol: dict[Any, pl.DataFrame],
    canon_cache: dict[str, tuple[str | None, str | None]],
) -> dict[str, Any]:
    # Official RDKit 2026.03.3 cv_eval.py (exact canonicalization + heavy-atom gating)
    rd_res = evaluate_reranker_scores(
        "val_enveda_np",
        scores_bz,
        max_rank=25,
        verify_with_rdkit=True,
        canon_cache=canon_cache,
    )
    # Also compute Hit@50, Hit@100, and per-mode Hit@50 (exact alignment with pool metrics)
    pm = _compute_pool_metrics(by_mol, mol_ids, modes_by_mol, scores_bz, same_formula_only=False, max_rank=25)
    # Sanity check: official RDKit MRR@25 must match fast pool MRR@25 (within tiny float tolerance)
    mrr_diff = abs(rd_res["mrr_at_25"] - pm["mrr25"])
    modes_rd = rd_res["strata"]["mode"]
    out = {
        "mrr25": round(float(rd_res["mrr_at_25"]), 4),
        "hit1": round(float(rd_res["hit_at_1"]), 4),
        "hit5": round(float(rd_res["hit_at_5"]), 4),
        "hit25": round(float(rd_res["hit_at_25"]), 4),
        "hit50": round(float(pm["hit50"]), 4),
        "hit100": round(float(pm["hit100"]), 4),
        "rdkit_pool_mrr_diff": round(float(mrr_diff), 6),
        "modes": {},
    }
    for m in ["pos_only", "neg_only", "dual_mode"]:
        if m in modes_rd:
            out["modes"][m] = {
                "n": int(modes_rd[m]["n"]),
                "mrr25": round(float(modes_rd[m]["mrr_at_25"]), 4),
                "hit1": round(float(modes_rd[m]["hit_at_1"]), 4),
                "hit25": round(float(modes_rd[m]["hit_at_25"]), 4),
                "hit50": round(float(pm["modes"][m]["hit50"]), 4),
            }
    return out


def fmt_line(name: str, r: dict[str, Any]) -> str:
    ms = r["modes"]
    p = ms["pos_only"]
    n = ms["neg_only"]
    d = ms["dual_mode"]
    return (
        f"{name:40s} | MRR25={r['mrr25']:.4f} | H1={r['hit1']:.4f} H5={r['hit5']:.4f} "
        f"H25={r['hit25']:.4f} H50={r['hit50']:.4f} H100={r['hit100']:.4f} | "
        f"pos={p['mrr25']:.4f}(H50={p['hit50']:.3f}) "
        f"neg={n['mrr25']:.4f}(H50={n['hit50']:.3f}) "
        f"dual={d['mrr25']:.4f}(H50={d['hit50']:.3f})"
    )


def run_fold0_h2h(device: torch.device) -> dict[str, Any]:
    t0 = time.time()
    cache = build_val_enveda_np_fp_cache()
    gt = load_val_gt("val_enveda_np")
    mol_ids = gt["molecule_id"].to_list()
    canon_iks = gt["canon_ik14"].to_list()
    modes_by_mol = dict(zip(mol_ids, gt["mode_group"].to_list()))

    panel = np.load(PANEL_LOGITS_PATH, allow_pickle=True)
    p_keys = [str(x) for x in panel["keys"].tolist()]
    ik_to_pi = {k: i for i, k in enumerate(p_keys)}
    p_order = np.array([ik_to_pi[ik] for ik in canon_iks], dtype=np.int64)
    z_fpnet_f0 = panel["fold0"][p_order].astype(np.float32)
    z_fpnet_ab = panel["ab"][p_order].astype(np.float32)

    s2f_path = os.path.join(SPEC2FP_DIR, "fold0", "oof_preds_val_enveda_np.npz")
    z_s2f = align_npz_to_gt(s2f_path, mol_ids)

    ums_path = os.path.join(ULTRAMS_DIR, "fold0", "oof_preds_val_enveda_np.npz")
    has_ums = os.path.exists(ums_path)
    z_ums = align_npz_to_gt(ums_path, mol_ids) if has_ums else None

    canon_cache: dict[str, tuple[str | None, str | None]] = {}

    def eval_z(Z: np.ndarray) -> dict[str, Any]:
        sc = score_bz_on_enveda_np(mol_ids, Z, cache, device)
        return eval_scores_official_rdkit(sc, mol_ids, modes_by_mol, cache["by_mol"], canon_cache)

    r_sf = float(np.corrcoef(z_s2f.ravel(), z_fpnet_f0.ravel())[0, 1])
    print("=" * 135)
    print("HEAD-TO-HEAD b @ z BENCHMARK ON val_enveda_np (n=250, STRICTLY HELD-OUT, OFFICIAL RDKit 2026.03.3 cv_eval.py)")
    print("=" * 135)
    print(
        f"[logit stats] Spec2FP-10226 f0: mean={z_s2f.mean():.3f}, std={z_s2f.std():.3f} | "
        f"FPNet fold0_full: mean={z_fpnet_f0.mean():.3f}, std={z_fpnet_f0.std():.3f} | "
        f"Pearson r={r_sf:.4f}"
    )
    if has_ums and z_ums is not None:
        r_su = float(np.corrcoef(z_s2f.ravel(), z_ums.ravel())[0, 1])
        r_uf = float(np.corrcoef(z_ums.ravel(), z_fpnet_f0.ravel())[0, 1])
        print(
            f"[logit stats] UltraMS-10226 f0: mean={z_ums.mean():.3f}, std={z_ums.std():.3f} | "
            f"r(Spec2FP,UltraMS)={r_su:.4f} | r(UltraMS,FPNet_f0)={r_uf:.4f}"
        )

    out: dict[str, Any] = {
        "logit_stats": {
            "spec2fp_f0_mean": round(float(z_s2f.mean()), 4),
            "spec2fp_f0_std": round(float(z_s2f.std()), 4),
            "fpnet_f0_mean": round(float(z_fpnet_f0.mean()), 4),
            "fpnet_f0_std": round(float(z_fpnet_f0.std()), 4),
            "pearson_r_spec2fp_fpnet_f0": round(r_sf, 4),
        },
        "baselines": {},
        "raw_blend_sweep": {},
        "global_std_norm_blend_sweep": {},
        "per_mol_std_norm_blend_sweep": {},
    }

    print("\n--- Baselines (Pure b @ z) ---")
    for label, Z in [
        ("FPNet fold0_full (leak-free)", z_fpnet_f0),
        ("FPNet ab_full (ref, all-fold)", z_fpnet_ab),
        ("Spec2FP-10226 fold0", z_s2f),
    ]:
        r = eval_z(Z)
        out["baselines"][label] = r
        print(fmt_line(label, r))
    if has_ums and z_ums is not None:
        r = eval_z(z_ums)
        out["baselines"]["UltraMS-10226 fold0"] = r
        print(fmt_line("UltraMS-10226 fold0", r))

    weights = [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]

    print("\n--- Single-Pass Logit Blend (RAW): b @ (w_s * z_spec2fp + (1-w_s) * z_fpnet_f0) ---")
    for ws in weights:
        wf = round(1.0 - ws, 2)
        Z = ws * z_s2f + wf * z_fpnet_f0
        r = eval_z(Z)
        tag = f"raw w_s={ws:.1f}, w_f={wf:.1f}"
        out["raw_blend_sweep"][tag] = r
        print(fmt_line(tag, r))

    print("\n--- Single-Pass Logit Blend (GLOBAL STD-NORM): b @ (w_s * z_s/std_s + (1-w_s) * z_f/std_f) ---")
    z_s_g = z_s2f / (z_s2f.std() + 1e-8)
    z_f_g = z_fpnet_f0 / (z_fpnet_f0.std() + 1e-8)
    for ws in weights:
        wf = round(1.0 - ws, 2)
        Z = ws * z_s_g + wf * z_f_g
        r = eval_z(Z)
        tag = f"gstd w_s={ws:.1f}, w_f={wf:.1f}"
        out["global_std_norm_blend_sweep"][tag] = r
        print(fmt_line(tag, r))

    print("\n--- Single-Pass Logit Blend (PER-MOL STD-NORM): b @ (w_s * z_s/std_i + (1-w_s) * z_f/std_i) ---")
    z_s_m = z_s2f / (z_s2f.std(axis=1, keepdims=True) + 1e-8)
    z_f_m = z_fpnet_f0 / (z_fpnet_f0.std(axis=1, keepdims=True) + 1e-8)
    for ws in weights:
        wf = round(1.0 - ws, 2)
        Z = ws * z_s_m + wf * z_f_m
        r = eval_z(Z)
        tag = f"mstd w_s={ws:.1f}, w_f={wf:.1f}"
        out["per_mol_std_norm_blend_sweep"][tag] = r
        print(fmt_line(tag, r))

    if has_ums and z_ums is not None:
        out["three_way_blend"] = {}
        z_u_g = z_ums / (z_ums.std() + 1e-8)
        print("\n--- 2-Way (Spec2FP + UltraMS) & 3-Way (Spec2FP + UltraMS + FPNet_f0) Single-Pass Logit Blend ---")
        combos = [
            ("2way-raw (0.50*S + 0.50*U)", 0.50 * z_s2f + 0.50 * z_ums),
            ("2way-gstd (0.50*S + 0.50*U)", 0.50 * z_s_g + 0.50 * z_u_g),
            ("3way-raw (0.33*S + 0.33*U + 0.34*F)", (z_s2f + z_ums + z_fpnet_f0) / 3.0),
            ("3way-raw (0.35*S + 0.35*U + 0.30*F)", 0.35 * z_s2f + 0.35 * z_ums + 0.30 * z_fpnet_f0),
            ("3way-raw (0.30*S + 0.30*U + 0.40*F)", 0.30 * z_s2f + 0.30 * z_ums + 0.40 * z_fpnet_f0),
            ("3way-raw (0.25*S + 0.25*U + 0.50*F)", 0.25 * z_s2f + 0.25 * z_ums + 0.50 * z_fpnet_f0),
            ("3way-gstd (0.33*S + 0.33*U + 0.34*F)", (z_s_g + z_u_g + z_f_g) / 3.0),
            ("3way-gstd (0.35*S + 0.35*U + 0.30*F)", 0.35 * z_s_g + 0.35 * z_u_g + 0.30 * z_f_g),
            ("3way-gstd (0.30*S + 0.30*U + 0.40*F)", 0.30 * z_s_g + 0.30 * z_u_g + 0.40 * z_f_g),
            ("3way-gstd (0.25*S + 0.25*U + 0.50*F)", 0.25 * z_s_g + 0.25 * z_u_g + 0.50 * z_f_g),
            ("3way-gstd (0.20*S + 0.30*U + 0.50*F)", 0.20 * z_s_g + 0.30 * z_u_g + 0.50 * z_f_g),
            ("3way-gstd (0.30*S + 0.20*U + 0.50*F)", 0.30 * z_s_g + 0.20 * z_u_g + 0.50 * z_f_g),
        ]
        for label, Z in combos:
            r = eval_z(Z)
            out["three_way_blend"][label] = r
            print(fmt_line(label, r))

    print(f"\n[done] Head-to-head benchmark completed in {time.time() - t0:.2f}s (RDKit 2026.03.3 verified)")
    return out


def run_5fold_audit() -> dict[str, Any]:
    print("\n" + "=" * 135)
    print("5-FOLD SPEC2FP-10226 COMPLETE OOF, CHECKPOINT, CROSS-FOLD TEST CORRELATION & DISK AUDIT")
    print("=" * 135)
    adduct_mult, adduct_off, adduct_chg, adduct_vocab_size = build_adduct_tables(PACKED_DIR)
    audit: dict[str, Any] = {"folds": {}, "cross_fold_test_r": {}}
    test_logits: list[np.ndarray] = []

    np_bz_mrrs, np_cos_mrrs, np_fus_mrrs = [], [], []
    np_bz_h25, np_bz_h50, np_fus_h25, np_fus_h50 = [], [], [], []
    tt_bz_mrrs, tt_cos_mrrs, tt_fus_mrrs = [], [], []
    tt_bz_h25, tt_bz_h50, tt_fus_h25, tt_fus_h50 = [], [], [], []
    spec_ms_list, cand_ms_list = [], []

    for k in range(5):
        fdir = os.path.join(SPEC2FP_DIR, f"fold{k}")
        sum_path = os.path.join(fdir, "final_summary.json")
        cfg_path = os.path.join(fdir, "config.json")
        fp16_path = os.path.join(fdir, "best_ema_fp16.pt")
        test_path = os.path.join(fdir, "test_preds.npz")
        if not os.path.exists(sum_path):
            print(f"  fold{k}: MISSING {sum_path}")
            continue

        s = json.load(open(sum_path))
        cfg = json.load(open(cfg_path))
        ver = verify_fp16_checkpoint(fp16_path, adduct_vocab_size, adduct_mult, adduct_off, adduct_chg, cfg)
        has_fp32 = any(os.path.exists(os.path.join(fdir, fn)) for fn in ("best_ema.pt", "last_ema.pt"))

        tz = np.load(test_path, allow_pickle=True)
        tl = tz["fp_logits"].astype(np.float32)
        test_logits.append(tl)

        ev = s["final_eval"]
        b_np = f"val_fold{k}_np"
        b_tt = f"val_fold{k}_timstof"
        np_bz, np_cos, np_fus = ev[b_np]["cand_bz"], ev[b_np]["cand_cos"], ev[b_np]["cand_fused"]
        tt_bz, tt_cos, tt_fus = ev[b_tt]["cand_bz"], ev[b_tt]["cand_cos"], ev[b_tt]["cand_fused"]

        np_bz_mrrs.append(np_bz["mrr25"]); np_cos_mrrs.append(np_cos["mrr25"]); np_fus_mrrs.append(np_fus["mrr25"])
        np_bz_h25.append(np_bz["hit25"]); np_bz_h50.append(np_bz["hit50"])
        np_fus_h25.append(np_fus["hit25"]); np_fus_h50.append(np_fus["hit50"])

        tt_bz_mrrs.append(tt_bz["mrr25"]); tt_cos_mrrs.append(tt_cos["mrr25"]); tt_fus_mrrs.append(tt_fus["mrr25"])
        tt_bz_h25.append(tt_bz["hit25"]); tt_bz_h50.append(tt_bz["hit50"])
        tt_fus_h25.append(tt_fus["hit25"]); tt_fus_h50.append(tt_fus["hit50"])

        spec_ms = float(s["latency_rtx5090_test_400mols_spec_ms"])
        cand_ms = float(s["latency_rtx5090_400x5000_cand_bz_ms"])
        spec_ms_list.append(spec_ms); cand_ms_list.append(cand_ms)

        print(
            f"  fold{k} | ep={s['best_epoch']:2d} | enveda_np_in_train={s['n_enveda_np_in_train']:3d} | "
            f"ckpt={ver['size_mb']:.2f}MB | strict_fp16=OK(nan={ver['nan_count']},inf={ver['inf_count']}) | fp32_left={has_fp32} | "
            f"5090_test={spec_ms:.1f}ms"
        )
        print(
            f"    {b_np:18s} | b@z={np_bz['mrr25']:.4f} (H25={np_bz['hit25']:.4f}, H50={np_bz['hit50']:.4f}) | "
            f"COS={np_cos['mrr25']:.4f} (H25={np_cos['hit25']:.4f}, H50={np_cos['hit50']:.4f}) | "
            f"FUSED={np_fus['mrr25']:.4f} (H25={np_fus['hit25']:.4f}, H50={np_fus['hit50']:.4f})"
        )
        print(
            f"    {b_tt:18s} | b@z={tt_bz['mrr25']:.4f} (H25={tt_bz['hit25']:.4f}, H50={tt_bz['hit50']:.4f}) | "
            f"COS={tt_cos['mrr25']:.4f} (H25={tt_cos['hit25']:.4f}, H50={tt_cos['hit50']:.4f}) | "
            f"FUSED={tt_fus['mrr25']:.4f} (H25={tt_fus['hit25']:.4f}, H50={tt_fus['hit50']:.4f})"
        )
        audit["folds"][f"fold{k}"] = {
            "best_epoch": s["best_epoch"],
            "n_enveda_np_in_train": s["n_enveda_np_in_train"],
            "ckpt_mb": ver["size_mb"],
            "has_fp32": has_fp32,
            "strict_fp16_ver": ver,
            "latency_5090_spec_ms": spec_ms,
            "latency_5090_400x5k_bz_ms": cand_ms,
            "val_np": {"bz": np_bz, "cos": np_cos, "fused": np_fus},
            "val_timstof": {"bz": tt_bz, "cos": tt_cos, "fused": tt_fus},
            "test_logit_mean": round(float(tl.mean()), 4),
            "test_logit_std": round(float(tl.std()), 4),
        }

    if len(np_bz_mrrs) == 5:
        print("\n--- 5-Fold Mean OOF ---")
        print(
            f"  val_fold*_np       | b@z={np.mean(np_bz_mrrs):.4f} (H25={np.mean(np_bz_h25):.4f}, H50={np.mean(np_bz_h50):.4f}) | "
            f"COS={np.mean(np_cos_mrrs):.4f} | FUSED={np.mean(np_fus_mrrs):.4f} (H25={np.mean(np_fus_h25):.4f}, H50={np.mean(np_fus_h50):.4f})"
        )
        print(
            f"  val_fold*_timstof  | b@z={np.mean(tt_bz_mrrs):.4f} (H25={np.mean(tt_bz_h25):.4f}, H50={np.mean(tt_bz_h50):.4f}) | "
            f"COS={np.mean(tt_cos_mrrs):.4f} | FUSED={np.mean(tt_fus_mrrs):.4f} (H25={np.mean(tt_fus_h25):.4f}, H50={np.mean(tt_fus_h50):.4f})"
        )

    if len(test_logits) == 5:
        print("\n--- Cross-Fold Test (400 x 10,226) Logit Pearson r (all 10 pairs) ---")
        pair_rs = []
        for i in range(5):
            for j in range(i + 1, 5):
                rij = float(np.corrcoef(test_logits[i].ravel(), test_logits[j].ravel())[0, 1])
                audit["cross_fold_test_r"][f"f{i}_f{j}"] = round(rij, 4)
                pair_rs.append(rij)
                print(f"  r(fold{i}, fold{j}) = {rij:.4f}")
        audit["cross_fold_test_r"]["mean"] = round(float(np.mean(pair_rs)), 4)
        audit["cross_fold_test_r"]["min"] = round(float(np.min(pair_rs)), 4)
        audit["cross_fold_test_r"]["max"] = round(float(np.max(pair_rs)), 4)
        print(
            f"  Mean={np.mean(pair_rs):.4f} | Min={np.min(pair_rs):.4f} | Max={np.max(pair_rs):.4f}"
        )

    if spec_ms_list:
        mean_5090_spec = float(np.mean(spec_ms_list))
        mean_5090_bz = float(np.mean(cand_ms_list))
        # Conservative T4 fp16 scaling: RTX 5090 (~419 TFLOPS bf16, 1792 GB/s) vs T4 (~65 TFLOPS fp16, 320 GB/s) -> ~6x-8x
        t4_1fold_spec_s = (mean_5090_spec * 7.0) / 1000.0
        t4_5fold_spec_s = t4_1fold_spec_s * 5.0
        t4_single_pass_bz_s = (mean_5090_bz * 6.0) / 1000.0
        audit["latency_estimates"] = {
            "rtx5090_1fold_test_400mols_ms": round(mean_5090_spec, 2),
            "rtx5090_400x5k_bz_ms": round(mean_5090_bz, 2),
            "kaggle_t4_est_1fold_test_400mols_s": round(t4_1fold_spec_s, 3),
            "kaggle_t4_est_5fold_test_400mols_s": round(t4_5fold_spec_s, 3),
            "kaggle_t4_est_single_pass_400x5k_bz_s": round(t4_single_pass_bz_s, 3),
        }
        print(
            f"\n--- Latency Estimates (400 test molecules) ---\n"
            f"  RTX 5090 measured : 1-fold encode={mean_5090_spec:.1f}ms | 400x5k b@z={mean_5090_bz:.1f}ms\n"
            f"  Kaggle T4 est (~7x): 1-fold encode={t4_1fold_spec_s:.2f}s | 5-fold encode={t4_5fold_spec_s:.2f}s | "
            f"single-pass 400x5k b@z={t4_single_pass_bz_s:.2f}s"
        )

    du = shutil.disk_usage("/workspace")
    free_gb = du.free / (1024 ** 3)
    audit["workspace_free_gb"] = round(free_gb, 2)
    print(f"\n--- Disk Space ---\n  /workspace free: {free_gb:.1f} GB")
    return audit


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--fold0", action="store_true", default=False)
    p.add_argument("--audit-5fold", action="store_true", default=False)
    p.add_argument("--out-json", type=str, default="")
    args = p.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    res: dict[str, Any] = {}
    if args.fold0:
        res["fold0_h2h"] = run_fold0_h2h(device)
    if args.audit_5fold:
        res["audit_5fold"] = run_5fold_audit()

    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump(res, f, indent=2)
        print(f"\n[saved] {args.out_json}")


if __name__ == "__main__":
    main()
