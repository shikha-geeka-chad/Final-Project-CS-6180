#!/usr/bin/env python3
"""Head-to-head benchmark: UltraMS-10226 vs FPNet + 2-Family Spec2FP-10226 + UltraMS-10226 Logit Blend + 3-Fold Audit."""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from typing import Any

import numpy as np
import polars as pl
import torch

sys.path.insert(0, "/workspace/casmi26/src")
sys.path.insert(0, "/workspace/casmi26/src/models")

from fp_10226_spec import FP_SELECTED_BITS, unpack_fp_10226_torch
from train_ultrams_10226 import (
    BENCH_DIR,
    FP10226_CAND_PATH,
    VAL_CANDS_PATH,
    _compute_pool_metrics_10226,
    build_fold0_cand_cache_10226,
)

PANEL_LOGITS_PATH = "/workspace/casmi26/external/extlib_mega/meta_10226/panel_logits.npz"
ULTRAMS_DIR = "/workspace/casmi26/checkpoints/ultrams_10226"
SPEC2FP_DIR = "/workspace/casmi26/checkpoints/spec2fp_10226"


def score_logits_on_split(
    bname: str,
    mol_ids: list[str],
    logits_np: np.ndarray,
    val_cache: dict[str, Any],
    device: torch.device,
) -> tuple[dict[str, np.ndarray], dict[Any, pl.DataFrame], dict[str, str]]:
    """Compute exact b @ z scores for all candidates of split `bname`."""
    gt = pl.read_parquet(os.path.join(BENCH_DIR, f"{bname}_gt.parquet"))
    modes_by_mol = dict(zip(gt["molecule_id"].to_list(), gt["mode_group"].to_list()))
    vc_df = pl.read_parquet(
        VAL_CANDS_PATH,
        columns=["val_name", "molecule_id", "cand_idx", "canon_ik14", "same_formula", "is_true"],
    ).filter(pl.col("val_name") == bname)
    by_mol = vc_df.partition_by("molecule_id", as_dict=True, maintain_order=True)

    cand_fp = val_cache["fp_packed"]
    cidx_to_row = val_cache["cidx_to_row"]
    z_t = torch.from_numpy(np.asarray(logits_np, dtype=np.float32)).to(device)

    scores_bz: dict[str, np.ndarray] = {}
    for mi, mid in enumerate(mol_ids):
        mdf = by_mol.get((mid,))
        if mdf is None or len(mdf) == 0:
            continue
        c_cidxs = mdf["cand_idx"].to_numpy().astype(np.int64)
        row_ids = np.array([cidx_to_row[int(c)] for c in c_cidxs], dtype=np.int64)
        fp_t = unpack_fp_10226_torch(torch.from_numpy(cand_fp[row_ids]).to(device))
        scores_bz[mid] = (fp_t @ z_t[mi]).cpu().numpy().astype(np.float64)

    return scores_bz, by_mol, modes_by_mol


def align_npz_to_gt(npz_path: str, gt_mol_ids: list[str]) -> tuple[np.ndarray, np.ndarray | None]:
    z = np.load(npz_path, allow_pickle=True)
    mids = [str(x) for x in z["molecule_ids"].tolist()]
    idx_map = {m: i for i, m in enumerate(mids)}
    order = np.array([idx_map[m] for m in gt_mol_ids], dtype=np.int64)
    logits = z["fp_logits"][order].astype(np.float32)
    q_spec = z["q_spec"][order].astype(np.float32) if "q_spec" in z else None
    return logits, q_spec


def format_row(name: str, m: dict[str, Any]) -> str:
    ms = m["modes"]
    p_m = ms.get("pos_only", {}).get("mrr25", 0.0)
    n_m = ms.get("neg_only", {}).get("mrr25", 0.0)
    d_m = ms.get("dual_mode", {}).get("mrr25", 0.0)
    return (
        f"{name:34s} | MRR25={m['mrr25']:.4f} | H1={m['hit1']:.4f} H5={m['hit5']:.4f} "
        f"H25={m['hit25']:.4f} H50={m['hit50']:.4f} H100={m['hit100']:.4f} | "
        f"pos={p_m:.4f} neg={n_m:.4f} dual={d_m:.4f}"
    )


def run_fold0_benchmark(device: torch.device) -> dict[str, Any]:
    val_cache = build_fold0_cand_cache_10226()
    out: dict[str, Any] = {}

    # 1. val_enveda_np head-to-head vs FPNet (ab & fold0)
    gt_enp = pl.read_parquet(os.path.join(BENCH_DIR, "val_enveda_np_gt.parquet"))
    enp_mids = gt_enp["molecule_id"].to_list()
    enp_iks = gt_enp["canon_ik14"].to_list()

    panel = np.load(PANEL_LOGITS_PATH, allow_pickle=True)
    p_keys = [str(x) for x in panel["keys"].tolist()]
    ik_to_pi = {k: i for i, k in enumerate(p_keys)}
    p_order = np.array([ik_to_pi[ik] for ik in enp_iks], dtype=np.int64)
    fpnet_ab_z = panel["ab"][p_order].astype(np.float32)
    fpnet_f0_z = panel["fold0"][p_order].astype(np.float32)

    ums_enp_path = os.path.join(ULTRAMS_DIR, "fold0", "oof_preds_val_enveda_np.npz")
    ums_enp_z, _ = align_npz_to_gt(ums_enp_path, enp_mids)

    print("\n" + "=" * 120)
    print("HEAD-TO-HEAD ON val_enveda_np (n=250, STRICTLY HELD-OUT, ±10 ppm, exact b @ z)")
    print("=" * 120)

    enp_results: dict[str, Any] = {}
    for label, Z in [
        ("FPNet ab_full (all-fold)", fpnet_ab_z),
        ("FPNet fold0_full (fold-safe)", fpnet_f0_z),
        ("UltraMS-10226 fold0 (b @ z)", ums_enp_z),
        ("0.50*FPNet_f0 + 0.50*UltraMS_f0", 0.50 * fpnet_f0_z + 0.50 * ums_enp_z),
        ("0.60*FPNet_f0 + 0.40*UltraMS_f0", 0.60 * fpnet_f0_z + 0.40 * ums_enp_z),
        ("0.40*FPNet_f0 + 0.60*UltraMS_f0", 0.40 * fpnet_f0_z + 0.60 * ums_enp_z),
    ]:
        sc, by_mol, modes_by_mol = score_logits_on_split("val_enveda_np", enp_mids, Z, val_cache, device)
        m_ppm = _compute_pool_metrics_10226(by_mol, enp_mids, modes_by_mol, sc, same_formula_only=False, min_cands=1)
        m_sf = _compute_pool_metrics_10226(by_mol, enp_mids, modes_by_mol, sc, same_formula_only=True, min_cands=1)
        m_iso = _compute_pool_metrics_10226(by_mol, enp_mids, modes_by_mol, sc, same_formula_only=True, min_cands=2)
        print(format_row(label, m_ppm))
        enp_results[label] = {"ppm10": m_ppm, "sf_all": m_sf, "sf_iso": m_iso}

    # Logit scale & correlation check
    r_f0 = float(np.corrcoef(fpnet_f0_z.ravel(), ums_enp_z.ravel())[0, 1])
    print(
        f"\n[stats] val_enveda_np logits: UltraMS std={ums_enp_z.std():.3f} (mean={ums_enp_z.mean():.3f}) | "
        f"FPNet_f0 std={fpnet_f0_z.std():.3f} (mean={fpnet_f0_z.mean():.3f}) | Pearson r(UltraMS, FPNet_f0)={r_f0:.4f}"
    )
    out["val_enveda_np_vs_fpnet"] = enp_results

    # 2. Check if Spec2FP-10226 Fold 0 OOFs exist -> 2-family single-pass logit blend!
    s2f_f0_dir = os.path.join(SPEC2FP_DIR, "fold0")
    s2f_enp_path = os.path.join(s2f_f0_dir, "oof_preds_val_enveda_np.npz")
    if os.path.exists(s2f_enp_path):
        print("\n" + "=" * 120)
        print("2-FAMILY SINGLE-PASS 10,226-BIT LOGIT ENSEMBLE: b @ (w_s * z_spec2fp + w_u * z_ultrams)")
        print("=" * 120)
        blend_out: dict[str, Any] = {}
        for bname in ["val_enveda_np", "val_fold0_np", "val_fold0_timstof"]:
            s2f_p = os.path.join(s2f_f0_dir, f"oof_preds_{bname}.npz")
            ums_p = os.path.join(ULTRAMS_DIR, "fold0", f"oof_preds_{bname}.npz")
            if not (os.path.exists(s2f_p) and os.path.exists(ums_p)):
                continue
            gt_b = pl.read_parquet(os.path.join(BENCH_DIR, f"{bname}_gt.parquet"))
            mids_b = gt_b["molecule_id"].to_list()
            z_s, _ = align_npz_to_gt(s2f_p, mids_b)
            z_u, _ = align_npz_to_gt(ums_p, mids_b)
            r_su = float(np.corrcoef(z_s.ravel(), z_u.ravel())[0, 1])
            print(f"\n--- {bname} (n={len(mids_b)}, Spec2FP std={z_s.std():.3f}, UltraMS std={z_u.std():.3f}, r={r_su:.4f}) ---")
            b_res: dict[str, Any] = {"pearson_r": round(r_su, 4), "weights": {}}
            for ws in [1.0, 0.70, 0.60, 0.55, 0.50, 0.45, 0.40, 0.30, 0.0]:
                wu = round(1.0 - ws, 2)
                z_ens = ws * z_s + wu * z_u
                sc, by_mol, modes_by_mol = score_logits_on_split(bname, mids_b, z_ens, val_cache, device)
                m_ppm = _compute_pool_metrics_10226(by_mol, mids_b, modes_by_mol, sc, same_formula_only=False, min_cands=1)
                tag = f"w_s={ws:.2f}, w_u={wu:.2f}"
                print(format_row(tag, m_ppm))
                b_res["weights"][tag] = m_ppm
            blend_out[bname] = b_res
        out["two_family_blend"] = blend_out
    else:
        print(f"\n[info] Spec2FP-10226 fold0 OOF not found yet at {s2f_enp_path} (skipping 2-family blend for now).")

    return out


def run_3fold_audit() -> dict[str, Any]:
    print("\n" + "=" * 120)
    print("3-FOLD ULTRAMS-10226 COMPLETE OOF & CHECKPOINT AUDIT")
    print("=" * 120)
    audit: dict[str, Any] = {"folds": {}}
    test_logits: list[np.ndarray] = []

    for k in [0, 1, 2]:
        fdir = os.path.join(ULTRAMS_DIR, f"fold{k}")
        sum_path = os.path.join(fdir, "final_summary.json")
        fp16_path = os.path.join(fdir, "best_ema_fp16.pt")
        test_path = os.path.join(fdir, "test_preds.npz")
        if not os.path.exists(sum_path):
            print(f"  fold{k}: MISSING {sum_path}")
            continue

        s = json.load(open(sum_path))
        size_mb = os.path.getsize(fp16_path) / 1e6 if os.path.exists(fp16_path) else -1.0
        has_fp32 = any(os.path.exists(os.path.join(fdir, fn)) for fn in ("best_ema.pt", "last_ema.pt"))

        ck = torch.load(fp16_path, map_location="cpu", weights_only=True)
        n_bad = sum(
            1 for v in ck["state_dict"].values()
            if v.is_floating_point() and (not torch.isfinite(v).all())
        )

        tz = np.load(test_path, allow_pickle=True)
        tl = tz["fp_logits"].astype(np.float32)
        test_logits.append(tl)

        ev = s["final_eval"]
        b_np = f"val_fold{k}_np"
        b_tt = f"val_fold{k}_timstof"
        np_bz, np_cos, np_fus = ev[b_np]["cand_bz"], ev[b_np]["cand_cos"], ev[b_np]["cand_fused"]
        tt_bz, tt_cos, tt_fus = ev[b_tt]["cand_bz"], ev[b_tt]["cand_cos"], ev[b_tt]["cand_fused"]

        print(
            f"  fold{k} (ep={s['best_epoch']:2d}, {size_mb:.2f}MB, fp32_left={has_fp32}, nonfinite={n_bad}, test_ms={s['latency_test_400mols_spec_ms']:.1f}ms):"
        )
        print(
            f"    {b_np:18s}: b@z={np_bz['mrr25']:.4f}(H25={np_bz['hit25']:.4f},H50={np_bz['hit50']:.4f}) | "
            f"COS={np_cos['mrr25']:.4f}(H25={np_cos['hit25']:.4f}) | "
            f"FUSED={np_fus['mrr25']:.4f}(H25={np_fus['hit25']:.4f},H50={np_fus['hit50']:.4f})"
        )
        print(
            f"    {b_tt:18s}: b@z={tt_bz['mrr25']:.4f}(H25={tt_bz['hit25']:.4f},H50={tt_bz['hit50']:.4f}) | "
            f"COS={tt_cos['mrr25']:.4f}(H25={tt_cos['hit25']:.4f}) | "
            f"FUSED={tt_fus['mrr25']:.4f}(H25={tt_fus['hit25']:.4f},H50={tt_fus['hit50']:.4f})"
        )
        audit["folds"][f"fold{k}"] = {
            "best_epoch": s["best_epoch"],
            "ckpt_mb": round(size_mb, 2),
            "has_fp32": has_fp32,
            "nonfinite": n_bad,
            "test_ms_5090": s["latency_test_400mols_spec_ms"],
            "test_logit_mean": round(float(tl.mean()), 4),
            "test_logit_std": round(float(tl.std()), 4),
        }

    if len(test_logits) == 3:
        r01 = float(np.corrcoef(test_logits[0].ravel(), test_logits[1].ravel())[0, 1])
        r02 = float(np.corrcoef(test_logits[0].ravel(), test_logits[2].ravel())[0, 1])
        r12 = float(np.corrcoef(test_logits[1].ravel(), test_logits[2].ravel())[0, 1])
        print(
            f"\n  Cross-fold test (400x10226) logit Pearson r: "
            f"r(f0,f1)={r01:.4f}, r(f0,f2)={r02:.4f}, r(f1,f2)={r12:.4f} (mean={np.mean([r01,r02,r12]):.4f})"
        )
        audit["cross_fold_test_r"] = {
            "r01": round(r01, 4),
            "r02": round(r02, 4),
            "r12": round(r12, 4),
            "mean": round(float(np.mean([r01, r02, r12])), 4),
        }
    return audit


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--fold0", action="store_true", default=True)
    p.add_argument("--audit-3fold", action="store_true", default=False)
    p.add_argument("--out-json", type=str, default="")
    args = p.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    res: dict[str, Any] = {}
    if args.fold0:
        res["fold0_bench"] = run_fold0_benchmark(device)
    if args.audit_3fold:
        res["audit_3fold"] = run_3fold_audit()

    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump(res, f, indent=2)
        print(f"\n[saved] {args.out_json}")


if __name__ == "__main__":
    main()
