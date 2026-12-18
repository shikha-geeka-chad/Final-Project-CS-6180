#!/usr/bin/env python3
"""Comprehensive Head-to-Head Benchmark: Spec2FP-10226 v2 (+ExtLib-Mega-Clean) vs v1 vs FPNet fold0_full.

Evaluates on:
  - val_enveda_np (n=250, full ±10 ppm 21,497 candidates) — also verified with Official RDKit 2026.03.3 cv_eval.py
  - val_fold0_np (n=1,000)
  - val_fold0_timstof (n=500)

Breakdowns:
  - Raw b@z, Calibrated b@(z+c) (sweep + leak-free c* from val_fold0_np), COS, FUSED (raw & cal)
  - Modes: pos_only / neg_only / dual_mode
  - Mass buckets: <300 / 300-500 / 500-750 / >750 Da
  - Large pools: >300 candidates (vs <=300)
  - Ensembles: v2 + FPNet_fold0 vs v1 + FPNet_fold0, v2 + v1 blend, v2 + v1 + FPNet_fold0 3-way
"""

from __future__ import annotations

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

from cv_eval import evaluate_reranker_scores, load_val_gt
from fp_10226_spec import unpack_fp_10226_torch
from train_spec2fp_10226 import (
    BENCH_DIR,
    CAND_FP10226_PATH,
    PANEL_LOGITS_PATH,
    VAL_BENCHMARKS,
    VAL_CANDS_PATH,
    _zscore_np,
)

V1_DIR = "/workspace/casmi26/checkpoints/spec2fp_10226/fold0"
V2_DIR = "/workspace/casmi26/checkpoints/spec2fp_10226_v2/fold0"
OUT_JSON = os.path.join(V2_DIR, "h2h_benchmark_full.json")
OFFSETS = [0.0, 0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 1.75, 2.00]


def mass_bucket(m: float) -> str:
    if m < 300.0:
        return "<300"
    if m < 500.0:
        return "300-500"
    if m < 750.0:
        return "500-750"
    return ">750"


def compute_detailed_metrics(
    by_mol: dict[Any, pl.DataFrame],
    mol_ids: list[str],
    modes_by_mol: dict[str, str],
    mass_by_mol: dict[str, float],
    scores_map: dict[str, np.ndarray],
    max_rank: int = 25,
) -> dict[str, Any]:
    """Compute overall, mode, mass-bucket, and large-pool (>300 cands) metrics."""
    records: list[dict[str, Any]] = []
    for mid in mol_ids:
        mdf = by_mol.get((mid,))
        sc = scores_map.get(mid)
        if mdf is None or sc is None or len(mdf) == 0:
            continue
        is_true = mdf["is_true"].to_numpy().astype(bool)
        sc_use = np.where(np.isfinite(sc), np.asarray(sc, dtype=np.float64), -1e30)
        n_c = len(sc_use)
        if not np.any(is_true):
            rr = h1 = h5 = h25 = h50 = h100 = 0.0
        else:
            ti = int(np.where(is_true)[0][0])
            ts = sc_use[ti]
            rank = 1 + int(np.sum(sc_use > ts)) + int(np.sum((sc_use == ts) & (~is_true)))
            rr = 1.0 / rank if rank <= max_rank else 0.0
            h1 = 1.0 if rank == 1 else 0.0
            h5 = 1.0 if rank <= 5 else 0.0
            h25 = 1.0 if rank <= 25 else 0.0
            h50 = 1.0 if rank <= 50 else 0.0
            h100 = 1.0 if rank <= 100 else 0.0
        records.append({
            "rr": rr, "h1": h1, "h5": h5, "h25": h25, "h50": h50, "h100": h100,
            "n_c": n_c,
            "mode": modes_by_mol.get(mid, "unknown"),
            "mb": mass_bucket(mass_by_mol[mid]),
            "large": ">300" if n_c > 300 else "<=300",
        })

    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        if not sub:
            return {"n": 0, "mrr25": 0.0, "hit1": 0.0, "hit5": 0.0, "hit25": 0.0, "hit50": 0.0, "hit100": 0.0}
        return {
            "n": len(sub),
            "avg_cands": round(float(np.mean([r["n_c"] for r in sub])), 1),
            "mrr25": round(float(np.mean([r["rr"] for r in sub])), 4),
            "hit1": round(float(np.mean([r["h1"] for r in sub])), 4),
            "hit5": round(float(np.mean([r["h5"] for r in sub])), 4),
            "hit25": round(float(np.mean([r["h25"] for r in sub])), 4),
            "hit50": round(float(np.mean([r["h50"] for r in sub])), 4),
            "hit100": round(float(np.mean([r["h100"] for r in sub])), 4),
        }

    out = _agg(records)
    out["modes"] = {m: _agg([r for r in records if r["mode"] == m]) for m in ("pos_only", "neg_only", "dual_mode")}
    out["mass_buckets"] = {b: _agg([r for r in records if r["mb"] == b]) for b in ("<300", "300-500", "500-750", ">750")}
    out["pool_size"] = {p: _agg([r for r in records if r["large"] == p]) for p in ("<=300", ">300")}
    return out


def align_npz(npz_path: str, gt_mol_ids: list[str]) -> tuple[np.ndarray, np.ndarray]:
    z = np.load(npz_path, allow_pickle=True)
    mids = [str(x) for x in z["molecule_ids"].tolist()]
    idx_map = {m: i for i, m in enumerate(mids)}
    order = np.array([idx_map[m] for m in gt_mol_ids], dtype=np.int64)
    return z["fp_logits"][order].astype(np.float32), z["q_spec"][order].astype(np.float32)


def load_cand_cos_map(parquet_path: str, by_mol: dict[Any, pl.DataFrame], mol_ids: list[str]) -> dict[str, np.ndarray]:
    """Load saved per-candidate COS scores aligned to val_candidates order."""
    df = pl.read_parquet(parquet_path, columns=["molecule_id", "canon_ik14", "score_cos"])
    p_by = df.partition_by("molecule_id", as_dict=True, maintain_order=True)
    out: dict[str, np.ndarray] = {}
    for mid in mol_ids:
        mdf = by_mol[(mid,)]
        pdf = p_by[(mid,)]
        # Verify exact alignment (both saved from the same by_mol order)
        if pdf["canon_ik14"].to_list() == mdf["canon_ik14"].to_list():
            out[mid] = pdf["score_cos"].to_numpy().astype(np.float64)
        else:
            ik2s = dict(zip(pdf["canon_ik14"].to_list(), pdf["score_cos"].to_list()))
            out[mid] = np.array([ik2s.get(ik, -1e9) for ik in mdf["canon_ik14"].to_list()], dtype=np.float64)
    return out


def score_bz_and_bsum(
    mol_ids: list[str],
    logits_np: np.ndarray,
    by_mol: dict[Any, pl.DataFrame],
    cidx_to_local: dict[int, int],
    fp_sub: np.ndarray,
    device: torch.device,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    z_t = torch.from_numpy(np.asarray(logits_np, dtype=np.float32)).to(device)
    bz_map: dict[str, np.ndarray] = {}
    bsum_map: dict[str, np.ndarray] = {}
    for mi, mid in enumerate(mol_ids):
        mdf = by_mol[(mid,)]
        lids = np.array([cidx_to_local[int(ci)] for ci in mdf["cand_idx"].to_list()], dtype=np.int64)
        c_fp = unpack_fp_10226_torch(torch.from_numpy(fp_sub[lids]).to(device))
        bz_map[mid] = (c_fp @ z_t[mi]).cpu().numpy().astype(np.float64)
        bsum_map[mid] = c_fp.sum(dim=1).cpu().numpy().astype(np.float64)
    return bz_map, bsum_map


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    vc_all = pl.read_parquet(
        VAL_CANDS_PATH,
        columns=["val_name", "molecule_id", "cand_idx", "canon_ik14", "same_formula", "is_true"],
    )
    cand_fp_all = np.load(CAND_FP10226_PATH, mmap_mode="r")
    panel = np.load(PANEL_LOGITS_PATH, allow_pickle=True)
    panel_ik2i = {str(k): i for i, k in enumerate(panel["keys"].tolist())}

    # Prepare split caches
    splits: dict[str, dict[str, Any]] = {}
    for bname in VAL_BENCHMARKS:
        gt = load_val_gt(bname)
        mol_ids = gt["molecule_id"].to_list()
        canon_iks = gt["canon_ik14"].to_list()
        modes_by_mol = dict(zip(mol_ids, gt["mode_group"].to_list()))
        mass_by_mol = dict(zip(mol_ids, gt["exact_mass"].to_numpy().astype(np.float64).tolist()))
        vc = vc_all.filter(pl.col("val_name") == bname)
        by_mol = vc.partition_by("molecule_id", as_dict=True, maintain_order=True)
        u_cidx = np.array(sorted(vc["cand_idx"].unique().to_list()), dtype=np.int64)
        cidx_to_local = {int(ci): i for i, ci in enumerate(u_cidx.tolist())}
        fp_sub = np.ascontiguousarray(cand_fp_all[u_cidx])

        z_v1, _ = align_npz(os.path.join(V1_DIR, f"oof_preds_{bname}.npz"), mol_ids)
        z_v2, _ = align_npz(os.path.join(V2_DIR, f"oof_preds_{bname}.npz"), mol_ids)
        cos_v1 = load_cand_cos_map(os.path.join(V1_DIR, f"oof_cand_scores_{bname}.parquet"), by_mol, mol_ids)
        cos_v2 = load_cand_cos_map(os.path.join(V2_DIR, f"oof_cand_scores_{bname}.parquet"), by_mol, mol_ids)

        bz_v1, bsum = score_bz_and_bsum(mol_ids, z_v1, by_mol, cidx_to_local, fp_sub, device)
        bz_v2, _ = score_bz_and_bsum(mol_ids, z_v2, by_mol, cidx_to_local, fp_sub, device)

        sp = {
            "mol_ids": mol_ids,
            "canon_iks": canon_iks,
            "modes_by_mol": modes_by_mol,
            "mass_by_mol": mass_by_mol,
            "by_mol": by_mol,
            "cidx_to_local": cidx_to_local,
            "fp_sub": fp_sub,
            "z_v1": z_v1,
            "z_v2": z_v2,
            "cos_v1": cos_v1,
            "cos_v2": cos_v2,
            "bz_v1": bz_v1,
            "bz_v2": bz_v2,
            "bsum": bsum,
        }
        if bname == "val_enveda_np":
            p_ord = np.array([panel_ik2i[ik] for ik in canon_iks], dtype=np.int64)
            z_fpnet_f0 = panel["fold0"][p_ord].astype(np.float32)
            z_fpnet_ab = panel["ab"][p_ord].astype(np.float32)
            bz_fpnet_f0, _ = score_bz_and_bsum(mol_ids, z_fpnet_f0, by_mol, cidx_to_local, fp_sub, device)
            bz_fpnet_ab, _ = score_bz_and_bsum(mol_ids, z_fpnet_ab, by_mol, cidx_to_local, fp_sub, device)
            sp["z_fpnet_f0"] = z_fpnet_f0
            sp["z_fpnet_ab"] = z_fpnet_ab
            sp["bz_fpnet_f0"] = bz_fpnet_f0
            sp["bz_fpnet_ab"] = bz_fpnet_ab
        splits[bname] = sp

    results: dict[str, Any] = {"benchmarks": {}, "ensembles": {}, "correlations": {}}

    # 1. Select leak-free c* for v1 and v2 on val_fold0_np (n=1,000)
    sp_f0 = splits["val_fold0_np"]
    c_star: dict[str, float] = {}
    for mkey, bz_key in [("v1", "bz_v1"), ("v2", "bz_v2")]:
        best_c, best_mrr = 0.0, -1.0
        for c in OFFSETS:
            smap = {mid: sp_f0[bz_key][mid] + c * sp_f0["bsum"][mid] for mid in sp_f0["mol_ids"]}
            m = compute_detailed_metrics(sp_f0["by_mol"], sp_f0["mol_ids"], sp_f0["modes_by_mol"], sp_f0["mass_by_mol"], smap)
            if m["mrr25"] > best_mrr:
                best_mrr = m["mrr25"]
                best_c = c
        c_star[mkey] = best_c
    results["c_star_selected_on_val_fold0_np"] = c_star
    print(f"[cal] Leak-free c* (selected on val_fold0_np n=1000): v1={c_star['v1']:.2f}, v2={c_star['v2']:.2f}", flush=True)

    # 2. Evaluate all models across all 3 benchmarks
    for bname in VAL_BENCHMARKS:
        sp = splits[bname]
        mol_ids = sp["mol_ids"]
        by_mol = sp["by_mol"]
        modes = sp["modes_by_mol"]
        masses = sp["mass_by_mol"]
        bsum = sp["bsum"]

        def _eval(smap: dict[str, np.ndarray]) -> dict[str, Any]:
            return compute_detailed_metrics(by_mol, mol_ids, modes, masses, smap)

        b_out: dict[str, Any] = {}
        for mkey, bz_k, cos_k in [("v1", "bz_v1", "cos_v1"), ("v2", "bz_v2", "cos_v2")]:
            bz_raw = sp[bz_k]
            cos_m = sp[cos_k]
            c_s = c_star[mkey]
            bz_cstar = {mid: bz_raw[mid] + c_s * bsum[mid] for mid in mol_ids}
            bz_c150 = {mid: bz_raw[mid] + 1.50 * bsum[mid] for mid in mol_ids}
            fused_raw = {mid: 0.65 * _zscore_np(bz_raw[mid]) + 0.35 * _zscore_np(cos_m[mid]) for mid in mol_ids}
            fused_cal = {mid: 0.65 * _zscore_np(bz_cstar[mid]) + 0.35 * _zscore_np(cos_m[mid]) for mid in mol_ids}

            sweep = {}
            for c in OFFSETS:
                sc = {mid: bz_raw[mid] + c * bsum[mid] for mid in mol_ids}
                sweep[f"{c:.2f}"] = _eval(sc)["mrr25"]

            b_out[mkey] = {
                "bz_raw": _eval(bz_raw),
                "bz_cstar": _eval(bz_cstar),
                "bz_c150": _eval(bz_c150),
                "cos": _eval(cos_m),
                "fused_raw": _eval(fused_raw),
                "fused_cal": _eval(fused_cal),
                "c_sweep_mrr25": sweep,
            }

        if bname == "val_enveda_np":
            b_out["fpnet_fold0"] = {"bz_raw": _eval(sp["bz_fpnet_f0"])}
            b_out["fpnet_ab_ref"] = {"bz_raw": _eval(sp["bz_fpnet_ab"])}

        # v2 + v1 blend on ALL 3 benchmarks
        z1 = sp["z_v1"] + c_star["v1"]
        z2 = sp["z_v2"] + c_star["v2"]
        z1_n = z1 / (z1.std() + 1e-8)
        z2_n = z2 / (z2.std() + 1e-8)
        blend_out: dict[str, Any] = {}
        for w2 in [0.3, 0.5, 0.6, 0.7]:
            w1 = round(1.0 - w2, 2)
            # Raw logit blend (single-pass compatible)
            bz_bl_raw, _ = score_bz_and_bsum(mol_ids, w2 * sp["z_v2"] + w1 * sp["z_v1"], by_mol, sp["cidx_to_local"], sp["fp_sub"], device)
            # Calibrated logit blend (single-pass compatible!)
            bz_bl_cal, _ = score_bz_and_bsum(mol_ids, w2 * z2_n + w1 * z1_n, by_mol, sp["cidx_to_local"], sp["fp_sub"], device)
            # Fused blend
            cos_bl = {mid: w2 * sp["cos_v2"][mid] + w1 * sp["cos_v1"][mid] for mid in mol_ids}
            fus_bl = {mid: 0.65 * _zscore_np(bz_bl_cal[mid]) + 0.35 * _zscore_np(cos_bl[mid]) for mid in mol_ids}
            blend_out[f"w2={w2:.1f}_w1={w1:.1f}"] = {
                "bz_raw": _eval(bz_bl_raw),
                "bz_cal_gstd": _eval(bz_bl_cal),
                "fused_cal": _eval(fus_bl),
            }
        b_out["blend_v2_v1"] = blend_out
        results["benchmarks"][bname] = b_out

    # 3. Ensembles with FPNet fold0_full on val_enveda_np + Official RDKit 2026.03.3 verification
    sp_e = splits["val_enveda_np"]
    mol_ids_e = sp_e["mol_ids"]
    z_f = sp_e["z_fpnet_f0"]
    z_f_n = z_f / (z_f.std() + 1e-8)
    z_v1_cal = sp_e["z_v1"] + c_star["v1"]
    z_v2_cal = sp_e["z_v2"] + c_star["v2"]
    z_v1_n = z_v1_cal / (z_v1_cal.std() + 1e-8)
    z_v2_n = z_v2_cal / (z_v2_cal.std() + 1e-8)
    z_v1_raw_n = sp_e["z_v1"] / (sp_e["z_v1"].std() + 1e-8)
    z_v2_raw_n = sp_e["z_v2"] / (sp_e["z_v2"].std() + 1e-8)

    canon_cache: dict[str, tuple[str | None, str | None]] = {}

    def _eval_enveda_rdkit(Z: np.ndarray) -> dict[str, Any]:
        smap, _ = score_bz_and_bsum(mol_ids_e, Z, sp_e["by_mol"], sp_e["cidx_to_local"], sp_e["fp_sub"], device)
        det = compute_detailed_metrics(sp_e["by_mol"], mol_ids_e, sp_e["modes_by_mol"], sp_e["mass_by_mol"], smap)
        rd = evaluate_reranker_scores("val_enveda_np", smap, max_rank=25, verify_with_rdkit=True, canon_cache=canon_cache)
        det["rdkit_mrr25"] = round(float(rd["mrr_at_25"]), 4)
        det["rdkit_diff"] = round(abs(float(rd["mrr_at_25"]) - det["mrr25"]), 6)
        return det

    ens_out: dict[str, Any] = {}
    # Verify individual models with Official RDKit 2026.03.3 too
    ens_out["single_fpnet_f0"] = _eval_enveda_rdkit(z_f)
    ens_out["single_v1_raw"] = _eval_enveda_rdkit(sp_e["z_v1"])
    ens_out["single_v1_cstar"] = _eval_enveda_rdkit(z_v1_cal)
    ens_out["single_v2_raw"] = _eval_enveda_rdkit(sp_e["z_v2"])
    ens_out["single_v2_cstar"] = _eval_enveda_rdkit(z_v2_cal)

    for ws in [0.4, 0.5, 0.6, 0.7]:
        wf = round(1.0 - ws, 2)
        ens_out[f"v1_raw_gstd_{ws:.1f}_fpnet_{wf:.1f}"] = _eval_enveda_rdkit(ws * z_v1_raw_n + wf * z_f_n)
        ens_out[f"v2_raw_gstd_{ws:.1f}_fpnet_{wf:.1f}"] = _eval_enveda_rdkit(ws * z_v2_raw_n + wf * z_f_n)
        ens_out[f"v1_cal_gstd_{ws:.1f}_fpnet_{wf:.1f}"] = _eval_enveda_rdkit(ws * z_v1_n + wf * z_f_n)
        ens_out[f"v2_cal_gstd_{ws:.1f}_fpnet_{wf:.1f}"] = _eval_enveda_rdkit(ws * z_v2_n + wf * z_f_n)

    # 3-way: v2 + v1 + FPNet fold0
    for w2, w1, wf in [(0.40, 0.20, 0.40), (0.35, 0.25, 0.40), (0.45, 0.25, 0.30), (0.50, 0.20, 0.30)]:
        ens_out[f"3way_cal_v2_{w2:.2f}_v1_{w1:.2f}_fpnet_{wf:.2f}"] = _eval_enveda_rdkit(
            w2 * z_v2_n + w1 * z_v1_n + wf * z_f_n
        )
    results["ensembles"]["val_enveda_np_rdkit"] = ens_out

    # 4. Logit correlations (val_enveda_np & test.parquet)
    t_v1 = np.load(os.path.join(V1_DIR, "test_preds.npz"), allow_pickle=True)["fp_logits"].astype(np.float32)
    t_v2 = np.load(os.path.join(V2_DIR, "test_preds.npz"), allow_pickle=True)["fp_logits"].astype(np.float32)
    results["correlations"] = {
        "val_enveda_np_r_v2_v1": round(float(np.corrcoef(sp_e["z_v2"].ravel(), sp_e["z_v1"].ravel())[0, 1]), 4),
        "val_enveda_np_r_v2_fpnet_f0": round(float(np.corrcoef(sp_e["z_v2"].ravel(), z_f.ravel())[0, 1]), 4),
        "val_enveda_np_r_v1_fpnet_f0": round(float(np.corrcoef(sp_e["z_v1"].ravel(), z_f.ravel())[0, 1]), 4),
        "test400_r_v2_v1": round(float(np.corrcoef(t_v2.ravel(), t_v1.ravel())[0, 1]), 4),
        "v1_enveda_logit_mean": round(float(sp_e["z_v1"].mean()), 4),
        "v1_enveda_logit_std": round(float(sp_e["z_v1"].std()), 4),
        "v2_enveda_logit_mean": round(float(sp_e["z_v2"].mean()), 4),
        "v2_enveda_logit_std": round(float(sp_e["z_v2"].std()), 4),
    }

    with open(OUT_JSON, "w") as f:
        json.dump(results, f, indent=2)

    # Pretty-print concise summary table
    print("\n" + "=" * 125)
    print("FULL HEAD-TO-HEAD SUMMARY: Spec2FP-10226 v2 (+ExtLib-Mega-Clean) vs v1 vs FPNet fold0_full")
    print("=" * 125)
    for bname in VAL_BENCHMARKS:
        b = results["benchmarks"][bname]
        print(f"\n>>> {bname} <<<")
        for label, rec in [
            ("v1 raw b@z", b["v1"]["bz_raw"]),
            (f"v1 cal z+{c_star['v1']:.2f}", b["v1"]["bz_cstar"]),
            ("v1 COS", b["v1"]["cos"]),
            ("v1 FUSED(cal)", b["v1"]["fused_cal"]),
            ("v2 raw b@z", b["v2"]["bz_raw"]),
            (f"v2 cal z+{c_star['v2']:.2f}", b["v2"]["bz_cstar"]),
            ("v2 COS", b["v2"]["cos"]),
            ("v2 FUSED(cal)", b["v2"]["fused_cal"]),
            ("v2+v1 (0.6/0.4) cal", b["blend_v2_v1"]["w2=0.6_w1=0.4"]["bz_cal_gstd"]),
            ("v2+v1 (0.6/0.4) FUSED", b["blend_v2_v1"]["w2=0.6_w1=0.4"]["fused_cal"]),
        ]:
            ms = rec["modes"]
            mb = rec["mass_buckets"]
            lp = rec["pool_size"][">300"]
            print(
                f"  {label:24s} | MRR25={rec['mrr25']:.4f} H1={rec['hit1']:.4f} H25={rec['hit25']:.4f} H50={rec['hit50']:.4f} | "
                f"pos={ms['pos_only']['mrr25']:.4f} neg={ms['neg_only']['mrr25']:.4f} dual={ms['dual_mode']['mrr25']:.4f} | "
                f"<300={mb['<300']['mrr25']:.4f} 3-5={mb['300-500']['mrr25']:.4f} 5-7.5={mb['500-750']['mrr25']:.4f} >750={mb['>750']['mrr25']:.4f} | "
                f">300c={lp['mrr25']:.4f}"
            )
        if bname == "val_enveda_np":
            rec = b["fpnet_fold0"]["bz_raw"]
            ms, mb, lp = rec["modes"], rec["mass_buckets"], rec["pool_size"][">300"]
            print(
                f"  {'FPNet fold0_full':24s} | MRR25={rec['mrr25']:.4f} H1={rec['hit1']:.4f} H25={rec['hit25']:.4f} H50={rec['hit50']:.4f} | "
                f"pos={ms['pos_only']['mrr25']:.4f} neg={ms['neg_only']['mrr25']:.4f} dual={ms['dual_mode']['mrr25']:.4f} | "
                f"<300={mb['<300']['mrr25']:.4f} 3-5={mb['300-500']['mrr25']:.4f} 5-7.5={mb['500-750']['mrr25']:.4f} >750={mb['>750']['mrr25']:.4f} | "
                f">300c={lp['mrr25']:.4f}"
            )

    print("\n>>> val_enveda_np Ensembles (Official RDKit 2026.03.3 verified) <<<")
    for k, rec in results["ensembles"]["val_enveda_np_rdkit"].items():
        ms = rec["modes"]
        print(
            f"  {k:36s} | MRR25={rec['mrr25']:.4f} (rdkit={rec['rdkit_mrr25']:.4f}) H1={rec['hit1']:.4f} "
            f"H5={rec['hit5']:.4f} H25={rec['hit25']:.4f} H50={rec['hit50']:.4f} | "
            f"pos={ms['pos_only']['mrr25']:.4f} neg={ms['neg_only']['mrr25']:.4f} dual={ms['dual_mode']['mrr25']:.4f}"
        )
    print("\nCorrelations:", json.dumps(results["correlations"], indent=2))
    print(f"\n[saved] {OUT_JSON} in {time.time() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
