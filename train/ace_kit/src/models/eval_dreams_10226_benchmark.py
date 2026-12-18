#!/usr/bin/env python3
"""Comprehensive Head-to-Head, 4-Way 10,226-Bit Ensemble & T4 FP16 Stress Benchmark for DreaMS-10226 Fold 0.

Evaluates `/workspace/casmi26/checkpoints/dreams_10226/fold0/best_ema_fp16.pt` on:
  1. Standalone `val_enveda_np` (n=250), `val_fold0_np` (n=1,000), `val_fold0_timstof` (n=500):
     raw b@z, calibrated z+c* (c* selected leak-free on val_fold0_np), z+1.00, COS, FUSED(cal),
     broken down by pos_only / neg_only / dual_mode, mass buckets, and >300 cands.
  2. Orthogonality check: Pearson r of DreaMS-10226 logits vs Spec2FP-10226 v2, UltraMS-10226 v2,
     and FPNet_f0 on val_enveda_np, val_fold0_np, val_fold0_timstof, and test.parquet (400 mols).
  3. 3-Family Neural-Only & 4-Way Single-Pass PubChem/VT0 Ensembles on val_enveda_np (n=250),
     100% RDKit 2026.03.3 `cv_eval.py` verified (`rdkit_diff == 0.0000`), plus 3-Family FUSED
     on all 3 benchmarks (including leak-free weight transfer from val_fold0_np).
  4. T4-Style FP16 Autocast Stress Test on all 400 test.parquet molecules + val_enveda_np (incl.
     real >750/>900 Da molecules) + extreme synthetic m/z=1500/1800 Da peaks (0 NaN, 0 Inf, r>=0.9999).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any

import numpy as np
import torch

sys.path.insert(0, "/workspace/casmi26/src")
sys.path.insert(0, "/workspace/casmi26/src/models")

from cv_eval import evaluate_reranker_scores, load_val_gt
from eval_spec2fp_10226_v2_benchmark import (
    OFFSETS,
    align_npz,
    compute_detailed_metrics,
    load_cand_cos_map,
    score_bz_and_bsum,
)
from fp_10226_spec import FP_SELECTED_BITS
from train_dreams_10226 import (
    DreaMS10226,
    run_t4_fp16_stress_test,
    verify_dreams_fp16_checkpoint,
)
from train_spec2fp_10226 import (
    PACKED_DIR,
    PANEL_LOGITS_PATH,
    VAL_BENCHMARKS,
    CandidateCatalog10226,
    GPUFP10226Unpacker,
    PackedDataStore10226,
    _zscore_np,
    build_adduct_tables,
    build_eval_suite,
    load_eval_split_tensors,
)

DREAMS_ROOT = "/workspace/casmi26/checkpoints/dreams_10226/fold0"
S2F_V2_ROOT = "/workspace/casmi26/checkpoints/spec2fp_10226_v2/fold0"
UMS_V2_ROOT = "/workspace/casmi26/checkpoints/ultrams_10226_v2/fold0"


def _gstd(z: np.ndarray, c: float = 0.0) -> np.ndarray:
    zc = z.astype(np.float32) + float(c)
    return zc / (float(zc.std()) + 1e-8)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dreams-dir", type=str, default=DREAMS_ROOT)
    p.add_argument("--out-json", type=str, default="")
    args = p.parse_args()

    out_json = args.out_json or os.path.join(args.dreams_dir, "h2h_4way_benchmark_fold0.json")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    adduct_tables = build_adduct_tables(PACKED_DIR)
    adduct_mult, adduct_off, adduct_chg, adduct_vocab_size = adduct_tables
    train_store = PackedDataStore10226(PACKED_DIR, val_fold=0)
    catalog = CandidateCatalog10226()
    eval_splits, val_cache = build_eval_suite(train_store, catalog, 0, device)
    unpacker = GPUFP10226Unpacker().to(device)

    fp16_path = os.path.join(args.dreams_dir, "best_ema_fp16.pt")
    cfg_path = os.path.join(args.dreams_dir, "config.json")
    cfg = json.load(open(cfg_path)) if os.path.exists(cfg_path) else {}

    # 1. Strict FP16 Checkpoint Verification + T4 FP16 Stress Test
    ver = verify_dreams_fp16_checkpoint(
        fp16_path, adduct_vocab_size, adduct_mult, adduct_off, adduct_chg, cfg
    )
    print(f"[verify] best_ema_fp16.pt PASSED: {ver}", flush=True)

    ck = torch.load(fp16_path, map_location="cpu", weights_only=True)
    sd_f32 = {k: (v.float() if v.is_floating_point() else v) for k, v in ck["state_dict"].items()}
    model = DreaMS10226(
        adduct_vocab_size=adduct_vocab_size,
        adduct_mult=adduct_mult,
        adduct_off=adduct_off,
        adduct_chg=adduct_chg,
        d_head=int(cfg.get("d_head", 512)),
        n_mol_heads=int(cfg.get("n_mol_heads", 8)),
        d_mol_ff=int(cfg.get("d_mol_ff", 1536)),
        n_mol_layers=int(cfg.get("n_mol_layers", 2)),
        mol_enc_hidden=int(cfg.get("mol_enc_hidden", 512)),
        max_peaks=int(cfg.get("max_peaks", 60)),
        dropout=float(cfg.get("dropout", 0.05)),
        backbone_dropout=float(cfg.get("backbone_dropout", 0.10)),
        gc_fourier=False,
        gc_transformer=False,
        eval_spec_chunk=int(cfg.get("eval_spec_chunk", 512)),
        mask_domain_shortcuts=True,
    ).to(device)
    model.load_state_dict(sd_f32, strict=True)
    model.eval()

    test_batch, _ = load_eval_split_tensors("test", device=device, apply_timstof_pos_efix=True)
    t4_stress = run_t4_fp16_stress_test(
        model,
        device,
        val_enveda_batch=eval_splits["val_enveda_np"]["batch"],
        test_batch=test_batch,
        min_r=0.9999,
    )
    # Time FP16 test inference (400 molecules)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
        _ = model.forward_spectra_to_mol(test_batch)
    torch.cuda.synchronize(device)
    t_lat0 = time.time()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
        z_test_dr_t, _, _ = model.forward_spectra_to_mol(test_batch)
    torch.cuda.synchronize(device)
    fp16_test_ms = (time.time() - t_lat0) * 1000.0
    z_test_dr = z_test_dr_t.float().cpu().numpy()
    print(f"[T4 FP16 STRESS TEST] PASSED | 400-mol FP16 latency={fp16_test_ms:.1f}ms", flush=True)
    print(json.dumps(t4_stress, indent=2), flush=True)

    # Also verify FP16-autocast live inference on val_enveda_np matches saved OOF
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
        z_enp_fp16_t, q_enp_fp16_t, _ = model.forward_spectra_to_mol(eval_splits["val_enveda_np"]["batch"])
    z_enp_fp16 = z_enp_fp16_t.float().cpu().numpy()
    assert np.isfinite(z_enp_fp16).all() and np.isfinite(q_enp_fp16_t.float().cpu().numpy()).all()

    del model
    torch.cuda.empty_cache()

    # 2. Load Aligned OOF Predictions for DreaMS-10226, Spec2FP-10226 v2, UltraMS-10226 v2, FPNet_f0
    panel = np.load(PANEL_LOGITS_PATH, allow_pickle=True)
    panel_ik2i = {str(k): i for i, k in enumerate(panel["keys"].tolist())}
    cand_fp_all = val_cache["fp_packed"]
    cidx_to_local = val_cache["cidx_to_local"]

    splits: dict[str, dict[str, Any]] = {}
    for bname in VAL_BENCHMARKS:
        sp0 = eval_splits[bname]
        mol_ids = sp0["mol_ids"]
        by_mol = sp0["by_mol"]
        modes_by_mol = sp0["modes_by_mol"]
        gt = load_val_gt(bname)
        mid2mass = dict(zip(gt["molecule_id"].to_list(), gt["exact_mass"].to_numpy().astype(np.float64).tolist()))
        mid2ik = dict(zip(gt["molecule_id"].to_list(), gt["canon_ik14"].to_list()))
        mass_by_mol = {mid: mid2mass[mid] for mid in mol_ids}

        z_dr, _ = align_npz(os.path.join(args.dreams_dir, f"oof_preds_{bname}.npz"), mol_ids)
        cos_dr = load_cand_cos_map(
            os.path.join(args.dreams_dir, f"oof_cand_scores_{bname}.parquet"), by_mol, mol_ids
        )
        z_s2f2, _ = align_npz(os.path.join(S2F_V2_ROOT, f"oof_preds_{bname}.npz"), mol_ids)
        cos_s2f2 = load_cand_cos_map(
            os.path.join(S2F_V2_ROOT, f"oof_cand_scores_{bname}.parquet"), by_mol, mol_ids
        )
        z_ums2, _ = align_npz(os.path.join(UMS_V2_ROOT, f"oof_preds_{bname}.npz"), mol_ids)
        cos_ums2 = load_cand_cos_map(
            os.path.join(UMS_V2_ROOT, f"oof_cand_scores_{bname}.parquet"), by_mol, mol_ids
        )

        bz_dr, bsum = score_bz_and_bsum(mol_ids, z_dr, by_mol, cidx_to_local, cand_fp_all, device)
        bz_s2f2, _ = score_bz_and_bsum(mol_ids, z_s2f2, by_mol, cidx_to_local, cand_fp_all, device)
        bz_ums2, _ = score_bz_and_bsum(mol_ids, z_ums2, by_mol, cidx_to_local, cand_fp_all, device)

        sp = {
            "mol_ids": mol_ids,
            "by_mol": by_mol,
            "modes_by_mol": modes_by_mol,
            "mass_by_mol": mass_by_mol,
            "bsum": bsum,
            "z_dr": z_dr,
            "cos_dr": cos_dr,
            "bz_dr": bz_dr,
            "z_s2f2": z_s2f2,
            "cos_s2f2": cos_s2f2,
            "bz_s2f2": bz_s2f2,
            "z_ums2": z_ums2,
            "cos_ums2": cos_ums2,
            "bz_ums2": bz_ums2,
        }
        if bname == "val_enveda_np":
            p_ord = np.array([panel_ik2i[mid2ik[mid]] for mid in mol_ids], dtype=np.int64)
            z_fpnet_f0 = panel["fold0"][p_ord].astype(np.float32)
            z_fpnet_ab = panel["ab"][p_ord].astype(np.float32)
            bz_fpnet_f0, _ = score_bz_and_bsum(mol_ids, z_fpnet_f0, by_mol, cidx_to_local, cand_fp_all, device)
            bz_fpnet_ab, _ = score_bz_and_bsum(mol_ids, z_fpnet_ab, by_mol, cidx_to_local, cand_fp_all, device)
            sp["z_fpnet_f0"] = z_fpnet_f0
            sp["z_fpnet_ab"] = z_fpnet_ab
            sp["bz_fpnet_f0"] = bz_fpnet_f0
            sp["bz_fpnet_ab"] = bz_fpnet_ab
            sp["r_oof_vs_live_fp16"] = round(float(np.corrcoef(z_dr.ravel(), z_enp_fp16.ravel())[0, 1]), 6)
        splits[bname] = sp

    # Leak-free c* selection on val_fold0_np (n=1,000)
    sp_f0 = splits["val_fold0_np"]
    c_star: dict[str, float] = {}
    for mkey, bz_k in [("dreams", "bz_dr"), ("s2f2", "bz_s2f2"), ("ums2", "bz_ums2")]:
        best_c, best_m = 0.0, -1.0
        for c in OFFSETS:
            smap = {mid: sp_f0[bz_k][mid] + c * sp_f0["bsum"][mid] for mid in sp_f0["mol_ids"]}
            m = compute_detailed_metrics(
                sp_f0["by_mol"], sp_f0["mol_ids"], sp_f0["modes_by_mol"], sp_f0["mass_by_mol"], smap
            )
            if m["mrr25"] > best_m:
                best_m = m["mrr25"]
                best_c = c
        c_star[mkey] = best_c

    results: dict[str, Any] = {
        "fp16_verification": ver,
        "t4_fp16_stress_test": t4_stress,
        "fp16_test_400mols_ms": round(fp16_test_ms, 2),
        "r_val_enveda_oof_vs_live_fp16": splits["val_enveda_np"]["r_oof_vs_live_fp16"],
        "c_star_val_fold0_np": c_star,
        "benchmarks": {},
        "correlations": {},
        "ensembles_val_enveda_np_rdkit": {},
        "three_family_fused": {},
        "three_family_singlepass_all_splits": {},
    }
    print(f"\n[cal] Leak-free c* (val_fold0_np n=1000): {c_star}", flush=True)

    # 3. Standalone Benchmarks across all 3 Fold-0 Splits
    for bname in VAL_BENCHMARKS:
        sp = splits[bname]
        mol_ids = sp["mol_ids"]
        by_mol = sp["by_mol"]
        modes = sp["modes_by_mol"]
        masses = sp["mass_by_mol"]
        bsum = sp["bsum"]

        def _ev(smap: dict[str, np.ndarray]) -> dict[str, Any]:
            return compute_detailed_metrics(by_mol, mol_ids, modes, masses, smap)

        b_out: dict[str, Any] = {}
        for mkey, bz_k, cos_k in [
            ("dreams", "bz_dr", "cos_dr"),
            ("s2f2", "bz_s2f2", "cos_s2f2"),
            ("ums2", "bz_ums2", "cos_ums2"),
        ]:
            bz_raw = sp[bz_k]
            cos_m = sp[cos_k]
            cs = c_star[mkey]
            bz_cstar = {mid: bz_raw[mid] + cs * bsum[mid] for mid in mol_ids}
            bz_c100 = {mid: bz_raw[mid] + 1.00 * bsum[mid] for mid in mol_ids}
            fused_raw = {mid: 0.65 * _zscore_np(bz_raw[mid]) + 0.35 * _zscore_np(cos_m[mid]) for mid in mol_ids}
            fused_cal = {mid: 0.65 * _zscore_np(bz_cstar[mid]) + 0.35 * _zscore_np(cos_m[mid]) for mid in mol_ids}
            fused_cal100 = {mid: 0.65 * _zscore_np(bz_c100[mid]) + 0.35 * _zscore_np(cos_m[mid]) for mid in mol_ids}
            sweep = {
                f"{c:.2f}": _ev({mid: bz_raw[mid] + c * bsum[mid] for mid in mol_ids})["mrr25"]
                for c in OFFSETS
            }
            b_out[mkey] = {
                "bz_raw": _ev(bz_raw),
                "bz_cstar": _ev(bz_cstar),
                "bz_c100": _ev(bz_c100),
                "cos": _ev(cos_m),
                "fused_raw": _ev(fused_raw),
                "fused_cal": _ev(fused_cal),
                "fused_cal100": _ev(fused_cal100),
                "c_sweep_mrr25": sweep,
            }
        if bname == "val_enveda_np":
            b_out["fpnet_fold0"] = {"bz_raw": _ev(sp["bz_fpnet_f0"])}
            b_out["fpnet_ab_ref"] = {"bz_raw": _ev(sp["bz_fpnet_ab"])}
        results["benchmarks"][bname] = b_out

        print(f"\n=== {bname} (n={len(mol_ids)}) ===", flush=True)
        for mkey, lbl in [
            ("dreams", "DreaMS-10226 (SSL, mask=True)"),
            ("ums2",   "UltraMS-10226 v2 (mask=True) "),
            ("s2f2",   "Spec2FP-10226 v2 (mask=True) "),
        ]:
            r = b_out[mkey]
            print(
                f"  {lbl} | raw={r['bz_raw']['mrr25']:.4f} | z+c*({c_star[mkey]:.2f})={r['bz_cstar']['mrr25']:.4f} "
                f"(H1={r['bz_cstar']['hit1']:.4f}) | COS={r['cos']['mrr25']:.4f} | "
                f"FUSED(cal)={r['fused_cal']['mrr25']:.4f} (pos={r['fused_cal']['modes']['pos_only']['mrr25']:.4f} "
                f"neg={r['fused_cal']['modes']['neg_only']['mrr25']:.4f} dual={r['fused_cal']['modes']['dual_mode']['mrr25']:.4f})",
                flush=True,
            )

    # 4. Orthogonality / Pearson r Check (val_enveda_np, val_fold0_np, val_fold0_timstof, test.parquet)
    sp_e = splits["val_enveda_np"]
    z_test_s2f = np.load(os.path.join(S2F_V2_ROOT, "test_preds.npz"), allow_pickle=True)["fp_logits"].astype(np.float32)
    z_test_ums = np.load(os.path.join(UMS_V2_ROOT, "test_preds.npz"), allow_pickle=True)["fp_logits"].astype(np.float32)

    corrs = {
        "val_enveda_np": {
            "r_dreams_vs_s2f_v2": round(float(np.corrcoef(sp_e["z_dr"].ravel(), sp_e["z_s2f2"].ravel())[0, 1]), 4),
            "r_dreams_vs_ums_v2": round(float(np.corrcoef(sp_e["z_dr"].ravel(), sp_e["z_ums2"].ravel())[0, 1]), 4),
            "r_dreams_vs_fpnet_f0": round(float(np.corrcoef(sp_e["z_dr"].ravel(), sp_e["z_fpnet_f0"].ravel())[0, 1]), 4),
            "r_ums_v2_vs_s2f_v2": round(float(np.corrcoef(sp_e["z_ums2"].ravel(), sp_e["z_s2f2"].ravel())[0, 1]), 4),
            "r_s2f_v2_vs_fpnet_f0": round(float(np.corrcoef(sp_e["z_s2f2"].ravel(), sp_e["z_fpnet_f0"].ravel())[0, 1]), 4),
            "r_ums_v2_vs_fpnet_f0": round(float(np.corrcoef(sp_e["z_ums2"].ravel(), sp_e["z_fpnet_f0"].ravel())[0, 1]), 4),
        },
        "val_fold0_np": {
            "r_dreams_vs_s2f_v2": round(float(np.corrcoef(sp_f0["z_dr"].ravel(), sp_f0["z_s2f2"].ravel())[0, 1]), 4),
            "r_dreams_vs_ums_v2": round(float(np.corrcoef(sp_f0["z_dr"].ravel(), sp_f0["z_ums2"].ravel())[0, 1]), 4),
            "r_ums_v2_vs_s2f_v2": round(float(np.corrcoef(sp_f0["z_ums2"].ravel(), sp_f0["z_s2f2"].ravel())[0, 1]), 4),
        },
        "test_parquet_400mols": {
            "r_dreams_vs_s2f_v2": round(float(np.corrcoef(z_test_dr.ravel(), z_test_s2f.ravel())[0, 1]), 4),
            "r_dreams_vs_ums_v2": round(float(np.corrcoef(z_test_dr.ravel(), z_test_ums.ravel())[0, 1]), 4),
            "r_ums_v2_vs_s2f_v2": round(float(np.corrcoef(z_test_ums.ravel(), z_test_s2f.ravel())[0, 1]), 4),
        },
    }
    results["correlations"] = corrs
    print(f"\n=== ORTHOGONALITY CHECK (Logit Pearson r) ===\n{json.dumps(corrs, indent=2)}", flush=True)

    # 5. 3-Family Neural-Only & 4-Way Single-Pass 10,226-Bit Ensembles on val_enveda_np (RDKit 2026.03.3 Verified!)
    mol_ids_e = sp_e["mol_ids"]
    by_mol_e = sp_e["by_mol"]
    z_s2f_n = _gstd(sp_e["z_s2f2"], c_star["s2f2"])
    z_ums_n = _gstd(sp_e["z_ums2"], c_star["ums2"])
    z_dr_n = _gstd(sp_e["z_dr"], c_star["dreams"])
    z_fp_n = _gstd(sp_e["z_fpnet_f0"], 0.0)

    ens_specs = [
        # Solo baselines
        ("DreaMS_10226 (solo cal)", z_dr_n),
        ("UltraMS_v2 (solo cal)", z_ums_n),
        ("Spec2FP_v2 (solo cal)", z_s2f_n),
        ("FPNet_f0 (solo)", z_fp_n),
        # 2-family neural-only
        ("0.70*S2F_v2 + 0.30*UMS_v2", 0.70 * z_s2f_n + 0.30 * z_ums_n),
        ("0.70*S2F_v2 + 0.30*DreaMS", 0.70 * z_s2f_n + 0.30 * z_dr_n),
        ("0.80*S2F_v2 + 0.20*DreaMS", 0.80 * z_s2f_n + 0.20 * z_dr_n),
        ("0.50*UMS_v2 + 0.50*DreaMS", 0.50 * z_ums_n + 0.50 * z_dr_n),
        # 3-family neural-only (Spec2FP_v2 + UltraMS_v2 + DreaMS_10226)
        ("0.65*S2F + 0.20*UMS + 0.15*DreaMS", 0.65 * z_s2f_n + 0.20 * z_ums_n + 0.15 * z_dr_n),
        ("0.60*S2F + 0.25*UMS + 0.15*DreaMS", 0.60 * z_s2f_n + 0.25 * z_ums_n + 0.15 * z_dr_n),
        ("0.60*S2F + 0.20*UMS + 0.20*DreaMS", 0.60 * z_s2f_n + 0.20 * z_ums_n + 0.20 * z_dr_n),
        ("0.55*S2F + 0.25*UMS + 0.20*DreaMS", 0.55 * z_s2f_n + 0.25 * z_ums_n + 0.20 * z_dr_n),
        ("0.55*S2F + 0.20*UMS + 0.25*DreaMS", 0.55 * z_s2f_n + 0.20 * z_ums_n + 0.25 * z_dr_n),
        ("0.50*S2F + 0.25*UMS + 0.25*DreaMS", 0.50 * z_s2f_n + 0.25 * z_ums_n + 0.25 * z_dr_n),
        # 2-way & 3-way with FPNet_f0 (existing baselines)
        ("0.40*DreaMS + 0.60*FPNet_f0", 0.40 * z_dr_n + 0.60 * z_fp_n),
        ("0.40*UMS_v2 + 0.60*FPNet_f0", 0.40 * z_ums_n + 0.60 * z_fp_n),
        ("0.40*S2F_v2 + 0.60*FPNet_f0", 0.40 * z_s2f_n + 0.60 * z_fp_n),
        ("0.30*S2F + 0.15*UMS + 0.55*FPNet (REC)", 0.30 * z_s2f_n + 0.15 * z_ums_n + 0.55 * z_fp_n),
        ("0.30*S2F + 0.15*DreaMS + 0.55*FPNet", 0.30 * z_s2f_n + 0.15 * z_dr_n + 0.55 * z_fp_n),
        # 4-way single-pass ensembles (Spec2FP_v2 + UltraMS_v2 + DreaMS_10226 + FPNet_f0)
        ("0.28*S2F+0.12*UMS+0.05*DR+0.55*FPN", 0.28 * z_s2f_n + 0.12 * z_ums_n + 0.05 * z_dr_n + 0.55 * z_fp_n),
        ("0.25*S2F+0.12*UMS+0.08*DR+0.55*FPN", 0.25 * z_s2f_n + 0.12 * z_ums_n + 0.08 * z_dr_n + 0.55 * z_fp_n),
        ("0.25*S2F+0.10*UMS+0.10*DR+0.55*FPN", 0.25 * z_s2f_n + 0.10 * z_ums_n + 0.10 * z_dr_n + 0.55 * z_fp_n),
        ("0.28*S2F+0.12*UMS+0.10*DR+0.50*FPN", 0.28 * z_s2f_n + 0.12 * z_ums_n + 0.10 * z_dr_n + 0.50 * z_fp_n),
        ("0.25*S2F+0.15*UMS+0.10*DR+0.50*FPN", 0.25 * z_s2f_n + 0.15 * z_ums_n + 0.10 * z_dr_n + 0.50 * z_fp_n),
        ("0.25*S2F+0.13*UMS+0.12*DR+0.50*FPN", 0.25 * z_s2f_n + 0.13 * z_ums_n + 0.12 * z_dr_n + 0.50 * z_fp_n),
        ("0.30*S2F+0.10*UMS+0.10*DR+0.50*FPN", 0.30 * z_s2f_n + 0.10 * z_ums_n + 0.10 * z_dr_n + 0.50 * z_fp_n),
        ("0.30*S2F+0.12*UMS+0.08*DR+0.50*FPN", 0.30 * z_s2f_n + 0.12 * z_ums_n + 0.08 * z_dr_n + 0.50 * z_fp_n),
        ("0.24*S2F+0.12*UMS+0.12*DR+0.52*FPN", 0.24 * z_s2f_n + 0.12 * z_ums_n + 0.12 * z_dr_n + 0.52 * z_fp_n),
        ("0.25*S2F+0.10*UMS+0.15*DR+0.50*FPN", 0.25 * z_s2f_n + 0.10 * z_ums_n + 0.15 * z_dr_n + 0.50 * z_fp_n),
        ("0.30*S2F+0.15*UMS+0.10*DR+0.45*FPN", 0.30 * z_s2f_n + 0.15 * z_ums_n + 0.10 * z_dr_n + 0.45 * z_fp_n),
        ("0.26*S2F+0.14*UMS+0.15*DR+0.45*FPN", 0.26 * z_s2f_n + 0.14 * z_ums_n + 0.15 * z_dr_n + 0.45 * z_fp_n),
    ]

    print("\n=== val_enveda_np (n=250) SINGLE-PASS 10,226-BIT ENSEMBLES (RDKit 2026.03.3 Verified) ===", flush=True)
    canon_cache: dict[str, tuple[str | None, str | None]] = {}
    for name, Z in ens_specs:
        bz_m, _ = score_bz_and_bsum(mol_ids_e, Z, by_mol_e, cidx_to_local, cand_fp_all, device)
        det = compute_detailed_metrics(by_mol_e, mol_ids_e, sp_e["modes_by_mol"], sp_e["mass_by_mol"], bz_m)
        ev_rd = evaluate_reranker_scores(
            "val_enveda_np", bz_m, max_rank=25, verify_with_rdkit=True, canon_cache=canon_cache
        )
        det["rdkit_mrr25"] = round(float(ev_rd["mrr_at_25"]), 4)
        det["rdkit_diff"] = round(abs(det["mrr25"] - float(ev_rd["mrr_at_25"])), 6)
        assert det["rdkit_diff"] < 1e-4, f"RDKit mismatch on {name}: {det['rdkit_diff']}"
        results["ensembles_val_enveda_np_rdkit"][name] = det
        print(
            f"  {name:40s} | MRR25={det['mrr25']:.4f} (rdkit={det['rdkit_mrr25']:.4f}) | "
            f"H1={det['hit1']:.4f} H5={det['hit5']:.4f} H25={det['hit25']:.4f} | "
            f"pos={det['modes']['pos_only']['mrr25']:.4f} neg={det['modes']['neg_only']['mrr25']:.4f} "
            f"dual={det['modes']['dual_mode']['mrr25']:.4f}",
            flush=True,
        )

    # 6. 3-Family Neural-Only Single-Pass & FUSED Across ALL 3 Fold-0 Benchmarks
    print("\n=== 3-FAMILY NEURAL-ONLY SINGLE-PASS & FUSED ACROSS ALL 3 SPLITS ===", flush=True)
    for bname in VAL_BENCHMARKS:
        sp = splits[bname]
        mol_ids = sp["mol_ids"]
        by_mol = sp["by_mol"]
        modes = sp["modes_by_mol"]
        masses = sp["mass_by_mol"]
        bsum = sp["bsum"]

        zs = _gstd(sp["z_s2f2"], c_star["s2f2"])
        zu = _gstd(sp["z_ums2"], c_star["ums2"])
        zd = _gstd(sp["z_dr"], c_star["dreams"])

        sp_out = {}
        for tag, Z in [
            ("s2f_solo", zs),
            ("s2f70_ums30", 0.70 * zs + 0.30 * zu),
            ("s2f60_ums25_dr15", 0.60 * zs + 0.25 * zu + 0.15 * zd),
            ("s2f55_ums25_dr20", 0.55 * zs + 0.25 * zu + 0.20 * zd),
            ("s2f50_ums25_dr25", 0.50 * zs + 0.25 * zu + 0.25 * zd),
        ]:
            bz_m, _ = score_bz_and_bsum(mol_ids, Z, by_mol, cidx_to_local, cand_fp_all, device)
            sp_out[tag] = compute_detailed_metrics(by_mol, mol_ids, modes, masses, bz_m)
        results["three_family_singlepass_all_splits"][bname] = sp_out

        s_s2f = {
            mid: 0.65 * _zscore_np(sp["bz_s2f2"][mid] + c_star["s2f2"] * bsum[mid]) + 0.35 * _zscore_np(sp["cos_s2f2"][mid])
            for mid in mol_ids
        }
        s_ums = {
            mid: 0.65 * _zscore_np(sp["bz_ums2"][mid] + c_star["ums2"] * bsum[mid]) + 0.35 * _zscore_np(sp["cos_ums2"][mid])
            for mid in mol_ids
        }
        s_dr = {
            mid: 0.65 * _zscore_np(sp["bz_dr"][mid] + c_star["dreams"] * bsum[mid]) + 0.35 * _zscore_np(sp["cos_dr"][mid])
            for mid in mol_ids
        }

        f2 = {mid: 0.65 * _zscore_np(s_s2f[mid]) + 0.35 * _zscore_np(s_ums[mid]) for mid in mol_ids}
        f3_a = {
            mid: 0.55 * _zscore_np(s_s2f[mid]) + 0.25 * _zscore_np(s_ums[mid]) + 0.20 * _zscore_np(s_dr[mid])
            for mid in mol_ids
        }
        f3_b = {
            mid: 0.50 * _zscore_np(s_s2f[mid]) + 0.30 * _zscore_np(s_ums[mid]) + 0.20 * _zscore_np(s_dr[mid])
            for mid in mol_ids
        }
        f3_c = {
            mid: 0.50 * _zscore_np(s_s2f[mid]) + 0.25 * _zscore_np(s_ums[mid]) + 0.25 * _zscore_np(s_dr[mid])
            for mid in mol_ids
        }
        f_out = {
            "s2f_solo": compute_detailed_metrics(by_mol, mol_ids, modes, masses, s_s2f),
            "ums_solo": compute_detailed_metrics(by_mol, mol_ids, modes, masses, s_ums),
            "dreams_solo": compute_detailed_metrics(by_mol, mol_ids, modes, masses, s_dr),
            "2fam_s2f65_ums35": compute_detailed_metrics(by_mol, mol_ids, modes, masses, f2),
            "3fam_55_25_20": compute_detailed_metrics(by_mol, mol_ids, modes, masses, f3_a),
            "3fam_50_30_20": compute_detailed_metrics(by_mol, mol_ids, modes, masses, f3_b),
            "3fam_50_25_25": compute_detailed_metrics(by_mol, mol_ids, modes, masses, f3_c),
        }
        results["three_family_fused"][bname] = f_out

        print(
            f"  [SinglePass] {bname:18s} | S2F={sp_out['s2f_solo']['mrr25']:.4f} | "
            f"2fam(70/30)={sp_out['s2f70_ums30']['mrr25']:.4f} | "
            f"3fam(60/25/15)={sp_out['s2f60_ums25_dr15']['mrr25']:.4f} | "
            f"3fam(55/25/20)={sp_out['s2f55_ums25_dr20']['mrr25']:.4f} | "
            f"3fam(50/25/25)={sp_out['s2f50_ums25_dr25']['mrr25']:.4f}",
            flush=True,
        )
        print(
            f"  [FUSED cal ] {bname:18s} | S2F={f_out['s2f_solo']['mrr25']:.4f} UMS={f_out['ums_solo']['mrr25']:.4f} "
            f"DR={f_out['dreams_solo']['mrr25']:.4f} | 2fam(65/35)={f_out['2fam_s2f65_ums35']['mrr25']:.4f} | "
            f"3fam(55/25/20)={f_out['3fam_55_25_20']['mrr25']:.4f} | "
            f"3fam(50/25/25)={f_out['3fam_50_25_25']['mrr25']:.4f}",
            flush=True,
        )

    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[done] Saved full benchmark report to {out_json} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
