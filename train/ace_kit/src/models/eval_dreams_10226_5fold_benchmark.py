#!/usr/bin/env python3
"""Comprehensive 5-Fold DreaMS-10226 Ensemble (vs 3-Fold) & 4-Way Multi-Fold Benchmark for Ace v7.

Evaluates the complete 5-fold DreaMS-10226 ensemble (`fold0..4`, 5 x 234.08 MB = 1,170.4 MB):
  1. Per-fold FP16 checkpoint verification (`weights_only=True, strict=True, 0 NaN/Inf`) +
     T4-equivalent FP16 autocast stress test (`r >= 0.9999` vs FP32 up to 1,801 Da) +
     400-mol FP16 test latency.
  2. Per-fold & 5-fold mean OOF benchmarks on `val_fold{0..4}_np` (5 x 1,000 = 5,000 OOF mols)
     and `val_fold{0..4}_timstof` (5 x 500 = 2,500 OOF mols): standalone DreaMS-10226 vs
     Spec2FP-10226 v2 (all 5 folds) and UltraMS-10226 v2 (folds 0..2), plus 2-family & 3-family ensembles.
  3. Full multi-fold `val_enveda_np` (n=250, strictly 0%-leak across ALL folds of ALL families,
     100% RDKit 2026.03.3 `cv_eval.py` verified with `rdkit_diff == 0.0000`):
       - Individual `DreaMS-10226` `fold0..4` + **3-fold (`fold0..2`) vs 5-fold (`fold0..4`)**
       - 5-fold `Spec2FP-10226 v2` (`fold0..4`)
       - 3-fold `UltraMS-10226 v2` (`fold0..2`)
       - `FPNet_f0` (`fold0_full` leak-free panel logits)
     Directly compares 3-fold vs 5-fold DreaMS across standalone, neural-only single-pass,
     3-family neural FUSED(cal), and 4-way single-pass PubChem/VT0 ensembles.
  4. Test-400 (`test.parquet`) cross-fold (`f0..f4`) and cross-family (`5f DreaMS` vs
     `5f Spec2FP v2` vs `3f UltraMS v2`) logit correlation audit & finite sanity check.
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
from eval_dreams_10226_3fold_benchmark import (
    DREAMS_ROOT,
    S2F_V2_ROOT,
    UMS_V2_ROOT,
    _avg_score_maps,
    _gstd,
    _infer_enveda_split,
    _load_dreams_model,
    _load_s2f_v2_model,
    _load_ums_v2_model,
)
from eval_spec2fp_10226_v2_benchmark import (
    align_npz,
    compute_detailed_metrics,
    load_cand_cos_map,
    score_bz_and_bsum,
)
from fp_10226_spec import FP_SELECTED_BITS
from train_dreams_10226 import run_t4_fp16_stress_test
from train_spec2fp_10226 import (
    PACKED_DIR,
    PANEL_LOGITS_PATH,
    CandidateCatalog10226,
    GPUFP10226Unpacker,
    PackedDataStore10226,
    _zscore_np,
    build_adduct_tables,
    build_eval_suite,
    load_eval_split_tensors,
)


def _r(a: np.ndarray, b: np.ndarray) -> float:
    return round(float(np.corrcoef(a.ravel(), b.ravel())[0, 1]), 4)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--folds",
        type=str,
        default="0,1,2,3,4",
        help="Comma-separated DreaMS folds to evaluate (default: 0,1,2,3,4)",
    )
    p.add_argument(
        "--out-json",
        type=str,
        default=os.path.join(DREAMS_ROOT, "fold4", "benchmark_5fold_full.json"),
    )
    args = p.parse_args()
    folds = [int(x) for x in args.folds.split(",") if x.strip() != ""]

    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    adduct_tables = build_adduct_tables(PACKED_DIR)
    catalog = CandidateCatalog10226()
    unpacker = GPUFP10226Unpacker().to(device)

    results: dict[str, Any] = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "folds": folds,
        "dreams_checkpoints": {},
        "dreams_t4_fp16_stress": {},
        "dreams_fp16_test_ms": {},
        "oof_per_fold": {},
        "oof_5fold_mean": {},
        "val_enveda_np_multifold": {},
        "val_enveda_np_strict0leak_4way_rdkit": {},
        "val_enveda_np_strict0leak_fused_rdkit": {},
        "val_enveda_np_4way_singlepass_rdkit": {},
        "val_enveda_np_3family_fused_rdkit": {},
        "correlations": {},
        "test_400_audit": {},
    }

    # ------------------------------------------------------------------
    # PART 1: Build Fold-0 Eval Suite (includes val_enveda_np) & Test Batch
    # ------------------------------------------------------------------
    store0 = PackedDataStore10226(PACKED_DIR, val_fold=0)
    eval_splits0, val_cache0 = build_eval_suite(store0, catalog, 0, device)
    sp_enp = eval_splits0["val_enveda_np"]
    mol_ids_e = sp_enp["mol_ids"]
    by_mol_e = sp_enp["by_mol"]
    modes_e = sp_enp["modes_by_mol"]
    gt_e = load_val_gt("val_enveda_np")
    mid2mass_e = dict(zip(gt_e["molecule_id"].to_list(), gt_e["exact_mass"].to_numpy().astype(np.float64).tolist()))
    mid2ik_e = dict(zip(gt_e["molecule_id"].to_list(), gt_e["canon_ik14"].to_list()))
    masses_e = {mid: mid2mass_e[mid] for mid in mol_ids_e}
    cand_fp_all0 = val_cache0["fp_packed"]
    cidx_to_local0 = val_cache0["cidx_to_local"]

    test_batch, _ = load_eval_split_tensors("test", device=device, apply_timstof_pos_efix=True)

    # ------------------------------------------------------------------
    # PART 2: Live FP16 Verification, Stress Test & val_enveda_np Inference
    # ------------------------------------------------------------------
    print(f"\n=== [1/4] {len(folds)}-FOLD DREAMS-10226 FP16 VERIFY + T4 STRESS + VAL_ENVEDA_NP ===", flush=True)
    dr_enp_z: dict[int, np.ndarray] = {}
    dr_enp_cos: dict[int, dict[str, np.ndarray]] = {}
    dr_test_z: dict[int, np.ndarray] = {}
    dr_test_q: dict[int, np.ndarray] = {}
    total_dr_mb = 0.0
    total_dr_ms = 0.0

    for k in folds:
        fdir = os.path.join(DREAMS_ROOT, f"fold{k}")
        model, cfg, ver = _load_dreams_model(fdir, adduct_tables, device)
        assert int(cfg.get("n_enveda_np_in_train", -1)) == 0, f"Leak check failed for DreaMS fold{k}!"
        assert int(cfg.get("train_heldout_ik14_overlap", -1)) == 0, f"Overlap check failed for DreaMS fold{k}!"
        results["dreams_checkpoints"][f"fold{k}"] = ver
        total_dr_mb += float(ver["size_mb"])

        stress = run_t4_fp16_stress_test(
            model,
            device,
            val_enveda_batch=sp_enp["batch"],
            test_batch=test_batch,
            min_r=0.9999,
        )
        results["dreams_t4_fp16_stress"][f"fold{k}"] = stress

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            _ = model.forward_spectra_to_mol(test_batch)
        torch.cuda.synchronize(device)
        t_lat0 = time.time()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            tz, tq, _ = model.forward_spectra_to_mol(test_batch)
        torch.cuda.synchronize(device)
        ms = (time.time() - t_lat0) * 1000.0
        results["dreams_fp16_test_ms"][f"fold{k}"] = round(ms, 2)
        total_dr_ms += ms

        tz_np = tz.float().cpu().numpy()
        tq_np = tq.float().cpu().numpy()
        assert tz_np.shape == (400, FP_SELECTED_BITS) and np.isfinite(tz_np).all()
        assert tq_np.shape == (400, 512) and np.isfinite(tq_np).all()
        dr_test_z[k] = tz_np
        dr_test_q[k] = tq_np

        z_e, cos_e, _ = _infer_enveda_split(model, sp_enp, val_cache0, unpacker, device, torch.float16)
        dr_enp_z[k] = z_e
        dr_enp_cos[k] = cos_e

        print(
            f"  [DreaMS f{k}] {ver['size_mb']:.2f} MB | T4 FP16 stress=PASS | "
            f"test_400={ms:.1f}ms | r_syn={stress['cases']['synthetic_900_1800Da_multispec']['r_fp_logits_vs_fp32']:.7f} | "
            f"r_enp={stress['cases']['val_enveda_np_250mols']['r_fp_logits_vs_fp32']:.7f} | "
            f"r_test={stress['cases']['test_parquet_400mols']['r_fp_logits_vs_fp32']:.7f}",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()

    results["dreams_checkpoints"][f"total_{len(folds)}fold_mb"] = round(total_dr_mb, 2)
    results["dreams_fp16_test_ms"][f"total_{len(folds)}fold_ms"] = round(total_dr_ms, 2)

    print("\n=== [2/4] LIVE VAL_ENVEDA_NP INFERENCE: 5f SPEC2FP v2 + 3f ULTRAMS v2 ===", flush=True)
    s2f_enp_z: list[np.ndarray] = []
    s2f_enp_cos: list[dict[str, np.ndarray]] = []
    s2f_test_z: list[np.ndarray] = []
    for k in range(5):
        fdir = os.path.join(S2F_V2_ROOT, f"fold{k}")
        model = _load_s2f_v2_model(fdir, adduct_tables, device)
        z_e, cos_e, _ = _infer_enveda_split(model, sp_enp, val_cache0, unpacker, device, torch.bfloat16)
        s2f_enp_z.append(z_e)
        s2f_enp_cos.append(cos_e)
        s2f_test_z.append(
            np.load(os.path.join(fdir, "test_preds.npz"), allow_pickle=True)["fp_logits"].astype(np.float32)
        )
        del model
        torch.cuda.empty_cache()
    print("  Loaded & evaluated 5/5 Spec2FP-10226 v2 folds on val_enveda_np (0%-leak).", flush=True)

    ums_enp_z: list[np.ndarray] = []
    ums_enp_cos: list[dict[str, np.ndarray]] = []
    ums_test_z: list[np.ndarray] = []
    for k in range(3):
        fdir = os.path.join(UMS_V2_ROOT, f"fold{k}")
        model = _load_ums_v2_model(fdir, adduct_tables, device)
        z_e, cos_e, _ = _infer_enveda_split(model, sp_enp, val_cache0, unpacker, device, torch.bfloat16)
        ums_enp_z.append(z_e)
        ums_enp_cos.append(cos_e)
        ums_test_z.append(
            np.load(os.path.join(fdir, "test_preds.npz"), allow_pickle=True)["fp_logits"].astype(np.float32)
        )
        del model
        torch.cuda.empty_cache()
    print("  Loaded & evaluated 3/3 UltraMS-10226 v2 folds on val_enveda_np (0%-leak).", flush=True)

    panel = np.load(PANEL_LOGITS_PATH, allow_pickle=True)
    panel_ik2i = {str(k): i for i, k in enumerate(panel["keys"].tolist())}
    p_ord = np.array([panel_ik2i[mid2ik_e[mid]] for mid in mol_ids_e], dtype=np.int64)
    z_fpnet_f0 = panel["fold0"][p_ord].astype(np.float32)

    # ------------------------------------------------------------------
    # PART 3: Per-Fold OOF Benchmarks (val_fold{k}_np & val_fold{k}_timstof)
    # ------------------------------------------------------------------
    print(f"\n=== [3/4] PER-FOLD & {len(folds)}-FOLD MEAN OOF BENCHMARKS ===", flush=True)
    for k in folds:
        st = store0 if k == 0 else PackedDataStore10226(PACKED_DIR, val_fold=k)
        es, vc = (eval_splits0, val_cache0) if k == 0 else build_eval_suite(st, catalog, k, device)
        cfp = vc["fp_packed"]
        c2l = vc["cidx_to_local"]
        f_out: dict[str, Any] = {}

        for kind in ("np", "timstof"):
            bname = f"val_fold{k}_{kind}"
            sp = es[bname]
            mol_ids = sp["mol_ids"]
            by_mol = sp["by_mol"]
            modes = sp["modes_by_mol"]
            masses = {mid: float(st.mol_exact_mass[mi]) for mid, mi in zip(mol_ids, sp["mol_idxs"].tolist())}

            z_dr, _ = align_npz(os.path.join(DREAMS_ROOT, f"fold{k}", f"oof_preds_{bname}.npz"), mol_ids)
            cos_dr = load_cand_cos_map(
                os.path.join(DREAMS_ROOT, f"fold{k}", f"oof_cand_scores_{bname}.parquet"), by_mol, mol_ids
            )
            z_s2f, _ = align_npz(os.path.join(S2F_V2_ROOT, f"fold{k}", f"oof_preds_{bname}.npz"), mol_ids)
            cos_s2f = load_cand_cos_map(
                os.path.join(S2F_V2_ROOT, f"fold{k}", f"oof_cand_scores_{bname}.parquet"), by_mol, mol_ids
            )

            ums_npz = os.path.join(UMS_V2_ROOT, f"fold{k}", f"oof_preds_{bname}.npz")
            has_ums = os.path.exists(ums_npz)
            if has_ums:
                z_ums, _ = align_npz(ums_npz, mol_ids)
                cos_ums = load_cand_cos_map(
                    os.path.join(UMS_V2_ROOT, f"fold{k}", f"oof_cand_scores_{bname}.parquet"), by_mol, mol_ids
                )

            bz_dr, bsum = score_bz_and_bsum(mol_ids, z_dr, by_mol, c2l, cfp, device)
            bz_s2f, _ = score_bz_and_bsum(mol_ids, z_s2f, by_mol, c2l, cfp, device)

            def _ev(smap: dict[str, np.ndarray]) -> dict[str, Any]:
                return compute_detailed_metrics(by_mol, mol_ids, modes, masses, smap)

            b_res: dict[str, Any] = {}
            fused_by_fam: dict[str, dict[str, np.ndarray]] = {}
            fam_items = [("dreams", bz_dr, cos_dr), ("s2f_v2", bz_s2f, cos_s2f)]
            if has_ums:
                bz_ums, _ = score_bz_and_bsum(mol_ids, z_ums, by_mol, c2l, cfp, device)
                fam_items.append(("ums_v2", bz_ums, cos_ums))

            for fam, bz_m, cos_m in fam_items:
                bz100 = {mid: bz_m[mid] + 1.00 * bsum[mid] for mid in mol_ids}
                f_cal100 = {mid: 0.65 * _zscore_np(bz100[mid]) + 0.35 * _zscore_np(cos_m[mid]) for mid in mol_ids}
                fused_by_fam[fam] = f_cal100
                b_res[fam] = {
                    "bz_raw": _ev(bz_m),
                    "bz_c100": _ev(bz100),
                    "cos": _ev(cos_m),
                    "fused_cal100": _ev(f_cal100),
                }

            zs = _gstd(z_s2f, 1.00)
            zd = _gstd(z_dr, 1.00)
            sp2_sd, _ = score_bz_and_bsum(mol_ids, 0.65 * zs + 0.35 * zd, by_mol, c2l, cfp, device)
            f2_sd = {
                mid: 0.60 * _zscore_np(fused_by_fam["s2f_v2"][mid]) + 0.40 * _zscore_np(fused_by_fam["dreams"][mid])
                for mid in mol_ids
            }
            ens_res: dict[str, Any] = {
                "sp_s2f_dr_65_35": _ev(sp2_sd),
                "fused_s2f_dr_60_40": _ev(f2_sd),
            }
            corrs_b: dict[str, float] = {
                "r_dreams_vs_s2f_v2": _r(z_dr, z_s2f),
            }
            if has_ums:
                zu = _gstd(z_ums, 1.00)
                sp2, _ = score_bz_and_bsum(mol_ids, 0.70 * zs + 0.30 * zu, by_mol, c2l, cfp, device)
                sp3_a, _ = score_bz_and_bsum(mol_ids, 0.60 * zs + 0.20 * zu + 0.20 * zd, by_mol, c2l, cfp, device)
                sp3_b, _ = score_bz_and_bsum(mol_ids, 0.50 * zs + 0.25 * zu + 0.25 * zd, by_mol, c2l, cfp, device)
                f2 = {
                    mid: 0.65 * _zscore_np(fused_by_fam["s2f_v2"][mid]) + 0.35 * _zscore_np(fused_by_fam["ums_v2"][mid])
                    for mid in mol_ids
                }
                f3_a = {
                    mid: 0.55 * _zscore_np(fused_by_fam["s2f_v2"][mid])
                    + 0.25 * _zscore_np(fused_by_fam["ums_v2"][mid])
                    + 0.20 * _zscore_np(fused_by_fam["dreams"][mid])
                    for mid in mol_ids
                }
                f3_b = {
                    mid: 0.50 * _zscore_np(fused_by_fam["s2f_v2"][mid])
                    + 0.25 * _zscore_np(fused_by_fam["ums_v2"][mid])
                    + 0.25 * _zscore_np(fused_by_fam["dreams"][mid])
                    for mid in mol_ids
                }
                ens_res.update(
                    {
                        "sp_2fam_70_30": _ev(sp2),
                        "sp_3fam_60_20_20": _ev(sp3_a),
                        "sp_3fam_50_25_25": _ev(sp3_b),
                        "fused_2fam_65_35": _ev(f2),
                        "fused_3fam_55_25_20": _ev(f3_a),
                        "fused_3fam_50_25_25": _ev(f3_b),
                    }
                )
                corrs_b["r_dreams_vs_ums_v2"] = _r(z_dr, z_ums)
                corrs_b["r_ums_v2_vs_s2f_v2"] = _r(z_ums, z_s2f)

            b_res["ensembles"] = ens_res
            b_res["correlations"] = corrs_b
            f_out[bname] = b_res
            print(
                f"  [Fold {k}] {bname:18s} | "
                f"DR raw={b_res['dreams']['bz_raw']['mrr25']:.4f} z+1={b_res['dreams']['bz_c100']['mrr25']:.4f} "
                f"COS={b_res['dreams']['cos']['mrr25']:.4f} F={b_res['dreams']['fused_cal100']['mrr25']:.4f} "
                f"(neg={b_res['dreams']['fused_cal100']['modes']['neg_only']['mrr25']:.4f}) | "
                f"S2F F={b_res['s2f_v2']['fused_cal100']['mrr25']:.4f} | "
                f"S2F+DR F={ens_res['fused_s2f_dr_60_40']['mrr25']:.4f} | r(DR,S2F)={corrs_b['r_dreams_vs_s2f_v2']:.4f}",
                flush=True,
            )
        results["oof_per_fold"][f"fold{k}"] = f_out

    for kind in ("np", "timstof"):
        agg: dict[str, Any] = {}
        for fam in ("dreams", "s2f_v2"):
            agg[fam] = {}
            for sc in ("bz_raw", "bz_c100", "cos", "fused_cal100"):
                vals = [results["oof_per_fold"][f"fold{k}"][f"val_fold{k}_{kind}"][fam][sc]["mrr25"] for k in folds]
                h1s = [results["oof_per_fold"][f"fold{k}"][f"val_fold{k}_{kind}"][fam][sc]["hit1"] for k in folds]
                negs = [
                    results["oof_per_fold"][f"fold{k}"][f"val_fold{k}_{kind}"][fam][sc]["modes"]["neg_only"]["mrr25"]
                    for k in folds
                ]
                agg[fam][sc] = {
                    "mrr25_mean": round(float(np.mean(vals)), 4),
                    "mrr25_std": round(float(np.std(vals)), 4),
                    "hit1_mean": round(float(np.mean(h1s)), 4),
                    "neg_only_mean": round(float(np.mean(negs)), 4),
                }
        agg["ensembles"] = {
            ek: round(
                float(np.mean([results["oof_per_fold"][f"fold{k}"][f"val_fold{k}_{kind}"]["ensembles"][ek]["mrr25"] for k in folds])),
                4,
            )
            for ek in ("sp_s2f_dr_65_35", "fused_s2f_dr_60_40")
        }
        results["oof_5fold_mean"][kind] = agg
        print(f"\n  [{len(folds)}-FOLD MEAN val_fold_{{k}}_{kind}] {json.dumps(agg)}", flush=True)

    # ------------------------------------------------------------------
    # PART 4: Multi-Fold val_enveda_np (n=250) + RDKit 2026.03.3 Verified Ensembles
    # ------------------------------------------------------------------
    print("\n=== [4/4] VAL_ENVEDA_NP (n=250, 0%-LEAK, RDKit 2026.03.3 VERIFIED) ===", flush=True)
    canon_cache: dict[str, tuple[str | None, str | None]] = {}

    def _ev_enp_rdkit(smap: dict[str, np.ndarray], tag: str) -> dict[str, Any]:
        det = compute_detailed_metrics(by_mol_e, mol_ids_e, modes_e, masses_e, smap)
        rd = evaluate_reranker_scores("val_enveda_np", smap, max_rank=25, verify_with_rdkit=True, canon_cache=canon_cache)
        det["rdkit_mrr25"] = round(float(rd["mrr_at_25"]), 4)
        det["rdkit_diff"] = round(abs(det["mrr25"] - float(rd["mrr_at_25"])), 6)
        assert det["rdkit_diff"] < 1e-4, f"RDKit mismatch on {tag}: {det['rdkit_diff']}"
        return det

    has_all5 = all(k in dr_enp_z for k in (0, 1, 2, 3, 4))
    has_first3 = all(k in dr_enp_z for k in (0, 1, 2))

    z_dr_all = np.mean([dr_enp_z[k] for k in folds], axis=0)
    cos_dr_all = _avg_score_maps([dr_enp_cos[k] for k in folds], mol_ids_e)

    z_s2f_5f = np.mean(s2f_enp_z, axis=0)
    cos_s2f_5f = _avg_score_maps(s2f_enp_cos, mol_ids_e)

    z_ums_3f = np.mean(ums_enp_z, axis=0)
    cos_ums_3f = _avg_score_maps(ums_enp_cos, mol_ids_e)

    _, bsum_e = score_bz_and_bsum(mol_ids_e, z_dr_all, by_mol_e, cidx_to_local0, cand_fp_all0, device)

    standalone_specs: list[tuple[str, np.ndarray, dict[str, np.ndarray]]] = [
        (f"dreams_f{k}", dr_enp_z[k], dr_enp_cos[k]) for k in folds
    ]
    if has_first3:
        z_dr_3f = np.mean([dr_enp_z[k] for k in (0, 1, 2)], axis=0)
        cos_dr_3f = _avg_score_maps([dr_enp_cos[k] for k in (0, 1, 2)], mol_ids_e)
        standalone_specs.append(("dreams_3f", z_dr_3f, cos_dr_3f))
    if has_all5:
        standalone_specs.append(("dreams_5f", z_dr_all, cos_dr_all))
    standalone_specs.extend(
        [
            ("s2f_v2_f0", s2f_enp_z[0], s2f_enp_cos[0]),
            ("s2f_v2_5f", z_s2f_5f, cos_s2f_5f),
            ("ums_v2_f0", ums_enp_z[0], ums_enp_cos[0]),
            ("ums_v2_3f", z_ums_3f, cos_ums_3f),
        ]
    )

    fused_enp_maps: dict[str, dict[str, np.ndarray]] = {}
    for mname, z_m, cos_m in standalone_specs:
        bz_raw, _ = score_bz_and_bsum(mol_ids_e, z_m, by_mol_e, cidx_to_local0, cand_fp_all0, device)
        bz_100 = {mid: bz_raw[mid] + 1.00 * bsum_e[mid] for mid in mol_ids_e}
        f_cal100 = {mid: 0.65 * _zscore_np(bz_100[mid]) + 0.35 * _zscore_np(cos_m[mid]) for mid in mol_ids_e}
        fused_enp_maps[mname] = f_cal100
        rec = {
            "bz_raw": _ev_enp_rdkit(bz_raw, f"{mname}_raw"),
            "bz_c100": _ev_enp_rdkit(bz_100, f"{mname}_c100"),
            "cos": _ev_enp_rdkit(cos_m, f"{mname}_cos"),
            "fused_cal100": _ev_enp_rdkit(f_cal100, f"{mname}_fused"),
        }
        results["val_enveda_np_multifold"][mname] = rec
        print(
            f"  [Standalone] {mname:12s} | raw={rec['bz_raw']['mrr25']:.4f} | "
            f"z+1.00={rec['bz_c100']['mrr25']:.4f} (H1={rec['bz_c100']['hit1']:.4f} "
            f"H25={rec['bz_c100']['hit25']:.4f} neg={rec['bz_c100']['modes']['neg_only']['mrr25']:.4f} "
            f"dual={rec['bz_c100']['modes']['dual_mode']['mrr25']:.4f}) | "
            f"COS={rec['cos']['mrr25']:.4f} | FUSED={rec['fused_cal100']['mrr25']:.4f}",
            flush=True,
        )

    # Compare 3f vs 5f DreaMS in STRICTLY 0%-LEAK (S2F0 + UMS0 + DR + FPNet_f0) AND raw multi-fold
    if has_all5:
        z_s2f0_n = _gstd(s2f_enp_z[0], 1.00)
        z_ums0_n = _gstd(ums_enp_z[0], 1.00)
        z_s2f_n = _gstd(z_s2f_5f, 1.00)
        z_ums_n = _gstd(z_ums_3f, 1.00)
        z_dr3_n = _gstd(z_dr_3f, 1.00)
        z_dr5_n = _gstd(z_dr_all, 1.00)
        z_fp_n = _gstd(z_fpnet_f0, 0.0)

        strict_sp_specs: list[tuple[str, np.ndarray]] = [
            ("0.70*S2F0 + 0.30*UMS0", 0.70 * z_s2f0_n + 0.30 * z_ums0_n),
            ("0.75*S2F0 + 0.25*3fDR", 0.75 * z_s2f0_n + 0.25 * z_dr3_n),
            ("0.75*S2F0 + 0.25*5fDR", 0.75 * z_s2f0_n + 0.25 * z_dr5_n),
            ("0.50*S2F0 + 0.50*3fDR", 0.50 * z_s2f0_n + 0.50 * z_dr3_n),
            ("0.50*S2F0 + 0.50*5fDR", 0.50 * z_s2f0_n + 0.50 * z_dr5_n),
            ("0.40*3fDR + 0.60*FPNet_f0", 0.40 * z_dr3_n + 0.60 * z_fp_n),
            ("0.40*5fDR + 0.60*FPNet_f0", 0.40 * z_dr5_n + 0.60 * z_fp_n),
            ("0.30*S2F0 + 0.15*UMS0 + 0.55*FPNet_f0", 0.30 * z_s2f0_n + 0.15 * z_ums0_n + 0.55 * z_fp_n),
            ("0.30*S2F0 + 0.15*3fDR + 0.55*FPNet_f0", 0.30 * z_s2f0_n + 0.15 * z_dr3_n + 0.55 * z_fp_n),
            ("0.30*S2F0 + 0.15*5fDR + 0.55*FPNet_f0", 0.30 * z_s2f0_n + 0.15 * z_dr5_n + 0.55 * z_fp_n),
            ("0.25*S2F0 + 0.20*3fDR + 0.55*FPNet_f0", 0.25 * z_s2f0_n + 0.20 * z_dr3_n + 0.55 * z_fp_n),
            ("0.25*S2F0 + 0.20*5fDR + 0.55*FPNet_f0", 0.25 * z_s2f0_n + 0.20 * z_dr5_n + 0.55 * z_fp_n),
            ("0.28*S2F0+0.12*UMS0+0.05*3fDR+0.55*FPN", 0.28 * z_s2f0_n + 0.12 * z_ums0_n + 0.05 * z_dr3_n + 0.55 * z_fp_n),
            ("0.28*S2F0+0.12*UMS0+0.05*5fDR+0.55*FPN", 0.28 * z_s2f0_n + 0.12 * z_ums0_n + 0.05 * z_dr5_n + 0.55 * z_fp_n),
            ("0.25*S2F0+0.10*UMS0+0.10*3fDR+0.55*FPN", 0.25 * z_s2f0_n + 0.10 * z_ums0_n + 0.10 * z_dr3_n + 0.55 * z_fp_n),
            ("0.25*S2F0+0.10*UMS0+0.10*5fDR+0.55*FPN", 0.25 * z_s2f0_n + 0.10 * z_ums0_n + 0.10 * z_dr5_n + 0.55 * z_fp_n),
            ("0.25*S2F0+0.08*UMS0+0.12*3fDR+0.55*FPN", 0.25 * z_s2f0_n + 0.08 * z_ums0_n + 0.12 * z_dr3_n + 0.55 * z_fp_n),
            ("0.25*S2F0+0.08*UMS0+0.12*5fDR+0.55*FPN", 0.25 * z_s2f0_n + 0.08 * z_ums0_n + 0.12 * z_dr5_n + 0.55 * z_fp_n),
            ("0.22*S2F0+0.08*UMS0+0.15*5fDR+0.55*FPN", 0.22 * z_s2f0_n + 0.08 * z_ums0_n + 0.15 * z_dr5_n + 0.55 * z_fp_n),
            ("0.25*S2F0+0.10*UMS0+0.15*5fDR+0.50*FPN", 0.25 * z_s2f0_n + 0.10 * z_ums0_n + 0.15 * z_dr5_n + 0.50 * z_fp_n),
        ]
        print("\n  --- STRICTLY 0%-LEAK 4-Way Single-Pass: 3f vs 5f DreaMS (val_enveda_np, RDKit Verified) ---", flush=True)
        for name, Z in strict_sp_specs:
            bz_m, _ = score_bz_and_bsum(mol_ids_e, Z, by_mol_e, cidx_to_local0, cand_fp_all0, device)
            det = _ev_enp_rdkit(bz_m, f"strict_{name}")
            results["val_enveda_np_strict0leak_4way_rdkit"][name] = det
            print(
                f"  {name:42s} | MRR25={det['mrr25']:.4f} (rd={det['rdkit_mrr25']:.4f}) | "
                f"H1={det['hit1']:.4f} H5={det['hit5']:.4f} H25={det['hit25']:.4f} | "
                f"pos={det['modes']['pos_only']['mrr25']:.4f} neg={det['modes']['neg_only']['mrr25']:.4f} "
                f"dual={det['modes']['dual_mode']['mrr25']:.4f}",
                flush=True,
            )

        fs0 = fused_enp_maps["s2f_v2_f0"]
        fu0 = fused_enp_maps["ums_v2_f0"]
        fd3 = fused_enp_maps["dreams_3f"]
        fd5 = fused_enp_maps["dreams_5f"]
        strict_fused_specs = [
            ("2fam FUSED (65*S2F0 + 35*UMS0)", {mid: 0.65 * _zscore_np(fs0[mid]) + 0.35 * _zscore_np(fu0[mid]) for mid in mol_ids_e}),
            ("2fam FUSED (50*S2F0 + 50*3fDR)", {mid: 0.50 * _zscore_np(fs0[mid]) + 0.50 * _zscore_np(fd3[mid]) for mid in mol_ids_e}),
            ("2fam FUSED (50*S2F0 + 50*5fDR)", {mid: 0.50 * _zscore_np(fs0[mid]) + 0.50 * _zscore_np(fd5[mid]) for mid in mol_ids_e}),
            ("3fam FUSED (45*S2F0 + 20*UMS0 + 35*3fDR)", {mid: 0.45 * _zscore_np(fs0[mid]) + 0.20 * _zscore_np(fu0[mid]) + 0.35 * _zscore_np(fd3[mid]) for mid in mol_ids_e}),
            ("3fam FUSED (45*S2F0 + 20*UMS0 + 35*5fDR)", {mid: 0.45 * _zscore_np(fs0[mid]) + 0.20 * _zscore_np(fu0[mid]) + 0.35 * _zscore_np(fd5[mid]) for mid in mol_ids_e}),
            ("3fam FUSED (40*S2F0 + 20*UMS0 + 40*3fDR)", {mid: 0.40 * _zscore_np(fs0[mid]) + 0.20 * _zscore_np(fu0[mid]) + 0.40 * _zscore_np(fd3[mid]) for mid in mol_ids_e}),
            ("3fam FUSED (40*S2F0 + 20*UMS0 + 40*5fDR)", {mid: 0.40 * _zscore_np(fs0[mid]) + 0.20 * _zscore_np(fu0[mid]) + 0.40 * _zscore_np(fd5[mid]) for mid in mol_ids_e}),
            ("3fam FUSED (35*S2F0 + 20*UMS0 + 45*3fDR)", {mid: 0.35 * _zscore_np(fs0[mid]) + 0.20 * _zscore_np(fu0[mid]) + 0.45 * _zscore_np(fd3[mid]) for mid in mol_ids_e}),
            ("3fam FUSED (35*S2F0 + 20*UMS0 + 45*5fDR)", {mid: 0.35 * _zscore_np(fs0[mid]) + 0.20 * _zscore_np(fu0[mid]) + 0.45 * _zscore_np(fd5[mid]) for mid in mol_ids_e}),
        ]
        print("\n  --- STRICTLY 0%-LEAK 3-Family Neural FUSED(cal): 3f vs 5f DreaMS (val_enveda_np, RDKit Verified) ---", flush=True)
        for name, smap in strict_fused_specs:
            det = _ev_enp_rdkit(smap, f"strict_fused_{name}")
            results["val_enveda_np_strict0leak_fused_rdkit"][name] = det
            print(
                f"  {name:44s} | MRR25={det['mrr25']:.4f} (rd={det['rdkit_mrr25']:.4f}) | "
                f"H1={det['hit1']:.4f} H5={det['hit5']:.4f} H25={det['hit25']:.4f} | "
                f"pos={det['modes']['pos_only']['mrr25']:.4f} neg={det['modes']['neg_only']['mrr25']:.4f} "
                f"dual={det['modes']['dual_mode']['mrr25']:.4f}",
                flush=True,
            )

        sp_ens_specs: list[tuple[str, np.ndarray]] = [
            ("FPNet_f0 (solo)", z_fp_n),
            ("3f_UMS_v2 (solo cal)", z_ums_n),
            ("3f_DreaMS (solo cal)", z_dr3_n),
            ("5f_DreaMS (solo cal)", z_dr5_n),
            ("5f_S2F_v2 (solo cal)", z_s2f_n),
            # Neural-only single-pass (3f vs 5f DreaMS)
            ("0.70*5fS2F + 0.30*3fUMS", 0.70 * z_s2f_n + 0.30 * z_ums_n),
            ("0.60*5fS2F + 0.40*3fDR", 0.60 * z_s2f_n + 0.40 * z_dr3_n),
            ("0.60*5fS2F + 0.40*5fDR", 0.60 * z_s2f_n + 0.40 * z_dr5_n),
            ("0.50*5fS2F + 0.50*5fDR", 0.50 * z_s2f_n + 0.50 * z_dr5_n),
            ("0.60*5fS2F + 0.20*3fUMS + 0.20*3fDR", 0.60 * z_s2f_n + 0.20 * z_ums_n + 0.20 * z_dr3_n),
            ("0.60*5fS2F + 0.20*3fUMS + 0.20*5fDR", 0.60 * z_s2f_n + 0.20 * z_ums_n + 0.20 * z_dr5_n),
            ("0.55*5fS2F + 0.20*3fUMS + 0.25*5fDR", 0.55 * z_s2f_n + 0.20 * z_ums_n + 0.25 * z_dr5_n),
            ("0.50*5fS2F + 0.20*3fUMS + 0.30*3fDR", 0.50 * z_s2f_n + 0.20 * z_ums_n + 0.30 * z_dr3_n),
            ("0.50*5fS2F + 0.20*3fUMS + 0.30*5fDR", 0.50 * z_s2f_n + 0.20 * z_ums_n + 0.30 * z_dr5_n),
            ("0.50*5fS2F + 0.25*3fUMS + 0.25*5fDR", 0.50 * z_s2f_n + 0.25 * z_ums_n + 0.25 * z_dr5_n),
            # 2-way & 3-way with FPNet_f0
            ("0.45*5fS2F + 0.55*FPNet_f0", 0.45 * z_s2f_n + 0.55 * z_fp_n),
            ("0.45*5fDR + 0.55*FPNet_f0", 0.45 * z_dr5_n + 0.55 * z_fp_n),
            ("0.30*5fS2F + 0.15*3fUMS + 0.55*FPNet", 0.30 * z_s2f_n + 0.15 * z_ums_n + 0.55 * z_fp_n),
            ("0.30*5fS2F + 0.15*3fDR + 0.55*FPNet", 0.30 * z_s2f_n + 0.15 * z_dr3_n + 0.55 * z_fp_n),
            ("0.30*5fS2F + 0.15*5fDR + 0.55*FPNet", 0.30 * z_s2f_n + 0.15 * z_dr5_n + 0.55 * z_fp_n),
            ("0.35*5fS2F + 0.15*5fDR + 0.50*FPNet", 0.35 * z_s2f_n + 0.15 * z_dr5_n + 0.50 * z_fp_n),
            # 4-way single-pass: 3f DreaMS vs 5f DreaMS head-to-head across identical weight configs
            ("0.28*5fS2F+0.12*3fUMS+0.05*3fDR+0.55*FPN", 0.28 * z_s2f_n + 0.12 * z_ums_n + 0.05 * z_dr3_n + 0.55 * z_fp_n),
            ("0.28*5fS2F+0.12*3fUMS+0.05*5fDR+0.55*FPN", 0.28 * z_s2f_n + 0.12 * z_ums_n + 0.05 * z_dr5_n + 0.55 * z_fp_n),
            ("0.25*5fS2F+0.10*3fUMS+0.10*3fDR+0.55*FPN", 0.25 * z_s2f_n + 0.10 * z_ums_n + 0.10 * z_dr3_n + 0.55 * z_fp_n),
            ("0.25*5fS2F+0.10*3fUMS+0.10*5fDR+0.55*FPN", 0.25 * z_s2f_n + 0.10 * z_ums_n + 0.10 * z_dr5_n + 0.55 * z_fp_n),
            ("0.22*5fS2F+0.10*3fUMS+0.13*5fDR+0.55*FPN", 0.22 * z_s2f_n + 0.10 * z_ums_n + 0.13 * z_dr5_n + 0.55 * z_fp_n),
            ("0.28*5fS2F+0.10*3fUMS+0.12*3fDR+0.50*FPN", 0.28 * z_s2f_n + 0.10 * z_ums_n + 0.12 * z_dr3_n + 0.50 * z_fp_n),
            ("0.28*5fS2F+0.10*3fUMS+0.12*5fDR+0.50*FPN", 0.28 * z_s2f_n + 0.10 * z_ums_n + 0.12 * z_dr5_n + 0.50 * z_fp_n),
            ("0.25*5fS2F+0.10*3fUMS+0.15*3fDR+0.50*FPN", 0.25 * z_s2f_n + 0.10 * z_ums_n + 0.15 * z_dr3_n + 0.50 * z_fp_n),
            ("0.25*5fS2F+0.10*3fUMS+0.15*5fDR+0.50*FPN", 0.25 * z_s2f_n + 0.10 * z_ums_n + 0.15 * z_dr5_n + 0.50 * z_fp_n),
            ("0.25*5fS2F+0.12*3fUMS+0.13*5fDR+0.50*FPN", 0.25 * z_s2f_n + 0.12 * z_ums_n + 0.13 * z_dr5_n + 0.50 * z_fp_n),
            ("0.30*5fS2F+0.10*3fUMS+0.10*5fDR+0.50*FPN", 0.30 * z_s2f_n + 0.10 * z_ums_n + 0.10 * z_dr5_n + 0.50 * z_fp_n),
            ("0.25*5fS2F+0.15*3fUMS+0.15*3fDR+0.45*FPN", 0.25 * z_s2f_n + 0.15 * z_ums_n + 0.15 * z_dr3_n + 0.45 * z_fp_n),
            ("0.25*5fS2F+0.15*3fUMS+0.15*5fDR+0.45*FPN", 0.25 * z_s2f_n + 0.15 * z_ums_n + 0.15 * z_dr5_n + 0.45 * z_fp_n),
            ("0.30*5fS2F+0.10*3fUMS+0.15*3fDR+0.45*FPN", 0.30 * z_s2f_n + 0.10 * z_ums_n + 0.15 * z_dr3_n + 0.45 * z_fp_n),
            ("0.30*5fS2F+0.10*3fUMS+0.15*5fDR+0.45*FPN", 0.30 * z_s2f_n + 0.10 * z_ums_n + 0.15 * z_dr5_n + 0.45 * z_fp_n),
            ("0.30*5fS2F+0.15*3fUMS+0.15*5fDR+0.40*FPN", 0.30 * z_s2f_n + 0.15 * z_ums_n + 0.15 * z_dr5_n + 0.40 * z_fp_n),
        ]

        print("\n  --- Multi-Fold 4-Way Single-Pass PubChem/VT0 Ensembles: 3f vs 5f DreaMS (val_enveda_np, RDKit Verified) ---", flush=True)
        for name, Z in sp_ens_specs:
            bz_m, _ = score_bz_and_bsum(mol_ids_e, Z, by_mol_e, cidx_to_local0, cand_fp_all0, device)
            det = _ev_enp_rdkit(bz_m, name)
            results["val_enveda_np_4way_singlepass_rdkit"][name] = det
            print(
                f"  {name:42s} | MRR25={det['mrr25']:.4f} (rd={det['rdkit_mrr25']:.4f}) | "
                f"H1={det['hit1']:.4f} H5={det['hit5']:.4f} H25={det['hit25']:.4f} | "
                f"pos={det['modes']['pos_only']['mrr25']:.4f} neg={det['modes']['neg_only']['mrr25']:.4f} "
                f"dual={det['modes']['dual_mode']['mrr25']:.4f}",
                flush=True,
            )

        print("\n  --- Multi-Fold 3-Family Neural FUSED(cal): 3f vs 5f DreaMS (val_enveda_np, RDKit Verified) ---", flush=True)
        fs = fused_enp_maps["s2f_v2_5f"]
        fu = fused_enp_maps["ums_v2_3f"]
        fd3 = fused_enp_maps["dreams_3f"]
        fd5 = fused_enp_maps["dreams_5f"]
        fused_specs = [
            ("5f_S2F_v2 FUSED (solo)", fs),
            ("3f_UMS_v2 FUSED (solo)", fu),
            ("3f_DreaMS FUSED (solo)", fd3),
            ("5f_DreaMS FUSED (solo)", fd5),
            ("2fam FUSED (65*5fS2F + 35*3fUMS)", {mid: 0.65 * _zscore_np(fs[mid]) + 0.35 * _zscore_np(fu[mid]) for mid in mol_ids_e}),
            ("2fam FUSED (60*5fS2F + 40*3fDR)", {mid: 0.60 * _zscore_np(fs[mid]) + 0.40 * _zscore_np(fd3[mid]) for mid in mol_ids_e}),
            ("2fam FUSED (60*5fS2F + 40*5fDR)", {mid: 0.60 * _zscore_np(fs[mid]) + 0.40 * _zscore_np(fd5[mid]) for mid in mol_ids_e}),
            ("3fam FUSED (55*5fS2F + 25*3fUMS + 20*3fDR)", {mid: 0.55 * _zscore_np(fs[mid]) + 0.25 * _zscore_np(fu[mid]) + 0.20 * _zscore_np(fd3[mid]) for mid in mol_ids_e}),
            ("3fam FUSED (55*5fS2F + 25*3fUMS + 20*5fDR)", {mid: 0.55 * _zscore_np(fs[mid]) + 0.25 * _zscore_np(fu[mid]) + 0.20 * _zscore_np(fd5[mid]) for mid in mol_ids_e}),
            ("3fam FUSED (50*5fS2F + 25*3fUMS + 25*3fDR)", {mid: 0.50 * _zscore_np(fs[mid]) + 0.25 * _zscore_np(fu[mid]) + 0.25 * _zscore_np(fd3[mid]) for mid in mol_ids_e}),
            ("3fam FUSED (50*5fS2F + 25*3fUMS + 25*5fDR)", {mid: 0.50 * _zscore_np(fs[mid]) + 0.25 * _zscore_np(fu[mid]) + 0.25 * _zscore_np(fd5[mid]) for mid in mol_ids_e}),
            ("3fam FUSED (45*5fS2F + 25*3fUMS + 30*3fDR)", {mid: 0.45 * _zscore_np(fs[mid]) + 0.25 * _zscore_np(fu[mid]) + 0.30 * _zscore_np(fd3[mid]) for mid in mol_ids_e}),
            ("3fam FUSED (45*5fS2F + 25*3fUMS + 30*5fDR)", {mid: 0.45 * _zscore_np(fs[mid]) + 0.25 * _zscore_np(fu[mid]) + 0.30 * _zscore_np(fd5[mid]) for mid in mol_ids_e}),
            ("3fam FUSED (40*5fS2F + 25*3fUMS + 35*5fDR)", {mid: 0.40 * _zscore_np(fs[mid]) + 0.25 * _zscore_np(fu[mid]) + 0.35 * _zscore_np(fd5[mid]) for mid in mol_ids_e}),
        ]
        for name, smap in fused_specs:
            det = _ev_enp_rdkit(smap, name)
            results["val_enveda_np_3family_fused_rdkit"][name] = det
            print(
                f"  {name:44s} | MRR25={det['mrr25']:.4f} (rd={det['rdkit_mrr25']:.4f}) | "
                f"H1={det['hit1']:.4f} H5={det['hit5']:.4f} H25={det['hit25']:.4f} | "
                f"pos={det['modes']['pos_only']['mrr25']:.4f} neg={det['modes']['neg_only']['mrr25']:.4f} "
                f"dual={det['modes']['dual_mode']['mrr25']:.4f}",
                flush=True,
            )

    # ------------------------------------------------------------------
    # PART 5: Cross-Fold & Cross-Family Correlations (val_enveda_np & test.parquet 400)
    # ------------------------------------------------------------------
    ens_dr_test = np.mean([dr_test_z[k] for k in folds], axis=0)
    ens_s2f_test = np.mean(s2f_test_z, axis=0)
    ens_ums_test = np.mean(ums_test_z, axis=0)

    cross_enp = {
        f"r_f{i}_f{j}": _r(dr_enp_z[i], dr_enp_z[j])
        for idx, i in enumerate(folds)
        for j in folds[idx + 1 :]
    }
    cross_test = {
        f"r_f{i}_f{j}": _r(dr_test_z[i], dr_test_z[j])
        for idx, i in enumerate(folds)
        for j in folds[idx + 1 :]
    }

    corrs = {
        "val_enveda_np_250": {
            "dreams_cross_fold": cross_enp,
            "cross_family_multifold": {
                f"r_{len(folds)}fDreaMS_vs_5fS2Fv2": _r(z_dr_all, z_s2f_5f),
                f"r_{len(folds)}fDreaMS_vs_3fUMSv2": _r(z_dr_all, z_ums_3f),
                f"r_{len(folds)}fDreaMS_vs_FPNet_f0": _r(z_dr_all, z_fpnet_f0),
                "r_3fUMSv2_vs_5fS2Fv2": _r(z_ums_3f, z_s2f_5f),
                "r_5fS2Fv2_vs_FPNet_f0": _r(z_s2f_5f, z_fpnet_f0),
                "r_3fUMSv2_vs_FPNet_f0": _r(z_ums_3f, z_fpnet_f0),
            },
        },
        "test_parquet_400": {
            "dreams_cross_fold": cross_test,
            "cross_family_multifold": {
                f"r_{len(folds)}fDreaMS_vs_5fS2Fv2": _r(ens_dr_test, ens_s2f_test),
                f"r_{len(folds)}fDreaMS_vs_3fUMSv2": _r(ens_dr_test, ens_ums_test),
                "r_3fUMSv2_vs_5fS2Fv2": _r(ens_ums_test, ens_s2f_test),
            },
            "cross_family_per_dreams_fold": {
                f"r_dreams_f{k}_vs_5fS2Fv2": _r(dr_test_z[k], ens_s2f_test) for k in folds
            },
        },
    }
    results["correlations"] = corrs
    results["test_400_audit"] = {
        "n_test_mols": 400,
        f"dreams_{len(folds)}f_logit_mean": round(float(ens_dr_test.mean()), 4),
        f"dreams_{len(folds)}f_logit_std": round(float(ens_dr_test.std()), 4),
        f"dreams_{len(folds)}f_all_finite": bool(np.isfinite(ens_dr_test).all()),
        f"dreams_{len(folds)}f_q_all_finite": bool(all(np.isfinite(dr_test_q[k]).all() for k in folds)),
        f"total_{len(folds)}fold_size_mb": round(total_dr_mb, 2),
        f"total_{len(folds)}fold_fp16_ms": round(total_dr_ms, 2),
    }

    print(f"\n=== CORRELATIONS & TEST-400 AUDIT ===\n{json.dumps(corrs, indent=2)}", flush=True)

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[done] Saved {len(folds)}-fold DreaMS-10226 benchmark to {args.out_json} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
