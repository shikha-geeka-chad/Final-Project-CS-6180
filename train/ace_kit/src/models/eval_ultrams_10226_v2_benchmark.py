#!/usr/bin/env python3
"""Comprehensive Head-to-Head & Ensemble Benchmark for UltraMS-10226 v2 (+ExtLib-Mega-Clean, mask=True).

Modes:
  --mode fold0 : Fold-0 Gate Check vs UltraMS-10226 v1 (mask=True & mask=False) on
                 val_enveda_np (n=250), val_fold0_np (n=1,000), val_fold0_timstof (n=500),
                 PLUS 2-family & 3-way 10,226-bit ensembles (Spec2FP-10226 v2 + UltraMS-10226 v2 + FPNet_f0)
                 on val_enveda_np (verified via cv_eval.py).
  --mode all3  : Full 3-fold audit (Folds 0, 1, 2) vs v1 (mask=True & mask=False),
                 3-fold checkpoint verification, and 3-fold UltraMS-10226 v2 ensemble stats.
"""

from __future__ import annotations

import argparse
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
from eval_spec2fp_10226_v2_benchmark import (
    OFFSETS,
    align_npz,
    compute_detailed_metrics,
    load_cand_cos_map,
    score_bz_and_bsum,
)
from fp_10226_spec import FP_SELECTED_BITS, unpack_fp_10226_torch
from train_spec2fp_10226 import (
    BENCH_DIR,
    CAND_FP10226_PATH,
    PACKED_DIR,
    PANEL_LOGITS_PATH,
    VAL_BENCHMARKS,
    VAL_CANDS_PATH,
    CandidateCatalog10226,
    GPUFP10226Unpacker,
    PackedDataStore10226,
    _zscore_np,
    build_adduct_tables,
    build_eval_suite,
)
from train_spec2fp_10226_v2 import evaluate_model_v2
from train_ultrams_10226 import UltraMS10226
from train_ultrams_10226_v2 import verify_ultrams_fp16_checkpoint

UMS_V1_ROOT = "/workspace/casmi26/checkpoints/ultrams_10226"
UMS_V2_ROOT = "/workspace/casmi26/checkpoints/ultrams_10226_v2"
S2F_V2_ROOT = "/workspace/casmi26/checkpoints/spec2fp_10226_v2"


@torch.no_grad()
def run_live_ultrams_eval(
    ckpt_path: str,
    val_fold: int,
    mask_domain_shortcuts: bool,
    device: torch.device,
    train_store: PackedDataStore10226,
    eval_splits: dict[str, dict[str, Any]],
    val_cache: dict[str, Any],
    unpacker: GPUFP10226Unpacker,
    adduct_tables: tuple[np.ndarray, np.ndarray, np.ndarray, int],
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, np.ndarray]]]:
    """Run live UltraMS10226 inference on eval_splits -> returns (logits_by_split, cos_by_split)."""
    adduct_mult, adduct_off, adduct_chg, adduct_vocab_size = adduct_tables
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
    sd_f32 = {k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}

    model = UltraMS10226(
        adduct_vocab_size=adduct_vocab_size,
        adduct_mult=adduct_mult,
        adduct_off=adduct_off,
        adduct_chg=adduct_chg,
        use_grad_checkpoint=False,
        eval_spec_chunk=256,
        mask_domain_shortcuts=mask_domain_shortcuts,
    ).to(device)
    model.load_state_dict(sd_f32, strict=True)
    model.eval()

    cand_fp_packed_all = val_cache["fp_packed"]
    cidx_to_local = val_cache["cidx_to_local"]
    n_u = len(cand_fp_packed_all)
    emb_chunks = []
    for i0 in range(0, n_u, 2048):
        i1 = min(n_u, i0 + 2048)
        fp_b = unpacker(torch.from_numpy(cand_fp_packed_all[i0:i1]).to(device))
        m_b = torch.from_numpy(val_cache["exact_mass"][i0:i1]).to(device)
        f_b = torch.from_numpy(val_cache["formula_feat"][i0:i1]).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            e_b = model.encode_molecules(fp_b, m_b, f_b)
        emb_chunks.append(e_b.float().cpu().numpy())
    cand_emb_all = np.concatenate(emb_chunks, axis=0)

    logits_out: dict[str, np.ndarray] = {}
    cos_out: dict[str, dict[str, np.ndarray]] = {}
    for bname, sp in eval_splits.items():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            fp_logits, q_spec, _ = model.forward_spectra_to_mol(sp["batch"])
        z_np = fp_logits.float().cpu().numpy()
        q_np = q_spec.float().cpu().numpy()
        logits_out[bname] = z_np
        cos_map: dict[str, np.ndarray] = {}
        for mi, mid in enumerate(sp["mol_ids"]):
            mdf = sp["by_mol"][(mid,)]
            lids = np.array([cidx_to_local[int(ci)] for ci in mdf["cand_idx"].to_list()], dtype=np.int64)
            cos_map[mid] = (cand_emb_all[lids] @ q_np[mi]).astype(np.float64)
        cos_out[bname] = cos_map

    del model
    torch.cuda.empty_cache()
    return logits_out, cos_out


def run_fold0_gate_check(device: torch.device) -> dict[str, Any]:
    t0 = time.time()
    adduct_tables = build_adduct_tables(PACKED_DIR)
    train_store = PackedDataStore10226(PACKED_DIR, val_fold=0)
    catalog = CandidateCatalog10226()
    eval_splits, val_cache = build_eval_suite(train_store, catalog, 0, device)
    unpacker = GPUFP10226Unpacker().to(device)

    # Live inference for UltraMS v1 (mask=True and mask=False) so order matches eval_splits exactly
    v1_ckpt = os.path.join(UMS_V1_ROOT, "fold0", "best_ema_fp16.pt")
    v2_ckpt = os.path.join(UMS_V2_ROOT, "fold0", "best_ema_fp16.pt")

    z_v1_m0, cos_v1_m0 = run_live_ultrams_eval(
        v1_ckpt, 0, False, device, train_store, eval_splits, val_cache, unpacker, adduct_tables
    )
    z_v1_m1, cos_v1_m1 = run_live_ultrams_eval(
        v1_ckpt, 0, True, device, train_store, eval_splits, val_cache, unpacker, adduct_tables
    )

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

        z_v2, _ = align_npz(os.path.join(UMS_V2_ROOT, "fold0", f"oof_preds_{bname}.npz"), mol_ids)
        cos_v2 = load_cand_cos_map(
            os.path.join(UMS_V2_ROOT, "fold0", f"oof_cand_scores_{bname}.parquet"), by_mol, mol_ids
        )
        z_s2f2, _ = align_npz(os.path.join(S2F_V2_ROOT, "fold0", f"oof_preds_{bname}.npz"), mol_ids)
        cos_s2f2 = load_cand_cos_map(
            os.path.join(S2F_V2_ROOT, "fold0", f"oof_cand_scores_{bname}.parquet"), by_mol, mol_ids
        )

        bz_v1_m0, bsum = score_bz_and_bsum(mol_ids, z_v1_m0[bname], by_mol, cidx_to_local, cand_fp_all, device)
        bz_v1_m1, _ = score_bz_and_bsum(mol_ids, z_v1_m1[bname], by_mol, cidx_to_local, cand_fp_all, device)
        bz_v2, _ = score_bz_and_bsum(mol_ids, z_v2, by_mol, cidx_to_local, cand_fp_all, device)
        bz_s2f2, _ = score_bz_and_bsum(mol_ids, z_s2f2, by_mol, cidx_to_local, cand_fp_all, device)

        sp = {
            "mol_ids": mol_ids,
            "by_mol": by_mol,
            "modes_by_mol": modes_by_mol,
            "mass_by_mol": mass_by_mol,
            "bsum": bsum,
            "z_v1_m0": z_v1_m0[bname],
            "cos_v1_m0": cos_v1_m0[bname],
            "bz_v1_m0": bz_v1_m0,
            "z_v1_m1": z_v1_m1[bname],
            "cos_v1_m1": cos_v1_m1[bname],
            "bz_v1_m1": bz_v1_m1,
            "z_v2": z_v2,
            "cos_v2": cos_v2,
            "bz_v2": bz_v2,
            "z_s2f2": z_s2f2,
            "cos_s2f2": cos_s2f2,
            "bz_s2f2": bz_s2f2,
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
        splits[bname] = sp

    # Leak-free c* selection on val_fold0_np (n=1,000)
    sp_f0 = splits["val_fold0_np"]
    c_star: dict[str, float] = {}
    for mkey, bz_k in [("v1_m0", "bz_v1_m0"), ("v1_m1", "bz_v1_m1"), ("v2", "bz_v2"), ("s2f2", "bz_s2f2")]:
        best_c, best_m = 0.0, -1.0
        for c in OFFSETS:
            smap = {mid: sp_f0[bz_k][mid] + c * sp_f0["bsum"][mid] for mid in sp_f0["mol_ids"]}
            m = compute_detailed_metrics(sp_f0["by_mol"], sp_f0["mol_ids"], sp_f0["modes_by_mol"], sp_f0["mass_by_mol"], smap)
            if m["mrr25"] > best_m:
                best_m = m["mrr25"]
                best_c = c
        c_star[mkey] = best_c

    results: dict[str, Any] = {
        "c_star_val_fold0_np": c_star,
        "benchmarks": {},
        "ensembles_val_enveda_np": {},
        "correlations": {},
    }
    print(f"\n[cal] Leak-free c* (val_fold0_np n=1000): {c_star}", flush=True)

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
            ("v1_m0", "bz_v1_m0", "cos_v1_m0"),
            ("v1_m1", "bz_v1_m1", "cos_v1_m1"),
            ("v2", "bz_v2", "cos_v2"),
            ("s2f2", "bz_s2f2", "cos_s2f2"),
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
            ("v1_m0", "UltraMS v1 (mask=False)"),
            ("v1_m1", "UltraMS v1 (mask=True) "),
            ("v2",    "UltraMS v2 (mask=True) "),
            ("s2f2",  "Spec2FP v2 (mask=True) "),
        ]:
            r = b_out[mkey]
            print(
                f"  {lbl} | raw={r['bz_raw']['mrr25']:.4f} | z+c*({c_star[mkey]:.2f})={r['bz_cstar']['mrr25']:.4f} "
                f"(H1={r['bz_cstar']['hit1']:.4f}) | COS={r['cos']['mrr25']:.4f} | "
                f"FUSED(cal+1.0)={r['fused_cal100']['mrr25']:.4f} (pos={r['fused_cal100']['modes']['pos_only']['mrr25']:.4f} "
                f"neg={r['fused_cal100']['modes']['neg_only']['mrr25']:.4f} dual={r['fused_cal100']['modes']['dual_mode']['mrr25']:.4f})",
                flush=True,
            )

    # 2-family & 3-family 10,226-bit single-pass ensembles on val_enveda_np (with cv_eval RDKit verification!)
    sp_e = splits["val_enveda_np"]
    mol_ids_e = sp_e["mol_ids"]
    by_mol_e = sp_e["by_mol"]

    def _gstd(z: np.ndarray, c: float = 0.0) -> np.ndarray:
        zc = z + c
        return zc / (float(zc.std()) + 1e-8)

    z_s2f_n = _gstd(sp_e["z_s2f2"], c_star["s2f2"])
    z_u1_n = _gstd(sp_e["z_v1_m1"], c_star["v1_m1"])
    z_u2_n = _gstd(sp_e["z_v2"], c_star["v2"])
    z_fp_n = _gstd(sp_e["z_fpnet_f0"], 0.0)

    ens_specs = [
        ("Spec2FP_v2 (solo cal)", z_s2f_n),
        ("UltraMS_v1_m1 (solo cal)", z_u1_n),
        ("UltraMS_v2 (solo cal)", z_u2_n),
        ("FPNet_f0 (solo)", z_fp_n),
        ("0.70*S2F_v2 + 0.30*UMS_v1", 0.70 * z_s2f_n + 0.30 * z_u1_n),
        ("0.70*S2F_v2 + 0.30*UMS_v2", 0.70 * z_s2f_n + 0.30 * z_u2_n),
        ("0.60*S2F_v2 + 0.40*UMS_v2", 0.60 * z_s2f_n + 0.40 * z_u2_n),
        ("0.40*UMS_v1 + 0.60*FPNet_f0", 0.40 * z_u1_n + 0.60 * z_fp_n),
        ("0.40*UMS_v2 + 0.60*FPNet_f0", 0.40 * z_u2_n + 0.60 * z_fp_n),
        ("0.40*S2F_v2 + 0.60*FPNet_f0", 0.40 * z_s2f_n + 0.60 * z_fp_n),
        ("0.30*S2F_v2 + 0.15*UMS_v1 + 0.55*FPNet_f0", 0.30 * z_s2f_n + 0.15 * z_u1_n + 0.55 * z_fp_n),
        ("0.30*S2F_v2 + 0.15*UMS_v2 + 0.55*FPNet_f0", 0.30 * z_s2f_n + 0.15 * z_u2_n + 0.55 * z_fp_n),
        ("0.30*S2F_v2 + 0.20*UMS_v2 + 0.50*FPNet_f0", 0.30 * z_s2f_n + 0.20 * z_u2_n + 0.50 * z_fp_n),
        ("0.35*S2F_v2 + 0.20*UMS_v2 + 0.45*FPNet_f0", 0.35 * z_s2f_n + 0.20 * z_u2_n + 0.45 * z_fp_n),
        ("0.25*S2F_v2 + 0.25*UMS_v2 + 0.50*FPNet_f0", 0.25 * z_s2f_n + 0.25 * z_u2_n + 0.50 * z_fp_n),
    ]

    print("\n=== val_enveda_np (n=250) SINGLE-PASS 10,226-BIT ENSEMBLES (RDKit cv_eval Verified) ===", flush=True)
    canon_cache: dict[str, tuple[str | None, str | None]] = {}
    for name, Z in ens_specs:
        bz_m, _ = score_bz_and_bsum(mol_ids_e, Z, by_mol_e, cidx_to_local, cand_fp_all, device)
        det = compute_detailed_metrics(by_mol_e, mol_ids_e, sp_e["modes_by_mol"], sp_e["mass_by_mol"], bz_m)
        # Official cv_eval.py verification
        ev_rd = evaluate_reranker_scores(
            "val_enveda_np", bz_m, max_rank=25, verify_with_rdkit=True, canon_cache=canon_cache
        )
        det["rdkit_mrr25"] = round(float(ev_rd["mrr_at_25"]), 4)
        det["rdkit_diff"] = round(abs(det["mrr25"] - float(ev_rd["mrr_at_25"])), 6)
        results["ensembles_val_enveda_np"][name] = det
        print(
            f"  {name:42s} | MRR25={det['mrr25']:.4f} (rdkit={det['rdkit_mrr25']:.4f}) | "
            f"H1={det['hit1']:.4f} H5={det['hit5']:.4f} H25={det['hit25']:.4f} | "
            f"pos={det['modes']['pos_only']['mrr25']:.4f} neg={det['modes']['neg_only']['mrr25']:.4f} "
            f"dual={det['modes']['dual_mode']['mrr25']:.4f}",
            flush=True,
        )

    # Also test 2-family FUSED ensemble (Spec2FP v2 FUSED + UltraMS v2 FUSED) on all 3 Fold-0 splits
    fused_ens: dict[str, Any] = {}
    for bname in VAL_BENCHMARKS:
        sp = splits[bname]
        mol_ids = sp["mol_ids"]
        bsum = sp["bsum"]
        s_s2f = {
            mid: 0.65 * _zscore_np(sp["bz_s2f2"][mid] + c_star["s2f2"] * bsum[mid]) + 0.35 * _zscore_np(sp["cos_s2f2"][mid])
            for mid in mol_ids
        }
        s_u1 = {
            mid: 0.65 * _zscore_np(sp["bz_v1_m1"][mid] + c_star["v1_m1"] * bsum[mid]) + 0.35 * _zscore_np(sp["cos_v1_m1"][mid])
            for mid in mol_ids
        }
        s_u2 = {
            mid: 0.65 * _zscore_np(sp["bz_v2"][mid] + c_star["v2"] * bsum[mid]) + 0.35 * _zscore_np(sp["cos_v2"][mid])
            for mid in mol_ids
        }
        f_v1 = {mid: 0.65 * _zscore_np(s_s2f[mid]) + 0.35 * _zscore_np(s_u1[mid]) for mid in mol_ids}
        f_v2 = {mid: 0.65 * _zscore_np(s_s2f[mid]) + 0.35 * _zscore_np(s_u2[mid]) for mid in mol_ids}
        fused_ens[bname] = {
            "s2f2_solo": compute_detailed_metrics(sp["by_mol"], mol_ids, sp["modes_by_mol"], sp["mass_by_mol"], s_s2f),
            "s2f2_plus_ums_v1_m1": compute_detailed_metrics(sp["by_mol"], mol_ids, sp["modes_by_mol"], sp["mass_by_mol"], f_v1),
            "s2f2_plus_ums_v2": compute_detailed_metrics(sp["by_mol"], mol_ids, sp["modes_by_mol"], sp["mass_by_mol"], f_v2),
        }
        print(
            f"[2-fam FUSED] {bname:18s}: S2F_v2={fused_ens[bname]['s2f2_solo']['mrr25']:.4f} | "
            f"+UMS_v1(m1)={fused_ens[bname]['s2f2_plus_ums_v1_m1']['mrr25']:.4f} | "
            f"+UMS_v2={fused_ens[bname]['s2f2_plus_ums_v2']['mrr25']:.4f}",
            flush=True,
        )
    results["two_family_fused"] = fused_ens

    # Logit correlations (orthogonality check!)
    results["correlations"] = {
        "r_ums_v2_vs_ums_v1_m1_enveda_np": round(float(np.corrcoef(sp_e["z_v2"].ravel(), sp_e["z_v1_m1"].ravel())[0, 1]), 4),
        "r_ums_v2_vs_s2f_v2_enveda_np": round(float(np.corrcoef(sp_e["z_v2"].ravel(), sp_e["z_s2f2"].ravel())[0, 1]), 4),
        "r_ums_v2_vs_fpnet_f0_enveda_np": round(float(np.corrcoef(sp_e["z_v2"].ravel(), sp_e["z_fpnet_f0"].ravel())[0, 1]), 4),
    }
    print(f"[corr] {results['correlations']} | elapsed={time.time() - t0:.1f}s", flush=True)

    out_path = os.path.join(UMS_V2_ROOT, "fold0", "h2h_benchmark_fold0.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[saved] {out_path}", flush=True)
    return results


def run_all3_audit(device: torch.device) -> dict[str, Any]:
    t0 = time.time()
    adduct_tables = build_adduct_tables(PACKED_DIR)
    adduct_mult, adduct_off, adduct_chg, adduct_vocab_size = adduct_tables
    catalog = CandidateCatalog10226()
    unpacker = GPUFP10226Unpacker().to(device)

    out: dict[str, Any] = {"folds": {}, "checkpoints": {}, "test_ensemble": {}}

    for fold in (0, 1, 2):
        v1_ckpt = os.path.join(UMS_V1_ROOT, f"fold{fold}", "best_ema_fp16.pt")
        v2_ckpt = os.path.join(UMS_V2_ROOT, f"fold{fold}", "best_ema_fp16.pt")
        v2_cfg_path = os.path.join(UMS_V2_ROOT, f"fold{fold}", "config.json")
        v2_cfg = json.load(open(v2_cfg_path)) if os.path.exists(v2_cfg_path) else {}

        ver = verify_ultrams_fp16_checkpoint(
            v2_ckpt, adduct_vocab_size, adduct_mult, adduct_off, adduct_chg, v2_cfg
        )
        out["checkpoints"][f"fold{fold}"] = ver

        train_store = PackedDataStore10226(PACKED_DIR, val_fold=fold)
        eval_splits, val_cache = build_eval_suite(train_store, catalog, fold, device)

        z_v1_m0, cos_v1_m0 = run_live_ultrams_eval(
            v1_ckpt, fold, False, device, train_store, eval_splits, val_cache, unpacker, adduct_tables
        )
        z_v1_m1, cos_v1_m1 = run_live_ultrams_eval(
            v1_ckpt, fold, True, device, train_store, eval_splits, val_cache, unpacker, adduct_tables
        )

        cand_fp_all = val_cache["fp_packed"]
        cidx_to_local = val_cache["cidx_to_local"]
        fold_res: dict[str, Any] = {}

        for bname, sp0 in eval_splits.items():
            mol_ids = sp0["mol_ids"]
            by_mol = sp0["by_mol"]
            modes = sp0["modes_by_mol"]
            masses = {mid: float(train_store.mol_exact_mass[mi]) for mid, mi in zip(mol_ids, sp0["mol_idxs"].tolist())}

            z_v2, _ = align_npz(os.path.join(UMS_V2_ROOT, f"fold{fold}", f"oof_preds_{bname}.npz"), mol_ids)
            cos_v2 = load_cand_cos_map(
                os.path.join(UMS_V2_ROOT, f"fold{fold}", f"oof_cand_scores_{bname}.parquet"), by_mol, mol_ids
            )
            bz_v1_m0, bsum = score_bz_and_bsum(mol_ids, z_v1_m0[bname], by_mol, cidx_to_local, cand_fp_all, device)
            bz_v1_m1, _ = score_bz_and_bsum(mol_ids, z_v1_m1[bname], by_mol, cidx_to_local, cand_fp_all, device)
            bz_v2, _ = score_bz_and_bsum(mol_ids, z_v2, by_mol, cidx_to_local, cand_fp_all, device)

            b_res: dict[str, Any] = {}
            for mkey, bz_m, cos_m in [
                ("v1_m0", bz_v1_m0, cos_v1_m0[bname]),
                ("v1_m1", bz_v1_m1, cos_v1_m1[bname]),
                ("v2", bz_v2, cos_v2),
            ]:
                bz100 = {mid: bz_m[mid] + 1.00 * bsum[mid] for mid in mol_ids}
                f_raw = {mid: 0.65 * _zscore_np(bz_m[mid]) + 0.35 * _zscore_np(cos_m[mid]) for mid in mol_ids}
                f_cal100 = {mid: 0.65 * _zscore_np(bz100[mid]) + 0.35 * _zscore_np(cos_m[mid]) for mid in mol_ids}
                b_res[mkey] = {
                    "bz_raw": compute_detailed_metrics(by_mol, mol_ids, modes, masses, bz_m),
                    "bz_c100": compute_detailed_metrics(by_mol, mol_ids, modes, masses, bz100),
                    "cos": compute_detailed_metrics(by_mol, mol_ids, modes, masses, cos_m),
                    "fused_raw": compute_detailed_metrics(by_mol, mol_ids, modes, masses, f_raw),
                    "fused_cal100": compute_detailed_metrics(by_mol, mol_ids, modes, masses, f_cal100),
                }
            fold_res[bname] = b_res
            print(
                f"[Fold {fold}] {bname:18s} | "
                f"v1(m0) b@z={b_res['v1_m0']['bz_raw']['mrr25']:.4f} F100={b_res['v1_m0']['fused_cal100']['mrr25']:.4f} | "
                f"v1(m1) b@z={b_res['v1_m1']['bz_raw']['mrr25']:.4f} F100={b_res['v1_m1']['fused_cal100']['mrr25']:.4f} | "
                f"v2 b@z={b_res['v2']['bz_raw']['mrr25']:.4f} z+1={b_res['v2']['bz_c100']['mrr25']:.4f} "
                f"COS={b_res['v2']['cos']['mrr25']:.4f} F100={b_res['v2']['fused_cal100']['mrr25']:.4f}",
                flush=True,
            )
        out["folds"][f"fold{fold}"] = fold_res

    # 3-Fold Mean Summary across val_fold{0,1,2}_np & val_fold{0,1,2}_timstof
    for kind in ("np", "timstof"):
        agg = {}
        for mkey in ("v1_m0", "v1_m1", "v2"):
            agg[mkey] = {}
            for sc in ("bz_raw", "bz_c100", "cos", "fused_cal100"):
                vals = [out["folds"][f"fold{k}"][f"val_fold{k}_{kind}"][mkey][sc]["mrr25"] for k in (0, 1, 2)]
                agg[mkey][sc] = round(float(np.mean(vals)), 4)
        out[f"mean_3fold_{kind}"] = agg
        print(f"\n[3-FOLD MEAN {kind:7s}] {agg}", flush=True)

    # Test 400-mol 3-fold ensemble consistency & correlation audit
    test_z_v2 = []
    test_q_v2 = []
    for k in (0, 1, 2):
        tp = np.load(os.path.join(UMS_V2_ROOT, f"fold{k}", "test_preds.npz"), allow_pickle=True)
        zl = tp["fp_logits"].astype(np.float32)
        ql = tp["q_spec"].astype(np.float32)
        assert zl.shape == (400, FP_SELECTED_BITS) and np.isfinite(zl).all()
        assert ql.shape == (400, 512) and np.isfinite(ql).all()
        test_z_v2.append(zl)
        test_q_v2.append(ql)
    ens_z_v2 = np.mean(test_z_v2, axis=0)
    pair_corrs = {
        f"r_f{i}_f{j}": round(float(np.corrcoef(test_z_v2[i].ravel(), test_z_v2[j].ravel())[0, 1]), 4)
        for i in range(3) for j in range(i + 1, 3)
    }
    # Compare with Spec2FP-10226 v2 Fold 0-2 mean on test.parquet
    s2f_test_z = [
        np.load(os.path.join(S2F_V2_ROOT, f"fold{k}", "test_preds.npz"), allow_pickle=True)["fp_logits"].astype(np.float32)
        for k in (0, 1, 2)
        if os.path.exists(os.path.join(S2F_V2_ROOT, f"fold{k}", "test_preds.npz"))
    ]
    if s2f_test_z:
        ens_s2f = np.mean(s2f_test_z, axis=0)
        pair_corrs["r_ums_v2_3fold_vs_s2f_v2_test"] = round(
            float(np.corrcoef(ens_z_v2.ravel(), ens_s2f.ravel())[0, 1]), 4
        )
    out["test_ensemble"] = {
        "n_test_mols": 400,
        "ens_logit_mean": round(float(ens_z_v2.mean()), 4),
        "ens_logit_std": round(float(ens_z_v2.std()), 4),
        "correlations": pair_corrs,
    }
    print(f"[test 3-fold] {out['test_ensemble']} | elapsed={time.time() - t0:.1f}s", flush=True)

    out_path = os.path.join(UMS_V2_ROOT, "audit_3fold_full.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[saved] {out_path}", flush=True)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["fold0", "all3"], default="fold0")
    args = p.parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if args.mode == "fold0":
        run_fold0_gate_check(device)
    else:
        run_all3_audit(device)


if __name__ == "__main__":
    main()
