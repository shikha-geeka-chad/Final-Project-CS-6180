#!/usr/bin/env python3
"""Full 5-Fold Ensemble Verification: Spec2FP-10226 v2 (+ExtLib-Mega-Clean) vs v1 vs FPNet.

Evaluates:
  1. Strict fp16 checkpoint audit across all 5 v2 folds (weights_only=True, strict=True, 0 NaN/Inf).
  2. Complete 5-fold Spec2FP-10226 v2 vs v1 5-fold vs Fold-0 standalone vs FPNet fold0_full
     on val_enveda_np (n=250, full ±10 ppm 21,497 cands, official RDKit 2026.03.3 verified),
     across z+c (c in {0.00, 0.75, 1.00, 1.25, 1.50}), COS, FUSED(cal), and FPNet pairs.
  3. 5-fold mean OOF on val_fold{k}_np (n=5x1,000) and val_fold{k}_timstof (n=5x500)
     comparing Spec2FP-10226 v2 vs Spec2FP-10226 v1.
  4. Test-set (n=400) logit correlation audit (v2 5f vs v1 5f, inter-fold consistency).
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
from eval_spec2fp_10226_v2_benchmark import compute_detailed_metrics, score_bz_and_bsum
from train_spec2fp_10226 import (
    BENCH_DIR,
    CAND_FP10226_PATH,
    CATALOG_PATH,
    PACKED_DIR,
    PANEL_LOGITS_PATH,
    VAL_CANDS_PATH,
    GPUFP10226Unpacker,
    Spec2FP10226,
    _zscore_np,
    build_adduct_tables,
    featurize_formulas,
    load_eval_split_tensors,
    verify_fp16_checkpoint,
)

V1_ROOT = "/workspace/casmi26/checkpoints/spec2fp_10226"
V2_ROOT = "/workspace/casmi26/checkpoints/spec2fp_10226_v2"
OUT_JSON = os.path.join(V2_ROOT, "eval_5fold_summary.json")
SWEEP_OFFSETS = (0.00, 0.75, 1.00, 1.25, 1.50)


@torch.no_grad()
def run_checkpoint_on_enveda(
    ckpt_path: str,
    adduct_vocab_size: int,
    adduct_mult: np.ndarray,
    adduct_off: np.ndarray,
    adduct_chg: np.ndarray,
    enveda_batch: dict[str, Any],
    cand_fp_sub: np.ndarray,
    cand_mass_sub: np.ndarray,
    cand_form_sub: np.ndarray,
    by_mol: dict[Any, pl.DataFrame],
    mol_ids: list[str],
    cidx_to_local: dict[int, int],
    unpacker: GPUFP10226Unpacker,
    device: torch.device,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Load fp16 checkpoint (strict=True) and return (fp_logits[N, 10226], cos_map)."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = ckpt.get("config", {})
    sd = ckpt["state_dict"]
    model = Spec2FP10226(
        adduct_vocab_size=adduct_vocab_size,
        adduct_mult=adduct_mult,
        adduct_off=adduct_off,
        adduct_chg=adduct_chg,
        d_model=int(cfg.get("d_model", 512)),
        n_heads=int(cfg.get("n_heads", 8)),
        d_ff=int(cfg.get("d_ff", 1536)),
        n_spec_layers=int(cfg.get("n_spec_layers", 8)),
        n_mol_layers=int(cfg.get("n_mol_layers", 2)),
        dropout=0.0,
        mask_domain_shortcuts=bool(cfg.get("mask_domain_shortcuts", True)),
    ).to(device)
    model.load_state_dict(
        {k: (v.float().to(device) if v.is_floating_point() else v.to(device)) for k, v in sd.items()},
        strict=True,
    )
    model.eval()

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        fp_logits, q_spec, _ = model.forward_spectra_to_mol(enveda_batch)
    fp_logits_np = fp_logits.float().cpu().numpy()
    q_np = q_spec.float().cpu().numpy()

    # Encode unique candidates for COS
    n_u = len(cand_fp_sub)
    emb_chunks: list[np.ndarray] = []
    for i0 in range(0, n_u, 2048):
        i1 = min(n_u, i0 + 2048)
        fp_b = unpacker(torch.from_numpy(cand_fp_sub[i0:i1]).to(device))
        m_b = torch.from_numpy(cand_mass_sub[i0:i1]).to(device)
        f_b = torch.from_numpy(cand_form_sub[i0:i1]).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            e_b = model.encode_molecules(fp_b, m_b, f_b)
        emb_chunks.append(e_b.float().cpu().numpy())
    cand_emb = np.concatenate(emb_chunks, axis=0)

    cos_map: dict[str, np.ndarray] = {}
    for mi, mid in enumerate(mol_ids):
        mdf = by_mol[(mid,)]
        lids = np.array([cidx_to_local[int(ci)] for ci in mdf["cand_idx"].to_list()], dtype=np.int64)
        cos_map[mid] = (cand_emb[lids] @ q_np[mi]).astype(np.float64)

    del model
    torch.cuda.empty_cache()
    return fp_logits_np, cos_map


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    adduct_mult, adduct_off, adduct_chg, adduct_vocab_size = build_adduct_tables(PACKED_DIR)
    unpacker = GPUFP10226Unpacker().to(device)

    results: dict[str, Any] = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "fp16_audits": {},
        "oof_5fold": {"v1": {}, "v2": {}, "means": {}},
        "val_enveda_np": {},
        "test_correlations": {},
    }

    # 1. Strict fp16 verification across all 5 v2 folds
    for k in range(5):
        fp16_path = os.path.join(V2_ROOT, f"fold{k}", "best_ema_fp16.pt")
        cfg = json.load(open(os.path.join(V2_ROOT, f"fold{k}", "config.json")))
        ver = verify_fp16_checkpoint(fp16_path, adduct_vocab_size, adduct_mult, adduct_off, adduct_chg, cfg)
        results["fp16_audits"][f"fold{k}"] = ver
        print(f"[audit] v2 fold{k}: {ver}", flush=True)

    # 2. Aggregate 5-fold OOF on val_fold{k}_np and val_fold{k}_timstof (v1 vs v2)
    def _extract_oof(root: str, is_v2: bool) -> dict[str, Any]:
        per_fold: dict[str, Any] = {}
        for k in range(5):
            s = json.load(open(os.path.join(root, f"fold{k}", "final_summary.json")))
            ev = s["final_eval"]
            bnp = f"val_fold{k}_np"
            btt = f"val_fold{k}_timstof"
            r_np, r_tt = ev[bnp], ev[btt]
            rec = {
                "best_epoch": s["best_epoch"],
                "n_enveda_np_in_train": s.get("n_enveda_np_in_train", -1),
                "np_bz": r_np["cand_bz"]["mrr25"],
                "np_bz_h1": r_np["cand_bz"]["hit1"],
                "np_cos": r_np["cand_cos"]["mrr25"],
                "np_fused_raw": r_np["cand_fused"]["mrr25"],
                "tt_bz": r_tt["cand_bz"]["mrr25"],
                "tt_bz_h1": r_tt["cand_bz"]["hit1"],
                "tt_cos": r_tt["cand_cos"]["mrr25"],
                "tt_fused_raw": r_tt["cand_fused"]["mrr25"],
            }
            if is_v2:
                rec["np_z100"] = r_np["cand_bz_cal_sweep"]["1.00"]["mrr25"]
                rec["np_z125"] = r_np["cand_bz_cal_sweep"]["1.25"]["mrr25"]
                rec["np_z150"] = r_np["cand_bz_cal_sweep"]["1.50"]["mrr25"]
                rec["tt_z100"] = r_tt["cand_bz_cal_sweep"]["1.00"]["mrr25"]
                rec["tt_z125"] = r_tt["cand_bz_cal_sweep"]["1.25"]["mrr25"]
                rec["tt_z150"] = r_tt["cand_bz_cal_sweep"]["1.50"]["mrr25"]
                if "cand_fused_cal100" in r_np:
                    rec["np_fused_cal100"] = r_np["cand_fused_cal100"]["mrr25"]
                    rec["tt_fused_cal100"] = r_tt["cand_fused_cal100"]["mrr25"]
                else:
                    # Fallback if fold0 kept old checkpoint without cand_fused_cal100 in summary
                    rec["np_fused_cal100"] = None
                    rec["tt_fused_cal100"] = None
            per_fold[f"fold{k}"] = rec
        return per_fold

    oof_v1 = _extract_oof(V1_ROOT, is_v2=False)
    oof_v2 = _extract_oof(V2_ROOT, is_v2=True)
    results["oof_5fold"]["v1"] = oof_v1
    results["oof_5fold"]["v2"] = oof_v2

    def _mean_metric(pf: dict[str, Any], key: str) -> float | None:
        vals = [pf[f"fold{k}"][key] for k in range(5) if pf[f"fold{k}"].get(key) is not None]
        return round(float(np.mean(vals)), 4) if len(vals) == 5 else None

    for ver_lbl, pf in [("v1", oof_v1), ("v2", oof_v2)]:
        keys = ["np_bz", "np_bz_h1", "np_cos", "np_fused_raw", "tt_bz", "tt_bz_h1", "tt_cos", "tt_fused_raw"]
        if ver_lbl == "v2":
            keys += ["np_z100", "np_z125", "np_z150", "np_fused_cal100", "tt_z100", "tt_z125", "tt_z150", "tt_fused_cal100"]
        results["oof_5fold"]["means"][ver_lbl] = {k: _mean_metric(pf, k) for k in keys}

    # 3. Prepare val_enveda_np (n=250) + Official RDKit 2026.03.3 verification
    gt = load_val_gt("val_enveda_np")
    enveda_batch, enveda_meta = load_eval_split_tensors("val_enveda_np", device=device, apply_timstof_pos_efix=True)
    mol_ids = enveda_meta["molecule_ids"]
    gt_by_mid = {row[0]: (row[1], row[2], float(row[3])) for row in gt.select(["molecule_id", "canon_ik14", "mode_group", "exact_mass"]).iter_rows()}
    canon_iks = [gt_by_mid[m][0] for m in mol_ids]
    modes_by_mol = {m: gt_by_mid[m][1] for m in mol_ids}
    mass_by_mol = {m: gt_by_mid[m][2] for m in mol_ids}

    vc = pl.read_parquet(
        VAL_CANDS_PATH,
        columns=["val_name", "molecule_id", "cand_idx", "canon_ik14", "same_formula", "is_true"],
    ).filter(pl.col("val_name") == "val_enveda_np")
    by_mol = vc.partition_by("molecule_id", as_dict=True, maintain_order=True)
    u_cidx = np.array(sorted(vc["cand_idx"].unique().to_list()), dtype=np.int64)
    cidx_to_local = {int(ci): i for i, ci in enumerate(u_cidx.tolist())}

    cand_fp_all = np.load(CAND_FP10226_PATH, mmap_mode="r")
    cand_fp_sub = np.ascontiguousarray(cand_fp_all[u_cidx])
    cat = pl.read_parquet(CATALOG_PATH, columns=["cand_idx", "exact_mass", "canon_formula"])
    cand_mass_sub = cat["exact_mass"].to_numpy().astype(np.float32)[u_cidx]
    cand_form_sub = featurize_formulas([cat["canon_formula"][int(ci)] for ci in u_cidx.tolist()])

    # Load FPNet panel logits
    panel = np.load(PANEL_LOGITS_PATH, allow_pickle=True)
    panel_ik2i = {str(k): i for i, k in enumerate(panel["keys"].tolist())}
    p_ord = np.array([panel_ik2i[ik] for ik in canon_iks], dtype=np.int64)
    z_fpnet_f0 = panel["fold0"][p_ord].astype(np.float32)
    z_fpnet_ab = panel["ab"][p_ord].astype(np.float32)

    # Run all 5 v2 folds and all 5 v1 folds on val_enveda_np directly from verified best_ema_fp16.pt
    z_v2_folds: list[np.ndarray] = []
    cos_v2_folds: list[dict[str, np.ndarray]] = []
    z_v1_folds: list[np.ndarray] = []
    cos_v1_folds: list[dict[str, np.ndarray]] = []

    for k in range(5):
        z2, c2 = run_checkpoint_on_enveda(
            os.path.join(V2_ROOT, f"fold{k}", "best_ema_fp16.pt"),
            adduct_vocab_size, adduct_mult, adduct_off, adduct_chg,
            enveda_batch, cand_fp_sub, cand_mass_sub, cand_form_sub,
            by_mol, mol_ids, cidx_to_local, unpacker, device,
        )
        z_v2_folds.append(z2)
        cos_v2_folds.append(c2)

        z1, c1 = run_checkpoint_on_enveda(
            os.path.join(V1_ROOT, f"fold{k}", "best_ema_fp16.pt"),
            adduct_vocab_size, adduct_mult, adduct_off, adduct_chg,
            enveda_batch, cand_fp_sub, cand_mass_sub, cand_form_sub,
            by_mol, mol_ids, cidx_to_local, unpacker, device,
        )
        z_v1_folds.append(z1)
        cos_v1_folds.append(c1)

    z_v2_5f = np.mean(z_v2_folds, axis=0).astype(np.float32)
    z_v1_5f = np.mean(z_v1_folds, axis=0).astype(np.float32)
    cos_v2_5f = {mid: np.mean([c[mid] for c in cos_v2_folds], axis=0) for mid in mol_ids}
    cos_v1_5f = {mid: np.mean([c[mid] for c in cos_v1_folds], axis=0) for mid in mol_ids}

    canon_cache: dict[str, tuple[str | None, str | None]] = {}

    def _eval_smap_rdkit(smap: dict[str, np.ndarray]) -> dict[str, Any]:
        det = compute_detailed_metrics(by_mol, mol_ids, modes_by_mol, mass_by_mol, smap)
        rd = evaluate_reranker_scores("val_enveda_np", smap, max_rank=25, verify_with_rdkit=True, canon_cache=canon_cache)
        det["rdkit_mrr25"] = round(float(rd["mrr_at_25"]), 4)
        det["rdkit_diff"] = round(abs(float(rd["mrr_at_25"]) - det["mrr25"]), 6)
        return det

    def _eval_model_suite(Z: np.ndarray, cos_map: dict[str, np.ndarray]) -> dict[str, Any]:
        bz_raw, bsum = score_bz_and_bsum(mol_ids, Z, by_mol, cidx_to_local, cand_fp_sub, device)
        out: dict[str, Any] = {
            "bz_sweep": {},
            "fused_sweep": {},
            "cos": _eval_smap_rdkit(cos_map),
        }
        for c in SWEEP_OFFSETS:
            bz_c = {mid: bz_raw[mid] + c * bsum[mid] for mid in mol_ids}
            fus_c = {mid: 0.65 * _zscore_np(bz_c[mid]) + 0.35 * _zscore_np(cos_map[mid]) for mid in mol_ids}
            out["bz_sweep"][f"{c:.2f}"] = _eval_smap_rdkit(bz_c)
            out["fused_sweep"][f"{c:.2f}"] = _eval_smap_rdkit(fus_c)
        return out

    enp = results["val_enveda_np"]
    enp["v2_5f"] = _eval_model_suite(z_v2_5f, cos_v2_5f)
    enp["v1_5f"] = _eval_model_suite(z_v1_5f, cos_v1_5f)
    enp["v2_fold0"] = _eval_model_suite(z_v2_folds[0], cos_v2_folds[0])
    enp["v1_fold0"] = _eval_model_suite(z_v1_folds[0], cos_v1_folds[0])

    # Individual folds quick summary (z+1.00, z+1.25, fused_cal100)
    enp["v2_per_fold"] = {}
    enp["v1_per_fold"] = {}
    for k in range(5):
        enp["v2_per_fold"][f"fold{k}"] = _eval_model_suite(z_v2_folds[k], cos_v2_folds[k])
        enp["v1_per_fold"][f"fold{k}"] = _eval_model_suite(z_v1_folds[k], cos_v1_folds[k])

    # FPNet standalone references
    bz_fp0, _ = score_bz_and_bsum(mol_ids, z_fpnet_f0, by_mol, cidx_to_local, cand_fp_sub, device)
    bz_fpab, _ = score_bz_and_bsum(mol_ids, z_fpnet_ab, by_mol, cidx_to_local, cand_fp_sub, device)
    enp["fpnet_fold0"] = _eval_smap_rdkit(bz_fp0)
    enp["fpnet_ab_ref"] = _eval_smap_rdkit(bz_fpab)

    # Single-pass ensembles with FPNet fold0_full
    z_f_n = z_fpnet_f0 / (z_fpnet_f0.std() + 1e-8)
    enp["paired_with_fpnet_fold0"] = {}
    for label, Z_src, c_list in [
        ("v2_5f", z_v2_5f, (0.00, 1.00, 1.25, 1.50)),
        ("v2_fold0", z_v2_folds[0], (0.00, 1.00, 1.25)),
        ("v1_5f", z_v1_5f, (0.00, 1.25, 1.50)),
        ("v1_fold0", z_v1_folds[0], (0.00, 1.50)),
    ]:
        for c in c_list:
            zc = Z_src + c
            zn = zc / (zc.std() + 1e-8)
            for ws in (0.4, 0.5, 0.6):
                wf = round(1.0 - ws, 2)
                smap, _ = score_bz_and_bsum(mol_ids, ws * zn + wf * z_f_n, by_mol, cidx_to_local, cand_fp_sub, device)
                key = f"{label}_z+{c:.2f}_w{ws:.1f}_fpnet_{wf:.1f}"
                enp["paired_with_fpnet_fold0"][key] = _eval_smap_rdkit(smap)

    # 4. Test-set (n=400) logit correlations
    t_v2 = [np.load(os.path.join(V2_ROOT, f"fold{k}", "test_preds.npz"), allow_pickle=True)["fp_logits"].astype(np.float32) for k in range(5)]
    t_v1 = [np.load(os.path.join(V1_ROOT, f"fold{k}", "test_preds.npz"), allow_pickle=True)["fp_logits"].astype(np.float32) for k in range(5)]
    t_v2_5f = np.mean(t_v2, axis=0)
    t_v1_5f = np.mean(t_v1, axis=0)
    pair_rs = [float(np.corrcoef(t_v2[i].ravel(), t_v2[j].ravel())[0, 1]) for i in range(5) for j in range(i + 1, 5)]
    results["test_correlations"] = {
        "test400_r_v2_5f_vs_v1_5f": round(float(np.corrcoef(t_v2_5f.ravel(), t_v1_5f.ravel())[0, 1]), 4),
        "test400_v2_interfold_r_mean": round(float(np.mean(pair_rs)), 4),
        "test400_v2_interfold_r_min": round(float(np.min(pair_rs)), 4),
        "val_enveda_np_r_v2_5f_vs_v1_5f": round(float(np.corrcoef(z_v2_5f.ravel(), z_v1_5f.ravel())[0, 1]), 4),
        "val_enveda_np_r_v2_5f_vs_fpnet_f0": round(float(np.corrcoef(z_v2_5f.ravel(), z_fpnet_f0.ravel())[0, 1]), 4),
    }

    with open(OUT_JSON, "w") as f:
        json.dump(results, f, indent=2)

    # Print executive summary tables
    print("\n" + "=" * 110)
    print("5-FOLD OOF SUMMARY (val_fold{k}_np & val_fold{k}_timstof): Spec2FP-10226 v2 vs v1")
    print("=" * 110)
    for k in range(5):
        r1 = oof_v1[f"fold{k}"]
        r2 = oof_v2[f"fold{k}"]
        print(
            f"  Fold {k} | v1 np(bz={r1['np_bz']:.4f}, fus={r1['np_fused_raw']:.4f}) tt(bz={r1['tt_bz']:.4f}, fus={r1['tt_fused_raw']:.4f}) | "
            f"v2 ep={r2['best_epoch']:2d} np(bz={r2['np_bz']:.4f}, z+1={r2['np_z100']:.4f}, fus_raw={r2['np_fused_raw']:.4f}, fus_cal={r2['np_fused_cal100']}) "
            f"tt(bz={r2['tt_bz']:.4f}, z+1={r2['tt_z100']:.4f}, fus_raw={r2['tt_fused_raw']:.4f}, fus_cal={r2['tt_fused_cal100']})"
        )
    print("  MEANS v1:", results["oof_5fold"]["means"]["v1"])
    print("  MEANS v2:", results["oof_5fold"]["means"]["v2"])

    print("\n" + "=" * 110)
    print("VAL_ENVEDA_NP (n=250, Official RDKit 2026.03.3 Verified)")
    print("=" * 110)
    for tag in ("v1_fold0", "v2_fold0", "v1_5f", "v2_5f"):
        sw = enp[tag]["bz_sweep"]
        fs = enp[tag]["fused_sweep"]
        print(f"  {tag:10s} | " + " | ".join(f"z+{c:.2f}={sw[f'{c:.2f}']['mrr25']:.4f}(rd={sw[f'{c:.2f}']['rdkit_mrr25']:.4f})" for c in SWEEP_OFFSETS))
        print(f"  {'':10s} | " + " | ".join(f"F({c:.2f})={fs[f'{c:.2f}']['mrr25']:.4f}" for c in SWEEP_OFFSETS) + f" | COS={enp[tag]['cos']['mrr25']:.4f}")
    print(f"  fpnet_f0   | MRR25={enp['fpnet_fold0']['mrr25']:.4f} (rd={enp['fpnet_fold0']['rdkit_mrr25']:.4f})")
    print(f"  fpnet_ab   | MRR25={enp['fpnet_ab_ref']['mrr25']:.4f} (rd={enp['fpnet_ab_ref']['rdkit_mrr25']:.4f}) [leaky ref]")

    print("\n>>> Paired with FPNet fold0_full <<<")
    for k, rec in enp["paired_with_fpnet_fold0"].items():
        ms = rec["modes"]
        print(
            f"  {k:36s} | MRR25={rec['mrr25']:.4f} (rd={rec['rdkit_mrr25']:.4f}) H1={rec['hit1']:.4f} H5={rec['hit5']:.4f} "
            f"H25={rec['hit25']:.4f} | pos={ms['pos_only']['mrr25']:.4f} neg={ms['neg_only']['mrr25']:.4f} dual={ms['dual_mode']['mrr25']:.4f}"
        )

    print("\nTest correlations:", results["test_correlations"])
    print(f"[DONE] Saved {OUT_JSON} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
