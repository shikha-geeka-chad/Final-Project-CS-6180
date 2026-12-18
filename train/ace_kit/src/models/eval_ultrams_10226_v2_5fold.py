#!/usr/bin/env python3
"""Full 5-Fold UltraMS-10226 v2 Verification, OOF Export & Ensemble Benchmark.

Verifies all 5/5 FP16 checkpoints (`fold0..fold4`), computes 5-fold mean OOF on `val_fold{0..4}_{np,timstof}`,
exports `oof_preds_val_enveda_np.npz` & `oof_cand_scores_val_enveda_np.parquet` for Folds 3 & 4 (and 5f avg),
and benchmarks 3-fold vs 5-fold UltraMS-10226 v2 inside single-pass 4-way & 3-family FUSED ensembles on
`val_enveda_np (n=250)` (RDKit 2026.03.3 `cv_eval.py` verified).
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
from train_ultrams_10226_v2 import verify_ultrams_fp16_checkpoint


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    adduct_tables = build_adduct_tables(PACKED_DIR)
    adduct_mult, adduct_off, adduct_chg, adduct_vocab_size = adduct_tables
    catalog = CandidateCatalog10226()
    unpacker = GPUFP10226Unpacker().to(device)

    store0 = PackedDataStore10226(PACKED_DIR, val_fold=0)
    eval_splits0, val_cache0 = build_eval_suite(store0, catalog, 0, device)
    sp_enp = eval_splits0["val_enveda_np"]
    mol_ids_e = sp_enp["mol_ids"]
    gt_enp = load_val_gt("val_enveda_np")

    # FPNet fold0 leak-free reference logits
    panel = np.load(PANEL_LOGITS_PATH, allow_pickle=True)
    p_ik2i = {str(k): i for i, k in enumerate(panel["keys"].tolist())}
    mid2ik = dict(zip(gt_enp["molecule_id"].to_list(), gt_enp["canon_ik14"].to_list()))
    modes_by_mol = dict(zip(gt_enp["molecule_id"].to_list(), gt_enp["mode_group"].to_list()))
    mass_by_mol = dict(zip(gt_enp["molecule_id"].to_list(), [float(x) for x in gt_enp["exact_mass"].to_list()]))
    enp_iks = [mid2ik[m] for m in mol_ids_e]
    z_fpnet_f0 = panel["fold0"][np.array([p_ik2i[ik] for ik in enp_iks], dtype=np.int64)].astype(np.float32)

    results: dict[str, Any] = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "checkpoints": {},
        "oof_per_fold": {},
        "oof_5fold_mean": {},
        "val_enveda_np": {},
        "ensembles_enp": {},
    }

    # 1. Verify all 5 folds & evaluate val_enveda_np + per-fold OOF
    ums_z_enp: dict[int, np.ndarray] = {}
    ums_cos_enp: dict[int, dict[str, np.ndarray]] = {}
    ums_q_enp: dict[int, np.ndarray] = {}

    for fk in range(5):
        fdir = os.path.join(UMS_V2_ROOT, f"fold{fk}")
        fp16_p = os.path.join(fdir, "best_ema_fp16.pt")
        cfg = json.load(open(os.path.join(fdir, "config.json")))
        ver = verify_ultrams_fp16_checkpoint(
            fp16_p, adduct_vocab_size, adduct_mult, adduct_off, adduct_chg, cfg
        )
        results["checkpoints"][f"fold{fk}"] = ver

        # Read per-fold OOF metrics from final_summary.json
        summ_p = os.path.join(fdir, "final_summary.json")
        if os.path.exists(summ_p):
            summ = json.load(open(summ_p))
            fe = summ["final_eval"]
            results["oof_per_fold"][f"fold{fk}"] = {
                "best_epoch": summ.get("best_epoch"),
                "n_enveda_np_in_train": summ.get("n_enveda_np_in_train"),
                "np_bz": fe[f"val_fold{fk}_np"]["cand_bz"]["mrr25"],
                "np_z100": fe[f"val_fold{fk}_np"]["cand_bz_cal_sweep"].get("1.00", fe[f"val_fold{fk}_np"]["cand_bz_cal_sweep"].get("+1.00"))["mrr25"],
                "np_cos": fe[f"val_fold{fk}_np"]["cand_cos"]["mrr25"],
                "np_fused": fe[f"val_fold{fk}_np"]["cand_fused_cal100"]["mrr25"],
                "tt_bz": fe[f"val_fold{fk}_timstof"]["cand_bz"]["mrr25"],
                "tt_z100": fe[f"val_fold{fk}_timstof"]["cand_bz_cal_sweep"].get("1.00", fe[f"val_fold{fk}_timstof"]["cand_bz_cal_sweep"].get("+1.00"))["mrr25"],
                "tt_cos": fe[f"val_fold{fk}_timstof"]["cand_cos"]["mrr25"],
                "tt_fused": fe[f"val_fold{fk}_timstof"]["cand_fused_cal100"]["mrr25"],
            }

        # Live inference on val_enveda_np
        model = _load_ums_v2_model(fdir, adduct_tables, device)
        z_e, cos_e, q_e = _infer_enveda_split(model, sp_enp, val_cache0, unpacker, device, torch.bfloat16)
        del model
        torch.cuda.empty_cache()

        ums_z_enp[fk] = z_e
        ums_cos_enp[fk] = cos_e
        ums_q_enp[fk] = q_e

        # Export val_enveda_np OOF predictions for Folds 3 & 4 (and any missing fold)
        enp_npz = os.path.join(fdir, "oof_preds_val_enveda_np.npz")
        if not os.path.exists(enp_npz):
            np.savez(
                enp_npz,
                molecule_ids=np.array(mol_ids_e, dtype=object),
                fp_logits=z_e.astype(np.float16),
                q_spec=q_e.astype(np.float32),
            )
        enp_pq = os.path.join(fdir, "oof_cand_scores_val_enveda_np.parquet")
        if not os.path.exists(enp_pq):
            bz_map, bsum_map = score_bz_and_bsum(
                mol_ids_e, z_e, sp_enp["by_mol"], val_cache0["cidx_to_local"], val_cache0["fp_packed"], device
            )
            rows = []
            for mi, mid in enumerate(mol_ids_e):
                mdf = sp_enp["by_mol"][(mid,)]
                cidxs = mdf["cand_idx"].to_list()
                b_arr = bz_map[mid]
                bs_arr = bsum_map[mid]
                c_arr = cos_e[mid]
                cal_arr = b_arr + 1.0 * bs_arr
                f_arr = 0.55 * _zscore_np(cal_arr) + 0.45 * _zscore_np(c_arr)
                for ci, bz_v, bs_v, cs_v, f_v in zip(cidxs, b_arr, bs_arr, c_arr, f_arr):
                    rows.append((mid, int(ci), float(bz_v), float(bs_v), float(cs_v), float(f_v)))
            pl.DataFrame(
                rows,
                schema=["molecule_id", "cand_idx", "score_bz", "b_sum", "score_cos", "score_fused_cal100"],
                orient="row",
            ).write_parquet(enp_pq)

    # 5-fold OOF means
    for k_m in ("np_bz", "np_z100", "np_cos", "np_fused", "tt_bz", "tt_z100", "tt_cos", "tt_fused"):
        vals = [results["oof_per_fold"][f"fold{fk}"][k_m] for fk in range(5) if f"fold{fk}" in results["oof_per_fold"]]
        results["oof_5fold_mean"][k_m] = round(float(np.mean(vals)), 4)

    canon_cache: dict[str, Any] = {}

    def _eval_enp(z_mat: np.ndarray, cos_map: dict[str, np.ndarray] | None = None, c_off: float = 1.0, do_rdkit: bool = False) -> dict[str, Any]:
        bz_m, bs_m = score_bz_and_bsum(
            mol_ids_e, z_mat, sp_enp["by_mol"], val_cache0["cidx_to_local"], val_cache0["fp_packed"], device
        )
        cal_m = {mid: bz_m[mid] + c_off * bs_m[mid] for mid in mol_ids_e}
        m_bz = compute_detailed_metrics(sp_enp["by_mol"], mol_ids_e, modes_by_mol, mass_by_mol, bz_m)
        m_cal = compute_detailed_metrics(sp_enp["by_mol"], mol_ids_e, modes_by_mol, mass_by_mol, cal_m)
        rd_mrr = m_cal["mrr25"]
        if do_rdkit:
            sc_rows = []
            for mid in mol_ids_e:
                mdf = sp_enp["by_mol"][(mid,)]
                for ik, sc in zip(mdf["canon_ik14"].to_list(), cal_m[mid].tolist()):
                    sc_rows.append((mid, ik, float(sc)))
            sc_df = pl.DataFrame(sc_rows, schema=["molecule_id", "canon_ik14", "score"], orient="row")
            rd = evaluate_reranker_scores("val_enveda_np", sc_df, canon_cache=canon_cache)
            rd_mrr = rd["mrr_at_25"]
        out = {
            "raw_bz": m_bz["mrr25"],
            "cal_z100": m_cal["mrr25"],
            "cal_h1": m_cal["hit1"],
            "cal_h5": m_cal["hit5"],
            "cal_h25": m_cal["hit25"],
            "rdkit_mrr25": round(float(rd_mrr), 5),
            "by_mode_cal": {k: v["mrr25"] for k, v in m_cal["modes"].items()},
        }
        if cos_map is not None:
            m_cos = compute_detailed_metrics(sp_enp["by_mol"], mol_ids_e, modes_by_mol, mass_by_mol, cos_map)
            fus_m = {mid: 0.55 * _zscore_np(cal_m[mid]) + 0.45 * _zscore_np(cos_map[mid]) for mid in mol_ids_e}
            m_fus = compute_detailed_metrics(sp_enp["by_mol"], mol_ids_e, modes_by_mol, mass_by_mol, fus_m)
            out["cos"] = m_cos["mrr25"]
            out["fused_cal"] = m_fus["mrr25"]
            out["fused_h1"] = m_fus["hit1"]
            out["fused_h25"] = m_fus["hit25"]
            out["by_mode_fused"] = {k: v["mrr25"] for k, v in m_fus["modes"].items()}
        return out

    # Individual folds + 3f (0..2) + strict-0leak 3f (0,3,4) + full 5f (0..4)
    for fk in range(5):
        results["val_enveda_np"][f"ums_f{fk}"] = _eval_enp(ums_z_enp[fk], ums_cos_enp[fk])

    z_ums_3f = np.mean([ums_z_enp[k] for k in (0, 1, 2)], axis=0)
    cos_ums_3f = _avg_score_maps([ums_cos_enp[k] for k in (0, 1, 2)], mol_ids_e)
    results["val_enveda_np"]["ums_3f_012"] = _eval_enp(z_ums_3f, cos_ums_3f)

    z_ums_clean3f = np.mean([ums_z_enp[k] for k in (0, 3, 4)], axis=0)
    cos_ums_clean3f = _avg_score_maps([ums_cos_enp[k] for k in (0, 3, 4)], mol_ids_e)
    results["val_enveda_np"]["ums_clean3f_034_strict0leak"] = _eval_enp(z_ums_clean3f, cos_ums_clean3f)

    z_ums_5f = np.mean([ums_z_enp[k] for k in range(5)], axis=0)
    cos_ums_5f = _avg_score_maps([ums_cos_enp[k] for k in range(5)], mol_ids_e)
    results["val_enveda_np"]["ums_5f_01234"] = _eval_enp(z_ums_5f, cos_ums_5f, do_rdkit=True)

    # 2. Load strictly 0%-leak S2F f0 + 5f DreaMS for incremental ensemble comparison!
    m_s2f0 = _load_s2f_v2_model(os.path.join(S2F_V2_ROOT, "fold0"), adduct_tables, device)
    z_s2f0, cos_s2f0, _ = _infer_enveda_split(m_s2f0, sp_enp, val_cache0, unpacker, device, torch.bfloat16)
    del m_s2f0
    torch.cuda.empty_cache()

    drm_zs, drm_coss = [], []
    for fk in range(5):
        md, _, _ = _load_dreams_model(os.path.join(DREAMS_ROOT, f"fold{fk}"), adduct_tables, device)
        zd, cd, _ = _infer_enveda_split(md, sp_enp, val_cache0, unpacker, device, torch.float16)
        drm_zs.append(zd)
        drm_coss.append(cd)
        del md
        torch.cuda.empty_cache()
    z_drm_5f = np.mean(drm_zs, axis=0)
    cos_drm_5f = _avg_score_maps(drm_coss, mol_ids_e)

    # Strictly 0%-leak ensemble comparisons: UMS f0 vs UMS clean-3f (0,3,4) vs UMS 5f (ref)
    for tag, z_u, c_u in [
        ("ums_f0_strict0leak", ums_z_enp[0], ums_cos_enp[0]),
        ("ums_f034_strict0leak", z_ums_clean3f, cos_ums_clean3f),
        ("ums_3f_012_ref", z_ums_3f, cos_ums_3f),
        ("ums_5f_01234_ref", z_ums_5f, cos_ums_5f),
    ]:
        z_4way = (
            0.25 * _gstd(z_s2f0, 1.0)
            + 0.10 * _gstd(z_u, 1.0)
            + 0.10 * _gstd(z_drm_5f, 1.0)
            + 0.55 * _gstd(z_fpnet_f0, 1.0)
        )
        # Compute 3-family neural FUSED(cal) = 0.35*S2F0 + 0.20*UMS + 0.45*5fDreaMS
        bz_s, bs_s = score_bz_and_bsum(mol_ids_e, z_s2f0, sp_enp["by_mol"], val_cache0["cidx_to_local"], val_cache0["fp_packed"], device)
        bz_u, bs_u = score_bz_and_bsum(mol_ids_e, z_u, sp_enp["by_mol"], val_cache0["cidx_to_local"], val_cache0["fp_packed"], device)
        bz_d, bs_d = score_bz_and_bsum(mol_ids_e, z_drm_5f, sp_enp["by_mol"], val_cache0["cidx_to_local"], val_cache0["fp_packed"], device)
        f3_map = {}
        for mid in mol_ids_e:
            fs = 0.55 * _zscore_np(bz_s[mid] + 1.0 * bs_s[mid]) + 0.45 * _zscore_np(cos_s2f0[mid])
            fu = 0.55 * _zscore_np(bz_u[mid] + 1.0 * bs_u[mid]) + 0.45 * _zscore_np(c_u[mid])
            fd = 0.55 * _zscore_np(bz_d[mid] + 1.0 * bs_d[mid]) + 0.45 * _zscore_np(cos_drm_5f[mid])
            f3_map[mid] = 0.35 * _zscore_np(fs) + 0.20 * _zscore_np(fu) + 0.45 * _zscore_np(fd)
        m_f3 = compute_detailed_metrics(sp_enp["by_mol"], mol_ids_e, modes_by_mol, mass_by_mol, f3_map)
        results["ensembles_enp"][tag] = {
            "4way_singlepass": _eval_enp(z_4way, cos_map=None, c_off=0.0)["raw_bz"],
            "3fam_neural_fused": m_f3["mrr25"],
            "3fam_neural_fused_h1": m_f3["hit1"],
            "3fam_neural_fused_by_mode": {k: v["mrr25"] for k, v in m_f3["modes"].items()},
        }

    out_p = os.path.join(UMS_V2_ROOT, "audit_5fold_full.json")
    with open(out_p, "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2), flush=True)
    print(f"\n[DONE] Saved 5-fold UltraMS-10226 v2 audit to {out_p} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
