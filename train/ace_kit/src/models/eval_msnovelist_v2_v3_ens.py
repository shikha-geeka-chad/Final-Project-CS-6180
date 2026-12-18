#!/usr/bin/env python3
"""Test MSNovelist v2 + v3 Seed1 2-Model Ensemble (ProbAvg B=64 & Beam Union B=32+32) vs v2 alone."""
from __future__ import annotations

import gc
import json
import os
import pickle
import sys
import time
from typing import Any

import numpy as np
import polars as pl
import torch

sys.path.insert(0, "/workspace/casmi26/src")
sys.path.insert(0, "/workspace/casmi26/src/models")

from eval_msnovelist_10226_benchmark import BENCH_DIR, MSBUDDY_JSON, formula_exact_mass, load_aligned_logits
from eval_msnovelist_10226_v2_benchmark import (
    DATA_CACHE_F0,
    DRM_ENP_NPZ,
    S2F_ENP_NPZ,
    UMS_ENP_NPZ,
    V2_CKPT,
    _zscore,
    fit_leakfree_fp_blend_weights,
    load_msnovelist_fp16,
    print_summary,
    run_live_fiora_v2_scores,
    run_live_glacier_v2_scores,
    run_regime_with_candidates,
)
from eval_msnovelist_10226_v3_benchmark import V3_ROOT, V3_S1_CKPT, _EnsembleWrapper, eval_masked_db_class3
from fp_10226_spec import load_fp_bits, unpack_fp_10226


def merge_beam_union(
    cands_a: list[list[dict[str, Any]]],
    cands_b: list[list[dict[str, Any]]],
    gt_df: pl.DataFrame,
) -> tuple[dict[str, Any], list[list[dict[str, Any]]]]:
    gt_iks = gt_df["canon_ik14"].to_list()
    n = len(gt_iks)
    merged_all: list[list[dict[str, Any]]] = []
    mrr_dec = mrr_fpd = 0.0
    t1_d = t5_d = t25_d = 0
    t1_f = t5_f = t25_f = 0

    for i in range(n):
        by_ik: dict[str, dict[str, Any]] = {}
        for src_tag, clist in [("a", cands_a[i]), ("b", cands_b[i])]:
            for c in clist:
                ik = c["canon_ik14"]
                prev = by_ik.get(ik)
                if prev is None:
                    c2 = dict(c)
                    c2["_cnt"] = 1
                    by_ik[ik] = c2
                else:
                    prev["_cnt"] += 1
                    prev["dec_lp"] = max(prev["dec_lp"], c["dec_lp"]) + 0.35
                    prev["fp_ll"] = max(prev["fp_ll"], c["fp_ll"])
                    prev["fp_bz_c1"] = max(prev["fp_bz_c1"], c["fp_bz_c1"])
                    prev["exact_in_form"] = prev["exact_in_form"] or c["exact_in_form"]

        items = list(by_ik.values())
        if not items:
            merged_all.append([])
            continue
        ef = np.array([1 if x["exact_in_form"] else 0 for x in items], dtype=np.int32)
        dl = np.array([x["dec_lp"] for x in items], dtype=np.float64)
        fl = np.array([x["fp_ll"] for x in items], dtype=np.float64)
        fpd = 0.45 * _zscore(dl) + 0.55 * _zscore(fl)

        ord_d = sorted(range(len(items)), key=lambda j: (ef[j], dl[j]), reverse=True)
        ord_f = sorted(range(len(items)), key=lambda j: (ef[j], fpd[j]), reverse=True)
        merged_all.append([items[j] for j in ord_f])

        rk_d = next((r for r, j in enumerate(ord_d[:25], 1) if items[j]["canon_ik14"] == gt_iks[i]), None)
        rk_f = next((r for r, j in enumerate(ord_f[:25], 1) if items[j]["canon_ik14"] == gt_iks[i]), None)
        if rk_d is not None:
            mrr_dec += 1.0 / rk_d; t25_d += 1
            if rk_d == 1: t1_d += 1
            if rk_d <= 5: t5_d += 1
        if rk_f is not None:
            mrr_fpd += 1.0 / rk_f; t25_f += 1
            if rk_f == 1: t1_f += 1
            if rk_f <= 5: t5_f += 1

    summary = {
        "dec_rank": {"top1": round(t1_d / n, 4), "top5": round(t5_d / n, 4), "top25": round(t25_d / n, 4), "mrr25": round(mrr_dec / n, 4)},
        "fp_dec_blend": {"top1": round(t1_f / n, 4), "top5": round(t5_f / n, 4), "top25": round(t25_f / n, 4), "mrr25": round(mrr_fpd / n, 4)},
    }
    return summary, merged_all


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda:0")
    fp_bits = load_fp_bits(verify_sha256=True)

    gt_df = pl.read_parquet(os.path.join(BENCH_DIR, "val_enveda_np_gt.parquet"))
    mol_ids = gt_df["molecule_id"].to_list()
    gt_iks = gt_df["canon_ik14"].to_list()
    gt_modes = gt_df["mode_group"].to_list()
    gt_masses = gt_df["exact_mass"].to_numpy().astype(np.float32)

    msb = json.load(open(MSBUDDY_JSON))
    msb_preds = msb.get("top10_preds_10_10_efix", {})
    blind_forms = []
    blind_masses = np.copy(gt_masses)
    for i, mid in enumerate(mol_ids):
        pr = msb_preds.get(mid, [])
        if pr:
            blind_forms.append(pr[0]["formula"])
            blind_masses[i] = formula_exact_mass(pr[0]["formula"])
        else:
            blind_forms.append("")

    blend_w = fit_leakfree_fp_blend_weights(device)
    w3 = blend_w["ens3_s2f_ums_drm"]["weights"]
    b3 = blend_w["ens3_s2f_ums_drm"]["bias"]
    z_s2f = np.clip(load_aligned_logits(S2F_ENP_NPZ, mol_ids), -25.0, 25.0)
    z_ums = np.clip(load_aligned_logits(UMS_ENP_NPZ, mol_ids), -25.0, 25.0)
    z_drm = np.clip(load_aligned_logits(DRM_ENP_NPZ, mol_ids), -25.0, 25.0)
    z_ens3 = (w3[0] * z_s2f + w3[1] * z_ums + w3[2] * z_drm + b3).astype(np.float32)
    p_ens3 = (1.0 / (1.0 + np.exp(-np.clip(z_ens3, -25.0, 25.0)))).astype(np.float32)

    m_v2, ck_v2 = load_msnovelist_fp16(V2_CKPT, device)
    m_s1, _ = load_msnovelist_fp16(V3_S1_CKPT, device)
    vocab = ck_v2["vocab"]
    bos_id, eos_id, pad_id = int(ck_v2["bos_id"]), int(ck_v2["eos_id"]), int(ck_v2["pad_id"])

    r_prob, c_prob = run_regime_with_candidates(
        "v2+v3s1 ProbAvg (B=64)", _EnsembleWrapper(m_v2, m_s1, "prob_avg"),
        vocab, bos_id, eos_id, pad_id, gt_df, p_ens3, z_ens3, blind_forms, blind_masses, fp_bits, device, 64, 16, return_cands=True,
    )
    print_summary(r_prob)

    _, c_v2_32 = run_regime_with_candidates(
        "v2 (B=32)", m_v2, vocab, bos_id, eos_id, pad_id, gt_df, p_ens3, z_ens3, blind_forms, blind_masses, fp_bits, device, 32, 32, return_cands=True,
    )
    _, c_s1_32 = run_regime_with_candidates(
        "v3s1 (B=32)", m_s1, vocab, bos_id, eos_id, pad_id, gt_df, p_ens3, z_ens3, blind_forms, blind_masses, fp_bits, device, 32, 32, return_cands=True,
    )
    r_union, c_union = merge_beam_union(c_v2_32, c_s1_32, gt_df)
    print(f"\n=== v2+v3s1 Beam Union (B=32+32) ===\n  {r_union}", flush=True)

    # Also test B=64+64 union for max Class-3 recall!
    _, c_v2_64 = run_regime_with_candidates(
        "v2 (B=64)", m_v2, vocab, bos_id, eos_id, pad_id, gt_df, p_ens3, z_ens3, blind_forms, blind_masses, fp_bits, device, 64, 16, return_cands=True,
    )
    _, c_s1_64 = run_regime_with_candidates(
        "v3s1 (B=64)", m_s1, vocab, bos_id, eos_id, pad_id, gt_df, p_ens3, z_ens3, blind_forms, blind_masses, fp_bits, device, 64, 16, return_cands=True,
    )
    r_union64, c_union64 = merge_beam_union(c_v2_64, c_s1_64, gt_df)
    print(f"\n=== v2+v3s1 Beam Union (B=64+64) ===\n  {r_union64}", flush=True)

    del m_v2, m_s1
    torch.cuda.empty_cache()

    # Masked-DB Class-3 evaluation (fast FIORA v2 + GLACIER v2 ONLY on the ~20K unique shortlist SMILES)
    cand_fp = np.load(os.path.join(BENCH_DIR, "cand_fp10226_packed.npy"), mmap_mode="r")
    vc = pl.read_parquet(
        os.path.join(BENCH_DIR, "val_candidates.parquet"),
        columns=["val_name", "molecule_id", "cand_idx", "canon_ik14", "canon_smiles"],
    ).filter(pl.col("val_name") == "val_enveda_np")
    by_mol = vc.partition_by("molecule_id", as_dict=True, maintain_order=True)
    db_pool_by_mid: dict[str, list[dict[str, Any]]] = {}
    for i, mid in enumerate(mol_ids):
        mdf = by_mol[(mid,)]
        c_idxs = mdf["cand_idx"].to_numpy().astype(np.int64)
        c_iks = mdf["canon_ik14"].to_list()
        c_smis = mdf["canon_smiles"].to_list()
        c_fp = unpack_fp_10226(cand_fp[c_idxs], dtype=np.float32)
        sc_bz = (c_fp @ (z_ens3[i] + 1.0)).astype(np.float64)
        decoys = []
        for j in range(len(c_idxs)):
            if c_iks[j] == gt_iks[i]:
                continue
            decoys.append({"canon_ik14": c_iks[j], "canon_smiles": c_smis[j], "fp_bz_c1": float(sc_bz[j]), "fp_ll": 0.0})
        db_pool_by_mid[mid] = decoys

    gc.disable()
    with open(DATA_CACHE_F0, "rb") as f:
        dc0 = pickle.load(f)
    gc.enable()
    vg_by_mid = {str(g[0]): g for g in dc0["vg_enveda_np"]}
    del dc0; gc.collect()

    cand_sets = {"v2_b64": c_v2_64, "v2_v3s1_prob_b64": c_prob, "v2_v3s1_union_32x2": c_union, "v2_v3s1_union_64x2": c_union64}
    smiles_by_mid: dict[str, set[str]] = {mid: set() for mid in mol_ids}
    for cname, cl in cand_sets.items():
        for i, mid in enumerate(mol_ids):
            if mid not in vg_by_mid:
                continue
            dn_c = cl[i]
            dn_ef = [c for c in dn_c if c["exact_in_form"]]
            dn_inj = dn_ef[:25] if dn_ef else dn_c[:10]
            merged = {d["canon_ik14"]: d for d in db_pool_by_mid[mid]}
            for c in dn_inj:
                ik = c["canon_ik14"]
                if ik not in merged or c["fp_bz_c1"] > merged[ik]["fp_bz_c1"]:
                    merged[ik] = {"canon_ik14": ik, "canon_smiles": c["canon_smiles"], "fp_bz_c1": float(c["fp_bz_c1"])}
            for x in sorted(merged.values(), key=lambda x: x["fp_bz_c1"], reverse=True)[:25]:
                smiles_by_mid[mid].add(x["canon_smiles"])

    cand_list_by_mid = {mid: sorted(s) for mid, s in smiles_by_mid.items() if mid in vg_by_mid and s}
    fiora_sc = run_live_fiora_v2_scores(vg_by_mid, cand_list_by_mid, device)
    glacier_sc = run_live_glacier_v2_scores(vg_by_mid, cand_list_by_mid, device)

    c3_res = {}
    for cname, cl in cand_sets.items():
        r = eval_masked_db_class3(cl, mol_ids, gt_iks, gt_modes, db_pool_by_mid, vg_by_mid, fiora_sc, glacier_sc)
        c3_res[cname] = r
        print(f"[Masked-DB C3 | {cname:20s}] {r}", flush=True)

    out = {
        "v2_v3s1_prob_b64_zero_db": r_prob,
        "v2_v3s1_union_32x2_zero_db": r_union,
        "v2_v3s1_union_64x2_zero_db": r_union64,
        "masked_db_c3": c3_res,
        "wall_sec": round(time.time() - t0, 1),
    }
    out_p = os.path.join(V3_ROOT, "v2_plus_v3s1_ensemble_benchmark.json")
    with open(out_p, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[DONE] Saved {out_p} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
