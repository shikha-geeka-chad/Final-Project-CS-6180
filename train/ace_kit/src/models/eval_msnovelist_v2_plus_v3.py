#!/usr/bin/env python3
"""Definitive Head-to-Head Test: MSNovelist v2 vs v3 Seed1 vs (v2 + v3 Seed1) Ensemble on Blind ENP250 & Masked-DB Class-3."""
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


def merge_two_cand_lists(
    cands_a: list[list[dict[str, Any]]],
    cands_b: list[list[dict[str, Any]]],
) -> list[list[dict[str, Any]]]:
    """Union two de novo candidate lists per molecule, deduplicating by canon_ik14 (keeping max dec_lp & fp_bz_c1)."""
    out = []
    for ca, cb in zip(cands_a, cands_b):
        by_ik: dict[str, dict[str, Any]] = {}
        for src_l in (ca, cb):
            for c in src_l:
                ik = c["canon_ik14"]
                prev = by_ik.get(ik)
                if prev is None:
                    by_ik[ik] = dict(c)
                else:
                    if c["dec_lp"] > prev["dec_lp"]:
                        prev["dec_lp"] = c["dec_lp"]
                    if c["fp_bz_c1"] > prev["fp_bz_c1"]:
                        prev["fp_bz_c1"] = c["fp_bz_c1"]
                    prev["exact_in_form"] = bool(prev["exact_in_form"] or c["exact_in_form"])
        merged = sorted(by_ik.values(), key=lambda x: (1 if x["exact_in_form"] else 0, x["dec_lp"]), reverse=True)
        out.append(merged)
    return out


def eval_zero_db_from_cands(cands_list: list[list[dict[str, Any]]], gt_iks: list[str]) -> dict[str, Any]:
    n = len(gt_iks)
    out = {}
    for tag, key_fn in [
        ("dec_rank", lambda c: (1 if c["exact_in_form"] else 0, c["dec_lp"])),
        ("fp_ll", lambda c: (1 if c["exact_in_form"] else 0, c["fp_ll"])),
    ]:
        h1 = h5 = h25 = 0
        mrr = 0.0
        for i, cs in enumerate(cands_list):
            ranked = sorted(cs, key=key_fn, reverse=True)[:25]
            rk = next((r for r, c in enumerate(ranked, 1) if c["canon_ik14"] == gt_iks[i]), None)
            if rk == 1:
                h1 += 1
            if rk is not None and rk <= 5:
                h5 += 1
            if rk is not None:
                h25 += 1
                mrr += 1.0 / rk
        out[tag] = {"top1": round(h1 / n, 4), "top5": round(h5 / n, 4), "top25": round(h25 / n, 4), "mrr25": round(mrr / n, 4)}
    # FP+Dec blend
    h1 = h5 = h25 = 0
    mrr = 0.0
    for i, cs in enumerate(cands_list):
        if not cs:
            continue
        ef = np.array([1 if c["exact_in_form"] else 0 for c in cs])
        sc = 0.45 * _zscore(np.array([c["dec_lp"] for c in cs])) + 0.55 * _zscore(np.array([c["fp_ll"] for c in cs]))
        order = sorted(range(len(cs)), key=lambda j: (ef[j], sc[j]), reverse=True)[:25]
        rk = next((r for r, j in enumerate(order, 1) if cs[j]["canon_ik14"] == gt_iks[i]), None)
        if rk == 1:
            h1 += 1
        if rk is not None and rk <= 5:
            h5 += 1
        if rk is not None:
            h25 += 1
            mrr += 1.0 / rk
    out["fp_dec_blend"] = {"top1": round(h1 / n, 4), "top5": round(h5 / n, 4), "top25": round(h25 / n, 4), "mrr25": round(mrr / n, 4)}
    return out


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
    vocab, bos_id, eos_id, pad_id = ck_v2["vocab"], int(ck_v2["bos_id"]), int(ck_v2["eos_id"]), int(ck_v2["pad_id"])

    cands_map: dict[str, list[list[dict[str, Any]]]] = {}
    zdb_map: dict[str, Any] = {}

    for key, label, mdl, B_sz, bs_sz in [
        ("v2_b64", "v2 solo (B=64)", m_v2, 64, 16),
        ("v3s1_b64", "v3 Seed1 solo (B=64)", m_s1, 64, 16),
        ("v2_b32", "v2 solo (B=32)", m_v2, 32, 32),
        ("v3s1_b32", "v3 Seed1 solo (B=32)", m_s1, 32, 32),
        ("v2_plus_v3s1_prob_b64", "v2 + v3_s1 Step ProbAvg (B=64)", _EnsembleWrapper(m_v2, m_s1, "prob_avg"), 64, 16),
    ]:
        r, cands = run_regime_with_candidates(
            label, mdl, vocab, bos_id, eos_id, pad_id, gt_df, p_ens3, z_ens3, blind_forms, blind_masses, fp_bits, device, B_sz, bs_sz, return_cands=True
        )
        print_summary(r)
        assert cands is not None
        cands_map[key] = cands
        zdb_map[key] = r

    # Beam unions: B=32+32 (same total compute as B=64!) and B=64+64
    cands_map["union_v2_v3s1_32p32"] = merge_two_cand_lists(cands_map["v2_b32"], cands_map["v3s1_b32"])
    cands_map["union_v2_v3s1_64p64"] = merge_two_cand_lists(cands_map["v2_b64"], cands_map["v3s1_b64"])
    for uk in ("union_v2_v3s1_32p32", "union_v2_v3s1_64p64"):
        zdb_map[uk] = eval_zero_db_from_cands(cands_map[uk], gt_iks)
        print(f"[Zero-DB {uk:22s}] {zdb_map[uk]}", flush=True)

    del m_v2, m_s1
    torch.cuda.empty_cache()

    # Masked-DB Class-3 evaluation with live FIORA v2 + GLACIER v2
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
        z_i64 = z_ens3[i].astype(np.float64)
        lp_i = -np.logaddexp(0.0, -z_i64); l1mp_i = -np.logaddexp(0.0, z_i64)
        sc_ll = (c_fp.astype(np.float64) @ (lp_i - l1mp_i)) + float(np.sum(l1mp_i))
        db_pool_by_mid[mid] = [
            {"canon_ik14": c_iks[j], "canon_smiles": c_smis[j], "fp_bz_c1": float(sc_bz[j]), "fp_ll": float(sc_ll[j])}
            for j in range(len(c_idxs)) if c_iks[j] != gt_iks[i]
        ]

    gc.disable()
    with open(DATA_CACHE_F0, "rb") as f:
        dc0 = pickle.load(f)
    gc.enable()
    vg_by_mid = {str(g[0]): g for g in dc0["vg_enveda_np"]}
    del dc0
    gc.collect()

    eval_keys = ["v2_b64", "v3s1_b64", "v2_plus_v3s1_prob_b64", "union_v2_v3s1_32p32", "union_v2_v3s1_64p64"]
    smiles_by_mid: dict[str, set[str]] = {mid: set() for mid in mol_ids}
    for ek in eval_keys:
        for i, mid in enumerate(mol_ids):
            if mid not in vg_by_mid:
                continue
            dn_cands = cands_map[ek][i]
            dn_ef = [c for c in dn_cands if c["exact_in_form"]]
            dn_inj = dn_ef[:25] if dn_ef else dn_cands[:10]
            merged = {d["canon_ik14"]: d for d in db_pool_by_mid[mid]}
            for c in dn_inj:
                ik = c["canon_ik14"]
                if ik not in merged or c["fp_bz_c1"] > merged[ik]["fp_bz_c1"]:
                    merged[ik] = {"canon_ik14": ik, "canon_smiles": c["canon_smiles"], "fp_bz_c1": float(c["fp_bz_c1"])}
            for x in sorted(merged.values(), key=lambda x: x["fp_bz_c1"], reverse=True)[:25]:
                smiles_by_mid[mid].add(x["canon_smiles"])

    cand_list = {mid: sorted(s) for mid, s in smiles_by_mid.items() if mid in vg_by_mid and len(s) > 0}
    fiora_sc = run_live_fiora_v2_scores(vg_by_mid, cand_list, device)
    glacier_sc = run_live_glacier_v2_scores(vg_by_mid, cand_list, device)

    c3_map = {}
    for ek in eval_keys:
        c3_map[ek] = eval_masked_db_class3(cands_map[ek], mol_ids, gt_iks, gt_modes, db_pool_by_mid, vg_by_mid, fiora_sc, glacier_sc)
        print(f"[Masked-DB C3 | {ek:22s}] {c3_map[ek]}", flush=True)

    out_p = os.path.join(V3_ROOT, "v2_plus_v3_ensemble_benchmark.json")
    with open(out_p, "w") as f:
        json.dump({"zero_db": zdb_map, "masked_db_class3": c3_map, "wall_sec": round(time.time() - t0, 1)}, f, indent=2)
    print(f"[DONE] Saved to {out_p} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
