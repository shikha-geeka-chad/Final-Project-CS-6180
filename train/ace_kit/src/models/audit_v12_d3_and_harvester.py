#!/usr/bin/env python3
"""Breakthrough C Audit (GPU 0 ONLY — NEVER touches GPU 7, NEVER modifies models_pkg_v7!):
  1. 4-Family (`GLACIER-PosNeg` + `FIORA v2` + `Ace-MSAlign+ Super` + `Ace-FragCross-GNN`)
     D3 Tier-B Audit on `val_enveda_np (241)`:
       - Exact Unmasked In-DB FPR (`0/241` false Rank-1 promotions gate!)
       - Exact Masked-DB Class-3 MRR@25 lift (Tier-A lock_k=15 vs 3-Fam Tier-B vs 4-Fam Tier-B, Rank-1 & Rank-2!)
  2. Fixed Harvester (`r1_promote=False`, `lock_k=15` nonweak, `lock_k=1` / full-rerank weak) Audit
     on `val_enveda_np (241)` full candidate catalog (`val_candidates.parquet`):
       - Quantifies how often the true molecule is missed from a top-25 base list, how often 4-way FP
         Harvesting recovers it, and the exact additive MRR@25 under `lock_k=15` (nonweak) vs `weak`!
"""

from __future__ import annotations

import gc
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import torch

ROOT = Path("/workspace/casmi26")
SUBMIT = ROOT / "submit"
V7_DIR = ROOT / "models_pkg_v7"
FC_DIR = ROOT / "checkpoints" / "ace_fragcross_gnn"
BENCH_DIR = ROOT / "data" / "cv_benchmark"
OUT_DIR = ROOT / "checkpoints" / "ace_v12_meta"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(SUBMIT))
sys.path.insert(0, str(V7_DIR))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "models"))

import ace_fragcross_ext as afx
import ace_infer as ai
from calibrate_d3_tierb_gpu7 import run_v2_v3s1_beam_union, score_msalign_super_offline, z1d
from eval_ace_fragcross_5fold import parse_ce
from eval_msnovelist_10226_benchmark import load_aligned_logits
from eval_msnovelist_10226_v2_benchmark import DRM_ENP_NPZ, S2F_ENP_NPZ, UMS_ENP_NPZ, fit_leakfree_fp_blend_weights
from fp_10226_spec import unpack_fp_10226


def score_fragcross_5fold(
    spec_df: pd.DataFrame,
    cands_by_mid: dict[str, list[str]],
    device: torch.device,
) -> dict[str, dict[str, float]]:
    mids = [m for m, L in cands_by_mid.items() if len(L) >= 2]
    if not mids:
        return {}
    by_mid_specs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    sub = spec_df[spec_df["molecule_id"].astype(str).isin(set(mids))]
    for r in sub.itertuples(index=False):
        ad_s = str(r.adduct)
        pol = 0 if ("neg" in str(getattr(r, "ionization_mode", "") or "").lower() or ad_s.endswith("-")) else 1
        ce_raw = getattr(r, "collision_energy_ev", None)
        ce_m = 1 if (isinstance(ce_raw, (list, tuple, np.ndarray)) and len(ce_raw) > 1) else 0
        by_mid_specs[str(r.molecule_id)].append({
            "mzs": np.asarray(r.ms2_mzs, dtype=np.float32),
            "ints": np.asarray(r.ms2_normalized_intensities, dtype=np.float32),
            "prec_mz": float(r.precursor_mz),
            "adduct_id": afx.adduct_to_id(ad_s),
            "polarity": pol,
            "ce_ev": parse_ce(ce_raw),
            "ce_merged": ce_m,
        })

    models = [
        afx.load_fragcross_fold(FC_DIR / f"fold{k}" / f"ace_fragcross_fold{k}_fp16.pt", device=device, dtype=torch.float32)[0]
        for k in range(5)
    ]
    q_specs = [by_mid_specs[m] for m in mids]
    q_cands = [cands_by_mid[m] for m in mids]
    s2_l, s1_l, _ = afx.score_queries_fragcross(
        models, q_specs, q_cands, device=device, use_fp16_amp=True, n_rdkit_workers=4, return_stage1=True
    )
    del models
    torch.cuda.empty_cache()

    out: dict[str, dict[str, float]] = {}
    for mi, m in enumerate(mids):
        zb = z1d(0.75 * z1d(s2_l[mi]) + 0.25 * z1d(s1_l[mi]))
        out[m] = {s: float(zb[j]) for j, s in enumerate(q_cands[mi])}
    return out


def main() -> None:
    t0 = time.time()
    dev = torch.device("cuda:0")
    print("=" * 105)
    print("BREAKTHROUGH C: 4-FAMILY D3 TIER-B (GL+FI+MSAlign+FragCross) & FIXED HARVESTER AUDIT (GPU 0)")
    print("=" * 105, flush=True)

    gt_df = pl.read_parquet(BENCH_DIR / "val_enveda_np_gt.parquet")
    mol_ids = gt_df["molecule_id"].to_list()
    gt_iks = dict(zip(mol_ids, gt_df["canon_ik14"].to_list()))
    gt_masses = dict(zip(mol_ids, gt_df["exact_mass"].to_numpy().astype(float)))
    enp_spec = pd.read_parquet(BENCH_DIR / "val_enveda_np.parquet")
    ms2_mids = sorted(set(enp_spec["molecule_id"].astype(str).tolist()) & set(mol_ids))

    blend_w = fit_leakfree_fp_blend_weights(dev)
    w3 = blend_w["ens3_s2f_ums_drm"]["weights"]
    b3 = blend_w["ens3_s2f_ums_drm"]["bias"]
    z_s2f = np.clip(load_aligned_logits(S2F_ENP_NPZ, mol_ids), -25.0, 25.0)
    z_ums = np.clip(load_aligned_logits(UMS_ENP_NPZ, mol_ids), -25.0, 25.0)
    z_drm = np.clip(load_aligned_logits(DRM_ENP_NPZ, mol_ids), -25.0, 25.0)
    z_ens3_arr = (w3[0] * z_s2f + w3[1] * z_ums + w3[2] * z_drm + b3).astype(np.float32)
    p_ens3_arr = (1.0 / (1.0 + np.exp(-np.clip(z_ens3_arr, -25.0, 25.0)))).astype(np.float32)
    mid_to_i = {m: i for i, m in enumerate(mol_ids)}
    p_ens3 = {m: p_ens3_arr[mid_to_i[m]] for m in ms2_mids}
    z_ens3 = {m: z_ens3_arr[mid_to_i[m]] for m in ms2_mids}

    # ------------------------------------------------------------------
    # PART 1: FIXED HARVESTER RECALL & ZERO-REGRESSION AUDIT ON FULL CATALOG
    # ------------------------------------------------------------------
    cand_fp = np.load(BENCH_DIR / "cand_fp10226_packed.npy", mmap_mode="r")
    vc = pl.read_parquet(
        BENCH_DIR / "val_candidates.parquet",
        columns=["val_name", "molecule_id", "cand_idx", "canon_ik14", "canon_smiles", "same_formula"],
    ).filter(pl.col("val_name") == "val_enveda_np")
    by_mol = vc.partition_by("molecule_id", as_dict=True, maintain_order=True)

    # Also load FPNet fold0 / OOF464 to simulate realistic weak vs strong top-25 lists
    o464 = pd.read_parquet(OUT_DIR / "oof464_all25_models.parquet")
    enp_o = o464[o464["panel"] == "val_enveda_np"]

    db_unmasked: dict[str, list[tuple[str, str, float]]] = {}
    db_masked: dict[str, list[tuple[str, str, float]]] = {}
    harv_stats = {"n_mols": len(ms2_mids), "n_gt_in_catalog": 0, "n_gt_in_single_s2f_top25": 0, "n_gt_in_3fam_top25": 0, "n_recovered_by_harv12": 0}
    harv_mrr_base, harv_mrr_lock15, harv_mrr_weak_r2 = [], [], []

    for m in ms2_mids:
        mdf = by_mol[(m,)]
        c_idxs = mdf["cand_idx"].to_numpy().astype(np.int64)
        c_iks = mdf["canon_ik14"].to_list()
        c_smis = mdf["canon_smiles"].to_list()
        c_fp = unpack_fp_10226(cand_fp[c_idxs], dtype=np.float32)

        # Single-model (Spec2FP-only) top-25 simulates a weaker upstream shortlist; 3-fam FP simulates 4-way Harvester!
        sc_single = (c_fp @ (z_s2f[mid_to_i[m]] + 1.0)).astype(np.float64)
        sc_3fam = (c_fp @ (z_ens3[m] + 1.0)).astype(np.float64)

        rows_3f = sorted([(c_smis[j], c_iks[j], float(sc_3fam[j])) for j in range(len(c_idxs))], key=lambda x: -x[2])
        rows_1f = sorted([(c_smis[j], c_iks[j], float(sc_single[j])) for j in range(len(c_idxs))], key=lambda x: -x[2])

        db_unmasked[m] = rows_3f[:25]
        db_masked[m] = [r for r in rows_3f if r[1] != gt_iks[m]][:25]

        tik = gt_iks[m]
        cat_iks = set(c_iks)
        if tik in cat_iks:
            harv_stats["n_gt_in_catalog"] += 1
        top25_1f_iks = [r[1] for r in rows_1f[:25]]
        top25_3f_iks = [r[1] for r in rows_3f[:25]]
        if tik in top25_1f_iks:
            harv_stats["n_gt_in_single_s2f_top25"] += 1
        if tik in top25_3f_iks:
            harv_stats["n_gt_in_3fam_top25"] += 1

        # Harvest top-12 from 3-fam NOT in initial top-25 (1f)
        ex_1f = set(top25_1f_iks)
        harv12 = [r[1] for r in rows_3f if r[1] not in ex_1f][:12]
        if tik not in ex_1f and tik in harv12:
            harv_stats["n_recovered_by_harv12"] += 1

        # MRR before vs Fixed Harvester (lock_k=15 nonweak -> inject into 16..25; lock_k=1 weak -> inject into 2..25!)
        rk_b = (top25_1f_iks.index(tik) + 1) if tik in top25_1f_iks else 999
        mb = 1.0 / rk_b if rk_b <= 25 else 0.0

        L_lock15 = (top25_1f_iks[:15] + harv12 + top25_1f_iks[15:])[:25]
        rk_15 = (L_lock15.index(tik) + 1) if tik in L_lock15 else 999
        m15 = 1.0 / rk_15 if rk_15 <= 25 else 0.0

        # Weak full tail rerank (lock_k=1, rerank R2..25 union by 3fam!)
        union_tail = list(dict.fromkeys(top25_1f_iks[1:] + harv12))
        sc_lut = {r[1]: r[2] for r in rows_3f}
        union_tail.sort(key=lambda ik: -sc_lut.get(ik, -1e9))
        L_wk = ([top25_1f_iks[0]] + union_tail)[:25]
        rk_wk = (L_wk.index(tik) + 1) if tik in L_wk else 999
        mwk = 1.0 / rk_wk if rk_wk <= 25 else 0.0

        harv_mrr_base.append(mb)
        harv_mrr_lock15.append(m15)
        harv_mrr_weak_r2.append(mwk)

    harv_stats["mrr_single_base"] = round(float(np.mean(harv_mrr_base)), 5)
    harv_stats["mrr_fixed_harv_lock15_nonweak"] = round(float(np.mean(harv_mrr_lock15)), 5)
    harv_stats["dMRR_lock15_nonweak"] = round(float(np.mean(harv_mrr_lock15) - np.mean(harv_mrr_base)), 5)
    harv_stats["mrr_fixed_harv_lock1_weak"] = round(float(np.mean(harv_mrr_weak_r2)), 5)
    harv_stats["dMRR_lock1_weak"] = round(float(np.mean(harv_mrr_weak_r2) - np.mean(harv_mrr_base)), 5)
    harv_stats["n_regressed_top15_under_lock15"] = sum(
        1 for b, n in zip(harv_mrr_base, harv_mrr_lock15) if b >= (1.0 / 15.0) - 1e-9 and n < b - 1e-9
    )
    print(f"[PART 1: FIXED HARVESTER AUDIT] {json.dumps(harv_stats)}", flush=True)

    # ------------------------------------------------------------------
    # PART 2: 4-FAMILY D3 TIER-B AUDIT (GL + FI + Ace-MSAlign+ + Ace-FragCross-GNN)
    # ------------------------------------------------------------------
    unmasked_trig = []
    for qid, g in enp_o.groupby("qid", sort=False):
        mid = str(qid).split("||")[1]
        mgl = float(np.nanmax(g["glacier_posneg"].to_numpy(float)))
        mfi = float(np.nanmax(g["fiora_v2_hyb"].to_numpy(float)))
        if mgl <= 0.35 and mfi <= 0.35:
            unmasked_trig.append(mid)
    print(f"[PART 2: D3 TIER-B] Unmasked triggers (maxDB gl<=0.35 & fi<=0.35): {len(unmasked_trig)}/241", flush=True)

    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    ex_masked = {m: {r[1] for r in db_masked[m]} for m in ms2_mids}
    ex_unmasked = {m: {r[1] for r in db_unmasked[m]} for m in unmasked_trig}
    db_forms = {}
    for m in ms2_mids:
        fms = []
        for smi, _, _ in db_masked[m][:15]:
            mm = Chem.MolFromSmiles(smi)
            if mm is not None:
                fms.append(rdMolDescriptors.CalcMolFormula(mm))
        db_forms[m] = fms

    t_gen = time.time()
    nov_masked = run_v2_v3s1_beam_union(ms2_mids, p_ens3, gt_masses, db_forms, ex_masked, dev, beam_each=32)
    nov_unmasked = run_v2_v3s1_beam_union(unmasked_trig, p_ens3, gt_masses, db_forms, ex_unmasked, dev, beam_each=32)
    print(f"[2/4] Generated MSNovelist v2+v3s1 B=32+32 union in {time.time()-t_gen:.1f}s | masked={len(nov_masked)}/241 | unmasked_trig={len(nov_unmasked)}/{len(unmasked_trig)}", flush=True)

    all_cands: dict[str, list[str]] = {}
    for m in ms2_mids:
        s_set = [r[0] for r in db_unmasked[m]] + [r[0] for r in db_masked[m]] + [e["smiles"] for e in nov_masked.get(m, [])] + [e["smiles"] for e in nov_unmasked.get(m, [])]
        all_cands[m] = list(dict.fromkeys(s_set))

    t_sc = time.time()
    fi_res = ai.run_fiora_posneg(
        test_df=enp_spec, cands_by_mid=all_cands, model_dir=V7_DIR, device="cuda:0",
        bs_max=64, budget_s=300.0, sim_mode="hybrid", avg_mode="score",
        apply_timstof_pos_efix=True, use_multi_gpu=False, workdir="/tmp/d3_v12_fiora",
    )
    fi_sc = fi_res.get("scores") or {}
    gl_sc, _ = ai.run_glacier_posneg(
        test_df=enp_spec, cands_by_mid=all_cands, model_dir=V7_DIR, gl_pkg=None,
        workdir="/tmp/d3_v12_gl", device="cuda", budget_s=300.0, bs_max=32,
        apply_timstof_pos_efix=True, use_multi_gpu=False,
    )
    ma_sc = score_msalign_super_offline(enp_spec, all_cands, dev)
    fc_sc = score_fragcross_5fold(enp_spec, all_cands, dev)
    print(f"[3/4] Scored ALL {sum(len(v) for v in all_cands.values())} pairs with 4 FAMILIES (FIORA v2 + GLACIER + Ace-MSAlign+ + Ace-FragCross-GNN) in {time.time()-t_sc:.1f}s", flush=True)

    def eval_tierb(max_db_thr: float, dn_min: float, dfwd_min: float, dma_min: float, dfc_min: float | None, target_rank: int) -> dict[str, Any]:
        # A. Unmasked In-DB FPR across ALL 241 queries
        fp = 0
        for m in unmasked_trig:
            L = [r[0] for r in db_unmasked[m]]
            gls = [gl_sc.get(m, {}).get(s) for s in L if gl_sc.get(m, {}).get(s) is not None]
            fis = [fi_sc.get(m, {}).get(s) for s in L if fi_sc.get(m, {}).get(s) is not None]
            mas = [ma_sc.get(m, {}).get(s) for s in L if ma_sc.get(m, {}).get(s) is not None]
            fcs = [fc_sc.get(m, {}).get(s) for s in L if fc_sc.get(m, {}).get(s) is not None]
            if not gls or not fis or not mas or not fcs:
                continue
            mgl, mfi, mma, mfc = max(gls), max(fis), max(mas), max(fcs)
            if not (mgl <= max_db_thr and mfi <= max_db_thr):
                continue
            mfwd = max(0.5 * (gl_sc[m][s] + fi_sc[m][s]) for s in L if gl_sc.get(m, {}).get(s) is not None and fi_sc.get(m, {}).get(s) is not None)
            for e in nov_unmasked.get(m, []):
                if not e["exact_formula"]:
                    continue
                s = e["smiles"]
                dg, dfi, dma, dfc = gl_sc.get(m, {}).get(s), fi_sc.get(m, {}).get(s), ma_sc.get(m, {}).get(s), fc_sc.get(m, {}).get(s)
                if dg is None or dfi is None or dma is None or dfc is None:
                    continue
                if dg >= dn_min and dfi >= dn_min and (0.5 * (dg + dfi) - mfwd) >= dfwd_min and (dma - mma) >= dma_min:
                    if dfc_min is None or (dfc - mfc) >= dfc_min:
                        fp += 1
                        break

        # B. Masked-DB Class-3 MRR@25 across ALL 241 queries
        mrr_ta, mrr_tb = [], []
        n_fire = n_hit = 0
        for m in ms2_mids:
            L = [r[0] for r in db_masked[m]]
            novs = nov_masked.get(m, [])

            def _nsc(e):
                s = e["smiles"]
                g = gl_sc.get(m, {}).get(s) or 0.0
                f = fi_sc.get(m, {}).get(s) or 0.0
                ma = ma_sc.get(m, {}).get(s) or 0.0
                fc = fc_sc.get(m, {}).get(s) or 0.0
                return 0.35 * g + 0.30 * f + 0.20 * (ma * 0.2 + 0.5) + 0.15 * (fc * 0.2 + 0.5)

            nov_ranked = sorted(novs, key=lambda e: (_nsc(e), 1 if e["exact_formula"] else 0, e["dec_logp"]), reverse=True)[:6]
            nov_smis = [e["smiles"] for e in nov_ranked]
            nov_ik_map = {e["smiles"]: e["canon_ik14"] for e in nov_ranked}
            true_ik = gt_iks[m]

            L_ta = (L[:15] + nov_smis + L[15:])[:25]
            rk_ta = next((i + 1 for i, s in enumerate(L_ta) if nov_ik_map.get(s) == true_ik), None)
            mrr_ta.append(1.0 / rk_ta if rk_ta else 0.0)

            gls = [gl_sc.get(m, {}).get(s) for s in L if gl_sc.get(m, {}).get(s) is not None]
            fis = [fi_sc.get(m, {}).get(s) for s in L if fi_sc.get(m, {}).get(s) is not None]
            mas = [ma_sc.get(m, {}).get(s) for s in L if ma_sc.get(m, {}).get(s) is not None]
            fcs = [fc_sc.get(m, {}).get(s) for s in L if fc_sc.get(m, {}).get(s) is not None]
            promo = None
            if gls and fis and mas and fcs and max(gls) <= max_db_thr and max(fis) <= max_db_thr:
                mfwd = max(0.5 * (gl_sc[m][s] + fi_sc[m][s]) for s in L if gl_sc.get(m, {}).get(s) is not None and fi_sc.get(m, {}).get(s) is not None)
                mma, mfc = max(mas), max(fcs)
                for e in nov_ranked:
                    if not e["exact_formula"]:
                        continue
                    s = e["smiles"]
                    dg, dfi, dma, dfc = gl_sc.get(m, {}).get(s), fi_sc.get(m, {}).get(s), ma_sc.get(m, {}).get(s), fc_sc.get(m, {}).get(s)
                    if dg is None or dfi is None or dma is None or dfc is None:
                        continue
                    if dg >= dn_min and dfi >= dn_min and (0.5 * (dg + dfi) - mfwd) >= dfwd_min and (dma - mma) >= dma_min:
                        if dfc_min is None or (dfc - mfc) >= dfc_min:
                            promo = s
                            break
            if promo is not None:
                n_fire += 1
                if nov_ik_map.get(promo) == true_ik:
                    n_hit += 1
                rest_n = [s for s in nov_smis if s != promo]
                L_tb = ([promo] + L[:15] + rest_n + L[15:])[:25] if target_rank == 1 else ([L[0], promo] + L[1:15] + rest_n + L[15:])[:25]
            else:
                L_tb = L_ta
            rk_tb = next((i + 1 for i, s in enumerate(L_tb) if nov_ik_map.get(s) == true_ik), None)
            mrr_tb.append(1.0 / rk_tb if rk_tb else 0.0)

        return {
            "in_db_fp": fp, "in_db_n": 241,
            "ta_mrr": round(float(np.mean(mrr_ta)), 5),
            "tb_mrr": round(float(np.mean(mrr_tb)), 5),
            "dMRR_c3": round(float(np.mean(mrr_tb) - np.mean(mrr_ta)), 5),
            "c3_fires": n_fire, "c3_hits": n_hit,
            "c3_prec": round(n_hit / max(n_fire, 1), 4),
        }

    d3_rows = []
    print("\n" + "=" * 110)
    print("4-FAMILY D3 TIER-B AUDIT (3-FAM vs 4-FAM [+FragCross], TARGET RANK 1 vs RANK 2)")
    print("=" * 110, flush=True)
    for trk in (1, 2):
        print(f"\n--- Target Rank = {trk} ---")
        for tag, mdb, dn_min, dfwd, dma, dfc in [
            ("3fam_v11b_cfg",      0.35, 0.35, 0.15, 0.25, None),
            ("3fam_strict",        0.35, 0.45, 0.25, 0.50, None),
            ("4fam_loose_fc0.0",   0.35, 0.35, 0.15, 0.25, 0.00),
            ("4fam_med_fc0.25",    0.35, 0.35, 0.15, 0.25, 0.25),
            ("4fam_med_fc0.50",    0.35, 0.40, 0.20, 0.25, 0.50),
            ("4fam_strict_fc0.25", 0.35, 0.45, 0.20, 0.40, 0.25),
            ("4fam_strict_fc0.50", 0.35, 0.45, 0.25, 0.50, 0.50),
            ("4fam_ultra_fc0.75",  0.35, 0.50, 0.25, 0.50, 0.75),
        ]:
            r = eval_tierb(mdb, dn_min, dfwd, dma, dfc, trk)
            r.update({"target_rank": trk, "tag": tag, "max_db": mdb, "dn_min": dn_min, "dfwd": dfwd, "dma": dma, "dfc": dfc})
            d3_rows.append(r)
            print(
                f"  {tag:20s} | InDB_FP={r['in_db_fp']}/241 | C3_fire={r['c3_fires']:2d} hits={r['c3_hits']:2d} (prec={r['c3_prec']:.3f}) | "
                f"MaskedC3: TA={r['ta_mrr']:.5f} -> TB={r['tb_mrr']:.5f} (d={r['dMRR_c3']:+.5f})",
                flush=True,
            )

    out_p = OUT_DIR / "ace_v12_d3_harvester_audit.json"
    out_p.write_text(json.dumps({
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "fixed_harvester_audit": harv_stats,
        "d3_tierb_4fam_audit": d3_rows,
        "elapsed_s": round(time.time() - t0, 1),
    }, indent=2))
    print(f"\n[DONE] Saved Breakthrough C audit -> {out_p} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
