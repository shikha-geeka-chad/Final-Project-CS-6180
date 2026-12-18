#!/usr/bin/env python3
"""Phase 1 Hypothesis-4 Quantitative Test (ZERO training, pure inference/scoring upgrades).

Tests on Fold-0 0%-leak FIORA-PosNeg v2 AND GLACIER-PosNeg across:
  - val_enveda_np (n=241, 34.7% merged CE, multi-spectrum avg 4.7/mol, 10-way)
  - clean223 (n=223, neg_np=106, na_k=46, pos_np=71, 10-way)

Measures exact MRR@25 & R@1 delta from:
  A. Merged-CE Multi-Energy Prediction (predicting constituent CEs e.g. 20+40+60 and merging vs single mean CE=40!)
  B. Multi-Spectrum Aggregation: naive mean(sim) vs per-spectrum Z-norm mean vs peak-entropy-weighted vs adduct/CE-weighted vs log-sum-exp!
  C. Similarity Metric Upgrades:
     - baseline hybrid (0.5*ent + 0.5*cos)
     - entropy only / weighted-cos only / neutral-loss cosine
     - ISOMER-DIAGNOSTIC PEAK WEIGHTING (within-candidate-pool IDF / variance weighting of peaks!)
  D. Downstream impact on 25-model Ace v12 stack!
"""
from __future__ import annotations

import collections
import gc
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

ROOT = Path("/workspace/casmi26")
OUT_DIR = ROOT / "research_v13"
sys.path.insert(0, str(ROOT / "src" / "models"))
import train_fiora_posneg as _fp1
import train_iceberg_posneg as _ti

CACHE_F0 = ROOT / "checkpoints" / "glacier_posneg" / "fold0" / "data_cache_fold0.pkl"
FIORA_V2_F0 = ROOT / "checkpoints" / "fiora_posneg_v2" / "fold0" / "fiora_posneg_v2_fold0_fp16.pt"
ENP_SP_P = ROOT / "data" / "cv_benchmark" / "val_enveda_np.parquet"
OOF25_P = ROOT / "checkpoints" / "ace_v12_meta" / "oof464_all25_models.parquet"


def zscore_1d(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    s = float(np.std(v))
    return (v - float(np.mean(v))) / s if s > 1e-8 else np.zeros_like(v)


def eval_scores_dict(scores_by_q: dict[str, np.ndarray], is_true_by_q: dict[str, np.ndarray], qids: list[str]) -> dict[str, float]:
    mrrs, r1s = [], []
    for q in qids:
        sc = scores_by_q[q]
        tr = is_true_by_q[q]
        ti = int(np.argmax(tr))
        tv = float(sc[ti])
        other = np.delete(sc, ti)
        rk = 1 + int(np.sum(other >= tv))
        mrrs.append(1.0 / rk if rk <= 25 else 0.0)
        r1s.append(1.0 if rk == 1 else 0.0)
    return {"n": len(mrrs), "mrr": round(float(np.mean(mrrs)), 5), "r1": round(float(np.mean(r1s)), 5)}


def _merge_pred_specs(specs: list[tuple[np.ndarray, np.ndarray]], tol: float = 0.005) -> tuple[np.ndarray, np.ndarray]:
    """Merge multiple predicted CE spectra (equal-weight ion-current sum + 5 mDa coalesce)."""
    if len(specs) == 1:
        return specs[0]
    mzs = np.concatenate([s[0] for s in specs])
    its = np.concatenate([s[1] / len(specs) for s in specs])
    if len(mzs) == 0:
        return mzs, its
    o = np.argsort(mzs)
    mzs, its = mzs[o], its[o]
    om, oi = [], []
    cur_m, cur_i, cur_w = mzs[0], its[0], its[0]
    for k in range(1, len(mzs)):
        if mzs[k] - cur_m <= tol:
            w_new = cur_w + its[k]
            cur_m = (cur_m * cur_w + mzs[k] * its[k]) / max(w_new, 1e-12)
            cur_i += its[k]
            cur_w = w_new
        else:
            om.append(cur_m)
            oi.append(cur_i)
            cur_m, cur_i, cur_w = mzs[k], its[k], its[k]
    om.append(cur_m)
    oi.append(cur_i)
    om_a = np.asarray(om, dtype=np.float64)
    oi_a = np.asarray(oi, dtype=np.float64)
    s = float(oi_a.sum())
    if s > 0:
        oi_a /= s
    return om_a, oi_a


def _matched_peaks_vector(
    qmz: np.ndarray,
    qit: np.ndarray,
    pmz: np.ndarray,
    pit: np.ndarray,
    tol_da: float = 0.015,
    tol_ppm: float = 15.0,
) -> tuple[np.ndarray, float, float]:
    """Return per-query-peak matched predicted intensity, weighted cosine, and explained query fraction."""
    n_q = len(qmz)
    matched_p = np.zeros(n_q, dtype=np.float64)
    if n_q == 0 or len(pmz) == 0:
        return matched_p, 0.0, 0.0
    # Two-pointer exact-mass matching
    j0 = 0
    m = len(pmz)
    for i in range(n_q):
        mq = qmz[i]
        tol = max(tol_da, mq * tol_ppm * 1e-6)
        while j0 < m and pmz[j0] < mq - tol:
            j0 += 1
        j = j0
        acc = 0.0
        while j < m and pmz[j] <= mq + tol:
            acc += pit[j]
            j += 1
        matched_p[i] = acc

    # Weighted sqrt-cosine (mz^0.5 * int^0.5)
    wq = np.sqrt(np.maximum(qit, 0.0)) * np.power(np.maximum(qmz, 1.0), 0.5)
    wp_all = np.sqrt(np.maximum(pit, 0.0)) * np.power(np.maximum(pmz, 1.0), 0.5)
    wp_m = np.sqrt(np.maximum(matched_p, 0.0)) * np.power(np.maximum(qmz, 1.0), 0.5)
    denom = float(np.linalg.norm(wq) * np.linalg.norm(wp_all))
    wcos = float(np.dot(wq, wp_m) / denom) if denom > 1e-12 else 0.0
    # Explained intensity fraction (recall of query peaks weighted by sqrt(int))
    q_w = np.sqrt(np.maximum(qit, 0.0))
    expl = float(q_w[matched_p > 0.001].sum() / max(float(q_w.sum()), 1e-12))
    return matched_p, wcos, expl


def _neutral_loss_cos(qmz: np.ndarray, qit: np.ndarray, pmz: np.ndarray, pit: np.ndarray, prec: float) -> float:
    qnl = prec - qmz
    pnl = prec - pmz
    mq = (qnl > 2.0) & (qnl < prec - 40.0)
    mp = (pnl > 2.0) & (pnl < prec - 40.0)
    if not np.any(mq) or not np.any(mp):
        return 0.0
    qnl_s, qit_s = qnl[mq][::-1], qit[mq][::-1]
    pnl_s, pit_s = pnl[mp][::-1], pit[mp][::-1]
    # Re-sort ascending
    oq = np.argsort(qnl_s)
    op = np.argsort(pnl_s)
    _, wcos, _ = _matched_peaks_vector(qnl_s[oq], qit_s[oq], pnl_s[op], pit_s[op], tol_da=0.015, tol_ppm=20.0)
    return wcos


def _spec_entropy(p: np.ndarray) -> float:
    p = p[p > 0]
    if len(p) == 0:
        return 0.0
    p = p / p.sum()
    return float(-np.sum(p * np.log(p)))


def main():
    t0 = time.time()
    device = torch.device("cuda:0")
    ice_runner = _ti.setup_iceberg_env()

    gc.disable()
    with open(CACHE_F0, "rb") as f:
        dc = pickle.load(f)
    gc.enable()

    oof = pd.read_parquet(OOF25_P)
    # Build exact query -> (panel, mid, ordered_cands, is_true) map matching clean464
    q_meta = {}
    is_true_by_q = {}
    cands_by_q = {}
    for qid, g in oof.groupby("qid", sort=False):
        q = str(qid)
        q_meta[q] = (str(g["panel"].iloc[0]), str(g["molecule_id"].iloc[0]), str(g["eff_mode"].iloc[0]))
        is_true_by_q[q] = g["is_true"].to_numpy(dtype=bool)
        cands_by_q[q] = g["canon_smiles"].astype(str).tolist()

    # Load raw val_enveda_np.parquet so we get the EXACT collision_energy_ev array (e.g., [20, 40, 60]!)
    enp_df = pd.read_parquet(ENP_SP_P)
    enp_ce_map: dict[tuple[str, str, float], list[float]] = {}
    for r in enp_df.itertuples(index=False):
        ad_c = _fp1.norm_adduct(str(r.adduct).strip())
        prec_r = round(float(r.precursor_mz), 2)
        ce_arr = [float(x) for x in r.collision_energy_ev if float(x) >= 5.0] if hasattr(r.collision_energy_ev, "__len__") else []
        if ce_arr:
            enp_ce_map[(str(r.molecule_id), ad_c, prec_r)] = ce_arr

    # Map dc panels to qids in clean464
    dc_map = {"neg_np": dc["vg_neg"], "na_k": dc["vg_na"], "pos_np": dc["vg_pos"], "val_enveda_np": dc["vg_enveda_np"]}
    recs_by_q: dict[str, list[Any]] = {}
    for pname, groups in dc_map.items():
        for gid, _, recs, _ in groups:
            q = f"{pname}||{gid}"
            if q in q_meta:
                recs_by_q[q] = recs
    print(f"[load] Matched {len(recs_by_q)} / {len(q_meta)} clean464 queries in {time.time()-t0:.1f}s", flush=True)

    # Collect ALL unique (csmi, ad, instr, ce) jobs — INCLUDING constituent CEs for merged-CE spectra!
    jobs_set = set()
    merged_spec_count = 0
    total_spec_count = 0
    spec_ce_lists: dict[tuple[str, int], list[float]] = {}

    for q, recs in recs_by_q.items():
        pname, mid, _ = q_meta[q]
        cs_list = cands_by_q[q]
        for si, rec in enumerate(recs):
            total_spec_count += 1
            ad = _fp1.norm_adduct(rec[4])
            ce_single = float(rec[5])
            instr = str(rec[6])
            prec = float(rec[7])
            ce_list = [ce_single]
            if pname == "val_enveda_np":
                hit = enp_ce_map.get((mid, ad, round(prec, 2)))
                if hit and len(hit) > 1:
                    ce_list = hit
                    merged_spec_count += 1
            spec_ce_lists[(q, si)] = ce_list
            for csmi in cs_list:
                jobs_set.add((csmi, ad, instr, ce_single))
                for c_ev in ce_list:
                    jobs_set.add((csmi, ad, instr, float(c_ev)))

    print(f"[jobs] Total specs={total_spec_count} (merged_ce={merged_spec_count}) | unique forward jobs={len(jobs_set):,}", flush=True)

    # Load FIORA v2 Fold-0 and run all jobs on GPU 0
    ck = torch.load(str(FIORA_V2_F0), map_location="cpu", weights_only=True)
    model = _fp1.FioraPosNegModel(
        d_model=256, d_edge=64, n_heads=8, d_ff=768, n_gnn_layers=8, n_comp_layers=3, dropout=0.08
    ).to(device)
    model.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in ck["state_dict"].items()}, strict=True)
    model.eval()

    # Sort jobs by heavy atoms for tight batching
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    ha_cache = {}
    sorted_jobs = []
    for csmi, ad, instr, ce in jobs_set:
        if csmi not in ha_cache:
            m = Chem.MolFromSmiles(csmi)
            ha_cache[csmi] = int(m.GetNumHeavyAtoms()) if m is not None else 35
        sorted_jobs.append((ha_cache[csmi], csmi, ad, instr, ce))
    sorted_jobs.sort()

    t1 = time.time()
    spec_cache = _fp1.predict_val_jobs_ddp(model, sorted_jobs, device, rank=0, world_size=1)
    print(f"[infer] Predicted {len(spec_cache):,} spectra on GPU 0 in {time.time()-t1:.1f}s", flush=True)

    # Helper to compute per-spectrum candidate score vectors under multiple scoring schemes!
    schemes = [
        "base_hyb_mean",         # Exact current baseline (single CE, mean over specs, 0.5*ent + 0.5*cos)
        "base_ent_mean",         # Exact current entropy only
        "base_cos_mean",         # Exact current cosine only
        "merged_hyb_mean",       # Merged-CE multi-energy prediction + 0.5*ent + 0.5*cos
        "merged_ent_mean",       # Merged-CE + entropy only
        "base_hyb_znorm",        # Single CE + per-spectrum Z-norm mean!
        "merged_hyb_znorm",      # Merged-CE + per-spectrum Z-norm mean!
        "merged_ent_znorm",      # Merged-CE + entropy + per-spectrum Z-norm!
        "merged_hyb_entw_znorm", # Merged-CE + per-spec Z-norm weighted by sqrt(query spectral entropy)!
        "merged_idf_cos_mean",   # Merged-CE + WITHIN-CANDIDATE-POOL DIAGNOSTIC PEAK WEIGHTING (IDF-cos)!
        "merged_idf_hyb_mean",   # Merged-CE + 0.5*ent + 0.5*IDF-cos!
        "merged_idf_hyb_znorm",  # Merged-CE + 0.5*ent + 0.5*IDF-cos + per-spec Z-norm!
        "merged_nl_hyb_mean",    # Merged-CE + 0.45*ent + 0.40*cos + 0.15*NL_cos!
        "merged_full_combo",     # Merged-CE + 0.40*ent + 0.30*IDF-cos + 0.15*cos + 0.15*NL_cos + ent-weighted Z-norm!
        "merged_full_raw_combo", # Merged-CE + 0.45*ent + 0.30*IDF-cos + 0.15*cos + 0.10*NL_cos (raw mean)
    ]
    sc_out: dict[str, dict[str, np.ndarray]] = {s: {} for s in schemes}
    ent_prep_cache: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}

    def get_prep(key, mz_a, it_a):
        hit = ent_prep_cache.get(key)
        if hit is not None:
            return hit
        r = ice_runner.prep_query(
            mz_a.astype(np.float64), it_a.astype(np.float64),
            ice_runner.FLOOR, ice_runner.TOPK, ice_runner.POWER, ice_runner.ENTW,
        )
        ent_prep_cache[key] = r
        return r

    t2 = time.time()
    for q, recs in recs_by_q.items():
        cs_list = cands_by_q[q]
        K = len(cs_list)
        # Accumulate per-spectrum vectors (S, K)
        per_spec = {k: [] for k in ("b_hyb", "b_ent", "b_cos", "m_hyb", "m_ent", "m_cos", "m_idf_cos", "m_nl_cos")}
        spec_ent_ws = []

        for si, rec in enumerate(recs):
            ad = _fp1.norm_adduct(rec[4])
            ce_single = float(rec[5])
            instr = str(rec[6])
            prec = float(rec[7])
            peaks = rec[8]
            qmz = peaks[:, 0].astype(np.float64)
            qit = peaks[:, 1].astype(np.float64)
            qit_norm = qit / max(float(qit.sum()), 1e-12)
            q_ent = _spec_entropy(qit_norm)
            qm_e, qp_e = ice_runner.prep_query(
                qmz, qit, ice_runner.FLOOR, ice_runner.TOPK, ice_runner.POWER, ice_runner.ENTW
            )
            if len(qm_e) == 0:
                continue

            ce_list = spec_ce_lists[(q, si)]

            b_ent_v = np.zeros(K)
            b_cos_v = np.zeros(K)
            m_ent_v = np.zeros(K)
            m_cos_v = np.zeros(K)
            m_nl_v = np.zeros(K)
            matched_mat = np.zeros((K, len(qmz)), dtype=np.float64)
            cand_p_norms = np.zeros(K, dtype=np.float64)

            for ci, csmi in enumerate(cs_list):
                # 1. Baseline single CE
                pr_b = spec_cache.get((csmi, ad, instr, ce_single))
                if pr_b is not None:
                    pmz_b, pit_b = pr_b
                    pm_e, pp_e = get_prep(("b", csmi, ad, instr, ce_single), pmz_b, pit_b)
                    b_ent_v[ci] = float(ice_runner.entropy_sim(qm_e, qp_e, pm_e, pp_e, ice_runner.TOL, ice_runner.PPM))
                    _, b_cos_v[ci], _ = _matched_peaks_vector(qmz, qit, pmz_b, pit_b)

                # 2. Merged CE (if len(ce_list) > 1, merge constituent predicted spectra!)
                if len(ce_list) > 1:
                    sub_specs = [spec_cache[(csmi, ad, instr, float(c))] for c in ce_list if (csmi, ad, instr, float(c)) in spec_cache]
                    if sub_specs:
                        pmz_m, pit_m = _merge_pred_specs(sub_specs)
                        pm_em, pp_em = get_prep(("m", csmi, ad, instr, tuple(ce_list)), pmz_m, pit_m)
                        m_ent_v[ci] = float(ice_runner.entropy_sim(qm_e, qp_e, pm_em, pp_em, ice_runner.TOL, ice_runner.PPM))
                        mp_vec, m_cos_v[ci], _ = _matched_peaks_vector(qmz, qit, pmz_m, pit_m)
                        matched_mat[ci] = mp_vec
                        wp_all = np.sqrt(np.maximum(pit_m, 0.0)) * np.power(np.maximum(pmz_m, 1.0), 0.5)
                        cand_p_norms[ci] = float(np.linalg.norm(wp_all))
                        m_nl_v[ci] = _neutral_loss_cos(qmz, qit, pmz_m, pit_m, prec)
                else:
                    m_ent_v[ci] = b_ent_v[ci]
                    m_cos_v[ci] = b_cos_v[ci]
                    if pr_b is not None:
                        pmz_b, pit_b = pr_b
                        mp_vec, _, _ = _matched_peaks_vector(qmz, qit, pmz_b, pit_b)
                        matched_mat[ci] = mp_vec
                        wp_all = np.sqrt(np.maximum(pit_b, 0.0)) * np.power(np.maximum(pmz_b, 1.0), 0.5)
                        cand_p_norms[ci] = float(np.linalg.norm(wp_all))
                        m_nl_v[ci] = _neutral_loss_cos(qmz, qit, pmz_b, pit_b, prec)

            # Compute WITHIN-CANDIDATE-POOL ISOMER-DIAGNOSTIC PEAK WEIGHTS (IDF / variance across K isomers!)
            # Peaks where candidates DISAGREE (std across candidates high, or matched by fewer candidates) get upweighted!
            sqrt_mp = np.sqrt(np.maximum(matched_mat, 0.0))  # (K, Q)
            peak_std = sqrt_mp.std(axis=0)  # (Q,)
            peak_df = (matched_mat > 0.002).mean(axis=0)  # fraction of candidates predicting this peak
            # Smooth diagnostic boost: 1.0 + 1.5 * idf + 1.0 * norm_std
            idf_w = 1.0 + 1.2 * (1.0 - peak_df) + 1.5 * (peak_std / (peak_std.mean() + 1e-8))
            wq_idf = np.sqrt(np.maximum(qit, 0.0)) * np.power(np.maximum(qmz, 1.0), 0.5) * idf_w
            wq_idf_norm = float(np.linalg.norm(wq_idf)) + 1e-12
            wp_idf = sqrt_mp * np.power(np.maximum(qmz, 1.0), 0.5)[None, :] * idf_w[None, :]
            m_idf_cos_v = (wp_idf @ wq_idf) / (wq_idf_norm * np.maximum(cand_p_norms, 1e-8))

            per_spec["b_hyb"].append(0.5 * b_ent_v + 0.5 * b_cos_v)
            per_spec["b_ent"].append(b_ent_v)
            per_spec["b_cos"].append(b_cos_v)
            per_spec["m_hyb"].append(0.5 * m_ent_v + 0.5 * m_cos_v)
            per_spec["m_ent"].append(m_ent_v)
            per_spec["m_cos"].append(m_cos_v)
            per_spec["m_idf_cos"].append(m_idf_cos_v)
            per_spec["m_nl_cos"].append(m_nl_v)
            # Weight by informative spectral richness: sqrt(entropy + 0.25)
            spec_ent_ws.append(math.sqrt(max(q_ent, 0.0) + 0.25))

        w_s = np.asarray(spec_ent_ws, dtype=np.float64)
        w_s = w_s / max(float(w_s.sum()), 1e-12)

        def agg_mean(key):
            return np.mean(np.stack(per_spec[key], axis=0), axis=0)

        def agg_znorm(key, weighted=False):
            zs = np.stack([zscore_1d(v) for v in per_spec[key]], axis=0)
            return (zs * w_s[:, None]).sum(axis=0) if weighted else zs.mean(axis=0)

        sc_out["base_hyb_mean"][q] = agg_mean("b_hyb")
        sc_out["base_ent_mean"][q] = agg_mean("b_ent")
        sc_out["base_cos_mean"][q] = agg_mean("b_cos")
        sc_out["merged_hyb_mean"][q] = agg_mean("m_hyb")
        sc_out["merged_ent_mean"][q] = agg_mean("m_ent")
        sc_out["base_hyb_znorm"][q] = agg_znorm("b_hyb", False)
        sc_out["merged_hyb_znorm"][q] = agg_znorm("m_hyb", False)
        sc_out["merged_ent_znorm"][q] = agg_znorm("m_ent", False)
        sc_out["merged_hyb_entw_znorm"][q] = agg_znorm("m_hyb", True)
        sc_out["merged_idf_cos_mean"][q] = agg_mean("m_idf_cos")

        m_idf_hyb = [0.5 * e + 0.5 * ic for e, ic in zip(per_spec["m_ent"], per_spec["m_idf_cos"])]
        sc_out["merged_idf_hyb_mean"][q] = np.mean(np.stack(m_idf_hyb, axis=0), axis=0)
        sc_out["merged_idf_hyb_znorm"][q] = np.mean(np.stack([zscore_1d(v) for v in m_idf_hyb], axis=0), axis=0)

        m_nl_hyb = [0.45 * e + 0.40 * c + 0.15 * nl for e, c, nl in zip(per_spec["m_ent"], per_spec["m_cos"], per_spec["m_nl_cos"])]
        sc_out["merged_nl_hyb_mean"][q] = np.mean(np.stack(m_nl_hyb, axis=0), axis=0)

        m_full = [
            0.40 * zscore_1d(e) + 0.30 * zscore_1d(ic) + 0.15 * zscore_1d(c) + 0.15 * zscore_1d(nl)
            for e, ic, c, nl in zip(per_spec["m_ent"], per_spec["m_idf_cos"], per_spec["m_cos"], per_spec["m_nl_cos"])
        ]
        sc_out["merged_full_combo"][q] = (np.stack(m_full, axis=0) * w_s[:, None]).sum(axis=0)

        m_full_raw = [
            0.45 * e + 0.30 * ic + 0.15 * c + 0.10 * nl
            for e, ic, c, nl in zip(per_spec["m_ent"], per_spec["m_idf_cos"], per_spec["m_cos"], per_spec["m_nl_cos"])
        ]
        sc_out["merged_full_raw_combo"][q] = np.mean(np.stack(m_full_raw, axis=0), axis=0)

    print(f"[score] Scored all {len(schemes)} schemes in {time.time()-t2:.1f}s\n", flush=True)

    q_all = list(recs_by_q.keys())
    q_enp = [q for q in q_all if q_meta[q][0] == "val_enveda_np"]
    q_c223 = [q for q in q_all if q_meta[q][0] != "val_enveda_np"]
    q_pos = [q for q in q_all if q_meta[q][2] == "pos_only"]
    q_dual = [q for q in q_all if q_meta[q][2] == "dual_mode"]
    q_neg = [q for q in q_all if q_meta[q][2] == "neg_only"]
    q_nak = [q for q in q_all if q_meta[q][2] == "na_k"]

    base_all = eval_scores_dict(sc_out["base_hyb_mean"], is_true_by_q, q_all)["mrr"]
    res_table = {}
    print(f"{'Scheme':24s} | {'ALL464':>8s} ({'dALL':>8s}) | {'ENP241':>8s} | {'C223':>8s} | {'pos':>7s} {'dual':>7s} {'neg':>7s} {'nak':>7s}")
    print("-" * 105)
    for s in schemes:
        ra = eval_scores_dict(sc_out[s], is_true_by_q, q_all)
        re = eval_scores_dict(sc_out[s], is_true_by_q, q_enp)
        rc = eval_scores_dict(sc_out[s], is_true_by_q, q_c223)
        rp = eval_scores_dict(sc_out[s], is_true_by_q, q_pos)
        rd = eval_scores_dict(sc_out[s], is_true_by_q, q_dual)
        rn = eval_scores_dict(sc_out[s], is_true_by_q, q_neg)
        rk = eval_scores_dict(sc_out[s], is_true_by_q, q_nak)
        da = ra["mrr"] - base_all
        res_table[s] = {"all": ra, "enp241": re, "clean223": rc, "pos": rp, "dual": rd, "neg": rn, "nak": rk, "delta_all": round(da, 5)}
        print(
            f"{s:24s} | {ra['mrr']:8.5f} ({da:+8.5f}) | {re['mrr']:8.5f} | {rc['mrr']:8.5f} | "
            f"{rp['mrr']:7.4f} {rd['mrr']:7.4f} {rn['mrr']:7.4f} {rk['mrr']:7.4f}"
        )

    (OUT_DIR / "phase1_hyp4_fiora_scoring.json").write_text(json.dumps(res_table, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {OUT_DIR / 'phase1_hyp4_fiora_scoring.json'}")


if __name__ == "__main__":
    main()
