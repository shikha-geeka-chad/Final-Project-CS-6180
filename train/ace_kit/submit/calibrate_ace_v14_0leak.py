#!/usr/bin/env python3
"""Measured replay entry point. Run prepare_measured_replay and score_measured_replay first.

Historical helpers below are conditional ranking diagnostics on proxy scores.
They do not replicate Kaggle's pipeline or measure PubChem retrieval.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path("/workspace/casmi26")
OOF464_P = ROOT / "research_v13" / "oof464_ace_v13_weapons_exact.parquet"
FULL_S3_P = ROOT / "research_recall_550" / "stage1_stage3_merged_0leak.parquet"
OUT_JSON = ROOT / "submit" / "ace_v14_calibration_report.json"


def z1d(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    ok = np.isfinite(v)
    if int(ok.sum()) < 2:
        return np.zeros_like(v, dtype=np.float64)
    sd = float(v[ok].std())
    return np.where(ok, (v - float(v[ok].mean())) / sd, 0.0) if sd > 1e-8 else np.zeros_like(v, dtype=np.float64)


def z_ddof1(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    ok = np.isfinite(v)
    n = int(ok.sum())
    if n < 2:
        return np.zeros_like(v, dtype=np.float64)
    mu = float(v[ok].mean())
    sd = float(v[ok].std(ddof=1))
    return np.where(ok, (v - mu) / sd, 0.0) if sd > 1e-12 else np.zeros_like(v, dtype=np.float64)


def softmax_np(x: np.ndarray, temp: float = 0.50) -> np.ndarray:
    z = (np.asarray(x, dtype=np.float64) - float(np.max(x))) / max(float(temp), 1e-4)
    e = np.exp(np.clip(z, -60.0, 0.0))
    return e / max(float(e.sum()), 1e-12)


def hybrid_zrrf_vec(cols_w: list[tuple[np.ndarray, float]], rrf_alpha: float = 0.25, k_rrf: float = 4.0) -> np.ndarray:
    """Compute Hybrid Z-RRF signal (0.75*z_lin + 0.25*z_rrf), standardized to unit variance."""
    n = len(cols_w[0][0])
    z_lin = np.zeros(n, dtype=np.float64)
    rrf = np.zeros(n, dtype=np.float64)
    w_tot = 0.0
    n_active = 0
    for arr, w in cols_w:
        if w <= 0.0:
            continue
        ok = np.isfinite(arr)
        if int(ok.sum()) < 2:
            continue
        zc = z1d(arr)
        z_lin += w * zc
        o = np.argsort(-np.where(ok, arr, -1e18), kind="stable")
        rk = np.empty(n, dtype=np.float64)
        rk[o] = np.arange(n, dtype=np.float64)
        rrf += w * np.where(ok, 1.0 / (k_rrf + rk), 0.0)
        w_tot += w
        n_active += 1
    if w_tot <= 0.0:
        return np.zeros(n, dtype=np.float64)
    z_lin = z1d(z_lin / w_tot)
    if rrf_alpha > 0.0 and n_active >= 2:
        z_rrf = z1d(rrf / w_tot)
        return z1d((1.0 - rrf_alpha) * z_lin + rrf_alpha * z_rrf)
    return z_lin


def mrr_of_order(order: np.ndarray, is_true: np.ndarray) -> tuple[float, float]:
    hits = np.flatnonzero(is_true[order[:25]])
    if len(hits) == 0:
        return 0.0, 0.0
    rk = int(hits[0]) + 1
    return 1.0 / rk, (1.0 if rk == 1 else 0.0)


# ==============================================================================
# PART 1: Clean464 (enp241 + clean223) — C1 Fusion Weights, w_log, Order, & C2
# ==============================================================================
def run_clean464_suite() -> dict[str, Any]:
    df = pd.read_parquet(OOF464_P)
    # Build per-query records
    queries = []
    for qid, g in df.groupby("qid", sort=False):
        # All 464 cache groups stored the correct answer first.
        g = g.sort_values("canon_ik14").reset_index(drop=True)
        is_t = g["is_true"].to_numpy(dtype=bool)
        if not is_t.any():
            continue
        mg = str(g["eff_mode"].iloc[0])
        pnl = str(g["panel"].iloc[0])
        # Build realistic anchors:
        # 1) sanpier_6P_proxy (for covered: V10 + GL1 + ICE + 0.15*Pop; for blind: V10 + 0.15*Pop)
        # 2) weak_v4g_proxy (fpnet + 0.25*Pop, simulating STRAT-reverted weak mols)
        v10 = z1d(g["jnliang_v10_cv"].to_numpy(dtype=np.float64))
        gl1 = z1d(g["glacier_v1_5f"].to_numpy(dtype=np.float64))
        gl3 = z1d(g["ace_v13_glacier_5f"].to_numpy(dtype=np.float64))
        fi2 = z1d(g["fiora_v2_5f"].to_numpy(dtype=np.float64))
        px = z1d(g["ace_v13_physcross_5f"].to_numpy(dtype=np.float64))
        ice = z1d(g["iceberg_posneg"].to_numpy(dtype=np.float64))
        icx = z1d(g["isomercross_pro"].to_numpy(dtype=np.float64))
        fp3 = z1d(g["fp3_10226_z"].to_numpy(dtype=np.float64))
        cos8 = z1d(g["cosmo_8arch_z"].to_numpy(dtype=np.float64))
        ma_sup = z1d(g["ace_msalign_super_z"].to_numpy(dtype=np.float64))
        fc = z1d(g["ace_fragcross_z"].to_numpy(dtype=np.float64))
        fpn = z1d(g["fpnet_fold0"].to_numpy(dtype=np.float64))
        pop = z1d(g["pop_z"].to_numpy(dtype=np.float64))
        is_cov = mg in ("pos_only", "dual_mode")

        anc_6p = (0.35 * v10 + 0.25 * gl1 + 0.20 * ice + 0.20 * pop) if is_cov else (0.80 * v10 + 0.20 * pop)
        anc_wk = 0.70 * fpn + 0.30 * pop
        anc_v10 = v10

        queries.append(dict(
            qid=str(qid), pnl=pnl, mg=mg, is_cov=is_cov, is_true=is_t,
            v10=v10, gl1=gl1, gl3=gl3, fi2=fi2, px=px, ice=ice, icx=icx,
            fp3=fp3, cos8=cos8, ma=ma_sup, fc=fc, fpn=fpn, pop=pop,
            raw_gl3=g["ace_v13_glacier_5f"].to_numpy(dtype=np.float64),
            raw_fi2=g["fiora_v2_5f"].to_numpy(dtype=np.float64),
            anc_6p=anc_6p, anc_wk=anc_wk, anc_v10=anc_v10,
            extlib_b1=bool(g["extlib_band1"].iloc[0]) if "extlib_band1" in g.columns else False,
        ))

    def get_sig_v12b(q: dict[str, Any]) -> np.ndarray:
        """Historical v12b proxy."""
        mg = q["mg"]
        if mg == "pos_only":
            cols = [(q["v10"], 0.22), (q["gl1"], 0.10), (q["fi2"], 0.14), (q["ice"], 0.08),
                    (q["icx"], 0.01), (q["fp3"], 0.14), (q["cos8"], 0.11), (q["ma"], 0.10), (q["fc"], 0.06)]
        elif mg == "dual_mode":
            cols = [(q["v10"], 0.15), (q["gl1"], 0.15), (q["fi2"], 0.18), (q["ice"], 0.12),
                    (q["icx"], 0.03), (q["fp3"], 0.12), (q["cos8"], 0.05), (q["ma"], 0.08), (q["fc"], 0.08)]
        elif mg == "neg_only":
            cols = [(q["v10"], 0.27), (q["gl1"], 0.26), (q["fi2"], 0.17), (q["fp3"], 0.08), (q["cos8"], 0.22)]
        else:
            cols = [(q["v10"], 0.45), (q["gl1"], 0.06), (q["fi2"], 0.20), (q["fp3"], 0.04), (q["cos8"], 0.25)]
        return hybrid_zrrf_vec(cols, rrf_alpha=0.25, k_rrf=4.0)

    def get_sig_cosmo0532(q: dict[str, Any]) -> np.ndarray:
        """Proxy: only V10 is available for the four-model component."""
        cols = [(q["cos8"], 0.55), (q["v10"], 0.45)]
        return hybrid_zrrf_vec(cols, rrf_alpha=0.25, k_rrf=4.0)

    def get_sig_v14(q: dict[str, Any]) -> np.ndarray:
        """Ace v14 Balanced Orthogonal Super-Ensemble (GL3 + FI2 + PhysCross + Cosmo8 + MSAlign + FragCross + ICE + FP3 + 4P).
        Gives strong orthogonal family weight (20-26% Cosmo8, 18-24% GL3, 14-18% FI2, 10-14% PhysCross, 8-12% MSAlign, 6-8% FragCross)!
        """
        mg = q["mg"]
        if mg == "pos_only":
            cols = [
                (q["gl3"], 0.18), (q["fi2"], 0.14), (q["px"], 0.10), (q["ice"], 0.05),
                (q["cos8"], 0.20), (q["ma"], 0.10), (q["fc"], 0.06),
                (q["fp3"], 0.08), (q["v10"], 0.09),
            ]
        elif mg == "dual_mode":
            cols = [
                (q["gl3"], 0.20), (q["fi2"], 0.16), (q["px"], 0.12), (q["ice"], 0.06),
                (q["cos8"], 0.15), (q["ma"], 0.09), (q["fc"], 0.07),
                (q["fp3"], 0.07), (q["v10"], 0.08),
            ]
        elif mg == "neg_only":
            cols = [
                (q["gl3"], 0.26), (q["fi2"], 0.16), (q["px"], 0.10),
                (q["cos8"], 0.26), (q["ma"], 0.05), (q["fc"], 0.03),
                (q["fp3"], 0.04), (q["v10"], 0.10),
            ]
        else:  # na_k
            cols = [
                (q["gl3"], 0.12), (q["fi2"], 0.18), (q["px"], 0.10),
                (q["cos8"], 0.28), (q["ma"], 0.06), (q["fc"], 0.04),
                (q["fp3"], 0.04), (q["v10"], 0.18),
            ]
        return hybrid_zrrf_vec(cols, rrf_alpha=0.25, k_rrf=4.0)

    # 1A. Standalone full-ranking MRR@25 (no anchor)
    res_standalone = {}
    for name, fn in [
        ("sanpier_6P_proxy", lambda q: q["anc_6p"]),
        ("cosmorin_0532_sig", get_sig_cosmo0532),
        ("ace_v12b_sig", get_sig_v12b),
        ("ace_v14_sig", get_sig_v14),
        ("ace_v14_sig_plus_015pop", lambda q: get_sig_v14(q) + 0.15 * q["pop"]),
    ]:
        buckets = defaultdict(list)
        for q in queries:
            sc = fn(q)
            ord_i = np.argsort(-sc, kind="stable")
            mrr, r1 = mrr_of_order(ord_i, q["is_true"])
            buckets["clean464"].append((mrr, r1))
            buckets["enp241" if q["pnl"] == "val_enveda_np" else "clean223"].append((mrr, r1))
            buckets[q["mg"]].append((mrr, r1))
        res_standalone[name] = {
            k: dict(n=len(v), mrr=round(float(np.mean([x[0] for x in v])), 5), r1=round(float(np.mean([x[1] for x in v])), 4))
            for k, v in buckets.items()
        }

    # 1B. KEEP1=True Ranks 2-25 C1 comparison: v12b z-prior (1/(i+2) + 1.55*sig) vs cosmorin (-log1p + w*sig) vs v14 (-log1p + w*sig)
    c1_grid = {}
    for anc_name in ("anc_6p", "anc_wk"):
        c1_grid[anc_name] = {}
        # Baseline (no rerank)
        b_mrrs = []
        for q in queries:
            ord0 = np.argsort(-q[anc_name], kind="stable")
            b_mrrs.append(mrr_of_order(ord0, q["is_true"])[0])
        c1_grid[anc_name]["base_no_rerank"] = round(float(np.mean(b_mrrs)), 5)

        for sig_name, sig_fn in [("cosmo0532", get_sig_cosmo0532), ("v12b", get_sig_v12b), ("v14", get_sig_v14)]:
            # Old broken z-prior (v12b)
            mrrs_old = []
            for q in queries:
                ord0 = np.argsort(-q[anc_name], kind="stable")
                sig = sig_fn(q)[ord0]
                K = len(ord0)
                if K >= 3:
                    z_pr = z_ddof1(np.array([1.0 / (i + 2) for i in range(K - 1)]))
                    sc_tail = z_pr + 1.55 * z_ddof1(sig[1:])
                    ord_new = np.concatenate([[ord0[0]], ord0[1:][np.argsort(-sc_tail, kind="stable")]])
                else:
                    ord_new = ord0
                mrrs_old.append(mrr_of_order(ord_new, q["is_true"])[0])
            c1_grid[anc_name][f"{sig_name}_old_zprior155"] = round(float(np.mean(mrrs_old)), 5)

            # New cosmorin-style gentle global log-rank prior: -log1p(ix) + w_log * sig
            for w_log in (0.31, 0.40, 0.50, 0.65, 0.85, 1.10):
                mrrs_new = []
                for q in queries:
                    ord0 = np.argsort(-q[anc_name], kind="stable")
                    sig = sig_fn(q)[ord0]
                    K = len(ord0)
                    ix = np.arange(K, dtype=np.float64)
                    sc = -np.log1p(ix) + w_log * sig
                    ord_new = np.concatenate([[ord0[0]], ord0[1:][np.argsort(-sc[1:], kind="stable")]])
                    mrrs_new.append(mrr_of_order(ord_new, q["is_true"])[0])
                c1_grid[anc_name][f"{sig_name}_logprior_w{w_log:.2f}"] = round(float(np.mean(mrrs_new)), 5)

    # 1C. C2 Rank-1 Unlock Calibration across Blind / Weak / Covered
    # Compute 8-family consensus on clean464 against anc_6p (covered + blind) and anc_wk (weak)!
    c2_res = {}
    for stratum, anc_key, pred_filter in [
        ("blind_vs_6p", "anc_6p", lambda q: not q["is_cov"]),
        ("weak_vs_v4g", "anc_wk", lambda q: q["mg"] == "pos_only"),
        ("covered_vs_6p", "anc_6p", lambda q: q["is_cov"]),
    ]:
        sub_qs = [q for q in queries if pred_filter(q)]
        rows_sw = []
        for q in sub_qs:
            ord0 = np.argsort(-q[anc_key], kind="stable")
            sig = get_sig_v14(q)[ord0]
            probs = softmax_np(sig, temp=0.50)
            best_i = 1 + int(np.argmax(probs[1:])) if len(ord0) >= 2 else 0
            if best_i == 0 or sig[best_i] <= sig[0]:
                continue
            lead_idx, chal_idx = int(ord0[0]), int(ord0[best_i])
            p_gap = float(probs[best_i] - probs[0])
            # 7 independent non-anchor families: GL3, FI2, PhysCross, Cosmo8, MSAlign+, FragCross, FP3
            fams = [
                float(q["gl3"][chal_idx] - q["gl3"][lead_idx]),
                float(q["fi2"][chal_idx] - q["fi2"][lead_idx]),
                float(q["px"][chal_idx] - q["px"][lead_idx]),
                float(q["cos8"][chal_idx] - q["cos8"][lead_idx]),
                float(q["ma"][chal_idx] - q["ma"][lead_idx]),
                float(q["fc"][chal_idx] - q["fc"][lead_idx]),
                float(q["fp3"][chal_idx] - q["fp3"][lead_idx]),
            ]
            n_pos = sum(1 for x in fams if x > 0.0)
            fwd3 = (fams[0] + fams[1] + fams[2]) / 3.0
            d_gl3, d_fi2, d_px = fams[0], fams[1], fams[2]
            pop_reg_gap = float((sig[best_i] + 0.20 * q["pop"][chal_idx]) - (sig[0] + 0.20 * q["pop"][lead_idx]))
            # Outcome
            win = bool(q["is_true"][chal_idx])
            loss = bool(q["is_true"][lead_idx])
            rows_sw.append(dict(
                qid=q["qid"], p_gap=p_gap, n_pos=n_pos, fwd3=fwd3,
                d_gl3=d_gl3, d_fi2=d_fi2, d_px=d_px, pop_reg_gap=pop_reg_gap,
                win=win, loss=loss,
                delta=mrr_of_order(np.r_[chal_idx, ord0[ord0 != chal_idx]], q["is_true"])[0]
                      - mrr_of_order(ord0, q["is_true"])[0],
            ))
        sw_table = []
        for min_f in (5, 6, 7):
            for pg_min in (0.15, 0.20, 0.25, 0.30, 0.40):
                for fwd_min in (0.35, 0.50, 0.70):
                    sel = [r for r in rows_sw if r["n_pos"] >= min_f and r["p_gap"] >= pg_min and r["fwd3"] >= fwd_min and r["d_gl3"] > 0.15 and r["d_fi2"] > 0.15]
                    if stratum == "covered_vs_6p":
                        sel = [r for r in sel if r["pop_reg_gap"] > 0.0]
                    w = sum(1 for r in sel if r["win"])
                    l = sum(1 for r in sel if r["loss"])
                    if w + l == 0:
                        continue
                    wr = w / (w + l)
                    net_mrr = sum(r["delta"] for r in sel) / len(sub_qs)
                    sw_table.append(dict(min_f=min_f, pg_min=pg_min, fwd_min=fwd_min, n_fire=len(sel), W=w, L=l, WR=round(wr, 4), net_mrr=round(net_mrr, 5)))
        sw_table.sort(key=lambda x: (-x["WR"] if x["WR"] < 0.90 else -1.0, -x["net_mrr"]))
        c2_res[stratum] = {"n_mols": len(sub_qs), "top_configs": sw_table[:8]}

    return {"standalone": res_standalone, "c1_grid": c1_grid, "c2_calibration": c2_res}


# ==============================================================================
# Historical six-family simulation; excluded from the measured replay.
# ==============================================================================
def _historical_six_family_proxy() -> dict[str, Any]:
    df = pd.read_parquet(FULL_S3_P)
    out = {}
    for val_name in ("val_enveda_np", "val_fold0_timstof"):
        sub = df[df["val_name"] == val_name]
        mol_groups = []
        for mid, g in sub.groupby("molecule_id", sort=False):
            g = g.sort_values("canon_ik14").reset_index(drop=True)
            is_t = g["is_true"].to_numpy(dtype=bool)
            gl3 = z1d(g["gl3_f0"].to_numpy(dtype=np.float64))
            fi2 = z1d(g["fi2_f0"].to_numpy(dtype=np.float64))
            px = z1d(g["px_f0"].to_numpy(dtype=np.float64))
            fc = z1d(g["fragcross_f0"].to_numpy(dtype=np.float64))
            ma = z1d(g["msalign_4v_z"].to_numpy(dtype=np.float64))
            fp3 = z1d(g["fp3_fused"].to_numpy(dtype=np.float64))
            s1_0leak = z1d(g["s1_4way_msal_0leak"].to_numpy(dtype=np.float64))
            v4g_pop = g["v4g_0leak_pop_full"].to_numpy(dtype=np.float64)
            v4g_nopop = g["fpn_0leak_z"].to_numpy(dtype=np.float64)
            pop = g["pop_full"].to_numpy(dtype=np.float64)
            raw_gl3 = g["gl3_f0"].to_numpy(dtype=np.float64)
            raw_fi2 = g["fi2_f0"].to_numpy(dtype=np.float64)
            mol_groups.append(dict(
                mid=str(mid), is_true=is_t, n=len(g),
                gl3=gl3, fi2=fi2, px=px, fc=fc, ma=ma, fp3=fp3,
                s1=s1_0leak, v4g_pop=v4g_pop, v4g_nopop=v4g_nopop, pop=pop,
                raw_gl3=raw_gl3, raw_fi2=raw_fi2,
            ))

        def s3_sig(m: dict[str, Any], idx: np.ndarray) -> np.ndarray:
            return hybrid_zrrf_vec([
                (m["gl3"][idx], 0.28),
                (m["fi2"][idx], 0.20),
                (m["px"][idx], 0.16),
                (m["fc"][idx], 0.12),
                (m["ma"][idx], 0.14),
                (m["fp3"][idx], 0.10),
            ], rrf_alpha=0.25, k_rrf=4.0)

        # Test:
        # (1) Baseline v4g Top-25 (With-Pop and No-Pop)
        # (2) C1-only KEEP1 on Top-25 (-log1p + w_log * sig)
        # (3) Expanded S3 Pool (Top-25 baseline + Top-25 novel by s1_4way_msal = Top-50!)
        #     with C2 Unlock FIRST -> C1 Cross-Formula Rerank SECOND!
        panel_res = {}
        for anc_label, anc_key in [("with_pop_anchor", "v4g_pop"), ("no_pop_anchor", "v4g_nopop")]:
            base_mrr, c1_only_mrr = [], []
            exp_full_mrr, exp_c2_wins, exp_c2_losses = [], 0, 0

            for m in mol_groups:
                anc = m[anc_key]
                ord_all = np.argsort(-np.where(np.isfinite(anc), anc, -1e18), kind="stable")
                top25 = ord_all[:25]
                base_mrr.append(mrr_of_order(top25, m["is_true"])[0])

                # C1-only KEEP1 on top25 (w_log=0.45)
                sig25 = s3_sig(m, top25)
                sc_c1 = -np.log1p(np.arange(len(top25), dtype=np.float64)) + 0.45 * sig25
                ord_c1 = np.concatenate([[top25[0]], top25[1:][np.argsort(-sc_c1[1:], kind="stable")]])
                c1_only_mrr.append(mrr_of_order(ord_c1, m["is_true"])[0])

                # Unified S3 Pool (Top-25 + up to 25 novel by s1_4way_msal_0leak = up to 50)
                top25_set = set(top25.tolist())
                rem = np.array([i for i in range(m["n"]) if i not in top25_set], dtype=np.int64)
                if len(rem) > 0:
                    s1_rem = m["s1"][rem]
                    nov = rem[np.argsort(-np.where(np.isfinite(s1_rem), s1_rem, -1e18), kind="stable")[:25]]
                    s3_idx = np.concatenate([top25, nov])
                else:
                    s3_idx = top25

                # Stage-3 scoring on ALL s3_idx (up to 50)
                sig50 = s3_sig(m, s3_idx)
                # Calibrated Pop/S1 regularization for C2 & C1
                pop_s3 = z1d(m["pop"][s3_idx])
                s1_s3 = z1d(m["s1"][s3_idx])
                reg_sig50 = z1d(sig50 + 0.15 * s1_s3 + (0.18 * pop_s3 if anc_label == "with_pop_anchor" else 0.0))

                # Step A: C2 Unlock FIRST (over s3_idx!)
                probs = softmax_np(reg_sig50, temp=0.50)
                lead_pos = 0
                best_pos = 1 + int(np.argmax(probs[1:])) if len(s3_idx) >= 2 else 0
                swapped = False
                if best_pos > 0 and reg_sig50[best_pos] > reg_sig50[lead_pos]:
                    pg = float(probs[best_pos] - probs[lead_pos])
                    li, ci = int(s3_idx[lead_pos]), int(s3_idx[best_pos])
                    # 6 families in realistic pool: gl3, fi2, px, fc, ma, fp3
                    fams = [
                        float(z1d(m["gl3"][s3_idx])[best_pos] - z1d(m["gl3"][s3_idx])[0]),
                        float(z1d(m["fi2"][s3_idx])[best_pos] - z1d(m["fi2"][s3_idx])[0]),
                        float(z1d(m["px"][s3_idx])[best_pos] - z1d(m["px"][s3_idx])[0]),
                        float(z1d(m["fc"][s3_idx])[best_pos] - z1d(m["fc"][s3_idx])[0]),
                        float(z1d(m["ma"][s3_idx])[best_pos] - z1d(m["ma"][s3_idx])[0]),
                        float(z1d(m["fp3"][s3_idx])[best_pos] - z1d(m["fp3"][s3_idx])[0]),
                    ]
                    n_agree = sum(1 for x in fams if x > 0.0)
                    fwd3 = (fams[0] + fams[1] + fams[2]) / 3.0
                    is_novel = best_pos >= 25
                    # Gate: novel keyhole requires strong absolute physics + >=5/6 agree + pg>=0.25
                    if is_novel:
                        ok_sw = (n_agree >= 5 and pg >= 0.25 and fwd3 >= 0.50
                                 and m["raw_gl3"][ci] >= 0.45 and m["raw_fi2"][ci] >= 0.45)
                    else:
                        ok_sw = (n_agree >= 5 and pg >= 0.20 and fwd3 >= 0.45 and fams[0] > 0.15 and fams[1] > 0.15)
                    if ok_sw:
                        swapped = True
                        if m["is_true"][ci]:
                            exp_c2_wins += 1
                        elif m["is_true"][li]:
                            exp_c2_losses += 1
                        # Move best_pos to 0, old 0 to 1
                        perm_c2 = [best_pos, 0] + [k for k in range(1, len(s3_idx)) if k != best_pos]
                        s3_after_c2 = s3_idx[perm_c2]
                        sig_after_c2 = reg_sig50[perm_c2]
                    else:
                        s3_after_c2 = s3_idx
                        sig_after_c2 = reg_sig50
                else:
                    s3_after_c2 = s3_idx
                    sig_after_c2 = reg_sig50

                # Step B: C1 Cross-Formula Ranks 2..25 Rerank SECOND (with gentle log-rank prior + novel entry prior!)
                ix_c1 = np.arange(len(s3_after_c2), dtype=np.float64)
                # Cap novel entry prior at ix=28 so true high-scoring novel candidates can enter Ranks 2..25 cleanly!
                ix_c1 = np.minimum(ix_c1, 28.0)
                sc_final = -np.log1p(ix_c1) + 0.55 * sig_after_c2
                ord_final = np.concatenate([[s3_after_c2[0]], s3_after_c2[1:][np.argsort(-sc_final[1:], kind="stable")]])[:25]
                exp_full_mrr.append(mrr_of_order(ord_final, m["is_true"])[0])

            wr_exp = exp_c2_wins / max(1, exp_c2_wins + exp_c2_losses)
            panel_res[anc_label] = dict(
                n=len(mol_groups),
                base_top25_mrr=round(float(np.mean(base_mrr)), 5),
                c1_only_keep1_mrr=round(float(np.mean(c1_only_mrr)), 5),
                v14_expanded50_c2_then_c1_mrr=round(float(np.mean(exp_full_mrr)), 5),
                delta_vs_base=round(float(np.mean(exp_full_mrr) - np.mean(base_mrr)), 5),
                c2_W=exp_c2_wins, c2_L=exp_c2_losses, c2_WR=round(wr_exp, 4),
            )
        out[val_name] = panel_res
    return out


def run_realistic_pool_suite() -> dict[str, Any]:
    from evaluate_measured_replay import run
    return run()


def main() -> None:
    report = run_realistic_pool_suite()
    OUT_JSON.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
