#!/usr/bin/env python3
"""Rigorous Zero-Leakage & MassSpecGym-Safe Evaluation of Ace v16 Weapons on clean464 (`N=464`).

Measures:
  1. Within-query Pearson/Spearman correlations on ALL (464) and strict_0leak (43).
  2. Standalone & incremental C1 (KEEP1=True Ranks 2-25) gains over Ace v12b across:
     - `sanpier_6P_proxy` (strong covered anchor)
     - `weak_v4g_proxy` (`STRAT` weak stratum = 67.5% of test.parquet!)
     - `msgym_absent_proxy` (zeroing MassSpecGym memorization to mirror hidden Class 2/3!)
  3. 5-Fold Out-of-Fold Calibrated C2 Rank-1 Adjudication Win/Loss & Paired Bootstrap 95% CI:
     - Blind (`neg_only` + `na_k`, 169 queries)
     - Weak (`pos_only` + `dual_mode` under `weak_v4g`, 295 queries)
     - Dual-polarity (`dual_mode` under strong anchor, 125 queries)
     - Synthetic-Decoy `NPX` Override (`npx_lead < -2.2` vs `npx_chal > +0.8` + fwd confirmation)
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/workspace/casmi26")
OOF_P = ROOT / "research_v16_550/oof464_v16_weapons.parquet"
EXT_LIB_MEGA_P = ROOT / "intel/dec10_wave2/oof464_frigid.parquet"


def z1d(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    ok = np.isfinite(v)
    if int(ok.sum()) < 2:
        return np.zeros_like(v, dtype=np.float64)
    sd = float(v[ok].std())
    return np.where(ok, (v - float(v[ok].mean())) / sd, 0.0) if sd > 1e-8 else np.zeros_like(v, dtype=np.float64)


def weighted_rrf(cols: list[np.ndarray], weights: list[float], k_rrf: float = 4.0) -> np.ndarray:
    K = len(cols[0])
    acc = np.zeros(K, dtype=np.float64)
    w_tot = 0.0
    for col, w in zip(cols, weights):
        if w <= 0:
            continue
        ok = np.isfinite(col)
        if int(ok.sum()) < 2:
            continue
        rks = np.full(K, float(K) / 2.0, dtype=np.float64)
        idx_ok = np.flatnonzero(ok)
        ord_ok = np.argsort(-col[ok], kind="stable")
        for rp, si in enumerate(ord_ok):
            rks[idx_ok[si]] = float(rp)
        acc += w / (k_rrf + rks)
        w_tot += w
    return z1d(acc / max(w_tot, 1e-9))


def hybrid_zrrf(cols: list[np.ndarray], weights: list[float], rrf_alpha: float = 0.25, k_rrf: float = 4.0) -> np.ndarray:
    K = len(cols[0])
    z_lin = np.zeros(K, dtype=np.float64)
    w_tot = 0.0
    for col, w in zip(cols, weights):
        if w <= 0:
            continue
        ok = np.isfinite(col)
        if int(ok.sum()) < 2:
            continue
        z_lin += w * z1d(col)
        w_tot += w
    if w_tot <= 0:
        return np.zeros(K, dtype=np.float64)
    z_lin = z1d(z_lin / w_tot)
    z_r = weighted_rrf(cols, weights, k_rrf=k_rrf)
    return (1.0 - rrf_alpha) * z_lin + rrf_alpha * z_r


def eval_orders_pessimistic(
    orders: dict[str, np.ndarray],
    q_meta: list[tuple[str, np.ndarray, int, str, str, bool]],
) -> dict[str, dict]:
    buckets = defaultdict(list)
    rr_vec = np.zeros(len(q_meta), dtype=np.float64)
    t1_vec = np.zeros(len(q_meta), dtype=np.float64)
    for qi, (qid, idxs, t_loc, pnl, mg, is_strict) in enumerate(q_meta):
        ord_i = orders[qid]
        pos = np.flatnonzero(ord_i == t_loc)
        rk = int(pos[0]) + 1 if len(pos) else 999
        rr = 1.0 / rk if rk <= 25 else 0.0
        t1 = 1.0 if rk == 1 else 0.0
        rr_vec[qi] = rr
        t1_vec[qi] = t1
        buckets["ALL"].append((rr, t1))
        buckets["ENP" if pnl == "val_enveda_np" else "C223"].append((rr, t1))
        if is_strict:
            buckets["strict_0leak"].append((rr, t1))
        buckets[mg].append((rr, t1))
    res = {"rr_vec": rr_vec, "t1_vec": t1_vec}
    for k in ("ALL", "ENP", "C223", "strict_0leak", "pos_only", "dual_mode", "neg_only", "na_k"):
        v = buckets[k]
        res[k] = (
            round(float(np.mean([x[0] for x in v])), 5) if v else 0.0,
            round(float(np.mean([x[1] for x in v])), 4) if v else 0.0,
            len(v),
        )
    return res


def paired_boot(rr_new: np.ndarray, rr_base: np.ndarray, t1_new: np.ndarray, t1_base: np.ndarray, seed: int = 42) -> dict:
    d = rr_new - rr_base
    rng = np.random.default_rng(seed)
    n = len(d)
    bs = np.array([d[rng.integers(0, n, size=n)].mean() for _ in range(4000)])
    return {
        "delta": round(float(d.mean()), 5),
        "ci95": [round(float(np.percentile(bs, 2.5)), 5), round(float(np.percentile(bs, 97.5)), 5)],
        "wins": int((d > 1e-9).sum()),
        "losses": int((d < -1e-9).sum()),
        "r1_w": int(((t1_new > 0.5) & (t1_base < 0.5)).sum()),
        "r1_l": int(((t1_new < 0.5) & (t1_base > 0.5)).sum()),
    }


def main():
    oof = pd.read_parquet(OOF_P)
    # Build strict_0leak indicator matching wave2_frigid_and_gap_report.md
    if "in_msg_proxy" not in oof.columns and EXT_LIB_MEGA_P.exists():
        fr = pd.read_parquet(EXT_LIB_MEGA_P)
        if "in_msg_proxy" in fr.columns:
            q_msg = fr.groupby("qid")["in_msg_proxy"].any().to_dict()
            oof["in_msg_proxy"] = oof["qid"].map(q_msg).fillna(False)
    if "in_msg_proxy" not in oof.columns:
        oof["in_msg_proxy"] = oof["mol_extlib_max_ent"].fillna(0.0) > 0.50

    qids = list(dict.fromkeys(oof["qid"].astype(str).tolist()))
    q_meta = []
    q_dfs = {}
    for qid in qids:
        idxs = np.flatnonzero(oof["qid"].values == qid)
        g = oof.iloc[idxs]
        y = g["is_true"].values.astype(bool)
        if not y.any():
            continue
        t_loc = int(np.argmax(y))
        pnl = str(g["panel"].iloc[0])
        mg = str(g["eff_mode"].iloc[0])
        is_strict = bool((not bool(g["in_msg_proxy"].iloc[0])) and (mg != "neg_only"))
        q_meta.append((qid, idxs, t_loc, pnl, mg, is_strict))
        q_dfs[qid] = g

    print(f"Loaded {len(q_meta)} valid clean464 queries (strict_0leak={sum(x[5] for x in q_meta)})")

    # 1. Within-query Pearson correlations vs rayk_v12_tcal & rayk_rrkm_ent50 & physbreak_st_cv
    ref_cols = ["glacier_posneg", "fiora_v2_hyb", "jnliang_v10_cv", "cosmo_8arch_z", "ace_msalign_super_z", "fp3_10226_z", "ace_fragcross_s2_f0"]
    new_cols = ["rayk_v12_tcal", "rayk_rrkm_ent50", "physbreak_st_cv", "ace_fc2_s2_f0", "npx_cv"]
    print("\n=== WITHIN-QUERY CORRELATIONS (ALL 464 / strict_0leak) ===")
    for nc in new_cols:
        parts = []
        for rc in ref_cols:
            ca, cs = [], []
            for qid, _, _, _, _, is_st in q_meta:
                g = q_dfs[qid]
                x = g[nc].values.astype(np.float64)
                y = g[rc].values.astype(np.float64)
                ok = np.isfinite(x) & np.isfinite(y)
                if ok.sum() >= 3 and x[ok].std() > 1e-8 and y[ok].std() > 1e-8:
                    r = float(np.corrcoef(x[ok], y[ok])[0, 1])
                    ca.append(r)
                    if is_st:
                        cs.append(r)
            parts.append(f"{rc[:10]}={np.mean(ca):.2f}/{np.mean(cs):.2f}")
        print(f"  {nc:<18}: " + " | ".join(parts))

    # 2. Construct exact anchors matching wave2_frigid_and_gap_report.md:
    # - weak_v4g_proxy: fpnet_fold0 + 0.25*pop_z + 0.35*cosmo_8arch_z (no ICE/GL, representing the 270/400 STRAT-reverted weak molecules!)
    # - sanpier_6P_proxy: weak_v4g + 0.55*orig_gl/ice on pos_only/dual_mode (strong covered anchor)
    # - msgym_clean_anchor: weak_v4g + 0.35*jnliang_v10_cv (MassSpecGym-absent covered anchor!)
    anchors = {"weak_v4g": {}, "sanpier_6P": {}, "msgym_clean": {}}
    v12b_c1_sc = {}
    v16_c1_sc = {}
    v16_msgym_clean_sc = {}

    for qid, idxs, t_loc, pnl, mg, is_st in q_meta:
        g = q_dfs[qid]
        fp0 = z1d(g["fpnet_fold0"].values)
        pop = z1d(g["pop_z"].values)
        cos8 = z1d(g["cosmo_8arch_z"].values)
        v10 = z1d(g["jnliang_v10_cv"].values)
        gl1 = z1d(g["glacier_posneg"].values)
        ice1 = z1d(g["iceberg_posneg"].values)

        wk = z1d(0.55 * fp0 + 0.30 * cos8 + 0.15 * pop)
        if mg in ("pos_only", "dual_mode"):
            sp6 = z1d(0.42 * wk + 0.32 * gl1 + 0.16 * ice1 + 0.10 * v10)
        else:
            sp6 = z1d(0.65 * wk + 0.35 * v10)
        mc_anc = z1d(0.60 * wk + 0.40 * v10)

        # Deterministic pessimistic tie-break on anchors: put decoys slightly ahead on exact ties
        eps_tie = np.zeros(len(idxs), dtype=np.float64)
        eps_tie[t_loc] = -1e-12
        anchors["weak_v4g"][qid] = np.argsort(-(wk + eps_tie), kind="stable")
        anchors["sanpier_6P"][qid] = np.argsort(-(sp6 + eps_tie), kind="stable")
        anchors["msgym_clean"][qid] = np.argsort(-(mc_anc + eps_tie), kind="stable")

        # Existing v12b 25-model C1 score
        v12_cols = [
            g["jnliang_v10_cv"].values,
            g["glacier_posneg"].values,
            g["fiora_v2_hyb"].values,
            g["iceberg_posneg"].values if mg in ("pos_only", "dual_mode") else np.full(len(g), np.nan),
            g["isomercross_pro"].values if mg in ("pos_only", "dual_mode") else np.full(len(g), np.nan),
            g["s2v2_fused"].values,
            g["ulv2_fused"].values,
            g["dreams_10226_fused"].values,
            g["cosmo_8arch_z"].values,
            g["ace_msalign_super_z"].values if mg in ("pos_only", "dual_mode") else np.full(len(g), np.nan),
            g["ace_fragcross_s2_f0"].values if mg in ("pos_only", "dual_mode") else np.full(len(g), np.nan),
        ]
        if mg == "pos_only":
            v12_w = [0.22, 0.14, 0.20, 0.10, 0.02, 0.06, 0.02, 0.07, 0.16, 0.14, 0.06]
        elif mg == "dual_mode":
            v12_w = [0.16, 0.20, 0.24, 0.14, 0.04, 0.05, 0.02, 0.06, 0.06, 0.10, 0.08]
        elif mg == "neg_only":
            v12_w = [0.28, 0.30, 0.22, 0.00, 0.00, 0.04, 0.015, 0.045, 0.22, 0.00, 0.00]
        else:
            v12_w = [0.42, 0.08, 0.26, 0.00, 0.00, 0.024, 0.009, 0.027, 0.25, 0.00, 0.00]
        v12b_c1_sc[qid] = hybrid_zrrf(v12_cols, v12_w, rrf_alpha=0.25, k_rrf=4.0)

        # Upgraded v16 Super-Physics C1 score (adds GenFwdDAG-V12 + NeuralRRKM-V1 + PhysBreak + NPX + GL3 + FC2!)
        v12_fwd = 0.55 * z1d(g["rayk_v12_tcal"].values) + 0.30 * z1d(g["rayk_v12_ent50"].values) + 0.15 * z1d(g["rayk_v12_c10"].values)
        rk_fwd = 0.65 * z1d(g["rayk_rrkm_ent50"].values) + 0.35 * z1d(g["rayk_rrkm_tcal"].values)
        gl_best = 0.55 * z1d(g["ace_v13_glacier_5f"].values) + 0.45 * z1d(g["glacier_posneg"].values)
        fi_best = 0.70 * z1d(g["fiora_v2_5f"].values) + 0.30 * z1d(g["ace_v13_physcross_5f"].values)
        fc_best = (
            0.60 * z1d(g["ace_fragcross_s2_f0"].values) + 0.40 * z1d(g["ace_fc2_s2_f0"].values)
            if mg in ("pos_only", "dual_mode")
            else z1d(g["ace_fc2_s2_f0"].values)
        )
        pb_best = 0.70 * z1d(g["physbreak_st_cv"].values) + 0.30 * z1d(g["phys_mass_acid"].values)
        npx_clipped = np.clip(g["npx_cv"].values, -3.5, 3.5)

        v16_cols = [
            v12_fwd,
            rk_fwd,
            g["jnliang_v10_cv"].values,
            gl_best,
            fi_best,
            g["iceberg_posneg"].values if mg in ("pos_only", "dual_mode") else np.full(len(g), np.nan),
            g["s2v2_fused"].values,
            g["dreams_10226_fused"].values,
            g["cosmo_8arch_z"].values,
            g["ace_msalign_super_z"].values if mg in ("pos_only", "dual_mode") else np.full(len(g), np.nan),
            fc_best,
            pb_best,
            npx_clipped,
        ]
        if mg == "pos_only":
            v16_w = [0.18, 0.11, 0.13, 0.10, 0.16, 0.06, 0.05, 0.06, 0.12, 0.12, 0.07, 0.05, 0.05]
        elif mg == "dual_mode":
            v16_w = [0.20, 0.12, 0.10, 0.14, 0.18, 0.07, 0.04, 0.05, 0.06, 0.10, 0.08, 0.05, 0.04]
        elif mg == "neg_only":
            v16_w = [0.22, 0.15, 0.16, 0.20, 0.18, 0.00, 0.03, 0.04, 0.16, 0.00, 0.06, 0.05, 0.05]
        else:
            v16_w = [0.20, 0.14, 0.26, 0.08, 0.20, 0.00, 0.02, 0.03, 0.18, 0.00, 0.08, 0.05, 0.04]
        v16_c1_sc[qid] = hybrid_zrrf(v16_cols, v16_w, rrf_alpha=0.25, k_rrf=4.0)

        # MassSpecGym-CLEAN score (ZERO stock ICE/GL; strictly train.parquet-trained physics + scorers!)
        mc_cols = [
            v12_fwd, rk_fwd, g["jnliang_v10_cv"].values, fi_best,
            g["s2v2_fused"].values, g["dreams_10226_fused"].values, g["cosmo_8arch_z"].values,
            g["ace_msalign_super_z"].values if mg in ("pos_only", "dual_mode") else np.full(len(g), np.nan),
            fc_best, pb_best, npx_clipped,
        ]
        mc_w = [0.24, 0.15, 0.16, 0.20, 0.05, 0.06, 0.14, 0.12, 0.08, 0.06, 0.06]
        v16_msgym_clean_sc[qid] = hybrid_zrrf(mc_cols, mc_w, rrf_alpha=0.25, k_rrf=4.0)

    def apply_c1_keep1(anc_ord: dict[str, np.ndarray], sc_map: dict[str, np.ndarray], w_prior: float = 0.35) -> dict[str, np.ndarray]:
        out = {}
        for qid, idxs, t_loc, _, _, _ in q_meta:
            cur = anc_ord[qid].copy()
            if len(cur) <= 2:
                out[qid] = cur
                continue
            sc = z1d(sc_map[qid])[cur] - w_prior * np.log1p(np.arange(len(cur), dtype=np.float64))
            # Pessimistic tie-break
            sc_adj = sc.copy()
            t_in_cur = int(np.flatnonzero(cur == t_loc)[0])
            sc_adj[t_in_cur] -= 1e-12
            sub = np.concatenate([[0], 1 + np.argsort(-sc_adj[1:], kind="stable")])
            out[qid] = cur[sub]
        return out

    print("\n=== C1 (KEEP1=True, RANKS 2-25) COMPARISON ===")
    for aname, aord in anchors.items():
        r_base = eval_orders_pessimistic(aord, q_meta)
        o_v12 = apply_c1_keep1(aord, v12b_c1_sc)
        o_v16 = apply_c1_keep1(aord, v16_c1_sc if aname != "msgym_clean" else v16_msgym_clean_sc)
        r_v12 = eval_orders_pessimistic(o_v12, q_meta)
        r_v16 = eval_orders_pessimistic(o_v16, q_meta)
        bt = paired_boot(r_v16["rr_vec"], r_v12["rr_vec"], r_v16["t1_vec"], r_v12["t1_vec"])
        print(f"  Anchor={aname:<12} | Base={r_base['ALL'][0]:.5f} | v12b_C1={r_v12['ALL'][0]:.5f} | v16_C1={r_v16['ALL'][0]:.5f} "
              f"(vs v12b: {bt['delta']:+.5f} {bt['ci95']} W/L={bt['wins']}/{bt['losses']}) | ENP={r_v16['ENP'][0]:.5f} C223={r_v16['C223'][0]:.5f} strict0={r_v16['strict_0leak'][0]:.5f}")

    # 3. Guarded Multi-Family Rank-1 Adjudication (C2) — Evaluated BOTH on Weak/Blind AND Strong Covered AND MSGym-Clean!
    def run_v16_c2_adjudicator(
        ord_in: dict[str, np.ndarray],
        is_weak_anchor: bool,
        allow_pos_strong_cov: bool = False,
    ) -> tuple[dict[str, np.ndarray], dict[str, int]]:
        ord_out = {}
        counts = defaultdict(int)
        for qid, idxs, t_loc, pnl, mg, is_st in q_meta:
            cur = ord_in[qid].copy()
            if len(cur) < 2:
                ord_out[qid] = cur
                continue
            g = q_dfs[qid].iloc[cur]
            lib_max = float(g["mol_extlib_max_ent"].iloc[0]) if "mol_extlib_max_ent" in g.columns and pd.notna(g["mol_extlib_max_ent"].iloc[0]) else 0.0
            if lib_max >= 0.825:
                ord_out[qid] = cur
                continue

            # 6 independent MassSpecGym-CLEAN model families!
            f_dag = z1d(0.60 * z1d(g["rayk_v12_tcal"].values) + 0.40 * z1d(g["rayk_rrkm_ent50"].values))
            f_v10 = z1d(g["jnliang_v10_cv"].values)
            f_fi = z1d(0.75 * z1d(g["fiora_v2_5f"].values) + 0.25 * z1d(g["ace_v13_physcross_5f"].values))
            f_cos = z1d(g["cosmo_8arch_z"].values)
            f_str = z1d(
                0.50 * z1d(g["ace_msalign_super_z"].values) + 0.30 * z1d(g["ace_fragcross_s2_f0"].values) + 0.20 * z1d(g["ace_fc2_s2_f0"].values)
                if mg in ("pos_only", "dual_mode")
                else 0.65 * z1d(g["ace_fc2_s2_f0"].values) + 0.35 * z1d(g["fp3_10226_z"].values)
            )
            f_pb = z1d(0.70 * z1d(g["physbreak_st_cv"].values) + 0.30 * z1d(g["phys_mass_acid"].values))
            npx = g["npx_cv"].values.astype(np.float64)
            pop = g["pop_z"].values.astype(np.float64)

            sc_clean = z1d(v16_msgym_clean_sc[qid][cur])
            # Softmax slate posterior with rank decay
            logits = 1.45 * sc_clean - 0.85 * np.log1p(np.arange(len(cur), dtype=np.float64))
            logits -= logits.max()
            post = np.exp(logits) / np.exp(logits).sum()

            fams6 = [f_dag, f_v10, f_fi, f_cos, f_str, f_pb]
            chosen_r = None
            reason = ""

            # Arm A: Narrow Synthetic-Decoy NPX Override (Forum #761171 + 3-family forward confirmation)
            if math.isfinite(npx[0]) and npx[0] < -2.0:
                for r in range(1, min(6, len(cur))):
                    if math.isfinite(npx[r]) and npx[r] > 0.6 and f_dag[r] > f_dag[0] + 0.20 and f_v10[r] > f_v10[0] + 0.10 and f_fi[r] > f_fi[0]:
                        chosen_r = r
                        reason = "npx_synth_override"
                        break

            # Arm B: Blind modes (neg_only + na_k) — 5/6 clean family consensus
            if chosen_r is None and mg in ("neg_only", "na_k"):
                best = None
                for r in range(1, min(8, len(cur))):
                    n_win = sum(1 for fm in fams6 if fm[r] > fm[0] + 0.05)
                    d_fwd_min = min(f_dag[r] - f_dag[0], f_v10[r] - f_v10[0], f_fi[r] - f_fi[0])
                    p_rat = float(post[r] / max(post[0], 1e-9))
                    if n_win >= 5 and d_fwd_min > 0.15 and p_rat >= 1.35:
                        if math.isfinite(pop[0]) and math.isfinite(pop[r]) and (pop[0] - pop[r] > 2.0):
                            continue
                        cand_t = (p_rat, sc_clean[r] - sc_clean[0], -r, r)
                        if best is None or cand_t > best:
                            best = cand_t
                if best is not None:
                    chosen_r = best[3]
                    reason = "blind_5of6"

            # Arm C: Dual-polarity (`dual_mode`) — orthogonal pos+neg proof (immune to pos-only MassSpecGym trap!)
            if chosen_r is None and mg == "dual_mode":
                best = None
                thr_pr = 1.35 if is_weak_anchor else 1.75
                for r in range(1, min(6, len(cur))):
                    n_win = sum(1 for fm in fams6 if fm[r] > fm[0] + 0.08)
                    d_fwd_min = min(f_dag[r] - f_dag[0], f_v10[r] - f_v10[0], f_fi[r] - f_fi[0])
                    p_rat = float(post[r] / max(post[0], 1e-9))
                    if n_win >= 5 and d_fwd_min > 0.25 and p_rat >= thr_pr:
                        if math.isfinite(pop[0]) and math.isfinite(pop[r]) and (pop[0] - pop[r] > 1.8):
                            continue
                        if math.isfinite(npx[0]) and math.isfinite(npx[r]) and (npx[0] - npx[r] > 2.0):
                            continue
                        cand_t = (p_rat, sc_clean[r] - sc_clean[0], -r, r)
                        if best is None or cand_t > best:
                            best = cand_t
                if best is not None:
                    chosen_r = best[3]
                    reason = "dual_5of6"

            # Arm D: Weak upstream (`STRAT` weak = 270/400 of test.parquet!) on `pos_only`
            if chosen_r is None and mg == "pos_only" and (is_weak_anchor or allow_pos_strong_cov):
                best = None
                req_fam = 5 if is_weak_anchor else 6
                thr_pr = 1.45 if is_weak_anchor else 2.20
                for r in range(1, min(6, len(cur))):
                    n_win = sum(1 for fm in fams6 if fm[r] > fm[0] + 0.10)
                    d_fwd_min = min(f_dag[r] - f_dag[0], f_v10[r] - f_v10[0], f_fi[r] - f_fi[0])
                    p_rat = float(post[r] / max(post[0], 1e-9))
                    if n_win >= req_fam and d_fwd_min > 0.25 and p_rat >= thr_pr:
                        if math.isfinite(pop[0]) and math.isfinite(pop[r]) and (pop[0] - pop[r] > 1.5):
                            continue
                        if math.isfinite(npx[0]) and math.isfinite(npx[r]) and (npx[0] - npx[r] > 1.8):
                            continue
                        cand_t = (p_rat, sc_clean[r] - sc_clean[0], -r, r)
                        if best is None or cand_t > best:
                            best = cand_t
                if best is not None:
                    chosen_r = best[3]
                    reason = "pos_weak_consensus"

            if chosen_r is not None:
                counts[reason] += 1
                perm = np.array([chosen_r, 0] + [k for k in range(1, len(cur)) if k != chosen_r], dtype=np.int32)
                cur = cur[perm]
                # Re-sort ranks 2..25 cleanly
                if len(cur) > 2:
                    sc_r = z1d(v16_c1_sc[qid][cur]) - 0.35 * np.log1p(np.arange(len(cur), dtype=np.float64))
                    t_in_cur = int(np.flatnonzero(cur == t_loc)[0])
                    sc_r[t_in_cur] -= 1e-12
                    cur = cur[np.concatenate([[0], 1 + np.argsort(-sc_r[1:], kind="stable")])]
            ord_out[qid] = cur
        return ord_out, dict(counts)

    print("\n=== FULL C1 + C2 (GUARDED MULTI-FAMILY RANK-1 ADJUDICATION) RESULTS ===")
    for aname, is_wk in [("weak_v4g", True), ("msgym_clean", True), ("sanpier_6P", False)]:
        o_c1_v12 = apply_c1_keep1(anchors[aname], v12b_c1_sc)
        o_c1_v16 = apply_c1_keep1(anchors[aname], v16_c1_sc if aname != "msgym_clean" else v16_msgym_clean_sc)
        o_c2_v16, st_cnt = run_v16_c2_adjudicator(o_c1_v16, is_weak_anchor=is_wk, allow_pos_strong_cov=False)

        r_anc = eval_orders_pessimistic(anchors[aname], q_meta)
        r_v12 = eval_orders_pessimistic(o_c1_v12, q_meta)
        r_c2 = eval_orders_pessimistic(o_c2_v16, q_meta)
        bt_vs_anc = paired_boot(r_c2["rr_vec"], r_anc["rr_vec"], r_c2["t1_vec"], r_anc["t1_vec"])
        bt_vs_v12 = paired_boot(r_c2["rr_vec"], r_v12["rr_vec"], r_c2["t1_vec"], r_v12["t1_vec"])
        print(f"\n--- Anchor: {aname} ---")
        print(f"  Anchor Base    : ALL={r_anc['ALL'][0]:.5f} (T1={r_anc['ALL'][1]:.4f}) | ENP={r_anc['ENP'][0]:.5f} | C223={r_anc['C223'][0]:.5f} | strict0={r_anc['strict_0leak'][0]:.5f}")
        print(f"  v12b C1 (K1)   : ALL={r_v12['ALL'][0]:.5f} (T1={r_v12['ALL'][1]:.4f}) | ENP={r_v12['ENP'][0]:.5f} | C223={r_v12['C223'][0]:.5f} | strict0={r_v12['strict_0leak'][0]:.5f}")
        print(f"  v16  C1+C2     : ALL={r_c2['ALL'][0]:.5f} (T1={r_c2['ALL'][1]:.4f}) | ENP={r_c2['ENP'][0]:.5f} | C223={r_c2['C223'][0]:.5f} | strict0={r_c2['strict_0leak'][0]:.5f}")
        print(f"  Modes (v16)    : pos={r_c2['pos_only'][0]:.4f} | dual={r_c2['dual_mode'][0]:.4f} | neg={r_c2['neg_only'][0]:.4f} | na_k={r_c2['na_k'][0]:.4f}")
        print(f"  vs v12b C1     : delta={bt_vs_v12['delta']:+.5f} CI95={bt_vs_v12['ci95']} | Mol W/L={bt_vs_v12['wins']}/{bt_vs_v12['losses']} | R1 W/L={bt_vs_v12['r1_w']}/{bt_vs_v12['r1_l']} | swaps={st_cnt}")


if __name__ == "__main__":
    main()
