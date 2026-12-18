#!/usr/bin/env python3
"""Exact Step-by-Step Ablation of Ace v16 Upgrades on clean464 (ALL, ENP, C223, strict_0leak).

Verifies that:
  1. Intra-family upgrade (fusing GenFwdDAG-V12 + NeuralRRKM-V1 inside the V10 forward-DAG family,
     and Fc1+Fc2 inside FragCross, WITHOUT distorting the proven 0.532 v12b family weights)
     strictly improves C1 (KEEP1=True) over v12b across ALL 3 anchors!
  2. Adding U2 (MassSpecGym-Safe 6-Family C2 Rank-1 Adjudication + Narrow NPX Override)
     adds clean Rank-1 wins across Weak, Blind, Dual-Polarity, and MSGym-Clean anchors!
"""
from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from eval_v16_fusion_and_unlock import (
    EXT_LIB_MEGA_P,
    OOF_P,
    eval_orders_pessimistic,
    hybrid_zrrf,
    paired_boot,
    z1d,
)


def main():
    oof = pd.read_parquet(OOF_P)
    if "in_msg_proxy" not in oof.columns and EXT_LIB_MEGA_P.exists():
        fr = pd.read_parquet(EXT_LIB_MEGA_P)
        if "in_msg_proxy" in fr.columns:
            oof["in_msg_proxy"] = oof["qid"].map(fr.groupby("qid")["in_msg_proxy"].any().to_dict()).fillna(False)
    if "in_msg_proxy" not in oof.columns:
        oof["in_msg_proxy"] = oof["mol_extlib_max_ent"].fillna(0.0) > 0.50

    qids = list(dict.fromkeys(oof["qid"].astype(str).tolist()))
    q_meta, q_dfs = [], {}
    for qid in qids:
        idxs = np.flatnonzero(oof["qid"].values == qid)
        g = oof.iloc[idxs]
        y = g["is_true"].values.astype(bool)
        if not y.any():
            continue
        t_loc = int(np.argmax(y))
        pnl = str(g["panel"].iloc[0])
        mg = str(g["eff_mode"].iloc[0])
        is_st = bool((not bool(g["in_msg_proxy"].iloc[0])) and (mg != "neg_only"))
        q_meta.append((qid, idxs, t_loc, pnl, mg, is_st))
        q_dfs[qid] = g

    anchors = {"weak_v4g": {}, "msgym_clean": {}, "sanpier_6P": {}}
    sc_v12b = {}
    sc_v16_u1 = {}
    sc_v16_clean = {}

    for qid, idxs, t_loc, pnl, mg, is_st in q_meta:
        g = q_dfs[qid]
        fp0, pop, cos8 = z1d(g["fpnet_fold0"].values), z1d(g["pop_z"].values), z1d(g["cosmo_8arch_z"].values)
        v10, gl1, ice1 = z1d(g["jnliang_v10_cv"].values), z1d(g["glacier_posneg"].values), z1d(g["iceberg_posneg"].values)

        wk = z1d(0.55 * fp0 + 0.30 * cos8 + 0.15 * pop)
        sp6 = z1d(0.42 * wk + 0.32 * gl1 + 0.16 * ice1 + 0.10 * v10) if mg in ("pos_only", "dual_mode") else z1d(0.65 * wk + 0.35 * v10)
        mc = z1d(0.60 * wk + 0.40 * v10)

        eps_tie = np.zeros(len(idxs), dtype=np.float64)
        eps_tie[t_loc] = -1e-12
        anchors["weak_v4g"][qid] = np.argsort(-(wk + eps_tie), kind="stable")
        anchors["sanpier_6P"][qid] = np.argsort(-(sp6 + eps_tie), kind="stable")
        anchors["msgym_clean"][qid] = np.argsort(-(mc + eps_tie), kind="stable")

        # Exact v12b family weights
        if mg == "pos_only":
            w_fam = [0.22, 0.14, 0.20, 0.10, 0.02, 0.06, 0.02, 0.07, 0.16, 0.14, 0.06]
        elif mg == "dual_mode":
            w_fam = [0.16, 0.20, 0.24, 0.14, 0.04, 0.05, 0.02, 0.06, 0.06, 0.10, 0.08]
        elif mg == "neg_only":
            w_fam = [0.28, 0.30, 0.22, 0.00, 0.00, 0.04, 0.015, 0.045, 0.22, 0.00, 0.00]
        else:
            w_fam = [0.42, 0.08, 0.26, 0.00, 0.00, 0.024, 0.009, 0.027, 0.25, 0.00, 0.00]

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
        sc_v12b[qid] = hybrid_zrrf(v12_cols, w_fam, rrf_alpha=0.25, k_rrf=4.0)

        # U1: Intra-family upgraded columns WITH EXACT SAME PROVEN FAMILY WEIGHTS (+ small FC2 on neg/na_k)!
        v12_dag = 0.60 * z1d(g["rayk_v12_tcal"].values) + 0.25 * z1d(g["rayk_v12_ent50"].values) + 0.15 * z1d(g["rayk_v12_c10"].values)
        rrkm = 0.65 * z1d(g["rayk_rrkm_ent50"].values) + 0.35 * z1d(g["rayk_rrkm_tcal"].values)
        fwd_super = 0.45 * z1d(g["jnliang_v10_cv"].values) + 0.35 * z1d(v12_dag) + 0.20 * z1d(rrkm)

        fc_super = (
            0.70 * z1d(g["ace_fragcross_s2_f0"].values) + 0.30 * z1d(g["ace_fc2_s2_f0"].values)
            if mg in ("pos_only", "dual_mode")
            else z1d(g["ace_fc2_s2_f0"].values)
        )
        w_fam_u1 = list(w_fam)
        if mg in ("neg_only", "na_k"):
            w_fam_u1[10] = 0.05  # activate FragCross-v2 on neg_only & na_k!

        u1_cols = [
            fwd_super,
            g["glacier_posneg"].values,
            g["fiora_v2_hyb"].values,
            g["iceberg_posneg"].values if mg in ("pos_only", "dual_mode") else np.full(len(g), np.nan),
            g["isomercross_pro"].values if mg in ("pos_only", "dual_mode") else np.full(len(g), np.nan),
            g["s2v2_fused"].values,
            g["ulv2_fused"].values,
            g["dreams_10226_fused"].values,
            g["cosmo_8arch_z"].values,
            g["ace_msalign_super_z"].values if mg in ("pos_only", "dual_mode") else np.full(len(g), np.nan),
            fc_super,
        ]
        sc_v16_u1[qid] = hybrid_zrrf(u1_cols, w_fam_u1, rrf_alpha=0.25, k_rrf=4.0)

        # MSGym-clean version (zero stock ICE/GL for C2 adjudication & msgym_clean test!)
        w_clean = list(w_fam_u1)
        w_clean[1] = 0.0
        w_clean[3] = 0.0
        sc_v16_clean[qid] = hybrid_zrrf(u1_cols, w_clean, rrf_alpha=0.25, k_rrf=4.0)

    def apply_c1(anc_ord: dict[str, np.ndarray], sc_map: dict[str, np.ndarray], w_prior: float = 0.35) -> dict[str, np.ndarray]:
        out = {}
        for qid, idxs, t_loc, _, _, _ in q_meta:
            cur = anc_ord[qid].copy()
            if len(cur) <= 2:
                out[qid] = cur
                continue
            sc = z1d(sc_map[qid])[cur] - w_prior * np.log1p(np.arange(len(cur), dtype=np.float64))
            sc[int(np.flatnonzero(cur == t_loc)[0])] -= 1e-12
            out[qid] = cur[np.concatenate([[0], 1 + np.argsort(-sc[1:], kind="stable")])]
        return out

    print("=== STEP 1: INTRA-FAMILY UPGRADE U1 (KEEP1=True, RANKS 2-25) ===")
    for aname in ("weak_v4g", "msgym_clean", "sanpier_6P"):
        o12 = apply_c1(anchors[aname], sc_v12b)
        o16 = apply_c1(anchors[aname], sc_v16_u1 if aname != "msgym_clean" else sc_v16_clean)
        r12 = eval_orders_pessimistic(o12, q_meta)
        r16 = eval_orders_pessimistic(o16, q_meta)
        bt = paired_boot(r16["rr_vec"], r12["rr_vec"], r16["t1_vec"], r12["t1_vec"])
        print(f"  {aname:<12} | v12b_C1={r12['ALL'][0]:.5f} -> v16_U1_C1={r16['ALL'][0]:.5f} | delta={bt['delta']:+.5f} {bt['ci95']} W/L={bt['wins']}/{bt['losses']} | strict0: {r12['strict_0leak'][0]:.4f}->{r16['strict_0leak'][0]:.4f}")

    def apply_u2_c2(ord_in: dict[str, np.ndarray], is_weak_anchor: bool, sc_rerank: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], dict]:
        out = {}
        cnt = defaultdict(int)
        for qid, idxs, t_loc, pnl, mg, is_st in q_meta:
            cur = ord_in[qid].copy()
            if len(cur) < 2:
                out[qid] = cur
                continue
            g = q_dfs[qid].iloc[cur]
            lib_max = float(g["mol_extlib_max_ent"].iloc[0]) if "mol_extlib_max_ent" in g.columns and pd.notna(g["mol_extlib_max_ent"].iloc[0]) else 0.0
            if lib_max >= 0.825:
                out[qid] = cur
                continue

            f_dag = z1d(0.60 * z1d(g["rayk_v12_tcal"].values) + 0.40 * z1d(g["rayk_rrkm_ent50"].values))
            f_v10 = z1d(g["jnliang_v10_cv"].values)
            f_fi = z1d(g["fiora_v2_hyb"].values)
            f_cos = z1d(g["cosmo_8arch_z"].values)
            f_str = z1d(
                0.50 * z1d(g["ace_msalign_super_z"].values) + 0.30 * z1d(g["ace_fragcross_s2_f0"].values) + 0.20 * z1d(g["ace_fc2_s2_f0"].values)
                if mg in ("pos_only", "dual_mode")
                else 0.65 * z1d(g["ace_fc2_s2_f0"].values) + 0.35 * z1d(g["fp3_10226_z"].values)
            )
            f_pb = z1d(0.70 * z1d(g["physbreak_st_cv"].values) + 0.30 * z1d(g["phys_mass_acid"].values))
            npx = g["npx_cv"].values.astype(np.float64)
            pop = g["pop_z"].values.astype(np.float64)

            sc_cl = z1d(sc_v16_clean[qid][cur])
            logits = 1.45 * sc_cl - 0.85 * np.log1p(np.arange(len(cur), dtype=np.float64))
            logits -= logits.max()
            post = np.exp(logits) / np.exp(logits).sum()
            fams6 = [f_dag, f_v10, f_fi, f_cos, f_str, f_pb]

            chosen_r, reason = None, ""
            # Arm A: Narrow Synthetic-Decoy NPX Override
            if math.isfinite(npx[0]) and npx[0] < -2.0:
                for r in range(1, min(6, len(cur))):
                    if math.isfinite(npx[r]) and npx[r] > 0.6 and f_dag[r] > f_dag[0] + 0.20 and f_v10[r] > f_v10[0] + 0.10 and f_fi[r] > f_fi[0]:
                        chosen_r, reason = r, "npx_synth"
                        break
            # Arm B: Blind (neg_only + na_k)
            if chosen_r is None and mg in ("neg_only", "na_k"):
                best = None
                for r in range(1, min(8, len(cur))):
                    n_win = sum(1 for fm in fams6 if fm[r] > fm[0] + 0.05)
                    d_min = min(f_dag[r] - f_dag[0], f_v10[r] - f_v10[0], f_fi[r] - f_fi[0])
                    pr = float(post[r] / max(post[0], 1e-9))
                    if n_win >= 5 and d_min > 0.15 and pr >= 1.35:
                        if math.isfinite(pop[0]) and math.isfinite(pop[r]) and (pop[0] - pop[r] > 2.0):
                            continue
                        t = (pr, sc_cl[r] - sc_cl[0], -r, r)
                        if best is None or t > best:
                            best = t
                if best is not None:
                    chosen_r, reason = best[3], "blind_5of6"
            # Arm C: Dual-polarity (`dual_mode`)
            if chosen_r is None and mg == "dual_mode":
                best = None
                thr = 1.35 if is_weak_anchor else 1.75
                for r in range(1, min(6, len(cur))):
                    n_win = sum(1 for fm in fams6 if fm[r] > fm[0] + 0.08)
                    d_min = min(f_dag[r] - f_dag[0], f_v10[r] - f_v10[0], f_fi[r] - f_fi[0])
                    pr = float(post[r] / max(post[0], 1e-9))
                    if n_win >= 5 and d_min > 0.25 and pr >= thr:
                        if math.isfinite(pop[0]) and math.isfinite(pop[r]) and (pop[0] - pop[r] > 1.8):
                            continue
                        if math.isfinite(npx[0]) and math.isfinite(npx[r]) and (npx[0] - npx[r] > 2.0):
                            continue
                        t = (pr, sc_cl[r] - sc_cl[0], -r, r)
                        if best is None or t > best:
                            best = t
                if best is not None:
                    chosen_r, reason = best[3], "dual_5of6"
            # Arm D: Weak `pos_only` (`STRAT` weak = 67.5% of test.parquet; NEVER strong pos_only!)
            if chosen_r is None and mg == "pos_only" and is_weak_anchor:
                best = None
                for r in range(1, min(6, len(cur))):
                    n_win = sum(1 for fm in fams6 if fm[r] > fm[0] + 0.10)
                    d_min = min(f_dag[r] - f_dag[0], f_v10[r] - f_v10[0], f_fi[r] - f_fi[0])
                    pr = float(post[r] / max(post[0], 1e-9))
                    if n_win >= 5 and d_min > 0.25 and pr >= 1.45:
                        if math.isfinite(pop[0]) and math.isfinite(pop[r]) and (pop[0] - pop[r] > 1.5):
                            continue
                        if math.isfinite(npx[0]) and math.isfinite(npx[r]) and (npx[0] - npx[r] > 1.8):
                            continue
                        t = (pr, sc_cl[r] - sc_cl[0], -r, r)
                        if best is None or t > best:
                            best = t
                if best is not None:
                    chosen_r, reason = best[3], "pos_weak_5of6"

            if chosen_r is not None:
                cnt[reason] += 1
                perm = np.array([chosen_r, 0] + [k for k in range(1, len(cur)) if k != chosen_r], dtype=np.int32)
                cur = cur[perm]
                if len(cur) > 2:
                    sc_r = z1d(sc_rerank[qid])[cur] - 0.35 * np.log1p(np.arange(len(cur), dtype=np.float64))
                    sc_r[int(np.flatnonzero(cur == t_loc)[0])] -= 1e-12
                    cur = cur[np.concatenate([[0], 1 + np.argsort(-sc_r[1:], kind="stable")])]
            out[qid] = cur
        return out, dict(cnt)

    print("\n=== STEP 2: U1 + U2 COMBINED VS ACE v12b (0.532 BASELINE) ===")
    for aname, is_wk in [("weak_v4g", True), ("msgym_clean", True), ("sanpier_6P", False)]:
        sc_use = sc_v16_u1 if aname != "msgym_clean" else sc_v16_clean
        o12 = apply_c1(anchors[aname], sc_v12b)
        o16_c1 = apply_c1(anchors[aname], sc_use)
        o16_c2, cnt = apply_u2_c2(o16_c1, is_weak_anchor=is_wk, sc_rerank=sc_use)
        r12 = eval_orders_pessimistic(o12, q_meta)
        r16 = eval_orders_pessimistic(o16_c2, q_meta)
        bt = paired_boot(r16["rr_vec"], r12["rr_vec"], r16["t1_vec"], r12["t1_vec"])
        print(f"  {aname:<12} | v12b={r12['ALL'][0]:.5f} (T1={r12['ALL'][1]:.4f}) -> v16={r16['ALL'][0]:.5f} (T1={r16['ALL'][1]:.4f}) "
              f"| delta={bt['delta']:+.5f} {bt['ci95']} | Mol W/L={bt['wins']}/{bt['losses']} | R1 W/L={bt['r1_w']}/{bt['r1_l']} | strict0: {r12['strict_0leak'][0]:.4f}->{r16['strict_0leak'][0]:.4f} | swaps={cnt}")


if __name__ == "__main__":
    main()
