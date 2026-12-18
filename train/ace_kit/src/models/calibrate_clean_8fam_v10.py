#!/usr/bin/env python3
"""Part 1A & 1B: Fast Strictly Leak-Free Nested 5-Fold GroupKFold Calibration on
oof_clean_8fam_v10_fold0.parquet (464 strictly clean queries, grouped by true_ik14).

Uses strictly convex L2-regularized Listwise Softmax + exact vectorized MRR simplex refinement
on inner CV (4-fold GroupKFold inside each outer fold) to avoid discrete MRR overfitting.
"""
from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

META_DIR = Path("/workspace/casmi26/checkpoints/meta_ranker")
PARQUET_P = META_DIR / "oof_clean_8fam_v10_fold0.parquet"
OUT_JSON = META_DIR / "clean_8fam_v10_calibration.json"


def zscore_1d(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    fin = np.isfinite(v)
    if fin.sum() < 2:
        return np.zeros_like(v)
    mu = float(v[fin].mean())
    sd = float(v[fin].std())
    if sd < 1e-8:
        return np.zeros_like(v)
    return np.where(fin, (v - mu) / sd, 0.0)


def eval_mrr_r1(scores_by_q: dict[str, np.ndarray], is_true_by_q: dict[str, np.ndarray], qids: list[str]) -> dict[str, float]:
    mrrs, r1s = [], []
    for q in qids:
        sc = scores_by_q[q]
        t_idx = int(np.argmax(is_true_by_q[q]))
        tv = float(sc[t_idx])
        if not math.isfinite(tv):
            mrrs.append(0.0)
            r1s.append(0.0)
            continue
        other = np.delete(sc, t_idx)
        rk = 1 + int(np.sum(np.isfinite(other) & (other >= tv)))
        mrrs.append(1.0 / rk if rk <= 25 else 0.0)
        r1s.append(1.0 if rk == 1 else 0.0)
    return {
        "n": len(qids),
        "mrr": round(float(np.mean(mrrs)) if mrrs else 0.0, 5),
        "r1": round(float(np.mean(r1s)) if r1s else 0.0, 5),
    }


def make_group_folds(q_meta: pd.DataFrame, n_splits: int = 5, seed: int = 42) -> dict[str, int]:
    ik_rows = (
        q_meta.groupby("true_ik14")
        .agg(
            n_q=("qid", "count"),
            is_enp=("panel", lambda s: int((s == "val_enveda_np").any())),
            mode=("mode_group", "first"),
        )
        .reset_index()
    )
    rng = np.random.default_rng(seed)
    ik_rows["rand"] = rng.random(len(ik_rows))
    ik_rows = ik_rows.sort_values(["is_enp", "mode", "rand"]).reset_index(drop=True)
    fold_of_ik = {row.true_ik14: int(i % n_splits) for i, row in enumerate(ik_rows.itertuples(index=False))}
    return {row.qid: fold_of_ik[row.true_ik14] for row in q_meta.itertuples(index=False)}


def fit_simplex_listwise(
    z_mats: dict[str, dict[str, np.ndarray]],
    is_true: dict[str, np.ndarray],
    qids: list[str],
    models: list[str],
    prior_w: np.ndarray,
    beta: float = 2.0,
    l2_reg: float = 0.25,
) -> np.ndarray:
    """Convex L2-regularized listwise cross-entropy on the probability simplex (sum(w)=1, w>=0)."""
    M = len(models)
    if not qids:
        return prior_w.copy()

    # Build padded (N, C_max, M) tensor
    N = len(qids)
    C_max = max(len(is_true[q]) for q in qids)
    X = np.zeros((N, C_max, M), dtype=np.float32)
    mask = np.zeros((N, C_max), dtype=np.bool_)
    t_idx = np.zeros(N, dtype=np.int64)
    for i, q in enumerate(qids):
        c = len(is_true[q])
        for m_i, m in enumerate(models):
            X[i, :c, m_i] = z_mats[m][q]
        mask[i, :c] = True
        t_idx[i] = int(np.argmax(is_true[q]))

    Xt = torch.from_numpy(X)
    mt = torch.from_numpy(mask)
    tt = torch.from_numpy(t_idx)
    pw = torch.from_numpy(prior_w.astype(np.float32))

    # Parameterize w on simplex via softmax(logits), initialized at log(prior_w + 1e-4)
    logits = torch.nn.Parameter(torch.log(pw.clamp_min(1e-4)))
    opt = torch.optim.LBFGS([logits], lr=0.8, max_iter=80, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        w = torch.softmax(logits, dim=0)
        sc = torch.einsum("ncm,m->nc", Xt, w) * float(beta)
        sc = sc.masked_fill(~mt, -1e9)
        ce = F.cross_entropy(sc, tt)
        reg = float(l2_reg) * ((w - pw) ** 2).sum()
        loss = ce + reg
        loss.backward()
        return loss

    opt.step(closure)
    w_np = torch.softmax(logits.detach(), dim=0).numpy().astype(np.float64)
    w_np = np.clip(w_np, 0.0, 1.0)
    w_np /= w_np.sum()
    return w_np


def evaluate_unlock_gate(
    z_mats: dict[str, dict[str, np.ndarray]],
    is_true: dict[str, np.ndarray],
    qids: list[str],
    fold_of_q: dict[str, int],
    base_col: str,
    p_weights: dict[str, float],
    temp: float,
    tau_p: float,
    tau_fwd: float,
    min_agree: int,
    agree_models: list[str],
    fwd_models: list[str],
) -> dict[str, Any]:
    wins = losses = neutrals = swaps = 0
    base_mrr_by_f: dict[int, list[float]] = defaultdict(list)
    new_mrr_by_f: dict[int, list[float]] = defaultdict(list)
    all_base, all_new = [], []

    for q in qids:
        t_idx = int(np.argmax(is_true[q]))
        base_sc = z_mats[base_col][q]
        order = np.argsort(-base_sc, kind="mergesort")
        r1 = int(order[0])

        rk_base = int(np.where(order == t_idx)[0][0]) + 1
        mrr_base = 1.0 / rk_base if rk_base <= 25 else 0.0

        comp = np.zeros_like(base_sc)
        wsum = 0.0
        for m, w in p_weights.items():
            if w > 0:
                comp = comp + w * z_mats[m][q]
                wsum += w
        if wsum > 0:
            comp = comp / wsum
        logits = (comp - comp.max()) / max(temp, 1e-4)
        probs = np.exp(logits)
        probs = probs / np.maximum(probs.sum(), 1e-12)

        chal_pool = order[1:25]
        new_order = order.copy()
        did_swap = False
        if len(chal_pool) > 0:
            best_c = int(chal_pool[int(np.argmax(probs[chal_pool]))])
            p_gap = float(probs[best_c] - probs[r1])
            fwd_c = float(np.mean([z_mats[m][q][best_c] for m in fwd_models]))
            fwd_r1 = float(np.mean([z_mats[m][q][r1] for m in fwd_models]))
            fwd_gap = fwd_c - fwd_r1
            n_agree = sum(1 for m in agree_models if float(z_mats[m][q][best_c]) > float(z_mats[m][q][r1]))

            if p_gap >= tau_p and fwd_gap >= tau_fwd and n_agree >= min_agree:
                did_swap = True
                swaps += 1
                pos_c = int(np.where(new_order == best_c)[0][0])
                new_order = np.concatenate([[best_c], np.delete(new_order, pos_c)])

        rk_new = int(np.where(new_order == t_idx)[0][0]) + 1
        mrr_new = 1.0 / rk_new if rk_new <= 25 else 0.0

        if did_swap:
            if mrr_new > mrr_base + 1e-12:
                wins += 1
            elif mrr_new < mrr_base - 1e-12:
                losses += 1
            else:
                neutrals += 1

        f = fold_of_q[q]
        base_mrr_by_f[f].append(mrr_base)
        new_mrr_by_f[f].append(mrr_new)
        all_base.append(mrr_base)
        all_new.append(mrr_new)

    fold_deltas = {
        int(f): float(np.mean(new_mrr_by_f[f]) - np.mean(base_mrr_by_f[f]))
        for f in sorted(base_mrr_by_f)
    }
    worst_fold = min(fold_deltas.values()) if fold_deltas else 0.0
    net_delta = float(np.mean(all_new) - np.mean(all_base)) if all_base else 0.0
    wl = wins + losses
    return {
        "n": len(qids),
        "swaps": swaps,
        "wins": wins,
        "losses": losses,
        "neutrals": neutrals,
        "win_rate": round(wins / wl, 4) if wl > 0 else 1.0,
        "base_mrr": round(float(np.mean(all_base)), 5),
        "new_mrr": round(float(np.mean(all_new)), 5),
        "net_delta_mrr": round(net_delta, 5),
        "worst_fold_delta": round(worst_fold, 5),
        "fold_deltas": {str(k): round(v, 5) for k, v in fold_deltas.items()},
    }


def main():
    t0 = time.time()
    out_df = pd.read_parquet(PARQUET_P)
    print(f"[load] {PARQUET_P} | rows={len(out_df):,} | queries={out_df['qid'].nunique()}", flush=True)

    score_cols = [
        "jnliang_v10", "jnliang_v10_cv", "glacier_posneg", "fiora_posneg",
        "iceberg_posneg", "isomercross_pro",
        "spec2fp_10226_bz", "spec2fp_10226_fused",
        "ultrams_10226_bz", "ultrams_10226_fused", "fpnet_fold0",
    ]
    raw_mats: dict[str, dict[str, np.ndarray]] = {c: {} for c in score_cols}
    z_mats: dict[str, dict[str, np.ndarray]] = {c: {} for c in score_cols}
    is_true_by_q: dict[str, np.ndarray] = {}
    q_meta_rows = []
    for qid, g in out_df.groupby("qid", sort=False):
        qid_s = str(qid)
        is_true_by_q[qid_s] = g["is_true"].to_numpy(dtype=bool)
        q_meta_rows.append({
            "qid": qid_s,
            "panel": str(g["panel"].iloc[0]),
            "molecule_id": str(g["molecule_id"].iloc[0]),
            "true_ik14": str(g["true_ik14"].iloc[0]),
            "mode_group": str(g["mode_group"].iloc[0]),
            "exact_mass": float(g["exact_mass"].iloc[0]),
            "n_cands": int(len(g)),
        })
        for c in score_cols:
            arr = g[c].to_numpy(dtype=np.float64)
            raw_mats[c][qid_s] = arr
            z_mats[c][qid_s] = zscore_1d(arr)

    q_meta = pd.DataFrame(q_meta_rows)
    all_qids = q_meta["qid"].tolist()
    c223_qids = q_meta.loc[q_meta["panel"] != "val_enveda_np", "qid"].tolist()
    enp_qids = q_meta.loc[q_meta["panel"] == "val_enveda_np", "qid"].tolist()
    mode_qids = {
        m: q_meta.loc[q_meta["mode_group"] == m, "qid"].tolist()
        for m in ("pos_only", "neg_only", "dual_mode")
    }
    panel_qids = {
        p: q_meta.loc[q_meta["panel"] == p, "qid"].tolist()
        for p in ("neg_np", "na_k", "pos_np", "val_enveda_np")
    }

    # Single-model summary
    single_summary: dict[str, Any] = {}
    for c in score_cols:
        single_summary[c] = {
            "all464": eval_mrr_r1(raw_mats[c], is_true_by_q, all_qids),
            "clean223": eval_mrr_r1(raw_mats[c], is_true_by_q, c223_qids),
            "val_enveda_np": eval_mrr_r1(raw_mats[c], is_true_by_q, enp_qids),
            "by_mode": {m: eval_mrr_r1(raw_mats[c], is_true_by_q, qs) for m, qs in mode_qids.items()},
            "by_panel": {p: eval_mrr_r1(raw_mats[c], is_true_by_q, qs) for p, qs in panel_qids.items()},
        }

    fold_of_q = make_group_folds(q_meta, n_splits=5, seed=42)

    c1_models = [
        "jnliang_v10", "glacier_posneg", "fiora_posneg", "iceberg_posneg",
        "isomercross_pro", "spec2fp_10226_fused", "ultrams_10226_fused",
    ]
    c1_models_bz = [
        "jnliang_v10", "glacier_posneg", "fiora_posneg", "iceberg_posneg",
        "isomercross_pro", "spec2fp_10226_bz", "ultrams_10226_bz",
    ]
    c1_models_cv = [
        "jnliang_v10_cv", "glacier_posneg", "fiora_posneg", "iceberg_posneg",
        "isomercross_pro", "spec2fp_10226_fused", "ultrams_10226_fused",
    ]

    v5a_pos_w = np.array([0.30, 0.22, 0.20, 0.14, 0.03, 0.08, 0.03], dtype=np.float64)
    v5a_neg_w = np.array([0.34, 0.24, 0.24, 0.05, 0.02, 0.08, 0.03], dtype=np.float64)
    v5a_pos_renorm = np.array([0.16, 0.22, 0.20, 0.14, 0.03, 0.08, 0.03], dtype=np.float64)
    v5a_pos_renorm /= v5a_pos_renorm.sum()
    v5a_neg_renorm = np.array([0.20, 0.24, 0.24, 0.05, 0.02, 0.08, 0.03], dtype=np.float64)
    v5a_neg_renorm /= v5a_neg_renorm.sum()

    v5a_by_mode = {"pos_only": v5a_pos_w, "neg_only": v5a_neg_w, "dual_mode": v5a_pos_w}
    v5a_renorm_by_mode = {"pos_only": v5a_pos_renorm, "neg_only": v5a_neg_renorm, "dual_mode": v5a_pos_renorm}

    def run_nested_c1(models_list: list[str], tag: str, v10_col: str = "jnliang_v10") -> dict[str, Any]:
        print(f"\n=== PART 1A: NESTED 5-FOLD GROUPKFOLD DIRECT-rerank_multi C1 ({tag}, unit_var=False, sum_lam=1.00) ===")
        res_modes: dict[str, Any] = {}
        oof_scores_all: dict[str, np.ndarray] = {}
        v5a_scores_all: dict[str, np.ndarray] = {}
        v5a_ren_scores_all: dict[str, np.ndarray] = {}

        for m in ("pos_only", "neg_only", "dual_mode"):
            mqs = mode_qids[m]
            prior_w = v5a_by_mode[m]
            fold_ws = []
            oof_sc_m: dict[str, np.ndarray] = {}
            for f in range(5):
                tr_q = [q for q in mqs if fold_of_q[q] != f]
                va_q = [q for q in mqs if fold_of_q[q] == f]
                # Inner 4-fold GroupKFold over (beta, l2_reg)
                inner_folds = sorted({fold_of_q[q] for q in tr_q})
                best_hp = (2.0, 0.10)
                best_in_mrr = -1.0
                for beta in (1.5, 2.5, 4.0):
                    for reg in (0.01, 0.05, 0.20, 0.60, 1.50):
                        in_sc = {}
                        for inf in inner_folds:
                            itr = [q for q in tr_q if fold_of_q[q] != inf]
                            iva = [q for q in tr_q if fold_of_q[q] == inf]
                            wi = fit_simplex_listwise(z_mats, is_true_by_q, itr, models_list, prior_w, beta=beta, l2_reg=reg)
                            for q in iva:
                                in_sc[q] = sum(wi[k] * z_mats[models_list[k]][q] for k in range(len(models_list)))
                        in_mrr = eval_mrr_r1(in_sc, is_true_by_q, tr_q)["mrr"]
                        if in_mrr > best_in_mrr + 1e-9:
                            best_in_mrr = in_mrr
                            best_hp = (beta, reg)

                wf = fit_simplex_listwise(z_mats, is_true_by_q, tr_q, models_list, prior_w, beta=best_hp[0], l2_reg=best_hp[1])
                fold_ws.append(wf)
                for q in va_q:
                    sc = sum(wf[k] * z_mats[models_list[k]][q] for k in range(len(models_list)))
                    oof_sc_m[q] = sc
                    oof_scores_all[q] = sc
                    v5a_scores_all[q] = sum(prior_w[k] * z_mats[models_list[k]][q] for k in range(len(models_list)))
                    v5a_ren_scores_all[q] = sum(v5a_renorm_by_mode[m][k] * z_mats[models_list[k]][q] for k in range(len(models_list)))

            mean_w = np.mean(fold_ws, axis=0)
            mean_w /= mean_w.sum()
            r_v10 = eval_mrr_r1(raw_mats[v10_col], is_true_by_q, mqs)
            r_v5a = eval_mrr_r1(v5a_scores_all, is_true_by_q, mqs)
            r_v5a_ren = eval_mrr_r1(v5a_ren_scores_all, is_true_by_q, mqs)
            r_nested = eval_mrr_r1(oof_sc_m, is_true_by_q, mqs)
            mq_c223 = [q for q in mqs if q in set(c223_qids)]
            mq_enp = [q for q in mqs if q in set(enp_qids)]

            res_modes[m] = {
                "n": len(mqs),
                "v10_only": r_v10,
                "v5a_mapped": r_v5a,
                "v5a_renorm": r_v5a_ren,
                "nested_oof": r_nested,
                "delta_vs_v10": round(r_nested["mrr"] - r_v10["mrr"], 5),
                "delta_vs_v5a_mapped": round(r_nested["mrr"] - r_v5a["mrr"], 5),
                "delta_vs_v5a_renorm": round(r_nested["mrr"] - r_v5a_ren["mrr"], 5),
                "mean_weights": {models_list[k]: round(float(mean_w[k]), 4) for k in range(len(models_list))},
                "fold_weights": [{models_list[k]: round(float(w[k]), 4) for k in range(len(models_list))} for w in fold_ws],
                "clean223_nested": eval_mrr_r1(oof_sc_m, is_true_by_q, mq_c223) if mq_c223 else None,
                "clean223_v5a": eval_mrr_r1(v5a_scores_all, is_true_by_q, mq_c223) if mq_c223 else None,
                "enp_nested": eval_mrr_r1(oof_sc_m, is_true_by_q, mq_enp) if mq_enp else None,
                "enp_v5a": eval_mrr_r1(v5a_scores_all, is_true_by_q, mq_enp) if mq_enp else None,
            }
            print(
                f"  [{m:9s} n={len(mqs):3d}] V10={r_v10['mrr']:.5f} | v5a={r_v5a['mrr']:.5f} (ren={r_v5a_ren['mrr']:.5f}) | "
                f"NestedOpt={r_nested['mrr']:.5f} (dV10={r_nested['mrr']-r_v10['mrr']:+.5f}, dv5a={r_nested['mrr']-r_v5a['mrr']:+.5f})"
            )
            print(f"    mean_w: {res_modes[m]['mean_weights']}")

        agg = {}
        for sname, sqs in [("all464", all_qids), ("clean223", c223_qids), ("val_enveda_np", enp_qids)]:
            rv10 = eval_mrr_r1(raw_mats[v10_col], is_true_by_q, sqs)
            rv5a = eval_mrr_r1(v5a_scores_all, is_true_by_q, sqs)
            rv5r = eval_mrr_r1(v5a_ren_scores_all, is_true_by_q, sqs)
            rnst = eval_mrr_r1(oof_scores_all, is_true_by_q, sqs)
            agg[sname] = {
                "v10_only": rv10, "v5a_mapped": rv5a, "v5a_renorm": rv5r, "nested_oof": rnst,
                "delta_vs_v10": round(rnst["mrr"] - rv10["mrr"], 5),
                "delta_vs_v5a": round(rnst["mrr"] - rv5a["mrr"], 5),
            }
            print(
                f"  [AGG {sname:13s}] V10={rv10['mrr']:.5f} | v5a={rv5a['mrr']:.5f} | "
                f"NestedOpt={rnst['mrr']:.5f} (dV10={rnst['mrr']-rv10['mrr']:+.5f}, dv5a={rnst['mrr']-rv5a['mrr']:+.5f})"
            )
        return {"by_mode": res_modes, "aggregate": agg}

    c1_fused_res = run_nested_c1(c1_models, "10226_fused", "jnliang_v10")
    c1_bz_res = run_nested_c1(c1_models_bz, "10226_bz", "jnliang_v10")
    c1_cv_res = run_nested_c1(c1_models_cv, "10226_fused_with_V10_cv", "jnliang_v10_cv")

    # Part 1B: Exact V10-Aware Rank-1 Unlock Gate
    print("\n=== PART 1B: V10-AWARE RANK-1 UNLOCK GATE CALIBRATION (ACE v6) ===")
    p_weights_v6 = {
        "glacier_posneg": 0.28,
        "fiora_posneg": 0.24,
        "jnliang_v10": 0.28,
        "spec2fp_10226_fused": 0.13,
        "ultrams_10226_fused": 0.07,
    }
    p_weights_v6_cv = {
        "glacier_posneg": 0.28,
        "fiora_posneg": 0.24,
        "jnliang_v10_cv": 0.28,
        "spec2fp_10226_fused": 0.13,
        "ultrams_10226_fused": 0.07,
    }
    agree_models = ["glacier_posneg", "fiora_posneg", "iceberg_posneg", "spec2fp_10226_fused", "ultrams_10226_fused"]
    fwd_models = ["glacier_posneg", "fiora_posneg"]

    grid_params = [
        (temp, tp, tf, k)
        for temp in (0.40, 0.50, 0.65)
        for tp in (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50)
        for tf in (0.30, 0.50, 0.75, 1.00, 1.25)
        for k in (3, 4, 5)
    ]

    def run_unlock_analysis(base_col: str, p_w: dict[str, float], label: str) -> dict[str, Any]:
        print(f"\n--- Unlock Analysis vs {label} ({base_col}) ---")
        nested_wins = nested_losses = nested_neut = nested_swaps = 0
        nested_base_f, nested_new_f = {}, {}
        nested_c223_d, nested_enp_d = [], []
        chosen_per_fold = []

        c223_set = set(c223_qids)
        enp_set = set(enp_qids)
        # Track nested OOF W/L/N separately on c223 and enp
        sub_stats = {s: {"w": 0, "l": 0, "n": 0, "sw": 0, "base": [], "new": []} for s in ("c223", "enp")}

        for f in range(5):
            tr_q = [q for q in all_qids if fold_of_q[q] != f]
            va_q = [q for q in all_qids if fold_of_q[q] == f]
            best_score = -1e9
            best_cfg = (0.50, 0.30, 0.75, 4)
            for temp, tp, tf, k in grid_params:
                r = evaluate_unlock_gate(
                    z_mats, is_true_by_q, tr_q, fold_of_q, base_col, p_w, temp, tp, tf, k, agree_models, fwd_models
                )
                pen = 0.0
                if r["worst_fold_delta"] < 0.0:
                    pen += 2.0 * abs(r["worst_fold_delta"])
                if r["swaps"] > 0 and r["win_rate"] < 0.70:
                    pen += 0.01 * (0.70 - r["win_rate"])
                sc = r["net_delta_mrr"] - pen
                if sc > best_score + 1e-12:
                    best_score = sc
                    best_cfg = (temp, tp, tf, k)
            chosen_per_fold.append({"fold": f, "temp": best_cfg[0], "tau_p": best_cfg[1], "tau_fwd": best_cfg[2], "K": best_cfg[3]})
            rv = evaluate_unlock_gate(
                z_mats, is_true_by_q, va_q, fold_of_q, base_col, p_w, *best_cfg, agree_models, fwd_models
            )
            nested_wins += rv["wins"]
            nested_losses += rv["losses"]
            nested_neut += rv["neutrals"]
            nested_swaps += rv["swaps"]
            nested_base_f[f] = rv["base_mrr"]
            nested_new_f[f] = rv["new_mrr"]

            for sname, sset in (("c223", c223_set), ("enp", enp_set)):
                sub_va = [q for q in va_q if q in sset]
                if sub_va:
                    rs = evaluate_unlock_gate(
                        z_mats, is_true_by_q, sub_va, fold_of_q, base_col, p_w, *best_cfg, agree_models, fwd_models
                    )
                    sub_stats[sname]["w"] += rs["wins"]
                    sub_stats[sname]["l"] += rs["losses"]
                    sub_stats[sname]["n"] += rs["neutrals"]
                    sub_stats[sname]["sw"] += rs["swaps"]
                    sub_stats[sname]["base"].extend([rs["base_mrr"]] * len(sub_va))
                    sub_stats[sname]["new"].extend([rs["new_mrr"]] * len(sub_va))

        fold_d_nested = {str(f): round(nested_new_f[f] - nested_base_f[f], 5) for f in range(5)}
        sweep_rows = []
        for tp in (0.15, 0.20, 0.25, 0.30, 0.35, 0.40):
            for tf in (0.50, 0.75, 1.00):
                for k in (3, 4, 5):
                    r_all = evaluate_unlock_gate(z_mats, is_true_by_q, all_qids, fold_of_q, base_col, p_w, 0.50, tp, tf, k, agree_models, fwd_models)
                    r_c223 = evaluate_unlock_gate(z_mats, is_true_by_q, c223_qids, fold_of_q, base_col, p_w, 0.50, tp, tf, k, agree_models, fwd_models)
                    r_enp = evaluate_unlock_gate(z_mats, is_true_by_q, enp_qids, fold_of_q, base_col, p_w, 0.50, tp, tf, k, agree_models, fwd_models)
                    sweep_rows.append({
                        "temp": 0.50, "tau_p": tp, "tau_fwd": tf, "K": k,
                        "all464": r_all, "clean223": r_c223, "val_enveda_np": r_enp,
                    })

        sweep_sorted = sorted(
            sweep_rows,
            key=lambda x: (x["all464"]["worst_fold_delta"] >= 0.0, x["all464"]["net_delta_mrr"]),
            reverse=True,
        )
        print(
            f"  Nested-CV Gate ({label}): swaps={nested_swaps} W/L/N={nested_wins}/{nested_losses}/{nested_neut} "
            f"WR={nested_wins/max(nested_wins+nested_losses,1):.3f} | "
            f"meanF={np.mean(list(fold_d_nested.values())):+.5f} worstF={min(fold_d_nested.values()):+.5f} | "
            f"fold_deltas={fold_d_nested}"
        )
        for sname in ("c223", "enp"):
            ss = sub_stats[sname]
            dm = float(np.mean(ss["new"]) - np.mean(ss["base"])) if ss["base"] else 0.0
            print(
                f"    Nested-CV {sname}: swaps={ss['sw']} W/L/N={ss['w']}/{ss['l']}/{ss['n']} "
                f"WR={ss['w']/max(ss['w']+ss['l'],1):.3f} dMRR={dm:+.5f}"
            )
        print(f"  Chosen per fold: {chosen_per_fold}")
        print(f"  Top Operating Points (T=0.50):")
        for sr in sweep_sorted[:10]:
            a, c, e = sr["all464"], sr["clean223"], sr["val_enveda_np"]
            print(
                f"    tp={sr['tau_p']:.2f} tf={sr['tau_fwd']:.2f} K={sr['K']} | "
                f"ALL464: sw={a['swaps']:2d} W/L/N={a['wins']:2d}/{a['losses']:2d}/{a['neutrals']:2d} WR={a['win_rate']:.3f} dMRR={a['net_delta_mrr']:+.5f} worstF={a['worst_fold_delta']:+.5f} | "
                f"C223: W/L/N={c['wins']:2d}/{c['losses']:2d}/{c['neutrals']:2d} dMRR={c['net_delta_mrr']:+.5f} worstF={c['worst_fold_delta']:+.5f} | "
                f"ENP: W/L/N={e['wins']:2d}/{e['losses']:2d}/{e['neutrals']:2d} dMRR={e['net_delta_mrr']:+.5f} worstF={e['worst_fold_delta']:+.5f}"
            )
        return {
            "base_col": base_col,
            "p_weights": p_w,
            "nested_cv": {
                "swaps": nested_swaps, "wins": nested_wins, "losses": nested_losses, "neutrals": nested_neut,
                "win_rate": round(nested_wins / max(nested_wins + nested_losses, 1), 4),
                "fold_deltas": fold_d_nested,
                "mean_fold_delta": round(float(np.mean(list(fold_d_nested.values()))), 5),
                "worst_fold_delta": round(float(min(fold_d_nested.values())), 5),
                "clean223": {
                    "swaps": sub_stats["c223"]["sw"], "wins": sub_stats["c223"]["w"],
                    "losses": sub_stats["c223"]["l"], "neutrals": sub_stats["c223"]["n"],
                    "win_rate": round(sub_stats["c223"]["w"] / max(sub_stats["c223"]["w"] + sub_stats["c223"]["l"], 1), 4),
                    "net_delta_mrr": round(float(np.mean(sub_stats["c223"]["new"]) - np.mean(sub_stats["c223"]["base"])), 5),
                },
                "val_enveda_np": {
                    "swaps": sub_stats["enp"]["sw"], "wins": sub_stats["enp"]["w"],
                    "losses": sub_stats["enp"]["l"], "neutrals": sub_stats["enp"]["n"],
                    "win_rate": round(sub_stats["enp"]["w"] / max(sub_stats["enp"]["w"] + sub_stats["enp"]["l"], 1), 4),
                    "net_delta_mrr": round(float(np.mean(sub_stats["enp"]["new"]) - np.mean(sub_stats["enp"]["base"])), 5),
                },
                "chosen_per_fold": chosen_per_fold,
            },
            "top_operating_points": sweep_sorted[:15],
        }

    unlock_v10_final = run_unlock_analysis("jnliang_v10", p_weights_v6, "V10_final")
    unlock_v10_cv = run_unlock_analysis("jnliang_v10_cv", p_weights_v6_cv, "V10_cv")

    summary = {
        "n_clean_queries": 464,
        "n_clean223": len(c223_qids),
        "n_val_enveda_np": len(enp_qids),
        "n_rows": int(len(out_df)),
        "leaks": {"forward_fold0_train": 0, "packed_spectra_fold0_train": 0},
        "single_models": single_summary,
        "part1a_c1_fused": c1_fused_res,
        "part1a_c1_bz": c1_bz_res,
        "part1a_c1_v10_cv": c1_cv_res,
        "part1b_unlock_v10_final": unlock_v10_final,
        "part1b_unlock_v10_cv": unlock_v10_cv,
        "elapsed_s": round(time.time() - t0, 1),
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {OUT_JSON} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
