#!/usr/bin/env python3
"""Part 1: Build 100%-Leak-Free 8-Family V10-Aware OOF Panel & Rank-1 Unlock Calibration.

Runs strictly on GPU 0 (CUDA_VISIBLE_DEVICES=0).
Produces:
  - /workspace/casmi26/checkpoints/meta_ranker/oof_clean_8fam_v10_fold0.parquet
  - /workspace/casmi26/checkpoints/meta_ranker/clean_8fam_v10_calibration.json

Zero-leak guarantees:
  - Excludes 100% of Fold-0 train molecules from packed_spectra (fold != 0 & ~is_enveda_np)
  - Excludes 100% of Fold-0 train molecules from data_cache_fold0.pkl (raw ik14 + canon_ik14)
  - Exact 464 strictly clean queries: clean223 (neg_np=106, na_k=46, pos_np=71) + val_enveda_np=241
  - Nested 5-fold GroupKFold grouped strictly by `true_ik14` (so even the 16 shared true_ik14
    between clean223 and val_enveda_np never cross train/val splits).
"""
from __future__ import annotations

import gc
import json
import math
import os
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

# Paths
ROOT = Path("/workspace/casmi26")
META_DIR = ROOT / "checkpoints" / "meta_ranker"
V10_DIR = ROOT / "external" / "kaggle_assets" / "jnliang_casmi26-scorer-v10-fwdfrag"
DATA_CACHE_F0 = ROOT / "checkpoints" / "glacier_posneg" / "fold0" / "data_cache_fold0.pkl"
UNIQ_CANON_P = ROOT / "data" / "packed_spectra" / "unique_canon_mols.parquet"
OOF_10WAY_P = META_DIR / "oof_panel_10way_fold0.parquet"
VAL_ENP_SPEC_P = ROOT / "data" / "cv_benchmark" / "val_enveda_np.parquet"
S2FP_10226_CKPT = ROOT / "checkpoints" / "spec2fp_10226" / "fold0" / "best_ema_fp16.pt"
ULMS_10226_CKPT = ROOT / "checkpoints" / "ultrams_10226" / "fold0" / "best_ema_fp16.pt"
FP_BITS_P = ROOT / "submit" / "models_pkg_v4" / "fp_bits.npy"
if not FP_BITS_P.exists():
    FP_BITS_P = ROOT / "external" / "kaggle_assets" / "dmitriigluzdov_casmi26-fold-safe-fpnet" / "fp_bits.npy"

OUT_PARQUET = META_DIR / "oof_clean_8fam_v10_fold0.parquet"
OUT_JSON = META_DIR / "clean_8fam_v10_calibration.json"

sys.path.insert(0, str(ROOT / "submit"))
sys.path.insert(0, str(V10_DIR))

import ace_infer as _ai
import ace_v5_ext as _av5
import magma_v2_kit as _mk
import v6_phys_kit as _v6k
import v10_fwdfrag_kit as _v10k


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
        tr = is_true_by_q[q]
        t_idx = int(np.argmax(tr))
        t_val = float(sc[t_idx])
        if not math.isfinite(t_val):
            mrrs.append(0.0)
            r1s.append(0.0)
            continue
        other = np.delete(sc, t_idx)
        # Conservative tie-breaking: >= true counts as ahead
        rk = 1 + int(np.sum(np.isfinite(other) & (other >= t_val)))
        mrrs.append(1.0 / rk if rk <= 25 else 0.0)
        r1s.append(1.0 if rk == 1 else 0.0)
    return {
        "n": len(qids),
        "mrr": float(np.mean(mrrs)) if mrrs else 0.0,
        "r1": float(np.mean(r1s)) if r1s else 0.0,
    }


def score_v10_checkpoint(
    ckpt_path: Path,
    q_specs: dict[str, list[dict[str, Any]]],
    cands_by_q: dict[str, list[str]],
    device: torch.device,
    gcache: dict[str, Any],
    fcache: dict[str, Any],
    elcache: dict[str, np.ndarray],
) -> dict[str, dict[str, float]]:
    """Run exact e160-parity V10 scoring on GPU."""
    t0 = time.time()
    ck = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    net = _v10k.V10TimsFwdFragGPS(ck["cfg"]).to(device)
    net.load_state_dict(ck["state_dict"], strict=True)
    net.eval()

    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    use_amp = device.type == "cuda"
    dummy_g = _v6k.smiles_to_graph("C")

    out: dict[str, dict[str, float]] = {}
    with torch.inference_mode():
        for qid, cs in cands_by_q.items():
            rows = q_specs.get(qid, [])[:32]
            if not rows or not cs:
                out[qid] = {s: np.nan for s in cs}
                continue
            gs, vg = [], []
            for s in cs:
                g = gcache.get(s)
                if g is None:
                    gs.append(dummy_g)
                    vg.append(False)
                else:
                    gs.append(g)
                    vg.append(True)
            if sum(vg) < 2:
                out[qid] = {s: np.nan for s in cs}
                continue

            K = len(cs)
            gb = _v6k.collate_graphs(gs, device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                H10, av10, gm10, adj10, ae10 = net.encode_graphs(gb, edge_drop=0.0)
            Ag10 = int(H10.shape[1])

            mr_l, ff_l, fm_l, el_l, fn_l = [], [], [], [], []
            for s in cs:
                fi10 = fcache.get(s)
                mr, ff, fm, fn = _v10k.build_frag_tensors_v10(fi10, max_atoms=Ag10, max_frags=256)
                mr_l.append(mr)
                ff_l.append(ff)
                fm_l.append(fm)
                el_l.append(elcache[s])
                fn_l.append(fn)

            max_k = max(max(fn_l), 1)
            mret_t = torch.zeros((K, max_k, Ag10), dtype=torch.float32, device=device)
            fft_t = torch.zeros((K, max_k, 11), dtype=torch.float32, device=device)
            fvt_t = torch.zeros((K, max_k), dtype=torch.bool, device=device)
            for ci in range(K):
                fn = fn_l[ci]
                if fn > 0:
                    mret_t[ci, :fn, :Ag10] = torch.from_numpy(mr_l[ci][:, :Ag10]).to(device)
                    fft_t[ci, :fn] = torch.from_numpy(ff_l[ci]).to(device)
                    fvt_t[ci, :fn] = True

            cgroups: dict[tuple, list[tuple[np.ndarray, np.ndarray, float]]] = defaultdict(list)
            for r in rows:
                prec = float(r["precursor_mz"])
                if not math.isfinite(prec) or prec <= 0:
                    continue
                mz = np.asarray(r["ms2_mzs"], dtype=np.float64)
                it = np.asarray(r["ms2_ints"], dtype=np.float64)
                if len(mz) != len(it) or len(mz) < 2:
                    continue
                ad = str(r["adduct"] or "")
                aid = _v6k.adduct_to_index(ad)
                pol_f = _v6k.parse_pol(r.get("ionization_mode", ""), ad)
                pol_i = 1 if pol_f >= 0.0 else -1
                cev, cek = _v6k.parse_ce(r.get("collision_energy_ev", None))
                is_tims = float(r.get("is_tims", 1.0))
                key = (ad, aid, round(float(cev) / 5.0) * 5.0, int(cek > 0.5), pol_i, is_tims, round(prec, 1))
                cgroups[key].append((mz, it, prec))

            if not cgroups:
                out[qid] = {s: np.nan for s in cs}
                continue

            sc10_tot = np.zeros(K, dtype=np.float64)
            nsp10 = 0
            for (ad, aid, cer, cki, pol_i, is_tims, prr), spl in cgroups.items():
                _, ch_act = _v10k.get_ion_channel_offsets_v10(ad, pol_i)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    c10 = net.encode_condition(
                        torch.full((K,), aid, dtype=torch.long, device=device),
                        torch.full((K,), float(cer), dtype=torch.float32, device=device),
                        torch.full((K,), float(cki), dtype=torch.float32, device=device),
                        torch.full((K,), float(pol_i), dtype=torch.float32, device=device),
                        torch.full((K,), float(is_tims), dtype=torch.float32, device=device),
                        torch.full((K,), float(prr), dtype=torch.float32, device=device),
                    )
                    p10 = net.predict_from_graph_tokens(
                        H10, av10, gm10, adj10, ae10, mret_t, fft_t, fvt_t, c10,
                        torch.from_numpy(ch_act).to(device).unsqueeze(0).expand(K, -1),
                    )
                p10_np = p10.float().cpu().numpy()
                fg_l = [
                    _v10k.compute_frag_channel_gate(mr_l[ci], el_l[ci], ch_act)[0] if fn_l[ci] > 0 else None
                    for ci in range(K)
                ]
                for mz, it, prec in spl:
                    for ci in range(K):
                        if fn_l[ci] == 0:
                            continue
                        _, c75, _, _ = _v10k.score_forward_v10_multi_metric(
                            mz, it, prec, pol_i, ad, fm_l[ci], fg_l[ci], p10_np[ci, : fn_l[ci], :],
                            ppm_tol=15.0, merge_da=0.003, obs_min_rel=0.002,
                        )
                        sc10_tot[ci] += c75
                    nsp10 += 1

            if nsp10 > 0:
                out[qid] = {s: (float(sc10_tot[i] / nsp10) if vg[i] else np.nan) for i, s in enumerate(cs)}
            else:
                out[qid] = {s: np.nan for s in cs}

    del net, ck
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"[v10] Scored {len(out)} queries with {ckpt_path.name} in {time.time() - t0:.1f}s", flush=True)
    return out


def make_group_folds(q_meta: pd.DataFrame, n_splits: int = 5, seed: int = 42) -> dict[str, int]:
    """Deterministic stratified GroupKFold grouped strictly by true_ik14."""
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


def optimize_weights_simplex(
    z_mats: dict[str, dict[str, np.ndarray]],
    is_true: dict[str, np.ndarray],
    qids: list[str],
    models: list[str],
    prior_w: np.ndarray,
    l2_reg: float = 0.015,
    n_restarts: int = 12,
    seed: int = 42,
) -> np.ndarray:
    """Optimize simplex weights (sum=1, w>=0) for direct rerank_multi z-score fusion."""
    M = len(models)
    if not qids:
        return prior_w.copy()

    # Pre-stack (n_cands, M) arrays per query
    mats = [np.stack([z_mats[m][q] for m in models], axis=1) for q in qids]
    t_idxs = [int(np.argmax(is_true[q])) for q in qids]

    def obj(w: np.ndarray) -> float:
        mrr_sum = 0.0
        for mat, ti in zip(mats, t_idxs):
            sc = mat @ w
            tv = sc[ti]
            # Smooth tie-safe rank + small margin bonus for smooth landscape
            rk = 1 + int(np.sum(sc >= tv)) - 1  # excludes self cleanly since sc[ti] == tv
            mrr_sum += 1.0 / rk if rk <= 25 else 0.0
        mrr = mrr_sum / len(mats)
        reg = l2_reg * float(np.sum((w - prior_w) ** 2))
        return mrr - reg

    rng = np.random.default_rng(seed)
    best_w = prior_w.copy()
    best_val = obj(best_w)

    # Candidate starts: prior, uniform, single-model dominant, Dirichlet draws
    starts = [prior_w.copy(), np.ones(M) / M]
    for m_i in range(M):
        e = np.full(M, 0.05 / max(M - 1, 1))
        e[m_i] = 0.95
        starts.append(e)
    for _ in range(n_restarts):
        starts.append(rng.dirichlet(np.ones(M) * 1.5))

    for w0 in starts:
        w = w0.copy()
        v = obj(w)
        # Coordinate descent on simplex with decreasing step sizes
        for step in (0.12, 0.06, 0.03, 0.015, 0.005):
            improved = True
            it = 0
            while improved and it < 20:
                improved = False
                it += 1
                for i in range(M):
                    for j in range(M):
                        if i == j or w[j] < step - 1e-12:
                            continue
                        w_try = w.copy()
                        w_try[i] += step
                        w_try[j] -= step
                        w_try = np.clip(w_try, 0.0, 1.0)
                        w_try /= w_try.sum()
                        vt = obj(w_try)
                        if vt > v + 1e-9:
                            w, v = w_try, vt
                            improved = True
        if v > best_val + 1e-9:
            best_val = v
            best_w = w.copy()

    return best_w


def evaluate_weighted_blend(
    z_mats: dict[str, dict[str, np.ndarray]],
    is_true: dict[str, np.ndarray],
    qids: list[str],
    models: list[str],
    weights: np.ndarray,
) -> dict[str, float]:
    scores = {}
    for q in qids:
        sc = np.zeros_like(z_mats[models[0]][q])
        for m, w in zip(models, weights):
            if w > 0:
                sc = sc + w * z_mats[m][q]
        scores[q] = sc
    return eval_mrr_r1(scores, is_true, qids)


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
    """Evaluate V10-aware Rank-1 unlock gate: replace base_col's Rank-1 when challenger passes all 3 gates."""
    wins = losses = neutrals = swaps = 0
    base_mrr_by_f: dict[int, list[float]] = defaultdict(list)
    new_mrr_by_f: dict[int, list[float]] = defaultdict(list)
    all_base, all_new = [], []

    for q in qids:
        tr = is_true[q]
        t_idx = int(np.argmax(tr))
        base_sc = z_mats[base_col][q]
        # Order candidates by base_col descending (tie-break deterministically by index)
        order = np.argsort(-base_sc, kind="mergesort")
        r1 = int(order[0])

        # Base MRR
        rk_base = int(np.where(order == t_idx)[0][0]) + 1
        mrr_base = 1.0 / rk_base if rk_base <= 25 else 0.0

        # Calibrated posterior from p_weights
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

        # Best challenger among ranks 2..min(K, 25)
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
                # Move best_c to Rank 1, shift others down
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
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[init] Building 100%-Leak-Free 8-Family V10-Aware OOF Panel | device={device}", flush=True)

    # 1. Load 10-way panel & enforce strict 0%-leak filter
    df10 = pd.read_parquet(OOF_10WAY_P)
    uc = pd.read_parquet(UNIQ_CANON_P, columns=["canon_ik14", "fold", "is_enveda_np"])
    train_ik14_packed = set(uc.loc[(uc["fold"] != 0) & (~uc["is_enveda_np"]), "canon_ik14"].astype(str))

    df10["qid"] = df10["panel"].astype(str) + "||" + df10["molecule_id"].astype(str)
    q_info = df10[["qid", "panel", "molecule_id", "true_ik14", "mode_group"]].drop_duplicates().reset_index(drop=True)
    clean_q = q_info[~q_info["true_ik14"].astype(str).isin(train_ik14_packed)].copy().reset_index(drop=True)
    assert len(clean_q) == 464, f"Expected 464 clean queries, got {len(clean_q)}"
    n_c223 = int((clean_q["panel"] != "val_enveda_np").sum())
    n_enp = int((clean_q["panel"] == "val_enveda_np").sum())
    print(f"[filter] Clean queries: total={len(clean_q)} (clean223={n_c223}, val_enveda_np={n_enp})", flush=True)

    clean_qids = set(clean_q["qid"].tolist())
    df_clean = df10[df10["qid"].isin(clean_qids)].copy().reset_index(drop=True)

    # 2. Load data_cache_fold0.pkl for clean223 spectra + verify 0% leak vs Fold-0 forward train!
    t_dc = time.time()
    gc.disable()
    with open(DATA_CACHE_F0, "rb") as f:
        dc = pickle.load(f)
    gc.enable()
    print(f"[data] Loaded data_cache_fold0.pkl in {time.time() - t_dc:.1f}s", flush=True)

    fwd_train_iks = {str(r[0]) for r in dc["train_records"]}
    leak_fwd = len(set(clean_q["true_ik14"].astype(str)) & fwd_train_iks)
    leak_inv = len(set(clean_q["true_ik14"].astype(str)) & train_ik14_packed)
    print(f"[leak-check] true_ik14 overlap with forward Fold-0 train={leak_fwd}, packed_spectra Fold-0 train={leak_inv}", flush=True)
    assert leak_fwd == 0 and leak_inv == 0, f"Leak detected! fwd={leak_fwd}, inv={leak_inv}"

    # 3. Build unified spectra for all 464 queries (for both V10 and 10226 models)
    enp_spec_df = pd.read_parquet(VAL_ENP_SPEC_P)
    enp_by_mid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in enp_spec_df.itertuples(index=False):
        enp_by_mid[str(r.molecule_id)].append({
            "molecule_id": f"val_enveda_np||{r.molecule_id}",
            "precursor_mz": float(r.precursor_mz),
            "ms2_mzs": r.ms2_mzs,
            "ms2_ints": r.ms2_normalized_intensities,
            "adduct": str(r.adduct),
            "ionization_mode": str(r.ionization_mode),
            "instrument_type": str(r.instrument_type),
            "collision_energy_ev": r.collision_energy_ev,
            "collision_energy_orig": r.collision_energy_orig,
            "collision_energy_orig_units": r.collision_energy_orig_units,
            "base_peak_intensity": float(r.base_peak_intensity) if r.base_peak_intensity is not None else -1.0,
            "is_tims": 1.0,
        })

    q_specs: dict[str, list[dict[str, Any]]] = {}
    spec_rows_for_df: list[dict[str, Any]] = []

    panel_dc_map = {"neg_np": dc["vg_neg"], "na_k": dc["vg_na"], "pos_np": dc["vg_pos"]}
    for pname, groups in panel_dc_map.items():
        for gid, form, recs, cands in groups:
            qid = f"{pname}||{gid}"
            if qid not in clean_qids:
                continue
            slist = []
            for rec in recs:
                _, _, _, _, ad, ce, instr, prec, peaks, _ = rec
                ad_s = str(ad)
                pol_s = "negative" if (ad_s.endswith("-") or ad_s in ("[M-H]-", "[M+Cl]-", "[M+CHO2]-", "[M+CH2O2-H]-", "[M-H2O-H]-", "[M+C2H4O2-H]-")) else "positive"
                ce_f = float(ce) if (ce is not None and math.isfinite(float(ce))) else 30.0
                row_d = {
                    "molecule_id": qid,
                    "precursor_mz": float(prec),
                    "ms2_mzs": peaks[:, 0].astype(np.float64),
                    "ms2_ints": peaks[:, 1].astype(np.float64),
                    "adduct": ad_s,
                    "ionization_mode": pol_s,
                    "instrument_type": str(instr),
                    "collision_energy_ev": [ce_f],
                    "collision_energy_orig": str(ce_f),
                    "collision_energy_orig_units": "eV",
                    "base_peak_intensity": np.nan,
                    "is_tims": 1.0 if "tims" in str(instr).lower() else 0.0,
                }
                slist.append(row_d)
                spec_rows_for_df.append({
                    "molecule_id": qid,
                    "precursor_mz": float(prec),
                    "ms2_mzs": peaks[:, 0].astype(np.float64),
                    "ms2_normalized_intensities": peaks[:, 1].astype(np.float64),
                    "adduct": ad_s,
                    "ionization_mode": pol_s,
                    "instrument_type": str(instr),
                    "collision_energy_ev": [ce_f],
                    "collision_energy_orig": str(ce_f),
                    "collision_energy_orig_units": "eV",
                    "base_peak_intensity": np.nan,
                })
            q_specs[qid] = slist

    for r in clean_q[clean_q["panel"] == "val_enveda_np"].itertuples(index=False):
        qid = r.qid
        slist = enp_by_mid[str(r.molecule_id)]
        q_specs[qid] = slist
        for d in slist:
            spec_rows_for_df.append({
                "molecule_id": qid,
                "precursor_mz": d["precursor_mz"],
                "ms2_mzs": d["ms2_mzs"],
                "ms2_normalized_intensities": d["ms2_ints"],
                "adduct": d["adduct"],
                "ionization_mode": d["ionization_mode"],
                "instrument_type": d["instrument_type"],
                "collision_energy_ev": d["collision_energy_ev"],
                "collision_energy_orig": d["collision_energy_orig"],
                "collision_energy_orig_units": d["collision_energy_orig_units"],
                "base_peak_intensity": d["base_peak_intensity"],
            })

    assert len(q_specs) == 464, f"Missing specs: got {len(q_specs)}/464"
    spec_df = pd.DataFrame(spec_rows_for_df)
    print(f"[specs] Built unified spec_df: {len(spec_df):,} spectra across {len(q_specs)} clean queries", flush=True)

    # Free dc right away to save RAM
    del dc
    gc.collect()

    # Build cands_by_q preserving exact order in df_clean
    cands_by_q: dict[str, list[str]] = {}
    for qid, g in df_clean.groupby("qid", sort=False):
        cands_by_q[str(qid)] = g["canon_smiles"].astype(str).tolist()

    # 4. Run Spec2FP-10226 (z+1.50, mask=True) & UltraMS-10226 (z+1.25, mask=True) on GPU 0
    print("[10226] Running Spec2FP-10226 (z+1.50, mask_domain_shortcuts=True) on GPU 0...", flush=True)
    fp_bits = _av5.load_fp_bits_10226(fp_bits_path=FP_BITS_P, verify_sha256=True)
    res_s2 = _av5.run_spec2fp_10226(
        test_df=spec_df,
        cands_by_mid=cands_by_q,
        ckpt_paths=[str(S2FP_10226_CKPT)],
        device=device,
        logit_offset=1.50,
        w_bz=0.65,
        w_cos=0.35,
        high_mass_da=550.0,
        apply_timstof_pos_efix=True,
        mask_domain_shortcuts=True,
        fp_bits=fp_bits,
    )
    print(f"  Spec2FP-10226 meta: {res_s2['meta']}", flush=True)

    print("[10226] Running UltraMS-10226 (z+1.25, mask_domain_shortcuts=True) on GPU 0...", flush=True)
    res_ul = _av5.run_ultrams_10226(
        test_df=spec_df,
        cands_by_mid=cands_by_q,
        ckpt_paths=[str(ULMS_10226_CKPT)],
        device=device,
        logit_offset=1.25,
        w_bz=0.50,
        w_cos=0.50,
        high_mass_da=550.0,
        apply_timstof_pos_efix=True,
        mask_domain_shortcuts=True,
        fp10226_cache=res_s2["fp10226_cache"],
        fp_bits=fp_bits,
    )
    print(f"  UltraMS-10226 meta: {res_ul['meta']}", flush=True)

    # 5. Precompute V10 graph & cleavage caches for all unique candidate SMILES
    uniq_smis = list(dict.fromkeys(df_clean["canon_smiles"].astype(str).tolist()))
    print(f"[v10-prep] Featurizing {len(uniq_smis):,} unique candidate SMILES for V10...", flush=True)
    t_vp = time.time()
    gcache, fcache, elcache = {}, {}, {}
    for s in uniq_smis:
        g = _v6k.smiles_to_graph(s)
        gcache[s] = g
        if g is not None:
            elcache[s] = g[0][:, 0].astype(np.int64)
            fcache[s] = _mk.enumerate_cleavage_v2(s, max_frags_out=255, return_masks=True)
        else:
            elcache[s] = np.zeros(1, dtype=np.int64)
            fcache[s] = None
    print(f"[v10-prep] Featurized {len(uniq_smis):,} SMILES in {time.time() - t_vp:.1f}s", flush=True)

    # Score BOTH final_v10_fwdfrag.pt (jnliang_v10) and best_validation_v10_fwdfrag.pt (jnliang_v10_cv)
    v10_final_scores = score_v10_checkpoint(
        V10_DIR / "final_v10_fwdfrag.pt", q_specs, cands_by_q, device, gcache, fcache, elcache
    )
    v10_cv_scores = score_v10_checkpoint(
        V10_DIR / "best_validation_v10_fwdfrag.pt", q_specs, cands_by_q, device, gcache, fcache, elcache
    )

    # 6. Assemble clean 8-family aligned parquet
    def _lookup_col(score_dict: dict[str, dict[str, Any]]) -> np.ndarray:
        vals = []
        for r in df_clean.itertuples(index=False):
            v = score_dict.get(str(r.qid), {}).get(str(r.canon_smiles), np.nan)
            vals.append(np.nan if v is None else float(v))
        return np.asarray(vals, dtype=np.float32)

    out_df = pd.DataFrame({
        "qid": df_clean["qid"].astype(str),
        "panel": df_clean["panel"].astype(str),
        "molecule_id": df_clean["molecule_id"].astype(str),
        "true_ik14": df_clean["true_ik14"].astype(str),
        "canon_ik14": df_clean["canon_ik14"].astype(str),
        "canon_smiles": df_clean["canon_smiles"].astype(str),
        "is_true": df_clean["is_true"].astype(bool),
        "mode_group": df_clean["mode_group"].astype(str),
        "n_spectra": df_clean["n_spectra"].astype(np.int32),
        "n_cands": df_clean["n_cands"].astype(np.int32),
        "exact_mass": df_clean["exact_mass"].astype(np.float32),
        "num_heavy_atoms": df_clean["num_heavy_atoms"].astype(np.int32),
        # All 8 aligned model scores
        "jnliang_v10": _lookup_col(v10_final_scores),
        "jnliang_v10_cv": _lookup_col(v10_cv_scores),
        "glacier_posneg": df_clean["glacier_raw"].astype(np.float32),
        "fiora_posneg": df_clean["fiora_hyb"].astype(np.float32),
        "fiora_ent": df_clean["fiora_ent"].astype(np.float32),
        "fiora_cos": df_clean["fiora_cos"].astype(np.float32),
        "iceberg_posneg": df_clean["iceberg_raw"].astype(np.float32),
        "isomercross_pro": df_clean["isomercross_raw"].astype(np.float32),
        "spec2fp_10226_bz": _lookup_col(res_s2["bz"]),
        "spec2fp_10226_cos": _lookup_col(res_s2["cos"]),
        "spec2fp_10226_fused": _lookup_col(res_s2["fused"]),
        "ultrams_10226_bz": _lookup_col(res_ul["bz"]),
        "ultrams_10226_cos": _lookup_col(res_ul["cos"]),
        "ultrams_10226_fused": _lookup_col(res_ul["fused"]),
        "fpnet_fold0": df_clean["fpnet_fold0"].astype(np.float32),
    })
    out_df.to_parquet(OUT_PARQUET, index=False)
    print(f"[save] Wrote {OUT_PARQUET} ({len(out_df):,} rows, {out_df['qid'].nunique()} clean queries)", flush=True)

    # 7. Single-model head-to-head table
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

    single_summary: dict[str, Any] = {}
    print("\n=== SINGLE-MODEL STANDALONE MRR@25 (100% CLEAN 464-MOL PANEL) ===")
    hdr = f"{'Model':22s} | {'ALL464':>7s} | {'C223':>7s} | {'ENP241':>7s} | {'pos_only':>8s} | {'neg_only':>8s} | {'dual':>8s}"
    print(hdr)
    print("-" * len(hdr))
    for c in score_cols:
        r_all = eval_mrr_r1(raw_mats[c], is_true_by_q, all_qids)
        r_c223 = eval_mrr_r1(raw_mats[c], is_true_by_q, c223_qids)
        r_enp = eval_mrr_r1(raw_mats[c], is_true_by_q, enp_qids)
        r_modes = {m: eval_mrr_r1(raw_mats[c], is_true_by_q, qs) for m, qs in mode_qids.items()}
        r_panels = {p: eval_mrr_r1(raw_mats[c], is_true_by_q, qs) for p, qs in panel_qids.items()}
        single_summary[c] = {
            "all464": r_all, "clean223": r_c223, "val_enveda_np": r_enp,
            "by_mode": r_modes, "by_panel": r_panels,
        }
        print(
            f"{c:22s} | {r_all['mrr']:7.4f} | {r_c223['mrr']:7.4f} | {r_enp['mrr']:7.4f} | "
            f"{r_modes['pos_only']['mrr']:8.4f} | {r_modes['neg_only']['mrr']:8.4f} | {r_modes['dual_mode']['mrr']:8.4f}"
        )

    # 8. Part 1A: Nested 5-fold GroupKFold Direct-rerank_multi C1 Weight Optimization (unit_var=False, sum_lam=1.00)
    fold_of_q = make_group_folds(q_meta, n_splits=5, seed=42)
    c1_models = [
        "jnliang_v10", "glacier_posneg", "fiora_posneg", "iceberg_posneg",
        "isomercross_pro", "spec2fp_10226_fused", "ultrams_10226_fused",
    ]
    c1_models_bz = [
        "jnliang_v10", "glacier_posneg", "fiora_posneg", "iceberg_posneg",
        "isomercross_pro", "spec2fp_10226_bz", "ultrams_10226_bz",
    ]

    # v5a current weights mapped to the 7 families (folding v10+v9+cp+v11 -> jnliang_v10 total jnliang weight)
    v5a_pos_w = np.array([0.30, 0.22, 0.20, 0.14, 0.03, 0.08, 0.03], dtype=np.float64)
    v5a_neg_w = np.array([0.34, 0.24, 0.24, 0.05, 0.02, 0.08, 0.03], dtype=np.float64)
    # Also exact v5a weights when ONLY v10 is present (renormalized without v9/cp/v11)
    v5a_pos_renorm = np.array([0.16, 0.22, 0.20, 0.14, 0.03, 0.08, 0.03], dtype=np.float64)
    v5a_pos_renorm /= v5a_pos_renorm.sum()
    v5a_neg_renorm = np.array([0.20, 0.24, 0.24, 0.05, 0.02, 0.08, 0.03], dtype=np.float64)
    v5a_neg_renorm /= v5a_neg_renorm.sum()

    v5a_by_mode = {"pos_only": v5a_pos_w, "neg_only": v5a_neg_w, "dual_mode": v5a_pos_w}
    v5a_renorm_by_mode = {"pos_only": v5a_pos_renorm, "neg_only": v5a_neg_renorm, "dual_mode": v5a_pos_renorm}

    def run_nested_c1(models_list: list[str], tag: str) -> dict[str, Any]:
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
                # Inner CV over l2_reg in [0.005, 0.02, 0.06, 0.15]
                inner_folds = sorted({fold_of_q[q] for q in tr_q})
                best_reg, best_inner = 0.02, -1.0
                for reg in (0.005, 0.02, 0.06, 0.15):
                    in_sc = {}
                    for inf in inner_folds:
                        itr = [q for q in tr_q if fold_of_q[q] != inf]
                        iva = [q for q in tr_q if fold_of_q[q] == inf]
                        wi = optimize_weights_simplex(z_mats, is_true_by_q, itr, models_list, prior_w, l2_reg=reg, n_restarts=8, seed=100 + f * 10 + inf)
                        for q in iva:
                            in_sc[q] = sum(wi[k] * z_mats[models_list[k]][q] for k in range(len(models_list)))
                    in_mrr = eval_mrr_r1(in_sc, is_true_by_q, tr_q)["mrr"]
                    if in_mrr > best_inner + 1e-9:
                        best_inner = in_mrr
                        best_reg = reg
                wf = optimize_weights_simplex(z_mats, is_true_by_q, tr_q, models_list, prior_w, l2_reg=best_reg, n_restarts=14, seed=42 + f)
                fold_ws.append(wf)
                for q in va_q:
                    sc = sum(wf[k] * z_mats[models_list[k]][q] for k in range(len(models_list)))
                    oof_sc_m[q] = sc
                    oof_scores_all[q] = sc
                    v5a_scores_all[q] = sum(prior_w[k] * z_mats[models_list[k]][q] for k in range(len(models_list)))
                    v5a_ren_scores_all[q] = sum(v5a_renorm_by_mode[m][k] * z_mats[models_list[k]][q] for k in range(len(models_list)))

            mean_w = np.mean(fold_ws, axis=0)
            mean_w = mean_w / mean_w.sum()
            r_v10 = eval_mrr_r1(raw_mats["jnliang_v10"], is_true_by_q, mqs)
            r_v5a = eval_mrr_r1(v5a_scores_all, is_true_by_q, mqs)
            r_v5a_ren = eval_mrr_r1(v5a_ren_scores_all, is_true_by_q, mqs)
            r_nested = eval_mrr_r1(oof_sc_m, is_true_by_q, mqs)
            # Also evaluate clean rounded consensus weights (sum=1.00)
            r_cons = evaluate_weighted_blend(z_mats, is_true_by_q, mqs, models_list, mean_w)

            # Breakdown by clean223 vs enp within this mode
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
                "consensus_full_mrr": r_cons["mrr"],
            }
            print(
                f"  [{m:9s} n={len(mqs):3d}] V10={r_v10['mrr']:.5f} | v5a={r_v5a['mrr']:.5f} (ren={r_v5a_ren['mrr']:.5f}) | "
                f"NestedOpt={r_nested['mrr']:.5f} (dV10={r_nested['mrr']-r_v10['mrr']:+.5f}, dv5a={r_nested['mrr']-r_v5a['mrr']:+.5f})"
            )
            print(f"    mean_w: {res_modes[m]['mean_weights']}")

        # Aggregate across all 464, clean223, enp241
        agg = {}
        for sname, sqs in [("all464", all_qids), ("clean223", c223_qids), ("val_enveda_np", enp_qids)]:
            rv10 = eval_mrr_r1(raw_mats["jnliang_v10"], is_true_by_q, sqs)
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

    c1_fused_res = run_nested_c1(c1_models, "10226_fused")
    c1_bz_res = run_nested_c1(c1_models_bz, "10226_bz")

    # 9. Part 1B: Exact V10-Aware Rank-1 Unlock Gate (Ace v6)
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
        # Nested 5-fold GroupKFold gate selection (maximize net_delta with worst_fold >= -0.005 & win_rate >= 0.65)
        nested_wins = nested_losses = nested_neut = nested_swaps = 0
        nested_base_f, nested_new_f = defaultdict(list), defaultdict(list)
        chosen_per_fold = []

        for f in range(5):
            tr_q = [q for q in all_qids if fold_of_q[q] != f]
            va_q = [q for q in all_qids if fold_of_q[q] == f]
            best_score = -1e9
            best_cfg = (0.50, 0.30, 0.75, 4)
            for temp, tp, tf, k in grid_params:
                r = evaluate_unlock_gate(
                    z_mats, is_true_by_q, tr_q, fold_of_q, base_col, p_w, temp, tp, tf, k, agree_models, fwd_models
                )
                # Objective: net gain penalized if worst_fold < 0 or win_rate < 0.70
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

        fold_d_nested = {str(f): round(nested_new_f[f] - nested_base_f[f], 5) for f in range(5)}
        # Clean sweep table at fixed T=0.50 for reporting exact operating points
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

        # Sort sweep rows by all464 net_delta_mrr desc, showing top 8 + safest (worst_fold >= 0 & max win_rate)
        sweep_sorted = sorted(sweep_rows, key=lambda x: (x["all464"]["worst_fold_delta"] >= 0.0, x["all464"]["net_delta_mrr"]), reverse=True)
        print(f"  Nested-CV Gate ({label}): swaps={nested_swaps} W/L/N={nested_wins}/{nested_losses}/{nested_neut} "
              f"WR={nested_wins/max(nested_wins+nested_losses,1):.3f} | fold_deltas={fold_d_nested}")
        print(f"  Chosen per fold: {chosen_per_fold}")
        print(f"  Top Operating Points (T=0.50):")
        for sr in sweep_sorted[:8]:
            a, c, e = sr["all464"], sr["clean223"], sr["val_enveda_np"]
            print(
                f"    tp={sr['tau_p']:.2f} tf={sr['tau_fwd']:.2f} K={sr['K']} | "
                f"ALL464: sw={a['swaps']:2d} W/L/N={a['wins']:2d}/{a['losses']:2d}/{a['neutrals']:2d} WR={a['win_rate']:.3f} dMRR={a['net_delta_mrr']:+.5f} worstF={a['worst_fold_delta']:+.5f} | "
                f"C223: W/L/N={c['wins']:2d}/{c['losses']:2d}/{c['neutrals']:2d} dMRR={c['net_delta_mrr']:+.5f} | "
                f"ENP: W/L/N={e['wins']:2d}/{e['losses']:2d}/{e['neutrals']:2d} dMRR={e['net_delta_mrr']:+.5f}"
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
                "chosen_per_fold": chosen_per_fold,
            },
            "top_operating_points": sweep_sorted[:12],
        }

    unlock_v10_final = run_unlock_analysis("jnliang_v10", p_weights_v6, "V10_final")
    unlock_v10_cv = run_unlock_analysis("jnliang_v10_cv", p_weights_v6_cv, "V10_cv")

    summary = {
        "n_clean_queries": 464,
        "n_clean223": n_c223,
        "n_val_enveda_np": n_enp,
        "n_rows": int(len(out_df)),
        "leaks": {"forward_fold0_train": leak_fwd, "packed_spectra_fold0_train": leak_inv},
        "single_models": single_summary,
        "part1a_c1_fused": c1_fused_res,
        "part1a_c1_bz": c1_bz_res,
        "part1b_unlock_v10_final": unlock_v10_final,
        "part1b_unlock_v10_cv": unlock_v10_cv,
        "elapsed_s": round(time.time() - t0, 1),
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {OUT_PARQUET} & {OUT_JSON} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
