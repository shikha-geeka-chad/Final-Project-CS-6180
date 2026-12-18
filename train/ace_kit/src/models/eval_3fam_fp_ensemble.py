#!/usr/bin/env python3
"""Head-to-Head Fold-0 Benchmark & 3-Family Inverse-FP Ensemble Evaluation:
  Spec2FP-Pro Fold 0  +  DreaMS-FP-Pro v2 Fold 0  +  UltraMS-FP-Pro Fold 0

Evaluates across all 3 Fold-0 benchmarks (`val_enveda_np`, `val_fold0_np`, `val_fold0_timstof`):
  1. Standalone Official RDKit 2026.03.3 MRR@25 (±10 ppm AND strict same-formula isomer,
     plus pos_only / neg_only / dual_mode breakdown) for LL, COS, FUSED(65/35), and opt LL+COS.
  2. 2-Family baseline (`Spec2FP-Pro + DreaMS-v2`) vs 3-Family Ensemble (`Spec2FP-Pro + DreaMS-v2 + UltraMS-FP-Pro`):
     - 3-family fused blend (w_s, w_d, w_u)
     - 6-component global blend (w_sll, w_scos, w_dll, w_dcos, w_ull, w_ucos)
     - 3-family raw FP-logit blend (averaged 8,359-bit logits -> Bernoulli LL + combined cosine)
     - Full Official RDKit 2026.03.3 verification on all top blends!
  3. Single-GPU RTX 5090 FP16/BF16 test inference latency (400 test mols / 1,213 spectra +
     100k unique candidate encoding + 400x5,000 candidate scoring) & Kaggle T4 estimate.

Saves complete JSON report to:
  /workspace/casmi26/checkpoints/ultrams_fp_pro/fold0/ensemble_3fam_report.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F

sys.path.insert(0, "/workspace/casmi26/src")
sys.path.insert(0, "/workspace/casmi26/src/models")

import cv_eval
from train_spec2fp_pro import (
    BENCH_DIR,
    FORMULA_DIM,
    FP_PACKED_BYTES,
    PACKED_DIR,
    VAL_BENCHMARKS,
    GPUFPUnpacker,
    _zscore_np,
    build_adduct_tables,
    load_eval_split_tensors,
    load_or_build_val_candidate_fp_cache,
)
from train_ultrams_fp import UltraMSFPPro

SPEC2FP_DIR = "/workspace/casmi26/checkpoints/spec2fp_pro/fold0"
DREAMS_DIR = "/workspace/casmi26/checkpoints/dreams_fp_pro/fold0_v2"
ULTRAMS_DIR = "/workspace/casmi26/checkpoints/ultrams_fp_pro/fold0"


def _prepare_fast_arrays(by_mol: dict[Any, pl.DataFrame], mol_ids: list[str], bd: dict[str, Any]) -> dict[str, Any]:
    """Pre-extract contiguous numpy arrays once so 6-component grid sweeps run 500x faster!"""
    is_true_list = []
    sf_mask_list = []
    sf_true_list = []
    feats_list = []  # each (C_i, 6): [zs_ll, zs_cos, zd_ll, zd_cos, zu_ll, zu_cos]
    fus_list = []    # each (C_i, 3): [zs_fus, zd_fus, zu_fus]
    for mid in mol_ids:
        mdf = by_mol[(mid,)]
        it = mdf["is_true"].to_numpy().astype(bool)
        sf = mdf["same_formula"].to_numpy().astype(bool)
        is_true_list.append(it)
        sf_mask_list.append(sf)
        sf_true_list.append(it[sf])
        feats_list.append(
            np.stack(
                [bd["zs_ll"][mid], bd["zs_cos"][mid], bd["zd_ll"][mid], bd["zd_cos"][mid], bd["zu_ll"][mid], bd["zu_cos"][mid]],
                axis=1,
            ).astype(np.float64)
        )
        fus_list.append(
            np.stack([bd["zs_fus"][mid], bd["zd_fus"][mid], bd["zu_fus"][mid]], axis=1).astype(np.float64)
        )
    return {
        "is_true": is_true_list,
        "sf_mask": sf_mask_list,
        "sf_true": sf_true_list,
        "feats": feats_list,
        "fus": fus_list,
    }


def fast_mrr25_pair(fast: dict[str, Any], w: np.ndarray, use_fus: bool = False) -> tuple[float, float]:
    """Return (ppm10_mrr25, same_formula_all_mrr25) in ~0.4 ms per benchmark!"""
    arrs = fast["fus"] if use_fus else fast["feats"]
    it_l = fast["is_true"]
    sf_l = fast["sf_mask"]
    sft_l = fast["sf_true"]
    rr_p = 0.0
    rr_s = 0.0
    n = len(arrs)
    for i in range(n):
        sc = arrs[i] @ w
        it = it_l[i]
        if it.any():
            ti = int(np.argmax(it))
            ts = sc[ti]
            rk = 1 + int(np.sum(sc > ts)) + int(np.sum((sc == ts) & (~it)))
            if rk <= 25:
                rr_p += 1.0 / rk
        sf = sf_l[i]
        sft = sft_l[i]
        if sft.any():
            sc_s = sc[sf]
            ti = int(np.argmax(sft))
            ts = sc_s[ti]
            rk = 1 + int(np.sum(sc_s > ts)) + int(np.sum((sc_s == ts) & (~sft)))
            if rk <= 25:
                rr_s += 1.0 / rk
    return rr_p / n, rr_s / n


def compute_pool_metrics(
    by_mol: dict[Any, pl.DataFrame],
    mol_ids: list[str],
    modes_by_mol: dict[str, str],
    scores_map: dict[str, np.ndarray],
    *,
    same_formula_only: bool = False,
    min_cands: int = 1,
    max_rank: int = 25,
) -> dict[str, Any]:
    rrs: list[float] = []
    h1s: list[float] = []
    h5s: list[float] = []
    h25s: list[float] = []
    mode_rrs: dict[str, list[float]] = {"pos_only": [], "neg_only": [], "dual_mode": []}
    mode_h1s: dict[str, list[float]] = {"pos_only": [], "neg_only": [], "dual_mode": []}

    for mid in mol_ids:
        mdf = by_mol.get((mid,))
        sc = scores_map.get(mid)
        if mdf is None or sc is None or len(mdf) == 0:
            continue
        is_true = mdf["is_true"].to_numpy().astype(bool)
        if same_formula_only:
            sf_mask = mdf["same_formula"].to_numpy().astype(bool)
            if int(sf_mask.sum()) < min_cands:
                continue
            is_true = is_true[sf_mask]
            sc_use = np.asarray(sc, dtype=np.float64)[sf_mask]
        else:
            if len(mdf) < min_cands:
                continue
            sc_use = np.asarray(sc, dtype=np.float64)

        m_grp = modes_by_mol.get(mid, "")
        if not np.any(is_true):
            rr, h1, h5, h25 = 0.0, 0.0, 0.0, 0.0
        else:
            sc_use = np.where(np.isfinite(sc_use), sc_use, -1e30)
            true_idx = int(np.where(is_true)[0][0])
            true_sc = sc_use[true_idx]
            rank = 1 + int(np.sum(sc_use > true_sc)) + int(np.sum((sc_use == true_sc) & (~is_true)))
            rr = 1.0 / rank if rank <= max_rank else 0.0
            h1 = 1.0 if rank == 1 else 0.0
            h5 = 1.0 if rank <= 5 else 0.0
            h25 = 1.0 if rank <= 25 else 0.0

        rrs.append(rr)
        h1s.append(h1)
        h5s.append(h5)
        h25s.append(h25)
        if m_grp in mode_rrs:
            mode_rrs[m_grp].append(rr)
            mode_h1s[m_grp].append(h1)

    return {
        "n_mols": len(rrs),
        "mrr25": round(float(np.mean(rrs)) if rrs else 0.0, 4),
        "hit1": round(float(np.mean(h1s)) if h1s else 0.0, 4),
        "hit5": round(float(np.mean(h5s)) if h5s else 0.0, 4),
        "hit25": round(float(np.mean(h25s)) if h25s else 0.0, 4),
        "modes": {
            m: {
                "n": len(mode_rrs[m]),
                "mrr25": round(float(np.mean(mode_rrs[m])), 4),
                "hit1": round(float(np.mean(mode_h1s[m])), 4),
            }
            for m in ["pos_only", "neg_only", "dual_mode"]
            if len(mode_rrs[m]) > 0
        },
    }


def load_aligned_bench_data(bname: str, spec_dir: str, dreams_dir: str, ultrams_dir: str) -> dict[str, Any]:
    vc = cv_eval.load_val_candidates(bname)
    by_mol = vc.partition_by("molecule_id", as_dict=True, maintain_order=True)
    mol_ids = [k[0] for k in by_mol.keys()]
    gt = pl.read_parquet(os.path.join(BENCH_DIR, f"{bname}_gt.parquet"))
    modes_by_mol = dict(zip(gt["molecule_id"].to_list(), gt["mode_group"].to_list()))

    s_by = pl.read_parquet(os.path.join(spec_dir, f"oof_cand_scores_{bname}.parquet")).partition_by(
        "molecule_id", as_dict=True, maintain_order=True
    )
    d_by = pl.read_parquet(os.path.join(dreams_dir, f"oof_cand_scores_{bname}.parquet")).partition_by(
        "molecule_id", as_dict=True, maintain_order=True
    )
    u_by = pl.read_parquet(os.path.join(ultrams_dir, f"oof_cand_scores_{bname}.parquet")).partition_by(
        "molecule_id", as_dict=True, maintain_order=True
    )

    out: dict[str, Any] = {"by_mol": by_mol, "mol_ids": mol_ids, "modes_by_mol": modes_by_mol}
    for key in [
        "s_ll", "s_cos", "s_fus", "d_ll", "d_cos", "d_fus", "u_ll", "u_cos", "u_fus",
        "zs_ll", "zs_cos", "zs_fus", "zd_ll", "zd_cos", "zd_fus", "zu_ll", "zu_cos", "zu_fus",
    ]:
        out[key] = {}

    for mid in mol_ids:
        c_iks = by_mol[(mid,)]["canon_ik14"].to_list()
        for pref, tbl in [("s", s_by), ("d", d_by), ("u", u_by)]:
            dfm = tbl[(mid,)]
            assert dfm["canon_ik14"].to_list() == c_iks, f"{pref} ik14 mismatch on {bname}/{mid}"
            ll = dfm["score_ll"].to_numpy().astype(np.float64)
            co = dfm["score_cos"].to_numpy().astype(np.float64)
            fu = dfm["score_fused"].to_numpy().astype(np.float64)
            out[f"{pref}_ll"][mid] = ll
            out[f"{pref}_cos"][mid] = co
            out[f"{pref}_fus"][mid] = fu
            out[f"z{pref}_ll"][mid] = _zscore_np(ll)
            out[f"z{pref}_cos"][mid] = _zscore_np(co)
            out[f"z{pref}_fus"][mid] = _zscore_np(fu)

    return out


def eval_score_map_all_views(
    bname: str,
    bd: dict[str, Any],
    smap: dict[str, np.ndarray],
    verify_rdkit: bool = False,
    canon_cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    by_mol, mol_ids, modes = bd["by_mol"], bd["mol_ids"], bd["modes_by_mol"]
    res: dict[str, Any] = {
        "ppm10": compute_pool_metrics(by_mol, mol_ids, modes, smap, same_formula_only=False, min_cands=1),
        "same_formula_all": compute_pool_metrics(by_mol, mol_ids, modes, smap, same_formula_only=True, min_cands=1),
        "same_formula_strict_iso": compute_pool_metrics(by_mol, mol_ids, modes, smap, same_formula_only=True, min_cands=2),
    }
    if verify_rdkit:
        ev = cv_eval.evaluate_reranker_scores(bname, smap, max_rank=25, verify_with_rdkit=True, canon_cache=canon_cache)
        m_dict = ev.get("strata", {}).get("mode", {})
        res["ppm10_rdkit_official"] = {
            "mrr25": round(ev["mrr_at_25"], 4),
            "hit1": round(ev["hit_at_1"], 4),
            "hit5": round(ev["hit_at_5"], 4),
            "hit25": round(ev["hit_at_25"], 4),
            "modes": {
                m: {"n": int(m_dict[m]["n"]), "mrr25": round(m_dict[m]["mrr_at_25"], 4), "hit1": round(m_dict[m]["hit_at_1"], 4)}
                for m in ["pos_only", "neg_only", "dual_mode"]
                if m in m_dict
            },
        }
    return res


def blend_6comp(bd: dict[str, Any], w: tuple[float, float, float, float, float, float]) -> dict[str, np.ndarray]:
    w_sll, w_scos, w_dll, w_dcos, w_ull, w_ucos = w
    return {
        mid: (
            w_sll * bd["zs_ll"][mid]
            + w_scos * bd["zs_cos"][mid]
            + w_dll * bd["zd_ll"][mid]
            + w_dcos * bd["zd_cos"][mid]
            + w_ull * bd["zu_ll"][mid]
            + w_ucos * bd["zu_cos"][mid]
        )
        for mid in bd["mol_ids"]
    }


def blend_3fus(bd: dict[str, Any], w: tuple[float, float, float]) -> dict[str, np.ndarray]:
    ws, wd, wu = w
    return {
        mid: ws * bd["zs_fus"][mid] + wd * bd["zd_fus"][mid] + wu * bd["zu_fus"][mid]
        for mid in bd["mol_ids"]
    }


def composite_3bench(evs: dict[str, dict[str, Any]], view: str = "ppm10") -> float:
    return (
        0.50 * evs["val_enveda_np"][view]["mrr25"]
        + 0.35 * evs["val_fold0_np"][view]["mrr25"]
        + 0.15 * evs["val_fold0_timstof"][view]["mrr25"]
    )


def eval_logit_level_3fam(
    all_data: dict[str, dict[str, Any]],
    spec_dir: str,
    dreams_dir: str,
    ultrams_dir: str,
    val_cache: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    unpacker = GPUFPUnpacker().to(device)
    cand_fp_packed = val_cache["fp_packed"]
    ik_to_row = val_cache["ik_to_row"]

    # Clean simplex weights for 3-family raw logit averaging (Spec2FP, DreaMS, UltraMS)
    logit_weights = [
        (1.0, 0.0, 0.0),
        (0.0, 0.0, 1.0),
        (0.60, 0.0, 0.40),
        (0.50, 0.0, 0.50),
        (0.50, 0.10, 0.40),
        (0.45, 0.15, 0.40),
        (0.40, 0.10, 0.50),
        (0.55, 0.15, 0.30),
        (0.35, 0.15, 0.50),
    ]
    out: dict[str, Any] = {}
    for bname in VAL_BENCHMARKS:
        bd = all_data[bname]
        by_mol, mol_ids = bd["by_mol"], bd["mol_ids"]

        s_npz = np.load(os.path.join(spec_dir, f"oof_preds_{bname}.npz"), allow_pickle=True)
        d_npz = np.load(os.path.join(dreams_dir, f"oof_preds_{bname}.npz"), allow_pickle=True)
        u_npz = np.load(os.path.join(ultrams_dir, f"oof_preds_{bname}.npz"), allow_pickle=True)

        s_idx = {str(m): i for i, m in enumerate(s_npz["molecule_ids"])}
        d_idx = {str(m): i for i, m in enumerate(d_npz["molecule_ids"])}
        u_idx = {str(m): i for i, m in enumerate(u_npz["molecule_ids"])}
        s_l = s_npz["fp_logits"].astype(np.float32)
        d_l = d_npz["fp_logits"].astype(np.float32)
        u_l = u_npz["fp_logits"].astype(np.float32)

        sweep = []
        best_mrr = -1.0
        best_entry = None
        for ws, wd, wu in logit_weights:
            smap_ll = {}
            for mid in mol_ids:
                c_iks = by_mol[(mid,)]["canon_ik14"].to_list()
                row_ids = np.array([ik_to_row[k] for k in c_iks], dtype=np.int64)
                c_fp_t = unpacker(torch.from_numpy(cand_fp_packed[row_ids]).to(device))
                comb_l = torch.from_numpy(
                    ws * s_l[s_idx[mid]] + wd * d_l[d_idx[mid]] + wu * u_l[u_idx[mid]]
                ).to(device)
                lp = F.logsigmoid(comb_l)
                l1 = F.logsigmoid(-comb_l)
                smap_ll[mid] = (c_fp_t @ (lp - l1) + l1.sum()).cpu().numpy().astype(np.float64)

            smap_comb = {
                mid: 0.45 * _zscore_np(smap_ll[mid])
                + 0.25 * bd["zs_cos"][mid]
                + 0.10 * bd["zd_cos"][mid]
                + 0.20 * bd["zu_cos"][mid]
                for mid in mol_ids
            }
            ev_ll = eval_score_map_all_views(bname, bd, smap_ll)
            ev_cb = eval_score_map_all_views(bname, bd, smap_comb)
            row = {
                "weights_s_d_u": [ws, wd, wu],
                "ll_only_ppm10": ev_ll["ppm10"]["mrr25"],
                "ll_only_sf_all": ev_ll["same_formula_all"]["mrr25"],
                "ll_plus_cos_ppm10": ev_cb["ppm10"]["mrr25"],
                "ll_plus_cos_sf_all": ev_cb["same_formula_all"]["mrr25"],
            }
            sweep.append(row)
            if ev_cb["ppm10"]["mrr25"] > best_mrr:
                best_mrr = ev_cb["ppm10"]["mrr25"]
                best_entry = {"weights_s_d_u": [ws, wd, wu], "ll_only": ev_ll, "ll_plus_cos": ev_cb}

        out[bname] = {"best": best_entry, "sweep": sweep}
    return out


@torch.no_grad()
def benchmark_ultrams_latency(ultrams_dir: str, device: torch.device) -> dict[str, Any]:
    fp16_path = os.path.join(ultrams_dir, "best_ema_fp16.pt")
    ck = torch.load(fp16_path, map_location="cpu", weights_only=True)
    cfg = ck["config"]

    adduct_mult, adduct_off, adduct_chg, adduct_vocab_size = build_adduct_tables(PACKED_DIR)
    model = UltraMSFPPro(
        adduct_vocab_size=adduct_vocab_size,
        adduct_mult=adduct_mult,
        adduct_off=adduct_off,
        adduct_chg=adduct_chg,
        d_head=cfg["d_head"],
        n_mol_heads=cfg["n_mol_heads"],
        d_mol_ff=cfg["d_mol_ff"],
        n_mol_layers=cfg["n_mol_layers"],
        mol_enc_hidden=cfg["mol_enc_hidden"],
        max_peaks=cfg["max_peaks"],
        dropout=0.0,
        backbone_dropout=0.0,
        use_grad_checkpoint=False,
        eval_spec_chunk=cfg.get("eval_spec_chunk", 256),
    )
    model.load_state_dict(ck["state_dict"], strict=True)
    model.to(device).eval()

    test_batch, test_meta = load_eval_split_tensors("test", device=device, apply_timstof_pos_efix=True)
    n_test_mols = len(test_meta["molecule_ids"])
    n_test_specs = int(test_batch["peak_mz"].shape[0])

    results_by_dtype: dict[str, Any] = {}
    for dtype_name, dt in [("fp16", torch.float16), ("bf16", torch.bfloat16)]:
        torch.cuda.reset_peak_memory_stats(device)
        for _ in range(3):
            with torch.amp.autocast("cuda", dtype=dt):
                fp_l, q_s, _ = model.forward_spectra_to_mol(test_batch)
        torch.cuda.synchronize(device)

        times_ms = []
        for _ in range(10):
            t0 = time.perf_counter()
            with torch.amp.autocast("cuda", dtype=dt):
                fp_l, q_s, _ = model.forward_spectra_to_mol(test_batch)
            torch.cuda.synchronize(device)
            times_ms.append((time.perf_counter() - t0) * 1000.0)

        peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024**2)

        n_unique_cands = 100_000
        dummy_fp_packed = torch.randint(0, 255, (n_unique_cands, FP_PACKED_BYTES), dtype=torch.uint8, device=device)
        dummy_mass = torch.rand(n_unique_cands, dtype=torch.float32, device=device) * 800 + 150
        dummy_form = torch.rand(n_unique_cands, FORMULA_DIM, dtype=torch.float32, device=device)
        unpacker = GPUFPUnpacker().to(device)

        t0 = time.perf_counter()
        embs = []
        for i0 in range(0, n_unique_cands, 2048):
            i1 = min(n_unique_cands, i0 + 2048)
            fp_b = unpacker(dummy_fp_packed[i0:i1])
            with torch.amp.autocast("cuda", dtype=dt):
                e_b = model.encode_molecules(fp_b, dummy_mass[i0:i1], dummy_form[i0:i1])
            embs.append(e_b)
        torch.cuda.synchronize(device)
        mol_enc_100k_ms = (time.perf_counter() - t0) * 1000.0

        ll_w = (F.logsigmoid(fp_l.float()) - F.logsigmoid(-fp_l.float())).to(dt)
        q_dt = q_s.to(dt)
        sample_fp = unpacker(dummy_fp_packed[:5000]).to(dt)
        sample_emb = torch.cat(embs[:3], dim=0)[:5000].to(dt)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for mi in range(n_test_mols):
            _ = sample_fp @ ll_w[mi]
            _ = sample_emb @ q_dt[mi]
        torch.cuda.synchronize(device)
        cand_score_400x5k_ms = (time.perf_counter() - t0) * 1000.0

        med_spec_ms = float(np.median(times_ms))
        results_by_dtype[dtype_name] = {
            "spec_encode_400mols_median_ms": round(med_spec_ms, 2),
            "spec_encode_400mols_mean_ms": round(float(np.mean(times_ms)), 2),
            "spec_encode_per_spec_ms": round(med_spec_ms / max(n_test_specs, 1), 4),
            "mol_encode_100k_cands_ms": round(mol_enc_100k_ms, 2),
            "cand_score_400x5000_ms": round(cand_score_400x5k_ms, 2),
            "peak_vram_mb": round(peak_vram_mb, 1),
        }

    rtx_fp16 = results_by_dtype["fp16"]
    t4_spec_low = (rtx_fp16["spec_encode_400mols_median_ms"] * 6.5) / 1000.0
    t4_spec_high = (rtx_fp16["spec_encode_400mols_median_ms"] * 10.0) / 1000.0
    tot_rtx = rtx_fp16["spec_encode_400mols_median_ms"] + rtx_fp16["mol_encode_100k_cands_ms"] + rtx_fp16["cand_score_400x5000_ms"]

    return {
        "device": torch.cuda.get_device_name(device),
        "n_test_mols": n_test_mols,
        "n_test_specs": n_test_specs,
        "fp16_ckpt_path": fp16_path,
        "fp16_ckpt_mb": round(os.path.getsize(fp16_path) / 1e6, 2),
        "rtx5090": results_by_dtype,
        "kaggle_t4_estimate": {
            "scaling_factor_range": "6.5x-10.0x vs RTX 5090 FP16",
            "spec_encode_400mols_s": [round(t4_spec_low, 2), round(t4_spec_high, 2)],
            "end_to_end_400mols_100k_cands_s": [round(tot_rtx * 6.5 / 1000.0, 2), round(tot_rtx * 10.0 / 1000.0, 2)],
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec2fp-dir", type=str, default=SPEC2FP_DIR)
    ap.add_argument("--dreams-dir", type=str, default=DREAMS_DIR)
    ap.add_argument("--ultrams-dir", type=str, default=ULTRAMS_DIR)
    ap.add_argument("--out-json", type=str, default="")
    args = ap.parse_args()
    out_json = args.out_json or os.path.join(args.ultrams_dir, "ensemble_3fam_report.json")

    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    print("=== Loading aligned OOF candidate scores (Spec2FP + DreaMS-v2 + UltraMS) ===", flush=True)
    all_data = {b: load_aligned_bench_data(b, args.spec2fp_dir, args.dreams_dir, args.ultrams_dir) for b in VAL_BENCHMARKS}

    # 1. Standalone metrics (with RDKit verification on FUSED, LL, COS for all 3 models!)
    print("=== Evaluating Standalone Models (Official RDKit 2026.03.3) ===", flush=True)
    canon_cache: dict[str, Any] = {}
    standalone: dict[str, Any] = {}
    for b in VAL_BENCHMARKS:
        bd = all_data[b]
        standalone[b] = {}
        for fam, pref in [("spec2fp", "s"), ("dreams_v2", "d"), ("ultrams", "u")]:
            for head in ["ll", "cos", "fus"]:
                standalone[b][f"{fam}_{head}"] = eval_score_map_all_views(
                    b, bd, bd[f"{pref}_{head}"], verify_rdkit=True, canon_cache=canon_cache
                )

    fast_by_b = {b: _prepare_fast_arrays(all_data[b]["by_mol"], all_data[b]["mol_ids"], all_data[b]) for b in VAL_BENCHMARKS}

    # 2. 2-Family Baseline (Spec2FP + DreaMS-v2) 4-comp grid search (for apples-to-apples ceiling)
    print("=== Sweeping 2-Family Baseline (Spec2FP + DreaMS-v2) ===", flush=True)
    best_2fam_ppm = (-1.0, None)
    best_2fam_sf = (-1.0, None)
    steps_2 = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6]
    for w_sll in steps_2:
        for w_scos in steps_2:
            if w_sll + w_scos > 1.0001:
                continue
            for w_dll in [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]:
                w_dcos = round(1.0 - w_sll - w_scos - w_dll, 4)
                if w_dcos < -1e-6 or w_dcos > 0.6001:
                    continue
                w = (w_sll, w_scos, w_dll, max(0.0, w_dcos), 0.0, 0.0)
                wv = np.array(w, dtype=np.float64)
                ps = {b: fast_mrr25_pair(fast_by_b[b], wv, use_fus=False) for b in VAL_BENCHMARKS}
                cp = 0.50 * ps["val_enveda_np"][0] + 0.35 * ps["val_fold0_np"][0] + 0.15 * ps["val_fold0_timstof"][0]
                cs = 0.50 * ps["val_enveda_np"][1] + 0.35 * ps["val_fold0_np"][1] + 0.15 * ps["val_fold0_timstof"][1]
                if cp > best_2fam_ppm[0]:
                    best_2fam_ppm = (cp, w)
                if cs > best_2fam_sf[0]:
                    best_2fam_sf = (cs, w)

    # 3. 3-Family Fused Blend (ws, wd, wu)
    print("=== Sweeping 3-Family Fused Blend (w_spec, w_dreams, w_ultrams) ===", flush=True)
    best_3fus_ppm = (-1.0, None)
    best_3fus_sf = (-1.0, None)
    for ws in np.linspace(0.0, 1.0, 21):
        for wu in np.linspace(0.0, 1.0 - ws, 21):
            wd = round(1.0 - ws - wu, 4)
            if wd < -1e-5:
                continue
            w3 = (round(float(ws), 2), max(0.0, round(float(wd), 2)), round(float(wu), 2))
            if abs(sum(w3) - 1.0) > 1e-3:
                continue
            wv = np.array(w3, dtype=np.float64)
            ps = {b: fast_mrr25_pair(fast_by_b[b], wv, use_fus=True) for b in VAL_BENCHMARKS}
            cp = 0.50 * ps["val_enveda_np"][0] + 0.35 * ps["val_fold0_np"][0] + 0.15 * ps["val_fold0_timstof"][0]
            cs = 0.50 * ps["val_enveda_np"][1] + 0.35 * ps["val_fold0_np"][1] + 0.15 * ps["val_fold0_timstof"][1]
            if cp > best_3fus_ppm[0]:
                best_3fus_ppm = (cp, w3)
            if cs > best_3fus_sf[0]:
                best_3fus_sf = (cs, w3)

    # 4. 3-Family 6-Component Global Blend (w_sll, w_scos, w_dll, w_dcos, w_ull, w_ucos)
    print("=== Sweeping 3-Family 6-Component Global Blend (single shared weight vector) ===", flush=True)
    g_sll = [0.0, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35]
    g_scos = [0.1, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45]
    g_dll = [0.0, 0.05, 0.1]
    g_dcos = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25]
    g_ull = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25]

    best_3fam_6c_ppm = (-1.0, None)
    best_3fam_6c_sf = (-1.0, None)
    best_per_bench_ppm: dict[str, tuple[float, Any]] = {b: (-1.0, None) for b in VAL_BENCHMARKS}
    best_per_bench_sf: dict[str, tuple[float, Any]] = {b: (-1.0, None) for b in VAL_BENCHMARKS}

    for w_sll in g_sll:
        for w_scos in g_scos:
            if w_sll + w_scos > 0.8501:
                continue
            for w_dll in g_dll:
                for w_dcos in g_dcos:
                    if w_sll + w_scos + w_dll + w_dcos > 0.9501:
                        continue
                    for w_ull in g_ull:
                        w_ucos = round(1.0 - (w_sll + w_scos + w_dll + w_dcos + w_ull), 4)
                        if w_ucos < -1e-6 or w_ucos > 0.5501:
                            continue
                        w = (w_sll, w_scos, w_dll, w_dcos, w_ull, max(0.0, w_ucos))
                        wv = np.array(w, dtype=np.float64)
                        ps = {b: fast_mrr25_pair(fast_by_b[b], wv, use_fus=False) for b in VAL_BENCHMARKS}
                        cp = 0.50 * ps["val_enveda_np"][0] + 0.35 * ps["val_fold0_np"][0] + 0.15 * ps["val_fold0_timstof"][0]
                        cs = 0.50 * ps["val_enveda_np"][1] + 0.35 * ps["val_fold0_np"][1] + 0.15 * ps["val_fold0_timstof"][1]
                        if cp > best_3fam_6c_ppm[0]:
                            best_3fam_6c_ppm = (cp, w)
                        if cs > best_3fam_6c_sf[0]:
                            best_3fam_6c_sf = (cs, w)
                        for b in VAL_BENCHMARKS:
                            if ps[b][0] > best_per_bench_ppm[b][0]:
                                best_per_bench_ppm[b] = (ps[b][0], w)
                            if ps[b][1] > best_per_bench_sf[b][0]:
                                best_per_bench_sf[b] = (ps[b][1], w)

    # 5. Official RDKit 2026.03.3 Verification on all key ensembles!
    print("=== Running Official RDKit 2026.03.3 Verification on Ensembles ===", flush=True)
    verified_ens: dict[str, Any] = {}
    for b in VAL_BENCHMARKS:
        bd = all_data[b]
        verified_ens[b] = {
            "ens_2fam_4comp_ppm_opt": eval_score_map_all_views(
                b, bd, blend_6comp(bd, best_2fam_ppm[1]), verify_rdkit=True, canon_cache=canon_cache
            ),
            "ens_3fam_fused_ppm_opt": eval_score_map_all_views(
                b, bd, blend_3fus(bd, best_3fus_ppm[1]), verify_rdkit=True, canon_cache=canon_cache
            ),
            "ens_3fam_6comp_global_ppm_opt": eval_score_map_all_views(
                b, bd, blend_6comp(bd, best_3fam_6c_ppm[1]), verify_rdkit=True, canon_cache=canon_cache
            ),
            "ens_3fam_6comp_global_sf_opt": eval_score_map_all_views(
                b, bd, blend_6comp(bd, best_3fam_6c_sf[1]), verify_rdkit=True, canon_cache=canon_cache
            ),
            "ens_3fam_per_bench_ppm_opt": eval_score_map_all_views(
                b, bd, blend_6comp(bd, best_per_bench_ppm[b][1]), verify_rdkit=True, canon_cache=canon_cache
            ),
        }

    # 6. Raw FP-Logit 3-Family Ensembling
    print("=== Evaluating 3-Family Raw FP-Logit Ensembling ===", flush=True)
    val_cache = load_or_build_val_candidate_fp_cache()
    logit_3fam = eval_logit_level_3fam(all_data, args.spec2fp_dir, args.dreams_dir, args.ultrams_dir, val_cache, device)

    # 7. Single-GPU RTX 5090 & Kaggle T4 Latency Benchmark
    print("=== Benchmarking UltraMS-FP-Pro Single-GPU Latency (400 test mols) ===", flush=True)
    latency_info = benchmark_ultrams_latency(args.ultrams_dir, device)

    report = {
        "dirs": {"spec2fp": args.spec2fp_dir, "dreams_v2": args.dreams_dir, "ultrams": args.ultrams_dir},
        "standalone": standalone,
        "best_2fam_4comp_ppm10": {"weights_6c": list(best_2fam_ppm[1]), "composite_ppm10": round(best_2fam_ppm[0], 4)},
        "best_3fam_fused_ppm10": {"weights_s_d_u": list(best_3fus_ppm[1]), "composite_ppm10": round(best_3fus_ppm[0], 4)},
        "best_3fam_6comp_global_ppm10": {
            "weights_sll_scos_dll_dcos_ull_ucos": list(best_3fam_6c_ppm[1]),
            "composite_ppm10": round(best_3fam_6c_ppm[0], 4),
        },
        "best_3fam_6comp_global_sf_all": {
            "weights_sll_scos_dll_dcos_ull_ucos": list(best_3fam_6c_sf[1]),
            "composite_sf_all": round(best_3fam_6c_sf[0], 4),
        },
        "best_per_bench_3fam_weights": {
            b: {"ppm10": list(best_per_bench_ppm[b][1]), "sf_all": list(best_per_bench_sf[b][1])}
            for b in VAL_BENCHMARKS
        },
        "verified_ensembles_rdkit": verified_ens,
        "logit_level_3fam": logit_3fam,
        "latency_benchmark": latency_info,
        "elapsed_s": round(time.time() - t0, 2),
    }

    with open(out_json, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n=== SAVED {out_json} in {time.time() - t0:.1f}s ===", flush=True)
    print(f"2-Fam 4-Comp Global Weights (sll,scos,dll,dcos): {best_2fam_ppm[1][:4]} | comp={best_2fam_ppm[0]:.4f}")
    print(f"3-Fam Fused  Global Weights (s, d, u):           {best_3fus_ppm[1]} | comp={best_3fus_ppm[0]:.4f}")
    print(f"3-Fam 6-Comp Global Weights (ppm10):             {best_3fam_6c_ppm[1]} | comp={best_3fam_6c_ppm[0]:.4f}")
    print(f"3-Fam 6-Comp Global Weights (sf_all):            {best_3fam_6c_sf[1]} | comp={best_3fam_6c_sf[0]:.4f}")

    print("\n--- STANDALONE HEAD-TO-HEAD (Official RDKit 2026.03.3 ±10ppm / SameForm-All) ---")
    for b in VAL_BENCHMARKS:
        st = standalone[b]
        print(f"  {b}:")
        for fam in ["spec2fp", "dreams_v2", "ultrams"]:
            f_p = st[f"{fam}_fus"]["ppm10_rdkit_official"]
            l_p = st[f"{fam}_ll"]["ppm10_rdkit_official"]["mrr25"]
            c_p = st[f"{fam}_cos"]["ppm10_rdkit_official"]["mrr25"]
            f_sf = st[f"{fam}_fus"]["same_formula_all"]["mrr25"]
            c_sf = st[f"{fam}_cos"]["same_formula_all"]["mrr25"]
            ms = " ".join(f"{m}={f_p['modes'][m]['mrr25']:.4f}" for m in ["pos_only", "neg_only", "dual_mode"] if m in f_p["modes"])
            print(
                f"    {fam:10s} | ±10ppm FUS={f_p['mrr25']:.4f} (LL={l_p:.4f} COS={c_p:.4f}) | "
                f"SF_All FUS={f_sf:.4f} (COS={c_sf:.4f}) | {ms}"
            )

    print("\n--- 2-FAMILY vs 3-FAMILY ENSEMBLE (Official RDKit 2026.03.3 ±10ppm / SameForm-All) ---")
    for b in VAL_BENCHMARKS:
        ve = verified_ens[b]
        e2 = ve["ens_2fam_4comp_ppm_opt"]
        e3f = ve["ens_3fam_fused_ppm_opt"]
        e3g = ve["ens_3fam_6comp_global_ppm_opt"]
        e3s = ve["ens_3fam_6comp_global_sf_opt"]
        e3p = ve["ens_3fam_per_bench_ppm_opt"]
        print(
            f"  {b:18s} | 2Fam={e2['ppm10_rdkit_official']['mrr25']:.4f}/{e2['same_formula_all']['mrr25']:.4f} | "
            f"3FamFused={e3f['ppm10_rdkit_official']['mrr25']:.4f}/{e3f['same_formula_all']['mrr25']:.4f} | "
            f"3Fam6C_Glob={e3g['ppm10_rdkit_official']['mrr25']:.4f}/{e3g['same_formula_all']['mrr25']:.4f} | "
            f"3Fam6C_SF={e3s['ppm10_rdkit_official']['mrr25']:.4f}/{e3s['same_formula_all']['mrr25']:.4f} | "
            f"3FamPerBench={e3p['ppm10_rdkit_official']['mrr25']:.4f}/{e3p['same_formula_all']['mrr25']:.4f}"
        )


if __name__ == "__main__":
    main()
