#!/usr/bin/env python3
"""Evaluate 2-Family Spectral-Encoder Ensemble (Spec2FP-Pro Fold 0 + DreaMS-FP-Pro Fold 0)
and benchmark single-GPU test inference latency (RTX 5090 + Kaggle T4 estimate).

Saves complete analysis to:
  /workspace/casmi26/checkpoints/dreams_fp_pro/fold0/ensemble_vs_spec2fp.json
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
    FORMULA_DIM,
    FP_PACKED_BYTES,
    PACKED_DIR,
    VAL_BENCHMARKS,
    GPUFPUnpacker,
    PackedDataStore,
    _zscore_np,
    build_adduct_tables,
    load_eval_split_tensors,
    load_or_build_val_candidate_fp_cache,
)
from train_dreams_fp import DreaMSFPPro

SPEC2FP_DIR = "/workspace/casmi26/checkpoints/spec2fp_pro/fold0"
DREAMS_DIR = "/workspace/casmi26/checkpoints/dreams_fp_pro/fold0"
OUT_JSON = os.path.join(DREAMS_DIR, "ensemble_vs_spec2fp.json")


def compute_pool_metrics(
    by_mol: dict[Any, pl.DataFrame],
    mol_ids: list[str],
    scores_map: dict[str, np.ndarray],
    *,
    same_formula_only: bool = False,
    min_cands: int = 1,
    max_rank: int = 25,
) -> dict[str, Any]:
    """Fast exact MRR@25 / Hit@1 / Hit@5 / Hit@25 on ±10ppm or same-formula candidate pools."""
    rrs: list[float] = []
    h1s: list[float] = []
    h5s: list[float] = []
    h25s: list[float] = []
    n_cands_list: list[int] = []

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
            n_c = int(sf_mask.sum())
        else:
            if len(mdf) < min_cands:
                continue
            sc_use = np.asarray(sc, dtype=np.float64)
            n_c = len(mdf)

        n_cands_list.append(n_c)
        if not np.any(is_true):
            rrs.append(0.0)
            h1s.append(0.0)
            h5s.append(0.0)
            h25s.append(0.0)
            continue

        sc_use = np.where(np.isfinite(sc_use), sc_use, -1e30)
        true_idx = int(np.where(is_true)[0][0])
        true_sc = sc_use[true_idx]
        # Conservative tie-break matching train_dreams_fp._compute_strict_isomer_mrr
        rank = 1 + int(np.sum(sc_use > true_sc)) + int(np.sum((sc_use == true_sc) & (~is_true)))
        rrs.append(1.0 / rank if rank <= max_rank else 0.0)
        h1s.append(1.0 if rank == 1 else 0.0)
        h5s.append(1.0 if rank <= 5 else 0.0)
        h25s.append(1.0 if rank <= 25 else 0.0)

    return {
        "n_mols": len(rrs),
        "avg_cands": round(float(np.mean(n_cands_list)) if n_cands_list else 0.0, 1),
        "mrr25": round(float(np.mean(rrs)) if rrs else 0.0, 4),
        "hit1": round(float(np.mean(h1s)) if h1s else 0.0, 4),
        "hit5": round(float(np.mean(h5s)) if h5s else 0.0, 4),
        "hit25": round(float(np.mean(h25s)) if h25s else 0.0, 4),
    }


def load_aligned_bench_data(bname: str) -> dict[str, Any]:
    """Load val_candidates + aligned Spec2FP-Pro and DreaMS-FP-Pro OOF score arrays."""
    vc = cv_eval.load_val_candidates(bname)
    by_mol = vc.partition_by("molecule_id", as_dict=True, maintain_order=True)
    mol_ids = [k[0] for k in by_mol.keys()]

    s_df = pl.read_parquet(os.path.join(SPEC2FP_DIR, f"oof_cand_scores_{bname}.parquet"))
    d_df = pl.read_parquet(os.path.join(DREAMS_DIR, f"oof_cand_scores_{bname}.parquet"))

    s_by = s_df.partition_by("molecule_id", as_dict=True, maintain_order=True)
    d_by = d_df.partition_by("molecule_id", as_dict=True, maintain_order=True)

    spec_ll, spec_cos, spec_fused = {}, {}, {}
    dreams_ll, dreams_cos, dreams_fused = {}, {}, {}
    z_spec_ll, z_spec_cos, z_spec_fused = {}, {}, {}
    z_dreams_ll, z_dreams_cos, z_dreams_fused = {}, {}, {}

    for mid in mol_ids:
        mdf = by_mol[(mid,)]
        c_iks = mdf["canon_ik14"].to_list()
        sm = s_by[(mid,)]
        dm = d_by[(mid,)]
        assert sm["canon_ik14"].to_list() == c_iks, f"Spec2FP ik14 mismatch on {bname}/{mid}"
        assert dm["canon_ik14"].to_list() == c_iks, f"DreaMS ik14 mismatch on {bname}/{mid}"

        sll = sm["score_ll"].to_numpy().astype(np.float64)
        scos = sm["score_cos"].to_numpy().astype(np.float64)
        sfus = sm["score_fused"].to_numpy().astype(np.float64)

        dll = dm["score_ll"].to_numpy().astype(np.float64)
        dcos = dm["score_cos"].to_numpy().astype(np.float64)
        dfus = dm["score_fused"].to_numpy().astype(np.float64)

        spec_ll[mid] = sll
        spec_cos[mid] = scos
        spec_fused[mid] = sfus
        dreams_ll[mid] = dll
        dreams_cos[mid] = dcos
        dreams_fused[mid] = dfus

        z_spec_ll[mid] = _zscore_np(sll)
        z_spec_cos[mid] = _zscore_np(scos)
        z_spec_fused[mid] = _zscore_np(sfus)
        z_dreams_ll[mid] = _zscore_np(dll)
        z_dreams_cos[mid] = _zscore_np(dcos)
        z_dreams_fused[mid] = _zscore_np(dfus)

    return {
        "by_mol": by_mol,
        "mol_ids": mol_ids,
        "spec_ll": spec_ll,
        "spec_cos": spec_cos,
        "spec_fused": spec_fused,
        "dreams_ll": dreams_ll,
        "dreams_cos": dreams_cos,
        "dreams_fused": dreams_fused,
        "z_spec_ll": z_spec_ll,
        "z_spec_cos": z_spec_cos,
        "z_spec_fused": z_spec_fused,
        "z_dreams_ll": z_dreams_ll,
        "z_dreams_cos": z_dreams_cos,
        "z_dreams_fused": z_dreams_fused,
    }


def eval_score_map_all_views(
    bname: str,
    bdata: dict[str, Any],
    smap: dict[str, np.ndarray],
    verify_rdkit: bool = False,
    canon_cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    by_mol = bdata["by_mol"]
    mol_ids = bdata["mol_ids"]
    res = {
        "ppm10": compute_pool_metrics(by_mol, mol_ids, smap, same_formula_only=False, min_cands=1),
        "same_formula_all": compute_pool_metrics(by_mol, mol_ids, smap, same_formula_only=True, min_cands=1),
        "same_formula_strict_iso": compute_pool_metrics(by_mol, mol_ids, smap, same_formula_only=True, min_cands=2),
    }
    if verify_rdkit:
        ev = cv_eval.evaluate_reranker_scores(bname, smap, max_rank=25, verify_with_rdkit=True, canon_cache=canon_cache)
        modes = ev.get("strata", {}).get("mode", {})
        res["ppm10_rdkit_official"] = {
            "mrr25": round(ev["mrr_at_25"], 4),
            "hit1": round(ev["hit_at_1"], 4),
            "hit5": round(ev["hit_at_5"], 4),
            "hit25": round(ev["hit_at_25"], 4),
            "modes": {
                m: {"n": int(modes[m]["n"]), "mrr25": round(modes[m]["mrr_at_25"], 4), "hit1": round(modes[m]["hit_at_1"], 4)}
                for m in ["pos_only", "neg_only", "dual_mode"]
                if m in modes
            },
        }
    return res


def blend_4comp(bdata: dict[str, Any], w: tuple[float, float, float, float]) -> dict[str, np.ndarray]:
    w_sll, w_scos, w_dll, w_dcos = w
    out = {}
    for mid in bdata["mol_ids"]:
        out[mid] = (
            w_sll * bdata["z_spec_ll"][mid]
            + w_scos * bdata["z_spec_cos"][mid]
            + w_dll * bdata["z_dreams_ll"][mid]
            + w_dcos * bdata["z_dreams_cos"][mid]
        )
    return out


def blend_2comp(
    m1: dict[str, np.ndarray], m2: dict[str, np.ndarray], mol_ids: list[str], w1: float
) -> dict[str, np.ndarray]:
    w2 = 1.0 - w1
    return {mid: w1 * m1[mid] + w2 * m2[mid] for mid in mol_ids}


def eval_logit_level_blend(
    all_data: dict[str, dict[str, Any]],
    val_cache: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate averaging raw FP logits (Spec2FP + DreaMS) before computing Bernoulli LL + cosine fusion."""
    unpacker = GPUFPUnpacker().to(device)
    cand_fp_packed = val_cache["fp_packed"]
    ik_to_row = val_cache["ik_to_row"]

    out: dict[str, Any] = {}
    for bname in VAL_BENCHMARKS:
        bdata = all_data[bname]
        by_mol = bdata["by_mol"]
        mol_ids = bdata["mol_ids"]

        s_npz = np.load(os.path.join(SPEC2FP_DIR, f"oof_preds_{bname}.npz"), allow_pickle=True)
        d_npz = np.load(os.path.join(DREAMS_DIR, f"oof_preds_{bname}.npz"), allow_pickle=True)
        s_mids = list(s_npz["molecule_ids"])
        d_mids = list(d_npz["molecule_ids"])
        s_idx = {str(m): i for i, m in enumerate(s_mids)}
        d_idx = {str(m): i for i, m in enumerate(d_mids)}
        s_logits = s_npz["fp_logits"].astype(np.float32)
        d_logits = d_npz["fp_logits"].astype(np.float32)

        best_alpha = None
        best_res = None
        best_mrr = -1.0
        sweep = []

        for alpha in [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 1.0]:
            smap_ll = {}
            for mid in mol_ids:
                mdf = by_mol[(mid,)]
                c_iks = mdf["canon_ik14"].to_list()
                row_ids = np.array([ik_to_row[k] for k in c_iks], dtype=np.int64)
                c_fp_t = unpacker(torch.from_numpy(cand_fp_packed[row_ids]).to(device))

                comb_l = torch.from_numpy(
                    alpha * s_logits[s_idx[mid]] + (1.0 - alpha) * d_logits[d_idx[mid]]
                ).to(device)
                log_p = F.logsigmoid(comb_l)
                log_1mp = F.logsigmoid(-comb_l)
                ll_w = log_p - log_1mp
                ll_c = log_1mp.sum()
                smap_ll[mid] = (c_fp_t @ ll_w + ll_c).cpu().numpy().astype(np.float64)

            # Combine averaged-logit LL with 50/50 z-scored cosine from both families
            smap_comb = {
                mid: 0.50 * _zscore_np(smap_ll[mid])
                + 0.25 * bdata["z_spec_cos"][mid]
                + 0.25 * bdata["z_dreams_cos"][mid]
                for mid in mol_ids
            }
            ev_ll = eval_score_map_all_views(bname, bdata, smap_ll, verify_rdkit=False)
            ev_cb = eval_score_map_all_views(bname, bdata, smap_comb, verify_rdkit=False)
            sweep.append({
                "alpha_spec": alpha,
                "ll_only_ppm10": ev_ll["ppm10"]["mrr25"],
                "ll_only_sf_all": ev_ll["same_formula_all"]["mrr25"],
                "ll_plus_cos_ppm10": ev_cb["ppm10"]["mrr25"],
                "ll_plus_cos_sf_all": ev_cb["same_formula_all"]["mrr25"],
            })
            if ev_cb["ppm10"]["mrr25"] > best_mrr:
                best_mrr = ev_cb["ppm10"]["mrr25"]
                best_alpha = alpha
                best_res = {"ll_only": ev_ll, "ll_plus_cos": ev_cb}

        out[bname] = {
            "best_alpha_spec": best_alpha,
            "best_metrics": best_res,
            "sweep": sweep,
        }
    return out


@torch.no_grad()
def benchmark_single_gpu_latency(device: torch.device) -> dict[str, Any]:
    """Benchmark single-GPU RTX 5090 test inference (400 test molecules + 400x5000 candidate scoring)
    and compute realistic Kaggle T4 runtime estimate."""
    fp16_path = os.path.join(DREAMS_DIR, "best_ema_fp16.pt")
    ck = torch.load(fp16_path, map_location="cpu", weights_only=False)
    cfg = ck["config"]

    adduct_mult, adduct_off, adduct_chg, adduct_vocab_size = build_adduct_tables(PACKED_DIR)
    model = DreaMSFPPro(
        adduct_vocab_size=adduct_vocab_size,
        adduct_mult=adduct_mult,
        adduct_off=adduct_off,
        adduct_chg=adduct_chg,
        d_head=cfg["d_head"],
        n_mol_heads=cfg["n_mol_heads"],
        d_mol_ff=cfg["d_mol_ff"],
        n_mol_layers=cfg["n_mol_layers"],
        max_peaks=cfg["max_peaks"],
        dropout=0.0,
        backbone_dropout=0.0,
        use_grad_checkpoint=False,
        eval_spec_chunk=cfg.get("eval_spec_chunk", 512),
    )
    # Cast fp16 state_dict back cleanly into model (keeping fourier_enc in fp32)
    sd = {k: v.float() for k, v in ck["state_dict"].items()}
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()

    test_batch, test_meta = load_eval_split_tensors("test", device=device, apply_timstof_pos_efix=True)
    n_test_mols = len(test_meta["molecule_ids"])
    n_test_specs = int(test_batch["peak_mz"].shape[0])

    # Benchmark in both FP16 (matches Kaggle T4 natively!) and BF16 (RTX 5090)
    results_by_dtype: dict[str, Any] = {}
    for dtype_name, dt in [("fp16", torch.float16), ("bf16", torch.bfloat16)]:
        torch.cuda.reset_peak_memory_stats(device)
        # Warmup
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

        # Also benchmark molecule encoder + scoring 5,000 candidates per molecule (400 x 5000 = 2M pairs; ~100k unique cands)
        n_unique_cands = 100_000
        dummy_fp_packed = torch.randint(0, 255, (n_unique_cands, FP_PACKED_BYTES), dtype=torch.uint8, device=device)
        dummy_mass = torch.rand(n_unique_cands, dtype=torch.float32, device=device) * 800 + 150
        dummy_form = torch.rand(n_unique_cands, FORMULA_DIM, dtype=torch.float32, device=device)
        unpacker = GPUFPUnpacker().to(device)

        t0 = time.perf_counter()
        embs = []
        bs = 2048
        for i0 in range(0, n_unique_cands, bs):
            i1 = min(n_unique_cands, i0 + bs)
            fp_b = unpacker(dummy_fp_packed[i0:i1])
            with torch.amp.autocast("cuda", dtype=dt):
                e_b = model.encode_molecules(fp_b, dummy_mass[i0:i1], dummy_form[i0:i1])
            embs.append(e_b)
        torch.cuda.synchronize(device)
        mol_enc_100k_ms = (time.perf_counter() - t0) * 1000.0

        # Score 400 mols x 5,000 cands (dense FP LL + cosine matmul)
        ll_w = (F.logsigmoid(fp_l.float()) - F.logsigmoid(-fp_l.float())).to(dt)
        q_dt = q_s.to(dt)
        sample_fp = unpacker(dummy_fp_packed[:5000]).to(dt)
        sample_emb = embs[0][:5000].to(dt) if len(embs[0]) >= 5000 else torch.cat(embs[:3], dim=0)[:5000].to(dt)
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

    # Estimate Kaggle T4 (Turing, 65 TFLOPS FP16, 320 GB/s) vs RTX 5090 (Blackwell, ~419 TFLOPS FP16, 1792 GB/s)
    # Conservative 6.5x-8.0x slowdown factor on T4 FP16 relative to RTX 5090 FP16!
    rtx_fp16 = results_by_dtype["fp16"]
    t4_spec_s_low = (rtx_fp16["spec_encode_400mols_median_ms"] * 6.5) / 1000.0
    t4_spec_s_high = (rtx_fp16["spec_encode_400mols_median_ms"] * 10.0) / 1000.0
    t4_total_100k_s_low = (
        (rtx_fp16["spec_encode_400mols_median_ms"] + rtx_fp16["mol_encode_100k_cands_ms"] + rtx_fp16["cand_score_400x5000_ms"])
        * 6.5
        / 1000.0
    )
    t4_total_100k_s_high = (
        (rtx_fp16["spec_encode_400mols_median_ms"] + rtx_fp16["mol_encode_100k_cands_ms"] + rtx_fp16["cand_score_400x5000_ms"])
        * 10.0
        / 1000.0
    )

    return {
        "device": torch.cuda.get_device_name(device),
        "n_test_mols": n_test_mols,
        "n_test_specs": n_test_specs,
        "fp16_ckpt_path": fp16_path,
        "fp16_ckpt_mb": round(os.path.getsize(fp16_path) / 1e6, 2),
        "rtx5090": results_by_dtype,
        "kaggle_t4_estimate": {
            "scaling_factor_range": "6.5x-10.0x vs RTX 5090 FP16",
            "spec_encode_400mols_s": [round(t4_spec_s_low, 2), round(t4_spec_s_high, 2)],
            "end_to_end_400mols_100k_cands_s": [round(t4_total_100k_s_low, 2), round(t4_total_100k_s_high, 2)],
        },
    }


def main() -> None:
    global SPEC2FP_DIR, DREAMS_DIR, OUT_JSON
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec2fp-dir", type=str, default=SPEC2FP_DIR)
    ap.add_argument("--dreams-dir", type=str, default=DREAMS_DIR)
    ap.add_argument("--out-json", type=str, default="")
    args = ap.parse_args()
    SPEC2FP_DIR = args.spec2fp_dir
    DREAMS_DIR = args.dreams_dir
    OUT_JSON = args.out_json if args.out_json else os.path.join(DREAMS_DIR, "ensemble_vs_spec2fp.json")

    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    print(f"=== Loading aligned OOF candidate scores ({SPEC2FP_DIR} + {DREAMS_DIR}) ===", flush=True)
    all_data = {b: load_aligned_bench_data(b) for b in VAL_BENCHMARKS}

    standalone: dict[str, Any] = {}
    for b in VAL_BENCHMARKS:
        bd = all_data[b]
        standalone[b] = {
            "spec2fp_ll": eval_score_map_all_views(b, bd, bd["spec_ll"]),
            "spec2fp_cos": eval_score_map_all_views(b, bd, bd["spec_cos"]),
            "spec2fp_fused_65_35": eval_score_map_all_views(b, bd, bd["spec_fused"]),
            "dreams_ll": eval_score_map_all_views(b, bd, bd["dreams_ll"]),
            "dreams_cos": eval_score_map_all_views(b, bd, bd["dreams_cos"]),
            "dreams_fused_65_35": eval_score_map_all_views(b, bd, bd["dreams_fused"]),
        }
        # Also find each single model's optimal standalone (ll, cos) blend on composite / same_formula
        for prefix, zll_k, zcos_k in [
            ("spec2fp", "z_spec_ll", "z_spec_cos"),
            ("dreams", "z_dreams_ll", "z_dreams_cos"),
        ]:
            best_w = 0.5
            best_m = -1.0
            best_ev = None
            for w_ll in np.linspace(0.0, 1.0, 21):
                sm = blend_2comp(bd[zll_k], bd[zcos_k], bd["mol_ids"], float(w_ll))
                ev = eval_score_map_all_views(b, bd, sm)
                if ev["same_formula_all"]["mrr25"] > best_m:
                    best_m = ev["same_formula_all"]["mrr25"]
                    best_w = round(float(w_ll), 2)
                    best_ev = ev
            standalone[b][f"{prefix}_opt_ll_cos"] = {"w_ll": best_w, "w_cos": round(1.0 - best_w, 2), "metrics": best_ev}

    # 1. Simple 2-family blend on z(fused)
    print("\n=== Sweeping 2-Family Fused Blend: w * z(Spec2FP_fused) + (1-w) * z(DreaMS_fused) ===", flush=True)
    fused_sweep: list[dict[str, Any]] = []
    for w_spec in np.linspace(0.0, 1.0, 21):
        w_spec = round(float(w_spec), 2)
        row: dict[str, Any] = {"w_spec": w_spec, "w_dreams": round(1.0 - w_spec, 2)}
        for b in VAL_BENCHMARKS:
            bd = all_data[b]
            sm = blend_2comp(bd["z_spec_fused"], bd["z_dreams_fused"], bd["mol_ids"], w_spec)
            ev = eval_score_map_all_views(b, bd, sm)
            row[b] = {
                "ppm10_mrr25": ev["ppm10"]["mrr25"],
                "sf_all_mrr25": ev["same_formula_all"]["mrr25"],
                "sf_iso_mrr25": ev["same_formula_strict_iso"]["mrr25"],
            }
        row["composite_ppm10"] = round(
            0.50 * row["val_enveda_np"]["ppm10_mrr25"]
            + 0.35 * row["val_fold0_np"]["ppm10_mrr25"]
            + 0.15 * row["val_fold0_timstof"]["ppm10_mrr25"],
            4,
        )
        row["composite_sf_all"] = round(
            0.50 * row["val_enveda_np"]["sf_all_mrr25"]
            + 0.35 * row["val_fold0_np"]["sf_all_mrr25"]
            + 0.15 * row["val_fold0_timstof"]["sf_all_mrr25"],
            4,
        )
        fused_sweep.append(row)

    best_fused_row = max(fused_sweep, key=lambda r: r["composite_ppm10"])

    # 2. Global 4-component grid search (single shared weight vector across all 3 benchmarks!)
    print("=== Sweeping Global 4-Component Blend (w_sll, w_scos, w_dll, w_dcos) ===", flush=True)
    grid = []
    steps = [0.0, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5]
    for w_sll in steps:
        for w_scos in steps:
            for w_dll in steps:
                w_dcos = round(1.0 - w_sll - w_scos - w_dll, 4)
                if w_dcos < -1e-6 or w_dcos > 0.6001:
                    continue
                if w_dcos < 0:
                    w_dcos = 0.0
                if abs(w_sll + w_scos + w_dll + w_dcos - 1.0) > 1e-4:
                    continue
                grid.append((w_sll, w_scos, w_dll, w_dcos))

    best_global_ppm = (-1.0, None, None)
    best_global_sf = (-1.0, None, None)
    best_per_bench_ppm: dict[str, tuple[float, Any, Any]] = {b: (-1.0, None, None) for b in VAL_BENCHMARKS}
    best_per_bench_sf: dict[str, tuple[float, Any, Any]] = {b: (-1.0, None, None) for b in VAL_BENCHMARKS}

    for w in grid:
        evs = {}
        for b in VAL_BENCHMARKS:
            sm = blend_4comp(all_data[b], w)
            ev = eval_score_map_all_views(b, all_data[b], sm, verify_rdkit=False)
            evs[b] = ev
            if ev["ppm10"]["mrr25"] > best_per_bench_ppm[b][0]:
                best_per_bench_ppm[b] = (ev["ppm10"]["mrr25"], w, ev)
            if ev["same_formula_all"]["mrr25"] > best_per_bench_sf[b][0]:
                best_per_bench_sf[b] = (ev["same_formula_all"]["mrr25"], w, ev)

        comp_ppm = (
            0.50 * evs["val_enveda_np"]["ppm10"]["mrr25"]
            + 0.35 * evs["val_fold0_np"]["ppm10"]["mrr25"]
            + 0.15 * evs["val_fold0_timstof"]["ppm10"]["mrr25"]
        )
        comp_sf = (
            0.50 * evs["val_enveda_np"]["same_formula_all"]["mrr25"]
            + 0.35 * evs["val_fold0_np"]["same_formula_all"]["mrr25"]
            + 0.15 * evs["val_fold0_timstof"]["same_formula_all"]["mrr25"]
        )
        if comp_ppm > best_global_ppm[0]:
            best_global_ppm = (comp_ppm, w, evs)
        if comp_sf > best_global_sf[0]:
            best_global_sf = (comp_sf, w, evs)

    # 3. Official RDKit 2026.03.3 verification on:
    #    - Spec2FP fused alone
    #    - DreaMS fused alone
    #    - Best global 2-family fused blend
    #    - Best global 4-component blend (ppm10 optimal & sf optimal)
    print("=== Running Official RDKit 2026.03.3 Verification on Key Blends ===", flush=True)
    w_opt_ppm = best_global_ppm[1]
    w_opt_sf = best_global_sf[1]
    w_fused_opt = best_fused_row["w_spec"]

    verified: dict[str, Any] = {}
    shared_canon_cache: dict[str, Any] = {}
    for b in VAL_BENCHMARKS:
        bd = all_data[b]
        verified[b] = {
            "spec2fp_fused": eval_score_map_all_views(b, bd, bd["spec_fused"], verify_rdkit=True, canon_cache=shared_canon_cache),
            "dreams_fused": eval_score_map_all_views(b, bd, bd["dreams_fused"], verify_rdkit=True, canon_cache=shared_canon_cache),
            "blend_2fam_fused": eval_score_map_all_views(
                b, bd, blend_2comp(bd["z_spec_fused"], bd["z_dreams_fused"], bd["mol_ids"], w_fused_opt), verify_rdkit=True, canon_cache=shared_canon_cache
            ),
            "blend_4comp_global_ppm_opt": eval_score_map_all_views(
                b, bd, blend_4comp(bd, w_opt_ppm), verify_rdkit=True, canon_cache=shared_canon_cache
            ),
            "blend_4comp_global_sf_opt": eval_score_map_all_views(
                b, bd, blend_4comp(bd, w_opt_sf), verify_rdkit=True, canon_cache=shared_canon_cache
            ),
        }

    # 4. Also evaluate FP-logit-level ensembling
    print("=== Evaluating Raw FP-Logit-Level Ensembling ===", flush=True)
    val_cache = load_or_build_val_candidate_fp_cache()
    logit_blend = eval_logit_level_blend(all_data, val_cache, device=device)

    # 5. Single-GPU inference latency benchmark
    print("=== Benchmarking Single-GPU Inference Latency (400 test mols) ===", flush=True)
    latency_info = benchmark_single_gpu_latency(device=device)

    report = {
        "spec2fp_dir": SPEC2FP_DIR,
        "dreams_dir": DREAMS_DIR,
        "standalone": standalone,
        "fused_2fam_sweep": fused_sweep,
        "best_fused_2fam": best_fused_row,
        "best_global_4comp_ppm10": {
            "weights_sll_scos_dll_dcos": list(w_opt_ppm),
            "composite_ppm10": round(best_global_ppm[0], 4),
            "benchmarks": best_global_ppm[2],
        },
        "best_global_4comp_sf_all": {
            "weights_sll_scos_dll_dcos": list(w_opt_sf),
            "composite_sf_all": round(best_global_sf[0], 4),
            "benchmarks": best_global_sf[2],
        },
        "best_per_bench_4comp": {
            b: {
                "ppm10_opt": {"weights": list(best_per_bench_ppm[b][1]), "metrics": best_per_bench_ppm[b][2]},
                "sf_all_opt": {"weights": list(best_per_bench_sf[b][1]), "metrics": best_per_bench_sf[b][2]},
            }
            for b in VAL_BENCHMARKS
        },
        "verified_rdkit_comparison": verified,
        "logit_level_blend": logit_blend,
        "latency_benchmark": latency_info,
        "elapsed_s": round(time.time() - t0, 2),
    }

    with open(OUT_JSON, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n=== SAVED {OUT_JSON} in {time.time() - t0:.1f}s ===", flush=True)
    print(f"Best 2-family fused blend: w_spec={w_fused_opt:.2f}, w_dreams={1-w_fused_opt:.2f}")
    print(f"Best global 4-comp (ppm10): w=(s_ll={w_opt_ppm[0]}, s_cos={w_opt_ppm[1]}, d_ll={w_opt_ppm[2]}, d_cos={w_opt_ppm[3]})")
    print(f"Best global 4-comp (sf_all): w=(s_ll={w_opt_sf[0]}, s_cos={w_opt_sf[1]}, d_ll={w_opt_sf[2]}, d_cos={w_opt_sf[3]})")
    for b in VAL_BENCHMARKS:
        v = verified[b]
        s_p = v["spec2fp_fused"]["ppm10_rdkit_official"]["mrr25"]
        d_p = v["dreams_fused"]["ppm10_rdkit_official"]["mrr25"]
        e2_p = v["blend_2fam_fused"]["ppm10_rdkit_official"]["mrr25"]
        e4_p = v["blend_4comp_global_ppm_opt"]["ppm10_rdkit_official"]["mrr25"]

        s_sf = v["spec2fp_fused"]["same_formula_all"]["mrr25"]
        d_sf = v["dreams_fused"]["same_formula_all"]["mrr25"]
        e2_sf = v["blend_2fam_fused"]["same_formula_all"]["mrr25"]
        e4_sf = v["blend_4comp_global_sf_opt"]["same_formula_all"]["mrr25"]

        s_sc = standalone[b]["spec2fp_opt_ll_cos"]["metrics"]["same_formula_all"]["mrr25"]
        d_sc = standalone[b]["dreams_opt_ll_cos"]["metrics"]["same_formula_all"]["mrr25"]
        print(
            f"  {b:18s} | ±10ppm: Spec={s_p:.4f} DreaMS={d_p:.4f} 2FamFused={e2_p:.4f} 4Comp={e4_p:.4f} | "
            f"SameForm(all): SpecFused={s_sf:.4f}(Opt={s_sc:.4f}) DreaMSFused={d_sf:.4f}(Opt={d_sc:.4f}) "
            f"2FamFused={e2_sf:.4f} 4Comp={e4_sf:.4f}"
        )

    lb = latency_info
    print(
        f"\nLatency ({lb['device']}, {lb['n_test_mols']} test mols / {lb['n_test_specs']} specs, ckpt={lb['fp16_ckpt_mb']} MB):"
        f"\n  RTX 5090 FP16: spec_encode={lb['rtx5090']['fp16']['spec_encode_400mols_median_ms']}ms | "
        f"mol_enc_100k={lb['rtx5090']['fp16']['mol_encode_100k_cands_ms']}ms | "
        f"score_400x5k={lb['rtx5090']['fp16']['cand_score_400x5000_ms']}ms | "
        f"vram={lb['rtx5090']['fp16']['peak_vram_mb']}MB"
        f"\n  Kaggle T4 est: spec_encode={lb['kaggle_t4_estimate']['spec_encode_400mols_s']}s | "
        f"end_to_end_100k={lb['kaggle_t4_estimate']['end_to_end_400mols_100k_cands_s']}s"
    )


if __name__ == "__main__":
    main()
