#!/usr/bin/env python3
"""Brutally Honest Head-to-Head Zero-Database & True Class-3 Benchmark: MSNovelist-10226 v2 vs v1 on val_enveda_np (n=250).

Strictly 0%-leak verified against training molecules.
Evaluates:
  PART A — Head-to-Head Zero-Database Benchmark (v2 vs v1 on unseen val_enveda_np, n=250):
    1. Real Spec2FP-10226 v2 Fold-0 + Oracle Formula (B=32 & B=64)
    2. Real Spec2FP-10226 v2 + UltraMS-10226 v2 Fold-0 + Blind msbuddy Top-1 Formula (B=32 & B=64)
    3. Real 3-Family (Spec2FP v2 + UltraMS v2 + DreaMS) Fold-0 + Blind msbuddy Top-1 Formula (B=32 & B=64)
    4. Real 3-Family Fold-0 + Oracle Formula (B=64) & Spec2FP v2 + Blind msbuddy (B=64)
    5. Upper Bound: Oracle GT FP10226 + Oracle Formula (B=32) — confirms zero catastrophic forgetting

  PART B — CRITICAL CLASS-3 VALUE TEST (Hardest DB Misses + True Masked-DB Class-3 + Live FIORA v2 & GLACIER v2):
    1. Hardest val_enveda_np molecules where Spec2FP v2 + FPNet Fold-0 PubChem/COCONUT/VT0 retrieval misses Top-1 / Top-5 / Top-25
    2. Pure Zero-DB Class-3 Pool (Blind msbuddy + 3-Family FP, B=64) rescored LIVE by FIORA v2 Fold-0 & GLACIER v2 Fold-0
    3. Masked-DB Class-3 Simulation: delete true canon_ik14 from full +-10ppm PubChem/COCONUT/VT0 pool (DB-only MRR=0.0000),
       inject MSNovelist-10226 v2 blind de novo candidates, and rescore Top-25 shortlist LIVE with FIORA v2 + GLACIER v2!
"""

from __future__ import annotations

import argparse
import gc
import json
import multiprocessing as mp
import os
import pickle
import sys
import time
from typing import Any

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

sys.path.insert(0, "/workspace/casmi26/src")
sys.path.insert(0, "/workspace/casmi26/src/models")

from fp_10226_spec import compute_fp_10226, load_fp_bits, unpack_fp_10226
from metric import canonicalize_smiles_to_ik14
from prepare_msnovelist_10226_data import parse_formula_features
from train_msnovelist_10226 import MSNovelist10226
from eval_msnovelist_10226_benchmark import (
    BENCH_DIR,
    DATA_DIR,
    MSBUDDY_JSON,
    bernoulli_ll_10226,
    formula_exact_mass,
    load_aligned_logits,
    mass_bucket,
)

V1_CKPT = "/workspace/casmi26/checkpoints/msnovelist_10226/best_ema_fp16.pt"
V2_CKPT = "/workspace/casmi26/checkpoints/msnovelist_10226_v2/best_ema_fp16.pt"
V1_BENCH_JSON = "/workspace/casmi26/checkpoints/msnovelist_10226/val_enveda_np_benchmark.json"
OUT_JSON_DEFAULT = "/workspace/casmi26/checkpoints/msnovelist_10226_v2/val_enveda_np_v2_benchmark.json"

S2F_ENP_NPZ = "/workspace/casmi26/checkpoints/spec2fp_10226_v2/fold0/oof_preds_val_enveda_np.npz"
UMS_ENP_NPZ = "/workspace/casmi26/checkpoints/ultrams_10226_v2/fold0/oof_preds_val_enveda_np.npz"
DRM_ENP_NPZ = "/workspace/casmi26/checkpoints/dreams_10226/fold0/oof_preds_val_enveda_np.npz"

S2F_F0_NPZ = "/workspace/casmi26/checkpoints/spec2fp_10226_v2/fold0/oof_preds_val_fold0_np.npz"
UMS_F0_NPZ = "/workspace/casmi26/checkpoints/ultrams_10226_v2/fold0/oof_preds_val_fold0_np.npz"
DRM_F0_NPZ = "/workspace/casmi26/checkpoints/dreams_10226/fold0/oof_preds_val_fold0_np.npz"

PANEL_LOGITS_PATH = "/workspace/casmi26/external/extlib_mega/meta_10226/panel_logits.npz"
DATA_CACHE_F0 = "/workspace/casmi26/checkpoints/glacier_posneg/fold0/data_cache_fold0.pkl"
FIORA_V2_CKPT = "/workspace/casmi26/checkpoints/fiora_posneg_v2/fold0/fiora_posneg_v2_fold0_fp16.pt"
GLACIER_V2_CKPT = "/workspace/casmi26/checkpoints/glacier_posneg_v2/fold0/glacier_posneg_v2_fold0_fp16.pt"

_MGEN_2048 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
_SMI_INFO_CACHE: dict[str, tuple[str | None, str | None, str, np.ndarray | None, bytes | None]] = {}
_WORKER_FP_BITS: np.ndarray | None = None
_WORKER_MGEN = None
_GLOBAL_POOL: mp.pool.Pool | None = None


def _init_smi_worker(fp_bits: np.ndarray) -> None:
    global _WORKER_FP_BITS, _WORKER_MGEN
    RDLogger.DisableLog("rdApp.*")
    _WORKER_FP_BITS = fp_bits
    _WORKER_MGEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def _process_smi_chunk(smis: list[str]) -> list[tuple[str, tuple[str | None, str | None, str, np.ndarray | None, bytes | None]]]:
    out = []
    for smi_raw in smis:
        mol = Chem.MolFromSmiles(smi_raw)
        if mol is None:
            out.append((smi_raw, (None, None, "", None, None)))
            continue
        ik14, csmi = canonicalize_smiles_to_ik14(smi_raw)
        if ik14 is None or csmi is None:
            out.append((smi_raw, (None, None, "", None, None)))
            continue
        cmol = Chem.MolFromSmiles(csmi)
        cform = rdMolDescriptors.CalcMolFormula(cmol) if cmol is not None else ""
        fp_p = compute_fp_10226(csmi, fp_bits=_WORKER_FP_BITS, packed=True)
        mfp_b = _WORKER_MGEN.GetFingerprint(cmol).ToBinary() if cmol is not None else None
        out.append((smi_raw, (ik14, csmi, cform, fp_p, mfp_b)))
    return out


def ensure_smis_processed(smis: set[str], fp_bits: np.ndarray, n_workers: int = 24) -> None:
    global _GLOBAL_POOL
    missing = [s for s in smis if s not in _SMI_INFO_CACHE]
    if not missing:
        return
    if _GLOBAL_POOL is None:
        ctx = mp.get_context("spawn")
        _GLOBAL_POOL = ctx.Pool(processes=n_workers, initializer=_init_smi_worker, initargs=(fp_bits,))
    chunk_sz = max(16, (len(missing) + n_workers * 6 - 1) // (n_workers * 6))
    chunks = [missing[i : i + chunk_sz] for i in range(0, len(missing), chunk_sz)]
    for res_chunk in _GLOBAL_POOL.map(_process_smi_chunk, chunks):
        for s, info in res_chunk:
            _SMI_INFO_CACHE[s] = info


def _zscore(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if len(x) <= 1:
        return np.zeros_like(x)
    s = float(x.std())
    if s < 1e-8:
        return np.zeros_like(x)
    return (x - float(x.mean())) / s


def fit_leakfree_fp_blend_weights(device: torch.device) -> dict[str, Any]:
    """Fit exact BCE-optimal 2-way and 3-way logit blend weights strictly on val_fold0_np (n=1,000)."""
    gt_f0 = pl.read_parquet(os.path.join(BENCH_DIR, "val_fold0_np_gt.parquet"))
    mids = gt_f0["molecule_id"].to_list()
    cat = pl.read_parquet(os.path.join(BENCH_DIR, "candidate_catalog.parquet"), columns=["canon_ik14"])
    cand_fp = np.load(os.path.join(BENCH_DIR, "cand_fp10226_packed.npy"), mmap_mode="r")
    ik2c = {ik: i for i, ik in enumerate(cat["canon_ik14"].to_list())}
    cidxs = np.array([ik2c[ik] for ik in gt_f0["canon_ik14"].to_list()], dtype=np.int64)
    y_t = torch.from_numpy(unpack_fp_10226(cand_fp[cidxs], dtype=np.float32)).to(device)

    z_s2f = torch.from_numpy(np.clip(load_aligned_logits(S2F_F0_NPZ, mids), -25.0, 25.0)).to(device)
    z_ums = torch.from_numpy(np.clip(load_aligned_logits(UMS_F0_NPZ, mids), -25.0, 25.0)).to(device)
    z_drm = torch.from_numpy(np.clip(load_aligned_logits(DRM_F0_NPZ, mids), -25.0, 25.0)).to(device)

    def _bce(z: torch.Tensor) -> float:
        return float(F.binary_cross_entropy_with_logits(z, y_t).item())

    def _opt(zs: list[torch.Tensor]) -> tuple[list[float], float, float]:
        k = len(zs)
        w = torch.tensor([1.0 / k] * k + [0.0], dtype=torch.float32, device=device, requires_grad=True)
        opt = torch.optim.LBFGS([w], lr=0.5, max_iter=60, line_search_fn="strong_wolfe")
        def closure():
            opt.zero_grad()
            z = sum(w[i] * zs[i] for i in range(k)) + w[k]
            loss = F.binary_cross_entropy_with_logits(z, y_t)
            loss.backward()
            return loss
        opt.step(closure)
        with torch.no_grad():
            z = sum(w[i] * zs[i] for i in range(k)) + w[k]
            final_bce = float(F.binary_cross_entropy_with_logits(z, y_t).item())
        wv = w.detach().cpu().numpy().tolist()
        return [round(float(x), 4) for x in wv[:k]], round(float(wv[k]), 4), round(final_bce, 5)

    w2, b2, bce2 = _opt([z_s2f, z_ums])
    w3, b3, bce3 = _opt([z_s2f, z_ums, z_drm])
    res = {
        "standalone_bce_val_fold0_np": {
            "spec2fp_v2": round(_bce(z_s2f), 5),
            "ultrams_v2": round(_bce(z_ums), 5),
            "dreams": round(_bce(z_drm), 5),
        },
        "ens2_s2f_ums": {"weights": w2, "bias": b2, "bce": bce2},
        "ens3_s2f_ums_drm": {"weights": w3, "bias": b3, "bce": bce3},
    }
    del y_t, z_s2f, z_ums, z_drm
    torch.cuda.empty_cache()
    return res


def load_msnovelist_fp16(ckpt_path: str, device: torch.device) -> tuple[MSNovelist10226, dict[str, Any]]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    n_bad = sum(int((~torch.isfinite(v)).sum().item()) for v in ck["state_dict"].values() if v.dtype.is_floating_point)
    assert n_bad == 0, f"NaN/Inf in {ckpt_path}!"
    model = MSNovelist10226(**ck["config"])
    model.load_state_dict(
        {k: (v.float() if v.dtype == torch.float16 else v) for k, v in ck["state_dict"].items()},
        strict=True,
    )
    model = model.to(device).eval()
    return model, ck


def run_regime_with_candidates(
    name: str,
    model: MSNovelist10226,
    vocab: list[str],
    bos_id: int,
    eos_id: int,
    pad_id: int,
    gt_df: pl.DataFrame,
    fp_probs_np: np.ndarray,
    fp_logits_for_rerank: np.ndarray,
    formulas_in: list[str],
    masses_in: np.ndarray,
    fp_bits: np.ndarray,
    device: torch.device,
    beam_size: int = 32,
    batch_size: int = 32,
    return_cands: bool = False,
) -> tuple[dict[str, Any], list[list[dict[str, Any]]] | None]:
    n = len(gt_df)
    ec_arr = np.zeros((n, 14), dtype=np.float32)
    dbe_arr = np.zeros(n, dtype=np.float32)
    for i, f in enumerate(formulas_in):
        ec, db = parse_formula_features(f)
        ec_arr[i] = ec
        dbe_arr[i] = db

    all_seqs = []
    all_scores = []
    torch.cuda.synchronize()
    t_gpu0 = time.perf_counter()
    for i0 in range(0, n, batch_size):
        i1 = min(n, i0 + batch_size)
        fp_t = torch.from_numpy(fp_probs_np[i0:i1]).to(device, dtype=torch.float32)
        ec_t = torch.from_numpy(ec_arr[i0:i1]).to(device, dtype=torch.float32)
        m_t = torch.from_numpy(masses_in[i0:i1]).to(device, dtype=torch.float32)
        db_t = torch.from_numpy(dbe_arr[i0:i1]).to(device, dtype=torch.float32)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            seqs, scores = model.beam_search(
                fp_t, ec_t, m_t, db_t,
                bos_id=bos_id, eos_id=eos_id, pad_id=pad_id,
                beam_size=beam_size, max_len=156, length_penalty=0.0,
            )
        all_seqs.append(seqs.cpu().numpy())
        all_scores.append(scores.cpu().numpy())
    torch.cuda.synchronize()
    gpu_sec = time.perf_counter() - t_gpu0

    t_cpu0 = time.perf_counter()
    gt_iks = gt_df["canon_ik14"].to_list()
    gt_smis = gt_df["canon_smiles"].to_list()
    gt_forms = gt_df["canon_formula"].to_list()
    gt_masses = gt_df["exact_mass"].to_numpy()
    gt_modes = gt_df["mode_group"].to_list()
    gt_mols = [Chem.MolFromSmiles(s) for s in gt_smis]
    gt_mfps = [_MGEN_2048.GetFingerprint(m) if m is not None else None for m in gt_mols]

    seqs_list, scores_list = [], []
    for sq, sc in zip(all_seqs, all_scores):
        for j in range(sq.shape[0]):
            seqs_list.append(sq[j])
            scores_list.append(sc[j])

    # Decode all raw SMILES strings first and batch-process via persistent 24-worker RDKit pool!
    raw_smis_per_mol: list[list[str]] = []
    all_raw_smis: set[str] = set()
    for i in range(n):
        sq_i = seqs_list[i]
        row_s = []
        for b in range(beam_size):
            toks = []
            for tid in sq_i[b][1:]:
                itid = int(tid)
                if itid == eos_id or itid == pad_id:
                    break
                toks.append(vocab[itid])
            s = "".join(toks)
            row_s.append(s)
            all_raw_smis.add(s)
        raw_smis_per_mol.append(row_s)

    ensure_smis_processed(all_raw_smis, fp_bits, n_workers=24)

    tot_beams = tot_valid = tot_ef_in = tot_ef_gt = top1_valid = top1_ef_in = mols_valid = mols_ef = 0
    mol_records = []
    saved_cands: list[list[dict[str, Any]]] = []

    for i in range(n):
        row_s = raw_smis_per_mol[i]
        sc_i = scores_list[i]
        in_form = formulas_in[i]
        gt_form = gt_forms[i]
        gt_ik = gt_iks[i]
        gt_mfp = gt_mfps[i]

        seen_ik: dict[str, dict[str, Any]] = {}
        has_valid = has_ef = False

        for b in range(beam_size):
            tot_beams += 1
            smi_raw = row_s[b]
            ik14, csmi, cform, fp_p, mfp_b = _SMI_INFO_CACHE[smi_raw]
            if ik14 is None or csmi is None:
                continue
            tot_valid += 1
            has_valid = True
            if b == 0:
                top1_valid += 1
            ef_in = (cform == in_form)
            ef_gt = (cform == gt_form)
            if ef_in:
                tot_ef_in += 1
                has_ef = True
                if b == 0:
                    top1_ef_in += 1
            if ef_gt:
                tot_ef_gt += 1

            dec_lp = float(sc_i[b])
            if ik14 not in seen_ik:
                if mfp_b is not None and gt_mfp is not None:
                    cmfp = DataStructs.ExplicitBitVect(mfp_b)
                    tani = float(DataStructs.TanimotoSimilarity(cmfp, gt_mfp))
                else:
                    tani = 0.0
                seen_ik[ik14] = {
                    "canon_ik14": ik14,
                    "canon_smiles": csmi,
                    "formula": cform,
                    "exact_in_form": ef_in,
                    "exact_gt_form": ef_gt,
                    "dec_lp": dec_lp,
                    "best_beam": b,
                    "tanimoto": tani,
                    "_fp_p": fp_p,
                }
            elif dec_lp > seen_ik[ik14]["dec_lp"]:
                seen_ik[ik14]["dec_lp"] = dec_lp

        if has_valid:
            mols_valid += 1
        if has_ef:
            mols_ef += 1

        cands = list(seen_ik.values())
        cands_dec = sorted(cands, key=lambda c: (1 if c["exact_in_form"] else 0, c["dec_lp"]), reverse=True)

        z_i = fp_logits_for_rerank[i].astype(np.float64)
        log_p = -np.logaddexp(0.0, -z_i)
        log_1mp = -np.logaddexp(0.0, z_i)
        z_i_c1 = z_i + 1.0

        valid_c_idx = [ci for ci, c in enumerate(cands) if c["_fp_p"] is not None]
        if valid_c_idx:
            packed_mat = np.stack([cands[ci]["_fp_p"] for ci in valid_c_idx], axis=0)
            bits_mat = unpack_fp_10226(packed_mat, dtype=np.float64)
            lls_vec = bits_mat @ (log_p - log_1mp) + float(np.sum(log_1mp))
            bzc1_vec = bits_mat @ z_i_c1
            for k_idx, ci in enumerate(valid_c_idx):
                cands[ci]["fp_ll"] = float(lls_vec[k_idx])
                cands[ci]["fp_bz_c1"] = float(bzc1_vec[k_idx])
        for c in cands:
            c.pop("_fp_p", None)
            if "fp_ll" not in c:
                c["fp_ll"] = -1e9
                c["fp_bz_c1"] = -1e9

        if len(cands) > 1:
            z_lp = _zscore(np.array([c["dec_lp"] for c in cands], dtype=np.float64))
            z_ll = _zscore(np.array([c["fp_ll"] for c in cands], dtype=np.float64))
            for ci, c in enumerate(cands):
                c["rerank_score"] = float(0.45 * z_lp[ci] + 0.55 * z_ll[ci])
        elif len(cands) == 1:
            cands[0]["rerank_score"] = 0.0

        cands_fp = sorted(cands, key=lambda c: (1 if c["exact_in_form"] else 0, c["rerank_score"]), reverse=True)
        cands_ll_only = sorted(cands, key=lambda c: (1 if c["exact_in_form"] else 0, c["fp_ll"]), reverse=True)

        if return_cands:
            saved_cands.append(cands_fp)

        def _rstats(ranked: list[dict[str, Any]]) -> dict[str, Any]:
            top25 = ranked[:25]
            rk_gt = None
            for rk, c in enumerate(top25, start=1):
                if c["canon_ik14"] == gt_ik:
                    rk_gt = rk
                    break
            return {
                "hit1": int(rk_gt == 1),
                "hit5": int(rk_gt is not None and rk_gt <= 5),
                "hit10": int(rk_gt is not None and rk_gt <= 10),
                "hit25": int(rk_gt is not None and rk_gt <= 25),
                "mrr25": (1.0 / rk_gt) if rk_gt is not None else 0.0,
                "rank": rk_gt,
                "top1_tani": top25[0]["tanimoto"] if top25 else 0.0,
                "max25_tani": max((c["tanimoto"] for c in top25), default=0.0),
            }

        mol_records.append({
            "molecule_id": gt_df["molecule_id"][i],
            "mass": float(gt_masses[i]),
            "mb": mass_bucket(float(gt_masses[i])),
            "mode": gt_modes[i],
            "n_uniq_valid": len(cands),
            "n_uniq_ef": sum(1 for c in cands if c["exact_in_form"]),
            "dec": _rstats(cands_dec),
            "fp_blend": _rstats(cands_fp),
            "fp_ll_only": _rstats(cands_ll_only),
        })

    cpu_sec = time.perf_counter() - t_cpu0

    def _agg(sub: list[dict[str, Any]], key: str) -> dict[str, Any]:
        if not sub:
            return {"n": 0}
        return {
            "n": len(sub),
            "top1": round(float(np.mean([r[key]["hit1"] for r in sub])), 4),
            "top5": round(float(np.mean([r[key]["hit5"] for r in sub])), 4),
            "top10": round(float(np.mean([r[key]["hit10"] for r in sub])), 4),
            "top25": round(float(np.mean([r[key]["hit25"] for r in sub])), 4),
            "mrr25": round(float(np.mean([r[key]["mrr25"] for r in sub])), 4),
            "top1_tani": round(float(np.mean([r[key]["top1_tani"] for r in sub])), 4),
            "max25_tani": round(float(np.mean([r[key]["max25_tani"] for r in sub])), 4),
        }

    out = {
        "regime": name,
        "n_mols": n,
        "beam_size": beam_size,
        "valid_smiles_rate_all": round(tot_valid / max(tot_beams, 1), 4),
        "valid_smiles_rate_top1": round(top1_valid / n, 4),
        "exact_in_formula_rate_all": round(tot_ef_in / max(tot_beams, 1), 4),
        "exact_in_formula_rate_of_valid": round(tot_ef_in / max(tot_valid, 1), 4),
        "exact_in_formula_rate_top1": round(top1_ef_in / n, 4),
        "pct_mols_with_valid": round(mols_valid / n, 4),
        "pct_mols_with_exact_form": round(mols_ef / n, 4),
        "mean_uniq_valid_per_mol": round(float(np.mean([r["n_uniq_valid"] for r in mol_records])), 2),
        "mean_uniq_exact_form_per_mol": round(float(np.mean([r["n_uniq_ef"] for r in mol_records])), 2),
        "decoder_rank": _agg(mol_records, "dec"),
        "fp_blend_rerank": _agg(mol_records, "fp_blend"),
        "fp_ll_only_rerank": _agg(mol_records, "fp_ll_only"),
        "by_mass_fp_ll": {
            mb: _agg([r for r in mol_records if r["mb"] == mb], "fp_ll_only")
            for mb in ("<300", "300-500", "500-750", ">750")
        },
        "by_mode_fp_ll": {
            md: _agg([r for r in mol_records if r["mode"] == md], "fp_ll_only")
            for md in ("dual_mode", "pos_only", "neg_only")
        },
        "by_mass_fp_blend": {
            mb: _agg([r for r in mol_records if r["mb"] == mb], "fp_blend")
            for mb in ("<300", "300-500", "500-750", ">750")
        },
        "by_mode_fp_blend": {
            md: _agg([r for r in mol_records if r["mode"] == md], "fp_blend")
            for md in ("dual_mode", "pos_only", "neg_only")
        },
        "timing": {
            "gpu_rtx5090_total_sec": round(gpu_sec, 3),
            "gpu_rtx5090_ms_per_mol": round(gpu_sec / n * 1000.0, 2),
            "cpu_postproc_total_sec": round(cpu_sec, 3),
            "est_t4_sec_per_100_mols_4x": round((gpu_sec / n) * 100.0 * 4.0, 2),
            "est_t4_sec_per_100_mols_6x": round((gpu_sec / n) * 100.0 * 6.0, 2),
        },
        "per_mol_ranks_fp_ll": [r["fp_ll_only"]["rank"] for r in mol_records],
        "per_mol_ranks_fp_blend": [r["fp_blend"]["rank"] for r in mol_records],
    }
    return out, (saved_cands if return_cands else None)


def print_summary(res: dict[str, Any]) -> None:
    d, fb, fl, tm = res["decoder_rank"], res["fp_blend_rerank"], res["fp_ll_only_rerank"], res["timing"]
    print(f"\n=== {res['regime']} (B={res['beam_size']}, n={res['n_mols']}) ===", flush=True)
    print(
        f"  Valid: all={res['valid_smiles_rate_all']*100:.1f}% top1={res['valid_smiles_rate_top1']*100:.1f}% | "
        f"ExactForm: all={res['exact_in_formula_rate_all']*100:.1f}% top1={res['exact_in_formula_rate_top1']*100:.1f}% "
        f">=1EF={res['pct_mols_with_exact_form']*100:.1f}% (uniqEF={res['mean_uniq_exact_form_per_mol']:.1f})",
        flush=True,
    )
    print(
        f"  [Dec Rank] T1={d['top1']*100:5.2f}% T5={d['top5']*100:5.2f}% T10={d['top10']*100:5.2f}% "
        f"T25={d['top25']*100:5.2f}% MRR@25={d['mrr25']:.4f} Max25Tani={d['max25_tani']:.4f}",
        flush=True,
    )
    print(
        f"  [FP+Dec  ] T1={fb['top1']*100:5.2f}% T5={fb['top5']*100:5.2f}% T10={fb['top10']*100:5.2f}% "
        f"T25={fb['top25']*100:5.2f}% MRR@25={fb['mrr25']:.4f} Max25Tani={fb['max25_tani']:.4f}",
        flush=True,
    )
    print(
        f"  [FP LL   ] T1={fl['top1']*100:5.2f}% T5={fl['top5']*100:5.2f}% T10={fl['top10']*100:5.2f}% "
        f"T25={fl['top25']*100:5.2f}% MRR@25={fl['mrr25']:.4f} Max25Tani={fl['max25_tani']:.4f} | "
        f"RTX5090={tm['gpu_rtx5090_ms_per_mol']:.1f}ms/mol",
        flush=True,
    )


# ==============================================================================
# PART B: Live FIORA v2 + GLACIER v2 Scoring for True Class-3 & Hard DB Misses
# ==============================================================================
def run_live_fiora_v2_scores(
    vg_by_mid: dict[str, tuple[str, str, list[Any], list[tuple[str, str]]]],
    cand_smiles_by_mid: dict[str, list[str]],
    device: torch.device,
) -> dict[tuple[str, str], float]:
    """Run FIORA-PosNeg v2 Fold-0 live on (mid, canon_smiles) pairs -> hybrid similarity score."""
    import train_fiora_posneg as _fp1
    import train_iceberg_posneg as _ti

    ice_runner = _ti.setup_iceberg_env()
    ck = torch.load(FIORA_V2_CKPT, map_location="cpu", weights_only=True)
    model = _fp1.FioraPosNegModel(**ck["config"]).to(device)
    model.load_state_dict(
        {k: (v.float().to(device) if v.is_floating_point() else v.to(device)) for k, v in ck["state_dict"].items()},
        strict=True,
    )
    model.eval()

    # Collect unique (ha, csmi, ad, instr, ce) jobs
    jobs_set = set()
    ha_cache: dict[str, int] = {}
    q_preps_by_mid: dict[str, list[Any]] = {}
    for mid, csmis in cand_smiles_by_mid.items():
        if mid not in vg_by_mid:
            continue
        _, _, recs, _ = vg_by_mid[mid]
        q_preps = []
        for rec in recs:
            _, _, _, _, ad, ce, instr, _, peaks, _ = rec
            qm_raw = peaks[:, 0].astype(np.float64)
            qi_raw = peaks[:, 1].astype(np.float64)
            qm_e, qp_e = ice_runner.prep_query(
                qm_raw, qi_raw, ice_runner.FLOOR, ice_runner.TOPK, ice_runner.POWER, ice_runner.ENTW
            )
            if len(qm_e) > 0:
                q_preps.append((ad, instr, float(ce), qm_e, qp_e, qm_raw, qi_raw))
                for csmi in csmis:
                    if csmi not in ha_cache:
                        m = Chem.MolFromSmiles(csmi)
                        ha_cache[csmi] = int(m.GetNumHeavyAtoms()) if m is not None else 40
                    jobs_set.add((ha_cache[csmi], csmi, ad, instr, float(ce)))
        if q_preps:
            q_preps_by_mid[mid] = q_preps

    jobs_sorted = sorted(jobs_set)
    print(f"[FIORA v2 live] Predicting {len(jobs_sorted):,} unique (SMILES, adduct, CE) spectra...", flush=True)
    t0 = time.time()
    spec_cache: dict[tuple[str, str, str, float], tuple[np.ndarray, np.ndarray]] = {}
    bs = 64
    with torch.no_grad():
        for i0 in range(0, len(jobs_sorted), bs):
            chunk = jobs_sorted[i0 : i0 + bs]
            items = []
            keys = []
            for _, csmi, ad, instr, ce in chunk:
                try:
                    mf = _fp1.featurize_fiora_mol(csmi)
                    nad = _fp1.norm_adduct(ad)
                    if nad not in _fp1.ADDUCT_TO_ID:
                        continue
                    items.append((mf, _fp1.ADDUCT_TO_ID[nad], _fp1.INST_TO_ID.get(instr, 0), float(ce)))
                    keys.append((csmi, ad, instr, float(ce)))
                except Exception:
                    continue
            if not items:
                continue
            b = _fp1._to_dev(_fp1.collate_fiora_items(items), device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(b)
            mzs = out["pred_mz"].float().cpu().numpy()
            prs = out["pred_probs"].float().cpu().numpy()
            vgs = out["valid_gate"].cpu().numpy()
            for j, key in enumerate(keys):
                spec_cache[key] = _fp1.exact_spec_to_numpy_peaks(mzs[j], prs[j], vgs[j])
    print(f"[FIORA v2 live] Done in {time.time() - t0:.1f}s ({len(spec_cache):,} spectra)", flush=True)

    prep_cache: dict[tuple[str, str, str, float], tuple[np.ndarray, np.ndarray]] = {}
    scores_out: dict[tuple[str, str], float] = {}
    for mid, q_preps in q_preps_by_mid.items():
        for csmi in cand_smiles_by_mid[mid]:
            sh_l = []
            for ad, instr, ce, qm_e, qp_e, qm_r, qi_r in q_preps:
                key = (csmi, ad, instr, ce)
                raw_pr = spec_cache.get(key)
                if raw_pr is None or len(raw_pr[0]) == 0:
                    continue
                pr_e = prep_cache.get(key)
                if pr_e is None:
                    pr_e = ice_runner.prep_query(
                        raw_pr[0], raw_pr[1], ice_runner.FLOOR, ice_runner.TOPK, ice_runner.POWER, ice_runner.ENTW
                    )
                    prep_cache[key] = pr_e
                s_e = float(ice_runner.entropy_sim(qm_e, qp_e, pr_e[0], pr_e[1], ice_runner.TOL, ice_runner.PPM)) if len(pr_e[0]) > 0 else 0.0
                s_c = _fp1.exact_cosine_score_np(qm_r, qi_r, raw_pr[0], raw_pr[1])
                sh_l.append(0.5 * s_e + 0.5 * s_c)
            scores_out[(mid, csmi)] = float(np.mean(sh_l)) if sh_l else 0.0

    del model
    torch.cuda.empty_cache()
    return scores_out


def run_live_glacier_v2_scores(
    vg_by_mid: dict[str, tuple[str, str, list[Any], list[tuple[str, str]]]],
    cand_smiles_by_mid: dict[str, list[str]],
    device: torch.device,
) -> dict[tuple[str, str], float]:
    """Run GLACIER-PosNeg v2 Fold-0 live on (mid, canon_smiles) pairs -> entropy similarity score."""
    # Clear any ICEBERG ms_pred modules cached by FIORA/ICEBERG env before importing GLACIER's ms_pred!
    for k in [k for k in list(sys.modules) if k == "ms_pred" or k.startswith("ms_pred.")]:
        del sys.modules[k]
    import train_glacier_posneg as _tg

    gl_runner = _tg.setup_glacier_env()
    log = gl_runner.Log(quiet=True)
    model = gl_runner.load_model(_tg.GLACIER_PKG, device, log, ckpt=GLACIER_V2_CKPT)
    model.eval()
    from ms_pred.glacier import dataset as gl_ds
    collate = gl_ds.IntenDataset.collate_fn
    fz = gl_runner.Featurizer(model, cache=8192)

    jobs_set = set()
    ha_cache: dict[str, int] = {}
    q_preps_by_mid: dict[str, list[Any]] = {}
    for mid, csmis in cand_smiles_by_mid.items():
        if mid not in vg_by_mid:
            continue
        _, _, recs, _ = vg_by_mid[mid]
        q_preps = []
        for rec in recs:
            _, _, _, _, ad, ce, instr, _, peaks, _ = rec
            qm, qp = gl_runner.prep_query(
                peaks[:, 0].astype(np.float64), peaks[:, 1].astype(np.float64),
                gl_runner.FLOOR, gl_runner.TOPK, gl_runner.POWER, gl_runner.ENTW,
            )
            if len(qm) > 0:
                q_preps.append((ad, instr, float(ce), qm, qp))
                for csmi in csmis:
                    if csmi not in ha_cache:
                        m = Chem.MolFromSmiles(csmi)
                        ha_cache[csmi] = int(m.GetNumHeavyAtoms()) if m is not None else 40
                    jobs_set.add((ha_cache[csmi], csmi, ad, instr, float(ce)))
        if q_preps:
            q_preps_by_mid[mid] = q_preps

    jobs_sorted = sorted(jobs_set)
    print(f"[GLACIER v2 live] Predicting {len(jobs_sorted):,} unique (SMILES, adduct, CE) spectra...", flush=True)
    t0 = time.time()
    pred_cache: dict[tuple[str, str, str, float], tuple[np.ndarray, np.ndarray]] = {}
    bs = 32
    with torch.inference_mode():
        for i0 in range(0, len(jobs_sorted), bs):
            chunk = jobs_sorted[i0 : i0 + bs]
            items = []
            keys = []
            for _, csmi, ad, instr, ce in chunk:
                try:
                    items.append(fz.item(csmi, ad, ce, instr))
                    keys.append((csmi, ad, instr, float(ce)))
                except Exception:
                    continue
            if not items:
                continue
            try:
                b = gl_runner._batch_to_device(collate(items), device)
                raw_specs = model.predict_inten_frag_batch(b)["spec"]
                for j, key in enumerate(keys):
                    mz_p, it_p = gl_runner.post(raw_specs[j].float().cpu().numpy())
                    if len(mz_p) > 0:
                        pred_cache[key] = gl_runner.prep_query(
                            mz_p.astype(np.float64), it_p.astype(np.float64),
                            gl_runner.FLOOR, gl_runner.TOPK, gl_runner.POWER, gl_runner.ENTW,
                        )
            except Exception:
                torch.cuda.empty_cache()
                for it1, key in zip(items, keys):
                    try:
                        b1 = gl_runner._batch_to_device(collate([it1]), device)
                        raw1 = model.predict_inten_frag_batch(b1)["spec"][0]
                        mz_p, it_p = gl_runner.post(raw1.float().cpu().numpy())
                        if len(mz_p) > 0:
                            pred_cache[key] = gl_runner.prep_query(
                                mz_p.astype(np.float64), it_p.astype(np.float64),
                                gl_runner.FLOOR, gl_runner.TOPK, gl_runner.POWER, gl_runner.ENTW,
                            )
                    except Exception:
                        torch.cuda.empty_cache()
    print(f"[GLACIER v2 live] Done in {time.time() - t0:.1f}s ({len(pred_cache):,} spectra)", flush=True)

    scores_out: dict[tuple[str, str], float] = {}
    for mid, q_preps in q_preps_by_mid.items():
        for csmi in cand_smiles_by_mid[mid]:
            sims = []
            for ad, instr, ce, qm, qp in q_preps:
                pr = pred_cache.get((csmi, ad, instr, ce))
                if pr is None or len(pr[0]) == 0:
                    continue
                sims.append(float(gl_runner.entropy_sim(qm, qp, pr[0], pr[1], gl_runner.TOL, gl_runner.PPM)))
            scores_out[(mid, csmi)] = float(np.mean(sims)) if sims else 0.0

    del model
    torch.cuda.empty_cache()
    return scores_out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v2_ckpt", type=str, default=V2_CKPT)
    parser.add_argument("--v1_ckpt", type=str, default=V1_CKPT)
    parser.add_argument("--out_json", type=str, default=OUT_JSON_DEFAULT)
    args = parser.parse_args()

    t_all = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # 1. Strict 0%-Leak Assertion
    gt_df = pl.read_parquet(os.path.join(BENCH_DIR, "val_enveda_np_gt.parquet"))
    train_df = pl.read_parquet(os.path.join(DATA_DIR, "molecules.parquet"), columns=["canon_ik14"])
    overlap = set(train_df["canon_ik14"].to_list()) & set(gt_df["canon_ik14"].to_list())
    assert len(overlap) == 0, f"FATAL LEAK: {len(overlap)} val_enveda_np mols in train!"
    print(f"[bench-v2] STRICT 0%-LEAK VERIFIED: train={len(train_df):,}, val_enveda_np={len(gt_df)}, overlap=0", flush=True)

    # 2. Fit leak-free FP blend weights on val_fold0_np (n=1,000)
    blend_cal = fit_leakfree_fp_blend_weights(device)
    print(f"[bench-v2] Leak-free val_fold0_np FP blend calibration: {json.dumps(blend_cal)}", flush=True)

    mol_ids = gt_df["molecule_id"].to_list()
    gt_iks = gt_df["canon_ik14"].to_list()
    gt_forms = gt_df["canon_formula"].to_list()
    gt_masses = gt_df["exact_mass"].to_numpy().astype(np.float32)
    gt_modes = gt_df["mode_group"].to_list()

    z_s2f = np.clip(load_aligned_logits(S2F_ENP_NPZ, mol_ids), -25.0, 25.0)
    z_ums = np.clip(load_aligned_logits(UMS_ENP_NPZ, mol_ids), -25.0, 25.0)
    z_drm = np.clip(load_aligned_logits(DRM_ENP_NPZ, mol_ids), -25.0, 25.0)

    w2 = blend_cal["ens2_s2f_ums"]["weights"]
    b2 = blend_cal["ens2_s2f_ums"]["bias"]
    z_ens2 = (w2[0] * z_s2f + w2[1] * z_ums + b2).astype(np.float32)

    w3 = blend_cal["ens3_s2f_ums_drm"]["weights"]
    b3 = blend_cal["ens3_s2f_ums_drm"]["bias"]
    z_ens3 = (w3[0] * z_s2f + w3[1] * z_ums + w3[2] * z_drm + b3).astype(np.float32)

    def _sig(z: np.ndarray) -> np.ndarray:
        return (1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))).astype(np.float32)

    p_s2f = _sig(z_s2f)
    p_ens2 = _sig(z_ens2)
    p_ens3 = _sig(z_ens3)

    # Load blind msbuddy Top-1 formulas
    msb = json.load(open(MSBUDDY_JSON))
    msb_preds = msb.get("top10_preds_10_10_efix", {})
    blind_forms = []
    blind_masses = np.copy(gt_masses)
    n_msb_ok = 0
    for i, mid in enumerate(mol_ids):
        pr = msb_preds.get(mid, [])
        if pr:
            f1 = pr[0]["formula"]
            blind_forms.append(f1)
            blind_masses[i] = formula_exact_mass(f1)
            if f1 == gt_forms[i]:
                n_msb_ok += 1
        else:
            blind_forms.append("")
    print(f"[bench-v2] Blind msbuddy Top-1 formula accuracy: {n_msb_ok}/{len(mol_ids)} ({n_msb_ok/len(mol_ids)*100:.1f}%)", flush=True)

    # Load Oracle GT FP10226
    cat = pl.read_parquet(os.path.join(BENCH_DIR, "candidate_catalog.parquet"), columns=["canon_ik14", "canon_smiles"])
    cand_fp = np.load(os.path.join(BENCH_DIR, "cand_fp10226_packed.npy"), mmap_mode="r")
    ik2c = {ik: i for i, ik in enumerate(cat["canon_ik14"].to_list())}
    cidxs = np.array([ik2c[ik] for ik in gt_iks], dtype=np.int64)
    y_gt = unpack_fp_10226(cand_fp[cidxs], dtype=np.float32)
    z_gt_sharp = np.where(y_gt > 0.5, 6.0, -6.0).astype(np.float32)
    fp_bits = load_fp_bits(verify_sha256=True)

    # 3. Load MSNovelist-10226 v2 & run PART A benchmarks
    m_v2, ck_v2 = load_msnovelist_fp16(args.v2_ckpt, device)
    vocab = ck_v2["vocab"]
    bos_id, eos_id, pad_id = int(ck_v2["bos_id"]), int(ck_v2["eos_id"]), int(ck_v2["pad_id"])
    v2_mb = os.path.getsize(args.v2_ckpt) / 1e6
    print(f"[bench-v2] Loaded v2: {args.v2_ckpt} ({v2_mb:.2f} MB FP16, ep={ck_v2['metrics'].get('epoch')})", flush=True)

    v2_regimes: dict[str, Any] = {}

    r, _ = run_regime_with_candidates(
        "v2 | Spec2FP v2 F0 + Oracle Formula (B=32)",
        m_v2, vocab, bos_id, eos_id, pad_id, gt_df, p_s2f, z_s2f, gt_forms, gt_masses, fp_bits, device, 32, 32,
    )
    print_summary(r); v2_regimes["s2f_oracle_b32"] = r

    r, _ = run_regime_with_candidates(
        "v2 | Spec2FP v2 F0 + Oracle Formula (B=64)",
        m_v2, vocab, bos_id, eos_id, pad_id, gt_df, p_s2f, z_s2f, gt_forms, gt_masses, fp_bits, device, 64, 16,
    )
    print_summary(r); v2_regimes["s2f_oracle_b64"] = r

    r, _ = run_regime_with_candidates(
        "v2 | Spec2FP+UltraMS v2 F0 + BLIND msbuddy (B=32)",
        m_v2, vocab, bos_id, eos_id, pad_id, gt_df, p_ens2, z_ens2, blind_forms, blind_masses, fp_bits, device, 32, 32,
    )
    print_summary(r); v2_regimes["ens2_blind_b32"] = r

    r, _ = run_regime_with_candidates(
        "v2 | Spec2FP+UltraMS v2 F0 + BLIND msbuddy (B=64)",
        m_v2, vocab, bos_id, eos_id, pad_id, gt_df, p_ens2, z_ens2, blind_forms, blind_masses, fp_bits, device, 64, 16,
    )
    print_summary(r); v2_regimes["ens2_blind_b64"] = r

    r, _ = run_regime_with_candidates(
        "v2 | 3-Fam (S2F+UMS+DreaMS) F0 + BLIND msbuddy (B=32)",
        m_v2, vocab, bos_id, eos_id, pad_id, gt_df, p_ens3, z_ens3, blind_forms, blind_masses, fp_bits, device, 32, 32,
    )
    print_summary(r); v2_regimes["ens3_blind_b32"] = r

    r, v2_ens3_blind_b64_cands = run_regime_with_candidates(
        "v2 | 3-Fam (S2F+UMS+DreaMS) F0 + BLIND msbuddy (B=64)",
        m_v2, vocab, bos_id, eos_id, pad_id, gt_df, p_ens3, z_ens3, blind_forms, blind_masses, fp_bits, device, 64, 16,
        return_cands=True,
    )
    print_summary(r); v2_regimes["ens3_blind_b64"] = r

    r, _ = run_regime_with_candidates(
        "v2 | 3-Fam (S2F+UMS+DreaMS) F0 + Oracle Formula (B=64)",
        m_v2, vocab, bos_id, eos_id, pad_id, gt_df, p_ens3, z_ens3, gt_forms, gt_masses, fp_bits, device, 64, 16,
    )
    print_summary(r); v2_regimes["ens3_oracle_b64"] = r

    r, _ = run_regime_with_candidates(
        "v2 | Spec2FP v2 F0 + BLIND msbuddy (B=64)",
        m_v2, vocab, bos_id, eos_id, pad_id, gt_df, p_s2f, z_s2f, blind_forms, blind_masses, fp_bits, device, 64, 16,
    )
    print_summary(r); v2_regimes["s2f_blind_b64"] = r

    r, _ = run_regime_with_candidates(
        "v2 | UPPER BOUND: Oracle GT FP10226 + Oracle Formula (B=32)",
        m_v2, vocab, bos_id, eos_id, pad_id, gt_df, y_gt, z_gt_sharp, gt_forms, gt_masses, fp_bits, device, 32, 32,
    )
    print_summary(r); v2_regimes["oracle_gt_b32"] = r

    del m_v2
    torch.cuda.empty_cache()

    # 4. Run v1 on the exact same new regimes (ens2_blind_b32/b64, ens3_blind_b32/b64, s2f_oracle_b32/b64) for 100% H2H parity!
    print("\n[bench-v2] Running v1 baseline on identical regimes for exact head-to-head deltas...", flush=True)
    m_v1, ck_v1 = load_msnovelist_fp16(args.v1_ckpt, device)
    v1_regimes: dict[str, Any] = {}
    for key, label, p_in, z_in, forms_in, m_in, B_sz, bs_sz in [
        ("s2f_oracle_b32", "v1 | Spec2FP v2 F0 + Oracle Formula (B=32)", p_s2f, z_s2f, gt_forms, gt_masses, 32, 32),
        ("s2f_oracle_b64", "v1 | Spec2FP v2 F0 + Oracle Formula (B=64)", p_s2f, z_s2f, gt_forms, gt_masses, 64, 16),
        ("ens2_blind_b32", "v1 | Spec2FP+UltraMS v2 F0 + BLIND msbuddy (B=32)", p_ens2, z_ens2, blind_forms, blind_masses, 32, 32),
        ("ens2_blind_b64", "v1 | Spec2FP+UltraMS v2 F0 + BLIND msbuddy (B=64)", p_ens2, z_ens2, blind_forms, blind_masses, 64, 16),
        ("ens3_blind_b32", "v1 | 3-Fam (S2F+UMS+DreaMS) F0 + BLIND msbuddy (B=32)", p_ens3, z_ens3, blind_forms, blind_masses, 32, 32),
        ("ens3_blind_b64", "v1 | 3-Fam (S2F+UMS+DreaMS) F0 + BLIND msbuddy (B=64)", p_ens3, z_ens3, blind_forms, blind_masses, 64, 16),
    ]:
        rv1, _ = run_regime_with_candidates(
            label, m_v1, vocab, bos_id, eos_id, pad_id, gt_df, p_in, z_in, forms_in, m_in, fp_bits, device, B_sz, bs_sz
        )
        print_summary(rv1)
        v1_regimes[key] = rv1

    del m_v1
    torch.cuda.empty_cache()

    global _GLOBAL_POOL
    if _GLOBAL_POOL is not None:
        _GLOBAL_POOL.close()
        _GLOBAL_POOL.join()
        _GLOBAL_POOL = None

    # ==============================================================================
    # 5. PART B — CRITICAL CLASS-3 VALUE TEST (Hard DB Misses + Masked-DB Class-3 + Live FIORA v2 & GLACIER v2!)
    # ==============================================================================
    print("\n================ PART B: CRITICAL CLASS-3 VALUE TEST ================", flush=True)
    assert v2_ens3_blind_b64_cands is not None

    # 5a. Compute Spec2FP v2 + FPNet Fold-0 PubChem/COCONUT/VT0 DB retrieval ranks on val_enveda_np (n=250)
    vc = pl.read_parquet(
        os.path.join(BENCH_DIR, "val_candidates.parquet"),
        columns=["val_name", "molecule_id", "cand_idx", "canon_ik14", "canon_smiles", "same_formula", "is_true"],
    ).filter(pl.col("val_name") == "val_enveda_np")
    by_mol = vc.partition_by("molecule_id", as_dict=True, maintain_order=True)

    panel = np.load(PANEL_LOGITS_PATH, allow_pickle=True)
    panel_ik2i = {str(k): i for i, k in enumerate(panel["keys"].tolist())}
    z_fpnet_f0 = panel["fold0"][np.array([panel_ik2i[ik] for ik in gt_iks], dtype=np.int64)].astype(np.float32)

    # DB retrieval rank using Spec2FP v2 + FPNet Fold-0 (50/50 z-scored b@(z+1.0))
    db_ranks: list[int] = []
    db_pool_by_mid: dict[str, list[dict[str, Any]]] = {}
    for i, mid in enumerate(mol_ids):
        mdf = by_mol[(mid,)]
        c_idxs = mdf["cand_idx"].to_numpy().astype(np.int64)
        c_iks = mdf["canon_ik14"].to_list()
        c_smis = mdf["canon_smiles"].to_list()
        is_tr = mdf["is_true"].to_numpy().astype(bool)
        c_fp = unpack_fp_10226(cand_fp[c_idxs], dtype=np.float32)

        sc_s2f = (c_fp @ (z_s2f[i] + 1.0)).astype(np.float64)
        sc_fpn = (c_fp @ (z_fpnet_f0[i] + 1.0)).astype(np.float64)
        sc_db = 0.5 * _zscore(sc_s2f) + 0.5 * _zscore(sc_fpn)
        # Also compute 3-family FP score for Masked-DB injection (vectorized)
        sc_ens3_bz = (c_fp @ (z_ens3[i] + 1.0)).astype(np.float64)
        z_i64 = z_ens3[i].astype(np.float64)
        lp_i = -np.logaddexp(0.0, -z_i64)
        l1mp_i = -np.logaddexp(0.0, z_i64)
        sc_ens3_ll = (c_fp.astype(np.float64) @ (lp_i - l1mp_i)) + float(np.sum(l1mp_i))

        if np.any(is_tr):
            ti = int(np.where(is_tr)[0][0])
            rk = 1 + int(np.sum(sc_db > sc_db[ti])) + int(np.sum((sc_db == sc_db[ti]) & (~is_tr)))
        else:
            rk = 9999
        db_ranks.append(rk)

        # Store non-true DB decoys for Masked-DB Class-3 simulation!
        decoys = []
        for j in range(len(c_idxs)):
            if c_iks[j] == gt_iks[i]:
                continue  # MASK TRUE MOLECULE FROM DATABASE!
            decoys.append({
                "canon_ik14": c_iks[j],
                "canon_smiles": c_smis[j],
                "fp_bz_c1": float(sc_ens3_bz[j]),
                "fp_ll": float(sc_ens3_ll[j]),
                "source": "db_decoy",
            })
        db_pool_by_mid[mid] = decoys

    db_ranks_arr = np.asarray(db_ranks, dtype=np.int32)
    print(
        f"[Class-3] Spec2FP v2 + FPNet F0 DB retrieval on val_enveda_np (n=250): "
        f"Top-1={(db_ranks_arr==1).mean()*100:.1f}%, Top-5={(db_ranks_arr<=5).mean()*100:.1f}%, "
        f"Top-25={(db_ranks_arr<=25).mean()*100:.1f}% | "
        f"Misses Top-1: {int((db_ranks_arr>1).sum())}, Misses Top-5: {int((db_ranks_arr>5).sum())}, "
        f"Misses Top-25: {int((db_ranks_arr>25).sum())}",
        flush=True,
    )

    # 5b. Load vg_enveda_np MS2 spectra (n=241) for live FIORA v2 & GLACIER v2 rescoring
    gc.disable()
    with open(DATA_CACHE_F0, "rb") as f:
        dc0 = pickle.load(f)
    gc.enable()
    vg_by_mid = {str(g[0]): g for g in dc0["vg_enveda_np"]}
    del dc0
    gc.collect()

    # Build candidate lists for live FIORA v2 + GLACIER v2 scoring:
    #   (1) Pure Zero-DB Class-3 pool: top 25 MSNovelist v2 de novo candidates (exact-formula first)
    #   (2) Masked-DB + MSNovelist v2 injection pool: Top-25 shortlist by 3-family FP b@(z+1.0)
    pure_c3_pools: dict[str, list[dict[str, Any]]] = {}
    masked_db_shortlists: dict[str, list[dict[str, Any]]] = {}
    masked_db_full_fp_ranks: list[int | None] = []
    cand_smiles_to_score: dict[str, set[str]] = {}

    for i, mid in enumerate(mol_ids):
        dn_cands = v2_ens3_blind_b64_cands[i]
        # Top-25 de novo candidates for Pure Zero-DB pool
        dn_top25 = dn_cands[:25]
        pure_c3_pools[mid] = dn_top25

        # Masked-DB + De Novo Injection: keep ALL non-true DB decoys + inject all exact-formula de novo candidates
        # (or top-10 de novo if no exact-formula match)
        dn_ef = [c for c in dn_cands if c["exact_in_form"]]
        dn_inject = dn_ef[:25] if dn_ef else dn_cands[:10]

        merged_map: dict[str, dict[str, Any]] = {}
        for d in db_pool_by_mid[mid]:
            merged_map[d["canon_ik14"]] = d
        for c in dn_inject:
            ik = c["canon_ik14"]
            if ik not in merged_map:
                merged_map[ik] = {
                    "canon_ik14": ik,
                    "canon_smiles": c["canon_smiles"],
                    "fp_bz_c1": float(c["fp_bz_c1"]),
                    "fp_ll": float(c["fp_ll"]),
                    "source": "msnovelist_v2",
                }
        merged_list = sorted(merged_map.values(), key=lambda x: x["fp_bz_c1"], reverse=True)
        # Check rank under FP-only in Masked-DB + Injection
        rk_fp = None
        for rk, x in enumerate(merged_list[:25], start=1):
            if x["canon_ik14"] == gt_iks[i]:
                rk_fp = rk
                break
        masked_db_full_fp_ranks.append(rk_fp)

        short25 = merged_list[:25]
        masked_db_shortlists[mid] = short25

        s_set = cand_smiles_to_score.setdefault(mid, set())
        for x in dn_top25:
            s_set.add(x["canon_smiles"])
        for x in short25:
            s_set.add(x["canon_smiles"])

    cand_smiles_list_by_mid = {mid: sorted(s) for mid, s in cand_smiles_to_score.items() if mid in vg_by_mid}
    fiora_scores = run_live_fiora_v2_scores(vg_by_mid, cand_smiles_list_by_mid, device)
    glacier_scores = run_live_glacier_v2_scores(vg_by_mid, cand_smiles_list_by_mid, device)

    # Helper to compute Top-1/5/10/25/MRR@25 from ranked candidate lists
    def _eval_rankings(ranks_list: list[int | None], mask: np.ndarray | None = None) -> dict[str, Any]:
        idxs = np.arange(len(ranks_list)) if mask is None else np.where(mask)[0]
        if len(idxs) == 0:
            return {"n": 0}
        rs = [ranks_list[i] for i in idxs]
        return {
            "n": int(len(rs)),
            "top1": round(float(np.mean([1 if r == 1 else 0 for r in rs])), 4),
            "top5": round(float(np.mean([1 if (r is not None and r <= 5) else 0 for r in rs])), 4),
            "top10": round(float(np.mean([1 if (r is not None and r <= 10) else 0 for r in rs])), 4),
            "top25": round(float(np.mean([1 if (r is not None and r <= 25) else 0 for r in rs])), 4),
            "mrr25": round(float(np.mean([(1.0 / r) if (r is not None and r <= 25) else 0.0 for r in rs])), 4),
        }

    # Evaluate Pure Zero-DB Class-3 rescoring (on all n=250; for 9 mols without MS2 in vg, falls back to FP+Dec)
    ranks_pure = {k: [] for k in ("dec", "fp_ll", "fiora_v2", "glacier_v2", "full_c3_rerank")}
    ranks_masked = {k: [] for k in ("fp_only", "fiora_v2", "glacier_v2", "fp_plus_fiora_glacier")}

    for i, mid in enumerate(mol_ids):
        gt_ik = gt_iks[i]
        has_ms2 = mid in vg_by_mid

        # (1) Pure Zero-DB Class-3 Pool
        pool = pure_c3_pools[mid]
        if not pool:
            for k in ranks_pure:
                ranks_pure[k].append(None)
        else:
            ef_arr = np.array([1 if c["exact_in_form"] else 0 for c in pool], dtype=np.int32)
            dec_s = np.array([c["dec_lp"] for c in pool], dtype=np.float64)
            fpl_s = np.array([c["fp_ll"] for c in pool], dtype=np.float64)
            fio_s = np.array([fiora_scores.get((mid, c["canon_smiles"]), 0.0) for c in pool], dtype=np.float64)
            gla_s = np.array([glacier_scores.get((mid, c["canon_smiles"]), 0.0) for c in pool], dtype=np.float64)

            if has_ms2:
                comb_s = 0.35 * _zscore(fpl_s) + 0.20 * _zscore(dec_s) + 0.25 * _zscore(fio_s) + 0.20 * _zscore(gla_s)
            else:
                comb_s = 0.55 * _zscore(fpl_s) + 0.45 * _zscore(dec_s)

            for k, arr_s in [
                ("dec", dec_s),
                ("fp_ll", fpl_s),
                ("fiora_v2", fio_s if has_ms2 else fpl_s),
                ("glacier_v2", gla_s if has_ms2 else fpl_s),
                ("full_c3_rerank", comb_s),
            ]:
                order = sorted(range(len(pool)), key=lambda j: (ef_arr[j], arr_s[j]), reverse=True)
                rk_gt = None
                for rk, j in enumerate(order[:25], start=1):
                    if pool[j]["canon_ik14"] == gt_ik:
                        rk_gt = rk
                        break
                ranks_pure[k].append(rk_gt)

        # (2) Masked-DB + MSNovelist v2 Injection Pool (Top-25 shortlist rescored by FIORA v2 + GLACIER v2!)
        sh = masked_db_shortlists[mid]
        ranks_masked["fp_only"].append(masked_db_full_fp_ranks[i])
        if not sh:
            for k in ("fiora_v2", "glacier_v2", "fp_plus_fiora_glacier"):
                ranks_masked[k].append(None)
        else:
            fp_s = np.array([x["fp_bz_c1"] for x in sh], dtype=np.float64)
            fio_s = np.array([fiora_scores.get((mid, x["canon_smiles"]), 0.0) for x in sh], dtype=np.float64)
            gla_s = np.array([glacier_scores.get((mid, x["canon_smiles"]), 0.0) for x in sh], dtype=np.float64)
            if has_ms2:
                comb_m = 0.50 * _zscore(fp_s) + 0.28 * _zscore(fio_s) + 0.22 * _zscore(gla_s)
            else:
                comb_m = _zscore(fp_s)

            for k, arr_s in [
                ("fiora_v2", fio_s if has_ms2 else fp_s),
                ("glacier_v2", gla_s if has_ms2 else fp_s),
                ("fp_plus_fiora_glacier", comb_m),
            ]:
                order = sorted(range(len(sh)), key=lambda j: arr_s[j], reverse=True)
                rk_gt = None
                for rk, j in enumerate(order[:25], start=1):
                    if sh[j]["canon_ik14"] == gt_ik:
                        rk_gt = rk
                        break
                ranks_masked[k].append(rk_gt)

    has_ms2_mask = np.array([mid in vg_by_mid for mid in mol_ids], dtype=bool)
    miss1_mask = db_ranks_arr > 1
    miss5_mask = db_ranks_arr > 5
    miss25_mask = db_ranks_arr > 25

    class3_results = {
        "db_baseline_s2f_fpnet_f0": {
            "n": len(mol_ids),
            "top1": round(float((db_ranks_arr == 1).mean()), 4),
            "top5": round(float((db_ranks_arr <= 5).mean()), 4),
            "top25": round(float((db_ranks_arr <= 25).mean()), 4),
            "mrr25": round(float(np.mean([1.0 / r if r <= 25 else 0.0 for r in db_ranks])), 4),
            "n_miss_top1": int(miss1_mask.sum()),
            "n_miss_top5": int(miss5_mask.sum()),
            "n_miss_top25": int(miss25_mask.sum()),
        },
        "pure_zero_db_class3_n250": {k: _eval_rankings(v) for k, v in ranks_pure.items()},
        "pure_zero_db_class3_ms2_n241": {k: _eval_rankings(v, has_ms2_mask) for k, v in ranks_pure.items()},
        "masked_db_injection_n250": {k: _eval_rankings(v) for k, v in ranks_masked.items()},
        "masked_db_injection_ms2_n241": {k: _eval_rankings(v, has_ms2_mask) for k, v in ranks_masked.items()},
        "masked_db_by_mode_n250": {
            md: _eval_rankings(ranks_masked["fp_plus_fiora_glacier"], np.array([m == md for m in gt_modes]))
            for md in ("dual_mode", "pos_only", "neg_only")
        },
        "hard_db_misses_recovery_zero_db": {
            "db_miss_top1": {
                "fp_ll": _eval_rankings(ranks_pure["fp_ll"], miss1_mask),
                "full_c3_rerank": _eval_rankings(ranks_pure["full_c3_rerank"], miss1_mask),
            },
            "db_miss_top5": {
                "fp_ll": _eval_rankings(ranks_pure["fp_ll"], miss5_mask),
                "full_c3_rerank": _eval_rankings(ranks_pure["full_c3_rerank"], miss5_mask),
            },
            "db_miss_top25": {
                "fp_ll": _eval_rankings(ranks_pure["fp_ll"], miss25_mask),
                "full_c3_rerank": _eval_rankings(ranks_pure["full_c3_rerank"], miss25_mask),
            },
        },
    }

    print("\n--- Pure Zero-DB Class-3 Pool (Blind msbuddy + 3-Fam FP, B=64, n=250) ---", flush=True)
    for k, m in class3_results["pure_zero_db_class3_n250"].items():
        print(f"  {k:18s}: Top-1={m['top1']*100:5.2f}% | Top-5={m['top5']*100:5.2f}% | Top-25={m['top25']*100:5.2f}% | MRR@25={m['mrr25']:.4f}", flush=True)

    print("\n--- TRUE MASKED-DB Class-3 Simulation (True Mol Deleted from DB -> DB alone = 0.0000, n=250) ---", flush=True)
    for k, m in class3_results["masked_db_injection_n250"].items():
        print(f"  {k:22s}: Top-1={m['top1']*100:5.2f}% | Top-5={m['top5']*100:5.2f}% | Top-25={m['top25']*100:5.2f}% | MRR@25={m['mrr25']:.4f}", flush=True)

    print("\n--- Hardest DB Retrieval Misses Recovered by MSNovelist v2 (Zero-DB, Blind msbuddy, B=64) ---", flush=True)
    for sl_name, sl_d in class3_results["hard_db_misses_recovery_zero_db"].items():
        m = sl_d["full_c3_rerank"]
        print(f"  {sl_name:14s} (n={m['n']:3d}): Top-1={m['top1']*100:5.2f}% | Top-5={m['top5']*100:5.2f}% | Top-25={m['top25']*100:5.2f}% | MRR@25={m['mrr25']:.4f}", flush=True)

    # Save complete benchmark JSON
    payload = {
        "v2_ckpt": args.v2_ckpt,
        "v2_size_mb": round(v2_mb, 2),
        "v2_train_metrics": ck_v2["metrics"],
        "v1_ckpt": args.v1_ckpt,
        "leak_overlap": 0,
        "msbuddy_top1_acc": round(n_msb_ok / len(mol_ids), 4),
        "fp_blend_calibration_val_fold0_np": blend_cal,
        "v2_regimes": v2_regimes,
        "v1_regimes": v1_regimes,
        "class3_value_test": class3_results,
        "total_eval_sec": round(time.time() - t_all, 2),
    }
    with open(args.out_json, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[bench-v2] SAVED FULL BENCHMARK to {args.out_json} in {time.time() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
