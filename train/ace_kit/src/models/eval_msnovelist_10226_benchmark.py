#!/usr/bin/env python3
"""Brutally Honest Zero-Database De Novo Benchmark for MSNovelist-10226 on val_enveda_np (n=250).

Strictly 0%-leak verified against training molecules.
Evaluates:
  1. PRIMARY (Real Test-Time Input, ZERO DB): Oracle Exact Formula + Real Predicted Spec2FP-10226 v2 Fold-0 Probs (B=32 & B=64)
  2. ENSEMBLE FP (ZERO DB): Oracle Exact Formula + 50/50 Spec2FP-10226 v2 + UltraMS-10226 v2 Fold-0 Probs (B=32)
  3. BLIND FORMULA (ZERO DB): msbuddy 2.1 Top-1 Formula + Real Predicted Spec2FP-10226 v2 Fold-0 Probs (B=32)
  4. UPPER BOUND (Oracle GT FP + Exact Formula, B=32): Separates generator capacity from FP noise (vs DualLGD 0/16)

For each regime, reports:
  - Valid RDKit SMILES rate & Exact-Formula match rate
  - Zero-Database Exact canon_ik14 Recovery: Top-1, Top-5, Top-10, Top-25, MRR@25
    (both Pure Decoder Rank and Zero-DB Self-Consistency FP Reranked)
  - Mass bucket breakdown (<300, 300-500, 500-750, >750 Da) & Mode breakdown
  - Mean Max Tanimoto (Top-25) & Mean Top-1 Tanimoto (Morgan r=2, 2048-bit)
  - Exact RTX 5090 wall time & conservative T4-equivalent runtime estimate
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
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

sys.path.insert(0, "/workspace/casmi26/src")
sys.path.insert(0, "/workspace/casmi26/src/models")

from fp_10226_spec import compute_fp_10226, load_fp_bits, unpack_fp_10226
from metric import canonicalize_smiles_to_ik14
from prepare_msnovelist_10226_data import parse_formula_features
from train_msnovelist_10226 import MSNovelist10226

BENCH_DIR = "/workspace/casmi26/data/cv_benchmark"
DATA_DIR = "/workspace/casmi26/data/msnovelist_10226"
CKPT_PATH = "/workspace/casmi26/checkpoints/msnovelist_10226/best_ema_fp16.pt"
SPEC2FP_V2_NPZ = "/workspace/casmi26/checkpoints/spec2fp_10226_v2/fold0/oof_preds_val_enveda_np.npz"
ULTRAMS_V2_NPZ = "/workspace/casmi26/checkpoints/ultrams_10226_v2/fold0/oof_preds_val_enveda_np.npz"
MSBUDDY_JSON = "/workspace/casmi26/external/duallgd/msbuddy_val_enveda_np.json"

_MGEN_2048 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

ATOMIC_MASSES = {
    "C": 12.0000000, "H": 1.007825032, "N": 14.003074005, "O": 15.994914620,
    "P": 30.973761998, "S": 31.972071174, "F": 18.998403163, "Cl": 34.968852682,
    "Br": 78.9183376, "I": 126.9044719, "Si": 27.976926535, "B": 11.009305167, "Se": 79.9165218,
}


def mass_bucket(m: float) -> str:
    if m < 300.0:
        return "<300"
    if m < 500.0:
        return "300-500"
    if m < 750.0:
        return "500-750"
    return ">750"


def formula_exact_mass(formula: str) -> float:
    import re
    tot = 0.0
    for el, cnt in re.findall(r"([A-Z][a-z]?)(\d*)", formula):
        n = int(cnt) if cnt else 1
        tot += ATOMIC_MASSES.get(el, 12.0) * n
    return tot


def load_aligned_logits(npz_path: str, mol_ids: list[str]) -> np.ndarray:
    z = np.load(npz_path, allow_pickle=True)
    mids = [str(x) for x in z["molecule_ids"].tolist()]
    idx_map = {m: i for i, m in enumerate(mids)}
    order = np.array([idx_map[m] for m in mol_ids], dtype=np.int64)
    return z["fp_logits"][order].astype(np.float32)


def bernoulli_ll_10226(cand_bits: np.ndarray, pred_logits: np.ndarray) -> float:
    z = pred_logits.astype(np.float64)
    log_p = -np.logaddexp(0.0, -z)
    log_1mp = -np.logaddexp(0.0, z)
    return float(np.sum(cand_bits * log_p + (1.0 - cand_bits) * log_1mp))


def evaluate_regime(
    name: str,
    model: MSNovelist10226,
    vocab: list[str],
    bos_id: int,
    eos_id: int,
    pad_id: int,
    gt_df: pl.DataFrame,
    fp_probs_np: np.ndarray,
    fp_logits_for_rerank: np.ndarray | None,
    formulas_in: list[str],
    masses_in: np.ndarray,
    fp_bits: np.ndarray,
    device: torch.device,
    beam_size: int = 32,
    batch_size: int = 32,
    compute_fp_rerank: bool = True,
) -> dict[str, Any]:
    n = len(gt_df)
    ec_arr = np.zeros((n, 14), dtype=np.float32)
    dbe_arr = np.zeros(n, dtype=np.float32)
    for i, f in enumerate(formulas_in):
        ec, db = parse_formula_features(f)
        ec_arr[i] = ec
        dbe_arr[i] = db

    # Batched GPU beam search with exact timing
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

    # Decode & RDKit canonicalize + evaluate
    t_cpu0 = time.perf_counter()
    gt_iks = gt_df["canon_ik14"].to_list()
    gt_smis = gt_df["canon_smiles"].to_list()
    gt_forms = gt_df["canon_formula"].to_list()
    gt_masses = gt_df["exact_mass"].to_numpy()
    gt_modes = gt_df["mode_group"].to_list()
    gt_mols = [Chem.MolFromSmiles(s) for s in gt_smis]
    gt_mfps = [_MGEN_2048.GetFingerprint(m) if m is not None else None for m in gt_mols]

    # Flatten chunked seqs/scores
    seqs_list = []
    scores_list = []
    for sq, sc in zip(all_seqs, all_scores):
        for j in range(sq.shape[0]):
            seqs_list.append(sq[j])
            scores_list.append(sc[j])

    tot_beams = 0
    tot_valid = 0
    tot_exact_in_form = 0
    tot_exact_gt_form = 0
    top1_valid = 0
    top1_exact_in_form = 0
    mols_with_valid = 0
    mols_with_exact_form = 0

    mol_records = []
    for i in range(n):
        sq_i = seqs_list[i]
        sc_i = scores_list[i]
        in_form = formulas_in[i]
        gt_form = gt_forms[i]
        gt_ik = gt_iks[i]
        gt_mfp = gt_mfps[i]

        seen_ik: dict[str, dict[str, Any]] = {}
        has_valid = False
        has_ef = False

        for b in range(beam_size):
            tot_beams += 1
            toks = []
            for tid in sq_i[b][1:]:
                if tid == eos_id or tid == pad_id:
                    break
                toks.append(vocab[int(tid)])
            smi_raw = "".join(toks)
            mol = Chem.MolFromSmiles(smi_raw)
            if mol is None:
                continue
            tot_valid += 1
            has_valid = True
            if b == 0:
                top1_valid += 1
            ik14, csmi = canonicalize_smiles_to_ik14(smi_raw)
            if ik14 is None or csmi is None:
                continue
            cmol = Chem.MolFromSmiles(csmi)
            cform = rdMolDescriptors.CalcMolFormula(cmol) if cmol is not None else ""
            ef_in = (cform == in_form)
            ef_gt = (cform == gt_form)
            if ef_in:
                tot_exact_in_form += 1
                has_ef = True
                if b == 0:
                    top1_exact_in_form += 1
            if ef_gt:
                tot_exact_gt_form += 1

            dec_lp = float(sc_i[b])
            if ik14 not in seen_ik:
                tani = (
                    float(DataStructs.TanimotoSimilarity(_MGEN_2048.GetFingerprint(cmol), gt_mfp))
                    if (cmol is not None and gt_mfp is not None)
                    else 0.0
                )
                seen_ik[ik14] = {
                    "canon_ik14": ik14,
                    "canon_smiles": csmi,
                    "formula": cform,
                    "exact_in_form": ef_in,
                    "exact_gt_form": ef_gt,
                    "dec_lp": dec_lp,
                    "best_beam": b,
                    "tanimoto": tani,
                }
            else:
                if dec_lp > seen_ik[ik14]["dec_lp"]:
                    seen_ik[ik14]["dec_lp"] = dec_lp

        if has_valid:
            mols_with_valid += 1
        if has_ef:
            mols_with_exact_form += 1

        cands = list(seen_ik.values())

        # Pure decoder ranking: prioritize formula-matching candidates, then decoder log-prob
        cands_dec = sorted(cands, key=lambda c: (1 if c["exact_in_form"] else 0, c["dec_lp"]), reverse=True)

        # Optional Zero-DB Self-Consistency FP Reranking (using Spec2FP logits vs candidate's own RDKit FP)
        if compute_fp_rerank and fp_logits_for_rerank is not None and cands:
            z_i = fp_logits_for_rerank[i]
            for c in cands:
                fp_c = compute_fp_10226(c["canon_smiles"], fp_bits=fp_bits, packed=False)
                c["fp_ll"] = bernoulli_ll_10226(fp_c, z_i) if fp_c is not None else -1e9
            # Z-score blend within candidate set (purely self-contained, zero DB)
            if len(cands) > 1:
                lps = np.array([c["dec_lp"] for c in cands], dtype=np.float64)
                lls = np.array([c["fp_ll"] for c in cands], dtype=np.float64)
                z_lp = (lps - lps.mean()) / (lps.std() + 1e-6)
                z_ll = (lls - lls.mean()) / (lls.std() + 1e-6)
                for ci, c in enumerate(cands):
                    c["rerank_score"] = float(0.45 * z_lp[ci] + 0.55 * z_ll[ci])
            else:
                cands[0]["rerank_score"] = 0.0
            cands_fp = sorted(cands, key=lambda c: (1 if c["exact_in_form"] else 0, c["rerank_score"]), reverse=True)
            cands_ll_only = sorted(cands, key=lambda c: (1 if c["exact_in_form"] else 0, c["fp_ll"]), reverse=True)
        else:
            cands_fp = cands_dec
            cands_ll_only = cands_dec

        def _rank_stats(ranked: list[dict[str, Any]]) -> dict[str, Any]:
            top25 = ranked[:25]
            rank_gt = None
            for rk, c in enumerate(top25, start=1):
                if c["canon_ik14"] == gt_ik:
                    rank_gt = rk
                    break
            top1_t = top25[0]["tanimoto"] if top25 else 0.0
            max25_t = max((c["tanimoto"] for c in top25), default=0.0)
            return {
                "hit1": int(rank_gt == 1),
                "hit5": int(rank_gt is not None and rank_gt <= 5),
                "hit10": int(rank_gt is not None and rank_gt <= 10),
                "hit25": int(rank_gt is not None and rank_gt <= 25),
                "mrr25": (1.0 / rank_gt) if rank_gt is not None else 0.0,
                "top1_tani": top1_t,
                "max25_tani": max25_t,
            }

        mol_records.append(
            {
                "molecule_id": gt_df["molecule_id"][i],
                "mass": float(gt_masses[i]),
                "mb": mass_bucket(float(gt_masses[i])),
                "mode": gt_modes[i],
                "n_uniq_valid": len(cands),
                "n_uniq_ef": sum(1 for c in cands if c["exact_in_form"]),
                "dec": _rank_stats(cands_dec),
                "fp_blend": _rank_stats(cands_fp),
                "fp_ll_only": _rank_stats(cands_ll_only),
            }
        )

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
        "exact_in_formula_rate_all": round(tot_exact_in_form / max(tot_beams, 1), 4),
        "exact_in_formula_rate_of_valid": round(tot_exact_in_form / max(tot_valid, 1), 4),
        "exact_in_formula_rate_top1": round(top1_exact_in_form / n, 4),
        "exact_gt_formula_rate_all": round(tot_exact_gt_form / max(tot_beams, 1), 4),
        "pct_mols_with_valid": round(mols_with_valid / n, 4),
        "pct_mols_with_exact_form": round(mols_with_exact_form / n, 4),
        "mean_uniq_valid_per_mol": round(float(np.mean([r["n_uniq_valid"] for r in mol_records])), 2),
        "mean_uniq_exact_form_per_mol": round(float(np.mean([r["n_uniq_ef"] for r in mol_records])), 2),
        "decoder_rank": _agg(mol_records, "dec"),
        "fp_blend_rerank": _agg(mol_records, "fp_blend"),
        "fp_ll_only_rerank": _agg(mol_records, "fp_ll_only"),
        "by_mass_decoder": {
            mb: _agg([r for r in mol_records if r["mb"] == mb], "dec")
            for mb in ("<300", "300-500", "500-750", ">750")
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
    }
    return out


def print_regime_summary(res: dict[str, Any]) -> None:
    d = res["decoder_rank"]
    fb = res["fp_blend_rerank"]
    fl = res["fp_ll_only_rerank"]
    tm = res["timing"]
    print(f"\n================ {res['regime']} (B={res['beam_size']}, n={res['n_mols']}) ================")
    print(
        f"  Valid SMILES: all={res['valid_smiles_rate_all']*100:.1f}% top1={res['valid_smiles_rate_top1']*100:.1f}% | "
        f"Exact Formula: all={res['exact_in_formula_rate_all']*100:.1f}% (of valid={res['exact_in_formula_rate_of_valid']*100:.1f}%, "
        f"top1={res['exact_in_formula_rate_top1']*100:.1f}%, >=1 EF mols={res['pct_mols_with_exact_form']*100:.1f}%) | "
        f"Uniq valid={res['mean_uniq_valid_per_mol']:.1f}, Uniq EF={res['mean_uniq_exact_form_per_mol']:.1f}"
    )
    print(
        f"  [Decoder Rank ] Top-1={d['top1']*100:5.2f}% | Top-5={d['top5']*100:5.2f}% | Top-10={d['top10']*100:5.2f}% | "
        f"Top-25={d['top25']*100:5.2f}% | MRR@25={d['mrr25']:.4f} | Top1Tani={d['top1_tani']:.4f} | Max25Tani={d['max25_tani']:.4f}"
    )
    print(
        f"  [ZeroDB FP+Dec] Top-1={fb['top1']*100:5.2f}% | Top-5={fb['top5']*100:5.2f}% | Top-10={fb['top10']*100:5.2f}% | "
        f"Top-25={fb['top25']*100:5.2f}% | MRR@25={fb['mrr25']:.4f} | Top1Tani={fb['top1_tani']:.4f} | Max25Tani={fb['max25_tani']:.4f}"
    )
    print(
        f"  [ZeroDB FP LL ] Top-1={fl['top1']*100:5.2f}% | Top-5={fl['top5']*100:5.2f}% | Top-10={fl['top10']*100:5.2f}% | "
        f"Top-25={fl['top25']*100:5.2f}% | MRR@25={fl['mrr25']:.4f} | Top1Tani={fl['top1_tani']:.4f} | Max25Tani={fl['max25_tani']:.4f}"
    )
    print("  By Mass Bucket (ZeroDB FP+Dec):")
    for mb in ("<300", "300-500", "500-750", ">750"):
        bm = res["by_mass_fp_blend"][mb]
        if bm.get("n", 0) > 0:
            print(
                f"    {mb:7s} (n={bm['n']:3d}): Top-1={bm['top1']*100:5.1f}% Top-5={bm['top5']*100:5.1f}% "
                f"Top-10={bm['top10']*100:5.1f}% Top-25={bm['top25']*100:5.1f}% MRR@25={bm['mrr25']:.4f} Max25Tani={bm['max25_tani']:.3f}"
            )
    print(
        f"  Timing: RTX 5090={tm['gpu_rtx5090_total_sec']:.2f}s ({tm['gpu_rtx5090_ms_per_mol']:.1f} ms/mol) | "
        f"Est T4 100 Class-3 mols: {tm['est_t4_sec_per_100_mols_4x']:.1f}s–{tm['est_t4_sec_per_100_mols_6x']:.1f}s | "
        f"CPU postproc={tm['cpu_postproc_total_sec']:.1f}s"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default=CKPT_PATH)
    parser.add_argument("--out_json", type=str, default="/workspace/casmi26/checkpoints/msnovelist_10226/val_enveda_np_benchmark.json")
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # 1. Strict 0%-Leak Assertion
    gt_df = pl.read_parquet(os.path.join(BENCH_DIR, "val_enveda_np_gt.parquet"))
    train_df = pl.read_parquet(os.path.join(DATA_DIR, "molecules.parquet"), columns=["canon_ik14"])
    overlap = set(train_df["canon_ik14"].to_list()) & set(gt_df["canon_ik14"].to_list())
    assert len(overlap) == 0, f"FATAL LEAK: {len(overlap)} val_enveda_np molecules in train!"
    print(f"[eval] STRICT 0%-LEAK VERIFIED: train={len(train_df):,}, val_enveda_np={len(gt_df)}, overlap=0", flush=True)

    # 2. Load FP16 checkpoint strictly
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    model = MSNovelist10226(**ck["config"])
    model.load_state_dict(
        {k: v.float() if v.dtype == torch.float16 else v for k, v in ck["state_dict"].items()},
        strict=True,
    )
    model = model.to(device).eval()
    ckpt_mb = os.path.getsize(args.ckpt) / 1e6
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[eval] Loaded {args.ckpt} ({ckpt_mb:.2f} MB FP16, {n_params:,} params, best_epoch={ck['metrics'].get('epoch')})", flush=True)

    vocab = ck["vocab"]
    bos_id = int(ck["bos_id"])
    eos_id = int(ck["eos_id"])
    pad_id = int(ck["pad_id"])

    mol_ids = gt_df["molecule_id"].to_list()
    gt_forms = gt_df["canon_formula"].to_list()
    gt_masses = gt_df["exact_mass"].to_numpy().astype(np.float32)

    # Load real predicted logits from Spec2FP-10226 v2 Fold-0 and UltraMS-10226 v2 Fold-0
    z_s2f = load_aligned_logits(SPEC2FP_V2_NPZ, mol_ids)
    p_s2f = 1.0 / (1.0 + np.exp(-np.clip(z_s2f, -30.0, 30.0)))

    z_ums = load_aligned_logits(ULTRAMS_V2_NPZ, mol_ids)
    z_ens = 0.5 * z_s2f + 0.5 * z_ums
    p_ens = 1.0 / (1.0 + np.exp(-np.clip(z_ens, -30.0, 30.0)))

    # Load Oracle GT 10,226-bit FPs
    cat = pl.read_parquet(os.path.join(BENCH_DIR, "candidate_catalog.parquet"), columns=["canon_ik14"])
    cand_fp = np.load(os.path.join(BENCH_DIR, "cand_fp10226_packed.npy"), mmap_mode="r")
    ik_to_cidx = {ik: i for i, ik in enumerate(cat["canon_ik14"].to_list())}
    cidxs = np.array([ik_to_cidx[ik] for ik in gt_df["canon_ik14"].to_list()], dtype=np.int64)
    y_gt = unpack_fp_10226(cand_fp[cidxs], dtype=np.float32)

    fp_bits = load_fp_bits(verify_sha256=True)

    results: dict[str, Any] = {
        "ckpt_path": args.ckpt,
        "ckpt_size_mb": round(ckpt_mb, 2),
        "n_params": n_params,
        "train_metrics": ck["metrics"],
        "n_train_mols": len(train_df),
        "n_val_enveda_np": len(gt_df),
        "leak_overlap": 0,
        "regimes": {},
    }

    # Regime 1a: PRIMARY — Oracle Formula + Real Spec2FP-10226 v2 Fold-0 (B=32)
    r1 = evaluate_regime(
        "Spec2FP-10226 v2 Fold-0 + Oracle Formula (B=32)",
        model, vocab, bos_id, eos_id, pad_id, gt_df,
        p_s2f, z_s2f, gt_forms, gt_masses, fp_bits, device, beam_size=32, batch_size=32,
    )
    print_regime_summary(r1)
    results["regimes"]["spec2fp_v2_oracle_formula_b32"] = r1

    # Regime 1b: PRIMARY — Oracle Formula + Real Spec2FP-10226 v2 Fold-0 (B=64)
    r1b = evaluate_regime(
        "Spec2FP-10226 v2 Fold-0 + Oracle Formula (B=64)",
        model, vocab, bos_id, eos_id, pad_id, gt_df,
        p_s2f, z_s2f, gt_forms, gt_masses, fp_bits, device, beam_size=64, batch_size=16,
    )
    print_regime_summary(r1b)
    results["regimes"]["spec2fp_v2_oracle_formula_b64"] = r1b

    # Regime 2: Ensemble FP (Spec2FP-10226 v2 + UltraMS-10226 v2) + Oracle Formula (B=32)
    r2 = evaluate_regime(
        "Spec2FP+UltraMS v2 Ensemble Fold-0 + Oracle Formula (B=32)",
        model, vocab, bos_id, eos_id, pad_id, gt_df,
        p_ens, z_ens, gt_forms, gt_masses, fp_bits, device, beam_size=32, batch_size=32,
    )
    print_regime_summary(r2)
    results["regimes"]["ens_s2f_ums_oracle_formula_b32"] = r2

    # Regime 3: Blind msbuddy Top-1 Formula + Real Spec2FP-10226 v2 (B=32)
    if os.path.exists(MSBUDDY_JSON):
        msb = json.load(open(MSBUDDY_JSON))
        msb_preds = msb.get("top10_preds_10_10_efix", {})
        blind_forms = []
        blind_masses = np.copy(gt_masses)
        n_msb_match = 0
        for i, mid in enumerate(mol_ids):
            preds = msb_preds.get(mid, [])
            if preds:
                f1 = preds[0]["formula"]
                blind_forms.append(f1)
                blind_masses[i] = formula_exact_mass(f1)
                if f1 == gt_forms[i]:
                    n_msb_match += 1
            else:
                blind_forms.append("")
        print(f"\n[eval] msbuddy Top-1 formula accuracy on val_enveda_np: {n_msb_match}/{len(mol_ids)} ({n_msb_match/len(mol_ids)*100:.1f}%)")
        r3 = evaluate_regime(
            "BLIND msbuddy Top-1 Formula + Spec2FP-10226 v2 (B=32)",
            model, vocab, bos_id, eos_id, pad_id, gt_df,
            p_s2f, z_s2f, blind_forms, blind_masses, fp_bits, device, beam_size=32, batch_size=32,
        )
        r3["msbuddy_top1_formula_acc"] = round(n_msb_match / len(mol_ids), 4)
        print_regime_summary(r3)
        results["regimes"]["blind_msbuddy_spec2fp_v2_b32"] = r3

    # Regime 4: UPPER BOUND — Oracle GT FP + Oracle Formula (B=32)
    # Use sharp synthetic logits (+6/-6) for self-consistency reranking on Oracle GT FP
    z_gt_sharp = np.where(y_gt > 0.5, 6.0, -6.0).astype(np.float32)
    r4 = evaluate_regime(
        "UPPER BOUND: Oracle GT FP10226 + Oracle Formula (B=32)",
        model, vocab, bos_id, eos_id, pad_id, gt_df,
        y_gt, z_gt_sharp, gt_forms, gt_masses, fp_bits, device, beam_size=32, batch_size=32,
    )
    print_regime_summary(r4)
    results["regimes"]["oracle_gt_fp_formula_b32"] = r4

    with open(args.out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[eval] Saved full benchmark JSON to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
