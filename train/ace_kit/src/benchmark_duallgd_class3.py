#!/usr/bin/env python3
"""Move 5 (Ace v6) Class 3 De Novo Benchmark: msbuddy 2.1 + Spec2FP-Pro -> DualLGD FP2Mol -> FIORA-PosNeg.

Strictly CPU-only (CUDA_VISIBLE_DEVICES=""). Evaluates:
  1. Oracle-FP + Oracle-Formula sanity check (n=10, ELRT=50, K=8):
     - (1a) Leaked RDKit SMILES atom order (reproducing DualLGD paper's eval protocol)
     - (1b) Formula-only heteroatom-dispersed atom order (leak-free upper bound)
  2. Diagnostic (n=10, ELRT=50, K=8): Spec2FP-Pro predicted FP + leaked RDKit atom order
     (separating FP prediction noise from DualLGD's i<j node-order leakage)
  3. Full True Blind Class-3 End-to-End Pipeline (n=30 stratified val_enveda_np Fold-0 mols,
     ELRT=50, K=16, ZERO database lookup, ZERO leaked atom order):
     msbuddy 2.1.2 Top-1/Top-2 formulas + Spec2FP-Pro Fold-0 (inst_id=0, base_peak_log=-1.0 fix)
     -> DualLGD FP2Mol -> deduplicate by canon_ik14 -> rerank with Spec2FP-Pro 8,359-bit LL
     and FIORA-PosNeg Fold-0 (CPU).
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")
torch.set_num_threads(8)

sys.path.insert(0, "/workspace/casmi26/src")
sys.path.insert(0, "/workspace/casmi26/src/models")

import duallgd_fp2mol_infer as dl
import train_fiora_posneg as fiora_mod

ELECTRON_MASS = 0.000548579909
_MGEN_R2_4096 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
_MGEN_R2_2048 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
_MGEN_R3_2048 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048)
_RGEN_P6_2048 = rdFingerprintGenerator.GetRDKitFPGenerator(maxPath=6, fpSize=2048)


def compute_fp8359(smi: str) -> np.ndarray:
    bits = np.zeros(8359, dtype=np.float32)
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return bits
    bits[0:4096] = _MGEN_R2_4096.GetFingerprintAsNumPy(mol)
    bits[4096:6144] = _MGEN_R3_2048.GetFingerprintAsNumPy(mol)
    bits[6144:8192] = _RGEN_P6_2048.GetFingerprintAsNumPy(mol)
    maccs = MACCSkeys.GenMACCSKeys(mol)
    arr = np.zeros(167, dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(maccs, arr)
    bits[8192:8359] = arr
    return bits


def tanimoto_m2048(smi1: str, smi2: str) -> float:
    m1, m2 = Chem.MolFromSmiles(smi1), Chem.MolFromSmiles(smi2)
    if m1 is None or m2 is None:
        return 0.0
    return float(DataStructs.TanimotoSimilarity(_MGEN_R2_2048.GetFingerprint(m1), _MGEN_R2_2048.GetFingerprint(m2)))


def bernoulli_ll_8359(cand_bits: np.ndarray, pred_logits: np.ndarray) -> float:
    """Exact Bernoulli log-likelihood of candidate 8359-bit FP under Spec2FP-Pro logits."""
    z = pred_logits.astype(np.float64)
    # log sigmoid(z) = -log1p(exp(-z)), log(1 - sigmoid(z)) = -log1p(exp(z))
    log_p = -np.logaddexp(0.0, -z)
    log_1mp = -np.logaddexp(0.0, z)
    return float(np.sum(cand_bits * log_p + (1.0 - cand_bits) * log_1mp))


def build_hybrid_fp_batch(p2048: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Build K binary/in-distribution Morgan-2048 conditioning vectors from predicted probabilities."""
    rng = np.random.default_rng(seed)
    p = np.clip(p2048.astype(np.float32), 0.0, 1.0)
    ys = []
    # 25% deterministic @0.5, 25% deterministic @0.35, 50% Bernoulli(p)
    n50 = max(1, k // 4)
    n35 = max(1, k // 4)
    for _ in range(n50):
        ys.append((p >= 0.5).astype(np.float32))
    for _ in range(n35):
        ys.append((p >= 0.35).astype(np.float32))
    while len(ys) < k:
        ys.append((rng.random(2048) < p).astype(np.float32))
    return np.stack(ys[:k], axis=0)


def build_rdkit_order_X(smi: str, atom_decoder: list[str]) -> torch.Tensor:
    mol = Chem.MolFromSmiles(smi)
    a2i = {a: i for i, a in enumerate(atom_decoder)}
    idxs = [a2i[a.GetSymbol()] for a in mol.GetAtoms()]
    return F.one_hot(torch.tensor(idxs, dtype=torch.long), num_classes=len(atom_decoder)).float().unsqueeze(0)


def load_fiora_cpu():
    ck = torch.load(
        "/workspace/casmi26/checkpoints/fiora_posneg/fold0/fiora_posneg_fold0_fp16.pt",
        map_location="cpu",
        weights_only=False,
    )
    cfg = ck["config"]
    model = fiora_mod.FioraPosNegModel(**cfg)
    model.load_state_dict({k: v.float() for k, v in ck["state_dict"].items()}, strict=True)
    model.eval()
    return model


@torch.no_grad()
def score_candidates_with_fiora(
    fiora_model,
    cand_smiles: list[str],
    spec_rows: pd.DataFrame,
) -> np.ndarray:
    """Score candidate SMILES against all experimental MS2 spectra of a molecule using FIORA-PosNeg (CPU)."""
    n_cands = len(cand_smiles)
    if n_cands == 0 or len(spec_rows) == 0:
        return np.zeros(n_cands, dtype=np.float64)

    mfs = [fiora_mod.featurize_fiora_mol(s) for s in cand_smiles]
    # Prepare query spectra (up to 6 representative spectra per molecule for speed, covering distinct adducts/CEs)
    rows_use = spec_rows.head(6)
    q_specs = []
    for _, row in rows_use.iterrows():
        ad_str = fiora_mod.norm_adduct(row["adduct"])
        ad_id = fiora_mod.ADDUCT_TO_ID[ad_str]
        pos = row["ionization_mode"] == "positive"
        mz_arr = np.asarray(row["ms2_mzs"], dtype=np.float64)
        if pos:
            mz_arr = mz_arr - ELECTRON_MASS
        it_arr = np.asarray(row["ms2_normalized_intensities"], dtype=np.float64)
        # Keep top 128 peaks sorted by m/z
        if len(mz_arr) > 128:
            top = np.argsort(-it_arr)[:128]
            mz_arr, it_arr = mz_arr[top], it_arr[top]
        order = np.argsort(mz_arr)
        mz_arr, it_arr = mz_arr[order], it_arr[order]
        ce_list = row["collision_energy_ev"]
        if isinstance(ce_list, (list, np.ndarray)) and len(ce_list) > 0:
            ce = float(np.mean([float(x) for x in ce_list if x is not None]))
        else:
            ce = 30.0
        if not np.isfinite(ce) or ce <= 0:
            ce = 30.0
        q_specs.append((ad_id, 0, ce, mz_arr, it_arr))  # inst_id=0 (QTOF/timsTOF)

    scores = np.zeros(n_cands, dtype=np.float64)
    for ad_id, inst_id, ce, qmz, qit in q_specs:
        jobs = [(mf, ad_id, inst_id, ce) for mf in mfs]
        batch = fiora_mod.collate_fiora_items(jobs)
        out = fiora_model(batch)
        pred_mz = out["pred_mz"].numpy()
        pred_p = out["pred_probs"].numpy()
        valid_g = out["valid_gate"].numpy()
        for ci in range(n_cands):
            pmz, pit = fiora_mod.exact_spec_to_numpy_peaks(pred_mz[ci], pred_p[ci], valid_g[ci])
            scores[ci] += fiora_mod.exact_cosine_score_np(qmz, qit, pmz, pit)
    return scores / max(len(q_specs), 1)


def select_stratified_subset(gt: pd.DataFrame, allowed_atoms: set[str], n_target: int = 30) -> pd.DataFrame:
    df = gt.copy()
    df["mb"] = df["exact_mass"].apply(
        lambda m: "<300" if m < 300 else ("300-500" if m < 500 else ("500-750" if m < 750 else ">750"))
    )
    df["ok"] = df["canon_formula"].apply(
        lambda f: {el for el, _ in re.findall(r"([A-Z][a-z]?)(\d*)", f)}.issubset(allowed_atoms)
    )
    df = df[df["ok"] & (df["exact_mass"] < 750)].copy()

    rng = np.random.default_rng(2026)
    # 30 molecules: 15 dual_mode, 10 pos_only, 5 neg_only; 10 <300, 14 300-500, 6 500-750
    plan = [
        ("dual_mode", "<300", 5),
        ("dual_mode", "300-500", 7),
        ("dual_mode", "500-750", 3),
        ("pos_only", "<300", 3),
        ("pos_only", "300-500", 5),
        ("pos_only", "500-750", 2),
        ("neg_only", "<300", 2),
        ("neg_only", "300-500", 2),
        ("neg_only", "500-750", 1),
    ]
    picked = []
    for mode, mb, k in plan:
        pool = df[(df["mode_group"] == mode) & (df["mb"] == mb)].sort_values("molecule_id")
        take = min(k, len(pool))
        idxs = rng.choice(len(pool), size=take, replace=False)
        picked.append(pool.iloc[sorted(idxs)])
    return pd.concat(picked, ignore_index=True)


def eval_ranking_metrics(records: list[dict[str, Any]], score_key: str) -> dict[str, Any]:
    n = len(records)
    h1 = h5 = h25 = 0
    mrr25 = 0.0
    top1_tanis = []
    best_tanis = []
    for rec in records:
        cands = rec["unique_cands"]
        if not cands:
            top1_tanis.append(0.0)
            best_tanis.append(0.0)
            continue
        ranked = sorted(cands, key=lambda c: c[score_key], reverse=True)
        top1_tanis.append(ranked[0]["tanimoto_gt"])
        best_tanis.append(max(c["tanimoto_gt"] for c in ranked))
        rank_true = None
        for r_idx, c in enumerate(ranked[:25], start=1):
            if c["canon_ik14"] == rec["true_ik14"]:
                rank_true = r_idx
                break
        if rank_true is not None:
            mrr25 += 1.0 / rank_true
            if rank_true == 1:
                h1 += 1
            if rank_true <= 5:
                h5 += 1
            if rank_true <= 25:
                h25 += 1
    return {
        "n": n,
        "hit1": h1 / n,
        "hit5": h5 / n,
        "hit25": h25 / n,
        "mrr25": mrr25 / n,
        "mean_top1_tanimoto": float(np.mean(top1_tanis)),
        "mean_best_tanimoto": float(np.mean(best_tanis)),
    }


def main():
    t_global = time.perf_counter()
    eng = dl.DualLGDFP2MolEngine.from_bundle("/workspace/casmi26/external/duallgd/fp2mol_decoder_bundle.pt", device="cpu")
    fiora_model = load_fiora_cpu()

    spec_df = pq.read_table("/workspace/casmi26/data/cv_benchmark/val_enveda_np.parquet").to_pandas()
    gt = pq.read_table("/workspace/casmi26/data/cv_benchmark/val_enveda_np_gt.parquet").to_pandas()
    fp_data = np.load("/workspace/casmi26/external/duallgd/spec2fp_pro_fold0_val_enveda_np_m2048.npz", allow_pickle=True)
    msbuddy_data = json.load(open("/workspace/casmi26/external/duallgd/msbuddy_val_enveda_np.json"))

    mid_to_fp_idx = {str(m): i for i, m in enumerate(fp_data["molecule_ids"])}
    msb_preds = msbuddy_data["top10_preds_10_10_efix"]

    sub30 = select_stratified_subset(gt, set(eng.atom_decoder), n_target=30)
    # Pick 10-molecule subset for Oracle & diagnostic ablations (balanced across modes & mass)
    sub10 = sub30.groupby(["mode_group", "mb"], group_keys=False).head(1).reset_index(drop=True)
    if len(sub10) < 10:
        extra = sub30[~sub30["molecule_id"].isin(sub10["molecule_id"])].head(10 - len(sub10))
        sub10 = pd.concat([sub10, extra], ignore_index=True)
    sub10 = sub10.head(10).reset_index(drop=True)

    print(f"Stratified benchmark subset: n={len(sub30)} (Oracle/Diag n={len(sub10)})", flush=True)
    print("  sub30 by mode:", sub30["mode_group"].value_counts().to_dict(), flush=True)
    print("  sub30 by mass:", sub30["mb"].value_counts().to_dict(), flush=True)
    print(f"  sub30 heavy atoms: min={sub30.num_heavy_atoms.min()} med={sub30.num_heavy_atoms.median():.1f} max={sub30.num_heavy_atoms.max()}", flush=True)

    # ==========================================================================
    # EXPERIMENT 1: ORACLE SANITY CHECK (n=10, ELRT=50, K=8)
    #   (1a) Leaked RDKit SMILES order (matches DualLGD paper eval)
    #   (1b) Leak-free formula-only dispersed order
    # ==========================================================================
    print("\n=== EXP 1: ORACLE-FP + ORACLE-FORMULA SANITY CHECK (n=10, ELRT=50, K=8) ===", flush=True)
    exp1_results = {}
    for variant in ["leaked_rdkit_order", "formula_only_dispersed"]:
        t0 = time.perf_counter()
        v_cnt = tot_cnt = ef_cnt = hit_mols = 0
        best_ts = []
        per_mol = []
        for _, r in sub10.iterrows():
            mid = r["molecule_id"]
            fidx = mid_to_fp_idx[mid]
            y_true = fp_data["Y_true_2048"][fidx].astype(np.float32)
            X_ov = build_rdkit_order_X(r["canon_smiles"], eng.atom_decoder) if variant == "leaked_rdkit_order" else None
            tm = time.perf_counter()
            samps = eng.sample_from_formula_and_fp(
                r["canon_formula"], y_true, num_samples=8, elrt_steps=50,
                seed=100 + fidx, atom_order="dispersed", X_override=X_ov,
            )
            dtm = time.perf_counter() - tm
            valids = [s for s in samps if s["valid"]]
            v_cnt += len(valids); tot_cnt += len(samps)
            ef = sum(1 for s in valids if s["formula"] == r["canon_formula"])
            ef_cnt += ef
            nhit = sum(1 for s in valids if s["canon_ik14"] == r["canon_ik14"])
            hit_mols += int(nhit > 0)
            ts = [tanimoto_m2048(s["smiles"], r["canon_smiles"]) for s in valids]
            bt = max(ts) if ts else 0.0
            best_ts.append(bt)
            per_mol.append({
                "molecule_id": mid, "N": int(r["num_heavy_atoms"]), "mb": r["mb"], "mode": r["mode_group"],
                "sec": round(dtm, 2), "valid": len(valids), "exact_form": ef, "exact_ik14_hits": nhit, "best_tani": round(bt, 4),
            })
            print(f"  [{variant:22s}] {mid} (N={r.num_heavy_atoms:2d}, {r.mb:7s}, {dtm:5.1f}s): valid={len(valids)}/8 exactF={ef}/8 exact_ik14={nhit}/8 bestTani={bt:.3f}", flush=True)
        dt = time.perf_counter() - t0
        exp1_results[variant] = {
            "n": len(sub10), "valid_pct": v_cnt / tot_cnt, "exact_form_pct": ef_cnt / tot_cnt,
            "hit8": hit_mols / len(sub10), "mean_best_tani": float(np.mean(best_ts)),
            "total_sec": dt, "sec_per_mol": dt / len(sub10), "per_mol": per_mol,
        }
        print(f"  >> {variant}: valid={v_cnt/tot_cnt*100:.1f}% exactForm={ef_cnt/tot_cnt*100:.1f}% Exact canon_ik14 Hit@8={hit_mols}/{len(sub10)} ({hit_mols/len(sub10)*100:.0f}%) MeanBestTani={np.mean(best_ts):.4f} ({dt/len(sub10):.1f}s/mol)", flush=True)

    # ==========================================================================
    # EXPERIMENT 2: PREDICTED-FP + LEAKED RDKIT ORDER DIAGNOSTIC (n=10, ELRT=50, K=8)
    #   Compare continuous p2048 vs hybrid binary conditioning
    # ==========================================================================
    print("\n=== EXP 2: PREDICTED Spec2FP-Pro FP + LEAKED ORDER DIAGNOSTIC (n=10, ELRT=50, K=8) ===", flush=True)
    exp2_results = {}
    for fp_mode in ["continuous_prob", "hybrid_binary"]:
        v_cnt = tot_cnt = hit_mols = 0
        best_ts = []
        t0 = time.perf_counter()
        for _, r in sub10.iterrows():
            mid = r["molecule_id"]
            fidx = mid_to_fp_idx[mid]
            p2048 = fp_data["p2048_fix_or"][fidx].astype(np.float32)
            y_in = p2048 if fp_mode == "continuous_prob" else build_hybrid_fp_batch(p2048, 8, seed=300 + fidx)
            X_ov = build_rdkit_order_X(r["canon_smiles"], eng.atom_decoder)
            samps = eng.sample_from_formula_and_fp(
                r["canon_formula"], y_in, num_samples=8, elrt_steps=50,
                seed=300 + fidx, X_override=X_ov,
            )
            valids = [s for s in samps if s["valid"]]
            v_cnt += len(valids); tot_cnt += len(samps)
            nhit = sum(1 for s in valids if s["canon_ik14"] == r["canon_ik14"])
            hit_mols += int(nhit > 0)
            ts = [tanimoto_m2048(s["smiles"], r["canon_smiles"]) for s in valids]
            best_ts.append(max(ts) if ts else 0.0)
        dt = time.perf_counter() - t0
        exp2_results[fp_mode] = {
            "n": len(sub10), "valid_pct": v_cnt / tot_cnt, "hit8": hit_mols / len(sub10),
            "mean_best_tani": float(np.mean(best_ts)), "sec_per_mol": dt / len(sub10),
        }
        print(f"  [{fp_mode:16s}]: valid={v_cnt/tot_cnt*100:.1f}% Exact canon_ik14 Hit@8={hit_mols}/{len(sub10)} ({hit_mols/len(sub10)*100:.0f}%) MeanBestTani={np.mean(best_ts):.4f} ({dt/len(sub10):.1f}s/mol)", flush=True)

    best_fp_mode = "hybrid_binary" if exp2_results["hybrid_binary"]["mean_best_tani"] >= exp2_results["continuous_prob"]["mean_best_tani"] else "continuous_prob"
    print(f"Selected FP conditioning mode for Exp 3: {best_fp_mode}", flush=True)

    # ==========================================================================
    # EXPERIMENT 3: FULL TRUE BLIND CLASS-3 END-TO-END PIPELINE (n=30, ELRT=50, K=16)
    #   ZERO database lookup, ZERO leaked atom order!
    # ==========================================================================
    print(f"\n=== EXP 3: TRUE END-TO-END BLIND CLASS-3 PIPELINE (n={len(sub30)}, ELRT=50, K=16, {best_fp_mode}) ===", flush=True)
    records = []
    tot_samples = tot_valid = tot_exact_target_f = tot_exact_gt_f = 0
    gen_times = []
    fiora_times = []
    n_msb_top1 = n_msb_top2 = 0

    for i_mol, (_, r) in enumerate(sub30.iterrows(), start=1):
        mid = r["molecule_id"]
        fidx = mid_to_fp_idx[mid]
        p2048 = fp_data["p2048_fix_or"][fidx].astype(np.float32)
        logits_8359 = fp_data["fp_logits_fix"][fidx].astype(np.float32)

        # msbuddy Top-1 / Top-2 formula allocation (K=16 total)
        top_forms = msb_preds.get(mid, [])
        if not top_forms:
            form_alloc = []
        elif len(top_forms) == 1 or top_forms[0]["prob"] >= 0.85:
            form_alloc = [(top_forms[0]["formula"], top_forms[0]["prob"], 16)]
        else:
            form_alloc = [
                (top_forms[0]["formula"], top_forms[0]["prob"], 12),
                (top_forms[1]["formula"], top_forms[1]["prob"], 4),
            ]

        msb_f_list = [x["formula"] for x in top_forms]
        if msb_f_list and msb_f_list[0] == r["canon_formula"]:
            n_msb_top1 += 1
        if r["canon_formula"] in msb_f_list[:2]:
            n_msb_top2 += 1

        t_g0 = time.perf_counter()
        all_samps = []
        for fi, (f_pred, f_prob, k_alloc) in enumerate(form_alloc):
            y_in = p2048 if best_fp_mode == "continuous_prob" else build_hybrid_fp_batch(p2048, k_alloc, seed=500 + fidx * 10 + fi)
            samps = eng.sample_from_formula_and_fp(
                f_pred, y_in, num_samples=k_alloc, elrt_steps=50,
                seed=500 + fidx * 10 + fi, atom_order="dispersed",
            )
            for s in samps:
                s["target_formula"] = f_pred
                s["target_formula_prob"] = f_prob
            all_samps.extend(samps)
        dt_gen = time.perf_counter() - t_g0
        gen_times.append((int(r["num_heavy_atoms"]), dt_gen))

        valids = [s for s in all_samps if s["valid"]]
        tot_samples += len(all_samps)
        tot_valid += len(valids)
        tot_exact_target_f += sum(1 for s in valids if s["formula"] == s["target_formula"])
        tot_exact_gt_f += sum(1 for s in valids if s["formula"] == r["canon_formula"])

        # Deduplicate unique valid molecules by canon_ik14
        by_ik: dict[str, dict[str, Any]] = {}
        for s in valids:
            ik = s["canon_ik14"]
            if ik not in by_ik:
                by_ik[ik] = {
                    "canon_ik14": ik,
                    "smiles": s["smiles"],
                    "formula": s["formula"],
                    "count": 0,
                    "exact_target_formula": s["formula"] == s["target_formula"],
                    "target_formula_prob": s["target_formula_prob"],
                }
            by_ik[ik]["count"] += 1
            if s["formula"] == s["target_formula"]:
                by_ik[ik]["exact_target_formula"] = True

        unique_cands = list(by_ik.values())

        # Rerank with Spec2FP-Pro 8,359-bit LL & FIORA-PosNeg (CPU)
        t_f0 = time.perf_counter()
        if unique_cands:
            mol_specs = spec_df[spec_df["molecule_id"] == mid]
            fiora_scores = score_candidates_with_fiora(fiora_model, [c["smiles"] for c in unique_cands], mol_specs)
            p_norm = float(np.linalg.norm(p2048) + 1e-8)
            for ci, c in enumerate(unique_cands):
                fp8 = compute_fp8359(c["smiles"])
                m2 = _MGEN_R2_2048.GetFingerprintAsNumPy(Chem.MolFromSmiles(c["smiles"])).astype(np.float32)
                c["spec2fp_ll"] = bernoulli_ll_8359(fp8, logits_8359)
                c["m2048_cos"] = float(np.dot(m2, p2048) / ((np.linalg.norm(m2) + 1e-8) * p_norm))
                c["fiora_cos"] = float(fiora_scores[ci])
                c["tanimoto_gt"] = tanimoto_m2048(c["smiles"], r["canon_smiles"])
                c["freq_score"] = float(c["count"]) + 0.01 * c["m2048_cos"]
            # Z-score joint Spec2FP + FIORA (plus small formula-match bonus)
            lls = np.array([c["spec2fp_ll"] for c in unique_cands], dtype=np.float64)
            fis = np.array([c["fiora_cos"] for c in unique_cands], dtype=np.float64)
            z_ll = (lls - lls.mean()) / (lls.std() + 1e-6) if len(lls) > 1 else np.zeros_like(lls)
            z_fi = (fis - fis.mean()) / (fis.std() + 1e-6) if len(fis) > 1 else np.zeros_like(fis)
            for ci, c in enumerate(unique_cands):
                f_bon = 0.5 if c["exact_target_formula"] else 0.0
                c["joint_score"] = float(0.65 * z_ll[ci] + 0.35 * z_fi[ci] + f_bon)
        dt_fiora = time.perf_counter() - t_f0
        fiora_times.append(dt_fiora)

        best_t = max((c["tanimoto_gt"] for c in unique_cands), default=0.0)
        hit_any = any(c["canon_ik14"] == r["canon_ik14"] for c in unique_cands)
        top_j_t = max(unique_cands, key=lambda c: c["joint_score"])["tanimoto_gt"] if unique_cands else 0.0
        records.append({
            "molecule_id": mid, "mode_group": r["mode_group"], "mb": r["mb"],
            "N": int(r["num_heavy_atoms"]), "true_ik14": r["canon_ik14"], "true_formula": r["canon_formula"],
            "gen_sec": round(dt_gen, 2), "fiora_sec": round(dt_fiora, 2),
            "n_valid": len(valids), "n_unique": len(unique_cands),
            "hit_any": hit_any, "best_tani": round(best_t, 4), "top1_joint_tani": round(top_j_t, 4),
            "unique_cands": unique_cands,
        })
        print(
            f"  [{i_mol:2d}/{len(sub30)}] {mid} ({r.mode_group:9s}, {r.mb:7s}, N={r.num_heavy_atoms:2d}): "
            f"gen={dt_gen:5.1f}s fiora={dt_fiora:4.2f}s | valid={len(valids):2d}/16 uniq={len(unique_cands):2d} | "
            f"HIT={hit_any} top1Tani={top_j_t:.3f} bestTani={best_t:.3f}",
            flush=True,
        )

    # Aggregate Exp 3 metrics
    rerankers = {
        "freq_m2048": eval_ranking_metrics(records, "freq_score"),
        "spec2fp_ll": eval_ranking_metrics(records, "spec2fp_ll"),
        "fiora_cos": eval_ranking_metrics(records, "fiora_cos"),
        "joint_spec2fp_fiora": eval_ranking_metrics(records, "joint_score"),
    }
    by_mode = {}
    for mg in ["dual_mode", "pos_only", "neg_only"]:
        sub_r = [rec for rec in records if rec["mode_group"] == mg]
        if sub_r:
            by_mode[mg] = eval_ranking_metrics(sub_r, "joint_score")
    by_mass = {}
    for mb in ["<300", "300-500", "500-750"]:
        sub_r = [rec for rec in records if rec["mb"] == mb]
        if sub_r:
            by_mass[mb] = eval_ranking_metrics(sub_r, "joint_score")

    mean_gen_sec = float(np.mean([t for _, t in gen_times]))
    mean_fiora_sec = float(np.mean(fiora_times))
    summary = {
        "exp1_oracle_sanity_n10": exp1_results,
        "exp2_predfp_leaked_order_n10": exp2_results,
        "exp3_blind_class3_n30": {
            "n_mols": len(sub30),
            "fp_conditioning_mode": best_fp_mode,
            "msbuddy_top1_acc": n_msb_top1 / len(sub30),
            "msbuddy_top2_acc": n_msb_top2 / len(sub30),
            "valid_smiles_pct": tot_valid / max(tot_samples, 1),
            "exact_target_formula_pct": tot_exact_target_f / max(tot_samples, 1),
            "exact_gt_formula_pct": tot_exact_gt_f / max(tot_samples, 1),
            "mean_unique_valid_per_mol": float(np.mean([rec["n_unique"] for rec in records])),
            "rerankers": rerankers,
            "by_mode_joint": by_mode,
            "by_mass_joint": by_mass,
            "timing": {
                "mean_duallgd_cpu_sec_per_mol_K16": mean_gen_sec,
                "mean_fiora_cpu_sec_per_mol": mean_fiora_sec,
                "est_t4_sec_per_mol_K16_30x": mean_gen_sec / 30.0,
                "est_t4_100_class3_mols_sec_30x": (mean_gen_sec / 30.0) * 100.0,
                "gen_times_by_N": [{"N": n, "sec": round(t, 2)} for n, t in gen_times],
            },
        },
        "total_wall_sec": time.perf_counter() - t_global,
    }

    out_path = Path("/workspace/casmi26/external/duallgd/class3_benchmark_results.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n================ FINAL CLASS-3 SUMMARY ================", flush=True)
    print(f"Valid SMILES: {tot_valid}/{tot_samples} ({tot_valid/tot_samples*100:.1f}%) | Exact GT Formula: {tot_exact_gt_f}/{tot_samples} ({tot_exact_gt_f/tot_samples*100:.1f}%)", flush=True)
    for rk, m in rerankers.items():
        print(f"  {rk:20s}: Hit@1={m['hit1']*100:.1f}% Hit@5={m['hit5']*100:.1f}% Hit@25={m['hit25']*100:.1f}% MRR@25={m['mrr25']:.4f} | Top1Tani={m['mean_top1_tanimoto']:.4f} BestTani={m['mean_best_tanimoto']:.4f}", flush=True)
    print(f"CPU time/mol (K=16, ELRT=50): DualLGD={mean_gen_sec:.2f}s, FIORA={mean_fiora_sec:.2f}s | Est T4 100 Class-3 mols (~30x): {mean_gen_sec/30.0*100:.1f}s", flush=True)
    print(f"Saved full JSON to {out_path}", flush=True)


if __name__ == "__main__":
    main()
