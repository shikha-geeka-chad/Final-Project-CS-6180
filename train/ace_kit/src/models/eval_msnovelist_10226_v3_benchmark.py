#!/usr/bin/env python3
"""Head-to-Head Zero-Database & Masked-DB Class-3 Benchmark: MSNovelist-10226 v3 (Seed 1, Seed 2, 2-Seed Ensemble) vs v2.

Evaluates on 100% unseen val_enveda_np (n=250) with ZERO database lookup AND Masked-DB Class-3 (live FIORA v2 + GLACIER v2):
  1. MSNovelist v2 (baseline)
  2. MSNovelist v3 Seed 1
  3. MSNovelist v3 Seed 2
  4. MSNovelist v3 2-Seed Step-Wise Probability Ensemble (B=64: log(0.5*p1 + 0.5*p2) at every token step!)
  5. MSNovelist v3 2-Seed Beam Union (B=32 Seed1 + B=32 Seed2)
  6. Oracle GT FP10226 Upper Bound check (B=32) for zero catastrophic forgetting.
"""
from __future__ import annotations

import gc
import json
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
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

sys.path.insert(0, "/workspace/casmi26/src")
sys.path.insert(0, "/workspace/casmi26/src/models")

from eval_msnovelist_10226_benchmark import (
    BENCH_DIR,
    DATA_DIR,
    MSBUDDY_JSON,
    bernoulli_ll_10226,
    formula_exact_mass,
    load_aligned_logits,
    mass_bucket,
)
from eval_msnovelist_10226_v2_benchmark import (
    DATA_CACHE_F0,
    DRM_ENP_NPZ,
    FIORA_V2_CKPT,
    GLACIER_V2_CKPT,
    PANEL_LOGITS_PATH,
    S2F_ENP_NPZ,
    UMS_ENP_NPZ,
    V2_CKPT,
    _SMI_INFO_CACHE,
    _zscore,
    ensure_smis_processed,
    fit_leakfree_fp_blend_weights,
    load_msnovelist_fp16,
    run_regime_with_candidates,
)
from fp_10226_spec import load_fp_bits, unpack_fp_10226
from prepare_msnovelist_10226_data import parse_formula_features
from train_msnovelist_10226 import MSNovelist10226

V3_ROOT = "/workspace/casmi26/checkpoints/msnovelist_10226_v3"
V3_S1_CKPT = os.path.join(V3_ROOT, "seed1", "best_ema_fp16.pt")
V3_S2_CKPT = os.path.join(V3_ROOT, "seed2", "best_ema_fp16.pt")

_MGEN_2048 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


@torch.no_grad()
def beam_search_2seed(
    m1: MSNovelist10226,
    m2: MSNovelist10226,
    fp_prob: torch.Tensor,
    elem_counts: torch.Tensor,
    exact_mass: torch.Tensor,
    dbe: torch.Tensor,
    bos_id: int,
    eos_id: int,
    pad_id: int,
    beam_size: int = 64,
    max_len: int = 156,
    mode: str = "prob_avg",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact KV-cached 2-seed step-wise ensemble beam search."""
    device = fp_prob.device
    B = fp_prob.shape[0]
    K = beam_size
    V = m1.vocab_size

    mem1 = m1.encode_conditioning(fp_prob, elem_counts, exact_mass, dbe)
    mem2 = m2.encode_conditioning(fp_prob, elem_counts, exact_mass, dbe)
    mem1_e = mem1.unsqueeze(1).expand(B, K, -1, -1).reshape(B * K, mem1.shape[1], mem1.shape[2])
    mem2_e = mem2.unsqueeze(1).expand(B, K, -1, -1).reshape(B * K, mem2.shape[1], mem2.shape[2])
    mkvs1 = [l.project_memory_kv(mem1_e) for l in m1.dec_layers]
    mkvs2 = [l.project_memory_kv(mem2_e) for l in m2.dec_layers]

    seqs = torch.full((B, K, 1), bos_id, dtype=torch.long, device=device)
    beam_scores = torch.full((B, K), -1e9, dtype=torch.float32, device=device)
    beam_scores[:, 0] = 0.0
    finished = torch.zeros((B, K), dtype=torch.bool, device=device)

    kvc1: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(m1.dec_layers)
    kvc2: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(m2.dec_layers)
    cur_tok = seqs[:, :, -1].reshape(B * K, 1)

    for step in range(max_len):
        pos = torch.full((1,), step, dtype=torch.long, device=device)
        x1 = m1.tok_emb(cur_tok) + m1.pos_emb(pos).unsqueeze(0)
        nc1 = []
        for li, layer in enumerate(m1.dec_layers):
            x1, nc = layer(x1, mem_kv=mkvs1[li], self_kv_cache=kvc1[li])
            nc1.append(nc)
        l1 = m1.lm_head(m1.dec_norm_out(x1[:, -1, :])).float()

        x2 = m2.tok_emb(cur_tok) + m2.pos_emb(pos).unsqueeze(0)
        nc2 = []
        for li, layer in enumerate(m2.dec_layers):
            x2, nc = layer(x2, mem_kv=mkvs2[li], self_kv_cache=kvc2[li])
            nc2.append(nc)
        l2 = m2.lm_head(m2.dec_norm_out(x2[:, -1, :])).float()

        if mode == "prob_avg":
            lp1 = F.log_softmax(l1, dim=-1)
            lp2 = F.log_softmax(l2, dim=-1)
            log_probs = (torch.logaddexp(lp1, lp2) - np.log(2.0)).view(B, K, V)
        else:
            log_probs = F.log_softmax(0.5 * (l1 + l2), dim=-1).view(B, K, V)

        if finished.any():
            fin_mask = finished.unsqueeze(-1)
            pad_only = torch.full((1, 1, V), -1e9, dtype=torch.float32, device=device)
            pad_only[0, 0, pad_id] = 0.0
            log_probs = torch.where(fin_mask, pad_only, log_probs)

        cand_scores = beam_scores.unsqueeze(-1) + log_probs
        if step == 0:
            cand_scores = cand_scores[:, 0, :]
            top_scores, top_idx = torch.topk(cand_scores, k=min(K, V), dim=-1)
            if K > V:
                top_scores = torch.cat([top_scores, torch.full((B, K - V), -1e9, device=device)], dim=-1)
                top_idx = torch.cat([top_idx, torch.zeros((B, K - V), dtype=torch.long, device=device)], dim=-1)
            parent_beam = torch.zeros_like(top_idx)
            next_tok = top_idx
        else:
            flat = cand_scores.view(B, K * V)
            top_scores, top_idx = torch.topk(flat, k=K, dim=-1)
            parent_beam = top_idx // V
            next_tok = top_idx % V

        batch_offsets = (torch.arange(B, device=device) * K).unsqueeze(1)
        gather_flat = (batch_offsets + parent_beam).reshape(B * K)
        seqs = torch.gather(seqs, 1, parent_beam.unsqueeze(-1).expand(B, K, seqs.shape[2]))
        seqs = torch.cat([seqs, next_tok.unsqueeze(-1)], dim=-1)
        parent_fin = torch.gather(finished, 1, parent_beam)
        finished = parent_fin | ((~parent_fin) & (next_tok == eos_id))
        beam_scores = top_scores
        kvc1 = [(ck.index_select(0, gather_flat), cv.index_select(0, gather_flat)) for ck, cv in nc1]
        kvc2 = [(ck.index_select(0, gather_flat), cv.index_select(0, gather_flat)) for ck, cv in nc2]
        cur_tok = next_tok.reshape(B * K, 1)
        if finished.all():
            break

    return seqs, beam_scores


class _EnsembleWrapper:
    """Drop-in wrapper exposing `.beam_search(...)` so `run_regime_with_candidates` works identically."""

    def __init__(self, m1: MSNovelist10226, m2: MSNovelist10226, mode: str = "prob_avg") -> None:
        self.m1 = m1
        self.m2 = m2
        self.mode = mode

    def beam_search(
        self, fp_prob, elem_counts, exact_mass, dbe, bos_id, eos_id, pad_id, beam_size=64, max_len=156, length_penalty=0.0
    ):
        return beam_search_2seed(
            self.m1, self.m2, fp_prob, elem_counts, exact_mass, dbe,
            bos_id=bos_id, eos_id=eos_id, pad_id=pad_id, beam_size=beam_size, max_len=max_len, mode=self.mode,
        )


def eval_masked_db_class3(
    cands_list: list[list[dict[str, Any]]],
    mol_ids: list[str],
    gt_iks: list[str],
    gt_modes: list[str],
    db_pool_by_mid: dict[str, list[dict[str, Any]]],
    vg_by_mid: dict[str, Any],
    fiora_scores: dict[tuple[str, str], float],
    glacier_scores: dict[tuple[str, str], float],
) -> dict[str, Any]:
    """Evaluate exact Masked-DB Class-3 MRR@25 (true mol deleted from DB + de novo injected + live FIORA/GLACIER)."""
    mrr_fp, mrr_comb = [], []
    h1_comb = h5_comb = h25_comb = 0
    mrr_ms2 = []
    by_mode = {"dual_mode": [], "pos_only": [], "neg_only": []}

    for i, mid in enumerate(mol_ids):
        dn_cands = cands_list[i]
        dn_ef = [c for c in dn_cands if c["exact_in_form"]]
        dn_inject = dn_ef[:25] if dn_ef else dn_cands[:10]

        merged: dict[str, dict[str, Any]] = {}
        for d in db_pool_by_mid[mid]:
            merged[d["canon_ik14"]] = dict(d)
        for c in dn_inject:
            ik = c["canon_ik14"]
            if ik not in merged or c["fp_bz_c1"] > merged[ik]["fp_bz_c1"]:
                merged[ik] = {
                    "canon_ik14": ik,
                    "canon_smiles": c["canon_smiles"],
                    "fp_bz_c1": float(c["fp_bz_c1"]),
                    "fp_ll": float(c["fp_ll"]),
                    "source": "de_novo",
                }
        shortlist = sorted(merged.values(), key=lambda x: x["fp_bz_c1"], reverse=True)[:25]
        fp_rk = next((r for r, x in enumerate(shortlist, 1) if x["canon_ik14"] == gt_iks[i]), None)
        mrr_fp.append(1.0 / fp_rk if fp_rk is not None else 0.0)

        # Combine z(fp_bz_c1) + z(FIORA v2) + z(GLACIER v2) matching v2 benchmark
        bz_arr = np.array([x["fp_bz_c1"] for x in shortlist], dtype=np.float64)
        if mid in vg_by_mid:
            fi_arr = np.array([fiora_scores.get((mid, x["canon_smiles"]), 0.0) for x in shortlist], dtype=np.float64)
            gl_arr = np.array([glacier_scores.get((mid, x["canon_smiles"]), 0.0) for x in shortlist], dtype=np.float64)
            comb = 0.50 * _zscore(bz_arr) + 0.28 * _zscore(fi_arr) + 0.22 * _zscore(gl_arr)
        else:
            comb = _zscore(bz_arr)

        order = np.argsort(-comb)
        rk = next((r for r, idx in enumerate(order, 1) if shortlist[int(idx)]["canon_ik14"] == gt_iks[i]), None)
        rr = 1.0 / rk if rk is not None else 0.0
        mrr_comb.append(rr)
        if mid in vg_by_mid:
            mrr_ms2.append(rr)
        if rk == 1:
            h1_comb += 1
        if rk is not None and rk <= 5:
            h5_comb += 1
        if rk is not None:
            h25_comb += 1
        if gt_modes[i] in by_mode:
            by_mode[gt_modes[i]].append(rr)

    n = len(mol_ids)
    return {
        "n": n,
        "fp_only_mrr25": round(float(np.mean(mrr_fp)), 5),
        "comb_top1": round(h1_comb / n, 4),
        "comb_top5": round(h5_comb / n, 4),
        "comb_top25": round(h25_comb / n, 4),
        "comb_mrr25_n250": round(float(np.mean(mrr_comb)), 5),
        "comb_mrr25_n241_ms2": round(float(np.mean(mrr_ms2)), 5),
        "by_mode": {k: round(float(np.mean(v)), 5) for k, v in by_mode.items()},
    }


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda:0")
    fp_bits = load_fp_bits(verify_sha256=True)

    gt_df = pl.read_parquet(os.path.join(BENCH_DIR, "val_enveda_np_gt.parquet"))
    mol_ids = gt_df["molecule_id"].to_list()
    gt_iks = gt_df["canon_ik14"].to_list()
    gt_modes = gt_df["mode_group"].to_list()
    gt_forms = gt_df["canon_formula"].to_list()
    gt_masses = gt_df["exact_mass"].to_numpy().astype(np.float32)

    msb = json.load(open(MSBUDDY_JSON))
    msb_preds = msb.get("top10_preds_10_10_efix", {})
    blind_forms = []
    blind_masses = np.copy(gt_masses)
    for i, mid in enumerate(mol_ids):
        pr = msb_preds.get(mid, [])
        if pr:
            f1 = pr[0]["formula"]
            blind_forms.append(f1)
            blind_masses[i] = formula_exact_mass(f1)
        else:
            blind_forms.append("")

    blend_w = fit_leakfree_fp_blend_weights(device)
    w3 = blend_w["ens3_s2f_ums_drm"]["weights"]
    b3 = blend_w["ens3_s2f_ums_drm"]["bias"]

    z_s2f = np.clip(load_aligned_logits(S2F_ENP_NPZ, mol_ids), -25.0, 25.0)
    z_ums = np.clip(load_aligned_logits(UMS_ENP_NPZ, mol_ids), -25.0, 25.0)
    z_drm = np.clip(load_aligned_logits(DRM_ENP_NPZ, mol_ids), -25.0, 25.0)
    z_ens3 = (w3[0] * z_s2f + w3[1] * z_ums + w3[2] * z_drm + b3).astype(np.float32)
    p_ens3 = (1.0 / (1.0 + np.exp(-np.clip(z_ens3, -25.0, 25.0)))).astype(np.float32)

    cat = pl.read_parquet(os.path.join(BENCH_DIR, "candidate_catalog.parquet"), columns=["canon_ik14"])
    cand_fp = np.load(os.path.join(BENCH_DIR, "cand_fp10226_packed.npy"), mmap_mode="r")
    ik2c = {ik: i for i, ik in enumerate(cat["canon_ik14"].to_list())}
    p_oracle = unpack_fp_10226(cand_fp[np.array([ik2c[ik] for ik in gt_iks])], dtype=np.float32)
    z_oracle = np.where(p_oracle > 0.5, 10.0, -10.0).astype(np.float32)

    m_v2, ck_v2 = load_msnovelist_fp16(V2_CKPT, device)
    m_s1, ck_s1 = load_msnovelist_fp16(V3_S1_CKPT, device)
    m_s2, ck_s2 = load_msnovelist_fp16(V3_S2_CKPT, device)

    vocab = ck_v2["vocab"]
    bos_id, eos_id, pad_id = int(ck_v2["bos_id"]), int(ck_v2["eos_id"]), int(ck_v2["pad_id"])

    regimes: dict[str, Any] = {}
    cands_map: dict[str, list[list[dict[str, Any]]]] = {}

    from eval_msnovelist_10226_v2_benchmark import print_summary
    for key, label, mdl, p_in, z_in, f_in, m_in, B_sz, bs_sz in [
        ("v2_ens3_blind_b64", "v2 | 3-Fam F0 + BLIND msbuddy (B=64)", m_v2, p_ens3, z_ens3, blind_forms, blind_masses, 64, 16),
        ("v3_s1_ens3_blind_b64", "v3 Seed1 | 3-Fam F0 + BLIND msbuddy (B=64)", m_s1, p_ens3, z_ens3, blind_forms, blind_masses, 64, 16),
        ("v3_s2_ens3_blind_b64", "v3 Seed2 | 3-Fam F0 + BLIND msbuddy (B=64)", m_s2, p_ens3, z_ens3, blind_forms, blind_masses, 64, 16),
        ("v3_ens_prob_blind_b64", "v3 2-Seed ProbAvg | 3-Fam F0 + BLIND (B=64)", _EnsembleWrapper(m_s1, m_s2, "prob_avg"), p_ens3, z_ens3, blind_forms, blind_masses, 64, 16),
        ("v3_ens_logit_blind_b64", "v3 2-Seed LogitAvg | 3-Fam F0 + BLIND (B=64)", _EnsembleWrapper(m_s1, m_s2, "logit_avg"), p_ens3, z_ens3, blind_forms, blind_masses, 64, 16),
        ("v3_s1_oracle_b32", "v3 Seed1 | Oracle GT FP (B=32)", m_s1, p_oracle, z_oracle, gt_forms, gt_masses, 32, 32),
        ("v3_s2_oracle_b32", "v3 Seed2 | Oracle GT FP (B=32)", m_s2, p_oracle, z_oracle, gt_forms, gt_masses, 32, 32),
    ]:
        r, cands = run_regime_with_candidates(
            label, mdl, vocab, bos_id, eos_id, pad_id, gt_df, p_in, z_in, f_in, m_in, fp_bits, device, B_sz, bs_sz, return_cands=True
        )
        regimes[key] = r
        if cands is not None:
            cands_map[key] = cands
        print_summary(r)

    del m_v2, m_s1, m_s2
    torch.cuda.empty_cache()

    # Build Masked-DB Class-3 pool & run live FIORA v2 + GLACIER v2 on union of all candidates!
    vc = pl.read_parquet(
        os.path.join(BENCH_DIR, "val_candidates.parquet"),
        columns=["val_name", "molecule_id", "cand_idx", "canon_ik14", "canon_smiles"],
    ).filter(pl.col("val_name") == "val_enveda_np")
    by_mol = vc.partition_by("molecule_id", as_dict=True, maintain_order=True)

    db_pool_by_mid: dict[str, list[dict[str, Any]]] = {}
    for i, mid in enumerate(mol_ids):
        mdf = by_mol[(mid,)]
        c_idxs = mdf["cand_idx"].to_numpy().astype(np.int64)
        c_iks = mdf["canon_ik14"].to_list()
        c_smis = mdf["canon_smiles"].to_list()
        c_fp = unpack_fp_10226(cand_fp[c_idxs], dtype=np.float32)
        sc_bz = (c_fp @ (z_ens3[i] + 1.0)).astype(np.float64)
        z_i64 = z_ens3[i].astype(np.float64)
        lp_i = -np.logaddexp(0.0, -z_i64)
        l1mp_i = -np.logaddexp(0.0, z_i64)
        sc_ll = (c_fp.astype(np.float64) @ (lp_i - l1mp_i)) + float(np.sum(l1mp_i))
        decoys = []
        for j in range(len(c_idxs)):
            if c_iks[j] == gt_iks[i]:
                continue
            decoys.append({
                "canon_ik14": c_iks[j],
                "canon_smiles": c_smis[j],
                "fp_bz_c1": float(sc_bz[j]),
                "fp_ll": float(sc_ll[j]),
            })
        db_pool_by_mid[mid] = decoys

    # Collect union of SMILES needed for live FIORA v2 & GLACIER v2 across all 5 blind regimes
    gc.disable()
    with open(DATA_CACHE_F0, "rb") as f:
        dc0 = pickle.load(f)
    gc.enable()
    vg_by_mid = {str(g[0]): g for g in dc0["vg_enveda_np"]}
    del dc0
    gc.collect()

    blind_keys = [
        "v2_ens3_blind_b64", "v3_s1_ens3_blind_b64", "v3_s2_ens3_blind_b64",
        "v3_ens_prob_blind_b64", "v3_ens_logit_blind_b64",
    ]
    smiles_by_mid: dict[str, set[str]] = {mid: set() for mid in mol_ids}
    for bk in blind_keys:
        for i, mid in enumerate(mol_ids):
            if mid not in vg_by_mid:
                continue
            dn_cands = cands_map[bk][i]
            dn_ef = [c for c in dn_cands if c["exact_in_form"]]
            dn_inj = dn_ef[:25] if dn_ef else dn_cands[:10]
            merged = {d["canon_ik14"]: d for d in db_pool_by_mid[mid]}
            for c in dn_inj:
                ik = c["canon_ik14"]
                if ik not in merged or c["fp_bz_c1"] > merged[ik]["fp_bz_c1"]:
                    merged[ik] = {"canon_ik14": ik, "canon_smiles": c["canon_smiles"], "fp_bz_c1": float(c["fp_bz_c1"])}
            sl = sorted(merged.values(), key=lambda x: x["fp_bz_c1"], reverse=True)[:25]
            for x in sl:
                smiles_by_mid[mid].add(x["canon_smiles"])

    # Score live FIORA v2 Fold 0 + GLACIER v2 Fold 0 on the union
    from eval_msnovelist_10226_v2_benchmark import run_live_fiora_v2_scores, run_live_glacier_v2_scores
    cand_smiles_list_by_mid = {mid: sorted(s) for mid, s in smiles_by_mid.items() if mid in vg_by_mid and s}
    fiora_sc = run_live_fiora_v2_scores(vg_by_mid, cand_smiles_list_by_mid, device)
    glacier_sc = run_live_glacier_v2_scores(vg_by_mid, cand_smiles_list_by_mid, device)

    masked_db_results = {}
    for bk in blind_keys:
        res_c3 = eval_masked_db_class3(
            cands_map[bk], mol_ids, gt_iks, gt_modes, db_pool_by_mid, vg_by_mid, fiora_sc, glacier_sc
        )
        masked_db_results[bk] = res_c3
        print(f"[Masked-DB C3 | {bk:24s}] {res_c3}", flush=True)

    out = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "blend_weights": blend_w,
        "zero_db_regimes": regimes,
        "masked_db_class3": masked_db_results,
        "wall_sec": round(time.time() - t0, 1),
    }
    out_p = os.path.join(V3_ROOT, "val_enveda_np_v3_benchmark.json")
    with open(out_p, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[DONE] Saved MSNovelist v3 vs v2 benchmark to {out_p} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
