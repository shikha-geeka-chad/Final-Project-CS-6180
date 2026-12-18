#!/usr/bin/env python3
"""Train 5-Fold All-Polarity 100% ZERO-FP Ace-FragCross-GNN across GPUs 0..4 in parallel.

Strict 0%-Leakage & Zero-Formula-Shortcut Guarantees (asserted per fold at startup):
  - `heldout_foldk_ik14` = all molecules with `fold == k` OR `is_enveda_np == True`
    OR present in `val_enveda_np_gt.parquet` / `val_fold{k}_*_gt.parquet`.
  - 0% overlap between training targets/decoys and `heldout_foldk_ik14` / `val_enveda_np`!
  - STRICT same-formula isomers ONLY in every candidate set (zero cross-formula decoys!).
  - ZERO fingerprints (no Morgan/MACCS/FP10226), ZERO ExactMolWt / atom-count shortcuts!

Multi-Spectrum + Variable-K Set Training:
  - Each batch contains `B = 128` query molecules, stratified across all 4 CASMI regimes:
      * 30% Neg-only / Dual-mode Neg bags (with 50% forced Neg-only for sharp `neg_only`!)
      * 20% Non-[M+H]+ / Na/K / NH4 / -H2O rare-adduct bags (50% forced rare-adduct-only!)
      * 20% Dual-mode Pos+Neg multi-spectrum bags
      * 30% General Pos / Multi-CE bags
  - Up to `M_max = 4` spectra per query molecule (randomly subsampling `1..4` spectra so BOTH
    single-spectrum AND multi-spectrum queries are calibrated!).
  - Variable candidate set size `K_eff` randomly sampled in `[8, 24]` (with exact same-formula
    isomers) so the Stage-2 Candidate-Set Isomer-Diff Transformer generalizes seamlessly to
    `K = 2..25` on CASMI `clean464` and `test.parquet`!
  - Dual Loss:
      `1.0 * CE(Stage2_set_scores) + 0.5 * CE(Stage1_mol_scores) + 0.25 * CE(Stage1_per_spec_scores) + 0.02 * slot_ortho_loss`
  - Fast `_foreach_lerp_` EMA + AdamW (`fused=True`) + Cosine LR + BF16 AMP on GPUs 0..4!
"""

from __future__ import annotations

import argparse
import copy
import glob
import json
import math
import multiprocessing as mp
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from numba import njit

ROOT = Path("/workspace/casmi26")
MSALIGN_CACHE = ROOT / "data" / "msalign_cache"
FRAGCROSS_CACHE = ROOT / "data" / "fragcross_cache"
BENCH_DIR = ROOT / "data" / "cv_benchmark"
CKPT_ROOT = ROOT / "checkpoints" / "ace_fragcross_gnn"
CKPT_ROOT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "submit"))
from ace_fragcross_ext import (
    AceFragCrossGNN,
    collate_csr_slice,
    save_fragcross_fold_fp16,
)

GPUS = [0, 1, 2, 3, 4]  # STRICT GPU ISOLATION: NEVER touch GPU 5, 6, or 7!


class FastModelEMA:
    """Zero-overhead EMA using fused `torch._foreach_lerp_` with warmup decay."""

    def __init__(self, model: nn.Module, decay: float = 0.995) -> None:
        self.decay = decay
        self.updates = 0
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.ema_params = [p for p in self.ema.parameters() if p.is_floating_point()]
        self.src_params = [p for p in model.parameters() if p.is_floating_point()]

    @torch.no_grad()
    def update(self) -> None:
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        torch._foreach_lerp_(self.ema_params, self.src_params, 1.0 - d)


@njit(cache=True)
def _sample_same_formula_var_k_numba(
    target_uids: np.ndarray,
    mol_fid: np.ndarray,
    f_offsets: np.ndarray,
    f_uids: np.ndarray,
    k_max: int,
    k_effs: np.ndarray,
    seed_arr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample STRICTLY same-formula isomers up to per-row `k_effs[i] <= k_max`; target always at col 0."""
    bs = len(target_uids)
    out = np.zeros((bs, k_max), dtype=np.int32)
    mask = np.zeros((bs, k_max), dtype=np.bool_)
    for i in range(bs):
        u = int(target_uids[i])
        out[i, 0] = u
        mask[i, 0] = True
        need = int(k_effs[i]) - 1
        if need <= 0:
            continue
        fi = int(mol_fid[u])
        if fi < 0:
            continue
        lo = int(f_offsets[fi])
        hi = int(f_offsets[fi + 1])
        cnt = hi - lo
        if cnt <= 1:
            continue
        filled = 0
        s = int(seed_arr[i])
        if cnt - 1 >= need:
            start = s % cnt
            stride = 1 + ((s >> 11) % max(1, min(cnt - 1, 17)))
            idx = start
            tries = 0
            while filled < need and tries < cnt * 2:
                cand = int(f_uids[lo + idx])
                if cand != u:
                    out[i, 1 + filled] = cand
                    mask[i, 1 + filled] = True
                    filled += 1
                idx += stride
                if idx >= cnt:
                    idx -= cnt
                    if idx == start:
                        idx = (idx + 1) % cnt
                        start = idx
                tries += 1
        else:
            for j in range(lo, hi):
                cand = int(f_uids[j])
                if cand != u:
                    out[i, 1 + filled] = cand
                    mask[i, 1 + filled] = True
                    filled += 1
                    if filled == need:
                        break
    return out, mask


class StrictSameFormulaSampler:
    """Strict 0%-leak same-formula-only decoy sampler (ZERO cross-formula decoys, ZERO heldout leaks!)."""

    def __init__(
        self,
        mol_fid: np.ndarray,
        f_offsets: np.ndarray,
        f_uids: np.ndarray,
        heldout_mask: np.ndarray,
        seed: int = 42,
    ) -> None:
        self.mol_fid = mol_fid.astype(np.int32)
        rng_init = np.random.default_rng(seed + 999)

        n_f = len(f_offsets) - 1
        new_offs = np.zeros(n_f + 1, dtype=np.int32)
        kept_chunks = []
        cur = 0
        for fi in range(n_f):
            lo, hi = int(f_offsets[fi]), int(f_offsets[fi + 1])
            arr = f_uids[lo:hi]
            arr = arr[~heldout_mask[arr]]
            if len(arr) > 1:
                arr = arr.copy()
                rng_init.shuffle(arr)
            kept_chunks.append(arr)
            cur += len(arr)
            new_offs[fi + 1] = cur
        self.f_offsets = new_offs
        self.f_uids = np.concatenate(kept_chunks).astype(np.int32) if kept_chunks else np.zeros(0, dtype=np.int32)
        self.f_counts = np.diff(self.f_offsets)
        assert not heldout_mask[self.f_uids].any(), "CRITICAL LEAK in formula decoy pool!"
        self.rng = np.random.default_rng(seed)

    def n_same_formula(self, uids: np.ndarray) -> np.ndarray:
        fids = self.mol_fid[uids]
        return np.where(fids >= 0, self.f_counts[np.maximum(fids, 0)], 0)

    def sample_batch(
        self,
        target_uids: np.ndarray,
        k_max: int = 24,
        k_min: int = 8,
    ) -> tuple[np.ndarray, np.ndarray]:
        bs = len(target_uids)
        # 50% full k_max for maximum contrastive hardness, 50% uniform [k_min, k_max] for K-invariance!
        k_effs = np.where(
            self.rng.random(bs) < 0.50,
            k_max,
            self.rng.integers(k_min, k_max + 1, size=bs),
        ).astype(np.int32)
        seeds = self.rng.integers(0, 1 << 30, size=bs, dtype=np.int64)
        return _sample_same_formula_var_k_numba(
            target_uids.astype(np.int32),
            self.mol_fid,
            self.f_offsets,
            self.f_uids,
            k_max,
            k_effs,
            seeds,
        )


def build_val_fold_same_formula_eval(
    fold: int,
    mol_fold: np.ndarray,
    mol_is_enp: np.ndarray,
    mol_fid: np.ndarray,
    f_offsets: np.ndarray,
    f_uids: np.ndarray,
    spec_mol_uids: np.ndarray,
    spec_polarity: np.ndarray,
    spec_adduct_id: np.ndarray,
    max_val_mols: int = 1200,
    max_cands: int = 25,
) -> dict[str, Any]:
    """Deterministic stratified fold-k validation strictly on EXACT same-formula isomers (>= 8 cands)."""
    rng = np.random.default_rng(2000 + fold)
    f_cnt = np.diff(f_offsets)
    by_uid: dict[int, list[int]] = defaultdict(list)
    for si, u in enumerate(spec_mol_uids.tolist()):
        if mol_fold[u] == fold and not mol_is_enp[u]:
            fi = int(mol_fid[u])
            if fi >= 0 and int(f_cnt[fi]) >= 8:
                by_uid[u].append(si)

    strata: dict[str, list[int]] = {"neg_only": [], "dual_mode": [], "na_k": [], "pos_only": []}
    for u, sidxs in by_uid.items():
        pols = spec_polarity[sidxs]
        ads = spec_adduct_id[sidxs]
        has_p = bool((pols == 1).any())
        has_n = bool((pols == 0).any())
        if has_p and has_n:
            strata["dual_mode"].append(u)
        elif has_n:
            strata["neg_only"].append(u)
        elif bool(((ads == 4) | (ads == 5)).any()):
            strata["na_k"].append(u)
        else:
            strata["pos_only"].append(u)

    chosen_uids: list[int] = []
    chosen_modes: list[str] = []
    quota = max_val_mols // 4
    for mode in ("neg_only", "dual_mode", "na_k", "pos_only"):
        lst = sorted(strata[mode])
        sel = rng.choice(lst, size=quota, replace=False).tolist() if len(lst) > quota else lst
        chosen_uids.extend(sel)
        chosen_modes.extend([mode] * len(sel))

    val_cands: list[np.ndarray] = []
    val_sidxs: list[list[int]] = []
    for u in chosen_uids:
        val_sidxs.append(by_uid[u][:6])
        fi = int(mol_fid[u])
        lo, hi = int(f_offsets[fi]), int(f_offsets[fi + 1])
        pool = f_uids[lo:hi]
        pool = pool[pool != u]
        need = max_cands - 1
        if len(pool) > need:
            pool = pool[rng.choice(len(pool), size=need, replace=False)]
        val_cands.append(np.concatenate([np.array([u], dtype=np.int32), pool.astype(np.int32)]))

    return {"uids": np.array(chosen_uids, dtype=np.int32), "modes": chosen_modes, "sidxs": val_sidxs, "cands": val_cands}


@torch.inference_mode()
def evaluate_on_val_pack(
    model: AceFragCrossGNN,
    val_pack: dict[str, Any],
    csr: dict[str, np.ndarray],
    spec_mz64: np.ndarray,
    spec_it64: np.ndarray,
    spec_prec_mz: np.ndarray,
    spec_adduct_id: np.ndarray,
    spec_polarity: np.ndarray,
    spec_ce_ev: np.ndarray,
    spec_ce_merged: np.ndarray,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    flat_cands = np.unique(np.concatenate(val_pack["cands"]))
    c_lut = {int(u): i for i, u in enumerate(flat_cands.tolist())}
    flat_sidxs = sorted(set(si for sl in val_pack["sidxs"] for si in sl))
    s_lut = {int(si): i for i, si in enumerate(flat_sidxs)}

    # 1. Encode all unique validation candidate graphs
    hf_list, gm_list = [], []
    for s in range(0, len(flat_cands), 1024):
        ch = collate_csr_slice(csr, flat_cands[s : s + 1024])
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            hf, gm = model.encode_graphs(
                torch.from_numpy(ch["node_cat"]).to(device, non_blocking=True),
                torch.from_numpy(ch["node_cont"]).to(device, non_blocking=True),
                torch.from_numpy(ch["edge_src"]).to(device, non_blocking=True),
                torch.from_numpy(ch["edge_dst"]).to(device, non_blocking=True),
                torch.from_numpy(ch["edge_cat"]).to(device, non_blocking=True),
                torch.from_numpy(ch["node_batch"]).to(device, non_blocking=True),
                int(ch["n_graphs"]),
            )
        hf_list.append(hf)
        gm_list.append(gm)
    all_hf = torch.cat(hf_list, dim=0)
    all_gm = torch.cat(gm_list, dim=0)

    # 2. Encode all unique validation spectra
    ss_list, sg_list, sm_list = [], [], []
    s_arr = np.array(flat_sidxs, dtype=np.int64)
    for s in range(0, len(s_arr), 512):
        sl = s_arr[s : s + 512]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ss, sg, sm = model.encode_spectra(
                torch.from_numpy(spec_mz64[sl].astype(np.float32)).to(device, non_blocking=True),
                torch.from_numpy(spec_it64[sl].astype(np.float32)).to(device, non_blocking=True),
                torch.from_numpy(spec_prec_mz[sl].astype(np.float32)).to(device, non_blocking=True),
                torch.from_numpy(spec_adduct_id[sl].astype(np.int64)).to(device, non_blocking=True),
                torch.from_numpy(spec_polarity[sl].astype(np.int64)).to(device, non_blocking=True),
                torch.from_numpy(spec_ce_ev[sl].astype(np.float32)).to(device, non_blocking=True),
                torch.from_numpy(spec_ce_merged[sl].astype(np.int64)).to(device, non_blocking=True),
            )
        ss_list.append(ss)
        sg_list.append(sg)
        sm_list.append(sm)
    all_ss = torch.cat(ss_list, dim=0)
    all_sg = torch.cat(sg_list, dim=0)
    all_sm = torch.cat(sm_list, dim=0)

    # 3. Score all validation queries in mini-batches (Stage 2 + Stage 1!)
    n_q = len(val_pack["uids"])
    mrrs_s2, r1s_s2, mrrs_s1 = [], [], []
    by_mode = defaultdict(list)

    for qs in range(0, n_q, 64):
        qe = min(n_q, qs + 64)
        bs = qe - qs
        max_m = max(len(val_pack["sidxs"][q]) for q in range(qs, qe))
        max_k = max(len(val_pack["cands"][q]) for q in range(qs, qe))

        s_idx = np.zeros((bs, max_m), dtype=np.int64)
        s_msk = np.zeros((bs, max_m), dtype=bool)
        s_pol = np.ones((bs, max_m), dtype=np.int64)
        c_idx = np.zeros((bs, max_k), dtype=np.int64)
        c_msk = np.zeros((bs, max_k), dtype=bool)

        for bi, q in enumerate(range(qs, qe)):
            sl = val_pack["sidxs"][q]
            s_idx[bi, : len(sl)] = [s_lut[si] for si in sl]
            s_msk[bi, : len(sl)] = True
            s_pol[bi, : len(sl)] = [int(spec_polarity[si]) for si in sl]
            cu = val_pack["cands"][q]
            c_idx[bi, : len(cu)] = [c_lut[int(u)] for u in cu]
            c_msk[bi, : len(cu)] = True

        s_idx_t = torch.from_numpy(s_idx).to(device)
        c_idx_t = torch.from_numpy(c_idx).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            s2, s1, _ = model.score_encoded_sets(
                all_ss[s_idx_t],
                all_sg[s_idx_t],
                all_sm[s_idx_t],
                torch.from_numpy(s_msk).to(device),
                torch.from_numpy(s_pol).to(device),
                all_hf[c_idx_t],
                all_gm[c_idx_t],
                torch.from_numpy(c_msk).to(device),
            )
        s2_np = s2.float().cpu().numpy()
        s1_np = s1.float().cpu().numpy()
        for bi, q in enumerate(range(qs, qe)):
            kc = len(val_pack["cands"][q])
            sc2 = s2_np[bi, :kc]
            sc1 = s1_np[bi, :kc]
            rk2 = 1 + int((sc2[1:] >= sc2[0]).sum())
            rk1 = 1 + int((sc1[1:] >= sc1[0]).sum())
            m2 = 1.0 / rk2 if rk2 <= 25 else 0.0
            m1 = 1.0 / rk1 if rk1 <= 25 else 0.0
            mrrs_s2.append(m2)
            r1s_s2.append(1.0 if rk2 == 1 else 0.0)
            mrrs_s1.append(m1)
            by_mode[val_pack["modes"][q]].append(m2)

    res = {
        "mrr25": float(np.mean(mrrs_s2)),
        "r1": float(np.mean(r1s_s2)),
        "s1_mrr25": float(np.mean(mrrs_s1)),
    }
    for k, v in by_mode.items():
        res[f"mrr_{k}"] = float(np.mean(v))
    return res


def train_fold_worker(
    fold: int,
    gpu_id: int,
    total_steps: int,
    batch_size: int,
    k_max: int,
    m_max: int,
    base_lr: float,
) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["OMP_NUM_THREADS"] = "4"
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(20261230 + fold * 137)
    np.random.seed(20261230 + fold * 137)

    t0 = time.time()
    device = torch.device("cuda:0")
    fold_dir = CKPT_ROOT / f"fold{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    log_p = f"[fragcross f{fold}|g{gpu_id}]"
    print(f"{log_p} Starting 100% ZERO-FP Ace-FragCross-GNN (steps={total_steps}, bs={batch_size}, K_max={k_max}, M_max={m_max}, lr={base_lr})", flush=True)

    # 1. Load canonical molecule table & build STRICT 0%-leak heldout mask
    mol_df = pl.read_parquet(MSALIGN_CACHE / "mol_index.parquet", columns=["uid", "canon_ik14", "fold", "is_enveda_np"])
    mol_iks = mol_df["canon_ik14"].to_list()
    mol_fold = mol_df["fold"].to_numpy().astype(np.int8)
    mol_is_enp = mol_df["is_enveda_np"].to_numpy().astype(bool)

    heldout_iks: set[str] = {mol_iks[i] for i in np.where((mol_fold == fold) | mol_is_enp)[0].tolist()}
    gt_paths = [str(BENCH_DIR / "val_enveda_np_gt.parquet")]
    gt_paths.extend(sorted(glob.glob(str(BENCH_DIR / f"val_fold{fold}_*_gt.parquet"))))
    for gp in gt_paths:
        if os.path.exists(gp):
            heldout_iks.update(pl.read_parquet(gp)["canon_ik14"].to_list())

    heldout_mask = np.array([ik in heldout_iks for ik in mol_iks], dtype=bool)
    n_held = int(heldout_mask.sum())

    # 2. Load mmap-shared graph CSR + top-64 peak cache + spectrum metadata (shared across all 5 workers!)
    csr = {
        "node_offsets": np.load(FRAGCROSS_CACHE / "node_offsets.npy", mmap_mode="r"),
        "edge_offsets": np.load(FRAGCROSS_CACHE / "edge_offsets.npy", mmap_mode="r"),
        "node_cat": np.load(FRAGCROSS_CACHE / "node_cat.npy", mmap_mode="r"),
        "node_cont": np.load(FRAGCROSS_CACHE / "node_cont.npy", mmap_mode="r"),
        "edge_src": np.load(FRAGCROSS_CACHE / "edge_src.npy", mmap_mode="r"),
        "edge_dst": np.load(FRAGCROSS_CACHE / "edge_dst.npy", mmap_mode="r"),
        "edge_cat": np.load(FRAGCROSS_CACHE / "edge_cat.npy", mmap_mode="r"),
    }
    spec_mz64 = np.load(FRAGCROSS_CACHE / "spec_peak_mz64.npy", mmap_mode="r")
    spec_it64 = np.load(FRAGCROSS_CACHE / "spec_peak_int64.npy", mmap_mode="r")

    meta = np.load(MSALIGN_CACHE / "spec_meta.npz")
    spec_mol_uids = meta["mol_uids"]
    spec_polarity = meta["polarity"]
    spec_adduct_id = meta["adduct_id"]
    spec_ce_ev = meta["ce_ev"]
    spec_ce_merged = meta["ce_is_merged"]
    spec_prec_mz = meta["prec_mz"]

    # 3. Strict 0%-leak same-formula decoy sampler
    decoy_npz = np.load(MSALIGN_CACHE / "decoy_index.npz")
    sampler = StrictSameFormulaSampler(
        mol_fid=decoy_npz["mol_fid"],
        f_offsets=decoy_npz["f_offsets"],
        f_uids=decoy_npz["f_uids"],
        heldout_mask=heldout_mask,
        seed=40460 + fold,
    )

    # 4. Group leak-free training spectra by molecule UID (only molecules with >= 4 same-formula isomers!)
    sf_cnt_all = sampler.n_same_formula(spec_mol_uids)
    train_spec_mask = (~heldout_mask[spec_mol_uids]) & (sf_cnt_all >= 4)
    train_sidxs = np.where(train_spec_mask)[0].astype(np.int32)

    mol_to_specs: dict[int, list[int]] = defaultdict(list)
    for si in train_sidxs.tolist():
        mol_to_specs[int(spec_mol_uids[si])].append(si)

    train_uids = np.array(sorted(mol_to_specs.keys()), dtype=np.int32)
    # CRITICAL 0%-LEAK ASSERTIONS!
    n_enp_leak = int(mol_is_enp[train_uids].sum())
    n_fold_leak = int((mol_fold[train_uids] == fold).sum())
    n_held_leak = int(heldout_mask[train_uids].sum())
    assert n_enp_leak == 0, f"LEAK: {n_enp_leak} val_enveda_np molecules in train!"
    assert n_fold_leak == 0, f"LEAK: {n_fold_leak} fold-{fold} molecules in train!"
    assert n_held_leak == 0, f"LEAK: {n_held_leak} heldout molecules in train!"

    # Pre-split training molecules into stratified polarity/adduct pools for balanced multi-mode training!
    mol_specs_all: dict[int, np.ndarray] = {}
    mol_specs_neg: dict[int, np.ndarray] = {}
    mol_specs_pos: dict[int, np.ndarray] = {}
    mol_specs_rare: dict[int, np.ndarray] = {}
    uids_has_neg, uids_dual, uids_rare = [], [], []
    for u in train_uids.tolist():
        arr = np.array(mol_to_specs[u], dtype=np.int32)
        mol_specs_all[u] = arr
        pols = spec_polarity[arr]
        ads = spec_adduct_id[arr]
        neg_a = arr[pols == 0]
        pos_a = arr[pols == 1]
        rare_a = arr[(pols == 1) & (ads != 1)]
        if len(neg_a) > 0:
            mol_specs_neg[u] = neg_a
            uids_has_neg.append(u)
        if len(pos_a) > 0:
            mol_specs_pos[u] = pos_a
        if len(neg_a) > 0 and len(pos_a) > 0:
            uids_dual.append(u)
        if len(rare_a) > 0:
            mol_specs_rare[u] = rare_a
            uids_rare.append(u)

    uids_has_neg_arr = np.array(uids_has_neg, dtype=np.int32)
    uids_dual_arr = np.array(uids_dual, dtype=np.int32)
    uids_rare_arr = np.array(uids_rare, dtype=np.int32)
    print(
        f"{log_p} 0%-LEAK VERIFIED (heldout={n_held:,}) | train_mols={len(train_uids):,} "
        f"(has_neg={len(uids_has_neg_arr):,}, dual={len(uids_dual_arr):,}, rare_pos={len(uids_rare_arr):,}) "
        f"train_specs={len(train_sidxs):,} ({time.time()-t0:.1f}s)",
        flush=True,
    )

    val_pack = build_val_fold_same_formula_eval(
        fold, mol_fold, mol_is_enp,
        decoy_npz["mol_fid"], decoy_npz["f_offsets"], decoy_npz["f_uids"],
        spec_mol_uids, spec_polarity, spec_adduct_id,
        max_val_mols=1200, max_cands=25,
    )
    print(f"{log_p} Built strict same-formula fold-{fold} val_pack: {len(val_pack['uids'])} mols (K<=25)", flush=True)

    # 5. Initialize model, EMA, fused AdamW
    model = AceFragCrossGNN(
        d=256, n_gnn_layers=6, n_spec_layers=4, n_set_layers=2,
        n_mol_slots=16, n_spec_slots=8, d_slot=128, d_attn=128, n_heads=8, dropout=0.12,
    ).to(device)
    ema = FastModelEMA(model, decay=0.995)
    opt = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=1e-4, fused=True)
    warmup = min(1000, total_steps // 10)
    eval_every = 1500

    rng = np.random.default_rng(91000 + fold)

    def _prep_batch() -> dict[str, Any]:
        n_neg = int(round(batch_size * 0.28))
        n_rare = int(round(batch_size * 0.20))
        n_dual = int(round(batch_size * 0.20))
        n_all = batch_size - n_neg - n_rare - n_dual

        u_neg = uids_has_neg_arr[rng.integers(0, len(uids_has_neg_arr), size=n_neg)]
        u_rare = uids_rare_arr[rng.integers(0, len(uids_rare_arr), size=n_rare)]
        u_dual = uids_dual_arr[rng.integers(0, len(uids_dual_arr), size=n_dual)]
        u_all = train_uids[rng.integers(0, len(train_uids), size=n_all)]
        batch_uids = np.concatenate([u_neg, u_rare, u_dual, u_all])

        # Sample spectra per query molecule (1..m_max) matching CASMI deployment regimes!
        s_flat: list[int] = []
        s_pos_mat = np.zeros((batch_size, m_max), dtype=np.int64)
        s_msk_mat = np.zeros((batch_size, m_max), dtype=bool)
        s_pol_mat = np.ones((batch_size, m_max), dtype=np.int64)

        for bi in range(batch_size):
            u = int(batch_uids[bi])
            if bi < n_neg:
                # 65% pure neg-only bag, 35% mixed neg+all
                pool = mol_specs_neg[u] if rng.random() < 0.65 else mol_specs_all[u]
                m_take = 1 if rng.random() < 0.55 else min(len(pool), int(rng.integers(1, m_max + 1)))
                chosen = rng.choice(pool, size=m_take, replace=False) if len(pool) > m_take else pool
            elif bi < n_neg + n_rare:
                # 65% pure rare-adduct (Na/K/NH4/-H2O) bag, 35% mixed
                pool = mol_specs_rare[u] if rng.random() < 0.65 else mol_specs_all[u]
                m_take = 1 if rng.random() < 0.60 else min(len(pool), int(rng.integers(1, m_max + 1)))
                chosen = rng.choice(pool, size=m_take, replace=False) if len(pool) > m_take else pool
            elif bi < n_neg + n_rare + n_dual:
                # Guaranteed Dual-Mode (at least 1 Pos + 1 Neg!)
                p_arr = mol_specs_pos[u]
                n_arr = mol_specs_neg[u]
                c_p = [int(p_arr[rng.integers(0, len(p_arr))])]
                c_n = [int(n_arr[rng.integers(0, len(n_arr))])]
                extra_n = int(rng.integers(0, max(1, m_max - 1)))
                chosen_l = c_p + c_n
                if extra_n > 0:
                    all_a = mol_specs_all[u]
                    rem = [int(x) for x in all_a.tolist() if x not in chosen_l]
                    if rem:
                        take = min(extra_n, len(rem))
                        chosen_l.extend(rng.choice(rem, size=take, replace=False).tolist())
                chosen = np.array(chosen_l[:m_max], dtype=np.int32)
            else:
                pool = mol_specs_all[u]
                m_take = 1 if rng.random() < 0.40 else min(len(pool), int(rng.integers(1, m_max + 1)))
                chosen = rng.choice(pool, size=m_take, replace=False) if len(pool) > m_take else pool

            for mj, si in enumerate(chosen.tolist()):
                s_pos_mat[bi, mj] = len(s_flat)
                s_msk_mat[bi, mj] = True
                s_pol_mat[bi, mj] = int(spec_polarity[si])
                s_flat.append(si)

        s_flat_arr = np.array(s_flat, dtype=np.int64)
        cmat, cmask = sampler.sample_batch(batch_uids, k_max=k_max, k_min=8)

        # Deduplicate ONLY valid candidate graphs in this batch for maximum GNN speed!
        valid_c = cmat[cmask]
        uniq_u, inv_valid = np.unique(valid_c, return_inverse=True)
        c_local = np.zeros((batch_size, k_max), dtype=np.int64)
        c_local[cmask] = inv_valid

        g_batch = collate_csr_slice(csr, uniq_u)
        # Spectrum tensors (float32 peak_mz for exact sub-Da precision!)
        p_mz = spec_mz64[s_flat_arr].astype(np.float32)
        p_it = spec_it64[s_flat_arr].astype(np.float32)

        # Mild spectrum data augmentation during training:
        #   - Small peak intensity jitter (log-normal +/- 12%)
        #   - Random drop of up to 10% low-intensity peaks (p=0.35) so model is robust to noise!
        if rng.random() < 0.50:
            jitter = np.exp(rng.normal(0.0, 0.12, size=p_it.shape)).astype(np.float32)
            p_it = np.where(p_mz > 0.0, np.clip(p_it * jitter, 0.0, 1.0), 0.0)
            mx = np.maximum(p_it.max(axis=1, keepdims=True), 1e-6)
            p_it = p_it / mx
        if rng.random() < 0.35:
            # Never drop top-3 base peaks (cols 0..2)!
            drop_m = (rng.random(p_mz.shape) < 0.10)
            drop_m[:, :3] = False
            p_mz = np.where(drop_m, 0.0, p_mz)
            p_it = np.where(drop_m, 0.0, p_it)

        return {
            "g_batch": g_batch,
            "c_local": c_local,
            "cmask": cmask,
            "s_pos": s_pos_mat,
            "s_msk": s_msk_mat,
            "s_pol": s_pol_mat,
            "p_mz": p_mz,
            "p_it": p_it,
            "prec": spec_prec_mz[s_flat_arr].astype(np.float32),
            "ad": spec_adduct_id[s_flat_arr].astype(np.int64),
            "pol": spec_polarity[s_flat_arr].astype(np.int64),
            "ce": spec_ce_ev[s_flat_arr].astype(np.float32),
            "cem": spec_ce_merged[s_flat_arr].astype(np.int64),
        }

    targets_zero = torch.zeros(batch_size, dtype=torch.long, device=device)
    best_mrr = -1.0
    best_metrics: dict[str, float] = {}
    best_sd = None
    history: list[dict[str, Any]] = []

    t_train0 = time.time()
    with ThreadPoolExecutor(max_workers=2) as pool:
        fut = pool.submit(_prep_batch)
        loss_acc = 0.0
        l_s2_acc = 0.0
        l_s1_acc = 0.0
        n_acc = 0

        for step in range(1, total_steps + 1):
            b = fut.result()
            if step < total_steps:
                fut = pool.submit(_prep_batch)

            # Warmup + Cosine LR schedule
            if step <= warmup:
                lr_mult = step / float(max(1, warmup))
            else:
                prog = (step - warmup) / float(max(1, total_steps - warmup))
                lr_mult = 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
            for pg in opt.param_groups:
                pg["lr"] = base_lr * lr_mult

            model.train()
            opt.zero_grad(set_to_none=True)

            gb = b["g_batch"]
            nc_t = torch.from_numpy(gb["node_cat"]).to(device, non_blocking=True)
            nx_t = torch.from_numpy(gb["node_cont"]).to(device, non_blocking=True)
            es_t = torch.from_numpy(gb["edge_src"]).to(device, non_blocking=True)
            ed_t = torch.from_numpy(gb["edge_dst"]).to(device, non_blocking=True)
            ec_t = torch.from_numpy(gb["edge_cat"]).to(device, non_blocking=True)
            nb_t = torch.from_numpy(gb["node_batch"]).to(device, non_blocking=True)

            p_mz_t = torch.from_numpy(b["p_mz"]).to(device, non_blocking=True)
            p_it_t = torch.from_numpy(b["p_it"]).to(device, non_blocking=True)
            prec_t = torch.from_numpy(b["prec"]).to(device, non_blocking=True)
            ad_t = torch.from_numpy(b["ad"]).to(device, non_blocking=True)
            pol_t = torch.from_numpy(b["pol"]).to(device, non_blocking=True)
            ce_t = torch.from_numpy(b["ce"]).to(device, non_blocking=True)
            cem_t = torch.from_numpy(b["cem"]).to(device, non_blocking=True)

            c_loc_t = torch.from_numpy(b["c_local"]).to(device, non_blocking=True)
            c_msk_t = torch.from_numpy(b["cmask"]).to(device, non_blocking=True)
            s_pos_t = torch.from_numpy(b["s_pos"]).to(device, non_blocking=True)
            s_msk_t = torch.from_numpy(b["s_msk"]).to(device, non_blocking=True)
            s_pol_t = torch.from_numpy(b["s_pol"]).to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                hf_u, gm_u = model.encode_graphs(nc_t, nx_t, es_t, ed_t, ec_t, nb_t, int(gb["n_graphs"]))
                ss_u, sg_u, sm_u = model.encode_spectra(p_mz_t, p_it_t, prec_t, ad_t, pol_t, ce_t, cem_t)

                s2, s1, s1_spec = model.score_encoded_sets(
                    ss_u[s_pos_t], sg_u[s_pos_t], sm_u[s_pos_t],
                    s_msk_t, s_pol_t,
                    hf_u[c_loc_t], gm_u[c_loc_t], c_msk_t,
                )

                # Strict masked logits (-1e9 on padded candidate slots!)
                s2_m = s2.float().masked_fill(~c_msk_t, -1e9)
                s1_m = s1.float().masked_fill(~c_msk_t, -1e9)
                l_s2 = F.cross_entropy(s2_m, targets_zero)
                l_s1 = F.cross_entropy(s1_m, targets_zero)

                # Auxiliary per-spectrum loss (ensures single Neg/NaK spectra get sharp direct gradients!)
                s1s_m = s1_spec.float().masked_fill(~c_msk_t[:, None, :], -1e9)  # [B, M, K]
                flat_valid_s = s_msk_t.reshape(-1)
                s1s_valid = s1s_m.reshape(-1, k_max)[flat_valid_s]
                t_spec = torch.zeros(s1s_valid.shape[0], dtype=torch.long, device=device)
                l_spec = F.cross_entropy(s1s_valid, t_spec)

                l_ortho = model.orthogonality_loss()
                loss = l_s2 + 0.5 * l_s1 + 0.25 * l_spec + 0.02 * l_ortho

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

            if step % 4 == 0:
                ema.update()

            loss_acc += float(loss.item())
            l_s2_acc += float(l_s2.item())
            l_s1_acc += float(l_s1.item())
            n_acc += 1

            if step % 250 == 0:
                el = time.time() - t_train0
                ms_step = (el / step) * 1000.0
                eta_m = (total_steps - step) * (el / step) / 60.0
                print(
                    f"{log_p} step {step:5d}/{total_steps} | loss={loss_acc/n_acc:.4f} (s2={l_s2_acc/n_acc:.4f}, s1={l_s1_acc/n_acc:.4f}) "
                    f"| lr={base_lr*lr_mult:.2e} | {ms_step:.0f}ms/st | ETA={eta_m:.1f}m",
                    flush=True,
                )
                loss_acc = l_s2_acc = l_s1_acc = 0.0
                n_acc = 0

            if step % eval_every == 0 or step == total_steps:
                vm = evaluate_on_val_pack(
                    ema.ema, val_pack, csr,
                    spec_mz64, spec_it64, spec_prec_mz, spec_adduct_id, spec_polarity, spec_ce_ev, spec_ce_merged,
                    device,
                )
                rec = {"step": step, **{k: round(v, 5) for k, v in vm.items()}}
                history.append(rec)
                print(
                    f"{log_p} [VAL@{step:5d}] MRR@25={vm['mrr25']:.5f} (R@1={vm['r1']:.4f}, S1={vm['s1_mrr25']:.5f}) | "
                    f"pos={vm.get('mrr_pos_only',0):.4f} dual={vm.get('mrr_dual_mode',0):.4f} "
                    f"neg={vm.get('mrr_neg_only',0):.4f} nak={vm.get('mrr_na_k',0):.4f}",
                    flush=True,
                )
                if vm["mrr25"] > best_mrr:
                    best_mrr = vm["mrr25"]
                    best_metrics = vm
                    best_sd = {k: v.detach().cpu().clone() for k, v in ema.ema.state_dict().items()}
                    # Save running best checkpoint immediately!
                    ckpt_p = fold_dir / f"ace_fragcross_fold{fold}_fp16.pt"
                    save_fragcross_fold_fp16(
                        ckpt_p, ema.ema, fold=fold,
                        meta={
                            "fold": fold,
                            "best_step": step,
                            "val_fold_metrics": {k: round(v, 5) for k, v in vm.items()},
                            "n_enveda_np_in_train": n_enp_leak,
                            "train_heldout_ik14_overlap": n_held_leak,
                            "n_train_mols": int(len(train_uids)),
                            "n_train_specs": int(len(train_sidxs)),
                            "zero_fingerprint": True,
                            "zero_formula_shortcut": True,
                        },
                    )

    # Restore best EMA weights and write final verified FP16 checkpoint + fold report
    if best_sd is not None:
        ema.ema.load_state_dict(best_sd)
    ckpt_p = fold_dir / f"ace_fragcross_fold{fold}_fp16.pt"
    sz_mb = save_fragcross_fold_fp16(
        ckpt_p, ema.ema, fold=fold,
        meta={
            "fold": fold,
            "total_steps": total_steps,
            "val_fold_metrics": {k: round(v, 5) for k, v in best_metrics.items()},
            "n_enveda_np_in_train": n_enp_leak,
            "train_heldout_ik14_overlap": n_held_leak,
            "n_train_mols": int(len(train_uids)),
            "n_train_specs": int(len(train_sidxs)),
            "zero_fingerprint": True,
            "zero_formula_shortcut": True,
            "elapsed_s": round(time.time() - t0, 1),
        },
    )
    (fold_dir / f"fold{fold}_history.json").write_text(json.dumps({"best": best_metrics, "history": history, "size_mb": round(sz_mb, 2)}, indent=2))
    print(f"{log_p} FINISHED in {(time.time()-t0)/60:.1f}m | Best Val MRR@25={best_mrr:.5f} | Saved {ckpt_p} ({sz_mb:.2f} MB FP16)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=str, default="0,1,2,3,4", help="Comma-separated folds to train in parallel on GPUs 0..4")
    ap.add_argument("--steps", type=int, default=24000, help="Optimizer steps per fold")
    ap.add_argument("--batch-size", type=int, default=128, help="Query molecules per step")
    ap.add_argument("--k-max", type=int, default=24, help="Max same-formula candidates per query")
    ap.add_argument("--m-max", type=int, default=4, help="Max spectra per query molecule bag")
    ap.add_argument("--lr", type=float, default=3.5e-4, help="Peak AdamW learning rate")
    args = ap.parse_args()

    folds = [int(x.strip()) for x in args.folds.split(",") if x.strip() != ""]
    assert all(0 <= f <= 4 for f in folds), f"Folds must be in 0..4 (GPUs 0..4 only!), got {folds}"
    print(f"[main] Launching {len(folds)} folds {folds} in parallel on GPUs {folds} (steps={args.steps}, bs={args.batch_size}, K_max={args.k_max}, M_max={args.m_max}, lr={args.lr})", flush=True)

    ctx = mp.get_context("spawn")
    procs = []
    for f in folds:
        gpu_id = GPUS[f]
        p = ctx.Process(
            target=train_fold_worker,
            args=(f, gpu_id, args.steps, args.batch_size, args.k_max, args.m_max, args.lr),
        )
        p.start()
        procs.append((f, p))

    failed = []
    for f, p in procs:
        p.join()
        if p.exitcode != 0:
            failed.append((f, p.exitcode))
    if failed:
        raise RuntimeError(f"Training workers failed: {failed}")
    print("[main] ALL FOLDS COMPLETED SUCCESSFULLY!", flush=True)


if __name__ == "__main__":
    main()
