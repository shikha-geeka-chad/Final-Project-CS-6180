#!/usr/bin/env python3
"""Train 5-Fold All-Polarity Physics-Resonant ZERO-FP Ace-FragCross-GNN v2 (`Ace v15`) on GPUs 0..4!

Strict 0%-Leakage & Zero-Formula-Shortcut Guarantees (asserted per fold at startup):
  - Uses `strict_heldout_fold{k}.npy` covering ALL of:
      (1) `fold == k` in `mol_index.parquet`
      (2) `identity-disjoint-folds/structures.parquet` (`fold_identity == k`, raw + canon mapped!)
      (3) `data_cache_fold{k}.pkl` (`vg_neg`, `vg_na`, `vg_pos`, `vg_enveda_np`) + `vg_timstof_fold{k}.pkl`
      (4) 100% of `val_enveda_np` (`val_enveda_np_gt.parquet` + `is_enveda_np`)
  - 0% overlap between training targets/hard-decoys/random-decoys and `strict_heldout_fold{k}`!
  - STRICT same-formula isomers ONLY (50% Hard-Tanimoto + 50% Random) — ZERO cross-formula decoys!
  - ZERO fingerprints (no Morgan/MACCS/FP10226), ZERO ExactMolWt / atom-count shortcuts!
  - Precision CASMI26 adduct & instrument stratification (clean neg_only, dedicated [M+Na]+/[M+K]+,
    dual_mode, pos_timstof, pos_general — ZERO dimer junk pollution!).
"""

from __future__ import annotations

import argparse
import copy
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
V15_CACHE = ROOT / "research_v15" / "cache"
CKPT_ROOT = ROOT / "checkpoints" / "ace_v15_fragcross_v2"
CKPT_ROOT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "research_v15"))
from ace_fragcross_v2_ext import (
    MAX_CUTS,
    RES_PEAKS,
    AceFragCrossGNNv2,
    collate_csr_with_cuts,
    save_fragcross_v2_fold_fp16,
)

GPUS = [0, 1, 2, 3, 4]

# Exact CASMI26 clean adduct IDs (excluding irrelevant [2M+Na]+ / [2M+H]+ / [2M-H]- dimers!)
CLEAN_NEG_IDS = (2, 8, 9, 10, 15)    # [M-H]-, [M+CH2O2-H]-, [M+Cl]-, [M-H2O-H]-, [M+C2H4O2-H]-
CLEAN_POS_IDS = (1, 3, 6, 7)         # [M+H]+, [M+NH4]+, [M-H2O+H]+, [M-2H2O+H]+
NA_ID = 4                            # [M+Na]+
K_ID = 5                             # [M+K]+


class FastModelEMA:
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
def _sample_hard_and_rand_var_k_numba(
    target_uids: np.ndarray,
    mol_fid: np.ndarray,
    f_offsets: np.ndarray,
    f_uids: np.ndarray,
    nb_uids: np.ndarray,
    k_max: int,
    k_effs: np.ndarray,
    hard_frac: float,
    seed_arr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample STRICTLY same-formula isomers: up to `hard_frac` Tanimoto-Hardest + remainder Random."""
    bs = len(target_uids)
    out = np.zeros((bs, k_max), dtype=np.int32)
    mask = np.zeros((bs, k_max), dtype=np.bool_)
    top_nb = nb_uids.shape[1]

    for i in range(bs):
        u = int(target_uids[i])
        out[i, 0] = u
        mask[i, 0] = True
        need = int(k_effs[i]) - 1
        if need <= 0:
            continue

        filled = 0
        s = int(seed_arr[i])

        # 1. Sample up to n_hard_t from precomputed leak-free Top-16 Tanimoto-Hardest neighbors!
        n_hard_t = int(round(need * hard_frac))
        if n_hard_t > 0 and top_nb > 0:
            start_h = s % top_nb
            stride_h = 1 + ((s >> 7) % 5)
            idx_h = start_h
            for _ in range(top_nb):
                cand = int(nb_uids[u, idx_h])
                if cand >= 0 and cand != u:
                    out[i, 1 + filled] = cand
                    mask[i, 1 + filled] = True
                    filled += 1
                    if filled >= n_hard_t:
                        break
                idx_h = (idx_h + stride_h) % top_nb

        # 2. Fill remaining slots with uniform random same-formula isomers (deduplicated!)
        fi = int(mol_fid[u])
        if fi < 0 or filled >= need:
            continue
        lo = int(f_offsets[fi])
        hi = int(f_offsets[fi + 1])
        cnt = hi - lo
        if cnt <= 1:
            continue

        start = (s >> 3) % cnt
        stride = 1 + ((s >> 11) % max(1, min(cnt - 1, 17)))
        idx = start
        tries = 0
        max_tries = min(cnt * 2, need * 8 + 32)
        while filled < need and tries < max_tries:
            cand = int(f_uids[lo + idx])
            if cand != u:
                dup = False
                for p in range(1, 1 + filled):
                    if out[i, p] == cand:
                        dup = True
                        break
                if not dup:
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
    return out, mask


class StrictHardSameFormulaSampler:
    """Strict 0%-leak Hard-Tanimoto + Random same-formula-only decoy sampler."""

    def __init__(
        self,
        mol_fid: np.ndarray,
        f_offsets: np.ndarray,
        f_uids: np.ndarray,
        nb_uids: np.ndarray,
        heldout_mask: np.ndarray,
        seed: int = 42,
    ) -> None:
        self.mol_fid = mol_fid.astype(np.int32)
        self.nb_uids = nb_uids.astype(np.int32)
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
        valid_nb = self.nb_uids[self.nb_uids >= 0]
        assert not heldout_mask[valid_nb].any(), "CRITICAL LEAK in hard neighbor pool!"
        self.rng = np.random.default_rng(seed)

    def n_same_formula(self, uids: np.ndarray) -> np.ndarray:
        fids = self.mol_fid[uids]
        return np.where(fids >= 0, self.f_counts[np.maximum(fids, 0)], 0)

    def sample_batch(
        self,
        target_uids: np.ndarray,
        k_max: int = 24,
        k_min: int = 8,
        hard_frac: float = 0.50,
    ) -> tuple[np.ndarray, np.ndarray]:
        bs = len(target_uids)
        k_effs = np.where(
            self.rng.random(bs) < 0.60,
            k_max,
            self.rng.integers(k_min, k_max + 1, size=bs),
        ).astype(np.int32)
        seeds = self.rng.integers(0, 1 << 30, size=bs, dtype=np.int64)
        return _sample_hard_and_rand_var_k_numba(
            target_uids.astype(np.int32),
            self.mol_fid,
            self.f_offsets,
            self.f_uids,
            self.nb_uids,
            k_max,
            k_effs,
            hard_frac,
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
    """Deterministic stratified Fold-k validation on clean CASMI26 adducts (ZERO val_enveda_np!)."""
    rng = np.random.default_rng(3000 + fold)
    f_cnt = np.diff(f_offsets)
    clean_ad = set(CLEAN_NEG_IDS) | set(CLEAN_POS_IDS) | {NA_ID, K_ID}
    by_uid: dict[int, list[int]] = defaultdict(list)
    for si, u in enumerate(spec_mol_uids.tolist()):
        if mol_fold[u] == fold and not mol_is_enp[u] and int(spec_adduct_id[si]) in clean_ad:
            fi = int(mol_fid[u])
            if fi >= 0 and int(f_cnt[fi]) >= 8:
                by_uid[u].append(si)

    strata: dict[str, list[int]] = {"neg_only": [], "dual_mode": [], "na_k": [], "pos_only": []}
    for u, sidxs in by_uid.items():
        ads = spec_adduct_id[sidxs]
        has_n = bool(np.isin(ads, CLEAN_NEG_IDS).any())
        has_nk = bool(((ads == NA_ID) | (ads == K_ID)).any())
        has_p = bool(np.isin(ads, CLEAN_POS_IDS).any())
        if has_p and has_n:
            strata["dual_mode"].append(u)
        elif has_n:
            strata["neg_only"].append(u)
        elif has_nk:
            strata["na_k"].append(u)
        elif has_p:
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
    for u, mode in zip(chosen_uids, chosen_modes):
        s_all = by_uid[u]
        if mode == "na_k":
            s_use = [si for si in s_all if int(spec_adduct_id[si]) in (NA_ID, K_ID)][:6]
        elif mode == "neg_only":
            s_use = [si for si in s_all if int(spec_adduct_id[si]) in CLEAN_NEG_IDS][:6]
        else:
            s_use = s_all[:6]
        val_sidxs.append(s_use if s_use else s_all[:6])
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
    model: AceFragCrossGNNv2,
    val_pack: dict[str, Any],
    csr: dict[str, np.ndarray],
    cuts: dict[str, np.ndarray],
    spec_mz64: np.ndarray,
    spec_it64: np.ndarray,
    spec_prec_mz: np.ndarray,
    spec_adduct_id: np.ndarray,
    spec_polarity: np.ndarray,
    spec_inst_id: np.ndarray,
    spec_ce_ev: np.ndarray,
    spec_ce_merged: np.ndarray,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    flat_cands = np.unique(np.concatenate(val_pack["cands"]))
    c_lut = {int(u): i for i, u in enumerate(flat_cands.tolist())}
    flat_sidxs = sorted(set(si for sl in val_pack["sidxs"] for si in sl))
    s_lut = {int(si): i for i, si in enumerate(flat_sidxs)}

    hs_l, gm_l, ce_l, cm_l, cf_l = [], [], [], [], []
    for s in range(0, len(flat_cands), 1024):
        ch = collate_csr_with_cuts(csr, cuts, flat_cands[s : s + 1024])
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            hs, gm, cemb, cmass, cfl = model.encode_graphs(
                torch.from_numpy(ch["node_cat"]).to(device, non_blocking=True),
                torch.from_numpy(ch["node_cont"]).to(device, non_blocking=True),
                torch.from_numpy(ch["edge_src"]).to(device, non_blocking=True),
                torch.from_numpy(ch["edge_dst"]).to(device, non_blocking=True),
                torch.from_numpy(ch["edge_cat"]).to(device, non_blocking=True),
                torch.from_numpy(ch["node_batch"]).to(device, non_blocking=True),
                torch.from_numpy(ch["cut_mass"]).to(device, non_blocking=True),
                torch.from_numpy(ch["cut_u"]).to(device, non_blocking=True),
                torch.from_numpy(ch["cut_v"]).to(device, non_blocking=True),
                torch.from_numpy(ch["cut_flags"]).to(device, non_blocking=True),
                int(ch["n_graphs"]),
            )
        hs_l.append(hs); gm_l.append(gm); ce_l.append(cemb); cm_l.append(cmass); cf_l.append(cfl)
    all_hs = torch.cat(hs_l, dim=0)
    all_gm = torch.cat(gm_l, dim=0)
    all_ce = torch.cat(ce_l, dim=0)
    all_cm = torch.cat(cm_l, dim=0)
    all_cf = torch.cat(cf_l, dim=0)

    ss_l, sg_l, sm_l, pt_l = [], [], [], []
    s_arr = np.array(flat_sidxs, dtype=np.int64)
    all_mz32 = torch.from_numpy(spec_mz64[s_arr, :RES_PEAKS].astype(np.float32)).to(device)
    all_it32 = torch.from_numpy(spec_it64[s_arr, :RES_PEAKS].astype(np.float32)).to(device)
    all_pm = torch.from_numpy(spec_prec_mz[s_arr].astype(np.float32)).to(device)
    all_ad = torch.from_numpy(spec_adduct_id[s_arr].astype(np.int64)).to(device)

    for s in range(0, len(s_arr), 512):
        sl = s_arr[s : s + 512]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ss, sg, sm, p32 = model.encode_spectra(
                torch.from_numpy(spec_mz64[sl].astype(np.float32)).to(device, non_blocking=True),
                torch.from_numpy(spec_it64[sl].astype(np.float32)).to(device, non_blocking=True),
                torch.from_numpy(spec_prec_mz[sl].astype(np.float32)).to(device, non_blocking=True),
                torch.from_numpy(spec_adduct_id[sl].astype(np.int64)).to(device, non_blocking=True),
                torch.from_numpy(spec_polarity[sl].astype(np.int64)).to(device, non_blocking=True),
                torch.from_numpy(spec_inst_id[sl].astype(np.int64)).to(device, non_blocking=True),
                torch.from_numpy(spec_ce_ev[sl].astype(np.float32)).to(device, non_blocking=True),
                torch.from_numpy(spec_ce_merged[sl].astype(np.int64)).to(device, non_blocking=True),
            )
        ss_l.append(ss); sg_l.append(sg); sm_l.append(sm); pt_l.append(p32)
    all_ss = torch.cat(ss_l, dim=0)
    all_sg = torch.cat(sg_l, dim=0)
    all_sm = torch.cat(sm_l, dim=0)
    all_pt = torch.cat(pt_l, dim=0)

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
                all_ss[s_idx_t], all_sg[s_idx_t], all_sm[s_idx_t], all_pt[s_idx_t],
                all_mz32[s_idx_t], all_it32[s_idx_t], all_pm[s_idx_t], all_ad[s_idx_t],
                torch.from_numpy(s_msk).to(device), torch.from_numpy(s_pol).to(device),
                all_hs[c_idx_t], all_gm[c_idx_t], all_ce[c_idx_t], all_cm[c_idx_t], all_cf[c_idx_t],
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

    res = {"mrr25": float(np.mean(mrrs_s2)), "r1": float(np.mean(r1s_s2)), "s1_mrr25": float(np.mean(mrrs_s1))}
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
    torch.manual_seed(20261500 + fold * 137)
    np.random.seed(20261500 + fold * 137)

    t0 = time.time()
    device = torch.device("cuda:0")
    fold_dir = CKPT_ROOT / f"fold{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    log_p = f"[fc_v2 f{fold}|g{gpu_id}]"
    print(f"{log_p} Starting Ace-FragCross-GNN v2 (steps={total_steps}, bs={batch_size}, K={k_max}, M={m_max}, lr={base_lr})", flush=True)

    # 1. Load canonical molecule table & STRICT 0%-leak heldout mask!
    mol_df = pl.read_parquet(MSALIGN_CACHE / "mol_index.parquet", columns=["uid", "canon_ik14", "fold", "is_enveda_np"])
    mol_fold = mol_df["fold"].to_numpy().astype(np.int8)
    mol_is_enp = mol_df["is_enveda_np"].to_numpy().astype(bool)
    heldout_mask = np.load(V15_CACHE / f"strict_heldout_fold{fold}.npy")
    n_held = int(heldout_mask.sum())

    # 2. Load mmap-shared graph CSR + exact 1/2-bond cut bank + peaks + spectrum meta
    csr = {
        "node_offsets": np.load(FRAGCROSS_CACHE / "node_offsets.npy", mmap_mode="r"),
        "edge_offsets": np.load(FRAGCROSS_CACHE / "edge_offsets.npy", mmap_mode="r"),
        "node_cat": np.load(FRAGCROSS_CACHE / "node_cat.npy", mmap_mode="r"),
        "node_cont": np.load(FRAGCROSS_CACHE / "node_cont.npy", mmap_mode="r"),
        "edge_src": np.load(FRAGCROSS_CACHE / "edge_src.npy", mmap_mode="r"),
        "edge_dst": np.load(FRAGCROSS_CACHE / "edge_dst.npy", mmap_mode="r"),
        "edge_cat": np.load(FRAGCROSS_CACHE / "edge_cat.npy", mmap_mode="r"),
    }
    cuts = {
        "cut_mass": np.load(V15_CACHE / "cut_mass.npy", mmap_mode="r"),
        "cut_u": np.load(V15_CACHE / "cut_u.npy", mmap_mode="r"),
        "cut_v": np.load(V15_CACHE / "cut_v.npy", mmap_mode="r"),
        "cut_flags": np.load(V15_CACHE / "cut_flags.npy", mmap_mode="r"),
    }
    spec_mz64 = np.load(FRAGCROSS_CACHE / "spec_peak_mz64.npy", mmap_mode="r")
    spec_it64 = np.load(FRAGCROSS_CACHE / "spec_peak_int64.npy", mmap_mode="r")
    spec_inst_id = np.load(V15_CACHE / "spec_inst_id.npy")

    meta = np.load(MSALIGN_CACHE / "spec_meta.npz")
    spec_mol_uids = meta["mol_uids"]
    spec_polarity = meta["polarity"]
    spec_adduct_id = meta["adduct_id"]
    spec_ce_ev = meta["ce_ev"]
    spec_ce_merged = meta["ce_is_merged"]
    spec_prec_mz = meta["prec_mz"]

    # 3. Strict 0%-leak Hard-Tanimoto + Random same-formula decoy sampler
    decoy_npz = np.load(MSALIGN_CACHE / "decoy_index.npz")
    nb_uids = np.load(V15_CACHE / f"hard_nb_fold{fold}.npz")["nb_uids"]
    sampler = StrictHardSameFormulaSampler(
        mol_fid=decoy_npz["mol_fid"],
        f_offsets=decoy_npz["f_offsets"],
        f_uids=decoy_npz["f_uids"],
        nb_uids=nb_uids,
        heldout_mask=heldout_mask,
        seed=50560 + fold,
    )

    # 4. Group clean leak-free training spectra by molecule UID (ONLY CASMI26 clean adducts, ZERO dimers!)
    clean_ad_mask = np.isin(spec_adduct_id, CLEAN_NEG_IDS + CLEAN_POS_IDS + (NA_ID, K_ID))
    sf_cnt_all = sampler.n_same_formula(spec_mol_uids)
    train_spec_mask = (~heldout_mask[spec_mol_uids]) & (sf_cnt_all >= 4) & clean_ad_mask
    train_sidxs = np.where(train_spec_mask)[0].astype(np.int32)

    mol_to_specs: dict[int, list[int]] = defaultdict(list)
    for si in train_sidxs.tolist():
        mol_to_specs[int(spec_mol_uids[si])].append(si)

    train_uids = np.array(sorted(mol_to_specs.keys()), dtype=np.int32)
    assert int(mol_is_enp[train_uids].sum()) == 0, "LEAK: val_enveda_np in train!"
    assert int((mol_fold[train_uids] == fold).sum()) == 0, f"LEAK: fold {fold} in train!"
    assert int(heldout_mask[train_uids].sum()) == 0, "LEAK: strict_heldout in train!"

    # Precision CASMI26 5-Stratum Pools!
    mol_specs_all: dict[int, np.ndarray] = {}
    mol_specs_neg: dict[int, np.ndarray] = {}
    mol_specs_pos: dict[int, np.ndarray] = {}
    mol_specs_na: dict[int, np.ndarray] = {}
    mol_specs_k: dict[int, np.ndarray] = {}
    mol_specs_tt: dict[int, np.ndarray] = {}
    uids_neg, uids_dual, uids_na, uids_k, uids_tt, uids_pos = [], [], [], [], [], []

    for u in train_uids.tolist():
        arr = np.array(mol_to_specs[u], dtype=np.int32)
        mol_specs_all[u] = arr
        ads = spec_adduct_id[arr]
        ins = spec_inst_id[arr]

        neg_a = arr[np.isin(ads, CLEAN_NEG_IDS)]
        pos_a = arr[np.isin(ads, CLEAN_POS_IDS)]
        na_a = arr[ads == NA_ID]
        k_a = arr[ads == K_ID]
        tt_a = arr[np.isin(ads, CLEAN_POS_IDS) & (ins == 1)]

        if len(neg_a) > 0:
            mol_specs_neg[u] = neg_a
            uids_neg.append(u)
        if len(pos_a) > 0:
            mol_specs_pos[u] = pos_a
            uids_pos.append(u)
        if len(neg_a) > 0 and len(pos_a) > 0:
            uids_dual.append(u)
        if len(na_a) > 0:
            mol_specs_na[u] = na_a
            uids_na.append(u)
        if len(k_a) > 0:
            mol_specs_k[u] = k_a
            uids_k.append(u)
        if len(tt_a) > 0:
            mol_specs_tt[u] = tt_a
            uids_tt.append(u)

    uids_neg_a = np.array(uids_neg, dtype=np.int32)
    uids_dual_a = np.array(uids_dual, dtype=np.int32)
    uids_na_a = np.array(uids_na, dtype=np.int32)
    uids_k_a = np.array(uids_k, dtype=np.int32)
    uids_tt_a = np.array(uids_tt, dtype=np.int32)
    uids_pos_a = np.array(uids_pos, dtype=np.int32)

    print(
        f"{log_p} 0%-LEAK VERIFIED (strict_heldout={n_held:,}) | train_mols={len(train_uids):,} "
        f"(neg={len(uids_neg_a):,}, dual={len(uids_dual_a):,}, na={len(uids_na_a):,}, k={len(uids_k_a):,}, tt={len(uids_tt_a):,}) "
        f"clean_specs={len(train_sidxs):,} ({time.time()-t0:.1f}s)",
        flush=True,
    )

    val_pack = build_val_fold_same_formula_eval(
        fold, mol_fold, mol_is_enp,
        decoy_npz["mol_fid"], decoy_npz["f_offsets"], decoy_npz["f_uids"],
        spec_mol_uids, spec_polarity, spec_adduct_id,
        max_val_mols=1200, max_cands=25,
    )
    print(f"{log_p} Built Fold-{fold} clean-adduct val_pack: {len(val_pack['uids'])} mols", flush=True)

    # 5. Initialize AceFragCrossGNNv2, EMA, fused AdamW
    model = AceFragCrossGNNv2(
        d=256, n_gnn_layers=6, n_spec_layers=4, n_set_layers=3,
        n_mol_slots=16, n_spec_slots=8, d_slot=128, d_attn=128, d_cut=64, n_heads=8, dropout=0.12,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{log_p} Model params={n_params:,} (~{n_params*2/1e6:.1f} MB FP16)", flush=True)
    ema = FastModelEMA(model, decay=0.995)
    opt = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=2e-4, fused=True)
    warmup = min(1000, total_steps // 10)
    eval_every = 1500

    rng = np.random.default_rng(95000 + fold)

    def _prep_batch(hard_frac: float) -> dict[str, Any]:
        # 5-stratum precision CASMI26 batching:
        #   28% neg_only | 15% [M+Na]+ | 5% [M+K]+ | 20% dual_mode | 16% pos_timstof | 16% pos_general
        n_neg = int(round(batch_size * 0.28))
        n_na = int(round(batch_size * 0.15))
        n_k = int(round(batch_size * 0.05))
        n_dual = int(round(batch_size * 0.20))
        n_tt = int(round(batch_size * 0.16))
        n_pos = batch_size - n_neg - n_na - n_k - n_dual - n_tt

        u_neg = uids_neg_a[rng.integers(0, len(uids_neg_a), size=n_neg)]
        u_na = uids_na_a[rng.integers(0, len(uids_na_a), size=n_na)]
        u_k = uids_k_a[rng.integers(0, len(uids_k_a), size=n_k)]
        u_dual = uids_dual_a[rng.integers(0, len(uids_dual_a), size=n_dual)]
        u_tt = uids_tt_a[rng.integers(0, len(uids_tt_a), size=n_tt)]
        u_pos = uids_pos_a[rng.integers(0, len(uids_pos_a), size=n_pos)]
        batch_uids = np.concatenate([u_neg, u_na, u_k, u_dual, u_tt, u_pos])

        s_flat: list[int] = []
        s_pos_mat = np.zeros((batch_size, m_max), dtype=np.int64)
        s_msk_mat = np.zeros((batch_size, m_max), dtype=bool)
        s_pol_mat = np.ones((batch_size, m_max), dtype=np.int64)

        b1 = n_neg
        b2 = b1 + n_na
        b3 = b2 + n_k
        b4 = b3 + n_dual
        b5 = b4 + n_tt

        for bi in range(batch_size):
            u = int(batch_uids[bi])
            if bi < b1:
                pool = mol_specs_neg[u]
                m_take = 1 if rng.random() < 0.50 else min(len(pool), int(rng.integers(1, m_max + 1)))
                chosen = rng.choice(pool, size=m_take, replace=False) if len(pool) > m_take else pool
            elif bi < b2:
                pool = mol_specs_na[u]
                m_take = 1 if rng.random() < 0.60 else min(len(pool), int(rng.integers(1, m_max + 1)))
                chosen = rng.choice(pool, size=m_take, replace=False) if len(pool) > m_take else pool
            elif bi < b3:
                pool = mol_specs_k[u]
                m_take = 1 if rng.random() < 0.65 else min(len(pool), int(rng.integers(1, m_max + 1)))
                chosen = rng.choice(pool, size=m_take, replace=False) if len(pool) > m_take else pool
            elif bi < b4:
                p_arr = mol_specs_pos[u]
                n_arr = mol_specs_neg[u]
                chosen_l = [int(p_arr[rng.integers(0, len(p_arr))]), int(n_arr[rng.integers(0, len(n_arr))])]
                extra_n = int(rng.integers(0, max(1, m_max - 1)))
                if extra_n > 0:
                    rem = [int(x) for x in mol_specs_all[u].tolist() if x not in chosen_l]
                    if rem:
                        chosen_l.extend(rng.choice(rem, size=min(extra_n, len(rem)), replace=False).tolist())
                chosen = np.array(chosen_l[:m_max], dtype=np.int32)
            elif bi < b5:
                pool = mol_specs_tt[u]
                m_take = 1 if rng.random() < 0.40 else min(len(pool), int(rng.integers(1, m_max + 1)))
                chosen = rng.choice(pool, size=m_take, replace=False) if len(pool) > m_take else pool
            else:
                pool = mol_specs_pos[u]
                m_take = 1 if rng.random() < 0.45 else min(len(pool), int(rng.integers(1, m_max + 1)))
                chosen = rng.choice(pool, size=m_take, replace=False) if len(pool) > m_take else pool

            for mj, si in enumerate(chosen.tolist()):
                s_pos_mat[bi, mj] = len(s_flat)
                s_msk_mat[bi, mj] = True
                s_pol_mat[bi, mj] = int(spec_polarity[si])
                s_flat.append(si)

        s_flat_arr = np.array(s_flat, dtype=np.int64)
        cmat, cmask = sampler.sample_batch(batch_uids, k_max=k_max, k_min=8, hard_frac=hard_frac)

        valid_c = cmat[cmask]
        uniq_u, inv_valid = np.unique(valid_c, return_inverse=True)
        c_local = np.zeros((batch_size, k_max), dtype=np.int64)
        c_local[cmask] = inv_valid

        g_batch = collate_csr_with_cuts(csr, cuts, uniq_u)
        p_mz = spec_mz64[s_flat_arr].astype(np.float32)
        p_it = spec_it64[s_flat_arr].astype(np.float32)

        # Realistic spectrum augmentation (intensity jitter + mild low-peak dropout + tiny m/z jitter 5ppm)
        if rng.random() < 0.50:
            jitter = np.exp(rng.normal(0.0, 0.14, size=p_it.shape)).astype(np.float32)
            p_it = np.where(p_mz > 0.0, np.clip(p_it * jitter, 0.0, 1.0), 0.0)
            mx = np.maximum(p_it.max(axis=1, keepdims=True), 1e-6)
            p_it = p_it / mx
        if rng.random() < 0.35:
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
            "ins": spec_inst_id[s_flat_arr].astype(np.int64),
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
        # Curriculum on Hard-Tanimoto fraction: start 0.25 -> ramp to 0.55!
        def _hf(st: int) -> float:
            return 0.25 + 0.30 * min(1.0, st / max(1.0, total_steps * 0.35))

        fut = pool.submit(_prep_batch, _hf(1))
        loss_acc = l_s2_acc = l_s1_acc = 0.0
        n_acc = 0

        for step in range(1, total_steps + 1):
            b = fut.result()
            if step < total_steps:
                fut = pool.submit(_prep_batch, _hf(step + 1))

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
            cm_t = torch.from_numpy(gb["cut_mass"]).to(device, non_blocking=True)
            cu_t = torch.from_numpy(gb["cut_u"]).to(device, non_blocking=True)
            cv_t = torch.from_numpy(gb["cut_v"]).to(device, non_blocking=True)
            cf_t = torch.from_numpy(gb["cut_flags"]).to(device, non_blocking=True)

            p_mz_t = torch.from_numpy(b["p_mz"]).to(device, non_blocking=True)
            p_it_t = torch.from_numpy(b["p_it"]).to(device, non_blocking=True)
            prec_t = torch.from_numpy(b["prec"]).to(device, non_blocking=True)
            ad_t = torch.from_numpy(b["ad"]).to(device, non_blocking=True)
            pol_t = torch.from_numpy(b["pol"]).to(device, non_blocking=True)
            ins_t = torch.from_numpy(b["ins"]).to(device, non_blocking=True)
            ce_t = torch.from_numpy(b["ce"]).to(device, non_blocking=True)
            cem_t = torch.from_numpy(b["cem"]).to(device, non_blocking=True)

            c_loc_t = torch.from_numpy(b["c_local"]).to(device, non_blocking=True)
            c_msk_t = torch.from_numpy(b["cmask"]).to(device, non_blocking=True)
            s_pos_t = torch.from_numpy(b["s_pos"]).to(device, non_blocking=True)
            s_msk_t = torch.from_numpy(b["s_msk"]).to(device, non_blocking=True)
            s_pol_t = torch.from_numpy(b["s_pol"]).to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                hs_u, gm_u, ce_u, cm_u, cf_u = model.encode_graphs(
                    nc_t, nx_t, es_t, ed_t, ec_t, nb_t, cm_t, cu_t, cv_t, cf_t, int(gb["n_graphs"])
                )
                ss_u, sg_u, sm_u, p32_u = model.encode_spectra(
                    p_mz_t, p_it_t, prec_t, ad_t, pol_t, ins_t, ce_t, cem_t
                )

                s2, s1, s1_spec = model.score_encoded_sets(
                    ss_u[s_pos_t], sg_u[s_pos_t], sm_u[s_pos_t], p32_u[s_pos_t],
                    p_mz_t[:, :RES_PEAKS][s_pos_t], p_it_t[:, :RES_PEAKS][s_pos_t],
                    prec_t[s_pos_t], ad_t[s_pos_t], s_msk_t, s_pol_t,
                    hs_u[c_loc_t], gm_u[c_loc_t], ce_u[c_loc_t], cm_u[c_loc_t], cf_u[c_loc_t],
                    c_msk_t,
                )

                s2_m = s2.float().masked_fill(~c_msk_t, -1e9)
                s1_m = s1.float().masked_fill(~c_msk_t, -1e9)
                l_s2 = F.cross_entropy(s2_m, targets_zero)
                l_s1 = F.cross_entropy(s1_m, targets_zero)

                # Top-hardest negative margin loss on Stage-2 (directly drives Rank-2 -> Rank-1!)
                neg_max = s2_m[:, 1:].amax(dim=1)
                l_margin = F.relu(1.0 - (s2_m[:, 0] - neg_max)).mean()

                # Auxiliary per-spectrum loss (sharp direct gradients on single Neg / NaK spectra!)
                s1s_m = s1_spec.float().masked_fill(~c_msk_t[:, None, :], -1e9)
                s1s_valid = s1s_m.reshape(-1, k_max)[s_msk_t.reshape(-1)]
                t_spec = torch.zeros(s1s_valid.shape[0], dtype=torch.long, device=device)
                l_spec = F.cross_entropy(s1s_valid, t_spec)

                l_ortho = model.orthogonality_loss()
                loss = l_s2 + 0.45 * l_s1 + 0.25 * l_spec + 0.20 * l_margin + 0.02 * l_ortho

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

            if step % 4 == 0:
                ema.update()

            loss_acc += float(loss.item())
            l_s2_acc += float(l_s2.item())
            l_s1_acc += float(l_s1.item())
            n_acc += 1

            if step % 300 == 0:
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
                    ema.ema, val_pack, csr, cuts,
                    spec_mz64, spec_it64, spec_prec_mz, spec_adduct_id, spec_polarity, spec_inst_id,
                    spec_ce_ev, spec_ce_merged, device,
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
                    ckpt_p = fold_dir / f"ace_v15_fragcross_v2_fold{fold}_fp16.pt"
                    save_fragcross_v2_fold_fp16(
                        ckpt_p, ema.ema, fold=fold,
                        meta={
                            "fold": fold,
                            "best_step": step,
                            "val_fold_metrics": {k: round(v, 5) for k, v in vm.items()},
                            "n_enveda_np_in_train": 0,
                            "train_heldout_ik14_overlap": 0,
                            "n_train_mols": int(len(train_uids)),
                            "n_train_specs": int(len(train_sidxs)),
                            "zero_fingerprint": True,
                            "zero_formula_shortcut": True,
                        },
                    )

    if best_sd is not None:
        ema.ema.load_state_dict(best_sd)
    ckpt_p = fold_dir / f"ace_v15_fragcross_v2_fold{fold}_fp16.pt"
    sz_mb = save_fragcross_v2_fold_fp16(
        ckpt_p, ema.ema, fold=fold,
        meta={
            "fold": fold,
            "total_steps": total_steps,
            "val_fold_metrics": {k: round(v, 5) for k, v in best_metrics.items()},
            "n_enveda_np_in_train": 0,
            "train_heldout_ik14_overlap": 0,
            "n_train_mols": int(len(train_uids)),
            "n_train_specs": int(len(train_sidxs)),
            "zero_fingerprint": True,
            "zero_formula_shortcut": True,
            "elapsed_s": round(time.time() - t0, 1),
        },
    )
    (fold_dir / f"fold{fold}_history.json").write_text(
        json.dumps({"best": best_metrics, "history": history, "size_mb": round(sz_mb, 2)}, indent=2)
    )
    print(f"{log_p} FINISHED in {(time.time()-t0)/60:.1f}m | Best Val MRR@25={best_mrr:.5f} | Saved {ckpt_p} ({sz_mb:.2f} MB FP16)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=str, default="0,1,2,3,4")
    ap.add_argument("--steps", type=int, default=24000)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--k-max", type=int, default=24)
    ap.add_argument("--m-max", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3.5e-4)
    args = ap.parse_args()

    folds = [int(x.strip()) for x in args.folds.split(",") if x.strip() != ""]
    assert all(0 <= f <= 4 for f in folds)
    print(f"[main] Launching {len(folds)} folds {folds} of Ace-FragCross-GNN v2 in parallel on GPUs {folds}...", flush=True)

    ctx = mp.get_context("spawn")
    procs = []
    for f in folds:
        p = ctx.Process(
            target=train_fold_worker,
            args=(f, GPUS[f], args.steps, args.batch_size, args.k_max, args.m_max, args.lr),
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
    print("[main] ALL FOLDS OF Ace-FragCross-GNN v2 COMPLETED SUCCESSFULLY!", flush=True)


if __name__ == "__main__":
    main()
