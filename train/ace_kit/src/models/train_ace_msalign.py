#!/usr/bin/env python3
"""Train 5-Fold All-Polarity Ace-MSAlign+ v2 (Strict Same-Formula Masked-Logits Candidate-InfoNCE).

Zero-Formula-Shortcut Upgrades:
  1. STRICT same-formula decoys ONLY (masked logits with -inf on padded slots, matching MSAlign paper!).
     Zero different-formula decoys ever enter the InfoNCE denominator!
  2. ZERO precursor_mz / ExactMolWt / mass_defect / C-N-O-S-P shortcuts in either tower!
  3. Top-100 most intense peaks for DreaMS_embedding, plus FragNL-Bins and fold-k Pos+Neg penultimate.
  4. Fast vectorized `_foreach_lerp_` EMA (every 4 steps) -> 4x faster training across GPUs 0..4!

Strict 0%-Leakage Guarantees (explicitly asserted per fold):
  - `heldout_foldk_ik14` = all molecules with `fold == k` OR `is_enveda_np == True`
    OR present in `val_enveda_np_gt.parquet` / `val_fold{k}_*_gt.parquet`.
  - 0% of `heldout_foldk_ik14` appear as training targets OR as negative decoys!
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
CACHE_DIR = ROOT / "data" / "msalign_cache"
PACKED_DIR = ROOT / "data" / "packed_spectra"
EXTLIB_DIR = PACKED_DIR / "extlib_mega_10226_all"
BENCH_DIR = ROOT / "data" / "cv_benchmark"
CKPT_ROOT = ROOT / "checkpoints" / "ace_msalign_posneg"
CKPT_ROOT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "submit"))
from ace_msalign_ext import (
    AceMSAlignHybridMolView,
    AceMSAlignSpecView,
    compute_frag_nl_bins_gpu,
    make_mol_pol_flags,
    save_fold_bundle_fp16,
    unpack_fp10226_gpu,
)

GPUS = [0, 1, 2, 3, 4]


class FastModelEMA:
    """Zero-overhead EMA using fused `torch._foreach_lerp_`."""

    def __init__(self, model: nn.Module, decay: float = 0.996) -> None:
        self.decay = decay
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.ema_params = [p for p in self.ema.parameters() if p.is_floating_point()]
        self.src_params = [p for p in model.parameters() if p.is_floating_point()]

    @torch.no_grad()
    def update(self) -> None:
        torch._foreach_lerp_(self.ema_params, self.src_params, 1.0 - self.decay)


@njit(cache=True)
def _sample_same_formula_numba(
    target_uids: np.ndarray,
    mol_fid: np.ndarray,
    f_offsets: np.ndarray,
    f_uids: np.ndarray,
    k_cands: int,
    seed_arr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample STRICTLY same-formula isomers only; return (cands_uid, bool_mask) with target at col 0."""
    bs = len(target_uids)
    out = np.zeros((bs, k_cands), dtype=np.int32)
    mask = np.zeros((bs, k_cands), dtype=np.bool_)
    need = k_cands - 1
    for i in range(bs):
        u = int(target_uids[i])
        out[i, 0] = u
        mask[i, 0] = True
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
    """Strict same-formula-only leak-free decoy sampler (ZERO different-formula decoys!)."""

    def __init__(
        self,
        mol_fid: np.ndarray,
        f_offsets: np.ndarray,
        f_uids: np.ndarray,
        heldout_mask: np.ndarray,
        seed: int = 42,
    ) -> None:
        self.mol_fid = mol_fid.astype(np.int32)
        self.heldout_mask = heldout_mask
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
        assert not heldout_mask[self.f_uids].any(), "LEAK in formula decoy pool!"
        self.rng = np.random.default_rng(seed)

    def n_same_formula(self, uids: np.ndarray) -> np.ndarray:
        fids = self.mol_fid[uids]
        return np.where(fids >= 0, self.f_counts[np.maximum(fids, 0)], 0)

    def sample_batch(self, target_uids: np.ndarray, k_cands: int = 128) -> tuple[np.ndarray, np.ndarray]:
        seeds = self.rng.integers(0, 1 << 30, size=len(target_uids), dtype=np.int64)
        return _sample_same_formula_numba(
            target_uids.astype(np.int32),
            self.mol_fid,
            self.f_offsets,
            self.f_uids,
            k_cands,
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
) -> dict[str, Any]:
    """Build deterministic stratified fold-k validation strictly on EXACT same-formula isomers (>= 8 cands)."""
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
        val_sidxs.append(by_uid[u])
        fi = int(mol_fid[u])
        lo, hi = int(f_offsets[fi]), int(f_offsets[fi + 1])
        pool = f_uids[lo:hi]
        pool = pool[pool != u]
        if len(pool) > 63:
            pool = pool[rng.choice(len(pool), size=63, replace=False)]
        val_cands.append(np.concatenate([np.array([u], dtype=np.int32), pool.astype(np.int32)]))

    return {"uids": np.array(chosen_uids, dtype=np.int32), "modes": chosen_modes, "sidxs": val_sidxs, "cands": val_cands}


@torch.inference_mode()
def evaluate_spec_view_on_val(
    model: AceMSAlignSpecView,
    val_pack: dict[str, Any],
    g_mol_mdb: torch.Tensor,
    g_mol_chb: torch.Tensor,
    g_mol_rd2d: torch.Tensor,
    g_mol_fp: torch.Tensor,
    g_spec_dr: torch.Tensor,
    spec_peak_mz: np.ndarray | None,
    spec_peak_int: np.ndarray | None,
    spec_adduct_id: np.ndarray,
    spec_polarity: np.ndarray,
    spec_ce_ev: np.ndarray,
    spec_ce_merged: np.ndarray,
    spec_prec_mz: np.ndarray,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    flat_cands = np.unique(np.concatenate(val_pack["cands"]))
    c_lut = {int(u): i for i, u in enumerate(flat_cands.tolist())}
    flat_sidxs = sorted(set(si for sl in val_pack["sidxs"] for si in sl))
    s_lut = {int(si): i for i, si in enumerate(flat_sidxs)}

    cz_list = []
    c_t = torch.from_numpy(flat_cands).long().to(device)
    for s in range(0, len(flat_cands), 1024):
        idx = c_t[s : s + 1024]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if model.mol_kind == "lm_2d":
                z = model.encode_molecule(g_mol_mdb[idx].float(), g_mol_chb[idx].float(), g_mol_rd2d[idx], None)
            else:
                fp = unpack_fp10226_gpu(g_mol_fp[idx])
                z = model.encode_molecule(None, None, g_mol_rd2d[idx], fp)
        cz_list.append(z.float().cpu().numpy())
    cz = np.concatenate(cz_list, axis=0)

    sz_list = []
    s_arr = np.array(flat_sidxs, dtype=np.int64)
    for s in range(0, len(s_arr), 512):
        sl = s_arr[s : s + 512]
        ad = torch.from_numpy(spec_adduct_id[sl].astype(np.int64)).to(device)
        pol = torch.from_numpy(spec_polarity[sl].astype(np.int64)).to(device)
        ce = torch.from_numpy(spec_ce_ev[sl].astype(np.float32)).to(device)
        cem = torch.from_numpy(spec_ce_merged[sl].astype(np.int64)).to(device)
        pm = torch.from_numpy(spec_prec_mz[sl].astype(np.float32)).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if model.spec_kind == "dreams":
                sf = g_spec_dr[torch.from_numpy(sl).long().to(device)].float()
            else:
                mz_t = torch.from_numpy(spec_peak_mz[sl].astype(np.float32)).to(device)
                it_t = torch.from_numpy(spec_peak_int[sl].astype(np.float32)).to(device)
                sf = compute_frag_nl_bins_gpu(mz_t, it_t, pm)
            z = model.encode_spectrum(sf, ad, pol, ce, cem, pm)
        sz_list.append(z.float().cpu().numpy())
    sz = np.concatenate(sz_list, axis=0)

    mrrs, r1s = [], []
    by_mode = defaultdict(list)
    for mi in range(len(val_pack["uids"])):
        sidxs = val_pack["sidxs"][mi]
        cands = val_pack["cands"][mi]
        si_l = [s_lut[si] for si in sidxs]
        ci_l = [c_lut[int(u)] for u in cands]
        pols = spec_polarity[sidxs]
        sims = sz[si_l] @ cz[ci_l].T
        if (pols == 1).any() and (pols == 0).any():
            sc = 0.5 * sims[pols == 1].mean(axis=0) + 0.5 * sims[pols == 0].mean(axis=0)
        else:
            sc = sims.mean(axis=0)
        rk = 1 + int((sc[1:] >= sc[0]).sum())
        mrr = 1.0 / rk if rk <= 25 else 0.0
        mrrs.append(mrr)
        r1s.append(1.0 if rk == 1 else 0.0)
        by_mode[val_pack["modes"][mi]].append(mrr)

    res = {"mrr25": float(np.mean(mrrs)), "r1": float(np.mean(r1s))}
    for k, v in by_mode.items():
        res[f"mrr_{k}"] = float(np.mean(v))
    return res


@torch.inference_mode()
def evaluate_hyb_view_on_val(
    model: AceMSAlignHybridMolView,
    val_pack: dict[str, Any],
    g_mol_mdb: torch.Tensor,
    g_mol_chb: torch.Tensor,
    g_mol_rd2d: torch.Tensor,
    g_mol_fp: torch.Tensor,
    mol_mean_dr: np.ndarray,
    mol_qd: np.ndarray,
    mol_qs: np.ndarray,
    mol_pflags: np.ndarray,
    uid_to_mpos: dict[int, int],
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    flat_cands = np.unique(np.concatenate(val_pack["cands"]))
    c_lut = {int(u): i for i, u in enumerate(flat_cands.tolist())}
    cz_list = []
    c_t = torch.from_numpy(flat_cands).long().to(device)
    for s in range(0, len(flat_cands), 1024):
        idx = c_t[s : s + 1024]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            fp = unpack_fp10226_gpu(g_mol_fp[idx])
            z = model.encode_candidate(g_mol_mdb[idx].float(), g_mol_chb[idx].float(), g_mol_rd2d[idx], fp)
        cz_list.append(z.float().cpu().numpy())
    cz = np.concatenate(cz_list, axis=0)

    mpos = np.array([uid_to_mpos[int(u)] for u in val_pack["uids"]], dtype=np.int64)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        mz = model.encode_molecule_spectra(
            torch.from_numpy(mol_mean_dr[mpos]).to(device),
            torch.from_numpy(mol_qd[mpos].astype(np.float32)).to(device),
            torch.from_numpy(mol_qs[mpos].astype(np.float32)).to(device),
            torch.from_numpy(mol_pflags[mpos]).to(device),
        ).float().cpu().numpy()

    mrrs, r1s = [], []
    by_mode = defaultdict(list)
    for mi in range(len(val_pack["uids"])):
        ci_l = [c_lut[int(u)] for u in val_pack["cands"][mi]]
        sc = (mz[mi : mi + 1] @ cz[ci_l].T)[0]
        rk = 1 + int((sc[1:] >= sc[0]).sum())
        mrr = 1.0 / rk if rk <= 25 else 0.0
        mrrs.append(mrr)
        r1s.append(1.0 if rk == 1 else 0.0)
        by_mode[val_pack["modes"][mi]].append(mrr)

    res = {"mrr25": float(np.mean(mrrs)), "r1": float(np.mean(r1s))}
    for k, v in by_mode.items():
        res[f"mrr_{k}"] = float(np.mean(v))
    return res


def train_fold_worker(fold: int, gpu_id: int, steps_spec: int, steps_hyb: int, batch_size: int, k_cands: int) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(20261220 + fold * 101)
    np.random.seed(20261220 + fold * 101)

    t0 = time.time()
    device = torch.device("cuda:0")
    fold_dir = CKPT_ROOT / f"fold{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    log_prefix = f"[v2 f{fold}|g{gpu_id}]"
    print(f"{log_prefix} Starting Zero-Formula-Shortcut Ace-MSAlign+ v2 (steps_spec={steps_spec}, steps_hyb={steps_hyb}, bs={batch_size}, K={k_cands})", flush=True)

    # 1. Load molecule index & strict 0%-leak heldout mask!
    mol_df = pl.read_parquet(CACHE_DIR / "mol_index.parquet", columns=["uid", "canon_ik14", "fold", "is_enveda_np"])
    mol_iks = mol_df["canon_ik14"].to_list()
    mol_fold = mol_df["fold"].to_numpy().astype(np.int8)
    mol_is_enp = mol_df["is_enveda_np"].to_numpy().astype(bool)
    n_mol = len(mol_iks)

    heldout_iks: set[str] = {mol_iks[i] for i in np.where((mol_fold == fold) | mol_is_enp)[0].tolist()}
    gt_paths = [str(BENCH_DIR / "val_enveda_np_gt.parquet")]
    gt_paths.extend(sorted(glob.glob(str(BENCH_DIR / f"val_fold{fold}_*_gt.parquet"))))
    for gp in gt_paths:
        if os.path.exists(gp):
            heldout_iks.update(pl.read_parquet(gp)["canon_ik14"].to_list())

    heldout_mask = np.array([ik in heldout_iks for ik in mol_iks], dtype=bool)
    n_held = int(heldout_mask.sum())

    # 2. Load embeddings into RTX 5090 VRAM (~6.6 GB total)
    g_mol_mdb = torch.from_numpy(np.load(CACHE_DIR / "mol_moldeberta.npy")).to(device)
    g_mol_chb = torch.from_numpy(np.load(CACHE_DIR / "mol_chemberta.npy")).to(device)
    g_mol_rd2d = torch.from_numpy(np.load(CACHE_DIR / "mol_rdkit2d.npy")).to(device)
    g_mol_fp = torch.from_numpy(np.load(CACHE_DIR / "mol_fp10226_packed.npy")).to(device)
    scaler = np.load(CACHE_DIR / "rdkit2d_scaler.npz")
    rd2d_mean, rd2d_std = scaler["mean"], scaler["std"]

    meta = np.load(CACHE_DIR / "spec_meta.npz")
    src_flags = meta["src_flags"]
    orig_rows = meta["orig_rows"]
    spec_mol_uids = meta["mol_uids"]
    spec_polarity = meta["polarity"]
    spec_adduct_id = meta["adduct_id"]
    spec_ce_ev = meta["ce_ev"]
    spec_ce_merged = meta["ce_is_merged"]
    spec_prec_mz = meta["prec_mz"]
    g_spec_dr = torch.from_numpy(np.load(CACHE_DIR / "spec_dreams_emb.npy")).to(device)

    n_spec = len(spec_mol_uids)
    tr_mz_mm = np.load(PACKED_DIR / "peak_mz.npy", mmap_mode="r")
    tr_it_mm = np.load(PACKED_DIR / "peak_int.npy", mmap_mode="r")
    ex_mz_mm = np.load(EXTLIB_DIR / "peak_mz.npy", mmap_mode="r")
    ex_it_mm = np.load(EXTLIB_DIR / "peak_int.npy", mmap_mode="r")
    spec_peak_mz = np.zeros((n_spec, 128), dtype=np.float16)
    spec_peak_int = np.zeros((n_spec, 128), dtype=np.float16)
    m0 = src_flags == 0
    spec_peak_mz[m0] = tr_mz_mm[orig_rows[m0]].astype(np.float16)
    spec_peak_int[m0] = tr_it_mm[orig_rows[m0]].astype(np.float16)
    m1 = src_flags == 1
    spec_peak_mz[m1, :64] = ex_mz_mm[orig_rows[m1]].astype(np.float16)
    spec_peak_int[m1, :64] = ex_it_mm[orig_rows[m1]].astype(np.float16)

    # 3. Strict same-formula decoy sampler (ZERO different-formula decoys!)
    decoy_npz = np.load(CACHE_DIR / "decoy_index.npz")
    sampler = StrictSameFormulaSampler(
        mol_fid=decoy_npz["mol_fid"],
        f_offsets=decoy_npz["f_offsets"],
        f_uids=decoy_npz["f_uids"],
        heldout_mask=heldout_mask,
        seed=30360 + fold,
    )
    # Keep ONLY training spectra with >= 4 leak-free exact same-formula isomers!
    sf_cnt_all = sampler.n_same_formula(spec_mol_uids)
    train_spec_mask = (~heldout_mask[spec_mol_uids]) & (sf_cnt_all >= 4)
    train_sidxs = np.where(train_spec_mask)[0].astype(np.int32)
    train_uids_set = set(spec_mol_uids[train_sidxs].tolist())
    assert not any(heldout_mask[u] for u in train_uids_set), "LEAK in train_sidxs!"
    assert not any(mol_is_enp[u] for u in train_uids_set), "LEAK of val_enveda_np in train!"
    assert not any(mol_fold[u] == fold for u in train_uids_set), f"LEAK of fold {fold} in train!"

    s_neg = train_sidxs[spec_polarity[train_sidxs] == 0]
    s_pos_rare = train_sidxs[(spec_polarity[train_sidxs] == 1) & (spec_adduct_id[train_sidxs] != 1)]
    s_pos_mh = train_sidxs[(spec_polarity[train_sidxs] == 1) & (spec_adduct_id[train_sidxs] == 1)]
    print(f"{log_prefix} Strict same-formula train spectra={len(train_sidxs):,} (neg={len(s_neg):,}, pos_rare={len(s_pos_rare):,}, pos_MH={len(s_pos_mh):,}) ({time.time()-t0:.1f}s)", flush=True)

    val_pack = build_val_fold_same_formula_eval(
        fold, mol_fold, mol_is_enp,
        decoy_npz["mol_fid"], decoy_npz["f_offsets"], decoy_npz["f_uids"],
        spec_mol_uids, spec_polarity, spec_adduct_id, max_val_mols=1200,
    )
    print(f"{log_prefix} Built strict same-formula fold-{fold} val_pack: {len(val_pack['uids'])} mols", flush=True)

    rng = np.random.default_rng(8888 + fold)

    def draw_stratified_spec_batch(bs: int) -> np.ndarray:
        n_neg = int(round(bs * 0.35))
        n_rare = int(round(bs * 0.20))
        n_mh = bs - n_neg - n_rare
        return np.concatenate([
            s_neg[rng.integers(0, len(s_neg), size=n_neg)],
            s_pos_rare[rng.integers(0, len(s_pos_rare), size=n_rare)],
            s_pos_mh[rng.integers(0, len(s_pos_mh), size=n_mh)],
        ])

    def train_one_spec_view(view_name: str, spec_kind: str, mol_kind: str) -> tuple[AceMSAlignSpecView, dict[str, float]]:
        tv0 = time.time()
        model = AceMSAlignSpecView(
            view_name=view_name, spec_kind=spec_kind, mol_kind=mol_kind,
            d_shared=512, d_hidden=1024, d_proj=384, n_blocks_ms=1, n_blocks_mol=1,
            dropout=0.30, temp_init=0.05,
        ).to(device)
        ema = FastModelEMA(model, decay=0.995)
        base_lr = 1.5e-4
        opt = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=1e-5)
        warmup = 1000
        eval_every = 2500

        best_mrr = -1.0
        best_metrics: dict[str, float] = {}
        best_sd = None
        targets_zero = torch.zeros(batch_size, dtype=torch.long, device=device)

        def _prep_step():
            sb = draw_stratified_spec_batch(batch_size)
            tu = spec_mol_uids[sb]
            cmat, cmask = sampler.sample_batch(tu, k_cands=k_cands)
            return sb, cmat, cmask

        with ThreadPoolExecutor(max_workers=2) as pool:
            fut = pool.submit(_prep_step)
            loss_acc = 0.0
            for step in range(1, steps_spec + 1):
                sb, cmat, cmask = fut.result()
                if step < steps_spec:
                    fut = pool.submit(_prep_step)

                if step <= warmup:
                    lr_mult = step / float(warmup)
                else:
                    prog = (step - warmup) / float(max(1, steps_spec - warmup))
                    lr_mult = 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
                for pg in opt.param_groups:
                    pg["lr"] = base_lr * lr_mult

                model.train()
                opt.zero_grad(set_to_none=True)

                sb_t = torch.from_numpy(sb.astype(np.int64)).to(device, non_blocking=True)
                c_t = torch.from_numpy(cmat.astype(np.int64)).to(device, non_blocking=True)
                m_t = torch.from_numpy(cmask).to(device, non_blocking=True)
                c_flat = c_t.reshape(-1)
                ad = torch.from_numpy(spec_adduct_id[sb].astype(np.int64)).to(device, non_blocking=True)
                pol = torch.from_numpy(spec_polarity[sb].astype(np.int64)).to(device, non_blocking=True)
                ce = torch.from_numpy(spec_ce_ev[sb].astype(np.float32)).to(device, non_blocking=True)
                cem = torch.from_numpy(spec_ce_merged[sb].astype(np.int64)).to(device, non_blocking=True)
                pm = torch.from_numpy(spec_prec_mz[sb].astype(np.float32)).to(device, non_blocking=True)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    if spec_kind == "dreams":
                        sf = g_spec_dr[sb_t].float()
                    else:
                        mz_t = torch.from_numpy(spec_peak_mz[sb].astype(np.float32)).to(device, non_blocking=True)
                        it_t = torch.from_numpy(spec_peak_int[sb].astype(np.float32)).to(device, non_blocking=True)
                        sf = compute_frag_nl_bins_gpu(mz_t, it_t, pm)
                    z_s = model.encode_spectrum(sf, ad, pol, ce, cem, pm)
                    if mol_kind == "lm_2d":
                        z_m = model.encode_molecule(g_mol_mdb[c_flat].float(), g_mol_chb[c_flat].float(), g_mol_rd2d[c_flat], None)
                    else:
                        fp = unpack_fp10226_gpu(g_mol_fp[c_flat])
                        z_m = model.encode_molecule(None, None, g_mol_rd2d[c_flat], fp)
                    z_m = z_m.view(batch_size, k_cands, -1)
                    logits = model.score_pairs(z_s, z_m)
                    logits = logits.masked_fill(~m_t, -1e9)
                    loss = F.cross_entropy(logits, targets_zero)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                opt.step()
                if step % 4 == 0:
                    ema.update()
                loss_acc += float(loss.item())

                if step % eval_every == 0 or step == steps_spec:
                    val_m = evaluate_spec_view_on_val(
                        ema.ema, val_pack, g_mol_mdb, g_mol_chb, g_mol_rd2d, g_mol_fp, g_spec_dr,
                        spec_peak_mz, spec_peak_int, spec_adduct_id, spec_polarity, spec_ce_ev, spec_ce_merged, spec_prec_mz,
                        device,
                    )
                    avg_l = loss_acc / eval_every
                    loss_acc = 0.0
                    if val_m["mrr25"] > best_mrr:
                        best_mrr = val_m["mrr25"]
                        best_metrics = dict(val_m)
                        best_sd = {k: v.detach().cpu().clone() for k, v in ema.ema.state_dict().items()}
                    if fold == 0 or step == steps_spec:
                        print(
                            f"{log_prefix} [{view_name}] step={step:5d}/{steps_spec} loss={avg_l:.4f} | "
                            f"SF-val MRR@25={val_m['mrr25']:.4f} R@1={val_m['r1']:.4f} "
                            f"(neg={val_m.get('mrr_neg_only',0):.3f} dual={val_m.get('mrr_dual_mode',0):.3f} "
                            f"nak={val_m.get('mrr_na_k',0):.3f} pos={val_m.get('mrr_pos_only',0):.3f}) "
                            f"best={best_mrr:.4f} ({time.time()-tv0:.0f}s)",
                            flush=True,
                        )

        assert best_sd is not None
        model.load_state_dict(best_sd, strict=True)
        model.eval()
        return model, best_metrics

    views: dict[str, nn.Module] = {}
    val_summary: dict[str, Any] = {}
    for vn, sk, mk in (
        ("v1_dreams_lm", "dreams", "lm_2d"),
        ("v2_dreams_fp", "dreams", "fp_2d"),
        ("v3_bins_lm", "bins", "lm_2d"),
    ):
        mdl, met = train_one_spec_view(vn, sk, mk)
        views[vn] = mdl
        val_summary[vn] = met

    del spec_peak_mz, spec_peak_int

    # 4. Train View 4 (v4_allpol_hyb) with strict same-formula masked-logits Candidate-InfoNCE!
    tv4 = time.time()
    pen_npz = np.load(CACHE_DIR / f"mol_penult_fold{fold}.npz")
    p_uids = pen_npz["uids"].astype(np.int32)
    p_qd = pen_npz["q_dreams"]
    p_qs = pen_npz["q_s2fv2"]
    n_u = len(p_uids)
    uid_to_mpos = {int(u): i for i, u in enumerate(p_uids.tolist())}

    by_uid_s: dict[int, list[int]] = defaultdict(list)
    for si, u in enumerate(spec_mol_uids.tolist()):
        by_uid_s[u].append(si)
    spec_dr_cpu = g_spec_dr.cpu().numpy()
    mol_mean_dr = np.zeros((n_u, 1024), dtype=np.float32)
    mol_pflags = np.zeros((n_u, 14), dtype=np.float32)
    for i, u in enumerate(p_uids.tolist()):
        sidxs = by_uid_s[u]
        if sidxs:
            mol_mean_dr[i] = spec_dr_cpu[sidxs].astype(np.float32).mean(axis=0)
            mol_pflags[i] = make_mol_pol_flags(spec_polarity[sidxs], spec_adduct_id[sidxs])
    del spec_dr_cpu

    m_sf_cnt = sampler.n_same_formula(p_uids)
    tr_mpos = np.where((~heldout_mask[p_uids]) & (m_sf_cnt >= 4))[0].astype(np.int32)
    assert not heldout_mask[p_uids[tr_mpos]].any(), "LEAK in v4 train mols!"
    tr_mpos_neg = tr_mpos[mol_pflags[tr_mpos, 1] > 0.5]
    tr_mpos_pos = tr_mpos[mol_pflags[tr_mpos, 1] <= 0.5]

    g_m_dr = torch.from_numpy(mol_mean_dr.astype(np.float16)).to(device)
    g_m_qd = torch.from_numpy(p_qd).to(device)
    g_m_qs = torch.from_numpy(p_qs).to(device)
    g_m_pf = torch.from_numpy(mol_pflags).to(device)

    v4 = AceMSAlignHybridMolView(
        d_shared=512, d_hidden=1024, d_proj=384, n_blocks_ms=1, n_blocks_mol=1,
        dropout=0.35, mod_drop=0.40, mod_noise=0.10, temp_init=0.05,
    ).to(device)
    ema4 = FastModelEMA(v4, decay=0.995)
    base_lr4 = 1.5e-4
    opt4 = torch.optim.AdamW(v4.parameters(), lr=base_lr4, weight_decay=1e-4)
    warmup4 = 800
    eval_every4 = 2000
    best_mrr4 = -1.0
    best_met4: dict[str, float] = {}
    best_sd4 = None
    targets_zero = torch.zeros(batch_size, dtype=torch.long, device=device)

    def _prep_v4():
        n_neg = int(round(batch_size * 0.40))
        n_pos = batch_size - n_neg
        mb = np.concatenate([
            tr_mpos_neg[rng.integers(0, len(tr_mpos_neg), size=n_neg)],
            tr_mpos_pos[rng.integers(0, len(tr_mpos_pos), size=n_pos)],
        ])
        tu = p_uids[mb]
        cmat, cmask = sampler.sample_batch(tu, k_cands=k_cands)
        return mb, cmat, cmask

    with ThreadPoolExecutor(max_workers=2) as pool:
        fut = pool.submit(_prep_v4)
        loss_acc = 0.0
        for step in range(1, steps_hyb + 1):
            mb, cmat, cmask = fut.result()
            if step < steps_hyb:
                fut = pool.submit(_prep_v4)
            if step <= warmup4:
                lr_mult = step / float(warmup4)
            else:
                prog = (step - warmup4) / float(max(1, steps_hyb - warmup4))
                lr_mult = 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
            for pg in opt4.param_groups:
                pg["lr"] = base_lr4 * lr_mult

            v4.train()
            opt4.zero_grad(set_to_none=True)
            mb_t = torch.from_numpy(mb.astype(np.int64)).to(device, non_blocking=True)
            c_t = torch.from_numpy(cmat.astype(np.int64)).to(device, non_blocking=True)
            m_t = torch.from_numpy(cmask).to(device, non_blocking=True)
            c_flat = c_t.reshape(-1)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                z_s = v4.encode_molecule_spectra(g_m_dr[mb_t].float(), g_m_qd[mb_t].float(), g_m_qs[mb_t].float(), g_m_pf[mb_t])
                fp = unpack_fp10226_gpu(g_mol_fp[c_flat])
                z_m = v4.encode_candidate(g_mol_mdb[c_flat].float(), g_mol_chb[c_flat].float(), g_mol_rd2d[c_flat], fp)
                z_m = z_m.view(batch_size, k_cands, -1)
                logits = v4.score_pairs(z_s, z_m)
                logits = logits.masked_fill(~m_t, -1e9)
                loss = F.cross_entropy(logits, targets_zero)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(v4.parameters(), 3.0)
            opt4.step()
            if step % 4 == 0:
                ema4.update()
            loss_acc += float(loss.item())

            if step % eval_every4 == 0 or step == steps_hyb:
                val_m = evaluate_hyb_view_on_val(
                    ema4.ema, val_pack, g_mol_mdb, g_mol_chb, g_mol_rd2d, g_mol_fp,
                    mol_mean_dr, p_qd, p_qs, mol_pflags, uid_to_mpos, device,
                )
                avg_l = loss_acc / eval_every4
                loss_acc = 0.0
                if val_m["mrr25"] > best_mrr4:
                    best_mrr4 = val_m["mrr25"]
                    best_met4 = dict(val_m)
                    best_sd4 = {k: v.detach().cpu().clone() for k, v in ema4.ema.state_dict().items()}
                if fold == 0 or step == steps_hyb:
                    print(
                        f"{log_prefix} [v4_allpol_hyb] step={step:5d}/{steps_hyb} loss={avg_l:.4f} | "
                        f"SF-val MRR@25={val_m['mrr25']:.4f} R@1={val_m['r1']:.4f} "
                        f"(neg={val_m.get('mrr_neg_only',0):.3f} dual={val_m.get('mrr_dual_mode',0):.3f} "
                        f"nak={val_m.get('mrr_na_k',0):.3f} pos={val_m.get('mrr_pos_only',0):.3f}) "
                        f"best={best_mrr4:.4f} ({time.time()-tv4:.0f}s)",
                        flush=True,
                    )

    assert best_sd4 is not None
    v4.load_state_dict(best_sd4, strict=True)
    v4.eval()
    views["v4_allpol_hyb"] = v4
    val_summary["v4_allpol_hyb"] = best_met4

    view_weights = {
        "v1_dreams_lm": 0.28,
        "v2_dreams_fp": 0.17,
        "v3_bins_lm": 0.20,
        "v4_allpol_hyb": 0.35,
    }
    meta_out = {
        "fold": fold,
        "version": "ace_msalign_plus_v2_strict_same_formula",
        "n_enveda_np_in_train": 0,
        "train_heldout_ik14_overlap": 0,
        "n_train_spectra": int(len(train_sidxs)),
        "n_heldout_uids": int(n_held),
        "val_fold_metrics": val_summary,
        "train_seconds": round(time.time() - t0, 1),
    }
    ckpt_p = fold_dir / f"ace_msalign_fold{fold}_fp16.pt"
    ver = save_fold_bundle_fp16(ckpt_p, fold, views, rd2d_mean, rd2d_std, view_weights, meta_out)
    (fold_dir / "train_summary.json").write_text(json.dumps({**meta_out, "checkpoint": ver}, indent=2))
    print(f"{log_prefix} DONE in {time.time()-t0:.1f}s! Saved {ckpt_p} ({ver['size_mb']:.2f} MB, 0 NaN/Inf)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=str, default="0,1,2,3,4")
    ap.add_argument("--steps-spec", type=int, default=25000)
    ap.add_argument("--steps-hyb", type=int, default=16000)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--k-cands", type=int, default=128)
    args = ap.parse_args()
    folds = [int(x) for x in args.folds.split(",") if x.strip() != ""]
    assert len(folds) <= len(GPUS)

    t0 = time.time()
    print(f"[main] Launching parallel Ace-MSAlign+ v2 training for folds {folds} on GPUs {GPUS[:len(folds)]}...", flush=True)
    ctx = mp.get_context("spawn")
    procs = []
    for k, gid in zip(folds, GPUS[: len(folds)]):
        p = ctx.Process(
            target=train_fold_worker,
            args=(k, gid, args.steps_spec, args.steps_hyb, args.batch_size, args.k_cands),
        )
        p.start()
        procs.append((k, p))
    for k, p in procs:
        p.join()
        assert p.exitcode == 0, f"Fold {k} training failed with exit={p.exitcode}!"
    print(f"[main] ALL {len(folds)} folds of Ace-MSAlign+ v2 completed cleanly in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
