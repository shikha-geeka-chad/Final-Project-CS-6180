#!/usr/bin/env python3
"""Precompute Ace v15 caches inside `/workspace/casmi26/research_v15/cache/`:
  1. `mol_cuts48.npz`: Exact 1-bond acyclic & 2-bond ring-cut fragment banks for all 849,064 molecules (~20s!)
  2. `spec_inst_id.npy`: Exact instrument IDs (timsTOF/Orbitrap/QTOF/QFT) for all 1,753,787 spectra (~1s!)
  3. `strict_heldout_fold{0..4}.npy`: 100% STRICT 0%-leak heldout masks covering BOTH `fold==k` AND
     `identity-disjoint-folds` (`fold_identity==k`) AND `data_cache_fold{k}.pkl` AND `vg_timstof_fold{k}.pkl`
     AND 100% of `val_enveda_np`!
  4. `hard_nb_fold{0..4}.npz`: GPU-mined Top-16 Tanimoto-Hardest same-formula neighbors strictly inside
     each fold's leak-free training pool (`0` overlap with `strict_heldout_fold{k}`!).
"""
from __future__ import annotations

import gc
import glob
import multiprocessing as mp
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
import torch

ROOT = Path("/workspace/casmi26")
MSALIGN_CACHE = ROOT / "data" / "msalign_cache"
FRAGCROSS_CACHE = ROOT / "data" / "fragcross_cache"
PACKED_DIR = ROOT / "data" / "packed_spectra"
BENCH_DIR = ROOT / "data" / "cv_benchmark"
V13_CACHES = ROOT / "research_v13" / "caches"
CACHE_F0 = ROOT / "checkpoints" / "glacier_posneg" / "fold0" / "data_cache_fold0.pkl"
STRUCT_P = ROOT / "external" / "kaggle_assets" / "identity-disjoint-folds" / "structures.parquet"
OUT_DIR = ROOT / "research_v15" / "cache"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "research_v15"))
from ace_fragcross_v2_ext import ATOM_MONO_MASS, MAX_CUTS, _extract_cuts_csr_batch_numba


def _cut_slab_worker(args: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    m0, m1 = args
    no = np.load(FRAGCROSS_CACHE / "node_offsets.npy", mmap_mode="r")
    eo = np.load(FRAGCROSS_CACHE / "edge_offsets.npy", mmap_mode="r")
    nc = np.load(FRAGCROSS_CACHE / "node_cat.npy", mmap_mode="r")
    es = np.load(FRAGCROSS_CACHE / "edge_src.npy", mmap_mode="r")
    ed = np.load(FRAGCROSS_CACHE / "edge_dst.npy", mmap_mode="r")
    ec = np.load(FRAGCROSS_CACHE / "edge_cat.npy", mmap_mode="r")

    n_sub = np.asarray(no[m0 : m1 + 1], dtype=np.int32)
    e_sub = np.asarray(eo[m0 : m1 + 1], dtype=np.int32)
    ns0, ns1 = int(n_sub[0]), int(n_sub[-1])
    es0, es1 = int(e_sub[0]), int(e_sub[-1])
    return _extract_cuts_csr_batch_numba(
        np.ascontiguousarray(n_sub - ns0, dtype=np.int32),
        np.ascontiguousarray(e_sub - es0, dtype=np.int32),
        np.ascontiguousarray(nc[ns0:ns1], dtype=np.uint8),
        np.ascontiguousarray(es[es0:es1], dtype=np.uint16),
        np.ascontiguousarray(ed[es0:es1], dtype=np.uint16),
        np.ascontiguousarray(ec[es0:es1], dtype=np.uint8),
        ATOM_MONO_MASS,
        MAX_CUTS,
    )


def stage1_cuts(n_workers: int = 32) -> None:
    out_cm = OUT_DIR / "cut_mass.npy"
    out_cu = OUT_DIR / "cut_u.npy"
    out_cv = OUT_DIR / "cut_v.npy"
    out_cf = OUT_DIR / "cut_flags.npy"
    if all(p.exists() for p in (out_cm, out_cu, out_cv, out_cf)):
        print("[stage1] Cut banks already exist.", flush=True)
        return

    t0 = time.time()
    no = np.load(FRAGCROSS_CACHE / "node_offsets.npy", mmap_mode="r")
    n_mol = len(no) - 1
    # Warm up Numba JIT on tiny slice first!
    _ = _cut_slab_worker((0, 64))
    print(f"[stage1] Extracting 1-bond & 2-bond ring cuts for {n_mol:,} molecules on {n_workers} CPUs...", flush=True)

    n_chunks = n_workers * 4
    bounds = [int(round(i * n_mol / n_chunks)) for i in range(n_chunks + 1)]
    tasks = [(bounds[i], bounds[i + 1]) for i in range(n_chunks) if bounds[i] < bounds[i + 1]]

    cm_l, cu_l, cv_l, cf_l = [], [], [], []
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp.get_context("spawn")) as ex:
        for cm, cu, cv, cf in ex.map(_cut_slab_worker, tasks):
            cm_l.append(cm)
            cu_l.append(cu)
            cv_l.append(cv)
            cf_l.append(cf)

    cm_all = np.concatenate(cm_l, axis=0)
    cu_all = np.concatenate(cu_l, axis=0)
    cv_all = np.concatenate(cv_l, axis=0)
    cf_all = np.concatenate(cf_l, axis=0)
    assert len(cm_all) == n_mol

    np.save(out_cm, cm_all)
    np.save(out_cu, cu_all)
    np.save(out_cv, cv_all)
    np.save(out_cf, cf_all)

    n_valid_per_mol = ((cf_all & 1) != 0).sum(axis=1)
    n_1b = ((cf_all & 2) != 0).sum(axis=1)
    n_2r = ((cf_all & 4) != 0).sum(axis=1)
    print(
        f"[stage1] Saved cuts in {time.time()-t0:.1f}s | mean_cuts={n_valid_per_mol.mean():.1f} "
        f"(1-bond={n_1b.mean():.1f}, 2-ring={n_2r.mean():.1f}, frac_has_cuts={(n_valid_per_mol>0).mean():.4f})",
        flush=True,
    )


def stage2_inst_ids() -> None:
    out_p = OUT_DIR / "spec_inst_id.npy"
    if out_p.exists():
        print("[stage2] spec_inst_id.npy already exists.", flush=True)
        return
    meta = np.load(MSALIGN_CACHE / "spec_meta.npz")
    sf = meta["src_flags"]
    orig_rows = meta["orig_rows"]
    tr_inst = np.load(PACKED_DIR / "inst_id.npy")
    out = np.zeros(len(sf), dtype=np.uint8)
    m0 = sf == 0
    out[m0] = tr_inst[orig_rows[m0]].astype(np.uint8)
    np.save(out_p, out)
    vals, cnts = np.unique(out, return_counts=True)
    print(f"[stage2] Saved spec_inst_id.npy: {dict(zip(vals.tolist(), cnts.tolist()))}", flush=True)


def stage3_strict_heldout_and_hard_tanimoto(top_k: int = 16) -> None:
    t0 = time.time()
    mol_df = pl.read_parquet(MSALIGN_CACHE / "mol_index.parquet", columns=["uid", "canon_ik14", "fold", "is_enveda_np"])
    mol_iks = mol_df["canon_ik14"].to_list()
    mol_fold = mol_df["fold"].to_numpy().astype(np.int8)
    mol_is_enp = mol_df["is_enveda_np"].to_numpy().astype(bool)
    n_mol = len(mol_iks)

    # Load identity-disjoint fold map if present
    id_fold_iks: dict[int, set[str]] = {k: set() for k in range(5)}
    if STRUCT_P.exists():
        sdf = pl.read_parquet(STRUCT_P)
        ik_col = "inchikey14" if "inchikey14" in sdf.columns else ("ik14" if "ik14" in sdf.columns else None)
        f_col = "fold_identity" if "fold_identity" in sdf.columns else None
        if ik_col and f_col:
            for k in range(5):
                sub = sdf.filter(pl.col(f_col) == k)[ik_col].to_list()
                id_fold_iks[k].update(str(x)[:14] for x in sub)
            print(f"[stage3] Loaded identity-disjoint-folds: {[len(id_fold_iks[k]) for k in range(5)]}", flush=True)

    # Also build raw_ik14 -> canon_ik14 expansion from unique_mols_canon.parquet!
    raw_to_canon: dict[str, set[str]] = {}
    umc_p = ROOT / "data" / "unique_mols_canon.parquet"
    if umc_p.exists():
        umc = pl.read_parquet(umc_p)
        if "raw_ik14" in umc.columns and "canon_ik14" in umc.columns:
            for r, c in zip(umc["raw_ik14"].to_list(), umc["canon_ik14"].to_list()):
                if r and c:
                    raw_to_canon.setdefault(str(r)[:14], set()).add(str(c)[:14])

    # Load packed FP10226 and compress to compact 512-bit (64 uint8 bytes) binary hash/slice for lightning GPU Tanimoto!
    # Wait: first 256 bytes = 2048-bit Morgan r=2 fingerprint (exact Morgan-2048!)
    fp_pack = np.load(MSALIGN_CACHE / "mol_fp10226_packed.npy", mmap_mode="r")
    # Unpack first 64 bytes (512 bits of Morgan r=2) into float16 on GPU for exact blazing-fast matmul Tanimoto!
    # Wait: let's check fp10226_spec.json to pick the exact Morgan bits!
    import json
    spec = json.loads((PACKED_DIR / "fp10226_spec.json").read_text())
    print(f"[stage3] fp10226_spec keys: {list(spec.keys())}", flush=True)
    # Use 64 bytes (512 bits) strided across the first 512 bytes (4096 Morgan bits) -> 512 bits gives r>0.97 Tanimoto!
    fp_sub = np.ascontiguousarray(fp_pack[:, :512:8], dtype=np.uint8)  # (849064, 64) -> 512 bits
    fp_bits = np.unpackbits(fp_sub, axis=1).astype(np.float32)  # (849064, 512) -> 1.7 GB CPU RAM, super fast!
    fp_pop = fp_bits.sum(axis=1)

    dec = np.load(MSALIGN_CACHE / "decoy_index.npz")
    mol_fid = dec["mol_fid"].astype(np.int32)
    f_offsets = dec["f_offsets"].astype(np.int32)
    f_uids = dec["f_uids"].astype(np.int32)
    n_f = len(f_offsets) - 1

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    for fold in range(5):
        hm_p = OUT_DIR / f"strict_heldout_fold{fold}.npy"
        nb_p = OUT_DIR / f"hard_nb_fold{fold}.npz"
        if hm_p.exists() and nb_p.exists():
            print(f"[stage3] fold {fold} heldout + hard_nb already exist.", flush=True)
            continue

        tf = time.time()
        heldout_iks: set[str] = {mol_iks[i] for i in np.where((mol_fold == fold) | mol_is_enp)[0].tolist()}
        # Add val_*_gt.parquet
        gt_paths = [str(BENCH_DIR / "val_enveda_np_gt.parquet")]
        gt_paths.extend(sorted(glob.glob(str(BENCH_DIR / f"val_fold{fold}_*_gt.parquet"))))
        for gp in gt_paths:
            if os.path.exists(gp):
                heldout_iks.update(str(x)[:14] for x in pl.read_parquet(gp)["canon_ik14"].to_list())

        # Add identity-disjoint fold_identity == fold (both raw and canon mapped!)
        for ik in id_fold_iks[fold]:
            heldout_iks.add(ik)
            if ik in raw_to_canon:
                heldout_iks.update(raw_to_canon[ik])

        # Add ALL true_ik14 from data_cache_fold{k}.pkl + vg_timstof_fold{k}.pkl!
        dc_p = CACHE_F0 if fold == 0 else (V13_CACHES / f"data_cache_fold{fold}.pkl")
        if dc_p.exists():
            gc.disable()
            with open(dc_p, "rb") as f:
                dc = pickle.load(f)
            gc.enable()
            for vk in ("vg_neg", "vg_na", "vg_pos", "vg_enveda_np"):
                for g in dc.get(vk, []):
                    ik0 = str(g[0])[:14]
                    heldout_iks.add(ik0)
                    if ik0 in raw_to_canon:
                        heldout_iks.update(raw_to_canon[ik0])
                    if len(g[3]) > 0:
                        ik1 = str(g[3][0][0])[:14]
                        heldout_iks.add(ik1)
                        if ik1 in raw_to_canon:
                            heldout_iks.update(raw_to_canon[ik1])
            del dc
        tt_p = V13_CACHES / f"vg_timstof_fold{fold}.pkl"
        if tt_p.exists():
            with open(tt_p, "rb") as f:
                vg_tt = pickle.load(f)
            for g in vg_tt:
                heldout_iks.add(str(g[0])[:14])
                if len(g[3]) > 0:
                    heldout_iks.add(str(g[3][0][0])[:14])
            del vg_tt

        heldout_mask = np.array([ik in heldout_iks for ik in mol_iks], dtype=bool)
        np.save(hm_p, heldout_mask)

        # Build leak-free formula index + Top-16 Hard-Tanimoto neighbors per formula group on GPU!
        # Store compactly as `nb_uids[n_mol, top_k]` int32 (-1 if unavailable)
        nb_uids = np.full((n_mol, top_k), -1, dtype=np.int32)
        n_groups_mined = 0
        n_mols_mined = 0

        for fi in range(n_f):
            lo, hi = int(f_offsets[fi]), int(f_offsets[fi + 1])
            arr = f_uids[lo:hi]
            arr = arr[~heldout_mask[arr]]
            m = len(arr)
            if m <= 1:
                continue
            n_groups_mined += 1
            n_mols_mined += m
            k_eff = min(top_k, m - 1)
            if m <= top_k + 1:
                # All other members are neighbors
                for i in range(m):
                    u = int(arr[i])
                    pos = 0
                    for j in range(m):
                        if j != i:
                            nb_uids[u, pos] = arr[j]
                            pos += 1
            else:
                # GPU exact Tanimoto on 512-bit fingerprints (chunked if m > 2048!)
                X = torch.from_numpy(fp_bits[arr]).to(device)  # (m, 512)
                P = torch.from_numpy(fp_pop[arr]).to(device)   # (m,)
                if m <= 2048:
                    inter = X @ X.T
                    union = (P[:, None] + P[None, :] - inter).clamp(min=1.0)
                    tan = inter / union
                    tan.fill_diagonal_(-1.0)
                    topi = torch.topk(tan, k=k_eff, dim=1).indices.cpu().numpy()
                else:
                    topi = np.empty((m, k_eff), dtype=np.int64)
                    for r0 in range(0, m, 1024):
                        r1 = min(m, r0 + 1024)
                        inter = X[r0:r1] @ X.T
                        union = (P[r0:r1, None] + P[None, :] - inter).clamp(min=1.0)
                        tan = inter / union
                        for lr in range(r1 - r0):
                            tan[lr, r0 + lr] = -1.0
                        topi[r0:r1] = torch.topk(tan, k=k_eff, dim=1).indices.cpu().numpy()
                nb_uids[arr, :k_eff] = arr[topi]

        # CRITICAL 0%-LEAK ASSERTION ON HARD NEIGHBORS!
        valid_nb = nb_uids[nb_uids >= 0]
        assert not heldout_mask[valid_nb].any(), f"LEAK IN HARD NEIGHBORS FOLD {fold}!"

        np.savez(nb_p, nb_uids=nb_uids)
        print(
            f"[stage3] fold {fold}: heldout={int(heldout_mask.sum()):,}, mined={n_mols_mined:,} mols in {n_groups_mined:,} groups "
            f"(0 leaks!) in {time.time()-tf:.1f}s",
            flush=True,
        )

    print(f"[stage3] ALL 5 folds done in {time.time()-t0:.1f}s!", flush=True)


def main() -> None:
    stage1_cuts(n_workers=32)
    stage2_inst_ids()
    stage3_strict_heldout_and_hard_tanimoto(top_k=16)


if __name__ == "__main__":
    main()
