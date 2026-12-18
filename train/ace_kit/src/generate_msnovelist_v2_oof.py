#!/usr/bin/env python3
"""Generate strictly 0%-leak Real Out-of-Fold (OOF) predicted 10,226-bit FP logits for MSNovelist-10226 v2.

Uses:
  - Spec2FP-10226 v2 Folds 1, 2, 3, 4 -> encodes Fold k's own held-out molecules (100% genuine OOF!)
  - UltraMS-10226 v2 Folds 1, 2       -> encodes Fold k's own held-out molecules on the EXACT same spectrum subsets!

Generates realistic multi-spectrum views per molecule:
  - View 0 (full_bag):  up to 16 spectra (balanced pos+neg if dual_mode)
  - View 1 (dropout_1): pos-only subset (1..6 specs) for dual_mode, OR single/sub-bag for multi-spec single-mode
  - View 2 (dropout_2): neg-only subset (1..6 specs) for dual_mode

STRICT 0%-LEAK ASSERTION:
  Excludes 100% of val_enveda_np (n=250), val_fold0_np (n=1,000), val_fold0_timstof (n=500),
  and all fold == 0 or is_enveda_np molecules from unique_canon_mols.parquet.
  Asserts len(oof_train_ik14 & heldout_fold0_ik14) == 0.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
from typing import Any

import numpy as np
import polars as pl
import torch

sys.path.insert(0, "/workspace/casmi26/src")
sys.path.insert(0, "/workspace/casmi26/src/models")

from fp_10226_spec import FP_SELECTED_BITS
from train_spec2fp_10226 import (
    BENCH_DIR,
    ELECTRON_MASS,
    ENVEDA180_LIB_ID,
    ENVEDA_NP_LIB_ID,
    PACKED_DIR,
    Spec2FP10226,
    build_adduct_tables,
)
from train_ultrams_10226 import UltraMS10226

MSN_DATA_DIR = "/workspace/casmi26/data/msnovelist_10226"
OUT_DIR = "/workspace/casmi26/data/msnovelist_10226_oof_tmp"
S2F_CKPT_FMT = "/workspace/casmi26/checkpoints/spec2fp_10226_v2/fold{fold}/best_ema_fp16.pt"
S2F_CFG_FMT = "/workspace/casmi26/checkpoints/spec2fp_10226_v2/fold{fold}/config.json"
UMS_CKPT_FMT = "/workspace/casmi26/checkpoints/ultrams_10226_v2/fold{fold}/best_ema_fp16.pt"
UMS_CFG_FMT = "/workspace/casmi26/checkpoints/ultrams_10226_v2/fold{fold}/config.json"

SEED = 20261212


def _build_views_for_molecules(
    um_idxs: np.ndarray,
    mol_spec_offsets: np.ndarray,
    mol_spec_indices: np.ndarray,
    n_peaks: np.ndarray,
    polarity: np.ndarray,
    seed: int = SEED,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Build deterministic multi-spectrum views (full_bag, dropout_1, dropout_2) for selected molecules.

    Returns:
      view_spec_lists: list of 1D int64 arrays of spectrum indices (one per view)
      mol_view_rows:   (M, 3) int32 mapping molecule -> view row index (-1 if absent)
    """
    rng = np.random.default_rng(seed)
    M = len(um_idxs)
    mol_view_rows = np.full((M, 3), -1, dtype=np.int32)
    view_spec_lists: list[np.ndarray] = []

    for i, m in enumerate(um_idxs.tolist()):
        s0, s1 = int(mol_spec_offsets[m]), int(mol_spec_offsets[m + 1])
        s_all = mol_spec_indices[s0:s1]
        s_valid = s_all[n_peaks[s_all] > 0]
        n_v = len(s_valid)
        if n_v == 0:
            continue

        pols = polarity[s_valid]
        pos_s = s_valid[pols == 1]
        neg_s = s_valid[pols == 0]
        has_pos = len(pos_s) > 0
        has_neg = len(neg_s) > 0

        # View 0: Full bag (up to 16 spectra, balanced pos+neg if dual_mode)
        if n_v <= 16:
            v0 = s_valid.astype(np.int64)
        elif has_pos and has_neg:
            k_pos = min(len(pos_s), 8)
            k_neg = min(len(neg_s), 16 - k_pos)
            if k_pos + k_neg < 16:
                k_pos = min(len(pos_s), 16 - k_neg)
            v0 = np.concatenate([
                rng.choice(pos_s, size=k_pos, replace=False),
                rng.choice(neg_s, size=k_neg, replace=False),
            ]).astype(np.int64)
        else:
            v0 = rng.choice(s_valid, size=16, replace=False).astype(np.int64)

        mol_view_rows[i, 0] = len(view_spec_lists)
        view_spec_lists.append(v0)

        # View 1 & View 2: Realistic mode/spectrum dropout views
        if has_pos and has_neg:
            # View 1: pos_only subset (1..min(6, n_pos))
            kp = int(rng.integers(1, min(6, len(pos_s)) + 1))
            v1 = rng.choice(pos_s, size=kp, replace=False).astype(np.int64)
            mol_view_rows[i, 1] = len(view_spec_lists)
            view_spec_lists.append(v1)

            # View 2: neg_only subset (1..min(6, n_neg))
            kn = int(rng.integers(1, min(6, len(neg_s)) + 1))
            v2 = rng.choice(neg_s, size=kn, replace=False).astype(np.int64)
            mol_view_rows[i, 2] = len(view_spec_lists)
            view_spec_lists.append(v2)
        elif n_v >= 2:
            # Single-mode multi-spec: 50% single-spec, 50% sub-bag (2..min(4, n_v-1))
            if n_v == 2 or rng.random() < 0.50:
                k1 = 1
            else:
                k1 = int(rng.integers(2, min(4, n_v - 1) + 1))
            v1 = rng.choice(s_valid, size=k1, replace=False).astype(np.int64)
            mol_view_rows[i, 1] = len(view_spec_lists)
            view_spec_lists.append(v1)

    return view_spec_lists, mol_view_rows


def _load_packed_arrays() -> dict[str, np.ndarray]:
    return {
        "peak_mz": np.load(os.path.join(PACKED_DIR, "peak_mz.npy"), mmap_mode="r"),
        "peak_int": np.load(os.path.join(PACKED_DIR, "peak_int.npy"), mmap_mode="r"),
        "n_peaks": np.load(os.path.join(PACKED_DIR, "n_peaks.npy"), mmap_mode="r"),
        "precursor_mz": np.load(os.path.join(PACKED_DIR, "precursor_mz.npy"), mmap_mode="r"),
        "adduct_id": np.load(os.path.join(PACKED_DIR, "adduct_id.npy"), mmap_mode="r"),
        "polarity": np.load(os.path.join(PACKED_DIR, "polarity.npy"), mmap_mode="r"),
        "ce_ev": np.load(os.path.join(PACKED_DIR, "ce_ev.npy"), mmap_mode="r"),
        "ce_is_merged": np.load(os.path.join(PACKED_DIR, "ce_is_merged.npy"), mmap_mode="r"),
        "ce_min": np.load(os.path.join(PACKED_DIR, "ce_min.npy"), mmap_mode="r"),
        "ce_max": np.load(os.path.join(PACKED_DIR, "ce_max.npy"), mmap_mode="r"),
        "lib_id": np.load(os.path.join(PACKED_DIR, "lib_id.npy"), mmap_mode="r"),
    }


def _make_batch(
    packed: dict[str, np.ndarray],
    spec_lists: list[np.ndarray],
    device: torch.device,
) -> dict[str, Any]:
    B = len(spec_lists)
    bag_mol_list: list[int] = []
    bag_slot_list: list[int] = []
    spec_ids_list: list[int] = []
    max_bag = 1
    for bi, sids in enumerate(spec_lists):
        L = len(sids)
        if L > max_bag:
            max_bag = L
        for sl, sid in enumerate(sids.tolist()):
            spec_ids_list.append(sid)
            bag_mol_list.append(bi)
            bag_slot_list.append(sl)

    s_arr = np.asarray(spec_ids_list, dtype=np.int64)
    N = len(s_arr)

    peak_mz = np.array(packed["peak_mz"][s_arr], dtype=np.float32, copy=True)
    peak_int = np.array(packed["peak_int"][s_arr], dtype=np.float32, copy=True)
    n_peaks = np.array(packed["n_peaks"][s_arr], dtype=np.int16, copy=True)
    precursor_mz = np.array(packed["precursor_mz"][s_arr], dtype=np.float32, copy=True)
    adduct_id = np.array(packed["adduct_id"][s_arr], dtype=np.int16, copy=True)
    polarity = np.array(packed["polarity"][s_arr], dtype=np.int8, copy=True)
    ce_ev = np.array(packed["ce_ev"][s_arr], dtype=np.float32, copy=True)
    ce_is_merged = np.array(packed["ce_is_merged"][s_arr], dtype=np.int8, copy=True)
    ce_min = np.array(packed["ce_min"][s_arr], dtype=np.float32, copy=True)
    ce_max = np.array(packed["ce_max"][s_arr], dtype=np.float32, copy=True)
    lib_id = np.array(packed["lib_id"][s_arr], dtype=np.int8, copy=True)

    # Host-confirmed -ELECTRON_MASS fix on positive Enveda timsTOF spectra
    e180_pos = ((lib_id == ENVEDA180_LIB_ID) | (lib_id == ENVEDA_NP_LIB_ID)) & (polarity == 1)
    if np.any(e180_pos):
        precursor_mz[e180_pos] -= ELECTRON_MASS
        pmz_sub = peak_mz[e180_pos]
        nz = pmz_sub > 0.0
        pmz_sub[nz] -= ELECTRON_MASS
        peak_mz[e180_pos] = pmz_sub

    # Domain-shortcut free inputs (exact match to Spec2FP v2 & UltraMS v2 training/eval)
    inst_id = np.zeros(N, dtype=np.int8)
    base_peak_log = np.full(N, -1.0, dtype=np.float32)

    return {
        "peak_mz": torch.from_numpy(peak_mz).to(device, non_blocking=True),
        "peak_int": torch.from_numpy(peak_int).to(device, non_blocking=True),
        "n_peaks": torch.from_numpy(n_peaks).to(device, non_blocking=True),
        "precursor_mz": torch.from_numpy(precursor_mz).to(device, non_blocking=True),
        "adduct_id": torch.from_numpy(adduct_id).to(device, non_blocking=True),
        "polarity": torch.from_numpy(polarity).to(device, non_blocking=True),
        "ce_ev": torch.from_numpy(ce_ev).to(device, non_blocking=True),
        "ce_is_merged": torch.from_numpy(ce_is_merged).to(device, non_blocking=True),
        "ce_min": torch.from_numpy(ce_min).to(device, non_blocking=True),
        "ce_max": torch.from_numpy(ce_max).to(device, non_blocking=True),
        "inst_id": torch.from_numpy(inst_id).to(device, non_blocking=True),
        "base_peak_log": torch.from_numpy(base_peak_log).to(device, non_blocking=True),
        "bag_mol_idx": torch.tensor(bag_mol_list, dtype=torch.long, device=device),
        "bag_slot_idx": torch.tensor(bag_slot_list, dtype=torch.long, device=device),
        "n_mols": B,
        "max_bag": max_bag,
    }


def _encode_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Run strictly-OOF encoding on one assigned GPU (visible device 0..3 = phys GPUs 4..7)."""
    gpu_id = int(task["gpu_id"])
    family = str(task["family"])
    fold = int(task["fold"])
    view_spec_lists: list[np.ndarray] = task["view_spec_lists"]
    out_rows: np.ndarray = task["out_rows"]
    memmap_path: str = task["memmap_path"]
    batch_views = int(task["batch_views"])

    t0 = time.time()
    torch.cuda.set_device(gpu_id)
    device = torch.device(f"cuda:{gpu_id}")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    adduct_mult, adduct_off, adduct_chg, adduct_vocab_size = build_adduct_tables(PACKED_DIR)
    packed = _load_packed_arrays()

    if family == "spec2fp":
        ckpt_path = S2F_CKPT_FMT.format(fold=fold)
        cfg = json.load(open(S2F_CFG_FMT.format(fold=fold)))
        assert int(cfg["val_fold"]) == fold, f"Fold mismatch: {cfg['val_fold']} != {fold}"
        model = Spec2FP10226(
            adduct_vocab_size=adduct_vocab_size,
            adduct_mult=adduct_mult,
            adduct_off=adduct_off,
            adduct_chg=adduct_chg,
            d_model=int(cfg.get("d_model", 512)),
            n_heads=int(cfg.get("n_heads", 8)),
            d_ff=int(cfg.get("d_ff", 1536)),
            n_spec_layers=int(cfg.get("n_spec_layers", 8)),
            n_mol_layers=int(cfg.get("n_mol_layers", 2)),
            dropout=0.0,
            use_grad_checkpoint=False,
            mask_domain_shortcuts=True,
        ).to(device)
    elif family == "ultrams":
        ckpt_path = UMS_CKPT_FMT.format(fold=fold)
        cfg = json.load(open(UMS_CFG_FMT.format(fold=fold)))
        assert int(cfg["val_fold"]) == fold, f"Fold mismatch: {cfg['val_fold']} != {fold}"
        model = UltraMS10226(
            adduct_vocab_size=adduct_vocab_size,
            adduct_mult=adduct_mult,
            adduct_off=adduct_off,
            adduct_chg=adduct_chg,
            d_head=int(cfg.get("d_head", 512)),
            n_mol_heads=int(cfg.get("n_mol_heads", 8)),
            d_mol_ff=int(cfg.get("d_mol_ff", 1024)),
            n_mol_layers=int(cfg.get("n_mol_layers", 2)),
            mol_enc_hidden=int(cfg.get("mol_enc_hidden", 512)),
            max_peaks=int(cfg.get("max_peaks", 100)),
            dropout=0.0,
            backbone_dropout=0.0,
            use_grad_checkpoint=False,
            eval_spec_chunk=512,
            mask_domain_shortcuts=True,
        ).to(device)
    else:
        raise ValueError(f"Unknown family: {family}")

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
    sd_f32 = {k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}
    model.load_state_dict(sd_f32, strict=True)
    model.eval()

    out_mm = np.lib.format.open_memmap(memmap_path, mode="r+")
    n_views = len(view_spec_lists)
    n_specs_tot = 0

    with torch.no_grad():
        for i0 in range(0, n_views, batch_views):
            i1 = min(n_views, i0 + batch_views)
            sub_lists = view_spec_lists[i0:i1]
            n_specs_tot += sum(len(x) for x in sub_lists)
            batch = _make_batch(packed, sub_lists, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                mol_logits, _, _ = model.forward_spectra_to_mol(batch)
            logits_fp16 = mol_logits.float().clamp(-30.0, 30.0).cpu().numpy().astype(np.float16)
            out_mm[out_rows[i0:i1]] = logits_fp16

            if ((i0 // batch_views) + 1) % 40 == 0 or i1 == n_views:
                dt = time.time() - t0
                print(
                    f"  [{family} F{fold} gpu={gpu_id}] {i1:,}/{n_views:,} views "
                    f"({n_specs_tot:,} specs) in {dt:.1f}s ({i1/max(dt,1e-3):.0f} views/s)",
                    flush=True,
                )

    out_mm.flush()
    del out_mm, model
    torch.cuda.empty_cache()
    return {
        "family": family,
        "fold": fold,
        "gpu_id": gpu_id,
        "n_views": n_views,
        "n_specs": n_specs_tot,
        "sec": round(time.time() - t0, 2),
    }


def main() -> None:
    t_start = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    n_gpus = torch.cuda.device_count()
    assert n_gpus >= 4, f"Expected 4 visible GPUs (4,5,6,7), got {n_gpus}"
    print(f"[oof-gen] Visible GPUs: {n_gpus} ({[torch.cuda.get_device_name(i) for i in range(n_gpus)]})", flush=True)

    # 1. Build Strict 0%-Leak Heldout Set (Fold 0 + val_enveda_np + all val benchmarks)
    um = pl.read_parquet(
        os.path.join(PACKED_DIR, "unique_canon_mols.parquet"),
        columns=["mol_idx", "canon_ik14", "fold", "is_np_lib", "is_enveda_np"],
    )
    um_iks = um["canon_ik14"].to_list()
    um_fold = um["fold"].to_numpy().astype(np.int8)
    um_is_np = um["is_np_lib"].to_numpy().astype(bool)
    um_is_enp = um["is_enveda_np"].to_numpy().astype(bool)

    heldout_fold0_ik14: set[str] = {
        um_iks[i] for i in np.where((um_fold == 0) | um_is_enp)[0].tolist()
    }
    for fn in ("val_enveda_np_gt.parquet", "val_fold0_np_gt.parquet", "val_fold0_timstof_gt.parquet"):
        p = os.path.join(BENCH_DIR, fn)
        if os.path.exists(p):
            df_gt = pl.read_parquet(p, columns=["canon_ik14"])
            heldout_fold0_ik14.update(df_gt["canon_ik14"].to_list())

    # 2. Load MSNovelist-10226 training molecules (~is_val_internal)
    msn_df = pl.read_parquet(
        os.path.join(MSN_DATA_DIR, "molecules.parquet"),
        columns=["canon_ik14", "is_val_internal"],
    )
    msn_iks = msn_df["canon_ik14"].to_list()
    msn_is_val = msn_df["is_val_internal"].to_numpy().astype(bool)
    msn_train_ik_to_idx = {ik: i for i, (ik, iv) in enumerate(zip(msn_iks, msn_is_val)) if not iv}

    # Verify MSNovelist train itself has 0 overlap with heldout_fold0_ik14
    assert len(set(msn_train_ik_to_idx.keys()) & heldout_fold0_ik14) == 0

    mol_spec_offsets = np.load(os.path.join(PACKED_DIR, "mol_spec_offsets.npy"))
    mol_spec_indices = np.load(os.path.join(PACKED_DIR, "mol_spec_indices.npy"))
    n_peaks = np.load(os.path.join(PACKED_DIR, "n_peaks.npy"))
    polarity = np.load(os.path.join(PACKED_DIR, "polarity.npy"))

    # Select Folds 1, 2, 3, 4 non-enveda_np molecules present in MSNovelist train
    sel_um_idxs: list[int] = []
    sel_msn_idxs: list[int] = []
    sel_folds: list[int] = []
    sel_is_np: list[bool] = []
    oof_train_ik14: set[str] = set()

    for m in range(len(um_iks)):
        fk = int(um_fold[m])
        if fk not in (1, 2, 3, 4):
            continue
        if bool(um_is_enp[m]):
            continue
        ik = um_iks[m]
        msn_i = msn_train_ik_to_idx.get(ik)
        if msn_i is None:
            continue
        s0, s1 = int(mol_spec_offsets[m]), int(mol_spec_offsets[m + 1])
        s_all = mol_spec_indices[s0:s1]
        if not np.any(n_peaks[s_all] > 0):
            continue
        sel_um_idxs.append(m)
        sel_msn_idxs.append(msn_i)
        sel_folds.append(fk)
        sel_is_np.append(bool(um_is_np[m]))
        oof_train_ik14.add(ik)

    # STRICT 0%-LEAK ASSERTION (NON-NEGOTIABLE)
    assert len(oof_train_ik14 & heldout_fold0_ik14) == 0, (
        f"FATAL LEAK: {len(oof_train_ik14 & heldout_fold0_ik14)} overlap with heldout Fold 0 / val_enveda_np!"
    )
    sel_um_arr = np.asarray(sel_um_idxs, dtype=np.int32)
    sel_msn_arr = np.asarray(sel_msn_idxs, dtype=np.int32)
    sel_fold_arr = np.asarray(sel_folds, dtype=np.int8)
    sel_np_arr = np.asarray(sel_is_np, dtype=bool)
    assert np.all((sel_fold_arr >= 1) & (sel_fold_arr <= 4))

    print(
        f"[oof-gen] STRICT 0%-LEAK PASSED: M={len(sel_um_arr):,} OOF train mols "
        f"(NP={int(sel_np_arr.sum()):,}, e180={int((~sel_np_arr).sum()):,}, "
        f"heldout_fold0={len(heldout_fold0_ik14):,}, overlap=0)",
        flush=True,
    )

    # 3. Build deterministic multi-spectrum views for ALL M molecules
    view_spec_lists, s2f_view_rows = _build_views_for_molecules(
        sel_um_arr, mol_spec_offsets, mol_spec_indices, n_peaks, polarity, seed=SEED
    )
    n_s2f_views = len(view_spec_lists)

    # Map Fold 1 & 2 views to contiguous UltraMS rows (EXACT same spectrum subsets!)
    ums_view_rows = np.full_like(s2f_view_rows, -1)
    ums_view_spec_lists: list[np.ndarray] = []
    ums_view_fold: list[int] = []
    for i in range(len(sel_um_arr)):
        fk = int(sel_fold_arr[i])
        if fk not in (1, 2):
            continue
        for v in range(3):
            sr = int(s2f_view_rows[i, v])
            if sr >= 0:
                ums_view_rows[i, v] = len(ums_view_spec_lists)
                ums_view_spec_lists.append(view_spec_lists[sr])
                ums_view_fold.append(fk)
    n_ums_views = len(ums_view_spec_lists)
    ums_view_fold_arr = np.asarray(ums_view_fold, dtype=np.int8)

    est_gb = (n_s2f_views + n_ums_views) * FP_SELECTED_BITS * 2 / 1e9
    print(
        f"[oof-gen] Views built: Spec2FP F1-4 = {n_s2f_views:,} views "
        f"(full={int((s2f_view_rows[:,0]>=0).sum()):,}, drop1={int((s2f_view_rows[:,1]>=0).sum()):,}, "
        f"drop2={int((s2f_view_rows[:,2]>=0).sum()):,}) | "
        f"UltraMS F1-2 = {n_ums_views:,} matched views | Est disk = {est_gb:.2f} GB fp16",
        flush=True,
    )

    # Save index arrays
    np.save(os.path.join(OUT_DIR, "oof_mol_msn_idx.npy"), sel_msn_arr)
    np.save(os.path.join(OUT_DIR, "oof_mol_fold.npy"), sel_fold_arr)
    np.save(os.path.join(OUT_DIR, "oof_mol_is_np.npy"), sel_np_arr)
    np.save(os.path.join(OUT_DIR, "oof_s2f_view_rows.npy"), s2f_view_rows)
    np.save(os.path.join(OUT_DIR, "oof_ums_view_rows.npy"), ums_view_rows)

    # Pre-allocate memmap output files
    s2f_mm_path = os.path.join(OUT_DIR, "s2f_logits_fp16.npy")
    ums_mm_path = os.path.join(OUT_DIR, "ums_logits_fp16.npy")
    mm_s2f = np.lib.format.open_memmap(s2f_mm_path, mode="w+", dtype=np.float16, shape=(n_s2f_views, FP_SELECTED_BITS))
    del mm_s2f
    mm_ums = np.lib.format.open_memmap(ums_mm_path, mode="w+", dtype=np.float16, shape=(n_ums_views, FP_SELECTED_BITS))
    del mm_ums

    ctx = mp.get_context("spawn")

    # 4. Phase A: Encode Spec2FP-10226 v2 Folds 1, 2, 3, 4 simultaneously across GPUs 0,1,2,3 (phys 4,5,6,7)
    print("\n[oof-gen] Phase A: Encoding Spec2FP-10226 v2 Folds 1, 2, 3, 4 across 4 GPUs...", flush=True)
    s2f_tasks = []
    for gpu_i, fk in enumerate([1, 2, 3, 4]):
        m_mask = sel_fold_arr == fk
        rows = s2f_view_rows[m_mask].reshape(-1)
        rows = rows[rows >= 0]
        # Sort rows by view length (spectrum count) for fast GPU batching!
        lens = np.array([len(view_spec_lists[r]) for r in rows], dtype=np.int32)
        order = np.argsort(lens)
        rows_sorted = rows[order]
        specs_sorted = [view_spec_lists[int(r)] for r in rows_sorted]
        s2f_tasks.append({
            "gpu_id": gpu_i,
            "family": "spec2fp",
            "fold": fk,
            "view_spec_lists": specs_sorted,
            "out_rows": rows_sorted,
            "memmap_path": s2f_mm_path,
            "batch_views": 384,
        })

    with ctx.Pool(processes=4) as pool:
        s2f_stats = pool.map(_encode_worker, s2f_tasks)
    print(f"[oof-gen] Phase A complete: {s2f_stats}", flush=True)

    # 5. Phase B: Encode UltraMS-10226 v2 Folds 1, 2 across 4 GPUs (2 shards per fold!)
    print("\n[oof-gen] Phase B: Encoding UltraMS-10226 v2 Folds 1, 2 across 4 GPUs...", flush=True)
    ums_tasks = []
    gpu_cursor = 0
    for fk in [1, 2]:
        rows = np.where(ums_view_fold_arr == fk)[0].astype(np.int64)
        lens = np.array([len(ums_view_spec_lists[r]) for r in rows], dtype=np.int32)
        order = np.argsort(lens)
        rows_sorted = rows[order]
        # Interleave into 2 balanced shards across 2 GPUs
        for shard in range(2):
            sh_rows = rows_sorted[shard::2]
            sh_specs = [ums_view_spec_lists[int(r)] for r in sh_rows]
            ums_tasks.append({
                "gpu_id": gpu_cursor,
                "family": "ultrams",
                "fold": fk,
                "view_spec_lists": sh_specs,
                "out_rows": sh_rows,
                "memmap_path": ums_mm_path,
                "batch_views": 256,
            })
            gpu_cursor += 1

    with ctx.Pool(processes=4) as pool:
        ums_stats = pool.map(_encode_worker, ums_tasks)
    print(f"[oof-gen] Phase B complete: {ums_stats}", flush=True)

    # 6. Sanity Verification: Check Finite + Empirical OOF BCE & F1@0.5 vs GT FP10226
    print("\n[oof-gen] Running OOF quality & non-overfitting sanity audit...", flush=True)
    fp_packed_all = np.load(os.path.join(MSN_DATA_DIR, "fp_packed.npy"), mmap_mode="r")
    s2f_mm = np.load(s2f_mm_path, mmap_mode="r")
    ums_mm = np.load(ums_mm_path, mmap_mode="r")

    # Verify zero NaN/Inf across random chunks + full bounds check
    for tag, arr in [("s2f", s2f_mm), ("ums", ums_mm)]:
        n_bad = 0
        for i0 in range(0, len(arr), 16384):
            blk = arr[i0 : i0 + 16384]
            n_bad += int((~np.isfinite(blk)).sum())
        assert n_bad == 0, f"FATAL: {n_bad} non-finite entries in {tag}!"

    # Sample 2,000 NP molecules from Fold 1 & 2 and compute genuine OOF BCE and F1@0.5
    rng_chk = np.random.default_rng(12345)
    np_f12 = np.where(sel_np_arr & ((sel_fold_arr == 1) | (sel_fold_arr == 2)))[0]
    probe_idx = rng_chk.choice(np_f12, size=min(2000, len(np_f12)), replace=False)
    y_probe = np.unpackbits(fp_packed_all[sel_msn_arr[probe_idx]], axis=1, bitorder="big")[:, :FP_SELECTED_BITS].astype(np.float32)

    def _audit_logits(z_fp16: np.ndarray, y: np.ndarray) -> dict[str, float]:
        z = z_fp16.astype(np.float32)
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
        bce = float(np.mean(np.logaddexp(0.0, z) - y * z))
        pred = (p >= 0.5).astype(np.float32)
        tp = (pred * y).sum(axis=1)
        fp = (pred * (1.0 - y)).sum(axis=1)
        fn = ((1.0 - pred) * y).sum(axis=1)
        f1 = float(np.mean((2.0 * tp) / np.maximum(2.0 * tp + fp + fn, 1e-6)))
        return {"bce": round(bce, 5), "mol_f1": round(f1, 4), "mean_p": round(float(p.mean()), 5)}

    s2f_full_audit = _audit_logits(s2f_mm[s2f_view_rows[probe_idx, 0]], y_probe)
    ums_full_audit = _audit_logits(ums_mm[ums_view_rows[probe_idx, 0]], y_probe)
    ens_full_audit = _audit_logits(
        0.5 * s2f_mm[s2f_view_rows[probe_idx, 0]].astype(np.float32)
        + 0.5 * ums_mm[ums_view_rows[probe_idx, 0]].astype(np.float32),
        y_probe,
    )
    # Also audit dropout views (where available)
    has_d1 = s2f_view_rows[probe_idx, 1] >= 0
    s2f_d1_audit = _audit_logits(s2f_mm[s2f_view_rows[probe_idx[has_d1], 1]], y_probe[has_d1])

    total_sec = time.time() - t_start
    meta = {
        "n_oof_mols": int(len(sel_um_arr)),
        "n_np_mols": int(sel_np_arr.sum()),
        "n_e180_mols": int((~sel_np_arr).sum()),
        "n_s2f_views": int(n_s2f_views),
        "n_ums_views": int(n_ums_views),
        "heldout_fold0_ik14_count": int(len(heldout_fold0_ik14)),
        "leak_overlap": 0,
        "s2f_stats": s2f_stats,
        "ums_stats": ums_stats,
        "sanity_audit_np_f12_2000": {
            "spec2fp_full_bag": s2f_full_audit,
            "ultrams_full_bag": ums_full_audit,
            "ens_50_50_full_bag": ens_full_audit,
            "spec2fp_dropout1": s2f_d1_audit,
        },
        "total_sec": round(total_sec, 2),
        "disk_gb": round(
            (os.path.getsize(s2f_mm_path) + os.path.getsize(ums_mm_path)) / 1e9, 2
        ),
    }
    with open(os.path.join(OUT_DIR, "oof_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(
        f"\n[oof-gen] DONE in {total_sec:.1f}s | Disk={meta['disk_gb']:.2f} GB | "
        f"Audit (NP F1-2 OOF): S2F full={s2f_full_audit} | UMS full={ums_full_audit} | "
        f"Ens50/50={ens_full_audit} | S2F drop1={s2f_d1_audit}",
        flush=True,
    )


if __name__ == "__main__":
    main()
