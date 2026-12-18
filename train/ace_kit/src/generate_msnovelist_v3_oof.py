#!/usr/bin/env python3
"""Generate strictly 0%-leak Real Out-of-Fold (OOF) predicted 10,226-bit FP logits for MSNovelist-10226 v3.

Adds FULL 4-fold DreaMS-10226 real OOF views on top of Spec2FP-10226 v2 (Folds 1-4) and UltraMS-10226 v2 (Folds 1-2):
  - Spec2FP-10226 v2 Folds 1, 2, 3, 4 -> 493,820 views (10.10 GB FP16)
  - DreaMS-10226     Folds 1, 2, 3, 4 -> 493,820 views (10.10 GB FP16) [NEW! r=0.75 orthogonal to Spec2FP!]
  - UltraMS-10226 v2 Folds 1, 2       -> 247,085 views ( 5.05 GB FP16)
  Total temp disk: ~25.25 GB (deleted right after MSNovelist v3 training completes).

Runs cleanly on 2 visible GPUs (e.g. CUDA_VISIBLE_DEVICES=2,3).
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
from generate_msnovelist_v2_oof import (
    MSN_DATA_DIR,
    S2F_CFG_FMT,
    S2F_CKPT_FMT,
    SEED,
    UMS_CFG_FMT,
    UMS_CKPT_FMT,
    _build_views_for_molecules,
    _load_packed_arrays,
    _make_batch,
)
from train_dreams_10226 import DreaMS10226
from train_spec2fp_10226 import BENCH_DIR, PACKED_DIR, Spec2FP10226, build_adduct_tables
from train_ultrams_10226 import UltraMS10226

OUT_DIR = "/workspace/casmi26/data/msnovelist_10226_v3_oof_tmp"
DRM_CKPT_FMT = "/workspace/casmi26/checkpoints/dreams_10226/fold{fold}/best_ema_fp16.pt"
DRM_CFG_FMT = "/workspace/casmi26/checkpoints/dreams_10226/fold{fold}/config.json"


def _encode_worker_v3(task: dict[str, Any]) -> dict[str, Any]:
    """Run strictly-OOF encoding on one assigned visible GPU."""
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
        model: torch.nn.Module = Spec2FP10226(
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
        amp_dtype = torch.bfloat16
    elif family == "dreams":
        ckpt_path = DRM_CKPT_FMT.format(fold=fold)
        cfg = json.load(open(DRM_CFG_FMT.format(fold=fold)))
        assert int(cfg["val_fold"]) == fold, f"Fold mismatch: {cfg['val_fold']} != {fold}"
        assert int(cfg.get("n_enveda_np_in_train", -1)) == 0, f"Leak check failed on DreaMS F{fold}"
        model = DreaMS10226(
            adduct_vocab_size=adduct_vocab_size,
            adduct_mult=adduct_mult,
            adduct_off=adduct_off,
            adduct_chg=adduct_chg,
            d_head=int(cfg.get("d_head", 512)),
            n_mol_heads=int(cfg.get("n_mol_heads", 8)),
            d_mol_ff=int(cfg.get("d_mol_ff", 1536)),
            n_mol_layers=int(cfg.get("n_mol_layers", 2)),
            mol_enc_hidden=int(cfg.get("mol_enc_hidden", 512)),
            max_peaks=int(cfg.get("max_peaks", 60)),
            dropout=0.0,
            backbone_dropout=0.0,
            gc_fourier=False,
            gc_transformer=False,
            eval_spec_chunk=512,
            mask_domain_shortcuts=True,
        ).to(device)
        amp_dtype = torch.float16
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
        amp_dtype = torch.bfloat16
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
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                mol_logits, _, _ = model.forward_spectra_to_mol(batch)
            logits_fp16 = mol_logits.float().clamp(-30.0, 30.0).cpu().numpy().astype(np.float16)
            out_mm[out_rows[i0:i1]] = logits_fp16

            if ((i0 // batch_views) + 1) % 60 == 0 or i1 == n_views:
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


def _run_tasks_on_gpus(ctx: mp.context.BaseContext, tasks: list[dict[str, Any]], n_gpus: int) -> list[dict[str, Any]]:
    """Run tasks in waves of `n_gpus` workers (assigning gpu_id = idx % n_gpus)."""
    all_stats: list[dict[str, Any]] = []
    for i0 in range(0, len(tasks), n_gpus):
        wave = tasks[i0 : i0 + n_gpus]
        for j, t in enumerate(wave):
            t["gpu_id"] = j
        with ctx.Pool(processes=len(wave)) as pool:
            stats = pool.map(_encode_worker_v3, wave)
        all_stats.extend(stats)
    return all_stats


def main() -> None:
    t_start = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    n_gpus = torch.cuda.device_count()
    assert n_gpus >= 1, "No CUDA GPUs visible!"
    print(f"[oof-v3] Visible GPUs: {n_gpus} ({[torch.cuda.get_device_name(i) for i in range(n_gpus)]})", flush=True)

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
    assert len(set(msn_train_ik_to_idx.keys()) & heldout_fold0_ik14) == 0

    mol_spec_offsets = np.load(os.path.join(PACKED_DIR, "mol_spec_offsets.npy"))
    mol_spec_indices = np.load(os.path.join(PACKED_DIR, "mol_spec_indices.npy"))
    n_peaks = np.load(os.path.join(PACKED_DIR, "n_peaks.npy"))
    polarity = np.load(os.path.join(PACKED_DIR, "polarity.npy"))

    sel_um_idxs: list[int] = []
    sel_msn_idxs: list[int] = []
    sel_folds: list[int] = []
    sel_is_np: list[bool] = []
    oof_train_ik14: set[str] = set()

    for m in range(len(um_iks)):
        fk = int(um_fold[m])
        if fk not in (1, 2, 3, 4) or bool(um_is_enp[m]):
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

    assert len(oof_train_ik14 & heldout_fold0_ik14) == 0, "FATAL LEAK!"
    sel_um_arr = np.asarray(sel_um_idxs, dtype=np.int32)
    sel_msn_arr = np.asarray(sel_msn_idxs, dtype=np.int32)
    sel_fold_arr = np.asarray(sel_folds, dtype=np.int8)
    sel_np_arr = np.asarray(sel_is_np, dtype=bool)
    assert np.all((sel_fold_arr >= 1) & (sel_fold_arr <= 4))

    print(
        f"[oof-v3] STRICT 0%-LEAK PASSED: M={len(sel_um_arr):,} OOF train mols "
        f"(NP={int(sel_np_arr.sum()):,}, e180={int((~sel_np_arr).sum()):,}, overlap=0)",
        flush=True,
    )

    # 3. Deterministic multi-spectrum views (EXACT same subsets for Spec2FP, DreaMS, UltraMS!)
    view_spec_lists, s2f_view_rows = _build_views_for_molecules(
        sel_um_arr, mol_spec_offsets, mol_spec_indices, n_peaks, polarity, seed=SEED
    )
    n_s2f_views = len(view_spec_lists)

    # UltraMS Folds 1 & 2 (exact same views)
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

    est_gb = (2 * n_s2f_views + n_ums_views) * FP_SELECTED_BITS * 2 / 1e9
    print(
        f"[oof-v3] Views: Spec2FP F1-4={n_s2f_views:,} | DreaMS F1-4={n_s2f_views:,} | "
        f"UltraMS F1-2={n_ums_views:,} | Est disk={est_gb:.2f} GB fp16",
        flush=True,
    )

    np.save(os.path.join(OUT_DIR, "oof_mol_msn_idx.npy"), sel_msn_arr)
    np.save(os.path.join(OUT_DIR, "oof_mol_fold.npy"), sel_fold_arr)
    np.save(os.path.join(OUT_DIR, "oof_mol_is_np.npy"), sel_np_arr)
    np.save(os.path.join(OUT_DIR, "oof_s2f_view_rows.npy"), s2f_view_rows)
    np.save(os.path.join(OUT_DIR, "oof_ums_view_rows.npy"), ums_view_rows)

    s2f_mm_path = os.path.join(OUT_DIR, "s2f_logits_fp16.npy")
    drm_mm_path = os.path.join(OUT_DIR, "drm_logits_fp16.npy")
    ums_mm_path = os.path.join(OUT_DIR, "ums_logits_fp16.npy")
    for p, n_v in [(s2f_mm_path, n_s2f_views), (drm_mm_path, n_s2f_views), (ums_mm_path, n_ums_views)]:
        mm = np.lib.format.open_memmap(p, mode="w+", dtype=np.float16, shape=(n_v, FP_SELECTED_BITS))
        del mm

    ctx = mp.get_context("spawn")

    # Build fold tasks for Spec2FP F1-4 and DreaMS F1-4
    def _build_f14_tasks(family: str, mm_path: str, batch_views: int) -> list[dict[str, Any]]:
        tasks = []
        for fk in [1, 2, 3, 4]:
            m_mask = sel_fold_arr == fk
            rows = s2f_view_rows[m_mask].reshape(-1)
            rows = rows[rows >= 0]
            lens = np.array([len(view_spec_lists[r]) for r in rows], dtype=np.int32)
            order = np.argsort(lens)
            rows_sorted = rows[order]
            specs_sorted = [view_spec_lists[int(r)] for r in rows_sorted]
            tasks.append({
                "gpu_id": 0,
                "family": family,
                "fold": fk,
                "view_spec_lists": specs_sorted,
                "out_rows": rows_sorted,
                "memmap_path": mm_path,
                "batch_views": batch_views,
            })
        return tasks

    print("\n[oof-v3] Phase A: Spec2FP-10226 v2 Folds 1..4...", flush=True)
    s2f_stats = _run_tasks_on_gpus(ctx, _build_f14_tasks("spec2fp", s2f_mm_path, 384), n_gpus)
    print(f"[oof-v3] Phase A complete: {s2f_stats}", flush=True)

    print("\n[oof-v3] Phase B: DreaMS-10226 Folds 1..4...", flush=True)
    drm_stats = _run_tasks_on_gpus(ctx, _build_f14_tasks("dreams", drm_mm_path, 384), n_gpus)
    print(f"[oof-v3] Phase B complete: {drm_stats}", flush=True)

    print("\n[oof-v3] Phase C: UltraMS-10226 v2 Folds 1..2...", flush=True)
    ums_tasks = []
    for fk in [1, 2]:
        rows = np.where(ums_view_fold_arr == fk)[0].astype(np.int64)
        lens = np.array([len(ums_view_spec_lists[r]) for r in rows], dtype=np.int32)
        order = np.argsort(lens)
        rows_sorted = rows[order]
        specs_sorted = [ums_view_spec_lists[int(r)] for r in rows_sorted]
        ums_tasks.append({
            "gpu_id": 0,
            "family": "ultrams",
            "fold": fk,
            "view_spec_lists": specs_sorted,
            "out_rows": rows_sorted,
            "memmap_path": ums_mm_path,
            "batch_views": 256,
        })
    ums_stats = _run_tasks_on_gpus(ctx, ums_tasks, n_gpus)
    print(f"[oof-v3] Phase C complete: {ums_stats}", flush=True)

    # Sanity verification (0 NaN/Inf + empirical 3-way OOF BCE/F1 audit)
    print("\n[oof-v3] Running OOF quality & finite sanity audit...", flush=True)
    fp_packed_all = np.load(os.path.join(MSN_DATA_DIR, "fp_packed.npy"), mmap_mode="r")
    s2f_mm = np.load(s2f_mm_path, mmap_mode="r")
    drm_mm = np.load(drm_mm_path, mmap_mode="r")
    ums_mm = np.load(ums_mm_path, mmap_mode="r")

    for tag, arr in [("s2f", s2f_mm), ("drm", drm_mm), ("ums", ums_mm)]:
        n_bad = 0
        for i0 in range(0, len(arr), 16384):
            blk = arr[i0 : i0 + 16384]
            n_bad += int((~np.isfinite(blk)).sum())
        assert n_bad == 0, f"FATAL: {n_bad} non-finite entries in {tag}!"

    rng_chk = np.random.default_rng(12345)
    np_f12 = np.where(sel_np_arr & ((sel_fold_arr == 1) | (sel_fold_arr == 2)))[0]
    probe_idx = rng_chk.choice(np_f12, size=min(2000, len(np_f12)), replace=False)
    y_probe = np.unpackbits(fp_packed_all[sel_msn_arr[probe_idx]], axis=1, bitorder="big")[:, :FP_SELECTED_BITS].astype(np.float32)

    def _audit_logits(z_arr: np.ndarray, y: np.ndarray) -> dict[str, float]:
        z = z_arr.astype(np.float32)
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
        bce = float(np.mean(np.logaddexp(0.0, z) - y * z))
        pred = (p >= 0.5).astype(np.float32)
        tp = (pred * y).sum(axis=1)
        fp = (pred * (1.0 - y)).sum(axis=1)
        fn = ((1.0 - pred) * y).sum(axis=1)
        f1 = float(np.mean((2.0 * tp) / np.maximum(2.0 * tp + fp + fn, 1e-6)))
        return {"bce": round(bce, 5), "mol_f1": round(f1, 4), "mean_p": round(float(p.mean()), 5)}

    zs = s2f_mm[s2f_view_rows[probe_idx, 0]].astype(np.float32)
    zd = drm_mm[s2f_view_rows[probe_idx, 0]].astype(np.float32)
    zu = ums_mm[ums_view_rows[probe_idx, 0]].astype(np.float32)
    z3 = 0.4638 * zs + 0.0925 * zu + 0.3243 * np.clip(zd, -25.0, 25.0) - 0.1896

    audit = {
        "spec2fp_full": _audit_logits(zs, y_probe),
        "dreams_full": _audit_logits(zd, y_probe),
        "ultrams_full": _audit_logits(zu, y_probe),
        "ens_3way_full": _audit_logits(z3, y_probe),
        "r_s2f_drm": round(float(np.corrcoef(zs.ravel(), zd.ravel())[0, 1]), 4),
    }

    total_sec = time.time() - t_start
    meta = {
        "n_oof_mols": int(len(sel_um_arr)),
        "n_s2f_views": int(n_s2f_views),
        "n_drm_views": int(n_s2f_views),
        "n_ums_views": int(n_ums_views),
        "leak_overlap": 0,
        "s2f_stats": s2f_stats,
        "drm_stats": drm_stats,
        "ums_stats": ums_stats,
        "audit_np_f12_2000": audit,
        "total_sec": round(total_sec, 2),
        "disk_gb": round(
            (os.path.getsize(s2f_mm_path) + os.path.getsize(drm_mm_path) + os.path.getsize(ums_mm_path)) / 1e9, 2
        ),
    }
    with open(os.path.join(OUT_DIR, "oof_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\n[oof-v3] DONE in {total_sec:.1f}s | Disk={meta['disk_gb']:.2f} GB | Audit={audit}", flush=True)


if __name__ == "__main__":
    main()
