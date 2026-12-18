#!/usr/bin/env python3
"""Spec2FP-10226 v2 (+ExtLib-Mega-Clean): Calibrated 10,226-Bit Multi-Spectrum Transformer.

Drop-in replacement for Spec2FP-10226 v1 (exact same 55.86M / 111.8 MB fp16 architecture,
mask_domain_shortcuts=True with inst_id=0, base_peak_log=-1.0 in both train & eval).

Key v2 upgrades over v1:
  1. Unified 0%-leak 355,346-molecule training store combining Fold!=0 train.parquet
     (217,948 mols) + strictly 0%-leak ExtLib-Mega-Clean (196,508 mols; 137,398 brand-new
     canon_ik14 scaffolds + 59,110 multi-instrument/neg-mode augmented train mols;
     125,154 negative-mode spectra). Merged by canon_ik14 so zero duplicate molecules
     ever collide as false negatives in InfoNCE or b@z ranking loss.
  2. Stratified mass-clustered batch sampling: 60% original train (44% NP + 16% e180)
     + 40% ExtLib-Mega-Clean (14% neg-bearing ExtLib + 12% non-taeyangg4 NP/metabolite
     ExtLib + 14% high-MW taeyangg4 novel scaffolds), upsampling MW >= 250 Da & neg-mode
     bags, plus cross-source multi-instrument bags on shared molecules.
  3. Warm-starts 100% of weights (strict=True) from Spec2FP-10226 v1 Fold 0 EMA fp16,
     using gentle differential LR + cosine schedule.
  4. Mild global-batch calibrated b @ z listwise ranking auxiliary loss directly on
     mol_fp_logits against all 2,048 global mass-clustered binary fingerprints,
     teaching fp_head to sharpen hard-isomer margins and self-calibrate bit-density bias.
  5. Evaluates raw b@z, calibrated b@(z+c) (c selected on val_fold0_np), COS, and FUSED
     on val_enveda_np, val_fold0_np, and val_fold0_timstof; strict fp16 verification
     (weights_only=True, strict=True, 0 NaN/Inf) and automatic fp32 cleanup.
"""

from __future__ import annotations

import argparse
import datetime
import glob
import json
import math
import multiprocessing as mp
import os
import sys
import time
from typing import Any

import numpy as np
import polars as pl
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, IterableDataset

sys.path.insert(0, "/workspace/casmi26/src")
sys.path.insert(0, "/workspace/casmi26/src/models")

from fp_10226_spec import FP_BITS_SHA256, FP_PACKED_BYTES, FP_SELECTED_BITS, load_fp_bits
from train_spec2fp_10226 import (
    BENCH_DIR,
    ELECTRON_MASS,
    ENVEDA180_LIB_ID,
    ENVEDA_NP_LIB_ID,
    FP_TOTAL_BITS,
    MAX_PEAKS,
    PACKED_DIR,
    VAL_BENCHMARKS,
    CandidateCatalog10226,
    GPUFP10226Unpacker,
    ModelEMA,
    PackedDataStore10226,
    Spec2FP10226,
    _compute_pool_metrics,
    _zscore_np,
    build_adduct_tables,
    build_eval_suite,
    featurize_formulas,
    load_eval_split_tensors,
    run_fpnet_head_to_head,
    symmetric_infonce_loss,
    verify_fp16_checkpoint,
)

SEED = 20261209
EXTLIB_PACK_DIR = os.path.join(PACKED_DIR, "extlib_mega_10226_all")
DEFAULT_WARM_START = ""
CAL_OFFSETS = (0.0, 0.50, 0.75, 1.00, 1.25, 1.50, 1.75)


# ==============================================================================
# Unified 0%-Leak Combined Data Store (train_fold!=0 + ExtLib-Mega-Clean)
# ==============================================================================
class CombinedDataStore10226:
    """Unified canon_ik14-deduplicated store merging PackedDataStore10226 + ExtLib-Mega-Clean."""

    def __init__(
        self,
        train_store: PackedDataStore10226,
        ext_dir: str = EXTLIB_PACK_DIR,
        val_fold: int = 0,
    ) -> None:
        self.train_store = train_store
        self.ext_dir = ext_dir
        self.val_fold = val_fold

        # Load ExtLib packed arrays (mmap)
        self.ext_peak_mz = np.load(os.path.join(ext_dir, "peak_mz.npy"), mmap_mode="r")
        self.ext_peak_int = np.load(os.path.join(ext_dir, "peak_int.npy"), mmap_mode="r")
        self.ext_n_peaks = np.load(os.path.join(ext_dir, "n_peaks.npy"), mmap_mode="r")
        self.ext_precursor_mz = np.load(os.path.join(ext_dir, "precursor_mz.npy"), mmap_mode="r")
        self.ext_adduct_id = np.load(os.path.join(ext_dir, "adduct_id.npy"), mmap_mode="r")
        self.ext_polarity = np.load(os.path.join(ext_dir, "polarity.npy"), mmap_mode="r")
        self.ext_ce_ev = np.load(os.path.join(ext_dir, "ce_ev.npy"), mmap_mode="r")
        self.ext_ce_is_merged = np.load(os.path.join(ext_dir, "ce_is_merged.npy"), mmap_mode="r")
        self.ext_ce_min = np.load(os.path.join(ext_dir, "ce_min.npy"), mmap_mode="r")
        self.ext_ce_max = np.load(os.path.join(ext_dir, "ce_max.npy"), mmap_mode="r")
        self.ext_mol_spec_offsets = np.load(os.path.join(ext_dir, "mol_spec_offsets.npy"))
        self.ext_mol_spec_indices = np.load(os.path.join(ext_dir, "mol_spec_indices.npy"))
        self.ext_fp_packed = np.load(os.path.join(ext_dir, "fp10226_packed.npy"), mmap_mode="r")
        self.ext_max_peaks = int(self.ext_peak_mz.shape[1])

        em_df = pl.read_parquet(os.path.join(ext_dir, "unique_ext_mols.parquet"))
        ext_iks = em_df["canon_ik14"].to_list()
        ext_forms = em_df["canon_formula"].to_list()
        ext_masses = em_df["exact_mass"].to_numpy().astype(np.float32)
        ext_has_neg = em_df["has_neg"].to_numpy().astype(bool)
        ext_is_t4_only = em_df["is_taeyangg4_only"].to_numpy().astype(bool)
        ext_train_fold = em_df["train_fold"].to_numpy().astype(np.int8)

        # STRICT 0%-LEAK VERIFICATION against ALL heldout molecules of val_fold + is_enveda_np
        heldout_foldk_ik14: set[str] = {
            train_store.mol_canon_ik14[i]
            for i in np.where((train_store.mol_fold == val_fold) | train_store.mol_is_enveda_np)[0].tolist()
        }
        gt_paths = [os.path.join(BENCH_DIR, "val_enveda_np_gt.parquet")]
        gt_paths.extend(sorted(glob.glob(os.path.join(BENCH_DIR, f"val_fold{val_fold}_*_gt.parquet"))))
        for gt_path in gt_paths:
            if os.path.exists(gt_path):
                gt = pl.read_parquet(gt_path)
                heldout_foldk_ik14.update(gt["canon_ik14"].to_list())

        # Dynamically exclude 100% of heldout_foldk_ik14 from BOTH train_store and ExtLib
        tr_keep_mask = np.array(
            [train_store.mol_canon_ik14[m] not in heldout_foldk_ik14 for m in train_store.train_mols.tolist()],
            dtype=bool,
        )
        tr_mols = train_store.train_mols[tr_keep_mask]
        tr_is_np = train_store.train_is_np[tr_keep_mask]

        ext_keep_mask = np.array([ik not in heldout_foldk_ik14 for ik in ext_iks], dtype=bool)
        self.n_ext_dropped_fold = int((~ext_keep_mask).sum())
        self.heldout_foldk_count = len(heldout_foldk_ik14)
        self.n_enveda_np_in_train = 0

        # Build unified canon_ik14-deduplicated molecule table:
        #   [0 .. N_tr-1]          : all leak-free train_mols (with optional ext_idx link)
        #   [N_tr .. N_tr+N_nov-1] : novel ExtLib molecules not in train_mols
        n_tr = len(tr_mols)
        tr_ik_to_uid: dict[str, int] = {}
        for uid, tm in enumerate(tr_mols.tolist()):
            tr_ik_to_uid[train_store.mol_canon_ik14[tm]] = uid

        ext_idx_for_tr = np.full(n_tr, -1, dtype=np.int32)
        nov_ext_idxs: list[int] = []
        for e_idx in np.where(ext_keep_mask)[0].tolist():
            ik = ext_iks[e_idx]
            uid = tr_ik_to_uid.get(ik)
            if uid is not None:
                ext_idx_for_tr[uid] = e_idx
            else:
                nov_ext_idxs.append(e_idx)

        # EXPLICIT ZERO-LEAK ASSERTION on unified training universe
        train_ik14: set[str] = set(tr_ik_to_uid.keys()) | {ext_iks[i] for i in nov_ext_idxs}
        assert len(train_ik14 & heldout_foldk_ik14) == 0, (
            f"CRITICAL LEAKAGE: {len(train_ik14 & heldout_foldk_ik14)} heldout Fold-{val_fold} mols in unified store!"
        )
        assert not np.any(train_store.mol_fold[tr_mols] == val_fold)
        assert not np.any(train_store.mol_is_enveda_np[tr_mols])

        n_nov = len(nov_ext_idxs)
        n_total = n_tr + n_nov
        nov_ext_arr = np.array(nov_ext_idxs, dtype=np.int32)

        # Unified arrays indexed by uid in [0 .. n_total-1]
        self.u_train_mol_idx = np.full(n_total, -1, dtype=np.int32)
        self.u_train_mol_idx[:n_tr] = tr_mols

        self.u_ext_mol_idx = np.full(n_total, -1, dtype=np.int32)
        self.u_ext_mol_idx[:n_tr] = ext_idx_for_tr
        self.u_ext_mol_idx[n_tr:] = nov_ext_arr

        self.u_exact_mass = np.empty(n_total, dtype=np.float32)
        self.u_exact_mass[:n_tr] = train_store.mol_exact_mass[tr_mols]
        self.u_exact_mass[n_tr:] = ext_masses[nov_ext_arr]

        nov_formula_feat = featurize_formulas([ext_forms[i] for i in nov_ext_idxs])
        self.u_formula_feat = np.empty((n_total, train_store.mol_formula_feat.shape[1]), dtype=np.float32)
        self.u_formula_feat[:n_tr] = train_store.mol_formula_feat[tr_mols]
        self.u_formula_feat[n_tr:] = nov_formula_feat

        # Unified packed FPs in RAM (~454 MB for 355K x 1279 uint8 -> zero disk seek!)
        self.u_fp_packed = np.empty((n_total, FP_PACKED_BYTES), dtype=np.uint8)
        self.u_fp_packed[:n_tr] = train_store.mol_fp_packed[tr_mols]
        self.u_fp_packed[n_tr:] = self.ext_fp_packed[nov_ext_arr]

        # Unified bit frequencies across all 355K leak-free molecules
        bit_counts = np.zeros(FP_TOTAL_BITS, dtype=np.int64)
        for i0 in range(0, n_total, 16384):
            sub = np.unpackbits(self.u_fp_packed[i0 : i0 + 16384], axis=1, bitorder="big")[:, :FP_TOTAL_BITS]
            bit_counts += sub.sum(axis=0, dtype=np.int64)
        self.mol_bit_freqs = (bit_counts / float(n_total)).astype(np.float32)

        # Precompute train-side negative-mode presence for train_np molecules
        tr_has_neg = np.zeros(n_tr, dtype=bool)
        for uid, tm in enumerate(tr_mols.tolist()):
            s0, s1 = int(train_store.mol_spec_offsets[tm]), int(train_store.mol_spec_offsets[tm + 1])
            s_idx = train_store.mol_spec_indices[s0:s1]
            if np.any((train_store.n_peaks[s_idx] > 0) & (train_store.polarity[s_idx] == 0)):
                tr_has_neg[uid] = True

        # Per-uid metadata flags for stratified sampling
        u_is_tr_np = np.zeros(n_total, dtype=bool)
        u_is_tr_np[:n_tr] = tr_is_np
        u_is_tr_e180 = np.zeros(n_total, dtype=bool)
        u_is_tr_e180[:n_tr] = ~tr_is_np
        u_has_tr_neg = np.zeros(n_total, dtype=bool)
        u_has_tr_neg[:n_tr] = tr_has_neg

        u_has_ext = self.u_ext_mol_idx >= 0
        u_ext_has_neg = np.zeros(n_total, dtype=bool)
        u_ext_is_t4_only = np.zeros(n_total, dtype=bool)
        ext_valid_uids = np.where(u_has_ext)[0]
        u_ext_has_neg[ext_valid_uids] = ext_has_neg[self.u_ext_mol_idx[ext_valid_uids]]
        u_ext_is_t4_only[ext_valid_uids] = ext_is_t4_only[self.u_ext_mol_idx[ext_valid_uids]]

        # Sort ALL unified molecules by exact_mass for unified hard-isomer mass clustering
        mass_order = np.argsort(self.u_exact_mass, kind="mergesort").astype(np.int32)
        self.mass_sorted_uids = mass_order

        # Build anchor pools (indices into mass_sorted_uids) + per-anchor sampling weights
        #   Pool 0: train_np      (upsample neg-bearing & MW >= 250 Da)
        #   Pool 1: train_e180    (upsample neg-bearing slightly)
        #   Pool 2: ext_neg       (all ExtLib mols with neg-mode spectra; upsample MW >= 250 Da)
        #   Pool 3: ext_np_other  (non-taeyangg4 ExtLib NP/metabolite mols; upsample MW >= 250 Da)
        #   Pool 4: ext_t4_novel  (taeyangg4 high-MW novel scaffolds)
        ms_tr_np = u_is_tr_np[mass_order]
        ms_tr_e180 = u_is_tr_e180[mass_order]
        ms_tr_neg = u_has_tr_neg[mass_order]
        ms_has_ext = u_has_ext[mass_order]
        ms_ext_neg = u_ext_has_neg[mass_order]
        ms_ext_t4 = u_ext_is_t4_only[mass_order]
        ms_mw250 = self.u_exact_mass[mass_order] >= 250.0

        def _make_weighted_pool(mask: np.ndarray, boost_a: np.ndarray | None = None, mult_a: float = 1.5,
                                boost_b: np.ndarray | None = None, mult_b: float = 1.5) -> tuple[np.ndarray, np.ndarray]:
            pos = np.where(mask)[0].astype(np.int32)
            w = np.ones(len(pos), dtype=np.float64)
            if boost_a is not None:
                w[boost_a[pos]] *= mult_a
            if boost_b is not None:
                w[boost_b[pos]] *= mult_b
            w /= w.sum()
            return pos, w

        self.pool_tr_np, self.w_tr_np = _make_weighted_pool(ms_tr_np, ms_tr_neg, 1.5, ms_mw250, 1.4)
        self.pool_tr_e180, self.w_tr_e180 = _make_weighted_pool(ms_tr_e180, ms_tr_neg, 1.2)
        self.pool_ext_neg, self.w_ext_neg = _make_weighted_pool(ms_has_ext & ms_ext_neg, ms_mw250, 1.5)
        self.pool_ext_np, self.w_ext_np = _make_weighted_pool(ms_has_ext & (~ms_ext_t4), ms_ext_neg, 1.5, ms_mw250, 1.5)
        self.pool_ext_t4, self.w_ext_t4 = _make_weighted_pool(ms_has_ext & ms_ext_t4, ms_mw250, 1.3)

        self.n_total_mols = n_total
        self.n_tr_mols = n_tr
        self.n_nov_ext_mols = n_nov
        self.n_shared_ext_mols = int((ext_idx_for_tr >= 0).sum())
        self.n_ext_active_mols = int(u_has_ext.sum())
        self.n_ext_neg_mols = int(len(self.pool_ext_neg))


# ==============================================================================
# Stratified Mass-Clustered Unified Dataset (60% Train + 40% ExtLib)
# ==============================================================================
class CombinedMassClusteredBagDataset(IterableDataset):
    """Samples unified hard-isomer mass clusters with zero canon_ik14 collisions per batch."""

    def __init__(
        self,
        store: CombinedDataStore10226,
        rank: int,
        world_size: int,
        batch_local: int,
        steps_per_epoch: int,
        ext_frac: float = 0.40,
        max_bag: int = 8,
        single_spec_prob: float = 0.25,
        seed: int = SEED,
    ) -> None:
        super().__init__()
        self.store = store
        self.rank = rank
        self.world_size = world_size
        self.batch_local = batch_local
        self.batch_global = batch_local * world_size
        self.steps_per_epoch = steps_per_epoch
        self.ext_frac = ext_frac
        self.max_bag = max_bag
        self.single_spec_prob = single_spec_prob
        self.seed = seed
        self.epoch_shared = mp.Value("i", 0)

        # Target cluster fractions summing to 1.0:
        #   train = 1 - ext_frac (73% train_np, 27% train_e180 -> 44% NP, 16% e180 at ext_frac=0.40)
        #   ext   = ext_frac     (35% ext_neg, 30% ext_np, 35% ext_t4 -> 14% / 12% / 14%)
        tr_frac = 1.0 - ext_frac
        self.pool_fracs = (
            tr_frac * 0.73,   # 0: train_np
            tr_frac * 0.27,   # 1: train_e180
            ext_frac * 0.35,  # 2: ext_neg
            ext_frac * 0.30,  # 3: ext_np (non-taeyangg4)
            ext_frac * 0.35,  # 4: ext_t4 (high-MW novel)
        )

    def set_epoch(self, epoch: int) -> None:
        self.epoch_shared.value = int(epoch)

    def _sample_global_mol_batch(self, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """Returns (uids[bg], source_mode[bg]) where source_mode: 0=prefer_train, 1=prefer_ext, 2=prefer_ext_neg."""
        st = self.store
        n_total = st.n_total_mols
        bg = self.batch_global

        cluster_size = 16
        n_clusters = max(1, bg // cluster_size)
        pools = [
            (st.pool_tr_np, st.w_tr_np, 0),
            (st.pool_tr_e180, st.w_tr_e180, 0),
            (st.pool_ext_neg, st.w_ext_neg, 2),
            (st.pool_ext_np, st.w_ext_np, 1),
            (st.pool_ext_t4, st.w_ext_t4, 1),
        ]

        counts = [int(round(n_clusters * f)) for f in self.pool_fracs]
        counts[0] += n_clusters - sum(counts)

        anchors: list[tuple[int, int]] = []
        for (p_arr, w_arr, smode), cnt in zip(pools, counts):
            if cnt <= 0 or len(p_arr) == 0:
                continue
            k = min(cnt, len(p_arr))
            chosen = rng.choice(p_arr, size=k, replace=False, p=w_arr)
            for a in chosen.tolist():
                anchors.append((int(a), smode))
        rng.shuffle(anchors)

        chosen_pos: list[int] = []
        chosen_mode: list[int] = []
        seen: set[int] = set()

        for a, smode in anchors:
            lo = max(0, a - 32)
            hi = min(n_total, a + 33)
            cand = np.arange(lo, hi, dtype=np.int32)
            rng.shuffle(cand)
            if a not in seen:
                seen.add(a)
                chosen_pos.append(a)
                chosen_mode.append(smode)
            added = 1
            for p in cand:
                pi = int(p)
                if pi not in seen:
                    seen.add(pi)
                    chosen_pos.append(pi)
                    chosen_mode.append(smode)
                    added += 1
                    if added >= cluster_size:
                        break
                if len(chosen_pos) >= bg:
                    break
            if len(chosen_pos) >= bg:
                break

        while len(chosen_pos) < bg:
            use_ext = rng.random() < self.ext_frac
            if use_ext:
                p_arr, w_arr, smode = (st.pool_ext_neg, st.w_ext_neg, 2) if rng.random() < 0.35 else (st.pool_ext_np, st.w_ext_np, 1)
            else:
                p_arr, w_arr, smode = (st.pool_tr_np, st.w_tr_np, 0) if rng.random() < 0.73 else (st.pool_tr_e180, st.w_tr_e180, 0)
            p = int(rng.choice(p_arr, p=w_arr))
            if p not in seen:
                seen.add(p)
                chosen_pos.append(p)
                chosen_mode.append(smode)

        perm = rng.permutation(bg)
        pos_arr = np.array(chosen_pos[:bg], dtype=np.int32)[perm]
        mode_arr = np.array(chosen_mode[:bg], dtype=np.int8)[perm]
        return st.mass_sorted_uids[pos_arr], mode_arr

    def _choose_bag_indices(
        self,
        s_valid: np.ndarray,
        pols: np.ndarray,
        rng: np.random.Generator,
        prefer_neg: bool = False,
    ) -> list[int]:
        n_avail = len(s_valid)
        pos_s = s_valid[pols == 1]
        neg_s = s_valid[pols == 0]

        if prefer_neg and len(neg_s) > 0:
            # 55% pure neg-only bag (builds strong neg_only retrieval!), 45% dual-mode if pos exists
            if len(pos_s) == 0 or rng.random() < 0.55:
                s_pool = neg_s
                if len(s_pool) == 1 or rng.random() < self.single_spec_prob:
                    return [int(s_pool[rng.integers(0, len(s_pool))])]
                k = int(rng.integers(2, min(self.max_bag, len(s_pool)) + 1))
                return rng.choice(s_pool, size=k, replace=False).tolist()

        if n_avail == 1 or rng.random() < self.single_spec_prob:
            return [int(s_valid[rng.integers(0, n_avail)])]

        k_max = min(self.max_bag, n_avail)
        k = int(rng.integers(2, k_max + 1))
        if n_avail > k:
            if len(pos_s) > 0 and len(neg_s) > 0:
                k_neg = min(len(neg_s), max(1, int(rng.integers(1, k))))
                k_pos = min(len(pos_s), k - k_neg)
                if k_pos + k_neg < k:
                    k_neg = min(len(neg_s), k - k_pos)
                c_pos = rng.choice(pos_s, size=k_pos, replace=False)
                c_neg = rng.choice(neg_s, size=k_neg, replace=False)
                return np.concatenate([c_pos, c_neg]).tolist()
            return rng.choice(s_valid, size=k, replace=False).tolist()
        return s_valid.tolist()

    def _build_local_batch(
        self,
        uids: np.ndarray,
        source_modes: np.ndarray,
        rng: np.random.Generator,
    ) -> dict[str, Any]:
        st = self.store
        ts = st.train_store
        B = len(uids)

        # Collect (is_ext, spec_id, bag_mol_idx, bag_slot_idx)
        tr_spec_ids: list[int] = []
        tr_out_pos: list[int] = []
        ext_spec_ids: list[int] = []
        ext_out_pos: list[int] = []
        bag_mol_list: list[int] = []
        bag_slot_list: list[int] = []
        max_slot = 1

        for bi in range(B):
            uid = int(uids[bi])
            smode = int(source_modes[bi])
            tm = int(st.u_train_mol_idx[uid])
            em = int(st.u_ext_mol_idx[uid])

            # Decide whether to draw from train, ext, or cross-source mix
            use_ext = False
            use_mix = False
            if tm < 0:
                use_ext = True
            elif em < 0:
                use_ext = False
            else:
                # Shared molecule (exists in BOTH train_fold1234 and ExtLib!)
                if smode >= 1:
                    use_mix = rng.random() < 0.30
                    use_ext = not use_mix
                else:
                    use_mix = rng.random() < 0.20
                    use_ext = False

            chosen_items: list[tuple[bool, int]] = []  # (is_ext, spec_id)
            if use_mix:
                t0, t1 = int(ts.mol_spec_offsets[tm]), int(ts.mol_spec_offsets[tm + 1])
                ts_all = ts.mol_spec_indices[t0:t1]
                ts_val = ts_all[ts.n_peaks[ts_all] > 0]

                e0, e1 = int(st.ext_mol_spec_offsets[em]), int(st.ext_mol_spec_offsets[em + 1])
                es_all = st.ext_mol_spec_indices[e0:e1]
                es_val = es_all[st.ext_n_peaks[es_all] > 0]

                k_tot = int(rng.integers(2, min(self.max_bag, len(ts_val) + len(es_val)) + 1))
                k_e = min(len(es_val), max(1, int(rng.integers(1, k_tot))))
                k_t = min(len(ts_val), k_tot - k_e)
                if k_t + k_e < k_tot:
                    k_e = min(len(es_val), k_tot - k_t)
                # Prefer neg spectra from ExtLib if smode == 2
                if smode == 2:
                    e_neg = es_val[st.ext_polarity[es_val] == 0]
                    if len(e_neg) >= k_e:
                        c_e = rng.choice(e_neg, size=k_e, replace=False)
                    else:
                        c_e = rng.choice(es_val, size=k_e, replace=False)
                else:
                    c_e = rng.choice(es_val, size=k_e, replace=False)
                c_t = rng.choice(ts_val, size=k_t, replace=False)
                for sid in c_t.tolist():
                    chosen_items.append((False, int(sid)))
                for sid in c_e.tolist():
                    chosen_items.append((True, int(sid)))
            elif use_ext:
                e0, e1 = int(st.ext_mol_spec_offsets[em]), int(st.ext_mol_spec_offsets[em + 1])
                es_all = st.ext_mol_spec_indices[e0:e1]
                es_val = es_all[st.ext_n_peaks[es_all] > 0]
                c_e = self._choose_bag_indices(es_val, st.ext_polarity[es_val], rng, prefer_neg=(smode == 2))
                for sid in c_e:
                    chosen_items.append((True, int(sid)))
            else:
                t0, t1 = int(ts.mol_spec_offsets[tm]), int(ts.mol_spec_offsets[tm + 1])
                ts_all = ts.mol_spec_indices[t0:t1]
                ts_val = ts_all[ts.n_peaks[ts_all] > 0]
                c_t = self._choose_bag_indices(ts_val, ts.polarity[ts_val], rng, prefer_neg=False)
                for sid in c_t:
                    chosen_items.append((False, int(sid)))

            if len(chosen_items) > max_slot:
                max_slot = len(chosen_items)
            for slot_i, (is_e, sid) in enumerate(chosen_items):
                out_i = len(bag_mol_list)
                if is_e:
                    ext_spec_ids.append(sid)
                    ext_out_pos.append(out_i)
                else:
                    tr_spec_ids.append(sid)
                    tr_out_pos.append(out_i)
                bag_mol_list.append(bi)
                bag_slot_list.append(slot_i)

        N = len(bag_mol_list)
        peak_mz = np.zeros((N, MAX_PEAKS), dtype=np.float32)
        peak_int = np.zeros((N, MAX_PEAKS), dtype=np.float32)
        n_peaks = np.zeros(N, dtype=np.int16)
        precursor_mz = np.zeros(N, dtype=np.float32)
        adduct_id = np.zeros(N, dtype=np.int16)
        polarity = np.zeros(N, dtype=np.int8)
        ce_ev = np.full(N, -1.0, dtype=np.float32)
        ce_is_merged = np.zeros(N, dtype=np.int8)
        ce_min = np.full(N, -1.0, dtype=np.float32)
        ce_max = np.full(N, -1.0, dtype=np.float32)
        inst_id = np.zeros(N, dtype=np.int8)  # Hard-masked domain-shortcut free
        base_peak_log = np.full(N, -1.0, dtype=np.float32)  # Hard-masked domain-shortcut free
        lib_id = np.full(N, 11, dtype=np.int8)  # 11 = extlib (never triggers Enveda e-mass shift!)

        if tr_spec_ids:
            ts_arr = np.array(tr_spec_ids, dtype=np.int64)
            tp_arr = np.array(tr_out_pos, dtype=np.int64)
            peak_mz[tp_arr] = ts.peak_mz[ts_arr]
            peak_int[tp_arr] = ts.peak_int[ts_arr]
            n_peaks[tp_arr] = ts.n_peaks[ts_arr]
            precursor_mz[tp_arr] = ts.precursor_mz[ts_arr]
            adduct_id[tp_arr] = ts.adduct_id[ts_arr]
            polarity[tp_arr] = ts.polarity[ts_arr]
            ce_ev[tp_arr] = ts.ce_ev[ts_arr]
            ce_is_merged[tp_arr] = ts.ce_is_merged[ts_arr]
            ce_min[tp_arr] = ts.ce_min[ts_arr]
            ce_max[tp_arr] = ts.ce_max[ts_arr]
            lib_id[tp_arr] = ts.lib_id[ts_arr]

        if ext_spec_ids:
            es_arr = np.array(ext_spec_ids, dtype=np.int64)
            ep_arr = np.array(ext_out_pos, dtype=np.int64)
            k_ext = st.ext_max_peaks
            peak_mz[ep_arr, :k_ext] = st.ext_peak_mz[es_arr]
            peak_int[ep_arr, :k_ext] = st.ext_peak_int[es_arr]
            n_peaks[ep_arr] = st.ext_n_peaks[es_arr]
            precursor_mz[ep_arr] = st.ext_precursor_mz[es_arr]
            adduct_id[ep_arr] = st.ext_adduct_id[es_arr]
            polarity[ep_arr] = st.ext_polarity[es_arr]
            ce_ev[ep_arr] = st.ext_ce_ev[es_arr]
            ce_is_merged[ep_arr] = st.ext_ce_is_merged[es_arr]
            ce_min[ep_arr] = st.ext_ce_min[es_arr]
            ce_max[ep_arr] = st.ext_ce_max[es_arr]

        # Host-confirmed -0.00054858 Da electron-mass fix ONLY on positive Enveda timsTOF spectra
        e180_pos = ((lib_id == ENVEDA180_LIB_ID) | (lib_id == ENVEDA_NP_LIB_ID)) & (polarity == 1)
        if np.any(e180_pos):
            precursor_mz[e180_pos] -= ELECTRON_MASS
            pmz_sub = peak_mz[e180_pos]
            nz = pmz_sub > 0.0
            pmz_sub[nz] -= ELECTRON_MASS
            peak_mz[e180_pos] = pmz_sub

        # Mild CE dropout (20%) + tiny CE jitter (+/- 2 eV)
        ce_drop = rng.random(N) < 0.20
        if np.any(ce_drop):
            ce_ev[ce_drop] = -1.0
            ce_min[ce_drop] = -1.0
            ce_max[ce_drop] = -1.0
        ce_known = (~ce_drop) & (ce_ev >= 0.0)
        if np.any(ce_known):
            ce_ev[ce_known] = np.clip(
                ce_ev[ce_known] + rng.normal(0.0, 2.0, size=int(ce_known.sum())).astype(np.float32),
                1.0, 150.0,
            )

        valid_mask = (peak_mz > 0.0) & (peak_int > 0.0)

        # 1) Coherent calibration shift +/- 1.0 mDa on 50% of spectra
        cal_mask = rng.random(N) < 0.50
        if np.any(cal_mask):
            shift = rng.uniform(-0.0010, 0.0010, size=int(cal_mask.sum())).astype(np.float32)
            precursor_mz[cal_mask] += shift
            peak_mz[cal_mask] = np.where(
                valid_mask[cal_mask],
                np.maximum(peak_mz[cal_mask] + shift[:, None], 1.0),
                0.0,
            )

        # 2) Tiny independent peak m/z jitter sigma=0.3 mDa on 30% of spectra
        jit_mask = rng.random(N) < 0.30
        if np.any(jit_mask):
            noise = rng.normal(0.0, 0.0003, size=peak_mz[jit_mask].shape).astype(np.float32)
            peak_mz[jit_mask] = np.where(
                valid_mask[jit_mask],
                np.maximum(peak_mz[jit_mask] + noise, 1.0),
                0.0,
            )

        # 3) Mild log-normal intensity perturbation on 50% of spectra
        int_mask = rng.random(N) < 0.50
        if np.any(int_mask):
            mult = np.exp(rng.normal(0.0, 0.15, size=peak_int[int_mask].shape)).astype(np.float32)
            pi_sub = peak_int[int_mask] * mult
            pi_sub = np.where(valid_mask[int_mask], pi_sub, 0.0)
            mx = np.maximum(pi_sub.max(axis=1, keepdims=True), 1e-6)
            peak_int[int_mask] = pi_sub / mx

        # 4) Random low-intensity floor augmentation (0.0005..0.005) on 25% of spectra
        floor_mask = rng.random(N) < 0.25
        if np.any(floor_mask):
            sub_int = peak_int[floor_mask]
            sub_mz = peak_mz[floor_mask]
            thrs = rng.uniform(0.0005, 0.005, size=(int(floor_mask.sum()), 1)).astype(np.float32)
            drop_low = (sub_int > 0.0) & (sub_int < thrs)
            n_rem = ((sub_int > 0.0) & (~drop_low)).sum(axis=1)
            drop_low[n_rem < 3] = False
            sub_int[drop_low] = 0.0
            sub_mz[drop_low] = 0.0
            peak_int[floor_mask] = sub_int
            peak_mz[floor_mask] = sub_mz
            n_peaks[floor_mask] = (sub_int > 0.0).sum(axis=1).astype(np.int16)

        # 5) Mild low-intensity peak dropout (10% of peaks < 0.1 on 35% of spectra)
        drop_spec = rng.random(N) < 0.35
        if np.any(drop_spec):
            sub_int = peak_int[drop_spec]
            sub_mz = peak_mz[drop_spec]
            can_drop = (sub_int > 0.0) & (sub_int < 0.10) & (rng.random(sub_int.shape) < 0.10)
            n_rem = ((sub_int > 0.0) & (~can_drop)).sum(axis=1)
            can_drop[n_rem == 0] = False
            sub_int[can_drop] = 0.0
            sub_mz[can_drop] = 0.0
            peak_int[drop_spec] = sub_int
            peak_mz[drop_spec] = sub_mz
            n_peaks[drop_spec] = (sub_int > 0.0).sum(axis=1).astype(np.int16)

        fp_packed = np.array(st.u_fp_packed[uids], dtype=np.uint8, copy=True)
        mol_exact_mass = np.array(st.u_exact_mass[uids], dtype=np.float32, copy=True)
        mol_formula_feat = np.array(st.u_formula_feat[uids], dtype=np.float32, copy=True)

        return {
            "peak_mz": torch.from_numpy(peak_mz),
            "peak_int": torch.from_numpy(peak_int),
            "n_peaks": torch.from_numpy(n_peaks),
            "precursor_mz": torch.from_numpy(precursor_mz),
            "adduct_id": torch.from_numpy(adduct_id),
            "polarity": torch.from_numpy(polarity),
            "ce_ev": torch.from_numpy(ce_ev),
            "ce_is_merged": torch.from_numpy(ce_is_merged),
            "ce_min": torch.from_numpy(ce_min),
            "ce_max": torch.from_numpy(ce_max),
            "inst_id": torch.from_numpy(inst_id),
            "base_peak_log": torch.from_numpy(base_peak_log),
            "bag_mol_idx": torch.tensor(bag_mol_list, dtype=torch.long),
            "bag_slot_idx": torch.tensor(bag_slot_list, dtype=torch.long),
            "n_mols": B,
            "max_bag": max_slot,
            "fp_packed": torch.from_numpy(fp_packed),
            "mol_exact_mass": torch.from_numpy(mol_exact_mass),
            "mol_formula_feat": torch.from_numpy(mol_formula_feat),
        }

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is None:
            worker_id = 0
            num_workers = 1
        else:
            worker_id = worker_info.id
            num_workers = worker_info.num_workers

        epoch_now = int(self.epoch_shared.value)
        for step in range(worker_id, self.steps_per_epoch, num_workers):
            step_seed = self.seed + epoch_now * 1_000_003 + step * 97
            global_rng = np.random.default_rng(step_seed)
            global_uids, global_modes = self._sample_global_mol_batch(global_rng)

            start = self.rank * self.batch_local
            local_uids = global_uids[start : start + self.batch_local]
            local_modes = global_modes[start : start + self.batch_local]

            local_rng = np.random.default_rng(step_seed + (self.rank + 1) * 31337)
            yield self._build_local_batch(local_uids, local_modes, local_rng)


# ==============================================================================
# Global-Batch Calibrated b @ z Listwise Ranking Auxiliary Loss
# ==============================================================================
def global_bz_ranking_loss(
    mol_fp_logits_local: torch.Tensor,
    fp_packed_local: torch.Tensor,
    unpacker: GPUFP10226Unpacker,
    rank: int,
    world_size: int,
    temp: float = 100.0,
) -> tuple[torch.Tensor, float]:
    """Direct listwise CE on pure b @ z against all global mass-clustered molecules."""
    B = mol_fp_logits_local.shape[0]
    if world_size > 1 and dist.is_initialized():
        gathered = [torch.empty_like(fp_packed_local) for _ in range(world_size)]
        dist.all_gather(gathered, fp_packed_local.contiguous())
        fp_packed_all = torch.cat(gathered, dim=0)
    else:
        fp_packed_all = fp_packed_local

    with torch.no_grad():
        fp_bits_all = unpacker(fp_packed_all)  # (B_global, 10226) float32

    # Score local predicted logits z against ALL global binary fingerprints b
    scores = (mol_fp_logits_local.float() @ fp_bits_all.T) / float(temp)  # (B_local, B_global)
    labels = torch.arange(rank * B, (rank + 1) * B, device=scores.device, dtype=torch.long)
    loss = F.cross_entropy(scores, labels)
    with torch.no_grad():
        acc = (scores.argmax(dim=-1) == labels).float().mean().item()
    return loss, acc


# ==============================================================================
# Extended Evaluation (Raw b@z + Calibrated z+c Sweep + COS + FUSED)
# ==============================================================================
@torch.no_grad()
def evaluate_model_v2(
    model: Spec2FP10226,
    unpacker: GPUFP10226Unpacker,
    store: PackedDataStore10226,
    eval_splits: dict[str, dict[str, Any]],
    val_cache: dict[str, Any],
    device: torch.device,
    save_oof_dir: str | None = None,
) -> dict[str, Any]:
    model.eval()
    t0 = time.time()

    cand_fp_packed_all = val_cache["fp_packed"]
    cidx_to_local = val_cache["cidx_to_local"]
    n_u = len(cand_fp_packed_all)
    emb_chunks: list[np.ndarray] = []
    for i0 in range(0, n_u, 2048):
        i1 = min(n_u, i0 + 2048)
        fp_b = unpacker(torch.from_numpy(cand_fp_packed_all[i0:i1]).to(device))
        m_b = torch.from_numpy(val_cache["exact_mass"][i0:i1]).to(device)
        f_b = torch.from_numpy(val_cache["formula_feat"][i0:i1]).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            e_b = model.encode_molecules(fp_b, m_b, f_b)
        emb_chunks.append(e_b.float().cpu().numpy())
    cand_emb_all = np.concatenate(emb_chunks, axis=0)

    results: dict[str, Any] = {"benchmarks": list(eval_splits.keys())}

    for bname, sp in eval_splits.items():
        batch = sp["batch"]
        mol_ids = sp["mol_ids"]
        gt_mol_idxs = sp["mol_idxs"]
        modes_by_mol = sp["modes_by_mol"]
        by_mol = sp["by_mol"]
        n_mols = len(mol_ids)

        t_inf0 = time.time()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            fp_logits, q_spec, _ = model.forward_spectra_to_mol(batch)
        torch.cuda.synchronize(device)
        inf_ms = (time.time() - t_inf0) * 1000.0

        fp_logits_f = fp_logits.float()
        q_spec_f = q_spec.float()
        probs = torch.sigmoid(fp_logits_f)

        gt_fp_packed = torch.from_numpy(np.array(store.mol_fp_packed[gt_mol_idxs], copy=True)).to(device)
        gt_fp = unpacker(gt_fp_packed)
        gt_mass = torch.from_numpy(store.mol_exact_mass[gt_mol_idxs]).to(device)
        gt_form = torch.from_numpy(store.mol_formula_feat[gt_mol_idxs]).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            gt_m_emb = model.encode_molecules(gt_fp, gt_mass, gt_form).float()

        val_bce = F.binary_cross_entropy_with_logits(fp_logits_f, gt_fp).item()
        pred_bin = (probs >= 0.5).float()
        tp = (pred_bin * gt_fp).sum().item()
        fp_c = (pred_bin * (1.0 - gt_fp)).sum().item()
        fn_c = ((1.0 - pred_bin) * gt_fp).sum().item()
        micro_f1 = 2.0 * tp / max(2.0 * tp + fp_c + fn_c, 1.0)
        tp_e4 = (pred_bin[:, :1464] * gt_fp[:, :1464]).sum().item()
        fp_e4 = (pred_bin[:, :1464] * (1.0 - gt_fp[:, :1464])).sum().item()
        fn_e4 = ((1.0 - pred_bin[:, :1464]) * gt_fp[:, :1464]).sum().item()
        e4_f1 = 2.0 * tp_e4 / max(2.0 * tp_e4 + fp_e4 + fn_e4, 1.0)
        tani_all = ((probs * gt_fp).sum(dim=-1) / (probs + gt_fp - probs * gt_fp).sum(dim=-1).clamp(min=1e-6)).mean().item()

        mean_p = probs.mean().item()
        mean_gt = gt_fp.mean().item()

        bz_mat = fp_logits_f @ gt_fp.T
        cos_mat = q_spec_f @ gt_m_emb.T
        ranks_bz = (bz_mat > bz_mat.diag().unsqueeze(1)).sum(dim=1) + 1
        ranks_cos = (cos_mat > cos_mat.diag().unsqueeze(1)).sum(dim=1) + 1

        bench_res: dict[str, Any] = {
            "n_mols": n_mols,
            "inf_ms": round(inf_ms, 2),
            "val_bce": round(val_bce, 5),
            "micro_f1": round(micro_f1, 4),
            "ecfp4_f1": round(e4_f1, 4),
            "soft_tanimoto_all": round(tani_all, 4),
            "mean_pred_prob": round(mean_p, 5),
            "mean_gt_prob": round(mean_gt, 5),
            "logit_mean": round(float(fp_logits_f.mean().item()), 4),
            "logit_std": round(float(fp_logits_f.std().item()), 4),
            "inval_mrr_bz": round((1.0 / ranks_bz.float()).mean().item(), 4),
            "inval_h1_bz": round((ranks_bz == 1).float().mean().item(), 4),
            "inval_mrr_cos": round((1.0 / ranks_cos.float()).mean().item(), 4),
            "inval_h1_cos": round((ranks_cos == 1).float().mean().item(), 4),
        }

        q_np = q_spec_f.cpu().numpy()
        scores_bz: dict[str, np.ndarray] = {}
        scores_bsum: dict[str, np.ndarray] = {}
        scores_cos: dict[str, np.ndarray] = {}
        scores_fused: dict[str, np.ndarray] = {}
        scores_fused_cal100: dict[str, np.ndarray] = {}
        oof_cand_rows: list[tuple[str, str, float, float, float]] = []

        t_score0 = time.time()
        for mi, mid in enumerate(mol_ids):
            mdf = by_mol.get((mid,))
            if mdf is None or len(mdf) == 0:
                continue
            c_iks = mdf["canon_ik14"].to_list()
            cidxs = mdf["cand_idx"].to_list()
            local_ids = np.array([cidx_to_local[int(ci)] for ci in cidxs], dtype=np.int64)

            c_fp_t = unpacker(torch.from_numpy(cand_fp_packed_all[local_ids]).to(device))
            s_bz = (c_fp_t @ fp_logits_f[mi]).cpu().numpy().astype(np.float64)
            s_bsum = c_fp_t.sum(dim=1).cpu().numpy().astype(np.float64)
            s_cos = (cand_emb_all[local_ids] @ q_np[mi]).astype(np.float64)
            s_fuse = 0.65 * _zscore_np(s_bz) + 0.35 * _zscore_np(s_cos)
            s_fuse_cal100 = 0.65 * _zscore_np(s_bz + 1.00 * s_bsum) + 0.35 * _zscore_np(s_cos)

            scores_bz[mid] = s_bz
            scores_bsum[mid] = s_bsum
            scores_cos[mid] = s_cos
            scores_fused[mid] = s_fuse
            scores_fused_cal100[mid] = s_fuse_cal100

            if save_oof_dir is not None:
                for k, v1, v2, v3 in zip(c_iks, s_bz, s_cos, s_fuse):
                    oof_cand_rows.append((mid, k, float(v1), float(v2), float(v3)))

        torch.cuda.synchronize(device)
        bench_res["cand_score_ms"] = round((time.time() - t_score0) * 1000.0, 2)

        for tag, smap in [
            ("bz", scores_bz),
            ("cos", scores_cos),
            ("fused", scores_fused),
            ("fused_cal100", scores_fused_cal100),
        ]:
            bench_res[f"cand_{tag}"] = _compute_pool_metrics(
                by_mol, mol_ids, modes_by_mol, smap, same_formula_only=False, min_cands=1, max_rank=25
            )
            bench_res[f"sf_all_{tag}"] = _compute_pool_metrics(
                by_mol, mol_ids, modes_by_mol, smap, same_formula_only=True, min_cands=1, max_rank=25
            )
            bench_res[f"sf_iso_{tag}"] = _compute_pool_metrics(
                by_mol, mol_ids, modes_by_mol, smap, same_formula_only=True, min_cands=2, max_rank=25
            )

        # Fast z + c calibration sweep
        cal_sweep: dict[str, Any] = {}
        for c_val in CAL_OFFSETS:
            smap_c = {mid: scores_bz[mid] + c_val * scores_bsum[mid] for mid in scores_bz}
            cal_sweep[f"{c_val:.2f}"] = _compute_pool_metrics(
                by_mol, mol_ids, modes_by_mol, smap_c, same_formula_only=False, min_cands=1, max_rank=25
            )
        bench_res["cand_bz_cal_sweep"] = cal_sweep

        if save_oof_dir is not None and oof_cand_rows:
            oof_df = pl.DataFrame(
                oof_cand_rows,
                schema={
                    "molecule_id": pl.String,
                    "canon_ik14": pl.String,
                    "score_bz": pl.Float32,
                    "score_cos": pl.Float32,
                    "score_fused": pl.Float32,
                },
                orient="row",
            )
            oof_df.write_parquet(os.path.join(save_oof_dir, f"oof_cand_scores_{bname}.parquet"), compression="zstd")

        if save_oof_dir is not None:
            np.savez(
                os.path.join(save_oof_dir, f"oof_preds_{bname}.npz"),
                molecule_ids=np.array(mol_ids, dtype=object),
                fp_logits=fp_logits_f.cpu().numpy().astype(np.float16),
                q_spec=q_spec_f.cpu().numpy().astype(np.float32),
            )

        results[bname] = bench_res

    results["eval_total_s"] = round(time.time() - t0, 2)
    model.train()
    return results


def format_eval_log_v2(epoch: int, ev: dict[str, Any]) -> str:
    lines = [f"--- Validation Epoch {epoch} (total {ev['eval_total_s']:.1f}s) ---"]
    for b in ev.get("benchmarks", VAL_BENCHMARKS):
        r = ev[b]
        lines.append(
            f"  {b:18s} | BCE={r['val_bce']:.4f} F1={r['micro_f1']:.4f} E4F1={r['ecfp4_f1']:.4f} "
            f"Tani={r['soft_tanimoto_all']:.4f} z=({r['logit_mean']:.2f}±{r['logit_std']:.2f}) | "
            f"InVal bz={r['inval_mrr_bz']:.4f} cos={r['inval_mrr_cos']:.4f}"
        )
        cb = r["cand_bz"]
        cc = r["cand_cos"]
        cf = r["cand_fused"]
        cfc = r["cand_fused_cal100"]
        sw = r["cand_bz_cal_sweep"]
        best_c = max(sw.keys(), key=lambda k: sw[k]["mrr25"])
        cbest = sw[best_c]
        m_bz = " ".join(
            f"{m}={cb['modes'][m]['mrr25']:.4f}"
            for m in ["pos_only", "neg_only", "dual_mode"]
            if m in cb["modes"]
        )
        m_cal = " ".join(
            f"{m}={cbest['modes'][m]['mrr25']:.4f}"
            for m in ["pos_only", "neg_only", "dual_mode"]
            if m in cbest["modes"]
        )
        lines.append(
            f"    -> ±10ppm b@z  : MRR25={cb['mrr25']:.4f} H1={cb['hit1']:.4f} H5={cb['hit5']:.4f} "
            f"H25={cb['hit25']:.4f} H50={cb['hit50']:.4f} | {m_bz}"
        )
        lines.append(
            f"    -> ±10ppm z+{best_c}: MRR25={cbest['mrr25']:.4f} H1={cbest['hit1']:.4f} H5={cbest['hit5']:.4f} "
            f"H25={cbest['hit25']:.4f} H50={cbest['hit50']:.4f} | {m_cal}"
        )
        lines.append(
            f"    -> ±10ppm FUSED: cal+1.00={cfc['mrr25']:.4f} (H1={cfc['hit1']:.4f} H5={cfc['hit5']:.4f}) | "
            f"raw={cf['mrr25']:.4f} | COS={cc['mrr25']:.4f} (H1={cc['hit1']:.4f})"
        )
    return "\n".join(lines)


def _collate_passthrough(batch_list: list[dict[str, Any]]) -> dict[str, Any]:
    return batch_list[0]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Spec2FP-10226 v2 (+ExtLib-Mega-Clean) with 4-GPU DDP")
    p.add_argument("--val-fold", "--fold", dest="val_fold", type=int, default=0)
    p.add_argument("--out-dir", type=str, default="")
    p.add_argument("--warm-start", type=str, default=DEFAULT_WARM_START)
    p.add_argument("--extlib-dir", type=str, default=EXTLIB_PACK_DIR)
    p.add_argument("--epochs", type=int, default=16)
    p.add_argument("--steps-per-epoch", type=int, default=300)
    p.add_argument("--batch-local", type=int, default=512)
    p.add_argument("--max-bag", type=int, default=8)
    p.add_argument("--single-spec-prob", type=float, default=0.25)
    p.add_argument("--ext-frac", type=float, default=0.40)
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--n-heads", type=int, default=8)
    p.add_argument("--d-ff", type=int, default=1536)
    p.add_argument("--n-spec-layers", type=int, default=8)
    p.add_argument("--n-mol-layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--backbone-lr", type=float, default=9.0e-5)
    p.add_argument("--head-lr", type=float, default=1.8e-4)
    p.add_argument("--min-backbone-lr", type=float, default=3.0e-6)
    p.add_argument("--min-head-lr", type=float, default=6.0e-6)
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--weight-decay", type=float, default=0.02)
    p.add_argument("--ema-decay", type=float, default=0.996)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--w-fp", type=float, default=1.0)
    p.add_argument("--w-aux-spec", type=float, default=0.20)
    p.add_argument("--w-contrast", type=float, default=0.06)
    p.add_argument("--w-bz-rank", type=float, default=0.004)
    p.add_argument("--bz-rank-temp", type=float, default=100.0)
    p.add_argument("--bit-weight-alpha", type=float, default=0.20)
    p.add_argument("--eval-every", type=int, default=2)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--smoke-test", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not args.out_dir:
        args.out_dir = f"/workspace/casmi26/checkpoints/spec2fp_10226_v2/fold{args.val_fold}"
    if not args.warm_start:
        args.warm_start = f"/workspace/casmi26/checkpoints/spec2fp_10226/fold{args.val_fold}/best_ema_fp16.pt"
    load_fp_bits(verify_sha256=True)

    distributed = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    if distributed:
        dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=30))
        rank = dist.get_rank()
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        world_size = dist.get_world_size()
    else:
        rank = 0
        local_rank = 0
        world_size = 1

    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    torch.manual_seed(SEED + rank + args.val_fold * 101)
    np.random.seed(SEED + rank + args.val_fold * 101)

    if rank == 0:
        os.makedirs(args.out_dir, exist_ok=True)
        print(
            f"[init] Spec2FP-10226 v2 (+ExtLib-Mega-Clean) DDP | val_fold={args.val_fold} | world_size={world_size} | "
            f"device={torch.cuda.get_device_name(local_rank)} | batch_local={args.batch_local} (global={args.batch_local * world_size}) | "
            f"epochs={args.epochs} x {args.steps_per_epoch} = {args.epochs * args.steps_per_epoch:,} steps | "
            f"ext_frac={args.ext_frac:.2f} | lr_b={args.backbone_lr:.1e}, lr_h={args.head_lr:.1e} | "
            f"w_bz_rank={args.w_bz_rank} (T={args.bz_rank_temp})",
            flush=True,
        )

    t_load = time.time()
    train_store = PackedDataStore10226(PACKED_DIR, val_fold=args.val_fold)
    combined_store = CombinedDataStore10226(train_store, ext_dir=args.extlib_dir, val_fold=args.val_fold)
    adduct_mult, adduct_off, adduct_chg, adduct_vocab_size = build_adduct_tables(PACKED_DIR)
    if rank == 0:
        print(
            f"[data] CombinedDataStore10226 loaded in {time.time() - t_load:.2f}s | "
            f"total_unique_mols={combined_store.n_total_mols:,} "
            f"(train={combined_store.n_tr_mols:,}, ext_novel={combined_store.n_nov_ext_mols:,}, "
            f"ext_shared={combined_store.n_shared_ext_mols:,}, ext_neg_mols={combined_store.n_ext_neg_mols:,}) | "
            f"excluded_heldout={combined_store.heldout_foldk_count:,} (dropped_from_ext={combined_store.n_ext_dropped_fold:,}, overlap=0) | "
            f"avg_on_bits={combined_store.mol_bit_freqs.sum():.1f}/10226",
            flush=True,
        )

    # Strictly-proper symmetric per-bit variance weights (pos_weight=1.0)
    bf = combined_store.mol_bit_freqs.astype(np.float64)
    var_b = bf * (1.0 - bf)
    w_bits = np.clip(np.power(var_b + 1e-4, -args.bit_weight_alpha), 0.5, 4.0)
    w_bits[bf <= 0.0] = 0.5
    w_bits = (w_bits / w_bits.mean()).astype(np.float32)
    bit_weights_t = torch.from_numpy(w_bits).to(device)

    model = Spec2FP10226(
        adduct_vocab_size=adduct_vocab_size,
        adduct_mult=adduct_mult,
        adduct_off=adduct_off,
        adduct_chg=adduct_chg,
        d_model=args.d_model,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        n_spec_layers=args.n_spec_layers,
        n_mol_layers=args.n_mol_layers,
        dropout=args.dropout,
        init_bit_freqs=combined_store.mol_bit_freqs,
        mask_domain_shortcuts=True,
    ).to(device)
    unpacker = GPUFP10226Unpacker().to(device)

    # Exact strict=True warm-start from Spec2FP-10226 v1 Fold 0 fp16 EMA checkpoint
    if args.warm_start and os.path.exists(args.warm_start):
        ckpt = torch.load(args.warm_start, map_location="cpu", weights_only=True)
        sd = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
        sd_f32 = {k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}
        model.load_state_dict(sd_f32, strict=True)
        if rank == 0:
            print(f"[warm-start] Strict-loaded ALL {len(sd_f32)} tensors from {args.warm_start}", flush=True)
    else:
        raise FileNotFoundError(f"Warm-start checkpoint not found: {args.warm_start}")

    n_params = sum(p.numel() for p in model.parameters())
    ema = ModelEMA(model, decay=args.ema_decay) if rank == 0 else None

    if distributed:
        ddp_model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)
    else:
        ddp_model = model

    HEAD_PREFIXES = (
        "fp_head.",
        "mol_encoder.",
        "spec_contrast_proj.",
        "logit_scale",
    )
    bb_decay, bb_no_decay, hd_decay, hd_no_decay = [], [], [], []
    for name, p in ddp_model.named_parameters():
        if not p.requires_grad:
            continue
        clean = name[7:] if name.startswith("module.") else name
        is_head = any(clean.startswith(px) for px in HEAD_PREFIXES)
        no_dec = (
            p.ndim <= 1
            or clean.endswith(".bias")
            or "norm" in clean
            or "emb" in clean
            or "logit_scale" in clean
            or "token" in clean
        )
        if is_head:
            (hd_no_decay if no_dec else hd_decay).append(p)
        else:
            (bb_no_decay if no_dec else bb_decay).append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": bb_decay, "weight_decay": args.weight_decay, "lr": 0.0, "group": "backbone"},
            {"params": bb_no_decay, "weight_decay": 0.0, "lr": 0.0, "group": "backbone"},
            {"params": hd_decay, "weight_decay": args.weight_decay, "lr": 0.0, "group": "head"},
            {"params": hd_no_decay, "weight_decay": 0.0, "lr": 0.0, "group": "head"},
        ],
        betas=(0.9, 0.95),
        fused=True,
    )

    total_steps = args.epochs * args.steps_per_epoch

    def get_lrs(step: int) -> tuple[float, float]:
        if step < args.warmup_steps:
            frac = float(step + 1) / float(max(1, args.warmup_steps))
            return args.backbone_lr * frac, args.head_lr * frac
        prog = min(max(float(step - args.warmup_steps) / float(max(1, total_steps - args.warmup_steps)), 0.0), 1.0)
        cos_f = 0.5 * (1.0 + math.cos(math.pi * prog))
        lr_b = args.min_backbone_lr + (args.backbone_lr - args.min_backbone_lr) * cos_f
        lr_h = args.min_head_lr + (args.head_lr - args.min_head_lr) * cos_f
        return lr_b, lr_h

    dataset = CombinedMassClusteredBagDataset(
        store=combined_store,
        rank=rank,
        world_size=world_size,
        batch_local=args.batch_local,
        steps_per_epoch=8 if args.smoke_test else args.steps_per_epoch,
        ext_frac=args.ext_frac,
        max_bag=args.max_bag,
        single_spec_prob=args.single_spec_prob,
        seed=SEED + args.val_fold * 1009,
    )
    loader = DataLoader(
        dataset,
        batch_size=1,
        num_workers=args.num_workers,
        collate_fn=_collate_passthrough,
        pin_memory=True,
        persistent_workers=(args.num_workers > 0 and not args.smoke_test),
        prefetch_factor=2 if args.num_workers > 0 else None,
    )

    config_dict = vars(args).copy()
    config_dict.update({
        "model_version": "spec2fp_10226_v2_extlib_mega",
        "fp_total_bits": FP_TOTAL_BITS,
        "fp_packed_bytes": FP_PACKED_BYTES,
        "fp_bits_sha256": FP_BITS_SHA256,
        "mask_domain_shortcuts": True,
        "pos_weight": 1.0,
        "n_params": n_params,
        "adduct_vocab_size": adduct_vocab_size,
        "n_train_mols_orig": combined_store.n_tr_mols,
        "n_extlib_novel_mols": combined_store.n_nov_ext_mols,
        "n_extlib_shared_mols": combined_store.n_shared_ext_mols,
        "n_extlib_dropped_heldout": combined_store.n_ext_dropped_fold,
        "heldout_foldk_ik14_count": combined_store.heldout_foldk_count,
        "n_total_unique_train_mols": combined_store.n_total_mols,
        "n_enveda_np_in_train": combined_store.n_enveda_np_in_train,
        "selector": "0.5 * val_foldk_np FUSED(cal z+1.00) + 0.5 * val_foldk_timstof FUSED(cal z+1.00)",
        "world_size": world_size,
    })
    if rank == 0 and not args.smoke_test:
        with open(os.path.join(args.out_dir, "config.json"), "w") as f:
            json.dump(config_dict, f, indent=2)

    catalog = None
    eval_splits = None
    val_cache = None
    if rank == 0 and not args.smoke_test:
        catalog = CandidateCatalog10226()
        eval_splits, val_cache = build_eval_suite(train_store, catalog, args.val_fold, device)

        # Epoch-0 baseline check on warm-start v1 weights for exact apples-to-apples tracking
        ev0 = evaluate_model_v2(
            model=ema.ema, unpacker=unpacker, store=train_store,
            eval_splits=eval_splits, val_cache=val_cache, device=device, save_oof_dir=None,
        )
        print(format_eval_log_v2(0, ev0), flush=True)

    if distributed:
        dist.barrier()

    history: list[dict[str, Any]] = []
    best_score = -1.0
    best_epoch = -1
    global_step = 0
    n_epochs_run = 1 if args.smoke_test else args.epochs
    raw_model = ddp_model.module if distributed else ddp_model

    for epoch in range(1, n_epochs_run + 1):
        dataset.set_epoch(epoch)
        ddp_model.train()
        t_ep = time.time()

        ep_loss = ep_fp = ep_aux = ep_ctr = ep_acc = ep_bz = ep_bz_acc = 0.0
        ep_specs = n_steps = 0

        for batch in loader:
            lr_b, lr_h = get_lrs(global_step)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_h if pg["group"] == "head" else lr_b

            gpu_batch: dict[str, Any] = {
                k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
                for k, v in batch.items()
            }

            fp_bits = unpacker(gpu_batch["fp_packed"])
            bag_mol_idx = gpu_batch["bag_mol_idx"]
            n_specs = int(gpu_batch["peak_mz"].shape[0])

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                mol_fp_logits, q_spec, spec_fp_logits, m_mol, scale = ddp_model(
                    gpu_batch,
                    fp_bits,
                    gpu_batch["mol_exact_mass"],
                    gpu_batch["mol_formula_feat"],
                )

            bce_mol = F.binary_cross_entropy_with_logits(
                mol_fp_logits.float(), fp_bits, reduction="none"
            )
            loss_fp = (bce_mol * bit_weights_t).mean()

            spec_targets = fp_bits[bag_mol_idx]
            bce_spec = F.binary_cross_entropy_with_logits(
                spec_fp_logits.float(), spec_targets, reduction="none"
            )
            loss_aux = (bce_spec * bit_weights_t).mean()

            loss_ctr, ctr_acc = symmetric_infonce_loss(q_spec, m_mol, scale)

            if args.w_bz_rank > 0.0:
                loss_bz, bz_acc = global_bz_ranking_loss(
                    mol_fp_logits, gpu_batch["fp_packed"], unpacker, rank, world_size, temp=args.bz_rank_temp
                )
            else:
                loss_bz = torch.zeros((), device=device)
                bz_acc = 0.0

            loss = (
                args.w_fp * loss_fp
                + args.w_aux_spec * loss_aux
                + args.w_contrast * loss_ctr
                + args.w_bz_rank * loss_bz
            )
            loss.backward()

            torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), args.grad_clip)
            optimizer.step()

            global_step += 1
            if ema is not None:
                ema.update(raw_model, global_step)

            ep_loss += float(loss.item())
            ep_fp += float(loss_fp.item())
            ep_aux += float(loss_aux.item())
            ep_ctr += float(loss_ctr.item())
            ep_acc += float(ctr_acc)
            ep_bz += float(loss_bz.item())
            ep_bz_acc += float(bz_acc)
            ep_specs += n_specs
            n_steps += 1

            if rank == 0 and (args.smoke_test or n_steps % 150 == 0):
                dt = time.time() - t_ep
                sps = n_steps / max(dt, 1e-6)
                mem_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
                print(
                    f"[ep {epoch:02d}/{n_epochs_run:02d} | step {n_steps:3d}/{dataset.steps_per_epoch}] "
                    f"loss={ep_loss/n_steps:.4f} (fp={ep_fp/n_steps:.4f} aux={ep_aux/n_steps:.4f} "
                    f"ctr={ep_ctr/n_steps:.3f}({ep_acc/n_steps:.3f}) bz={ep_bz/n_steps:.3f}({ep_bz_acc/n_steps:.3f})) | "
                    f"lr_b={lr_b:.1e} lr_h={lr_h:.1e} | {sps:.2f} it/s | "
                    f"avg_specs={ep_specs/(n_steps*args.batch_local):.2f} | vram={mem_gb:.1f}GB",
                    flush=True,
                )

        dt_ep = time.time() - t_ep
        if rank == 0:
            mem_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
            print(
                f"=== Epoch {epoch:02d}/{n_epochs_run:02d} done in {dt_ep:.1f}s ({n_steps/max(dt_ep,1e-6):.2f} it/s) | "
                f"loss={ep_loss/n_steps:.4f} fp={ep_fp/n_steps:.4f} ctr_acc={ep_acc/n_steps:.3f} "
                f"bz_acc={ep_bz_acc/n_steps:.3f} vram={mem_gb:.1f}GB ===",
                flush=True,
            )

        if args.smoke_test:
            break

        do_eval = (epoch % args.eval_every == 0) or (epoch == n_epochs_run) or (epoch == 1)
        if do_eval:
            if distributed:
                dist.barrier()
            if rank == 0:
                ev = evaluate_model_v2(
                    model=ema.ema,
                    unpacker=unpacker,
                    store=train_store,
                    eval_splits=eval_splits,
                    val_cache=val_cache,
                    device=device,
                    save_oof_dir=None,
                )
                print(format_eval_log_v2(epoch, ev), flush=True)

                # Leak-free checkpoint selector: 0.5 * val_foldk_np FUSED(cal z+1.00) + 0.5 * val_foldk_timstof FUSED(cal z+1.00)
                b_np = f"val_fold{args.val_fold}_np"
                b_tt = f"val_fold{args.val_fold}_timstof"
                f_np_sw = ev[b_np]["cand_bz_cal_sweep"]
                c_star = max(f_np_sw.keys(), key=lambda k: f_np_sw[k]["mrr25"])
                comp = (
                    0.50 * ev[b_np]["cand_fused_cal100"]["mrr25"]
                    + 0.50 * ev[b_tt]["cand_fused_cal100"]["mrr25"]
                )

                rec = {
                    "epoch": epoch,
                    "global_step": global_step,
                    "epoch_s": round(dt_ep, 2),
                    "train_loss": round(ep_loss / n_steps, 5),
                    "train_fp": round(ep_fp / n_steps, 5),
                    "train_aux": round(ep_aux / n_steps, 5),
                    "train_ctr": round(ep_ctr / n_steps, 4),
                    "train_ctr_acc": round(ep_acc / n_steps, 4),
                    "train_bz": round(ep_bz / n_steps, 4),
                    "train_bz_acc": round(ep_bz_acc / n_steps, 4),
                    "c_star_fold_np": c_star,
                    "composite_score": round(comp, 5),
                    "eval": ev,
                }
                history.append(rec)
                with open(os.path.join(args.out_dir, "history.json"), "w") as f:
                    json.dump(history, f, indent=2)

                min_save_epoch = min(4, n_epochs_run)
                if epoch >= min_save_epoch and comp > best_score:
                    best_score = comp
                    best_epoch = epoch
                    best_c_star = c_star
                    fp16_sd = {
                        k: (v.half().cpu() if v.is_floating_point() else v.cpu())
                        for k, v in ema.ema.state_dict().items()
                    }
                    torch.save(
                        {
                            "epoch": epoch,
                            "global_step": global_step,
                            "composite_score": comp,
                            "c_star_fold_np": c_star,
                            "config": config_dict,
                            "state_dict": fp16_sd,
                        },
                        os.path.join(args.out_dir, "best_ema_fp16.pt"),
                    )
                    print(
                        f"  *** NEW BEST EMA @ Epoch {epoch:02d} | fused_cal100_comp={comp:.5f} "
                        f"({b_np}={ev[b_np]['cand_fused_cal100']['mrr25']:.4f}, "
                        f"{b_tt}={ev[b_tt]['cand_fused_cal100']['mrr25']:.4f}, c*={c_star}) ***",
                        flush=True,
                    )
            if distributed:
                dist.barrier()

    # Final OOF dump, test preds, strict fp16 verification & fp32 cleanup
    if not args.smoke_test and rank == 0:
        fp16_path = os.path.join(args.out_dir, "best_ema_fp16.pt")
        if os.path.exists(fp16_path):
            print(f"\n=== FINAL EVAL + OOF + TEST PREDS ON BEST EMA FP16 (Epoch {best_epoch}) ===", flush=True)
            ver = verify_fp16_checkpoint(
                fp16_path, adduct_vocab_size, adduct_mult, adduct_off, adduct_chg, config_dict
            )
            print(f"[verify] best_ema_fp16.pt PASSED strict check: {ver}", flush=True)

            best_ckpt = torch.load(fp16_path, map_location="cpu", weights_only=True)
            sd_f32 = {
                k: (v.float().to(device) if v.is_floating_point() else v.to(device))
                for k, v in best_ckpt["state_dict"].items()
            }
            ema.ema.load_state_dict(sd_f32, strict=True)
            ema.ema.eval()

            final_ev = evaluate_model_v2(
                model=ema.ema,
                unpacker=unpacker,
                store=train_store,
                eval_splits=eval_splits,
                val_cache=val_cache,
                device=device,
                save_oof_dir=args.out_dir,
            )
            print(format_eval_log_v2(best_epoch, final_ev), flush=True)

            h2h = {}
            if args.val_fold == 0:
                h2h = run_fpnet_head_to_head(eval_splits, val_cache, final_ev, device, unpacker)

            test_batch, test_meta = load_eval_split_tensors("test", device=device, apply_timstof_pos_efix=True)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _ = ema.ema.forward_spectra_to_mol(test_batch)
            torch.cuda.synchronize(device)
            t_t0 = time.time()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                test_fp_logits, test_q_spec, _ = ema.ema.forward_spectra_to_mol(test_batch)
            torch.cuda.synchronize(device)
            test_spec_ms = (time.time() - t_t0) * 1000.0

            np.savez(
                os.path.join(args.out_dir, "test_preds.npz"),
                molecule_ids=np.array(test_meta["molecule_ids"], dtype=object),
                fp_logits=test_fp_logits.float().cpu().numpy().astype(np.float16),
                q_spec=test_q_spec.float().cpu().numpy().astype(np.float32),
            )

            for fname in ("best_ema.pt", "last_ema.pt"):
                fpath = os.path.join(args.out_dir, fname)
                if os.path.exists(fpath):
                    os.remove(fpath)
                    print(f"[cleanup] Removed redundant fp32 checkpoint: {fpath}", flush=True)

            summary = {
                "val_fold": args.val_fold,
                "best_epoch": best_epoch,
                "best_composite_score": round(best_score, 5),
                "c_star_fold_np": best_ckpt.get("c_star_fold_np", "1.00"),
                "n_params": n_params,
                "n_total_unique_train_mols": combined_store.n_total_mols,
                "n_extlib_novel_mols": combined_store.n_nov_ext_mols,
                "n_extlib_dropped_heldout": combined_store.n_ext_dropped_fold,
                "heldout_foldk_ik14_count": combined_store.heldout_foldk_count,
                "n_enveda_np_in_train": combined_store.n_enveda_np_in_train,
                "fp16_verification": ver,
                "latency_rtx5090_test_400mols_spec_ms": round(test_spec_ms, 2),
                "final_eval": final_ev,
                "head_to_head_val_enveda_np": h2h,
            }
            with open(os.path.join(args.out_dir, "final_summary.json"), "w") as f:
                json.dump(summary, f, indent=2)
            print(
                f"[final] Spec2FP-10226 v2 Fold {args.val_fold} complete! best_ema_fp16.pt={ver['size_mb']:.1f} MB | "
                f"test 400 mols encode={test_spec_ms:.1f}ms",
                flush=True,
            )

    if distributed:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
