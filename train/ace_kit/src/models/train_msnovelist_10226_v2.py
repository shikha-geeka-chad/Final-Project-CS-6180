#!/usr/bin/env python3
"""MSNovelist-10226 v2: Real OOF FP Deconvolution Fine-Tuning (4x RTX 5090 DDP).

Warm-starts strict=True from MSNovelist-10226 v1 (/workspace/casmi26/checkpoints/msnovelist_10226/best_ema_fp16.pt,
exact same 48.18M / 96.44 MB FP16 architecture) and fine-tunes on:
  - 50% Real Out-of-Fold predicted Spec2FP-10226 v2 (Folds 1-4) + UltraMS-10226 v2 (Folds 1-2) probabilities
        across full_bag, pos_only, neg_only, and single/sub-bag views with mild logit-temp & bias jitter
  - 45% Synthetic prior-logit noisy FPs from the full 784K chemical universe (preserving scaffold diversity)
  -  5% Clean Oracle GT FPs from the full 784K universe (preserving 99.6% Oracle capacity)

Monitors & selects strictly leak-free on REAL OOF val_fold0_np (n=1,000) NLL & Beam-16 exact recovery
(NEVER touches val_enveda_np!).
"""

from __future__ import annotations

import argparse
import copy
import datetime
import json
import math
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

sys.path.insert(0, "/workspace/casmi26/src")
sys.path.insert(0, "/workspace/casmi26/src/models")

from fp_10226_spec import FP_SELECTED_BITS
from prepare_msnovelist_10226_data import SMI_REGEX, parse_formula_features
from train_msnovelist_10226 import (
    BIT_FREQS_PATH,
    DATA_DIR,
    FastMoleculeStore,
    GPUFPUnpackerAndCorruptor,
    MSNovelist10226,
    save_verified_fp16_checkpoint,
)

V1_CKPT_PATH = "/workspace/casmi26/checkpoints/msnovelist_10226/best_ema_fp16.pt"
OOF_DIR = "/workspace/casmi26/data/msnovelist_10226_oof_tmp"
OUT_DIR_DEFAULT = "/workspace/casmi26/checkpoints/msnovelist_10226_v2"
BENCH_DIR = "/workspace/casmi26/data/cv_benchmark"
S2F_F0_NP_NPZ = "/workspace/casmi26/checkpoints/spec2fp_10226_v2/fold0/oof_preds_val_fold0_np.npz"
UMS_F0_NP_NPZ = "/workspace/casmi26/checkpoints/ultrams_10226_v2/fold0/oof_preds_val_fold0_np.npz"


class FineTuneEMA:
    """Smooth EMA anchored to warm-started weights (no early-step jump away from v1)."""

    def __init__(self, model: nn.Module, decay: float = 0.997) -> None:
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1.0 - d)
            else:
                v.copy_(msd[k])


class MixedOOFStore:
    """Combines full 784K FastMoleculeStore with strictly 0%-leak Real OOF Spec2FP + UltraMS logits."""

    def __init__(self, data_dir: str = DATA_DIR, oof_dir: str = OOF_DIR) -> None:
        self.base = FastMoleculeStore(data_dir)
        self.oof_msn_idx = np.load(os.path.join(oof_dir, "oof_mol_msn_idx.npy"))
        self.oof_fold = np.load(os.path.join(oof_dir, "oof_mol_fold.npy"))
        self.oof_is_np = np.load(os.path.join(oof_dir, "oof_mol_is_np.npy"))
        self.oof_s2f_rows = np.load(os.path.join(oof_dir, "oof_s2f_view_rows.npy"))
        self.oof_ums_rows = np.load(os.path.join(oof_dir, "oof_ums_view_rows.npy"))

        # Shared OS page cache across DDP ranks via read-only mmap (~15 GB total RAM out of 733 GB)
        self.s2f_logits = np.load(os.path.join(oof_dir, "s2f_logits_fp16.npy"), mmap_mode="r")
        self.ums_logits = np.load(os.path.join(oof_dir, "ums_logits_fp16.npy"), mmap_mode="r")

        self.np_oof_pos = np.where(self.oof_is_np)[0].astype(np.int32)
        self.e180_oof_pos = np.where(~self.oof_is_np)[0].astype(np.int32)

        # Verify all OOF indices lie strictly inside train_idx (~is_val_internal)
        assert not np.any(self.base.is_val[self.oof_msn_idx]), "OOF mol leaked into internal val!"

    def build_epoch_schedule(
        self,
        steps_per_epoch: int,
        batch_size: int,
        rank: int,
        world_size: int,
        seed: int,
        real_oof_frac: float = 0.50,
        clean_frac: float = 0.05,
        np_oof_share: float = 0.60,
        bucket_mult: int = 32,
    ) -> list[dict[str, np.ndarray]]:
        """Build length-bucketed DDP batches with exact 50% Real OOF / 45% Synth Noisy / 5% Clean Oracle mix."""
        rng = np.random.default_rng(seed)
        global_bs = batch_size * world_size
        n_total = steps_per_epoch * global_bs

        n_real = int(round(n_total * real_oof_frac))
        n_clean = int(round(n_total * clean_frac))
        n_synth = n_total - n_real - n_clean

        # 1) Draw Real OOF items (60% NP libraries + 40% Enveda-180 timsTOF)
        n_np_draw = int(round(n_real * np_oof_share))
        n_e180_draw = n_real - n_np_draw

        def _draw_balanced(pool: np.ndarray, k: int) -> np.ndarray:
            reps = k // len(pool)
            rem = k % len(pool)
            parts = [rng.permutation(pool) for _ in range(reps)]
            if rem > 0:
                parts.append(rng.choice(pool, size=rem, replace=False))
            return np.concatenate(parts)

        oof_pos = np.concatenate([
            _draw_balanced(self.np_oof_pos, n_np_draw),
            _draw_balanced(self.e180_oof_pos, n_e180_draw),
        ])
        rng.shuffle(oof_pos)

        # Select multi-spectrum view per OOF draw (full_bag vs pos_only / neg_only / dropout)
        s2f_r = self.oof_s2f_rows[oof_pos]  # (n_real, 3)
        ums_r = self.oof_ums_rows[oof_pos]  # (n_real, 3)
        has_v1 = s2f_r[:, 1] >= 0
        has_v2 = s2f_r[:, 2] >= 0

        u_view = rng.random(n_real)
        chosen_v = np.zeros(n_real, dtype=np.int32)
        # Dual-mode (3 views): 50% full_bag, 25% pos_only, 25% neg_only
        dual_m = has_v1 & has_v2
        chosen_v[dual_m & (u_view >= 0.50) & (u_view < 0.75)] = 1
        chosen_v[dual_m & (u_view >= 0.75)] = 2
        # Single-mode multi-spec (2 views): 55% full_bag, 45% single/sub-bag
        two_m = has_v1 & (~has_v2)
        chosen_v[two_m & (u_view >= 0.55)] = 1

        ar = np.arange(n_real)
        sel_s2f_row = s2f_r[ar, chosen_v].astype(np.int32)
        sel_ums_row = ums_r[ar, chosen_v].astype(np.int32)

        # Blend weights for molecules that have matched UltraMS v2 OOF (Folds 1 & 2):
        # 45% pure Spec2FP (alpha=1.0), 20% pure UltraMS (alpha=0.0), 35% convex blend alpha ~ U(0.30, 0.80)
        sel_alpha = np.ones(n_real, dtype=np.float32)
        has_ums = sel_ums_row >= 0
        u_fam = rng.random(n_real)
        pure_ums = has_ums & (u_fam < 0.20)
        blend_m = has_ums & (u_fam >= 0.20) & (u_fam < 0.55)
        sel_alpha[pure_ums] = 0.0
        sel_alpha[blend_m] = rng.uniform(0.30, 0.80, size=int(blend_m.sum())).astype(np.float32)

        real_msn_idx = self.oof_msn_idx[oof_pos].astype(np.int32)

        # 2) Draw Synthetic Noisy + Clean Oracle items from full 784K train universe
        full_draws = _draw_balanced(self.base.train_idx.astype(np.int32), n_synth + n_clean)
        synth_msn_idx = full_draws[:n_synth]
        clean_msn_idx = full_draws[n_synth:]

        # 3) Combine all n_total items into parallel arrays
        all_msn = np.concatenate([real_msn_idx, synth_msn_idx, clean_msn_idx])
        all_src = np.concatenate([
            np.zeros(n_real, dtype=np.int8),         # 0 = real OOF
            np.ones(n_synth, dtype=np.int8),         # 1 = synth noisy
            np.full(n_clean, 2, dtype=np.int8),      # 2 = clean oracle
        ])
        all_s2f = np.concatenate([sel_s2f_row, np.full(n_synth + n_clean, -1, dtype=np.int32)])
        all_ums = np.concatenate([sel_ums_row, np.full(n_synth + n_clean, -1, dtype=np.int32)])
        all_alpha = np.concatenate([sel_alpha, np.ones(n_synth + n_clean, dtype=np.float32)])

        # Permute, then length-bucket within megabatches BEFORE DDP sharding
        perm = rng.permutation(n_total)
        mega_size = global_bs * bucket_mult
        global_batches: list[np.ndarray] = []
        for i0 in range(0, n_total, mega_size):
            chunk = perm[i0 : i0 + mega_size]
            order = np.argsort(self.base.smi_lens[all_msn[chunk]], kind="mergesort")
            chunk = chunk[order]
            for j0 in range(0, len(chunk), global_bs):
                global_batches.append(chunk[j0 : j0 + global_bs])

        b_order = rng.permutation(len(global_batches))
        rank_batches: list[dict[str, np.ndarray]] = []
        for bi in b_order:
            g = global_batches[bi][rank::world_size]
            rank_batches.append({
                "msn_idx": all_msn[g],
                "src": all_src[g],
                "s2f_row": all_s2f[g],
                "ums_row": all_ums[g],
                "alpha": all_alpha[g],
            })
        return rank_batches

    def fetch_batch(
        self,
        binfo: dict[str, np.ndarray],
        corruptor: GPUFPUnpackerAndCorruptor,
        device: torch.device,
    ) -> tuple[torch.Tensor, ...]:
        msn_idx = binfo["msn_idx"]
        src = binfo["src"]
        s2f_row = binfo["s2f_row"]
        ums_row = binfo["ums_row"]
        alpha = binfo["alpha"]

        fp_p, toks, ec, mass, db = self.base.get_batch_tensors(msn_idx, device)
        B = len(msn_idx)

        # Start with binary GT FPs for synth & clean items
        p_in = torch.empty((B, FP_SELECTED_BITS), dtype=torch.float32, device=device)

        real_mask_np = src == 0
        synth_mask_np = src == 1
        clean_mask_np = src == 2

        if np.any(clean_mask_np):
            c_idx = torch.from_numpy(np.where(clean_mask_np)[0]).to(device)
            p_in[c_idx] = corruptor.unpack(fp_p[c_idx])

        if np.any(synth_mask_np):
            s_idx = torch.from_numpy(np.where(synth_mask_np)[0]).to(device)
            y_s = corruptor.unpack(fp_p[s_idx])
            p_in[s_idx] = corruptor.corrupt(y_s, clean_prob=0.0)

        if np.any(real_mask_np):
            r_pos = np.where(real_mask_np)[0]
            nr = len(r_pos)
            sr = s2f_row[r_pos]
            ur = ums_row[r_pos]
            al = alpha[r_pos]

            # Read Spec2FP logits (only where alpha > 0) and UltraMS logits (where ur >= 0 & alpha < 1)
            z_np = np.zeros((nr, FP_SELECTED_BITS), dtype=np.float32)
            need_s2f = al > 0.0
            if np.any(need_s2f):
                z_s = np.asarray(self.s2f_logits[sr[need_s2f]], dtype=np.float32)
                z_np[need_s2f] += al[need_s2f, None] * z_s
            need_ums = (ur >= 0) & (al < 1.0)
            if np.any(need_ums):
                z_u = np.asarray(self.ums_logits[ur[need_ums]], dtype=np.float32)
                z_np[need_ums] += (1.0 - al[need_ums, None]) * z_u

            z_t = torch.from_numpy(z_np).to(device, non_blocking=True)
            # Rich stochastic real-OOF augmentation (prevents memorizing static OOF FPs of the 72K NP mols!)
            temp = torch.empty((nr, 1), device=device).uniform_(0.76, 1.24)
            bias = torch.empty((nr, 1), device=device).normal_(0.0, 0.30)
            z_aug = z_t * temp + bias

            # Stronger variable-sigma Gaussian logit noise on 85% of real OOF draws
            add_noise = (torch.rand((nr, 1), device=device) < 0.85).float()
            sig_n = torch.empty((nr, 1), device=device).uniform_(0.20, 0.55)
            z_aug = z_aug + add_noise * (sig_n * torch.randn_like(z_aug))

            # Interpolate with fresh synthetic noisy logits of the SAME molecule on 35% of real OOF draws
            mix_row = torch.rand((nr, 1), device=device) < 0.35
            if mix_row.any():
                y_r = corruptor.unpack(fp_p[torch.from_numpy(r_pos).to(device)])
                p_syn_r = corruptor.corrupt(y_r, clean_prob=0.0).clamp(1e-5, 1.0 - 1e-5)
                z_syn_r = torch.log(p_syn_r / (1.0 - p_syn_r))
                lam = torch.empty((nr, 1), device=device).uniform_(0.08, 0.32)
                z_aug = torch.where(mix_row, (1.0 - lam) * z_aug + lam * z_syn_r, z_aug)

            # Random 6% bit-level mask-to-prior on 40% of real OOF draws
            mask_row = torch.rand((nr, 1), device=device) < 0.40
            if mask_row.any():
                bit_drop = mask_row & (torch.rand((nr, FP_SELECTED_BITS), device=device) < 0.06)
                z_aug = torch.where(bit_drop, corruptor.prior_logit.unsqueeze(0), z_aug)

            r_idx = torch.from_numpy(r_pos).to(device)
            p_in[r_idx] = torch.sigmoid(z_aug.clamp(-25.0, 25.0))

        return p_in, toks, ec, mass, db


# ==============================================================================
# Strictly Leak-Free Real OOF Validation Suite on val_fold0_np (n=1,000)
# ==============================================================================
class ValFold0NPRealOOF:
    """Real OOF validation set on val_fold0_np (n=1,000) — NEVER touches val_enveda_np!"""

    def __init__(self, vocab_meta: dict[str, Any], oof_train_msn_iks: set[str]) -> None:
        gt = pl.read_parquet(os.path.join(BENCH_DIR, "val_fold0_np_gt.parquet"))
        val_iks = set(gt["canon_ik14"].to_list())
        assert len(val_iks & oof_train_msn_iks) == 0, "FATAL LEAK: val_fold0_np overlaps training!"

        self.vocab_meta = vocab_meta
        self.vocab = vocab_meta["vocab"]
        tok_to_id = vocab_meta["tok_to_id"]
        self.pad_id = int(vocab_meta["pad_id"])
        self.bos_id = int(vocab_meta["bos_id"])
        self.eos_id = int(vocab_meta["eos_id"])
        max_len = int(vocab_meta["max_seq_len"])

        self.mol_ids = gt["molecule_id"].to_list()
        self.canon_iks = gt["canon_ik14"].to_list()
        self.canon_smiles = gt["canon_smiles"].to_list()
        self.canon_formulas = gt["canon_formula"].to_list()
        self.modes = gt["mode_group"].to_list()
        self.exact_mass = gt["exact_mass"].to_numpy().astype(np.float32)

        n = len(gt)
        self.n = n
        self.smi_tokens = np.full((n, max_len), self.pad_id, dtype=np.uint8)
        self.smi_lens = np.empty(n, dtype=np.uint16)
        self.elem_counts = np.empty((n, len(vocab_meta["elements"])), dtype=np.float32)
        self.dbe = np.empty(n, dtype=np.float32)

        for i, (smi, form) in enumerate(zip(self.canon_smiles, self.canon_formulas)):
            toks = SMI_REGEX.findall(smi)
            L = len(toks) + 2
            assert L <= max_len and "".join(toks) == smi and all(t in tok_to_id for t in toks)
            self.smi_tokens[i, 0] = self.bos_id
            self.smi_tokens[i, 1 : L - 1] = [tok_to_id[t] for t in toks]
            self.smi_tokens[i, L - 1] = self.eos_id
            self.smi_lens[i] = L
            ec, db = parse_formula_features(form)
            self.elem_counts[i] = ec
            self.dbe[i] = db

        def _align(npz_path: str) -> np.ndarray:
            z = np.load(npz_path, allow_pickle=True)
            mids = [str(x) for x in z["molecule_ids"].tolist()]
            mp_i = {m: i for i, m in enumerate(mids)}
            ord_i = np.array([mp_i[m] for m in self.mol_ids], dtype=np.int64)
            return z["fp_logits"][ord_i].astype(np.float32)

        self.z_s2f = _align(S2F_F0_NP_NPZ)
        self.z_ums = _align(UMS_F0_NP_NPZ)
        self.z_ens = 0.5 * self.z_s2f + 0.5 * self.z_ums

        self.p_s2f = (1.0 / (1.0 + np.exp(-np.clip(self.z_s2f, -30.0, 30.0)))).astype(np.float32)
        self.p_ens = (1.0 / (1.0 + np.exp(-np.clip(self.z_ens, -30.0, 30.0)))).astype(np.float32)

        # Deterministic stratified 256-mol subset for fast Beam-16 exact canon_ik14 recovery tracking
        rng = np.random.default_rng(77777)
        dual_i = np.where(np.array(self.modes) == "dual_mode")[0]
        pos_i = np.where(np.array(self.modes) == "pos_only")[0]
        neg_i = np.where(np.array(self.modes) == "neg_only")[0]
        sub = np.concatenate([
            rng.choice(dual_i, size=min(104, len(dual_i)), replace=False),
            rng.choice(pos_i, size=min(120, len(pos_i)), replace=False),
            rng.choice(neg_i, size=min(32, len(neg_i)), replace=False),
        ])
        self.beam_sub_idx = np.sort(sub).astype(np.int64)


@torch.no_grad()
def evaluate_real_oof_val_fold0(
    model: MSNovelist10226,
    vf0: ValFold0NPRealOOF,
    base_store: FastMoleculeStore,
    corruptor: GPUFPUnpackerAndCorruptor,
    device: torch.device,
    run_beam: bool = True,
    beam_size: int = 16,
    beam_full_n: bool = False,
) -> dict[str, float]:
    model.eval()
    pad_id = vf0.pad_id
    bos_id = vf0.bos_id
    eos_id = vf0.eos_id
    vocab = vf0.vocab

    res: dict[str, float] = {}

    # 1. Exact Real OOF NLL & token accuracy across all 1,000 val_fold0_np molecules
    for tag, p_arr in [("s2f", vf0.p_s2f), ("ens", vf0.p_ens)]:
        tot_loss = 0.0
        tot_toks = 0
        tot_acc = 0
        for i0 in range(0, vf0.n, 256):
            i1 = min(vf0.n, i0 + 256)
            max_l = int(vf0.smi_lens[i0:i1].max())
            p_t = torch.from_numpy(p_arr[i0:i1]).to(device)
            toks = torch.from_numpy(vf0.smi_tokens[i0:i1, :max_l]).long().to(device)
            ec = torch.from_numpy(vf0.elem_counts[i0:i1]).to(device)
            mass = torch.from_numpy(vf0.exact_mass[i0:i1]).to(device)
            db = torch.from_numpy(vf0.dbe[i0:i1]).to(device)
            dec_in = toks[:, :-1]
            targets = toks[:, 1:]
            mask = targets != pad_id
            tot_toks += int(mask.sum().item())
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(p_t, ec, mass, db, dec_in)
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    targets.reshape(-1),
                    ignore_index=pad_id,
                    reduction="sum",
                )
            tot_loss += float(loss.item())
            tot_acc += int(((logits.argmax(-1) == targets) & mask).sum().item())
        res[f"f0_{tag}_nll"] = tot_loss / max(tot_toks, 1)
        res[f"f0_{tag}_acc"] = tot_acc / max(tot_toks, 1)

    res["f0_comp_nll"] = 0.6 * res["f0_s2f_nll"] + 0.4 * res["f0_ens_nll"]

    # 2. Quick Oracle Clean NLL guard on first 1,024 internal val mols (verify zero catastrophic forgetting)
    tot_cl = 0.0
    tot_ct = 0
    sub_iv = base_store.val_idx[:1024]
    for i0 in range(0, len(sub_iv), 256):
        idxs = sub_iv[i0 : i0 + 256]
        fp_p, toks, ec, mass, db = base_store.get_batch_tensors(idxs, device)
        dec_in = toks[:, :-1]
        targets = toks[:, 1:]
        tot_ct += int((targets != pad_id).sum().item())
        y_c = corruptor.unpack(fp_p)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(y_c, ec, mass, db, dec_in)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=pad_id, reduction="sum"
            )
        tot_cl += float(loss.item())
    res["val_clean_nll"] = tot_cl / max(tot_ct, 1)

    # 3. Fast Real OOF Beam-16 (or B=32) exact canon_ik14 recovery on val_fold0_np
    if run_beam:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import rdMolDescriptors
        from metric import canonicalize_smiles_to_ik14
        RDLogger.DisableLog("rdApp.*")

        sub_idx = np.arange(vf0.n, dtype=np.int64) if beam_full_n else vf0.beam_sub_idx
        n_b = len(sub_idx)
        bs_beam = 64 if beam_size <= 16 else 32
        all_seqs = []
        all_scores = []
        for i0 in range(0, n_b, bs_beam):
            s = sub_idx[i0 : i0 + bs_beam]
            p_t = torch.from_numpy(vf0.p_s2f[s]).to(device)
            ec = torch.from_numpy(vf0.elem_counts[s]).to(device)
            mass = torch.from_numpy(vf0.exact_mass[s]).to(device)
            db = torch.from_numpy(vf0.dbe[s]).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                seqs, scores = model.beam_search(
                    p_t, ec, mass, db,
                    bos_id=bos_id, eos_id=eos_id, pad_id=pad_id,
                    beam_size=beam_size, max_len=156, length_penalty=0.0,
                )
            all_seqs.append(seqs.cpu().numpy())
            all_scores.append(scores.cpu().numpy())

        seqs_list = []
        scores_list = []
        for sq, sc in zip(all_seqs, all_scores):
            for j0 in range(sq.shape[0]):
                seqs_list.append(sq[j0])
                scores_list.append(sc[j0])

        h1 = h5 = h_all = n_val_top1 = n_ef_mol = 0
        mrr_sum = 0.0
        for j, mi in enumerate(sub_idx.tolist()):
            gt_ik = vf0.canon_iks[mi]
            gt_form = vf0.canon_formulas[mi]
            seen: dict[str, tuple[bool, float]] = {}
            has_ef = False
            sq_j = seqs_list[j]
            sc_j = scores_list[j]
            for b in range(beam_size):
                toks_s = []
                for tid in sq_j[b, 1:]:
                    itid = int(tid)
                    if itid == eos_id or itid == pad_id:
                        break
                    toks_s.append(vocab[itid])
                s_raw = "".join(toks_s)
                mol = Chem.MolFromSmiles(s_raw)
                if mol is None:
                    continue
                if b == 0:
                    n_val_top1 += 1
                ik14, csmi = canonicalize_smiles_to_ik14(s_raw)
                if ik14 is None or csmi is None:
                    continue
                cmol = Chem.MolFromSmiles(csmi)
                ef = (rdMolDescriptors.CalcMolFormula(cmol) == gt_form) if cmol is not None else False
                if ef:
                    has_ef = True
                lp = float(sc_j[b])
                if ik14 not in seen or lp > seen[ik14][1]:
                    seen[ik14] = (ef, lp)
            if has_ef:
                n_ef_mol += 1
            ranked = sorted(seen.items(), key=lambda kv: (1 if kv[1][0] else 0, kv[1][1]), reverse=True)
            rk = None
            for idx_r, (ik_c, _) in enumerate(ranked[:25], start=1):
                if ik_c == gt_ik:
                    rk = idx_r
                    break
            if rk == 1:
                h1 += 1
            if rk is not None and rk <= 5:
                h5 += 1
            if rk is not None:
                h_all += 1
                mrr_sum += 1.0 / rk

        tag_b = f"b{beam_size}"
        res[f"f0_{tag_b}_top1_valid"] = n_val_top1 / n_b
        res[f"f0_{tag_b}_ef_mols"] = n_ef_mol / n_b
        res[f"f0_{tag_b}_top1"] = h1 / n_b
        res[f"f0_{tag_b}_top5"] = h5 / n_b
        res[f"f0_{tag_b}_topK"] = h_all / n_b
        res[f"f0_{tag_b}_mrr"] = mrr_sum / n_b

    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=DATA_DIR)
    parser.add_argument("--oof_dir", type=str, default=OOF_DIR)
    parser.add_argument("--warm_start", type=str, default=V1_CKPT_PATH)
    parser.add_argument("--out_dir", type=str, default=OUT_DIR_DEFAULT)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--steps_per_epoch", type=int, default=350)
    parser.add_argument("--max_minutes", type=float, default=20.0)
    parser.add_argument("--batch_size", type=int, default=384)
    parser.add_argument("--lr", type=float, default=2.0e-4, help="Conditioning/denoising encoder peak LR")
    parser.add_argument("--dec_lr", type=float, default=4.5e-5, help="8-layer SMILES decoder peak LR (gentle to prevent memorizing 72K NP OOF SMILES)")
    parser.add_argument("--min_lr", type=float, default=6.0e-6)
    parser.add_argument("--min_dec_lr", type=float, default=2.0e-6)
    parser.add_argument("--warmup_epochs", type=float, default=1.0)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--dropout", type=float, default=0.12)
    parser.add_argument("--ema_decay", type=float, default=0.996)
    parser.add_argument("--real_oof_frac", type=float, default=0.50)
    parser.add_argument("--clean_frac", type=float, default=0.05)
    parser.add_argument("--np_oof_share", type=float, default=0.42)
    parser.add_argument("--eval_every", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261213)
    args = parser.parse_args()

    is_ddp = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    if is_ddp:
        dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=30))
        rank = dist.get_rank()
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = dist.get_world_size()
    else:
        rank = 0
        local_rank = 0
        world_size = 1

    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)

    if rank == 0:
        os.makedirs(args.out_dir, exist_ok=True)

    t_start = time.time()
    mixed_store = MixedOOFStore(args.data_dir, args.oof_dir)
    bit_freqs = np.load(BIT_FREQS_PATH).astype(np.float32)
    corruptor = GPUFPUnpackerAndCorruptor(bit_freqs).to(device)
    pad_id = int(mixed_store.base.vocab_meta["pad_id"])

    # Warm-start STRICT=TRUE from MSNovelist-10226 v1 FP16 checkpoint (with fine-tune dropout)
    ck_v1 = torch.load(args.warm_start, map_location="cpu", weights_only=True)
    model_cfg = dict(ck_v1["config"])
    model_cfg["dropout"] = float(args.dropout)
    base_model = MSNovelist10226(**model_cfg, bit_freqs=bit_freqs).to(device)
    sd_f32 = {k: (v.float() if v.dtype == torch.float16 else v) for k, v in ck_v1["state_dict"].items()}
    base_model.load_state_dict(sd_f32, strict=True)

    # Leak-free val_fold0_np real OOF evaluator on rank 0
    vf0 = None
    if rank == 0:
        msn_df = pl.read_parquet(os.path.join(args.data_dir, "molecules.parquet"), columns=["canon_ik14"])
        train_iks_set = set(msn_df["canon_ik14"].to_list())
        vf0 = ValFold0NPRealOOF(mixed_store.base.vocab_meta, train_iks_set)
        n_params = sum(p.numel() for p in base_model.parameters())
        print(
            f"[MSNovelist-10226 v2] Warm-started strict=True from {args.warm_start} | "
            f"Params={n_params:,} (~{n_params*2/1e6:.1f} MB FP16) | World={world_size} | "
            f"Global BS={args.batch_size*world_size} | Steps/ep={args.steps_per_epoch} | "
            f"Mix: {args.real_oof_frac*100:.0f}% Real OOF ({len(mixed_store.oof_msn_idx):,} mols, "
            f"{args.np_oof_share*100:.0f}% NP) + {(1-args.real_oof_frac-args.clean_frac)*100:.0f}% Synth784K + "
            f"{args.clean_frac*100:.0f}% Clean | enc_lr={args.lr:.1e}->{args.min_lr:.1e}, "
            f"dec_lr={args.dec_lr:.1e}->{args.min_dec_lr:.1e} drop={args.dropout} wd={args.weight_decay} EMA={args.ema_decay}",
            flush=True,
        )

    ema = FineTuneEMA(base_model, decay=args.ema_decay) if rank == 0 else None

    if is_ddp:
        ddp_model: nn.Module = DDP(base_model, device_ids=[local_rank], broadcast_buffers=False)
    else:
        ddp_model = base_model

    # Differential LR parameter groups: Conditioning/Denoising Encoder vs 8-layer SMILES Decoder
    enc_decay, enc_nodecay, dec_decay, dec_nodecay = [], [], [], []
    dec_prefixes = ("tok_emb.", "pos_emb.", "dec_layers.", "dec_norm_out.", "lm_head.")
    for name, p in base_model.named_parameters():
        if not p.requires_grad:
            continue
        is_dec = name.startswith(dec_prefixes)
        no_wd = (p.ndim < 2 or "emb" in name or "norm" in name or "bit_" in name)
        if is_dec:
            (dec_nodecay if no_wd else dec_decay).append(p)
        else:
            (enc_nodecay if no_wd else enc_decay).append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": enc_decay, "weight_decay": args.weight_decay, "lr": args.lr, "group_type": "enc"},
            {"params": enc_nodecay, "weight_decay": 0.0, "lr": args.lr, "group_type": "enc"},
            {"params": dec_decay, "weight_decay": args.weight_decay, "lr": args.dec_lr, "group_type": "dec"},
            {"params": dec_nodecay, "weight_decay": 0.0, "lr": args.dec_lr, "group_type": "dec"},
        ],
        betas=(0.9, 0.95),
        fused=True,
    )

    total_steps = args.epochs * args.steps_per_epoch
    warmup_steps = int(args.warmup_epochs * args.steps_per_epoch)

    def get_lrs(step: int) -> tuple[float, float]:
        if step < warmup_steps:
            sc = float(step + 1) / float(max(warmup_steps, 1))
            return args.lr * sc, args.dec_lr * sc
        prog = min(1.0, float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1)))
        cos = 0.5 * (1.0 + math.cos(math.pi * prog))
        return (
            args.min_lr + (args.lr - args.min_lr) * cos,
            args.min_dec_lr + (args.dec_lr - args.min_dec_lr) * cos,
        )

    # Epoch 0 Baseline Audit (Warm-start v1 on real OOF val_fold0_np BEFORE any fine-tuning!)
    if rank == 0 and vf0 is not None and ema is not None:
        m0 = evaluate_real_oof_val_fold0(
            ema.ema, vf0, mixed_store.base, corruptor, device, run_beam=True, beam_size=16
        )
        rec0 = {"epoch": 0, "global_step": 0, "lr": 0.0, "train_nll": 0.0, **{k: round(v, 5) for k, v in m0.items()}, "elapsed_min": 0.0}
        history.append(rec0)
        best_nll = m0["f0_comp_nll"]
        best_beam_mrr = m0["f0_b16_mrr"]
        print(
            f"[Ep  0 (v1 base)] f0_s2f_nll={m0['f0_s2f_nll']:.4f} (acc={m0['f0_s2f_acc']*100:.2f}%) | "
            f"f0_ens_nll={m0['f0_ens_nll']:.4f} | clean={m0['val_clean_nll']:.4f} | "
            f"BEAM16(n=256): top1={m0['f0_b16_top1']*100:.1f}% top5={m0['f0_b16_top5']*100:.1f}% "
            f"top16={m0['f0_b16_topK']*100:.1f}% MRR={m0['f0_b16_mrr']:.4f} (EF={m0['f0_b16_ef_mols']*100:.1f}%)",
            flush=True,
        )
    if is_ddp:
        dist.barrier()

    global_step = 0
    for epoch in range(1, args.epochs + 1):
        t_ep = time.time()
        ddp_model.train()
        batches = mixed_store.build_epoch_schedule(
            steps_per_epoch=args.steps_per_epoch,
            batch_size=args.batch_size,
            rank=rank,
            world_size=world_size,
            seed=args.seed + epoch * 1009,
            real_oof_frac=args.real_oof_frac,
            clean_frac=args.clean_frac,
            np_oof_share=args.np_oof_share,
        )

        ep_loss_sum = 0.0
        ep_steps = 0

        for binfo in batches:
            lr_now = get_lr(global_step)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            p_in, toks, ec, mass, db = mixed_store.fetch_batch(binfo, corruptor, device)
            dec_in = toks[:, :-1]
            enc_lr_now, dec_lr_now = get_lrs(global_step)
            for pg in optimizer.param_groups:
                pg["lr"] = enc_lr_now if pg["group_type"] == "enc" else dec_lr_now

            p_in, toks, ec, mass, db = mixed_store.fetch_batch(binfo, corruptor, device)
            dec_in = toks[:, :-1]
            targets = toks[:, 1:]

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = ddp_model(p_in, ec, mass, db, dec_in)
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    targets.reshape(-1),
                    ignore_index=pad_id,
                )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(base_model.parameters(), 1.0)
            optimizer.step()

            if rank == 0 and ema is not None:
                ema.update(base_model)

            ep_loss_sum += float(loss.item())
            ep_steps += 1
            global_step += 1

        dt_ep = time.time() - t_ep
        elapsed_min = (time.time() - t_start) / 60.0

        stop_flag = torch.tensor([1 if elapsed_min >= args.max_minutes else 0], device=device)
        if is_ddp:
            dist.broadcast(stop_flag, src=0)
        is_last = (epoch == args.epochs) or (int(stop_flag.item()) == 1)
        do_eval = (epoch == 1) or (epoch % args.eval_every == 0) or is_last

        if do_eval and rank == 0 and vf0 is not None and ema is not None:
            run_beam = (epoch == 1) or (epoch % args.eval_every == 0) or is_last
            m = evaluate_real_oof_val_fold0(
                ema.ema, vf0, mixed_store.base, corruptor, device, run_beam=run_beam, beam_size=16
            )
            train_loss = ep_loss_sum / max(ep_steps, 1)
            rec = {
                "epoch": epoch,
                "global_step": global_step,
                "enc_lr": round(enc_lr_now, 7),
                "dec_lr": round(dec_lr_now, 7),
                "train_nll": round(train_loss, 5),
                **{k: round(v, 5) for k, v in m.items()},
                "ep_sec": round(dt_ep, 2),
                "elapsed_min": round(elapsed_min, 2),
            }
            history.append(rec)

            msg = (
                f"[Ep {epoch:2d}/{args.epochs}] elr={enc_lr_now:.1e} dlr={dec_lr_now:.1e} tr={train_loss:.4f} | "

            if m["f0_comp_nll"] < best_nll:
                best_nll = m["f0_comp_nll"]
                sz_mb = save_verified_fp16_checkpoint(
                    ema.ema, best_nll_path, model_cfg, mixed_store.base.vocab_meta, rec
                )
                msg += f" *BEST_NLL({sz_mb:.1f}MB)*"

            if run_beam and m["f0_b16_mrr"] > best_beam_mrr:
                best_beam_mrr = m["f0_b16_mrr"]
                save_verified_fp16_checkpoint(
                    ema.ema, best_beam_path, model_cfg, mixed_store.base.vocab_meta, rec
                )
                msg += " *BEST_BEAM*"

            print(msg, flush=True)
            with open(os.path.join(args.out_dir, "history.json"), "w") as f:
                json.dump(history, f, indent=2)
        elif rank == 0:
            print(
                f"[Ep {epoch:2d}/{args.epochs}] lr={lr_now:.2e} tr={ep_loss_sum/max(ep_steps,1):.4f} | "
                f"{dt_ep:.1f}s ({elapsed_min:.1f}m)",
                flush=True,
            )

        if is_ddp:
                f"[Ep {epoch:2d}/{args.epochs}] elr={enc_lr_now:.1e} dlr={dec_lr_now:.1e} tr={ep_loss_sum/max(ep_steps,1):.4f} | "
                f"{dt_ep:.1f}s ({elapsed_min:.1f}m)",
                flush=True,
            )

        if is_ddp:
            dist.barrier()
        if is_last:
            if rank == 0:
                print(f"[MSNovelist-10226 v2] Stopping cleanly at epoch {epoch} ({elapsed_min:.1f}m).", flush=True)
            break

    # Final leak-free selection on FULL val_fold0_np (n=1,000, Beam-16) across all candidate checkpoints
    if rank == 0 and vf0 is not None:
        run1_path = os.path.join(args.out_dir, "run1_best_ema_fp16.pt")
        cands_to_check = []
        if os.path.exists(best_nll_path):
            cands_to_check.append(("best_nll", best_nll_path))
        if os.path.exists(best_beam_path):
            cands_to_check.append(("best_beam", best_beam_path))
        if os.path.exists(run1_path):
            cands_to_check.append(("run1_best", run1_path))

        if len(cands_to_check) >= 2:
            print("\n[MSNovelist-10226 v2] Final leak-free selection on FULL val_fold0_np (n=1,000, B=16)...", flush=True)
            scores_full = {}
            for tag, pth in cands_to_check:
                ck = torch.load(pth, map_location="cpu", weights_only=True)
                probe = MSNovelist10226(**ck["config"], bit_freqs=bit_freqs).to(device)
                probe.load_state_dict({k: (v.float() if v.dtype == torch.float16 else v) for k, v in ck["state_dict"].items()}, strict=True)
                mf = evaluate_real_oof_val_fold0(
                    probe, vf0, mixed_store.base, corruptor, device, run_beam=True, beam_size=16, beam_full_n=True
                )
                scores_full[tag] = mf
                print(
                    f"  [{tag:9s} ep={ck['metrics']['epoch']:2d}] f0_s2f_nll={mf['f0_s2f_nll']:.4f} comp={mf['f0_comp_nll']:.4f} | "
                    f"FULL n=1000 B16: top1={mf['f0_b16_top1']*100:.2f}% top5={mf['f0_b16_top5']*100:.2f}% "
                    f"top16={mf['f0_b16_topK']*100:.2f}% MRR={mf['f0_b16_mrr']:.4f} EF={mf['f0_b16_ef_mols']*100:.1f}%",
                    flush=True,
                )
                del probe
            # Pick highest FULL val_fold0_np (n=1,000) Beam-16 MRR (tie-break by lowest f0_comp_nll)
            winner_tag, winner_path = max(
                cands_to_check,
                key=lambda tp: (scores_full[tp[0]]["f0_b16_mrr"], -scores_full[tp[0]]["f0_comp_nll"]),
            )
            if winner_path != best_nll_path:
                os.replace(winner_path, best_nll_path)
            for tag, pth in cands_to_check:
                if pth != best_nll_path and os.path.exists(pth):
                    os.remove(pth)
            print(f"[MSNovelist-10226 v2] Selected winner on val_fold0_np (n=1,000): {winner_tag} -> {best_nll_path}", flush=True)
        probe_fin.load_state_dict({k: (v.float() if v.dtype == torch.float16 else v) for k, v in ck_fin["state_dict"].items()}, strict=True)
        n_bad = sum(int((~torch.isfinite(v)).sum().item()) for v in ck_fin["state_dict"].values() if v.dtype.is_floating_point)
        assert n_bad == 0
        sz = os.path.getsize(best_nll_path) / 1e6
        print(
            f"[MSNovelist-10226 v2] VERIFIED FINAL CKPT: {best_nll_path} ({sz:.2f} MB FP16, "
            f"weights_only=True, strict=True, 0 NaN/Inf, epoch={ck_fin['metrics']['epoch']})",
            flush=True,
        )

    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
