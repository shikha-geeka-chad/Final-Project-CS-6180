#!/usr/bin/env python3
"""MSNovelist-10226 v3: 3-Family Real OOF FP Deconvolution Fine-Tuning (Spec2FP v2 + DreaMS + UltraMS v2).

Upgrades over MSNovelist-10226 v2:
  1. Adds FULL 4-fold DreaMS-10226 real OOF logits (493,820 views across ALL 216,445 training molecules,
     r=0.75 orthogonal to Spec2FP!) alongside Spec2FP-10226 v2 (Folds 1-4) and UltraMS-10226 v2 (Folds 1-2).
  2. Samples realistic 3-way & 2-way convex logit blends matching the exact 3-family / 4-way inference
     distribution (Spec2FP + DreaMS + UltraMS), plus single-family views for robustness.
  3. Monitors & selects strictly leak-free on FULL val_fold0_np (n=1,000) 3-family real OOF
     (0.4638*S2F + 0.0925*UMS + 0.3243*DreaMS - 0.1896) NLL & Beam-16 exact canon_ik14 recovery.
  4. Supports single-GPU parallel multi-seed training (e.g. Seed 1 on GPU 2, Seed 2 on GPU 3)
     with gradient accumulation so effective BS=768 matches high-signal updates.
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
import torch.nn as nn
import torch.nn.functional as F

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
from train_msnovelist_10226_v2 import FineTuneEMA

V1_CKPT_PATH = "/workspace/casmi26/checkpoints/msnovelist_10226/best_ema_fp16.pt"
OOF_DIR_V3 = "/workspace/casmi26/data/msnovelist_10226_v3_oof_tmp"
BENCH_DIR = "/workspace/casmi26/data/cv_benchmark"
S2F_F0_NP_NPZ = "/workspace/casmi26/checkpoints/spec2fp_10226_v2/fold0/oof_preds_val_fold0_np.npz"
UMS_F0_NP_NPZ = "/workspace/casmi26/checkpoints/ultrams_10226_v2/fold0/oof_preds_val_fold0_np.npz"
DRM_F0_NP_NPZ = "/workspace/casmi26/checkpoints/dreams_10226/fold0/oof_preds_val_fold0_np.npz"


class MixedOOFStoreV3:
    """Combines full 784K FastMoleculeStore with strictly 0%-leak 3-family Real OOF (S2F + DreaMS + UMS)."""

    def __init__(self, data_dir: str = DATA_DIR, oof_dir: str = OOF_DIR_V3) -> None:
        self.base = FastMoleculeStore(data_dir)
        self.oof_msn_idx = np.load(os.path.join(oof_dir, "oof_mol_msn_idx.npy"))
        self.oof_fold = np.load(os.path.join(oof_dir, "oof_mol_fold.npy"))
        self.oof_is_np = np.load(os.path.join(oof_dir, "oof_mol_is_np.npy"))
        self.oof_s2f_rows = np.load(os.path.join(oof_dir, "oof_s2f_view_rows.npy"))
        self.oof_ums_rows = np.load(os.path.join(oof_dir, "oof_ums_view_rows.npy"))

        self.s2f_logits = np.load(os.path.join(oof_dir, "s2f_logits_fp16.npy"), mmap_mode="r")
        self.drm_logits = np.load(os.path.join(oof_dir, "drm_logits_fp16.npy"), mmap_mode="r")
        self.ums_logits = np.load(os.path.join(oof_dir, "ums_logits_fp16.npy"), mmap_mode="r")

        self.np_oof_pos = np.where(self.oof_is_np)[0].astype(np.int32)
        self.e180_oof_pos = np.where(~self.oof_is_np)[0].astype(np.int32)
        assert not np.any(self.base.is_val[self.oof_msn_idx]), "OOF mol leaked into internal val!"

    def build_epoch_schedule(
        self,
        steps_per_epoch: int,
        batch_size: int,
        seed: int,
        real_oof_frac: float = 0.55,
        clean_frac: float = 0.05,
        np_oof_share: float = 0.52,
        bucket_mult: int = 32,
    ) -> list[dict[str, np.ndarray]]:
        rng = np.random.default_rng(seed)
        n_total = steps_per_epoch * batch_size

        n_real = int(round(n_total * real_oof_frac))
        n_clean = int(round(n_total * clean_frac))
        n_synth = n_total - n_real - n_clean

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

        s2f_r = self.oof_s2f_rows[oof_pos]
        ums_r = self.oof_ums_rows[oof_pos]
        has_v1 = s2f_r[:, 1] >= 0
        has_v2 = s2f_r[:, 2] >= 0

        u_view = rng.random(n_real)
        chosen_v = np.zeros(n_real, dtype=np.int32)
        dual_m = has_v1 & has_v2
        chosen_v[dual_m & (u_view >= 0.50) & (u_view < 0.75)] = 1
        chosen_v[dual_m & (u_view >= 0.75)] = 2
        two_m = has_v1 & (~has_v2)
        chosen_v[two_m & (u_view >= 0.55)] = 1

        ar = np.arange(n_real)
        sel_s2f_row = s2f_r[ar, chosen_v].astype(np.int32)
        sel_ums_row = ums_r[ar, chosen_v].astype(np.int32)
        has_ums = sel_ums_row >= 0

        # Sample 3-family weights (w_s2f, w_drm, w_ums) matching exact inference distribution + single-family robustness!
        w_s2f = np.zeros(n_real, dtype=np.float32)
        w_drm = np.zeros(n_real, dtype=np.float32)
        w_ums = np.zeros(n_real, dtype=np.float32)

        u_fam = rng.random(n_real)
        # Mode 0 (52%): Realistic multi-family ensemble matching exact 3-way / 4-way inference distribution
        m_ens = u_fam < 0.52
        # Mode 1 (20%): Pure Spec2FP v2
        m_s2f = (u_fam >= 0.52) & (u_fam < 0.72)
        # Mode 2 (18%): Pure DreaMS-10226
        m_drm = (u_fam >= 0.72) & (u_fam < 0.90)
        # Mode 3 (10%): Pure UltraMS (where available) else S2F+DreaMS 50/50
        m_ums = u_fam >= 0.90

        # Ensemble draws with UltraMS available (Folds 1 & 2): 3-way Dirichlet around (0.48, 0.34, 0.18)
        m_ens3 = m_ens & has_ums
        n3 = int(m_ens3.sum())
        if n3 > 0:
            d3 = rng.dirichlet([4.5, 3.2, 1.8], size=n3).astype(np.float32)
            # Scale slightly toward calibrated BCE sum ~0.88..1.05
            sc3 = rng.uniform(0.86, 1.04, size=(n3, 1)).astype(np.float32)
            d3 = d3 * sc3
            w_s2f[m_ens3] = d3[:, 0]
            w_drm[m_ens3] = d3[:, 1]
            w_ums[m_ens3] = d3[:, 2]

        # Ensemble draws without UltraMS (Folds 3 & 4): 2-way S2F + DreaMS around (0.58, 0.42)
        m_ens2 = m_ens & (~has_ums)
        n2 = int(m_ens2.sum())
        if n2 > 0:
            a2 = rng.uniform(0.35, 0.75, size=n2).astype(np.float32)
            sc2 = rng.uniform(0.86, 1.04, size=n2).astype(np.float32)
            w_s2f[m_ens2] = a2 * sc2
            w_drm[m_ens2] = (1.0 - a2) * sc2

        w_s2f[m_s2f] = 1.0
        w_drm[m_drm] = 1.0

        m_ums_ok = m_ums & has_ums
        m_ums_fb = m_ums & (~has_ums)
        w_ums[m_ums_ok] = 1.0
        w_s2f[m_ums_fb] = 0.5
        w_drm[m_ums_fb] = 0.5

        real_msn_idx = self.oof_msn_idx[oof_pos].astype(np.int32)
        full_draws = _draw_balanced(self.base.train_idx.astype(np.int32), n_synth + n_clean)
        synth_msn_idx = full_draws[:n_synth]
        clean_msn_idx = full_draws[n_synth:]

        all_msn = np.concatenate([real_msn_idx, synth_msn_idx, clean_msn_idx])
        all_src = np.concatenate([
            np.zeros(n_real, dtype=np.int8),
            np.ones(n_synth, dtype=np.int8),
            np.full(n_clean, 2, dtype=np.int8),
        ])
        pad_i = np.full(n_synth + n_clean, -1, dtype=np.int32)
        pad_f = np.zeros(n_synth + n_clean, dtype=np.float32)
        all_s2f = np.concatenate([sel_s2f_row, pad_i])
        all_ums = np.concatenate([sel_ums_row, pad_i])
        all_ws = np.concatenate([w_s2f, pad_f])
        all_wd = np.concatenate([w_drm, pad_f])
        all_wu = np.concatenate([w_ums, pad_f])

        perm = rng.permutation(n_total)
        mega_size = batch_size * bucket_mult
        batches: list[dict[str, np.ndarray]] = []
        for i0 in range(0, n_total, mega_size):
            chunk = perm[i0 : i0 + mega_size]
            order = np.argsort(self.base.smi_lens[all_msn[chunk]], kind="mergesort")
            chunk = chunk[order]
            for j0 in range(0, len(chunk), batch_size):
                g = chunk[j0 : j0 + batch_size]
                batches.append({
                    "msn_idx": all_msn[g],
                    "src": all_src[g],
                    "s2f_row": all_s2f[g],
                    "ums_row": all_ums[g],
                    "w_s2f": all_ws[g],
                    "w_drm": all_wd[g],
                    "w_ums": all_wu[g],
                })
        rng.shuffle(batches)
        return batches

    def fetch_batch(
        self,
        binfo: dict[str, np.ndarray],
        corruptor: GPUFPUnpackerAndCorruptor,
        device: torch.device,
        jitter_mode: str = "mild",
    ) -> tuple[torch.Tensor, ...]:
        msn_idx = binfo["msn_idx"]
        src = binfo["src"]
        s2f_row = binfo["s2f_row"]
        ums_row = binfo["ums_row"]
        w_s2f = binfo["w_s2f"]
        w_drm = binfo["w_drm"]
        w_ums = binfo["w_ums"]

        fp_p, toks, ec, mass, db = self.base.get_batch_tensors(msn_idx, device)
        B = len(msn_idx)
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
            ws = w_s2f[r_pos]
            wd = w_drm[r_pos]
            wu = w_ums[r_pos]

            z_np = np.zeros((nr, FP_SELECTED_BITS), dtype=np.float32)
            ns = ws > 0.0
            if np.any(ns):
                z_np[ns] += ws[ns, None] * np.asarray(self.s2f_logits[sr[ns]], dtype=np.float32)
            nd = wd > 0.0
            if np.any(nd):
                zd = np.clip(np.asarray(self.drm_logits[sr[nd]], dtype=np.float32), -25.0, 25.0)
                z_np[nd] += wd[nd, None] * zd
            nu = (ur >= 0) & (wu > 0.0)
            if np.any(nu):
                z_np[nu] += wu[nu, None] * np.asarray(self.ums_logits[ur[nu]], dtype=np.float32)

            z_t = torch.from_numpy(z_np).to(device, non_blocking=True)
            if jitter_mode == "mild":
                temp = torch.empty((nr, 1), device=device).uniform_(0.84, 1.16)
                bias = torch.empty((nr, 1), device=device).normal_(-0.08, 0.22)
                z_aug = z_t * temp + bias
                add_noise = (torch.rand((nr, 1), device=device) < 0.70).float()
                sig_n = torch.empty((nr, 1), device=device).uniform_(0.10, 0.35)
                z_aug = z_aug + add_noise * (sig_n * torch.randn_like(z_aug))
                mix_prob = 0.15
                bit_mask_prob = 0.25
                bit_drop_rate = 0.04
            else:
                temp = torch.empty((nr, 1), device=device).uniform_(0.78, 1.22)
                bias = torch.empty((nr, 1), device=device).normal_(-0.10, 0.28)
                z_aug = z_t * temp + bias
                add_noise = (torch.rand((nr, 1), device=device) < 0.80).float()
                sig_n = torch.empty((nr, 1), device=device).uniform_(0.16, 0.48)
                z_aug = z_aug + add_noise * (sig_n * torch.randn_like(z_aug))
                mix_prob = 0.28
                bit_mask_prob = 0.35
                bit_drop_rate = 0.05

            mix_row = torch.rand((nr, 1), device=device) < mix_prob
            if mix_row.any():
                y_r = corruptor.unpack(fp_p[torch.from_numpy(r_pos).to(device)])
                p_syn_r = corruptor.corrupt(y_r, clean_prob=0.0).clamp(1e-5, 1.0 - 1e-5)
                z_syn_r = torch.log(p_syn_r / (1.0 - p_syn_r))
                lam = torch.empty((nr, 1), device=device).uniform_(0.08, 0.26)
                z_aug = torch.where(mix_row, (1.0 - lam) * z_aug + lam * z_syn_r, z_aug)

            mask_row = torch.rand((nr, 1), device=device) < bit_mask_prob
            if mask_row.any():
                bit_drop = mask_row & (torch.rand((nr, FP_SELECTED_BITS), device=device) < bit_drop_rate)
                z_aug = torch.where(bit_drop, corruptor.prior_logit.unsqueeze(0), z_aug)

            r_idx = torch.from_numpy(r_pos).to(device)
            p_in[r_idx] = torch.sigmoid(z_aug.clamp(-25.0, 25.0))

        return p_in, toks, ec, mass, db


class ValFold0NPRealOOFV3:
    """Strictly leak-free 3-family real OOF validation set on val_fold0_np (n=1,000)."""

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
        self.z_drm = np.clip(_align(DRM_F0_NP_NPZ), -25.0, 25.0)
        # Exact leak-free 3-family calibrated blend matching inference!
        self.z_ens3 = 0.4638 * self.z_s2f + 0.0925 * self.z_ums + 0.3243 * self.z_drm - 0.1896

        self.p_s2f = (1.0 / (1.0 + np.exp(-np.clip(self.z_s2f, -25.0, 25.0)))).astype(np.float32)
        self.p_drm = (1.0 / (1.0 + np.exp(-np.clip(self.z_drm, -25.0, 25.0)))).astype(np.float32)
        self.p_ens3 = (1.0 / (1.0 + np.exp(-np.clip(self.z_ens3, -25.0, 25.0)))).astype(np.float32)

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
def evaluate_v3_val_fold0(
    model: MSNovelist10226,
    vf0: ValFold0NPRealOOFV3,
    base_store: FastMoleculeStore,
    corruptor: GPUFPUnpackerAndCorruptor,
    device: torch.device,
    run_beam: bool = True,
    beam_size: int = 16,
    beam_full_n: bool = False,
) -> dict[str, float]:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors
    from metric import canonicalize_smiles_to_ik14

    RDLogger.DisableLog("rdApp.*")
    model.eval()
    pad_id = vf0.pad_id
    bos_id = vf0.bos_id
    eos_id = vf0.eos_id
    vocab = vf0.vocab
    res: dict[str, float] = {}

    for tag, p_arr in [("s2f", vf0.p_s2f), ("drm", vf0.p_drm), ("ens3", vf0.p_ens3)]:
        tot_loss = 0.0
        tot_toks = 0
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
                    logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=pad_id, reduction="sum"
                )
            tot_loss += float(loss.item())
        res[f"f0_{tag}_nll"] = tot_loss / max(tot_toks, 1)

    res["f0_comp_nll"] = 0.55 * res["f0_ens3_nll"] + 0.25 * res["f0_s2f_nll"] + 0.20 * res["f0_drm_nll"]

    # Clean Oracle check on internal val (ensures zero catastrophic forgetting)
    val_sub = base_store.val_idx[:512]
    fp_p, toks, ec, mass, db = base_store.get_batch_tensors(val_sub, device)
    p_clean = corruptor.unpack(fp_p)
    dec_in, targets = toks[:, :-1], toks[:, 1:]
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits_c = model(p_clean, ec, mass, db, dec_in)
        res["val_clean_nll"] = float(
            F.cross_entropy(logits_c.reshape(-1, logits_c.size(-1)), targets.reshape(-1), ignore_index=pad_id).item()
        )

    if run_beam:
        idxs = np.arange(vf0.n, dtype=np.int64) if beam_full_n else vf0.beam_sub_idx
        n_b = len(idxs)
        h1 = h5 = h_all = n_ef = 0
        mrr_sum = 0.0
        for i0 in range(0, n_b, 32):
            sub_i = idxs[i0 : i0 + 32]
            p_t = torch.from_numpy(vf0.p_ens3[sub_i]).to(device)
            ec = torch.from_numpy(vf0.elem_counts[sub_i]).to(device)
            mass = torch.from_numpy(vf0.exact_mass[sub_i]).to(device)
            db = torch.from_numpy(vf0.dbe[sub_i]).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                seqs, scores = model.beam_search(
                    p_t, ec, mass, db, bos_id=bos_id, eos_id=eos_id, pad_id=pad_id,
                    beam_size=beam_size, max_len=144, length_penalty=0.6,
                )
            seqs_np = seqs.cpu().numpy()
            scores_np = scores.cpu().numpy()
            for j, gi in enumerate(sub_i.tolist()):
                gt_ik = vf0.canon_iks[gi]
                gt_form = vf0.canon_formulas[gi]
                seen: dict[str, tuple[bool, float]] = {}
                got_ef = False
                for b in range(beam_size):
                    tok_ids = seqs_np[j, b].tolist()
                    chars = []
                    for tid in tok_ids[1:]:
                        if tid == eos_id or tid == pad_id:
                            break
                        chars.append(vocab[tid])
                    smi = "".join(chars)
                    if len(smi) > 160:
                        continue
                    mol = Chem.MolFromSmiles(smi)
                    if mol is None or mol.GetNumAtoms() > 110:
                        continue
                    ik14, csmi = canonicalize_smiles_to_ik14(smi)
                    if ik14 is None or csmi is None:
                        continue
                    cm = Chem.MolFromSmiles(csmi)
                    ef = (rdMolDescriptors.CalcMolFormula(cm) == gt_form) if cm is not None else False
                    if ef:
                        got_ef = True
                    sc = float(scores_np[j, b])
                    prev = seen.get(ik14)
                    if prev is None or sc > prev[1]:
                        seen[ik14] = (ef or (prev[0] if prev else False), sc)
                if got_ef:
                    n_ef += 1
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
        res[f"f0_b{beam_size}_ef_mols"] = n_ef / n_b
        res[f"f0_b{beam_size}_top1"] = h1 / n_b
        res[f"f0_b{beam_size}_top5"] = h5 / n_b
        res[f"f0_b{beam_size}_topK"] = h_all / n_b
        res[f"f0_b{beam_size}_mrr"] = mrr_sum / n_b
    return res


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", type=str, default=DATA_DIR)
    p.add_argument("--oof_dir", type=str, default=OOF_DIR_V3)
    p.add_argument("--warm_start", type=str, default=V1_CKPT_PATH)
    p.add_argument("--out_dir", type=str, required=True)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--steps_per_epoch", type=int, default=450)
    p.add_argument("--batch_size", type=int, default=384)
    p.add_argument("--grad_accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=1.6e-4)
    p.add_argument("--dec_lr", type=float, default=1.2e-4)
    p.add_argument("--min_lr", type=float, default=6.0e-6)
    p.add_argument("--min_dec_lr", type=float, default=4.0e-6)
    p.add_argument("--warmup_epochs", type=float, default=1.0)
    p.add_argument("--weight_decay", type=float, default=0.05)
    p.add_argument("--dropout", type=float, default=0.10)
    p.add_argument("--ema_decay", type=float, default=0.996)
    p.add_argument("--real_oof_frac", type=float, default=0.55)
    p.add_argument("--clean_frac", type=float, default=0.05)
    p.add_argument("--np_oof_share", type=float, default=0.52)
    p.add_argument("--jitter_mode", type=str, default="mild", choices=["mild", "moderate"])
    p.add_argument("--eval_every", type=int, default=1)
    p.add_argument("--skip_ep0_beam", action="store_true", default=False)
    p.add_argument("--seed", type=int, default=20261221)
    args = p.parse_args()

    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    t_start = time.time()
    mixed_store = MixedOOFStoreV3(args.data_dir, args.oof_dir)
    bit_freqs = np.load(BIT_FREQS_PATH).astype(np.float32)
    corruptor = GPUFPUnpackerAndCorruptor(bit_freqs).to(device)
    pad_id = int(mixed_store.base.vocab_meta["pad_id"])

    ck_v1 = torch.load(args.warm_start, map_location="cpu", weights_only=True)
    model_cfg = dict(ck_v1["config"])
    model_cfg["dropout"] = float(args.dropout)
    model = MSNovelist10226(**model_cfg, bit_freqs=bit_freqs).to(device)
    sd_f32 = {k: (v.float() if v.dtype == torch.float16 else v) for k, v in ck_v1["state_dict"].items()}
    model.load_state_dict(sd_f32, strict=True)

    msn_df = pl.read_parquet(os.path.join(args.data_dir, "molecules.parquet"), columns=["canon_ik14"])
    vf0 = ValFold0NPRealOOFV3(mixed_store.base.vocab_meta, set(msn_df["canon_ik14"].to_list()))

    print(
        f"[MSNovelist-10226 v3] seed={args.seed} | warm={args.warm_start} | BS={args.batch_size}x{args.grad_accum}="
        f"{args.batch_size*args.grad_accum} | epochs={args.epochs}x{args.steps_per_epoch} | "
        f"enc_lr={args.lr:.1e} dec_lr={args.dec_lr:.1e} drop={args.dropout} jitter={args.jitter_mode} "
        f"real={args.real_oof_frac:.2f} np_share={args.np_oof_share:.2f} EMA={args.ema_decay}",
        flush=True,
    )

    ema = FineTuneEMA(model, decay=args.ema_decay)

    enc_decay, enc_nodecay, dec_decay, dec_nodecay = [], [], [], []
    dec_prefixes = ("tok_emb.", "pos_emb.", "dec_layers.", "dec_norm_out.", "lm_head.")
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_dec = name.startswith(dec_prefixes)
        no_wd = (param.ndim < 2 or "emb" in name or "norm" in name or "bit_" in name)
        if is_dec:
            (dec_nodecay if no_wd else dec_decay).append(param)
        else:
            (enc_nodecay if no_wd else enc_decay).append(param)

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

    total_opt_steps = args.epochs * args.steps_per_epoch
    warmup_steps = int(args.warmup_epochs * args.steps_per_epoch)

    def get_lrs(step: int) -> tuple[float, float]:
        if step < warmup_steps:
            sc = float(step + 1) / float(max(warmup_steps, 1))
            return args.lr * sc, args.dec_lr * sc
        prog = min(1.0, float(step - warmup_steps) / float(max(total_opt_steps - warmup_steps, 1)))
        cos = 0.5 * (1.0 + math.cos(math.pi * prog))
        return (
            args.min_lr + (args.lr - args.min_lr) * cos,
            args.min_dec_lr + (args.dec_lr - args.min_dec_lr) * cos,
        )

    best_nll = float("inf")
    best_beam_mrr = -1.0
    history: list[dict[str, Any]] = []
    best_nll_path = os.path.join(args.out_dir, "best_ema_fp16.pt")
    best_beam_path = os.path.join(args.out_dir, "best_beam_ema_fp16.pt")

    m0 = evaluate_v3_val_fold0(ema.ema, vf0, mixed_store.base, corruptor, device, run_beam=(not args.skip_ep0_beam), beam_size=16)
    history.append({"epoch": 0, **{k: round(v, 5) for k, v in m0.items()}})
    best_nll = m0["f0_comp_nll"]
    best_beam_mrr = m0.get("f0_b16_mrr", -1.0)
    print(
        f"[Ep  0 (v1 base)] ens3={m0['f0_ens3_nll']:.4f} s2f={m0['f0_s2f_nll']:.4f} drm={m0['f0_drm_nll']:.4f} "
        f"comp={m0['f0_comp_nll']:.4f} clean={m0['val_clean_nll']:.4f} | "
        f"B16(n=256): t1={m0.get('f0_b16_top1', 0.0)*100:.1f}% t16={m0.get('f0_b16_topK', 0.0)*100:.1f}% MRR={m0.get('f0_b16_mrr', 0.0):.4f}",
        flush=True,
    )

    opt_step = 0
    for epoch in range(1, args.epochs + 1):
        t_ep = time.time()
        model.train()
        batches = mixed_store.build_epoch_schedule(
            steps_per_epoch=args.steps_per_epoch * args.grad_accum,
            batch_size=args.batch_size,
            seed=args.seed + epoch * 1009,
            real_oof_frac=args.real_oof_frac,
            clean_frac=args.clean_frac,
            np_oof_share=args.np_oof_share,
        )

        ep_loss_sum = 0.0
        ep_steps = 0
        optimizer.zero_grad(set_to_none=True)

        for bi, binfo in enumerate(batches):
            if bi % args.grad_accum == 0:
                enc_lr_now, dec_lr_now = get_lrs(opt_step)
                for pg in optimizer.param_groups:
                    pg["lr"] = enc_lr_now if pg["group_type"] == "enc" else dec_lr_now

            p_in, toks, ec, mass, db = mixed_store.fetch_batch(
                binfo, corruptor, device, jitter_mode=args.jitter_mode
            )
            dec_in = toks[:, :-1]
            targets = toks[:, 1:]

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(p_in, ec, mass, db, dec_in)
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=pad_id
                )
            (loss / float(args.grad_accum)).backward()
            ep_loss_sum += float(loss.item())
            ep_steps += 1

            if (bi + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                ema.update(model)
                opt_step += 1

        dt_ep = time.time() - t_ep
        elapsed_min = (time.time() - t_start) / 60.0
        m = evaluate_v3_val_fold0(ema.ema, vf0, mixed_store.base, corruptor, device, run_beam=True, beam_size=16)
        train_loss = ep_loss_sum / max(ep_steps, 1)
        rec = {
            "epoch": epoch,
            "opt_step": opt_step,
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
            f"ens3={m['f0_ens3_nll']:.4f} s2f={m['f0_s2f_nll']:.4f} drm={m['f0_drm_nll']:.4f} "
            f"comp={m['f0_comp_nll']:.4f} clean={m['val_clean_nll']:.4f} | "
            f"B16: t1={m['f0_b16_top1']*100:.1f}% t5={m['f0_b16_top5']*100:.1f}% "
            f"t16={m['f0_b16_topK']*100:.1f}% MRR={m['f0_b16_mrr']:.4f} (EF={m['f0_b16_ef_mols']*100:.1f}%) | "
            f"{dt_ep:.1f}s ({elapsed_min:.1f}m)"
        )
        if m["f0_comp_nll"] < best_nll:
            best_nll = m["f0_comp_nll"]
            sz_mb = save_verified_fp16_checkpoint(
                ema.ema, best_nll_path, model_cfg, mixed_store.base.vocab_meta, rec
            )
            msg += f" *BEST_NLL({sz_mb:.1f}MB)*"
        if m["f0_b16_mrr"] > best_beam_mrr:
            best_beam_mrr = m["f0_b16_mrr"]
            save_verified_fp16_checkpoint(
                ema.ema, best_beam_path, model_cfg, mixed_store.base.vocab_meta, rec
            )
            msg += " *BEST_BEAM*"
        print(msg, flush=True)
        with open(os.path.join(args.out_dir, "history.json"), "w") as f:
            json.dump(history, f, indent=2)

    # Final leak-free selection on FULL val_fold0_np (n=1,000, Beam-16)
    cands_to_check = []
    if os.path.exists(best_nll_path):
        cands_to_check.append(("best_nll", best_nll_path))
    if os.path.exists(best_beam_path):
        cands_to_check.append(("best_beam", best_beam_path))

    if len(cands_to_check) >= 2:
        print("\n[MSNovelist-10226 v3] Final leak-free selection on FULL val_fold0_np (n=1,000, B=16)...", flush=True)
        scores_full = {}
        for tag, pth in cands_to_check:
            ck = torch.load(pth, map_location="cpu", weights_only=True)
            probe = MSNovelist10226(**ck["config"], bit_freqs=bit_freqs).to(device)
            probe.load_state_dict({k: (v.float() if v.dtype == torch.float16 else v) for k, v in ck["state_dict"].items()}, strict=True)
            mf = evaluate_v3_val_fold0(probe, vf0, mixed_store.base, corruptor, device, run_beam=True, beam_size=16, beam_full_n=True)
            scores_full[tag] = mf
            print(
                f"  [{tag:9s} ep={ck['metrics']['epoch']:2d}] ens3={mf['f0_ens3_nll']:.4f} comp={mf['f0_comp_nll']:.4f} | "
                f"FULL n=1000 B16: top1={mf['f0_b16_top1']*100:.2f}% top5={mf['f0_b16_top5']*100:.2f}% "
                f"top16={mf['f0_b16_topK']*100:.2f}% MRR={mf['f0_b16_mrr']:.4f} EF={mf['f0_b16_ef_mols']*100:.1f}%",
                flush=True,
            )
            del probe
        winner_tag, winner_path = max(
            cands_to_check,
            key=lambda tp: (scores_full[tp[0]]["f0_b16_mrr"], -scores_full[tp[0]]["f0_comp_nll"]),
        )
        if winner_path != best_nll_path:
            os.replace(winner_path, best_nll_path)
        for tag, pth in cands_to_check:
            if pth != best_nll_path and os.path.exists(pth):
                os.remove(pth)
        print(f"[MSNovelist-10226 v3] Selected winner on FULL val_fold0_np: {winner_tag} -> {best_nll_path}", flush=True)

    ck_fin = torch.load(best_nll_path, map_location="cpu", weights_only=True)
    probe_fin = MSNovelist10226(**ck_fin["config"])
    probe_fin.load_state_dict({k: (v.float() if v.dtype == torch.float16 else v) for k, v in ck_fin["state_dict"].items()}, strict=True)
    n_bad = sum(int((~torch.isfinite(v)).sum().item()) for v in ck_fin["state_dict"].values() if v.dtype.is_floating_point)
    assert n_bad == 0
    sz = os.path.getsize(best_nll_path) / 1e6
    print(
        f"[MSNovelist-10226 v3] VERIFIED FINAL CKPT: {best_nll_path} ({sz:.2f} MB FP16, "
        f"weights_only=True, strict=True, 0 NaN/Inf, epoch={ck_fin['metrics']['epoch']})",
        flush=True,
    )


if __name__ == "__main__":
    main()
