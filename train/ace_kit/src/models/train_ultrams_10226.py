#!/usr/bin/env python3
"""UltraMS-10226: 203M-Param Dual-Polarity Foundation Model -> Calibrated 10,226-bit Bernoulli Logits.

Companion to Spec2FP-10226 for single-pass b @ z_ens retrieval across 154M PubChem + VT0 molecules.

Key properties:
  1. Pure-PyTorch 203.30M-param UltraMSBackbone (Apache-2.0, pretrained on 160.6M experimental MS/MS
     spectra incl. 10.8M negative-mode, 100% NIST-free, zero `ultrams`/`transformers` runtime dep).
  2. Multi-spectrum all-polarity Set-Attention aggregator + host-confirmed -0.00054858 Da electron-mass
     fix on positive Enveda timsTOF spectra.
  3. Calibrated 10,226-bit Fingerprint Head aligned bit-for-bit to `fp_bits.npy` (PubChem 105.9M +
     VT0 47.7M + v2-pool 711K), trained with PURE unweighted Bernoulli BCE (`pos_weight=1.0`, zero
     bit-weight distortion) so raw logits z = log(p/(1-p)) are exact Bernoulli log-likelihood weights
     for b @ z scoring.
  4. Auxiliary single-spectrum pure BCE (0.20) + DDP AllGather symmetric InfoNCE contrastive branch
     (0.06) using MolEncoder10226 (10,226-bit FP + exact mass + formula -> 512-d L2 embedding).
  5. Strict 0-leakage fold splitting (`--val-fold 0, 1, 2`):
     - Fold 0: excludes fold == 0 AND val_enveda_np (`n_enveda_np_in_train = 0`), supports warm-start
       from `ultrams_fp_pro/fold0/best_ema_fp16.pt` (transferring backbone + aggregator, re-init FP
       head + MolEncoder10226).
     - Fold 1 & 2: excludes fold == k (`0` canon_ik14 overlap asserted), includes enveda-np-examples
       (fold == 0), initialized cleanly from pretrained `unsupervised/model.pt` (`0` fold leakage).
  6. Comprehensive evaluation of `b @ z`, `COS`, and `FUSED` across ±10 ppm, SameForm-All, and
     StrictIso (>=2), with MRR@25 + Hit@1/5/25/50/100 and polarity mode breakdowns (`pos_only`,
     `neg_only`, `dual_mode`).
  7. Disk-safe verified FP16 checkpoint export (`best_ema_fp16.pt`, ~448 MB, `weights_only=True`,
     `strict=True`, `0` NaN/Inf, fp32 codebook `centers`/`alpha`/`logit_scale` preserved) with
     automatic removal of redundant fp32 checkpoints.
"""

from __future__ import annotations

import argparse
import datetime
import gc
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
from torch.utils.data import DataLoader

sys.path.insert(0, "/workspace/casmi26/src")
sys.path.insert(0, "/workspace/casmi26/src/models")

from fp_10226_spec import (
    FP_PACKED_BYTES,
    FP_SELECTED_BITS,
    unpack_fp_10226,
    unpack_fp_10226_torch,
)
from train_spec2fp_pro import (
    BENCH_DIR,
    CATALOG_PATH,
    ENVEDA180_LIB_ID,
    FORMULA_DIM,
    MAX_PEAKS,
    NP_VAL_LIB_IDS,
    PACKED_DIR,
    SEED,
    VAL_BENCHMARKS,
    VAL_CANDS_PATH,
    AttentionPool,
    ExactMassFourierEncoder,
    MassClusteredBagIterableDataset,
    ModelEMA,
    PackedDataStore,
    RMSNorm,
    TransformerBlock,
    _collate_passthrough,
    _select_foldk_split,
    _zscore_np,
    build_adduct_tables,
    featurize_formulas,
    load_eval_split_tensors,
    symmetric_infonce_loss,
)
from train_ultrams_fp import (
    DEFAULT_ULTRAMS_CKPT,
    UltraMSBackbone,
    _split_param_groups,
    make_fp16_state_dict,
)

FP10226_MOL_PATH = os.path.join(PACKED_DIR, "fp10226_packed.npy")
FP10226_BITFREQ_PATH = os.path.join(PACKED_DIR, "mol_bit_freqs_10226.npy")
FP10226_CAND_PATH = os.path.join(BENCH_DIR, "cand_fp10226_packed.npy")


# ==============================================================================
# Read-Only 10,226-bit Data Store & GPU Unpacker
# ==============================================================================
class PackedDataStore10226(PackedDataStore):
    """Read-only PackedDataStore using precomputed 10,226-bit packed fingerprints."""

    def __init__(self, packed_dir: str = PACKED_DIR, val_fold: int = 0) -> None:
        super().__init__(packed_dir=packed_dir, val_fold=val_fold)

        if not os.path.exists(FP10226_MOL_PATH):
            raise FileNotFoundError(f"Missing precomputed {FP10226_MOL_PATH}")
        self.mol_fp_packed = np.load(FP10226_MOL_PATH, mmap_mode="r")
        assert self.mol_fp_packed.shape == (self.n_total_mols, FP_PACKED_BYTES), (
            f"Unexpected fp10226_packed shape {self.mol_fp_packed.shape} vs "
            f"({self.n_total_mols}, {FP_PACKED_BYTES})"
        )

        if val_fold == 0 and os.path.exists(FP10226_BITFREQ_PATH):
            self.mol_bit_freqs = np.load(FP10226_BITFREQ_PATH).astype(np.float32)
        else:
            # Compute fold-safe bit frequencies strictly on self.train_mols (0 leakage even in bias init!)
            bit_counts = np.zeros(FP_SELECTED_BITS, dtype=np.int64)
            tr = self.train_mols
            bs = 16384
            for i0 in range(0, len(tr), bs):
                chunk = unpack_fp_10226(self.mol_fp_packed[tr[i0 : i0 + bs]], dtype=np.uint8)
                bit_counts += chunk.sum(axis=0, dtype=np.int64)
            self.mol_bit_freqs = (bit_counts / float(max(len(tr), 1))).astype(np.float32)

        assert self.mol_bit_freqs.shape == (FP_SELECTED_BITS,)


class GPUFP10226Unpacker(nn.Module):
    """Unpack (B, 1279) uint8 big-endian packed FPs -> (B, 10226) float32 on GPU."""

    def __init__(self) -> None:
        super().__init__()
        shifts = torch.tensor([7, 6, 5, 4, 3, 2, 1, 0], dtype=torch.uint8)
        self.register_buffer("shifts", shifts, persistent=False)

    def forward(self, packed: torch.Tensor) -> torch.Tensor:
        bits = ((packed.unsqueeze(-1) >> self.shifts) & 1).reshape(packed.shape[0], -1)
        return bits[:, :FP_SELECTED_BITS].float()


# ==============================================================================
# MolEncoder10226 & Full UltraMS-10226 Model
# ==============================================================================
class MolEncoder10226(nn.Module):
    """Molecule encoder mapping (10,226-bit FP + exact_mass + formula) -> L2-normalized 512-d."""

    def __init__(self, d_hidden: int = 512, d_out: int = 512, dropout: float = 0.10) -> None:
        super().__init__()
        self.mass_enc = ExactMassFourierEncoder()
        in_dim = FP_SELECTED_BITS + self.mass_enc.out_dim + 2 + FORMULA_DIM  # 10226 + 82 + 2 + 27 = 10337
        self.in_proj = nn.Linear(in_dim, d_hidden)
        self.in_norm = RMSNorm(d_hidden)
        self.drop = nn.Dropout(dropout)
        self.res_norm = RMSNorm(d_hidden)
        self.res_fc1 = nn.Linear(d_hidden, d_hidden)
        self.res_fc2 = nn.Linear(d_hidden, d_hidden)
        self.out_norm = RMSNorm(d_hidden)
        self.out_fc1 = nn.Linear(d_hidden, d_out)
        self.out_fc2 = nn.Linear(d_out, d_out)

    def forward(
        self,
        fp_bits: torch.Tensor,
        exact_mass: torch.Tensor,
        formula_feat: torch.Tensor,
    ) -> torch.Tensor:
        mass_f = self.mass_enc(exact_mass)
        mass_s = torch.stack(
            [exact_mass.float() / 1000.0, (exact_mass.float() - torch.round(exact_mass.float())) * 2.0],
            dim=-1,
        )
        x = torch.cat([fp_bits, mass_f, mass_s, formula_feat], dim=-1)
        h = self.drop(F.silu(self.in_norm(self.in_proj(x))))
        r = self.res_fc2(self.drop(F.silu(self.res_fc1(self.res_norm(h)))))
        h = h + self.drop(r)
        z = self.out_fc2(F.silu(self.out_fc1(self.out_norm(h))))
        return F.normalize(z.float(), dim=-1)


class UltraMS10226(nn.Module):
    """203M-param UltraMS Backbone + Multi-Spectrum All-Polarity 10,226-bit Bernoulli & Contrastive Model."""

    def __init__(
        self,
        adduct_vocab_size: int = 47,
        adduct_mult: np.ndarray | None = None,
        adduct_off: np.ndarray | None = None,
        adduct_chg: np.ndarray | None = None,
        d_head: int = 512,
        n_mol_heads: int = 8,
        d_mol_ff: int = 1024,
        n_mol_layers: int = 2,
        mol_enc_hidden: int = 512,
        max_peaks: int = 100,
        dropout: float = 0.05,
        backbone_dropout: float = 0.10,
        init_bit_freqs: np.ndarray | None = None,
        use_grad_checkpoint: bool = True,
        eval_spec_chunk: int = 256,
        mask_domain_shortcuts: bool = True,
    ) -> None:
        super().__init__()
        self.d_head = d_head
        self.d_backbone = 1024
        self.max_peaks = max_peaks
        self.adduct_vocab_size = adduct_vocab_size
        self.eval_spec_chunk = eval_spec_chunk
        self.mask_domain_shortcuts = mask_domain_shortcuts
        self.fp_dim = FP_SELECTED_BITS

        # Pretrained UltraMS-Unsupervised 203.30M-param backbone
        self.backbone = UltraMSBackbone(
            dropout=backbone_dropout,
            use_grad_checkpoint=use_grad_checkpoint,
        )

        # Adduct mass physics buffers for implied neutral mass
        if adduct_mult is None:
            adduct_mult = np.ones(adduct_vocab_size, dtype=np.float32)
            adduct_off = np.zeros(adduct_vocab_size, dtype=np.float32)
            adduct_chg = np.ones(adduct_vocab_size, dtype=np.float32)
        self.register_buffer("adduct_mult", torch.tensor(adduct_mult, dtype=torch.float32))
        self.register_buffer("adduct_off", torch.tensor(adduct_off, dtype=torch.float32))
        self.register_buffer("adduct_chg", torch.tensor(adduct_chg, dtype=torch.float32))

        self.mass_fourier = ExactMassFourierEncoder()
        self.adduct_emb = nn.Embedding(adduct_vocab_size + 1, 64)
        self.polarity_emb = nn.Embedding(2, 32)
        self.inst_emb = nn.Embedding(5, 32)

        meta_dim = 64 + 32 + 32 + 11  # 139
        self.meta_mass_dim = meta_dim + self.mass_fourier.out_dim * 2  # 139 + 164 = 303

        # Zero-initialized Layer-0 adduct/polarity/CE injection into UltraMS CLS & precursor tokens
        self.meta_to_backbone = nn.Linear(meta_dim, self.d_backbone, bias=False)

        # Stage A output fusion: [h_cls (1024) | h_prec (1024) | AttnPool peak_toks (1024) | meta+mass (303)] -> 512
        self.spec_pool = AttentionPool(self.d_backbone)
        self.spec_fusion = nn.Sequential(
            nn.Linear(3 * self.d_backbone + self.meta_mass_dim, d_head),
            RMSNorm(d_head),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_head, d_head),
            RMSNorm(d_head),
        )

        # Stage B: Multi-Spectrum Molecule Aggregator
        self.mol_cls_token = nn.Parameter(torch.randn(1, 1, d_head) * 0.02)
        self.bag_meta_proj = nn.Linear(meta_dim, d_head)
        self.mol_blocks = nn.ModuleList(
            [TransformerBlock(d_head, n_mol_heads, d_mol_ff, dropout=dropout) for _ in range(n_mol_layers)]
        )
        self.mol_norm = RMSNorm(d_head)
        self.mol_pool = AttentionPool(d_head)
        self.mol_out_proj = nn.Sequential(
            nn.Linear(2 * d_head, d_head),
            RMSNorm(d_head),
            nn.SiLU(),
            nn.Linear(d_head, d_head),
            RMSNorm(d_head),
        )

        # Head 1: Calibrated 10,226-bit Bernoulli Logit Head (exact PubChem/VT0/v2-pool alignment)
        self.fp_head = nn.Linear(d_head, FP_SELECTED_BITS)
        if init_bit_freqs is not None:
            p = np.clip(init_bit_freqs.astype(np.float64), 1e-4, 1.0 - 1e-4)
            prior_logits = np.log(p / (1.0 - p))
            with torch.no_grad():
                self.fp_head.bias.copy_(torch.tensor(prior_logits, dtype=torch.float32))

        # Head 2: Molecule-Spectrum Contrastive Projection (512-d)
        self.spec_contrast_proj = nn.Sequential(
            nn.Linear(d_head, d_head),
            nn.SiLU(),
            nn.Linear(d_head, d_head),
        )
        self.mol_encoder = MolEncoder10226(d_hidden=mol_enc_hidden, d_out=d_head, dropout=0.10)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07), dtype=torch.float32))

        self._init_head_weights()

    def _init_head_weights(self) -> None:
        for name, m in self.named_modules():
            if name == "backbone" or name.startswith("backbone."):
                continue
            if name == "meta_to_backbone":
                nn.init.zeros_(m.weight)
                continue
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None and name != "fp_head":
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.trunc_normal_(m.weight, std=0.02)

    def load_warm_start(self, ckpt_path: str) -> tuple[int, list[str]]:
        """Transfer backbone + multi-spectrum aggregator from UltraMS-FP-Pro checkpoint (strict=False).

        Explicitly skips `fp_head.*`, `mol_encoder.*`, `spec_contrast_proj.*`, and `logit_scale`
        so the 10,226-bit FP head (with prior bias) and 10,226-bit MolEncoder start cleanly.
        """
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        src_sd = payload["state_dict"] if isinstance(payload, dict) and "state_dict" in payload else payload
        dst_sd = self.state_dict()

        skip_prefixes = ("fp_head.", "mol_encoder.", "spec_contrast_proj.")
        skip_exact = {"logit_scale"}

        load_sd: dict[str, torch.Tensor] = {}
        skipped: list[str] = []
        for k, v in src_sd.items():
            if k in skip_exact or k.startswith(skip_prefixes):
                skipped.append(k)
                continue
            if k in dst_sd and dst_sd[k].shape == v.shape:
                load_sd[k] = v.to(dtype=dst_sd[k].dtype)
            else:
                skipped.append(k)

        res = self.load_state_dict(load_sd, strict=False)
        # Ensure zero unexpected keys and every missing key is strictly in our re-init set
        assert len(res.unexpected_keys) == 0, f"Unexpected keys in warm-start: {res.unexpected_keys}"
        for mk in res.missing_keys:
            assert mk in skip_exact or mk.startswith(skip_prefixes), (
                f"Unexpected missing key in warm-start: {mk}"
            )
        return len(load_sd), list(res.missing_keys)

    def set_backbone_frozen(self, frozen: bool) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = not frozen
        for p in self.meta_to_backbone.parameters():
            p.requires_grad = not frozen
        if frozen:
            self.backbone.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if mode and not any(p.requires_grad for p in self.backbone.parameters()):
            self.backbone.eval()
        return self

    def _prepare_ultrams_tokens(
        self,
        peak_mz: torch.Tensor,
        peak_int: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        N, L = peak_mz.shape
        pmz = peak_mz.float()
        pint = peak_int.float().clamp(min=0.0)
        valid = (pmz > 0.0) & (pint > 0.0)

        k = min(self.max_peaks, L)
        if L > k:
            score = pint.masked_fill(~valid, -1.0)
            _, top_idx = torch.topk(score, k=k, dim=-1, largest=True, sorted=False)
            pmz = torch.gather(pmz, 1, top_idx)
            pint = torch.gather(pint, 1, top_idx)
            valid = torch.gather(valid, 1, top_idx)

        max_valid = int(valid.sum(dim=-1).max().item()) if N > 0 else 1
        max_valid = max(1, min(k, max_valid))

        sort_key = torch.where(valid, pmz, torch.full_like(pmz, 1e9))
        order = torch.argsort(sort_key, dim=-1)[:, :max_valid]
        pmz = torch.gather(pmz, 1, order)
        pint = torch.gather(pint, 1, order)
        valid = torch.gather(valid, 1, order)

        pmz = torch.where(valid, pmz, torch.zeros_like(pmz))
        pint = torch.where(valid, pint, torch.zeros_like(pint))

        mx = pint.max(dim=-1, keepdim=True).values.clamp(min=1e-6)
        pint = torch.where(valid, (pint / mx).clamp(0.0, 1.0), torch.zeros_like(pint))

        spec = torch.stack([pmz, pint], dim=-1)
        return spec, valid

    def _encode_spectra_chunk(
        self,
        peak_mz: torch.Tensor,
        peak_int: torch.Tensor,
        n_peaks: torch.Tensor,
        precursor_mz: torch.Tensor,
        adduct_id: torch.Tensor,
        polarity: torch.Tensor,
        ce_ev: torch.Tensor,
        ce_is_merged: torch.Tensor,
        ce_min: torch.Tensor,
        ce_max: torch.Tensor,
        inst_id: torch.Tensor,
        base_peak_log: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        aid_clamped = adduct_id.long().clamp(0, self.adduct_vocab_size - 1)
        a_mult = self.adduct_mult[aid_clamped]
        a_off = self.adduct_off[aid_clamped]
        a_chg = self.adduct_chg[aid_clamped]
        implied_mass = ((precursor_mz.float() * a_chg - a_off) / a_mult).clamp(min=10.0, max=3000.0)

        add_e = self.adduct_emb(aid_clamped)
        pol_e = self.polarity_emb(polarity.long().clamp(0, 1))
        # Red-Team Audit Fix #2: hard-mask inst_id=0 and base_peak_log=-1.0 to eliminate timsTOF/enveda-180 shortcut
        if self.mask_domain_shortcuts:
            inst_idx = torch.zeros_like(inst_id, dtype=torch.long)
            bpi_f = torch.full_like(base_peak_log.float(), -1.0)
        else:
            inst_idx = inst_id.long().clamp(0, 4)
            bpi_f = base_peak_log.float()
        inst_e = self.inst_emb(inst_idx)

        ce_f = ce_ev.float()
        ce_miss = (ce_f < 0.0).float()
        ce_norm = torch.where(ce_f >= 0.0, ce_f.clamp(0.0, 150.0) / 100.0, torch.zeros_like(ce_f))
        cemin_f = ce_min.float()
        cemin_norm = torch.where(cemin_f >= 0.0, cemin_f.clamp(0.0, 150.0) / 100.0, torch.zeros_like(cemin_f))
        cemax_f = ce_max.float()
        cemax_norm = torch.where(cemax_f >= 0.0, cemax_f.clamp(0.0, 150.0) / 100.0, torch.zeros_like(cemax_f))

        bpi_miss = (bpi_f < 0.0).float()
        bpi_norm = torch.where(bpi_f >= 0.0, bpi_f.clamp(0.0, 25.0) / 20.0, torch.zeros_like(bpi_f))
        npk_norm = torch.log1p(n_peaks.float()) / math.log(MAX_PEAKS + 1.0)

        meta_scalars = torch.stack(
            [
                ce_miss,
                ce_norm,
                cemin_norm,
                cemax_norm,
                ce_is_merged.float(),
                bpi_miss,
                bpi_norm,
                npk_norm,
                precursor_mz.float() / 1000.0,
                implied_mass / 1000.0,
                (implied_mass - torch.round(implied_mass)) * 2.0,
            ],
            dim=-1,
        )
        meta_vec = torch.cat([add_e, pol_e, inst_e, meta_scalars], dim=-1)  # (N, 139)

        spec_toks, peak_valid = self._prepare_ultrams_tokens(peak_mz, peak_int)
        prec_clamped = precursor_mz.float().clamp(min=1.0)

        bb_frozen = not any(p.requires_grad for p in self.backbone.parameters())
        if bb_frozen:
            with torch.no_grad():
                meta_bias = self.meta_to_backbone(meta_vec)
                h_seq = self.backbone(spec_toks, peak_valid, prec_clamped, meta_bias=meta_bias)
        else:
            meta_bias = self.meta_to_backbone(meta_vec)
            h_seq = self.backbone(spec_toks, peak_valid, prec_clamped, meta_bias=meta_bias)

        h_cls = h_seq[:, 0, :]
        h_prec = h_seq[:, 1, :]
        h_pool = self.spec_pool(h_seq[:, 2:, :], peak_valid)

        prec_f = self.mass_fourier(prec_clamped)
        impm_f = self.mass_fourier(implied_mass)

        fused_in = torch.cat(
            [
                h_cls,
                h_prec,
                h_pool,
                prec_f.to(h_cls.dtype),
                impm_f.to(h_cls.dtype),
                meta_vec.to(h_cls.dtype),
            ],
            dim=-1,
        )
        z_s = self.spec_fusion(fused_in)
        return z_s, meta_vec

    def encode_spectra(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        N = int(batch["peak_mz"].shape[0])
        if (not self.training) and N > self.eval_spec_chunk:
            z_chunks, m_chunks = [], []
            for i0 in range(0, N, self.eval_spec_chunk):
                i1 = min(N, i0 + self.eval_spec_chunk)
                zc, mc = self._encode_spectra_chunk(
                    peak_mz=batch["peak_mz"][i0:i1],
                    peak_int=batch["peak_int"][i0:i1],
                    n_peaks=batch["n_peaks"][i0:i1],
                    precursor_mz=batch["precursor_mz"][i0:i1],
                    adduct_id=batch["adduct_id"][i0:i1],
                    polarity=batch["polarity"][i0:i1],
                    ce_ev=batch["ce_ev"][i0:i1],
                    ce_is_merged=batch["ce_is_merged"][i0:i1],
                    ce_min=batch["ce_min"][i0:i1],
                    ce_max=batch["ce_max"][i0:i1],
                    inst_id=batch["inst_id"][i0:i1],
                    base_peak_log=batch["base_peak_log"][i0:i1],
                )
                z_chunks.append(zc)
                m_chunks.append(mc)
            return torch.cat(z_chunks, dim=0), torch.cat(m_chunks, dim=0)

        return self._encode_spectra_chunk(
            peak_mz=batch["peak_mz"],
            peak_int=batch["peak_int"],
            n_peaks=batch["n_peaks"],
            precursor_mz=batch["precursor_mz"],
            adduct_id=batch["adduct_id"],
            polarity=batch["polarity"],
            ce_ev=batch["ce_ev"],
            ce_is_merged=batch["ce_is_merged"],
            ce_min=batch["ce_min"],
            ce_max=batch["ce_max"],
            inst_id=batch["inst_id"],
            base_peak_log=batch["base_peak_log"],
        )

    def aggregate_molecule(
        self,
        z_s: torch.Tensor,
        meta_vec: torch.Tensor,
        bag_mol_idx: torch.Tensor,
        bag_slot_idx: torch.Tensor,
        n_mols: int,
        max_bag: int,
    ) -> torch.Tensor:
        device = z_s.device
        D = z_s.shape[-1]

        spec_tok = z_s + self.bag_meta_proj(meta_vec.to(z_s.dtype))
        bag_x = torch.zeros((n_mols, max_bag, D), dtype=spec_tok.dtype, device=device)
        bag_valid = torch.zeros((n_mols, max_bag), dtype=torch.bool, device=device)

        bag_x[bag_mol_idx, bag_slot_idx] = spec_tok
        bag_valid[bag_mol_idx, bag_slot_idx] = True

        mol_cls = self.mol_cls_token.expand(n_mols, 1, D).to(bag_x.dtype)
        x = torch.cat([mol_cls, bag_x], dim=1)

        cls_valid = torch.ones((n_mols, 1), dtype=torch.bool, device=device)
        full_valid = torch.cat([cls_valid, bag_valid], dim=1)
        attn_bias = torch.zeros((n_mols, 1, 1, 1 + max_bag), dtype=x.dtype, device=device)
        attn_bias.masked_fill_(~full_valid.unsqueeze(1).unsqueeze(2), -1e4)

        for blk in self.mol_blocks:
            x = blk(x, attn_mask=attn_bias)

        x = self.mol_norm(x)
        cls_out = x[:, 0, :]
        pool_out = self.mol_pool(x[:, 1:, :], bag_valid)
        return self.mol_out_proj(torch.cat([cls_out, pool_out], dim=-1))

    def forward_spectra_to_mol(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z_s, meta_vec = self.encode_spectra(batch)
        h_mol = self.aggregate_molecule(
            z_s=z_s,
            meta_vec=meta_vec,
            bag_mol_idx=batch["bag_mol_idx"],
            bag_slot_idx=batch["bag_slot_idx"],
            n_mols=int(batch["n_mols"]),
            max_bag=int(batch["max_bag"]),
        )
        mol_fp_logits = self.fp_head(h_mol)
        spec_fp_logits = self.fp_head(z_s)
        q_spec = F.normalize(self.spec_contrast_proj(h_mol).float(), dim=-1)
        return mol_fp_logits, q_spec, spec_fp_logits

    def encode_molecules(
        self,
        fp_bits: torch.Tensor,
        exact_mass: torch.Tensor,
        formula_feat: torch.Tensor,
    ) -> torch.Tensor:
        return self.mol_encoder(fp_bits, exact_mass, formula_feat)

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        fp_bits: torch.Tensor,
        mol_exact_mass: torch.Tensor,
        mol_formula_feat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mol_fp_logits, q_spec, spec_fp_logits = self.forward_spectra_to_mol(batch)
        m_mol = self.encode_molecules(fp_bits, mol_exact_mass, mol_formula_feat)
        scale = self.logit_scale.exp().clamp(max=100.0)
        return mol_fp_logits, q_spec, spec_fp_logits, m_mol, scale


# ==============================================================================
# Fast Read-Only 10,226-bit Validation Suite (Fold 0 & Fold k)
# ==============================================================================
def build_fold0_cand_cache_10226() -> dict[str, Any]:
    """Build in-memory read-only 10,226-bit candidate cache for Fold 0 val_candidates.parquet."""
    t0 = time.time()
    cand_fp_mmap = np.load(FP10226_CAND_PATH, mmap_mode="r")
    vc = pl.read_parquet(
        VAL_CANDS_PATH,
        columns=["cand_idx", "canon_ik14", "exact_mass", "canon_formula"],
    ).unique(subset=["cand_idx"], keep="first").sort("cand_idx")

    u_cidx = vc["cand_idx"].to_numpy().astype(np.int64)
    u_iks = vc["canon_ik14"].to_list()
    u_masses = vc["exact_mass"].to_numpy().astype(np.float32)
    u_forms = vc["canon_formula"].to_list()

    fp_packed = np.ascontiguousarray(cand_fp_mmap[u_cidx])
    formula_feat = featurize_formulas(u_forms)
    cidx_to_row = {int(c): i for i, c in enumerate(u_cidx.tolist())}
    print(
        f"[eval-10226] Fold-0 candidate cache ready: {len(u_cidx):,} unique cands "
        f"(read-only slice of cand_fp10226_packed.npy) in {time.time() - t0:.2f}s",
        flush=True,
    )
    return {
        "cand_idx": u_cidx,
        "canon_ik14": u_iks,
        "cidx_to_row": cidx_to_row,
        "fp_packed": fp_packed,
        "exact_mass": u_masses,
        "formula_feat": formula_feat,
    }


def build_foldk_val_suite_10226(
    store: PackedDataStore10226,
    val_fold: int,
    device: torch.device,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Build 100% leak-free Fold-k val_fold{k}_np + val_fold{k}_timstof splits using read-only cand_fp10226_packed.npy.

    Uses the exact same RNG seed (`SEED + val_fold * 777`) and quotas as `build_foldk_val_suite` so
    Fold 1 & Fold 2 OOF molecules and ±10 ppm candidate sets align 100% with Spec2FP/DreaMS!
    """
    t0 = time.time()
    rng = np.random.default_rng(SEED + val_fold * 777)

    np_name = f"val_fold{val_fold}_np"
    tt_name = f"val_fold{val_fold}_timstof"

    np_split = _select_foldk_split(
        store=store,
        val_fold=val_fold,
        allowed_lib_ids=NP_VAL_LIB_IDS,
        mode_quotas={"pos_only": 550, "dual_mode": 350, "neg_only": 100},
        min_specs=1,
        max_specs=16,
        prefix=f"f{val_fold}np",
        exclude_mol_idxs=set(),
        rng=rng,
        device=device,
    )
    tt_split = _select_foldk_split(
        store=store,
        val_fold=val_fold,
        allowed_lib_ids={ENVEDA180_LIB_ID},
        mode_quotas={"dual_mode": 220, "pos_only": 180, "neg_only": 100},
        min_specs=2,
        max_specs=16,
        prefix=f"f{val_fold}tt",
        exclude_mol_idxs=set(np_split["mol_idxs"].tolist()),
        rng=rng,
        device=device,
    )

    train_ik_set = {store.mol_canon_ik14[i] for i in store.train_mols.tolist()}
    for bname, sp in [(np_name, np_split), (tt_name, tt_split)]:
        val_iks = {store.mol_canon_ik14[i] for i in sp["mol_idxs"].tolist()}
        leak = len(val_iks & train_ik_set)
        assert leak == 0, f"CRITICAL LEAKAGE in {bname}: {leak} molecules overlap with train_mols!"

    cat = pl.read_parquet(
        CATALOG_PATH,
        columns=["cand_idx", "canon_ik14", "exact_mass", "canon_formula"],
    )
    cat_masses = cat["exact_mass"].to_numpy()
    cat_ik14 = cat["canon_ik14"].to_list()
    cat_form = cat["canon_formula"].to_list()
    assert np.array_equal(cat["cand_idx"].to_numpy(), np.arange(len(cat)))

    unique_cidx_set: set[int] = set()
    splits_out: dict[str, dict[str, Any]] = {}

    for bname, sp in [(np_name, np_split), (tt_name, tt_split)]:
        rows_mid: list[str] = []
        rows_cidx: list[int] = []
        rows_ik: list[str] = []
        rows_sf: list[bool] = []
        rows_true: list[bool] = []
        cand_counts: list[int] = []
        sf_counts: list[int] = []

        for mid, m_idx in zip(sp["mol_ids"], sp["mol_idxs"].tolist()):
            true_ik = store.mol_canon_ik14[m_idx]
            true_m = float(store.mol_exact_mass[m_idx])
            true_f = store.mol_canon_formula[m_idx]
            lo_m = true_m * (1.0 - 10.0 * 1e-6)
            hi_m = true_m * (1.0 + 10.0 * 1e-6)
            i0 = int(np.searchsorted(cat_masses, lo_m, side="left"))
            i1 = int(np.searchsorted(cat_masses, hi_m, side="right"))
            cand_counts.append(i1 - i0)
            n_sf = 0
            for ci in range(i0, i1):
                unique_cidx_set.add(ci)
                ik = cat_ik14[ci]
                sf = cat_form[ci] == true_f
                if sf:
                    n_sf += 1
                rows_mid.append(mid)
                rows_cidx.append(ci)
                rows_ik.append(ik)
                rows_sf.append(sf)
                rows_true.append(ik == true_ik)
            sf_counts.append(n_sf)

        vc_df = pl.DataFrame(
            {
                "molecule_id": pl.Series(rows_mid, dtype=pl.String),
                "cand_idx": pl.Series(rows_cidx, dtype=pl.Int32),
                "canon_ik14": pl.Series(rows_ik, dtype=pl.String),
                "same_formula": pl.Series(rows_sf, dtype=pl.Boolean),
                "is_true": pl.Series(rows_true, dtype=pl.Boolean),
            }
        )
        sp["by_mol"] = vc_df.partition_by("molecule_id", as_dict=True, maintain_order=True)
        splits_out[bname] = sp
        print(
            f"[fold{val_fold}-val] {bname:18s}: n={len(sp['mol_ids'])} mols (leak=0) | "
            f"±10ppm cands mean={np.mean(cand_counts):.1f} med={np.median(cand_counts):.0f} | "
            f"same-formula mean={np.mean(sf_counts):.1f} med={np.median(sf_counts):.0f} "
            f"(n_iso>=2={sum(1 for c in sf_counts if c >= 2)})",
            flush=True,
        )

    cand_fp_mmap = np.load(FP10226_CAND_PATH, mmap_mode="r")
    u_cidx = np.array(sorted(unique_cidx_set), dtype=np.int64)
    u_iks = [cat_ik14[i] for i in u_cidx.tolist()]
    u_masses = np.array([cat_masses[i] for i in u_cidx.tolist()], dtype=np.float32)
    u_forms = [cat_form[i] for i in u_cidx.tolist()]

    val_cache = {
        "cand_idx": u_cidx,
        "canon_ik14": u_iks,
        "cidx_to_row": {int(c): i for i, c in enumerate(u_cidx.tolist())},
        "fp_packed": np.ascontiguousarray(cand_fp_mmap[u_cidx]),
        "exact_mass": u_masses,
        "formula_feat": featurize_formulas(u_forms),
    }
    print(
        f"[fold{val_fold}-val] Built 10,226-bit candidate cache ({len(u_cidx):,} unique cands) in {time.time() - t0:.2f}s",
        flush=True,
    )
    return splits_out, val_cache


def _compute_pool_metrics_10226(
    by_mol: dict[Any, pl.DataFrame],
    mol_ids: list[str],
    modes_by_mol: dict[str, str],
    scores_map: dict[str, np.ndarray],
    same_formula_only: bool = False,
    min_cands: int = 1,
    max_rank: int = 25,
) -> dict[str, Any]:
    """Compute exact MRR@25 + Hit@1/5/25/50/100 + polarity mode breakdown."""
    rrs: list[float] = []
    h1s: list[float] = []
    h5s: list[float] = []
    h25s: list[float] = []
    h50s: list[float] = []
    h100s: list[float] = []
    cands_n: list[int] = []
    by_mode: dict[str, list[tuple[float, float, float, float, float, float]]] = {}

    for mid in mol_ids:
        mdf = by_mol.get((mid,))
        sc = scores_map.get(mid)
        if mdf is None or sc is None or len(mdf) == 0:
            continue
        if same_formula_only:
            mask = mdf["same_formula"].to_numpy().astype(bool)
            if int(mask.sum()) < min_cands:
                continue
            is_true = mdf["is_true"].to_numpy().astype(bool)[mask]
            sc_use = np.asarray(sc, dtype=np.float64)[mask]
        else:
            if len(mdf) < min_cands:
                continue
            is_true = mdf["is_true"].to_numpy().astype(bool)
            sc_use = np.asarray(sc, dtype=np.float64)

        if not np.any(is_true):
            rr = h1 = h5 = h25 = h50 = h100 = 0.0
        else:
            sc_use = np.where(np.isfinite(sc_use), sc_use, -1e30)
            true_idx = int(np.where(is_true)[0][0])
            true_sc = sc_use[true_idx]
            rank = 1 + int(np.sum(sc_use > true_sc)) + int(np.sum((sc_use == true_sc) & (~is_true)))
            rr = 1.0 / rank if rank <= max_rank else 0.0
            h1 = 1.0 if rank == 1 else 0.0
            h5 = 1.0 if rank <= 5 else 0.0
            h25 = 1.0 if rank <= 25 else 0.0
            h50 = 1.0 if rank <= 50 else 0.0
            h100 = 1.0 if rank <= 100 else 0.0

        rrs.append(rr)
        h1s.append(h1)
        h5s.append(h5)
        h25s.append(h25)
        h50s.append(h50)
        h100s.append(h100)
        cands_n.append(len(sc_use))
        m_lbl = modes_by_mol.get(mid, "unknown")
        by_mode.setdefault(m_lbl, []).append((rr, h1, h5, h25, h50, h100))

    modes_out = {
        m: {
            "n": len(by_mode[m]),
            "mrr25": round(float(np.mean([x[0] for x in by_mode[m]])), 4),
            "hit1": round(float(np.mean([x[1] for x in by_mode[m]])), 4),
            "hit5": round(float(np.mean([x[2] for x in by_mode[m]])), 4),
            "hit25": round(float(np.mean([x[3] for x in by_mode[m]])), 4),
            "hit50": round(float(np.mean([x[4] for x in by_mode[m]])), 4),
            "hit100": round(float(np.mean([x[5] for x in by_mode[m]])), 4),
        }
        for m in ["pos_only", "neg_only", "dual_mode"]
        if m in by_mode and len(by_mode[m]) > 0
    }
    return {
        "n_mols": len(rrs),
        "avg_cands": round(float(np.mean(cands_n)) if cands_n else 0.0, 1),
        "mrr25": round(float(np.mean(rrs)) if rrs else 0.0, 4),
        "hit1": round(float(np.mean(h1s)) if h1s else 0.0, 4),
        "hit5": round(float(np.mean(h5s)) if h5s else 0.0, 4),
        "hit25": round(float(np.mean(h25s)) if h25s else 0.0, 4),
        "hit50": round(float(np.mean(h50s)) if h50s else 0.0, 4),
        "hit100": round(float(np.mean(h100s)) if h100s else 0.0, 4),
        "modes": modes_out,
    }


@torch.no_grad()
def evaluate_model(
    model: UltraMS10226,
    unpacker: GPUFP10226Unpacker,
    store: PackedDataStore10226,
    device: torch.device,
    val_cache: dict[str, Any],
    save_oof_dir: str | None = None,
    foldk_splits: dict[str, dict[str, Any]] | None = None,
    fold0_by_mol_cache: dict[str, dict[Any, pl.DataFrame]] | None = None,
) -> dict[str, Any]:
    model.eval()
    t0 = time.time()
    use_amp = device.type == "cuda"

    ik_to_mol_idx = {ik: i for i, ik in enumerate(store.mol_canon_ik14)}

    # Pre-encode all unique candidate molecules once on GPU for COS scoring
    cand_fp_packed_all = val_cache["fp_packed"]
    n_u = len(cand_fp_packed_all)
    emb_chunks: list[np.ndarray] = []
    bs = 2048
    for i0 in range(0, n_u, bs):
        i1 = min(n_u, i0 + bs)
        fp_b = unpacker(torch.from_numpy(cand_fp_packed_all[i0:i1]).to(device))
        m_b = torch.from_numpy(val_cache["exact_mass"][i0:i1]).to(device)
        f_b = torch.from_numpy(val_cache["formula_feat"][i0:i1]).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            e_b = model.encode_molecules(fp_b, m_b, f_b)
        emb_chunks.append(e_b.float().cpu().numpy())
    cand_emb_all = np.concatenate(emb_chunks, axis=0)
    cidx_to_row = val_cache["cidx_to_row"]

    results: dict[str, Any] = {}
    bench_names = list(foldk_splits.keys()) if foldk_splits is not None else VAL_BENCHMARKS
    results["benchmarks"] = bench_names

    for bname in bench_names:
        if foldk_splits is not None:
            sp = foldk_splits[bname]
            batch = sp["batch"]
            mol_ids: list[str] = sp["mol_ids"]
            gt_mol_idxs = sp["mol_idxs"]
            modes_by_mol = sp["modes_by_mol"]
            by_mol = sp["by_mol"]
        else:
            batch, meta = load_eval_split_tensors(bname, device=device, apply_timstof_pos_efix=True)
            mol_ids = meta["molecule_ids"]
            gt = pl.read_parquet(os.path.join(BENCH_DIR, f"{bname}_gt.parquet"))
            mid_to_ik = dict(zip(gt["molecule_id"].to_list(), gt["canon_ik14"].to_list()))
            modes_by_mol = dict(zip(gt["molecule_id"].to_list(), gt["mode_group"].to_list()))
            gt_mol_idxs = np.array([ik_to_mol_idx[mid_to_ik[mid]] for mid in mol_ids], dtype=np.int64)
            if fold0_by_mol_cache is not None and bname in fold0_by_mol_cache:
                by_mol = fold0_by_mol_cache[bname]
            else:
                vc_df = pl.read_parquet(
                    VAL_CANDS_PATH,
                    columns=["val_name", "molecule_id", "cand_idx", "canon_ik14", "same_formula", "is_true"],
                ).filter(pl.col("val_name") == bname)
                by_mol = vc_df.partition_by("molecule_id", as_dict=True, maintain_order=True)
                if fold0_by_mol_cache is not None:
                    fold0_by_mol_cache[bname] = by_mol

        n_mols = len(mol_ids)

        t_inf0 = time.time()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            fp_logits, q_spec, _ = model.forward_spectra_to_mol(batch)
        if use_amp:
            torch.cuda.synchronize(device)
        inf_ms = (time.time() - t_inf0) * 1000.0

        fp_logits_f = fp_logits.float()  # exact Bernoulli logits z for b @ z!
        q_spec_f = q_spec.float()
        probs = torch.sigmoid(fp_logits_f)

        gt_fp_packed = torch.from_numpy(np.array(store.mol_fp_packed[gt_mol_idxs], copy=True)).to(device)
        gt_fp = unpacker(gt_fp_packed)
        gt_mass = torch.from_numpy(store.mol_exact_mass[gt_mol_idxs]).to(device)
        gt_form = torch.from_numpy(store.mol_formula_feat[gt_mol_idxs]).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            gt_m_emb = model.encode_molecules(gt_fp, gt_mass, gt_form).float()

        val_bce = F.binary_cross_entropy_with_logits(fp_logits_f, gt_fp).item()
        pred_bin = (probs >= 0.5).float()
        tp = (pred_bin * gt_fp).sum().item()
        fp_c = (pred_bin * (1.0 - gt_fp)).sum().item()
        fn_c = ((1.0 - pred_bin) * gt_fp).sum().item()
        micro_f1 = 2.0 * tp / max(2.0 * tp + fp_c + fn_c, 1.0)

        # ECFP4 block [0..1464) F1
        tp_e4 = (pred_bin[:, :1464] * gt_fp[:, :1464]).sum().item()
        fp_e4 = (pred_bin[:, :1464] * (1.0 - gt_fp[:, :1464])).sum().item()
        fn_e4 = ((1.0 - pred_bin[:, :1464]) * gt_fp[:, :1464]).sum().item()
        ecfp4_f1 = 2.0 * tp_e4 / max(2.0 * tp_e4 + fp_e4 + fn_e4, 1.0)

        tani_all = (
            (probs * gt_fp).sum(dim=-1) / (probs + gt_fp - probs * gt_fp).sum(dim=-1).clamp(min=1e-6)
        ).mean().item()

        # In-val retrieval via exact b @ z and cosine
        bz_mat = fp_logits_f @ gt_fp.T
        cos_mat = q_spec_f @ gt_m_emb.T
        ranks_bz = (bz_mat > bz_mat.diag().unsqueeze(1)).sum(dim=1) + 1
        ranks_cos = (cos_mat > cos_mat.diag().unsqueeze(1)).sum(dim=1) + 1

        bench_res: dict[str, Any] = {
            "n_mols": n_mols,
            "inf_ms": round(inf_ms, 2),
            "val_bce": round(val_bce, 5),
            "micro_f1": round(micro_f1, 4),
            "ecfp4_f1": round(ecfp4_f1, 4),
            "soft_tanimoto_all": round(tani_all, 4),
            "inval_mrr_bz": round((1.0 / ranks_bz.float()).mean().item(), 4),
            "inval_h1_bz": round((ranks_bz == 1).float().mean().item(), 4),
            "inval_mrr_cos": round((1.0 / ranks_cos.float()).mean().item(), 4),
            "inval_h1_cos": round((ranks_cos == 1).float().mean().item(), 4),
        }

        q_np = q_spec_f.cpu().numpy()
        scores_bz: dict[str, np.ndarray] = {}
        scores_cos: dict[str, np.ndarray] = {}
        scores_fused: dict[str, np.ndarray] = {}
        oof_cand_rows: list[tuple[str, str, int, float, float, float]] = []

        t_score0 = time.time()
        for mi, mid in enumerate(mol_ids):
            mdf = by_mol.get((mid,))
            if mdf is None or len(mdf) == 0:
                continue
            c_cidxs = mdf["cand_idx"].to_numpy().astype(np.int64)
            row_ids = np.array([cidx_to_row[int(c)] for c in c_cidxs], dtype=np.int64)

            c_fp_t = unpacker(torch.from_numpy(cand_fp_packed_all[row_ids]).to(device))
            # Exact PubChem/VT0 dot product b @ z (identical ranking to Bernoulli LL!)
            s_bz = (c_fp_t @ fp_logits_f[mi]).cpu().numpy().astype(np.float64)
            s_cos = (cand_emb_all[row_ids] @ q_np[mi]).astype(np.float64)
            s_fuse = 0.65 * _zscore_np(s_bz) + 0.35 * _zscore_np(s_cos)

            scores_bz[mid] = s_bz
            scores_cos[mid] = s_cos
            scores_fused[mid] = s_fuse

            if save_oof_dir is not None:
                c_iks = mdf["canon_ik14"].to_list()
                for k, ci, v1, v2, v3 in zip(c_iks, c_cidxs.tolist(), s_bz, s_cos, s_fuse):
                    oof_cand_rows.append((mid, k, int(ci), float(v1), float(v2), float(v3)))

        if use_amp:
            torch.cuda.synchronize(device)
        bench_res["cand_score_ms"] = round((time.time() - t_score0) * 1000.0, 2)

        for tag, smap in [("bz", scores_bz), ("cos", scores_cos), ("fused", scores_fused)]:
            bench_res[f"cand_{tag}"] = _compute_pool_metrics_10226(
                by_mol, mol_ids, modes_by_mol, smap, same_formula_only=False, min_cands=1, max_rank=25
            )
            bench_res[f"sf_all_{tag}"] = _compute_pool_metrics_10226(
                by_mol, mol_ids, modes_by_mol, smap, same_formula_only=True, min_cands=1, max_rank=25
            )
            bench_res[f"sf_iso_{tag}"] = _compute_pool_metrics_10226(
                by_mol, mol_ids, modes_by_mol, smap, same_formula_only=True, min_cands=2, max_rank=25
            )

        if save_oof_dir is not None:
            if oof_cand_rows:
                oof_df = pl.DataFrame(
                    oof_cand_rows,
                    schema={
                        "molecule_id": pl.String,
                        "canon_ik14": pl.String,
                        "cand_idx": pl.Int32,
                        "score_bz": pl.Float32,
                        "score_cos": pl.Float32,
                        "score_fused": pl.Float32,
                    },
                    orient="row",
                )
                oof_df.write_parquet(
                    os.path.join(save_oof_dir, f"oof_cand_scores_{bname}.parquet"), compression="zstd"
                )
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


def format_eval_log(epoch: int, ev: dict[str, Any]) -> str:
    lines = [f"--- Validation Epoch {epoch} (total {ev['eval_total_s']:.1f}s) ---"]
    for b in ev.get("benchmarks", VAL_BENCHMARKS):
        r = ev[b]
        lines.append(
            f"  {b:18s} | BCE={r['val_bce']:.4f} F1={r['micro_f1']:.4f} ECFP4_F1={r['ecfp4_f1']:.4f} "
            f"Tani={r['soft_tanimoto_all']:.4f} | InValMRR b@z={r['inval_mrr_bz']:.4f}(H1={r['inval_h1_bz']:.3f}) "
            f"Cos={r['inval_mrr_cos']:.4f}(H1={r['inval_h1_cos']:.3f}) | inf={r['inf_ms']:.1f}ms"
        )
        cb, cc, cf = r["cand_bz"], r["cand_cos"], r["cand_fused"]
        m_bz = " ".join(
            f"{m}={cb['modes'][m]['mrr25']:.4f}(n={cb['modes'][m]['n']})"
            for m in ["pos_only", "neg_only", "dual_mode"]
            if m in cb["modes"]
        )
        lines.append(
            f"    -> ±10ppm b@z  : MRR25={cb['mrr25']:.4f} H1={cb['hit1']:.4f} H5={cb['hit5']:.4f} "
            f"H25={cb['hit25']:.4f} H50={cb['hit50']:.4f} H100={cb['hit100']:.4f} | {m_bz}"
        )
        lines.append(
            f"    -> ±10ppm COS  : MRR25={cc['mrr25']:.4f} H1={cc['hit1']:.4f} H25={cc['hit25']:.4f} H50={cc['hit50']:.4f} | "
            f"FUSED: MRR25={cf['mrr25']:.4f} H1={cf['hit1']:.4f} H5={cf['hit5']:.4f} H25={cf['hit25']:.4f} H50={cf['hit50']:.4f}"
        )
        sfb, sff = r["sf_all_bz"], r["sf_all_fused"]
        sib, sif = r["sf_iso_bz"], r["sf_iso_fused"]
        lines.append(
            f"    -> SameForm (n={sfb['n_mols']}): b@z={sfb['mrr25']:.4f}(H1={sfb['hit1']:.4f}) FUSED={sff['mrr25']:.4f}(H1={sff['hit1']:.4f}) || "
            f"StrictIso (>=2 n={sib['n_mols']}): b@z={sib['mrr25']:.4f}(H1={sib['hit1']:.4f}) FUSED={sif['mrr25']:.4f}(H1={sif['hit1']:.4f})"
        )
    return "\n".join(lines)


# ==============================================================================
# Main 4-GPU DDP Training Loop
# ==============================================================================
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train UltraMS-10226 (203M UltraMS -> Calibrated 10,226-bit Bernoulli Logits)")
    p.add_argument("--val-fold", type=int, default=0)
    p.add_argument("--pretrained-ckpt", type=str, default=DEFAULT_ULTRAMS_CKPT)
    p.add_argument("--warm-start-ckpt", type=str, default="", help="Optional UltraMS-FP-Pro fold0 checkpoint for Fold-0 warm-start")
    p.add_argument("--out-dir", "--save-dir", dest="out_dir", type=str, default="/workspace/casmi26/checkpoints/ultrams_10226/fold0")
    p.add_argument("--epochs", type=int, default=14)
    p.add_argument("--steps-per-epoch", type=int, default=400)
    p.add_argument("--batch-local", type=int, default=160, help="Molecules per GPU (x4 GPUs = 640 global)")
    p.add_argument("--max-bag", type=int, default=8)
    p.add_argument("--max-peaks", type=int, default=100)
    p.add_argument("--single-spec-prob", type=float, default=0.25)
    p.add_argument("--np-frac", type=float, default=0.65)
    p.add_argument("--d-head", type=int, default=512)
    p.add_argument("--n-mol-heads", type=int, default=8)
    p.add_argument("--d-mol-ff", type=int, default=1024)
    p.add_argument("--n-mol-layers", type=int, default=2)
    p.add_argument("--mol-enc-hidden", type=int, default=512)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--backbone-dropout", type=float, default=0.10)
    p.add_argument("--lr-backbone", type=float, default=8e-5)
    p.add_argument("--lr-head", type=float, default=4e-4, help="Peak head LR after backbone unfreezes")
    p.add_argument("--lr-head-warmup", type=float, default=6e-4, help="Peak head LR during frozen-backbone Epoch 1 warmup")
    p.add_argument("--min-lr-ratio", type=float, default=0.02)
    p.add_argument("--freeze-backbone-epochs", type=int, default=1)
    p.add_argument("--head-warmup-steps", type=int, default=150)
    p.add_argument("--backbone-warmup-steps", type=int, default=300)
    p.add_argument("--weight-decay", type=float, default=0.02)
    p.add_argument("--ema-decay", type=float, default=0.995)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--w-fp", type=float, default=1.0)
    p.add_argument("--w-aux-spec", type=float, default=0.20)
    p.add_argument("--w-contrast", type=float, default=0.06)
    p.add_argument("--eval-every", type=int, default=2)
    p.add_argument("--eval-spec-chunk", type=int, default=256)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--no-save-fp32", action="store_true", default=True)
    p.add_argument("--keep-fp32", dest="no_save_fp32", action="store_false")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # Safety check: never allow Fold-0 warm-start when training Fold > 0!
    if args.val_fold > 0 and args.warm_start_ckpt:
        raise ValueError(
            f"LEAKAGE GUARD: --warm-start-ckpt is forbidden for val_fold={args.val_fold} > 0! "
            f"Initialize Fold {args.val_fold} cleanly from --pretrained-ckpt."
        )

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

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    else:
        device = torch.device("cpu")

    torch.manual_seed(SEED + rank + args.val_fold * 211)
    np.random.seed(SEED + rank + args.val_fold * 211)

    if rank == 0:
        os.makedirs(args.out_dir, exist_ok=True)
        dev_name = torch.cuda.get_device_name(local_rank) if device.type == "cuda" else "CPU"
        print(
            f"[init] UltraMS-10226 DDP | val_fold={args.val_fold} | world_size={world_size} | dev={dev_name} | "
            f"batch_local={args.batch_local} (global={args.batch_local * world_size}) | max_peaks={args.max_peaks} | "
            f"lr_bb={args.lr_backbone:.1e} lr_head={args.lr_head:.1e} lr_hwarm={args.lr_head_warmup:.1e} | "
            f"pure_unweighted_BCE(pos_weight=1.0) w_fp={args.w_fp} w_aux={args.w_aux_spec} w_ctr={args.w_contrast} | "
            f"ema={args.ema_decay} freeze_bb_ep={args.freeze_backbone_epochs} epochs={args.epochs}x{args.steps_per_epoch} | mask_domain_shortcuts=True",
            flush=True,
        )

    t_load = time.time()
    store = PackedDataStore10226(PACKED_DIR, val_fold=args.val_fold)
    if args.val_fold == 0:
        assert store.n_enveda_np_in_train == 0, f"CRITICAL LEAK: enveda_np in train = {store.n_enveda_np_in_train}!"
    adduct_mult, adduct_off, adduct_chg, adduct_vocab_size = build_adduct_tables(PACKED_DIR)
    if rank == 0:
        print(
            f"[data] Loaded PackedDataStore10226 in {time.time() - t_load:.2f}s | "
            f"Fold!={args.val_fold} train mols={len(store.train_mols):,} "
            f"(NP={int(store.train_is_np.sum()):,}, e180/other={int((~store.train_is_np).sum()):,}, "
            f"enveda_np_in_train={store.n_enveda_np_in_train}) | "
            f"bit_freqs mean={store.mol_bit_freqs.mean():.5f} min={store.mol_bit_freqs.min():.5f}",
            flush=True,
        )

    model = UltraMS10226(
        adduct_vocab_size=adduct_vocab_size,
        adduct_mult=adduct_mult,
        adduct_off=adduct_off,
        adduct_chg=adduct_chg,
        d_head=args.d_head,
        n_mol_heads=args.n_mol_heads,
        d_mol_ff=args.d_mol_ff,
        n_mol_layers=args.n_mol_layers,
        mol_enc_hidden=args.mol_enc_hidden,
        max_peaks=args.max_peaks,
        dropout=args.dropout,
        backbone_dropout=args.backbone_dropout,
        init_bit_freqs=store.mol_bit_freqs,
        use_grad_checkpoint=(device.type == "cuda"),
        eval_spec_chunk=args.eval_spec_chunk,
        mask_domain_shortcuts=True,
    ).to(device)

    if args.warm_start_ckpt:
        n_loaded, reinit_keys = model.load_warm_start(args.warm_start_ckpt)
        init_source = f"warm_start:{args.warm_start_ckpt} ({n_loaded} tensors transferred, {len(reinit_keys)} head tensors freshly init)"
    else:
        missing, unexpected = model.backbone.load_pretrained(args.pretrained_ckpt)
        assert len(missing) == 0 and len(unexpected) == 0, f"Pretrained mismatch: {missing}, {unexpected}"
        init_source = f"pretrained:{os.path.basename(args.pretrained_ckpt)} (0 missing / 0 unexpected backbone keys)"

    unpacker = GPUFP10226Unpacker().to(device)

    # Quick sanity check that GPUFP10226Unpacker matches fp_10226_spec.unpack_fp_10226_torch bit-for-bit
    sample_pk = torch.from_numpy(np.array(store.mol_fp_packed[:4], copy=True)).to(device)
    assert torch.equal(unpacker(sample_pk), unpack_fp_10226_torch(sample_pk)), "Unpacker bit mismatch!"

    n_params = sum(p.numel() for p in model.parameters())
    n_bb_params = sum(p.numel() for p in model.backbone.parameters())
    if rank == 0:
        print(
            f"[model] UltraMS-10226: {n_params/1e6:.2f}M total params "
            f"(UltraMS backbone={n_bb_params/1e6:.2f}M, est_fp16={n_params*2/1e6:.1f}MB) | {init_source}",
            flush=True,
        )

    bb_decay, bb_nodecay, hd_decay, hd_nodecay = _split_param_groups(model)
    optimizer = torch.optim.AdamW(
        [
            {"params": bb_decay, "lr": 0.0, "weight_decay": args.weight_decay},
            {"params": bb_nodecay, "lr": 0.0, "weight_decay": 0.0},
            {"params": hd_decay, "lr": args.lr_head_warmup, "weight_decay": args.weight_decay},
            {"params": hd_nodecay, "lr": args.lr_head_warmup, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.95),
        fused=(device.type == "cuda"),
    )

    ema = ModelEMA(model, decay=args.ema_decay) if rank == 0 else None

    bb_is_frozen = args.freeze_backbone_epochs > 0
    model.set_backbone_frozen(bb_is_frozen)
    ddp_model: nn.Module = (
        DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)
        if distributed
        else model
    )

    total_steps = args.epochs * args.steps_per_epoch
    unfreeze_step = args.freeze_backbone_epochs * args.steps_per_epoch

    def get_lrs(step: int) -> tuple[float, float]:
        # Head LR: during frozen backbone epochs ramp 0 -> lr_head_warmup then smooth cosine to lr_head;
        # after unfreeze_step smooth cosine from lr_head -> lr_head * min_lr_ratio.
        if unfreeze_step > 0 and step < unfreeze_step:
            if step < args.head_warmup_steps:
                lr_h = args.lr_head_warmup * float(step + 1) / float(max(1, args.head_warmup_steps))
            else:
                prog_w = min(max((step - args.head_warmup_steps) / max(1, unfreeze_step - args.head_warmup_steps), 0.0), 1.0)
                lr_h = args.lr_head + (args.lr_head_warmup - args.lr_head) * 0.5 * (1.0 + math.cos(math.pi * prog_w))
            lr_b = 0.0
        else:
            b_step = step - unfreeze_step
            b_total = max(1, total_steps - unfreeze_step)
            prog_h = min(max(b_step / float(b_total), 0.0), 1.0)
            lr_h = args.lr_head * (args.min_lr_ratio + (1.0 - args.min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog_h)))

            if b_step < args.backbone_warmup_steps:
                lr_b = args.lr_backbone * float(b_step + 1) / float(max(1, args.backbone_warmup_steps))
            else:
                prog_b = min(
                    max((b_step - args.backbone_warmup_steps) / max(1, b_total - args.backbone_warmup_steps), 0.0),
                    1.0,
                )
                lr_b = args.lr_backbone * (args.min_lr_ratio + (1.0 - args.min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog_b)))
        return lr_b, lr_h

    dataset = MassClusteredBagIterableDataset(
        store=store,
        rank=rank,
        world_size=world_size,
        batch_local=args.batch_local,
        steps_per_epoch=args.steps_per_epoch,
        np_frac=args.np_frac,
        max_bag=args.max_bag,
        single_spec_prob=args.single_spec_prob,
        seed=SEED + 10226 + args.val_fold * 1009,
    )
    loader = DataLoader(
        dataset,
        batch_size=1,
        num_workers=args.num_workers,
        collate_fn=_collate_passthrough,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=2 if args.num_workers > 0 else None,
    )

    config_dict = vars(args).copy()
    config_dict.update(
        {
            "fp_dim": FP_SELECTED_BITS,
            "fp_packed_bytes": FP_PACKED_BYTES,
            "mask_domain_shortcuts": True,
            "loss_type": "pure_unweighted_bernoulli_bce_pos_weight_1.0",
            "n_params": n_params,
            "n_backbone_params": n_bb_params,
            "adduct_vocab_size": adduct_vocab_size,
            "n_train_mols": len(store.train_mols),
            "n_enveda_np_in_train": store.n_enveda_np_in_train,
            "world_size": world_size,
        }
    )
    if rank == 0:
        with open(os.path.join(args.out_dir, "config.json"), "w") as f:
            json.dump(config_dict, f, indent=2)

    val_cache: dict[str, Any] | None = None
    foldk_splits: dict[str, dict[str, Any]] | None = None
    fold0_by_mol_cache: dict[str, dict[Any, pl.DataFrame]] = {}
    history: list[dict[str, Any]] = []
    best_score = -1.0
    best_epoch = -1
    global_step = 0
    use_amp = device.type == "cuda"

    for epoch in range(1, args.epochs + 1):
        if bb_is_frozen and epoch > args.freeze_backbone_epochs:
            bb_is_frozen = False
            if distributed:
                del ddp_model
                gc.collect()
                torch.cuda.empty_cache()
                dist.barrier()
            model.set_backbone_frozen(False)
            if distributed:
                ddp_model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)
            if rank == 0:
                print(
                    f"[unfreeze] Epoch {epoch:02d}: Unfroze UltraMS backbone ({n_bb_params/1e6:.2f}M params) + meta_to_backbone "
                    f"with lr_bb={args.lr_backbone:.1e} ({args.backbone_warmup_steps}-step warmup), lr_head={args.lr_head:.1e}",
                    flush=True,
                )

        dataset.set_epoch(epoch)
        ddp_model.train()
        t_ep = time.time()

        ep_loss = ep_fp = ep_aux = ep_ctr = ep_acc = 0.0
        ep_specs = 0
        n_steps = 0

        for batch in loader:
            lr_b, lr_h = get_lrs(global_step)
            optimizer.param_groups[0]["lr"] = lr_b
            optimizer.param_groups[1]["lr"] = lr_b
            optimizer.param_groups[2]["lr"] = lr_h
            optimizer.param_groups[3]["lr"] = lr_h

            gpu_batch: dict[str, Any] = {
                k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
                for k, v in batch.items()
            }
            fp_bits = unpacker(gpu_batch["fp_packed"])
            bag_mol_idx = gpu_batch["bag_mol_idx"]
            n_specs = int(gpu_batch["peak_mz"].shape[0])

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                mol_fp_logits, q_spec, spec_fp_logits, m_mol, scale = ddp_model(
                    gpu_batch,
                    fp_bits,
                    gpu_batch["mol_exact_mass"],
                    gpu_batch["mol_formula_feat"],
                )

            # Pure unweighted Bernoulli BCE (pos_weight=1.0, exact calibration for b @ z!)
            loss_fp = F.binary_cross_entropy_with_logits(mol_fp_logits.float(), fp_bits)
            loss_aux = F.binary_cross_entropy_with_logits(spec_fp_logits.float(), fp_bits[bag_mol_idx])

            loss_ctr, ctr_acc = symmetric_infonce_loss(q_spec, m_mol, scale)
            loss = args.w_fp * loss_fp + args.w_aux_spec * loss_aux + args.w_contrast * loss_ctr
            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], args.grad_clip
            )
            optimizer.step()

            global_step += 1
            if ema is not None:
                ema.update(model, global_step)

            ep_loss += float(loss.item())
            ep_fp += float(loss_fp.item())
            ep_aux += float(loss_aux.item())
            ep_ctr += float(loss_ctr.item())
            ep_acc += float(ctr_acc)
            ep_specs += n_specs
            n_steps += 1

            if rank == 0 and n_steps % 100 == 0:
                dt = time.time() - t_ep
                sps = n_steps / max(dt, 1e-6)
                mem_gb = torch.cuda.max_memory_allocated(device) / (1024**3) if use_amp else 0.0
                print(
                    f"[ep {epoch:02d}/{args.epochs:02d} | step {n_steps:4d}/{args.steps_per_epoch}] "
                    f"loss={ep_loss/n_steps:.4f} (fp={ep_fp/n_steps:.4f} aux={ep_aux/n_steps:.4f} "
                    f"ctr={ep_ctr/n_steps:.3f} acc={ep_acc/n_steps:.3f} tau={1.0/scale.item():.4f}) | "
                    f"lr_bb={lr_b:.2e} lr_h={lr_h:.2e} | {sps:.2f} it/s | "
                    f"avg_specs/mol={ep_specs/(n_steps*args.batch_local):.2f} | peak_vram={mem_gb:.2f}GB",
                    flush=True,
                )

        dt_ep = time.time() - t_ep
        if rank == 0:
            mem_gb = torch.cuda.max_memory_allocated(device) / (1024**3) if use_amp else 0.0
            print(
                f"=== Epoch {epoch:02d}/{args.epochs:02d} done in {dt_ep:.1f}s ({n_steps/max(dt_ep,1e-6):.2f} it/s) | "
                f"loss={ep_loss/n_steps:.4f} fp={ep_fp/n_steps:.4f} aux={ep_aux/n_steps:.4f} "
                f"ctr={ep_ctr/n_steps:.3f} ctr_acc={ep_acc/n_steps:.3f} peak_vram={mem_gb:.2f}GB ===",
                flush=True,
            )

        do_eval = (epoch % args.eval_every == 0) or (epoch == args.epochs) or (epoch == 1)
        if do_eval:
            if distributed:
                dist.barrier()
            if rank == 0:
                if args.val_fold == 0:
                    if val_cache is None:
                        val_cache = build_fold0_cand_cache_10226()
                else:
                    if foldk_splits is None:
                        foldk_splits, val_cache = build_foldk_val_suite_10226(store, args.val_fold, device)

                ev = evaluate_model(
                    model=ema.ema,
                    unpacker=unpacker,
                    store=store,
                    device=device,
                    val_cache=val_cache,
                    save_oof_dir=None,
                    foldk_splits=foldk_splits,
                    fold0_by_mol_cache=fold0_by_mol_cache,
                )
                print(format_eval_log(epoch, ev), flush=True)

                # Composite selection metric: prioritizes calibrated b @ z (60%) + FUSED (40%)
                if args.val_fold == 0:
                    comp = (
                        0.50 * (0.60 * ev["val_enveda_np"]["cand_bz"]["mrr25"] + 0.40 * ev["val_enveda_np"]["cand_fused"]["mrr25"])
                        + 0.35 * (0.60 * ev["val_fold0_np"]["cand_bz"]["mrr25"] + 0.40 * ev["val_fold0_np"]["cand_fused"]["mrr25"])
                        + 0.15 * (0.60 * ev["val_fold0_timstof"]["cand_bz"]["mrr25"] + 0.40 * ev["val_fold0_timstof"]["cand_fused"]["mrr25"])
                    )
                else:
                    b_np = f"val_fold{args.val_fold}_np"
                    b_tt = f"val_fold{args.val_fold}_timstof"
                    comp = (
                        0.70 * (0.60 * ev[b_np]["cand_bz"]["mrr25"] + 0.40 * ev[b_np]["cand_fused"]["mrr25"])
                        + 0.30 * (0.60 * ev[b_tt]["cand_bz"]["mrr25"] + 0.40 * ev[b_tt]["cand_fused"]["mrr25"])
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
                    "composite_score": round(comp, 5),
                    "eval": ev,
                }
                history.append(rec)
                with open(os.path.join(args.out_dir, "history.json"), "w") as f:
                    json.dump(history, f, indent=2)

                ckpt_payload = {
                    "epoch": epoch,
                    "global_step": global_step,
                    "composite_score": comp,
                    "config": config_dict,
                    "state_dict": {k: v.cpu() for k, v in ema.ema.state_dict().items()},
                }
                if not args.no_save_fp32:
                    torch.save(ckpt_payload, os.path.join(args.out_dir, "last_ema.pt"))

                if comp > best_score:
                    best_score = comp
                    best_epoch = epoch
                    torch.save(ckpt_payload, os.path.join(args.out_dir, "best_ema.pt"))
                    fp16_sd = make_fp16_state_dict(ema.ema)
                    torch.save(
                        {"config": config_dict, "state_dict": fp16_sd},
                        os.path.join(args.out_dir, "best_ema_fp16.pt"),
                    )
                    print(
                        f"  *** NEW BEST EMA @ Epoch {epoch:02d} | composite={comp:.4f} ***",
                        flush=True,
                    )
            if distributed:
                dist.barrier()

    # Final verification + OOF + test predictions on Rank 0
    if rank == 0:
        best_path = os.path.join(args.out_dir, "best_ema.pt")
        fp16_path = os.path.join(args.out_dir, "best_ema_fp16.pt")
        if os.path.exists(best_path):
            print(f"\n=== FINAL EVAL ON BEST EMA (Epoch {best_epoch}, val_fold={args.val_fold}) ===", flush=True)
            best_ckpt = torch.load(best_path, map_location=device, weights_only=False)
            ema.ema.load_state_dict(best_ckpt["state_dict"])
            ema.ema.eval()

            if args.val_fold == 0:
                if val_cache is None:
                    val_cache = build_fold0_cand_cache_10226()
            else:
                if foldk_splits is None:
                    foldk_splits, val_cache = build_foldk_val_suite_10226(store, args.val_fold, device)

            final_ev = evaluate_model(
                model=ema.ema,
                unpacker=unpacker,
                store=store,
                device=device,
                val_cache=val_cache,
                save_oof_dir=args.out_dir,
                foldk_splits=foldk_splits,
                fold0_by_mol_cache=fold0_by_mol_cache,
            )
            print(format_eval_log(best_epoch, final_ev), flush=True)

            # Save test predictions (400 test molecules: (400, 10226) fp16 logits + (400, 512) fp32 embeddings)
            test_batch, test_meta = load_eval_split_tensors("test", device=device, apply_timstof_pos_efix=True)
            t_t0 = time.time()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                test_fp_logits, test_q_spec, _ = ema.ema.forward_spectra_to_mol(test_batch)
            if use_amp:
                torch.cuda.synchronize(device)
            test_spec_ms = (time.time() - t_t0) * 1000.0

            test_logits_np = test_fp_logits.float().cpu().numpy().astype(np.float16)
            test_q_np = test_q_spec.float().cpu().numpy().astype(np.float32)
            assert test_logits_np.shape == (400, FP_SELECTED_BITS), f"Bad test logits shape: {test_logits_np.shape}"
            assert np.isfinite(test_logits_np).all() and np.isfinite(test_q_np).all(), "Non-finite test preds!"

            np.savez(
                os.path.join(args.out_dir, "test_preds.npz"),
                molecule_ids=np.array(test_meta["molecule_ids"], dtype=object),
                fp_logits=test_logits_np,
                q_spec=test_q_np,
            )

            # Verify best_ema_fp16.pt loads cleanly with weights_only=True, strict=True, 0 NaN/Inf
            fp16_ck = torch.load(fp16_path, map_location="cpu", weights_only=True)
            fp16_sd_check = fp16_ck["state_dict"]
            n_nonfinite = sum(
                1 for v in fp16_sd_check.values()
                if v.is_floating_point() and (not torch.isfinite(v).all())
            )
            assert n_nonfinite == 0, f"CRITICAL: {n_nonfinite} non-finite tensors in {fp16_path}!"
            ema.ema.load_state_dict(fp16_sd_check, strict=True)
            fp16_size_mb = os.path.getsize(fp16_path) / 1e6

            if args.no_save_fp32:
                for p_rm in (best_path, os.path.join(args.out_dir, "last_ema.pt")):
                    if os.path.exists(p_rm):
                        os.remove(p_rm)
                print(
                    f"[disk-safe] Verified {fp16_path} ({fp16_size_mb:.2f} MB, weights_only=True, strict=True, 0 NaN/Inf) "
                    f"and removed redundant fp32 checkpoint(s).",
                    flush=True,
                )

            summary = {
                "val_fold": args.val_fold,
                "best_epoch": best_epoch,
                "best_composite_score": round(best_score, 5),
                "fp_dim": FP_SELECTED_BITS,
                "n_params": n_params,
                "n_backbone_params": n_bb_params,
                "n_train_mols": len(store.train_mols),
                "n_enveda_np_in_train": store.n_enveda_np_in_train,
                "fp16_ckpt_mb": round(fp16_size_mb, 2),
                "latency_test_400mols_spec_ms": round(test_spec_ms, 2),
                "final_eval": final_ev,
            }
            with open(os.path.join(args.out_dir, "final_summary.json"), "w") as f:
                json.dump(summary, f, indent=2)
            print(
                f"\n[final] Saved verified best_ema_fp16.pt ({fp16_size_mb:.2f} MB) + OOF/test preds to {args.out_dir} | "
                f"test 400 mols encode = {test_spec_ms:.1f} ms",
                flush=True,
            )

    if distributed:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
