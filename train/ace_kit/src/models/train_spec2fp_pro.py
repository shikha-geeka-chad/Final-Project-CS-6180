#!/usr/bin/env python3
"""Spec2FP-Pro: Multi-Spectrum, All-Polarity, Exact-Mass-Defect Peak Transformer.

Trains on all clean Fold 1-4 spectra in /workspace/casmi26/data/packed_spectra/
(strictly excluding fold == 0 and all 250 enveda-np-examples canon_ik14 molecules),
with 4-GPU PyTorch DDP on GPUs 4,5,6,7 (or whichever CUDA_VISIBLE_DEVICES are set).

Key architectural features:
  1. Exact-Mass-Defect Multi-Scale Fourier Peak Representation (0.000977 Da -> 2048 Da)
     with exact integer-cycle defect encoding (zero float32 phase loss) for both peak m/z
     and neutral loss, plus intensity rank embeddings and rich precursor/adduct/CE/inst [CLS].
  2. Host-confirmed -0.00054858 Da electron-mass fix on positive enveda-180 / Enveda timsTOF spectra.
  3. Stage A: 8-layer Pre-Norm SwiGLU Peak Transformer (d=512, h=8, d_ff=1536, FlashAttention SDPA)
     executed only on flattened non-empty spectra for >2x throughput.
  4. Stage B: 2-layer Cross-Spectrum Set-Attention Aggregator + Learned Attention Pooling
     trained on stochastic molecule bags (25% single-spectrum, 75% multi-spectrum 2..8).
  5. Dual Prediction Heads:
     - Head 1: Calibrated 8,359-bit Multi-Paradigm Fingerprint Head (symmetric variance-weighted
       strictly-proper BCE + 0.2x auxiliary single-spectrum FP loss) -> exact Bernoulli LL scoring.
     - Head 2: 512-d Molecule-Spectrum Contrastive Projection (AllGather global DDP InfoNCE with
       mass-clustered hard-isomer batch sampling) -> fast cosine similarity scoring.
  6. Full leak-free validation on val_enveda_np (250), val_fold0_np (1000), val_fold0_timstof (500)
     computing both fast 500-way retrieval + FP metrics AND exact Class 2 MRR@25 via cv_eval.py
     whenever val_candidates.parquet is available.
"""

from __future__ import annotations

import argparse
import copy
import datetime
import gc
import json
import math
import multiprocessing as mp
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from torch.utils.data import DataLoader, IterableDataset

sys.path.insert(0, "/workspace/casmi26/src")

# ==============================================================================
# Constants & Exact Adduct Physics
# ==============================================================================
SEED = 20261207
ELECTRON_MASS = 0.000548579909
MAX_PEAKS = 128
FP_TOTAL_BITS = 8359
FP_PACKED_BYTES = 1045

PACKED_DIR = "/workspace/casmi26/data/packed_spectra"
BENCH_DIR = "/workspace/casmi26/data/cv_benchmark"
VAL_CANDS_PATH = os.path.join(BENCH_DIR, "val_candidates.parquet")
VAL_CANDS_FP_CACHE = os.path.join(BENCH_DIR, "val_candidates_fp_cache.npz")

VAL_BENCHMARKS = ["val_enveda_np", "val_fold0_np", "val_fold0_timstof"]
NP_LIB_IDS = {3, 5, 6, 7, 8, 9, 10}  # gnps, massbank, mona, msdial, pluskal_ms2, riken, spectraverse
NP_VAL_LIB_IDS = {3, 5, 6, 8, 9}     # gnps, massbank, mona, pluskal_ms2, riken (exact cv_splits.py NP_VAL_LIBS)
TEST_ADDUCT_IDS = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10}
ENVEDA180_LIB_ID = 1
ENVEDA_NP_LIB_ID = 2
CATALOG_PATH = os.path.join(BENCH_DIR, "candidate_catalog.parquet")

# Exact IUPAC monoisotopic masses
_E = 0.000548579909
_H = 1.00782503223
_C = 12.0
_N = 14.00307400443
_O = 15.99491461957
_F = 18.99840316273
_LI = 7.0160034366
_NA = 22.9897692820
_S = 31.9720711744
_CL = 34.968852682
_K = 38.9637064864
_CA = 39.962590863
_BR = 78.9183376
_H2O = 2 * _H + _O
_NH4 = _N + 4 * _H
_NH3 = _N + 3 * _H
_CH2O2 = _C + 2 * _H + 2 * _O
_C2H4O2 = 2 * _C + 4 * _H + 2 * _O
_ACN = 2 * _C + 3 * _H + _N
_MEOH = _C + 4 * _H + _O
_TFA = 2 * _C + _H + 3 * _F + 2 * _O

# (mult_M, offset, charge_z) where precursor_mz = (mult_M * M + offset) / z
ADDUCT_MASS_PARAMS_BY_NAME: dict[str, tuple[float, float, float]] = {
    "<UNK>": (1.0, 0.0, 1.0),
    "[M+H]+": (1.0, _H - _E, 1.0),
    "[M-H]-": (1.0, -_H + _E, 1.0),
    "[M+NH4]+": (1.0, _NH4 - _E, 1.0),
    "[M+Na]+": (1.0, _NA - _E, 1.0),
    "[M+K]+": (1.0, _K - _E, 1.0),
    "[M-H2O+H]+": (1.0, -_H2O + _H - _E, 1.0),
    "[M-2H2O+H]+": (1.0, -2 * _H2O + _H - _E, 1.0),
    "[M+CH2O2-H]-": (1.0, _CH2O2 - _H + _E, 1.0),
    "[M+Cl]-": (1.0, _CL + _E, 1.0),
    "[M-H2O-H]-": (1.0, -_H2O - _H + _E, 1.0),
    "[2M+Na]+": (2.0, _NA - _E, 1.0),
    "[2M+H]+": (2.0, _H - _E, 1.0),
    "[2M-H]-": (2.0, -_H + _E, 1.0),
    "[M]+": (1.0, -_E, 1.0),
    "[M+C2H4O2-H]-": (1.0, _C2H4O2 - _H + _E, 1.0),
    "[M+2H]2+": (1.0, 2 * (_H - _E), 2.0),
    "[2M+Na-2H]-": (2.0, _NA - 2 * _H + _E, 1.0),
    "[2M+CH2O2-H]-": (2.0, _CH2O2 - _H + _E, 1.0),
    "[M-H2O]+": (1.0, -_H2O - _E, 1.0),
    "[M-2H]-": (1.0, -2 * _H + _E, 1.0),
    "[2M+NH4]+": (2.0, _NH4 - _E, 1.0),
    "[M]-": (1.0, _E, 1.0),
    "[2M+C2H4O2-H]-": (2.0, _C2H4O2 - _H + _E, 1.0),
    "[M+C2H4N]+": (1.0, _ACN + _H - _E, 1.0),
    "[M+3H]3+": (1.0, 3 * (_H - _E), 3.0),
    "[M+2Na-H]+": (1.0, 2 * _NA - _H - _E, 1.0),
    "[2M+K]+": (2.0, _K - _E, 1.0),
    "[M+Ca]2+": (1.0, _CA - 2 * _E, 2.0),
    "[M+CH5O]+": (1.0, _MEOH + _H - _E, 1.0),
    "[M-H2N]+": (1.0, -_NH3 + _H - _E, 1.0),
    "[M-CH3]-": (1.0, -(_C + 3 * _H) + _E, 1.0),
    "[M-2H]2-": (1.0, -2 * _H + 2 * _E, 2.0),
    "[2M+Ca]2+": (2.0, _CA - 2 * _E, 2.0),
    "[M+K-2H]-": (1.0, _K - 2 * _H + _E, 1.0),
    "[M+Br]-": (1.0, _BR + _E, 1.0),
    "[M+C2F3O2]-": (1.0, _TFA - _H + _E, 1.0),
    "[M+C2H3NNa]+": (1.0, _ACN + _NA - _E, 1.0),
    "[M+Na-2H]-": (1.0, _NA - 2 * _H + _E, 1.0),
    "[M+H-O3S]+": (1.0, _H - (3 * _O + _S) - _E, 1.0),
    "[M-H5O3]+": (1.0, -3 * _H2O + _H - _E, 1.0),
    "[2M-HO]+": (2.0, -_H2O + _H - _E, 1.0),
    "[3M+Na]+": (3.0, _NA - _E, 1.0),
    "[2M-H3O2]+": (2.0, -2 * _H2O + _H - _E, 1.0),
    "[M+Ca-H]+": (1.0, _CA - _H - _E, 1.0),
    "[3M-H]-": (3.0, -_H + _E, 1.0),
    "[M+Li]+": (1.0, _LI - _E, 1.0),
}

ELEMENTS = ["C", "H", "N", "O", "S", "P", "F", "Cl", "Br", "I", "Si", "B"]
EL_TO_IDX = {e: i for i, e in enumerate(ELEMENTS)}
FORMULA_DIM = (len(ELEMENTS) + 1) * 2 + 1  # 27
_FORMULA_RE = re.compile(r"([A-Z][a-z]?)(\d*)")


def build_adduct_tables(packed_dir: str = PACKED_DIR) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Return (mult_arr, offset_arr, charge_arr, vocab_size) indexed by adduct_id."""
    vocab = json.load(open(os.path.join(packed_dir, "adduct_vocab.json")))
    id_to_adduct = {int(k): v for k, v in vocab["id_to_adduct"].items()}
    n_add = max(id_to_adduct.keys()) + 1
    mult = np.ones(n_add, dtype=np.float32)
    off = np.zeros(n_add, dtype=np.float32)
    chg = np.ones(n_add, dtype=np.float32)
    for idx, name in id_to_adduct.items():
        m, o, z = ADDUCT_MASS_PARAMS_BY_NAME.get(name, (1.0, 0.0, 1.0))
        mult[idx] = m
        off[idx] = o
        chg[idx] = z
    return mult, off, chg, n_add


def featurize_formulas(formulas: list[str | None]) -> np.ndarray:
    """Fast vectorized-ish formula composition featurizer -> (N, 27) float32."""
    n = len(formulas)
    counts = np.zeros((n, len(ELEMENTS) + 1), dtype=np.float32)
    for i, f in enumerate(formulas):
        if not f:
            continue
        for el, cnt_s in _FORMULA_RE.findall(f):
            cnt = float(cnt_s) if cnt_s else 1.0
            j = EL_TO_IDX.get(el, len(ELEMENTS))
            counts[i, j] += cnt
    # RDB = (2*C + 2 + N + P - H - F - Cl - Br - I) / 2
    rdb = (
        2.0 * counts[:, 0]
        + 2.0
        + counts[:, 2]
        + counts[:, 5]
        - counts[:, 1]
        - counts[:, 6]
        - counts[:, 7]
        - counts[:, 8]
        - counts[:, 9]
    ) * 0.5
    out = np.empty((n, FORMULA_DIM), dtype=np.float32)
    out[:, :13] = counts / 20.0
    out[:, 13:26] = np.log1p(counts) / 4.0
    out[:, 26] = np.clip(rdb, -5.0, 100.0) / 20.0
    return out


# ==============================================================================
# GPU Bit-Unpacking & Exact Multi-Scale Fourier Encoding
# ==============================================================================
class GPUFPUnpacker(nn.Module):
    """Unpack (B, 1045) uint8 bit-packed fingerprints into (B, 8359) float32 on GPU in ~0.02 ms."""

    def __init__(self) -> None:
        super().__init__()
        shifts = torch.tensor([7, 6, 5, 4, 3, 2, 1, 0], dtype=torch.uint8)
        self.register_buffer("shifts", shifts, persistent=False)

    def forward(self, packed: torch.Tensor) -> torch.Tensor:
        # packed: (B, 1045) uint8
        bits = ((packed.unsqueeze(-1) >> self.shifts) & 1).reshape(packed.shape[0], -1)
        return bits[:, :FP_TOTAL_BITS].float()


class ExactMassFourierEncoder(nn.Module):
    """Exact multi-scale Fourier mass encoder spanning 0.000977 Da (5 ppm) to 2048 Da.

    Fine frequencies (>= 1 cycle/Da) are strictly integer multiples of 2*pi applied to
    `x_defect = x - round(x)`, eliminating float32 phase-precision loss and wraparound error!
    Coarse wavelengths (2..2048 Da) are applied directly to `x`.
    Output dimension: 2 * (20 + 21) = 82.
    """

    def __init__(self) -> None:
        super().__init__()
        # 20 exact integer frequencies from 1 to 1024 cycles/Da (wavelength 1.0 -> 0.000977 Da)
        fine_cycles = [
            1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0,
            48.0, 64.0, 96.0, 128.0, 192.0, 256.0, 384.0, 512.0, 768.0, 1024.0,
        ]
        # 21 coarse wavelengths from 2 Da to 2048 Da
        coarse_wavelengths = [
            2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0, 48.0,
            64.0, 96.0, 128.0, 192.0, 256.0, 384.0, 512.0, 768.0, 1024.0, 1536.0, 2048.0,
        ]
        fine_omega = torch.tensor([2.0 * math.pi * f for f in fine_cycles], dtype=torch.float32)
        coarse_omega = torch.tensor([2.0 * math.pi / w for w in coarse_wavelengths], dtype=torch.float32)
        self.register_buffer("fine_omega", fine_omega, persistent=False)
        self.register_buffer("coarse_omega", coarse_omega, persistent=False)
        self.out_dim = 2 * (len(fine_cycles) + len(coarse_wavelengths))  # 82

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Always compute trigonometry in float32 for exact mass-defect phase fidelity
        xf = x.float()
        defect = xf - torch.round(xf)
        ang_f = defect.unsqueeze(-1) * self.fine_omega
        ang_c = xf.unsqueeze(-1) * self.coarse_omega
        ang = torch.cat([ang_f, ang_c], dim=-1)
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


# ==============================================================================
# Transformer Building Blocks (Pre-Norm SwiGLU + SDPA FlashAttention)
# ==============================================================================
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (self.dim,), self.weight.to(x.dtype), self.eps)


class SwiGLUFFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(self.drop(F.silu(gate) * up))


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.05) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_drop = dropout
        self.resid_drop = nn.Dropout(dropout)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLUFFN(d_model, d_ff, dropout=dropout)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        # x: (B, L, D), attn_mask: (B, 1, 1, L) boolean where True = attend / valid
        B, L, D = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)

        y = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.attn_drop if self.training else 0.0,
            is_causal=False,
        )
        y = y.transpose(1, 2).contiguous().view(B, L, D)
        x = x + self.resid_drop(self.out_proj(y))
        x = x + self.resid_drop(self.ffn(self.norm2(x)))
        return x


class AttentionPool(nn.Module):
    """Multi-query learned attention pooling over variable-length tokens."""

    def __init__(self, d_model: int, n_queries: int = 1) -> None:
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.scorer = nn.Linear(d_model, n_queries, bias=False)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        # x: (B, L, D), valid_mask: (B, L) bool (True = valid)
        h = self.norm(x)
        scores = self.scorer(h).squeeze(-1)  # (B, L)
        scores = scores.masked_fill(~valid_mask, -1e4)
        weights = F.softmax(scores.float(), dim=-1).to(x.dtype)
        # Guard against all-False edge case
        any_valid = valid_mask.any(dim=-1, keepdim=True).to(x.dtype)
        weights = weights * any_valid
        return torch.bmm(weights.unsqueeze(1), x).squeeze(1)


class MolEncoder(nn.Module):
    """Molecule encoder mapping (8,359-bit FP + exact_mass + formula) -> L2-normalized 512-d."""

    def __init__(self, d_hidden: int = 1024, d_out: int = 512, dropout: float = 0.1) -> None:
        super().__init__()
        self.mass_enc = ExactMassFourierEncoder()
        in_dim = FP_TOTAL_BITS + self.mass_enc.out_dim + 2 + FORMULA_DIM  # 8359 + 82 + 2 + 27 = 8470
        self.in_proj = nn.Linear(in_dim, d_hidden)
        self.in_norm = RMSNorm(d_hidden)
        self.drop = nn.Dropout(dropout)
        # Pre-norm residual MLP block
        self.res_norm = RMSNorm(d_hidden)
        self.res_fc1 = nn.Linear(d_hidden, d_hidden)
        self.res_fc2 = nn.Linear(d_hidden, d_hidden)
        # Projection to contrastive space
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


# ==============================================================================
# Full Spec2FP-Pro Model (~53M params)
# ==============================================================================
class Spec2FPPro(nn.Module):
    def __init__(
        self,
        adduct_vocab_size: int = 47,
        adduct_mult: np.ndarray | None = None,
        adduct_off: np.ndarray | None = None,
        adduct_chg: np.ndarray | None = None,
        d_model: int = 512,
        n_heads: int = 8,
        d_ff: int = 1536,
        n_spec_layers: int = 8,
        n_mol_layers: int = 2,
        dropout: float = 0.05,
        init_bit_freqs: np.ndarray | None = None,
        use_grad_checkpoint: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.adduct_vocab_size = adduct_vocab_size
        self.use_grad_checkpoint = use_grad_checkpoint
        self.fourier = ExactMassFourierEncoder()

        # Adduct mass physics buffers for implied_neutral_mass
        if adduct_mult is None:
            adduct_mult = np.ones(adduct_vocab_size, dtype=np.float32)
            adduct_off = np.zeros(adduct_vocab_size, dtype=np.float32)
            adduct_chg = np.ones(adduct_vocab_size, dtype=np.float32)
        self.register_buffer("adduct_mult", torch.tensor(adduct_mult, dtype=torch.float32))
        self.register_buffer("adduct_off", torch.tensor(adduct_off, dtype=torch.float32))
        self.register_buffer("adduct_chg", torch.tensor(adduct_chg, dtype=torch.float32))

        # Embeddings
        self.rank_emb = nn.Embedding(MAX_PEAKS + 1, 32)
        self.adduct_emb = nn.Embedding(adduct_vocab_size + 1, 64)
        self.polarity_emb = nn.Embedding(2, 32)
        self.inst_emb = nn.Embedding(5, 32)

        # Peak token encoder: 82 (mz) + 82 (nl) + 10 (scalars) + 32 (rank) = 206
        peak_in_dim = self.fourier.out_dim * 2 + 10 + 32
        self.peak_proj = nn.Sequential(
            nn.Linear(peak_in_dim, d_model),
            RMSNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        # Spectrum [CLS] metadata encoder: 82 (prec) + 82 (implied_M) + 64 + 32 + 32 + 11 = 303
        cls_in_dim = self.fourier.out_dim * 2 + 64 + 32 + 32 + 11
        self.cls_proj = nn.Sequential(
            nn.Linear(cls_in_dim, d_model),
            RMSNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.cls_bias = nn.Parameter(torch.zeros(1, 1, d_model))
        # Lightweight metadata conditioning injected into peak tokens (layer-0 adduct/polarity/CE context)
        self.peak_meta_bias = nn.Linear(64 + 32 + 32 + 11, d_model, bias=False)

        # Stage A: Intra-Spectrum Peak Transformer
        self.spec_blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, dropout=dropout)
            for _ in range(n_spec_layers)
        ])
        self.spec_norm = RMSNorm(d_model)
        self.spec_pool = AttentionPool(d_model)
        self.spec_out_proj = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            RMSNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
            RMSNorm(d_model),
        )

        # Stage B: Multi-Spectrum Molecule Aggregator
        self.mol_cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.bag_meta_proj = nn.Linear(64 + 32 + 32 + 11, d_model)
        self.mol_blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, dropout=dropout)
            for _ in range(n_mol_layers)
        ])
        self.mol_norm = RMSNorm(d_model)
        self.mol_pool = AttentionPool(d_model)
        self.mol_out_proj = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            RMSNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
            RMSNorm(d_model),
        )

        # Head 1: Calibrated 8,359-bit Multi-Paradigm Fingerprint Head
        self.fp_head = nn.Linear(d_model, FP_TOTAL_BITS)
        if init_bit_freqs is not None:
            p = np.clip(init_bit_freqs.astype(np.float64), 1e-4, 1.0 - 1e-4)
            prior_logits = np.log(p / (1.0 - p))
            with torch.no_grad():
                self.fp_head.bias.copy_(torch.tensor(prior_logits, dtype=torch.float32))

        # Head 2: Molecule-Spectrum Contrastive Projection (512-d)
        self.spec_contrast_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.mol_encoder = MolEncoder(d_hidden=1024, d_out=d_model, dropout=0.10)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07), dtype=torch.float32))

        self._init_weights()

    def _init_weights(self) -> None:
        for name, m in self.named_modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None and name != "fp_head":
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.trunc_normal_(m.weight, std=0.02)

    def encode_spectra(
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
        """Stage A: encode N flattened spectra -> (z_s [N, 512], meta_feat [N, 139])."""
        N, L = peak_mz.shape
        device = peak_mz.device

        # Compute implied neutral mass from precursor_mz & adduct physics
        aid_clamped = adduct_id.long().clamp(0, self.adduct_vocab_size - 1)
        a_mult = self.adduct_mult[aid_clamped]
        a_off = self.adduct_off[aid_clamped]
        a_chg = self.adduct_chg[aid_clamped]
        implied_mass = ((precursor_mz.float() * a_chg - a_off) / a_mult).clamp(min=10.0, max=3000.0)

        # Valid peak mask
        peak_valid = (peak_mz > 0.0) & (peak_int > 0.0)  # (N, L)

        # Peak exact-mass & neutral-loss features (computed in float32 for precision)
        pmz = peak_mz.float()
        pint = peak_int.float().clamp(min=0.0, max=1.0)
        prec = precursor_mz.float().unsqueeze(1)  # (N, 1)
        nl = (prec - pmz).clamp(min=-2.0, max=2000.0) * peak_valid.float()

        mz_defect = (pmz - torch.round(pmz)) * 2.0
        nl_defect = (nl - torch.round(nl)) * 2.0
        rel_mz = (pmz / (prec + 1e-6)).clamp(0.0, 1.5)
        is_prec = ((pmz - prec).abs() < 0.05).float() * peak_valid.float()

        mz_fourier = self.fourier(pmz)
        nl_fourier = self.fourier(nl)

        # Intensity rank per spectrum (0 = tallest peak, ..., MAX_PEAKS = padded)
        sort_score = pint.masked_fill(~peak_valid, -1.0)
        order = torch.argsort(sort_score, dim=-1, descending=True)
        ranks = torch.empty_like(order)
        rank_arange = torch.arange(L, device=device).unsqueeze(0).expand(N, L)
        ranks.scatter_(1, order, rank_arange)
        ranks = ranks.masked_fill(~peak_valid, MAX_PEAKS)
        rank_e = self.rank_emb(ranks)

        peak_scalars = torch.stack([
            pint,
            torch.sqrt(pint + 1e-8) * peak_valid.float(),
            torch.log1p(pint * 100.0) / math.log(101.0),
            torch.pow(pint + 1e-8, 0.25) * peak_valid.float(),
            pmz / 1000.0,
            nl / 1000.0,
            rel_mz,
            mz_defect,
            nl_defect,
            is_prec,
        ], dim=-1)

        peak_feat = torch.cat([mz_fourier, nl_fourier, peak_scalars, rank_e], dim=-1)

        # Spectrum metadata features
        add_e = self.adduct_emb(aid_clamped)
        pol_e = self.polarity_emb(polarity.long().clamp(0, 1))
        inst_e = self.inst_emb(inst_id.long().clamp(0, 4))

        ce_f = ce_ev.float()
        ce_miss = (ce_f < 0.0).float()
        ce_norm = torch.where(ce_f >= 0.0, ce_f.clamp(0.0, 150.0) / 100.0, torch.zeros_like(ce_f))
        cemin_f = ce_min.float()
        cemin_norm = torch.where(cemin_f >= 0.0, cemin_f.clamp(0.0, 150.0) / 100.0, torch.zeros_like(cemin_f))
        cemax_f = ce_max.float()
        cemax_norm = torch.where(cemax_f >= 0.0, cemax_f.clamp(0.0, 150.0) / 100.0, torch.zeros_like(cemax_f))

        bpi_f = base_peak_log.float()
        bpi_miss = (bpi_f < 0.0).float()
        bpi_norm = torch.where(bpi_f >= 0.0, bpi_f.clamp(0.0, 25.0) / 20.0, torch.zeros_like(bpi_f))
        npk_norm = torch.log1p(n_peaks.float()) / math.log(MAX_PEAKS + 1.0)

        meta_scalars = torch.stack([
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
        ], dim=-1)

        meta_vec = torch.cat([add_e, pol_e, inst_e, meta_scalars], dim=-1)  # (N, 139)

        # Build [CLS] token + peak tokens
        prec_fourier = self.fourier(precursor_mz.float())
        impm_fourier = self.fourier(implied_mass)
        cls_feat = torch.cat([prec_fourier, impm_fourier, meta_vec], dim=-1)

        cls_tok = self.cls_proj(cls_feat).unsqueeze(1) + self.cls_bias  # (N, 1, D)
        peak_toks = self.peak_proj(peak_feat) + self.peak_meta_bias(meta_vec).unsqueeze(1)
        peak_toks = peak_toks * peak_valid.unsqueeze(-1).to(peak_toks.dtype)

        x = torch.cat([cls_tok, peak_toks], dim=1)  # (N, 1+L, D)

        # Attention mask: additive bias (N, 1, 1, 1+L) in x.dtype (0.0 valid, -1e4 masked) -> fastest cuDNN SDPA
        cls_valid = torch.ones((N, 1), dtype=torch.bool, device=device)
        full_valid = torch.cat([cls_valid, peak_valid], dim=1)
        attn_bias = torch.zeros((N, 1, 1, 1 + L), dtype=x.dtype, device=device)
        attn_bias.masked_fill_(~full_valid.unsqueeze(1).unsqueeze(2), -1e4)

        for li, blk in enumerate(self.spec_blocks):
            if self.use_grad_checkpoint and self.training and (li not in (1, 5)):
                x = grad_checkpoint(blk, x, attn_bias, use_reentrant=False)
            else:
                x = blk(x, attn_mask=attn_bias)

        x = self.spec_norm(x)
        cls_out = x[:, 0, :]
        peak_pool = self.spec_pool(x[:, 1:, :], peak_valid)
        z_s = self.spec_out_proj(torch.cat([cls_out, peak_pool], dim=-1))
        return z_s, meta_vec

    def aggregate_molecule(
        self,
        z_s: torch.Tensor,
        meta_vec: torch.Tensor,
        bag_mol_idx: torch.Tensor,
        bag_slot_idx: torch.Tensor,
        n_mols: int,
        max_bag: int,
    ) -> torch.Tensor:
        """Stage B: scatter N spectrum embeddings into (n_mols, max_bag, D) and run Cross-Spectrum Transformer."""
        device = z_s.device
        D = z_s.shape[-1]

        spec_tok = z_s + self.bag_meta_proj(meta_vec)
        bag_x = torch.zeros((n_mols, max_bag, D), dtype=spec_tok.dtype, device=device)
        bag_valid = torch.zeros((n_mols, max_bag), dtype=torch.bool, device=device)

        bag_x[bag_mol_idx, bag_slot_idx] = spec_tok
        bag_valid[bag_mol_idx, bag_slot_idx] = True

        mol_cls = self.mol_cls_token.expand(n_mols, 1, D).to(bag_x.dtype)
        x = torch.cat([mol_cls, bag_x], dim=1)  # (B, 1+S, D)

        cls_valid = torch.ones((n_mols, 1), dtype=torch.bool, device=device)
        full_valid = torch.cat([cls_valid, bag_valid], dim=1)
        attn_bias = torch.zeros((n_mols, 1, 1, 1 + max_bag), dtype=x.dtype, device=device)
        attn_bias.masked_fill_(~full_valid.unsqueeze(1).unsqueeze(2), -1e4)

        for blk in self.mol_blocks:
            x = blk(x, attn_mask=attn_bias)

        x = self.mol_norm(x)
        cls_out = x[:, 0, :]
        pool_out = self.mol_pool(x[:, 1:, :], bag_valid)
        h_mol = self.mol_out_proj(torch.cat([cls_out, pool_out], dim=-1))
        return h_mol

    def forward_spectra_to_mol(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode spectrum bags -> (mol_fp_logits [B, 8359], q_spec [B, 512], spec_fp_logits [N, 8359])."""
        z_s, meta_vec = self.encode_spectra(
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
        """Full DDP training forward pass."""
        mol_fp_logits, q_spec, spec_fp_logits = self.forward_spectra_to_mol(batch)
        m_mol = self.encode_molecules(fp_bits, mol_exact_mass, mol_formula_feat)
        scale = self.logit_scale.exp().clamp(max=100.0)
        return mol_fp_logits, q_spec, spec_fp_logits, m_mol, scale


# ==============================================================================
# DDP AllGather With Gradient Preservation for Global InfoNCE
# ==============================================================================
class _AllGatherWithGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor) -> torch.Tensor:
        world_size = dist.get_world_size()
        ctx.rank = dist.get_rank()
        ctx.batch_size = x.shape[0]
        gathered = [torch.empty_like(x) for _ in range(world_size)]
        dist.all_gather(gathered, x.contiguous())
        return torch.cat(gathered, dim=0)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> torch.Tensor:
        # Sum gradients across ranks via reduce_scatter or all_reduce then slice
        grad = grad_output.contiguous()
        dist.all_reduce(grad, op=dist.ReduceOp.SUM)
        start = ctx.rank * ctx.batch_size
        return grad[start : start + ctx.batch_size]


def ddp_all_gather_with_grad(x: torch.Tensor) -> torch.Tensor:
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return x
    return _AllGatherWithGrad.apply(x)


def symmetric_infonce_loss(
    q_spec_local: torch.Tensor,
    m_mol_local: torch.Tensor,
    scale: torch.Tensor,
) -> tuple[torch.Tensor, float]:
    """Global DDP symmetric InfoNCE over all gathered molecules."""
    q_all = ddp_all_gather_with_grad(q_spec_local)
    m_all = ddp_all_gather_with_grad(m_mol_local)

    logits = scale * (q_all.float() @ m_all.float().T)
    labels = torch.arange(logits.shape[0], device=logits.device)
    loss_s2m = F.cross_entropy(logits, labels)
    loss_m2s = F.cross_entropy(logits.T, labels)
    loss = 0.5 * (loss_s2m + loss_m2s)
    with torch.no_grad():
        acc = (logits.argmax(dim=-1) == labels).float().mean().item()
    return loss, acc


# ==============================================================================
# Mass-Clustered, NP-Balanced Multi-Spectrum Bag Dataset
# ==============================================================================
class PackedDataStore:
    """Memory-mapped read-only view of all packed spectra & molecule metadata."""

    def __init__(self, packed_dir: str = PACKED_DIR, val_fold: int = 0) -> None:
        self.packed_dir = packed_dir
        self.val_fold = val_fold

        # Mmap large arrays (zero-copy across forked workers, ~2.8 GB cached in OS RAM)
        self.peak_mz = np.load(os.path.join(packed_dir, "peak_mz.npy"), mmap_mode="r")
        self.peak_int = np.load(os.path.join(packed_dir, "peak_int.npy"), mmap_mode="r")
        self.n_peaks = np.load(os.path.join(packed_dir, "n_peaks.npy"), mmap_mode="r")
        self.precursor_mz = np.load(os.path.join(packed_dir, "precursor_mz.npy"), mmap_mode="r")
        self.exact_mass = np.load(os.path.join(packed_dir, "exact_mass.npy"), mmap_mode="r")
        self.adduct_id = np.load(os.path.join(packed_dir, "adduct_id.npy"), mmap_mode="r")
        self.polarity = np.load(os.path.join(packed_dir, "polarity.npy"), mmap_mode="r")
        self.ce_ev = np.load(os.path.join(packed_dir, "ce_ev.npy"), mmap_mode="r")
        self.ce_is_merged = np.load(os.path.join(packed_dir, "ce_is_merged.npy"), mmap_mode="r")
        self.ce_min = np.load(os.path.join(packed_dir, "ce_min.npy"), mmap_mode="r")
        self.ce_max = np.load(os.path.join(packed_dir, "ce_max.npy"), mmap_mode="r")
        self.inst_id = np.load(os.path.join(packed_dir, "inst_id.npy"), mmap_mode="r")
        self.lib_id = np.load(os.path.join(packed_dir, "lib_id.npy"), mmap_mode="r")
        self.base_peak_log = np.load(os.path.join(packed_dir, "base_peak_log.npy"), mmap_mode="r")
        self.mol_spec_offsets = np.load(os.path.join(packed_dir, "mol_spec_offsets.npy"))
        self.mol_spec_indices = np.load(os.path.join(packed_dir, "mol_spec_indices.npy"))
        self.mol_fp_packed = np.load(os.path.join(packed_dir, "mol_fp_packed.npy"), mmap_mode="r")
        self.mol_bit_freqs = np.load(os.path.join(packed_dir, "mol_bit_freqs.npy"))

        # Load unique_canon_mols.parquet for leak-free fold filtering & formula features
        um = pl.read_parquet(os.path.join(packed_dir, "unique_canon_mols.parquet"))
        self.n_total_mols = len(um)
        self.mol_exact_mass = um["exact_mass"].to_numpy().astype(np.float32)
        self.mol_fold = um["fold"].to_numpy().astype(np.int8)
        self.mol_is_enveda_np = um["is_enveda_np"].to_numpy().astype(bool)
        self.mol_is_np_lib = um["is_np_lib"].to_numpy().astype(bool)
        self.mol_canon_ik14 = um["canon_ik14"].to_list()
        self.mol_canon_formula = um["canon_formula"].to_list()
        self.mol_formula_feat = featurize_formulas(self.mol_canon_formula)

        # Strict leak-free filtering & verification
        # - val_fold == 0: hold out fold == 0 AND all 250 enveda-np-examples (all are fold 0).
        # - val_fold > 0 : hold out fold == val_fold strictly on canon_ik14, while allowing
        #                  fold == 0 (including all 250 enveda-np-examples) into training so
        #                  the multi-fold test ensemble covers 100% of timsTOF NP chemistry!
        n_specs_per_mol = np.diff(self.mol_spec_offsets)
        if val_fold == 0:
            val_gt_iks: set[str] = set()
            for bname in VAL_BENCHMARKS:
                gt_path = os.path.join(BENCH_DIR, f"{bname}_gt.parquet")
                if os.path.exists(gt_path):
                    gt = pl.read_parquet(gt_path)
                    val_gt_iks.update(gt["canon_ik14"].to_list())
            cand_mask = (self.mol_fold != 0) & (~self.mol_is_enveda_np) & (n_specs_per_mol > 0)
        else:
            val_gt_iks = {
                self.mol_canon_ik14[i]
                for i in np.where(self.mol_fold == val_fold)[0].tolist()
            }
            cand_mask = (self.mol_fold != val_fold) & (n_specs_per_mol > 0)

        cand_mols = np.where(cand_mask)[0].astype(np.int32)

        # Filter out any molecule whose spectra all have n_peaks == 0 & verify zero val leakage
        valid_train_mols: list[int] = []
        valid_is_np: list[bool] = []
        n_leaked = 0
        n_enp_included = 0
        for m in cand_mols:
            if self.mol_canon_ik14[m] in val_gt_iks:
                n_leaked += 1
                continue
            s0, s1 = int(self.mol_spec_offsets[m]), int(self.mol_spec_offsets[m + 1])
            s_idx = self.mol_spec_indices[s0:s1]
            if np.any(self.n_peaks[s_idx] > 0):
                valid_train_mols.append(int(m))
                valid_is_np.append(bool(self.mol_is_np_lib[m]))
                if bool(self.mol_is_enveda_np[m]):
                    n_enp_included += 1
        assert n_leaked == 0, f"CRITICAL LEAKAGE: {n_leaked} val molecules found in fold != {val_fold}!"

        self.train_mols = np.array(valid_train_mols, dtype=np.int32)
        self.train_is_np = np.array(valid_is_np, dtype=bool)
        self.train_masses = self.mol_exact_mass[self.train_mols]
        self.n_enveda_np_in_train = n_enp_included
        assert not np.any(self.mol_fold[self.train_mols] == val_fold), (
            f"CRITICAL LEAKAGE: fold == {val_fold} molecule present in train_mols!"
        )

        # Mass-sorted index of all training molecules for fast hard-isomer cluster sampling
        mass_order = np.argsort(self.train_masses, kind="mergesort")
        self.mass_sorted_mols = self.train_mols[mass_order]
        self.mass_sorted_is_np = self.train_is_np[mass_order]
        self.np_positions = np.where(self.mass_sorted_is_np)[0].astype(np.int32)
        self.e180_positions = np.where(~self.mass_sorted_is_np)[0].astype(np.int32)


class MassClusteredBagIterableDataset(IterableDataset):
    """Yields pre-collated local batches of B_local molecules with mass-clustered hard negatives.

    Every global DDP batch of (world_size * B_local) molecules is constructed deterministically
    from (seed, epoch, step) so that:
      - All (world_size * B_local) molecules across all GPUs are STRICTLY UNIQUE (zero false negatives).
      - ~65% are natural-product library molecules and ~35% are enveda-180 timsTOF molecules.
      - Molecules come in tight mass-matched isomer clusters (within ~±10 ppm to ±1 Da) so global
        InfoNCE directly trains hard isomer discrimination!
      - Each molecule gets a stochastic spectrum bag: 25% single-spectrum, 75% multi-spectrum (2..8),
        with host-confirmed -0.00054858 Da electron-mass fix on positive enveda-180 + mild peak aug.
    """

    def __init__(
        self,
        store: PackedDataStore,
        rank: int,
        world_size: int,
        batch_local: int,
        steps_per_epoch: int,
        np_frac: float = 0.65,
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
        self.np_frac = np_frac
        self.max_bag = max_bag
        self.single_spec_prob = single_spec_prob
        self.seed = seed
        self.epoch_shared = mp.Value("i", 0)

    def set_epoch(self, epoch: int) -> None:
        self.epoch_shared.value = int(epoch)

    def _sample_global_mol_batch(self, rng: np.random.Generator) -> np.ndarray:
        """Build a global batch of `batch_global` strictly unique, mass-clustered, NP-balanced mol_idxs."""
        st = self.store
        n_total = len(st.mass_sorted_mols)
        bg = self.batch_global

        cluster_size = 16
        n_clusters = max(1, bg // cluster_size)
        n_np_clusters = int(round(n_clusters * self.np_frac))
        n_e180_clusters = n_clusters - n_np_clusters

        np_anchors = rng.choice(st.np_positions, size=n_np_clusters, replace=False)
        e180_anchors = rng.choice(st.e180_positions, size=n_e180_clusters, replace=False)
        anchors = np.concatenate([np_anchors, e180_anchors])

        chosen_pos: list[int] = []
        seen: set[int] = set()
        for anc in anchors:
            a = int(anc)
            # Half ultra-tight isomer window (+/- 10 neighbors), half near-mass (+/- 32 neighbors)
            lo = max(0, a - 28)
            hi = min(n_total, a + 29)
            cand = np.arange(lo, hi, dtype=np.int32)
            # Prefer immediate neighbors around anchor
            rng.shuffle(cand)
            # Ensure anchor itself is included first
            if a not in seen:
                seen.add(a)
                chosen_pos.append(a)
            added = 1
            for p in cand:
                pi = int(p)
                if pi not in seen:
                    seen.add(pi)
                    chosen_pos.append(pi)
                    added += 1
                    if added >= cluster_size:
                        break
                if len(chosen_pos) >= bg:
                    break
            if len(chosen_pos) >= bg:
                break

        # Top up if deduplication left any shortfall
        while len(chosen_pos) < bg:
            use_np = rng.random() < self.np_frac
            pool = st.np_positions if use_np else st.e180_positions
            p = int(pool[rng.integers(0, len(pool))])
            if p not in seen:
                seen.add(p)
                chosen_pos.append(p)

        chosen_arr = np.array(chosen_pos[:bg], dtype=np.int32)
        rng.shuffle(chosen_arr)
        return st.mass_sorted_mols[chosen_arr]

    def _build_local_batch(self, mol_idxs: np.ndarray, rng: np.random.Generator) -> dict[str, Any]:
        st = self.store
        B = len(mol_idxs)

        spec_ids_list: list[int] = []
        bag_mol_list: list[int] = []
        bag_slot_list: list[int] = []
        max_slot = 1

        for bi in range(B):
            m = int(mol_idxs[bi])
            s0, s1 = int(st.mol_spec_offsets[m]), int(st.mol_spec_offsets[m + 1])
            s_all = st.mol_spec_indices[s0:s1]
            # Filter non-empty peaks
            s_valid = s_all[st.n_peaks[s_all] > 0]
            n_avail = len(s_valid)
            if n_avail == 1 or rng.random() < self.single_spec_prob:
                chosen = [int(s_valid[rng.integers(0, n_avail)])]
            else:
                k_max = min(self.max_bag, n_avail)
                k = int(rng.integers(2, k_max + 1))
                # Encourage polarity diversity when molecule has both pos and neg spectra
                if n_avail > k:
                    pols = st.polarity[s_valid]
                    pos_s = s_valid[pols == 1]
                    neg_s = s_valid[pols == 0]
                    if len(pos_s) > 0 and len(neg_s) > 0:
                        k_neg = min(len(neg_s), max(1, int(rng.integers(1, k))))
                        k_pos = min(len(pos_s), k - k_neg)
                        if k_pos + k_neg < k:
                            k_neg = min(len(neg_s), k - k_pos)
                        c_pos = rng.choice(pos_s, size=k_pos, replace=False)
                        c_neg = rng.choice(neg_s, size=k_neg, replace=False)
                        chosen = np.concatenate([c_pos, c_neg]).tolist()
                    else:
                        chosen = rng.choice(s_valid, size=k, replace=False).tolist()
                else:
                    chosen = s_valid.tolist()
            if len(chosen) > max_slot:
                max_slot = len(chosen)
            for slot_i, sid in enumerate(chosen):
                spec_ids_list.append(int(sid))
                bag_mol_list.append(bi)
                bag_slot_list.append(slot_i)

        s_arr = np.array(spec_ids_list, dtype=np.int64)
        N = len(s_arr)

        peak_mz = np.array(st.peak_mz[s_arr], dtype=np.float32, copy=True)
        peak_int = np.array(st.peak_int[s_arr], dtype=np.float32, copy=True)
        n_peaks = np.array(st.n_peaks[s_arr], dtype=np.int16, copy=True)
        precursor_mz = np.array(st.precursor_mz[s_arr], dtype=np.float32, copy=True)
        adduct_id = np.array(st.adduct_id[s_arr], dtype=np.int16, copy=True)
        polarity = np.array(st.polarity[s_arr], dtype=np.int8, copy=True)
        ce_ev = np.array(st.ce_ev[s_arr], dtype=np.float32, copy=True)
        ce_is_merged = np.array(st.ce_is_merged[s_arr], dtype=np.int8, copy=True)
        ce_min = np.array(st.ce_min[s_arr], dtype=np.float32, copy=True)
        ce_max = np.array(st.ce_max[s_arr], dtype=np.float32, copy=True)
        inst_id = np.array(st.inst_id[s_arr], dtype=np.int8, copy=True)
        lib_id = np.array(st.lib_id[s_arr], dtype=np.int8, copy=True)
        base_peak_log = np.array(st.base_peak_log[s_arr], dtype=np.float32, copy=True)

        # Host-confirmed -0.00054858 Da electron-mass fix on positive Enveda timsTOF spectra
        # (covers both enveda-180 [lib_id=1] and enveda-np-examples [lib_id=2] when val_fold > 0)
        e180_pos = ((lib_id == ENVEDA180_LIB_ID) | (lib_id == ENVEDA_NP_LIB_ID)) & (polarity == 1)
        if np.any(e180_pos):
            precursor_mz[e180_pos] -= ELECTRON_MASS
            pmz_sub = peak_mz[e180_pos]
            nz = pmz_sub > 0.0
            pmz_sub[nz] -= ELECTRON_MASS
            peak_mz[e180_pos] = pmz_sub

        # Physically realistic mild training augmentation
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

        # 4) Mild low-intensity peak dropout (10% of peaks with int < 0.1 on 40% of spectra)
        drop_spec = rng.random(N) < 0.40
        if np.any(drop_spec):
            sub_int = peak_int[drop_spec]
            sub_mz = peak_mz[drop_spec]
            can_drop = (sub_int > 0.0) & (sub_int < 0.10) & (rng.random(sub_int.shape) < 0.10)
            # Never zero out all peaks of a spectrum
            n_rem = ((sub_int > 0.0) & (~can_drop)).sum(axis=1)
            can_drop[n_rem == 0] = False
            sub_int[can_drop] = 0.0
            sub_mz[can_drop] = 0.0
            peak_int[drop_spec] = sub_int
            peak_mz[drop_spec] = sub_mz
            n_peaks[drop_spec] = (sub_int > 0.0).sum(axis=1).astype(np.int16)

        fp_packed = np.array(st.mol_fp_packed[mol_idxs], dtype=np.uint8, copy=True)
        mol_exact_mass = np.array(st.mol_exact_mass[mol_idxs], dtype=np.float32, copy=True)
        mol_formula_feat = np.array(st.mol_formula_feat[mol_idxs], dtype=np.float32, copy=True)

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

        # Partition steps across workers deterministically
        epoch_now = int(self.epoch_shared.value)
        for step in range(worker_id, self.steps_per_epoch, num_workers):
            # Shared global RNG per (epoch, step) across all ranks -> guarantees 100% disjoint shards
            step_seed = self.seed + epoch_now * 1_000_003 + step * 97
            global_rng = np.random.default_rng(step_seed)
            global_mols = self._sample_global_mol_batch(global_rng)

            # Take this rank's disjoint slice of B_local molecules
            start = self.rank * self.batch_local
            local_mols = global_mols[start : start + self.batch_local]

            # Per-rank RNG for spectrum bag sampling & augmentation
            local_rng = np.random.default_rng(step_seed + (self.rank + 1) * 31337)
            yield self._build_local_batch(local_mols, local_rng)


# ==============================================================================
# Validation Helpers: Eval Split Loader, Candidate FP Cache & Full Class-2 MRR@25
# ==============================================================================
def load_eval_split_tensors(
    bname: str,
    device: torch.device,
    apply_timstof_pos_efix: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load an identically-packed validation/test split into GPU tensors."""
    d = os.path.join(PACKED_DIR, bname)
    meta = json.load(open(os.path.join(d, "eval_meta.json")))
    peak_mz = np.load(os.path.join(d, "peak_mz.npy")).astype(np.float32)
    peak_int = np.load(os.path.join(d, "peak_int.npy")).astype(np.float32)
    n_peaks = np.load(os.path.join(d, "n_peaks.npy")).astype(np.int16)
    precursor_mz = np.load(os.path.join(d, "precursor_mz.npy")).astype(np.float32)
    adduct_id = np.load(os.path.join(d, "adduct_id.npy")).astype(np.int16)
    polarity = np.load(os.path.join(d, "polarity.npy")).astype(np.int8)
    ce_ev = np.load(os.path.join(d, "ce_ev.npy")).astype(np.float32)
    ce_is_merged = np.load(os.path.join(d, "ce_is_merged.npy")).astype(np.int8)
    ce_min = np.load(os.path.join(d, "ce_min.npy")).astype(np.float32)
    ce_max = np.load(os.path.join(d, "ce_max.npy")).astype(np.float32)
    inst_id = np.load(os.path.join(d, "inst_id.npy")).astype(np.int8)
    base_peak_log = np.load(os.path.join(d, "base_peak_log.npy")).astype(np.float32)
    offsets = np.load(os.path.join(d, "mol_spec_offsets.npy"))
    indices = np.load(os.path.join(d, "mol_spec_indices.npy"))

    # Apply the exact same -0.00054858 Da fix on positive Enveda timsTOF spectra
    if apply_timstof_pos_efix:
        tt_pos = (inst_id == 1) & (polarity == 1)
        if np.any(tt_pos):
            precursor_mz[tt_pos] -= ELECTRON_MASS
            pmz_sub = peak_mz[tt_pos]
            nz = pmz_sub > 0.0
            pmz_sub[nz] -= ELECTRON_MASS
            peak_mz[tt_pos] = pmz_sub

    n_mols = int(meta["n_mols"])
    bag_mol_list: list[int] = []
    bag_slot_list: list[int] = []
    spec_order: list[int] = []
    max_bag = 1
    for m in range(n_mols):
        s_ids = indices[offsets[m] : offsets[m + 1]]
        if len(s_ids) > max_bag:
            max_bag = len(s_ids)
        for slot_i, sid in enumerate(s_ids):
            spec_order.append(int(sid))
            bag_mol_list.append(m)
            bag_slot_list.append(slot_i)

    ord_arr = np.array(spec_order, dtype=np.int64)
    batch = {
        "peak_mz": torch.from_numpy(peak_mz[ord_arr]).to(device),
        "peak_int": torch.from_numpy(peak_int[ord_arr]).to(device),
        "n_peaks": torch.from_numpy(n_peaks[ord_arr]).to(device),
        "precursor_mz": torch.from_numpy(precursor_mz[ord_arr]).to(device),
        "adduct_id": torch.from_numpy(adduct_id[ord_arr]).to(device),
        "polarity": torch.from_numpy(polarity[ord_arr]).to(device),
        "ce_ev": torch.from_numpy(ce_ev[ord_arr]).to(device),
        "ce_is_merged": torch.from_numpy(ce_is_merged[ord_arr]).to(device),
        "ce_min": torch.from_numpy(ce_min[ord_arr]).to(device),
        "ce_max": torch.from_numpy(ce_max[ord_arr]).to(device),
        "inst_id": torch.from_numpy(inst_id[ord_arr]).to(device),
        "base_peak_log": torch.from_numpy(base_peak_log[ord_arr]).to(device),
        "bag_mol_idx": torch.tensor(bag_mol_list, dtype=torch.long, device=device),
        "bag_slot_idx": torch.tensor(bag_slot_list, dtype=torch.long, device=device),
        "n_mols": n_mols,
        "max_bag": max_bag,
    }
    return batch, meta


def load_or_build_val_candidate_fp_cache() -> dict[str, Any] | None:
    """Compute and cache 8,359-bit FPs + formula feats for all unique candidates in val_candidates.parquet."""
    if not os.path.exists(VAL_CANDS_PATH):
        return None
    if os.path.exists(VAL_CANDS_FP_CACHE):
        try:
            z = np.load(VAL_CANDS_FP_CACHE, allow_pickle=True)
            ik_arr = z["canon_ik14"]
            return {
                "canon_ik14": ik_arr.tolist(),
                "ik_to_row": {str(k): i for i, k in enumerate(ik_arr.tolist())},
                "fp_packed": z["fp_packed"],
                "exact_mass": z["exact_mass"],
                "formula_feat": z["formula_feat"],
            }
        except Exception:
            pass

    from build_fingerprints import compute_fp_packed

    t0 = time.time()
    vc = pl.read_parquet(
        VAL_CANDS_PATH,
        columns=["canon_ik14", "canon_smiles", "exact_mass", "canon_formula"],
    ).unique(subset=["canon_ik14"], keep="first")

    iks = vc["canon_ik14"].to_list()
    smis = vc["canon_smiles"].to_list()
    masses = vc["exact_mass"].to_numpy().astype(np.float32)
    forms = vc["canon_formula"].to_list()

    # Reuse already-computed train FPs whenever canon_ik14 is in unique_canon_mols.parquet!
    um = pl.read_parquet(
        os.path.join(PACKED_DIR, "unique_canon_mols.parquet"),
        columns=["mol_idx", "canon_ik14"],
    )
    train_ik_to_idx = dict(zip(um["canon_ik14"].to_list(), um["mol_idx"].to_list()))
    train_fp = np.load(os.path.join(PACKED_DIR, "mol_fp_packed.npy"), mmap_mode="r")

    n_u = len(iks)
    fp_packed = np.empty((n_u, FP_PACKED_BYTES), dtype=np.uint8)
    todo_idx: list[int] = []
    todo_smi: list[str] = []
    for i, (ik, smi) in enumerate(zip(iks, smis)):
        tr_i = train_ik_to_idx.get(ik)
        if tr_i is not None:
            fp_packed[i] = train_fp[tr_i]
        else:
            todo_idx.append(i)
            todo_smi.append(smi)

    if todo_smi:
        n_workers = min(32, max(1, (os.cpu_count() or 1) // 6))
        pk, n_fail = compute_fp_packed(todo_smi, n_workers=n_workers, chunksize=512)
        fp_packed[np.array(todo_idx, dtype=np.int64)] = pk
    else:
        n_fail = 0

    formula_feat = featurize_formulas(forms)
    tmp_path = VAL_CANDS_FP_CACHE + f".tmp.{os.getpid()}.npz"
    np.savez(
        tmp_path,
        canon_ik14=np.array(iks, dtype=object),
        fp_packed=fp_packed,
        exact_mass=masses,
        formula_feat=formula_feat,
    )
    os.replace(tmp_path, VAL_CANDS_FP_CACHE)
    print(
        f"[eval-cache] Built {VAL_CANDS_FP_CACHE}: {n_u:,} unique candidates "
        f"(reused {n_u - len(todo_smi):,}, computed {len(todo_smi):,}, failed={n_fail}) in {time.time() - t0:.1f}s",
        flush=True,
    )
    return {
        "canon_ik14": iks,
        "ik_to_row": {str(k): i for i, k in enumerate(iks)},
        "fp_packed": fp_packed,
        "exact_mass": masses,
        "formula_feat": formula_feat,
    }


def _zscore_np(x: np.ndarray) -> np.ndarray:
    s = float(x.std())
    if s < 1e-8:
        return np.zeros_like(x)
    return (x - float(x.mean())) / s


def _compute_pool_metrics(
    by_mol: dict[Any, pl.DataFrame],
    mol_ids: list[str],
    modes_by_mol: dict[str, str],
    scores_map: dict[str, np.ndarray],
    same_formula_only: bool = False,
    min_cands: int = 1,
    max_rank: int = 25,
) -> dict[str, Any]:
    """Compute exact MRR@25, Hit@1/5/25, and mode breakdown on ±10ppm or strict same-formula pools."""
    rrs: list[float] = []
    h1s: list[float] = []
    h5s: list[float] = []
    h25s: list[float] = []
    cands_n: list[int] = []
    by_mode: dict[str, list[tuple[float, float]]] = {}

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
            rr = 0.0
            h1 = h5 = h25 = 0.0
        else:
            sc_use = np.where(np.isfinite(sc_use), sc_use, -1e30)
            true_idx = int(np.where(is_true)[0][0])
            true_sc = sc_use[true_idx]
            # Conservative tie-breaking identical to cv_eval / train_dreams_fp
            rank = 1 + int(np.sum(sc_use > true_sc)) + int(np.sum((sc_use == true_sc) & (~is_true)))
            rr = 1.0 / rank if rank <= max_rank else 0.0
            h1 = 1.0 if rank == 1 else 0.0
            h5 = 1.0 if rank <= 5 else 0.0
            h25 = 1.0 if rank <= max_rank else 0.0

        rrs.append(rr)
        h1s.append(h1)
        h5s.append(h5)
        h25s.append(h25)
        cands_n.append(len(sc_use))
        m_lbl = modes_by_mol.get(mid, "unknown")
        by_mode.setdefault(m_lbl, []).append((rr, h1))

    modes_out = {
        m: {
            "n": len(by_mode[m]),
            "mrr25": round(float(np.mean([x[0] for x in by_mode[m]])), 4),
            "hit1": round(float(np.mean([x[1] for x in by_mode[m]])), 4),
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
        "modes": modes_out,
    }


def _select_foldk_split(
    store: PackedDataStore,
    val_fold: int,
    allowed_lib_ids: set[int],
    mode_quotas: dict[str, int],
    min_specs: int,
    max_specs: int,
    prefix: str,
    exclude_mol_idxs: set[int],
    rng: np.random.Generator,
    device: torch.device,
) -> dict[str, Any]:
    """Deterministically sample a leak-free Fold-k eval split mirroring cv_splits.py quotas."""
    fold_mols = np.where(store.mol_fold == val_fold)[0]
    by_mode: dict[str, list[tuple[int, np.ndarray, np.ndarray]]] = {
        "pos_only": [],
        "neg_only": [],
        "dual_mode": [],
    }
    lib_arr = np.array(sorted(allowed_lib_ids), dtype=np.int8)
    add_arr = np.array(sorted(TEST_ADDUCT_IDS), dtype=np.int16)

    for m in fold_mols.tolist():
        if m in exclude_mol_idxs:
            continue
        em = float(store.mol_exact_mass[m])
        if em < 157.0 or em > 1159.0:
            continue
        s0, s1 = int(store.mol_spec_offsets[m]), int(store.mol_spec_offsets[m + 1])
        s_all = store.mol_spec_indices[s0:s1]
        if len(s_all) < min_specs:
            continue
        valid = (
            (store.n_peaks[s_all] > 0)
            & np.isin(store.lib_id[s_all], lib_arr)
            & np.isin(store.adduct_id[s_all], add_arr)
        )
        s_ok = s_all[valid]
        if len(s_ok) < min_specs:
            continue
        pols = store.polarity[s_ok]
        pos_s = s_ok[pols == 1]
        neg_s = s_ok[pols == 0]
        if len(pos_s) > 0 and len(neg_s) > 0:
            by_mode["dual_mode"].append((m, pos_s, neg_s))
        elif len(pos_s) > 0:
            by_mode["pos_only"].append((m, pos_s, neg_s))
        elif len(neg_s) > 0:
            by_mode["neg_only"].append((m, pos_s, neg_s))

    mol_ids: list[str] = []
    mol_idxs: list[int] = []
    modes_by_mol: dict[str, str] = {}
    spec_order: list[int] = []
    bag_mol_list: list[int] = []
    bag_slot_list: list[int] = []
    max_bag = 1

    # Empirical spectrum count distribution matching test/enveda-np (~1..16, med ~3)
    k_choices = np.array([1, 2, 2, 3, 3, 3, 4, 4, 5, 6, 8, 10, 12, 16], dtype=np.int32)
    k_choices = k_choices[(k_choices >= min_specs) & (k_choices <= max_specs)]

    for mode_name in ["pos_only", "dual_mode", "neg_only"]:
        quota = int(mode_quotas.get(mode_name, 0))
        pool = by_mode[mode_name]
        if quota <= 0 or not pool:
            continue
        order = rng.permutation(len(pool))
        n_take = min(quota, len(pool))
        for idx_p in order[:n_take]:
            m, pos_s, neg_s = pool[int(idx_p)]
            mi = len(mol_ids)
            mid = f"{prefix}_{mi:04d}"
            k_tgt = int(k_choices[rng.integers(0, len(k_choices))])
            if mode_name == "dual_mode":
                k_avail = len(pos_s) + len(neg_s)
                k = max(2, min(k_tgt, k_avail, max_specs))
                k_pos = max(1, min(len(pos_s), k // 2))
                k_neg = max(1, min(len(neg_s), k - k_pos))
                if k_pos + k_neg < k:
                    rem = k - (k_pos + k_neg)
                    if len(pos_s) - k_pos >= rem:
                        k_pos += rem
                    elif len(neg_s) - k_neg >= rem:
                        k_neg += rem
                c_pos = rng.choice(pos_s, size=k_pos, replace=False)
                c_neg = rng.choice(neg_s, size=k_neg, replace=False)
                chosen = np.concatenate([c_pos, c_neg]).tolist()
            else:
                s_pool = pos_s if mode_name == "pos_only" else neg_s
                k = max(min_specs, min(k_tgt, len(s_pool), max_specs))
                chosen = rng.choice(s_pool, size=k, replace=False).tolist()

            if len(chosen) > max_bag:
                max_bag = len(chosen)
            mol_ids.append(mid)
            mol_idxs.append(int(m))
            modes_by_mol[mid] = mode_name
            for slot_i, sid in enumerate(chosen):
                spec_order.append(int(sid))
                bag_mol_list.append(mi)
                bag_slot_list.append(slot_i)

    ord_arr = np.array(spec_order, dtype=np.int64)
    peak_mz = np.array(store.peak_mz[ord_arr], dtype=np.float32, copy=True)
    peak_int = np.array(store.peak_int[ord_arr], dtype=np.float32, copy=True)
    n_peaks = np.array(store.n_peaks[ord_arr], dtype=np.int16, copy=True)
    precursor_mz = np.array(store.precursor_mz[ord_arr], dtype=np.float32, copy=True)
    adduct_id = np.array(store.adduct_id[ord_arr], dtype=np.int16, copy=True)
    polarity = np.array(store.polarity[ord_arr], dtype=np.int8, copy=True)
    ce_ev = np.array(store.ce_ev[ord_arr], dtype=np.float32, copy=True)
    ce_is_merged = np.array(store.ce_is_merged[ord_arr], dtype=np.int8, copy=True)
    ce_min = np.array(store.ce_min[ord_arr], dtype=np.float32, copy=True)
    ce_max = np.array(store.ce_max[ord_arr], dtype=np.float32, copy=True)
    inst_id = np.array(store.inst_id[ord_arr], dtype=np.int8, copy=True)
    base_peak_log = np.array(store.base_peak_log[ord_arr], dtype=np.float32, copy=True)

    # Host-confirmed -0.00054858 Da fix on positive Enveda timsTOF spectra
    tt_pos = (inst_id == 1) & (polarity == 1)
    if np.any(tt_pos):
        precursor_mz[tt_pos] -= ELECTRON_MASS
        pmz_sub = peak_mz[tt_pos]
        nz = pmz_sub > 0.0
        pmz_sub[nz] -= ELECTRON_MASS
        peak_mz[tt_pos] = pmz_sub

    batch = {
        "peak_mz": torch.from_numpy(peak_mz).to(device),
        "peak_int": torch.from_numpy(peak_int).to(device),
        "n_peaks": torch.from_numpy(n_peaks).to(device),
        "precursor_mz": torch.from_numpy(precursor_mz).to(device),
        "adduct_id": torch.from_numpy(adduct_id).to(device),
        "polarity": torch.from_numpy(polarity).to(device),
        "ce_ev": torch.from_numpy(ce_ev).to(device),
        "ce_is_merged": torch.from_numpy(ce_is_merged).to(device),
        "ce_min": torch.from_numpy(ce_min).to(device),
        "ce_max": torch.from_numpy(ce_max).to(device),
        "inst_id": torch.from_numpy(inst_id).to(device),
        "base_peak_log": torch.from_numpy(base_peak_log).to(device),
        "bag_mol_idx": torch.tensor(bag_mol_list, dtype=torch.long, device=device),
        "bag_slot_idx": torch.tensor(bag_slot_list, dtype=torch.long, device=device),
        "n_mols": len(mol_ids),
        "max_bag": max_bag,
    }
    return {
        "batch": batch,
        "mol_ids": mol_ids,
        "mol_idxs": np.array(mol_idxs, dtype=np.int64),
        "modes_by_mol": modes_by_mol,
    }


def build_foldk_val_suite(
    store: PackedDataStore,
    val_fold: int,
    device: torch.device,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Build 100% leak-free Fold-k val_fold{k}_np + val_fold{k}_timstof splits & ±10ppm candidate cache."""
    from build_fingerprints import compute_fp_packed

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

    # Strict zero-leak assertion against training canon_ik14s
    train_ik_set = {store.mol_canon_ik14[i] for i in store.train_mols.tolist()}
    for bname, sp in [(np_name, np_split), (tt_name, tt_split)]:
        val_iks = {store.mol_canon_ik14[i] for i in sp["mol_idxs"].tolist()}
        leak = len(val_iks & train_ik_set)
        assert leak == 0, f"CRITICAL LEAKAGE in {bname}: {leak} molecules overlap with train_mols!"

    # Extract ±10 ppm candidate pools from candidate_catalog.parquet (exact cv_eval.py logic)
    cat = pl.read_parquet(
        CATALOG_PATH,
        columns=["canon_ik14", "canon_smiles", "exact_mass", "canon_formula"],
    )
    cat_masses = cat["exact_mass"].to_numpy()
    cat_ik14 = cat["canon_ik14"].to_list()
    cat_smiles = cat["canon_smiles"].to_list()
    cat_form = cat["canon_formula"].to_list()

    unique_cand_idx_set: set[int] = set()
    splits_out: dict[str, dict[str, Any]] = {}

    for bname, sp in [(np_name, np_split), (tt_name, tt_split)]:
        rows_mid: list[str] = []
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
                unique_cand_idx_set.add(ci)
                ik = cat_ik14[ci]
                sf = cat_form[ci] == true_f
                if sf:
                    n_sf += 1
                rows_mid.append(mid)
                rows_ik.append(ik)
                rows_sf.append(sf)
                rows_true.append(ik == true_ik)
            sf_counts.append(n_sf)

        vc_df = pl.DataFrame({
            "molecule_id": pl.Series(rows_mid, dtype=pl.String),
            "canon_ik14": pl.Series(rows_ik, dtype=pl.String),
            "same_formula": pl.Series(rows_sf, dtype=pl.Boolean),
            "is_true": pl.Series(rows_true, dtype=pl.Boolean),
        })
        sp["by_mol"] = vc_df.partition_by("molecule_id", as_dict=True, maintain_order=True)
        splits_out[bname] = sp
        print(
            f"[fold{val_fold}-val] {bname:18s}: n={len(sp['mol_ids'])} mols (leak=0) | "
            f"±10ppm cands mean={np.mean(cand_counts):.1f} med={np.median(cand_counts):.0f} | "
            f"same-formula mean={np.mean(sf_counts):.1f} med={np.median(sf_counts):.0f} "
            f"(n_iso>=2={sum(1 for c in sf_counts if c >= 2)})",
            flush=True,
        )

    # Build or load candidate FP cache: reuse mol_fp_packed + Fold-0 val_candidates_fp_cache first!
    foldk_cache_path = os.path.join(BENCH_DIR, f"val_fold{val_fold}_candidates_fp_cache.npz")
    u_cidx = sorted(unique_cand_idx_set)
    n_u = len(u_cidx)
    u_iks = [cat_ik14[i] for i in u_cidx]

    if os.path.exists(foldk_cache_path):
        try:
            zk = np.load(foldk_cache_path, allow_pickle=True)
            cached_iks = [str(k) for k in zk["canon_ik14"].tolist()]
            if cached_iks == u_iks:
                val_cache = {
                    "canon_ik14": cached_iks,
                    "ik_to_row": {k: i for i, k in enumerate(cached_iks)},
                    "fp_packed": zk["fp_packed"],
                    "exact_mass": zk["exact_mass"],
                    "formula_feat": zk["formula_feat"],
                }
                print(
                    f"[fold{val_fold}-val] Loaded cached {foldk_cache_path} ({n_u:,} unique cands) in {time.time() - t0:.1f}s",
                    flush=True,
                )
                return splits_out, val_cache
        except Exception:
            pass

    u_smis = [cat_smiles[i] for i in u_cidx]
    u_masses = np.array([cat_masses[i] for i in u_cidx], dtype=np.float32)
    u_forms = [cat_form[i] for i in u_cidx]

    train_ik_to_idx = {ik: i for i, ik in enumerate(store.mol_canon_ik14)}
    f0_cache_ik_to_row: dict[str, int] = {}
    f0_cache_fp = None
    if os.path.exists(VAL_CANDS_FP_CACHE):
        z0 = np.load(VAL_CANDS_FP_CACHE, allow_pickle=True)
        f0_cache_fp = z0["fp_packed"]
        f0_cache_ik_to_row = {str(k): i for i, k in enumerate(z0["canon_ik14"].tolist())}

    fp_packed = np.empty((n_u, FP_PACKED_BYTES), dtype=np.uint8)
    todo_idx: list[int] = []
    todo_smi: list[str] = []
    n_reused = 0
    for i, (ik, smi) in enumerate(zip(u_iks, u_smis)):
        tr_i = train_ik_to_idx.get(ik)
        if tr_i is not None:
            fp_packed[i] = store.mol_fp_packed[tr_i]
            n_reused += 1
        elif f0_cache_fp is not None and ik in f0_cache_ik_to_row:
            fp_packed[i] = f0_cache_fp[f0_cache_ik_to_row[ik]]
            n_reused += 1
        else:
            todo_idx.append(i)
            todo_smi.append(smi)

    n_fail = 0
    if todo_smi:
        # Avoid forking after NCCL/CUDA init; use n_workers=1 if DDP is already initialized
        n_workers = 1 if dist.is_initialized() else min(24, max(1, (os.cpu_count() or 1) // 8))
        pk, n_fail = compute_fp_packed(todo_smi, n_workers=n_workers, chunksize=512)
        fp_packed[np.array(todo_idx, dtype=np.int64)] = pk

    formula_feat = featurize_formulas(u_forms)
    tmp_path = foldk_cache_path + f".tmp.{os.getpid()}.npz"
    np.savez(
        tmp_path,
        canon_ik14=np.array(u_iks, dtype=object),
        fp_packed=fp_packed,
        exact_mass=u_masses,
        formula_feat=formula_feat,
    )
    os.replace(tmp_path, foldk_cache_path)
    val_cache = {
        "canon_ik14": u_iks,
        "ik_to_row": {str(k): i for i, k in enumerate(u_iks)},
        "fp_packed": fp_packed,
        "exact_mass": u_masses,
        "formula_feat": formula_feat,
    }
    print(
        f"[fold{val_fold}-val] Built & cached {foldk_cache_path} in {time.time() - t0:.1f}s: "
        f"{n_u:,} unique cands (reused {n_reused:,}, computed {len(todo_smi):,}, failed={n_fail})",
        flush=True,
    )
    return splits_out, val_cache


@torch.no_grad()
def evaluate_model(
    model: Spec2FPPro,
    unpacker: GPUFPUnpacker,
    store: PackedDataStore,
    device: torch.device,
    val_cache: dict[str, Any] | None = None,
    verify_with_rdkit: bool = False,
    save_oof_dir: str | None = None,
    foldk_splits: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run full validation (±10 ppm + strict same-formula MRR@25) on Fold-0 or Fold-k suite."""
    model.eval()
    t0 = time.time()

    # Map canon_ik14 -> train packed FP / mass / formula for fast in-val retrieval & FP metrics
    ik_to_mol_idx = {ik: i for i, ik in enumerate(store.mol_canon_ik14)}

    # Pre-encode all unique candidate embeddings if val_cache is available
    cand_fp_packed_all = None
    cand_emb_all = None
    if val_cache is not None:
        cand_fp_packed_all = val_cache["fp_packed"]  # (N_u, 1045) uint8
        n_u = len(cand_fp_packed_all)
        emb_chunks: list[np.ndarray] = []
        bs = 2048
        for i0 in range(0, n_u, bs):
            i1 = min(n_u, i0 + bs)
            fp_b = unpacker(torch.from_numpy(cand_fp_packed_all[i0:i1]).to(device))
            m_b = torch.from_numpy(val_cache["exact_mass"][i0:i1]).to(device)
            f_b = torch.from_numpy(val_cache["formula_feat"][i0:i1]).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                e_b = model.encode_molecules(fp_b, m_b, f_b)
            emb_chunks.append(e_b.float().cpu().numpy())
        cand_emb_all = np.concatenate(emb_chunks, axis=0)  # (N_u, 512)

    results: dict[str, Any] = {}
    bench_names = list(foldk_splits.keys()) if foldk_splits is not None else VAL_BENCHMARKS
    results["benchmarks"] = bench_names
    import cv_eval

    for bname in bench_names:
        if foldk_splits is not None:
            sp = foldk_splits[bname]
            batch = sp["batch"]
            mol_ids = sp["mol_ids"]
            gt_mol_idxs = sp["mol_idxs"]
            modes_by_mol = sp["modes_by_mol"]
            by_mol_override = sp["by_mol"]
        else:
            batch, meta = load_eval_split_tensors(bname, device=device, apply_timstof_pos_efix=True)
            mol_ids = meta["molecule_ids"]
            gt = pl.read_parquet(os.path.join(BENCH_DIR, f"{bname}_gt.parquet"))
            mid_to_ik = dict(zip(gt["molecule_id"].to_list(), gt["canon_ik14"].to_list()))
            modes_by_mol = dict(zip(gt["molecule_id"].to_list(), gt["mode_group"].to_list()))
            gt_mol_idxs = np.array([ik_to_mol_idx[mid_to_ik[mid]] for mid in mol_ids], dtype=np.int64)
            by_mol_override = None

        n_mols = len(mol_ids)

        # Forward spectra -> FP logits & contrastive embeddings
        t_inf0 = time.time()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            fp_logits, q_spec, _ = model.forward_spectra_to_mol(batch)
        torch.cuda.synchronize(device)
        inf_ms = (time.time() - t_inf0) * 1000.0

        fp_logits_f = fp_logits.float()  # (n_mols, 8359)
        q_spec_f = q_spec.float()        # (n_mols, 512)
        probs = torch.sigmoid(fp_logits_f)
        log_p = F.logsigmoid(fp_logits_f)
        log_1mp = F.logsigmoid(-fp_logits_f)
        ll_weights = (log_p - log_1mp)           # == fp_logits_f mathematically
        ll_const = log_1mp.sum(dim=-1)           # (n_mols,)

        gt_fp_packed = torch.from_numpy(np.array(store.mol_fp_packed[gt_mol_idxs], copy=True)).to(device)
        gt_fp = unpacker(gt_fp_packed)  # (n_mols, 8359)
        gt_mass = torch.from_numpy(store.mol_exact_mass[gt_mol_idxs]).to(device)
        gt_form = torch.from_numpy(store.mol_formula_feat[gt_mol_idxs]).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            gt_m_emb = model.encode_molecules(gt_fp, gt_mass, gt_form).float()

        # 1) FP calibration & accuracy metrics
        val_bce = F.binary_cross_entropy_with_logits(fp_logits_f, gt_fp).item()
        pred_bin = (probs >= 0.5).float()
        tp = (pred_bin * gt_fp).sum().item()
        fp_c = (pred_bin * (1.0 - gt_fp)).sum().item()
        fn_c = ((1.0 - pred_bin) * gt_fp).sum().item()
        micro_f1 = 2.0 * tp / max(2.0 * tp + fp_c + fn_c, 1.0)
        # Morgan r=2 micro-F1 (bits 0..4096)
        tp_m2 = (pred_bin[:, :4096] * gt_fp[:, :4096]).sum().item()
        fp_m2 = (pred_bin[:, :4096] * (1.0 - gt_fp[:, :4096])).sum().item()
        fn_m2 = ((1.0 - pred_bin[:, :4096]) * gt_fp[:, :4096]).sum().item()
        m2_f1 = 2.0 * tp_m2 / max(2.0 * tp_m2 + fp_m2 + fn_m2, 1.0)
        # Soft Tanimoto on all 8359 bits & Morgan r=2
        tani_all = ((probs * gt_fp).sum(dim=-1) / (probs + gt_fp - probs * gt_fp).sum(dim=-1).clamp(min=1e-6)).mean().item()
        tani_m2 = ((probs[:, :4096] * gt_fp[:, :4096]).sum(dim=-1) / (probs[:, :4096] + gt_fp[:, :4096] - probs[:, :4096] * gt_fp[:, :4096]).sum(dim=-1).clamp(min=1e-6)).mean().item()

        # 2) Fast in-validation N-way retrieval MRR (using all molecules in this val split)
        ll_mat = ll_weights @ gt_fp.T + ll_const.unsqueeze(1)  # (n_mols, n_mols)
        cos_mat = q_spec_f @ gt_m_emb.T                        # (n_mols, n_mols)
        diag_ll = ll_mat.diag().unsqueeze(1)
        ranks_ll = (ll_mat > diag_ll).sum(dim=1) + 1
        inval_mrr_ll = (1.0 / ranks_ll.float()).mean().item()
        inval_h1_ll = (ranks_ll == 1).float().mean().item()

        diag_cos = cos_mat.diag().unsqueeze(1)
        ranks_cos = (cos_mat > diag_cos).sum(dim=1) + 1
        inval_mrr_cos = (1.0 / ranks_cos.float()).mean().item()
        inval_h1_cos = (ranks_cos == 1).float().mean().item()

        bench_res: dict[str, Any] = {
            "n_mols": n_mols,
            "inf_ms": round(inf_ms, 2),
            "val_bce": round(val_bce, 5),
            "micro_f1": round(micro_f1, 4),
            "morgan_r2_f1": round(m2_f1, 4),
            "soft_tanimoto_all": round(tani_all, 4),
            "soft_tanimoto_m2": round(tani_m2, 4),
            "inval_mrr_ll": round(inval_mrr_ll, 4),
            "inval_h1_ll": round(inval_h1_ll, 4),
            "inval_mrr_cos": round(inval_mrr_cos, 4),
            "inval_h1_cos": round(inval_h1_cos, 4),
        }

        # 3) Full ±10 ppm + Strict Same-Formula MRR@25 on candidate pool
        if val_cache is not None and cand_fp_packed_all is not None and cand_emb_all is not None:
            if by_mol_override is not None:
                by_mol = by_mol_override
            else:
                vc_df = cv_eval.load_val_candidates(bname)
                by_mol = vc_df.partition_by("molecule_id", as_dict=True, maintain_order=True)
            ik_to_row = val_cache["ik_to_row"]

            q_np = q_spec_f.cpu().numpy()

            scores_ll: dict[str, np.ndarray] = {}
            scores_cos: dict[str, np.ndarray] = {}
            scores_fused: dict[str, np.ndarray] = {}
            oof_cand_rows: list[tuple[str, str, float, float, float]] = []

            t_score0 = time.time()
            for mi, mid in enumerate(mol_ids):
                mdf = by_mol.get((mid,))
                if mdf is None or len(mdf) == 0:
                    continue
                c_iks = mdf["canon_ik14"].to_list()
                row_ids = np.array([ik_to_row[k] for k in c_iks], dtype=np.int64)

                # Unpack candidate FPs on GPU for blazing-fast exact Bernoulli LL
                c_fp_t = unpacker(torch.from_numpy(cand_fp_packed_all[row_ids]).to(device))
                s_ll = (c_fp_t @ ll_weights[mi] + ll_const[mi]).cpu().numpy().astype(np.float64)
                s_cos = (cand_emb_all[row_ids] @ q_np[mi]).astype(np.float64)
                s_fuse = 0.65 * _zscore_np(s_ll) + 0.35 * _zscore_np(s_cos)

                scores_ll[mid] = s_ll
                scores_cos[mid] = s_cos
                scores_fused[mid] = s_fuse

                if save_oof_dir is not None:
                    for k, v1, v2, v3 in zip(c_iks, s_ll, s_cos, s_fuse):
                        oof_cand_rows.append((mid, k, float(v1), float(v2), float(v3)))

            torch.cuda.synchronize(device)
            score_ms = (time.time() - t_score0) * 1000.0
            bench_res["cand_score_ms"] = round(score_ms, 2)

            for tag, smap in [("ll", scores_ll), ("cos", scores_cos), ("fused", scores_fused)]:
                if by_mol_override is not None:
                    bench_res[f"cand_{tag}"] = _compute_pool_metrics(
                        by_mol, mol_ids, modes_by_mol, smap, same_formula_only=False, min_cands=1, max_rank=25
                    )
                else:
                    ev = cv_eval.evaluate_reranker_scores(
                        bname, smap, max_rank=25, verify_with_rdkit=verify_with_rdkit
                    )
                    modes = ev.get("strata", {}).get("mode", {})
                    classes = ev.get("strata", {}).get("class", {})
                    bench_res[f"cand_{tag}"] = {
                        "mrr25": round(ev["mrr_at_25"], 4),
                        "hit1": round(ev["hit_at_1"], 4),
                        "hit5": round(ev["hit_at_5"], 4),
                        "hit25": round(ev["hit_at_25"], 4),
                        "modes": {
                            m: {
                                "n": int(modes[m]["n"]),
                                "mrr25": round(modes[m]["mrr_at_25"], 4),
                                "hit1": round(modes[m]["hit_at_1"], 4),
                            }
                            for m in ["pos_only", "neg_only", "dual_mode"]
                            if m in modes
                        },
                        "class2_novel": {
                            "n": int(classes["class2_novel_vs_fold_ne0"]["n"]),
                            "mrr25": round(classes["class2_novel_vs_fold_ne0"]["mrr_at_25"], 4),
                            "hit1": round(classes["class2_novel_vs_fold_ne0"]["hit_at_1"], 4),
                        }
                        if "class2_novel_vs_fold_ne0" in classes
                        else None,
                    }

                # Strict same-formula MRR@25 (both all mols and >=2 isomer subset)
                bench_res[f"sf_all_{tag}"] = _compute_pool_metrics(
                    by_mol, mol_ids, modes_by_mol, smap, same_formula_only=True, min_cands=1, max_rank=25
                )
                bench_res[f"sf_iso_{tag}"] = _compute_pool_metrics(
                    by_mol, mol_ids, modes_by_mol, smap, same_formula_only=True, min_cands=2, max_rank=25
                )

            if save_oof_dir is not None and oof_cand_rows:
                oof_df = pl.DataFrame(
                    oof_cand_rows,
                    schema={
                        "molecule_id": pl.String,
                        "canon_ik14": pl.String,
                        "score_ll": pl.Float32,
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


# ==============================================================================
# EMA Helper
# ==============================================================================
class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.998) -> None:
        self.decay = decay
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module, step: int) -> None:
        # Warm up decay early so EMA tracks rapidly in epochs 1-2
        d = min(self.decay, (1.0 + step) / (10.0 + step))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1.0 - d)
            else:
                v.copy_(msd[k])


# ==============================================================================
# Main DDP Training Loop
# ==============================================================================
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Spec2FP-Pro with 4-GPU DDP")
    p.add_argument("--val-fold", type=int, default=0)
    p.add_argument("--out-dir", type=str, default="/workspace/casmi26/checkpoints/spec2fp_pro/fold0")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--steps-per-epoch", type=int, default=400)
    p.add_argument("--batch-local", type=int, default=512, help="Molecules per GPU (x4 GPUs = 2048 global)")
    p.add_argument("--max-bag", type=int, default=8)
    p.add_argument("--single-spec-prob", type=float, default=0.25)
    p.add_argument("--np-frac", type=float, default=0.65)
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--n-heads", type=int, default=8)
    p.add_argument("--d-ff", type=int, default=1536)
    p.add_argument("--n-spec-layers", type=int, default=8)
    p.add_argument("--n-mol-layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--weight-decay", type=float, default=0.02)
    p.add_argument("--ema-decay", type=float, default=0.998)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--w-fp", type=float, default=1.0)
    p.add_argument("--w-aux-spec", type=float, default=0.20)
    p.add_argument("--w-contrast", type=float, default=0.06, help="Scale on InfoNCE (note InfoNCE ~ 2-7 vs BCE ~ 0.1-0.25)")
    p.add_argument("--bit-weight-alpha", type=float, default=0.30, help="Symmetric per-bit variance weight exponent")
    p.add_argument("--eval-every", type=int, default=2)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--smoke-test", action="store_true", help="Run 10-step speed/VRAM smoke test and exit")
    return p.parse_args()


def _collate_passthrough(batch_list: list[dict[str, Any]]) -> dict[str, Any]:
    return batch_list[0]


def format_eval_log(epoch: int, ev: dict[str, Any]) -> str:
    lines = [f"--- Validation Epoch {epoch} (total {ev['eval_total_s']:.1f}s) ---"]
    for b in ev.get("benchmarks", VAL_BENCHMARKS):
        r = ev[b]
        base = (
            f"  {b:18s} | BCE={r['val_bce']:.4f} F1={r['micro_f1']:.4f} M2F1={r['morgan_r2_f1']:.4f} "
            f"Tani={r['soft_tanimoto_all']:.4f} | InValMRR LL={r['inval_mrr_ll']:.4f}(H1={r['inval_h1_ll']:.3f}) "
            f"Cos={r['inval_mrr_cos']:.4f}(H1={r['inval_h1_cos']:.3f}) | inf={r['inf_ms']:.1f}ms"
        )
        lines.append(base)
        if "cand_fused" in r:
            cf = r["cand_fused"]
            cl = r["cand_ll"]
            cc = r["cand_cos"]
            m_str = " ".join(
                f"{m}={cf['modes'][m]['mrr25']:.4f}(n={cf['modes'][m]['n']})"
                for m in ["pos_only", "neg_only", "dual_mode"]
                if m in cf["modes"]
            )
            lines.append(
                f"    -> ±10ppm MRR@25: FUSED={cf['mrr25']:.4f} (H1={cf['hit1']:.4f} H5={cf['hit5']:.4f} H25={cf['hit25']:.4f}) | "
                f"LL={cl['mrr25']:.4f} (H1={cl['hit1']:.4f}) | COS={cc['mrr25']:.4f} (H1={cc['hit1']:.4f}) | "
                f"{m_str} | score={r['cand_score_ms']:.0f}ms"
            )
        if "sf_all_fused" in r:
            sff = r["sf_all_fused"]
            sfl = r["sf_all_ll"]
            sfc = r["sf_all_cos"]
            sif = r["sf_iso_fused"]
            sil = r["sf_iso_ll"]
            sic = r["sf_iso_cos"]
            lines.append(
                f"    -> SameForm MRR@25 (all n={sff['n_mols']}): FUSED={sff['mrr25']:.4f} (H1={sff['hit1']:.4f}) | "
                f"LL={sfl['mrr25']:.4f} (H1={sfl['hit1']:.4f}) | COS={sfc['mrr25']:.4f} (H1={sfc['hit1']:.4f}) || "
                f"StrictIso (>=2 n={sif['n_mols']}): FUSED={sif['mrr25']:.4f} (H1={sif['hit1']:.4f}) | "
                f"LL={sil['mrr25']:.4f} | COS={sic['mrr25']:.4f}"
            )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()

    # DDP setup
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

    # Enable TF32 + fast matmul / FlashAttention SDPA
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    torch.manual_seed(SEED + rank + args.val_fold * 101)
    np.random.seed(SEED + rank + args.val_fold * 101)

    if rank == 0:
        os.makedirs(args.out_dir, exist_ok=True)
        print(
            f"[init] Spec2FP-Pro DDP | val_fold={args.val_fold} | world_size={world_size} | "
            f"device={torch.cuda.get_device_name(local_rank)} | "
            f"batch_local={args.batch_local} (global={args.batch_local * world_size}) | "
            f"epochs={args.epochs} x {args.steps_per_epoch} steps = {args.epochs * args.steps_per_epoch:,} steps",
            flush=True,
        )

    # Load packed data store
    t_load = time.time()
    store = PackedDataStore(PACKED_DIR, val_fold=args.val_fold)
    adduct_mult, adduct_off, adduct_chg, adduct_vocab_size = build_adduct_tables(PACKED_DIR)
    if rank == 0:
        print(
            f"[data] Loaded PackedDataStore in {time.time() - t_load:.2f}s | "
            f"Fold!={args.val_fold} train mols={len(store.train_mols):,} "
            f"(NP={int(store.train_is_np.sum()):,}, e180/other={int((~store.train_is_np).sum()):,}, "
            f"enveda_np_in_train={store.n_enveda_np_in_train}) | "
            f"adduct_vocab={adduct_vocab_size}",
            flush=True,
        )

    # Symmetric per-bit variance weights: preserves 100% exact Bernoulli probability calibration!
    # w_b = clamp((f_b*(1-f_b) + 1e-4)^(-alpha), 0.5, 4.0), normalized to mean 1.0
    bf = store.mol_bit_freqs.astype(np.float64)
    var_b = bf * (1.0 - bf)
    w_bits = np.clip(np.power(var_b + 1e-4, -args.bit_weight_alpha), 0.5, 4.0)
    # Zero out constant-zero bits (if any) from skewing loss, or keep gentle weight 0.5
    w_bits[bf <= 0.0] = 0.5
    w_bits = (w_bits / w_bits.mean()).astype(np.float32)
    bit_weights_t = torch.from_numpy(w_bits).to(device)

    # Build model
    model = Spec2FPPro(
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
        init_bit_freqs=store.mol_bit_freqs,
    ).to(device)
    unpacker = GPUFPUnpacker().to(device)

    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if rank == 0:
        print(
            f"[model] Spec2FP-Pro: {n_params/1e6:.2f}M params ({n_trainable/1e6:.2f}M trainable, "
            f"~{n_params*2/1e6:.1f} MB in fp16)",
            flush=True,
        )

    ema = ModelEMA(model, decay=args.ema_decay) if rank == 0 else None

    if distributed:
        ddp_model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)
    else:
        ddp_model = model

    # Optimizer: AdamW with no weight decay on norms, biases, embeddings, logit_scale
    decay_params = []
    no_decay_params = []
    for name, p in ddp_model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or name.endswith(".bias") or "norm" in name or "emb" in name or "logit_scale" in name or "token" in name:
            no_decay_params.append(p)
        else:
            decay_params.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": args.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=args.lr,
        betas=(0.9, 0.95),
        fused=True,
    )

    total_steps = args.epochs * args.steps_per_epoch

    def get_lr(step: int) -> float:
        if step < args.warmup_steps:
            return args.lr * float(step + 1) / float(max(1, args.warmup_steps))
        prog = float(step - args.warmup_steps) / float(max(1, total_steps - args.warmup_steps))
        prog = min(max(prog, 0.0), 1.0)
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))

    # Dataset & DataLoader
    dataset = MassClusteredBagIterableDataset(
        store=store,
        rank=rank,
        world_size=world_size,
        batch_local=args.batch_local,
        steps_per_epoch=12 if args.smoke_test else args.steps_per_epoch,
        np_frac=args.np_frac,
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

    # Save config on rank 0
    config_dict = vars(args).copy()
    config_dict.update({
        "n_params": n_params,
        "adduct_vocab_size": adduct_vocab_size,
        "n_train_mols": len(store.train_mols),
        "n_enveda_np_in_train": store.n_enveda_np_in_train,
        "world_size": world_size,
    })
    if rank == 0 and not args.smoke_test:
        with open(os.path.join(args.out_dir, "config.json"), "w") as f:
            json.dump(config_dict, f, indent=2)

    val_cache: dict[str, Any] | None = None
    foldk_splits: dict[str, dict[str, Any]] | None = None
    using_cand_metric = False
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

        ep_loss = 0.0
        ep_fp = 0.0
        ep_aux = 0.0
        ep_ctr = 0.0
        ep_acc = 0.0
        ep_specs = 0
        n_steps = 0

        for batch in loader:
            lr_now = get_lr(global_step)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            # Move batch to GPU
            gpu_batch: dict[str, Any] = {}
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    gpu_batch[k] = v.to(device, non_blocking=True)
                else:
                    gpu_batch[k] = v

            fp_bits = unpacker(gpu_batch["fp_packed"])  # (B, 8359) float32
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

            # Compute losses in float32 for numerical stability & exact calibration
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

            loss = args.w_fp * loss_fp + args.w_aux_spec * loss_aux + args.w_contrast * loss_ctr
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
            ep_specs += n_specs
            n_steps += 1

            if rank == 0 and (args.smoke_test or n_steps % 100 == 0):
                dt = time.time() - t_ep
                sps = n_steps / max(dt, 1e-6)
                mem_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
                print(
                    f"[ep {epoch:02d}/{n_epochs_run:02d} | step {n_steps:4d}/{dataset.steps_per_epoch}] "
                    f"loss={ep_loss/n_steps:.4f} (fp={ep_fp/n_steps:.4f} aux={ep_aux/n_steps:.4f} "
                    f"ctr={ep_ctr/n_steps:.3f} acc={ep_acc/n_steps:.3f} tau={1.0/scale.item():.4f}) | "
                    f"lr={lr_now:.2e} | {sps:.2f} it/s | avg_specs/mol={ep_specs/(n_steps*args.batch_local):.2f} | "
                    f"peak_vram={mem_gb:.2f}GB",
                    flush=True,
                )

        dt_ep = time.time() - t_ep
        if rank == 0:
            mem_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
            print(
                f"=== Epoch {epoch:02d}/{n_epochs_run:02d} done in {dt_ep:.1f}s ({n_steps/max(dt_ep,1e-6):.2f} it/s) | "
                f"loss={ep_loss/n_steps:.4f} fp={ep_fp/n_steps:.4f} aux={ep_aux/n_steps:.4f} "
                f"ctr={ep_ctr/n_steps:.3f} ctr_acc={ep_acc/n_steps:.3f} peak_vram={mem_gb:.2f}GB ===",
                flush=True,
            )

        if args.smoke_test:
            break

        # Periodic validation on rank 0 (EMA weights)
        do_eval = (epoch % args.eval_every == 0) or (epoch == n_epochs_run) or (epoch == 1)
        if do_eval:
            if distributed:
                dist.barrier()
            if rank == 0:
                if args.val_fold == 0:
                    if val_cache is None and os.path.exists(VAL_CANDS_PATH):
                        val_cache = load_or_build_val_candidate_fp_cache()
                else:
                    if foldk_splits is None:
                        foldk_splits, val_cache = build_foldk_val_suite(store, args.val_fold, device)

                ev = evaluate_model(
                    model=ema.ema,
                    unpacker=unpacker,
                    store=store,
                    device=device,
                    val_cache=val_cache,
                    verify_with_rdkit=False,
                    save_oof_dir=None,
                    foldk_splits=foldk_splits,
                )
                print(format_eval_log(epoch, ev), flush=True)

                # Compute composite selection metric
                if args.val_fold == 0:
                    has_cand = "cand_fused" in ev["val_enveda_np"]
                    if has_cand:
                        comp = (
                            0.50 * ev["val_enveda_np"]["cand_fused"]["mrr25"]
                            + 0.35 * ev["val_fold0_np"]["cand_fused"]["mrr25"]
                            + 0.15 * ev["val_fold0_timstof"]["cand_fused"]["mrr25"]
                        )
                        if not using_cand_metric:
                            using_cand_metric = True
                            best_score = -1.0  # Switch cleanly to exact ±10ppm candidate MRR@25
                    else:
                        comp = (
                            0.50 * ev["val_enveda_np"]["inval_mrr_ll"]
                            + 0.35 * ev["val_fold0_np"]["inval_mrr_ll"]
                            + 0.15 * ev["val_fold0_timstof"]["inval_mrr_ll"]
                        )
                else:
                    b_np = f"val_fold{args.val_fold}_np"
                    b_tt = f"val_fold{args.val_fold}_timstof"
                    has_cand = "cand_fused" in ev[b_np]
                    if has_cand:
                        comp = (
                            0.70 * ev[b_np]["cand_fused"]["mrr25"]
                            + 0.30 * ev[b_tt]["cand_fused"]["mrr25"]
                        )
                        if not using_cand_metric:
                            using_cand_metric = True
                            best_score = -1.0
                    else:
                        comp = 0.70 * ev[b_np]["inval_mrr_ll"] + 0.30 * ev[b_tt]["inval_mrr_ll"]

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
                    "using_cand_metric": has_cand,
                    "eval": ev,
                }
                history.append(rec)
                with open(os.path.join(args.out_dir, "history.json"), "w") as f:
                    json.dump(history, f, indent=2)

                # Save latest EMA checkpoint
                ckpt_payload = {
                    "epoch": epoch,
                    "global_step": global_step,
                    "composite_score": comp,
                    "config": config_dict,
                    "state_dict": {k: v.cpu() for k, v in ema.ema.state_dict().items()},
                }
                torch.save(ckpt_payload, os.path.join(args.out_dir, "last_ema.pt"))

                if comp > best_score:
                    best_score = comp
                    best_epoch = epoch
                    torch.save(ckpt_payload, os.path.join(args.out_dir, "best_ema.pt"))
                    # Also save compact fp16 inference weights for Kaggle T4
                    fp16_sd = {
                        k: (v.half().cpu() if v.is_floating_point() else v.cpu())
                        for k, v in ema.ema.state_dict().items()
                    }
                    torch.save({"config": config_dict, "state_dict": fp16_sd}, os.path.join(args.out_dir, "best_ema_fp16.pt"))
                    print(
                        f"  *** NEW BEST EMA @ Epoch {epoch:02d} | composite={comp:.4f} (cand={has_cand}) ***",
                        flush=True,
                    )
            if distributed:
                dist.barrier()

    # Final exact RDKit 2026.03.3 verification + OOF dump + latency benchmark on best EMA checkpoint
    if not args.smoke_test and rank == 0:
        best_path = os.path.join(args.out_dir, "best_ema.pt")
        if os.path.exists(best_path):
            print(f"\n=== FINAL OFFICIAL RDKIT 2026.03.3 EVAL ON BEST EMA (Epoch {best_epoch}) ===", flush=True)
            best_ckpt = torch.load(best_path, map_location=device, weights_only=False)
            ema.ema.load_state_dict(best_ckpt["state_dict"])
            ema.ema.eval()

            if args.val_fold == 0:
                if val_cache is None and os.path.exists(VAL_CANDS_PATH):
                    val_cache = load_or_build_val_candidate_fp_cache()
            else:
                if foldk_splits is None:
                    foldk_splits, val_cache = build_foldk_val_suite(store, args.val_fold, device)

            final_ev = evaluate_model(
                model=ema.ema,
                unpacker=unpacker,
                store=store,
                device=device,
                val_cache=val_cache,
                verify_with_rdkit=(args.val_fold == 0),
                save_oof_dir=args.out_dir,
                foldk_splits=foldk_splits,
            )
            print(format_eval_log(best_epoch, final_ev), flush=True)

            # Test-set inference latency benchmark (400 test molecules + synthetic 5,000 candidates/mol)
            test_batch, test_meta = load_eval_split_tensors("test", device=device, apply_timstof_pos_efix=True)
            # Warmup
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _ = ema.ema.forward_spectra_to_mol(test_batch)
            torch.cuda.synchronize(device)
            t_t0 = time.time()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                test_fp_logits, test_q_spec, _ = ema.ema.forward_spectra_to_mol(test_batch)
            torch.cuda.synchronize(device)
            test_spec_ms = (time.time() - t_t0) * 1000.0

            # Synthetic 400 x 5,000 candidate Bernoulli LL + Cosine scoring benchmark
            fake_cand_fp = torch.randint(0, 2, (5000, FP_TOTAL_BITS), dtype=torch.float16, device=device)
            fake_cand_emb = F.normalize(torch.randn(5000, args.d_model, dtype=torch.float16, device=device), dim=-1)
            q_fp16 = test_fp_logits.half()
            q_emb16 = test_q_spec.half()
            torch.cuda.synchronize(device)
            t_s0 = time.time()
            with torch.no_grad():
                for i in range(test_meta["n_mols"]):
                    _ = fake_cand_fp @ q_fp16[i]
                    _ = fake_cand_emb @ q_emb16[i]
            torch.cuda.synchronize(device)
            cand_400x5k_ms = (time.time() - t_s0) * 1000.0

            # Also save test predictions
            np.savez(
                os.path.join(args.out_dir, "test_preds.npz"),
                molecule_ids=np.array(test_meta["molecule_ids"], dtype=object),
                fp_logits=test_fp_logits.float().cpu().numpy().astype(np.float16),
                q_spec=test_q_spec.float().cpu().numpy().astype(np.float32),
            )

            fp16_size_mb = os.path.getsize(os.path.join(args.out_dir, "best_ema_fp16.pt")) / 1e6
            summary = {
                "best_epoch": best_epoch,
                "best_composite_score": round(best_score, 5),
                "n_params": n_params,
                "fp16_ckpt_mb": round(fp16_size_mb, 2),
                "latency_rtx5090_test_400mols_spec_ms": round(test_spec_ms, 2),
                "latency_rtx5090_400x5000_cand_score_ms": round(cand_400x5k_ms, 2),
                "final_eval": final_ev,
            }
            with open(os.path.join(args.out_dir, "final_summary.json"), "w") as f:
                json.dump(summary, f, indent=2)
            print(
                f"\n[final] Saved best_ema.pt + best_ema_fp16.pt ({fp16_size_mb:.1f} MB) + OOF preds to {args.out_dir}\n"
                f"[latency] RTX 5090: 400 test mols (1,213 spectra) encode = {test_spec_ms:.1f} ms | "
                f"400 x 5,000 cand LL+Cos score = {cand_400x5k_ms:.1f} ms",
                flush=True,
            )

    if distributed:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
