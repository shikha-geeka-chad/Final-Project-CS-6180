#!/usr/bin/env python3
"""UltraMS-FP-Pro: Pretrained Dual-Polarity UltraMS Backbone + Multi-Spectrum All-Polarity FP & Contrastive Trainer.

Wraps the 203.3M-parameter pretrained UltraMS-Unsupervised Transformer (`dsadd4/UltraMS-Unsupervised`,
Apache-2.0, pretrained on 160.6M GNPS/MassIVE experimental MS/MS spectra including 10.8M negative-mode
spectra, 100% NIST-free) in a clean, zero-dependency pure-PyTorch implementation (no `ultrams` or
`transformers` dependency at train/eval/inference time, 0 missing / 0 unexpected backbone keys,
verified <1e-5 parity against official `UltraMS.encode()`):

  1. Exact Pure-PyTorch `UltraMSBackbone` (203.30M active params):
     - Multi-resolution Soft Gaussian m/z codebook (`level0: 200` coarse 0..2000 Da, `level1: 2000` 1-Da,
       `level2: 200` circular mod-1.0 Da, `level3: 200` circular mod-0.1 Da) + 100-code soft intensity
       codebook, computed in float32 for exact sub-mDa mass-defect fidelity under bf16/fp16 autocast!
     - Precursor token (`precursor_mz, 1.1`) + `precursor_type_emb` + `cls_emb` + `pos_emb(152)`.
     - Exact 16-layer Post-Norm BERT encoder (`d_model=1024, n_heads=16, d_ff=4096, GELU, eps=1e-6`)
       accelerated with PyTorch native `F.scaled_dot_product_attention` + optional per-layer gradient
       checkpointing.
  2. Multi-Spectrum All-Polarity Fusion:
     - Applies the host-confirmed `-0.00054858 Da` electron-mass fix on positive `enveda-180` /
       Enveda timsTOF spectra.
     - Zero-initialized Layer-0 metadata conditioning (`meta_to_backbone`) injected into CLS + precursor
       tokens once unfrozen, preserving 100% exact pretrained UltraMS representations at init while
       enabling full 16-layer adduct/polarity/CE/instrument-aware attention during fine-tuning.
     - Fuses UltraMS `h_cls (1024)` + `h_prec (1024)` + `AttnPool(peak_toks) (1024)` + exact implied
       neutral-mass Fourier features + 47-ID adduct/polarity/CE/instrument embeddings -> 512-d.
     - 2-layer Cross-Spectrum Set-Attention Aggregator (`d_head=512, h=8, d_mol_ff=1024`) over
       stochastic molecule bags (25% single-spectrum, 75% multi-spectrum 2..8).
  3. Dual Prediction Heads (100% compatible with Spec2FP-Pro & DreaMS-FP-Pro OOF/test fusion):
     - Head 1: Calibrated 8,359-bit Multi-Paradigm Fingerprint Head (variance-weighted BCE + 0.20x
       auxiliary single-spectrum FP loss).
     - Head 2: 512-d Molecule-Spectrum Contrastive Projection (global DDP AllGather InfoNCE on
       mass-clustered hard-isomer batches).
  4. Differential LR + 1-Epoch Head Warmup + Compact <450 MB FP16 Checkpoint:
     - Epoch 1 freezes `UltraMSBackbone` (`eval()` mode, zero backbone autograd graph) and warms up
       heads at `lr_head=6e-4`.
     - Epochs 2..E unfreeze `UltraMSBackbone` at `lr_backbone=1e-4` with dedicated linear warmup
       + cosine decay + EMA (`0.995`).
     - Saves verified `best_ema_fp16.pt` (<450 MB, `weights_only=True`, `strict=True`, 0 NaN/Inf,
       keeping codebook `centers`/`alpha` in fp32 for exact mDa lookup!).
"""

from __future__ import annotations

import argparse
import datetime
import gc
import json
import math
import os
import sys
import tempfile
import time
from typing import Any

import numpy as np
import polars as pl
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from torch.utils.data import DataLoader

sys.path.insert(0, "/workspace/casmi26/src")
sys.path.insert(0, "/workspace/casmi26/src/models")

from train_spec2fp_pro import (
    BENCH_DIR,
    ELECTRON_MASS,
    FORMULA_DIM,
    FP_PACKED_BYTES,
    FP_TOTAL_BITS,
    MAX_PEAKS,
    PACKED_DIR,
    SEED,
    VAL_BENCHMARKS,
    VAL_CANDS_PATH,
    AttentionPool,
    ExactMassFourierEncoder,
    GPUFPUnpacker,
    MassClusteredBagIterableDataset,
    ModelEMA,
    MolEncoder,
    PackedDataStore,
    RMSNorm,
    TransformerBlock,
    _collate_passthrough,
    _compute_pool_metrics,
    _zscore_np,
    build_adduct_tables,
    build_foldk_val_suite,
    load_eval_split_tensors,
    load_or_build_val_candidate_fp_cache,
    symmetric_infonce_loss,
)

DEFAULT_ULTRAMS_CKPT = "/workspace/casmi26/external/ultrams/unsupervised/model.pt"


# ==============================================================================
# Standalone Zero-Dependency Pure-PyTorch UltraMS Backbone (203.30M Active Params)
# ==============================================================================
class SoftCodebookLookup(nn.Module):
    """Exact UltraMS Gaussian soft codebook lookup, computed in float32 for sub-mDa fidelity."""

    def __init__(
        self,
        num_codes: int,
        d_out: int,
        val_min: float = 0.0,
        val_max: float = 1.0,
        alpha_init: float = 0.1,
        circular: bool = False,
    ) -> None:
        super().__init__()
        self.circular = circular
        self.val_range = float(val_max - val_min)
        self.codebook = nn.Embedding(num_codes, d_out)
        self.register_buffer("centers", torch.linspace(val_min, val_max, num_codes, dtype=torch.float32))
        self.alpha = nn.Parameter(torch.full((num_codes,), alpha_init, dtype=torch.float32))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        orig_dtype = values.dtype
        v = values.float()
        diff = v.unsqueeze(-1) - self.centers.float()
        if self.circular:
            abs_diff = diff.abs()
            diff = torch.minimum(abs_diff, self.val_range - abs_diff)
        weights = torch.softmax(-diff.pow(2) / (self.alpha.float().abs() + 1e-6), dim=-1)
        out = weights @ self.codebook.weight.float()
        return out.to(orig_dtype)


class MultiResolutionMzCodebook(nn.Module):
    def __init__(
        self,
        d_out: int = 512,
        mz_max: float = 2000.0,
        l0_num: int = 200,
        l1_num: int = 2000,
        l2_num: int = 200,
        l3_num: int = 200,
    ) -> None:
        super().__init__()
        d_each = d_out // 4
        d_last = d_out - 3 * d_each
        self.level0 = SoftCodebookLookup(l0_num, d_each, 0.0, mz_max, 100.0, circular=False)
        self.level1 = SoftCodebookLookup(l1_num, d_each, 0.0, mz_max, 1.0, circular=False)
        self.level2 = SoftCodebookLookup(l2_num, d_each, 0.0, 1.0, 0.01, circular=True)
        self.level3 = SoftCodebookLookup(l3_num, d_last, 0.0, 0.1, 0.001, circular=True)

    def forward(self, mz: torch.Tensor) -> torch.Tensor:
        mz_f = mz.float()
        return torch.cat(
            (
                self.level0(mz_f),
                self.level1(mz_f),
                self.level2(torch.fmod(mz_f.abs(), 1.0)),
                self.level3(torch.fmod(mz_f.abs(), 0.1)),
            ),
            dim=-1,
        ).to(mz.dtype)


class CodebookIntensityEmbedding(nn.Module):
    def __init__(self, d_out: int = 512, num_codes: int = 100, alpha_init: float = 0.1) -> None:
        super().__init__()
        self.lookup = SoftCodebookLookup(num_codes, d_out, 0.0, 1.0, alpha_init, circular=False)

    def forward(self, intensity: torch.Tensor) -> torch.Tensor:
        return self.lookup(intensity)


class CodebookPeakEncoder(nn.Module):
    def __init__(
        self,
        d_model: int = 1024,
        mz_dim: int = 512,
        int_dim: int = 512,
        int_num_codes: int = 100,
        mz_max: float = 2000.0,
        coarse_num: int = 2000,
    ) -> None:
        super().__init__()
        self.mz_dim = mz_dim
        self.int_dim = int_dim
        self.mz_codebook = MultiResolutionMzCodebook(mz_dim, mz_max=mz_max, l1_num=coarse_num)
        self.int_codebook = CodebookIntensityEmbedding(int_dim, int_num_codes)
        self.mz_type_emb = nn.Parameter(torch.zeros(mz_dim))
        self.int_type_emb = nn.Parameter(torch.zeros(int_dim))
        self.proj = nn.Linear(mz_dim + int_dim, d_model)

    def forward(self, peaks: torch.Tensor) -> torch.Tensor:
        mz = self.mz_codebook(peaks[..., 0]) + self.mz_type_emb.to(peaks.dtype)
        intensity = self.int_codebook(peaks[..., 1]) + self.int_type_emb.to(peaks.dtype)
        return self.proj(torch.cat((mz, intensity), dim=-1))


class PureBertEmbeddings(nn.Module):
    """Exact match to HuggingFace BertEmbeddings when called with `inputs_embeds` (drops unused word_embeddings)."""

    def __init__(
        self,
        hidden_size: int = 1024,
        max_position_embeddings: int = 152,
        type_vocab_size: int = 2,
        layer_norm_eps: float = 1e-6,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.position_embeddings = nn.Embedding(max_position_embeddings, hidden_size)
        self.token_type_embeddings = nn.Embedding(type_vocab_size, hidden_size)
        self.LayerNorm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.dropout = nn.Dropout(dropout)

    def forward(self, inputs_embeds: torch.Tensor) -> torch.Tensor:
        seq_len = inputs_embeds.shape[1]
        pos_ids = torch.arange(seq_len, device=inputs_embeds.device).unsqueeze(0)
        # token_type_ids is all zeros (exact BertModel default when token_type_ids=None)
        tok_type_emb = self.token_type_embeddings.weight[0].view(1, 1, -1).to(inputs_embeds.dtype)
        x = inputs_embeds + self.position_embeddings(pos_ids).to(inputs_embeds.dtype) + tok_type_emb
        x = self.LayerNorm(x)
        return self.dropout(x)


class PureBertSelfAttention(nn.Module):
    """Exact match to BertSelfAttention accelerated via PyTorch native SDPA / FlashAttention."""

    def __init__(self, hidden_size: int = 1024, num_heads: int = 16, dropout: float = 0.1) -> None:
        super().__init__()
        assert hidden_size % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.dropout_p = float(dropout)
        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)

    def forward(self, hidden_states: torch.Tensor, attn_mask: torch.Tensor | None) -> torch.Tensor:
        bs, seq_len, dim = hidden_states.shape
        q = self.query(hidden_states).view(bs, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.key(hidden_states).view(bs, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.value(hidden_states).view(bs, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=False,
        )
        return y.transpose(1, 2).contiguous().view(bs, seq_len, dim)


class PureBertSelfOutput(nn.Module):
    def __init__(self, hidden_size: int = 1024, layer_norm_eps: float = 1e-6, dropout: float = 0.1) -> None:
        super().__init__()
        self.dense = nn.Linear(hidden_size, hidden_size)
        self.LayerNorm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.dropout = nn.Dropout(dropout)

    def forward(self, hidden_states: torch.Tensor, input_tensor: torch.Tensor) -> torch.Tensor:
        h = self.dropout(self.dense(hidden_states))
        return self.LayerNorm(h + input_tensor)


class PureBertAttention(nn.Module):
    def __init__(
        self, hidden_size: int = 1024, num_heads: int = 16, layer_norm_eps: float = 1e-6, dropout: float = 0.1
    ) -> None:
        super().__init__()
        self.self = PureBertSelfAttention(hidden_size, num_heads, dropout)
        self.output = PureBertSelfOutput(hidden_size, layer_norm_eps, dropout)

    def forward(self, hidden_states: torch.Tensor, attn_mask: torch.Tensor | None) -> torch.Tensor:
        self_out = self.self(hidden_states, attn_mask)
        return self.output(self_out, hidden_states)


class PureBertIntermediate(nn.Module):
    def __init__(self, hidden_size: int = 1024, intermediate_size: int = 4096) -> None:
        super().__init__()
        self.dense = nn.Linear(hidden_size, intermediate_size)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.dense(hidden_states), approximate="none")


class PureBertOutput(nn.Module):
    def __init__(
        self, hidden_size: int = 1024, intermediate_size: int = 4096, layer_norm_eps: float = 1e-6, dropout: float = 0.1
    ) -> None:
        super().__init__()
        self.dense = nn.Linear(intermediate_size, hidden_size)
        self.LayerNorm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.dropout = nn.Dropout(dropout)

    def forward(self, hidden_states: torch.Tensor, input_tensor: torch.Tensor) -> torch.Tensor:
        h = self.dropout(self.dense(hidden_states))
        return self.LayerNorm(h + input_tensor)


class PureBertLayer(nn.Module):
    def __init__(
        self,
        hidden_size: int = 1024,
        num_heads: int = 16,
        intermediate_size: int = 4096,
        layer_norm_eps: float = 1e-6,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.attention = PureBertAttention(hidden_size, num_heads, layer_norm_eps, dropout)
        self.intermediate = PureBertIntermediate(hidden_size, intermediate_size)
        self.output = PureBertOutput(hidden_size, intermediate_size, layer_norm_eps, dropout)

    def forward(self, hidden_states: torch.Tensor, attn_mask: torch.Tensor | None) -> torch.Tensor:
        attn_out = self.attention(hidden_states, attn_mask)
        inter_out = self.intermediate(attn_out)
        return self.output(inter_out, attn_out)


class PureBertEncoder(nn.Module):
    def __init__(
        self,
        num_layers: int = 16,
        hidden_size: int = 1024,
        num_heads: int = 16,
        intermediate_size: int = 4096,
        layer_norm_eps: float = 1e-6,
        dropout: float = 0.1,
        use_grad_checkpoint: bool = True,
    ) -> None:
        super().__init__()
        self.use_grad_checkpoint = use_grad_checkpoint
        self.layer = nn.ModuleList(
            [
                PureBertLayer(hidden_size, num_heads, intermediate_size, layer_norm_eps, dropout)
                for _ in range(num_layers)
            ]
        )

    def forward(self, hidden_states: torch.Tensor, attn_mask: torch.Tensor | None) -> torch.Tensor:
        x = hidden_states
        for blk in self.layer:
            if self.use_grad_checkpoint and self.training and x.requires_grad:
                x = grad_checkpoint(blk, x, attn_mask, use_reentrant=False)
            else:
                x = blk(x, attn_mask)
        return x


class PureBertModel(nn.Module):
    """Exact state_dict layout of HuggingFace BertModel (`embeddings.*`, `encoder.layer.*`)."""

    def __init__(
        self,
        num_layers: int = 16,
        hidden_size: int = 1024,
        num_heads: int = 16,
        intermediate_size: int = 4096,
        max_position_embeddings: int = 152,
        layer_norm_eps: float = 1e-6,
        dropout: float = 0.1,
        use_grad_checkpoint: bool = True,
    ) -> None:
        super().__init__()
        self.embeddings = PureBertEmbeddings(
            hidden_size=hidden_size,
            max_position_embeddings=max_position_embeddings,
            type_vocab_size=2,
            layer_norm_eps=layer_norm_eps,
            dropout=dropout,
        )
        self.encoder = PureBertEncoder(
            num_layers=num_layers,
            hidden_size=hidden_size,
            num_heads=num_heads,
            intermediate_size=intermediate_size,
            layer_norm_eps=layer_norm_eps,
            dropout=dropout,
            use_grad_checkpoint=use_grad_checkpoint,
        )

    def forward(self, inputs_embeds: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        # attention_mask: (B, S) bool or 0/1 where True/1 = attend, False/0 = pad
        x = self.embeddings(inputs_embeds)
        sdpa_mask = attention_mask.bool().unsqueeze(1).unsqueeze(2)  # (B, 1, 1, S)
        return self.encoder(x, sdpa_mask)


def load_ultrams_backbone_state_dict(ckpt_path: str, max_pos: int = 152) -> dict[str, torch.Tensor]:
    """Load UltraMS-Unsupervised backbone state_dict cleanly (drops unused word_embeddings & SSL heads)."""
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if "base_state_dict" in payload and isinstance(payload["base_state_dict"], dict):
        raw_sd = payload["base_state_dict"]
    elif "model_state_dict" in payload and isinstance(payload["model_state_dict"], dict):
        raw_sd = payload["model_state_dict"]
    elif "encoder_state_dict" in payload and isinstance(payload["encoder_state_dict"], dict):
        raw_sd = payload["encoder_state_dict"]
    else:
        raw_sd = payload

    out_sd: dict[str, torch.Tensor] = {}
    skip_prefixes = (
        "mz_level0_head.",
        "mz_level1_head.",
        "mz_level2_head.",
        "int_predictor.",
        "rt_head.",
        "pol_head.",
    )
    skip_exact = {
        "level0_centers",
        "level1_offsets",
        "level2_offsets",
        "encoder.embeddings.word_embeddings.weight",
    }

    for k, v in raw_sd.items():
        nk = k[len("module.") :] if k.startswith("module.") else k
        if nk.startswith("base."):
            nk = nk[len("base.") :]
        if nk in skip_exact or nk.startswith(skip_prefixes):
            continue
        if nk == "encoder.embeddings.position_embeddings.weight" and v.shape[0] > max_pos:
            v = v[:max_pos].clone()
        out_sd[nk] = v
    return out_sd


class UltraMSBackbone(nn.Module):
    """Pure-PyTorch 203.30M-param UltraMS backbone (loads `dsadd4/UltraMS-Unsupervised` with 0 missing/unexpected keys)."""

    def __init__(
        self,
        d_model: int = 1024,
        num_heads: int = 16,
        num_layers: int = 16,
        dim_feedforward: int = 4096,
        max_peaks_pos: int = 150,
        mz_dim: int = 512,
        int_dim: int = 512,
        mz_max: float = 2000.0,
        coarse_num: int = 2000,
        dropout: float = 0.1,
        use_grad_checkpoint: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.max_peaks_pos = max_peaks_pos
        self.max_seq_len = max_peaks_pos + 2  # 152
        self.use_grad_checkpoint = use_grad_checkpoint

        self.peak_encoder = CodebookPeakEncoder(
            d_model=d_model,
            mz_dim=mz_dim,
            int_dim=int_dim,
            int_num_codes=100,
            mz_max=mz_max,
            coarse_num=coarse_num,
        )
        self.cls_emb = nn.Parameter(torch.zeros(1, 1, d_model))
        self.precursor_type_emb = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_emb = nn.Embedding(self.max_seq_len, d_model)
        self.dropout = nn.Dropout(dropout)
        self.encoder = PureBertModel(
            num_layers=num_layers,
            hidden_size=d_model,
            num_heads=num_heads,
            intermediate_size=dim_feedforward,
            max_position_embeddings=self.max_seq_len,
            layer_norm_eps=1e-6,
            dropout=dropout,
            use_grad_checkpoint=use_grad_checkpoint,
        )

    def _encode_peaks(self, peaks: torch.Tensor) -> torch.Tensor:
        return self.peak_encoder(peaks)

    def forward(
        self,
        spectra: torch.Tensor,
        attention_mask: torch.Tensor,
        precursor_mz: torch.Tensor,
        meta_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        spectra: (N, L, 2) where [:, :, 0] = m/z sorted asc, [:, :, 1] = rel intensity in [0, 1]
        attention_mask: (N, L) bool/long (1 = valid peak, 0 = pad)
        precursor_mz: (N,) float
        meta_bias: optional (N, d_model) zero-init adduct/polarity/CE conditioning added to CLS + precursor
        Returns hidden: (N, 2 + L, 1024) where [:, 0] = CLS, [:, 1] = precursor, [:, 2:] = peaks.
        """
        bs = spectra.shape[0]
        if self.use_grad_checkpoint and self.training and any(p.requires_grad for p in self.peak_encoder.parameters()):
            # Checkpointing peak_encoder avoids retaining the (N, L, 2000) float32 level1 softmax graph
            peak_embeddings = grad_checkpoint(self._encode_peaks, spectra, use_reentrant=False)
        else:
            peak_embeddings = self.peak_encoder(spectra)

        cls_embedding = self.cls_emb.expand(bs, 1, -1).to(peak_embeddings.dtype)
        precursor_input = torch.stack(
            (precursor_mz.float(), torch.full_like(precursor_mz.float(), 1.1)), dim=-1
        ).unsqueeze(1)
        precursor_embedding = self.peak_encoder(precursor_input).to(peak_embeddings.dtype) + self.precursor_type_emb.to(
            peak_embeddings.dtype
        )
        if meta_bias is not None:
            mb = meta_bias.unsqueeze(1).to(peak_embeddings.dtype)
            cls_embedding = cls_embedding + mb
            precursor_embedding = precursor_embedding + mb

        embeddings = torch.cat((cls_embedding, precursor_embedding, peak_embeddings), dim=1)
        positions = torch.arange(embeddings.shape[1], device=spectra.device).unsqueeze(0)
        embeddings = self.dropout(embeddings + self.pos_emb(positions).to(embeddings.dtype))

        prefix_attention = torch.ones((bs, 2), dtype=torch.bool, device=spectra.device)
        full_attention = torch.cat((prefix_attention, attention_mask.bool()), dim=1)
        return self.encoder(embeddings, full_attention)

    def load_pretrained(self, ckpt_path: str) -> tuple[list[str], list[str]]:
        sd = load_ultrams_backbone_state_dict(ckpt_path, max_pos=self.max_seq_len)
        res = self.load_state_dict(sd, strict=True)
        return list(res.missing_keys), list(res.unexpected_keys)


# ==============================================================================
# Full UltraMS-FP-Pro Multi-Spectrum All-Polarity Model (<450 MB FP16!)
# ==============================================================================
class UltraMSFPPro(nn.Module):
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
    ) -> None:
        super().__init__()
        self.d_head = d_head
        self.d_backbone = 1024
        self.max_peaks = max_peaks
        self.adduct_vocab_size = adduct_vocab_size
        self.eval_spec_chunk = eval_spec_chunk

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

        # Stage A output fusion: [h_cls (1024) | h_prec (1024) | AttnPool peak_toks (1024) | meta+mass_fourier (303)] -> 512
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

        # Head 1: Calibrated 8,359-bit Multi-Paradigm Fingerprint Head
        self.fp_head = nn.Linear(d_head, FP_TOTAL_BITS)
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
        self.mol_encoder = MolEncoder(d_hidden=mol_enc_hidden, d_out=d_head, dropout=0.10)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07), dtype=torch.float32))

        self._init_head_weights()

    def _init_head_weights(self) -> None:
        # Initialize ONLY non-backbone modules so pretrained UltraMS weights are untouched!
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

    def set_backbone_frozen(self, frozen: bool) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = not frozen
        # Freeze meta_to_backbone alongside backbone during Epoch 1 so zero autograd graph enters the 16-layer BERT!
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
        """Convert packed (N, L) peaks -> UltraMS (N, k, 2) sorted ascending by m/z + valid mask.

        Matches UltraMS `_prepare_spectrum`:
          1. Keep positive m/z & positive intensity peaks.
          2. Retain top-`max_peaks` most intense peaks if L > max_peaks.
          3. Sort valid peaks ascending by m/z, padding with (0, 0) on the right.
          4. Normalize peak intensities by spectrum max to [0, 1].
        """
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

        # Dynamic trim to actual max valid peak count in this chunk (saves compute on sparse batches!)
        max_valid = int(valid.sum(dim=-1).max().item()) if N > 0 else 1
        max_valid = max(1, min(k, max_valid))

        # Sort valid peaks ascending by m/z, pushing padded (0, 0) entries to the end
        sort_key = torch.where(valid, pmz, torch.full_like(pmz, 1e9))
        order = torch.argsort(sort_key, dim=-1)[:, :max_valid]
        pmz = torch.gather(pmz, 1, order)
        pint = torch.gather(pint, 1, order)
        valid = torch.gather(valid, 1, order)

        pmz = torch.where(valid, pmz, torch.zeros_like(pmz))
        pint = torch.where(valid, pint, torch.zeros_like(pint))

        mx = pint.max(dim=-1, keepdim=True).values.clamp(min=1e-6)
        pint = torch.where(valid, (pint / mx).clamp(0.0, 1.0), torch.zeros_like(pint))

        spec = torch.stack([pmz, pint], dim=-1)  # (N, max_valid, 2)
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
                h_seq = self.backbone(spec_toks, peak_valid, prec_clamped, meta_bias=None)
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


def make_fp16_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Cast weights to fp16 while keeping sub-mDa SoftCodebook centers/alpha in fp32 (+10.8 KB only!)."""
    out: dict[str, torch.Tensor] = {}
    for k, v in model.state_dict().items():
        keep_fp32 = k.endswith(".centers") or k.endswith(".alpha") or ("logit_scale" in k)
        if v.is_floating_point() and not keep_fp32:
            out[k] = v.half().cpu()
        else:
            out[k] = v.cpu()
    return out


# ==============================================================================
# Validation (±10 ppm MRR@25 + Strict Same-Formula Isomer MRR@25)
# ==============================================================================
def _compute_strict_isomer_mrr(
    by_mol: dict[Any, pl.DataFrame],
    mol_ids: list[str],
    scores_map: dict[str, np.ndarray],
    max_rank: int = 25,
) -> dict[str, Any]:
    rrs: list[float] = []
    h1s: list[float] = []
    h5s: list[float] = []
    cand_counts: list[int] = []

    for mid in mol_ids:
        mdf = by_mol.get((mid,))
        sc = scores_map.get(mid)
        if mdf is None or sc is None or len(mdf) == 0:
            continue
        sf_mask = mdf["same_formula"].to_numpy().astype(bool)
        if int(sf_mask.sum()) < 2:
            continue
        is_true_sf = mdf["is_true"].to_numpy().astype(bool)[sf_mask]
        if not np.any(is_true_sf):
            continue
        sc_sf = np.asarray(sc, dtype=np.float64)[sf_mask]
        sc_sf = np.where(np.isfinite(sc_sf), sc_sf, -1e30)
        true_idx = int(np.where(is_true_sf)[0][0])
        true_sc = sc_sf[true_idx]
        rank = 1 + int(np.sum(sc_sf > true_sc)) + int(np.sum((sc_sf == true_sc) & (~is_true_sf)))
        rrs.append(1.0 / rank if rank <= max_rank else 0.0)
        h1s.append(1.0 if rank == 1 else 0.0)
        h5s.append(1.0 if rank <= 5 else 0.0)
        cand_counts.append(int(sf_mask.sum()))

    return {
        "n_iso_mols": len(rrs),
        "avg_iso_cands": round(float(np.mean(cand_counts)) if cand_counts else 0.0, 1),
        "mrr25": round(float(np.mean(rrs)) if rrs else 0.0, 4),
        "hit1": round(float(np.mean(h1s)) if h1s else 0.0, 4),
        "hit5": round(float(np.mean(h5s)) if h5s else 0.0, 4),
    }


@torch.no_grad()
def evaluate_model(
    model: UltraMSFPPro,
    unpacker: GPUFPUnpacker,
    store: PackedDataStore,
    device: torch.device,
    val_cache: dict[str, Any] | None = None,
    verify_with_rdkit: bool = False,
    save_oof_dir: str | None = None,
    foldk_splits: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    model.eval()
    t0 = time.time()
    use_amp = device.type == "cuda"

    ik_to_mol_idx = {ik: i for i, ik in enumerate(store.mol_canon_ik14)}

    cand_fp_packed_all = None
    cand_emb_all = None
    if val_cache is not None:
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

    results: dict[str, Any] = {}
    bench_names = list(foldk_splits.keys()) if foldk_splits is not None else VAL_BENCHMARKS
    results["benchmarks"] = bench_names
    import cv_eval

    for bname in bench_names:
        if foldk_splits is not None:
            sp = foldk_splits[bname]
            batch = sp["batch"]
            mol_ids: list[str] = sp["mol_ids"]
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

        t_inf0 = time.time()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            fp_logits, q_spec, _ = model.forward_spectra_to_mol(batch)
        if use_amp:
            torch.cuda.synchronize(device)
        inf_ms = (time.time() - t_inf0) * 1000.0

        fp_logits_f = fp_logits.float()
        q_spec_f = q_spec.float()
        probs = torch.sigmoid(fp_logits_f)
        log_p = F.logsigmoid(fp_logits_f)
        log_1mp = F.logsigmoid(-fp_logits_f)
        ll_weights = log_p - log_1mp
        ll_const = log_1mp.sum(dim=-1)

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

        tp_m2 = (pred_bin[:, :4096] * gt_fp[:, :4096]).sum().item()
        fp_m2 = (pred_bin[:, :4096] * (1.0 - gt_fp[:, :4096])).sum().item()
        fn_m2 = ((1.0 - pred_bin[:, :4096]) * gt_fp[:, :4096]).sum().item()
        m2_f1 = 2.0 * tp_m2 / max(2.0 * tp_m2 + fp_m2 + fn_m2, 1.0)

        tani_all = (
            (probs * gt_fp).sum(dim=-1) / (probs + gt_fp - probs * gt_fp).sum(dim=-1).clamp(min=1e-6)
        ).mean().item()
        tani_m2 = (
            (probs[:, :4096] * gt_fp[:, :4096]).sum(dim=-1)
            / (probs[:, :4096] + gt_fp[:, :4096] - probs[:, :4096] * gt_fp[:, :4096]).sum(dim=-1).clamp(min=1e-6)
        ).mean().item()

        ll_mat = ll_weights @ gt_fp.T + ll_const.unsqueeze(1)
        cos_mat = q_spec_f @ gt_m_emb.T
        ranks_ll = (ll_mat > ll_mat.diag().unsqueeze(1)).sum(dim=1) + 1
        ranks_cos = (cos_mat > cos_mat.diag().unsqueeze(1)).sum(dim=1) + 1

        bench_res: dict[str, Any] = {
            "n_mols": n_mols,
            "inf_ms": round(inf_ms, 2),
            "val_bce": round(val_bce, 5),
            "micro_f1": round(micro_f1, 4),
            "morgan_r2_f1": round(m2_f1, 4),
            "soft_tanimoto_all": round(tani_all, 4),
            "soft_tanimoto_m2": round(tani_m2, 4),
            "inval_mrr_ll": round((1.0 / ranks_ll.float()).mean().item(), 4),
            "inval_h1_ll": round((ranks_ll == 1).float().mean().item(), 4),
            "inval_mrr_cos": round((1.0 / ranks_cos.float()).mean().item(), 4),
            "inval_h1_cos": round((ranks_cos == 1).float().mean().item(), 4),
        }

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

            if use_amp:
                torch.cuda.synchronize(device)
            bench_res["cand_score_ms"] = round((time.time() - t_score0) * 1000.0, 2)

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
                        "class2_novel": (
                            {
                                "n": int(classes["class2_novel_vs_fold_ne0"]["n"]),
                                "mrr25": round(classes["class2_novel_vs_fold_ne0"]["mrr_at_25"], 4),
                                "hit1": round(classes["class2_novel_vs_fold_ne0"]["hit_at_1"], 4),
                            }
                            if "class2_novel_vs_fold_ne0" in classes
                            else None
                        ),
                    }
                bench_res[f"sf_all_{tag}"] = _compute_pool_metrics(
                    by_mol, mol_ids, modes_by_mol, smap, same_formula_only=True, min_cands=1, max_rank=25
                )
                bench_res[f"sf_iso_{tag}"] = _compute_pool_metrics(
                    by_mol, mol_ids, modes_by_mol, smap, same_formula_only=True, min_cands=2, max_rank=25
                )
                bench_res[f"iso_{tag}"] = _compute_strict_isomer_mrr(by_mol, mol_ids, smap, max_rank=25)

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
                oof_df.write_parquet(
                    os.path.join(save_oof_dir, f"oof_cand_scores_{bname}.parquet"), compression="zstd"
                )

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


def format_eval_log(epoch: int, ev: dict[str, Any]) -> str:
    lines = [f"--- Validation Epoch {epoch} (total {ev['eval_total_s']:.1f}s) ---"]
    for b in ev.get("benchmarks", VAL_BENCHMARKS):
        r = ev[b]
        lines.append(
            f"  {b:18s} | BCE={r['val_bce']:.4f} F1={r['micro_f1']:.4f} M2F1={r['morgan_r2_f1']:.4f} "
            f"Tani={r['soft_tanimoto_all']:.4f} | InValMRR LL={r['inval_mrr_ll']:.4f}(H1={r['inval_h1_ll']:.3f}) "
            f"Cos={r['inval_mrr_cos']:.4f}(H1={r['inval_h1_cos']:.3f}) | inf={r['inf_ms']:.1f}ms"
        )
        if "cand_fused" in r:
            cf, cl, cc = r["cand_fused"], r["cand_ll"], r["cand_cos"]
            m_str = " ".join(
                f"{m}={cf['modes'][m]['mrr25']:.4f}(n={cf['modes'][m]['n']})"
                for m in ["pos_only", "neg_only", "dual_mode"]
                if m in cf["modes"]
            )
            lines.append(
                f"    -> ±10ppm MRR@25: FUSED={cf['mrr25']:.4f} (H1={cf['hit1']:.4f} H5={cf['hit5']:.4f} H25={cf['hit25']:.4f}) | "
                f"LL={cl['mrr25']:.4f} (H1={cl['hit1']:.4f}) | COS={cc['mrr25']:.4f} (H1={cc['hit1']:.4f}) | "
                f"{m_str}"
            )
            if "sf_all_fused" in r and "sf_iso_fused" in r:
                sff, sfl, sfc = r["sf_all_fused"], r["sf_all_ll"], r["sf_all_cos"]
                sif, sil, sic = r["sf_iso_fused"], r["sf_iso_ll"], r["sf_iso_cos"]
                lines.append(
                    f"    -> SameForm MRR@25 (all n={sff['n_mols']}): FUSED={sff['mrr25']:.4f} (H1={sff['hit1']:.4f}) | "
                    f"LL={sfl['mrr25']:.4f} (H1={sfl['hit1']:.4f}) | COS={sfc['mrr25']:.4f} (H1={sfc['hit1']:.4f}) || "
                    f"StrictIso (>=2 n={sif['n_mols']}): FUSED={sif['mrr25']:.4f} (H1={sif['hit1']:.4f}) | "
                    f"LL={sil['mrr25']:.4f} | COS={sic['mrr25']:.4f}"
                )
    return "\n".join(lines)


def _split_param_groups(model: UltraMSFPPro):
    bb_decay, bb_nodecay, hd_decay, hd_nodecay = [], [], [], []
    for name, p in model.named_parameters():
        is_bb = name.startswith("backbone.")
        is_nd = (
            p.ndim <= 1
            or name.endswith(".bias")
            or "LayerNorm" in name
            or "norm" in name
            or "emb" in name
            or "alpha" in name
            or "logit_scale" in name
            or "token" in name
        )
        if is_bb:
            (bb_nodecay if is_nd else bb_decay).append(p)
        else:
            (hd_nodecay if is_nd else hd_decay).append(p)
    return bb_decay, bb_nodecay, hd_decay, hd_nodecay


# ==============================================================================
# Parity Verification vs Official UltraMS + Quick Dry Run
# ==============================================================================
def verify_official_parity(ckpt_path: str, device: torch.device) -> None:
    """Verify exact <1e-5 parity between pure-PyTorch `UltraMSBackbone` and official `ultrams.UltraMS`."""
    sys.path.insert(0, "/workspace/casmi26/external/ultrams/repo/src")
    from ultrams import UltraMS

    official = UltraMS.from_checkpoint(ckpt_path, device=device).eval()
    pure = UltraMSBackbone(dropout=0.0, use_grad_checkpoint=False).to(device).eval()
    missing, unexpected = pure.load_pretrained(ckpt_path)
    assert len(missing) == 0 and len(unexpected) == 0, f"Keys mismatch: {missing}, {unexpected}"

    # Batch of 3 variable-length spectra (including negative-mode and high-m/z spectra)
    examples = [
        {"mz": [85.0289, 100.1000, 121.1011, 150.0550, 203.0526], "intensity": [15, 20, 100, 35, 42], "precursor_mz": 301.2015},
        {"mz": [59.0138, 113.0244, 175.0248, 255.2329, 311.1680, 447.0933, 593.1512], "intensity": [10, 50, 100, 80, 25, 90, 40], "precursor_mz": 609.1461},
        {"mz": [71.0491, 95.0855, 137.0961], "intensity": [60, 100, 30], "precursor_mz": 221.1536},
    ]
    batch = official.collate(examples)
    peaks = batch["peaks"].to(device)
    mask = batch["attention_mask"].to(device)
    prec = batch["precursor_mz"].to(device)

    with torch.no_grad():
        off_hidden, off_cls = official.model.encode(peaks, mask, prec)
        pure_hidden = pure(peaks, mask, prec, meta_bias=None)
        pure_cls = pure_hidden[:, 0, :]

    max_cls_diff = (off_cls - pure_cls).abs().max().item()
    max_hid_diff = (off_hidden - pure_hidden).abs().max().item()
    cos_sim = F.cosine_similarity(off_cls, pure_cls, dim=-1).min().item()
    print(
        f"[parity] Official UltraMS vs Pure-PyTorch UltraMSBackbone on {device}: "
        f"0 missing, 0 unexpected | max_cls_diff={max_cls_diff:.2e} | max_hid_diff={max_hid_diff:.2e} | "
        f"min_cos={cos_sim:.7f} | active_params={sum(p.numel() for p in pure.parameters()):,}",
        flush=True,
    )
    assert max_cls_diff < 1e-4 and cos_sim > 0.999999, f"Parity check failed: diff={max_cls_diff}, cos={cos_sim}"


# ==============================================================================
# Main 4-GPU DDP Training Loop
# ==============================================================================
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train UltraMS-FP-Pro (Dual-Polarity 203M UltraMS + Multi-FP + InfoNCE)")
    p.add_argument("--val-fold", type=int, default=0)
    p.add_argument("--pretrained-ckpt", type=str, default=DEFAULT_ULTRAMS_CKPT)
    p.add_argument("--out-dir", "--save-dir", dest="out_dir", type=str, default="/workspace/casmi26/checkpoints/ultrams_fp_pro/fold0")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--steps-per-epoch", type=int, default=400)
    p.add_argument("--batch-local", type=int, default=160, help="Molecules per GPU (x4 GPUs = 640 global)")
    p.add_argument("--max-bag", type=int, default=8)
    p.add_argument("--max-peaks", type=int, default=100, help="Top peaks per spectrum (up to 128 in packed_spectra, 150 max in UltraMS)")
    p.add_argument("--single-spec-prob", type=float, default=0.25)
    p.add_argument("--np-frac", type=float, default=0.65)
    p.add_argument("--d-head", type=int, default=512)
    p.add_argument("--n-mol-heads", type=int, default=8)
    p.add_argument("--d-mol-ff", type=int, default=1024)
    p.add_argument("--n-mol-layers", type=int, default=2)
    p.add_argument("--mol-enc-hidden", type=int, default=512)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--backbone-dropout", type=float, default=0.10)
    p.add_argument("--lr-backbone", type=float, default=1e-4)
    p.add_argument("--lr-head", type=float, default=6e-4)
    p.add_argument("--min-lr-ratio", type=float, default=0.02)
    p.add_argument("--freeze-backbone-epochs", type=int, default=1, help="Warm up heads with frozen backbone first")
    p.add_argument("--head-warmup-steps", type=int, default=300)
    p.add_argument("--backbone-warmup-steps", type=int, default=400)
    p.add_argument("--weight-decay", type=float, default=0.02)
    p.add_argument("--ema-decay", type=float, default=0.995)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--w-fp", type=float, default=1.0)
    p.add_argument("--w-aux-spec", type=float, default=0.20)
    p.add_argument("--w-contrast", type=float, default=0.06)
    p.add_argument("--bit-weight-alpha", type=float, default=0.30)
    p.add_argument("--eval-every", type=int, default=2)
    p.add_argument("--eval-spec-chunk", type=int, default=256)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--no-save-fp32", action="store_true", default=True)
    p.add_argument("--keep-fp32", dest="no_save_fp32", action="store_false")
    p.add_argument("--verify-parity-only", action="store_true", help="Verify exact parity against official UltraMS and exit")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.verify_parity_only:
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        verify_official_parity(args.pretrained_ckpt, dev)
        return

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

    torch.manual_seed(SEED + rank + args.val_fold * 131)
    np.random.seed(SEED + rank + args.val_fold * 131)

    if rank == 0:
        os.makedirs(args.out_dir, exist_ok=True)
        dev_name = torch.cuda.get_device_name(local_rank) if device.type == "cuda" else "CPU"
        print(
            f"[init] UltraMS-FP-Pro DDP | val_fold={args.val_fold} | world_size={world_size} | dev={dev_name} | "
            f"batch_local={args.batch_local} (global={args.batch_local * world_size}) | max_peaks={args.max_peaks} | "
            f"lr_bb={args.lr_backbone:.1e} lr_head={args.lr_head:.1e} ema={args.ema_decay} | "
            f"freeze_bb_epochs={args.freeze_backbone_epochs} | epochs={args.epochs}x{args.steps_per_epoch}",
            flush=True,
        )

    t_load = time.time()
    store = PackedDataStore(PACKED_DIR, val_fold=args.val_fold)
    if args.val_fold == 0:
        assert store.n_enveda_np_in_train == 0, f"CRITICAL LEAK: enveda_np in train = {store.n_enveda_np_in_train}!"
    adduct_mult, adduct_off, adduct_chg, adduct_vocab_size = build_adduct_tables(PACKED_DIR)
    if rank == 0:
        print(
            f"[data] Loaded PackedDataStore in {time.time() - t_load:.2f}s | "
            f"Fold!={args.val_fold} train mols={len(store.train_mols):,} "
            f"(NP={int(store.train_is_np.sum()):,}, e180/other={int((~store.train_is_np).sum()):,}, "
            f"enveda_np_in_train={store.n_enveda_np_in_train})",
            flush=True,
        )

    bf = store.mol_bit_freqs.astype(np.float64)
    w_bits = np.clip(np.power(bf * (1.0 - bf) + 1e-4, -args.bit_weight_alpha), 0.5, 4.0)
    w_bits[bf <= 0.0] = 0.5
    bit_weights_t = torch.from_numpy((w_bits / w_bits.mean()).astype(np.float32)).to(device)

    model = UltraMSFPPro(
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
    ).to(device)

    missing, unexpected = model.backbone.load_pretrained(args.pretrained_ckpt)
    assert len(missing) == 0 and len(unexpected) == 0, f"Pretrained mismatch: {missing}, {unexpected}"
    unpacker = GPUFPUnpacker().to(device)

    n_params = sum(p.numel() for p in model.parameters())
    n_bb_params = sum(p.numel() for p in model.backbone.parameters())
    if rank == 0:
        print(
            f"[model] UltraMS-FP-Pro: {n_params/1e6:.2f}M total params "
            f"(UltraMS backbone={n_bb_params/1e6:.2f}M, est_fp16={n_params*2/1e6:.1f}MB, "
            f"0 missing / 0 unexpected keys from {os.path.basename(args.pretrained_ckpt)})",
            flush=True,
        )

    bb_decay, bb_nodecay, hd_decay, hd_nodecay = _split_param_groups(model)
    optimizer = torch.optim.AdamW(
        [
            {"params": bb_decay, "lr": 0.0, "weight_decay": args.weight_decay},
            {"params": bb_nodecay, "lr": 0.0, "weight_decay": 0.0},
            {"params": hd_decay, "lr": args.lr_head, "weight_decay": args.weight_decay},
            {"params": hd_nodecay, "lr": args.lr_head, "weight_decay": 0.0},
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
        if step < args.head_warmup_steps:
            lr_h = args.lr_head * float(step + 1) / float(max(1, args.head_warmup_steps))
        else:
            prog_h = min(max((step - args.head_warmup_steps) / max(1, total_steps - args.head_warmup_steps), 0.0), 1.0)
            lr_h = args.lr_head * (args.min_lr_ratio + (1.0 - args.min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog_h)))

        if step < unfreeze_step:
            lr_b = 0.0
        else:
            b_step = step - unfreeze_step
            b_total = max(1, total_steps - unfreeze_step)
            if b_step < args.backbone_warmup_steps:
                lr_b = args.lr_backbone * float(b_step + 1) / float(max(1, args.backbone_warmup_steps))
            else:
                prog_b = min(max((b_step - args.backbone_warmup_steps) / max(1, b_total - args.backbone_warmup_steps), 0.0), 1.0)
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
        seed=SEED + 6000 + args.val_fold * 1009,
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
    config_dict.update({
        "n_params": n_params,
        "n_backbone_params": n_bb_params,
        "adduct_vocab_size": adduct_vocab_size,
        "n_train_mols": len(store.train_mols),
        "n_enveda_np_in_train": store.n_enveda_np_in_train,
        "world_size": world_size,
    })
    if rank == 0:
        with open(os.path.join(args.out_dir, "config.json"), "w") as f:
            json.dump(config_dict, f, indent=2)

    val_cache: dict[str, Any] | None = None
    foldk_splits: dict[str, dict[str, Any]] | None = None
    using_cand_metric = False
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
                    f"with differential lr_bb={args.lr_backbone:.1e} ({args.backbone_warmup_steps}-step warmup)",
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

            bce_mol = F.binary_cross_entropy_with_logits(mol_fp_logits.float(), fp_bits, reduction="none")
            loss_fp = (bce_mol * bit_weights_t).mean()

            bce_spec = F.binary_cross_entropy_with_logits(
                spec_fp_logits.float(), fp_bits[bag_mol_idx], reduction="none"
            )
            loss_aux = (bce_spec * bit_weights_t).mean()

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
                            best_score = -1.0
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
                    torch.save({"config": config_dict, "state_dict": fp16_sd}, os.path.join(args.out_dir, "best_ema_fp16.pt"))
                    print(
                        f"  *** NEW BEST EMA @ Epoch {epoch:02d} | composite={comp:.4f} (cand={has_cand}) ***",
                        flush=True,
                    )
            if distributed:
                dist.barrier()

    # Final exact verification + OOF + test predictions on Rank 0
    if rank == 0:
        best_path = os.path.join(args.out_dir, "best_ema.pt")
        fp16_path = os.path.join(args.out_dir, "best_ema_fp16.pt")
        if os.path.exists(best_path):
            print(f"\n=== FINAL EVAL ON BEST EMA (Epoch {best_epoch}, val_fold={args.val_fold}) ===", flush=True)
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

            # Save test predictions (400 test molecules)
            test_batch, test_meta = load_eval_split_tensors("test", device=device, apply_timstof_pos_efix=True)
            t_t0 = time.time()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                test_fp_logits, test_q_spec, _ = ema.ema.forward_spectra_to_mol(test_batch)
            if use_amp:
                torch.cuda.synchronize(device)
            test_spec_ms = (time.time() - t_t0) * 1000.0

            np.savez(
                os.path.join(args.out_dir, "test_preds.npz"),
                molecule_ids=np.array(test_meta["molecule_ids"], dtype=object),
                fp_logits=test_fp_logits.float().cpu().numpy().astype(np.float16),
                q_spec=test_q_spec.float().cpu().numpy().astype(np.float32),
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
