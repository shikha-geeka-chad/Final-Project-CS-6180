#!/usr/bin/env python3
"""MSNovelist-10226: 100%-Leak-Free, Zero-Database De Novo Transformer (FP10226 + Formula + Mass -> Canonical SMILES).

Architecture (~47M params, ~94 MB FP16):
  - Per-bit 3-channel learnable fusion: [p, sqrt(p), 0.3 * log1p(relu((p - f_b)/(f_b + 0.02)))]
  - 7 Block-Aware FP Encoders (ecfp4, ecfp6, fcfp4, rdk6, ap, tt, maccs) -> 32 prefix tokens (d=512)
  - 14 Exact-Count Fourier Element Tokens + 2 Global Chemistry/FP-Confidence Tokens -> 16 prefix tokens (d=512)
  - 2-Layer Bidirectional Cross-Modal Conditioning Encoder (48 memory tokens, d=512, 8h, SwiGLU)
  - 8-Layer Autoregressive SMILES Transformer Decoder (d=512, 8h, SwiGLU, KV-cached beam search)

Realistic Noise Model (GPU-vectorized, matched to empirical Spec2FP-10226 v2 profile):
  - Prior-logit anchored per-bit noise using fold!=0 bit frequencies f_b
  - Per-molecule SNR sweep spanning mol F1 ~ 0.45 to 0.92 + block-specific SNR + 15% clean Oracle GT FP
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
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, "/workspace/casmi26/src")
from fp_10226_spec import FP_BLOCKS, FP_PACKED_BYTES, FP_SELECTED_BITS

DATA_DIR = "/workspace/casmi26/data/msnovelist_10226"
BIT_FREQS_PATH = "/workspace/casmi26/data/packed_spectra/mol_bit_freqs_10226.npy"
DEFAULT_OUT_DIR = "/workspace/casmi26/checkpoints/msnovelist_10226"

# Block layout: (name, start, end, hid_dim, n_tokens) -> total 32 FP tokens
FP_BLOCK_SPECS = (
    ("ecfp4", 0, 1464, 384, 4),
    ("ecfp6", 1464, 4742, 512, 8),
    ("fcfp4", 4742, 5534, 320, 3),
    ("rdk6", 5534, 7582, 448, 6),
    ("ap", 7582, 9260, 448, 5),
    ("tt", 9260, 10087, 320, 3),
    ("maccs", 10087, 10226, 192, 3),
)

BLOCK_BASE_SNR = {
    "ecfp4": 1.15,
    "ecfp6": 1.05,
    "fcfp4": 1.25,
    "rdk6": 0.90,
    "ap": 1.02,
    "tt": 0.90,
    "maccs": 1.65,
}


# ==============================================================================
# Fast GPU Unpacker & Realistic Prior-Logit FP Noise Generator
# ==============================================================================
class GPUFPUnpackerAndCorruptor(nn.Module):
    """Unpacks (B, 1279) uint8 big-endian FPs on GPU and applies realistic Spec2FP-10226 v2 noise."""

    def __init__(self, bit_freqs: np.ndarray) -> None:
        super().__init__()
        self.register_buffer("shifts", torch.arange(7, -1, -1, dtype=torch.uint8), persistent=False)
        bf = torch.from_numpy(np.asarray(bit_freqs, dtype=np.float32)).clamp(1e-4, 1.0 - 1e-4)
        prior_logit = torch.log(bf / (1.0 - bf))
        self.register_buffer("prior_logit", prior_logit, persistent=False)

        block_snr = torch.ones(FP_SELECTED_BITS, dtype=torch.float32)
        block_ids = torch.zeros(FP_SELECTED_BITS, dtype=torch.long)
        for bi, (bname, _, _, _, s0, s1) in enumerate(FP_BLOCKS):
            block_snr[s0:s1] = BLOCK_BASE_SNR[bname]
            block_ids[s0:s1] = bi
        self.register_buffer("block_snr", block_snr, persistent=False)
        self.register_buffer("block_ids", block_ids, persistent=False)

    @torch.no_grad()
    def unpack(self, packed: torch.Tensor) -> torch.Tensor:
        bits = (packed.unsqueeze(-1) >> self.shifts) & 1
        return bits.reshape(packed.shape[0], -1)[:, :FP_SELECTED_BITS].float()

    @torch.no_grad()
    def corrupt(self, y: torch.Tensor, clean_prob: float = 0.15) -> torch.Tensor:
        """Corrupt binary GT FP (B, 10226) into realistic Spec2FP-10226 v2 continuous probabilities."""
        B, D = y.shape
        device = y.device
        # Per-molecule SNR factor spanning easy (F1~0.92) to hard (F1~0.46) molecules
        snr = torch.empty((B, 1), device=device).uniform_(0.38, 1.50)
        # Mild conservative logit bias (Spec2FP has slight P > R calibration)
        bias = torch.empty((B, 1), device=device).normal_(-0.20, 0.35)

        b_jit_7 = torch.empty((B, len(FP_BLOCKS)), device=device).uniform_(0.82, 1.18)
        b_jit = b_jit_7[:, self.block_ids]

        sig_scale = snr * self.block_snr.unsqueeze(0) * b_jit
        eps = torch.randn((B, D), device=device)

        z1 = self.prior_logit.unsqueeze(0) + bias + sig_scale * 3.8 + 3.4 * eps
        z0 = self.prior_logit.unsqueeze(0) + bias - sig_scale * 2.9 + 2.55 * eps

        # 7% completely missed true-1 bits (fell back to prior)
        drop_mask = torch.rand((B, D), device=device) < 0.07
        z1 = torch.where(drop_mask, self.prior_logit.unsqueeze(0) + 1.2 * eps, z1)

        # Occasional mild temperature jitter
        temp = torch.empty((B, 1), device=device).uniform_(0.85, 1.20)
        z = torch.where(y > 0.5, z1, z0) * temp
        p = torch.sigmoid(z)

        if clean_prob > 0.0:
            is_clean = torch.rand((B, 1), device=device) < clean_prob
            p = torch.where(is_clean, y, p)
        return p


# ==============================================================================
# Model Building Blocks (RMSNorm, SwiGLU, FlashAttention SDPA, KV-Cache)
# ==============================================================================
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (x.float() * norm).type_as(x) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w12 = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w3 = nn.Linear(d_ff, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.drop(F.silu(x1) * x2))


class EncoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.08) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff, dropout=dropout)
        self.drop = nn.Dropout(dropout)
        self.attn_drop = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.attn_drop if self.training else 0.0, is_causal=False
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.drop(self.out(y))
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x


class DecoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.08) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        # Causal self-attention
        self.norm1 = RMSNorm(d_model)
        self.self_qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.self_out = nn.Linear(d_model, d_model, bias=False)
        # Cross-attention to conditioning memory
        self.norm2 = RMSNorm(d_model)
        self.cross_q = nn.Linear(d_model, d_model, bias=False)
        self.cross_kv = nn.Linear(d_model, 2 * d_model, bias=False)
        self.cross_out = nn.Linear(d_model, d_model, bias=False)
        # SwiGLU FFN
        self.norm3 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff, dropout=dropout)
        self.drop = nn.Dropout(dropout)
        self.attn_drop = dropout

    def project_memory_kv(self, mem: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, M, C = mem.shape
        k, v = self.cross_kv(mem).chunk(2, dim=-1)
        k = k.view(B, M, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, M, self.n_heads, self.head_dim).transpose(1, 2)
        return k, v

    def forward(
        self,
        x: torch.Tensor,
        mem: torch.Tensor | None = None,
        mem_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        self_kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        B, T, C = x.shape

        # 1. Causal Self-Attention (with optional KV-cache for incremental decoding)
        h = self.norm1(x)
        q, k, v = self.self_qkv(h).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        if self_kv_cache is not None:
            k = torch.cat([self_kv_cache[0], k], dim=2)
            v = torch.cat([self_kv_cache[1], v], dim=2)
            new_cache = (k, v)
            y = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
        else:
            new_cache = (k, v) if not self.training else None
            y = F.scaled_dot_product_attention(
                q, k, v, dropout_p=self.attn_drop if self.training else 0.0, is_causal=True
            )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.drop(self.self_out(y))

        # 2. Cross-Attention to Conditioning Memory
        h2 = self.norm2(x)
        q2 = self.cross_q(h2).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        if mem_kv is not None:
            mk, mv = mem_kv
        else:
            assert mem is not None
            mk, mv = self.project_memory_kv(mem)
        y2 = F.scaled_dot_product_attention(
            q2, mk, mv, dropout_p=self.attn_drop if self.training else 0.0, is_causal=False
        )
        y2 = y2.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.drop(self.cross_out(y2))

        # 3. SwiGLU FFN
        x = x + self.drop(self.ffn(self.norm3(x)))
        return x, new_cache


# ==============================================================================
# MSNovelist-10226 Full Model
# ==============================================================================
class MSNovelist10226(nn.Module):
    def __init__(
        self,
        vocab_size: int = 76,
        max_seq_len: int = 160,
        d_model: int = 512,
        n_heads: int = 8,
        n_enc_layers: int = 2,
        n_dec_layers: int = 8,
        d_ff: int = 1280,
        dropout: float = 0.08,
        n_elements: int = 14,
        bit_freqs: np.ndarray | None = None,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.d_model = d_model
        self.n_elements = n_elements

        if bit_freqs is None:
            bf = torch.full((FP_SELECTED_BITS,), 0.05, dtype=torch.float32)
        else:
            bf = torch.from_numpy(np.asarray(bit_freqs, dtype=np.float32)).clamp(1e-4, 1.0 - 1e-4)
        self.register_buffer("bit_freqs", bf)

        # Learnable per-bit 3-channel fusion (40.9K params): boosts rare-bit likelihood ratio!
        self.bit_w1 = nn.Parameter(torch.full((FP_SELECTED_BITS,), 0.50))
        self.bit_w2 = nn.Parameter(torch.full((FP_SELECTED_BITS,), 0.30))
        self.bit_w3 = nn.Parameter(torch.full((FP_SELECTED_BITS,), 0.20))
        self.bit_bias = nn.Parameter(torch.zeros(FP_SELECTED_BITS))

        # 7 Block-Aware FP Encoders -> 32 prefix tokens
        self.block_encoders = nn.ModuleList()
        self.block_meta = []
        n_fp_tokens = 0
        for bname, s0, s1, hid, n_tok in FP_BLOCK_SPECS:
            in_dim = s1 - s0
            self.block_encoders.append(
                nn.Sequential(
                    nn.Linear(in_dim, hid),
                    RMSNorm(hid),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hid, n_tok * d_model),
                )
            )
            self.block_meta.append((s0, s1, n_tok))
            n_fp_tokens += n_tok
        assert n_fp_tokens == 32

        # 14 Exact-Count Fourier Element Tokens
        # Features per element: [c/20, log1p(c)/4, c/(heavy+1), c>0, 12 Fourier sin/cos] = 16 dims
        self.elem_emb = nn.Embedding(n_elements, d_model)
        self.elem_mlp = nn.Sequential(
            nn.Linear(16, 128),
            nn.GELU(),
            nn.Linear(128, d_model),
        )
        self.register_buffer(
            "fourier_periods",
            torch.tensor([2.0, 4.0, 8.0, 16.0, 32.0, 64.0], dtype=torch.float32),
            persistent=False,
        )

        # 2 Global Chemistry & FP-Confidence Tokens
        self.chem_global_mlp = nn.Sequential(
            nn.Linear(12, 128),
            nn.GELU(),
            nn.Linear(128, d_model),
        )
        self.fp_stats_mlp = nn.Sequential(
            nn.Linear(14, 128),
            nn.GELU(),
            nn.Linear(128, d_model),
        )

        # 48 total memory tokens = 32 FP + 14 Element + 2 Global
        self.n_mem_tokens = 32 + n_elements + 2
        self.mem_pos_emb = nn.Parameter(torch.randn(1, self.n_mem_tokens, d_model) * 0.02)
        self.mem_norm_in = RMSNorm(d_model)

        self.enc_layers = nn.ModuleList(
            [EncoderBlock(d_model, n_heads, d_ff, dropout=dropout) for _ in range(n_enc_layers)]
        )
        self.mem_norm_out = RMSNorm(d_model)

        # Autoregressive SMILES Decoder
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.dec_drop = nn.Dropout(dropout)
        self.dec_layers = nn.ModuleList(
            [DecoderBlock(d_model, n_heads, d_ff, dropout=dropout) for _ in range(n_dec_layers)]
        )
        self.dec_norm_out = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def encode_conditioning(
        self,
        fp_prob: torch.Tensor,
        elem_counts: torch.Tensor,
        exact_mass: torch.Tensor,
        dbe: torch.Tensor,
    ) -> torch.Tensor:
        """Encode (FP10226 probs, Formula counts, Mass, DBE) -> (B, 48, d_model) denoised memory."""
        B = fp_prob.shape[0]
        p = fp_prob.float().clamp(0.0, 1.0)
        bf = self.bit_freqs.float()

        # 1. Per-bit 3-channel learnable fusion
        p_sqrt = torch.sqrt(p + 1e-6) - 1e-3
        p_lift = 0.3 * torch.log1p(F.relu((p - bf) / (bf + 0.02)))
        x_bit = (
            self.bit_w1.float() * p
            + self.bit_w2.float() * p_sqrt
            + self.bit_w3.float() * p_lift
            + self.bit_bias.float()
        ).type_as(fp_prob)

        # 2. 7 Block-Aware FP Encoders -> (B, 32, d_model)
        fp_toks = []
        block_means = []
        for enc, (s0, s1, n_tok) in zip(self.block_encoders, self.block_meta):
            h = enc(x_bit[:, s0:s1]).view(B, n_tok, self.d_model)
            fp_toks.append(h)
            block_means.append(p[:, s0:s1].mean(dim=1, keepdim=True))
        fp_toks_t = torch.cat(fp_toks, dim=1)

        # 3. 14 Exact-Count Fourier Element Tokens -> (B, 14, d_model)
        ec = elem_counts.float()  # (B, 14)
        heavy = (ec.sum(dim=1, keepdim=True) - ec[:, 1:2]).clamp_min(1.0)  # exclude H (index 1)
        c_div20 = ec / 20.0
        c_log = torch.log1p(ec) / 4.0
        c_frac = ec / (heavy + 1.0)
        c_nz = (ec > 0.5).float()
        # Fourier features of exact integer count (c / period)
        angles = (ec.unsqueeze(-1) / self.fourier_periods) * (2.0 * math.pi)
        e_feats = torch.cat(
            [
                c_div20.unsqueeze(-1),
                c_log.unsqueeze(-1),
                c_frac.unsqueeze(-1),
                c_nz.unsqueeze(-1),
                torch.sin(angles),
                torch.cos(angles),
            ],
            dim=-1,
        ).type_as(fp_prob)
        elem_ids = torch.arange(self.n_elements, device=ec.device)
        elem_toks = self.elem_mlp(e_feats) + self.elem_emb(elem_ids).unsqueeze(0)

        # 4. Global Chemistry Token -> (B, 1, d_model)
        m = exact_mass.float().unsqueeze(-1)
        db = dbe.float().unsqueeze(-1)
        c_cnt = ec[:, 0:1]
        h_cnt = ec[:, 1:2]
        n_cnt = ec[:, 2:3]
        o_cnt = ec[:, 3:4]
        hetero = (heavy - c_cnt).clamp_min(0.0)
        chem_feats = torch.cat(
            [
                m / 500.0,
                torch.log1p(m.clamp_min(0.0)) / 7.0,
                heavy / 50.0,
                torch.log1p(heavy) / 4.0,
                db / 20.0,
                (db >= 0.0).float(),
                h_cnt / (c_cnt + 1.0),
                o_cnt / (c_cnt + 1.0),
                n_cnt / (c_cnt + 1.0),
                hetero / (c_cnt + 1.0),
                m - torch.floor(m),
                torch.log1p(c_cnt) / 4.0,
            ],
            dim=-1,
        ).type_as(fp_prob)
        chem_tok = self.chem_global_mlp(chem_feats).unsqueeze(1)

        # 5. FP Confidence / Uncertainty Context Token -> (B, 1, d_model)
        p_cl = p.clamp(1e-5, 1.0 - 1e-5)
        ent = -(p_cl * torch.log(p_cl) + (1.0 - p_cl) * torch.log(1.0 - p_cl)).mean(dim=1, keepdim=True)
        fp_stats = torch.cat(
            [
                p.sum(dim=1, keepdim=True) / 1000.0,
                p.mean(dim=1, keepdim=True),
                (p * (1.0 - p)).mean(dim=1, keepdim=True) * 4.0,
                ent,
                (p >= 0.5).float().mean(dim=1, keepdim=True),
                (p >= 0.9).float().mean(dim=1, keepdim=True),
                (p <= 0.05).float().mean(dim=1, keepdim=True),
                *block_means,
            ],
            dim=-1,
        ).type_as(fp_prob)
        fp_stat_tok = self.fp_stats_mlp(fp_stats).unsqueeze(1)

        # 6. Concatenate all 48 memory tokens and run 2-layer Bidirectional Encoder
        mem = torch.cat([fp_toks_t, elem_toks, chem_tok, fp_stat_tok], dim=1)
        mem = self.mem_norm_in(mem + self.mem_pos_emb.type_as(mem))
        for layer in self.enc_layers:
            mem = layer(mem)
        return self.mem_norm_out(mem)

    def forward(
        self,
        fp_prob: torch.Tensor,
        elem_counts: torch.Tensor,
        exact_mass: torch.Tensor,
        dbe: torch.Tensor,
        dec_in_ids: torch.Tensor,
    ) -> torch.Tensor:
        mem = self.encode_conditioning(fp_prob, elem_counts, exact_mass, dbe)
        B, T = dec_in_ids.shape
        pos = torch.arange(T, device=dec_in_ids.device)
        x = self.dec_drop(self.tok_emb(dec_in_ids) + self.pos_emb(pos).unsqueeze(0))
        for layer in self.dec_layers:
            x, _ = layer(x, mem=mem)
        return self.lm_head(self.dec_norm_out(x))

    @torch.no_grad()
    def beam_search(
        self,
        fp_prob: torch.Tensor,
        elem_counts: torch.Tensor,
        exact_mass: torch.Tensor,
        dbe: torch.Tensor,
        bos_id: int,
        eos_id: int,
        pad_id: int,
        beam_size: int = 32,
        max_len: int = 158,
        length_penalty: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Ultra-fast KV-cached batched GPU beam search.

        Returns:
          seqs:   (B, beam_size, L) long tensor of generated token IDs (starting with BOS)
          scores: (B, beam_size)    float32 log-probability scores (higher is better)
        """
        device = fp_prob.device
        B = fp_prob.shape[0]
        K = beam_size
        V = self.vocab_size

        # Encode conditioning memory ONCE and precompute cross-attention (K, V) per layer
        mem = self.encode_conditioning(fp_prob, elem_counts, exact_mass, dbe)  # (B, 48, d)
        mem_exp = mem.unsqueeze(1).expand(B, K, -1, -1).reshape(B * K, mem.shape[1], mem.shape[2])
        mem_kvs = [layer.project_memory_kv(mem_exp) for layer in self.dec_layers]

        # Beam state
        seqs = torch.full((B, K, 1), bos_id, dtype=torch.long, device=device)
        beam_scores = torch.full((B, K), -1e9, dtype=torch.float32, device=device)
        beam_scores[:, 0] = 0.0
        finished = torch.zeros((B, K), dtype=torch.bool, device=device)
        fin_lens = torch.ones((B, K), dtype=torch.long, device=device)

        # Incremental KV-cache per decoder layer
        kv_caches: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(self.dec_layers)

        # First step: feed BOS for all beams (only beam 0 has score 0, others -1e9)
        cur_tok = seqs[:, :, -1].reshape(B * K, 1)

        for step in range(max_len):
            pos = torch.full((1,), step, dtype=torch.long, device=device)
            x = self.tok_emb(cur_tok) + self.pos_emb(pos).unsqueeze(0)
            new_caches = []
            for li, layer in enumerate(self.dec_layers):
                x, nc = layer(x, mem_kv=mem_kvs[li], self_kv_cache=kv_caches[li])
                new_caches.append(nc)
            logits = self.lm_head(self.dec_norm_out(x[:, -1, :])).float()  # (B*K, V)
            log_probs = F.log_softmax(logits, dim=-1).view(B, K, V)

            # Mask finished beams so they only emit PAD with 0 additional cost
            if finished.any():
                fin_mask = finished.unsqueeze(-1)  # (B, K, 1)
                pad_only = torch.full((1, 1, V), -1e9, dtype=torch.float32, device=device)
                pad_only[0, 0, pad_id] = 0.0
                log_probs = torch.where(fin_mask, pad_only, log_probs)

            # Candidate scores: (B, K, V) -> (B, K*V)
            cand_scores = beam_scores.unsqueeze(-1) + log_probs
            if step == 0:
                # Only expand beam 0 at step 0 to guarantee K distinct starting tokens
                cand_scores = cand_scores[:, 0, :]  # (B, V)
                top_scores, top_idx = torch.topk(cand_scores, k=min(K, V), dim=-1)
                if K > V:
                    pad_sc = torch.full((B, K - V), -1e9, device=device)
                    pad_ix = torch.zeros((B, K - V), dtype=torch.long, device=device)
                    top_scores = torch.cat([top_scores, pad_sc], dim=-1)
                    top_idx = torch.cat([top_idx, pad_ix], dim=-1)
                parent_beam = torch.zeros_like(top_idx)
                next_tok = top_idx
            else:
                flat = cand_scores.view(B, K * V)
                top_scores, top_idx = torch.topk(flat, k=K, dim=-1)
                parent_beam = top_idx // V
                next_tok = top_idx % V

            # Gather parent sequences, finished flags, and KV caches
            batch_offsets = (torch.arange(B, device=device) * K).unsqueeze(1)  # (B, 1)
            gather_flat = (batch_offsets + parent_beam).reshape(B * K)

            seqs = torch.gather(seqs, 1, parent_beam.unsqueeze(-1).expand(B, K, seqs.shape[2]))
            seqs = torch.cat([seqs, next_tok.unsqueeze(-1)], dim=-1)

            parent_fin = torch.gather(finished, 1, parent_beam)
            parent_len = torch.gather(fin_lens, 1, parent_beam)
            just_fin = (~parent_fin) & (next_tok == eos_id)
            finished = parent_fin | just_fin
            fin_lens = torch.where(parent_fin, parent_len, parent_len + 1)

            beam_scores = top_scores
            kv_caches = [
                (ck.index_select(0, gather_flat), cv.index_select(0, gather_flat))
                for ck, cv in new_caches
            ]
            cur_tok = next_tok.reshape(B * K, 1)

            if finished.all():
                break

        if length_penalty > 0.0:
            norm = ((5.0 + fin_lens.float()) / 6.0) ** length_penalty
            final_scores = beam_scores / norm
            order = torch.argsort(final_scores, dim=-1, descending=True)
            seqs = torch.gather(seqs, 1, order.unsqueeze(-1).expand_as(seqs))
            beam_scores = torch.gather(final_scores, 1, order)

        return seqs, beam_scores


# ==============================================================================
# EMA & Checkpoint Verification
# ==============================================================================
class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay
        self.updates = 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1.0 - d)
            else:
                v.copy_(msd[k])


def save_verified_fp16_checkpoint(
    model: nn.Module,
    out_path: str,
    config: dict[str, Any],
    vocab_meta: dict[str, Any],
    metrics: dict[str, Any],
) -> float:
    """Save compact FP16 checkpoint and strictly verify weights_only=True, strict=True, 0 NaN/Inf."""
    sd_fp16 = {}
    for k, v in model.state_dict().items():
        if v.dtype.is_floating_point:
            t = v.detach().cpu().half()
            if not torch.isfinite(t).all():
                raise ValueError(f"Non-finite values in FP16 tensor {k}")
            sd_fp16[k] = t
        else:
            sd_fp16[k] = v.detach().cpu()

    tmp_path = out_path + ".tmp"
    payload = {
        "state_dict": sd_fp16,
        "config": config,
        "vocab": vocab_meta["vocab"],
        "tok_to_id": vocab_meta["tok_to_id"],
        "pad_id": vocab_meta["pad_id"],
        "bos_id": vocab_meta["bos_id"],
        "eos_id": vocab_meta["eos_id"],
        "elements": vocab_meta["elements"],
        "metrics": metrics,
    }
    torch.save(payload, tmp_path)
    os.replace(tmp_path, out_path)

    # Strict load verification
    ck = torch.load(out_path, map_location="cpu", weights_only=True)
    probe = MSNovelist10226(**ck["config"])
    probe.load_state_dict({k: v.float() if v.dtype == torch.float16 else v for k, v in ck["state_dict"].items()}, strict=True)
    for k, v in ck["state_dict"].items():
        if v.dtype.is_floating_point:
            assert torch.isfinite(v).all(), f"NaN/Inf detected after reload in {k}"
    size_mb = os.path.getsize(out_path) / 1e6
    return size_mb


# ==============================================================================
# Length-Bucketed Fast In-Memory Batch Generator (Zero CPU Bottleneck!)
# ==============================================================================
class FastMoleculeStore:
    """Loads compact ~1.2 GB arrays into RAM for zero-I/O length-bucketed GPU batching."""

    def __init__(self, data_dir: str = DATA_DIR) -> None:
        with open(os.path.join(data_dir, "vocab.json")) as f:
            self.vocab_meta = json.load(f)
        self.fp_packed = np.load(os.path.join(data_dir, "fp_packed.npy"))
        self.smi_tokens = np.load(os.path.join(data_dir, "smi_tokens.npy"))
        self.smi_lens = np.load(os.path.join(data_dir, "smi_lens.npy"))
        self.elem_counts = np.load(os.path.join(data_dir, "elem_counts.npy"))
        self.exact_mass = np.load(os.path.join(data_dir, "exact_mass.npy"))
        self.dbe = np.load(os.path.join(data_dir, "dbe.npy"))
        self.is_val = np.load(os.path.join(data_dir, "is_val_internal.npy"))

        self.train_idx = np.where(~self.is_val)[0]
        self.val_idx = np.where(self.is_val)[0]

    def make_epoch_batches(
        self,
        indices: np.ndarray,
        batch_size: int,
        rank: int,
        world_size: int,
        seed: int,
        bucket_mult: int = 32,
    ) -> list[np.ndarray]:
        """Shard across ranks and form length-bucketed batches (~2.5x faster than random padding)."""
        rng = np.random.default_rng(seed)
        perm = rng.permutation(indices)
        # Drop tail so every rank has identical number of steps
        global_bs = batch_size * world_size
        n_usable = (len(perm) // global_bs) * global_bs
        perm = perm[:n_usable]
        # Length-bucket within megabatches BEFORE sharding so all 4 GPUs get similar lengths per step!
        mega_size = global_bs * bucket_mult
        all_global_batches = []
        for i0 in range(0, n_usable, mega_size):
            chunk = perm[i0 : i0 + mega_size]
            order = np.argsort(self.smi_lens[chunk], kind="mergesort")
            chunk = chunk[order]
            for j0 in range(0, len(chunk), global_bs):
                all_global_batches.append(chunk[j0 : j0 + global_bs])
        # Shuffle global batch order deterministically across all ranks
        b_order = rng.permutation(len(all_global_batches))
        rank_batches = [
            all_global_batches[bi][rank::world_size]
            for bi in b_order
        ]
        return rank_batches

    def get_batch_tensors(self, idxs: np.ndarray, device: torch.device) -> tuple[torch.Tensor, ...]:
        max_l = int(self.smi_lens[idxs].max())
        fp_p = torch.from_numpy(self.fp_packed[idxs]).to(device, non_blocking=True)
        toks = torch.from_numpy(self.smi_tokens[idxs, :max_l]).long().to(device, non_blocking=True)
        ec = torch.from_numpy(self.elem_counts[idxs]).to(device, non_blocking=True)
        mass = torch.from_numpy(self.exact_mass[idxs]).to(device, non_blocking=True)
        db = torch.from_numpy(self.dbe[idxs]).to(device, non_blocking=True)
        return fp_p, toks, ec, mass, db


# ==============================================================================
# Evaluation on Internal Val Split (Clean Oracle + Realistic Noisy)
# ==============================================================================
@torch.no_grad()
def evaluate_internal_val(
    model: MSNovelist10226,
    store: FastMoleculeStore,
    corruptor: GPUFPUnpackerAndCorruptor,
    device: torch.device,
    batch_size: int = 256,
    run_beam_n: int = 0,
) -> dict[str, float]:
    model.eval()
    pad_id = store.vocab_meta["pad_id"]
    bos_id = store.vocab_meta["bos_id"]
    eos_id = store.vocab_meta["eos_id"]
    vocab = store.vocab_meta["vocab"]
    val_idx = store.val_idx

    # Fixed seed for reproducible noisy validation loss across epochs
    gen_state = torch.random.get_rng_state()
    cuda_state = torch.cuda.get_rng_state(device)
    torch.manual_seed(99999)
    torch.cuda.manual_seed(99999)

    tot_loss_noisy = 0.0
    tot_loss_clean = 0.0
    tot_toks = 0
    tot_acc_noisy = 0
    tot_acc_clean = 0

    for i0 in range(0, len(val_idx), batch_size):
        idxs = val_idx[i0 : i0 + batch_size]
        fp_p, toks, ec, mass, db = store.get_batch_tensors(idxs, device)
        dec_in = toks[:, :-1]
        targets = toks[:, 1:]
        mask = targets != pad_id
        n_t = int(mask.sum().item())
        tot_toks += n_t

        y_clean = corruptor.unpack(fp_p)
        p_noisy = corruptor.corrupt(y_clean, clean_prob=0.0)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits_n = model(p_noisy, ec, mass, db, dec_in)
            loss_n = F.cross_entropy(logits_n.reshape(-1, logits_n.size(-1)), targets.reshape(-1), ignore_index=pad_id, reduction="sum")
            logits_c = model(y_clean, ec, mass, db, dec_in)
            loss_c = F.cross_entropy(logits_c.reshape(-1, logits_c.size(-1)), targets.reshape(-1), ignore_index=pad_id, reduction="sum")

        tot_loss_noisy += float(loss_n.item())
        tot_loss_clean += float(loss_c.item())
        tot_acc_noisy += int(((logits_n.argmax(-1) == targets) & mask).sum().item())
        tot_acc_clean += int(((logits_c.argmax(-1) == targets) & mask).sum().item())

    res = {
        "val_noisy_nll": tot_loss_noisy / max(tot_toks, 1),
        "val_clean_nll": tot_loss_clean / max(tot_toks, 1),
        "val_noisy_tok_acc": tot_acc_noisy / max(tot_toks, 1),
        "val_clean_tok_acc": tot_acc_clean / max(tot_toks, 1),
    }

    # Optional quick beam-search exact-match probe on first run_beam_n internal val molecules
    if run_beam_n > 0:
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog("rdApp.*")
        sub = val_idx[:run_beam_n]
        fp_p, toks, ec, mass, db = store.get_batch_tensors(sub, device)
        y_clean = corruptor.unpack(fp_p)
        p_noisy = corruptor.corrupt(y_clean, clean_prob=0.0)

        def _decode_smi(seq_ids: list[int]) -> str:
            out = []
            for tid in seq_ids[1:]:
                if tid == eos_id or tid == pad_id:
                    break
                out.append(vocab[tid])
            return "".join(out)

        gt_smis = [_decode_smi(row.tolist()) for row in toks]

        for tag, fp_in in [("noisy", p_noisy), ("clean", y_clean)]:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                seqs, _ = model.beam_search(
                    fp_in, ec, mass, db,
                    bos_id=bos_id, eos_id=eos_id, pad_id=pad_id,
                    beam_size=16, max_len=150,
                )
            seqs_cpu = seqs.cpu().numpy()
            h1 = h16 = n_val_smi = 0
            for i in range(run_beam_n):
                gt_s = gt_smis[i]
                hit_rank = None
                for b in range(seqs_cpu.shape[1]):
                    s = _decode_smi(seqs_cpu[i, b].tolist())
                    m = Chem.MolFromSmiles(s)
                    if m is not None:
                        if b == 0:
                            n_val_smi += 1
                        cs = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
                        if cs == gt_s and hit_rank is None:
                            hit_rank = b + 1
                if hit_rank == 1:
                    h1 += 1
                if hit_rank is not None:
                    h16 += 1
            res[f"beam16_{tag}_top1_valid"] = n_val_smi / run_beam_n
            res[f"beam16_{tag}_hit1"] = h1 / run_beam_n
            res[f"beam16_{tag}_hit16"] = h16 / run_beam_n

    torch.random.set_rng_state(gen_state)
    torch.cuda.set_rng_state(cuda_state, device)
    return res


# ==============================================================================
# Main DDP Training Loop
# ==============================================================================
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=DATA_DIR)
    parser.add_argument("--out_dir", type=str, default=DEFAULT_OUT_DIR)
    parser.add_argument("--epochs", type=int, default=85)
    parser.add_argument("--max_minutes", type=float, default=42.0)
    parser.add_argument("--batch_size", type=int, default=384)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--min_lr", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--warmup_epochs", type=float, default=3.0)
    parser.add_argument("--dropout", type=float, default=0.08)
    parser.add_argument("--clean_prob", type=float, default=0.15)
    parser.add_argument("--ema_decay", type=float, default=0.999)
    parser.add_argument("--d_model", type=int, default=512)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--n_enc_layers", type=int, default=2)
    parser.add_argument("--n_dec_layers", type=int, default=8)
    parser.add_argument("--d_ff", type=int, default=1152)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--compile", action="store_true")
    args = parser.parse_args()

    # Init DDP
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

    # Load data store & bit freqs
    t_start = time.time()
    store = FastMoleculeStore(args.data_dir)
    bit_freqs = np.load(BIT_FREQS_PATH).astype(np.float32)
    corruptor = GPUFPUnpackerAndCorruptor(bit_freqs).to(device)

    pad_id = store.vocab_meta["pad_id"]
    model_cfg = {
        "vocab_size": len(store.vocab_meta["vocab"]),
        "max_seq_len": store.vocab_meta["max_seq_len"],
        "d_model": args.d_model,
        "n_heads": args.n_heads,
        "n_enc_layers": args.n_enc_layers,
        "n_dec_layers": args.n_dec_layers,
        "d_ff": args.d_ff,
        "dropout": args.dropout,
        "n_elements": len(store.vocab_meta["elements"]),
    }

    base_model = MSNovelist10226(**model_cfg, bit_freqs=bit_freqs).to(device)
    n_params = sum(p.numel() for p in base_model.parameters())
    fp16_mb = n_params * 2 / 1e6

    if rank == 0:
        print(
            f"[MSNovelist-10226] Params: {n_params:,} (~{fp16_mb:.1f} MB FP16) | "
            f"World={world_size} | Global BS={args.batch_size * world_size} | "
            f"Train={len(store.train_idx):,} | ValInt={len(store.val_idx):,} | "
            f"Vocab={model_cfg['vocab_size']} | MaxMin={args.max_minutes:.1f}",
            flush=True,
        )

    ema = ModelEMA(base_model, decay=args.ema_decay) if rank == 0 else None

    if args.compile:
        train_model: nn.Module = torch.compile(base_model)
    else:
        train_model = base_model

    if is_ddp:
        ddp_model: nn.Module = DDP(train_model, device_ids=[local_rank], broadcast_buffers=False)
    else:
        ddp_model = train_model

    # Decoupled weight decay (exclude norms, biases, embeddings, per-bit fusion)
    decay_params, no_decay_params = [], []
    for name, p in base_model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "emb" in name or "norm" in name or "bit_" in name:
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

    steps_per_epoch = len(store.train_idx) // (args.batch_size * world_size)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = int(args.warmup_epochs * steps_per_epoch)

    def get_lr(step: int) -> float:
        if step < warmup_steps:
            return args.lr * float(step + 1) / float(max(warmup_steps, 1))
        progress = min(1.0, float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1)))
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * progress))

    best_val_noisy = float("inf")
    history: list[dict[str, Any]] = []
    global_step = 0
    best_ckpt_path = os.path.join(args.out_dir, "best_ema_fp16.pt")

    for epoch in range(1, args.epochs + 1):
        t_ep = time.time()
        ddp_model.train()
        batches = store.make_epoch_batches(
            store.train_idx, args.batch_size, rank, world_size, seed=args.seed + epoch * 1009
        )

        ep_loss_sum = 0.0
        ep_steps = 0

        for idxs in batches:
            lr_now = get_lr(global_step)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            fp_p, toks, ec, mass, db = store.get_batch_tensors(idxs, device)
            dec_in = toks[:, :-1]
            targets = toks[:, 1:]

            y_clean = corruptor.unpack(fp_p)
            p_in = corruptor.corrupt(y_clean, clean_prob=args.clean_prob)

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

        # Evaluate on rank 0 every 2 epochs (or epoch 1 / final) + beam probe every 20 epochs
        do_eval = (epoch == 1) or (epoch % 2 == 0) or (epoch == args.epochs) or (elapsed_min >= args.max_minutes)
        stop_flag = torch.tensor([1 if elapsed_min >= args.max_minutes else 0], device=device)
        if is_ddp:
            dist.broadcast(stop_flag, src=0)

        if do_eval and rank == 0 and ema is not None:
            run_beam_n = 64 if (epoch % 15 == 0 or epoch == args.epochs or int(stop_flag.item()) == 1) else 0
            val_metrics = evaluate_internal_val(
                ema.ema, store, corruptor, device, batch_size=256, run_beam_n=run_beam_n
            )
            train_loss = ep_loss_sum / max(ep_steps, 1)
            rec = {
                "epoch": epoch,
                "global_step": global_step,
                "lr": round(lr_now, 7),
                "train_nll": round(train_loss, 5),
                **{k: round(v, 5) for k, v in val_metrics.items()},
                "ep_sec": round(dt_ep, 2),
                "elapsed_min": round(elapsed_min, 2),
            }
            history.append(rec)

            msg = (
                f"[Ep {epoch:3d}/{args.epochs}] lr={lr_now:.2e} train={train_loss:.4f} | "
                f"val_noisy={val_metrics['val_noisy_nll']:.4f} (acc={val_metrics['val_noisy_tok_acc']*100:.2f}%) | "
                f"val_clean={val_metrics['val_clean_nll']:.4f} (acc={val_metrics['val_clean_tok_acc']*100:.2f}%) | "
                f"{dt_ep:.1f}s/ep ({elapsed_min:.1f}m)"
            )
            if run_beam_n > 0:
                msg += (
                    f" | BEAM16 noisy: h1={val_metrics['beam16_noisy_hit1']*100:.1f}% h16={val_metrics['beam16_noisy_hit16']*100:.1f}% "
                    f"(val={val_metrics['beam16_noisy_top1_valid']*100:.0f}%) | "
                    f"clean: h1={val_metrics['beam16_clean_hit1']*100:.1f}% h16={val_metrics['beam16_clean_hit16']*100:.1f}%"
                )

            if val_metrics["val_noisy_nll"] < best_val_noisy:
                best_val_noisy = val_metrics["val_noisy_nll"]
                sz_mb = save_verified_fp16_checkpoint(
                    ema.ema, best_ckpt_path, model_cfg, store.vocab_meta, rec
                )
                msg += f"  *SAVED best_ema_fp16.pt ({sz_mb:.1f} MB)*"

            print(msg, flush=True)
            with open(os.path.join(args.out_dir, "history.json"), "w") as f:
                json.dump(history, f, indent=2)
        elif rank == 0:
            print(
                f"[Ep {epoch:3d}/{args.epochs}] lr={lr_now:.2e} train={ep_loss_sum/max(ep_steps,1):.4f} | "
                f"{dt_ep:.1f}s/ep ({elapsed_min:.1f}m)",
                flush=True,
            )

        if is_ddp:
            dist.barrier()
        if int(stop_flag.item()) == 1:
            if rank == 0:
                print(f"[MSNovelist-10226] Reached max_minutes={args.max_minutes:.1f}m at epoch {epoch}, stopping cleanly.", flush=True)
            break

    if rank == 0:
        print(f"[MSNovelist-10226] Training complete! Best val_noisy_nll={best_val_noisy:.5f} | Checkpoint: {best_ckpt_path}", flush=True)

    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
