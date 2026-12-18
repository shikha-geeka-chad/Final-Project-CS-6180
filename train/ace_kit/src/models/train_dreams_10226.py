#!/usr/bin/env python3
"""DreaMS-10226: SSL-Pretrained Mass-Spec Foundation Model -> Calibrated 10,226-Bit Logits.

Genuinely orthogonal self-supervised foundation model (95.55M-param GeMS/MassIVE SSL-pretrained
DreaMS Transformer, 100% NIST-free, loaded cleanly from `ssl_model.ckpt` with 0 missing/unexpected
keys and zero `dreams`/`msml` package dependency), adapted to our unified 10,226-bit PubChem/VT0
fingerprint + 512-d contrastive interface (`Spec2FP-10226 v2` / `UltraMS-10226 v2` drop-in compatible).

Permanent T4 FP16 Autocast Safety Fixes:
  1. `DreaMSFourierFeatures.forward()` wraps `2*pi * (x.float() @ b.float())` + `cos/sin` strictly
     inside `torch.amp.autocast(device_type=..., enabled=False)` so PyTorch's autocast matmul
     allowlist NEVER downcasts `x @ b` (~5,000,000+) into FP16 (NaN) or BF16 (phase corruption!).
  2. `DreaMSMultiheadAttention.forward()` wraps `q.float() @ k.float().T * scale + graphormer_bias`
     + padding mask (`-1e9`) + `F.softmax` strictly inside `autocast(enabled=False)`.
  3. `DreaMSBackbone.forward()` computes `f_sum` / `graphormer_bias` in pure FP32 inside
     `autocast(enabled=False)`.
  4. All LayerNorm (`scales`), `SafeRMSNorm`, `SafeExactMassFourierEncoder`, `SafeAttentionPool`
     softmax, `logit_scale.exp()`, and `F.normalize` run strictly in FP32 inside `autocast(enabled=False)`.
  5. Preserves FP32 precision on `fourier_enc.*`, `logit_scale`, `adduct_*`, `scales.*`, and `*norm*`
     tensors in `best_ema_fp16.pt`, verified via mandatory T4-equivalent FP16 autocast stress test
     (`0` NaN, `0` Inf, Pearson `r >= 0.9999` vs FP32 on real >900 Da + test + m/z=1500 queries).

Zero-Leak & Shortcut-Free Training:
  - Hard-enforces `mask_domain_shortcuts=True` (`inst_id=0`, `base_peak_log=-1.0`) in train & eval.
  - Trains on unified 0%-leak `packed_spectra + extlib_mega_10226_all` (`fold != val_fold`,
    `~is_enveda_np`, explicitly asserting `len(train_ik14 & heldout_foldk_ik14) == 0`).
  - Zero-initialized Layer-0 adduct/polarity/CE injection into DreaMS precursor token so `ssl_model.ckpt`
    is bit-identical at init while enabling all-polarity (`[M+H]+`, `[M-H]-`, `[M+Na]+`, etc.) attention.
  - Differential LR (1-epoch frozen-backbone head warmup, then gentle backbone LR + higher head LR)
    with symmetric variance-weighted BCE + DDP InfoNCE + mild global `b @ z` ranking loss.
  - Leak-free EMA selection via `0.50 * val_foldk_np FUSED(cal z+1.00) + 0.50 * val_foldk_timstof FUSED(cal z+1.00)`.
"""

from __future__ import annotations

import argparse
import datetime
import gc
import glob
import importlib.machinery
import json
import math
import os
import sys
import time
import types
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

from fp_10226_spec import FP_BITS_SHA256, FP_PACKED_BYTES, FP_SELECTED_BITS, load_fp_bits
from train_spec2fp_10226 import (
    BENCH_DIR,
    FP_TOTAL_BITS,
    MAX_PEAKS,
    PACKED_DIR,
    VAL_BENCHMARKS,
    CandidateCatalog10226,
    GPUFP10226Unpacker,
    ModelEMA,
    PackedDataStore10226,
    build_adduct_tables,
    build_eval_suite,
    load_eval_split_tensors,
    run_fpnet_head_to_head,
    symmetric_infonce_loss,
)
from train_spec2fp_10226_v2 import (
    EXTLIB_PACK_DIR,
    CombinedDataStore10226,
    CombinedMassClusteredBagDataset,
    _collate_passthrough,
    evaluate_model_v2,
    format_eval_log_v2,
    global_bz_ranking_loss,
)
from train_spec2fp_pro import FORMULA_DIM

DEFAULT_DREAMS_CKPT = "/workspace/casmi26/external/dreams/ssl_model.ckpt"
SEED = 20261212


def _amp_device_type(t: torch.Tensor) -> str:
    return t.device.type if t.device.type in ("cuda", "cpu") else "cpu"


# ==============================================================================
# Lightweight Unpickler Stub for Loading DreaMS SSL Lightning Checkpoints
# ==============================================================================
class _DummyUnpickleObj:
    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)


class _StubModule(types.ModuleType):
    def __getattr__(self, k: str):
        if k.startswith("__"):
            raise AttributeError(k)
        cls = type(k, (_DummyUnpickleObj,), {})
        setattr(self, k, cls)
        return cls


class _StubFinder:
    def __init__(self, roots: list[str]):
        self.roots = set(roots)

    def find_spec(self, name: str, path=None, target=None):
        if name.split(".")[0] in self.roots:
            return importlib.machinery.ModuleSpec(name, self, is_package=True)
        return None

    def create_module(self, spec):
        m = _StubModule(spec.name)
        m.__path__ = []
        return m

    def exec_module(self, module):
        pass


def load_dreams_backbone_state_dict(ckpt_path: str) -> dict[str, torch.Tensor]:
    """Load backbone state_dict from DreaMS ssl_model.ckpt without `msml`/`dreams` packages."""
    finder = _StubFinder(["msml", "dreams", "pytorch_lightning", "lightning"])
    sys.meta_path.insert(0, finder)
    try:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    finally:
        if finder in sys.meta_path:
            sys.meta_path.remove(finder)

    raw_sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
    has_backbone_prefix = any(k.startswith("backbone.") for k in raw_sd.keys())

    out_sd: dict[str, torch.Tensor] = {}
    for k, v in raw_sd.items():
        if has_backbone_prefix:
            if not k.startswith("backbone."):
                continue
            nk = k[len("backbone.") :]
        else:
            nk = k
        if nk.startswith("ff_out.") or nk.startswith("ro_out."):
            continue
        out_sd[nk] = v.float() if v.is_floating_point() else v
    return out_sd


# ==============================================================================
# FP16-Safe Pure-PyTorch DreaMS SSL Backbone (0 Missing / 0 Unexpected Keys!)
# ==============================================================================
class DreaMSFourierFeatures(nn.Module):
    """Exact DreaMS `lin_float_int` Fourier encoder (5,997 freqs -> 11,994 cos/sin dims).

    Permanently FP16/BF16-safe: disables autocast around `x @ b` and `cos/sin` so m/z * 5000
    (up to ~1e7) ALWAYS executes in pure FP32 without overflow (FP16 NaN) or phase rounding (BF16).
    """

    def __init__(self, x_min: float = 1e-4, x_max: float = 1000.0) -> None:
        super().__init__()
        freqs = [1.0 / (x_min * i) for i in range(2, math.ceil(1.0 / x_min), 2)] + [
            1.0 / (1.0 * i) for i in range(2, math.ceil(x_max), 1)
        ]
        b = torch.tensor(freqs, dtype=torch.float32).unsqueeze(0)  # (1, 5997)
        self.b = nn.Parameter(b, requires_grad=False)
        self.register_parameter("Fourier frequencies", self.b)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=_amp_device_type(x), enabled=False):
            ang = (2.0 * math.pi) * torch.matmul(x.float(), self.b.float())
            out = torch.cat((torch.cos(ang), torch.sin(ang)), dim=-1)
        return out.to(x.dtype)

    def num_features(self) -> int:
        return 2 * int(self.b.shape[1])


class DreaMSFeedForwardMLP(nn.Module):
    """Matches DreaMS `FeedForward` state_dict keys (`ff.*`) exactly."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dim: int,
        depth: int,
        dropout: float = 0.1,
        act_last: bool = True,
        bias: bool = True,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        for l_idx in range(depth):
            d1 = hidden_dim if l_idx != 0 else in_dim
            d2 = hidden_dim if l_idx != depth - 1 else out_dim
            layers.append(nn.Linear(d1, d2, bias=bias))
            if l_idx != depth - 1:
                layers.append(nn.Dropout(p=dropout))
            if l_idx != depth - 1 or act_last:
                layers.append(nn.ReLU())
        self.ff = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ff(x)


class DreaMSMultiheadAttention(nn.Module):
    """FP16-safe DreaMS MultiheadAttention (`no_transformer_bias=True`, Graphormer bias)."""

    def __init__(self, d_model: int = 1024, n_heads: int = 8, att_dropout: float = 0.1) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim**-0.5
        self.dropout = att_dropout
        self.weights = nn.Parameter(torch.empty(4 * d_model, d_model))

    def forward(
        self,
        x: torch.Tensor,
        padding_mask: torch.Tensor | None,
        graphormer_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bs, n, d = x.shape
        q, k, v = F.linear(x, self.weights[: 3 * d]).chunk(3, dim=-1)
        q = q.reshape(bs, n, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(bs, n, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(bs, n, self.n_heads, self.head_dim).transpose(1, 2)

        # Strictly disable autocast so Q@K^T + Graphormer bias + softmax NEVER overflow in FP16!
        with torch.amp.autocast(device_type=_amp_device_type(x), enabled=False):
            att = torch.matmul(q.float(), k.float().transpose(-2, -1)) * self.scale
            if graphormer_bias is not None:
                att = att + graphormer_bias.float()
            if padding_mask is not None:
                att = att.masked_fill(padding_mask.unsqueeze(1).unsqueeze(-1), -1e9)
            att = F.softmax(att, dim=-1)

        att = F.dropout(att, p=self.dropout, training=self.training).to(v.dtype)
        out = torch.matmul(att, v)
        out = out.transpose(1, 2).contiguous().reshape(bs, n, d)
        return F.linear(out, self.weights[3 * d :])


class DreaMSTransformerFFN(nn.Module):
    """Matches DreaMS Transformer FFN (`in_proj`, `out_proj`, ReLU, no bias)."""

    def __init__(self, d_model: int = 1024, ff_dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = ff_dropout
        self.in_proj = nn.Linear(d_model, 4 * d_model, bias=False)
        self.out_proj = nn.Linear(4 * d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.relu(self.in_proj(x))
        y = F.dropout(y, p=self.dropout, training=self.training)
        return self.out_proj(y)


class DreaMSTransformerEncoder(nn.Module):
    """FP16-safe 7-layer Pre-Norm DreaMS TransformerEncoder (`atts`, `ffs`, `scales`)."""

    def __init__(
        self,
        d_model: int = 1024,
        n_heads: int = 8,
        n_layers: int = 7,
        dropout: float = 0.1,
        use_grad_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        self.n_layers = n_layers
        self.residual_dropout = dropout
        self.use_grad_checkpoint = use_grad_checkpoint
        self.atts = nn.ModuleList([DreaMSMultiheadAttention(d_model, n_heads, dropout) for _ in range(n_layers)])
        self.ffs = nn.ModuleList([DreaMSTransformerFFN(d_model, dropout) for _ in range(n_layers)])
        self.scales = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_layers * 2 + 1)])

    def _apply_ln(self, idx: int, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=_amp_device_type(x), enabled=False):
            ln = self.scales[idx]
            y = F.layer_norm(
                x.float(),
                ln.normalized_shape,
                ln.weight.float() if ln.weight is not None else None,
                ln.bias.float() if ln.bias is not None else None,
                ln.eps,
            )
        return y.to(x.dtype)

    def _layer_forward(
        self,
        idx: int,
        x: torch.Tensor,
        padding_mask: torch.Tensor,
        graphormer_bias: torch.Tensor,
    ) -> torch.Tensor:
        res = x
        x = self.atts[idx](self._apply_ln(2 * idx, x), padding_mask, graphormer_bias)
        x = res + F.dropout(x, p=self.residual_dropout, training=self.training)

        res = x
        x = self.ffs[idx](self._apply_ln(2 * idx + 1, x))
        x = res + F.dropout(x, p=self.residual_dropout, training=self.training)
        return x

    def forward(
        self,
        x: torch.Tensor,
        padding_mask: torch.Tensor,
        graphormer_bias: torch.Tensor,
    ) -> torch.Tensor:
        x = F.dropout(x, p=self.residual_dropout, training=self.training)
        for i in range(self.n_layers):
            if self.use_grad_checkpoint and self.training and x.requires_grad:
                x = grad_checkpoint(
                    self._layer_forward, i, x, padding_mask, graphormer_bias, use_reentrant=False
                )
            else:
                x = self._layer_forward(i, x, padding_mask, graphormer_bias)
        return self._apply_ln(self.n_layers * 2, x)


class DreaMSBackbone(nn.Module):
    """FP16-safe 95.55M-param DreaMS SSL backbone (loads `ssl_model.ckpt` strict=True)."""

    def __init__(
        self,
        d_fourier: int = 980,
        d_peak: int = 44,
        ff_fourier_d: int = 512,
        ff_fourier_depth: int = 5,
        n_heads: int = 8,
        n_layers: int = 7,
        dropout: float = 0.1,
        max_mz: float = 1000.0,
        gc_fourier: bool = True,
        gc_transformer: bool = False,
    ) -> None:
        super().__init__()
        self.d_fourier = d_fourier
        self.d_peak = d_peak
        self.d_model = d_fourier + d_peak  # 1024
        self.max_mz = max_mz
        self.gc_fourier = gc_fourier
        self.gc_transformer = gc_transformer

        self.fourier_enc = DreaMSFourierFeatures(x_min=1e-4, x_max=max_mz)
        self.ff_fourier = DreaMSFeedForwardMLP(
            in_dim=self.fourier_enc.num_features(),
            out_dim=d_fourier,
            hidden_dim=ff_fourier_d,
            depth=ff_fourier_depth,
            dropout=dropout,
            act_last=True,
            bias=True,
        )
        self.ff_peak = DreaMSFeedForwardMLP(
            in_dim=2,
            out_dim=d_peak,
            hidden_dim=d_peak,
            depth=1,
            dropout=dropout,
            act_last=True,
            bias=True,
        )
        self.transformer_encoder = DreaMSTransformerEncoder(
            d_model=self.d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            dropout=dropout,
            use_grad_checkpoint=gc_transformer,
        )

    def _encode_fourier_mlp(self, mz_col: torch.Tensor) -> torch.Tensor:
        return self.ff_fourier(self.fourier_enc(mz_col))

    def forward(
        self,
        spec: torch.Tensor,
        prec_meta_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """spec: (N, 1 + L, 2) where [:, 0] = (prec_mz, 1.1) and [:, 1:] = (mz, rel_int)."""
        padding_mask = spec[:, :, 0] == 0
        with torch.amp.autocast(device_type=_amp_device_type(spec), enabled=False):
            norm_spec = torch.stack([spec[:, :, 0].float() / self.max_mz, spec[:, :, 1].float()], dim=-1)
        peak_embs = self.ff_peak(norm_spec.to(spec.dtype))

        mz_col = spec[..., [0]]
        if self.gc_fourier and self.training and any(p.requires_grad for p in self.ff_fourier.parameters()):
            fourier_features = grad_checkpoint(self._encode_fourier_mlp, mz_col, use_reentrant=False)
        else:
            fourier_features = self._encode_fourier_mlp(mz_col)

        x = torch.cat([peak_embs, fourier_features], dim=-1)
        if prec_meta_bias is not None:
            # Zero-initialized Layer-0 adduct/polarity/CE injection into precursor token
            x = x.clone()
            x[:, 0, :] = x[:, 0, :] + prec_meta_bias.to(x.dtype)

        with torch.amp.autocast(device_type=_amp_device_type(spec), enabled=False):
            f_sum = fourier_features.float().sum(dim=-1)
            graphormer_bias = (f_sum.unsqueeze(2) - f_sum.unsqueeze(1)).unsqueeze(1)

        return self.transformer_encoder(x, padding_mask, graphormer_bias)

    def load_pretrained(self, ckpt_path: str) -> tuple[list[str], list[str]]:
        sd = load_dreams_backbone_state_dict(ckpt_path)
        res = self.load_state_dict(sd, strict=True)
        return list(res.missing_keys), list(res.unexpected_keys)


# ==============================================================================
# FP16-Safe Head Building Blocks (ExactMassFourier, RMSNorm, AttentionPool, MolEncoder10226)
# ==============================================================================
class SafeExactMassFourierEncoder(nn.Module):
    """FP16-safe multi-scale mass Fourier encoder spanning 0.000977 Da to 2048 Da (82 dims)."""

    def __init__(self) -> None:
        super().__init__()
        fine_cycles = [
            1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0,
            48.0, 64.0, 96.0, 128.0, 192.0, 256.0, 384.0, 512.0, 768.0, 1024.0,
        ]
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
        with torch.amp.autocast(device_type=_amp_device_type(x), enabled=False):
            xf = x.float()
            defect = xf - torch.round(xf)
            ang_f = defect.unsqueeze(-1) * self.fine_omega.float()
            ang_c = xf.unsqueeze(-1) * self.coarse_omega.float()
            ang = torch.cat([ang_f, ang_c], dim=-1)
            return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


class SafeRMSNorm(nn.Module):
    """FP16-safe RMSNorm computed strictly in FP32 inside autocast(enabled=False)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=_amp_device_type(x), enabled=False):
            y = F.rms_norm(x.float(), (self.dim,), self.weight.float(), self.eps)
        return y.to(x.dtype)


class SafeSwiGLUFFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(self.drop(F.silu(gate) * up))


class SafeTransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.05) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = SafeRMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_drop = dropout
        self.resid_drop = nn.Dropout(dropout)
        self.norm2 = SafeRMSNorm(d_model)
        self.ffn = SafeSwiGLUFFN(d_model, d_ff, dropout=dropout)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        B, L, D = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)

        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask.to(q.dtype) if attn_mask is not None else None,
            dropout_p=self.attn_drop if self.training else 0.0,
            is_causal=False,
        )
        y = y.transpose(1, 2).contiguous().view(B, L, D)
        x = x + self.resid_drop(self.out_proj(y))
        x = x + self.resid_drop(self.ffn(self.norm2(x)))
        return x


class SafeAttentionPool(nn.Module):
    """FP16-safe learned attention pooling over variable-length tokens."""

    def __init__(self, d_model: int, n_queries: int = 1) -> None:
        super().__init__()
        self.norm = SafeRMSNorm(d_model)
        self.scorer = nn.Linear(d_model, n_queries, bias=False)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        scores = self.scorer(h).squeeze(-1)  # (B, L)
        with torch.amp.autocast(device_type=_amp_device_type(x), enabled=False):
            sf = scores.float().masked_fill(~valid_mask, -1e9)
            weights = F.softmax(sf, dim=-1)
            any_valid = valid_mask.any(dim=-1, keepdim=True).float()
            weights = (weights * any_valid).to(x.dtype)
        return torch.bmm(weights.unsqueeze(1), x).squeeze(1)


class SafeMolEncoder10226(nn.Module):
    """FP16-safe molecule encoder mapping (10,226-bit FP + exact_mass + formula) -> L2-norm 512-d."""

    def __init__(self, d_hidden: int = 512, d_out: int = 512, dropout: float = 0.10) -> None:
        super().__init__()
        self.mass_enc = SafeExactMassFourierEncoder()
        in_dim = FP_SELECTED_BITS + self.mass_enc.out_dim + 2 + FORMULA_DIM  # 10337
        self.in_proj = nn.Linear(in_dim, d_hidden)
        self.in_norm = SafeRMSNorm(d_hidden)
        self.drop = nn.Dropout(dropout)
        self.res_norm = SafeRMSNorm(d_hidden)
        self.res_fc1 = nn.Linear(d_hidden, d_hidden)
        self.res_fc2 = nn.Linear(d_hidden, d_hidden)
        self.out_norm = SafeRMSNorm(d_hidden)
        self.out_fc1 = nn.Linear(d_hidden, d_out)
        self.out_fc2 = nn.Linear(d_out, d_out)

    def forward(
        self,
        fp_bits: torch.Tensor,
        exact_mass: torch.Tensor,
        formula_feat: torch.Tensor,
    ) -> torch.Tensor:
        with torch.amp.autocast(device_type=_amp_device_type(fp_bits), enabled=False):
            mass_f = self.mass_enc(exact_mass)
            emf = exact_mass.float()
            mass_s = torch.stack([emf / 1000.0, (emf - torch.round(emf)) * 2.0], dim=-1)
            x = torch.cat([fp_bits.float(), mass_f, mass_s, formula_feat.float()], dim=-1)
        h = self.drop(F.silu(self.in_norm(self.in_proj(x))))
        r = self.res_fc2(self.drop(F.silu(self.res_fc1(self.res_norm(h)))))
        h = h + self.drop(r)
        z = self.out_fc2(F.silu(self.out_fc1(self.out_norm(h))))
        with torch.amp.autocast(device_type=_amp_device_type(z), enabled=False):
            return F.normalize(z.float(), dim=-1)


# ==============================================================================
# Full DreaMS-10226 Multi-Spectrum All-Polarity Model
# ==============================================================================
class DreaMS10226(nn.Module):
    """SSL-Pretrained DreaMS Backbone + Multi-Spectrum 10,226-bit FP & 512-d Contrastive Model."""

    def __init__(
        self,
        adduct_vocab_size: int = 47,
        adduct_mult: np.ndarray | None = None,
        adduct_off: np.ndarray | None = None,
        adduct_chg: np.ndarray | None = None,
        d_head: int = 512,
        n_mol_heads: int = 8,
        d_mol_ff: int = 1536,
        n_mol_layers: int = 2,
        mol_enc_hidden: int = 512,
        max_peaks: int = 60,
        dropout: float = 0.05,
        backbone_dropout: float = 0.10,
        init_bit_freqs: np.ndarray | None = None,
        gc_fourier: bool = True,
        gc_transformer: bool = False,
        eval_spec_chunk: int = 512,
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
        self._backbone_frozen = False

        # Pretrained SSL DreaMS backbone
        self.backbone = DreaMSBackbone(
            dropout=backbone_dropout,
            gc_fourier=gc_fourier,
            gc_transformer=gc_transformer,
        )

        # Adduct mass physics buffers for implied neutral mass
        if adduct_mult is None:
            adduct_mult = np.ones(adduct_vocab_size, dtype=np.float32)
            adduct_off = np.zeros(adduct_vocab_size, dtype=np.float32)
            adduct_chg = np.ones(adduct_vocab_size, dtype=np.float32)
        self.register_buffer("adduct_mult", torch.tensor(adduct_mult, dtype=torch.float32))
        self.register_buffer("adduct_off", torch.tensor(adduct_off, dtype=torch.float32))
        self.register_buffer("adduct_chg", torch.tensor(adduct_chg, dtype=torch.float32))

        self.mass_fourier = SafeExactMassFourierEncoder()
        self.adduct_emb = nn.Embedding(adduct_vocab_size + 1, 64)
        self.polarity_emb = nn.Embedding(2, 32)
        self.inst_emb = nn.Embedding(5, 32)

        meta_dim = 64 + 32 + 32 + 11  # 139
        self.meta_mass_dim = meta_dim + self.mass_fourier.out_dim * 2  # 139 + 164 = 303

        # Zero-initialized Layer-0 adduct/polarity/CE injection into DreaMS precursor token
        self.meta_to_backbone = nn.Linear(meta_dim, self.d_backbone, bias=False)

        # Stage A output fusion: [h_prec (1024) | AttnPool(h_peaks) (1024) | meta+mass (303)] -> 512
        self.spec_pool = SafeAttentionPool(self.d_backbone)
        self.spec_fusion = nn.Sequential(
            nn.Linear(2 * self.d_backbone + self.meta_mass_dim, d_head),
            SafeRMSNorm(d_head),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_head, d_head),
            SafeRMSNorm(d_head),
        )

        # Stage B: Multi-Spectrum Molecule Aggregator (matches Spec2FP-10226 v2)
        self.mol_cls_token = nn.Parameter(torch.randn(1, 1, d_head) * 0.02)
        self.bag_meta_proj = nn.Linear(meta_dim, d_head)
        self.mol_blocks = nn.ModuleList(
            [SafeTransformerBlock(d_head, n_mol_heads, d_mol_ff, dropout=dropout) for _ in range(n_mol_layers)]
        )
        self.mol_norm = SafeRMSNorm(d_head)
        self.mol_pool = SafeAttentionPool(d_head)
        self.mol_out_proj = nn.Sequential(
            nn.Linear(2 * d_head, d_head),
            SafeRMSNorm(d_head),
            nn.SiLU(),
            nn.Linear(d_head, d_head),
            SafeRMSNorm(d_head),
        )

        # Head 1: Calibrated 10,226-bit Fingerprint Logit Head (exact PubChem/VT0 bit order)
        self.fp_head = nn.Linear(d_head, FP_SELECTED_BITS)
        if init_bit_freqs is not None:
            p = np.clip(init_bit_freqs.astype(np.float64), 1e-4, 1.0 - 1e-4)
            prior_logits = np.log(p / (1.0 - p))
            with torch.no_grad():
                self.fp_head.bias.copy_(torch.tensor(prior_logits, dtype=torch.float32))

        # Head 2: 512-d Molecule-Spectrum Contrastive Projection
        self.spec_contrast_proj = nn.Sequential(
            nn.Linear(d_head, d_head),
            nn.SiLU(),
            nn.Linear(d_head, d_head),
        )
        self.mol_encoder = SafeMolEncoder10226(d_hidden=mol_enc_hidden, d_out=d_head, dropout=0.10)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07), dtype=torch.float32))

        self._init_head_weights()

    def _init_head_weights(self) -> None:
        # Initialize ONLY non-backbone modules so pretrained SSL DreaMS weights remain intact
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
        self._backbone_frozen = bool(frozen)
        for name, p in self.backbone.named_parameters():
            if name in ("fourier_enc.b", "fourier_enc.Fourier frequencies"):
                p.requires_grad = False
            else:
                p.requires_grad = not frozen
        for p in self.meta_to_backbone.parameters():
            p.requires_grad = not frozen
        if frozen:
            self.backbone.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if mode and self._backbone_frozen:
            self.backbone.eval()
        return self

    def _prepare_dreams_tokens(
        self,
        peak_mz: torch.Tensor,
        peak_int: torch.Tensor,
        precursor_mz: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert packed (N, L) peaks -> DreaMS (N, 1 + k, 2) tokens + peak_valid mask (FP32)."""
        with torch.amp.autocast(device_type=_amp_device_type(peak_mz), enabled=False):
            N, L = peak_mz.shape
            device = peak_mz.device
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

            sort_key = torch.where(valid, pmz, torch.full_like(pmz, 1e9))
            order = torch.argsort(sort_key, dim=-1)
            pmz = torch.gather(pmz, 1, order)
            pint = torch.gather(pint, 1, order)
            valid = torch.gather(valid, 1, order)

            pmz = torch.where(valid, pmz, torch.zeros_like(pmz))
            pint = torch.where(valid, pint, torch.zeros_like(pint))

            mx = pint.max(dim=-1, keepdim=True).values.clamp(min=1e-6)
            pint = torch.where(valid, (pint / mx).clamp(0.0, 1.0), torch.zeros_like(pint))

            prec_tok = torch.stack(
                [precursor_mz.float().clamp(min=1.0), torch.full((N,), 1.1, device=device, dtype=torch.float32)],
                dim=-1,
            ).unsqueeze(1)
            peak_toks = torch.stack([pmz, pint], dim=-1)
            spec = torch.cat([prec_tok, peak_toks], dim=1)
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
        with torch.amp.autocast(device_type=_amp_device_type(peak_mz), enabled=False):
            a_mult = self.adduct_mult[aid_clamped].float()
            a_off = self.adduct_off[aid_clamped].float()
            a_chg = self.adduct_chg[aid_clamped].float()
            prec_f32 = precursor_mz.float()
            implied_mass = ((prec_f32 * a_chg - a_off) / a_mult).clamp(min=10.0, max=3000.0)

        add_e = self.adduct_emb(aid_clamped)
        pol_e = self.polarity_emb(polarity.long().clamp(0, 1))

        # Hard-enforce domain-shortcut masking: NO instrument ID, NO base peak log!
        if self.mask_domain_shortcuts:
            inst_idx = torch.zeros_like(inst_id, dtype=torch.long)
            bpi_f = torch.full_like(base_peak_log.float(), -1.0)
        else:
            inst_idx = inst_id.long().clamp(0, 4)
            bpi_f = base_peak_log.float()
        inst_e = self.inst_emb(inst_idx)

        with torch.amp.autocast(device_type=_amp_device_type(peak_mz), enabled=False):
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
                    prec_f32 / 1000.0,
                    implied_mass / 1000.0,
                    (implied_mass - torch.round(implied_mass)) * 2.0,
                ],
                dim=-1,
            )
            prec_f = self.mass_fourier(prec_f32)
            impm_f = self.mass_fourier(implied_mass)

        meta_vec = torch.cat([add_e, pol_e, inst_e, meta_scalars.to(add_e.dtype)], dim=-1)  # (N, 139)

        spec_toks, peak_valid = self._prepare_dreams_tokens(peak_mz, peak_int, precursor_mz)
        if self.training and self._backbone_frozen:
            with torch.no_grad():
                h_seq = self.backbone(spec_toks, prec_meta_bias=None)
        else:
            prec_bias = self.meta_to_backbone(meta_vec)
            h_seq = self.backbone(spec_toks, prec_meta_bias=prec_bias)

        h_prec = h_seq[:, 0, :]
        h_pool = self.spec_pool(h_seq[:, 1:, :], peak_valid)

        fused_in = torch.cat(
            [h_prec, h_pool, prec_f.to(h_prec.dtype), impm_f.to(h_prec.dtype), meta_vec.to(h_prec.dtype)],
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

    def forward_spectra_to_mol(
        self, batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact Spec2FP-10226 v2 / UltraMS-10226 v2 interface: (mol_fp_logits, q_spec, spec_fp_logits)."""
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
        q_raw = self.spec_contrast_proj(h_mol)
        with torch.amp.autocast(device_type=_amp_device_type(q_raw), enabled=False):
            q_spec = F.normalize(q_raw.float(), dim=-1)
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
        with torch.amp.autocast(device_type=_amp_device_type(self.logit_scale), enabled=False):
            scale = self.logit_scale.float().exp().clamp(max=100.0)
        return mol_fp_logits, q_spec, spec_fp_logits, m_mol, scale


# ==============================================================================
# FP16 Checkpoint Export, Verification & T4-Equivalent FP16 Stress Test
# ==============================================================================
def make_dreams_fp16_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Export FP16 state_dict while preserving FP32 on Fourier freqs, LayerNorm/RMSNorm, adduct physics & logit_scale."""
    sd: dict[str, torch.Tensor] = {}
    for k, v in model.state_dict().items():
        t = v.detach().cpu()
        keep_fp32 = (
            "fourier_enc" in k
            or k == "logit_scale"
            or k.startswith("adduct_")
            or ".scales." in k
            or "norm" in k.lower()
        )
        if t.is_floating_point() and not keep_fp32:
            sd[k] = t.half()
        else:
            sd[k] = t.float() if t.is_floating_point() else t
    return sd


def verify_dreams_fp16_checkpoint(
    fp16_path: str,
    adduct_vocab_size: int,
    adduct_mult: np.ndarray,
    adduct_off: np.ndarray,
    adduct_chg: np.ndarray,
    config_dict: dict[str, Any],
) -> dict[str, Any]:
    """Verify best_ema_fp16.pt loads strictly with weights_only=True, strict=True, 0 NaN/Inf."""
    ck = torch.load(fp16_path, map_location="cpu", weights_only=True)
    sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck

    nan_count = 0
    inf_count = 0
    fp32_keys: list[str] = []
    for k, v in sd.items():
        if v.is_floating_point():
            nan_count += int(torch.isnan(v).sum().item())
            inf_count += int(torch.isinf(v).sum().item())
            if v.dtype == torch.float32:
                fp32_keys.append(k)
    assert nan_count == 0 and inf_count == 0, (
        f"CRITICAL: non-finite weights in {fp16_path} (nan={nan_count}, inf={inf_count})"
    )

    test_model = DreaMS10226(
        adduct_vocab_size=adduct_vocab_size,
        adduct_mult=adduct_mult,
        adduct_off=adduct_off,
        adduct_chg=adduct_chg,
        d_head=int(config_dict.get("d_head", 512)),
        n_mol_heads=int(config_dict.get("n_mol_heads", 8)),
        d_mol_ff=int(config_dict.get("d_mol_ff", 1536)),
        n_mol_layers=int(config_dict.get("n_mol_layers", 2)),
        mol_enc_hidden=int(config_dict.get("mol_enc_hidden", 512)),
        max_peaks=int(config_dict.get("max_peaks", 60)),
        dropout=float(config_dict.get("dropout", 0.05)),
        backbone_dropout=float(config_dict.get("backbone_dropout", 0.10)),
        gc_fourier=False,
        gc_transformer=False,
        eval_spec_chunk=int(config_dict.get("eval_spec_chunk", 512)),
        mask_domain_shortcuts=True,
    )
    sd_f32 = {k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}
    test_model.load_state_dict(sd_f32, strict=True)
    del test_model

    return {
        "weights_only": True,
        "strict": True,
        "nan_count": nan_count,
        "inf_count": inf_count,
        "n_tensors": len(sd),
        "n_fp32_preserved": len(fp32_keys),
        "size_mb": round(os.path.getsize(fp16_path) / 1e6, 2),
    }


def _build_synthetic_extreme_batch(device: torch.device, max_peaks: int = 60) -> dict[str, Any]:
    """Build synthetic extreme high-mass (900-1800 Da) multi-spectrum queries (pos + neg)."""
    g = torch.Generator(device="cpu").manual_seed(20261212)
    n_mols = 24
    max_bag = 6
    bag_mol_idx: list[int] = []
    bag_slot_idx: list[int] = []
    prec_list: list[float] = []
    pol_list: list[int] = []
    add_list: list[int] = []
    ce_list: list[float] = []
    npk_list: list[int] = []
    mz_rows: list[torch.Tensor] = []
    int_rows: list[torch.Tensor] = []

    target_masses = np.linspace(900.0, 1500.0, n_mols - 2).tolist() + [1500.0, 1800.0]
    for mi, m_prec in enumerate(target_masses):
        n_sp = 1 + (mi % max_bag)
        for si in range(n_sp):
            bag_mol_idx.append(mi)
            bag_slot_idx.append(si)
            pol = (mi + si) % 2
            pol_list.append(pol)
            add_list.append(1 if pol == 1 else 2)
            prec_list.append(float(m_prec + (1.007276 if pol == 1 else -1.007276)))
            ce_list.append(float(20.0 + 15.0 * si))
            npk = 2 if (mi == 0 and si == 0) else min(max_peaks, 15 + 9 * si)
            npk_list.append(npk)
            pmz = torch.zeros(max_peaks, dtype=torch.float32)
            pint = torch.zeros(max_peaks, dtype=torch.float32)
            # Include exact extreme peaks right at 1500.0 Da on last molecules
            if mi >= n_mols - 2:
                vals = torch.linspace(100.0, m_prec, npk, dtype=torch.float32)
            else:
                vals = (torch.rand(npk, generator=g) * (m_prec - 50.0) + 50.0).sort().values
            ints = torch.rand(npk, generator=g).clamp(min=0.01)
            ints = ints / ints.max()
            pmz[:npk] = vals
            pint[:npk] = ints
            mz_rows.append(pmz)
            int_rows.append(pint)

    n_specs = len(bag_mol_idx)
    return {
        "peak_mz": torch.stack(mz_rows, dim=0).to(device),
        "peak_int": torch.stack(int_rows, dim=0).to(device),
        "n_peaks": torch.tensor(npk_list, dtype=torch.int32, device=device),
        "precursor_mz": torch.tensor(prec_list, dtype=torch.float32, device=device),
        "adduct_id": torch.tensor(add_list, dtype=torch.int64, device=device),
        "polarity": torch.tensor(pol_list, dtype=torch.int64, device=device),
        "ce_ev": torch.tensor(ce_list, dtype=torch.float32, device=device),
        "ce_is_merged": torch.zeros(n_specs, dtype=torch.float32, device=device),
        "ce_min": torch.full((n_specs,), -1.0, dtype=torch.float32, device=device),
        "ce_max": torch.full((n_specs,), -1.0, dtype=torch.float32, device=device),
        "inst_id": torch.full((n_specs,), 3, dtype=torch.int64, device=device),
        "base_peak_log": torch.full((n_specs,), 14.5, dtype=torch.float32, device=device),
        "bag_mol_idx": torch.tensor(bag_mol_idx, dtype=torch.int64, device=device),
        "bag_slot_idx": torch.tensor(bag_slot_idx, dtype=torch.int64, device=device),
        "n_mols": n_mols,
        "max_bag": max_bag,
    }


@torch.no_grad()
def run_t4_fp16_stress_test(
    model: DreaMS10226,
    device: torch.device,
    val_enveda_batch: dict[str, Any] | None = None,
    test_batch: dict[str, Any] | None = None,
    min_r: float = 0.9999,
) -> dict[str, Any]:
    """Mandatory T4-equivalent FP16 autocast stress test: asserts 0 NaN, 0 Inf, r >= 0.9999 vs FP32."""
    was_training = model.training
    model.eval()

    cases: list[tuple[str, dict[str, Any]]] = [
        ("synthetic_900_1800Da_multispec", _build_synthetic_extreme_batch(device, max_peaks=model.max_peaks))
    ]
    if val_enveda_batch is not None:
        cases.append(("val_enveda_np_250mols", val_enveda_batch))
    if test_batch is not None:
        cases.append(("test_parquet_400mols", test_batch))

    report: dict[str, Any] = {"min_r_threshold": min_r, "passed": True, "cases": {}}
    for cname, batch in cases:
        with torch.amp.autocast("cuda", enabled=False):
            z32, q32, sp32 = model.forward_spectra_to_mol(batch)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            z16, q16, sp16 = model.forward_spectra_to_mol(batch)

        z32f, z16f = z32.float(), z16.float()
        q32f, q16f = q32.float(), q16.float()
        sp16f = sp16.float()

        nan_z = int(torch.isnan(z16f).sum().item()) + int(torch.isnan(sp16f).sum().item())
        inf_z = int(torch.isinf(z16f).sum().item()) + int(torch.isinf(sp16f).sum().item())
        nan_q = int(torch.isnan(q16f).sum().item())
        inf_q = int(torch.isinf(q16f).sum().item())

        assert nan_z == 0 and inf_z == 0 and nan_q == 0 and inf_q == 0, (
            f"T4 FP16 STRESS TEST FAILED on {cname}: nan_z={nan_z}, inf_z={inf_z}, nan_q={nan_q}, inf_q={inf_q}"
        )

        r_z = float(torch.corrcoef(torch.stack([z32f.ravel(), z16f.ravel()]))[0, 1].item())
        r_q = float(torch.corrcoef(torch.stack([q32f.ravel(), q16f.ravel()]))[0, 1].item())
        max_diff_z = float((z32f - z16f).abs().max().item())
        max_diff_q = float((q32f - q16f).abs().max().item())

        assert r_z >= min_r and r_q >= min_r, (
            f"T4 FP16 CORRELATION FAILED on {cname}: r_z={r_z:.7f}, r_q={r_q:.7f} < {min_r}"
        )

        # Also check shortcut-invariance on synthetic case (flipping inst_id & base_peak_log must give 0 diff!)
        shortcut_diff = None
        if cname == "synthetic_900_1800Da_multispec":
            b_alt = dict(batch)
            b_alt["inst_id"] = torch.zeros_like(batch["inst_id"])
            b_alt["base_peak_log"] = torch.full_like(batch["base_peak_log"], -1.0)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                z16_alt, _, _ = model.forward_spectra_to_mol(b_alt)
            shortcut_diff = float((z16f - z16_alt.float()).abs().max().item())
            assert shortcut_diff == 0.0, f"mask_domain_shortcuts LEAKED: max_diff={shortcut_diff}"

        report["cases"][cname] = {
            "n_mols": int(batch["n_mols"]),
            "n_specs": int(batch["peak_mz"].shape[0]),
            "max_precursor_mz": round(float(batch["precursor_mz"].float().max().item()), 2),
            "nan_count": nan_z + nan_q,
            "inf_count": inf_z + inf_q,
            "r_fp_logits_vs_fp32": round(r_z, 7),
            "r_q_spec_vs_fp32": round(r_q, 7),
            "max_abs_diff_logits": round(max_diff_z, 5),
            "max_abs_diff_q": round(max_diff_q, 5),
            "shortcut_invariance_diff": shortcut_diff,
        }

    # Also test encode_molecules under FP16 autocast
    g = torch.Generator(device="cpu").manual_seed(777)
    dummy_fp = (torch.rand((32, FP_SELECTED_BITS), generator=g) > 0.90).float().to(device)
    dummy_m = torch.linspace(150.0, 1500.0, 32, device=device)
    dummy_f = torch.randn((32, FORMULA_DIM), generator=g).to(device) * 0.2
    with torch.amp.autocast("cuda", enabled=False):
        m32 = model.encode_molecules(dummy_fp, dummy_m, dummy_f)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        m16 = model.encode_molecules(dummy_fp, dummy_m, dummy_f)
    assert torch.isfinite(m16).all(), "T4 FP16 FAILED on encode_molecules!"
    r_m = float(torch.corrcoef(torch.stack([m32.float().ravel(), m16.float().ravel()]))[0, 1].item())
    assert r_m >= min_r, f"T4 FP16 CORRELATION FAILED on encode_molecules: r={r_m:.7f}"
    report["encode_molecules_r_vs_fp32"] = round(r_m, 7)

    if was_training:
        model.train()
    return report


def _split_param_groups(model: DreaMS10226):
    bb_decay, bb_nodecay, hd_decay, hd_nodecay = [], [], [], []
    for name, p in model.named_parameters():
        if name in ("backbone.fourier_enc.b", "backbone.fourier_enc.Fourier frequencies"):
            p.requires_grad = False
            continue
        is_bb = name.startswith("backbone.")
        is_nd = (
            p.ndim <= 1
            or name.endswith(".bias")
            or "norm" in name
            or "scales" in name
            or "emb" in name
            or "logit_scale" in name
            or "token" in name
        )
        if is_bb:
            (bb_nodecay if is_nd else bb_decay).append(p)
        else:
            (hd_nodecay if is_nd else hd_decay).append(p)
    return bb_decay, bb_nodecay, hd_decay, hd_nodecay


# ==============================================================================
# CLI & Main 4-GPU DDP Training Loop
# ==============================================================================
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train DreaMS-10226 (SSL-Pretrained DreaMS + ExtLib-Mega-Clean, FP16-safe, mask=True)"
    )
    p.add_argument("--val-fold", "--fold", dest="val_fold", type=int, default=0)
    p.add_argument("--pretrained-ckpt", type=str, default=DEFAULT_DREAMS_CKPT)
    p.add_argument("--out-dir", "--save-dir", dest="out_dir", type=str, default="")
    p.add_argument("--extlib-dir", type=str, default=EXTLIB_PACK_DIR)
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--steps-per-epoch", type=int, default=350)
    p.add_argument("--batch-local", type=int, default=320, help="Molecules per GPU (x4 GPUs = 1,280 global)")
    p.add_argument("--max-bag", type=int, default=8)
    p.add_argument("--max-peaks", type=int, default=60)
    p.add_argument("--single-spec-prob", type=float, default=0.25)
    p.add_argument("--ext-frac", type=float, default=0.40)
    p.add_argument("--d-head", type=int, default=512)
    p.add_argument("--n-mol-heads", type=int, default=8)
    p.add_argument("--d-mol-ff", type=int, default=1536)
    p.add_argument("--n-mol-layers", type=int, default=2)
    p.add_argument("--mol-enc-hidden", type=int, default=512)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--backbone-dropout", type=float, default=0.10)
    p.add_argument("--backbone-lr", type=float, default=1.5e-4)
    p.add_argument("--head-lr", type=float, default=6.0e-4)
    p.add_argument("--min-backbone-lr", type=float, default=4.0e-6)
    p.add_argument("--min-head-lr", type=float, default=1.5e-5)
    p.add_argument("--freeze-backbone-epochs", type=int, default=1)
    p.add_argument("--head-warmup-steps", type=int, default=200)
    p.add_argument("--backbone-warmup-steps", type=int, default=350)
    p.add_argument("--weight-decay", type=float, default=0.02)
    p.add_argument("--ema-decay", type=float, default=0.996)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--w-fp", type=float, default=1.0)
    p.add_argument("--w-aux-spec", type=float, default=0.20)
    p.add_argument("--w-contrast", type=float, default=0.06)
    p.add_argument("--w-bz-rank", type=float, default=0.005)
    p.add_argument("--bz-rank-temp", type=float, default=100.0)
    p.add_argument("--bit-weight-alpha", type=float, default=0.20)
    p.add_argument("--gc-fourier", action="store_true", default=True)
    p.add_argument("--no-gc-fourier", dest="gc_fourier", action="store_false")
    p.add_argument("--gc-transformer", action="store_true", default=False)
    p.add_argument("--eval-every", type=int, default=2)
    p.add_argument("--eval-spec-chunk", type=int, default=512)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--smoke-test", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not args.out_dir:
        args.out_dir = f"/workspace/casmi26/checkpoints/dreams_10226/fold{args.val_fold}"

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

    torch.manual_seed(SEED + rank + args.val_fold * 313)
    np.random.seed(SEED + rank + args.val_fold * 313)

    if rank == 0:
        os.makedirs(args.out_dir, exist_ok=True)
        print(
            f"[init] DreaMS-10226 (SSL-Pretrained + ExtLib-Mega-Clean, FP16-Safe, mask=True) DDP | "
            f"val_fold={args.val_fold} | world_size={world_size} | dev={torch.cuda.get_device_name(local_rank)} | "
            f"batch_local={args.batch_local} (global={args.batch_local * world_size}) | "
            f"epochs={args.epochs}x{args.steps_per_epoch}={args.epochs * args.steps_per_epoch:,} steps | "
            f"freeze_bb={args.freeze_backbone_epochs} | lr_bb={args.backbone_lr:.1e} lr_h={args.head_lr:.1e} | "
            f"bit_alpha={args.bit_weight_alpha:.2f} w_bz_rank={args.w_bz_rank} (T={args.bz_rank_temp}) | "
            f"gc_fourier={args.gc_fourier} gc_transformer={args.gc_transformer} | ema={args.ema_decay}",
            flush=True,
        )

    t_load = time.time()
    train_store = PackedDataStore10226(PACKED_DIR, val_fold=args.val_fold)
    combined_store = CombinedDataStore10226(train_store, ext_dir=args.extlib_dir, val_fold=args.val_fold)

    # Independent explicit 0%-leak assertion against ALL heldout fold-k + val_enveda_np canon_ik14
    heldout_ik14: set[str] = {
        train_store.mol_canon_ik14[i]
        for i in np.where((train_store.mol_fold == args.val_fold) | train_store.mol_is_enveda_np)[0].tolist()
    }
    gt_paths = [os.path.join(BENCH_DIR, "val_enveda_np_gt.parquet")]
    gt_paths.extend(sorted(glob.glob(os.path.join(BENCH_DIR, f"val_fold{args.val_fold}_*_gt.parquet"))))
    for gp in gt_paths:
        if os.path.exists(gp):
            heldout_ik14.update(pl.read_parquet(gp)["canon_ik14"].to_list())

    em_df = pl.read_parquet(os.path.join(args.extlib_dir, "unique_ext_mols.parquet"))
    ext_iks = em_df["canon_ik14"].to_list()
    train_ik14: set[str] = set()
    for tm in combined_store.u_train_mol_idx:
        if tm >= 0:
            train_ik14.add(train_store.mol_canon_ik14[int(tm)])
    for em in combined_store.u_ext_mol_idx:
        if em >= 0:
            train_ik14.add(ext_iks[int(em)])
    overlap = len(train_ik14 & heldout_ik14)
    assert overlap == 0, f"CRITICAL LEAK DETECTED: {overlap} heldout ik14 in train!"
    assert combined_store.n_enveda_np_in_train == 0, "CRITICAL: val_enveda_np leaked into train!"

    adduct_mult, adduct_off, adduct_chg, adduct_vocab_size = build_adduct_tables(PACKED_DIR)

    if rank == 0:
        print(
            f"[data] CombinedDataStore10226 loaded in {time.time() - t_load:.2f}s | "
            f"total_unique_mols={combined_store.n_total_mols:,} "
            f"(train={combined_store.n_tr_mols:,}, ext_novel={combined_store.n_nov_ext_mols:,}, "
            f"ext_shared={combined_store.n_shared_ext_mols:,}, ext_neg={combined_store.n_ext_neg_mols:,}) | "
            f"heldout_ik14={len(heldout_ik14):,} | overlap={overlap} (VERIFIED 0%) | "
            f"avg_on_bits={combined_store.mol_bit_freqs.sum():.1f}/10226",
            flush=True,
        )

    # Strictly-proper symmetric per-bit variance weights (pos_weight=1.0)
    if args.bit_weight_alpha > 0.0:
        bf = combined_store.mol_bit_freqs.astype(np.float64)
        var_b = bf * (1.0 - bf)
        w_bits = np.clip(np.power(var_b + 1e-4, -args.bit_weight_alpha), 0.5, 4.0)
        w_bits[bf <= 0.0] = 0.5
        w_bits = (w_bits / w_bits.mean()).astype(np.float32)
    else:
        w_bits = np.ones(FP_SELECTED_BITS, dtype=np.float32)
    bit_weights_t = torch.from_numpy(w_bits).to(device)

    model = DreaMS10226(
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
        init_bit_freqs=combined_store.mol_bit_freqs,
        gc_fourier=args.gc_fourier,
        gc_transformer=args.gc_transformer,
        eval_spec_chunk=args.eval_spec_chunk,
        mask_domain_shortcuts=True,
    ).to(device)
    assert model.mask_domain_shortcuts is True, "mask_domain_shortcuts MUST be True!"

    missing, unexpected = model.backbone.load_pretrained(args.pretrained_ckpt)
    assert len(missing) == 0 and len(unexpected) == 0, f"SSL backbone mismatch: {missing}, {unexpected}"
    unpacker = GPUFP10226Unpacker().to(device)

    n_params = sum(p.numel() for p in model.parameters())
    n_bb_params = sum(p.numel() for p in model.backbone.parameters())
    if rank == 0:
        print(
            f"[model] DreaMS-10226: {n_params/1e6:.2f}M total params "
            f"(SSL DreaMS backbone={n_bb_params/1e6:.2f}M, 0 missing / 0 unexpected from {os.path.basename(args.pretrained_ckpt)}, "
            f"est_fp16={n_params*2/1e6:.1f}MB) | mask_domain_shortcuts={model.mask_domain_shortcuts}",
            flush=True,
        )

    # Mandatory PRE-TRAINING T4-Equivalent FP16 Stress Test on Rank 0
    catalog = None
    eval_splits = None
    val_cache = None
    pre_fp16_report: dict[str, Any] = {}
    if rank == 0:
        val_enveda_batch = None
        if not args.smoke_test:
            catalog = CandidateCatalog10226()
            eval_splits, val_cache = build_eval_suite(train_store, catalog, args.val_fold, device)
            val_enveda_batch = eval_splits.get("val_enveda_np", {}).get("batch")
        if val_enveda_batch is None:
            val_enveda_batch, _ = load_eval_split_tensors("val_enveda_np", device=device, apply_timstof_pos_efix=True)
        pre_fp16_report = run_t4_fp16_stress_test(
            model, device, val_enveda_batch=val_enveda_batch, test_batch=None, min_r=0.9999
        )
        print(f"[PRE-TRAIN T4 FP16 STRESS TEST] PASSED: {json.dumps(pre_fp16_report)}", flush=True)

    if distributed:
        dist.barrier()

    # Split param groups BEFORE freezing so AdamW registers all groups cleanly
    bb_decay, bb_nodecay, hd_decay, hd_nodecay = _split_param_groups(model)
    optimizer = torch.optim.AdamW(
        [
            {"params": bb_decay, "lr": 0.0, "weight_decay": args.weight_decay, "group": "backbone"},
            {"params": bb_nodecay, "lr": 0.0, "weight_decay": 0.0, "group": "backbone"},
            {"params": hd_decay, "lr": 0.0, "weight_decay": args.weight_decay, "group": "head"},
            {"params": hd_nodecay, "lr": 0.0, "weight_decay": 0.0, "group": "head"},
        ],
        betas=(0.9, 0.95),
        fused=True,
    )

    ema = ModelEMA(model, decay=args.ema_decay) if rank == 0 else None

    bb_is_frozen = args.freeze_backbone_epochs > 0
    model.set_backbone_frozen(bb_is_frozen)
    ddp_model: nn.Module = (
        DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)
        if distributed
        else model
    )

    steps_ep = 10 if args.smoke_test else args.steps_per_epoch
    n_epochs_run = 2 if args.smoke_test else args.epochs
    total_steps = n_epochs_run * steps_ep
    unfreeze_step = args.freeze_backbone_epochs * steps_ep

    def get_lrs(step: int) -> tuple[float, float]:
        if step < args.head_warmup_steps:
            lr_h = args.head_lr * float(step + 1) / float(max(1, args.head_warmup_steps))
        else:
            prog_h = min(max((step - args.head_warmup_steps) / max(1, total_steps - args.head_warmup_steps), 0.0), 1.0)
            lr_h = args.min_head_lr + (args.head_lr - args.min_head_lr) * 0.5 * (1.0 + math.cos(math.pi * prog_h))

        if step < unfreeze_step:
            lr_b = 0.0
        else:
            b_step = step - unfreeze_step
            b_total = max(1, total_steps - unfreeze_step)
            if b_step < args.backbone_warmup_steps:
                lr_b = args.backbone_lr * float(b_step + 1) / float(max(1, args.backbone_warmup_steps))
            else:
                prog_b = min(
                    max((b_step - args.backbone_warmup_steps) / max(1, b_total - args.backbone_warmup_steps), 0.0), 1.0
                )
                lr_b = args.min_backbone_lr + (args.backbone_lr - args.min_backbone_lr) * 0.5 * (
                    1.0 + math.cos(math.pi * prog_b)
                )
        return lr_b, lr_h

    dataset = CombinedMassClusteredBagDataset(
        store=combined_store,
        rank=rank,
        world_size=world_size,
        batch_local=args.batch_local,
        steps_per_epoch=steps_ep,
        ext_frac=args.ext_frac,
        max_bag=args.max_bag,
        single_spec_prob=args.single_spec_prob,
        seed=SEED + 10226 + args.val_fold * 1009,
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
    config_dict.update(
        {
            "model_version": "dreams_10226_ssl_fp16safe_extlib_masked",
            "fp_dim": FP_SELECTED_BITS,
            "fp_total_bits": FP_TOTAL_BITS,
            "fp_packed_bytes": FP_PACKED_BYTES,
            "fp_bits_sha256": FP_BITS_SHA256,
            "mask_domain_shortcuts": True,
            "pos_weight": 1.0,
            "n_params": n_params,
            "n_backbone_params": n_bb_params,
            "adduct_vocab_size": adduct_vocab_size,
            "n_train_mols_orig": combined_store.n_tr_mols,
            "n_extlib_novel_mols": combined_store.n_nov_ext_mols,
            "n_extlib_shared_mols": combined_store.n_shared_ext_mols,
            "n_extlib_dropped_heldout": combined_store.n_ext_dropped_fold,
            "heldout_foldk_ik14_count": len(heldout_ik14),
            "train_heldout_ik14_overlap": overlap,
            "n_total_unique_train_mols": combined_store.n_total_mols,
            "n_enveda_np_in_train": combined_store.n_enveda_np_in_train,
            "selector": "0.5 * val_foldk_np FUSED(cal z+1.00) + 0.5 * val_foldk_timstof FUSED(cal z+1.00)",
            "world_size": world_size,
            "pre_train_fp16_stress_test": pre_fp16_report if rank == 0 else {},
        }
    )
    if rank == 0 and not args.smoke_test:
        with open(os.path.join(args.out_dir, "config.json"), "w") as f:
            json.dump(config_dict, f, indent=2)

    history: list[dict[str, Any]] = []
    best_score = -1.0
    best_epoch = -1
    global_step = 0

    for epoch in range(1, n_epochs_run + 1):
        if bb_is_frozen and epoch > args.freeze_backbone_epochs:
            bb_is_frozen = False
            if distributed:
                del ddp_model
                gc.collect()
                torch.cuda.empty_cache()
                dist.barrier()
            model.set_backbone_frozen(False)
            if distributed:
                ddp_model = DDP(
                    model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False
                )
            if rank == 0:
                print(
                    f"[unfreeze] Epoch {epoch:02d}: Unfroze SSL DreaMS backbone ({n_bb_params/1e6:.2f}M params) "
                    f"+ meta_to_backbone with lr_bb={args.backbone_lr:.1e} ({args.backbone_warmup_steps}-step warmup)",
                    flush=True,
                )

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

            bce_mol = F.binary_cross_entropy_with_logits(mol_fp_logits.float(), fp_bits, reduction="none")
            loss_fp = (bce_mol * bit_weights_t).mean()

            bce_spec = F.binary_cross_entropy_with_logits(
                spec_fp_logits.float(), fp_bits[bag_mol_idx], reduction="none"
            )
            loss_aux = (bce_spec * bit_weights_t).mean()

            loss_ctr, ctr_acc = symmetric_infonce_loss(q_spec, m_mol, scale)

            if args.w_bz_rank > 0.0:
                loss_bz, bz_acc = global_bz_ranking_loss(
                    mol_fp_logits,
                    gpu_batch["fp_packed"],
                    unpacker,
                    rank,
                    world_size,
                    temp=args.bz_rank_temp,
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
            ep_bz += float(loss_bz.item())
            ep_bz_acc += float(bz_acc)
            ep_specs += n_specs
            n_steps += 1

            if rank == 0 and (args.smoke_test or n_steps % 100 == 0):
                dt = time.time() - t_ep
                sps = n_steps / max(dt, 1e-6)
                mem_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
                print(
                    f"[ep {epoch:02d}/{n_epochs_run:02d} | step {n_steps:3d}/{steps_ep}] "
                    f"loss={ep_loss/n_steps:.4f} (fp={ep_fp/n_steps:.4f} aux={ep_aux/n_steps:.4f} "
                    f"ctr={ep_ctr/n_steps:.3f}({ep_acc/n_steps:.3f}) bz={ep_bz/n_steps:.3f}({ep_bz_acc/n_steps:.3f})) | "
                    f"lr_bb={lr_b:.1e} lr_h={lr_h:.1e} | {sps:.2f} it/s | "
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
            continue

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
                    fp16_sd = make_dreams_fp16_state_dict(ema.ema)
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

    # Final Verification, T4 FP16 Stress Test, OOF Dump, Test Preds & Zero-FP32 Cleanup
    if not args.smoke_test and rank == 0:
        fp16_path = os.path.join(args.out_dir, "best_ema_fp16.pt")
        if os.path.exists(fp16_path):
            print(f"\n=== FINAL EVAL + POST-TRAIN T4 FP16 STRESS TEST (Epoch {best_epoch}) ===", flush=True)
            ver = verify_dreams_fp16_checkpoint(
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

            test_batch, test_meta = load_eval_split_tensors("test", device=device, apply_timstof_pos_efix=True)
            post_fp16_report = run_t4_fp16_stress_test(
                ema.ema,
                device,
                val_enveda_batch=val_enveda_batch,
                test_batch=test_batch,
                min_r=0.9999,
            )
            print(f"[POST-TRAIN T4 FP16 STRESS TEST] PASSED: {json.dumps(post_fp16_report)}", flush=True)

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

            # Time 400-mol test.parquet encode under FP16 autocast (matching Kaggle T4!)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
                _ = ema.ema.forward_spectra_to_mol(test_batch)
            torch.cuda.synchronize(device)
            t_t0 = time.time()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
                test_fp_logits, test_q_spec, _ = ema.ema.forward_spectra_to_mol(test_batch)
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

            # Ensure ZERO redundant fp32 checkpoints remain on disk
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
                "n_backbone_params": n_bb_params,
                "mask_domain_shortcuts": True,
                "n_total_unique_train_mols": combined_store.n_total_mols,
                "n_extlib_novel_mols": combined_store.n_nov_ext_mols,
                "n_extlib_dropped_heldout": combined_store.n_ext_dropped_fold,
                "heldout_foldk_ik14_count": len(heldout_ik14),
                "train_heldout_ik14_overlap": overlap,
                "n_enveda_np_in_train": combined_store.n_enveda_np_in_train,
                "fp16_verification": ver,
                "pre_train_fp16_stress_test": pre_fp16_report,
                "post_train_fp16_stress_test": post_fp16_report,
                "latency_rtx5090_test_400mols_fp16_ms": round(test_spec_ms, 2),
                "final_eval": final_ev,
                "head_to_head_val_enveda_np": h2h,
            }
            with open(os.path.join(args.out_dir, "final_summary.json"), "w") as f:
                json.dump(summary, f, indent=2)
            print(
                f"[final] DreaMS-10226 Fold {args.val_fold} complete! best_ema_fp16.pt={ver['size_mb']:.2f} MB | "
                f"test 400 mols FP16 encode={test_spec_ms:.1f}ms",
                flush=True,
            )

    if distributed:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
