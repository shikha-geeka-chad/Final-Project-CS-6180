#!/usr/bin/env python3
"""Standalone Pure-PyTorch DualLGD FP2Mol + ELRT (Exact Long-Range Transition) Inference Engine.

Zero pytorch_lightning / torch_geometric / hydra / wandb runtime dependencies.
Compatible with PyTorch 2.x (weights_only=True clean bundle loading) and RDKit 2026.03.3.

Adapted cleanly from DualLGD (MIT License, Copyright 2026 Xujun Che, Xiuxia Du, Depeng Xu;
https://github.com/du-lab-data-science/DualLGD) with bit-exact architectural & sampling parity.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

# Default FP2Mol atom decoder & constants (overridden by checkpoint metadata if present)
DEFAULT_ATOM_DECODER: List[str] = ["C", "O", "P", "N", "S", "Cl", "F", "H"]
ATOM_TO_VALENCY: Dict[str, int] = {
    "H": 1, "B": 3, "C": 4, "N": 3, "O": 2, "F": 1, "Si": 4, "P": 3, "S": 2,
    "Cl": 1, "As": 3, "Se": 2, "Br": 1, "I": 1,
}
ATOM_TO_WEIGHT: Dict[str, int] = {
    "H": 1, "B": 11, "C": 12, "N": 14, "O": 16, "F": 19, "Si": 28, "P": 31, "S": 32,
    "Cl": 35, "As": 75, "Se": 79, "Br": 80, "I": 127,
}
BOND_TYPES = [
    None,
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
]
ATOM_VALENCY_BY_Z = {6: 4, 7: 3, 8: 2, 9: 1, 15: 3, 16: 2, 17: 1, 35: 1, 53: 1}
_FORMULA_RE = re.compile(r"([A-Z][a-z]?)(\d*)")


# ==============================================================================
# Basic PlaceHolder & Masking Utilities
# ==============================================================================
class PlaceHolder:
    __slots__ = ("X", "E", "y")

    def __init__(self, X: torch.Tensor, E: torch.Tensor, y: torch.Tensor):
        self.X = X
        self.E = E
        self.y = y

    def type_as(self, x: torch.Tensor) -> "PlaceHolder":
        self.X = self.X.type_as(x)
        self.E = self.E.type_as(x)
        self.y = self.y.type_as(x)
        return self

    def mask(self, node_mask: torch.Tensor, collapse: bool = False) -> "PlaceHolder":
        x_mask = node_mask.unsqueeze(-1)
        e_mask1 = x_mask.unsqueeze(2)
        e_mask2 = x_mask.unsqueeze(1)
        if collapse:
            self.X = torch.argmax(self.X, dim=-1)
            self.E = torch.argmax(self.E, dim=-1)
            self.X[node_mask == 0] = -1
            self.E[(e_mask1 * e_mask2).squeeze(-1) == 0] = -1
        else:
            self.X = self.X * x_mask
            self.E = self.E * e_mask1 * e_mask2
        return self


def masked_softmax(x: torch.Tensor, mask: torch.Tensor, **kwargs) -> torch.Tensor:
    mask = mask.bool()
    while mask.dim() < x.dim():
        mask = mask.unsqueeze(-1)
    dim = kwargs.get("dim", -1)
    x_masked = x.masked_fill(~mask, torch.finfo(x.dtype).min)
    probs = torch.softmax(x_masked, **kwargs)
    probs = probs.masked_fill(~mask, 0.0)
    valid_rows = mask.any(dim=dim, keepdim=True)
    probs = probs.masked_fill(~valid_rows, 0.0)
    return probs


# ==============================================================================
# Core DualLGD Layers (exact state_dict parameter names)
# ==============================================================================
class Xtoy(nn.Module):
    def __init__(self, dx: int, dy: int):
        super().__init__()
        self.lin = nn.Linear(4 * dx, dy)

    def forward(self, X: torch.Tensor, x_mask: torch.Tensor) -> torch.Tensor:
        x_mask = x_mask.expand(-1, -1, X.shape[-1])
        float_imask = 1 - x_mask.float()
        denom = torch.sum(x_mask, dim=1).clamp_min(1)
        m = X.sum(dim=1) / denom
        mi = (X + 1e5 * float_imask).min(dim=1)[0]
        ma = (X - 1e5 * float_imask).max(dim=1)[0]
        std = torch.sum(((X - m[:, None, :]) ** 2) * x_mask, dim=1) / denom
        z = torch.hstack((m, mi, ma, std))
        return self.lin(z)


class Etoy(nn.Module):
    def __init__(self, d: int, dy: int):
        super().__init__()
        self.lin = nn.Linear(4 * d, dy)

    def forward(self, E: torch.Tensor, e_mask1: torch.Tensor, e_mask2: torch.Tensor) -> torch.Tensor:
        mask = (e_mask1 * e_mask2).expand(-1, -1, -1, E.shape[-1])
        float_imask = 1 - mask.float()
        divide = torch.sum(mask, dim=(1, 2)).clamp_min(1)
        m = E.sum(dim=(1, 2)) / divide
        mi = (E + 1e5 * float_imask).min(dim=2)[0].min(dim=1)[0]
        ma = (E - 1e5 * float_imask).max(dim=2)[0].max(dim=1)[0]
        std = torch.sum(((E - m[:, None, None, :]) ** 2) * mask, dim=(1, 2)) / divide
        z = torch.hstack((m, mi, ma, std))
        return self.lin(z)


class NodeEdgeBlock(nn.Module):
    def __init__(self, dx: int, de: int, dy: int, n_head: int, **kwargs):
        super().__init__()
        assert dx % n_head == 0, f"dx: {dx} -- n_head: {n_head}"
        self.dx = dx
        self.de = de
        self.dy = dy
        self.df = int(dx / n_head)
        self.n_head = n_head

        self.q = nn.Linear(dx, dx)
        self.k = nn.Linear(dx, dx)
        self.v = nn.Linear(dx, dx)

        self.e_add = nn.Linear(de, dx)
        self.e_mul = nn.Linear(de, dx)

        self.y_e_mul = nn.Linear(dy, dx)
        self.y_e_add = nn.Linear(dy, dx)

        self.y_x_mul = nn.Linear(dy, dx)
        self.y_x_add = nn.Linear(dy, dx)

        self.y_y = nn.Linear(dy, dy)
        self.x_y = Xtoy(dx, dy)
        self.e_y = Etoy(de, dy)

        self.x_out = nn.Linear(dx, dx)
        self.e_out = nn.Linear(dx, de)
        self.y_out = nn.Sequential(nn.Linear(dy, dy), nn.ReLU(), nn.Linear(dy, dy))

    def forward(self, X: torch.Tensor, E: torch.Tensor, y: torch.Tensor, node_mask: torch.Tensor):
        bs, n, _ = X.shape
        x_mask = node_mask.unsqueeze(-1).bool()
        x_mask_float = x_mask.to(X.dtype)
        e_mask1 = x_mask.unsqueeze(2)
        e_mask2 = x_mask.unsqueeze(1)
        e_mask = e_mask1 & e_mask2
        e_mask_float = e_mask.to(E.dtype)

        Q = (self.q(X) * x_mask_float).masked_fill(~x_mask, 0.0)
        K = (self.k(X) * x_mask_float).masked_fill(~x_mask, 0.0)

        Q = Q.reshape((Q.size(0), Q.size(1), self.n_head, self.df)).unsqueeze(2)
        K = K.reshape((K.size(0), K.size(1), self.n_head, self.df)).unsqueeze(1)

        Y = (Q * K) / math.sqrt(self.df)

        E1 = (self.e_mul(E) * e_mask_float).masked_fill(~e_mask, 0.0)
        E1 = E1.reshape((E.size(0), E.size(1), E.size(2), self.n_head, self.df))
        E2 = (self.e_add(E) * e_mask_float).masked_fill(~e_mask, 0.0)
        E2 = E2.reshape((E.size(0), E.size(1), E.size(2), self.n_head, self.df))

        Y = Y * (E1 + 1) + E2

        newE = Y.flatten(start_dim=3)
        ye1 = self.y_e_add(y).unsqueeze(1).unsqueeze(1)
        ye2 = self.y_e_mul(y).unsqueeze(1).unsqueeze(1)
        newE = ye1 + (ye2 + 1) * newE
        newE = self.e_out(newE).masked_fill(~e_mask, 0.0)

        softmax_mask = e_mask2.expand(-1, n, -1, self.n_head)
        attn = masked_softmax(Y, softmax_mask, dim=2)

        V = (self.v(X) * x_mask_float).masked_fill(~x_mask, 0.0)
        V = V.reshape((V.size(0), V.size(1), self.n_head, self.df)).unsqueeze(1)
        weighted_V = (attn * V).sum(dim=2).flatten(start_dim=2)

        yx1 = self.y_x_add(y).unsqueeze(1)
        yx2 = self.y_x_mul(y).unsqueeze(1)
        newX = yx1 + (yx2 + 1) * weighted_V
        newX = self.x_out(newX).masked_fill(~x_mask, 0.0)

        y_new = self.y_y(y) + self.x_y(X, x_mask) + self.e_y(E, e_mask1, e_mask2)
        y_new = self.y_out(y_new)
        return newX, newE, y_new


class XEyTransformerLayer(nn.Module):
    def __init__(
        self,
        dx: int,
        de: int,
        dy: int,
        n_head: int,
        dim_ffX: int = 2048,
        dim_ffE: int = 128,
        dim_ffy: int = 2048,
        dropout: float = 0.1,
        layer_norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.self_attn = NodeEdgeBlock(dx, de, dy, n_head)

        self.linX1 = nn.Linear(dx, dim_ffX)
        self.linX2 = nn.Linear(dim_ffX, dx)
        self.normX1 = nn.LayerNorm(dx, eps=layer_norm_eps)
        self.normX2 = nn.LayerNorm(dx, eps=layer_norm_eps)
        self.dropoutX1 = nn.Dropout(dropout)
        self.dropoutX2 = nn.Dropout(dropout)
        self.dropoutX3 = nn.Dropout(dropout)

        self.linE1 = nn.Linear(de, dim_ffE)
        self.linE2 = nn.Linear(dim_ffE, de)
        self.normE1 = nn.LayerNorm(de, eps=layer_norm_eps)
        self.normE2 = nn.LayerNorm(de, eps=layer_norm_eps)
        self.dropoutE1 = nn.Dropout(dropout)
        self.dropoutE2 = nn.Dropout(dropout)
        self.dropoutE3 = nn.Dropout(dropout)

        self.lin_y1 = nn.Linear(dy, dim_ffy)
        self.lin_y2 = nn.Linear(dim_ffy, dy)
        self.norm_y1 = nn.LayerNorm(dy, eps=layer_norm_eps)
        self.norm_y2 = nn.LayerNorm(dy, eps=layer_norm_eps)
        self.dropout_y1 = nn.Dropout(dropout)
        self.dropout_y2 = nn.Dropout(dropout)
        self.dropout_y3 = nn.Dropout(dropout)

        self.activation = F.relu

    def forward(self, X: torch.Tensor, E: torch.Tensor, y: torch.Tensor, node_mask: torch.Tensor):
        newX, newE, new_y = self.self_attn(X, E, y, node_mask=node_mask)
        X = self.normX1(X + self.dropoutX1(newX))
        E = self.normE1(E + self.dropoutE1(newE))
        y = self.norm_y1(y + self.dropout_y1(new_y))

        X = self.normX2(X + self.dropoutX3(self.linX2(self.dropoutX2(self.activation(self.linX1(X))))))
        E = self.normE2(E + self.dropoutE3(self.linE2(self.dropoutE2(self.activation(self.linE1(E))))))
        y = self.norm_y2(y + self.dropout_y3(self.lin_y2(self.dropout_y2(self.activation(self.lin_y1(y))))))
        return X, E, y


class FeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FiLMConditioner(nn.Module):
    def __init__(self, feature_dim: int, cond_dim: int):
        super().__init__()
        self.gamma = nn.Linear(cond_dim, feature_dim)
        self.beta = nn.Linear(cond_dim, feature_dim)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        return (1.0 + self.gamma(cond).unsqueeze(1)) * x + self.beta(cond).unsqueeze(1)


def _orthogonal_gaussian_random_matrix(
    num_features: int, head_dim: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    num_full_blocks = num_features // head_dim
    blocks = []
    for _ in range(num_full_blocks):
        q, _ = torch.linalg.qr(torch.randn(head_dim, head_dim, device=device, dtype=dtype), mode="reduced")
        blocks.append(q.transpose(0, 1))
    remainder = num_features - num_full_blocks * head_dim
    if remainder > 0:
        q, _ = torch.linalg.qr(torch.randn(head_dim, head_dim, device=device, dtype=dtype), mode="reduced")
        blocks.append(q.transpose(0, 1)[:remainder])
    matrix = torch.cat(blocks, dim=0)
    scale = math.sqrt(num_full_blocks + remainder / head_dim) if (num_full_blocks > 0 or remainder > 0) else 1.0
    return matrix / max(scale, 1e-8)


class PerformerFeatureMap(nn.Module):
    def __init__(
        self,
        head_dim: int,
        num_features: int,
        kernel: str = "positive",
        feature_type: str = "orthogonal",
        redraw_on_forward: bool = False,
    ):
        super().__init__()
        self.head_dim = head_dim
        self.num_features = max(1, int(num_features))
        self.kernel = kernel.lower()
        self.feature_type = feature_type.lower()
        self.redraw_on_forward = redraw_on_forward
        self.register_buffer("random_features", torch.empty(0), persistent=False)

    def _build_random_features(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if self.feature_type == "orthogonal":
            return _orthogonal_gaussian_random_matrix(self.num_features, self.head_dim, device, dtype)
        return torch.randn(self.num_features, self.head_dim, device=device, dtype=dtype)

    def _get_random_features(self, x: torch.Tensor) -> torch.Tensor:
        if (
            self.random_features.numel() == 0
            or self.random_features.device != x.device
            or self.random_features.dtype != x.dtype
            or self.redraw_on_forward
        ):
            self.random_features = self._build_random_features(x.device, x.dtype)
        return self.random_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x * (self.head_dim ** -0.25)
        rf = self._get_random_features(x)
        proj = torch.einsum("bhnd,md->bhnm", x, rf).clamp(min=-20.0, max=20.0)
        x_norm_sq = x.square().sum(dim=-1, keepdim=True).clamp(max=30.0)
        if self.kernel == "positive":
            return torch.exp(-0.5 * x_norm_sq) * torch.exp(proj) / math.sqrt(self.num_features)
        h = torch.exp(0.5 * x_norm_sq)
        phase = 2.0 * math.pi * proj
        return h / math.sqrt(self.num_features) * torch.cat([torch.sin(phase), torch.cos(phase)], dim=-1)


class PerformerSelfAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        dropout: float,
        performer_num_features: int,
        performer_kernel: str,
        performer_feature_type: str,
        performer_redraw_on_forward: bool,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.eps = 1e-8
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
        self.feature_map = PerformerFeatureMap(
            head_dim=self.head_dim,
            num_features=performer_num_features,
            kernel=performer_kernel,
            feature_type=performer_feature_type,
            redraw_on_forward=performer_redraw_on_forward,
        )

    def forward(self, x: torch.Tensor, token_mask: torch.Tensor) -> torch.Tensor:
        bsz, num_tokens, dim = x.shape
        q = self.q_proj(x).view(bsz, num_tokens, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = self.k_proj(x).view(bsz, num_tokens, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = self.v_proj(x).view(bsz, num_tokens, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        mask_f = token_mask.unsqueeze(1).unsqueeze(-1).to(q.dtype)
        q = self.feature_map(q) * mask_f
        k = self.feature_map(k) * mask_f
        v = v * mask_f
        kv = torch.einsum("bhnm,bhnd->bhmd", k, v)
        k_sum = k.sum(dim=2)
        num = torch.einsum("bhnm,bhmd->bhnd", q, kv)
        den = torch.einsum("bhnm,bhm->bhn", q, k_sum).unsqueeze(-1)
        out = (num / (den + self.eps)).permute(0, 2, 1, 3).reshape(bsz, num_tokens, dim)
        out = self.dropout(self.out_proj(out))
        return out * token_mask.unsqueeze(-1).to(out.dtype)


class ELUPlusOneSelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, dropout: float):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.eps = 1e-8
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, token_mask: torch.Tensor) -> torch.Tensor:
        bsz, num_tokens, dim = x.shape
        q = self.q_proj(x).view(bsz, num_tokens, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = self.k_proj(x).view(bsz, num_tokens, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = self.v_proj(x).view(bsz, num_tokens, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        mask_f = token_mask.unsqueeze(1).unsqueeze(-1).to(q.dtype)
        q = (F.elu(q) + 1.0) * mask_f
        k = (F.elu(k) + 1.0) * mask_f
        v = v * mask_f
        kv = torch.einsum("bhnm,bhnd->bhmd", k, v)
        k_sum = k.sum(dim=2)
        num = torch.einsum("bhnm,bhmd->bhnd", q, kv)
        den = torch.einsum("bhnm,bhm->bhn", q, k_sum).unsqueeze(-1)
        out = (num / (den + self.eps)).permute(0, 2, 1, 3).reshape(bsz, num_tokens, dim)
        out = self.dropout(self.out_proj(out))
        return out * token_mask.unsqueeze(-1).to(out.dtype)


class SoftmaxSelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, dropout: float):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, token_mask: torch.Tensor) -> torch.Tensor:
        bsz, num_tokens, dim = x.shape
        q = self.q_proj(x).view(bsz, num_tokens, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = self.k_proj(x).view(bsz, num_tokens, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = self.v_proj(x).view(bsz, num_tokens, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        scores = torch.einsum("bhid,bhjd->bhij", q, k) * self.scale
        valid_pairs = token_mask.unsqueeze(1).unsqueeze(-1) & token_mask.unsqueeze(1).unsqueeze(-2)
        valid_rows = valid_pairs.any(dim=-1, keepdim=True)
        scores = scores.masked_fill(~valid_pairs, torch.finfo(scores.dtype).min).masked_fill(~valid_rows, 0.0)
        attn = self.dropout(torch.softmax(scores, dim=-1)) * valid_rows.to(scores.dtype)
        v = v * token_mask.unsqueeze(1).unsqueeze(-1).to(v.dtype)
        out = torch.einsum("bhij,bhjd->bhid", attn, v).permute(0, 2, 1, 3).reshape(bsz, num_tokens, dim)
        return self.dropout(self.out_proj(out)) * token_mask.unsqueeze(-1).to(out.dtype)


class DualAttentionBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        global_dim: int,
        num_heads: int,
        dropout: float,
        performer_num_features: int,
        performer_kernel: str,
        performer_feature_type: str,
        performer_redraw_on_forward: bool,
        attention_type: str,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        attention_type = attention_type.lower()
        if attention_type == "performer":
            self.attn = PerformerSelfAttention(
                dim=dim,
                num_heads=num_heads,
                dropout=dropout,
                performer_num_features=performer_num_features,
                performer_kernel=performer_kernel,
                performer_feature_type=performer_feature_type,
                performer_redraw_on_forward=performer_redraw_on_forward,
            )
        elif attention_type == "elu_plus_one":
            self.attn = ELUPlusOneSelfAttention(dim=dim, num_heads=num_heads, dropout=dropout)
        elif attention_type == "softmax":
            self.attn = SoftmaxSelfAttention(dim=dim, num_heads=num_heads, dropout=dropout)
        else:
            raise ValueError(f"Unsupported attention_type: {attention_type}")
        self.ffn = FeedForward(dim, dim * 4, dropout)
        self.global_proj = nn.Linear(dim, global_dim)

    def forward(self, x: torch.Tensor, y: torch.Tensor, token_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = x + self.attn(self.norm1(x), token_mask)
        x = x + self.ffn(self.norm2(x))
        x = x * token_mask.unsqueeze(-1).to(x.dtype)
        denom = token_mask.sum(dim=1, keepdim=True).clamp_min(1).to(x.dtype)
        pooled = (x * token_mask.unsqueeze(-1).to(x.dtype)).sum(dim=1) / denom
        y = y + self.global_proj(pooled)
        return x, y


class MaskedCrossAttention(nn.Module):
    def __init__(self, q_dim: int, kv_dim: int, num_heads: int, dropout: float):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = q_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.q_proj = nn.Linear(q_dim, q_dim)
        self.k_proj = nn.Linear(kv_dim, q_dim)
        self.v_proj = nn.Linear(kv_dim, q_dim)
        self.out_proj = nn.Linear(q_dim, q_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        q_x: torch.Tensor,
        kv_x: torch.Tensor,
        q_mask: torch.Tensor,
        kv_mask: torch.Tensor,
        local_mask: torch.Tensor,
    ) -> torch.Tensor:
        bsz, q_tokens, q_dim = q_x.shape
        kv_tokens = kv_x.size(1)
        q = self.q_proj(q_x).view(bsz, q_tokens, self.num_heads, self.head_dim)
        k = self.k_proj(kv_x).view(bsz, kv_tokens, self.num_heads, self.head_dim)
        v = self.v_proj(kv_x).view(bsz, kv_tokens, self.num_heads, self.head_dim)
        kv_mask_f = kv_mask.unsqueeze(-1).unsqueeze(-1).to(k.dtype)
        k = k * kv_mask_f
        v = v * kv_mask_f
        scores = torch.einsum("bihd,bjhd->bhij", q, k) * self.scale
        valid_pairs = q_mask.unsqueeze(-1) & kv_mask.unsqueeze(-2) & local_mask
        valid_rows = valid_pairs.any(dim=-1, keepdim=True)
        scores = scores.masked_fill(~valid_pairs.unsqueeze(1), torch.finfo(scores.dtype).min)
        scores = scores.masked_fill(~valid_rows.unsqueeze(1), 0.0)
        attn = self.dropout(torch.softmax(scores, dim=-1)) * valid_rows.unsqueeze(1).to(scores.dtype)
        out = torch.einsum("bhij,bjhd->bihd", attn, v).reshape(bsz, q_tokens, q_dim)
        return self.out_proj(out) * q_mask.unsqueeze(-1).to(out.dtype)


class DualLGD(nn.Module):
    def __init__(
        self,
        n_layers: int,
        input_dims: Dict[str, int],
        hidden_dims: Dict[str, int],
        hidden_mlp_dims: Dict[str, int],
        output_dims: Dict[str, int],
        num_heads: int = 8,
        dropout: float = 0.1,
        attention_dropout: float = 0.1,
        duallgd: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()
        cfg = duallgd or {}
        self.n_layers = int(n_layers)
        self.out_dim_X = int(output_dims["X"])
        self.out_dim_E = int(output_dims["E"])
        self.out_dim_y = int(output_dims["y"])

        self.hidden_primal = int(hidden_dims["dx"])
        self.hidden_dual = int(hidden_dims.get("de", hidden_dims["dx"]))
        self.hidden_global = int(hidden_dims["dy"])

        self.use_primal_stream = bool(cfg.get("use_primal_stream", True))
        self.use_dual_stream = bool(cfg.get("use_dual_stream", True))
        self.use_dual_graph = self.use_dual_stream
        self.use_dual_linegraph_mask = bool(cfg.get("use_dual_linegraph_mask", True))
        self.use_linear_dual_attention = bool(cfg.get("use_linear_dual_attention", True))
        self.use_attention_only_dual_block = bool(cfg.get("use_attention_only_dual_block", False))
        self.linear_attention_type = str(cfg.get("linear_attention_type", "performer")).lower()
        self.dual_attention_type = str(cfg.get("dual_attention_type", self.linear_attention_type)).lower()
        requested_cross = bool(cfg.get("use_cross_attention", True))
        self.cross_attention_mode = str(cfg.get("cross_attention_mode", "bidirectional")).lower()
        self.cross_attention_use_incidence_mask = bool(cfg.get("cross_attention_use_incidence_mask", True))
        self.edge_readout_source = str(cfg.get("edge_readout_source", "dual")).lower()
        if not self.use_dual_graph:
            self.edge_readout_source = "primal"
        self.performer_kernel = str(cfg.get("performer_kernel", "positive")).lower()
        self.performer_feature_type = str(cfg.get("performer_feature_type", "orthogonal")).lower()
        self.performer_num_features = int(cfg.get("performer_num_features", 128))
        self.performer_redraw_on_forward = bool(cfg.get("performer_redraw_on_forward", False))
        self.dynamic_dual_edge_from_primal = bool(cfg.get("dynamic_dual_edge_from_primal", True))
        self.max_dense_dual_nodes = int(cfg.get("max_dense_dual_nodes", 4096))
        self.edge_diffusion_only = bool(cfg.get("edge_diffusion_only", True))

        self.use_cross_attention = requested_cross and self.cross_attention_mode != "none" and self.use_dual_graph
        self.enable_p_from_d = self.use_cross_attention and self.cross_attention_mode in {"bidirectional", "dual_to_primal"}
        self.enable_d_from_p = self.use_cross_attention and self.cross_attention_mode in {"bidirectional", "primal_to_dual"}
        self.use_stable_cross_updates = not self.cross_attention_use_incidence_mask

        self.max_spd = int(cfg.get("max_spd", 8))
        self.max_centrality = int(cfg.get("max_centrality", 16))

        primal_heads = int(cfg.get("primal_heads", hidden_dims.get("n_head", num_heads)))
        dual_heads = int(cfg.get("dual_heads", hidden_dims.get("n_head", num_heads)))
        cross_heads = int(cfg.get("cross_heads", hidden_dims.get("n_head", num_heads)))

        primal_ffx = int(hidden_dims.get("dim_ffX", self.hidden_primal * 4))
        primal_ffe = int(hidden_dims.get("dim_ffE", self.hidden_dual * 2))
        primal_ffy = int(hidden_dims.get("dim_ffy", self.hidden_global * 2))
        dual_ffx = int(cfg.get("dual_dim_ffX", self.hidden_dual * 4))
        dual_ffe = int(cfg.get("dual_dim_ffE", self.hidden_dual * 2))
        dual_ffy = int(cfg.get("dual_dim_ffy", self.hidden_global * 2))

        self.mlp_in_X = nn.Sequential(
            nn.Linear(input_dims["X"], hidden_mlp_dims["X"]),
            nn.ReLU(),
            nn.Linear(hidden_mlp_dims["X"], self.hidden_primal),
            nn.ReLU(),
        )
        self.mlp_in_E = nn.Sequential(
            nn.Linear(input_dims["E"], hidden_mlp_dims["E"]),
            nn.ReLU(),
            nn.Linear(hidden_mlp_dims["E"], self.hidden_dual),
            nn.ReLU(),
        )
        self.mlp_in_y = nn.Sequential(
            nn.Linear(input_dims["y"], hidden_mlp_dims["y"]),
            nn.ReLU(),
            nn.Linear(hidden_mlp_dims["y"], self.hidden_global),
            nn.ReLU(),
        )

        self.dual_node_init = (
            nn.Sequential(
                nn.Linear(self.hidden_dual + 2 * self.hidden_primal, self.hidden_dual),
                nn.GELU(),
                nn.Linear(self.hidden_dual, self.hidden_dual),
            )
            if self.use_dual_graph
            else None
        )

        self._use_dense_dual_edges = self.use_dual_graph and (
            not self.use_linear_dual_attention and not self.use_attention_only_dual_block
        )
        if self._use_dense_dual_edges:
            self.shared_atom_to_dual_edge = nn.Sequential(
                nn.Linear(self.hidden_primal, self.hidden_dual),
                nn.GELU(),
                nn.Linear(self.hidden_dual, self.hidden_dual),
            )
            self.dual_non_shared_edge = nn.Parameter(torch.zeros(self.hidden_dual))
        else:
            self.shared_atom_to_dual_edge = None
            self.register_parameter("dual_non_shared_edge", None)

        self.primal_struct_proj = nn.Linear(2, self.hidden_dual)
        self.film_primal = FiLMConditioner(self.hidden_primal, self.hidden_global)
        self.film_dual = FiLMConditioner(self.hidden_dual, self.hidden_global) if self.use_dual_graph else None

        self.primal_layers = nn.ModuleList(
            [
                XEyTransformerLayer(
                    dx=self.hidden_primal,
                    de=self.hidden_dual,
                    dy=self.hidden_global,
                    n_head=primal_heads,
                    dim_ffX=primal_ffx,
                    dim_ffE=primal_ffe,
                    dim_ffy=primal_ffy,
                    dropout=dropout,
                )
                for _ in range(self.n_layers)
            ]
            if self.use_primal_stream
            else []
        )

        if self.use_dual_graph:
            if self.use_linear_dual_attention or self.use_attention_only_dual_block:
                attn_type = self.dual_attention_type if self.use_attention_only_dual_block else self.linear_attention_type
                self.dual_layers = nn.ModuleList(
                    [
                        DualAttentionBlock(
                            dim=self.hidden_dual,
                            global_dim=self.hidden_global,
                            num_heads=dual_heads,
                            dropout=attention_dropout,
                            performer_num_features=self.performer_num_features,
                            performer_kernel=self.performer_kernel,
                            performer_feature_type=self.performer_feature_type,
                            performer_redraw_on_forward=self.performer_redraw_on_forward,
                            attention_type=attn_type,
                        )
                        for _ in range(self.n_layers)
                    ]
                )
            else:
                self.dual_layers = nn.ModuleList(
                    [
                        XEyTransformerLayer(
                            dx=self.hidden_dual,
                            de=self.hidden_dual,
                            dy=self.hidden_global,
                            n_head=dual_heads,
                            dim_ffX=dual_ffx,
                            dim_ffE=dual_ffe,
                            dim_ffy=dual_ffy,
                            dropout=dropout,
                        )
                        for _ in range(self.n_layers)
                    ]
                )
        else:
            self.dual_layers = nn.ModuleList([])

        self.p_from_d = nn.ModuleList(
            [MaskedCrossAttention(self.hidden_primal, self.hidden_dual, cross_heads, attention_dropout) for _ in range(self.n_layers)]
            if self.enable_p_from_d
            else []
        )
        self.d_from_p = nn.ModuleList(
            [MaskedCrossAttention(self.hidden_dual, self.hidden_primal, cross_heads, attention_dropout) for _ in range(self.n_layers)]
            if self.enable_d_from_p
            else []
        )
        self.global_fuse = nn.ModuleList(
            [nn.Linear(2 * self.hidden_global + self.hidden_primal + self.hidden_dual, self.hidden_global) for _ in range(self.n_layers)]
        )
        self.global_norm = nn.ModuleList([nn.LayerNorm(self.hidden_global) for _ in range(self.n_layers)])

        self.mlp_out_X = (
            None
            if self.edge_diffusion_only
            else nn.Sequential(
                nn.Linear(self.hidden_primal, hidden_mlp_dims["X"]),
                nn.ReLU(),
                nn.Linear(hidden_mlp_dims["X"], output_dims["X"]),
            )
        )
        self.dual_out_E = nn.Sequential(
            nn.Linear(self.hidden_dual, hidden_mlp_dims["E"]),
            nn.ReLU(),
            nn.Linear(hidden_mlp_dims["E"], output_dims["E"]),
        )
        self.mlp_out_y = nn.Sequential(
            nn.Linear(self.hidden_global, hidden_mlp_dims["y"]),
            nn.ReLU(),
            nn.Linear(hidden_mlp_dims["y"], output_dims["y"]),
        )

        self._pair_index_cache: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        self._pair_dense_cache: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_pair_indices(self, num_nodes: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        if num_nodes not in self._pair_index_cache:
            self._pair_index_cache[num_nodes] = torch.triu_indices(num_nodes, num_nodes, offset=1)
        idx_i, idx_j = self._pair_index_cache[num_nodes]
        return idx_i.to(device), idx_j.to(device)

    def _get_dense_pair_cache(self, num_nodes: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        if num_nodes not in self._pair_dense_cache:
            idx_i, idx_j = self._get_pair_indices(num_nodes, torch.device("cpu"))
            same_ii = idx_i[:, None] == idx_i[None, :]
            same_ij = idx_i[:, None] == idx_j[None, :]
            same_ji = idx_j[:, None] == idx_i[None, :]
            same_jj = idx_j[:, None] == idx_j[None, :]
            line_adj = same_ii | same_ij | same_ji | same_jj
            shared = torch.full_like(same_ii, fill_value=-1, dtype=torch.long)
            shared = torch.where(same_ii, idx_i[:, None], shared)
            shared = torch.where(same_ij, idx_i[:, None], shared)
            shared = torch.where(same_ji, idx_j[:, None], shared)
            shared = torch.where(same_jj, idx_j[:, None], shared)
            self._pair_dense_cache[num_nodes] = (line_adj, shared)
        line_adj, shared = self._pair_dense_cache[num_nodes]
        return line_adj.to(device), shared.to(device)

    def _build_dual_edge_features(
        self, h_primal: torch.Tensor, shared_atom_idx: torch.Tensor, dual_pair_mask: torch.Tensor
    ) -> torch.Tensor:
        assert self.shared_atom_to_dual_edge is not None and self.dual_non_shared_edge is not None
        safe_idx = shared_atom_idx.clamp_min(0)
        shared_valid = (shared_atom_idx >= 0).unsqueeze(0)
        shared_feat = h_primal[:, safe_idx, :] * shared_valid.unsqueeze(-1).to(h_primal.dtype)
        dual_E = self.shared_atom_to_dual_edge(shared_feat)
        non_shared = dual_pair_mask & (~shared_valid)
        if non_shared.any():
            dual_E = dual_E + non_shared.unsqueeze(-1).to(dual_E.dtype) * self.dual_non_shared_edge.view(1, 1, 1, -1)
        return dual_E * dual_pair_mask.unsqueeze(-1).to(dual_E.dtype)

    def _compute_primal_structural_features(self, E_input: torch.Tensor, node_mask: torch.Tensor) -> torch.Tensor:
        edge_classes = E_input[..., : self.out_dim_E].argmax(dim=-1)
        adj = (edge_classes != 0) & node_mask.unsqueeze(-1) & node_mask.unsqueeze(-2)
        bsz, num_nodes, _ = adj.shape
        diag = torch.eye(num_nodes, device=adj.device, dtype=torch.bool).unsqueeze(0)
        adj = adj & (~diag)

        inf = self.max_spd + 1
        dist = torch.full((bsz, num_nodes, num_nodes), inf, device=adj.device, dtype=torch.long)
        dist[adj] = 1
        dist[diag.expand(bsz, -1, -1)] = 0
        for k in range(num_nodes):
            dist = torch.minimum(dist, dist[:, :, k].unsqueeze(-1) + dist[:, k, :].unsqueeze(1))

        dist_f = dist.clamp_max(inf).float() / float(inf)
        degree = adj.long().sum(dim=-1).clamp_max(self.max_centrality).float() / float(max(self.max_centrality, 1))
        cent = degree.unsqueeze(2) + degree.unsqueeze(1)
        struct_feat = torch.cat([dist_f.unsqueeze(-1), cent.unsqueeze(-1)], dim=-1)
        valid_pairs = node_mask.unsqueeze(-1) & node_mask.unsqueeze(-2)
        return struct_feat * valid_pairs.unsqueeze(-1).to(struct_feat.dtype)

    def _dual_masks_and_incidence(
        self,
        idx_i: torch.Tensor,
        idx_j: torch.Tensor,
        node_mask: torch.Tensor,
        line_adj: Optional[torch.Tensor] = None,
        build_pair_mask: bool = True,
    ):
        bsz, num_nodes = node_mask.shape
        num_pairs = idx_i.numel()
        dual_mask = node_mask[:, idx_i] & node_mask[:, idx_j]
        incidence = torch.zeros(bsz, num_nodes, num_pairs, device=node_mask.device, dtype=torch.bool)
        pair_ids = torch.arange(num_pairs, device=node_mask.device)
        incidence[:, idx_i, pair_ids] = True
        incidence[:, idx_j, pair_ids] = True
        incidence = incidence & node_mask.unsqueeze(-1) & dual_mask.unsqueeze(1)
        dual_pair_mask = None
        if build_pair_mask:
            if self.use_dual_linegraph_mask and line_adj is not None:
                dual_pair_mask = dual_mask.unsqueeze(-1) & dual_mask.unsqueeze(-2) & line_adj.unsqueeze(0)
            else:
                dual_pair_mask = dual_mask.unsqueeze(-1) & dual_mask.unsqueeze(-2)
        return dual_mask, dual_pair_mask, incidence

    def _scatter_dual_to_dense(
        self, dual_logits: torch.Tensor, idx_i: torch.Tensor, idx_j: torch.Tensor, num_nodes: int, node_mask: torch.Tensor
    ) -> torch.Tensor:
        bsz, _, edge_dim = dual_logits.shape
        out = torch.zeros(bsz, num_nodes, num_nodes, edge_dim, device=dual_logits.device, dtype=dual_logits.dtype)
        out[:, idx_i, idx_j, :] = dual_logits
        out[:, idx_j, idx_i, :] = dual_logits
        valid_pairs = node_mask.unsqueeze(-1) & node_mask.unsqueeze(-2)
        out = out * valid_pairs.unsqueeze(-1).to(out.dtype)
        diag = torch.eye(num_nodes, device=out.device, dtype=torch.bool).unsqueeze(0)
        return out.masked_fill(diag.unsqueeze(-1), 0.0)

    def forward(self, X: torch.Tensor, E: torch.Tensor, y: torch.Tensor, node_mask: torch.Tensor) -> PlaceHolder:
        _, num_nodes = X.shape[:2]
        X_to_out = X[..., : self.out_dim_X]
        E_to_out = E[..., : self.out_dim_E]
        y_to_out = y[..., : self.out_dim_y]

        h_primal = self.mlp_in_X(X)
        e_primal = self.mlp_in_E(E)
        e_primal = 0.5 * (e_primal + e_primal.transpose(1, 2))
        y_state = self.mlp_in_y(y)

        struct_feat = self._compute_primal_structural_features(E, node_mask)
        e_primal = e_primal + self.primal_struct_proj(struct_feat)

        idx_i = idx_j = incidence = h_dual = dual_mask = dual_pair_mask = shared_atom_idx = dual_E = None
        if self.use_dual_graph:
            idx_i, idx_j = self._get_pair_indices(num_nodes, X.device)
            line_adj = cached_shared = None
            if self._use_dense_dual_edges:
                line_adj, cached_shared = self._get_dense_pair_cache(num_nodes, X.device)
            assert self.dual_node_init is not None
            h_dual = self.dual_node_init(
                torch.cat([e_primal[:, idx_i, idx_j, :], h_primal[:, idx_i, :], h_primal[:, idx_j, :]], dim=-1)
            )
            if not self._use_dense_dual_edges:
                dual_mask, dual_pair_mask, incidence = self._dual_masks_and_incidence(
                    idx_i, idx_j, node_mask, line_adj=None, build_pair_mask=False
                )
            else:
                assert line_adj is not None and cached_shared is not None
                shared_atom_idx = cached_shared
                dual_mask, dual_pair_mask, incidence = self._dual_masks_and_incidence(
                    idx_i, idx_j, node_mask, line_adj=line_adj, build_pair_mask=True
                )
                assert dual_pair_mask is not None
                dual_E = self._build_dual_edge_features(h_primal, shared_atom_idx, dual_pair_mask)

        h_primal = h_primal * node_mask.unsqueeze(-1).to(h_primal.dtype)
        e_primal = e_primal * (node_mask.unsqueeze(-1) & node_mask.unsqueeze(-2)).unsqueeze(-1).to(e_primal.dtype)
        if h_dual is not None and dual_mask is not None:
            h_dual = h_dual * dual_mask.unsqueeze(-1).to(h_dual.dtype)
        if dual_E is not None and dual_pair_mask is not None:
            dual_E = dual_E * dual_pair_mask.unsqueeze(-1).to(dual_E.dtype)

        dual_tokens = h_dual.size(1) if h_dual is not None else 0

        for layer_idx in range(self.n_layers):
            if self.use_primal_stream:
                h_primal = self.film_primal(h_primal, y_state)
            if self.use_dual_graph and dual_tokens > 0:
                assert self.film_dual is not None and h_dual is not None
                h_dual = self.film_dual(h_dual, y_state)

            y_primal = y_state
            y_dual = y_state if self.use_dual_graph else y_state.new_zeros(y_state.shape)

            if self.use_primal_stream:
                h_primal, e_primal, y_primal = self.primal_layers[layer_idx](h_primal, e_primal, y_state, node_mask)

            if self.use_dual_graph and dual_tokens > 0:
                assert h_dual is not None and dual_mask is not None
                if self.use_linear_dual_attention or self.use_attention_only_dual_block:
                    h_dual, y_dual = self.dual_layers[layer_idx](h_dual, y_state, dual_mask)
                else:
                    assert dual_E is not None and dual_pair_mask is not None and shared_atom_idx is not None
                    if self.dynamic_dual_edge_from_primal:
                        dual_E = 0.5 * (dual_E + self._build_dual_edge_features(h_primal, shared_atom_idx, dual_pair_mask))
                    h_dual, dual_E, y_dual = self.dual_layers[layer_idx](h_dual, dual_E, y_state, dual_mask)
                    dual_E = dual_E * dual_pair_mask.unsqueeze(-1).to(dual_E.dtype)

            if (self.enable_p_from_d or self.enable_d_from_p) and dual_tokens > 0:
                assert h_dual is not None and dual_mask is not None and incidence is not None
                if self.cross_attention_use_incidence_mask:
                    p_from_d_mask, d_from_p_mask = incidence, incidence.transpose(1, 2)
                else:
                    p_from_d_mask = node_mask.unsqueeze(-1) & dual_mask.unsqueeze(-2)
                    d_from_p_mask = dual_mask.unsqueeze(-1) & node_mask.unsqueeze(-2)

                if self.use_stable_cross_updates:
                    hp_src = F.layer_norm(h_primal, (h_primal.size(-1),))
                    hd_src = F.layer_norm(h_dual, (h_dual.size(-1),))
                    p_delta = d_delta = None
                    if self.enable_p_from_d:
                        p_delta = self.p_from_d[layer_idx](hp_src, hd_src, node_mask, dual_mask, p_from_d_mask)
                        ratio = (incidence.sum(-1, keepdim=True).clamp_min(1) / p_from_d_mask.sum(-1, keepdim=True).clamp_min(1)).clamp(max=1.0)
                        p_delta = p_delta * torch.sqrt(ratio.to(p_delta.dtype))
                    if self.enable_d_from_p:
                        d_delta = self.d_from_p[layer_idx](hd_src, hp_src, dual_mask, node_mask, d_from_p_mask)
                        ratio = (incidence.transpose(1, 2).sum(-1, keepdim=True).clamp_min(1) / d_from_p_mask.sum(-1, keepdim=True).clamp_min(1)).clamp(max=1.0)
                        d_delta = d_delta * torch.sqrt(ratio.to(d_delta.dtype))
                    if p_delta is not None:
                        h_primal = h_primal + p_delta
                    if d_delta is not None:
                        h_dual = h_dual + d_delta
                else:
                    if self.enable_p_from_d:
                        h_primal = h_primal + self.p_from_d[layer_idx](h_primal, h_dual, node_mask, dual_mask, p_from_d_mask)
                    if self.enable_d_from_p:
                        h_dual = h_dual + self.d_from_p[layer_idx](h_dual, h_primal, dual_mask, node_mask, d_from_p_mask)

                h_primal = h_primal * node_mask.unsqueeze(-1).to(h_primal.dtype)
                h_dual = h_dual * dual_mask.unsqueeze(-1).to(h_dual.dtype)

            primal_denom = node_mask.sum(dim=1, keepdim=True).clamp_min(1).to(h_primal.dtype)
            pooled_primal = (h_primal * node_mask.unsqueeze(-1).to(h_primal.dtype)).sum(dim=1) / primal_denom
            if dual_tokens > 0:
                assert h_dual is not None and dual_mask is not None
                dual_denom = dual_mask.sum(dim=1, keepdim=True).clamp_min(1).to(h_dual.dtype)
                pooled_dual = (h_dual * dual_mask.unsqueeze(-1).to(h_dual.dtype)).sum(dim=1) / dual_denom
            else:
                pooled_dual = h_primal.new_zeros(h_primal.size(0), self.hidden_dual)

            fusion_in = torch.cat([y_primal, y_dual, pooled_primal, pooled_dual], dim=-1)
            y_state = self.global_norm[layer_idx](y_state + self.global_fuse[layer_idx](fusion_in))

        X_out = X_to_out if self.edge_diffusion_only else (self.mlp_out_X(h_primal) + X_to_out)  # type: ignore[misc]
        if self.edge_readout_source == "dual" and self.use_dual_graph:
            assert h_dual is not None and idx_i is not None and idx_j is not None
            dual_logits = self.dual_out_E(h_dual)
            E_out = self._scatter_dual_to_dense(dual_logits, idx_i, idx_j, num_nodes, node_mask) + E_to_out
            E_out = 0.5 * (E_out + E_out.transpose(1, 2))
        else:
            edge_logits = self.dual_out_E(e_primal)
            valid_pairs = node_mask.unsqueeze(-1) & node_mask.unsqueeze(-2)
            E_out = (edge_logits + E_to_out) * valid_pairs.unsqueeze(-1).to(edge_logits.dtype)
            diag = torch.eye(E_out.size(1), device=E_out.device, dtype=torch.bool).unsqueeze(0)
            E_out = E_out.masked_fill(diag.unsqueeze(-1), 0.0)
            E_out = 0.5 * (E_out + E_out.transpose(1, 2))

        y_out = self.mlp_out_y(y_state) + y_to_out
        return PlaceHolder(X=X_out, E=E_out, y=y_out).mask(node_mask)


# ==============================================================================
# Extra Graph & Molecular Features (Exact Parity with DualLGD/DiGress)
# ==============================================================================
def _safe_batch_eigh(mat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    mat = torch.nan_to_num(0.5 * (mat + mat.transpose(-1, -2)), nan=0.0, posinf=1e6, neginf=-1e6)
    eye = torch.eye(mat.size(-1), device=mat.device, dtype=mat.dtype).unsqueeze(0)
    for eps in (0.0, 1e-7, 1e-6, 1e-5, 1e-4):
        try:
            return torch.linalg.eigh(mat if eps == 0.0 else mat + eps * eye)
        except RuntimeError:
            continue
    evals, evecs = [], []
    for idx in range(mat.size(0)):
        m = mat[idx].detach().to(dtype=torch.float64, device="cpu")
        e_loc = torch.eye(m.size(0), dtype=torch.float64)
        ok = False
        for eps in (0.0, 1e-7, 1e-6, 1e-5, 1e-4):
            try:
                ev, evec = torch.linalg.eigh(m if eps == 0.0 else m + eps * e_loc)
                evals.append(ev.to(dtype=mat.dtype, device=mat.device))
                evecs.append(evec.to(dtype=mat.dtype, device=mat.device))
                ok = True
                break
            except RuntimeError:
                continue
        if not ok:
            evals.append(torch.zeros(m.size(0), device=mat.device, dtype=mat.dtype))
            evecs.append(torch.eye(m.size(0), device=mat.device, dtype=mat.dtype))
    return torch.stack(evals, dim=0), torch.stack(evecs, dim=0)


class DualLGDExtraFeatures:
    """Computes exact ExtraFeatures('all') + ExtraMolecularFeatures + t."""

    def __init__(
        self,
        max_n_nodes: int,
        atom_decoder: Sequence[str],
        extra_features_type: Optional[str] = "all",
    ):
        self.max_n_nodes = int(max_n_nodes)
        self.extra_features_type = extra_features_type
        self.valencies = [ATOM_TO_VALENCY.get(a, 0) for a in atom_decoder]
        self.atom_weight_list = torch.tensor([ATOM_TO_WEIGHT.get(a, 0) for a in atom_decoder], dtype=torch.float32)
        self.max_weight = float(max(self.atom_weight_list.tolist()))

    def _k_cycles(self, adj: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        k1 = adj.float()
        d = k1.sum(dim=-1)
        k2 = k1 @ k1
        k3 = k2 @ k1
        k4 = k3 @ k1
        k5 = k4 @ k1
        k6 = k5 @ k1

        c3 = torch.diagonal(k3, dim1=-2, dim2=-1)
        k3x, k3y = (c3 / 2).unsqueeze(-1), (c3.sum(dim=-1) / 6).unsqueeze(-1)

        diag_a4 = torch.diagonal(k4, dim1=-2, dim2=-1)
        c4 = diag_a4 - d * (d - 1) - (k1 @ d.unsqueeze(-1)).sum(dim=-1)
        k4x, k4y = (c4 / 2).unsqueeze(-1), (c4.sum(dim=-1) / 8).unsqueeze(-1)

        diag_a5 = torch.diagonal(k5, dim1=-2, dim2=-1)
        tri = c3 / 2
        joint = k2 * k1
        prod = 2 * (joint @ d.unsqueeze(-1)).squeeze(-1)
        prod2 = 2 * (k1 @ tri.unsqueeze(-1)).squeeze(-1)
        c5 = diag_a5 - prod - 4 * d * tri - prod2 + 10 * tri
        k5x, k5y = (c5 / 2).unsqueeze(-1), (c5.sum(dim=-1) / 10).unsqueeze(-1)

        d_t4 = torch.diagonal(k2, dim1=-2, dim2=-1)
        c6_t = (
            torch.diagonal(k6, dim1=-2, dim2=-1).sum(-1)
            - 3 * torch.diagonal(k3 ** 2, dim1=-2, dim2=-1).sum(-1)
            + 9 * (k1 * k2.pow(2)).sum(dim=(-2, -1))
            - 6 * (d_t4 * diag_a4).sum(-1)
            + 6 * diag_a4.sum(-1)
            - 4 * c3.sum(-1)
            + 4 * d_t4.pow(3).sum(-1)
            + 3 * k3.sum(dim=(-2, -1))
            - 12 * d_t4.pow(2).sum(-1)
            + 4 * d_t4.sum(-1)
        )
        k6y = (c6_t / 12).unsqueeze(-1)
        return torch.cat([k3x, k4x, k5x], dim=-1), torch.cat([k3y, k4y, k5y, k6y], dim=-1)

    def _eigen_all(self, E_t: torch.Tensor, mask: torch.Tensor):
        A = E_t[..., 1:].sum(dim=-1).float() * mask.unsqueeze(1) * mask.unsqueeze(2)
        diag = A.sum(dim=-1)
        L = torch.diag_embed(diag) - A
        L = 0.5 * (L + L.transpose(1, 2))
        mask_diag = 2 * L.shape[-1] * torch.eye(A.shape[-1], device=L.device, dtype=L.dtype).unsqueeze(0)
        mask_diag = mask_diag * (~mask.unsqueeze(1)) * (~mask.unsqueeze(2))
        L = L * mask.unsqueeze(1) * mask.unsqueeze(2) + mask_diag

        eigvals, eigvecs = _safe_batch_eigh(L)
        eigvals = eigvals.type_as(A) / mask.sum(dim=1, keepdim=True).clamp_min(1)
        eigvecs = eigvecs * mask.unsqueeze(2) * mask.unsqueeze(1)

        bs, n = eigvals.shape
        n_cc = torch.clamp((eigvals < 1e-5).sum(dim=-1), min=1)
        k_ev = 5
        to_ext = int(n_cc.max().item()) + k_ev - n
        if to_ext > 0:
            eigvals = torch.hstack((eigvals, 2 * torch.ones(bs, to_ext, device=eigvals.device, dtype=eigvals.dtype)))
        ev_idx = torch.arange(k_ev, device=eigvals.device, dtype=torch.long).unsqueeze(0) + n_cc.unsqueeze(1)
        first_k_ev = torch.gather(eigvals, dim=1, index=ev_idx)

        first_ev = torch.round(eigvecs[:, :, 0], decimals=3) * mask
        first_ev = first_ev + torch.randn(bs, n, device=mask.device) * (~mask)
        most_common = torch.mode(first_ev, dim=1).values
        nonlcc = (~(first_ev == most_common.unsqueeze(1)) * mask).unsqueeze(-1).float()

        k_vec = 2
        to_ext_v = int(n_cc.max().item()) + k_vec - n
        if to_ext_v > 0:
            eigvecs = torch.cat((eigvecs, torch.zeros(bs, n, to_ext_v, device=eigvecs.device, dtype=eigvecs.dtype)), dim=2)
        vec_idx = (torch.arange(k_vec, device=eigvecs.device, dtype=torch.long).view(1, 1, k_vec) + n_cc.view(bs, 1, 1)).expand(-1, n, -1)
        first_k_vec = torch.gather(eigvecs, dim=2, index=vec_idx) * mask.unsqueeze(2)
        return n_cc.unsqueeze(-1).type_as(A), first_k_ev, nonlcc, first_k_vec

    def __call__(self, X_t: torch.Tensor, E_t: torch.Tensor, y_t: torch.Tensor, t: torch.Tensor, node_mask: torch.Tensor) -> PlaceHolder:
        device = X_t.device
        # ExtraFeatures
        if self.extra_features_type is None:
            ex_X = X_t.new_zeros((*X_t.shape[:-1], 0))
            ex_y = y_t.new_zeros((y_t.shape[0], 0))
        else:
            n_feat = node_mask.sum(dim=1, keepdim=True).float() / float(self.max_n_nodes)
            adj = E_t[..., 1:].sum(dim=-1).float()
            x_cyc, y_cyc = self._k_cycles(adj)
            x_cyc = (x_cyc.type_as(adj) * node_mask.unsqueeze(-1) / 10.0).clamp_max(1.0)
            y_cyc = (y_cyc / 10.0).clamp_max(1.0)
            if self.extra_features_type == "cycles":
                ex_X = x_cyc
                ex_y = torch.hstack((n_feat, y_cyc))
            elif self.extra_features_type == "all":
                n_cc, evals, nonlcc, evecs = self._eigen_all(E_t, node_mask)
                ex_X = torch.cat((x_cyc, nonlcc, evecs), dim=-1)
                ex_y = torch.hstack((n_feat, y_cyc, n_cc, evals))
            else:
                raise ValueError(f"Unsupported extra_features_type: {self.extra_features_type}")

        # ExtraMolecularFeatures (exact parity with DualLGD ChargeFeature/ValencyFeature/WeightFeature)
        bond_orders = torch.tensor([0.0, 1.0, 2.0, 3.0, 1.5], device=device).view(1, 1, 1, -1)
        cur_val = (E_t * bond_orders).argmax(dim=-1).sum(dim=-1)
        val_t = torch.tensor(self.valencies, device=device).view(1, 1, -1)
        norm_val = torch.argmax(X_t * val_t, dim=-1)
        charge = (norm_val - cur_val).type_as(X_t).unsqueeze(-1)
        valency = cur_val.type_as(X_t).unsqueeze(-1)

        aw = self.atom_weight_list.to(device)[torch.argmax(X_t, dim=-1)]
        weight = aw.sum(dim=-1, keepdim=True).type_as(X_t) / self.max_weight

        extra_X = torch.cat((ex_X, charge, valency), dim=-1)
        extra_E = E_t.new_zeros((*E_t.shape[:-1], 0))
        extra_y = torch.cat((ex_y, weight, t), dim=1)
        return PlaceHolder(X=extra_X, E=extra_E, y=extra_y)


# ==============================================================================
# Noise Schedule, Marginal Transition & ELRT Sampler
# ==============================================================================
def cosine_beta_schedule_discrete(timesteps: int, s: float = 0.008) -> np.ndarray:
    steps = timesteps + 2
    x = np.linspace(0, steps, steps)
    alphas_cumprod = np.cos(0.5 * np.pi * ((x / steps) + s) / (1 + s)) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    alphas = alphas_cumprod[1:] / alphas_cumprod[:-1]
    return (1.0 - alphas).squeeze()


class DiscreteNoiseSchedule:
    def __init__(self, timesteps: int = 500, schedule: str = "cosine"):
        self.timesteps = int(timesteps)
        if schedule != "cosine":
            raise ValueError(f"Unsupported schedule: {schedule}")
        betas = torch.from_numpy(cosine_beta_schedule_discrete(self.timesteps)).float()
        alphas = 1.0 - torch.clamp(betas, min=0.0, max=0.9999)
        self.betas = betas
        self.alphas_bar = torch.exp(torch.cumsum(torch.log(alphas), dim=0))

    def get_alpha_bar(self, t_int: torch.Tensor) -> torch.Tensor:
        return self.alphas_bar.to(t_int.device)[t_int.long()]


class MarginalTransition:
    def __init__(self, x_marginals: torch.Tensor, e_marginals: torch.Tensor):
        self.x_marginals = x_marginals.float() / x_marginals.float().sum()
        self.e_marginals = e_marginals.float() / e_marginals.float().sum()
        self.X_classes = len(self.x_marginals)
        self.E_classes = len(self.e_marginals)
        self.u_x = self.x_marginals.unsqueeze(0).expand(self.X_classes, -1).unsqueeze(0)
        self.u_e = self.e_marginals.unsqueeze(0).expand(self.E_classes, -1).unsqueeze(0)

    def get_Qe_from_alpha(self, alpha_t: torch.Tensor, device: torch.device) -> torch.Tensor:
        alpha_t = alpha_t.unsqueeze(1).to(device)
        eye = torch.eye(self.E_classes, device=device, dtype=alpha_t.dtype).unsqueeze(0)
        return alpha_t * eye + (1.0 - alpha_t) * self.u_e.to(device=device, dtype=alpha_t.dtype)


def build_elrt_step_pairs(total_steps: int, num_steps: int) -> List[Tuple[int, int]]:
    if num_steps >= total_steps:
        visited = list(range(total_steps, -1, -1))
    else:
        raw = [int(round(float(total_steps) - (float(i) * float(total_steps) / float(num_steps)))) for i in range(num_steps + 1)]
        visited = sorted(set(raw) | {0, total_steps}, reverse=True)
    return [(visited[i + 1], visited[i]) for i in range(len(visited) - 1)]


def compute_batched_over0_posterior(X_t: torch.Tensor, Qt: torch.Tensor, Qsb: torch.Tensor, Qtb: torch.Tensor) -> torch.Tensor:
    X_t = X_t.flatten(start_dim=1, end_dim=-2).float()
    left = (X_t @ Qt.transpose(-1, -2)).unsqueeze(2)
    num = left * Qsb.unsqueeze(1)
    denom = (Qtb @ X_t.transpose(-1, -2)).transpose(-1, -2).unsqueeze(-1)
    denom[denom == 0] = 1e-6
    return num / denom


# ==============================================================================
# Formula <-> Node Tensor & Graph -> RDKit Molecule Utilities
# ==============================================================================
def parse_formula_counts(formula: str) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for el, cnt_s in _FORMULA_RE.findall(str(formula).strip()):
        counts[el] = counts.get(el, 0) + (int(cnt_s) if cnt_s else 1)
    return counts


def formula_to_heavy_atom_onehot(
    formula: str,
    atom_decoder: Sequence[str],
    device: torch.device,
    num_samples: int = 1,
    atom_order: str = "dispersed",
    seed: int = 42,
) -> Optional[torch.Tensor]:
    """Build (num_samples, N_heavy, num_atom_types) one-hot node tensor from a molecular formula.

    Returns None if any heavy atom in the formula is outside atom_decoder or N_heavy < 2.
    atom_order:
      - 'grouped': deterministic element grouping (all C, then O, N, ...)
      - 'dispersed': K chemically-sensible heteroatom-interleaved permutations (formula-only, zero leakage)
    """
    counts = parse_formula_counts(formula)
    atom_to_idx = {a: i for i, a in enumerate(atom_decoder)}
    carbons: List[int] = []
    heteros: List[int] = []
    grouped: List[int] = []
    for el, cnt in counts.items():
        if el == "H":
            continue
        if el not in atom_to_idx:
            return None
        idx_val = atom_to_idx[el]
        grouped.extend([idx_val] * cnt)
        if el == "C":
            carbons.extend([idx_val] * cnt)
        else:
            heteros.extend([idx_val] * cnt)
    if len(grouped) < 2:
        return None

    if atom_order == "grouped":
        idx_t = torch.tensor(grouped, dtype=torch.long, device=device)
        return F.one_hot(idx_t, num_classes=len(atom_decoder)).float().unsqueeze(0).expand(num_samples, -1, -1).contiguous()

    rng = np.random.default_rng(seed)
    seqs = []
    for _ in range(num_samples):
        h_perm = rng.permutation(heteros).tolist()
        if len(carbons) >= len(heteros) and len(heteros) > 0:
            seq = list(carbons)
            slots = rng.choice(len(carbons) + 1, size=len(h_perm), replace=False)
            for pos, h in sorted(zip(slots, h_perm), reverse=True):
                seq.insert(int(pos), int(h))
        else:
            seq = rng.permutation(carbons + h_perm).tolist()
        seqs.append(F.one_hot(torch.tensor(seq, dtype=torch.long, device=device), num_classes=len(atom_decoder)).float())
    return torch.stack(seqs, dim=0)


def graph_to_rdkit_mol(
    node_list: np.ndarray,
    adj_matrix: np.ndarray,
    atom_decoder: Sequence[str],
    allow_partial_charges: bool = False,
) -> Optional[Chem.Mol]:
    mol = Chem.RWMol()
    node_to_idx: Dict[int, int] = {}
    for i, atom_idx in enumerate(node_list):
        if int(atom_idx) < 0:
            continue
        node_to_idx[i] = mol.AddAtom(Chem.Atom(atom_decoder[int(atom_idx)]))

    n = len(node_list)
    for ix in range(n):
        if ix not in node_to_idx:
            continue
        for iy in range(ix + 1, n):
            if iy not in node_to_idx:
                continue
            b = int(adj_matrix[ix, iy])
            if 1 <= b <= 4:
                mol.AddBond(node_to_idx[ix], node_to_idx[iy], BOND_TYPES[b])
                if allow_partial_charges:
                    try:
                        Chem.SanitizeMol(mol, sanitizeOps=Chem.SanitizeFlags.SANITIZE_PROPERTIES)
                    except ValueError as e:
                        msg = str(e)
                        p = msg.find("#")
                        nums = list(map(int, re.findall(r"\d+", msg[p:]))) if p >= 0 else []
                        if len(nums) == 2:
                            a_idx, val = nums
                            an = mol.GetAtomWithIdx(a_idx).GetAtomicNum()
                            if an in (7, 8, 16) and (val - ATOM_VALENCY_BY_Z.get(an, 0)) == 1:
                                mol.GetAtomWithIdx(a_idx).SetFormalCharge(1)
    try:
        m = mol.GetMol()
        Chem.SanitizeMol(m)
        return m
    except Exception:
        return None


def mol_to_canon_smiles_and_ik14(mol: Optional[Chem.Mol], require_single_component: bool = True) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """Return (canon_smiles, canon_ik14, formula) matching RDKit 2026.03.3 canon_ik14 standard."""
    if mol is None:
        return None, None, None
    try:
        frags = Chem.rdmolops.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
        if len(frags) == 0:
            return None, None, None
        if require_single_component and len(frags) > 1:
            return None, None, None
        if len(frags) > 1:
            mol = max(frags, key=lambda m: m.GetNumAtoms())
        smi = Chem.MolToSmiles(mol, isomericSmiles=False, canonical=True)
        m2 = Chem.MolFromSmiles(smi)
        if m2 is None:
            return None, None, None
        ik = Chem.MolToInchiKey(m2)
        if not ik or len(ik) < 14:
            return None, None, None
        form = rdMolDescriptors.CalcMolFormula(m2)
        return smi, ik[:14], form
    except Exception:
        return None, None, None


# ==============================================================================
# High-Level Standalone FP2Mol Inference Engine
# ==============================================================================
class DualLGDFP2MolEngine:
    """Self-contained pure-PyTorch DualLGD FP2Mol sampler (weights_only=True safe)."""

    def __init__(self, bundle: Dict[str, Any], device: str = "cpu"):
        self.device = torch.device(device)
        meta = bundle["meta"]
        self.meta = meta
        self.atom_decoder: List[str] = list(meta["atom_decoder"])
        self.T: int = int(meta["diffusion_steps"])
        self.max_n_nodes: int = int(meta["max_n_nodes"])
        self.morgan_nbits: int = int(meta.get("morgan_nbits", 2048))
        self.edge_diffusion_only: bool = bool(meta["duallgd"].get("edge_diffusion_only", True))

        self.model = DualLGD(
            n_layers=int(meta["n_layers"]),
            input_dims=meta["input_dims"],
            hidden_dims=meta["hidden_dims"],
            hidden_mlp_dims=meta["hidden_mlp_dims"],
            output_dims=meta["output_dims"],
            num_heads=int(meta.get("num_heads", 8)),
            dropout=float(meta.get("dropout", 0.1)),
            attention_dropout=float(meta.get("attention_dropout", 0.1)),
            duallgd=meta["duallgd"],
        ).to(self.device)
        self.model.load_state_dict(bundle["state_dict"], strict=True)
        self.model.eval()

        self.extra_features = DualLGDExtraFeatures(
            max_n_nodes=self.max_n_nodes,
            atom_decoder=self.atom_decoder,
            extra_features_type=meta.get("extra_features", "all"),
        )
        self.noise_schedule = DiscreteNoiseSchedule(
            timesteps=self.T,
            schedule=meta.get("diffusion_noise_schedule", "cosine"),
        )
        x_marg = torch.tensor(meta["x_marginals"], dtype=torch.float32)
        e_marg = torch.tensor(meta["e_marginals"], dtype=torch.float32)
        self.transition = MarginalTransition(x_marginals=x_marg, e_marginals=e_marg)
        self._step_cache: Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    @classmethod
    def from_bundle(cls, bundle_path: str, device: str = "cpu") -> "DualLGDFP2MolEngine":
        bundle = torch.load(bundle_path, map_location="cpu", weights_only=True)
        return cls(bundle, device=device)

    def _get_step_transitions(self, s_int: int, t_int: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        key = (s_int, t_int)
        if key not in self._step_cache:
            alpha_s = self.noise_schedule.get_alpha_bar(torch.tensor([[s_int]], device=self.device))
            alpha_t = self.noise_schedule.get_alpha_bar(torch.tensor([[t_int]], device=self.device))
            alpha_t_given_s = torch.clamp(alpha_t / torch.clamp(alpha_s, min=1e-12), min=0.0, max=1.0)
            Qt_E = self.transition.get_Qe_from_alpha(alpha_t_given_s, self.device)
            Qsb_E = self.transition.get_Qe_from_alpha(alpha_s, self.device)
            Qtb_E = self.transition.get_Qe_from_alpha(alpha_t, self.device)
            self._step_cache[key] = (Qt_E, Qsb_E, Qtb_E)
        return self._step_cache[key]

    @torch.no_grad()
    def forward_denoiser(
        self,
        X_t: torch.Tensor,
        E_t: torch.Tensor,
        y_t: torch.Tensor,
        t_norm: torch.Tensor,
        node_mask: torch.Tensor,
    ) -> PlaceHolder:
        extra = self.extra_features(X_t, E_t, y_t, t_norm, node_mask)
        X_in = torch.cat((X_t, extra.X), dim=2).float()
        E_in = torch.cat((E_t, extra.E), dim=3).float()
        y_in = torch.hstack((y_t, extra.y)).float()
        return self.model(X_in, E_in, y_in, node_mask)

    @torch.no_grad()
    def sample_from_formula_and_fp(
        self,
        formula: str,
        fp_2048: np.ndarray,
        num_samples: int = 16,
        elrt_steps: int = 50,
        seed: Optional[int] = None,
        allow_partial_charges_fallback: bool = True,
        atom_order: str = "dispersed",
        X_override: Optional[torch.Tensor] = None,
    ) -> List[Dict[str, Any]]:
        """Generate `num_samples` molecules for a given formula & Morgan-r2 2048-bit FP.

        `fp_2048` can be shape `(2048,)` (shared across all samples) or `(num_samples, 2048)`
        (per-sample conditioning, e.g. Bernoulli-sampled binary FPs).
        """
        if seed is not None:
            torch.manual_seed(seed)

        bs = int(num_samples)
        if X_override is not None:
            X = X_override.to(self.device)
            if X.size(0) == 1 and bs > 1:
                X = X.expand(bs, -1, -1).contiguous()
        else:
            X = formula_to_heavy_atom_onehot(
                formula,
                self.atom_decoder,
                self.device,
                num_samples=bs,
                atom_order=atom_order,
                seed=(seed if seed is not None else 42),
            )
            if X is None:
                return []

        n_nodes = X.size(1)
        node_mask = torch.ones((bs, n_nodes), dtype=torch.bool, device=self.device)

        fp_arr = np.asarray(fp_2048, dtype=np.float32)
        if fp_arr.ndim == 1:
            y = torch.from_numpy(fp_arr).to(self.device).unsqueeze(0).expand(bs, -1).contiguous()
        else:
            assert fp_arr.shape == (bs, self.morgan_nbits), f"Expected ({bs}, {self.morgan_nbits}), got {fp_arr.shape}"
            y = torch.from_numpy(fp_arr).to(self.device).contiguous()

        # Sample initial E_T from edge marginal limit distribution (symmetric; diag class 0 -> [1,0,0,0,0] matches apply_noise/sample_p_zs_given_zt)
        e_lim = self.transition.e_marginals.to(self.device).view(1, 1, 1, -1).expand(bs, n_nodes, n_nodes, -1)
        U_E = e_lim.flatten(end_dim=-2).multinomial(1).reshape(bs, n_nodes, n_nodes)
        U_E = torch.triu(U_E, diagonal=1)
        U_E = U_E + U_E.transpose(1, 2)
        E = F.one_hot(U_E, num_classes=self.transition.E_classes).float()
        diag = torch.eye(n_nodes, device=self.device, dtype=torch.bool).unsqueeze(0)

        step_pairs = build_elrt_step_pairs(self.T, elrt_steps)
        edim = self.transition.E_classes

        for s_int, t_int in step_pairs:
            t_norm = torch.full((bs, 1), float(t_int) / float(self.T), dtype=torch.float32, device=self.device)
            Qt_E, Qsb_E, Qtb_E = self._get_step_transitions(s_int, t_int)
            pred = self.forward_denoiser(X, E, y, t_norm, node_mask)
            pred_E = F.softmax(pred.E, dim=-1).reshape(bs, -1, edim)

            p_post = compute_batched_over0_posterior(
                E,
                Qt_E.expand(bs, -1, -1),
                Qsb_E.expand(bs, -1, -1),
                Qtb_E.expand(bs, -1, -1),
            )
            unnorm = (pred_E.unsqueeze(-1) * p_post).sum(dim=-2)
            unnorm[unnorm.sum(dim=-1) == 0] = 1e-5
            prob_E = (unnorm / unnorm.sum(dim=-1, keepdim=True)).reshape(bs, n_nodes, n_nodes, edim)
            prob_E[diag.expand(bs, -1, -1)] = 1.0 / edim

            E_s = prob_E.reshape(bs * n_nodes * n_nodes, edim).multinomial(1).reshape(bs, n_nodes, n_nodes)
            E_s = torch.triu(E_s, diagonal=1)
            E_s = E_s + E_s.transpose(1, 2)
            E = F.one_hot(E_s, num_classes=edim).float()

        X_idx = X.argmax(dim=-1).cpu().numpy()
        E_idx = E.argmax(dim=-1).cpu().numpy()

        results: List[Dict[str, Any]] = []
        for i in range(bs):
            mol = graph_to_rdkit_mol(X_idx[i], E_idx[i], self.atom_decoder, allow_partial_charges=False)
            used_pc = False
            if mol is None and allow_partial_charges_fallback:
                mol = graph_to_rdkit_mol(X_idx[i], E_idx[i], self.atom_decoder, allow_partial_charges=True)
                used_pc = mol is not None
            smi, ik14, gen_form = mol_to_canon_smiles_and_ik14(mol, require_single_component=True)
            results.append(
                {
                    "sample_idx": i,
                    "valid": smi is not None,
                    "smiles": smi,
                    "canon_ik14": ik14,
                    "formula": gen_form,
                    "used_partial_charge_fix": used_pc,
                }
            )
        return results
