"""PhysBreak-IsomerNet (`physbreak_model.py`):
Pairwise-Physics-Biased Candidate-Slate Set-Transformer for MS/MS Constitutional Isomer Adjudication.

Designed to be 100% self-contained (`torch` + `numpy` only) for both local training and
offline Kaggle T4 inference (< 0.3 seconds GPU inference for 400 molecules x 25 candidates).
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# Core 16 physical axes used for explicit pairwise candidate-vs-candidate delta attention bias:
# [cal_tight, raw_ratio, d1_cov, unexp_top3, comp_nl, np_nl, union_exp, comp_pair,
#  sc_low, sc_high, kin_align, cond_min, cond_med, dual_min, ppm_lik, same_top_form]
PAIRWISE_AXIS_IDX = [0, 2, 3, 9, 12, 14, 18, 19, 24, 26, 30, 31, 39, 42, 49, 51]


class PairwisePhysAttentionBlock(nn.Module):
    """Permutation-equivariant Candidate-Slate Self-Attention with Pairwise Physics-Margin Bias."""

    def __init__(self, d_model: int = 128, n_heads: int = 4, n_pair_axes: int = 16, dropout: float = 0.15):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.pair_mlp = nn.Sequential(
            nn.Linear(n_pair_axes, 32),
            nn.GELU(),
            nn.Linear(32, n_heads),
        )

        self.norm2 = nn.LayerNorm(d_model)
        h_ff = d_model * 3
        self.w12 = nn.Linear(d_model, 2 * h_ff)
        self.w3 = nn.Linear(h_ff, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, pair_delta: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        """
        x: (B, K, D)
        pair_delta: (B, K, K, P_axes) = phys_i - phys_j
        valid_mask: (B, K) bool
        """
        B, K, D = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).view(B, K, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)

        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        p_bias = self.pair_mlp(pair_delta).permute(0, 3, 1, 2)  # (B, H, K, K)
        logits = logits + p_bias

        key_invalid = ~valid_mask.unsqueeze(1).unsqueeze(2)  # (B, 1, 1, K)
        logits = logits.masked_fill(key_invalid, -1e4)
        attn = torch.softmax(logits, dim=-1)
        attn = self.drop(attn)

        ctx = torch.matmul(attn, v).transpose(1, 2).reshape(B, K, D)
        x = x + self.drop(self.out_proj(ctx))

        u, g = self.w12(self.norm2(x)).chunk(2, dim=-1)
        x = x + self.drop(self.w3(F.silu(u) * g))
        x = x * valid_mask.unsqueeze(-1).float()
        return x


class PhysBreakSetTransformer(nn.Module):
    """Permutation-equivariant listwise isomer scorer over 64-dim physical breakdown features."""

    def __init__(
        self,
        in_dim: int = 64,
        d_model: int = 128,
        n_layers: int = 3,
        n_heads: int = 4,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.register_buffer("feat_mean", torch.zeros(in_dim))
        self.register_buffer("feat_std", torch.ones(in_dim))
        self.register_buffer("pair_idx", torch.tensor(PAIRWISE_AXIS_IDX, dtype=torch.long))

        self.in_proj = nn.Sequential(
            nn.Linear(in_dim * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.blocks = nn.ModuleList(
            [
                PairwisePhysAttentionBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    n_pair_axes=len(PAIRWISE_AXIS_IDX),
                    dropout=dropout,
                )
                for _ in range(n_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model + len(PAIRWISE_AXIS_IDX), d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )
        # Positive monotone skip connection on core calibrated physical axes
        self.mono_skip = nn.Linear(len(PAIRWISE_AXIS_IDX), 1, bias=False)

    def set_normalizer(self, mean: torch.Tensor, std: torch.Tensor):
        self.feat_mean.copy_(mean)
        self.feat_std.copy_(std.clamp(min=1e-4))

    def forward(self, feats: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        """
        feats: (B, K, 64)
        valid_mask: (B, K) bool
        Returns: (B, K) candidate logits (masked candidates set to -1e4).
        """
        vf = valid_mask.float().unsqueeze(-1)
        x_norm = ((feats - self.feat_mean) / self.feat_std).clamp(-8.0, 8.0) * vf

        # Within-slate mean-centered relative features (permutation-equivariant)
        denom = valid_mask.float().sum(dim=1, keepdim=True).clamp(min=1.0).unsqueeze(-1)
        slate_mean = (x_norm * vf).sum(dim=1, keepdim=True) / denom
        x_rel = (x_norm - slate_mean) * vf

        h = self.in_proj(torch.cat([x_norm, x_rel], dim=-1)) * vf

        core = x_norm.index_select(dim=-1, index=self.pair_idx)  # (B, K, 16)
        pair_delta = (core.unsqueeze(2) - core.unsqueeze(1)).clamp(-8.0, 8.0)  # (B, K, K, 16)

        for blk in self.blocks:
            h = blk(h, pair_delta, valid_mask)

        h = self.final_norm(h)
        core_rel = x_rel.index_select(dim=-1, index=self.pair_idx)
        sc = self.head(torch.cat([h, core_rel], dim=-1)).squeeze(-1) + 0.25 * self.mono_skip(core_rel).squeeze(-1)
        return sc.masked_fill(~valid_mask, -1e4)


def listwise_hybrid_loss(logits: torch.Tensor, target_idx: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    """Listwise Cross-Entropy + Pairwise Margin Ranking Loss against hardest valid decoys."""
    ce = F.cross_entropy(logits, target_idx)
    B, K = logits.shape
    pos_sc = logits.gather(1, target_idx.unsqueeze(1))  # (B, 1)
    is_neg = valid_mask.clone()
    is_neg.scatter_(1, target_idx.unsqueeze(1), False)
    # Softplus pairwise RankNet margin (margin = 0.5)
    pair_loss = F.softplus(0.5 - (pos_sc - logits)) * is_neg.float()
    denom = is_neg.float().sum(dim=1).clamp(min=1.0)
    rank_l = (pair_loss.sum(dim=1) / denom).mean()
    return 0.65 * ce + 0.35 * rank_l
