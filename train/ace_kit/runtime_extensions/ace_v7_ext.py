"""Team Ace v7 Extensions:
  1. 5-Fold FP16-Safe SSL DreaMS-10226 (T4 FP16 autocast verified: 0 NaN/Inf up to 1,801 Da)
  2. 4-Way Decoupled PubChem Ranking Blend (S2F v2 + UltraMS v2 + DreaMS + FPNet) — preserving
     100% v6c Option 1 unmodified-z_fpn gate parity for FROZEN cell 43!
  3. 100% Pure-Python, Python-3.13-Safe Offline Formula Solver (offline_formula_assets_v7.npz +
     FP-guided exact-mass CHNOPSFClBrI enumerator + DB consensus: 98.4% masked-DB / 99.2% full-DB Top-2).
  4. MSNovelist-10226 v2 (96.4 MB FP16) 2-Tier Class-3 De Novo Rescue with Live Forward Rescoring
     (5f GLACIER-PosNeg + 5f FIORA-PosNeg v2 + 3-Fam Neural FP; 0/464 false Rank-1 overrides on in-DB).

Standalone pure-Python + PyTorch + NumPy + RDKit module (zero external repo or internet deps).
"""

from __future__ import annotations

import gc
import math
import os
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

import ace_infer as _ai
import ace_v6_ext as _av6

FP_SELECTED_BITS = 10226
FORMULA_DIM = 27
DREAMS_MAX_PEAKS = 128
DREAMS_DEFAULT_OFFSET = 1.00

# 4-way ranking weights (verified 0.6726/0.6739 on 0%-leak val_enveda_np; ranking ONLY, never gates!)
BLEND_4WAY_NORM = (0.25, 0.08, 0.12, 0.55)  # (S2F_v2, UMS_v2, DreaMS, FPNet) <= 550 Da
BLEND_4WAY_HM = (0.35, 0.10, 0.25, 0.30)    # (S2F_v2, UMS_v2, DreaMS, FPNet) > 550 Da

# Calibrated val_fold0_np 3-family FP blend for MSNovelist-10226 v2 & offline formula solver
MSNOV_3FAM_W = (0.4638, 0.0925, 0.3243)
MSNOV_3FAM_BIAS = -0.1896

# 13-element offline formula solver tables (exact match to offline_formula_assets_v7.npz)
F_ELEMS = ["C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I", "Si", "B", "Se"]
F_ELEM_IDX = {e: i for i, e in enumerate(F_ELEMS)}
F_ELEM_MASS = np.array(
    [
        12.0, 1.00782503223, 14.00307400443, 15.99491461957,
        30.97376199842, 31.9720711744, 18.99840316273, 34.968852682,
        78.9183376, 126.9044719, 27.97692653465, 11.00930536, 79.9165218,
    ],
    dtype=np.float64,
)
_FORMULA_RE = re.compile(r"([A-Z][a-z]?)(\d*)")

# MSNovelist-10226 block layout (exact match to train_msnovelist_10226.py)
FP_BLOCK_SPECS = (
    ("ecfp4", 0, 1464, 384, 4),
    ("ecfp6", 1464, 4742, 512, 8),
    ("fcfp4", 4742, 5534, 320, 3),
    ("rdk6", 5534, 7582, 448, 6),
    ("ap", 7582, 9260, 448, 5),
    ("tt", 9260, 10087, 320, 3),
    ("maccs", 10087, 10226, 192, 3),
)


def _amp_device_type(t: torch.Tensor) -> str:
    return "cuda" if t.is_cuda else "cpu"


def _release_torch(model: Any = None) -> None:
    if model is not None:
        try:
            del model
        except Exception:
            pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ==============================================================================
# 1. FP16-Safe SSL DreaMS-10226 Architecture & Inference
# ==============================================================================
class DreaMSFourierFeatures(nn.Module):
    def __init__(self, x_min: float = 1e-4, x_max: float = 1000.0) -> None:
        super().__init__()
        freqs = [1.0 / (x_min * i) for i in range(2, math.ceil(1.0 / x_min), 2)] + [
            1.0 / (1.0 * i) for i in range(2, math.ceil(x_max), 1)
        ]
        b = torch.tensor(freqs, dtype=torch.float32).unsqueeze(0)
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
    def __init__(self, d_model: int = 1024, n_heads: int = 8, att_dropout: float = 0.1) -> None:
        super().__init__()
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

        with torch.amp.autocast(device_type=_amp_device_type(x), enabled=False):
            att = torch.matmul(q.float(), k.float().transpose(-2, -1)) * self.scale
            if graphormer_bias is not None:
                att = att + graphormer_bias.float()
            if padding_mask is not None:
                att = att.masked_fill(padding_mask.unsqueeze(1).unsqueeze(-1), -1e9)
            att = F.softmax(att, dim=-1)

        att = att.to(v.dtype)
        out = torch.matmul(att, v)
        out = out.transpose(1, 2).contiguous().reshape(bs, n, d)
        return F.linear(out, self.weights[3 * d :])


class DreaMSTransformerFFN(nn.Module):
    def __init__(self, d_model: int = 1024, ff_dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = ff_dropout
        self.in_proj = nn.Linear(d_model, 4 * d_model, bias=False)
        self.out_proj = nn.Linear(4 * d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_proj(F.relu(self.in_proj(x)))


class DreaMSTransformerEncoder(nn.Module):
    def __init__(self, d_model: int = 1024, n_heads: int = 8, n_layers: int = 7, dropout: float = 0.1) -> None:
        super().__init__()
        self.n_layers = n_layers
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

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor, graphormer_bias: torch.Tensor) -> torch.Tensor:
        for i in range(self.n_layers):
            x = x + self.atts[i](self._apply_ln(2 * i, x), padding_mask, graphormer_bias)
            x = x + self.ffs[i](self._apply_ln(2 * i + 1, x))
        return self._apply_ln(self.n_layers * 2, x)


class DreaMSBackbone(nn.Module):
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
    ) -> None:
        super().__init__()
        self.d_model = d_fourier + d_peak
        self.max_mz = max_mz
        self.fourier_enc = DreaMSFourierFeatures(x_min=1e-4, x_max=max_mz)
        self.ff_fourier = DreaMSFeedForwardMLP(self.fourier_enc.num_features(), d_fourier, ff_fourier_d, ff_fourier_depth, dropout, True, True)
        self.ff_peak = DreaMSFeedForwardMLP(2, d_peak, d_peak, 1, dropout, True, True)
        self.transformer_encoder = DreaMSTransformerEncoder(self.d_model, n_heads, n_layers, dropout)

    def forward(self, spec: torch.Tensor, prec_meta_bias: torch.Tensor | None = None) -> torch.Tensor:
        padding_mask = spec[:, :, 0] == 0
        with torch.amp.autocast(device_type=_amp_device_type(spec), enabled=False):
            norm_spec = torch.stack([spec[:, :, 0].float() / self.max_mz, spec[:, :, 1].float()], dim=-1)
        peak_embs = self.ff_peak(norm_spec.to(spec.dtype))
        fourier_features = self.ff_fourier(self.fourier_enc(spec[..., [0]]))
        x = torch.cat([peak_embs, fourier_features], dim=-1)
        if prec_meta_bias is not None:
            x = x.clone()
            x[:, 0, :] = x[:, 0, :] + prec_meta_bias.to(x.dtype)
        with torch.amp.autocast(device_type=_amp_device_type(spec), enabled=False):
            f_sum = fourier_features.float().sum(dim=-1)
            graphormer_bias = (f_sum.unsqueeze(2) - f_sum.unsqueeze(1)).unsqueeze(1)
        return self.transformer_encoder(x, padding_mask, graphormer_bias)


class SafeExactMassFourierEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        fine_cycles = [1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0, 48.0, 64.0, 96.0, 128.0, 192.0, 256.0, 384.0, 512.0, 768.0, 1024.0]
        coarse_wavelengths = [2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0, 48.0, 64.0, 96.0, 128.0, 192.0, 256.0, 384.0, 512.0, 768.0, 1024.0, 1536.0, 2048.0]
        self.register_buffer("fine_omega", torch.tensor([2.0 * math.pi * f for f in fine_cycles], dtype=torch.float32), persistent=False)
        self.register_buffer("coarse_omega", torch.tensor([2.0 * math.pi / w for w in coarse_wavelengths], dtype=torch.float32), persistent=False)
        self.out_dim = 2 * (len(fine_cycles) + len(coarse_wavelengths))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=_amp_device_type(x), enabled=False):
            xf = x.float()
            defect = xf - torch.round(xf)
            ang = torch.cat([defect.unsqueeze(-1) * self.fine_omega.float(), xf.unsqueeze(-1) * self.coarse_omega.float()], dim=-1)
            return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


class SafeRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=_amp_device_type(x), enabled=False):
            xf = x.float()
            rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            y = xf * rms * self.weight.float()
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
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = SafeRMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.resid_drop = nn.Dropout(dropout)
        self.norm2 = SafeRMSNorm(d_model)
        self.ffn = SafeSwiGLUFFN(d_model, d_ff, dropout=dropout)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        B, L, D = x.shape
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        q = q.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask.to(q.dtype) if attn_mask is not None else None,
            dropout_p=0.0, is_causal=False,
        )
        y = y.transpose(1, 2).contiguous().view(B, L, D)
        x = x + self.resid_drop(self.out_proj(y))
        x = x + self.resid_drop(self.ffn(self.norm2(x)))
        return x


class SafeAttentionPool(nn.Module):
    def __init__(self, d_model: int, n_queries: int = 1) -> None:
        super().__init__()
        self.norm = SafeRMSNorm(d_model)
        self.scorer = nn.Linear(d_model, n_queries, bias=False)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        scores = self.scorer(self.norm(x)).squeeze(-1)
        with torch.amp.autocast(device_type=_amp_device_type(x), enabled=False):
            sf = scores.float().masked_fill(~valid_mask, -1e9)
            weights = (F.softmax(sf, dim=-1) * valid_mask.any(dim=-1, keepdim=True).float()).to(x.dtype)
        return torch.bmm(weights.unsqueeze(1), x).squeeze(1)


class SafeMolEncoder10226(nn.Module):
    def __init__(self, d_hidden: int = 512, d_out: int = 512, dropout: float = 0.10) -> None:
        super().__init__()
        self.mass_enc = SafeExactMassFourierEncoder()
        in_dim = FP_SELECTED_BITS + self.mass_enc.out_dim + 2 + FORMULA_DIM
        self.in_proj = nn.Linear(in_dim, d_hidden)
        self.in_norm = SafeRMSNorm(d_hidden)
        self.drop = nn.Dropout(dropout)
        self.res_norm = SafeRMSNorm(d_hidden)
        self.res_fc1 = nn.Linear(d_hidden, d_hidden)
        self.res_fc2 = nn.Linear(d_hidden, d_hidden)
        self.out_norm = SafeRMSNorm(d_hidden)
        self.out_fc1 = nn.Linear(d_hidden, d_out)
        self.out_fc2 = nn.Linear(d_out, d_out)

    def forward(self, fp_bits: torch.Tensor, exact_mass: torch.Tensor, formula_feat: torch.Tensor) -> torch.Tensor:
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


class DreaMS10226(nn.Module):
    def __init__(
        self,
        adduct_vocab_size: int = 47,
        d_head: int = 512,
        n_mol_heads: int = 8,
        d_mol_ff: int = 1536,
        n_mol_layers: int = 2,
        mol_enc_hidden: int = 512,
        max_peaks: int = 60,
        dropout: float = 0.05,
        backbone_dropout: float = 0.10,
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

        self.backbone = DreaMSBackbone(dropout=backbone_dropout)
        self.register_buffer("adduct_mult", torch.ones(adduct_vocab_size, dtype=torch.float32))
        self.register_buffer("adduct_off", torch.zeros(adduct_vocab_size, dtype=torch.float32))
        self.register_buffer("adduct_chg", torch.ones(adduct_vocab_size, dtype=torch.float32))

        self.mass_fourier = SafeExactMassFourierEncoder()
        self.adduct_emb = nn.Embedding(adduct_vocab_size + 1, 64)
        self.polarity_emb = nn.Embedding(2, 32)
        self.inst_emb = nn.Embedding(5, 32)
        meta_dim = 64 + 32 + 32 + 11
        self.meta_mass_dim = meta_dim + self.mass_fourier.out_dim * 2
        self.meta_to_backbone = nn.Linear(meta_dim, self.d_backbone, bias=False)
        self.spec_pool = SafeAttentionPool(self.d_backbone)
        self.spec_fusion = nn.Sequential(
            nn.Linear(2 * self.d_backbone + self.meta_mass_dim, d_head),
            SafeRMSNorm(d_head),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_head, d_head),
            SafeRMSNorm(d_head),
        )
        self.mol_cls_token = nn.Parameter(torch.randn(1, 1, d_head) * 0.02)
        self.bag_meta_proj = nn.Linear(meta_dim, d_head)
        self.mol_blocks = nn.ModuleList([SafeTransformerBlock(d_head, n_mol_heads, d_mol_ff, dropout=dropout) for _ in range(n_mol_layers)])
        self.mol_norm = SafeRMSNorm(d_head)
        self.mol_pool = SafeAttentionPool(d_head)
        self.mol_out_proj = nn.Sequential(
            nn.Linear(2 * d_head, d_head),
            SafeRMSNorm(d_head),
            nn.SiLU(),
            nn.Linear(d_head, d_head),
            SafeRMSNorm(d_head),
        )
        self.fp_head = nn.Linear(d_head, FP_SELECTED_BITS)
        self.spec_contrast_proj = nn.Sequential(nn.Linear(d_head, d_head), nn.SiLU(), nn.Linear(d_head, d_head))
        self.mol_encoder = SafeMolEncoder10226(d_hidden=mol_enc_hidden, d_out=d_head, dropout=0.10)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07), dtype=torch.float32))

    def _prepare_dreams_tokens(self, peak_mz: torch.Tensor, peak_int: torch.Tensor, precursor_mz: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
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
            pmz = torch.where(torch.gather(valid, 1, order), torch.gather(pmz, 1, order), torch.zeros_like(pmz))
            pint = torch.gather(pint, 1, order)
            valid = torch.gather(valid, 1, order)
            mx = pint.max(dim=-1, keepdim=True).values.clamp(min=1e-6)
            pint = torch.where(valid, (pint / mx).clamp(0.0, 1.0), torch.zeros_like(pint))
            prec_tok = torch.stack([precursor_mz.float().clamp(min=1.0), torch.full((N,), 1.1, device=device, dtype=torch.float32)], dim=-1).unsqueeze(1)
            spec = torch.cat([prec_tok, torch.stack([pmz, pint], dim=-1)], dim=1)
        return spec, valid

    def _encode_spectra_chunk(self, batch: dict[str, torch.Tensor], i0: int, i1: int) -> tuple[torch.Tensor, torch.Tensor]:
        peak_mz = batch["peak_mz"][i0:i1]
        peak_int = batch["peak_int"][i0:i1]
        n_peaks = batch["n_peaks"][i0:i1]
        precursor_mz = batch["precursor_mz"][i0:i1]
        adduct_id = batch["adduct_id"][i0:i1]
        polarity = batch["polarity"][i0:i1]
        ce_ev = batch["ce_ev"][i0:i1]
        ce_is_merged = batch["ce_is_merged"][i0:i1]
        ce_min = batch["ce_min"][i0:i1]
        ce_max = batch["ce_max"][i0:i1]
        inst_id = batch["inst_id"][i0:i1]
        base_peak_log = batch["base_peak_log"][i0:i1]

        aid_clamped = adduct_id.long().clamp(0, self.adduct_vocab_size - 1)
        with torch.amp.autocast(device_type=_amp_device_type(peak_mz), enabled=False):
            a_mult = self.adduct_mult[aid_clamped].float()
            a_off = self.adduct_off[aid_clamped].float()
            a_chg = self.adduct_chg[aid_clamped].float()
            prec_f32 = precursor_mz.float()
            implied_mass = ((prec_f32 * a_chg - a_off) / a_mult).clamp(min=10.0, max=3000.0)

        add_e = self.adduct_emb(aid_clamped)
        pol_e = self.polarity_emb(polarity.long().clamp(0, 1))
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
            npk_norm = torch.log1p(n_peaks.float()) / math.log(DREAMS_MAX_PEAKS + 1.0)
            meta_scalars = torch.stack(
                [ce_miss, ce_norm, cemin_norm, cemax_norm, ce_is_merged.float(), bpi_miss, bpi_norm, npk_norm, prec_f32 / 1000.0, implied_mass / 1000.0, (implied_mass - torch.round(implied_mass)) * 2.0],
                dim=-1,
            )
            prec_f = self.mass_fourier(prec_f32)
            impm_f = self.mass_fourier(implied_mass)

        meta_vec = torch.cat([add_e, pol_e, inst_e, meta_scalars.to(add_e.dtype)], dim=-1)
        spec_toks, peak_valid = self._prepare_dreams_tokens(peak_mz, peak_int, precursor_mz)
        h_seq = self.backbone(spec_toks, prec_meta_bias=self.meta_to_backbone(meta_vec))
        h_prec = h_seq[:, 0, :]
        h_pool = self.spec_pool(h_seq[:, 1:, :], peak_valid)
        fused_in = torch.cat([h_prec, h_pool, prec_f.to(h_prec.dtype), impm_f.to(h_prec.dtype), meta_vec.to(h_prec.dtype)], dim=-1)
        return self.spec_fusion(fused_in), meta_vec

    def forward_spectra_to_mol(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        N = int(batch["peak_mz"].shape[0])
        z_chunks, m_chunks = [], []
        for i0 in range(0, N, self.eval_spec_chunk):
            i1 = min(N, i0 + self.eval_spec_chunk)
            zc, mc = self._encode_spectra_chunk(batch, i0, i1)
            z_chunks.append(zc)
            m_chunks.append(mc)
        z_s = torch.cat(z_chunks, dim=0)
        meta_vec = torch.cat(m_chunks, dim=0)

        n_mols = int(batch["n_mols"])
        max_bag = int(batch["max_bag"])
        device = z_s.device
        D = z_s.shape[-1]
        spec_tok = z_s + self.bag_meta_proj(meta_vec.to(z_s.dtype))
        bag_x = torch.zeros((n_mols, max_bag, D), dtype=spec_tok.dtype, device=device)
        bag_valid = torch.zeros((n_mols, max_bag), dtype=torch.bool, device=device)
        bag_x[batch["bag_mol_idx"], batch["bag_slot_idx"]] = spec_tok
        bag_valid[batch["bag_mol_idx"], batch["bag_slot_idx"]] = True

        x = torch.cat([self.mol_cls_token.expand(n_mols, 1, D).to(bag_x.dtype), bag_x], dim=1)
        full_valid = torch.cat([torch.ones((n_mols, 1), dtype=torch.bool, device=device), bag_valid], dim=1)
        attn_bias = torch.zeros((n_mols, 1, 1, 1 + max_bag), dtype=x.dtype, device=device)
        attn_bias.masked_fill_(~full_valid.unsqueeze(1).unsqueeze(2), -1e4)
        for blk in self.mol_blocks:
            x = blk(x, attn_mask=attn_bias)
        x = self.mol_norm(x)
        h_mol = self.mol_out_proj(torch.cat([x[:, 0, :], self.mol_pool(x[:, 1:, :], bag_valid)], dim=-1))
        mol_fp_logits = self.fp_head(h_mol)
        spec_fp_logits = self.fp_head(z_s)
        q_raw = self.spec_contrast_proj(h_mol)
        with torch.amp.autocast(device_type=_amp_device_type(q_raw), enabled=False):
            q_spec = F.normalize(q_raw.float(), dim=-1)
        return mol_fp_logits, q_spec, spec_fp_logits

    def encode_molecules(self, fp_bits: torch.Tensor, exact_mass: torch.Tensor, formula_feat: torch.Tensor) -> torch.Tensor:
        return self.mol_encoder(fp_bits, exact_mass, formula_feat)


def discover_dreams_10226_checkpoints(model_dir: str | Path = _ai.DEFAULT_MODEL_DIR) -> list[str]:
    md = Path(model_dir)
    if not md.is_dir():
        return []
    found = sorted(str(p) for p in md.glob("dreams_10226_fold*_fp16.pt") if p.is_file())
    if not found:
        found = sorted(str(p) for p in md.glob("dreams_10226/fold*/best_ema_fp16.pt") if p.is_file())
    return found


def load_dreams_10226_checkpoint(ckpt_path: str | Path, device: str | torch.device, mask_domain_shortcuts: bool = True) -> DreaMS10226:
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
    cfg = ck.get("config", {}) if isinstance(ck, dict) else {}
    adduct_vocab_size = int(sd["adduct_mult"].shape[0]) if "adduct_mult" in sd else 47
    model = DreaMS10226(
        adduct_vocab_size=adduct_vocab_size,
        d_head=int(cfg.get("d_head", 512)),
        n_mol_heads=int(cfg.get("n_mol_heads", 8)),
        d_mol_ff=int(cfg.get("d_mol_ff", 1536)),
        n_mol_layers=int(cfg.get("n_mol_layers", 2)),
        mol_enc_hidden=int(cfg.get("mol_enc_hidden", 512)),
        max_peaks=int(cfg.get("max_peaks", 60)),
        dropout=0.0,
        backbone_dropout=0.0,
        mask_domain_shortcuts=mask_domain_shortcuts,
    )
    model.load_state_dict(sd, strict=True)
    model = model.to(device).eval()
    return model


@torch.no_grad()
def predict_dreams_10226_logits(
    test_df: Any,
    mids: Sequence[str] | None = None,
    model_dir: str | Path = _ai.DEFAULT_MODEL_DIR,
    ckpt_paths: Sequence[str] | None = None,
    device: str | torch.device | None = None,
    logit_offset: float = DREAMS_DEFAULT_OFFSET,
    apply_timstof_pos_efix: bool = True,
    mask_domain_shortcuts: bool = True,
    mol_batch_size: int = 64,
) -> dict[str, Any]:
    t0 = time.time()
    ckpts = list(ckpt_paths) if ckpt_paths is not None else discover_dreams_10226_checkpoints(model_dir)
    if not ckpts:
        return {"z_cal": {}, "z_raw": {}, "q_spec": {}, "mol_mass": {}, "meta": {"status": "no_checkpoints", "family": "dreams_10226", "n_folds": 0}}

    dev = torch.device(device) if device is not None else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_amp = dev.type == "cuda"
    amp_dtype = torch.float16  # Verified 0 NaN/Inf on T4 FP16 (r >= 0.9999994 up to 1,801 Da)!

    wanted_mids = [str(m) for m in mids] if mids is not None else list(dict.fromkeys(str(m) for m in test_df["molecule_id"].tolist()))
    valid_mids, arrays, mol_spec_lists = _ai._pack_test_df_for_spec2fp(
        test_df, wanted_mids, apply_timstof_pos_efix=apply_timstof_pos_efix, mask_domain_shortcuts=mask_domain_shortcuts
    )
    mol_mass = _av6.compute_query_mol_masses(test_df, valid_mids, apply_timstof_pos_efix=apply_timstof_pos_efix)
    if not valid_mids:
        return {"z_cal": {}, "z_raw": {}, "q_spec": {}, "mol_mass": mol_mass, "meta": {"status": "no_valid_spectra", "family": "dreams_10226", "n_folds": 0}}

    n_mols = len(valid_mids)
    z_sum = np.zeros((n_mols, FP_SELECTED_BITS), dtype=np.float64)
    q_sum = np.zeros((n_mols, 512), dtype=np.float64)
    n_ok = 0

    for ck_p in ckpts:
        model = load_dreams_10226_checkpoint(ck_p, dev, mask_domain_shortcuts=mask_domain_shortcuts)
        try:
            z_parts, q_parts = [], []
            for m0 in range(0, n_mols, mol_batch_size):
                m1 = min(n_mols, m0 + mol_batch_size)
                ord_list, bag_mol, bag_slot, max_bag = [], [], [], 1
                for local_mi, global_mi in enumerate(range(m0, m1)):
                    s_ids = mol_spec_lists[global_mi]
                    if len(s_ids) > max_bag:
                        max_bag = len(s_ids)
                    for slot_i, sid in enumerate(s_ids):
                        ord_list.append(sid)
                        bag_mol.append(local_mi)
                        bag_slot.append(slot_i)
                ord_arr = np.array(ord_list, dtype=np.int64)
                batch = {k: torch.from_numpy(v[ord_arr]).to(dev, non_blocking=True) for k, v in arrays.items()}
                batch["bag_mol_idx"] = torch.tensor(bag_mol, dtype=torch.long, device=dev)
                batch["bag_slot_idx"] = torch.tensor(bag_slot, dtype=torch.long, device=dev)
                batch["n_mols"] = m1 - m0
                batch["max_bag"] = max_bag
                with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                    mol_fp_logits, q_spec, _ = model.forward_spectra_to_mol(batch)
                z_parts.append(mol_fp_logits.float().cpu().numpy())
                q_parts.append(q_spec.float().cpu().numpy())
            z_sum += np.concatenate(z_parts, axis=0)
            q_sum += np.concatenate(q_parts, axis=0)
            n_ok += 1
        finally:
            _release_torch(model)

    inv_n = 1.0 / float(max(n_ok, 1))
    z_raw_arr = (z_sum * inv_n).astype(np.float32)
    z_cal_arr = (z_raw_arr + float(logit_offset)).astype(np.float32)
    q_arr = (q_sum * inv_n).astype(np.float32)
    q_arr /= np.maximum(np.linalg.norm(q_arr, axis=-1, keepdims=True), 1e-8)

    return {
        "z_cal": {mid: z_cal_arr[i] for i, mid in enumerate(valid_mids)},
        "z_raw": {mid: z_raw_arr[i] for i, mid in enumerate(valid_mids)},
        "q_spec": {mid: q_arr[i] for i, mid in enumerate(valid_mids)},
        "mol_mass": mol_mass,
        "meta": {
            "status": "ok",
            "family": "dreams_10226",
            "n_folds": n_ok,
            "n_mols": n_mols,
            "logit_offset": float(logit_offset),
            "seconds": round(time.time() - t0, 2),
        },
    }


@torch.no_grad()
def run_dreams_10226(
    test_df: Any,
    cands_by_mid: Mapping[str, Sequence[str]],
    model_dir: str | Path = _ai.DEFAULT_MODEL_DIR,
    ckpt_paths: Sequence[str] | None = None,
    device: str | torch.device | None = None,
    logit_offset: float = DREAMS_DEFAULT_OFFSET,
    w_bz: float = 0.65,
    w_cos: float = 0.35,
    high_mass_da: float = _av6.HIGH_MASS_THRESHOLD_DA,
    apply_timstof_pos_efix: bool = True,
    mask_domain_shortcuts: bool = True,
    mol_batch_size: int = 64,
    cand_batch_size: int = 2048,
    fp10226_cache: dict[str, Any] | None = None,
    fp_bits: np.ndarray | None = None,
) -> dict[str, Any]:
    """Score candidate pools per molecule with 5-fold DreaMS-10226 (bz, cos, fused, z_cal, z_raw)."""
    t0 = time.time()
    ckpts = list(ckpt_paths) if ckpt_paths is not None else discover_dreams_10226_checkpoints(model_dir)
    if not ckpts:
        return {"bz": {}, "cos": {}, "fused": {}, "z_cal": {}, "z_raw": {}, "mol_mass": {}, "fp10226_cache": fp10226_cache, "meta": {"status": "no_checkpoints", "family": "dreams_10226", "n_folds": 0, "seconds": 0.0}}

    dev = torch.device(device) if device is not None else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_amp = dev.type == "cuda"
    amp_dtype = torch.float16

    wanted_mids = [str(m) for m in cands_by_mid.keys() if cands_by_mid.get(m)]
    valid_mids, arrays, mol_spec_lists = _ai._pack_test_df_for_spec2fp(
        test_df, wanted_mids, apply_timstof_pos_efix=apply_timstof_pos_efix, mask_domain_shortcuts=mask_domain_shortcuts
    )
    mol_mass = _av6.compute_query_mol_masses(test_df, valid_mids, apply_timstof_pos_efix=apply_timstof_pos_efix)
    if not valid_mids:
        return {"bz": {}, "cos": {}, "fused": {}, "z_cal": {}, "z_raw": {}, "mol_mass": mol_mass, "fp10226_cache": fp10226_cache, "meta": {"status": "no_valid_spectra", "family": "dreams_10226", "n_folds": len(ckpts), "seconds": round(time.time() - t0, 2)}}

    cache, t_fp = _av6._ensure_fp10226_cache(
        cands_by_mid=cands_by_mid, valid_mids=valid_mids, fp10226_cache=fp10226_cache, model_dir=model_dir, fp_bits=fp_bits
    )
    smi_to_u = cache["smi_to_u"]
    fp_packed = cache["fp_packed"]
    cand_mass = cache["exact_mass"]
    cand_form = cache["formula_feat"]
    cand_valid = cache["valid"]

    unpacker = _av6.GPUFP10226Unpacker().to(dev)
    n_mols = len(valid_mids)
    bz_acc, cos_acc, cand_u_by_mid, cand_ok_by_mid = {}, {}, {}, {}
    active_u_set: set[int] = set()
    for mid in valid_mids:
        cs = list(cands_by_mid[mid])
        u_idx = np.array([smi_to_u[s] for s in cs], dtype=np.int64)
        cand_u_by_mid[mid] = u_idx
        cand_ok_by_mid[mid] = cand_valid[u_idx]
        active_u_set.update(u_idx.tolist())
        bz_acc[mid] = np.zeros(len(cs), dtype=np.float64)
        cos_acc[mid] = np.zeros(len(cs), dtype=np.float64)

    active_u = np.array(sorted(active_u_set), dtype=np.int64)
    n_active = len(active_u)
    u_to_local = {int(u): i for i, u in enumerate(active_u)}
    cand_local_by_mid = {mid: np.array([u_to_local[int(u)] for u in u_idx], dtype=np.int64) for mid, u_idx in cand_u_by_mid.items()}
    act_fp = fp_packed[active_u]
    act_mass = cand_mass[active_u]
    act_form = cand_form[active_u]

    z_sum = np.zeros((n_mols, FP_SELECTED_BITS), dtype=np.float64)
    n_folds_ok = 0

    for ck_p in ckpts:
        model = load_dreams_10226_checkpoint(ck_p, dev, mask_domain_shortcuts=mask_domain_shortcuts)
        try:
            fp_logits_parts, q_spec_parts = [], []
            for m0 in range(0, n_mols, mol_batch_size):
                m1 = min(n_mols, m0 + mol_batch_size)
                ord_list, bag_mol, bag_slot, max_bag = [], [], [], 1
                for local_mi, global_mi in enumerate(range(m0, m1)):
                    s_ids = mol_spec_lists[global_mi]
                    if len(s_ids) > max_bag:
                        max_bag = len(s_ids)
                    for slot_i, sid in enumerate(s_ids):
                        ord_list.append(sid)
                        bag_mol.append(local_mi)
                        bag_slot.append(slot_i)
                ord_arr = np.array(ord_list, dtype=np.int64)
                batch = {k: torch.from_numpy(v[ord_arr]).to(dev, non_blocking=True) for k, v in arrays.items()}
                batch["bag_mol_idx"] = torch.tensor(bag_mol, dtype=torch.long, device=dev)
                batch["bag_slot_idx"] = torch.tensor(bag_slot, dtype=torch.long, device=dev)
                batch["n_mols"] = m1 - m0
                batch["max_bag"] = max_bag
                with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                    mol_fp_logits, q_spec, _ = model.forward_spectra_to_mol(batch)
                fp_logits_parts.append(mol_fp_logits.float().cpu())
                q_spec_parts.append(q_spec.float().cpu())

            all_z_raw = torch.cat(fp_logits_parts, dim=0)
            all_z_cal_np = (all_z_raw + float(logit_offset)).numpy()
            all_q_np = torch.cat(q_spec_parts, dim=0).numpy()
            z_sum += all_z_raw.numpy()

            m_parts = []
            for c0 in range(0, n_active, cand_batch_size):
                c1 = min(n_active, c0 + cand_batch_size)
                pk_t = torch.from_numpy(act_fp[c0:c1]).to(dev)
                ms_t = torch.from_numpy(act_mass[c0:c1]).to(dev)
                fm_t = torch.from_numpy(act_form[c0:c1]).to(dev)
                fp_b = unpacker(pk_t)
                with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                    m_emb = model.encode_molecules(fp_b, ms_t, fm_t)
                m_parts.append(m_emb.float().cpu())
            all_m_np = torch.cat(m_parts, dim=0).numpy() if m_parts else np.zeros((0, 512), dtype=np.float32)

            for mi, mid in enumerate(valid_mids):
                loc = cand_local_by_mid[mid]
                if len(loc) == 0:
                    continue
                bits_sub = np.unpackbits(act_fp[loc], axis=1, bitorder=_av6.FP_10226_BITORDER)[:, :FP_SELECTED_BITS].astype(np.float32)
                bz_acc[mid] += bits_sub @ all_z_cal_np[mi]
                cos_acc[mid] += all_m_np[loc] @ all_q_np[mi]
            n_folds_ok += 1
        finally:
            _release_torch(model)

    inv_f = 1.0 / float(max(n_folds_ok, 1))
    z_raw_out = {mid: (z_sum[i] * inv_f).astype(np.float32) for i, mid in enumerate(valid_mids)}
    z_cal_out = {mid: (z_raw_out[mid] + float(logit_offset)).astype(np.float32) for mid in valid_mids}

    bz_out, cos_out, fused_out = {}, {}, {}
    n_high_mass = 0
    for mid in valid_mids:
        cs = list(cands_by_mid[mid])
        ok = cand_ok_by_mid[mid]
        bz_v = np.where(ok, bz_acc[mid] * inv_f, np.nan)
        cos_v = np.where(ok, cos_acc[mid] * inv_f, np.nan)
        z_bz = _ai._zscore_np(bz_v)
        z_cos = _ai._zscore_np(cos_v)
        m_da = mol_mass.get(mid)
        is_hm = bool(m_da is not None and m_da > float(high_mass_da))
        if is_hm:
            n_high_mass += 1
            fus_v = z_bz
        else:
            fus_v = float(w_bz) * z_bz + float(w_cos) * z_cos
        bz_out[mid] = {s: (float(bz_v[i]) if ok[i] and math.isfinite(bz_v[i]) else None) for i, s in enumerate(cs)}
        cos_out[mid] = {s: (float(cos_v[i]) if ok[i] and math.isfinite(cos_v[i]) else None) for i, s in enumerate(cs)}
        fused_out[mid] = {s: (float(fus_v[i]) if ok[i] and math.isfinite(fus_v[i]) else None) for i, s in enumerate(cs)}

    return {
        "bz": bz_out,
        "cos": cos_out,
        "fused": fused_out,
        "z_cal": z_cal_out,
        "z_raw": z_raw_out,
        "mol_mass": mol_mass,
        "fp10226_cache": cache,
        "meta": {
            "status": "ok",
            "family": "dreams_10226",
            "n_folds": n_folds_ok,
            "n_mols": n_mols,
            "n_high_mass_bz_only": n_high_mass,
            "logit_offset": float(logit_offset),
            "fp_s": round(t_fp, 2),
            "seconds": round(time.time() - t0, 2),
        },
    }


# ==============================================================================
# 2. 4-Way Decoupled PubChem Ranking Blend (Preserves Exact v6c Gate Parity!)
# ==============================================================================
def blend_4way_10226_with_fpnet(
    z_fpn: np.ndarray,
    z_s2: np.ndarray | None,
    z_ul: np.ndarray | None,
    z_dr: np.ndarray | None,
    exact_mass: float | None = None,
    high_mass_da: float = _av6.HIGH_MASS_THRESHOLD_DA,
) -> np.ndarray:
    """4-way (Spec2FP v2 + UltraMS v2 + DreaMS-10226 + FPNet) variance-matched blend for v4g RANKING ONLY.

    CRITICAL: Caller MUST NOT use this vector for best_pool_fz, fz_top, raw_fz, or S_fpn!
    All FROZEN cell 43 gate quantities MUST strictly use unmodified z_fpn (v6c Option 1 invariant).
    """
    z_f = np.asarray(z_fpn, dtype=np.float32)
    s_f = float(np.std(z_f))
    if s_f < 1e-6:
        return z_f
    w_s2, w_ul, w_dr, w_f = BLEND_4WAY_HM if (exact_mass is not None and float(exact_mass) > float(high_mass_da)) else BLEND_4WAY_NORM
    parts = [(w_f, z_f)]
    for w, arr in ((w_s2, z_s2), (w_ul, z_ul), (w_dr, z_dr)):
        if arr is not None:
            a = np.asarray(arr, dtype=np.float32)
            sa = float(np.std(a))
            if sa > 1e-6 and np.all(np.isfinite(a)):
                parts.append((w, a * (s_f / sa)))
    tot_w = sum(w for w, _ in parts)
    if tot_w <= 0.0:
        return z_f
    out = np.zeros_like(z_f, dtype=np.float32)
    for w, a in parts:
        out += (w / tot_w) * a
    return out


def predict_10226_4way_ensemble_logits(
    test_df: Any,
    mids: Sequence[str] | None = None,
    model_dir: str | Path = _ai.DEFAULT_MODEL_DIR,
    device: str | torch.device | None = None,
    s2_offset: float = 1.00,
    ul_offset: float = 1.00,
    dr_offset: float = 1.00,
    apply_timstof_pos_efix: bool = True,
    mask_domain_shortcuts: bool = True,
    cache_path: str | Path | None = None,
) -> dict[str, Any]:
    """Predict Spec2FP v2 + UltraMS v2 + DreaMS-10226 calibrated logits for v4g PubChem ranking."""
    t0 = time.time()
    ens2 = _av6.predict_10226_ensemble_logits(
        test_df, mids=mids, model_dir=model_dir, device=device,
        s2_offset=s2_offset, ul_offset=ul_offset,
        apply_timstof_pos_efix=apply_timstof_pos_efix, mask_domain_shortcuts=mask_domain_shortcuts,
        cache_path=cache_path,
    )
    dr = predict_dreams_10226_logits(
        test_df, mids=mids, model_dir=model_dir, device=device,
        logit_offset=dr_offset, apply_timstof_pos_efix=apply_timstof_pos_efix,
        mask_domain_shortcuts=mask_domain_shortcuts,
    )
    meta = dict(ens2.get("meta") or {})
    meta["n_dr_folds"] = int((dr.get("meta") or {}).get("n_folds", 0))
    meta["dr_seconds"] = float((dr.get("meta") or {}).get("seconds", 0.0))
    meta["total_seconds"] = round(time.time() - t0, 2)
    return {
        "z_s2": ens2.get("z_s2") or {},
        "z_ul": ens2.get("z_ul") or {},
        "z_dr": dr.get("z_cal") or {},
        "z_ens": ens2.get("z_ens") or {},
        "meta": meta,
    }


def blend_3fam_for_msnovelist(
    z_s2_raw: np.ndarray | None,
    z_ul_raw: np.ndarray | None,
    z_dr_raw: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return (z3_raw, p3_prob) using val_fold0_np-calibrated 3-family neural FP blend."""
    avail = [(MSNOV_3FAM_W[0], z_s2_raw), (MSNOV_3FAM_W[1], z_ul_raw), (MSNOV_3FAM_W[2], z_dr_raw)]
    present = [(w, np.clip(np.asarray(z, dtype=np.float32), -25.0, 25.0)) for w, z in avail if z is not None]
    if not present:
        return None
    if len(present) == 3:
        z3 = present[0][0] * present[0][1] + present[1][0] * present[1][1] + present[2][0] * present[2][1] + MSNOV_3FAM_BIAS
    else:
        wsum = sum(w for w, _ in present)
        z3 = sum((w / wsum) * z for w, z in present)
    p3 = (1.0 / (1.0 + np.exp(-np.clip(z3, -25.0, 25.0)))).astype(np.float32)
    return z3.astype(np.float32), p3


# ==============================================================================
# 3. Pure-Python Offline Formula Solver (Python 3.13 Safe, Zero Internet!)
# ==============================================================================
def _parse_formula_13(f: str) -> np.ndarray:
    c = np.zeros(len(F_ELEMS), dtype=np.float64)
    if not f:
        return c
    for el, n in _FORMULA_RE.findall(str(f)):
        if el in F_ELEM_IDX:
            c[F_ELEM_IDX[el]] += float(int(n) if n else 1)
    return c


def _calc_dbe_13(c: np.ndarray) -> float:
    return float(c[0] + c[10] - 0.5 * (c[1] + c[6] + c[7] + c[8] + c[9]) + 0.5 * (c[2] + c[4]) + 1.0)


def _counts13_to_hill(c: np.ndarray) -> str:
    parts = []
    if c[0] > 0:
        parts.append(f"C{int(c[0]) if c[0] > 1 else ''}")
        if c[1] > 0:
            parts.append(f"H{int(c[1]) if c[1] > 1 else ''}")
    for el in sorted(F_ELEMS):
        if c[0] > 0 and el in ("C", "H"):
            continue
        v = int(c[F_ELEM_IDX[el]])
        if v > 0:
            parts.append(f"{el}{v if v > 1 else ''}")
    return "".join(parts)


def load_offline_formula_assets(model_dir: str | Path = _ai.DEFAULT_MODEL_DIR) -> dict[str, np.ndarray] | None:
    p = Path(model_dir) / "offline_formula_assets_v7.npz"
    if not p.is_file():
        return None
    z = np.load(str(p), allow_pickle=False)
    return {
        "W": z["W_elem_fp16"].astype(np.float32),
        "f_masses": z["f_masses"].astype(np.float64),
        "f_counts": z["f_counts"].astype(np.float64),
        "f_log_freq": z["f_log_freq"].astype(np.float64),
    }


def _enumerate_guided_formulas(m0: float, yh_cnt: np.ndarray, yh_bin: np.ndarray, ppm_tol: float = 12.0) -> list[tuple[str, float, np.ndarray]]:
    tol = max(m0 * ppm_tol * 1e-6, 0.004)
    n_lo = max(0, int(math.floor(yh_cnt[2] - 3.5)))
    n_hi = max(2, int(math.ceil(yh_cnt[2] + 3.5)))
    o_lo = max(0, int(math.floor(yh_cnt[3] - 4.5)))
    o_hi = max(3, int(math.ceil(yh_cnt[3] + 4.5)))
    p_hi = max(0, int(math.ceil(yh_cnt[4] + 1.2))) if (yh_cnt[4] > 0.12 or yh_bin[2] > 0.12) else 0
    s_hi = max(0, int(math.ceil(yh_cnt[5] + 1.5))) if (yh_cnt[5] > 0.12 or yh_bin[3] > 0.12) else 1
    f_hi = max(0, int(math.ceil(yh_cnt[6] + 2.0))) if (yh_cnt[6] > 0.12 or yh_bin[4] > 0.10) else 0
    cl_hi = max(0, int(math.ceil(yh_cnt[7] + 1.5))) if (yh_cnt[7] > 0.12 or yh_bin[5] > 0.10) else 0
    br_hi = max(0, int(math.ceil(yh_cnt[8] + 1.2))) if (yh_cnt[8] > 0.10 or yh_bin[6] > 0.08) else 0
    i_hi = max(0, int(math.ceil(yh_cnt[9] + 1.2))) if (yh_cnt[9] > 0.10 or yh_bin[7] > 0.08) else 0

    mC, mH, mN, mO, mP, mS, mF, mCl, mBr, mI = F_ELEM_MASS[:10]
    out = []
    for i_c in range(i_hi + 1):
        for br_c in range(br_hi + 1):
            for cl_c in range(cl_hi + 1):
                for f_c in range(f_hi + 1):
                    m_hal = i_c * mI + br_c * mBr + cl_c * mCl + f_c * mF
                    if m_hal >= m0:
                        continue
                    n_hal = i_c + br_c + cl_c + f_c
                    for p_c in range(p_hi + 1):
                        for s_c in range(s_hi + 1):
                            m_ps = m_hal + p_c * mP + s_c * mS
                            if m_ps >= m0:
                                continue
                            for n_c in range(n_lo, n_hi + 1):
                                for o_c in range(o_lo, o_hi + 1):
                                    rem = m0 - m_ps - n_c * mN - o_c * mO
                                    if rem < 12.0:
                                        continue
                                    c_min = max(1, int(math.floor((rem - tol) / (12.0 + 3.2 * mH))), int(math.floor(yh_cnt[0] - 8.0)))
                                    c_max = min(int(math.floor((rem + tol) / 12.0)), int(math.ceil(yh_cnt[0] + 8.0)))
                                    for c_c in range(c_min, c_max + 1):
                                        rem_h = rem - 12.0 * c_c
                                        if rem_h < -tol:
                                            break
                                        h_c = int(round(rem_h / mH))
                                        if h_c < 0 or (h_c + n_hal + n_c + p_c) % 2 != 0:
                                            continue
                                        rdb = c_c - 0.5 * (h_c + n_hal) + 0.5 * (n_c + p_c) + 1.0
                                        if rdb < 0.0 or rdb > c_c + n_c + 2:
                                            continue
                                        if h_c / max(c_c, 1) > 3.2 or o_c / max(c_c, 1) > 2.2 or n_c / max(c_c, 1) > 2.0:
                                            continue
                                        exact_m = m_ps + n_c * mN + o_c * mO + 12.0 * c_c + h_c * mH
                                        if abs(exact_m - m0) <= tol:
                                            cnt = np.zeros(len(F_ELEMS), dtype=np.float64)
                                            cnt[0], cnt[1], cnt[2], cnt[3] = c_c, h_c, n_c, o_c
                                            cnt[4], cnt[5], cnt[6], cnt[7], cnt[8], cnt[9] = p_c, s_c, f_c, cl_c, br_c, i_c
                                            out.append((_counts13_to_hill(cnt), exact_m, cnt))
    return out


def predict_offline_formulas(
    obs_mass: float,
    p_3fam: np.ndarray,
    assets: Mapping[str, np.ndarray],
    db_cand_formulas: Sequence[str] | None = None,
    db_cand_scores: Sequence[float] | None = None,
    w_db: float = 20.0,
    top_k: int = 2,
) -> list[dict[str, Any]]:
    """Return top-k exact molecular formulas with counts14, exact_mass, and dbe (100% offline)."""
    m0 = float(obs_mass)
    feat = np.empty(FP_SELECTED_BITS + 3, dtype=np.float32)
    feat[:FP_SELECTED_BITS] = np.asarray(p_3fam, dtype=np.float32)
    feat[FP_SELECTED_BITS] = m0 / 500.0
    feat[FP_SELECTED_BITS + 1] = math.log1p(max(m0, 0.0)) / 7.0
    feat[FP_SELECTED_BITS + 2] = 1.0
    yhat = feat @ assets["W"]
    yh_cnt = np.clip(yhat[:13].astype(np.float64), 0.0, None)
    yh_dbe = float(yhat[13])
    yh_bin = np.clip(yhat[14:].astype(np.float64), 0.0, 1.0)

    f_masses = assets["f_masses"]
    f_counts = assets["f_counts"]
    f_log_freq = assets["f_log_freq"]
    tol = max(m0 * 12e-6, 0.005)
    a = int(np.searchsorted(f_masses, m0 - tol, "left"))
    b = int(np.searchsorted(f_masses, m0 + tol, "right"))

    c_forms: dict[str, tuple[float, np.ndarray, float, np.ndarray, float, bool]] = {}
    for j in range(a, b):
        cnt = f_counts[j]
        fn = _counts13_to_hill(cnt)
        if fn and fn not in c_forms:
            c_forms[fn] = (float(f_masses[j]), cnt, _calc_dbe_13(cnt), (cnt[2:] > 0).astype(np.float64), float(f_log_freq[j]), False)

    for fn, fm, fc in _enumerate_guided_formulas(m0, yh_cnt, yh_bin, ppm_tol=12.0):
        if fn and fn not in c_forms:
            c_forms[fn] = (fm, fc, _calc_dbe_13(fc), (fc[2:] > 0).astype(np.float64), 0.0, True)

    db_f_score: dict[str, float] = {}
    if db_cand_formulas:
        by_f: dict[str, list[float]] = defaultdict(list)
        if db_cand_scores is not None and len(db_cand_scores) == len(db_cand_formulas):
            arr = np.asarray(db_cand_scores, dtype=np.float64)
            fin = np.isfinite(arr)
            if int(fin.sum()) >= 2:
                mu, sd = float(arr[fin].mean()), float(arr[fin].std()) + 1e-6
                zsc = np.where(fin, (arr - mu) / sd, 0.0)
            else:
                zsc = np.zeros(len(db_cand_formulas), dtype=np.float64)
        else:
            zsc = np.linspace(1.5, -0.5, len(db_cand_formulas), dtype=np.float64)
        for cf, zs_v in zip(db_cand_formulas, zsc):
            cfs = str(cf or "").strip()
            if not cfs:
                continue
            by_f[cfs].append(float(zs_v))
            if cfs not in c_forms:
                cnt = _parse_formula_13(cfs)
                fm = float(np.dot(cnt, F_ELEM_MASS))
                if abs(fm - m0) <= max(tol * 2.0, 0.02):
                    c_forms[cfs] = (fm, cnt, _calc_dbe_13(cnt), (cnt[2:] > 0).astype(np.float64), 0.5, False)
        for cf, vals in by_f.items():
            db_f_score[cf] = max(vals) + 0.15 * math.log(len(vals))

    w_cnt = np.array([0.45, 0.12, 1.5, 1.1, 2.5, 2.2, 2.5, 2.6, 2.8, 2.8, 2.0, 2.0, 2.0], dtype=np.float64)
    w_bin = np.array([2.2, 1.2, 3.5, 3.0, 3.5, 3.5, 3.2, 3.2, 2.5, 2.5, 2.5], dtype=np.float64)
    # Normalize w_db cleanly to match calibrated consensus weight
    db_scale = 2.0 * (float(w_db) / 20.0)

    scored = []
    for fn, (fm, fc, fdbe, fb, lfreq, is_enum_only) in c_forms.items():
        ppm = abs(fm - m0) / max(m0, 1.0) * 1e6
        s = (
            -0.35 * (ppm**2) / 9.0
            - float(np.sum(w_cnt * np.abs(fc - yh_cnt)))
            - 0.35 * abs(fdbe - yh_dbe)
            - float(np.sum(w_bin * np.abs(fb - yh_bin)))
            + 0.35 * lfreq
            - (0.8 if is_enum_only else 0.0)
        )
        if db_f_score:
            s += db_scale * db_f_score[fn] if fn in db_f_score else -1.4
        scored.append((s, fn, fm, fc, fdbe))
    scored.sort(key=lambda x: x[0], reverse=True)

    out = []
    for s, fn, fm, fc, fdbe in scored[: max(1, int(top_k))]:
        c14 = np.zeros(14, dtype=np.float32)
        c14[:13] = fc.astype(np.float32)
        out.append({"formula": fn, "exact_mass": float(fm), "counts14": c14, "dbe": float(fdbe), "score": float(s)})
    return out


# ==============================================================================
# 4. MSNovelist-10226 v2 Model & 2-Tier Class-3 De Novo Rescue
# ==============================================================================
class _MSNovRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=_amp_device_type(x), enabled=False):
            xf = x.float()
            y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight.float()
        return y.type_as(x)


class _MSNovSwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w12 = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w3 = nn.Linear(d_ff, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.drop(F.silu(x1) * x2))


class _MSNovEncoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = _MSNovRMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = _MSNovRMSNorm(d_model)
        self.ffn = _MSNovSwiGLU(d_model, d_ff, dropout=dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
        x = x + self.drop(self.out(y.transpose(1, 2).contiguous().view(B, T, C)))
        return x + self.drop(self.ffn(self.norm2(x)))


class _MSNovDecoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = _MSNovRMSNorm(d_model)
        self.self_qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.self_out = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = _MSNovRMSNorm(d_model)
        self.cross_q = nn.Linear(d_model, d_model, bias=False)
        self.cross_kv = nn.Linear(d_model, 2 * d_model, bias=False)
        self.cross_out = nn.Linear(d_model, d_model, bias=False)
        self.norm3 = _MSNovRMSNorm(d_model)
        self.ffn = _MSNovSwiGLU(d_model, d_ff, dropout=dropout)
        self.drop = nn.Dropout(dropout)

    def project_memory_kv(self, mem: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, M, C = mem.shape
        k, v = self.cross_kv(mem).chunk(2, dim=-1)
        return (
            k.view(B, M, self.n_heads, self.head_dim).transpose(1, 2),
            v.view(B, M, self.n_heads, self.head_dim).transpose(1, 2),
        )

    def forward(
        self,
        x: torch.Tensor,
        mem_kv: tuple[torch.Tensor, torch.Tensor],
        self_kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        B, T, C = x.shape
        q, k, v = self.self_qkv(self.norm1(x)).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        if self_kv_cache is not None:
            k = torch.cat([self_kv_cache[0], k], dim=2)
            v = torch.cat([self_kv_cache[1], v], dim=2)
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
        x = x + self.drop(self.self_out(y.transpose(1, 2).contiguous().view(B, T, C)))
        q2 = self.cross_q(self.norm2(x)).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        y2 = F.scaled_dot_product_attention(q2, mem_kv[0], mem_kv[1], dropout_p=0.0, is_causal=False)
        x = x + self.drop(self.cross_out(y2.transpose(1, 2).contiguous().view(B, T, C)))
        return x + self.drop(self.ffn(self.norm3(x))), (k, v)


class MSNovelist10226(nn.Module):
    def __init__(
        self,
        vocab_size: int = 76,
        max_seq_len: int = 160,
        d_model: int = 512,
        n_heads: int = 8,
        n_enc_layers: int = 2,
        n_dec_layers: int = 8,
        d_ff: int = 1152,
        dropout: float = 0.0,
        n_elements: int = 14,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.d_model = d_model
        self.n_elements = n_elements
        self.register_buffer("bit_freqs", torch.full((FP_SELECTED_BITS,), 0.05, dtype=torch.float32))
        self.bit_w1 = nn.Parameter(torch.full((FP_SELECTED_BITS,), 0.50))
        self.bit_w2 = nn.Parameter(torch.full((FP_SELECTED_BITS,), 0.30))
        self.bit_w3 = nn.Parameter(torch.full((FP_SELECTED_BITS,), 0.20))
        self.bit_bias = nn.Parameter(torch.zeros(FP_SELECTED_BITS))

        self.block_encoders = nn.ModuleList()
        self.block_meta = []
        for _, s0, s1, hid, n_tok in FP_BLOCK_SPECS:
            self.block_encoders.append(
                nn.Sequential(
                    nn.Linear(s1 - s0, hid),
                    _MSNovRMSNorm(hid),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hid, n_tok * d_model),
                )
            )
            self.block_meta.append((s0, s1, n_tok))

        self.elem_emb = nn.Embedding(n_elements, d_model)
        self.elem_mlp = nn.Sequential(nn.Linear(16, 128), nn.GELU(), nn.Linear(128, d_model))
        self.register_buffer("fourier_periods", torch.tensor([2.0, 4.0, 8.0, 16.0, 32.0, 64.0], dtype=torch.float32), persistent=False)
        self.chem_global_mlp = nn.Sequential(nn.Linear(12, 128), nn.GELU(), nn.Linear(128, d_model))
        self.fp_stats_mlp = nn.Sequential(nn.Linear(14, 128), nn.GELU(), nn.Linear(128, d_model))

        self.n_mem_tokens = 32 + n_elements + 2
        self.mem_pos_emb = nn.Parameter(torch.randn(1, self.n_mem_tokens, d_model) * 0.02)
        self.mem_norm_in = _MSNovRMSNorm(d_model)
        self.enc_layers = nn.ModuleList([_MSNovEncoderBlock(d_model, n_heads, d_ff, dropout=dropout) for _ in range(n_enc_layers)])
        self.mem_norm_out = _MSNovRMSNorm(d_model)

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.dec_drop = nn.Dropout(dropout)
        self.dec_layers = nn.ModuleList([_MSNovDecoderBlock(d_model, n_heads, d_ff, dropout=dropout) for _ in range(n_dec_layers)])
        self.dec_norm_out = _MSNovRMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def encode_conditioning(self, fp_prob: torch.Tensor, elem_counts: torch.Tensor, exact_mass: torch.Tensor, dbe: torch.Tensor) -> torch.Tensor:
        B = fp_prob.shape[0]
        with torch.amp.autocast(device_type=_amp_device_type(fp_prob), enabled=False):
            p = fp_prob.float().clamp(0.0, 1.0)
            bf = self.bit_freqs.float()
            p_sqrt = torch.sqrt(p + 1e-6) - 1e-3
            p_lift = 0.3 * torch.log1p(F.relu((p - bf) / (bf + 0.02)))
            x_bit = (self.bit_w1.float() * p + self.bit_w2.float() * p_sqrt + self.bit_w3.float() * p_lift + self.bit_bias.float()).type_as(fp_prob)

            ec = elem_counts.float()
            heavy = (ec.sum(dim=1, keepdim=True) - ec[:, 1:2]).clamp_min(1.0)
            angles = (ec.unsqueeze(-1) / self.fourier_periods.float()) * (2.0 * math.pi)
            e_feats = torch.cat(
                [(ec / 20.0).unsqueeze(-1), (torch.log1p(ec) / 4.0).unsqueeze(-1), (ec / (heavy + 1.0)).unsqueeze(-1), (ec > 0.5).float().unsqueeze(-1), torch.sin(angles), torch.cos(angles)],
                dim=-1,
            ).type_as(fp_prob)

            m = exact_mass.float().unsqueeze(-1)
            db = dbe.float().unsqueeze(-1)
            c_cnt, h_cnt, n_cnt, o_cnt = ec[:, 0:1], ec[:, 1:2], ec[:, 2:3], ec[:, 3:4]
            hetero = (heavy - c_cnt).clamp_min(0.0)
            chem_feats = torch.cat(
                [m / 500.0, torch.log1p(m.clamp_min(0.0)) / 7.0, heavy / 50.0, torch.log1p(heavy) / 4.0, db / 20.0, (db >= 0.0).float(), h_cnt / (c_cnt + 1.0), o_cnt / (c_cnt + 1.0), n_cnt / (c_cnt + 1.0), hetero / (c_cnt + 1.0), m - torch.floor(m), torch.log1p(c_cnt) / 4.0],
                dim=-1,
            ).type_as(fp_prob)

            p_cl = p.clamp(1e-5, 1.0 - 1e-5)
            ent = -(p_cl * torch.log(p_cl) + (1.0 - p_cl) * torch.log(1.0 - p_cl)).mean(dim=1, keepdim=True)
            block_means = [p[:, s0:s1].mean(dim=1, keepdim=True) for s0, s1, _ in self.block_meta]
            fp_stats = torch.cat(
                [p.sum(dim=1, keepdim=True) / 1000.0, p.mean(dim=1, keepdim=True), (p * (1.0 - p)).mean(dim=1, keepdim=True) * 4.0, ent, (p >= 0.5).float().mean(dim=1, keepdim=True), (p >= 0.9).float().mean(dim=1, keepdim=True), (p <= 0.05).float().mean(dim=1, keepdim=True), *block_means],
                dim=-1,
            ).type_as(fp_prob)

        fp_toks = torch.cat([enc(x_bit[:, s0:s1]).view(B, n_tok, self.d_model) for enc, (s0, s1, n_tok) in zip(self.block_encoders, self.block_meta)], dim=1)
        elem_toks = self.elem_mlp(e_feats) + self.elem_emb(torch.arange(self.n_elements, device=fp_prob.device)).unsqueeze(0)
        chem_tok = self.chem_global_mlp(chem_feats).unsqueeze(1)
        fp_stat_tok = self.fp_stats_mlp(fp_stats).unsqueeze(1)

        mem = self.mem_norm_in(torch.cat([fp_toks, elem_toks, chem_tok, fp_stat_tok], dim=1) + self.mem_pos_emb.type_as(fp_toks))
        for layer in self.enc_layers:
            mem = layer(mem)
        return self.mem_norm_out(mem)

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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        device = fp_prob.device
        B = fp_prob.shape[0]
        K = beam_size
        V = self.vocab_size
        mem = self.encode_conditioning(fp_prob, elem_counts, exact_mass, dbe)
        mem_exp = mem.unsqueeze(1).expand(B, K, -1, -1).reshape(B * K, mem.shape[1], mem.shape[2])
        mem_kvs = [layer.project_memory_kv(mem_exp) for layer in self.dec_layers]

        seqs = torch.full((B, K, 1), bos_id, dtype=torch.long, device=device)
        beam_scores = torch.full((B, K), -1e9, dtype=torch.float32, device=device)
        beam_scores[:, 0] = 0.0
        finished = torch.zeros((B, K), dtype=torch.bool, device=device)
        kv_caches: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(self.dec_layers)
        cur_tok = seqs[:, :, -1].reshape(B * K, 1)

        for step in range(max_len):
            pos = torch.full((1,), step, dtype=torch.long, device=device)
            x = self.tok_emb(cur_tok) + self.pos_emb(pos).unsqueeze(0)
            new_caches = []
            for li, layer in enumerate(self.dec_layers):
                x, nc = layer(x, mem_kv=mem_kvs[li], self_kv_cache=kv_caches[li])
                new_caches.append(nc)
            logits = self.lm_head(self.dec_norm_out(x[:, -1, :])).float()
            log_probs = F.log_softmax(logits, dim=-1).view(B, K, V)
            if finished.any():
                pad_only = torch.full((1, 1, V), -1e9, dtype=torch.float32, device=device)
                pad_only[0, 0, pad_id] = 0.0
                log_probs = torch.where(finished.unsqueeze(-1), pad_only, log_probs)
            cand_scores = beam_scores.unsqueeze(-1) + log_probs
            if step == 0:
                top_scores, top_idx = torch.topk(cand_scores[:, 0, :], k=min(K, V), dim=-1)
                if K > V:
                    top_scores = torch.cat([top_scores, torch.full((B, K - V), -1e9, device=device)], dim=-1)
                    top_idx = torch.cat([top_idx, torch.zeros((B, K - V), dtype=torch.long, device=device)], dim=-1)
                parent_beam = torch.zeros_like(top_idx)
                next_tok = top_idx
            else:
                top_scores, top_idx = torch.topk(cand_scores.view(B, K * V), k=K, dim=-1)
                parent_beam = top_idx // V
                next_tok = top_idx % V

            gather_flat = ((torch.arange(B, device=device) * K).unsqueeze(1) + parent_beam).reshape(B * K)
            seqs = torch.cat([torch.gather(seqs, 1, parent_beam.unsqueeze(-1).expand(B, K, seqs.shape[2])), next_tok.unsqueeze(-1)], dim=-1)
            finished = torch.gather(finished, 1, parent_beam) | (next_tok == eos_id)
            beam_scores = top_scores
            kv_caches = [(ck.index_select(0, gather_flat), cv.index_select(0, gather_flat)) for ck, cv in new_caches]
            cur_tok = next_tok.reshape(B * K, 1)
            if finished.all():
                break
        return seqs, beam_scores


def load_msnovelist_v2_checkpoint(model_dir: str | Path, device: str | torch.device) -> tuple[MSNovelist10226, dict[str, Any]]:
    p = Path(model_dir) / "msnovelist_10226_v2_fp16.pt"
    ck = torch.load(str(p), map_location="cpu", weights_only=True)
    cfg = ck["config"]
    model = MSNovelist10226(
        vocab_size=int(cfg["vocab_size"]),
        max_seq_len=int(cfg["max_seq_len"]),
        d_model=int(cfg["d_model"]),
        n_heads=int(cfg["n_heads"]),
        n_enc_layers=int(cfg["n_enc_layers"]),
        n_dec_layers=int(cfg["n_dec_layers"]),
        d_ff=int(cfg["d_ff"]),
        dropout=0.0,
        n_elements=int(cfg["n_elements"]),
    )
    model.load_state_dict(ck["state_dict"], strict=True)
    model = model.to(device).eval()
    meta = {
        "vocab": list(ck["vocab"]),
        "pad_id": int(ck["pad_id"]),
        "bos_id": int(ck["bos_id"]),
        "eos_id": int(ck["eos_id"]),
    }
    return model, meta


def _canon_ik14_bounded(smi: str, te: Any) -> tuple[str | None, str | None, str | None]:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None, None, None
    try:
        Chem.RemoveStereochemistry(m)
        can_smi = Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)
        form = rdMolDescriptors.CalcMolFormula(m)
        mt = m
        try:
            mt = te.Canonicalize(m)
        except Exception:
            mt = m
        ik = Chem.MolToInchiKey(mt)[:14]
        return can_smi, ik, form
    except Exception:
        return None, None, None


@torch.no_grad()
def run_msnovelist_v2_class3_generation(
    trigger_mids: Sequence[str],
    obs_mass_map: Mapping[str, float],
    z_s2_raw: Mapping[str, np.ndarray],
    z_ul_raw: Mapping[str, np.ndarray],
    z_dr_raw: Mapping[str, np.ndarray],
    existing_smis_by_mid: Mapping[str, Sequence[str]],
    model_dir: str | Path = _ai.DEFAULT_MODEL_DIR,
    device: str | torch.device | None = None,
    beam_size: int = 32,
    batch_size: int = 8,
    max_novel_per_mol: int = 10,
    max_seconds: float = 110.0,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Run offline MSNovelist-10226 v2 beam search for triggered molecules, returning ONLY novel valid SMILES."""
    t0 = time.time()
    assets = load_offline_formula_assets(model_dir)
    if assets is None or not (Path(model_dir) / "msnovelist_10226_v2_fp16.pt").is_file():
        return {}, {"status": "missing_assets", "n_triggered": 0, "n_novel_total": 0}

    dev = torch.device(device) if device is not None else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_amp = dev.type == "cuda"
    amp_dtype = torch.float16

    te = rdMolStandardize.TautomerEnumerator()
    te.SetMaxTautomers(32)
    te.SetMaxTransforms(32)

    # Precompute 3-fam FP + offline top-1/top-2 formulas + existing canon_ik14 sets
    jobs: list[dict[str, Any]] = []
    existing_iks: dict[str, set[str]] = {}
    p3_by_mid: dict[str, np.ndarray] = {}
    z3_by_mid: dict[str, np.ndarray] = {}

    for mid in trigger_mids:
        m0 = obs_mass_map.get(mid)
        if m0 is None or not math.isfinite(float(m0)) or float(m0) < 50.0 or float(m0) > 1500.0:
            continue
        bl = blend_3fam_for_msnovelist(z_s2_raw.get(mid), z_ul_raw.get(mid), z_dr_raw.get(mid))
        if bl is None:
            continue
        z3, p3 = bl
        p3_by_mid[mid] = p3
        z3_by_mid[mid] = z3

        ex_list = list(existing_smis_by_mid.get(mid) or ())
        ex_set: set[str] = set()
        db_forms: list[str] = []
        for s in ex_list[:25]:
            _, ik, fm = _canon_ik14_bounded(s, te)
            if ik:
                ex_set.add(ik)
            if fm:
                db_forms.append(fm)
        existing_iks[mid] = ex_set

        f_preds = predict_offline_formulas(float(m0), p3, assets, db_cand_formulas=db_forms if db_forms else None, w_db=20.0, top_k=2)
        if not f_preds:
            continue
        # Run top-1 formula always; also run top-2 formula if DB pool is sparse (< 10 cands)
        n_f = 2 if (len(ex_list) < 10 and len(f_preds) >= 2) else 1
        for fi in range(n_f):
            fp_i = f_preds[fi]
            jobs.append({"mid": mid, "p3": p3, "counts14": fp_i["counts14"], "exact_mass": fp_i["exact_mass"], "dbe": fp_i["dbe"], "formula": fp_i["formula"]})

    if not jobs:
        return {}, {"status": "no_valid_jobs", "n_triggered": len(trigger_mids), "n_novel_total": 0}

    model, meta = load_msnovelist_v2_checkpoint(model_dir, dev)
    vocab = meta["vocab"]
    pad_id, bos_id, eos_id = meta["pad_id"], meta["bos_id"], meta["eos_id"]

    novel_by_mid: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    n_jobs_done = 0
    try:
        for i0 in range(0, len(jobs), batch_size):
            if (time.time() - t0) > float(max_seconds):
                break
            chunk = jobs[i0 : i0 + batch_size]
            fp_t = torch.from_numpy(np.stack([j["p3"] for j in chunk], axis=0)).to(dev)
            ec_t = torch.from_numpy(np.stack([j["counts14"] for j in chunk], axis=0)).to(dev)
            em_t = torch.tensor([j["exact_mass"] for j in chunk], dtype=torch.float32, device=dev)
            db_t = torch.tensor([j["dbe"] for j in chunk], dtype=torch.float32, device=dev)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                seqs, scores = model.beam_search(fp_t, ec_t, em_t, db_t, bos_id=bos_id, eos_id=eos_id, pad_id=pad_id, beam_size=beam_size)
            seqs_np = seqs.cpu().numpy()
            scores_np = scores.cpu().numpy()
            for bi, j in enumerate(chunk):
                mid = j["mid"]
                tgt_f = j["formula"]
                ex_set = existing_iks[mid]
                for ki in range(seqs_np.shape[1]):
                    toks = []
                    for tid in seqs_np[bi, ki, 1:]:
                        t = int(tid)
                        if t == eos_id or t == pad_id:
                            break
                        if 0 <= t < len(vocab):
                            toks.append(vocab[t])
                    raw_smi = "".join(toks)
                    if not raw_smi:
                        continue
                    can_smi, ik, form = _canon_ik14_bounded(raw_smi, te)
                    if not can_smi or not ik or ik in ex_set:
                        continue
                    sc = float(scores_np[bi, ki])
                    is_ef = bool(form == tgt_f)
                    prev = novel_by_mid[mid].get(ik)
                    if prev is None or (is_ef and not prev["exact_formula"]) or (is_ef == prev["exact_formula"] and sc > prev["dec_logp"]):
                        novel_by_mid[mid][ik] = {
                            "smiles": can_smi,
                            "canon_ik14": ik,
                            "formula": form or "",
                            "target_formula": tgt_f,
                            "exact_formula": is_ef,
                            "dec_logp": sc,
                        }
            n_jobs_done += len(chunk)
    finally:
        _release_torch(model)

    out: dict[str, list[dict[str, Any]]] = {}
    n_novel_total = 0
    for mid, d in novel_by_mid.items():
        # Prioritize exact-formula matches first, then highest decoder log-prob
        ranked = sorted(d.values(), key=lambda r: (1 if r["exact_formula"] else 0, r["dec_logp"]), reverse=True)[:max_novel_per_mol]
        if ranked:
            out[mid] = ranked
            n_novel_total += len(ranked)

    return out, {
        "status": "ok",
        "n_triggered": len(trigger_mids),
        "n_jobs_total": len(jobs),
        "n_jobs_done": n_jobs_done,
        "n_mols_with_novel": len(out),
        "n_novel_total": n_novel_total,
        "seconds": round(time.time() - t0, 2),
    }


def apply_class3_two_tier_injection(
    cur_list: Sequence[str],
    novel_entries: Sequence[Mapping[str, Any]],
    gl_scores: Mapping[str, float | None],
    fi_scores: Mapping[str, float | None],
    fp_scores: Mapping[str, float | None],
    lib_max: float = 0.0,
    is_extlib_b1: bool = False,
    has_ms2: bool = True,
    tier_a_max_k: int = 6,
    tier_b_cfg: Mapping[str, Any] | None = None,
) -> tuple[list[str], dict[str, Any]]:
    """Apply calibrated 2-Tier Class-3 injection on one molecule's top-25 prediction list.

    - Tier A (Ranks 2-25, ZERO Rank-1 risk): inserts up to `tier_a_max_k` rescored novel candidates
      into Ranks 2-25 ordered by combined live forward+FP z-score, NEVER demoting Rank 1.
    - Tier B (Ultra-Strict Class-3 Rank-1 Promotion, 0/464 false overrides on in-DB): promotes a
      novel exact-formula candidate to Rank 1 ONLY when non-library & existing DB Rank-1 is weak
      (gl <= 0.40 & fi <= 0.40, or empty pool) & novel candidate dominates GL + FI + 3-Fam FP!
    """
    L = list(cur_list)
    if not novel_entries or is_extlib_b1 or float(lib_max) >= 0.85:
        return L, {"tier_a_injected": 0, "tier_b_promoted": False}

    tb = dict(tier_b_cfg or {})
    r1_gl_max = float(tb.get("r1_glacier_max", 0.40))
    r1_fi_max = float(tb.get("r1_fiora_max", 0.40))
    dn_gl_min = float(tb.get("dn_glacier_min", 0.40))
    dn_fi_min = float(tb.get("dn_fiora_min", 0.40))
    dfwd_min = float(tb.get("delta_fwd_min", 0.20))
    dfp_min = float(tb.get("delta_fp_min", 1.50))
    tb_lib_guard = float(tb.get("lib_guard", 0.75))
    tb_req_ef = bool(tb.get("require_exact_formula", True))

    def _fval(d: Mapping[str, float | None], s: str) -> float:
        v = d.get(s)
        if v is None:
            return math.nan
        fv = float(v)
        return fv if math.isfinite(fv) else math.nan

    all_smis = list(dict.fromkeys(L[:25] + [str(e["smiles"]) for e in novel_entries]))
    z_gl = _av6._zscore_dict_group(all_smis, gl_scores)
    z_fi = _av6._zscore_dict_group(all_smis, fi_scores)
    z_fp = _av6._zscore_dict_group(all_smis, fp_scores)

    def _comb(s: str) -> float:
        parts = []
        for w, z in ((0.40, z_gl), (0.35, z_fi), (0.25, z_fp)):
            v = z.get(s, math.nan)
            if math.isfinite(v):
                parts.append((w, v))
        if not parts:
            return -1e9
        ws = sum(w for w, _ in parts)
        return sum(w * v for w, v in parts) / ws

    # Rank novel candidates by live rescored composite (exact-formula prioritized on ties)
    scored_novel = sorted(
        novel_entries,
        key=lambda e: (_comb(str(e["smiles"])), 1 if e.get("exact_formula") else 0, float(e.get("dec_logp", -1e9))),
        reverse=True,
    )[: max(1, int(tier_a_max_k))]
    novel_smis = [str(e["smiles"]) for e in scored_novel if str(e["smiles"]) not in set(L)]
    if not novel_smis:
        return L, {"tier_a_injected": 0, "tier_b_promoted": False}

    # Tier B check (strictly gated for 0/464 false overrides on in-DB!)
    promoted_smi: str | None = None
    if has_ms2 and float(lib_max) < tb_lib_guard and len(L) >= 1:
        lead = L[0]
        r1_gl = _fval(gl_scores, lead)
        r1_fi = _fval(fi_scores, lead)
        r1_fp = z_fp.get(lead, math.nan)
        r1_is_weak = (math.isfinite(r1_gl) and math.isfinite(r1_fi) and r1_gl <= r1_gl_max and r1_fi <= r1_fi_max)
        if r1_is_weak:
            for e in scored_novel:
                s = str(e["smiles"])
                if s not in novel_smis:
                    continue
                if tb_req_ef and not bool(e.get("exact_formula", False)):
                    continue
                dn_gl = _fval(gl_scores, s)
                dn_fi = _fval(fi_scores, s)
                dn_fp = z_fp.get(s, math.nan)
                if not (math.isfinite(dn_gl) and math.isfinite(dn_fi) and math.isfinite(dn_fp) and math.isfinite(r1_fp)):
                    continue
                dfwd = 0.5 * (dn_gl + dn_fi) - 0.5 * (r1_gl + r1_fi)
                dfp = dn_fp - r1_fp
                if dn_gl >= dn_gl_min and dn_fi >= dn_fi_min and dfwd >= dfwd_min and dfp >= dfp_min:
                    promoted_smi = s
                    break

    if not L:
        new_L = novel_smis[:25]
        return new_L, {"tier_a_injected": len(new_L), "tier_b_promoted": True, "promoted_smi": new_L[0]}

    if promoted_smi is not None:
        rest_pool = [L[0]] + L[1:25] + [s for s in novel_smis if s != promoted_smi]
        # Keep top-24 of rest_pool ordered cleanly (existing ranks + novel by live composite)
        rest_keep = [L[0]] + sorted([s for s in rest_pool[1:]], key=_comb, reverse=True)[:23]
        new_L = [promoted_smi] + rest_keep
        return new_L[:25], {"tier_a_injected": len(novel_smis), "tier_b_promoted": True, "promoted_smi": promoted_smi}

    # Tier A only (ZERO Rank-1 risk!): keep L[0] strictly locked, merge novel into Ranks 2-25!
    rest_existing = L[1:25]
    merged_rest = sorted(list(dict.fromkeys(rest_existing + novel_smis)), key=_comb, reverse=True)[:24]
    n_in = sum(1 for s in merged_rest if s in set(novel_smis))
    return [L[0]] + merged_rest, {"tier_a_injected": int(n_in), "tier_b_promoted": False}
