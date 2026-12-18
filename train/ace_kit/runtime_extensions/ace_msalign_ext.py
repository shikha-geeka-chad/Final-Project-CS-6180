#!/usr/bin/env python3
"""Standalone Kaggle-Ready Inference & Model Module for 5-Fold All-Polarity Ace-MSAlign+.

Implements Team Ace's all-polarity Candidate-InfoNCE cross-modal alignment architecture:
  - View 1 (`v1_dreams_lm`): Frozen DreaMS_embedding (1024) + AllPolMeta <-> MolDeBERTa (768) + ChemBERTa (384) + RDKit2D (48)  [ZERO-FP]
  - View 2 (`v2_dreams_fp`): Frozen DreaMS_embedding (1024) + AllPolMeta <-> FP10226 (10226->256) + RDKit2D (48)
  - View 3 (`v3_bins_lm`):   FragNL-Bins (5000 frag + 2000 NL -> 256) + AllPolMeta <-> MolDeBERTa + ChemBERTa + RDKit2D          [ZERO-FP, ZERO-DreaMS]
  - View 4 (`v4_allpol_hyb`): Molecule-level [mean DreaMS_emb, DreaMS-10226_q, Spec2FPv2_q, pol/adduct flags] <-> [MolDeBERTa, ChemBERTa, RDKit2D, FP10226]

Permanent T4 FP16 Safety:
  - All LayerNorms, sinusoidal/mass encoders, cosine normalization, and temperature scaling execute
    in FP32 inside `torch.amp.autocast(enabled=False)` so T4 FP16 never produces NaN/Inf.
  - Checkpoints store FP16 linear weights + FP32 LayerNorm / `log_temperature` (`weights_only=True`).
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_ADDUCTS = 47
N_FRAG_BINS = 5000     # 0.2 Da bins over [0, 1000) Da
FRAG_MAX_MZ = 1000.0
FRAG_BIN_W = 0.2
N_NL_BINS = 2000       # 0.25 Da neutral-loss bins over [0, 500) Da
NL_MAX_DA = 500.0
NL_BIN_W = 0.25
N_TOTAL_BINS = N_FRAG_BINS + N_NL_BINS  # 7000
D_RDKIT2D = 48
# Pure isomer-discriminating RDKit2D indices (DROPS mass, mass_defect, heavy_atoms, C/N/O/S/P counts!)
ISOMER_RD2D_IDX = tuple(list(range(3, 25)) + list(range(30, 48)))  # 40 pure isomer features
D_ISOMER_RD2D = len(ISOMER_RD2D_IDX)  # 40
D_FP10226 = 10226

SMARTS_PATTERNS = (
    "[CX3](=O)[OX2H1]",
    "[CX3](=O)[OX2][#6]",
    "[CX3](=O)[NX3]",
    "[CX3]=[OX1]",
    "[OX2H]",
    "[OX2H][cX3]:[c]",
    "[OD2]([#6])[#6]",
    "[NX3;H2,H1;!$(NC=O)]",
    "[NX3;H0;!$(NC=O);!$([N+](=O)[O-])]",
    "[$([NX3](=O)=O),$([NX3+](=O)[O-])]",
    "[SX4](=O)(=O)",
    "[PX4](=O)",
    "[#7;a]",
    "[#8;a]",
    "[#16;a]",
    "[F,Cl,Br,I]",
    "[CX2]#[NX1]",
    "[CX3]=[CX3]",
)

ADDUCT_TO_ID: dict[str, int] = {
    "<UNK>": 0, "[M+H]+": 1, "[M-H]-": 2, "[M+NH4]+": 3, "[M+Na]+": 4, "[M+K]+": 5,
    "[M-H2O+H]+": 6, "[M-2H2O+H]+": 7, "[M+CH2O2-H]-": 8, "[M+Cl]-": 9, "[M-H2O-H]-": 10,
    "[2M+Na]+": 11, "[2M+H]+": 12, "[2M-H]-": 13, "[M]+": 14, "[M+C2H4O2-H]-": 15,
    "[M+2H]2+": 16, "[2M+Na-2H]-": 17, "[2M+CH2O2-H]-": 18, "[M-H2O]+": 19, "[M-2H]-": 20,
    "[2M+NH4]+": 21, "[M]-": 22, "[2M+C2H4O2-H]-": 23, "[M+C2H4N]+": 24, "[M+3H]3+": 25,
    "[M+2Na-H]+": 26, "[2M+K]+": 27, "[M+Ca]2+": 28, "[M+CH5O]+": 29, "[M-H2N]+": 30,
    "[M-CH3]-": 31, "[M-2H]2-": 32, "[2M+Ca]2+": 33, "[M+K-2H]-": 34, "[M+Br]-": 35,
    "[M+C2F3O2]-": 36, "[M+C2H3NNa]+": 37, "[M+Na-2H]-": 38, "[M+H-O3S]+": 39,
    "[M-H5O3]+": 40, "[2M-HO]+": 41, "[3M+Na]+": 42, "[2M-H3O2]+": 43, "[M+Ca-H]+": 44,
    "[3M-H]-": 45, "[M+Li]+": 46,
}

ADDUCT_ALIASES: dict[str, str] = {
    "M+H": "[M+H]+", "[M+H]": "[M+H]+", "[M+H]1+": "[M+H]+", "M+H+": "[M+H]+",
    "M-H": "[M-H]-", "[M-H]": "[M-H]-", "[M-H]1-": "[M-H]-", "M-H-": "[M-H]-",
    "M+NH4": "[M+NH4]+", "[M+NH4]1+": "[M+NH4]+", "[M+H4N]+": "[M+NH4]+",
    "M+Na": "[M+Na]+", "[M+Na]1+": "[M+Na]+", "M+K": "[M+K]+", "[M+K]1+": "[M+K]+",
    "M+Cl": "[M+Cl]-", "[M+Cl]1-": "[M+Cl]-", "M+Br": "[M+Br]-", "[M+Br]1-": "[M+Br]-",
    "M+Li": "[M+Li]+", "[M+Li]1+": "[M+Li]+",
    "[M+H-H2O]+": "[M-H2O+H]+", "M+H-H2O": "[M-H2O+H]+", "M-H2O+H": "[M-H2O+H]+",
    "[M+H-2H2O]+": "[M-2H2O+H]+", "M+H-2H2O": "[M-2H2O+H]+", "[M-H4O2+H]+": "[M-2H2O+H]+",
    "[M-H-H2O]-": "[M-H2O-H]-", "M-H-H2O": "[M-H2O-H]-",
    "[M+FA-H]-": "[M+CH2O2-H]-", "M+FA-H": "[M+CH2O2-H]-", "[M+HCOO]-": "[M+CH2O2-H]-",
    "M+HCOO": "[M+CH2O2-H]-", "[M+HCOOH-H]-": "[M+CH2O2-H]-", "[M+CHO2]-": "[M+CH2O2-H]-",
    "[M+Hac-H]-": "[M+C2H4O2-H]-", "[M+HAc-H]-": "[M+C2H4O2-H]-", "[M+Ac-H]-": "[M+C2H4O2-H]-",
    "[M+CH3COO]-": "[M+C2H4O2-H]-", "[M+CH3COOH-H]-": "[M+C2H4O2-H]-", "[M+C2H3O2]-": "[M+C2H4O2-H]-",
    "[M+ACN+H]+": "[M+C2H4N]+", "[M+CH3CN+H]+": "[M+C2H4N]+",
    "[M+ACN+Na]+": "[M+C2H3NNa]+", "[M+CH3CN+Na]+": "[M+C2H3NNa]+",
    "[M+CH3OH+H]+": "[M+CH5O]+", "[M+MeOH+H]+": "[M+CH5O]+",
    "[M-NH3+H]+": "[M-H2N]+", "[M+H-NH3]+": "[M-H2N]+",
    "[2M+FA-H]-": "[2M+CH2O2-H]-", "[2M+HCOO]-": "[2M+CH2O2-H]-",
    "[2M+Hac-H]-": "[2M+C2H4O2-H]-", "[2M+HAc-H]-": "[2M+C2H4O2-H]-",
}


def adduct_to_id(adduct: object) -> int:
    if not isinstance(adduct, str):
        return 0
    s = adduct.strip().replace(" ", "")
    s = ADDUCT_ALIASES.get(s, s)
    return ADDUCT_TO_ID.get(s, 0)


def _amp_dev(x: torch.Tensor) -> str:
    return x.device.type if x.device.type in ("cuda", "cpu") else "cpu"


# ==============================================================================
# FP16-Safe Neural Building Blocks
# ==============================================================================
class SafeLayerNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=_amp_dev(x), enabled=False):
            y = F.layer_norm(x.float(), (self.dim,), self.weight.float(), self.bias.float(), self.eps)
        return y.to(x.dtype)


class ResMLPBlock(nn.Module):
    def __init__(self, d: int, dropout: float = 0.25) -> None:
        super().__init__()
        self.ln1 = SafeLayerNorm(d)
        self.fc1 = nn.Linear(d, d)
        self.ln2 = SafeLayerNorm(d)
        self.fc2 = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(F.gelu(self.fc1(self.ln1(x))))
        h = self.drop(self.fc2(self.ln2(h)))
        return x + h


class ResMLP(nn.Module):
    def __init__(self, d_in: int, d_hidden: int, d_out: int, n_blocks: int = 1, dropout: float = 0.25) -> None:
        super().__init__()
        self.in_proj = nn.Linear(d_in, d_hidden)
        self.in_ln = SafeLayerNorm(d_hidden)
        self.in_drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([ResMLPBlock(d_hidden, dropout) for _ in range(n_blocks)])
        self.out_ln = SafeLayerNorm(d_hidden)
        self.out_proj = nn.Linear(d_hidden, d_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_drop(F.gelu(self.in_ln(self.in_proj(x))))
        for blk in self.blocks:
            h = blk(h)
        return self.out_proj(self.out_ln(h))


class AllPolarityMetaEncoder(nn.Module):
    """Encodes adduct (47 classes), polarity (0=neg, 1=pos), sinusoidal CE + merged flag.

    Intentionally EXCLUDES precursor_mz / mass_defect so the model CANNOT take a
    formula/mass shortcut and must align fragmentation patterns to 2D isomer structure!
    """

    def __init__(self, n_adducts: int = N_ADDUCTS, d_out: int = 80) -> None:
        super().__init__()
        self.adduct_emb = nn.Embedding(n_adducts, 32)
        self.pol_emb = nn.Embedding(3, 16)
        self.ce_merged_emb = nn.Embedding(2, 8)
        self.ce_missing = nn.Parameter(torch.zeros(24))
        nn.init.normal_(self.ce_missing, std=0.02)
        pos = torch.arange(0, 24, 2, dtype=torch.float32)
        self.register_buffer("ce_freqs", 10_000.0 ** (pos / 24.0), persistent=False)
        self.out_ln = SafeLayerNorm(32 + 16 + 8 + 24)
        assert 32 + 16 + 8 + 24 == d_out
        self.d_out = d_out

    def forward(
        self,
        adduct_id: torch.Tensor,
        polarity: torch.Tensor,
        ce_ev: torch.Tensor,
        ce_is_merged: torch.Tensor,
        prec_mz: torch.Tensor | None = None,
    ) -> torch.Tensor:
        ad = adduct_id.long().clamp(0, self.adduct_emb.num_embeddings - 1)
        # polarity convention matching packed_spectra: 0 = negative, 1 = positive (2 = unknown)
        pol_idx = polarity.long().clamp(0, 2)
        cem = ce_is_merged.long().clamp(0, 1)
        e_ad = self.adduct_emb(ad)
        e_pol = self.pol_emb(pol_idx)
        e_cem = self.ce_merged_emb(cem)

        with torch.amp.autocast(device_type=_amp_dev(ce_ev), enabled=False):
            cef = ce_ev.float()
            miss = (~torch.isfinite(cef)) | (cef < 0.0)
            ang = cef.nan_to_num(0.0).clamp(0.0, 300.0).unsqueeze(-1) / 100.0 / self.ce_freqs.float()
            ce_sin = torch.stack((ang.sin(), ang.cos()), dim=-1).flatten(-2)
            e_ce = torch.where(miss.unsqueeze(-1), self.ce_missing.float(), ce_sin)

        return self.out_ln(torch.cat([e_ad, e_pol, e_cem, e_ce.to(e_ad.dtype)], dim=-1))


def compute_frag_nl_bins_gpu(
    peak_mz: torch.Tensor,
    peak_int: torch.Tensor,
    prec_mz: torch.Tensor,
) -> torch.Tensor:
    """Compute exact (N, 7000) log-scaled fragment (0.2 Da) + neutral-loss (0.25 Da) histogram on GPU."""
    bs = peak_mz.shape[0]
    dev = peak_mz.device
    with torch.amp.autocast(device_type=_amp_dev(peak_mz), enabled=False):
        mz = peak_mz.float()
        it = peak_int.float().clamp(min=0.0)
        pm = prec_mz.float().unsqueeze(-1)

        # Fragment bins [0, 1000) @ 0.2 Da -> 5000 bins
        frag = torch.zeros((bs, N_FRAG_BINS), dtype=torch.float32, device=dev)
        valid_f = (mz > 0.0) & (mz < FRAG_MAX_MZ) & (it > 0.0)
        f_idx = torch.floor(mz / FRAG_BIN_W).long().clamp(0, N_FRAG_BINS - 1)
        frag.scatter_add_(1, f_idx, torch.where(valid_f, it, torch.zeros_like(it)))
        f_max = frag.amax(dim=1, keepdim=True).clamp(min=1e-12)
        frag = torch.log10(frag / f_max * 999.0 + 1.0) / 3.0

        # Neutral-loss bins [0, 500) @ 0.25 Da -> 2000 bins
        nl_da = pm - mz
        nl = torch.zeros((bs, N_NL_BINS), dtype=torch.float32, device=dev)
        valid_n = (mz > 0.0) & (nl_da >= 0.0) & (nl_da < NL_MAX_DA) & (it > 0.0)
        n_idx = torch.floor(nl_da / NL_BIN_W).long().clamp(0, N_NL_BINS - 1)
        nl.scatter_add_(1, n_idx, torch.where(valid_n, it, torch.zeros_like(it)))
        n_max = nl.amax(dim=1, keepdim=True).clamp(min=1e-12)
        nl = torch.log10(nl / n_max * 999.0 + 1.0) / 3.0
        return torch.cat([frag, nl], dim=-1)


def unpack_fp10226_gpu(packed: torch.Tensor) -> torch.Tensor:
    """Unpack (..., 1279) uint8 big-endian bytes into (..., 10226) float32 bits."""
    shifts = torch.arange(7, -1, -1, device=packed.device, dtype=torch.uint8)
    bits = (packed.unsqueeze(-1) >> shifts) & 1
    return bits.reshape(*packed.shape[:-1], -1)[..., :D_FP10226].float()


# ==============================================================================
# Ace-MSAlign+ Per-Spectrum & Molecule-Level View Architectures
# ==============================================================================
class AceMSAlignSpecView(nn.Module):
    """Per-spectrum Candidate-InfoNCE cross-modal alignment view (v1_dreams_lm, v2_dreams_fp, v3_bins_lm)."""

    def __init__(
        self,
        view_name: str,
        spec_kind: str,       # "dreams" | "bins"
        mol_kind: str,        # "lm_2d" | "fp_2d"
        d_shared: int = 512,
        d_hidden: int = 768,
        d_proj: int = 256,
        n_blocks_ms: int = 1,
        n_blocks_mol: int = 1,
        dropout: float = 0.25,
        temp_init: float = 0.05,
    ) -> None:
        super().__init__()
        self.view_name = view_name
        self.spec_kind = spec_kind
        self.mol_kind = mol_kind
        self.config = {
            "view_name": view_name, "spec_kind": spec_kind, "mol_kind": mol_kind,
            "d_shared": d_shared, "d_hidden": d_hidden, "d_proj": d_proj,
            "n_blocks_ms": n_blocks_ms, "n_blocks_mol": n_blocks_mol,
            "dropout": dropout, "temp_init": temp_init,
        }

        self.meta_enc = AllPolarityMetaEncoder(N_ADDUCTS, d_out=80)
        if spec_kind == "dreams":
            self.ms_pre = nn.Sequential(nn.Linear(1024, d_shared), SafeLayerNorm(d_shared), nn.GELU())
            ms_post_in = d_shared + 80
        elif spec_kind == "bins":
            self.ms_pre = nn.Sequential(nn.Linear(N_TOTAL_BINS, d_proj), SafeLayerNorm(d_proj), nn.GELU(), nn.Dropout(dropout))
            ms_post_in = d_proj + 80
        else:
            raise ValueError(f"Unknown spec_kind={spec_kind}")

        self.ms_post = ResMLP(ms_post_in, d_hidden, d_shared, n_blocks=n_blocks_ms, dropout=dropout)

        if mol_kind == "lm_2d":
            self.fp_proj = None
            mol_in = 768 + 384 + D_ISOMER_RD2D  # MolDeBERTa + ChemBERTa + 40 isomer RDKit2D = 1192
        elif mol_kind == "fp_2d":
            self.fp_proj = nn.Sequential(nn.Linear(D_FP10226, d_proj), SafeLayerNorm(d_proj), nn.GELU(), nn.Dropout(dropout))
            mol_in = d_proj + D_ISOMER_RD2D
        else:
            raise ValueError(f"Unknown mol_kind={mol_kind}")

        self.mol_mlp = ResMLP(mol_in, d_hidden, d_shared, n_blocks=n_blocks_mol, dropout=dropout)
        self.register_buffer("isomer_idx", torch.tensor(ISOMER_RD2D_IDX, dtype=torch.long), persistent=False)
        self.log_temperature = nn.Parameter(torch.tensor(float(temp_init), dtype=torch.float32).log())

    def encode_spectrum(
        self,
        spec_feat: torch.Tensor,
        adduct_id: torch.Tensor,
        polarity: torch.Tensor,
        ce_ev: torch.Tensor,
        ce_is_merged: torch.Tensor,
        prec_mz: torch.Tensor,
    ) -> torch.Tensor:
        h = self.ms_pre(spec_feat)
        m = self.meta_enc(adduct_id, polarity, ce_ev, ce_is_merged, prec_mz)
        z = self.ms_post(torch.cat([h, m], dim=-1))
        with torch.amp.autocast(device_type=_amp_dev(z), enabled=False):
            return F.normalize(z.float(), dim=-1)

    def encode_molecule(
        self,
        mdb: torch.Tensor | None,
        chb: torch.Tensor | None,
        rd2d: torch.Tensor,
        fp_bits: torch.Tensor | None = None,
    ) -> torch.Tensor:
        rd = rd2d[..., self.isomer_idx] if rd2d.shape[-1] == D_RDKIT2D else rd2d
        if self.mol_kind == "lm_2d":
            x = torch.cat([mdb, chb, rd], dim=-1)
        else:
            x = torch.cat([self.fp_proj(fp_bits), rd], dim=-1)
        z = self.mol_mlp(x)
        with torch.amp.autocast(device_type=_amp_dev(z), enabled=False):
            return F.normalize(z.float(), dim=-1)

    def score_pairs(self, z_spec: torch.Tensor, z_mol: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=_amp_dev(z_spec), enabled=False):
            temp = self.log_temperature.float().exp().clamp(0.005, 1.0)
            return torch.einsum("bd,bkd->bk", z_spec.float(), z_mol.float()) / temp


class AceMSAlignHybridMolView(nn.Module):
    """Molecule-level All-Polarity Hybrid View (v4_allpol_hyb).

    Fuses mean DreaMS_emb (1024) + PosNeg DreaMS-10226_q (512) + PosNeg Spec2FPv2_q (512) + pol/adduct flags (48)
    against MolDeBERTa (768) + ChemBERTa (384) + RDKit2D (48) + FP10226 (10226->256).
    Uses strong modality dropout + Gaussian noise on q_dreams/q_s2f during training to prevent overfit!
    """

    def __init__(
        self,
        d_shared: int = 512,
        d_hidden: int = 768,
        d_proj: int = 256,
        n_blocks_ms: int = 1,
        n_blocks_mol: int = 1,
        dropout: float = 0.30,
        mod_drop: float = 0.45,
        mod_noise: float = 0.12,
        temp_init: float = 0.05,
    ) -> None:
        super().__init__()
        self.view_name = "v4_allpol_hyb"
        self.mod_drop = mod_drop
        self.mod_noise = mod_noise
        self.config = {
            "view_name": "v4_allpol_hyb", "d_shared": d_shared, "d_hidden": d_hidden,
            "d_proj": d_proj, "n_blocks_ms": n_blocks_ms, "n_blocks_mol": n_blocks_mol,
            "dropout": dropout, "mod_drop": mod_drop, "mod_noise": mod_noise, "temp_init": temp_init,
        }
        self.ln_dr = SafeLayerNorm(1024)
        self.ln_qd = SafeLayerNorm(512)
        self.ln_qs = SafeLayerNorm(512)
        self.ms_mlp = ResMLP(1024 + 512 + 512 + 14, d_hidden, d_shared, n_blocks=n_blocks_ms, dropout=dropout)
        self.fp_proj = nn.Sequential(nn.Linear(D_FP10226, d_proj), SafeLayerNorm(d_proj), nn.GELU(), nn.Dropout(dropout))
        self.mol_mlp = ResMLP(768 + 384 + D_ISOMER_RD2D + d_proj, d_hidden, d_shared, n_blocks=n_blocks_mol, dropout=dropout)
        self.register_buffer("isomer_idx", torch.tensor(ISOMER_RD2D_IDX, dtype=torch.long), persistent=False)
        self.log_temperature = nn.Parameter(torch.tensor(float(temp_init), dtype=torch.float32).log())

    def encode_molecule_spectra(
        self,
        mean_dreams: torch.Tensor,
        q_dreams: torch.Tensor,
        q_s2f: torch.Tensor,
        pol_flags: torch.Tensor,
    ) -> torch.Tensor:
        dr = self.ln_dr(mean_dreams)
        qd = self.ln_qd(q_dreams)
        qs = self.ln_qs(q_s2f)
        if self.training:
            bs = dr.shape[0]
            dev = dr.device
            if self.mod_noise > 0:
                qd = qd + torch.randn_like(qd) * self.mod_noise
                qs = qs + torch.randn_like(qs) * self.mod_noise
            if self.mod_drop > 0:
                # Independent modality dropout on q_dreams and q_s2f (so model must also rely on DreaMS_emb!)
                md1 = (torch.rand((bs, 1), device=dev) > self.mod_drop).to(qd.dtype)
                md2 = (torch.rand((bs, 1), device=dev) > self.mod_drop).to(qs.dtype)
                qd = qd * md1
                qs = qs * md2
        z = self.ms_mlp(torch.cat([dr, qd, qs, pol_flags.to(dr.dtype)], dim=-1))
        with torch.amp.autocast(device_type=_amp_dev(z), enabled=False):
            return F.normalize(z.float(), dim=-1)

    def encode_candidate(
        self,
        mdb: torch.Tensor,
        chb: torch.Tensor,
        rd2d: torch.Tensor,
        fp_bits: torch.Tensor,
    ) -> torch.Tensor:
        rd = rd2d[..., self.isomer_idx] if rd2d.shape[-1] == D_RDKIT2D else rd2d
        x = torch.cat([mdb, chb, rd, self.fp_proj(fp_bits)], dim=-1)
        z = self.mol_mlp(x)
        with torch.amp.autocast(device_type=_amp_dev(z), enabled=False):
            return F.normalize(z.float(), dim=-1)

    def score_pairs(self, z_spec: torch.Tensor, z_mol: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=_amp_dev(z_spec), enabled=False):
            temp = self.log_temperature.float().exp().clamp(0.005, 1.0)
            return torch.einsum("bd,bkd->bk", z_spec.float(), z_mol.float()) / temp


# ==============================================================================
# FP16 Checkpoint Serialization & Verification
# ==============================================================================
def state_dict_to_safe_fp16(model: nn.Module) -> dict[str, torch.Tensor]:
    """Convert weights to FP16 while preserving FP32 on LayerNorms, log_temperature, and missing embeddings."""
    sd: dict[str, torch.Tensor] = {}
    for k, v in model.state_dict().items():
        t = v.detach().cpu()
        if t.is_floating_point():
            keep_fp32 = ("ln" in k.lower()) or ("norm" in k.lower()) or ("temperature" in k.lower()) or ("missing" in k.lower())
            sd[k] = t.float() if keep_fp32 else t.half()
        else:
            sd[k] = t
    return sd


def save_fold_bundle_fp16(
    out_path: str | Path,
    fold: int,
    views: dict[str, nn.Module],
    rd2d_mean: np.ndarray,
    rd2d_std: np.ndarray,
    view_weights: dict[str, float],
    meta: dict[str, Any],
) -> dict[str, Any]:
    """Save all 4 views of a fold into one compact verified FP16 checkpoint."""
    payload = {
        "format": "ace_msalign_plus_v1",
        "fold": int(fold),
        "view_configs": {k: m.config for k, m in views.items()},
        "view_weights": {k: float(v) for k, v in view_weights.items()},
        "rd2d_mean": torch.from_numpy(np.asarray(rd2d_mean, dtype=np.float32)),
        "rd2d_std": torch.from_numpy(np.asarray(rd2d_std, dtype=np.float32)),
        "state_dicts": {k: state_dict_to_safe_fp16(m) for k, m in views.items()},
        "meta": meta,
    }
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, str(out_p))

    # Immediate strict verification (weights_only=True, 0 NaN/Inf!)
    ck = torch.load(str(out_p), map_location="cpu", weights_only=True)
    n_nan = 0
    n_inf = 0
    n_params = 0
    for vn, sd in ck["state_dicts"].items():
        for k, t in sd.items():
            if t.is_floating_point():
                n_nan += int(torch.isnan(t).sum().item())
                n_inf += int(torch.isinf(t).sum().item())
            n_params += int(t.numel())
    assert n_nan == 0 and n_inf == 0, f"Corrupt FP16 checkpoint {out_p}: nan={n_nan} inf={n_inf}"
    sz_mb = out_p.stat().st_size / (1024.0 * 1024.0)
    return {"path": str(out_p), "size_mb": round(sz_mb, 2), "n_params": n_params, "nan": n_nan, "inf": n_inf}


def load_fold_bundle(ckpt_path: str | Path, device: str | torch.device) -> tuple[dict[str, nn.Module], dict[str, Any]]:
    """Load verified Ace-MSAlign+ fold bundle (`weights_only=True`, `strict=True`)."""
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    dev = torch.device(device)
    views: dict[str, nn.Module] = {}
    for vn, cfg in ck["view_configs"].items():
        if vn == "v4_allpol_hyb":
            m: nn.Module = AceMSAlignHybridMolView(
                d_shared=int(cfg["d_shared"]),
                d_hidden=int(cfg["d_hidden"]),
                d_proj=int(cfg["d_proj"]),
                n_blocks_ms=int(cfg["n_blocks_ms"]),
                n_blocks_mol=int(cfg["n_blocks_mol"]),
                dropout=float(cfg["dropout"]),
                mod_drop=0.0,
                mod_noise=0.0,
                temp_init=float(cfg["temp_init"]),
            )
        else:
            m = AceMSAlignSpecView(
                view_name=vn,
                spec_kind=str(cfg["spec_kind"]),
                mol_kind=str(cfg["mol_kind"]),
                d_shared=int(cfg["d_shared"]),
                d_hidden=int(cfg["d_hidden"]),
                d_proj=int(cfg["d_proj"]),
                n_blocks_ms=int(cfg["n_blocks_ms"]),
                n_blocks_mol=int(cfg["n_blocks_mol"]),
                dropout=float(cfg["dropout"]),
                temp_init=float(cfg["temp_init"]),
            )
        sd_fp32 = {k: (v.float() if v.is_floating_point() else v) for k, v in ck["state_dicts"][vn].items()}
        m.load_state_dict(sd_fp32, strict=True)
        m.eval().to(dev)
        views[vn] = m
    info = {
        "fold": int(ck["fold"]),
        "view_weights": dict(ck["view_weights"]),
        "rd2d_mean": ck["rd2d_mean"].numpy(),
        "rd2d_std": ck["rd2d_std"].numpy(),
        "meta": ck.get("meta", {}),
    }
    return views, info


def compute_rdkit2d_smiles(smiles_list: Sequence[str], mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Compute standardized 48-d RDKit2D descriptors on CPU for Kaggle inference."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, GraphDescriptors, QED, rdMolDescriptors

    RDLogger.DisableLog("rdApp.*")
    smarts_mols = [Chem.MolFromSmarts(p) for p in SMARTS_PATTERNS]
    out = np.zeros((len(smiles_list), D_RDKIT2D), dtype=np.float32)
    for i, smi in enumerate(smiles_list):
        m = Chem.MolFromSmiles(smi) if smi else None
        if m is None:
            continue
        try:
            em = float(Descriptors.ExactMolWt(m))
            ha = float(m.GetNumHeavyAtoms())
            out[i, 0] = math.log1p(max(0.0, em))
            out[i, 1] = em - round(em)
            out[i, 2] = ha / 50.0
            out[i, 3] = float(Descriptors.MolLogP(m))
            out[i, 4] = float(Descriptors.TPSA(m)) / 100.0
            out[i, 5] = float(rdMolDescriptors.CalcNumHBD(m))
            out[i, 6] = float(rdMolDescriptors.CalcNumHBA(m))
            out[i, 7] = float(rdMolDescriptors.CalcNumRotatableBonds(m))
            out[i, 8] = float(rdMolDescriptors.CalcFractionCSP3(m))
            out[i, 9] = float(rdMolDescriptors.CalcNumRings(m))
            out[i, 10] = float(rdMolDescriptors.CalcNumAromaticRings(m))
            out[i, 11] = float(rdMolDescriptors.CalcNumAliphaticRings(m))
            out[i, 12] = float(rdMolDescriptors.CalcNumSaturatedRings(m))
            out[i, 13] = float(rdMolDescriptors.CalcNumHeterocycles(m))
            out[i, 14] = float(rdMolDescriptors.CalcNumAromaticHeterocycles(m))
            out[i, 15] = float(rdMolDescriptors.CalcNumBridgeheadAtoms(m))
            out[i, 16] = float(rdMolDescriptors.CalcNumSpiroAtoms(m))
            out[i, 17] = float(rdMolDescriptors.CalcLabuteASA(m)) / 100.0
            out[i, 18] = float(QED.qed(m))
            out[i, 19] = math.log1p(max(0.0, float(GraphDescriptors.BertzCT(m))))
            out[i, 20] = float(GraphDescriptors.HallKierAlpha(m))
            out[i, 21] = float(GraphDescriptors.Kappa1(m)) / 20.0
            out[i, 22] = float(GraphDescriptors.Kappa2(m)) / 20.0
            out[i, 23] = float(GraphDescriptors.Chi0v(m)) / 20.0
            out[i, 24] = float(GraphDescriptors.Chi1v(m)) / 20.0
            el: dict[int, int] = defaultdict(int)
            for a in m.GetAtoms():
                el[a.GetAtomicNum()] += 1
            out[i, 25] = el[6] / 30.0
            out[i, 26] = el[7] / 10.0
            out[i, 27] = el[8] / 10.0
            out[i, 28] = el[16] / 5.0
            out[i, 29] = el[15] / 5.0
            for j, pat in enumerate(smarts_mols):
                if pat is not None:
                    out[i, 30 + j] = float(min(10, len(m.GetSubstructMatches(pat))))
        except Exception:
            pass
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip((out - mean.reshape(1, -1)) / np.maximum(std.reshape(1, -1), 1e-4), -10.0, 10.0).astype(np.float32)


def make_mol_pol_flags(
    polarities: Sequence[int],
    adduct_ids: Sequence[int],
    prec_mzs: Sequence[float] | None = None,
) -> np.ndarray:
    """Build 14-d molecule-level polarity/adduct presence vector (ZERO mass shortcut!)."""
    arr = np.zeros(14, dtype=np.float32)
    n = max(1, len(polarities))
    pols = np.asarray(polarities, dtype=np.int32)
    ads = np.asarray(adduct_ids, dtype=np.int32)
    arr[0] = float((pols == 1).any())
    arr[1] = float((pols == 0).any())
    arr[2] = float((pols == 1).mean())
    arr[3] = float((pols == 0).mean())
    arr[4] = math.log1p(n) / 3.0
    for j, aid in enumerate((1, 2, 3, 4, 5, 6, 8, 9, 10)):
        arr[5 + j] = float((ads == aid).any())
    return arr


@torch.inference_mode()
def score_bundle_on_precomputed(
    views: dict[str, nn.Module],
    view_weights: dict[str, float],
    spec_dreams: np.ndarray,      # (Ns, 1024)
    spec_peak_mz: np.ndarray,     # (Ns, 64)
    spec_peak_int: np.ndarray,    # (Ns, 64)
    spec_adduct_id: np.ndarray,   # (Ns,)
    spec_polarity: np.ndarray,    # (Ns,)
    spec_ce_ev: np.ndarray,       # (Ns,)
    spec_ce_merged: np.ndarray,   # (Ns,)
    spec_prec_mz: np.ndarray,     # (Ns,)
    mol_spec_slices: list[list[int]],  # len Nm
    mol_q_dreams: np.ndarray | None,   # (Nm, 512)
    mol_q_s2f: np.ndarray | None,      # (Nm, 512)
    cand_mdb: np.ndarray,         # (Nc, 768)
    cand_chb: np.ndarray,         # (Nc, 384)
    cand_rd2d: np.ndarray,        # (Nc, 48)
    cand_fp_packed: np.ndarray,   # (Nc, 1279) uint8
    mol_cand_indices: list[np.ndarray],  # len Nm, each array of cand row indices
    device: torch.device,
    use_fp16_autocast: bool = True,
) -> dict[str, list[np.ndarray]]:
    """Fast batched inference returning per-view and fused candidate scores for each molecule."""
    amp_dtype = torch.float16 if (use_fp16_autocast and device.type == "cuda") else torch.float32
    use_amp = use_fp16_autocast and device.type == "cuda"

    n_spec = len(spec_dreams)
    n_cand = len(cand_mdb)
    n_mol = len(mol_spec_slices)

    # 1. Encode all candidates for each view once
    cand_z: dict[str, np.ndarray] = {}
    bs_c = 1024
    for vn, m in views.items():
        zs = []
        for s in range(0, n_cand, bs_c):
            e = min(n_cand, s + bs_c)
            rd = torch.from_numpy(cand_rd2d[s:e]).to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                if vn == "v4_allpol_hyb":
                    mdb = torch.from_numpy(cand_mdb[s:e].astype(np.float32)).to(device, non_blocking=True)
                    chb = torch.from_numpy(cand_chb[s:e].astype(np.float32)).to(device, non_blocking=True)
                    fp = unpack_fp10226_gpu(torch.from_numpy(cand_fp_packed[s:e]).to(device, non_blocking=True))
                    z = m.encode_candidate(mdb, chb, rd, fp)
                elif m.mol_kind == "lm_2d":
                    mdb = torch.from_numpy(cand_mdb[s:e].astype(np.float32)).to(device, non_blocking=True)
                    chb = torch.from_numpy(cand_chb[s:e].astype(np.float32)).to(device, non_blocking=True)
                    z = m.encode_molecule(mdb, chb, rd, None)
                else:
                    fp = unpack_fp10226_gpu(torch.from_numpy(cand_fp_packed[s:e]).to(device, non_blocking=True))
                    z = m.encode_molecule(None, None, rd, fp)
            zs.append(z.float().cpu().numpy())
        cand_z[vn] = np.concatenate(zs, axis=0)

    # 2. Encode all spectra for per-spectrum views
    spec_z: dict[str, np.ndarray] = {}
    temps: dict[str, float] = {}
    bs_s = 512
    for vn, m in views.items():
        temps[vn] = float(m.log_temperature.detach().float().exp().clamp(0.005, 1.0).cpu().item())
        if vn == "v4_allpol_hyb":
            continue
        zs = []
        for s in range(0, n_spec, bs_s):
            e = min(n_spec, s + bs_s)
            ad = torch.from_numpy(spec_adduct_id[s:e]).to(device, non_blocking=True)
            pol = torch.from_numpy(spec_polarity[s:e]).to(device, non_blocking=True)
            ce = torch.from_numpy(spec_ce_ev[s:e]).to(device, non_blocking=True)
            cem = torch.from_numpy(spec_ce_merged[s:e]).to(device, non_blocking=True)
            pm = torch.from_numpy(spec_prec_mz[s:e]).to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                if m.spec_kind == "dreams":
                    sf = torch.from_numpy(spec_dreams[s:e].astype(np.float32)).to(device, non_blocking=True)
                else:
                    mz_t = torch.from_numpy(spec_peak_mz[s:e].astype(np.float32)).to(device, non_blocking=True)
                    it_t = torch.from_numpy(spec_peak_int[s:e].astype(np.float32)).to(device, non_blocking=True)
                    sf = compute_frag_nl_bins_gpu(mz_t, it_t, pm)
                z = m.encode_spectrum(sf, ad, pol, ce, cem, pm)
            zs.append(z.float().cpu().numpy())
        spec_z[vn] = np.concatenate(zs, axis=0)

    # 3. Encode molecule-level v4_allpol_hyb
    mol_z_v4 = None
    if "v4_allpol_hyb" in views and mol_q_dreams is not None and mol_q_s2f is not None:
        mean_dr = np.zeros((n_mol, 1024), dtype=np.float32)
        pflags = np.zeros((n_mol, 14), dtype=np.float32)
        for mi, sidxs in enumerate(mol_spec_slices):
            if sidxs:
                mean_dr[mi] = spec_dreams[sidxs].astype(np.float32).mean(axis=0)
                pflags[mi] = make_mol_pol_flags(spec_polarity[sidxs], spec_adduct_id[sidxs], spec_prec_mz[sidxs])
        zs = []
        m4 = views["v4_allpol_hyb"]
        for s in range(0, n_mol, bs_s):
            e = min(n_mol, s + bs_s)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                z = m4.encode_molecule_spectra(
                    torch.from_numpy(mean_dr[s:e]).to(device),
                    torch.from_numpy(mol_q_dreams[s:e].astype(np.float32)).to(device),
                    torch.from_numpy(mol_q_s2f[s:e].astype(np.float32)).to(device),
                    torch.from_numpy(pflags[s:e]).to(device),
                )
            zs.append(z.float().cpu().numpy())
        mol_z_v4 = np.concatenate(zs, axis=0)

    # 4. Aggregate per-molecule candidate scores (polarity-balanced mean across pos/neg spectra!)
    out: dict[str, list[np.ndarray]] = {vn: [] for vn in views}
    out["fused"] = []
    out["fused_pure"] = []

    def _z1(v: np.ndarray) -> np.ndarray:
        if len(v) < 2:
            return np.zeros_like(v, dtype=np.float32)
        sd = float(v.std())
        return ((v - float(v.mean())) / sd).astype(np.float32) if sd > 1e-8 else np.zeros_like(v, dtype=np.float32)

    for mi in range(n_mol):
        sidxs = mol_spec_slices[mi]
        cidxs = mol_cand_indices[mi]
        pols = spec_polarity[sidxs] if len(sidxs) else np.zeros(0, dtype=np.int8)
        has_pos = bool((pols == 1).any())
        has_neg = bool((pols == 0).any())

        per_v_z: dict[str, np.ndarray] = {}
        for vn in views:
            if vn == "v4_allpol_hyb":
                if mol_z_v4 is not None:
                    sc = ((mol_z_v4[mi : mi + 1] @ cand_z[vn][cidxs].T)[0] / temps[vn]).astype(np.float32)
                else:
                    sc = np.zeros(len(cidxs), dtype=np.float32)
            else:
                sims = (spec_z[vn][sidxs] @ cand_z[vn][cidxs].T) / temps[vn]  # (ns, nc)
                if has_pos and has_neg:
                    # Equal polarity weighting on dual-mode molecules so 10 pos spectra don't drown 1 neg spectrum!
                    sc_p = sims[pols == 1].mean(axis=0)
                    sc_n = sims[pols == 0].mean(axis=0)
                    sc = (0.5 * sc_p + 0.5 * sc_n).astype(np.float32)
                else:
                    sc = sims.mean(axis=0).astype(np.float32)
            out[vn].append(sc)
            per_v_z[vn] = _z1(sc)

        # Weighted z-fusion
        f_all = np.zeros(len(cidxs), dtype=np.float32)
        w_sum = 0.0
        for vn, w in view_weights.items():
            if vn in per_v_z and w > 0:
                f_all += float(w) * per_v_z[vn]
                w_sum += float(w)
        if w_sum > 0:
            f_all /= w_sum
        out["fused"].append(f_all)

        # Pure frozen (v1 + v2 + v3 without v4)
        f_pure = np.zeros(len(cidxs), dtype=np.float32)
        wp_sum = 0.0
        for vn in ("v1_dreams_lm", "v2_dreams_fp", "v3_bins_lm"):
            w = float(view_weights.get(vn, 0.0))
            if vn in per_v_z and w > 0:
                f_pure += w * per_v_z[vn]
                wp_sum += w
        if wp_sum > 0:
            f_pure /= wp_sum
        out["fused_pure"].append(f_pure)

    return out
