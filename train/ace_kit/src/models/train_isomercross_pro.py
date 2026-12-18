#!/usr/bin/env python3
"""IsomerCross-Pro: Bi-Directional Physics Cross-Attention Isomer Reranker (4-GPU DDP).

Self-contained ~21M-param (<45 MB fp16) zero-shortcut structural isomer reranker:
  1. Fast O(N) candidate featurizer (heavy-atom graph, bond/SPD matrices,
     exact 1-bond & 2-bond DFS cleavage masses, Morgan r=2 2048 + MACCS 167).
  2. Multi-spectrum peak representation (S<=6 x P=48) with multi-scale + mass-defect
     Fourier encodings, vectorized fp32 GPU Physics Cleavage-Match RBF kernels,
     and dense multi-task Spec->2215-bit Morgan+MACCS substructure alignment.
  3. 4-layer Graph Transformer + 4-layer Spectrum Transformer + 3-layer Bi-Directional
     Cross-Attention with physics-guided cleavage<->peak attention bias and a
     purely spectrum-conditioned delta/bilinear scoring head (zero candidate prior!).
  4. 8-way in-library-prioritized hard same-formula listwise CE + pairwise margin
     + in-batch symmetric spectrum-swap debiasing + Spec->FP BCE + InfoNCE loss.
"""
from __future__ import annotations

import argparse
import collections
import copy
import datetime
import functools
import gc
import json
import math
import os
import pickle
import random
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, IterableDataset

warnings.filterwarnings("ignore")

SEED = 20261207
H_MASS = 1.00782503223
PROTON_MASS = 1.00727646662
MAX_ATOMS = 64
MAX_CLEAVE = 40
MAX_SPECS = 6
MAX_PEAKS = 48
FP_DIM = 2048 + 167  # 2215

ADDUCT_LIST = [
    "[M+H]+", "[M-H]-", "[M+Na]+", "[M+CHO2]-", "[M+NH4]+",
    "[M+Cl]-", "[M+K]+", "[M-H2O+H]+", "[M-H4O2+H]+", "[M-H2O-H]-",
]
ADDUCT_TO_ID = {a: i for i, a in enumerate(ADDUCT_LIST)}
ADDUCT_ALIAS = {
    "[M-H-H2O]-": "[M-H2O-H]-", "[M+CH2O2-H]-": "[M+CHO2]-",
    "[M+FA-H]-": "[M+CHO2]-", "[M+HCOO]-": "[M+CHO2]-",
    "[M+H-H2O]+": "[M-H2O+H]+", "[M-2H2O+H]+": "[M-H4O2+H]+",
    "[M+H-2H2O]+": "[M-H4O2+H]+",
}
ADDUCT_SHIFT = {
    "[M+H]+": 1.007276, "[M-H]-": -1.007276, "[M+Na]+": 22.989218,
    "[M+CHO2]-": 44.998201, "[M+NH4]+": 18.033823, "[M+Cl]-": 34.969402,
    "[M+K]+": 38.963158, "[M-H2O+H]+": -17.003288,
    "[M-H4O2+H]+": -35.013853, "[M-H2O-H]-": -19.018940,
}
NEG_ADDUCTS = {"[M-H]-", "[M+Cl]-", "[M-H2O-H]-", "[M+CHO2]-"}
NA_ADDUCTS = {"[M+Na]+", "[M+K]+"}
INST_TO_ID = {"QTOF": 0, "Orbitrap": 1}
ATOM_Z_MAP = {6: 0, 7: 1, 8: 2, 9: 3, 15: 4, 16: 5, 17: 6, 35: 7, 53: 8, 5: 9, 14: 10, 34: 11}
MONO_MASS = {
    1: 1.00782503, 5: 11.00930536, 6: 12.0000000, 7: 14.00307400, 8: 15.99491462,
    9: 18.99840316, 14: 27.97692653, 15: 30.97376200, 16: 31.97207117,
    17: 34.96885268, 34: 79.9165218, 35: 78.9183376, 53: 126.9044719,
}
CACHE_PATH = Path("/workspace/casmi26/checkpoints/glacier_posneg/fold0/data_cache_fold0.pkl")
ICEBERG_DIR = Path("/workspace/casmi26/checkpoints/iceberg_posneg/fold0")
OUT_DIR = Path("/workspace/casmi26/checkpoints/isomercross_pro/fold0")


def norm_adduct(ad: str) -> str:
    ad = ADDUCT_ALIAS.get(ad, ad)
    return ad if ad in ADDUCT_TO_ID else "[M+H]+"


def ad_category(ad: str) -> int:
    return 0 if ad in NEG_ADDUCTS else (1 if ad in NA_ADDUCTS else 2)


# ---------------------------------------------------------------------------
# 1. Fast Candidate Featurizer (per-worker LRU cache, O(N) DFS cleavages)
# ---------------------------------------------------------------------------
_MORGAN_GEN = None
_RDKIT_READY = False


def _init_rdkit():
    global _MORGAN_GEN, _RDKIT_READY
    if not _RDKIT_READY:
        from rdkit import RDLogger
        from rdkit.Chem import rdFingerprintGenerator
        RDLogger.DisableLog("rdApp.*")
        _MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        _RDKIT_READY = True


def _empty_cand_feat() -> dict[str, Any]:
    return {
        "n_atoms": 1, "atom_z": np.zeros(MAX_ATOMS, dtype=np.int64),
        "atom_f": np.zeros((MAX_ATOMS, 10), dtype=np.float32),
        "bond": np.zeros((MAX_ATOMS, MAX_ATOMS), dtype=np.uint8),
        "spd": np.full((MAX_ATOMS, MAX_ATOMS), 6, dtype=np.uint8),
        "n_cleave": 0, "cleave_mass": np.zeros(MAX_CLEAVE, dtype=np.float32),
        "cleave_f": np.zeros((MAX_CLEAVE, 6), dtype=np.float32),
        "cleave_ep": np.full((MAX_CLEAVE, 2), -1, dtype=np.int16),
        "fp": np.zeros(FP_DIM, dtype=np.uint8), "exact_mw": 200.0,
    }


@functools.lru_cache(maxsize=65536)
def featurize_candidate(smi: str) -> dict[str, Any]:
    """RDKit graph + O(N) DFS 1/2-bond cleavage masses + Morgan r=2 2048 & MACCS 167."""
    _init_rdkit()
    from rdkit import Chem
    from rdkit.Chem import MACCSkeys, Descriptors

    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return _empty_cand_feat()
    mol = Chem.RemoveHs(mol)
    n_tot = mol.GetNumAtoms()
    if n_tot == 0:
        return _empty_cand_feat()

    exact_mw = float(Descriptors.ExactMolWt(mol))
    n = min(n_tot, MAX_ATOMS)

    fp = np.zeros(FP_DIM, dtype=np.uint8)
    fp[:2048] = _MORGAN_GEN.GetFingerprintAsNumPy(mol)
    for bit in MACCSkeys.GenMACCSKeys(mol).GetOnBits():
        if bit < 167:
            fp[2048 + bit] = 1

    min_ring = [0] * n_tot
    for ring in mol.GetRingInfo().AtomRings():
        rl = len(ring)
        for idx in ring:
            if min_ring[idx] == 0 or rl < min_ring[idx]:
                min_ring[idx] = rl

    atom_z = np.zeros(MAX_ATOMS, dtype=np.int64)
    atom_f = np.zeros((MAX_ATOMS, 10), dtype=np.float32)
    atom_mass, atom_in_ring, atom_hetero = [0.0] * n_tot, [False] * n_tot, [False] * n_tot
    hyb_map = {
        Chem.rdchem.HybridizationType.SP: 1.0, Chem.rdchem.HybridizationType.SP2: 2.0,
        Chem.rdchem.HybridizationType.SP3: 3.0, Chem.rdchem.HybridizationType.SP3D: 4.0,
        Chem.rdchem.HybridizationType.SP3D2: 5.0,
    }
    pt = Chem.GetPeriodicTable()
    for i, a in enumerate(mol.GetAtoms()):
        z, nh = a.GetAtomicNum(), a.GetTotalNumHs()
        m_a = MONO_MASS.get(z, pt.GetMostCommonIsotopeMass(z))
        atom_mass[i] = m_a + nh * H_MASS
        ir = a.IsInRing()
        atom_in_ring[i], atom_hetero[i] = ir, (z != 6)
        if i < n:
            atom_z[i] = ATOM_Z_MAP.get(z, 12)
            atom_f[i] = (
                min(a.GetDegree(), 6) / 6.0, max(-2, min(2, a.GetFormalCharge())) / 2.0,
                hyb_map.get(a.GetHybridization(), 0.0) / 5.0, 1.0 if a.GetIsAromatic() else 0.0,
                min(nh, 4) / 4.0, 1.0 if ir else 0.0, min(min_ring[i], 8) / 8.0,
                m_a / 100.0, 1.0 if (z in (7, 8) and nh > 0) else 0.0, 1.0 if (z in (7, 8, 9)) else 0.0,
            )

    bond_mat = np.zeros((MAX_ATOMS, MAX_ATOMS), dtype=np.uint8)
    for i in range(n):
        bond_mat[i, i] = 5
    adj: list[list[tuple[int, bool, bool]]] = [[] for _ in range(n_tot)]
    bt_map = {Chem.rdchem.BondType.SINGLE: 1, Chem.rdchem.BondType.DOUBLE: 2, Chem.rdchem.BondType.TRIPLE: 3, Chem.rdchem.BondType.AROMATIC: 4}
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bt = bt_map.get(b.GetBondType(), 1)
        is_s, in_r = (bt == 1), b.IsInRing()
        adj[u].append((v, is_s, in_r))
        adj[v].append((u, is_s, in_r))
        if u < n and v < n:
            bond_mat[u, v] = bond_mat[v, u] = bt

    spd_mat = np.full((MAX_ATOMS, MAX_ATOMS), 6, dtype=np.uint8)
    spd_mat[:n, :n] = np.minimum(Chem.GetDistanceMatrix(mol)[:n, :n], 6.0).astype(np.uint8)

    # O(N) iterative DFS for all acyclic single-bond subtree masses
    visited, parent = [False] * n_tot, [-1] * n_tot
    tin, tout, sub_mass = [0] * n_tot, [0] * n_tot, [0.0] * n_tot
    bridges: list[tuple[int, int, float, int, int, float]] = []
    timer = 0
    for root in range(n_tot):
        if visited[root]:
            continue
        order, stack = [], [(root, -1, 0)]
        visited[root] = True
        while stack:
            u, p, st = stack.pop()
            if st == 0:
                timer += 1
                tin[u], parent[u] = timer, p
                stack.append((u, p, 1))
                for v, _, _ in adj[u]:
                    if not visited[v]:
                        visited[v] = True
                        stack.append((v, u, 0))
            else:
                tout[u] = timer
                order.append(u)
        comp_mass = sum(atom_mass[x] for x in order)
        for u in order:
            sm = atom_mass[u]
            for v, is_s, in_r in adj[u]:
                if parent[v] == u:
                    sm += sub_mass[v]
                    if is_s and not in_r:
                        bridges.append((u, v, sub_mass[v], tin[v], tout[v], comp_mass))
            sub_mass[u] = sm

    cleave_mass = np.zeros(MAX_CLEAVE, dtype=np.float32)
    cleave_f = np.zeros((MAX_CLEAVE, 6), dtype=np.float32)
    cleave_ep = np.full((MAX_CLEAVE, 2), -1, dtype=np.int16)
    seen_bins: set[int] = set()
    kc, inv_mw = 0, 1.0 / max(exact_mw, 1.0)

    def _add(m_val: float, u_i: int, v_i: int, is_two: float):
        nonlocal kc
        if kc >= MAX_CLEAVE or m_val < 14.0 or m_val > exact_mw - 1.0:
            return
        bkey = int(round(m_val * 500.0))
        if bkey in seen_bins:
            return
        seen_bins.add(bkey)
        cleave_mass[kc] = m_val
        cleave_f[kc] = (
            m_val / 500.0, max(exact_mw - m_val, 0.0) / 500.0, m_val * inv_mw, is_two,
            1.0 if (atom_hetero[u_i] or atom_hetero[v_i]) else 0.0,
            1.0 if (atom_in_ring[u_i] or atom_in_ring[v_i]) else 0.0,
        )
        cleave_ep[kc, 0] = u_i if u_i < n else -1
        cleave_ep[kc, 1] = v_i if v_i < n else -1
        kc += 1

    for u, v, sm, _, _, cm in bridges:
        _add(sm, u, v, 0.0)
        _add(cm - sm, u, v, 0.0)
    if kc < MAX_CLEAVE and len(bridges) >= 2:
        for i, (ui, vi, smi, ti_in, ti_out, cmi) in enumerate(bridges):
            for j, (uj, vj, smj, tj_in, tj_out, _) in enumerate(bridges):
                if i == j or kc >= MAX_CLEAVE:
                    break
                if ti_in < tj_in <= ti_out:
                    dm_v = smi - smj
                    _add(dm_v, ui, vj, 1.0)
                    _add(cmi - dm_v, ui, vj, 1.0)

    return {
        "n_atoms": n, "atom_z": atom_z, "atom_f": atom_f, "bond": bond_mat, "spd": spd_mat,
        "n_cleave": kc, "cleave_mass": cleave_mass, "cleave_f": cleave_f, "cleave_ep": cleave_ep,
        "fp": fp, "exact_mw": exact_mw,
    }


def encode_spectra_pack(
    spec_list: list[tuple[str, float, str, float, np.ndarray]],
    augment: bool = False,
    rng: np.random.Generator | None = None,
) -> dict[str, np.ndarray]:
    """Pack up to MAX_SPECS spectra into fixed (MAX_SPECS*MAX_PEAKS) token arrays."""
    L = MAX_SPECS * MAX_PEAKS
    mz = np.zeros(L, dtype=np.float32)
    nl = np.zeros(L, dtype=np.float32)
    inten = np.zeros(L, dtype=np.float32)
    rank_f = np.zeros(L, dtype=np.float32)
    ad_id = np.zeros(L, dtype=np.int64)
    pol = np.zeros(L, dtype=np.int64)
    inst = np.zeros(L, dtype=np.int64)
    ce_arr = np.zeros(L, dtype=np.float32)
    ad_shift = np.zeros(L, dtype=np.float32)
    pol_shift = np.zeros(L, dtype=np.float32)
    spec_id = np.zeros(L, dtype=np.int64)
    mask = np.zeros(L, dtype=np.bool_)

    for s_idx, (ad_raw, ce, instr, prec, peaks) in enumerate(spec_list[:MAX_SPECS]):
        ad = norm_adduct(ad_raw)
        is_pos = 0 if ad in NEG_ADDUCTS else 1
        p_mz = np.asarray(peaks[:, 0], dtype=np.float32)
        p_it = np.asarray(peaks[:, 1], dtype=np.float32)
        if len(p_mz) == 0:
            continue
        order = np.argsort(-p_it)[:MAX_PEAKS]
        p_mz, p_it = p_mz[order], p_it[order]
        mx = float(p_it.max())
        if mx > 0.0:
            p_it = p_it / mx
        if augment and rng is not None:
            p_mz = p_mz + rng.normal(0.0, 0.0015, size=p_mz.shape).astype(np.float32)
            p_it = p_it * np.exp(rng.normal(0.0, 0.12, size=p_it.shape)).astype(np.float32)
            if len(p_mz) > 5:
                keep = rng.random(len(p_mz)) > 0.05
                keep[0] = True
                p_mz, p_it = p_mz[keep], p_it[keep]
            mx2 = float(p_it.max())
            if mx2 > 0.0:
                p_it = p_it / mx2
        k = len(p_mz)
        st, en = s_idx * MAX_PEAKS, s_idx * MAX_PEAKS + k
        mz[st:en], nl[st:en], inten[st:en] = p_mz, np.clip(float(prec) - p_mz, -5.0, 2000.0), p_it
        rank_f[st:en] = np.arange(k, dtype=np.float32) / float(MAX_PEAKS)
        ad_id[st:en], pol[st:en], inst[st:en] = ADDUCT_TO_ID[ad], is_pos, INST_TO_ID.get(instr, 0)
        ce_arr[st:en], ad_shift[st:en] = float(ce), ADDUCT_SHIFT[ad]
        pol_shift[st:en] = PROTON_MASS if is_pos else -PROTON_MASS
        spec_id[st:en], mask[st:en] = s_idx, True

    return {
        "mz": mz, "nl": nl, "inten": inten, "rank_f": rank_f, "ad_id": ad_id, "pol": pol,
        "inst": inst, "ce": ce_arr, "ad_shift": ad_shift, "pol_shift": pol_shift,
        "spec_id": spec_id, "mask": mask,
    }


# ---------------------------------------------------------------------------
# 2. Model: Zero-Shortcut Bi-Directional Physics Cross-Attention (~21M params)
# ---------------------------------------------------------------------------
class MultiScaleFourier(nn.Module):
    def __init__(self, n_global: int = 16, defect_periods=(1.0, 0.5, 0.2, 0.1, 0.03, 0.01, 0.003, 0.001)):
        super().__init__()
        self.register_buffer("freqs_g", torch.tensor(2.0 * math.pi / np.geomspace(0.002, 1000.0, n_global), dtype=torch.float32), persistent=False)
        self.register_buffer("freqs_d", torch.tensor(2.0 * math.pi / np.asarray(defect_periods, dtype=np.float64), dtype=torch.float32), persistent=False)
        self.out_dim = 2 * (n_global + len(defect_periods))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            xf = x.float()
            ag = xf.unsqueeze(-1) * self.freqs_g
            ad = (xf - torch.round(xf)).unsqueeze(-1) * self.freqs_d
            return torch.cat([torch.sin(ag), torch.cos(ag), torch.sin(ad), torch.cos(ad)], dim=-1)


class PreLNTransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.08, is_cross: bool = False):
        super().__init__()
        self.n_heads, self.head_dim, self.is_cross = n_heads, d_model // n_heads, is_cross
        self.norm1 = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model) if is_cross else None
        self.q_proj = nn.Linear(d_model, d_model)
        self.kv_proj = nn.Linear(d_model, 2 * d_model)
        self.o_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model), nn.Dropout(dropout))

    def forward(self, x: torch.Tensor, kv: torch.Tensor | None = None, attn_bias: torch.Tensor | None = None) -> torch.Tensor:
        B, Lq, D = x.shape
        q_in = self.norm1(x)
        kv_in = self.norm_kv(kv) if (self.is_cross and kv is not None) else q_in
        Lk = kv_in.shape[1]
        q = self.q_proj(q_in).view(B, Lq, self.n_heads, self.head_dim).transpose(1, 2)
        k, v = self.kv_proj(kv_in).view(B, Lk, 2, self.n_heads, self.head_dim).unbind(dim=2)
        out = F.scaled_dot_product_attention(
            q, k.transpose(1, 2), v.transpose(1, 2),
            attn_mask=attn_bias.to(q.dtype) if attn_bias is not None else None,
            dropout_p=self.drop.p if self.training else 0.0,
        )
        x = x + self.drop(self.o_proj(out.transpose(1, 2).contiguous().view(B, Lq, D)))
        return x + self.ffn(self.norm2(x))


class AttnPool(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.scorer = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        w = self.scorer(x).squeeze(-1).masked_fill(~mask, -1e4)
        a = F.softmax(w, dim=-1).masked_fill(~mask, 0.0)
        return (x * a.unsqueeze(-1)).sum(dim=1)


class IsomerCrossPro(nn.Module):
    def __init__(
        self, d_model: int = 320, n_heads: int = 8, d_ff: int = 1280,
        n_graph_layers: int = 4, n_spec_layers: int = 4, n_cross_layers: int = 3, dropout: float = 0.08,
    ):
        super().__init__()
        self.d_model, self.n_heads = d_model, n_heads
        self.cfg = dict(d_model=d_model, n_heads=n_heads, d_ff=d_ff, n_graph_layers=n_graph_layers, n_spec_layers=n_spec_layers, n_cross_layers=n_cross_layers, dropout=dropout)

        self.register_buffer("h_shifts", torch.tensor([-2, -1, 0, 1, 2], dtype=torch.float32) * H_MASS, persistent=False)
        self.register_buffer("sigmas", torch.tensor([0.008, 0.03, 0.12], dtype=torch.float32), persistent=False)

        # Candidate encoders + 4-layer Graph Transformer
        self.fp_enc = nn.Sequential(nn.Linear(FP_DIM, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, d_model))
        self.atom_z_emb = nn.Embedding(13, 64)
        self.atom_enc = nn.Sequential(nn.Linear(64 + 10, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.cleave_fourier = MultiScaleFourier(n_global=12, defect_periods=(1.0, 0.25, 0.05, 0.01))
        self.cleave_enc = nn.Sequential(nn.Linear(6 + self.cleave_fourier.out_dim, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.cand_type_emb = nn.Embedding(3, d_model)
        self.bond_bias = nn.Embedding(6, n_heads)
        self.spd_bias = nn.Embedding(7, n_heads)
        self.cleave_ep_bias = nn.Parameter(torch.zeros(n_heads))
        self.fp_global_bias = nn.Parameter(torch.zeros(n_heads))
        self.graph_layers = nn.ModuleList([PreLNTransformerBlock(d_model, n_heads, d_ff, dropout, False) for _ in range(n_graph_layers)])

        # Spectrum encoders + 4-layer Spectrum Transformer + Spec->FP dense substructure head
        self.mz_fourier = MultiScaleFourier(n_global=16)
        self.nl_fourier = MultiScaleFourier(n_global=16)
        self.ad_emb = nn.Embedding(len(ADDUCT_LIST), 32)
        self.pol_emb = nn.Embedding(2, 8)
        self.inst_emb = nn.Embedding(2, 8)
        peak_in_dim = self.mz_fourier.out_dim + self.nl_fourier.out_dim + 9 + 32 + 8 + 8 + 4
        self.peak_enc = nn.Sequential(nn.Linear(peak_in_dim, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.same_spec_bias = nn.Parameter(torch.zeros(n_heads))
        self.same_mz_bias = nn.Parameter(torch.zeros(n_heads))
        self.spec_layers = nn.ModuleList([PreLNTransformerBlock(d_model, n_heads, d_ff, dropout, False) for _ in range(n_spec_layers)])
        self.pool_spec0 = AttnPool(d_model)
        self.spec_to_fp = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, FP_DIM))

        # Physics + FP-agreement fusion before Bi-Directional Cross-Attention
        self.peak_phys_proj = nn.Sequential(nn.Linear(12, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, d_model))
        self.cleave_phys_proj = nn.Sequential(nn.Linear(12, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, d_model))
        self.fp_agree_proj = nn.Sequential(nn.Linear(FP_DIM, 64), nn.GELU())
        self.fp_contra_proj = nn.Sequential(nn.Linear(FP_DIM, 64), nn.GELU())
        self.fp_miss_proj = nn.Sequential(nn.Linear(FP_DIM, 64), nn.GELU())
        self.fp_fuse = nn.Linear(192, d_model)
        self.phys_attn_proj = nn.Linear(9, n_heads, bias=False)
        self.phys_norm_p = nn.LayerNorm(d_model)
        self.phys_norm_c = nn.LayerNorm(d_model)
        self.phys_norm_fp = nn.LayerNorm(d_model)

        # 3-layer Bi-Directional Cross-Attention (Cand <-> Spec)
        self.c2s_layers = nn.ModuleList([PreLNTransformerBlock(d_model, n_heads, d_ff, dropout, True) for _ in range(n_cross_layers)])
        self.s2c_layers = nn.ModuleList([PreLNTransformerBlock(d_model, n_heads, d_ff, dropout, True) for _ in range(n_cross_layers)])

        # Zero-shortcut spectrum-conditioned delta & bilinear scoring head
        self.proj_cand = nn.Sequential(nn.LayerNorm(d_model * 2), nn.Linear(d_model * 2, d_model))
        self.proj_spec = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model))
        self.pool_cleave = AttnPool(d_model)
        self.pool_spec_d = AttnPool(d_model)
        head_in = d_model * 6 + 9 + 5  # d_fp, d_atom, d_cl_attn, d_cl_max, d_spec, u_c*v_s, 9 phys, 5 fp_match
        self.head = nn.Sequential(
            nn.LayerNorm(head_in), nn.Linear(head_in, 512), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(512, 256), nn.GELU(), nn.Linear(256, 1),
        )

    def encode_spectra(self, spec: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mz, nl, it, mask = spec["mz"], spec["nl"], spec["inten"], spec["mask"]
        prec_est = (mz + nl).clamp(min=1.0)
        ce = spec["ce"]
        ce_f = torch.stack([ce / 100.0, torch.log1p(ce.clamp(min=0.0)) / 5.0, torch.sin(ce / 25.0), torch.cos(ce / 25.0)], dim=-1)
        raw_f = torch.stack([
            mz / 500.0, nl / 500.0, mz / prec_est, it, torch.sqrt(it.clamp(min=0.0)),
            torch.log1p(100.0 * it.clamp(min=0.0)) / 5.0, spec["rank_f"],
            (spec["rank_f"] < (10.0 / MAX_PEAKS)).float(), (nl.abs() < 1.5).float(),
        ], dim=-1)
        x = torch.cat([self.mz_fourier(mz), self.nl_fourier(nl), raw_f, self.ad_emb(spec["ad_id"]), self.pol_emb(spec["pol"]), self.inst_emb(spec["inst"]), ce_f], dim=-1)
        h = self.peak_enc(x)
        with torch.amp.autocast("cuda", enabled=False):
            same_sp = (spec["spec_id"].unsqueeze(2) == spec["spec_id"].unsqueeze(1)).float()
            dmz = (mz.float().unsqueeze(2) - mz.float().unsqueeze(1)) / 0.02
            same_mz = torch.exp(-0.5 * (dmz * dmz).clamp(max=50.0))
            bias = same_sp.unsqueeze(1) * self.same_spec_bias.view(1, -1, 1, 1) + same_mz.unsqueeze(1) * self.same_mz_bias.view(1, -1, 1, 1)
            bias = bias.masked_fill(~mask.unsqueeze(1).unsqueeze(2), -1e4)
        for blk in self.spec_layers:
            h = blk(h, attn_bias=bias)
        p_spec0 = self.pool_spec0(h, mask)
        fp_logits = self.spec_to_fp(p_spec0)
        return h, mask, p_spec0, fp_logits

    def encode_candidates(self, cand: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, device = cand["atom_z"].shape[0], cand["atom_z"].device
        N, K, L = MAX_ATOMS, MAX_CLEAVE, 1 + MAX_ATOMS + MAX_CLEAVE
        h_fp = self.fp_enc(cand["fp"].float()).unsqueeze(1) + self.cand_type_emb.weight[0]
        h_at = self.atom_enc(torch.cat([self.atom_z_emb(cand["atom_z"]), cand["atom_f"]], dim=-1)) + self.cand_type_emb.weight[1]
        h_cl = self.cleave_enc(torch.cat([cand["cleave_f"], self.cleave_fourier(cand["cleave_mass"])], dim=-1)) + self.cand_type_emb.weight[2]
        h = torch.cat([h_fp, h_at, h_cl], dim=1)

        atom_mask = torch.arange(N, device=device).unsqueeze(0) < cand["n_atoms"].unsqueeze(1)
        cleave_mask = torch.arange(K, device=device).unsqueeze(0) < cand["n_cleave"].unsqueeze(1)
        cand_mask = torch.cat([torch.ones((B, 1), dtype=torch.bool, device=device), atom_mask, cleave_mask], dim=1)

        bias = torch.zeros((B, self.n_heads, L, L), dtype=h.dtype, device=device)
        bias[:, :, 1 : 1 + N, 1 : 1 + N] = (self.bond_bias(cand["bond"].long()) + self.spd_bias(cand["spd"].long())).permute(0, 3, 1, 2)
        fp_b = self.fp_global_bias.view(1, self.n_heads, 1)
        bias[:, :, 0, :] = fp_b
        bias[:, :, :, 0] = fp_b
        ep = cand["cleave_ep"].long()
        for side in (0, 1):
            a_idx = ep[:, :, side]
            valid_ep = (a_idx >= 0) & cleave_mask
            if valid_ep.any():
                b_i, k_i = valid_ep.nonzero(as_tuple=True)
                at_i = a_idx[b_i, k_i]
                eb = self.cleave_ep_bias.to(bias.dtype)
                bias[b_i, :, 1 + N + k_i, 1 + at_i] += eb
                bias[b_i, :, 1 + at_i, 1 + N + k_i] += eb
        bias = bias.masked_fill(~cand_mask.unsqueeze(1).unsqueeze(2), -1e4)
        for blk in self.graph_layers:
            h = blk(h, attn_bias=bias)
        return h, cand_mask, atom_mask, cleave_mask

    def compute_physics(self, spec: dict[str, torch.Tensor], cleave_mass: torch.Tensor, cleave_mask: torch.Tensor, repeat_c: int):
        with torch.amp.autocast("cuda", enabled=False):
            mz = spec["mz"].float().repeat_interleave(repeat_c, dim=0)
            nl = spec["nl"].float().repeat_interleave(repeat_c, dim=0)
            it = spec["inten"].float().repeat_interleave(repeat_c, dim=0)
            pmask = spec["mask"].repeat_interleave(repeat_c, dim=0)
            ash = spec["ad_shift"].float().repeat_interleave(repeat_c, dim=0)
            psh = spec["pol_shift"].float().repeat_interleave(repeat_c, dim=0)
            is_top10 = (spec["rank_f"].repeat_interleave(repeat_c, dim=0) < (10.0 / MAX_PEAKS)).float()
            cm, cmask = cleave_mass.float(), cleave_mask
            pair_invalid = (~pmask.unsqueeze(2)) | (~cmask.unsqueeze(1))

            def _rbf(delta: torch.Tensor) -> torch.Tensor:
                err = (delta.unsqueeze(-1) - self.h_shifts).abs().amin(dim=-1).masked_fill(pair_invalid, 1e4)
                z = err.unsqueeze(-1) / self.sigmas
                return torch.exp(-0.5 * (z * z).clamp(max=50.0))

            k_pol = _rbf((mz - psh).unsqueeze(2) - cm.unsqueeze(1))
            k_add = _rbf((mz - ash).unsqueeze(2) - cm.unsqueeze(1))
            k_nl = _rbf(nl.unsqueeze(2) - cm.unsqueeze(1))

            p_max_pol, p_max_add, p_max_nl = k_pol.amax(dim=2), k_add.amax(dim=2), k_nl.amax(dim=2)
            p_cnt = torch.log1p(torch.stack([k_pol[..., 1].sum(2), k_add[..., 1].sum(2), k_nl[..., 1].sum(2)], dim=-1))
            peak_phys = torch.cat([p_max_pol, p_max_add, p_max_nl, p_cnt], dim=-1)

            w_it = it * pmask.float()
            tot_it = w_it.sum(dim=1, keepdim=True).clamp(min=1e-6)
            w_norm = (w_it / tot_it).unsqueeze(2).unsqueeze(3)
            c_max = torch.stack([(w_it.unsqueeze(2) * k[..., 1]).amax(1) for k in (k_pol, k_add, k_nl)], dim=-1)
            cleave_phys = torch.cat([(w_norm * k_pol).sum(1), (w_norm * k_add).sum(1), (w_norm * k_nl).sum(1), c_max], dim=-1)

            w_t10, tot_it_1d = w_it * is_top10, tot_it.squeeze(1)
            tot_t10 = w_t10.sum(dim=1).clamp(min=1e-6)
            m_ion_t = torch.maximum(p_max_pol[..., 0], p_max_add[..., 0])
            m_ion_m = torch.maximum(p_max_pol[..., 1], p_max_add[..., 1])
            m_nl_m = p_max_nl[..., 1]
            m_any_t = torch.maximum(m_ion_t, p_max_nl[..., 0])
            m_any_m = torch.maximum(m_ion_m, m_nl_m)
            c_hit = torch.maximum(torch.maximum(k_pol[..., 1], k_add[..., 1]), k_nl[..., 1]).amax(1)
            global_phys = torch.stack([
                (w_it * m_any_t).sum(1) / tot_it_1d, (w_it * m_any_m).sum(1) / tot_it_1d,
                (w_t10 * m_any_t).sum(1) / tot_t10, (w_t10 * m_any_m).sum(1) / tot_t10,
                (w_it * m_ion_m).sum(1) / tot_it_1d, (w_it * m_nl_m).sum(1) / tot_it_1d,
                (pmask.float() * m_any_m).sum(1) / pmask.float().sum(1).clamp(min=1.0),
                (cmask.float() * c_hit).sum(1) / cmask.float().sum(1).clamp(min=1.0),
                torch.log1p(cmask.float().sum(1)) / 4.0,
            ], dim=-1)
            return peak_phys, cleave_phys, global_phys, torch.cat([k_pol, k_add, k_nl], dim=-1)

    def score_encoded(
        self, h_spec_q, spec_mask_q, p_spec0_q, fp_logits_q, spec_raw,
        h_cand, cand_mask, atom_mask, cleave_mask, cleave_mass, cand_fp, repeat_c: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B_pair, Lp = h_cand.shape[0], h_spec_q.shape[1]
        N, K, Lc = MAX_ATOMS, MAX_CLEAVE, 1 + MAX_ATOMS + MAX_CLEAVE

        h_s0 = h_spec_q.repeat_interleave(repeat_c, dim=0)
        s_mask = spec_mask_q.repeat_interleave(repeat_c, dim=0)
        p_s0 = p_spec0_q.repeat_interleave(repeat_c, dim=0)
        fp_lg = fp_logits_q.repeat_interleave(repeat_c, dim=0)

        # Spec->FP exact Bayesian/Tanimoto/Cosine matching + bitwise confirmation/contradiction
        with torch.amp.autocast("cuda", enabled=False):
            p_fp = torch.sigmoid(fp_lg.float()).clamp(1e-5, 1.0 - 1e-5)
            y_fp = cand_fp.float()
            inter = (p_fp * y_fp).sum(dim=-1)
            psum, ysum = p_fp.sum(dim=-1), y_fp.sum(dim=-1)
            tanimoto = inter / (psum + ysum - inter + 1e-6)
            cosine = inter / (p_fp.norm(dim=-1) * y_fp.norm(dim=-1) + 1e-6)
            f1 = 2.0 * inter / (psum + ysum + 1e-6)
            # CSI:FingerID Bayesian log-likelihood (mean per bit * 20 -> O(1))
            bayes_ll = (y_fp * torch.log(p_fp) + (1.0 - y_fp) * torch.log(1.0 - p_fp)).mean(dim=-1) * 20.0
            # Cosine similarity on active+predicted bits weighted by certainty
            prec_sc = inter / (ysum + 1e-6)
            fp_scalars = torch.stack([tanimoto, cosine, f1, bayes_ll, prec_sc], dim=-1)

        peak_phys, cleave_phys, global_phys, pair_9 = self.compute_physics(spec_raw, cleave_mass, cleave_mask, repeat_c)

        # Fuse spectrum-conditioned physics & FP agreement into tokens before Bi-Dir Cross-Attention
        h_s = self.phys_norm_p(h_s0 + self.peak_phys_proj(peak_phys.to(h_s0.dtype)))
        h_c = h_cand.clone()
        info_w = torch.sqrt((p_fp * (1.0 - p_fp)).clamp(min=1e-4))
        fp_ctx = self.fp_fuse(torch.cat([
            self.fp_agree_proj((y_fp * p_fp).to(h_c.dtype)),
            self.fp_contra_proj(((y_fp - p_fp) * info_w).to(h_c.dtype)),
            self.fp_miss_proj(((1.0 - y_fp) * p_fp).to(h_c.dtype)),
        ], dim=-1))
        h_c[:, 0, :] = self.phys_norm_fp(h_c[:, 0, :] + fp_ctx)
        h_c[:, 1 + N :, :] = self.phys_norm_c(h_c[:, 1 + N :, :] + self.cleave_phys_proj(cleave_phys.to(h_c.dtype)))

        phys_s2c = self.phys_attn_proj(pair_9.to(h_s.dtype)).permute(0, 3, 1, 2)
        bias_c2s = torch.zeros((B_pair, self.n_heads, Lc, Lp), dtype=h_s.dtype, device=h_s.device)
        bias_c2s[:, :, 1 + N :, :] = phys_s2c.transpose(2, 3)
        bias_c2s = bias_c2s.masked_fill(~s_mask.unsqueeze(1).unsqueeze(2), -1e4)
        bias_s2c = torch.zeros((B_pair, self.n_heads, Lp, Lc), dtype=h_s.dtype, device=h_s.device)
        bias_s2c[:, :, :, 1 + N :] = phys_s2c
        bias_s2c = bias_s2c.masked_fill(~cand_mask.unsqueeze(1).unsqueeze(2), -1e4)

        for c2s, s2c in zip(self.c2s_layers, self.s2c_layers):
            h_c, h_s = c2s(h_c, kv=h_s, attn_bias=bias_c2s), s2c(h_s, kv=h_c, attn_bias=bias_s2c)

        # Purely spectrum-conditioned deltas + L2-normalized bilinear interaction (NO raw cand bypass!)
        at_m = atom_mask.unsqueeze(-1).to(h_c.dtype)
        at_cnt = at_m.sum(dim=1).clamp(min=1.0)
        p_atom0 = (h_cand[:, 1 : 1 + N, :] * at_m).sum(dim=1) / at_cnt
        d_fp = h_c[:, 0, :] - h_cand[:, 0, :]
        d_atom = ((h_c[:, 1 : 1 + N, :] - h_cand[:, 1 : 1 + N, :]) * at_m).sum(dim=1) / at_cnt
        d_cl = h_c[:, 1 + N :, :] - h_cand[:, 1 + N :, :]
        d_cl_attn = self.pool_cleave(d_cl, cleave_mask)
        has_cl = cleave_mask.any(dim=1, keepdim=True)
        d_cl_max = torch.where(has_cl, d_cl.masked_fill(~cleave_mask.unsqueeze(-1), -1e4).amax(dim=1), torch.zeros_like(d_cl_attn))
        d_spec = self.pool_spec_d(h_s - h_s0, s_mask)

        u_c = F.normalize(self.proj_cand(torch.cat([h_cand[:, 0, :], p_atom0], dim=-1)).float(), dim=-1)
        v_s = F.normalize(self.proj_spec(p_s0).float(), dim=-1)
        bilin = (u_c * v_s).to(h_c.dtype)

        feat = torch.cat([d_fp, d_atom, d_cl_attn, d_cl_max, d_spec, bilin, global_phys.to(h_c.dtype), fp_scalars.to(h_c.dtype)], dim=-1)
        return self.head(feat).squeeze(-1), u_c, v_s

    def forward(self, spec: dict[str, torch.Tensor], cand: dict[str, torch.Tensor], n_cands: int, return_aux: bool = False):
        h_s, s_m, p_s0, fp_lg = self.encode_spectra(spec)
        h_c, c_m, a_m, cl_m = self.encode_candidates(cand)
        logits, u_c, v_s = self.score_encoded(h_s, s_m, p_s0, fp_lg, spec, h_c, c_m, a_m, cl_m, cand["cleave_mass"], cand["fp"], repeat_c=n_cands)
        logits_2d = logits.view(-1, n_cands)
        if not return_aux:
            return logits_2d

        # In-batch symmetric spectrum-swap debiasing: pair each true cand_i with WRONG spec_{(i+1)%B}
        Bq = logits_2d.shape[0]
        if Bq > 1:
            spec_roll = {k: torch.roll(v, shifts=1, dims=0) for k, v in spec.items()}
            pos_idx = torch.arange(0, Bq * n_cands, n_cands, device=h_c.device)
            s_swap, _, _ = self.score_encoded(
                torch.roll(h_s, 1, 0), torch.roll(s_m, 1, 0), torch.roll(p_s0, 1, 0), torch.roll(fp_lg, 1, 0),
                spec_roll, h_c[pos_idx], c_m[pos_idx], a_m[pos_idx], cl_m[pos_idx],
                cand["cleave_mass"][pos_idx], cand["fp"][pos_idx], repeat_c=1,
            )
        else:
            s_swap = logits_2d[:, 0]
        u_pos = u_c.view(Bq, n_cands, -1)[:, 0, :]
        v_pos = v_s.view(Bq, n_cands, -1)[:, 0, :]
        return logits_2d, fp_lg, s_swap, u_pos, v_pos


# ---------------------------------------------------------------------------
# 3. Balanced 6-Bucket In-Library-Prioritized Multi-Spectrum Dataset
# ---------------------------------------------------------------------------
class IsomerCrossDataset(IterableDataset):
    def __init__(self, train_records, idx_by_bucket, cdf_by_bucket, train_isomers, bucket_probs, n_cands=8, batch_queries=16, steps_per_epoch=300, rank=0, world_size=1, base_seed=SEED):
        super().__init__()
        self.recs, self.n_cands, self.batch_queries = train_records, n_cands, batch_queries
        self.steps_per_epoch, self.rank, self.world_size = steps_per_epoch, rank, world_size
        self.base_seed = base_seed
        self.epoch, self._iter_calls = 0, 0

        self.mol_recs: dict[str, list[int]] = collections.defaultdict(list)
        self.mol_cat_recs: dict[tuple[str, int], list[int]] = collections.defaultdict(list)
        tr_iks: set[str] = set()
        for i, r in enumerate(train_records):
            ik, ad = r[0], norm_adduct(r[3])
            tr_iks.add(ik)
            self.mol_recs[ik].append(i)
            self.mol_cat_recs[(ik, ad_category(ad))].append(i)

        # Split each formula pool into in-library isomers (also seen as positives!) vs COCONUT-only
        self.lib_pool: dict[str, list[tuple[str, str]]] = {}
        self.coco_pool: dict[str, list[tuple[str, str]]] = {}
        valid_forms: set[str] = set()
        for form, items in train_isomers.items():
            seen, lp, cp = set(), [], []
            for ik, smi in items:
                if ik in seen:
                    continue
                seen.add(ik)
                (lp if ik in tr_iks else cp).append((ik, smi))
            if len(lp) + len(cp) >= 2:
                self.lib_pool[form], self.coco_pool[form] = lp, cp
                valid_forms.add(form)

        self.valid_idx, self.valid_cdf = {}, {}
        for b in range(6):
            idxs, cdf = idx_by_bucket[b], cdf_by_bucket[b]
            if len(idxs) == 0:
                self.valid_idx[b], self.valid_cdf[b] = np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
                continue
            w = np.diff(np.concatenate(([0.0], cdf)))
            ki, kw = [], []
            for pos, rec_i in enumerate(idxs):
                if train_records[rec_i][2] in valid_forms:
                    ki.append(rec_i)
                    kw.append(w[pos])
            kw_a = np.asarray(kw, dtype=np.float64)
            kw_a /= max(kw_a.sum(), 1e-12)
            self.valid_idx[b], self.valid_cdf[b] = np.asarray(ki, dtype=np.int64), np.cumsum(kw_a)

        probs = np.asarray(bucket_probs, dtype=np.float64)
        self.avail_b = [b for b in range(6) if len(self.valid_idx[b]) > 0 and probs[b] > 0]
        p = np.asarray([probs[b] for b in self.avail_b], dtype=np.float64)
        self.b_cdf = np.cumsum(p / p.sum())

    def set_epoch(self, ep: int):
        self.epoch = ep

    def _sample_query(self, rng: np.random.Generator):
        for _ in range(16):
            b = self.avail_b[min(int(np.searchsorted(self.b_cdf, rng.random())), len(self.avail_b) - 1)]
            pos = min(int(np.searchsorted(self.valid_cdf[b], rng.random())), len(self.valid_idx[b]) - 1)
            rec_i = int(self.valid_idx[b][pos])
            ik, csmi, form, ad_raw, ce, instr, peaks = self.recs[rec_i][:7]
            lib_d = [smi for (dik, smi) in self.lib_pool.get(form, ()) if dik != ik]
            coco_d = [smi for (dik, smi) in self.coco_pool.get(form, ()) if dik != ik]
            if lib_d or coco_d:
                break

        true_feat = featurize_candidate(csmi)
        exact_mw = true_feat["exact_mw"]

        # Multi-spectrum bundling (1..6 spectra)
        u_s = rng.random()
        n_sp = 1 if u_s < 0.25 else (int(rng.integers(2, 5)) if u_s < 0.75 else int(rng.integers(4, MAX_SPECS + 1)))
        cat = ad_category(norm_adduct(ad_raw))
        cand_recs = self.mol_cat_recs[(ik, cat)] if rng.random() < 0.60 else self.mol_recs[ik]
        chosen = [rec_i]
        if n_sp > 1 and len(cand_recs) > 1:
            others = [x for x in cand_recs if x != rec_i]
            chosen.extend(rng.choice(others, size=min(n_sp - 1, len(others)), replace=False).tolist())

        spec_list = []
        for ri in chosen:
            _, _, _, r_ad, r_ce, r_in, r_pk = self.recs[ri][:7]
            nad = norm_adduct(r_ad)
            spec_list.append((nad, float(r_ce), r_in, exact_mw + ADDUCT_SHIFT[nad], r_pk))
        spec_pack = encode_spectra_pack(spec_list, augment=True, rng=rng)

        # Prioritize in-library same-formula isomers (kills library-vs-COCONUT prior!)
        need = self.n_cands - 1
        max_lib = 6 if rng.random() < 0.85 else 4
        n_lib = min(len(lib_d), max_lib, need)
        sel_smis = [lib_d[j] for j in rng.choice(len(lib_d), size=n_lib, replace=False)] if n_lib > 0 else []
        rem = need - len(sel_smis)
        if rem > 0 and coco_d:
            n_co = min(len(coco_d), rem)
            sel_smis.extend(coco_d[j] for j in rng.choice(len(coco_d), size=n_co, replace=False))
        rem2 = need - len(sel_smis)
        if rem2 > 0 and len(lib_d) > n_lib:
            used = set(sel_smis)
            extra = [s for s in lib_d if s not in used]
            if extra:
                sel_smis.extend(extra[j] for j in rng.choice(len(extra), size=min(len(extra), rem2), replace=False))

        cand_feats = [true_feat] + [featurize_candidate(s) for s in sel_smis]
        cand_valid = np.zeros(self.n_cands, dtype=np.bool_)
        cand_valid[: len(cand_feats)] = True
        while len(cand_feats) < self.n_cands:
            cand_feats.append(true_feat)
        return spec_pack, cand_feats, cand_valid

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        wid, nw = (wi.id, wi.num_workers) if wi else (0, 1)
        self._iter_calls += 1
        rng = np.random.default_rng(self.base_seed + self._iter_calls * 10007 + self.epoch * 99991 + self.rank * 997 + wid * 31)
        for _ in range((self.steps_per_epoch + nw - 1) // nw):
            sp_list, cf_list, cv_list = [], [], []
            for _q in range(self.batch_queries):
                sp, cf, cv = self._sample_query(rng)
                sp_list.append(sp)
                cf_list.extend(cf)
                cv_list.append(cv)
            yield _collate_batch(sp_list, cf_list, cv_list)


def _collate_batch(sp_list, cf_list, cv_list):
    spec = {k: torch.from_numpy(np.stack([s[k] for s in sp_list], axis=0)) for k in sp_list[0]}
    cand = {
        k: torch.from_numpy(np.stack([c[k] for c in cf_list], axis=0))
        if isinstance(cf_list[0][k], np.ndarray)
        else torch.tensor([c[k] for c in cf_list], dtype=torch.long)
        for k in ("n_atoms", "atom_z", "atom_f", "bond", "spd", "n_cleave", "cleave_mass", "cleave_f", "cleave_ep", "fp")
    }
    return spec, cand, torch.from_numpy(np.stack(cv_list, axis=0))


def _to_dev(d: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in d.items()}


# ---------------------------------------------------------------------------
# 4. Sharded 4-GPU Validation, 3-Paradigm Ensemble, & 1-GPU Benchmark
# ---------------------------------------------------------------------------
def _make_spec_chunks(recs, exact_mw: float) -> list[dict[str, np.ndarray]]:
    ordered = sorted(recs, key=lambda r: (norm_adduct(r[4]), float(r[5])))
    n_chunks = max(1, (len(ordered) + MAX_SPECS - 1) // MAX_SPECS)
    chunks = [[] for _ in range(n_chunks)]
    for i, r in enumerate(ordered):
        nad = norm_adduct(r[4])
        theo = exact_mw + ADDUCT_SHIFT[nad]
        raw = float(r[7])
        chunks[i % n_chunks].append((nad, float(r[5]), r[6], raw if abs(raw - theo) < 1.5 else theo, r[8]))
    return [encode_spectra_pack(ch, augment=False) for ch in chunks if ch]


@torch.no_grad()
def score_panel_ddp(model: IsomerCrossPro, groups, device, rank, world_size, with_adduct_breakdown=False):
    model.eval()
    my_groups = groups[rank::world_size]
    local_scores, local_cat_scores = {}, {}

    def _score_one(spec_packs, cand_feats):
        cand_b = _to_dev(
            {
                k: torch.from_numpy(np.stack([c[k] for c in cand_feats], axis=0))
                if isinstance(cand_feats[0][k], np.ndarray)
                else torch.tensor([c[k] for c in cand_feats], dtype=torch.long)
                for k in ("n_atoms", "atom_z", "atom_f", "bond", "spd", "n_cleave", "cleave_mass", "cleave_f", "cleave_ep", "fp")
            },
            device,
        )
        C = len(cand_feats)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            hc, cm, am, clm = model.encode_candidates(cand_b)
            acc = torch.zeros(C, dtype=torch.float32, device=device)
            for sp in spec_packs:
                sp_b = {k: torch.from_numpy(v).unsqueeze(0).to(device, non_blocking=True) for k, v in sp.items()}
                hs, sm, ps0, fpl = model.encode_spectra(sp_b)
                lg, _, _ = model.score_encoded(hs, sm, ps0, fpl, sp_b, hc, cm, am, clm, cand_b["cleave_mass"], cand_b["fp"], repeat_c=C)
                acc += lg.float()
        return (acc / len(spec_packs)).cpu().numpy()

    for gid, _, recs, cands in my_groups:
        cf = [featurize_candidate(csmi) for _, csmi in cands]
        mw = cf[0]["exact_mw"]
        local_scores[gid] = _score_one(_make_spec_chunks(recs, mw), cf)
        if with_adduct_breakdown:
            by_ac: dict[str, list] = collections.defaultdict(list)
            for r in recs:
                ad = norm_adduct(r[4])
                by_ac["neg" if ad in NEG_ADDUCTS else ("na_k" if ad in NA_ADDUCTS else "pos")].append(r)
            local_cat_scores[gid] = {ac: _score_one(_make_spec_chunks(sr, mw), cf) for ac, sr in by_ac.items()}

    if world_size > 1:
        g_sc = [None] * world_size if rank == 0 else None
        g_cat = [None] * world_size if rank == 0 else None
        dist.gather_object(local_scores, g_sc, dst=0)
        dist.gather_object(local_cat_scores, g_cat, dst=0)
        if rank != 0:
            return {}, {}
        all_sc, all_cat = {}, {}
        for d in g_sc:
            all_sc.update(d)
        for d in g_cat:
            all_cat.update(d)
        return all_sc, all_cat
    return local_scores, local_cat_scores


def summarize_scores(groups, scores_map, mode_map=None, cat_scores_map=None) -> dict[str, Any]:
    mrrs, r1s = [], []
    by_mode = collections.defaultdict(lambda: [[], []])
    by_ac = collections.defaultdict(lambda: [[], []])
    for gid, _, _, _ in groups:
        sc = scores_map.get(gid)
        if sc is None or len(sc) < 2:
            continue
        rk = 1 + int(np.sum(sc[1:] >= float(sc[0])))
        rr, r1 = 1.0 / rk, (1.0 if rk == 1 else 0.0)
        mrrs.append(rr)
        r1s.append(r1)
        if mode_map is not None and gid in mode_map:
            by_mode[mode_map[gid]][0].append(rr)
            by_mode[mode_map[gid]][1].append(r1)
        if cat_scores_map is not None and gid in cat_scores_map:
            for ac, csc in cat_scores_map[gid].items():
                if len(csc) >= 2:
                    rk_c = 1 + int(np.sum(csc[1:] >= float(csc[0])))
                    by_ac[ac][0].append(1.0 / rk_c)
                    by_ac[ac][1].append(1.0 if rk_c == 1 else 0.0)
    out: dict[str, Any] = {"n": len(mrrs), "mrr": round(float(np.mean(mrrs)), 5), "r1": round(float(np.mean(r1s)), 5)}
    if mode_map is not None:
        out["by_mode"] = {k: {"n": len(v[0]), "mrr": round(float(np.mean(v[0])), 5), "r1": round(float(np.mean(v[1])), 5)} for k, v in sorted(by_mode.items()) if v[0]}
        if cat_scores_map is not None:
            out["by_adduct_group"] = {k: {"n": len(v[0]), "mrr": round(float(np.mean(v[0])), 5), "r1": round(float(np.mean(v[1])), 5)} for k, v in sorted(by_ac.items()) if v[0]}
    return out


def evaluate_all_ddp(model, dc, device, rank, world_size, with_breakdown=False, vg_foldk_enveda_np=None):
    s_neg, _ = score_panel_ddp(model, dc["vg_neg"], device, rank, world_size)
    s_na, _ = score_panel_ddp(model, dc["vg_na"], device, rank, world_size)
    s_pos, _ = score_panel_ddp(model, dc["vg_pos"], device, rank, world_size)
    s_enp, cat_enp = score_panel_ddp(model, dc["vg_enveda_np"], device, rank, world_size, with_adduct_breakdown=with_breakdown)
    if rank != 0:
        return None, None
    ev_neg = summarize_scores(dc["vg_neg"], s_neg)
    ev_na = summarize_scores(dc["vg_na"], s_na)
    ev_pos = summarize_scores(dc["vg_pos"], s_pos)
    ev_enp = summarize_scores(dc["vg_enveda_np"], s_enp, mode_map=dc["vg_enveda_modes"], cat_scores_map=cat_enp if with_breakdown else None)
    if vg_foldk_enveda_np is not None:
        ev_foldk_enp = summarize_scores(vg_foldk_enveda_np, s_enp, mode_map=dc["vg_enveda_modes"], cat_scores_map=cat_enp if with_breakdown else None)
    else:
        ev_foldk_enp = ev_enp
    comp = round(0.55 * ev_neg["mrr"] + 0.25 * ev_na["mrr"] + 0.20 * ev_pos["mrr"], 5)
    return {
        "comp_mrr": comp, "neg_np": ev_neg, "na_k": ev_na, "pos_np": ev_pos,
        "val_foldk_enveda_np": ev_foldk_enp, "val_enveda_np": ev_enp,
    }, {
        "neg_np": s_neg, "na_k": s_na, "pos_np": s_pos, "val_enveda_np": s_enp, "val_enveda_np_by_cat": cat_enp,
    }


def run_3paradigm_ensemble(dc, xc_preds: dict[str, Any], val_fold: int = 0) -> dict[str, Any] | None:
    ice_fold_dir = ICEBERG_DIR.parent / f"fold{val_fold}"
    gl_p = ice_fold_dir / f"val_preds_glacier_fold{val_fold}.pkl"
    ic_p = ice_fold_dir / f"val_preds_iceberg_fold{val_fold}.pkl"
    if not (gl_p.exists() and ic_p.exists()):
        return None

    sys.path.insert(0, "/workspace/casmi26/src/models")
    import train_iceberg_posneg as tip
    ice_runner = tip.setup_iceberg_env()

    with open(gl_p, "rb") as f:
        cache_gl = pickle.load(f)
    with open(ic_p, "rb") as f:
        cache_ic = pickle.load(f)

    def _extract(groups):
        gl_m, ic_m = {}, {}
        for gid, _, recs, cands in groups:
            q_preps = []
            for rec in recs:
                _, _, _, _, ad, ce, instr, _, peaks, _ = rec
                qm, qp = ice_runner.prep_query(peaks[:, 0].astype(np.float64), peaks[:, 1].astype(np.float64), ice_runner.FLOOR, ice_runner.TOPK, ice_runner.POWER, ice_runner.ENTW)
                if len(qm) > 0:
                    q_preps.append((ad, instr, ce, qm, qp))
            if not q_preps:
                continue
            sg, si = [], []
            for _, csmi in cands:
                gg = [float(ice_runner.entropy_sim(qm, qp, cache_gl[(csmi, ad, instr, ce)][0], cache_gl[(csmi, ad, instr, ce)][1], ice_runner.TOL, ice_runner.PPM)) for ad, instr, ce, qm, qp in q_preps if (csmi, ad, instr, ce) in cache_gl]
                ii = [float(ice_runner.entropy_sim(qm, qp, cache_ic[(csmi, ad, instr, ce)][0], cache_ic[(csmi, ad, instr, ce)][1], ice_runner.TOL, ice_runner.PPM)) for ad, instr, ce, qm, qp in q_preps if (csmi, ad, instr, ce) in cache_ic]
                sg.append(float(np.mean(gg)) if gg else np.nan)
                si.append(float(np.mean(ii)) if ii else np.nan)
            gl_m[gid], ic_m[gid] = np.asarray(sg, dtype=np.float64), np.asarray(si, dtype=np.float64)
        return gl_m, ic_m

    panels = [("neg_np", dc["vg_neg"], None), ("na_k", dc["vg_na"], None), ("pos_np", dc["vg_pos"], None), ("val_enveda_np", dc["vg_enveda_np"], dc["vg_enveda_modes"])]
    fwd = {name: _extract(grps) for name, grps, _ in panels}

    def _z(v):
        fin = np.isfinite(v)
        if fin.sum() < 2:
            return np.zeros_like(v)
        return np.where(fin, (v - float(v[fin].mean())) / max(float(v[fin].std()), 1e-6), 0.0)

    def _sig(x, t=3.0):
        return 1.0 / (1.0 + np.exp(-np.clip(x / t, -20.0, 20.0)))

    def _eval(wg, wi, wx, mode="zscore", temp=3.0):
        out = {}
        for name, grps, mmap in panels:
            gl_m, ic_m = fwd[name]
            xc_m = xc_preds[name]
            blend = {}
            for gid, _, _, _ in grps:
                if gid not in gl_m or gid not in xc_m:
                    continue
                vg, vi, vx = gl_m[gid], ic_m[gid], xc_m[gid].astype(np.float64)
                if mode == "zscore":
                    blend[gid] = wg * _z(vg) + wi * _z(vi) + wx * _z(vx)
                else:
                    bx = _sig(vx, temp)
                    sc, wt = np.zeros_like(vx), np.zeros_like(vx)
                    for w, arr in ((wg, vg), (wi, vi), (wx, bx)):
                        if w > 0:
                            ok = np.isfinite(arr)
                            sc = np.where(ok, sc + w * np.where(ok, arr, 0.0), sc)
                            wt = np.where(ok, wt + w, wt)
                    blend[gid] = np.where(wt > 0, sc / np.maximum(wt, 1e-6), -1.0)
            out[name] = summarize_scores(grps, blend, mode_map=mmap)
        out["comp_mrr"] = round(0.55 * out["neg_np"]["mrr"] + 0.25 * out["na_k"]["mrr"] + 0.20 * out["pos_np"]["mrr"], 5)
        out["weights"] = {"glacier": wg, "iceberg": wi, "isomercross": wx, "mode": mode}
        return out

    grid = [
        ("gl50_ic50_xc0_raw", 0.50, 0.50, 0.00, "raw"),
        ("gl70_ic30_xc0_raw", 0.70, 0.30, 0.00, "raw"),
        ("gl0_ic0_xc100_raw", 0.00, 0.00, 1.00, "raw"),
        ("gl45_ic30_xc25_raw", 0.45, 0.30, 0.25, "raw"),
        ("gl50_ic30_xc20_raw", 0.50, 0.30, 0.20, "raw"),
        ("gl55_ic30_xc15_raw", 0.55, 0.30, 0.15, "raw"),
        ("gl50_ic50_xc0_z", 0.50, 0.50, 0.00, "zscore"),
        ("gl50_ic40_xc10_z", 0.50, 0.40, 0.10, "zscore"),
        ("gl55_ic35_xc10_z", 0.55, 0.35, 0.10, "zscore"),
        ("gl52_ic36_xc12_z", 0.52, 0.36, 0.12, "zscore"),
        ("gl55_ic33_xc12_z", 0.55, 0.33, 0.12, "zscore"),
        ("gl60_ic28_xc12_z", 0.60, 0.28, 0.12, "zscore"),
        ("gl55_ic30_xc15_z", 0.55, 0.30, 0.15, "zscore"),
        ("gl50_ic35_xc15_z", 0.50, 0.35, 0.15, "zscore"),
        ("gl50_ic32_xc18_z", 0.50, 0.32, 0.18, "zscore"),
        ("gl45_ic35_xc20_z", 0.45, 0.35, 0.20, "zscore"),
        ("gl50_ic30_xc20_z", 0.50, 0.30, 0.20, "zscore"),
        ("gl45_ic30_xc25_z", 0.45, 0.30, 0.25, "zscore"),
        ("gl40_ic30_xc30_z", 0.40, 0.30, 0.30, "zscore"),
        ("gl33_ic33_xc34_z", 0.33, 0.33, 0.34, "zscore"),
    ]
    return {tag: _eval(wg, wi, wx, m) for tag, wg, wi, wx, m in grid}


@torch.no_grad()
def benchmark_inference_1gpu(model: IsomerCrossPro, dc, device: torch.device, n_mols: int = 400, n_cands: int = 25) -> dict[str, Any]:
    model.eval()
    groups = (dc["vg_neg"] + dc["vg_pos"] + dc["vg_na"] + dc["vg_enveda_np"])[:n_mols]
    all_smis = list({csmi for g in groups for _, csmi in g[3]})
    featurize_candidate.cache_clear()
    sample_smis = all_smis[: min(1000, len(all_smis))]
    t_f0 = time.time()
    cached_feats = [featurize_candidate(s) for s in sample_smis]
    ms_per_mol = 1000.0 * (time.time() - t_f0) / max(len(sample_smis), 1)

    queries = []
    for i in range(n_mols):
        g = groups[i % len(groups)]
        cf = [cached_feats[(i * 7 + j) % len(cached_feats)] for j in range(n_cands)]
        queries.append((_make_spec_chunks(g[2], cf[0]["exact_mw"])[0], cf))

    bs_q = 8
    def _run_batch(qs):
        sp_b = {k: torch.from_numpy(np.stack([q[0][k] for q in qs])).to(device, non_blocking=True) for k in qs[0][0]}
        flat_c = [c for q in qs for c in q[1]]
        cand_b = _to_dev(
            {
                k: torch.from_numpy(np.stack([c[k] for c in flat_c], axis=0))
                if isinstance(flat_c[0][k], np.ndarray)
                else torch.tensor([c[k] for c in flat_c], dtype=torch.long)
                for k in ("n_atoms", "atom_z", "atom_f", "bond", "spd", "n_cleave", "cleave_mass", "cleave_f", "cleave_ep", "fp")
            },
            device,
        )
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = model(sp_b, cand_b, n_cands=n_cands)

    _run_batch(queries[:bs_q])
    torch.cuda.synchronize(device)
    t0 = time.time()
    for i in range(0, n_mols, bs_q):
        _run_batch(queries[i : i + bs_q])
    torch.cuda.synchronize(device)
    dt_gpu = time.time() - t0
    pairs = n_mols * n_cands
    return {
        "gpu_name": torch.cuda.get_device_name(device), "n_mols": n_mols, "n_cands": n_cands, "total_pairs": pairs,
        "cold_featurize_ms_per_mol": round(ms_per_mol, 3), "gpu_forward_s_1gpu": round(dt_gpu, 3),
        "pairs_per_sec_1gpu": round(pairs / max(dt_gpu, 1e-6), 1),
        "est_t4_400x25_e2e_s": round(dt_gpu * 5.5 + (pairs * ms_per_mol / 1000.0) / 4.0, 2),
    }


# ---------------------------------------------------------------------------
# 5. Losses, EMA, & Main 4-GPU DDP Training Loop
# ---------------------------------------------------------------------------
def update_ema(ema_model: nn.Module, raw_model: nn.Module, step: int, max_decay: float = 0.995):
    decay = min(max_decay, (1.0 + step) / (10.0 + step))
    with torch.no_grad():
        for ep, mp in zip(ema_model.parameters(), raw_model.parameters()):
            ep.mul_(decay).add_(mp, alpha=1.0 - decay)


def compute_total_loss(logits, cand_valid, fp_logits, true_fp, s_swap, u_pos, v_pos):
    # 1. Masked 8-way label-smoothed listwise CE + pairwise margin loss
    lg = logits.float()
    log_p = F.log_softmax(lg.masked_fill(~cand_valid, -1e9), dim=-1)
    n_val = cand_valid.sum(dim=-1, keepdim=True).clamp(min=2).float()
    tgt = torch.zeros_like(log_p)
    tgt[:, 0] = 0.98
    tgt = tgt + (0.02 / n_val) * cand_valid.float()
    ce = -(tgt * log_p.masked_fill(~cand_valid, 0.0)).sum(dim=-1).mean()
    neg_m = cand_valid[:, 1:].float()
    pair = (F.softplus(-(lg[:, :1] - lg[:, 1:])) * neg_m).sum() / neg_m.sum().clamp(min=1.0)
    rank_loss = ce + 0.25 * pair

    # 2. Dense Spec->FP BCE supervision (2,215 bits per query)
    fp_loss = F.binary_cross_entropy_with_logits(fp_logits.float(), true_fp.float())

    # 3. Symmetric spectrum-swap debiasing (cancels candidate-only bias b(cand)!)
    sym_loss = F.softplus(-(lg[:, 0] - s_swap.float())).mean()

    # 4. In-batch symmetric bilinear InfoNCE (u_cand <-> v_spec)
    sim = (u_pos.float() @ v_pos.float().T) / 0.07
    labels = torch.arange(sim.shape[0], device=sim.device)
    nce_loss = 0.5 * (F.cross_entropy(sim, labels) + F.cross_entropy(sim.T, labels))

    return rank_loss + 4.0 * fp_loss + 0.50 * sym_loss + 0.30 * nce_loss, rank_loss, fp_loss, sym_loss


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--val-fold", type=int, default=0)
    p.add_argument("--exclude-enveda-np", action="store_true", default=True)
    p.add_argument("--no-exclude-enveda-np", dest="exclude_enveda_np", action="store_false")
    p.add_argument("--use-massbank", action="store_true", default=True)
    p.add_argument("--no-massbank", dest="use_massbank", action="store_false")
    p.add_argument("--cache-path", type=str, default="")
    p.add_argument("--cleanup-cache", action="store_true", default=False, help="Delete out-dir data_cache_fold{k}.pkl after run")
    p.add_argument("--max-heavy-atoms", type=int, default=68)
    p.add_argument("--max-targ-peaks", type=int, default=128)
    p.add_argument("--val-neg-groups", type=int, default=350)
    p.add_argument("--val-na-groups", type=int, default=200)
    p.add_argument("--val-pos-groups", type=int, default=250)
    p.add_argument("--epochs", type=int, default=32)
    p.add_argument("--steps-per-epoch", type=int, default=350)
    p.add_argument("--eval-every", type=int, default=2)
    p.add_argument("--batch-queries", type=int, default=16)
    p.add_argument("--n-cands", type=int, default=8)
    p.add_argument("--lr", type=float, default=3.5e-4)
    p.add_argument("--wd", type=float, default=0.02)
    p.add_argument("--ema-decay", type=float, default=0.995)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--bucket-probs", type=str, default="0.26,0.12,0.20,0.14,0.22,0.06")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--out-dir", type=str, default="")
    args = p.parse_args()

    ws = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    lrank = int(os.environ.get("LOCAL_RANK", "0"))
    if ws > 1:
        torch.cuda.set_device(lrank)
        dist.init_process_group("nccl", init_method="env://", timeout=datetime.timedelta(minutes=30))
    device = torch.device(f"cuda:{lrank}" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    random.seed(SEED + rank + args.val_fold * 101)
    np.random.seed(SEED + rank + args.val_fold * 101)
    torch.manual_seed(SEED + rank + args.val_fold * 101)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED + rank + args.val_fold * 101)

    out_dir = Path(args.out_dir) if args.out_dir else (OUT_DIR.parent / f"fold{args.val_fold}")
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"[init] IsomerCross-Pro v2 (Zero-Shortcut) | fold={args.val_fold} | exclude_enveda_np={args.exclude_enveda_np} | "
            f"ws={ws} | {torch.cuda.get_device_name(device)}",
            flush=True,
        )
    if ws > 1:
        dist.barrier()

    # Resolve / build leak-free fold-k data cache on Rank 0 if not present
    if args.cache_path:
        cache_path = Path(args.cache_path)
    elif args.val_fold == 0 and args.exclude_enveda_np and CACHE_PATH.exists():
        cache_path = CACHE_PATH
    else:
        cache_path = out_dir / f"data_cache_fold{args.val_fold}.pkl"

    t0 = time.time()
    dc = None
    if rank == 0 and not cache_path.exists():
        sys.path.insert(0, "/workspace/casmi26/src/models")
        import train_glacier_posneg as _tg
        import train_iceberg_posneg as _ti

        ice_runner = _ti.setup_iceberg_env()
        dc = _tg.prepare_all_data(_ti._DataPrepRunnerAdapter(ice_runner), args)
        tmp_cache = cache_path.with_suffix(".tmp.pkl")
        with open(tmp_cache, "wb") as f:
            pickle.dump(dc, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_cache, cache_path)
        print(
            f"[data] Built & cached leak-free Fold-{args.val_fold} dataset to {cache_path} "
            f"({cache_path.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.1f}s",
            flush=True,
        )
    if ws > 1:
        dist.barrier()
    if dc is None:
        gc.disable()
        with open(cache_path, "rb") as f:
            dc = pickle.load(f)
        gc.freeze()
        gc.enable()
    else:
        gc.freeze()

    audit = dict(dc.get("audit", {}))
    assert int(audit.get("val_fold", args.val_fold)) == args.val_fold, (
        f"Cache val_fold={audit.get('val_fold')} != --val-fold={args.val_fold}"
    )

    vg_foldk_enveda_np = None
    if rank == 0:
        sys.path.insert(0, "/workspace/casmi26/src/models")
        import train_iceberg_posneg as _ti

        vg_foldk_enveda_np, foldk_enp_audit = _ti.build_foldk_enveda_np_subset(
            vg_enveda_np=dc["vg_enveda_np"],
            val_fold=args.val_fold,
            train_records=dc["train_records"],
        )
        audit["val_foldk_enveda_np_audit"] = foldk_enp_audit
        print(
            f"[data] Loaded {cache_path.name} in {time.time() - t0:.1f}s | train={len(dc['train_records']):,} | "
            f"val_fold{args.val_fold}_enveda_np n={len(vg_foldk_enveda_np)} "
            f"(leaks: raw={foldk_enp_audit['leak_foldk_raw']}, canon={foldk_enp_audit['leak_foldk_canon']}, "
            f"enp_sub={foldk_enp_audit['leak_foldk_enveda_np']})",
            flush=True,
        )

    model = IsomerCrossPro().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    if rank == 0:
        print(f"[model] Params={n_params:,} ({n_params / 1e6:.2f}M) | fp16_est={n_params * 2 / 1e6:.1f} MB", flush=True)

    ema_model = copy.deepcopy(model).eval()
    for pe in ema_model.parameters():
        pe.requires_grad_(False)
    ddp_model = DDP(model, device_ids=[lrank], find_unused_parameters=False) if ws > 1 else model

    epochs = 1 if args.smoke else args.epochs
    steps_per_epoch = 5 if args.smoke else args.steps_per_epoch
    ds = IsomerCrossDataset(
        dc["train_records"], dc["idx_by_bucket"], dc["cdf_by_bucket"], dc["train_isomers"],
        bucket_probs=[float(x) for x in args.bucket_probs.split(",")],
        n_cands=args.n_cands, batch_queries=args.batch_queries, steps_per_epoch=steps_per_epoch,
        rank=rank, world_size=ws, base_seed=SEED + args.val_fold * 1337,
    )
    loader = DataLoader(ds, batch_size=None, num_workers=args.num_workers, pin_memory=True, prefetch_factor=2 if args.num_workers > 0 else None, persistent_workers=(args.num_workers > 0 and not args.smoke))

    total_steps = epochs * steps_per_epoch
    warmup_steps = min(steps_per_epoch, max(1, total_steps // 20))
    opt = torch.optim.AdamW(ddp_model.parameters(), lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: float(s + 1) / float(warmup_steps) if s < warmup_steps else 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (s - warmup_steps) / max(1, total_steps - warmup_steps)))),
    )

    ckpt_path = out_dir / f"isomercross_pro_fold{args.val_fold}_fp16.pt"
    preds_path = out_dir / f"val_preds_isomercross_fold{args.val_fold}.pkl"
    history, best_comp, best_epoch, global_step = [], -1.0, 0, 0
    t_train = time.time()

    for ep in range(1, epochs + 1):
        ds.set_epoch(ep)
        ddp_model.train()
        ep_l, ep_r, ep_f, ep_s, ep_acc, n_st = 0.0, 0.0, 0.0, 0.0, 0.0, 0
        t_ep = time.time()
        for step_i, (spec_cpu, cand_cpu, cvalid_cpu) in enumerate(loader):
            if step_i >= steps_per_epoch:
                break
            spec_b, cand_b = _to_dev(spec_cpu, device), _to_dev(cand_cpu, device)
            cvalid_b = cvalid_cpu.to(device, non_blocking=True)
            true_fp = cand_b["fp"][0::args.n_cands]

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, fp_lg, s_swap, u_pos, v_pos = ddp_model(spec_b, cand_b, n_cands=args.n_cands, return_aux=True)
            loss, r_l, f_l, s_l = compute_total_loss(logits, cvalid_b, fp_lg, true_fp, s_swap, u_pos, v_pos)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), 1.0)
            opt.step()
            sched.step()
            global_step += 1
            update_ema(ema_model, model, global_step, max_decay=args.ema_decay)

            with torch.no_grad():
                ep_acc += float((logits.masked_fill(~cvalid_b, -1e9).argmax(dim=-1) == 0).float().mean().item())
                ep_l += float(loss.item())
                ep_r += float(r_l.item())
                ep_f += float(f_l.item())
                ep_s += float(s_l.item())
                n_st += 1

        dt_ep = time.time() - t_ep
        if rank == 0:
            print(
                f"[ep {ep:02d}/{epochs:02d}] tot={ep_l/n_st:.4f} rank={ep_r/n_st:.4f} fp={ep_f/n_st:.4f} sym={ep_s/n_st:.4f} | "
                f"tr_r1={ep_acc/n_st:.4f} | lr={sched.get_last_lr()[0]:.2e} | {dt_ep:.1f}s ({dt_ep/n_st*1000:.0f} ms/st)",
                flush=True,
            )

        if args.smoke:
            ev, _ = evaluate_all_ddp(ema_model, dc, device, rank, ws, vg_foldk_enveda_np=vg_foldk_enveda_np)
            if rank == 0:
                print(
                    f"[smoke] PASS! comp={ev['comp_mrr']:.5f} | neg={ev['neg_np']['mrr']:.5f} | na={ev['na_k']['mrr']:.5f} | "
                    f"pos={ev['pos_np']['mrr']:.5f} | fold{args.val_fold}_enp={ev['val_foldk_enveda_np']['mrr']:.5f} | enp={ev['val_enveda_np']['mrr']:.5f}",
                    flush=True,
                )
            break

        if ep % args.eval_every == 0 or ep == epochs:
            t_ev = time.time()
            ev, _ = evaluate_all_ddp(ema_model, dc, device, rank, ws, vg_foldk_enveda_np=vg_foldk_enveda_np)
            if rank == 0:
                history.append({"epoch": ep, "train_loss": round(ep_l / n_st, 5), "rank_loss": round(ep_r / n_st, 5), "fp_bce": round(ep_f / n_st, 5), "train_r1": round(ep_acc / n_st, 5), "eval_s": round(time.time() - t_ev, 1), **ev})
                mark = ""
                if ev["comp_mrr"] > best_comp:
                    best_comp, best_epoch = ev["comp_mrr"], ep
                    mark = " *BEST*"
                    torch.save(
                        {
                            "val_fold": int(args.val_fold),
                            "exclude_enveda_np": bool(args.exclude_enveda_np),
                            "config": model.cfg,
                            "state_dict": {k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu()) for k, v in ema_model.state_dict().items()},
                            "epoch": int(best_epoch),
                            "comp_mrr": float(best_comp),
                            "metrics": ev,
                        },
                        ckpt_path,
                    )
                print(
                    f"  [eval ep {ep:02d}] comp={ev['comp_mrr']:.5f} | neg_np={ev['neg_np']['mrr']:.5f} (r1={ev['neg_np']['r1']:.4f}) | "
                    f"na_k={ev['na_k']['mrr']:.5f} (r1={ev['na_k']['r1']:.4f}) | pos_np={ev['pos_np']['mrr']:.5f} (r1={ev['pos_np']['r1']:.4f}) | "
                    f"val_fold{args.val_fold}_enp={ev['val_foldk_enveda_np']['mrr']:.5f} (r1={ev['val_foldk_enveda_np']['r1']:.4f}, n={ev['val_foldk_enveda_np']['n']}) | "
                    f"all_enp={ev['val_enveda_np']['mrr']:.5f} ({time.time()-t_ev:.1f}s){mark}",
                    flush=True,
                )

    if not args.smoke:
        if ws > 1:
            dist.barrier()
        if rank == 0:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            bad = sum((~torch.isfinite(v.float())).sum().item() for v in ckpt["state_dict"].values() if v.is_floating_point())
            assert bad == 0, f"Found {bad} NaN/Inf values in saved checkpoint {ckpt_path}!"
            ema_model.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in ckpt["state_dict"].items()})
        if ws > 1:
            for pm in ema_model.parameters():
                dist.broadcast(pm.data, src=0)
            dist.barrier()

        final_eval, final_preds = evaluate_all_ddp(ema_model, dc, device, rank, ws, with_breakdown=True, vg_foldk_enveda_np=vg_foldk_enveda_np)
        if rank == 0:
            with open(preds_path, "wb") as f:
                pickle.dump(final_preds, f, protocol=pickle.HIGHEST_PROTOCOL)

            ens_res = run_3paradigm_ensemble(dc, final_preds, val_fold=args.val_fold)
            if ens_res is not None:
                print("\n[ensemble] Computing 3-Paradigm Ensemble (GLACIER + ICEBERG + IsomerCross-Pro)...", flush=True)
                for tag, r in ens_res.items():
                    print(
                        f"  {tag:20s} | comp={r['comp_mrr']:.5f} | neg={r['neg_np']['mrr']:.5f} (r1={r['neg_np']['r1']:.4f}) | "
                        f"na={r['na_k']['mrr']:.5f} (r1={r['na_k']['r1']:.4f}) | pos={r['pos_np']['mrr']:.5f} (r1={r['pos_np']['r1']:.4f}) | "
                        f"enp={r['val_enveda_np']['mrr']:.5f} (r1={r['val_enveda_np']['r1']:.4f})",
                        flush=True,
                    )
            else:
                print(f"\n[ensemble] Skipped 3-paradigm blend (no cached GLACIER/ICEBERG val_preds for fold {args.val_fold}).", flush=True)

            bench = benchmark_inference_1gpu(ema_model, dc, device, n_mols=400, n_cands=25)
            ckpt_mb = round(ckpt_path.stat().st_size / 1e6, 2)
            summary = {
                "model": "IsomerCross-Pro", "val_fold": int(args.val_fold), "exclude_enveda_np": bool(args.exclude_enveda_np),
                "params": n_params, "ckpt_path": str(ckpt_path), "ckpt_size_mb": ckpt_mb,
                "best_epoch": best_epoch, "train_time_s": round(time.time() - t_train, 1),
                "audit": audit,
                "standalone_best": final_eval, "ensemble_3paradigm": ens_res, "benchmark_1gpu": bench, "history": history,
            }
            (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print(
                f"\n[done] fold={args.val_fold} | ckpt={ckpt_mb} MB | best_ep={best_epoch} | "
                f"standalone comp={final_eval['comp_mrr']:.5f} | "
                f"val_fold{args.val_fold}_enp={final_eval['val_foldk_enveda_np']['mrr']:.5f} "
                f"(r1={final_eval['val_foldk_enveda_np']['r1']:.4f}, n={final_eval['val_foldk_enveda_np']['n']}) | "
                f"all_enp={final_eval['val_enveda_np']['mrr']:.5f}",
                flush=True,
            )
            print(f"[bench] {json.dumps(bench)}", flush=True)

    if ws > 1:
        dist.barrier()
    if rank == 0 and args.cleanup_cache and cache_path.exists() and cache_path.parent.resolve() == out_dir.resolve():
        cache_mb = cache_path.stat().st_size / 1e6
        cache_path.unlink()
        print(f"[cleanup] Removed temporary cache {cache_path} ({cache_mb:.1f} MB)", flush=True)

    if ws > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
