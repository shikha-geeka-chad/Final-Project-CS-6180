#!/usr/bin/env python3
"""Paradigm 5 — All-Polarity FIORA-PosNeg (Bond-Cleavage Edge-Attention GNN Forward Model).

100% NIST-free, 100% leak-free Fold-0 training from scratch on clean train.parquet +
non-CASMI MassBank spectra (~1.13M spectra across 213k molecules, zero Fold-0 raw/canon
leaks, zero enveda-np-examples leaks).

Pure PyTorch (ZERO torch_geometric / DGL / dill dependencies), < 25 MB fp16 checkpoint,
~1-2 ms/mol inference on T4, genuinely orthogonal to:
  - Paradigm 1: GLACIER-PosNeg (binned Graphormer + LinSATNet)
  - Paradigm 2: ICEBERG 2.1-PosNeg (recursive FragGNN DAG + IntenGNN)
  - Paradigm 3: IsomerCross-Pro (bi-directional peak<->graph cross-attention)
  - Paradigm 4: Spec2FP-Pro / DreaMS-FP-Pro (spectral-to-fingerprint encoders)

Key All-Polarity & Bond-Cleavage Physics Design:
  1. Fast O(N) bitmask bond-cleavage enumerator (~1.2 ms/mol, zero truncation up to 96
     heavy atoms): intact precursor + ALL 1-bond acyclic cleavages (both sides) +
     2-bond ring-opening cleavages (retro-Diels-Alder / cross-ring sugar cleavages) +
     2-bond bridge-bridge & labile 3-bond bridge x ring cleavages (K <= 192 events).
  2. 22 physically atom-gated exact-mass ion channels per cleavage event across ALL 10+
     CASMI26 adducts (pos + neg + metal-retaining Na+/K+ H-rearrangements & neutral losses,
     formate/chloride/ammonium/dehydrated adducts, plus 11 concerted neutral losses).
  3. 8-layer FIORA Hybrid Edge-Attention GNN (updating BOTH atom states & bond states
     with FiLM spectrum conditioning + interleaved global SPD attention + FIORA layer
     stacking) -> FIORA v1.0 subgraph pooling + differentiable Stevenson's Rule charge-
     affinity pooling + cleaved-bond endpoint readout -> 3-layer Cleavage Competition
     Transformer -> global FIORA ion-current softmax over all valid (K x 22) exact masses.
  4. Zero-binning exact-mass differentiable spectral loss (3 mDa single-linkage coalescing
     + exact +/-15 ppm / +/-0.015 Da weighted sqrt-cosine + exact spectral entropy JS loss
     + precursor survival calibration) + hard same-formula isomer contrastive CE loss.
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
import re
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
MAX_ATOMS_CAP = 96
MAX_CLEAVE = 192
N_CHANNELS = 22

ADDUCT_LIST = [
    "[M+H]+", "[M-H]-", "[M+Na]+", "[M+CHO2]-", "[M+NH4]+",
    "[M+Cl]-", "[M+K]+", "[M-H2O+H]+", "[M-H4O2+H]+", "[M-H2O-H]-",
    "[M+C2H4O2-H]-",
]
ADDUCT_TO_ID = {a: i for i, a in enumerate(ADDUCT_LIST)}
ADDUCT_ALIAS = {
    "[M-H-H2O]-": "[M-H2O-H]-",
    "[M+CH2O2-H]-": "[M+CHO2]-",
    "[M+FA-H]-": "[M+CHO2]-",
    "[M+HCOO]-": "[M+CHO2]-",
    "[M+H-H2O]+": "[M-H2O+H]+",
    "[M-2H2O+H]+": "[M-H4O2+H]+",
    "[M+H-2H2O]+": "[M-H4O2+H]+",
    "[M+Ac-H]-": "[M+C2H4O2-H]-",
}
ADDUCT_SHIFT = {
    "[M+H]+": 1.00727646662,
    "[M-H]-": -1.00727646662,
    "[M+Na]+": 22.989218,
    "[M+CHO2]-": 44.998201,
    "[M+NH4]+": 18.033823,
    "[M+Cl]-": 34.969402,
    "[M+K]+": 38.963158,
    "[M-H2O+H]+": -17.003288,
    "[M-H4O2+H]+": -35.013853,
    "[M-H2O-H]-": -19.018940,
    "[M+C2H4O2-H]-": 59.013851,
}
NEG_ADDUCTS = {"[M-H]-", "[M+Cl]-", "[M-H2O-H]-", "[M+CHO2]-", "[M+C2H4O2-H]-"}
NA_ADDUCTS = {"[M+Na]+", "[M+K]+"}
INST_TO_ID = {"QTOF": 0, "Orbitrap": 1}

ATOM_Z_MAP = {6: 0, 7: 1, 8: 2, 9: 3, 15: 4, 16: 5, 17: 6, 35: 7, 53: 8, 5: 9, 14: 10, 34: 11}
MONO_MASS = {
    1: 1.00782503223, 5: 11.00930536, 6: 12.0000000, 7: 14.00307400443,
    8: 15.99491461957, 9: 18.99840316273, 14: 27.97692653465,
    15: 30.97376199842, 16: 31.9720711744, 17: 34.968852682,
    34: 79.9165218, 35: 78.9183376, 53: 126.9044719,
}

# 11 concerted neutral-loss masses (Da)
REARR_DM = np.array([
    18.010564684,  # -H2O
    36.021129368,  # -2H2O
    27.994914620,  # -CO
    43.989829240,  # -CO2
    17.026549101,  # -NH3
    42.010564684,  # -CH2CO
    32.026214748,  # -CH3OH
    46.005479304,  # -HCOOH
    162.05282342,  # -C6H10O5 (hexose)
    79.956815000,  # -SO3
    35.976677714,  # -HCl
], dtype=np.float64)

CACHE_PATH = Path("/workspace/casmi26/checkpoints/glacier_posneg/fold0/data_cache_fold0.pkl")
ICEBERG_DIR = Path("/workspace/casmi26/checkpoints/iceberg_posneg/fold0")
ISOMERCROSS_DIR = Path("/workspace/casmi26/checkpoints/isomercross_pro/fold0")
OUT_DIR = Path("/workspace/casmi26/checkpoints/fiora_posneg/fold0")


def norm_adduct(ad: str) -> str:
    ad = ADDUCT_ALIAS.get(str(ad).strip(), str(ad).strip())
    return ad if ad in ADDUCT_TO_ID else "[M+H]+"


def _build_adduct_channel_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute exact (11, 22) channel mass offsets & adduct metadata for GPU."""
    offs = np.zeros((len(ADDUCT_LIST), N_CHANNELS), dtype=np.float64)
    is_metal_arr = np.zeros(len(ADDUCT_LIST), dtype=np.bool_)
    ad_shift_arr = np.zeros(len(ADDUCT_LIST), dtype=np.float64)
    h5 = np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=np.float64) * H_MASS
    h3 = np.array([-1.0, 0.0, 1.0], dtype=np.float64) * H_MASS
    for i, ad in enumerate(ADDUCT_LIST):
        is_neg = ad in NEG_ADDUCTS
        is_met = ad in NA_ADDUCTS
        base = -PROTON_MASS if is_neg else PROTON_MASS
        ad_sh = ADDUCT_SHIFT[ad]
        is_metal_arr[i] = is_met
        ad_shift_arr[i] = ad_sh
        if is_met:
            offs[i, 0:5] = ad_sh + h5
            offs[i, 5:8] = base + h3
            offs[i, 8:19] = ad_sh - REARR_DM
            offs[i, 19:22] = base - np.array([18.010564684, 27.994914620, 43.989829240])
        else:
            offs[i, 0:5] = base + h5
            offs[i, 5] = ad_sh
            offs[i, 6] = base - 3.0 * H_MASS
            offs[i, 7] = (ad_sh - 18.010564684) if abs(ad_sh - base) > 2.0 else (base + 3.0 * H_MASS)
            offs[i, 8:19] = base - REARR_DM
            offs[i, 19:22] = base - np.array([132.04225874, 146.05790880, 16.03130013])
    return offs, is_metal_arr, ad_shift_arr


ADDUCT_CHAN_OFFS_NP, ADDUCT_IS_METAL_NP, ADDUCT_SHIFT_NP = _build_adduct_channel_tables()


# ---------------------------------------------------------------------------
# 1. Fast O(N) Bitmask FIORA Graph & Bond-Cleavage Featurizer (~1.2 ms/mol)
# ---------------------------------------------------------------------------
_RDKIT_READY = False


def _init_rdkit():
    global _RDKIT_READY
    if not _RDKIT_READY:
        from rdkit import RDLogger
        RDLogger.DisableLog("rdApp.*")
        _RDKIT_READY = True


def _bond_bde_cost(b) -> float:
    """Chemically grounded BDE-like cleavage cost (lower = more labile in CID)."""
    if b.GetIsAromatic():
        return 3.4
    bt = b.GetBondTypeAsDouble()
    if bt >= 2.5:
        return 3.8
    if bt >= 1.5:
        return 3.0
    a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
    z1, z2 = a1.GetAtomicNum(), a2.GetAtomicNum()
    in_r = b.IsInRing()
    if z1 != 6 or z2 != 6:
        if {z1, z2} & {15, 16, 17, 35, 53}:
            return 0.9 if not in_r else 1.4
        if not in_r:
            for a in (a1, a2):
                if a.GetAtomicNum() == 6:
                    o_cnt = sum(1 for nb in a.GetNeighbors() if nb.GetAtomicNum() == 8)
                    if o_cnt >= 2 or any(
                        b2.GetBondTypeAsDouble() == 2.0 and b2.GetOtherAtom(a).GetAtomicNum() == 8
                        for b2 in a.GetBonds()
                    ):
                        return 0.85
            return 1.15
        return 1.55
    if not in_r:
        for a in (a1, a2):
            if a.GetIsAromatic() or any(nb.GetAtomicNum() != 6 for nb in a.GetNeighbors()):
                return 1.45
        return 1.85
    return 2.25


def _empty_fiora_mol() -> dict[str, Any]:
    return {
        "n_atoms": 1,
        "atom_z": np.zeros(1, dtype=np.int64),
        "atom_f": np.zeros((1, 14), dtype=np.float32),
        "adj": np.zeros((1, 1), dtype=np.bool_),
        "edge_f": np.zeros((1, 1, 10), dtype=np.float32),
        "spd": np.zeros((1, 1), dtype=np.uint8),
        "mol_elem": np.zeros(10, dtype=np.float32),
        "exact_mw": 100.0,
        "n_rings": 0,
        "n_cleave": 1,
        "ret_mask": np.ones((1, 1), dtype=np.uint8),
        "cleave_ep": np.full((1, 4), -1, dtype=np.int16),
        "cleave_f": np.zeros((1, 24), dtype=np.float32),
        "frag_mass": np.array([100.0], dtype=np.float64),
        "frag_elem": np.zeros((1, 6), dtype=np.int16),
    }


@functools.lru_cache(maxsize=16384)
def featurize_fiora_mol(smi: str) -> dict[str, Any]:
    """Build exact 2D molecular graph + FIORA 1-bond/2-bond-ring/2-bond-bridge/3-bond cleavages."""
    _init_rdkit()
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return _empty_fiora_mol()
    mol = Chem.RemoveHs(mol)
    n_tot = mol.GetNumAtoms()
    if n_tot == 0 or n_tot > MAX_ATOMS_CAP:
        # Rare >96 heavy-atom fallback (never occurs in train <=68 or Fold-0 <=77)
        if n_tot == 0:
            return _empty_fiora_mol()
        n = MAX_ATOMS_CAP
    else:
        n = n_tot

    pt = Chem.GetPeriodicTable()
    ri = mol.GetRingInfo()
    atom_rings = ri.AtomRings()
    bond_rings = ri.BondRings()
    n_rings = len(atom_rings)

    min_ring_a = [0] * n_tot
    cnt_ring_a = [0] * n_tot
    for ring in atom_rings:
        rl = len(ring)
        for idx in ring:
            cnt_ring_a[idx] += 1
            if min_ring_a[idx] == 0 or rl < min_ring_a[idx]:
                min_ring_a[idx] = rl

    min_ring_b = [0] * mol.GetNumBonds()
    for bring in bond_rings:
        rl = len(bring)
        for bi in bring:
            if min_ring_b[bi] == 0 or rl < min_ring_b[bi]:
                min_ring_b[bi] = rl

    hyb_map = {
        Chem.rdchem.HybridizationType.SP: 1.0,
        Chem.rdchem.HybridizationType.SP2: 2.0,
        Chem.rdchem.HybridizationType.SP3: 3.0,
        Chem.rdchem.HybridizationType.SP3D: 4.0,
        Chem.rdchem.HybridizationType.SP3D2: 5.0,
    }

    atom_z = np.zeros(n, dtype=np.int64)
    atom_f = np.zeros((n, 14), dtype=np.float32)
    atom_mass = np.zeros(n_tot, dtype=np.float64)
    atom_z_raw = np.zeros(n_tot, dtype=np.int32)
    elem_counts = np.zeros(10, dtype=np.float32)  # C, N, O, S, P, F, Cl, Br, I, H
    elem_idx_map = {6: 0, 7: 1, 8: 2, 16: 3, 15: 4, 9: 5, 17: 6, 35: 7, 53: 8}

    for i, a in enumerate(mol.GetAtoms()):
        z = a.GetAtomicNum()
        nh = a.GetTotalNumHs()
        m_a = MONO_MASS.get(z, pt.GetMostCommonIsotopeMass(z))
        atom_mass[i] = m_a + nh * H_MASS
        atom_z_raw[i] = z
        if z in elem_idx_map:
            elem_counts[elem_idx_map[z]] += 1.0
        elem_counts[9] += float(nh)
        if i < n:
            atom_z[i] = ATOM_Z_MAP.get(z, 12)
            n_het_nb = sum(1 for nb in a.GetNeighbors() if nb.GetAtomicNum() != 6)
            is_carb = 0.0
            if z == 6:
                for b2 in a.GetBonds():
                    if b2.GetBondTypeAsDouble() == 2.0 and b2.GetOtherAtom(a).GetAtomicNum() == 8:
                        is_carb = 1.0
                        break
            atom_f[i] = (
                min(a.GetDegree(), 6) / 6.0,
                max(-2, min(2, a.GetFormalCharge())) / 2.0,
                hyb_map.get(a.GetHybridization(), 0.0) / 5.0,
                1.0 if a.GetIsAromatic() else 0.0,
                min(nh, 4) / 4.0,
                1.0 if a.IsInRing() else 0.0,
                min(min_ring_a[i], 8) / 8.0,
                min(cnt_ring_a[i], 3) / 3.0,
                m_a / 100.0,
                1.0 if (z in (7, 8) and nh > 0) else 0.0,
                1.0 if (z in (7, 8, 9)) else 0.0,
                min(n_het_nb, 4) / 4.0,
                is_carb,
                1.0 if a.GetChiralTag() != Chem.rdchem.ChiralType.CHI_UNSPECIFIED else 0.0,
            )

    tot_mass = float(atom_mass.sum())
    mol_elem = elem_counts / np.array([30.0, 10.0, 15.0, 4.0, 3.0, 6.0, 4.0, 2.0, 2.0, 50.0], dtype=np.float32)

    adj = np.zeros((n, n), dtype=np.bool_)
    edge_f = np.zeros((n, n, 10), dtype=np.float32)
    adj_mask = [0] * n_tot
    bonds_info = []
    bt_idx_map = {
        Chem.rdchem.BondType.SINGLE: 0,
        Chem.rdchem.BondType.DOUBLE: 1,
        Chem.rdchem.BondType.TRIPLE: 2,
        Chem.rdchem.BondType.AROMATIC: 3,
    }
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bi = b.GetIdx()
        ir = b.IsInRing()
        bc = _bond_bde_cost(b)
        bti = bt_idx_map.get(b.GetBondType(), 0)
        is_het = 1.0 if (atom_z_raw[u] != 6 or atom_z_raw[v] != 6) else 0.0
        adj_mask[u] |= (1 << v)
        adj_mask[v] |= (1 << u)
        bonds_info.append((u, v, bi, ir, bc, is_het))
        if u < n and v < n:
            adj[u, v] = adj[v, u] = True
            ef = np.zeros(10, dtype=np.float32)
            ef[bti] = 1.0
            ef[4] = 1.0 if b.GetIsConjugated() else 0.0
            ef[5] = 1.0 if ir else 0.0
            ef[6] = min(min_ring_b[bi], 8) / 8.0
            ef[7] = 1.0 if (bti == 0 and not ir) else 0.0
            ef[8] = bc / 4.0
            ef[9] = is_het
            edge_f[u, v] = ef
            edge_f[v, u] = ef

    spd = np.minimum(Chem.GetDistanceMatrix(mol)[:n, :n], 7.0).astype(np.uint8)

    # ------------------------------------------------------------------
    # Enumerate FIORA Cleavage Events (exact bitmask graph cuts)
    # ------------------------------------------------------------------
    all_mask = (1 << n_tot) - 1
    visited = [False] * n_tot
    parent = [-1] * n_tot
    sub_mask = [0] * n_tot
    bridges = []  # (u, v, smask, cost, is_het)
    adj_list = [[] for _ in range(n_tot)]
    for u, v, bi, ir, bc, is_het in bonds_info:
        adj_list[u].append((v, ir, bc, is_het))
        adj_list[v].append((u, ir, bc, is_het))

    for root in range(n_tot):
        if visited[root]:
            continue
        order, stack = [], [(root, -1, 0)]
        visited[root] = True
        while stack:
            u, p, st = stack.pop()
            if st == 0:
                parent[u] = p
                stack.append((u, p, 1))
                for v, _, _, _ in adj_list[u]:
                    if not visited[v]:
                        visited[v] = True
                        stack.append((v, u, 0))
            else:
                order.append(u)
        for u in order:
            m = 1 << u
            for v, ir, bc, is_het in adj_list[u]:
                if parent[v] == u:
                    m |= sub_mask[v]
                    if not ir:
                        bridges.append((u, v, sub_mask[v], bc, is_het))
            sub_mask[u] = m

    # mask -> (ctype, cost, u1, v1, u2, v2, is_het, is_ring_cut)
    # ctype: 0=precursor, 1=1-bond, 2=2-bond-ring, 3=2-bond-bridge, 4=3-bond-bridge+ring
    events: dict[int, tuple[int, float, int, int, int, int, float, float]] = {
        all_mask: (0, 0.0, -1, -1, -1, -1, 0.0, 0.0)
    }

    def add_ev(mask: int, ctype: int, cost: float, u1: int, v1: int, u2: int, v2: int, ih: float, ir_c: float):
        if mask == 0 or mask == all_mask:
            return
        prev = events.get(mask)
        if prev is None or cost < prev[1]:
            events[mask] = (ctype, cost, u1, v1, u2, v2, ih, ir_c)

    # 1. All 1-bond acyclic cleavages (both sides — exact FIORA!)
    for u, v, sm, bc, ih in bridges:
        add_ev(sm, 1, bc, v, u, v, u, ih, 0.0)
        add_ev(all_mask ^ sm, 1, bc, u, v, u, v, ih, 0.0)

    # 2. All 2-bond ring-opening cleavages via bitmask BFS
    ring_cuts = []
    bond_by_idx = {bi: (u, v, bc, ih) for u, v, bi, ir, bc, ih in bonds_info}
    seen_pairs = set()
    for br in bond_rings:
        rlen = len(br)
        if rlen > 14:
            continue
        for i in range(rlen):
            b1 = br[i]
            for j in range(i + 1, rlen):
                b2 = br[j]
                pk = (b1, b2) if b1 < b2 else (b2, b1)
                if pk in seen_pairs:
                    continue
                seen_pairs.add(pk)
                u1, v1, c1, ih1 = bond_by_idx[b1]
                u2, v2, c2, ih2 = bond_by_idx[b2]
                adj_mask[u1] ^= (1 << v1)
                adj_mask[v1] ^= (1 << u1)
                adj_mask[u2] ^= (1 << v2)
                adj_mask[v2] ^= (1 << u2)
                vis = 1 << u1
                front = vis
                while front:
                    nxt = 0
                    f = front
                    while f:
                        lsb = f & -f
                        nxt |= adj_mask[lsb.bit_length() - 1]
                        f ^= lsb
                    front = nxt & ~vis
                    vis |= front
                adj_mask[u1] ^= (1 << v1)
                adj_mask[v1] ^= (1 << u1)
                adj_mask[u2] ^= (1 << v2)
                adj_mask[v2] ^= (1 << u2)
                if vis != all_mask and vis != 0:
                    c12 = c1 + c2
                    ih12 = max(ih1, ih2)
                    # Determine which endpoint of bond 2 lies inside `vis`
                    r_u2, r_v2 = (u2, v2) if ((vis >> u2) & 1) else (v2, u2)
                    ring_cuts.append((vis, c12, u1, v1, r_u2, r_v2, ih12))
                    add_ev(vis, 2, c12, u1, v1, r_u2, r_v2, ih12, 1.0)
                    add_ev(all_mask ^ vis, 2, c12, v1, u1, r_v2, r_u2, ih12, 1.0)

    # 3. 2-bond bridge-bridge cleavages (O(1) bitmask ops)
    bridges_sorted = sorted(bridges, key=lambda x: x[3])[:26]
    for i in range(len(bridges_sorted)):
        u1, v1, m1, c1, ih1 = bridges_sorted[i]
        for j in range(i + 1, len(bridges_sorted)):
            u2, v2, m2, c2, ih2 = bridges_sorted[j]
            c12 = c1 + c2
            ih12 = max(ih1, ih2)
            if (m1 & m2) == m2:
                diff = m1 ^ m2
                add_ev(diff, 3, c12, v1, u1, u2, v2, ih12, 0.0)
                add_ev(all_mask ^ diff, 3, c12, u1, v1, v2, u2, ih12, 0.0)
            elif (m1 & m2) == m1:
                diff = m2 ^ m1
                add_ev(diff, 3, c12, v2, u2, u1, v1, ih12, 0.0)
                add_ev(all_mask ^ diff, 3, c12, u2, v2, v1, u1, ih12, 0.0)
            elif (m1 & m2) == 0:
                add_ev(all_mask ^ (m1 | m2), 3, c12, u1, v1, u2, v2, ih12, 0.0)

    # 4. 3-bond labile bridge x ring cleavages (O(1) bitmask ops)
    ring_sorted = sorted(ring_cuts, key=lambda x: x[1])[:24]
    for u1, v1, m1, c1, ih1 in bridges_sorted[:16]:
        for rm, c2, ru1, rv1, ru2, rv2, ih2 in ring_sorted:
            if (rm & m1) == m1:
                add_ev(rm ^ m1, 4, c1 + c2, u1, v1, ru1, rv1, max(ih1, ih2), 1.0)
            comp_rm = all_mask ^ rm
            if (comp_rm & m1) == m1:
                add_ev(comp_rm ^ m1, 4, c1 + c2, u1, v1, rv1, ru1, max(ih1, ih2), 1.0)

    # Sort: precursor first, then 1-bond before higher-order at same cost, then cost ascending
    items = sorted(events.items(), key=lambda kv: (0 if kv[1][0] == 0 else 1, kv[1][1], kv[1][0]))[:MAX_CLEAVE]
    K = len(items)

    ret_mask = np.zeros((K, n), dtype=np.uint8)
    cleave_ep = np.full((K, 4), -1, dtype=np.int16)
    cleave_f = np.zeros((K, 24), dtype=np.float32)
    frag_mass = np.zeros(K, dtype=np.float64)
    frag_elem = np.zeros((K, 6), dtype=np.int16)

    tot_ec = np.array([
        elem_counts[0], elem_counts[1], elem_counts[2],
        elem_counts[3], elem_counts[4], elem_counts[6],
    ], dtype=np.float32)
    ec_scale = np.array([20.0, 6.0, 10.0, 3.0, 2.0, 3.0], dtype=np.float32)
    inv_mw = 1.0 / max(tot_mass, 1.0)
    inv_n = 1.0 / max(float(n_tot), 1.0)

    for k, (mask, (ctype, cost, u1, v1, u2, v2, ih, ir_c)) in enumerate(items):
        m_val = 0.0
        c = nn = o = s = p = cl = n_ret = 0
        mm = mask
        while mm:
            lsb = mm & -mm
            idx = lsb.bit_length() - 1
            m_val += atom_mass[idx]
            n_ret += 1
            if idx < n:
                ret_mask[k, idx] = 1
            z = atom_z_raw[idx]
            if z == 6:
                c += 1
            elif z == 7:
                nn += 1
            elif z == 8:
                o += 1
            elif z == 16:
                s += 1
            elif z == 15:
                p += 1
            elif z == 17:
                cl += 1
            mm ^= lsb
        frag_mass[k] = m_val
        frag_elem[k] = (c, nn, o, s, p, cl)
        cleave_ep[k, 0] = u1 if (0 <= u1 < n) else -1
        cleave_ep[k, 1] = v1 if (0 <= v1 < n) else -1
        cleave_ep[k, 2] = u2 if (0 <= u2 < n) else -1
        cleave_ep[k, 3] = v2 if (0 <= v2 < n) else -1

        cf = cleave_f[k]
        cf[ctype] = 1.0
        cf[5] = min(cost, 12.0) / 6.0
        cf[6] = m_val / 500.0
        cf[7] = max(tot_mass - m_val, 0.0) / 500.0
        cf[8] = m_val * inv_mw
        cf[9] = n_ret * inv_n
        cf[10] = ih
        cf[11] = ir_c
        ret_ec = np.array([c, nn, o, s, p, cl], dtype=np.float32)
        leave_ec = np.maximum(tot_ec - ret_ec, 0.0)
        cf[12:18] = ret_ec / ec_scale
        cf[18:24] = leave_ec / ec_scale

    return {
        "n_atoms": n,
        "atom_z": atom_z,
        "atom_f": atom_f,
        "adj": adj,
        "edge_f": edge_f.astype(np.float16),
        "spd": spd,
        "mol_elem": mol_elem,
        "exact_mw": tot_mass,
        "n_rings": n_rings,
        "n_cleave": K,
        "ret_mask": ret_mask,
        "cleave_ep": cleave_ep,
        "cleave_f": cleave_f,
        "frag_mass": frag_mass,
        "frag_elem": frag_elem,
    }


def collate_fiora_items(items: list[tuple[dict[str, Any], int, int, float]]) -> dict[str, torch.Tensor]:
    """Dynamically pad a batch of (mol_feat, adduct_id, inst_id, ce) to batch max (N, K)."""
    B = len(items)
    N = max(it[0]["n_atoms"] for it in items)
    K = max(it[0]["n_cleave"] for it in items)

    atom_z = np.zeros((B, N), dtype=np.int64)
    atom_f = np.zeros((B, N, 14), dtype=np.float32)
    atom_mask = np.zeros((B, N), dtype=np.bool_)
    adj = np.zeros((B, N, N), dtype=np.bool_)
    edge_f = np.zeros((B, N, N, 10), dtype=np.float32)
    spd = np.full((B, N, N), 7, dtype=np.uint8)
    mol_elem = np.zeros((B, 10), dtype=np.float32)
    exact_mw = np.zeros(B, dtype=np.float64)
    n_atoms_arr = np.zeros(B, dtype=np.float32)
    n_rings_arr = np.zeros(B, dtype=np.float32)

    ret_mask = np.zeros((B, K, N), dtype=np.uint8)
    cleave_mask = np.zeros((B, K), dtype=np.bool_)
    cleave_ep = np.full((B, K, 4), -1, dtype=np.int16)
    cleave_f = np.zeros((B, K, 24), dtype=np.float32)
    frag_mass = np.zeros((B, K), dtype=np.float64)
    frag_elem = np.zeros((B, K, 6), dtype=np.int16)

    ad_id = np.zeros(B, dtype=np.int64)
    inst_id = np.zeros(B, dtype=np.int64)
    ce_arr = np.zeros(B, dtype=np.float32)

    for b, (mf, aid, iid, ce) in enumerate(items):
        na, nc = mf["n_atoms"], mf["n_cleave"]
        atom_z[b, :na] = mf["atom_z"]
        atom_f[b, :na] = mf["atom_f"]
        atom_mask[b, :na] = True
        adj[b, :na, :na] = mf["adj"]
        edge_f[b, :na, :na] = mf["edge_f"]
        spd[b, :na, :na] = mf["spd"]
        mol_elem[b] = mf["mol_elem"]
        exact_mw[b] = mf["exact_mw"]
        n_atoms_arr[b] = float(na)
        n_rings_arr[b] = float(mf["n_rings"])

        ret_mask[b, :nc, :na] = mf["ret_mask"]
        cleave_mask[b, :nc] = True
        cleave_ep[b, :nc] = mf["cleave_ep"]
        cleave_f[b, :nc] = mf["cleave_f"]
        frag_mass[b, :nc] = mf["frag_mass"]
        frag_elem[b, :nc] = mf["frag_elem"]

        ad_id[b] = aid
        inst_id[b] = iid
        ce_arr[b] = ce

    return {
        "atom_z": torch.from_numpy(atom_z),
        "atom_f": torch.from_numpy(atom_f),
        "atom_mask": torch.from_numpy(atom_mask),
        "adj": torch.from_numpy(adj),
        "edge_f": torch.from_numpy(edge_f),
        "spd": torch.from_numpy(spd),
        "mol_elem": torch.from_numpy(mol_elem),
        "exact_mw": torch.from_numpy(exact_mw),
        "n_atoms": torch.from_numpy(n_atoms_arr),
        "n_rings": torch.from_numpy(n_rings_arr),
        "ret_mask": torch.from_numpy(ret_mask),
        "cleave_mask": torch.from_numpy(cleave_mask),
        "cleave_ep": torch.from_numpy(cleave_ep),
        "cleave_f": torch.from_numpy(cleave_f),
        "frag_mass": torch.from_numpy(frag_mass),
        "frag_elem": torch.from_numpy(frag_elem),
        "ad_id": torch.from_numpy(ad_id),
        "inst_id": torch.from_numpy(inst_id),
        "ce": torch.from_numpy(ce_arr),
    }


# ---------------------------------------------------------------------------
# 2. Model: All-Polarity FIORA-PosNeg Bond-Cleavage Edge-Attention GNN (~10M)
# ---------------------------------------------------------------------------
class FioraEdgeAttnBlock(nn.Module):
    """FIORA Bond-Conditioned Local Edge-Attention GNN + Edge Update + Optional Global Attn + FiLM."""

    def __init__(
        self,
        d_model: int = 256,
        d_edge: int = 64,
        n_heads: int = 8,
        d_ff: int = 768,
        dropout: float = 0.08,
        with_global: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_edge = d_edge
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.with_global = with_global

        # Local bond-conditioned attention (strictly over bonded neighbors)
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.e_bias = nn.Linear(d_edge, n_heads, bias=False)
        self.e_val = nn.Linear(d_edge, d_model, bias=False)
        self.local_out = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

        # Edge representation update (contextualizes every bond's dissociation environment!)
        self.e_norm = nn.LayerNorm(d_edge)
        self.eu_proj = nn.Linear(d_model, d_edge, bias=False)
        self.ev_proj = nn.Linear(d_model, d_edge, bias=False)
        self.ee_proj = nn.Linear(d_edge, d_edge)
        self.e_out = nn.Linear(d_edge, d_edge)

        # Optional interleaved Global SPD-Biased Self-Attention (eliminates oversquashing)
        if with_global:
            self.g_norm = nn.LayerNorm(d_model)
            self.g_qkv = nn.Linear(d_model, 3 * d_model)
            self.g_out = nn.Linear(d_model, d_model)

        # FiLM covariate conditioning + Pre-LN FFN
        self.film = nn.Linear(d_model, 2 * d_model)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        h: torch.Tensor,          # (B, N, D)
        e: torch.Tensor,          # (B, N, N, De)
        cond: torch.Tensor,       # (B, D)
        adj_self: torch.Tensor,   # (B, N, N) bool (bonded neighbors + self-loop)
        adj_only: torch.Tensor,   # (B, N, N) bool (bonded neighbors only)
        atom_mask: torch.Tensor,  # (B, N) bool
        spd_bias: torch.Tensor | None = None,  # (B, H, N, N)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, N, D = h.shape
        H, hd = self.n_heads, self.head_dim

        # 1. Local Bond-Conditioned Multi-Head Graph Attention
        x = self.norm1(h)
        q, k, v = self.qkv(x).view(B, N, 3, H, hd).unbind(dim=2)
        q = q.transpose(1, 2)  # (B, H, N, hd)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * (hd ** -0.5)  # (B, H, N, N)
        scores = scores + self.e_bias(e).permute(0, 3, 1, 2)
        scores = scores.masked_fill(~adj_self.unsqueeze(1), -1e4)
        alpha = F.softmax(scores, dim=-1)
        alpha = alpha.masked_fill(~adj_self.unsqueeze(1), 0.0)

        agg_v = torch.matmul(alpha, v).transpose(1, 2).contiguous().view(B, N, D)
        # Inject edge embeddings weighted by mean attention across heads
        alpha_e = (alpha.mean(dim=1) * adj_only.to(alpha.dtype))  # (B, N, N)
        agg_e = self.e_val(torch.einsum("bij,bijd->bid", alpha_e, e))
        h = h + self.drop(self.local_out(agg_v + agg_e))

        # 2. Bond State Update (symmetric/directed on bonded edges)
        eu = self.eu_proj(h)  # (B, N, De)
        ev = self.ev_proj(h)  # (B, N, De)
        e_in = self.e_norm(e)
        e_upd = self.e_out(F.gelu(eu.unsqueeze(2) + ev.unsqueeze(1) + self.ee_proj(e_in)))
        e = e + self.drop(e_upd) * adj_only.unsqueeze(-1).to(e.dtype)

        # 3. Optional Global SPD-Biased Self-Attention
        if self.with_global:
            gx = self.g_norm(h)
            gq, gk, gv = self.g_qkv(gx).view(B, N, 3, H, hd).unbind(dim=2)
            g_out = F.scaled_dot_product_attention(
                gq.transpose(1, 2),
                gk.transpose(1, 2),
                gv.transpose(1, 2),
                attn_mask=spd_bias.to(gq.dtype) if spd_bias is not None else None,
                dropout_p=self.drop.p if self.training else 0.0,
            )
            h = h + self.drop(self.g_out(g_out.transpose(1, 2).contiguous().view(B, N, D)))

        # 4. FiLM Spectrum Conditioning + FFN
        gamma, beta = self.film(cond).chunk(2, dim=-1)
        h_mod = self.norm2(h) * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1)
        h = h + self.ffn(h_mod)
        h = h * atom_mask.unsqueeze(-1).to(h.dtype)
        return h, e


class CleaveTransformerBlock(nn.Module):
    """Pre-LN Competition Transformer across cleavage events with FiLM conditioning."""

    def __init__(self, d_model: int = 256, n_heads: int = 8, d_ff: int = 768, dropout: float = 0.08):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.o_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.film = nn.Linear(d_model, 2 * d_model)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, cond: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        B, K, D = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(B, K, 3, self.n_heads, self.head_dim).unbind(dim=2)
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            attn_mask=attn_bias.to(q.dtype),
            dropout_p=self.drop.p if self.training else 0.0,
        )
        x = x + self.drop(self.o_proj(out.transpose(1, 2).contiguous().view(B, K, D)))
        gamma, beta = self.film(cond).chunk(2, dim=-1)
        x_mod = self.norm2(x) * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1)
        return x + self.ffn(x_mod)


class FioraPosNegModel(nn.Module):
    """All-Polarity FIORA-PosNeg Bond-Cleavage Edge-Attention GNN Forward Spectrum Generator."""

    def __init__(
        self,
        d_model: int = 256,
        d_edge: int = 64,
        n_heads: int = 8,
        d_ff: int = 768,
        n_gnn_layers: int = 8,
        n_comp_layers: int = 3,
        dropout: float = 0.08,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_edge = d_edge
        self.n_heads = n_heads
        self.cfg = dict(
            d_model=d_model,
            d_edge=d_edge,
            n_heads=n_heads,
            d_ff=d_ff,
            n_gnn_layers=n_gnn_layers,
            n_comp_layers=n_comp_layers,
            dropout=dropout,
        )

        # Register exact physical channel tables (float64 for sub-mDa exact mass arithmetic)
        self.register_buffer("chan_offs", torch.tensor(ADDUCT_CHAN_OFFS_NP, dtype=torch.float64), persistent=False)
        self.register_buffer("ad_is_metal", torch.tensor(ADDUCT_IS_METAL_NP, dtype=torch.bool), persistent=False)
        self.register_buffer("ad_shift", torch.tensor(ADDUCT_SHIFT_NP, dtype=torch.float64), persistent=False)
        self.register_buffer("ce_centers", torch.linspace(5.0, 100.0, 16, dtype=torch.float32), persistent=False)
        neg_mask_list = [ad in NEG_ADDUCTS for ad in ADDUCT_LIST]
        self.register_buffer("ad_is_neg", torch.tensor(neg_mask_list, dtype=torch.long), persistent=False)

        # Covariate encoder (adduct, polarity, instrument, CE RBF, MW/size, element comp)
        self.ad_emb = nn.Embedding(len(ADDUCT_LIST), 32)
        self.pol_emb = nn.Embedding(2, 8)
        self.inst_emb = nn.Embedding(2, 8)
        cond_in = 32 + 8 + 8 + 16 + 2 + 4 + 10  # 80
        self.cond_enc = nn.Sequential(
            nn.Linear(cond_in, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        # Atom & Bond input encoders
        self.atom_z_emb = nn.Embedding(13, 64)
        self.atom_enc = nn.Sequential(
            nn.Linear(64 + 14, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.edge_enc = nn.Sequential(
            nn.Linear(10, d_edge),
            nn.LayerNorm(d_edge),
            nn.GELU(),
            nn.Linear(d_edge, d_edge),
        )
        self.spd_bias = nn.Embedding(8, n_heads)

        # 8-layer FIORA Hybrid Edge-Attention GNN (interleaved global attention on layers 1,3,5,7)
        self.gnn_layers = nn.ModuleList([
            FioraEdgeAttnBlock(
                d_model=d_model,
                d_edge=d_edge,
                n_heads=n_heads,
                d_ff=d_ff,
                dropout=dropout,
                with_global=(i % 2 == 1),
            )
            for i in range(n_gnn_layers)
        ])

        # FIORA multi-depth layer stacking fusion (layers 2, 4, 6, 8)
        self.stack_indices = [i for i in range(n_gnn_layers) if (i % 2 == 1)]
        self.layer_stack_proj = nn.Sequential(
            nn.Linear(d_model * len(self.stack_indices), d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        # Differentiable Stevenson's Rule per-atom charge-affinity scorer
        self.charge_scorer = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Linear(d_model * 2, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )

        # FIORA Bond-Cleavage Event Encoder:
        # [h_ret_mean(D), h_leave_mean(D), h_ret_chg(D), h_leave_chg(D),
        #  h_ep_ret(D), h_ep_leave(D), h_ep_ret - h_ep_leave(D), e_cut(De),
        #  h_mol(D), cond(D), cleave_f(24), chg_margin(1)]
        ev_in = d_model * 9 + d_edge + 24 + 1
        self.event_enc = nn.Sequential(
            nn.Linear(ev_in, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
        )

        # 3-layer Cleavage Competition Transformer
        self.comp_layers = nn.ModuleList([
            CleaveTransformerBlock(d_model=d_model, n_heads=n_heads, d_ff=d_ff, dropout=dropout)
            for _ in range(n_comp_layers)
        ])

        # 22-channel exact-mass ion intensity prediction head + adduct-channel prior bias
        self.out_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, N_CHANNELS),
        )
        self.ad_chan_bias = nn.Embedding(len(ADDUCT_LIST), N_CHANNELS)
        nn.init.zeros_(self.ad_chan_bias.weight)

    def _compute_exact_mz_and_gate(
        self,
        frag_mass: torch.Tensor,    # (B, K) float64
        frag_elem: torch.Tensor,    # (B, K, 6) int16 [C, N, O, S, P, Cl]
        exact_mw: torch.Tensor,     # (B,) float64
        ad_id: torch.Tensor,        # (B,) long
        cleave_mask: torch.Tensor,  # (B, K) bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute exact theoretical float32 m/z (B, K, 22), physical validity gate, and prec_mz."""
        with torch.amp.autocast("cuda", enabled=False):
            offs = self.chan_offs[ad_id]  # (B, 22) float64
            prec_mz = exact_mw + self.ad_shift[ad_id]  # (B,) float64
            mz64 = frag_mass.unsqueeze(-1) + offs.unsqueeze(1)  # (B, K, 22) float64

            C = frag_elem[:, :, 0]
            N_e = frag_elem[:, :, 1]
            O = frag_elem[:, :, 2]
            S = frag_elem[:, :, 3]
            Cl = frag_elem[:, :, 5]
            is_met = self.ad_is_metal[ad_id].unsqueeze(1)  # (B, 1)

            gate = torch.ones_like(mz64, dtype=torch.bool)
            gate[:, :, 8] = O >= 1
            gate[:, :, 9] = O >= 2
            gate[:, :, 10] = (C >= 1) & (O >= 1)
            gate[:, :, 11] = (C >= 1) & (O >= 2)
            gate[:, :, 12] = N_e >= 1
            gate[:, :, 13] = (C >= 2) & (O >= 1)
            gate[:, :, 14] = (C >= 1) & (O >= 1)
            gate[:, :, 15] = (C >= 1) & (O >= 2)
            gate[:, :, 16] = (C >= 6) & (O >= 5)
            gate[:, :, 17] = (S >= 1) & (O >= 3)
            gate[:, :, 18] = Cl >= 1

            gate[:, :, 19] = torch.where(is_met, O >= 1, (C >= 5) & (O >= 4))
            gate[:, :, 20] = torch.where(is_met, (C >= 1) & (O >= 1), (C >= 6) & (O >= 4))
            gate[:, :, 21] = torch.where(is_met, (C >= 1) & (O >= 2), C >= 2)

            # Restrict to physically plausible m/z range (20.0 Da .. prec_mz + 2.0 Da)
            gate = gate & cleave_mask.unsqueeze(-1) & (mz64 > 20.0) & (mz64 <= prec_mz.view(-1, 1, 1) + 2.0)
            # Safety guard: ensure at least 1 valid channel per molecule (precursor intact ion)
            any_valid = gate.flatten(1).any(dim=1)
            if not any_valid.all():
                gate[~any_valid, 0, 5] = True
            return mz64.float(), gate, prec_mz.float()

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        atom_z = batch["atom_z"]
        atom_f = batch["atom_f"]
        atom_mask = batch["atom_mask"]
        adj = batch["adj"]
        edge_f = batch["edge_f"]
        spd = batch["spd"]
        ad_id = batch["ad_id"]
        inst_id = batch["inst_id"]
        ce = batch["ce"]

        B, N = atom_z.shape
        K = batch["cleave_mask"].shape[1]
        device = atom_z.device

        # 1. Covariate conditioning vector c (B, D)
        ce_rbf = torch.exp(-0.5 * ((ce.unsqueeze(-1) - self.ce_centers) / 8.0) ** 2)
        ce_sc = torch.stack([ce / 100.0, torch.log1p(ce.clamp(min=0.0)) / 5.0], dim=-1)
        mw_f = batch["exact_mw"].float()
        size_f = torch.stack([
            mw_f / 1000.0,
            torch.log1p(mw_f.clamp(min=1.0)) / 7.0,
            batch["n_atoms"] / 64.0,
            batch["n_rings"] / 8.0,
        ], dim=-1)
        pol_id = 1 - self.ad_is_neg[ad_id]
        cond_raw = torch.cat([
            self.ad_emb(ad_id),
            self.pol_emb(pol_id),
            self.inst_emb(inst_id),
            ce_rbf,
            ce_sc,
            size_f,
            batch["mol_elem"],
        ], dim=-1)
        cond = self.cond_enc(cond_raw)  # (B, D)

        # 2. 8-Layer FIORA Hybrid Edge-Attention GNN
        h = self.atom_enc(torch.cat([self.atom_z_emb(atom_z), atom_f], dim=-1))
        h = h * atom_mask.unsqueeze(-1).to(h.dtype)
        e = self.edge_enc(edge_f) * adj.unsqueeze(-1).to(h.dtype)

        eye = torch.eye(N, dtype=torch.bool, device=device).unsqueeze(0)
        adj_self = adj | (eye & atom_mask.unsqueeze(1))
        spd_b = self.spd_bias(spd.long()).permute(0, 3, 1, 2)  # (B, H, N, N)
        spd_b = spd_b.masked_fill(~atom_mask.unsqueeze(1).unsqueeze(2), -1e4)

        stacked = []
        for idx_l, layer in enumerate(self.gnn_layers):
            h, e = layer(h, e, cond, adj_self, adj, atom_mask, spd_b if layer.with_global else None)
            if idx_l in self.stack_indices:
                stacked.append(h)

        h_node = self.layer_stack_proj(torch.cat(stacked, dim=-1)) * atom_mask.unsqueeze(-1).to(h.dtype)
        n_at_cnt = atom_mask.float().sum(dim=1, keepdim=True).clamp(min=1.0)
        h_mol = (h_node.float().sum(dim=1) / n_at_cnt).to(h_node.dtype)  # (B, D)

        # 3. FIORA v1.0 Subgraph Pooling + Differentiable Stevenson's Rule Charge-Affinity
        ret_m = batch["ret_mask"].bool()                              # (B, K, N)
        leave_m = atom_mask.unsqueeze(1) & (~ret_m)                   # (B, K, N)
        ret_mf = ret_m.to(h_node.dtype)
        leave_mf = leave_m.to(h_node.dtype)
        n_ret = ret_mf.sum(dim=-1, keepdim=True).clamp(min=1.0)       # (B, K, 1)
        n_leave = leave_mf.sum(dim=-1, keepdim=True).clamp(min=1.0)   # (B, K, 1)

        h_ret_mean = torch.bmm(ret_mf, h_node) / n_ret
        h_leave_mean = torch.bmm(leave_mf, h_node) / n_leave

        # Per-atom charge affinity logits (Stevenson's rule)
        chg_in = torch.cat([h_node, cond.unsqueeze(1).expand(-1, N, -1)], dim=-1)
        a_chg = self.charge_scorer(chg_in).squeeze(-1).float()  # (B, N)
        a_chg_ret = a_chg.unsqueeze(1).masked_fill(~ret_m, -1e4)
        a_chg_leave = a_chg.unsqueeze(1).masked_fill(~leave_m, -1e4)

        w_ret = F.softmax(a_chg_ret, dim=-1).masked_fill(~ret_m, 0.0).to(h_node.dtype)
        w_leave = F.softmax(a_chg_leave, dim=-1).masked_fill(~leave_m, 0.0).to(h_node.dtype)
        h_ret_chg = torch.bmm(w_ret, h_node)
        h_leave_chg = torch.bmm(w_leave, h_node)

        has_leave = leave_m.any(dim=-1)
        lse_ret = torch.logsumexp(a_chg_ret, dim=-1)
        lse_leave = torch.where(has_leave, torch.logsumexp(a_chg_leave, dim=-1), torch.zeros_like(lse_ret))
        chg_margin = ((lse_ret - lse_leave) / 5.0).clamp(-5.0, 5.0).unsqueeze(-1).to(h_node.dtype)

        # 4. Cleaved Bond Boundary Atom & Contextualized Edge Embeddings
        ep = batch["cleave_ep"].long()  # (B, K, 4): [u1, v1, u2, v2]
        b_idx = torch.arange(B, device=device).view(B, 1)
        ep_u1 = ep[:, :, 0].clamp(min=0)
        ep_v1 = ep[:, :, 1].clamp(min=0)
        ep_u2 = ep[:, :, 2].clamp(min=0)
        ep_v2 = ep[:, :, 3].clamp(min=0)
        has_ep1 = (ep[:, :, 0] >= 0).unsqueeze(-1).to(h_node.dtype)
        has_ep2 = (ep[:, :, 2] >= 0).unsqueeze(-1).to(h_node.dtype)

        h_ep_ret = 0.5 * (h_node[b_idx, ep_u1] * has_ep1 + h_node[b_idx, ep_u2] * has_ep2)
        h_ep_leave = 0.5 * (h_node[b_idx, ep_v1] * has_ep1 + h_node[b_idx, ep_v2] * has_ep2)
        e_cut = 0.5 * (e[b_idx, ep_u1, ep_v1] * has_ep1 + e[b_idx, ep_u2, ep_v2] * has_ep2)

        ev_feat = torch.cat([
            h_ret_mean,
            h_leave_mean,
            h_ret_chg,
            h_leave_chg,
            h_ep_ret,
            h_ep_leave,
            h_ep_ret - h_ep_leave,
            e_cut,
            h_mol.unsqueeze(1).expand(-1, K, -1),
            cond.unsqueeze(1).expand(-1, K, -1),
            batch["cleave_f"].to(h_node.dtype),
            chg_margin,
        ], dim=-1)
        z = self.event_enc(ev_feat)  # (B, K, D)

        # 5. 3-Layer Cleavage Competition Transformer
        cmask = batch["cleave_mask"]
        c_bias = torch.zeros((B, 1, 1, K), dtype=z.dtype, device=device).masked_fill(~cmask.view(B, 1, 1, K), -1e4)
        for blk in self.comp_layers:
            z = blk(z, cond, c_bias)

        # 6. 22-Channel Logits + Global FIORA Ion-Current Softmax over exact gated channels
        logits = self.out_head(z) + self.ad_chan_bias(ad_id).unsqueeze(1)  # (B, K, 22)
        pred_mz, valid_gate, prec_mz = self._compute_exact_mz_and_gate(
            batch["frag_mass"], batch["frag_elem"], batch["exact_mw"], ad_id, cmask
        )

        # Exact float32 global softmax across all K*22 channels (FIORA probability conservation!)
        flat_logits = logits.float().flatten(1)       # (B, K*22)
        flat_gate = valid_gate.flatten(1)             # (B, K*22)
        flat_mz = pred_mz.flatten(1)                  # (B, K*22)
        flat_probs = F.softmax(flat_logits.masked_fill(~flat_gate, -1e9), dim=-1)
        flat_probs = flat_probs * flat_gate.float()
        flat_probs = flat_probs / flat_probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)

        return {
            "pred_mz": flat_mz,
            "pred_probs": flat_probs,
            "valid_gate": flat_gate,
            "prec_mz": prec_mz,
        }


# ---------------------------------------------------------------------------
# 3. Exact-Mass Differentiable Spectral Similarities (ZERO Fixed-Da Binning!)
# ---------------------------------------------------------------------------
def exact_mass_coalesce_and_sim(
    pred_mz: torch.Tensor,     # (B, M) float32
    pred_p: torch.Tensor,      # (B, M) float32 (sum=1)
    valid_p: torch.Tensor,     # (B, M) bool
    targ_mz: torch.Tensor,     # (B, P) float32
    targ_i: torch.Tensor,      # (B, P) float32
    prec_mz: torch.Tensor,     # (B,) float32
    coalesce_da: float = 0.003,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable exact-mass 3-mDa coalescing + +/-15 ppm / +/-0.015 Da cosine & entropy sim.

    Returns:
      cos_sim: (B,) exact-mass mz^0.5 * sqrt(I) weighted cosine similarity in [0, 1]
      ent_sim: (B,) exact-mass POWER=0.5 spectral entropy similarity in [0, 1]
      prec_l1: (B,) SmoothL1 precursor-retention calibration error
    """
    eps = 1e-10
    B, M = pred_mz.shape
    device = pred_mz.device

    # 1. Exact single-linkage 3-mDa coalescing on sorted predicted m/z (zero grid artifacts!)
    mz_for_sort = pred_mz.masked_fill(~valid_p, 1e9)
    mz_s, idx_s = torch.sort(mz_for_sort, dim=1)
    p_s = torch.gather(pred_p, 1, idx_s)
    v_s = torch.gather(valid_p, 1, idx_s)

    is_new = torch.ones((B, M), dtype=torch.bool, device=device)
    is_new[:, 1:] = (mz_s[:, 1:] - mz_s[:, :-1]) > coalesce_da
    cid = (torch.cumsum(is_new.long(), dim=1) - 1)
    cid_valid = cid.masked_fill(~v_s, 0)
    u_max = int(cid_valid.max().item()) + 1
    u_max = min(max(u_max, 1), M)
    cid_c = cid_valid.clamp(max=u_max - 1)

    u_p = torch.zeros((B, u_max), dtype=torch.float32, device=device)
    u_p.scatter_add_(1, cid_c, p_s * v_s.float())

    # Exact weighted mean m/z per coalesced peak (detached — exact theoretical fragment mass)
    with torch.no_grad():
        u_mz_num = torch.zeros((B, u_max), dtype=torch.float32, device=device)
        u_cnt = torch.zeros((B, u_max), dtype=torch.float32, device=device)
        u_mz_num.scatter_add_(1, cid_c, mz_s * v_s.float())
        u_cnt.scatter_add_(1, cid_c, v_s.float())
        u_valid = u_cnt > 0.5
        u_mz = torch.where(u_valid, u_mz_num / u_cnt.clamp(min=1.0), torch.zeros_like(u_mz_num))

    # 2. Exact +/-15 ppm / +/-0.015 Da nearest-target matching (Cauchy-Schwarz <= 1.0!)
    t_valid = (targ_i > 0.0) & (targ_mz > 0.0)
    P = targ_mz.shape[1]

    with torch.no_grad():
        dist_mat = (u_mz.unsqueeze(2) - targ_mz.unsqueeze(1)).abs()  # (B, U, P)
        tol = torch.clamp(targ_mz * 15e-6, min=0.015).unsqueeze(1)   # (B, 1, P)
        in_tol = (dist_mat <= tol) & u_valid.unsqueeze(2) & t_valid.unsqueeze(1)
        dist_masked = dist_mat.masked_fill(~in_tol, 1e9)
        min_d, best_p = dist_masked.min(dim=2)  # (B, U)
        u_matched = (min_d < 1e8) & u_valid     # (B, U)

    # Sum predicted intensities landing within each experimental peak's exact mass window
    p_on_t = torch.zeros((B, P), dtype=torch.float32, device=device)
    p_on_t.scatter_add_(1, best_p.masked_fill(~u_matched, 0), u_p * u_matched.float())

    u_unmatched = u_valid & (~u_matched)
    u_p_unm = u_p * u_unmatched.float()

    # 3. Exact-Mass Weighted Sqrt-Cosine (mz^0.5 * sqrt(I)) — strictly in [0, 1]
    t_i_pos = targ_i.clamp(min=0.0) * t_valid.float()
    p_on_t_pos = p_on_t.clamp(min=0.0) * t_valid.float()

    # Smooth sqrt for numerical stability of gradients near 0
    dot = (targ_mz * torch.sqrt(p_on_t_pos * t_i_pos + 1e-16) * t_valid.float()).sum(dim=1)
    p_nsq = (targ_mz * p_on_t_pos).sum(dim=1) + (u_mz * u_p_unm).sum(dim=1)
    t_nsq = (targ_mz * t_i_pos).sum(dim=1)
    cos_sim = (dot / (torch.sqrt(p_nsq.clamp(min=eps) * t_nsq.clamp(min=eps)) + eps)).clamp(0.0, 1.0)

    # 4. Exact-Mass Spectral Entropy Similarity (POWER=0.5, exact JSD, zero binning!)
    log4 = math.log(4.0)
    t_pow = torch.sqrt(t_i_pos + 1e-16) * t_valid.float()
    t_pow_sum = t_pow.sum(dim=1, keepdim=True).clamp(min=eps)
    qt = t_pow / t_pow_sum

    pm_pow = torch.sqrt(p_on_t_pos + 1e-16) * (p_on_t_pos > 0.0).float()
    pu_pow = torch.sqrt(u_p_unm.clamp(min=0.0) + 1e-16) * u_unmatched.float()
    p_pow_sum = (pm_pow.sum(dim=1, keepdim=True) + pu_pow.sum(dim=1, keepdim=True)).clamp(min=eps)
    qpm = pm_pow / p_pow_sum
    qpu = pu_pow / p_pow_sum

    h_t = -(qt * torch.log(qt.clamp(min=1e-12))).sum(dim=1)
    h_p = -(qpm * torch.log(qpm.clamp(min=1e-12))).sum(dim=1) - (qpu * torch.log(qpu.clamp(min=1e-12))).sum(dim=1)
    mix_m = 0.5 * (qpm + qt)
    mix_u = 0.5 * qpu
    h_mix = -(mix_m * torch.log(mix_m.clamp(min=1e-12))).sum(dim=1) - (mix_u * torch.log(mix_u.clamp(min=1e-12))).sum(dim=1)
    ent_sim = (1.0 - (2.0 * h_mix - h_p - h_t) / log4).clamp(0.0, 1.0)

    # 5. Precursor retention auxiliary calibration
    p_is_prec = ((u_mz - prec_mz.unsqueeze(1)).abs() <= 0.05) & u_valid
    t_is_prec = ((targ_mz - prec_mz.unsqueeze(1)).abs() <= 0.05) & t_valid
    p_prec_frac = (u_p * p_is_prec.float()).sum(dim=1)
    t_prec_frac = (t_i_pos * t_is_prec.float()).sum(dim=1) / t_i_pos.sum(dim=1).clamp(min=eps)
    prec_l1 = F.smooth_l1_loss(p_prec_frac, t_prec_frac, reduction="none", beta=0.05)

    return cos_sim, ent_sim, prec_l1


def exact_spec_to_numpy_peaks(
    mz_row: np.ndarray,
    prob_row: np.ndarray,
    valid_row: np.ndarray,
    coalesce_da: float = 0.003,
    min_rel: float = 0.001,
    max_peaks: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    """Coalesce exact predicted peaks into compact sorted (mz, intensity) arrays."""
    m = valid_row & (prob_row > 1e-7)
    if not np.any(m):
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    mz = mz_row[m].astype(np.float64)
    pr = prob_row[m].astype(np.float64)
    order = np.argsort(mz)
    mz, pr = mz[order], pr[order]

    # Single-linkage 3-mDa coalescing (fast vectorized numpy)
    splits = np.nonzero(np.diff(mz) > coalesce_da)[0] + 1
    starts = np.concatenate(([0], splits))
    c_pr = np.add.reduceat(pr, starts)
    c_mz = np.add.reduceat(mz * pr, starts) / np.maximum(c_pr, 1e-12)

    mx = float(c_pr.max())
    if mx <= 0.0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    rel = c_pr / mx
    keep = rel >= min_rel
    c_mz, rel = c_mz[keep], rel[keep]
    if len(c_mz) > max_peaks:
        top = np.argsort(-rel)[:max_peaks]
        c_mz, rel = c_mz[top], rel[top]
        o2 = np.argsort(c_mz)
        c_mz, rel = c_mz[o2], rel[o2]
    return c_mz, rel


def exact_cosine_score_np(
    qmz: np.ndarray, qit: np.ndarray, pmz: np.ndarray, pit: np.ndarray
) -> float:
    """Fast exact-mass +/-15 ppm / +/-0.015 Da weighted sqrt-cosine (mz^0.5 * sqrt(I))."""
    if len(qmz) == 0 or len(pmz) == 0:
        return 0.0
    # Match each predicted peak to nearest query peak within tol
    idx = np.searchsorted(qmz, pmz)
    n_q = len(qmz)
    i_r = np.minimum(idx, n_q - 1)
    i_l = np.maximum(idx - 1, 0)
    d_r = np.abs(qmz[i_r] - pmz)
    d_l = np.abs(qmz[i_l] - pmz)
    choose_l = (idx > 0) & ((idx >= n_q) | (d_l <= d_r))
    best_q = np.where(choose_l, i_l, i_r)
    best_d = np.where(choose_l, d_l, d_r)
    tol = np.maximum(0.015, 15e-6 * qmz[best_q])
    hit = best_d <= tol

    p_on_q = np.zeros(n_q, dtype=np.float64)
    if np.any(hit):
        np.add.at(p_on_q, best_q[hit], pit[hit])
    unm = ~hit
    dot = float(np.sum(qmz * np.sqrt(p_on_q * qit)))
    p_nsq = float(np.sum(qmz * p_on_q) + (np.sum(pmz[unm] * pit[unm]) if np.any(unm) else 0.0))
    q_nsq = float(np.sum(qmz * qit))
    denom = math.sqrt(max(p_nsq * q_nsq, 1e-24))
    return float(min(1.0, max(0.0, dot / denom))) if denom > 0 else 0.0


# ---------------------------------------------------------------------------
# 4. Size-Bucketed DDP-Synchronized Hard-Isomer Training Dataset
# ---------------------------------------------------------------------------
_FORM_ELEM_RE = re.compile(r"([A-Z][a-z]?)([0-9]*)")
SIZE_BIN_EDGES = (20, 28, 36, 48, 100)
SIZE_BIN_PROBS = (0.18, 0.30, 0.26, 0.18, 0.08)


def _heavy_atoms_from_formula(form: str) -> int:
    tot = 0
    for elem, cnt in _FORM_ELEM_RE.findall(form):
        if elem != "H":
            tot += int(cnt) if cnt else 1
    return tot


def _size_bin_of(nh: int) -> int:
    for bi, edge in enumerate(SIZE_BIN_EDGES):
        if nh <= edge:
            return bi
    return len(SIZE_BIN_EDGES) - 1


class FioraContrastiveDataset(IterableDataset):
    """DDP-synchronized size-bucketed dataset with hard same-formula isomer decoys."""

    def __init__(
        self,
        train_records,
        idx_by_bucket,
        cdf_by_bucket,
        train_isomers,
        bucket_probs: list[float],
        batch_queries: int = 20,
        n_decoys: int = 5,
        steps_per_rank: int = 350,
        rank: int = 0,
        base_seed: int = SEED,
    ):
        super().__init__()
        self.train_records = train_records
        self.idx_by_bucket = idx_by_bucket
        self.cdf_by_bucket = cdf_by_bucket
        self.train_isomers = train_isomers
        self.batch_queries = batch_queries
        self.n_decoys = n_decoys
        self.steps_per_rank = steps_per_rank
        self.rank = rank
        self.base_seed = base_seed
        self.epoch = 1
        self._iter_calls = 0

        self.avail_buckets = [b for b in range(6) if len(idx_by_bucket[b]) > 0 and bucket_probs[b] > 0.0]
        raw_p = np.asarray([bucket_probs[b] for b in self.avail_buckets], dtype=np.float64)
        self.bucket_cdf = np.cumsum(raw_p / raw_p.sum())

        # Partition every bucket by heavy-atom size bin
        self.idx_by_bs: dict[tuple[int, int], list[int]] = {}
        self.cdf_by_bs: dict[tuple[int, int], np.ndarray] = {}
        form_sb: dict[str, int] = {}
        tmp_i: dict[tuple[int, int], list[int]] = collections.defaultdict(list)
        tmp_w: dict[tuple[int, int], list[float]] = collections.defaultdict(list)
        for ri, rec in enumerate(train_records):
            form = rec[2]
            sb = form_sb.get(form)
            if sb is None:
                sb = _size_bin_of(_heavy_atoms_from_formula(form))
                form_sb[form] = sb
            b = rec[7]
            tmp_i[(b, sb)].append(ri)
            tmp_w[(b, sb)].append(rec[8])
        for key, idxs in tmp_i.items():
            self.idx_by_bs[key] = idxs
            wa = np.asarray(tmp_w[key], dtype=np.float64)
            wa = wa / wa.sum()
            self.cdf_by_bs[key] = np.cumsum(wa)

    def set_epoch(self, ep: int):
        self.epoch = ep

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        wid, nw = (wi.id, wi.num_workers) if wi is not None else (0, 1)
        torch.set_num_threads(1)
        self._iter_calls += 1
        ep_cur = self._iter_calls

        sched_rng = np.random.default_rng(self.base_seed + ep_cur * 7919)
        sb_p = np.asarray(SIZE_BIN_PROBS, dtype=np.float64)
        sb_p = sb_p / sb_p.sum()
        step_size_bins = sched_rng.choice(len(SIZE_BIN_EDGES), size=self.steps_per_rank, p=sb_p)
        my_steps = list(range(wid, self.steps_per_rank, nw))

        seed_w = self.base_seed + ep_cur * 100003 + self.rank * 1009 + wid * 37
        py_rng = random.Random(seed_w)
        np_rng = np.random.default_rng(seed_w)

        for st in my_steps:
            sb = int(step_size_bins[st])
            target_bq = max(10, (self.batch_queries * 2) // 3) if sb == 4 else self.batch_queries
            q_items, d_items, q_peaks, d_counts = [], [], [], []
            attempts = 0
            while len(q_items) < target_bq and attempts < target_bq * 8:
                attempts += 1
                b = self.avail_buckets[min(int(np.searchsorted(self.bucket_cdf, float(np_rng.random()))), len(self.avail_buckets) - 1)]
                bs_idxs = self.idx_by_bs.get((b, sb))
                if bs_idxs:
                    bs_cdf = self.cdf_by_bs[(b, sb)]
                    r_pos = min(int(np.searchsorted(bs_cdf, float(np_rng.random()))), len(bs_idxs) - 1)
                    rec = self.train_records[bs_idxs[r_pos]]
                else:
                    cdf = self.cdf_by_bucket[b]
                    r_pos = min(int(np.searchsorted(cdf, float(np_rng.random()))), len(cdf) - 1)
                    rec = self.train_records[self.idx_by_bucket[b][r_pos]]

                ik, csmi, form, ad_raw, ce, instr, peaks = rec[:7]
                nad = norm_adduct(ad_raw)
                aid = ADDUCT_TO_ID[nad]
                iid = INST_TO_ID.get(instr, 0)
                try:
                    q_mf = featurize_fiora_mol(csmi)
                except Exception:
                    continue
                if q_mf["n_atoms"] < 3:
                    continue

                decs = []
                iso_list = self.train_isomers.get(form)
                if iso_list and len(iso_list) > 1:
                    k_samp = min(len(iso_list), self.n_decoys + 4)
                    for dk, ds in py_rng.sample(iso_list, k_samp):
                        if dk == ik or ds == csmi:
                            continue
                        try:
                            d_mf = featurize_fiora_mol(ds)
                            if d_mf["n_atoms"] >= 3:
                                decs.append((d_mf, aid, iid, float(ce)))
                        except Exception:
                            continue
                        if len(decs) >= self.n_decoys:
                            break

                q_items.append((q_mf, aid, iid, float(ce)))
                q_peaks.append(peaks)
                d_items.extend(decs)
                d_counts.append(len(decs))

            combined = collate_fiora_items(q_items + d_items)
            max_p = max(len(p) for p in q_peaks)
            targ = np.zeros((len(q_peaks), max_p, 2), dtype=np.float32)
            for i, p in enumerate(q_peaks):
                targ[i, :len(p), :] = p
            yield {
                "batch": combined,
                "targ": torch.from_numpy(targ),
                "n_q": len(q_items),
                "d_counts": d_counts,
            }


# ---------------------------------------------------------------------------
# 5. Sharded 4-GPU Validation, 4-Paradigm Ensemble, & 1-GPU Benchmark
# ---------------------------------------------------------------------------
def _to_dev(d: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in d.items()}


def collect_sorted_val_jobs(vg_list) -> list[tuple[int, str, str, str, float]]:
    _init_rdkit()
    from rdkit import Chem
    jobs = set()
    ha_cache: dict[str, int] = {}
    for groups in vg_list:
        for _, _, recs, cands in groups:
            for rec in recs:
                ad, ce, instr = rec[4], float(rec[5]), rec[6]
                for _, csmi in cands:
                    if csmi not in ha_cache:
                        m = Chem.MolFromSmiles(csmi)
                        ha_cache[csmi] = int(m.GetNumHeavyAtoms()) if m is not None else 40
                    jobs.add((ha_cache[csmi], csmi, ad, instr, ce))
    return sorted(jobs)


@torch.no_grad()
def predict_val_jobs_ddp(
    model: FioraPosNegModel,
    val_jobs_sorted: list[tuple[int, str, str, str, float]],
    device: torch.device,
    rank: int,
    world_size: int,
    batch_size: int = 64,
) -> dict[tuple[str, str, str, float], tuple[np.ndarray, np.ndarray]] | None:
    model.eval()
    my_jobs = val_jobs_sorted[rank::world_size]
    local_cache: dict[tuple[str, str, str, float], tuple[np.ndarray, np.ndarray]] = {}

    for i in range(0, len(my_jobs), batch_size):
        chunk = my_jobs[i : i + batch_size]
        items = []
        keys = []
        for _, csmi, ad, instr, ce in chunk:
            mf = featurize_fiora_mol(csmi)
            nad = norm_adduct(ad)
            items.append((mf, ADDUCT_TO_ID[nad], INST_TO_ID.get(instr, 0), float(ce)))
            keys.append((csmi, ad, instr, float(ce)))
        b = _to_dev(collate_fiora_items(items), device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(b)
        mzs = out["pred_mz"].float().cpu().numpy()
        prs = out["pred_probs"].float().cpu().numpy()
        vgs = out["valid_gate"].cpu().numpy()
        for j, key in enumerate(keys):
            local_cache[key] = exact_spec_to_numpy_peaks(mzs[j], prs[j], vgs[j])

    if world_size > 1:
        gathered = [None] * world_size if rank == 0 else None
        dist.gather_object(local_cache, gathered, dst=0)
        if rank != 0:
            return None
        full_cache: dict[tuple[str, str, str, float], tuple[np.ndarray, np.ndarray]] = {}
        for d in gathered:
            full_cache.update(d)
        return full_cache
    return local_cache


def score_panel_all_modes(
    ice_runner,
    val_groups,
    spec_cache: dict[tuple[str, str, str, float], tuple[np.ndarray, np.ndarray]],
    prep_cache: dict[tuple[str, str, str, float], tuple[np.ndarray, np.ndarray]],
    mode_map=None,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, np.ndarray]]]:
    """Single-pass scoring for entropy, cosine, and hybrid (0.5*ent + 0.5*cos) simultaneously."""
    modes = ("entropy", "cosine", "hybrid")
    mrrs = {m: [] for m in modes}
    r1s = {m: [] for m in modes}
    sims = {m: [] for m in modes}
    by_mode = {m: collections.defaultdict(lambda: [[], []]) for m in modes}
    by_ac = {m: collections.defaultdict(lambda: [[], []]) for m in modes}
    sc_maps: dict[str, dict[str, np.ndarray]] = {m: {} for m in modes}

    for gid, _, recs, cands in val_groups:
        q_preps = []
        for rec in recs:
            _, _, _, _, ad, ce, instr, _, peaks, _ = rec
            qm_raw = peaks[:, 0].astype(np.float64)
            qi_raw = peaks[:, 1].astype(np.float64)
            qm_e, qp_e = ice_runner.prep_query(
                qm_raw, qi_raw, ice_runner.FLOOR, ice_runner.TOPK, ice_runner.POWER, ice_runner.ENTW
            )
            if len(qm_e) > 0:
                q_preps.append((ad, instr, float(ce), qm_e, qp_e, qm_raw, qi_raw))
        if not q_preps:
            continue

        arrs = {m: [] for m in modes}
        per_cat = {m: collections.defaultdict(list) for m in modes}
        for c_idx, (_, csmi) in enumerate(cands):
            se_l, sc_l, sh_l = [], [], []
            cat_l = {m: collections.defaultdict(list) for m in modes}
            for ad, instr, ce, qm_e, qp_e, qm_r, qi_r in q_preps:
                key = (csmi, ad, instr, ce)
                raw_pr = spec_cache.get(key)
                if raw_pr is None or len(raw_pr[0]) == 0:
                    continue
                pr_e = prep_cache.get(key)
                if pr_e is None:
                    pr_e = ice_runner.prep_query(
                        raw_pr[0], raw_pr[1], ice_runner.FLOOR, ice_runner.TOPK, ice_runner.POWER, ice_runner.ENTW
                    )
                    prep_cache[key] = pr_e
                s_e = float(ice_runner.entropy_sim(qm_e, qp_e, pr_e[0], pr_e[1], ice_runner.TOL, ice_runner.PPM)) if len(pr_e[0]) > 0 else 0.0
                s_c = exact_cosine_score_np(qm_r, qi_r, raw_pr[0], raw_pr[1])
                s_h = 0.5 * s_e + 0.5 * s_c
                se_l.append(s_e)
                sc_l.append(s_c)
                sh_l.append(s_h)
                ac = "neg" if ad in NEG_ADDUCTS else ("na_k" if ad in NA_ADDUCTS else "pos")
                cat_l["entropy"][ac].append(s_e)
                cat_l["cosine"][ac].append(s_c)
                cat_l["hybrid"][ac].append(s_h)
            arrs["entropy"].append(float(np.mean(se_l)) if se_l else -1.0)
            arrs["cosine"].append(float(np.mean(sc_l)) if sc_l else -1.0)
            arrs["hybrid"].append(float(np.mean(sh_l)) if sh_l else -1.0)
            for m in modes:
                for ac, vals in cat_l[m].items():
                    per_cat[m][ac].append((c_idx, float(np.mean(vals))))

        for m in modes:
            sc_arr = np.asarray(arrs[m], dtype=np.float64)
            sc_maps[m][gid] = sc_arr
            if sc_arr[0] < 0:
                continue
            sims[m].append(float(sc_arr[0]))
            rk = 1 + int(np.sum(sc_arr[1:] >= float(sc_arr[0])))
            rr, r1 = 1.0 / rk, (1.0 if rk == 1 else 0.0)
            mrrs[m].append(rr)
            r1s[m].append(r1)
            if mode_map is not None and gid in mode_map:
                by_mode[m][mode_map[gid]][0].append(rr)
                by_mode[m][mode_map[gid]][1].append(r1)
                for ac, clist in per_cat[m].items():
                    cd = dict(clist)
                    if 0 in cd and len(cd) >= 2:
                        t_ac = cd[0]
                        rk_c = 1 + sum(1 for ci, v in cd.items() if ci != 0 and v >= t_ac)
                        by_ac[m][ac][0].append(1.0 / rk_c)
                        by_ac[m][ac][1].append(1.0 if rk_c == 1 else 0.0)

    out_by_mode: dict[str, dict[str, Any]] = {}
    for m in modes:
        om: dict[str, Any] = {
            "n": len(mrrs[m]),
            "mrr": round(float(np.mean(mrrs[m])) if mrrs[m] else 0.0, 5),
            "r1": round(float(np.mean(r1s[m])) if r1s[m] else 0.0, 5),
            "sim": round(float(np.mean(sims[m])) if sims[m] else 0.0, 5),
        }
        if mode_map is not None:
            om["by_mode"] = {
                k: {"n": len(v[0]), "mrr": round(float(np.mean(v[0])), 5), "r1": round(float(np.mean(v[1])), 5)}
                for k, v in sorted(by_mode[m].items()) if v[0]
            }
            om["by_adduct_group"] = {
                k: {"n": len(v[0]), "mrr": round(float(np.mean(v[0])), 5), "r1": round(float(np.mean(v[1])), 5)}
                for k, v in sorted(by_ac[m].items()) if v[0]
            }
        out_by_mode[m] = om
    return out_by_mode, sc_maps


def summarize_score_dict(groups, scores_map, mode_map=None) -> dict[str, Any]:
    mrrs, r1s = [], []
    by_mode = collections.defaultdict(lambda: [[], []])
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
    out: dict[str, Any] = {
        "n": len(mrrs),
        "mrr": round(float(np.mean(mrrs)) if mrrs else 0.0, 5),
        "r1": round(float(np.mean(r1s)) if r1s else 0.0, 5),
    }
    if mode_map is not None:
        out["by_mode"] = {
            k: {"n": len(v[0]), "mrr": round(float(np.mean(v[0])), 5), "r1": round(float(np.mean(v[1])), 5)}
            for k, v in sorted(by_mode.items()) if v[0]
        }
    return out


def evaluate_all_ddp(model, dc, ice_runner, val_jobs_sorted, device, rank, world_size, vg_foldk_enveda_np=None):
    spec_cache = predict_val_jobs_ddp(model, val_jobs_sorted, device, rank, world_size)
    if rank != 0:
        return None, None

    prep_cache: dict[tuple[str, str, str, float], tuple[np.ndarray, np.ndarray]] = {}
    neg_res, neg_sc = score_panel_all_modes(ice_runner, dc["vg_neg"], spec_cache, prep_cache)
    na_res, na_sc = score_panel_all_modes(ice_runner, dc["vg_na"], spec_cache, prep_cache)
    pos_res, pos_sc = score_panel_all_modes(ice_runner, dc["vg_pos"], spec_cache, prep_cache)
    enp_res, enp_sc = score_panel_all_modes(ice_runner, dc["vg_enveda_np"], spec_cache, prep_cache, mode_map=dc["vg_enveda_modes"])
    if vg_foldk_enveda_np is not None:
        foldk_enp_res, foldk_enp_sc = score_panel_all_modes(
            ice_runner, vg_foldk_enveda_np, spec_cache, prep_cache, mode_map=dc["vg_enveda_modes"]
        )
    else:
        foldk_enp_res, foldk_enp_sc = enp_res, enp_sc

    res_by_sim = {}
    scores_all = {}
    for smode in ("entropy", "cosine", "hybrid"):
        comp = round(0.55 * neg_res[smode]["mrr"] + 0.25 * na_res[smode]["mrr"] + 0.20 * pos_res[smode]["mrr"], 5)
        res_by_sim[smode] = {
            "comp_mrr": comp,
            "neg_np": neg_res[smode],
            "na_k": na_res[smode],
            "pos_np": pos_res[smode],
            "val_foldk_enveda_np": foldk_enp_res[smode],
            "val_enveda_np": enp_res[smode],
        }
        scores_all[smode] = {
            "neg_np": neg_sc[smode],
            "na_k": na_sc[smode],
            "pos_np": pos_sc[smode],
            "val_foldk_enveda_np": foldk_enp_sc[smode],
            "val_enveda_np": enp_sc[smode],
        }

    return res_by_sim, {"spec_cache": spec_cache, "panel_scores": scores_all}


def run_4paradigm_ensemble(dc, ice_runner, fiora_panel_scores: dict[str, Any], val_fold: int = 0) -> dict[str, Any] | None:
    gl_p = ICEBERG_DIR.parent / f"fold{val_fold}" / f"val_preds_glacier_fold{val_fold}.pkl"
    ic_p = ICEBERG_DIR.parent / f"fold{val_fold}" / f"val_preds_iceberg_fold{val_fold}.pkl"
    xc_p = ISOMERCROSS_DIR.parent / f"fold{val_fold}" / f"val_preds_isomercross_fold{val_fold}.pkl"
    if not (gl_p.exists() and ic_p.exists() and xc_p.exists()):
        return None

    with open(gl_p, "rb") as f:
        cache_gl = pickle.load(f)
    with open(ic_p, "rb") as f:
        cache_ic = pickle.load(f)
    with open(xc_p, "rb") as f:
        xc_preds = pickle.load(f)

    def _extract_gl_ic(groups):
        gl_m, ic_m = {}, {}
        for gid, _, recs, cands in groups:
            q_preps = []
            for rec in recs:
                _, _, _, _, ad, ce, instr, _, peaks, _ = rec
                qm, qp = ice_runner.prep_query(
                    peaks[:, 0].astype(np.float64), peaks[:, 1].astype(np.float64),
                    ice_runner.FLOOR, ice_runner.TOPK, ice_runner.POWER, ice_runner.ENTW,
                )
                if len(qm) > 0:
                    q_preps.append((ad, instr, float(ce), qm, qp))
            if not q_preps:
                continue
            sg, si = [], []
            for _, csmi in cands:
                gg = [
                    float(ice_runner.entropy_sim(qm, qp, cache_gl[(csmi, ad, instr, ce)][0], cache_gl[(csmi, ad, instr, ce)][1], ice_runner.TOL, ice_runner.PPM))
                    for ad, instr, ce, qm, qp in q_preps if (csmi, ad, instr, ce) in cache_gl
                ]
                ii = [
                    float(ice_runner.entropy_sim(qm, qp, cache_ic[(csmi, ad, instr, ce)][0], cache_ic[(csmi, ad, instr, ce)][1], ice_runner.TOL, ice_runner.PPM))
                    for ad, instr, ce, qm, qp in q_preps if (csmi, ad, instr, ce) in cache_ic
                ]
                sg.append(float(np.mean(gg)) if gg else np.nan)
                si.append(float(np.mean(ii)) if ii else np.nan)
            gl_m[gid] = np.asarray(sg, dtype=np.float64)
            ic_m[gid] = np.asarray(si, dtype=np.float64)
        return gl_m, ic_m

    panels = [
        ("neg_np", dc["vg_neg"], None),
        ("na_k", dc["vg_na"], None),
        ("pos_np", dc["vg_pos"], None),
        ("val_enveda_np", dc["vg_enveda_np"], dc["vg_enveda_modes"]),
    ]
    fwd = {name: _extract_gl_ic(grps) for name, grps, _ in panels}

    def _z(v):
        fin = np.isfinite(v)
        if fin.sum() < 2:
            return np.zeros_like(v)
        return np.where(fin, (v - float(v[fin].mean())) / max(float(v[fin].std()), 1e-6), 0.0)

    def _eval(wg, wi, wx, wf, f_key="hybrid", mode="zscore"):
        out = {}
        fi_map = fiora_panel_scores[f_key]
        for name, grps, mmap in panels:
            gl_m, ic_m = fwd[name]
            xc_m = xc_preds[name]
            fm = fi_map[name]
            blend = {}
            for gid, _, _, _ in grps:
                if gid not in gl_m or gid not in xc_m or gid not in fm:
                    continue
                vg, vi = gl_m[gid], ic_m[gid]
                vx, vf = xc_m[gid].astype(np.float64), fm[gid].astype(np.float64)
                if mode == "zscore":
                    blend[gid] = wg * _z(vg) + wi * _z(vi) + wx * _z(vx) + wf * _z(vf)
                else:
                    # Raw blend of forward models (GLACIER + ICEBERG + FIORA) + optional sigmoid(XC)
                    bx = 1.0 / (1.0 + np.exp(-np.clip(vx / 3.0, -20.0, 20.0)))
                    sc, wt = np.zeros_like(vx), np.zeros_like(vx)
                    for w, arr in ((wg, vg), (wi, vi), (wx, bx), (wf, vf)):
                        if w > 0:
                            ok = np.isfinite(arr)
                            sc = np.where(ok, sc + w * np.where(ok, arr, 0.0), sc)
                            wt = np.where(ok, wt + w, wt)
                    blend[gid] = np.where(wt > 0, sc / np.maximum(wt, 1e-6), -1.0)
            out[name] = summarize_score_dict(grps, blend, mode_map=mmap)
        out["comp_mrr"] = round(0.55 * out["neg_np"]["mrr"] + 0.25 * out["na_k"]["mrr"] + 0.20 * out["pos_np"]["mrr"], 5)
        out["weights"] = {"glacier": wg, "iceberg": wi, "isomercross": wx, "fiora": wf, "fiora_sim": f_key, "mode": mode}
        return out

    grid = [
        # Baselines
        ("base3_gl55_ic35_xc10_z",      0.55, 0.35, 0.10, 0.00, "hybrid",  "zscore"),
        ("base3_gl55_ic30_xc15_raw",    0.55, 0.30, 0.15, 0.00, "hybrid",  "raw"),
        ("base2_gl50_ic50_raw",         0.50, 0.50, 0.00, 0.00, "hybrid",  "raw"),
        # 3-Forward-Only (GLACIER + ICEBERG + FIORA)
        ("fwd3_gl45_ic30_fi25_raw",     0.45, 0.30, 0.00, 0.25, "hybrid",  "raw"),
        ("fwd3_gl45_ic35_fi20_raw",     0.45, 0.35, 0.00, 0.20, "hybrid",  "raw"),
        ("fwd3_gl50_ic30_fi20_raw",     0.50, 0.30, 0.00, 0.20, "entropy", "raw"),
        ("fwd3_gl45_ic30_fi25_z",       0.45, 0.30, 0.00, 0.25, "hybrid",  "zscore"),
        # 4-Paradigm Ensembles (GLACIER + ICEBERG + IsomerCross + FIORA)
        ("p4_gl48_ic30_xc10_fi12_z",    0.48, 0.30, 0.10, 0.12, "hybrid",  "zscore"),
        ("p4_gl45_ic28_xc10_fi17_z",    0.45, 0.28, 0.10, 0.17, "hybrid",  "zscore"),
        ("p4_gl42_ic28_xc10_fi20_z",    0.42, 0.28, 0.10, 0.20, "hybrid",  "zscore"),
        ("p4_gl40_ic25_xc10_fi25_z",    0.40, 0.25, 0.10, 0.25, "hybrid",  "zscore"),
        ("p4_gl38_ic24_xc10_fi28_z",    0.38, 0.24, 0.10, 0.28, "hybrid",  "zscore"),
        ("p4_gl40_ic25_xc12_fi23_z",    0.40, 0.25, 0.12, 0.23, "hybrid",  "zscore"),
        ("p4_gl45_ic25_xc12_fi18_z",    0.45, 0.25, 0.12, 0.18, "hybrid",  "zscore"),
        ("p4_gl42_ic28_xc10_fi20_ent_z",0.42, 0.28, 0.10, 0.20, "entropy", "zscore"),
        ("p4_gl42_ic28_xc10_fi20_cos_z",0.42, 0.28, 0.10, 0.20, "cosine",  "zscore"),
        ("p4_gl45_ic28_xc10_fi17_raw",  0.45, 0.28, 0.10, 0.17, "hybrid",  "raw"),
        ("p4_gl40_ic25_xc10_fi25_raw",  0.40, 0.25, 0.10, 0.25, "hybrid",  "raw"),
        ("p4_gl35_ic25_xc15_fi25_z",    0.35, 0.25, 0.15, 0.25, "hybrid",  "zscore"),
        ("p4_gl30_ic25_xc15_fi30_z",    0.30, 0.25, 0.15, 0.30, "hybrid",  "zscore"),
    ]
    return {tag: _eval(wg, wi, wx, wf, fk, md) for tag, wg, wi, wx, wf, fk, md in grid}


@torch.no_grad()
def benchmark_inference_1gpu(model: FioraPosNegModel, dc, device: torch.device, n_mols: int = 400, n_cands: int = 25) -> dict[str, Any]:
    """Benchmark cold featurization + 1-GPU forward pass for 400 mols x 25 cands = 10,000 pairs."""
    model.eval()
    groups = (dc["vg_neg"] + dc["vg_pos"] + dc["vg_na"] + dc["vg_enveda_np"])
    all_smis = list({csmi for g in groups for _, csmi in g[3]})
    featurize_fiora_mol.cache_clear()
    sample_smis = all_smis[: min(1000, len(all_smis))]
    t_f0 = time.time()
    cached_mfs = [featurize_fiora_mol(s) for s in sample_smis]
    ms_per_mol = 1000.0 * (time.time() - t_f0) / max(len(sample_smis), 1)

    total_pairs = n_mols * n_cands
    jobs = [(cached_mfs[i % len(cached_mfs)], i % 6, i % 2, 30.0) for i in range(total_pairs)]
    bs = 64

    # Warmup
    b0 = _to_dev(collate_fiora_items(jobs[:bs]), device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _ = model(b0)
    torch.cuda.synchronize(device)

    t0 = time.time()
    for i in range(0, total_pairs, bs):
        b = _to_dev(collate_fiora_items(jobs[i : i + bs]), device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = model(b)
    torch.cuda.synchronize(device)
    dt_gpu = time.time() - t0

    return {
        "gpu_name": torch.cuda.get_device_name(device),
        "n_mols": n_mols,
        "n_cands": n_cands,
        "total_pairs": total_pairs,
        "cold_featurize_ms_per_mol": round(ms_per_mol, 3),
        "gpu_forward_s_1gpu": round(dt_gpu, 3),
        "pairs_per_sec_1gpu": round(total_pairs / max(dt_gpu, 1e-6), 1),
        "ms_per_mol_1gpu_5090": round(1000.0 * dt_gpu / total_pairs, 3),
        "est_t4_400x25_e2e_s": round(dt_gpu * 5.5 + (total_pairs * ms_per_mol / 1000.0) / 4.0, 2),
    }


def update_ema(ema_model: nn.Module, raw_model: nn.Module, step: int, max_decay: float = 0.995):
    decay = min(max_decay, (1.0 + step) / (10.0 + step))
    with torch.no_grad():
        for ep, mp in zip(ema_model.parameters(), raw_model.parameters()):
            ep.mul_(decay).add_(mp, alpha=1.0 - decay)


# ---------------------------------------------------------------------------
# 6. Main 4-GPU DDP Training Loop
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Train All-Polarity FIORA-PosNeg (4-GPU DDP)")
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
    p.add_argument("--out-dir", type=str, default="")
    p.add_argument("--epochs", type=int, default=36)
    p.add_argument("--steps-per-epoch", type=int, default=400)
    p.add_argument("--eval-every", type=int, default=2)
    p.add_argument("--batch-queries", type=int, default=20)
    p.add_argument("--n-decoys", type=int, default=5)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--wd", type=float, default=1e-2)
    p.add_argument("--ema-decay", type=float, default=0.995)
    p.add_argument("--cos-weight", type=float, default=0.45)
    p.add_argument("--contr-weight", type=float, default=0.40)
    p.add_argument("--contr-tau", type=float, default=0.07)
    p.add_argument("--prec-weight", type=float, default=0.05)
    p.add_argument("--num-workers", type=int, default=6)
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--d-edge", type=int, default=64)
    p.add_argument("--n-gnn-layers", type=int, default=8)
    p.add_argument("--n-comp-layers", type=int, default=3)
    p.add_argument("--bucket-probs", type=str, default="0.28,0.14,0.22,0.14,0.16,0.06")
    p.add_argument("--smoke", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    t_start = time.time()

    ws = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    lrank = int(os.environ.get("LOCAL_RANK", "0"))
    if ws > 1:
        torch.cuda.set_device(lrank)
        dist.init_process_group("nccl", init_method="env://", timeout=datetime.timedelta(minutes=30))
    device = torch.device(f"cuda:{lrank}" if torch.cuda.is_available() else "cpu")

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    random.seed(SEED + rank + args.val_fold * 131)
    np.random.seed(SEED + rank + args.val_fold * 131)
    torch.manual_seed(SEED + rank + args.val_fold * 131)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED + rank + args.val_fold * 131)

    out_dir = Path(args.out_dir) if args.out_dir else (OUT_DIR.parent / f"fold{args.val_fold}")
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"[init] Paradigm 5 FIORA-PosNeg (From-Scratch, 100% NIST-Free) | fold={args.val_fold} | "
            f"exclude_enveda_np={args.exclude_enveda_np} | ws={ws} | GPU={torch.cuda.get_device_name(device)}",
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

    sys.path.insert(0, "/workspace/casmi26/src/models")
    import train_iceberg_posneg as _ti

    ice_runner = _ti.setup_iceberg_env() if rank == 0 else None
    t_data = time.time()
    dc = None
    if rank == 0 and not cache_path.exists():
        import train_glacier_posneg as _tg

        dc = _tg.prepare_all_data(_ti._DataPrepRunnerAdapter(ice_runner), args)
        tmp_cache = cache_path.with_suffix(".tmp.pkl")
        with open(tmp_cache, "wb") as f:
            pickle.dump(dc, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_cache, cache_path)
        print(
            f"[data] Built & cached leak-free Fold-{args.val_fold} dataset to {cache_path} "
            f"({cache_path.stat().st_size / 1e6:.1f} MB) in {time.time() - t_data:.1f}s",
            flush=True,
        )
    if ws > 1:
        dist.barrier()
    if dc is None:
        assert cache_path.exists(), f"Missing Fold-{args.val_fold} data cache: {cache_path}"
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
    leaks = audit.get("leaks", {})
    assert all(int(v) == 0 for v in leaks.values()), f"Non-zero leaks in data cache: {leaks}"

    vg_foldk_enveda_np = None
    if rank == 0:
        vg_foldk_enveda_np, foldk_enp_audit = _ti.build_foldk_enveda_np_subset(
            vg_enveda_np=dc["vg_enveda_np"],
            val_fold=args.val_fold,
            train_records=dc["train_records"],
        )
        audit["val_foldk_enveda_np_audit"] = foldk_enp_audit

    val_jobs_sorted = collect_sorted_val_jobs([dc["vg_neg"], dc["vg_na"], dc["vg_pos"], dc["vg_enveda_np"]])
    if rank == 0:
        fka = audit["val_foldk_enveda_np_audit"]
        print(
            f"[data] Loaded {cache_path.name} in {time.time() - t_data:.1f}s | train={len(dc['train_records']):,} | "
            f"val_jobs={len(val_jobs_sorted):,} | leaks={leaks} | "
            f"val_fold{args.val_fold}_enveda_np n={len(vg_foldk_enveda_np)} "
            f"(leaks: raw={fka['leak_foldk_raw']}, canon={fka['leak_foldk_canon']}, enp_sub={fka['leak_foldk_enveda_np']})",
            flush=True,
        )

    model = FioraPosNegModel(
        d_model=args.d_model,
        d_edge=args.d_edge,
        n_heads=8,
        d_ff=args.d_model * 3,
        n_gnn_layers=args.n_gnn_layers,
        n_comp_layers=args.n_comp_layers,
        dropout=0.08,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    if rank == 0:
        print(
            f"[model] FIORA-PosNeg params={n_params:,} ({n_params / 1e6:.2f}M) | "
            f"est_fp16={n_params * 2 / 1e6:.2f} MB",
            flush=True,
        )

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    ddp_model = DDP(model, device_ids=[lrank], find_unused_parameters=False) if ws > 1 else model

    epochs = 1 if args.smoke else args.epochs
    steps_per_epoch = 6 if args.smoke else args.steps_per_epoch
    bucket_probs = [float(x) for x in args.bucket_probs.split(",")]
    ds = FioraContrastiveDataset(
        train_records=dc["train_records"],
        idx_by_bucket=dc["idx_by_bucket"],
        cdf_by_bucket=dc["cdf_by_bucket"],
        train_isomers=dc["train_isomers"],
        bucket_probs=bucket_probs,
        batch_queries=args.batch_queries,
        n_decoys=args.n_decoys,
        steps_per_rank=steps_per_epoch,
        rank=rank,
        base_seed=SEED + 9100 + args.val_fold * 1337,
    )

    total_steps = epochs * steps_per_epoch
    warmup_steps = min(steps_per_epoch, max(1, total_steps // 15))
    decay_p, nodecay_p = [], []
    for name, p in ddp_model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or name.endswith("bias") or "norm" in name.lower() or "emb" in name.lower():
            nodecay_p.append(p)
        else:
            decay_p.append(p)
    opt = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": args.wd}, {"params": nodecay_p, "weight_decay": 0.0}],
        lr=args.lr,
        betas=(0.9, 0.98),
    )

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    ckpt_path = out_dir / f"fiora_posneg_fold{args.val_fold}_fp16.pt"
    preds_path = out_dir / f"val_preds_fiora_fold{args.val_fold}.pkl"
    metrics_path = out_dir / "metrics.json"

    history: list[dict[str, Any]] = []
    best_comp = -1.0
    best_epoch = 0
    best_sim_mode = "hybrid"
    global_step = 0
    t_train = time.time()

    loader = DataLoader(
        ds,
        batch_size=None,
        num_workers=args.num_workers,
        pin_memory=True,
        prefetch_factor=2 if args.num_workers > 0 else None,
        persistent_workers=(args.num_workers > 0 and not args.smoke),
    )

    for ep in range(1, epochs + 1):
        t_ep = time.time()
        ds.set_epoch(ep)
        ddp_model.train()
        acc_tot = acc_cos = acc_ent = acc_rk = acc_pr = acc_r1 = 0.0
        n_st = 0

        for pack in loader:
            batch = _to_dev(pack["batch"], device)
            targ = pack["targ"].to(device, non_blocking=True)
            n_q = int(pack["n_q"])
            d_counts = pack["d_counts"]

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = ddp_model(batch)

            q_mz = out["pred_mz"][:n_q]
            q_pr = out["pred_probs"][:n_q]
            q_vg = out["valid_gate"][:n_q]
            q_pmz = out["prec_mz"][:n_q]

            cos_q, ent_q, prec_l1 = exact_mass_coalesce_and_sim(
                q_mz, q_pr, q_vg, targ[:, :, 0], targ[:, :, 1], q_pmz
            )
            l_cos = (1.0 - cos_q).mean()
            l_ent = (1.0 - ent_q).mean()
            l_spec = args.cos_weight * l_cos + (1.0 - args.cos_weight) * l_ent
            l_prec = prec_l1.mean()

            # Hard same-formula isomer contrastive ranking loss on combined exact-mass similarity
            l_rank = torch.zeros((), device=device, dtype=torch.float32)
            r1_hit = 0.0
            n_r1 = 0
            if out["pred_mz"].shape[0] > n_q:
                rep_idx = torch.tensor(
                    [qi for qi, cnt in enumerate(d_counts) for _ in range(cnt)],
                    device=device,
                    dtype=torch.long,
                )
                d_mz = out["pred_mz"][n_q:]
                d_pr = out["pred_probs"][n_q:]
                d_vg = out["valid_gate"][n_q:]
                d_pmz = out["prec_mz"][n_q:]
                cos_d, ent_d, _ = exact_mass_coalesce_and_sim(
                    d_mz, d_pr, d_vg, targ[rep_idx, :, 0], targ[rep_idx, :, 1], d_pmz
                )
                sim_q = args.cos_weight * cos_q + (1.0 - args.cos_weight) * ent_q
                sim_d = args.cos_weight * cos_d + (1.0 - args.cos_weight) * ent_d

                r_terms = []
                off = 0
                for qi, cnt in enumerate(d_counts):
                    if cnt > 0:
                        sv = torch.cat([sim_q[qi : qi + 1], sim_d[off : off + cnt]], dim=0)
                        logits = (sv / args.contr_tau).unsqueeze(0)
                        r_terms.append(F.cross_entropy(logits, torch.zeros(1, device=device, dtype=torch.long)))
                        if float(sv[0].item()) > float(sv[1:].max().item()):
                            r1_hit += 1.0
                        n_r1 += 1
                        off += cnt
                if r_terms:
                    l_rank = torch.stack(r_terms).mean()

            loss = l_spec + args.contr_weight * l_rank + args.prec_weight * l_prec
            if not torch.isfinite(loss):
                loss = out["pred_probs"].sum() * 0.0
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), 1.0)
            opt.step()
            sched.step()
            global_step += 1
            update_ema(ema_model, model, global_step, max_decay=args.ema_decay)

            acc_tot += float(loss.item())
            acc_cos += float(cos_q.mean().item())
            acc_ent += float(ent_q.mean().item())
            acc_rk += float(l_rank.item())
            acc_pr += float(l_prec.item())
            acc_r1 += (r1_hit / max(n_r1, 1)) if n_r1 > 0 else 0.0
            n_st += 1

        dt_ep = time.time() - t_ep
        if rank == 0:
            print(
                f"[ep {ep:02d}/{epochs:02d}] tot={acc_tot/n_st:.4f} | cos_sim={acc_cos/n_st:.4f} "
                f"ent_sim={acc_ent/n_st:.4f} rank={acc_rk/n_st:.4f} tr_r1={acc_r1/n_st:.4f} | "
                f"lr={sched.get_last_lr()[0]:.2e} | {dt_ep:.1f}s ({dt_ep/n_st*1000:.0f} ms/st)",
                flush=True,
            )

        if args.smoke:
            ev_map, _ = evaluate_all_ddp(
                ema_model, dc, ice_runner, val_jobs_sorted, device, rank, ws, vg_foldk_enveda_np=vg_foldk_enveda_np
            )
            if rank == 0:
                ev = ev_map["hybrid"]
                print(
                    f"[smoke] PASS! hybrid comp={ev['comp_mrr']:.5f} | ent={ev_map['entropy']['comp_mrr']:.5f} | "
                    f"cos={ev_map['cosine']['comp_mrr']:.5f} | "
                    f"val_fold{args.val_fold}_enp={ev['val_foldk_enveda_np']['mrr']:.5f} | "
                    f"all_enp={ev['val_enveda_np']['mrr']:.5f}",
                    flush=True,
                )
            break

        if ep % args.eval_every == 0 or ep == epochs:
            t_ev = time.time()
            ev_map, _ = evaluate_all_ddp(
                ema_model, dc, ice_runner, val_jobs_sorted, device, rank, ws, vg_foldk_enveda_np=vg_foldk_enveda_np
            )
            if rank == 0:
                ev_h = ev_map["hybrid"]
                ev_e = ev_map["entropy"]
                ev_c = ev_map["cosine"]
                ep_best_mode = max(("hybrid", "entropy", "cosine"), key=lambda m: ev_map[m]["comp_mrr"])
                ep_best_comp = ev_map[ep_best_mode]["comp_mrr"]
                row = {
                    "epoch": ep,
                    "train_loss": round(acc_tot / n_st, 5),
                    "train_cos_sim": round(acc_cos / n_st, 5),
                    "train_ent_sim": round(acc_ent / n_st, 5),
                    "train_rank": round(acc_rk / n_st, 5),
                    "train_r1": round(acc_r1 / n_st, 5),
                    "eval_s": round(time.time() - t_ev, 1),
                    "hybrid": ev_h,
                    "entropy": ev_e,
                    "cosine": ev_c,
                }
                history.append(row)
                mark = ""
                if ep_best_comp > best_comp:
                    best_comp = ep_best_comp
                    best_epoch = ep
                    best_sim_mode = ep_best_mode
                    mark = f" *BEST({ep_best_mode})*"
                    torch.save(
                        {
                            "model_type": "FIORA-PosNeg",
                            "val_fold": int(args.val_fold),
                            "exclude_enveda_np": bool(args.exclude_enveda_np),
                            "config": model.cfg,
                            "state_dict": {
                                k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu())
                                for k, v in ema_model.state_dict().items()
                            },
                            "epoch": int(best_epoch),
                            "best_sim_mode": best_sim_mode,
                            "comp_mrr": float(best_comp),
                            "metrics": ev_map,
                        },
                        ckpt_path,
                    )
                print(
                    f"  [eval ep {ep:02d}] hyb={ev_h['comp_mrr']:.5f} (ent={ev_e['comp_mrr']:.5f} cos={ev_c['comp_mrr']:.5f}) | "
                    f"neg={ev_h['neg_np']['mrr']:.5f}(r1={ev_h['neg_np']['r1']:.4f}) "
                    f"na={ev_h['na_k']['mrr']:.5f}(r1={ev_h['na_k']['r1']:.4f}) "
                    f"pos={ev_h['pos_np']['mrr']:.5f}(r1={ev_h['pos_np']['r1']:.4f}) | "
                    f"fold{args.val_fold}_enp={ev_h['val_foldk_enveda_np']['mrr']:.5f}"
                    f"(r1={ev_h['val_foldk_enveda_np']['r1']:.4f},n={ev_h['val_foldk_enveda_np']['n']}) | "
                    f"all_enp={ev_h['val_enveda_np']['mrr']:.5f} ({time.time()-t_ev:.1f}s){mark}",
                    flush=True,
                )
                metrics_path.write_text(
                    json.dumps(
                        {
                            "model": "FIORA-PosNeg",
                            "val_fold": int(args.val_fold),
                            "exclude_enveda_np": bool(args.exclude_enveda_np),
                            "params": n_params,
                            "best_epoch": best_epoch,
                            "best_sim_mode": best_sim_mode,
                            "best_comp_mrr": best_comp,
                            "history": history,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )

    if not args.smoke:
        if ws > 1:
            dist.barrier()
        # Reload fp16 checkpoint with strict=True & weights_only=True to verify integrity!
        if rank == 0:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            bad = sum((~torch.isfinite(v.float())).sum().item() for v in ckpt["state_dict"].values() if v.is_floating_point())
            assert bad == 0, f"Found {bad} NaN/Inf values in {ckpt_path}!"
            ema_model.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in ckpt["state_dict"].items()}, strict=True)
        if ws > 1:
            for pm in ema_model.parameters():
                dist.broadcast(pm.data, src=0)
            dist.barrier()

        final_eval, final_preds = evaluate_all_ddp(
            ema_model, dc, ice_runner, val_jobs_sorted, device, rank, ws, vg_foldk_enveda_np=vg_foldk_enveda_np
        )
        if rank == 0:
            with open(preds_path, "wb") as f:
                pickle.dump(final_preds, f, protocol=pickle.HIGHEST_PROTOCOL)

            ens4 = run_4paradigm_ensemble(dc, ice_runner, final_preds["panel_scores"], val_fold=args.val_fold)
            if ens4 is not None:
                print("\n[ensemble] Computing 4-Paradigm Ensemble (GLACIER + ICEBERG + IsomerCross + FIORA-PosNeg)...", flush=True)
                for tag, r in ens4.items():
                    print(
                        f"  {tag:30s} | comp={r['comp_mrr']:.5f} | neg={r['neg_np']['mrr']:.5f}(r1={r['neg_np']['r1']:.4f}) | "
                        f"na={r['na_k']['mrr']:.5f}(r1={r['na_k']['r1']:.4f}) | pos={r['pos_np']['mrr']:.5f}(r1={r['pos_np']['r1']:.4f}) | "
                        f"enp={r['val_enveda_np']['mrr']:.5f}(r1={r['val_enveda_np']['r1']:.4f})",
                        flush=True,
                    )
            else:
                print(
                    f"\n[ensemble] Skipped 4-paradigm blend (no cached GLACIER/ICEBERG/IsomerCross val_preds for fold {args.val_fold}).",
                    flush=True,
                )

            bench = benchmark_inference_1gpu(ema_model, dc, device, n_mols=400, n_cands=25)
            ckpt_mb = round(ckpt_path.stat().st_size / 1e6, 2)
            summary = {
                "model": "FIORA-PosNeg",
                "val_fold": int(args.val_fold),
                "exclude_enveda_np": bool(args.exclude_enveda_np),
                "params": n_params,
                "ckpt_path": str(ckpt_path),
                "ckpt_size_mb": ckpt_mb,
                "preds_path": str(preds_path),
                "best_epoch": best_epoch,
                "best_sim_mode": best_sim_mode,
                "train_time_s": round(time.time() - t_train, 1),
                "total_time_s": round(time.time() - t_start, 1),
                "audit": audit,
                "verification": {"weights_only": True, "strict": True, "nan_inf_count": 0},
                "standalone_best": final_eval,
                "ensemble_4paradigm": ens4,
                "benchmark_1gpu": bench,
                "history": history,
            }
            metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            ev_b = final_eval[best_sim_mode]
            print(
                f"\n[DONE] FIORA-PosNeg Fold-{args.val_fold} | ckpt={ckpt_mb} MB | best_ep={best_epoch} ({best_sim_mode}) | "
                f"comp={ev_b['comp_mrr']:.5f} | neg={ev_b['neg_np']['mrr']:.5f} | na={ev_b['na_k']['mrr']:.5f} | "
                f"pos={ev_b['pos_np']['mrr']:.5f} | "
                f"fold{args.val_fold}_enp={ev_b['val_foldk_enveda_np']['mrr']:.5f} "
                f"(r1={ev_b['val_foldk_enveda_np']['r1']:.4f}, n={ev_b['val_foldk_enveda_np']['n']}) | "
                f"all_enp={ev_b['val_enveda_np']['mrr']:.5f}",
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
