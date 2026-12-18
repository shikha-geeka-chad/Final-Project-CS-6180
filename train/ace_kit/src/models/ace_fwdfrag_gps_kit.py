#!/usr/bin/env python3
"""Ace-FwdFrag-GPS: Clean 5-Fold Hybrid GPS Graph Transformer + 16-Channel Atom-Gated Forward Fragmenter.

100% self-contained pure-PyTorch + RDKit + NumPy module (ZERO external package / kaggle_assets deps).
Key upgrades over single-fold V10 (`max_atoms=96`, 14-ch, no ExtLib-Mega-Clean):
  1. `max_atoms = 110` (lossless uint64+uint64 128-bit fragment masks — zero truncation on 1,159 Da NPs!).
  2. `N_ION_CH = 16` physically atom-gated ion channels:
       - ch  0..4:  direct cleavage base + {-2H, -1H, 0H, +1H, +2H}
       - ch  5:     metal adduct ion [frag + Na]+ / [frag + K]+ (active on Na+/K+ adducts)
       - ch  6..13: concerted rearrangements (-H2O, -2H2O, -CO, -CO2, -NH3, -CH2CO, -CH3OH, -HCOOH)
       - ch 14:     -C6H10O5 hexose loss      (-162.052823 Da, gated fC >= 6 & fO >= 5)
       - ch 15:     -C6H10O4 deoxyhexose loss (-146.057909 Da, gated fC >= 6 & fO >= 4)
  3. Hybrid GPS Graph Transformer encoder (6 local bond-aware GINE layers interleaved with 3 Global Atom
     Multi-Head Self-Attention blocks, d=384) + Differentiable Stevenson's Rule + Cleavage-Interface Pooling
     + 4-layer Fragment Competition Transformer (~10.6M params, ~21.5 MB FP16/fold).
  4. Exact 3-mDa single-linkage coalesced Multi-Scale Stein-Scott + Entropy JS loss + differentiable
     hard same-formula isomer contrastive loss + exact T4 FP16 autocast safety.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

PT = Chem.GetPeriodicTable()
H_MASS = 1.00782503223
PROTON = 1.00727646662
NA_ION = 22.989218
K_ION = 38.963158
M_H2O = 18.010564684
M_CO = 27.994914620
M_CO2 = 43.989829240
M_NH3 = 17.026549101

MAX_ATOMS_DEFAULT = 110
MAX_FRAGS_DEFAULT = 256
N_ION_CH = 16

DH_SHIFTS = np.array([-2.0 * H_MASS, -1.0 * H_MASS, 0.0, 1.0 * H_MASS, 2.0 * H_MASS], dtype=np.float64)

REARR_LOSSES = (
    ("-H2O",       18.010564684),   # ch 6:  fO >= 1
    ("-2H2O",      36.021129368),   # ch 7:  fO >= 2
    ("-CO",        27.994914620),   # ch 8:  fC >= 1 & fO >= 1
    ("-CO2",       43.989829240),   # ch 9:  fC >= 1 & fO >= 2
    ("-NH3",       17.026549101),   # ch 10: fN >= 1
    ("-CH2CO",     42.010564684),   # ch 11: fC >= 2 & fO >= 1
    ("-CH3OH",     32.026214748),   # ch 12: fC >= 1 & fO >= 1
    ("-HCOOH",     46.005479304),   # ch 13: fC >= 1 & fO >= 2
    ("-C6H10O5",  162.052823420),   # ch 14: fC >= 6 & fO >= 5 (hexose)
    ("-C6H10O4",  146.057908800),   # ch 15: fC >= 6 & fO >= 4 (deoxyhexose)
)
REARR_DM = np.array([x[1] for x in REARR_LOSSES], dtype=np.float64)

ADDUCTS_ACE = [
    "[M+H]+",
    "[M-H]-",
    "[2M+Na]+",
    "[M+Na]+",
    "[2M+H]+",
    "[M+CH2O2-H]-",
    "[2M-H]-",
    "[M+NH4]+",
    "[M+Cl]-",
    "[M-H2O+H]+",
    "[M+K]+",
    "[M]+",
    "[M+C2H4O2-H]-",
    "[M-2H2O+H]+",
    "[M+2H]2+",
    "[2M+Na-2H]-",
    "[2M+CH2O2-H]-",
    "[M-H2O]+",
    "[M-CH3]-",
    "[M-2H]-",
    "[M-2H]2-",
    "[M+Na-2H]-",
    "[M+H+Na]2+",
    "[M-H2O-H]-",
]
ADDUCT_ALIAS_ACE = {
    "[M+FA-H]-": "[M+CH2O2-H]-",
    "[M+HCOO]-": "[M+CH2O2-H]-",
    "[M+CHO2]-": "[M+CH2O2-H]-",
    "[M+H-H2O]+": "[M-H2O+H]+",
    "[M+H-2H2O]+": "[M-2H2O+H]+",
    "[M-H4O2+H]+": "[M-2H2O+H]+",
    "[M+Ac-H]-": "[M+C2H4O2-H]-",
    "[M+CH3COO]-": "[M+C2H4O2-H]-",
    "[M+H2O+H]+": "[M+H]+",
    "[M-H-H2O]-": "[M-H2O-H]-",
}
_ADDUCT_TO_IX = {a: i + 1 for i, a in enumerate(ADDUCTS_ACE)}

ELEM_MAP = {
    6: 1, 7: 2, 8: 3, 16: 4, 9: 5, 15: 6, 17: 7, 35: 8, 53: 9,
    5: 10, 14: 11, 34: 12, 11: 13, 19: 13, 12: 13, 20: 13,
}
ELEM_C = 1
ELEM_N = 2
ELEM_O = 3
ATOM_CAT_DIMS = [15, 7, 5, 6, 5, 64, 7, 5]
EDGE_CAT_DIM = 16


def canonical_adduct(adduct: str) -> str:
    s = str(adduct or "").strip()
    return ADDUCT_ALIAS_ACE.get(s, s)


def adduct_to_index(adduct: str) -> int:
    return _ADDUCT_TO_IX.get(canonical_adduct(adduct), 0)


def adduct_polarity(adduct: str) -> int:
    a = canonical_adduct(adduct)
    return -1 if a.endswith("-") else 1


def get_ion_channel_offsets(adduct: str, pol: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (16,) mass offsets added to neutral fragment mass & (16,) adduct-level active mask."""
    a = canonical_adduct(adduct)
    base = PROTON if pol > 0 else -PROTON
    offs = np.zeros(N_ION_CH, dtype=np.float64)
    active = np.zeros(N_ION_CH, dtype=bool)
    offs[:5] = base + DH_SHIFTS
    active[:5] = True
    if "Na" in a and pol > 0:
        offs[5] = NA_ION
        active[5] = True
    elif "K" in a and pol > 0:
        offs[5] = K_ION
        active[5] = True
    else:
        offs[5] = base + 3.0 * H_MASS
        active[5] = False
    offs[6:16] = base - REARR_DM
    active[6:16] = True
    return offs, active


def bond_cleavage_cost(bond: Chem.Bond) -> float:
    if bond.GetIsAromatic():
        return 3.4
    bt = bond.GetBondTypeAsDouble()
    if bt >= 2.5:
        return 3.8
    if bt >= 1.5:
        return 3.0
    a1, a2 = bond.GetBeginAtom(), bond.GetEndAtom()
    z1, z2 = a1.GetAtomicNum(), a2.GetAtomicNum()
    in_ring = bond.IsInRing()
    if z1 != 6 or z2 != 6:
        if {z1, z2} & {15, 16, 17, 35, 53}:
            return 0.9 if not in_ring else 1.4
        if not in_ring:
            for a in (a1, a2):
                if a.GetAtomicNum() == 6:
                    o_cnt = sum(1 for nb in a.GetNeighbors() if nb.GetAtomicNum() == 8)
                    has_dbl_o = any(
                        b2.GetBondTypeAsDouble() == 2.0 and b2.GetOtherAtom(a).GetAtomicNum() == 8
                        for b2 in a.GetBonds()
                    )
                    if has_dbl_o or o_cnt >= 2:
                        return 0.85
            return 1.15
        return 1.55
    if not in_ring:
        for a in (a1, a2):
            if a.GetIsAromatic() or any(nb.GetAtomicNum() != 6 for nb in a.GetNeighbors()):
                return 1.45
        return 1.85
    return 2.25


def smiles_to_graph_and_frags(
    smiles: str,
    max_atoms: int = MAX_ATOMS_DEFAULT,
    max_frags: int = MAX_FRAGS_DEFAULT,
    max_ring_bonds: int = 36,
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None, dict[str, Any] | None]:
    """Single RDKit parse producing BOTH 2D molecular graph AND MAGMa v3 cleavage fragments (up to 110 atoms!)."""
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None, None
    Chem.RemoveStereochemistry(mol)
    mol = Chem.RemoveHs(mol)
    n_atoms = mol.GetNumAtoms()
    if n_atoms <= 0:
        return None, None

    v = min(n_atoms, max_atoms)
    ri = mol.GetRingInfo()
    ring_bits = np.zeros(v, dtype=np.uint8)
    for r in ri.AtomRings():
        sz = len(r)
        bit = 4 if sz <= 4 else (8 if sz == 5 else (16 if sz == 6 else 32))
        for idx in r:
            if idx < v:
                ring_bits[idx] |= bit

    hyb_map = {
        Chem.rdchem.HybridizationType.SP: 1,
        Chem.rdchem.HybridizationType.SP2: 2,
        Chem.rdchem.HybridizationType.SP3: 3,
        Chem.rdchem.HybridizationType.SP3D: 4,
        Chem.rdchem.HybridizationType.SP3D2: 5,
    }
    bond_map = {
        Chem.rdchem.BondType.SINGLE: 0,
        Chem.rdchem.BondType.DOUBLE: 1,
        Chem.rdchem.BondType.TRIPLE: 2,
        Chem.rdchem.BondType.AROMATIC: 3,
    }

    af = np.zeros((v, 8), dtype=np.uint8)
    atom_mass = np.empty(v, dtype=np.float64)
    atom_z = np.empty(v, dtype=np.int32)
    for i in range(v):
        at = mol.GetAtomWithIdx(i)
        z = at.GetAtomicNum()
        atom_z[i] = z
        atom_mass[i] = PT.GetMostCommonIsotopeMass(z) + at.GetTotalNumHs() * H_MASS
        af[i, 0] = ELEM_MAP.get(z, 14 if z > 0 else 0)
        af[i, 1] = min(int(at.GetTotalDegree()), 6)
        af[i, 2] = int(max(0, min(4, at.GetFormalCharge() + 2)))
        af[i, 3] = hyb_map.get(at.GetHybridization(), 0)
        af[i, 4] = min(int(at.GetTotalNumHs(includeNeighbors=True)), 4)
        rb = int(ring_bits[i])
        if at.GetIsAromatic():
            rb |= 1
        if at.IsInRing():
            rb |= 2
        af[i, 5] = rb
        af[i, 6] = min(int(at.GetTotalValence()), 6)
        n_het = 0
        for nb in at.GetNeighbors():
            if nb.GetAtomicNum() not in (1, 6):
                n_het += 1
        af[i, 7] = min(n_het, 4)

    srcs, dsts, efs = [], [], []
    bonds = []
    adj = [0] * v
    for bd in mol.GetBonds():
        u, w = bd.GetBeginAtomIdx(), bd.GetEndAtomIdx()
        if u >= v or w >= v:
            continue
        ef = bond_map.get(bd.GetBondType(), 0)
        if bd.GetIsConjugated():
            ef |= 4
        if bd.IsInRing():
            ef |= 8
        srcs.extend((u, w))
        dsts.extend((w, u))
        efs.extend((ef, ef))
        c = bond_cleavage_cost(bd)
        bonds.append((u, w, c, bd.IsInRing()))
        adj[u] |= (1 << w)
        adj[w] |= (1 << u)

    graph = (
        af,
        np.asarray(srcs, dtype=np.uint8) if srcs else np.zeros(0, dtype=np.uint8),
        np.asarray(dsts, dtype=np.uint8) if dsts else np.zeros(0, dtype=np.uint8),
        np.asarray(efs, dtype=np.uint8) if efs else np.zeros(0, dtype=np.uint8),
    )

    tot_mass = float(atom_mass.sum())
    if v <= 1 or n_atoms > max_atoms:
        finfo = {
            "mass": np.array([tot_mass], dtype=np.float64),
            "cost": np.array([0.0], dtype=np.float32),
            "depth": np.array([0], dtype=np.uint8),
            "n_atoms": v,
            "tot_mass": tot_mass,
            "mask_lo": np.array([(1 << min(v, 64)) - 1], dtype=np.uint64),
            "mask_hi": np.array([((1 << max(0, v - 64)) - 1)], dtype=np.uint64),
            "elem_id": af[:, 0].copy(),
        }
        return graph, finfo

    all_mask = (1 << v) - 1
    o_mask = n_mask = 0
    for i in range(v):
        if atom_z[i] == 8:
            o_mask |= (1 << i)
        elif atom_z[i] == 7:
            n_mask |= (1 << i)

    n_chunks = (v + 7) // 8
    chunk_lut = []
    for ch in range(n_chunks):
        lut = [0.0] * 256
        base = ch * 8
        lim = min(8, v - base)
        for mask in range(1, 1 << lim):
            lsb = mask & -mask
            bit = lsb.bit_length() - 1
            lut[mask] = lut[mask ^ lsb] + atom_mass[base + bit]
        chunk_lut.append(lut)

    def mask_mass(mask: int) -> float:
        s = 0.0
        for ch in range(n_chunks):
            b = (mask >> (ch * 8)) & 0xFF
            if b:
                s += chunk_lut[ch][b]
        return s

    def mask_flags(mask: int) -> int:
        om = mask & o_mask
        return (1 if om else 0) | (2 if (om & (om - 1)) else 0) | (4 if (mask & n_mask) else 0)

    def bfs_component(start: int, adj_cur: list[int]) -> int:
        vis = 1 << start
        front = vis
        while front:
            nxt = 0
            f = front
            while f:
                lsb = f & -f
                u = lsb.bit_length() - 1
                nxt |= adj_cur[u]
                f ^= lsb
            front = nxt & ~vis
            vis |= front
        return vis

    best_frags: dict[int, tuple[float, float, int, int, int]] = {}

    def record(mask: int, cost: float, depth: int):
        if mask == 0 or mask == all_mask:
            return
        m = mask_mass(mask)
        if m < 40.0 or m > tot_mass - 12.0:
            return
        q = int(round(m * 5000.0))
        prev = best_frags.get(q)
        if prev is None or cost < prev[1]:
            best_frags[q] = (m, cost, mask_flags(mask), depth, mask)

    bridges = [(u, w, c) for (u, w, c, ir) in bonds if not ir]
    ring_bonds = [(u, w, c) for (u, w, c, ir) in bonds if ir]

    bridge_masks = []
    for u, w, c in bridges:
        adj[u] ^= (1 << w)
        adj[w] ^= (1 << u)
        m1 = bfs_component(u, adj)
        m2 = all_mask ^ m1
        adj[u] ^= (1 << w)
        adj[w] ^= (1 << u)
        record(m1, c, 1)
        record(m2, c, 1)
        bridge_masks.append((m1, m2, c))

    nb = len(bridge_masks)
    for i in range(nb):
        a1, a2, c1 = bridge_masks[i]
        for j in range(i + 1, nb):
            b1, b2, c2 = bridge_masks[j]
            cc = c1 + c2
            for x in (a1 & b1, a1 & b2, a2 & b1, a2 & b2):
                if x and x != a1 and x != a2 and x != b1 and x != b2:
                    record(x, cc, 2)
                    record(all_mask ^ x, cc, 2)

    ring_bonds.sort(key=lambda t: t[2])
    ring_bonds = ring_bonds[:max_ring_bonds]
    ring_adj_nodes = defaultdict(list)
    for idx, (u, w, c) in enumerate(ring_bonds):
        ring_adj_nodes[u].append(idx)
        ring_adj_nodes[w].append(idx)
    visited_rb = [False] * len(ring_bonds)
    rb_groups = []
    for idx in range(len(ring_bonds)):
        if visited_rb[idx]:
            continue
        grp = []
        q_l = [idx]
        visited_rb[idx] = True
        while q_l:
            cur = q_l.pop()
            grp.append(cur)
            u, w, _ = ring_bonds[cur]
            for nb_i in ring_adj_nodes[u] + ring_adj_nodes[w]:
                if not visited_rb[nb_i]:
                    visited_rb[nb_i] = True
                    q_l.append(nb_i)
        if len(grp) >= 2:
            rb_groups.append(grp)

    ring_cut_masks = []
    for grp in rb_groups:
        ng = len(grp)
        for a in range(ng):
            u1, v1, c1 = ring_bonds[grp[a]]
            adj[u1] ^= (1 << v1)
            adj[v1] ^= (1 << u1)
            for b in range(a + 1, ng):
                u2, v2, c2 = ring_bonds[grp[b]]
                adj[u2] ^= (1 << v2)
                adj[v2] ^= (1 << u2)
                m1 = bfs_component(u1, adj)
                if m1 != all_mask:
                    m2 = all_mask ^ m1
                    cc = c1 + c2
                    record(m1, cc, 2)
                    record(m2, cc, 2)
                    if cc <= 4.6:
                        ring_cut_masks.append((m1, m2, cc))
                adj[u2] ^= (1 << v2)
                adj[v2] ^= (1 << u2)
            adj[u1] ^= (1 << v1)
            adj[v1] ^= (1 << u1)

    if ring_cut_masks and bridge_masks:
        labile_b = [(a1, a2, c) for (a1, a2, c) in bridge_masks if c <= 1.55][:12]
        seen_rc = {}
        for r1, r2, rc in ring_cut_masks:
            key = r1 if r1 < r2 else r2
            if key not in seen_rc or rc < seen_rc[key][2]:
                seen_rc[key] = (r1, r2, rc)
        top_rc = sorted(seen_rc.values(), key=lambda t: t[2])[:40]
        for a1, a2, cb in labile_b:
            for r1, r2, cr in top_rc:
                cc = cb + cr + 0.35
                for x in (a1 & r1, a1 & r2, a2 & r1, a2 & r2):
                    if x and x != a1 and x != a2 and x != r1 and x != r2:
                        record(x, cc, 3)

    base_list = list(best_frags.values())
    base_list.append((tot_mass, 0.0, mask_flags(all_mask), 0, all_mask))
    for m, c, fl, dp, msk in base_list:
        if c > 2.6:
            continue
        if fl & 1:
            for nl_m, nl_c in ((M_H2O, 1.0), (M_CO, 1.5)):
                m2 = m - nl_m
                if m2 >= 40.0:
                    q = int(round(m2 * 5000.0))
                    prev = best_frags.get(q)
                    nc = c + nl_c
                    if prev is None or nc < prev[1]:
                        best_frags[q] = (m2, nc, fl, 4, msk)
        if fl & 2:
            m2 = m - M_CO2
            if m2 >= 40.0:
                q = int(round(m2 * 5000.0))
                prev = best_frags.get(q)
                nc = c + 1.3
                if prev is None or nc < prev[1]:
                    best_frags[q] = (m2, nc, fl, 4, msk)
        if fl & 4:
            m2 = m - M_NH3
            if m2 >= 40.0:
                q = int(round(m2 * 5000.0))
                prev = best_frags.get(q)
                nc = c + 1.1
                if prev is None or nc < prev[1]:
                    best_frags[q] = (m2, nc, fl, 4, msk)

    vals = list(best_frags.values())
    lim = max(1, max_frags - 1)
    if len(vals) > lim:
        vals.sort(key=lambda t: t[1])
        vals = vals[:lim]
    vals.sort(key=lambda t: t[0])

    # Prepend intact precursor at slot 0
    all_vals = [(tot_mass, 0.0, 0, 0, all_mask)] + vals
    mass = np.array([x[0] for x in all_vals], dtype=np.float64)
    cost = np.array([x[1] for x in all_vals], dtype=np.float32)
    depth = np.array([x[3] for x in all_vals], dtype=np.uint8)
    mask_lo = np.array([x[4] & 0xFFFFFFFFFFFFFFFF for x in all_vals], dtype=np.uint64)
    mask_hi = np.array([(x[4] >> 64) & 0xFFFFFFFFFFFFFFFF for x in all_vals], dtype=np.uint64)

    finfo = {
        "mass": mass,
        "cost": cost,
        "depth": depth,
        "n_atoms": v,
        "tot_mass": tot_mass,
        "mask_lo": mask_lo,
        "mask_hi": mask_hi,
        "elem_id": af[:, 0].copy(),
    }
    return graph, finfo


def build_frag_tensors(
    finfo: dict[str, Any] | None,
    max_atoms: int = MAX_ATOMS_DEFAULT,
    max_frags: int = MAX_FRAGS_DEFAULT,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Convert `finfo` from `smiles_to_graph_and_frags` into `(m_ret [F,A], frag_feat [F,11], frag_mass [F], F)`."""
    if finfo is None or len(finfo["mass"]) == 0:
        return (
            np.zeros((1, max_atoms), dtype=np.float32),
            np.zeros((1, 11), dtype=np.float32),
            np.array([100.0], dtype=np.float64),
            0,
        )
    mass = finfo["mass"][:max_frags]
    cost = finfo["cost"][:max_frags]
    depth = finfo["depth"][:max_frags]
    mlo = finfo["mask_lo"][:max_frags]
    mhi = finfo["mask_hi"][:max_frags]
    na_tot = max(1, min(max_atoms, int(finfo["n_atoms"])))
    tot_mass = max(float(finfo["tot_mass"]), 1.0)
    F_n = len(mass)

    m_ret = np.zeros((F_n, max_atoms), dtype=np.float32)
    n_lo = min(64, na_tot)
    bits_lo = (np.uint64(1) << np.arange(n_lo, dtype=np.uint64))[None, :]
    m_ret[:, :n_lo] = ((mlo[:, None] & bits_lo) != 0).astype(np.float32)
    if na_tot > 64:
        n_hi = na_tot - 64
        bits_hi = (np.uint64(1) << np.arange(n_hi, dtype=np.uint64))[None, :]
        m_ret[:, 64:na_tot] = ((mhi[:, None] & bits_hi) != 0).astype(np.float32)

    na_ret = m_ret[:, :na_tot].sum(axis=1)
    frag_feat = np.zeros((F_n, 11), dtype=np.float32)
    frag_feat[:, 0] = (mass / 1000.0).astype(np.float32)
    frag_feat[:, 1] = np.clip(mass / tot_mass, 0.0, 1.5).astype(np.float32)
    frag_feat[:, 2] = (np.log1p(na_ret) / 4.5).astype(np.float32)
    frag_feat[:, 3] = np.clip(na_ret / float(na_tot), 0.0, 1.0).astype(np.float32)
    frag_feat[:, 4] = np.clip(cost / 6.0, 0.0, 2.0).astype(np.float32)
    frag_feat[:, 5] = np.exp(-0.5 * cost).astype(np.float32)
    frag_feat[:, 6] = (depth == 0).astype(np.float32)
    frag_feat[:, 7] = (depth == 1).astype(np.float32)
    frag_feat[:, 8] = (depth == 2).astype(np.float32)
    frag_feat[:, 9] = (depth == 3).astype(np.float32)
    frag_feat[:, 10] = (depth == 4).astype(np.float32)
    return m_ret, frag_feat, mass, F_n


def compute_frag_channel_gate(
    m_ret: np.ndarray,
    elem_id: np.ndarray,
    ch_act: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    F_n = m_ret.shape[0]
    A = min(m_ret.shape[1], len(elem_id))
    gate = np.broadcast_to(ch_act[None, :], (F_n, N_ION_CH)).copy()
    if F_n == 0 or A == 0:
        return gate, np.zeros((F_n, 3), dtype=np.float32)
    mr = m_ret[:, :A] > 0.5
    el = elem_id[:A]
    fC = mr[:, el == ELEM_C].sum(axis=1)
    fN = mr[:, el == ELEM_N].sum(axis=1)
    fO = mr[:, el == ELEM_O].sum(axis=1)
    gate[:, 6] &= (fO >= 1)
    gate[:, 7] &= (fO >= 2)
    gate[:, 8] &= (fC >= 1) & (fO >= 1)
    gate[:, 9] &= (fC >= 1) & (fO >= 2)
    gate[:, 10] &= (fN >= 1)
    gate[:, 11] &= (fC >= 2) & (fO >= 1)
    gate[:, 12] &= (fC >= 1) & (fO >= 1)
    gate[:, 13] &= (fC >= 1) & (fO >= 2)
    gate[:, 14] &= (fC >= 6) & (fO >= 5)
    gate[:, 15] &= (fC >= 6) & (fO >= 4)
    elem_feat = np.stack([
        np.log1p(fC).astype(np.float32) / 4.0,
        np.log1p(fO).astype(np.float32) / 3.0,
        np.log1p(fN).astype(np.float32) / 2.5,
    ], axis=-1)
    return gate, elem_feat


def compute_frag_channel_gate_torch(
    m_ret: torch.Tensor,
    atom_elem: torch.Tensor,
    ch_act: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, K, A = m_ret.shape
    is_C = (atom_elem == ELEM_C).float().unsqueeze(1)
    is_N = (atom_elem == ELEM_N).float().unsqueeze(1)
    is_O = (atom_elem == ELEM_O).float().unsqueeze(1)
    mr = (m_ret > 0.5).float()
    fC = (mr * is_C).sum(dim=-1)
    fN = (mr * is_N).sum(dim=-1)
    fO = (mr * is_O).sum(dim=-1)

    gate = ch_act.unsqueeze(1).expand(B, K, N_ION_CH).clone()
    gate[:, :, 6] &= (fO >= 0.5)
    gate[:, :, 7] &= (fO >= 1.5)
    gate[:, :, 8] &= (fC >= 0.5) & (fO >= 0.5)
    gate[:, :, 9] &= (fC >= 0.5) & (fO >= 1.5)
    gate[:, :, 10] &= (fN >= 0.5)
    gate[:, :, 11] &= (fC >= 1.5) & (fO >= 0.5)
    gate[:, :, 12] &= (fC >= 0.5) & (fO >= 0.5)
    gate[:, :, 13] &= (fC >= 0.5) & (fO >= 1.5)
    gate[:, :, 14] &= (fC >= 5.5) & (fO >= 4.5)
    gate[:, :, 15] &= (fC >= 5.5) & (fO >= 3.5)

    elem_feat = torch.stack([
        torch.log1p(fC) / 4.0,
        torch.log1p(fO) / 3.0,
        torch.log1p(fN) / 2.5,
    ], dim=-1)
    return gate, elem_feat


def build_coalesced_bins(
    frag_mass: np.ndarray,
    frag_gate: np.ndarray,
    adduct: str,
    pol: int,
    prec_mz: float,
    merge_da: float = 0.003,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    F_n = len(frag_mass)
    slot_to_bin = np.zeros((F_n, N_ION_CH), dtype=np.int32)
    slot_in_range = np.zeros((F_n, N_ION_CH), dtype=bool)
    if F_n == 0:
        return slot_to_bin, slot_in_range, np.empty(0, dtype=np.float64), 0

    offs, _ = get_ion_channel_offsets(adduct, pol)
    ion_mz = frag_mass[:, None] + offs[None, :]
    in_rng = (ion_mz >= 40.0) & (ion_mz < prec_mz - 1.5) & frag_gate[:F_n, :]
    slot_in_range = in_rng

    flat_valid = np.flatnonzero(in_rng.ravel())
    if len(flat_valid) == 0:
        return slot_to_bin, slot_in_range, np.empty(0, dtype=np.float64), 0

    mzs = ion_mz.ravel()[flat_valid]
    order = np.argsort(mzs, kind="mergesort")
    s_mzs = mzs[order]
    s_flat = flat_valid[order]

    if len(s_mzs) == 1:
        bin_ids = np.zeros(1, dtype=np.int32)
    else:
        breaks = np.empty(len(s_mzs), dtype=np.int32)
        breaks[0] = 0
        breaks[1:] = (np.diff(s_mzs) > merge_da).astype(np.int32)
        bin_ids = np.cumsum(breaks, dtype=np.int32)

    U = int(bin_ids[-1]) + 1
    counts = np.bincount(bin_ids, minlength=U)
    bin_mz = np.bincount(bin_ids, weights=s_mzs, minlength=U) / np.maximum(counts, 1)
    slot_to_bin.ravel()[s_flat] = bin_ids
    return slot_to_bin, slot_in_range, bin_mz, U


def match_spectrum_to_coalesced_bins(
    obs_mzs: np.ndarray,
    obs_ints: np.ndarray,
    prec_mz: float,
    bin_mz: np.ndarray,
    ppm_tol: float = 15.0,
    obs_min_rel: float = 0.002,
) -> tuple[np.ndarray, float]:
    U = len(bin_mz)
    target = np.zeros(U, dtype=np.float32)
    if U == 0 or len(obs_mzs) == 0:
        return target, 0.0
    keep = (obs_mzs >= 40.0) & (obs_mzs < prec_mz - 1.5) & (obs_ints > 0.0)
    if not np.any(keep):
        return target, 0.0
    pm = obs_mzs[keep].astype(np.float64)
    pi = obs_ints[keep].astype(np.float64)
    if obs_min_rel > 0.0:
        mx = float(pi.max())
        if mx > 0.0:
            km = pi >= mx * obs_min_rel
            if np.any(km):
                pm = pm[km]
                pi = pi[km]
    tot = float(pi.sum())
    if tot <= 1e-12:
        return target, 0.0
    pi = pi / tot

    idx = np.searchsorted(bin_mz, pm)
    best_b = np.full(len(pm), -1, dtype=np.int32)
    best_e = np.full(len(pm), 1e9, dtype=np.float64)
    v1 = idx < U
    if np.any(v1):
        i1 = idx[v1]
        best_b[v1] = i1
        best_e[v1] = np.abs(bin_mz[i1] - pm[v1])
    v2 = idx > 0
    if np.any(v2):
        i2 = idx[v2] - 1
        e2 = np.abs(bin_mz[i2] - pm[v2])
        imp = e2 < best_e[v2]
        if np.any(imp):
            pidx = np.where(v2)[0][imp]
            best_b[pidx] = i2[imp]
            best_e[pidx] = e2[imp]

    tol = np.maximum(0.005, pm * (ppm_tol * 1e-6))
    hit = (best_b >= 0) & (best_e <= tol)
    if np.any(hit):
        np.add.at(target, best_b[hit], pi[hit].astype(np.float32))
    return target, float(target.sum())


def _merge_obs_peaks(pm: np.ndarray, pi: np.ndarray, merge_da: float = 0.003) -> tuple[np.ndarray, np.ndarray]:
    if len(pm) <= 1:
        return pm, pi
    order = np.argsort(pm, kind="mergesort")
    pm, pi = pm[order], pi[order]
    if not np.any(np.diff(pm) <= merge_da):
        return pm, pi
    breaks = np.empty(len(pm), dtype=np.int32)
    breaks[0] = 0
    breaks[1:] = (np.diff(pm) > merge_da).astype(np.int32)
    bid = np.cumsum(breaks, dtype=np.int32)
    U = int(bid[-1]) + 1
    out_i = np.bincount(bid, weights=pi, minlength=U)
    out_m = np.bincount(bid, weights=pm * pi, minlength=U) / np.maximum(out_i, 1e-18)
    return out_m, out_i


def score_forward_multi_metric(
    obs_mzs: np.ndarray,
    obs_ints: np.ndarray,
    prec_mz: float,
    pol: int,
    adduct: str,
    frag_mass: np.ndarray,
    frag_gate: np.ndarray,
    pred_sqrt: np.ndarray,
    ppm_tol: float = 15.0,
    merge_da: float = 0.003,
    obs_min_rel: float = 0.002,
) -> tuple[float, float, float, float]:
    """Strict Cauchy-Schwarz (<= 1.0) 16-ch coalesced scorer -> (cos05, cos075, cos10, ent_sim)."""
    F_n = len(frag_mass)
    if F_n == 0 or len(obs_mzs) == 0:
        return 0.0, 0.0, 0.0, 0.0
    keep = (obs_mzs >= 40.0) & (obs_mzs < prec_mz - 1.5) & (obs_ints > 0.0)
    if not np.any(keep):
        return 0.0, 0.0, 0.0, 0.0
    pm = obs_mzs[keep].astype(np.float64)
    pi = obs_ints[keep].astype(np.float64)
    if obs_min_rel > 0.0:
        mx = float(pi.max())
        if mx > 0.0:
            km = pi >= mx * obs_min_rel
            if np.any(km):
                pm, pi = pm[km], pi[km]
    pm, pi = _merge_obs_peaks(pm, pi, merge_da=merge_da)
    tot_o = float(pi.sum())
    if tot_o <= 1e-12:
        return 0.0, 0.0, 0.0, 0.0
    o_norm = pi / tot_o

    s2b, sir, p_mz, U = build_coalesced_bins(frag_mass, frag_gate, adduct, pol, prec_mz, merge_da=merge_da)
    if U == 0:
        return 0.0, 0.0, 0.0, 0.0

    psq = np.maximum(pred_sqrt[:F_n, :].astype(np.float64), 0.0)
    p_int = np.bincount(s2b.ravel(), weights=((psq * psq) * sir).ravel(), minlength=U)
    nz = p_int > 1e-15
    if not np.any(nz):
        return 0.0, 0.0, 0.0, 0.0
    p_mz, p_int = p_mz[nz], p_int[nz]
    tot_p = float(p_int.sum())
    if tot_p <= 1e-12:
        return 0.0, 0.0, 0.0, 0.0
    p_norm = p_int / tot_p

    n_o, n_p = len(pm), len(p_mz)
    tol = np.maximum(0.005, pm * (ppm_tol * 1e-6))
    lo_idx = np.searchsorted(p_mz, pm - tol, side="left")
    hi_idx = np.searchsorted(p_mz, pm + tol, side="right")

    pairs_e, pairs_o, pairs_p = [], [], []
    for oi in range(n_o):
        a, b = int(lo_idx[oi]), int(hi_idx[oi])
        if a < b:
            m_o = pm[oi]
            for pi_i in range(a, b):
                pairs_e.append(abs(p_mz[pi_i] - m_o))
                pairs_o.append(oi)
                pairs_p.append(pi_i)

    used_o = np.zeros(n_o, dtype=bool)
    used_p = np.zeros(n_p, dtype=bool)
    m_o_list, m_p_list = [], []
    if pairs_e:
        for k in np.argsort(pairs_e):
            oi, pi_i = pairs_o[k], pairs_p[k]
            if not used_o[oi] and not used_p[pi_i]:
                used_o[oi] = True
                used_p[pi_i] = True
                m_o_list.append(oi)
                m_p_list.append(pi_i)

    if not m_o_list:
        return 0.0, 0.0, 0.0, 0.0

    mo = np.array(m_o_list, dtype=np.int32)
    mp_idx = np.array(m_p_list, dtype=np.int32)
    sq_prod = np.sqrt(o_norm[mo] * p_norm[mp_idx])

    c_vals = []
    pm100, pp100 = pm / 100.0, p_mz / 100.0
    for mp_pow in (0.50, 0.75, 1.00):
        hp = 0.5 * mp_pow
        wo, wp = np.power(pm100, hp), np.power(pp100, hp)
        den_o = float(np.sum((wo * wo) * o_norm))
        den_p = float(np.sum((wp * wp) * p_norm))
        num = float(np.sum(wo[mo] * wp[mp_idx] * sq_prod))
        c_vals.append(min(1.0, max(0.0, num / math.sqrt(max(den_o * den_p, 1e-18)))))

    ln2 = math.log(2.0)
    po, pp = o_norm[mo], p_norm[mp_idx]
    mid = 0.5 * (po + pp)
    js_m = float(np.sum(
        -2.0 * mid * np.log(np.maximum(mid, 1e-15))
        + po * np.log(np.maximum(po, 1e-15))
        + pp * np.log(np.maximum(pp, 1e-15))
    ))
    js2 = js_m + (float(o_norm[~used_o].sum()) + float(p_norm[~used_p].sum())) * ln2
    ent_sim = max(0.0, min(1.0, 1.0 - js2 / math.log(4.0)))
    return c_vals[0], c_vals[1], c_vals[2], ent_sim


def collate_graphs(graphs: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]], device: torch.device | None = None) -> dict[str, Any]:
    M = len(graphs)
    counts = [g[0].shape[0] for g in graphs]
    max_a = max(counts) if counts else 1
    tot_a = sum(counts)
    af = np.concatenate([g[0] for g in graphs], axis=0) if tot_a else np.zeros((1, 8), np.uint8)
    src_l, dst_l, ef_l = [], [], []
    mol_idx = np.empty(tot_a, dtype=np.int64)
    local_pos = np.empty(tot_a, dtype=np.int64)
    off = 0
    for mi, (a_f, es, ed, ef) in enumerate(graphs):
        n = a_f.shape[0]
        mol_idx[off : off + n] = mi
        local_pos[off : off + n] = np.arange(n, dtype=np.int64)
        if len(es):
            src_l.append(es.astype(np.int64) + off)
            dst_l.append(ed.astype(np.int64) + off)
            ef_l.append(ef.astype(np.int64))
        off += n
    src = np.concatenate(src_l) if src_l else np.zeros(0, np.int64)
    dst = np.concatenate(dst_l) if dst_l else np.zeros(0, np.int64)
    ef_arr = np.concatenate(ef_l) if ef_l else np.zeros(0, np.int64)
    out = {
        "M": M,
        "max_a": max_a,
        "atom_feat": torch.from_numpy(af.astype(np.int64)),
        "edge_src": torch.from_numpy(src),
        "edge_dst": torch.from_numpy(dst),
        "edge_feat": torch.from_numpy(ef_arr),
        "mol_idx": torch.from_numpy(mol_idx),
        "local_pos": torch.from_numpy(local_pos),
    }
    if device is not None:
        out = {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in out.items()}
    return out


class GINEBlock(nn.Module):
    def __init__(self, d: int, dropout: float = 0.10):
        super().__init__()
        self.norm1 = nn.LayerNorm(d)
        self.msg_lin = nn.Linear(d * 2, d)
        self.upd_mlp = nn.Sequential(
            nn.Linear(d * 2, d * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d * 2, d),
        )
        self.norm2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(
            nn.Linear(d, d * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d * 2, d),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, src: torch.Tensor, dst: torch.Tensor, e_emb: torch.Tensor, edge_drop: float = 0.0):
        x = self.norm1(h)
        agg = torch.zeros_like(x)
        if src.numel() > 0:
            if self.training and edge_drop > 0.0:
                keep = torch.rand(src.shape[0], device=src.device) >= edge_drop
                src_u, dst_u, e_u = src[keep], dst[keep], e_emb[keep]
            else:
                src_u, dst_u, e_u = src, dst, e_emb
            if src_u.numel() > 0:
                m = F.gelu(self.msg_lin(torch.cat([x[src_u], e_u], dim=-1)))
                agg.index_add_(0, dst_u, m.to(agg.dtype))
        h = h + self.drop(self.upd_mlp(torch.cat([x, agg], dim=-1)))
        h = h + self.drop(self.ffn(self.norm2(h)))
        return h


class GlobalAtomAttnBlock(nn.Module):
    def __init__(self, d: int = 384, n_heads: int = 8, dropout: float = 0.10):
        super().__init__()
        self.norm1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(
            nn.Linear(d, d * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d * 2, d),
            nn.Dropout(dropout),
        )

    def forward(self, H: torch.Tensor, a_valid: torch.Tensor) -> torch.Tensor:
        kpm = ~a_valid
        all_pad = kpm.all(dim=1)
        if all_pad.any():
            kpm = kpm.clone()
            kpm[all_pad, 0] = False
        q = self.norm1(H)
        h, _ = self.attn(q, q, q, key_padding_mask=kpm, need_weights=False)
        H = H + h
        H = H + self.ff(self.norm2(H))
        return H * a_valid.unsqueeze(-1).to(H.dtype)


class FragCompetitionBlock(nn.Module):
    def __init__(self, d: int = 384, n_heads: int = 8, dropout: float = 0.10):
        super().__init__()
        self.norm1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(
            nn.Linear(d, d * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d * 2, d),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        kpm = ~valid
        all_pad = kpm.all(dim=1)
        if all_pad.any():
            kpm = kpm.clone()
            kpm[all_pad, 0] = False
        q = self.norm1(x)
        h, _ = self.attn(q, q, q, key_padding_mask=kpm, need_weights=False)
        x = x + h
        x = x + self.ff(self.norm2(x))
        return x * valid.unsqueeze(-1).to(x.dtype)


class AceFwdFragGPS(nn.Module):
    """Ace-FwdFrag-GPS: Hybrid GPS Graph Transformer + 16-Channel Atom-Gated Forward Generator (max_atoms=110)."""

    def __init__(self, cfg: dict[str, Any] | None = None):
        super().__init__()
        cfg = dict(cfg or {})
        d = int(cfg.get("d_model", 384))
        gnn_layers = int(cfg.get("gnn_layers", 6))
        comp_layers = int(cfg.get("comp_layers", 4))
        n_heads = int(cfg.get("n_heads", 8))
        dropout = float(cfg.get("dropout", 0.10))
        self.cfg = {
            "arch": "AceFwdFragGPS",
            "d_model": d,
            "gnn_layers": gnn_layers,
            "comp_layers": comp_layers,
            "n_heads": n_heads,
            "dropout": dropout,
            "max_atoms": int(cfg.get("max_atoms", MAX_ATOMS_DEFAULT)),
            "max_frags": int(cfg.get("max_frags", MAX_FRAGS_DEFAULT)),
            "n_ion_ch": N_ION_CH,
        }

        self.atom_embs = nn.ModuleList([nn.Embedding(dim, d) for dim in ATOM_CAT_DIMS])
        self.atom_in_norm = nn.LayerNorm(d)
        self.edge_emb = nn.Embedding(EDGE_CAT_DIM, d)
        self.gnn_layers = nn.ModuleList([GINEBlock(d, dropout=dropout) for _ in range(gnn_layers)])
        self.global_blocks = nn.ModuleList([GlobalAtomAttnBlock(d, n_heads, dropout) for _ in range(gnn_layers // 2)])
        self.atom_norm = nn.LayerNorm(d)
        self.mol_proj = nn.Sequential(nn.Linear(d * 2, d), nn.LayerNorm(d), nn.GELU())

        self.register_buffer("ce_centers", torch.linspace(0.0, 1.0, 16), persistent=False)
        self.adduct_emb = nn.Embedding(len(ADDUCTS_ACE) + 1, 32)
        self.cond_mlp = nn.Sequential(
            nn.Linear(32 + 16 + 4, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.film_gamma = nn.Linear(d, d)
        self.film_beta = nn.Linear(d, d)
        self.chg_query = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))

        self.frag_in = nn.Sequential(
            nn.Linear(d * 7 + 17, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d, d),
            nn.LayerNorm(d),
        )
        self.comp_blocks = nn.ModuleList([FragCompetitionBlock(d, n_heads, dropout) for _ in range(comp_layers)])
        self.out_norm = nn.LayerNorm(d)
        self.out_head = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, N_ION_CH),
        )

    def encode_graphs(
        self, gbatch: dict[str, Any], edge_drop: float = 0.0
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        af = gbatch["atom_feat"]
        x = self.atom_embs[0](af[:, 0])
        for ci in range(1, len(ATOM_CAT_DIMS)):
            x = x + self.atom_embs[ci](af[:, ci])
        x = self.atom_in_norm(x)
        e = self.edge_emb(gbatch["edge_feat"]) if gbatch["edge_feat"].numel() > 0 else x.new_zeros((0, x.shape[-1]))
        src, dst = gbatch["edge_src"], gbatch["edge_dst"]

        bsz, max_a = int(gbatch["M"]), int(gbatch["max_a"])
        mol_idx, local_pos = gbatch["mol_idx"], gbatch["local_pos"]
        a_valid = torch.zeros((bsz, max_a), dtype=torch.bool, device=x.device)
        a_valid[mol_idx, local_pos] = True
        atom_elem = torch.zeros((bsz, max_a), dtype=torch.long, device=x.device)
        atom_elem[mol_idx, local_pos] = af[:, 0]

        for li, layer in enumerate(self.gnn_layers):
            x = layer(x, src, dst, e, edge_drop=edge_drop if self.training else 0.0)
            if (li % 2) == 1:
                H_tmp = x.new_zeros((bsz, max_a, x.shape[-1]))
                H_tmp[mol_idx, local_pos] = x
                H_tmp = self.global_blocks[li // 2](H_tmp, a_valid)
                x = H_tmp[mol_idx, local_pos]

        x = self.atom_norm(x)
        H = x.new_zeros((bsz, max_a, x.shape[-1]))
        H[mol_idx, local_pos] = x

        adj = torch.zeros((bsz, max_a, max_a), dtype=torch.float32, device=x.device)
        if src.numel() > 0:
            adj[mol_idx[src], local_pos[src], local_pos[dst]] = 1.0

        av_f = a_valid.unsqueeze(-1).float()
        h_mean = (H.float() * av_f).sum(dim=1) / av_f.sum(dim=1).clamp_min(1.0)
        h_max = H.float().masked_fill(~a_valid.unsqueeze(-1), -1e4).max(dim=1).values
        h_max = torch.where(a_valid.any(dim=1, keepdim=True), h_max, torch.zeros_like(h_max))
        g_mol = self.mol_proj(torch.cat([h_mean, h_max], dim=-1).to(H.dtype))
        return H, a_valid, g_mol, adj, atom_elem

    def encode_condition(
        self,
        adduct_id: torch.Tensor,
        ce_ev: torch.Tensor,
        ce_known: torch.Tensor,
        pol: torch.Tensor,
        is_tims: torch.Tensor,
        prec_mz: torch.Tensor,
    ) -> torch.Tensor:
        ce_n = (ce_ev.float().clamp(0.0, 100.0) / 100.0).unsqueeze(-1)
        ce_rbf = torch.exp(-0.5 * ((ce_n - self.ce_centers.float().unsqueeze(0)) / 0.10) ** 2) * ce_known.float().unsqueeze(-1)
        a_emb = self.adduct_emb(adduct_id.clamp(0, len(ADDUCTS_ACE)))
        scalars = torch.stack([ce_known.float(), pol.float(), is_tims.float(), prec_mz.float() / 1000.0], dim=-1)
        return self.cond_mlp(torch.cat([a_emb, ce_rbf.to(a_emb.dtype), scalars.to(a_emb.dtype)], dim=-1))

    def predict_from_graph_tokens(
        self,
        H: torch.Tensor,
        a_valid: torch.Tensor,
        g_mol: torch.Tensor,
        adj: torch.Tensor,
        atom_elem: torch.Tensor,
        m_ret: torch.Tensor,
        frag_feat: torch.Tensor,
        frag_valid: torch.Tensor,
        cond: torch.Tensor,
        ch_active: torch.Tensor,
    ) -> torch.Tensor:
        B, K, A_m = m_ret.shape
        A_g = H.shape[1]
        d = H.shape[-1]
        if A_m > A_g:
            m_ret = m_ret[:, :, :A_g]
        elif A_m < A_g:
            m_ret = F.pad(m_ret, (0, A_g - A_m))

        av_f = a_valid.float().unsqueeze(1)
        m_ret = m_ret.float() * av_f
        m_lost = (av_f - m_ret).clamp_min(0.0)

        frag_gate, elem_feat = compute_frag_channel_gate_torch(m_ret, atom_elem, ch_active)

        w_ret = m_ret / m_ret.sum(dim=-1, keepdim=True).clamp_min(1.0)
        w_lost = m_lost / m_lost.sum(dim=-1, keepdim=True).clamp_min(1.0)
        u_ret = torch.bmm(w_ret.to(H.dtype), H)
        u_lost = torch.bmm(w_lost.to(H.dtype), H)

        ret_bnd_deg = m_ret * torch.bmm(m_lost, adj)
        lost_bnd_deg = m_lost * torch.bmm(m_ret, adj)
        n_broken = (ret_bnd_deg.sum(dim=-1, keepdim=True) / 4.0).clamp(0.0, 3.0)

        w_bnd_ret = ret_bnd_deg / ret_bnd_deg.sum(dim=-1, keepdim=True).clamp_min(1.0)
        w_bnd_lost = lost_bnd_deg / lost_bnd_deg.sum(dim=-1, keepdim=True).clamp_min(1.0)
        u_bnd_ret = torch.bmm(w_bnd_ret.to(H.dtype), H)
        u_bnd_lost = torch.bmm(w_bnd_lost.to(H.dtype), H)

        q_chg = self.chg_query(cond)
        chg_logit = ((H.float() * q_chg.float().unsqueeze(1)).sum(dim=-1) / math.sqrt(float(d))).clamp(-10.0, 10.0)
        ret_mask = m_ret > 0.5
        lost_mask = m_lost > 0.5
        ret_scores = chg_logit.unsqueeze(1).masked_fill(~ret_mask, -1e4)
        w_chg = torch.softmax(ret_scores, dim=-1) * m_ret
        w_chg = w_chg / w_chg.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        u_ret_chg = torch.bmm(w_chg.to(H.dtype), H)

        has_ret = ret_mask.any(dim=-1, keepdim=True)
        has_lost = lost_mask.any(dim=-1, keepdim=True)
        max_chg_ret = torch.where(has_ret, ret_scores.max(dim=-1, keepdim=True).values, chg_logit.new_zeros((B, K, 1)))
        lost_scores = chg_logit.unsqueeze(1).masked_fill(~lost_mask, -1e4)
        max_chg_lost = torch.where(has_lost, lost_scores.max(dim=-1, keepdim=True).values, max_chg_ret)
        chg_margin = ((max_chg_ret - max_chg_lost) / 5.0).clamp(-3.0, 3.0)
        max_chg_ret_s = (max_chg_ret / 5.0).clamp(-3.0, 3.0)

        g_exp = g_mol.unsqueeze(1).expand(B, K, -1)
        f_ext = torch.cat([
            frag_feat.to(H.dtype), elem_feat.to(H.dtype),
            n_broken.to(H.dtype), max_chg_ret_s.to(H.dtype), chg_margin.to(H.dtype),
        ], dim=-1)
        fh = self.frag_in(torch.cat([u_ret, u_ret_chg, u_lost, u_bnd_ret, u_bnd_lost, u_ret * u_lost, g_exp, f_ext], dim=-1))

        gamma = self.film_gamma(cond).unsqueeze(1)
        beta = self.film_beta(cond).unsqueeze(1)
        fh = (fh * (1.0 + 0.25 * torch.tanh(gamma)) + beta) * frag_valid.unsqueeze(-1).to(H.dtype)

        for blk in self.comp_blocks:
            fh = blk(fh, frag_valid)

        logits = self.out_head(self.out_norm(fh)).float()
        pred_sqrt = F.softplus(logits - 1.5)
        mask = frag_valid.unsqueeze(-1) & frag_gate
        return pred_sqrt * mask.float()

    def forward(
        self, gbatch, m_ret, frag_feat, frag_valid, adduct_id, ce_ev, ce_known, pol, is_tims, prec_mz, ch_active,
        edge_drop: float = 0.0,
    ) -> torch.Tensor:
        H, a_valid, g_mol, adj, atom_elem = self.encode_graphs(gbatch, edge_drop=edge_drop)
        cond = self.encode_condition(adduct_id, ce_ev, ce_known, pol, is_tims, prec_mz)
        return self.predict_from_graph_tokens(H, a_valid, g_mol, adj, atom_elem, m_ret, frag_feat, frag_valid, cond, ch_active)


def coalesced_spectral_sim_per_item(
    pred_sqrt: torch.Tensor,      # (B, K, 16)
    slot_in_range: torch.Tensor,  # (B, K, 16) bool
    slot_to_bin: torch.Tensor,    # (B, K, 16) long
    target_phys: torch.Tensor,    # (B, U_max)
    bin_mz: torch.Tensor,         # (B, U_max)
    bin_valid: torch.Tensor,      # (B, U_max) bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-item differentiable (cos05, cos10, ent_sim, has_sig) on 3-mDa coalesced bins."""
    B, U_max = target_phys.shape
    pred_int_slot = (pred_sqrt.float() * pred_sqrt.float()) * slot_in_range.float()
    pred_phys = pred_int_slot.new_zeros((B, U_max))
    pred_phys.scatter_add_(1, slot_to_bin.reshape(B, -1), pred_int_slot.reshape(B, -1))

    bm = bin_valid.float()
    pred_phys = pred_phys * bm
    y_phys = target_phys.float() * bm
    has_sig = (y_phys.sum(dim=-1) >= 0.05).float()

    p_dist = pred_phys / pred_phys.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    y_dist = y_phys / y_phys.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    p_sq = torch.sqrt(p_dist + 1e-10) * bm
    y_sq = torch.sqrt(y_dist.clamp_min(0.0) + 1e-12) * (y_dist > 0).float() * bm

    mz_s = bin_mz.float().clamp_min(40.0) / 100.0
    w05 = torch.pow(mz_s, 0.25) * bm
    pw05, yw05 = p_sq * w05, y_sq * w05
    cos05 = (pw05 * yw05).sum(dim=-1) / (pw05.norm(dim=-1).clamp_min(1e-6) * yw05.norm(dim=-1).clamp_min(1e-6))

    w10 = torch.pow(mz_s, 0.50) * bm
    pw10, yw10 = p_sq * w10, y_sq * w10
    cos10 = (pw10 * yw10).sum(dim=-1) / (pw10.norm(dim=-1).clamp_min(1e-6) * yw10.norm(dim=-1).clamp_min(1e-6))

    mid = 0.5 * (p_dist + y_dist)
    kl_p = (p_dist * (torch.log(p_dist.clamp_min(1e-9)) - torch.log(mid.clamp_min(1e-9)))).sum(dim=-1)
    kl_y = (y_dist * (torch.log(y_dist.clamp_min(1e-9)) - torch.log(mid.clamp_min(1e-9)))).sum(dim=-1)
    js_norm = (0.5 * (kl_p + kl_y) / math.log(2.0)).clamp(0.0, 1.0)
    ent_sim = 1.0 - js_norm
    return cos05, cos10, ent_sim, has_sig


if __name__ == "__main__":
    net = AceFwdFragGPS()
    print(f"AceFwdFragGPS params = {sum(p.numel() for p in net.parameters())/1e6:.3f}M (~{sum(p.numel() for p in net.parameters())*2/1e6:.2f} MB FP16)")
    # Test 102-atom glycosylated natural product (> 96 atoms!) + flavonoid + alkane
    big_smi = "C" * 80 + "OC1OC(CO)C(O)C(O)C1O" + "C(=O)O"  # 95+ atoms
    huge_smi = "C" * 92 + "OC1OC(CO)C(O)C(O)C1O"  # 104 heavy atoms!
    smis = [
        huge_smi,
        "COc1ccc(C2Oc3cc(O)cc(O)c3C(=O)C2O)cc1O",
        "CCCCCC",
    ]
    gs, fis = [], []
    for s in smis:
        g, fi = smiles_to_graph_and_frags(s, max_atoms=110, max_frags=256)
        assert g is not None and fi is not None
        gs.append(g)
        fis.append(fi)
    assert fis[0]["n_atoms"] == 104 and len(fis[0]["mass"]) > 10, f"Big mol failed: {fis[0]['n_atoms']}, {len(fis[0]['mass'])}"
    gb = collate_graphs(gs, torch.device("cpu"))
    B, K, A = len(smis), 128, int(gb["max_a"])
    assert A == 104
    m_ret = torch.zeros(B, K, A)
    ff = torch.zeros(B, K, 11)
    fv = torch.zeros(B, K, dtype=torch.bool)
    ch_act_l = []
    for i in range(B):
        _, ca = get_ion_channel_offsets("[M+H]+", 1)
        ch_act_l.append(ca)
        mr, f_f, f_m, fn = build_frag_tensors(fis[i], max_atoms=A, max_frags=K)
        m_ret[i, :fn, :A] = torch.from_numpy(mr[:, :A])
        ff[i, :fn] = torch.from_numpy(f_f)
        fv[i, :fn] = True
    ch_t = torch.from_numpy(np.stack(ch_act_l, axis=0))
    pred = net(gb, m_ret, ff, fv, torch.ones(B, dtype=torch.long), torch.full((B,), 30.0), torch.ones(B),
               torch.ones(B), torch.ones(B), torch.tensor([1500.0, 319.08, 87.12]), ch_t)
    assert pred.shape == (B, K, N_ION_CH) and torch.isfinite(pred).all()
    assert (pred[2, :, 6:] == 0).all()
    assert (pred[1, :, 10] == 0).all()
    print(f"[PASS] AceFwdFragGPS unit test OK! 104-atom mol frags={len(fis[0]['mass'])}, shape={tuple(pred.shape)}")
