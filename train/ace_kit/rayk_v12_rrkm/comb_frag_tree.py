#!/usr/bin/env python3
"""Pure-Physics Combinatorial Fragmentation Tree & Motif-Gated Cascade Engine.

100% deterministic, zero learned parameters, zero external databases, zero NIST.
Designed to complement MAGMa v2 / V10 / V9 / V7-CrossPhys where <=255 shallow
bond-cleavage subgraphs fail (~41.2% of major timsTOF peaks):
  1. Depth 1..4 combinatorial subgraph enumeration (1-bridge, 2-bridge, 2-bond RDA ring,
     3-bridge, bridge x ring, 2-ring-system sequential cuts, 2-bridge x ring).
  2. Chemically refined BDE costs + Retro-Diels-Alder / heteroring cleavage bonus.
  3. SMARTS-functional-group-gated single & cascade neutral losses
     (-H2O, -CO, -CO2, -HCOOH, -C2H2O, -AcOH, -CH3., -CH2O, -CH3OH, -NH3, -HCN,
      -HNCO, -CH3NH2, -C2H4, -C3H6, -C4H8, -C5H8, -CH4, -SO2, -SO3, -H2S, halogens, P)
     plus double cascades (-2H2O, -2CO, -H2O-CO2, -CH3-CO, -H2O-NH3).
  4. Charge-retention atom bitmask compatibility (positive vs negative ion modes).
  5. Seven orthogonal pure-physics scoring channels + fixed composite `cf_comb_pure`:
       - cf_bde_ce    : CE-adaptive BDE + ppm_sigma=5.0 + charge-retention weighted coverage
       - cf_null_llr  : +/-25 Da local fragment-density null-corrected coverage
       - cf_tree      : Maximum-Weight Hierarchical Fragmentation Tree (subgraph nesting + motif NL DAG)
       - cf_comp_nl   : Complementary ion-pair (same & cross-polarity) + precursor neutral-loss mirror
       - cf_motif_nl  : SMARTS-gated precursor & peak-pair neutral-loss specificity
       - cf_diag_idf  : Candidate-pool diagnostic-peak IDF weighted combinatorial score
       - cf_v10_resid : Combinatorial recovery strictly on peaks unexplained by magma_v2_kit
"""
from __future__ import annotations

import math
import time
from collections import defaultdict

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

PT = Chem.GetPeriodicTable()
M_H = 1.00782503223
M_E = 0.000548579909
M_NA = 22.9897692820
M_K = 38.96370668
M_CL = 34.968852682
M_NH4 = 18.03437413
M_FORMATE = 44.997654
PROTON = M_H - M_E

ADDUCT_NEUTRAL_SHIFTS = {
    "[M+H]+": 1.007276,
    "[M-H]-": -1.007276,
    "[M+Na]+": 22.989218,
    "[M+K]+": 38.963158,
    "[M+NH4]+": 18.033823,
    "[M+Cl]-": 34.969402,
    "[M+CH2O2-H]-": 44.998201,
    "[M+FA-H]-": 44.998201,
    "[M+HCOO]-": 44.998201,
    "[M-H2O+H]+": -17.003288,
    "[M+H-H2O]+": -17.003288,
    "[M-2H2O+H]+": -35.013853,
    "[M+C2H4O2-H]-": 59.013851,
    "[M+Ac-H]-": 59.013851,
}

# Pre-compiled RDKit SMARTS motifs -> bit indices
_SMARTS_DEFS = [
    ("aliph_oh", "[OX2H][CX4]"),
    ("phenol_oh", "[OX2H][c,CX3]"),
    ("cooh", "[CX3](=O)[OX2H1]"),
    ("ester_lact", "[CX3](=O)[OX2][C,c]"),
    ("acetyl", "[CH3][CX3](=O)[O,N,C,c]"),
    ("methoxy", "[CH3][OX2][c,C]"),
    ("carbonyl", "[CX3]=[OX1]"),
    ("amine_nh", "[NX3;H2,H1;!$(NC=O)]"),
    ("amide", "[NX3][CX3](=[OX1])"),
    ("n_methyl", "[NX3][CH3]"),
    ("n_hetero", "[#7]"),
    ("alkyl_chain", "[CH2][CH2]"),
    ("methyl_aliph", "[CH3;!$([CH3][O,N]);!$([CH3]C=O)]"),
    ("sulfur", "[#16]"),
    ("phosph", "[#15]"),
    ("cl", "[Cl]"),
    ("f", "[F]"),
    ("br", "[Br]"),
]
_MOTIF_PATS = [(name, Chem.MolFromSmarts(sma)) for name, sma in _SMARTS_DEFS]
_MOTIF_NAMES = [name for name, _ in _SMARTS_DEFS]
_MOTIF_BIT = {name: (1 << i) for i, name in enumerate(_MOTIF_NAMES)}

# Negative-mode charge retention SMARTS (acidic / deprotonatable / stabilizing)
_NEG_STRONG_PAT = Chem.MolFromSmarts("[$([CX3](=O)[OX2H1]),$([SX4](=O)(=O)[OX2H1,N]),$([PX4](=O)([OX2H1])),$([OX2H][c])]")
_NEG_MED_PAT = Chem.MolFromSmarts("[OX2H,NX3H1,NX3H2,SX2H1,F,Cl,Br,I]")

# Single neutral-loss rules: (name, exact_mass, active_cost, req_motif_bitmask, fallback_cost_or_None)
# req_motif_bitmask uses _MOTIF_BIT; o_flag >= 1 is encoded separately cleanly via motif_mask or element bits
_ELEM_O_BIT = 1 << 20
_ELEM_O2_BIT = 1 << 21
_ELEM_O3_BIT = 1 << 22
_ELEM_N_BIT = 1 << 23

_MB = _MOTIF_BIT
SINGLE_NL_RULES = [
    ("H2O", 18.010565, 0.70, _MB["aliph_oh"] | _MB["cooh"], 1.35, _ELEM_O_BIT),
    ("CO", 27.994915, 1.15, _MB["carbonyl"] | _MB["ester_lact"] | _MB["phenol_oh"], 1.75, _ELEM_O_BIT),
    ("CO2", 43.989829, 0.85, _MB["cooh"] | _MB["ester_lact"], 1.65, _ELEM_O2_BIT),
    ("HCOOH", 46.005479, 0.95, _MB["cooh"] | _MB["ester_lact"], 1.85, _ELEM_O2_BIT),
    ("C2H2O", 42.010565, 0.85, _MB["acetyl"], None, 0),
    ("AcOH", 60.021129, 0.85, _MB["acetyl"], None, 0),
    ("CH3.", 15.023475, 1.00, _MB["methoxy"] | _MB["n_methyl"] | _MB["methyl_aliph"], None, 0),
    ("CH2O", 30.010565, 1.10, _MB["methoxy"] | _MB["aliph_oh"], None, 0),
    ("CH3OH", 32.026215, 0.95, _MB["methoxy"], None, 0),
    ("NH3", 17.026549, 0.90, _MB["amine_nh"] | _MB["amide"], 1.65, _ELEM_N_BIT),
    ("HCN", 27.010899, 1.25, _MB["n_hetero"] | _MB["amide"] | _MB["amine_nh"], None, 0),
    ("HNCO", 43.005814, 1.05, _MB["amide"], None, 0),
    ("CH3NH2", 31.042199, 1.00, _MB["n_methyl"], None, 0),
    ("C2H4", 28.031300, 1.25, _MB["alkyl_chain"], None, 0),
    ("C3H6", 42.046950, 1.30, _MB["alkyl_chain"], None, 0),
    ("C4H8", 56.062600, 1.35, _MB["alkyl_chain"], None, 0),
    ("C5H8", 68.062600, 1.20, _MB["alkyl_chain"], None, 0),
    ("CH4", 16.031300, 1.45, _MB["methyl_aliph"] | _MB["methoxy"], None, 0),
    ("SO2", 63.961900, 0.85, _MB["sulfur"], None, 0),
    ("SO3", 79.956815, 0.75, _MB["sulfur"], None, 0),
    ("H2S", 33.987721, 1.15, _MB["sulfur"], None, 0),
    ("HCl", 35.976678, 0.85, _MB["cl"], None, 0),
    ("HF", 20.006228, 1.05, _MB["f"], None, 0),
    ("HBr", 79.926161, 0.85, _MB["br"], None, 0),
    ("HPO3", 79.966331, 0.85, _MB["phosph"], None, 0),
    ("H3PO4", 97.976895, 0.80, _MB["phosph"], None, 0),
]

# Double cascades on low-cost fragments (cost <= 2.2)
CASCADE_NL_RULES = [
    ("2H2O", 36.021129, 1.55, _MB["aliph_oh"] | _MB["cooh"], _ELEM_O2_BIT),
    ("2CO", 55.989829, 2.05, _MB["carbonyl"] | _MB["ester_lact"] | _MB["phenol_oh"], _ELEM_O2_BIT),
    ("H2O+CO2", 62.000394, 1.65, _MB["cooh"] | _MB["ester_lact"], _ELEM_O3_BIT),
    ("CH3+CO", 43.018390, 1.85, _MB["methoxy"], _ELEM_O_BIT),
    ("H2O+NH3", 35.037114, 1.75, _MB["amine_nh"] | _MB["amide"], _ELEM_O_BIT),
]


def estimate_query_neutral_mass(prec_mz: float, adduct: str) -> float:
    a = str(adduct).strip()
    if a in ADDUCT_NEUTRAL_SHIFTS:
        return float(prec_mz) - ADDUCT_NEUTRAL_SHIFTS[a]
    if a.startswith("[2M"):
        sh = 22.989218 if "Na" in a else (1.007276 if "+" in a else -1.007276)
        return (float(prec_mz) - sh) / 2.0
    return float(prec_mz) - (1.007276 if a.endswith("+") else -1.007276)


def parse_pol(mode_val, adduct: str) -> int:
    s = str(mode_val or "").lower().strip()
    a = str(adduct or "").strip()
    if "neg" in s or a.endswith("-"):
        return -1
    if "pos" in s or a.endswith("+"):
        return 1
    return 1


def parse_ce(val) -> float:
    if val is None:
        return -1.0
    if isinstance(val, (int, float)):
        return float(val) if math.isfinite(float(val)) and float(val) > 0 else -1.0
    try:
        arr = np.asarray(val, dtype=np.float64).ravel()
        arr = arr[np.isfinite(arr) & (arr > 0)]
        return float(np.median(arr)) if len(arr) else -1.0
    except Exception:
        return -1.0


def bond_bde_cost(mol: Chem.Mol, bond: Chem.Bond) -> float:
    """Chemically refined CID bond cleavage cost."""
    in_ring = bond.IsInRing()
    if bond.GetIsAromatic():
        a1, a2 = bond.GetBeginAtom(), bond.GetEndAtom()
        if a1.GetAtomicNum() != 6 or a2.GetAtomicNum() != 6:
            return 3.15
        return 3.50
    bt = bond.GetBondTypeAsDouble()
    if bt >= 2.5:
        return 3.90
    if bt >= 1.5:
        return 2.80 if not in_ring else 2.65
    a1, a2 = bond.GetBeginAtom(), bond.GetEndAtom()
    z1, z2 = a1.GetAtomicNum(), a2.GetAtomicNum()

    # Heteroatom bonds
    if z1 != 6 or z2 != 6:
        if {z1, z2} & {15, 16}:
            return 0.60 if not in_ring else 1.15
        if {z1, z2} & {17, 35, 53, 9}:
            return 0.75
        if {z1, z2} == {7, 8} or (z1 == 7 and z2 == 7) or (z1 == 8 and z2 == 8):
            return 0.75 if not in_ring else 1.15
        # C - O / C - N
        c_atom = a1 if z1 == 6 else a2
        het_atom = a2 if z1 == 6 else a1
        has_co = any(b2.GetBondTypeAsDouble() == 2.0 and b2.GetOtherAtom(c_atom).GetAtomicNum() == 8 for b2 in c_atom.GetBonds())
        o_cnt = sum(1 for nb in c_atom.GetNeighbors() if nb.GetAtomicNum() == 8)
        n_cnt = sum(1 for nb in c_atom.GetNeighbors() if nb.GetAtomicNum() == 7)
        if not in_ring:
            if o_cnt >= 2 and not has_co:
                return 0.55  # glycosidic / acetal O-C-O
            if het_atom.GetAtomicNum() == 8 and has_co:
                return 0.70  # ester / anhydride C(=O)-O
            if het_atom.GetAtomicNum() == 7 and has_co:
                return 0.85  # amide C(=O)-N
            if c_atom.GetIsAromatic():
                return 1.35  # Ar-OH / Ar-NH2 / Ar-OR
            if het_atom.GetAtomicNum() == 8 and c_atom.GetDegree() == 1:
                # Me-O-Ar check on het_atom neighbors
                if any(nb.GetIsAromatic() for nb in het_atom.GetNeighbors()):
                    return 0.90
            return 1.00
        # in-ring C-O / C-N
        if has_co and het_atom.GetAtomicNum() == 8:
            return 1.15  # lactone
        if has_co and het_atom.GetAtomicNum() == 7:
            return 1.25  # lactam
        return 1.20

    # C - C bonds
    if not in_ring:
        for a in (a1, a2):
            if a.GetIsAromatic() or any(nb.GetAtomicNum() != 6 for nb in a.GetNeighbors()):
                return 1.20  # benzylic / allylic / alpha-heteroatom / alpha-carbonyl
            if any(b2.GetBondTypeAsDouble() >= 2.0 for b2 in a.GetBonds()):
                return 1.20
        return 1.70
    # in-ring C-C
    if any(a.GetIsAromatic() or any(nb.GetAtomicNum() != 6 for nb in a.GetNeighbors()) for a in (a1, a2)):
        return 1.65
    return 2.05


def _carriers_for_adduct(adduct: str, pol: int) -> tuple[float, ...]:
    a = str(adduct or "").strip()
    if a == "[M+Na]+":
        return (PROTON, M_NA - M_E)
    if a == "[M+K]+":
        return (PROTON, M_K - M_E)
    if a == "[M+NH4]+":
        return (PROTON, M_NH4 - M_E)
    if a in ("[M+CH2O2-H]-", "[M+FA-H]-", "[M+HCOO]-"):
        return (-PROTON, M_FORMATE - M_E)
    if a == "[M+Cl]-":
        return (-PROTON, M_CL + M_E)
    return (PROTON,) if pol >= 0 else (-PROTON,)


def _bfs_component(start: int, adj: list[int]) -> int:
    vis = 1 << start
    front = vis
    while front:
        nxt = 0
        f = front
        while f:
            lsb = f & -f
            nxt |= adj[lsb.bit_length() - 1]
            f ^= lsb
        front = nxt & ~vis
        vis |= front
    return vis


def enumerate_comb_frags(
    smiles: str,
    max_ring_bonds: int = 36,
    max_frags_out: int = 1200,
) -> dict | None:
    """Enumerate depth 1..4 combinatorial cleavages + SMARTS-gated NL cascades."""
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    n = mol.GetNumAtoms()
    ri = mol.GetRingInfo()
    n_rings = int(ri.NumRings())
    if n <= 1 or n > 96:
        tot_m = float(rdMolDescriptors.CalcExactMolWt(mol))
        return {
            "mass": np.zeros(0, dtype=np.float64),
            "cost": np.zeros(0, dtype=np.float32),
            "depth": np.zeros(0, dtype=np.uint8),
            "mask_lo": np.zeros(0, dtype=np.uint64),
            "mask_hi": np.zeros(0, dtype=np.uint32),
            "pos_ok": np.zeros(0, dtype=bool),
            "neg_ok": np.zeros(0, dtype=bool),
            "is_nl": np.zeros(0, dtype=bool),
            "comp_pairs": [],
            "tr_single": [],
            "tr_cascade": [],
            "motif_flags": 0,
            "n_atoms": n,
            "n_rings": n_rings,
            "tot_mass": tot_m,
        }

    atom_mass = np.empty(n, dtype=np.float64)
    atom_z = np.empty(n, dtype=np.int32)
    pos_charge_mask = 0
    neg_base_mask = 0
    for i, a in enumerate(mol.GetAtoms()):
        z = a.GetAtomicNum()
        atom_z[i] = z
        atom_mass[i] = PT.GetMostCommonIsotopeMass(z) + a.GetTotalNumHs() * M_H
        if z in (7, 8, 15, 16) or a.GetIsAromatic() or any(b.GetBondTypeAsDouble() >= 2.0 for b in a.GetBonds()):
            pos_charge_mask |= (1 << i)
        if z in (7, 8, 15, 16, 9, 17, 35, 53):
            neg_base_mask |= (1 << i)
    tot_mass = float(atom_mass.sum())

    # Pre-compile atom masks for SMARTS motifs + charge retention
    motif_atom_masks: dict[str, int] = {nm: 0 for nm in _MOTIF_NAMES}
    mol_motif_flags = 0
    for nm, pat in _MOTIF_PATS:
        if pat is None:
            continue
        matches = mol.GetSubstructMatches(pat)
        if matches:
            mol_motif_flags |= _MOTIF_BIT[nm]
            am = 0
            for tup in matches:
                for a_idx in tup:
                    am |= (1 << a_idx)
            motif_atom_masks[nm] = am

    neg_strong_mask = 0
    for tup in mol.GetSubstructMatches(_NEG_STRONG_PAT):
        for a_idx in tup:
            neg_strong_mask |= (1 << a_idx)
    neg_med_mask = 0
    for tup in mol.GetSubstructMatches(_NEG_MED_PAT):
        for a_idx in tup:
            neg_med_mask |= (1 << a_idx)
    neg_charge_mask = neg_strong_mask | neg_med_mask | neg_base_mask

    all_mask = (1 << n) - 1
    o_mask = n_mask = 0
    for i in range(n):
        if atom_z[i] == 8:
            o_mask |= (1 << i)
        elif atom_z[i] == 7:
            n_mask |= (1 << i)

    # Ring membership lookup per bond for RDA / heteroring bonus
    atom_rings = ri.AtomRings()
    bond_ring_ids: dict[int, list[int]] = defaultdict(list)
    ring_has_cc_or_het: dict[int, bool] = {}
    for r_i, ar in enumerate(atom_rings):
        if len(ar) == 6:
            aset = set(ar)
            has_het_or_dbl = False
            for a_idx in ar:
                at = mol.GetAtomWithIdx(a_idx)
                if at.GetAtomicNum() in (7, 8, 16):
                    has_het_or_dbl = True
                    break
                if any(b.GetBondTypeAsDouble() == 2.0 and not b.GetIsAromatic() for b in at.GetBonds()):
                    has_het_or_dbl = True
                    break
            ring_has_cc_or_het[r_i] = has_het_or_dbl
        else:
            ring_has_cc_or_het[r_i] = False

    bonds = []
    adj = [0] * n
    for bi, b in enumerate(mol.GetBonds()):
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        c = bond_bde_cost(mol, b)
        is_arom = b.GetIsAromatic()
        rids = []
        if b.IsInRing():
            for r_i, ar in enumerate(atom_rings):
                if u in ar and v in ar:
                    rids.append(r_i)
        bonds.append((u, v, c, b.IsInRing(), is_arom, rids))
        adj[u] |= (1 << v)
        adj[v] |= (1 << u)

    n_chunks = (n + 7) // 8
    chunk_lut = []
    for ch in range(n_chunks):
        lut = [0.0] * 256
        base = ch * 8
        lim = min(8, n - base)
        for mask in range(1, 1 << lim):
            lsb = mask & -mask
            lut[mask] = lut[mask ^ lsb] + atom_mass[base + lsb.bit_length() - 1]
        chunk_lut.append(lut)

    def mask_mass(mask: int) -> float:
        s = 0.0
        for ch in range(n_chunks):
            b = (mask >> (ch * 8)) & 0xFF
            if b:
                s += chunk_lut[ch][b]
        return s

    def mask_motif_bits(mask: int) -> int:
        om = mask & o_mask
        bits = 0
        if om:
            bits |= _ELEM_O_BIT
            om2 = om & (om - 1)
            if om2:
                bits |= _ELEM_O2_BIT
                if om2 & (om2 - 1):
                    bits |= _ELEM_O3_BIT
        if mask & n_mask:
            bits |= _ELEM_N_BIT
        for nm, am in motif_atom_masks.items():
            if am and (mask & am):
                bits |= _MOTIF_BIT[nm]
        return bits

    # Keep up to 2 distinct entries per 0.2 mDa bucket if second distinct mask is within +0.45 cost
    # value: list of (mass, cost, depth, mask, is_nl, m_bits)
    best_frags: dict[int, list[tuple[float, float, int, int, int, int]]] = {}
    depth2_bridges: list[tuple[int, float]] = []
    ring_cut_masks: list[tuple[int, int, float]] = []
    depth3_br: list[tuple[int, float]] = []
    comp_pairs_raw: list[tuple[float, float, float]] = []

    def record(mask: int, cost: float, depth: int, is_nl: int = 0) -> None:
        if mask == 0 or mask == all_mask:
            return
        m = mask_mass(mask)
        if m < 40.0 or m > tot_mass - 12.0:
            return
        q = int(round(m * 5000.0))
        lst = best_frags.get(q)
        if lst is None:
            best_frags[q] = [(m, cost, depth, mask, is_nl, mask_motif_bits(mask))]
            return
        # Check if same mask already exists
        for idx_e, ent in enumerate(lst):
            if ent[3] == mask and ent[4] == is_nl:
                if cost < ent[1]:
                    lst[idx_e] = (m, cost, depth, mask, is_nl, ent[5])
                return
        best_c = min(ent[1] for ent in lst)
        if cost < best_c:
            mb = mask_motif_bits(mask)
            new_e = (m, cost, depth, mask, is_nl, mb)
            if len(lst) < 2:
                lst.append(new_e)
            else:
                # Replace worse one
                worst_i = 0 if lst[0][1] >= lst[1][1] else 1
                lst[worst_i] = new_e
        elif len(lst) < 2 and cost <= best_c + 0.45:
            lst.append((m, cost, depth, mask, is_nl, mask_motif_bits(mask)))

    bridges = [(u, v, c) for (u, v, c, ir, _, _) in bonds if not ir]
    ring_bonds = [(u, v, c, is_ar, rids) for (u, v, c, ir, is_ar, rids) in bonds if ir]

    # Depth 1: acyclic bridge cuts
    bridge_masks = []
    for u, v, c in bridges:
        adj[u] ^= (1 << v)
        adj[v] ^= (1 << u)
        m1 = _bfs_component(u, adj)
        m2 = all_mask ^ m1
        adj[u] ^= (1 << v)
        adj[v] ^= (1 << u)
        record(m1, c, 1)
        record(m2, c, 1)
        bridge_masks.append((m1, m2, c))
        mm1, mm2 = mask_mass(m1), mask_mass(m2)
        if mm1 >= 42.0 and mm2 >= 42.0:
            comp_pairs_raw.append((c, min(mm1, mm2), max(mm1, mm2)))

    # Depth 2a: 2-bridge cuts
    nb = len(bridge_masks)
    seen_d2b = {}
    for i in range(nb):
        a1, a2, c1 = bridge_masks[i]
        for j in range(i + 1, nb):
            b1, b2, c2 = bridge_masks[j]
            cc = c1 + c2
            for x in (a1 & b1, a1 & b2, a2 & b1, a2 & b2):
                if x and x != a1 and x != a2 and x != b1 and x != b2:
                    record(x, cc, 2)
                    xc = all_mask ^ x
                    record(xc, cc, 2)
                    if cc <= 3.6:
                        if x not in seen_d2b or cc < seen_d2b[x]:
                            seen_d2b[x] = cc
    if seen_d2b:
        depth2_bridges = sorted(seen_d2b.items(), key=lambda t: t[1])[:60]

    # Depth 2b: 2-bond ring cleavages within connected ring systems
    ring_bonds.sort(key=lambda t: t[2])
    ring_bonds = ring_bonds[:max_ring_bonds]
    ring_adj_nodes = defaultdict(list)
    for idx, (u, v, _, _, _) in enumerate(ring_bonds):
        ring_adj_nodes[u].append(idx)
        ring_adj_nodes[v].append(idx)
    visited_rb = [False] * len(ring_bonds)
    rb_groups = []
    for idx in range(len(ring_bonds)):
        if visited_rb[idx]:
            continue
        grp, q_bfs = [], [idx]
        visited_rb[idx] = True
        while q_bfs:
            cur = q_bfs.pop()
            grp.append(cur)
            u, v, _, _, _ = ring_bonds[cur]
            for nb_i in ring_adj_nodes[u] + ring_adj_nodes[v]:
                if not visited_rb[nb_i]:
                    visited_rb[nb_i] = True
                    q_bfs.append(nb_i)
        if len(grp) >= 2:
            rb_groups.append(grp)

    for grp in rb_groups:
        ng = len(grp)
        for a in range(ng):
            u1, v1, c1, ar1, rids1 = ring_bonds[grp[a]]
            adj[u1] ^= (1 << v1)
            adj[v1] ^= (1 << u1)
            for b in range(a + 1, ng):
                u2, v2, c2, ar2, rids2 = ring_bonds[grp[b]]
                adj[u2] ^= (1 << v2)
                adj[v2] ^= (1 << u2)
                m1 = _bfs_component(u1, adj)
                if m1 != all_mask:
                    m2 = all_mask ^ m1
                    cc = c1 + c2
                    # RDA / heteroring cross-ring cleavage bonus
                    if (int(ar1) + int(ar2)) <= 1:
                        shared = set(rids1) & set(rids2)
                        if any(ring_has_cc_or_het.get(r_i, False) for r_i in shared):
                            cc = max(0.8, cc - 0.45)
                    record(m1, cc, 2)
                    record(m2, cc, 2)
                    if cc <= 5.2:
                        ring_cut_masks.append((m1, m2, cc))
                    if cc <= 3.6:
                        mm1, mm2 = mask_mass(m1), mask_mass(m2)
                        if mm1 >= 42.0 and mm2 >= 42.0:
                            comp_pairs_raw.append((cc, min(mm1, mm2), max(mm1, mm2)))
                adj[u2] ^= (1 << v2)
                adj[v2] ^= (1 << u2)
            adj[u1] ^= (1 << v1)
            adj[v1] ^= (1 << u1)

    # Deduplicated ring cuts sorted by cost
    seen_rc = {}
    for r1, r2, rc in ring_cut_masks:
        k_rc = r1 if r1 < r2 else r2
        if k_rc not in seen_rc or rc < seen_rc[k_rc][2]:
            seen_rc[k_rc] = (r1, r2, rc)
    top_rc = sorted(seen_rc.values(), key=lambda t: t[2])[:50]

    # Depth 3a: 3-bridge cuts (labile bridge x depth-2 bridge)
    if bridge_masks and depth2_bridges:
        lab_3a = [(a1, a2, c) for (a1, a2, c) in sorted(bridge_masks, key=lambda t: t[2]) if c <= 1.75][:16]
        for a1, a2, cb in lab_3a:
            for d2m, c2 in depth2_bridges:
                cc = cb + c2 + 0.25
                if cc > 5.2:
                    continue
                for x in (a1 & d2m, a2 & d2m):
                    if x and x != d2m and x != a1 and x != a2:
                        record(x, cc, 3)

    # Depth 3b: bridge x ring cut
    seen_d3br = {}
    if bridge_masks and top_rc:
        lab_3b = [(a1, a2, c) for (a1, a2, c) in sorted(bridge_masks, key=lambda t: t[2]) if c <= 1.90][:18]
        for a1, a2, cb in lab_3b:
            for r1, r2, cr in top_rc:
                cc = cb + cr + 0.25
                if cc > 5.8:
                    continue
                for x in (a1 & r1, a1 & r2, a2 & r1, a2 & r2):
                    if x and x != a1 and x != a2 and x != r1 and x != r2:
                        record(x, cc, 3)
                        if cc <= 5.5 and (x not in seen_d3br or cc < seen_d3br[x]):
                            seen_d3br[x] = cc
    if seen_d3br:
        depth3_br = sorted(seen_d3br.items(), key=lambda t: t[1])[:40]

    # Depth 4a: 2-ring-system sequential cuts
    if len(top_rc) >= 2:
        top_rc4 = [t for t in top_rc if t[2] <= 4.4][:30]
        n_rc4 = len(top_rc4)
        for i in range(n_rc4):
            r1a, r1b, c1 = top_rc4[i]
            for j in range(i + 1, n_rc4):
                r2a, r2b, c2 = top_rc4[j]
                cc = c1 + c2 + 0.35
                if cc > 6.2:
                    continue
                for x in (r1a & r2a, r1a & r2b, r1b & r2a, r1b & r2b):
                    if x and x != r1a and x != r1b and x != r2a and x != r2b:
                        record(x, cc, 4)

    # Depth 4b: labile bridge x depth-3 (bridge x ring)
    if bridge_masks and depth3_br:
        lab_4b = [(a1, a2, c) for (a1, a2, c) in sorted(bridge_masks, key=lambda t: t[2]) if c <= 1.25][:10]
        for a1, a2, cb in lab_4b:
            for d3m, c3 in depth3_br:
                cc = cb + c3 + 0.25
                if cc > 5.8:
                    continue
                for x in (a1 & d3m, a2 & d3m):
                    if x and x != d3m and x != a1 and x != a2:
                        record(x, cc, 4)

    # Active NL transitions on intact molecule
    intact_bits = mask_motif_bits(all_mask)
    tr_single = []
    for name, lm, c_act, req_m, c_fb, req_el in SINGLE_NL_RULES:
        if intact_bits & req_m:
            tr_single.append((name, lm, c_act))
        elif c_fb is not None and (intact_bits & req_el):
            tr_single.append((name, lm, c_fb))
    tr_cascade = []
    for name, lm, c_act, req_m, req_el in CASCADE_NL_RULES:
        if (intact_bits & req_m) and (intact_bits & req_el):
            tr_cascade.append((name, lm, c_act))

    # Apply SMARTS-gated single & double neutral losses on base fragments + intact
    base_items = [(tot_mass, 0.0, 0, all_mask, 0, intact_bits)]
    for lst in best_frags.values():
        base_items.extend(lst)

    def record_nl(m2: float, nc: float, msk: int, mb: int) -> None:
        if m2 < 40.0:
            return
        q = int(round(m2 * 5000.0))
        lst = best_frags.get(q)
        if lst is None:
            best_frags[q] = [(m2, nc, 5, msk, 1, mb)]
            return
        for idx_e, ent in enumerate(lst):
            if ent[3] == msk and ent[4] == 1:
                if nc < ent[1]:
                    lst[idx_e] = (m2, nc, 5, msk, 1, mb)
                return
        best_c = min(ent[1] for ent in lst)
        if nc < best_c:
            new_e = (m2, nc, 5, msk, 1, mb)
            if len(lst) < 2:
                lst.append(new_e)
            else:
                worst_i = 0 if lst[0][1] >= lst[1][1] else 1
                lst[worst_i] = new_e
        elif len(lst) < 2 and nc <= best_c + 0.45:
            lst.append((m2, nc, 5, msk, 1, mb))

    for m_val, c_val, _, msk, is_nl_flag, mb in base_items:
        if is_nl_flag or c_val > 3.6:
            continue
        for _, nl_m, c_act, req_m, c_fb, req_el in SINGLE_NL_RULES:
            if mb & req_m:
                record_nl(m_val - nl_m, c_val + c_act, msk, mb)
            elif c_fb is not None and (mb & req_el):
                record_nl(m_val - nl_m, c_val + c_fb, msk, mb)
        if c_val <= 2.2:
            for _, nl_m, c_act, req_m, req_el in CASCADE_NL_RULES:
                if (mb & req_m) and (mb & req_el):
                    record_nl(m_val - nl_m, c_val + c_act, msk, mb)

    vals = [ent for lst in best_frags.values() for ent in lst]
    if max_frags_out > 0 and len(vals) > max_frags_out:
        vals.sort(key=lambda t: t[1])
        vals = vals[:max_frags_out]
    vals.sort(key=lambda t: t[0])

    F = len(vals)
    mass = np.array([v[0] for v in vals], dtype=np.float64)
    cost = np.array([v[1] for v in vals], dtype=np.float32)
    depth = np.array([v[2] for v in vals], dtype=np.uint8)
    mask_lo = np.array([v[3] & 0xFFFFFFFFFFFFFFFF for v in vals], dtype=np.uint64)
    mask_hi = np.array([(v[3] >> 64) & 0xFFFFFFFF for v in vals], dtype=np.uint32)
    is_nl_arr = np.array([bool(v[4]) for v in vals], dtype=bool)
    pos_ok = np.array([bool(v[3] & pos_charge_mask) for v in vals], dtype=bool)
    neg_ok = np.array([bool(v[3] & neg_charge_mask) for v in vals], dtype=bool)

    comp_pairs_raw.sort(key=lambda t: t[0])
    comp_pairs = comp_pairs_raw[:60]

    return {
        "mass": mass,
        "cost": cost,
        "depth": depth,
        "mask_lo": mask_lo,
        "mask_hi": mask_hi,
        "pos_ok": pos_ok,
        "neg_ok": neg_ok,
        "is_nl": is_nl_arr,
        "comp_pairs": comp_pairs,
        "tr_single": tr_single,
        "tr_cascade": tr_cascade,
        "motif_flags": mol_motif_flags,
        "n_atoms": n,
        "n_rings": n_rings,
        "tot_mass": tot_mass,
    }


def _prep_spectrum_peaks(spec: dict) -> dict | None:
    mzs = np.asarray(spec.get("mz", ()), dtype=np.float64).ravel()
    ints = np.asarray(spec.get("it", ()), dtype=np.float64).ravel()
    n = min(len(mzs), len(ints))
    if n == 0:
        return None
    mzs, ints = mzs[:n], ints[:n]
    prec = float(spec.get("prec", 0.0))
    adduct = str(spec.get("adduct", "") or "")
    pol = parse_pol(spec.get("mode", 1), adduct)
    ce = float(spec.get("ce", -1.0))
    q_nm = estimate_query_neutral_mass(prec, adduct)
    intact = q_nm + (PROTON if pol >= 0 else -PROTON)
    mask = np.isfinite(mzs) & np.isfinite(ints) & (mzs >= 55.0) & (mzs < prec - 1.5) & (np.abs(mzs - intact) > 1.5) & (ints > 0.005)
    if not np.any(mask):
        return None
    pm, pi = mzs[mask], ints[mask]
    if len(pm) > 30:
        ix = np.argsort(-pi)[:30]
        pm, pi = pm[ix], pi[ix]
    # Sort descending by m/z so DAG i -> j implies mz[i] > mz[j]
    desc = np.argsort(-pm)
    pm, pi = pm[desc], pi[desc]
    pw = np.sqrt(pi) * np.sqrt(np.clip(pm / max(prec, 100.0), 0.05, 1.0))
    w_sum = float(pw.sum())
    if w_sum <= 1e-12:
        return None
    cars = _carriers_for_adduct(adduct, pol)
    tols = np.maximum(0.005, pm * 12e-6)
    mv2_unexp = spec.get("mv2_unexp")  # optional precomputed flag
    return {
        "pm": pm,
        "pi": pi,
        "pw": pw,
        "w_sum": w_sum,
        "prec": prec,
        "q_nm": q_nm,
        "pol": pol,
        "adduct": adduct,
        "ce": ce,
        "cars": cars,
        "tols": tols,
    }


def _mv2_peak_unexplained(ps: dict, mv2_info: dict | None, ppm_sigma: float = 5.0) -> np.ndarray:
    """Boolean mask of peaks unexplained by magma_v2_kit (best_val < 0.10)."""
    pm = ps["pm"]
    P = len(pm)
    if mv2_info is None or len(mv2_info["mass"]) == 0:
        return np.ones(P, dtype=bool)
    f_mass = mv2_info["mass"]
    f_cost = mv2_info["cost"]
    pol = ps["pol"]
    adduct = ps["adduct"]
    is_na = "Na" in adduct
    if pol >= 0:
        shifts = [(1.007276, 0.0), (-1.008374, 0.25), (-M_E, 0.45), (2 * M_H - M_E, 0.65), (-2 * M_H - M_E, 0.70)]
        if is_na:
            shifts.append((M_NA - M_E, 0.20))
    else:
        shifts = [(-1.007276, 0.0), (M_E, 0.45), (-2 * M_H + M_E, 0.55), (M_H + M_E, 0.65), (-3 * M_H + M_E, 0.75)]
    best = np.zeros(P, dtype=np.float64)
    tols = np.maximum(0.008, pm * 18e-6)
    inv2s2 = -0.5 / (ppm_sigma * ppm_sigma)
    for sh, shp in shifts:
        targs = pm - sh
        lo = np.searchsorted(f_mass, targs - tols, side="left")
        hi = np.searchsorted(f_mass, targs + tols, side="right")
        for idx in np.where(hi > lo)[0]:
            sl = slice(lo[idx], hi[idx])
            ep = 1e6 * np.abs(f_mass[sl] - targs[idx]) / np.maximum(pm[idx], 150.0)
            v = float(np.max(np.exp(-0.35 * (f_cost[sl] + shp)) * np.exp(inv2s2 * ep * ep)))
            if v > best[idx]:
                best[idx] = v
    return best < 0.10


def _score_one_spectrum(
    ps: dict,
    fi: dict,
    mv2_info: dict | None = None,
    ppm_sigma: float = 5.0,
) -> tuple[dict[str, float], np.ndarray, list[float]]:
    """Score one candidate against one prepped spectrum.

    Returns (channel_scores_dict, best_peak_score_array, neutral_masses_covered).
    """
    pm = ps["pm"]
    pw = ps["pw"]
    w_sum = ps["w_sum"]
    P = len(pm)
    f_mass = fi["mass"]
    if len(f_mass) == 0:
        z = {k: 0.0 for k in ("cf_bde_ce", "cf_null_llr", "cf_tree", "cf_comp_nl", "cf_motif_nl", "cf_v10_resid")}
        return z, np.zeros(P, dtype=np.float64), []

    f_cost = fi["cost"]
    f_lo = fi["mask_lo"]
    f_hi = fi["mask_hi"]
    pol = ps["pol"]
    ch_ok = fi["pos_ok"] if pol >= 0 else fi["neg_ok"]
    ch_mult_arr = np.where(ch_ok, 1.0, 0.55 if pol >= 0 else 0.25)

    ce = ps["ce"]
    if ce > 0 and ce <= 20.0:
        beta = 0.50
    elif ce >= 45.0:
        beta = 0.24
    else:
        beta = 0.35

    cars = ps["cars"]
    if pol >= 0:
        h_shifts = ((0, 0.0), (-1, 0.30), (-2, 0.65), (1, 0.35), (2, 0.70))
    else:
        h_shifts = ((0, 0.0), (-1, 0.35), (1, 0.45), (-2, 0.75))

    shifts = []
    for c_i, car in enumerate(cars):
        c_pen = 0.0 if c_i == 0 else 0.20
        for dh, hp in h_shifts:
            # exact carrier + H-shift: H-transfer shifts neutral mass by dh*M_H
            shifts.append((car + dh * M_H, c_pen + hp, abs(dh) == 0))

    inv2s2 = -0.5 / (ppm_sigma * ppm_sigma)
    tols = ps["tols"]

    best_s = np.zeros(P, dtype=np.float64)
    best_idx = np.full(P, -1, dtype=np.int32)
    best_cost = np.full(P, 99.0, dtype=np.float64)
    best_neut_mass = np.zeros(P, dtype=np.float64)

    # Also store up to top-2 candidate fragment indices per peak for tree nesting
    top_cand_f = [[] for _ in range(P)]

    for sh, sh_pen, is_prim in shifts:
        targs = pm - sh
        lo = np.searchsorted(f_mass, targs - tols, side="left")
        hi = np.searchsorted(f_mass, targs + tols, side="right")
        for p_i in np.where(hi > lo)[0]:
            sl = slice(lo[p_i], hi[p_i])
            errs_ppm = 1e6 * np.abs(f_mass[sl] - targs[p_i]) / max(pm[p_i], 150.0)
            vals = np.exp(-beta * (f_cost[sl] + sh_pen)) * np.exp(inv2s2 * errs_ppm * errs_ppm) * ch_mult_arr[sl]
            j_rel = int(np.argmax(vals))
            v_best = float(vals[j_rel])
            abs_i = int(lo[p_i]) + j_rel
            if v_best > 0.05:
                top_cand_f[p_i].append((v_best, abs_i, float(f_cost[abs_i] + sh_pen)))
            if v_best > best_s[p_i]:
                best_s[p_i] = v_best
                best_idx[p_i] = abs_i
                best_cost[p_i] = float(f_cost[abs_i] + sh_pen)
                best_neut_mass[p_i] = float(f_mass[abs_i])

    cf_bde_ce = float((pw * best_s).sum() / w_sum)

    # 2. Local +-25 Da random-hit null correction (primary shift)
    prim_sh = shifts[0][0]
    targs0 = pm - prim_sh
    w_lo = np.searchsorted(f_mass, targs0 - 25.0, side="left")
    w_hi = np.searchsorted(f_mass, targs0 + 25.0, side="right")
    exp_fcost_all = np.exp(-beta * f_cost.astype(np.float64)) * ch_mult_arr
    # Effective Gaussian integral width in Da: sqrt(2*pi) * sigma_da ~ 2.5066 * tol/2
    null_vals = np.zeros(P, dtype=np.float64)
    for p_i in range(P):
        a, b = int(w_lo[p_i]), int(w_hi[p_i])
        if b > a:
            sig_da = max(0.002, pm[p_i] * ppm_sigma * 1e-6)
            eff_w = 2.506628 * sig_da
            e_null = min(1.0, float(exp_fcost_all[a:b].sum()) * eff_w / 50.0)
            null_vals[p_i] = best_s[p_i] - 0.65 * e_null
        else:
            null_vals[p_i] = best_s[p_i]
    cf_null_llr = float((pw * null_vals).sum() / w_sum)

    # 3. Maximum-Weight Hierarchical Fragmentation Tree (DAG over descending pm)
    all_tr = fi["tr_single"] + fi["tr_cascade"]
    for p_i in range(P):
        if len(top_cand_f[p_i]) > 2:
            top_cand_f[p_i].sort(key=lambda t: -t[0])
            top_cand_f[p_i] = top_cand_f[p_i][:2]

    # Precursor-to-peak support
    prec = ps["prec"]
    tr_diffs = np.array([t[1] for t in all_tr], dtype=np.float64) if all_tr else np.zeros(0, dtype=np.float64)
    tr_costs = np.array([t[2] for t in all_tr], dtype=np.float64) if all_tr else np.zeros(0, dtype=np.float64)
    dp_sup = np.zeros(P, dtype=np.float64)

    if P > 0 and len(tr_diffs) > 0:
        prec_d = prec - pm
        for p_i in range(P):
            d = prec_d[p_i]
            dt = max(0.006, d * 15e-6)
            m_tr = np.abs(tr_diffs - d) <= dt
            if np.any(m_tr):
                c_m = float(np.min(tr_costs[m_tr]))
                dp_sup[p_i] = max(dp_sup[p_i], 0.40 * math.exp(-beta * c_m))

    # Top-down DAG edges i -> j (pm[i] > pm[j])
    for j in range(P):
        sc_j = best_s[j]
        if sc_j <= 0.05 and len(tr_diffs) == 0:
            continue
        f_list_j = top_cand_f[j]
        for i in range(j):
            if best_s[i] <= 0.10 and dp_sup[i] <= 0.05:
                continue
            edge_bon = 0.0
            # Subgraph nesting check
            if f_list_j and top_cand_f[i]:
                for _, fi_j, cj in f_list_j:
                    lj, hj = f_lo[fi_j], f_hi[fi_j]
                    for _, fi_i, ci in top_cand_f[i]:
                        if (lj & ~f_lo[fi_i]) == 0 and (hj & ~f_hi[fi_i]) == 0:
                            sub_b = 0.35 * math.exp(-0.20 * max(0.0, cj - ci)) * min(best_s[i], 1.0)
                            if sub_b > edge_bon:
                                edge_bon = sub_b
            # Exact motif-gated NL jump pm[i] - pm[j]
            if len(tr_diffs) > 0:
                d_ij = pm[i] - pm[j]
                dt = max(0.006, d_ij * 15e-6)
                m_tr = np.abs(tr_diffs - d_ij) <= dt
                if np.any(m_tr):
                    c_m = float(np.min(tr_costs[m_tr]))
                    nl_b = 0.45 * math.exp(-beta * c_m) * max(best_s[i], 0.30)
                    if nl_b > edge_bon:
                        edge_bon = nl_b
            if edge_bon > 0.0:
                cand_sup = edge_bon + 0.35 * dp_sup[i]
                if cand_sup > dp_sup[j]:
                    dp_sup[j] = cand_sup
    cf_tree = float((pw * best_s * (1.0 + 0.50 * np.minimum(dp_sup, 1.5))).sum() / w_sum)

    # 4. Complementary pair & Precursor NL mirror
    comp_hits = 0.0
    comp_possible = max(1, min(len(fi["comp_pairs"]), 10))
    neut_hits = sorted([float(best_neut_mass[p]) for p in range(P) if best_s[p] >= 0.20])
    if neut_hits and fi["comp_pairs"]:
        nh_arr = np.array(neut_hits, dtype=np.float64)
        for c_pair, m_small, m_big in fi["comp_pairs"][:30]:
            ts = max(0.008, m_small * 18e-6)
            tb = max(0.008, m_big * 18e-6)
            has_s = bool(np.any(np.abs(nh_arr - m_small) <= ts))
            has_b = bool(np.any(np.abs(nh_arr - m_big) <= tb))
            if has_s and has_b:
                comp_hits += math.exp(-beta * c_pair)
    # Precursor NL mirror: intact neutral loss (prec - pm) matched directly in cleaved subgraph masses (depth<=4)
    q_nm = ps["q_nm"]
    nl_mirror_sum = 0.0
    if q_nm > 60.0:
        car0 = cars[0]
        lost_neutrals = q_nm - (pm - car0)
        valid_ln = lost_neutrals > 40.0
        if np.any(valid_ln):
            ln_arr = lost_neutrals[valid_ln]
            pw_ln = pw[valid_ln]
            tols_ln = np.maximum(0.008, ln_arr * 18e-6)
            lo_ln = np.searchsorted(f_mass, ln_arr - tols_ln, side="left")
            hi_ln = np.searchsorted(f_mass, ln_arr + tols_ln, side="right")
            for k_ln in np.where(hi_ln > lo_ln)[0]:
                sl = slice(lo_ln[k_ln], hi_ln[k_ln])
                non_nl = ~fi["is_nl"][sl]
                if np.any(non_nl):
                    mc = float(np.min(f_cost[sl][non_nl]))
                    nl_mirror_sum += float(pw_ln[k_ln]) * math.exp(-beta * mc)
    cf_comp_nl = 0.45 * min(1.5, comp_hits / (0.35 * comp_possible)) + 0.55 * (nl_mirror_sum / w_sum)

    # 5. SMARTS-motif-gated NL specificity (precursor + top-12 peak transitions)
    motif_score = 0.0
    if len(tr_diffs) > 0:
        prec_d = prec - pm
        for p_i in range(P):
            d = prec_d[p_i]
            dt = max(0.005, d * 12e-6)
            m_tr = np.abs(tr_diffs - d) <= dt
            if np.any(m_tr):
                c_m = float(np.min(tr_costs[m_tr]))
                motif_score += float(pw[p_i]) * math.exp(-beta * c_m)
        # top-12 intense peak-pair transitions
        top12 = np.argsort(-pw)[: min(12, P)]
        top12 = np.sort(top12)  # already sorted desc m/z by index
        pp_score = 0.0
        for a_k in range(len(top12)):
            ii = int(top12[a_k])
            for b_k in range(a_k + 1, len(top12)):
                jj = int(top12[b_k])
                d_ij = pm[ii] - pm[jj]
                if d_ij < 14.0:
                    continue
                dt = max(0.005, d_ij * 12e-6)
                m_tr = np.abs(tr_diffs - d_ij) <= dt
                if np.any(m_tr):
                    c_m = float(np.min(tr_costs[m_tr]))
                    pp_score += min(float(pw[ii]), float(pw[jj])) * math.exp(-beta * c_m)
        motif_score = (motif_score + 0.35 * pp_score) / w_sum
        # Mild specificity penalty if candidate asserts many high-probability motif transitions that never fire
        n_expected = sum(1 for _, _, cm in all_tr if cm <= 1.05)
        cf_motif_nl = motif_score - 0.015 * max(0, n_expected - 3)
    else:
        cf_motif_nl = 0.0

    # 6. Residual recovery strictly on peaks unexplained by magma_v2_kit
    unexp_mask = _mv2_peak_unexplained(ps, mv2_info, ppm_sigma=ppm_sigma)
    cf_v10_resid = float((pw[unexp_mask] * best_s[unexp_mask]).sum() / w_sum)

    out = {
        "cf_bde_ce": cf_bde_ce,
        "cf_null_llr": cf_null_llr,
        "cf_tree": cf_tree,
        "cf_comp_nl": cf_comp_nl,
        "cf_motif_nl": cf_motif_nl,
        "cf_v10_resid": cf_v10_resid,
    }
    return out, best_s, neut_hits


def _zscore_list(vals: list[float]) -> np.ndarray:
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) < 2:
        return np.zeros_like(arr)
    sd = float(np.std(arr))
    if sd <= 1e-12:
        return np.zeros_like(arr)
    return (arr - float(np.mean(arr))) / sd


def score_pool_comb_frags(
    spectra: list[dict],
    cand_smiles: list[str],
    frag_cache: dict[str, dict | None],
    mv2_cache: dict[str, dict | None] | None = None,
    ppm_sigma: float = 5.0,
) -> list[dict[str, float]]:
    """Score an entire candidate pool jointly across spectra (polarity-balanced) + cross-candidate IDF + cf_comb_pure."""
    K = len(cand_smiles)
    ch_names = ("cf_bde_ce", "cf_null_llr", "cf_tree", "cf_comp_nl", "cf_motif_nl", "cf_diag_idf", "cf_v10_resid", "cf_comb_pure")
    if K == 0:
        return []
    prepped = [p for p in (_prep_spectrum_peaks(sp) for sp in spectra) if p is not None]
    if not prepped:
        return [{c: 0.0 for c in ch_names} for _ in range(K)]

    # Group spectra by polarity for polarity-balanced pooling
    pos_idx = [si for si, ps in enumerate(prepped) if ps["pol"] >= 0]
    neg_idx = [si for si, ps in enumerate(prepped) if ps["pol"] < 0]

    per_cand_spec: list[list[dict[str, float]]] = [[] for _ in range(K)]
    per_spec_M: list[np.ndarray] = []
    pos_neut_by_c: list[list[float]] = [[] for _ in range(K)]
    neg_neut_by_c: list[list[float]] = [[] for _ in range(K)]

    for si, ps in enumerate(prepped):
        P = len(ps["pm"])
        M = np.zeros((K, P), dtype=np.float64)
        for ci, smi in enumerate(cand_smiles):
            fi = frag_cache.get(smi)
            if fi is None:
                per_cand_spec[ci].append({k: 0.0 for k in ch_names if k not in ("cf_diag_idf", "cf_comb_pure")})
                continue
            mv2i = mv2_cache.get(smi) if mv2_cache is not None else None
            sc_d, best_s, nhs = _score_one_spectrum(ps, fi, mv2_info=mv2i, ppm_sigma=ppm_sigma)
            per_cand_spec[ci].append(sc_d)
            M[ci, :] = best_s
            if nhs:
                if ps["pol"] >= 0:
                    pos_neut_by_c[ci].extend(nhs)
                else:
                    neg_neut_by_c[ci].extend(nhs)
        per_spec_M.append(M)

    # Diagnostic-Peak IDF weight per spectrum & candidate
    idf_by_c_s = np.zeros((K, len(prepped)), dtype=np.float64)
    for si, (ps, M) in enumerate(zip(prepped, per_spec_M)):
        pw = ps["pw"]
        if K >= 2:
            cnt = np.sum(M > 0.15, axis=0)
            stds = np.std(M, axis=0)
            idfs = np.log((K + 1.0) / (1.0 + cnt))
            w_d = pw * (0.25 + stds) * (0.50 + idfs)
        else:
            w_d = pw
        w_d_sum = float(w_d.sum())
        if w_d_sum > 1e-12:
            idf_by_c_s[:, si] = (M @ w_d) / w_d_sum

    # Cross-polarity complementary ion pair bonus (when both pos & neg spectra exist)
    xpol_bonus = np.zeros(K, dtype=np.float64)
    if pos_idx and neg_idx:
        for ci, smi in enumerate(cand_smiles):
            fi = frag_cache.get(smi)
            if fi is None or not fi["comp_pairs"]:
                continue
            p_arr = np.array(pos_neut_by_c[ci], dtype=np.float64) if pos_neut_by_c[ci] else None
            n_arr = np.array(neg_neut_by_c[ci], dtype=np.float64) if neg_neut_by_c[ci] else None
            if p_arr is not None and n_arr is not None:
                xb = 0.0
                for c_pair, ms, mb in fi["comp_pairs"][:20]:
                    ts, tb = max(0.008, ms * 18e-6), max(0.008, mb * 18e-6)
                    if (np.any(np.abs(p_arr - ms) <= ts) and np.any(np.abs(n_arr - mb) <= tb)) or (
                        np.any(np.abs(p_arr - mb) <= tb) and np.any(np.abs(n_arr - ms) <= ts)
                    ):
                        xb += math.exp(-0.35 * c_pair)
                xpol_bonus[ci] = min(0.5, 0.15 * xb)

    # Polarity-balanced pooling per candidate
    results: list[dict[str, float]] = [{} for _ in range(K)]
    base_keys = ("cf_bde_ce", "cf_null_llr", "cf_tree", "cf_comp_nl", "cf_motif_nl", "cf_v10_resid")
    for ci in range(K):
        d_out = {}
        for bk in base_keys:
            if pos_idx and neg_idx:
                vp = sum(per_cand_spec[ci][i][bk] for i in pos_idx) / len(pos_idx)
                vn = sum(per_cand_spec[ci][i][bk] for i in neg_idx) / len(neg_idx)
                d_out[bk] = 0.5 * vp + 0.5 * vn
            elif pos_idx:
                d_out[bk] = sum(per_cand_spec[ci][i][bk] for i in pos_idx) / len(pos_idx)
            else:
                d_out[bk] = sum(per_cand_spec[ci][i][bk] for i in neg_idx) / len(neg_idx)
        d_out["cf_comp_nl"] += float(xpol_bonus[ci])
        if pos_idx and neg_idx:
            ip = float(idf_by_c_s[ci, pos_idx].mean())
            in_ = float(idf_by_c_s[ci, neg_idx].mean())
            d_out["cf_diag_idf"] = 0.5 * ip + 0.5 * in_
        elif pos_idx:
            d_out["cf_diag_idf"] = float(idf_by_c_s[ci, pos_idx].mean())
        else:
            d_out["cf_diag_idf"] = float(idf_by_c_s[ci, neg_idx].mean())
        results[ci] = d_out

    # Fixed zero-parameter composite across candidate pool
    z_null = _zscore_list([r["cf_null_llr"] for r in results])
    z_tree = _zscore_list([r["cf_tree"] for r in results])
    z_idf = _zscore_list([r["cf_diag_idf"] for r in results])
    z_comp = _zscore_list([r["cf_comp_nl"] for r in results])
    z_motif = _zscore_list([r["cf_motif_nl"] for r in results])
    for ci in range(K):
        results[ci]["cf_comb_pure"] = float(
            0.25 * z_null[ci] + 0.25 * z_tree[ci] + 0.20 * z_idf[ci] + 0.15 * z_comp[ci] + 0.15 * z_motif[ci]
        )
    return results


def score_molecule_comb_frags(
    spectra: list[dict],
    cand_smiles: str,
    frag_cache: dict[str, dict | None],
    mv2_cache: dict[str, dict | None] | None = None,
    ppm_sigma: float = 5.0,
) -> dict[str, float]:
    return score_pool_comb_frags(spectra, [cand_smiles], frag_cache, mv2_cache=mv2_cache, ppm_sigma=ppm_sigma)[0]


if __name__ == "__main__":
    t0 = time.time()
    caffeine = "Cn1cnc2c1c(=O)n(C)c(=O)n2C"
    isoquerc = "O=c1c(O[C@@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"
    for nm, smi in [("caffeine", caffeine), ("isoquercitrin", isoquerc)]:
        te = time.time()
        fi = enumerate_comb_frags(smi)
        assert fi is not None and len(fi["mass"]) > 0
        print(f"[{nm}] atoms={fi['n_atoms']} n_frags={len(fi['mass'])} max_depth={int(fi['depth'].max())} time={1000*(time.time()-te):.2f} ms")

    # Chemical SMARTS-NL specificity self-test:
    # Pair of structural isomers (C9H10O4, exact mass 182.0579):
    #   Isomer A: 4-methoxyphenyl acetate (has acetyl C2H2O/AcOH motif, NO phenol OH, YES methoxy)
    #   Wait — better pair with identical formula C8H8O3 (MW 152.0473):
    #     A: phenyl acetate (acetyl ester, expects -42.0106 ketene & -60.0211 AcOH) -> CC(=O)Oc1ccccc1 (C8H8O2, 136.0524)
    #     B: 4-methoxybenzaldehyde (methoxy, expects -15.0235 CH3. & -32.0262 CH3OH) -> COc1ccc(C=O)cc1 (C8H8O2, 136.0524)
    iso_acetyl = "CC(=O)Oc1ccccc1"
    iso_methoxy = "COc1ccc(C=O)cc1"
    fc = {iso_acetyl: enumerate_comb_frags(iso_acetyl), iso_methoxy: enumerate_comb_frags(iso_methoxy)}
    prec_mh = 136.05243 + PROTON
    sp_acetyl = [{"mz": np.array([prec_mh - 42.010565, prec_mh - 60.021129, 95.04914]), "it": np.array([1.0, 0.5, 0.8]), "prec": prec_mh, "mode": 1, "adduct": "[M+H]+", "ce": 30.0}]
    sp_methoxy = [{"mz": np.array([prec_mh - 15.023475, prec_mh - 32.026215, prec_mh - 27.994915]), "it": np.array([1.0, 0.5, 0.8]), "prec": prec_mh, "mode": 1, "adduct": "[M+H]+", "ce": 30.0}]
    res_ac = score_pool_comb_frags(sp_acetyl, [iso_acetyl, iso_methoxy], fc)
    res_me = score_pool_comb_frags(sp_methoxy, [iso_acetyl, iso_methoxy], fc)
    assert res_ac[0]["cf_comb_pure"] > res_ac[1]["cf_comb_pure"], (res_ac[0], res_ac[1])
    assert res_me[1]["cf_comb_pure"] > res_me[0]["cf_comb_pure"], (res_me[0], res_me[1])
    print(f"Isomer discrimination OK: acetyl_on_acetyl={res_ac[0]['cf_comb_pure']:+.3f} > methoxy={res_ac[1]['cf_comb_pure']:+.3f} | methoxy_on_methoxy={res_me[1]['cf_comb_pure']:+.3f} > acetyl={res_me[0]['cf_comb_pure']:+.3f}")
    print(f"Total self-test elapsed: {1000*(time.time()-t0):.2f} ms")
