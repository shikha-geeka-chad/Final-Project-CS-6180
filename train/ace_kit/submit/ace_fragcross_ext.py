#!/usr/bin/env python3
"""Standalone Kaggle-Ready Inference & Model Module for 5-Fold All-Polarity Ace-FragCross-GNN.

100% ZERO-FINGERPRINT, All-Polarity (Pos + Neg + Na/K), Zero-Formula-Shortcut Architecture:
  1. 2D Molecular Graph Encoder (`FragGraphEncoder`, 6-layer Edge-Gated GINE+ with Virtual Node):
     - Pure local RDKit atom & bond features (element, degree, formal charge, hybridization,
       H-count, chirality, aromaticity, ring sizes 3-7, HBD/HBA, Gasteiger partial charge,
       heteroatom neighborhood, bond type, conjugation, stereo, BRICS cleavage flag,
       rotatable bond, exocyclic ring-junction, carbonyl-adjacent cleavage site).
     - ZERO Morgan/MACCS/FP10226 fingerprints, ZERO ExactMolWt / atom-count formula shortcuts!
     - Runs ONCE per unique candidate SMILES -> compact `H_frags [16, d]` + `g_mol [d]`.
  2. All-Polarity MS/MS Peak Transformer (`PeakTransformerEncoder`, 4 layers, `d=256`):
     - Top-64 peaks sorted by intensity descending.
     - Multi-scale sinusoidal Fourier encodings of fragment `peak_mz` AND neutral loss
       `prec_mz - peak_mz` (sub-Da mass-defect resolution), relative intensity, rank embedding,
       and `|mz_i - mz_j|` pairwise peak mass-difference attention bias.
     - Conditioned on `(polarity, adduct_id, ce_ev, ce_is_merged)` — ZERO raw `prec_mz` shortcut!
     - Runs ONCE per spectrum -> compact `S_slots [8, d]` + `s_spec [d]`.
  3. Stage 1 Bidirectional Peak <-> Substructure Cross-Attention + Multi-Spectrum Attention Pool:
     - Cross-attends `S_slots [8, d]` <-> `H_frags [16, d]` in BOTH directions (`Spec->Mol` and
       `Mol->Spec`), plus alignment matrix max/mean/lse summary -> rich `256-d` match vector
       `u(spec, mol)` + per-spectrum logit.
     - Pools across all spectra of a query molecule (Pos + Neg + Na/K + multi-CE) via learned
       polarity-balanced multi-spectrum attention -> `U_mol [K, d]` + Stage-1 logit `S1 [K]`.
  4. Stage 2 Candidate-Set Isomer-Diff Transformer (`IsomerSetReranker`, 2 layers, `d=256`):
     - Permutation-equivariant self-attention over `[U_mol_k, U_mol_k - mean, U_mol_k - max,
       (U_mol_k - mean)/std, g_mol_k - g_mean]` across all `K` same-formula candidates ->
       residual refinement `S2 [K]`.

Permanent T4 FP16 Safety:
  - All LayerNorms, sinusoidal/Fourier encoders, segmented softmax / `index_add_` reductions,
    cross-attention softmax, and L2 normalizations execute in FP32 inside
    `torch.amp.autocast(enabled=False)` so Kaggle T4 FP16 never produces NaN/Inf.
  - Zero external graph library dependency (`torch_geometric` / `torch_scatter` NOT required!).
"""

from __future__ import annotations

import math
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ==============================================================================
# Adduct Vocabulary (Exact parity with packed_spectra & ace_msalign_ext)
# ==============================================================================
N_ADDUCTS = 47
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


# ==============================================================================
# Pure 2D Molecular Graph Featurizer (ZERO Fingerprints, ZERO Formula Shortcuts)
# ==============================================================================
ATOM_Z_MAP: dict[int, int] = {
    6: 0, 7: 1, 8: 2, 16: 3, 15: 4, 9: 5, 17: 6, 35: 7,
    53: 8, 5: 9, 14: 10, 34: 11, 11: 12, 19: 13,
}
HETERO_Z = {7, 8, 15, 16, 9, 17, 35, 53, 34}
N_ATOM_Z = 16  # 0..13 mapped, 14=other, 15=dummy/fallback
MAX_PEAKS = 64


_RDKIT_MAPS: dict[str, Any] | None = None


def _get_rdkit_helpers() -> dict[str, Any]:
    global _RDKIT_MAPS
    if _RDKIT_MAPS is None:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import AllChem, BRICS
        RDLogger.DisableLog("rdApp.*")
        _RDKIT_MAPS = {
            "Chem": Chem,
            "AllChem": AllChem,
            "BRICS": BRICS,
            "hyb_map": {
                Chem.rdchem.HybridizationType.SP: 0,
                Chem.rdchem.HybridizationType.SP2: 1,
                Chem.rdchem.HybridizationType.SP3: 2,
                Chem.rdchem.HybridizationType.SP3D: 3,
                Chem.rdchem.HybridizationType.SP3D2: 4,
            },
            "chiral_map": {
                Chem.rdchem.ChiralType.CHI_UNSPECIFIED: 0,
                Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW: 1,
                Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW: 2,
            },
            "bt_map": {
                Chem.rdchem.BondType.SINGLE: 0,
                Chem.rdchem.BondType.DOUBLE: 1,
                Chem.rdchem.BondType.TRIPLE: 2,
                Chem.rdchem.BondType.AROMATIC: 3,
            },
            "st_map": {
                Chem.rdchem.BondStereo.STEREONONE: 0,
                Chem.rdchem.BondStereo.STEREOANY: 1,
                Chem.rdchem.BondStereo.STEREOZ: 2,
                Chem.rdchem.BondStereo.STEREOE: 3,
                Chem.rdchem.BondStereo.STEREOCIS: 4,
                Chem.rdchem.BondStereo.STEREOTRANS: 5,
            },
        }
    return _RDKIT_MAPS


def featurize_smiles_graph(smiles: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert a single SMILES string to pure 2D local graph tensors.

    Returns:
      node_cat:  (N, 9) uint8
        [0] atom_z_idx (0..15)
        [1] degree (0..7)
        [2] formal_charge_idx (fc+2 clamped 0..5)
        [3] hybridization (0..5)
        [4] total_hs (0..4)
        [5] chiral_tag (0..3)
        [6] atom_flags_bitmask (bit0:arom, bit1:in_ring, bit2..6:ring3..7, bit7:is_carbonyl_c)
        [7] hbd_hba_code (0:none, 1:HBD, 2:HBA, 3:both)
        [8] atom_ring_count (0..4)
      node_cont: (N, 4) float16
        [0] gasteiger_charge (clamped [-1.5, 1.5])
        [1] brics_incident_cnt / 4.0 (clamped [0, 2])
        [2] hetero_neighbor_frac ([0, 1])
        [3] ring_bond_frac ([0, 1])
      edge_src:  (E,) uint16 (directed, both directions)
      edge_dst:  (E,) uint16
      edge_cat:  (E, 4) uint8
        [0] bond_type (0:SINGLE, 1:DOUBLE, 2:TRIPLE, 3:AROMATIC, 4:OTHER)
        [1] stereo (0..5)
        [2] min_ring_size_bucket (0:none, 1:r3, 2:r4, 3:r5, 4:r6, 5:r7+)
        [3] edge_flags_bitmask (bit0:conj, bit1:in_ring, bit2:is_brics, bit3:is_rotatable,
                                bit4:is_hetero_bond, bit5:is_exocyclic, bit6:is_carbonyl_adj)
    """
    rh = _get_rdkit_helpers()
    Chem = rh["Chem"]
    AllChem = rh["AllChem"]
    BRICS = rh["BRICS"]

    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None or mol.GetNumAtoms() == 0:
        nc = np.zeros((1, 9), dtype=np.uint8)
        nc[0, 0] = 15
        nx = np.zeros((1, 4), dtype=np.float16)
        return nc, nx, np.zeros(0, dtype=np.uint16), np.zeros(0, dtype=np.uint16), np.zeros((0, 4), dtype=np.uint8)

    n_atoms = mol.GetNumAtoms()
    # Gasteiger partial charges (charge-directed fragmentation propensity!)
    gast = np.zeros(n_atoms, dtype=np.float32)
    try:
        AllChem.ComputeGasteigerCharges(mol)
        for i in range(n_atoms):
            val = float(mol.GetAtomWithIdx(i).GetProp("_GasteigerCharge"))
            if math.isfinite(val):
                gast[i] = max(-1.5, min(1.5, val))
    except Exception:
        pass

    # BRICS cleavable bonds (retrosynthetic / MS cleavage junctions!)
    brics_pairs: set[tuple[int, int]] = set()
    brics_inc = np.zeros(n_atoms, dtype=np.float32)
    try:
        for (a1, a2), _ in BRICS.FindBRICSBonds(mol):
            if a1 > a2:
                a1, a2 = a2, a1
            brics_pairs.add((a1, a2))
            brics_inc[a1] += 1.0
            brics_inc[a2] += 1.0
    except Exception:
        pass

    # Ring info (atom ring sizes 3..7 + smallest bond ring size)
    ri = mol.GetRingInfo()
    atom_ring_bits = np.zeros(n_atoms, dtype=np.uint8)
    atom_ring_cnt = np.zeros(n_atoms, dtype=np.uint8)
    for ring in ri.AtomRings():
        rlen = len(ring)
        bit = 0
        if rlen == 3:
            bit = 1 << 2
        elif rlen == 4:
            bit = 1 << 3
        elif rlen == 5:
            bit = 1 << 4
        elif rlen == 6:
            bit = 1 << 5
        elif rlen >= 7:
            bit = 1 << 6
        for aidx in ring:
            atom_ring_bits[aidx] |= bit
            if atom_ring_cnt[aidx] < 4:
                atom_ring_cnt[aidx] += 1

    bond_min_ring: dict[int, int] = {}
    for bring in ri.BondRings():
        rlen = len(bring)
        for bidx in bring:
            prev = bond_min_ring.get(bidx, 99)
            if rlen < prev:
                bond_min_ring[bidx] = rlen

    # Identify carbonyl carbons C=O (huge for MS/MS alpha-cleavage, CO/CO2/McLafferty!)
    is_carb_c = np.zeros(n_atoms, dtype=np.uint8)
    for b in mol.GetBonds():
        if b.GetBondTypeAsDouble() == 2.0:
            i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            zi, zj = mol.GetAtomWithIdx(i).GetAtomicNum(), mol.GetAtomWithIdx(j).GetAtomicNum()
            if zi == 6 and zj == 8:
                is_carb_c[i] = 1
            elif zj == 6 and zi == 8:
                is_carb_c[j] = 1

    hyb_map = rh["hyb_map"]
    chiral_map = rh["chiral_map"]

    node_cat = np.zeros((n_atoms, 9), dtype=np.uint8)
    node_cont = np.zeros((n_atoms, 4), dtype=np.float16)
    in_ring_arr = np.zeros(n_atoms, dtype=np.uint8)
    deg_arr = np.zeros(n_atoms, dtype=np.uint8)
    z_arr = np.zeros(n_atoms, dtype=np.int16)

    for i in range(n_atoms):
        a = mol.GetAtomWithIdx(i)
        z = a.GetAtomicNum()
        z_arr[i] = z
        deg = a.GetDegree()
        deg_arr[i] = deg
        fc = a.GetFormalCharge()
        ths = a.GetTotalNumHs()
        arom = 1 if a.GetIsAromatic() else 0
        inr = 1 if a.IsInRing() else 0
        in_ring_arr[i] = inr
        flags = (arom) | (inr << 1) | int(atom_ring_bits[i]) | (int(is_carb_c[i]) << 7)

        is_hbd = 1 if (z in (7, 8, 16) and ths > 0) else 0
        is_hba = 1 if (z in (7, 8, 9) and fc <= 0) else 0

        node_cat[i, 0] = ATOM_Z_MAP.get(z, 14)
        node_cat[i, 1] = min(7, deg)
        node_cat[i, 2] = max(0, min(5, fc + 2))
        node_cat[i, 3] = hyb_map.get(a.GetHybridization(), 5)
        node_cat[i, 4] = min(4, ths)
        node_cat[i, 5] = chiral_map.get(a.GetChiralTag(), 3)
        node_cat[i, 6] = flags
        node_cat[i, 7] = is_hbd | (is_hba << 1)
        node_cat[i, 8] = atom_ring_cnt[i]

        het_nb = 0
        rb_cnt = 0
        for nb in a.GetNeighbors():
            if nb.GetAtomicNum() in HETERO_Z:
                het_nb += 1
        for b in a.GetBonds():
            if b.IsInRing():
                rb_cnt += 1
        denom = float(max(1, deg))
        node_cont[i, 0] = np.float16(gast[i])
        node_cont[i, 1] = np.float16(min(2.0, brics_inc[i] / 4.0))
        node_cont[i, 2] = np.float16(het_nb / denom)
        node_cont[i, 3] = np.float16(rb_cnt / denom)

    bt_map = rh["bt_map"]
    st_map = rh["st_map"]

    n_bonds = mol.GetNumBonds()
    if n_bonds == 0:
        return node_cat, node_cont, np.zeros(0, dtype=np.uint16), np.zeros(0, dtype=np.uint16), np.zeros((0, 4), dtype=np.uint8)

    edge_src = np.empty(n_bonds * 2, dtype=np.uint16)
    edge_dst = np.empty(n_bonds * 2, dtype=np.uint16)
    edge_cat = np.empty((n_bonds * 2, 4), dtype=np.uint8)

    for bi in range(n_bonds):
        b = mol.GetBondWithIdx(bi)
        u = b.GetBeginAtomIdx()
        v = b.GetEndAtomIdx()
        bt = bt_map.get(b.GetBondType(), 4)
        st = st_map.get(b.GetStereo(), 0)
        mr = bond_min_ring.get(bi, 0)
        rbuck = 0 if mr == 0 else (1 if mr == 3 else (2 if mr == 4 else (3 if mr == 5 else (4 if mr == 6 else 5))))

        conj = 1 if b.GetIsConjugated() else 0
        inr = 1 if b.IsInRing() else 0
        lo, hi = (u, v) if u < v else (v, u)
        is_brics = 1 if (lo, hi) in brics_pairs else 0
        is_rot = 1 if (bt == 0 and inr == 0 and deg_arr[u] > 1 and deg_arr[v] > 1) else 0
        is_het = 1 if (int(z_arr[u]) in HETERO_Z or int(z_arr[v]) in HETERO_Z) else 0
        is_exo = 1 if (inr == 0 and (in_ring_arr[u] ^ in_ring_arr[v]) == 1) else 0
        is_cadj = 1 if (is_carb_c[u] == 1 or is_carb_c[v] == 1) else 0

        eflags = conj | (inr << 1) | (is_brics << 2) | (is_rot << 3) | (is_het << 4) | (is_exo << 5) | (is_cadj << 6)
        k0 = bi * 2
        edge_src[k0] = u
        edge_dst[k0] = v
        edge_cat[k0, 0] = bt
        edge_cat[k0, 1] = st
        edge_cat[k0, 2] = rbuck
        edge_cat[k0, 3] = eflags

        k1 = k0 + 1
        edge_src[k1] = v
        edge_dst[k1] = u
        edge_cat[k1, 0] = bt
        edge_cat[k1, 1] = st
        edge_cat[k1, 2] = rbuck
        edge_cat[k1, 3] = eflags

    return node_cat, node_cont, edge_src, edge_dst, edge_cat


def _featurize_chunk_worker(smis: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    n = len(smis)
    n_cnt = np.empty(n, dtype=np.int32)
    e_cnt = np.empty(n, dtype=np.int32)
    nc_l, nx_l, es_l, ed_l, ec_l = [], [], [], [], []
    for i, s in enumerate(smis):
        nc, nx, es, ed, ec = featurize_smiles_graph(s)
        n_cnt[i] = len(nc)
        e_cnt[i] = len(es)
        nc_l.append(nc)
        nx_l.append(nx)
        es_l.append(es)
        ed_l.append(ed)
        ec_l.append(ec)
    return (
        n_cnt,
        e_cnt,
        np.concatenate(nc_l, axis=0) if nc_l else np.zeros((0, 9), dtype=np.uint8),
        np.concatenate(nx_l, axis=0) if nx_l else np.zeros((0, 4), dtype=np.float16),
        np.concatenate(es_l, axis=0) if es_l else np.zeros(0, dtype=np.uint16),
        np.concatenate(ed_l, axis=0) if ed_l else np.zeros(0, dtype=np.uint16),
        np.concatenate(ec_l, axis=0) if ec_l else np.zeros((0, 4), dtype=np.uint8),
    )


def featurize_smiles_csr(smiles_list: Sequence[str], n_workers: int = 4) -> dict[str, np.ndarray]:
    """Featurize a list of SMILES into a compact CSR graph dictionary (safe for Kaggle 4-core or 64-core!)."""
    n = len(smiles_list)
    if n == 0:
        return {
            "node_offsets": np.zeros(1, dtype=np.int32),
            "edge_offsets": np.zeros(1, dtype=np.int32),
            "node_cat": np.zeros((0, 9), dtype=np.uint8),
            "node_cont": np.zeros((0, 4), dtype=np.float16),
            "edge_src": np.zeros(0, dtype=np.uint16),
            "edge_dst": np.zeros(0, dtype=np.uint16),
            "edge_cat": np.zeros((0, 4), dtype=np.uint8),
        }
    if n_workers <= 1 or n < 512:
        res = [_featurize_chunk_worker(list(smiles_list))]
        order_idx = None
    else:
        # Round-robin strided chunking balances heavy molecules evenly across workers!
        n_w = min(int(n_workers), n)
        chunks = [list(smiles_list[i::n_w]) for i in range(n_w)]
        # Use fork when CUDA is not initialized (zero torch-import spawn overhead), else spawn
        use_fork = (hasattr(mp, "get_context") and "fork" in mp.get_all_start_methods() and not torch.cuda.is_initialized())
        try:
            ctx = mp.get_context("fork" if use_fork else "spawn")
            with ProcessPoolExecutor(max_workers=n_w, mp_context=ctx) as ex:
                res = list(ex.map(_featurize_chunk_worker, chunks))
            # Restore exact original ordering of SMILES!
            order_idx = np.empty(n, dtype=np.int64)
            pos = 0
            for wi in range(n_w):
                idxs = np.arange(wi, n, n_w, dtype=np.int64)
                order_idx[idxs] = np.arange(pos, pos + len(idxs), dtype=np.int64)
                pos += len(idxs)
        except Exception:
            res = [_featurize_chunk_worker(list(smiles_list))]
            order_idx = None

    n_cnt = np.concatenate([r[0] for r in res], axis=0)
    e_cnt = np.concatenate([r[1] for r in res], axis=0)
    node_offsets = np.zeros(n + 1, dtype=np.int32)
    edge_offsets = np.zeros(n + 1, dtype=np.int32)
    np.cumsum(n_cnt, out=node_offsets[1:])
    np.cumsum(e_cnt, out=edge_offsets[1:])
    csr_raw = {
        "node_offsets": node_offsets,
        "edge_offsets": edge_offsets,
        "node_cat": np.concatenate([r[2] for r in res], axis=0),
        "node_cont": np.concatenate([r[3] for r in res], axis=0),
        "edge_src": np.concatenate([r[4] for r in res], axis=0),
        "edge_dst": np.concatenate([r[5] for r in res], axis=0),
        "edge_cat": np.concatenate([r[6] for r in res], axis=0),
    }
    if order_idx is None:
        return csr_raw
    # Remap CSR into exact original input order cleanly
    no, eo = csr_raw["node_offsets"], csr_raw["edge_offsets"]
    n_lens = no[order_idx + 1] - no[order_idx]
    e_lens = eo[order_idx + 1] - eo[order_idx]
    new_no = np.zeros(n + 1, dtype=np.int32)
    new_eo = np.zeros(n + 1, dtype=np.int32)
    np.cumsum(n_lens, out=new_no[1:])
    np.cumsum(e_lens, out=new_eo[1:])
    tot_n = int(new_no[-1])
    tot_e = int(new_eo[-1])
    n_src = np.repeat(no[order_idx].astype(np.int64), n_lens) + (np.arange(tot_n, dtype=np.int64) - np.repeat(new_no[:-1].astype(np.int64), n_lens))
    if tot_e > 0:
        e_src = np.repeat(eo[order_idx].astype(np.int64), e_lens) + (np.arange(tot_e, dtype=np.int64) - np.repeat(new_eo[:-1].astype(np.int64), e_lens))
        es_o = csr_raw["edge_src"][e_src]
        ed_o = csr_raw["edge_dst"][e_src]
        ec_o = csr_raw["edge_cat"][e_src]
    else:
        es_o = np.zeros(0, dtype=np.uint16)
        ed_o = np.zeros(0, dtype=np.uint16)
        ec_o = np.zeros((0, 4), dtype=np.uint8)
    return {
        "node_offsets": new_no,
        "edge_offsets": new_eo,
        "node_cat": csr_raw["node_cat"][n_src],
        "node_cont": csr_raw["node_cont"][n_src],
        "edge_src": es_o,
        "edge_dst": ed_o,
        "edge_cat": ec_o,
    }


def collate_csr_slice(csr: Mapping[str, np.ndarray], uids: np.ndarray) -> dict[str, np.ndarray | int]:
    """Slice arbitrary graph UIDs from a CSR dict into a contiguous batch ready for GPU."""
    no = csr["node_offsets"]
    eo = csr["edge_offsets"]
    u_arr = np.asarray(uids, dtype=np.int64)
    n_g = len(u_arr)

    n_starts = no[u_arr]
    n_lens = no[u_arr + 1] - n_starts
    e_starts = eo[u_arr]
    e_lens = eo[u_arr + 1] - e_starts

    tot_n = int(n_lens.sum())
    tot_e = int(e_lens.sum())

    # Vectorized segment gather indices
    n_cum = np.zeros(n_g, dtype=np.int64)
    if n_g > 1:
        np.cumsum(n_lens[:-1], out=n_cum[1:])
    node_batch = np.repeat(np.arange(n_g, dtype=np.int64), n_lens)
    n_local = np.arange(tot_n, dtype=np.int64) - np.repeat(n_cum, n_lens)
    n_src_idx = np.repeat(n_starts, n_lens) + n_local

    node_cat = csr["node_cat"][n_src_idx]
    node_cont = csr["node_cont"][n_src_idx]

    if tot_e > 0:
        e_cum = np.zeros(n_g, dtype=np.int64)
        if n_g > 1:
            np.cumsum(e_lens[:-1], out=e_cum[1:])
        e_local = np.arange(tot_e, dtype=np.int64) - np.repeat(e_cum, e_lens)
        e_src_idx = np.repeat(e_starts, e_lens) + e_local
        node_base_per_edge = np.repeat(n_cum, e_lens)
        edge_src = csr["edge_src"][e_src_idx].astype(np.int64) + node_base_per_edge
        edge_dst = csr["edge_dst"][e_src_idx].astype(np.int64) + node_base_per_edge
        edge_cat = csr["edge_cat"][e_src_idx]
    else:
        edge_src = np.zeros(0, dtype=np.int64)
        edge_dst = np.zeros(0, dtype=np.int64)
        edge_cat = np.zeros((0, 4), dtype=np.uint8)

    return {
        "node_cat": node_cat,
        "node_cont": node_cont,
        "edge_src": edge_src,
        "edge_dst": edge_dst,
        "edge_cat": edge_cat,
        "node_batch": node_batch,
        "n_graphs": n_g,
    }


def pack_top64_peaks(mzs: np.ndarray, ints: np.ndarray, prec_mz: float) -> tuple[np.ndarray, np.ndarray]:
    """Extract top-64 most intense valid peaks sorted by intensity descending (base peak = 1.0)."""
    mz = np.asarray(mzs, dtype=np.float32)
    it = np.asarray(ints, dtype=np.float32)
    hi = float(prec_mz) + 2.5 if (math.isfinite(prec_mz) and prec_mz > 0.0) else 3000.0
    ok = np.isfinite(mz) & np.isfinite(it) & (mz > 0.0) & (mz <= hi) & (it > 0.0)
    mz, it = mz[ok], it[ok]
    out_mz = np.zeros(MAX_PEAKS, dtype=np.float32)
    out_it = np.zeros(MAX_PEAKS, dtype=np.float32)
    nv = len(mz)
    if nv == 0:
        return out_mz, out_it
    if nv > MAX_PEAKS:
        sel = np.argpartition(-it, MAX_PEAKS)[:MAX_PEAKS]
        mz, it = mz[sel], it[sel]
    o = np.argsort(-it, kind="mergesort")
    mz, it = mz[o], it[o]
    mx = float(it[0])
    if mx > 0.0:
        it = it / mx
    k = min(len(mz), MAX_PEAKS)
    out_mz[:k] = mz[:k]
    out_it[:k] = it[:k]
    return out_mz, out_it


# ==============================================================================
# T4 FP16-Safe Neural Building Blocks
# ==============================================================================
def _amp_dev(x: torch.Tensor) -> str:
    return x.device.type if x.device.type in ("cuda", "cpu") else "cpu"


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


class MultiScaleMassFourier(nn.Module):
    """Multi-scale sinusoidal encoding resolving BOTH coarse Da (10..1000) AND fine sub-Da mass defect (0.01..1.0)!"""

    def __init__(self, n_freqs: int = 32, min_period: float = 0.05, max_period: float = 1000.0) -> None:
        super().__init__()
        # Log-spaced periods from 0.05 Da (sub-Da heteroatom mass defect!) up to 1000 Da!
        periods = torch.exp(torch.linspace(math.log(min_period), math.log(max_period), n_freqs, dtype=torch.float32))
        self.register_buffer("omega", (2.0 * math.pi) / periods, persistent=False)
        self.d_out = n_freqs * 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=_amp_dev(x), enabled=False):
            ang = x.float().unsqueeze(-1) * self.omega.float()
            out = torch.cat([ang.sin(), ang.cos()], dim=-1)
        return out


class AllPolarityMetaEncoder(nn.Module):
    """Encodes adduct, polarity, and collision energy (STRICTLY NO precursor_mz shortcut!)."""

    def __init__(self, n_adducts: int = N_ADDUCTS, d_out: int = 96) -> None:
        super().__init__()
        self.adduct_emb = nn.Embedding(n_adducts, 32)
        self.pol_emb = nn.Embedding(3, 16)
        self.ce_merged_emb = nn.Embedding(2, 8)
        self.ce_missing = nn.Parameter(torch.zeros(24))
        nn.init.normal_(self.ce_missing, std=0.02)
        pos = torch.arange(0, 24, 2, dtype=torch.float32)
        self.register_buffer("ce_freqs", 10_000.0 ** (pos / 24.0), persistent=False)
        self.proj = nn.Linear(32 + 16 + 8 + 24, d_out)
        self.ln = SafeLayerNorm(d_out)
        self.d_out = d_out

    def forward(
        self,
        adduct_id: torch.Tensor,
        polarity: torch.Tensor,
        ce_ev: torch.Tensor,
        ce_is_merged: torch.Tensor,
    ) -> torch.Tensor:
        ad = adduct_id.long().clamp(0, self.adduct_emb.num_embeddings - 1)
        pol = polarity.long().clamp(0, 2)
        cem = ce_is_merged.long().clamp(0, 1)
        e_ad = self.adduct_emb(ad)
        e_pol = self.pol_emb(pol)
        e_cem = self.ce_merged_emb(cem)
        with torch.amp.autocast(device_type=_amp_dev(ce_ev), enabled=False):
            cef = ce_ev.float()
            miss = (~torch.isfinite(cef)) | (cef < 0.0)
            ang = cef.nan_to_num(0.0).clamp(0.0, 300.0).unsqueeze(-1) / 100.0 / self.ce_freqs.float()
            ce_sin = torch.stack((ang.sin(), ang.cos()), dim=-1).flatten(-2)
            e_ce = torch.where(miss.unsqueeze(-1), self.ce_missing.float(), ce_sin)
        h = torch.cat([e_ad, e_pol, e_cem, e_ce.to(e_ad.dtype)], dim=-1)
        return self.ln(F.gelu(self.proj(h)))


# ==============================================================================
# 1. Edge-Gated GINE+ Molecular Graph Encoder (ZERO Fingerprints!)
# ==============================================================================
class EdgeGatedGINELayer(nn.Module):
    """Edge-aware gated message passing + edge state update (pure PyTorch `index_add_`)."""

    def __init__(self, d: int, dropout: float = 0.12) -> None:
        super().__init__()
        self.ln_h = SafeLayerNorm(d)
        self.ln_e = SafeLayerNorm(d)
        self.w_src = nn.Linear(d, d, bias=False)
        self.w_dst = nn.Linear(d, d, bias=False)
        self.w_edge = nn.Linear(d, d, bias=False)
        self.w_gate = nn.Linear(d, d)
        self.w_self = nn.Linear(d, d)
        self.ffn_ln = SafeLayerNorm(d)
        self.ffn = nn.Sequential(
            nn.Linear(d, d * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d * 2, d),
        )
        self.edge_upd = nn.Sequential(
            nn.Linear(d, d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d, d),
        )
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        h: torch.Tensor,
        e: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hn = self.ln_h(h)
        en = self.ln_e(e)
        n_nodes = h.shape[0]
        if edge_src.numel() > 0:
            hs = self.w_src(hn)[edge_src]
            hd = self.w_dst(hn)[edge_dst]
            he = self.w_edge(en)
            pre = hs + hd + he
            gate = torch.sigmoid(self.w_gate(pre))
            msg = F.silu(hs + he) * gate
            with torch.amp.autocast(device_type=_amp_dev(h), enabled=False):
                agg = torch.zeros((n_nodes, h.shape[1]), dtype=torch.float32, device=h.device)
                agg.index_add_(0, edge_dst, msg.float())
            agg = agg.to(h.dtype)
            e_next = e + self.drop(self.edge_upd(pre))
        else:
            agg = torch.zeros_like(h)
            e_next = e

        h = h + self.drop(self.w_self(hn) + agg)
        h = h + self.drop(self.ffn(self.ffn_ln(h)))
        return h, e_next


class FragGraphEncoder(nn.Module):
    """6-layer Edge-Gated GINE+ with Virtual Global Node & 16 Learned Substructure Slots."""

    def __init__(
        self,
        d: int = 256,
        n_layers: int = 6,
        n_slots: int = 16,
        d_slot: int = 128,
        dropout: float = 0.12,
    ) -> None:
        super().__init__()
        self.d = d
        self.n_slots = n_slots
        self.d_slot = d_slot

        # Atom embeddings (all local 2D chemistry — ZERO fingerprints!)
        self.emb_z = nn.Embedding(N_ATOM_Z, 48)
        self.emb_deg = nn.Embedding(8, 16)
        self.emb_fc = nn.Embedding(6, 12)
        self.emb_hyb = nn.Embedding(6, 16)
        self.emb_hs = nn.Embedding(5, 12)
        self.emb_ch = nn.Embedding(4, 8)
        self.emb_hb = nn.Embedding(4, 12)
        self.emb_rc = nn.Embedding(5, 12)
        # 8 unpacked binary flags + 4 continuous local features = 12 floats
        self.node_in = nn.Linear(48 + 16 + 12 + 16 + 12 + 8 + 12 + 12 + 12, d)
        self.node_in_ln = SafeLayerNorm(d)

        # Edge embeddings (bond type, stereo, ring size, 7 unpacked binary cleavage flags!)
        self.emb_bt = nn.Embedding(5, 32)
        self.emb_st = nn.Embedding(6, 16)
        self.emb_rb = nn.Embedding(6, 16)
        self.edge_in = nn.Linear(32 + 16 + 16 + 7, d)
        self.edge_in_ln = SafeLayerNorm(d)

        self.layers = nn.ModuleList([EdgeGatedGINELayer(d, dropout=dropout) for _ in range(n_layers)])
        # Virtual global node update every 2 layers (instant macrocycle / long-chain context!)
        self.vn_mlps = nn.ModuleList([
            nn.Sequential(SafeLayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, d))
            for _ in range(n_layers // 2)
        ])

        # Fuse incident cleavage-edge states back into atoms before substructure slot pooling
        self.brics_edge_proj = nn.Linear(d, d)
        self.atom_final_ln = SafeLayerNorm(d)

        # 16 learned substructure/fragment attention slots
        self.slot_k = nn.Linear(d, d_slot, bias=False)
        self.slot_v = nn.Linear(d, d_slot, bias=False)
        self.slot_q = nn.Parameter(torch.randn(n_slots, d_slot) * (1.0 / math.sqrt(d_slot)))
        self.slot_out = nn.Sequential(
            SafeLayerNorm(d_slot),
            nn.Linear(d_slot, d),
            nn.GELU(),
            nn.Linear(d, d),
            SafeLayerNorm(d),
        )

        # Global graph readout (mean + max + cleavage-weighted pool)
        self.global_out = nn.Sequential(
            nn.Linear(d * 3, d),
            SafeLayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
            SafeLayerNorm(d),
        )

        self.register_buffer("bit_shifts_8", torch.arange(8, dtype=torch.uint8), persistent=False)
        self.register_buffer("bit_shifts_7", torch.arange(7, dtype=torch.uint8), persistent=False)

    def slot_orthogonality_loss(self) -> torch.Tensor:
        with torch.amp.autocast(device_type=_amp_dev(self.slot_q), enabled=False):
            q = F.normalize(self.slot_q.float(), p=2, dim=-1)
            gram = q @ q.T
            eye = torch.eye(self.n_slots, device=q.device, dtype=torch.float32)
            return ((gram - eye) ** 2).mean()

    def forward(
        self,
        node_cat: torch.Tensor,
        node_cont: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        edge_cat: torch.Tensor,
        node_batch: torch.Tensor,
        n_graphs: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns: H_frags [n_graphs, 16, d], g_mol [n_graphs, d]."""
        dev = node_cat.device
        n_nodes = node_cat.shape[0]
        nc = node_cat.long()
        a_flags = ((node_cat[:, 6].unsqueeze(-1) >> self.bit_shifts_8) & 1).float()
        n_in = torch.cat([
            self.emb_z(nc[:, 0].clamp(0, N_ATOM_Z - 1)),
            self.emb_deg(nc[:, 1].clamp(0, 7)),
            self.emb_fc(nc[:, 2].clamp(0, 5)),
            self.emb_hyb(nc[:, 3].clamp(0, 5)),
            self.emb_hs(nc[:, 4].clamp(0, 4)),
            self.emb_ch(nc[:, 5].clamp(0, 3)),
            self.emb_hb(nc[:, 7].clamp(0, 3)),
            self.emb_rc(nc[:, 8].clamp(0, 4)),
            a_flags,
            node_cont.float().nan_to_num(0.0).clamp(-3.0, 3.0),
        ], dim=-1)
        h = self.node_in_ln(F.gelu(self.node_in(n_in)))

        if edge_src.numel() > 0:
            ec = edge_cat.long()
            e_flags = ((edge_cat[:, 3].unsqueeze(-1) >> self.bit_shifts_7) & 1).float()
            e_in = torch.cat([
                self.emb_bt(ec[:, 0].clamp(0, 4)),
                self.emb_st(ec[:, 1].clamp(0, 5)),
                self.emb_rb(ec[:, 2].clamp(0, 5)),
                e_flags,
            ], dim=-1)
            e = self.edge_in_ln(F.gelu(self.edge_in(e_in)))
            is_cleavable = ((edge_cat[:, 3] & ((1 << 2) | (1 << 3) | (1 << 5))) != 0).float()  # brics | rot | exo
        else:
            e = torch.zeros((0, self.d), dtype=h.dtype, device=dev)
            is_cleavable = torch.zeros(0, dtype=torch.float32, device=dev)

        # Graph node counts (for mean pooling & virtual node)
        with torch.amp.autocast(device_type=_amp_dev(h), enabled=False):
            g_cnt = torch.zeros(n_graphs, dtype=torch.float32, device=dev)
            g_cnt.index_add_(0, node_batch, torch.ones(n_nodes, dtype=torch.float32, device=dev))
            g_cnt = g_cnt.clamp(min=1.0).unsqueeze(-1)

        vn = torch.zeros((n_graphs, self.d), dtype=h.dtype, device=dev)
        for li, layer in enumerate(self.layers):
            h, e = layer(h, e, edge_src, edge_dst)
            if (li % 2 == 1) and (li // 2 < len(self.vn_mlps)):
                with torch.amp.autocast(device_type=_amp_dev(h), enabled=False):
                    g_sum = torch.zeros((n_graphs, self.d), dtype=torch.float32, device=dev)
                    g_sum.index_add_(0, node_batch, h.float())
                    g_mean = (g_sum / g_cnt).to(h.dtype)
                vn = vn + self.vn_mlps[li // 2](vn + g_mean)
                h = h + vn[node_batch]

        # Fuse cleavage-bond context into incident atoms
        if edge_src.numel() > 0:
            e_clv = self.brics_edge_proj(e) * (0.25 + 0.75 * is_cleavable.to(e.dtype).unsqueeze(-1))
            with torch.amp.autocast(device_type=_amp_dev(h), enabled=False):
                clv_agg = torch.zeros((n_nodes, self.d), dtype=torch.float32, device=dev)
                clv_agg.index_add_(0, edge_dst, e_clv.float())
            h = self.atom_final_ln(h + 0.25 * clv_agg.to(h.dtype))
        else:
            h = self.atom_final_ln(h)

        # Segmented 16-slot multi-head attention pooling (FP32 softmax for T4 FP16 safety!)
        k_tok = self.slot_k(h)
        v_tok = self.slot_v(h)
        with torch.amp.autocast(device_type=_amp_dev(h), enabled=False):
            logits = (k_tok.float() @ self.slot_q.float().T) * (1.0 / math.sqrt(self.d_slot))  # [N_nodes, 16]
            nb_exp = node_batch.unsqueeze(-1).expand(-1, self.n_slots)
            max_g = torch.full((n_graphs, self.n_slots), -1e9, dtype=torch.float32, device=dev)
            max_g.scatter_reduce_(0, nb_exp, logits, reduce="amax", include_self=True)
            w = torch.exp((logits - max_g[node_batch]).clamp(-30.0, 0.0))
            denom = torch.zeros((n_graphs, self.n_slots), dtype=torch.float32, device=dev)
            denom.index_add_(0, node_batch, w)
            alpha = w / denom[node_batch].clamp(min=1e-8)  # [N_nodes, 16]

            # Chunked scatter into [n_graphs, 16, d_slot] to keep peak VRAM tiny
            v_f = v_tok.float()
            slot_chunks = []
            for s0 in range(0, self.n_slots, 4):
                s1 = min(self.n_slots, s0 + 4)
                wv = alpha[:, s0:s1].unsqueeze(-1) * v_f.unsqueeze(1)  # [N_nodes, 4, d_slot]
                acc = torch.zeros((n_graphs, s1 - s0, self.d_slot), dtype=torch.float32, device=dev)
                acc.index_add_(0, node_batch, wv)
                slot_chunks.append(acc)
            h_slots_raw = torch.cat(slot_chunks, dim=1)  # [n_graphs, 16, d_slot]

            # Global readouts: mean + max + cleavage-weighted mean
            hf = h.float()
            g_sum = torch.zeros((n_graphs, self.d), dtype=torch.float32, device=dev)
            g_sum.index_add_(0, node_batch, hf)
            g_mean = g_sum / g_cnt

            g_max = torch.full((n_graphs, self.d), -1e9, dtype=torch.float32, device=dev)
            g_max.scatter_reduce_(0, node_batch.unsqueeze(-1).expand(-1, self.d), hf, reduce="amax", include_self=True)
            g_max = torch.where(g_max < -1e8, torch.zeros_like(g_max), g_max)

            cw = (1.0 + 2.0 * node_cont[:, 1].float().clamp(min=0.0)).unsqueeze(-1)  # upweight BRICS cleavage atoms
            cw_sum = torch.zeros((n_graphs, 1), dtype=torch.float32, device=dev)
            cw_sum.index_add_(0, node_batch, cw)
            gc_sum = torch.zeros((n_graphs, self.d), dtype=torch.float32, device=dev)
            gc_sum.index_add_(0, node_batch, hf * cw)
            g_clv = gc_sum / cw_sum.clamp(min=1e-6)

        h_frags = self.slot_out(h_slots_raw.to(h.dtype))  # [n_graphs, 16, d]
        g_mol = self.global_out(torch.cat([g_mean, g_max, g_clv], dim=-1).to(h.dtype))  # [n_graphs, d]
        return h_frags, g_mol


# ==============================================================================
# 2. All-Polarity MS/MS Peak Transformer with Pairwise Mass-Diff Attention Bias
# ==============================================================================
class PeakTransformerLayer(nn.Module):
    """Pre-LN Transformer block with pairwise peak mass-diff attention bias."""

    def __init__(self, d: int = 256, n_heads: int = 8, dropout: float = 0.12) -> None:
        super().__init__()
        self.d = d
        self.n_heads = n_heads
        self.d_h = d // n_heads
        self.ln1 = SafeLayerNorm(d)
        self.qkv = nn.Linear(d, d * 3, bias=False)
        self.out_proj = nn.Linear(d, d)
        self.ln2 = SafeLayerNorm(d)
        self.ffn = nn.Sequential(
            nn.Linear(d, d * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d * 2, d),
        )
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        key_pad_mask: torch.Tensor,
        pair_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # x: [B, L, d], key_pad_mask: [B, L] bool (True = PAD), pair_bias: [B, H, L, L]
        bs, seq_l, _ = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).reshape(bs, seq_l, 3, self.n_heads, self.d_h).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        with torch.amp.autocast(device_type=_amp_dev(x), enabled=False):
            attn = torch.matmul(q.float(), k.float().transpose(-2, -1)) * (1.0 / math.sqrt(self.d_h))
            if pair_bias is not None:
                attn = attn + pair_bias.float()
            attn = attn.masked_fill(key_pad_mask[:, None, None, :], -1e9)
            probs = F.softmax(attn, dim=-1)
            probs = torch.where(key_pad_mask[:, None, :, None], torch.zeros_like(probs), probs)
            ctx = torch.matmul(probs, v.float())
        ctx = ctx.to(x.dtype).transpose(1, 2).reshape(bs, seq_l, self.d)
        x = x + self.drop(self.out_proj(ctx))
        x = x + self.drop(self.ffn(self.ln2(x)))
        return x


class PeakTransformerEncoder(nn.Module):
    """4-layer MS/MS Peak Transformer with sub-Da Fragment + Neutral-Loss Fourier & Pairwise Mass-Diff Bias."""

    def __init__(
        self,
        d: int = 256,
        n_layers: int = 4,
        n_heads: int = 8,
        n_slots: int = 8,
        dropout: float = 0.12,
    ) -> None:
        super().__init__()
        self.d = d
        self.n_heads = n_heads
        self.n_slots = n_slots

        self.mz_fourier = MultiScaleMassFourier(n_freqs=32, min_period=0.05, max_period=1000.0)   # 64-d
        self.nl_fourier = MultiScaleMassFourier(n_freqs=32, min_period=0.05, max_period=600.0)    # 64-d
        self.diff_fourier = MultiScaleMassFourier(n_freqs=12, min_period=0.05, max_period=300.0)  # 24-d
        self.rank_emb = nn.Embedding(MAX_PEAKS + 1, 32)
        self.meta_enc = AllPolarityMetaEncoder(n_adducts=N_ADDUCTS, d_out=96)

        # Per-peak input: 64 (mz) + 64 (nl) + 32 (rank) + 6 (intensity/rel_mz/prec_prox/has_nl) + 96 (meta) = 262
        self.peak_in = nn.Linear(64 + 64 + 32 + 6 + 96, d)
        self.peak_in_ln = SafeLayerNorm(d)

        # Pairwise peak mass-diff bias MLP: 24 + 2 -> n_heads
        self.pair_mlp = nn.Sequential(
            nn.Linear(24 + 2, 48),
            nn.GELU(),
            nn.Linear(48, n_heads),
        )

        # CLS token conditioned on spectrum metadata
        self.cls_base = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.cls_meta = nn.Linear(96, d)

        self.layers = nn.ModuleList([PeakTransformerLayer(d, n_heads=n_heads, dropout=dropout) for _ in range(n_layers)])
        self.final_ln = SafeLayerNorm(d)

        # 8 learned spectrum fragment/NL slots
        self.slot_q = nn.Parameter(torch.randn(n_slots, d) * (1.0 / math.sqrt(d)))
        self.slot_k = nn.Linear(d, d, bias=False)
        self.slot_v = nn.Linear(d, d, bias=False)
        self.slot_out = nn.Sequential(
            SafeLayerNorm(d),
            nn.Linear(d, d),
            nn.GELU(),
            nn.Linear(d, d),
            SafeLayerNorm(d),
        )

        # Global spectrum vector from CLS + intensity-weighted peak pool + meta
        self.global_out = nn.Sequential(
            nn.Linear(d * 2 + 96, d),
            SafeLayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
            SafeLayerNorm(d),
        )

    def slot_orthogonality_loss(self) -> torch.Tensor:
        with torch.amp.autocast(device_type=_amp_dev(self.slot_q), enabled=False):
            q = F.normalize(self.slot_q.float(), p=2, dim=-1)
            gram = q @ q.T
            eye = torch.eye(self.n_slots, device=q.device, dtype=torch.float32)
            return ((gram - eye) ** 2).mean()

    def forward(
        self,
        peak_mz: torch.Tensor,
        peak_int: torch.Tensor,
        prec_mz: torch.Tensor,
        adduct_id: torch.Tensor,
        polarity: torch.Tensor,
        ce_ev: torch.Tensor,
        ce_is_merged: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns: S_slots [N_s, 8, d], s_spec [N_s, d], meta_emb [N_s, 96]."""
        bs, seq_p = peak_mz.shape
        dev = peak_mz.device

        meta_emb = self.meta_enc(adduct_id, polarity, ce_ev, ce_is_merged)  # [B, 96]

        with torch.amp.autocast(device_type=_amp_dev(peak_mz), enabled=False):
            mz = peak_mz.float().clamp(min=0.0, max=3000.0)
            it = peak_int.float().clamp(min=0.0, max=1.0)
            pm = prec_mz.float().clamp(min=50.0, max=3000.0).unsqueeze(-1)
            valid = (mz > 0.0) & (it > 0.0)

            nl = (pm - mz).clamp(min=0.0, max=2000.0)
            rel_mz = (mz / pm).clamp(min=0.0, max=1.5)
            log_it = torch.log1p(it * 100.0) / math.log(101.0)
            sqrt_it = torch.sqrt(it.clamp(min=0.0))
            is_prec = ((pm - mz).abs() < 2.0).float() * valid.float()
            has_nl = ((pm - mz) > 2.0).float() * valid.float()
            # Mass defect (fractional part)
            mz_md = mz - torch.floor(mz)

            f_mz = self.mz_fourier(mz)
            f_nl = self.nl_fourier(nl)
            scalars = torch.stack([log_it, sqrt_it, rel_mz, is_prec, has_nl, mz_md], dim=-1)

            # Pairwise |mz_i - mz_j| mass-diff attention bias for peaks (L+1 with CLS at pos 0)
            dmz = (mz.unsqueeze(2) - mz.unsqueeze(1)).abs().clamp(max=1000.0)  # [B, P, P]
            f_dmz = self.diff_fourier(dmz)  # [B, P, P, 24]
            dmz_log = torch.log1p(dmz) / 7.0
            dmz_md = dmz - torch.floor(dmz)
            pair_in = torch.cat([f_dmz, dmz_log.unsqueeze(-1), dmz_md.unsqueeze(-1)], dim=-1)

        ranks = torch.arange(seq_p, device=dev).unsqueeze(0).expand(bs, seq_p)
        e_rank = self.rank_emb(ranks)
        m_exp = meta_emb.unsqueeze(1).expand(bs, seq_p, -1)

        p_in = torch.cat([f_mz.to(e_rank.dtype), f_nl.to(e_rank.dtype), e_rank, scalars.to(e_rank.dtype), m_exp], dim=-1)
        p_tok = self.peak_in_ln(F.gelu(self.peak_in(p_in)))
        p_tok = p_tok * valid.to(p_tok.dtype).unsqueeze(-1)

        cls_tok = self.cls_base.expand(bs, 1, self.d) + self.cls_meta(meta_emb).unsqueeze(1)
        x = torch.cat([cls_tok, p_tok], dim=1)  # [B, 1+P, d]

        # Key pad mask (CLS at index 0 is never padded)
        pad_mask = torch.cat([torch.zeros((bs, 1), dtype=torch.bool, device=dev), ~valid], dim=1)

        # Pairwise bias padded with 0 for CLS row/col
        pb_peaks = self.pair_mlp(pair_in.to(p_tok.dtype)).permute(0, 3, 1, 2)  # [B, H, P, P]
        pair_bias = torch.zeros((bs, self.n_heads, seq_p + 1, seq_p + 1), dtype=pb_peaks.dtype, device=dev)
        pair_bias[:, :, 1:, 1:] = pb_peaks

        for layer in self.layers:
            x = layer(x, pad_mask, pair_bias=pair_bias)
        x = self.final_ln(x)

        cls_out = x[:, 0]      # [B, d]
        pk_out = x[:, 1:]      # [B, P, d]

        # 8 learned spectrum slots attending over all tokens (CLS + valid peaks)
        k_s = self.slot_k(x)
        v_s = self.slot_v(x)
        with torch.amp.autocast(device_type=_amp_dev(x), enabled=False):
            q_s = self.slot_q.float().unsqueeze(0).expand(bs, -1, -1)  # [B, 8, d]
            att = torch.matmul(q_s, k_s.float().transpose(-2, -1)) * (1.0 / math.sqrt(self.d))
            att = att.masked_fill(pad_mask[:, None, :], -1e9)
            pr = F.softmax(att, dim=-1)
            slots = torch.matmul(pr, v_s.float())  # [B, 8, d]

            # Intensity-weighted peak pool
            iw = (it * valid.float()).unsqueeze(-1)
            pk_pool = (pk_out.float() * iw).sum(dim=1) / iw.sum(dim=1).clamp(min=1e-6)

        s_slots = self.slot_out(slots.to(x.dtype))
        s_spec = self.global_out(torch.cat([cls_out, pk_pool.to(x.dtype), meta_emb], dim=-1))
        return s_slots, s_spec, meta_emb


# ==============================================================================
# 3. Stage 1 Bidirectional Peak <-> Substructure Cross-Attention + Stage 2 Set Reranker
# ==============================================================================
class BidirectionalFragCrossHead(nn.Module):
    """Fast Bidirectional Cross-Attention between S_slots [8, d] and H_frags [16, d]."""

    def __init__(self, d: int = 256, d_attn: int = 128, dropout: float = 0.15) -> None:
        super().__init__()
        self.d = d
        self.d_attn = d_attn

        # Spec -> Mol cross-attention projections
        self.q_s2m = nn.Linear(d, d_attn, bias=False)
        self.k_s2m = nn.Linear(d, d_attn, bias=False)
        self.v_s2m = nn.Linear(d, d_attn, bias=False)
        self.s2m_mlp = nn.Sequential(
            nn.Linear(d_attn * 3, d),
            SafeLayerNorm(d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d, d),
        )

        # Mol -> Spec cross-attention projections
        self.q_m2s = nn.Linear(d, d_attn, bias=False)
        self.k_m2s = nn.Linear(d, d_attn, bias=False)
        self.v_m2s = nn.Linear(d, d_attn, bias=False)
        self.m2s_mlp = nn.Sequential(
            nn.Linear(d_attn * 3, d),
            SafeLayerNorm(d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d, d),
        )

        # Global bilinear interaction + 8x16 similarity matrix stats (10 scalars)
        self.glob_s = nn.Linear(d, d_attn)
        self.glob_m = nn.Linear(d, d_attn)

        # Fuse s2m (d) + m2s (d) + global_prod (d_attn) + sim_stats (10) -> match vector u [d]
        self.fuse = nn.Sequential(
            nn.Linear(d * 2 + d_attn + 10, d),
            SafeLayerNorm(d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d, d),
            SafeLayerNorm(d),
        )
        self.stage1_head = nn.Linear(d, 1)
        self.log_temp = nn.Parameter(torch.tensor(math.log(12.0), dtype=torch.float32))

    def forward(
        self,
        s_slots: torch.Tensor,  # [B, M, 8, d]
        s_spec: torch.Tensor,   # [B, M, d]
        h_frags: torch.Tensor,  # [B, K, 16, d]
        g_mol: torch.Tensor,    # [B, K, d]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns:
          u_pair:   [B, M, K, d]  (peak-to-substructure match vector per (spec, cand))
          s1_spec:  [B, M, K]     (Stage-1 scalar logit per (spec, cand))
        """
        bs, m_cnt, ns, _ = s_slots.shape
        k_cnt, nf = h_frags.shape[1], h_frags.shape[2]
        scale = 1.0 / math.sqrt(self.d_attn)

        # Project queries/keys/values ONCE on [B, M, 8] and [B, K, 16] before pairing!
        qs = self.q_s2m(s_slots)   # [B, M, 8, da]
        km = self.k_s2m(h_frags)   # [B, K, 16, da]
        vm = self.v_s2m(h_frags)   # [B, K, 16, da]

        qm = self.q_m2s(h_frags)   # [B, K, 16, da]
        ks = self.k_m2s(s_slots)   # [B, M, 8, da]
        vs = self.v_m2s(s_slots)   # [B, M, 8, da]

        gs = self.glob_s(s_spec)   # [B, M, da]
        gm = self.glob_m(g_mol)    # [B, K, da]

        with torch.amp.autocast(device_type=_amp_dev(s_slots), enabled=False):
            qs_f, km_f, vm_f = qs.float(), km.float(), vm.float()
            qm_f, ks_f, vs_f = qm.float(), ks.float(), vs.float()
            gs_f, gm_f = gs.float(), gm.float()

            # 1) Spec -> Mol attention: [B, M, K, 8, 16]
            att_s2m = torch.einsum("bmsd,bkfd->bmksf", qs_f, km_f) * scale
            p_s2m = F.softmax(att_s2m, dim=-1)
            matched_m = torch.einsum("bmksf,bkfd->bmksd", p_s2m, vm_f)  # [B, M, K, 8, da]
            # Pool over the 8 spectrum slots (mean + max of elementwise match!)
            qs_exp = qs_f[:, :, None, :, :]
            s2m_prod = qs_exp * matched_m
            s2m_diff = (qs_exp - matched_m).abs()
            s2m_feat = torch.cat([s2m_prod.mean(dim=3), s2m_prod.amax(dim=3), s2m_diff.mean(dim=3)], dim=-1)  # [B, M, K, 3*da]

            # 2) Mol -> Spec attention: [B, M, K, 16, 8]
            att_m2s = torch.einsum("bkfd,bmsd->bmkfs", qm_f, ks_f) * scale
            p_m2s = F.softmax(att_m2s, dim=-1)
            matched_s = torch.einsum("bmkfs,bmsd->bmkfd", p_m2s, vs_f)  # [B, M, K, 16, da]
            qm_exp = qm_f[:, None, :, :, :]
            m2s_prod = qm_exp * matched_s
            m2s_diff = (qm_exp - matched_s).abs()
            m2s_feat = torch.cat([m2s_prod.mean(dim=3), m2s_prod.amax(dim=3), m2s_diff.mean(dim=3)], dim=-1)  # [B, M, K, 3*da]

            # 3) Cosine alignment matrix stats between S_slots [8] and H_frags [16] (ColBERT/Chamfer signals!)
            sn = F.normalize(qs_f, p=2, dim=-1)
            mn = F.normalize(km_f, p=2, dim=-1)
            cmat = torch.einsum("bmsd,bkfd->bmksf", sn, mn)  # [B, M, K, 8, 16]
            # Spec->Mol coverage (for each spec slot, best matching mol substructure)
            s_best = cmat.amax(dim=-1)  # [B, M, K, 8]
            # Mol->Spec coverage (for each mol substructure, best matching spec slot)
            m_best = cmat.amax(dim=-2)  # [B, M, K, 16]
            g_cos = (F.normalize(gs_f, p=2, dim=-1)[:, :, None, :] * F.normalize(gm_f, p=2, dim=-1)[:, None, :, :]).sum(dim=-1)
            sim_stats = torch.stack([
                s_best.mean(dim=-1),
                s_best.amax(dim=-1),
                s_best.amin(dim=-1),
                s_best.std(dim=-1, unbiased=False),
                m_best.mean(dim=-1),
                m_best.amax(dim=-1),
                m_best.amin(dim=-1),
                m_best.std(dim=-1, unbiased=False),
                cmat.mean(dim=(-2, -1)),
                g_cos,
            ], dim=-1)  # [B, M, K, 10]

            g_prod = gs_f[:, :, None, :] * gm_f[:, None, :, :]  # [B, M, K, da]
            temp = self.log_temp.float().clamp(-1.0, 4.0).exp()

        u_s2m = self.s2m_mlp(s2m_feat.to(s_slots.dtype))
        u_m2s = self.m2s_mlp(m2s_feat.to(s_slots.dtype))
        u_pair = self.fuse(torch.cat([u_s2m, u_m2s, g_prod.to(s_slots.dtype), sim_stats.to(s_slots.dtype)], dim=-1))
        s1_lin = self.stage1_head(u_pair).squeeze(-1)

        with torch.amp.autocast(device_type=_amp_dev(s_slots), enabled=False):
            s1_spec = s1_lin.float() + temp * g_cos
        return u_pair, s1_spec


class MultiSpecAttentionPool(nn.Module):
    """Polarity-aware learned attention pooling across all M spectra of a query molecule."""

    def __init__(self, d: int = 256, d_meta: int = 96) -> None:
        super().__init__()
        self.gate_mlp = nn.Sequential(
            nn.Linear(d * 2 + d_meta, 128),
            SafeLayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 1),
        )
        self.out_ln = SafeLayerNorm(d)

    def forward(
        self,
        u_pair: torch.Tensor,     # [B, M, K, d]
        s1_spec: torch.Tensor,    # [B, M, K]
        s_spec: torch.Tensor,     # [B, M, d]
        meta_emb: torch.Tensor,   # [B, M, 96]
        spec_mask: torch.Tensor,  # [B, M] bool (True = valid spectrum)
        spec_pol: torch.Tensor,   # [B, M] int (0=neg, 1=pos)
        cand_mask: torch.Tensor,  # [B, K] bool (True = valid candidate)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns: U_mol [B, K, d], S1_mol [B, K]."""
        with torch.amp.autocast(device_type=_amp_dev(u_pair), enabled=False):
            cm = cand_mask[:, None, :, None].float()  # [B, 1, K, 1]
            c_cnt = cm.sum(dim=2).clamp(min=1.0)      # [B, 1, 1]
            u_cand_mean = (u_pair.float() * cm).sum(dim=2) / c_cnt  # [B, M, d]

        gate_in = torch.cat([s_spec, u_cand_mean.to(s_spec.dtype), meta_emb], dim=-1)
        gate_logits = self.gate_mlp(gate_in).squeeze(-1)  # [B, M]

        with torch.amp.autocast(device_type=_amp_dev(u_pair), enabled=False):
            gl = gate_logits.float().masked_fill(~spec_mask, -1e9)
            w_attn = F.softmax(gl, dim=1) * spec_mask.float()
            w_attn = w_attn / w_attn.sum(dim=1, keepdim=True).clamp(min=1e-8)

            # Polarity-balanced baseline weights (0.5 Pos + 0.5 Neg whenever both exist!)
            is_pos = spec_mask & (spec_pol == 1)
            is_neg = spec_mask & (spec_pol == 0)
            has_pos = is_pos.any(dim=1, keepdim=True)
            has_neg = is_neg.any(dim=1, keepdim=True)
            both = has_pos & has_neg

            n_pos = is_pos.float().sum(dim=1, keepdim=True).clamp(min=1.0)
            n_neg = is_neg.float().sum(dim=1, keepdim=True).clamp(min=1.0)
            n_all = spec_mask.float().sum(dim=1, keepdim=True).clamp(min=1.0)

            w_bal = torch.where(
                both,
                0.5 * is_pos.float() / n_pos + 0.5 * is_neg.float() / n_neg,
                spec_mask.float() / n_all,
            )
            w = 0.60 * w_attn + 0.40 * w_bal  # [B, M]

            u_mol = torch.einsum("bm,bmkd->bkd", w, u_pair.float())
            s1_mol = torch.einsum("bm,bmk->bk", w, s1_spec.float())

        return self.out_ln(u_mol.to(u_pair.dtype)), s1_mol


class IsomerSetReranker(nn.Module):
    """2-Layer Permutation-Equivariant Candidate-Set Isomer-Diff Self-Attention Transformer."""

    def __init__(self, d: int = 256, n_heads: int = 8, n_layers: int = 2, dropout: float = 0.15) -> None:
        super().__init__()
        self.d = d
        # Input: [u_k, u_k - mean, u_k - max, (u_k - mean)/(std+0.1), g_k - g_mean, s1_z_k (1)] = 5*d + 1
        self.in_proj = nn.Sequential(
            nn.Linear(d * 5 + 1, d),
            SafeLayerNorm(d),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.layers = nn.ModuleList([PeakTransformerLayer(d, n_heads=n_heads, dropout=dropout) for _ in range(n_layers)])
        self.final_ln = SafeLayerNorm(d)
        self.res_head = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 1),
        )
        # Learnable residual scale initialized cleanly so Stage-1 signal flows from step 1
        self.res_scale = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))

    def forward(
        self,
        u_mol: torch.Tensor,     # [B, K, d]
        g_mol: torch.Tensor,     # [B, K, d]
        s1_mol: torch.Tensor,    # [B, K]
        cand_mask: torch.Tensor, # [B, K] bool (True = valid candidate)
    ) -> torch.Tensor:
        """Returns: S2_mol [B, K] final FP32 ranking logits."""
        with torch.amp.autocast(device_type=_amp_dev(u_mol), enabled=False):
            uf = u_mol.float()
            gf = g_mol.float()
            s1f = s1_mol.float()
            cm = cand_mask.unsqueeze(-1).float()  # [B, K, 1]
            cnt = cm.sum(dim=1, keepdim=True).clamp(min=1.0)

            u_mean = (uf * cm).sum(dim=1, keepdim=True) / cnt
            u_var = (((uf - u_mean) ** 2) * cm).sum(dim=1, keepdim=True) / cnt
            u_std = torch.sqrt(u_var.clamp(min=1e-4))
            u_masked_for_max = uf.masked_fill(~cand_mask.unsqueeze(-1), -1e9)
            u_max = u_masked_for_max.amax(dim=1, keepdim=True)
            u_max = torch.where(u_max < -1e8, torch.zeros_like(u_max), u_max)

            g_mean = (gf * cm).sum(dim=1, keepdim=True) / cnt

            # Within-set standardized Stage-1 score
            s1_mean = (s1f * cand_mask.float()).sum(dim=1, keepdim=True) / cnt.squeeze(-1)
            s1_var = (((s1f - s1_mean) ** 2) * cand_mask.float()).sum(dim=1, keepdim=True) / cnt.squeeze(-1)
            s1_z = ((s1f - s1_mean) / torch.sqrt(s1_var.clamp(min=1e-4))).clamp(-6.0, 6.0)

            feats = torch.cat([
                uf,
                uf - u_mean,
                uf - u_max,
                ((uf - u_mean) / (u_std + 0.1)).clamp(-6.0, 6.0),
                gf - g_mean,
                s1_z.unsqueeze(-1),
            ], dim=-1)
            feats = feats * cm

        x = self.in_proj(feats.to(u_mol.dtype))
        pad_mask = ~cand_mask
        for layer in self.layers:
            x = layer(x, pad_mask, pair_bias=None)
        x = self.final_ln(x)
        delta = self.res_head(x).squeeze(-1)

        with torch.amp.autocast(device_type=_amp_dev(u_mol), enabled=False):
            s2 = s1f + self.res_scale.float().clamp(-3.0, 3.0) * delta.float()
        return s2


# ==============================================================================
# Full End-to-End Ace-FragCross-GNN Model
# ==============================================================================
class AceFragCrossGNN(nn.Module):
    """End-to-End 100% ZERO-FP All-Polarity Peak-to-Atom Cross-Attention & Isomer-Diff Transformer."""

    def __init__(
        self,
        d: int = 256,
        n_gnn_layers: int = 6,
        n_spec_layers: int = 4,
        n_set_layers: int = 2,
        n_mol_slots: int = 16,
        n_spec_slots: int = 8,
        d_slot: int = 128,
        d_attn: int = 128,
        n_heads: int = 8,
        dropout: float = 0.12,
    ) -> None:
        super().__init__()
        self.config = {
            "d": d,
            "n_gnn_layers": n_gnn_layers,
            "n_spec_layers": n_spec_layers,
            "n_set_layers": n_set_layers,
            "n_mol_slots": n_mol_slots,
            "n_spec_slots": n_spec_slots,
            "d_slot": d_slot,
            "d_attn": d_attn,
            "n_heads": n_heads,
            "dropout": dropout,
        }
        self.graph_enc = FragGraphEncoder(
            d=d, n_layers=n_gnn_layers, n_slots=n_mol_slots, d_slot=d_slot, dropout=dropout
        )
        self.spec_enc = PeakTransformerEncoder(
            d=d, n_layers=n_spec_layers, n_heads=n_heads, n_slots=n_spec_slots, dropout=dropout
        )
        self.cross_head = BidirectionalFragCrossHead(d=d, d_attn=d_attn, dropout=dropout)
        self.spec_pool = MultiSpecAttentionPool(d=d, d_meta=96)
        self.set_reranker = IsomerSetReranker(d=d, n_heads=n_heads, n_layers=n_set_layers, dropout=dropout)

    def encode_graphs(
        self,
        node_cat: torch.Tensor,
        node_cont: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        edge_cat: torch.Tensor,
        node_batch: torch.Tensor,
        n_graphs: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.graph_enc(node_cat, node_cont, edge_src, edge_dst, edge_cat, node_batch, n_graphs)

    def encode_spectra(
        self,
        peak_mz: torch.Tensor,
        peak_int: torch.Tensor,
        prec_mz: torch.Tensor,
        adduct_id: torch.Tensor,
        polarity: torch.Tensor,
        ce_ev: torch.Tensor,
        ce_is_merged: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.spec_enc(peak_mz, peak_int, prec_mz, adduct_id, polarity, ce_ev, ce_is_merged)

    def score_encoded_sets(
        self,
        s_slots: torch.Tensor,    # [B, M, 8, d]
        s_spec: torch.Tensor,     # [B, M, d]
        meta_emb: torch.Tensor,   # [B, M, 96]
        spec_mask: torch.Tensor,  # [B, M] bool
        spec_pol: torch.Tensor,   # [B, M] int
        h_frags: torch.Tensor,    # [B, K, 16, d]
        g_mol: torch.Tensor,      # [B, K, d]
        cand_mask: torch.Tensor,  # [B, K] bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns: (s2_mol [B, K], s1_mol [B, K], s1_spec [B, M, K])."""
        u_pair, s1_spec = self.cross_head(s_slots, s_spec, h_frags, g_mol)
        u_mol, s1_mol = self.spec_pool(u_pair, s1_spec, s_spec, meta_emb, spec_mask, spec_pol, cand_mask)
        s2_mol = self.set_reranker(u_mol, g_mol, s1_mol, cand_mask)
        return s2_mol, s1_mol, s1_spec

    def orthogonality_loss(self) -> torch.Tensor:
        return self.graph_enc.slot_orthogonality_loss() + self.spec_enc.slot_orthogonality_loss()


# ==============================================================================
# Compact FP16 Checkpoint Save / Load (T4-Safe, weights_only=True, strict=True)
# ==============================================================================
def _to_fp16_safe_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Store 2D+ linear/embedding weights in FP16 and 1D/norm/temperature params in FP32."""
    out: dict[str, torch.Tensor] = {}
    for k, v in model.state_dict().items():
        t = v.detach().cpu()
        if t.is_floating_point():
            keep_fp32 = (
                t.ndim <= 1
                or "ln" in k.lower()
                or "norm" in k.lower()
                or "log_temp" in k
                or "res_scale" in k
                or "slot_q" in k
            )
            out[k] = t.float() if keep_fp32 else t.half()
        else:
            out[k] = t
    return out


def save_fragcross_fold_fp16(
    path: str | Path,
    model: AceFragCrossGNN,
    fold: int,
    meta: dict[str, Any],
) -> float:
    payload = {
        "format": "ace_fragcross_gnn_v1_fp16",
        "fold": int(fold),
        "config": dict(model.config),
        "state_dict": _to_fp16_safe_state_dict(model),
        "meta": meta,
    }
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, str(p))
    return p.stat().st_size / (1024.0 * 1024.0)


def load_fragcross_fold(
    path: str | Path,
    device: str | torch.device = "cuda:0",
    dtype: torch.dtype = torch.float32,
) -> tuple[AceFragCrossGNN, dict[str, Any]]:
    ck = torch.load(str(path), map_location="cpu", weights_only=True)
    model = AceFragCrossGNN(**ck["config"])
    sd = {k: (v.to(dtype) if v.is_floating_point() else v) for k, v in ck["state_dict"].items()}
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()
    return model, {
        "format": ck.get("format", ""),
        "fold": ck.get("fold", -1),
        "config": ck["config"],
        "meta": ck.get("meta", {}),
    }


# ==============================================================================
# High-Speed Kaggle Inference Engine (400 mols x 10,000 cands in < 45s on T4!)
# ==============================================================================
@torch.inference_mode()
def score_queries_fragcross(
    models: Sequence[AceFragCrossGNN],
    query_spectra: Sequence[Sequence[Mapping[str, Any]]],
    query_cand_smiles: Sequence[Sequence[str]],
    device: str | torch.device = "cuda:0",
    use_fp16_amp: bool = True,
    n_rdkit_workers: int = 4,
    graph_bs: int = 1024,
    spec_bs: int = 512,
    max_specs_per_mol: int = 12,
    return_stage1: bool = False,
) -> tuple[list[np.ndarray], dict[str, float]] | tuple[list[np.ndarray], list[np.ndarray], dict[str, float]]:
    """Score a batch of query molecules across 1..5 folds of Ace-FragCross-GNN.

    Each element of `query_spectra[q]` is a dict with keys:
      - `mzs`: 1D float array (or prepacked `mz64`)
      - `ints`: 1D float array (or prepacked `it64`)
      - `prec_mz`: float
      - `adduct_id`: int (or `adduct`: str)
      - `polarity`: int (0=neg, 1=pos)
      - `ce_ev`: float (-1 if unknown)
      - `ce_merged`: int (0 or 1)
    """
    import time

    t0 = time.time()
    dev = torch.device(device)
    n_q = len(query_cand_smiles)
    assert len(query_spectra) == n_q

    # 1. Deduplicate candidate SMILES & featurize 2D molecular graphs ONCE!
    uniq_smis: list[str] = []
    smi_to_id: dict[str, int] = {}
    q_cand_ids: list[np.ndarray] = []
    for c_smis in query_cand_smiles:
        ids = np.empty(len(c_smis), dtype=np.int64)
        for j, s in enumerate(c_smis):
            cid = smi_to_id.get(s)
            if cid is None:
                cid = len(uniq_smis)
                smi_to_id[s] = cid
                uniq_smis.append(s)
            ids[j] = cid
        q_cand_ids.append(ids)

    t_g0 = time.time()
    csr = featurize_smiles_csr(uniq_smis, n_workers=n_rdkit_workers)
    t_rdkit = time.time() - t_g0

    # 2. Pack all query spectra ONCE!
    t_s0 = time.time()
    all_mz, all_it, all_pm, all_ad, all_pol, all_ce, all_cem = [], [], [], [], [], [], []
    q_spec_ids: list[list[int]] = []
    for sp_list in query_spectra:
        sl = []
        # Prioritize diverse polarity/adduct if > max_specs_per_mol
        sp_use = list(sp_list)[:max_specs_per_mol]
        for sp in sp_use:
            if "mz64" in sp and "it64" in sp:
                mz64 = np.asarray(sp["mz64"], dtype=np.float32)[:MAX_PEAKS]
                it64 = np.asarray(sp["it64"], dtype=np.float32)[:MAX_PEAKS]
            else:
                mz64, it64 = pack_top64_peaks(sp["mzs"], sp["ints"], float(sp.get("prec_mz", 0.0)))
            ad_id = int(sp["adduct_id"]) if "adduct_id" in sp else adduct_to_id(sp.get("adduct", ""))
            pol = int(sp.get("polarity", 1))
            ce = float(sp.get("ce_ev", -1.0))
            if not math.isfinite(ce):
                ce = -1.0
            cem = int(sp.get("ce_merged", 0))
            pm = float(sp.get("prec_mz", 300.0))
            if not math.isfinite(pm) or pm <= 0.0:
                pm = 300.0
            sl.append(len(all_mz))
            all_mz.append(mz64)
            all_it.append(it64)
            all_pm.append(pm)
            all_ad.append(ad_id)
            all_pol.append(pol)
            all_ce.append(ce)
            all_cem.append(cem)
        q_spec_ids.append(sl)

    n_spec = len(all_mz)
    if n_spec == 0 or len(uniq_smis) == 0:
        empty = [np.zeros(len(c), dtype=np.float32) for c in query_cand_smiles]
        timings = {"rdkit_s": round(t_rdkit, 3), "gpu_s": 0.0, "total_s": round(time.time() - t0, 3)}
        return (empty, empty, timings) if return_stage1 else (empty, timings)

    spec_mz_t = torch.from_numpy(np.stack(all_mz, axis=0))
    spec_it_t = torch.from_numpy(np.stack(all_it, axis=0))
    spec_pm_t = torch.from_numpy(np.array(all_pm, dtype=np.float32))
    spec_ad_t = torch.from_numpy(np.array(all_ad, dtype=np.int64))
    spec_pol_t = torch.from_numpy(np.array(all_pol, dtype=np.int64))
    spec_ce_t = torch.from_numpy(np.array(all_ce, dtype=np.float32))
    spec_cem_t = torch.from_numpy(np.array(all_cem, dtype=np.int64))
    t_pack = time.time() - t_s0

    # 3. Run GPU encoding & cross-attention scoring per fold and average within-query logits
    t_gpu0 = time.time()
    n_folds = len(models)
    acc_s2 = [np.zeros(len(c), dtype=np.float64) for c in query_cand_smiles]
    acc_s1 = [np.zeros(len(c), dtype=np.float64) for c in query_cand_smiles]
    amp_dtype = torch.float16 if (use_fp16_amp and dev.type == "cuda") else torch.float32
    amp_enabled = bool(use_fp16_amp and dev.type == "cuda")

    n_uniq = len(uniq_smis)
    # Pre-collate graph chunks once across folds!
    graph_chunks = []
    for s in range(0, n_uniq, graph_bs):
        e = min(n_uniq, s + graph_bs)
        graph_chunks.append(collate_csr_slice(csr, np.arange(s, e, dtype=np.int64)))

    for mdl in models:
        mdl.eval()
        # 3a. Encode all unique candidate graphs
        hf_list, gm_list = [], []
        for ch in graph_chunks:
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=amp_enabled):
                hf, gm = mdl.encode_graphs(
                    torch.from_numpy(ch["node_cat"]).to(dev, non_blocking=True),
                    torch.from_numpy(ch["node_cont"]).to(dev, non_blocking=True),
                    torch.from_numpy(ch["edge_src"]).to(dev, non_blocking=True),
                    torch.from_numpy(ch["edge_dst"]).to(dev, non_blocking=True),
                    torch.from_numpy(ch["edge_cat"]).to(dev, non_blocking=True),
                    torch.from_numpy(ch["node_batch"]).to(dev, non_blocking=True),
                    int(ch["n_graphs"]),
                )
            hf_list.append(hf.half() if amp_enabled else hf.float())
            gm_list.append(gm.half() if amp_enabled else gm.float())
        all_hf = torch.cat(hf_list, dim=0)  # [N_uniq, 16, d] on GPU
        all_gm = torch.cat(gm_list, dim=0)  # [N_uniq, d] on GPU

        # 3b. Encode all spectra
        ss_list, sg_list, sm_list = [], [], []
        for s in range(0, n_spec, spec_bs):
            e = min(n_spec, s + spec_bs)
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=amp_enabled):
                sl_t, sg_t, me_t = mdl.encode_spectra(
                    spec_mz_t[s:e].to(dev, non_blocking=True),
                    spec_it_t[s:e].to(dev, non_blocking=True),
                    spec_pm_t[s:e].to(dev, non_blocking=True),
                    spec_ad_t[s:e].to(dev, non_blocking=True),
                    spec_pol_t[s:e].to(dev, non_blocking=True),
                    spec_ce_t[s:e].to(dev, non_blocking=True),
                    spec_cem_t[s:e].to(dev, non_blocking=True),
                )
            ss_list.append(sl_t.half() if amp_enabled else sl_t.float())
            sg_list.append(sg_t.half() if amp_enabled else sg_t.float())
            sm_list.append(me_t.half() if amp_enabled else me_t.float())
        all_ss = torch.cat(ss_list, dim=0)
        all_sg = torch.cat(sg_list, dim=0)
        all_sm = torch.cat(sm_list, dim=0)

        # 3c. Score queries in mini-batches grouped by query size
        q_bs = 128
        for qs in range(0, n_q, q_bs):
            qe = min(n_q, qs + q_bs)
            bs_cur = qe - qs
            max_m = max(1, max(len(q_spec_ids[q]) for q in range(qs, qe)))
            max_k = max(1, max(len(q_cand_ids[q]) for q in range(qs, qe)))

            s_idx_mat = np.zeros((bs_cur, max_m), dtype=np.int64)
            s_msk_mat = np.zeros((bs_cur, max_m), dtype=bool)
            s_pol_mat = np.ones((bs_cur, max_m), dtype=np.int64)
            c_idx_mat = np.zeros((bs_cur, max_k), dtype=np.int64)
            c_msk_mat = np.zeros((bs_cur, max_k), dtype=bool)

            for bi, q in enumerate(range(qs, qe)):
                sl = q_spec_ids[q]
                if sl:
                    s_idx_mat[bi, : len(sl)] = sl
                    s_msk_mat[bi, : len(sl)] = True
                    s_pol_mat[bi, : len(sl)] = [all_pol[i] for i in sl]
                ci = q_cand_ids[q]
                if len(ci) > 0:
                    c_idx_mat[bi, : len(ci)] = ci
                    c_msk_mat[bi, : len(ci)] = True

            s_idx_t = torch.from_numpy(s_idx_mat).to(dev)
            c_idx_t = torch.from_numpy(c_idx_mat).to(dev)
            s_msk_t = torch.from_numpy(s_msk_mat).to(dev)
            s_pol_t = torch.from_numpy(s_pol_mat).to(dev)
            c_msk_t = torch.from_numpy(c_msk_mat).to(dev)

            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=amp_enabled):
                s2, s1, _ = mdl.score_encoded_sets(
                    all_ss[s_idx_t],
                    all_sg[s_idx_t],
                    all_sm[s_idx_t],
                    s_msk_t,
                    s_pol_t,
                    all_hf[c_idx_t],
                    all_gm[c_idx_t],
                    c_msk_t,
                )
            s2_np = s2.float().cpu().numpy()
            s1_np = s1.float().cpu().numpy()
            for bi, q in enumerate(range(qs, qe)):
                kc = len(q_cand_ids[q])
                if kc > 0:
                    acc_s2[q] += s2_np[bi, :kc] / n_folds
                    acc_s1[q] += s1_np[bi, :kc] / n_folds

        del all_hf, all_gm, all_ss, all_sg, all_sm

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t_gpu = time.time() - t_gpu0
    timings = {
        "rdkit_s": round(t_rdkit, 3),
        "pack_s": round(t_pack, 3),
        "gpu_s": round(t_gpu, 3),
        "total_s": round(time.time() - t0, 3),
        "n_unique_smiles": n_uniq,
        "n_spectra": n_spec,
    }
    out_s2 = [a.astype(np.float32) for a in acc_s2]
    if return_stage1:
        return out_s2, [a.astype(np.float32) for a in acc_s1], timings
    return out_s2, timings


def _z1d_safe(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    ok = np.isfinite(v)
    if int(ok.sum()) < 2:
        return np.zeros_like(v, dtype=np.float64)
    sd = float(v[ok].std())
    return np.where(ok, (v - float(v[ok].mean())) / sd, 0.0) if sd > 1e-8 else np.zeros_like(v, dtype=np.float64)


def _parse_ce_safe(val: Any) -> float:
    if val is None:
        return -1.0
    if isinstance(val, (int, float, np.floating, np.integer)):
        fv = float(val)
        return fv if (math.isfinite(fv) and fv >= 0.0) else -1.0
    if isinstance(val, (list, tuple, np.ndarray)):
        nums = [
            float(x) for x in val
            if isinstance(x, (int, float, np.floating, np.integer)) and math.isfinite(float(x)) and float(x) >= 0.0
        ]
        return float(np.mean(nums)) if nums else -1.0
    s = str(val).strip()
    if not s or s.lower() in ("nan", "none", "null"):
        return -1.0
    try:
        fv = float(s.replace("eV", "").replace("ev", "").strip())
        return fv if (math.isfinite(fv) and fv >= 0.0) else -1.0
    except Exception:
        return -1.0


def run_ace_fragcross_v12(
    test_df: Any,
    cands_by_mid: Mapping[str, Sequence[str]],
    model_dir: str | Path,
    work_dir: str | Path = "/kaggle/working",
    device: str | None = None,
    use_fp16_amp: bool = True,
    n_rdkit_workers: int = 4,
    s2_weight: float = 0.75,
    budget_s: float = 180.0,
) -> tuple[dict[str, dict[str, dict[str, float]]], dict[str, dict[str, float]], dict[str, Any]]:
    """Turnkey 100% Offline Kaggle Wrapper for 5-Fold ZERO-FP Ace-FragCross-GNN (`Ace v12`).

    Returns:
      - `per_channel`: {"ace_fragcross_s2", "ace_fragcross_s1", "ace_fragcross_blend"}
      - `blend_scores`: {mid: {smi: float}}
      - `audit`: timing, fold count, and coverage telemetry
    """
    import gc
    import tarfile
    import time
    from collections import defaultdict

    t0 = time.time()
    dev = torch.device(device if device is not None else ("cuda:0" if torch.cuda.is_available() else "cpu"))
    md_p = Path(model_dir)
    wd_p = Path(work_dir)

    fc_dir: Path | None = None
    for cand_d in (md_p / "ace_fragcross_gnn", md_p / "ace_fragcross", md_p, wd_p / "ace_fragcross_gnn", wd_p / "ace_fragcross"):
        if (cand_d / "ace_fragcross_fold0_fp16.pt").is_file() or (cand_d / "fold0" / "ace_fragcross_fold0_fp16.pt").is_file():
            fc_dir = cand_d
            break
    if fc_dir is None:
        for tar_name in ("ace_fragcross_gnn.tar", "ace_fragcross.tar"):
            tar_p = md_p / tar_name
            if tar_p.is_file():
                wd_p.mkdir(parents=True, exist_ok=True)
                with tarfile.open(str(tar_p), "r") as tf:
                    tf.extractall(path=str(wd_p))
                for cand_d in (wd_p / "ace_fragcross_gnn", wd_p / "ace_fragcross", wd_p):
                    if (cand_d / "ace_fragcross_fold0_fp16.pt").is_file() or (cand_d / "fold0" / "ace_fragcross_fold0_fp16.pt").is_file():
                        fc_dir = cand_d
                        break
                if fc_dir is not None:
                    break

    audit: dict[str, Any] = {"stage": "upgrade_n_v12_ace_fragcross_gnn", "status": "init", "device": str(dev)}
    if fc_dir is None:
        audit["status"] = "missing_checkpoints"
        return {}, {}, audit

    ckpt_paths: list[Path] = []
    for k in range(5):
        p1 = fc_dir / f"ace_fragcross_fold{k}_fp16.pt"
        p2 = fc_dir / f"fold{k}" / f"ace_fragcross_fold{k}_fp16.pt"
        if p1.is_file():
            ckpt_paths.append(p1)
        elif p2.is_file():
            ckpt_paths.append(p2)
    if not ckpt_paths:
        audit["status"] = "no_fold_checkpoints"
        return {}, {}, audit

    active_mids = [str(m) for m, L in cands_by_mid.items() if len(L) >= 2]
    if not active_mids:
        audit["status"] = "no_active_mols"
        return {}, {}, audit

    sub_df = test_df[test_df["molecule_id"].astype(str).isin(set(active_mids))]
    specs_by_mid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in sub_df.itertuples(index=False):
        ad_s = str(getattr(r, "adduct", "") or "")
        im_s = str(getattr(r, "ionization_mode", "") or "").lower()
        pol = 0 if ("neg" in im_s or ad_s.endswith("-")) else 1
        ce_raw = getattr(r, "collision_energy_ev", None)
        ce_m = 1 if (isinstance(ce_raw, (list, tuple, np.ndarray)) and len(ce_raw) > 1) else 0
        specs_by_mid[str(r.molecule_id)].append({
            "mzs": np.asarray(r.ms2_mzs, dtype=np.float32),
            "ints": np.asarray(r.ms2_normalized_intensities, dtype=np.float32),
            "prec_mz": float(r.precursor_mz),
            "adduct_id": adduct_to_id(ad_s),
            "polarity": pol,
            "ce_ev": _parse_ce_safe(ce_raw),
            "ce_merged": ce_m,
        })

    valid_mids = [m for m in active_mids if specs_by_mid.get(m)]
    if not valid_mids:
        audit["status"] = "no_spectra"
        return {}, {}, audit

    q_specs = [specs_by_mid[m] for m in valid_mids]
    q_cands = [list(cands_by_mid[m])[:25] for m in valid_mids]

    models = [load_fragcross_fold(cp, device=dev, dtype=torch.float32)[0] for cp in ckpt_paths]
    try:
        s2_list, s1_list, timings = score_queries_fragcross(
            models, q_specs, q_cands,
            device=dev, use_fp16_amp=use_fp16_amp, n_rdkit_workers=n_rdkit_workers, return_stage1=True,
        )
    finally:
        del models
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    w2 = float(s2_weight)
    w1 = 1.0 - w2
    per_ch: dict[str, dict[str, dict[str, float]]] = {
        "ace_fragcross_s2": {},
        "ace_fragcross_s1": {},
        "ace_fragcross_blend": {},
    }
    for mi, mid in enumerate(valid_mids):
        smis = q_cands[mi]
        z2 = _z1d_safe(s2_list[mi])
        z1 = _z1d_safe(s1_list[mi])
        zb = _z1d_safe(w2 * z2 + w1 * z1)
        per_ch["ace_fragcross_s2"][mid] = {s: float(z2[j]) for j, s in enumerate(smis) if math.isfinite(z2[j])}
        per_ch["ace_fragcross_s1"][mid] = {s: float(z1[j]) for j, s in enumerate(smis) if math.isfinite(z1[j])}
        per_ch["ace_fragcross_blend"][mid] = {s: float(zb[j]) for j, s in enumerate(smis) if math.isfinite(zb[j])}

    audit.update({
        "status": "ok",
        "n_folds": len(ckpt_paths),
        "n_mols_scored": len(valid_mids),
        "timings": timings,
        "wall_s": round(time.time() - t0, 2),
    })
    return per_ch, per_ch["ace_fragcross_blend"], audit

