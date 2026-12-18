"""V1-compatible graph features with a defined fallback for ambiguous edges.

Some valid PubChem records have an edge RDKit does not mark as in-ring even
though removing it does not disconnect the molecular graph. Such an edge has
no well-defined two-fragment cut mass, so we encode the cut-mass fields as 0.
All other node, bond, fingerprint, and bridge-mass features match V1.
"""
from __future__ import annotations

from pathlib import Path
import importlib.util
import sys

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "class2_dual_encoder_v1_graph_features",
    ROOT / "experiments/class2_dual_encoder_pubchem_v1/graph_features.py",
)
_module = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _module
_spec.loader.exec_module(_module)

ATOM_TYPES = _module.ATOM_TYPES
NODE_DIM = _module.NODE_DIM
EDGE_DIM = _module.EDGE_DIM
FP_GENERATOR = _module.FP_GENERATOR
_one_hot = _module._one_hot


def featurize_mol(mol):
    """Return V1-compatible graph features; tolerate non-bridge non-ring edges."""
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError("Cannot featurize an empty molecule")

    # Use the V1 implementation for the common case. The exceptional case is
    # rebuilt below with only the undefined cut-mass entries set to zero.
    try:
        return _module.featurize_mol(mol)
    except ValueError as exc:
        if str(exc) != "A non-ring bond was not a graph bridge":
            raise

    # This path mirrors V1's feature construction. It is uncommon and intended
    # for records whose cyclic topology and RDKit ring flags disagree.
    import numpy as np
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator

    H_EXACT_MASS = _module.H_EXACT_MASS
    atom_masses = [
        float(a.GetMass()) + float(a.GetTotalNumHs(includeNeighbors=False)) * H_EXACT_MASS
        for a in mol.GetAtoms()
    ]
    ring_sizes = [[] for _ in range(mol.GetNumAtoms())]
    for ring in mol.GetRingInfo().AtomRings():
        bucket = min(max(len(ring), 3), 7) - 3
        for atom_idx in ring:
            ring_sizes[atom_idx].append(bucket)
    node_rows = []
    for idx, atom in enumerate(mol.GetAtoms()):
        symbol = atom.GetSymbol()
        atom_type = ATOM_TYPES.index(symbol) if symbol in ATOM_TYPES[:-1] else len(ATOM_TYPES) - 1
        degree = min(int(atom.GetTotalDegree()), 5)
        charge = int(atom.GetFormalCharge())
        charge_idx = charge + 2 if -2 <= charge <= 2 else 5
        hyb_map = {
            Chem.HybridizationType.SP: 0, Chem.HybridizationType.SP2: 1,
            Chem.HybridizationType.SP3: 2, Chem.HybridizationType.SP3D: 3,
            Chem.HybridizationType.SP3D2: 4,
        }
        hyb_idx = hyb_map.get(atom.GetHybridization(), 5)
        total_h = min(int(atom.GetTotalNumHs(includeNeighbors=False)), 4)
        ring_feat = [0.0] * 5
        for bucket in ring_sizes[idx]:
            ring_feat[bucket] = 1.0
        node_rows.append(
            _one_hot(atom_type, 11) + _one_hot(degree, 6) + _one_hot(charge_idx, 6)
            + _one_hot(hyb_idx, 6) + [float(atom.GetIsAromatic())]
            + _one_hot(total_h, 5) + ring_feat + [atom_masses[idx] / 100.0]
        )

    adjacency = [[] for _ in range(mol.GetNumAtoms())]
    bonds = list(mol.GetBonds())
    for bond_id, bond in enumerate(bonds):
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        adjacency[a].append((b, bond_id)); adjacency[b].append((a, bond_id))
    discovery = [-1] * mol.GetNumAtoms(); low = [-1] * mol.GetNumAtoms()
    bridge_parts = {}; clock = 0; total_mass = float(sum(atom_masses))

    def visit(node, parent_bond=-1):
        nonlocal clock
        discovery[node] = low[node] = clock; clock += 1
        subtotal = atom_masses[node]
        for neighbor, bond_id in adjacency[node]:
            if bond_id == parent_bond:
                continue
            if discovery[neighbor] < 0:
                child_mass = visit(neighbor, bond_id); subtotal += child_mass
                low[node] = min(low[node], low[neighbor])
                if low[neighbor] > discovery[node]:
                    bridge_parts[bond_id] = (child_mass, total_mass - child_mass)
            else:
                low[node] = min(low[node], discovery[neighbor])
        return subtotal

    for atom_idx in range(mol.GetNumAtoms()):
        if discovery[atom_idx] < 0:
            visit(atom_idx)
    bond_types = {Chem.BondType.SINGLE: 0, Chem.BondType.DOUBLE: 1,
                  Chem.BondType.TRIPLE: 2, Chem.BondType.AROMATIC: 3}
    sources = []; targets = []; edge_rows = []
    for bond_id, bond in enumerate(bonds):
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        lo = hi = 0.0
        if not bond.IsInRing() and bond_id in bridge_parts:
            left, right = bridge_parts[bond_id]
            lo, hi = min(left, right) / 500.0, max(left, right) / 500.0
        row = (_one_hot(bond_types.get(bond.GetBondType(), 3), 4)
               + [float(bond.GetIsConjugated()), float(bond.IsInRing()), lo, hi])
        sources.extend((a, b)); targets.extend((b, a)); edge_rows.extend((row, row))
    fp = _module.FP_GENERATOR.GetFingerprintAsNumPy(mol).astype(np.uint8, copy=False)
    return (np.asarray(node_rows, dtype=np.float16),
            np.asarray([sources, targets], dtype=np.int32).reshape(2, -1),
            np.asarray(edge_rows, dtype=np.float16).reshape(-1, EDGE_DIM), fp)
