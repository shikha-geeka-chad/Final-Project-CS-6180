"""RDKit graph featurization shared by offline cache builder and inference."""
from __future__ import annotations

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize

ATOM_TYPES = ("C", "N", "O", "S", "P", "F", "Cl", "Br", "I", "H", "Other")
NODE_DIM = 41
EDGE_DIM = 8
H_EXACT_MASS = 1.00782503223
FP_GENERATOR = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=512, includeChirality=False)


def canonicalize_smiles(smiles: str, tautomer=None):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, ""
    Chem.RemoveStereochemistry(mol)
    mol = (tautomer or rdMolStandardize.TautomerEnumerator()).Canonicalize(mol)
    Chem.SanitizeMol(mol)
    key = Chem.MolToInchiKey(mol)[:14]
    if not key:
        return None, ""
    can = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
    return mol, key


def _one_hot(index: int, n: int) -> list[float]:
    out = [0.0] * n
    if 0 <= index < n:
        out[index] = 1.0
    else:
        out[-1] = 1.0
    return out


def featurize_mol(mol):
    """Return node features, bidirectional edges, and baseline-compatible bits."""
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError("Cannot featurize an empty molecule")
    atom_masses = []
    for atom in mol.GetAtoms():
        # Include implicit/attached H mass in this atom's mass feature. Explicit
        # hydrogen atoms are separate graph nodes and are not double counted.
        atom_masses.append(float(atom.GetMass()) + float(atom.GetTotalNumHs(includeNeighbors=False)) * H_EXACT_MASS)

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
            Chem.HybridizationType.SP: 0,
            Chem.HybridizationType.SP2: 1,
            Chem.HybridizationType.SP3: 2,
            Chem.HybridizationType.SP3D: 3,
            Chem.HybridizationType.SP3D2: 4,
        }
        hyb_idx = hyb_map.get(atom.GetHybridization(), 5)
        total_h = min(int(atom.GetTotalNumHs(includeNeighbors=False)), 4)
        ring_feat = [0.0] * 5
        for bucket in ring_sizes[idx]:
            ring_feat[bucket] = 1.0
        row = (
            _one_hot(atom_type, 11)
            + _one_hot(degree, 6)
            + _one_hot(charge_idx, 6)
            + _one_hot(hyb_idx, 6)
            + [float(atom.GetIsAromatic())]
            + _one_hot(total_h, 5)
            + ring_feat
            + [atom_masses[idx] / 100.0]
        )
        assert len(row) == NODE_DIM
        node_rows.append(row)

    # Adjacency with original bond ids lets each acyclic bond be cut once to
    # calculate the two component masses for the edge feature.
    adjacency = [[] for _ in range(mol.GetNumAtoms())]
    bonds = list(mol.GetBonds())
    for bond_id, bond in enumerate(bonds):
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        adjacency[a].append((b, bond_id))
        adjacency[b].append((a, bond_id))

    # Tarjan low-link traversal finds all bridge-bond component masses in one
    # graph pass; a per-bond flood fill would be quadratic for long chains.
    n_atoms = mol.GetNumAtoms()
    discovery = [-1] * n_atoms
    low = [-1] * n_atoms
    subtree_mass = [0.0] * n_atoms
    bridge_parts = {}
    clock = 0
    total_mass = float(sum(atom_masses))

    def visit(node, parent_bond=-1):
        nonlocal clock
        discovery[node] = low[node] = clock
        clock += 1
        subtotal = atom_masses[node]
        for neighbor, bond_id in adjacency[node]:
            if bond_id == parent_bond:
                continue
            if discovery[neighbor] < 0:
                child_mass = visit(neighbor, bond_id)
                subtotal += child_mass
                low[node] = min(low[node], low[neighbor])
                if low[neighbor] > discovery[node]:
                    bridge_parts[bond_id] = (child_mass, total_mass - child_mass)
            else:
                low[node] = min(low[node], discovery[neighbor])
        subtree_mass[node] = subtotal
        return subtotal

    for atom_idx in range(n_atoms):
        if discovery[atom_idx] < 0:
            visit(atom_idx)

    edge_sources, edge_targets, edge_rows = [], [], []
    bond_types = {
        Chem.BondType.SINGLE: 0,
        Chem.BondType.DOUBLE: 1,
        Chem.BondType.TRIPLE: 2,
        Chem.BondType.AROMATIC: 3,
    }
    for bond_id, bond in enumerate(bonds):
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        low_mass = high_mass = 0.0
        if not bond.IsInRing():
            if bond_id not in bridge_parts:
                raise ValueError("A non-ring bond was not a graph bridge")
            left_sum, right_sum = bridge_parts[bond_id]
            low_mass, high_mass = min(left_sum, right_sum) / 500.0, max(left_sum, right_sum) / 500.0
        edge_feat = (
            _one_hot(bond_types.get(bond.GetBondType(), 3), 4)
            + [float(bond.GetIsConjugated()), float(bond.IsInRing()), low_mass, high_mass]
        )
        assert len(edge_feat) == EDGE_DIM
        edge_sources.extend((a, b))
        edge_targets.extend((b, a))
        edge_rows.extend((edge_feat, edge_feat))

    x = np.asarray(node_rows, dtype=np.float16)
    edge_index = np.asarray([edge_sources, edge_targets], dtype=np.int32).reshape(2, -1)
    edge_attr = np.asarray(edge_rows, dtype=np.float16).reshape(-1, EDGE_DIM)
    fp = FP_GENERATOR.GetFingerprintAsNumPy(mol).astype(np.uint8, copy=False)
    return x, edge_index, edge_attr, fp
