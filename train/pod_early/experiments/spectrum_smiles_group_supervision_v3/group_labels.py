"""Fixed, checked RDKit definitions for four spectrum-supervision labels."""

from rdkit import Chem

GROUPS = ("alcohol", "aromatic_ring", "amine", "carboxylic_acid")
SMARTS = {
    "alcohol": "[CX4]-[OX2H1]",  # OH attached to an aliphatic sp3 carbon; phenol is excluded.
    "aromatic_ring": "[a;r]",  # Any aromatic ring atom, including heteroaromatic rings.
    "amine_candidate": "[N;X3,X4]-[C,c]",  # Includes anilines; exclude amides/nitro/etc. below.
    "carboxylic_acid": "[CX3](=[OX1])[OX2H1]",
    "carboxylate": "[CX3](=[OX1])[O-]",  # Ionized form of the same acid group.
}
PATTERNS = {name: Chem.MolFromSmarts(smarts) for name, smarts in SMARTS.items()}
assert all(pattern is not None for pattern in PATTERNS.values())


def _carbonyl_like_neighbor(atom):
    """An N bonded to C(=O/S/N) is amide/amidine-like, not an amine here."""
    for bond in atom.GetBonds():
        other = bond.GetOtherAtom(atom)
        if other.GetAtomicNum() in (7, 8, 16) and bond.GetBondType() == Chem.BondType.DOUBLE:
            return True
    return False


def _sulfonyl_like_neighbor(atom):
    for bond in atom.GetBonds():
        other = bond.GetOtherAtom(atom)
        if other.GetAtomicNum() in (8, 16) and bond.GetBondType() == Chem.BondType.DOUBLE:
            return True
    return False


def _is_amine_nitrogen(atom):
    if atom.GetIsAromatic() or atom.GetAtomicNum() != 7:
        return False
    # Exclude quaternary ammonium with no N-H; protonated amines retain N-H.
    if atom.GetTotalDegree() == 4 and atom.GetTotalNumHs() == 0:
        return False
    if any(bond.GetBondType() != Chem.BondType.SINGLE for bond in atom.GetBonds()):
        return False
    if any(neighbor.GetAtomicNum() == 8 for neighbor in atom.GetNeighbors()):
        return False
    for neighbor in atom.GetNeighbors():
        if neighbor.GetAtomicNum() == 6 and _carbonyl_like_neighbor(neighbor):
            return False
        if neighbor.GetAtomicNum() in (15, 16) and _sulfonyl_like_neighbor(neighbor):
            return False
    return True


def labels_for_mol(mol):
    alcohol = mol.HasSubstructMatch(PATTERNS["alcohol"])
    aromatic = mol.HasSubstructMatch(PATTERNS["aromatic_ring"])
    amine = any(_is_amine_nitrogen(mol.GetAtomWithIdx(match[0]))
                for match in mol.GetSubstructMatches(PATTERNS["amine_candidate"]))
    acid = (mol.HasSubstructMatch(PATTERNS["carboxylic_acid"])
            or mol.HasSubstructMatch(PATTERNS["carboxylate"]))
    return tuple(int(value) for value in (alcohol, aromatic, amine, acid))


def labels_for_smiles(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit could not parse structure: {smiles!r}")
    return labels_for_mol(mol)


EXAMPLES = {
    "CCO": (1, 0, 0, 0),
    "CC(C)(C)O": (1, 0, 0, 0),
    "c1ccccc1O": (0, 1, 0, 0),
    "c1ccccc1CO": (1, 1, 0, 0),
    "Nc1ccccc1": (0, 1, 1, 0),
    "CN": (0, 0, 1, 0),
    "CNC": (0, 0, 1, 0),
    "CN(C)C": (0, 0, 1, 0),
    "N1CCCCC1": (0, 0, 1, 0),
    "C[NH3+]": (0, 0, 1, 0),
    "C[N+](C)(C)C": (0, 0, 0, 0),
    "CC(=O)N": (0, 0, 0, 0),
    "CNC(C)=O": (0, 0, 0, 0),
    "NC(N)=O": (0, 0, 0, 0),
    "CS(=O)(=O)N": (0, 0, 0, 0),
    "O=[N+]([O-])c1ccccc1": (0, 1, 0, 0),
    "c1ccncc1": (0, 1, 0, 0),
    "CC(=O)O": (0, 0, 0, 1),
    "CC(=O)[O-]": (0, 0, 0, 1),
    "NCC(=O)O": (0, 0, 1, 1),
}


def check_examples():
    for smiles, wanted in EXAMPLES.items():
        actual = labels_for_smiles(smiles)
        assert actual == wanted, (smiles, wanted, actual)
    return {"checked_examples": len(EXAMPLES), "all_matched": True,
            "smarts": SMARTS, "group_order": GROUPS,
            "amine_exclusions": "non-single N bonds, N-O, amide/amidine C(=O/S/N), sulfonyl/phosphoryl S/P(=O/S), and quaternary ammonium with no N-H"}
