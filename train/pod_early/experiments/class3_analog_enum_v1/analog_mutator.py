"""
Class 3 Biochemical Analog Graph Mutator & Seed Retriever
Target: Enveda CASMI 2026 (RDKit 2026.03.3 Tautomer Canonicalization -> InChIKey14)
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

# Singleton Tautomer Enumerator pinned to competition canonicalization behavior
_TAUTOMER_ENUMERATOR = rdMolStandardize.TautomerEnumerator()


def canonicalize_to_ik14(mol: Chem.Mol) -> Optional[Tuple[str, str, float]]:
    """
    Applies the exact canonicalization used by the V3 graph/scoring path:
    remove stereochemistry, canonicalize tautomers, then derive InChIKey14.
    Returns (InChIKey14, canonical_SMILES, exact_monoisotopic_mass) or None.
    """
    if mol is None:
        return None
    try:
        canon_mol = Chem.Mol(mol)
        Chem.SanitizeMol(canon_mol)
        Chem.RemoveStereochemistry(canon_mol)
        canon_mol = _TAUTOMER_ENUMERATOR.Canonicalize(canon_mol)
        if canon_mol is None:
            return None
        ik = Chem.MolToInchiKey(canon_mol)
        if not ik or len(ik) < 14:
            return None
        smi = Chem.MolToSmiles(canon_mol, canonical=True)
        exact_mass = float(Descriptors.ExactMolWt(canon_mol))
        return ik[:14], smi, exact_mass
    except Exception:
        return None


@dataclass(frozen=True)
class MassShiftRule:
    name: str
    delta_mass: float  # M_query - M_seed (Da)
    op_type: str       #Dispatch tag for RDKit mutator


# 24 Biochemical & Synthetic Mass-Shift Rules (M_query = M_seed + delta_mass)
BIOCHEMICAL_SHIFTS: List[MassShiftRule] = [
    # 1. Single-group additions
    MassShiftRule("+CH2 (methylation/homologation)", +14.015650, "add_CH2"),
    MassShiftRule("+O (hydroxylation/epoxidation/N-oxide)", +15.994915, "add_O"),
    MassShiftRule("+H2 (reduction/hydrogenation)", +2.015650, "add_H2"),
    MassShiftRule("+CH2O (methoxylation/hydroxymethyl)", +30.010565, "add_CH2O"),
    MassShiftRule("+C2H2O (acetylation)", +42.010565, "add_acetyl"),
    MassShiftRule("+H2O (hydration/ring-hydrolysis)", +18.010565, "add_H2O"),
    MassShiftRule("+CO (formylation)", +27.994915, "add_formyl"),
    MassShiftRule("+CO2 (carboxylation)", +43.989829, "add_carboxyl"),
    MassShiftRule("+C2H4 (ethylation/di-methylation)", +28.031300, "add_C2H4"),
    MassShiftRule("+C5H8 (prenylation)", +68.062600, "add_prenyl"),
    MassShiftRule("+Hexose (O/N/C-glycosylation)", +162.052824, "add_hexose"),
    MassShiftRule("+Deoxyhexose (rhamnosylation)", +146.057909, "add_deoxyhexose"),
    MassShiftRule("+Pentose (arabinosylation/xylosylation)", +132.042259, "add_pentose"),

    # 2. Single-group losses / cleavages
    MassShiftRule("-CH2 (demethylation)", -14.015650, "del_CH2"),
    MassShiftRule("-O (deoxygenation)", -15.994915, "del_O"),
    MassShiftRule("-H2 (desaturation/oxidation)", -2.015650, "del_H2"),
    MassShiftRule("-CH2O (demethoxylation)", -30.010565, "del_CH2O"),
    MassShiftRule("-C2H2O (deacetylation)", -42.010565, "del_acetyl"),
    MassShiftRule("-H2O (dehydration)", -18.010565, "del_H2O"),
    MassShiftRule("-CO2 (decarboxylation)", -43.989829, "del_CO2"),

    # 3. Common bioisostere / heteroatom swaps
    MassShiftRule("+O-H2 (+13.979 Da: CH2->C=Oketone/lactam)", +13.979265, "ox_CH2_to_CO"),
    MassShiftRule("+F-H (fluorination)", +17.990578, "add_F"),
    MassShiftRule("+Cl-H (chlorination)", +33.961028, "add_Cl"),
    MassShiftRule("+OH-NH2 (deamination to OH)", +0.984016, "swap_NH2_to_OH"),
]


# ---------------------------------------------------------------------------
# Low-Level RDKit Graph Editors (RWMol + SMARTS)
# ---------------------------------------------------------------------------

def _attach_fragment_to_heavy_atoms(
    mol: Chem.Mol,
    frag_smiles: str,
    allowed_atomic_nums: Tuple[int, ...] = (6, 7, 8, 16),
) -> List[Chem.Mol]:
    """Attaches `frag_smiles` (via its first atom) to every heavy atom in `mol` with >=1 implicit H."""
    out: List[Chem.Mol] = []
    frag = Chem.MolFromSmiles(frag_smiles)
    if frag is None:
        return out

    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() in allowed_atomic_nums and atom.GetTotalNumHs() >= 1:
            idx = atom.GetIdx()
            combo = Chem.CombineMols(mol, frag)
            rw = Chem.RWMol(combo)
            frag_root_idx = mol.GetNumAtoms()
            rw.AddBond(idx, frag_root_idx, Chem.BondType.SINGLE)
            try:
                cand = rw.GetMol()
                Chem.SanitizeMol(cand)
                out.append(cand)
            except Exception:
                continue
    return out


def _insert_ch2_into_bonds(mol: Chem.Mol) -> List[Chem.Mol]:
    """Inserts a -CH2- unit into acyclic single bonds (C-C, C-O, C-N) for chain homologation."""
    out: List[Chem.Mol] = []
    for bond in mol.GetBonds():
        if not bond.IsInRing() and bond.GetBondType() == Chem.BondType.SINGLE:
            u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            rw = Chem.RWMol(mol)
            rw.RemoveBond(u, v)
            c_idx = rw.AddAtom(Chem.Atom(6))
            rw.AddBond(u, c_idx, Chem.BondType.SINGLE)
            rw.AddBond(c_idx, v, Chem.BondType.SINGLE)
            try:
                cand = rw.GetMol()
                Chem.SanitizeMol(cand)
                out.append(cand)
            except Exception:
                continue
    return out


def _attach_glycosyl_residue(
    mol: Chem.Mol,
    sugar_smiles: str,
    allowed_atomic_nums: Tuple[int, ...] = (6, 7, 8),
) -> List[Chem.Mol]:
    """Attach a dehydrated sugar residue at each available C/N/O-H site.

    The anomeric hydroxyl on the sugar is removed when forming the glycosidic
    bond. Keeping the intact monosaccharide would add H2O too much (+178.0477
    instead of a hexosyl residue's +162.0528 Da).
    """
    out: List[Chem.Mol] = []
    frag = Chem.MolFromSmiles(sugar_smiles)
    if frag is None or frag.GetNumAtoms() == 0:
        return out
    root = 0
    anomeric_oh = None
    for atom in frag.GetAtomWithIdx(root).GetNeighbors():
        if atom.GetAtomicNum() == 8 and atom.GetDegree() == 1 and atom.GetTotalNumHs() >= 1:
            anomeric_oh = atom.GetIdx()
            break
    if anomeric_oh is None:
        return out
    frag_rw = Chem.RWMol(frag)
    frag_rw.RemoveAtom(anomeric_oh)
    frag = frag_rw.GetMol()
    try:
        Chem.SanitizeMol(frag)
    except Exception:
        return out

    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() not in allowed_atomic_nums or atom.GetTotalNumHs() < 1:
            continue
        combo = Chem.CombineMols(mol, frag)
        rw = Chem.RWMol(combo)
        rw.AddBond(atom.GetIdx(), mol.GetNumAtoms() + root, Chem.BondType.SINGLE)
        try:
            product = rw.GetMol()
            Chem.SanitizeMol(product)
            out.append(product)
        except Exception:
            continue
    return out


def _delete_terminal_group(
    mol: Chem.Mol,
    terminal_atomic_num: int,
    parent_atomic_nums: Tuple[int, ...] = (6, 7, 8, 16),
) -> List[Chem.Mol]:
    """Removes a degree-1 heavy atom (e.g. -CH3 or -OH) attached via a single bond."""
    out: List[Chem.Mol] = []
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == terminal_atomic_num and atom.GetDegree() == 1:
            nbr = atom.GetNeighbors()[0]
            bond = mol.GetBondBetweenAtoms(atom.GetIdx(), nbr.GetIdx())
            if bond.GetBondType() == Chem.BondType.SINGLE and nbr.GetAtomicNum() in parent_atomic_nums:
                rw = Chem.RWMol(mol)
                rw.RemoveAtom(atom.GetIdx())
                try:
                    cand = rw.GetMol()
                    Chem.SanitizeMol(cand)
                    out.append(cand)
                except Exception:
                    continue
    return out


def _apply_smarts_reactions(mol: Chem.Mol, smarts_list: List[str]) -> List[Chem.Mol]:
    """Applies a list of RDKit Reaction SMARTS and collects sanitized 1-component products."""
    out: List[Chem.Mol] = []
    for rxn_smarts in smarts_list:
        rxn = AllChem.ReactionFromSmarts(rxn_smarts)
        for prods in rxn.RunReactants((mol,)):
            for p in prods:
                try:
                    Chem.SanitizeMol(p)
                    if len(Chem.GetMolFrags(p)) == 1:
                        out.append(p)
                except Exception:
                    continue
    return out


def apply_shift_operation(mol: Chem.Mol, op_type: str) -> List[Chem.Mol]:
    """Dispatches a seed molecule and shift operation to generate all regioisomers."""
    if op_type == "add_CH2":
        # Methylation on C, N, O, S + chain homologation + epoxide/cyclopropane on C=C
        cands = _attach_fragment_to_heavy_atoms(mol, "C", (6, 7, 8, 16))
        cands.extend(_insert_ch2_into_bonds(mol))
        return cands

    if op_type == "add_O":
        # C-H hydroxylation + epoxidation of alkenes + N-oxidation / S-oxidation
        cands = _attach_fragment_to_heavy_atoms(mol, "O", (6, 7))
        cands.extend(_apply_smarts_reactions(mol, [
            "[C:1]=[C:2]>>[C:1]1[O][C:2]1",          # Alkene -> Epoxide
            "[#6:1]-[O:2]-[H]>>[#6:1]-[O:2]-O",      # Peroxide (rare, filtered if unstable)
        ]))
        return cands

    if op_type == "add_H2":
        # Hydrogenate C=C, C=O, or C=N double bonds
        return _apply_smarts_reactions(mol, [
            "[#6:1]=[#6:2]>>[#6:1]-[#6:2]",
            "[#6:1]=[#8:2]>>[#6:1]-[#8:2]",
            "[#6:1]=[#7:2]>>[#6:1]-[#7:2]",
        ])

    if op_type == "del_H2":
        # Desaturate C-C -> C=C or oxidize CH-OH -> C=O
        return _apply_smarts_reactions(mol, [
            "[#6;H1,H2,H3:1]-[#6;H1,H2,H3:2]>>[#6:1]=[#6:2]",
            "[#6;H1,H2:1]-[O;H1:2]>>[#6:1]=[O:2]",
        ])

    if op_type == "add_CH2O":
        # Add -OCH3 or -CH2OH to C, N, O
        cands = _attach_fragment_to_heavy_atoms(mol, "OC", (6,))
        cands.extend(_attach_fragment_to_heavy_atoms(mol, "CO", (6, 7, 8)))
        return cands

    if op_type == "add_acetyl":
        # Acetylate -OH, -NH, or aromatic/aliphatic C-H
        return _attach_fragment_to_heavy_atoms(mol, "C(=O)C", (8, 7, 6))

    if op_type == "add_formyl":
        return _attach_fragment_to_heavy_atoms(mol, "C=O", (8, 7, 6))

    if op_type == "add_carboxyl":
        return _attach_fragment_to_heavy_atoms(mol, "C(=O)O", (6, 7))

    if op_type == "add_C2H4":
        # One-step ethylation. Two independent methylations are a two-edit
        # combinatorial expansion and are intentionally outside this V1 rule.
        return _attach_fragment_to_heavy_atoms(mol, "CC", (6, 7, 8))

    if op_type == "add_prenyl":
        # O-, N-, or C-prenylation (-CH2-CH=C(CH3)2)
        return _attach_fragment_to_heavy_atoms(mol, "CC=C(C)C", (6, 7, 8))

    if op_type == "add_hexose":
        # Attach a hexosyl residue (C6H10O5; +162.0528 Da), not free hexose.
        return _attach_glycosyl_residue(mol, "C1(O)C(O)C(O)C(O)C(CO)O1", (8, 7, 6))

    if op_type == "add_deoxyhexose":
        # Attach a deoxyhexosyl residue (C6H10O4; +146.0579 Da).
        return _attach_glycosyl_residue(mol, "C1(O)C(O)C(O)C(O)C(C)O1", (8, 7, 6))

    if op_type == "add_pentose":
        # Attach a pentosyl residue (C5H8O4; +132.0423 Da).
        return _attach_glycosyl_residue(mol, "C1(O)C(O)C(O)C(O)CO1", (8, 7, 6))

    if op_type == "add_H2O":
        # Hydrate C=C or hydrolyze lactone/ester/amide rings
        return _apply_smarts_reactions(mol, [
            "[#6:1]=[#6:2]>>[#6:1](O)-[#6:2]",
            "[#6:1](=[O:2])-[O:3]-[#6:4]>>[#6:1](=[O:2])O.[#6:4]-[O:3]",
            "[C;R:1](=[O:2])-[O;R:3]-[C;R:4]>>[C:1](=[O:2])O-[C:4]-[O:3]",
        ])

    if op_type == "del_CH2":
        return _delete_terminal_group(mol, terminal_atomic_num=6, parent_atomic_nums=(6, 7, 8, 16))

    if op_type == "del_O":
        return _delete_terminal_group(mol, terminal_atomic_num=8, parent_atomic_nums=(6, 7))

    if op_type == "del_CH2O":
        # Remove -OCH3 or -CH2OH group
        return _apply_smarts_reactions(mol, [
            "[#6:1]-[O;D2]-[C;H3]>>[#6:1]",
            "[#6:1]-[C;H2]-[O;H1]>>[#6:1]",
        ])

    if op_type == "del_acetyl":
        # Cleave O-acetyl or N-acetyl -> -OH / -NH
        return _apply_smarts_reactions(mol, [
            "[#8,#7:1]-[C;D3](=[O;D1])-[C;H3]>>[#8,#7:1]",
        ])

    if op_type == "del_H2O":
        # Dehydrate alcohol with adjacent C-H -> alkene
        return _apply_smarts_reactions(mol, [
            "[#6;H1,H2,H3:1]-[#6:2]-[O;H1]>>[#6:1]=[#6:2]",
        ])

    if op_type == "del_CO2":
        # Decarboxylate -COOH -> -H
        return _apply_smarts_reactions(mol, [
            "[#6:1]-[C;D3](=[O;D1])-[O;H1]>>[#6:1]",
        ])

    if op_type == "ox_CH2_to_CO":
        # Oxidize methylene -CH2- -> ketone/amide -C(=O)-
        return _apply_smarts_reactions(mol, [
            "[#6;H2:1]>>[#6:1]=O",
        ])

    if op_type == "add_F":
        return _attach_fragment_to_heavy_atoms(mol, "F", (6,))

    if op_type == "add_Cl":
        return _attach_fragment_to_heavy_atoms(mol, "Cl", (6,))

    if op_type == "swap_NH2_to_OH":
        return _apply_smarts_reactions(mol, [
            "[#6:1]-[N;H2]>>[#6:1]-O",
        ])

    return []


# ---------------------------------------------------------------------------
# End-to-End Class 3 Query Engine: Retrieve Seeds -> Mutate -> Filter +/-10 ppm
# ---------------------------------------------------------------------------

def retrieve_and_mutate_class3_candidates(
    query_spec_emb: np.ndarray,
    query_neutral_mass: float,
    seed_masses: np.ndarray,          # Sorted ascending (N_seeds,)
    seed_smiles: List[str],           # Parallel to seed_masses
    seed_ik14s: List[str],            # Parallel to seed_masses
    seed_embeddings: np.ndarray,      # L2-normalized V3 structure embeddings (N_seeds, D)
    top_k_seeds_per_shift: int = 5,
    top_m_total_seeds: int = 25,
    seed_mass_tol_ppm: float = 15.0,
    target_mass_tol_ppm: float = 10.0,
    forbidden_ik14s: Optional[Set[str]] = None,
) -> List[Dict]:
    """
    1. Searches `seed_masses` at all 24 biochemical shifts (M_seed = M_query - delta_mass).
    2. Scores matching seeds via V3 cosine similarity `query_spec_emb @ seed_embeddings[idx]`.
    3. Mutates the top `top_m_total_seeds` seeds via their matched biochemical rule.
    4. Filters mutated regioisomers to +/- `target_mass_tol_ppm` of `query_neutral_mass`
       and deduplicates by RDKit 2026.03.3 tautomer-canonicalized InChIKey14.
    """
    if forbidden_ik14s is None:
        forbidden_ik14s = set()

    # Step 1: Collect candidate (seed_idx, shift_rule, v3_seed_cosine) across all 24 shifts
    candidate_seeds: List[Tuple[float, int, MassShiftRule]] = []

    for rule in BIOCHEMICAL_SHIFTS:
        expected_seed_mass = query_neutral_mass - rule.delta_mass
        if expected_seed_mass <= 50.0:
            continue
        # Strict ppm window; a fixed Da floor would silently widen low-mass bins.
        tol_da = expected_seed_mass * seed_mass_tol_ppm * 1e-6
        lo = int(np.searchsorted(seed_masses, expected_seed_mass - tol_da, side="left"))
        hi = int(np.searchsorted(seed_masses, expected_seed_mass + tol_da, side="right"))
        if hi <= lo:
            continue

        # Filter out forbidden keys (e.g. deleted ground-truth or reserved holdout keys)
        valid_idxs = [i for i in range(lo, hi) if seed_ik14s[i] not in forbidden_ik14s]
        if not valid_idxs:
            continue

        # Score matching seeds with V3 Dual-Encoder cosine similarity
        scores = seed_embeddings[valid_idxs] @ query_spec_emb
        top_local = np.argsort(scores)[::-1][:top_k_seeds_per_shift]
        for loc_i in top_local:
            s_idx = valid_idxs[int(loc_i)]
            candidate_seeds.append((float(scores[int(loc_i)]), s_idx, rule))

    # Keep overall top M (seed, rule) pairs sorted by V3 analog cosine
    candidate_seeds.sort(key=lambda x: (-x[0], seed_ik14s[x[1]], x[2].name))
    # Keep at most one shift hypothesis per seed identity, so this cap really
    # means 25 distinct seed structures rather than 25 (seed, shift) pairs.
    selected_seeds = []
    seen_seed_keys = set()
    for candidate in candidate_seeds:
        seed_key = seed_ik14s[candidate[1]]
        if seed_key in seen_seed_keys:
            continue
        seen_seed_keys.add(seed_key)
        selected_seeds.append(candidate)
        if len(selected_seeds) >= top_m_total_seeds:
            break

    # Step 2: Mutate seeds and filter to exact target mass (+/- 10 ppm)
    target_tol_da = query_neutral_mass * target_mass_tol_ppm * 1e-6
    generated_by_ik14: Dict[str, Dict] = {}

    for seed_cos, s_idx, rule in selected_seeds:
        seed_mol = Chem.MolFromSmiles(seed_smiles[s_idx])
        if seed_mol is None:
            continue

        mutated_mols = apply_shift_operation(seed_mol, rule.op_type)
        for m_mol in mutated_mols:
            canon_res = canonicalize_to_ik14(m_mol)
            if canon_res is None:
                continue
            gen_ik14, gen_smi, gen_mass = canon_res

            # Verify exact monoisotopic mass conservation within +/- 10 ppm
            mass_err_da = abs(gen_mass - query_neutral_mass)
            if mass_err_da > target_tol_da:
                continue

            ppm_err = (mass_err_da / query_neutral_mass) * 1e6
            # Keep the highest-scoring seed provenance if the same isomer is reached twice
            if gen_ik14 not in generated_by_ik14 or seed_cos > generated_by_ik14[gen_ik14]["seed_v3_cosine"]:
                generated_by_ik14[gen_ik14] = {
                    "inchikey14": gen_ik14,
                    "smiles": gen_smi,
                    "exact_mass": gen_mass,
                    "ppm_error": ppm_err,
                    "shift_rule": rule.name,
                    "seed_inchikey14": seed_ik14s[s_idx],
                    "seed_smiles": seed_smiles[s_idx],
                    "seed_v3_cosine": seed_cos,
                }

    return list(generated_by_ik14.values())
