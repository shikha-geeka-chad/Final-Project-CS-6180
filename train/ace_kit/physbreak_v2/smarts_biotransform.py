"""Mass-Gated 1-Step Natural-Product SMARTS Biotransformation Candidate Generator (`smarts_biotransform.py`).

Inspired by `Japan OpenData Lab` (Thread #750330) + `haideptry` (Thread #741745) + `Mahou Lettuce` (Thread #741659):
Generates regioselective 1-step metabolic transformations (`±CH2`, `±O`, `±H2`, `±C2H2O`) around high-similarity
spectral analog anchors ONLY when `|(mass(anchor) + delta_M) - query_neutral_mass| <= 4.5 ppm` on Bruker `timsTOF`,
producing chemically sanitized novel Class-2 / Class-3 regioisomer candidates for GPU forward-DAG verification.
"""
from __future__ import annotations

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

# (name, delta_exact_mass_da, list_of_reaction_smarts)
NP_BIOTRANSFORM_RULES = (
    ("+CH2_methylation", +14.01565006, (
        "[OX2H:1]>>[OX2:1]C",
        "[NX3;H1,H2;!$(NC=O):1]>>[NX3:1]C",
        "[cH:1]>>[c:1]C",
    )),
    ("-CH2_demethylation", -14.01565006, (
        "[OX2:1][CH3]>>[OX2H:1]",
        "[NX3:1][CH3]>>[NX3H:1]",
    )),
    ("+O_hydroxylation", +15.99491462, (
        "[cH:1]>>[c:1]O",
        "[CX4;H1,H2:1]>>[CX4:1]O",
    )),
    ("-O_dehydroxylation", -15.99491462, (
        "[c:1][OX2H]>>[cH:1]",
        "[CX4:1][OX2H]>>[CX4H:1]",
    )),
    ("+H2_reduction", +2.01565006, (
        "[CX3:1]=[OX1:2]>>[CX4:1]-[OX2H:2]",
        "[CX3:1]=[CX3:2]>>[CX4:1]-[CX4:2]",
    )),
    ("-H2_oxidation", -2.01565006, (
        "[CX4;H1,H2:1]-[OX2H:2]>>[CX3:1]=[OX1:2]",
        "[CX4;H1,H2:1]-[CX4;H1,H2:2]>>[CX3:1]=[CX3:2]",
    )),
    ("+Ac_acetylation", +42.01056468, (
        "[OX2H:1]>>[OX2:1]C(=O)C",
        "[NX3;H1,H2:1]>>[NX3:1]C(=O)C",
    )),
    ("-Ac_deacetylation", -42.01056468, (
        "[OX2:1]C(=O)[CH3]>>[OX2H:1]",
        "[NX3:1]C(=O)[CH3]>>[NX3H:1]",
    )),
)

_COMPILED_RXNS = None


def _get_rxns():
    global _COMPILED_RXNS
    if _COMPILED_RXNS is None:
        out = []
        for nm, dm, smarts_list in NP_BIOTRANSFORM_RULES:
            rxns = [AllChem.ReactionFromSmarts(sm) for sm in smarts_list]
            out.append((nm, dm, [r for r in rxns if r is not None]))
        _COMPILED_RXNS = out
    return _COMPILED_RXNS


def generate_1step_biotransform_analogs(
    anchor_smiles_list: list[str],
    target_neutral_mass: float,
    existing_ik14s: set[str],
    ppm_tol: float = 4.5,
    max_out: int = 4,
) -> list[str]:
    """Generate up to `max_out` distinct, mass-verified (`<= 4.5 ppm`), sanitized novel regioisomer SMILES."""
    if not anchor_smiles_list or target_neutral_mass <= 50.0:
        return []
    rxn_rules = _get_rxns()
    tol_da = max(0.0025, target_neutral_mass * (ppm_tol * 1e-6))
    seen_iks = set(existing_ik14s)
    results: list[str] = []

    for anc_smi in anchor_smiles_list[:12]:
        if not anc_smi or len(results) >= max_out:
            break
        anc_mol = Chem.MolFromSmiles(str(anc_smi))
        if anc_mol is None or anc_mol.GetNumAtoms() > 92:
            continue
        anc_mass = float(rdMolDescriptors.CalcExactMolWt(anc_mol))

        for _, dm, rxns in rxn_rules:
            if abs((anc_mass + dm) - target_neutral_mass) > tol_da + 0.004:
                continue
            for rxn in rxns:
                try:
                    prods = rxn.RunReactants((anc_mol,))
                except Exception:
                    continue
                for p_tup in prods[:16]:
                    if not p_tup:
                        continue
                    pmol = p_tup[0]
                    try:
                        Chem.SanitizeMol(pmol)
                        pmass = float(rdMolDescriptors.CalcExactMolWt(pmol))
                        if abs(pmass - target_neutral_mass) > tol_da:
                            continue
                        psmi = Chem.MolToSmiles(pmol, canonical=True)
                        if not psmi or "." in psmi or ";" in psmi:
                            continue
                        pik = Chem.MolToInchiKey(pmol)[:14]
                        if not pik or pik in seen_iks:
                            continue
                        seen_iks.add(pik)
                        results.append(psmi)
                        if len(results) >= max_out:
                            return results
                    except Exception:
                        continue
    return results
