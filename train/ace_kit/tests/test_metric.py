"""Unit tests for /workspace/casmi26/src/metric.py against official CASMI 2026 metric."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "/workspace/casmi26/src")
import metric


def load_official_metric_module():
    """Exec the exact official Kaggle metric notebook cell in an isolated namespace."""
    nb_path = Path("/workspace/casmi26/notebooks/metric_casmi-mean-reciprocal-rank/casmi-mean-reciprocal-rank.ipynb")
    nb = json.loads(nb_path.read_text())
    src = nb["cells"][0]["source"]
    code = "".join(src) if isinstance(src, list) else src
    ns: dict = {}
    exec(compile(code, str(nb_path), "exec"), ns)
    ns["install_dependencies"]()
    return ns


def test_stereo_tautomer_regression():
    # Official regression test: stereo centre pins enone double bond if not stripped before TautomerEnumerator
    s1 = "C=C(C)C1CCC2CCC(=O)C=C2C1"
    s2 = "C=C(C)[C@@H]1CCC2CCC(=O)C=C2C1"
    ik1, cs1 = metric.canonicalize_smiles_to_ik14(s1)
    ik2, cs2 = metric.canonicalize_smiles_to_ik14(s2)
    assert ik1 is not None and len(ik1) == 14
    assert ik1 == ik2, f"Stereo/tautomer mismatch: {ik1} vs {ik2}"
    assert cs1 == cs2

    # Amino acid enantiomers & stripped stereo
    ik_l, _ = metric.canonicalize_smiles_to_ik14("C[C@H](N)C(=O)O")
    ik_d, _ = metric.canonicalize_smiles_to_ik14("C[C@@H](N)C(=O)O")
    ik_flat, _ = metric.canonicalize_smiles_to_ik14("CC(N)C(=O)O")
    assert ik_l == ik_d == ik_flat

    # E/Z geometric isomers
    ik_e, _ = metric.canonicalize_smiles_to_ik14("C/C=C/C")
    ik_z, _ = metric.canonicalize_smiles_to_ik14("C/C=C\\C")
    assert ik_e == ik_z


def test_tautomers_and_heavy_atom_gate():
    # 2-pyridone vs 2-hydroxypyridine tautomer pair
    ik_keto, _ = metric.canonicalize_smiles_to_ik14("O=c1cccc[nH]1")
    ik_enol, _ = metric.canonicalize_smiles_to_ik14("Oc1ccccn1")
    assert ik_keto == ik_enol and ik_keto is not None
    assert metric.heavy_atom_composition("O=c1cccc[nH]1") == metric.heavy_atom_composition("Oc1ccccn1")

    # Keto-enol tautomerism (acetylacetone)
    ik_a, _ = metric.canonicalize_smiles_to_ik14("CC(=O)CC(=O)C")
    ik_b, _ = metric.canonicalize_smiles_to_ik14("CC(=O)/C=C(/O)C")
    assert ik_a == ik_b and ik_a is not None

    # Zwitterion vs neutral protomer: differ in charge/H, SAME heavy-atom composition, SAME ik14!
    gly_neutral = "NCC(=O)O"
    gly_zwit = "[NH3+]CC(=O)[O-]"
    assert metric.heavy_atom_composition(gly_neutral) == metric.heavy_atom_composition(gly_zwit)
    assert metric.canonicalize_smiles_to_ik14(gly_neutral)[0] == metric.canonicalize_smiles_to_ik14(gly_zwit)[0]

    # Different heavy-atom composition must fail gate
    assert metric.heavy_atom_composition("CCO") != metric.heavy_atom_composition("CC(=O)O")


def test_invalid_smiles_and_deduplication():
    for bad in ["", "not_a_smiles", "C(C)(C)(C)(C)C", None, 12345]:
        assert metric.canonicalize_smiles_to_ik14(bad) == (None, None)  # type: ignore[arg-type]
        assert metric.heavy_atom_composition(bad) is None  # type: ignore[arg-type]

    raw = [
        "not_a_smiles",
        "O=c1cccc[nH]1",       # tautomer A
        "Oc1ccccn1",           # tautomer B (duplicate ik14 of A)
        "C[C@H](N)C(=O)O",     # L-alanine
        "C[C@@H](N)C(=O)O",    # D-alanine (duplicate ik14)
        "CCO",
        "c1ccccc1",
    ]
    dedup = metric.deduplicate_predictions(raw, top_k=25)
    assert dedup == ["O=c1cccc[nH]1", "C[C@H](N)C(=O)O", "CCO", "c1ccccc1"]

    dedup_2 = metric.deduplicate_predictions(raw, top_k=2)
    assert dedup_2 == ["O=c1cccc[nH]1", "C[C@H](N)C(=O)O"]


def test_mrr_and_strata_and_official_parity():
    official = load_official_metric_module()

    solution = pd.DataFrame({
        "molecule_id": ["m_1", "m_2", "m_3", "m_4", "m_5"],
        "smiles": [
            "CCO",
            "C=C(C)C1CCC2CCC(=O)C=C2C1",
            "O=c1cccc[nH]1",
            "C[C@H](N)C(=O)O",
            "c1ccccc1",
        ],
    })
    # m_1: rank 1 (1.0)
    # m_2: rank 2 with stereo/tautomer variant (0.5); rank 1 is invalid SMILES (must consume rank 1!)
    # m_3: rank 3 with tautomer variant (1/3); ranks 1-2 are duplicates of wrong molecule
    # m_4: rank 5 with flat enantiomer (0.2)
    # m_5: miss (0.0)
    submission = pd.DataFrame({
        "molecule_id": ["m_1", "m_2", "m_3", "m_4", "m_5"],
        "smiles": [
            "CCO;CC(=O)O",
            "INVALID_SMI;C=C(C)[C@@H]1CCC2CCC(=O)C=C2C1",
            "CCO;CCO;Oc1ccccn1;O=c1cccc[nH]1",
            "CCO;CCC;CCCC;CCCCC;CC(N)C(=O)O",
            "CCO;CC(=O)O",
        ],
    })

    off_score = official["score"](solution, submission, "molecule_id", max_rank=25)
    our_score = metric.score_official(solution, submission, "molecule_id", max_rank=25)
    expected = (1.0 + 0.5 + 1.0 / 3.0 + 0.2 + 0.0) / 5.0
    assert np.isclose(off_score, expected, atol=1e-12)
    assert np.isclose(our_score, off_score, atol=1e-12)

    # Check compute_mrr_at_25 parity + Hit@k + strata
    true_ik14 = {
        mid: metric.canonicalize_smiles_to_ik14(smi)[0]
        for mid, smi in zip(solution["molecule_id"], solution["smiles"])
    }
    true_gate = {
        mid: metric.heavy_atom_composition(smi)
        for mid, smi in zip(solution["molecule_id"], solution["smiles"])
    }
    pred_dict = dict(zip(submission["molecule_id"], submission["smiles"]))
    strata = {
        "mode": {"m_1": "pos_only", "m_2": "dual_mode", "m_3": "neg_only", "m_4": "dual_mode", "m_5": "pos_only"},
        "class": {"m_1": "Class 1", "m_2": "Class 2", "m_3": "Class 2", "m_4": "Class 3", "m_5": "Class 3"},
    }
    res = metric.compute_mrr_at_25(
        pred_dict,
        true_ik14,
        strata=strata,
        true_heavy_atom_dict=true_gate,
    )
    assert np.isclose(res["mrr_at_25"], off_score, atol=1e-12)
    assert np.isclose(res["hit_at_1"], 1 / 5)
    assert np.isclose(res["hit_at_3"], 3 / 5)
    assert np.isclose(res["hit_at_5"], 4 / 5)
    assert np.isclose(res["hit_at_10"], 4 / 5)
    assert np.isclose(res["hit_at_25"], 4 / 5)
    assert res["strata"]["mode"]["dual_mode"]["n"] == 2
    assert np.isclose(res["strata"]["mode"]["dual_mode"]["mrr_at_25"], (0.5 + 0.2) / 2.0)
    assert np.isclose(res["strata"]["class"]["Class 1"]["mrr_at_25"], 1.0)
    assert np.isclose(res["strata"]["class"]["Class 3"]["mrr_at_25"], 0.1)

    # Validation error checks matching official notebook
    try:
        metric.score_official(
            solution,
            pd.DataFrame({"molecule_id": ["m_1", "m_1"], "smiles": ["CCO", "CCO"]}),
        )
        raise AssertionError("Should have raised ParticipantVisibleError for duplicate molecule_id")
    except metric.ParticipantVisibleError:
        pass

    try:
        metric.score_official(
            solution,
            pd.DataFrame({"molecule_id": ["m_1"], "smiles": [";".join(["CCO"] * 26)]}),
            max_rank=25,
        )
        raise AssertionError("Should have raised ParticipantVisibleError for >25 guesses")
    except metric.ParticipantVisibleError:
        pass


def test_multiprocessing_batch():
    smiles = [
        "CCO",
        "O=c1cccc[nH]1",
        "Oc1ccccn1",
        "C=C(C)C1CCC2CCC(=O)C=C2C1",
        "C=C(C)[C@@H]1CCC2CCC(=O)C=C2C1",
        "INVALID",
        "C[C@H](N)C(=O)O",
    ] * 400  # 2800 items -> triggers multiprocessing path
    seq = [metric.canonicalize_smiles_to_ik14(s) for s in smiles[:7]] * 400
    par = metric.canonicalize_smiles_batch(smiles, n_workers=4, chunksize=200)
    assert par == seq


if __name__ == "__main__":
    test_stereo_tautomer_regression()
    test_tautomers_and_heavy_atom_gate()
    test_invalid_smiles_and_deduplication()
    test_mrr_and_strata_and_official_parity()
    test_multiprocessing_batch()
    print("ALL METRIC UNIT TESTS PASSED!")
