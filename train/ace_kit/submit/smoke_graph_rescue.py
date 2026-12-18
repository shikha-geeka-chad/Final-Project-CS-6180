"""Exercise generated code on the actual v12b commit rows, never hidden labels."""
import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pandas as pd

from build_mass_rescue import ASSETS, BRIDGE_NAME, GRAPH_NAME, HERE
from prepare_measured_replay import BENCH, OUT, PANELS, ROOT
from replay_pubchem import BASE, TIER


def verify_bridge(apply):
    """Recompute the packaged competition path on temporary, unshielded proxy lists."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    import ace_v6_ext
    from ace_guarded import graph_bridge
    from src.metric import canonicalize_smiles_to_ik14

    rng = np.random.default_rng(1226)
    candidates = pd.read_parquet(OUT / "pubchem_distinct.parquet")
    data = candidates.merge(pd.read_parquet(OUT / "pubchem_distinct_graph.parquet"),
                            on=["row", "molecule_id", "smiles"], validate="one_to_one")
    full = pd.read_parquet(OUT / "closed_top25.parquet")
    sets = full.groupby("molecule_id", sort=False)
    matched = set(data.molecule_id) & set(full.molecule_id)
    ids = list(rng.choice(sorted(matched), size=160, replace=False))
    state = {}
    with np.load(OUT / "oof_logits.npz") as pred:
        ix = pd.Index(pred["ids"]).get_indexer(ids)
        assert (ix >= 0).all()
        for key, family in zip(("s2", "ul", "dr"), ("spec2fp", "ultrams", "dreams")):
            state[f"z_{key}_cal"] = dict(zip(ids, pred[family][ix], strict=True))
        fpnet = pred["fpnet"][ix]
    df = pd.concat([pd.read_parquet(BENCH / f"{p}.parquet") for p in PANELS])
    df = df[df.molecule_id.isin(ids)]
    state["mol_mass"] = ace_v6_ext.compute_query_mol_masses(df)
    # The catalog key can differ after re-canonicalizing the exact SMILES
    # that went through CSV. Compare the submission strings under the metric.
    selected = full[full.molecule_id.isin(ids)].copy()
    source = list(selected.canon_smiles.unique())
    with ProcessPoolExecutor(12, mp_context=mp.get_context("fork")) as pool:
        mapping = dict(zip(source, (v[0] for v in pool.map(canonicalize_smiles_to_ik14, source,
                                                           chunksize=4)), strict=True))
    selected["key"] = selected.canon_smiles.map(mapping)
    previous = selected.groupby("molecule_id").key.agg(list)
    expected = {}
    for m, g in data[data.molecule_id.isin(ids)].sort_values("rank").groupby("molecule_id"):
        expected[m] = graph_bridge(previous[m], g.canon_ik14.tolist(), g.harv_score.to_numpy(),
                                   g.fc2.to_numpy(), 0., g["pop"].to_numpy())
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        df.to_parquet(work / "spectra.parquet", index=False)
        np.savez(work / "analog_logits.npz", keys=ids, ab=fpnet, f0=np.zeros_like(fpnet))
        pd.DataFrame({"molecule_id": ids, "library_max": 0.}).to_parquet(
            work / "frozen_candidate_evidence.parquet", index=False)
        sets.canon_smiles.agg(";".join).loc[ids].rename("smiles").reset_index().to_csv(
            work / "submission.csv", index=False)
        audit = apply(work, state, {}, True, 1200, ASSETS, work / "spectra.parquet", bridge=True)
        actual = pd.read_csv(work / "submission.csv")
        assert len(actual) == len(ids) and set(actual.molecule_id) == set(expected)
        mismatches = []
        for row in actual.itertuples():
            keys = [mapping[s] if s in mapping else canonicalize_smiles_to_ik14(s)[0]
                    for s in row.smiles.split(";")]
            assert all(keys) and len(keys) == len(set(keys)) <= 25
            if keys != expected[row.molecule_id]:
                mismatches.append(row.molecule_id)
                print("Difference", row.molecule_id, [(i, a, b) for i, (a, b) in
                      enumerate(zip(keys, expected[row.molecule_id])) if a != b])
        audit["replay_mismatches"] = mismatches
        (OUT / "bridge_parity.json").write_text(json.dumps(audit, indent=2))
        print("Parity", len(ids) - len(mismatches), "/", len(ids), "changes", len(audit["changed"]),
              "top changes", len(audit["rank1_changes"]))
        assert not mismatches and audit["changed"]


def main():
    import ace_v6_ext

    os.environ.update(CASMI_POP_DIR=str(BASE), CASMI_PC_DIR=str(TIER))
    parser = argparse.ArgumentParser()
    parser.add_argument("--bridge", action="store_true")
    parser.add_argument("--parity", action="store_true")
    args = parser.parse_args()
    name = BRIDGE_NAME if args.bridge or args.parity else GRAPH_NAME
    notebook = HERE / "build" / name / (name + ".ipynb")
    src = "".join(json.loads(notebook.read_text())["cells"][-2]["source"])
    ns = {}
    exec(src.split("_rescue_live =")[0], ns)
    apply = ns["_rescue_ns"]["apply_rescue"]
    if args.parity:
        return verify_bridge(apply)
    test = ROOT / "data/test.parquet"
    state = {"mol_mass": ace_v6_ext.compute_query_mol_masses(pd.read_parquet(test))}
    with np.load(OUT / "v12b_smoke.npz") as predictions:
        for key, family in zip(("s2", "ul", "dr"), ("spec2fp", "ultrams", "dreams")):
            state[f"z_{key}_cal"] = dict(zip(predictions["ids"], predictions[family], strict=True))
    base = HERE / "v12b_commit_output"
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for name in ("submission.csv", "analog_logits.npz", "frozen_candidate_evidence.parquet"):
            shutil.copy2(base / name, work / name)
        actual = pd.read_csv(work / "submission.csv")
        count = int(actual.smiles.str.contains(";").sum())
        result = apply(work, state, {}, False, 180, ASSETS, test, bridge=args.bridge)
        assert count > 0 and count == result["graph_scored"] == result["n_mols_scanned"]
        assert (base / "submission.csv").read_bytes() == (work / "submission.csv").read_bytes()
        result["unchanged_commit_csv"] = True
        out = "bridge_smoke.json" if args.bridge else "graph_smoke.json"
        (OUT / out).write_text(json.dumps(result, indent=2) + "\n")
        print(result)


if __name__ == "__main__":
    main()
