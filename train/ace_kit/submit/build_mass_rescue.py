"""Build local v12b challengers. Uploading a chosen build is a separate step."""
import base64
import inspect
import json
import lzma
from pathlib import Path
import shutil

from ace_guarded import graph_bridge, graph_challenge, graph_harvest_order, pack_spectra, rescue_second, z
from ace_v14_ext import distinct_hit_indices, mass_adjusted_scores, scan_pubchem_fpi_readonly_v14b

HERE = Path(__file__).resolve().parent
BASE = HERE / "build/casmi26-ace-v12b"
NAME = "casmi26-ace-mass-rescue"
GRAPH_NAME = "casmi26-ace-graph-rescue"
BRIDGE_NAME = "casmi26-ace-graph-bridge"
ASSETS = HERE / "build/casmi26-ace-fc2-replay"


def graph_scores(results, spectra_file, model_dir):
    import sys
    from pathlib import Path
    import pandas as pd
    import numpy as np

    sys.path.insert(0, str(model_dir))
    import ace_fragcross_v2_ext as fc
    model, info = fc.load_fragcross_v2_fold(Path(model_dir) / "ace_v15_fragcross_v2_fold0_fp16.pt")
    assert info["fold"] == 0 and info["meta"]["train_heldout_ik14_overlap"] == 0
    spectra = pack_spectra(pd.read_parquet(spectra_file))
    mids = list(results)
    if not mids:
        return {}
    sets = [[e["smiles"] for e in results[m]] for m in mids]
    scores, _ = fc.score_queries_fragcross_v2(
        [model], [spectra[m] for m in mids], sets,
        n_rdkit_workers=1, graph_bs=512, q_bs=16)
    if len(scores) != len(sets) or any(len(x) != len(s) or not np.isfinite(x).all()
                                       for x, s in zip(scores, sets)):
        raise ValueError("Missing or nonfinite graph scores")
    return dict(zip(mids, scores))


def apply_rescue(work, state, lib_max, rerun, budget, graph_assets=None, spectra_file=None, bridge=False):
    import json
    import time
    from functools import lru_cache
    from pathlib import Path

    import ace_v9_ext
    import numpy as np
    import pandas as pd
    from rdkit import Chem
    from rdkit.Chem.MolStandardize import rdMolStandardize

    started = time.monotonic()
    enumerator = rdMolStandardize.TautomerEnumerator()

    @lru_cache(None)
    def canonical(s):
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            return None
        Chem.RemoveStereochemistry(mol)
        return Chem.MolToInchiKey(enumerator.Canonicalize(mol))[:14]

    root = Path(work)
    sub = root / "submission.csv"
    df = pd.read_csv(sub, dtype=str, keep_default_na=False)
    assert df.molecule_id.is_unique
    frame = pd.read_parquet(root / "frozen_candidate_evidence.parquet",
                            columns=["molecule_id", "library_max"])
    lib = frame.groupby("molecule_id").library_max.max().to_dict()
    for k, v in lib_max.items():
        lib[k] = max(lib.get(k, 0.), float(v))
    masses = state["mol_mass"]
    logits = [state[z] for z in ("z_s2_cal", "z_ul_cal", "z_dr_cal")]
    logits.append(ace_v9_ext.load_fpnet_analog_logits(root))
    # Commit rows are drawn from the public library and may all be shielded.
    # Exercise the full scanner on them but keep every protection at decision time.
    ids = [m for m, smiles in zip(df.molecule_id, df.smiles)
           if m in masses and (lib.get(m, 1.) < .8 if rerun else ";" in smiles)
           and all(m in z and np.isfinite(z[m]).all() and np.shape(z[m]) == (10226,)
                   and np.std(z[m]) > 1e-6 for z in logits)]
    reserve = 480 if graph_assets and rerun else 0
    if not ids or budget < 30 + reserve:
        return {"status": "no_eligible_queries_or_budget", "changed": []}
    results, audit = scan_pubchem_fpi_readonly_v14b(
        ids, masses, *logits, top_k_per_mol=40, max_seconds=budget - reserve,
        mass_adjusted=True, distinct_keys=True)
    if audit["status"] != "ok" or audit["n_mols_scanned"] + audit["n_mols_empty_window"] != len(ids):
        raise RuntimeError(audit)
    scores = graph_scores(results, spectra_file, graph_assets) if graph_assets else {}
    changed, rank1_changes = [], []
    for i, m in enumerate(df.molecule_id):
        if rerun and time.monotonic() - started > budget:
            # No partial deployment: submission.csv has not been touched yet.
            return {"status": "time_limit_preserved_original", "changed": []}
        entries = results.get(m, [])
        if len(entries) < 2:
            continue
        original = df.at[i, "smiles"].split(";")
        if not all(original):
            continue
        harvest = [e["harv_score"] for e in entries]
        if graph_assets:
            graph = scores[m]
            if not bridge and graph_harvest_order(harvest, graph)[0] != np.argmax(graph):
                continue
            if bridge:
                incumbent = canonical(original[0])
                ckeys = []
                for entry in entries:
                    ckeys.append(canonical(entry["smiles"]))
                    if ckeys[-1] == incumbent and entry["pop"] >= 10. and incumbent not in ckeys[:-1]:
                        break
                if len(ckeys) != len(entries) or incumbent not in ckeys:
                    continue
            else:
                ckeys = [canonical(e["smiles"]) for e in entries]
            keys = [canonical(s) for s in original]
            if bridge:
                proposed = graph_bridge(keys, ckeys, harvest, graph, lib.get(m, 1.),
                                        [e["pop"] for e in entries])
            else:
                proposed = graph_challenge(keys, ckeys, harvest, graph, lib.get(m, 1.))
            if proposed == keys:
                continue
            by_key = dict(zip(keys, original))
            for k, e in zip(ckeys, entries):
                by_key.setdefault(k, e["smiles"])
            new = [by_key[k] for k in proposed]
        else:
            if harvest[0] - harvest[1] < .5:
                continue
            challenger = entries[0]["smiles"]
            keys = [canonical(s) for s in original]
            proposed = rescue_second(keys, canonical(challenger), harvest, lib.get(m, 1.))
            new = [original[0], challenger, *original[1:24]]
        if proposed != keys:
            assert all(s and ";" not in s for s in new)
            assert [canonical(s) for s in new] == proposed and len(new) <= 25
            if keys[0] != proposed[0]:
                rank1_changes.append(m)
            df.at[i, "smiles"] = ";".join(new)
            changed.append(m)
    audit.update(changed=changed, rerun=rerun, eligible=sum(lib.get(m, 1.) < .8 for m in ids),
                 graph_scored=len(scores), rank1_changes=rank1_changes, bridge=bridge,
                 total_seconds=round(time.monotonic() - started, 2))
    (root / "mass_rescue_audit.json").write_text(json.dumps(audit, indent=2))
    if changed and rerun:
        tmp = root / "mass_rescue.tmp"
        df.to_csv(tmp, index=False)
        tmp.replace(sub)
    return audit


def stage_assets(owner):
    ASSETS.mkdir(exist_ok=True)
    root = HERE.parent
    for path in [HERE / "ace_fragcross_ext.py",
                 root / "checkpoints/ace_v15_fragcross_v2/fold0/ace_v15_fragcross_v2_fold0_fp16.pt"]:
        shutil.copy2(path, ASSETS / path.name)
    code = (root / "research_v15/ace_fragcross_v2_ext.py").read_text()
    (ASSETS / "ace_fragcross_v2_ext.py").write_text(
        code.replace('sys.path.insert(0, "/workspace/casmi26/submit")', ""))
    info = dict(id=owner + "/" + ASSETS.name, title=ASSETS.name,
                licenses=[{"name": "other"}])
    (ASSETS / "dataset-metadata.json").write_text(json.dumps(info, indent=2) + "\n")
    return info["id"]


def build(graph=False, bridge=False):
    if bridge and not graph:
        raise ValueError("Bridge requires the graph checkpoint")
    name = BRIDGE_NAME if bridge else GRAPH_NAME if graph else NAME
    meta = json.loads((BASE / "kernel-metadata.json").read_text())
    nb = json.loads((BASE / meta["code_file"]).read_text())
    assert len(nb["cells"]) == 55 and "000-v66ag-proof" in "".join(nb["cells"][-1]["source"])
    payload = "from __future__ import annotations\nimport math, os, time, numpy as np\n"
    payload += "HIGH_MASS_THRESHOLD_DA = 550.0\nFP_SELECTED_BITS = 10226\n"
    if graph:
        meta["dataset_sources"].append(stage_assets(meta["id"].split("/")[0]))
    for fn in (distinct_hit_indices, mass_adjusted_scores, scan_pubchem_fpi_readonly_v14b,
               rescue_second, z, graph_harvest_order, graph_challenge, graph_bridge, pack_spectra,
               graph_scores, apply_rescue):
        payload += inspect.getsource(fn) + "\n"
    compile(payload, "<rescue>", "exec")
    encoded = base64.b85encode(lzma.compress(payload.encode())).decode()
    source = f"""# Measured PubChem rescue: commit is dry-run only. Graph challenge: {graph}.
import time as _rescue_time
from pathlib import Path as _rescue_path
_rescue_ns = {{}}
exec(__import__('lzma').decompress(__import__('base64').b85decode({encoded!r})), _rescue_ns)
_rescue_live = bool(globals().get("IS_RERUN", False))
_rescue_remaining = 8.8*3600 - (_rescue_time.time() - globals().get('NB_T0', _rescue_time.time()))
try:
    _rescue_assets = (next(_rescue_path('/kaggle/input').rglob('ace_v15_fragcross_v2_fold0_fp16.pt')).parent
                      if {graph} else None)
    _rescue_log = _rescue_ns['apply_rescue']('/kaggle/working', _ACE_STATE, globals().get('LIB_MAX') or {{}},
        _rescue_live, min(1200 if _rescue_live else 180, _rescue_remaining), _rescue_assets,
        _rescue_path(COMP) / 'test.parquet', bridge={bridge})
    print("Mass rescue:", _rescue_log, flush=True)
    if not _rescue_live:
        assert _rescue_log['status'] == 'ok'
except Exception:
    import traceback
    traceback.print_exc()
    if not _rescue_live:
        raise
"""
    compile(source, "<cell>", "exec")
    nb["cells"].insert(-1, dict(cell_type="code", id="mass-rescue", execution_count=None,
                               outputs=[], metadata={}, source=source.splitlines(True)))
    meta.update(id=meta["id"].split("/")[0] + "/" + name, title=name,
                code_file=name + ".ipynb", is_private=True)
    out = HERE / "build" / name
    out.mkdir(exist_ok=True)
    (out / meta["code_file"]).write_text(json.dumps(nb, ensure_ascii=False))
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(out)


if __name__ == "__main__":
    build()
    build(graph=True)
    build(graph=True, bridge=True)
