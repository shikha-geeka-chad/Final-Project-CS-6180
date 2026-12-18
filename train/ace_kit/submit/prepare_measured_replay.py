"""Rebuild validation retrieval from measured spectra. No label-selected shortlist."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "data/cv_benchmark"
OUT = ROOT / "submit/measured_replay"
PANELS = ("val_enveda_np", "val_fold0_np", "val_fold0_timstof")


def retrieve(catalog, masses, ppm=10.0):
    """Return every query, including empty windows, in canonical catalog order."""
    mass = catalog.exact_mass.to_numpy()
    if not np.isfinite(mass).all() or (np.diff(mass) < 0).any():
        raise ValueError("Catalog masses must be finite and sorted")
    for mid, m in masses.items():
        if not np.isfinite(m) or m <= 0:
            yield mid, catalog.iloc[:0]
            continue
        tol = m * ppm * 1e-6
        yield mid, catalog.iloc[mass.searchsorted(m - tol):mass.searchsorted(m + tol, "right")]


def independent_catalog(catalog):
    # PubChemLite is annotation, not a SMILES source. A fold-0 molecule with
    # no independent NP source must not be retrievable just because it is in train.
    return catalog.loc[catalog.in_coconut | catalog.in_np_table | (catalog.train_fold > 0)]


def spectra_and_folds():
    import ace_v6_ext
    import ace_v10_ext

    structures = pd.read_parquet(
        ROOT / "external/kaggle_assets/identity-disjoint-folds/structures.parquet",
        columns=["scorer_key", "fold_identity"],
    )
    folds = structures.groupby("scorer_key").fold_identity
    if folds.nunique().max() != 1:
        raise ValueError("Ambiguous FPNet identity fold")
    fold_by_key = folds.first()
    spectra, queries = [], []
    for panel in PANELS:
        s = pd.read_parquet(BENCH / f"{panel}.parquet")
        # Only use identity for model routing. Neither labels nor true masses
        # are passed to the catalog search, scoring, or tie-breaker.
        gt = pd.read_parquet(BENCH / f"{panel}_gt.parquet",
                             columns=["molecule_id", "canon_ik14", "fold"])
        assert gt.fold.eq(0).all() and set(s.molecule_id) == set(gt.molecule_id)
        q = s[["molecule_id"]].drop_duplicates().copy()
        q["panel"] = panel
        q["mass"] = q.molecule_id.map(ace_v6_ext.compute_query_mol_masses(s))
        q["mode"] = q.molecule_id.map(ace_v10_ext.compute_query_mode_groups_v10(s))
        q["fpnet_fold"] = q.molecule_id.map(gt.set_index("molecule_id").canon_ik14).map(fold_by_key)
        spectra.append(s)
        queries.append(q)
    q = pd.concat(queries, ignore_index=True)
    assert q.molecule_id.is_unique and q.fpnet_fold.isin(range(5)).all(), q.isna().sum()
    return pd.concat(spectra, ignore_index=True), q


def logits(spectra, queries, fold=0):
    import torch
    import ace_v6_ext as v6
    import ace_v7_ext as v7

    sys.path.insert(0, str(ROOT / "research_recall_550"))
    from exp1c_fix_fpnet_0leak import run_fpnet_exact_0leak

    models = ROOT / "models_pkg_v10b"
    families = {
        "spec2fp": v6.predict_spec2fp_10226_logits,
        "ultrams": v6.predict_ultrams_10226_logits,
        "dreams": v7.predict_dreams_10226_logits,
    }
    result = {}
    for i, (name, predict) in enumerate(families.items()):
        path = models / f"{name}_10226_fold{fold}_fp16.pt"
        pred = predict(spectra, ckpt_paths=[str(path)], logit_offset=1.0,
                       device=f"cuda:{i % torch.cuda.device_count()}", mol_batch_size=32)
        result[name] = pred["z_cal"]
        print(name, pred["meta"], flush=True)
    fp_folds = queries.set_index("molecule_id").fpnet_fold.to_dict()
    result["fpnet"] = run_fpnet_exact_0leak(spectra, fp_folds, torch.device("cuda:0"))
    for name, values in result.items():
        if set(values) != set(queries.molecule_id) or not np.isfinite(np.stack(list(values.values()))).all():
            raise ValueError(f"Missing or non-finite {name} predictions")
    return result


def main():
    OUT.mkdir(exist_ok=True)
    spectra, q = spectra_and_folds()
    print("Spectra", len(spectra), "queries", len(q), flush=True)
    scores = logits(spectra, q)
    np.savez(OUT / "oof_logits.npz", ids=q.molecule_id.to_numpy(dtype=str),
             **{k: np.stack([v[m] for m in q.molecule_id]) for k, v in scores.items()})
    catalog = pd.read_parquet(BENCH / "candidate_catalog.parquet")
    packed = np.load(BENCH / "cand_fp10226_packed.npy", mmap_mode="r")
    assert np.array_equal(catalog.cand_idx.values, np.arange(len(packed)))
    rows = []
    for mid, window in retrieve(catalog, q.set_index("molecule_id").mass.to_dict()):
        if window.empty:
            continue
        g = window.copy()
        g["molecule_id"] = mid
        bits = np.unpackbits(packed[g.cand_idx], axis=1, count=10226).astype(np.float32)
        norm = np.linalg.norm(bits, axis=1).clip(min=1e-8)
        for name, zmap in scores.items():
            z = zmap[mid]
            prob = 1 / (1 + np.exp(-np.clip(z, -25, 25)))
            g[name + "_bz"] = bits @ z
            g[name + "_cos"] = (bits @ prob) / (norm * np.linalg.norm(prob))
        rows.append(g)
    pool = pd.concat(rows, ignore_index=True)
    assert not pool.duplicated(["molecule_id", "canon_ik14"]).any()
    pool.to_parquet(OUT / "scores.parquet", index=False)
    q.to_parquet(OUT / "queries.parquet", index=False)
    print(f"{len(pool)} candidates; {len(independent_catalog(pool))} after fold exclusion")


if __name__ == "__main__":
    main()
