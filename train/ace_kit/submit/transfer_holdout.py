"""Independent fold-1 transfer test. No label-selected candidate membership."""
import argparse
from collections import Counter, defaultdict
import sys

import numpy as np
import pandas as pd

from prepare_measured_replay import BENCH, OUT, ROOT, logits

DEST = OUT / "fold1"
FOLD = 1


def match_public_profiles(meta, eligible, test):
    """Two disjoint fold-2 draws matching observable adduct and CE availability."""
    def profile(adduct, ce):
        return str(adduct), tuple(np.asarray(ce).reshape(-1).tolist())

    pool = defaultdict(lambda: defaultdict(list))
    valid = eligible[eligible.ingest_lib.eq("enveda-180")]
    for r in meta.loc[valid.index].itertuples():
        pool[r.canon_ik14][profile(r.adduct, r.collision_energy_ev)].append(r.row_idx)
    templates = [Counter(profile(r.adduct, r.collision_energy_ev) for r in batch.itertuples())
                 for _, batch in test.groupby("molecule_id")]
    rng = np.random.default_rng(5502)
    keys = sorted(pool)
    rng.shuffle(keys)
    by_signature = defaultdict(list)
    for key in keys:
        for signature in pool[key]:
            by_signature[signature].append(key)
    used, chosen, rows = set(), [], []
    for template in sorted(templates, key=lambda t: -sum(t.values())):
        rare = min(template, key=lambda s: len(by_signature[s]))
        for _ in range(2):
            key = next((k for k in by_signature[rare] if k not in used
                        and all(len(pool[k].get(s, [])) >= n for s, n in template.items())), None)
            if key is None:
                continue
            used.add(key)
            chosen.append(key)
            for s, n in template.items():
                rows.extend(pool[key][s][:n])
    print("Profile match", len(chosen), "of", 2 * len(templates), "templates; no replacement")
    if len(chosen) < 700:
        raise ValueError("Too few matching acquisition profiles")
    return (pd.DataFrame(dict(canon_ik14=chosen, panel="matched_tims")),
            meta.loc[sorted(rows)].copy())


def prepare():
    import ace_v6_ext as v6
    import ace_v10_ext as v10
    import pyarrow.parquet as pq

    DEST.mkdir(exist_ok=True)
    data = ROOT / "data"
    f = pd.read_parquet(data / "fold_assignments.parquet")
    f = f[(f.fold == FOLD) & ~f.is_enveda_np_250 & (f.n_clean_spectra > 0)]
    mol = pd.read_parquet(data / "msalign_cache/mol_index.parquet", columns=["canon_ik14", "uid"])
    mask = np.load(ROOT / f"research_v15/cache/strict_heldout_fold{FOLD}.npy")
    excluded = set(mol.loc[mask[mol.uid].astype(bool), "canon_ik14"])
    assert set(f.canon_ik14) <= excluded
    for p in BENCH.glob("*_gt.parquet"):
        assert not set(f.canon_ik14).intersection(pd.read_parquet(p, columns=["canon_ik14"]).canon_ik14)
    columns = ["row_idx", "canon_ik14", "ingest_lib", "clean_for_train"]
    if FOLD == 2:
        columns.extend(["adduct", "collision_energy_ev"])
    meta = pd.read_parquet(data / "train_meta_canon.parquet", columns=columns)
    assert np.array_equal(meta.row_idx, np.arange(len(meta)))
    eligible = meta[meta.clean_for_train & meta.canon_ik14.isin(f.canon_ik14)]
    sources = []
    if FOLD == 2:
        target, eligible = match_public_profiles(meta, eligible, pd.read_parquet(data / "test.parquet"))
        sources.append(target)
    for instrument, count in (() if FOLD == 2 else (("timstof", 1000), ("np", 750))):
        in_tt = eligible.ingest_lib.eq("enveda-180")
        subset = eligible[in_tt] if instrument == "timstof" else eligible[~in_tt]
        if instrument == "np":
            subset = subset[~subset.canon_ik14.isin(f.loc[f.has_timstof, "canon_ik14"])]
        ids = subset.canon_ik14.value_counts().sort_index()
        choices = ids[ids.between(1, 12)].sample(count, random_state=12055).index
        sources.append(pd.DataFrame(dict(canon_ik14=choices, panel=instrument)))
    gt = pd.concat(sources, ignore_index=True)
    assert gt.canon_ik14.is_unique
    gt["molecule_id"] = [f"blind_{i:04}" for i in range(len(gt))]
    index = gt.set_index("canon_ik14").molecule_id
    sel = eligible[eligible.canon_ik14.isin(index.index)].copy()
    sel = sel[sel.ingest_lib.eq("enveda-180") == sel.canon_ik14.isin(sources[0].canon_ik14)]
    mids = sel.canon_ik14.map(index)
    cols = list(pd.read_parquet(BENCH / "val_fold0_timstof.parquet").columns.difference(
        ["molecule_id", "spectrum_id"]))
    train = pq.ParquetFile(data / "train.parquet")
    assert train.metadata.num_rows == len(meta)
    base, parts = 0, []
    for batch in train.iter_batches(batch_size=65536, columns=cols):
        a, b = sel.row_idx.searchsorted([base, base + len(batch)])
        ix = sel.row_idx.iloc[a:b].to_numpy()
        if len(ix):
            part = batch.take(ix - base).to_pandas()
            part["molecule_id"] = mids.iloc[a:b].to_numpy()
            parts.append(part)
        base += len(batch)
    spectra = pd.concat(parts, ignore_index=True)
    assert set(spectra.molecule_id) == set(gt.molecule_id)
    structures = pd.read_parquet(ROOT / "external/kaggle_assets/identity-disjoint-folds/structures.parquet",
                                 columns=["scorer_key", "fold_identity"])
    groups = structures.groupby("scorer_key").fold_identity
    assert groups.nunique().max() == 1
    q = gt[["molecule_id", "panel"]].copy()
    q["fpnet_fold"] = gt.canon_ik14.map(groups.first())
    q["mass"] = q.molecule_id.map(v6.compute_query_mol_masses(spectra))
    q["mode"] = q.molecule_id.map(v10.compute_query_mode_groups_v10(spectra))
    assert q.fpnet_fold.isin(range(5)).all()
    gt.to_parquet(DEST / "gt.parquet", index=False)
    q.to_parquet(DEST / "queries.parquet", index=False)
    spectra.to_parquet(DEST / "spectra.parquet", index=False)
    print("Unique queries", len(gt), "spectra", len(spectra), pd.crosstab(q.panel, q["mode"]))
    scores = logits(spectra, q, fold=FOLD)
    np.savez(DEST / "oof_logits.npz", ids=q.molecule_id.to_numpy(dtype=str),
             **{k: np.stack([v[m] for m in q.molecule_id]) for k, v in scores.items()})


def scan():
    import replay_pubchem
    replay_pubchem.OUT = DEST
    replay_pubchem.generate(False, 48, distinct=True)


def score():
    from ace_guarded import pack_spectra
    sys.path.insert(0, str(ROOT / "research_v15"))
    import ace_fragcross_v2_ext as fc

    ckpt = ROOT / f"checkpoints/ace_v15_fragcross_v2/fold{FOLD}/ace_v15_fragcross_v2_fold{FOLD}_fp16.pt"
    model, info = fc.load_fragcross_v2_fold(ckpt)
    assert info["fold"] == FOLD and info["meta"]["train_heldout_ik14_overlap"] == 0
    spectra = pack_spectra(pd.read_parquet(DEST / "spectra.parquet"))
    pools = pd.read_parquet(DEST / "pubchem_distinct.parquet").sort_values(["molecule_id", "rank"])
    groups = pools.groupby("molecule_id", sort=False).smiles.agg(list)
    by_mid = []
    for start in range(0, len(groups), 700):
        batch = groups.iloc[start:start + 700]
        scores, meta = fc.score_queries_fragcross_v2(
            [model], [spectra[m] for m in batch.index], batch.tolist(),
            n_rdkit_workers=16, graph_bs=512, q_bs=16)
        print(start, meta, flush=True)
        for group, pred in zip(batch, scores, strict=True):
            assert len(group) == len(pred) and np.isfinite(pred).all()
            by_mid.append(pred)
    pools["fc2"] = np.concatenate(by_mid)
    pools.to_parquet(DEST / "scored.parquet", index=False)


def incumbent(fold):
    """Score the identical blind lists with v12b's predecessor graph model."""
    from ace_guarded import pack_spectra
    import ace_fragcross_ext as fc

    directory = OUT / f"fold{fold}" if fold else OUT
    if fold:
        spectra = pd.read_parquet(directory / "spectra.parquet")
    else:
        from prepare_measured_replay import PANELS
        spectra = pd.concat([pd.read_parquet(BENCH / f"{p}.parquet") for p in PANELS])
    spectra = pack_spectra(spectra)
    ckpt = ROOT / f"models_pkg_v10b/ace_fragcross_gnn/fold{fold}/ace_fragcross_fold{fold}_fp16.pt"
    model, info = fc.load_fragcross_fold(ckpt)
    assert info["fold"] == fold and info["meta"]["train_heldout_ik14_overlap"] == 0
    pools = pd.read_parquet(directory / "pubchem_distinct.parquet").sort_values(["molecule_id", "rank"])
    groups = pools.groupby("molecule_id", sort=False).smiles.agg(list)
    by_mid = []
    for start in range(0, len(groups), 700):
        batch = groups.iloc[start:start + 700]
        scores, meta = fc.score_queries_fragcross(
            [model], [spectra[m] for m in batch.index], batch.tolist(),
            n_rdkit_workers=16, graph_bs=512)
        print(start, meta, flush=True)
        for group, pred in zip(batch, scores, strict=True):
            assert len(group) == len(pred) and np.isfinite(pred).all()
            by_mid.append(pred)
    pools["fc1"] = np.concatenate(by_mid)
    pools[["molecule_id", "row", "smiles", "fc1"]].to_parquet(directory / "incumbent.parquet", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["prepare", "scan", "score", "incumbent"])
    parser.add_argument("--fold", type=int, choices=[0, 1, 2], default=1)
    args = parser.parse_args()
    if args.fold == 2:
        FOLD = 2
        DEST = OUT / "fold2"
    if args.step == "incumbent":
        incumbent(args.fold)
    else:
        globals()[args.step]()
