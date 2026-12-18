"""Score shortlisted candidates with held-out FragCross v2, without label access."""
import argparse
import sys

import numpy as np
import pandas as pd

from ace_guarded import pack_spectra, z
from prepare_measured_replay import BENCH, OUT, PANELS, ROOT, independent_catalog


def shortlist(pool):
    # The anchor is an FPNet + popularity proxy, not a replay of Neon17.
    # Independent and full-catalog stress views are scored separately: the
    # set attention can change predictions if even one decoy is removed.
    for view, df in (("external", independent_catalog(pool)), ("closed", pool)):
        groups = df.groupby("molecule_id", sort=False)
        anchor = groups.fpnet_bz.transform(z) + .15 * (df.pcl_lsid + df.pcl_lpmid)
        order = df.assign(anchor=anchor).sort_values(
            ["molecule_id", "anchor", "canon_ik14"], ascending=[True, False, True])
        yield view, order.groupby("molecule_id", sort=False).head(25).copy()


def check_holdout():
    mol = pd.read_parquet(ROOT / "data/msalign_cache/mol_index.parquet",
                          columns=["canon_ik14", "uid"])
    mask = np.load(ROOT / "research_v15/cache/strict_heldout_fold0.npy")
    excluded = set(mol.loc[mask[mol.uid].astype(bool), "canon_ik14"])
    for panel in PANELS:
        gt = pd.read_parquet(BENCH / f"{panel}_gt.parquet", columns=["canon_ik14"])
        if not set(gt.canon_ik14).issubset(excluded):
            raise ValueError(f"Unverified FragCross holdout in {panel}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pubchem", action="store_true")
    parser.add_argument("--distinct", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--batch", type=int, default=350)
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT / "research_v15"))
    import ace_fragcross_v2_ext as fc

    check_holdout()
    ckpt = ROOT / "checkpoints/ace_v15_fragcross_v2/fold0/ace_v15_fragcross_v2_fold0_fp16.pt"
    model, info = fc.load_fragcross_v2_fold(ckpt)
    assert info["fold"] == 0 and info["meta"]["train_heldout_ik14_overlap"] == 0
    spectra = pack_spectra(pd.concat([pd.read_parquet(BENCH / f"{p}.parquet") for p in PANELS]))
    if args.pubchem or args.distinct:
        if args.distinct:
            mass = pd.read_parquet(OUT / "pubchem_distinct.parquet",
                                   columns=["molecule_id", "rank", "row", "smiles"])
        else:
            mass = pd.read_parquet(OUT / "pubchem_blind.parquet", filters=[("variant", "=", "mass")])
        mass = mass.sort_values(["molecule_id", "rank"])
        views = [("pubchem_distinct" if args.distinct else "pubchem", mass.assign(canon_smiles=mass.smiles))]
    else:
        views = shortlist(pd.read_parquet(OUT / "scores.parquet"))
    for view, short in views:
        groups = short.groupby("molecule_id", sort=False).canon_smiles.agg(list)
        # Bound both device memory and padding, even with full 25-way sets.
        by_mid = {}
        for start in range(0, len(groups), args.batch):
            batch = groups.iloc[start:start + args.batch]
            scores, timing = fc.score_queries_fragcross_v2(
                [model], [spectra[m] for m in batch.index], batch.tolist(),
                n_rdkit_workers=args.workers, graph_bs=512, q_bs=16)
            for m, a in zip(batch.index, scores, strict=True):
                if len(a) != len(batch[m]) or not np.isfinite(a).all():
                    raise ValueError(f"Bad graph scores for {m}")
                by_mid[m] = a
            print(view, len(by_mid), timing, flush=True)
        short["fc2"] = np.concatenate([by_mid[m] for m in groups.index])
        if args.pubchem or args.distinct:
            short[["molecule_id", "row", "smiles", "fc2"]].to_parquet(
                OUT / f"{view}_graph.parquet", index=False)
        else:
            short.to_parquet(OUT / f"{view}_top25.parquet", index=False)


if __name__ == "__main__":
    main()
