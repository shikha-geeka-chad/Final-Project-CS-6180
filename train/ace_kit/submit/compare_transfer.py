"""Measure the graph overlay on frozen proxy rankings, not on the Kaggle LB."""
import argparse
import json

import numpy as np
import pandas as pd

from ace_guarded import graph_bridge, graph_challenge, graph_harvest_order
from evaluate_measured_replay import paired_stats, rank
from prepare_measured_replay import BENCH, OUT, PANELS


def load(directory):
    q = pd.read_parquet(directory / "queries.parquet")
    if directory == OUT:
        gt = pd.concat([pd.read_parquet(BENCH / f"{p}_gt.parquet") for p in PANELS])
        data = pd.read_parquet(directory / "pubchem_distinct.parquet")
        data = data.merge(pd.read_parquet(directory / "pubchem_distinct_graph.parquet"),
                          on=["molecule_id", "row", "smiles"], how="left", validate="one_to_one")
    else:
        gt = pd.read_parquet(directory / "gt.parquet")
        data = pd.read_parquet(directory / "scored.parquet")
    data = data.merge(pd.read_parquet(directory / "incumbent.parquet"),
                      on=["molecule_id", "row", "smiles"], how="left", validate="one_to_one")
    assert np.isfinite(data[["fc1", "fc2", "harv_score"]]).all().all()
    assert gt.molecule_id.is_unique and gt.canon_ik14.is_unique
    assert set(q.molecule_id) == set(gt.molecule_id)
    assert set(data.molecule_id) <= set(q.molecule_id)
    return q, data.sort_values("rank", kind="stable"), gt.set_index("molecule_id").canon_ik14


def policies(anchor, keys, harvest, graph, prior, lib):
    return dict(anchor=anchor,
                challenge=graph_challenge(anchor, keys, harvest, graph, lib),
                bridge=graph_bridge(anchor, keys, harvest, graph, lib),
                protected=graph_bridge(anchor, keys, harvest, graph, lib, prior))


def compare(directory):
    q, data, gt = load(directory)
    groups = {k: g for k, g in data.groupby("molecule_id")}
    extras = {}
    locked = {}
    if directory == OUT:
        from prepare_measured_replay import ROOT
        old = pd.read_parquet(ROOT / "checkpoints/ace_v12_meta/oof464_all25_models.parquet")
        old = old[old.panel == "val_enveda_np"].sort_values(
            ["oof_v12_lin_z", "canon_ik14"], ascending=[False, True])
        if not (old.molecule_id.map(gt) == old.true_ik14).all():
            raise ValueError("Misaligned historical ranking panel")
        # Truth-selected lists, only as a stress test for damaging good winners.
        extras["conditional_25model"] = old.groupby("molecule_id").canon_ik14.agg(list).to_dict()
        locked = old.groupby("molecule_id").mol_extlib_max_ent.max().to_dict()
        for view in ("closed", "external"):
            g = pd.read_parquet(directory / f"{view}_top25.parquet")
            extras[view] = g.groupby("molecule_id").canon_ik14.agg(list).to_dict()
    rows = []
    for query in q.itertuples():
        mid = query.molecule_id
        g = groups.get(mid, data.iloc[:0])
        keys = g.canon_ik14.fillna("").tolist()
        harvest, graph = g.harv_score.to_numpy(), g.fc2.to_numpy()
        def ranked(order):
            return list(dict.fromkeys(keys[i] for i in order if keys[i]))[:25]
        anchors = {"fp": ranked(range(len(g))),
                   "fp_graph1": ranked(graph_harvest_order(harvest, g.fc1.to_numpy()))}
        anchors.update({view: extra.get(mid, []) for view, extra in extras.items()})
        for view, anchor in anchors.items():
            if view == "conditional_25model" and mid not in locked:
                continue
            lib = locked[mid] if view == "conditional_25model" else 0.
            predictions = policies(anchor, keys, harvest, graph, g["pop"].to_numpy(), lib)
            predictions["direct"] = ranked(graph_harvest_order(harvest, graph))
            row = dict(molecule_id=mid, panel=query.panel, mode=query.mode, view=view)
            for name, pred in predictions.items():
                if len(pred) != len(set(pred)) or len(pred) > 25:
                    raise ValueError(f"Invalid prediction for {mid}")
                pos = rank(pred, gt[mid])
                row[name] = 1. / pos if pos else 0.
                row[name + "_changed"] = anchor != pred
                row[name + "_top_changed"] = pred[:1] != anchor[:1]
            rows.append(row)
    paired = pd.DataFrame(rows)
    paired.to_csv(directory / "transfer_paired.csv", index=False)
    report = {"is_scored_baseline": False, "library_shield": "only on conditional_25model",
              "conditional_25model": "Ranking-only stress test on 241 answer-containing pools",
              "panels": {}}
    for (view, panel), g in paired.groupby(["view", "panel"]):
        result = {"n": len(g), "anchor": float(g.anchor.mean())}
        for name in ("challenge", "bridge", "protected", "direct"):
            vals = paired_stats(g.anchor, g[name], g[name + "_changed"])
            vals["top_changed"] = int(g[name + "_top_changed"].sum())
            vals["rank1_gained"] = int(((g[name] == 1) & (g.anchor != 1)).sum())
            vals["rank1_lost"] = int(((g[name] != 1) & (g.anchor == 1)).sum())
            result[name] = vals
        report["panels"].setdefault(view, {})[panel] = result
        print(view, panel, len(g), f"{result['anchor']:.4f}",
              *[f"{k}={result[k]['delta']:+.5f}" for k in ("challenge", "bridge", "protected")],
              "protected top1 +/-", result["protected"]["rank1_gained"], result["protected"]["rank1_lost"])
    (directory / "transfer_report.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, choices=[0, 1, 2], required=True)
    fold = parser.parse_args().fold
    compare(OUT / f"fold{fold}" if fold else OUT)
