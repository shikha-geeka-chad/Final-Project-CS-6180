"""Evaluate the exact guarded correction on measured retrieval and on intact lists.

Neither the FPNet proxy nor a library-free run is the scored Kaggle baseline.
The closed catalog deliberately includes validation structures via train and
is only a stress test of ranking conditional on membership.
"""
from collections import Counter
import json

import numpy as np
import pandas as pd

from ace_guarded import fp_votes, guarded_order, z
from prepare_measured_replay import BENCH, OUT, PANELS, ROOT, independent_catalog


def rank(keys, answer):
    return next((i for i, key in enumerate(keys[:25], 1) if key == answer), 0)


def decide(g, mass):
    # g contains only the predictions and candidate attributes, never GT.
    if g.empty:
        return {key: [] for key in ("anchor", "guarded", "tail_only", "fp3", "graph", "blend")}
    keys = g.canon_ik14.tolist()
    raw = {c: g[c].to_numpy() for c in g if c.endswith(("_bz", "_cos")) or c == "fc2"}
    base = {"anchor": keys}
    for name, lock in (("guarded", False), ("tail_only", True)):
        order = guarded_order(g.canon_formula.tolist(), raw, mass, 0.0, lock)
        assert sorted(order) == list(range(len(g)))
        base[name] = [keys[i] for i in order]
    fp = z(fp_votes(raw, mass).mean(axis=0))
    graph = z(raw["fc2"])
    for name, signal in (("fp3", fp), ("graph", graph), ("blend", fp + graph)):
        base[name] = [keys[i] for i in np.argsort(-signal, kind="stable")]
    return base


def evaluate(queries, pool, short, answers):
    if queries.molecule_id.duplicated().any() or set(queries.molecule_id) != set(answers):
        raise ValueError("Unaligned query universe")
    pools = pool.groupby("molecule_id").canon_ik14.agg(set).to_dict()
    groups = dict(tuple(short.groupby("molecule_id", sort=False)))
    rows = []
    for query in queries.itertuples(index=False):
        mid = query.molecule_id
        g = groups.get(mid, short.iloc[:0])
        preds = decide(g, query.mass)
        if (len(g) != min(len(pools.get(mid, ())), 25)
                or len(set(preds["anchor"])) != len(g)
                or not set(preds["anchor"]) <= pools.get(mid, set())):
            raise ValueError(f"Unaligned retrieval for {mid}")
        answer = answers[mid]
        row = dict(panel=query.panel, mode=query.mode, molecule_id=mid,
                   retrieved=answer in pools.get(mid, ()), n_candidates=len(pools.get(mid, ())))
        for name, keys in preds.items():
            rk = rank(keys, answer)
            row[name] = 1.0 / rk if rk else 0.0
            row[name + "_changed"] = keys != preds["anchor"]
        rows.append(row)
    return pd.DataFrame(rows)


def paired_stats(reference, trial, changed):
    delta = np.asarray(trial) - np.asarray(reference)
    rng = np.random.default_rng(532)
    samples = rng.choice(delta, size=(2000, len(delta))).mean(axis=1)
    return dict(mrr=float(np.mean(trial)), delta=float(delta.mean()),
                ci95=np.quantile(samples, [.025, .975]).tolist(),
                changed=int(np.sum(changed)), wins=int((delta > 0).sum()),
                losses=int((delta < 0).sum()), neutral_changes=int(np.sum(changed & (delta == 0))))


def summarize(res):
    out = {}
    for panel, rows in res.groupby("panel"):
        metrics = dict(n=len(rows), retrieved=int(rows.retrieved.sum()),
                       anchor_top25=int((rows.anchor > 0).sum()), anchor=float(rows.anchor.mean()))
        for name in ("guarded", "tail_only", "fp3", "graph", "blend"):
            metrics[name] = paired_stats(rows.anchor, rows[name], rows[name + "_changed"])
        metrics["guarded_by_mode"] = {
            mode: dict(n=len(g), **paired_stats(g.anchor, g.guarded, g.guarded_changed))
            for mode, g in rows.groupby("mode")
        }
        out[panel] = metrics
    return out


def run():
    from ace_v10_ext import compute_query_mode_groups_v10

    q = pd.read_parquet(OUT / "queries.parquet")
    pool = pd.read_parquet(OUT / "scores.parquet")
    truth = pd.concat([pd.read_parquet(BENCH / f"{p}_gt.parquet",
                                       columns=["molecule_id", "canon_ik14"]) for p in PANELS])
    assert truth.molecule_id.is_unique and truth.canon_ik14.is_unique
    answers = truth.set_index("molecule_id").canon_ik14.to_dict()
    test = pd.read_parquet(ROOT / "data/test.parquet")
    report = {
        "anchor": "FPNet identity-fold + popularity proxy, not the 0.532 baseline",
        "external": {}, "closed": {},
        "test_mode_counts": dict(Counter(compute_query_mode_groups_v10(test).values())),
        "pubchem_106m_recall": None,
        "eligible_for_submission": False,
        "limitations": [
            "No labeled post-Neon17 lists. PubChem is evaluated separately from the local catalog.",
            "External pool excludes fold-0 train-only structures. Closed is ranking-only.",
            "No library shield simulated; no extrapolation to Kaggle scores.",
        ],
    }
    if (OUT / "pubchem.parquet").exists():
        from replay_pubchem import evaluate as evaluate_pubchem
        report["pubchem_106m_recall"] = evaluate_pubchem()
        report["limitations"].append(
            "PubChem uses held-out four-way logits and canonicalized shortlists, "
            "not the complete submission pipeline. Raw index hits use original keys.")
    for view, df in (("external", independent_catalog(pool)), ("closed", pool)):
        short = pd.read_parquet(OUT / f"{view}_top25.parquet")
        rows = evaluate(q, df, short, answers)
        rows.to_csv(OUT / f"{view}_paired.csv", index=False)
        report[view] = summarize(rows)
        for panel, r in report[view].items():
            print(view, panel, f"pool={r['retrieved']}/{r['n']} top25={r['anchor_top25']}",
                  f"anchor={r['anchor']:.5f}", *[f"{k}={r[k]['delta']:+.5f}"
                  for k in ("guarded", "tail_only", "fp3", "graph", "blend")])
    (OUT / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    run()
