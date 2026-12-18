"""Blind PubChem shortlist generation, followed by a separate scored evaluation.

Run with OPENBLAS_NUM_THREADS=1. The input index must contain all files for
each requested mass window. No truth-derived masses or preseeded candidates.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import sys

import numpy as np
import pandas as pd

from ace_v14_ext import scan_pubchem_fpi_readonly_v14b
from prepare_measured_replay import BENCH, OUT, PANELS, ROOT

BASE = ROOT / "external/pubchem_replay"
TIER = BASE / "casmi26-pubchem-tier"
VARIANTS = ("primary", "mass", "mass_no_pop", "fpnet_only")
sys.path.insert(0, str(ROOT))


def index_arrays():
    mass = np.load(TIER / "pc_mass.npy", mmap_mode="r")
    keys = np.load(BASE / "pc_ik14.npy", mmap_mode="r")
    off = np.load(TIER / "pc_off.npy", mmap_mode="r")
    buf = np.load(TIER / "pc_smiles.npy", mmap_mode="r")
    if len(keys) != len(mass) or len(off) != len(mass) + 1 or off[-1] != len(buf):
        raise ValueError("Tier and fingerprint annotations are not aligned")
    for name in ("lsid", "lpmid", "src_mask", "np", "lsynonyms", "lotus_refs"):
        if len(np.load(BASE / f"pc_{name}.npy", mmap_mode="r")) != len(mass):
            raise ValueError(f"Misaligned prior {name}")
    return mass, keys


def partitions(q, mass, partial):
    index = json.loads((BASE / "INDEX.json").read_text())
    spec = index["collections"]["pubchem"]
    assert len(mass) == spec["rows"]
    ready = {f for f, meta in index["containers"].items()
             if (BASE / f).is_file() and (BASE / f).stat().st_size == meta["bytes"]
             and not (BASE / (f + ".kaggle-partial")).exists()}
    names = np.array([p["arrays"]["words"]["file"] for p in spec["parts"]])
    starts = np.array([p["start"] for p in spec["parts"]])
    if spec["views"]["public"]["native_positions"]["file"] not in ready:
        raise ValueError("Missing public bit mapping")
    needed = set(names) - ready
    if needed and not partial:
        raise ValueError(f"Incomplete index: {sorted(needed)}")
    groups = {}
    for mid, m in zip(q.molecule_id, q.mass):
        if not np.isfinite(m) or m <= 20:
            continue
        lo = mass.searchsorted(m - m * 1e-5)
        hi = mass.searchsorted(m + m * 1e-5, side="right")
        if lo == hi:
            continue
        i, j = starts.searchsorted([lo, hi - 1], side="right") - 1
        if set(names[i:j + 1]) <= ready:
            groups.setdefault(names[i], []).append(mid)
    return list(groups.values())


def scan_batch(mids):
    if DISTINCT:
        hits, audit = scan_pubchem_fpi_readonly_v14b(
            mids, MASSES, *LOGITS, pc_dir=str(TIER), pop_dir=str(BASE),
            top_k_per_mol=40, distinct_keys=True, mass_adjusted=True, max_seconds=3600)
        if audit["status"] != "ok" or audit["n_mols_scanned"] != len(mids):
            raise RuntimeError(audit)
        return [(mid, e["row"], "distinct", e["smiles"], e["fp_z"], e["pop"], e["harv_score"])
                for mid, entries in hits.items() for e in entries]
    results, audit = scan_pubchem_fpi_readonly_v14b(
        mids, MASSES, *LOGITS, pc_dir=str(TIER), pop_dir=str(BASE),
        top_k_per_mol=40, replay_variants=True, max_seconds=3600)
    if audit["status"] != "ok" or audit["n_mols_scanned"] != len(mids):
        raise RuntimeError(audit)
    data = [(mid, e["row"], e["variant"], e["smiles"], e["fp_z"], e["pop"], e["harv_score"])
            for mid, entries in results.items() for e in entries]
    # Measure an FPNet-only channel on the same full windows, not just on
    # molecules already shortlisted by the four-model ensemble.
    fpnet, audit = scan_pubchem_fpi_readonly_v14b(
        mids, MASSES, {}, {}, {}, LOGITS[3], pc_dir=str(TIER), pop_dir=str(BASE),
        top_k_per_mol=40, replay_variants=True, max_seconds=3600)
    if audit["status"] != "ok" or audit["n_mols_scanned"] != len(mids):
        raise RuntimeError(audit)
    data.extend((mid, e["row"], "fpnet_only", e["smiles"], e["fp_z"], e["pop"], e["harv_score"])
                for mid, entries in fpnet.items() for e in entries if e["variant"] == "primary")
    return data


def canonicalize(s):
    from src.metric import canonicalize_smiles_to_ik14
    return canonicalize_smiles_to_ik14(s)[0]


def generate(partial, jobs, distinct=False):
    import multiprocessing as mp
    global MASSES, LOGITS, DISTINCT
    DISTINCT = distinct
    if distinct and partial:
        raise ValueError("Distinct replay requires the entire index")
    mass, keys = index_arrays()
    q = pd.read_parquet(OUT / "queries.parquet")
    MASSES = q.set_index("molecule_id").mass.to_dict()
    with np.load(OUT / "oof_logits.npz") as pred:
        ids = pred["ids"]
        if not np.array_equal(ids, q.molecule_id):
            raise ValueError("Stale predictions")
        LOGITS = [dict(zip(ids, pred[k], strict=True))
                  for k in ("spec2fp", "ultrams", "dreams", "fpnet")]
    batches = [group[i:i + 32] for group in partitions(q, mass, partial)
               for i in range(0, len(group), 32)]
    print("Scanning", sum(map(len, batches)), "nonempty mass windows", flush=True)
    if not batches:
        raise ValueError("No complete windows")
    with ProcessPoolExecutor(jobs, mp_context=mp.get_context("fork")) as pool:
        data = [entry for batch in pool.map(scan_batch, batches) for entry in batch]
        df = pd.DataFrame(data, columns=["molecule_id", "row", "variant", "smiles", "fp_z",
                                          "pop", "harv_score"])
        df["raw_key"] = keys[df.row.to_numpy()].astype(str)
        df["rank"] = df.groupby(["molecule_id", "variant"]).cumcount() + 1
        df["ppm"] = (mass[df.row.to_numpy()] / df.molecule_id.map(MASSES) - 1) * 1e6
        # Process complex structures early to bound the tail of the RDKit pool.
        mapping = {}
        cache = OUT / ("pubchem.parquet" if distinct else "pubchem_partial.parquet")
        if cache.exists() and not partial:
            cached = pd.read_parquet(cache, columns=["smiles", "canon_ik14"])
            mapping.update(zip(cached.smiles, cached.canon_ik14))
        unique = sorted(set(df.smiles) - mapping.keys(), key=lambda s: (-len(s), s))
        if not partial and not distinct:
            df.to_parquet(OUT / "pubchem_blind.parquet", index=False)
        print("Canonicalizing", len(unique), "unique structures", flush=True)
        mapping.update(zip(unique, pool.map(canonicalize, unique, chunksize=4), strict=True))
    df["canon_ik14"] = df.smiles.map(mapping)
    base = "pubchem_distinct" if distinct else "pubchem_partial" if partial else "pubchem"
    df.to_parquet(OUT / f"{base}.parquet", index=False)
    return df


def assess(q, df, answers, mass, keys, variants=VARIANTS):
    if set(q.molecule_id) != set(answers) or q.molecule_id.duplicated().any():
        raise ValueError("Unaligned answers")
    if not set(df.molecule_id).issubset(answers) or not set(df.variant).issubset(variants):
        raise ValueError("Unexpected query or variant")
    cols = ["molecule_id", "variant"]
    ordered = df.sort_values("rank", kind="stable")
    if (ordered["rank"].gt(40).any()
            or not ordered["rank"].eq(ordered.groupby(cols).cumcount() + 1).all()):
        raise ValueError("Invalid candidate ranks")
    candidates = (ordered.dropna(subset=["canon_ik14"]).drop_duplicates(cols + ["canon_ik14"])
                  .groupby(cols).canon_ik14.agg(list).to_dict())
    rows = []
    for query in q.itertuples():
        mid, m = query.molecule_id, query.mass
        truth = answers[mid]
        lo = hi = 0
        if np.isfinite(m) and m > 20:
            lo = mass.searchsorted(m - m * 1e-5)
            hi = mass.searchsorted(m + m * 1e-5, side="right")
        row = dict(molecule_id=mid, panel=query.panel, mode=query.mode, window=hi - lo,
                   raw_match=bool(np.any(keys[lo:hi] == truth.encode())))
        for variant in variants:
            ordered = candidates.get((mid, variant), [])
            rk = ordered.index(truth) + 1 if truth in ordered else 0
            row[variant + "_rank"] = rk
            row[variant] = 1.0 / rk if 0 < rk <= 25 else 0.
        rows.append(row)
    return pd.DataFrame(rows)


def assess_rescue(q, df, answers, anchors, graph_sets=None):
    """Stress-test a single new slot against a frozen top 25, including misses."""
    from ace_guarded import graph_challenge, rescue_second
    from evaluate_measured_replay import paired_stats, rank

    variant = "distinct" if (df.variant == "distinct").any() else "mass"
    challengers = {mid: (g.canon_ik14.iloc[0], g.harv_score.tolist())
                   for mid, g in df[df.variant == variant].sort_values("rank").groupby("molecule_id")}
    rows = []
    for mid, panel in zip(q.molecule_id, q.panel):
        anchor = anchors.get(mid, [])[:25]
        challenger, scores = challengers.get(mid, (None, []))
        if graph_sets is None:
            proposed = rescue_second(anchor, challenger, scores, 0.)
        else:
            proposed = graph_challenge(anchor, *graph_sets.get(mid, ([], [], [])), 0.)
        before = rank(anchor, answers[mid])
        after = rank(proposed, answers[mid])
        rows.append(dict(panel=panel, anchor=1. / before if before else 0.,
                         trial=1. / after if after else 0., changed=anchor != proposed))
    return {panel: dict(anchor_mrr=float(g.anchor.mean()),
                        **paired_stats(g.anchor, g.trial, g.changed))
            for panel, g in pd.DataFrame(rows).groupby("panel")}


def evaluate():
    from evaluate_measured_replay import paired_stats

    mass, keys = index_arrays()
    q = pd.read_parquet(OUT / "queries.parquet")
    df = pd.read_parquet(OUT / "pubchem.parquet")
    variants = VARIANTS
    if (OUT / "pubchem_distinct.parquet").exists():
        distinct = pd.read_parquet(OUT / "pubchem_distinct.parquet")
        if distinct.duplicated(["molecule_id", "raw_key"]).any():
            raise ValueError("Duplicate connectivity in distinct shortlist")
        variants = (*variants, "distinct")
        df = pd.concat([df, distinct], ignore_index=True)
    graph_sets = {}
    for view, filename in (("mass", "pubchem_graph.parquet"),
                           ("distinct", "pubchem_distinct_graph.parquet")):
        graph_file = OUT / filename
        if not graph_file.exists() or view not in variants:
            continue
        from ace_guarded import graph_harvest_order
        graph = pd.read_parquet(graph_file)
        g = df[df.variant == view].drop(columns=["fc2"], errors="ignore").merge(
            graph, on=["molecule_id", "row", "smiles"], how="left", validate="one_to_one")
        if g.fc2.isna().any() or len(graph) != len(g):
            raise ValueError("Stale PubChem graph scores")
        ranks = np.empty(len(g), dtype=int)
        for mid, batch in g.groupby("molecule_id"):
            order = graph_harvest_order(batch.harv_score, batch.fc2)
            ranks[batch.index[order]] = np.arange(1, len(order) + 1)
            if view == "distinct":
                graph_sets[mid] = (batch.canon_ik14.tolist(), batch.harv_score.to_numpy(),
                                   batch.fc2.to_numpy())
        tag = view + "_graph"
        df = pd.concat([df, g.assign(variant=tag, rank=ranks)], ignore_index=True)
        variants = (*variants, tag)
    truth = pd.concat([pd.read_parquet(BENCH / f"{p}_gt.parquet",
                                       columns=["molecule_id", "canon_ik14"]) for p in PANELS])
    assert truth.molecule_id.is_unique and truth.canon_ik14.is_unique
    answers = truth.set_index("molecule_id").canon_ik14.to_dict()
    rows = assess(q, df, answers, mass, keys, variants)
    rows.to_csv(OUT / "pubchem_paired.csv", index=False)
    report = {}
    for panel, g in rows.groupby("panel"):
        result = dict(n=len(g), raw_key_in_window=int(g.raw_match.sum()),
                      empty_windows=int((g.window == 0).sum()))
        for v in variants:
            ranks = g[v + "_rank"]
            stats = paired_stats(g.primary, g[v], ranks != g.primary_rank)
            stats["hit_counts"] = {str(k): int(ranks.between(1, k).sum()) for k in (1, 5, 25, 40)}
            stats["gained_25"] = int(((g.primary == 0) & (g[v] > 0)).sum())
            stats["lost_25"] = int(((g.primary > 0) & (g[v] == 0)).sum())
            stats["answer_rank_changed"] = stats.pop("changed")
            result[v] = stats
            print(panel, v, stats["hit_counts"], round(stats["mrr"], 5), stats["ci95"])
        report[panel] = result
    for name in ("fpnet_only", "primary", "external", "closed"):
        if name in ("external", "closed"):
            path = OUT / f"{name}_top25.parquet"
            if not path.exists():
                continue
            top = pd.read_parquet(path, columns=["molecule_id", "canon_ik14"])
        else:
            top = df[df.variant == name].sort_values("rank").dropna(subset=["canon_ik14"])
        anchors = top.drop_duplicates(["molecule_id", "canon_ik14"]).groupby("molecule_id").canon_ik14.agg(list)
        for tag, sets in (("rank2_rescue", None), ("graph_challenge", graph_sets)):
            if sets == {}:
                continue
            for panel, stats in assess_rescue(q, df, answers, anchors.to_dict(), sets).items():
                report[panel].setdefault(tag, {})[name] = stats
    (OUT / "pubchem_report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--partial", action="store_true", help="Smoke test without scoring")
    parser.add_argument("--distinct", action="store_true", help="Rerun using a unique structure budget")
    parser.add_argument("--jobs", type=int, default=24)
    args = parser.parse_args()
    generate(args.partial, args.jobs, args.distinct)
    if not args.partial:
        evaluate()
