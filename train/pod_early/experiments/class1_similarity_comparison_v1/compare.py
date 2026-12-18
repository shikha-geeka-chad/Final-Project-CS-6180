"""Compare Class 1 similarity scores on identical frozen cosine candidates.

This is a scorer ablation only: mass/polarity filtering, query spectrum,
candidate structures, and the reference spectrum chosen by square-root cosine
are held fixed. The ranker is not trained. Tune is used for method selection;
confirmation identities were already examined by an earlier matcher study,
so confirmation results are comparative development evidence.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "experiments/class1_pairwise_reranker_fixed_v1"
OUT = Path(__file__).resolve().parent
LOG4 = math.log(4.0)
TOL = 0.02


def match_indices(qm: np.ndarray, rm: np.ndarray, qi: np.ndarray, ri: np.ndarray):
    if not len(qm) or not len(rm):
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    right = np.searchsorted(rm, qm)
    left = np.clip(right - 1, 0, len(rm) - 1)
    right = np.clip(right, 0, len(rm) - 1)
    selected = np.where(np.abs(rm[right] - qm) < np.abs(rm[left] - qm), right, left)
    valid = np.abs(rm[selected] - qm) <= TOL
    qidx, ridx = np.flatnonzero(valid), selected[valid]
    if not len(qidx):
        return qidx, ridx
    starts = np.r_[0, np.flatnonzero(np.diff(ridx)) + 1]
    if len(starts) != len(ridx):
        products = qi[qidx] * ri[ridx]
        ends = np.r_[starts[1:], len(ridx)]
        take = [a + int(np.argmax(products[a:b])) for a, b in zip(starts, ends)]
        qidx, ridx = qidx[take], ridx[take]
    return qidx, ridx


def score_pair(q, r):
    qm, qw = q
    rm, rw = r
    qidx, ridx = match_indices(qm, rm, qw, rw)
    if not len(qidx):
        return {"cosine_sqrt": 0.0, "cosine_linear": 0.0, "entropy_weighted": 0.0}
    sqrt_score = float(min(1.0, np.sum(qw[qidx] * rw[ridx])))
    qlin, rlin = qw * qw, rw * rw
    qlin = qlin / max(float(np.linalg.norm(qlin)), 1e-30)
    rlin = rlin / max(float(np.linalg.norm(rlin)), 1e-30)
    linear_score = float(min(1.0, np.sum(qlin[qidx] * rlin[ridx])))

    # Existing spectral-entropy equation, applied to the same peak alignment.
    qp, rp = qw * qw, rw * rw
    qp = qp / max(float(qp.sum()), 1e-30)
    rp = rp / max(float(rp.sum()), 1e-30)
    h = float(-np.sum(qp * np.log(np.maximum(qp, 1e-30))))
    weight = 1.0 if h >= 3.0 else 0.25 + 0.25 * h
    qp = qp ** weight
    qp = qp / max(float(qp.sum()), 1e-30)
    h = float(-np.sum(rp * np.log(np.maximum(rp, 1e-30))))
    weight = 1.0 if h >= 3.0 else 0.25 + 0.25 * h
    rp = rp ** weight
    rp = rp / max(float(rp.sum()), 1e-30)
    a, b = qp[qidx], rp[ridx]
    both = a + b
    entropy = float(np.clip(np.sum(both * np.log(np.maximum(both, 1e-30))
                             - a * np.log(np.maximum(a, 1e-30))
                             - b * np.log(np.maximum(b, 1e-30))) / LOG4, 0.0, 1.0))
    return {"cosine_sqrt": sqrt_score, "cosine_linear": linear_score,
            "entropy_weighted": entropy}


def get_spectrum(row, rowpos, offsets, mz, weights):
    j = rowpos[int(row)]
    lo, hi = int(offsets[j]), int(offsets[j + 1])
    return mz[lo:hi], weights[lo:hi]


def evaluate(tasks, pairs, method):
    rows = []
    for task in tasks.itertuples(index=False):
        group = pairs[pairs.metric_key.eq(task.metric_key)]
        if group.empty:
            rows.append({"metric_key": task.metric_key, "rank": None, "rr25": 0.0,
                         "candidate_count": 0, "truth_present": False})
            continue
        ranked = group.sort_values([method, "candidate_key"], ascending=[False, True], kind="stable")
        keys = ranked.candidate_key.tolist()
        rank = keys.index(task.metric_key) + 1 if task.metric_key in keys else None
        rows.append({"metric_key": task.metric_key, "rank": rank,
                     "rr25": 1.0 / rank if rank and rank <= 25 else 0.0,
                     "candidate_count": len(keys), "truth_present": rank is not None})
    per = pd.DataFrame(rows)
    summary = {"structures": len(per), "candidate_recall": int(per.truth_present.sum()),
               "top1": int(per["rank"].eq(1).sum()), "top5": int(per["rank"].le(5).fillna(False).sum()),
               "top25": int(per["rank"].le(25).fillna(False).sum()),
               "mrr_at_25": float(per.rr25.mean())}
    return per, summary


def run(partition):
    started = time.perf_counter()
    tasks = pd.read_csv(SOURCE / f"{partition}_tasks.csv")
    pairs = pd.read_parquet(SOURCE / f"{partition}_cosine_top50.parquet")
    rows = np.load(SOURCE / "spectrum_rows.npy", mmap_mode="r")
    offsets = np.load(SOURCE / "spectrum_offsets.npy", mmap_mode="r")
    mz = np.load(SOURCE / "spectrum_mz.npy", mmap_mode="r")
    weights = np.load(SOURCE / "spectrum_weights.npy", mmap_mode="r")
    rowpos = {int(row): i for i, row in enumerate(rows)}
    # All stored query/reference rows are from the frozen packed corpus.
    required = set(pairs.query_row.astype(int)) | set(pairs.reference_row.astype(int))
    missing = required - set(rowpos)
    if missing:
        raise RuntimeError(f"{len(missing)} rows absent from frozen spectral bank")
    score_started = time.perf_counter()
    scores = []
    for record in pairs.itertuples(index=False):
        q = get_spectrum(record.query_row, rowpos, offsets, mz, weights)
        r = get_spectrum(record.reference_row, rowpos, offsets, mz, weights)
        scores.append(score_pair(q, r))
    pair_scoring_seconds = time.perf_counter() - score_started
    scoreframe = pd.DataFrame(scores)
    scored = pd.concat([pairs.reset_index(drop=True), scoreframe], axis=1)
    results = {}
    summaries = {}
    for method in scoreframe.columns:
        per, summary = evaluate(tasks, scored, method)
        per.to_csv(OUT / f"{partition}_{method}_per_structure.csv", index=False)
        summaries[method] = summary
        results[method] = per
    # Check the original square-root cosine rankings against the saved scores.
    saved = pd.read_parquet(SOURCE / f"{partition}_scored_candidates.parquet")
    base_per, base_summary = evaluate(tasks, scored, "cosine_sqrt")
    baseline_truth_rank = saved[saved.candidate_key.eq(saved.metric_key)][["metric_key", "cosine_rank"]]
    joined = base_per.merge(baseline_truth_rank, on="metric_key", how="left")
    matching = int((joined["rank"].fillna(-1) == joined["cosine_rank"].fillna(-1)).sum())
    return summaries, {"saved_rank_match_count": matching, "structures": len(tasks),
                      "same_cosine_candidate_pairs": len(pairs), "pair_rows_with_truth": int(pairs.candidate_key.eq(pairs.metric_key).sum()),
                      "all_three_scorers_pair_scoring_seconds": pair_scoring_seconds,
                      "total_seconds_including_ranking_and_io": time.perf_counter() - started}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary, checks = {}, {}
    for partition in ("tune", "confirm"):
        summary[partition], checks[partition] = run(partition)
    out = {"protocol": "same frozen cosine top-50 candidate/reference pairs; mass/polarity filter and query aggregation unchanged; cosine sqrt baseline reproduction check; rank by candidate mean score; score once per identity",
           "selection": "choose scorer by tune MRR@25 only; confirmation set is comparative because prior matcher study already evaluated it",
           "summary": summary, "checks": checks}
    (OUT / "results.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
