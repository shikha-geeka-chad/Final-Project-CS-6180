"""Test one wider fragment tolerance on the expanded-bank Class 1 pipeline.

Only the fragment matching tolerance changes from 0.02 to 0.05 Da. The full
reference bank, query tasks, identity exclusions, mass/polarity filters, peak
cleaning thresholds and limits, cosine reference selection, weighted-entropy
formula, and top-k budgets are reused from the frozen reference-expansion v1.
"""
from __future__ import annotations

import importlib.util
import json
import resource
import sqlite3
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
BASE = ROOT / "experiments/class1_reference_expansion_entropy_v1"
BASE_SCRIPT = BASE / "run.py"
TOL = 0.05


def load_reference_expansion_module():
    spec = importlib.util.spec_from_file_location("class1_reference_expansion_v1", BASE_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    started = time.perf_counter()
    refexp = load_reference_expansion_module()
    # This process gets its own imported modules; preserve preprocessing and
    # alter only the matching tolerance used by cosine and weighted entropy.
    refexp.cosine_run.SETTINGS["fragment_mz_tolerance_da"] = TOL
    refexp.entropy_compare.TOL = TOL
    tasks = pd.read_csv(BASE / "confirm_tasks.csv")
    identities = pd.read_csv(BASE / "eligible_identity_partitions.csv")
    partitions = dict(zip(identities.metric_key, identities.partition))
    tasks.to_csv(HERE / "confirm_tasks.csv", index=False)
    identities.to_csv(HERE / "eligible_identity_partitions.csv", index=False)
    corpus = pd.read_parquet(ROOT / "experiments/class1_pairwise_reranker_fixed_v1/cross_library_rows.parquet",
                             columns=["train_row_index", "partition"])
    old_bank = pd.read_parquet(ROOT / "experiments/class1_pairwise_reranker_fixed_v1/reference_bank.parquet",
                               columns=["train_row_index", "partition"])
    capped_rows = set(old_bank[old_bank.partition.isin(["train", "confirm"])].train_row_index.astype(int))
    metadata = refexp.scan_uncapped_rows(partitions)
    assert capped_rows.issubset(set(metadata.train_row_index.astype(int)))
    assert set(tasks.metric_key).issubset(partitions)
    spectra = refexp.peak_rows(metadata, set(metadata.train_row_index.astype(int)))
    metadata = metadata[metadata.train_row_index.map(lambda r: len(spectra[int(r)][0]) >= 3)].copy()
    refs = metadata[metadata.metric_key.map(partitions).isin(["train", "confirm"])].copy()

    # Empty capped rows skip an unnecessary second ranking; this run's only
    # evaluation path is expanded-bank 0.05 Da.
    per, candidate_top50 = refexp.retrieve(tasks, refs, spectra, set())
    keyset = set(candidate_top50.candidate_key)
    db = sqlite3.connect(f"file:{ROOT / 'splits/fixed_v1/structure_keys.sqlite'}?mode=ro", uri=True)
    key_to_smiles = {}
    for smiles, key in db.execute("SELECT smiles,metric_key FROM structures"):
        if key in keyset:
            key_to_smiles.setdefault(key, smiles)
    db.close()
    candidate_top50["predicted_smiles"] = candidate_top50.candidate_key.map(key_to_smiles)
    candidate_top50.to_csv(HERE / "tolerance_005_candidate_top50.csv", index=False)
    candidate_top50.to_parquet(HERE / "tolerance_005_candidate_top50.parquet", index=False)
    candidates = candidate_top50[candidate_top50["rank"].le(25)].copy()

    base_per = pd.read_csv(BASE / "expanded_per_structure.csv")
    base_top50 = pd.read_parquet(BASE / "expanded_candidate_scores.parquet")
    old_ranks = base_per[["metric_key", "truth_expanded_entropy_rank", "truth_in_expanded_cosine_top50",
                          "expanded_wrong_max_cosine"]].rename(columns={
                              "truth_expanded_entropy_rank": "baseline_002_entropy_rank",
                              "truth_in_expanded_cosine_top50": "baseline_002_truth_in_cosine_top50",
                              "expanded_wrong_max_cosine": "baseline_002_wrong_max_cosine"})
    paired = per.merge(old_ranks, on="metric_key", how="left")
    paired["baseline_002_rr25"] = paired.baseline_002_entropy_rank.map(
        lambda r: 1.0 / r if pd.notna(r) and r <= 25 else 0.0)
    paired["tolerance_005_rr25"] = paired.truth_expanded_entropy_rank.map(
        lambda r: 1.0 / r if pd.notna(r) and r <= 25 else 0.0)
    paired["rank1_gain"] = paired.truth_expanded_entropy_rank.eq(1) & ~paired.baseline_002_entropy_rank.eq(1)
    paired["rank1_loss"] = paired.baseline_002_entropy_rank.eq(1) & ~paired.truth_expanded_entropy_rank.eq(1)
    paired["top25_gain"] = paired.truth_expanded_entropy_rank.le(25) & ~paired.baseline_002_entropy_rank.le(25)
    paired["top25_loss"] = paired.baseline_002_entropy_rank.le(25) & ~paired.truth_expanded_entropy_rank.le(25)
    paired["rank1_baseline"] = paired.baseline_002_entropy_rank.eq(1)
    paired["rank1_tolerance_005"] = paired.truth_expanded_entropy_rank.eq(1)
    paired["remaining31_baseline_miss"] = ~paired.baseline_002_truth_in_cosine_top50

    # The original error cohorts are frozen from the 0.02 expanded-bank run.
    absent = paired[paired.remaining31_baseline_miss].copy()
    absent["tolerance_005_candidate_recovered"] = absent.truth_in_expanded_cosine_top50
    absent.to_csv(HERE / "baseline_31_candidate_misses.csv", index=False)
    rank_errors = paired[paired.baseline_002_entropy_rank.gt(1) & paired.baseline_002_entropy_rank.le(25)].copy()
    rank_errors.to_csv(HERE / "baseline_75_ranking_errors.csv", index=False)
    new_misses = per[~per.truth_in_expanded_cosine_top50].copy()
    new_rank_errors = per[per.truth_expanded_entropy_rank.gt(1) & per.truth_expanded_entropy_rank.le(25)].copy()
    new_misses.to_csv(HERE / "tolerance_005_candidate_misses.csv", index=False)
    new_rank_errors.to_csv(HERE / "tolerance_005_ranking_errors.csv", index=False)
    per.to_csv(HERE / "tolerance_005_per_structure.csv", index=False)
    paired.to_csv(HERE / "paired_comparison.csv", index=False)
    candidates.to_csv(HERE / "tolerance_005_ranked_top25.csv", index=False)
    candidates.to_parquet(HERE / "tolerance_005_ranked_top25.parquet", index=False)

    wrong_delta = per.expanded_wrong_max_cosine - paired.baseline_002_wrong_max_cosine
    newly_matchable = pd.read_csv(BASE / "newly_matchable_truths_uncapped_source.csv")
    cohort = paired[paired.metric_key.isin(newly_matchable.metric_key)]
    base75 = paired[paired.baseline_002_entropy_rank.gt(1) & paired.baseline_002_entropy_rank.le(25)]
    total = len(paired)
    result = {"protocol": "expanded reference bank; cosine selects best reference per official key; weighted entropy reorders cosine top50; only fragment matching tolerance changed from 0.02 to 0.05 Da",
              "tolerance_da": TOL,
              "evaluation_identities": total,
              "baseline_error_partition_at_0p02": {"truth_absent_from_cosine_top50": int((~paired.baseline_002_truth_in_cosine_top50).sum()),
                                                     "truth_in_entropy_top25_but_not_rank1": int((paired.baseline_002_entropy_rank.gt(1) & paired.baseline_002_entropy_rank.le(25)).sum()),
                                                     "truth_rank1": int(paired.baseline_002_entropy_rank.eq(1).sum())},
              "baseline_002": {"candidate_recall_top50": int(paired.baseline_002_truth_in_cosine_top50.sum()),
                               "rank1": int(paired.baseline_002_entropy_rank.eq(1).sum()),
                               "top5": int(paired.baseline_002_entropy_rank.le(5).sum()),
                               "top25": int(paired.baseline_002_entropy_rank.le(25).sum()),
                               "mrr_at_25": float(paired.baseline_002_rr25.mean())},
              "tolerance_005": {"candidate_recall_top50": int(per.truth_in_expanded_cosine_top50.sum()),
                                "rank1": int(per.truth_expanded_entropy_rank.eq(1).sum()),
                                "top5": int(per.truth_expanded_entropy_rank.le(5).sum()),
                                "top25": int(per.truth_expanded_entropy_rank.le(25).sum()),
                                "mrr_at_25": float(paired.tolerance_005_rr25.mean()),
                                "error_partition": {"truth_absent_from_cosine_top50": len(new_misses),
                                                    "truth_in_entropy_top25_but_not_rank1": len(new_rank_errors),
                                                    "truth_rank1": int(per.truth_expanded_entropy_rank.eq(1).sum())}},
              "paired_changes": {"mrr_delta": float(paired.tolerance_005_rr25.mean()-paired.baseline_002_rr25.mean()),
                                 "rank1_gains": int(paired.rank1_gain.sum()), "rank1_losses": int(paired.rank1_loss.sum()),
                                 "top25_gains": int(paired.top25_gain.sum()), "top25_losses": int(paired.top25_loss.sum())},
              "baseline_31_candidate_misses": {"candidate_list_recovered": int(absent.truth_in_expanded_cosine_top50.sum()),
                                               "rank1": int(absent.truth_expanded_entropy_rank.eq(1).sum()),
                                               "top5": int(absent.truth_expanded_entropy_rank.le(5).sum()),
                                               "top25": int(absent.truth_expanded_entropy_rank.le(25).sum()),
                                               "still_absent_from_candidate_list": int((~absent.truth_in_expanded_cosine_top50).sum())},
              "baseline_75_ranking_errors": {"count": len(base75),
                                             "moved_to_rank1": int(base75.truth_expanded_entropy_rank.eq(1).sum()),
                                             "still_rank2_to_25": int((base75.truth_expanded_entropy_rank.gt(1) & base75.truth_expanded_entropy_rank.le(25)).sum()),
                                             "fell_out_of_top25": int((~base75.truth_expanded_entropy_rank.le(25)).sum())},
              "baseline_newly_matchable_truth_cohort": {"count": len(cohort),
                                                       "candidate_recall_top50": int(cohort.truth_in_expanded_cosine_top50.sum()),
                                                       "top25": int(cohort.truth_expanded_entropy_rank.le(25).sum()),
                                                       "rank1": int(cohort.truth_expanded_entropy_rank.eq(1).sum())},
              "wrong_candidate_strength": {"queries_max_wrong_cosine_increased": int(wrong_delta.gt(1e-12).sum()),
                                           "mean_max_wrong_cosine_delta": float(wrong_delta.mean()),
                                           "median_max_wrong_cosine_delta": float(wrong_delta.median())},
              "runtime_seconds": time.perf_counter()-started,
              "peak_rss_mb": float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),
              "note": "The 31 and 75 cohorts are frozen from the 0.02 expanded-bank baseline. This confirmation set has already been inspected; results are comparative development evidence."}
    (HERE / "results.json").write_text(json.dumps(result, indent=2)+"\n")
    settings = {"reference_bank": "same 709,208-row expanded source bank as class1_reference_expansion_entropy_v1",
                "changed_parameter": {"fragment_mz_tolerance_da": {"baseline": 0.02, "experiment": TOL}},
                "all_other_parameters": "unchanged from class1_reference_expansion_entropy_v1/settings.json",
                "matching": "direct peak matches only; no precursor-shifted matching",
                "preprocessing": "same 0.005 intensity floor, precursor+2 Da ceiling, top-256 cap, square-root transform and L2 normalization",
                "identity_key": "official tautomer-normalized connectivity key"}
    (HERE / "settings.json").write_text(json.dumps(settings, indent=2)+"\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
