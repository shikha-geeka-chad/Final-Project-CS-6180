"""Paired generated-only comparison on the unchanged 300-structure development set."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "spectrum_smiles_generation_full_v1"


def main():
    old_run = OLD / "development"
    new_run = HERE / "development"
    old_result = json.loads((old_run / "evaluation_results.json").read_text())
    new_result = json.loads((new_run / "evaluation_results.json").read_text())
    old = pd.read_csv(old_run / "per_structure_results.csv").sort_values("sample_id").reset_index(drop=True)
    new = pd.read_csv(new_run / "per_structure_results.csv").sort_values("sample_id").reset_index(drop=True)
    assert len(old) == len(new) == 300
    assert old[["sample_id", "truth_metric_key"]].equals(new[["sample_id", "truth_metric_key"]])
    assert old_result["raw_generated_strings"] == new_result["raw_generated_strings"] == 1937*32
    columns = ["sample_id", "truth_metric_key", "query_spectra"]
    paired = old[columns].copy()
    metrics = ["raw_generated_strings", "complete_valid_strings_before_dedup",
               "distinct_keys_after_dedup", "mass_compatible_distinct_keys",
               "correct_generated_in_pool", "correct_mass_compatible_in_pool",
               "correct_rank_at_25", "reciprocal_rank_at_25"]
    for metric in metrics:
        paired[f"v1_{metric}"] = old[metric]
        paired[f"v2_{metric}"] = new[metric]
    paired["reciprocal_rank_gain"] = paired.v2_reciprocal_rank_at_25-paired.v1_reciprocal_rank_at_25
    paired.to_csv(HERE / "paired_per_structure.csv", index=False)
    changes = {}
    for column, mode in (("correct_generated_in_pool", "boolean"),
                         ("mass_compatible_distinct_keys", "positive"),
                         ("correct_rank_at_25", "rank25")):
        if mode == "boolean":
            a = old[column].astype(bool)
            b = new[column].astype(bool)
        elif mode == "positive":
            a = old[column].gt(0)
            b = new[column].gt(0)
        else:
            a = old[column].le(25)
            b = new[column].le(25)
        changes[column] = {"gained": int((~a & b).sum()),
                           "lost": int((a & ~b).sum()),
                           "both": int((a & b).sum()),
                           "neither": int((~a & ~b).sum())}
    for cutoff in (1, 5):
        a, b = old.correct_rank_at_25.le(cutoff), new.correct_rank_at_25.le(cutoff)
        changes[f"correct_within_rank{cutoff}"] = {
            "gained": int((~a & b).sum()), "lost": int((a & ~b).sum()),
            "both": int((a & b).sum()), "neither": int((~a & ~b).sum())}
    rr = paired.reciprocal_rank_gain
    comparison = {
        "denominator": 300,
        "same_official_structure_keys_and_query_spectra": True,
        "same_candidate_budget": "32 beams for each of 1,937 development spectra",
        "same_scoring": "official key, mean length-normalized SMILES likelihood across all query spectra, ±10 ppm query-derived mass, top 25",
        "v1": {k: old_result[k] for k in ("next_token_nll", "raw_generated_strings", "rdkit_parseable_strings", "rdkit_parseable_percent", "molecules_with_mass_compatible_candidate", "correct_structure_generated_anywhere", "correct_at_rank1", "correct_within_rank5", "correct_within_rank25", "mrr_at_25")},
        "v2": {k: new_result[k] for k in ("next_token_nll", "raw_generated_strings", "rdkit_parseable_strings", "rdkit_parseable_percent", "molecules_with_mass_compatible_candidate", "correct_structure_generated_anywhere", "correct_at_rank1", "correct_within_rank5", "correct_within_rank25", "mrr_at_25")},
        "distinct_generated_keys_per_molecule": {
            "v1_mean": float(old.distinct_keys_after_dedup.mean()),
            "v2_mean": float(new.distinct_keys_after_dedup.mean()),
            "v1_median": float(old.distinct_keys_after_dedup.median()),
            "v2_median": float(new.distinct_keys_after_dedup.median())},
        "paired_changes": changes,
        "mrr_per_molecule": {"improved": int(rr.gt(0).sum()),
                             "worsened": int(rr.lt(0).sum()),
                             "unchanged": int(rr.eq(0).sum()),
                             "mean_gain": float(rr.mean())},
        "final_holdout_used": False,
    }
    (HERE / "comparison_results.json").write_text(json.dumps(comparison, indent=2) + "\n")
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
