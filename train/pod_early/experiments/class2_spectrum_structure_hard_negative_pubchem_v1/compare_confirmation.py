"""Compare selected hard-negative checkpoint with existing V1 on same 200."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
NEW = HERE / "rankings/selected_confirm/candidate_rank_metadata.csv"
OLD = HERE / "rankings/baseline_v1_confirm/candidate_rank_metadata.csv"


def scores(ranks):
    r = pd.to_numeric(ranks, errors="coerce")
    values = r.to_numpy(dtype=np.float64)
    rr = np.where(values <= 25, 1 / np.maximum(values, 1), 0.0)
    return {
        "rank1": int((values == 1).sum()),
        "top5": int((values <= 5).sum()),
        "top25": int((values <= 25).sum()),
        "top1000": int((values <= 1000).sum()),
        "mrr25": float(rr.mean()),
    }


def paired(old, new):
    a = pd.to_numeric(old, errors="coerce").fillna(np.inf)
    b = pd.to_numeric(new, errors="coerce").fillna(np.inf)
    return {
        "top25_gains": int(((a > 25) & (b <= 25)).sum()),
        "top25_losses": int(((a <= 25) & (b > 25)).sum()),
        "rank1_gains": int(((a != 1) & (b == 1)).sum()),
        "rank1_losses": int(((a == 1) & (b != 1)).sum()),
    }


def main():
    old = pd.read_csv(OLD)
    new = pd.read_csv(NEW)
    assert len(old) == len(new) == 200
    old = old.rename(columns={"truth_rank_fp": "base_fp_rank", "truth_rank_multitask": "base_group_ring_rank"})
    new = new.rename(columns={"truth_rank_fp": "new_fp_rank", "truth_rank_multitask": "new_group_ring_rank"})
    merged = old.merge(new, on="metric_key", suffixes=("_base", "_new"), validate="one_to_one")
    assert len(merged) == 200
    for field in ("window_rows", "pool_keys", "truth_in_window"):
        left = merged[f"{field}_base"]
        right = merged[f"{field}_new"]
        assert (left.fillna(False) == right.fillna(False)).all(), f"Candidate-list mismatch in {field}"
    per_molecule = merged[[
        "metric_key", "truth_in_window_base", "window_rows_base", "pool_keys_base",
        "base_fp_rank", "base_group_ring_rank", "new_fp_rank", "new_group_ring_rank",
    ]].copy()
    per_molecule["fp_rank_delta_new_minus_base"] = pd.to_numeric(per_molecule.new_fp_rank, errors="coerce") - pd.to_numeric(per_molecule.base_fp_rank, errors="coerce")
    per_molecule["group_ring_rank_delta_new_minus_base"] = pd.to_numeric(per_molecule.new_group_ring_rank, errors="coerce") - pd.to_numeric(per_molecule.base_group_ring_rank, errors="coerce")
    per_molecule.to_csv(HERE / "confirmation_per_molecule.csv", index=False)
    result = {
        "evaluation": "same existing 200 identity-disjoint confirmation molecules; comparative development because this set was previously inspected",
        "candidate_lists_identical": True,
        "candidate_list_check": "same mass-window PubChem rows, deduplicated official keys, per molecule; asserted window rows, pool keys, and truth coverage are identical",
        "truth_mass_window_coverage": int(merged.truth_in_window_base.sum()),
        "baseline_v1_fingerprint_only": scores(merged.base_fp_rank),
        "baseline_v1_fingerprint_plus_groups_rings": scores(merged.base_group_ring_rank),
        "hard_negative_finetune_fingerprint_only": scores(merged.new_fp_rank),
        "hard_negative_finetune_fingerprint_plus_groups_rings": scores(merged.new_group_ring_rank),
        "paired_vs_baseline_fingerprint_only": paired(merged.base_fp_rank, merged.new_fp_rank),
        "paired_vs_baseline_groups_rings": paired(merged.base_group_ring_rank, merged.new_group_ring_rank),
        "per_molecule_csv": "confirmation_per_molecule.csv",
        "ranked_candidates": "rankings/selected_confirm/candidate_ranked_top1000.parquet",
    }
    (HERE / "confirmation_comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
