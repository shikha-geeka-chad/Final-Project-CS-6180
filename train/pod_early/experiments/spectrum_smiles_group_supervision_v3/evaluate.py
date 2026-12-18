"""Score generated candidates once per unseen structure with the official key."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
from data import Corpus  # noqa: E402
from train import development_nll, make_model  # noqa: E402


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--partition", choices=("development",), required=True)
    args = parser.parse_args()
    phase = args.partition
    out_dir = HERE / phase
    assert (out_dir / "ranked_top25.csv").exists(), "Save predictions before opening labels"
    assert not (out_dir / "evaluation_results.json").exists(), "This partition has already been evaluated"
    development_freeze = json.loads((HERE / "development_freeze.json").read_text())
    assert sha256(HERE / "evaluate.py") == development_freeze["v3_evaluation_code_sha256"]
    assert sha256(HERE / "best.pt") == development_freeze["v3_checkpoint_sha256"]
    if phase == "final_holdout":
        freeze = json.loads((HERE / "generation_freeze.json").read_text())
        assert sha256(HERE / "best.pt") == freeze["checkpoint_sha256"]
        assert sha256(HERE / "evaluate.py") == freeze["evaluation_code_sha256"]
        assert (HERE / "development/evaluation_results.json").exists()
    truth = pd.read_csv(out_dir / "truth_mapping.csv").set_index("sample_id")
    counts = pd.read_csv(out_dir / "candidate_counts.csv").set_index("sample_id")
    pool = pd.read_parquet(out_dir / "pooled_candidates.parquet")
    ranked = pd.read_csv(out_dir / "ranked_top25.csv")
    raw = pd.read_parquet(out_dir / "generated_per_spectrum.parquet",
                          columns=["rdkit_parseable", "complete_valid_candidate"])
    assert len(truth) == len(counts) == 300 and not ranked.duplicated(["sample_id", "candidate_key"]).any()
    if len(ranked):
        assert ranked.groupby("sample_id").size().max() <= 25
    rows = []
    for sample_id, key in truth.metric_key.items():
        group = pool[pool.sample_id.eq(sample_id)]
        correct = group.candidate_key.eq(key)
        generated = bool(correct.any())
        mass_ok = bool((correct & group.mass_compatible).any())
        hits = ranked[ranked.sample_id.eq(sample_id) & ranked.candidate_key.eq(key)]
        rank = int(hits.iloc[0]["rank"]) if len(hits) else None
        rec = counts.loc[sample_id]
        rows.append({"sample_id": sample_id, "truth_metric_key": key,
                     "query_spectra": int(rec.query_spectra),
                     "raw_generated_strings": int(rec.raw_generated_strings),
                     "complete_valid_strings_before_dedup": int(rec.complete_valid_strings_before_dedup),
                     "distinct_keys_after_dedup": int(rec.distinct_official_keys_after_dedup),
                     "mass_compatible_distinct_keys": int(rec.mass_compatible_distinct_keys),
                     "correct_generated_in_pool": generated,
                     "correct_mass_compatible_in_pool": mass_ok,
                     "correct_rank_at_25": rank,
                     "reciprocal_rank_at_25": 1/rank if rank is not None and rank <= 25 else 0.0})
    result = pd.DataFrame(rows).sort_values("sample_id")
    result.to_csv(out_dir / "per_structure_results.csv", index=False)
    settings = json.loads((HERE / "dataset_settings.json").read_text())
    vocabulary = json.loads((HERE / "vocab.json").read_text())
    checkpoint = torch.load(HERE / "best.pt", map_location="cpu", weights_only=False)
    model = make_model(settings, vocabulary).cuda().eval()
    model.load_state_dict(checkpoint["model"])
    corpus = Corpus()
    indices = corpus.development_indices if phase == "development" else corpus.final_indices
    token_nll = development_nll(model, corpus, indices)
    rank = result.correct_rank_at_25
    summary = {"partition": phase, "structures": len(result), "spectra": len(indices),
               "checkpoint_selected_epoch": checkpoint["selected_epoch"],
               "next_token_nll": token_nll,
               "raw_generated_strings": len(raw),
               "rdkit_parseable_strings": int(raw.rdkit_parseable.sum()),
               "rdkit_parseable_percent": float(100*raw.rdkit_parseable.mean()),
               "complete_valid_candidates": int(raw.complete_valid_candidate.sum()),
               "molecules_with_mass_compatible_candidate": int(result.mass_compatible_distinct_keys.gt(0).sum()),
               "molecules_with_mass_compatible_candidate_percent": float(100*result.mass_compatible_distinct_keys.gt(0).mean()),
               "correct_structure_generated_anywhere": int(result.correct_generated_in_pool.sum()),
               "correct_structure_generated_anywhere_percent": float(100*result.correct_generated_in_pool.mean()),
               "correct_structure_mass_compatible": int(result.correct_mass_compatible_in_pool.sum()),
               "correct_at_rank1": int(rank.eq(1).sum()),
               "rank1_accuracy_percent": float(100*rank.eq(1).mean()),
               "correct_within_rank5": int(rank.le(5).sum()),
               "rank5_accuracy_percent": float(100*rank.le(5).mean()),
               "correct_within_rank25": int(rank.le(25).sum()),
               "rank25_accuracy_percent": float(100*rank.le(25).mean()),
               "mrr_at_25": float(result.reciprocal_rank_at_25.mean()),
               "candidate_counts": {"raw_before_dedup_total": int(result.raw_generated_strings.sum()),
                                    "complete_valid_before_dedup_total": int(result.complete_valid_strings_before_dedup.sum()),
                                    "distinct_official_keys_total": int(result.distinct_keys_after_dedup.sum()),
                                    "mass_compatible_distinct_keys_total": int(result.mass_compatible_distinct_keys.sum()),
                                    "median_raw_per_molecule": float(result.raw_generated_strings.median()),
                                    "median_distinct_per_molecule": float(result.distinct_keys_after_dedup.median()),
                                    "median_mass_compatible_per_molecule": float(result.mass_compatible_distinct_keys.median())},
               "denominator": "all 300 unseen structures; missing or invalid generated candidates score zero",
               "no_pubchem_retrieval_or_formula_input": True}
    (out_dir / "evaluation_results.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
