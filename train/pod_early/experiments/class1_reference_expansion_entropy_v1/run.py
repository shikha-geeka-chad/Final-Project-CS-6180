"""Expand the reference bank and rerun cosine candidate retrieval + entropy ranking.

The only intervention is removing the corpus builder's two-row-per-
(structure, library, polarity) cap. Query identities, query rows, eligible identity
set, reference partition policy, mass/polarity gates, peak cleaning, cosine
reference selection, weighted entropy scoring, and top-50 candidate budget are
otherwise held fixed.
"""
from __future__ import annotations

import hashlib
import json
import resource
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
PAIR = ROOT / "experiments/class1_pairwise_reranker_fixed_v1"
ENTROPY = ROOT / "experiments/class1_similarity_comparison_v1"
TRAIN = ROOT / "data/train.parquet"
sys.path.insert(0, str(ROOT / "experiments/class1_cosine_fixed_v1"))
import run as cosine_run  # noqa: E402
sys.path.insert(0, str(ENTROPY))
import compare as entropy_compare  # noqa: E402
sys.path.insert(0, str(ROOT / "scripts"))
from fixed_split import neutral_mass  # noqa: E402

TOP_CANDIDATES = 50
TOP_OUTPUT = 25
MASS_PPM = 10.0


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def peak_rows(metadata: pd.DataFrame, needed: set[int]) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Load and clean only selected source rows via the existing baseline loader."""
    precursors = dict(zip(metadata.train_row_index.astype(int), metadata.precursor_mz.astype(float)))
    loaded = cosine_run.load_selected_peaks(pq.ParquetFile(TRAIN), precursors)
    # The original packed matcher stores both arrays as float32. Keep that
    # numerical representation so capped-bank ranks reproduce exactly.
    return {row: (mz.astype(np.float32), intensity.astype(np.float32))
            for row, (mz, intensity) in loaded.items()}


def scan_uncapped_rows(partitions: dict[str, str]) -> pd.DataFrame:
    """Scan all source acquisitions for the already-frozen eligible identities."""
    db = sqlite3.connect(f"file:{ROOT / 'splits/fixed_v1/structure_keys.sqlite'}?mode=ro", uri=True)
    # The key cache is small enough to map once; only identities in this corpus
    # are retained in the map used during the Parquet scan.
    query = "SELECT smiles,metric_key FROM structures"
    smiles_to_key = {s: k for s, k in db.execute(query) if k in partitions}
    db.close()
    parquet = pq.ParquetFile(TRAIN)
    cols_needed = ["normalized_smiles", "ingest_lib", "ionization_mode", "adduct", "precursor_mz", "num_peaks"]
    records = []
    absolute = 0
    for batch in parquet.iter_batches(batch_size=65536, columns=cols_needed):
        cols = [c.to_pylist() for c in batch.columns]
        for j, (smi, lib, mode, adduct, precursor, n_peaks) in enumerate(zip(*cols)):
            key = smiles_to_key.get(smi)
            if key is None or partitions[key] not in ("train", "confirm"):
                continue
            if not lib or lib.startswith("enveda") or mode not in ("positive", "negative"):
                continue
            if n_peaks is None or n_peaks < 3:
                continue
            mass = neutral_mass(precursor, adduct)
            if mass is None:
                continue
            records.append((absolute + j, key, lib, mode, adduct, float(precursor), float(mass), int(n_peaks)))
        absolute += batch.num_rows
        if absolute % 524288 < batch.num_rows:
            print(f"Scanned {absolute:,}/{parquet.metadata.num_rows:,}; retained {len(records):,} uncapped eligible rows", flush=True)
    result = pd.DataFrame(records, columns=["train_row_index", "metric_key", "library", "ionization_mode",
                                           "adduct", "precursor_mz", "neutral_mass_da", "num_peaks"])
    result["train_row_index"] = result.train_row_index.astype(np.int64)
    return result


def retrieve(tasks: pd.DataFrame, refs: pd.DataFrame, spectra: dict[int, tuple[np.ndarray, np.ndarray]],
             capped_rows: set[int]):
    """Retrieve top cosine candidates in capped/full banks, score each by entropy."""
    indexes = {}
    for mode, part in refs.groupby("ionization_mode"):
        part = part.sort_values(["neutral_mass_da", "train_row_index"], kind="stable").reset_index(drop=True)
        indexes[mode] = (part.neutral_mass_da.to_numpy(float), part)
    output = []
    per_rows = []
    new_truth_source = set(pd.read_csv(ROOT / "experiments/class1_evidence_ranker_v1/uncapped_true_reference_audit.csv")
                           .query("best_uncapped_correct_cosine > 0").metric_key)
    for i, task in enumerate(tasks.itertuples(index=False), 1):
        masses, frame = indexes[task.query_mode]
        tol = float(task.query_mass_da) * MASS_PPM * 1e-6
        lo = int(np.searchsorted(masses, task.query_mass_da - tol, side="left"))
        hi = int(np.searchsorted(masses, task.query_mass_da + tol, side="right"))
        query_spec = spectra[int(task.query_row)]
        best_full: dict[str, tuple[float, int]] = {}
        best_capped: dict[str, tuple[float, int]] = {}
        mass_window_rows = 0
        for ref in frame.iloc[lo:hi].itertuples(index=False):
            if ref.metric_key == task.metric_key and ref.library == task.query_library:
                continue
            mass_window_rows += 1
            spec = spectra[int(ref.train_row_index)]
            score = cosine_run.cosine(query_spec, spec)
            if score > best_full.get(ref.metric_key, (0.0, -1))[0]:
                best_full[ref.metric_key] = (float(score), int(ref.train_row_index))
            if int(ref.train_row_index) in capped_rows and score > best_capped.get(ref.metric_key, (0.0, -1))[0]:
                best_capped[ref.metric_key] = (float(score), int(ref.train_row_index))

        rankings = {}
        all_candidates = {"expanded": best_full, "capped_rebuild": best_capped}
        for label, best in all_candidates.items():
            cos_order = sorted(best, key=lambda key: (-best[key][0], key))
            candidates = cos_order[:TOP_CANDIDATES]
            scored = []
            for ckey in candidates:
                cscore, refrow = best[ckey]
                escore = entropy_compare.score_pair(query_spec, spectra[refrow])["entropy_weighted"]
                scored.append((ckey, cscore, float(escore), refrow, cos_order.index(ckey) + 1))
            entropy_order = sorted(scored, key=lambda x: (-x[2], x[0]))
            rankings[label] = {"best": best, "cos_order": cos_order, "scored": scored,
                               "entropy_order": entropy_order}
        expanded = rankings["expanded"]
        capped = rankings["capped_rebuild"]
        new_keys = [x[0] for x in expanded["entropy_order"]]
        truth_candidate = task.metric_key in expanded["cos_order"][:TOP_CANDIDATES]
        truth_entropy_ranks = {label: next((j for j, x in enumerate(r["entropy_order"], 1) if x[0] == task.metric_key), None)
                               for label, r in rankings.items()}
        truth_cos_rank = next((j for j, k in enumerate(expanded["cos_order"][:TOP_CANDIDATES], 1) if k == task.metric_key), None)
        old_keys = [x[0] for x in capped["entropy_order"]]
        old_rank = next((j for j, x in enumerate(capped["entropy_order"], 1) if x[0] == task.metric_key), None)
        old_cos_top = set(capped["cos_order"][:TOP_CANDIDATES])
        new_cos_top = set(expanded["cos_order"][:TOP_CANDIDATES])
        old_wrong_scores = [v[0] for k, v in capped["best"].items() if k != task.metric_key]
        new_wrong_scores = [v[0] for k, v in expanded["best"].items() if k != task.metric_key]
        row = {"metric_key": task.metric_key, "query_row": int(task.query_row), "query_library": task.query_library,
               "query_mode": task.query_mode, "query_mass_da": float(task.query_mass_da),
               "mass_window_reference_rows_after_same_library_exclusion": mass_window_rows,
               "capped_positive_candidates": len(capped["best"]), "expanded_positive_candidates": len(expanded["best"]),
               "capped_cosine_top50_candidate_keys": len(old_cos_top), "expanded_cosine_top50_candidate_keys": len(new_cos_top),
               "truth_newly_matchable_from_uncapped_audit": task.metric_key in new_truth_source,
               "truth_in_expanded_cosine_top50": truth_candidate, "truth_expanded_cosine_rank": truth_cos_rank,
               "truth_capped_entropy_rank_rebuilt": old_rank,
               "truth_expanded_entropy_rank": truth_entropy_ranks["expanded"],
               "capped_wrong_max_cosine": max(old_wrong_scores, default=0.0),
               "expanded_wrong_max_cosine": max(new_wrong_scores, default=0.0),
               "new_wrong_cosine_top50_keys": len([k for k in new_cos_top-old_cos_top if k != task.metric_key]),
               "new_wrong_candidates_in_expanded_top50": len([k for k in new_cos_top-old_cos_top if k != task.metric_key])}
        per_rows.append(row)
        for rank, (ckey, cscore, escore, refrow, cos_rank) in enumerate(expanded["entropy_order"], 1):
            output.append({"metric_key": task.metric_key, "rank": rank, "candidate_key": ckey,
                           "cosine_rank": cos_rank, "cosine_score": cscore, "entropy_score": escore,
                           "reference_row": refrow, "newly_matchable_truth_cohort": task.metric_key in new_truth_source})
        if i % 250 == 0:
            print(f"Scored {i:,}/{len(tasks):,} confirmation queries", flush=True)
    return pd.DataFrame(per_rows), pd.DataFrame(output)


def main():
    started = time.perf_counter()
    tasks = pd.read_csv(PAIR / "confirm_tasks.csv")
    corpus = pd.read_parquet(PAIR / "cross_library_rows.parquet", columns=["metric_key", "partition", "train_row_index"])
    identities = corpus[["metric_key", "partition"]].drop_duplicates()
    assert identities.groupby("metric_key").partition.nunique().max() == 1
    partitions = dict(zip(identities.metric_key, identities.partition))
    assert set(tasks.metric_key).issubset(partitions)
    tasks.to_csv(HERE / "confirm_tasks.csv", index=False)
    identities.to_csv(HERE / "eligible_identity_partitions.csv", index=False)
    newly_matchable_truths = pd.read_csv(ROOT / "experiments/class1_evidence_ranker_v1/uncapped_true_reference_audit.csv")
    newly_matchable_truths = newly_matchable_truths.query("best_uncapped_correct_cosine > 0")
    newly_matchable_truths.to_csv(HERE / "newly_matchable_truths_uncapped_source.csv", index=False)
    old_bank = pd.read_parquet(PAIR / "reference_bank.parquet")
    old_bank = old_bank[old_bank.partition.isin(["train", "confirm"])]
    # This is the actual searched bank. build_pairs.py first takes the corpus
    # cap (two rows/library/mode), then drops duplicates to one row/library/mode.
    capped_rows = set(old_bank.train_row_index.astype(int))
    metadata = scan_uncapped_rows(partitions)
    # Keep only reference identities allowed by the original query protocol.
    metadata = metadata[metadata.metric_key.map(partitions).isin(["train", "confirm"])].copy()
    assert capped_rows.issubset(set(metadata.train_row_index.astype(int)))
    query_meta = metadata[metadata.train_row_index.isin(tasks.query_row.astype(int))]
    assert len(query_meta) == len(tasks), "Every frozen query task must remain in the expanded source scan"
    needed_rows = set(metadata.train_row_index.astype(int))
    spectra = peak_rows(metadata, needed_rows)
    metadata = metadata[metadata.train_row_index.map(lambda r: len(spectra[int(r)][0]) >= 3)].copy()
    refs = metadata[metadata.partition.map if False else metadata.metric_key.map(partitions).isin(["train", "confirm"])].copy()
    # Import the historical capped bank for an in-run reproduction check.
    # Save fixed source rows separately from expanded references.
    full_per, full_top50 = retrieve(tasks, refs, spectra, capped_rows)
    candidate_keys = set(full_top50.candidate_key)
    db = sqlite3.connect(f"file:{ROOT / 'splits/fixed_v1/structure_keys.sqlite'}?mode=ro", uri=True)
    key_to_smiles = {}
    for smiles, key in db.execute("SELECT smiles,metric_key FROM structures"):
        if key in candidate_keys:
            key_to_smiles.setdefault(key, smiles)
    db.close()
    full_top50["predicted_smiles"] = full_top50.candidate_key.map(key_to_smiles)
    full_top50.to_parquet(HERE / "expanded_candidate_scores.parquet", index=False)
    full_top25 = full_top50[full_top50["rank"].le(TOP_OUTPUT)].copy()
    old_per = pd.read_csv(ENTROPY / "confirm_entropy_weighted_per_structure.csv")
    baseline = old_per[["metric_key", "rank", "rr25"]].rename(columns={"rank": "baseline_entropy_rank", "rr25": "baseline_rr25"})
    paired = full_per.merge(baseline, on="metric_key", how="left")
    paired["baseline_rr25"] = paired.baseline_rr25.fillna(0.0)
    paired["expanded_rr25"] = paired.truth_expanded_entropy_rank.map(lambda r: 1.0/r if pd.notna(r) and r <= TOP_OUTPUT else 0.0)
    paired["rank1_gain"] = paired.truth_expanded_entropy_rank.eq(1) & ~paired.baseline_entropy_rank.eq(1)
    paired["rank1_loss"] = paired.baseline_entropy_rank.eq(1) & ~paired.truth_expanded_entropy_rank.eq(1)
    paired["top25_gain"] = paired.truth_expanded_entropy_rank.le(TOP_OUTPUT) & ~paired.baseline_entropy_rank.le(TOP_OUTPUT)
    paired["top25_loss"] = paired.baseline_entropy_rank.le(TOP_OUTPUT) & ~paired.truth_expanded_entropy_rank.le(TOP_OUTPUT)
    paired["baseline_rebuild_rank_match"] = (
        paired.baseline_entropy_rank.eq(paired.truth_capped_entropy_rank_rebuilt) |
        (paired.baseline_entropy_rank.isna() & paired.truth_capped_entropy_rank_rebuilt.isna()))
    full_per.to_csv(HERE / "expanded_per_structure.csv", index=False)
    full_top25.to_csv(HERE / "expanded_ranked_top25.csv", index=False)
    paired.to_csv(HERE / "paired_comparison.csv", index=False)
    full_top25.to_parquet(HERE / "expanded_ranked_top25.parquet", index=False)
    # Per-identity metrics include all frozen query tasks, missing truth contributes zero.
    n = len(paired)
    new_truth = paired[paired.truth_newly_matchable_from_uncapped_audit]
    wrong_gain = paired.expanded_wrong_max_cosine - paired.capped_wrong_max_cosine
    summary = {"protocol": "all eligible source references for every identity in the frozen cross-library corpus; original cosine chooses best reference per candidate; weighted entropy rescoring on cosine top 50; one selected query spectrum and original query aggregation",
               "identity_count": n, "eligible_uncapped_reference_rows": int(len(metadata)),
               "capped_reference_rows": len(capped_rows), "additional_reference_rows": int(len(metadata)-len(capped_rows)),
               "mass_window_reference_pair_comparisons": int(full_per.mass_window_reference_rows_after_same_library_exclusion.sum()),
               "newly_matchable_truth_cohort_count": int(len(new_truth)),
               "newly_matchable_truths_in_cosine_top50": int(new_truth.truth_in_expanded_cosine_top50.sum()),
               "newly_matchable_truths_in_entropy_top25": int(new_truth.truth_expanded_entropy_rank.le(TOP_OUTPUT).sum()),
               "newly_matchable_truths_rank1": int(new_truth.truth_expanded_entropy_rank.eq(1).sum()),
               "newly_matchable_truths_not_in_expanded_cosine_top50": int((~new_truth.truth_in_expanded_cosine_top50).sum()),
               "new_truth_keys_not_in_expanded_cosine_top50": new_truth.loc[~new_truth.truth_in_expanded_cosine_top50, "metric_key"].tolist(),
               "baseline_entropy": {"mrr_at_25": float(paired.baseline_rr25.mean()),
                                    "rank1": int(paired.baseline_entropy_rank.eq(1).sum()),
                                    "cosine_top50_candidate_recall": int(paired.truth_capped_entropy_rank_rebuilt.notna().sum()),
                                    "top25": int(paired.baseline_entropy_rank.le(25).sum())},
               "expanded_entropy": {"mrr_at_25": float(paired.expanded_rr25.mean()),
                                    "rank1": int(paired.truth_expanded_entropy_rank.eq(1).sum()),
                                    "cosine_top50_candidate_recall": int(full_per.truth_in_expanded_cosine_top50.sum()),
                                    "top5": int(paired.truth_expanded_entropy_rank.le(5).sum()),
                                    "top25": int(paired.truth_expanded_entropy_rank.le(25).sum())},
               "paired_changes": {"mrr_delta": float(paired.expanded_rr25.mean()-paired.baseline_rr25.mean()),
                                  "rank1_gains": int(paired.rank1_gain.sum()), "rank1_losses": int(paired.rank1_loss.sum()),
                                  "top25_gains": int(paired.top25_gain.sum()), "top25_losses": int(paired.top25_loss.sum())},
               "wrong_candidate_strength": {"queries_max_wrong_score_increased": int(wrong_gain.gt(1e-12).sum()),
                                            "mean_max_wrong_score_delta": float(wrong_gain.mean()),
                                            "median_max_wrong_score_delta": float(wrong_gain.median()),
                                            "queries_with_new_wrong_keys_in_cosine_top50": int(paired.new_wrong_candidates_in_expanded_top50.gt(0).sum()),
                                            "total_new_wrong_keys_in_cosine_top50": int(paired.new_wrong_candidates_in_expanded_top50.sum()),
                                            "mean_additional_wrong_keys_in_cosine_top50": float(paired.new_wrong_candidates_in_expanded_top50.mean())},
               "runtime_seconds": time.perf_counter()-started,
               "peak_rss_mb": float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
               "source_hashes": {"train_parquet": sha256(TRAIN),
                                 "cross_library_rows": sha256(PAIR / "cross_library_rows.parquet"),
                                 "confirm_tasks": sha256(PAIR / "confirm_tasks.csv"),
                                 "capped_reference_bank": sha256(PAIR / "reference_bank.parquet")},
               "checks": {"all_confirmation_query_tasks_preserved": len(tasks)==n,
                          "old_capped_rows_subset_of_expanded": capped_rows.issubset(set(metadata.train_row_index.astype(int))),
                          "same_query_count_one_each": bool(tasks.metric_key.is_unique),
                          "capped_entropy_rank_rebuild_matches_saved": int(paired.baseline_rebuild_rank_match.sum()),
                          "capped_entropy_rank_rebuild_exact_fraction": float(paired.baseline_rebuild_rank_match.mean())},
               "note": "Comparative development result; confirmation identities were previously evaluated. Expanded reference coverage can improve candidate availability without guaranteeing final rank improvements."}
    (HERE / "results.json").write_text(json.dumps(summary, indent=2)+"\n")
    settings = {"candidate_generation": "best square-root cosine reference per official structure key, all mass-window references searched",
                "reference_expansion": "all train.parquet rows for the frozen cross-library eligible identities, partition train or confirm",
               "removed_cap": "the source corpus was capped at 2 rows per (official structure key, library, ionization mode), then the actual reference index retained only the first row per group; expansion uses every eligible source acquisition",
                "same_library_same_identity_exclusion": True, "same_ionization_mode": True,
                "neutral_mass_window_ppm": MASS_PPM,
                "peak_processing": {k: cosine_run.SETTINGS[k] for k in ["fragment_mz_tolerance_da", "minimum_relative_intensity",
                                                                          "maximum_peaks", "maximum_fragment_mz_above_precursor_da",
                                                                          "intensity_transform", "spectrum_similarity"]},
                "entropy": "existing class1_similarity_comparison_v1 score_pair, 0.02 Da one-to-one nearest peak alignment",
                "reference_aggregation": "maximum cosine over all references per candidate/query; weighted entropy scores the cosine-selected reference",
                "query_aggregation": "one frozen query spectrum per confirmation identity; mean rule unchanged",
                "candidate_limit": TOP_CANDIDATES, "output_limit": TOP_OUTPUT,
                "truth_identity": "official tautomer-normalized connectivity key"}
    (HERE / "settings.json").write_text(json.dumps(settings, indent=2, default=str)+"\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
