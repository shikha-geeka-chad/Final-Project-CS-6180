"""Measured-spectrum Class 1 baseline on the immutable fixed_v1 split.

Streams train.parquet twice: scalar metadata to locate eligible references,
then peak arrays only for rows selected by the mass gate and the 247 queries.
No external candidate bank, pretrained model, or neural training is used.
"""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import sys
import time

import numpy as np
import pandas as pd
import pyarrow
import pyarrow.parquet as pq
import rdkit


ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
SPLIT = ROOT / "splits/fixed_v1"
TRAIN = ROOT / "data/train.parquet"
sys.path.insert(0, str(ROOT / "scripts"))
from fixed_split import neutral_mass  # noqa: E402


SETTINGS = {
    "name": "class1_cosine_fixed_v1",
    "split": "fixed_v1",
    "query_group": "class1",
    "reference_source": "data/train.parquet, excluding every row in fixed_v1/reference_exclusions.csv",
    "mass_ppm": 10.0,
    "same_ionization_mode": True,
    "fragment_mz_tolerance_da": 0.02,
    "minimum_relative_intensity": 0.005,
    "maximum_peaks": 256,
    "maximum_fragment_mz_above_precursor_da": 2.0,
    "intensity_transform": "sqrt(relative intensity), then L2 normalize",
    "spectrum_similarity": "one-to-one nearest-peak aligned cosine; greedy by query-peak m/z within 0.02 Da",
    "reference_aggregation": "maximum spectral cosine per candidate key for each query spectrum",
    "query_aggregation": "arithmetic mean of per-query maxima; zero if no reference matched that query",
    "prediction_limit": 25,
    "tie_break": "official metric key lexicographic order",
    "external_data": False,
    "pretrained_model": False,
    "neural_training": False,
}


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def arrow_values(batch, name: str):
    return batch.column(batch.schema.get_field_index(name)).to_pylist()


def adduct_affine(adduct: str | None, cache: dict) -> tuple[float, float] | None:
    if adduct in cache:
        return cache[adduct]
    hi = neutral_mass(10000.0, adduct)
    next_hi = neutral_mass(10001.0, adduct)
    cache[adduct] = (next_hi - hi, hi - 10000.0 * (next_hi - hi)) if hi is not None and next_hi is not None else None
    return cache[adduct]


def near_any_query_mass(masses: np.ndarray, query_masses: np.ndarray, ppm: float) -> np.ndarray:
    """Exact nearest-window test against sorted query masses of one polarity."""
    positions = np.searchsorted(query_masses, masses)
    left = np.clip(positions - 1, 0, len(query_masses) - 1)
    right = np.clip(positions, 0, len(query_masses) - 1)
    return ((abs(masses - query_masses[left]) <= query_masses[left] * ppm * 1e-6) |
            (abs(masses - query_masses[right]) <= query_masses[right] * ppm * 1e-6))


def scan_reference_metadata(parquet: pq.ParquetFile, forbidden: set[int], queries: pd.DataFrame) -> pd.DataFrame:
    columns = ["normalized_smiles", "ionization_mode", "adduct", "precursor_mz", "ingest_lib"]
    qmass = {mode: np.sort(part.query_neutral_mass_da.to_numpy(float)) for mode, part in queries.groupby("ionization_mode")}
    records = []
    absolute = 0
    affine_cache = {}
    for batch in parquet.iter_batches(batch_size=65536, columns=columns):
        modes = np.asarray(arrow_values(batch, "ionization_mode"), dtype=object)
        adducts = arrow_values(batch, "adduct")
        precursors = np.asarray(arrow_values(batch, "precursor_mz"), dtype=float)
        masses = np.full(batch.num_rows, np.nan, dtype=float)
        groups = defaultdict(list)
        for i, adduct in enumerate(adducts):
            groups[adduct].append(i)
        for adduct, indexes in groups.items():
            affine = adduct_affine(adduct, affine_cache)
            if affine is None:
                continue
            idx = np.asarray(indexes, dtype=np.int32)
            masses[idx] = precursors[idx] * affine[0] + affine[1]
        keep = np.zeros(batch.num_rows, dtype=bool)
        for mode, targets in qmass.items():
            ii = np.flatnonzero((modes == mode) & np.isfinite(masses) & (masses > 0))
            if len(ii):
                keep[ii] = near_any_query_mass(masses[ii], targets, SETTINGS["mass_ppm"])
        if keep.any():
            smiles = arrow_values(batch, "normalized_smiles")
            libraries = arrow_values(batch, "ingest_lib")
            for i in np.flatnonzero(keep):
                row_index = absolute + int(i)
                if row_index in forbidden or not smiles[i]:
                    continue
                records.append((row_index, smiles[i], modes[i], adducts[i], float(precursors[i]), float(masses[i]), libraries[i]))
        absolute += batch.num_rows
        if absolute % 524288 < batch.num_rows:
            print(f"Indexed {absolute:,}/{parquet.metadata.num_rows:,} scalar rows; {len(records):,} possible references", flush=True)
    assert absolute == parquet.metadata.num_rows
    return pd.DataFrame(records, columns=["train_row_index", "smiles", "ionization_mode", "adduct", "precursor_mz", "neutral_mass_da", "library"])


def add_official_keys(refs: pd.DataFrame) -> pd.DataFrame:
    # This SQLite file is the fixed split's frozen official-key cache; read-only.
    db = sqlite3.connect(f"file:{SPLIT / 'structure_keys.sqlite'}?mode=ro", uri=True)
    smiles_to_key = {}
    for smi in refs.smiles.unique():
        result = db.execute("SELECT metric_key FROM structures WHERE smiles=?", (smi,)).fetchone()
        if result is None:
            raise RuntimeError(f"Training SMILES absent from fixed key cache: {smi[:80]}")
        smiles_to_key[smi] = result[0]
    db.close()
    refs = refs.copy()
    refs["metric_key"] = refs.smiles.map(smiles_to_key)
    return refs[refs.metric_key.notna()].reset_index(drop=True)


def clean_spectrum(mzs, intensities, precursor_mz: float) -> tuple[np.ndarray, np.ndarray]:
    mz = np.asarray(mzs, dtype=np.float64)
    it = np.asarray(intensities, dtype=np.float64)
    good = (np.isfinite(mz) & np.isfinite(it) & (mz > 0) & (it >= SETTINGS["minimum_relative_intensity"]) &
            (mz <= precursor_mz + SETTINGS["maximum_fragment_mz_above_precursor_da"]))
    mz, it = mz[good], it[good]
    if len(mz) > SETTINGS["maximum_peaks"]:
        top = np.argpartition(it, -SETTINGS["maximum_peaks"])[-SETTINGS["maximum_peaks"]:]
        mz, it = mz[top], it[top]
    order = np.argsort(mz, kind="stable")
    mz, it = mz[order], np.sqrt(it[order])
    norm = float(np.linalg.norm(it))
    if norm > 0:
        it = it / norm
    return mz, it


def load_selected_peaks(parquet: pq.ParquetFile, precursors: dict[int, float]) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    targets = sorted(precursors)
    spectra = {}
    global_start = 0
    for group in range(parquet.num_row_groups):
        nrows = parquet.metadata.row_group(group).num_rows
        global_end = global_start + nrows
        if bisect_left(targets, global_start) == bisect_left(targets, global_end):
            global_start = global_end
            continue
        position = global_start
        for batch in parquet.iter_batches(row_groups=[group], batch_size=8192,
                                          columns=["ms2_mzs", "ms2_normalized_intensities"]):
            end = position + batch.num_rows
            low, high = bisect_left(targets, position), bisect_left(targets, end)
            if low < high:
                mz_list, it_list = batch.column(0), batch.column(1)
                mz_offsets, it_offsets = mz_list.offsets.to_numpy(), it_list.offsets.to_numpy()
                mz_flat, it_flat = mz_list.values.to_numpy(), it_list.values.to_numpy()
                for row_index in targets[low:high]:
                    j = row_index - position
                    mz = mz_flat[mz_offsets[j]:mz_offsets[j + 1]]
                    it = it_flat[it_offsets[j]:it_offsets[j + 1]]
                    spectra[row_index] = clean_spectrum(mz, it, precursors[row_index])
            position = end
        global_start = global_end
        print(f"Loaded target peaks through row group {group + 1}/{parquet.num_row_groups}: {len(spectra):,}/{len(targets):,}", flush=True)
    assert len(spectra) == len(targets), f"Missing {len(targets) - len(spectra)} peak arrays"
    return spectra


def cosine(query: tuple[np.ndarray, np.ndarray], ref: tuple[np.ndarray, np.ndarray]) -> float:
    """Nearest mass match with each reference peak used at most once."""
    qm, qi = query
    rm, ri = ref
    if not len(qm) or not len(rm):
        return 0.0
    right = np.searchsorted(rm, qm)
    left = np.clip(right - 1, 0, len(rm) - 1)
    right = np.clip(right, 0, len(rm) - 1)
    use_right = abs(rm[right] - qm) < abs(rm[left] - qm)
    matched = np.where(use_right, right, left)
    valid = abs(rm[matched] - qm) <= SETTINGS["fragment_mz_tolerance_da"]
    if not np.any(valid):
        return 0.0
    # Query peaks are sorted. Repeated chosen reference peaks form runs;
    # retain the strongest query/reference product in each run.
    ref_index = matched[valid]
    products = qi[valid] * ri[ref_index]
    starts = np.r_[0, np.flatnonzero(np.diff(ref_index)) + 1]
    return float(min(1.0, np.maximum.reduceat(products, starts).sum()))


def score_queries(refs: pd.DataFrame, queries: pd.DataFrame, spectra: dict, allowed_true_refs: set[int]):
    index = {}
    for mode, frame in refs.groupby("ionization_mode"):
        order = np.argsort(frame.neutral_mass_da.to_numpy(), kind="stable")
        index[mode] = (frame.neutral_mass_da.to_numpy()[order], frame.iloc[order].reset_index(drop=True))
    per_molecule = defaultdict(list)
    query_diagnostics = []
    reference_scores = defaultdict(list)
    for query in queries.itertuples():
        target = float(neutral_mass(query.precursor_mz, query.adduct))
        assert math.isclose(target, query.query_neutral_mass_da, abs_tol=1e-6)
        masses, frame = index[query.ionization_mode]
        tol = target * SETTINGS["mass_ppm"] * 1e-6
        lo, hi = np.searchsorted(masses, [target - tol, target + tol], side="left")
        # Searchsorted's upper endpoint needs right-inclusive semantics.
        hi = int(np.searchsorted(masses, target + tol, side="right"))
        scores = {}
        best_ref = {}
        true_refs = 0
        true_best = 0.0
        for ref in frame.iloc[int(lo):hi].itertuples():
            if ref.metric_key == query.metric_key and ref.train_row_index in allowed_true_refs:
                true_refs += 1
            score = cosine(spectra[query.train_row_index], spectra[ref.train_row_index])
            if score > 0 and (ref.metric_key not in scores or score > scores[ref.metric_key]):
                scores[ref.metric_key] = score
                best_ref[ref.metric_key] = (ref.train_row_index, ref.smiles, ref.library)
            if ref.metric_key == query.metric_key:
                true_best = max(true_best, score)
        per_molecule[query.metric_key].append((query.train_row_index, scores, best_ref))
        reference_scores[query.metric_key].append(true_refs)
        query_diagnostics.append({"metric_key": query.metric_key, "query_spectrum_id": query.spectrum_id,
                                  "query_row_index": query.train_row_index, "query_adduct": query.adduct,
                                  "query_mode": query.ionization_mode, "query_neutral_mass_da": target,
                                  "mass_window_reference_spectra": hi - int(lo),
                                  "mass_window_distinct_structures": len(set(frame.iloc[int(lo):hi].metric_key)),
                                  "independent_true_references_in_window": true_refs,
                                  "best_true_reference_cosine": true_best,
                                  "positive_cosine_structures": len(scores)})
    return per_molecule, pd.DataFrame(query_diagnostics), reference_scores


def rank_and_evaluate(per_molecule, queries: pd.DataFrame, selected: pd.DataFrame,
                      independent: pd.DataFrame, query_diag: pd.DataFrame):
    predictions = []
    results = []
    independent_counts = independent.groupby("metric_key").size().to_dict()
    for truth in selected.itertuples():
        qrows = per_molecule[truth.metric_key]
        assert len(qrows) == truth.query_spectra
        totals = defaultdict(float)
        supports = defaultdict(int)
        best_scores = defaultdict(float)
        best_refs = {}
        for _, scores, reference_meta in qrows:
            for key, score in scores.items():
                totals[key] += score
                supports[key] += 1
                if score > best_scores[key]:
                    best_scores[key] = score
                    best_refs[key] = reference_meta[key]
        ranked = sorted(totals, key=lambda k: (-totals[k] / len(qrows), k))[:SETTINGS["prediction_limit"]]
        rank = ranked.index(truth.metric_key) + 1 if truth.metric_key in ranked else None
        for position, key in enumerate(ranked, 1):
            ref_index, smi, library = best_refs[key]
            predictions.append({"query_metric_key": truth.metric_key, "rank": position,
                                "predicted_smiles": smi, "predicted_metric_key": key,
                                "mean_cosine": totals[key] / len(qrows),
                                "best_single_cosine": best_scores[key], "supporting_query_spectra": supports[key],
                                "best_reference_spectrum_id": f"train:{TRAIN_SHA[:12]}:{ref_index:09d}",
                                "best_reference_library": library})
        subset = query_diag[query_diag.metric_key == truth.metric_key]
        results.append({"metric_key": truth.metric_key, "truth_smiles": truth.representative_smiles,
                        "query_spectra": len(qrows), "independent_reference_spectra": independent_counts[truth.metric_key],
                        "queries_with_true_reference_in_mass_window": int((subset.independent_true_references_in_window > 0).sum()),
                        "true_reference_survived_mass_filter": bool((subset.independent_true_references_in_window > 0).any()),
                        "best_true_reference_cosine": float(subset.best_true_reference_cosine.max()),
                        "rank": rank, "reciprocal_rank": 1 / rank if rank else 0.0,
                        "correct_at_1": rank == 1, "correct_at_5": rank is not None and rank <= 5,
                        "correct_at_25": rank is not None,
                        "top_predicted_key": ranked[0] if ranked else None,
                        "top_mean_cosine": totals[ranked[0]] / len(qrows) if ranked else 0.0,
                        "ranked_candidates": len(ranked)})
    return pd.DataFrame(predictions), pd.DataFrame(results)


def write_examples(results: pd.DataFrame, predictions: pd.DataFrame, queries: pd.DataFrame,
                   query_diag: pd.DataFrame) -> None:
    success = results[results.correct_at_1].sort_values(["query_spectra", "metric_key"]).iloc[0] if results.correct_at_1.any() else None
    failures = results[~results.correct_at_1].sort_values(["rank", "metric_key"], ascending=[False, True], na_position="first")
    failure = failures.iloc[0] if len(failures) else None
    multi = results[(results.query_spectra > 1) & (~results.metric_key.isin([x.metric_key for x in (success, failure) if x is not None]))]
    multi = multi.sort_values(["query_spectra", "metric_key"], ascending=[False, True])
    multiple = multi.iloc[0] if len(multi) else results[results.query_spectra > 1].iloc[0]
    lines = ["# Three validation examples", "", "Scores are mean per-query best-reference cosine. Each example is one held-out structure, not a row-level score.", ""]
    for title, row in (("Success at rank 1", success), ("Failure to rank first", failure), ("Multiple query spectra", multiple)):
        if row is None:
            lines.extend([f"## {title}", "", "No example of this type occurred.", ""])
            continue
        key = row.metric_key
        top = predictions[predictions.query_metric_key == key].head(3)
        q = queries[queries.metric_key == key]
        qd = query_diag[query_diag.metric_key == key]
        label = f"rank {int(row['rank'])}" if pd.notna(row["rank"]) else "absent from top 25"
        lines.extend([f"## {title}: `{key}`", "",
                      f"Truth: `{row.truth_smiles}`. {len(q)} Enveda query spectra; {row.independent_reference_spectra} independent measured reference spectra. Truth {label}; best true-reference cosine {row.best_true_reference_cosine:.3f}.", "",
                      f"Query adducts: {', '.join(q.adduct.tolist())}. True reference present in the mass window for {row.queries_with_true_reference_in_mass_window}/{len(q)} queries.", "",
                      "Top predictions:", ""])
        for pred in top.itertuples():
            lines.append(f"- {pred.rank}. `{pred.predicted_smiles}` (key `{pred.predicted_metric_key}`, mean cosine {pred.mean_cosine:.3f}, support {pred.supporting_query_spectra}/{len(q)} queries; best measured reference in {pred.best_reference_library}).")
        if title == "Multiple query spectra":
            lines.extend(["", "Per-query evidence:", ""])
            for d in qd.itertuples():
                lines.append(f"- `{d.query_spectrum_id}` ({d.query_adduct}): {d.mass_window_reference_spectra} references in the mass window, {d.independent_true_references_in_window} true references, best true cosine {d.best_true_reference_cosine:.3f}.")
        lines.append("")
    (OUT / "examples.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    global TRAIN_SHA
    start = time.perf_counter()
    manifest = json.loads((SPLIT / "manifest.json").read_text())
    TRAIN_SHA = sha256(TRAIN)
    assert TRAIN_SHA == manifest["train_sha256"], "Local train.parquet does not match fixed_v1"
    queries = pd.read_csv(SPLIT / "class1_query_spectra.csv")
    selected = pd.read_csv(SPLIT / "class1_selected_structures.csv")
    exclusions = pd.read_csv(SPLIT / "reference_exclusions.csv")
    independent = pd.read_csv(SPLIT / "class1_independent_references.csv")
    assert len(selected) == 50 and len(queries) == 247 and queries.metric_key.nunique() == 50
    forbidden = set(map(int, exclusions.train_row_index))
    assert set(map(int, queries.train_row_index)).issubset(forbidden)
    SETTINGS.update({"train_sha256": TRAIN_SHA, "split_manifest_sha256": sha256(SPLIT / "manifest.json"),
                     "rdkit_version": rdkit.__version__, "pyarrow_version": pyarrow.__version__})
    (OUT / "settings.json").write_text(json.dumps(SETTINGS, indent=2, sort_keys=True) + "\n")
    parquet = pq.ParquetFile(TRAIN)
    refs = add_official_keys(scan_reference_metadata(parquet, forbidden, queries))
    assert not set(map(int, refs.train_row_index)) & forbidden
    reference_index_seconds = time.perf_counter() - start
    refs.to_parquet(OUT / "mass_index_references.parquet", index=False)
    print(f"Mass index: {len(refs):,} allowed reference spectra, {refs.metric_key.nunique():,} structures", flush=True)
    query_precursors = dict(zip(queries.train_row_index.astype(int), queries.precursor_mz.astype(float)))
    precursors = {**dict(zip(refs.train_row_index.astype(int), refs.precursor_mz.astype(float))), **query_precursors}
    spectra = load_selected_peaks(parquet, precursors)
    peak_loading_seconds = time.perf_counter() - start - reference_index_seconds
    allowed_true_ref_rows = set(map(int, independent.train_row_index))
    per_molecule, query_diag, _ = score_queries(refs, queries, spectra, allowed_true_ref_rows)
    predictions, results = rank_and_evaluate(per_molecule, queries, selected, independent, query_diag)
    scoring_seconds = time.perf_counter() - start - reference_index_seconds - peak_loading_seconds
    predictions.to_csv(OUT / "ranked_predictions.csv", index=False)
    results.to_csv(OUT / "per_structure_results.csv", index=False)
    query_diag.to_csv(OUT / "per_query_diagnostics.csv", index=False)
    write_examples(results, predictions, queries, query_diag)
    metrics = {"validation_structures": len(results), "query_spectra": len(queries),
               "allowed_mass_index_reference_spectra": len(refs), "allowed_mass_index_structures": int(refs.metric_key.nunique()),
               "forbidden_rows_excluded": len(forbidden), "mrr_at_25": float(results.reciprocal_rank.mean()),
               "correct_at_1": int(results.correct_at_1.sum()), "correct_at_5": int(results.correct_at_5.sum()),
               "correct_at_25": int(results.correct_at_25.sum()),
               "true_reference_survived_mass_filter": int(results.true_reference_survived_mass_filter.sum()),
               "query_spectra_with_true_reference_in_mass_window": int((query_diag.independent_true_references_in_window > 0).sum()),
               "runtime_seconds": {"reference_index_including_hash": reference_index_seconds,
                                   "peak_loading": peak_loading_seconds, "cosine_scoring_and_evaluation": scoring_seconds,
                                   "total": time.perf_counter() - start}}
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
