"""Create one fixed, identity-safe CASMI validation split; no model fitting.

Requires fixed_split_keys.py and RDKit 2026.03.3. The split is selected only
from query structure mass, polarity pattern and query-spectrum count. COCONUT
is audited only after selection and never influences the sample.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3

import numpy as np
import pyarrow.parquet as pq
import pyarrow
import rdkit
from rdkit import Chem

from fixed_split_keys import RestrictedNumpyUnpickler


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "splits/fixed_v1"
TRAIN = ROOT / "data/train.parquet"
CATALOG_DIR = ROOT / "data/catalogs/coconut-casmi26-candidates"
TRAIN_HASH = "9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98"
SEED = 20261026
CLASS1_SIZE = 50
NO_REF_SIZE = 300
TRIALS = 2000
ELECTRON_MASS = 0.000548579909065
ADDUCT_RE = re.compile(r"^\[(\d*)M((?:[+-][A-Za-z0-9]+)*)\](\d*)([+-])$")
TERM_RE = re.compile(r"([+-])([^+-]+)")
FORMULA_RE = re.compile(r"([A-Z][a-z]?)(\d*)")
PERIODIC = Chem.GetPeriodicTable()


@dataclass(slots=True)
class Structure:
    key: str
    smiles: str
    raw_key: str
    mass: float
    mass_min: float
    mass_max: float
    mass_source: str = "structure_exact_mass_fallback"
    q_np: int = 0
    q_180: int = 0
    mode_np: int = 0
    mode_180: int = 0
    other_count: int = 0


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def formula_mass(formula: str) -> float | None:
    matches = list(FORMULA_RE.finditer(formula))
    if not matches or "".join(x.group(0) for x in matches) != formula:
        return None
    mass = 0.0
    for match in matches:
        atomic_number = PERIODIC.GetAtomicNumber(match.group(1))
        if not atomic_number:
            return None
        mass += (int(match.group(2)) if match.group(2) else 1) * PERIODIC.GetMostCommonIsotopeMass(atomic_number)
    return mass


def neutral_mass(precursor_mz: float | None, adduct: str | None) -> float | None:
    if precursor_mz is None or not math.isfinite(precursor_mz) or precursor_mz <= 0 or not adduct:
        return None
    match = ADDUCT_RE.match(adduct)
    if match is None:
        return None
    n_m = int(match.group(1)) if match.group(1) else 1
    charge_magnitude = int(match.group(3)) if match.group(3) else 1
    charge = charge_magnitude if match.group(4) == "+" else -charge_magnitude
    delta = 0.0
    for sign, term in TERM_RE.findall(match.group(2)):
        multiplier_match = re.match(r"^(\d+)([A-Za-z].*)$", term)
        multiplier = int(multiplier_match.group(1)) if multiplier_match else 1
        formula = multiplier_match.group(2) if multiplier_match else term
        term_mass = formula_mass(formula)
        if term_mass is None:
            return None
        delta += (1 if sign == "+" else -1) * multiplier * term_mass
    result = (precursor_mz * charge_magnitude - delta + charge * ELECTRON_MASS) / n_m
    return result if result > 0 and math.isfinite(result) else None


def polarity(bits: int) -> str:
    return {1: "positive_only", 2: "negative_only", 3: "both"}.get(bits, "unknown")


def mass_bin(value: float) -> str:
    if not math.isfinite(value):
        return "unknown"
    return "<300" if value < 300 else "300-<500" if value < 500 else ">=500"


def count_bin(value: int) -> str:
    return "1-3" if value <= 3 else "4-6" if value <= 6 else "7+"


def row_features(rec: Structure, group: str) -> tuple[str, str, str, int]:
    count = rec.q_np if group == "class1" else rec.q_180
    bits = rec.mode_np if group == "class1" else rec.mode_180
    return mass_bin(rec.mass), polarity(bits), count_bin(count), count


def distribution(recs: list[Structure], group: str) -> dict:
    result = {"mass_bin": Counter(), "polarity": Counter(), "query_spectra_bin": Counter()}
    for rec in recs:
        mass, mode, count, _ = row_features(rec, group)
        result["mass_bin"][mass] += 1
        result["polarity"][mode] += 1
        result["query_spectra_bin"][count] += 1
    return {name: dict(counter) for name, counter in result.items()}


def choose_balanced(recs: list[Structure], n: int, group: str, seed: int) -> tuple[list[Structure], float]:
    if len(recs) < n:
        raise ValueError(f"{group}: only {len(recs)} eligible for {n} requested")
    recs = sorted(recs, key=lambda r: r.key)
    features = [row_features(rec, group)[:3] for rec in recs]
    eligible = distribution(recs, group)
    expected = {(dimension, category): n * count / len(recs) for dimension, counts in eligible.items() for category, count in counts.items()}
    rng = np.random.default_rng(seed)
    best_indices = None
    best_score = float("inf")
    for _ in range(TRIALS):
        indices = rng.choice(len(recs), size=n, replace=False, shuffle=False)
        counts = Counter((dimension, features[i][j]) for i in indices for j, dimension in enumerate(("mass_bin", "polarity", "query_spectra_bin")))
        score = sum((counts.get(key, 0) - target) ** 2 / max(target, 1.0) for key, target in expected.items())
        if score < best_score:
            best_score = score
            best_indices = indices
    selected = sorted((recs[i] for i in best_indices), key=lambda r: r.key)
    return selected, best_score


def id_for_row(index: int) -> str:
    return f"train:{TRAIN_HASH[:12]}:{index:09d}"


def main() -> None:
    assert sha256(TRAIN) == TRAIN_HASH, "Training file changed; do not reuse this split without rebuilding"
    OUT.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(OUT / "structure_keys.sqlite")
    mapping = {s: (key, mass) for s, key, mass in connection.execute("SELECT smiles, metric_key, exact_mass FROM structures")}
    connection.close()
    print(f"Loaded {len(mapping):,} exact structure-key cache entries", flush=True)

    parquet = pq.ParquetFile(TRAIN)
    structures: dict[str, Structure] = {}
    invalid_enveda_rows = 0
    enveda_mass_estimates = defaultdict(list)
    for batch in parquet.iter_batches(batch_size=65536, columns=["ingest_lib", "normalized_smiles", "inchikey14", "ionization_mode", "precursor_mz", "adduct"]):
        libs, smiles, raw_keys, modes, precursor_mzs, adducts = [col.to_pylist() for col in batch.columns]
        for lib, smile, raw, mode, mz, adduct in zip(libs, smiles, raw_keys, modes, precursor_mzs, adducts):
            if lib not in ("enveda-np-examples", "enveda-180"):
                continue
            key, mass = mapping[smile]
            if key is None or mass is None:
                invalid_enveda_rows += 1
                continue
            rec = structures.get(key)
            if rec is None:
                rec = structures[key] = Structure(key, smile, raw, mass, mass, mass)
            rec.mass_min = min(rec.mass_min, mass)
            rec.mass_max = max(rec.mass_max, mass)
            bit = 1 if mode == "positive" else 2 if mode == "negative" else 0
            if lib == "enveda-np-examples":
                rec.q_np += 1
                rec.mode_np |= bit
            else:
                rec.q_180 += 1
                rec.mode_180 |= bit
            estimated_mass = neutral_mass(mz, adduct)
            if estimated_mass is not None:
                enveda_mass_estimates[(key, lib)].append(estimated_mass)
    for rec in structures.values():
        query_lib = "enveda-np-examples" if rec.q_np else "enveda-180"
        estimates = enveda_mass_estimates.get((rec.key, query_lib))
        if estimates:
            rec.mass = float(np.median(estimates))
            rec.mass_source = "query_adduct_median"
    del enveda_mass_estimates
    print(f"Enveda exact identity groups: {len(structures):,}", flush=True)

    for batch in parquet.iter_batches(batch_size=65536, columns=["ingest_lib", "normalized_smiles"]):
        libs, smiles = [col.to_pylist() for col in batch.columns]
        for lib, smile in zip(libs, smiles):
            if lib in ("enveda-np-examples", "enveda-180"):
                continue
            key = mapping[smile][0]
            if key in structures:
                structures[key].other_count += 1

    class1_eligible = [rec for rec in structures.values() if rec.q_np > 0 and rec.other_count > 0]
    no_ref_eligible = [rec for rec in structures.values() if rec.q_180 > 0 and rec.q_np == 0 and rec.other_count == 0]
    class1_selected, score1 = choose_balanced(class1_eligible, CLASS1_SIZE, "class1", SEED)
    no_ref_selected, score2 = choose_balanced(no_ref_eligible, NO_REF_SIZE, "no_reference", SEED + 1)
    selected = {rec.key: ("class1", rec) for rec in class1_selected}
    selected.update({rec.key: ("no_reference", rec) for rec in no_ref_selected})
    assert len(selected) == CLASS1_SIZE + NO_REF_SIZE
    print(f"Eligible/selected: Class 1 {len(class1_eligible):,}/{CLASS1_SIZE}; no-reference {len(no_ref_eligible):,}/{NO_REF_SIZE}", flush=True)

    eligible_rows = []
    for group, cohort in (("class1", class1_eligible), ("no_reference", no_ref_eligible)):
        for rec in cohort:
            m, p, c, q = row_features(rec, group)
            eligible_rows.append({"group": group, "metric_key": rec.key, "query_spectra": q, "balance_neutral_mass_da": rec.mass, "mass_source": rec.mass_source, "mass_bin": m, "polarity": p, "spectrum_count_bin": c, "non_enveda_reference_spectra": rec.other_count, "selected": int(rec.key in selected)})
    eligible_fields = ["group", "metric_key", "query_spectra", "balance_neutral_mass_da", "mass_source", "mass_bin", "polarity", "spectrum_count_bin", "non_enveda_reference_spectra", "selected"]
    write_csv(OUT / "eligible_structures.csv", eligible_rows, eligible_fields)
    for group in ("class1", "no_reference"):
        write_csv(OUT / f"{group}_eligible_structures.csv", [row for row in eligible_rows if row["group"] == group], eligible_fields)

    query_rows: list[dict] = []
    public_reference_candidates: list[dict] = []
    other_selected_identity_rows: list[dict] = []
    invalid_key_rows: list[dict] = []
    excluded_rows = Counter()
    query_masses = defaultdict(list)
    unsupported_adducts = Counter()
    offset = 0
    columns = ["ingest_lib", "normalized_smiles", "inchikey14", "ionization_mode", "precursor_mz", "adduct"]
    for batch in parquet.iter_batches(batch_size=32768, columns=columns):
        values = [col.to_pylist() for col in batch.columns]
        for local, (lib, smile, raw, mode, mz, adduct) in enumerate(zip(*values)):
            key = mapping[smile][0]
            index = offset + local
            if key is None:
                invalid_key_rows.append({"spectrum_id": id_for_row(index), "train_row_index": index, "library": lib, "raw_inchikey14": raw})
                continue
            if key not in selected:
                continue
            group, rec = selected[key]
            row = {"group": group, "metric_key": key, "spectrum_id": id_for_row(index), "train_row_index": index, "library": lib, "raw_inchikey14": raw, "ionization_mode": mode, "precursor_mz": mz, "adduct": adduct}
            is_query = (group == "class1" and lib == "enveda-np-examples") or (group == "no_reference" and lib == "enveda-180")
            if is_query:
                mass = neutral_mass(mz, adduct)
                row["query_neutral_mass_da"] = mass
                query_rows.append(row)
                if mass is not None:
                    query_masses[key].append(mass)
                else:
                    unsupported_adducts[adduct] += 1
            elif group == "class1" and lib not in ("enveda-np-examples", "enveda-180"):
                public_reference_candidates.append(row)
            else:
                excluded_rows[group] += 1
                other_selected_identity_rows.append(row)
        offset += batch.num_rows
    assert offset == parquet.metadata.num_rows
    query_fields = ["group", "metric_key", "spectrum_id", "train_row_index", "library", "raw_inchikey14", "ionization_mode", "precursor_mz", "adduct", "query_neutral_mass_da"]
    write_csv(OUT / "query_spectra.csv", query_rows, query_fields)
    for group in ("class1", "no_reference"):
        write_csv(OUT / f"{group}_query_spectra.csv", [row for row in query_rows if row["group"] == group], query_fields)
    write_csv(OUT / "class1_public_reference_candidates.csv", public_reference_candidates, ["group", "metric_key", "spectrum_id", "train_row_index", "library", "raw_inchikey14", "ionization_mode", "precursor_mz", "adduct"])
    write_csv(OUT / "other_selected_identity_rows.csv", other_selected_identity_rows, ["group", "metric_key", "spectrum_id", "train_row_index", "library", "raw_inchikey14", "ionization_mode", "precursor_mz", "adduct"])
    write_csv(OUT / "invalid_metric_key_rows.csv", invalid_key_rows, ["spectrum_id", "train_row_index", "library", "raw_inchikey14"])

    selected_rows = []
    for group, cohort in (("class1", class1_selected), ("no_reference", no_ref_selected)):
        for rec in cohort:
            mass, mode, count, q = row_features(rec, group)
            observed_masses = query_masses[rec.key]
            selected_rows.append({"group": group, "metric_key": rec.key, "representative_smiles": rec.smiles, "raw_inchikey14": rec.raw_key, "balance_neutral_mass_da": rec.mass, "mass_source": rec.mass_source, "structure_mass_min_da": rec.mass_min, "structure_mass_max_da": rec.mass_max, "mass_bin": mass, "polarity": mode, "query_spectra": q, "spectrum_count_bin": count, "non_enveda_reference_spectra_before_dedup": rec.other_count, "query_mass_estimates": len(observed_masses), "median_query_neutral_mass_da": float(np.median(observed_masses)) if observed_masses else None})
    selected_fields = ["group", "metric_key", "representative_smiles", "raw_inchikey14", "balance_neutral_mass_da", "mass_source", "structure_mass_min_da", "structure_mass_max_da", "mass_bin", "polarity", "query_spectra", "spectrum_count_bin", "non_enveda_reference_spectra_before_dedup", "query_mass_estimates", "median_query_neutral_mass_da"]
    write_csv(OUT / "selected_structures.csv", selected_rows, selected_fields)
    for group in ("class1", "no_reference"):
        write_csv(OUT / f"{group}_selected_structures.csv", [row for row in selected_rows if row["group"] == group], selected_fields)

    # Catalog is inspected only after the query split has been selected.
    with (CATALOG_DIR / "coco_meta.pkl").open("rb") as stream:
        catalog = RestrictedNumpyUnpickler(stream).load()
    catalog_masses = np.load(CATALOG_DIR / "coco_mass.npy", mmap_mode="r", allow_pickle=False)
    assert len(catalog["smiles"]) == len(catalog_masses)
    no_ref_keys = {rec.key for rec in no_ref_selected}
    hits = defaultdict(list)
    catalog_keys = set()
    invalid_catalog = 0
    for smile, mass in zip(catalog["smiles"], catalog_masses):
        key = mapping[str(smile)][0]
        if key is None:
            invalid_catalog += 1
            continue
        catalog_keys.add(key)
        if key in no_ref_keys:
            hits[key].append(float(mass))
    coverage_rows = []
    mass_sorted = np.sort(np.asarray(catalog_masses))
    for rec in no_ref_selected:
        estimates = query_masses[rec.key]
        q_mass = float(np.median(estimates)) if estimates else None
        truth_masses = hits[rec.key]
        out = {"metric_key": rec.key, "in_coconut_catalog": int(bool(truth_masses)), "catalog_truth_entries": len(truth_masses), "median_query_neutral_mass_da": q_mass, "query_mass_estimates": len(estimates)}
        for ppm in (10, 30):
            if q_mass is None:
                out[f"catalog_candidates_{ppm}ppm"] = None
                out[f"truth_in_{ppm}ppm_window"] = None
            else:
                tol = q_mass * ppm / 1_000_000
                low = np.searchsorted(mass_sorted, q_mass - tol, side="left")
                high = np.searchsorted(mass_sorted, q_mass + tol, side="right")
                out[f"catalog_candidates_{ppm}ppm"] = int(high - low)
                out[f"truth_in_{ppm}ppm_window"] = int(any(abs(m - q_mass) <= tol for m in truth_masses))
        coverage_rows.append(out)
    write_csv(OUT / "class2_catalog_coverage.csv", coverage_rows, ["metric_key", "in_coconut_catalog", "catalog_truth_entries", "median_query_neutral_mass_da", "query_mass_estimates", "catalog_candidates_10ppm", "truth_in_10ppm_window", "catalog_candidates_30ppm", "truth_in_30ppm_window"])

    manifest = {
        "split_name": "fixed_v1",
        "seed": SEED,
        "selection_trials": TRIALS,
        "selection_features": ["median_query_adduct_neutral_mass_bins_<300_300-<500_>=500_with_structure_mass_fallback", "query_polarity_positive_negative_both", "query_spectrum_count_bins_1-3_4-6_7+"],
        "train_sha256": TRAIN_HASH,
        "software_versions": {"rdkit": rdkit.__version__, "numpy": np.__version__, "pyarrow": pyarrow.__version__},
        "metric_key": "RDKit 2026.03.3: MolFromSmiles -> RemoveStereochemistry -> TautomerEnumerator.Canonicalize -> MolToInchiKey()[:14]",
        "metric_source": {"url": "https://www.kaggle.com/code/metric/casmi-mean-reciprocal-rank", "downloaded_notebook_sha256": "bf8535f01bf73268a52819b38e7f6b205e37ec127c268e48081b780a10b609dd"},
        "catalog": {"name": "prvsiyan/coconut-casmi26-candidates", "url": "https://www.kaggle.com/datasets/prvsiyan/coconut-casmi26-candidates", "license": "CC-BY-NC-SA-4.0", "meta_sha256": sha256(CATALOG_DIR / "coco_meta.pkl"), "mass_sha256": sha256(CATALOG_DIR / "coco_mass.npy"), "entries": len(catalog_masses), "unique_metric_keys": len(catalog_keys), "invalid_entries": invalid_catalog},
        "eligible_counts": {"class1": len(class1_eligible), "no_reference": len(no_ref_eligible)},
        "selected_counts": {"class1": len(class1_selected), "no_reference": len(no_ref_selected)},
        "eligible_distribution": {"class1": distribution(class1_eligible, "class1"), "no_reference": distribution(no_ref_eligible, "no_reference")},
        "selected_distribution": {"class1": distribution(class1_selected, "class1"), "no_reference": distribution(no_ref_selected, "no_reference")},
        "balance_score": {"class1": score1, "no_reference": score2},
        "query_spectrum_counts": dict(Counter(row["group"] for row in query_rows)),
        "class1_public_reference_candidate_rows": len(public_reference_candidates),
        "excluded_same_identity_rows": dict(excluded_rows),
        "invalid_enveda_rows": invalid_enveda_rows,
        "eligible_mass_fallback_structures": {"class1": sum(x.mass_source != "query_adduct_median" for x in class1_eligible), "no_reference": sum(x.mass_source != "query_adduct_median" for x in no_ref_eligible)},
        "invalid_metric_key_rows": len(invalid_key_rows),
        "unsupported_query_adducts": dict(unsupported_adducts),
        "class2_coverage": {
            "truth_in_coconut": sum(x["in_coconut_catalog"] for x in coverage_rows),
            "truth_in_10ppm_window": sum(x["truth_in_10ppm_window"] or 0 for x in coverage_rows),
            "truth_in_30ppm_window": sum(x["truth_in_30ppm_window"] or 0 for x in coverage_rows),
            "query_mass_unavailable": sum(x["median_query_neutral_mass_da"] is None for x in coverage_rows),
        },
        "ranking": "not run; catalog presence and ranking correctness are separate results",
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"eligible": manifest["eligible_counts"], "selected": manifest["selected_counts"], "queries": manifest["query_spectrum_counts"], "catalog_coverage": manifest["class2_coverage"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
