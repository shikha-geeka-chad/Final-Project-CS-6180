"""Mine model-ranked negatives from actual PubChem ±10 ppm windows.

The full fitting set has millions of spectra and each PubChem window can contain
thousands of rows. To keep the mining pass tractable, use a fixed random sample
of 16 rows from each fitting identity's query-derived median-mass window, score
those with the frozen model, and retain the four highest-scoring wrong keys.
Fine-tuning still applies the cached negatives to every fitting spectrum row.
"""
from __future__ import annotations

import csv
import argparse
import gzip
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
BASE = ROOT / "experiments/class2_spectrum_structure_multitask_v1"
V3 = ROOT / "experiments/spectrum_smiles_group_supervision_v3"
CAT = ROOT / "data/catalogs/casmi26-pubchem-tier"
sys.path.insert(0, str(V3))
sys.path.insert(0, str(BASE))
from model import SpectrumStructureModel
from data import Corpus

SEED = 20261105
PPM = 10.0
SAMPLE_SIZE = 16
K = 4
BATCH = 256
WORKERS = min(48, os.cpu_count() or 1)
MASS = OFF = SMILES = FP = MEAN_P = KEYS = TAUT = GEN = BLOCKED = None


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def init_worker():
    global MASS, OFF, SMILES, FP, MEAN_P, KEYS, TAUT, GEN, BLOCKED
    RDLogger.DisableLog("rdApp.*")
    MASS = np.load(CAT / "pc_mass.npy", mmap_mode="r")
    OFF = np.load(CAT / "pc_off.npy", mmap_mode="r")
    SMILES = np.load(CAT / "pc_smiles.npy", mmap_mode="r")
    FP = np.load(HERE / "training_fingerprints.npy", mmap_mode="r")
    MEAN_P = np.load(HERE / "base_mean_fingerprint_predictions.npy", mmap_mode="r")
    KEYS = np.load(HERE / "training_structure_keys.npy", mmap_mode="r")
    BLOCKED = set(np.load(HERE / "reserved_identity_keys.npy", mmap_mode="r").astype("U14").tolist())
    TAUT = rdMolStandardize.TautomerEnumerator()
    GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=512, includeChirality=False)


def mine_one(task):
    sid, neutral_mass = task
    key = bytes(KEYS[sid]).decode("ascii")
    p = np.asarray(MEAN_P[sid], dtype=np.float32)
    tol = neutral_mass * PPM * 1e-6
    lo = int(np.searchsorted(MASS, neutral_mass - tol, side="left"))
    hi = int(np.searchsorted(MASS, neutral_mass + tol, side="right"))
    window_count = hi - lo
    rng = np.random.default_rng(SEED + int(sid))
    take = min(SAMPLE_SIZE, window_count)
    if take <= 0:
        return sid, window_count, 0, 0, 0, [], [], [], []
    rows = rng.choice(window_count, size=take, replace=False) + lo
    candidates = {}
    invalid = 0
    for row in rows:
        smi = bytes(SMILES[OFF[row] : OFF[row + 1]]).decode("ascii")
        try:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                invalid += 1
                continue
            Chem.RemoveStereochemistry(mol)
            mol = TAUT.Canonicalize(mol)
            Chem.SanitizeMol(mol)
            ckey = Chem.MolToInchiKey(mol)[:14]
            if not ckey or ckey == key or ckey in BLOCKED or ckey in candidates:
                continue
            fp = GEN.GetFingerprintAsNumPy(mol).astype(np.uint8)
            overlap = float(fp @ p)
            score = overlap / max(float(fp.sum()) + float(p.sum()) - overlap, 1e-12)
            candidates[ckey] = (int(row), fp, score)
        except (ValueError, RuntimeError):
            invalid += 1
    true_fp = np.asarray(FP[sid], dtype=np.float32)
    overlap = float(true_fp @ p)
    true_score = overlap / max(float(true_fp.sum()) + float(p.sum()) - overlap, 1e-12)
    chosen = sorted(candidates.items(), key=lambda x: (-x[1][2], x[0]))[:K]
    row_ids, keys, scores, packed_fps = [], [], [], []
    for ckey, (row, fp, score) in chosen:
        row_ids.append(row)
        keys.append(ckey.encode("ascii"))
        scores.append(score)
        packed_fps.append(np.packbits(fp, bitorder="little").tobytes())
    return sid, window_count, take, len(candidates), invalid, row_ids, keys, scores, packed_fps, true_score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse-frozen-predictions", action="store_true",
                        help="reuse the saved full fitting-spectrum predictions from the same source checkpoint")
    args = parser.parse_args()
    if not args.reuse_frozen_predictions and not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for the frozen model prediction pass")
    torch.set_num_threads(8)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    RDLogger.DisableLog("rdApp.*")
    corpus = Corpus()
    labels = np.load(BASE / "structure_labels.npz")
    structure_keys = labels["metric_key"]
    train_rows = np.asarray(corpus.train_indices, dtype=np.int64)
    row_sid = np.load(BASE / "row_structure_index.npy", mmap_mode="r")
    train_sid_per_row = np.asarray(row_sid[train_rows], dtype=np.int32)
    train_sids = np.unique(train_sid_per_row)
    assert len(train_rows) == 2_337_266 and len(train_sids) == 266_155
    assert np.all(train_sid_per_row >= 0) and np.all(corpus.partition_code[train_rows] == 0)

    # Query mass uses only spectrum-visible metadata. Median across each fitting
    # identity's spectra reproduces the competition search rule.
    mass_frame = pd.DataFrame({
        "sid": train_sid_per_row,
        "neutral_mass": np.asarray(corpus.meta_x[train_rows, 0], dtype=np.float64) * 500.0,
    })
    medians = mass_frame.groupby("sid", sort=True).neutral_mass.median()
    query_mass = np.full(len(structure_keys), np.nan, dtype=np.float64)
    query_mass[medians.index.to_numpy(np.int64)] = medians.to_numpy(np.float64)
    assert np.all(np.isfinite(query_mass[train_sids]))

    # Candidate structures from any reserved evaluation cohort are never
    # assigned a negative label, even when they occur in a fitting mass window.
    reserved_sources = {
        "prior_reserved": V3 / "prior_reserved_keys.csv",
        "development": V3 / "development_keys.csv",
        "final_holdout": V3 / "final_holdout_keys.csv",
        "fixed_v1": ROOT / "splits/fixed_v1/selected_structures.csv",
    }
    reserved: set[str] = set()
    source_counts = {}
    source_hashes = {}
    for name, path in reserved_sources.items():
        frame = pd.read_csv(path)
        source_keys = set(frame["metric_key"].astype(str))
        reserved.update(source_keys)
        source_counts[name] = len(source_keys)
        source_hashes[str(path.relative_to(ROOT))] = sha(path)
    selected = pd.read_parquet(ROOT / "experiments/class2_pubchem_fingerprint_v1/selected_spectra.parquet")
    class2_keys = set(selected.loc[selected.partition.isin(["tune", "confirm"]), "metric_key"].astype(str))
    reserved.update(class2_keys)
    fit_keys = set(labels["metric_key"][train_sids].astype(str))
    assert not (fit_keys & reserved), "The frozen fitting identities intersect a reserved evaluation cohort"
    source_counts["class2_tune_confirm"] = len(class2_keys)
    source_hashes[str((ROOT / "experiments/class2_pubchem_fingerprint_v1/selected_spectra.parquet").relative_to(ROOT))] = sha(ROOT / "experiments/class2_pubchem_fingerprint_v1/selected_spectra.parquet")
    reserved_array = np.asarray(sorted(reserved), dtype="S14")
    np.save(HERE / "reserved_identity_keys.npy", reserved_array)
    (HERE / "reserved_identity_sources.json").write_text(json.dumps({
        "unique_reserved_identity_count": len(reserved), "source_counts": source_counts,
        "source_sha256": source_hashes,
        "rule": "Never use these official keys as PubChem hard-negative labels; includes all prior reserved evaluation identities, frozen generation development/final identities, fixed_v1, and current Class 2 tune/confirm cohorts."
    }, indent=2) + "\n")

    # Mean the frozen model's 512 probabilities over every fitting spectrum for
    # each identity. The same identity-level hard negatives then train every
    # spectrum row for that molecule.
    source_checkpoint = BASE / "best.pt"
    started = time.monotonic()
    mean_prediction_path = HERE / "base_mean_fingerprint_predictions.npy"
    if args.reuse_frozen_predictions:
        assert mean_prediction_path.exists()
        assert sha(source_checkpoint) == "d5b9aa466d2609672602eb9ad8450cd53968c0546b7bd346024a3e5f8fc71169"
        pred_sum = np.load(mean_prediction_path, mmap_mode="r")
        assert pred_sum.shape == (len(structure_keys), 512)
        saved_keys = np.load(HERE / "training_structure_keys.npy", mmap_mode="r").astype("U14")
        assert np.array_equal(saved_keys, structure_keys.astype("U14"))
    else:
        settings = json.loads((V3 / "dataset_settings.json").read_text())
        model = SpectrumStructureModel(len(settings["adduct_vocabulary"]) + 1,
                                       len(settings["instrument_vocabulary"]) + 1,
                                       ring_classes=16).cuda().eval()
        model.load_state_dict(torch.load(source_checkpoint, map_location="cpu", weights_only=False)["model"])
        pred_sum = np.zeros((len(structure_keys), 512), dtype=np.float32)
        pred_count = np.zeros(len(structure_keys), dtype=np.int32)
        with torch.inference_mode():
            for start in range(0, len(train_rows), BATCH):
                ix = train_rows[start : start + BATCH]
                sids = np.asarray(row_sid[ix], dtype=np.int32)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(*corpus.inputs(ix, device="cuda"))["fingerprint_logits"]
                probs = logits.float().sigmoid().cpu().numpy()
                np.add.at(pred_sum, sids, probs)
                np.add.at(pred_count, sids, 1)
                if (start // BATCH + 1) % 1000 == 0:
                    print(f"Frozen predictions {min(start+len(ix),len(train_rows)):,}/{len(train_rows):,}", flush=True)
        pred_sum[train_sids] /= pred_count[train_sids, None]
        np.save(mean_prediction_path, pred_sum)
        np.save(HERE / "training_structure_keys.npy", structure_keys.astype("S14"))
        np.save(HERE / "training_fingerprints.npy", labels["fingerprint"])
        np.save(HERE / "training_query_neutral_masses.npy", query_mass)

    n_structures = len(structure_keys)
    packed_path = HERE / "pubchem_hard_negative_fingerprints_packed.npy"
    rowid_path = HERE / "pubchem_hard_negative_row_ids.npy"
    key_path = HERE / "pubchem_hard_negative_metric_keys.npy"
    score_path = HERE / "pubchem_hard_negative_similarity.npy"
    packed = np.lib.format.open_memmap(packed_path, mode="w+", dtype=np.uint8, shape=(n_structures, K, 64))
    packed[:] = 0
    rowids = np.lib.format.open_memmap(rowid_path, mode="w+", dtype=np.int64, shape=(n_structures, K))
    rowids[:] = -1
    keys = np.lib.format.open_memmap(key_path, mode="w+", dtype="S14", shape=(n_structures, K))
    keys[:] = b""
    scores = np.lib.format.open_memmap(score_path, mode="w+", dtype=np.float32, shape=(n_structures, K))
    scores[:] = np.nan

    csv_path = HERE / "pubchem_hard_negative_mining.csv.gz"
    headers = ["structure_id", "metric_key", "query_neutral_mass_da", "pubchem_window_rows", "sampled_rows", "valid_wrong_keys", "invalid_sample_rows", "correct_soft_tanimoto", "hardest_wrong_score", "hardest_wrong_outscored_correct"]
    writer_file = gzip.open(csv_path, "wt", newline="")
    writer = csv.DictWriter(writer_file, fieldnames=headers)
    writer.writeheader()
    tasks = [(int(sid), float(query_mass[sid])) for sid in train_sids]
    processed = 0
    rows_with_negative = 0
    correct_beaten = 0
    total_window_rows = 0
    try:
        with ProcessPoolExecutor(max_workers=WORKERS, initializer=init_worker) as pool:
            for batch_start in range(0, len(tasks), 1000):
                batch = tasks[batch_start : batch_start + 1000]
                futures = [pool.submit(mine_one, task) for task in batch]
                for future in as_completed(futures):
                    result = future.result()
                    if len(result) == 9:
                        sid, window_count, take, valid_count, invalid, chosen_ids, chosen_keys, chosen_scores, packed_fps = result
                        true_score = float("nan")
                    else:
                        sid, window_count, take, valid_count, invalid, chosen_ids, chosen_keys, chosen_scores, packed_fps, true_score = result
                    if chosen_ids:
                        rowids[sid, :len(chosen_ids)] = chosen_ids
                        keys[sid, :len(chosen_ids)] = chosen_keys
                        scores[sid, :len(chosen_ids)] = chosen_scores
                        packed[sid, :len(chosen_ids)] = np.frombuffer(b"".join(packed_fps), dtype=np.uint8).reshape(-1, 64)
                        rows_with_negative += 1
                        if chosen_scores[0] > true_score:
                            correct_beaten += 1
                    total_window_rows += window_count
                    writer.writerow({
                        "structure_id": sid,
                        "metric_key": str(structure_keys[sid]),
                        "query_neutral_mass_da": query_mass[sid],
                        "pubchem_window_rows": window_count,
                        "sampled_rows": take,
                        "valid_wrong_keys": valid_count,
                        "invalid_sample_rows": invalid,
                        "correct_soft_tanimoto": true_score,
                        "hardest_wrong_score": chosen_scores[0] if chosen_scores else "",
                        "hardest_wrong_outscored_correct": int(bool(chosen_scores) and chosen_scores[0] > true_score),
                    })
                    processed += 1
                packed.flush(); rowids.flush(); keys.flush(); scores.flush()
                if processed % 10_000 == 0 or processed == len(tasks):
                    print(f"Mined actual PubChem windows for {processed:,}/{len(tasks):,} fitting identities in {(time.monotonic()-started)/60:.1f} min", flush=True)
    finally:
        writer_file.close()

    result = {
        "source_checkpoint_sha256": sha(source_checkpoint),
        "train_sha256": sha(ROOT / "data/train.parquet"),
        "split_sha256": sha(V3 / "split_freeze.json"),
        "candidate_bank": "data/catalogs/casmi26-pubchem-tier; full mass-sorted 105,875,489-structure attached tier",
        "candidate_rule": "For each fitting identity, use its median spectrum-derived neutral mass and the attached PubChem ±10 ppm interval; sample 16 actual PubChem rows deterministically, exclude all reserved evaluation identities and the truth, rank remaining distinct wrong keys using frozen-model soft Tanimoto, retain up to four.",
        "fitting_structures": len(train_sids),
        "fitting_spectra_scored_by_start_model": len(train_rows),
        "fitting_spectrum_rows": len(train_rows),
        "heldout_identities_used_as_negative_labels": 0,
        "reserved_identity_keys": len(reserved),
        "reserved_identity_keys_sha256": sha(HERE / "reserved_identity_keys.npy"),
        "reserved_identity_source_sha256": source_hashes,
        "sample_size_per_window": SAMPLE_SIZE,
        "hard_negatives_per_identity": K,
        "identities_with_one_or_more_pubchem_negatives": rows_with_negative,
        "identity_negative_coverage": rows_with_negative / len(train_sids),
        "hardest_sampled_pubchem_negative_outscored_correct": correct_beaten,
        "fraction_with_wrong_score_above_correct": correct_beaten / max(rows_with_negative, 1),
        "pubchem_window_row_count_total_across_identities": int(total_window_rows),
        "pubchem_window_row_count_median": float(np.median([int(r["pubchem_window_rows"]) for r in csv.DictReader(gzip.open(csv_path, "rt"))])),
        "fingerprint": {"radius": 2, "bits": 512, "include_chirality": False},
        "seconds": time.monotonic() - started,
        "workers": WORKERS,
        "gpu": "not used (reused frozen predictions)" if args.reuse_frozen_predictions else torch.cuda.get_device_name(0),
        "gpu_peak_allocated_gib": None if args.reuse_frozen_predictions else torch.cuda.max_memory_allocated() / 2**30,
        "outputs": {
            "packed_negative_fingerprints": packed_path.name,
            "pubchem_row_ids": rowid_path.name,
            "official_negative_keys": key_path.name,
            "negative_scores": score_path.name,
            "per_identity_mining_log": csv_path.name,
            "reserved_identity_keys": "reserved_identity_keys.npy",
            "output_sha256": {p.name: sha(p) for p in (packed_path, rowid_path, key_path, score_path, csv_path, mean_prediction_path, HERE / "reserved_identity_keys.npy")},
        },
    }
    (HERE / "pubchem_hard_negative_mining.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
