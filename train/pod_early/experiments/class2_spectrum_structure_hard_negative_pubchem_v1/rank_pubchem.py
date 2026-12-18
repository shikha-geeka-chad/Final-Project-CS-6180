"""Rank complete PubChem ±10 ppm windows with a named prediction archive."""
from __future__ import annotations

import argparse
import gzip
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
CAT = ROOT / "data/catalogs/casmi26-pubchem-tier"
BASE = ROOT / "experiments/class2_spectrum_structure_multitask_v1"
SELECTED = ROOT / "experiments/class2_pubchem_fingerprint_v1/selected_spectra.parquet"
FP_BITS = 512
RING_CAP = 15
PPM = 10.0
WORKERS = min(48, os.cpu_count() or 1)
MASS = OFF = SMILES = TAUT = GEN = None
from sys import path as sys_path
sys_path.insert(0, str(ROOT / "experiments/spectrum_smiles_group_supervision_v3"))
from group_labels import labels_for_mol


def init_worker():
    global MASS, OFF, SMILES, TAUT, GEN
    RDLogger.DisableLog("rdApp.*")
    MASS = np.load(CAT / "pc_mass.npy", mmap_mode="r")
    OFF = np.load(CAT / "pc_off.npy", mmap_mode="r")
    SMILES = np.load(CAT / "pc_smiles.npy", mmap_mode="r")
    TAUT = rdMolStandardize.TautomerEnumerator()
    GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FP_BITS, includeChirality=False)


def zscore(x):
    x = np.asarray(x, dtype=np.float64)
    return (x - x.mean()) / max(float(x.std()), 1e-8)


def rank_one(task):
    sample, key, mass, pfp, pring, pgroup = task
    tol = mass * PPM * 1e-6
    lo = int(np.searchsorted(MASS, mass - tol, side="left"))
    hi = int(np.searchsorted(MASS, mass + tol, side="right"))
    records = {}
    invalid = 0
    for row in range(lo, hi):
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
            if not ckey or ckey in records:
                continue
            fp = GEN.GetFingerprintAsNumPy(mol).astype(np.uint8)
            groups = np.asarray(labels_for_mol(mol), dtype=np.uint8)
            rings = np.minimum(
                [rdMolDescriptors.CalcNumRings(mol), rdMolDescriptors.CalcNumAromaticRings(mol), rdMolDescriptors.CalcNumAliphaticRings(mol)],
                RING_CAP,
            ).astype(np.int64)
            records[ckey] = (Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False), fp, groups, rings)
        except (ValueError, RuntimeError):
            invalid += 1
    keys = list(records)
    if not keys:
        return {"sample_id": sample, "metric_key": key, "window_rows": hi - lo, "invalid_rows": invalid,
                "pool_keys": 0, "truth_in_window": False, "truth_rank_fp": None,
                "truth_rank_multitask": None, "ranked": []}
    fps = np.stack([records[k][1] for k in keys]).astype(np.float32)
    groups = np.stack([records[k][2] for k in keys]).astype(np.float32)
    rings = np.stack([records[k][3] for k in keys]).astype(np.int64)
    overlap = fps @ pfp
    fp_score = overlap / np.maximum(float(pfp.sum()) + fps.sum(axis=1) - overlap, 1e-12)
    pg = np.clip(pgroup, 1e-6, 1 - 1e-6)
    group_score = (groups * np.log(pg) + (1 - groups) * np.log(1 - pg)).mean(axis=1)
    pr = np.clip(pring, 1e-8, 1.0)
    ring_score = np.log(pr[np.arange(3)[None, :], rings]).mean(axis=1)
    combo = zscore(fp_score) + 0.1 * zscore(group_score) + 0.1 * zscore(ring_score)
    order_fp = sorted(range(len(keys)), key=lambda i: (-float(fp_score[i]), keys[i]))
    order_combo = sorted(range(len(keys)), key=lambda i: (-float(combo[i]), keys[i]))
    rank_fp = {keys[i]: j + 1 for j, i in enumerate(order_fp)}
    rank_combo = {keys[i]: j + 1 for j, i in enumerate(order_combo)}
    selected = set(order_fp[:1000]) | set(order_combo[:1000])
    ranked = []
    for i in sorted(selected, key=lambda j: (rank_fp[keys[j]], keys[j])):
        ranked.append({
            "candidate_metric_key": keys[i],
            "smiles": records[keys[i]][0],
            "fingerprint_score": float(fp_score[i]),
            "fingerprint_rank": rank_fp[keys[i]],
            "group_log_probability": float(group_score[i]),
            "ring_log_probability": float(ring_score[i]),
            "multitask_score": float(combo[i]),
            "multitask_rank": rank_combo[keys[i]],
        })
    return {"sample_id": sample, "metric_key": key, "window_rows": hi - lo, "invalid_rows": invalid,
            "pool_keys": len(keys), "truth_in_window": key in records,
            "truth_rank_fp": rank_fp.get(key), "truth_rank_multitask": rank_combo.get(key), "ranked": ranked}


def predictions_for(path: Path, partition: str):
    pred = np.load(path)
    if "partition" in pred.files:
        mask = pred["partition"] == partition
        keys = pred["metric_key"][mask].tolist()
        fps, rings, groups = pred["fingerprint"][mask], pred["ring"][mask], pred["group"][mask]
    else:
        keys = pred[f"{partition}_metric_key"].tolist()
        fps = pred[f"{partition}_fingerprint"]
        rings = pred[f"{partition}_ring_probabilities"]
        groups = pred[f"{partition}_group_probabilities"]
    return {k: (fps[i].astype(np.float32), rings[i].astype(np.float32), groups[i].astype(np.float32)) for i, k in enumerate(keys)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--partition", choices=("tune", "confirm"), required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--workers", type=int, default=WORKERS)
    args = parser.parse_args()
    pred_map = predictions_for(args.predictions, args.partition)
    selected = pd.read_parquet(SELECTED)
    selected = selected[selected.partition.eq(args.partition)]
    truth = selected.groupby("metric_key", sort=True).agg(mass=("neutral_mass_da", "median")).reset_index()
    assert len(truth) == 200 and set(truth.metric_key) == set(pred_map)
    tasks = [
        (i, row.metric_key, float(row.mass), *pred_map[row.metric_key])
        for i, row in enumerate(truth.itertuples(index=False))
    ]
    outdir = HERE / "rankings" / f"{args.name}_{args.partition}"
    partial_dir = outdir / "partials"
    outdir.mkdir(parents=True, exist_ok=True)
    partial_dir.mkdir(exist_ok=True)
    results = []
    for path in partial_dir.glob("*.json.gz"):
        with gzip.open(path, "rt") as f:
            results.append(json.load(f))
    done = {int(x["sample_id"]) for x in results}
    tasks = [t for t in tasks if t[0] not in done]
    started = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker) as pool:
        futures = [pool.submit(rank_one, task) for task in tasks]
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            with gzip.open(partial_dir / f"{result['sample_id']:03d}.json.gz", "wt") as f:
                json.dump(result, f, separators=(",", ":"))
            if len(results) % 10 == 0:
                print(f"{args.name}/{args.partition}: ranked {len(results)}/200 in {time.monotonic()-started:.1f}s", flush=True)
    results.sort(key=lambda x: x["sample_id"])
    metadata = []
    ranked_rows = []
    for result in results:
        metadata.append({k: result[k] for k in ("metric_key", "window_rows", "invalid_rows", "pool_keys", "truth_in_window", "truth_rank_fp", "truth_rank_multitask")})
        ranked_rows.extend({"query_metric_key": result["metric_key"], **row} for row in result["ranked"])
    meta_path = outdir / "candidate_rank_metadata.csv"
    pd.DataFrame(metadata).to_csv(meta_path, index=False)
    parquet_path = outdir / "candidate_ranked_top1000.parquet"
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(ranked_rows), preserve_index=False), parquet_path, compression="zstd")
    fp_ranks = pd.Series([x["truth_rank_fp"] for x in results], dtype="float64")
    mt_ranks = pd.Series([x["truth_rank_multitask"] for x in results], dtype="float64")
    def summarize(ranks):
        rr = np.where(ranks.le(25), 1 / np.maximum(ranks.to_numpy(), 1), 0.0)
        return {"rank1": int(ranks.eq(1).sum()), "top5": int(ranks.le(5).sum()), "top25": int(ranks.le(25).sum()), "top1000": int(ranks.le(1000).sum()), "mrr25": float(rr.mean())}
    summary = {
        "name": args.name,
        "partition": args.partition,
        "structures": len(results),
        "mass_window_truth_coverage": int(sum(x["truth_in_window"] for x in results)),
        "mass_window_rows": int(sum(x["window_rows"] for x in results)),
        "deduplicated_candidate_pool_total": int(sum(x["pool_keys"] for x in results)),
        "fingerprint_only": summarize(fp_ranks),
        "fingerprint_plus_groups_rings_fixed_weights": summarize(mt_ranks),
        "runtime_seconds": time.monotonic() - started,
        "worker_count": args.workers,
        "candidate_rule": "Same attached PubChem tier, measured neutral mass ±10 ppm, official-key candidate dedup; all candidates in each mass window are ranked.",
        "outputs": {"metadata": meta_path.name, "ranked_candidates": parquet_path.name},
    }
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
