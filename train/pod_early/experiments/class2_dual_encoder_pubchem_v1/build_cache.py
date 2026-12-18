"""Build the one-time official-key graph and confirmation-candidate caches."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sqlite3
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
BASE = ROOT / "experiments/class2_spectrum_structure_multitask_v1"
SOURCE = ROOT / "experiments/class2_spectrum_structure_hard_negative_pubchem_v1"
V3 = ROOT / "experiments/spectrum_smiles_group_supervision_v3"
CLASS2 = ROOT / "experiments/class2_pubchem_fingerprint_v1"
CAT = ROOT / "data/catalogs/casmi26-pubchem-tier"
WORKERS = min(48, os.cpu_count() or 1)
ROW_CHUNK = 4096
GRAPH_CHUNK = 2048
MASS = OFF = SMILES = TAUT = None


def sha(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def init_row_worker():
    global MASS, OFF, SMILES, TAUT
    RDLogger.DisableLog("rdApp.*")
    MASS = np.load(CAT / "pc_mass.npy", mmap_mode="r")
    OFF = np.load(CAT / "pc_off.npy", mmap_mode="r")
    SMILES = np.load(CAT / "pc_smiles.npy", mmap_mode="r")
    TAUT = rdMolStandardize.TautomerEnumerator()


def canonicalize_rows(task):
    start, rows = task
    keys = np.full(len(rows), b"", dtype="S14")
    unique = {}
    for i, row in enumerate(rows):
        try:
            smi = bytes(SMILES[OFF[row] : OFF[row + 1]]).decode("ascii")
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            Chem.RemoveStereochemistry(mol)
            mol = TAUT.Canonicalize(mol)
            Chem.SanitizeMol(mol)
            key = Chem.MolToInchiKey(mol)[:14]
            if not key:
                continue
            keys[i] = key.encode("ascii")
            if key not in unique:
                unique[key] = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
        except (ValueError, RuntimeError):
            continue
    return start, keys, list(unique.items())


def init_graph_worker():
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")


def graph_worker(task):
    from graph_features import featurize_mol
    start, graph_ids, smiles = task
    node_ptr = [0]
    edge_ptr = [0]
    node_parts, edge_parts, edge_attr_parts, fp_parts = [], [], [], []
    node_total = edge_total = 0
    for smi in smiles:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"Invalid cached canonical SMILES at graph id {graph_ids[0]}")
        x, edge_index, edge_attr, fp = featurize_mol(mol)
        node_parts.append(x)
        edge_parts.append(edge_index + node_total)
        edge_attr_parts.append(edge_attr)
        fp_parts.append(fp)
        node_total += len(x)
        edge_total += edge_index.shape[1]
        node_ptr.append(node_total)
        edge_ptr.append(edge_total)
    return (
        int(start), np.asarray(graph_ids, dtype=np.int64),
        np.concatenate(node_parts, axis=0),
        np.concatenate(edge_parts, axis=1) if edge_parts else np.empty((2, 0), np.int32),
        np.concatenate(edge_attr_parts, axis=0) if edge_attr_parts else np.empty((0, 8), np.float16),
        np.asarray(node_ptr, dtype=np.int64), np.asarray(edge_ptr, dtype=np.int64),
        np.stack(fp_parts).astype(np.uint8, copy=False),
    )


def main():
    import sys
    sys.path.insert(0, str(V3))
    sys.path.insert(0, str(HERE))
    from data import Corpus
    from graph_features import EDGE_DIM, NODE_DIM, canonicalize_smiles

    started = time.monotonic()
    corpus = Corpus()
    labels_archive = np.load(BASE / "structure_labels.npz")
    # NpzFile decompresses a member on every access. Materialize the two label
    # vectors once; indexing the archive inside a 266k loop repeatedly inflated
    # the whole SMILES array and made this preprocessing needlessly quadratic.
    label_keys = labels_archive["metric_key"]
    label_smiles = labels_archive["canonical_smiles"]
    labels_archive.close()
    row_sid = np.load(BASE / "row_structure_index.npy", mmap_mode="r")
    train_rows = np.asarray(corpus.train_indices, dtype=np.int64)
    train_sids = np.unique(np.asarray(row_sid[train_rows], dtype=np.int32))
    assert len(train_sids) == 266_155 and len(train_rows) == 2_337_266

    negative_rows = np.load(SOURCE / "pubchem_hard_negative_row_ids.npy", mmap_mode="r")
    negative_keys = np.load(SOURCE / "pubchem_hard_negative_metric_keys.npy", mmap_mode="r")
    reserved = set(np.load(SOURCE / "reserved_identity_keys.npy", mmap_mode="r").astype("U14").tolist())
    assert not (set(label_keys[train_sids].astype(str)) & reserved)
    assert not (set(negative_keys[train_sids][negative_rows[train_sids] >= 0].astype("U14").tolist()) & reserved)

    selected = pd.read_parquet(CLASS2 / "selected_spectra.parquet")
    confirm = selected[selected.partition.eq("confirm")]
    confirm_keys = sorted(confirm.metric_key.unique())
    masses = confirm.groupby("metric_key", sort=True).neutral_mass_da.median()
    pc_mass = np.load(CAT / "pc_mass.npy", mmap_mode="r")
    windows = []
    all_candidate_rows = []
    for query_key in confirm_keys:
        mass = float(masses.loc[query_key])
        tol = mass * 10.0e-6
        lo = int(np.searchsorted(pc_mass, mass - tol, side="left"))
        hi = int(np.searchsorted(pc_mass, mass + tol, side="right"))
        windows.append((query_key, mass, lo, hi))
        all_candidate_rows.append(np.arange(lo, hi, dtype=np.int64))
    confirm_rows = np.unique(np.concatenate(all_candidate_rows))
    neg_rows = np.unique(np.asarray(negative_rows[train_sids]).reshape(-1))
    neg_rows = neg_rows[neg_rows >= 0]
    pubchem_rows = np.unique(np.concatenate((confirm_rows, neg_rows)))
    np.save(HERE / "confirm_candidate_pubchem_rows.npy", confirm_rows)
    np.save(HERE / "pubchem_rows_to_canonicalize.npy", pubchem_rows)
    pd.DataFrame(windows, columns=["query_metric_key", "neutral_mass_da", "lo", "hi"]).to_csv(HERE / "confirm_mass_windows.csv", index=False)

    db_path = HERE / "graph_structures.sqlite"
    if db_path.exists():
        db_path.unlink()
    db = sqlite3.connect(db_path)
    db.execute("PRAGMA journal_mode=OFF")
    db.execute("PRAGMA synchronous=OFF")
    db.execute("PRAGMA temp_store=MEMORY")
    db.execute("CREATE TABLE molecules(metric_key TEXT PRIMARY KEY, canonical_smiles TEXT NOT NULL)")
    db.execute("CREATE TABLE pubchem_rows(row_id INTEGER PRIMARY KEY, metric_key TEXT NOT NULL)")

    # Positive fitting structures are inserted first so their target spelling
    # exactly matches the frozen canonical-tautomer label archive.
    # These are the already-frozen canonical-tautomer labels used by V1.
    # Re-running expensive tautomer enumeration over 266k labels adds no new
    # information. Verify a deterministic sample against the official key,
    # then use the trusted label archive directly.
    RDLogger.DisableLog("rdApp.*")
    sample = train_sids[np.linspace(0, len(train_sids) - 1, min(128, len(train_sids)), dtype=int)]
    taut = rdMolStandardize.TautomerEnumerator()
    for sid in sample:
        _, calculated_key = canonicalize_smiles(str(label_smiles[sid]), taut)
        if calculated_key != str(label_keys[sid]):
            raise ValueError(f"Training label identity mismatch for structure id {sid}: {label_keys[sid]} != {calculated_key}")
    positive_records = [(str(label_keys[sid]), str(label_smiles[sid])) for sid in train_sids]
    db.executemany("INSERT OR IGNORE INTO molecules VALUES (?,?)", positive_records)
    db.commit()
    del positive_records

    print(f"Canonicalizing {len(pubchem_rows):,} distinct PubChem rows", flush=True)
    row_key_path = HERE / "pubchem_row_metric_keys.npy"
    row_keys = np.lib.format.open_memmap(row_key_path, mode="w+", dtype="S14", shape=(len(pubchem_rows),))
    row_tasks = [(start, pubchem_rows[start:start + ROW_CHUNK]) for start in range(0, len(pubchem_rows), ROW_CHUNK)]
    with ProcessPoolExecutor(max_workers=WORKERS, initializer=init_row_worker) as pool:
        for chunk_no, (start, keys, unique_pairs) in enumerate(pool.map(canonicalize_rows, row_tasks, chunksize=1), start=1):
            row_keys[start:start + len(keys)] = keys
            db.executemany("INSERT OR IGNORE INTO molecules VALUES (?,?)", unique_pairs)
            db.executemany("INSERT INTO pubchem_rows VALUES (?,?)", zip(pubchem_rows[start:start + len(keys)].tolist(), keys.astype("U14").tolist()))
            if chunk_no % 50 == 0:
                db.commit()
                row_keys.flush()
                print(f"Canonicalized {min(start+len(keys),len(pubchem_rows)):,}/{len(pubchem_rows):,} PubChem rows", flush=True)
    row_keys.flush()
    db.commit()

    # Verify cached negative row identities against the clean frozen table.
    neg_flat_rows = np.asarray(negative_rows[train_sids]).reshape(-1)
    neg_flat_keys = np.asarray(negative_keys[train_sids]).reshape(-1)
    valid_neg = neg_flat_rows >= 0
    neg_pos = np.searchsorted(pubchem_rows, neg_flat_rows[valid_neg])
    assert np.all(pubchem_rows[neg_pos] == neg_flat_rows[valid_neg])
    assert np.array_equal(row_keys[neg_pos], neg_flat_keys[valid_neg])
    assert not (set(neg_flat_keys[valid_neg].astype("U14").tolist()) & reserved)

    # Export sorted, deterministic graph-id table and memory-mapped keys.
    n_graphs = int(db.execute("SELECT COUNT(*) FROM molecules").fetchone()[0])
    key_path = HERE / "unique_metric_keys.npy"
    unique_keys = np.lib.format.open_memmap(key_path, mode="w+", dtype="S14", shape=(n_graphs,))
    structures_path = HERE / "unique_structures.parquet"
    writer = None
    cursor = db.execute("SELECT metric_key,canonical_smiles FROM molecules ORDER BY metric_key")
    graph_id = 0
    while True:
        records = cursor.fetchmany(50_000)
        if not records:
            break
        ks = [x[0] for x in records]
        ss = [x[1] for x in records]
        unique_keys[graph_id:graph_id + len(ks)] = np.asarray(ks, dtype="S14")
        table = pa.Table.from_pydict({"graph_id": np.arange(graph_id, graph_id + len(ks), dtype=np.int64),
                                      "metric_key": ks, "canonical_smiles": ss})
        if writer is None:
            writer = pq.ParquetWriter(structures_path, table.schema, compression="zstd")
        writer.write_table(table)
        graph_id += len(ks)
    writer.close()
    unique_keys.flush()
    assert graph_id == n_graphs
    db.close()
    del row_keys

    # Generate graph tensors in bounded multiprocessing chunks.
    parts_dir = HERE / "graph_parts"
    parts_dir.mkdir(exist_ok=True)
    parquet = pq.ParquetFile(structures_path)
    tasks = []
    for batch in parquet.iter_batches(batch_size=GRAPH_CHUNK, columns=["graph_id", "canonical_smiles"]):
        ids = batch.column(0).to_numpy(zero_copy_only=False).astype(np.int64)
        smiles = batch.column(1).to_pylist()
        tasks.append((int(ids[0]), ids, smiles))
    # Bound outstanding tasks; completed chunks are persisted immediately.
    part_meta = []
    with ProcessPoolExecutor(max_workers=WORKERS, initializer=init_graph_worker) as pool:
        for base in range(0, len(tasks), WORKERS * 2):
            futures = [pool.submit(graph_worker, task) for task in tasks[base:base + WORKERS * 2]]
            for future in as_completed(futures):
                result = future.result()
                start, ids, x, edge_index, edge_attr, node_ptr, edge_ptr, fp = result
                path = parts_dir / f"part_{start:09d}.npz"
                np.savez(path, graph_ids=ids, node_x=x, edge_index=edge_index, edge_attr=edge_attr,
                         node_ptr=node_ptr, edge_ptr=edge_ptr, fp512=fp)
                part_meta.append({"start": start, "path": path.name, "graphs": len(ids),
                                  "nodes": len(x), "edges": edge_index.shape[1]})
            if len(part_meta) % 100 < WORKERS * 2:
                print(f"Featurized {sum(x['graphs'] for x in part_meta):,}/{n_graphs:,} molecular graphs", flush=True)

    part_meta.sort(key=lambda x: x["start"])
    total_nodes = sum(x["nodes"] for x in part_meta)
    total_edges = sum(x["edges"] for x in part_meta)
    node_x = np.lib.format.open_memmap(HERE / "graph_node_x.npy", mode="w+", dtype=np.float16, shape=(total_nodes, NODE_DIM))
    edge_index = np.lib.format.open_memmap(HERE / "graph_edge_index.npy", mode="w+", dtype=np.int32, shape=(2, total_edges))
    edge_attr = np.lib.format.open_memmap(HERE / "graph_edge_attr.npy", mode="w+", dtype=np.float16, shape=(total_edges, EDGE_DIM))
    node_ptr = np.lib.format.open_memmap(HERE / "graph_node_ptr.npy", mode="w+", dtype=np.int64, shape=(n_graphs + 1,))
    edge_ptr = np.lib.format.open_memmap(HERE / "graph_edge_ptr.npy", mode="w+", dtype=np.int64, shape=(n_graphs + 1,))
    fp512 = np.lib.format.open_memmap(HERE / "unique_fp512.npy", mode="w+", dtype=np.uint8, shape=(n_graphs, 512))
    g_cursor = n_cursor = e_cursor = 0
    node_ptr[0] = edge_ptr[0] = 0
    for info in part_meta:
        part = np.load(parts_dir / info["path"])
        n, e, g = info["nodes"], info["edges"], info["graphs"]
        node_x[n_cursor:n_cursor+n] = part["node_x"]
        edge_index[:, e_cursor:e_cursor+e] = part["edge_index"] + n_cursor
        edge_attr[e_cursor:e_cursor+e] = part["edge_attr"]
        fp512[g_cursor:g_cursor+g] = part["fp512"]
        node_ptr[g_cursor+1:g_cursor+g+1] = part["node_ptr"][1:] + n_cursor
        edge_ptr[g_cursor+1:g_cursor+g+1] = part["edge_ptr"][1:] + e_cursor
        g_cursor += g; n_cursor += n; e_cursor += e
        part.close()
    for arr in (node_x, edge_index, edge_attr, node_ptr, edge_ptr, fp512, unique_keys):
        arr.flush()
    assert (g_cursor, n_cursor, e_cursor) == (n_graphs, total_nodes, total_edges)

    # Confirmation mass-window rows -> distinct official structure -> graph id.
    row_keys = np.load(row_key_path, mmap_mode="r")
    candidate_records = []
    truth_by_key = confirm.groupby("metric_key", sort=True).size().to_dict()
    expected = pd.read_csv(SOURCE / "rankings/selected_confirm/candidate_rank_metadata.csv").set_index("metric_key")
    for query_key, mass, lo, hi in windows:
        query_rows = np.arange(lo, hi, dtype=np.int64)
        pos = np.searchsorted(pubchem_rows, query_rows)
        assert np.all(pubchem_rows[pos] == query_rows)
        keys = np.unique(row_keys[pos])
        keys = keys[keys != b""]
        gids = np.searchsorted(unique_keys, keys)
        assert np.all(unique_keys[gids] == keys)
        if query_key not in expected.index or len(keys) != int(expected.loc[query_key, "pool_keys"]):
            raise ValueError(f"Candidate pool mismatch for {query_key}: built {len(keys)}, baseline {expected.loc[query_key, 'pool_keys']}")
        candidate_records.extend((query_key, k.decode("ascii"), int(g)) for k, g in zip(keys, gids))
    candidate_frame = pd.DataFrame(candidate_records, columns=["query_metric_key", "candidate_metric_key", "graph_id"])
    candidate_frame.to_parquet(HERE / "confirm_candidate_windows.parquet", index=False, compression="zstd")
    candidate_gids = np.unique(candidate_frame.graph_id.to_numpy(np.int64))
    np.save(HERE / "confirm_candidate_graph_ids.npy", candidate_gids)
    np.save(HERE / "confirm_candidate_metric_keys.npy", unique_keys[candidate_gids])

    # Required single-file torch tensor cache (the .npy companions are used for
    # memory-mapped batched access during full-corpus training).
    torch.save({
        "node_x": torch.from_numpy(np.asarray(node_x)),
        "edge_index": torch.from_numpy(np.asarray(edge_index)),
        "edge_attr": torch.from_numpy(np.asarray(edge_attr)),
        "node_ptr": torch.from_numpy(np.asarray(node_ptr)),
        "edge_ptr": torch.from_numpy(np.asarray(edge_ptr)),
        "metric_key": torch.from_numpy(np.asarray(unique_keys).view(np.uint8).reshape(n_graphs, 14).copy()),
        "node_dim": NODE_DIM, "edge_dim": EDGE_DIM,
    }, HERE / "unique_mol_graphs.pt")

    manifest = {
        "positive_training_structures": len(train_sids),
        "positive_training_spectrum_rows": len(train_rows),
        "reserved_identity_keys": len(reserved),
        "hard_negative_slots": int((negative_rows[train_sids] >= 0).sum()),
        "unique_negative_structures": len(set(negative_keys[train_sids][negative_rows[train_sids] >= 0].astype("U14").tolist())),
        "confirmation_structures": len(confirm_keys),
        "confirmation_raw_mass_window_rows": int(sum(hi-lo for _, _, lo, hi in windows)),
        "confirmation_distinct_candidate_pool_total": int(candidate_frame.groupby("query_metric_key").size().sum()),
        "confirmation_unique_candidate_structures": len(candidate_gids),
        "unique_graph_structures_total": n_graphs,
        "graph_nodes": total_nodes,
        "directed_graph_edges": total_edges,
        "node_feature_dim": NODE_DIM,
        "edge_feature_dim": EDGE_DIM,
        "fingerprint": {"radius": 2, "bits": 512, "include_chirality": False},
        "training_data_sha256": sha(ROOT / "data/train.parquet"),
        "split_sha256": sha(V3 / "split_freeze.json"),
        "negative_cache_sha256": sha(SOURCE / "pubchem_hard_negative_fingerprints_packed.npy"),
        "reserved_keys_sha256": sha(SOURCE / "reserved_identity_keys.npy"),
        "candidate_windows_sha256": sha(HERE / "confirm_candidate_windows.parquet"),
        "seconds": time.monotonic() - started,
        "workers": WORKERS,
        "outputs": {},
    }
    output_files = ["unique_mol_graphs.pt", "unique_fp512.npy", "unique_metric_keys.npy",
                    "unique_structures.parquet", "graph_node_x.npy", "graph_edge_index.npy",
                    "graph_edge_attr.npy", "graph_node_ptr.npy", "graph_edge_ptr.npy",
                    "confirm_candidate_windows.parquet", "confirm_candidate_graph_ids.npy",
                    "confirm_candidate_metric_keys.npy", "confirm_candidate_pubchem_rows.npy",
                    "pubchem_rows_to_canonicalize.npy", "pubchem_row_metric_keys.npy"]
    manifest["outputs"] = {name: {"bytes": (HERE/name).stat().st_size, "sha256": sha(HERE/name)} for name in output_files}
    (HERE / "graph_cache_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
