"""Class 3 V2: shift-aware top-60 retrieval, two-step edits, seed convergence.

Inference only. It reuses frozen V3 spectrum/structure encoders and saved V1
query-spectrum embeddings. It intentionally does not run V1's exhaustive oracle.
"""
import hashlib
import importlib.util
import json
import math
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem import Descriptors

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
C1 = ROOT / "experiments/class3_analog_enum_v1"
V1 = ROOT / "experiments/class2_dual_encoder_pubchem_v1"
V2 = ROOT / "experiments/class2_dual_encoder_pubchem_v2"
V3 = ROOT / "experiments/class2_dual_encoder_pubchem_v3"
BASE = ROOT / "experiments/class2_spectrum_structure_multitask_v1"
DATA = ROOT / "data/train.parquet"
RESERVED_PATH = ROOT / "experiments/class2_spectrum_structure_hard_negative_pubchem_v1/reserved_identity_keys.npy"
COHORTS = [
    "Untouched Reserved — Conservative NP",
    "Untouched Reserved — Spectraverse",
    "Slice A — Enveda Bruker timsTOF NP",
    "Confirmation 200 — Synthetic",
]
TOP_M = 60
PER_SHIFT_QUOTA = 1
SEED_PPM = 15
PRODUCT_PPM = 10


def import_v1_runner():
    sys.path.insert(0, str(C1))
    spec = importlib.util.spec_from_file_location("class3_v1_helpers", C1 / "run_class3_benchmark.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def build_rule_routes(mutator):
    base = list(mutator.BIOCHEMICAL_SHIFTS)
    by_name = {r.name.split(" (")[0]: r for r in base}
    # Operation ids and their exact V1 mass shifts.
    by_op = {r.op_type: r for r in base}
    combos = [
        ("+2O", "add_O", "add_O"),
        ("+2CH2", "add_CH2", "add_CH2"),
        ("+O+CH2", "add_O", "add_CH2"),
        ("-2O", "del_O", "del_O"),
        ("-2CH2", "del_CH2", "del_CH2"),
        ("-O-CH2", "del_O", "del_CH2"),
        ("+CH2-O", "add_CH2", "del_O"),
        ("+O-CH2", "add_O", "del_CH2"),
        ("+O+H2", "add_O", "add_H2"),
        ("+CH2+H2", "add_CH2", "add_H2"),
    ]
    combo_routes = []
    for name, first, second in combos:
        combo_routes.append({"name": name, "ops": [first, second],
                             "delta": by_op[first].delta_mass + by_op[second].delta_mass,
                             "steps": 2})
    single_routes = [{"name": r.name, "ops": [r.op_type], "delta": r.delta_mass, "steps": 1} for r in base]
    return single_routes + combo_routes


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("Frozen V3 inference requires CUDA")
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("high")
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    run = import_v1_runner()
    mutator = run.load_module("class3_v2_mutator", C1 / "analog_mutator.py")
    routes = build_rule_routes(mutator)
    reserved = set(np.load(RESERVED_PATH).astype("U14").tolist())

    # Fit identities are reconstructed from the frozen V3 row split without
    # creating/loading Corpus or scanning the full training Parquet.
    labels = np.load(BASE / "structure_labels.npz")
    label_keys = labels["metric_key"].astype("U14")
    row_sid = np.load(BASE / "row_structure_index.npy", mmap_mode="r")
    train_rows = np.load(ROOT / "experiments/spectrum_smiles_group_supervision_v3/train_indices.npy", mmap_mode="r")
    fit_sids = np.unique(np.asarray(row_sid[train_rows], dtype=np.int32))
    fit_keys = set(label_keys[fit_sids].tolist())
    labels.close()
    if len(fit_keys) != 266155:
        raise ValueError(f"Expected 266,155 frozen V3 fitting identities, found {len(fit_keys)}")
    if fit_keys & reserved:
        raise ValueError("Reserved identity leakage in V3 fitting key set")

    graph_structs = pd.read_parquet(V2 / "v2_training_graph_structures.parquet")
    graph_structs["metric_key"] = graph_structs.metric_key.astype(str)
    fit_structs = graph_structs[graph_structs.metric_key.isin(fit_keys)].drop_duplicates("metric_key")
    if set(fit_structs.metric_key) != fit_keys:
        raise ValueError("Fitting identities missing from frozen graph cache")
    arrays = {name: np.load(V2 / f"v2_train_{name}.npy", mmap_mode="r")
              for name in ("node_x", "edge_index", "edge_attr", "node_ptr", "edge_ptr", "fp512")}
    cache = {"x": arrays["node_x"], "ei": arrays["edge_index"], "ea": arrays["edge_attr"],
             "np": arrays["node_ptr"], "ep": arrays["edge_ptr"], "fp": arrays["fp512"]}

    seed = {}
    for r in fit_structs.itertuples(index=False):
        key, gid = str(r.metric_key), int(r.graph_id)
        if key in reserved:
            continue
        a, b = int(cache["np"][gid]), int(cache["np"][gid + 1])
        mass = float(np.asarray(cache["x"][a:b, -1], np.float64).sum() * 100.0)
        seed[key] = {"key": key, "smiles": str(r.canonical_smiles), "mass": mass,
                     "source": "fit_train", "graph_id": gid}
    coco = pickle.load(open(ROOT / "data/catalogs/coconut-casmi26-candidates/coco_meta.pkl", "rb"))
    coco_mass = np.load(ROOT / "data/catalogs/coconut-casmi26-candidates/coco_mass.npy", mmap_mode="r")
    coconut_added = 0
    for key, smiles, mass in zip(coco["keys"], coco["smiles"], coco_mass):
        key = str(key)
        if not key or key in reserved or key in seed:
            continue
        seed[key] = {"key": key, "smiles": str(smiles), "mass": float(mass),
                     "source": "coconut", "graph_id": None}
        coconut_added += 1
    seed_rows = sorted(seed.values(), key=lambda x: (x["mass"], x["key"]))
    seed_masses = np.asarray([r["mass"] for r in seed_rows], np.float64)
    seed_keys = [r["key"] for r in seed_rows]
    seed_smiles = [r["smiles"] for r in seed_rows]
    key_to_seed = {key: i for i, key in enumerate(seed_keys)}
    print(f"Seed bank fit={len(fit_structs):,}, COCONUT added={coconut_added:,}, allowed={len(seed_rows):,}; rules={len(routes)}", flush=True)

    # Load the exact frozen V3 checkpoint used in V1.
    settings = json.loads((ROOT / "experiments/spectrum_smiles_group_supervision_v3/dataset_settings.json").read_text())
    spec_model = run.load_module("class3_v2_spectrum_model", BASE / "model.py").SpectrumStructureModel
    dual_model = run.load_module("class3_v2_dual_model", V3 / "model.py").DualEncoderV3
    model = dual_model(spec_model(len(settings["adduct_vocabulary"]) + 1,
                                  len(settings["instrument_vocabulary"]) + 1,
                                  ring_classes=16)).cuda().eval()
    state = torch.load(V3 / "selected.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])

    # Reuse saved V1 query embeddings; same checkpoint SHA, no query reprocessing.
    old_metrics = pd.read_parquet(C1 / "per_molecule_results.parquet")
    old_checkpoint_dir = C1 / "molecule_checkpoints"
    query_data = {}
    for _, row in old_metrics[old_metrics.cohort.isin(COHORTS)].iterrows():
        cohort, key = str(row.cohort), str(row.metric_key)
        path = old_checkpoint_dir / (hashlib.sha1((cohort + "|" + key).encode()).hexdigest() + ".pkl")
        with open(path, "rb") as f:
            query_data[(cohort, key)] = pickle.load(f)

    # Checkpoints are specific to V2 settings and seed hash, so partial runs resume safely.
    checkpoint_dir = HERE / "molecule_checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    manifest = {"train_sha256": sha(DATA), "v3_checkpoint_sha256": sha(V3 / "selected.pt"),
                "reserved_sha256": sha(RESERVED_PATH), "seed_count": len(seed_rows),
                "routes": routes, "top_m": TOP_M, "per_shift_quota": PER_SHIFT_QUOTA,
                "seed_ppm": SEED_PPM, "product_ppm": PRODUCT_PPM}
    manifest_path = checkpoint_dir / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("V2 checkpoint manifest differs; refusing unsafe resume")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    seed_z = {}
    seed_graph = {}
    mutation_cache = {}
    product_key_cache = {}
    seed_mol_cache = {}
    v2_outputs = {}

    def get_graph(idx):
        key = seed_keys[idx]
        if key in seed_graph:
            return seed_graph[key]
        rec = seed[key]
        if rec["graph_id"] is not None:
            seed_graph[key] = ("cached", int(rec["graph_id"]))
        else:
            mol = Chem.MolFromSmiles(rec["smiles"])
            if mol is None:
                seed_graph[key] = None
            else:
                seed_graph[key] = ("inline", run.featurize_mol(mol))
        return seed_graph[key]

    def embed_seed_indices(indices):
        todo = [i for i in sorted(set(indices)) if seed_keys[i] not in seed_z]
        for start in range(0, len(todo), 512):
            group = todo[start:start + 512]
            cached, inline = [], []
            for idx in group:
                graph = get_graph(idx)
                if graph is None:
                    continue
                if graph[0] == "cached":
                    cached.append((idx, graph[1]))
                else:
                    inline.append((idx, graph[1]))
            if cached:
                gids = np.asarray([g for _, g in cached], np.int64)
                batch = run.batch_cached_graph(gids, cache, "cuda")
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                    z = model.structure(*batch).float().cpu().numpy()
                for (idx, _), emb in zip(cached, z):
                    seed_z[seed_keys[idx]] = emb
            for pos in range(0, len(inline), 128):
                chunk = inline[pos:pos + 128]
                batch = run.collate_graphs([g for _, g in chunk], "cuda")
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                    z = model.structure(*batch).float().cpu().numpy()
                for (idx, _), emb in zip(chunk, z):
                    seed_z[seed_keys[idx]] = emb

    def make_route_products(seed_idx, route):
        ck = (seed_keys[seed_idx], route["name"])
        if ck in mutation_cache:
            return mutation_cache[ck]
        if seed_keys[seed_idx] not in seed_mol_cache:
            seed_mol_cache[seed_keys[seed_idx]] = Chem.MolFromSmiles(seed_smiles[seed_idx])
        mol = seed_mol_cache[seed_keys[seed_idx]]
        if mol is None:
            mutation_cache[ck] = []
            return []
        out = []
        seen_raw = set()
        if route["steps"] == 1:
            products = mutator.apply_shift_operation(mol, route["ops"][0])
            for product in products:
                mass = float(Descriptors.ExactMolWt(product))
                raw = Chem.MolToSmiles(product, canonical=True)
                if raw in seen_raw:
                    continue
                seen_raw.add(raw)
                out.append((raw, mass))
        else:
            first, second = route["ops"]
            first_delta = next(r["delta"] for r in routes if r["steps"] == 1 and r["ops"] == [first])
            expected_mid = seed[seed_keys[seed_idx]]["mass"] + first_delta
            mid_tol = max(abs(expected_mid), 1.0) * PRODUCT_PPM * 1e-6
            mids = {}
            for mid in mutator.apply_shift_operation(mol, first):
                mid_mass = float(Descriptors.ExactMolWt(mid))
                if abs(mid_mass - expected_mid) > mid_tol:
                    continue
                mid_raw = Chem.MolToSmiles(mid, canonical=True)
                mids.setdefault(mid_raw, mid)
            for mid_raw, mid in mids.items():
                for product in mutator.apply_shift_operation(mid, second):
                    mass = float(Descriptors.ExactMolWt(product))
                    raw = Chem.MolToSmiles(product, canonical=True)
                    if raw in seen_raw:
                        continue
                    seen_raw.add(raw)
                    out.append((raw, mass))
        mutation_cache[ck] = out
        return out

    total_identities = len(old_metrics[old_metrics.cohort.isin(COHORTS)])
    processed = 0
    for cohort in COHORTS:
        keys = old_metrics.loc[old_metrics.cohort == cohort, "metric_key"].astype(str).tolist()
        per_cohort = {}
        for key in keys:
            ckpt = checkpoint_dir / (hashlib.sha1((cohort + "|" + key).encode()).hexdigest() + ".pkl")
            if ckpt.exists():
                with open(ckpt, "rb") as f:
                    d = pickle.load(f)
                per_cohort[key] = d
                processed += 1
                continue
            qdata = query_data[(cohort, key)]
            if not qdata.get("queries"):
                d = {"metric_key": key, "queries": [], "generated": {}, "selected_seed_union": 0}
                per_cohort[key] = d
                with open(ckpt, "wb") as f:
                    pickle.dump(d, f, protocol=pickle.HIGHEST_PROTOCOL)
                processed += 1
                continue

            molecule_candidates = {}
            selected_union = set()
            query_select_counts = []
            for q in qdata["queries"]:
                qmass = float(q["mass"])
                qemb = np.asarray(q["emb"], np.float32)
                match_by_seed = defaultdict(list)
                per_route = []
                for rid, route in enumerate(routes):
                    expected = qmass - route["delta"]
                    if expected <= 50:
                        per_route.append([])
                        continue
                    tol = expected * SEED_PPM * 1e-6
                    lo = int(np.searchsorted(seed_masses, expected - tol, "left"))
                    hi = int(np.searchsorted(seed_masses, expected + tol, "right"))
                    route_hits = []
                    for idx in range(lo, hi):
                        seed_key = seed_keys[idx]
                        if seed_key in reserved or seed_key == key:
                            continue
                        match_by_seed[seed_key].append((idx, rid))
                        route_hits.append(idx)
                    per_route.append(route_hits)
                candidate_indices = sorted({idx for hits in per_route for idx in hits})
                embed_seed_indices(candidate_indices)
                scores_by_route = []
                all_seed_scores = {}
                for hits in per_route:
                    route_scores = []
                    for idx in hits:
                        seed_key = seed_keys[idx]
                        z = seed_z.get(seed_key)
                        if z is None:
                            continue
                        score = all_seed_scores.setdefault(seed_key, float(np.dot(qemb, z)))
                        route_scores.append((score, seed_key, idx))
                    route_scores.sort(key=lambda x: (-x[0], x[1]))
                    scores_by_route.append(route_scores)
                selected_scores = {}
                # One distinct seed per shift route first, in route declaration order.
                for route_scores in scores_by_route:
                    for score, seed_key, idx in route_scores:
                        if seed_key not in selected_scores:
                            selected_scores[seed_key] = score
                            break
                # Fill remaining unique seed slots by the best raw V3 seed cosine.
                global_order = sorted(((score, s) for s, score in all_seed_scores.items()),
                                      key=lambda x: (-x[0], x[1]))
                for score, seed_key in global_order:
                    if len(selected_scores) >= TOP_M:
                        break
                    selected_scores.setdefault(seed_key, score)
                if len(selected_scores) > TOP_M:
                    selected_scores = dict(list(selected_scores.items())[:TOP_M])
                selected_union.update(selected_scores)
                query_select_counts.append(len(selected_scores))

                # Generate every mass-compatible route for the selected seeds.
                for seed_key, seed_cos in selected_scores.items():
                    seed_idx = key_to_seed[seed_key]
                    for idx, rid in match_by_seed.get(seed_key, []):
                        if idx != seed_idx:
                            continue
                        route = routes[rid]
                        target_tol = qmass * PRODUCT_PPM * 1e-6
                        for raw, mass in make_route_products(seed_idx, route):
                            if abs(mass - qmass) > target_tol:
                                continue
                            if raw not in product_key_cache:
                                canonical = mutator.canonicalize_to_ik14(Chem.MolFromSmiles(raw))
                                product_key_cache[raw] = canonical
                            canonical = product_key_cache[raw]
                            if canonical is None:
                                continue
                            cand_key, cand_smi, cand_mass = canonical
                            rec = molecule_candidates.get(cand_key)
                            if rec is None:
                                rec = {"key": cand_key, "smiles": cand_smi, "mass": cand_mass,
                                       "support": {}, "paths": set()}
                                molecule_candidates[cand_key] = rec
                            sup = rec["support"].setdefault(seed_key, {})
                            row_id = int(q["row"])
                            sup[row_id] = float(seed_cos)
                            rec["paths"].add((seed_key, route["name"]))

            # Aggregate distinct supporting seeds and per-seed mean cosine across scans.
            generated = {}
            qembs = [np.asarray(q["emb"], np.float32) for q in qdata["queries"]]
            for cand_key, rec in molecule_candidates.items():
                seed_means = {s: float(np.mean(list(scores.values()))) for s, scores in rec["support"].items()}
                nseed = len(seed_means)
                sum_seed = float(sum(seed_means.values()))
                best_seed = float(max(seed_means.values())) if seed_means else 0.0
                generated[cand_key] = {
                    "key": cand_key, "smiles": rec["smiles"], "mass": float(rec["mass"]),
                    "num_converging_seeds": nseed, "sum_seed_cosine": sum_seed,
                    "best_seed_cosine": best_seed, "converging_seed_keys": sorted(seed_means),
                    "seed_cosine_by_seed": seed_means,
                    "converging_paths": sorted([list(x) for x in rec["paths"]]),
                    "num_converging_paths": len(rec["paths"]),
                }
            d = {"metric_key": key, "queries": qdata["queries"], "generated": generated,
                 "selected_seed_union": len(selected_union), "selected_seeds_per_query": query_select_counts}
            per_cohort[key] = d
            with open(ckpt, "wb") as f:
                pickle.dump(d, f, protocol=pickle.HIGHEST_PROTOCOL)
            processed += 1
            if processed % 10 == 0 or processed == total_identities:
                print(f"Generated {processed}/{total_identities} identities; cached seeds={len(seed_z):,}; raw mutation routes={len(mutation_cache):,}; canonical products={len(product_key_cache):,}", flush=True)
        v2_outputs[cohort] = per_cohort

    print("Encoding and ranking unique V2 products", flush=True)
    all_smiles = {k: c["smiles"] for cohort in v2_outputs.values() for d in cohort.values()
                  for k, c in d.get("generated", {}).items()}
    candidate_z = {}
    ckeys = list(all_smiles)
    for start in range(0, len(ckeys), 128):
        keys_batch, graphs = [], []
        for ck in ckeys[start:start + 128]:
            mol = Chem.MolFromSmiles(all_smiles[ck])
            if mol is None:
                continue
            try:
                graphs.append(run.featurize_mol(mol))
                keys_batch.append(ck)
            except Exception:
                continue
        if not graphs:
            continue
        batch = run.collate_graphs(graphs, "cuda")
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            z = model.structure(*batch).float().cpu().numpy()
        candidate_z.update({k: e for k, e in zip(keys_batch, z)})
        if (start + 128) % 12800 == 0:
            print(f"Encoded products {min(start + 128, len(ckeys)):,}/{len(ckeys):,}", flush=True)

    metric_rows, prediction_rows, molecule_rows = [], [], []
    for cohort, per_cohort in v2_outputs.items():
        truth_ranks = []
        for key, d in per_cohort.items():
            if not d.get("queries"):
                truth_ranks.append(None)
                molecule_rows.append({"cohort": cohort, "metric_key": key, "query_spectra": 0,
                                      "generated_candidates": 0, "selected_seed_union": 0,
                                      "truth_generated": False, "truth_rank": None,
                                      "truth_num_converging_seeds": 0, "truth_sum_seed_cosine": 0.0})
                continue
            qembs = [np.asarray(q["emb"], np.float32) for q in d["queries"]]
            ranked = []
            for cand_key, cand in d["generated"].items():
                emb = candidate_z.get(cand_key)
                if emb is None:
                    continue
                target_cos = float(np.mean([np.dot(q, emb) for q in qembs]))
                best_seed = float(cand["best_seed_cosine"])
                count = int(cand["num_converging_seeds"])
                score = target_cos + 0.30 * best_seed + 0.05 * math.log1p(count)
                ranked.append((score, cand_key, target_cos, cand))
            ranked.sort(key=lambda x: (-x[0], x[1]))
            truth_rec = d["generated"].get(key)
            rank = next((i + 1 for i, r in enumerate(ranked) if r[1] == key), None)
            truth_ranks.append(rank)
            molecule_rows.append({"cohort": cohort, "metric_key": key, "query_spectra": len(d["queries"]),
                                  "generated_candidates": len(d["generated"]),
                                  "selected_seed_union": d["selected_seed_union"],
                                  "truth_generated": truth_rec is not None, "truth_rank": rank,
                                  "truth_num_converging_seeds": truth_rec["num_converging_seeds"] if truth_rec else 0,
                                  "truth_sum_seed_cosine": truth_rec["sum_seed_cosine"] if truth_rec else 0.0,
                                  "truth_num_converging_paths": truth_rec["num_converging_paths"] if truth_rec else 0})
            for out_rank, (score, cand_key, target_cos, cand) in enumerate(ranked[:25], 1):
                prediction_rows.append({"cohort": cohort, "metric_key": key, "rank": out_rank,
                                        "candidate_metric_key": cand_key, "smiles": cand["smiles"],
                                        "v3_v2_score": score, "target_cosine_mean": target_cos,
                                        "best_seed_cosine": cand["best_seed_cosine"],
                                        "num_converging_seeds": cand["num_converging_seeds"],
                                        "sum_seed_cosine": cand["sum_seed_cosine"],
                                        "num_converging_paths": cand["num_converging_paths"],
                                        "converging_seed_keys": cand["converging_seed_keys"],
                                        "converging_paths": cand["converging_paths"],
                                        "is_truth": cand_key == key})
        n = len(per_cohort)
        rr = [1.0 / r if r is not None and r <= 25 else 0.0 for r in truth_ranks]
        metric_rows.append({"cohort": cohort, "structures": n,
                            "queryable_structures": sum(bool(d.get("queries")) for d in per_cohort.values()),
                            "truth_generated": sum(r is not None for r in truth_ranks),
                            "rank1": sum(r == 1 for r in truth_ranks),
                            "top5": sum(r is not None and r <= 5 for r in truth_ranks),
                            "top25": sum(r is not None and r <= 25 for r in truth_ranks),
                            "mrr25": float(np.mean(rr)) if rr else 0.0,
                            "mean_generated_candidates": float(np.mean([len(d.get("generated", {})) for d in per_cohort.values()]))})

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(HERE / "cohort_metrics_v2.csv", index=False)
    pd.DataFrame(molecule_rows).to_parquet(HERE / "per_molecule_v2.parquet", index=False, compression="zstd")
    pd.DataFrame(prediction_rows).to_parquet(HERE / "ranked_predictions_top25_v2.parquet", index=False, compression="zstd")
    report = {
        "experiment": "class3_analog_enum_v2",
        "inference_only": True,
        "training_performed": False,
        "visible_test_used": False,
        "v3_checkpoint_sha256": sha(V3 / "selected.pt"),
        "train_sha256": sha(DATA),
        "reserved_key_sha256": sha(RESERVED_PATH),
        "fit_structure_count": len(fit_keys),
        "reserved_keys_forbidden_as_seeds": len(reserved),
        "seed_pool": {"fit_train": len(fit_structs), "coconut_added": coconut_added, "allowed_unique": len(seed_rows)},
        "cohort_identity_counts": {name: len(per_cohort) for name, per_cohort in v2_outputs.items()},
        "base_rule_count": 24,
        "two_step_rule_count": 10,
        "routes_total": len(routes),
        "two_step_rules": [{"name": r["name"], "delta_mass_da": r["delta"], "ops": list(r["ops"])} for r in routes if r["steps"] == 2],
        "seed_shift_window_ppm": SEED_PPM,
        "product_mass_window_ppm": PRODUCT_PPM,
        "top_unique_seeds_per_spectrum": TOP_M,
        "per_shift_quota_unique_seed": PER_SHIFT_QUOTA,
        "convergence_definition": "unique seed InChIKey14 with at least one canonicalized route to a candidate across any query spectrum; repeated routes from the same seed count once",
        "sum_seed_cosine_definition": "sum of each distinct supporting seed's mean V3 cosine across query spectra in which it generated the candidate",
        "candidate_score": "mean target V3 cosine + 0.30 * best distinct-seed mean cosine + 0.05 * log(1 + num_converging_seeds)",
        "oracle_run": False,
        "cohorts": metric_rows,
        "runtime_seconds": time.monotonic() - started,
        "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(),
        "gpu": torch.cuda.get_device_name(0),
        "notes": [
            "The exhaustive structural oracle is skipped. Truth coverage is measured only for candidates generated from the shift-aware top-60 retrieved seeds.",
            "Seed quotas reserve up to one distinct seed for each of the 34 shift routes, then fill remaining unique slots by global V3 seed cosine.",
            "2-step transformations are applied sequentially in the declared order; intermediate and final exact masses are checked before tautomer canonicalization.",
            "Candidates are deduplicated by official tautomer-normalized InChIKey14. Raw canonical-SMILES and official-key results are cached.",
            "Class 3 V1 and NP cohorts were previously inspected; all metrics are development results, not untouched validation.",
        ],
    }
    (HERE / "benchmark_results_v2.json").write_text(json.dumps(report, indent=2) + "\n")
    print(metrics.to_string(index=False), flush=True)
    print(json.dumps({"runtime_seconds": report["runtime_seconds"],
                      "candidate_count": len(candidate_z),
                      "peak_gpu_memory_bytes": report["peak_gpu_memory_bytes"],
                      "report": str(HERE / "benchmark_results_v2.json")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
