"""Offline Kaggle inference for the three-stage CASMI26 portfolio.

No answer labels or visible-test-derived validation decisions are used here.
The script reads competition train/test parquet plus the attached immutable
asset dataset and writes /kaggle/working/submission.csv.
"""
from __future__ import annotations

import bisect
import copy
import hashlib
import importlib.util
import json
import math
import os
import pickle
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem import rdMolDescriptors

PPM_C1 = 10.0
PPM_C2 = 10.0
PPM_SEED = 15.0
PPM_PRODUCT = 10.0
C1_TOL = 0.05
C1_GATE = 0.85
C1_MAX = 2
C2_PRIOR = 0.08
C2_SLOTS = 20
C3_SLOTS = 5
MAX_PEAKS = 128
LOG4 = math.log(4.0)

ELECTRON_MASS = 0.000548579909065
PT = Chem.GetPeriodicTable()
FORMULA_RE = re.compile(r"([A-Z][a-z]?)(\d*)")
ADDUCT_RE = re.compile(r"^\[(\d*)M((?:[+-][A-Za-z0-9]+)*)\](\d*)([+-])$")
TERM_RE = re.compile(r"([+-])([^+-]+)")


def find_asset_root() -> Path:
    roots = [Path("/kaggle/input")]
    for root in roots:
        for hit in root.rglob("pc_mass.npy"):
            if hit.parent.name == "pubchem_tier":
                return hit.parents[2]
    raise FileNotFoundError("Attached CASMI inference assets not found under /kaggle/input")


def amp_context(device):
    # T4 is compute capability 7.5 and needs FP16 autocast; newer devices can
    # run BF16 natively.
    major, _ = torch.cuda.get_device_capability(torch.device(device))
    dtype = torch.bfloat16 if major >= 8 else torch.float16
    return torch.autocast("cuda", dtype=dtype, enabled=True)


def find_competition_file(name: str) -> Path:
    root = Path("/kaggle/input")
    found = list(root.rglob(name))
    if not found:
        raise FileNotFoundError(f"{name} not found under /kaggle/input")
    # Competition data folder is expected to contain both train and test.
    for p in found:
        if (p.parent / "train.parquet").exists() and (p.parent / "test.parquet").exists():
            return p
    return found[0]


def formula_mass(formula: str) -> float | None:
    matches = list(FORMULA_RE.finditer(formula))
    if not matches or "".join(x.group(0) for x in matches) != formula:
        return None
    mass = 0.0
    for m in matches:
        z = PT.GetAtomicNumber(m.group(1))
        if not z:
            return None
        mass += int(m.group(2) or 1) * PT.GetMostCommonIsotopeMass(z)
    return mass


def neutral_mass(precursor_mz: float | None, adduct: str | None) -> float | None:
    if precursor_mz is None or not np.isfinite(precursor_mz) or precursor_mz <= 0 or not adduct:
        return None
    m = ADDUCT_RE.match(str(adduct))
    if m is None:
        return None
    n_m = int(m.group(1) or 1)
    zmag = int(m.group(3) or 1)
    z = zmag if m.group(4) == "+" else -zmag
    delta = 0.0
    for sign, term in TERM_RE.findall(m.group(2)):
        mm = re.match(r"^(\d+)([A-Za-z].*)$", term)
        mult, f = (int(mm.group(1)), mm.group(2)) if mm else (1, term)
        fm = formula_mass(f)
        if fm is None:
            return None
        delta += (1 if sign == "+" else -1) * mult * fm
    value = (float(precursor_mz) * zmag - delta + z * ELECTRON_MASS) / n_m
    return value if value > 0 and np.isfinite(value) else None


def clean_spectrum(mzs, intensities, precursor_mz, minimum_intensity=0.005, max_peaks=256):
    mz = np.asarray(mzs, np.float64)
    it = np.asarray(intensities, np.float64)
    n = min(len(mz), len(it))
    mz, it = mz[:n], it[:n]
    good = (np.isfinite(mz) & np.isfinite(it) & (mz > 0) & (it >= minimum_intensity)
            & (mz <= float(precursor_mz) + 2.0))
    mz, it = mz[good], it[good]
    if len(mz) > max_peaks:
        take = np.argpartition(it, -max_peaks)[-max_peaks:]
        mz, it = mz[take], it[take]
    order = np.argsort(mz, kind="stable")
    mz, it = mz[order], np.sqrt(it[order])
    norm = float(np.linalg.norm(it))
    if norm:
        it /= norm
    return mz, it


def match_peak_indices(qm, rm, qw, rw, tol):
    if not len(qm) or not len(rm):
        return np.empty(0, np.int64), np.empty(0, np.int64)
    right = np.searchsorted(rm, qm)
    left = np.clip(right - 1, 0, len(rm) - 1)
    right = np.clip(right, 0, len(rm) - 1)
    selected = np.where(np.abs(rm[right] - qm) < np.abs(rm[left] - qm), right, left)
    valid = np.abs(rm[selected] - qm) <= tol
    qi, ri = np.flatnonzero(valid), selected[valid]
    if len(qi):
        starts = np.r_[0, np.flatnonzero(np.diff(ri)) + 1]
        if len(starts) != len(ri):
            products = qw[qi] * rw[ri]
            ends = np.r_[starts[1:], len(ri)]
            take = [a + int(np.argmax(products[a:b])) for a, b in zip(starts, ends)]
            qi, ri = qi[take], ri[take]
    return qi, ri


def entropy_similarity(q, r, tol=C1_TOL):
    qm, qw = q
    rm, rw = r
    qi, ri = match_peak_indices(qm, rm, qw, rw, tol)
    if not len(qi):
        return 0.0
    qp, rp = qw * qw, rw * rw
    qp /= max(float(qp.sum()), 1e-30)
    rp /= max(float(rp.sum()), 1e-30)
    hq = float(-np.sum(qp * np.log(np.maximum(qp, 1e-30))))
    hr = float(-np.sum(rp * np.log(np.maximum(rp, 1e-30))))
    wq = 1.0 if hq >= 3.0 else 0.25 + 0.25 * hq
    wr = 1.0 if hr >= 3.0 else 0.25 + 0.25 * hr
    qp = qp ** wq; qp /= max(float(qp.sum()), 1e-30)
    rp = rp ** wr; rp /= max(float(rp.sum()), 1e-30)
    a, b = qp[qi], rp[ri]
    both = a + b
    return float(np.clip(np.sum(both * np.log(np.maximum(both, 1e-30))
                               - a * np.log(np.maximum(a, 1e-30))
                               - b * np.log(np.maximum(b, 1e-30))) / LOG4, 0.0, 1.0))


def make_query_input(row, adduct_vocab, instrument_vocab):
    precursor = float(row["precursor_mz"])
    mass = neutral_mass(precursor, row.get("adduct"))
    if mass is None:
        mass = precursor
    mz = np.asarray(row.get("ms2_mzs") or [], np.float64)
    intensity = np.asarray(row.get("ms2_normalized_intensities") or [], np.float64)
    # Model preprocessing: finite positive peaks, intensity >= .005, remove
    # precursor-region ions above +2 Da, keep strongest 128, sort by m/z,
    # then L1-normalize the retained measured intensities.
    n = min(len(mz), len(intensity)); mz, intensity = mz[:n], intensity[:n]
    good = np.isfinite(mz) & np.isfinite(intensity) & (mz > 0) & (intensity >= 0.005) & (mz <= precursor + 2.0)
    mz, intensity = mz[good], intensity[good]
    if len(mz) > MAX_PEAKS:
        idx = np.argpartition(intensity, -MAX_PEAKS)[-MAX_PEAKS:]
        mz, intensity = mz[idx], intensity[idx]
    order = np.argsort(mz, kind="stable"); mz, intensity = mz[order], intensity[order]
    total = float(intensity.sum())
    if total > 0:
        intensity = intensity / total
    peak_raw = np.zeros((MAX_PEAKS, 2), np.float32)
    count = min(len(mz), MAX_PEAKS)
    if count:
        peak_raw[:count, 0] = mz[:count]
        peak_raw[:count, 1] = intensity[:count]
    mask = np.arange(MAX_PEAKS) >= count
    p = precursor
    peak_x = np.stack((np.clip(peak_raw[:, 0] / 500, 0, 4),
                       np.log1p(peak_raw[:, 0]) / 7,
                       np.clip(peak_raw[:, 0] / max(p, 1), 0, 4),
                       np.clip((p - peak_raw[:, 0]) / 500, -1, 4),
                       peak_raw[:, 1], np.log1p(peak_raw[:, 1] * 100) / 5,
                       peak_raw[:, 0]), axis=-1).astype(np.float32)
    peak_x[mask] = 0
    energies = row.get("collision_energy_ev") or []
    en = np.asarray(energies, np.float64)
    en = en[np.isfinite(en)]
    en_known = float(len(en) > 0)
    mean_en = float(en.mean()) if len(en) else 0.0
    mode = str(row.get("ionization_mode") or "").lower()
    polarity = -1.0 if mode.startswith("neg") or str(row.get("adduct", "")).endswith("-") else 1.0
    meta = np.asarray([mass / 500, precursor / 500, mean_en / 50, en_known, polarity], np.float32)
    adduct = adduct_vocab.get(str(row.get("adduct") or ""), 0)
    instrument = instrument_vocab.get(str(row.get("instrument_type") or ""), 0)
    return {"row": row, "mass": float(mass), "mode": "negative" if polarity < 0 else "positive",
            "mz_raw": mz.astype(np.float32), "int_raw": intensity.astype(np.float32),
            "peak_x": peak_x, "mask": mask, "meta": meta, "adduct_id": int(adduct),
            "instrument_id": int(instrument)}


def load_models(asset_root):
    root = asset_root
    sys.path.insert(0, str(root))
    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec); sys.modules[name] = mod; spec.loader.exec_module(mod)
        return mod
    settings = json.loads((root / "experiments/spectrum_smiles_group_supervision_v3/dataset_settings.json").read_text())
    spec_model = load("submission_spectrum_model", root / "experiments/class2_spectrum_structure_multitask_v1/model.py").SpectrumStructureModel
    dual = load("submission_dual_v3", root / "experiments/class2_dual_encoder_pubchem_v3/model.py").DualEncoderV3
    model = dual(spec_model(len(settings["adduct_vocabulary"]) + 1,
                            len(settings["instrument_vocabulary"]) + 1,
                            ring_classes=16)).eval()
    state = torch.load(root / "experiments/class2_dual_encoder_pubchem_v3/selected.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"], strict=True)
    model = model.cuda(0).eval()
    model_aux = copy.deepcopy(model).cuda(1).eval() if torch.cuda.device_count() > 1 else model
    return model, model_aux, settings


def embed_queries(model, tasks, settings, device="cuda:0"):
    av, iv = settings["adduct_vocabulary"], settings["instrument_vocabulary"]
    vectors = []
    with torch.inference_mode():
        for start in range(0, len(tasks), 64):
            batch = tasks[start:start + 64]
            px = torch.as_tensor(np.stack([x["peak_x"] for x in batch]), device=device)
            mask = torch.as_tensor(np.stack([x["mask"] for x in batch]), device=device)
            meta = torch.as_tensor(np.stack([x["meta"] for x in batch]), device=device)
            adduct = torch.as_tensor([x["adduct_id"] for x in batch], dtype=torch.long, device=device)
            instr = torch.as_tensor([x["instrument_id"] for x in batch], dtype=torch.long, device=device)
            with amp_context(device):
                z, _, _ = model.encode_spectrum_v3((px, mask, meta, adduct, instr))
            vectors.extend(z.float().cpu().numpy())
    return np.asarray(vectors, np.float32)


def graph_batch(graphs, device):
    xs, es, eas, ng = [], [], [], []
    off = 0
    for i, (x, e, ea, fp) in enumerate(graphs):
        x = np.asarray(x, np.float32); e = np.asarray(e, np.int64); ea = np.asarray(ea, np.float32)
        xs.append(x)
        if e.size: es.append(e + off)
        eas.append(ea); ng.append(np.full(len(x), i, np.int64)); off += len(x)
    x = np.concatenate(xs); e = np.concatenate(es, axis=1) if es else np.empty((2, 0), np.int64)
    ea = np.concatenate(eas); node_graph = np.concatenate(ng)
    fp = np.stack([np.asarray(g[3], np.float32) for g in graphs])
    return tuple(torch.as_tensor(a, device=device) for a in (fp, x, e, ea, node_graph)) + (len(graphs),)


def encode_smiles(model, keys, smiles, graph_features, device="cuda:0", batch_size=128):
    out = {}
    with torch.inference_mode():
        for start in range(0, len(keys), batch_size):
            gs, kept = [], []
            for k, smi in zip(keys[start:start + batch_size], smiles[start:start + batch_size]):
                mol = Chem.MolFromSmiles(smi)
                if mol is None:
                    continue
                try:
                    gs.append(graph_features.featurize_mol(mol)); kept.append(k)
                except Exception:
                    continue
            if not gs:
                continue
            batch = graph_batch(gs, device)
            with amp_context(device):
                z = model.structure(*batch)
            for k, v in zip(kept, z.float().cpu().numpy()):
                out[k] = v
            if start and start % 200_000 == 0:
                print(f"Encoded molecule graphs: {min(start + batch_size, len(keys)):,}/{len(keys):,}", flush=True)
    return out


def catalog_data(asset_root):
    base = asset_root / "index"
    coco = pickle.load(open(base / "coconut/coco_meta.pkl", "rb"))
    lite = pickle.load(open(base / "pubchemlite/pubchemlite_meta.pkl", "rb"))
    bio = pickle.load(open(base / "chebi_lmsd/bio_meta.pkl", "rb"))
    prior = set(map(str, coco["keys"])) | set(map(str, lite["keys"])) | set(map(str, bio["keys"]))
    return coco, prior


def prepare_class2_candidates(asset_root, task_groups):
    """Read full neutral-mass windows from mmap arrays, return distinct-key pools."""
    base = asset_root / "index"
    mass = np.load(base / "pubchem_tier/pc_mass.npy", mmap_mode="r")
    off = np.load(base / "pubchem_tier/pc_off.npy", mmap_mode="r")
    smi_bytes = np.load(base / "pubchem_tier/pc_smiles.npy", mmap_mode="r")
    coco, prior_keys = catalog_data(asset_root)
    coco_mass = np.load(base / "coconut/coco_mass.npy", mmap_mode="r")
    per_mol = {}
    key_smiles = {}
    all_rows = []
    windows = {}
    for mid, tasks in task_groups.items():
        target = float(np.median([q["mass"] for q in tasks]))
        tol = target * PPM_C2 * 1e-6
        lo, hi = int(np.searchsorted(mass, target - tol, "left")), int(np.searchsorted(mass, target + tol, "right"))
        windows[mid] = (target, lo, hi)
        all_rows.append(np.arange(lo, hi, dtype=np.int64))
    raw_rows = np.unique(np.concatenate(all_rows)) if all_rows else np.empty(0, np.int64)
    print(f"PubChem mass-window raw rows: {len(raw_rows):,}", flush=True)
    # Use bounded batches to control RAM and decode/standardize structures once.
    sys.path.insert(0, str(asset_root / "experiments/class2_dual_encoder_pubchem_v1"))
    sys.path.insert(0, str(asset_root / "experiments/class2_dual_encoder_pubchem_v2"))
    import graph_features_v2 as gf
    row_key = {}
    for start in range(0, len(raw_rows), 20_000):
        chunk = raw_rows[start:start + 20_000]
        for rowid in chunk:
            try:
                smi = bytes(smi_bytes[int(off[rowid]):int(off[rowid + 1])]).decode("ascii")
                mol, key = gf.canonicalize_smiles(smi)
                if mol is not None and key:
                    key_smiles.setdefault(key, Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False))
                    row_key[int(rowid)] = key
            except Exception:
                continue
        if start and start % 500_000 == 0:
            print(f"Canonicalized PubChem rows: {min(start + len(chunk), len(raw_rows)):,}/{len(raw_rows):,}; keys={len(key_smiles):,}", flush=True)
    coco_keys = np.asarray(coco["keys"]).astype(str)
    coco_smiles = np.asarray(coco["smiles"]).astype(str)
    for key, smi in zip(coco_keys, coco_smiles):
        if key:
            key_smiles.setdefault(key, smi)
    # Assign mass-window candidates to each molecule. Multiple PubChem rows may
    # canonicalize to one tautomer-normalized connectivity key.
    per_mol = {mid: set() for mid in task_groups}
    for mid, (_, lo, hi) in windows.items():
        a = np.searchsorted(raw_rows, lo, "left"); b = np.searchsorted(raw_rows, hi, "left")
        per_mol[mid].update(row_key[int(r)] for r in raw_rows[a:b] if int(r) in row_key)
        target = windows[mid][0]; tol = target * PPM_C2 * 1e-6
        cl = int(np.searchsorted(coco_mass, target - tol, "left")); ch = int(np.searchsorted(coco_mass, target + tol, "right"))
        per_mol[mid].update(str(k) for k in coco_keys[cl:ch] if str(k))
    print(f"Distinct full-pool candidates: {sum(map(len, per_mol.values())):,}; unique keys={len(key_smiles):,}", flush=True)
    return per_mol, key_smiles, prior_keys


def run_class1(train_path, task_groups, forbidden_reference_rows=None):
    """Run the frozen cosine-candidate / weighted-entropy Class 1 policy.

    For each query spectrum, select the best cosine reference per official
    structure key, keep the cosine top 50, then score those selected references
    with weighted spectral entropy. Molecule-level entropy scores are averaged
    over its query spectra (missing support contributes zero).
    """
    # Query mass arrays sorted by ionization mode for fast reference lookup.
    flat = [(mid, qi, q) for mid, qs in task_groups.items() for qi, q in enumerate(qs)]
    by_mode = {}
    for mode in ("positive", "negative"):
        sub = [(mid, qi, q) for mid, qi, q in flat if q["mode"] == mode and q["mass"] > 0]
        sub.sort(key=lambda x: x[2]["mass"])
        by_mode[mode] = (np.asarray([x[2]["mass"] for x in sub], np.float64), sub)
    forbidden_reference_rows = set(forbidden_reference_rows or ())
    best_cosine = defaultdict(dict)
    query_specs = {(mid, qi): clean_spectrum(
        q["row"].get("ms2_mzs") or [], q["row"].get("ms2_normalized_intensities") or [],
        q["row"].get("precursor_mz")) for mid, qi, q in flat}
    pf = pq.ParquetFile(train_path)
    cols = ["inchikey14", "normalized_smiles", "ionization_mode", "adduct", "precursor_mz",
            "ms2_mzs", "ms2_normalized_intensities", "num_peaks", "ingest_lib"]
    absolute = 0
    affine_cache = {}
    for batch in pf.iter_batches(batch_size=4096, columns=cols):
        scalar_names = ["inchikey14", "normalized_smiles", "ionization_mode", "adduct", "precursor_mz", "num_peaks", "ingest_lib"]
        vals = {n: batch.column(batch.schema.get_field_index(n)).to_pylist() for n in scalar_names}
        mz_list = batch.column(batch.schema.get_field_index("ms2_mzs"))
        it_list = batch.column(batch.schema.get_field_index("ms2_normalized_intensities"))
        mz_offsets, it_offsets = mz_list.offsets.to_numpy(), it_list.offsets.to_numpy()
        mz_flat, it_flat = mz_list.values.to_numpy(), it_list.values.to_numpy()
        for j in range(batch.num_rows):
            mode = str(vals["ionization_mode"][j] or "").lower()
            if mode not in by_mode:
                continue
            precursor = vals["precursor_mz"][j]; adduct = vals["adduct"][j]
            if precursor is None or not adduct:
                continue
            if adduct not in affine_cache:
                u = neutral_mass(10000.0, adduct); v = neutral_mass(10001.0, adduct)
                affine_cache[adduct] = (v-u, u-10000*(v-u)) if u is not None and v is not None else None
            affine = affine_cache[adduct]
            if affine is None:
                continue
            rmass = float(precursor) * affine[0] + affine[1]
            masses, sub = by_mode[mode]
            tol = rmass * PPM_C1 * 1e-6
            lo = int(np.searchsorted(masses, rmass - tol, "left")); hi = int(np.searchsorted(masses, rmass + tol, "right"))
            if hi <= lo:
                continue
            if vals["num_peaks"][j] is not None and vals["num_peaks"][j] < 3:
                continue
            library = str(vals["ingest_lib"][j] or "").lower()
            if library.startswith("enveda"):
                continue
            ref = clean_spectrum(mz_flat[mz_offsets[j]:mz_offsets[j + 1]],
                                 it_flat[it_offsets[j]:it_offsets[j + 1]], precursor)
            if len(ref[0]) < 3:
                continue
            key = str(vals["inchikey14"][j] or "")
            smi = str(vals["normalized_smiles"][j] or "")
            if not key or not smi:
                continue
            ref_row = absolute + j
            if ref_row in forbidden_reference_rows:
                continue
            for mid, qi, q in sub[lo:hi]:
                if abs(rmass - q["mass"]) > q["mass"] * PPM_C1 * 1e-6:
                    continue
                qspec = query_specs[(mid, qi)]
                score = cosine_similarity(qspec, ref, C1_TOL)
                prior = best_cosine[(mid, qi)].get(key)
                if prior is None or score > prior[0]:
                    best_cosine[(mid, qi)][key] = (score, ref_row, smi, float(precursor))
        absolute += batch.num_rows
        if absolute and absolute % 524_288 < batch.num_rows:
            print(f"Class 1 reference scan: {absolute:,}/{pf.metadata.num_rows:,}", flush=True)
    # Only retrieve spectra selected as the cosine-best reference for one of
    # the per-query top-50 structures. This second streaming pass keeps RAM
    # bounded even when the train library contains millions of peaks.
    ref_uses = defaultdict(list)
    per_query = {}
    for mid, qs in task_groups.items():
        for qi, _ in enumerate(qs):
            ordered = sorted(best_cosine[(mid, qi)].items(), key=lambda kv: (-kv[1][0], kv[0]))[:50]
            per_query[(mid, qi)] = ordered
            for key, (cosine, row_idx, smi, precursor) in ordered:
                ref_uses[row_idx].append((mid, qi, key, smi, precursor))
    entropy_by_query = defaultdict(dict)
    if ref_uses:
        pf2 = pq.ParquetFile(train_path)
        absolute = 0
        for batch in pf2.iter_batches(batch_size=4096, columns=["ms2_mzs", "ms2_normalized_intensities"]):
            mz_list, it_list = batch.column(0), batch.column(1)
            mz_offsets, it_offsets = mz_list.offsets.to_numpy(), it_list.offsets.to_numpy()
            mz_flat, it_flat = mz_list.values.to_numpy(), it_list.values.to_numpy()
            for j in range(batch.num_rows):
                uses = ref_uses.get(absolute + j)
                if not uses:
                    continue
                precursor = uses[0][4]
                ref = clean_spectrum(mz_flat[mz_offsets[j]:mz_offsets[j + 1]],
                                     it_flat[it_offsets[j]:it_offsets[j + 1]], precursor)
                for mid, qi, key, smi, _ in uses:
                    score = entropy_similarity(query_specs[(mid, qi)], ref, C1_TOL)
                    entropy_by_query[(mid, qi)][key] = (score, smi)
            absolute += batch.num_rows
    output = {}
    for mid, qs in task_groups.items():
        totals = defaultdict(float)
        for qi, _ in enumerate(qs):
            for key, (score, smi) in entropy_by_query[(mid, qi)].items():
                totals[key] += score
        ranked = sorted(((score / max(len(qs), 1), key) for key, score in totals.items()),
                        key=lambda x: (-x[0], x[1]))
        fired = bool(ranked and ranked[0][0] >= C1_GATE)
        output[mid] = {"fired": fired,
                       "top": [(key, entropy_by_query_for_key(entropy_by_query, mid, key, len(qs)), score)
                               for score, key in ranked[:C1_MAX]] if fired else [],
                       "best_score": ranked[0][0] if ranked else 0.0}
    return output


def entropy_by_query_for_key(scores, mid, key, query_count):
    """Return the best available representative SMILES for a ranked key."""
    for qi in range(query_count):
        item = scores.get((mid, qi), {}).get(key)
        if item is not None:
            return item[1]
    return ""


def cosine_similarity(q, r, tol=C1_TOL):
    qm, qw = q
    rm, rw = r
    qi, ri = match_peak_indices(qm, rm, qw, rw, tol)
    return float(min(1.0, np.sum(qw[qi] * rw[ri]))) if len(qi) else 0.0


def build_routes(mutator):
    base = list(mutator.BIOCHEMICAL_SHIFTS)
    combos = [("+2O", "add_O", "add_O"), ("+2CH2", "add_CH2", "add_CH2"),
              ("+O+CH2", "add_O", "add_CH2"), ("-2O", "del_O", "del_O"),
              ("-2CH2", "del_CH2", "del_CH2"), ("-O-CH2", "del_O", "del_CH2"),
              ("+CH2-O", "add_CH2", "del_O"), ("+O-CH2", "add_O", "del_CH2"),
              ("+O+H2", "add_O", "add_H2"), ("+CH2+H2", "add_CH2", "add_H2")]
    by_op = {r.op_type: r for r in base}
    routes = [{"name": r.name, "ops": [r.op_type], "delta": r.delta_mass, "steps": 1} for r in base]
    routes.extend({"name": n, "ops": [a, b], "delta": by_op[a].delta_mass + by_op[b].delta_mass, "steps": 2}
                  for n, a, b in combos)
    return routes


def run_class3(asset_root, task_groups, query_embeddings, model, c2_embeddings, graph_features):
    """V2 shift-aware top-60 seed retrieval and the frozen 34-rule mutator."""
    root = asset_root
    mut_spec = importlib.util.spec_from_file_location(
        "submission_analog_mutator", root / "experiments/class3_analog_enum_v1/analog_mutator.py")
    mutator = importlib.util.module_from_spec(mut_spec); sys.modules[mut_spec.name] = mutator; mut_spec.loader.exec_module(mutator)
    routes = build_routes(mutator)
    seed_df = pd.read_parquet(root / "index/class3_seed_bank.parquet")
    seed_mass = seed_df.neutral_mass_da.to_numpy(np.float64)
    seed_keys = seed_df.metric_key.astype(str).to_numpy()
    seed_smiles = seed_df.smiles.astype(str).to_numpy()
    seed_emb = np.load(root / "index/class3_seed_embeddings.fp16.npy", mmap_mode="r")
    key_to_idx = {k: i for i, k in enumerate(seed_keys)}
    product_cache = {}
    route_product_cache = {}
    outputs = {}
    all_missing_smiles = {}

    def make_products(seed_idx, route):
        tag = (seed_keys[seed_idx], route["name"])
        if tag in route_product_cache:
            return route_product_cache[tag]
        mol = Chem.MolFromSmiles(seed_smiles[seed_idx])
        if mol is None:
            route_product_cache[tag] = []
            return []
        produced, seen = [], set()
        if route["steps"] == 1:
            generated = mutator.apply_shift_operation(mol, route["ops"][0])
        else:
            first, second = route["ops"]
            first_delta = next(r["delta"] for r in routes if r["steps"] == 1 and r["ops"] == [first])
            expected_mid = float(seed_mass[seed_idx]) + first_delta
            mid_tol = max(expected_mid, 1.0) * PPM_PRODUCT * 1e-6
            mids = {}
            for mid in mutator.apply_shift_operation(mol, first):
                if abs(float(Descriptors.ExactMolWt(mid)) - expected_mid) > mid_tol:
                    continue
                mids.setdefault(Chem.MolToSmiles(mid, canonical=True), mid)
            generated = []
            for mid in mids.values():
                generated.extend(mutator.apply_shift_operation(mid, second))
        for product in generated:
            mass = float(Descriptors.ExactMolWt(product))
            raw = Chem.MolToSmiles(product, canonical=True)
            if raw not in seen:
                seen.add(raw); produced.append((raw, mass))
        route_product_cache[tag] = produced
        return produced

    for mid, qs in task_groups.items():
        molecule_candidates = {}
        for qi, q in enumerate(qs):
            qz = query_embeddings[mid][qi]
            qmass = float(q["mass"])
            per_route = []
            route_matches = defaultdict(list)
            seed_scores = {}
            for rid, route in enumerate(routes):
                expected = qmass - float(route["delta"])
                if expected <= 50:
                    per_route.append([]); continue
                tol = expected * PPM_SEED * 1e-6
                lo = int(np.searchsorted(seed_mass, expected - tol, "left"))
                hi = int(np.searchsorted(seed_mass, expected + tol, "right"))
                idxs = []
                if hi > lo:
                    z = np.asarray(seed_emb[lo:hi], np.float32)
                    score = z @ qz
                    order = np.argsort(-score, kind="stable")
                    for local in order:
                        si = lo + int(local); sk = seed_keys[si]
                        seed_scores[sk] = float(score[local])
                        route_matches[sk].append((si, rid))
                        idxs.append(si)
                per_route.append(idxs)
            selected = {}
            for hits in per_route:
                for si in hits:
                    sk = seed_keys[si]
                    if sk not in selected:
                        selected[sk] = seed_scores[sk]
                        break
            for sk, score in sorted(seed_scores.items(), key=lambda x: (-x[1], x[0])):
                if len(selected) >= 60: break
                selected.setdefault(sk, score)
            if len(selected) > 60:
                selected = dict(list(selected.items())[:60])
            for sk, seed_cos in selected.items():
                si = key_to_idx[sk]
                for actual_si, rid in route_matches.get(sk, []):
                    if actual_si != si: continue
                    route = routes[rid]
                    target_tol = qmass * PPM_PRODUCT * 1e-6
                    for raw, pmass in make_products(si, route):
                        if abs(pmass - qmass) > target_tol: continue
                        if raw not in product_cache:
                            m = Chem.MolFromSmiles(raw)
                            canon = mutator.canonicalize_to_ik14(m)
                            product_cache[raw] = canon
                        canon = product_cache[raw]
                        if canon is None: continue
                        ck, csmi, cmass = canon
                        rec = molecule_candidates.setdefault(ck, {"smiles": csmi, "mass": cmass,
                                                                  "support": {}, "paths": set()})
                        rec["support"].setdefault(sk, {})[qi] = float(seed_cos)
                        rec["paths"].add((sk, route["name"]))
        generated = {}
        for ck, rec in molecule_candidates.items():
            means = {k: float(np.mean(list(v.values()))) for k, v in rec["support"].items()}
            generated[ck] = {"smiles": rec["smiles"], "best_seed_cosine": max(means.values(), default=0.0),
                             "num_converging_seeds": len(means), "sum_seed_cosine": float(sum(means.values()))}
            if ck not in c2_embeddings:
                all_missing_smiles.setdefault(ck, rec["smiles"])
        outputs[mid] = generated
        print(f"Class 3 {mid}: generated {len(generated):,} distinct structures", flush=True)

    missing_keys = list(all_missing_smiles)
    device = next(model.parameters()).device
    missing_z = encode_smiles(model, missing_keys, [all_missing_smiles[k] for k in missing_keys],
                              graph_features, device=str(device))
    c3_rankings = {}
    for mid, candidates in outputs.items():
        qmean = np.mean(query_embeddings[mid], axis=0)
        rows = []
        for ck, rec in candidates.items():
            z = c2_embeddings.get(ck, missing_z.get(ck))
            if z is None: continue
            target_cos = float(np.dot(qmean, z))
            score = (target_cos + 0.30 * rec["best_seed_cosine"]
                     + 0.05 * math.log1p(rec["num_converging_seeds"]))
            rows.append((score, ck, rec["smiles"], target_cos))
        rows.sort(key=lambda x: (-x[0], x[1]))
        c3_rankings[mid] = rows
    return c3_rankings


def main():
    started = time.monotonic()
    torch.set_num_threads(8)
    RDLogger.DisableLog("rdApp.*")
    os.environ.setdefault("TMPDIR", "/kaggle/temp")
    rerun = str(os.getenv("KAGGLE_IS_COMPETITION_RERUN", "")).strip().lower() in {"1", "true", "yes"}
    if not rerun:
        sample_path = find_competition_file("sample_submission.csv")
        sample = pd.read_csv(sample_path, dtype=str)
        sample["smiles"] = ";".join(["CCO"] * 25)
        Path("/kaggle/working/submission.csv").parent.mkdir(parents=True, exist_ok=True)
        sample.to_csv("/kaggle/working/submission.csv", index=False)
        Path("/kaggle/working/pipeline_manifest.json").write_text(json.dumps({
            "mode": "fast commit smoke artifact; no inference",
            "reason": "Kaggle replaces public test data during the competition scoring rerun",
            "scoring_rerun_required": True,
            "submission_rows": len(sample),
            "runtime_seconds": time.monotonic() - started
        }, indent=2) + "\n")
        print("Fast commit path: wrote a shape-valid smoke file; full inference runs only in Kaggle scoring rerun.", flush=True)
        return
    if not torch.cuda.is_available():
        raise RuntimeError("V3 inference requires CUDA")
    asset_root = find_asset_root()
    test_path = find_competition_file("test.parquet")
    train_path = test_path.parent / "train.parquet"
    if not train_path.exists():
        train_path = find_competition_file("train.parquet")
    print(f"Assets: {asset_root}; competition files: {train_path.parent}", flush=True)
    model, model_aux, settings = load_models(asset_root)
    test_table = pq.read_table(test_path)
    test_rows = test_table.to_pylist()
    tasks = [make_query_input(row, settings["adduct_vocabulary"], settings["instrument_vocabulary"])
             for row in test_rows]
    task_groups = defaultdict(list)
    for task in tasks:
        task_groups[str(task["row"]["molecule_id"])].append(task)
    print(f"Test queries: {len(tasks):,} spectra / {len(task_groups):,} molecules", flush=True)
    query_device = str(next(model_aux.parameters()).device)
    qemb = embed_queries(model_aux, tasks, settings, device=query_device)
    query_embeddings = {}
    grouped_embeddings = defaultdict(list)
    for task, embedding in zip(tasks, qemb):
        grouped_embeddings[str(task["row"]["molecule_id"])].append(embedding)
    for mid, qs in task_groups.items():
        query_embeddings[mid] = np.asarray(grouped_embeddings[mid], dtype=np.float32)
        if len(query_embeddings[mid]) != len(qs):
            raise RuntimeError(f"Query embedding count mismatch for {mid}")

    print("Running Class 1 train-library search", flush=True)
    c1 = run_class1(train_path, task_groups)
    print(f"Class 1 gate fired for {sum(x['fired'] for x in c1.values())}/{len(c1)} molecules", flush=True)

    print("Building full PubChem + COCONUT mass windows", flush=True)
    per_mol, key_smiles, prior_keys = prepare_class2_candidates(asset_root, task_groups)
    c2_keys = sorted(set().union(*per_mol.values()))
    if not c2_keys:
        raise RuntimeError("No Class 2 candidates retrieved")
    for k in c2_keys:
        if k not in key_smiles:
            raise RuntimeError(f"Candidate missing SMILES: {k}")
    sys.path.insert(0, str(asset_root / "experiments/class2_dual_encoder_pubchem_v1"))
    sys.path.insert(0, str(asset_root / "experiments/class2_dual_encoder_pubchem_v2"))
    import graph_features_v2 as gf
    print(f"Encoding {len(c2_keys):,} distinct Class 2 candidates", flush=True)
    c2_embeddings = encode_smiles(model, c2_keys, [key_smiles[k] for k in c2_keys], gf, device="cuda:0")
    c2_rankings = {}
    for mid, keys in per_mol.items():
        qmean = np.mean(query_embeddings[mid], axis=0)
        scored = []
        for k in keys:
            z = c2_embeddings.get(k)
            if z is None: continue
            score = float(np.dot(qmean, z)) + (C2_PRIOR if k in prior_keys else 0.0)
            scored.append((score, k, key_smiles[k]))
        scored.sort(key=lambda x: (-x[0], x[1]))
        c2_rankings[mid] = scored
    print("Running Class 3 V2 34-rule analog generation", flush=True)
    c3_rankings = run_class3(asset_root, task_groups, query_embeddings, model_aux, c2_embeddings, gf)

    output_rows = []
    stats = {"class1_gated": 0, "unique_candidates": 0, "fallback_c2_fill": 0}
    for mid in task_groups:
        final = []
        seen = set()
        for key, smi, score in c1[mid]["top"]:
            if key and smi and key not in seen:
                final.append((key, smi, "class1", float(score))); seen.add(key)
        has_c1 = c1[mid]["fired"] and bool(final)
        if has_c1: stats["class1_gated"] += 1
        target_c2 = C2_SLOTS - len(final) if has_c1 else C2_SLOTS
        used_c2 = 0
        for score, key, smi in c2_rankings.get(mid, []):
            if key in seen: continue
            final.append((key, smi, "class2", score)); seen.add(key); used_c2 += 1
            if used_c2 >= target_c2: break
        for score, key, smi, _ in c3_rankings.get(mid, []):
            if len(final) >= 25: break
            if key in seen: continue
            final.append((key, smi, "class3", score)); seen.add(key)
        if len(final) < 25:
            stats["fallback_c2_fill"] += 1
            for score, key, smi in c2_rankings.get(mid, []):
                if key in seen: continue
                final.append((key, smi, "class2_fill", score)); seen.add(key)
                if len(final) >= 25: break
        # In rare empty-mass rows, retain the best available candidates rather
        # than emitting malformed or repeated SMILES.
        if len(final) < 25:
            for smi in ("CCO", "CC", "O"):
                m = Chem.MolFromSmiles(smi); k = Chem.MolToInchiKey(m)[:14]
                if k not in seen:
                    final.append((k, smi, "last_resort", 0.0)); seen.add(k)
                if len(final) >= 25: break
        smiles = [x[1] for x in final[:25]]
        output_rows.append({"molecule_id": mid, "smiles": ";".join(smiles)})
        stats["unique_candidates"] += len(seen)
    out = Path("/kaggle/working/submission.csv")
    pd.DataFrame(output_rows).to_csv(out, index=False)
    manifest = {"pipeline": "class1-expanded-train-entropy + class2-V3-full-PubChem/COCONUT + class3-V2-34-rule-mutator",
                "class1": {"mass_ppm": PPM_C1, "fragment_tolerance_da": C1_TOL, "entropy_gate": C1_GATE,
                           "max_slots": C1_MAX, "reference_source": "competition train.parquet"},
                "class2": {"checkpoint": "Dual Encoder V3 selected.pt", "candidate_pool": "full 105,875,489-row PubChem neutral-mass index + COCONUT",
                           "mass_ppm": PPM_C2, "catalog_prior": C2_PRIOR, "prior_catalogs": ["COCONUT", "PubChemLite", "ChEBI/LIPID MAPS"]},
                "class3": {"rules": 34, "seed_bank": "266,155 fitting identities + 436,359 COCONUT seeds; 8,040 reserved keys excluded",
                           "seed_ppm": PPM_SEED, "product_ppm": PPM_PRODUCT,
                           "score": "mean target V3 cosine + 0.30 * best seed cosine + 0.05 * log(1 + converging seed identities)"},
                "slot_policy": "up to 2 Class 1; fill Class 2 to 20 total; then up to 5 distinct Class 3; Class 2 fills any unused slots",
                "runtime_seconds": time.monotonic() - started,
                "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(), "gpu_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
                "molecules": len(output_rows), "spectra": len(tasks), "stats": stats,
                "visible_test_used_for_validation": False}
    Path("/kaggle/working/pipeline_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
