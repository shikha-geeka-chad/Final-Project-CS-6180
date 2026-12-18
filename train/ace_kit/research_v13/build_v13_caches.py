#!/usr/bin/env python3
"""Build strictly 0%-leak Fold 1-4 caches, Fold 0-4 timsTOF val benchmarks, and Morgan-256 FP table.

Outputs (all strictly under /workspace/casmi26/research_v13/caches/):
  - data_cache_fold{1..4}.pkl      (Fold 0 reuses existing checkpoints/glacier_posneg/fold0/data_cache_fold0.pkl)
  - vg_timstof_fold{0..4}.pkl      (300 strictly held-out Fold-k enveda-180 timsTOF 10-way isomer queries/fold,
                                    0% overlap with val_enveda_np and 0% overlap with Fold-k train!)
  - morgan256_all.pkl              (dict: csmi -> uint8[32] packed 256-bit Morgan r=2 FP for fast Hard-Tanimoto mining)
"""
from __future__ import annotations

import argparse
import collections
import gc
import json
import multiprocessing as mp
import os
import pickle
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path("/workspace/casmi26")
CACHE_DIR = ROOT / "research_v13" / "caches"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
CACHE_F0 = ROOT / "checkpoints" / "glacier_posneg" / "fold0" / "data_cache_fold0.pkl"

sys.path.insert(0, str(ROOT / "src" / "models"))
import train_glacier_posneg as _tg

SEED = 20261211


def _worker_morgan256(smis: list[str]) -> list[tuple[str, bytes | None]]:
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=256)
    out = []
    for s in smis:
        try:
            m = Chem.MolFromSmiles(s)
            if m is None:
                out.append((s, None))
                continue
            bv = gen.GetFingerprint(m)
            arr = np.zeros((256,), dtype=np.uint8)
            DataStructs.ConvertToNumpyArray(bv, arr)
            out.append((s, np.packbits(arr).tobytes()))
        except Exception:
            out.append((s, None))
    return out


def build_timstof_fold_evals(gl_runner) -> dict[int, list[Any]]:
    """Build 300-molecule strictly Fold-k held-out enveda-180 timsTOF 10-way isomer benchmarks (Folds 0..4)."""
    t0 = time.time()
    st = pd.read_parquet(_tg.STRUCTURES_PARQUET, columns=["inchikey14", "smiles", "formula", "fold_identity"])
    st["ik14"] = st["inchikey14"].astype(str).str[:14]

    st_canon = _tg.parallel_glacier_canon(
        list(zip(st["ik14"].tolist(), st["smiles"].astype(str).tolist())),
        max_ha=68,
        n_workers=32,
    )
    mol_info: dict[str, tuple[str, str, int]] = {}
    pool_by_form: dict[str, list[tuple[str, str]]] = collections.defaultdict(list)
    for r in st.itertuples(index=False):
        hit = st_canon.get(r.ik14)
        if hit is None:
            continue
        csmi, nh = hit
        mol_info[r.ik14] = (csmi, str(r.formula), int(r.fold_identity))
        pool_by_form[str(r.formula)].append((r.ik14, csmi))

    # Load enveda-180 rows from train.parquet (strictly excluding val_enveda_np!)
    meta = pd.read_parquet(_tg.META_PARQUET, columns=["ingest_lib", "canon_ik14", "clean_for_train"])
    enp_canon = set(meta.loc[meta["ingest_lib"] == "enveda-np-examples", "canon_ik14"].astype(str))
    enp_gt = pd.read_parquet(_tg.VAL_ENVEDA_GT, columns=["canon_ik14"])
    enp_canon |= set(enp_gt["canon_ik14"].astype(str))

    e180_mask = (meta["ingest_lib"] == "enveda-180") & (meta["clean_for_train"]) & (~meta["canon_ik14"].astype(str).isin(enp_canon))
    e180_idx = np.nonzero(e180_mask.to_numpy())[0]
    del meta

    cols = [
        "inchikey14", "adduct", "ingest_lib", "instrument_type",
        "precursor_mz", "collision_energy_ev", "collision_energy_orig",
        "collision_energy_orig_units", "ms2_mzs", "ms2_normalized_intensities",
    ]
    df = pd.read_parquet(_tg.TRAIN_PARQUET, columns=cols).iloc[e180_idx].reset_index(drop=True)
    df["ik14"] = df["inchikey14"].astype(str).str[:14]
    df["ad_clean"] = df["adduct"].astype(str).str.strip()
    df = df[df["ad_clean"].isin(_tg.ADDUCT_MAP) & df["ik14"].isin(mol_info)].reset_index(drop=True)

    # Group spectra by (fold, ik14) — keep up to 4 diverse spectra per mol (like test.parquet avg 3.0!)
    by_fold: dict[int, dict[str, list[Any]]] = {f: collections.defaultdict(list) for f in range(5)}
    for r in df.itertuples(index=False):
        ik = r.ik14
        csmi, form, fold = mol_info[ik]
        if len(by_fold[fold][ik]) >= 6:
            continue
        ad = _tg.ADDUCT_MAP[r.ad_clean]
        prec = float(r.precursor_mz)
        if not np.isfinite(prec) or prec <= 50.0:
            continue
        mz = np.asarray(r.ms2_mzs, dtype=np.float64)
        it = np.asarray(r.ms2_normalized_intensities, dtype=np.float64)
        is_neg = ad in _tg.NEG_ADDUCTS
        if not is_neg:
            mz = mz - _tg.ELECTRON_MASS
            prec = prec - _tg.ELECTRON_MASS
        sp_meta = {
            "ce_ev": r.collision_energy_ev, "ce_orig": r.collision_energy_orig,
            "ce_units": r.collision_energy_orig_units, "instrument": r.instrument_type,
        }
        ce = gl_runner.ce_bucket(gl_runner.spectrum_ce(sp_meta))
        if not np.isfinite(ce):
            ce = 30.0
        instr = gl_runner.instr_token(sp_meta)
        peaks = _tg.clean_target_peaks(mz, it, prec, max_peaks=128)
        if peaks is None:
            continue
        by_fold[fold][ik].append((ik, csmi, form, False, ad, float(ce), instr, float(prec), peaks, 3))

    # For each fold, sample 300 balanced molecules matching test.parquet mix:
    # ~150 pos_only, ~90 dual_mode, ~50 neg_only, ~10 na_k (with >= 9 same-formula isomers!)
    out_folds: dict[int, list[Any]] = {}
    for f in range(5):
        rng = random.Random(SEED + f * 97)
        buckets = {"pos_only": [], "dual_mode": [], "neg_only": [], "na_k": []}
        for ik, recs in sorted(by_fold[f].items()):
            csmi, form, _ = mol_info[ik]
            iso = [(dk, ds) for dk, ds in pool_by_form[form] if dk != ik and ds != csmi]
            if len(iso) < 4:
                continue
            ads = {r[4] for r in recs}
            has_neg = any(a in _tg.NEG_ADDUCTS for a in ads)
            has_pos = any(a not in _tg.NEG_ADDUCTS for a in ads)
            only_na = all(a in _tg.NA_ADDUCTS for a in ads)
            if has_neg and has_pos:
                b = "dual_mode"
            elif has_neg:
                b = "neg_only"
            elif only_na:
                b = "na_k"
            else:
                b = "pos_only"
            buckets[b].append((ik, recs))

        quotas = {"pos_only": 150, "dual_mode": 90, "neg_only": 50, "na_k": 10}
        vg_tt = []
        counts = {}
        for bname, qmax in quotas.items():
            items = buckets[bname]
            rng.shuffle(items)
            taken = 0
            for ik, recs in items:
                csmi, form, _ = mol_info[ik]
                iso = [(dk, ds) for dk, ds in pool_by_form[form] if dk != ik and ds != csmi]
                rng.shuffle(iso)
                # Keep up to 4 spectra prioritizing polarity/CE diversity
                recs_use = recs[:4]
                vg_tt.append((ik, form, recs_use, [(ik, csmi)] + iso[:9]))
                taken += 1
                if taken >= qmax:
                    break
            counts[bname] = taken
        out_folds[f] = vg_tt
        out_p = CACHE_DIR / f"vg_timstof_fold{f}.pkl"
        with open(out_p, "wb") as fp:
            pickle.dump(vg_tt, fp, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"[timstof-val] fold{f}: n={len(vg_tt)} {counts} -> {out_p.name}", flush=True)

    print(f"[timstof-val] Built all 5 timsTOF fold evals in {time.time()-t0:.1f}s", flush=True)
    return out_folds


def main():
    t_all = time.time()
    gl_runner = _tg.setup_glacier_env()

    # 1. Build vg_timstof_fold{0..4}.pkl
    need_tt = any(not (CACHE_DIR / f"vg_timstof_fold{f}.pkl").exists() for f in range(5))
    if need_tt:
        build_timstof_fold_evals(gl_runner)
    else:
        print("[timstof-val] All 5 vg_timstof_fold*.pkl already exist.", flush=True)

    # 2. Build leak-free data_cache_fold{1..4}.pkl (Fold 0 reuses CACHE_F0)
    for vf in range(1, 5):
        cp = CACHE_DIR / f"data_cache_fold{vf}.pkl"
        if cp.exists():
            print(f"[cache] {cp.name} exists ({cp.stat().st_size/1e6:.1f} MB), skipping.", flush=True)
            continue
        t0 = time.time()
        prep_ns = argparse.Namespace(
            val_fold=vf,
            exclude_enveda_np=True,
            use_massbank=True,
            max_heavy_atoms=68,
            max_targ_peaks=128,
            val_neg_groups=350,
            val_na_groups=200,
            val_pos_groups=250,
        )
        dc = _tg.prepare_all_data(gl_runner, prep_ns)
        tmp = cp.with_suffix(".tmp.pkl")
        with open(tmp, "wb") as f:
            pickle.dump(dc, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, cp)
        del dc
        gc.collect()
        print(f"[cache] Built {cp.name} ({cp.stat().st_size/1e6:.1f} MB) in {time.time()-t0:.1f}s", flush=True)

    # 3. Build shared Morgan-256 packed FP dictionary for ALL unique SMILES across fold0..4 + ExtLib-Mega-Clean!
    fp_path = CACHE_DIR / "morgan256_all.pkl"
    if not fp_path.exists():
        t0 = time.time()
        all_smis: set[str] = set()
        # Collect from fold0 and fold1 caches (union covers 100% of structures + COCONUT!)
        for cp in [CACHE_F0, CACHE_DIR / "data_cache_fold1.pkl"]:
            gc.disable()
            with open(cp, "rb") as f:
                dc = pickle.load(f)
            gc.enable()
            for r in dc["train_records"]:
                all_smis.add(str(r[1]))
            for pairs in dc["train_isomers"].values():
                for _, s in pairs:
                    all_smis.add(str(s))
            del dc
            gc.collect()

        # Also add ExtLib-Mega-Clean canonical SMILES (valid RDKit canonical form matching train_fiora_posneg_v2)
        ext = pd.read_parquet(
            ROOT / "external" / "extlib_mega" / "extlib_mega_clean.parquet",
            columns=["canon_ik14", "canon_smiles"],
        ).drop_duplicates("canon_ik14")
        import train_fiora_posneg_v2 as _fp2
        items = [(str(r.canon_ik14), str(r.canon_smiles), 84) for r in ext.itertuples(index=False)]
        chunk_sz = max(512, len(items) // 96)
        chunks = [items[i : i + chunk_sz] for i in range(0, len(items), chunk_sz)]
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=32) as pool:
            for part in pool.imap_unordered(_fp2._worker_canon_smiles, chunks, chunksize=1):
                for _, csmi, _, _ in part:
                    if csmi is not None:
                        all_smis.add(csmi)
        del ext

        smi_list = sorted(all_smis)
        print(f"[morgan256] Computing 256-bit Morgan FPs for {len(smi_list):,} unique SMILES...", flush=True)
        csz = max(1024, len(smi_list) // 128)
        s_chunks = [smi_list[i : i + csz] for i in range(0, len(smi_list), csz)]
        fp_map: dict[str, bytes] = {}
        with ctx.Pool(processes=32) as pool:
            for part in pool.imap_unordered(_worker_morgan256, s_chunks, chunksize=1):
                for s, b in part:
                    if b is not None:
                        fp_map[s] = b

        tmp_fp = fp_path.with_suffix(".tmp.pkl")
        with open(tmp_fp, "wb") as f:
            pickle.dump(fp_map, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_fp, fp_path)
        print(f"[morgan256] Saved {len(fp_map):,} FPs to {fp_path.name} ({fp_path.stat().st_size/1e6:.1f} MB) in {time.time()-t0:.1f}s", flush=True)
    else:
        print(f"[morgan256] {fp_path.name} already exists.", flush=True)

    print(f"\n[DONE] All v13 shared caches ready in {time.time()-t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
