#!/usr/bin/env python3
"""Unified Local CV Candidate Pool & Official RDKit 2026.03.3 Evaluation Harness.

Builds:
  - /workspace/casmi26/data/cv_benchmark/candidate_catalog.parquet
      Deduplicated RDKit 2026.03.3 canonical structure catalog merged from:
        1. train.parquet (274,195 unique canon_ik14)
        2. COCONUT 09-2024 (695,133 NPs, filtered to [100, 1300] Da)
        3. Natural Product Knowledge Table (natural_products.parquet + external_candidate_additions + external_structure_coverage, filtered to [100, 1300] Da)
        4. PubChemLite annotations (pubchemlite_annotations.parquet, joined on canon_ik14 for membership & popularity priors)
      Sorted by exact_mass (float64) ascending.
  - /workspace/casmi26/data/cv_benchmark/val_candidates.parquet
      Pre-extracted ±10 ppm candidate pools for all 3 validation benchmarks:
        - val_enveda_np     (250 timsTOF NP molecules)
        - val_fold0_np      (1,000 held-out NP molecules, fold 0)
        - val_fold0_timstof (500 held-out enveda-180 timsTOF molecules, fold 0)

Exports:
  - evaluate_reranker_scores(val_name, scores_by_mol, ...)
  - evaluate_all_benchmarks(scores_by_bench, ...)
  - load_candidate_catalog(), load_val_gt(val_name), load_val_candidates(val_name)
"""

from __future__ import annotations

import multiprocessing as mp
import os
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import polars as pl
import rdkit
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

sys.path.insert(0, "/workspace/casmi26/src")
from metric import (
    EXPECTED_RDKIT_VERSION,
    compute_mrr_at_25,
    heavy_atom_composition,
)

assert rdkit.__version__ == EXPECTED_RDKIT_VERSION, (
    f"Expected RDKit {EXPECTED_RDKIT_VERSION}, got {rdkit.__version__}"
)

DATA_DIR = "/workspace/casmi26/data"
BENCH_DIR = os.path.join(DATA_DIR, "cv_benchmark")
PACKED_DIR = os.path.join(DATA_DIR, "packed_spectra")

UNIQUE_TRAIN_MOLS_PATH = os.path.join(PACKED_DIR, "unique_canon_mols.parquet")
COCONUT_CSV_PATH = "/workspace/casmi26/external/catalogs/coconut/coconut-09-2024.csv"
NP_TABLE_DIR = "/workspace/casmi26/external/kaggle_assets/dmitriigluzdov_casmi26-natural-product-knowledge-table"
NP_TABLE_PATH = os.path.join(NP_TABLE_DIR, "natural_products.parquet")
NP_EXT_ADD_PATH = os.path.join(NP_TABLE_DIR, "external_reference_spectra/external_candidate_additions.parquet")
NP_EXT_COV_PATH = os.path.join(NP_TABLE_DIR, "external_reference_spectra/external_structure_coverage.parquet")
PUBCHEMLITE_PATH = (
    "/workspace/casmi26/external/kaggle_assets/"
    "dmitriigluzdov_casmi26-pubchem-popularity-prior-meta/pubchemlite_annotations.parquet"
)

CATALOG_OUT = os.path.join(BENCH_DIR, "candidate_catalog.parquet")
VAL_CANDS_OUT = os.path.join(BENCH_DIR, "val_candidates.parquet")

VAL_BENCHMARKS = ["val_enveda_np", "val_fold0_np", "val_fold0_timstof"]
MASS_MIN_DA = 100.0
MASS_MAX_DA = 1300.0
PPM_WINDOW = 10.0

_TAUT: Any = None
_TAUT_CB: Any = None
TAUTOMER_TIMEOUT_S = 1.5


class _TimeoutCallback(rdMolStandardize.TautomerEnumeratorCallback):
    """C++-invoked callback to abort pathological runaway tautomer enumerations."""

    def __init__(self, timeout_s: float = TAUTOMER_TIMEOUT_S) -> None:
        super().__init__()
        self.timeout_s = timeout_s
        self.t0 = time.monotonic()
        self.timed_out = False

    def reset(self) -> None:
        self.t0 = time.monotonic()
        self.timed_out = False

    def __call__(self, mol: Any, res: Any) -> bool:
        if time.monotonic() - self.t0 > self.timeout_s:
            self.timed_out = True
            return False
        return True


def _init_canon_worker() -> None:
    global _TAUT, _TAUT_CB
    RDLogger.DisableLog("rdApp.*")
    _TAUT = rdMolStandardize.TautomerEnumerator()
    _TAUT_CB = _TimeoutCallback(TAUTOMER_TIMEOUT_S)
    _TAUT.SetCallback(_TAUT_CB)


def _heavy_atom_formula(mol: Chem.Mol) -> str:
    counts: dict[str, int] = {}
    for atom in mol.GetAtoms():
        sym = atom.GetSymbol()
        if sym != "H":
            counts[sym] = counts.get(sym, 0) + 1
    parts: list[str] = []
    if "C" in counts:
        c = counts.pop("C")
        parts.append(f"C{c}" if c > 1 else "C")
    for sym in sorted(counts.keys()):
        c = counts[sym]
        parts.append(f"{sym}{c}" if c > 1 else sym)
    return "".join(parts)


def _canon_external_chunk(
    items: list[tuple[str, int]],
) -> tuple[list[tuple[str, str, float, str, str, int]], int]:
    """Canonicalize external SMILES with RDKit 2026.03.3, skipping molecules outside [100, 1300] Da.

    `flags_mask`: bit 0 = in_coconut, bit 1 = in_np_table.
    Checking ExactMolWt before TautomerEnumerator().Canonicalize() is exact because tautomers
    share identical molecular formula and exact monoisotopic mass, and avoids slow tautomer
    enumeration on >1300 Da macrocycles/peptides.
    """
    out: list[tuple[str, str, float, str, str, int]] = []
    n_timeouts = 0
    taut = _TAUT
    cb = _TAUT_CB
    for smi, flag_mask in items:
        if not isinstance(smi, str) or not smi:
            continue
        try:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            mass = float(Descriptors.ExactMolWt(mol))
            if not (MASS_MIN_DA <= mass <= MASS_MAX_DA):
                continue
            Chem.RemoveStereochemistry(mol)
            cb.reset()
            try:
                cmol = taut.Canonicalize(mol)
            except (ValueError, RuntimeError):
                cmol = mol
            if cb.timed_out:
                n_timeouts += 1
            ik = Chem.MolToInchiKey(cmol)
            if not ik or len(ik) < 14:
                continue
            canon_ik14 = ik[:14]
            canon_smi = Chem.MolToSmiles(cmol, canonical=True)
            cmass = float(Descriptors.ExactMolWt(cmol))
            cform = rdMolDescriptors.CalcMolFormula(cmol)
            hform = _heavy_atom_formula(cmol)
            out.append((canon_ik14, canon_smi, cmass, cform, hform, flag_mask))
        except (ValueError, RuntimeError, TypeError):
            continue
    return out, n_timeouts


def build_candidate_catalog(n_workers: int | None = None) -> pl.DataFrame:
    """Merge & deduplicate train + COCONUT + NP-table + PubChemLite by RDKit 2026.03.3 canon_ik14."""
    t0 = time.time()
    os.makedirs(BENCH_DIR, exist_ok=True)
    if n_workers is None:
        n_workers = min(128, max(1, (os.cpu_count() or 1) * 2 // 3))

    # 1. Load train unique canonical molecules (already RDKit 2026.03.3 canonicalized)
    train_mols = pl.read_parquet(UNIQUE_TRAIN_MOLS_PATH).select([
        "canon_ik14",
        "canon_smiles",
        pl.col("exact_mass").cast(pl.Float64),
        "canon_formula",
        "heavy_atom_formula",
        pl.col("fold").cast(pl.Int8).alias("train_fold"),
    ])
    print(f"Loaded {len(train_mols):,} unique train canon_ik14 molecules")

    # 2. Collect external SMILES with source bitmask (bit 0 = COCONUT, bit 1 = NP table)
    smi_flags: dict[str, int] = {}

    coco_df = pl.read_csv(COCONUT_CSV_PATH, columns=["canonical_smiles"])
    n_coco_raw = len(coco_df)
    for s in coco_df["canonical_smiles"].drop_nulls().to_list():
        s = s.strip()
        if s:
            smi_flags[s] = smi_flags.get(s, 0) | 1
    print(f"Loaded COCONUT: {n_coco_raw:,} rows -> {len(smi_flags):,} unique SMILES so far")

    np_dfs = [
        pl.read_parquet(NP_TABLE_PATH, columns=["smiles"]),
        pl.read_parquet(NP_EXT_ADD_PATH, columns=["smiles"]),
        pl.read_parquet(NP_EXT_COV_PATH, columns=["smiles"]),
    ]
    n_np_raw = sum(len(d) for d in np_dfs)
    for d in np_dfs:
        for s in d["smiles"].drop_nulls().to_list():
            s = s.strip()
            if s:
                smi_flags[s] = smi_flags.get(s, 0) | 2
    print(f"Loaded NP knowledge table: {n_np_raw:,} rows -> {len(smi_flags):,} total unique external SMILES")

    # 3. Fast cache lookup against already-canonicalized train SMILES (RDKit 2026.03.3)
    um_cache = pl.read_parquet(
        os.path.join(DATA_DIR, "unique_mols_canon.parquet"),
        columns=["normalized_smiles", "canon_ik14", "canon_smiles", "exact_mass", "mol_formula", "heavy_atom_formula"],
    )
    known_smi: dict[str, tuple[str, str, float, str, str]] = {}
    for r in um_cache.iter_rows():
        nsmi, cik, csmi, em, mf, hf = r
        if cik is None:
            continue
        rec = (cik, csmi, float(em), mf, hf)
        known_smi[nsmi] = rec
        known_smi[csmi] = rec

    ext_rows: list[tuple[str, str, float, str, str, int]] = []
    todo_items: list[tuple[str, int]] = []
    n_cached = 0
    for smi, fmask in smi_flags.items():
        hit = known_smi.get(smi)
        if hit is not None:
            n_cached += 1
            if MASS_MIN_DA <= hit[2] <= MASS_MAX_DA:
                ext_rows.append((hit[0], hit[1], hit[2], hit[3], hit[4], fmask))
        else:
            todo_items.append((smi, fmask))

    # Parallel RDKit 2026.03.3 canonicalization (LPT-scheduled by SMILES length)
    todo_items.sort(key=lambda x: len(x[0]), reverse=True)
    n_todo = len(todo_items)
    n_slow = min(n_todo, n_workers * 16)
    chunks: list[list[tuple[str, int]]] = [
        todo_items[i : i + 4] for i in range(0, n_slow, 4)
    ]
    rest = todo_items[n_slow:]
    chunksize = 512
    chunks.extend(rest[i : i + chunksize] for i in range(0, len(rest), chunksize))

    print(
        f"Cache hits from train canonicalization: {n_cached:,} | "
        f"Canonicalizing {n_todo:,} remaining external SMILES (keeping [{MASS_MIN_DA}, {MASS_MAX_DA}] Da, "
        f"tautomer timeout={TAUTOMER_TIMEOUT_S}s) with {n_workers} workers across {len(chunks):,} chunks...",
        flush=True,
    )
    t1 = time.time()
    total_timeouts = 0
    done_chunks = 0
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=n_workers, initializer=_init_canon_worker) as pool:
        for res, n_to in pool.imap_unordered(_canon_external_chunk, chunks, chunksize=1):
            ext_rows.extend(res)
            total_timeouts += n_to
            done_chunks += 1
            if done_chunks % 500 == 0 or done_chunks == len(chunks):
                print(
                    f"  progress: {done_chunks}/{len(chunks)} chunks | "
                    f"elapsed={time.time() - t1:.1f}s | valid={len(ext_rows):,} | timeouts={total_timeouts}",
                    flush=True,
                )
    dt_ext = time.time() - t1
    print(
        f"Canonicalized & mass-filtered external structures in {dt_ext:.2f}s ({n_todo / max(dt_ext, 1e-6):,.0f} smi/s) -> "
        f"{len(ext_rows):,} valid in-range records (tautomer timeouts={total_timeouts})",
        flush=True,
    )

    ext_df = (
        pl.DataFrame(
            ext_rows,
            schema={
                "canon_ik14": pl.String,
                "canon_smiles": pl.String,
                "exact_mass": pl.Float64,
                "canon_formula": pl.String,
                "heavy_atom_formula": pl.String,
                "flag_mask": pl.Int32,
            },
            orient="row",
        )
        .group_by("canon_ik14")
        .agg([
            pl.col("canon_smiles").first(),
            pl.col("exact_mass").first(),
            pl.col("canon_formula").first(),
            pl.col("heavy_atom_formula").first(),
            ((pl.col("flag_mask") & 1) > 0).any().alias("in_coconut"),
            ((pl.col("flag_mask") & 2) > 0).any().alias("in_np_table"),
        ])
    )
    print(f"Unique external canon_ik14 in [{MASS_MIN_DA}, {MASS_MAX_DA}] Da: {len(ext_df):,}")

    # 4. Merge train + external (preferring train's canonical representation when present)
    merged = train_mols.join(ext_df, on="canon_ik14", how="full", suffix="_ext")
    catalog = merged.select([
        pl.coalesce(["canon_ik14", "canon_ik14_ext"]).alias("canon_ik14"),
        pl.coalesce(["canon_smiles", "canon_smiles_ext"]).alias("canon_smiles"),
        pl.coalesce(["exact_mass", "exact_mass_ext"]).cast(pl.Float64).alias("exact_mass"),
        pl.coalesce(["canon_formula", "canon_formula_ext"]).alias("canon_formula"),
        pl.coalesce(["heavy_atom_formula", "heavy_atom_formula_ext"]).alias("heavy_atom_formula"),
        pl.col("train_fold").is_not_null().alias("in_train"),
        pl.col("in_coconut").fill_null(False),
        pl.col("in_np_table").fill_null(False),
        pl.col("train_fold").fill_null(-1).cast(pl.Int8),
    ])

    # 5. Join PubChemLite annotations on ik14 (membership flag + compact popularity priors)
    pcl = (
        pl.read_parquet(
            PUBCHEMLITE_PATH,
            columns=["ik14", "lsid", "lpmid", "lpatent", "lotus_refs", "np", "n_depositors"],
        )
        .unique(subset=["ik14"], keep="first")
        .select([
            pl.col("ik14").alias("canon_ik14"),
            pl.lit(True).alias("in_pubchemlite"),
            pl.col("lsid").cast(pl.Float32).alias("pcl_lsid"),
            pl.col("lpmid").cast(pl.Float32).alias("pcl_lpmid"),
            pl.col("lpatent").cast(pl.Float32).alias("pcl_lpatent"),
            pl.col("lotus_refs").cast(pl.Int32).alias("pcl_lotus_refs"),
            pl.col("np").cast(pl.UInt8).alias("pcl_np"),
            pl.col("n_depositors").cast(pl.Int32).alias("pcl_n_depositors"),
        ])
    )

    catalog = (
        catalog.join(pcl, on="canon_ik14", how="left")
        .with_columns([
            pl.col("in_pubchemlite").fill_null(False),
            pl.col("pcl_lsid").fill_null(0.0).cast(pl.Float32),
            pl.col("pcl_lpmid").fill_null(0.0).cast(pl.Float32),
            pl.col("pcl_lpatent").fill_null(0.0).cast(pl.Float32),
            pl.col("pcl_lotus_refs").fill_null(0).cast(pl.Int32),
            pl.col("pcl_np").fill_null(0).cast(pl.UInt8),
            pl.col("pcl_n_depositors").fill_null(0).cast(pl.Int32),
        ])
        .sort(["exact_mass", "canon_ik14"])
        .with_row_index("cand_idx")
        .with_columns(pl.col("cand_idx").cast(pl.Int32))
    )

    assert catalog["canon_ik14"].n_unique() == len(catalog), "Duplicate canon_ik14 in candidate catalog!"
    catalog.write_parquet(CATALOG_OUT, compression="zstd")
    print(
        f"Saved {CATALOG_OUT} ({len(catalog):,} unique canon_ik14, "
        f"{os.path.getsize(CATALOG_OUT)/1e6:.2f} MB) in {time.time() - t0:.2f}s"
    )
    print(
        f"  Catalog composition: in_train={catalog['in_train'].sum():,} | "
        f"in_coconut={catalog['in_coconut'].sum():,} | "
        f"in_np_table={catalog['in_np_table'].sum():,} | "
        f"in_pubchemlite={catalog['in_pubchemlite'].sum():,}"
    )
    return catalog


def extract_val_candidates(
    catalog: pl.DataFrame,
    ppm: float = PPM_WINDOW,
) -> pl.DataFrame:
    """Pre-extract exact ±ppm candidate pools for all 3 validation benchmarks."""
    t0 = time.time()
    cat_masses = catalog["exact_mass"].to_numpy()
    cat_ik14 = catalog["canon_ik14"].to_list()
    cat_smiles = catalog["canon_smiles"].to_list()
    cat_form = catalog["canon_formula"].to_list()
    cat_hform = catalog["heavy_atom_formula"].to_list()
    cat_in_train = catalog["in_train"].to_numpy()
    cat_in_coco = catalog["in_coconut"].to_numpy()
    cat_in_np = catalog["in_np_table"].to_numpy()
    cat_in_pcl = catalog["in_pubchemlite"].to_numpy()
    cat_fold = catalog["train_fold"].to_numpy()
    cat_lsid = catalog["pcl_lsid"].to_numpy()
    cat_lpmid = catalog["pcl_lpmid"].to_numpy()

    rows_val_name: list[str] = []
    rows_mol_id: list[str] = []
    rows_cand_idx: list[int] = []
    rows_ik14: list[str] = []
    rows_smiles: list[str] = []
    rows_mass: list[float] = []
    rows_form: list[str] = []
    rows_hform: list[str] = []
    rows_ppm: list[float] = []
    rows_same_form: list[bool] = []
    rows_is_true: list[bool] = []
    rows_in_train: list[bool] = []
    rows_in_train_ne0: list[bool] = []
    rows_in_coco: list[bool] = []
    rows_in_np: list[bool] = []
    rows_in_pcl: list[bool] = []
    rows_train_fold: list[int] = []
    rows_lsid: list[float] = []
    rows_lpmid: list[float] = []

    print(f"\n=== PRE-EXTRACTING ±{ppm:.1f} PPM CANDIDATE POOLS ===")
    for val_name in VAL_BENCHMARKS:
        gt = pl.read_parquet(os.path.join(BENCH_DIR, f"{val_name}_gt.parquet"))
        n_mols = len(gt)
        cand_counts = np.zeros(n_mols, dtype=np.int32)
        iso_counts = np.zeros(n_mols, dtype=np.int32)
        hits_all = 0
        hits_ext_or_ne0 = 0
        hits_ext_only = 0

        for i, r in enumerate(gt.iter_rows(named=True)):
            mol_id = r["molecule_id"]
            true_ik = r["canon_ik14"]
            true_m = float(r["exact_mass"])
            true_form = r["canon_formula"]

            lo_m = true_m * (1.0 - ppm * 1e-6)
            hi_m = true_m * (1.0 + ppm * 1e-6)
            i0 = int(np.searchsorted(cat_masses, lo_m, side="left"))
            i1 = int(np.searchsorted(cat_masses, hi_m, side="right"))

            n_c = i1 - i0
            cand_counts[i] = n_c
            n_iso = 0
            found_true = False
            found_ext = False

            for idx in range(i0, i1):
                ik = cat_ik14[idx]
                cm = float(cat_masses[idx])
                cf = cat_form[idx]
                is_t = ik == true_ik
                sf = cf == true_form
                if sf:
                    n_iso += 1
                if is_t:
                    found_true = True
                    if bool(cat_in_coco[idx]) or bool(cat_in_np[idx]):
                        found_ext = True

                in_tr = bool(cat_in_train[idx])
                tf = int(cat_fold[idx])
                rows_val_name.append(val_name)
                rows_mol_id.append(mol_id)
                rows_cand_idx.append(idx)
                rows_ik14.append(ik)
                rows_smiles.append(cat_smiles[idx])
                rows_mass.append(cm)
                rows_form.append(cf)
                rows_hform.append(cat_hform[idx])
                rows_ppm.append((cm - true_m) / true_m * 1e6)
                rows_same_form.append(sf)
                rows_is_true.append(is_t)
                rows_in_train.append(in_tr)
                rows_in_train_ne0.append(in_tr and tf != 0)
                rows_in_coco.append(bool(cat_in_coco[idx]))
                rows_in_np.append(bool(cat_in_np[idx]))
                rows_in_pcl.append(bool(cat_in_pcl[idx]))
                rows_train_fold.append(tf)
                rows_lsid.append(float(cat_lsid[idx]))
                rows_lpmid.append(float(cat_lpmid[idx]))

            iso_counts[i] = n_iso
            if found_true:
                hits_all += 1
            if found_ext:
                hits_ext_only += 1
                hits_ext_or_ne0 += 1

        print(
            f"  {val_name:18s} (n={n_mols:4d}): "
            f"recall={hits_all}/{n_mols} ({100.0*hits_all/n_mols:.2f}%) "
            f"[in COCONUT|NP_table: {hits_ext_only}/{n_mols} ({100.0*hits_ext_only/n_mols:.1f}%)] | "
            f"cands mean={cand_counts.mean():.1f} med={np.median(cand_counts):.0f} "
            f"p95={np.percentile(cand_counts, 95):.0f} max={cand_counts.max()} | "
            f"same-formula isomers mean={iso_counts.mean():.1f} med={np.median(iso_counts):.0f} "
            f"p95={np.percentile(iso_counts, 95):.0f} max={iso_counts.max()}"
        )

    val_cands = pl.DataFrame({
        "val_name": pl.Series(rows_val_name, dtype=pl.String),
        "molecule_id": pl.Series(rows_mol_id, dtype=pl.String),
        "cand_idx": pl.Series(rows_cand_idx, dtype=pl.Int32),
        "canon_ik14": pl.Series(rows_ik14, dtype=pl.String),
        "canon_smiles": pl.Series(rows_smiles, dtype=pl.String),
        "exact_mass": pl.Series(rows_mass, dtype=pl.Float64),
        "canon_formula": pl.Series(rows_form, dtype=pl.String),
        "heavy_atom_formula": pl.Series(rows_hform, dtype=pl.String),
        "mass_diff_ppm": pl.Series(rows_ppm, dtype=pl.Float32),
        "same_formula": pl.Series(rows_same_form, dtype=pl.Boolean),
        "is_true": pl.Series(rows_is_true, dtype=pl.Boolean),
        "in_train": pl.Series(rows_in_train, dtype=pl.Boolean),
        "in_train_fold_ne0": pl.Series(rows_in_train_ne0, dtype=pl.Boolean),
        "in_coconut": pl.Series(rows_in_coco, dtype=pl.Boolean),
        "in_np_table": pl.Series(rows_in_np, dtype=pl.Boolean),
        "in_pubchemlite": pl.Series(rows_in_pcl, dtype=pl.Boolean),
        "train_fold": pl.Series(rows_train_fold, dtype=pl.Int8),
        "pcl_lsid": pl.Series(rows_lsid, dtype=pl.Float32),
        "pcl_lpmid": pl.Series(rows_lpmid, dtype=pl.Float32),
    })
    val_cands.write_parquet(VAL_CANDS_OUT, compression="zstd")
    print(
        f"Saved {VAL_CANDS_OUT} ({len(val_cands):,} total candidate rows, "
        f"{os.path.getsize(VAL_CANDS_OUT)/1e6:.2f} MB) in {time.time() - t0:.2f}s"
    )
    return val_cands


# ==============================================================================
# Reusable Evaluation Harness API
# ==============================================================================
_CACHE_GT: dict[str, pl.DataFrame] = {}
_CACHE_CANDS: dict[str, pl.DataFrame] = {}
_CACHE_HEAVY_KEYS: dict[str, dict[str, tuple[tuple[str, int], ...]]] = {}


def load_candidate_catalog() -> pl.DataFrame:
    return pl.read_parquet(CATALOG_OUT)


def load_val_gt(val_name: str) -> pl.DataFrame:
    if val_name not in _CACHE_GT:
        path = os.path.join(BENCH_DIR, f"{val_name}_gt.parquet")
        _CACHE_GT[val_name] = pl.read_parquet(path)
    return _CACHE_GT[val_name]


def load_val_candidates(val_name: str) -> pl.DataFrame:
    if val_name not in _CACHE_CANDS:
        df = pl.read_parquet(VAL_CANDS_OUT).filter(pl.col("val_name") == val_name)
        _CACHE_CANDS[val_name] = df
    return _CACHE_CANDS[val_name]


def _get_true_heavy_keys(val_name: str, gt: pl.DataFrame) -> dict[str, tuple[tuple[str, int], ...]]:
    if val_name not in _CACHE_HEAVY_KEYS:
        out: dict[str, tuple[tuple[str, int], ...]] = {}
        for mid, smi in zip(gt["molecule_id"].to_list(), gt["smiles"].to_list()):
            hk = heavy_atom_composition(smi)
            if hk is not None:
                out[mid] = hk
        _CACHE_HEAVY_KEYS[val_name] = out
    return _CACHE_HEAVY_KEYS[val_name]


def evaluate_reranker_scores(
    val_name: str,
    scores_by_mol: Mapping[str, Any] | pl.DataFrame,
    *,
    max_rank: int = 25,
    verify_with_rdkit: bool = True,
    return_per_molecule: bool = False,
    canon_cache: dict[str, tuple[str | None, str | None]] | None = None,
) -> dict[str, Any]:
    """Evaluate candidate reranker scores on a validation benchmark with exact official RDKit 2026.03.3 MRR@25.

    Parameters
    ----------
    val_name:
        One of 'val_enveda_np', 'val_fold0_np', 'val_fold0_timstof'.
    scores_by_mol:
        Accepts any of:
          1. dict[mol_id, dict[canon_ik14_or_smiles, float]]
          2. dict[mol_id, Sequence[tuple[canon_ik14_or_smiles, float]]]
          3. dict[mol_id, np.ndarray | Sequence[float]] aligned with `load_val_candidates(val_name)` rows for mol_id
          4. pl.DataFrame with columns ('molecule_id', 'canon_ik14' or 'smiles', 'score')
    max_rank:
        Cutoff K for MRR@K (default 25).
    verify_with_rdkit:
        If True (default), maps top-K candidates to their canonical SMILES and runs exact official
        RDKit 2026.03.3 canonicalization + heavy-atom gating via `metric.compute_mrr_at_25`.
        If False, scores directly on pre-canonicalized `canon_ik14` (identical for catalog candidates, faster).
    """
    gt = load_val_gt(val_name)
    cands = load_val_candidates(val_name)

    # Group pre-extracted candidates per molecule_id
    cands_by_mol = cands.partition_by("molecule_id", as_dict=True, maintain_order=True)

    # Normalize DataFrame input into dict[mol_id, list[(key, score)]]
    if isinstance(scores_by_mol, pl.DataFrame):
        key_col = "canon_ik14" if "canon_ik14" in scores_by_mol.columns else "smiles"
        parsed_scores: dict[str, Any] = {}
        for (mid,), sub in scores_by_mol.partition_by("molecule_id", as_dict=True).items():
            parsed_scores[str(mid)] = list(zip(sub[key_col].to_list(), sub["score"].to_list()))
        scores_map: Mapping[str, Any] = parsed_scores
    else:
        scores_map = scores_by_mol

    pred_dict: dict[str, list[str]] = {}
    true_ik14_dict: dict[str, str] = {}
    mode_strata: dict[str, str] = {}
    catalog_strata: dict[str, list[str]] = {}

    # Identify per-molecule catalog properties for Class 1 / Class 2 / NP-catalog breakdown
    true_cand_rows = cands.filter(pl.col("is_true")).select([
        "molecule_id", "in_coconut", "in_np_table", "in_pubchemlite", "in_train_fold_ne0"
    ])
    true_cand_map = {r["molecule_id"]: r for r in true_cand_rows.iter_rows(named=True)}

    n_scored = 0
    for r in gt.iter_rows(named=True):
        mid = r["molecule_id"]
        true_ik14_dict[mid] = r["canon_ik14"]
        mode_strata[mid] = r["mode_group"]

        # Build Class / source tags
        tags: list[str] = []
        tinfo = true_cand_map.get(mid)
        if tinfo is not None:
            tags.append("class1_in_fold_ne0" if tinfo["in_train_fold_ne0"] else "class2_novel_vs_fold_ne0")
            if tinfo["in_coconut"]:
                tags.append("in_coconut")
            if tinfo["in_np_table"]:
                tags.append("in_np_table")
            if tinfo["in_pubchemlite"]:
                tags.append("in_pubchemlite")
        else:
            tags.append("missing_from_pool")
        if "in_other_train_libs" in r:
            tags.append("class1_in_other_libs" if r["in_other_train_libs"] else "class2_no_other_libs")
        catalog_strata[mid] = tags

        raw_s = scores_map.get(mid)
        if raw_s is None:
            pred_dict[mid] = []
            continue
        n_scored += 1

        mdf = cands_by_mol.get((mid,))
        ik_to_smi: dict[str, str] = {}
        ik_to_ppm: dict[str, float] = {}
        smi_to_ik: dict[str, str] = {}
        if mdf is not None:
            iks = mdf["canon_ik14"].to_list()
            smis = mdf["canon_smiles"].to_list()
            ppms = np.abs(mdf["mass_diff_ppm"].to_numpy()).tolist()
            for ik, smi, pm in zip(iks, smis, ppms):
                ik_to_smi[ik] = smi
                ik_to_ppm[ik] = pm
                smi_to_ik[smi] = ik

        scored_entries: list[tuple[float, float, str, str]] = []
        # Tuple: (-score, abs_ppm_tiebreak, dedup_key, output_token)
        if isinstance(raw_s, Mapping):
            for k, sc in raw_s.items():
                sc_f = float(sc) if np.isfinite(sc) else -1e30
                if k in ik_to_smi:
                    dedup_k = k
                    tok = ik_to_smi[k] if verify_with_rdkit else k
                    pm = ik_to_ppm[k]
                elif k in smi_to_ik:
                    dedup_k = smi_to_ik[k]
                    tok = k if verify_with_rdkit else dedup_k
                    pm = ik_to_ppm[dedup_k]
                else:
                    dedup_k = str(k)
                    tok = str(k)
                    pm = 1e9
                scored_entries.append((-sc_f, pm, dedup_k, tok))
        elif isinstance(raw_s, (np.ndarray, list, tuple)):
            if len(raw_s) > 0 and isinstance(raw_s[0], (tuple, list)) and len(raw_s[0]) == 2:
                for k, sc in raw_s:
                    sc_f = float(sc) if np.isfinite(sc) else -1e30
                    if k in ik_to_smi:
                        dedup_k = k
                        tok = ik_to_smi[k] if verify_with_rdkit else k
                        pm = ik_to_ppm[k]
                    elif k in smi_to_ik:
                        dedup_k = smi_to_ik[k]
                        tok = k if verify_with_rdkit else dedup_k
                        pm = ik_to_ppm[dedup_k]
                    else:
                        dedup_k = str(k)
                        tok = str(k)
                        pm = 1e9
                    scored_entries.append((-sc_f, pm, dedup_k, tok))
            else:
                assert mdf is not None and len(raw_s) == len(mdf), (
                    f"{val_name}/{mid}: array score length {len(raw_s)} != candidate count {0 if mdf is None else len(mdf)}"
                )
                scores_arr = np.asarray(raw_s, dtype=np.float64)
                iks = mdf["canon_ik14"].to_list()
                smis = mdf["canon_smiles"].to_list()
                ppms = np.abs(mdf["mass_diff_ppm"].to_numpy()).tolist()
                for sc_f, ik, smi, pm in zip(scores_arr, iks, smis, ppms):
                    val_sc = float(sc_f) if np.isfinite(sc_f) else -1e30
                    tok = smi if verify_with_rdkit else ik
                    scored_entries.append((-val_sc, pm, ik, tok))
        else:
            raise TypeError(f"Unsupported scores type for {mid}: {type(raw_s)}")

        scored_entries.sort(key=lambda x: (x[0], x[1], x[2]))
        top_preds: list[str] = []
        seen_k: set[str] = set()
        for _, _, dk, tok in scored_entries:
            if dk in seen_k:
                continue
            seen_k.add(dk)
            top_preds.append(tok)
            if len(top_preds) >= max_rank:
                break
        pred_dict[mid] = top_preds

    res = compute_mrr_at_25(
        pred_dict=pred_dict,
        true_ik14_dict=true_ik14_dict,
        strata={"mode": mode_strata, "class": catalog_strata},
        max_rank=max_rank,
        true_heavy_atom_dict=_get_true_heavy_keys(val_name, gt) if verify_with_rdkit else None,
        preds_are_ik14=not verify_with_rdkit,
        canon_cache=canon_cache,
        return_per_molecule=return_per_molecule,
    )
    res["val_name"] = val_name
    res["n_scored"] = n_scored
    res["verify_with_rdkit"] = verify_with_rdkit
    return res


def format_eval_summary(res: Mapping[str, Any]) -> str:
    """Format a compact one-line + mode-breakdown summary string."""
    vname = res.get("val_name", "val")
    modes = res.get("strata", {}).get("mode", {})
    mode_parts = []
    for m in ["pos_only", "neg_only", "dual_mode"]:
        if m in modes:
            ms = modes[m]
            mode_parts.append(f"{m}={ms['mrr_at_25']:.4f}(n={ms['n']})")
    return (
        f"{vname:18s} | MRR@25={res['mrr_at_25']:.4f} | "
        f"Hit@1={res['hit_at_1']:.4f} Hit@5={res['hit_at_5']:.4f} Hit@25={res['hit_at_25']:.4f} | "
        + " ".join(mode_parts)
    )


def evaluate_all_benchmarks(
    scores_by_bench: Mapping[str, Mapping[str, Any] | pl.DataFrame],
    *,
    max_rank: int = 25,
    verify_with_rdkit: bool = True,
) -> dict[str, dict[str, Any]]:
    """Evaluate a model across any subset of the 3 local CV benchmarks."""
    canon_cache: dict[str, tuple[str | None, str | None]] = {}
    out: dict[str, dict[str, Any]] = {}
    for bname in VAL_BENCHMARKS:
        if bname not in scores_by_bench:
            continue
        res = evaluate_reranker_scores(
            bname,
            scores_by_bench[bname],
            max_rank=max_rank,
            verify_with_rdkit=verify_with_rdkit,
            canon_cache=canon_cache,
        )
        out[bname] = res
        print(format_eval_summary(res))
    return out


def _run_sanity_benchmarks() -> None:
    """Verify evaluate_reranker_scores end-to-end with Oracle, Mass-Diff, Popularity, and Random baselines."""
    print("\n=== SANITY CHECKS ON evaluate_reranker_scores (EXACT RDKIT 2026.03.3) ===")
    rng = np.random.default_rng(42)

    for baseline in ["oracle", "pcl_popularity", "mass_diff", "random"]:
        print(f"\n--- Baseline: {baseline} ---")
        scores_by_bench: dict[str, dict[str, np.ndarray]] = {}
        for bname in VAL_BENCHMARKS:
            cands = load_val_candidates(bname)
            by_mol = cands.partition_by("molecule_id", as_dict=True, maintain_order=True)
            s_map: dict[str, np.ndarray] = {}
            for (mid,), mdf in by_mol.items():
                if baseline == "oracle":
                    sc = mdf["is_true"].to_numpy().astype(np.float64)
                elif baseline == "pcl_popularity":
                    sc = (
                        mdf["pcl_lsid"].to_numpy().astype(np.float64)
                        + mdf["pcl_lpmid"].to_numpy().astype(np.float64)
                        + 0.25 * mdf["in_np_table"].to_numpy().astype(np.float64)
                        + 0.10 * mdf["in_coconut"].to_numpy().astype(np.float64)
                    )
                elif baseline == "mass_diff":
                    sc = -np.abs(mdf["mass_diff_ppm"].to_numpy().astype(np.float64))
                else:
                    sc = rng.random(len(mdf))
                s_map[str(mid)] = sc
            scores_by_bench[bname] = s_map
        res_all = evaluate_all_benchmarks(scores_by_bench, verify_with_rdkit=True)
        if baseline == "oracle":
            for bname, r in res_all.items():
                assert abs(r["mrr_at_25"] - 1.0) < 1e-12, f"Oracle MRR@25 < 1.0 on {bname}: {r['mrr_at_25']}"
                assert abs(r["hit_at_1"] - 1.0) < 1e-12


def main() -> None:
    t0 = time.time()
    print(f"RDKit version: {rdkit.__version__} (verified == {EXPECTED_RDKIT_VERSION})")
    catalog = build_candidate_catalog()
    extract_val_candidates(catalog, ppm=PPM_WINDOW)
    _run_sanity_benchmarks()
    print(f"\nCV candidate pool & evaluation harness verified in {time.time() - t0:.2f}s!")


if __name__ == "__main__":
    main()
