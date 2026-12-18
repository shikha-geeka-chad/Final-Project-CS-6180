#!/usr/bin/env python3
"""Canonicalize all unique SMILES in train.parquet with RDKit 2026.03.3 and build enriched metadata.

Outputs:
  - /workspace/casmi26/data/unique_mols_canon.parquet
  - /workspace/casmi26/data/train_meta_canon.parquet
"""

from __future__ import annotations

import multiprocessing as mp
import os
import sys
import time
from typing import Any

import numpy as np
import polars as pl
import rdkit
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, QED, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

sys.path.insert(0, "/workspace/casmi26/src")
from metric import EXPECTED_RDKIT_VERSION

assert rdkit.__version__ == EXPECTED_RDKIT_VERSION, (
    f"Expected RDKit {EXPECTED_RDKIT_VERSION}, got {rdkit.__version__}"
)

DATA_DIR = "/workspace/casmi26/data"
TRAIN_PATH = os.path.join(DATA_DIR, "train.parquet")
UNIQUE_OUT = os.path.join(DATA_DIR, "unique_mols_canon.parquet")
META_OUT = os.path.join(DATA_DIR, "train_meta_canon.parquet")

# Exact monoisotopic adduct transforms: precursor_mz = mult * exact_mass + offset
# Masses from IUPAC / NIST exact monoisotopic atomic masses; e- = 0.000548579909
_E = 0.000548579909
_H = 1.00782503223
_C = 12.0
_N = 14.00307400443
_O = 15.99491461957
_NA = 22.9897692820
_CL = 34.968852682
_K = 38.9637064864
_BR = 78.9183376
_H2O = 2 * _H + _O
_NH4 = _N + 4 * _H
_CH2O2 = _C + 2 * _H + 2 * _O
_C2H4O2 = 2 * _C + 4 * _H + 2 * _O
_CH3 = _C + 3 * _H
_CH5O = _C + 5 * _H + _O  # CH3OH + H

ADDUCT_PARAMS: dict[str, tuple[float, float, float]] = {
    # adduct: (mult_M, mass_offset, charge_z)
    "[M+H]+": (1.0, _H - _E, 1.0),
    "[M-H]-": (1.0, -_H + _E, 1.0),
    "[M+Na]+": (1.0, _NA - _E, 1.0),
    "[M+K]+": (1.0, _K - _E, 1.0),
    "[M+NH4]+": (1.0, _NH4 - _E, 1.0),
    "[M+Cl]-": (1.0, _CL + _E, 1.0),
    "[M+Br]-": (1.0, _BR + _E, 1.0),
    "[M+CH2O2-H]-": (1.0, _CH2O2 - _H + _E, 1.0),
    "[M+C2H4O2-H]-": (1.0, _C2H4O2 - _H + _E, 1.0),
    "[M-H2O+H]+": (1.0, -_H2O + _H - _E, 1.0),
    "[M-2H2O+H]+": (1.0, -2 * _H2O + _H - _E, 1.0),
    "[M-H2O-H]-": (1.0, -_H2O - _H + _E, 1.0),
    "[M-H2O]+": (1.0, -_H2O - _E, 1.0),
    "[M]+": (1.0, -_E, 1.0),
    "[M]-": (1.0, _E, 1.0),
    "[M-CH3]-": (1.0, -_CH3 + _E, 1.0),
    "[M+CH5O]+": (1.0, _CH5O - _E, 1.0),
    "[M+2H]2+": (1.0, 2 * (_H - _E), 2.0),
    "[M-2H]2-": (1.0, 2 * (-_H + _E), 2.0),
    "[M-2H]-": (1.0, -2 * _H + _E, 1.0),
    "[2M+H]+": (2.0, _H - _E, 1.0),
    "[2M-H]-": (2.0, -_H + _E, 1.0),
    "[2M+Na]+": (2.0, _NA - _E, 1.0),
    "[2M+K]+": (2.0, _K - _E, 1.0),
    "[2M+NH4]+": (2.0, _NH4 - _E, 1.0),
    "[2M+CH2O2-H]-": (2.0, _CH2O2 - _H + _E, 1.0),
    "[2M+C2H4O2-H]-": (2.0, _C2H4O2 - _H + _E, 1.0),
    "[2M+Na-2H]-": (2.0, _NA - 2 * _H + _E, 1.0),
    "[3M-H]-": (3.0, -_H + _E, 1.0),
}

_TAUT: Any = None


def _init_worker() -> None:
    global _TAUT
    RDLogger.DisableLog("rdApp.*")
    _TAUT = rdMolStandardize.TautomerEnumerator()


def _heavy_atom_formula(mol: Chem.Mol) -> str:
    counts: dict[str, int] = {}
    for atom in mol.GetAtoms():
        sym = atom.GetSymbol()
        if sym != "H":
            counts[sym] = counts.get(sym, 0) + 1
    # Hill-like order without H: C first, then remaining elements alphabetically
    parts: list[str] = []
    if "C" in counts:
        c = counts.pop("C")
        parts.append(f"C{c}" if c > 1 else "C")
    for sym in sorted(counts.keys()):
        c = counts[sym]
        parts.append(f"{sym}{c}" if c > 1 else sym)
    return "".join(parts)


def _featurize_chunk(smiles_chunk: list[str]) -> list[tuple[Any, ...]]:
    out: list[tuple[Any, ...]] = []
    taut = _TAUT
    for smi in smiles_chunk:
        if not isinstance(smi, str) or not smi:
            out.append((smi, None, None, None, None, None, None, None, None, None))
            continue
        try:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                out.append((smi, None, None, None, None, None, None, None, None, None))
                continue
            Chem.RemoveStereochemistry(mol)
            cmol = taut.Canonicalize(mol)
            ik = Chem.MolToInchiKey(cmol)
            if not ik or len(ik) < 14:
                out.append((smi, None, None, None, None, None, None, None, None, None))
                continue
            canon_ik14 = ik[:14]
            canon_smi = Chem.MolToSmiles(cmol, canonical=True)
            exact_mass = float(Descriptors.ExactMolWt(cmol))
            mol_formula = rdMolDescriptors.CalcMolFormula(cmol)
            heavy_formula = _heavy_atom_formula(cmol)
            num_heavy = int(cmol.GetNumHeavyAtoms())
            num_rings = int(rdMolDescriptors.CalcNumRings(cmol))
            clogp = float(Descriptors.MolLogP(cmol))
            qed = float(QED.qed(cmol))
            out.append((
                smi,
                canon_ik14,
                canon_smi,
                exact_mass,
                mol_formula,
                heavy_formula,
                num_heavy,
                num_rings,
                clogp,
                qed,
            ))
        except (ValueError, RuntimeError, TypeError):
            out.append((smi, None, None, None, None, None, None, None, None, None))
    return out


def compute_recomputed_ppm(
    adducts: np.ndarray,
    exact_masses: np.ndarray,
    precursor_mzs: np.ndarray,
) -> np.ndarray:
    """Vectorized recomputation of precursor_error_ppm for rows with known adducts."""
    out = np.full(len(adducts), np.nan, dtype=np.float64)
    for adduct_str, (mult, offset, z) in ADDUCT_PARAMS.items():
        mask = adducts == adduct_str
        if not np.any(mask):
            continue
        theo_mz = (mult * exact_masses[mask] + offset) / z
        valid = np.isfinite(theo_mz) & (theo_mz > 0.0) & np.isfinite(precursor_mzs[mask])
        idx = np.flatnonzero(mask)[valid]
        out[idx] = (precursor_mzs[idx] - theo_mz[valid]) / theo_mz[valid] * 1e6
    return out


def main() -> None:
    t0 = time.time()
    print(f"RDKit version: {rdkit.__version__} (verified == {EXPECTED_RDKIT_VERSION})")

    scalar_cols = [
        "ingest_lib",
        "normalized_smiles",
        "inchikey",
        "inchikey14",
        "molecular_formula",
        "ionization_mode",
        "instrument_type",
        "adduct",
        "adduct_orig",
        "precursor_mz",
        "precursor_error_ppm",
        "num_peaks",
        "base_peak_intensity",
        "collision_energy_ev",
        "collision_energy_orig",
        "collision_energy_orig_units",
    ]
    print("Reading scalar metadata from train.parquet...")
    tr = pl.read_parquet(TRAIN_PATH, columns=scalar_cols).with_row_index("row_idx")
    print(f"Loaded {len(tr):,} rows in {time.time() - t0:.2f}s")

    unique_smiles = tr["normalized_smiles"].unique().sort().to_list()
    n_unique = len(unique_smiles)
    print(f"Unique normalized_smiles: {n_unique:,}")

    # LPT scheduling: process longest SMILES first with small chunks so giant peptides
    # run in parallel across all workers instead of bottlenecking a single chunk.
    n_workers = min(96, max(1, (os.cpu_count() or 1) // 2))
    unique_smiles.sort(key=len, reverse=True)
    n_slow = min(3000, n_unique)
    chunks: list[list[str]] = [[s] for s in unique_smiles[:n_slow]]
    rest = unique_smiles[n_slow:]
    chunksize = 512
    chunks.extend(rest[i : i + chunksize] for i in range(0, len(rest), chunksize))
    print(f"Canonicalizing with {n_workers} workers across {len(chunks):,} LPT-scheduled chunks...")
    t1 = time.time()

    rows: list[tuple[Any, ...]] = []
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=n_workers, initializer=_init_worker) as pool:
        for res in pool.imap_unordered(_featurize_chunk, chunks, chunksize=1):
            rows.extend(res)

    dt_canon = time.time() - t1
    print(f"Canonicalized {len(rows):,} unique SMILES in {dt_canon:.2f}s ({len(rows)/dt_canon:,.0f} mol/s)")

    unique_df = pl.DataFrame(
        rows,
        schema={
            "normalized_smiles": pl.String,
            "canon_ik14": pl.String,
            "canon_smiles": pl.String,
            "exact_mass": pl.Float64,
            "mol_formula": pl.String,
            "heavy_atom_formula": pl.String,
            "num_heavy_atoms": pl.Int32,
            "num_rings": pl.Int32,
            "clogp": pl.Float64,
            "qed": pl.Float64,
        },
        orient="row",
    )

    n_failed = unique_df["canon_ik14"].null_count()
    n_unique_canon_ik14 = unique_df["canon_ik14"].n_unique()
    print(f"Failed canonicalizations: {n_failed:,}")
    print(f"Unique canon_ik14: {n_unique_canon_ik14:,} (down from {tr['inchikey14'].n_unique():,} raw inchikey14)")

    # Attach first/mode raw inchikey14 per normalized_smiles for mismatch reporting
    smi_orig_ik14 = (
        tr.group_by("normalized_smiles")
        .agg([
            pl.col("inchikey14").first().alias("orig_inchikey14"),
            pl.col("inchikey14").n_unique().alias("orig_ik14_nunique"),
            pl.len().alias("n_spectra"),
        ])
    )
    unique_df = unique_df.join(smi_orig_ik14, on="normalized_smiles", how="left").with_columns(
        (pl.col("canon_ik14") != pl.col("orig_inchikey14")).alias("ik14_changed")
    )

    multi_orig = unique_df.filter(pl.col("orig_ik14_nunique") > 1).height
    n_smi_changed = unique_df["ik14_changed"].sum()
    print(f"normalized_smiles mapping to >1 raw inchikey14: {multi_orig:,}")
    print(
        f"Unique normalized_smiles with canon_ik14 != orig_inchikey14: "
        f"{n_smi_changed:,} / {n_unique:,} ({100.0 * n_smi_changed / n_unique:.3f}%)"
    )

    # Save unique_mols_canon.parquet
    unique_df.write_parquet(UNIQUE_OUT, compression="zstd")
    print(f"Saved {UNIQUE_OUT} ({len(unique_df):,} rows, {os.path.getsize(UNIQUE_OUT)/1e6:.2f} MB)")

    # Join onto train scalar metadata
    tr_canon = tr.join(
        unique_df.select([
            "normalized_smiles",
            "canon_ik14",
            "canon_smiles",
            "exact_mass",
            pl.col("mol_formula").alias("canon_formula"),
            "heavy_atom_formula",
            "num_heavy_atoms",
            "num_rings",
            "clogp",
            "qed",
        ]),
        on="normalized_smiles",
        how="left",
    ).with_columns([
        (pl.col("canon_ik14") != pl.col("inchikey14")).alias("ik14_changed"),
        pl.col("collision_energy_ev").list.mean().alias("ce_mean"),
        pl.col("collision_energy_ev").list.min().alias("ce_min"),
        pl.col("collision_energy_ev").list.max().alias("ce_max"),
        pl.col("collision_energy_ev").list.len().alias("ce_count"),
    ])

    # Recompute ppm error ONLY for rows where precursor_error_ppm is null so we don't drop good spectra
    null_ppm_mask = tr_canon["precursor_error_ppm"].is_null().to_numpy()
    n_null_ppm = int(null_ppm_mask.sum())
    eff_ppm = tr_canon["precursor_error_ppm"].fill_null(np.nan).to_numpy().astype(np.float64, copy=True)

    if n_null_ppm > 0:
        recomp = compute_recomputed_ppm(
            tr_canon["adduct"].to_numpy()[null_ppm_mask],
            tr_canon["exact_mass"].fill_null(np.nan).to_numpy()[null_ppm_mask],
            tr_canon["precursor_mz"].fill_null(np.nan).to_numpy()[null_ppm_mask],
        )
        n_recomp_valid = int(np.isfinite(recomp).sum())
        n_recomp_le20 = int((np.abs(recomp) <= 20.0).sum())
        print(
            f"Null precursor_error_ppm rows: {n_null_ppm:,} | "
            f"recomputed via adduct mass: {n_recomp_valid:,} | "
            f"recovered with |ppm| <= 20: {n_recomp_le20:,}"
        )
        eff_ppm[null_ppm_mask] = recomp

    eff_ppm_series = pl.Series("effective_ppm_error", eff_ppm)
    tr_canon = tr_canon.with_columns(eff_ppm_series).with_columns(
        (
            pl.col("canon_ik14").is_not_null()
            & (pl.col("num_peaks") >= 1)
            & pl.col("precursor_mz").is_not_null()
            & (pl.col("precursor_mz") > 0)
            & pl.col("effective_ppm_error").is_not_nan()
            & (pl.col("effective_ppm_error").abs() <= 20.0)
        ).alias("clean_for_train")
    )

    # Tautomer mismatch report overall & per ingest_lib
    print("\n=== TAUTOMER CANONICALIZATION MISMATCH REPORT (canon_ik14 != inchikey14) ===")
    total_changed = int(tr_canon["ik14_changed"].sum())
    print(
        f"Overall train rows: {total_changed:,} / {len(tr_canon):,} "
        f"({100.0 * total_changed / len(tr_canon):.3f}%)"
    )
    pl.Config.set_tbl_rows(20)
    pl.Config.set_tbl_cols(15)
    lib_report = (
        tr_canon.group_by("ingest_lib")
        .agg([
            pl.len().alias("rows"),
            pl.col("inchikey14").n_unique().alias("raw_ik14"),
            pl.col("canon_ik14").n_unique().alias("canon_ik14"),
            pl.col("ik14_changed").sum().alias("rows_changed"),
            (pl.col("ik14_changed").mean() * 100.0).round(3).alias("rows_changed_pct"),
            pl.col("normalized_smiles").filter(pl.col("ik14_changed")).n_unique().alias("smi_changed"),
            pl.col("normalized_smiles").n_unique().alias("smi_total"),
            pl.col("clean_for_train").sum().alias("clean_rows"),
            (pl.col("clean_for_train").mean() * 100.0).round(2).alias("clean_pct"),
        ])
        .with_columns(
            (pl.col("smi_changed") / pl.col("smi_total") * 100.0).round(3).alias("smi_changed_pct")
        )
        .sort("rows", descending=True)
    )
    print(lib_report)

    n_clean = int(tr_canon["clean_for_train"].sum())
    print(
        f"\nClean rows for training: {n_clean:,} / {len(tr_canon):,} "
        f"({100.0 * n_clean / len(tr_canon):.2f}%), dropped: {len(tr_canon) - n_clean:,}"
    )

    # Check enveda-np-examples canon_ik14 count & overlap with other libs
    enp_iks = set(tr_canon.filter(pl.col("ingest_lib") == "enveda-np-examples")["canon_ik14"].unique().to_list())
    other_iks = set(tr_canon.filter(pl.col("ingest_lib") != "enveda-np-examples")["canon_ik14"].unique().to_list())
    print(
        f"\nenveda-np-examples unique canon_ik14: {len(enp_iks):,} | "
        f"overlap with other train libs: {len(enp_iks & other_iks):,}"
    )

    tr_canon.write_parquet(META_OUT, compression="zstd")
    print(f"Saved {META_OUT} ({len(tr_canon):,} rows, {os.path.getsize(META_OUT)/1e6:.2f} MB)")
    print(f"Total elapsed: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
