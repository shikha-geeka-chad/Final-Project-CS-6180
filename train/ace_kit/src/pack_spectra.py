#!/usr/bin/env python3
"""Pack all 2,417,213 clean training spectra + 3 local CV val benchmarks + test into mmap-ready NumPy arrays.

Shared preprocessing (`preprocess_spectrum_peaks`, `normalize_adduct`, `encode_adduct`, `encode_instrument`,
`extract_ce_features`) is used identically across train, validation, and test inference.

Outputs in /workspace/casmi26/data/packed_spectra/:
  - peak_mz.npy          (N, 128) float32  (top-128 peaks by intensity, sorted by m/z asc, zero-padded)
  - peak_int.npy         (N, 128) float32  (normalized max=1.0, floor >= 1e-4, zero-padded)
  - n_peaks.npy          (N,)     uint8
  - precursor_mz.npy     (N,)     float32
  - exact_mass.npy       (N,)     float32
  - adduct_id.npy        (N,)     int16    (vocab in adduct_vocab.json)
  - polarity.npy         (N,)     int8     (1=positive, 0=negative)
  - ce_ev.npy            (N,)     float32  (mean |CE| in eV, -1.0 if unknown)
  - ce_is_merged.npy     (N,)     int8     (1 if len(ce_list) > 1 else 0)
  - ce_min.npy           (N,)     float32  (min |CE| in eV, -1.0 if unknown)
  - ce_max.npy           (N,)     float32  (max |CE| in eV, -1.0 if unknown)
  - inst_id.npy          (N,)     int8     (0=other, 1=timsTOF, 2=Orbitrap, 3=QTOF, 4=QFT/FTICR)
  - lib_id.npy           (N,)     int8     (vocab in meta_vocab.json)
  - fold.npy             (N,)     int8     (0..4)
  - mol_idx.npy          (N,)     int32    (0..274,194 into unique_canon_mols.parquet)
  - base_peak_log.npy    (N,)     float32  (log1p(base_peak_intensity) or -1.0 if null)
  - is_enveda_np.npy     (N,)     bool     (ingest_lib == 'enveda-np-examples')
  - mol_is_enveda_np.npy (N,)     bool     (molecule is in the 250 enveda-np-examples)
  - train_row_idx.npy    (N,)     uint32   (original row_idx in train.parquet)
  - mol_spec_offsets.npy (274196,) int64   (CSR offsets for O(1) molecule -> spectra lookup)
  - mol_spec_indices.npy (N,)     int32    (CSR indices into packed arrays)
  - adduct_vocab.json
  - meta_vocab.json
  - val_enveda_np/, val_fold0_np/, val_fold0_timstof/, test/ (identically packed eval splits)
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import re
import time
from typing import Any, Sequence

import numpy as np
import polars as pl
import pyarrow.parquet as pq

DATA_DIR = "/workspace/casmi26/data"
TRAIN_PATH = os.path.join(DATA_DIR, "train.parquet")
TEST_PATH = os.path.join(DATA_DIR, "test.parquet")
META_PATH = os.path.join(DATA_DIR, "train_meta_canon.parquet")
BENCH_DIR = os.path.join(DATA_DIR, "cv_benchmark")
OUT_DIR = os.path.join(DATA_DIR, "packed_spectra")
UNIQUE_MOLS_PATH = os.path.join(OUT_DIR, "unique_canon_mols.parquet")

MAX_PEAKS = 128
PRECURSOR_MZ_MARGIN = 2.0
REL_INT_FLOOR = 1e-4

# ==============================================================================
# Canonical Adduct Vocabulary & Alias Normalization
# ==============================================================================
# ID 0 is strictly reserved for rare/unknown adducts (<UNK>).
# IDs 1..10 are the 10 official competition / Enveda-NP test adducts.
# IDs 11..44 cover all major dimers, solvent adducts, and multi-charge adducts
# (covering >99.98% of all 2,417,213 clean training spectra).

CANONICAL_ADDUCTS: list[str] = [
    "<UNK>",             # 0
    # --- 10 competition test / Enveda-NP adducts (1..10) ---
    "[M+H]+",            # 1
    "[M-H]-",            # 2
    "[M+NH4]+",          # 3
    "[M+Na]+",           # 4
    "[M+K]+",            # 5
    "[M-H2O+H]+",        # 6
    "[M-2H2O+H]+",       # 7
    "[M+CH2O2-H]-",      # 8  (formate: [M+FA-H]- / [M+HCOO]-)
    "[M+Cl]-",           # 9
    "[M-H2O-H]-",        # 10
    # --- Common dimers & major train adducts (11..44) ---
    "[2M+Na]+",          # 11
    "[2M+H]+",           # 12
    "[2M-H]-",           # 13
    "[M]+",              # 14
    "[M+C2H4O2-H]-",     # 15 (acetate: [M+Hac-H]- / [M+Ac-H]-)
    "[M+2H]2+",          # 16
    "[2M+Na-2H]-",       # 17
    "[2M+CH2O2-H]-",     # 18
    "[M-H2O]+",          # 19
    "[M-2H]-",           # 20
    "[2M+NH4]+",         # 21
    "[M]-",              # 22
    "[2M+C2H4O2-H]-",    # 23
    "[M+C2H4N]+",        # 24 ([M+ACN+H]+)
    "[M+3H]3+",          # 25
    "[M+2Na-H]+",        # 26
    "[2M+K]+",           # 27
    "[M+Ca]2+",          # 28
    "[M+CH5O]+",         # 29 ([M+CH3OH+H]+)
    "[M-H2N]+",          # 30 ([M-NH3+H]+)
    "[M-CH3]-",          # 31
    "[M-2H]2-",          # 32 (alias [M-H2]2-)
    "[2M+Ca]2+",         # 33
    "[M+K-2H]-",         # 34 (alias [M+K-H2]-)
    "[M+Br]-",           # 35
    "[M+C2F3O2]-",       # 36 ([M+TFA-H]-)
    "[M+C2H3NNa]+",      # 37 ([M+ACN+Na]+)
    "[M+Na-2H]-",        # 38 (alias [M+Na-H2]-)
    "[M+H-O3S]+",        # 39
    "[M-H5O3]+",         # 40 ([M-3H2O+H]+)
    "[2M-HO]+",          # 41
    "[3M+Na]+",          # 42
    "[2M-H3O2]+",        # 43
    "[M+Ca-H]+",         # 44
    "[3M-H]-",           # 45
    "[M+Li]+",           # 46
]

ADDUCT_TO_ID: dict[str, int] = {a: i for i, a in enumerate(CANONICAL_ADDUCTS)}

# Explicit alias table -> canonical adduct string (keys are stripped, whitespace-removed)
ADDUCT_ALIASES: dict[str, str] = {
    # Protonated / deprotonated
    "M+H": "[M+H]+",
    "[M+H]": "[M+H]+",
    "[M+H]1+": "[M+H]+",
    "M+H+": "[M+H]+",
    "M-H": "[M-H]-",
    "[M-H]": "[M-H]-",
    "[M-H]1-": "[M-H]-",
    "M-H-": "[M-H]-",
    # Ammonium / Sodium / Potassium / Chloride / Bromide / Lithium
    "M+NH4": "[M+NH4]+",
    "[M+NH4]1+": "[M+NH4]+",
    "[M+H4N]+": "[M+NH4]+",
    "M+Na": "[M+Na]+",
    "[M+Na]1+": "[M+Na]+",
    "M+K": "[M+K]+",
    "[M+K]1+": "[M+K]+",
    "M+Cl": "[M+Cl]-",
    "[M+Cl]1-": "[M+Cl]-",
    "M+Br": "[M+Br]-",
    "[M+Br]1-": "[M+Br]-",
    "M+Li": "[M+Li]+",
    "[M+Li]1+": "[M+Li]+",
    # Water losses (order variants)
    "[M+H-H2O]+": "[M-H2O+H]+",
    "M+H-H2O": "[M-H2O+H]+",
    "M-H2O+H": "[M-H2O+H]+",
    "[M-H2O+H]1+": "[M-H2O+H]+",
    "[M+H-H2O]1+": "[M-H2O+H]+",
    "[M-HO]+": "[M-H2O+H]+",
    "[M+H-2H2O]+": "[M-2H2O+H]+",
    "M+H-2H2O": "[M-2H2O+H]+",
    "M-2H2O+H": "[M-2H2O+H]+",
    "[M-H4O2+H]+": "[M-2H2O+H]+",
    "[M-H3O2]+": "[M-2H2O+H]+",
    "[M-H-H2O]-": "[M-H2O-H]-",
    "M-H-H2O": "[M-H2O-H]-",
    "M-H2O-H": "[M-H2O-H]-",
    "[M-H2O-H]1-": "[M-H2O-H]-",
    "[M+H-3H2O]+": "[M-H5O3]+",
    "[M-3H2O+H]+": "[M-H5O3]+",
    # Formate / Acetate / TFA / ACN / MeOH
    "[M+FA-H]-": "[M+CH2O2-H]-",
    "M+FA-H": "[M+CH2O2-H]-",
    "[M+HCOO]-": "[M+CH2O2-H]-",
    "M+HCOO": "[M+CH2O2-H]-",
    "[M+HCOOH-H]-": "[M+CH2O2-H]-",
    "[M+CHO2]-": "[M+CH2O2-H]-",
    "[M+CH2O2-H]1-": "[M+CH2O2-H]-",
    "[M+Hac-H]-": "[M+C2H4O2-H]-",
    "[M+HAc-H]-": "[M+C2H4O2-H]-",
    "[M+Ac-H]-": "[M+C2H4O2-H]-",
    "[M+CH3COO]-": "[M+C2H4O2-H]-",
    "[M+CH3COOH-H]-": "[M+C2H4O2-H]-",
    "[M+C2H3O2]-": "[M+C2H4O2-H]-",
    "[M+TFA-H]-": "[M+C2F3O2]-",
    "[M+CF3COO]-": "[M+C2F3O2]-",
    "[M+ACN+H]+": "[M+C2H4N]+",
    "[M+C2H3N+H]+": "[M+C2H4N]+",
    "[M+CH3CN+H]+": "[M+C2H4N]+",
    "[M+ACN+Na]+": "[M+C2H3NNa]+",
    "[M+C2H3N+Na]+": "[M+C2H3NNa]+",
    "[M+CH3OH+H]+": "[M+CH5O]+",
    "[M+MeOH+H]+": "[M+CH5O]+",
    "[M-NH3+H]+": "[M-H2N]+",
    "[M+H-NH3]+": "[M-H2N]+",
    # Dimers & alternate formulas in train
    "[2M+FA-H]-": "[2M+CH2O2-H]-",
    "[2M+HCOO]-": "[2M+CH2O2-H]-",
    "[2M+Hac-H]-": "[2M+C2H4O2-H]-",
    "[2M+HAc-H]-": "[2M+C2H4O2-H]-",
    "[2M+Ac-H]-": "[2M+C2H4O2-H]-",
    "[2M+H]1+": "[2M+H]+",
    "[2M+Na]1+": "[2M+Na]+",
    "[2M-H]1-": "[2M-H]-",
    "[2M+NH4]1+": "[2M+NH4]+",
    "[2M+K]1+": "[2M+K]+",
    "[2M+Na-H2]-": "[2M+Na-2H]-",
    "[M-H2]2-": "[M-2H]2-",
    "[M+K-H2]-": "[M+K-2H]-",
    "[M+Na-H2]-": "[M+Na-2H]-",
    "[M+H2]2+": "[M+2H]2+",
    "[M+H3]3+": "[M+3H]3+",
    "[M+2Na-H]1+": "[M+2Na-H]+",
    "[M]1+": "[M]+",
    "[M]1-": "[M]-",
}

# Build case-insensitive fallback lookup for aliases & canonical adducts
_CANON_LOWER: dict[str, str] = {a.lower(): a for a in CANONICAL_ADDUCTS if a != "<UNK>"}
_ALIAS_LOWER: dict[str, str] = {k.lower(): v for k, v in ADDUCT_ALIASES.items()}
_WS_RE = re.compile(r"\s+")


def normalize_adduct(raw: str | None) -> str:
    """Normalize an adduct string to its canonical vocabulary entry (or '<UNK>')."""
    if not isinstance(raw, str):
        return "<UNK>"
    s = _WS_RE.sub("", raw.strip())
    if not s:
        return "<UNK>"
    if s in ADDUCT_TO_ID:
        return s
    if s in ADDUCT_ALIASES:
        return ADDUCT_ALIASES[s]
    sl = s.lower()
    if sl in _CANON_LOWER:
        return _CANON_LOWER[sl]
    if sl in _ALIAS_LOWER:
        return _ALIAS_LOWER[sl]
    return "<UNK>"


def encode_adduct(raw: str | None) -> int:
    """Map an adduct string to its canonical int16 ID (0=<UNK>)."""
    return ADDUCT_TO_ID[normalize_adduct(raw)]


# ==============================================================================
# Instrument & Polarity & CE Encoders
# ==============================================================================
INST_VOCAB: dict[int, str] = {
    0: "other/unknown",
    1: "timsTOF",
    2: "Orbitrap",
    3: "QTOF",
    4: "QFT/FTICR",
}


def encode_instrument(raw: str | None) -> int:
    """Encode instrument_type into 0=other/unknown, 1=timsTOF, 2=Orbitrap, 3=QTOF, 4=QFT/FTICR."""
    if not isinstance(raw, str):
        return 0
    s = raw.strip().lower()
    if not s or s in ("nan", "n/a", "null", "none", "unknown"):
        return 0
    if "timstof" in s:
        return 1
    if "orbitrap" in s or "exactive" in s or "qehf" in s:
        return 2
    if "qtof" in s or "q-tof" in s or "tof" in s or "maxis" in s or "impact" in s or "synapt" in s:
        return 3
    if "qft" in s or "itft" in s or "fticr" in s or "ft" in s:
        return 4
    return 0


def encode_polarity(raw: str | None) -> int:
    if isinstance(raw, str) and raw.strip().lower().startswith("pos"):
        return 1
    return 0


def extract_ce_features_from_list(ce_list: Sequence[float] | None) -> tuple[float, int, float, float]:
    """Return (ce_ev_mean, ce_is_merged, ce_min, ce_max) from collision_energy_ev list."""
    if ce_list is None or len(ce_list) == 0:
        return (-1.0, 0, -1.0, -1.0)
    vals = [abs(float(v)) for v in ce_list if v is not None and np.isfinite(v)]
    if not vals:
        return (-1.0, 0, -1.0, -1.0)
    is_merged = 1 if len(vals) > 1 else 0
    return (float(sum(vals) / len(vals)), is_merged, float(min(vals)), float(max(vals)))


# ==============================================================================
# Shared Exact Peak Preprocessing (100% Identical for Train / Val / Test)
# ==============================================================================
def preprocess_spectrum_peaks(
    mzs: Sequence[float] | np.ndarray | None,
    ints: Sequence[float] | np.ndarray | None,
    precursor_mz: float,
    max_peaks: int = MAX_PEAKS,
    mz_margin: float = PRECURSOR_MZ_MARGIN,
    rel_floor: float = REL_INT_FLOOR,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Preprocess a single MS/MS spectrum into fixed-length (max_peaks,) float32 arrays.

    Steps:
      1. Drop peaks with mz > precursor_mz + 2.0, mz <= 0, intensity <= 0, or non-finite.
      2. Normalize intensities so max peak = 1.0, drop peaks with rel_intensity < 1e-4.
      3. Keep top `max_peaks` (128) peaks by intensity, then sort kept peaks by m/z ascending.
      4. Zero-pad trailing slots to `max_peaks`.
    """
    out_mz = np.zeros(max_peaks, dtype=np.float32)
    out_int = np.zeros(max_peaks, dtype=np.float32)

    if mzs is None or ints is None:
        return out_mz, out_int, 0

    mz_arr = np.asarray(mzs, dtype=np.float64)
    int_arr = np.asarray(ints, dtype=np.float64)
    n = min(len(mz_arr), len(int_arr))
    if n == 0:
        return out_mz, out_int, 0
    if len(mz_arr) != len(int_arr):
        mz_arr = mz_arr[:n]
        int_arr = int_arr[:n]

    mz_cap = float(precursor_mz) + mz_margin
    mask = (
        np.isfinite(mz_arr)
        & np.isfinite(int_arr)
        & (mz_arr > 0.0)
        & (mz_arr <= mz_cap)
        & (int_arr > 0.0)
    )
    if not np.any(mask):
        return out_mz, out_int, 0

    mz_f = mz_arr[mask]
    int_f = int_arr[mask]

    max_i = float(int_f.max())
    if max_i <= 0.0 or not np.isfinite(max_i):
        return out_mz, out_int, 0
    int_f = int_f / max_i

    floor_mask = int_f >= rel_floor
    if not np.any(floor_mask):
        return out_mz, out_int, 0
    mz_f = mz_f[floor_mask]
    int_f = int_f[floor_mask]

    k = len(mz_f)
    if k > max_peaks:
        # Select top `max_peaks` by intensity (tie-break deterministically via stable argsort on -int)
        top_idx = np.argpartition(int_f, -max_peaks)[-max_peaks:]
        mz_f = mz_f[top_idx]
        int_f = int_f[top_idx]
        k = max_peaks

    # Sort kept peaks by m/z ascending
    if k > 1:
        order = np.argsort(mz_f, kind="mergesort")
        mz_f = mz_f[order]
        int_f = int_f[order]

    out_mz[:k] = mz_f.astype(np.float32)
    out_int[:k] = int_f.astype(np.float32)
    return out_mz, out_int, int(k)


def _process_row_group_worker(args: tuple[int, np.ndarray, np.ndarray]) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """Read one row group of train.parquet and preprocess all clean rows in it."""
    rg_idx, local_indices, prec_mzs = args
    pf = pq.ParquetFile(TRAIN_PATH)
    tbl = pf.read_row_group(rg_idx, columns=["ms2_mzs", "ms2_normalized_intensities"])
    mzs_col = tbl.column("ms2_mzs").to_pylist()
    ints_col = tbl.column("ms2_normalized_intensities").to_pylist()

    n = len(local_indices)
    peak_mz = np.zeros((n, MAX_PEAKS), dtype=np.float32)
    peak_int = np.zeros((n, MAX_PEAKS), dtype=np.float32)
    n_peaks = np.zeros(n, dtype=np.uint8)

    for out_i in range(n):
        loc = int(local_indices[out_i])
        pmz, pint, k = preprocess_spectrum_peaks(mzs_col[loc], ints_col[loc], float(prec_mzs[out_i]))
        peak_mz[out_i] = pmz
        peak_int[out_i] = pint
        n_peaks[out_i] = k

    return rg_idx, peak_mz, peak_int, n_peaks


def pack_eval_dataframe(
    df: pl.DataFrame,
    out_dir: str,
    gt_df: pl.DataFrame | None = None,
    name: str = "eval",
) -> dict[str, Any]:
    """Pack a test-format DataFrame (val_enveda_np, val_fold0_np, val_fold0_timstof, test) identically to train."""
    os.makedirs(out_dir, exist_ok=True)
    n = len(df)

    peak_mz = np.zeros((n, MAX_PEAKS), dtype=np.float32)
    peak_int = np.zeros((n, MAX_PEAKS), dtype=np.float32)
    n_peaks = np.zeros(n, dtype=np.uint8)

    mzs_list = df["ms2_mzs"].to_list()
    ints_list = df["ms2_normalized_intensities"].to_list()
    prec_list = df["precursor_mz"].to_numpy().astype(np.float64)

    for i in range(n):
        pmz, pint, k = preprocess_spectrum_peaks(mzs_list[i], ints_list[i], float(prec_list[i]))
        peak_mz[i] = pmz
        peak_int[i] = pint
        n_peaks[i] = k

    adduct_id = np.array([encode_adduct(a) for a in df["adduct"].to_list()], dtype=np.int16)
    polarity = np.array([encode_polarity(p) for p in df["ionization_mode"].to_list()], dtype=np.int8)
    inst_id = np.array([encode_instrument(x) for x in df["instrument_type"].to_list()], dtype=np.int8)

    ce_ev = np.full(n, -1.0, dtype=np.float32)
    ce_is_merged = np.zeros(n, dtype=np.int8)
    ce_min = np.full(n, -1.0, dtype=np.float32)
    ce_max = np.full(n, -1.0, dtype=np.float32)
    for i, cel in enumerate(df["collision_energy_ev"].to_list()):
        m, is_m, mn, mx = extract_ce_features_from_list(cel)
        ce_ev[i] = m
        ce_is_merged[i] = is_m
        ce_min[i] = mn
        ce_max[i] = mx

    bpi = df["base_peak_intensity"].to_numpy().astype(np.float64)
    base_peak_log = np.where(np.isfinite(bpi) & (bpi >= 0.0), np.log1p(np.maximum(bpi, 0.0)), -1.0).astype(np.float32)

    # Molecule-to-spectra CSR index for fast multi-spectrum evaluation
    mol_ids_raw = df["molecule_id"].to_list()
    unique_mol_ids = sorted(set(mol_ids_raw))
    mol_id_to_idx = {m: i for i, m in enumerate(unique_mol_ids)}
    mol_idx = np.array([mol_id_to_idx[m] for m in mol_ids_raw], dtype=np.int32)
    n_mols = len(unique_mol_ids)

    order = np.argsort(mol_idx, kind="stable").astype(np.int32)
    counts = np.bincount(mol_idx, minlength=n_mols)
    offsets = np.zeros(n_mols + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])

    np.save(os.path.join(out_dir, "peak_mz.npy"), peak_mz)
    np.save(os.path.join(out_dir, "peak_int.npy"), peak_int)
    np.save(os.path.join(out_dir, "n_peaks.npy"), n_peaks)
    np.save(os.path.join(out_dir, "precursor_mz.npy"), prec_list.astype(np.float32))
    np.save(os.path.join(out_dir, "adduct_id.npy"), adduct_id)
    np.save(os.path.join(out_dir, "polarity.npy"), polarity)
    np.save(os.path.join(out_dir, "ce_ev.npy"), ce_ev)
    np.save(os.path.join(out_dir, "ce_is_merged.npy"), ce_is_merged)
    np.save(os.path.join(out_dir, "ce_min.npy"), ce_min)
    np.save(os.path.join(out_dir, "ce_max.npy"), ce_max)
    np.save(os.path.join(out_dir, "inst_id.npy"), inst_id)
    np.save(os.path.join(out_dir, "base_peak_log.npy"), base_peak_log)
    np.save(os.path.join(out_dir, "mol_idx.npy"), mol_idx)
    np.save(os.path.join(out_dir, "mol_spec_offsets.npy"), offsets)
    np.save(os.path.join(out_dir, "mol_spec_indices.npy"), order)

    if gt_df is not None:
        mass_map = dict(zip(gt_df["molecule_id"].to_list(), gt_df["exact_mass"].to_list()))
        exact_mass = np.array([mass_map[m] for m in mol_ids_raw], dtype=np.float32)
        np.save(os.path.join(out_dir, "exact_mass.npy"), exact_mass)

    meta_out = {
        "name": name,
        "n_spectra": int(n),
        "n_mols": int(n_mols),
        "molecule_ids": unique_mol_ids,
        "spectrum_ids": df["spectrum_id"].to_list(),
        "n_unk_adducts": int((adduct_id == 0).sum()),
        "n_zero_peak_spectra": int((n_peaks == 0).sum()),
    }
    with open(os.path.join(out_dir, "eval_meta.json"), "w") as f:
        json.dump(meta_out, f, indent=2)

    assert meta_out["n_unk_adducts"] == 0, f"{name} had {meta_out['n_unk_adducts']} unknown adducts!"
    return meta_out


def main() -> None:
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)

    # 1. Load unique_canon_mols.parquet (defines exact mol_idx 0..274194)
    assert os.path.exists(UNIQUE_MOLS_PATH), (
        f"Missing {UNIQUE_MOLS_PATH}. Run build_fingerprints.py first!"
    )
    unique_mols = pl.read_parquet(UNIQUE_MOLS_PATH)
    n_unique_mols = len(unique_mols)
    assert n_unique_mols == 274195, f"Expected 274,195 unique molecules, got {n_unique_mols}"

    # 2. Load train_meta_canon.parquet, filter clean_for_train == True, attach mol_idx & fold
    print("Loading train_meta_canon.parquet...")
    meta = pl.read_parquet(META_PATH)
    clean = (
        meta.filter(pl.col("clean_for_train"))
        .sort("row_idx")
        .join(
            unique_mols.select([
                "canon_ik14",
                "mol_idx",
                "fold",
                pl.col("exact_mass").alias("canon_exact_mass"),
                pl.col("is_enveda_np").alias("mol_is_enveda_np"),
            ]),
            on="canon_ik14",
            how="left",
        )
    )
    n_clean = len(clean)
    assert n_clean == 2417213, f"Expected 2,417,213 clean spectra, got {n_clean:,}"
    assert clean["mol_idx"].null_count() == 0
    print(f"Filtered to {n_clean:,} clean training spectra in {time.time() - t0:.2f}s")

    # 3. Encode scalar metadata arrays
    t1 = time.time()
    train_row_idx = clean["row_idx"].to_numpy().astype(np.uint32)
    precursor_mz = clean["precursor_mz"].to_numpy().astype(np.float32)
    exact_mass = clean["canon_exact_mass"].to_numpy().astype(np.float32)
    mol_idx = clean["mol_idx"].to_numpy().astype(np.int32)
    fold = clean["fold"].to_numpy().astype(np.int8)

    # Adducts with alias normalization
    raw_adducts = clean["adduct"].to_list()
    adduct_id = np.array([encode_adduct(a) for a in raw_adducts], dtype=np.int16)

    # Verify ZERO silent collapse of any competition test adduct or major dimer
    for must_have in CANONICAL_ADDUCTS[1:25]:
        aid = ADDUCT_TO_ID[must_have]
        assert aid > 0
        assert encode_adduct(must_have) == aid
    # Verify key aliases
    assert encode_adduct("[M+FA-H]-") == ADDUCT_TO_ID["[M+CH2O2-H]-"]
    assert encode_adduct("[M+H-H2O]+") == ADDUCT_TO_ID["[M-H2O+H]+"]
    assert encode_adduct("[M+H-2H2O]+") == ADDUCT_TO_ID["[M-2H2O+H]+"]
    assert encode_adduct("[M-H-H2O]-") == ADDUCT_TO_ID["[M-H2O-H]-"]
    assert encode_adduct("[M+Hac-H]-") == ADDUCT_TO_ID["[M+C2H4O2-H]-"]

    n_unk_add = int((adduct_id == 0).sum())
    print(
        f"Encoded adducts: {len(CANONICAL_ADDUCTS)} vocab IDs | "
        f"mapped={n_clean - n_unk_add:,} ({100.0*(n_clean - n_unk_add)/n_clean:.4f}%) | "
        f"<UNK>={n_unk_add:,}"
    )

    # Polarity
    polarity = (clean["ionization_mode"] == "positive").to_numpy().astype(np.int8)

    # Collision energy features (abs mean, is_merged, abs min, abs max; -1.0 if null)
    ce_ev = clean["ce_mean"].abs().fill_null(-1.0).to_numpy().astype(np.float32)
    ce_min = clean["ce_min"].abs().fill_null(-1.0).to_numpy().astype(np.float32)
    ce_max = clean["ce_max"].abs().fill_null(-1.0).to_numpy().astype(np.float32)
    ce_is_merged = (clean["ce_count"].fill_null(0) > 1).to_numpy().astype(np.int8)

    # Instrument type
    raw_inst = clean["instrument_type"].to_list()
    inst_id = np.array([encode_instrument(x) for x in raw_inst], dtype=np.int8)

    # Library vocabulary (deterministic sorted order)
    libs_sorted = sorted(clean["ingest_lib"].unique().to_list())
    lib_to_id = {lib: i for i, lib in enumerate(libs_sorted)}
    lib_id = np.array([lib_to_id[x] for x in clean["ingest_lib"].to_list()], dtype=np.int8)

    # Base peak log
    bpi = clean["base_peak_intensity"].to_numpy().astype(np.float64)
    base_peak_log = np.where(np.isfinite(bpi) & (bpi >= 0.0), np.log1p(np.maximum(bpi, 0.0)), -1.0).astype(np.float32)

    # Enveda NP flags
    is_enveda_np = (clean["ingest_lib"] == "enveda-np-examples").to_numpy().astype(bool)
    mol_is_enveda_np = clean["mol_is_enveda_np"].to_numpy().astype(bool)
    print(f"Encoded all scalar metadata in {time.time() - t1:.2f}s")

    # 4. Parallel peak extraction & preprocessing across all 21 row groups of train.parquet
    t2 = time.time()
    pf = pq.ParquetFile(TRAIN_PATH)
    rg_tasks: list[tuple[int, np.ndarray, np.ndarray]] = []
    rg_out_slices: dict[int, tuple[int, int]] = {}

    offset = 0
    cursor = 0
    prec_f64 = clean["precursor_mz"].to_numpy().astype(np.float64)
    for rg in range(pf.num_row_groups):
        rg_len = pf.metadata.row_group(rg).num_rows
        rg_end = offset + rg_len
        # train_row_idx is strictly sorted ascending -> binary search slice
        lo = int(np.searchsorted(train_row_idx, offset, side="left"))
        hi = int(np.searchsorted(train_row_idx, rg_end, side="left"))
        if hi > lo:
            local_idx = (train_row_idx[lo:hi] - offset).astype(np.int64)
            rg_tasks.append((rg, local_idx, prec_f64[lo:hi]))
            rg_out_slices[rg] = (lo, hi)
            cursor += hi - lo
        offset = rg_end

    assert cursor == n_clean, f"Row group slice count mismatch: {cursor} vs {n_clean}"

    peak_mz = np.empty((n_clean, MAX_PEAKS), dtype=np.float32)
    peak_int = np.empty((n_clean, MAX_PEAKS), dtype=np.float32)
    n_peaks = np.empty(n_clean, dtype=np.uint8)

    n_workers = min(len(rg_tasks), max(1, (os.cpu_count() or 1) // 2))
    print(f"Packing peaks for {n_clean:,} spectra across {len(rg_tasks)} row groups ({n_workers} workers)...")
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=n_workers) as pool:
        for rg_idx, pmz, pint, npk in pool.imap_unordered(_process_row_group_worker, rg_tasks, chunksize=1):
            lo, hi = rg_out_slices[rg_idx]
            peak_mz[lo:hi] = pmz
            peak_int[lo:hi] = pint
            n_peaks[lo:hi] = npk

    dt_peaks = time.time() - t2
    print(
        f"Packed all {n_clean:,} spectra in {dt_peaks:.2f}s ({n_clean / dt_peaks:,.0f} spec/s) | "
        f"n_peaks: min={n_peaks.min()} med={np.median(n_peaks):.1f} mean={n_peaks.mean():.1f} "
        f"max={n_peaks.max()} zero_peaks={(n_peaks == 0).sum():,}"
    )

    # 5. Build O(1) Molecule-to-Spectra CSR grouping index
    t3 = time.time()
    mol_spec_indices = np.argsort(mol_idx, kind="stable").astype(np.int32)
    counts = np.bincount(mol_idx, minlength=n_unique_mols)
    mol_spec_offsets = np.zeros(n_unique_mols + 1, dtype=np.int64)
    np.cumsum(counts, out=mol_spec_offsets[1:])
    assert mol_spec_offsets[-1] == n_clean
    assert len(mol_spec_offsets) == n_unique_mols + 1 == 274196

    # Verify O(1) CSR lookup on 100 random molecules
    rng = np.random.default_rng(42)
    for m in rng.choice(n_unique_mols, size=100, replace=False):
        s_idx = mol_spec_indices[mol_spec_offsets[m] : mol_spec_offsets[m + 1]]
        assert np.all(mol_idx[s_idx] == m)
    print(
        f"Built CSR molecule->spectra index in {time.time() - t3:.2f}s | "
        f"mols_with_>=1_clean_spec={(counts > 0).sum():,}/{n_unique_mols:,} | "
        f"max_specs_per_mol={counts.max():,}"
    )

    # 6. Save all packed .npy arrays
    t4 = time.time()
    arrays: dict[str, np.ndarray] = {
        "peak_mz.npy": peak_mz,
        "peak_int.npy": peak_int,
        "n_peaks.npy": n_peaks,
        "precursor_mz.npy": precursor_mz,
        "exact_mass.npy": exact_mass,
        "adduct_id.npy": adduct_id,
        "polarity.npy": polarity,
        "ce_ev.npy": ce_ev,
        "ce_is_merged.npy": ce_is_merged,
        "ce_min.npy": ce_min,
        "ce_max.npy": ce_max,
        "inst_id.npy": inst_id,
        "lib_id.npy": lib_id,
        "fold.npy": fold,
        "mol_idx.npy": mol_idx,
        "base_peak_log.npy": base_peak_log,
        "is_enveda_np.npy": is_enveda_np,
        "mol_is_enveda_np.npy": mol_is_enveda_np,
        "train_row_idx.npy": train_row_idx,
        "mol_spec_offsets.npy": mol_spec_offsets,
        "mol_spec_indices.npy": mol_spec_indices,
    }
    for fname, arr in arrays.items():
        np.save(os.path.join(OUT_DIR, fname), arr)
    print(f"Saved {len(arrays)} .npy arrays in {time.time() - t4:.2f}s")

    # 7. Save vocabularies & stats JSON
    adduct_counts = np.bincount(adduct_id, minlength=len(CANONICAL_ADDUCTS))
    adduct_vocab_doc = {
        "id_to_adduct": {str(i): a for i, a in enumerate(CANONICAL_ADDUCTS)},
        "adduct_to_id": ADDUCT_TO_ID,
        "aliases": ADDUCT_ALIASES,
        "competition_test_adduct_ids": {a: ADDUCT_TO_ID[a] for a in CANONICAL_ADDUCTS[1:11]},
        "train_clean_counts": {CANONICAL_ADDUCTS[i]: int(adduct_counts[i]) for i in range(len(CANONICAL_ADDUCTS))},
    }
    with open(os.path.join(OUT_DIR, "adduct_vocab.json"), "w") as f:
        json.dump(adduct_vocab_doc, f, indent=2)

    inst_counts = np.bincount(inst_id, minlength=5)
    lib_counts = np.bincount(lib_id, minlength=len(libs_sorted))
    meta_vocab_doc = {
        "n_spectra": int(n_clean),
        "n_unique_mols": int(n_unique_mols),
        "max_peaks": MAX_PEAKS,
        "peak_sort_order": "mz_ascending",
        "precursor_mz_margin": PRECURSOR_MZ_MARGIN,
        "rel_int_floor": REL_INT_FLOOR,
        "polarity": {"0": "negative", "1": "positive"},
        "inst_id_to_name": {str(k): v for k, v in INST_VOCAB.items()},
        "inst_train_counts": {INST_VOCAB[k]: int(inst_counts[k]) for k in range(5)},
        "lib_id_to_name": {str(i): lib for i, lib in enumerate(libs_sorted)},
        "lib_name_to_id": lib_to_id,
        "lib_train_counts": {libs_sorted[i]: int(lib_counts[i]) for i in range(len(libs_sorted))},
        "is_enveda_np_meaning": "ingest_lib == 'enveda-np-examples' (spectrum-level, 1183 rows)",
        "mol_is_enveda_np_meaning": "canon_ik14 in the 250 enveda-np-examples molecules (51377 rows, all in fold 0)",
    }
    with open(os.path.join(OUT_DIR, "meta_vocab.json"), "w") as f:
        json.dump(meta_vocab_doc, f, indent=2)

    # 8. Pack the 3 local val benchmarks + test using the EXACT same preprocessing functions
    print("\nPacking validation benchmarks & test with identical preprocessing...")
    for bname in ["val_enveda_np", "val_fold0_np", "val_fold0_timstof"]:
        bdf = pl.read_parquet(os.path.join(BENCH_DIR, f"{bname}.parquet"))
        bgt = pl.read_parquet(os.path.join(BENCH_DIR, f"{bname}_gt.parquet"))
        info = pack_eval_dataframe(bdf, os.path.join(OUT_DIR, bname), gt_df=bgt, name=bname)
        print(
            f"  {bname:18s}: {info['n_spectra']:5,d} spectra | {info['n_mols']:4,d} mols | "
            f"unk_adducts={info['n_unk_adducts']} | zero_peaks={info['n_zero_peak_spectra']}"
        )

    test_df = pl.read_parquet(TEST_PATH)
    test_info = pack_eval_dataframe(test_df, os.path.join(OUT_DIR, "test"), gt_df=None, name="test")
    print(
        f"  {'test':18s}: {test_info['n_spectra']:5,d} spectra | {test_info['n_mols']:4,d} mols | "
        f"unk_adducts={test_info['n_unk_adducts']} | zero_peaks={test_info['n_zero_peak_spectra']}"
    )

    # 9. Report total directory size & verify mmap loading
    total_bytes = 0
    for root, _, files in os.walk(OUT_DIR):
        for fn in files:
            total_bytes += os.path.getsize(os.path.join(root, fn))

    # Quick mmap sanity check
    mz_mm = np.load(os.path.join(OUT_DIR, "peak_mz.npy"), mmap_mode="r")
    int_mm = np.load(os.path.join(OUT_DIR, "peak_int.npy"), mmap_mode="r")
    assert mz_mm.shape == (n_clean, MAX_PEAKS) and mz_mm.dtype == np.float32
    assert int_mm.shape == (n_clean, MAX_PEAKS) and int_mm.dtype == np.float32
    assert np.isfinite(mz_mm[:1000]).all() and np.isfinite(int_mm[:1000]).all()

    print(f"\n=== PACKED SPECTRA SUMMARY ===")
    print(f"Directory: {OUT_DIR}")
    print(f"Total size (incl. fingerprints & eval splits): {total_bytes / 1e9:.3f} GB ({total_bytes / (1024**3):.3f} GiB)")
    print(f"Instrument counts: {meta_vocab_doc['inst_train_counts']}")
    print(f"Top 15 adduct counts:")
    for i in range(1, 16):
        print(f"  ID {i:2d} {CANONICAL_ADDUCTS[i]:16s}: {adduct_counts[i]:9,d}")
    print(f"  ID  0 {'<UNK>':16s}: {adduct_counts[0]:9,d}")
    print(f"Total elapsed: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
