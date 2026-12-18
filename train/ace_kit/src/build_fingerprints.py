#!/usr/bin/env python3
"""Precompute 8,359-bit multi-paradigm RDKit 2026.03.3 fingerprints for all 274,195 unique canonical molecules.

Fingerprint layout (total = 8,359 bits -> packed uint8 shape (N, 1045), bitorder='big'):
  - [0, 4096):    Morgan radius=2, 4096 bits (rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096))
  - [4096, 6144): Morgan radius=3, 2048 bits (rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048))
  - [6144, 8192): RDKit topological path maxPath=6, 2048 bits (GetRDKitFPGenerator(maxPath=6, fpSize=2048))
  - [8192, 8359): MACCS keys, 167 bits (MACCSkeys.GenMACCSKeys)

Outputs in /workspace/casmi26/data/packed_spectra/:
  - unique_canon_mols.parquet (274,195 rows indexed by mol_idx 0..274194, sorted by canon_ik14)
  - mol_fp_packed.npy         (274195, 1045) uint8
  - mol_bit_freqs.npy         (8359,) float32 (computed on fold != 0 clean train molecules)
  - fp_spec.json              exact bit slices, generator params, RDKit version
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
from typing import Any, Sequence

import numpy as np
import polars as pl
import rdkit
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator

sys.path.insert(0, "/workspace/casmi26/src")
from metric import EXPECTED_RDKIT_VERSION

assert rdkit.__version__ == EXPECTED_RDKIT_VERSION, (
    f"Expected RDKit {EXPECTED_RDKIT_VERSION}, got {rdkit.__version__}"
)

DATA_DIR = "/workspace/casmi26/data"
OUT_DIR = os.path.join(DATA_DIR, "packed_spectra")
UNIQUE_MOLS_IN = os.path.join(DATA_DIR, "unique_mols_canon.parquet")
FOLD_ASSIGN_IN = os.path.join(DATA_DIR, "fold_assignments.parquet")

FP_TOTAL_BITS = 4096 + 2048 + 2048 + 167  # 8359
FP_PACKED_BYTES = (FP_TOTAL_BITS + 7) // 8  # 1045

FP_SPEC: dict[str, Any] = {
    "rdkit_version": EXPECTED_RDKIT_VERSION,
    "total_bits": FP_TOTAL_BITS,
    "packed_bytes": FP_PACKED_BYTES,
    "bitorder": "big",
    "dtype": "uint8",
    "slices": {
        "morgan_r2_4096": {"start": 0, "end": 4096, "n_bits": 4096, "radius": 2, "fpSize": 4096},
        "morgan_r3_2048": {"start": 4096, "end": 6144, "n_bits": 2048, "radius": 3, "fpSize": 2048},
        "rdkit_path6_2048": {"start": 6144, "end": 8192, "n_bits": 2048, "maxPath": 6, "fpSize": 2048},
        "maccs_167": {"start": 8192, "end": 8359, "n_bits": 167},
    },
}

# Per-worker generators
_MGEN_R2: Any = None
_MGEN_R3: Any = None
_RGEN_P6: Any = None


def _init_fp_worker() -> None:
    global _MGEN_R2, _MGEN_R3, _RGEN_P6
    RDLogger.DisableLog("rdApp.*")
    _MGEN_R2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    _MGEN_R3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048)
    _RGEN_P6 = rdFingerprintGenerator.GetRDKitFPGenerator(maxPath=6, fpSize=2048)


def _compute_single_fp_bits(smi: str) -> np.ndarray:
    """Compute the 8,359-bit uint8 (0/1) vector for a single SMILES."""
    bits = np.zeros(FP_TOTAL_BITS, dtype=np.uint8)
    if not isinstance(smi, str) or not smi:
        return bits
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return bits
    bits[0:4096] = _MGEN_R2.GetFingerprintAsNumPy(mol)
    bits[4096:6144] = _MGEN_R3.GetFingerprintAsNumPy(mol)
    bits[6144:8192] = _RGEN_P6.GetFingerprintAsNumPy(mol)
    maccs = MACCSkeys.GenMACCSKeys(mol)
    maccs_arr = np.zeros(167, dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(maccs, maccs_arr)
    bits[8192:8359] = maccs_arr
    return bits


def _worker_fp_chunk(items: list[tuple[int, str]]) -> tuple[np.ndarray, np.ndarray, int]:
    """Compute packed uint8 fingerprints for a chunk of (index, smiles)."""
    n = len(items)
    idxs = np.empty(n, dtype=np.int32)
    packed = np.empty((n, FP_PACKED_BYTES), dtype=np.uint8)
    n_failed = 0
    maccs_arr = np.zeros(167, dtype=np.uint8)
    bits = np.zeros(FP_TOTAL_BITS, dtype=np.uint8)

    mgen_r2 = _MGEN_R2
    mgen_r3 = _MGEN_R3
    rgen_p6 = _RGEN_P6

    for i, (idx, smi) in enumerate(items):
        idxs[i] = idx
        mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) and smi else None
        if mol is None:
            n_failed += 1
            packed[i].fill(0)
            continue
        bits[0:4096] = mgen_r2.GetFingerprintAsNumPy(mol)
        bits[4096:6144] = mgen_r3.GetFingerprintAsNumPy(mol)
        bits[6144:8192] = rgen_p6.GetFingerprintAsNumPy(mol)
        maccs = MACCSkeys.GenMACCSKeys(mol)
        DataStructs.ConvertToNumpyArray(maccs, maccs_arr)
        bits[8192:8359] = maccs_arr
        packed[i] = np.packbits(bits, bitorder="big")

    return idxs, packed, n_failed


def compute_fp_packed(
    smiles_list: Sequence[str],
    n_workers: int | None = None,
    chunksize: int = 512,
) -> tuple[np.ndarray, int]:
    """Compute packed (N, 1045) uint8 multi-paradigm fingerprints in parallel."""
    n = len(smiles_list)
    out = np.empty((n, FP_PACKED_BYTES), dtype=np.uint8)
    if n == 0:
        return out, 0

    if n_workers is None:
        n_workers = min(128, max(1, (os.cpu_count() or 1) * 2 // 3))

    if n_workers <= 1 or n < 1000:
        _init_fp_worker()
        _, pk, n_fail = _worker_fp_chunk(list(enumerate(smiles_list)))
        return pk, n_fail

    # LPT schedule: longest SMILES first so giant molecules run in parallel
    indexed = sorted(
        enumerate(smiles_list),
        key=lambda x: len(x[1]) if isinstance(x[1], str) else 0,
        reverse=True,
    )
    n_slow = min(n, n_workers * 8)
    chunks: list[list[tuple[int, str]]] = [
        indexed[i : i + 8] for i in range(0, n_slow, 8)
    ]
    rest = indexed[n_slow:]
    chunks.extend(rest[i : i + chunksize] for i in range(0, len(rest), chunksize))

    total_failed = 0
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=n_workers, initializer=_init_fp_worker) as pool:
        for idxs, pk, n_fail in pool.imap_unordered(_worker_fp_chunk, chunks, chunksize=1):
            out[idxs] = pk
            total_failed += n_fail
    return out, total_failed


def unpack_fp(packed: np.ndarray) -> np.ndarray:
    """Unpack (..., 1045) uint8 array into (..., 8359) uint8 {0, 1} bits."""
    return np.unpackbits(packed, axis=-1, count=FP_TOTAL_BITS, bitorder="big")


def build_unique_canon_mols() -> pl.DataFrame:
    """Collapse unique_mols_canon.parquet to exact 274,195 unique canon_ik14 aligned with fold_assignments."""
    um = pl.read_parquet(UNIQUE_MOLS_IN)
    fa = pl.read_parquet(FOLD_ASSIGN_IN).sort("canon_ik14")

    # Deterministic representative per canon_ik14: highest n_spectra, tie-break by canon_smiles ascending
    rep = (
        um.sort(["canon_ik14", "n_spectra", "canon_smiles"], descending=[False, True, False])
        .unique(subset=["canon_ik14"], keep="first", maintain_order=True)
        .select([
            "canon_ik14",
            "canon_smiles",
            "exact_mass",
            pl.col("mol_formula").alias("canon_formula"),
            "heavy_atom_formula",
            "num_heavy_atoms",
            "num_rings",
            "clogp",
            "qed",
        ])
    )

    mols = (
        fa.select([
            "canon_ik14",
            pl.col("fold").cast(pl.Int8),
            pl.col("is_np_library").alias("is_np_lib"),
            pl.col("is_enveda_np_250").alias("is_enveda_np"),
            "n_spectra",
            "n_clean_spectra",
        ])
        .join(rep, on="canon_ik14", how="left")
        .sort("canon_ik14")
        .with_row_index("mol_idx")
        .with_columns(pl.col("mol_idx").cast(pl.Int32))
        .select([
            "mol_idx",
            "canon_ik14",
            "canon_smiles",
            "exact_mass",
            "canon_formula",
            "heavy_atom_formula",
            "fold",
            "is_np_lib",
            "is_enveda_np",
            "n_spectra",
            "n_clean_spectra",
            "num_heavy_atoms",
            "num_rings",
            "clogp",
            "qed",
        ])
    )

    assert len(mols) == 274195, f"Expected 274,195 unique canon_ik14, got {len(mols)}"
    assert mols["canon_smiles"].null_count() == 0
    assert mols["canon_ik14"].n_unique() == 274195
    return mols


def main() -> None:
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"RDKit version: {rdkit.__version__} (verified == {EXPECTED_RDKIT_VERSION})")

    mols = build_unique_canon_mols()
    mols_out = os.path.join(OUT_DIR, "unique_canon_mols.parquet")
    mols.write_parquet(mols_out, compression="zstd")
    print(f"Saved {mols_out} ({len(mols):,} rows, {os.path.getsize(mols_out)/1e6:.2f} MB)")

    smiles_list = mols["canon_smiles"].to_list()
    n_workers = min(128, max(1, (os.cpu_count() or 1) * 2 // 3))
    print(f"Computing {FP_TOTAL_BITS}-bit fingerprints for {len(smiles_list):,} molecules with {n_workers} workers...")
    t1 = time.time()
    fp_packed, n_failed = compute_fp_packed(smiles_list, n_workers=n_workers, chunksize=512)
    dt_fp = time.time() - t1
    print(
        f"Computed fingerprints in {dt_fp:.2f}s ({len(smiles_list)/dt_fp:,.0f} mol/s) | "
        f"shape={fp_packed.shape} dtype={fp_packed.dtype} failed={n_failed}"
    )
    assert n_failed == 0, f"Unexpected RDKit parse failures: {n_failed}"

    fp_out = os.path.join(OUT_DIR, "mol_fp_packed.npy")
    np.save(fp_out, fp_packed)
    print(f"Saved {fp_out} ({os.path.getsize(fp_out)/1e6:.2f} MB)")

    # Compute per-bit positive frequency on fold != 0 clean train molecules (leak-free for fold-0 models)
    t2 = time.time()
    fold_arr = mols["fold"].to_numpy()
    clean_arr = mols["n_clean_spectra"].to_numpy() > 0
    train_mask = (fold_arr != 0) & clean_arr

    def _compute_bit_freqs(mask: np.ndarray) -> np.ndarray:
        idx = np.flatnonzero(mask)
        counts = np.zeros(FP_TOTAL_BITS, dtype=np.int64)
        bs = 16384
        for start in range(0, len(idx), bs):
            sub = unpack_fp(fp_packed[idx[start : start + bs]])
            counts += sub.sum(axis=0, dtype=np.int64)
        return (counts / float(len(idx))).astype(np.float32)

    bit_freqs_train = _compute_bit_freqs(train_mask)
    bit_freqs_all = _compute_bit_freqs(np.ones(len(mols), dtype=bool))
    max_diff = float(np.max(np.abs(bit_freqs_train - bit_freqs_all)))

    freqs_out = os.path.join(OUT_DIR, "mol_bit_freqs.npy")
    np.save(freqs_out, bit_freqs_train)
    print(
        f"Saved {freqs_out} in {time.time() - t2:.2f}s | "
        f"mean_freq={bit_freqs_train.mean():.5f} | "
        f"nonzero_bits={(bit_freqs_train > 0).sum()}/{FP_TOTAL_BITS} | "
        f"max_abs_diff(fold!=0 vs all)={max_diff:.6f}"
    )

    # Per-paradigm density summary
    spec_out = dict(FP_SPEC)
    spec_out["n_mols"] = int(len(mols))
    spec_out["bit_freq_source"] = "fold != 0 and n_clean_spectra > 0"
    spec_out["bit_freq_n_mols"] = int(train_mask.sum())
    spec_out["slice_mean_density"] = {}
    for name, sl in FP_SPEC["slices"].items():
        s, e = sl["start"], sl["end"]
        d = float(bit_freqs_train[s:e].mean())
        nz = int((bit_freqs_train[s:e] > 0).sum())
        spec_out["slice_mean_density"][name] = {"mean_on_frac": round(d, 6), "nonzero_bits": nz}
        print(f"  Slice {name:18s} [{s:4d}:{e:4d}]: mean_on={d:.5f}, nonzero_bits={nz}/{e-s}")

    spec_path = os.path.join(OUT_DIR, "fp_spec.json")
    with open(spec_path, "w") as f:
        json.dump(spec_out, f, indent=2)
    print(f"Saved {spec_path}")

    # Spot-check roundtrip unpack on 5 random molecules
    _init_fp_worker()
    rng = np.random.default_rng(42)
    for idx in rng.choice(len(mols), size=5, replace=False):
        expected = _compute_single_fp_bits(smiles_list[int(idx)])
        got = unpack_fp(fp_packed[int(idx)])
        assert np.array_equal(expected, got), f"Roundtrip mismatch at mol_idx={idx}!"
    print(f"Spot-check verified 5/5 exact bit-for-bit pack/unpack roundtrips. Total elapsed: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
