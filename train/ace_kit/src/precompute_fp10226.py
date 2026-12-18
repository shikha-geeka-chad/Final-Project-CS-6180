#!/usr/bin/env python3
"""Precompute exact 10,226-bit packed fingerprints for candidate_catalog & packed_spectra.

Outputs:
  - /workspace/casmi26/data/cv_benchmark/cand_fp10226_packed.npy  (712405, 1279) uint8
  - /workspace/casmi26/data/packed_spectra/fp10226_packed.npy      (274195, 1279) uint8
  - /workspace/casmi26/data/packed_spectra/mol_bit_freqs_10226.npy (10226,)      float32 (fold != 0)
  - /workspace/casmi26/data/packed_spectra/fp10226_spec.json       metadata + block stats
"""

from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import polars as pl
import rdkit

sys.path.insert(0, "/workspace/casmi26/src")
from fp_10226_spec import (
    EXPECTED_RDKIT_VERSION,
    FP_BITORDER,
    FP_BLOCKS,
    FP_BITS_SHA256,
    FP_PACKED_BYTES,
    FP_SELECTED_BITS,
    compute_fp_10226_batch,
    load_fp_bits,
    unpack_fp_10226,
)

PACKED_DIR = "/workspace/casmi26/data/packed_spectra"
BENCH_DIR = "/workspace/casmi26/data/cv_benchmark"


def main() -> None:
    t0 = time.time()
    assert rdkit.__version__ == EXPECTED_RDKIT_VERSION, (
        f"Expected RDKit {EXPECTED_RDKIT_VERSION}, got {rdkit.__version__}"
    )
    fp_bits = load_fp_bits(verify_sha256=True)

    cat = pl.read_parquet(
        os.path.join(BENCH_DIR, "candidate_catalog.parquet"),
        columns=["cand_idx", "canon_ik14", "canon_smiles"],
    )
    um = pl.read_parquet(
        os.path.join(PACKED_DIR, "unique_canon_mols.parquet"),
        columns=["mol_idx", "canon_ik14", "canon_smiles", "fold", "n_clean_spectra"],
    )

    assert np.array_equal(cat["cand_idx"].to_numpy(), np.arange(len(cat)))
    assert np.array_equal(um["mol_idx"].to_numpy(), np.arange(len(um)))

    cat_iks = cat["canon_ik14"].to_list()
    cat_smis = cat["canon_smiles"].to_list()
    ik_to_cat = {ik: i for i, ik in enumerate(cat_iks)}

    um_iks = um["canon_ik14"].to_list()
    um_smis = um["canon_smiles"].to_list()
    um_to_cat = np.empty(len(um), dtype=np.int64)
    for i, (ik, smi) in enumerate(zip(um_iks, um_smis)):
        ci = ik_to_cat[ik]
        assert cat_smis[ci] == smi, f"SMILES mismatch at mol_idx={i}, ik={ik}"
        um_to_cat[i] = ci

    n_cand = len(cat_smis)
    n_workers = 32
    print(
        f"[fp10226] Computing {n_cand:,} candidate_catalog 10,226-bit FPs "
        f"(n_workers={n_workers}, RDKit {rdkit.__version__})...",
        flush=True,
    )
    cand_packed, valid = compute_fp_10226_batch(
        cat_smis, fp_bits=fp_bits, n_workers=n_workers, chunksize=2048
    )
    dt_comp = time.time() - t0
    n_invalid = int((~valid).sum())
    row_sums_bytes = cand_packed.sum(axis=1)
    n_zero_rows = int((row_sums_bytes == 0).sum())
    print(
        f"[fp10226] Done in {dt_comp:.1f}s ({n_cand / max(dt_comp, 1e-6):.0f} mol/s) | "
        f"shape={cand_packed.shape}, valid={int(valid.sum()):,}/{n_cand:,}, "
        f"invalid={n_invalid}, zero_rows={n_zero_rows}",
        flush=True,
    )
    assert int((cand_packed[valid].sum(axis=1) == 0).sum()) == 0, (
        "Found all-zero FP row for a valid SMILES in candidate_catalog!"
    )
    if n_invalid > 0:
        bad_idx = np.where(~valid)[0].tolist()
        print(f"[fp10226] Note: {n_invalid} unparseable COCONUT SMILES in catalog: {bad_idx}", flush=True)

    # Verify trailing 6 padding bits are strictly zero
    assert int((cand_packed[:, -1] & 0x3F).max()) == 0, "Non-zero padding bits detected!"

    # Slice aligned train FPs for packed_spectra
    mol_valid = valid[um_to_cat]
    assert int((~mol_valid).sum()) == 0, f"Found {int((~mol_valid).sum())} invalid train SMILES!"
    mol_packed = np.ascontiguousarray(cand_packed[um_to_cat])
    assert mol_packed.shape == (len(um), FP_PACKED_BYTES)
    assert int((mol_packed.sum(axis=1) == 0).sum()) == 0, "Zero row in mol_packed!"

    # Compute bit frequencies on fold != 0 and n_clean_spectra > 0 (matching fp_spec.json)
    fold_arr = um["fold"].to_numpy()
    nclean_arr = um["n_clean_spectra"].to_numpy()
    bf_mask = (fold_arr != 0) & (nclean_arr > 0)
    bf_idxs = np.where(bf_mask)[0]

    bit_counts = np.zeros(FP_SELECTED_BITS, dtype=np.int64)
    bs = 16384
    for i0 in range(0, len(bf_idxs), bs):
        chunk = unpack_fp_10226(mol_packed[bf_idxs[i0 : i0 + bs]], dtype=np.uint8)
        bit_counts += chunk.sum(axis=0, dtype=np.int64)
    bit_freqs = (bit_counts / float(len(bf_idxs))).astype(np.float32)

    # Per-block stats
    block_stats = {}
    for bname, raw_len, r0, r1, s0, s1 in FP_BLOCKS:
        sub = bit_freqs[s0:s1]
        block_stats[bname] = {
            "start": s0,
            "end": s1,
            "n_bits": s1 - s0,
            "mean_on_frac": round(float(sub.mean()), 6),
            "min_on_frac": round(float(sub.min()), 6),
            "max_on_frac": round(float(sub.max()), 6),
            "nonzero_bits": int((sub > 0).sum()),
        }

    # Atomic saves
    cand_out = os.path.join(BENCH_DIR, "cand_fp10226_packed.npy")
    mol_out = os.path.join(PACKED_DIR, "fp10226_packed.npy")
    bf_out = os.path.join(PACKED_DIR, "mol_bit_freqs_10226.npy")
    spec_out = os.path.join(PACKED_DIR, "fp10226_spec.json")

    np.save(cand_out, cand_packed)
    np.save(mol_out, mol_packed)
    np.save(bf_out, bit_freqs)

    # Compute average active bits on train mols
    avg_on_bits = float(bit_freqs.sum())
    spec = {
        "rdkit_version": rdkit.__version__,
        "fp_bits_sha256": FP_BITS_SHA256,
        "total_bits": FP_SELECTED_BITS,
        "packed_bytes": FP_PACKED_BYTES,
        "bitorder": FP_BITORDER,
        "dtype": "uint8",
        "n_cand": n_cand,
        "n_train_mols": len(um),
        "n_invalid": n_invalid,
        "n_zero_rows": n_zero_rows,
        "bit_freq_source": "fold != 0 and n_clean_spectra > 0",
        "bit_freq_n_mols": int(len(bf_idxs)),
        "avg_active_bits_train": round(avg_on_bits, 2),
        "overall_mean_on_frac": round(float(bit_freqs.mean()), 6),
        "zero_freq_bits_train": int((bit_freqs == 0).sum()),
        "blocks": block_stats,
        "build_seconds": round(time.time() - t0, 2),
    }
    with open(spec_out, "w") as f:
        json.dump(spec, f, indent=2)

    print(
        f"[fp10226] Saved:\n"
        f"  {cand_out} ({os.path.getsize(cand_out) / 1e6:.1f} MB)\n"
        f"  {mol_out} ({os.path.getsize(mol_out) / 1e6:.1f} MB)\n"
        f"  {bf_out} ({os.path.getsize(bf_out) / 1e3:.1f} KB)\n"
        f"  avg_active_bits={avg_on_bits:.1f}/10226 | zero_freq_bits={spec['zero_freq_bits_train']} | "
        f"total={time.time() - t0:.1f}s",
        flush=True,
    )
    print(json.dumps(block_stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
