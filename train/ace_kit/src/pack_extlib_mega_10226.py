#!/usr/bin/env python3
"""Build strictly 0%-leak ExtLib-Mega-Clean 10,226-bit training pack (Fold-0 safe).

Outputs under /workspace/casmi26/data/packed_spectra/extlib_mega_10226/:
  - peak_mz.npy             (N, 64)   float32  (preprocess_spectrum_peaks, sorted m/z asc, zero-padded)
  - peak_int.npy            (N, 64)   float32  (max=1.0, rel_floor=1e-4, zero-padded)
  - n_peaks.npy             (N,)      uint8
  - precursor_mz.npy        (N,)      float32
  - exact_mass.npy          (N,)      float32
  - adduct_id.npy           (N,)      int16    (exact match to packed_spectra/adduct_vocab.json)
  - polarity.npy            (N,)      int8     (1=positive, 0=negative; exact match to packed_spectra)
  - ce_ev.npy               (N,)      float32  (-1.0 if unknown, else bin midpoint)
  - ce_is_merged.npy        (N,)      int8     (0)
  - ce_min.npy              (N,)      float32
  - ce_max.npy              (N,)      float32
  - source_bundle_id.npy    (N,)      int8
  - mol_idx.npy             (N,)      int32    (0..M-1 into unique_ext_mols.parquet)
  - mol_spec_offsets.npy    (M+1,)    int64    (CSR offsets)
  - mol_spec_indices.npy    (N,)      int32    (CSR spectrum indices)
  - fp10226_packed.npy      (M, 1279) uint8    (exact bitorder='big', fp_10226_spec.py)
  - mol_bit_freqs_10226.npy (10226,)  float32
  - unique_ext_mols.parquet (M rows)
  - pack_meta.json
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from collections import defaultdict
from typing import Any

import numpy as np
import polars as pl

sys.path.insert(0, "/workspace/casmi26/src")
from fp_10226_spec import (
    EXPECTED_RDKIT_VERSION,
    FP_BITS_SHA256,
    FP_PACKED_BYTES,
    FP_SELECTED_BITS,
    compute_fp_10226_batch,
    load_fp_bits,
)
from pack_spectra import (
    ADDUCT_TO_ID,
    encode_adduct,
    preprocess_spectrum_peaks,
)

PACKED_DIR = "/workspace/casmi26/data/packed_spectra"
BENCH_DIR = "/workspace/casmi26/data/cv_benchmark"
EXTLIB_PATH = "/workspace/casmi26/external/extlib_mega/extlib_mega_clean.parquet"
OUT_DIR = os.path.join(PACKED_DIR, "extlib_mega_10226")

EXT_MAX_PEAKS = 64
MAX_SPECS_PER_MOL = 16
N_WORKERS = 44

# ce_bin mapping from build_extlib_mega.py: -1=unknown, 0=<15, 1=15-30, 2=30-50, 3=>=50
CE_BIN_TO_EV = {
    -1: -1.0,
    0: 10.0,
    1: 22.5,
    2: 40.0,
    3: 65.0,
}

SOURCE_BUNDLES = [
    "gnps_cc0",
    "spectraverse_1.0.3",
    "taeyangg4",
    "open_msms",
    "massbank_2026_11",
    "samartalwar_mb",
    "zenodo_novel",
]
BUNDLE_TO_ID = {b: i for i, b in enumerate(SOURCE_BUNDLES)}


def encode_ext_adduct(raw: str | None) -> int:
    if raw == "[M+CH3CN+Na]+":
        return ADDUCT_TO_ID["[M+C2H3NNa]+"]
    return encode_adduct(raw)


def _select_capped_indices_for_mol(
    rows: list[tuple[int, int, int, int, int]],
    cap: int = MAX_SPECS_PER_MOL,
) -> list[int]:
    """Select up to `cap` diverse, richest spectra per canon_ik14.

    Each tuple in `rows` is: (row_idx, polarity_01, adduct_id, ce_bin, num_peaks).
    Preserves polarity balance (up to cap//2 neg + cap//2 pos, spilling unused quota
    to the other polarity) and maximizes (adduct_id, ce_bin) diversity before peak count.
    """
    if len(rows) <= cap:
        return [r[0] for r in rows]

    def _pick_from_pool(pool: list[tuple[int, int, int, int, int]], k: int) -> list[int]:
        if len(pool) <= k:
            return [r[0] for r in pool]
        # Group by (adduct_id, ce_bin), sort each bucket by num_peaks desc
        buckets: dict[tuple[int, int], list[tuple[int, int, int, int, int]]] = defaultdict(list)
        for r in pool:
            buckets[(r[2], r[3])].append(r)
        for bk in buckets:
            buckets[bk].sort(key=lambda x: (-x[4], x[0]))
        # Round-robin across buckets ordered by richest peak count first
        bkeys = sorted(buckets.keys(), key=lambda bk: (-buckets[bk][0][4], bk))
        picked: list[int] = []
        round_idx = 0
        while len(picked) < k:
            added_any = False
            for bk in bkeys:
                blist = buckets[bk]
                if round_idx < len(blist):
                    picked.append(blist[round_idx][0])
                    added_any = True
                    if len(picked) >= k:
                        break
            if not added_any:
                break
            round_idx += 1
        return picked

    neg_rows = [r for r in rows if r[1] == 0]
    pos_rows = [r for r in rows if r[1] == 1]

    if not neg_rows:
        return _pick_from_pool(pos_rows, cap)
    if not pos_rows:
        return _pick_from_pool(neg_rows, cap)

    half = cap // 2
    n_neg = min(len(neg_rows), half)
    n_pos = min(len(pos_rows), cap - n_neg)
    if n_neg + n_pos < cap:
        n_neg = min(len(neg_rows), cap - n_pos)

    return _pick_from_pool(neg_rows, n_neg) + _pick_from_pool(pos_rows, n_pos)


def _preprocess_chunk(
    args: tuple[list[Any], list[Any], np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mzs_list, ints_list, prec_arr = args
    n = len(prec_arr)
    out_mz = np.zeros((n, EXT_MAX_PEAKS), dtype=np.float32)
    out_int = np.zeros((n, EXT_MAX_PEAKS), dtype=np.float32)
    out_n = np.zeros(n, dtype=np.uint8)
    for i in range(n):
        pmz, pint, k = preprocess_spectrum_peaks(
            mzs_list[i], ints_list[i], float(prec_arr[i]), max_peaks=EXT_MAX_PEAKS
        )
        out_mz[i] = pmz
        out_int[i] = pint
        out_n[i] = k
    return out_mz, out_int, out_n


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pack ExtLib-Mega-Clean 10,226-bit training pack")
    p.add_argument(
        "--exclude-enveda-only",
        action="store_true",
        help="Exclude ONLY val_enveda_np (n=250) at pack time (fold-agnostic pack for dynamic per-fold exclusion).",
    )
    p.add_argument(
        "--out-dir",
        type=str,
        default="",
        help="Output directory (defaults to extlib_mega_10226_all with --exclude-enveda-only, else extlib_mega_10226).",
    )
    return p.parse_args()


def main() -> None:
    import rdkit

    args = parse_args()
    out_dir = args.out_dir or (
        os.path.join(PACKED_DIR, "extlib_mega_10226_all")
        if args.exclude_enveda_only
        else OUT_DIR
    )

    t0 = time.time()
    assert rdkit.__version__ == EXPECTED_RDKIT_VERSION, (
        f"Expected RDKit {EXPECTED_RDKIT_VERSION}, got {rdkit.__version__}"
    )
    fp_bits = load_fp_bits(verify_sha256=True)
    os.makedirs(out_dir, exist_ok=True)

    # 1. Build STRICT union of held-out canon_ik14 keys
    um = pl.read_parquet(os.path.join(PACKED_DIR, "unique_canon_mols.parquet"))
    if args.exclude_enveda_only:
        heldout_ik14: set[str] = set(
            um.filter(pl.col("is_enveda_np"))["canon_ik14"].to_list()
        )
        gt_path = os.path.join(BENCH_DIR, "val_enveda_np_gt.parquet")
        assert os.path.exists(gt_path), f"Missing {gt_path}"
        gt = pl.read_parquet(gt_path)
        heldout_ik14.update(gt["canon_ik14"].to_list())
        exclude_mode = "enveda_np_only"
    else:
        heldout_ik14 = set(
            um.filter((pl.col("fold") == 0) | pl.col("is_enveda_np"))["canon_ik14"].to_list()
        )
        for bname in ("val_enveda_np", "val_fold0_np", "val_fold0_timstof"):
            gt_path = os.path.join(BENCH_DIR, f"{bname}_gt.parquet")
            assert os.path.exists(gt_path), f"Missing {gt_path}"
            gt = pl.read_parquet(gt_path)
            heldout_ik14.update(gt["canon_ik14"].to_list())
        exclude_mode = "fold0_and_enveda_np"

    print(
        f"[leak-filter] mode={exclude_mode} | Collected {len(heldout_ik14):,} heldout canon_ik14 keys",
        flush=True,
    )

    # 2. Load extlib_mega_clean.parquet and physically strip 100% of heldout_ik14
    ext_df = pl.read_parquet(EXTLIB_PATH)
    n_raw = len(ext_df)
    n_raw_mols = ext_df["canon_ik14"].n_unique()
    ext_lf = ext_df.filter(~pl.col("canon_ik14").is_in(list(heldout_ik14)))
    del ext_df

    n_lf = len(ext_lf)
    n_lf_mols = ext_lf["canon_ik14"].n_unique()
    print(
        f"[leak-filter] Raw ExtLib: {n_raw:,} spectra ({n_raw_mols:,} mols) -> "
        f"Filtered ({exclude_mode}): {n_lf:,} spectra ({n_lf_mols:,} mols) "
        f"[dropped {n_raw - n_lf:,} spectra / {n_raw_mols - n_lf_mols:,} mols]",
        flush=True,
    )

    # Assert 0 overlap immediately
    lf_ik_set = set(ext_lf["canon_ik14"].unique().to_list())
    assert len(lf_ik_set & heldout_ik14) == 0, "LEAKAGE DETECTED after filter!"

    # 3. Cap spectra per canon_ik14 cleanly (max 16/mol, polarity+adduct+CE diverse)
    t_cap = time.time()
    iks_col = ext_lf["canon_ik14"].to_list()
    pol_raw = ext_lf["polarity"].to_numpy()
    pol_01 = (pol_raw > 0).astype(np.int8)
    add_col = ext_lf["adduct"].to_list()
    add_ids = np.array([encode_ext_adduct(a) for a in add_col], dtype=np.int16)
    ce_bins = ext_lf["ce_bin"].to_numpy().astype(np.int8)
    npks_raw = ext_lf["num_peaks"].to_numpy().astype(np.int16)

    by_ik: dict[str, list[tuple[int, int, int, int, int]]] = defaultdict(list)
    for i in range(n_lf):
        by_ik[iks_col[i]].append((i, int(pol_01[i]), int(add_ids[i]), int(ce_bins[i]), int(npks_raw[i])))

    kept_row_indices: list[int] = []
    for ik in sorted(by_ik.keys()):
        kept_row_indices.extend(_select_capped_indices_for_mol(by_ik[ik], cap=MAX_SPECS_PER_MOL))
    kept_row_indices.sort()
    kept_idx_arr = np.array(kept_row_indices, dtype=np.int64)
    ext_capped = ext_lf[kept_idx_arr]
    del ext_lf, by_ik

    print(
        f"[cap] Capped at max {MAX_SPECS_PER_MOL} specs/mol in {time.time() - t_cap:.1f}s -> "
        f"{len(ext_capped):,} spectra ({ext_capped['canon_ik14'].n_unique():,} unique mols, "
        f"neg={(ext_capped['polarity'] < 0).sum():,}, pos={(ext_capped['polarity'] > 0).sum():,})",
        flush=True,
    )

    # 4. Preprocess all spectrum peaks in parallel using exact pack_spectra.preprocess_spectrum_peaks
    t_pk = time.time()
    mzs_all = ext_capped["ms2_mzs"].to_list()
    ints_all = ext_capped["ms2_intensities"].to_list()
    prec_all = ext_capped["precursor_mz"].to_numpy().astype(np.float32)

    n_cap = len(ext_capped)
    chunk_sz = max(4096, (n_cap + N_WORKERS - 1) // N_WORKERS)
    tasks = [
        (mzs_all[i : i + chunk_sz], ints_all[i : i + chunk_sz], prec_all[i : i + chunk_sz])
        for i in range(0, n_cap, chunk_sz)
    ]
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=N_WORKERS) as pool:
        res_chunks = pool.map(_preprocess_chunk, tasks)

    peak_mz = np.concatenate([r[0] for r in res_chunks], axis=0)
    peak_int = np.concatenate([r[1] for r in res_chunks], axis=0)
    n_peaks = np.concatenate([r[2] for r in res_chunks], axis=0)
    del mzs_all, ints_all, tasks, res_chunks

    valid_spec_mask = n_peaks > 0
    n_dropped_empty = int((~valid_spec_mask).sum())
    if n_dropped_empty > 0:
        ext_capped = ext_capped.filter(pl.Series(valid_spec_mask))
        peak_mz = peak_mz[valid_spec_mask]
        peak_int = peak_int[valid_spec_mask]
        n_peaks = n_peaks[valid_spec_mask]
    print(
        f"[peaks] Preprocessed {len(ext_capped):,} spectra (max_peaks={EXT_MAX_PEAKS}, "
        f"dropped_empty={n_dropped_empty}, avg_peaks={n_peaks.mean():.2f}) in {time.time() - t_pk:.1f}s",
        flush=True,
    )

    # 5. Build unique molecule table & compute/reuse exact 10,226-bit fingerprints
    t_fp = time.time()
    train_fp_packed = np.load(os.path.join(PACKED_DIR, "fp10226_packed.npy"), mmap_mode="r")
    train_ik_to_info: dict[str, tuple[int, int, str, str, float]] = {}
    for row in um.select(["mol_idx", "fold", "canon_ik14", "canon_smiles", "canon_formula", "exact_mass"]).iter_rows():
        m_idx, fld, ik, smi, form, em = row
        train_ik_to_info[ik] = (int(m_idx), int(fld), smi, form, float(em))

    # Aggregate unique molecules in ext_capped (pick most frequent canon_smiles/formula if >1)
    mol_agg = (
        ext_capped.group_by("canon_ik14")
        .agg([
            pl.col("canon_smiles").mode().first().alias("canon_smiles"),
            pl.col("formula").mode().first().alias("canon_formula"),
            pl.col("exact_mass").median().alias("exact_mass"),
            pl.len().cast(pl.UInt16).alias("n_specs"),
            (pl.col("polarity") > 0).sum().cast(pl.UInt16).alias("n_pos_specs"),
            (pl.col("polarity") < 0).sum().cast(pl.UInt16).alias("n_neg_specs"),
            (pl.col("source_bundle") == "taeyangg4").all().alias("is_taeyangg4_only"),
        ])
        .sort("canon_ik14")
    )

    ext_iks = mol_agg["canon_ik14"].to_list()
    ext_smis = mol_agg["canon_smiles"].to_list()
    ext_forms = mol_agg["canon_formula"].to_list()
    ext_masses = mol_agg["exact_mass"].to_numpy().astype(np.float64)
    n_mols_raw = len(ext_iks)

    # Split into reuse (already in train_fold1234) vs novel (compute with RDKit fp_10226_spec)
    fp_packed_all = np.zeros((n_mols_raw, FP_PACKED_BYTES), dtype=np.uint8)
    fp_valid = np.zeros(n_mols_raw, dtype=bool)
    train_mol_idx_arr = np.full(n_mols_raw, -1, dtype=np.int32)
    train_fold_arr = np.full(n_mols_raw, -1, dtype=np.int8)
    in_train_arr = np.zeros(n_mols_raw, dtype=bool)

    novel_positions: list[int] = []
    novel_smiles: list[str] = []
    n_reused = 0

    for i, ik in enumerate(ext_iks):
        info = train_ik_to_info.get(ik)
        if info is not None:
            t_idx, t_fld, t_smi, t_form, t_em = info
            if not args.exclude_enveda_only:
                assert t_fld != 0, f"CRITICAL LEAKAGE: Fold 0 mol {ik} reached packing!"
            assert ik not in heldout_ik14, f"CRITICAL LEAKAGE: heldout mol {ik} reached packing!"
            fp_packed_all[i] = train_fp_packed[t_idx]
            fp_valid[i] = True
            train_mol_idx_arr[i] = t_idx
            train_fold_arr[i] = t_fld
            in_train_arr[i] = True
            ext_smis[i] = t_smi
            ext_forms[i] = t_form
            ext_masses[i] = t_em
            n_reused += 1
        else:
            novel_positions.append(i)
            novel_smiles.append(ext_smis[i])

    print(
        f"[fp10226] Reused {n_reused:,} packed FPs from train (mode={exclude_mode}); "
        f"computing {len(novel_smiles):,} novel 10,226-bit FPs on {N_WORKERS} CPU workers...",
        flush=True,
    )
    nov_packed, nov_valid = compute_fp_10226_batch(
        novel_smiles, fp_bits=fp_bits, n_workers=N_WORKERS, chunksize=1024
    )
    for j, pos in enumerate(novel_positions):
        if nov_valid[j]:
            fp_packed_all[pos] = nov_packed[j]
            fp_valid[pos] = True
    n_fp_fail = int((~fp_valid).sum())
    print(
        f"[fp10226] Computed {len(novel_smiles):,} novel FPs in {time.time() - t_fp:.1f}s "
        f"(valid={int(nov_valid.sum()):,}, failed={n_fp_fail})",
        flush=True,
    )

    # Filter out any failed SMILES (if any)
    valid_mol_indices = np.where(fp_valid)[0]
    fp_packed_final = np.ascontiguousarray(fp_packed_all[valid_mol_indices])
    mol_df = pl.DataFrame({
        "ext_mol_idx": np.arange(len(valid_mol_indices), dtype=np.int32),
        "canon_ik14": [ext_iks[i] for i in valid_mol_indices],
        "canon_smiles": [ext_smis[i] for i in valid_mol_indices],
        "canon_formula": [ext_forms[i] for i in valid_mol_indices],
        "exact_mass": ext_masses[valid_mol_indices],
        "in_train_fold1234": in_train_arr[valid_mol_indices],
        "train_mol_idx": train_mol_idx_arr[valid_mol_indices],
        "train_fold": train_fold_arr[valid_mol_indices],
        "n_specs": mol_agg["n_specs"].to_numpy()[valid_mol_indices],
        "n_pos_specs": mol_agg["n_pos_specs"].to_numpy()[valid_mol_indices],
        "n_neg_specs": mol_agg["n_neg_specs"].to_numpy()[valid_mol_indices],
        "has_pos": (mol_agg["n_pos_specs"].to_numpy()[valid_mol_indices] > 0),
        "has_neg": (mol_agg["n_neg_specs"].to_numpy()[valid_mol_indices] > 0),
        "is_taeyangg4_only": mol_agg["is_taeyangg4_only"].to_numpy()[valid_mol_indices],
    })

    ik_to_ext_idx = {ik: idx for idx, ik in enumerate(mol_df["canon_ik14"].to_list())}

    # Align spectra to valid molecules
    spec_iks = ext_capped["canon_ik14"].to_list()
    if n_fp_fail > 0:
        keep_s = np.array([ik in ik_to_ext_idx for ik in spec_iks], dtype=bool)
        ext_capped = ext_capped.filter(pl.Series(keep_s))
        peak_mz = peak_mz[keep_s]
        peak_int = peak_int[keep_s]
        n_peaks = n_peaks[keep_s]
        spec_iks = ext_capped["canon_ik14"].to_list()

    n_final_specs = len(ext_capped)
    n_final_mols = len(mol_df)

    # Final NON-NEGOTIABLE 0%-leakage assertion
    ext_train_ik14 = set(mol_df["canon_ik14"].to_list())
    assert len(ext_train_ik14 & heldout_ik14) == 0, (
        f"CRITICAL LEAKAGE: {len(ext_train_ik14 & heldout_ik14)} heldout mols found!"
    )
    assert len(set(spec_iks) & heldout_ik14) == 0, "CRITICAL LEAKAGE in spectrum table!"

    # 6. Build aligned spectrum arrays & CSR index
    mol_idx_arr = np.array([ik_to_ext_idx[ik] for ik in spec_iks], dtype=np.int32)
    precursor_mz = ext_capped["precursor_mz"].to_numpy().astype(np.float32)
    exact_mass = ext_capped["exact_mass"].to_numpy().astype(np.float32)
    adduct_id = np.array([encode_ext_adduct(a) for a in ext_capped["adduct"].to_list()], dtype=np.int16)
    polarity = (ext_capped["polarity"].to_numpy() > 0).astype(np.int8)
    ce_bin_arr = ext_capped["ce_bin"].to_numpy().astype(np.int8)
    ce_ev = np.array([CE_BIN_TO_EV.get(int(b), -1.0) for b in ce_bin_arr], dtype=np.float32)
    ce_is_merged = np.zeros(n_final_specs, dtype=np.int8)
    ce_min = ce_ev.copy()
    ce_max = ce_ev.copy()
    source_bundle_id = np.array(
        [BUNDLE_TO_ID.get(b, -1) for b in ext_capped["source_bundle"].to_list()], dtype=np.int8
    )

    # CSR offsets / indices
    order = np.argsort(mol_idx_arr, kind="mergesort").astype(np.int32)
    counts = np.bincount(mol_idx_arr, minlength=n_final_mols)
    mol_spec_offsets = np.zeros(n_final_mols + 1, dtype=np.int64)
    np.cumsum(counts, out=mol_spec_offsets[1:])
    mol_spec_indices = order

    # Sanity checks
    assert np.all(counts > 0), "Found ExtLib molecule with 0 spectra!"
    assert np.all(n_peaks > 0), "Found ExtLib spectrum with 0 peaks!"
    assert np.all((polarity == 0) | (polarity == 1)), "Polarity must be strictly 0 or 1!"
    assert fp_packed_final.shape == (n_final_mols, FP_PACKED_BYTES)

    # Compute exact 10,226-bit frequencies on ExtLib unique molecules
    bit_counts = np.zeros(FP_SELECTED_BITS, dtype=np.int64)
    for i0 in range(0, n_final_mols, 16384):
        sub = np.unpackbits(fp_packed_final[i0 : i0 + 16384], axis=1, bitorder="big")[:, :FP_SELECTED_BITS]
        bit_counts += sub.sum(axis=0, dtype=np.int64)
    mol_bit_freqs = (bit_counts / float(n_final_mols)).astype(np.float32)

    # 7. Save compactly
    np.save(os.path.join(out_dir, "peak_mz.npy"), peak_mz)
    np.save(os.path.join(out_dir, "peak_int.npy"), peak_int)
    np.save(os.path.join(out_dir, "n_peaks.npy"), n_peaks)
    np.save(os.path.join(out_dir, "precursor_mz.npy"), precursor_mz)
    np.save(os.path.join(out_dir, "exact_mass.npy"), exact_mass)
    np.save(os.path.join(out_dir, "adduct_id.npy"), adduct_id)
    np.save(os.path.join(out_dir, "polarity.npy"), polarity)
    np.save(os.path.join(out_dir, "ce_ev.npy"), ce_ev)
    np.save(os.path.join(out_dir, "ce_is_merged.npy"), ce_is_merged)
    np.save(os.path.join(out_dir, "ce_min.npy"), ce_min)
    np.save(os.path.join(out_dir, "ce_max.npy"), ce_max)
    np.save(os.path.join(out_dir, "source_bundle_id.npy"), source_bundle_id)
    np.save(os.path.join(out_dir, "mol_idx.npy"), mol_idx_arr)
    np.save(os.path.join(out_dir, "mol_spec_offsets.npy"), mol_spec_offsets)
    np.save(os.path.join(out_dir, "mol_spec_indices.npy"), mol_spec_indices)
    np.save(os.path.join(out_dir, "fp10226_packed.npy"), fp_packed_final)
    np.save(os.path.join(out_dir, "mol_bit_freqs_10226.npy"), mol_bit_freqs)
    mol_df.write_parquet(os.path.join(out_dir, "unique_ext_mols.parquet"), compression="zstd")

    total_bytes = sum(
        os.path.getsize(os.path.join(out_dir, f))
        for f in os.listdir(out_dir)
        if os.path.isfile(os.path.join(out_dir, f))
    )
    total_mb = total_bytes / (1024 ** 2)

    meta = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_parquet": EXTLIB_PATH,
        "exclude_mode": exclude_mode,
        "rdkit_version": EXPECTED_RDKIT_VERSION,
        "fp_bits_sha256": FP_BITS_SHA256,
        "fp_selected_bits": FP_SELECTED_BITS,
        "fp_packed_bytes": FP_PACKED_BYTES,
        "bitorder": "big",
        "max_peaks": EXT_MAX_PEAKS,
        "max_specs_per_mol": MAX_SPECS_PER_MOL,
        "leakage_audit": {
            "exclude_mode": exclude_mode,
            "heldout_ik14_count": len(heldout_ik14),
            "overlap_after_filter": 0,
            "verified": True,
        },
        "n_spectra": int(n_final_specs),
        "n_pos_spectra": int((polarity == 1).sum()),
        "n_neg_spectra": int((polarity == 0).sum()),
        "n_unique_mols": int(n_final_mols),
        "n_mols_reused_from_train": int(mol_df["in_train_fold1234"].sum()),
        "n_mols_novel_not_in_train": int((~mol_df["in_train_fold1234"]).sum()),
        "n_mols_with_neg": int(mol_df["has_neg"].sum()),
        "n_mols_with_pos": int(mol_df["has_pos"].sum()),
        "n_mols_taeyangg4_only": int(mol_df["is_taeyangg4_only"].sum()),
        "n_mols_non_taeyangg4": int((~mol_df["is_taeyangg4_only"]).sum()),
        "n_mols_mw_ge_250": int((mol_df["exact_mass"] >= 250.0).sum()),
        "avg_peaks": round(float(n_peaks.mean()), 2),
        "avg_on_bits_10226": round(float(mol_bit_freqs.sum()), 2),
        "n_unk_adducts": int((adduct_id == 0).sum()),
        "bundle_vocab": BUNDLE_TO_ID,
        "total_disk_mb": round(total_mb, 2),
        "elapsed_s": round(time.time() - t0, 2),
    }
    with open(os.path.join(out_dir, "pack_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    assert total_mb < 2048.0, f"Pack exceeds 2 GB budget: {total_mb:.1f} MB"
    print(f"\n[DONE] Packed ExtLib-Mega-Clean 10,226-bit pack -> {out_dir}", flush=True)
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
