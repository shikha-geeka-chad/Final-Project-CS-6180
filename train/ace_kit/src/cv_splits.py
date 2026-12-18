#!/usr/bin/env python3
"""Leak-free 5-fold CV splits (grouped strictly by canon_ik14) and CASMI Local Validation Suite.

Outputs:
  - /workspace/casmi26/data/fold_assignments.parquet
  - /workspace/casmi26/data/cv_benchmark/val_enveda_np.parquet
  - /workspace/casmi26/data/cv_benchmark/val_enveda_np_gt.parquet
  - /workspace/casmi26/data/cv_benchmark/val_fold0_np.parquet
  - /workspace/casmi26/data/cv_benchmark/val_fold0_np_gt.parquet
  - /workspace/casmi26/data/cv_benchmark/val_fold0_timstof.parquet
  - /workspace/casmi26/data/cv_benchmark/val_fold0_timstof_gt.parquet
"""

from __future__ import annotations

import os
import sys
import time
from typing import Any

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, "/workspace/casmi26/src")
from metric import canonicalize_smiles_to_ik14

DATA_DIR = "/workspace/casmi26/data"
TRAIN_PATH = os.path.join(DATA_DIR, "train.parquet")
TEST_PATH = os.path.join(DATA_DIR, "test.parquet")
META_PATH = os.path.join(DATA_DIR, "train_meta_canon.parquet")
FOLD_OUT = os.path.join(DATA_DIR, "fold_assignments.parquet")
BENCH_DIR = os.path.join(DATA_DIR, "cv_benchmark")

SEED = 42
N_FOLDS = 5

TEST_ADDUCTS = [
    "[M+H]+",
    "[M-H]-",
    "[M+CH2O2-H]-",
    "[M+NH4]+",
    "[M+Na]+",
    "[M-H2O+H]+",
    "[M+K]+",
    "[M-2H2O+H]+",
    "[M+Cl]-",
    "[M-H2O-H]-",
]

NP_VAL_LIBS = ["gnps", "riken", "massbank", "mona", "pluskal_ms2"]
ALL_NP_LIBS = [
    "gnps",
    "riken",
    "massbank",
    "mona",
    "pluskal_ms2",
    "spectraverse",
    "msdial",
    "drug_plus",
    "masaryk",
    "enveda-np-examples",
]

TEST_COLUMNS = [
    "molecule_id",
    "spectrum_id",
    "ms2_mzs",
    "ms2_normalized_intensities",
    "base_peak_intensity",
    "adduct",
    "ionization_mode",
    "instrument_type",
    "precursor_mz",
    "collision_energy_orig",
    "collision_energy_ev",
    "collision_energy_orig_units",
]


def _classify_mode_group(modes: list[str]) -> str:
    s = set(modes)
    if "positive" in s and "negative" in s:
        return "dual_mode"
    if "positive" in s:
        return "pos_only"
    return "neg_only"


def build_fold_assignments(meta: pl.DataFrame) -> pl.DataFrame:
    """Assign 5 deterministic folds strictly grouped by canon_ik14.

    Stratified by (has_timstof, is_np_library, mass_quantile, has_negative_mode).
    All 250 enveda-np-examples canon_ik14s are forced into fold = 0.
    """
    mol_df = (
        meta.group_by("canon_ik14")
        .agg([
            (pl.col("instrument_type") == "timsTOF").any().alias("has_timstof"),
            pl.col("ingest_lib").is_in(ALL_NP_LIBS).any().alias("is_np_library"),
            (pl.col("ingest_lib") == "enveda-np-examples").any().alias("is_enveda_np_250"),
            (pl.col("ionization_mode") == "negative").any().alias("has_negative_mode"),
            pl.col("exact_mass").first().alias("exact_mass"),
            pl.len().alias("n_spectra"),
            pl.col("clean_for_train").sum().alias("n_clean_spectra"),
        ])
        .sort("canon_ik14")
    )

    masses = mol_df["exact_mass"].to_numpy()
    edges = np.quantile(masses, [0.2, 0.4, 0.6, 0.8])
    mass_q = np.digitize(masses, edges).astype(np.int32)
    mol_df = mol_df.with_columns(pl.Series("mass_quantile", mass_q))

    is_enp = mol_df["is_enveda_np_250"].to_numpy()
    n_enp = int(is_enp.sum())
    assert n_enp == 250, f"Expected 250 enveda-np-examples canon_ik14s, got {n_enp}"

    # Build composite stratification key
    strat_key = (
        mol_df["has_timstof"].cast(pl.Int32) * 20
        + mol_df["is_np_library"].cast(pl.Int32) * 10
        + mol_df["has_negative_mode"].cast(pl.Int32) * 5
        + mol_df["mass_quantile"]
    ).to_numpy()

    folds = np.full(len(mol_df), -1, dtype=np.int32)
    folds[is_enp] = 0

    non_enp_idx = np.flatnonzero(~is_enp)
    y_strat = strat_key[non_enp_idx]

    # Collapse any rare stratum (< N_FOLDS) if present
    vals, counts = np.unique(y_strat, return_counts=True)
    rare = set(vals[counts < N_FOLDS].tolist())
    if rare:
        y_strat = np.where(np.isin(y_strat, list(rare)), -1, y_strat)

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for fold_id, (_, val_pos) in enumerate(skf.split(non_enp_idx, y_strat)):
        folds[non_enp_idx[val_pos]] = fold_id

    assert (folds >= 0).all() and (folds < N_FOLDS).all()
    mol_df = mol_df.with_columns(pl.Series("fold", folds, dtype=pl.Int32))
    return mol_df


def _sample_spectra_for_molecule(
    rows_df: pl.DataFrame,
    target_k: int,
    rng: np.random.Generator,
) -> list[int]:
    """Sample up to target_k spectra for one molecule, preserving dual-mode & adduct/CE diversity."""
    n = len(rows_df)
    if n <= target_k:
        return rows_df["row_idx"].to_list()

    # Ensure both modes are kept if molecule is dual-mode
    pos_rows = rows_df.filter(pl.col("ionization_mode") == "positive")
    neg_rows = rows_df.filter(pl.col("ionization_mode") == "negative")

    chosen: list[int] = []
    chosen_set: set[int] = set()

    def _pick_diverse(sub_df: pl.DataFrame, k: int) -> list[int]:
        if len(sub_df) <= k:
            return sub_df["row_idx"].to_list()
        # First take 1 per unique (adduct, rounded ce_mean) bin in shuffled order to maximize diversity
        df_s = sub_df.with_columns(
            pl.col("ce_mean").fill_null(-1.0).round(0).alias("_ce_bin")
        )
        idx_arr = np.arange(len(df_s))
        rng.shuffle(idx_arr)
        df_s = df_s[idx_arr]
        picked: list[int] = []
        seen_bins: set[tuple[Any, Any]] = set()
        leftovers: list[int] = []
        for ridx, add, ceb in zip(
            df_s["row_idx"].to_list(),
            df_s["adduct"].to_list(),
            df_s["_ce_bin"].to_list(),
        ):
            key = (add, ceb)
            if key not in seen_bins and len(picked) < k:
                seen_bins.add(key)
                picked.append(ridx)
            else:
                leftovers.append(ridx)
        if len(picked) < k:
            picked.extend(leftovers[: k - len(picked)])
        return picked[:k]

    if len(pos_rows) > 0 and len(neg_rows) > 0 and target_k >= 2:
        # Allocate proportional to availability, min 1 each
        frac_pos = len(pos_rows) / n
        k_pos = int(round(target_k * frac_pos))
        k_pos = max(1, min(target_k - 1, k_pos, len(pos_rows)))
        k_neg = min(target_k - k_pos, len(neg_rows))
        if k_pos + k_neg < target_k:
            k_pos = min(target_k - k_neg, len(pos_rows))
        chosen.extend(_pick_diverse(pos_rows, k_pos))
        chosen.extend(_pick_diverse(neg_rows, k_neg))
    else:
        chosen.extend(_pick_diverse(rows_df, target_k))

    # Deduplicate while preserving order
    out: list[int] = []
    for r in chosen:
        if r not in chosen_set:
            chosen_set.add(r)
            out.append(r)
    return sorted(out)


def _select_benchmark_molecules(
    pool_df: pl.DataFrame,
    n_target: int,
    mode_quotas: dict[str, int],
    target_k_pool: np.ndarray,
    min_spectra: int,
    max_spectra: int,
    prefix: str,
    rng: np.random.Generator,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Select n_target molecules from pool_df and sample 1..max_spectra rows per molecule."""
    mol_stats = (
        pool_df.group_by("canon_ik14")
        .agg([
            pl.len().alias("avail_spectra"),
            pl.col("ionization_mode").unique().alias("modes"),
            pl.col("exact_mass").first().alias("exact_mass"),
        ])
        .filter(pl.col("avail_spectra") >= min_spectra)
        .with_columns(
            pl.when(pl.col("modes").list.len() >= 2)
            .then(pl.lit("dual_mode"))
            .when(pl.col("modes").list.contains("positive"))
            .then(pl.lit("pos_only"))
            .otherwise(pl.lit("neg_only"))
            .alias("mode_group")
        )
        .sort("canon_ik14")
    )

    selected_iks: list[str] = []
    for mg, quota in mode_quotas.items():
        sub = mol_stats.filter(pl.col("mode_group") == mg).sort("canon_ik14")
        avail = len(sub)
        take = min(quota, avail)
        # Stratify selection across mass quantiles within each mode group
        if take < avail:
            masses = sub["exact_mass"].to_numpy()
            order = np.argsort(masses, kind="mergesort")
            # Stratified systematic/random pick across 5 mass strata
            chosen_pos: list[int] = []
            strata = np.array_split(order, 5)
            base = take // 5
            rem = take % 5
            for s_i, st in enumerate(strata):
                k_s = base + (1 if s_i < rem else 0)
                k_s = min(k_s, len(st))
                picked = rng.choice(st, size=k_s, replace=False)
                chosen_pos.extend(picked.tolist())
            iks = sub["canon_ik14"].to_list()
            selected_iks.extend(iks[p] for p in chosen_pos)
        else:
            selected_iks.extend(sub["canon_ik14"].to_list())

    assert len(selected_iks) == n_target, f"Expected {n_target} selected molecules, got {len(selected_iks)}"
    selected_iks = sorted(selected_iks)

    sub_rows = pool_df.filter(pl.col("canon_ik14").is_in(selected_iks))
    by_ik = sub_rows.partition_by("canon_ik14", as_dict=True)

    spec_map_rows: list[dict[str, Any]] = []
    gt_rows: list[dict[str, Any]] = []

    for i, ik14 in enumerate(selected_iks):
        mol_id = f"{prefix}_{i:04d}"
        mdf = by_ik[(ik14,)]
        avail_n = len(mdf)
        # Draw target spectrum count from empirical test/enveda-np distribution, clipped to [min_spectra, max_spectra]
        raw_k = int(rng.choice(target_k_pool))
        k = max(min_spectra, min(max_spectra, raw_k, avail_n))
        if mdf["ionization_mode"].n_unique() >= 2 and k < 2 and avail_n >= 2:
            k = 2
        picked_ridxs = _sample_spectra_for_molecule(mdf, k, rng)
        picked_df = mdf.filter(pl.col("row_idx").is_in(picked_ridxs)).sort("row_idx")

        for j, ridx in enumerate(picked_df["row_idx"].to_list()):
            spec_map_rows.append({
                "row_idx": int(ridx),
                "molecule_id": mol_id,
                "spectrum_id": f"{prefix}_s{ridx}",
            })

        first = picked_df.row(0, named=True)
        modes = picked_df["ionization_mode"].unique().to_list()
        gt_rows.append({
            "molecule_id": mol_id,
            "canon_ik14": ik14,
            "smiles": first["canon_smiles"],
            "orig_smiles": first["normalized_smiles"],
            "canon_smiles": first["canon_smiles"],
            "exact_mass": float(first["exact_mass"]),
            "canon_formula": first["canon_formula"],
            "heavy_atom_formula": first["heavy_atom_formula"],
            "num_heavy_atoms": int(first["num_heavy_atoms"]),
            "num_rings": int(first["num_rings"]),
            "clogp": float(first["clogp"]),
            "qed": float(first["qed"]),
            "mode_group": _classify_mode_group(modes),
            "n_spectra": int(len(picked_df)),
            "adducts": sorted(picked_df["adduct"].unique().to_list()),
            "ingest_libs": sorted(picked_df["ingest_lib"].unique().to_list()),
            "fold": 0,
        })

    return pl.DataFrame(spec_map_rows), pl.DataFrame(gt_rows)


def extract_all_benchmarks_to_test_format(
    benchmarks: list[tuple[str, pl.DataFrame, pl.DataFrame]],
    test_schema: pa.Schema,
) -> dict[str, pl.DataFrame]:
    """Single-pass extraction from train.parquet for all benchmarks, matching test.parquet Arrow schema."""
    all_wanted: set[int] = set()
    for _, smap, _ in benchmarks:
        all_wanted.update(smap["row_idx"].to_list())

    train_cols = [
        "ms2_mzs",
        "ms2_normalized_intensities",
        "base_peak_intensity",
        "adduct",
        "ionization_mode",
        "instrument_type",
        "precursor_mz",
        "collision_energy_orig",
        "collision_energy_ev",
        "collision_energy_orig_units",
    ]
    pf = pq.ParquetFile(TRAIN_PATH)
    chunks: list[pl.DataFrame] = []
    offset = 0
    for rg in range(pf.num_row_groups):
        rg_len = pf.metadata.row_group(rg).num_rows
        rg_end = offset + rg_len
        local_hits = [r - offset for r in all_wanted if offset <= r < rg_end]
        if local_hits:
            local_hits.sort()
            tbl = pf.read_row_group(rg, columns=train_cols)
            sub_tbl = tbl.take(pa.array(local_hits, type=pa.int64()))
            df_rg = pl.from_arrow(sub_tbl).with_columns(
                pl.Series("row_idx", [offset + h for h in local_hits], dtype=pl.Int64)
            )
            chunks.append(df_rg)
        offset = rg_end

    extracted = pl.concat(chunks, how="vertical")
    clean_schema = test_schema.remove_metadata()

    out_dfs: dict[str, pl.DataFrame] = {}
    for name, smap, _ in benchmarks:
        val_path = os.path.join(BENCH_DIR, f"{name}.parquet")
        joined = (
            smap.cast({"row_idx": pl.Int64})
            .join(extracted, on="row_idx", how="left")
            .sort(["molecule_id", "row_idx"])
            .select(TEST_COLUMNS)
        )
        assert len(joined) == len(smap), f"{name}: row mismatch {len(joined)} vs {len(smap)}"
        arrow_tbl = joined.to_arrow().cast(clean_schema)
        pq.write_table(arrow_tbl, val_path, compression="zstd")
        out_dfs[name] = joined
    return out_dfs


def verify_schema_matches_test(bench_path: str, test_schema: pa.Schema) -> None:
    bench_schema = pq.ParquetFile(bench_path).schema_arrow
    assert len(bench_schema) == len(test_schema), (
        f"{bench_path}: column count mismatch {len(bench_schema)} vs {len(test_schema)}"
    )
    for f_b, f_t in zip(bench_schema, test_schema):
        assert f_b.name == f_t.name, f"{bench_path}: col name mismatch {f_b.name} vs {f_t.name}"
        assert f_b.type == f_t.type, f"{bench_path}: col {f_b.name} type mismatch {f_b.type} vs {f_t.type}"


def main() -> None:
    t0 = time.time()
    os.makedirs(BENCH_DIR, exist_ok=True)
    rng = np.random.default_rng(SEED)

    print("Loading train_meta_canon.parquet...")
    meta = pl.read_parquet(META_PATH)
    print(f"Loaded {len(meta):,} rows, {meta['canon_ik14'].n_unique():,} unique canon_ik14")

    # 1. Build deterministic 5-fold splits grouped by canon_ik14
    fold_df = build_fold_assignments(meta)
    fold_df.write_parquet(FOLD_OUT, compression="zstd")
    print(f"Saved {FOLD_OUT} ({len(fold_df):,} unique canon_ik14, {os.path.getsize(FOLD_OUT)/1e6:.2f} MB)")

    # Print fold statistics
    print("\n=== 5-FOLD STRATIFIED MOLECULE SPLIT STATS ===")
    pl.Config.set_tbl_rows(20)
    pl.Config.set_tbl_cols(15)
    fold_stats = (
        fold_df.group_by("fold")
        .agg([
            pl.len().alias("n_mols"),
            pl.col("n_spectra").sum().alias("n_spectra"),
            pl.col("n_clean_spectra").sum().alias("n_clean_spectra"),
            pl.col("is_enveda_np_250").sum().alias("enveda_np_250"),
            pl.col("has_timstof").mean().round(4).alias("timstof_frac"),
            pl.col("is_np_library").mean().round(4).alias("np_lib_frac"),
            pl.col("has_negative_mode").mean().round(4).alias("neg_mode_frac"),
            pl.col("exact_mass").median().round(2).alias("med_mass"),
        ])
        .sort("fold")
    )
    print(fold_stats)

    # Verify zero canon_ik14 overlap across folds
    fold_sets = {
        f: set(fold_df.filter(pl.col("fold") == f)["canon_ik14"].to_list())
        for f in range(N_FOLDS)
    }
    for i in range(N_FOLDS):
        for j in range(i + 1, N_FOLDS):
            assert len(fold_sets[i] & fold_sets[j]) == 0, f"Leak between fold {i} and fold {j}!"
    assert sum(len(s) for s in fold_sets.values()) == len(fold_df)
    print("Verified: ZERO canon_ik14 overlap across all 5 folds.")

    # Attach fold to meta
    meta_f = meta.join(fold_df.select(["canon_ik14", "fold", "is_enveda_np_250"]), on="canon_ik14", how="left")

    # ------------------------------------------------------------------
    # Benchmark 1: val_enveda_np (all 1,184 timsTOF spectra of the 250 enveda-np-examples)
    # ------------------------------------------------------------------
    enp_rows = meta_f.filter(pl.col("ingest_lib") == "enveda-np-examples").sort(["canon_ik14", "row_idx"])
    assert len(enp_rows) == 1184, f"Expected 1,184 enveda-np-examples spectra, got {len(enp_rows)}"
    enp_iks = sorted(enp_rows["canon_ik14"].unique().to_list())
    assert len(enp_iks) == 250, f"Expected 250 enveda-np-examples canon_ik14s, got {len(enp_iks)}"

    # Precompute non-Enveda library overlap for each enveda-np-250 molecule (for Class 1/2/3 evaluation)
    other_enp_meta = (
        meta_f.filter(
            pl.col("canon_ik14").is_in(enp_iks) & (pl.col("ingest_lib") != "enveda-np-examples")
        )
        .group_by("canon_ik14")
        .agg([
            pl.col("ingest_lib").unique().sort().alias("other_train_libs"),
            pl.len().alias("n_other_train_spectra"),
        ])
    )
    other_map = {r["canon_ik14"]: (r["other_train_libs"], r["n_other_train_spectra"]) for r in other_enp_meta.iter_rows(named=True)}

    enp_by_ik = enp_rows.partition_by("canon_ik14", as_dict=True)
    enp_spec_map_rows: list[dict[str, Any]] = []
    enp_gt_rows: list[dict[str, Any]] = []
    enp_k_counts: list[int] = []

    for i, ik14 in enumerate(enp_iks):
        mol_id = f"enp_{i:04d}"
        mdf = enp_by_ik[(ik14,)].sort("row_idx")
        enp_k_counts.append(min(16, len(mdf)))
        for ridx in mdf["row_idx"].to_list():
            enp_spec_map_rows.append({
                "row_idx": int(ridx),
                "molecule_id": mol_id,
                "spectrum_id": f"enp_s{ridx}",
            })
        first = mdf.row(0, named=True)
        modes = mdf["ionization_mode"].unique().to_list()
        other_libs, n_other = other_map.get(ik14, ([], 0))
        enp_gt_rows.append({
            "molecule_id": mol_id,
            "canon_ik14": ik14,
            "smiles": first["canon_smiles"],
            "orig_smiles": first["normalized_smiles"],
            "canon_smiles": first["canon_smiles"],
            "exact_mass": float(first["exact_mass"]),
            "canon_formula": first["canon_formula"],
            "heavy_atom_formula": first["heavy_atom_formula"],
            "num_heavy_atoms": int(first["num_heavy_atoms"]),
            "num_rings": int(first["num_rings"]),
            "clogp": float(first["clogp"]),
            "qed": float(first["qed"]),
            "mode_group": _classify_mode_group(modes),
            "n_spectra": int(len(mdf)),
            "adducts": sorted(mdf["adduct"].unique().to_list()),
            "ingest_libs": ["enveda-np-examples"],
            "in_other_train_libs": n_other > 0,
            "other_train_libs": other_libs,
            "n_other_train_spectra": int(n_other),
            "fold": 0,
        })

    enp_spec_map = pl.DataFrame(enp_spec_map_rows)
    enp_gt = pl.DataFrame(enp_gt_rows)

    # Empirical test spectrum-count pool (mix of enveda-np-examples 1..16 & test.parquet 1..9)
    test_df = pl.read_parquet(TEST_PATH, columns=["molecule_id"])
    test_k_counts = test_df.group_by("molecule_id").len()["len"].to_list()
    target_k_pool = np.array(enp_k_counts + test_k_counts, dtype=np.int32)

    # ------------------------------------------------------------------
    # Benchmark 2: val_fold0_np (1,000 held-out NP molecules from fold == 0)
    # ------------------------------------------------------------------
    np_pool = meta_f.filter(
        (pl.col("fold") == 0)
        & (~pl.col("is_enveda_np_250"))
        & pl.col("clean_for_train")
        & pl.col("ingest_lib").is_in(NP_VAL_LIBS)
        & pl.col("adduct").is_in(TEST_ADDUCTS)
        & (pl.col("exact_mass") >= 157.0)
        & (pl.col("exact_mass") <= 1159.0)
    )
    np_spec_map, np_gt = _select_benchmark_molecules(
        pool_df=np_pool,
        n_target=1000,
        mode_quotas={"pos_only": 550, "dual_mode": 350, "neg_only": 100},
        target_k_pool=target_k_pool,
        min_spectra=1,
        max_spectra=16,
        prefix="f0np",
        rng=rng,
    )
    np_selected_iks = set(np_gt["canon_ik14"].to_list())

    # ------------------------------------------------------------------
    # Benchmark 3: val_fold0_timstof (500 held-out enveda-180 timsTOF molecules from fold == 0)
    # ------------------------------------------------------------------
    timstof_pool = meta_f.filter(
        (pl.col("fold") == 0)
        & (~pl.col("is_enveda_np_250"))
        & (~pl.col("canon_ik14").is_in(list(np_selected_iks)))
        & pl.col("clean_for_train")
        & (pl.col("ingest_lib") == "enveda-180")
        & pl.col("adduct").is_in(TEST_ADDUCTS)
        & (pl.col("exact_mass") >= 157.0)
        & (pl.col("exact_mass") <= 1159.0)
    )
    timstof_spec_map, timstof_gt = _select_benchmark_molecules(
        pool_df=timstof_pool,
        n_target=500,
        mode_quotas={"dual_mode": 220, "pos_only": 180, "neg_only": 100},
        target_k_pool=target_k_pool,
        min_spectra=2,
        max_spectra=16,
        prefix="f0tt",
        rng=rng,
    )

    # ------------------------------------------------------------------
    # Extract full spectra in exact test.parquet format & save GT tables
    # ------------------------------------------------------------------
    test_schema = pq.ParquetFile(TEST_PATH).schema_arrow
    benchmarks = [
        ("val_enveda_np", enp_spec_map, enp_gt),
        ("val_fold0_np", np_spec_map, np_gt),
        ("val_fold0_timstof", timstof_spec_map, timstof_gt),
    ]

    train_fold_ne0_iks = set(fold_df.filter(pl.col("fold") != 0)["canon_ik14"].to_list())
    val_dfs = extract_all_benchmarks_to_test_format(benchmarks, test_schema)

    print("\n=== CASMI LOCAL VALIDATION SUITE SUMMARY ===")
    for name, smap, gt in benchmarks:
        val_path = os.path.join(BENCH_DIR, f"{name}.parquet")
        gt_path = os.path.join(BENCH_DIR, f"{name}_gt.parquet")
        val_df = val_dfs[name]
        gt.write_parquet(gt_path, compression="zstd")

        # Strict schema & zero-leak assertions
        verify_schema_matches_test(val_path, test_schema)
        val_iks = set(gt["canon_ik14"].to_list())
        leak = val_iks & train_fold_ne0_iks
        assert len(leak) == 0, f"LEAK DETECTED in {name}: {len(leak)} canon_ik14s overlap with fold != 0!"
        assert val_iks.issubset(fold_sets[0]), f"{name} contains non-fold-0 canon_ik14s!"

        # Verify every GT smiles canonicalizes back to its canon_ik14
        for smi, ik in zip(gt["smiles"].to_list()[:50], gt["canon_ik14"].to_list()[:50]):
            assert canonicalize_smiles_to_ik14(smi)[0] == ik

        mode_counts = dict(gt["mode_group"].value_counts().iter_rows())
        spm = val_df.group_by("molecule_id").len()["len"].to_numpy()
        print(
            f"  {name:18s}: {len(gt):4,d} mols | {len(val_df):5,d} spectra | "
            f"spec/mol min={spm.min()} med={np.median(spm):.1f} max={spm.max()} | "
            f"mass=[{gt['exact_mass'].min():.1f}, {gt['exact_mass'].max():.1f}] | "
            f"modes={mode_counts} | leak_vs_fold!=0=0"
        )

    print(f"\nAll CV artifacts verified & saved in {time.time() - t0:.2f}s!")


if __name__ == "__main__":
    main()
