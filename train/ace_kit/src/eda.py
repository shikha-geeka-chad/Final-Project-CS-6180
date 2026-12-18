#!/usr/bin/env python3
"""Fast comprehensive EDA for Enveda CASMI 2026 competition data."""
import os
import time
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

DATA_DIR = "/workspace/casmi26/data"
TRAIN_PATH = os.path.join(DATA_DIR, "train.parquet")
TEST_PATH = os.path.join(DATA_DIR, "test.parquet")
SUB_PATH = os.path.join(DATA_DIR, "sample_submission.csv")


def fmt_quantiles(s: pd.Series, name: str):
    s_clean = s.dropna()
    if len(s_clean) == 0:
        print(f"  {name}: all NaN")
        return
    q = np.quantile(s_clean.to_numpy(dtype=np.float64), [0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0])
    print(
        f"  {name} (n={len(s_clean):,}, null={s.isna().sum():,}, mean={s_clean.mean():.3f}): "
        f"min={q[0]:.3f}, p01={q[1]:.3f}, p05={q[2]:.3f}, p25={q[3]:.3f}, "
        f"med={q[4]:.3f}, p75={q[5]:.3f}, p95={q[6]:.3f}, p99={q[7]:.3f}, max={q[8]:.3f}"
    )


def main():
    t0 = time.time()
    print("=" * 80)
    print("1. PARQUET SCHEMAS & FILE SIZES")
    print("=" * 80)
    for label, path in [("train.parquet", TRAIN_PATH), ("test.parquet", TEST_PATH)]:
        pf = pq.ParquetFile(path)
        size_mb = os.path.getsize(path) / (1024 ** 2)
        print(f"\n{label}: {size_mb:.2f} MB | rows={pf.metadata.num_rows:,} | row_groups={pf.metadata.num_row_groups} | cols={pf.metadata.num_columns}")
        for i in range(len(pf.schema_arrow)):
            f = pf.schema_arrow.field(i)
            print(f"  - {f.name:30s}: {f.type}")

    sub = pd.read_csv(SUB_PATH)
    print(f"\nsample_submission.csv: shape={sub.shape}, cols={list(sub.columns)}")
    print(sub.head(3).to_string())

    # Read metadata columns of train (exclude heavy list columns first to save memory & time, then read peak lengths separately)
    pf_train = pq.ParquetFile(TRAIN_PATH)
    train_cols = [pf_train.schema_arrow.field(i).name for i in range(len(pf_train.schema_arrow))]
    list_cols = [c for c in train_cols if "mz" in c.lower() or "intens" in c.lower() or "peak" in c.lower() or "spectr" in c.lower()]
    # Inspect exact schema types to identify list/array columns
    array_cols = [
        pf_train.schema_arrow.field(i).name
        for i in range(len(pf_train.schema_arrow))
        if "list" in str(pf_train.schema_arrow.field(i).type).lower()
    ]
    meta_cols = [c for c in train_cols if c not in array_cols]
    print(f"\nArray/list columns in train: {array_cols}")
    print(f"Scalar/meta columns in train ({len(meta_cols)}): {meta_cols}")

    print("\nLoading train metadata columns + test full table...")
    train = pd.read_parquet(TRAIN_PATH, columns=meta_cols)
    test = pd.read_parquet(TEST_PATH)
    print(f"Loaded in {time.time() - t0:.1f}s")
    print(f"train meta memory: {train.memory_usage(deep=True).sum() / 1e6:.1f} MB")
    print(f"test full memory:  {test.memory_usage(deep=True).sum() / 1e6:.1f} MB")

    # Compute num_peaks and base_peak_intensity if not already columns
    if "num_peaks" not in train.columns or "base_peak_intensity" not in train.columns:
        print("\nComputing peak stats from array columns in train (streaming row groups)...")
        pf = pq.ParquetFile(TRAIN_PATH)
        # Identify mzs and intensities column names
        mz_col = [c for c in array_cols if "mz" in c.lower()][0] if any("mz" in c.lower() for c in array_cols) else None
        int_col = [c for c in array_cols if "int" in c.lower()][0] if any("int" in c.lower() for c in array_cols) else None
        if mz_col and "num_peaks" not in train.columns:
            import pyarrow.compute as pc
            lengths = []
            for rg in range(pf.num_row_groups):
                tbl = pf.read_row_group(rg, columns=[mz_col])
                lengths.append(pc.list_value_length(tbl.column(0)).to_numpy())
            train["num_peaks_calc"] = np.concatenate(lengths)
        if int_col and "base_peak_intensity" not in train.columns:
            # sample or fast compute
            bpi = []
            for rg in range(pf.num_row_groups):
                tbl = pf.read_row_group(rg, columns=[int_col])
                arr = tbl.column(0).to_pylist()
                bpi.extend([max(x) if x else np.nan for x in arr])
            train["base_peak_intensity_calc"] = np.array(bpi, dtype=np.float64)

    # Check same for test
    test_array_cols = [c for c in array_cols if c in test.columns]
    if test_array_cols:
        mz_col = [c for c in test_array_cols if "mz" in c.lower()][0] if any("mz" in c.lower() for c in test_array_cols) else None
        int_col = [c for c in test_array_cols if "int" in c.lower()][0] if any("int" in c.lower() for c in test_array_cols) else None
        if mz_col and "num_peaks" not in test.columns:
            test["num_peaks_calc"] = test[mz_col].map(lambda x: len(x) if x is not None else 0)
        if int_col and "base_peak_intensity" not in test.columns:
            test["base_peak_intensity_calc"] = test[int_col].map(lambda x: float(np.max(x)) if (x is not None and len(x) > 0) else np.nan)

    print("\n" + "=" * 80)
    print("2. SAMPLE ROWS & UNIQUE IDENTIFIERS")
    print("=" * 80)
    print("\nTrain first 2 rows (meta):")
    print(train.head(2).T.to_string())
    print("\nTest first 2 rows (non-array):")
    print(test[[c for c in test.columns if c not in test_array_cols]].head(2).T.to_string())

    print("\nUnique counts in TRAIN:")
    for col in ["inchikey14", "inchikey", "normalized_smiles", "smiles", "molecular_formula", "molecule_id", "spectrum_id", "ingest_lib"]:
        if col in train.columns:
            print(f"  train.{col:25s}: {train[col].nunique(dropna=True):10,d} unique | nulls={train[col].isna().sum():,d}")

    print("\nUnique counts in TEST:")
    for col in ["inchikey14", "inchikey", "normalized_smiles", "smiles", "molecular_formula", "molecule_id", "spectrum_id", "ingest_lib"]:
        if col in test.columns:
            print(f"  test.{col:25s}: {test[col].nunique(dropna=True):10,d} unique | nulls={test[col].isna().sum():,d}")

    print("\n" + "=" * 80)
    print("3. BREAKDOWNS BY CATEGORICAL COLUMNS")
    print("=" * 80)
    cat_cols = ["ingest_lib", "adduct", "ionization_mode", "instrument_type", "collision_energy_orig_units", "precursor_formula"]
    for col in cat_cols:
        if col in train.columns:
            print(f"\n--- TRAIN: {col} (top 20 of {train[col].nunique()} unique, nulls={train[col].isna().sum():,}) ---")
            vc = train[col].value_counts(dropna=False).head(20)
            pct = (vc / len(train) * 100).round(2)
            out = pd.DataFrame({"count": vc, "pct%": pct})
            if "inchikey14" in train.columns and col == "ingest_lib":
                uniq_ik = train.groupby(col, dropna=False)["inchikey14"].nunique()
                out["uniq_ik14"] = uniq_ik.reindex(vc.index)
            if "molecule_id" in train.columns and col == "ingest_lib":
                uniq_mid = train.groupby(col, dropna=False)["molecule_id"].nunique()
                out["uniq_mol_id"] = uniq_mid.reindex(vc.index)
            print(out.to_string())
        if col in test.columns:
            print(f"\n--- TEST: {col} (top 20 of {test[col].nunique()} unique, nulls={test[col].isna().sum():,}) ---")
            vc = test[col].value_counts(dropna=False).head(20)
            pct = (vc / len(test) * 100).round(2)
            print(pd.DataFrame({"count": vc, "pct%": pct}).to_string())

    print("\n" + "=" * 80)
    print("4. ENVEDA-NP-EXAMPLES DETAILED ANALYSIS & OVERLAP")
    print("=" * 80)
    if "ingest_lib" in train.columns:
        np_mask = train["ingest_lib"].astype(str).str.contains("enveda", case=False, na=False)
        print(f"Rows matching 'enveda' in ingest_lib: {np_mask.sum():,}")
        print(train.loc[np_mask, "ingest_lib"].value_counts().to_string())
        enveda_df = train.loc[np_mask]
        other_df = train.loc[~np_mask]
        for id_col in ["inchikey14", "normalized_smiles", "molecular_formula", "molecule_id"]:
            if id_col in train.columns:
                e_set = set(enveda_df[id_col].dropna().unique())
                o_set = set(other_df[id_col].dropna().unique())
                inter = e_set & o_set
                print(f"  {id_col:20s}: enveda_uniq={len(e_set):,}, other_uniq={len(o_set):,}, overlap={len(inter):,} ({100*len(inter)/max(len(e_set),1):.1f}%)")
        # Which libraries overlap with enveda-np-examples inchikey14?
        if "inchikey14" in train.columns:
            e_ik = set(enveda_df["inchikey14"].dropna().unique())
            ov_by_lib = (
                other_df[other_df["inchikey14"].isin(e_ik)]
                .groupby("ingest_lib")["inchikey14"]
                .agg(["count", "nunique"])
                .sort_values("nunique", ascending=False)
            )
            print("\nOverlap of enveda-np-examples inchikey14 with other libraries:")
            print(ov_by_lib.to_string())
        # Distribution of adducts, ionization_mode, instrument_type, collision energy in enveda-np-examples
        for col in ["adduct", "ionization_mode", "instrument_type", "collision_energy_orig_units"]:
            if col in enveda_df.columns:
                print(f"\n  enveda-np-examples {col}:")
                print(enveda_df[col].value_counts(dropna=False).head(15).to_string())
        if "molecule_id" in enveda_df.columns:
            spm = enveda_df.groupby("molecule_id").size()
            fmt_quantiles(spm, "enveda-np-examples spectra per molecule_id")
        if "inchikey14" in enveda_df.columns:
            spik = enveda_df.groupby("inchikey14").size()
            fmt_quantiles(spik, "enveda-np-examples spectra per inchikey14")

    print("\n" + "=" * 80)
    print("5. NUMERIC DISTRIBUTIONS & SPECTRA PER MOLECULE (TRAIN vs TEST)")
    print("=" * 80)
    num_candidates = [
        "precursor_error_ppm", "precursor_mz", "exact_mass", "exact_mol_wt",
        "num_peaks", "num_peaks_calc", "base_peak_intensity", "base_peak_intensity_calc",
        "collision_energy", "collision_energy_ev", "collision_energy_orig",
    ]
    for col in num_candidates:
        if col in train.columns and pd.api.types.is_numeric_dtype(train[col]):
            fmt_quantiles(train[col], f"train.{col}")
        if col in test.columns and pd.api.types.is_numeric_dtype(test[col]):
            fmt_quantiles(test[col], f"test.{col}")

    if "molecule_id" in train.columns:
        fmt_quantiles(train.groupby("molecule_id").size(), "train spectra per molecule_id")
    if "inchikey14" in train.columns:
        fmt_quantiles(train.groupby("inchikey14").size(), "train spectra per inchikey14")
    if "molecule_id" in test.columns:
        fmt_quantiles(test.groupby("molecule_id").size(), "test spectra per molecule_id")

    print("\n" + "=" * 80)
    print("6. TEST vs TRAIN OVERLAP CHECK (Visible Test Set Verification)")
    print("=" * 80)
    common_cols = [c for c in test.columns if c in train.columns and c not in array_cols]
    print("Common non-array columns:", common_cols)
    test_only_cols = [c for c in test.columns if c not in train.columns]
    train_only_cols = [c for c in train.columns if c not in test.columns and not c.endswith("_calc")]
    print("Test-only columns:", test_only_cols)
    print("Train-only columns:", train_only_cols)

    for col in ["molecule_id", "spectrum_id"]:
        if col in test.columns and col in train.columns:
            t_set = set(test[col].dropna().unique())
            tr_set = set(train[col].dropna().unique())
            ov = t_set & tr_set
            print(f"  {col}: test_uniq={len(t_set):,}, overlap_with_train={len(ov):,} ({100*len(ov)/max(len(t_set),1):.1f}%)")
            if len(ov) > 0 and "ingest_lib" in train.columns:
                libs = train.loc[train[col].isin(ov), "ingest_lib"].value_counts()
                print(f"    Matched train ingest_lib for test.{col}:\n{libs.to_string()}")

    # Also check exact precursor_mz + adduct match or spectrum_id match
    if "precursor_mz" in test.columns and "precursor_mz" in train.columns:
        test_pmz = set(test["precursor_mz"].round(5).dropna().unique())
        enveda_pmz = set(train.loc[train["ingest_lib"].astype(str).str.contains("enveda", case=False, na=False), "precursor_mz"].round(5).dropna().unique()) if "ingest_lib" in train.columns else set()
        print(f"  precursor_mz (round 5): test_uniq={len(test_pmz):,}, overlap_with_enveda_np={len(test_pmz & enveda_pmz):,}")

    # Check sample_submission alignment with test
    if "molecule_id" in test.columns and "molecule_id" in sub.columns:
        t_mids = set(test["molecule_id"].unique())
        s_mids = set(sub["molecule_id"].unique())
        print(f"  sample_submission vs test molecule_id: sub={len(s_mids):,}, test={len(t_mids):,}, exact_match={t_mids == s_mids}")

    print(f"\nDone in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
