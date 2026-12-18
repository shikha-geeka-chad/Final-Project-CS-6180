#!/usr/bin/env python3
"""Prepare strictly 0%-leak dataset for MSNovelist-10226 (FP10226 + Formula + Mass -> Canonical SMILES).

Sources (all precomputed exact RDKit 2026.03.3 10,226-bit packed FPs on disk):
  1. /workspace/casmi26/data/cv_benchmark/candidate_catalog.parquet + cand_fp10226_packed.npy (712,405 mols)
  2. /workspace/casmi26/data/packed_spectra/extlib_mega_10226_all/unique_ext_mols.parquet + fp10226_packed.npy (211,244 mols)

Strict 0%-Leak Exclusion Set (NON-NEGOTIABLE):
  - 100% of val_enveda_np (n=250)
  - 100% of val_fold0_np (n=1,000)
  - 100% of val_fold0_timstof (n=500)
  - 100% of fold == 0 AND is_enveda_np molecules in unique_canon_mols.parquet (n=55,039)
  Explicit assert: len(train_ik14 & excl_ik14) == 0.

Outputs in /workspace/casmi26/data/msnovelist_10226/ (~1.2 GB total):
  - fp_packed.npy        (N, 1279) uint8
  - smi_tokens.npy       (N, 160)  uint8  (BOS + tokens + EOS + PAD)
  - smi_lens.npy         (N,)      uint16 (including BOS and EOS)
  - elem_counts.npy      (N, 14)   float32 [C, H, N, O, P, S, F, Cl, Br, I, Si, B, Se, Other]
  - exact_mass.npy       (N,)      float32
  - dbe.npy              (N,)      float32 (degree of unsaturation / RDB)
  - is_val_internal.npy  (N,)      bool   (4,000-mol internal val split for training monitor)
  - canon_ik14.npy       (N,)      <U14
  - canon_smiles.parquet (N,)      (canon_ik14, canon_smiles, canon_formula, exact_mass, source)
  - vocab.json           tokenizer vocab + element order + metadata
"""

from __future__ import annotations

import json
import os
import re
import time
from collections import Counter

import numpy as np
import polars as pl

OUT_DIR = "/workspace/casmi26/data/msnovelist_10226"
BENCH_DIR = "/workspace/casmi26/data/cv_benchmark"
PACKED_DIR = "/workspace/casmi26/data/packed_spectra"
EXT_DIR = os.path.join(PACKED_DIR, "extlib_mega_10226_all")

MAX_SEQ_LEN = 160  # includes <BOS> and <EOS>, so max SMILES token count is 158
MIN_TOK_FREQ = 20

# Order of explicit elements (matches organic/NP chemistry + catch-all Other)
ELEMENTS = ["C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I", "Si", "B", "Se", "Other"]
ELEM_TO_IDX = {e: i for i, e in enumerate(ELEMENTS)}

SMI_REGEX = re.compile(r"(\[[^\]]+\]|Br|Cl|Si|Se|As|Te|%\d\d|[A-Za-z0-9@+\-=#$():.\\/])")
FORM_REGEX = re.compile(r"([A-Z][a-z]?)(\d*)")

SPECIAL_TOKENS = ["<PAD>", "<BOS>", "<EOS>", "<UNK>"]


def parse_formula_features(formula: str) -> tuple[np.ndarray, float]:
    """Return (14,) element counts and DBE = C + Si - (H + F + Cl + Br + I)/2 + (N + P)/2 + 1."""
    counts = np.zeros(len(ELEMENTS), dtype=np.float32)
    if not formula:
        return counts, 0.0
    for el, cnt_str in FORM_REGEX.findall(formula):
        cnt = float(int(cnt_str)) if cnt_str else 1.0
        idx = ELEM_TO_IDX.get(el, ELEM_TO_IDX["Other"])
        counts[idx] += cnt
    # Standard Ring + Double Bond Equivalents (RDB / DBE)
    c = counts[0] + counts[10]  # C + Si
    h_hal = counts[1] + counts[6] + counts[7] + counts[8] + counts[9]  # H + F + Cl + Br + I
    n_p = counts[2] + counts[4]  # N + P
    dbe = c - 0.5 * h_hal + 0.5 * n_p + 1.0
    return counts, float(dbe)


def main() -> None:
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Build Strict 0%-Leak Exclusion Set
    # ------------------------------------------------------------------
    um = pl.read_parquet(
        os.path.join(PACKED_DIR, "unique_canon_mols.parquet"),
        columns=["canon_ik14", "fold", "is_enveda_np"],
    )
    val_env = pl.read_parquet(os.path.join(BENCH_DIR, "val_enveda_np_gt.parquet"), columns=["canon_ik14"])
    val_f0_np = pl.read_parquet(os.path.join(BENCH_DIR, "val_fold0_np_gt.parquet"), columns=["canon_ik14"])
    val_f0_ts = pl.read_parquet(os.path.join(BENCH_DIR, "val_fold0_timstof_gt.parquet"), columns=["canon_ik14"])

    val_env_iks = set(val_env["canon_ik14"].to_list())
    val_f0_np_iks = set(val_f0_np["canon_ik14"].to_list())
    val_f0_ts_iks = set(val_f0_ts["canon_ik14"].to_list())
    fold0_iks = set(um.filter(pl.col("fold") == 0)["canon_ik14"].to_list())
    env_flag_iks = set(um.filter(pl.col("is_enveda_np"))["canon_ik14"].to_list())

    excl_iks = val_env_iks | val_f0_np_iks | val_f0_ts_iks | fold0_iks | env_flag_iks
    print(
        f"[prep] Strict exclusion set: val_enveda_np={len(val_env_iks)}, "
        f"val_fold0_np={len(val_f0_np_iks)}, val_fold0_timstof={len(val_f0_ts_iks)}, "
        f"fold0_all={len(fold0_iks)}, is_enveda_np={len(env_flag_iks)} -> union={len(excl_iks):,}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 2. Load Candidate Catalog (712.4K) + ExtLib-Mega (211.2K)
    # ------------------------------------------------------------------
    cat = pl.read_parquet(
        os.path.join(BENCH_DIR, "candidate_catalog.parquet"),
        columns=["cand_idx", "canon_ik14", "canon_smiles", "canon_formula", "exact_mass"],
    )
    cat_fp = np.load(os.path.join(BENCH_DIR, "cand_fp10226_packed.npy"), mmap_mode="r")
    assert len(cat) == cat_fp.shape[0]

    ext = pl.read_parquet(
        os.path.join(EXT_DIR, "unique_ext_mols.parquet"),
        columns=["ext_mol_idx", "canon_ik14", "canon_smiles", "canon_formula", "exact_mass"],
    )
    ext_fp = np.load(os.path.join(EXT_DIR, "fp10226_packed.npy"), mmap_mode="r")
    assert len(ext) == ext_fp.shape[0]

    # Collect unique non-excluded single-component molecules with non-zero FPs
    seen_iks: set[str] = set()
    kept_records: list[tuple[str, str, str, float, int, int]] = []  # (ik, smi, form, mass, src, row_idx)
    n_removed_leak = 0
    n_removed_dot = 0
    n_removed_zero_fp = 0
    n_removed_stereo = 0
    n_removed_long = 0
    n_dups_ext = 0

    cat_nonzero = (cat_fp.sum(axis=1) > 0)
    ext_nonzero = (ext_fp.sum(axis=1) > 0)

    def ingest_source(df: pl.DataFrame, nonzero_mask: np.ndarray, src_id: int) -> None:
        nonlocal n_removed_leak, n_removed_dot, n_removed_zero_fp, n_removed_stereo, n_removed_long, n_dups_ext
        iks = df["canon_ik14"].to_list()
        smis = df["canon_smiles"].to_list()
        forms = df["canon_formula"].to_list()
        masses = df["exact_mass"].to_numpy()
        for i, (ik, smi, form, mass) in enumerate(zip(iks, smis, forms, masses)):
            if ik in excl_iks:
                n_removed_leak += 1
                continue
            if ik in seen_iks:
                n_dups_ext += 1
                continue
            if not nonzero_mask[i]:
                n_removed_zero_fp += 1
                continue
            if not smi or "." in smi:
                n_removed_dot += 1
                continue
            if "@" in smi or "/" in smi or "\\" in smi:
                n_removed_stereo += 1
                continue
            if not form or not np.isfinite(mass) or mass <= 10.0:
                continue
            seen_iks.add(ik)
            kept_records.append((ik, smi, form, float(mass), src_id, i))

    ingest_source(cat, cat_nonzero, src_id=0)
    ingest_source(ext, ext_nonzero, src_id=1)

    print(
        f"[prep] Raw kept before token/len filter: {len(kept_records):,} | "
        f"removed_leak_rows={n_removed_leak:,} | ext_dups={n_dups_ext:,} | "
        f"dots={n_removed_dot:,} | zero_fp={n_removed_zero_fp} | stereo={n_removed_stereo}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 3. Tokenize SMILES & Build Clean Vocabulary
    # ------------------------------------------------------------------
    tok_counts: Counter[str] = Counter()
    tok_lists: list[list[str]] = []
    valid_idx: list[int] = []

    for idx, rec in enumerate(kept_records):
        smi = rec[1]
        toks = SMI_REGEX.findall(smi)
        if "".join(toks) != smi:
            continue
        if len(toks) > MAX_SEQ_LEN - 2:
            n_removed_long += 1
            continue
        tok_counts.update(toks)
        tok_lists.append(toks)
        valid_idx.append(idx)

    # Keep tokens with count >= MIN_TOK_FREQ
    vocab_tokens = SPECIAL_TOKENS + sorted(
        [t for t, c in tok_counts.items() if c >= MIN_TOK_FREQ]
    )
    tok_to_id = {t: i for i, t in enumerate(vocab_tokens)}
    assert len(vocab_tokens) <= 255, f"Vocab size {len(vocab_tokens)} exceeds uint8!"

    # Filter out molecules containing any rare out-of-vocab token so decoder never needs <UNK>
    final_records: list[tuple[str, str, str, float, int, int]] = []
    final_toks: list[list[str]] = []
    n_removed_rare_tok = 0
    for rec_idx, toks in zip(valid_idx, tok_lists):
        if all(t in tok_to_id for t in toks):
            final_records.append(kept_records[rec_idx])
            final_toks.append(toks)
        else:
            n_removed_rare_tok += 1

    # Verify 100% of val_enveda_np tokens are covered by vocab!
    val_env_full = pl.read_parquet(os.path.join(BENCH_DIR, "val_enveda_np_gt.parquet"), columns=["canon_smiles"])
    missing_val_toks = set()
    for s in val_env_full["canon_smiles"].to_list():
        for t in SMI_REGEX.findall(s):
            if t not in tok_to_id:
                missing_val_toks.add(t)
    assert len(missing_val_toks) == 0, f"val_enveda_np has uncovered tokens: {missing_val_toks}"

    # ------------------------------------------------------------------
    # 4. STRICT 0%-LEAK ASSERTION (NON-NEGOTIABLE)
    # ------------------------------------------------------------------
    train_ik14_set = {r[0] for r in final_records}
    assert len(train_ik14_set) == len(final_records), "Duplicate canon_ik14 detected!"
    overlap_all = train_ik14_set & excl_iks
    overlap_env = train_ik14_set & val_env_iks
    overlap_f0_np = train_ik14_set & val_f0_np_iks
    overlap_f0_ts = train_ik14_set & val_f0_ts_iks
    assert len(overlap_all) == 0, f"LEAK DETECTED! overlap_all={len(overlap_all)}"
    assert len(overlap_env) == 0, f"LEAK DETECTED! overlap_env={len(overlap_env)}"
    assert len(overlap_f0_np) == 0, f"LEAK DETECTED! overlap_f0_np={len(overlap_f0_np)}"
    assert len(overlap_f0_ts) == 0, f"LEAK DETECTED! overlap_f0_ts={len(overlap_f0_ts)}"
    print(
        f"[prep] STRICT 0%-LEAK ASSERTION PASSED: len(train_ik14 & val_ik14) == 0 "
        f"(train={len(final_records):,}, excl={len(excl_iks):,}, removed_long={n_removed_long:,}, "
        f"removed_rare_tok={n_removed_rare_tok:,}, vocab={len(vocab_tokens)})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 5. Pack Contiguous Arrays & Deterministic 4,000-mol Internal Val Split
    # ------------------------------------------------------------------
    n = len(final_records)
    rng = np.random.default_rng(20261209)
    perm = rng.permutation(n)
    final_records = [final_records[i] for i in perm]
    final_toks = [final_toks[i] for i in perm]

    # Separate source indices for fast vectorized slicing of packed FPs
    fp_packed = np.empty((n, 1279), dtype=np.uint8)
    src0_out, src0_in = [], []
    src1_out, src1_in = [], []
    for i, r in enumerate(final_records):
        if r[4] == 0:
            src0_out.append(i)
            src0_in.append(r[5])
        else:
            src1_out.append(i)
            src1_in.append(r[5])
    fp_packed[np.asarray(src0_out, dtype=np.int64)] = cat_fp[np.asarray(src0_in, dtype=np.int64)]
    fp_packed[np.asarray(src1_out, dtype=np.int64)] = ext_fp[np.asarray(src1_in, dtype=np.int64)]

    # Verify zero all-zero rows
    assert int((fp_packed.sum(axis=1) == 0).sum()) == 0, "Zero FP row found!"

    bos_id = tok_to_id["<BOS>"]
    eos_id = tok_to_id["<EOS>"]
    pad_id = tok_to_id["<PAD>"]

    smi_tokens = np.full((n, MAX_SEQ_LEN), pad_id, dtype=np.uint8)
    smi_lens = np.empty(n, dtype=np.uint16)
    elem_counts = np.empty((n, len(ELEMENTS)), dtype=np.float32)
    exact_mass = np.empty(n, dtype=np.float32)
    dbe = np.empty(n, dtype=np.float32)

    for i, (rec, toks) in enumerate(zip(final_records, final_toks)):
        L = len(toks) + 2
        smi_tokens[i, 0] = bos_id
        smi_tokens[i, 1 : L - 1] = [tok_to_id[t] for t in toks]
        smi_tokens[i, L - 1] = eos_id
        smi_lens[i] = L
        ec, db = parse_formula_features(rec[2])
        elem_counts[i] = ec
        exact_mass[i] = rec[3]
        dbe[i] = db

    # Internal val split: first 4,000 molecules (after random permutation)
    is_val_internal = np.zeros(n, dtype=bool)
    is_val_internal[:4000] = True

    # Save arrays
    np.save(os.path.join(OUT_DIR, "fp_packed.npy"), fp_packed)
    np.save(os.path.join(OUT_DIR, "smi_tokens.npy"), smi_tokens)
    np.save(os.path.join(OUT_DIR, "smi_lens.npy"), smi_lens)
    np.save(os.path.join(OUT_DIR, "elem_counts.npy"), elem_counts)
    np.save(os.path.join(OUT_DIR, "exact_mass.npy"), exact_mass)
    np.save(os.path.join(OUT_DIR, "dbe.npy"), dbe)
    np.save(os.path.join(OUT_DIR, "is_val_internal.npy"), is_val_internal)

    meta_df = pl.DataFrame(
        {
            "canon_ik14": [r[0] for r in final_records],
            "canon_smiles": [r[1] for r in final_records],
            "canon_formula": [r[2] for r in final_records],
            "exact_mass": exact_mass,
            "source": np.array([r[4] for r in final_records], dtype=np.uint8),
            "is_val_internal": is_val_internal,
        }
    )
    meta_df.write_parquet(os.path.join(OUT_DIR, "molecules.parquet"))

    vocab_meta = {
        "vocab": vocab_tokens,
        "tok_to_id": tok_to_id,
        "pad_id": pad_id,
        "bos_id": bos_id,
        "eos_id": eos_id,
        "unk_id": tok_to_id["<UNK>"],
        "max_seq_len": MAX_SEQ_LEN,
        "elements": ELEMENTS,
        "n_total": n,
        "n_train": int((~is_val_internal).sum()),
        "n_val_internal": int(is_val_internal.sum()),
        "n_from_cat": len(src0_out),
        "n_from_ext_novel": len(src1_out),
        "n_excluded_union": len(excl_iks),
        "n_removed_leak_rows": n_removed_leak,
        "n_removed_dot": n_removed_dot,
        "n_removed_long": n_removed_long,
        "n_removed_rare_tok": n_removed_rare_tok,
        "build_sec": round(time.time() - t0, 2),
    }
    with open(os.path.join(OUT_DIR, "vocab.json"), "w") as f:
        json.dump(vocab_meta, f, indent=2)

    total_mb = sum(
        os.path.getsize(os.path.join(OUT_DIR, fn))
        for fn in os.listdir(OUT_DIR)
        if os.path.isfile(os.path.join(OUT_DIR, fn))
    ) / 1e6
    print(
        f"[prep] DONE in {time.time() - t0:.1f}s | N={n:,} (train={vocab_meta['n_train']:,}, "
        f"val_int={vocab_meta['n_val_internal']:,} | cat={len(src0_out):,}, ext_novel={len(src1_out):,}) | "
        f"vocab={len(vocab_tokens)} | disk={total_mb:.1f} MB",
        flush=True,
    )


if __name__ == "__main__":
    main()
