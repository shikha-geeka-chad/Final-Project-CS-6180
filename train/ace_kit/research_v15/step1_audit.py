#!/usr/bin/env python3
"""Step 1 Quantitative Error & Gap Audit for Ace v15."""
from __future__ import annotations

import json
import pickle
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

ROOT = Path("/workspace/casmi26")
OOF464 = ROOT / "research_v13" / "oof464_ace_v13_weapons_exact.parquet"
FULL_S3 = ROOT / "research_recall_550" / "stage1_stage3_merged_0leak.parquet"
DATA_CACHE_F0 = ROOT / "checkpoints" / "glacier_posneg" / "fold0" / "data_cache_fold0.pkl"
MSALIGN_CACHE = ROOT / "data" / "msalign_cache"
PACKED = ROOT / "data" / "packed_spectra"


def z1d(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    ok = np.isfinite(v)
    if int(ok.sum()) < 2:
        return np.zeros_like(v)
    sd = float(v[ok].std())
    return np.where(ok, (v - float(v[ok].mean())) / sd, 0.0) if sd > 1e-8 else np.zeros_like(v)


def main() -> None:
    df = pd.read_parquet(OOF464)
    print(f"=== OOF464 columns ({len(df.columns)}): ===")
    print(list(df.columns))
    print(f"Rows: {len(df)}, Queries: {df['qid'].nunique()}")

    # 1. Exact breakdown by panel & eff_mode
    q_meta = df.groupby("qid", sort=False).first()
    print("\n=== Query counts by (panel, eff_mode) ===")
    print(q_meta.groupby(["panel", "eff_mode"]).size())

    # 2. Standalone MRR@25 (strict pessimistic tie-breaking) for EVERY model column
    score_cols = [
        "ace_v13_glacier_5f", "glacier_v1_5f", "fiora_v2_5f", "ace_v13_physcross_5f",
        "iceberg_posneg", "isomercross_pro", "cosmo_8arch_z", "cosmo_fd2",
        "ace_msalign_super_z", "ace_msalign_v4_z", "ace_fragcross_z",
        "fp3_10226_z", "s2v2_fused", "dreams_10226_fused", "jnliang_v10_cv", "pop_z",
    ]
    score_cols = [c for c in score_cols if c in df.columns]

    print("\n=== STANDALONE MRR@25 ON CLEAN464 (STRICT PESSIMISTIC) ===")
    hdr = f"{'model':22s} | {'c464':7s} | {'enp241':7s} | {'c223':7s} | {'pos':7s} | {'dual':7s} | {'neg':7s} | {'na_k':7s}"
    print(hdr)
    print("-" * len(hdr))
    z_mats = {}
    for col in score_cols:
        arr_z = np.zeros(len(df), dtype=np.float64)
        by_b = defaultdict(list)
        for qid, g in df.groupby("qid", sort=False):
            idx = g.index.to_numpy()
            v = g[col].to_numpy(dtype=np.float64)
            arr_z[idx] = z1d(v)
            it = g["is_true"].to_numpy(dtype=bool)
            if not it.any():
                continue
            t = int(np.argmax(it))
            tv = v[t] if np.isfinite(v[t]) else -1e18
            others = np.where(np.isfinite(v), v, -1e18)
            rk = 1 + int((np.delete(others, t) >= tv).sum())
            rr = 1.0 / rk if rk <= 25 else 0.0
            pnl = str(g["panel"].iloc[0])
            mg = str(g["eff_mode"].iloc[0])
            by_b["c464"].append(rr)
            by_b["enp241" if pnl == "val_enveda_np" else "c223"].append(rr)
            by_b[mg].append(rr)
        z_mats[col] = arr_z
        print(
            f"{col:22s} | {np.mean(by_b['c464']):.5f} | {np.mean(by_b['enp241']):.5f} | "
            f"{np.mean(by_b['c223']):.5f} | {np.mean(by_b['pos_only']):.5f} | "
            f"{np.mean(by_b['dual_mode']):.5f} | {np.mean(by_b['neg_only']):.5f} | "
            f"{np.mean(by_b['na_k']):.5f}"
        )

    # 3. Inspect WHY clean223 vs enp241 differs so starkly for FragCross & MSAlign & PhysCross!
    print("\n=== INSPECT CLEAN223 vs ENP241 CANDIDATE POOL & SPECTRUM PROPERTIES ===")
    for pnl, sub in df.groupby("panel"):
        csz = sub.groupby("qid").size()
        n_q = sub["qid"].nunique()
        # Check if same formula or mixed formula
        print(f"  panel={pnl:15s} n_q={n_q:3d} cands_med={csz.median():.1f} cands_mean={csz.mean():.1f} max={csz.max()}")

    # Check data_cache_fold0.pkl vg_neg, vg_na, vg_pos, vg_enveda_np details!
    with open(DATA_CACHE_F0, "rb") as f:
        dc = pickle.load(f)
    print("\n=== DATA_CACHE_FOLD0.PKL VAL GROUPS DETAILS ===")
    for k in ("vg_neg", "vg_na", "vg_pos", "vg_enveda_np"):
        groups = dc[k]
        ads = Counter()
        insts = Counter()
        ces = []
        n_specs_list = []
        n_pks_list = []
        max_ints = []
        for gid, form, recs, cands in groups:
            n_specs_list.append(len(recs))
            for rec in recs:
                # rec format: inspect length
                ads[str(rec[4])] += 1
                ces.append(float(rec[5]))
                insts[str(rec[6])] += 1
                pks = rec[8]
                n_pks_list.append(len(pks))
                if len(pks) > 0:
                    max_ints.append(float(pks[:, 1].max()))
        print(f"  {k:14s}: n_mols={len(groups):3d}, med_specs={np.median(n_specs_list):.1f}, med_pks={np.median(n_pks_list):.1f}, max_int_med={np.median(max_ints):.3f}")
        print(f"    adducts: {dict(ads.most_common(8))}")
        print(f"    insts:   {dict(insts.most_common(8))}")
        print(f"    ce p10/p50/p90: {np.percentile(ces, [10, 50, 90])}")

    # 4. Inspect msalign_cache/spec_meta.npz AND packed_spectra adduct/polarity/source breakdown!
    print("\n=== MSALIGN_CACHE / FRAGCROSS_CACHE SPEC_META BREAKDOWN ===")
    meta = np.load(MSALIGN_CACHE / "spec_meta.npz")
    print("  spec_meta keys:", list(meta.keys()))
    pol = meta["polarity"]
    ad = meta["adduct_id"]
    sf = meta["src_flags"]
    ce = meta["ce_ev"]
    print(f"  total specs: {len(pol):,} | src0(train.pq)={(sf==0).sum():,} | src1(extlib)={(sf==1).sum():,}")
    print(f"  polarity: neg={(pol==0).sum():,} ({(pol==0).mean()*100:.1f}%), pos={(pol==1).sum():,} ({(pol==1).mean()*100:.1f}%)")
    ad_cnt = Counter(ad.tolist())
    ad_vocab = json.loads((PACKED / "adduct_vocab.json").read_text())
    id_to_ad = {}
    if isinstance(ad_vocab, dict):
        if "adduct_to_id" in ad_vocab and isinstance(ad_vocab["adduct_to_id"], dict):
            id_to_ad = {int(v): str(k) for k, v in ad_vocab["adduct_to_id"].items()}
        elif "id_to_adduct" in ad_vocab and isinstance(ad_vocab["id_to_adduct"], dict):
            id_to_ad = {int(k): str(v) for k, v in ad_vocab["id_to_adduct"].items()}
        elif "id_to_adduct" in ad_vocab and isinstance(ad_vocab["id_to_adduct"], list):
            id_to_ad = {i: str(v) for i, v in enumerate(ad_vocab["id_to_adduct"])}
        else:
            for k, v in ad_vocab.items():
                if isinstance(v, int):
                    id_to_ad[v] = str(k)
    elif isinstance(ad_vocab, list):
        id_to_ad = {i: str(v) for i, v in enumerate(ad_vocab)}
    print("  top 15 adducts in spec_meta:")
    for aid, cnt in ad_cnt.most_common(15):
        print(f"    id={aid:2d} ({id_to_ad.get(aid, '?'):18s}): {cnt:9,d}")
    print(f"  ce_ev < 0 (missing): {(ce < 0).sum():,} ({(ce < 0).mean()*100:.1f}%)")

    # Check tan_max_other & candidate pool properties across panels
    print("\n=== TANIMOTO HARDNESS BY PANEL ===")
    for pnl, sub in df.groupby("panel"):
        tm = sub.groupby("qid")["tan_max_other"].first()
        print(f"  {pnl:15s}: tan_max_other mean={tm.mean():.4f} med={tm.median():.4f}")

    # Check train_records in data_cache_fold0 vs spec_meta!
    print("\n=== TRAIN_RECORDS IN DATA_CACHE_FOLD0 ===")
    tr_recs = dc["train_records"]
    tr_ads = Counter(str(r[3]) for r in tr_recs)
    tr_insts = Counter(str(r[5]) for r in tr_recs)
    tr_mols = len(set(str(r[0]) for r in tr_recs))
    print(f"  n_recs={len(tr_recs):,}, n_unique_mols={tr_mols:,}")
    print(f"  top adducts: {dict(tr_ads.most_common(10))}")
    print(f"  top insts:   {dict(tr_insts.most_common(10))}")

    # 5. Check FULL_S3 realistic pools standalone MRR@25 for every model!
    print("\n=== REALISTIC FULL +-10ppm POOLS (stage1_stage3_merged_0leak.parquet) ===")
    s3 = pd.read_parquet(FULL_S3)
    print("  s3 columns:", list(s3.columns))
    for vn in ("val_enveda_np", "val_fold0_timstof"):
        sub = s3[s3["val_name"] == vn]
        print(f"\n  [{vn}] n_mols={sub['molecule_id'].nunique()}, rows={len(sub)}")
        for col in ("gl3_f0", "fi2_f0", "px_f0", "fragcross_f0", "msalign_4v_z", "fp3_fused", "fpn_0leak_z", "s1_4way_msal_0leak"):
            if col not in sub.columns:
                continue
            mrrs, r1s = [], []
            for mid, g in sub.groupby("molecule_id", sort=False):
                it = g["is_true"].to_numpy(dtype=bool)
                if not it.any():
                    continue
                v = g[col].to_numpy(dtype=np.float64)
                t = int(np.argmax(it))
                tv = v[t] if np.isfinite(v[t]) else -1e18
                others = np.where(np.isfinite(v), v, -1e18)
                rk = 1 + int((np.delete(others, t) >= tv).sum())
                mrrs.append(1.0 / rk if rk <= 25 else 0.0)
                r1s.append(1.0 if rk == 1 else 0.0)
            print(f"    {col:22s}: MRR@25={np.mean(mrrs):.5f}  R@1={np.mean(r1s):.4f}")

    # 6. Pairwise correlations on clean464 across modes
    print("\n=== CORRELATION MATRIX (ALL clean464 vs neg_only+na_k) ===")
    key_cols = ["ace_v13_glacier_5f", "fiora_v2_5f", "ace_v13_physcross_5f", "cosmo_8arch_z", "ace_msalign_super_z", "ace_fragcross_z", "jnliang_v10_cv"]
    key_cols = [c for c in key_cols if c in z_mats]
    blind_mask = df["eff_mode"].isin(["neg_only", "na_k"]).to_numpy()
    print("  --- Overall clean464 ---")
    print("  " + " ".join(f"{c[:8]:>9s}" for c in key_cols))
    for c1 in key_cols:
        vals = [np.corrcoef(z_mats[c1], z_mats[c2])[0, 1] for c2 in key_cols]
        print(f"  {c1[:8]:8s} " + " ".join(f"{x:9.3f}" for x in vals))
    print("  --- Blind (neg_only + na_k) ONLY ---")
    for c1 in key_cols:
        vals = [np.corrcoef(z_mats[c1][blind_mask], z_mats[c2][blind_mask])[0, 1] for c2 in key_cols]
        print(f"  {c1[:8]:8s} " + " ".join(f"{x:9.3f}" for x in vals))


if __name__ == "__main__":
    main()
