#!/usr/bin/env python3
"""Deep error & data availability audit for Ace v15 design."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/workspace/casmi26")
OOF464 = ROOT / "research_v13" / "oof464_ace_v13_weapons_exact.parquet"
FULL_S3 = ROOT / "research_recall_550" / "stage1_stage3_merged_0leak.parquet"
PACKED = ROOT / "data" / "packed_spectra"
MSALIGN_CACHE = ROOT / "data" / "msalign_cache"
V14_CFG = json.loads((ROOT / "submit" / "v14_gold_config.json").read_text())


def z1d(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    ok = np.isfinite(v)
    if int(ok.sum()) < 2:
        return np.zeros_like(v)
    sd = float(v[ok].std())
    return np.where(ok, (v - float(v[ok].mean())) / sd, 0.0) if sd > 1e-8 else np.zeros_like(v)


def hybrid_zrrf(cols_w: list[tuple[np.ndarray, float]], rrf_alpha: float = 0.25, k_rrf: float = 4.0) -> np.ndarray:
    n = len(cols_w[0][0])
    z_lin = np.zeros(n, dtype=np.float64)
    rrf = np.zeros(n, dtype=np.float64)
    w_tot = 0.0
    n_act = 0
    for arr, w in cols_w:
        if w <= 0.0:
            continue
        ok = np.isfinite(arr)
        if int(ok.sum()) < 2:
            continue
        z_lin += w * z1d(arr)
        o = np.argsort(-np.where(ok, arr, -1e18), kind="stable")
        rk = np.empty(n, dtype=np.float64)
        rk[o] = np.arange(n, dtype=np.float64)
        rrf += w * np.where(ok, 1.0 / (k_rrf + rk), 0.0)
        w_tot += w
        n_act += 1
    if w_tot <= 0.0:
        return np.zeros(n, dtype=np.float64)
    z_lin = z1d(z_lin / w_tot)
    if rrf_alpha > 0.0 and n_act >= 2:
        return z1d((1.0 - rrf_alpha) * z_lin + rrf_alpha * z1d(rrf / w_tot))
    return z_lin


def main() -> None:
    df = pd.read_parquet(OOF464)
    w_modes = V14_CFG["fusion"]["family_weights_by_mode"]

    # Map v14 config keys to exact OOF464 columns
    col_map = {
        "gl3": "ace_v13_glacier_5f",
        "fi2": "fiora_v2_5f",
        "px": "ace_v13_physcross_5f",
        "ice": "iceberg_posneg",
        "icx": "isomercross_pro",
        "cos8": "cosmo_8arch_z",
        "ma": "ace_msalign_super_z",
        "fc": "ace_fragcross_z",
        "fp3": "fp3_10226_z",
        "e160_4p": "jnliang_v10_cv",
    }

    buckets = defaultdict(list)
    err_by_mode = Counter()
    err_solved_by_gl_fi = Counter()
    for qid, g in df.groupby("qid", sort=False):
        mg = str(g["eff_mode"].iloc[0])
        pnl = str(g["panel"].iloc[0])
        wm = w_modes[mg]
        cols_w = [(g[col_map[k]].to_numpy(dtype=np.float64), float(w)) for k, w in wm.items() if w > 0.0]
        sc = hybrid_zrrf(cols_w)
        it = g["is_true"].to_numpy(dtype=bool)
        t = int(np.argmax(it))
        rk = 1 + int((np.delete(sc, t) >= sc[t]).sum())
        rr = 1.0 / rk if rk <= 25 else 0.0
        r1 = 1.0 if rk == 1 else 0.0
        buckets["clean464"].append((rr, r1))
        buckets["enp241" if pnl == "val_enveda_np" else "clean223"].append((rr, r1))
        buckets[mg].append((rr, r1))
        if rk > 1:
            err_by_mode[mg] += 1
            # Check if GL3 or FI2 got R@1 on this error
            for fam in ("gl3", "fi2", "px", "cos8", "ma", "fc", "e160_4p"):
                v = g[col_map[fam]].to_numpy(dtype=np.float64)
                rf = 1 + int((np.delete(v, t) >= v[t]).sum())
                if rf == 1:
                    err_solved_by_gl_fi[(mg, fam)] += 1

    print("=== EXACT ACE v14 (v14_gold_config.json) STANDALONE ENSEMBLE ON CLEAN464 ===")
    for k in ("clean464", "enp241", "clean223", "pos_only", "dual_mode", "neg_only", "na_k"):
        vals = buckets[k]
        print(f"  {k:12s} (n={len(vals):3d}): MRR@25={np.mean([x[0] for x in vals]):.5f}  R@1={np.mean([x[1] for x in vals]):.4f}")

    print("\n=== ACE v14 RANK-1 ERRORS BY MODE & WHICH FAMILIES ALREADY SOLVE THEM ===")
    for mg in ("pos_only", "dual_mode", "neg_only", "na_k"):
        s = {fam: err_solved_by_gl_fi[(mg, fam)] for fam in ("gl3", "fi2", "px", "cos8", "ma", "fc", "e160_4p")}
        print(f"  {mg:10s}: {err_by_mode[mg]:2d} errors | solved_by={s}")

    # Check inst_id / lib_id in packed_spectra for spec_meta!
    meta = np.load(MSALIGN_CACHE / "spec_meta.npz")
    sf = meta["src_flags"]
    orig_rows = meta["orig_rows"]
    tr_inst = np.load(PACKED / "inst_id.npy")
    tr_lib = np.load(PACKED / "lib_id.npy")
    mv = json.loads((PACKED / "meta_vocab.json").read_text())
    print("\n=== PACKED_SPECTRA META_VOCAB ===")
    print(json.dumps(mv, indent=2))
    m0 = sf == 0
    inst_cnt = Counter(tr_inst[orig_rows[m0]].tolist())
    lib_cnt = Counter(tr_lib[orig_rows[m0]].tolist())
    print("  src0 inst_id counts:", dict(inst_cnt))
    print("  src0 lib_id counts:", dict(lib_cnt))

    # Check GLACIER-v3 + FIORA-v2 + PhysCross + MSAlign + FragCross on realistic full pools!
    s3 = pd.read_parquet(FULL_S3)
    print("\n=== REALISTIC FULL +-10ppm POOLS: ACE v14 STAGE-3 ENSEMBLE BREAKDOWN ===")
    for vn in ("val_enveda_np", "val_fold0_timstof"):
        sub = s3[s3["val_name"] == vn]
        m_nopop, m_pop, m_no_fc, m_no_px = [], [], [], []
        for mid, g in sub.groupby("molecule_id", sort=False):
            it = g["is_true"].to_numpy(dtype=bool)
            if not it.any():
                continue
            t = int(np.argmax(it))
            c = {k: g[k].to_numpy(dtype=np.float64) for k in ("gl3_f0", "fi2_f0", "px_f0", "fragcross_f0", "msalign_4v_z", "fp3_fused", "pop_full")}
            sc_v14 = hybrid_zrrf([(c["gl3_f0"], 0.28), (c["fi2_f0"], 0.20), (c["px_f0"], 0.16), (c["fragcross_f0"], 0.12), (c["msalign_4v_z"], 0.14), (c["fp3_fused"], 0.10)])
            sc_pop = z1d(sc_v14 + 0.18 * z1d(c["pop_full"]))
            sc_nofc = hybrid_zrrf([(c["gl3_f0"], 0.32), (c["fi2_f0"], 0.23), (c["px_f0"], 0.18), (c["msalign_4v_z"], 0.16), (c["fp3_fused"], 0.11)])
            for arr, lst in ((sc_v14, m_nopop), (sc_pop, m_pop), (sc_nofc, m_no_fc)):
                rk = 1 + int((np.delete(arr, t) >= arr[t]).sum())
                lst.append(1.0 / rk if rk <= 25 else 0.0)
        print(f"  {vn:18s}: v14_nopop={np.mean(m_nopop):.5f} (without_fc={np.mean(m_no_fc):.5f}) | v14_withpop={np.mean(m_pop):.5f}")


if __name__ == "__main__":
    main()
