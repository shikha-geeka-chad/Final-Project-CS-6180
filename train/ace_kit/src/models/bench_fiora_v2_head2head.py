#!/usr/bin/env python3
"""Head-to-head benchmark: FIORA-PosNeg v2 Fold 0 vs FIORA-PosNeg v1 Fold 0 vs GLACIER-PosNeg vs jnliang V10.

Evaluates strictly on:
  1. clean223 (n=223: neg_np=106, na_k=46, pos_np=71) — 0%-leak across ALL 8 families
  2. Full Fold-0 forward panel (n=800: neg_np=350, na_k=200, pos_np=250) — 0%-leak for forward models
  3. val_enveda_np (n=241) — broken down by:
       - mode: pos_only (99), neg_only (17), dual_mode (125)
       - mass buckets: <300 Da, 300-500 Da, 500-750 Da, >750 Da
  4. Direct downstream impact when replacing FIORA v1 -> FIORA v2 inside the clean 464-mol 8-family
     C1 blend & V10-aware Rank-1 unlock gate!
"""
from __future__ import annotations

import json
import math
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path("/workspace/casmi26")
META_DIR = ROOT / "checkpoints" / "meta_ranker"
OOF_CLEAN_P = META_DIR / "oof_clean_8fam_v10_fold0.parquet"
OOF_10WAY_P = META_DIR / "oof_panel_10way_fold0.parquet"
V1_PREDS_P = ROOT / "checkpoints" / "fiora_posneg" / "fold0" / "val_preds_fiora_fold0.pkl"
V2_PREDS_P = ROOT / "checkpoints" / "fiora_posneg_v2" / "fold0" / "val_preds_fiora_v2_fold0.pkl"
V2_CKPT_P = ROOT / "checkpoints" / "fiora_posneg_v2" / "fold0" / "fiora_posneg_v2_fold0_fp16.pt"
OUT_JSON = ROOT / "checkpoints" / "fiora_posneg_v2" / "fold0" / "head2head_benchmark.json"

sys.path.insert(0, str(ROOT / "src" / "models"))
from calibrate_clean_8fam_v10 import zscore_1d, eval_mrr_r1, make_group_folds, evaluate_unlock_gate


def mass_bucket(m: float) -> str:
    if m < 300.0:
        return "<300"
    if m < 500.0:
        return "300-500"
    if m < 750.0:
        return "500-750"
    return ">750"


def main():
    import torch

    # 1. Verify checkpoint integrity (weights_only=True, strict=True, 0 NaN/Inf)
    ck = torch.load(str(V2_CKPT_P), map_location="cpu", weights_only=True)
    bad = sum((~torch.isfinite(v.float())).sum().item() for v in ck["state_dict"].values() if v.is_floating_point())
    assert bad == 0, f"Found {bad} NaN/Inf in {V2_CKPT_P}"
    import train_fiora_posneg as _fp1
    m_test = _fp1.FioraPosNegModel(**ck["config"])
    m_test.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in ck["state_dict"].items()}, strict=True)
    del m_test
    ckpt_mb = round(V2_CKPT_P.stat().st_size / 1e6, 2)
    print(f"[verify] {V2_CKPT_P.name}: {ckpt_mb} MB | weights_only=True, strict=True, nan_inf=0 | ep={ck.get('epoch')}", flush=True)

    # 2. Load v2 predictions and map exact candidate scores onto oof_clean_8fam_v10_fold0.parquet
    with open(V2_PREDS_P, "rb") as f:
        v2_p = pickle.load(f)
    v2_sc = v2_p["panel_scores"]  # {"hybrid": {"neg_np": {gid: arr}, ...}, "entropy": ..., "cosine": ...}

    with open(V1_PREDS_P, "rb") as f:
        v1_p = pickle.load(f)
    v1_sc = v1_p["panel_scores"]

    # Load data_cache_fold0 to know exact candidate index order inside panel_scores
    import gc
    gc.disable()
    with open(ROOT / "checkpoints" / "glacier_posneg" / "fold0" / "data_cache_fold0.pkl", "rb") as f:
        dc = pickle.load(f)
    gc.enable()

    # Build (panel, molecule_id, canon_smiles) -> score lookup for v2 (and sanity-verify v1 matches parquet!)
    dc_map = {"neg_np": dc["vg_neg"], "na_k": dc["vg_na"], "pos_np": dc["vg_pos"], "val_enveda_np": dc["vg_enveda_np"]}
    v2_lookup: dict[str, dict[tuple[str, str, str], float]] = {m: {} for m in ("hybrid", "entropy", "cosine")}
    v1_lookup: dict[tuple[str, str, str], float] = {}
    for pname, groups in dc_map.items():
        for gid, _, _, cands in groups:
            for mode in ("hybrid", "entropy", "cosine"):
                arr = v2_sc[mode][pname].get(gid)
                if arr is None:
                    continue
                for ci, (_, csmi) in enumerate(cands):
                    v2_lookup[mode][(pname, str(gid), str(csmi))] = float(arr[ci])
            arr1 = v1_sc["hybrid"][pname].get(gid)
            if arr1 is not None:
                for ci, (_, csmi) in enumerate(cands):
                    v1_lookup[(pname, str(gid), str(csmi))] = float(arr1[ci])

    df = pd.read_parquet(OOF_CLEAN_P)
    v2_hyb = np.array([v2_lookup["hybrid"].get((str(r.panel), str(r.molecule_id), str(r.canon_smiles)), np.nan) for r in df.itertuples(index=False)], dtype=np.float64)
    v2_ent = np.array([v2_lookup["entropy"].get((str(r.panel), str(r.molecule_id), str(r.canon_smiles)), np.nan) for r in df.itertuples(index=False)], dtype=np.float64)
    v2_cos = np.array([v2_lookup["cosine"].get((str(r.panel), str(r.molecule_id), str(r.canon_smiles)), np.nan) for r in df.itertuples(index=False)], dtype=np.float64)
    v1_chk = np.array([v1_lookup.get((str(r.panel), str(r.molecule_id), str(r.canon_smiles)), np.nan) for r in df.itertuples(index=False)], dtype=np.float64)

    max_diff_v1 = float(np.nanmax(np.abs(v1_chk - df["fiora_posneg"].to_numpy(dtype=np.float64))))
    print(f"[parity] v1_lookup vs parquet fiora_posneg max_abs_diff={max_diff_v1:.2e} | v2 NaN count={int(np.isnan(v2_hyb).sum())}", flush=True)
    assert int(np.isnan(v2_hyb).sum()) == 0, "NaNs found mapping v2 scores!"

    df["fiora_v2_hyb"] = v2_hyb.astype(np.float32)
    df["fiora_v2_ent"] = v2_ent.astype(np.float32)
    df["fiora_v2_cos"] = v2_cos.astype(np.float32)

    # Save updated clean 8-family parquet with fiora_v2 columns too? Keep original clean + add fiora_v2 columns!
    df.to_parquet(OOF_CLEAN_P, index=False)

    models_h2h = [
        ("fiora_v2_hyb", "FIORA-PosNeg v2 (hyb)"),
        ("fiora_v2_ent", "FIORA-PosNeg v2 (ent)"),
        ("fiora_v2_cos", "FIORA-PosNeg v2 (cos)"),
        ("fiora_posneg", "FIORA-PosNeg v1 (hyb)"),
        ("glacier_posneg", "GLACIER-PosNeg (F0)"),
        ("jnliang_v10", "jnliang V10 (final)"),
        ("jnliang_v10_cv", "jnliang V10 (cv)"),
    ]

    raw_mats: dict[str, dict[str, np.ndarray]] = {c: {} for c, _ in models_h2h}
    is_true: dict[str, np.ndarray] = {}
    q_rows = []
    for qid, g in df.groupby("qid", sort=False):
        q = str(qid)
        is_true[q] = g["is_true"].to_numpy(dtype=bool)
        t_mass = float(g.loc[g["is_true"], "exact_mass"].iloc[0])
        q_rows.append({
            "qid": q,
            "panel": str(g["panel"].iloc[0]),
            "true_ik14": str(g["true_ik14"].iloc[0]),
            "mode_group": str(g["mode_group"].iloc[0]),
            "exact_mass": t_mass,
            "mass_bin": mass_bucket(t_mass),
        })
        for c, _ in models_h2h:
            raw_mats[c][q] = g[c].to_numpy(dtype=np.float64)

    qm = pd.DataFrame(q_rows)
    c223_all = qm.loc[qm["panel"] != "val_enveda_np", "qid"].tolist()
    enp_all = qm.loc[qm["panel"] == "val_enveda_np", "qid"].tolist()

    slices = {
        "clean223_ALL": c223_all,
        "clean223_neg_np": qm.loc[qm["panel"] == "neg_np", "qid"].tolist(),
        "clean223_na_k": qm.loc[qm["panel"] == "na_k", "qid"].tolist(),
        "clean223_pos_np": qm.loc[qm["panel"] == "pos_np", "qid"].tolist(),
        "enp_ALL": enp_all,
        "enp_pos_only": qm.loc[(qm["panel"] == "val_enveda_np") & (qm["mode_group"] == "pos_only"), "qid"].tolist(),
        "enp_neg_only": qm.loc[(qm["panel"] == "val_enveda_np") & (qm["mode_group"] == "neg_only"), "qid"].tolist(),
        "enp_dual_mode": qm.loc[(qm["panel"] == "val_enveda_np") & (qm["mode_group"] == "dual_mode"), "qid"].tolist(),
        "enp_mass_<300": qm.loc[(qm["panel"] == "val_enveda_np") & (qm["mass_bin"] == "<300"), "qid"].tolist(),
        "enp_mass_300-500": qm.loc[(qm["panel"] == "val_enveda_np") & (qm["mass_bin"] == "300-500"), "qid"].tolist(),
        "enp_mass_500-750": qm.loc[(qm["panel"] == "val_enveda_np") & (qm["mass_bin"] == "500-750"), "qid"].tolist(),
        "enp_mass_>750": qm.loc[(qm["panel"] == "val_enveda_np") & (qm["mass_bin"] == ">750"), "qid"].tolist(),
    }

    h2h_table: dict[str, dict[str, Any]] = {}
    print("\n=== HEAD-TO-HEAD: FIORA v2 vs FIORA v1 vs GLACIER vs jnliang V10 ===")
    for sname, sqs in slices.items():
        h2h_table[sname] = {}
        line = f"{sname:18s} (n={len(sqs):3d}) | "
        parts = []
        for col, lbl in models_h2h:
            r = eval_mrr_r1(raw_mats[col], is_true, sqs)
            h2h_table[sname][col] = r
            if col in ("fiora_v2_hyb", "fiora_posneg", "glacier_posneg", "jnliang_v10", "jnliang_v10_cv"):
                short = {"fiora_v2_hyb": "FI2", "fiora_posneg": "FI1", "glacier_posneg": "GL", "jnliang_v10": "V10", "jnliang_v10_cv": "V10cv"}[col]
                parts.append(f"{short}={r['mrr']:.4f}")
        dv1 = h2h_table[sname]["fiora_v2_hyb"]["mrr"] - h2h_table[sname]["fiora_posneg"]["mrr"]
        parts.append(f"d(v2-v1)={dv1:+.4f}")
        print(line + " | ".join(parts))

    # Full Fold-0 800-mol forward comparison (neg=350, na=200, pos=250 — 100% OOF for both FIORA v1 and v2!)
    df10 = pd.read_parquet(OOF_10WAY_P)
    df10_800 = df10[df10["panel"] != "val_enveda_np"].copy()
    df10_800["qid"] = df10_800["panel"].astype(str) + "||" + df10_800["molecule_id"].astype(str)
    df10_800["fiora_v2_hyb"] = [
        v2_lookup["hybrid"].get((str(r.panel), str(r.molecule_id), str(r.canon_smiles)), np.nan)
        for r in df10_800.itertuples(index=False)
    ]
    full800_res = {}
    for pname in ("neg_np", "na_k", "pos_np"):
        sub = df10_800[df10_800["panel"] == pname]
        r1_m, r2_m, rg_m, tr_m = {}, {}, {}, {}
        for q, g in sub.groupby("qid", sort=False):
            qs = str(q)
            tr_m[qs] = g["is_true"].to_numpy(dtype=bool)
            r1_m[qs] = g["fiora_hyb"].to_numpy(dtype=np.float64)
            r2_m[qs] = g["fiora_v2_hyb"].to_numpy(dtype=np.float64)
            rg_m[qs] = g["glacier_raw"].to_numpy(dtype=np.float64)
        qlist = list(tr_m.keys())
        full800_res[pname] = {
            "fiora_v1": eval_mrr_r1(r1_m, tr_m, qlist),
            "fiora_v2": eval_mrr_r1(r2_m, tr_m, qlist),
            "glacier": eval_mrr_r1(rg_m, tr_m, qlist),
        }
    comp_v1 = 0.55 * full800_res["neg_np"]["fiora_v1"]["mrr"] + 0.25 * full800_res["na_k"]["fiora_v1"]["mrr"] + 0.20 * full800_res["pos_np"]["fiora_v1"]["mrr"]
    comp_v2 = 0.55 * full800_res["neg_np"]["fiora_v2"]["mrr"] + 0.25 * full800_res["na_k"]["fiora_v2"]["mrr"] + 0.20 * full800_res["pos_np"]["fiora_v2"]["mrr"]
    comp_gl = 0.55 * full800_res["neg_np"]["glacier"]["mrr"] + 0.25 * full800_res["na_k"]["glacier"]["mrr"] + 0.20 * full800_res["pos_np"]["glacier"]["mrr"]
    full800_res["comp_mrr"] = {
        "fiora_v1": round(comp_v1, 5), "fiora_v2": round(comp_v2, 5),
        "delta_v2_minus_v1": round(comp_v2 - comp_v1, 5), "glacier": round(comp_gl, 5),
    }
    print(
        f"\n=== FULL FOLD-0 FORWARD PANEL (n=800, 0%-leak) ===\n"
        f"  FIORA v1: comp={comp_v1:.5f} | neg={full800_res['neg_np']['fiora_v1']['mrr']:.5f} | na={full800_res['na_k']['fiora_v1']['mrr']:.5f} | pos={full800_res['pos_np']['fiora_v1']['mrr']:.5f}\n"
        f"  FIORA v2: comp={comp_v2:.5f} | neg={full800_res['neg_np']['fiora_v2']['mrr']:.5f} | na={full800_res['na_k']['fiora_v2']['mrr']:.5f} | pos={full800_res['pos_np']['fiora_v2']['mrr']:.5f}\n"
        f"  Delta (v2 - v1): comp={comp_v2-comp_v1:+.5f} | neg={full800_res['neg_np']['fiora_v2']['mrr']-full800_res['neg_np']['fiora_v1']['mrr']:+.5f} | "
        f"na={full800_res['na_k']['fiora_v2']['mrr']-full800_res['na_k']['fiora_v1']['mrr']:+.5f} | pos={full800_res['pos_np']['fiora_v2']['mrr']-full800_res['pos_np']['fiora_v1']['mrr']:+.5f}"
    )

    # Downstream 8-family C1 ensemble impact (FIORA v1 -> FIORA v2 drop-in replacement!)
    c_all = ["jnliang_v10", "jnliang_v10_cv", "glacier_posneg", "fiora_posneg", "fiora_v2_hyb", "iceberg_posneg", "isomercross_pro", "spec2fp_10226_fused", "ultrams_10226_fused"]
    zm = {c: {} for c in c_all}
    for qid, g in df.groupby("qid", sort=False):
        q = str(qid)
        for c in c_all:
            zm[c][q] = zscore_1d(g[c].to_numpy(dtype=np.float64))

    rec_w = {
        "pos_only":  [0.26, 0.16, 0.20, 0.17, 0.04, 0.05, 0.12],
        "neg_only":  [0.34, 0.34, 0.21, 0.00, 0.00, 0.09, 0.02],
        "dual_mode": [0.24, 0.28, 0.24, 0.06, 0.04, 0.10, 0.04],
    }
    ens_cmp = {}
    print("\n=== DOWNSTREAM 8-FAMILY C1 ENSEMBLE: FIORA v1 vs FIORA v2 (DROP-IN REPLACEMENT) ===")
    sc_v1_all, sc_v2_all = {}, {}
    for m in ("pos_only", "neg_only", "dual_mode"):
        qs = qm.loc[qm["mode_group"] == m, "qid"].tolist()
        w = rec_w[m]
        cols_v1 = ["jnliang_v10", "glacier_posneg", "fiora_posneg", "iceberg_posneg", "isomercross_pro", "spec2fp_10226_fused", "ultrams_10226_fused"]
        cols_v2 = ["jnliang_v10", "glacier_posneg", "fiora_v2_hyb", "iceberg_posneg", "isomercross_pro", "spec2fp_10226_fused", "ultrams_10226_fused"]
        s1 = {q: sum(w[i] * zm[cols_v1[i]][q] for i in range(7)) for q in qs}
        s2 = {q: sum(w[i] * zm[cols_v2[i]][q] for i in range(7)) for q in qs}
        sc_v1_all.update(s1); sc_v2_all.update(s2)
        r1, r2 = eval_mrr_r1(s1, is_true, qs), eval_mrr_r1(s2, is_true, qs)
        ens_cmp[m] = {"with_v1": r1, "with_v2": r2, "delta": round(r2["mrr"] - r1["mrr"], 5)}
        print(f"  {m:9s}: w/FIORA_v1={r1['mrr']:.5f} -> w/FIORA_v2={r2['mrr']:.5f} (delta={r2['mrr']-r1['mrr']:+.5f})")

    for sn, sq in [("ALL464", qm["qid"].tolist()), ("clean223", c223_all), ("val_enveda_np", enp_all)]:
        r1, r2 = eval_mrr_r1(sc_v1_all, is_true, sq), eval_mrr_r1(sc_v2_all, is_true, sq)
        ens_cmp[sn] = {"with_v1": r1, "with_v2": r2, "delta": round(r2["mrr"] - r1["mrr"], 5)}
        print(f"  {sn:13s}: w/FIORA_v1={r1['mrr']:.5f} -> w/FIORA_v2={r2['mrr']:.5f} (delta={r2['mrr']-r1['mrr']:+.5f})")

    # Also test V10-aware Rank-1 unlock gate with FIORA v2
    fold_of_q = make_group_folds(qm, 5, 42)
    pw_v2 = {"glacier_posneg": 0.28, "fiora_v2_hyb": 0.24, "jnliang_v10": 0.28, "spec2fp_10226_fused": 0.13, "ultrams_10226_fused": 0.07}
    ag_v2 = ["glacier_posneg", "fiora_v2_hyb", "iceberg_posneg", "spec2fp_10226_fused", "ultrams_10226_fused"]
    fw_v2 = ["glacier_posneg", "fiora_v2_hyb"]
    gate_v2 = {}
    for k, tp, tf in [(4, 0.30, 0.75), (5, 0.30, 0.75), (3, 0.35, 0.75)]:
        tag = f"K{k}_tp{tp}_tf{tf}"
        gate_v2[tag] = {
            "all464": evaluate_unlock_gate(zm, is_true, qm["qid"].tolist(), fold_of_q, "jnliang_v10", pw_v2, 0.50, tp, tf, k, ag_v2, fw_v2),
            "clean223": evaluate_unlock_gate(zm, is_true, c223_all, fold_of_q, "jnliang_v10", pw_v2, 0.50, tp, tf, k, ag_v2, fw_v2),
            "val_enveda_np": evaluate_unlock_gate(zm, is_true, enp_all, fold_of_q, "jnliang_v10", pw_v2, 0.50, tp, tf, k, ag_v2, fw_v2),
        }
        a = gate_v2[tag]["all464"]
        print(f"  [Unlock w/FIORA v2 {tag}] sw={a['swaps']} {a['wins']}W/{a['losses']}L/{a['neutrals']}N WR={a['win_rate']:.3f} dMRR={a['net_delta_mrr']:+.5f} wF={a['worst_fold_delta']:+.5f}")

    out = {
        "checkpoint": str(V2_CKPT_P),
        "ckpt_size_mb": ckpt_mb,
        "verification": {"weights_only": True, "strict": True, "nan_inf_count": 0},
        "head2head_clean": h2h_table,
        "full800_forward": full800_res,
        "downstream_c1_ensemble": ens_cmp,
        "downstream_unlock_gate": gate_v2,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
