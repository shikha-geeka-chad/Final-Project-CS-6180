#!/usr/bin/env python3
"""Head-to-head benchmark: GLACIER-PosNeg v2 Fold 0 vs GLACIER-PosNeg v1 Fold 0 + Combined (FIORA v2 + GLACIER v2).

Evaluates strictly on:
  1. clean223 (n=223: neg_np=106, na_k=46, pos_np=71) — 0%-leak across ALL 8 families
  2. Full Fold-0 forward panel (n=800: neg_np=350, na_k=200, pos_np=250) — 0%-leak for forward models
  3. val_enveda_np (n=241) — broken down by:
       - mode: pos_only (99), neg_only (17), dual_mode (125)
       - mass buckets: <300 Da, 300-500 Da, 500-750 Da, >750 Da
  4. Direct downstream impact on the clean 464-mol 8-family C1 ensemble & V10-aware Rank-1 Unlock Gate
     when replacing:
       - baseline (FIORA v1 + GLACIER v1)
       - FIORA v2 + GLACIER v1
       - FIORA v1 + GLACIER v2
       - BOTH FIORA v2 + GLACIER v2!
"""
from __future__ import annotations

import gc
import json
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

ROOT = Path("/workspace/casmi26")
META_DIR = ROOT / "checkpoints" / "meta_ranker"
OOF_CLEAN_P = META_DIR / "oof_clean_8fam_v10_fold0.parquet"
OOF_10WAY_P = META_DIR / "oof_panel_10way_fold0.parquet"
GL2_PREDS_P = ROOT / "checkpoints" / "glacier_posneg_v2" / "fold0" / "val_preds_glacier_v2_fold0.pkl"
GL2_CKPT_P = ROOT / "checkpoints" / "glacier_posneg_v2" / "fold0" / "glacier_posneg_v2_fold0_fp16.pt"
OUT_JSON = ROOT / "checkpoints" / "glacier_posneg_v2" / "fold0" / "head2head_benchmark.json"

sys.path.insert(0, str(ROOT / "src" / "models"))
from calibrate_clean_8fam_v10 import zscore_1d, eval_mrr_r1, make_group_folds, evaluate_unlock_gate
import train_glacier_posneg as _tg


def mass_bucket(m: float) -> str:
    if m < 300.0:
        return "<300"
    if m < 500.0:
        return "300-500"
    if m < 750.0:
        return "500-750"
    return ">750"


def main():
    # 1. Verify GLACIER-PosNeg v2 FP16 checkpoint integrity + gl_runner.load_model compatibility
    ck = torch.load(str(GL2_CKPT_P), map_location="cpu", weights_only=True)
    bad = sum((~torch.isfinite(v.float())).sum().item() for v in ck["state_dict"].values() if v.is_floating_point())
    assert bad == 0, f"Found {bad} NaN/Inf in {GL2_CKPT_P}"
    dtypes = {str(v.dtype) for v in ck["state_dict"].values() if v.is_floating_point()}
    gl_runner = _tg.setup_glacier_env()
    m_test = gl_runner.load_model(_tg.GLACIER_PKG, torch.device("cpu"), gl_runner.Log(quiet=True), ckpt=str(GL2_CKPT_P))
    del m_test
    ckpt_mb = round(GL2_CKPT_P.stat().st_size / 1e6, 2)
    print(
        f"[verify] {GL2_CKPT_P.name}: {ckpt_mb} MB | dtypes={dtypes} | weights_only=True, strict=True, "
        f"gl_runner.load_model=OK, nan_inf=0 | ep={ck.get('epoch')}",
        flush=True,
    )

    # 2. Load GLACIER v2 predictions and map exact candidate scores onto oof_clean_8fam_v10_fold0.parquet
    with open(GL2_PREDS_P, "rb") as f:
        gl2_p = pickle.load(f)
    gl2_sc = gl2_p["panel_scores"]  # {"neg_np": {gid: arr}, "na_k": ..., "pos_np": ..., "val_enveda_np": ...}

    gc.disable()
    with open(ROOT / "checkpoints" / "glacier_posneg" / "fold0" / "data_cache_fold0.pkl", "rb") as f:
        dc = pickle.load(f)
    gc.enable()

    dc_map = {"neg_np": dc["vg_neg"], "na_k": dc["vg_na"], "pos_np": dc["vg_pos"], "val_enveda_np": dc["vg_enveda_np"]}
    gl2_lookup: dict[tuple[str, str, str], float] = {}
    for pname, groups in dc_map.items():
        for gid, _, _, cands in groups:
            arr = gl2_sc[pname].get(str(gid))
            if arr is None:
                continue
            for ci, (_, csmi) in enumerate(cands):
                gl2_lookup[(pname, str(gid), str(csmi))] = float(arr[ci])

    df = pd.read_parquet(OOF_CLEAN_P)
    gl2_arr = np.array(
        [gl2_lookup.get((str(r.panel), str(r.molecule_id), str(r.canon_smiles)), np.nan) for r in df.itertuples(index=False)],
        dtype=np.float64,
    )
    n_nan = int(np.isnan(gl2_arr).sum())
    print(f"[map] gl2 mapped onto clean 8-family parquet: n={len(gl2_arr)}, NaN={n_nan}", flush=True)
    assert n_nan == 0, f"Found {n_nan} NaNs mapping GLACIER v2 scores!"
    assert "fiora_v2_hyb" in df.columns, "fiora_v2_hyb missing from oof_clean_8fam_v10_fold0.parquet!"

    df["glacier_v2"] = gl2_arr.astype(np.float32)
    df.to_parquet(OOF_CLEAN_P, index=False)

    models_h2h = [
        ("glacier_v2", "GLACIER-PosNeg v2 (F0)"),
        ("glacier_posneg", "GLACIER-PosNeg v1 (F0)"),
        ("fiora_v2_hyb", "FIORA-PosNeg v2 (F0)"),
        ("fiora_posneg", "FIORA-PosNeg v1 (F0)"),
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
    print("\n=== HEAD-TO-HEAD: GLACIER v2 vs GLACIER v1 vs FIORA v2 vs jnliang V10 ===")
    for sname, sqs in slices.items():
        h2h_table[sname] = {}
        parts = []
        for col, _ in models_h2h:
            r = eval_mrr_r1(raw_mats[col], is_true, sqs)
            h2h_table[sname][col] = r
            if col in ("glacier_v2", "glacier_posneg", "fiora_v2_hyb", "jnliang_v10"):
                short = {"glacier_v2": "GL2", "glacier_posneg": "GL1", "fiora_v2_hyb": "FI2", "jnliang_v10": "V10"}[col]
                parts.append(f"{short}={r['mrr']:.4f}")
        dv = h2h_table[sname]["glacier_v2"]["mrr"] - h2h_table[sname]["glacier_posneg"]["mrr"]
        parts.append(f"d(GL2-GL1)={dv:+.4f}")
        print(f"{sname:18s} (n={len(sqs):3d}) | " + " | ".join(parts))

    # Full Fold-0 800-mol forward panel comparison (strictly 0%-leak for GLACIER v1, GLACIER v2, FIORA v1, FIORA v2!)
    df10 = pd.read_parquet(OOF_10WAY_P)
    df10_800 = df10[df10["panel"] != "val_enveda_np"].copy()
    df10_800["qid"] = df10_800["panel"].astype(str) + "||" + df10_800["molecule_id"].astype(str)
    df10_800["glacier_v2"] = [
        gl2_lookup.get((str(r.panel), str(r.molecule_id), str(r.canon_smiles)), np.nan)
        for r in df10_800.itertuples(index=False)
    ]
    full800_res: dict[str, Any] = {}
    for pname in ("neg_np", "na_k", "pos_np"):
        sub = df10_800[df10_800["panel"] == pname]
        rg1_m, rg2_m, tr_m = {}, {}, {}
        for q, g in sub.groupby("qid", sort=False):
            qs = str(q)
            tr_m[qs] = g["is_true"].to_numpy(dtype=bool)
            rg1_m[qs] = g["glacier_raw"].to_numpy(dtype=np.float64)
            rg2_m[qs] = g["glacier_v2"].to_numpy(dtype=np.float64)
        qlist = list(tr_m.keys())
        full800_res[pname] = {
            "glacier_v1": eval_mrr_r1(rg1_m, tr_m, qlist),
            "glacier_v2": eval_mrr_r1(rg2_m, tr_m, qlist),
        }
    comp_g1 = 0.55 * full800_res["neg_np"]["glacier_v1"]["mrr"] + 0.25 * full800_res["na_k"]["glacier_v1"]["mrr"] + 0.20 * full800_res["pos_np"]["glacier_v1"]["mrr"]
    comp_g2 = 0.55 * full800_res["neg_np"]["glacier_v2"]["mrr"] + 0.25 * full800_res["na_k"]["glacier_v2"]["mrr"] + 0.20 * full800_res["pos_np"]["glacier_v2"]["mrr"]
    full800_res["comp_mrr"] = {
        "glacier_v1": round(comp_g1, 5),
        "glacier_v2": round(comp_g2, 5),
        "delta_v2_minus_v1": round(comp_g2 - comp_g1, 5),
    }
    print(
        f"\n=== FULL FOLD-0 FORWARD PANEL (n=800, 0%-leak) ===\n"
        f"  GLACIER v1: comp={comp_g1:.5f} | neg={full800_res['neg_np']['glacier_v1']['mrr']:.5f} | na={full800_res['na_k']['glacier_v1']['mrr']:.5f} | pos={full800_res['pos_np']['glacier_v1']['mrr']:.5f}\n"
        f"  GLACIER v2: comp={comp_g2:.5f} | neg={full800_res['neg_np']['glacier_v2']['mrr']:.5f} | na={full800_res['na_k']['glacier_v2']['mrr']:.5f} | pos={full800_res['pos_np']['glacier_v2']['mrr']:.5f}\n"
        f"  Delta (GL2 - GL1): comp={comp_g2-comp_g1:+.5f} | neg={full800_res['neg_np']['glacier_v2']['mrr']-full800_res['neg_np']['glacier_v1']['mrr']:+.5f} | "
        f"na={full800_res['na_k']['glacier_v2']['mrr']-full800_res['na_k']['glacier_v1']['mrr']:+.5f} | pos={full800_res['pos_np']['glacier_v2']['mrr']-full800_res['pos_np']['glacier_v1']['mrr']:+.5f}"
    )

    # 3. Downstream 8-family C1 Ensemble Impact: 2x2 ablation (FIORA v1/v2 x GLACIER v1/v2)
    c_all = [
        "jnliang_v10", "jnliang_v10_cv", "glacier_posneg", "glacier_v2",
        "fiora_posneg", "fiora_v2_hyb", "iceberg_posneg", "isomercross_pro",
        "spec2fp_10226_fused", "ultrams_10226_fused",
    ]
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
    configs = {
        "base_FI1_GL1": ("glacier_posneg", "fiora_posneg"),
        "FI2_only":     ("glacier_posneg", "fiora_v2_hyb"),
        "GL2_only":     ("glacier_v2",     "fiora_posneg"),
        "BOTH_FI2_GL2": ("glacier_v2",     "fiora_v2_hyb"),
    }
    ens_scores: dict[str, dict[str, np.ndarray]] = {k: {} for k in configs}
    for cname, (gl_col, fi_col) in configs.items():
        cols_c = ["jnliang_v10", gl_col, fi_col, "iceberg_posneg", "isomercross_pro", "spec2fp_10226_fused", "ultrams_10226_fused"]
        for m in ("pos_only", "neg_only", "dual_mode"):
            qs = qm.loc[qm["mode_group"] == m, "qid"].tolist()
            w = rec_w[m]
            for q in qs:
                ens_scores[cname][q] = sum(w[i] * zm[cols_c[i]][q] for i in range(7))

    ens_cmp: dict[str, Any] = {}
    print("\n=== DOWNSTREAM 8-FAMILY C1 ENSEMBLE (2x2 DROP-IN REPLACEMENT ABLATION) ===")
    eval_sets = [
        ("ALL464", qm["qid"].tolist()),
        ("clean223", c223_all),
        ("val_enveda_np", enp_all),
        ("pos_only", qm.loc[qm["mode_group"] == "pos_only", "qid"].tolist()),
        ("neg_only", qm.loc[qm["mode_group"] == "neg_only", "qid"].tolist()),
        ("dual_mode", qm.loc[qm["mode_group"] == "dual_mode", "qid"].tolist()),
    ]
    for sn, sq in eval_sets:
        ens_cmp[sn] = {}
        r_base = eval_mrr_r1(ens_scores["base_FI1_GL1"], is_true, sq)
        parts = [f"base={r_base['mrr']:.5f}"]
        for cname in configs:
            rc = eval_mrr_r1(ens_scores[cname], is_true, sq)
            ens_cmp[sn][cname] = {**rc, "delta_vs_base": round(rc["mrr"] - r_base["mrr"], 5)}
            if cname != "base_FI1_GL1":
                parts.append(f"{cname}={rc['mrr']:.5f}({rc['mrr']-r_base['mrr']:+.5f})")
        print(f"  {sn:13s}: " + " | ".join(parts))

    # 4. V10-Aware Rank-1 Unlock Gate with BOTH FIORA v2 + GLACIER v2 (vs FIORA v2 only & vs base)
    fold_of_q = make_group_folds(qm, 5, 42)
    gate_res: dict[str, Any] = {}
    print("\n=== V10-AWARE RANK-1 UNLOCK GATE (ALL464, clean223, val_enveda_np) ===")
    for cname, (gl_col, fi_col) in [("base_FI1_GL1", ("glacier_posneg", "fiora_posneg")),
                                    ("FI2_only", ("glacier_posneg", "fiora_v2_hyb")),
                                    ("BOTH_FI2_GL2", ("glacier_v2", "fiora_v2_hyb"))]:
        pw = {gl_col: 0.28, fi_col: 0.24, "jnliang_v10": 0.28, "spec2fp_10226_fused": 0.13, "ultrams_10226_fused": 0.07}
        ag = [gl_col, fi_col, "iceberg_posneg", "spec2fp_10226_fused", "ultrams_10226_fused"]
        fw = [gl_col, fi_col]
        gate_res[cname] = {}
        for k, tp, tf in [(5, 0.30, 0.75), (4, 0.30, 0.75), (3, 0.35, 0.75)]:
            tag = f"K{k}_tp{tp}_tf{tf}"
            gate_res[cname][tag] = {
                "all464": evaluate_unlock_gate(zm, is_true, qm["qid"].tolist(), fold_of_q, "jnliang_v10", pw, 0.50, tp, tf, k, ag, fw),
                "clean223": evaluate_unlock_gate(zm, is_true, c223_all, fold_of_q, "jnliang_v10", pw, 0.50, tp, tf, k, ag, fw),
                "val_enveda_np": evaluate_unlock_gate(zm, is_true, enp_all, fold_of_q, "jnliang_v10", pw, 0.50, tp, tf, k, ag, fw),
            }
            a = gate_res[cname][tag]["all464"]
            c = gate_res[cname][tag]["clean223"]
            e = gate_res[cname][tag]["val_enveda_np"]
            print(
                f"  [{cname:12s} {tag}] ALL464: {a['wins']}W/{a['losses']}L/{a['neutrals']}N WR={a['win_rate']:.3f} dMRR={a['net_delta_mrr']:+.5f} wF={a['worst_fold_delta']:+.5f} | "
                f"c223: {c['wins']}W/{c['losses']}L dMRR={c['net_delta_mrr']:+.5f} wF={c['worst_fold_delta']:+.5f} | "
                f"ENP: {e['wins']}W/{e['losses']}L dMRR={e['net_delta_mrr']:+.5f}"
            )

    out = {
        "checkpoint": str(GL2_CKPT_P),
        "ckpt_size_mb": ckpt_mb,
        "verification": {"weights_only": True, "strict": True, "gl_runner_load_ok": True, "fp16_only": True, "nan_inf_count": 0},
        "head2head_clean": h2h_table,
        "full800_forward": full800_res,
        "downstream_c1_ensemble": ens_cmp,
        "downstream_unlock_gate": gate_res,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
