#!/usr/bin/env python3
"""Phase 1 Quantitative Error-Budget Forensics for Ace v13.

Measures:
  1. Exact test.parquet (400 mols) vs train.parquet vs val_enveda_np vs val_fold0_timstof vs val_fold0_np distributions.
  2. Exact error decomposition of the 25-model Ace v12 stack on clean464 (enp241 + clean223).
  3. Within-query correlation & complementarity across ALL 25 models + oracle ceiling analysis.
  4. Forward simulator deep dive: where FIORA v2, GLACIER, ICEBERG fail (by mode, adduct, mass, merged CE, tanimoto hardness).
  5. Candidate-pool recall & formula-match audit on val_enveda_np, val_fold0_timstof, val_fold0_np.
"""
from __future__ import annotations

import json
import math
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path("/workspace/casmi26")
OUT_DIR = ROOT / "research_v13"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def mrr_r1(df_sub: pd.DataFrame, col: str) -> dict[str, float]:
    mrrs, r1s = [], []
    for _, g in df_sub.groupby("qid", sort=False):
        sc = g[col].to_numpy(dtype=np.float64)
        tr = g["is_true"].to_numpy(dtype=bool)
        if not np.any(tr):
            continue
        ti = int(np.argmax(tr))
        tv = sc[ti]
        if not math.isfinite(tv):
            mrrs.append(0.0)
            r1s.append(0.0)
            continue
        other = np.delete(sc, ti)
        rk = 1 + int(np.sum(np.isfinite(other) & (other >= tv)))
        mrrs.append(1.0 / rk if rk <= 25 else 0.0)
        r1s.append(1.0 if rk == 1 else 0.0)
    return {"n": len(mrrs), "mrr": round(float(np.mean(mrrs)), 5), "r1": round(float(np.mean(r1s)), 5)}


def dataset_summary(df: pd.DataFrame, name: str) -> dict[str, Any]:
    def get_pol(ad):
        return "neg" if str(ad).strip().endswith("-") else "pos"

    tmp = df.copy()
    tmp["_pol"] = tmp["adduct"].map(get_pol)
    tmp["_is_nak"] = tmp["adduct"].astype(str).str.strip().isin(["[M+Na]+", "[M+K]+"])
    tmp["_is_merged"] = tmp["collision_energy_ev"].map(lambda x: len(x) > 1 if hasattr(x, "__len__") else False)
    m = tmp.groupby("molecule_id").agg(
        n_spec=("adduct", "count"),
        has_pos=("_pol", lambda s: (s == "pos").any()),
        has_neg=("_pol", lambda s: (s == "neg").any()),
        only_nak=("_is_nak", "all"),
        has_merged=("_is_merged", "any"),
        pmz_min=("precursor_mz", "min"),
    )

    def mode_lbl(r):
        if r.has_pos and r.has_neg:
            return "dual_mode"
        if r.has_neg:
            return "neg_only"
        if r.only_nak:
            return "na_k_only"
        return "pos_only"

    m["mode"] = m.apply(mode_lbl, axis=1)
    return {
        "name": name,
        "n_spectra": int(len(tmp)),
        "n_mols": int(len(m)),
        "modes": {k: int(v) for k, v in m["mode"].value_counts().items()},
        "mode_pct": {k: round(float(v) / len(m), 4) for k, v in m["mode"].value_counts().items()},
        "pct_spectra_merged_ce": round(float(tmp["_is_merged"].mean()), 4),
        "pct_mols_with_merged_ce": round(float(m["has_merged"].mean()), 4),
        "adducts_top10": {str(k): int(v) for k, v in tmp["adduct"].value_counts().head(10).items()},
        "instruments_top5": {str(k): int(v) for k, v in tmp["instrument_type"].value_counts().head(5).items()}
        if "instrument_type" in tmp.columns
        else {},
        "specs_per_mol_mean": round(float(m["n_spec"].mean()), 2),
        "pmz_quantiles": {str(q): round(float(v), 1) for q, v in m["pmz_min"].quantile([0.1, 0.25, 0.5, 0.75, 0.9]).items()},
    }


def main():
    report: dict[str, Any] = {}

    # 1. Dataset comparisons
    test = pd.read_parquet(ROOT / "data/test.parquet")
    enp = pd.read_parquet(ROOT / "data/cv_benchmark/val_enveda_np.parquet")
    f0_tt = pd.read_parquet(ROOT / "data/cv_benchmark/val_fold0_timstof.parquet")
    f0_np = pd.read_parquet(ROOT / "data/cv_benchmark/val_fold0_np.parquet")

    report["datasets"] = {
        "test_400": dataset_summary(test, "test.parquet (400 visible)"),
        "val_enveda_np_250": dataset_summary(enp, "val_enveda_np (250)"),
        "val_fold0_timstof": dataset_summary(f0_tt, "val_fold0_timstof"),
        "val_fold0_np": dataset_summary(f0_np, "val_fold0_np"),
    }
    print("=== 1. DATASET COMPARISON ===")
    for k, v in report["datasets"].items():
        print(
            f"  {k:20s}: n_mols={v['n_mols']:4d}, n_spec={v['n_spectra']:5d}, "
            f"merged_spec={v['pct_spectra_merged_ce']*100:5.1f}%, modes={v['mode_pct']}, pmz_p50={v['pmz_quantiles']['0.5']}"
        )

    # 2. Exact standalone & error decomposition on clean464
    oof = pd.read_parquet(ROOT / "checkpoints/ace_v12_meta/oof464_all25_models.parquet")
    key_cols = [
        "glacier_posneg",
        "glacier_v2",
        "fiora_v2_hyb",
        "fiora_v2_ent",
        "fiora_v2_cos",
        "fiora_posneg",
        "iceberg_posneg",
        "isomercross_pro",
        "jnliang_v10_cv",
        "jnliang_v10",
        "s2v2_fused",
        "ulv2_fused",
        "dreams_10226_fused",
        "fp3_10226_z",
        "cosmo_8arch_z",
        "cosmo_fd2",
        "ace_msalign_v4_allpol_hyb_strict",
        "ace_msalign_super_z",
        "ace_fragcross_z",
        "v11a_23m_z",
        "oof_v12_lin_z",
    ]
    standalone = {}
    print("\n=== 2. CLEAN464 MODEL TABLE (MRR@25) ===")
    for col in key_cols:
        if col not in oof.columns:
            continue
        r_all = mrr_r1(oof, col)
        r_enp = mrr_r1(oof[oof["panel"] == "val_enveda_np"], col)
        r_c223 = mrr_r1(oof[oof["panel"] != "val_enveda_np"], col)
        r_pos = mrr_r1(oof[oof["eff_mode"] == "pos_only"], col)
        r_dual = mrr_r1(oof[oof["eff_mode"] == "dual_mode"], col)
        r_neg = mrr_r1(oof[oof["eff_mode"] == "neg_only"], col)
        r_nak = mrr_r1(oof[oof["eff_mode"] == "na_k"], col)
        standalone[col] = {
            "all": r_all,
            "enp241": r_enp,
            "clean223": r_c223,
            "pos_only": r_pos,
            "dual_mode": r_dual,
            "neg_only": r_neg,
            "na_k": r_nak,
        }
        print(
            f"  {col:32s} | ALL={r_all['mrr']:.5f} (R1={r_all['r1']:.4f}) | "
            f"ENP={r_enp['mrr']:.5f} | C223={r_c223['mrr']:.5f} | "
            f"pos={r_pos['mrr']:.4f} dual={r_dual['mrr']:.4f} neg={r_neg['mrr']:.4f} nak={r_nak['mrr']:.4f}"
        )
    report["standalone_clean464"] = standalone

    # 3. Error decomposition of oof_v12_lin_z & pairwise model-family oracle
    fam_cols = {
        "GLACIER": "glacier_posneg",
        "FIORA_v2": "fiora_v2_hyb",
        "ICEBERG": "iceberg_posneg",
        "V10_cv": "jnliang_v10_cv",
        "FP3_10226": "fp3_10226_z",
        "Cosmo8": "cosmo_8arch_z",
        "MSAlign_Super": "ace_msalign_super_z",
        "FragCross": "ace_fragcross_z",
    }
    err_rows = []
    for qid, g in oof.groupby("qid", sort=False):
        sc = g["oof_v12_lin_z"].to_numpy(dtype=np.float64)
        tr = g["is_true"].to_numpy(dtype=bool)
        ti = int(np.argmax(tr))
        rk = 1 + int(np.sum(np.delete(sc, ti) >= sc[ti]))
        r0 = g.iloc[ti]
        fam_rks = {}
        for fn, fc in fam_cols.items():
            msc = g[fc].to_numpy(dtype=np.float64)
            fam_rks[fn] = 1 + int(np.sum(np.delete(msc, ti) >= msc[ti]))
        best_fam = min(fam_rks, key=fam_rks.get)
        err_rows.append(
            {
                "qid": str(qid),
                "panel": str(r0["panel"]),
                "eff_mode": str(r0["eff_mode"]),
                "mass": float(r0["exact_mass"]),
                "n_spec": int(r0["n_spectra"]),
                "n_cands": int(r0["n_cands"]),
                "rank_v12": int(rk),
                "loss_v12": float(1.0 - 1.0 / rk),
                "best_fam_rk": int(fam_rks[best_fam]),
                "best_fam": best_fam,
                "tan_max_other": float(r0["tan_max_other"]),
                **{f"rk_{k}": int(v) for k, v in fam_rks.items()},
            }
        )
    edf = pd.DataFrame(err_rows)
    errs = edf[edf["rank_v12"] > 1]
    oracle_mrr = float(np.mean(1.0 / np.minimum(edf["rank_v12"], edf["best_fam_rk"])))

    err_summary = {
        "v12_mrr": round(float(1.0 - edf["loss_v12"].mean()), 5),
        "v12_total_loss": round(float(edf["loss_v12"].mean()), 5),
        "oracle_any_family_mrr": round(oracle_mrr, 5),
        "n_errors": int(len(errs)),
        "n_errors_rescued_by_1_fam": int((errs["best_fam_rk"] == 1).sum()),
        "n_errors_unsolved_by_all_fams": int((errs["best_fam_rk"] > 1).sum()),
        "rank_hist": {str(k): int(v) for k, v in edf["rank_v12"].value_counts().sort_index().items()},
        "loss_by_mode": {},
        "loss_by_mass": {},
        "mean_tan_r1_vs_err": {
            "r1": round(float(edf[edf["rank_v12"] == 1]["tan_max_other"].mean()), 4),
            "err": round(float(errs["tan_max_other"].mean()), 4),
        },
        "mean_n_spec_r1_vs_err": {
            "r1": round(float(edf[edf["rank_v12"] == 1]["n_spec"].mean()), 2),
            "err": round(float(errs["n_spec"].mean()), 2),
        },
    }
    print("\n=== 3. ERROR BUDGET OF 25-MODEL ACE v12 ON CLEAN464 ===")
    print(
        f"  v12 MRR={err_summary['v12_mrr']} (loss={err_summary['v12_total_loss']}) | "
        f"Oracle(any 1 fam)={err_summary['oracle_any_family_mrr']} | "
        f"Errors={err_summary['n_errors']}/464 (rescued by 1 fam={err_summary['n_errors_rescued_by_1_fam']}, "
        f"unsolved by ALL 8 fams={err_summary['n_errors_unsolved_by_all_fams']})"
    )
    print("  Rank hist:", err_summary["rank_hist"])
    print("  Mean tan_max_other (R1 vs Err):", err_summary["mean_tan_r1_vs_err"])
    for mode, mg in edf.groupby("eff_mode"):
        d = {
            "n": int(len(mg)),
            "mrr": round(float(1.0 - mg["loss_v12"].mean()), 5),
            "share_of_total_loss": round(float(mg["loss_v12"].sum() / edf["loss_v12"].sum()), 4),
            "n_err": int((mg["rank_v12"] > 1).sum()),
            "n_unsolved_all": int((mg["best_fam_rk"] > 1).sum()),
            "gl_mrr": round(float(np.mean(1.0 / mg["rk_GLACIER"])), 5),
            "fi_mrr": round(float(np.mean(1.0 / mg["rk_FIORA_v2"])), 5),
            "ice_mrr": round(float(np.mean(1.0 / mg["rk_ICEBERG"])), 5),
        }
        err_summary["loss_by_mode"][str(mode)] = d
        print(f"    {mode:10s}: {d}")

    edf["mass_bin"] = pd.cut(edf["mass"], bins=[0, 250, 350, 450, 600, 2000], labels=["<250", "250-350", "350-450", "450-600", ">600"])
    for mb, mg in edf.groupby("mass_bin", observed=False):
        if len(mg) == 0:
            continue
        d = {
            "n": int(len(mg)),
            "mrr": round(float(1.0 - mg["loss_v12"].mean()), 5),
            "share_of_total_loss": round(float(mg["loss_v12"].sum() / edf["loss_v12"].sum()), 4),
            "gl_mrr": round(float(np.mean(1.0 / mg["rk_GLACIER"])), 5),
            "fi_mrr": round(float(np.mean(1.0 / mg["rk_FIORA_v2"])), 5),
        }
        err_summary["loss_by_mass"][str(mb)] = d
        print(f"    mass {str(mb):8s}: {d}")
    report["error_budget_clean464"] = err_summary

    # 4. Forward-model complementarity: GLACIER + FIORA v2 + ICEBERG + V10_cv vs 25-model stack
    def z1d(v):
        v = np.asarray(v, dtype=np.float64)
        s = float(v.std())
        return (v - float(v.mean())) / s if s > 1e-8 else np.zeros_like(v)

    print("\n=== 4. FORWARD-ONLY vs INVERSE/CONTRASTIVE vs FULL STACK ===")
    fwd_z, nonfwd_z, gl_fi_z = [], [], []
    for _, g in oof.groupby("qid", sort=False):
        zg = z1d(g["glacier_posneg"])
        zf = z1d(g["fiora_v2_hyb"])
        zi = z1d(g["iceberg_posneg"])
        zv = z1d(g["jnliang_v10_cv"])
        zfp = z1d(g["fp3_10226_z"])
        zc = z1d(g["cosmo_8arch_z"])
        zm = z1d(g["ace_msalign_super_z"])
        zfc = z1d(g["ace_fragcross_z"])
        gl_fi_z.append(0.50 * zg + 0.50 * zf)
        fwd_z.append(0.35 * zg + 0.35 * zf + 0.15 * zi + 0.15 * zv)
        nonfwd_z.append(0.25 * zfp + 0.25 * zc + 0.30 * zm + 0.20 * zfc)
    oof["_gl_fi"] = np.concatenate(gl_fi_z)
    oof["_fwd4"] = np.concatenate(fwd_z)
    oof["_nonfwd4"] = np.concatenate(nonfwd_z)
    for col in ("_gl_fi", "_fwd4", "_nonfwd4", "oof_v12_lin_z"):
        ra = mrr_r1(oof, col)
        re = mrr_r1(oof[oof["panel"] == "val_enveda_np"], col)
        rc = mrr_r1(oof[oof["panel"] != "val_enveda_np"], col)
        print(f"  {col:16s} | ALL={ra['mrr']:.5f} (R1={ra['r1']:.4f}) | ENP={re['mrr']:.5f} | C223={rc['mrr']:.5f}")

    # 5. Candidate pool & catalog recall on val_enveda_np, val_fold0_timstof, val_fold0_np
    print("\n=== 5. CANDIDATE POOL SIZE & RECALL AUDIT ===")
    vc = pd.read_parquet(ROOT / "data/cv_benchmark/val_candidates.parquet")
    print("  val_candidates.parquet shape:", vc.shape, "cols:", list(vc.columns))
    if "benchmark" in vc.columns:
        print("  by benchmark:\n", vc.groupby("benchmark").agg(n_rows=("molecule_id", "count"), n_mols=("molecule_id", "nunique")).to_string())
        for bm, g in vc.groupby("benchmark"):
            csz = g.groupby("molecule_id").size()
            has_tr = g.groupby("molecule_id")["is_true"].any() if "is_true" in g.columns else None
            print(
                f"    {bm:18s}: n_mols={len(csz)}, cands/mol med={csz.median():.0f} mean={csz.mean():.1f} p90={csz.quantile(0.9):.0f} max={csz.max()}"
                + (f", gt_in_pool={has_tr.mean()*100:.2f}%" if has_tr is not None else "")
            )

    # 6. Check FIORA v2 standalone metrics vs GLACIER v1 vs GLACIER v2 vs ICEBERG on 10-way & clean464
    f2_sum = json.loads((ROOT / "checkpoints/fiora_posneg_v2/fiora_v2_5fold_summary.json").read_text())
    report["fiora_v2_5fold_summary"] = {k: v for k, v in f2_sum.items() if k != "per_query"}
    print("\n=== 6. FIORA v2 5-FOLD SUMMARY KEYS ===", list(f2_sum.keys()))
    for k in ("fold_metrics", "5fold_mean", "enp241_5fold", "clean223_f0"):
        if k in f2_sum:
            print(f"  {k}: {f2_sum[k]}")

    (OUT_DIR / "phase1_forensics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {OUT_DIR / 'phase1_forensics.json'}")


if __name__ == "__main__":
    main()
