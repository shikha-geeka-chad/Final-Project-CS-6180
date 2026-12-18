#!/usr/bin/env python3
"""Benchmark msbuddy 2.1.2 molecular formula prediction on val_enveda_np (n=250).

Strictly CPU-only. Tests:
  - Per-(molecule, adduct) multi-MS2 pooling via MetaFeature(ms2=[...], instrument='timstof')
  - Host-confirmed -0.00054858 Da electron-mass fix on positive timsTOF precursor_mz
  - Multi-adduct / multi-polarity aggregation across all adducts of each molecule
  - Breakdown by mode_group (pos_only, neg_only, dual_mode) and mass bucket (<300, 300-500, 500-750, >750 Da)
  - Exact CPU wall-clock timing (extrapolated to 400 hidden-test molecules on 4-core Kaggle CPU)
"""
from __future__ import annotations

import json
import math
import os
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from msbuddy import MetaFeature, Msbuddy, MsbuddyConfig, Spectrum

ELECTRON_MASS = 0.000548579909
_FORM_RE = re.compile(r"([A-Z][a-z]?)(\d*)")


def canonical_hill_formula(formula_str: str) -> str:
    """Normalize formula string into canonical Hill system (C, H, then alphabetical)."""
    if not formula_str:
        return ""
    counts: dict[str, int] = defaultdict(int)
    for el, cnt in _FORM_RE.findall(str(formula_str)):
        counts[el] += int(cnt) if cnt else 1
    parts = []
    if "C" in counts:
        c = counts.pop("C")
        parts.append(f"C{c if c > 1 else ''}")
        if "H" in counts:
            h = counts.pop("H")
            parts.append(f"H{h if h > 1 else ''}")
    for el in sorted(counts.keys()):
        v = counts[el]
        if v > 0:
            parts.append(f"{el}{v if v > 1 else ''}")
    return "".join(parts)


def run_msbuddy_benchmark(
    df,
    gt,
    apply_e_fix: bool = True,
    ms1_tol: float = 10.0,
    ms2_tol: float = 10.0,
    parallel: bool = False,
    n_cpu: int = 4,
    group_by_adduct: bool = True,
):
    t0 = time.perf_counter()
    cfg = MsbuddyConfig(
        ms_instr=None,
        ppm=True,
        ms1_tol=ms1_tol,
        ms2_tol=ms2_tol,
        halogen=True,
        parallel=parallel,
        n_cpu=n_cpu,
        use_spectral=True,
    )
    engine = Msbuddy(cfg)

    mfs = []
    mf_meta = []
    if group_by_adduct:
        for (mol_id, adduct), grp in df.groupby(["molecule_id", "adduct"], sort=True):
            mode = grp["ionization_mode"].iloc[0]
            pos = mode == "positive"
            mzs = grp["precursor_mz"].to_numpy(dtype=np.float64)
            mz = float(np.median(mzs)) - (ELECTRON_MASS if (apply_e_fix and pos) else 0.0)
            specs = []
            for _, row in grp.iterrows():
                mz_arr = np.asarray(row["ms2_mzs"], dtype=np.float64)
                int_arr = np.asarray(row["ms2_normalized_intensities"], dtype=np.float64)
                if len(mz_arr) > 0:
                    specs.append(Spectrum(mz_arr, int_arr))
            mf = MetaFeature(
                identifier=f"{mol_id}__{adduct}",
                mz=mz,
                charge=1 if pos else -1,
                adduct=adduct,
                ms2=specs if specs else None,
                instrument="timstof",
            )
            mfs.append(mf)
            mf_meta.append((mol_id, adduct, pos, len(specs)))
    else:
        for idx, row in df.iterrows():
            mol_id = row["molecule_id"]
            adduct = row["adduct"]
            pos = row["ionization_mode"] == "positive"
            mz = float(row["precursor_mz"]) - (ELECTRON_MASS if (apply_e_fix and pos) else 0.0)
            mz_arr = np.asarray(row["ms2_mzs"], dtype=np.float64)
            int_arr = np.asarray(row["ms2_normalized_intensities"], dtype=np.float64)
            spec = Spectrum(mz_arr, int_arr) if len(mz_arr) > 0 else None
            mf = MetaFeature(
                identifier=f"{mol_id}__{idx}",
                mz=mz,
                charge=1 if pos else -1,
                adduct=adduct,
                ms2=spec,
                instrument="timstof",
            )
            mfs.append(mf)
            mf_meta.append((mol_id, adduct, pos, 1))

    t_prep = time.perf_counter()
    engine.add_data(mfs)
    engine.annotate_formula()
    t_end = time.perf_counter()

    # Collect per-molecule adduct candidate distributions
    mol_adduct_cands: dict[str, list[tuple[str, bool, int, list[tuple[str, float, float, float]]]]] = defaultdict(list)
    for mf, (mol_id, adduct, pos, n_spec) in zip(engine.data, mf_meta):
        cands = []
        if mf.candidate_formula_list:
            for c in mf.candidate_formula_list:
                f_str = canonical_hill_formula(str(c.formula))
                est_p = float(c.estimated_prob) if c.estimated_prob is not None and np.isfinite(c.estimated_prob) else 0.0
                norm_p = float(c.normed_estimated_prob) if c.normed_estimated_prob is not None and np.isfinite(c.normed_estimated_prob) else 0.0
                fdr = float(c.estimated_fdr) if c.estimated_fdr is not None and np.isfinite(c.estimated_fdr) else 1.0
                cands.append((f_str, est_p, norm_p, fdr))
        mol_adduct_cands[mol_id].append((adduct, pos, n_spec, cands))

    # Evaluate aggregation strategies
    def aggregate(method: str) -> dict[str, list[tuple[str, float]]]:
        out: dict[str, list[tuple[str, float]]] = {}
        for mol_id in gt["molecule_id"]:
            entries = mol_adduct_cands.get(mol_id, [])
            all_forms = set()
            for _, _, _, cands in entries:
                for f_str, _, _, _ in cands:
                    all_forms.add(f_str)
            if not all_forms:
                out[mol_id] = []
                continue
            scored = []
            eps = 1e-4
            for f_str in all_forms:
                if method == "mean_norm_prob":
                    s = sum(
                        next((np_ for f, _, np_, _ in cands if f == f_str), 0.0)
                        for _, _, _, cands in entries
                    ) / max(len(entries), 1)
                elif method == "sum_est_prob":
                    s = sum(
                        next((ep for f, ep, _, _ in cands if f == f_str), 0.0)
                        for _, _, _, cands in entries
                    ) / max(len(entries), 1)
                elif method == "max_norm_prob":
                    s = max(
                        next((np_ for f, _, np_, _ in cands if f == f_str), 0.0)
                        for _, _, _, cands in entries
                    )
                elif method == "log_bayes_norm":
                    s = 0.0
                    for _, _, _, cands in entries:
                        if not cands:
                            continue
                        p = next((np_ for f, _, np_, _ in cands if f == f_str), 0.0)
                        s += math.log(max(p, 0.0) + eps)
                elif method == "weighted_log_bayes":
                    # Prioritize protonated/deprotonated adducts slightly more; reward cross-adduct agreement
                    s = 0.0
                    for add, _, n_sp, cands in entries:
                        if not cands:
                            continue
                        w = 1.25 if add in ("[M+H]+", "[M-H]-") else 0.85
                        p = next((np_ for f, _, np_, _ in cands if f == f_str), 0.0)
                        ep = next((ep_ for f, ep_, _, _ in cands if f == f_str), 0.0)
                        s += w * math.log(0.5 * (max(p, 0.0) + max(ep, 0.0)) + eps)
                else:
                    raise ValueError(method)
                scored.append((f_str, s))
            scored.sort(key=lambda x: x[1], reverse=True)
            # Convert log scores to normalized probabilities for storage
            if "log" in method:
                max_s = scored[0][1]
                exps = [math.exp(max(s - max_s, -50.0)) for _, s in scored]
                z = sum(exps) or 1.0
                out[mol_id] = [(f, e / z) for (f, _), e in zip(scored, exps)]
            else:
                z = sum(max(s, 0.0) for _, s in scored) or 1.0
                out[mol_id] = [(f, max(s, 0.0) / z) for f, s in scored]
        return out

    def eval_preds(preds: dict[str, list[tuple[str, float]]]):
        ks = [1, 2, 3, 5]
        overall = {k: 0 for k in ks}
        by_mode = defaultdict(lambda: {"n": 0, **{k: 0 for k in ks}})
        by_mass = defaultdict(lambda: {"n": 0, **{k: 0 for k in ks}})

        def mass_bucket(m: float) -> str:
            if m < 300.0:
                return "<300"
            if m < 500.0:
                return "300-500"
            if m < 750.0:
                return "500-750"
            return ">750"

        n_tot = len(gt)
        for _, row in gt.iterrows():
            mid = row["molecule_id"]
            true_f = canonical_hill_formula(row["canon_formula"])
            mode = row["mode_group"]
            mb = mass_bucket(float(row["exact_mass"]))
            ranked = [f for f, _ in preds.get(mid, [])]
            by_mode[mode]["n"] += 1
            by_mass[mb]["n"] += 1
            for k in ks:
                if true_f in ranked[:k]:
                    overall[k] += 1
                    by_mode[mode][k] += 1
                    by_mass[mb][k] += 1

        res = {
            "n": n_tot,
            "overall": {f"top{k}": overall[k] / n_tot for k in ks},
            "by_mode": {
                m: {"n": d["n"], **{f"top{k}": d[k] / max(d["n"], 1) for k in ks}}
                for m, d in sorted(by_mode.items())
            },
            "by_mass": {
                b: {"n": d["n"], **{f"top{k}": d[k] / max(d["n"], 1) for k in ks}}
                for b in ["<300", "300-500", "500-750", ">750"]
                if b in by_mass
                for d in [by_mass[b]]
            },
        }
        return res

    timing = {
        "n_queries": len(mfs),
        "prep_sec": t_prep - t0,
        "annotate_sec": t_end - t_prep,
        "total_sec": t_end - t0,
        "extrap_400mol_sec": (t_end - t0) * (400.0 / len(gt)),
    }
    methods = ["mean_norm_prob", "sum_est_prob", "max_norm_prob", "log_bayes_norm", "weighted_log_bayes"]
    results = {}
    all_preds = {}
    for meth in methods:
        p = aggregate(meth)
        all_preds[meth] = p
        results[meth] = eval_preds(p)
    return timing, results, all_preds


def main():
    df = pq.read_table("/workspace/casmi26/data/cv_benchmark/val_enveda_np.parquet").to_pandas()
    gt = pq.read_table("/workspace/casmi26/data/cv_benchmark/val_enveda_np_gt.parquet").to_pandas()
    print(f"Loaded val_enveda_np: {len(df)} spectra across {len(gt)} molecules")

    # 1. Main run: e-mass fix, 10 ppm MS1/MS2, grouped by (mol, adduct), single-process (matches 4-core CPU budget)
    print("\n=== Run 1: e-mass fix ON, ms1=10ppm, ms2=10ppm, grouped by (mol, adduct), parallel=False ===")
    t1, res1, preds1 = run_msbuddy_benchmark(df, gt, apply_e_fix=True, ms1_tol=10.0, ms2_tol=10.0, parallel=False)
    print("Timing:", json.dumps(t1, indent=2))
    for meth, r in res1.items():
        ov = r["overall"]
        print(f"  {meth:20s}: Top1={ov['top1']*100:.1f}% Top2={ov['top2']*100:.1f}% Top3={ov['top3']*100:.1f}% Top5={ov['top5']*100:.1f}%")

    # Pick best aggregation method by Top-1 then Top-2
    best_meth = max(res1.keys(), key=lambda m: (res1[m]["overall"]["top1"], res1[m]["overall"]["top2"]))
    print(f"\nBest aggregation method: {best_meth}")
    print(json.dumps(res1[best_meth], indent=2))

    # 2. Ablation: e-mass fix OFF
    print("\n=== Run 2: e-mass fix OFF, ms1=10ppm, ms2=10ppm, grouped by (mol, adduct), parallel=False ===")
    t2, res2, _ = run_msbuddy_benchmark(df, gt, apply_e_fix=False, ms1_tol=10.0, ms2_tol=10.0, parallel=False)
    ov2 = res2[best_meth]["overall"]
    print(f"  e-fix OFF ({best_meth}): Top1={ov2['top1']*100:.1f}% Top2={ov2['top2']*100:.1f}% Top3={ov2['top3']*100:.1f}% Top5={ov2['top5']*100:.1f}% | total={t2['total_sec']:.2f}s")

    # 3. Ablation: tighter MS1=5ppm, MS2=15ppm (timsTOF-tuned)
    print("\n=== Run 3: e-mass fix ON, ms1=5ppm, ms2=15ppm, grouped by (mol, adduct), parallel=False ===")
    t3, res3, preds3 = run_msbuddy_benchmark(df, gt, apply_e_fix=True, ms1_tol=5.0, ms2_tol=15.0, parallel=False)
    ov3 = res3[best_meth]["overall"]
    print(f"  5/15 ppm ({best_meth}):  Top1={ov3['top1']*100:.1f}% Top2={ov3['top2']*100:.1f}% Top3={ov3['top3']*100:.1f}% Top5={ov3['top5']*100:.1f}% | total={t3['total_sec']:.2f}s")

    # Save best predictions & full summary
    out_dir = Path("/workspace/casmi26/external/duallgd")
    out_dir.mkdir(parents=True, exist_ok=True)
    save_payload = {
        "best_method": best_meth,
        "run_10_10_efix": {"timing": t1, "results": res1},
        "run_10_10_no_efix": {"timing": t2, "results": res2[best_meth]},
        "run_5_15_efix": {"timing": t3, "results": res3[best_meth]},
        "top10_preds_10_10_efix": {
            mid: [{"formula": f, "prob": float(p)} for f, p in preds1[best_meth][mid][:10]]
            for mid in gt["molecule_id"]
        },
        "top10_preds_5_15_efix": {
            mid: [{"formula": f, "prob": float(p)} for f, p in preds3[best_meth][mid][:10]]
            for mid in gt["molecule_id"]
        },
    }
    out_path = out_dir / "msbuddy_val_enveda_np.json"
    with open(out_path, "w") as f:
        json.dump(save_payload, f, indent=2)
    print(f"\nSaved msbuddy benchmark results to {out_path}")


if __name__ == "__main__":
    main()
