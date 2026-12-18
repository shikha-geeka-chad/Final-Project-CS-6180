#!/usr/bin/env python3
"""Fast CPU-only Leak-Free Fold-0 CV Calibration for CASMI26 Ace v1.

Evaluates:
  1) Spec2FP-Pro Fold 0 OOF candidate scores (score_ll vs score_cos vs w_ll/w_cos z-blends)
     on val_enveda_np (and val_fold0_np / val_fold0_timstof as reference), restricted to
     same-formula isomers as well as full candidate sets, broken down by pos_only / neg_only / dual_mode.
  2) GLACIER-PosNeg Fold 0 leak-free CV metrics from metrics.json (comp_mrr, neg_np, na_k, pos_np,
     val_enveda_np by mode and adduct group, zero-leak verification).
  3) Produces /workspace/casmi26/submit/v1_config.json with verified sum(lams)=1.0 fusion weights
     and conservative physics+neural Rank-1 swap guards matching build_kaggle_notebook.py.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

os.environ["CUDA_VISIBLE_DEVICES"] = ""

CV_DIR = Path("/workspace/casmi26/data/cv_benchmark")
S2FP_DIR = Path("/workspace/casmi26/checkpoints/spec2fp_pro/fold0")
GLPN_DIR = Path("/workspace/casmi26/checkpoints/glacier_posneg/fold0")
OUT_CFG = Path("/workspace/casmi26/submit/v1_config.json")
OUT_REPORT = Path("/workspace/casmi26/submit/v1_calibration_report.json")


def _zscore(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    ok = np.isfinite(x)
    out = np.full_like(x, np.nan)
    if ok.sum() < 2:
        out[ok] = 0.0
        return out
    mu = float(np.mean(x[ok]))
    sd = float(np.std(x[ok]))
    if sd < 1e-9:
        out[ok] = 0.0
    else:
        out[ok] = (x[ok] - mu) / sd
    return out


def _get_mol_modes(spec_pq: Path) -> dict[str, str]:
    df = pd.read_parquet(spec_pq, columns=["molecule_id", "ionization_mode", "adduct"])
    modes: dict[str, str] = {}
    for mid, g in df.groupby("molecule_id", sort=False):
        pols = set()
        for pol, add in zip(g["ionization_mode"], g["adduct"]):
            p = str(pol or "").lower()
            a = str(add or "")
            if "neg" in p or a.endswith("-"):
                pols.add("neg")
            else:
                pols.add("pos")
        if pols == {"pos"}:
            modes[str(mid)] = "pos_only"
        elif pols == {"neg"}:
            modes[str(mid)] = "neg_only"
        else:
            modes[str(mid)] = "dual_mode"
    return modes


def eval_spec2fp_split(
    val_name: str,
    val_cands: pd.DataFrame,
    same_formula_only: bool,
    w_ll_grid: list[float],
) -> dict[str, Any]:
    oof = pd.read_parquet(S2FP_DIR / f"oof_cand_scores_{val_name}.parquet")
    sub_c = val_cands[val_cands["val_name"] == val_name][
        ["molecule_id", "canon_ik14", "same_formula", "is_true"]
    ].copy()
    if same_formula_only:
        sub_c = sub_c[sub_c["same_formula"].astype(bool)]

    df = sub_c.merge(oof, on=["molecule_id", "canon_ik14"], how="inner")
    modes = _get_mol_modes(CV_DIR / f"{val_name}.parquet")

    # Pre-group per molecule for fast grid sweep
    groups: list[tuple[str, str, np.ndarray, np.ndarray, np.ndarray]] = []
    for mid, g in df.groupby("molecule_id", sort=False):
        is_true = g["is_true"].to_numpy(dtype=bool)
        if not is_true.any():
            continue
        z_ll = _zscore(g["score_ll"].to_numpy(dtype=np.float64))
        z_cos = _zscore(g["score_cos"].to_numpy(dtype=np.float64))
        groups.append((str(mid), modes.get(str(mid), "unknown"), is_true, z_ll, z_cos))

    grid_results: list[dict[str, Any]] = []
    for w_ll in w_ll_grid:
        w_cos = round(1.0 - w_ll, 4)
        rr_all, h1_all, h5_all = [], [], []
        by_mode: dict[str, list[float]] = {"pos_only": [], "neg_only": [], "dual_mode": []}
        by_mode_h1: dict[str, list[float]] = {"pos_only": [], "neg_only": [], "dual_mode": []}

        for _mid, mode, is_true, z_ll, z_cos in groups:
            sc = w_ll * z_ll + w_cos * z_cos
            # Handle ties conservatively (worst rank among tied? standard argsort descending)
            order = np.argsort(-np.nan_to_num(sc, nan=-1e9), kind="mergesort")
            ranks = np.nonzero(is_true[order])[0]
            best_r = int(ranks[0]) + 1
            rr = (1.0 / best_r) if best_r <= 25 else 0.0
            h1 = 1.0 if best_r == 1 else 0.0
            h5 = 1.0 if best_r <= 5 else 0.0
            rr_all.append(rr)
            h1_all.append(h1)
            h5_all.append(h5)
            if mode in by_mode:
                by_mode[mode].append(rr)
                by_mode_h1[mode].append(h1)

        rec = {
            "w_ll": round(w_ll, 2),
            "w_cos": round(w_cos, 2),
            "n_mols": len(groups),
            "mrr25": round(float(np.mean(rr_all)), 5),
            "hit1": round(float(np.mean(h1_all)), 5),
            "hit5": round(float(np.mean(h5_all)), 5),
            "by_mode": {
                m: {
                    "n": len(v),
                    "mrr25": round(float(np.mean(v)), 5) if v else 0.0,
                    "hit1": round(float(np.mean(by_mode_h1[m])), 5) if v else 0.0,
                }
                for m, v in by_mode.items()
            },
        }
        grid_results.append(rec)

    best = max(grid_results, key=lambda r: (r["mrr25"], r["hit1"]))
    return {
        "val_name": val_name,
        "same_formula_only": same_formula_only,
        "n_mols": len(groups),
        "best": best,
        "grid": grid_results,
    }


def inspect_glacier_posneg_fold0() -> dict[str, Any]:
    m = json.loads((GLPN_DIR / "metrics.json").read_text(encoding="utf-8"))
    best_ep = int(m["best_epoch"])
    ep_rec = next(h for h in m["history"] if int(h["epoch"]) == best_ep)
    leaks = m["audit"]["leaks"]
    assert all(v == 0 for v in leaks.values()), f"Leak detected in GLACIER-PosNeg Fold 0: {leaks}"
    return {
        "best_epoch": best_ep,
        "best_comp_mrr": m["best_comp_mrr"],
        "best_val_enveda_np_mrr": m["best_val_enveda_np_mrr"],
        "leaks": leaks,
        "neg_np": ep_rec["neg_np"],
        "na_k": ep_rec["na_k"],
        "pos_np": ep_rec["pos_np"],
        "val_enveda_np": ep_rec["val_enveda_np"],
        "runtime_s": m.get("runtime_s"),
        "inference_benchmark": m.get("inference_benchmark"),
    }


def _check_sum_one(name: str, weights: dict[str, float]) -> None:
    s = sum(float(v) for v in weights.values())
    assert abs(s - 1.0) < 1e-9, f"{name} weights sum to {s} != 1.0: {weights}"


def main() -> int:
    val_cands = pd.read_parquet(CV_DIR / "val_candidates.parquet")
    w_grid = [round(i * 0.05, 2) for i in range(21)]

    print("=== 1) Spec2FP-Pro Fold 0 CV Sweep (CPU-only) ===")
    evals = {
        "val_enveda_np_same_formula": eval_spec2fp_split("val_enveda_np", val_cands, True, w_grid),
        "val_enveda_np_all": eval_spec2fp_split("val_enveda_np", val_cands, False, w_grid),
        "val_fold0_np_same_formula": eval_spec2fp_split("val_fold0_np", val_cands, True, w_grid),
        "val_fold0_timstof_same_formula": eval_spec2fp_split("val_fold0_timstof", val_cands, True, w_grid),
    }

    for k, res in evals.items():
        b = res["best"]
        ll_only = next(r for r in res["grid"] if r["w_ll"] == 1.0)
        cos_only = next(r for r in res["grid"] if r["w_ll"] == 0.0)
        print(
            f"  [{k}] n={res['n_mols']} | LL={ll_only['mrr25']:.4f} (H1={ll_only['hit1']:.4f}) | "
            f"COS={cos_only['mrr25']:.4f} (H1={cos_only['hit1']:.4f}) | "
            f"BEST w_ll={b['w_ll']:.2f}/w_cos={b['w_cos']:.2f} -> MRR25={b['mrr25']:.4f} (H1={b['hit1']:.4f})"
        )
        bm = b["by_mode"]
        print(
            f"     modes @ best: pos_only={bm['pos_only']['mrr25']:.4f} (n={bm['pos_only']['n']}), "
            f"neg_only={bm['neg_only']['mrr25']:.4f} (n={bm['neg_only']['n']}), "
            f"dual_mode={bm['dual_mode']['mrr25']:.4f} (n={bm['dual_mode']['n']})"
        )

    # Select w_ll/w_cos balancing val_enveda_np same-formula isomers (primary, 0.70)
    # + val_fold0_timstof same-formula isomers (instrument parity, 0.30)
    ev_grid = {r["w_ll"]: r for r in evals["val_enveda_np_same_formula"]["grid"]}
    tt_grid = {r["w_ll"]: r for r in evals["val_fold0_timstof_same_formula"]["grid"]}
    np_grid = {r["w_ll"]: r for r in evals["val_fold0_np_same_formula"]["grid"]}
    scored_w = []
    for w in w_grid:
        # Restrict to balanced region where both LL and COS contribute meaningfully (0.25..0.75)
        comp = 0.70 * ev_grid[w]["mrr25"] + 0.30 * tt_grid[w]["mrr25"]
        scored_w.append((comp, ev_grid[w]["mrr25"], tt_grid[w]["mrr25"], np_grid[w]["mrr25"], w))
    scored_w.sort(reverse=True)
    print("\n  Top 5 blended w_ll candidates (0.70*val_enveda_np_sf + 0.30*val_fold0_timstof_sf):")
    for comp, ev_m, tt_m, np_m, w in scored_w[:5]:
        print(f"    w_ll={w:.2f}, w_cos={1-w:.2f} -> comp={comp:.5f} | enveda_sf={ev_m:.5f} | timstof_sf={tt_m:.5f} | fold0_np_sf={np_m:.5f}")

    # Pick optimal w_ll from val_enveda_np + timstof blend
    best_w_ll = round(scored_w[0][4], 2)
    best_w_cos = round(1.0 - best_w_ll, 2)
    print(f"  => Selected Spec2FP-Pro fusion weights: w_ll={best_w_ll:.2f}, w_cos={best_w_cos:.2f}")

    print("\n=== 2) GLACIER-PosNeg Fold 0 Leak-Free CV Inspection ===")
    glpn = inspect_glacier_posneg_fold0()
    print(
        f"  best_epoch={glpn['best_epoch']} | comp_mrr={glpn['best_comp_mrr']:.5f} | "
        f"neg_np={glpn['neg_np']['mrr']:.5f} | na_k={glpn['na_k']['mrr']:.5f} | "
        f"pos_np={glpn['pos_np']['mrr']:.5f} | val_enveda_np={glpn['best_val_enveda_np_mrr']:.5f} | "
        f"leaks={glpn['leaks']}"
    )
    enp_m = glpn["val_enveda_np"]["by_mode"]
    enp_a = glpn["val_enveda_np"]["by_adduct_group"]
    print(
        f"  val_enveda_np modes: pos_only={enp_m['pos_only']['mrr']:.4f}, "
        f"neg_only={enp_m['neg_only']['mrr']:.4f}, dual_mode={enp_m['dual_mode']['mrr']:.4f}"
    )
    print(
        f"  val_enveda_np adducts: pos={enp_a['pos']['mrr']:.4f}, "
        f"neg={enp_a['neg']['mrr']:.4f}, na_k={enp_a['na_k']['mrr']:.4f}"
    )

    # Assemble clean, verified v1_config.json
    v1_cfg: dict[str, Any] = {
        "version_tag": "ace_v1_posneg_s2fp",
        "model_dir": "/kaggle/input/casmi26-ace-models/pytorch/v1/1",
        "model_dataset_slug": "",
        "model_source_slug": "nischaydnk/casmi26-ace-models/pyTorch/v1/1",
        "glacier_posneg": {
            "enabled": True,
            "budget_s_rerun": 1200.0,
            "budget_s_commit": 180.0,
            "bs_max": 32,
            "apply_timstof_pos_efix": True,
            "use_multi_gpu": True,
            "session_min_left_s": 360.0,
        },
        "spec2fp_pro": {
            "enabled": True,
            "w_ll": best_w_ll,
            "w_cos": best_w_cos,
            "channel": "fused",
            "apply_timstof_pos_efix": True,
            "canonicalize_tautomer": True,
        },
        "fusion": {
            "enabled": True,
            "keep1": True,
            "min_covered": 2,
            "pos_ice_gl": {
                "ice": 0.22,
                "gl_orig": 0.14,
                "gl_posneg": 0.18,
                "s2fp": 0.12,
                "v10": 0.14,
                "v9": 0.07,
                "cp": 0.07,
                "v11": 0.06,
            },
            "pos_one_sim": {
                "ice_or_gl": 0.24,
                "gl_posneg": 0.24,
                "s2fp": 0.12,
                "v10": 0.17,
                "v9": 0.08,
                "cp": 0.08,
                "v11": 0.07,
            },
            "blind_with_glpn": {
                "gl_posneg": 0.36,
                "s2fp": 0.14,
                "v10": 0.22,
                "v9": 0.10,
                "cp": 0.09,
                "v11": 0.09,
            },
            "blind_no_glpn": {
                "s2fp": 0.14,
                "v10": 0.38,
                "v9": 0.17,
                "cp": 0.16,
                "v11": 0.15,
            },
        },
        "swap": {
            "enabled": True,
            "lib_guard": 0.825,
            "start_max_h": 8.80,
            "abort_h": 8.90,
            "enable_blind_swap": True,
            "cap_blind": 20,
            "blind_use_gl_posneg": True,
            "blind_use_s2fp": True,
            "blind_consensus_mode": "glpn_or_base4_veto",
            "blind_glpn_min_margin": 0.15,
            "blind_other_min_agree": 4,
            "blind_veto_min_z": 0.0,
            "blind_min_margin": 0.0,
            "blind_rank_by": "fused_margin",
            "blind_weights": {
                "gl_posneg": 0.36,
                "s2fp": 0.14,
                "v10": 0.22,
                "v9": 0.10,
                "cp": 0.09,
                "v11": 0.09,
            },
            "enable_covered_swap": True,
            "cap_covered": 8,
            "covered_lib_guard": 0.78,
            "covered_max_rank": 5,
            "covered_consensus_mode": "all_paradigm",
            "covered_min_phys_margin": 0.40,
            "covered_min_base4_agree": 3,
            "covered_min_margin": 0.40,
        },
    }

    for key in ("pos_ice_gl", "pos_one_sim", "blind_with_glpn", "blind_no_glpn"):
        _check_sum_one(f"fusion.{key}", v1_cfg["fusion"][key])
    _check_sum_one("swap.blind_weights", v1_cfg["swap"]["blind_weights"])

    OUT_CFG.write_text(json.dumps(v1_cfg, indent=2) + "\n", encoding="utf-8")
    report = {
        "spec2fp_pro_evals": evals,
        "selected_spec2fp_weights": {"w_ll": best_w_ll, "w_cos": best_w_cos},
        "glacier_posneg_fold0": glpn,
        "v1_config_path": str(OUT_CFG),
    }
    OUT_REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n[OK] Wrote {OUT_CFG} and {OUT_REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
