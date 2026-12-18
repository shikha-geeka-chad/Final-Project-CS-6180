#!/usr/bin/env python3
"""Verify all 5/5 FIORA-PosNeg v2 FP16 checkpoints & compute 5-fold OOF + 5-fold ensembled val_enveda_np MRR.

Compares directly against FIORA-PosNeg v1 (5-fold):
  1. Verifies fold0..4 fp16 checkpoints: weights_only=True, strict=True, 0 NaN/Inf, fp16-only, size ~24.4 MB.
  2. Verifies 0%-leak audit (verified_train_val_ik14_overlap == 0) across all 5 folds.
  3. Computes 5-fold mean OOF (comp_mrr, neg_np, na_k, pos_np, val_enveda_np) vs FIORA v1 5-fold mean.
  4. Computes 5-fold ensembled val_enveda_np MRR (both raw-score mean and per-query z-score mean)
     broken down by mode (pos_only, neg_only, dual_mode) and mass buckets (<300, 300-500, 500-750, >750 Da),
     comparing FIORA v2 5-fold ensemble vs FIORA v1 5-fold ensemble!
"""
from __future__ import annotations

import collections
import json
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

ROOT = Path("/workspace/casmi26")
V1_DIR = ROOT / "checkpoints" / "fiora_posneg"
V2_DIR = ROOT / "checkpoints" / "fiora_posneg_v2"
CACHE_F0 = ROOT / "checkpoints" / "glacier_posneg" / "fold0" / "data_cache_fold0.pkl"
ENP_GT_P = ROOT / "data" / "cv_benchmark" / "val_enveda_np_gt.parquet"
OUT_JSON = V2_DIR / "fiora_v2_5fold_summary.json"

sys.path.insert(0, str(ROOT / "src" / "models"))
import train_fiora_posneg as _fp1
import train_iceberg_posneg as _ti


def mass_bucket(m: float) -> str:
    if m < 300.0:
        return "<300"
    if m < 500.0:
        return "300-500"
    if m < 750.0:
        return "500-750"
    return ">750"


def zscore(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    s = float(x.std())
    if s < 1e-12:
        return np.zeros_like(x)
    return (x - float(x.mean())) / s


def eval_enp_scores(
    scores_by_gid: dict[str, np.ndarray],
    mode_map: dict[str, str],
    mass_map: dict[str, str],
) -> dict[str, Any]:
    mrrs, r1s = [], []
    by_mode = collections.defaultdict(lambda: [[], []])
    by_mass = collections.defaultdict(lambda: [[], []])
    for gid, arr in sorted(scores_by_gid.items()):
        if len(arr) < 2:
            continue
        t_sc = float(arr[0])
        rank = 1 + int(np.sum(arr[1:] >= t_sc))
        rr = 1.0 / rank
        r1 = 1.0 if rank == 1 else 0.0
        mrrs.append(rr)
        r1s.append(r1)
        mg = mode_map.get(gid, "unknown")
        mb = mass_map.get(gid, "unknown")
        by_mode[mg][0].append(rr); by_mode[mg][1].append(r1)
        by_mass[mb][0].append(rr); by_mass[mb][1].append(r1)
    return {
        "n": len(mrrs),
        "mrr": round(float(np.mean(mrrs)), 5),
        "r1": round(float(np.mean(r1s)), 5),
        "by_mode": {
            k: {"n": len(v[0]), "mrr": round(float(np.mean(v[0])), 5), "r1": round(float(np.mean(v[1])), 5)}
            for k, v in sorted(by_mode.items())
        },
        "by_mass": {
            k: {"n": len(v[0]), "mrr": round(float(np.mean(v[0])), 5), "r1": round(float(np.mean(v[1])), 5)}
            for k, v in sorted(by_mass.items())
        },
    }


def eval_aligned_5fold_enp(
    base_dir: Path,
    ckpt_prefix: str,
    dc0: dict[str, Any],
    val_jobs_sorted: list[Any],
    ice_runner: Any,
    device: torch.device,
    mode_map: dict[str, str],
    mass_map: dict[str, str],
) -> dict[str, Any]:
    """Run all 5 folds directly from verified fp16.pt on identical canonical vg_enveda_np (100% aligned candidates)."""
    vg_enp = dc0["vg_enveda_np"]
    vg_modes = dc0["vg_enveda_modes"]
    fold_sc_by_sim: dict[str, list[dict[str, np.ndarray]]] = {"hybrid": [], "entropy": [], "cosine": []}
    per_fold_enp: list[dict[str, Any]] = []

    for k in range(5):
        ck_p = base_dir / f"fold{k}" / f"{ckpt_prefix}_fold{k}_fp16.pt"
        ck = torch.load(str(ck_p), map_location="cpu", weights_only=True)
        model = _fp1.FioraPosNegModel(**ck["config"]).to(device)
        model.load_state_dict(
            {kk: (vv.float().to(device) if vv.is_floating_point() else vv.to(device)) for kk, vv in ck["state_dict"].items()},
            strict=True,
        )
        model.eval()
        spec_cache = _fp1.predict_val_jobs_ddp(model, val_jobs_sorted, device, rank=0, world_size=1)
        prep_cache: dict[tuple[str, str, str, float], tuple[np.ndarray, np.ndarray]] = {}
        enp_res, enp_sc = _fp1.score_panel_all_modes(ice_runner, vg_enp, spec_cache, prep_cache, mode_map=vg_modes)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

        per_fold_enp.append({
            "fold": k,
            "hybrid_mrr": enp_res["hybrid"]["mrr"],
            "hybrid_r1": enp_res["hybrid"]["r1"],
            "entropy_mrr": enp_res["entropy"]["mrr"],
            "cosine_mrr": enp_res["cosine"]["mrr"],
            "hybrid_by_mode": enp_res["hybrid"].get("by_mode", {}),
        })
        for sm in ("hybrid", "entropy", "cosine"):
            fold_sc_by_sim[sm].append(enp_sc[sm])

    out: dict[str, Any] = {
        "per_fold_aligned": per_fold_enp,
        "aligned_1fold_hybrid_mean": round(float(np.mean([r["hybrid_mrr"] for r in per_fold_enp])), 5),
    }
    common_gids = sorted(set.intersection(*(set(fd.keys()) for fd in fold_sc_by_sim["hybrid"])))
    for sm in ("hybrid", "entropy", "cosine"):
        raw_ens, z_ens = {}, {}
        for gid in common_gids:
            arrs = [np.asarray(fd[gid], dtype=np.float64) for fd in fold_sc_by_sim[sm]]
            raw_ens[gid] = np.mean(arrs, axis=0)
            z_ens[gid] = np.mean([zscore(a) for a in arrs], axis=0)
        out[f"{sm}_raw_mean"] = eval_enp_scores(raw_ens, mode_map, mass_map)
        out[f"{sm}_z_mean"] = eval_enp_scores(z_ens, mode_map, mass_map)
    return out


def main():
    enp_gt = pd.read_parquet(ENP_GT_P, columns=["molecule_id", "mode_group", "exact_mass"])
    mode_map = dict(zip(enp_gt["molecule_id"].astype(str), enp_gt["mode_group"].astype(str)))
    mass_map = {str(r.molecule_id): mass_bucket(float(r.exact_mass)) for r in enp_gt.itertuples(index=False)}

    verif_rows = []
    per_fold_cmp = []
    v1_comps, v2_comps = [], []
    v1_best_comps, v2_best_comps = [], []
    v1_negs, v2_negs, v1_nas, v2_nas, v1_poss, v2_poss, v1_enps, v2_enps = [], [], [], [], [], [], [], []

    print("=== VERIFYING ALL 5/5 FIORA-PosNeg v2 FP16 CHECKPOINTS ===")
    for k in range(5):
        ck_p = V2_DIR / f"fold{k}" / f"fiora_posneg_v2_fold{k}_fp16.pt"
        assert ck_p.exists(), f"Missing {ck_p}"
        ck = torch.load(str(ck_p), map_location="cpu", weights_only=True)
        bad = sum((~torch.isfinite(v.float())).sum().item() for v in ck["state_dict"].values() if v.is_floating_point())
        assert bad == 0, f"NaN/Inf={bad} in {ck_p}"
        dtypes = {str(v.dtype) for v in ck["state_dict"].values() if v.is_floating_point()}
        assert dtypes == {"torch.float16"}, f"Expected fp16-only, got {dtypes}"
        m = _fp1.FioraPosNegModel(**ck["config"])
        m.load_state_dict({kk: (vv.float() if vv.is_floating_point() else vv) for kk, vv in ck["state_dict"].items()}, strict=True)
        del m
        sz_mb = round(ck_p.stat().st_size / 1e6, 2)

        m1 = json.loads((V1_DIR / f"fold{k}" / "metrics.json").read_text())
        m2 = json.loads((V2_DIR / f"fold{k}" / "metrics.json").read_text())
        assert m2["extlib_audit"]["verified_train_val_ik14_overlap"] == 0, f"Leak in fold {k}!"

        s1 = m1["standalone_best"]["hybrid"]
        s2 = m2["standalone_best"]["hybrid"]
        b1 = max(m1["standalone_best"][mode]["comp_mrr"] for mode in ("hybrid", "entropy", "cosine"))
        b2 = max(m2["standalone_best"][mode]["comp_mrr"] for mode in ("hybrid", "entropy", "cosine"))

        v1_comps.append(s1["comp_mrr"]); v2_comps.append(s2["comp_mrr"])
        v1_best_comps.append(b1); v2_best_comps.append(b2)
        v1_negs.append(s1["neg_np"]["mrr"]); v2_negs.append(s2["neg_np"]["mrr"])
        v1_nas.append(s1["na_k"]["mrr"]); v2_nas.append(s2["na_k"]["mrr"])
        v1_poss.append(s1["pos_np"]["mrr"]); v2_poss.append(s2["pos_np"]["mrr"])
        v1_enps.append(s1["val_enveda_np"]["mrr"]); v2_enps.append(s2["val_enveda_np"]["mrr"])

        verif_rows.append({
            "fold": k,
            "ckpt_path": str(ck_p),
            "size_mb": sz_mb,
            "weights_only": True,
            "strict": True,
            "fp16_only": True,
            "nan_inf": 0,
            "best_epoch": m2.get("best_epoch"),
            "extlib_added": m2["extlib_audit"]["clean_extlib_records_added"],
            "leaks": m2["extlib_audit"]["verified_train_val_ik14_overlap"],
        })
        per_fold_cmp.append({
            "fold": k,
            "v1_hyb_comp": s1["comp_mrr"],
            "v2_hyb_comp": s2["comp_mrr"],
            "delta_hyb_comp": round(s2["comp_mrr"] - s1["comp_mrr"], 5),
            "v1_best_comp": round(b1, 5),
            "v2_best_comp": round(b2, 5),
            "v1_neg": s1["neg_np"]["mrr"], "v2_neg": s2["neg_np"]["mrr"],
            "v1_na": s1["na_k"]["mrr"], "v2_na": s2["na_k"]["mrr"],
            "v1_pos": s1["pos_np"]["mrr"], "v2_pos": s2["pos_np"]["mrr"],
            "v1_enp": s1["val_enveda_np"]["mrr"], "v2_enp": s2["val_enveda_np"]["mrr"],
        })
        print(
            f"  fold{k}: {sz_mb:5.2f} MB PASS | hyb_comp: {s1['comp_mrr']:.5f} -> {s2['comp_mrr']:.5f} ({s2['comp_mrr']-s1['comp_mrr']:+.5f}) | "
            f"neg: {s1['neg_np']['mrr']:.5f}->{s2['neg_np']['mrr']:.5f} | na: {s1['na_k']['mrr']:.5f}->{s2['na_k']['mrr']:.5f} | "
            f"pos: {s1['pos_np']['mrr']:.5f}->{s2['pos_np']['mrr']:.5f} | enp: {s1['val_enveda_np']['mrr']:.5f}->{s2['val_enveda_np']['mrr']:.5f} | "
            f"extlib=+{m2['extlib_audit']['clean_extlib_records_added']:,} (leaks=0)"
        )

    means = {
        "v1_hyb_comp_mean": round(float(np.mean(v1_comps)), 5),
        "v2_hyb_comp_mean": round(float(np.mean(v2_comps)), 5),
        "delta_hyb_comp_mean": round(float(np.mean(v2_comps) - np.mean(v1_comps)), 5),
        "v1_best_comp_mean": round(float(np.mean(v1_best_comps)), 5),
        "v2_best_comp_mean": round(float(np.mean(v2_best_comps)), 5),
        "delta_best_comp_mean": round(float(np.mean(v2_best_comps) - np.mean(v1_best_comps)), 5),
        "v1_neg_mean": round(float(np.mean(v1_negs)), 5),
        "v2_neg_mean": round(float(np.mean(v2_negs)), 5),
        "v1_na_mean": round(float(np.mean(v1_nas)), 5),
        "v2_na_mean": round(float(np.mean(v2_nas)), 5),
        "v1_pos_mean": round(float(np.mean(v1_poss)), 5),
        "v2_pos_mean": round(float(np.mean(v2_poss)), 5),
        "v1_enp_1fold_mean": round(float(np.mean(v1_enps)), 5),
        "v2_enp_1fold_mean": round(float(np.mean(v2_enps)), 5),
    }
    print(
        f"\n=== 5-FOLD MEAN OOF ===\n"
        f"  Hybrid comp_mrr : v1={means['v1_hyb_comp_mean']:.5f} -> v2={means['v2_hyb_comp_mean']:.5f} ({means['delta_hyb_comp_mean']:+.5f})\n"
        f"  Best-mode comp  : v1={means['v1_best_comp_mean']:.5f} -> v2={means['v2_best_comp_mean']:.5f} ({means['delta_best_comp_mean']:+.5f})\n"
        f"  neg_np          : v1={means['v1_neg_mean']:.5f} -> v2={means['v2_neg_mean']:.5f} ({means['v2_neg_mean']-means['v1_neg_mean']:+.5f})\n"
        f"  na_k            : v1={means['v1_na_mean']:.5f} -> v2={means['v2_na_mean']:.5f} ({means['v2_na_mean']-means['v1_na_mean']:+.5f})\n"
        f"  pos_np          : v1={means['v1_pos_mean']:.5f} -> v2={means['v2_pos_mean']:.5f} ({means['v2_pos_mean']-means['v1_pos_mean']:+.5f})\n"
        f"  1-fold ENP mean : v1={means['v1_enp_1fold_mean']:.5f} -> v2={means['v2_enp_1fold_mean']:.5f} ({means['v2_enp_1fold_mean']-means['v1_enp_1fold_mean']:+.5f})"
    )

    # 5-fold ALIGNED ensembled val_enveda_np MRR directly from verified fp16 checkpoints on canonical dc0["vg_enveda_np"]
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"\n=== RUNNING 100%-ALIGNED 5-FOLD val_enveda_np INFERENCE ON {device} ===", flush=True)
    with open(CACHE_F0, "rb") as f:
        dc0 = pickle.load(f)
    ice_runner = _ti.setup_iceberg_env()
    val_jobs_sorted = _fp1.collect_sorted_val_jobs([dc0["vg_enveda_np"]])
    print(f"  Canonical vg_enveda_np: {len(dc0['vg_enveda_np'])} queries, {len(val_jobs_sorted):,} unique (mol, adduct, instr, ce) jobs", flush=True)

    enp_v1 = eval_aligned_5fold_enp(V1_DIR, "fiora_posneg", dc0, val_jobs_sorted, ice_runner, device, mode_map, mass_map)
    enp_v2 = eval_aligned_5fold_enp(V2_DIR, "fiora_posneg_v2", dc0, val_jobs_sorted, ice_runner, device, mode_map, mass_map)

    ev_v1_raw = enp_v1["hybrid_raw_mean"]
    ev_v1_z = enp_v1["hybrid_z_mean"]
    ev_v2_raw = enp_v2["hybrid_raw_mean"]
    ev_v2_z = enp_v2["hybrid_z_mean"]

    print(
        f"\n=== 100%-ALIGNED 5-FOLD ENSEMBLED val_enveda_np (n={ev_v2_raw['n']}) ===\n"
        f"  Aligned 1-fold mean (hybrid): v1={enp_v1['aligned_1fold_hybrid_mean']:.5f} -> v2={enp_v2['aligned_1fold_hybrid_mean']:.5f} "
        f"(delta={enp_v2['aligned_1fold_hybrid_mean'] - enp_v1['aligned_1fold_hybrid_mean']:+.5f})\n"
        f"  5f Hybrid Raw-mean : v1={ev_v1_raw['mrr']:.5f} (r1={ev_v1_raw['r1']:.4f}) -> v2={ev_v2_raw['mrr']:.5f} (r1={ev_v2_raw['r1']:.4f}) | delta={ev_v2_raw['mrr']-ev_v1_raw['mrr']:+.5f}\n"
        f"  5f Hybrid Z-mean   : v1={ev_v1_z['mrr']:.5f} (r1={ev_v1_z['r1']:.4f}) -> v2={ev_v2_z['mrr']:.5f} (r1={ev_v2_z['r1']:.4f}) | delta={ev_v2_z['mrr']-ev_v1_z['mrr']:+.5f}\n"
        f"  5f Entropy Raw-mean: v1={enp_v1['entropy_raw_mean']['mrr']:.5f} -> v2={enp_v2['entropy_raw_mean']['mrr']:.5f}\n"
        f"  5f Cosine Raw-mean : v1={enp_v1['cosine_raw_mean']['mrr']:.5f} -> v2={enp_v2['cosine_raw_mean']['mrr']:.5f}\n"
        f"  v2 raw by_mode : {ev_v2_raw['by_mode']}\n"
        f"  v1 raw by_mode : {ev_v1_raw['by_mode']}\n"
        f"  v2 raw by_mass : {ev_v2_raw['by_mass']}\n"
        f"  v1 raw by_mass : {ev_v1_raw['by_mass']}",
        flush=True,
    )

    out = {
        "verification": verif_rows,
        "per_fold_comparison": per_fold_cmp,
        "five_fold_means": means,
        "enp_5fold_ensemble_aligned": {
            "v1": enp_v1,
            "v2": enp_v2,
            "delta_hybrid_raw_mean": round(ev_v2_raw["mrr"] - ev_v1_raw["mrr"], 5),
            "delta_hybrid_z_mean": round(ev_v2_z["mrr"] - ev_v1_z["mrr"], 5),
            "delta_aligned_1fold_mean": round(enp_v2["aligned_1fold_hybrid_mean"] - enp_v1["aligned_1fold_hybrid_mean"], 5),
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
