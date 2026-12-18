#!/usr/bin/env python3
"""Verify 5/5 Ace-FwdFrag-GPS FP16 Checkpoints & Benchmark Standalone + Incremental 9-Family C1 Ensemble Lift.

Measures exact 0%-leak OOF MRR@25 on:
  - clean223 (n=223, Fold 0 strictly 0%-leak!)
  - val_enveda_np (n=241, ALL 5 folds strictly 0%-leak!)
  - Full 5-fold mean OOF comp_mrr (vg_neg, vg_na, vg_pos)
  - Incremental ensemble MRR@25 on top of our existing v7 models:
    (GLACIER, FIORA v2, ICEBERG, IsomerCross, Spec2FP v2, UltraMS v2, DreaMS-10226, V10)!
"""
from __future__ import annotations

import collections
import gc
import json
import math
import multiprocessing as mp
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

ROOT = Path("/workspace/casmi26")
GPS_ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else (ROOT / "checkpoints" / "ace_fwdfrag_gps_gen")
META_DIR = ROOT / "checkpoints" / "meta_ranker"
OOF_8FAM_P = META_DIR / "oof_clean_8fam_v10_fold0.parquet"
CACHE_F0 = ROOT / "checkpoints" / "glacier_posneg" / "fold0" / "data_cache_fold0.pkl"
FIORA_V2_F0_PREDS = ROOT / "checkpoints" / "fiora_posneg_v2" / "fold0" / "val_preds_fiora_v2_fold0.pkl"
ENP_GT_P = ROOT / "data" / "cv_benchmark" / "val_enveda_np_gt.parquet"

sys.path.insert(0, str(ROOT / "src" / "models"))
import ace_fwdfrag_gps_kit as kit
from train_ace_fwdfrag_gps import _worker_featurize_smis, verify_gps_fp16_checkpoint


def zscore_1d(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    fin = np.isfinite(v)
    if fin.sum() < 2:
        return np.zeros_like(v)
    s = float(v[fin].std())
    if s < 1e-8:
        return np.zeros_like(v)
    return np.where(fin, (v - float(v[fin].mean())) / s, 0.0)


def eval_mrr_r1_df(df: pd.DataFrame, score_col: str, qids: list[str]) -> dict[str, float]:
    sub = df[df["qid"].isin(qids)]
    mrrs, r1s = [], []
    for qid, grp in sub.groupby("qid", sort=False):
        sc = grp[score_col].to_numpy(dtype=np.float64)
        tr = grp["is_true"].to_numpy(dtype=bool)
        if not np.any(tr):
            continue
        ti = int(np.argmax(tr))
        tv = float(sc[ti])
        if not math.isfinite(tv):
            mrrs.append(0.0); r1s.append(0.0); continue
        other = np.delete(sc, ti)
        rk = 1 + int(np.sum(np.isfinite(other) & (other >= tv)))
        mrrs.append(1.0 / rk if rk <= 25 else 0.0)
        r1s.append(1.0 if rk == 1 else 0.0)
    return {"n": len(mrrs), "mrr25": round(float(np.mean(mrrs)), 5), "r1": round(float(np.mean(r1s)), 5)}


@torch.no_grad()
def score_gps_on_aligned_queries(
    ckpt_path: Path,
    q_specs: dict[str, list[Any]],
    cands_by_q: dict[str, list[str]],
    mol_cache: dict[str, tuple[Any, Any]],
    device: torch.device,
) -> dict[str, dict[str, float]]:
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    model = kit.AceFwdFragGPS(ck["cfg"]).to(device)
    model.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in ck["state_dict"].items()}, strict=True)
    model.eval()
    max_frags = int(ck["cfg"].get("max_frags", 256))

    jobs_by_smi: dict[str, set[tuple[str, float, str, float]]] = collections.defaultdict(set)
    for qid, cs in cands_by_q.items():
        recs = q_specs.get(qid, [])
        for r in recs:
            ad_c = kit.canonical_adduct(r[4])
            ce_r = round(float(r[5]), 1)
            instr = str(r[6])
            pmz_r = round(float(r[7]), 2)
            for s in cs:
                if s in mol_cache and mol_cache[s][0] is not None:
                    jobs_by_smi[s].add((ad_c, ce_r, instr, pmz_r))

    pred_cache: dict[tuple[str, str, float, str, float], np.ndarray] = {}
    smi_keys = sorted(jobs_by_smi.keys())
    for i0 in range(0, len(smi_keys), 96):
        sub_smis = smi_keys[i0 : i0 + 96]
        gs = [mol_cache[s][0] for s in sub_smis]
        fis = [mol_cache[s][1] for s in sub_smis]
        gb = kit.collate_graphs(gs, device=device)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            H, a_valid, g_mol, adj, atom_elem = model.encode_graphs(gb, edge_drop=0.0)
        A_g = H.shape[1]
        mol_mr, mol_ff, mol_fn = [], [], []
        K_max = 1
        for fi in fis:
            mr, ff, _, fn = kit.build_frag_tensors(fi, max_atoms=A_g, max_frags=max_frags)
            mol_mr.append(mr); mol_ff.append(ff); mol_fn.append(fn)
            if fn > K_max:
                K_max = fn
        mr_m = torch.zeros((len(sub_smis), K_max, A_g), dtype=torch.float32, device=device)
        ff_m = torch.zeros((len(sub_smis), K_max, 11), dtype=torch.float32, device=device)
        fv_m = torch.zeros((len(sub_smis), K_max), dtype=torch.bool, device=device)
        for mi in range(len(sub_smis)):
            fn = mol_fn[mi]
            if fn > 0:
                mr_m[mi, :fn, :A_g] = torch.from_numpy(mol_mr[mi][:fn, :A_g]).to(device)
                ff_m[mi, :fn] = torch.from_numpy(mol_ff[mi][:fn]).to(device)
                fv_m[mi, :fn] = True

        mol_rep_idx, job_keys, ad_ids, ce_vs, ce_ks, pols, tims, pmzs, ch_acts = [], [], [], [], [], [], [], [], []
        for mi, s in enumerate(sub_smis):
            for ad_c, ce_r, instr, pmz_r in sorted(jobs_by_smi[s]):
                pol = kit.adduct_polarity(ad_c)
                _, ca = kit.get_ion_channel_offsets(ad_c, pol)
                mol_rep_idx.append(mi); job_keys.append((s, ad_c, ce_r, instr, pmz_r))
                ad_ids.append(kit.adduct_to_index(ad_c))
                ce_vs.append(ce_r if ce_r > 0 else 30.0)
                ce_ks.append(1.0 if ce_r > 0 else 0.0)
                pols.append(float(pol))
                tims.append(1.0 if instr == "QTOF" else 0.0)
                pmzs.append(pmz_r); ch_acts.append(ca)

        for j0 in range(0, len(job_keys), 192):
            j1 = min(len(job_keys), j0 + 192)
            r_idx = torch.tensor(mol_rep_idx[j0:j1], dtype=torch.long, device=device)
            cond = model.encode_condition(
                torch.tensor(ad_ids[j0:j1], dtype=torch.long, device=device),
                torch.tensor(ce_vs[j0:j1], dtype=torch.float32, device=device),
                torch.tensor(ce_ks[j0:j1], dtype=torch.float32, device=device),
                torch.tensor(pols[j0:j1], dtype=torch.float32, device=device),
                torch.tensor(tims[j0:j1], dtype=torch.float32, device=device),
                torch.tensor(pmzs[j0:j1], dtype=torch.float32, device=device),
            )
            ch_t = torch.from_numpy(np.stack(ch_acts[j0:j1], axis=0)).to(device)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                psq = model.predict_from_graph_tokens(
                    H[r_idx], a_valid[r_idx], g_mol[r_idx], adj[r_idx], atom_elem[r_idx],
                    mr_m[r_idx], ff_m[r_idx], fv_m[r_idx], cond, ch_t,
                )
            psq_np = psq.float().cpu().numpy().astype(np.float16)
            for lj, key in enumerate(job_keys[j0:j1]):
                fn = mol_fn[mol_rep_idx[j0 + lj]]
                pred_cache[key] = psq_np[lj, :fn]

    out: dict[str, dict[str, float]] = {}
    gate_cache: dict[tuple[str, str, int], np.ndarray] = {}
    for qid, cs in cands_by_q.items():
        recs = q_specs.get(qid, [])
        q_out = {}
        for s in cs:
            g_fi = mol_cache.get(s)
            if g_fi is None or g_fi[1] is None or not recs:
                q_out[s] = 0.0; continue
            fi = g_fi[1]
            s_vals = []
            for r in recs:
                ad_c = kit.canonical_adduct(r[4]); ce_r = round(float(r[5]), 1)
                instr = str(r[6]); pmz_r = round(float(r[7]), 2); peaks = r[8]
                pol = kit.adduct_polarity(ad_c)
                psq = pred_cache.get((s, ad_c, ce_r, instr, pmz_r))
                if psq is None:
                    continue
                gk = (s, ad_c, pol)
                fg = gate_cache.get(gk)
                if fg is None:
                    _, ca = kit.get_ion_channel_offsets(ad_c, pol)
                    mr, _, _, _ = kit.build_frag_tensors(fi, max_atoms=fi["n_atoms"], max_frags=max_frags)
                    fg, _ = kit.compute_frag_channel_gate(mr, fi["elem_id"], ca)
                    gate_cache[gk] = fg
                c05, c75, c10, es = kit.score_forward_multi_metric(
                    peaks[:, 0], peaks[:, 1], float(r[7]), pol, ad_c, fi["mass"], fg, psq.astype(np.float32)
                )
                s_vals.append(0.30 * c05 + 0.25 * c75 + 0.15 * c10 + 0.30 * es)
            q_out[s] = float(np.mean(s_vals)) if s_vals else 0.0
        out[qid] = q_out
    del model
    torch.cuda.empty_cache()
    return out


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda:0")

    # 1. Verify all available folds (expecting 0..4)
    avail_folds = [k for k in range(5) if (GPS_ROOT / f"fold{k}" / f"ace_fwdfrag_gps_fold{k}_fp16.pt").exists()]
    print(f"[eval-gps] Found {len(avail_folds)} folds: {avail_folds}", flush=True)

    ver_map = {}
    fold_metrics = {}
    for k in avail_folds:
        fp = GPS_ROOT / f"fold{k}" / f"ace_fwdfrag_gps_fold{k}_fp16.pt"
        ver_map[f"fold{k}"] = verify_gps_fp16_checkpoint(fp, device)
        mp_f = GPS_ROOT / f"fold{k}" / "metrics.json"
        if mp_f.exists():
            m = json.load(open(mp_f))
            fold_metrics[f"fold{k}"] = {
                "best_epoch": m["best_epoch"],
                "comp_mrr": m["best_comp_mrr"],
                "enp_mrr": m["best_eval"].get("vg_enveda_np", {}).get("mrr"),
                "neg_mrr": m["best_eval"].get("vg_neg", {}).get("mrr"),
                "na_mrr": m["best_eval"].get("vg_na", {}).get("mrr"),
                "pos_mrr": m["best_eval"].get("vg_pos", {}).get("mrr"),
                "overlap": m["verified_train_val_ik14_overlap"],
            }

    # 2. Load aligned 8-family OOF table (464 strictly clean queries: clean223 + val_enveda_np n=241)
    df = pd.read_parquet(OOF_8FAM_P)
    gc.disable()
    with open(CACHE_F0, "rb") as f:
        dc0 = pickle.load(f)
    gc.enable()

    # Map qid -> recs
    q_specs: dict[str, list[Any]] = {}
    pk_map = {"vg_neg": "neg_np", "vg_na": "na_k", "vg_pos": "pos_np", "vg_enveda_np": "val_enveda_np"}
    for pk, pname in pk_map.items():
        for gid, _, recs, _ in dc0[pk]:
            q_specs[f"{pname}||{gid}"] = recs

    cands_by_q: dict[str, list[str]] = {}
    for qid, grp in df.groupby("qid", sort=False):
        cands_by_q[str(qid)] = grp["canon_smiles"].astype(str).tolist()

    all_smis = sorted({s for cs in cands_by_q.values() for s in cs})
    n_w = 16
    ch = max(16, (len(all_smis) + n_w * 4 - 1) // (n_w * 4))
    mol_cache: dict[str, tuple[Any, Any]] = {}
    with mp.get_context("fork").Pool(processes=n_w) as pool:
        for part in pool.map(_worker_featurize_smis, [(all_smis[i : i + ch], 110, 256) for i in range(0, len(all_smis), ch)]):
            for s, g, fi in part:
                mol_cache[s] = (g, fi)

    # Score Fold 0 (0%-leak on BOTH clean223 & ENP241) and all available folds
    fold_raw: dict[int, dict[str, dict[str, float]]] = {}
    for k in avail_folds:
        fp = GPS_ROOT / f"fold{k}" / f"ace_fwdfrag_gps_fold{k}_fp16.pt"
        fold_raw[k] = score_gps_on_aligned_queries(fp, q_specs, cands_by_q, mol_cache, device)

    df["gps_f0_raw"] = [fold_raw[0][str(q)].get(str(s), 0.0) for q, s in zip(df["qid"], df["canon_smiles"])]
    df["gps_5f_raw"] = [
        float(np.mean([fold_raw[k][str(q)].get(str(s), 0.0) for k in avail_folds]))
        for q, s in zip(df["qid"], df["canon_smiles"])
    ]

    # Z-score every model per query
    raw_cols = [
        "gps_f0_raw", "gps_5f_raw", "jnliang_v10", "jnliang_v10_cv", "glacier_posneg",
        "fiora_posneg", "fiora_v2_hyb", "iceberg_posneg", "isomercross_pro",
        "spec2fp_10226_fused", "ultrams_10226_fused",
    ]
    for col in raw_cols:
        if col in df.columns:
            zname = "z_" + col.replace("_raw", "")
            df[zname] = df.groupby("qid")[col].transform(lambda s: zscore_1d(s.to_numpy()))

    all_qids = df["qid"].unique().tolist()
    c223_qids = df.loc[df["panel"] != "val_enveda_np", "qid"].unique().tolist()
    enp_qids = df.loc[df["panel"] == "val_enveda_np", "qid"].unique().tolist()

    standalone = {}
    for col in ["z_gps_f0", "z_gps_5f", "z_glacier_posneg", "z_fiora_v2_hyb", "z_jnliang_v10", "z_jnliang_v10_cv", "z_iceberg_posneg", "z_isomercross_pro", "z_spec2fp_10226_fused", "z_ultrams_10226_fused"]:
        if col in df.columns:
            standalone[col] = {
                "clean223": eval_mrr_r1_df(df, col, c223_qids),
                "enp241": eval_mrr_r1_df(df, col, enp_qids),
                "all464": eval_mrr_r1_df(df, col, all_qids),
            }

    # Incremental C1 ensemble test using v7 FIORA v2 + GLACIER + ICEBERG + ICX + S2F + UMS + V10
    w_base = {
        "pos_only":  {"z_jnliang_v10": 0.26, "z_glacier_posneg": 0.16, "z_fiora_v2_hyb": 0.20, "z_iceberg_posneg": 0.17, "z_isomercross_pro": 0.04, "z_spec2fp_10226_fused": 0.05, "z_ultrams_10226_fused": 0.12},
        "neg_only":  {"z_jnliang_v10": 0.34, "z_glacier_posneg": 0.34, "z_fiora_v2_hyb": 0.21, "z_spec2fp_10226_fused": 0.09, "z_ultrams_10226_fused": 0.02},
        "dual_mode": {"z_jnliang_v10": 0.24, "z_glacier_posneg": 0.28, "z_fiora_v2_hyb": 0.24, "z_iceberg_posneg": 0.06, "z_isomercross_pro": 0.04, "z_spec2fp_10226_fused": 0.10, "z_ultrams_10226_fused": 0.04},
    }
    base_sc = np.zeros(len(df), dtype=np.float64)
    for i_r, row in enumerate(df.itertuples(index=False)):
        wm = w_base.get(str(row.mode_group), w_base["pos_only"])
        s = 0.0
        for kc, kv in wm.items():
            val = float(getattr(row, kc))
            if math.isfinite(val):
                s += kv * val
        base_sc[i_r] = s
    df["c1_base"] = base_sc

    ens_sweep = {}
    ens_sweep["c1_base_8fam_v7"] = {
        "clean223": eval_mrr_r1_df(df, "c1_base", c223_qids),
        "enp241": eval_mrr_r1_df(df, "c1_base", enp_qids),
        "all464": eval_mrr_r1_df(df, "c1_base", all_qids),
    }
    for gcol in ("z_gps_f0", "z_gps_5f"):
        for wg in (0.05, 0.08, 0.12, 0.16, 0.20):
            cname = f"c1_plus_{gcol}_{wg:.2f}"
            df[cname] = (1.0 - wg) * df["c1_base"] + wg * df[gcol]
            ens_sweep[cname] = {
                "clean223": eval_mrr_r1_df(df, cname, c223_qids),
                "enp241": eval_mrr_r1_df(df, cname, enp_qids),
                "all464": eval_mrr_r1_df(df, cname, all_qids),
            }

    sub_c223 = df[df["qid"].isin(c223_qids)]
    corrs = {}
    for partner in ["z_jnliang_v10", "z_jnliang_v10_cv", "z_glacier_posneg", "z_fiora_v2_hyb", "z_iceberg_posneg", "z_spec2fp_10226_fused"]:
        if partner in sub_c223.columns:
            a = sub_c223["z_gps_f0"].to_numpy()
            b = sub_c223[partner].to_numpy()
            m = np.isfinite(a) & np.isfinite(b)
            corrs[partner] = round(float(np.corrcoef(a[m], b[m])[0, 1]), 4)

    out = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "avail_folds": avail_folds,
        "checkpoints": ver_map,
        "fold_metrics": fold_metrics,
        "standalone_aligned": standalone,
        "incremental_c1_sweep": ens_sweep,
        "orthogonality_clean223_r": corrs,
        "wall_sec": round(time.time() - t0, 1),
    }
    out_p = GPS_ROOT / "benchmark_5fold_full.json"
    with open(out_p, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2), flush=True)
    print(f"\n[DONE] Saved Ace-FwdFrag-GPS 5-fold benchmark to {out_p} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
