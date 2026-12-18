#!/usr/bin/env python3
"""Strict Apples-to-Apples Head-to-Head Benchmark: IsomerCross-Pro v2 Fold 0 vs v1 Fold 0.

Evaluates:
  1. Strict FP16 checkpoint & T4 FP16 autocast integrity check (`weights_only=True, strict=True, 0 NaN/Inf`).
  2. `clean223` (n=223, 0%-leak):
       - Standalone MRR@25 / R@1 (`v2` vs `v1`, overall + neg_np/na_k/pos_np)
       - Downstream C1 impact inside BOTH:
           (a) Strictly 0%-leak Fold-0 8-family C1 (`V10 + GLACIER F0 + FIORA v2 F0 + ICEBERG F0 + Spec2FP + UltraMS + ICX`)
           (b) Production 5-fold C1 (`5f GLACIER + 5f FIORA v2 + 5f ICEBERG + V10 [+ Spec2FP + UltraMS] + ICX`)
       - Downstream C2 Rank-1 Unlock Gate impact (when IsomerCross participates in voter / posterior)
  3. Full Fold-0 Forward Panel (`n=800`, strictly 0%-leak for v1 & v2: `neg_np=350`, `na_k=200`, `pos_np=250`).
  4. `val_enveda_np` (`n=241` w/ MS2, strictly 0%-leak):
       - Same-formula rerank panel (`vg_enveda_np`, n=241) broken down by `pos_only / neg_only / dual_mode` + mass bins + adduct groups
       - Full ±10 ppm candidate pool (`val_candidates.parquet`, 21,497 cands, official RDKit 2026.03.3 MRR@25)
  5. `val_fold0_np` (`n=1,000`, 90,242 ±10 ppm cands) & `val_fold0_timstof` (`n=500`, 70,319 ±10 ppm cands):
       - Official RDKit 2026.03.3 MRR@25 via `cv_eval.evaluate_reranker_scores(..., verify_with_rdkit=True)`
       - Reported on BOTH full benchmark AND strictly unseen 0%-leak subset (`fold_identity == 0 ∩ fold == 0`: n=188 / n=113)
       - Broken down by `pos_only / neg_only / dual_mode` and mass bins!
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
import polars as pl
import torch

ROOT = Path("/workspace/casmi26")
META_DIR = ROOT / "checkpoints" / "meta_ranker"
PKG_V5 = ROOT / "submit" / "models_pkg_v5"
OOF_CLEAN_P = META_DIR / "oof_clean_8fam_v10_fold0.parquet"
OOF_10WAY_P = META_DIR / "oof_panel_10way_fold0.parquet"
CACHE_F0 = ROOT / "checkpoints" / "glacier_posneg" / "fold0" / "data_cache_fold0.pkl"
V1_CKPT_P = PKG_V5 / "isomercross_pro_fold0_fp16.pt"
V2_CKPT_P = ROOT / "checkpoints" / "isomercross_pro_v2" / "fold0" / "isomercross_pro_v2_fold0_fp16.pt"
V1_PREDS_P = ROOT / "checkpoints" / "isomercross_pro" / "fold0" / "val_preds_isomercross_fold0.pkl"
V2_PREDS_P = ROOT / "checkpoints" / "isomercross_pro_v2" / "fold0" / "val_preds_isomercross_v2_fold0.pkl"
OUT_JSON = ROOT / "checkpoints" / "isomercross_pro_v2" / "fold0" / "head2head_benchmark.json"

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "models"))
sys.path.insert(0, str(PKG_V5))

import ace_infer
import cv_eval
import train_fiora_posneg as _fp1
import train_glacier_posneg as _tg1
import train_glacier_posneg_v2 as _tg2
import train_iceberg_posneg as _ti
import train_isomercross_pro as _icx
from calibrate_clean_8fam_v10 import eval_mrr_r1, evaluate_unlock_gate, make_group_folds, zscore_1d


def mass_bucket(m: float) -> str:
    if m < 300.0:
        return "<300"
    if m < 500.0:
        return "300-500"
    if m < 750.0:
        return "500-750"
    return ">750"


def _featurize_chunk_ace(smis: list[str]) -> list[tuple[str, dict[str, Any]]]:
    out = []
    for s in smis:
        out.append((s, ace_infer.icx_featurize_candidate(s)))
    return out


def parallel_featurize_ace(smis: list[str], n_workers: int = 24) -> dict[str, dict[str, Any]]:
    uniq = sorted(set(smis))
    chunk_sz = max(256, len(uniq) // max(1, n_workers * 4))
    chunks = [uniq[i : i + chunk_sz] for i in range(0, len(uniq), chunk_sz)]
    feat_map: dict[str, dict[str, Any]] = {}
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=n_workers) as pool:
        for part in pool.imap_unordered(_featurize_chunk_ace, chunks, chunksize=1):
            for s, f in part:
                feat_map[s] = f
    return feat_map


@torch.no_grad()
def score_benchmark_isomercross(
    ckpt_path: Path,
    spec_df: pd.DataFrame,
    cands_df: pl.DataFrame,
    feat_map: dict[str, dict[str, Any]],
    device: torch.device,
    amp_dtype: torch.dtype = torch.float16,
    cand_chunk_size: int = 128,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Score all molecules & candidates in a cv_eval benchmark using production ace_infer IsomerCrossPro."""
    t0 = time.time()
    cands_by_mol = cands_df.partition_by("molecule_id", as_dict=True, maintain_order=True)
    mids = [str(k[0]) for k in cands_by_mol.keys()]
    specs_by_mid, n_specs = ace_infer._icx_pack_test_df(spec_df, mids, apply_timstof_pos_efix=True)

    model = ace_infer.load_isomercross_checkpoint(str(ckpt_path), device)
    _CAND_KEYS = (
        "n_atoms", "atom_z", "atom_f", "bond", "spd",
        "n_cleave", "cleave_mass", "cleave_f", "cleave_ep", "fp",
    )

    scores_by_mol: dict[str, np.ndarray] = {}
    n_nonfinite = 0
    n_scored_mols = 0
    n_pairs = 0

    for (mid_raw,), mdf in cands_by_mol.items():
        mid = str(mid_raw)
        sp_list = specs_by_mid.get(mid)
        if not sp_list:
            continue
        smis = mdf["canon_smiles"].to_list()
        C = len(smis)
        if C == 0:
            continue
        cfs = [feat_map[s] for s in smis]
        ok = np.array([bool(f.get("valid", False)) for f in cfs], dtype=bool)
        first_mw = next((float(f["exact_mw"]) for f in cfs if f.get("valid", False)), None)
        sp_chunks = ace_infer._icx_make_spec_chunks(sp_list, exact_mw=first_mw)
        if not sp_chunks:
            continue

        # Encode spectrum chunks ONCE for this molecule
        sp_encoded = []
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            for sp in sp_chunks:
                sp_b = {k: torch.from_numpy(v).unsqueeze(0).to(device, non_blocking=True) for k, v in sp.items()}
                hs, sm, ps0, fpl = model.encode_spectra(sp_b)
                sp_encoded.append((hs, sm, ps0, fpl, sp_b))

        out_sc = np.full(C, -1e9, dtype=np.float64)
        for c0 in range(0, C, cand_chunk_size):
            sub_cf = cfs[c0 : c0 + cand_chunk_size]
            c_sz = len(sub_cf)
            cand_b = {
                k: (
                    torch.from_numpy(np.stack([c[k] for c in sub_cf], axis=0)).to(device, non_blocking=True)
                    if isinstance(sub_cf[0][k], np.ndarray)
                    else torch.tensor([c[k] for c in sub_cf], dtype=torch.long, device=device)
                )
                for k in _CAND_KEYS
            }
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                hc, cm, am, clm = model.encode_candidates(cand_b)
                acc = torch.zeros(c_sz, dtype=torch.float32, device=device)
                for hs, sm, ps0, fpl, sp_b in sp_encoded:
                    lg, _, _ = model.score_encoded(
                        hs, sm, ps0, fpl, sp_b,
                        hc, cm, am, clm, cand_b["cleave_mass"], cand_b["fp"],
                        repeat_c=c_sz,
                    )
                    acc += lg.float()
            arr = (acc / float(len(sp_encoded))).cpu().numpy().astype(np.float64)
            bad_m = ~np.isfinite(arr)
            n_nonfinite += int(bad_m.sum())
            arr = np.where(bad_m, -1e9, arr)
            out_sc[c0 : c0 + c_sz] = arr

        out_sc = np.where(ok, out_sc, -1e9)
        scores_by_mol[mid] = out_sc
        n_scored_mols += 1
        n_pairs += C

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    meta = {
        "n_scored_mols": n_scored_mols,
        "n_specs": n_specs,
        "n_pairs": n_pairs,
        "n_nonfinite": n_nonfinite,
        "amp_dtype": str(amp_dtype),
        "seconds": round(time.time() - t0, 2),
    }
    return scores_by_mol, meta


def eval_cv_subset_details(
    val_name: str,
    scores_by_mol: dict[str, np.ndarray],
    unseen_mids: set[str] | None = None,
    canon_cache: dict | None = None,
) -> dict[str, Any]:
    """Run official RDKit 2026.03.3 evaluation + mass-bin breakdown + optional strictly-unseen subset."""
    res = cv_eval.evaluate_reranker_scores(
        val_name, scores_by_mol, max_rank=25, verify_with_rdkit=True,
        return_per_molecule=True, canon_cache=canon_cache,
    )
    gt = cv_eval.load_val_gt(val_name).to_pandas()
    gt_info = {
        str(r.molecule_id): (str(r.mode_group), mass_bucket(float(r.exact_mass)))
        for r in gt.itertuples(index=False)
    }
    per_mol = res["per_molecule"]  # {mid: {"rank": int|None, "rr": float, ...}}

    def _agg(mid_list: list[str]) -> dict[str, Any]:
        rrs, h1, h5, h25 = [], [], [], []
        by_mode = collections.defaultdict(lambda: [[], []])
        by_mass = collections.defaultdict(lambda: [[], []])
        for m in mid_list:
            info = per_mol.get(m)
            if info is None:
                continue
            rr = float(info["rr"])
            rk = info["hit_rank"]
            rrs.append(rr)
            h1.append(1.0 if rk == 1 else 0.0)
            h5.append(1.0 if (rk is not None and rk <= 5) else 0.0)
            h25.append(1.0 if (rk is not None and rk <= 25) else 0.0)
            mg, mb = gt_info[m]
            by_mode[mg][0].append(rr); by_mode[mg][1].append(1.0 if rk == 1 else 0.0)
            by_mass[mb][0].append(rr); by_mass[mb][1].append(1.0 if rk == 1 else 0.0)
        return {
            "n": len(rrs),
            "mrr25": round(float(np.mean(rrs)) if rrs else 0.0, 5),
            "hit1": round(float(np.mean(h1)) if h1 else 0.0, 5),
            "hit5": round(float(np.mean(h5)) if h5 else 0.0, 5),
            "hit25": round(float(np.mean(h25)) if h25 else 0.0, 5),
            "by_mode": {k: {"n": len(v[0]), "mrr25": round(float(np.mean(v[0])), 5), "hit1": round(float(np.mean(v[1])), 5)} for k, v in sorted(by_mode.items())},
            "by_mass": {k: {"n": len(v[0]), "mrr25": round(float(np.mean(v[0])), 5), "hit1": round(float(np.mean(v[1])), 5)} for k, v in sorted(by_mass.items())},
        }

    all_mids = [str(m) for m in gt["molecule_id"].tolist()]
    scored_mids = [m for m in all_mids if m in scores_by_mol]
    out: dict[str, Any] = {
        "official_all": {
            "n": int(res.get("n_total", len(all_mids))),
            "n_scored": int(res["n_scored"]),
            "mrr25": round(float(res["mrr_at_25"]), 5),
            "hit1": round(float(res["hit_at_1"]), 5),
            "hit5": round(float(res["hit_at_5"]), 5),
            "hit25": round(float(res["hit_at_25"]), 5),
        },
        "scored_with_ms2": _agg(scored_mids),
    }
    if unseen_mids is not None:
        unseen_scored = [m for m in scored_mids if m in unseen_mids]
        out["strictly_unseen_0leak"] = _agg(unseen_scored)
    return out


@torch.no_grad()
def compute_5f_forward_scores_on_clean464(
    dc: dict[str, Any],
    df_clean: pd.DataFrame,
    device: torch.device,
) -> dict[str, np.ndarray]:
    """Compute exact 100%-aligned 5-fold GLACIER, 5-fold FIORA v2, and 5-fold ICEBERG scores on the 464 clean queries."""
    print("\n=== COMPUTING ALIGNED 5-FOLD (GLACIER + FIORA v2 + ICEBERG) ON clean223 + val_enveda_np (n=464) ===", flush=True)
    t0 = time.time()
    wanted_by_panel: dict[str, set[str]] = collections.defaultdict(set)
    for r in df_clean[["panel", "molecule_id"]].drop_duplicates().itertuples(index=False):
        wanted_by_panel[str(r.panel)].add(str(r.molecule_id))

    dc_map = {"neg_np": dc["vg_neg"], "na_k": dc["vg_na"], "pos_np": dc["vg_pos"], "val_enveda_np": dc["vg_enveda_np"]}
    sub_groups: dict[str, list[Any]] = {}
    for pname, groups in dc_map.items():
        wset = wanted_by_panel[pname]
        sub_groups[pname] = [g for g in groups if str(g[0]) in wset]
    group_list = [sub_groups["neg_np"], sub_groups["na_k"], sub_groups["pos_np"], sub_groups["val_enveda_np"]]
    print(
        f"  Filtered groups: neg={len(sub_groups['neg_np'])}, na={len(sub_groups['na_k'])}, "
        f"pos={len(sub_groups['pos_np'])}, enp={len(sub_groups['val_enveda_np'])}",
        flush=True,
    )

    # --- 1. 5-fold FIORA v2 ---
    t_f0 = time.time()
    ice_runner = _ti.setup_iceberg_env()
    fiora_jobs = _fp1.collect_sorted_val_jobs(group_list)
    fiora_5f_acc: dict[tuple[str, str, str], list[float]] = collections.defaultdict(list)
    for k in range(5):
        ck_p = PKG_V5 / f"fiora_posneg_fold{k}_fp16.pt"
        ck = torch.load(str(ck_p), map_location="cpu", weights_only=True)
        model = _fp1.FioraPosNegModel(**ck["config"]).to(device)
        model.load_state_dict({kk: (vv.float().to(device) if vv.is_floating_point() else vv.to(device)) for kk, vv in ck["state_dict"].items()}, strict=True)
        model.eval()
        spec_cache = _fp1.predict_val_jobs_ddp(model, fiora_jobs, device, rank=0, world_size=1)
        prep_cache: dict[tuple[str, str, str, float], tuple[np.ndarray, np.ndarray]] = {}
        for pname, groups in sub_groups.items():
            _, p_sc = _fp1.score_panel_all_modes(ice_runner, groups, spec_cache, prep_cache, mode_map=None)
            for gid, _, _, cands in groups:
                arr = p_sc["hybrid"].get(gid)
                if arr is not None:
                    for ci, (_, csmi) in enumerate(cands):
                        fiora_5f_acc[(pname, str(gid), str(csmi))].append(float(arr[ci]))
        del model
        torch.cuda.empty_cache()
    print(f"  [5f FIORA v2] done in {time.time() - t_f0:.1f}s ({len(fiora_jobs):,} jobs)", flush=True)

    # --- 2. 5-fold GLACIER ---
    t_g0 = time.time()
    for mod_k in [k for k in list(sys.modules) if k == "ms_pred" or k.startswith("ms_pred.")]:
        del sys.modules[mod_k]
    gl_runner = _tg1.setup_glacier_env()
    gl_jobs = _tg1.collect_sorted_val_jobs(group_list)
    gl_ck0 = torch.load(str(PKG_V5 / "glacier_posneg_fold0.pt"), map_location="cpu", weights_only=True)
    base_hp = {k: v for k, v in dict(gl_ck0["hyper_parameters"]).items() if not str(k).startswith("_")}
    eval_fz = _tg1.WorkerFeaturizer(
        pe_embed_k=base_hp["pe_embed_k"],
        embed_elem_group=base_hp["embed_elem_group"],
        multi_hop_max_dist=base_hp["multi_hop_max_dist"],
        cache_cap=6000,
    )
    gl_5f_acc: dict[tuple[str, str, str], list[float]] = collections.defaultdict(list)
    sub_dc = {
        "vg_neg": sub_groups["neg_np"],
        "vg_na": sub_groups["na_k"],
        "vg_pos": sub_groups["pos_np"],
        "vg_enveda_np": sub_groups["val_enveda_np"],
        "vg_enveda_modes": dc["vg_enveda_modes"],
    }
    for k in range(5):
        ck_p = PKG_V5 / f"glacier_posneg_fold{k}.pt"
        model = gl_runner.load_model(_tg1.GLACIER_PKG, device, gl_runner.Log(quiet=True), ckpt=str(ck_p))
        _, p_scores = _tg2.evaluate_all_ddp_with_scores(model, gl_runner, sub_dc, device, rank=0, world_size=1, val_jobs_sorted=gl_jobs, eval_fz=eval_fz)
        for pname, groups in sub_groups.items():
            for gid, _, _, cands in groups:
                arr = p_scores[pname].get(str(gid))
                if arr is not None:
                    for ci, (_, csmi) in enumerate(cands):
                        gl_5f_acc[(pname, str(gid), str(csmi))].append(float(arr[ci]))
        del model
        torch.cuda.empty_cache()
    print(f"  [5f GLACIER] done in {time.time() - t_g0:.1f}s ({len(gl_jobs):,} jobs)", flush=True)

    # --- 3. 5-fold ICEBERG ---
    t_i0 = time.time()
    for mod_k in [k for k in list(sys.modules) if k == "ms_pred" or k.startswith("ms_pred.")]:
        del sys.modules[mod_k]
    ice_runner = _ti.setup_iceberg_env()
    from ms_pred.iceberg import gen_model as gm_mod, inten_model as im_mod
    c_gen = torch.load(str(Path(_ti.ICEBERG_PKG) / "ckpt" / "gen.pt"), map_location="cpu", weights_only=True)
    gen_hp = c_gen["hyper_parameters"]
    m_gen = gm_mod.FragGNN(**gen_hp)
    m_gen.load_state_dict(c_gen["state_dict"], strict=True)
    m_gen = m_gen.to(device).eval()

    root_fz = _ti.RootGraphFeaturizer(
        add_hs=bool(gen_hp.get("add_hs", True)),
        embed_elem_group=bool(gen_hp.get("embed_elem_group", True)),
        pe_embed_k=int(gen_hp.get("pe_embed_k", 14)),
        cache_cap=6000,
    )
    dag_chunks = _ti.build_val_dag_cache(m_gen, gl_jobs, root_fz, device, max_nodes=100, eval_bs=48)
    del m_gen
    torch.cuda.empty_cache()

    ice_5f_acc: dict[tuple[str, str, str], list[float]] = collections.defaultdict(list)
    for k in range(5):
        ck_p = PKG_V5 / f"iceberg_inten_posneg_fold{k}.pt"
        c_int = torch.load(str(ck_p), map_location="cpu", weights_only=True)
        m_int = im_mod.IntenGNN(**c_int["hyper_parameters"])
        m_int.load_state_dict(c_int["state_dict"], strict=True)
        m_int = m_int.to(device).eval()
        pred_cache: dict[tuple[str, str, str, float], tuple[np.ndarray, np.ndarray]] = {}
        for keys, cpu_inp in dag_chunks:
            inp = _ti._move_inten_inputs(cpu_inp, device)
            out = m_int.forward(
                graphs=inp["graphs"], root_repr=inp["root_repr"], ind_maps=inp["ind_maps"],
                num_frags=inp["num_frags"], broken=inp["broken"], collision_engs=inp["collision_engs"],
                precursor_mzs=inp["precursor_mzs"], adducts=inp["adducts"],
                instruments=inp["instruments"] if m_int.embed_instrument else None,
                max_add_hs=inp["max_add_hs"], max_remove_hs=inp["max_remove_hs"],
                masses=inp["masses"], root_forms=inp["root_forms"], frag_forms=inp["frag_forms"],
            )
            out_specs = out["output"][:, :, 0, :]
            masses = inp["masses"] if m_int.include_unshifted_mz else inp["masses"][:, :, :1, :].contiguous()
            num_frags = inp["num_frags"]
            for idx_i, key in enumerate(keys):
                nf = int(num_frags[idx_i].item())
                om = masses[idx_i, :nf].reshape(-1)
                oi = out_specs[idx_i, :nf].reshape(-1)
                sp_np = torch.stack((om, oi), dim=1).float().cpu().numpy()
                mz_p, it_p = ice_runner.post(sp_np)
                if len(mz_p) > 0:
                    pred_cache[key] = ice_runner.prep_query(
                        mz_p.astype(np.float64), it_p.astype(np.float64),
                        ice_runner.FLOOR, ice_runner.TOPK, ice_runner.POWER, ice_runner.ENTW,
                    )
        for pname, groups in sub_groups.items():
            for gid, _, recs, cands in groups:
                q_preps = []
                for rec in recs:
                    _, _, _, _, ad, ce, instr, _, peaks, _ = rec
                    qm, qp = ice_runner.prep_query(
                        peaks[:, 0].astype(np.float64), peaks[:, 1].astype(np.float64),
                        ice_runner.FLOOR, ice_runner.TOPK, ice_runner.POWER, ice_runner.ENTW,
                    )
                    if len(qm) > 0:
                        q_preps.append((ad, instr, ce, qm, qp))
                for _, csmi in cands:
                    ss = []
                    for ad, instr, ce, qm, qp in q_preps:
                        pr = pred_cache.get((csmi, ad, instr, ce))
                        if pr is not None:
                            ss.append(float(ice_runner.entropy_sim(qm, qp, pr[0], pr[1], ice_runner.TOL, ice_runner.PPM)))
                    ice_5f_acc[(pname, str(gid), str(csmi))].append(float(np.mean(ss)) if ss else -1.0)
        del m_int
        torch.cuda.empty_cache()
    print(f"  [5f ICEBERG] done in {time.time() - t_i0:.1f}s (total 5f forward: {time.time() - t0:.1f}s)", flush=True)

    def _to_col(acc: dict[tuple[str, str, str], list[float]]) -> np.ndarray:
        vals = []
        for r in df_clean.itertuples(index=False):
            vs = acc.get((str(r.panel), str(r.molecule_id), str(r.canon_smiles)))
            vals.append(float(np.mean(vs)) if vs else np.nan)
        return np.asarray(vals, dtype=np.float64)

    return {
        "glacier_5f": _to_col(gl_5f_acc),
        "fiora_v2_5f": _to_col(fiora_5f_acc),
        "iceberg_5f": _to_col(ice_5f_acc),
    }


def main():
    t_all = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # 1. Load data_cache_fold0 + verify v2 FP16 checkpoint & T4 FP16 autocast
    gc.disable()
    with open(CACHE_F0, "rb") as f:
        dc = pickle.load(f)
    gc.enable()

    import train_isomercross_pro_v2 as _icx2
    verif = _icx2.verify_ckpt_and_t4_fp16(V2_CKPT_P, dc, device)
    print(f"[verify] {V2_CKPT_P.name}: {json.dumps(verif)}", flush=True)

    # 2. Load v1 and v2 Fold-0 panel predictions and map onto oof_clean_8fam_v10_fold0.parquet
    with open(V1_PREDS_P, "rb") as f:
        v1_p = pickle.load(f)
    with open(V2_PREDS_P, "rb") as f:
        v2_p = pickle.load(f)

    dc_map = {"neg_np": dc["vg_neg"], "na_k": dc["vg_na"], "pos_np": dc["vg_pos"], "val_enveda_np": dc["vg_enveda_np"]}
    v1_lookup: dict[tuple[str, str, str], float] = {}
    v2_lookup: dict[tuple[str, str, str], float] = {}
    for pname, groups in dc_map.items():
        for gid, _, _, cands in groups:
            a1 = v1_p[pname].get(gid)
            a2 = v2_p[pname].get(gid)
            for ci, (_, csmi) in enumerate(cands):
                if a1 is not None:
                    v1_lookup[(pname, str(gid), str(csmi))] = float(a1[ci])
                if a2 is not None:
                    v2_lookup[(pname, str(gid), str(csmi))] = float(a2[ci])

    df = pd.read_parquet(OOF_CLEAN_P).copy()
    v1_chk = np.array([v1_lookup.get((str(r.panel), str(r.molecule_id), str(r.canon_smiles)), np.nan) for r in df.itertuples(index=False)], dtype=np.float64)
    v2_arr = np.array([v2_lookup.get((str(r.panel), str(r.molecule_id), str(r.canon_smiles)), np.nan) for r in df.itertuples(index=False)], dtype=np.float64)
    max_diff_v1 = float(np.nanmax(np.abs(v1_chk - df["isomercross_pro"].to_numpy(dtype=np.float64))))
    assert int(np.isnan(v2_arr).sum()) == 0, "NaNs mapping v2 onto oof_clean!"
    print(f"[parity] v1_lookup vs parquet isomercross_pro max_abs_diff={max_diff_v1:.2e} | v2 NaN=0", flush=True)
    df["isomercross_v2"] = v2_arr.astype(np.float32)

    # 3. Compute aligned 5f GLACIER + 5f FIORA v2 + 5f ICEBERG on the 464 clean queries (cached!)
    f5_cache_p = ROOT / "checkpoints" / "isomercross_pro_v2" / "fold0" / "5f_forward_clean464_cache.pkl"
    if f5_cache_p.exists():
        with open(f5_cache_p, "rb") as f:
            f5_cols = pickle.load(f)
        print(f"[cache] Loaded cached 5f forward scores from {f5_cache_p}", flush=True)
    else:
        f5_cols = compute_5f_forward_scores_on_clean464(dc, df, device)
        with open(f5_cache_p, "wb") as f:
            pickle.dump(f5_cols, f, protocol=pickle.HIGHEST_PROTOCOL)
    for col, arr in f5_cols.items():
        assert int(np.isnan(arr).sum()) == 0, f"NaNs in {col}"
        df[col] = arr.astype(np.float32)

    # 4. Standalone H2H on clean223 (n=223) and val_enveda_np (n=241)
    models_h2h = [
        ("isomercross_v2", "IsomerCross-Pro v2 (F0)"),
        ("isomercross_pro", "IsomerCross-Pro v1 (F0)"),
        ("glacier_posneg", "GLACIER-PosNeg (F0)"),
        ("fiora_v2_hyb", "FIORA-PosNeg v2 (F0)"),
        ("iceberg_posneg", "ICEBERG-PosNeg (F0)"),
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

    h2h_clean: dict[str, dict[str, Any]] = {}
    print("\n=== STANDALONE H2H: IsomerCross-Pro v2 (F0) vs v1 (F0) on clean223 & val_enveda_np (n=241) ===")
    for sname, sqs in slices.items():
        h2h_clean[sname] = {}
        for col, _ in models_h2h:
            h2h_clean[sname][col] = eval_mrr_r1(raw_mats[col], is_true, sqs)
        r1 = h2h_clean[sname]["isomercross_pro"]
        r2 = h2h_clean[sname]["isomercross_v2"]
        print(
            f"  {sname:18s} (n={len(sqs):3d}) | v1={r1['mrr']:.5f} (r1={r1['r1']:.4f}) -> "
            f"v2={r2['mrr']:.5f} (r1={r2['r1']:.4f}) | dMRR={r2['mrr']-r1['mrr']:+.5f} dR1={r2['r1']-r1['r1']:+.4f}"
        )

    # 5. Full Fold-0 forward panel (n=800, 0%-leak)
    df10 = pd.read_parquet(OOF_10WAY_P)
    df10_800 = df10[df10["panel"] != "val_enveda_np"].copy()
    df10_800["qid"] = df10_800["panel"].astype(str) + "||" + df10_800["molecule_id"].astype(str)
    df10_800["icx_v2"] = [v2_lookup.get((str(r.panel), str(r.molecule_id), str(r.canon_smiles)), np.nan) for r in df10_800.itertuples(index=False)]
    full800: dict[str, Any] = {}
    for pname in ("neg_np", "na_k", "pos_np"):
        sub = df10_800[df10_800["panel"] == pname]
        m1, m2, tr = {}, {}, {}
        for q, g in sub.groupby("qid", sort=False):
            qs = str(q)
            tr[qs] = g["is_true"].to_numpy(dtype=bool)
            m1[qs] = g["isomercross_raw"].to_numpy(dtype=np.float64)
            m2[qs] = g["icx_v2"].to_numpy(dtype=np.float64)
        ql = list(tr.keys())
        full800[pname] = {"v1": eval_mrr_r1(m1, tr, ql), "v2": eval_mrr_r1(m2, tr, ql)}
    c1_800 = 0.55 * full800["neg_np"]["v1"]["mrr"] + 0.25 * full800["na_k"]["v1"]["mrr"] + 0.20 * full800["pos_np"]["v1"]["mrr"]
    c2_800 = 0.55 * full800["neg_np"]["v2"]["mrr"] + 0.25 * full800["na_k"]["v2"]["mrr"] + 0.20 * full800["pos_np"]["v2"]["mrr"]
    full800["comp_mrr"] = {"v1": round(c1_800, 5), "v2": round(c2_800, 5), "delta": round(c2_800 - c1_800, 5)}
    print(
        f"\n=== FULL FOLD-0 FORWARD PANEL (n=800, strictly 0%-leak) ===\n"
        f"  v1: comp={c1_800:.5f} | neg={full800['neg_np']['v1']['mrr']:.5f} | na={full800['na_k']['v1']['mrr']:.5f} | pos={full800['pos_np']['v1']['mrr']:.5f}\n"
        f"  v2: comp={c2_800:.5f} | neg={full800['neg_np']['v2']['mrr']:.5f} | na={full800['na_k']['v2']['mrr']:.5f} | pos={full800['pos_np']['v2']['mrr']:.5f}\n"
        f"  Delta (v2 - v1): comp={c2_800-c1_800:+.5f} | neg={full800['neg_np']['v2']['mrr']-full800['neg_np']['v1']['mrr']:+.5f} | "
        f"na={full800['na_k']['v2']['mrr']-full800['na_k']['v1']['mrr']:+.5f} | pos={full800['pos_np']['v2']['mrr']-full800['pos_np']['v1']['mrr']:+.5f}"
    )

    # 6. Downstream C1 Impact: BOTH Fold-0 0%-leak C1 AND 5f (GLACIER+FIORA v2+ICEBERG) + V10 C1!
    all_z_cols = [
        "jnliang_v10", "jnliang_v10_cv",
        "glacier_posneg", "fiora_v2_hyb", "iceberg_posneg",
        "glacier_5f", "fiora_v2_5f", "iceberg_5f",
        "isomercross_pro", "isomercross_v2",
        "spec2fp_10226_fused", "ultrams_10226_fused",
    ]
    zm: dict[str, dict[str, np.ndarray]] = {c: {} for c in all_z_cols}
    for qid, g in df.groupby("qid", sort=False):
        q = str(qid)
        for c in all_z_cols:
            zm[c][q] = zscore_1d(g[c].to_numpy(dtype=np.float64))

    def _eval_c1_suite(
        tag: str,
        gl_c: str,
        fi_c: str,
        ic_c: str,
        include_invfp: bool = True,
        xc_override: float | None = None,
    ) -> dict[str, Any]:
        # Mode-specific Ace v6 C1 weights
        if include_invfp:
            base_w = {
                "pos_only":  {"v10": 0.26, "gl": 0.16, "fi": 0.20, "ic": 0.17, "xc": 0.04, "s2f": 0.05, "ums": 0.12},
                "neg_only":  {"v10": 0.34, "gl": 0.34, "fi": 0.21, "ic": 0.00, "xc": 0.00, "s2f": 0.09, "ums": 0.02},
                "dual_mode": {"v10": 0.24, "gl": 0.28, "fi": 0.24, "ic": 0.06, "xc": 0.04, "s2f": 0.10, "ums": 0.04},
            }
        else:
            # Pure 5-family forward+V10 C1: (V10 + GLACIER + FIORA v2 + ICEBERG + IsomerCross)
            base_w = {
                "pos_only":  {"v10": 0.30, "gl": 0.20, "fi": 0.24, "ic": 0.18, "xc": 0.08, "s2f": 0.00, "ums": 0.00},
                "neg_only":  {"v10": 0.36, "gl": 0.34, "fi": 0.22, "ic": 0.00, "xc": 0.08, "s2f": 0.00, "ums": 0.00},
                "dual_mode": {"v10": 0.28, "gl": 0.30, "fi": 0.26, "ic": 0.08, "xc": 0.08, "s2f": 0.00, "ums": 0.00},
            }

        sc_noxc, sc_v1, sc_v2 = {}, {}, {}
        for m in ("pos_only", "neg_only", "dual_mode"):
            w = dict(base_w[m])
            if xc_override is not None:
                # Reallocate weight proportionally from other families to give IsomerCross exact xc_override
                other_sum = sum(v for k, v in w.items() if k != "xc")
                scale = (1.0 - xc_override) / max(other_sum, 1e-9)
                w = {k: (xc_override if k == "xc" else v * scale) for k, v in w.items()}
            w0 = dict(w)
            w0["xc"] = 0.0
            qs = qm.loc[qm["mode_group"] == m, "qid"].tolist()
            for q in qs:
                common = (
                    w["v10"] * zm["jnliang_v10"][q]
                    + w["gl"] * zm[gl_c][q]
                    + w["fi"] * zm[fi_c][q]
                    + w["ic"] * zm[ic_c][q]
                    + w["s2f"] * zm["spec2fp_10226_fused"][q]
                    + w["ums"] * zm["ultrams_10226_fused"][q]
                )
                sc_noxc[q] = common
                sc_v1[q] = common + w["xc"] * zm["isomercross_pro"][q]
                sc_v2[q] = common + w["xc"] * zm["isomercross_v2"][q]

        res = {}
        for sn, sq in [
            ("clean223", c223_all),
            ("val_enveda_np", enp_all),
            ("ALL464", qm["qid"].tolist()),
            ("pos_only", qm.loc[qm["mode_group"] == "pos_only", "qid"].tolist()),
            ("neg_only", qm.loc[qm["mode_group"] == "neg_only", "qid"].tolist()),
            ("dual_mode", qm.loc[qm["mode_group"] == "dual_mode", "qid"].tolist()),
        ]:
            r0 = eval_mrr_r1(sc_noxc, is_true, sq)
            r1 = eval_mrr_r1(sc_v1, is_true, sq)
            r2 = eval_mrr_r1(sc_v2, is_true, sq)
            res[sn] = {
                "no_xc": r0, "with_v1": r1, "with_v2": r2,
                "delta_v2_vs_v1": round(r2["mrr"] - r1["mrr"], 5),
                "delta_v2_vs_noxc": round(r2["mrr"] - r0["mrr"], 5),
            }
        print(
            f"  [{tag:30s}] clean223: no_xc={res['clean223']['no_xc']['mrr']:.5f} | "
            f"v1={res['clean223']['with_v1']['mrr']:.5f} -> v2={res['clean223']['with_v2']['mrr']:.5f} "
            f"(d={res['clean223']['delta_v2_vs_v1']:+.5f}) || "
            f"ENP241: v1={res['val_enveda_np']['with_v1']['mrr']:.5f} -> v2={res['val_enveda_np']['with_v2']['mrr']:.5f} "
            f"(d={res['val_enveda_np']['delta_v2_vs_v1']:+.5f})",
            flush=True,
        )
        return res

    print("\n=== DOWNSTREAM C1 ENSEMBLE IMPACT (IsomerCross v1 -> v2 DROP-IN REPLACEMENT) ===")
    c1_results = {
        "f0_8fam_prod_w": _eval_c1_suite("F0 8-fam C1 (prod w, xc=.04/0/.04)", "glacier_posneg", "fiora_v2_hyb", "iceberg_posneg", True, None),
        "f0_8fam_xc08": _eval_c1_suite("F0 8-fam C1 (xc=0.08 all modes)", "glacier_posneg", "fiora_v2_hyb", "iceberg_posneg", True, 0.08),
        "f0_5fam_fwd_v10_xc08": _eval_c1_suite("F0 5-fam (GL+FI2+IC+V10+ICX.08)", "glacier_posneg", "fiora_v2_hyb", "iceberg_posneg", False, 0.08),
        "f5_5fam_fwd_v10_xc08": _eval_c1_suite("5f (5fGL+5fFI2+5fIC+V10+ICX.08)", "glacier_5f", "fiora_v2_5f", "iceberg_5f", False, 0.08),
        "f5_5fam_fwd_v10_xc05": _eval_c1_suite("5f (5fGL+5fFI2+5fIC+V10+ICX.05)", "glacier_5f", "fiora_v2_5f", "iceberg_5f", False, 0.05),
        "f5_8fam_prod_w": _eval_c1_suite("5f 8-fam C1 (prod w, xc=.04/0/.04)", "glacier_5f", "fiora_v2_5f", "iceberg_5f", True, None),
        "f5_8fam_xc08": _eval_c1_suite("5f 8-fam C1 (xc=0.08 all modes)", "glacier_5f", "fiora_v2_5f", "iceberg_5f", True, 0.08),
    }

    # 7. Downstream C2 Rank-1 Unlock Gate (with IsomerCross as voter in 6-family agreement + posterior)
    fold_of_q = make_group_folds(qm, 5, 42)
    c2_gate: dict[str, Any] = {}
    print("\n=== DOWNSTREAM C2 RANK-1 UNLOCK GATE (IsomerCross v1 vs v2 as 6th voter) ===")
    for tag, xc_col in [("with_ICX_v1", "isomercross_pro"), ("with_ICX_v2", "isomercross_v2")]:
        pw = {"glacier_posneg": 0.26, "fiora_v2_hyb": 0.23, "jnliang_v10": 0.27, "spec2fp_10226_fused": 0.12, "ultrams_10226_fused": 0.06, xc_col: 0.06}
        ag = ["glacier_posneg", "fiora_v2_hyb", "iceberg_posneg", "spec2fp_10226_fused", "ultrams_10226_fused", xc_col]
        fw = ["glacier_posneg", "fiora_v2_hyb"]
        c2_gate[tag] = {}
        for k, tp, tf in [(4, 0.30, 0.75), (5, 0.30, 0.75)]:
            kt = f"K{k}_of_6_tp{tp}_tf{tf}"
            c2_gate[tag][kt] = {
                "all464": evaluate_unlock_gate(zm, is_true, qm["qid"].tolist(), fold_of_q, "jnliang_v10", pw, 0.50, tp, tf, k, ag, fw),
                "clean223": evaluate_unlock_gate(zm, is_true, c223_all, fold_of_q, "jnliang_v10", pw, 0.50, tp, tf, k, ag, fw),
                "val_enveda_np": evaluate_unlock_gate(zm, is_true, enp_all, fold_of_q, "jnliang_v10", pw, 0.50, tp, tf, k, ag, fw),
            }
            a = c2_gate[tag][kt]["all464"]
            c = c2_gate[tag][kt]["clean223"]
            print(
                f"  [{tag:12s} {kt}] ALL464: {a['wins']}W/{a['losses']}L/{a['neutrals']}N WR={a['win_rate']:.3f} dMRR={a['net_delta_mrr']:+.5f} wF={a['worst_fold_delta']:+.5f} | "
                f"c223: {c['wins']}W/{c['losses']}L dMRR={c['net_delta_mrr']:+.5f}"
            )

    # 8. FULL ±10 PPM BENCHMARKS: val_enveda_np (250/241), val_fold0_np (1,000), val_fold0_timstof (500)
    print("\n=== FULL ±10 PPM BENCHMARKS (Official RDKit 2026.03.3 MRR@25, T4 FP16 autocast!) ===", flush=True)
    core_iks = {str(r[0])[:14] for r in dc["train_records"]}
    tmc = pd.read_parquet(ROOT / "data/train_meta_canon.parquet", columns=["inchikey14", "canon_ik14"]).drop_duplicates()
    core_canon_iks = core_iks | set(tmc.loc[tmc["inchikey14"].astype(str).str[:14].isin(core_iks), "canon_ik14"].astype(str).str[:14])

    vc_all = pl.read_parquet(ROOT / "data/cv_benchmark/val_candidates.parquet")
    all_bench_smis = vc_all["canon_smiles"].unique().to_list()
    t_pf = time.time()
    feat_map = parallel_featurize_ace(all_bench_smis, n_workers=24)
    print(f"  Featurized {len(feat_map):,} unique ±10 ppm candidates in {time.time() - t_pf:.1f}s", flush=True)

    cv_bench_results: dict[str, Any] = {}
    canon_cache: dict[str, tuple[str | None, str | None]] = {}

    for bname in ("val_enveda_np", "val_fold0_np", "val_fold0_timstof"):
        spec_df = pd.read_parquet(ROOT / "data/cv_benchmark" / f"{bname}.parquet")
        gt_df = pd.read_parquet(ROOT / "data/cv_benchmark" / f"{bname}_gt.parquet")
        cands_df = vc_all.filter(pl.col("val_name") == bname)

        unseen_mids: set[str] | None = None
        if bname in ("val_fold0_np", "val_fold0_timstof"):
            unseen_mids = {
                str(r.molecule_id)
                for r in gt_df.itertuples(index=False)
                if str(r.canon_ik14)[:14] not in core_canon_iks
            }

        sc_v1, meta_v1 = score_benchmark_isomercross(V1_CKPT_P, spec_df, cands_df, feat_map, device, amp_dtype=torch.float16)
        sc_v2, meta_v2 = score_benchmark_isomercross(V2_CKPT_P, spec_df, cands_df, feat_map, device, amp_dtype=torch.float16)
        assert meta_v2["n_nonfinite"] == 0, f"Non-finite FP16 scores on {bname}!"

        ev_v1 = eval_cv_subset_details(bname, sc_v1, unseen_mids=unseen_mids, canon_cache=canon_cache)
        ev_v2 = eval_cv_subset_details(bname, sc_v2, unseen_mids=unseen_mids, canon_cache=canon_cache)
        cv_bench_results[bname] = {
            "v1": ev_v1, "v2": ev_v2,
            "delta_official_mrr25": round(ev_v2["official_all"]["mrr25"] - ev_v1["official_all"]["mrr25"], 5),
            "delta_scored_mrr25": round(ev_v2["scored_with_ms2"]["mrr25"] - ev_v1["scored_with_ms2"]["mrr25"], 5),
            "delta_unseen_mrr25": (
                round(ev_v2["strictly_unseen_0leak"]["mrr25"] - ev_v1["strictly_unseen_0leak"]["mrr25"], 5)
                if unseen_mids is not None else None
            ),
            "meta_v1": meta_v1, "meta_v2": meta_v2,
        }
        s1, s2 = ev_v1["scored_with_ms2"], ev_v2["scored_with_ms2"]
        line = (
            f"  {bname:18s} (n_scored={s2['n']:4d}/{ev_v2['official_all']['n']:4d}) | "
            f"v1={s1['mrr25']:.5f} (H1={s1['hit1']:.4f}, H5={s1['hit5']:.4f}) -> "
            f"v2={s2['mrr25']:.5f} (H1={s2['hit1']:.4f}, H5={s2['hit5']:.4f}) | "
            f"dMRR={s2['mrr25']-s1['mrr25']:+.5f}"
        )
        if unseen_mids is not None:
            u1, u2 = ev_v1["strictly_unseen_0leak"], ev_v2["strictly_unseen_0leak"]
            line += f" || 0%-leak unseen (n={u2['n']}): v1={u1['mrr25']:.5f} -> v2={u2['mrr25']:.5f} (d={u2['mrr25']-u1['mrr25']:+.5f})"
        print(line, flush=True)

    out = {
        "v1_checkpoint": str(V1_CKPT_P),
        "v2_checkpoint": str(V2_CKPT_P),
        "verification": verif,
        "head2head_clean223_and_enp241": h2h_clean,
        "full800_forward_fold0": full800,
        "downstream_c1_ensemble": c1_results,
        "downstream_c2_unlock_gate": c2_gate,
        "cv_benchmarks_full_10ppm_fp16": cv_bench_results,
        "total_bench_s": round(time.time() - t_all, 1),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {OUT_JSON} in {out['total_bench_s']}s", flush=True)


if __name__ == "__main__":
    main()
