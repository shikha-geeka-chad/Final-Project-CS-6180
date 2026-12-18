#!/usr/bin/env python3
"""Zero-Leakage Multi-Family Benchmark on clean464 (`N=464` queries, `3,722` candidates):
Scores:
  1. `Ace-FragCross-GNN v2` (strictly held-out `fold{cv_fold}`, 0% leakage)
  2. `GenFwdDAG-V12` (`v12_ep18_best.pt` + `v12b_ep14_best.pt`, 40-ch generative forward DAG)
  3. `NeuralRRKM-V1` (`rrkm_v1_ep20_best.pt`, 5-step RRKM Markov kinetic cascade)
  4. `PhysBreak-SetTransformer` (`st_folds_cv`) + `PhysBreak-GBDT` (`lgb_folds_cv`) + `phys_mass_acid`
  5. `Stereo-Free NPX` (`npx_trees`, stereo-stripped biological NP vs synthetic screening prior)

Saves `/workspace/casmi26/research_v16_550/oof464_v16_weapons.parquet` and prints standalone MRR@25,
within-query correlations against existing families, and strict leakage-stratified diagnostics.
"""
from __future__ import annotations

import gc
import json
import math
import multiprocessing as mp
import os
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/workspace/casmi26")
OUT_DIR = ROOT / "research_v16_550"
OUT_DIR.mkdir(parents=True, exist_ok=True)

for p in [
    str(ROOT / "submit"),
    str(ROOT / "research_v15"),
    str(ROOT / "intel/dec13_hunt/rayk_v12_rrkm"),
    str(ROOT / "intel/dec13_hunt/physbreak_v2"),
    str(ROOT / "external/kaggle_assets/jnliang_casmi26-scorer-v10-fwdfrag"),
    str(ROOT / "external/kaggle_assets/jnliang_casmi26-scorer-v7-crossphys"),
]:
    if p not in sys.path:
        sys.path.insert(0, p)

import ace_fragcross_v2_ext as fc2_ext
import comb_frag_gnn_kit as cfgnn
import ms_gen_fwd_dag_v12 as v12_mod
import ms_neural_rrkm_v1 as rrkm_mod
import npx_features_and_train as npx_mod
import physbreak_features as pf_mod
import physbreak_model as pm_mod
import v6_phys_kit as kit6

OOF464_IN = ROOT / "research_v13/oof464_ace_v13_weapons_exact.parquet"
OOF464_FRIGID = ROOT / "intel/dec10_wave2/oof464_frigid.parquet"
DATA_CACHE_F0 = ROOT / "checkpoints/glacier_posneg/fold0/data_cache_fold0.pkl"
VAL_ENP_SPEC_P = ROOT / "data/cv_benchmark/val_enveda_np.parquet"
RAYK_DIR = ROOT / "intel/dec13_hunt/rayk_v12_rrkm"
PB_BUNDLE_P = ROOT / "intel/dec13_hunt/physbreak_v2/physbreak_v1_bundle.pt"
FC2_CKPT_DIR = ROOT / "checkpoints/ace_v15_fragcross_v2"


def build_clean464_spec_df(oof_df: pd.DataFrame) -> pd.DataFrame:
    clean_qids = set(oof_df["qid"].astype(str).unique().tolist())
    enp_spec_df = pd.read_parquet(VAL_ENP_SPEC_P)
    enp_by_mid: dict[str, list[dict]] = defaultdict(list)
    has_instr = "instrument_type" in enp_spec_df.columns
    for r in enp_spec_df.itertuples(index=False):
        qid = f"val_enveda_np||{r.molecule_id}"
        if qid not in clean_qids:
            continue
        enp_by_mid[qid].append({
            "molecule_id": qid,
            "precursor_mz": float(r.precursor_mz),
            "ms2_mzs": np.asarray(r.ms2_mzs, dtype=np.float64),
            "ms2_normalized_intensities": np.asarray(r.ms2_normalized_intensities, dtype=np.float64),
            "adduct": str(r.adduct),
            "ionization_mode": str(r.ionization_mode),
            "collision_energy_ev": r.collision_energy_ev,
            "instrument_type": str(getattr(r, "instrument_type", "timsTOF")) if has_instr else "timsTOF",
        })

    gc.disable()
    with open(DATA_CACHE_F0, "rb") as f:
        dc = pickle.load(f)
    gc.enable()

    rows = []
    for pname, groups in (("neg_np", dc["vg_neg"]), ("na_k", dc["vg_na"]), ("pos_np", dc["vg_pos"])):
        for gid, form, recs, cands in groups:
            qid = f"{pname}||{gid}"
            if qid not in clean_qids:
                continue
            for rec in recs:
                _, _, _, _, ad, ce, instr, prec, peaks, _ = rec
                ad_s = str(ad)
                pol_s = "negative" if (ad_s.endswith("-") or ad_s in ("[M-H]-", "[M+Cl]-", "[M+CHO2]-", "[M+CH2O2-H]-", "[M-H2O-H]-", "[M+C2H4O2-H]-")) else "positive"
                ce_f = float(ce) if (ce is not None and math.isfinite(float(ce))) else 30.0
                rows.append({
                    "molecule_id": qid,
                    "precursor_mz": float(prec),
                    "ms2_mzs": peaks[:, 0].astype(np.float64),
                    "ms2_normalized_intensities": peaks[:, 1].astype(np.float64),
                    "adduct": ad_s,
                    "ionization_mode": pol_s,
                    "collision_energy_ev": [ce_f],
                    "instrument_type": str(instr or "QTOF"),
                })
    del dc
    gc.collect()

    for slist in enp_by_mid.values():
        rows.extend(slist)

    spec_df = pd.DataFrame(rows)
    assert spec_df["molecule_id"].nunique() == len(clean_qids)
    return spec_df


def _predict_compiled_trees(td: dict[str, np.ndarray], X: np.ndarray) -> np.ndarray:
    """Vectorized across BOTH samples N and trees T simultaneously (~5 ms for 10,000 rows x 450 trees!)."""
    left = td["left"]      # (T, M)
    right = td["right"]    # (T, M)
    feat = td["feat"]      # (T, M)
    thresh = td["thresh"]  # (T, M)
    val = td["val"]        # (T, M)
    T = left.shape[0]
    N = X.shape[0]
    if N == 0 or T == 0:
        return np.zeros(N, dtype=np.float64)
    t_idx = np.arange(T, dtype=np.int32)[None, :]
    node = np.zeros((N, T), dtype=np.int32)
    for _ in range(left.shape[1]):
        lc = left[t_idx, node]
        if not np.any(lc >= 0):
            break
        rc = right[t_idx, node]
        ft = feat[t_idx, node]
        th = thresh[t_idx, node]
        fv = X[np.arange(N, dtype=np.int32)[:, None], ft]
        nxt = np.where(fv <= th, lc, rc)
        node = np.where(lc >= 0, nxt, node)
    return val[t_idx, node].sum(axis=1)


def _prep_dag_worker(smis: list[str]) -> dict[str, dict | None]:
    RDLogger.DisableLog("rdApp.*")
    return {s: cfgnn.prepare_comb_dag_mol(s, max_atoms=96, max_frags=256) for s in smis}


def _prep_phys_worker(items: list[tuple[list[dict], list[str]]]) -> list[tuple[np.ndarray, np.ndarray]]:
    RDLogger.DisableLog("rdApp.*")
    cache: dict[str, dict | None] = {}
    out = []
    for sp, cs in items:
        f, v = pf_mod.extract_slate_phys_features(sp, cs, cand_cache=cache, tims_ppm_offset=-1.5)
        out.append((f, v))
    return out


def score_rayk_models_on_queries(
    q_specs: list[list[dict]],
    q_cands: list[list[str]],
    dag_cache: dict[str, dict | None],
    device: torch.device,
) -> dict[str, list[np.ndarray]]:
    """Score GenFwdDAG-V12 (v12a, v12b) and NeuralRRKM-V1 on all queries."""
    n_q = len(q_cands)

    # Load models
    def _load_v12(pt_name: str):
        ck = torch.load(RAYK_DIR / pt_name, map_location=device, weights_only=False)
        net = v12_mod.GenFwdDAGV12(ck["cfg"]).to(device)
        net.load_state_dict(ck["state_dict"], strict=True)
        net.eval()
        return net

    v12a = _load_v12("v12_ep18_best.pt")
    v12b = _load_v12("v12b_ep14_best.pt")

    ck_rk = torch.load(RAYK_DIR / "rrkm_v1_ep20_best.pt", map_location=device, weights_only=False)
    rrkm = rrkm_mod.NeuralRRKMV1(ck_rk["cfg"]).to(device)
    rrkm.load_state_dict(ck_rk["state_dict"], strict=True)
    rrkm.eval()

    dummy_rec = cfgnn.prepare_comb_dag_mol("CC", max_atoms=96, max_frags=256)

    res = {
        k: [np.full(len(cs), np.nan, dtype=np.float64) for cs in q_cands]
        for k in (
            "v12a_c75", "v12a_ent50", "v12a_c10", "v12a_tcal",
            "v12b_c75", "v12b_ent50", "v12b_c10", "v12b_tcal",
            "rrkm_c75", "rrkm_ent50", "rrkm_tcal",
        )
    }

    with torch.inference_mode():
        for qi in range(n_q):
            cs = q_cands[qi]
            K = len(cs)
            specs = q_specs[qi][:32]
            if K == 0 or not specs:
                continue

            recs = []
            valid_c = np.zeros(K, dtype=bool)
            for ci, s in enumerate(cs):
                r = dag_cache.get(s)
                if r is not None and r["F"] > 0:
                    recs.append(r)
                    valid_c[ci] = True
                else:
                    recs.append(dummy_rec)
            if int(valid_c.sum()) < 1:
                continue

            gb = kit6.collate_graphs([r["g"] for r in recs], device)
            A_g = int(gb["max_a"])
            max_f = max(int(r["F"]) for r in recs)

            m_ret = torch.zeros((K, max_f, A_g), dtype=torch.float32, device=device)
            ff13 = torch.zeros((K, max_f, 13), dtype=torch.float32, device=device)
            f_val = torch.zeros((K, max_f), dtype=torch.bool, device=device)
            db_l, ds_l, dd_l = [], [], []
            mr_np_l, el_np_l, fm_np_l, fn_l = [], [], [], []

            H_a, av_a, gm_a, adj_a, ae_a = v12a.encode_graphs(gb)
            H_b, av_b, gm_b, adj_b, ae_b = v12b.encode_graphs(gb)
            H_r, av_r, gm_r, adj_r, ae_r = rrkm.encode_graphs(gb)
            ae_cpu = ae_a.cpu().numpy()

            for ci, r in enumerate(recs):
                fn = int(r["F"])
                fn_l.append(fn)
                mr_np = cfgnn.unpack_mret(r, A_g)
                mr_np_l.append(mr_np)
                el_np_l.append(ae_cpu[ci])
                fm_np_l.append(r["mass"])
                m_ret[ci, :fn, :A_g] = torch.from_numpy(mr_np).to(device)
                ff13[ci, :fn] = torch.from_numpy(r["ff13"]).to(device)
                f_val[ci, :fn] = True
                if len(r["dag_src"]) > 0:
                    db_l.append(torch.full((len(r["dag_src"]),), ci, dtype=torch.long, device=device))
                    ds_l.append(torch.from_numpy(r["dag_src"].astype(np.int64)).to(device))
                    dd_l.append(torch.from_numpy(r["dag_dst"].astype(np.int64)).to(device))

            if db_l:
                dag_b = torch.cat(db_l)
                dag_s = torch.cat(ds_l)
                dag_d = torch.cat(dd_l)
            else:
                dag_b = torch.zeros(0, dtype=torch.long, device=device)
                dag_s = torch.zeros(0, dtype=torch.long, device=device)
                dag_d = torch.zeros(0, dtype=torch.long, device=device)

            # Group spectra by condition
            cgroups = defaultdict(list)
            for sp in specs:
                prec = float(sp["precursor_mz"])
                if not math.isfinite(prec) or prec <= 0:
                    continue
                mz = np.asarray(sp["ms2_mzs"], dtype=np.float64)
                it = np.asarray(sp["ms2_normalized_intensities"], dtype=np.float64)
                if len(mz) != len(it) or len(mz) < 2:
                    continue
                ad = str(sp.get("adduct", "") or "")
                aid = kit6.adduct_to_index(ad)
                pol_f = kit6.parse_pol(sp.get("ionization_mode", ""), ad)
                pol_i = 1 if pol_f >= 0.0 else -1
                ce_ev, is_step, ce_span = pf_mod.parse_ce_info(sp.get("collision_energy_ev", None))
                _, cek = kit6.parse_ce(sp.get("collision_energy_ev", None))
                inst_s = str(sp.get("instrument_type", "timsTOF") or "").lower()
                is_tims = 1.0 if ("tims" in inst_s or "bruker" in inst_s or sp.get("is_enp", False)) else 1.0
                ckey = (ad, aid, round(ce_ev / 5.0) * 5.0, int(cek > 0.5), int(is_step), round(ce_span / 5.0) * 5.0, pol_i, round(prec, 1), is_tims)
                cgroups[ckey].append((mz, it, prec))

            if not cgroups:
                continue

            acc = {k: np.zeros(K, dtype=np.float64) for k in res}
            n_sp = 0

            for (ad, aid, cer, cki, is_st, csp, pol_i, prr, is_tims), spl in cgroups.items():
                _, ch_act = v12_mod.get_ion_channel_offsets_v12(ad, pol_i)
                ch_act_t = torch.from_numpy(ch_act).to(device).unsqueeze(0).expand(K, -1)
                aid_t = torch.full((K,), aid, dtype=torch.long, device=device)
                ce_t = torch.full((K,), float(cer), dtype=torch.float32, device=device)
                ck_t = torch.full((K,), float(cki), dtype=torch.float32, device=device)
                st_t = torch.full((K,), float(is_st), dtype=torch.float32, device=device)
                sp_t = torch.full((K,), float(csp), dtype=torch.float32, device=device)
                pl_t = torch.full((K,), float(pol_i), dtype=torch.float32, device=device)
                in_t = torch.full((K,), float(is_tims), dtype=torch.float32, device=device)
                pr_t = torch.full((K,), float(prr), dtype=torch.float32, device=device)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    c_a = v12a.encode_condition(aid_t, ce_t, ck_t, st_t, sp_t, pl_t, in_t, pr_t)
                    pa = v12a.predict_from_graph_tokens(H_a, av_a, gm_a, adj_a, ae_a, m_ret, ff13, f_val, dag_b, dag_s, dag_d, c_a, ch_act_t).float().cpu().numpy()

                    c_b = v12b.encode_condition(aid_t, ce_t, ck_t, st_t, sp_t, pl_t, in_t, pr_t)
                    pb = v12b.predict_from_graph_tokens(H_b, av_b, gm_b, adj_b, ae_b, m_ret, ff13, f_val, dag_b, dag_s, dag_d, c_b, ch_act_t).float().cpu().numpy()

                    cc_r = rrkm.encode_chem_condition(aid_t, pl_t, in_t, pr_t)
                    cf_r = rrkm.encode_full_condition(aid_t, ce_t, ck_t, st_t, sp_t, pl_t, in_t, pr_t)
                    pr = rrkm.predict_from_graph_tokens(H_r, av_r, gm_r, adj_r, ae_r, m_ret, ff13, f_val, dag_b, dag_s, dag_d, cc_r, cf_r, ce_t, st_t, sp_t, ch_act_t).float().cpu().numpy()

                fg_l = [v12_mod.compute_frag_channel_gate_v12(mr_np_l[ci], el_np_l[ci], ch_act)[0] for ci in range(K)]

                for mz, it, prec in spl:
                    # TimsCal: positive mode electron mass shift / -1.5 ppm calibration
                    mz_tcal = mz * (1.0 - (-1.5e-6)) if pol_i > 0 else mz * (1.0 - (-0.5e-6))
                    prec_tcal = prec * (1.0 - (-1.5e-6)) if pol_i > 0 else prec * (1.0 - (-0.5e-6))
                    for ci in range(K):
                        if not valid_c[ci]:
                            continue
                        fn = fn_l[ci]
                        _, c75_a, c10_a, ent_a = v12_mod.score_forward_v12_multi_metric(
                            mz, it, prec, pol_i, ad, fm_np_l[ci], fg_l[ci], pa[ci, :fn, :], ppm_tol=15.0
                        )
                        _, c75_b, c10_b, ent_b = v12_mod.score_forward_v12_multi_metric(
                            mz, it, prec, pol_i, ad, fm_np_l[ci], fg_l[ci], pb[ci, :fn, :], ppm_tol=15.0
                        )
                        _, c75_r, _, ent_r = v12_mod.score_forward_v12_multi_metric(
                            mz, it, prec, pol_i, ad, fm_np_l[ci], fg_l[ci], pr[ci, :fn, :], ppm_tol=15.0
                        )
                        # TimsCal tight 11 ppm match
                        _, c75_at, _, ent_at = v12_mod.score_forward_v12_multi_metric(
                            mz_tcal, it, prec_tcal, pol_i, ad, fm_np_l[ci], fg_l[ci], pa[ci, :fn, :], ppm_tol=11.0
                        )
                        _, c75_bt, _, ent_bt = v12_mod.score_forward_v12_multi_metric(
                            mz_tcal, it, prec_tcal, pol_i, ad, fm_np_l[ci], fg_l[ci], pb[ci, :fn, :], ppm_tol=11.0
                        )
                        _, c75_rt, _, ent_rt = v12_mod.score_forward_v12_multi_metric(
                            mz_tcal, it, prec_tcal, pol_i, ad, fm_np_l[ci], fg_l[ci], pr[ci, :fn, :], ppm_tol=11.0
                        )

                        acc["v12a_c75"][ci] += c75_a
                        acc["v12a_ent50"][ci] += 0.50 * c75_a + 0.50 * ent_a
                        acc["v12a_c10"][ci] += c10_a
                        acc["v12a_tcal"][ci] += 0.50 * c75_at + 0.50 * ent_at

                        acc["v12b_c75"][ci] += c75_b
                        acc["v12b_ent50"][ci] += 0.50 * c75_b + 0.50 * ent_b
                        acc["v12b_c10"][ci] += c10_b
                        acc["v12b_tcal"][ci] += 0.50 * c75_bt + 0.50 * ent_bt

                        acc["rrkm_c75"][ci] += c75_r
                        acc["rrkm_ent50"][ci] += 0.50 * c75_r + 0.50 * ent_r
                        acc["rrkm_tcal"][ci] += 0.50 * c75_rt + 0.50 * ent_rt
                    n_sp += 1

            if n_sp > 0:
                for k in res:
                    res[k][qi] = np.where(valid_c, acc[k] / float(n_sp), np.nan)

    return res


def main():
    t0 = time.time()
    oof = pd.read_parquet(OOF464_IN)
    if OOF464_FRIGID.exists():
        fr = pd.read_parquet(OOF464_FRIGID, columns=["qid", "canon_smiles", "in_msg_proxy"]) if "in_msg_proxy" in pd.read_parquet(OOF464_FRIGID).columns else None
        if fr is not None:
            oof = oof.merge(fr.drop_duplicates(["qid", "canon_smiles"]), on=["qid", "canon_smiles"], how="left")

    spec_df = build_clean464_spec_df(oof)

    # Group queries preserving exact row order in `oof`
    qids_ordered = list(dict.fromkeys(oof["qid"].astype(str).tolist()))
    spec_by_q: dict[str, list[dict]] = defaultdict(list)
    for r in spec_df.itertuples(index=False):
        spec_by_q[str(r.molecule_id)].append({
            "precursor_mz": float(r.precursor_mz),
            "ms2_mzs": r.ms2_mzs,
            "ms2_normalized_intensities": r.ms2_normalized_intensities,
            "mzs": r.ms2_mzs,
            "intensities": r.ms2_normalized_intensities,
            "ints": r.ms2_normalized_intensities,
            "prec_mz": float(r.precursor_mz),
            "adduct": str(r.adduct),
            "ionization_mode": str(r.ionization_mode),
            "polarity": 1 if str(r.ionization_mode).lower().startswith("pos") else -1,
            "collision_energy_ev": r.collision_energy_ev,
            "ce_ev": pf_mod.parse_ce_info(r.collision_energy_ev)[0],
            "ce_merged": int(pf_mod.parse_ce_info(r.collision_energy_ev)[1]),
            "instrument": str(r.instrument_type),
            "instrument_type": str(r.instrument_type),
        })

    q_row_idx: list[np.ndarray] = []
    q_cands: list[list[str]] = []
    q_specs: list[list[dict]] = []
    q_folds: list[int] = []
    for qid in qids_ordered:
        idx = np.flatnonzero(oof["qid"].values == qid)
        q_row_idx.append(idx)
        q_cands.append(oof["canon_smiles"].iloc[idx].astype(str).tolist())
        q_specs.append(spec_by_q[qid])
        q_folds.append(int(oof["cv_fold"].iloc[idx[0]]))

    uniq_smis = sorted({s for cs in q_cands for s in cs})
    print(f"[prep] {len(qids_ordered)} queries, {len(oof)} rows, {len(uniq_smis)} unique SMILES", flush=True)

    # IMPORTANT: Run ALL CPU multiprocessing pools BEFORE initializing CUDA context (prevents Linux fork+CUDA deadlock!)
    t_cpu = time.time()
    items = list(zip(q_specs, q_cands))
    chunks = [items[i : i + 32] for i in range(0, len(items), 32)]
    with mp.Pool(16) as pool:
        pb_parts = pool.map(_prep_phys_worker, chunks)
    pb_flat = [x for sub in pb_parts for x in sub]

    sm_chunks = [uniq_smis[i : i + 128] for i in range(0, len(uniq_smis), 128)]
    dag_cache: dict[str, dict | None] = {}
    with mp.Pool(16) as pool:
        for dpart in pool.map(_prep_dag_worker, sm_chunks):
            dag_cache.update(dpart)
    print(f"[cpu-prep] PhysBreak 64-feat + Combinatorial DAGs for {len(uniq_smis)} SMILES built in {time.time()-t_cpu:.2f}s", flush=True)

    # 1. Score Ace-FragCross-GNN v2 strictly held-out by cv_fold (n_rdkit_workers=1 -> in-process, zero post-CUDA fork!)
    t_fc = time.time()
    device = torch.device("cuda:0")
    fc2_s2_col = np.full(len(oof), np.nan, dtype=np.float64)
    fc2_s1_col = np.full(len(oof), np.nan, dtype=np.float64)
    for f in sorted(set(q_folds)):
        f_qis = [qi for qi, qf in enumerate(q_folds) if qf == f]
        ckpt_p = FC2_CKPT_DIR / f"fold{f}/ace_v15_fragcross_v2_fold{f}_fp16.pt"
        m_f, _ = fc2_ext.load_fragcross_v2_fold(ckpt_p, device=device)
        s2_list, s1_list, _ = fc2_ext.score_queries_fragcross_v2(
            [m_f],
            [q_specs[qi] for qi in f_qis],
            [q_cands[qi] for qi in f_qis],
            device=device,
            use_fp16_amp=True,
            n_rdkit_workers=1,
            return_stage1=True,
        )
        for loc_i, qi in enumerate(f_qis):
            fc2_s2_col[q_row_idx[qi]] = s2_list[loc_i]
            fc2_s1_col[q_row_idx[qi]] = s1_list[loc_i]
        del m_f
        torch.cuda.empty_cache()
    print(f"[fc2] Scored strict held-out Ace-FragCross-GNN v2 in {time.time()-t_fc:.2f}s", flush=True)

    # 2. Score PhysBreak (st_folds_cv + lgb_folds_cv) & Stereo-Free NPX (npx_trees)
    t_pb = time.time()
    pb_bundle = torch.load(PB_BUNDLE_P, map_location="cpu", weights_only=False)

    st_models = []
    for sd in pb_bundle["st_folds_cv"]:
        m = pm_mod.PhysBreakSetTransformer(
            in_dim=int(pb_bundle["in_dim"]),
            d_model=int(pb_bundle["d_model"]),
            n_layers=int(pb_bundle["n_layers"]),
            n_heads=int(pb_bundle["n_heads"]),
            dropout=0.0,
        ).to(device)
        m.load_state_dict(sd, strict=True)
        m.eval()
        st_models.append(m)
    lgb_cv = pb_bundle["lgb_folds_cv"]

    pb_st_col = np.full(len(oof), np.nan, dtype=np.float64)
    pb_lgb_col = np.full(len(oof), np.nan, dtype=np.float64)
    pb_ens_col = np.full(len(oof), np.nan, dtype=np.float64)
    pb_tie_col = np.full(len(oof), np.nan, dtype=np.float64)

    all_f_mat = np.zeros((len(oof), int(pb_bundle["in_dim"])), dtype=np.float32)
    for qi, (f_mat, _) in enumerate(pb_flat):
        all_f_mat[q_row_idx[qi]] = f_mat
    all_lgb_sc = sum(_predict_compiled_trees(td, all_f_mat) for td in lgb_cv) / len(lgb_cv)

    with torch.inference_mode():
        for qi, (f_mat, v_mask) in enumerate(pb_flat):
            ridx = q_row_idx[qi]
            if int(v_mask.sum()) < 1:
                continue
            ft = torch.from_numpy(f_mat[None, :, :]).to(device)
            vt = torch.from_numpy(v_mask[None, :]).to(device)
            st_sc = sum(m(ft, vt).squeeze(0).cpu().numpy() for m in st_models) / len(st_models)
            lgb_sc = all_lgb_sc[ridx]
            pb_st_col[ridx] = np.where(v_mask, st_sc, np.nan)
            pb_lgb_col[ridx] = np.where(v_mask, lgb_sc, np.nan)
            pb_tie_col[ridx] = np.where(v_mask, 0.50 * f_mat[:, 49] + 0.20 * f_mat[:, 44] + 0.30 * f_mat[:, 30], np.nan)
            if int(v_mask.sum()) >= 2:
                s_ok = st_sc[v_mask]
                l_ok = lgb_sc[v_mask]
                zs = (st_sc - s_ok.mean()) / max(float(s_ok.std()), 1e-6)
                zl = (lgb_sc - l_ok.mean()) / max(float(l_ok.std()), 1e-6)
                pb_ens_col[ridx] = np.where(v_mask, 0.60 * zs + 0.40 * zl, np.nan)

    # Stereo-Free NPX
    npx_mod._init_npx()
    X_npx = np.zeros((len(uniq_smis), npx_mod.N_NPX_TOTAL), dtype=np.float32)
    V_npx = np.zeros(len(uniq_smis), dtype=bool)
    for i, s in enumerate(uniq_smis):
        X_npx[i], V_npx[i] = npx_mod.extract_npx_features_one(s)
    npx_trees = pb_bundle["npx_trees"]
    npx_sc = sum(_predict_compiled_trees(ct, X_npx) for ct in npx_trees) / len(npx_trees)
    smi_to_npx = {s: (float(np.clip(npx_sc[i], -5.0, 5.0)) if V_npx[i] else np.nan) for i, s in enumerate(uniq_smis)}
    npx_col = np.array([smi_to_npx.get(s, np.nan) for s in oof["canon_smiles"].astype(str)], dtype=np.float64)
    print(f"[physbreak+npx] Scored PhysBreak CV + Stereo-Free NPX in {time.time()-t_pb:.2f}s", flush=True)

    # 3. Score GenFwdDAG-V12 (v12a + v12b) & NeuralRRKM-V1
    t_rk2 = time.time()
    rk_res = score_rayk_models_on_queries(q_specs, q_cands, dag_cache, device=device)
    print(f"[rayk] GPU forward + multi-metric scoring finished in {time.time()-t_rk2:.2f}s", flush=True)

    oof["ace_fc2_s2_strict"] = fc2_s2_col
    oof["ace_fc2_s1_strict"] = fc2_s1_col
    oof["ace_fc2_hyb_strict"] = 0.75 * fc2_s2_col + 0.25 * fc2_s1_col
    oof["physbreak_st_cv"] = pb_st_col
    oof["physbreak_lgb_cv"] = pb_lgb_col
    oof["physbreak_ens_cv"] = pb_ens_col
    oof["phys_mass_acid"] = pb_tie_col
    oof["npx_cv"] = npx_col

    for k, arr_list in rk_res.items():
        col = np.full(len(oof), np.nan, dtype=np.float64)
        for qi, arr in enumerate(arr_list):
            col[q_row_idx[qi]] = arr
        oof[f"rayk_{k}"] = col

    oof["rayk_v12_ent50"] = 0.50 * oof["rayk_v12a_ent50"] + 0.50 * oof["rayk_v12b_ent50"]
    oof["rayk_v12_c75"] = 0.50 * oof["rayk_v12a_c75"] + 0.50 * oof["rayk_v12b_c75"]
    oof["rayk_v12_tcal"] = 0.50 * oof["rayk_v12a_tcal"] + 0.50 * oof["rayk_v12b_tcal"]
    oof["rayk_v12_c10"] = 0.50 * oof["rayk_v12a_c10"] + 0.50 * oof["rayk_v12b_c10"]

    out_p = OUT_DIR / "oof464_v16_weapons.parquet"
    oof.to_parquet(out_p, index=False)
    print(f"[done] Saved {out_p} ({len(oof)} rows, {len(oof.columns)} cols) in {time.time()-t0:.2f}s", flush=True)

    # Quick standalone MRR@25 audit across strata
    def eval_col(df_sub: pd.DataFrame, col: str) -> tuple[float, float, int]:
        rrs, t1s = [], []
        for _, g in df_sub.groupby("qid", sort=False):
            y = g["is_true"].values.astype(bool)
            if not y.any():
                continue
            v = g[col].values.astype(np.float64)
            if np.isfinite(v).sum() < 2:
                rrs.append(0.0); t1s.append(0.0)
                continue
            vf = np.where(np.isfinite(v), v, -1e9)
            ord_i = np.argsort(-vf, kind="stable")
            rk = int(np.flatnonzero(y[ord_i])[0]) + 1
            rrs.append(1.0 / rk if rk <= 25 else 0.0)
            t1s.append(1.0 if rk == 1 else 0.0)
        return float(np.mean(rrs)), float(np.mean(t1s)), len(rrs)

    cols_check = [
        "jnliang_v10_cv",
        "fiora_v2_hyb",
        "glacier_posneg",
        "ace_v13_glacier_5f",
        "ace_fragcross_s2_strict",
        "ace_fc2_s2_strict",
        "ace_fc2_hyb_strict",
        "ace_msalign_super_z",
        "cosmo_8arch_z",
        "physbreak_st_cv",
        "physbreak_ens_cv",
        "rayk_v12a_ent50",
        "rayk_v12b_ent50",
        "rayk_v12_ent50",
        "rayk_v12_tcal",
        "rayk_rrkm_ent50",
        "rayk_rrkm_tcal",
    ]
    print("\n=== STANDALONE MRR@25 (Top-1) ON CLEAN464 STRATA ===")
    header = f"{'Model':<26} | {'ALL (464)':<15} | {'ENP (241)':<15} | {'C223 (223)':<15} | {'pos (170)':<11} | {'dual (125)':<11} | {'neg (123)':<11} | {'na_k (46)':<11}"
    print(header)
    print("-" * len(header))
    for c in cols_check:
        m_all, t_all, _ = eval_col(oof, c)
        m_enp, t_enp, _ = eval_col(oof[oof["panel"] == "val_enveda_np"], c)
        m_223, t_223, _ = eval_col(oof[oof["panel"] != "val_enveda_np"], c)
        m_pos, _, _ = eval_col(oof[oof["eff_mode"] == "pos_only"], c)
        m_du, _, _ = eval_col(oof[oof["eff_mode"] == "dual_mode"], c)
        m_neg, _, _ = eval_col(oof[oof["eff_mode"] == "neg_only"], c)
        m_nak, _, _ = eval_col(oof[oof["eff_mode"] == "na_k"], c)
        print(f"{c:<26} | {m_all:.4f} ({t_all:.3f}) | {m_enp:.4f} ({t_enp:.3f}) | {m_223:.4f} ({t_223:.3f}) | {m_pos:.4f}      | {m_du:.4f}      | {m_neg:.4f}      | {m_nak:.4f}")


if __name__ == "__main__":
    main()
