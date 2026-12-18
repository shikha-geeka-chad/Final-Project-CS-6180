#!/usr/bin/env python3
"""Train 5-Fold Ace-DualPhysCross-SetX (`Ace v15`) on GPUs 5, 6, 7!

Strict 0%-Leakage & Zero-Peek Guarantees:
  - Fold k loads ONLY Fold-k GLACIER-v3 (`ace_v13_glacier_contr_fold{k}_fp16.pt`) AND
    Fold-k FIORA-v2 (`fiora_posneg_v2_fold{k}_fp16.pt`) — NEITHER ever saw Fold k or val_enveda_np!
  - Training queries & decoys strictly exclude `all_excl_k` (Fold k + vg_timstof_fold{k} + 100% val_enveda_np).
  - Precomputes Dual-Physics (`GL3` + `FI2`) predicted spectra for 2,400 diverse stratified Hard-Tanimoto
    training queries + all 5 Fold-k validation panels ONCE per fold (~4 min on 1x RTX 5090), then trains
    for 24 epochs with realistic OOF-calibrated noise + modality dropout + shortcut dropout (~4 min/fold!).
  - Selects strictly on 0%-leak Fold-k (`0.60 * comp_800 + 0.40 * foldk_timstof`), keeping `val_enveda_np`
    100% BLIND until final OOF evaluation!
"""
from __future__ import annotations

import argparse
import collections
import copy
import gc
import json
import math
import os
import pickle
import random
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

warnings.filterwarnings("ignore")

ROOT = Path("/workspace/casmi26")
CACHE_F0 = ROOT / "checkpoints" / "glacier_posneg" / "fold0" / "data_cache_fold0.pkl"
V13_CACHES = ROOT / "research_v13" / "caches"
GL3_ROOT = ROOT / "checkpoints" / "ace_v13_glacier_contr"
FI2_ROOT = ROOT / "checkpoints" / "fiora_posneg_v2"
OUT_ROOT = ROOT / "checkpoints" / "ace_v15_dualphys_setx"

sys.path.insert(0, str(ROOT / "src" / "models"))
sys.path.insert(0, str(ROOT / "research_v13"))
sys.path.insert(0, str(ROOT / "research_v15"))
import train_fiora_posneg as _fp1
import train_fiora_posneg_v2 as _fp2
import train_glacier_posneg as _tg
from hard_tanimoto_miner import build_hard_tanimoto_neighbors
from ace_dualphys_setx import (
    AceDualPhysSetX,
    MAX_EXP_PEAKS,
    MAX_PRED_PEAKS,
    align_dual_physics_gpu,
    dual_ad_group,
    dual_ad_id,
    norm_dual_adduct,
    pack_obs_spec_48,
    pack_pred_spec_128,
    save_dualphys_fold_fp16,
)

SEED = 20261555


def _inst_to_id(s: str) -> int:
    sl = str(s or "").lower()
    if "tims" in sl:
        return 1
    if "orbi" in sl:
        return 2
    if "qtof" in sl or "tof" in sl:
        return 3
    if "ft" in sl:
        return 4
    return 0


def _fiora_feat_chunk(smis: list[str]) -> list[tuple[str, Any]]:
    import train_fiora_posneg as _fp1_loc
    out = []
    for s in smis:
        try:
            out.append((s, _fp1_loc.featurize_fiora_mol(s)))
        except Exception:
            out.append((s, None))
    return out


@torch.no_grad()
def run_fiora_jobs(
    fiora_model: _fp1.FioraPosNegModel,
    jobs: list[tuple[str, str, str, float]],
    device: torch.device,
    bs: int = 64,
    n_workers: int = 10,
) -> dict[tuple[str, str, str, float], tuple[np.ndarray, np.ndarray, float]]:
    """Run FIORA v2 on unique (csmi, ad, instr, ce) jobs -> compact (128,) packed spectra."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    fiora_model.eval()
    uniq_smis = sorted(set(j[0] for j in jobs))
    mf_cache: dict[str, Any] = {}
    if len(uniq_smis) > 256 and n_workers > 1:
        chunks = [uniq_smis[i::n_workers] for i in range(n_workers)]
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp.get_context("spawn")) as ex:
            for res_ch in ex.map(_fiora_feat_chunk, chunks):
                for s, mf in res_ch:
                    mf_cache[s] = mf
    else:
        for s in uniq_smis:
            try:
                mf_cache[s] = _fp1.featurize_fiora_mol(s)
            except Exception:
                mf_cache[s] = None

    valid_jobs = [j for j in jobs if mf_cache.get(j[0]) is not None]

    # Sort by heavy atoms for tight padding!
    valid_jobs.sort(key=lambda x: mf_cache[x[0]]["n_atoms"])
    out: dict[tuple[str, str, str, float], tuple[np.ndarray, np.ndarray, float]] = {}

    for s in range(0, len(valid_jobs), bs):
        chunk = valid_jobs[s : s + bs]
        items = []
        for csmi, ad, instr, ce in chunk:
            aid = _fp1.ADDUCT_TO_ID.get(_fp1.norm_adduct(ad), 0)
            iid = _fp1.INST_TO_ID.get(str(instr), 0)
            items.append((mf_cache[csmi], aid, iid, float(ce)))
        batch = _fp1._to_dev(_fp1.collate_fiora_items(items), device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            res = fiora_model(batch)
        probs = res["pred_probs"].float()
        pmz = res["pred_mz"].float()
        # Keep top-128 on GPU before CPU transfer (fast!)
        k_top = min(MAX_PRED_PEAKS, probs.shape[1])
        top_p, top_i = torch.topk(probs, k=k_top, dim=1)
        top_m = torch.gather(pmz, 1, top_i)
        tm_np = top_m.cpu().numpy()
        tp_np = top_p.cpu().numpy()
        for bi, key in enumerate(chunk):
            out[key] = pack_pred_spec_128(tm_np[bi], tp_np[bi])
    return out


def _glacier_feat_chunk(args: tuple[list[tuple[int, str, str, str, float]], dict[str, Any]]) -> list[tuple[tuple[str, str, str, float], Any]]:
    import sys
    sys.path.insert(0, "/workspace/casmi26/src/models")
    import train_glacier_posneg as _tg_loc
    _tg_loc.setup_glacier_env()
    jobs_ch, hp = args
    fz = _tg_loc.WorkerFeaturizer(
        pe_embed_k=hp["pe_embed_k"],
        embed_elem_group=hp["embed_elem_group"],
        multi_hop_max_dist=hp["multi_hop_max_dist"],
        cache_cap=8192,
    )
    out = []
    for _, csmi, ad, instr, ce in jobs_ch:
        try:
            out.append(((csmi, ad, instr, ce), fz.item(csmi, ad, ce, instr)))
        except Exception:
            continue
    return out


@torch.no_grad()
def run_glacier_jobs(
    gl_model: torch.nn.Module,
    gl_runner: Any,
    jobs: list[tuple[str, str, str, float]],
    gl_hp: dict[str, Any],
    device: torch.device,
    n_workers: int = 8,
) -> dict[tuple[str, str, str, float], tuple[np.ndarray, np.ndarray, float]]:
    """Run GLACIER-v3 on unique (csmi, ad, instr, ce) jobs -> compact (128,) packed spectra."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    from ms_pred.glacier import dataset as gl_ds
    from rdkit import Chem

    collate = gl_ds.IntenDataset.collate_fn
    gl_model.eval()

    ha_cache: dict[str, int] = {}
    sized_jobs = []
    for csmi, ad, instr, ce in jobs:
        if csmi not in ha_cache:
            m = Chem.MolFromSmiles(csmi)
            ha_cache[csmi] = m.GetNumHeavyAtoms() if m is not None else 999
        ha = ha_cache[csmi]
        if 2 <= ha <= 60:
            sized_jobs.append((ha, csmi, ad, instr, ce))
    sized_jobs.sort(key=lambda x: x[0])

    # Parallel CPU featurization in chunks of 2048 so RAM stays low & GPU stays busy!
    out: dict[tuple[str, str, str, float], tuple[np.ndarray, np.ndarray, float]] = {}
    hp_small = {
        "pe_embed_k": gl_hp["pe_embed_k"],
        "embed_elem_group": gl_hp["embed_elem_group"],
        "multi_hop_max_dist": gl_hp["multi_hop_max_dist"],
    }
    slab = 4096
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp.get_context("spawn")) as ex:
        for s0 in range(0, len(sized_jobs), slab):
            sub_jobs = sized_jobs[s0 : s0 + slab]
            # Split preserving size ordering within each mini-chunk
            sub_chunks = [sub_jobs[i::n_workers] for i in range(n_workers)]
            feat_pairs: list[tuple[int, tuple[str, str, str, float], Any]] = []
            for res_ch in ex.map(_glacier_feat_chunk, [(ch, hp_small) for ch in sub_chunks if ch]):
                for key, it in res_ch:
                    feat_pairs.append((ha_cache[key[0]], key, it))
            feat_pairs.sort(key=lambda x: x[0])

            i = 0
            n_fp = len(feat_pairs)
            while i < n_fp:
                probe_ha = feat_pairs[min(n_fp - 1, i + 31)][0]
                bs = gl_runner.batch_size_for(probe_ha, bs_max=32, budget=44 * 44 * 32)
                chunk = feat_pairs[i : i + bs]
                i += bs
                items = [x[2] for x in chunk]
                try:
                    batch = gl_runner._batch_to_device(collate(items), device)
                    pred = gl_model.forward(
                        batch["graphormer_input"], batch["num_atoms"], batch["adducts"], batch["collision_engs"],
                        root_form_vecs=batch["root_form_vecs"], masses=batch["masses"],
                        adduct_mass_shifts=batch["adduct_mass_shifts"], atom_form_vecs=batch["atom_form_vecs"],
                        adj_matrices=batch["adj_matrices"], atom_hs=batch["atom_hs"], total_hs=batch["total_hs"],
                        instruments=batch["instruments"] if gl_model.embed_instrument else None,
                        include_magma=False, is_decoy=True,
                    )
                    raw = gl_model._assemble_spec_frag(pred, batch["adduct_mass_shifts"])["spec"]
                    for (_, key, _), s in zip(chunk, raw):
                        mz_p, it_p = gl_runner.post(s.float().cpu().numpy())
                        out[key] = pack_pred_spec_128(mz_p, it_p)
                except RuntimeError as err:
                    if "out of memory" in str(err).lower():
                        torch.cuda.empty_cache()
                        for _, key, it1 in chunk:
                            try:
                                b1 = gl_runner._batch_to_device(collate([it1]), device)
                                p1 = gl_model.forward(
                                    b1["graphormer_input"], b1["num_atoms"], b1["adducts"], b1["collision_engs"],
                                    root_form_vecs=b1["root_form_vecs"], masses=b1["masses"],
                                    adduct_mass_shifts=b1["adduct_mass_shifts"], atom_form_vecs=b1["atom_form_vecs"],
                                    adj_matrices=b1["adj_matrices"], atom_hs=b1["atom_hs"], total_hs=b1["total_hs"],
                                    instruments=b1["instruments"] if gl_model.embed_instrument else None,
                                    include_magma=False, is_decoy=True,
                                )
                                raw1 = gl_model._assemble_spec_frag(p1, b1["adduct_mass_shifts"])["spec"][0]
                                mz_p, it_p = gl_runner.post(raw1.float().cpu().numpy())
                                out[key] = pack_pred_spec_128(mz_p, it_p)
                            except Exception:
                                torch.cuda.empty_cache()
                                continue
                    else:
                        raise
    return out


def pack_query_group_with_caches(
    groups: list[tuple[str, list[tuple[str, str, float, float, np.ndarray]], list[str]]],
    gl_cache: dict[tuple[str, str, str, float], tuple[np.ndarray, np.ndarray, float]],
    fi_cache: dict[tuple[str, str, str, float], tuple[np.ndarray, np.ndarray, float]],
) -> list[dict[str, Any]]:
    """Build compact CPU query packs storing packed (gl_mz, gl_p, fi_mz, fi_p, obs_mz, obs_int) for fast GPU alignment."""
    empty_m = np.zeros(MAX_PRED_PEAKS, dtype=np.float32)
    empty_p = np.zeros(MAX_PRED_PEAKS, dtype=np.float32)
    packed = []
    for gid, specs_raw, csmis in groups:
        K = len(csmis)
        if K < 2:
            continue
        sp_list = []
        for ad, instr, ce, prec, peaks in specs_raw:
            qm, qi = pack_obs_spec_48(peaks)
            if (qi > 0).sum() == 0:
                continue
            gl_m = np.empty((K, MAX_PRED_PEAKS), dtype=np.float32)
            gl_p = np.empty((K, MAX_PRED_PEAKS), dtype=np.float32)
            h_gl = np.zeros(K, dtype=np.float32)
            fi_m = np.empty((K, MAX_PRED_PEAKS), dtype=np.float32)
            fi_p = np.empty((K, MAX_PRED_PEAKS), dtype=np.float32)
            h_fi = np.zeros(K, dtype=np.float32)
            for ci, csmi in enumerate(csmis):
                key = (csmi, ad, instr, ce)
                g_e = gl_cache.get(key)
                if g_e is not None:
                    gl_m[ci], gl_p[ci], h_gl[ci] = g_e
                else:
                    gl_m[ci], gl_p[ci], h_gl[ci] = empty_m, empty_p, 0.0
                f_e = fi_cache.get(key)
                if f_e is not None:
                    fi_m[ci], fi_p[ci], h_fi[ci] = f_e
                else:
                    fi_m[ci], fi_p[ci], h_fi[ci] = empty_m, empty_p, 0.0
            if h_gl.sum() == 0 and h_fi.sum() == 0:
                continue
            sp_list.append({
                "gl_mz": gl_m, "gl_p": gl_p, "has_gl": h_gl,
                "fi_mz": fi_m, "fi_p": fi_p, "has_fi": h_fi,
                "q_mz": qm, "q_int": qi, "prec_mz": float(prec),
                "ad_id": dual_ad_id(ad), "adg_id": dual_ad_group(ad),
                "inst_id": _inst_to_id(instr), "ce": float(ce),
            })
        if sp_list:
            packed.append({"gid": gid, "specs": sp_list, "n_cands": K})
    return packed


def align_val_pack_once(packed_queries: list[dict[str, Any]], device: torch.device) -> list[dict[str, Any]]:
    """Precompute exact GPU dual-physics alignment tensors ONCE for a validation panel (<1s/epoch eval!)."""
    out = []
    for q in packed_queries:
        sp_aligned = []
        for s in q["specs"]:
            pf, pm, gf, gh, fh = align_dual_physics_gpu(
                torch.from_numpy(s["gl_mz"]).to(device),
                torch.from_numpy(s["gl_p"]).to(device),
                torch.from_numpy(s["has_gl"]).to(device),
                torch.from_numpy(s["fi_mz"]).to(device),
                torch.from_numpy(s["fi_p"]).to(device),
                torch.from_numpy(s["has_fi"]).to(device),
                torch.from_numpy(s["q_mz"]).to(device),
                torch.from_numpy(s["q_int"]).to(device),
                s["prec_mz"],
                augment=False,
            )
            sp_aligned.append({
                "peak_feats": pf.half().cpu(),
                "peak_mask": pm.cpu(),
                "glob_feats": gf.half().cpu(),
                "gl_hyb": gh.float().cpu(),
                "fi_hyb": fh.float().cpu(),
                "ad_id": s["ad_id"],
                "adg_id": s["adg_id"],
                "inst_id": s["inst_id"],
                "ce": s["ce"],
            })
        out.append({"gid": q["gid"], "specs": sp_aligned, "n_cands": q["n_cands"]})
    return out


@torch.no_grad()
def eval_aligned_panel(
    model: AceDualPhysSetX,
    aligned_queries: list[dict[str, Any]],
    device: torch.device,
    mode_map: dict[str, str] | None = None,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    model.eval()
    mrrs, r1s = [], []
    by_mode = collections.defaultdict(lambda: [[], []])
    raw_scores: dict[str, np.ndarray] = {}

    for q in aligned_queries:
        sp_gpu = [
            {
                "peak_feats": s["peak_feats"].to(device, dtype=torch.float32),
                "peak_mask": s["peak_mask"].to(device),
                "glob_feats": s["glob_feats"].to(device, dtype=torch.float32),
                "gl_hyb": s["gl_hyb"].to(device, dtype=torch.float32),
                "fi_hyb": s["fi_hyb"].to(device, dtype=torch.float32),
                "ad_id": torch.tensor(s["ad_id"], dtype=torch.long, device=device),
                "adg_id": torch.tensor(s["adg_id"], dtype=torch.long, device=device),
                "inst_id": torch.tensor(s["inst_id"], dtype=torch.long, device=device),
                "ce": torch.tensor(s["ce"], dtype=torch.float32, device=device),
            }
            for s in q["specs"]
        ]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            sc, _ = model.forward_one_query(sp_gpu, shortcut_drop=False)
        arr = sc.float().cpu().numpy()
        raw_scores[q["gid"]] = arr.astype(np.float32)
        rk = 1 + int(np.sum(arr[1:] >= float(arr[0])))
        rr = 1.0 / rk if rk <= 25 else 0.0
        r1 = 1.0 if rk == 1 else 0.0
        mrrs.append(rr)
        r1s.append(r1)
        if mode_map is not None and q["gid"] in mode_map:
            mg = mode_map[q["gid"]]
            by_mode[mg][0].append(rr)
            by_mode[mg][1].append(r1)

    res: dict[str, Any] = {
        "n": len(mrrs),
        "mrr": round(float(np.mean(mrrs)) if mrrs else 0.0, 5),
        "r1": round(float(np.mean(r1s)) if r1s else 0.0, 5),
    }
    if mode_map is not None:
        res["by_mode"] = {
            k: {"n": len(v[0]), "mrr": round(float(np.mean(v[0])), 5), "r1": round(float(np.mean(v[1])), 5)}
            for k, v in sorted(by_mode.items()) if v[0]
        }
    return res, raw_scores


def _base_dual_mrr(aligned_queries: list[dict[str, Any]]) -> tuple[float, float, float]:
    m_gl, m_fi, m_50 = [], [], []
    for q in aligned_queries:
        gl = np.mean([s["gl_hyb"].numpy() for s in q["specs"]], axis=0)
        fi = np.mean([s["fi_hyb"].numpy() for s in q["specs"]], axis=0)
        gl_z = (gl - gl.mean()) / max(gl.std(), 1e-6)
        fi_z = (fi - fi.mean()) / max(fi.std(), 1e-6)
        b50 = 0.5 * gl_z + 0.5 * fi_z
        for arr, lst in ((gl, m_gl), (fi, m_fi), (b50, m_50)):
            rk = 1 + int(np.sum(arr[1:] >= float(arr[0])))
            lst.append(1.0 / rk if rk <= 25 else 0.0)
    return round(float(np.mean(m_gl)), 5), round(float(np.mean(m_fi)), 5), round(float(np.mean(m_50)), 5)


def train_fold(vf: int, n_train_q: int = 2400, epochs: int = 24, lr: float = 3.5e-4, d_model: int = 192) -> None:
    t0 = time.time()
    device = torch.device("cuda:0")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    random.seed(SEED + vf * 131)
    np.random.seed(SEED + vf * 131)
    torch.manual_seed(SEED + vf * 131)

    out_dir = OUT_ROOT / f"fold{vf}"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_p = f"[dualphys f{vf}]"
    print(f"{log_p} Starting Ace-DualPhysCross-SetX on {torch.cuda.get_device_name(device)} (n_train_q={n_train_q}, ep={epochs})", flush=True)

    # 1. Load fold cache + timsTOF val + Morgan256 FPs
    cache_path = CACHE_F0 if vf == 0 else (V13_CACHES / f"data_cache_fold{vf}.pkl")
    tt_path = V13_CACHES / f"vg_timstof_fold{vf}.pkl"
    fp_path = V13_CACHES / "morgan256_all.pkl"
    gc.disable()
    with open(cache_path, "rb") as f:
        dc = pickle.load(f)
    with open(tt_path, "rb") as f:
        vg_timstof = pickle.load(f)
    with open(fp_path, "rb") as f:
        fp_map = pickle.load(f)
    gc.enable()

    # Strict 0%-leak exclusion set (Fold k + vg_timstof + 100% val_enveda_np!)
    all_excl, _ = _fp2.build_strict_val_exclusion_set(dc, val_fold=vf)
    all_excl |= {str(g[0])[:14] for g in vg_timstof} | {str(g[3][0][0])[:14] for g in vg_timstof}

    # Build clean isomer pool (strictly excluding all_excl!)
    merged_isomers: dict[str, list[tuple[str, str]]] = {}
    decoy_iks: set[str] = set()
    for form, v in dc["train_isomers"].items():
        cv = [(ik, smi) for ik, smi in v if str(ik)[:14] not in all_excl]
        if len(cv) >= 4:
            merged_isomers[form] = cv
            for ik, _ in cv:
                decoy_iks.add(str(ik)[:14])

    # Group leak-free training spectra by molecule UID
    mols_specs: dict[str, list[Any]] = collections.defaultdict(list)
    for r in dc["train_records"]:
        ik = str(r[0])[:14]
        if ik in all_excl:
            continue
        form = r[2]
        if form in merged_isomers:
            mols_specs[ik].append(r)

    assert len(set(mols_specs.keys()) & all_excl) == 0, "LEAK IN TRAIN MOLS!"
    assert len(decoy_iks & all_excl) == 0, "LEAK IN DECOYS!"

    bags_by_mode: dict[str, list[tuple[str, str, str, list[Any]]]] = {
        "neg_only": [], "na_k": [], "pos_only": [], "dual_mode": []
    }
    for ik, rlist in mols_specs.items():
        csmi, form = rlist[0][1], rlist[0][2]
        ads = {_fp1.norm_adduct(r[3]) for r in rlist}
        has_neg = any(a in _fp1.NEG_ADDUCTS for a in ads)
        has_na = any(a in _fp1.NA_ADDUCTS for a in ads)
        has_pos = any((a not in _fp1.NEG_ADDUCTS) and (a not in _fp1.NA_ADDUCTS) for a in ads)
        if has_neg and (has_pos or has_na):
            bags_by_mode["dual_mode"].append((ik, csmi, form, rlist))
        if has_neg:
            bags_by_mode["neg_only"].append((ik, csmi, form, [r for r in rlist if _fp1.norm_adduct(r[3]) in _fp1.NEG_ADDUCTS]))
        if has_na:
            bags_by_mode["na_k"].append((ik, csmi, form, [r for r in rlist if _fp1.norm_adduct(r[3]) in _fp1.NA_ADDUCTS]))
        if has_pos:
            bags_by_mode["pos_only"].append((ik, csmi, form, [r for r in rlist if (_fp1.norm_adduct(r[3]) not in _fp1.NEG_ADDUCTS) and (_fp1.norm_adduct(r[3]) not in _fp1.NA_ADDUCTS)]))

    hard_nb, _ = build_hard_tanimoto_neighbors(merged_isomers, fp_map, device=device, top_k=16)
    iso_pos_map = {f: {ik: i for i, (ik, _) in enumerate(pairs)} for f, pairs in merged_isomers.items()}
    del fp_map, mols_specs
    gc.collect()

    # 2. Sample n_train_q stratified Hard-Tanimoto multi-spectrum training queries
    py_rng = random.Random(SEED + vf * 991)
    np_rng = np.random.default_rng(SEED + vf * 991)
    mode_quotas = [
        ("neg_only", int(n_train_q * 0.32)),
        ("na_k", int(n_train_q * 0.20)),
        ("pos_only", int(n_train_q * 0.24)),
        ("dual_mode", n_train_q - int(n_train_q * 0.32) - int(n_train_q * 0.20) - int(n_train_q * 0.24)),
    ]

    train_groups_raw: list[tuple[str, list[tuple[str, str, float, float, np.ndarray]], list[str]]] = []
    all_jobs: set[tuple[str, str, str, float]] = set()

    for mname, quota in mode_quotas:
        pool = bags_by_mode[mname]
        chosen_bags = [pool[i] for i in np_rng.integers(0, len(pool), size=quota)]
        for qi, (ik, csmi, form, rlist) in enumerate(chosen_bags):
            K_t = int(np_rng.integers(8, 15))
            n_hard = (K_t - 1) // 2
            csmis = [csmi]
            used_k, used_s = {ik}, {csmi}
            iso_list = merged_isomers[form]
            nb_arr = hard_nb.get(form)
            pos_m = iso_pos_map.get(form)
            if nb_arr is not None and pos_m is not None and ik in pos_m:
                cidx = nb_arr[pos_m[ik]]
                for pi in py_rng.sample(range(len(cidx)), min(len(cidx), n_hard + 4)):
                    dk, ds = iso_list[int(cidx[pi])]
                    if dk not in used_k and ds not in used_s:
                        csmis.append(ds); used_k.add(dk); used_s.add(ds)
                    if len(csmis) - 1 >= n_hard:
                        break
            if len(csmis) < K_t:
                for dk, ds in py_rng.sample(iso_list, min(len(iso_list), (K_t - len(csmis)) + 8)):
                    if dk not in used_k and ds not in used_s:
                        csmis.append(ds); used_k.add(dk); used_s.add(ds)
                    if len(csmis) >= K_t:
                        break
            if len(csmis) < 4:
                continue

            if mname == "dual_mode":
                nr = [r for r in rlist if _fp1.norm_adduct(r[3]) in _fp1.NEG_ADDUCTS]
                pr = [r for r in rlist if _fp1.norm_adduct(r[3]) not in _fp1.NEG_ADDUCTS]
                recs_c = [py_rng.choice(nr), py_rng.choice(pr)]
                if len(rlist) >= 3 and py_rng.random() < 0.5:
                    recs_c.append(py_rng.choice(rlist))
            else:
                sc = min(len(rlist), int(np_rng.choice([1, 2, 3], p=[0.45, 0.35, 0.20])))
                recs_c = py_rng.sample(rlist, sc)

            specs_raw = []
            for r in recs_c:
                ad = _fp1.norm_adduct(r[3])
                ce = float(r[4])
                if not math.isfinite(ce) or ce < 5.0:
                    ce = 30.0
                instr = str(r[5])
                peaks = r[6]
                prec = float(peaks[:, 0].max()) if len(peaks) > 0 else 300.0
                specs_raw.append((ad, instr, ce, prec, peaks))
                for s in csmis:
                    all_jobs.add((s, ad, instr, ce))
            train_groups_raw.append((f"tr_{mname}_{qi}", specs_raw, csmis))

    # Also collect validation panel groups & jobs!
    def _convert_vg(vg):
        out = []
        for gid, form, recs, cands in vg:
            csmis = [csmi for _, csmi in cands]
            sp_raw = []
            for rec in recs:
                ad = _fp1.norm_adduct(rec[4])
                ce = float(rec[5])
                if not math.isfinite(ce) or ce < 5.0:
                    ce = 30.0
                instr = str(rec[6])
                prec = float(rec[7])
                peaks = rec[8]
                sp_raw.append((ad, instr, ce, prec, peaks))
                for s in csmis:
                    all_jobs.add((s, ad, instr, ce))
            out.append((str(gid), sp_raw, csmis))
        return out

    vg_neg_g = _convert_vg(dc["vg_neg"])
    vg_na_g = _convert_vg(dc["vg_na"])
    vg_pos_g = _convert_vg(dc["vg_pos"])
    vg_tt_g = _convert_vg(vg_timstof)
    vg_enp_g = _convert_vg(dc["vg_enveda_np"])
    vg_enp_modes = dc["vg_enveda_modes"]
    del dc, vg_timstof, bags_by_mode, merged_isomers, hard_nb
    gc.collect()

    job_list = sorted(all_jobs)
    print(f"{log_p} Running Fold-{vf} FIORA-v2 + GLACIER-v3 on {len(job_list):,} unique (mol,spec) pairs...", flush=True)

    # 3a. Run Fold-k FIORA-v2
    t_f0 = time.time()
    fiora_ckpt = FI2_ROOT / f"fold{vf}" / f"fiora_posneg_v2_fold{vf}_fp16.pt"
    fiora_model = _fp1.FioraPosNegModel(
        d_model=256, d_edge=64, n_heads=8, d_ff=768, n_gnn_layers=8, n_comp_layers=3, dropout=0.08
    ).to(device)
    fck = torch.load(str(fiora_ckpt), map_location="cpu", weights_only=True)
    fiora_model.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in fck["state_dict"].items()}, strict=True)
    fi_cache = run_fiora_jobs(fiora_model, job_list, device, bs=64)
    del fiora_model, fck
    torch.cuda.empty_cache()
    print(f"{log_p} FIORA-v2 cached {len(fi_cache):,} spectra in {time.time()-t_f0:.1f}s", flush=True)

    # 3b. Run Fold-k GLACIER-v3
    t_g0 = time.time()
    gl_runner = _tg.setup_glacier_env()
    gl_pkg = str(ROOT / "external" / "forward_models" / "ahmedberatozer_casmi26-glacier")
    gl_ckpt = GL3_ROOT / f"fold{vf}" / f"ace_v13_glacier_contr_fold{vf}_fp16.pt"
    gl_log = gl_runner.Log(quiet=True)
    gl_model = gl_runner.load_model(gl_pkg, device, gl_log, ckpt=str(gl_ckpt))
    gl_hp = torch.load(str(gl_ckpt), map_location="cpu", weights_only=True)["hyper_parameters"]
    gl_cache = run_glacier_jobs(gl_model, gl_runner, job_list, gl_hp, device, n_workers=8)
    del gl_model
    torch.cuda.empty_cache()
    print(f"{log_p} GLACIER-v3 cached {len(gl_cache):,} spectra in {time.time()-t_g0:.1f}s", flush=True)

    # 4. Pack train queries & pre-align validation panels ONCE!
    train_packed = pack_query_group_with_caches(train_groups_raw, gl_cache, fi_cache)
    val_neg_a = align_val_pack_once(pack_query_group_with_caches(vg_neg_g, gl_cache, fi_cache), device)
    val_na_a = align_val_pack_once(pack_query_group_with_caches(vg_na_g, gl_cache, fi_cache), device)
    val_pos_a = align_val_pack_once(pack_query_group_with_caches(vg_pos_g, gl_cache, fi_cache), device)
    val_tt_a = align_val_pack_once(pack_query_group_with_caches(vg_tt_g, gl_cache, fi_cache), device)
    val_enp_a = align_val_pack_once(pack_query_group_with_caches(vg_enp_g, gl_cache, fi_cache), device)
    del gl_cache, fi_cache, train_groups_raw
    gc.collect()

    b_neg = _base_dual_mrr(val_neg_a)
    b_na = _base_dual_mrr(val_na_a)
    b_pos = _base_dual_mrr(val_pos_a)
    b_tt = _base_dual_mrr(val_tt_a)
    b_enp = _base_dual_mrr(val_enp_a)
    b50_comp = round(0.55 * b_neg[2] + 0.25 * b_na[2] + 0.20 * b_pos[2], 5)
    b50_sel = round(0.60 * b50_comp + 0.40 * b_tt[2], 5)
    print(
        f"{log_p} [Base GL3 / FI2 / 50-50] sel50={b50_sel:.5f} | comp50={b50_comp:.5f} "
        f"(neg={b_neg}, na={b_na}, pos={b_pos}) | tt={b_tt} | [blind enp={b_enp}]",
        flush=True,
    )

    # 5. Train AceDualPhysSetX with EMA + AdamW + realistic OOF noise!
    n_heads = 8 if (d_model % 8 == 0) else 6
    model = AceDualPhysSetX(d_model=d_model, n_heads=n_heads, dropout=0.16).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    print(f"{log_p} AceDualPhysSetX params={n_params:,} (~{n_params*2/1e6:.2f} MB FP16) | train_q={len(train_packed)}", flush=True)

    q_per_step = 8
    steps_per_ep = max(1, len(train_packed) // q_per_step)
    total_steps = epochs * steps_per_ep
    warmup_steps = max(1, total_steps // 10)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-2, betas=(0.9, 0.98), fused=True)
    def lr_lambda(st: int) -> float:
        if st < warmup_steps:
            return float(st + 1) / float(warmup_steps)
        prog = (st - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    ckpt_path = out_dir / f"ace_v15_dualphys_setx_fold{vf}_fp16.pt"
    preds_path = out_dir / f"val_preds_ace_v15_dualphys_fold{vf}.pkl"
    best_sel = -1.0
    best_ep = 0
    best_sd = None
    global_step = 0
    history = []

    for ep in range(1, epochs + 1):
        t_ep = time.time()
        model.train()
        order = list(range(len(train_packed)))
        py_rng.shuffle(order)
        acc_loss = acc_r1 = 0.0
        n_q = 0

        for s0 in range(0, len(order) - q_per_step + 1, q_per_step):
            opt.zero_grad(set_to_none=True)
            losses = []
            for qi in order[s0 : s0 + q_per_step]:
                q = train_packed[qi]
                K = q["n_cands"]
                perm = list(range(K))
                py_rng.shuffle(perm)
                tgt = perm.index(0)
                perm_idx = np.array(perm, dtype=np.int64)

                sp_gpu = []
                for s in q["specs"]:
                    pf, pm, gf, gh, fh = align_dual_physics_gpu(
                        torch.from_numpy(s["gl_mz"][perm_idx]).to(device),
                        torch.from_numpy(s["gl_p"][perm_idx]).to(device),
                        torch.from_numpy(s["has_gl"][perm_idx]).to(device),
                        torch.from_numpy(s["fi_mz"][perm_idx]).to(device),
                        torch.from_numpy(s["fi_p"][perm_idx]).to(device),
                        torch.from_numpy(s["has_fi"][perm_idx]).to(device),
                        torch.from_numpy(s["q_mz"]).to(device),
                        torch.from_numpy(s["q_int"]).to(device),
                        s["prec_mz"],
                        augment=True,
                    )
                    sp_gpu.append({
                        "peak_feats": pf, "peak_mask": pm, "glob_feats": gf,
                        "gl_hyb": gh, "fi_hyb": fh,
                        "ad_id": torch.tensor(s["ad_id"], dtype=torch.long, device=device),
                        "adg_id": torch.tensor(s["adg_id"], dtype=torch.long, device=device),
                        "inst_id": torch.tensor(s["inst_id"], dtype=torch.long, device=device),
                        "ce": torch.tensor(s["ce"], dtype=torch.float32, device=device),
                    })
                tgt_t = torch.tensor([tgt], dtype=torch.long, device=device)
                sc_drop = (py_rng.random() < 0.35)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    final_s, spec_s = model.forward_one_query(sp_gpu, shortcut_drop=sc_drop)
                l_main = F.cross_entropy(final_s.float().unsqueeze(0), tgt_t)
                l_aux = torch.stack([F.cross_entropy(ss.float().unsqueeze(0), tgt_t) for ss in spec_s]).mean()
                losses.append(l_main + 0.25 * l_aux)
                if int(final_s.argmax().item()) == tgt:
                    acc_r1 += 1.0
                n_q += 1

            loss = torch.stack(losses).mean()
            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                global_step += 1
                _fp1.update_ema(ema_model, model, global_step, max_decay=0.992)
                acc_loss += float(loss.item())

        r_neg, _ = eval_aligned_panel(ema_model, val_neg_a, device)
        r_na, _ = eval_aligned_panel(ema_model, val_na_a, device)
        r_pos, _ = eval_aligned_panel(ema_model, val_pos_a, device)
        r_tt, _ = eval_aligned_panel(ema_model, val_tt_a, device)
        comp = round(0.55 * r_neg["mrr"] + 0.25 * r_na["mrr"] + 0.20 * r_pos["mrr"], 5)
        sel = round(0.60 * comp + 0.40 * r_tt["mrr"], 5)
        mark = ""
        if sel > best_sel:
            best_sel = sel
            best_ep = ep
            mark = " *BEST*"
            best_sd = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
        history.append({"ep": ep, "sel": sel, "comp": comp, "neg": r_neg["mrr"], "na": r_na["mrr"], "pos": r_pos["mrr"], "tt": r_tt["mrr"]})
        print(
            f"{log_p} ep {ep:02d}/{epochs:02d} | loss={acc_loss/max(steps_per_ep,1):.4f} r1={acc_r1/max(n_q,1):.4f} | "
            f"sel={sel:.5f} (b50={b50_sel:.5f}) | comp={comp:.5f} (neg={r_neg['mrr']:.4f} na={r_na['mrr']:.4f} pos={r_pos['mrr']:.4f}) | "
            f"tt={r_tt['mrr']:.5f} ({time.time()-t_ep:.1f}s){mark}",
            flush=True,
        )

    assert best_sd is not None
    ema_model.load_state_dict(best_sd, strict=True)
    ema_model.eval()

    # FP16 vs FP32 parity check
    s32_l, s16_l = [], []
    with torch.no_grad():
        for q in val_neg_a[:40]:
            sp_gpu = [
                {
                    "peak_feats": s["peak_feats"].to(device, dtype=torch.float32),
                    "peak_mask": s["peak_mask"].to(device),
                    "glob_feats": s["glob_feats"].to(device, dtype=torch.float32),
                    "gl_hyb": s["gl_hyb"].to(device, dtype=torch.float32),
                    "fi_hyb": s["fi_hyb"].to(device, dtype=torch.float32),
                    "ad_id": torch.tensor(s["ad_id"], dtype=torch.long, device=device),
                    "adg_id": torch.tensor(s["adg_id"], dtype=torch.long, device=device),
                    "inst_id": torch.tensor(s["inst_id"], dtype=torch.long, device=device),
                    "ce": torch.tensor(s["ce"], dtype=torch.float32, device=device),
                }
                for s in q["specs"]
            ]
            o32, _ = ema_model.forward_one_query(sp_gpu, shortcut_drop=False)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                o16, _ = ema_model.forward_one_query(sp_gpu, shortcut_drop=False)
            s32_l.append(o32.float().cpu().numpy())
            s16_l.append(o16.float().cpu().numpy())
    fp16_r = float(np.corrcoef(np.concatenate(s32_l), np.concatenate(s16_l))[0, 1])
    assert fp16_r > 0.9999, f"FP16 parity failed: r={fp16_r}"

    f_neg, sc_neg = eval_aligned_panel(ema_model, val_neg_a, device)
    f_na, sc_na = eval_aligned_panel(ema_model, val_na_a, device)
    f_pos, sc_pos = eval_aligned_panel(ema_model, val_pos_a, device)
    f_tt, sc_tt = eval_aligned_panel(ema_model, val_tt_a, device)
    f_enp, sc_enp = eval_aligned_panel(ema_model, val_enp_a, device, mode_map=vg_enp_modes)
    f_comp = round(0.55 * f_neg["mrr"] + 0.25 * f_na["mrr"] + 0.20 * f_pos["mrr"], 5)
    f_sel = round(0.60 * f_comp + 0.40 * f_tt["mrr"], 5)

    sz_mb = save_dualphys_fold_fp16(
        ckpt_path, ema_model, fold=vf,
        meta={
            "val_fold": vf, "best_epoch": best_ep, "sel_mrr": f_sel, "comp_mrr": f_comp,
            "fp16_vs_fp32_r": round(fp16_r, 6), "n_enveda_np_in_train": 0, "train_heldout_ik14_overlap": 0,
        },
    )
    with open(preds_path, "wb") as f:
        pickle.dump(
            {"panel_scores": {"neg_np": sc_neg, "na_k": sc_na, "pos_np": sc_pos, "timstof": sc_tt, "val_enveda_np": sc_enp}},
            f, protocol=pickle.HIGHEST_PROTOCOL,
        )
    summary = {
        "model": "Ace-DualPhysCross-SetX", "val_fold": vf, "params": n_params,
        "ckpt_size_mb": round(sz_mb, 2), "best_epoch": best_ep, "fp16_vs_fp32_r": round(fp16_r, 6),
        "base_gl3_fi2_50": {"neg": b_neg, "na": b_na, "pos": b_pos, "tt": b_tt, "enp": b_enp, "comp50": b50_comp, "sel50": b50_sel},
        "best": {"sel": f_sel, "comp": f_comp, "neg": f_neg, "na": f_na, "pos": f_pos, "tt": f_tt, "enp": f_enp},
        "elapsed_s": round(time.time() - t0, 1), "history": history,
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2))
    print(
        f"\n{log_p} DONE in {(time.time()-t0)/60:.1f}m | {sz_mb:.2f} MB | fp16_r={fp16_r:.6f} | "
        f"sel={f_sel:.5f} (b50={b50_sel:.5f}, {f_sel-b50_sel:+.5f}) | "
        f"comp={f_comp:.5f} (b50={b50_comp:.5f}, {f_comp-b50_comp:+.5f}) | "
        f"tt={f_tt['mrr']:.5f} (b50={b_tt[2]:.5f}) | blind_enp={f_enp['mrr']:.5f} (b50={b_enp[2]:.5f})",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-fold", type=int, required=True)
    ap.add_argument("--n-train-q", type=int, default=2400)
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--lr", type=float, default=3.5e-4)
    ap.add_argument("--d-model", type=int, default=192)
    args = ap.parse_args()
    train_fold(args.val_fold, n_train_q=args.n_train_q, epochs=args.epochs, lr=args.lr, d_model=args.d_model)


if __name__ == "__main__":
    main()
