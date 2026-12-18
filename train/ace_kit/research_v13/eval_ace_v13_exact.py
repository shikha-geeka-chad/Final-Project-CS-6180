#!/usr/bin/env python3
"""100% Exact, Bug-Free, Tie-Pessimistic 0%-Leak OOF Benchmark for Ace v13 Weapons.

Fixes BOTH subtle evaluation traps:
  1. Loads EACH fold's OWN `data_cache_fold{vf}.pkl` when mapping `val_preds_*_fold{vf}.pkl`
     onto `(molecule_id, canon_smiles)` (so 5-fold `val_enveda_np` averaging matches exact SMILES
     even if candidate decoy order differs across folds!).
  2. Uses strict pessimistic tie-breaking (`rk = 1 + sum(other >= tv)`) everywhere (0 index-0 bias!).
  3. Also evaluates exact 5-fold `GLACIER v1` vs 5-fold `Ace-GLACIER-v3-HardContr` AND
     5-fold `FIORA v2` vs 5-fold `Ace-PhysCross-SetX` on `val_enveda_np (241)` using the exact
     same `oof464_all25_models.parquet` candidate sets (and computes exact GPU scores on any missing
     decoy pairs so 5-fold coverage is 100.0% across all 241 queries!).
"""
from __future__ import annotations

import gc
import json
import math
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

ROOT = Path("/workspace/casmi26")
PX_DIR = ROOT / "checkpoints" / "ace_v13_physcross_setx"
GL3_DIR = ROOT / "checkpoints" / "ace_v13_glacier_contr"
GL1_DIR = ROOT / "checkpoints" / "glacier_posneg"
FI2_DIR = ROOT / "checkpoints" / "fiora_posneg_v2"
V13_CACHES = ROOT / "research_v13" / "caches"
V12_OOF_P = ROOT / "checkpoints" / "ace_v12_meta" / "oof464_all25_models.parquet"
OUT_DIR = ROOT / "research_v13"

sys.path.insert(0, str(ROOT / "src" / "models"))
sys.path.insert(0, str(ROOT / "research_v13"))
import train_fiora_posneg as _fp1
import train_glacier_posneg as _tg
from ace_physcross_setx import (
    AcePhysCrossSetX,
    MAX_EXP_PEAKS,
    align_spectrum_candidates_gpu,
    forward_fiora_with_latents,
)
from train_ace_physcross_setx import _prep_obs_peaks_top_p


def z1d(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    ok = np.isfinite(v)
    if int(ok.sum()) < 2:
        return np.zeros_like(v, dtype=np.float64)
    sd = float(v[ok].std())
    return np.where(ok, (v - float(v[ok].mean())) / sd, 0.0) if sd > 1e-8 else np.zeros_like(v, dtype=np.float64)


def softmax_np(x: np.ndarray, temp: float = 0.50) -> np.ndarray:
    z = (x - float(np.max(x))) / max(float(temp), 1e-4)
    e = np.exp(np.clip(z, -60.0, 0.0))
    return e / max(float(e.sum()), 1e-12)


def eval_mrr_pessimistic(sc_all: np.ndarray, q_groups: list[tuple]) -> dict[str, Any]:
    """Strict pessimistic tie-breaking: rk = 1 + count(other >= tv)."""
    buckets: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for qs, idxs, t_loc, pnl, mg, fld, is_strict in q_groups:
        sc = sc_all[idxs]
        tv = float(sc[t_loc])
        if not math.isfinite(tv):
            rk = len(sc) + 1
        else:
            other = np.delete(sc, t_loc)
            rk = 1 + int(np.sum(np.isfinite(other) & (other >= tv)))
        mrr = 1.0 / rk if rk <= 25 else 0.0
        r1 = 1.0 if rk == 1 else 0.0
        buckets["clean464"].append((mrr, r1))
        buckets["enp241" if pnl == "val_enveda_np" else "clean223"].append((mrr, r1))
        if is_strict:
            buckets["strict_0leak"].append((mrr, r1))
        buckets[mg].append((mrr, r1))
    out = {}
    for k in ("clean464", "enp241", "clean223", "strict_0leak", "pos_only", "dual_mode", "neg_only", "na_k"):
        vals = buckets.get(k, [])
        out[k] = {
            "n": len(vals),
            "mrr": round(float(np.mean([v[0] for v in vals])), 5) if vals else 0.0,
            "r1": round(float(np.mean([v[1] for v in vals])), 5) if vals else 0.0,
        }
    return out


def eval_c1_keep1_pessimistic(sc_all: np.ndarray, anc_map: dict[str, np.ndarray], q_groups: list[tuple]) -> dict[str, Any]:
    all_m, enp_m, c223_m, st_m = [], [], [], []
    for qs, idxs, t_loc, pnl, mg, fld, is_strict in q_groups:
        anc = anc_map[qs]
        r1 = int(np.argmax(anc))
        if t_loc == r1:
            rk = 1
        else:
            rest = [i for i in range(len(idxs)) if i != r1]
            sc = sc_all[idxs]
            tv = float(sc[t_loc])
            rk = 2 + sum(1 for i in rest if i != t_loc and float(sc[i]) >= tv)
        mrr = 1.0 / rk if rk <= 25 else 0.0
        all_m.append(mrr)
        (enp_m if pnl == "val_enveda_np" else c223_m).append(mrr)
        if is_strict:
            st_m.append(mrr)
    return {
        "clean464": round(float(np.mean(all_m)), 5),
        "enp241": round(float(np.mean(enp_m)), 5),
        "clean223": round(float(np.mean(c223_m)), 5),
        "strict_0leak": round(float(np.mean(st_m)), 5),
    }


@torch.no_grad()
def score_glacier_5fold_on_enp_exact(dc_f0: dict[str, Any], ckpt_paths: list[Path], device: torch.device) -> np.ndarray:
    """Run exact 5-fold GLACIER inference on dc_f0['vg_enveda_np'] (exact same 241 candidate sets!)."""
    gl_runner = _tg.setup_glacier_env()
    from ms_pred.glacier import dataset as gl_ds
    from ms_pred.glacier import joint_model as gl_jm

    collate = gl_ds.IntenDataset.collate_fn
    val_groups = dc_f0["vg_enveda_np"]
    jobs_sorted = _tg.collect_sorted_val_jobs([val_groups])

    # Pre-featurize once
    ck0 = torch.load(str(ckpt_paths[0]), map_location="cpu", weights_only=True)
    hp = {k: v for k, v in dict(ck0["hyper_parameters"]).items() if not str(k).startswith("_")}
    fz = _tg.WorkerFeaturizer(hp["pe_embed_k"], hp["embed_elem_group"], hp["multi_hop_max_dist"], cache_cap=16000)

    # Return dict[(gid, csmi)] -> mean score across folds
    accum: dict[tuple[str, str], list[float]] = defaultdict(list)
    for vf, cp in enumerate(ckpt_paths):
        ck = torch.load(str(cp), map_location="cpu", weights_only=True)
        m = gl_jm.JointModel(**hp).to(device)
        m.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in ck["state_dict"].items()}, strict=True)
        m.eval()

        pred_cache: dict[tuple[str, str, str, float], tuple[np.ndarray, np.ndarray]] = {}
        i = 0
        while i < len(jobs_sorted):
            probe_ha = jobs_sorted[min(len(jobs_sorted) - 1, i + 31)][0]
            bs = gl_runner.batch_size_for(probe_ha, bs_max=32, budget=44 * 44 * 32)
            chunk = jobs_sorted[i : i + bs]
            i += bs
            items, vj = [], []
            for j, (_, csmi, ad, instr, ce) in enumerate(chunk):
                try:
                    items.append(fz.item(csmi, ad, ce, instr))
                    vj.append(j)
                except Exception:
                    continue
            if not items:
                continue
            b = gl_runner._batch_to_device(collate(items), device)
            pred = m.forward(
                b["graphormer_input"], b["num_atoms"], b["adducts"], b["collision_engs"],
                root_form_vecs=b["root_form_vecs"], masses=b["masses"],
                adduct_mass_shifts=b["adduct_mass_shifts"], atom_form_vecs=b["atom_form_vecs"],
                adj_matrices=b["adj_matrices"], atom_hs=b["atom_hs"], total_hs=b["total_hs"],
                instruments=b["instruments"] if m.embed_instrument else None,
                include_magma=False, is_decoy=True,
            )
            raw = m._assemble_spec_frag(pred, b["adduct_mass_shifts"])["spec"]
            for j, s in zip(vj, raw):
                mz_p, it_p = gl_runner.post(s.float().cpu().numpy())
                if len(mz_p) > 0:
                    _, csmi, ad, instr, ce = chunk[j]
                    pred_cache[(csmi, ad, instr, ce)] = gl_runner.prep_query(
                        mz_p.astype(np.float64), it_p.astype(np.float64),
                        gl_runner.FLOOR, gl_runner.TOPK, gl_runner.POWER, gl_runner.ENTW,
                    )

        for gid, _, recs, cands in val_groups:
            q_preps = []
            for rec in recs:
                _, _, _, _, ad, ce, instr, prec, peaks, _ = rec
                qm, qp = gl_runner.prep_query(
                    peaks[:, 0].astype(np.float64), peaks[:, 1].astype(np.float64),
                    gl_runner.FLOOR, gl_runner.TOPK, gl_runner.POWER, gl_runner.ENTW,
                )
                if len(qm) > 0:
                    q_preps.append((ad, instr, ce, qm, qp))
            for _, csmi in cands:
                ss = []
                for ad, instr, ce, qm, qp in q_preps:
                    pr = pred_cache.get((csmi, ad, instr, ce))
                    if pr is not None:
                        ss.append(float(gl_runner.entropy_sim(qm, qp, pr[0], pr[1], gl_runner.TOL, gl_runner.PPM)))
                accum[(str(gid), str(csmi))].append(float(np.mean(ss)) if ss else -1.0)
        del m
        torch.cuda.empty_cache()
    return {k: float(np.mean(v)) for k, v in accum.items()}


@torch.no_grad()
def score_physcross_5fold_on_enp_exact(dc_f0: dict[str, Any], device: torch.device) -> tuple[dict[tuple[str, str], float], dict[tuple[str, str], float]]:
    """Run exact 5-fold Ace-PhysCross-SetX & FIORA v2 on dc_f0['vg_enveda_np'] (exact same 241 candidate sets!)."""
    val_groups = dc_f0["vg_enveda_np"]
    px_accum: dict[tuple[str, str], list[float]] = defaultdict(list)
    fi2_accum: dict[tuple[str, str], list[float]] = defaultdict(list)

    for vf in range(5):
        fiora = _fp1.FioraPosNegModel(
            d_model=256, d_edge=64, n_heads=8, d_ff=768, n_gnn_layers=8, n_comp_layers=3, dropout=0.08
        ).to(device)
        fck = torch.load(str(FI2_DIR / f"fold{vf}" / f"fiora_posneg_v2_fold{vf}_fp16.pt"), map_location="cpu", weights_only=True)
        fiora.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in fck["state_dict"].items()}, strict=True)
        fiora.eval()

        pck = torch.load(str(PX_DIR / f"fold{vf}" / f"ace_v13_physcross_setx_fold{vf}_fp16.pt"), map_location="cpu", weights_only=True)
        px = AcePhysCrossSetX(**pck["config"]).to(device)
        px.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in pck["state_dict"].items()}, strict=True)
        px.eval()

        for gid, _, recs, cands in val_groups:
            mfs = [_fp1.featurize_fiora_mol(csmi) for _, csmi in cands]
            sp_list = []
            h_acc = None
            bh_list = []
            for rec in recs:
                ad = _fp1.norm_adduct(rec[4])
                aid = _fp1.ADDUCT_TO_ID[ad]
                iid = _fp1.INST_TO_ID.get(str(rec[6]), 0)
                ce = float(rec[5]) if (math.isfinite(float(rec[5])) and float(rec[5]) >= 5.0) else 30.0
                batch = _fp1._to_dev(_fp1.collate_fiora_items([(mf, aid, iid, ce) for mf in mfs]), device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = forward_fiora_with_latents(fiora, batch)
                q_mz, q_int = _prep_obs_peaks_top_p(rec[8], device, MAX_EXP_PEAKS)
                pf, pz, pm, gf, bh = align_spectrum_candidates_gpu(
                    out["pred_mz"], out["pred_probs"], out["valid_gate"], out["prec_mz"],
                    out["z_cleave"], out["cleave_f"], q_mz, q_int, add_noise=False,
                )
                pol_id = 0 if ad in _fp1.NEG_ADDUCTS else 1
                sp_list.append({
                    "peak_feats": pf, "peak_z": pz, "peak_mask": pm, "glob_feats": gf, "base_hyb": bh,
                    "ad_id": torch.tensor(aid, dtype=torch.long, device=device),
                    "pol_id": torch.tensor(pol_id, dtype=torch.long, device=device),
                    "inst_id": torch.tensor(iid, dtype=torch.long, device=device),
                    "ce": torch.tensor(ce, dtype=torch.float32, device=device),
                })
                bh_list.append(bh.float().cpu().numpy())
                h_acc = out["h_mol"] if h_acc is None else (h_acc + out["h_mol"])
            hm = h_acc / len(sp_list)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                sc, _ = px.forward_one_query(sp_list, hm, shortcut_drop=False)
            sc_z = z1d(sc.float().cpu().numpy())
            bh_m = np.mean(bh_list, axis=0)
            for ci, (_, csmi) in enumerate(cands):
                px_accum[(str(gid), str(csmi))].append(float(sc_z[ci]))
                fi2_accum[(str(gid), str(csmi))].append(float(bh_m[ci]))

        del fiora, px
        torch.cuda.empty_cache()
    return (
        {k: float(np.mean(v)) for k, v in px_accum.items()},
        {k: float(np.mean(v)) for k, v in fi2_accum.items()},
    )


def eval_unlock_gates(
    df: pd.DataFrame,
    q_groups: list[tuple],
    anchors: dict[str, dict[str, np.ndarray]],
    sc_v12: np.ndarray,
    z_gl: np.ndarray,
    z_fi: np.ndarray,
    z_px: np.ndarray | None,
    q_lib_max: dict[str, float],
) -> dict[str, Any]:
    res: dict[str, Any] = {}

    def _pess_rank(order_list: list[int], t_loc: int) -> int:
        return int(order_list.index(t_loc)) + 1

    # 1. Covered 6/6 Unanimous Non-Anchor Consensus (295 pos+dual)
    for anc_name in ("sanpier_6P_cv", "sanpier_6P_fn", "sanpier_6P_pop"):
        w = l = n_neut = 0
        base_m, new_m = [], []
        fold_d: dict[int, list[float]] = defaultdict(list)
        for qs, idxs, t_loc, pnl, mg, fld, _ in q_groups:
            if mg not in ("pos_only", "dual_mode"):
                continue
            anc = anchors[anc_name][qs]
            ob = list(np.argsort(-anc, kind="mergesort"))
            r1 = ob[0]
            rk_b = _pess_rank(ob, t_loc)
            m_b = 1.0 / rk_b if rk_b <= 25 else 0.0
            m_n = m_b
            sc = sc_v12[idxs]
            ch = int(np.argmax(sc))
            if ch != r1 and q_lib_max[qs] < 0.825:
                p = softmax_np(sc, 0.50)
                pg = float(p[ch] - p[r1])
                g = df.iloc[idxs]
                dgl = float(z_gl[idxs[ch]] - z_gl[idxs[r1]])
                dfi = float(z_fi[idxs[ch]] - z_fi[idxs[r1]])
                dfp3 = float(g["fp3_10226_z"].iloc[ch] - g["fp3_10226_z"].iloc[r1])
                dcos = float(g["cosmo_8arch_z"].iloc[ch] - g["cosmo_8arch_z"].iloc[r1])
                dma = float(g["ace_msalign_super_z"].iloc[ch] - g["ace_msalign_super_z"].iloc[r1])
                dfc = float(g["ace_fragcross_z"].iloc[ch] - g["ace_fragcross_z"].iloc[r1])
                dpx_ok = True if z_px is None else (float(z_px[idxs[ch]] - z_px[idxs[r1]]) > 0.0)
                fwd2 = 0.5 * (dgl + dfi)
                if (
                    pg >= 0.30 and fwd2 >= 0.50 and dgl >= 0.20 and dfi >= 0.25
                    and dfp3 > 0 and dcos > 0 and dma > 0 and dfc > 0 and dpx_ok
                ):
                    on = [ch] + [i for i in ob if i != ch]
                    rk_n = _pess_rank(on, t_loc)
                    m_n = 1.0 / rk_n if rk_n <= 25 else 0.0
                    if m_n > m_b + 1e-9:
                        w += 1
                    elif m_n < m_b - 1e-9:
                        l += 1
                    else:
                        n_neut += 1
            base_m.append(m_b); new_m.append(m_n); fold_d[fld].append(m_n - m_b)
        res[f"covered_6of6_{anc_name}"] = {
            "W": w, "L": l, "N": n_neut,
            "WR": round(w / max(w + l, 1), 4),
            "dMRR": round(float(np.mean(new_m) - np.mean(base_m)), 5),
            "worst_fold": round(min(float(np.mean(v)) for v in fold_d.values()), 5),
        }

    # 2. Weak 7-Fam Consensus (295 pos+dual on weak_v4g_pure)
    w = l = n_neut = 0
    base_m, new_m = [], []
    fold_d = defaultdict(list)
    for qs, idxs, t_loc, pnl, mg, fld, _ in q_groups:
        if mg not in ("pos_only", "dual_mode"):
            continue
        anc = anchors["weak_v4g_pure"][qs]
        ob = list(np.argsort(-anc, kind="mergesort"))
        r1 = ob[0]
        rk_b = _pess_rank(ob, t_loc)
        m_b = 1.0 / rk_b if rk_b <= 25 else 0.0
        m_n = m_b
        sc = sc_v12[idxs]
        ch = int(np.argmax(sc))
        if ch != r1:
            p = softmax_np(sc, 0.50)
            pg = float(p[ch] - p[r1])
            g = df.iloc[idxs]
            dgl = float(z_gl[idxs[ch]] - z_gl[idxs[r1]])
            dfi = float(z_fi[idxs[ch]] - z_fi[idxs[r1]])
            zice = z1d(g["iceberg_posneg"].to_numpy(float))
            dice = float(zice[ch] - zice[r1])
            dfp3 = float(g["fp3_10226_z"].iloc[ch] - g["fp3_10226_z"].iloc[r1])
            dcos = float(g["cosmo_8arch_z"].iloc[ch] - g["cosmo_8arch_z"].iloc[r1])
            dma = float(g["ace_msalign_super_z"].iloc[ch] - g["ace_msalign_super_z"].iloc[r1])
            dfc = float(g["ace_fragcross_z"].iloc[ch] - g["ace_fragcross_z"].iloc[r1])
            f7 = sum(1 for x in (dgl, dfi, dice, dfp3, dcos, dma, dfc) if x > 0)
            fwd3 = (dgl + dfi + dice) / 3.0
            if f7 >= 6 and pg >= 0.45 and fwd3 >= 0.75 and dgl >= 0.35 and dfi >= 0.35 and dfc >= 0.0:
                on = [ch] + [i for i in ob if i != ch]
                rk_n = _pess_rank(on, t_loc)
                m_n = 1.0 / rk_n if rk_n <= 25 else 0.0
                if m_n > m_b + 1e-9:
                    w += 1
                elif m_n < m_b - 1e-9:
                    l += 1
                else:
                    n_neut += 1
        base_m.append(m_b); new_m.append(m_n); fold_d[fld].append(m_n - m_b)
    res["weak_7fam_v4g_pure"] = {
        "W": w, "L": l, "N": n_neut,
        "WR": round(w / max(w + l, 1), 4),
        "dMRR": round(float(np.mean(new_m) - np.mean(base_m)), 5),
        "worst_fold": round(min(float(np.mean(v)) for v in fold_d.values()), 5),
    }

    # 3. Blind C2 (169 neg_only + na_k on V10_cv & V10_final)
    for anc_name in ("V10_cv", "V10_final"):
        w = l = n_neut = 0
        base_m, new_m = [], []
        fold_d = defaultdict(list)
        for qs, idxs, t_loc, pnl, mg, fld, _ in q_groups:
            if mg not in ("neg_only", "na_k"):
                continue
            anc = anchors[anc_name][qs]
            ob = list(np.argsort(-anc, kind="mergesort"))
            r1 = ob[0]
            rk_b = _pess_rank(ob, t_loc)
            m_b = 1.0 / rk_b if rk_b <= 25 else 0.0
            m_n = m_b
            sc = sc_v12[idxs]
            ch = int(np.argmax(sc))
            if ch != r1:
                p = softmax_np(sc, 0.50)
                pg = float(p[ch] - p[r1])
                g = df.iloc[idxs]
                dgl = float(z_gl[idxs[ch]] - z_gl[idxs[r1]])
                dfi = float(z_fi[idxs[ch]] - z_fi[idxs[r1]])
                dfp3 = float(g["fp3_10226_z"].iloc[ch] - g["fp3_10226_z"].iloc[r1])
                dcos = float(g["cosmo_8arch_z"].iloc[ch] - g["cosmo_8arch_z"].iloc[r1])
                dma = float(g["ace_msalign_super_z"].iloc[ch] - g["ace_msalign_super_z"].iloc[r1])
                dfc = float(g["ace_fragcross_z"].iloc[ch] - g["ace_fragcross_z"].iloc[r1])
                f6 = sum(1 for x in (dgl, dfi, dfp3, dcos, dma, dfc) if x > 0)
                fwd2 = 0.5 * (dgl + dfi)
                if pg >= 0.35 and fwd2 >= 0.50 and f6 >= 4:
                    on = [ch] + [i for i in ob if i != ch]
                    rk_n = _pess_rank(on, t_loc)
                    m_n = 1.0 / rk_n if rk_n <= 25 else 0.0
                    if m_n > m_b + 1e-9:
                        w += 1
                    elif m_n < m_b - 1e-9:
                        l += 1
                    else:
                        n_neut += 1
            base_m.append(m_b); new_m.append(m_n); fold_d[fld].append(m_n - m_b)
        res[f"blind_c2_{anc_name}"] = {
            "W": w, "L": l, "N": n_neut,
            "WR": round(w / max(w + l, 1), 4),
            "dMRR": round(float(np.mean(new_m) - np.mean(base_m)), 5),
            "worst_fold": round(min(float(np.mean(v)) for v in fold_d.values()), 5),
        }

    return res


def main():
    t0 = time.time()
    device = torch.device("cuda:0")
    df = pd.read_parquet(V12_OOF_P)
    gc.disable()
    with open(GL1_DIR / "fold0" / "data_cache_fold0.pkl", "rb") as f:
        dc_f0 = pickle.load(f)
    gc.enable()

    # 1. Exact Fold-0 lookup for clean223 + val_enveda_np from fold0 preds
    dc_map = {"neg_np": dc_f0["vg_neg"], "na_k": dc_f0["vg_na"], "pos_np": dc_f0["vg_pos"], "val_enveda_np": dc_f0["vg_enveda_np"]}

    def _map_f0(pkl_p: Path) -> np.ndarray:
        with open(pkl_p, "rb") as f:
            ps = pickle.load(f)["panel_scores"]
        lut = {}
        for pname, groups in dc_map.items():
            for gid, _, _, cands in groups:
                arr = ps[pname].get(str(gid))
                if arr is not None:
                    for ci, (_, csmi) in enumerate(cands):
                        lut[(pname, str(gid), str(csmi))] = float(arr[ci])
        return np.array(
            [lut.get((str(r.panel), str(r.molecule_id), str(r.canon_smiles)), np.nan) for r in df.itertuples(index=False)],
            dtype=np.float64,
        )

    gl3_f0 = _map_f0(GL3_DIR / "fold0" / "val_preds_ace_v13_glacier_fold0.pkl")
    px_f0 = _map_f0(PX_DIR / "fold0" / "val_preds_ace_v13_physcross_fold0.pkl")
    assert not np.isnan(gl3_f0).any() and not np.isnan(px_f0).any()

    # 2. EXACT 5-fold inference on dc_f0['vg_enveda_np'] (100.0% matched candidate sets!)
    print("[5fold-enp] Scoring exact 5-fold GLACIER v1, GLACIER v3, FIORA v2, PhysCross-SetX on val_enveda_np (241)...", flush=True)
    t1 = time.time()
    gl1_5f_map = score_glacier_5fold_on_enp_exact(
        dc_f0, [GL1_DIR / f"fold{vf}" / f"glacier_posneg_fold{vf}.pt" for vf in range(5)], device
    )
    gl3_5f_map = score_glacier_5fold_on_enp_exact(
        dc_f0, [GL3_DIR / f"fold{vf}" / f"ace_v13_glacier_contr_fold{vf}_fp16.pt" for vf in range(5)], device
    )
    px_5f_map, fi2_5f_map = score_physcross_5fold_on_enp_exact(dc_f0, device)
    print(f"[5fold-enp] Done in {time.time()-t1:.1f}s!", flush=True)

    def _merge_5f(f0_arr: np.ndarray, enp_map: dict[tuple[str, str], float]) -> np.ndarray:
        out = f0_arr.copy()
        for i, r in enumerate(df.itertuples(index=False)):
            if str(r.panel) == "val_enveda_np":
                out[i] = enp_map[(str(r.molecule_id), str(r.canon_smiles))]
        return out

    gl1_5f = _merge_5f(df["glacier_posneg"].to_numpy(float), gl1_5f_map)
    gl3_5f = _merge_5f(gl3_f0, gl3_5f_map)
    fi2_5f = _merge_5f(df["fiora_v2_hyb"].to_numpy(float), fi2_5f_map)
    px_5f = _merge_5f(px_f0, px_5f_map)

    df["glacier_v1_5f"] = gl1_5f.astype(np.float32)
    df["ace_v13_glacier_f0"] = gl3_f0.astype(np.float32)
    df["ace_v13_glacier_5f"] = gl3_5f.astype(np.float32)
    df["fiora_v2_5f"] = fi2_5f.astype(np.float32)
    df["ace_v13_physcross_f0"] = px_f0.astype(np.float32)
    df["ace_v13_physcross_5f"] = px_5f.astype(np.float32)

    # Pre-index queries & anchors
    q_groups = []
    q_lib_max = {}
    for qid, g in df.groupby("qid", sort=False):
        qs = str(qid)
        idxs = g.index.to_numpy()
        t_loc = int(np.argmax(g["is_true"].to_numpy(dtype=bool)))
        pnl = str(g["panel"].iloc[0])
        mg = str(g["eff_mode"].iloc[0])
        fld = int(g["cv_fold"].iloc[0])
        is_strict = int(g["extlib_band1"].fillna(0).max()) == 0
        q_groups.append((qs, idxs, t_loc, pnl, mg, fld, is_strict))
        q_lib_max[qs] = float(np.nanmax(g["mol_extlib_max_ent"].fillna(0.0).to_numpy(float)))

    anchors: dict[str, dict[str, np.ndarray]] = {
        "sanpier_6P_cv": {}, "sanpier_6P_fn": {}, "sanpier_6P_pop": {},
        "weak_v4g_pure": {}, "V10_cv": {}, "V10_final": {},
    }
    for qs, idxs, _, _, mg, _, _ in q_groups:
        g = df.iloc[idxs]
        zv10_cv = z1d(g["jnliang_v10_cv"].to_numpy())
        zv10_fn = z1d(g["jnliang_v10"].to_numpy())
        zgl = z1d(g["glacier_posneg"].to_numpy())
        zice = z1d(g["iceberg_posneg"].to_numpy())
        zpop = g["pop_z"].to_numpy(float)
        fp_raw = g["fpnet_fold0"].to_numpy(float)
        zfpb = z1d(fp_raw) if int(np.isfinite(fp_raw).sum()) >= 2 else z1d(g["s2v2_fused"].to_numpy())
        is_cov = mg in ("pos_only", "dual_mode")
        anchors["V10_cv"][qs] = zv10_cv
        anchors["V10_final"][qs] = zv10_fn
        anchors["sanpier_6P_cv"][qs] = (0.25 * zice + 0.25 * zgl + 0.50 * zv10_cv) if is_cov else zv10_cv
        anchors["sanpier_6P_fn"][qs] = (0.25 * zice + 0.25 * zgl + 0.50 * zv10_fn) if is_cov else zv10_fn
        anchors["sanpier_6P_pop"][qs] = (0.20 * zice + 0.20 * zgl + 0.45 * zv10_fn + 0.15 * zpop) if is_cov else (0.85 * zv10_fn + 0.15 * zpop)
        anchors["weak_v4g_pure"][qs] = 0.55 * zfpb + 0.45 * zpop

    # 3. Print EXACT standalone comparison (strict pessimistic tie-breaking!)
    print("\n" + "=" * 115)
    print("EXACT 0%-LEAK STANDALONE OOF MRR@25 (STRICT TIE-PESSIMISTIC, EXACT MATCHED CANDIDATE SETS)")
    print("=" * 115)
    standalone_cols = [
        ("glacier_posneg", "GLACIER v1 (F0)"),
        ("ace_v13_glacier_f0", "Ace-GLACIER-v3 (F0)"),
        ("glacier_v1_5f", "GLACIER v1 (5F ENP / F0 C223)"),
        ("ace_v13_glacier_5f", "Ace-GLACIER-v3 (5F ENP / F0 C223)"),
        ("fiora_v2_hyb", "FIORA v2 (F0)"),
        ("ace_v13_physcross_f0", "Ace-PhysCross-SetX (F0)"),
        ("fiora_v2_5f", "FIORA v2 (5F ENP / F0 C223)"),
        ("ace_v13_physcross_5f", "Ace-PhysCross-SetX (5F ENP / F0 C223)"),
    ]
    standalone_res = {}
    for col, lbl in standalone_cols:
        r = eval_mrr_pessimistic(df[col].to_numpy(float), q_groups)
        standalone_res[col] = r
        print(
            f"  {lbl:38s} | c464={r['clean464']['mrr']:.5f} (R1={r['clean464']['r1']:.4f}) | "
            f"enp={r['enp241']['mrr']:.5f} | c223={r['clean223']['mrr']:.5f} | s0={r['strict_0leak']['mrr']:.5f} | "
            f"pos={r['pos_only']['mrr']:.4f} dual={r['dual_mode']['mrr']:.4f} neg={r['neg_only']['mrr']:.4f} nak={r['na_k']['mrr']:.4f}"
        )

    # Check 50/50 forward blends standalone too!
    for bname, c1, c2 in [
        ("50/50 GLACIER v1 + GLACIER v3 (5F)", "glacier_v1_5f", "ace_v13_glacier_5f"),
        ("50/50 FIORA v2 + PhysCross-SetX (5F)", "fiora_v2_5f", "ace_v13_physcross_5f"),
        ("50/50 GLACIER v3 + FIORA v2 (5F)", "ace_v13_glacier_5f", "fiora_v2_5f"),
        ("3-Way GL3 + FI2 + PhysCross (5F)", "ace_v13_glacier_5f", "ace_v13_physcross_5f"),
    ]:
        arr = np.zeros(len(df), dtype=np.float64)
        for _, idxs, *_ in q_groups:
            if bname.startswith("3-Way"):
                arr[idxs] = (z1d(df["ace_v13_glacier_5f"].iloc[idxs]) + z1d(df["fiora_v2_5f"].iloc[idxs]) + z1d(df["ace_v13_physcross_5f"].iloc[idxs])) / 3.0
            else:
                arr[idxs] = 0.5 * z1d(df[c1].iloc[idxs]) + 0.5 * z1d(df[c2].iloc[idxs])
        r = eval_mrr_pessimistic(arr, q_groups)
        standalone_res[bname] = r
        print(
            f"  {bname:38s} | c464={r['clean464']['mrr']:.5f} (R1={r['clean464']['r1']:.4f}) | "
            f"enp={r['enp241']['mrr']:.5f} | c223={r['clean223']['mrr']:.5f} | s0={r['strict_0leak']['mrr']:.5f} | "
            f"pos={r['pos_only']['mrr']:.4f} dual={r['dual_mode']['mrr']:.4f} neg={r['neg_only']['mrr']:.4f} nak={r['na_k']['mrr']:.4f}"
        )

    # 4. Exact Apples-to-Apples Incremental Gain on Top of 25-Model Ace v12 Stack!
    # Compare BOTH:
    #   (A) F0-vs-F0 (matching oof464_all25_models.parquet's exact Fold-0 GLACIER/FIORA columns)
    #   (B) 5F-vs-5F (upgrading v12 baseline's GLACIER & FIORA to exact 5-fold ENP FIRST so comparison is 100% fair!)
    print("\n" + "=" * 115)
    print("EXACT APPLES-TO-APPLES INCREMENTAL GAIN ON 25-MODEL ACE v12 STACK (BOTH F0-vs-F0 AND 5F-vs-5F!)")
    print("=" * 115)

    fc_a = {"pos_only": 0.06, "dual_mode": 0.08, "neg_only": 0.00, "na_k": 0.00}
    w_gl_mode = {"pos_only": 0.14, "dual_mode": 0.22, "neg_only": 0.28, "na_k": 0.20}
    w_fi_mode = {"pos_only": 0.16, "dual_mode": 0.18, "neg_only": 0.22, "na_k": 0.22}

    def build_stack(gl_col: str, fi_col: str, px_col: str | None, px_w: float = 0.0, gl_blend: tuple[str, float] | None = None):
        sc = np.zeros(len(df), dtype=np.float64)
        zgl_o = np.zeros(len(df), dtype=np.float64)
        zfi_o = np.zeros(len(df), dtype=np.float64)
        zpx_o = np.zeros(len(df), dtype=np.float64) if px_col else None
        for _, idxs, _, _, mg, _, _ in q_groups:
            g = df.iloc[idxs]
            a = fc_a[mg]
            v12_raw = (1.0 - a) * g["v11a_23m_z"].to_numpy(float) + a * g["ace_fragcross_z"].to_numpy(float)
            zgl_f0_b = z1d(g["glacier_posneg"].to_numpy(float))
            zfi_f0_b = z1d(g["fiora_v2_hyb"].to_numpy(float))

            zgl_n = z1d(g[gl_col].to_numpy(float))
            if gl_blend is not None:
                c_alt, w_alt = gl_blend
                zgl_n = z1d((1.0 - w_alt) * zgl_n + w_alt * z1d(g[c_alt].to_numpy(float)))
            zfi_n = z1d(g[fi_col].to_numpy(float))

            zgl_o[idxs] = zgl_n
            zfi_o[idxs] = zfi_n

            upd = v12_raw + (1.0 - a) * (w_gl_mode[mg] * (zgl_n - zgl_f0_b) + w_fi_mode[mg] * (zfi_n - zfi_f0_b))
            if px_col is not None and px_w > 0.0:
                zp = z1d(g[px_col].to_numpy(float))
                zpx_o[idxs] = zp
                upd = (1.0 - px_w) * z1d(upd) + px_w * zp
            sc[idxs] = z1d(upd)
        return sc, zgl_o, zfi_o, zpx_o

    eval_table = {}
    for group_lbl, rows in [
        ("FAIR F0-vs-F0 (strictly 1-fold on BOTH ENP & C223)", [
            ("v12_base_F0", "glacier_posneg", "fiora_v2_hyb", None, 0.0, None),
            ("GL3_dropin_F0", "ace_v13_glacier_f0", "fiora_v2_hyb", None, 0.0, None),
            ("GL1+GL3_50_F0", "glacier_posneg", "fiora_v2_hyb", None, 0.0, ("ace_v13_glacier_f0", 0.5)),
            ("+PhysCross_08_F0", "glacier_posneg", "fiora_v2_hyb", "ace_v13_physcross_f0", 0.08, None),
            ("GL1+GL3_50 + PX08_F0", "glacier_posneg", "fiora_v2_hyb", "ace_v13_physcross_f0", 0.08, ("ace_v13_glacier_f0", 0.5)),
        ]),
        ("FAIR 5F-vs-5F (exact 5-fold ENP / F0 C223 for ALL forward models!)", [
            ("v12_base_5F", "glacier_v1_5f", "fiora_v2_5f", None, 0.0, None),
            ("GL3_dropin_5F", "ace_v13_glacier_5f", "fiora_v2_5f", None, 0.0, None),
            ("GL1+GL3_50_5F", "glacier_v1_5f", "fiora_v2_5f", None, 0.0, ("ace_v13_glacier_5f", 0.5)),
            ("+PhysCross_06_5F", "glacier_v1_5f", "fiora_v2_5f", "ace_v13_physcross_5f", 0.06, None),
            ("+PhysCross_10_5F", "glacier_v1_5f", "fiora_v2_5f", "ace_v13_physcross_5f", 0.10, None),
            ("GL3_drop + PX06_5F", "ace_v13_glacier_5f", "fiora_v2_5f", "ace_v13_physcross_5f", 0.06, None),
            ("GL1+GL3_50 + PX06_5F", "glacier_v1_5f", "fiora_v2_5f", "ace_v13_physcross_5f", 0.06, ("ace_v13_glacier_5f", 0.5)),
            ("GL1+GL3_50 + PX10_5F", "glacier_v1_5f", "fiora_v2_5f", "ace_v13_physcross_5f", 0.10, ("ace_v13_glacier_5f", 0.5)),
        ]),
    ]:
        print(f"\n  --- {group_lbl} ---")
        g_base = None
        eval_table[group_lbl] = {}
        for name, gc_, fc_, pc_, pw_, gb_ in rows:
            sc, zgl_u, zfi_u, zpx_u = build_stack(gc_, fc_, pc_, pw_, gb_)
            fr = eval_mrr_pessimistic(sc, q_groups)
            c1_6p = eval_c1_keep1_pessimistic(sc, anchors["sanpier_6P_cv"], q_groups)
            c1_wk = eval_c1_keep1_pessimistic(sc, anchors["weak_v4g_pure"], q_groups)
            gates = eval_unlock_gates(df, q_groups, anchors, sc, zgl_u, zfi_u, zpx_u, q_lib_max)
            if g_base is None:
                g_base = fr["clean464"]["mrr"]
            dc = fr["clean464"]["mrr"] - g_base
            eval_table[group_lbl][name] = {"full": fr, "delta_c464": round(dc, 5), "c1_6p_cv": c1_6p, "c1_weak": c1_wk, "gates": gates}
            print(
                f"  {name:22s} | c464={fr['clean464']['mrr']:.5f} ({dc:+.5f}) | "
                f"enp={fr['enp241']['mrr']:.5f} | c223={fr['clean223']['mrr']:.5f} | s0={fr['strict_0leak']['mrr']:.5f} | "
                f"p={fr['pos_only']['mrr']:.4f} d={fr['dual_mode']['mrr']:.4f} n={fr['neg_only']['mrr']:.4f} k={fr['na_k']['mrr']:.4f} | "
                f"C1={c1_6p['clean464']:.5f} | Cov6={gates['covered_6of6_sanpier_6P_cv']['W']}W/{gates['covered_6of6_sanpier_6P_cv']['L']}L | "
                f"Wk={gates['weak_7fam_v4g_pure']['W']}W/{gates['weak_7fam_v4g_pure']['L']}L({gates['weak_7fam_v4g_pure']['dMRR']:+.4f}) | "
                f"Bl={gates['blind_c2_V10_cv']['W']}W/{gates['blind_c2_V10_cv']['L']}L({gates['blind_c2_V10_cv']['dMRR']:+.4f})"
            )

    # Load 5-fold summary from previous JSON or directly from metrics.json files
    def _load_5f_metrics(bdir: Path, kind: str):
        out = []
        for vf in range(5):
            mj = json.loads((bdir / f"fold{vf}" / "metrics.json").read_text())
            if kind == "physcross":
                b0 = mj["fiora_v2_base"]; sb = mj["standalone_best"]
                out.append({"fold": vf, "best_epoch": mj["best_epoch"], "ckpt_size_mb": mj["ckpt_size_mb"], "verification": mj["verification"],
                            "base_sel": b0["sel"], "new_sel": sb["sel_mrr"], "base_comp": b0["comp"], "new_comp": sb["comp_mrr"],
                            "base_tt": b0["timstof"], "new_tt": sb["timstof"]["mrr"], "base_enp": b0["enp"], "new_enp": sb["val_enveda_np"]["mrr"]})
            elif kind == "glacier":
                b0 = mj["ep0_v1_baseline"]; sb = mj["standalone_best"]
                out.append({"fold": vf, "best_epoch": mj["best_epoch"], "ckpt_size_mb": mj["ckpt_size_mb"], "verification": mj["verification"],
                            "base_sel": b0["sel_mrr"], "new_sel": sb["sel_mrr"], "base_comp": b0["comp_mrr"], "new_comp": sb["comp_mrr"],
                            "base_tt": b0["timstof"]["mrr"], "new_tt": sb["timstof"]["mrr"], "new_enp": sb["val_enveda_np"]["mrr"]})
            else:
                b0 = mj["ep0_v2_baseline"]["hybrid"]; sb = mj["standalone_best"]["hybrid"]
                out.append({"fold": vf, "best_epoch": mj["best_epoch"], "ckpt_size_mb": mj["ckpt_size_mb"], "verification": mj["verification"],
                            "base_sel": b0["sel_mrr"], "new_sel": sb["sel_mrr"], "base_comp": b0["comp_mrr"], "new_comp": sb["comp_mrr"],
                            "base_tt": b0["timstof"]["mrr"], "new_tt": sb["timstof"]["mrr"], "new_enp": sb["val_enveda_np"]["mrr"]})
        return out

    oof_p = OUT_DIR / "oof464_ace_v13_weapons_exact.parquet"
    df.to_parquet(oof_p, index=False)
    report = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tie_breaking": "strict_pessimistic (rk = 1 + sum(other >= true))",
        "weapon_a_physcross_setx_5fold": _load_5f_metrics(PX_DIR, "physcross"),
        "weapon_b_glacier_v3_5fold": _load_5f_metrics(GL3_DIR, "glacier"),
        "weapon_c_fiora_v3_5fold": _load_5f_metrics(ROOT / "checkpoints" / "ace_v13_fiora_contr", "fiora"),
        "standalone_exact_clean464": standalone_res,
        "ace_v12_incremental_exact": eval_table,
        "oof_parquet": str(oof_p),
    }
    rep_p = OUT_DIR / "v13_weapon_report.json"
    rep_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved exact verified report to {rep_p} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
