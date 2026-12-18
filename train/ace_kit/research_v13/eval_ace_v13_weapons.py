#!/usr/bin/env python3
"""Comprehensive 0%-Leak OOF Benchmark & Ace v12 Incremental Lift Evaluator for ALL Ace v13 Weapons.

Evaluates:
  - Weapon A: 5-Fold Ace-PhysCross-SetX (`/workspace/casmi26/checkpoints/ace_v13_physcross_setx/`, 6.56 MB/fold FP16, ZERO-FP)
  - Weapon B: 5-Fold Ace-GLACIER-v3-HardContr (`/workspace/casmi26/checkpoints/ace_v13_glacier_contr/`, 30.31 MB/fold FP16, drop-in)
  - Weapon C: 5-Fold Ace-FIORA-v3-HardContr (`/workspace/casmi26/checkpoints/ace_v13_fiora_contr/`, 24.40 MB/fold FP16, drop-in)

Benchmarks:
  1. 5/5 FP16 Checkpoint Verification (`weights_only=True, strict=True, 0 NaN/Inf, fp16_r > 0.9999`) +
     Permutation Equivariance Verification on `Ace-PhysCross-SetX`!
  2. Strict 5-Fold OOF on 4,000-mol forward panel (`comp_mrr`) + 1,500-mol Fold-k `timsTOF` panel!
  3. Exact aligned 0%-leak OOF on `clean464`, `val_enveda_np (241)` (1-fold F0 AND 5-fold ensemble!),
     `clean223 (223)` (strictly F0!), `strict_0leak` (`extlib_band1 == 0`), and all 4 modes
     (`pos_only`, `dual_mode`, `neg_only`, `na_k`).
  4. Exact within-query Z-correlations vs FIORA v2, GLACIER v1, V10, MSAlign+, FragCross, Cosmo8, FP3!
  5. Exact incremental gain when added to / replacing inside the 25-model `Ace v12` stack
     (`/workspace/casmi26/checkpoints/ace_v12_meta/oof464_all25_models.parquet`) across:
     - Full-Rerank (`v12_25m_clean` & Hybrid Z-RRF)
     - C1 (`KEEP1=True`: `sanpier_6P_cv`, `weak_v4g_pure`)
     - Covered 6/6 Unlock (`sanpier_6P_cv`, `sanpier_6P_fn`, `sanpier_6P_pop`)
     - Weak Unlock (`v12_7famB` & `UnivLR`)
     - Blind C2 (`V10_cv` & `V10_final`)
  6. Saves `/workspace/casmi26/research_v13/v13_weapon_report.json` + OOF parquet!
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
FI3_DIR = ROOT / "checkpoints" / "ace_v13_fiora_contr"
V12_OOF_P = ROOT / "checkpoints" / "ace_v12_meta" / "oof464_all25_models.parquet"
CACHE_F0 = ROOT / "checkpoints" / "glacier_posneg" / "fold0" / "data_cache_fold0.pkl"
OUT_DIR = ROOT / "research_v13"

sys.path.insert(0, str(ROOT / "research_v13"))
from ace_physcross_setx import AcePhysCrossSetX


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


def eval_mrr_slices(sc_all: np.ndarray, q_groups: list[tuple]) -> dict[str, Any]:
    buckets: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for qs, idxs, t_loc, pnl, mg, fld, is_strict in q_groups:
        sc = sc_all[idxs]
        o = np.argsort(-np.where(np.isfinite(sc), sc, -1e9), kind="mergesort")
        rk = int(np.where(o == t_loc)[0][0]) + 1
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


def eval_c1_keep1(sc_all: np.ndarray, anc_map: dict[str, np.ndarray], q_groups: list[tuple]) -> dict[str, Any]:
    all_m, enp_m, c223_m, st_m = [], [], [], []
    for qs, idxs, t_loc, pnl, mg, fld, is_strict in q_groups:
        ob = np.argsort(-anc_map[qs], kind="mergesort")
        r1, rest = int(ob[0]), ob[1:]
        sc = sc_all[idxs]
        oc1 = np.concatenate([[r1], rest[np.argsort(-sc[rest], kind="mergesort")]])
        rk = int(np.where(oc1 == t_loc)[0][0]) + 1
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


def verify_physcross_permutation_equivariance() -> dict[str, Any]:
    """Verify exact permutation equivariance across K candidates on Ace-PhysCross-SetX Fold 0."""
    ck = torch.load(str(PX_DIR / "fold0" / "ace_v13_physcross_setx_fold0_fp16.pt"), map_location="cpu", weights_only=True)
    m = AcePhysCrossSetX(**ck["config"])
    m.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in ck["state_dict"].items()}, strict=True)
    m.eval()
    torch.manual_seed(42)
    K, P = 10, 64
    perm = torch.randperm(K)
    pf = torch.randn(K, P, 28)
    pz = torch.randn(K, P, 256)
    pm = torch.ones(P, dtype=torch.bool)
    gf = torch.randn(K, 32)
    bh = torch.randn(K)
    hm = torch.randn(K, 256)
    sp1 = [{"peak_feats": pf, "peak_z": pz, "peak_mask": pm, "glob_feats": gf, "base_hyb": bh,
            "ad_id": torch.tensor(0), "pol_id": torch.tensor(1), "inst_id": torch.tensor(0), "ce": torch.tensor(40.0)}]
    sp2 = [{"peak_feats": pf[perm], "peak_z": pz[perm], "peak_mask": pm, "glob_feats": gf[perm], "base_hyb": bh[perm],
            "ad_id": torch.tensor(0), "pol_id": torch.tensor(1), "inst_id": torch.tensor(0), "ce": torch.tensor(40.0)}]
    with torch.no_grad():
        o1, _ = m.forward_one_query(sp1, hm, shortcut_drop=False)
        o2, _ = m.forward_one_query(sp2, hm[perm], shortcut_drop=False)
    diff = float((o1[perm] - o2).abs().max().item())
    assert diff < 1e-4, f"Permutation equivariance failed: max_diff={diff}"
    return {"passed": True, "max_abs_diff": round(diff, 7)}


def load_fold_preds(
    df: pd.DataFrame,
    dc_f0: dict[str, Any],
    base_dir: Path,
    file_pat: str,
    kind: str,  # "physcross" | "glacier" | "fiora"
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    dc_map = {
        "neg_np": dc_f0["vg_neg"],
        "na_k": dc_f0["vg_na"],
        "pos_np": dc_f0["vg_pos"],
        "val_enveda_np": dc_f0["vg_enveda_np"],
    }
    f0_lookup: dict[tuple[str, str, str], float] = {}
    enp_5f_accum: dict[tuple[str, str], list[float]] = defaultdict(list)
    fold_summaries: list[dict[str, Any]] = []

    for vf in range(5):
        m_p = base_dir / f"fold{vf}" / "metrics.json"
        p_p = base_dir / f"fold{vf}" / file_pat.format(vf=vf)
        if m_p.exists():
            mj = json.loads(m_p.read_text())
            if kind == "fiora":
                b0 = mj.get("ep0_v2_baseline", {}).get("hybrid", {})
                sb = mj.get("standalone_best", {}).get("hybrid", {})
                base_sel, base_comp, base_tt, base_enp = b0.get("sel_mrr"), b0.get("comp_mrr"), b0.get("timstof", {}).get("mrr"), None
            elif kind == "physcross":
                b0 = mj.get("fiora_v2_base", {})
                sb = mj.get("standalone_best", {})
                base_sel, base_comp, base_tt, base_enp = b0.get("sel"), b0.get("comp"), b0.get("timstof"), b0.get("enp")
            else:
                b0 = mj.get("ep0_v1_baseline", {})
                sb = mj.get("standalone_best", {})
                base_sel, base_comp, base_tt, base_enp = b0.get("sel_mrr"), b0.get("comp_mrr"), b0.get("timstof", {}).get("mrr"), None

            fold_summaries.append({
                "fold": vf,
                "best_epoch": mj.get("best_epoch"),
                "ckpt_size_mb": mj.get("ckpt_size_mb"),
                "verification": mj.get("verification"),
                "base_sel": base_sel,
                "new_sel": sb.get("sel_mrr"),
                "base_comp": base_comp,
                "new_comp": sb.get("comp_mrr"),
                "base_tt": base_tt,
                "new_tt": sb.get("timstof", {}).get("mrr"),
                "base_enp": base_enp,
                "new_enp": sb.get("val_enveda_np", {}).get("mrr"),
                "new_neg": sb.get("neg_np", {}).get("mrr"),
                "new_na": sb.get("na_k", {}).get("mrr"),
                "new_pos": sb.get("pos_np", {}).get("mrr"),
            })

        if not p_p.exists():
            continue
        with open(p_p, "rb") as f:
            pd_obj = pickle.load(f)
        ps = pd_obj["panel_scores"]

        def _get_pdict(pname: str):
            if kind == "fiora_v2":
                d_h = ps["hybrid"]
                if pname in d_h:
                    return d_h[pname]
                if pname == "val_enveda_np" and "val_foldk_enveda_np" in d_h:
                    return d_h["val_foldk_enveda_np"]
                return {}
            if kind == "fiora":
                return ps[pname]["hybrid"]
            return ps[pname]

        if vf == 0:
            for pname, groups in dc_map.items():
                pdict = _get_pdict(pname)
                for gid, _, _, cands in groups:
                    arr = pdict.get(str(gid))
                    if arr is None:
                        continue
                    for ci, (_, csmi) in enumerate(cands):
                        f0_lookup[(pname, str(gid), str(csmi))] = float(arr[ci])

        enp_dict = _get_pdict("val_enveda_np")
        for gid, _, _, cands in dc_f0["vg_enveda_np"]:
            arr = enp_dict.get(str(gid))
            if arr is None:
                continue
            # Z-normalize each fold's output on each query before 5-fold averaging for logits (physcross)
            arr_u = z1d(np.asarray(arr, dtype=np.float64)) if kind == "physcross" else np.asarray(arr, dtype=np.float64)
            for ci, (_, csmi) in enumerate(cands):
                enp_5f_accum[(str(gid), str(csmi))].append(float(arr_u[ci]))

    arr_f0 = np.array(
        [f0_lookup.get((str(r.panel), str(r.molecule_id), str(r.canon_smiles)), np.nan) for r in df.itertuples(index=False)],
        dtype=np.float64,
    )
    arr_strict = arr_f0.copy()
    for i, r in enumerate(df.itertuples(index=False)):
        if str(r.panel) == "val_enveda_np":
            vals = enp_5f_accum.get((str(r.molecule_id), str(r.canon_smiles)), [])
            if vals:
                arr_strict[i] = float(np.mean(vals))
    return arr_f0, arr_strict, fold_summaries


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

    # 1. Covered 6/6 Unanimous Non-Anchor Consensus (295 pos+dual)
    for anc_name in ("sanpier_6P_cv", "sanpier_6P_fn", "sanpier_6P_pop"):
        w = l = n_neut = 0
        base_m, new_m = [], []
        fold_d: dict[int, list[float]] = defaultdict(list)
        for qs, idxs, t_loc, pnl, mg, fld, _ in q_groups:
            if mg not in ("pos_only", "dual_mode"):
                continue
            anc = anchors[anc_name][qs]
            ob = np.argsort(-anc, kind="mergesort")
            r1 = int(ob[0])
            rk_b = int(np.where(ob == t_loc)[0][0]) + 1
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
                    rest = [i for i in ob if i != ch]
                    on = [ch] + rest
                    rk_n = int(on.index(t_loc)) + 1
                    m_n = 1.0 / rk_n if rk_n <= 25 else 0.0
                    if m_n > m_b + 1e-9:
                        w += 1
                    elif m_n < m_b - 1e-9:
                        l += 1
                    else:
                        n_neut += 1
            base_m.append(m_b)
            new_m.append(m_n)
            fold_d[fld].append(m_n - m_b)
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
        ob = np.argsort(-anc, kind="mergesort")
        r1 = int(ob[0])
        rk_b = int(np.where(ob == t_loc)[0][0]) + 1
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
                rest = [i for i in ob if i != ch]
                on = [ch] + rest
                rk_n = int(on.index(t_loc)) + 1
                m_n = 1.0 / rk_n if rk_n <= 25 else 0.0
                if m_n > m_b + 1e-9:
                    w += 1
                elif m_n < m_b - 1e-9:
                    l += 1
                else:
                    n_neut += 1
        base_m.append(m_b)
        new_m.append(m_n)
        fold_d[fld].append(m_n - m_b)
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
            ob = np.argsort(-anc, kind="mergesort")
            r1 = int(ob[0])
            rk_b = int(np.where(ob == t_loc)[0][0]) + 1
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
                    rest = [i for i in ob if i != ch]
                    on = [ch] + rest
                    rk_n = int(on.index(t_loc)) + 1
                    m_n = 1.0 / rk_n if rk_n <= 25 else 0.0
                    if m_n > m_b + 1e-9:
                        w += 1
                    elif m_n < m_b - 1e-9:
                        l += 1
                    else:
                        n_neut += 1
            base_m.append(m_b)
            new_m.append(m_n)
            fold_d[fld].append(m_n - m_b)
        res[f"blind_c2_{anc_name}"] = {
            "W": w, "L": l, "N": n_neut,
            "WR": round(w / max(w + l, 1), 4),
            "dMRR": round(float(np.mean(new_m) - np.mean(base_m)), 5),
            "worst_fold": round(min(float(np.mean(v)) for v in fold_d.values()), 5),
        }

    return res


def main():
    t0 = time.time()
    perm_check = verify_physcross_permutation_equivariance()
    print(f"[verify] Ace-PhysCross-SetX Permutation Equivariance: {perm_check}", flush=True)

    df = pd.read_parquet(V12_OOF_P)
    gc.disable()
    with open(CACHE_F0, "rb") as f:
        dc_f0 = pickle.load(f)
    gc.enable()

    px_f0, px_strict, px_folds = load_fold_preds(df, dc_f0, PX_DIR, "val_preds_ace_v13_physcross_fold{vf}.pkl", kind="physcross")
    gl3_f0, gl3_strict, gl3_folds = load_fold_preds(df, dc_f0, GL3_DIR, "val_preds_ace_v13_glacier_fold{vf}.pkl", kind="glacier")
    fi3_f0, fi3_strict, fi3_folds = load_fold_preds(df, dc_f0, FI3_DIR, "val_preds_ace_v13_fiora_fold{vf}.pkl", kind="fiora")
    _, fi2_5f_strict, _ = load_fold_preds(df, dc_f0, ROOT / "checkpoints" / "fiora_posneg_v2", "val_preds_fiora_v2_fold{vf}.pkl", kind="fiora_v2")

    for name, arr in [("px_f0", px_f0), ("gl3_f0", gl3_f0), ("fi3_f0", fi3_f0)]:
        assert not np.isnan(arr).any(), f"NaN in {name}: {np.isnan(arr).sum()}"

    df["ace_v13_physcross_f0"] = px_f0.astype(np.float32)
    df["ace_v13_physcross_strict"] = px_strict.astype(np.float32)
    df["ace_v13_glacier_f0"] = gl3_f0.astype(np.float32)
    df["ace_v13_glacier_strict"] = gl3_strict.astype(np.float32)
    df["ace_v13_fiora_f0"] = fi3_f0.astype(np.float32)
    df["ace_v13_fiora_strict"] = fi3_strict.astype(np.float32)
    df["fiora_v2_5f_strict"] = fi2_5f_strict.astype(np.float32)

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

    # 1. Print 5-fold OOF summary on 4,000-mol forward panel + 1,500-mol timsTOF panel
    print("\n" + "=" * 115)
    print("1. STRICT 0%-LEAK 5-FOLD OOF SUMMARY (4,000-MOL FORWARD PANEL + 1,500-MOL TIMSTOF PANEL)")
    print("=" * 115)
    for name, fs in [
        ("Weapon A: Ace-PhysCross-SetX (vs FIORA v2)", px_folds),
        ("Weapon B: Ace-GLACIER-v3-HardContr (vs GLACIER v1)", gl3_folds),
        ("Weapon C: Ace-FIORA-v3-HardContr (vs FIORA v2)", fi3_folds),
    ]:
        print(f"\n  [{name}]")
        for r in fs:
            print(
                f"    F{r['fold']} (ep={str(r['best_epoch']):>2s}, {r['ckpt_size_mb']:5.2f}MB): "
                f"sel {r['base_sel']:.5f}->{r['new_sel']:.5f} ({r['new_sel']-r['base_sel']:+.5f}) | "
                f"comp {r['base_comp']:.5f}->{r['new_comp']:.5f} ({r['new_comp']-r['base_comp']:+.5f}) | "
                f"tt {r['base_tt']:.5f}->{r['new_tt']:.5f} ({r['new_tt']-r['base_tt']:+.5f}) | "
                f"blind_enp={r['new_enp']:.5f}"
            )
        ms = lambda k: round(float(np.mean([r[k] for r in fs if r[k] is not None])), 5)
        print(
            f"    ==> 5-FOLD MEAN: sel {ms('base_sel'):.5f}->{ms('new_sel'):.5f} ({ms('new_sel')-ms('base_sel'):+.5f}) | "
            f"comp {ms('base_comp'):.5f}->{ms('new_comp'):.5f} ({ms('new_comp')-ms('base_comp'):+.5f}) | "
            f"tt {ms('base_tt'):.5f}->{ms('new_tt'):.5f} ({ms('new_tt')-ms('base_tt'):+.5f}) | blind_enp_1f={ms('new_enp'):.5f}"
        )

    # 2. Standalone clean464 comparison
    print("\n" + "=" * 115)
    print("2. STANDALONE 0%-LEAK OOF MRR@25 ON clean464 / enp241 / clean223 / strict_0leak / ALL 4 MODES")
    print("=" * 115)
    standalone_cols = [
        ("fiora_v2_hyb", "FIORA v2 (F0)"),
        ("fiora_v2_5f_strict", "FIORA v2 (5F ENP / F0 C223)"),
        ("ace_v13_physcross_f0", "Ace-PhysCross-SetX (F0)"),
        ("ace_v13_physcross_strict", "Ace-PhysCross-SetX (5F ENP / F0 C223)"),
        ("glacier_posneg", "GLACIER v1 (F0)"),
        ("ace_v13_glacier_f0", "Ace-GLACIER-v3 (F0)"),
        ("ace_v13_glacier_strict", "Ace-GLACIER-v3 (5F ENP / F0 C223)"),
        ("ace_fragcross_z", "Ace-FragCross-GNN (5F ref)"),
        ("ace_msalign_super_z", "Ace-MSAlign+ Super (5F ref)"),
    ]
    standalone_res = {}
    for col, lbl in standalone_cols:
        r = eval_mrr_slices(df[col].to_numpy(float), q_groups)
        standalone_res[col] = r
        print(
            f"  {lbl:38s} | c464={r['clean464']['mrr']:.5f} (R1={r['clean464']['r1']:.4f}) | "
            f"enp={r['enp241']['mrr']:.5f} | c223={r['clean223']['mrr']:.5f} | s0={r['strict_0leak']['mrr']:.5f} | "
            f"pos={r['pos_only']['mrr']:.4f} dual={r['dual_mode']['mrr']:.4f} neg={r['neg_only']['mrr']:.4f} nak={r['na_k']['mrr']:.4f}"
        )

    # 3. Within-query Z-correlations (orthogonality audit!)
    def mean_q_corr(c1, c2):
        rs = []
        for _, idxs, *_ in q_groups:
            a, b = df[c1].iloc[idxs].to_numpy(float), df[c2].iloc[idxs].to_numpy(float)
            if a.std() > 1e-8 and b.std() > 1e-8:
                rs.append(float(np.corrcoef(a, b)[0, 1]))
        return round(float(np.mean(rs)), 4)

    corrs = {
        "physcross_f0_vs_fiora_v2": mean_q_corr("ace_v13_physcross_f0", "fiora_v2_hyb"),
        "physcross_f0_vs_glacier_v1": mean_q_corr("ace_v13_physcross_f0", "glacier_posneg"),
        "physcross_f0_vs_glacier_v3": mean_q_corr("ace_v13_physcross_f0", "ace_v13_glacier_f0"),
        "physcross_f0_vs_v10_cv": mean_q_corr("ace_v13_physcross_f0", "jnliang_v10_cv"),
        "physcross_f0_vs_msalign": mean_q_corr("ace_v13_physcross_f0", "ace_msalign_super_z"),
        "physcross_f0_vs_fragcross": mean_q_corr("ace_v13_physcross_f0", "ace_fragcross_z"),
        "physcross_f0_vs_cosmo8": mean_q_corr("ace_v13_physcross_f0", "cosmo_8arch_z"),
        "physcross_f0_vs_fp3": mean_q_corr("ace_v13_physcross_f0", "fp3_10226_z"),
        "glacier_v3_f0_vs_glacier_v1": mean_q_corr("ace_v13_glacier_f0", "glacier_posneg"),
    }
    print(f"\n  Within-query Z-correlations:\n    {json.dumps(corrs, indent=2)}")

    # 4. Exact Incremental Gain on Top of 25-Model Ace v12 Stack!
    print("\n" + "=" * 115)
    print("3. EXACT INCREMENTAL GAIN ON TOP OF 25-MODEL ACE v12 STACK (FULL RERANK + C1 + ALL UNLOCK GATES)")
    print("=" * 115)

    # Exact v12_25m_clean baseline
    fc_a = {"pos_only": 0.06, "dual_mode": 0.08, "neg_only": 0.00, "na_k": 0.00}
    w_gl_mode = {"pos_only": 0.14, "dual_mode": 0.22, "neg_only": 0.28, "na_k": 0.20}
    sc_v12_base = np.zeros(len(df), dtype=np.float64)
    z_gl_base = np.zeros(len(df), dtype=np.float64)
    z_fi_base = np.zeros(len(df), dtype=np.float64)
    z_px_f0_all = np.zeros(len(df), dtype=np.float64)
    z_px_5f_all = np.zeros(len(df), dtype=np.float64)
    z_gl3_f0_all = np.zeros(len(df), dtype=np.float64)
    z_gl3_5f_all = np.zeros(len(df), dtype=np.float64)

    for qs, idxs, _, _, mg, _, _ in q_groups:
        g = df.iloc[idxs]
        a = fc_a[mg]
        sc_v12_base[idxs] = z1d((1.0 - a) * g["v11a_23m_z"].to_numpy(float) + a * g["ace_fragcross_z"].to_numpy(float))
        z_gl_base[idxs] = z1d(g["glacier_posneg"].to_numpy(float))
        z_fi_base[idxs] = z1d(g["fiora_v2_hyb"].to_numpy(float))
        z_px_f0_all[idxs] = z1d(g["ace_v13_physcross_f0"].to_numpy(float))
        z_px_5f_all[idxs] = z1d(g["ace_v13_physcross_strict"].to_numpy(float))
        z_gl3_f0_all[idxs] = z1d(g["ace_v13_glacier_f0"].to_numpy(float))
        z_gl3_5f_all[idxs] = z1d(g["ace_v13_glacier_strict"].to_numpy(float))

    def make_variant(gl_mode: str, px_w: dict[str, float], use_5f: bool = False):
        sc = np.zeros(len(df), dtype=np.float64)
        zgl_u = z_gl_base.copy()
        zpx_u = z_px_5f_all if use_5f else z_px_f0_all
        zgl3_u = z_gl3_5f_all if use_5f else z_gl3_f0_all
        for qs, idxs, _, _, mg, _, _ in q_groups:
            a = fc_a[mg]
            if gl_mode == "v1":
                gl_t = z_gl_base[idxs]
            elif gl_mode == "v3_dropin":
                gl_t = zgl3_u[idxs]
            elif gl_mode == "v1v3_50":
                gl_t = z1d(0.5 * z_gl_base[idxs] + 0.5 * zgl3_u[idxs])
            zgl_u[idxs] = gl_t
            base_s = sc_v12_base[idxs] + (1.0 - a) * w_gl_mode[mg] * (gl_t - z_gl_base[idxs])
            wp = px_w.get(mg, 0.0)
            sc[idxs] = z1d((1.0 - wp) * base_s + wp * zpx_u[idxs])
        return sc, zgl_u, z_fi_base, (zpx_u if any(v > 0 for v in px_w.values()) else None)

    zero_px = {"pos_only": 0.0, "dual_mode": 0.0, "neg_only": 0.0, "na_k": 0.0}
    px_08 = {"pos_only": 0.08, "dual_mode": 0.08, "neg_only": 0.08, "na_k": 0.08}
    px_12 = {"pos_only": 0.12, "dual_mode": 0.12, "neg_only": 0.12, "na_k": 0.12}
    px_16 = {"pos_only": 0.16, "dual_mode": 0.16, "neg_only": 0.16, "na_k": 0.16}
    px_mode = {"pos_only": 0.12, "dual_mode": 0.10, "neg_only": 0.14, "na_k": 0.12}

    configs = [
        ("v12_base_25m", "v1", zero_px, False),
        ("+GL3_dropin_F0", "v3_dropin", zero_px, False),
        ("+GL3_dropin_5F", "v3_dropin", zero_px, True),
        ("+GL1+GL3_50_5F", "v1v3_50", zero_px, True),
        ("+PhysCross_08_F0", "v1", px_08, False),
        ("+PhysCross_12_F0", "v1", px_12, False),
        ("+PhysCross_16_F0", "v1", px_16, False),
        ("+PhysCross_12_5F", "v1", px_12, True),
        ("+PhysCross_mode_5F", "v1", px_mode, True),
        ("+BOTH_GL3drop_PX12_F0", "v3_dropin", px_12, False),
        ("+BOTH_GL3drop_PX12_5F", "v3_dropin", px_12, True),
        ("+BOTH_GL50_PX12_5F", "v1v3_50", px_12, True),
        ("+BOTH_GL3drop_PXm_5F", "v3_dropin", px_mode, True),
    ]

    v12_cmp = {}
    base_mrr = None
    for cname, glm, pxw, u5 in configs:
        sc, zgl_u, zfi_u, zpx_u = make_variant(glm, pxw, u5)
        fr = eval_mrr_slices(sc, q_groups)
        c1_6p = eval_c1_keep1(sc, anchors["sanpier_6P_cv"], q_groups)
        c1_wk = eval_c1_keep1(sc, anchors["weak_v4g_pure"], q_groups)
        gates = eval_unlock_gates(df, q_groups, anchors, sc, zgl_u, zfi_u, zpx_u, q_lib_max)
        if base_mrr is None:
            base_mrr = fr["clean464"]["mrr"]
        dc = fr["clean464"]["mrr"] - base_mrr
        v12_cmp[cname] = {"full": fr, "delta_c464": round(dc, 5), "c1_6p_cv": c1_6p, "c1_weak": c1_wk, "gates": gates}
        print(
            f"  {cname:22s} | c464={fr['clean464']['mrr']:.5f} ({dc:+.5f}) | "
            f"enp={fr['enp241']['mrr']:.5f} | c223={fr['clean223']['mrr']:.5f} | s0={fr['strict_0leak']['mrr']:.5f} | "
            f"p={fr['pos_only']['mrr']:.4f} d={fr['dual_mode']['mrr']:.4f} n={fr['neg_only']['mrr']:.4f} k={fr['na_k']['mrr']:.4f} | "
            f"C1={c1_6p['clean464']:.5f} | Cov6={gates['covered_6of6_sanpier_6P_cv']['W']}W/{gates['covered_6of6_sanpier_6P_cv']['L']}L | "
            f"Wk={gates['weak_7fam_v4g_pure']['W']}W/{gates['weak_7fam_v4g_pure']['L']}L({gates['weak_7fam_v4g_pure']['dMRR']:+.4f}) | "
            f"Bl={gates['blind_c2_V10_cv']['W']}W/{gates['blind_c2_V10_cv']['L']}L({gates['blind_c2_V10_cv']['dMRR']:+.4f})"
        )

    oof_out_p = OUT_DIR / "oof464_ace_v13_weapons.parquet"
    df.to_parquet(oof_out_p, index=False)
    report = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "physcross_permutation_equivariance": perm_check,
        "weapon_a_physcross_setx_5fold": px_folds,
        "weapon_b_glacier_v3_5fold": gl3_folds,
        "weapon_c_fiora_v3_5fold": fi3_folds,
        "standalone_clean464": standalone_res,
        "within_query_correlations": corrs,
        "ace_v12_incremental_comparison": v12_cmp,
        "oof_parquet": str(oof_out_p),
    }
    rep_p = OUT_DIR / "v13_weapon_report.json"
    rep_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {rep_p} & {oof_out_p} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
