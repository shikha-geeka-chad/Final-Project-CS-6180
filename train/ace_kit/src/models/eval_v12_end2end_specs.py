#!/usr/bin/env python3
"""End-to-End Apples-to-Apples Simulation of Ace v10-neon vs v11a vs v11b vs v12a vs v12b vs v12c.

Strictly 5-fold true_ik14 zero-leak OOF across clean464 (464), val_enveda_np (241), clean223 (223),
all 4 modes (pos_only, dual_mode, neg_only, na_k), and all 5 folds individually + worst_fold!
Evaluates on 4 realistic full-pipeline anchor scenarios:
  1. `REALISTIC_MIX_CV`:   sanpier_6P_cv on covered (295) + V10_cv on blind (169)
  2. `REALISTIC_MIX_FN`:   sanpier_6P_fn on covered (295) + V10_final on blind (169)
  3. `REALISTIC_MIX_POP`:  sanpier_6P_pop on covered (295) + V10_final on blind (169)
  4. `WEAK_HEAVY_MIX`:     weak_v4g_pure on covered (295) + V10_cv on blind (169)
"""

from __future__ import annotations

import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path("/workspace/casmi26")
SUBMIT = ROOT / "submit"
OUT_DIR = ROOT / "checkpoints" / "ace_v12_meta"
sys.path.insert(0, str(SUBMIT))
import ace_v10_ext as av10
import ace_v11_ext as av11

COSMO_COLS = list(av10.COSMO_MODEL_NAMES)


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


def main() -> None:
    t0 = time.time()
    df = pd.read_parquet(OUT_DIR / "oof464_all25_models.parquet")
    cfg10 = json.loads((SUBMIT / "v10_neon_config.json").read_text(encoding="utf-8"))
    cfg11 = json.loads((SUBMIT / "v11a_msalign_config.json").read_text(encoding="utf-8"))
    deep = json.loads((OUT_DIR / "ace_v12_deep_dive_report.json").read_text(encoding="utf-8"))

    # Pre-index queries & score vectors
    q_groups = []
    q_data = {}
    for qid, g in df.groupby("qid", sort=False):
        qs = str(qid)
        idxs = g.index.to_numpy()
        t_loc = int(np.argmax(g["is_true"].to_numpy(dtype=bool)))
        pnl = str(g["panel"].iloc[0])
        mg = str(g["eff_mode"].iloc[0])
        fld = int(g["cv_fold"].iloc[0])
        q_groups.append((qs, idxs, t_loc, pnl, mg, fld))

        smis = g["canon_smiles"].astype(str).tolist()
        zv10_cv = z1d(g["jnliang_v10_cv"].to_numpy())
        zv10_fn = z1d(g["jnliang_v10"].to_numpy())
        zgl = z1d(g["glacier_posneg"].to_numpy())
        zfi = z1d(g["fiora_v2_hyb"].to_numpy())
        zice = z1d(g["iceberg_posneg"].to_numpy())
        zicx = z1d(g["isomercross_pro"].to_numpy())
        zs2 = z1d(g["s2v2_fused"].to_numpy())
        zul = z1d(g["ulv2_fused"].to_numpy())
        zdr = z1d(g["dreams_10226_fused"].to_numpy())
        zcos = g["cosmo_8arch_z"].to_numpy(float)
        zfp3 = g["fp3_10226_z"].to_numpy(float)
        zma = g["ace_msalign_super_z"].to_numpy(float)
        zfc = g["ace_fragcross_z"].to_numpy(float)
        zpop = g["pop_z"].to_numpy(float)
        fp_raw = g["fpnet_fold0"].to_numpy(float)
        zfpb = z1d(fp_raw) if int(np.isfinite(fp_raw).sum()) >= 2 else zs2
        rgl = np.nan_to_num(g["glacier_posneg"].to_numpy(float), nan=0.0)
        rfi = np.nan_to_num(g["fiora_v2_hyb"].to_numpy(float), nan=0.0)

        # Build v10 (21m), v11 (23m), v12 (25m clean) linear z-scores
        w21 = av10.select_v10_21model_weights(mg, cfg_fusion=cfg10["fusion"], cfg_cosmo=cfg10["cosmorin_neon"], has_cosmorin=True)
        mvec = {
            "v10": zv10_cv, "v9": zv10_cv, "cp": zv10_cv, "v11": zv10_cv,
            "orig_gl": zgl, "orig_ice": zice,
            "gl_posneg": zgl, "fiora_posneg": zfi, "ice_posneg": zice,
            "isomercross": zicx, "s2fp_10226": zs2, "ultrams_10226": zul, "dreams_10226": zdr,
        }
        for cm in COSMO_COLS:
            mvec[cm] = z1d(g[cm].to_numpy())
        z_v10_21 = z1d(sum(w * mvec[k] for k, w in w21.items() if w > 0 and k in mvec))
        z_v11_23 = g["v11a_23m_z"].to_numpy(float)
        a_fc = {"pos_only": 0.06, "dual_mode": 0.08, "neg_only": 0.00, "na_k": 0.00}[mg]
        z_v12_25 = z1d((1.0 - a_fc) * z_v11_23 + a_fc * zfc)

        is_cov = mg in ("pos_only", "dual_mode")
        q_data[qs] = {
            "idxs": idxs, "t_loc": t_loc, "pnl": pnl, "mg": mg, "fld": fld, "is_cov": is_cov,
            "smis": smis,
            "zv10_cv": zv10_cv, "zv10_fn": zv10_fn, "zgl": zgl, "zfi": zfi, "zice": zice,
            "zfp3": zfp3, "zcos": zcos, "zma": zma, "zfc": zfc, "zpop": zpop, "zfpb": zfpb,
            "rgl": rgl, "rfi": rfi,
            "z_v10_21": z_v10_21, "z_v11_23": z_v11_23, "z_v12_25": z_v12_25,
            "anc_6p_cv": (0.25 * zice + 0.25 * zgl + 0.50 * zv10_cv) if is_cov else zv10_cv,
            "anc_6p_fn": (0.25 * zice + 0.25 * zgl + 0.50 * zv10_fn) if is_cov else zv10_fn,
            "anc_6p_pop": (0.20 * zice + 0.20 * zgl + 0.45 * zv10_fn + 0.15 * zpop) if is_cov else (0.85 * zv10_fn + 0.15 * zpop),
            "anc_wk_pure": (0.55 * zfpb + 0.45 * zpop) if is_cov else zv10_cv,
        }

    # Build strict 5-fold OOF UnivLR swap classifier (trained strictly on fold != vf across 4 anchors!)
    def make_x16(d: dict[str, Any], base: np.ndarray, ranker: np.ndarray) -> tuple[int, int, np.ndarray, dict[str, float]] | None:
        ob = np.argsort(-base, kind="mergesort")
        r1 = int(ob[0])
        bc = int(np.argmax(ranker))
        if len(base) < 2 or bc == r1:
            return None
        pr = softmax_np(ranker, 0.50)
        is_cov = d["is_cov"]
        dz_gl = float(d["zgl"][bc] - d["zgl"][r1])
        dz_fi = float(d["zfi"][bc] - d["zfi"][r1])
        dz_ice = float(d["zice"][bc] - d["zice"][r1]) if is_cov else 0.0
        dz_fp3 = float(d["zfp3"][bc] - d["zfp3"][r1])
        dz_cos = float(d["zcos"][bc] - d["zcos"][r1])
        dz_ma = float(d["zma"][bc] - d["zma"][r1])
        dz_fc = float(d["zfc"][bc] - d["zfc"][r1])
        dz_v10 = float(d["zv10_cv"][bc] - d["zv10_cv"][r1])
        dz_sc = float(ranker[bc] - ranker[r1])
        pg = float(pr[bc] - pr[r1])
        fwd3 = (dz_gl + dz_fi + dz_ice) / 3.0 if is_cov else 0.5 * (dz_gl + dz_fi)
        fwd2 = 0.5 * (dz_gl + dz_fi)
        min_fwd = min(dz_gl, dz_fi)
        fam7 = [dz_gl, dz_fi, dz_ice if is_cov else dz_v10, dz_fp3, dz_cos, dz_ma, dz_fc]
        n_fam7 = sum(1 for x in fam7 if x > 0.0)
        n_fam6 = sum(1 for x in fam7[:6] if x > 0.0)
        n_no_ice = sum(1 for x in [dz_gl, dz_fi, dz_fp3, dz_cos, dz_ma, dz_fc] if x > 0.0)
        r_r1 = 0.5 * float(d["rgl"][r1] + d["rfi"][r1])
        r_c = 0.5 * float(d["rgl"][bc] + d["rfi"][bc])
        x16 = np.array([
            pg, float(pr[bc]), dz_sc,
            dz_gl, dz_fi, dz_ice, dz_fp3, dz_cos, dz_ma, dz_fc,
            fwd3, min_fwd, n_fam7 / 7.0,
            r_r1, r_c, r_c - r_r1,
        ], dtype=np.float64)
        info = {
            "pg": pg, "fwd3": fwd3, "fwd2": fwd2, "dz_gl": dz_gl, "dz_fi": dz_fi,
            "dz_ma": dz_ma, "dz_fc": dz_fc, "n_fam7": n_fam7, "n_fam6": n_fam6, "n_no_ice": n_no_ice,
        }
        return r1, bc, x16, info

    # Collect strict leak-free training pairs across 4 anchors for each fold
    pool_X, pool_y, pool_f = [], [], []
    for qs, _, _, _, _, fld in q_groups:
        d = q_data[qs]
        for akey in ("anc_6p_cv", "anc_wk_pure"):
            base = d[akey]
            out = make_x16(d, base, d["z_v12_25"])
            if out is None:
                continue
            r1, bc, x16, _ = out
            ob = np.argsort(-base, kind="mergesort")
            t = d["t_loc"]
            rkb = int(np.where(ob == t)[0][0]) + 1
            mb = 1.0 / rkb if rkb <= 25 else 0.0
            no = [bc, r1] + [int(x) for x in ob[1:] if int(x) != bc]
            rkn = no.index(t) + 1
            mn = 1.0 / rkn if rkn <= 25 else 0.0
            pool_X.append(x16); pool_y.append(1 if mn > mb + 1e-12 else 0); pool_f.append(fld)
    pool_X = np.vstack(pool_X); pool_y = np.array(pool_y); pool_f = np.array(pool_f)

    oof_lr = {}
    for vf in range(5):
        tr = pool_f != vf
        sc = StandardScaler().fit(pool_X[tr])
        lr = LogisticRegression(C=0.40, max_iter=500).fit(sc.transform(pool_X[tr]), pool_y[tr])
        oof_lr[vf] = (sc, lr)

    def eval_pipeline(scenario: str, system: str) -> dict[str, Any]:
        is_weak_scen = (scenario == "WEAK_HEAVY_MIX")
        anc_key = {
            "REALISTIC_MIX_CV": "anc_6p_cv",
            "REALISTIC_MIX_FN": "anc_6p_fn",
            "REALISTIC_MIX_POP": "anc_6p_pop",
            "WEAK_HEAVY_MIX": "anc_wk_pure",
        }[scenario]

        m_all, m_enp, m_223 = [], [], []
        by_mode, by_fold = defaultdict(list), defaultdict(list)
        sw_cov = sw_wk = sw_bl = 0
        w_tot = l_tot = 0

        for qs, _, _, pnl, mg, fld in q_groups:
            d = q_data[qs]
            base = d[anc_key]
            t = d["t_loc"]
            ob = np.argsort(-base, kind="mergesort")
            r1 = int(ob[0])
            rkb = int(np.where(ob == t)[0][0]) + 1
            mb = 1.0 / rkb if rkb <= 25 else 0.0

            if system == "anchor_only":
                mrr = mb
            else:
                rk_vec = d["z_v10_21"] if system == "v10_neon" else (d["z_v11_23"] if system in ("v11a", "v11b") else d["z_v12_25"])
                # Step 1: C1 tail rerank (KEEP1=True)
                rest = ob[1:]
                ord_c1 = np.concatenate([[r1], rest[np.argsort(-rk_vec[rest], kind="mergesort")]])
                do_swap = False
                swap_chal = -1

                out = make_x16(d, base, rk_vec)
                if out is not None:
                    _, bc, x16, inf = out
                    sc_f, lr_f = oof_lr[fld]
                    p_swap = float(lr_f.predict_proba(sc_f.transform(x16.reshape(1, -1)))[0, 1])

                    if not d["is_cov"]:
                        # BLIND C2
                        if system in ("v10_neon", "v11a", "v11b"):
                            if inf["pg"] >= 0.35 and inf["fwd2"] >= 0.50 and inf["n_fam6"] >= 4:
                                do_swap = True; swap_chal = bc; sw_bl += 1
                        else:
                            # v12 UnivLR Blind C2!
                            if p_swap >= 0.72 and inf["fwd2"] >= 0.50:
                                do_swap = True; swap_chal = bc; sw_bl += 1
                    elif is_weak_scen:
                        # WEAK Unlock
                        if system == "v11b":
                            if inf["n_fam6"] >= 5 and inf["pg"] >= 0.50 and inf["fwd3"] >= 0.80 and inf["dz_gl"] >= 0.35 and inf["dz_fi"] >= 0.35 and inf["dz_ma"] >= 0.0:
                                do_swap = True; swap_chal = bc; sw_wk += 1
                        elif system in ("v12a", "v12b"):
                            if inf["n_fam7"] >= 6 and inf["pg"] >= 0.45 and inf["fwd3"] >= 0.75 and inf["dz_gl"] >= 0.35 and inf["dz_fi"] >= 0.35 and inf["dz_fc"] >= 0.0:
                                do_swap = True; swap_chal = bc; sw_wk += 1
                        elif system == "v12c":
                            if p_swap >= 0.65 and inf["n_fam7"] >= 5 and inf["fwd3"] >= 0.50 and inf["dz_gl"] >= 0.20 and inf["dz_fi"] >= 0.20:
                                do_swap = True; swap_chal = bc; sw_wk += 1
                    else:
                        # COVERED NONWEAK Unlock
                        if system in ("v12b", "v12c"):
                            if inf["n_no_ice"] == 6 and inf["pg"] >= 0.30 and inf["fwd2"] >= 0.50 and inf["dz_gl"] >= 0.20 and inf["dz_fi"] >= 0.25:
                                do_swap = True; swap_chal = bc; sw_cov += 1

                if do_swap:
                    final_ord = [swap_chal, int(ord_c1[0])] + [int(x) for x in ord_c1[1:] if int(x) != swap_chal]
                else:
                    final_ord = [int(x) for x in ord_c1]

                rk = (final_ord.index(t) + 1) if t in final_ord else 999
                mrr = 1.0 / rk if rk <= 25 else 0.0
                if do_swap:
                    rk_c1 = int(np.where(ord_c1 == t)[0][0]) + 1
                    mc1 = 1.0 / rk_c1 if rk_c1 <= 25 else 0.0
                    if mrr > mc1 + 1e-12: w_tot += 1
                    elif mrr < mc1 - 1e-12: l_tot += 1

            m_all.append(mrr); by_mode[mg].append(mrr); by_fold[fld].append(mrr)
            (m_enp if pnl == "val_enveda_np" else m_223).append(mrr)

        return {
            "c464": round(float(np.mean(m_all)), 5),
            "enp241": round(float(np.mean(m_enp)), 5),
            "c223": round(float(np.mean(m_223)), 5),
            "by_mode": {k: round(float(np.mean(v)), 5) for k, v in sorted(by_mode.items())},
            "by_fold": {f"f{k}": round(float(np.mean(by_fold[k])), 5) for k in sorted(by_fold.keys())},
            "swaps": {"cov": sw_cov, "wk": sw_wk, "bl": sw_bl, "W": w_tot, "L": l_tot, "WR": round(w_tot / max(w_tot + l_tot, 1), 4)},
        }

    summary = {}
    for scen in ("REALISTIC_MIX_CV", "REALISTIC_MIX_FN", "REALISTIC_MIX_POP", "WEAK_HEAVY_MIX"):
        print(f"\n=== SCENARIO: {scen} ===")
        summary[scen] = {}
        r_v10 = eval_pipeline(scen, "v10_neon")
        for sys_n in ("anchor_only", "v10_neon", "v11a", "v11b", "v12a", "v12b", "v12c"):
            r = eval_pipeline(scen, sys_n)
            # Delta vs v10_neon per fold
            d_folds = {fk: round(r["by_fold"][fk] - r_v10["by_fold"][fk], 5) for fk in r["by_fold"]}
            r["d_vs_v10_c464"] = round(r["c464"] - r_v10["c464"], 5)
            r["d_vs_v10_enp"] = round(r["enp241"] - r_v10["enp241"], 5)
            r["d_vs_v10_folds"] = d_folds
            r["neg_folds_vs_v10"] = sum(1 for v in d_folds.values() if v < -1e-9)
            r["worst_fold_vs_v10"] = round(min(d_folds.values()), 5)
            summary[scen][sys_n] = r
            sw = r["swaps"]
            print(
                f"  {sys_n:12s} | c464={r['c464']:.5f}({r['d_vs_v10_c464']:+.5f}) | enp={r['enp241']:.5f}({r['d_vs_v10_enp']:+.5f}) | "
                f"c223={r['c223']:.5f} | sw(c/w/b)={sw['cov']}/{sw['wk']}/{sw['bl']} ({sw['W']}W/{sw['L']}L WR={sw['WR']:.3f}) | "
                f"negF={r['neg_folds_vs_v10']} wf={r['worst_fold_vs_v10']:+.5f}",
                flush=True,
            )

    (OUT_DIR / "ace_v12_end2end_sim.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[DONE] Saved end-to-end simulation -> {OUT_DIR / 'ace_v12_end2end_sim.json'} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
