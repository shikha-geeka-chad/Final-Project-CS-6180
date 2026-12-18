#!/usr/bin/env python3
"""Calibrate Ace v11a (23m Hybrid Z-RRF C1 + Blind11+Cosmo+MSAlign C2) and Ace v11b (6-Family Weak R1 Unlock).

Uses strictly 0%-leak merged OOF464:
  - /tmp/ace_v10_oof464_with_cosmorin.parquet (all 21 v10-neon models)
  - /workspace/casmi26/checkpoints/ace_msalign_posneg/ace_msalign_5fold_oof_clean464.parquet (5f strict Ace-MSAlign+)
  - /workspace/casmi26/checkpoints/ace_msalign_posneg/pretrained_msalign_clean464.parquet (zero-shot MSAlign+)
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path("/workspace/casmi26")
SUBMIT = ROOT / "submit"
sys.path.insert(0, str(SUBMIT))
import ace_v10_ext as av10


def z1d(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    ok = np.isfinite(v)
    if ok.sum() < 2:
        return np.zeros_like(v)
    sd = float(v[ok].std())
    return np.where(ok, (v - float(v[ok].mean())) / sd, 0.0) if sd > 1e-8 else np.zeros_like(v)


def load_merged_oof464() -> pd.DataFrame:
    d1 = pd.read_parquet("/tmp/ace_v10_oof464_with_cosmorin.parquet")
    d2 = pd.read_parquet(ROOT / "checkpoints/ace_msalign_posneg/ace_msalign_5fold_oof_clean464.parquet")[
        [
            "qid", "canon_ik14",
            "ace_msalign_v3_bins_lm_strict",
            "ace_msalign_v4_allpol_hyb_strict",
        ]
    ].drop_duplicates(["qid", "canon_ik14"])
    d3 = pd.read_parquet(ROOT / "checkpoints/ace_msalign_posneg/pretrained_msalign_clean464.parquet")[
        ["qid", "canon_ik14", "msalign_plus_z"]
    ].drop_duplicates(["qid", "canon_ik14"])
    df = d1.merge(d2, on=["qid", "canon_ik14"], how="left").merge(d3, on=["qid", "canon_ik14"], how="left")
    assert len(df) == len(d1)

    # Compute exact mode-aware ace_msalign_super_z and ace_msalign_v4v3_z
    ma_super = np.zeros(len(df), dtype=np.float64)
    ma_v4v3 = np.zeros(len(df), dtype=np.float64)
    for qid, g in df.groupby("qid", sort=False):
        idx = g.index.to_numpy()
        pnl = str(g["panel"].iloc[0])
        mg = "na_k" if pnl == "na_k" else str(g["mode_group"].iloc[0])
        zv4 = z1d(g["ace_msalign_v4_allpol_hyb_strict"].to_numpy())
        zv3 = z1d(g["ace_msalign_v3_bins_lm_strict"].to_numpy())
        zpre = z1d(g["msalign_plus_z"].to_numpy())
        ma_v4v3[idx] = z1d(0.85 * zv4 + 0.15 * zv3)
        if mg in ("pos_only", "dual_mode"):
            ma_super[idx] = z1d(0.55 * zv4 + 0.45 * zpre)
        else:
            ma_super[idx] = z1d(0.85 * zv4 + 0.15 * zv3)
    df["ace_msalign_v4v3_z"] = ma_v4v3
    df["ace_msalign_super_z"] = ma_super
    return df


def main() -> None:
    df = load_merged_oof464()
    cfg10 = json.loads((SUBMIT / "v10_neon_config.json").read_text(encoding="utf-8"))

    all_cols = [
        "jnliang_v10", "jnliang_v10_cv", "glacier_posneg", "fiora_v2_hyb", "iceberg_posneg",
        "isomercross_pro", "s2v2_fused", "ulv2_fused", "dreams_10226_fused", "fpnet_fold0",
        "ace_msalign_v4_allpol_hyb_strict", "ace_msalign_v3_bins_lm_strict",
        "msalign_plus_z", "ace_msalign_v4v3_z", "ace_msalign_super_z",
    ] + list(av10.COSMO_MODEL_NAMES)

    raw: dict[str, dict[str, np.ndarray]] = {c: {} for c in all_cols}
    zm: dict[str, dict[str, np.ndarray]] = {c: {} for c in all_cols}
    it_q: dict[str, np.ndarray] = {}
    smis_q: dict[str, list[str]] = {}
    z_pop: dict[str, np.ndarray] = {}
    qmeta_rows = []
    for q, g in df.groupby("qid", sort=False):
        qs = str(q)
        it_q[qs] = g["is_true"].to_numpy(dtype=bool)
        smis_q[qs] = g["canon_smiles"].astype(str).tolist()
        pnl = str(g["panel"].iloc[0])
        mg = "na_k" if pnl == "na_k" else str(g["mode_group"].iloc[0])
        qmeta_rows.append({"qid": qs, "panel": pnl, "mode": mg, "ik": str(g["true_ik14"].iloc[0])})
        for c in all_cols:
            a = g[c].to_numpy(dtype=np.float64)
            raw[c][qs] = a
            zm[c][qs] = z1d(a)
        pop = (
            g["pcl_lsid"].fillna(0).to_numpy(dtype=np.float64)
            + g["pcl_lpmid"].fillna(0).to_numpy(dtype=np.float64)
            + 0.5 * np.log1p(g["pcl_lotus_refs"].fillna(0).to_numpy(dtype=np.float64))
            + 1.0 * (g["pcl_np"].fillna(0).to_numpy(dtype=np.float64) > 0)
        )
        z_pop[qs] = z1d(pop)
    qmeta = pd.DataFrame(qmeta_rows)

    def get_base_vec(aname: str, v10c: str, q: str, m: str) -> np.ndarray:
        if aname == "sanpier_6P_proxy":
            return (0.25 * zm["iceberg_posneg"][q] + 0.25 * zm["glacier_posneg"][q] + 0.50 * zm[v10c][q]) if m in ("pos_only", "dual_mode") else zm[v10c][q]
        if aname == "weak_v4g_proxy":
            fpb = zm["fpnet_fold0"][q] if np.isfinite(raw["fpnet_fold0"][q]).sum() >= 2 else zm["s2v2_fused"][q]
            return 0.55 * fpb + 0.45 * z_pop[q]
        return zm[v10c][q]

    def build_dmap(v10c: str, q: str) -> dict[str, dict[str, float]]:
        smis = smis_q[q]
        d = {
            "v10": {smis[i]: float(raw[v10c][q][i]) for i in range(len(smis))},
            "v9": {smis[i]: float(raw[v10c][q][i]) for i in range(len(smis))},
            "cp": {smis[i]: float(raw[v10c][q][i]) for i in range(len(smis))},
            "v11": {smis[i]: float(raw[v10c][q][i]) for i in range(len(smis))},
            "orig_gl": {smis[i]: float(raw["glacier_posneg"][q][i]) for i in range(len(smis))},
            "orig_ice": {smis[i]: float(raw["iceberg_posneg"][q][i]) for i in range(len(smis))},
            "gl_posneg": {smis[i]: float(raw["glacier_posneg"][q][i]) for i in range(len(smis))},
            "fiora_posneg": {smis[i]: float(raw["fiora_v2_hyb"][q][i]) for i in range(len(smis))},
            "ice_posneg": {smis[i]: float(raw["iceberg_posneg"][q][i]) for i in range(len(smis))},
            "isomercross": {smis[i]: float(raw["isomercross_pro"][q][i]) for i in range(len(smis))},
            "s2fp_10226": {smis[i]: float(raw["s2v2_fused"][q][i]) for i in range(len(smis))},
            "ultrams_10226": {smis[i]: float(raw["ulv2_fused"][q][i]) for i in range(len(smis))},
            "dreams_10226": {smis[i]: float(raw["dreams_10226_fused"][q][i]) for i in range(len(smis))},
            "ace_msalign_v4v3": {smis[i]: float(raw["ace_msalign_v4v3_z"][q][i]) for i in range(len(smis))},
            "pretrained_msalign": {smis[i]: float(raw["msalign_plus_z"][q][i]) for i in range(len(smis))},
            "ace_msalign_super": {smis[i]: float(raw["ace_msalign_super_z"][q][i]) for i in range(len(smis))},
        }
        for cm in av10.COSMO_MODEL_NAMES:
            d[cm] = {smis[i]: float(raw[cm][q][i]) for i in range(len(smis))}
        return d

    # ==========================================================================
    # PART 1: Calibrate Mode-Specific msalign_alpha on 23-Model Hybrid Z-RRF C1
    # ==========================================================================
    print("=" * 95)
    print("PART 1: 23-MODEL MODE-AWARE HYBRID Z-RRF C1 CALIBRATION (exact rerank_multi_hybrid_zrrf_v10)")
    print("=" * 95)

    def eval_c1(msalign_alpha_by_mode: dict[str, float], split_2ch: bool = True) -> dict[str, Any]:
        out = {}
        for sub_n, sub_qm in (("enp241", qmeta[qmeta["panel"] == "val_enveda_np"]), ("c464", qmeta)):
            out[sub_n] = {}
            for aname, v10c in (
                ("sanpier_6P_proxy", "jnliang_v10_cv"),
                ("weak_v4g_proxy", "jnliang_v10_cv"),
                ("V10_cv", "jnliang_v10_cv"),
                ("V10_final", "jnliang_v10"),
            ):
                m_base, m_new = [], []
                by_m = defaultdict(list)
                by_m_b = defaultdict(list)
                for r in sub_qm.itertuples(index=False):
                    q, m = r.qid, r.mode
                    t = int(np.argmax(it_q[q]))
                    smis = smis_q[q]
                    base = get_base_vec(aname, v10c, q, m)
                    ob = np.argsort(-base, kind="mergesort")
                    rkb = int(np.where(ob == t)[0][0]) + 1
                    mb = 1.0 / rkb if rkb <= 25 else 0.0
                    cur_L = [smis[int(i)] for i in ob[:25]]
                    tail = cur_L[1:]
                    w21 = av10.select_v10_21model_weights(m, cfg_fusion=cfg10["fusion"], cfg_cosmo=cfg10["cosmorin_neon"], has_cosmorin=True)
                    a_ma = float(msalign_alpha_by_mode.get(m, 0.0))
                    wmap = {k: v * (1.0 - a_ma) for k, v in w21.items()}
                    if a_ma > 0.0:
                        if split_2ch:
                            if m in ("pos_only", "dual_mode"):
                                wmap["ace_msalign_v4v3"] = a_ma * 0.55
                                wmap["pretrained_msalign"] = a_ma * 0.45
                            else:
                                wmap["ace_msalign_v4v3"] = a_ma
                        else:
                            wmap["ace_msalign_super"] = a_ma
                    dmap = build_dmap(v10c, q)
                    sdicts, lams = [], []
                    for nm, w in wmap.items():
                        if w > 0.0 and nm in dmap:
                            sdicts.append(dmap[nm])
                            lams.append(w)
                    order = av10.rerank_multi_hybrid_zrrf_v10(
                        tail,
                        [1.0 / (i + 2) for i in range(len(tail))],
                        ["F"] * len(tail),
                        sdicts, lams,
                        top_n=len(tail), min_covered=2,
                        rrf_alpha=0.25, k_rrf=4.0, weighted_rrf=True,
                        sig_scale=1.25, unit_var_lin=False,
                    )
                    reord = [cur_L[0]] + [tail[i] for i in order]
                    true_s = smis[t]
                    rkn = (reord.index(true_s) + 1) if true_s in reord else 999
                    mn = 1.0 / rkn if rkn <= 25 else 0.0
                    m_base.append(mb)
                    m_new.append(mn)
                    by_m[m].append(mn)
                    by_m_b[m].append(mb)
                out[sub_n][aname] = {
                    "base": round(float(np.mean(m_base)), 5),
                    "mrr": round(float(np.mean(m_new)), 5),
                    "dMRR": round(float(np.mean(m_new) - np.mean(m_base)), 5),
                    "by_mode": {k: round(float(np.mean(v)), 5) for k, v in sorted(by_m.items())},
                    "by_mode_dMRR": {k: round(float(np.mean(by_m[k]) - np.mean(by_m_b[k])), 5) for k in sorted(by_m.keys())},
                }
        return out

    base_v10 = eval_c1({"pos_only": 0.0, "dual_mode": 0.0, "neg_only": 0.0, "na_k": 0.0}, split_2ch=True)
    print("\n[Baseline v10-neon 21m]:")
    for sub_n in ("enp241", "c464"):
        for an in ("sanpier_6P_proxy", "weak_v4g_proxy", "V10_cv", "V10_final"):
            r = base_v10[sub_n][an]
            print(f"  {sub_n:6s} | {an:16s} | mrr={r['mrr']:.5f} (d={r['dMRR']:+.5f}) | modes={r['by_mode']}")

    # Sweep per-mode alpha independently first
    print("\n[Per-Mode Alpha Sweep (2ch = v4v3 + pretrained vs 1ch = super)]:")
    for split_2ch in (True, False):
        tag = "2CH(v4v3+pre)" if split_2ch else "1CH(super)"
        print(f"\n  --- {tag} ---")
        for mode_t in ("pos_only", "dual_mode", "neg_only", "na_k"):
            for a in (0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.18, 0.22):
                amap = {"pos_only": 0.0, "dual_mode": 0.0, "neg_only": 0.0, "na_k": 0.0}
                amap[mode_t] = a
                res = eval_c1(amap, split_2ch=split_2ch)
                d_enp = [res["enp241"][an]["by_mode"].get(mode_t, 0.0) - base_v10["enp241"][an]["by_mode"].get(mode_t, 0.0) for an in ("sanpier_6P_proxy", "weak_v4g_proxy", "V10_cv", "V10_final")]
                d_c464 = [res["c464"][an]["by_mode"].get(mode_t, 0.0) - base_v10["c464"][an]["by_mode"].get(mode_t, 0.0) for an in ("sanpier_6P_proxy", "weak_v4g_proxy", "V10_cv", "V10_final")]
                print(
                    f"    mode={mode_t:9s} a={a:.2f} | "
                    f"enp d=[{', '.join(f'{x:+.5f}' for x in d_enp)}] (avg={np.mean(d_enp):+.5f}) | "
                    f"c464 d=[{', '.join(f'{x:+.5f}' for x in d_c464)}] (avg={np.mean(d_c464):+.5f})"
                )

    # ==========================================================================
    # PART 2: Blind11+Cosmo+MSAlign C2 Calibration (ALL_BLIND=169 & ENP_BLIND)
    # ==========================================================================
    print("\n" + "=" * 95)
    print("PART 2: BLIND11 + COSMO + MSALIGN C2 CALIBRATION (ALL_BLIND=169, ENP_BLIND)")
    print("=" * 95)

    cosmo_ens_q: dict[str, dict[str, float]] = {}
    for r in qmeta.itertuples(index=False):
        q = r.qid
        smis = smis_q[q]
        acc = sum(av10.COSMO_DEFAULT_WEIGHTS[cm] * zm[cm][q] for cm in av10.COSMO_MODEL_NAMES)
        cosmo_ens_q[q] = {smis[i]: float(acc[i]) for i in range(len(smis))}

    blind_qm = qmeta[qmeta["mode"].isin(["neg_only", "na_k"])]
    enp_blind_qm = blind_qm[blind_qm["panel"] == "val_enveda_np"]

    for w_ma in (0.0, 0.05, 0.08, 0.10, 0.12, 0.15, 0.18):
        for ma_agree in (False, True):
            if w_ma == 0.0 and ma_agree:
                continue
            for v10c_lbl, v10c in (("V10_cv", "jnliang_v10_cv"), ("V10_final", "jnliang_v10")):
                res_str = []
                for p_lbl, sub_qm in (("ALL_BLIND_169", blind_qm), ("ENP_BLIND", enp_blind_qm)):
                    w = l = n = fired = 0
                    dm_tot = 0.0
                    for r in sub_qm.itertuples(index=False):
                        q, m = r.qid, r.mode
                        t = int(np.argmax(it_q[q]))
                        smis = smis_q[q]
                        ob = np.argsort(-zm[v10c][q], kind="mergesort")
                        rkb = int(np.where(ob == t)[0][0]) + 1
                        mb = 1.0 / rkb if rkb <= 25 else 0.0
                        sf = [smis[int(i)] for i in ob[:25]]
                        if len(sf) < 2:
                            continue
                        pw = dict(av10.V10_BLIND_P_WEIGHTS_NAK if m == "na_k" else av10.V10_BLIND_P_WEIGHTS_DEFAULT)
                        wc = 0.15
                        rem_w = 1.0 - wc - w_ma
                        pw_use = {k: v * rem_w for k, v in pw.items()}
                        pw_use["cosmo_ens"] = wc
                        if w_ma > 0.0:
                            pw_use["ace_msalign_super"] = w_ma

                        dmap = build_dmap(v10c, q)
                        dmap["cosmo_ens"] = cosmo_ens_q[q]
                        Z_sf = {k: av10.zscore_dict_group(sf, dmap.get(k)) for k in set(pw_use.keys()) | {"gl_posneg", "fiora_posneg", "s2fp_10226", "ultrams_10226", "dreams_10226", "ace_msalign_super"}}
                        comp = np.zeros(len(sf), dtype=np.float64)
                        for idx_s, s in enumerate(sf):
                            num = den = 0.0
                            for mk, mv in pw_use.items():
                                if mv > 0 and mk in Z_sf and np.isfinite(Z_sf[mk].get(s, np.nan)):
                                    num += mv * Z_sf[mk][s]
                                    den += mv
                            comp[idx_s] = num / den if den > 0 else 0.0
                        logits = (comp - comp.max()) / 0.50
                        probs = np.exp(logits); probs /= probs.sum()
                        best_k = int(np.argmax(probs[1:])) + 1
                        if float(probs[best_k] - probs[0]) < 0.35:
                            continue
                        lead, chal = sf[0], sf[best_k]
                        fg = 0.5 * ((Z_sf["gl_posneg"][chal] - Z_sf["gl_posneg"][lead]) + (Z_sf["fiora_posneg"][chal] - Z_sf["fiora_posneg"][lead]))
                        if fg < 0.50:
                            continue
                        agree_ms = ("gl_posneg", "fiora_posneg", "s2fp_10226", "ultrams_10226", "dreams_10226") + (("ace_msalign_super",) if ma_agree else ())
                        n_ag = sum(1 for mk in agree_ms if Z_sf[mk][chal] > Z_sf[mk][lead])
                        req_ag = 4 if ma_agree else 3
                        if n_ag < req_ag:
                            continue
                        fired += 1
                        new_sf = [chal, lead] + [s for s in sf[1:] if s != chal]
                        rkn = (new_sf.index(smis[t]) + 1) if smis[t] in new_sf else 999
                        mn = 1.0 / rkn if rkn <= 25 else 0.0
                        dm_tot += (mn - mb)
                        if mn > mb + 1e-12: w += 1
                        elif mn < mb - 1e-12: l += 1
                        else: n += 1
                    wr = w / (w + l) if (w + l) > 0 else 1.0
                    dm = dm_tot / len(sub_qm)
                    res_str.append(f"{p_lbl}: fire={fired:2d} {w:2d}W/{l:2d}L/{n:1d}N WR={wr:.3f} dMRR={dm:+.5f}")
                print(f"  w_ma={w_ma:.2f} ma_ag={int(ma_agree)} | {v10c_lbl:9s} | {' || '.join(res_str)}")

    # ==========================================================================
    # PART 3: Ace v11b Unlock 1 — 6-Family weak/restpos Rank-1 Unlock
    # ==========================================================================
    print("\n" + "=" * 95)
    print("PART 3: ACE v11b UNLOCK 1 — 6-FAMILY WEAK/RESTPOS RANK-1 UNLOCK (ALL_COV_295 + ENP224 + sanpier_6P)")
    print("=" * 95)
    cov_qm = qmeta[qmeta["mode"].isin(["pos_only", "dual_mode"])]
    enp_cov = cov_qm[cov_qm["panel"] == "val_enveda_np"]

    def get_23m_vec(v10c: str, q: str, m: str, a_ma: float = 0.10) -> np.ndarray:
        w21 = av10.select_v10_21model_weights(m, cfg_fusion=cfg10["fusion"], cfg_cosmo=cfg10["cosmorin_neon"], has_cosmorin=True)
        vec = np.zeros_like(zm[v10c][q])
        col_map = {
            "v10": v10c, "v9": v10c, "cp": v10c, "v11": v10c,
            "orig_gl": "glacier_posneg", "orig_ice": "iceberg_posneg",
            "gl_posneg": "glacier_posneg", "fiora_posneg": "fiora_v2_hyb",
            "ice_posneg": "iceberg_posneg", "isomercross": "isomercross_pro",
            "s2fp_10226": "s2v2_fused", "ultrams_10226": "ulv2_fused", "dreams_10226": "dreams_10226_fused",
        }
        for cm in av10.COSMO_MODEL_NAMES:
            col_map[cm] = cm
        for k, w in w21.items():
            if w > 0:
                vec += w * (1.0 - a_ma) * zm[col_map[k]][q]
        vec += a_ma * zm["ace_msalign_super_z"][q]
        return z1d(vec)

    for tau_p, tau_fwd, min_fam, req_ma_pos, ma_gap_min in [
        (0.30, 0.50, 5, False, 0.0),
        (0.35, 0.55, 5, False, 0.0),
        (0.35, 0.60, 5, True, 0.0),
        (0.35, 0.60, 5, True, 0.30),
        (0.40, 0.65, 5, True, 0.0),
        (0.40, 0.65, 5, True, 0.30),
        (0.40, 0.70, 5, True, 0.0),
        (0.45, 0.70, 5, True, 0.0),
        (0.30, 0.50, 6, True, 0.0),
        (0.35, 0.55, 6, True, 0.0),
        (0.35, 0.60, 6, True, 0.0),
        (0.40, 0.65, 6, True, 0.0),
        (0.40, 0.70, 6, True, 0.0),
        (0.45, 0.75, 6, True, 0.0),
    ]:
        parts = []
        for aname, pqm, tag in [
            ("weak_v4g_proxy", cov_qm, "WEAK_COV295"),
            ("weak_v4g_proxy", enp_cov, "WEAK_ENP224"),
            ("sanpier_6P_proxy", cov_qm, "6P_COV295"),
        ]:
            w = l = n = fired = 0
            dm_tot = 0.0
            for r in pqm.itertuples(index=False):
                q, m = r.qid, r.mode
                t = int(np.argmax(it_q[q]))
                base = get_base_vec(aname, "jnliang_v10_cv", q, m)
                ob = np.argsort(-base, kind="mergesort")
                rkb = int(np.where(ob == t)[0][0]) + 1
                mb = 1.0 / rkb if rkb <= 25 else 0.0
                sf = ob[:25]
                if len(sf) < 2:
                    continue
                s23 = get_23m_vec("jnliang_v10_cv", q, m)[sf]
                logits = (s23 - s23.max()) / 0.50
                probs = np.exp(logits); probs /= probs.sum()
                best_k = int(np.argmax(probs[1:])) + 1
                if float(probs[best_k] - probs[0]) < tau_p:
                    continue
                li, ci = int(sf[0]), int(sf[best_k])
                fwd_g = float(np.mean([
                    zm["glacier_posneg"][q][ci] - zm["glacier_posneg"][q][li],
                    zm["fiora_v2_hyb"][q][ci] - zm["fiora_v2_hyb"][q][li],
                    zm["iceberg_posneg"][q][ci] - zm["iceberg_posneg"][q][li],
                ]))
                if fwd_g < tau_fwd:
                    continue
                ma_gap = float(zm["ace_msalign_super_z"][q][ci] - zm["ace_msalign_super_z"][q][li])
                if req_ma_pos and ma_gap < ma_gap_min:
                    continue
                cos8 = sum(av10.COSMO_DEFAULT_WEIGHTS[cm] * zm[cm][q] for cm in av10.COSMO_MODEL_NAMES)
                fp3 = 0.45 * zm["s2v2_fused"][q] + 0.15 * zm["ulv2_fused"][q] + 0.40 * zm["dreams_10226_fused"][q]
                # 6 orthogonal families: GL/ICE, FIORA v2, 3-Fam FP, Cosmorin8, V10, Ace-MSAlign+ Super
                fams = [
                    0.5 * (zm["glacier_posneg"][q][ci] + zm["iceberg_posneg"][q][ci]) > 0.5 * (zm["glacier_posneg"][q][li] + zm["iceberg_posneg"][q][li]),
                    zm["fiora_v2_hyb"][q][ci] > zm["fiora_v2_hyb"][q][li],
                    fp3[ci] > fp3[li],
                    cos8[ci] > cos8[li],
                    zm["jnliang_v10_cv"][q][ci] > zm["jnliang_v10_cv"][q][li],
                    zm["ace_msalign_super_z"][q][ci] > zm["ace_msalign_super_z"][q][li],
                ]
                if sum(fams) < min_fam:
                    continue
                fired += 1
                new_sf = [ci, li] + [int(x) for x in sf[1:] if int(x) != ci]
                rkn = (new_sf.index(t) + 1) if t in new_sf else 999
                mn = 1.0 / rkn if rkn <= 25 else 0.0
                dm_tot += (mn - mb)
                if mn > mb + 1e-12: w += 1
                elif mn < mb - 1e-12: l += 1
                else: n += 1
            wr = w / (w + l) if (w + l) > 0 else 1.0
            dm = dm_tot / len(pqm)
            parts.append(f"{tag}: f={fired:2d} {w:2d}W/{l:2d}L/{n:1d}N WR={wr:.3f} d={dm:+.5f}")
        print(f"  tp={tau_p:.2f} tf={tau_fwd:.2f} f>={min_fam} ma>{ma_gap_min:.2f} | " + " | ".join(parts))


if __name__ == "__main__":
    main()
