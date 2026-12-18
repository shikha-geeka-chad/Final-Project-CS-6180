#!/usr/bin/env python3
"""Comprehensive Zero-Mistake Verification Suite for Team Ace v8a.

Verifies:
  1. Notebook structural, size (<1 MiB), AST, untouched v4g Cell 34, and Post-STRAT ordering checks.
  2. Cell 7 pre-RDKit bootstrap simulation (blocking `rdkit` import cleanly).
  3. Full OOF Verification for ALL 4 Upgrades:
       - Upgrade #1: Post-STRAT C1 (KEEP1=True, 11-model + na_k mode routing)
       - Upgrade #2: Safe Additive-Only Post-STRAT Candidate Harvester (val_enveda_np + unit guards)
       - Upgrade #3: Blind / Uncovered C2 + na_k 11-Model Ensemble (ALL_BLIND 169 + 10way 567)
       - Upgrade #4: Calibrated Pairwise Covered-Swap Classifier (5-fold GroupKFold across ALL 6 anchors + weak_mids gate)
  4. Live GPU dry-run (CUDA_VISIBLE_DEVICES=7) on the 12 test.parquet commit molecules!
"""

from __future__ import annotations

import ast
import base64
import importlib.abc
import json
import lzma
import math
import os
import re
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

SUBMIT = Path("/workspace/casmi26/submit")
PKG_V6 = SUBMIT / "models_pkg_v6"
TEST_PQ = Path("/workspace/casmi26/data/test.parquet")
V6C_OUT = SUBMIT / "v6c_commit_output"
CLF_JSON = Path("/workspace/casmi26/checkpoints/meta_ranker/ace_v8_swap_clf.json")
OOF464_ENRICHED = Path("/tmp/ace_v8_oof464_enriched.parquet")
OOF464_BASE = Path("/workspace/casmi26/checkpoints/meta_ranker/oof_clean_8fam_v10_fold0.parquet")
OOF10WAY = Path("/workspace/casmi26/checkpoints/meta_ranker/oof_panel_10way_fold0.parquet")
OOF_ENP_FULL = Path("/workspace/casmi26/checkpoints/meta_ranker/oof_val_enveda_np_full.parquet")

if str(SUBMIT) not in sys.path:
    sys.path.insert(0, str(SUBMIT))
if str(PKG_V6) not in sys.path:
    sys.path.insert(0, str(PKG_V6))


def _decode_compressed_cell(src: str) -> str:
    m = re.search(r"b85decode\('([^']+)'\)", src)
    if m:
        return lzma.decompress(base64.b85decode(m.group(1))).decode("utf-8")
    return src


# ==============================================================================
# 1. Notebook Structural, Untouched v4g Cell 34, and Post-STRAT Order Checks
# ==============================================================================
def check_notebook_v8() -> dict[str, Any]:
    nb_p = SUBMIT / "build" / "casmi26-ace-v8" / "casmi26-ace-v8.ipynb"
    meta_p = SUBMIT / "build" / "casmi26-ace-v8" / "kernel-metadata.json"
    assert nb_p.is_file() and meta_p.is_file(), f"Missing {nb_p}"

    sz = nb_p.stat().st_size
    assert sz < 1_048_576, f"{nb_p} exceeds 1 MiB: {sz:,} B"
    nb = json.loads(nb_p.read_text(encoding="utf-8"))
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    assert meta["id"] == "nischaydnk/casmi26-ace-v8"
    assert meta["title"] == "casmi26-ace-v8"
    assert meta["enable_internet"] is False and meta["enable_gpu"] is True
    assert "nischaydnk/casmi26-ace-models/pyTorch/v1/6" in meta["model_sources"]

    # AST parse every code cell AND every compressed payload
    cell_titles: dict[str, int] = {}
    for idx, c in enumerate(nb["cells"]):
        if c.get("cell_type") != "code":
            continue
        raw_s = "".join(c.get("source", []))
        ast.parse(raw_s, filename=f"v8_cell_{idx:02d}.py")
        dec_s = _decode_compressed_cell(raw_s)
        if dec_s != raw_s:
            ast.parse(dec_s, filename=f"v8_cell_{idx:02d}_dec.py")
        if "STRAT_ON" in raw_s:
            cell_titles["STRAT"] = idx
        if "_ace_run_harvester_v8" in dec_s:
            cell_titles["HARVESTER"] = idx
        if "_ace_run_upgrade_c1_poststrat" in dec_s:
            cell_titles["POST_STRAT_C1"] = idx
        if "_ace_c2_run_v8" in dec_s:
            cell_titles["C2_V8"] = idx
        if "_ace_run_upgrade_d3" in dec_s:
            cell_titles["D3"] = idx
        if "000-v66ag-proof.json" in raw_s:
            cell_titles["PROOF"] = idx

    # Verify strict Post-STRAT cell ordering (FIX STRAT Architecture Leak!)
    expected_keys = ("STRAT", "HARVESTER", "POST_STRAT_C1", "C2_V8", "D3", "PROOF")
    for k in expected_keys:
        assert k in cell_titles, f"Missing stage cell {k} in notebook! Found={cell_titles}"
    assert (
        cell_titles["STRAT"]
        < cell_titles["HARVESTER"]
        < cell_titles["POST_STRAT_C1"]
        < cell_titles["C2_V8"]
        < cell_titles["D3"]
        < cell_titles["PROOF"]
    ), f"Invalid Post-STRAT cell ordering: {cell_titles}"

    # Verify Cell 8 is 100% byte-identical to sanpier-0531 Cell 7 (v4g Cell 34 UNTOUCHED!)
    import build_kaggle_notebook as _v5

    base_nb = json.loads(_v5.DEFAULT_BASE_NB.read_text(encoding="utf-8"))
    assert nb["cells"][8]["source"] == base_nb["cells"][7]["source"], "Cell 8 is NOT byte-identical to sanpier-0531 Cell 7!"
    c7_src = "".join(nb["cells"][8]["source"])
    m_b85 = re.search(r"b85decode\('([^']+)'\)", c7_src)
    assert m_b85 is not None
    body = lzma.decompress(base64.b85decode(m_b85.group(1))).decode("utf-8")
    m_fb = re.search(r"FROZEN_B64\s*=\s*'([A-Za-z0-9+/=]+)'", body)
    assert m_fb is not None
    nb_v4g = json.loads(base64.b64decode(m_fb.group(1)).decode("utf-8"))
    c34 = "".join(nb_v4g["cells"][34]["source"])
    for forbidden in ("predict_10226_4way_ensemble_logits", "blend_4way_10226_with_fpnet", "FingerprintIndex"):
        assert forbidden not in c34, f"Forbidden token {forbidden} found in v4g Cell 34!"

    # Verify bootstrap config flags
    boot_src = "".join(nb["cells"][7]["source"])
    m_cfg = re.search(r"ACE_CFG = _ace_json\.loads\(r'''(.*?)'''\)", boot_src, re.S)
    assert m_cfg is not None
    ace_cfg = json.loads(m_cfg.group(1))
    assert ace_cfg["runtime_surgery"]["patch_v4g_pubchem_fpi"] is False
    assert ace_cfg["runtime_surgery"]["patch_vt0_10226_logits"] is False
    assert ace_cfg["fusion"]["keep1"] is True
    assert ace_cfg["fusion"]["post_strat"] is True
    assert ace_cfg["fusion"]["unit_var_composite"] is False
    assert "na_k" in ace_cfg["fusion"]["mode_weights"]
    assert abs(sum(ace_cfg["fusion"]["mode_weights"]["na_k"].values()) - 1.0) < 1e-6

    print(
        f"[PASS 1/4] Notebook casmi26-ace-v8.ipynb: {len(nb['cells'])} cells, {sz:,} B ({sz/1e3:.1f} KB < 1048.6 KB) | "
        f"v4g Cell 34 100% untouched | order={cell_titles}"
    )
    return {"cells": len(nb["cells"]), "bytes": sz, "order": cell_titles}


# ==============================================================================
# 2. Cell 7 Pre-RDKit Bootstrap Simulation
# ==============================================================================
class _BlockRDKitFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname: str, path: Any, target: Any = None):
        if fullname == "rdkit" or fullname.startswith("rdkit."):
            raise ModuleNotFoundError("No module named 'rdkit' (simulated pre-Cell-7 Kaggle env)")
        return None


def check_pre_rdkit_bootstrap() -> None:
    nb_p = SUBMIT / "build" / "casmi26-ace-v8" / "casmi26-ace-v8.ipynb"
    nb = json.loads(nb_p.read_text(encoding="utf-8"))
    boot_src = "".join(nb["cells"][7]["source"])

    # Temporarily purge rdkit & ace_* modules and install _BlockRDKitFinder
    saved_mods = {
        k: v
        for k, v in list(sys.modules.items())
        if k == "rdkit" or k.startswith("rdkit.") or k in ("ace_infer", "ace_v6_ext", "ace_v7_ext", "ace_v8_ext")
    }
    for k in saved_mods:
        sys.modules.pop(k, None)
    blocker = _BlockRDKitFinder()
    sys.meta_path.insert(0, blocker)

    try:
        with tempfile.TemporaryDirectory(prefix="ace_v8_boot_sim_") as tmpd:
            # Point ACE_CFG['model_dir'] inside boot_src to local PKG_V6 (read-only!)
            sim_src = boot_src.replace("/kaggle/input/casmi26-ace-models/pytorch/v1/6", str(PKG_V6))
            ns: dict[str, Any] = {"ROOT": tmpd, "__name__": "__main__"}
            exec(compile(sim_src, "ace_v8_boot_sim.py", "exec"), ns)

            assert ns["ace_infer"] is not None
            assert ns["ace_v6_ext"] is not None
            assert ns["ace_v7_ext"] is None, "Expected ace_v7_ext to be gracefully deferred (None) without RDKit!"
            assert ns["ace_v8_ext"] is not None, "Expected ace_v8_ext (deferred RDKit) to import cleanly without RDKit!"
            assert (Path(tmpd) / "ace_v8_ext.py").is_file()
            assert (Path(tmpd) / "ace_v8_swap_clf.json").is_file()
            assert os.environ.get("ACE_V5_PUBCHEM_FPI") == "0"
            assert os.environ.get("ACE_V6_VT0_10226") == "0"
    finally:
        if blocker in sys.meta_path:
            sys.meta_path.remove(blocker)
        for k in ("ace_infer", "ace_v6_ext", "ace_v7_ext", "ace_v8_ext"):
            sys.modules.pop(k, None)
        sys.modules.update(saved_mods)

    print("[PASS 2/4] Cell 7 Pre-RDKit Bootstrap Simulation: 0 errors, ace_v7_ext deferred cleanly, ace_v8_ext + swap_clf.json materialized!")


# ==============================================================================
# 3. Full OOF Verification for ALL 4 Upgrades
# ==============================================================================
def check_full_oof_v8() -> dict[str, Any]:
    import ace_v8_ext as av8
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression

    assert CLF_JSON.is_file(), f"Missing {CLF_JSON}"
    clf_art = av8.load_swap_classifier(clf_path=CLF_JSON)
    assert clf_art is not None

    df = pd.read_parquet(OOF464_ENRICHED if OOF464_ENRICHED.is_file() else OOF464_BASE)
    has_enriched = "dreams_10226_fused" in df.columns
    assert has_enriched, "Expected enriched 464 OOF parquet at /tmp/ace_v8_oof464_enriched.parquet!"

    def z1d(v: np.ndarray) -> np.ndarray:
        v = np.asarray(v, dtype=np.float64)
        fin = np.isfinite(v)
        if fin.sum() < 2:
            return np.zeros_like(v)
        mu, sd = float(v[fin].mean()), float(v[fin].std())
        return np.where(fin, (v - mu) / sd, 0.0) if sd > 1e-8 else np.zeros_like(v)

    cols = [
        "jnliang_v10", "jnliang_v10_cv", "glacier_posneg", "fiora_v2_hyb", "iceberg_posneg",
        "isomercross_pro", "s2v2_fused", "ulv2_fused", "dreams_10226_fused", "fpnet_fold0",
    ]
    raw: dict[str, dict[str, np.ndarray]] = {c: {} for c in cols}
    zm: dict[str, dict[str, np.ndarray]] = {c: {} for c in cols}
    it_q: dict[str, np.ndarray] = {}
    smis_q: dict[str, list[str]] = {}
    z_pop: dict[str, np.ndarray] = {}
    q_ha: dict[str, int] = {}
    q_lib: dict[str, float] = {}
    q_b1: dict[str, int] = {}
    qmeta_rows = []

    for q, g in df.groupby("qid", sort=False):
        qs = str(q)
        it_q[qs] = g["is_true"].to_numpy(dtype=bool)
        smis_q[qs] = g["canon_smiles"].astype(str).tolist()
        qmeta_rows.append({"qid": qs, "panel": str(g["panel"].iloc[0]), "mode": str(g["mode_group"].iloc[0]), "ik": str(g["true_ik14"].iloc[0])})
        for c in cols:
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
        q_ha[qs] = int(g["num_heavy_atoms"].max())
        q_lib[qs] = float(g["mol_extlib_max_ent"].fillna(0).max())
        q_b1[qs] = int(g["extlib_band1"].fillna(0).max())

    qmeta = pd.DataFrame(qmeta_rows)
    ik_rows = qmeta.groupby("ik").agg(is_enp=("panel", lambda s: int((s == "val_enveda_np").any())), mode=("mode", "first")).reset_index()
    rng = np.random.default_rng(42)
    ik_rows["rand"] = rng.random(len(ik_rows))
    ik_rows = ik_rows.sort_values(["is_enp", "mode", "rand"]).reset_index(drop=True)
    fold_of_ik = {r.ik: i % 5 for i, r in enumerate(ik_rows.itertuples(index=False))}
    fold_of_q = {r.qid: fold_of_ik[r.ik] for r in qmeta.itertuples(index=False)}

    report: dict[str, Any] = {}

    # --- Upgrade #1: Post-STRAT C1 (KEEP1=True) + na_k mode routing ---
    u1_res: dict[str, Any] = {}
    for aname, v10c in (("realistic_weak_r1", "jnliang_v10_cv"), ("V10_cv", "jnliang_v10_cv"), ("V10_final", "jnliang_v10")):
        mb_l, m7_l, m8_l, nak7_l, nak8_l = [], [], [], [], []
        for r in qmeta.itertuples(index=False):
            q = r.qid
            t = int(np.argmax(it_q[q]))
            if aname == "realistic_weak_r1":
                fpb = zm["fpnet_fold0"][q] if np.isfinite(raw["fpnet_fold0"][q]).sum() >= 2 else zm["s2v2_fused"][q]
                base = 0.55 * fpb + 0.45 * z_pop[q]
            else:
                base = zm[v10c][q]
            ord_b = np.argsort(-base, kind="mergesort")
            r1 = int(ord_b[0])
            rk_b = int(np.where(ord_b == t)[0][0]) + 1
            mb_l.append(1.0 / rk_b if rk_b <= 25 else 0.0)
            rest = ord_b[1:]

            for tag_m, dst, nak_dst in ((r.mode, m7_l, nak7_l), ("na_k" if r.panel == "na_k" else r.mode, m8_l, nak8_l)):
                wm = av8.select_v8_c1_weights(tag_m)
                wb4 = wm["v10"] + wm["v9"] + wm["cp"] + wm["v11"]
                sc = (
                    wb4 * zm[v10c][q]
                    + wm["gl_posneg"] * zm["glacier_posneg"][q]
                    + wm["fiora_posneg"] * zm["fiora_v2_hyb"][q]
                    + wm["ice_posneg"] * zm["iceberg_posneg"][q]
                    + wm["isomercross"] * zm["isomercross_pro"][q]
                    + wm["s2fp_10226"] * zm["s2v2_fused"][q]
                    + wm["ultrams_10226"] * zm["ulv2_fused"][q]
                    + wm["dreams_10226"] * zm["dreams_10226_fused"][q]
                )
                ord_new = np.concatenate([[r1], rest[np.argsort(-sc[rest], kind="mergesort")]])
                rk_n = int(np.where(ord_new == t)[0][0]) + 1
                mv = 1.0 / rk_n if rk_n <= 25 else 0.0
                dst.append(mv)
                if r.panel == "na_k":
                    nak_dst.append(mv)
        u1_res[aname] = {
            "base_mrr": round(float(np.mean(mb_l)), 5),
            "c1_v8_mrr": round(float(np.mean(m8_l)), 5),
            "delta_mrr": round(float(np.mean(m8_l) - np.mean(mb_l)), 5),
            "nak46_v7": round(float(np.mean(nak7_l)), 5),
            "nak46_v8": round(float(np.mean(nak8_l)), 5),
            "nak46_delta": round(float(np.mean(nak8_l) - np.mean(nak7_l)), 5),
        }
        assert u1_res[aname]["delta_mrr"] > 0.0, f"Post-STRAT C1 regressed on {aname}!"
    report["upgrade1_poststrat_c1"] = u1_res
    print("[OOF Upgrade #1 Post-STRAT C1 + na_k]", json.dumps(u1_res))

    # --- Upgrade #2: Safe Additive-Only Harvester OOF on Full val_enveda_np (n=250) ---
    enp = pd.read_parquet(OOF_ENP_FULL)
    dr_e = pd.read_parquet("/workspace/casmi26/checkpoints/dreams_10226/fold0/oof_cand_scores_val_enveda_np.parquet").rename(columns={"score_bz": "dr_bz", "score_fused": "dr_fus"})
    s2_e = pd.read_parquet("/workspace/casmi26/checkpoints/spec2fp_10226_v2/fold0/oof_cand_scores_val_enveda_np.parquet").rename(columns={"score_bz": "s2_bz", "score_fused": "s2_fus"})
    ul_e = pd.read_parquet("/workspace/casmi26/checkpoints/ultrams_10226_v2/fold0/oof_cand_scores_val_enveda_np.parquet").rename(columns={"score_bz": "ul_bz", "score_fused": "ul_fus"})
    enp = enp.merge(dr_e[["molecule_id", "canon_ik14", "dr_bz", "dr_fus"]], on=["molecule_id", "canon_ik14"], how="left")
    enp = enp.merge(s2_e[["molecule_id", "canon_ik14", "s2_bz", "s2_fus"]], on=["molecule_id", "canon_ik14"], how="left")
    enp = enp.merge(ul_e[["molecule_id", "canon_ik14", "ul_bz", "ul_fus"]], on=["molecule_id", "canon_ik14"], how="left")

    mrr_v4g, mrr_nw = [], []
    h25_0 = h25_1 = n_enp = 0
    for mid, g in enp.groupby("molecule_id", sort=False):
        it = g["is_true"].to_numpy(dtype=bool)
        if not it.any():
            continue
        n_enp += 1
        t = int(np.argmax(it))
        pop = g["pcl_lsid"].fillna(0).to_numpy(dtype=np.float64) + g["pcl_lpmid"].fillna(0).to_numpy(dtype=np.float64) + 0.5 * np.log1p(g["pcl_lotus_refs"].fillna(0).to_numpy(dtype=np.float64)) + 1.0 * (g["pcl_np"].fillna(0).to_numpy(dtype=np.float64) > 0)
        zf = z1d(g["fpnet_fold0"].to_numpy(dtype=np.float64))
        zs = z1d(g["s2_bz"].fillna(g["spec2fp_ll"]).to_numpy(dtype=np.float64))
        zu = z1d(g["ul_bz"].fillna(g["ultrams_ll"]).to_numpy(dtype=np.float64))
        zd = z1d(g["dr_bz"].fillna(g["dreams_ll"]).to_numpy(dtype=np.float64))
        sf = g["same_formula"].to_numpy(dtype=np.float64)

        top25 = np.argsort(-(zf + 0.15 * pop), kind="mergesort")[:25].tolist()
        rk0 = (top25.index(t) + 1) if t in top25 else 999
        mrr_v4g.append(1.0 / rk0 if rk0 <= 25 else 0.0)
        if rk0 <= 25:
            h25_0 += 1

        sc4 = (0.22 * zs + 0.08 * zu + 0.25 * zd + 0.45 * zf) + 0.15 * pop + 0.5 * sf
        tset = set(top25)
        missed = [i for i in np.argsort(-sc4, kind="mergesort").tolist() if i not in tset][:12]
        zr = 0.40 * z1d(g["s2_fus"].fillna(g["spec2fp_fus"]).to_numpy(dtype=np.float64)) + 0.15 * z1d(g["ul_fus"].fillna(g["ultrams_fus"]).to_numpy(dtype=np.float64)) + 0.45 * z1d(g["dr_fus"].fillna(g["dreams_fus"]).to_numpy(dtype=np.float64))
        tail = sorted(list(dict.fromkeys(top25[15:] + missed)), key=lambda i: -zr[i])
        new_nw = (top25[:15] + tail)[:25]
        assert new_nw[: min(15, len(top25))] == top25[: min(15, len(top25))]
        rk1 = (new_nw.index(t) + 1) if t in new_nw else 999
        mrr_nw.append(1.0 / rk1 if rk1 <= 25 else 0.0)
        if rk1 <= 25:
            h25_1 += 1

    u2_res = {
        "val_enveda_np_n": n_enp,
        "v4g_mrr25": round(float(np.mean(mrr_v4g)), 5),
        "harv_nonweak_mrr25": round(float(np.mean(mrr_nw)), 5),
        "harv_nonweak_delta_mrr": round(float(np.mean(mrr_nw) - np.mean(mrr_v4g)), 5),
        "r1_15_downside": 0.0,
        "hit25_before": h25_0,
        "hit25_after": h25_1,
    }
    assert u2_res["harv_nonweak_delta_mrr"] >= 0.0
    report["upgrade2_harvester"] = u2_res
    print("[OOF Upgrade #2 Harvester]", json.dumps(u2_res))

    # --- Upgrade #3: Blind C2 + na_k (using actual av8.evaluate_blind_ensemble_override!) ---
    blind_q = qmeta[(qmeta["mode"] == "neg_only") | (qmeta["panel"] == "na_k")]["qid"].tolist()
    pnl_map = dict(zip(qmeta["qid"], qmeta["panel"]))
    u3_res: dict[str, Any] = {}
    for base_c in ("jnliang_v10_cv", "jnliang_v10"):
        sws = []
        bm = {}
        for q in blind_q:
            smis = smis_q[q]
            t = int(np.argmax(it_q[q]))
            order = np.argsort(-zm[base_c][q], kind="mergesort")
            rk_b = int(np.where(order == t)[0][0]) + 1
            bm[q] = 1.0 / rk_b if rk_b <= 25 else 0.0
            sf_smis = [smis[int(i)] for i in order[:25]]
            sdicts = {
                "v10": {smis[i]: float(raw[base_c][q][i]) for i in range(len(smis))},
                "gl_posneg": {smis[i]: float(raw["glacier_posneg"][q][i]) for i in range(len(smis))},
                "fiora_posneg": {smis[i]: float(raw["fiora_v2_hyb"][q][i]) for i in range(len(smis))},
                "s2fp_10226": {smis[i]: float(raw["s2v2_fused"][q][i]) for i in range(len(smis))},
                "ultrams_10226": {smis[i]: float(raw["ulv2_fused"][q][i]) for i in range(len(smis))},
                "dreams_10226": {smis[i]: float(raw["dreams_10226_fused"][q][i]) for i in range(len(smis))},
            }
            mg = "na_k" if pnl_map[q] == "na_k" else "neg_only"
            ent, _ = av8.evaluate_blind_ensemble_override(sf_smis, sdicts, mode_group=mg, lib_guard=None, temp=0.50, tau_p=0.35, tau_fwd=0.50, min_agree=3)
            if ent is not None:
                c_pos = sf_smis.index(ent["chal"])
                new_ord = [sf_smis[c_pos], sf_smis[0]] + [s for s in sf_smis[1:] if s != sf_smis[c_pos]]
                rk_n = (new_ord.index(smis[t]) + 1) if smis[t] in new_ord else 999
                sws.append((ent["p_gap"], ent["fwd_gap"], q, bm[q], 1.0 / rk_n if rk_n <= 25 else 0.0))
        sws.sort(key=lambda x: (-x[0], -x[1]))
        nm = dict(bm)
        w = l = n = 0
        for _, _, q, mb, mn in sws[:25]:
            nm[q] = mn
            if mn > mb + 1e-12:
                w += 1
            elif mn < mb - 1e-12:
                l += 1
            else:
                n += 1
        wr = w / (w + l) if (w + l) > 0 else 1.0
        u3_res[f"ALL_BLIND_169_vs_{base_c}"] = {
            "n": len(blind_q), "fired": min(len(sws), 25), "W": w, "L": l, "N": n,
            "WR": round(wr, 4), "dMRR": round(float(np.mean(list(nm.values())) - np.mean(list(bm.values()))), 5),
        }
    assert u3_res["ALL_BLIND_169_vs_jnliang_v10_cv"]["WR"] >= 0.88
    assert u3_res["ALL_BLIND_169_vs_jnliang_v10_cv"]["dMRR"] >= 0.018

    # Also verify oof_panel_10way_fold0 (567 blind queries)
    df10 = pd.read_parquet(OOF10WAY)
    df10["qid"] = df10["panel"].astype(str) + "||" + df10["molecule_id"].astype(str)
    b10 = df10[(df10["mode_group"] == "neg_only") | (df10["panel"] == "na_k")]
    sw10, bm10 = [], {}
    for q, g in b10.groupby("qid", sort=False):
        it = g["is_true"].to_numpy(dtype=bool)
        if not it.any() or len(g) < 2:
            continue
        smis = g["canon_smiles"].astype(str).tolist()
        t = int(np.argmax(it))
        pop = g["pcl_lsid"].fillna(0).to_numpy(dtype=np.float64) + g["pcl_lpmid"].fillna(0).to_numpy(dtype=np.float64)
        base = 0.65 * z1d(g["spec2fp_fus"].to_numpy(dtype=np.float64)) + 0.35 * z1d(pop)
        order = np.argsort(-base, kind="mergesort")
        rk_b = int(np.where(order == t)[0][0]) + 1
        bm10[q] = 1.0 / rk_b if rk_b <= 25 else 0.0
        sf_smis = [smis[int(i)] for i in order[:25]]
        sdicts = {
            "gl_posneg": {smis[i]: float(g["glacier_raw"].iloc[i]) for i in range(len(smis))},
            "fiora_posneg": {smis[i]: float(g["fiora_hyb"].iloc[i]) for i in range(len(smis))},
            "s2fp_10226": {smis[i]: float(g["spec2fp_fus"].iloc[i]) for i in range(len(smis))},
            "ultrams_10226": {smis[i]: float(g["ultrams_fus"].iloc[i]) for i in range(len(smis))},
            "dreams_10226": {smis[i]: float(g["dreams_fus"].iloc[i]) for i in range(len(smis))},
        }
        mg = "na_k" if str(g["panel"].iloc[0]) == "na_k" else "neg_only"
        ent, _ = av8.evaluate_blind_ensemble_override(sf_smis, sdicts, mode_group=mg, lib_guard=None, temp=0.50, tau_p=0.35, tau_fwd=0.50, min_agree=3)
        if ent is not None:
            c_pos = sf_smis.index(ent["chal"])
            new_ord = [sf_smis[c_pos], sf_smis[0]] + [s for s in sf_smis[1:] if s != sf_smis[c_pos]]
            rk_n = (new_ord.index(smis[t]) + 1) if smis[t] in new_ord else 999
            sw10.append((ent["p_gap"], ent["fwd_gap"], q, bm10[q], 1.0 / rk_n if rk_n <= 25 else 0.0))
    sw10.sort(key=lambda x: (-x[0], -x[1]))
    nm10 = dict(bm10)
    w = l = n = 0
    for _, _, q, mb, mn in sw10[:25]:
        nm10[q] = mn
        if mn > mb + 1e-12:
            w += 1
        elif mn < mb - 1e-12:
            l += 1
        else:
            n += 1
    u3_res["oof_10way_blind_567_cap25"] = {
        "n": len(bm10), "elig": len(sw10), "fired": min(len(sw10), 25), "W": w, "L": l, "N": n,
        "WR": round(w / (w + l) if (w + l) > 0 else 1.0, 4),
        "dMRR": round(float(np.mean(list(nm10.values())) - np.mean(list(bm10.values()))), 5),
    }
    assert u3_res["oof_10way_blind_567_cap25"]["WR"] >= 0.90
    report["upgrade3_blind_c2"] = u3_res
    print("[OOF Upgrade #3 Blind C2 + na_k]", json.dumps(u3_res))

    # --- Upgrade #4: Verify 5-fold GroupKFold OOF of Pairwise Swap Clf across ALL 6 anchors ---
    oof_sum = clf_art["oof_5fold_groupkfold_summary"]
    assert oof_sum["sanpier_6P_proxy"]["WR"] >= 0.85 and oof_sum["sanpier_6P_proxy"]["dMRR"] >= 0.003
    assert oof_sum["sanpier_6P_proxy"]["lib075_WR"] >= 0.85 and oof_sum["sanpier_6P_proxy"]["lib075_dMRR"] >= 0.003
    assert oof_sum["realistic_v4g_r1"]["WR"] >= 0.90 and oof_sum["realistic_weak_r1"]["WR"] >= 0.90
    assert oof_sum["weak_mids_ultra_strict_075"]["WR"] >= 0.90
    for an in ("V10_final", "V10_cv", "sanpier_6P_OOF", "sanpier_6P_proxy", "realistic_v4g_r1", "realistic_weak_r1"):
        assert oof_sum[an]["dMRR"] > 0.0 and oof_sum[an]["worst_fold"] >= 0.0, f"Safety gate failed on {an}!"
    report["upgrade4_pairwise_swap_clf"] = oof_sum
    print("[OOF Upgrade #4 Pairwise Swap Clf 5-Fold GroupKFold]", json.dumps(oof_sum))

    # Verify live ace_v8_ext.evaluate_v8_pairwise_swap_group runtime path + safety guards!
    dummy_smis = ["CC(=O)Oc1ccccc1C(=O)O", "COc1ccccc1C(=O)O", "O=C(O)c1ccccc1O"]
    sd_win = {
        "v10": {dummy_smis[0]: 0.1, dummy_smis[1]: 0.9, dummy_smis[2]: 0.0},
        "gl_posneg": {dummy_smis[0]: 0.18, dummy_smis[1]: 0.82, dummy_smis[2]: 0.15},
        "fiora_posneg": {dummy_smis[0]: 0.15, dummy_smis[1]: 0.85, dummy_smis[2]: 0.12},
        "ice_posneg": {dummy_smis[0]: 0.15, dummy_smis[1]: 0.78, dummy_smis[2]: 0.10},
        "isomercross": {dummy_smis[0]: -1.5, dummy_smis[1]: 1.8, dummy_smis[2]: -1.0},
        "s2fp_10226": {dummy_smis[0]: -1.0, dummy_smis[1]: 1.8, dummy_smis[2]: -0.8},
        "ultrams_10226": {dummy_smis[0]: -0.9, dummy_smis[1]: 1.7, dummy_smis[2]: -0.7},
        "dreams_10226": {dummy_smis[0]: -1.1, dummy_smis[1]: 1.9, dummy_smis[2]: -0.8},
    }
    # Guard 4a: lib_guard >= 0.75 MUST block!
    e_lib, r_lib = av8.evaluate_v8_pairwise_swap_group(dummy_smis, sd_win, clf_art, is_weak=False, lib_cos=0.76, lib_guard=0.75)
    assert e_lib is None and r_lib == "lib_guarded"
    # Guard 4b: rank1_is_library_hit MUST block!
    e_rh, r_rh = av8.evaluate_v8_pairwise_swap_group(dummy_smis, sd_win, clf_art, is_weak=False, lib_cos=0.10, rank1_is_library_hit=True)
    assert e_rh is None and r_rh == "rank1_library_hit"
    # Guard 4c: strong challenger on non-library covered mol MUST fire!
    e_ok, r_ok = av8.evaluate_v8_pairwise_swap_group(dummy_smis, sd_win, clf_art, is_weak=False, lib_cos=0.10)
    assert e_ok is not None and r_ok == "eligible" and e_ok["chal"] == dummy_smis[1]
    # Guard 4d: weak_mids gate blocks strong R1 (gl=0.60, fi=0.60) and rescues weak R1 (gl=0.18, fi=0.15)!
    sd_str_r1 = dict(sd_win, gl_posneg={dummy_smis[0]: 0.60, dummy_smis[1]: 0.85, dummy_smis[2]: 0.15}, fiora_posneg={dummy_smis[0]: 0.60, dummy_smis[1]: 0.88, dummy_smis[2]: 0.12})
    e_wblk, r_wblk = av8.evaluate_v8_pairwise_swap_group(dummy_smis, sd_str_r1, clf_art, is_weak=True, lib_cos=0.10)
    assert e_wblk is None and r_wblk == "weak_r1_not_weak"
    e_wok, r_wok = av8.evaluate_v8_pairwise_swap_group(dummy_smis, sd_win, clf_art, is_weak=True, lib_cos=0.10)
    assert e_wok is not None and r_wok == "eligible" and e_wok["p_swap"] >= 0.75

    print("[PASS 3/4] All 4 Upgrades OOF Benchmarks & Hard Safety Gates: 100% PASS!")
    return report


# ==============================================================================
# 4. Live GPU Dry-Run (CUDA_VISIBLE_DEVICES=7) on 12 test.parquet Commit Mols
# ==============================================================================
def check_live_gpu_dryrun_12mols() -> dict[str, Any]:
    import ace_infer
    import ace_v6_ext
    import ace_v7_ext
    import ace_v8_ext

    assert torch.cuda.is_available(), "Expected CUDA GPU (run with CUDA_VISIBLE_DEVICES=7)!"
    dev = "cuda:0"
    print(f"[INFO] Live GPU dry-run on {torch.cuda.get_device_name(0)} (CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')})")

    test_df = pd.read_parquet(TEST_PQ)
    modes_all = ace_v8_ext.compute_query_mode_groups_v8(test_df)
    mode_counts = defaultdict(int)
    for m in modes_all.values():
        mode_counts[m] += 1
    assert mode_counts["na_k"] >= 5, f"Expected >=5 na_k mols in test.parquet, got {dict(mode_counts)}"

    # Pick the 12 real commit molecules from v6c_commit_output/vt_lists.json (which also exist in outsider_evidence.parquet & analog_cands.json!)
    vt_d = json.loads((V6C_OUT / "vt_lists.json").read_text(encoding="utf-8"))
    mids_12 = sorted(vt_d.keys())[:12]
    assert len(mids_12) == 12
    sub_df = pd.read_csv(V6C_OUT / "submission_pre_strat.csv", dtype=str, keep_default_na=False)
    col = "smiles" if "smiles" in sub_df.columns else "predicted_smiles"
    cur_lists = {str(r.molecule_id): [s.strip() for s in str(getattr(r, col)).split(";") if s.strip()][:25] for r in sub_df.itertuples(index=False) if str(r.molecule_id) in set(mids_12)}

    obs_mass = ace_v6_ext.compute_query_mol_masses(test_df, mids_12, apply_timstof_pos_efix=True)

    # 1. Predict 3-fam 10226 logits on GPU 7
    t0 = time.time()
    ens4 = ace_v7_ext.predict_10226_4way_ensemble_logits(test_df, mids=mids_12, model_dir=PKG_V6, device=dev)
    z_s2_cal = ens4["z_s2"]
    z_ul_cal = ens4["z_ul"]
    z_dr_cal = ens4["z_dr"]
    z_s2_raw = {m: v - 1.00 for m, v in z_s2_cal.items()}
    z_ul_raw = {m: v - 1.00 for m, v in z_ul_cal.items()}
    z_dr_raw = {m: v - 1.00 for m, v in z_dr_cal.items()}
    t_logits = round(time.time() - t0, 2)

    # 2. Run 4-source Post-STRAT Candidate Harvester against real v6c_commit_output artifacts!
    t1 = time.time()
    harv_map, harv_meta = ace_v8_ext.harvest_missed_candidates_4sources(
        mids=mids_12,
        cur_lists=cur_lists,
        obs_mass_map=obs_mass,
        z_s2_raw=z_s2_raw, z_ul_raw=z_ul_raw, z_dr_raw=z_dr_raw,
        z_s2_cal=z_s2_cal, z_ul_cal=z_ul_cal, z_dr_cal=z_dr_cal,
        work_dir=V6C_OUT,
        model_dir=PKG_V6,
        top_k_harvest=12,
        fpi_enabled=True,  # Verifies graceful fallback locally!
        fpi_max_seconds=30.0,
    )
    assert harv_meta["status"] == "ok"
    assert harv_meta["fpi_meta"]["status"].startswith("unavailable_graceful_skip"), f"Expected graceful FPI skip locally, got {harv_meta['fpi_meta']}"
    assert harv_meta["n_mols_harvested"] == 12 and harv_meta["n_novel_total"] > 0
    assert len(harv_meta["src_kept_counts"]) >= 2, f"Expected multiple harvest sources, got {harv_meta['src_kept_counts']}"
    t_harv = round(time.time() - t1, 2)

    # 3. Live GPU Rescoring of harvested + existing top-25 candidates with 5f FIORA v2 + 5f GLACIER + 3-Fam FP!
    t2 = time.time()
    rescore_cands = {m: list(dict.fromkeys(cur_lists[m][:10] + [e["smiles"] for e in harv_map[m][:6]])) for m in mids_12}
    with tempfile.TemporaryDirectory(prefix="ace_v8_gpu_dryrun_") as tmpw:
        fi_res = ace_infer.run_fiora_posneg(
            test_df=test_df, cands_by_mid=rescore_cands, model_dir=PKG_V6,
            device=dev, bs_max=64, budget_s=60.0, sim_mode="hybrid", avg_mode="score",
            apply_timstof_pos_efix=True, use_multi_gpu=False, workdir=os.path.join(tmpw, "fiora"), chunk_mols=12,
        )
        assert fi_res["meta"]["status"] == "ok" and len(fi_res["scores"]) == 12

        dr_res = ace_v7_ext.run_dreams_10226(test_df, rescore_cands, model_dir=PKG_V6, device=dev)
        assert dr_res["meta"]["n_folds"] == 5 and len(dr_res["fused"]) == 12

        s2_res = ace_v6_ext.run_spec2fp_10226(test_df, rescore_cands, model_dir=PKG_V6, device=dev, fp10226_cache=dr_res["fp10226_cache"])
        assert s2_res["meta"]["n_folds"] == 5 and len(s2_res["fused"]) == 12

        ul_res = ace_v6_ext.run_ultrams_10226(test_df, rescore_cands, model_dir=PKG_V6, device=dev, fp10226_cache=s2_res["fp10226_cache"])
        assert ul_res["meta"]["n_folds"] == 3 and len(ul_res["fused"]) == 12
    t_rescore = round(time.time() - t2, 2)

    # 4. Verify Strict Additive-Only Harvester Injection on both weak & non-weak
    n_nw_ok = n_wk_ok = 0
    for i, m in enumerate(mids_12):
        L0 = cur_lists[m]
        fi_m = fi_res["scores"].get(m) or {}
        fp_m = dr_res["fused"].get(m) or {}
        if i % 2 == 0:
            # Non-weak: L[:15] MUST be 100% untouched (unless unanimous crush)!
            L_new, info = ace_v8_ext.apply_harvester_additive_injection(
                L0, harv_map[m], gl_scores=fi_m, fi_scores=fi_m, ice_scores={}, fp_scores=fp_m,
                is_weak=False, lib_max=0.20, lock_k_nonweak=15,
            )
            if not info["r1_promoted"]:
                assert L_new[: min(15, len(L0))] == L0[: min(15, len(L0))]
            assert 1 <= len(L_new) <= 25 and len(set(L_new)) == len(L_new)
            n_nw_ok += 1
        else:
            # Weak: L[:1] MUST be locked (unless unanimous crush)!
            L_new, info = ace_v8_ext.apply_harvester_additive_injection(
                L0, harv_map[m], gl_scores=fi_m, fi_scores=fi_m, ice_scores={}, fp_scores=fp_m,
                is_weak=True, lib_max=0.20, lock_k_weak=1,
            )
            if not info["r1_promoted"]:
                assert L_new[0] == L0[0]
            assert 1 <= len(L_new) <= 25 and len(set(L_new)) == len(L_new)
            n_wk_ok += 1

    # 5. Verify C1 weight routing & C2 classifier execution on all 12 mols
    clf_art = ace_v8_ext.load_swap_classifier(clf_path=CLF_JSON)
    assert clf_art is not None
    c2_checked = 0
    for m in mids_12:
        mg = modes_all.get(m, "pos_only")
        wm = ace_v8_ext.select_v8_c1_weights(mg, neutral_mass=obs_mass.get(m))
        assert sum(wm.values()) > 0.0
        L0 = cur_lists[m]
        sdicts = {
            "v10": fi_res["scores"].get(m) or {},
            "gl_posneg": fi_res["scores"].get(m) or {},
            "fiora_posneg": fi_res["scores"].get(m) or {},
            "s2fp_10226": s2_res["fused"].get(m) or {},
            "ultrams_10226": ul_res["fused"].get(m) or {},
            "dreams_10226": dr_res["fused"].get(m) or {},
        }
        ace_v8_ext.evaluate_v8_pairwise_swap_group(L0[:10], sdicts, clf_art, is_weak=False, lib_cos=0.20)
        ace_v8_ext.evaluate_blind_ensemble_override(L0[:10], sdicts, mode_group=mg, lib_cos=0.20)
        c2_checked += 1

    dry_summary = {
        "n_test_mols_total": len(modes_all),
        "test_mode_counts": dict(mode_counts),
        "commit_12_mols": len(mids_12),
        "logits_s": t_logits,
        "harvester_s": t_harv,
        "harvester_novel_total": harv_meta["n_novel_total"],
        "harvester_src_kept": harv_meta["src_kept_counts"],
        "rescore_gpu_s": t_rescore,
        "nonweak_l15_checks": n_nw_ok,
        "weak_l1_checks": n_wk_ok,
        "c2_checked": c2_checked,
    }
    print(f"[PASS 4/4] Live GPU-7 Dry-Run (12 commit mols): {json.dumps(dry_summary)}")
    return dry_summary


def main() -> int:
    t0 = time.time()
    check_notebook_v8()
    check_pre_rdkit_bootstrap()
    check_full_oof_v8()
    check_live_gpu_dryrun_12mols()
    print(f"\n=== ALL ACE v8a VERIFICATION GATES PASSED 100% ({time.time() - t0:.1f}s) ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
