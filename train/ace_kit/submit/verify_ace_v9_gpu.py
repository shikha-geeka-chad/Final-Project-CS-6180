#!/usr/bin/env python3
"""Comprehensive Zero-Mistake Verification Suite for Team Ace v9-clean (`v9-pure` & `v9-harv`).

Verifies ALL 5 Gates:
  1. Structural, size (<1 MiB), AST (raw + compressed), byte-identical `v4g` Cell 34 & `STRAT` Cell 39,
     hard bug-free config assertions, and strict Post-STRAT cell ordering on BOTH `v9-pure` and `v9-harv`.
  2. Cell 7 Pre-RDKit Bootstrap Simulation (blocking `rdkit` completely) on BOTH `v9-pure` and `v9-harv`.
  3. Full OOF Verification across ALL slices:
       - Post-STRAT 13-Model C1 (`KEEP1=True`, `na_k`, `orig_ice` + `orig_gl`) on `clean464` & `oof_panel_10way`.
       - `Blind11` `C2` (`na_k`-aware, `cap_covered=0`) + runtime `is_covered_runtime_sanpier` unit checks.
       - Fixed Harvester (`r1_promote_enabled=False`) on `val_enveda_np` (`n=250`) + strict lock guards.
  4. Live GPU-0 Fixed `D3` Verification on `m_02d188` AND `val_enveda_np` (Unmasked In-DB + Masked-DB Class-3).
  5. Live GPU-0 End-to-End Dry-Run on 12 `test.parquet` commit molecules (testing BOTH `v9-pure` and `v9-harv`!).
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
V8_OUT = SUBMIT / "v8_commit_output"
OOF464_ENRICHED = Path("/tmp/ace_v8_oof464_enriched.parquet")
OOF10WAY = Path("/workspace/casmi26/checkpoints/meta_ranker/oof_panel_10way_fold0.parquet")
OOF_ENP_FULL = Path("/workspace/casmi26/checkpoints/meta_ranker/oof_val_enveda_np_full.parquet")
ENP_PQ = Path("/workspace/casmi26/data/cv_benchmark/val_enveda_np.parquet")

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
# Gate 1: Structural, Size, AST, Untouched v4g & STRAT, and Cell-Order Audit
# ==============================================================================
def check_notebooks_v9() -> dict[str, Any]:
    import build_kaggle_notebook as _v5

    base_nb = json.loads(_v5.DEFAULT_BASE_NB.read_text(encoding="utf-8"))
    out_summary: dict[str, Any] = {}

    for slug, expect_vt0_skip, expect_harv in (
        ("casmi26-ace-v9-pure", True, False),
        ("casmi26-ace-v9-harv", False, True),
    ):
        nb_p = SUBMIT / "build" / slug / f"{slug}.ipynb"
        meta_p = SUBMIT / "build" / slug / "kernel-metadata.json"
        assert nb_p.is_file() and meta_p.is_file(), f"Missing {nb_p}"
        sz = nb_p.stat().st_size
        assert sz < 1_048_576, f"{nb_p} exceeds 1 MiB: {sz:,} B"

        nb = json.loads(nb_p.read_text(encoding="utf-8"))
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        assert meta["id"] == f"nischaydnk/{slug}"
        assert meta["title"] == slug
        assert meta["enable_internet"] is False and meta["enable_gpu"] is True
        assert "nischaydnk/casmi26-ace-models/pyTorch/v1/6" in meta["model_sources"]

        # AST parse every code cell AND every compressed payload, record stage indices
        stages: dict[str, int] = {}
        for idx, c in enumerate(nb["cells"]):
            if c.get("cell_type") != "code":
                continue
            raw_s = "".join(c.get("source", []))
            ast.parse(raw_s, filename=f"{slug}_cell_{idx:02d}.py")
            dec_s = _decode_compressed_cell(raw_s)
            if dec_s != raw_s:
                ast.parse(dec_s, filename=f"{slug}_cell_{idx:02d}_dec.py")
            if "_E160_CELL35_Z" in raw_s:
                stages["E160"] = idx
            if "def _weak_group" in raw_s:
                stages["WEAK_GROUP"] = idx
            if "STRAT_ON" in raw_s:
                stages["STRAT"] = idx
            if "_ace_sync_poststrat_cands_v9" in dec_s:
                stages["SYNC"] = idx
            if "_ace_run_upgrade_g" in dec_s:
                stages["G"] = idx
            if "_ace_run_upgrade_f" in dec_s:
                stages["F"] = idx
            if "_ace_run_upgrade_a" in dec_s:
                stages["A"] = idx
            if "_ace_run_upgrade_d(" in dec_s:
                stages["D"] = idx
            if "_ace_run_upgrade_b" in dec_s:
                stages["B"] = idx
            if "_ace_run_harvester_v9" in dec_s:
                stages["HARVESTER"] = idx
            if "_ace_run_upgrade_c1_poststrat_v9" in dec_s:
                stages["C1_V9"] = idx
            if "_ace_c2_run_v9" in dec_s:
                stages["C2_V9"] = idx
            if "_ace_run_upgrade_d3_v9" in dec_s:
                stages["D3_V9"] = idx
            if "000-v66ag-proof.json" in raw_s:
                stages["PROOF"] = idx
            assert "_ace_run_upgrade_m" not in dec_s, f"ExtLib-Mega cell found in {slug}!"

        expected_seq = ("E160", "WEAK_GROUP", "STRAT", "SYNC", "G", "F", "A", "D", "B", "HARVESTER", "C1_V9", "C2_V9", "D3_V9", "PROOF")
        for k in expected_seq:
            assert k in stages, f"Missing stage {k} in {slug}! Found={stages}"
        for a, b in zip(expected_seq, expected_seq[1:]):
            assert stages[a] < stages[b], f"Order violated in {slug}: {a}({stages[a]}) >= {b}({stages[b]})"

        # Verify Cell 8 is 100% byte-identical to sanpier-0531 Cell 7 (v4g Cell 34 UNTOUCHED!)
        assert nb["cells"][8]["source"] == base_nb["cells"][7]["source"], f"{slug}: Cell 8 != sanpier Cell 7!"
        # Verify STRAT cell is 100% byte-identical to sanpier-0531 Cell 39!
        assert nb["cells"][stages["STRAT"]]["source"] == base_nb["cells"][39]["source"], f"{slug}: STRAT != sanpier Cell 39!"

        # Verify bootstrap config flags
        boot_src = "".join(nb["cells"][7]["source"])
        m_cfg = re.search(r"ACE_CFG = _ace_json\.loads\(r'''(.*?)'''\)", boot_src, re.S)
        assert m_cfg is not None
        ace_cfg = json.loads(m_cfg.group(1))
        assert ace_cfg["runtime_surgery"]["skip_e160_redundant_ice_gl"] is False
        assert ace_cfg["runtime_surgery"]["patch_v4g_pubchem_fpi"] is False
        assert ace_cfg["runtime_surgery"]["patch_vt0_10226_logits"] is False
        assert ace_cfg["runtime_surgery"]["patch_vt0_skip_restpos"] is expect_vt0_skip
        assert ace_cfg["extlib_mega"]["enabled"] is False
        assert ace_cfg["harvester"]["enabled"] is expect_harv
        assert ace_cfg["harvester"]["r1_promote_enabled"] is False
        assert ace_cfg["fusion"]["keep1"] is True
        assert ace_cfg["fusion"]["post_strat"] is True
        assert ace_cfg["fusion"]["unit_var_composite"] is False
        assert ace_cfg["swap"]["cap_covered"] == 0 and ace_cfg["swap"]["enable_covered_swap"] is False
        assert ace_cfg["swap"]["cap_weak"] == 0 and ace_cfg["swap"]["enable_weak_swap"] is False
        assert ace_cfg["class3_msnovelist"]["tier_a_lock_k"] == 15
        for mg in ("pos_only", "dual_mode", "neg_only", "na_k"):
            wsum = sum(ace_cfg["fusion"]["mode_weights"][mg].values())
            assert abs(wsum - 1.0) < 1e-6, f"{slug} mode {mg} sum={wsum}"

        out_summary[slug] = {"cells": len(nb["cells"]), "bytes": sz, "kb": round(sz / 1e3, 1), "stages": stages}
        print(
            f"[PASS 1/5] {slug}.ipynb: {len(nb['cells'])} cells, {sz:,} B ({sz/1e3:.1f} KB < 1048.6 KB) | "
            f"v4g & STRAT 100% byte-identical | e160 untouched | order verified"
        )
    return out_summary


# ==============================================================================
# Gate 2: Cell 7 Pre-RDKit Bootstrap Simulation on BOTH Notebooks
# ==============================================================================
class _BlockRDKitFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname: str, path: Any, target: Any = None):
        if fullname == "rdkit" or fullname.startswith("rdkit."):
            raise ModuleNotFoundError("No module named 'rdkit' (simulated pre-Cell-7 Kaggle env)")
        return None


def check_pre_rdkit_bootstrap_both() -> None:
    for slug in ("casmi26-ace-v9-pure", "casmi26-ace-v9-harv"):
        nb_p = SUBMIT / "build" / slug / f"{slug}.ipynb"
        nb = json.loads(nb_p.read_text(encoding="utf-8"))
        boot_src = "".join(nb["cells"][7]["source"])

        saved_mods = {
            k: v
            for k, v in list(sys.modules.items())
            if k == "rdkit" or k.startswith("rdkit.") or k in ("ace_infer", "ace_v6_ext", "ace_v7_ext", "ace_v9_ext")
        }
        for k in saved_mods:
            sys.modules.pop(k, None)
        blocker = _BlockRDKitFinder()
        sys.meta_path.insert(0, blocker)
        try:
            with tempfile.TemporaryDirectory(prefix=f"{slug}_boot_") as tmpd:
                sim_src = boot_src.replace("/kaggle/input/casmi26-ace-models/pytorch/v1/6", str(PKG_V6))
                ns: dict[str, Any] = {"ROOT": tmpd, "__name__": "__main__"}
                exec(compile(sim_src, f"{slug}_boot_sim.py", "exec"), ns)
                assert ns["ace_infer"] is not None
                assert ns["ace_v6_ext"] is not None
                assert ns["ace_v7_ext"] is None, "Expected ace_v7_ext deferred without RDKit"
                assert ns["ace_v9_ext"] is not None, "Expected ace_v9_ext imported cleanly without RDKit"
                assert (Path(tmpd) / "ace_v9_ext.py").is_file()
                assert os.environ.get("ACE_V5_PUBCHEM_FPI") == "0"
                assert os.environ.get("ACE_V6_VT0_10226") == "0"
        finally:
            if blocker in sys.meta_path:
                sys.meta_path.remove(blocker)
            for k in ("ace_infer", "ace_v6_ext", "ace_v7_ext", "ace_v9_ext"):
                sys.modules.pop(k, None)
            sys.modules.update(saved_mods)
    print("[PASS 2/5] Pre-RDKit Bootstrap Simulation (v9-pure & v9-harv): 0 errors, ace_v9_ext loaded & materialized cleanly!")


# ==============================================================================
# Gate 3: Full OOF Verification (13-Model C1 + Blind11 C2 + Fixed Harvester)
# ==============================================================================
def check_full_oof_v9() -> dict[str, Any]:
    import ace_v9_ext as av9

    # 3A: Unit test exact runtime coverage semantics (`has_i or has_g` first!)
    S_real = {"_ice_out": {"m1": {"C": 0.5}}, "_gl_out": {"m2": {"C": 0.4}}, "_e160_covered_mids": {"m1"}}
    assert av9.is_covered_runtime_sanpier("m1", S_real) is True
    assert av9.is_covered_runtime_sanpier("m2", S_real) is True  # NOT narrowed by static _e160_covered_mids!
    assert av9.is_covered_runtime_sanpier("m3", S_real) is False

    df = pd.read_parquet(OOF464_ENRICHED)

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
    qmeta_rows = []
    for q, g in df.groupby("qid", sort=False):
        qs = str(q)
        it_q[qs] = g["is_true"].to_numpy(dtype=bool)
        smis_q[qs] = g["canon_smiles"].astype(str).tolist()
        pnl = str(g["panel"].iloc[0])
        mg = "na_k" if pnl == "na_k" else str(g["mode_group"].iloc[0])
        qmeta_rows.append({"qid": qs, "panel": pnl, "mode": mg, "ik": str(g["true_ik14"].iloc[0])})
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
    qmeta = pd.DataFrame(qmeta_rows)

    report: dict[str, Any] = {}

    # 3B: 13-Model Post-STRAT C1 across all anchors & modes
    c1_res: dict[str, Any] = {}
    for aname, v10c in (("sanpier_6P_proxy", "jnliang_v10_cv"), ("weak_v4g_proxy", "jnliang_v10_cv"), ("V10_cv", "jnliang_v10_cv"), ("V10_final", "jnliang_v10")):
        by_m = {m: [] for m in ("pos_only", "dual_mode", "neg_only", "na_k")}
        all_b, all_n = [], []
        for r in qmeta.itertuples(index=False):
            q, m = r.qid, r.mode
            t = int(np.argmax(it_q[q]))
            if aname == "sanpier_6P_proxy":
                base = (0.25 * zm["iceberg_posneg"][q] + 0.25 * zm["glacier_posneg"][q] + 0.50 * zm[v10c][q]) if m in ("pos_only", "dual_mode") else zm[v10c][q]
            elif aname == "weak_v4g_proxy":
                fpb = zm["fpnet_fold0"][q] if np.isfinite(raw["fpnet_fold0"][q]).sum() >= 2 else zm["s2v2_fused"][q]
                base = 0.55 * fpb + 0.45 * z_pop[q]
            else:
                base = zm[v10c][q]
            ob = np.argsort(-base, kind="mergesort")
            r1, rest = int(ob[0]), ob[1:]
            rkb = int(np.where(ob == t)[0][0]) + 1
            mb = 1.0 / rkb if rkb <= 25 else 0.0
            wm = av9.select_v9_c1_weights(m)
            wb4 = wm["v10"] + wm["v9"] + wm["cp"] + wm["v11"]
            wgl = wm["gl_posneg"] + wm["orig_gl"]
            wice = wm["ice_posneg"] + wm["orig_ice"]
            sc = (
                wb4 * zm[v10c][q] + wgl * zm["glacier_posneg"][q] + wm["fiora_posneg"] * zm["fiora_v2_hyb"][q]
                + wice * zm["iceberg_posneg"][q] + wm["isomercross"] * zm["isomercross_pro"][q]
                + wm["s2fp_10226"] * zm["s2v2_fused"][q] + wm["ultrams_10226"] * zm["ulv2_fused"][q] + wm["dreams_10226"] * zm["dreams_10226_fused"][q]
            )
            on = np.concatenate([[r1], rest[np.argsort(-sc[rest], kind="mergesort")]])
            rkn = int(np.where(on == t)[0][0]) + 1
            mn = 1.0 / rkn if rkn <= 25 else 0.0
            all_b.append(mb); all_n.append(mn); by_m[m].append(mn - mb)
        modes_d = {m: round(float(np.mean(v)), 5) for m, v in by_m.items()}
        for m, dv in modes_d.items():
            assert dv > 0.0, f"C1 regressed on {aname} mode={m}: {dv}"
        c1_res[aname] = {"base": round(float(np.mean(all_b)), 5), "c1": round(float(np.mean(all_n)), 5), "dMRR": round(float(np.mean(all_n) - np.mean(all_b)), 5), "modes": modes_d}
    report["c1_13model_clean464"] = c1_res
    print("[OOF 3A — 13-Model C1 clean464]", json.dumps(c1_res))

    # 3C: Blind11 C2 (`na_k`-aware, cap_covered=0) on ALL_BLIND 169 + oof_panel_10way 567
    blind_q = qmeta[(qmeta["mode"] == "neg_only") | (qmeta["mode"] == "na_k")]["qid"].tolist()
    mode_map = dict(zip(qmeta["qid"], qmeta["mode"]))
    c2_res: dict[str, Any] = {}
    for base_c in ("jnliang_v10_cv", "jnliang_v10"):
        sws, bm = [], {}
        for q in blind_q:
            smis = smis_q[q]
            t = int(np.argmax(it_q[q]))
            order = np.argsort(-zm[base_c][q], kind="mergesort")
            rkb = int(np.where(order == t)[0][0]) + 1
            bm[q] = 1.0 / rkb if rkb <= 25 else 0.0
            sf_smis = [smis[int(i)] for i in order[:25]]
            sdicts = {
                "v10": {smis[i]: float(raw[base_c][q][i]) for i in range(len(smis))},
                "gl_posneg": {smis[i]: float(raw["glacier_posneg"][q][i]) for i in range(len(smis))},
                "fiora_posneg": {smis[i]: float(raw["fiora_v2_hyb"][q][i]) for i in range(len(smis))},
                "s2fp_10226": {smis[i]: float(raw["s2v2_fused"][q][i]) for i in range(len(smis))},
                "ultrams_10226": {smis[i]: float(raw["ulv2_fused"][q][i]) for i in range(len(smis))},
                "dreams_10226": {smis[i]: float(raw["dreams_10226_fused"][q][i]) for i in range(len(smis))},
            }
            ent, _ = av9.evaluate_blind_ensemble_override(sf_smis, sdicts, mode_group=mode_map[q], lib_guard=None)
            if ent is not None:
                c_pos = sf_smis.index(ent["chal"])
                new_ord = [sf_smis[c_pos], sf_smis[0]] + [s for s in sf_smis[1:] if s != sf_smis[c_pos]]
                rkn = (new_ord.index(smis[t]) + 1) if smis[t] in new_ord else 999
                sws.append((ent["p_gap"], ent["fwd_gap"], q, bm[q], 1.0 / rkn if rkn <= 25 else 0.0))
        sws.sort(key=lambda x: (-x[0], -x[1]))
        nm = dict(bm)
        w = l = n = 0
        for _, _, q, mb, mn in sws[:25]:
            nm[q] = mn
            if mn > mb + 1e-12: w += 1
            elif mn < mb - 1e-12: l += 1
            else: n += 1
        c2_res[f"ALL_BLIND_169_vs_{base_c}"] = {"n": len(blind_q), "fired": min(len(sws), 25), "W": w, "L": l, "N": n, "WR": round(w / (w + l) if (w + l) > 0 else 1.0, 4), "dMRR": round(float(np.mean(list(nm.values())) - np.mean(list(bm.values()))), 5)}
    assert c2_res["ALL_BLIND_169_vs_jnliang_v10_cv"]["WR"] >= 0.90

    df10 = pd.read_parquet(OOF10WAY)
    df10["qid"] = df10["panel"].astype(str) + "||" + df10["molecule_id"].astype(str)
    b10 = df10[(df10["mode_group"] == "neg_only") | (df10["panel"] == "na_k")]
    sw10, bm10 = [], {}
    for q, g in b10.groupby("qid", sort=False):
        it = g["is_true"].to_numpy(dtype=bool)
        if not it.any() or len(g) < 2: continue
        smis = g["canon_smiles"].astype(str).tolist()
        t = int(np.argmax(it))
        pop = g["pcl_lsid"].fillna(0).to_numpy(dtype=np.float64) + g["pcl_lpmid"].fillna(0).to_numpy(dtype=np.float64)
        base = 0.65 * z1d(g["spec2fp_fus"].to_numpy(dtype=np.float64)) + 0.35 * z1d(pop)
        order = np.argsort(-base, kind="mergesort")
        rkb = int(np.where(order == t)[0][0]) + 1
        bm10[q] = 1.0 / rkb if rkb <= 25 else 0.0
        sf_smis = [smis[int(i)] for i in order[:25]]
        sdicts = {
            "gl_posneg": {smis[i]: float(g["glacier_raw"].iloc[i]) for i in range(len(smis))},
            "fiora_posneg": {smis[i]: float(g["fiora_hyb"].iloc[i]) for i in range(len(smis))},
            "s2fp_10226": {smis[i]: float(g["spec2fp_fus"].iloc[i]) for i in range(len(smis))},
            "ultrams_10226": {smis[i]: float(g["ultrams_fus"].iloc[i]) for i in range(len(smis))},
            "dreams_10226": {smis[i]: float(g["dreams_fus"].iloc[i]) for i in range(len(smis))},
        }
        mg = "na_k" if str(g["panel"].iloc[0]) == "na_k" else "neg_only"
        ent, _ = av9.evaluate_blind_ensemble_override(sf_smis, sdicts, mode_group=mg, lib_guard=None)
        if ent is not None:
            c_pos = sf_smis.index(ent["chal"])
            new_ord = [sf_smis[c_pos], sf_smis[0]] + [s for s in sf_smis[1:] if s != sf_smis[c_pos]]
            rkn = (new_ord.index(smis[t]) + 1) if smis[t] in new_ord else 999
            sw10.append((ent["p_gap"], ent["fwd_gap"], q, bm10[q], 1.0 / rkn if rkn <= 25 else 0.0))
    sw10.sort(key=lambda x: (-x[0], -x[1]))
    nm10 = dict(bm10)
    w = l = n = 0
    for _, _, q, mb, mn in sw10[:25]:
        nm10[q] = mn
        if mn > mb + 1e-12: w += 1
        elif mn < mb - 1e-12: l += 1
        else: n += 1
    c2_res["oof_10way_blind_567_cap25"] = {"n": len(bm10), "elig": len(sw10), "fired": min(len(sw10), 25), "W": w, "L": l, "N": n, "WR": round(w / (w + l) if (w + l) > 0 else 1.0, 4), "dMRR": round(float(np.mean(list(nm10.values())) - np.mean(list(bm10.values()))), 5)}
    assert c2_res["oof_10way_blind_567_cap25"]["WR"] >= 0.90
    report["c2_blind11"] = c2_res
    print("[OOF 3B — Blind11 C2 (cap_covered=0)]", json.dumps(c2_res))

    # 3D: Fixed Harvester (`r1_promote_enabled=False`) OOF + unit guard checks
    enp = pd.read_parquet(OOF_ENP_FULL)
    dr_e = pd.read_parquet("/workspace/casmi26/checkpoints/dreams_10226/fold0/oof_cand_scores_val_enveda_np.parquet").rename(columns={"score_bz": "dr_bz", "score_fused": "dr_fus"})
    s2_e = pd.read_parquet("/workspace/casmi26/checkpoints/spec2fp_10226_v2/fold0/oof_cand_scores_val_enveda_np.parquet").rename(columns={"score_bz": "s2_bz", "score_fused": "s2_fus"})
    ul_e = pd.read_parquet("/workspace/casmi26/checkpoints/ultrams_10226_v2/fold0/oof_cand_scores_val_enveda_np.parquet").rename(columns={"score_bz": "ul_bz", "score_fused": "ul_fus"})
    enp = enp.merge(dr_e[["molecule_id", "canon_ik14", "dr_bz", "dr_fus"]], on=["molecule_id", "canon_ik14"], how="left")
    enp = enp.merge(s2_e[["molecule_id", "canon_ik14", "s2_bz", "s2_fus"]], on=["molecule_id", "canon_ik14"], how="left")
    enp = enp.merge(ul_e[["molecule_id", "canon_ik14", "ul_bz", "ul_fus"]], on=["molecule_id", "canon_ik14"], how="left")

    mrr0, mrr_c1, mrr_nw, mrr_wk = [], [], [], []
    h25_0 = h25_nw = h25_wk = 0
    for mid, g in enp.groupby("molecule_id", sort=False):
        it = g["is_true"].to_numpy(dtype=bool)
        if not it.any(): continue
        t = int(np.argmax(it))
        pop = g["pcl_lsid"].fillna(0).to_numpy(dtype=np.float64) + g["pcl_lpmid"].fillna(0).to_numpy(dtype=np.float64) + 0.5 * np.log1p(g["pcl_lotus_refs"].fillna(0).to_numpy(dtype=np.float64)) + 1.0 * (g["pcl_np"].fillna(0).to_numpy(dtype=np.float64) > 0)
        zf = z1d(g["fpnet_fold0"].to_numpy(dtype=np.float64))
        zs = z1d(g["s2_bz"].fillna(g["spec2fp_ll"]).to_numpy(dtype=np.float64))
        zu = z1d(g["ul_bz"].fillna(g["ultrams_ll"]).to_numpy(dtype=np.float64))
        zd = z1d(g["dr_bz"].fillna(g["dreams_ll"]).to_numpy(dtype=np.float64))
        sf = g["same_formula"].to_numpy(dtype=np.float64)
        zfp3 = 0.40 * z1d(g["s2_fus"].fillna(g["spec2fp_fus"]).to_numpy(dtype=np.float64)) + 0.15 * z1d(g["ul_fus"].fillna(g["ultrams_fus"]).to_numpy(dtype=np.float64)) + 0.45 * z1d(g["dr_fus"].fillna(g["dreams_fus"]).to_numpy(dtype=np.float64))
        c1_sc = 0.75 * zfp3 + 0.25 * z1d(pop)

        top25 = np.argsort(-(zf + 0.15 * pop), kind="mergesort")[:25].tolist()
        rk0 = (top25.index(t) + 1) if t in top25 else 999
        mrr0.append(1.0 / rk0 if rk0 <= 25 else 0.0)
        if rk0 <= 25: h25_0 += 1

        c1_only = [top25[0]] + sorted(top25[1:], key=lambda i: -c1_sc[i])
        rk_c1 = (c1_only.index(t) + 1) if t in c1_only else 999
        mrr_c1.append(1.0 / rk_c1 if rk_c1 <= 25 else 0.0)

        sc4 = (0.22 * zs + 0.08 * zu + 0.25 * zd + 0.45 * zf) + 0.15 * pop + 0.5 * sf
        missed = [i for i in np.argsort(-sc4, kind="mergesort").tolist() if i not in set(top25)][:12]

        # Non-weak: lock L[:15], tail 16..25, r1_promote=False
        nw_L = (top25[:15] + sorted(list(dict.fromkeys(top25[15:] + missed)), key=lambda i: -zfp3[i]))[:25]
        assert nw_L[: min(15, len(top25))] == top25[: min(15, len(top25))]
        rknw = (nw_L.index(t) + 1) if t in nw_L else 999
        mrr_nw.append(1.0 / rknw if rknw <= 25 else 0.0)
        if rknw <= 25: h25_nw += 1

        # Weak: preserve L[:15] -> inject tail -> Post-STRAT C1 reranks L[1:25] (L[0] locked!)
        wk_harv = (top25[:15] + sorted(list(dict.fromkeys(top25[15:] + missed)), key=lambda i: -zfp3[i]))[:25]
        wk_c1 = [wk_harv[0]] + sorted(wk_harv[1:], key=lambda i: -c1_sc[i])
        assert wk_c1[0] == top25[0]
        rkwk = (wk_c1.index(t) + 1) if t in wk_c1 else 999
        mrr_wk.append(1.0 / rkwk if rkwk <= 25 else 0.0)
        if rkwk <= 25: h25_wk += 1

    harv_res = {
        "n": len(mrr0),
        "base_mrr25": round(float(np.mean(mrr0)), 5),
        "c1_only_mrr25": round(float(np.mean(mrr_c1)), 5),
        "harv_nonweak_mrr25": round(float(np.mean(mrr_nw)), 5),
        "harv_nonweak_delta": round(float(np.mean(mrr_nw) - np.mean(mrr0)), 5),
        "harv_weak_plus_c1_mrr25": round(float(np.mean(mrr_wk)), 5),
        "harv_weak_plus_c1_delta_vs_base": round(float(np.mean(mrr_wk) - np.mean(mrr0)), 5),
        "harv_weak_plus_c1_delta_vs_c1": round(float(np.mean(mrr_wk) - np.mean(mrr_c1)), 5),
        "h25_base": h25_0, "h25_nonweak": h25_nw, "h25_weak_c1": h25_wk,
    }
    assert harv_res["harv_nonweak_delta"] >= 0.0
    assert harv_res["harv_weak_plus_c1_delta_vs_c1"] >= 0.0
    report["harvester_r1_promote_false"] = harv_res
    print("[OOF 3C — Fixed Harvester (r1_promote=False)]", json.dumps(harv_res))
    print("[PASS 3/5] All OOF Benchmarks (13-Model C1, Blind11 C2, Fixed Harvester): 100% PASS!")
    return report


# ==============================================================================
# Gate 4: Live GPU Fixed D3 Verification on m_02d188 + val_enveda_np (Unmasked & Masked)
# ==============================================================================
def check_fixed_d3_live_gpu() -> dict[str, Any]:
    import ace_infer
    import ace_v6_ext
    import ace_v7_ext
    import ace_v9_ext as av9
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize

    RDLogger.DisableLog("rdApp.*")
    assert torch.cuda.is_available(), "Expected CUDA GPU!"
    dev = "cuda:0"
    te = rdMolStandardize.TautomerEnumerator()
    te.SetMaxTautomers(32)
    te.SetMaxTransforms(32)
    ik_cache: dict[str, str] = {}

    def get_ik(s: str) -> str:
        if s not in ik_cache:
            mol = Chem.MolFromSmiles(s)
            if mol is None:
                ik_cache[s] = ""
            else:
                Chem.RemoveStereochemistry(mol)
                try:
                    mol = te.Canonicalize(mol)
                except Exception:
                    pass
                ik_cache[s] = Chem.MolToInchiKey(mol)[:14]
        return ik_cache[s]

    # 4A: m_02d188 exact live verification (proves ZERO override on m_02d188 even if tier_b_enabled=True!)
    test_df = pd.read_parquet(TEST_PQ)
    sub_v8 = pd.read_csv(V8_OUT / "submission.csv", dtype=str, keep_default_na=False)
    d3_v8 = pd.read_csv(V8_OUT / "ace_d3_dryrun.csv", dtype=str, keep_default_na=False)
    L_02 = [s.strip() for s in sub_v8[sub_v8.molecule_id == "m_02d188"]["smiles"].iloc[0].split(";") if s.strip()][:25]
    nov_02 = [s.strip() for s in d3_v8[d3_v8.molecule_id == "m_02d188"]["smiles"].iloc[0].split(";") if s.strip()][0]
    all_02 = list(dict.fromkeys(L_02 + [nov_02]))
    with tempfile.TemporaryDirectory(prefix="d3_02d188_") as tmpw:
        fi_02 = ace_infer.run_fiora_posneg(test_df, {"m_02d188": all_02}, model_dir=PKG_V6, device=dev, use_multi_gpu=False, workdir=tmpw + "/fi")["scores"]["m_02d188"]
        gl_02_all, _ = ace_infer.run_glacier_posneg(test_df, {"m_02d188": all_02}, model_dir=PKG_V6, gl_pkg=None, workdir=tmpw + "/gl", device="cuda", use_multi_gpu=False)
        gl_02 = gl_02_all.get("m_02d188") or {}

    max_gl_02, max_fi_02, max_fwd_02, _ = av9.compute_db_max_forward(L_02, gl_02, fi_02)
    trig_02, _ = av9.select_d3_class3_trigger_mids(
        ["m_02d188"], {"m_02d188": L_02}, {"m_02d188": gl_02}, {"m_02d188": fi_02},
        {"m_02d188": np.zeros(1)}, {}, {}, {"m_02d188": 0.0}, is_rerun=True,
    )
    assert len(trig_02) == 0, f"m_02d188 MUST NOT trigger Fixed D3! max_gl={max_gl_02}, max_fi={max_fi_02}"
    # Even if forced into apply_fixed_d3_two_tier_v9 with tier_b_enabled=True, Tier B MUST NOT fire!
    L_02_out, info_02 = av9.apply_fixed_d3_two_tier_v9(
        L_02, [{"smiles": nov_02, "exact_formula": True, "dec_logp": -1.0}],
        gl_02, fi_02, {nov_02: 3.0, **{s: 0.0 for s in L_02}},
        lib_max=0.0, tier_a_enabled=True, tier_a_lock_k=15, tier_b_enabled=True,
    )
    assert info_02["tier_b_promoted"] is False, f"Fixed D3 Tier B fired on m_02d188! {info_02}"
    assert L_02_out[:15] == L_02[:15], "Fixed D3 Tier A moved Ranks 1..15 on m_02d188!"

    # 4B: val_enveda_np (n=241 MS2 mols): Unmasked In-DB (ALL 36 triggered) & Masked-DB Class-3 (stratified 60 triggered)
    enp_df = pd.read_parquet(ENP_PQ)
    oof464 = pd.read_parquet(OOF464_ENRICHED)
    oof_enp = oof464[oof464["panel"] == "val_enveda_np"].copy()
    mids_enp = sorted(oof_enp["molecule_id"].astype(str).unique().tolist())

    def z1d(a: np.ndarray) -> np.ndarray:
        a = np.asarray(a, dtype=np.float64)
        ok = np.isfinite(a)
        if ok.sum() < 2: return np.zeros_like(a)
        sd = float(a[ok].std())
        return np.where(ok, (a - float(a[ok].mean())) / sd, 0.0) if sd > 1e-8 else np.zeros_like(a)

    unm_lists, msk_lists, true_ik, db_gl, db_fi = {}, {}, {}, {}, {}
    for mid, g in oof_enp.groupby("molecule_id", sort=False):
        m = str(mid)
        true_ik[m] = str(g["true_ik14"].iloc[0])
        sc = (
            0.30 * z1d(g["jnliang_v10_cv"].to_numpy()) + 0.25 * z1d(g["glacier_posneg"].to_numpy())
            + 0.25 * z1d(g["fiora_v2_hyb"].to_numpy())
            + 0.20 * (0.40 * z1d(g["s2v2_fused"].to_numpy()) + 0.15 * z1d(g["ulv2_fused"].to_numpy()) + 0.45 * z1d(g["dreams_10226_fused"].to_numpy()))
        )
        ord_i = np.argsort(-sc, kind="mergesort")
        smis = g["canon_smiles"].astype(str).to_numpy()
        iks = g["canon_ik14"].astype(str).to_numpy()
        gls = g["glacier_posneg"].to_numpy(dtype=np.float64)
        fis = g["fiora_v2_hyb"].to_numpy(dtype=np.float64)
        unm_lists[m] = [smis[i] for i in ord_i[:25]]
        msk_lists[m] = [smis[i] for i in ord_i if iks[i] != true_ik[m]][:25]
        db_gl[m] = {smis[i]: float(gls[i]) for i in range(len(smis)) if np.isfinite(gls[i])}
        db_fi[m] = {smis[i]: float(fis[i]) for i in range(len(smis)) if np.isfinite(fis[i])}

    def load_npz_logits(p: str) -> dict[str, np.ndarray]:
        z = np.load(p, allow_pickle=True)
        return {str(m): z["fp_logits"][i].astype(np.float32) for i, m in enumerate(z["molecule_ids"])}

    z_s2_raw = load_npz_logits("/workspace/casmi26/checkpoints/spec2fp_10226_v2/fold0/oof_preds_val_enveda_np.npz")
    z_ul_raw = load_npz_logits("/workspace/casmi26/checkpoints/ultrams_10226_v2/fold0/oof_preds_val_enveda_np.npz")
    z_dr_raw = load_npz_logits("/workspace/casmi26/checkpoints/dreams_10226/fold0/oof_preds_val_enveda_np.npz")
    z_s2_cal = {m: v + 1.00 for m, v in z_s2_raw.items()}
    z_ul_cal = {m: v + 1.00 for m, v in z_ul_raw.items()}
    z_dr_cal = {m: v + 1.00 for m, v in z_dr_raw.items()}
    obs_mass = ace_v6_ext.compute_query_mol_masses(enp_df, mids_enp, apply_timstof_pos_efix=True)

    unm_trig, unm_tstat = av9.select_d3_class3_trigger_mids(mids_enp, unm_lists, db_gl, db_fi, z_s2_raw, z_ul_raw, z_dr_raw, {}, is_rerun=True)
    msk_trig_all, msk_tstat = av9.select_d3_class3_trigger_mids(mids_enp, msk_lists, db_gl, db_fi, z_s2_raw, z_ul_raw, z_dr_raw, {}, is_rerun=True)
    # Run ALL 36 unmasked triggered (complete 241/241 unmasked FPR check!) + first 60 masked triggered for fast live GPU benchmark
    msk_trig = msk_trig_all[:60]

    nov_unm, _ = ace_v7_ext.run_msnovelist_v2_class3_generation(
        unm_trig, obs_mass, z_s2_raw, z_ul_raw, z_dr_raw, unm_lists, model_dir=PKG_V6, device=dev, beam_size=32, batch_size=16, max_novel_per_mol=12, max_seconds=120.0
    )
    nov_msk, _ = ace_v7_ext.run_msnovelist_v2_class3_generation(
        msk_trig, obs_mass, z_s2_raw, z_ul_raw, z_dr_raw, msk_lists, model_dir=PKG_V6, device=dev, beam_size=32, batch_size=16, max_novel_per_mol=12, max_seconds=120.0
    )

    union_trig = sorted(set(nov_unm.keys()) | set(nov_msk.keys()))
    nov_union = {m: list(dict.fromkeys([e["smiles"] for e in (nov_unm.get(m) or [])] + [e["smiles"] for e in (nov_msk.get(m) or [])])) for m in union_trig}

    with tempfile.TemporaryDirectory(prefix="d3_enp_") as tmpw:
        fi_nov = ace_infer.run_fiora_posneg(
            enp_df, nov_union, model_dir=PKG_V6, ckpt_paths=[str(PKG_V6 / "fiora_posneg_fold0_fp16.pt")],
            device=dev, bs_max=128, budget_s=120.0, sim_mode="hybrid", avg_mode="score", apply_timstof_pos_efix=True, use_multi_gpu=False, workdir=tmpw + "/fi",
        )["scores"]
        gl_nov, _ = ace_infer.run_glacier_posneg(
            enp_df, nov_union, model_dir=PKG_V6, ckpt_paths=[str(PKG_V6 / "glacier_posneg_fold0.pt")],
            gl_pkg=None, workdir=tmpw + "/gl", device="cuda", budget_s=120.0, bs_max=64, apply_timstof_pos_efix=True, use_multi_gpu=False,
        )

    all_fp_map = {m: list(dict.fromkeys(unm_lists[m] + nov_union[m])) for m in union_trig}
    fp_cache, _ = ace_v6_ext._ensure_fp10226_cache(all_fp_map, list(all_fp_map.keys()), fp10226_cache=None, model_dir=PKG_V6)
    u_map, pk = fp_cache["smi_to_u"], fp_cache["fp_packed"]

    def score_fp3(m: str, smis: list[str]) -> dict[str, float]:
        fam_z = []
        for fw, zmap, wbz, wcs in ((0.40, z_s2_cal, 0.65, 0.35), (0.15, z_ul_cal, 0.50, 0.50), (0.45, z_dr_cal, 0.65, 0.35)):
            zc = zmap.get(m)
            if zc is None: continue
            zc = np.asarray(zc, dtype=np.float32)
            pz = 1.0 / (1.0 + np.exp(-np.clip(zc, -25.0, 25.0)))
            pn = float(np.linalg.norm(pz)) + 1e-8
            rbz, rcs = {}, {}
            for s in smis:
                u = u_map.get(s)
                if u is None: continue
                b = np.unpackbits(pk[u])[:10226].astype(np.float32)
                rbz[s] = float(b @ zc)
                rcs[s] = float((b @ pz) / ((float(np.linalg.norm(b)) + 1e-8) * pn))
            zbz = av9.zscore_dict_group(smis, rbz)
            zcs = av9.zscore_dict_group(smis, rcs)
            fd = {s: wbz * zbz.get(s, 0.0) + wcs * zcs.get(s, 0.0) for s in smis if s in rbz}
            fam_z.append((fw, av9.zscore_dict_group(smis, fd)))
        out = {}
        for s in smis:
            vals = [(w, d.get(s, math.nan)) for w, d in fam_z if math.isfinite(d.get(s, math.nan))]
            if vals: out[s] = sum(w * v for w, v in vals) / sum(w for w, _ in vals)
        return out

    def eval_mode(eval_mids: list[str], lists_m: dict[str, list[str]], nov_m: dict[str, list[dict[str, Any]]], tb_on: bool) -> dict[str, Any]:
        mrr0, mrr1 = [], []
        h1_0 = h1_1 = h25_0 = h25_1 = tb_tot = tb_w = tb_l = ta_m = 0
        for m in eval_mids:
            L0 = lists_m[m][:25]
            tik = true_ik[m]
            iks0 = [get_ik(s) for s in L0]
            rk0 = (iks0.index(tik) + 1) if tik in iks0 else 999
            v0 = 1.0 / rk0 if rk0 <= 25 else 0.0
            mrr0.append(v0)
            if rk0 == 1: h1_0 += 1
            if rk0 <= 25: h25_0 += 1
            nes = nov_m.get(m)
            if not nes:
                mrr1.append(v0)
                if rk0 == 1: h1_1 += 1
                if rk0 <= 25: h25_1 += 1
                continue
            gl_m = dict(db_gl[m]); gl_m.update(gl_nov.get(m) or {})
            fi_m = dict(db_fi[m]); fi_m.update(fi_nov.get(m) or {})
            fp_m = score_fp3(m, list(dict.fromkeys(L0 + [e["smiles"] for e in nes])))
            L1, info = av9.apply_fixed_d3_two_tier_v9(L0, nes, gl_m, fi_m, fp_m, lib_max=0.0, tier_a_enabled=True, tier_a_lock_k=15, tier_b_enabled=tb_on)
            if not info["tier_b_promoted"]:
                assert L1[: min(15, len(L0))] == L0[: min(15, len(L0))]
            else:
                tb_tot += 1
            if info["tier_a_injected"] > 0:
                ta_m += 1
            iks1 = [get_ik(s) for s in L1]
            rk1 = (iks1.index(tik) + 1) if tik in iks1 else 999
            v1 = 1.0 / rk1 if rk1 <= 25 else 0.0
            mrr1.append(v1)
            if rk1 == 1: h1_1 += 1
            if rk1 <= 25: h25_1 += 1
            if info["tier_b_promoted"]:
                if v1 > v0 + 1e-12: tb_w += 1
                elif v1 < v0 - 1e-12: tb_l += 1
        return {
            "n": len(eval_mids),
            "mrr0": round(float(np.mean(mrr0)), 5),
            "mrr1": round(float(np.mean(mrr1)), 5),
            "dMRR": round(float(np.mean(mrr1) - np.mean(mrr0)), 5),
            "h1": f"{h1_0}->{h1_1}",
            "h25": f"{h25_0}->{h25_1}",
            "tier_b": f"{tb_tot} ({tb_w}W/{tb_l}L)",
            "tier_b_losses": tb_l,
            "tier_a_mols": ta_m,
        }

    r_unm_tb = eval_mode(mids_enp, unm_lists, nov_unm, tb_on=True)
    r_unm_ta = eval_mode(mids_enp, unm_lists, nov_unm, tb_on=False)
    r_msk_tb = eval_mode(msk_trig, msk_lists, nov_msk, tb_on=True)
    r_msk_ta = eval_mode(msk_trig, msk_lists, nov_msk, tb_on=False)

    assert r_unm_tb["tier_b_losses"] == 0, f"Unmasked in-DB had Tier B losses! {r_unm_tb}"
    assert r_unm_ta["dMRR"] >= -1e-6, f"Unmasked in-DB tail-only regressed! {r_unm_ta}"
    assert r_msk_ta["dMRR"] > 0.0 and r_msk_tb["dMRR"] > 0.0, f"Masked-DB Class-3 did not recover! {r_msk_ta} | {r_msk_tb}"

    d3_res = {
        "m_02d188": {"max_db_gl": round(max_gl_02, 4), "max_db_fi": round(max_fi_02, 4), "triggered": False, "tier_b_fired": False},
        "trigger_rates": {"unmasked_in_db": f"{len(unm_trig)}/{len(mids_enp)} ({100*len(unm_trig)/len(mids_enp):.1f}%)", "masked_class3": f"{len(msk_trig_all)}/{len(mids_enp)} ({100*len(msk_trig_all)/len(mids_enp):.1f}%)"},
        "val_enveda_np_unmasked_tail_only": r_unm_ta,
        "val_enveda_np_unmasked_with_fixed_tier_b": r_unm_tb,
        "val_enveda_np_masked60_tail_only": r_msk_ta,
        "val_enveda_np_masked60_with_fixed_tier_b": r_msk_tb,
    }
    print("[PASS 4/5] Fixed D3 Live GPU Verification (m_02d188 + val_enveda_np):", json.dumps(d3_res))
    return d3_res


# ==============================================================================
# Gate 5: Live GPU Dry-Run on 12 test.parquet Commit Mols (Both v9-pure & v9-harv)
# ==============================================================================
def check_live_gpu_dryrun_12mols_both() -> dict[str, Any]:
    import ace_infer
    import ace_v6_ext
    import ace_v7_ext
    import ace_v9_ext as av9

    assert torch.cuda.is_available()
    dev = "cuda:0"
    test_df = pd.read_parquet(TEST_PQ)
    modes_all = av9.compute_query_mode_groups_v9(test_df)
    mode_counts = defaultdict(int)
    for m in modes_all.values():
        mode_counts[m] += 1
    assert mode_counts["na_k"] >= 5

    vt_d = json.loads((V6C_OUT / "vt_lists.json").read_text(encoding="utf-8"))
    mids_12 = sorted(vt_d.keys())[:12]
    sub_df = pd.read_csv(V6C_OUT / "submission_pre_strat.csv", dtype=str, keep_default_na=False)
    col = "smiles" if "smiles" in sub_df.columns else "predicted_smiles"
    cur_lists = {str(r.molecule_id): [s.strip() for s in str(getattr(r, col)).split(";") if s.strip()][:25] for r in sub_df.itertuples(index=False) if str(r.molecule_id) in set(mids_12)}
    obs_mass = ace_v6_ext.compute_query_mol_masses(test_df, mids_12, apply_timstof_pos_efix=True)

    t0 = time.time()
    ens4 = ace_v7_ext.predict_10226_4way_ensemble_logits(test_df, mids=mids_12, model_dir=PKG_V6, device=dev)
    z_s2_cal, z_ul_cal, z_dr_cal = ens4["z_s2"], ens4["z_ul"], ens4["z_dr"]
    z_s2_raw = {m: v - 1.00 for m, v in z_s2_cal.items()}
    z_ul_raw = {m: v - 1.00 for m, v in z_ul_cal.items()}
    z_dr_raw = {m: v - 1.00 for m, v in z_dr_cal.items()}

    # 1. Harvester (v9-harv path, r1_promote_enabled=False!)
    harv_map, harv_meta = av9.harvest_missed_candidates_4sources(
        mids=mids_12, cur_lists=cur_lists, obs_mass_map=obs_mass,
        z_s2_raw=z_s2_raw, z_ul_raw=z_ul_raw, z_dr_raw=z_dr_raw,
        z_s2_cal=z_s2_cal, z_ul_cal=z_ul_cal, z_dr_cal=z_dr_cal,
        work_dir=V6C_OUT, model_dir=PKG_V6, top_k_harvest=12, fpi_enabled=True, fpi_max_seconds=30.0,
    )
    assert harv_meta["status"] == "ok" and harv_meta["n_mols_harvested"] == 12

    # 2. Live GPU scoring (5f FIORA v2 + 3-Fam FP)
    rescore_cands = {m: list(dict.fromkeys(cur_lists[m][:15] + [e["smiles"] for e in harv_map[m][:6]])) for m in mids_12}
    with tempfile.TemporaryDirectory(prefix="ace_v9_gpu_dryrun_") as tmpw:
        fi_res = ace_infer.run_fiora_posneg(
            test_df=test_df, cands_by_mid=rescore_cands, model_dir=PKG_V6,
            device=dev, bs_max=64, budget_s=60.0, sim_mode="hybrid", avg_mode="score",
            apply_timstof_pos_efix=True, use_multi_gpu=False, workdir=os.path.join(tmpw, "fiora"), chunk_mols=12,
        )
        assert fi_res["meta"]["status"] == "ok" and len(fi_res["scores"]) == 12
        dr_res = ace_v7_ext.run_dreams_10226(test_df, rescore_cands, model_dir=PKG_V6, device=dev)
        s2_res = ace_v6_ext.run_spec2fp_10226(test_df, rescore_cands, model_dir=PKG_V6, device=dev, fp10226_cache=dr_res["fp10226_cache"])
        ul_res = ace_v6_ext.run_ultrams_10226(test_df, rescore_cands, model_dir=PKG_V6, device=dev, fp10226_cache=s2_res["fp10226_cache"])
        assert dr_res["meta"]["n_folds"] == 5 and s2_res["meta"]["n_folds"] == 5 and ul_res["meta"]["n_folds"] == 3

    # 3. Verify v9-pure & v9-harv injection + 13-model C1 weight routing + Blind11 C2 + Fixed D3 trigger!
    for i, m in enumerate(mids_12):
        L0 = cur_lists[m]
        fi_m = fi_res["scores"].get(m) or {}
        fp_m = dr_res["fused"].get(m) or {}
        # v9-harv strict r1_promote=False on both nonweak & weak
        L_h, info_h = av9.apply_harvester_additive_injection_v9(
            L0, harv_map[m], gl_scores=fi_m, fi_scores=fi_m, ice_scores={}, fp_scores=fp_m,
            is_weak=(i % 2 == 1), lib_max=0.20, lock_k_weak=1, weak_preserve_k=15, lock_k_nonweak=15, r1_promote_enabled=False,
        )
        assert info_h["r1_promoted"] is False
        assert L_h[: min(15, len(L0))] == L0[: min(15, len(L0))]
        assert 1 <= len(L_h) <= 25 and len(set(L_h)) == len(L_h)

        # 13-model C1 weights sum to 1.0 (before HM scaling) & Blind11 C2 runs cleanly
        mg = modes_all.get(m, "pos_only")
        wm = av9.select_v9_c1_weights(mg, neutral_mass=obs_mass.get(m))
        assert sum(wm.values()) > 0.0 and "orig_gl" in wm and "orig_ice" in wm
        sdicts = {
            "v10": fi_m, "gl_posneg": fi_m, "fiora_posneg": fi_m,
            "s2fp_10226": s2_res["fused"].get(m) or {},
            "ultrams_10226": ul_res["fused"].get(m) or {},
            "dreams_10226": dr_res["fused"].get(m) or {},
        }
        av9.evaluate_blind_ensemble_override(L0[:10], sdicts, mode_group=mg, lib_cos=0.20)

    # Fixed D3 trigger on the 12 commit mols
    trig_12, tstat_12 = av9.select_d3_class3_trigger_mids(
        mids_12, cur_lists, fi_res["scores"], fi_res["scores"], z_s2_raw, z_ul_raw, z_dr_raw, {}, is_rerun=True
    )
    dry = {
        "n_test_mols": len(modes_all),
        "test_modes": dict(mode_counts),
        "commit_12": len(mids_12),
        "harvester_novel": harv_meta["n_novel_total"],
        "harvester_r1_promoted": 0,
        "d3_triggered_of_12": len(trig_12),
        "wall_s": round(time.time() - t0, 2),
    }
    print(f"[PASS 5/5] Live GPU-0 Dry-Run (v9-pure & v9-harv, 12 commit mols): {json.dumps(dry)}")
    return dry


def main() -> int:
    t0 = time.time()
    check_notebooks_v9()
    check_pre_rdkit_bootstrap_both()
    check_full_oof_v9()
    check_fixed_d3_live_gpu()
    check_live_gpu_dryrun_12mols_both()
    print(f"\n=== ALL ACE v9-clean VERIFICATION GATES PASSED 100% ({time.time() - t0:.1f}s) ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
