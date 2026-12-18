#!/usr/bin/env python3
"""End-to-End GPU Verification for Team Ace v7 + Model v6 (ZERO-MISTAKE GATE).

Runs on GPU 0 (CUDA FP16 autocast) directly against staged `/workspace/casmi26/submit/models_pkg_v6`
and real Kaggle `test.parquet` to verify every Ace v7 component before Kaggle upload.
"""

from __future__ import annotations

import ast
import base64
import json
import lzma
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

SUBMIT = Path("/workspace/casmi26/submit")
PKG_V6 = SUBMIT / "models_pkg_v6"
TEST_PQ = Path("/workspace/casmi26/data/test.parquet")


def check_notebooks() -> None:
    for slug in ("casmi26-ace-v7", "casmi26-ace-v7-sniper"):
        nb_p = SUBMIT / "build" / slug / f"{slug}.ipynb"
        meta_p = SUBMIT / "build" / slug / "kernel-metadata.json"
        assert nb_p.is_file() and meta_p.is_file(), f"Missing {nb_p}"
        sz = nb_p.stat().st_size
        assert sz < 1_048_576, f"{nb_p} exceeds 1 MiB: {sz}"
        nb = json.loads(nb_p.read_text(encoding="utf-8"))
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        assert meta["title"] == slug, f"Title mismatch: {meta['title']} != {slug}"
        assert "nischaydnk/casmi26-ace-models/pyTorch/v1/6" in meta["model_sources"]
        assert meta["enable_internet"] is False and meta["enable_gpu"] is True

        for idx, c in enumerate(nb["cells"]):
            if c.get("cell_type") == "code":
                ast.parse("".join(c.get("source", [])), filename=f"{slug}_cell_{idx}.py")

        # Deep check Cell 8 (Cell 7 -> v4g Cell 34): MUST BE 100% UNTOUCHED sanpier-0531 (no FPI/blend patch!)
        import build_kaggle_notebook as _v5_chk
        base_nb = json.loads(_v5_chk.DEFAULT_BASE_NB.read_text(encoding="utf-8"))
        assert nb["cells"][8]["source"] == base_nb["cells"][7]["source"], "Cell 8 is NOT byte-identical to sanpier-0531 Cell 7!"
        c7_src = "".join(nb["cells"][8]["source"])
        m_b85 = re.search(r"b85decode\('([^']+)'\)", c7_src)
        assert m_b85 is not None
        body = lzma.decompress(base64.b85decode(m_b85.group(1))).decode("utf-8")
        m_fb = re.search(r"FROZEN_B64\s*=\s*'([A-Za-z0-9+/=]+)'", body)
        assert m_fb is not None
        nb_v4g = json.loads(base64.b64decode(m_fb.group(1)).decode("utf-8"))
        c34 = "".join(nb_v4g["cells"][34]["source"])
        assert "predict_10226_4way_ensemble_logits" not in c34
        assert "blend_4way_10226_with_fpnet" not in c34
        assert "FingerprintIndex" not in c34

        # Check VT0 Cell 35 & Bootstrap flags: patch_v4g_pubchem_fpi=False, patch_vt0_10226_logits=False, skip_restpos=True
        boot_src = "".join(nb["cells"][7]["source"])
        assert "ACE_V5_PUBCHEM_FPI'] = '0'" in boot_src
        assert "ACE_V6_VT0_10226'] = '0'" in boot_src
        assert "ACE_V6_VT0_SKIP_RESTPOS'] = '1'" in boot_src
        assert "except ModuleNotFoundError" in boot_src and "'rdkit'" in boot_src

        # Enforce strict LB safety rules on primary casmi26-ace-v7: cap_covered == 0 & KEEP1 == True
        m_cfg = re.search(r"ACE_CFG = _ace_json\.loads\(r'''(.*?)'''\)", boot_src, re.S)
        assert m_cfg is not None
        ace_cfg = json.loads(m_cfg.group(1))
        assert ace_cfg["runtime_surgery"]["patch_v4g_pubchem_fpi"] is False
        assert ace_cfg["runtime_surgery"]["patch_vt0_10226_logits"] is False
        assert ace_cfg["fusion"]["keep1"] is True
        if slug == "casmi26-ace-v7":
            assert ace_cfg["swap"]["enable_covered_swap"] is False, "casmi26-ace-v7 MUST have enable_covered_swap=False!"
            assert int(ace_cfg["swap"]["cap_covered"]) == 0, "casmi26-ace-v7 MUST have cap_covered=0!"
            assert abs(float(ace_cfg["swap"]["lib_guard"]) - 0.825) < 1e-6, "casmi26-ace-v7 MUST use lib_guard=0.825!"

        # Check D3 Cell uses order-preserving _ace_d3_safe_two_tier (no full Ranks 2-25 re-sort!)
        d3_cell_src = "".join(nb["cells"][-2]["source"])
        m_d3 = re.search(r"b85decode\('([^']+)'\)", d3_cell_src)
        assert m_d3 is not None
        d3_dec = lzma.decompress(base64.b85decode(m_d3.group(1))).decode("utf-8")
        assert "_ace_d3_safe_two_tier" in d3_dec and "apply_class3_two_tier_injection" not in d3_dec
        print(f"[PASS] Notebook {slug}: {len(nb['cells'])} cells, {sz:,} B ({sz/1e3:.1f} KB < 1048.6 KB), AST + untouched v4g Cell 34 + Safe D3 OK")


def check_live_gpu_v7() -> None:
    assert PKG_V6.is_dir(), f"Missing staged Model v6 dir: {PKG_V6}"
    if str(PKG_V6) not in sys.path:
        sys.path.insert(0, str(PKG_V6))
    import ace_infer
    import ace_v6_ext
    import ace_v7_ext

    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    assert dev.startswith("cuda"), "Expected CUDA GPU!"
    print(f"[INFO] Running live CUDA verification on {torch.cuda.get_device_name(0)}")

    # Verify all checkpoint families discoverable from models_pkg_v6
    assert len(ace_infer.discover_glacier_checkpoints(PKG_V6)) == 5
    assert len(ace_infer.discover_iceberg_checkpoints(PKG_V6)) == 5
    assert len(ace_infer.discover_fiora_checkpoints(PKG_V6)) == 5
    assert len(ace_infer.discover_isomercross_checkpoints(PKG_V6)) == 5
    assert len(ace_infer.discover_spec2fp_10226_checkpoints(PKG_V6)) == 5
    assert len(ace_infer.discover_ultrams_10226_checkpoints(PKG_V6)) == 3
    assert len(ace_v7_ext.discover_dreams_10226_checkpoints(PKG_V6)) == 5
    assert (PKG_V6 / "msnovelist_10226_v2_fp16.pt").is_file()
    assert (PKG_V6 / "offline_formula_assets_v7.npz").is_file()
    print("[PASS] All 34 checkpoints + offline_formula_assets_v7.npz + ExtLib-Mega discovered cleanly in models_pkg_v6")

    test_df = pd.read_parquet(TEST_PQ)
    mids = [str(m) for m in test_df["molecule_id"].unique()[:12]]
    obs_mass = ace_v6_ext.compute_query_mol_masses(test_df, mids, apply_timstof_pos_efix=True)
    modes = ace_v6_ext.compute_query_mode_groups(test_df)
    print(f"[INFO] Loaded test.parquet: {len(mids)} test mols | modes={ {m: modes.get(m) for m in mids[:4]} }")

    # 1. 4-Way Ensemble Logits + Variance-Match Gate Parity Check
    t0 = time.time()
    ens4 = ace_v7_ext.predict_10226_4way_ensemble_logits(
        test_df, mids=mids, model_dir=PKG_V6, device=dev,
        s2_offset=1.00, ul_offset=1.00, dr_offset=1.00,
    )
    assert ens4["meta"]["n_dr_folds"] == 5 and len(ens4["z_s2"]) == len(mids) and len(ens4["z_dr"]) == len(mids)
    rng = np.random.default_rng(42)
    z_fpn_mock = rng.normal(-2.5, 3.2, size=(10226,)).astype(np.float32)
    m0 = mids[0]
    z_use = ace_v7_ext.blend_4way_10226_with_fpnet(
        z_fpn_mock, ens4["z_s2"][m0], ens4["z_ul"].get(m0), ens4["z_dr"][m0], obs_mass.get(m0)
    )
    assert np.all(np.isfinite(z_use)) and z_use.shape == (10226,)
    ratio = float(np.std(z_use) / np.std(z_fpn_mock))
    assert 0.50 <= ratio <= 1.15, f"Unexpected std ratio: {ratio}"
    print(f"[PASS] 4-Way 10226 Logits ({time.time()-t0:.2f}s): 5f S2 + 3f UL + 5f DreaMS, 0 NaN, std_ratio={ratio:.3f}")

    # 2. run_dreams_10226 live candidate scoring
    dummy_smis = ["CC(=O)Oc1ccccc1C(=O)O", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "c1ccc2c(c1)ccc3ccccc23", "O=C(O)c1ccccc1O"]
    cands_map = {m: dummy_smis for m in mids}
    t1 = time.time()
    dr_res = ace_v7_ext.run_dreams_10226(test_df, cands_map, model_dir=PKG_V6, device=dev)
    assert dr_res["meta"]["n_folds"] == 5 and len(dr_res["fused"]) == len(mids)
    for m in mids:
        for s in dummy_smis:
            assert np.isfinite(dr_res["fused"][m][s])
    print(f"[PASS] run_dreams_10226 5-fold FP16 ({time.time()-t1:.2f}s): {len(dr_res['fused'])}/{len(mids)} mols, 0 NaN")

    # 3. MSNovelist-10226 v2 + Pure-Python Offline Formula Solver live beam search on real test.parquet
    z_s2_raw = {m: (v - 1.00) for m, v in ens4["z_s2"].items()}
    z_ul_raw = {m: (v - 1.00) for m, v in ens4["z_ul"].items()}
    z_dr_raw = dr_res["z_raw"]
    t2 = time.time()
    nov_map, nov_meta = ace_v7_ext.run_msnovelist_v2_class3_generation(
        trigger_mids=mids,
        obs_mass_map=obs_mass,
        z_s2_raw=z_s2_raw,
        z_ul_raw=z_ul_raw,
        z_dr_raw=z_dr_raw,
        existing_smis_by_mid=cands_map,
        model_dir=PKG_V6,
        device=dev,
        beam_size=48,
        batch_size=8,
        max_novel_per_mol=12,
        max_seconds=60.0,
    )
    assert nov_meta["status"] == "ok" and nov_meta["n_novel_total"] > 0
    print(f"[PASS] MSNovelist-10226 v2 + Offline Formula Solver ({time.time()-t2:.2f}s): {nov_meta}")

    # 4. 2-Tier Class-3 Safety Unit Tests (0 false Rank-1 overrides on library/strong in-DB; rescues Class-3)
    base_L = list(dummy_smis)
    nov_e = [{"smiles": "COc1ccc(CC(=O)O)cc1", "exact_formula": True, "dec_logp": -1.2}]
    # 4a. Library hit guard (>= 0.85) -> 0 changes
    L_lib, info_lib = ace_v7_ext.apply_class3_two_tier_injection(
        base_L, nov_e, {"COc1ccc(CC(=O)O)cc1": 0.9, base_L[0]: 0.1}, {"COc1ccc(CC(=O)O)cc1": 0.9, base_L[0]: 0.1},
        {"COc1ccc(CC(=O)O)cc1": 3.0, base_L[0]: -2.0}, lib_max=0.90, is_extlib_b1=False,
    )
    assert L_lib == base_L and info_lib["tier_a_injected"] == 0 and not info_lib["tier_b_promoted"]

    # 4b. ExtLib Band-1 guard -> 0 changes
    L_eb1, info_eb1 = ace_v7_ext.apply_class3_two_tier_injection(
        base_L, nov_e, {"COc1ccc(CC(=O)O)cc1": 0.9, base_L[0]: 0.1}, {"COc1ccc(CC(=O)O)cc1": 0.9, base_L[0]: 0.1},
        {"COc1ccc(CC(=O)O)cc1": 3.0, base_L[0]: -2.0}, lib_max=0.10, is_extlib_b1=True,
    )
    assert L_eb1 == base_L and info_eb1["tier_a_injected"] == 0 and not info_eb1["tier_b_promoted"]

    # 4c. Strong in-DB Rank-1 (gl=0.65, fi=0.62) -> Tier B MUST NOT fire, Rank-1 untouched, Tier A inserts Ranks 2-25
    L_str, info_str = ace_v7_ext.apply_class3_two_tier_injection(
        base_L, nov_e, {"COc1ccc(CC(=O)O)cc1": 0.80, base_L[0]: 0.65}, {"COc1ccc(CC(=O)O)cc1": 0.80, base_L[0]: 0.62},
        {"COc1ccc(CC(=O)O)cc1": 3.0, base_L[0]: -2.0}, lib_max=0.20, is_extlib_b1=False,
    )
    assert L_str[0] == base_L[0] and not info_str["tier_b_promoted"] and info_str["tier_a_injected"] == 1

    # 4d. True Class-3 weak DB Rank-1 (gl=0.15, fi=0.12) + strong novel exact-formula -> Tier B promotes to Rank-1!
    fp_mock = {base_L[0]: -1.0, base_L[1]: -0.8, base_L[2]: -0.5, base_L[3]: -0.4, "COc1ccc(CC(=O)O)cc1": 2.8}
    L_c3, info_c3 = ace_v7_ext.apply_class3_two_tier_injection(
        base_L, nov_e, {"COc1ccc(CC(=O)O)cc1": 0.72, base_L[0]: 0.15}, {"COc1ccc(CC(=O)O)cc1": 0.68, base_L[0]: 0.12},
        fp_mock, lib_max=0.20, is_extlib_b1=False,
    )
    assert info_c3["tier_b_promoted"] and L_c3[0] == "COc1ccc(CC(=O)O)cc1" and len(set(L_c3)) == len(L_c3)
    print("[PASS] 2-Tier Class-3 Safety Guards (Lib>=0.85, ExtLib-B1, Strong in-DB R1, Class-3 Rescue): 4/4 PASS!")
    print("\n=== ALL ACE v7 VERIFICATION GATES PASSED 100% ===")


if __name__ == "__main__":
    check_notebooks()
    check_live_gpu_v7()
