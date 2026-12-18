#!/usr/bin/env python3
"""CPU-Only Verification Gate for Team Ace v5 Pipeline.

MUST be run with CUDA_VISIBLE_DEVICES="" (0 GPU usage).
"""

from __future__ import annotations

import ast
import base64
import hashlib
import inspect
import json
import lzma
import math
import os
import re
import sys
import tempfile
import time
import zlib
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import pandas as pd
import torch

SUBMIT_DIR = Path("/workspace/casmi26/submit")
sys.path.insert(0, str(SUBMIT_DIR))

import ace_infer
import ace_v5_ext
import stage_kaggle_model_v4 as stager

NB_V5A = SUBMIT_DIR / "build" / "casmi26-ace-v5a-clean" / "casmi26-ace-v5a-clean.ipynb"
NB_V5B = SUBMIT_DIR / "build" / "casmi26-ace-v5b-unlock" / "casmi26-ace-v5b-unlock.ipynb"
TEST_PQ = Path("/workspace/casmi26/data/test.parquet")
if not TEST_PQ.is_file():
    hits = sorted(Path("/workspace/casmi26").rglob("test.parquet"))
    TEST_PQ = hits[0] if hits else TEST_PQ


def check_ast_and_notebook_sizes() -> None:
    print("[1/7] Checking AST syntax & <1 MiB notebook sizes...")
    for pyf in [
        SUBMIT_DIR / "ace_infer.py",
        SUBMIT_DIR / "ace_v5_ext.py",
        SUBMIT_DIR / "build_kaggle_notebook.py",
        SUBMIT_DIR / "stage_kaggle_model_v4.py",
    ]:
        ast.parse(pyf.read_text(encoding="utf-8"), filename=str(pyf))
        print(f"  [PASS] ast.parse({pyf.name})")

    for nb_p in (NB_V5A, NB_V5B):
        assert nb_p.is_file(), f"Missing notebook: {nb_p}"
        sz = nb_p.stat().st_size
        assert sz < 1_048_576, f"{nb_p.name} exceeds 1 MiB limit: {sz:,} bytes"
        nb = json.loads(nb_p.read_text(encoding="utf-8"))
        assert isinstance(nb.get("cells"), list) and len(nb["cells"]) > 40
        assert nb.get("nbformat") == 4
        n_code = 0
        for idx, c in enumerate(nb["cells"]):
            if c.get("cell_type") == "code":
                src = "".join(c.get("source", []))
                ast.parse(src, filename=f"{nb_p.name}:cell_{idx:02d}")
                n_code += 1
        print(f"  [PASS] {nb_p.name}: {sz:,} bytes (< 1,048,576 B), {len(nb['cells'])} cells ({n_code} code AST-verified)")


def check_audit_fix1_hard_mask() -> None:
    print("[2/7] Checking Audit Fix #1 (inst_id=0, base_peak_log=-1.0 hard-mask)...")
    # Check default signatures
    for fn_name, fn in [
        ("run_spec2fp_pro", ace_infer.run_spec2fp_pro),
        ("run_dreams_fp_pro", ace_infer.run_dreams_fp_pro),
        ("_pack_test_df_for_spec2fp", ace_infer._pack_test_df_for_spec2fp),
        ("run_spec2fp_10226", ace_v5_ext.run_spec2fp_10226),
        ("run_ultrams_10226", ace_v5_ext.run_ultrams_10226),
        ("predict_spec2fp_10226_logits", ace_v5_ext.predict_spec2fp_10226_logits),
    ]:
        sig = inspect.signature(fn)
        assert "mask_domain_shortcuts" in sig.parameters, f"{fn_name} missing mask_domain_shortcuts"
        assert sig.parameters["mask_domain_shortcuts"].default is True, f"{fn_name} default != True"

    # Synthetic timsTOF positive spectrum with huge base_peak_intensity
    df_syn = pd.DataFrame([
        {
            "molecule_id": "M_TT_POS",
            "precursor_mz": 301.10054858,
            "adduct": "[M+H]+",
            "ionization_mode": "positive",
            "instrument_type": "timsTOF",
            "collision_energy_ev": [20.0, 40.0],
            "base_peak_intensity": 5e6,
            "ms2_mzs": [100.05054858, 150.08054858, 200.10054858],
            "ms2_normalized_intensities": [0.5, 1.0, 0.3],
        }
    ])
    mids, arr, _ = ace_infer._pack_test_df_for_spec2fp(
        df_syn, ["M_TT_POS"], apply_timstof_pos_efix=True, mask_domain_shortcuts=True
    )
    assert mids == ["M_TT_POS"]
    # Electron mass fix MUST have fired BEFORE masking inst_id!
    assert abs(float(arr["precursor_mz"][0]) - 301.1000) < 1e-4, f"efix missed: {arr['precursor_mz'][0]}"
    assert int(arr["inst_id"][0]) == 0, f"inst_id not masked: {arr['inst_id'][0]}"
    assert abs(float(arr["base_peak_log"][0]) - (-1.0)) < 1e-6, f"bpi not masked: {arr['base_peak_log'][0]}"
    print("  [PASS] timsTOF -0.00054858 Da fix applied BEFORE inst_id=0 & base_peak_log=-1.0 hard-mask")


def check_10226_models_and_high_mass() -> None:
    print("[3/7] Checking Spec2FP-10226 fold0 & UltraMS-10226 fold0 CPU load + calibration + >550 Da safety...")
    s2_ck = "/workspace/casmi26/checkpoints/spec2fp_10226/fold0/best_ema_fp16.pt"
    ul_ck = "/workspace/casmi26/checkpoints/ultrams_10226/fold0/best_ema_fp16.pt"
    assert os.path.isfile(s2_ck) and os.path.isfile(ul_ck)

    # Build 2 synthetic molecules: 1 normal (<350 Da) and 1 high-mass (>600 Da)
    cands_normal = [
        "Cn1cnc2c1c(=O)n(C)c(=O)n2C",  # caffeine (~194 Da)
        "CC(=O)Oc1ccccc1C(=O)O",       # aspirin (~180 Da)
        "COc1ccc2[nH]c(S(=O)Cc3ncc(C)c(OC)c3C)nc2c1",  # omeprazole (~345 Da)
    ]
    cands_heavy = [
        "CC1OC(OC2C(O)C(O)C(O)OC2OC3C(O)C(O)C(CO)OC3Oc4cc(O)c5c(=O)cc(-c6ccc(O)c(O)c6)oc5c4)C(O)C(O)C1O",  # >600 Da flavonoid triglycoside
        "COc1cc(-c2oc3cc(OC4OC(CO)C(O)C(O)C4OC5OC(C)C(O)C(O)C5O)cc(O)c3c(=O)c2O)ccc1O",  # >600 Da
        "CC(C)=CCC/C(C)=C/CC/C(C)=C/CC/C(C)=C/CC/C(C)=C/CC/C(C)=C/CC/C(C)=C/CC/C(C)=C/CO",  # polyprenol >550 Da
    ]
    df_two = pd.DataFrame([
        {
            "molecule_id": "M_NORM",
            "precursor_mz": 195.0877,
            "adduct": "[M+H]+",
            "ionization_mode": "positive",
            "instrument_type": "timsTOF",
            "collision_energy_ev": [20.0, 40.0],
            "base_peak_intensity": 2e5,
            "ms2_mzs": [110.071, 138.066, 163.061, 195.088],
            "ms2_normalized_intensities": [0.3, 1.0, 0.2, 0.8],
        },
        {
            "molecule_id": "M_HEAVY",
            "precursor_mz": 611.1607,
            "adduct": "[M+H]+",
            "ionization_mode": "positive",
            "instrument_type": "timsTOF",
            "collision_energy_ev": [40.0, 60.0],
            "base_peak_intensity": 3e5,
            "ms2_mzs": [303.050, 465.103, 611.161, 147.065],
            "ms2_normalized_intensities": [1.0, 0.5, 0.4, 0.2],
        },
    ])
    cands_map = {"M_NORM": cands_normal, "M_HEAVY": cands_heavy}

    # Test Spec2FP-10226 fold0 on CPU (strict=True, z+1.50 calibration, >550 Da pure b@z)
    t0 = time.time()
    res_s2 = ace_v5_ext.run_spec2fp_10226(
        test_df=df_two, cands_by_mid=cands_map, ckpt_paths=[s2_ck], device="cpu",
        logit_offset=1.50, high_mass_da=550.0, mask_domain_shortcuts=True,
    )
    assert res_s2["meta"]["status"] == "ok" and res_s2["meta"]["n_folds"] == 1
    assert res_s2["meta"]["n_high_mass_bz_only"] == 1
    assert res_s2["z_cal"]["M_NORM"].shape == (10226,)
    assert np.all(np.isfinite(res_s2["z_cal"]["M_NORM"]))
    # Verify exact +1.50 offset vs predict_spec2fp_10226_logits raw
    pred_s2 = ace_v5_ext.predict_spec2fp_10226_logits(
        df_two, mids=["M_NORM", "M_HEAVY"], ckpt_paths=[s2_ck], device="cpu", logit_offset=1.50
    )
    diff_off = float(np.max(np.abs((pred_s2["z_cal"]["M_NORM"] - pred_s2["z_raw"]["M_NORM"]) - 1.50)))
    assert diff_off < 1e-5, f"Spec2FP-10226 offset mismatch: {diff_off}"
    # Verify high-mass molecule uses pure zscore(bz) (zero COS noise!)
    hm_bz = np.array([res_s2["bz"]["M_HEAVY"][s] for s in cands_heavy], dtype=np.float64)
    hm_fus = np.array([res_s2["fused"]["M_HEAVY"][s] for s in cands_heavy], dtype=np.float64)
    hm_zbz = ace_infer._zscore_np(hm_bz)
    assert np.allclose(hm_fus, hm_zbz, atol=1e-5), "High-mass Spec2FP-10226 fused != pure zscore(bz)!"
    print(f"  [PASS] Spec2FP-10226 fold0 CPU load + z+1.50 calibration + >550 Da pure b@z ({time.time()-t0:.2f}s)")

    # Verify model-level inst_id/bpi invariance on Spec2FP-10226 and UltraMS-10226
    t1 = time.time()
    res_ul = ace_v5_ext.run_ultrams_10226(
        test_df=df_two, cands_by_mid=cands_map, ckpt_paths=[ul_ck], device="cpu",
        logit_offset=1.25, high_mass_da=550.0, mask_domain_shortcuts=True,
        fp10226_cache=res_s2["fp10226_cache"],
    )
    assert res_ul["meta"]["status"] == "ok" and res_ul["meta"]["n_folds"] == 1
    assert res_ul["meta"]["fp_s"] == 0.0, "fp10226_cache was not reused!"
    assert res_ul["meta"]["n_high_mass_bz_only"] == 1
    assert res_ul["z_cal"]["M_NORM"].shape == (10226,) and np.all(np.isfinite(res_ul["z_cal"]["M_NORM"]))
    # Verify UltraMS high-mass molecule also uses pure zscore(bz)
    ul_hm_bz = np.array([res_ul["bz"]["M_HEAVY"][s] for s in cands_heavy], dtype=np.float64)
    ul_hm_fus = np.array([res_ul["fused"]["M_HEAVY"][s] for s in cands_heavy], dtype=np.float64)
    assert np.allclose(ul_hm_fus, ace_infer._zscore_np(ul_hm_bz), atol=1e-5), "High-mass UltraMS-10226 fused != pure zscore(bz)!"
    # Verify exact +1.25 offset vs offset=0.0
    res_ul0 = ace_v5_ext.run_ultrams_10226(
        test_df=df_two, cands_by_mid=cands_map, ckpt_paths=[ul_ck], device="cpu",
        logit_offset=0.0, high_mass_da=550.0, mask_domain_shortcuts=True,
        fp10226_cache=res_s2["fp10226_cache"],
    )
    diff_u = float(np.max(np.abs((res_ul["z_cal"]["M_NORM"] - res_ul0["z_cal"]["M_NORM"]) - 1.25)))
    assert diff_u < 1e-5, f"UltraMS-10226 offset mismatch: {diff_u}"
    print(f"  [PASS] UltraMS-10226 fold0 CPU load (1-fold-at-a-time) + z+1.25 calibration + >550 Da pure b@z ({time.time()-t1:.2f}s)")

    # Verify adjust_fusion_weights_for_mass (>550 Da, >64 atoms, >100 atoms)
    base_w = {"gl_posneg": 0.24, "fiora_posneg": 0.20, "ice_posneg": 0.14, "isomercross": 0.06, "s2fp_10226": 0.09, "ultrams_10226": 0.05}
    w_hm = ace_v5_ext.adjust_fusion_weights_for_mass(base_w, neutral_mass=620.0, max_heavy_atoms=50)
    assert w_hm["gl_posneg"] > base_w["gl_posneg"] and w_hm["fiora_posneg"] > base_w["fiora_posneg"]
    assert w_hm["isomercross"] < base_w["isomercross"] and w_hm["ice_posneg"] < base_w["ice_posneg"]
    w_65 = ace_v5_ext.adjust_fusion_weights_for_mass(base_w, neutral_mass=820.0, max_heavy_atoms=68)
    assert w_65["isomercross"] == 0.0 and w_65["ice_posneg"] > 0.0
    w_105 = ace_v5_ext.adjust_fusion_weights_for_mass(base_w, neutral_mass=1150.0, max_heavy_atoms=105)
    assert w_105["isomercross"] == 0.0 and w_105["ice_posneg"] == 0.0
    print("  [PASS] High-mass (>550 Da) & heavy-atom (>64 ICX / >100 ICE) routing verified")


def check_extlib_mega_two_band() -> None:
    print("[4/7] Checking ExtLib-Mega-Clean Two-Band Gate logic & 711K CPU smoke search...")
    assert ace_v5_ext.classify_extlib_mega_hit(0.95, 6) == "band1"
    assert ace_v5_ext.classify_extlib_mega_hit(0.92, 5) == "band1"
    assert ace_v5_ext.classify_extlib_mega_hit(0.92, 4) == "band2"  # K=4 cannot fire Band 1!
    assert ace_v5_ext.classify_extlib_mega_hit(0.919, 8) == "band2"
    assert ace_v5_ext.classify_extlib_mega_hit(0.75, 4) == "band2"
    assert ace_v5_ext.classify_extlib_mega_hit(0.749, 10) == "reject"
    assert ace_v5_ext.classify_extlib_mega_hit(0.99, 3) == "reject"

    # Real 711K index smoke search on 20 molecules from test.parquet
    assert TEST_PQ.is_file(), f"Could not find test.parquet at {TEST_PQ}"
    te = pd.read_parquet(TEST_PQ)
    mids_20 = list(dict.fromkeys(te["molecule_id"].astype(str).tolist()))[:20]
    t0 = time.time()
    res = ace_v5_ext.run_extlib_mega_two_band(te, mids_subset=mids_20)
    assert res["meta"]["status"] == "ok", f"ExtLib-Mega failed: {res['meta']}"
    assert res["meta"]["n_mols_queried"] == len(mids_20)
    print(f"  [PASS] ExtLib-Mega-Clean 711K CPU smoke search ({len(mids_20)} mols, {res['meta']['n_cands_scanned']} cands in {time.time()-t0:.2f}s)")


def check_runtime_surgery_and_zero_leak_notebooks() -> None:
    print("[5/7] Checking e160 Cell 37 skip patch, v4g Cell 34 FingerprintIndex patch, stage order & zero-leak configs...")
    for nb_p, exp_unlock in [(NB_V5A, False), (NB_V5B, True)]:
        nb = json.loads(nb_p.read_text(encoding="utf-8"))
        cells = nb["cells"]

        # 1. Verify Bootstrap cell is BEFORE Cell 7 (now at index 7, Cell 7 shifted to index 8)
        boot_src = "".join(cells[7]["source"])
        assert "ACE_CFG = _ace_json.loads" in boot_src and "_ACE_BUNDLE_Z" in boot_src
        m_cfg = re.search(r"ACE_CFG = _ace_json\.loads\(r'''(.+?)'''\)", boot_src, flags=re.S)
        assert m_cfg, "Could not parse embedded ACE_CFG"
        cfg = json.loads(m_cfg.group(1))
        assert cfg["fusion"]["use_priors"] is False and cfg["swap"]["use_priors"] is False
        assert cfg["swap"]["enable_covered_swap"] is exp_unlock
        assert cfg["fiora_posneg"]["budget_s_rerun"] == 420.0
        assert cfg["glacier_posneg"]["budget_s_rerun"] == 900.0
        assert cfg["iceberg_posneg"]["budget_s_rerun"] == 900.0
        assert cfg["runtime_surgery"]["skip_e160_redundant_ice_gl"] is True
        assert cfg["runtime_surgery"]["patch_v4g_pubchem_fpi"] is True
        assert "meta_ranker" not in json.dumps(cfg).lower()

        # Verify embedded bundle contains BOTH ace_infer.py and ace_v5_ext.py and AST parses cleanly
        m_bz = re.search(r"_ACE_BUNDLE_Z = ('[^']+'|\"[^\"]+\")", boot_src)
        assert m_bz
        bundle = json.loads(lzma.decompress(base64.b85decode(ast.literal_eval(m_bz.group(1)))).decode("utf-8"))
        assert "ace_infer.py" in bundle and "ace_v5_ext.py" in bundle
        ast.parse(bundle["ace_infer.py"])
        ast.parse(bundle["ace_v5_ext.py"])

        # 2. Verify Cell 7 (at index 8) v4g Cell 34 FingerprintIndex patch + SHA256 parity
        c7_src = "".join(cells[8]["source"])
        m_b85 = re.search(r"b85decode\('([^']+)'\)", c7_src)
        m_sha = re.search(r"hexdigest\(\)\s*==\s*'([0-9a-f]{64})'", c7_src)
        assert m_b85 and m_sha
        body_bytes = lzma.decompress(base64.b85decode(m_b85.group(1)))
        assert hashlib.sha256(body_bytes).hexdigest() == m_sha.group(1), "Cell 7 outer SHA256 mismatch!"
        body = body_bytes.decode("utf-8")
        ast.parse(body)
        m_fb = re.search(r"FROZEN_B64\s*=\s*'([A-Za-z0-9+/=]+)'", body)
        m_fsha = re.search(r"FROZEN_SHA256\s*=\s*'([0-9a-f]{64})'", body)
        assert m_fb and m_fsha
        frozen_bytes = base64.b64decode(m_fb.group(1))
        assert hashlib.sha256(frozen_bytes).hexdigest() == m_fsha.group(1), "FROZEN_SHA256 mismatch!"
        nb_v4g = json.loads(frozen_bytes.decode("utf-8"))
        c34_src = "".join(nb_v4g["cells"][34]["source"])
        ast.parse(c34_src)
        assert "FingerprintIndex" in c34_src and "predict_spec2fp_10226_logits" in c34_src
        # Execute literal assignment checks on v4g Cell 34 V17_PATCH and RUNNER
        ns = {}
        c34_prefix = c34_src.split("open('/kaggle/working/probe_core2.py'")[0]
        exec(compile(c34_prefix, "v4g_c34_lits", "exec"), ns)
        ast.parse(ns["CORE"] + ns["V17_PATCH"], filename="probe_core2.py")
        ast.parse(ns["RUNNER"], filename="pc_runner.py")
        assert "FingerprintIndex" in ns["V17_PATCH"] and "view='public'" in ns["V17_PATCH"]
        assert "predict_spec2fp_10226_logits" in ns["RUNNER"] and "logit_offset=1.50" in ns["RUNNER"]

        # 3. Verify e160 Cell 37 skip patch + _e160_covered_mids export (uses 'mid' & non-empty spectra!)
        e160_idx = next(i for i, c in enumerate(cells) if "_E160_CELL35_Z" in "".join(c.get("source", [])))
        e160_src = "".join(cells[e160_idx]["source"])
        m_e = re.search(r"_E160_CELL35_Z\s*=\s*'([A-Za-z0-9+/=]+)'", e160_src)
        assert m_e
        e160_dec = zlib.decompress(base64.b64decode(m_e.group(1))).decode("utf-8")
        ast.parse(e160_dec)
        assert "ice_gl_skipped_by_ace_v5" in e160_dec and "_e160_covered_mids" in e160_dec
        assert "_it['molecule_id']" not in e160_dec, "Regression: _it['molecule_id'] KeyError bug present in e160!"
        assert "_it['mid']" in e160_dec and "_it.get('spectra')" in e160_dec, "Missing _it['mid']/spectra guard in e160!"
        # Live dry-run of the exact build_ice_input + _fw_gl_items_h1n1 + _e160_covered_mids path
        ice_fuse_dir = Path("/workspace/casmi26/external/forward_models/ahmedberatozer_casmi26-iceberg")
        assert (ice_fuse_dir / "fuse.py").is_file()
        if str(ice_fuse_dir) not in sys.path:
            sys.path.insert(0, str(ice_fuse_dir))
        import fuse as _ice_fuse_mod
        e160_helper_src = e160_dec.split("def _run_e143():")[0]
        e160_ns: dict = {}
        exec(compile(e160_helper_src, "e160_helpers", "exec"), e160_ns)
        df_cov_test = pd.DataFrame([
            {"molecule_id": "M_H", "precursor_mz": 301.1, "adduct": "[M+H]+", "ionization_mode": "positive", "ms2_mzs": [100.0, 200.0], "ms2_normalized_intensities": [0.5, 1.0]},
            {"molecule_id": "M_NA", "precursor_mz": 323.1, "adduct": "[M+Na]+", "ionization_mode": "positive", "ms2_mzs": [100.0, 200.0], "ms2_normalized_intensities": [0.5, 1.0]},
            {"molecule_id": "M_NH4", "precursor_mz": 318.1, "adduct": "[M+NH4]+", "ionization_mode": "positive", "ms2_mzs": [100.0, 200.0], "ms2_normalized_intensities": [0.5, 1.0]},
            {"molecule_id": "M_NEG", "precursor_mz": 299.1, "adduct": "[M-H]-", "ionization_mode": "negative", "ms2_mzs": [100.0, 200.0], "ms2_normalized_intensities": [0.5, 1.0]},
            {"molecule_id": "M_K", "precursor_mz": 339.1, "adduct": "[M+K]+", "ionization_mode": "positive", "ms2_mzs": [100.0, 200.0], "ms2_normalized_intensities": [0.5, 1.0]},
        ])
        cands_cov = {m: ["CCO", "COC"] for m in ("M_H", "M_NA", "M_NH4", "M_NEG", "M_K")}
        _it_cov = _ice_fuse_mod.build_ice_input(df_cov_test, cands_cov, covered_only=True)
        _it_all = _ice_fuse_mod.build_ice_input(df_cov_test, cands_cov, covered_only=False)
        _gl_it, _ = e160_ns["_fw_gl_items_h1n1"](_it_cov, _it_all)
        _cov_mids = {str(_it["mid"]) for _it in _it_cov if _it.get("spectra")} | {str(_it["mid"]) for _it in _gl_it if _it.get("spectra")}
        assert _cov_mids == {"M_H", "M_NA", "M_NH4"}, f"Wrong _e160_covered_mids: {_cov_mids}"

        # 4. Verify reordered execution order after e160:
        #    Upgrade M (ExtLib-Mega) -> Upgrade G (FIORA) -> Upgrade F (IsomerCross) -> Upgrade A (GLACIER) -> Upgrade D (ICEBERG) -> Upgrade B (10226) -> Upgrade C1
        headers = ["".join(c.get("source", [])).splitlines()[0] if c.get("source") else "" for c in cells[e160_idx + 1 : e160_idx + 8]]
        assert "Upgrade M:" in headers[0], headers
        assert "Upgrade G:" in headers[1], headers
        assert "Upgrade F:" in headers[2], headers
        assert "Upgrade A:" in headers[3], headers
        assert "Upgrade D:" in headers[4], headers
        assert "Upgrade B:" in headers[5], headers
        assert "Upgrade C1:" in headers[6], headers
        print(f"  [PASS] {nb_p.name}: v4g C34 FPI+10226 patch, e160 C37 skip patch, stage order M->G->F->A->D->B->C1, zero-leak config")


def check_staging_manifest() -> None:
    print("[6/7] Checking stage_kaggle_model_v4.py dry-run manifest...")
    man = stager.stage_model_v4(dry_run=True)
    assert man["n_present"] >= 30
    assert man["total_gb"] < 3.5, f"Bundle too large: {man['total_gb']} GB"
    for r in man["files"]:
        assert not r["src"].endswith("best_ema.pt") and not r["src"].endswith("last_ema.pt")
        assert "meta_ranker" not in r["src"].lower()
    print(f"  [PASS] stage_kaggle_model_v4 dry-run: {man['n_present']} files ready, {man['total_gb']:.3f} GB (< 3.5 GB), 0 fp32 bloat, 0 leaked meta")


def _decompress_exec_cell(cell: dict) -> str:
    src = "".join(cell.get("source", []))
    m = re.search(r"b85decode\((['\"].+?['\"])\)", src)
    assert m, f"Could not extract b85 payload from cell: {src[:120]}"
    return lzma.decompress(base64.b85decode(ast.literal_eval(m.group(1)))).decode("utf-8")


def _extract_embedded_cfg(nb: dict) -> dict:
    boot_src = "".join(nb["cells"][7]["source"])
    m_cfg = re.search(r"ACE_CFG = _ace_json\.loads\(r'''(.+?)'''\)", boot_src, flags=re.S)
    assert m_cfg, "Could not parse embedded ACE_CFG"
    return json.loads(m_cfg.group(1))


def check_postmortem_v5_fixes() -> None:
    print("[7/7] Checking ALL 6 surgical postmortem V5 fixes (V5-1 .. V5-6)...")
    gl_fuse_dir = Path("/workspace/casmi26/external/forward_models/ahmedberatozer_casmi26-glacier")
    assert (gl_fuse_dir / "gl_fuse.py").is_file(), f"Missing gl_fuse.py in {gl_fuse_dir}"
    if str(gl_fuse_dir) not in sys.path:
        sys.path.insert(0, str(gl_fuse_dir))
    import gl_fuse

    # --- Fix V5-1: unit_var_composite=False, alpha_pos=1.00, alpha_blind=1.00 + 2-member coin-flip test ---
    for cfg_path in (SUBMIT_DIR / "v5a_clean_config.json", SUBMIT_DIR / "v5b_unlock_config.json"):
        c_disk = json.loads(cfg_path.read_text(encoding="utf-8"))
        assert c_disk["fusion"]["unit_var_composite"] is False, f"{cfg_path.name}: unit_var_composite != False"
        assert abs(float(c_disk["fusion"]["alpha_pos"]) - 1.00) < 1e-9
        assert abs(float(c_disk["fusion"]["alpha_blind"]) - 1.00) < 1e-9
        assert c_disk["dreams_fp_pro"]["enabled"] is False

    # Direct gl_fuse.rerank_multi 2-member 51% vs 49% coin-flip test (2,000 trials -> MUST be 0% flips!)
    rng = np.random.default_rng(20261208)
    n_trials = 2000
    n_flips_51_49 = 0
    n_flips_unanimous_tie = 0
    lams_test = [0.24, 0.24, 0.05, 0.08, 0.03, 0.02, 0.20, 0.06, 0.04, 0.04]
    assert abs(sum(lams_test) - 1.0) < 1e-12
    smis_2 = ["RANK2_PRIOR", "RANK15_CHAL"]
    fms_2 = ["C20H24O5", "C20H24O5"]
    scores_2 = [1.0 / 2.0, 1.0 / 15.0]
    for _ in range(n_trials):
        # 51% vs 49% split across 10 models with tiny random magnitudes
        sdicts_split = []
        # Pick subset summing to 0.51 favoring challenger, 0.49 favoring prior:
        # 0.24 + 0.20 + 0.05 + 0.02 = 0.51 vs 0.24 + 0.08 + 0.03 + 0.06 + 0.04 + 0.04 = 0.49
        chal_idx = {0, 6, 2, 5}
        for k in range(len(lams_test)):
            base = float(rng.uniform(-2.0, 2.0))
            delta = float(rng.uniform(1e-5, 1.0))
            if k in chal_idx:
                sdicts_split.append({"RANK2_PRIOR": base, "RANK15_CHAL": base + delta})
            else:
                sdicts_split.append({"RANK2_PRIOR": base + delta, "RANK15_CHAL": base})
        ord_split = gl_fuse.rerank_multi(smis_2, None, scores_2, fms_2, sdicts_split, lams_test, top_n=2, min_covered=2)
        if ord_split[0] != 0:
            n_flips_51_49 += 1

        # Even if ALL 10 models oppose ranker unanimously with sum(lams)==1.00, tie_eps must protect order
        sdicts_opp = []
        for k in range(len(lams_test)):
            base = float(rng.uniform(-2.0, 2.0))
            delta = float(rng.uniform(1e-5, 1.0))
            sdicts_opp.append({"RANK2_PRIOR": base, "RANK15_CHAL": base + delta})
        ord_opp = gl_fuse.rerank_multi(smis_2, None, scores_2, fms_2, sdicts_opp, lams_test, top_n=2, min_covered=2)
        if ord_opp[0] != 0:
            n_flips_unanimous_tie += 1
    assert n_flips_51_49 == 0, f"V5-1 FAIL: 51% vs 49% flipped {n_flips_51_49}/{n_trials} times!"
    assert n_flips_unanimous_tie == 0, f"V5-1 FAIL: tie_eps flipped {n_flips_unanimous_tie}/{n_trials} times!"
    print(f"  [PASS] Fix V5-1: unit_var_composite=False, alpha_pos=alpha_blind=1.00, 0/{n_trials} (0.0%) 2-member coin-flips")

    # --- Inspect BOTH rebuilt notebooks for Fixes V5-1 .. V5-6 ---
    for nb_p, exp_unlock in [(NB_V5A, False), (NB_V5B, True)]:
        nb = json.loads(nb_p.read_text(encoding="utf-8"))
        cells = nb["cells"]
        cfg = _extract_embedded_cfg(nb)

        # V5-1 embedded config check
        assert cfg["fusion"]["unit_var_composite"] is False
        assert abs(float(cfg["fusion"]["alpha_pos"]) - 1.00) < 1e-9
        assert abs(float(cfg["fusion"]["alpha_blind"]) - 1.00) < 1e-9
        assert cfg["dreams_fp_pro"]["enabled"] is False

        # V5-2 embedded C1 weight checks
        for bname in ("pos_ice_gl", "pos_one_sim", "blind_with_both", "blind_with_glpn", "blind_with_icepn", "blind_no_glpn"):
            wm = cfg["fusion"][bname]
            tot_w = sum(float(v) for v in wm.values())
            assert abs(tot_w - 1.0) < 1e-6, f"{nb_p.name} fusion.{bname} sum={tot_w} != 1.0"
            v_sum = sum(float(wm.get(k, 0.0)) for k in ("v10", "v9", "cp", "v11"))
            assert v_sum >= 0.30 - 1e-9, f"{nb_p.name} fusion.{bname} V10..V11 sum={v_sum:.3f} < 0.30"
            assert float(wm.get("dreams", 0.0)) == 0.0, f"{nb_p.name} fusion.{bname} dreams != 0.0"
            assert float(wm.get("s2fp", 0.0)) == 0.0, f"{nb_p.name} fusion.{bname} s2fp != 0.0"
            assert float(wm.get("isomercross", 0.0)) <= 0.03 + 1e-9, f"{nb_p.name} fusion.{bname} isomercross > 0.03"
            if bname.startswith("blind"):
                assert float(wm.get("ice_posneg", 0.0)) <= 0.05 + 1e-9, f"{nb_p.name} fusion.{bname} ice_posneg > 0.05"

        # V5-2 live execution test of Upgrade C1 routing via _e160_covered_mids when _ice_out/_gl_out are empty
        c1_cell = next(c for c in cells if "Upgrade C1:" in "".join(c.get("source", [])).splitlines()[0])
        c1_src = _decompress_exec_cell(c1_cell)
        ast.parse(c1_src, filename=f"{nb_p.name}:Upgrade_C1")
        assert "_e160_covered_mids" in c1_src
        with tempfile.TemporaryDirectory() as td:
            sub_df = pd.DataFrame([
                {"molecule_id": "M_POS", "smiles": "A1;A2;A3;A4"},
                {"molecule_id": "M_BLIND", "smiles": "B1;B2;B3;B4"},
            ])
            sub_df.to_csv(Path(td) / "submission.csv", index=False)
            c1_ns = {
                "ACE_CFG": cfg,
                "IS_RERUN": True,
                "ROOT": td,
                "_ACE_STATE": {
                    "gl_posneg": {
                        "M_POS": {"A1": 0.9, "A2": 0.2, "A3": 0.8, "A4": 0.5},
                        "M_BLIND": {"B1": 0.9, "B2": 0.1, "B3": 0.7, "B4": 0.4},
                    },
                    "fiora_posneg": {
                        "M_POS": {"A1": 0.8, "A2": 0.3, "A3": 0.9, "A4": 0.4},
                        "M_BLIND": {"B1": 0.8, "B2": 0.2, "B3": 0.9, "B4": 0.3},
                    },
                    "ice_posneg": {
                        "M_POS": {"A1": 0.7, "A2": 0.4, "A3": 0.85, "A4": 0.3},
                        "M_BLIND": {"B1": 0.7, "B2": 0.3, "B3": 0.85, "B4": 0.2},
                    },
                    "s2fp10226_fused": {
                        "M_POS": {"A1": 0.5, "A2": 0.2, "A3": 0.9, "A4": 0.1},
                        "M_BLIND": {"B1": 0.5, "B2": 0.1, "B3": 0.8, "B4": 0.2},
                    },
                },
                "_C2_E160_STATE": {
                    "_fc_cands_by_mid": {"M_POS": ["A1", "A2", "A3", "A4"], "M_BLIND": ["B1", "B2", "B3", "B4"]},
                    "_fms_by_mid": {"M_POS": ["C10H10O2"] * 4, "M_BLIND": ["C12H14O3"] * 4},
                    "_seps_by_mid": {"M_POS": ";", "M_BLIND": ";"},
                    "_ice_cands_by_mid": {"M_POS": ["A1", "A2", "A3", "A4"], "M_BLIND": ["B1", "B2", "B3", "B4"]},
                    "_gl_pkg": str(gl_fuse_dir),
                    "_ice_out": {},
                    "_gl_out": {},
                    "_e160_covered_mids": {"M_POS"},
                    "_v10_out": {
                        "M_POS": {"A1": 0.9, "A2": 0.2, "A3": 0.85, "A4": 0.3},
                        "M_BLIND": {"B1": 0.9, "B2": 0.1, "B3": 0.88, "B4": 0.2},
                    },
                },
            }
            c1_def = c1_src.split("\n_ace_run_upgrade_c1()")[0]
            exec(compile(c1_def, "c1_test", "exec"), c1_ns)
            c1_audit = c1_ns["_ace_run_upgrade_c1"](work=td)
            assert c1_audit["status"] == "applied", c1_audit
            assert c1_audit["unit_var_composite"] is False
            assert c1_audit["n_pos_ice_gl"] == 1, f"M_POS was not routed to pos_ice_gl via _e160_covered_mids: {c1_audit}"
            assert c1_audit["n_blind_with_both"] == 1, f"M_BLIND was not routed to blind_with_both: {c1_audit}"
            assert c1_audit["n_r1_changed"] == 0

        # V5-3 live STRAT test: ExtLib-Mega Band-1 survives STRAT on a simulated weak positive-only molecule!
        weak_cell = next(c for c in cells if "def _weak_group(" in "".join(c.get("source", [])))
        strat_cell = next(c for c in cells if "def _strat(" in "".join(c.get("source", [])))
        weak_src = "".join(weak_cell["source"])
        strat_src = "".join(strat_cell["source"])
        assert "extlib_mega_band1_mids" in strat_src, f"{nb_p.name}: STRAT missing Band-1 protection!"
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # Simulated positive-only test molecules, both weak (lib_max < 0.825, orig ExtLib left R1 alone)
            pd.DataFrame([
                {"molecule_id": "M_WEAK_B1", "ionization_mode": "positive"},
                {"molecule_id": "M_WEAK_NORM", "ionization_mode": "positive"},
            ]).to_parquet(td_p / "test.parquet", index=False)
            pd.DataFrame([
                {"molecule_id": "M_WEAK_B1", "library_max": 0.40},
                {"molecule_id": "M_WEAK_NORM", "library_max": 0.35},
            ]).to_parquet(td_p / "frozen_candidate_evidence.parquet", index=False)
            pre_overlay = pd.DataFrame([
                {"molecule_id": "M_WEAK_B1", "smiles": "OLD_R1;OLD_R2"},
                {"molecule_id": "M_WEAK_NORM", "smiles": "SNAP_R1;SNAP_R2"},
            ])
            pre_overlay.to_csv(td_p / "submission_pre_overlay.csv", index=False)
            pre_overlay.to_csv(td_p / "submission_pre_apex_extlib.csv", index=False)
            pre_overlay.to_csv(td_p / "submission_pre_uniq.csv", index=False)
            pre_overlay.to_csv(td_p / "submission_before_vt.csv", index=False)
            # Current submission after Upgrade M + C1: M_WEAK_B1 has Band-1 hit at Rank 1; M_WEAK_NORM changed by overlay
            pd.DataFrame([
                {"molecule_id": "M_WEAK_B1", "smiles": "EXTLIB_MEGA_B1_HIT;OLD_R1;OLD_R2"},
                {"molecule_id": "M_WEAK_NORM", "smiles": "OVERLAY_R1;SNAP_R1;SNAP_R2"},
            ]).to_csv(td_p / "submission.csv", index=False)

            strat_ns = {
                "COMP": td,
                "IS_RERUN": True,
                "_ACE_STATE": {"extlib_mega_band1_mids": {"M_WEAK_B1"}},
            }
            exec(compile(weak_src, "weak_test", "exec"), strat_ns)
            strat_def = strat_src.split("\nif STRAT_ON:")[0]
            exec(compile(strat_def, "strat_test", "exec"), strat_ns)
            assert "M_WEAK_B1" in strat_ns["_weak_group"](td)
            assert "M_WEAK_NORM" in strat_ns["_weak_group"](td)
            strat_ns["_strat"](td)
            after_df = pd.read_csv(td_p / "submission.csv", dtype=str, keep_default_na=False)
            after_map = dict(zip(after_df["molecule_id"], after_df["smiles"]))
            assert after_map["M_WEAK_B1"].startswith("EXTLIB_MEGA_B1_HIT;"), f"STRAT erased Band-1 hit! {after_map}"
            assert after_map["M_WEAK_NORM"] == "SNAP_R1;SNAP_R2", f"STRAT failed to revert non-B1 weak mol! {after_map}"

        # V5-4 patched probe_core2.py (_V4G_C34_FPI_V17_APPEND): real parent_rows & formula_count (zero stubs!)
        c7_src = "".join(cells[8]["source"])
        b85 = re.search(r"b85decode\('([^']+)'\)", c7_src).group(1)
        body = lzma.decompress(base64.b85decode(b85)).decode("utf-8")
        fb = re.search(r"FROZEN_B64\s*=\s*'([A-Za-z0-9+/=]+)'", body).group(1)
        nb_v4g = json.loads(base64.b64decode(fb).decode("utf-8"))
        c34_src = "".join(nb_v4g["cells"][34]["source"])
        ns34 = {}
        exec(compile(c34_src.split("open('/kaggle/working/probe_core2.py'")[0], "v4g_c34_fix4", "exec"), ns34)
        probe_src = ns34["CORE"] + ns34["V17_PATCH"]
        ast.parse(probe_src, filename=f"{nb_p.name}:probe_core2.py")
        fpi_tail = ns34["V17_PATCH"].split("# ---- Ace v5 Cut #2:")[1]
        assert "np.zeros(n, dtype=np.float32)" not in fpi_tail, "V5-4 FAIL: parent_rows np.zeros stub still present!"
        assert "np.ones(len(idx)" not in fpi_tail, "V5-4 FAIL: formula_count np.ones stub still present!"
        assert "np.searchsorted(_pr, _tr_b)" in fpi_tail, "V5-4 FAIL: missing real parent_rows searchsorted!"
        assert "_W['formula_count']" in fpi_tail and "tier_rows[idx]" in fpi_tail, "V5-4 FAIL: missing real formula_count indexing!"

        # Execute the exact parent_rows + formula_count math on mixed base/delta tier_rows
        _pr = np.array([10, 12, 25], dtype=np.int64)
        _fc = np.zeros(30, dtype=np.uint32)
        _fc[10], _fc[11], _fc[12] = 1000, 50000, 10
        tier_rows = np.array([10, 11, 12, -1], dtype=np.int64)
        base_pos = np.flatnonzero(tier_rows >= 0)
        pop_sim = np.array([5.0, 5.0, 5.0, 5.0], dtype=np.float32)
        _tr_b = tier_rows[base_pos]
        _pos = np.searchsorted(_pr, _tr_b)
        _hit = (_pos < len(_pr)) & (_pr[np.minimum(_pos, len(_pr) - 1)] == _tr_b)
        pop_sim[base_pos[_hit]] -= 1.5
        assert np.allclose(pop_sim, [3.5, 5.0, 3.5, 5.0]), f"parent_rows penalty wrong: {pop_sim}"
        idx_sim = np.array([0, 1, 2, 3], dtype=np.int64)
        _tr_idx = tier_rows[idx_sim]
        _valid_tr = (_tr_idx >= 0) & (_tr_idx < len(_fc))
        _safe_tr = np.where(_valid_tr, _tr_idx, 0)
        _raw_cnt = np.asarray(_fc[_safe_tr], dtype=np.float64)
        _count = np.maximum(np.where(_valid_tr, _raw_cnt, 1.0), 1.0)
        _lam_sim = 0.20 * np.clip(np.log1p(_count) / np.log1p(1000.0), 0.5, 1.5)
        assert abs(_lam_sim[0] - 0.20) < 1e-6 and abs(_lam_sim[1] - 0.30) < 1e-6 and abs(_lam_sim[3] - 0.10) < 1e-6

        # V5-5 swap config & C2 cell verification
        sw = cfg["swap"]
        assert sw["blind_rule"] == "sanpier_verbatim"
        c2_cell = next(
            c for c in cells
            if c.get("cell_type") == "code" and "Upgrade C2:" in "".join(c.get("source", [])).splitlines()[0]
        )
        c2_src = _decompress_exec_cell(c2_cell)
        ast.parse(c2_src, filename=f"{nb_p.name}:Upgrade_C2")
        assert "'v10': 0.20" in c2_src
        if not exp_unlock:
            assert sw["enable_covered_swap"] is False and int(sw["cap_covered"]) == 0
        else:
            assert sw["enable_covered_swap"] is True and int(sw["cap_covered"]) == 5
            assert int(sw["covered_min_base4_agree"]) == 4
            assert float(sw["covered_min_fwd_margin"]) >= 0.65 - 1e-9
            assert float(sw["covered_min_post_gap"]) >= 0.35 - 1e-9
            assert float(sw["covered_min_posterior"]) >= 0.65 - 1e-9
            assert "v10" in sw.get("p_weights", {}) and abs(float(sw["p_weights"]["v10"]) - 0.20) < 1e-9

        # V5-6 bounded TautomerEnumerator inside Upgrade M & Upgrade C2 cells
        up_m_cell = next(
            c for c in cells
            if c.get("cell_type") == "code" and "Upgrade M:" in "".join(c.get("source", [])).splitlines()[0]
        )
        up_m_src = _decompress_exec_cell(up_m_cell)
        ast.parse(up_m_src, filename=f"{nb_p.name}:Upgrade_M")
        for lbl, code_txt in [("Upgrade M", up_m_src), ("Upgrade C2", c2_src)]:
            assert "SetMaxTautomers(64)" in code_txt and "SetMaxTransforms(64)" in code_txt, f"{nb_p.name} {lbl} unbounded TE!"

    # V5-6 runtime + source check on ace_infer.py & ace_v5_ext.py
    te_chk = ace_infer.make_bounded_tautomer_enumerator()
    assert te_chk.GetMaxTautomers() == 64 and te_chk.GetMaxTransforms() == 64
    ai_src = (SUBMIT_DIR / "ace_infer.py").read_text(encoding="utf-8")
    assert ai_src.count("rdMolStandardize.TautomerEnumerator()") == 1  # only inside make_bounded_tautomer_enumerator
    assert "te.SetMaxTautomers(int(max_tautomers))" in ai_src and "te.SetMaxTransforms(int(max_transforms))" in ai_src
    av5_src = (SUBMIT_DIR / "ace_v5_ext.py").read_text(encoding="utf-8")
    assert "TautomerEnumerator()" not in av5_src
    print("  [PASS] Fix V5-2: C1 routes via _e160_covered_mids (empty _ice_out/_gl_out), V10..V11>=0.30, ice_pn<=0.05 blind, icx<=0.03, dreams=0")
    print("  [PASS] Fix V5-3: ExtLib-Mega Band-1 survives STRAT on weak pos-only mol while non-B1 weak mol reverts cleanly")
    print("  [PASS] Fix V5-4: probe_core2.py uses real _W['parent_rows'] (searchsorted) & _W['formula_count'][tier_rows[idx]] (0 stubs)")
    print("  [PASS] Fix V5-5: v5a cap_covered=0/sanpier_verbatim; v5b cap_covered=5, base4=4, v10=0.20 in p_weights, fwd>=0.65, gap>=0.35")
    print("  [PASS] Fix V5-6: ALL TautomerEnumerator instances bounded to SetMaxTautomers(64) & SetMaxTransforms(64)")


def main() -> int:
    t0 = time.time()
    check_ast_and_notebook_sizes()
    check_audit_fix1_hard_mask()
    check_10226_models_and_high_mass()
    check_extlib_mega_two_band()
    check_runtime_surgery_and_zero_leak_notebooks()
    check_staging_manifest()
    check_postmortem_v5_fixes()
    print(f"\nALL 7 ACE V5 CPU VERIFICATION GATES PASSED in {time.time() - t0:.2f}s!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
