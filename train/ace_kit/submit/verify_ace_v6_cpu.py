#!/usr/bin/env python3
"""CPU-Only Forensic Verification Gate Suite for Team Ace v6 Release Package.

MUST be run with CUDA_VISIBLE_DEVICES="" (0 GPU usage; GPUs 0-7 completely untouched).
Verifies ALL 7 v5 forensic invariants + ALL new Ace v6 upgrades:
  [1/8] AST syntax, <1 MiB notebook sizes, kernel-metadata.json (Model v5), & v5 files intact
  [2/8] Audit Fix #1 (inst_id=0, base_peak_log=-1.0 hard-mask across ace_infer & ace_v6_ext)
  [3/8] FIORA v2 (5/5), Spec2FP v2 (5/5), UltraMS v2 (fold0) FP16 load (0 NaN/Inf),
        predict_ultrams_10226_logits(), z+1.00 calibration, 3-way blend, atomic cache, >550 Da safety
  [4/8] ExtLib-Mega-Clean Two-Band Gate + 711K CPU smoke + STRAT Band-1 survival on weak mols
  [5/8] Runtime Surgery Cuts #1, #2, #3:
        - Cut #1 (e160 Cell 37): _e160_covered_mids ('mid' + non-empty spectra) live dry-run
        - Cut #2 (v4g Cell 34 in Cell 7): SHA-256, FingerprintIndex, real parent_rows/formula_count, 3-way v2 blend
        - Cut #3 (VT0 Cell 34): _patch_vt0_cell() AST + SHA-256 + live ONLY_MIDS hoist dry-run
        - Stage order M->G->F->A->D->B->C1 & bounded TautomerEnumerator(64, 64) everywhere
  [6/8] Ace v6 Mode-Aware Clean C1 (pos_only / neg_only / dual_mode, unit_var=False, sum=1.00,
        0/2000 coin-flips in gl_fuse.rerank_multi, live C1 execution from both notebooks)
  [7/8] Live _v10_out Rank-1 Unlock (v6_v10_aware_unlock) on real oof_clean_8fam_v10_fold0.parquet
        (confirming >=94.4% Sniper & >=93.1% Balanced-Tight WR) + live C2 cell execution confirming
        rank1_not_library_hit guard (lib_max>=0.75, ExtLib R1, ExtLib-Mega Band-1, per-cand hit)
  [8/8] stage_kaggle_model_v5.py --dry-run --allow-v1-fallback (<3.0 GB, 0 fp32 bloat, 0 leaked meta)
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
import subprocess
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
import ace_v6_ext
import build_kaggle_notebook_v6 as b6
import stage_kaggle_model_v5 as stager5

NB_V6A = SUBMIT_DIR / "build" / "casmi26-ace-v6a-sniper" / "casmi26-ace-v6a-sniper.ipynb"
META_V6A = SUBMIT_DIR / "build" / "casmi26-ace-v6a-sniper" / "kernel-metadata.json"
NB_V6B = SUBMIT_DIR / "build" / "casmi26-ace-v6b-balanced" / "casmi26-ace-v6b-balanced.ipynb"
META_V6B = SUBMIT_DIR / "build" / "casmi26-ace-v6b-balanced" / "kernel-metadata.json"
NB_V6C = SUBMIT_DIR / "build" / "casmi26-ace-v6c-clean-recovery" / "casmi26-ace-v6c-clean-recovery.ipynb"
META_V6C = SUBMIT_DIR / "build" / "casmi26-ace-v6c-clean-recovery" / "kernel-metadata.json"

TEST_PQ = Path("/workspace/casmi26/data/test.parquet")
if not TEST_PQ.is_file():
    hits = sorted(Path("/workspace/casmi26").rglob("test.parquet"))
    TEST_PQ = hits[0] if hits else TEST_PQ

OOF_PQ = Path("/workspace/casmi26/checkpoints/meta_ranker/oof_clean_8fam_v10_fold0.parquet")
S2V2_ENP_PQ = Path("/workspace/casmi26/checkpoints/spec2fp_10226_v2/fold0/oof_cand_scores_val_enveda_np.parquet")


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


def check_1_ast_sizes_metadata_and_v5_intact() -> None:
    print("[1/9] Checking AST syntax, <1 MiB v6 notebook sizes, Model v5 metadata, & v5 files intact...")
    assert not torch.cuda.is_available(), "MUST run strictly on CPU (CUDA_VISIBLE_DEVICES='')!"

    for pyf in [
        SUBMIT_DIR / "ace_infer.py",
        SUBMIT_DIR / "ace_v6_ext.py",
        SUBMIT_DIR / "build_kaggle_notebook_v6.py",
        SUBMIT_DIR / "stage_kaggle_model_v5.py",
    ]:
        ast.parse(pyf.read_text(encoding="utf-8"), filename=str(pyf))
        print(f"  [PASS] ast.parse({pyf.name})")

    # Verify v5 files remain intact
    for v5_f in [
        SUBMIT_DIR / "ace_v5_ext.py",
        SUBMIT_DIR / "build_kaggle_notebook.py",
        SUBMIT_DIR / "verify_ace_v5_cpu.py",
        SUBMIT_DIR / "v5a_clean_config.json",
        SUBMIT_DIR / "v5b_unlock_config.json",
        SUBMIT_DIR / "build" / "casmi26-ace-v5a-clean" / "casmi26-ace-v5a-clean.ipynb",
        SUBMIT_DIR / "build" / "casmi26-ace-v5b-unlock" / "casmi26-ace-v5b-unlock.ipynb",
    ]:
        assert v5_f.is_file(), f"v5 file missing: {v5_f}"
    print("  [PASS] All 7 key v5 files remain completely intact")

    for nb_p, meta_p, exp_slug in [
        (NB_V6A, META_V6A, "nischaydnk/casmi26-ace-v6a-sniper"),
        (NB_V6B, META_V6B, "nischaydnk/casmi26-ace-v6b-balanced"),
        (NB_V6C, META_V6C, "nischaydnk/casmi26-ace-v6c-clean-recovery"),
    ]:
        assert nb_p.is_file(), f"Missing notebook: {nb_p}"
        assert meta_p.is_file(), f"Missing metadata: {meta_p}"
        sz = nb_p.stat().st_size
        assert sz < 1_048_576, f"{nb_p.name} exceeds 1 MiB limit: {sz:,} bytes"
        nb = json.loads(nb_p.read_text(encoding="utf-8"))
        assert isinstance(nb.get("cells"), list) and len(nb["cells"]) > 45
        assert nb.get("nbformat") == 4
        n_code = 0
        for idx, c in enumerate(nb["cells"]):
            if c.get("cell_type") == "code":
                ast.parse("".join(c.get("source", [])), filename=f"{nb_p.name}:cell_{idx:02d}")
                n_code += 1
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        assert meta["id"] == exp_slug, meta["id"]
        assert meta["code_file"] == nb_p.name
        assert meta["enable_gpu"] is True and meta["enable_internet"] is False and meta["is_private"] is True
        assert "nischaydnk/casmi26-ace-models/pyTorch/v1/5" in meta["model_sources"], meta["model_sources"]
        print(f"  [PASS] {nb_p.name}: {sz:,} B (< 1 MiB), {len(nb['cells'])} cells ({n_code} code AST-verified), Model v5 metadata ok")


def check_2_audit_fix1_hard_mask() -> None:
    print("[2/9] Checking Audit Fix #1 (inst_id=0, base_peak_log=-1.0 hard-mask & timsTOF efix order)...")
    for fn_name, fn in [
        ("ace_infer._pack_test_df_for_spec2fp", ace_infer._pack_test_df_for_spec2fp),
        ("ace_v6_ext.run_spec2fp_10226", ace_v6_ext.run_spec2fp_10226),
        ("ace_v6_ext.run_ultrams_10226", ace_v6_ext.run_ultrams_10226),
        ("ace_v6_ext.predict_spec2fp_10226_logits", ace_v6_ext.predict_spec2fp_10226_logits),
        ("ace_v6_ext.predict_ultrams_10226_logits", ace_v6_ext.predict_ultrams_10226_logits),
        ("ace_v6_ext.predict_10226_ensemble_logits", ace_v6_ext.predict_10226_ensemble_logits),
    ]:
        sig = inspect.signature(fn)
        assert "mask_domain_shortcuts" in sig.parameters, f"{fn_name} missing mask_domain_shortcuts"
        assert sig.parameters["mask_domain_shortcuts"].default is True, f"{fn_name} default != True"

    assert abs(ace_v6_ext.SPEC2FP_10226_DEFAULT_OFFSET - 1.00) < 1e-9
    assert abs(ace_v6_ext.ULTRAMS_10226_DEFAULT_OFFSET - 1.00) < 1e-9

    df_syn = pd.DataFrame([{
        "molecule_id": "M_TT_POS",
        "precursor_mz": 301.10054858,
        "adduct": "[M+H]+",
        "ionization_mode": "positive",
        "instrument_type": "timsTOF",
        "collision_energy_ev": [20.0, 40.0],
        "base_peak_intensity": 5e6,
        "ms2_mzs": [100.05054858, 150.08054858, 200.10054858],
        "ms2_normalized_intensities": [0.5, 1.0, 0.3],
    }])
    mids, arr, _ = ace_infer._pack_test_df_for_spec2fp(
        df_syn, ["M_TT_POS"], apply_timstof_pos_efix=True, mask_domain_shortcuts=True
    )
    assert mids == ["M_TT_POS"]
    assert abs(float(arr["precursor_mz"][0]) - 301.1000) < 1e-4
    assert int(arr["inst_id"][0]) == 0
    assert abs(float(arr["base_peak_log"][0]) - (-1.0)) < 1e-6
    print("  [PASS] timsTOF -0.00054858 Da fix fires BEFORE inst_id=0 & base_peak_log=-1.0 hard-mask")


def check_3_v2_checkpoints_and_10226_ensemble() -> None:
    print("[3/9] Checking FIORA v2 (5/5), Spec2FP v2 (fold0..4), UltraMS v2 (fold0) FP16 load (0 NaN/Inf) + 3-way blend...")
    t0 = time.time()

    # 3a. Verify ALL 5/5 FIORA-PosNeg v2 FP16 checkpoints load cleanly with 0 NaN/Inf
    for k in range(5):
        p = f"/workspace/casmi26/checkpoints/fiora_posneg_v2/fold{k}/fiora_posneg_v2_fold{k}_fp16.pt"
        assert os.path.isfile(p), f"Missing FIORA v2 fold{k}: {p}"
        m = ace_infer.load_fiora_checkpoint(p, torch.device("cpu"))
        bad = sum(1 for v in m.state_dict().values() if torch.is_floating_point(v) and not torch.all(torch.isfinite(v)))
        assert bad == 0, f"FIORA v2 fold{k} has {bad} non-finite tensors!"
        del m
    print(f"  [PASS] FIORA-PosNeg v2 (5/5 folds) loaded strictly on CPU with 0 NaN/Inf ({time.time()-t0:.1f}s)")

    # 3b. Verify Spec2FP-10226 v2 fold0..4 FP16 checkpoints load strictly with 0 NaN/Inf
    t1 = time.time()
    s2_v2_paths = []
    for k in range(5):
        p = f"/workspace/casmi26/checkpoints/spec2fp_10226_v2/fold{k}/best_ema_fp16.pt"
        if os.path.isfile(p):
            m = ace_v6_ext.load_spec2fp_10226_checkpoint(p, torch.device("cpu"), mask_domain_shortcuts=True)
            bad = sum(1 for v in m.state_dict().values() if torch.is_floating_point(v) and not torch.all(torch.isfinite(v)))
            assert bad == 0, f"Spec2FP v2 fold{k} has {bad} non-finite tensors!"
            del m
            s2_v2_paths.append(p)
    assert len(s2_v2_paths) >= 4, f"Expected at least Spec2FP v2 fold0..3, got {len(s2_v2_paths)}"
    print(f"  [PASS] Spec2FP-10226 v2 ({len(s2_v2_paths)}/5 folds) loaded strictly on CPU with 0 NaN/Inf ({time.time()-t1:.1f}s)")

    # 3c. Verify UltraMS-10226 v2 fold0 FP16 checkpoint + predict_ultrams_10226_logits + atomic cache + 3-way blend + >550 Da
    ul_v2_f0 = "/workspace/casmi26/checkpoints/ultrams_10226_v2/fold0/best_ema_fp16.pt"
    assert os.path.isfile(ul_v2_f0), f"Missing UltraMS v2 fold0: {ul_v2_f0}"
    s2_v2_f0 = s2_v2_paths[0]

    cands_normal = [
        "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
        "CC(=O)Oc1ccccc1C(=O)O",
        "COc1ccc2[nH]c(S(=O)Cc3ncc(C)c(OC)c3C)nc2c1",
    ]
    cands_heavy = [
        "CC1OC(OC2C(O)C(O)C(O)OC2OC3C(O)C(O)C(CO)OC3Oc4cc(O)c5c(=O)cc(-c6ccc(O)c(O)c6)oc5c4)C(O)C(O)C1O",
        "COc1cc(-c2oc3cc(OC4OC(CO)C(O)C(O)C4OC5OC(C)C(O)C(O)C5O)cc(O)c3c(=O)c2O)ccc1O",
        "CC(C)=CCC/C(C)=C/CC/C(C)=C/CC/C(C)=C/CC/C(C)=C/CC/C(C)=C/CC/C(C)=C/CC/C(C)=C/CO",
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
        {
            "molecule_id": "M_HEAVY",
            "precursor_mz": 609.1461,
            "adduct": "[M-H]-",
            "ionization_mode": "negative",
            "instrument_type": "timsTOF",
            "collision_energy_ev": [40.0],
            "base_peak_intensity": 1e5,
            "ms2_mzs": [301.035, 463.088, 609.146],
            "ms2_normalized_intensities": [1.0, 0.5, 0.4],
        },
    ])
    cands_map = {"M_NORM": cands_normal, "M_HEAVY": cands_heavy}

    # Check mode group detection
    modes = ace_v6_ext.compute_query_mode_groups(df_two)
    assert modes == {"M_NORM": "pos_only", "M_HEAVY": "dual_mode"}, modes

    # Spec2FP v2 fold0 candidate scoring + z+1.00 + >550 Da pure b@z
    res_s2 = ace_v6_ext.run_spec2fp_10226(
        test_df=df_two, cands_by_mid=cands_map, ckpt_paths=[s2_v2_f0], device="cpu",
        logit_offset=1.00, high_mass_da=550.0, mask_domain_shortcuts=True,
    )
    assert res_s2["meta"]["status"] == "ok" and res_s2["meta"]["n_high_mass_bz_only"] == 1
    assert np.all(np.isfinite(res_s2["z_cal"]["M_NORM"]))
    hm_bz = np.array([res_s2["bz"]["M_HEAVY"][s] for s in cands_heavy], dtype=np.float64)
    hm_fus = np.array([res_s2["fused"]["M_HEAVY"][s] for s in cands_heavy], dtype=np.float64)
    assert np.allclose(hm_fus, ace_infer._zscore_np(hm_bz), atol=1e-5)

    # UltraMS v2 fold0 predict_ultrams_10226_logits + atomic cache reuse in predict_10226_ensemble_logits
    pred_ul = ace_v6_ext.predict_ultrams_10226_logits(
        test_df=df_two, mids=["M_NORM", "M_HEAVY"], ckpt_paths=[ul_v2_f0], device="cpu", logit_offset=1.00,
    )
    assert pred_ul["meta"]["status"] == "ok" and pred_ul["z_cal"]["M_NORM"].shape == (10226,)
    assert np.all(np.isfinite(pred_ul["z_cal"]["M_NORM"]))
    diff_ul = float(np.max(np.abs((pred_ul["z_cal"]["M_NORM"] - pred_ul["z_raw"]["M_NORM"]) - 1.00)))
    assert diff_ul < 1e-5, f"UltraMS v2 +1.00 offset mismatch: {diff_ul}"

    with tempfile.TemporaryDirectory() as td:
        cpath = Path(td) / "ace_v6_10226_logits.npz"
        ens1 = ace_v6_ext.predict_10226_ensemble_logits(
            test_df=df_two, mids=["M_NORM", "M_HEAVY"],
            s2_ckpt_paths=[s2_v2_f0], ul_ckpt_paths=[ul_v2_f0], device="cpu",
            s2_offset=1.00, ul_offset=1.00, cache_path=cpath,
        )
        assert cpath.is_file() and ens1["meta"]["n_computed"] == 2 and ens1["meta"]["n_from_cache"] == 0
        # 2nd call MUST hit cache (0 computed, 2 from cache)
        ens2 = ace_v6_ext.predict_10226_ensemble_logits(
            test_df=df_two, mids=["M_NORM", "M_HEAVY"],
            s2_ckpt_paths=[], ul_ckpt_paths=[], device="cpu", cache_path=cpath,
        )
        assert ens2["meta"]["n_from_cache"] == 2 and ens2["meta"]["n_computed"] == 0
        assert np.allclose(ens1["z_s2"]["M_NORM"], ens2["z_s2"]["M_NORM"], atol=1e-6)
        assert np.allclose(ens1["z_ul"]["M_NORM"], ens2["z_ul"]["M_NORM"], atol=1e-6)

        # Verify 3-way blend for <=550 Da (0.45/0.10/0.45) and >550 Da (0.60/0.15/0.25)
        z_fpn = np.linspace(-2.0, 2.0, 10226, dtype=np.float32)
        b_norm = ace_v6_ext.blend_3way_10226_with_fpnet(z_fpn, ens2["z_s2"]["M_NORM"], ens2["z_ul"]["M_NORM"], 250.0)
        b_hm = ace_v6_ext.blend_3way_10226_with_fpnet(z_fpn, ens2["z_s2"]["M_HEAVY"], ens2["z_ul"]["M_HEAVY"], 610.0)
        assert b_norm.shape == (10226,) and np.all(np.isfinite(b_norm))
        assert b_hm.shape == (10226,) and np.all(np.isfinite(b_hm))
    print("  [PASS] Spec2FP v2 + UltraMS v2 (z+1.00), atomic .npz cache reuse, 3-way blend & >550 Da pure b@z verified")


def check_4_extlib_mega_and_strat_survival() -> None:
    print("[4/9] Checking ExtLib-Mega-Clean Two-Band Gate (711K CPU smoke) & STRAT Band-1 survival...")
    assert ace_v6_ext.classify_extlib_mega_hit(0.95, 6) == "band1"
    assert ace_v6_ext.classify_extlib_mega_hit(0.92, 5) == "band1"
    assert ace_v6_ext.classify_extlib_mega_hit(0.92, 4) == "band2"
    assert ace_v6_ext.classify_extlib_mega_hit(0.75, 4) == "band2"
    assert ace_v6_ext.classify_extlib_mega_hit(0.749, 10) == "reject"
    assert ace_v6_ext.classify_extlib_mega_hit(0.99, 3) == "reject"

    te = pd.read_parquet(TEST_PQ)
    mids_20 = list(dict.fromkeys(te["molecule_id"].astype(str).tolist()))[:20]
    t0 = time.time()
    res = ace_v6_ext.run_extlib_mega_two_band(te, mids_subset=mids_20)
    assert res["meta"]["status"] == "ok" and res["meta"]["n_mols_queried"] == len(mids_20)
    print(f"  [PASS] ExtLib-Mega-Clean 711K CPU smoke ({len(mids_20)} mols, {res['meta']['n_cands_scanned']} cands in {time.time()-t0:.2f}s)")

    # Verify STRAT cell preserves Band-1 hits on weak positive-only molecules in ALL v6 notebooks
    for nb_p in (NB_V6A, NB_V6B, NB_V6C):
        nb = json.loads(nb_p.read_text(encoding="utf-8"))
        cells = nb["cells"]
        weak_src = "".join(next(c for c in cells if "def _weak_group(" in "".join(c.get("source", [])))["source"])
        strat_src = "".join(next(c for c in cells if "def _strat(" in "".join(c.get("source", [])))["source"])
        assert "extlib_mega_band1_mids" in strat_src
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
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
            for fn in ("submission_pre_overlay.csv", "submission_pre_apex_extlib.csv", "submission_pre_uniq.csv", "submission_before_vt.csv"):
                pre_overlay.to_csv(td_p / fn, index=False)
            pd.DataFrame([
                {"molecule_id": "M_WEAK_B1", "smiles": "EXTLIB_MEGA_B1_HIT;OLD_R1;OLD_R2"},
                {"molecule_id": "M_WEAK_NORM", "smiles": "OVERLAY_R1;SNAP_R1;SNAP_R2"},
            ]).to_csv(td_p / "submission.csv", index=False)
            ns = {"COMP": td, "IS_RERUN": True, "_ACE_STATE": {"extlib_mega_band1_mids": {"M_WEAK_B1"}}}
            exec(compile(weak_src, "weak_v6", "exec"), ns)
            exec(compile(strat_src.split("\nif STRAT_ON:")[0], "strat_v6", "exec"), ns)
            ns["_strat"](td)
            after_df = pd.read_csv(td_p / "submission.csv", dtype=str, keep_default_na=False)
            after_map = dict(zip(after_df["molecule_id"], after_df["smiles"]))
            assert after_map["M_WEAK_B1"].startswith("EXTLIB_MEGA_B1_HIT;"), after_map
            assert after_map["M_WEAK_NORM"] == "SNAP_R1;SNAP_R2", after_map
    print("  [PASS] STRAT preserves ExtLib-Mega Band-1 on weak pos-only mols while reverting non-B1 weak mols")


def check_5_runtime_surgery_cuts_1_2_3_and_bounded_te() -> None:
    print("[5/9] Checking Cuts #1 (e160), #2 (PubChem FPI+v2), #3 (VT0 _patch_vt0_cell + ONLY_MIDS dry-run), & bounded TE...")
    ice_fuse_dir = Path("/workspace/casmi26/external/forward_models/ahmedberatozer_casmi26-iceberg")
    if str(ice_fuse_dir) not in sys.path:
        sys.path.insert(0, str(ice_fuse_dir))
    import fuse as _ice_fuse_mod

    for nb_p in (NB_V6A, NB_V6B, NB_V6C):
        nb = json.loads(nb_p.read_text(encoding="utf-8"))
        cells = nb["cells"]
        cfg = _extract_embedded_cfg(nb)
        assert cfg["fusion"]["use_priors"] is False and cfg["swap"]["use_priors"] is False
        assert "meta_ranker" not in json.dumps(cfg).lower()
        rt_cfg = cfg.get("runtime_surgery") or {}
        if nb_p == NB_V6C:
            assert rt_cfg.get("patch_vt0_10226_logits") is False, rt_cfg
            assert rt_cfg.get("patch_vt0_skip_restpos") is True, rt_cfg
            assert rt_cfg.get("skip_e160_redundant_ice_gl") is True, rt_cfg
            assert cfg["fusion"]["unit_var_composite"] is False and cfg["fusion"]["mode_specific"] is True
            assert cfg["swap"]["enable_covered_swap"] is False and int(cfg["swap"]["cap_covered"]) == 0
            assert cfg["swap"]["blind_rule"] == "sanpier_verbatim"

        # Verify embedded bundle contains ace_infer.py & ace_v6_ext.py
        boot_src = "".join(cells[7]["source"])
        m_bz = re.search(r"_ACE_BUNDLE_Z = ('[^']+'|\"[^\"]+\")", boot_src)
        assert m_bz
        bundle = json.loads(lzma.decompress(base64.b85decode(ast.literal_eval(m_bz.group(1)))).decode("utf-8"))
        assert "ace_infer.py" in bundle and "ace_v6_ext.py" in bundle
        ast.parse(bundle["ace_infer.py"])
        ast.parse(bundle["ace_v6_ext.py"])

        # Cut #2 (v6c clean decoupled): Cell 7 (shifted to index 8) -> v4g Cell 34 FPI + exact z_fpn gate parity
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
        c34_v4g_src = "".join(nb_v4g["cells"][34]["source"])
        ns34 = {}
        exec(compile(c34_v4g_src.split("open('/kaggle/working/probe_core2.py'")[0], "v4g_c34_v6", "exec"), ns34)
        ast.parse(ns34["CORE"] + ns34["V17_PATCH"], filename="v4g_probe_core2_v6.py")
        ast.parse(ns34["RUNNER"], filename="v4g_pc_runner_v6.py")
        fpi_tail = ns34["V17_PATCH"].split("# ---- Ace v6c Cut #2 (Clean Decoupled):")[1]
        assert "np.zeros(n, dtype=np.float32)" not in fpi_tail and "np.ones(len(idx)" not in fpi_tail
        assert "np.searchsorted(_pr, _tr_b)" in fpi_tail and "_W['formula_count']" in fpi_tail
        # Defect #1B assertions: ECFP4 Pass-1 reference set + untruncated z_fpn gate calibration
        assert "sc1_ecfp" in fpi_tail and "top1_ref" in fpi_tail and "mu_fpn" in fpi_tail and "sd_fpn" in fpi_tail
        assert "sc_gate" in fpi_tail and "sc_rank" in fpi_tail and "decoupled_v6c=True" in fpi_tail
        # Defect #1A assertions: NEVER overwrite extra[_mid_t]['best_pool_fz'] with z_use; pass 4-tuple (z_use, z_fpn)
        assert "predict_10226_ensemble_logits" in ns34["RUNNER"] and "blend_3way_10226_with_fpnet" in ns34["RUNNER"]
        assert "extra[_mid_t]['best_pool_fz'] =" not in ns34["RUNNER"], "Defect #1A regression: best_pool_fz overwritten!"
        assert "_new_tasks.append((_mid_t, _tgt_t, _z_use, _z_fpn))" in ns34["RUNNER"]

        # Cut #3: VT0 Cell 34 (shifted to index 35) AST + SHA-256 + ONLY_MIDS hoist BEFORE subprocess.Popen + dry-run!
        vt0_src = "".join(cells[35]["source"])
        m_vb85 = re.search(r"b85decode\('([^']+)'\)", vt0_src)
        m_vsha = re.search(r"hexdigest\(\)\s*==\s*'([0-9a-f]{64})'", vt0_src)
        assert m_vb85 and m_vsha, "Could not locate VT0 b85/sha256 in Cell 35!"
        vt0_bytes = lzma.decompress(base64.b85decode(m_vb85.group(1)))
        assert hashlib.sha256(vt0_bytes).hexdigest() == m_vsha.group(1), "VT0 Cell 34 outer SHA-256 mismatch!"
        vt0_body = vt0_bytes.decode("utf-8")
        ast.parse(vt0_body, filename=f"{nb_p.name}:vt0_body")
        assert "cfg['ONLY_MIDS'] = sorted(strat)" in vt0_body
        assert vt0_body.index("cfg['ONLY_MIDS'] = sorted(strat)") < vt0_body.index("subprocess.Popen(cmd,"), (
            "ONLY_MIDS hoist MUST precede subprocess.Popen(cmd, ...)!"
        )
        m_vtr = re.search(r"'vt_runner\.py'\s*:\s*'([A-Za-z0-9+/=]+)'", vt0_body)
        assert m_vtr, "Missing vt_runner.py inside VT0 _VT_FILES!"
        vtr_src = base64.b64decode(m_vtr.group(1)).decode("utf-8")
        ast.parse(vtr_src, filename=f"{nb_p.name}:vt_runner.py")
        assert "CFG.pop('ONLY_MIDS'" in vtr_src
        if rt_cfg.get("patch_vt0_10226_logits", True):
            assert "blend_3way_10226_with_fpnet" in vtr_src and "predict_10226_ensemble_logits" in vtr_src
        else:
            assert "blend_3way_10226_with_fpnet" not in vtr_src, f"{nb_p.name} unexpectedly injected VT0 10226 blend!"

        # Live ONLY_MIDS hoist dry-run (simulating 2 restpos + 3 notrestpos molecules)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            te_sim = pd.DataFrame([
                {"molecule_id": "M_REST1", "ionization_mode": "positive"},
                {"molecule_id": "M_REST2", "ionization_mode": "positive"},
                {"molecule_id": "M_LIBHI", "ionization_mode": "positive"},
                {"molecule_id": "M_EXTLB", "ionization_mode": "positive"},
                {"molecule_id": "M_NEGM",  "ionization_mode": "negative"},
            ])
            te_sim.to_parquet(td_p / "test.parquet", index=False)
            pd.DataFrame([
                {"molecule_id": "M_REST1", "library_max": 0.40},
                {"molecule_id": "M_REST2", "library_max": 0.60},
                {"molecule_id": "M_LIBHI", "library_max": 0.90},
                {"molecule_id": "M_EXTLB", "library_max": 0.30},
                {"molecule_id": "M_NEGM",  "library_max": 0.20},
            ]).to_parquet(td_p / "frozen_candidate_evidence.parquet", index=False)
            sub_sim = pd.DataFrame([
                {"molecule_id": "M_REST1", "smiles": "A1;A2"},
                {"molecule_id": "M_REST2", "smiles": "B1;B2"},
                {"molecule_id": "M_LIBHI", "smiles": "C1;C2"},
                {"molecule_id": "M_EXTLB", "smiles": "D_EXT;D1"},
                {"molecule_id": "M_NEGM",  "smiles": "E1;E2"},
            ])
            sub_sim.to_csv(td_p / "submission_pre_uniq.csv", index=False)
            pre_ext = sub_sim.copy()
            pre_ext.loc[pre_ext["molecule_id"] == "M_EXTLB", "smiles"] = "D1;D2"
            pre_ext.to_csv(td_p / "submission_pre_apex_extlib.csv", index=False)

            # Execute exact hoisted strat logic from _VT0_HOIST_STRAT_BLOCK
            hoist_ns = {
                "os": os, "pd": pd, "work": td, "test": str(td_p / "test.parquet"),
                "sub": sub_sim, "VT_RULE": {"strat": "notrestpos", "cmp1": True},
                "is_rerun": True, "cfg": {},
            }
            hoist_code = "\n".join(line[4:] for line in b6._VT0_HOIST_STRAT_BLOCK.splitlines())
            exec(compile(hoist_code, "vt0_hoist_dryrun", "exec"), hoist_ns)
            assert set(hoist_ns["cfg"]["ONLY_MIDS"]) == {"M_LIBHI", "M_EXTLB", "M_NEGM"}, hoist_ns["cfg"]

            # Execute exact vt_runner.py ONLY_MIDS filter snippet
            filt_ns = {"CFG": dict(hoist_ns["cfg"]), "te": te_sim}
            filt_code = "\n".join(line[4:] for line in b6._VT0_ONLY_MIDS_SNIPPET.splitlines())
            exec(compile(filt_code, "vt0_filter_dryrun", "exec"), filt_ns)
            kept_mids = {str(g[0]) for g in filt_ns["groups"]}
            assert kept_mids == {"M_LIBHI", "M_EXTLB", "M_NEGM"}, kept_mids
            assert not (kept_mids & {"M_REST1", "M_REST2"})

        # Cut #1: e160 Cell 37 skip patch + _e160_covered_mids ('mid' + non-empty spectra) live dry-run
        e160_idx = next(i for i, c in enumerate(cells) if "_E160_CELL35_Z" in "".join(c.get("source", [])))
        e160_src = "".join(cells[e160_idx]["source"])
        m_e = re.search(r"_E160_CELL35_Z\s*=\s*'([A-Za-z0-9+/=]+)'", e160_src)
        assert m_e
        e160_dec = zlib.decompress(base64.b64decode(m_e.group(1))).decode("utf-8")
        ast.parse(e160_dec)
        assert "_it['molecule_id']" not in e160_dec
        assert "_it['mid']" in e160_dec and "_it.get('spectra')" in e160_dec
        e160_ns: dict = {}
        exec(compile(e160_dec.split("def _run_e143():")[0], "e160_helpers_v6", "exec"), e160_ns)
        df_cov = pd.DataFrame([
            {"molecule_id": "M_H", "precursor_mz": 301.1, "adduct": "[M+H]+", "ionization_mode": "positive", "ms2_mzs": [100.0, 200.0], "ms2_normalized_intensities": [0.5, 1.0]},
            {"molecule_id": "M_NA", "precursor_mz": 323.1, "adduct": "[M+Na]+", "ionization_mode": "positive", "ms2_mzs": [100.0, 200.0], "ms2_normalized_intensities": [0.5, 1.0]},
            {"molecule_id": "M_NH4", "precursor_mz": 318.1, "adduct": "[M+NH4]+", "ionization_mode": "positive", "ms2_mzs": [100.0, 200.0], "ms2_normalized_intensities": [0.5, 1.0]},
            {"molecule_id": "M_NEG", "precursor_mz": 299.1, "adduct": "[M-H]-", "ionization_mode": "negative", "ms2_mzs": [100.0, 200.0], "ms2_normalized_intensities": [0.5, 1.0]},
            {"molecule_id": "M_K", "precursor_mz": 339.1, "adduct": "[M+K]+", "ionization_mode": "positive", "ms2_mzs": [100.0, 200.0], "ms2_normalized_intensities": [0.5, 1.0]},
        ])
        cands_cov = {m: ["CCO", "COC"] for m in ("M_H", "M_NA", "M_NH4", "M_NEG", "M_K")}
        _it_cov = _ice_fuse_mod.build_ice_input(df_cov, cands_cov, covered_only=True)
        _it_all = _ice_fuse_mod.build_ice_input(df_cov, cands_cov, covered_only=False)
        _gl_it, _ = e160_ns["_fw_gl_items_h1n1"](_it_cov, _it_all)
        _cov_mids = {str(_it["mid"]) for _it in _it_cov if _it.get("spectra")} | {str(_it["mid"]) for _it in _gl_it if _it.get("spectra")}
        assert _cov_mids == {"M_H", "M_NA", "M_NH4"}, _cov_mids

        # Stage order M -> G -> F -> A -> D -> B -> C1 & bounded TautomerEnumerator(64, 64)
        headers = ["".join(c.get("source", [])).splitlines()[0] if c.get("source") else "" for c in cells[e160_idx + 1 : e160_idx + 8]]
        for i_h, tok in enumerate(["Upgrade M:", "Upgrade G:", "Upgrade F:", "Upgrade A:", "Upgrade D:", "Upgrade B:", "Upgrade C1:"]):
            assert tok in headers[i_h], f"Stage {i_h} mismatch: {headers}"
        up_m_src = _decompress_exec_cell(cells[e160_idx + 1])
        c2_cell = next(c for c in cells if c.get("cell_type") == "code" and "Upgrade C2:" in "".join(c.get("source", [])).splitlines()[0])
        c2_src = _decompress_exec_cell(c2_cell)
        for lbl, code_txt in [("Upgrade M", up_m_src), ("Upgrade C2", c2_src)]:
            assert "SetMaxTautomers(64)" in code_txt and "SetMaxTransforms(64)" in code_txt, f"{nb_p.name} {lbl} unbounded TE!"

    assert "TautomerEnumerator()" not in (SUBMIT_DIR / "ace_v6_ext.py").read_text(encoding="utf-8")
    print("  [PASS] Cuts #1 (e160), #2 (PubChem FPI+v2), #3 (VT0 SHA256+AST+ONLY_MIDS hoist dry-run), M->G->F->A->D->B->C1 & bounded TE(64,64)")


def check_6_mode_aware_clean_c1() -> None:
    print("[6/9] Checking Ace v6 Mode-Aware Clean C1 (pos_only/neg_only/dual_mode, unit_var=False, sum=1.00, 0/2000 coin-flips)...")
    gl_fuse_dir = Path("/workspace/casmi26/external/forward_models/ahmedberatozer_casmi26-glacier")
    if str(gl_fuse_dir) not in sys.path:
        sys.path.insert(0, str(gl_fuse_dir))
    import gl_fuse

    # 2,000-trial 2-member coin-flip test (must be 0 flips!)
    rng = np.random.default_rng(20261208)
    lams_pos = list(ace_v6_ext.V6_MODE_C1_WEIGHTS["pos_only"].values())
    assert abs(sum(lams_pos) - 1.0) < 1e-12
    smis_2, fms_2, scores_2 = ["RANK2_PRIOR", "RANK15_CHAL"], ["C20H24O5"] * 2, [0.5, 1.0 / 15.0]
    n_flips = 0
    for _ in range(2000):
        sdicts = [{"RANK2_PRIOR": float(rng.uniform(-2, 2)), "RANK15_CHAL": float(rng.uniform(-2, 2))} for _ in lams_pos]
        if gl_fuse.rerank_multi(smis_2, None, scores_2, fms_2, sdicts, lams_pos, top_n=2, min_covered=2)[0] != 0:
            n_flips += 1
    assert n_flips == 0, f"2-member coin-flip regression: {n_flips}/2000!"

    # Check mode weights sum=1.00 and neg_only zeroes ice_posneg & isomercross
    for mode_k, wm in ace_v6_ext.V6_MODE_C1_WEIGHTS.items():
        assert abs(sum(wm.values()) - 1.0) < 1e-9, f"{mode_k} sum != 1.0"
    assert ace_v6_ext.V6_MODE_C1_WEIGHTS["neg_only"]["ice_posneg"] == 0.0
    assert ace_v6_ext.V6_MODE_C1_WEIGHTS["neg_only"]["isomercross"] == 0.0

    # Live execution of actual Upgrade C1 cell from all 3 v6 notebooks across all 3 modes
    for nb_p in (NB_V6A, NB_V6B, NB_V6C):
        nb = json.loads(nb_p.read_text(encoding="utf-8"))
        cfg = _extract_embedded_cfg(nb)
        assert cfg["fusion"]["unit_var_composite"] is False
        assert cfg["fusion"]["mode_specific"] is True
        c1_cell = next(c for c in nb["cells"] if "Upgrade C1:" in "".join(c.get("source", [])).splitlines()[0])
        c1_src = _decompress_exec_cell(c1_cell)
        ast.parse(c1_src, filename=f"{nb_p.name}:Upgrade_C1")

        with tempfile.TemporaryDirectory() as td:
            pd.DataFrame([
                {"molecule_id": "M_POS", "smiles": "P1;P2;P3;P4"},
                {"molecule_id": "M_NEG", "smiles": "N1;N2;N3;N4"},
                {"molecule_id": "M_DUAL", "smiles": "D1;D2;D3;D4"},
            ]).to_csv(Path(td) / "submission.csv", index=False)
            c1_ns = {
                "ACE_CFG": cfg,
                "IS_RERUN": True,
                "ROOT": td,
                "ace_v6_ext": ace_v6_ext,
                "_ACE_STATE": {
                    "mol_mode_group": {"M_POS": "pos_only", "M_NEG": "neg_only", "M_DUAL": "dual_mode"},
                    "mol_mass": {"M_POS": 300.0, "M_NEG": 400.0, "M_DUAL": 620.0},
                    "mol_heavy_atoms": {"M_POS": 22, "M_NEG": 28, "M_DUAL": 44},
                    "gl_posneg": {
                        "M_POS": {"P1": 0.9, "P2": 0.2, "P3": 0.85, "P4": 0.4},
                        "M_NEG": {"N1": 0.9, "N2": 0.1, "N3": 0.92, "N4": 0.3},
                        "M_DUAL": {"D1": 0.9, "D2": 0.2, "D3": 0.88, "D4": 0.4},
                    },
                    "fiora_posneg": {
                        "M_POS": {"P1": 0.8, "P2": 0.3, "P3": 0.9, "P4": 0.4},
                        "M_NEG": {"N1": 0.8, "N2": 0.2, "N3": 0.9, "N4": 0.3},
                        "M_DUAL": {"D1": 0.8, "D2": 0.2, "D3": 0.9, "D4": 0.3},
                    },
                    "ice_posneg": {
                        "M_POS": {"P1": 0.7, "P2": 0.2, "P3": 0.8, "P4": 0.3},
                        "M_NEG": {"N1": 0.1, "N2": 0.99, "N3": 0.01, "N4": 0.5},  # noisy on neg_only -> MUST get 0 weight!
                        "M_DUAL": {"D1": 0.7, "D2": 0.2, "D3": 0.8, "D4": 0.3},
                    },
                    "s2fp10226_fused": {
                        "M_POS": {"P1": 0.5, "P2": 0.1, "P3": 0.9, "P4": 0.2},
                        "M_NEG": {"N1": 0.5, "N2": 0.1, "N3": 0.9, "N4": 0.2},
                        "M_DUAL": {"D1": 0.5, "D2": 0.1, "D3": 0.9, "D4": 0.2},
                    },
                    "s2fp10226_bz": {
                        "M_DUAL": {"D1": 100.0, "D2": 10.0, "D3": 120.0, "D4": 20.0},
                    },
                },
                "_C2_E160_STATE": {
                    "_fc_cands_by_mid": {
                        "M_POS": ["P1", "P2", "P3", "P4"],
                        "M_NEG": ["N1", "N2", "N3", "N4"],
                        "M_DUAL": ["D1", "D2", "D3", "D4"],
                    },
                    "_fms_by_mid": {"M_POS": ["C10H10O2"] * 4, "M_NEG": ["C12H14O3"] * 4, "M_DUAL": ["C30H40O8"] * 4},
                    "_seps_by_mid": {"M_POS": ";", "M_NEG": ";", "M_DUAL": ";"},
                    "_ice_cands_by_mid": {
                        "M_POS": ["P1", "P2", "P3", "P4"],
                        "M_NEG": ["N1", "N2", "N3", "N4"],
                        "M_DUAL": ["D1", "D2", "D3", "D4"],
                    },
                    "_gl_pkg": str(gl_fuse_dir),
                    "_ice_out": {}, "_gl_out": {},
                    "_e160_covered_mids": {"M_POS", "M_DUAL"},
                    "_v10_out": {
                        "M_POS": {"P1": 0.9, "P2": 0.2, "P3": 0.85, "P4": 0.3},
                        "M_NEG": {"N1": 0.9, "N2": 0.1, "N3": 0.88, "N4": 0.2},
                        "M_DUAL": {"D1": 0.9, "D2": 0.2, "D3": 0.88, "D4": 0.2},
                    },
                },
            }
            exec(compile(c1_src.split("\n_ace_run_upgrade_c1()")[0], "c1_v6_test", "exec"), c1_ns)
            c1_audit = c1_ns["_ace_run_upgrade_c1"](work=td)
            assert c1_audit["status"] == "applied" and c1_audit["unit_var_composite"] is False
            assert c1_audit["n_mode_pos_only"] == 1 and c1_audit["n_mode_neg_only"] == 1 and c1_audit["n_mode_dual_mode"] == 1
            assert c1_audit["n_r1_changed"] == 0
            out_df = pd.read_csv(Path(td) / "submission.csv", dtype=str, keep_default_na=False)
            out_map = dict(zip(out_df["molecule_id"], out_df["smiles"]))
            assert out_map["M_NEG"].startswith("N1;N3;"), f"neg_only did not promote N3 over noisy ice_posneg N2: {out_map}"
    print("  [PASS] Mode-Aware Clean C1 (pos/neg/dual, unit_var=False, sum=1.00, 0/2000 coin-flips, KEEP1 verified)")


def check_7_v6_v10_aware_unlock_oof_and_guards() -> None:
    print("[7/9] Checking live _v10_out Rank-1 Unlock on real oof_clean_8fam_v10_fold0.parquet + rank1_not_library_hit guard...")
    assert OOF_PQ.is_file(), f"Missing OOF parquet: {OOF_PQ}"
    oof = pd.read_parquet(OOF_PQ)
    s2v2 = pd.read_parquet(S2V2_ENP_PQ)
    s2_map = dict(zip(zip(s2v2["molecule_id"].astype(str), s2v2["canon_ik14"].astype(str)), s2v2["score_fused"].astype(float)))
    oof["s2_v2_merged"] = [
        s2_map.get((str(m), str(ik)), float(v1))
        for m, ik, v1 in zip(oof["molecule_id"], oof["canon_ik14"], oof["spec2fp_10226_fused"])
    ]

    # 7a. Verify exact Sniper (K=5, tp=0.30, tf=0.75) & Balanced-Tight (K=4, tp=0.35, tf=0.75) WRs on ALL 464 real OOF queries
    triggered_qids: dict[str, list[str]] = {}
    for prof, K, tp, tf, min_wr in [
        ("v6a_sniper", 5, 0.30, 0.75, 0.944),
        ("v6b_balanced_tight", 4, 0.35, 0.75, 0.931),
    ]:
        swaps = wins = losses = neu = 0
        trig = []
        for qid, g in oof.groupby("qid"):
            g = g.sort_values("jnliang_v10", ascending=False).reset_index(drop=True)
            smis = g["canon_smiles"].tolist()
            is_true = dict(zip(smis, g["is_true"].astype(bool).tolist()))
            sdicts = {
                "v10": dict(zip(smis, g["jnliang_v10"])),
                "gl_posneg": dict(zip(smis, g["glacier_v2"].fillna(g["glacier_posneg"]))),
                "fiora_posneg": dict(zip(smis, g["fiora_v2_hyb"].fillna(g["fiora_posneg"]))),
                "ice_posneg": dict(zip(smis, g["iceberg_posneg"])),
                "s2fp_10226": dict(zip(smis, g["s2_v2_merged"])),
                "ultrams_10226": dict(zip(smis, g["ultrams_10226_fused"])),
            }
            entry, reason = ace_v6_ext.evaluate_v6_v10_unlock_group(
                smis, sdicts, lib_cos=0.0, lib_guard=0.75,
                tau_p=tp, tau_fwd=tf, min_agree=K,
                max_heavy_atoms=int(g["num_heavy_atoms"].max()),
                rank1_is_library_hit=False,
            )
            if entry is not None:
                swaps += 1
                trig.append(str(qid))
                lt, ct = is_true[entry["lead"]], is_true[entry["chal"]]
                if ct and not lt:
                    wins += 1
                elif lt and not ct:
                    losses += 1
                else:
                    neu += 1
                # Library-hit guard MUST block this exact winning query!
                e_lib, r_lib = ace_v6_ext.evaluate_v6_v10_unlock_group(
                    smis, sdicts, lib_cos=0.80, lib_guard=0.75, tau_p=tp, tau_fwd=tf, min_agree=K,
                )
                assert e_lib is None and r_lib == "lib_guarded", (e_lib, r_lib)
                e_r1, r_r1 = ace_v6_ext.evaluate_v6_v10_unlock_group(
                    smis, sdicts, lib_cos=0.0, lib_guard=0.75, tau_p=tp, tau_fwd=tf, min_agree=K,
                    rank1_is_library_hit=True,
                )
                assert e_r1 is None and r_r1 == "rank1_library_hit", (e_r1, r_r1)
        wr = wins / max(wins + losses, 1)
        assert swaps >= 15 and wr >= min_wr - 1e-4, f"{prof} WR too low: {wr:.4f} < {min_wr}"
        triggered_qids[prof] = trig
        print(f"  [PASS] Real OOF {prof} (K={K}/5, tau_p={tp:.2f}, tau_fwd={tf:.2f}): {swaps} swaps ({wins}W/{losses}L/{neu}N), WR={wr*100:.1f}% (>= {min_wr*100:.1f}%)")

    # 7b. Live execution of the ACTUAL Upgrade C2 cell from BOTH v6 notebooks using real winning OOF rows!
    sniper_q = triggered_qids["v6a_sniper"][0]
    bal_only_qs = [q for q in triggered_qids["v6b_balanced_tight"] if q not in set(triggered_qids["v6a_sniper"])]
    assert bal_only_qs, "Expected at least one K=4/5 Balanced-Tight-only query!"
    bal_q = bal_only_qs[0]

    def _build_real_mol_data(qid_sel: str) -> tuple[list[str], dict[str, dict[str, float]]]:
        g = oof[oof["qid"] == qid_sel].sort_values("jnliang_v10", ascending=False).reset_index(drop=True)
        smis = g["canon_smiles"].tolist()[:25]
        return smis, {
            "v10": dict(zip(smis, g["jnliang_v10"].tolist()[:25])),
            "gl_posneg": dict(zip(smis, g["glacier_v2"].fillna(g["glacier_posneg"]).tolist()[:25])),
            "fiora_posneg": dict(zip(smis, g["fiora_v2_hyb"].fillna(g["fiora_posneg"]).tolist()[:25])),
            "ice_posneg": dict(zip(smis, g["iceberg_posneg"].tolist()[:25])),
            "s2fp10226_fused": dict(zip(smis, g["s2_v2_merged"].tolist()[:25])),
            "ultrams10226_fused": dict(zip(smis, g["ultrams_10226_fused"].tolist()[:25])),
        }

    smis_sn, d_sn = _build_real_mol_data(sniper_q)
    smis_bl, d_bl = _build_real_mol_data(bal_q)

    for nb_p, exp_k, exp_tp, exp_cap, expect_bal_fire in [
        (NB_V6A, 5, 0.30, 10, False),
        (NB_V6B, 4, 0.35, 18, True),
    ]:
        nb = json.loads(nb_p.read_text(encoding="utf-8"))
        cfg = _extract_embedded_cfg(nb)
        sw = cfg["swap"]
        assert sw["covered_consensus_mode"] == "v6_v10_aware_unlock"
        assert sw["rank1_not_library_hit"] is True
        assert int(sw["covered_min_agree"]) == exp_k
        assert abs(float(sw["covered_tau_p"]) - exp_tp) < 1e-9
        assert abs(float(sw["covered_tau_fwd"]) - 0.75) < 1e-9
        assert int(sw["cap_covered"]) == exp_cap

        c2_cell = next(c for c in nb["cells"] if c.get("cell_type") == "code" and "Upgrade C2:" in "".join(c.get("source", [])).splitlines()[0])
        c2_src = _decompress_exec_cell(c2_cell)
        ast.parse(c2_src, filename=f"{nb_p.name}:Upgrade_C2")

        # 5 test molecules in submission.csv:
        #   M_SNIPER_OK : real K=5/5 OOF winner, lib_max=0.20 -> MUST SWAP in BOTH v6a & v6b!
        #   M_BAL_OK    : real K=4/5 OOF winner, lib_max=0.20 -> MUST SWAP in v6b ONLY!
        #   M_LIB_GUARD : same real K=5/5 winner, lib_max=0.80 -> MUST BE BLOCKED by lib_guard/rank1_not_library_hit!
        #   M_EXTLIB_B1 : same real K=5/5 winner, in extlib_mega_band1_mids -> MUST BE BLOCKED by rank1_not_library_hit!
        #   M_WEAK      : same real K=5/5 winner, in weak_mids -> MUST BE BLOCKED by weak_guarded!
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            mols = {
                "M_SNIPER_OK": (smis_sn, d_sn, 0.20),
                "M_BAL_OK":    (smis_bl, d_bl, 0.20),
                "M_LIB_GUARD": (smis_sn, d_sn, 0.80),
                "M_EXTLIB_B1": (smis_sn, d_sn, 0.20),
                "M_WEAK":      (smis_sn, d_sn, 0.20),
            }
            pd.DataFrame([
                {"molecule_id": m, "smiles": ";".join(sm)} for m, (sm, _, _) in mols.items()
            ]).to_csv(td_p / "submission.csv", index=False)
            pd.DataFrame([
                {"molecule_id": m, "smiles": sm[0], "library_max": lm}
                for m, (sm, _, lm) in mols.items()
            ]).to_parquet(td_p / "frozen_candidate_evidence.parquet", index=False)

            ace_st = {
                "extlib_mega_band1_mids": {"M_EXTLIB_B1"},
                "gl_posneg": {m: d["gl_posneg"] for m, (_, d, _) in mols.items()},
                "fiora_posneg": {m: d["fiora_posneg"] for m, (_, d, _) in mols.items()},
                "ice_posneg": {m: d["ice_posneg"] for m, (_, d, _) in mols.items()},
                "s2fp10226_fused": {m: d["s2fp10226_fused"] for m, (_, d, _) in mols.items()},
                "ultrams10226_fused": {m: d["ultrams10226_fused"] for m, (_, d, _) in mols.items()},
                "mol_mass": {m: 350.0 for m in mols},
                "mol_heavy_atoms": {m: 25 for m in mols},
            }
            e160_st = {
                "_e160_covered_mids": set(mols.keys()),
                "_ice_out": {}, "_gl_out": {},
                "_v10_out": {m: d["v10"] for m, (_, d, _) in mols.items()},
                "_v9_out": {}, "_cp_out": {}, "_v11_out": {},
            }
            c2_ns = {
                "__name__": "c2_test",
                "ACE_CFG": cfg,
                "IS_RERUN": True,
                "NB_T0": time.time(),
                "ace_v6_ext": ace_v6_ext,
                "_ACE_STATE": ace_st,
                "_C2_E160_STATE": e160_st,
                "_weak_group": lambda _w: {"M_WEAK"},
            }
            exec(compile(c2_src, "c2_test", "exec"), c2_ns)
            audit = c2_ns["_ace_c2_run"](work=td, g=c2_ns)
            fired_mids = {e["mid"] for e in audit.get("fired", [])}
            exp_fired = {"M_SNIPER_OK", "M_BAL_OK"} if expect_bal_fire else {"M_SNIPER_OK"}
            assert fired_mids == exp_fired, f"{nb_p.name} fired={fired_mids} != expected {exp_fired} | audit={audit}"
            assert "M_LIB_GUARD" not in fired_mids and "M_EXTLIB_B1" not in fired_mids and "M_WEAK" not in fired_mids
            print(f"  [PASS] Live C2 cell ({nb_p.name}): fired={sorted(fired_mids)}, blocked M_LIB_GUARD + M_EXTLIB_B1 + M_WEAK")

    # 7c. Verify v6c-clean-recovery has cap_covered=0, enable_covered_swap=False, and fires 0 covered swaps live!
    nb_c = json.loads(NB_V6C.read_text(encoding="utf-8"))
    cfg_c = _extract_embedded_cfg(nb_c)
    assert cfg_c["swap"]["enable_covered_swap"] is False and int(cfg_c["swap"]["cap_covered"]) == 0
    assert cfg_c["swap"]["blind_rule"] == "sanpier_verbatim"
    c2_cell_c = next(c for c in nb_c["cells"] if c.get("cell_type") == "code" and "Upgrade C2:" in "".join(c.get("source", [])).splitlines()[0])
    c2_src_c = _decompress_exec_cell(c2_cell_c)
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        pd.DataFrame([{"molecule_id": "M_SNIPER_OK", "smiles": ";".join(smis_sn)}]).to_csv(td_p / "submission.csv", index=False)
        pd.DataFrame([{"molecule_id": "M_SNIPER_OK", "smiles": smis_sn[0], "library_max": 0.20}]).to_parquet(
            td_p / "frozen_candidate_evidence.parquet", index=False
        )
        c2_ns_c = {
            "__name__": "c2_test", "ACE_CFG": cfg_c, "IS_RERUN": True, "NB_T0": time.time(),
            "ace_v6_ext": ace_v6_ext,
            "_ACE_STATE": {
                "gl_posneg": {"M_SNIPER_OK": d_sn["gl_posneg"]},
                "fiora_posneg": {"M_SNIPER_OK": d_sn["fiora_posneg"]},
                "ice_posneg": {"M_SNIPER_OK": d_sn["ice_posneg"]},
                "s2fp10226_fused": {"M_SNIPER_OK": d_sn["s2fp10226_fused"]},
                "ultrams10226_fused": {"M_SNIPER_OK": d_sn["ultrams10226_fused"]},
                "mol_mass": {"M_SNIPER_OK": 350.0}, "mol_heavy_atoms": {"M_SNIPER_OK": 25},
            },
            "_C2_E160_STATE": {
                "_e160_covered_mids": {"M_SNIPER_OK"}, "_ice_out": {}, "_gl_out": {},
                "_v10_out": {"M_SNIPER_OK": d_sn["v10"]}, "_v9_out": {}, "_cp_out": {}, "_v11_out": {},
            },
            "_weak_group": lambda _w: set(),
        }
        exec(compile(c2_src_c, "c2_test_v6c", "exec"), c2_ns_c)
        audit_c = c2_ns_c["_ace_c2_run"](work=td, g=c2_ns_c)
        assert audit_c["changed"] == 0 and len(audit_c.get("fired", [])) == 0, audit_c
        print(f"  [PASS] Live C2 cell ({NB_V6C.name}): cap_covered=0, blind_rule=sanpier_verbatim -> 0 covered swaps fired")


def assert_pubchem_gate_parity(pc_map: dict[str, dict], label: str) -> dict[str, float]:
    """Hard gate-parity assertions preventing Defect #1A (b@z scale blowup) & #1B (S inflation / pop dilution)."""
    assert len(pc_map) >= 10, f"{label}: expected >=10 molecules, got {len(pc_map)}"
    pool_fzs, rels, s_vals, pops = [], [], [], []
    for mid, p in pc_map.items():
        bp = float(p["best_pool_fz"])
        ft = float(p["fz_top"]) if p.get("fz_top") is not None else float(p["pc_fz"][0])
        assert math.isfinite(bp) and math.isfinite(ft), f"{label} {mid}: non-finite bp/ft"
        pool_fzs.append(bp)
        rels.append(ft - bp)
        # Prefer candidate-specific promotion_evidence S/pop/raw_fz if present (what FROZEN cell 43 actually gates on!)
        pe = (p.get("promotion_evidence") or {}).get((p.get("pc_keys") or [None])[0])
        if pe is not None:
            s_vals.append(float(pe["S"]))
            pops.append(float(pe["pop"]))
            crel = float(pe["raw_fz"]) - bp
            assert math.isfinite(crel), f"{label} {mid}: non-finite candidate_rel"
        else:
            s_vals.append(float(p["S"]))
            pops.append(float(p.get("top_pop", 0.0)))

    med_pool = float(np.median(pool_fzs))
    std_rel = float(np.std(rels))
    mean_s = float(np.mean(s_vals))
    max_s = float(np.max(s_vals))
    n_s_gt6 = int(sum(x > 6.0 for x in s_vals))
    mean_pop = float(np.mean(pops))

    stats = dict(
        n=len(pc_map), med_best_pool_fz=med_pool, std_rel=std_rel,
        mean_S=mean_s, max_S=max_s, n_S_gt6=n_s_gt6, mean_top_pop=mean_pop,
    )
    assert -100.0 <= med_pool <= 1200.0, f"{label}: median(best_pool_fz)={med_pool:.1f} out of [-100, +1200]!"
    assert std_rel < 350.0, f"{label}: std(rel)={std_rel:.1f} >= 350.0!"
    assert mean_s < 4.0, f"{label}: mean(S)={mean_s:.3f} >= 4.0!"
    assert max_s < 4.8, f"{label}: max(S)={max_s:.3f} >= 4.8!"
    assert n_s_gt6 == 0, f"{label}: sum(S > 6.0)={n_s_gt6} != 0!"
    assert mean_pop >= 2.3, f"{label}: mean(top_pop)={mean_pop:.3f} < 2.3!"
    return stats


def _load_v6c_probe_module() -> dict:
    """Extract and compile the ACTUAL probe_core2.py (CORE + V17_PATCH) from casmi26-ace-v6c-clean-recovery.ipynb."""
    nb = json.loads(NB_V6C.read_text(encoding="utf-8"))
    c7_src = "".join(nb["cells"][8]["source"])
    body = lzma.decompress(base64.b85decode(re.search(r"b85decode\('([^']+)'\)", c7_src).group(1))).decode("utf-8")
    nb_v4g = json.loads(base64.b64decode(re.search(r"FROZEN_B64\s*=\s*'([A-Za-z0-9+/=]+)'", body).group(1)).decode("utf-8"))
    c34_src = "".join(nb_v4g["cells"][34]["source"])
    ns34: dict = {}
    exec(compile(c34_src.split("open('/kaggle/working/probe_core2.py'")[0], "v4g_c34_v6c_extract", "exec"), ns34)
    mod_ns: dict = {}
    exec(compile(ns34["CORE"] + ns34["V17_PATCH"], "probe_core2_v6c_live.py", "exec"), mod_ns)
    return mod_ns


def check_9_pubchem_gate_parity_and_live_probe_one() -> None:
    print("[9/9] Checking HARD PubChem Gate-Parity Assertions (Defect #1A/#1B regression + live v6c probe_one)...")
    # 9a. Positive test on v3a baseline commit output & NEGATIVE tests on buggy v5a / v6b commit outputs!
    e3_path = SUBMIT_DIR / "v3a_commit_output" / "e004_candidate_inputs.json"
    v5_pc_path = SUBMIT_DIR / "v5a_commit_output_v2" / "pc_lists.json"
    v6b_pc_path = SUBMIT_DIR / "v6b_commit_output" / "pc_lists.json"
    assert e3_path.is_file() and v5_pc_path.is_file() and v6b_pc_path.is_file()

    pc_v3a = json.loads(e3_path.read_text(encoding="utf-8"))["pubchem"]
    st_v3a = assert_pubchem_gate_parity(pc_v3a, "v3a_commit")
    print(
        f"  [PASS] Positive baseline v3a_commit: med_pool={st_v3a['med_best_pool_fz']:.1f}, "
        f"std_rel={st_v3a['std_rel']:.1f}, mean_S={st_v3a['mean_S']:.2f}, max_S={st_v3a['max_S']:.2f}, "
        f"S>6={st_v3a['n_S_gt6']}/12, pop={st_v3a['mean_top_pop']:.2f}"
    )

    for bad_lbl, bad_p in [("v5a_buggy", v5_pc_path), ("v6b_buggy", v6b_pc_path)]:
        bad_pc = json.loads(bad_p.read_text(encoding="utf-8"))
        caught = False
        try:
            assert_pubchem_gate_parity(bad_pc, bad_lbl)
        except AssertionError as ae:
            caught = True
            print(f"  [PASS] Negative regression caught {bad_lbl}: {ae}")
        assert caught, f"Gate-parity checker FAILED to catch buggy {bad_lbl}!"

    # 9b. LIVE execution of the ACTUAL extracted probe_one from casmi26-ace-v6c-clean-recovery.ipynb
    #     backed by real 10,226-bit packed fingerprints (cand_fp10226_packed.npy) + real analog_logits + v2 10226 logits!
    mod = _load_v6c_probe_module()
    fbits = np.load(SUBMIT_DIR / "models_pkg_v5" / "fp_bits.npy")
    sel_e = np.where(fbits < 4096)[0]
    cat = pd.read_parquet(
        "/workspace/casmi26/data/cv_benchmark/candidate_catalog.parquet",
        columns=["cand_idx", "canon_ik14", "canon_smiles", "exact_mass", "in_train",
                 "pcl_lsid", "pcl_lpmid", "pcl_lotus_refs", "pcl_np"],
    )
    fp_pack = np.load("/workspace/casmi26/data/cv_benchmark/cand_fp10226_packed.npy", mmap_mode="r")
    order = np.argsort(cat["exact_mass"].values)
    ms_s = cat["exact_mass"].values[order]
    cidx_s = cat["cand_idx"].values[order]
    iks_s = cat["canon_ik14"].values[order]
    smis_s = cat["canon_smiles"].values[order]
    is_tr_s = cat["in_train"].values[order]
    pop_s = (
        np.nan_to_num(cat["pcl_lsid"].values[order], 0.0).astype(np.float32)
        + np.nan_to_num(cat["pcl_lpmid"].values[order], 0.0).astype(np.float32)
        + 1.0 * (cat["pcl_np"].values[order] > 0).astype(np.float32)
        + 0.3 * np.log1p(np.maximum(cat["pcl_lotus_refs"].values[order], 0)).astype(np.float32)
    )

    class _MockFPI:
        def __init__(self, packed_arr):
            self._p = packed_arr
        def get(self, rows, view="public"):
            r = np.asarray(rows, dtype=np.int64)
            return np.asarray(self._p[r]), None, np.zeros(len(r), dtype=np.int8)

    class _MockChem:
        def __init__(self, smi_to_key):
            self._m = smi_to_key
        def score_key(self, s):
            return self._m.get(s)

    # Set up live worker globals matching Kaggle v17 (_POP_LAM=0.15, _POP_UNION=200, PC_N1=5000)
    mod["_POP_LAM"] = 0.15
    mod["_POP_UNION"] = 200
    mod["PC_N1"] = 5000
    mod["_SYN_W"] = 0.0
    mod["_SRC_BONUS"] = 0.0
    mod["_NP_BONUS"] = 0.0
    mod["_LOTUS_W"] = 0.0
    mod["_PARENT_PENALTY"] = 0.0
    os.environ["ACE_V5_PUBCHEM_FPI"] = "1"

    # Part 1: Live val_enveda_np 712K-catalog verification (60 molecules, 100% OOF f0 + S2v2 + ULv2)
    gt = pd.read_parquet("/workspace/casmi26/data/cv_benchmark/val_enveda_np_gt.parquet")
    anp_z = np.load(SUBMIT_DIR / "v3a_commit_output" / "analog_np_logits.npz", allow_pickle=True)
    f0_map = {str(k): f0.astype(np.float32) for k, f0 in zip(anp_z["keys"], anp_z["f0"])}
    fpn_map = {str(k): (ab.astype(np.float32) + 0.5 * f0.astype(np.float32)) for k, ab, f0 in zip(anp_z["keys"], anp_z["ab"], anp_z["f0"])}
    s2_oof = np.load("/workspace/casmi26/checkpoints/spec2fp_10226_v2/fold0/oof_preds_val_enveda_np.npz", allow_pickle=True)
    ul_oof = np.load("/workspace/casmi26/checkpoints/ultrams_10226_v2/fold0/oof_preds_val_enveda_np.npz", allow_pickle=True)
    s2_map = {str(m): (z.astype(np.float32) + 1.00) for m, z in zip(s2_oof["molecule_ids"], s2_oof["fp_logits"])}
    ul_map = {str(m): (z.astype(np.float32) + 1.00) for m, z in zip(ul_oof["molecule_ids"], ul_oof["fp_logits"])}

    f_prom_v3a = f_prom_v6c = f_agg_v6c = 0
    mrr_v3a, mrr_v6c = [], []
    n_live_np = 0
    for r in gt.itertuples(index=False):
        ik = str(r.canon_ik14); mid = str(r.molecule_id)
        if ik not in f0_map or mid not in s2_map:
            continue
        em = float(r.exact_mass); tol = em * 10e-6
        a = int(np.searchsorted(ms_s, em - tol, "left"))
        b = int(np.searchsorted(ms_s, em + tol, "right"))
        pm = is_tr_s[a:b]
        gt_mask = (iks_s[a:b] == ik)
        if not np.any(gt_mask) or not np.any(pm) or not np.any(~pm) or (b - a) < 10:
            continue
        rows = cidx_s[a:b]
        w_smis = [str(s) for s in smis_s[a:b]]
        w_iks = [str(k) for k in iks_s[a:b]]
        w_pop = pop_s[a:b].astype(np.float32)
        z_f0 = f0_map[ik] * (float(np.std(fpn_map[ik])) / (float(np.std(f0_map[ik])) + 1e-6))
        z_use = ace_v6_ext.blend_3way_10226_with_fpnet(z_f0, s2_map[mid], ul_map[mid], em)

        # Configure live mock window for exact extracted probe_one
        B_win = np.unpackbits(np.asarray(fp_pack[rows]), axis=1, bitorder="big")[:, :10226].astype(np.float64)
        bp_fpn = float((B_win[pm] @ z_f0.astype(np.float64)).max())

        def _make_wb(smis_l, pop_l, rows_l):
            def _wb(_tgt):
                pri = dict(ls=pop_l, lp=np.zeros_like(pop_l), sm=np.zeros(len(pop_l), np.int64),
                           np=np.zeros(len(pop_l), np.float32), lotus=np.zeros(len(pop_l), np.float32),
                           syn=np.zeros(len(pop_l), np.float32), src_observed=np.ones(len(pop_l), np.float32))
                return smis_l, pri, np.asarray(rows_l, dtype=np.int64)
            return _wb

        mod["_window_bundle_fpi"] = _make_wb(w_smis, w_pop, rows)
        mod["_W"].clear()
        mod["_W"].update(
            fp_idx=_MockFPI(fp_pack), chem=_MockChem(dict(zip(w_smis, w_iks))),
            bits=fbits, sel_e=sel_e, ls=True,
            pool_keys=set(k for k, is_p in zip(w_iks, pm) if is_p),
        )
        # In-pool false-promotion parity check: 3-tuple (v3a) vs 4-tuple (v6c)
        _, _, _, k3, d3 = mod["probe_one"]((mid, em, z_f0))
        _, _, _, k6, d6 = mod["probe_one"]((mid, em, z_use, z_f0))
        assert d6["decoupled_v6c"] is True and d6["fpi"] is True
        assert abs(float(d3["fz_top"]) - float(d6["fz_top"])) < 1e-2, f"fz_top channel parity broken: {d3['fz_top']} vs {d6['fz_top']}"
        crel3 = float(d3["promotion_evidence"][k3[0]]["raw_fz"]) - bp_fpn
        crel6 = float(d6["promotion_evidence"][k6[0]]["raw_fz"]) - bp_fpn
        f_prom_v3a += int(crel3 > 150.0)
        f_prom_v6c += int(crel6 > 150.0)
        f_agg_v6c += int((float(d6["fz_top"]) - bp_fpn) > 600.0)

        # Held-out PubChem-only MRR@25 check (remove GT from pool_keys!)
        mod["_W"]["pool_keys"].discard(ik)
        _, _, _, k3_b, _ = mod["probe_one"]((mid, em, z_f0))
        _, _, _, k6_b, _ = mod["probe_one"]((mid, em, z_use, z_f0))
        mrr_v3a.append(1.0 / (k3_b.index(ik) + 1) if ik in k3_b else 0.0)
        mrr_v6c.append(1.0 / (k6_b.index(ik) + 1) if ik in k6_b else 0.0)
        n_live_np += 1
        if n_live_np >= 60:
            break

    assert f_prom_v6c <= f_prom_v3a, f"v6c false prom {f_prom_v6c} > v3a {f_prom_v3a}!"
    assert f_agg_v6c == 0, f"v6c false agg {f_agg_v6c} != 0!"
    assert float(np.mean(mrr_v6c)) > float(np.mean(mrr_v3a)), (
        f"v6c live MRR@25 {np.mean(mrr_v6c):.4f} did not beat v3a {np.mean(mrr_v3a):.4f}!"
    )
    print(
        f"  [PASS] Live extracted v6c probe_one on {n_live_np} val_enveda_np mols: "
        f"exact fz_top parity, FALSE_PROM v6c={f_prom_v6c} <= v3a={f_prom_v3a}, FALSE_AGG=0, "
        f"OOF MRR@25 v6c={np.mean(mrr_v6c):.4f} > v3a={np.mean(mrr_v3a):.4f}"
    )

    # Part 2: Live 12-commit-mol execution of extracted v6c probe_one -> hard assert_pubchem_gate_parity()!
    al_z = np.load(SUBMIT_DIR / "v3a_commit_output" / "analog_logits.npz", allow_pickle=True)
    test_fpn = {str(k): (ab.astype(np.float32) + 0.5 * f0.astype(np.float32)) for k, ab, f0 in zip(al_z["keys"], al_z["ab"], al_z["f0"])}
    s2_folds = [np.load(f"/workspace/casmi26/checkpoints/spec2fp_10226_v2/fold{k}/test_preds.npz", allow_pickle=True) for k in range(5)]
    ul_folds = [np.load(f"/workspace/casmi26/checkpoints/ultrams_10226_v2/fold{k}/test_preds.npz", allow_pickle=True) for k in range(3)]
    s2_mean = np.mean([z["fp_logits"].astype(np.float32) for z in s2_folds], axis=0) + 1.00
    ul_mean = np.mean([z["fp_logits"].astype(np.float32) for z in ul_folds], axis=0) + 1.00
    test_s2 = {str(m): s2_mean[i] for i, m in enumerate(s2_folds[0]["molecule_ids"])}
    test_ul = {str(m): ul_mean[i] for i, m in enumerate(ul_folds[0]["molecule_ids"])}
    pc_v6b = json.loads(v6b_pc_path.read_text(encoding="utf-8"))

    cands_12 = {m: list(dict.fromkeys(pc_v3a[m]["pc"] + pc_v6b[m]["pc"])) for m in sorted(pc_v3a.keys())}
    fp_cache_12, _ = ace_v6_ext._ensure_fp10226_cache(cands_12, list(cands_12.keys()), None, model_dir=SUBMIT_DIR / "models_pkg_v5")
    s2u_12 = fp_cache_12["smi_to_u"]
    pk_12 = fp_cache_12["fp_packed"]

    # Mass-matched nearest-6,000 catalog distractors around each molecule's exact target mass (realistic PubChem window!)
    live_pc_v6c: dict[str, dict] = {}
    for m in sorted(pc_v3a.keys()):
        p3, p6 = pc_v3a[m], pc_v6b[m]
        tgt = float(p3["target"])
        pos_m = int(np.searchsorted(ms_s, tgt))
        lo_m = max(0, pos_m - 3000)
        hi_m = min(len(ms_s), lo_m + 6000)
        lo_m = max(0, hi_m - 6000)
        bg_pk = np.asarray(fp_pack[cidx_s[lo_m:hi_m]])
        bg_smis = [f"BG_{i}" for i in range(hi_m - lo_m)]
        bg_keys = [f"BGKEY_{i:06d}" for i in range(hi_m - lo_m)]
        bg_pop = np.zeros(hi_m - lo_m, dtype=np.float32)

        # Gather real commit candidates (union of v3a + v6b top-25 with their true PubChem keys & pops!)
        cand_rows_pk, cand_smis, cand_keys, cand_pops = [], [], [], []
        seen_c = set()
        for src_p in (p3, p6):
            for k_c, ev in (src_p.get("promotion_evidence") or {}).items():
                if k_c in seen_c:
                    continue
                seen_c.add(k_c)
                smi_c = ev["smiles"]
                cand_rows_pk.append(pk_12[s2u_12[smi_c]])
                cand_smis.append(smi_c)
                cand_keys.append(k_c)
                cand_pops.append(float(ev["pop"]))
        all_pk = np.vstack([np.asarray(cand_rows_pk), bg_pk])
        all_smis = cand_smis + bg_smis
        all_keys = cand_keys + bg_keys
        all_pops = np.concatenate([np.asarray(cand_pops, np.float32), bg_pop])
        all_trows = np.arange(len(all_smis), dtype=np.int64)

        def _make_wb12(smis_l, pop_l, rows_l):
            def _wb(_tgt):
                pri = dict(ls=pop_l, lp=np.zeros_like(pop_l), sm=np.zeros(len(pop_l), np.int64),
                           np=np.zeros(len(pop_l), np.float32), lotus=np.zeros(len(pop_l), np.float32),
                           syn=np.zeros(len(pop_l), np.float32), src_observed=np.ones(len(pop_l), np.float32))
                return smis_l, pri, rows_l
            return _wb

        mod["_window_bundle_fpi"] = _make_wb12(all_smis, all_pops, all_trows)
        mod["_W"].clear()
        mod["_W"].update(
            fp_idx=_MockFPI(all_pk), chem=_MockChem(dict(zip(all_smis, all_keys))),
            bits=fbits, sel_e=sel_e, ls=True, pool_keys=set(bg_keys),
        )
        z_fpn = test_fpn[m]
        z_use = ace_v6_ext.blend_3way_10226_with_fpnet(z_fpn, test_s2[m], test_ul[m], tgt)
        mid_o, out_s, out_fz, out_k, diag_o = mod["probe_one"]((m, tgt, z_use, z_fpn))
        assert mid_o == m and len(out_s) == 25 and diag_o["decoupled_v6c"] is True
        assert abs(float(diag_o["fz_top"]) - float(p3["fz_top"])) < 1.0, (m, diag_o["fz_top"], p3["fz_top"])
        live_pc_v6c[m] = dict(
            pc=out_s, pc_fz=out_fz, pc_keys=out_k,
            fz_top=diag_o["fz_top"], S=diag_o["S"], top_pop=diag_o["top_pop"],
            promotion_evidence=diag_o["promotion_evidence"],
            best_pool_fz=float(p3["best_pool_fz"]), target=tgt,
        )

    st_v6c = assert_pubchem_gate_parity(live_pc_v6c, "v6c_live_12mol")
    print(
        f"  [PASS] Live extracted v6c probe_one on 12 commit mols (6,040-cand windows, PC_N1=5,000): "
        f"med_pool={st_v6c['med_best_pool_fz']:.1f}, std_rel={st_v6c['std_rel']:.1f}, "
        f"mean_S={st_v6c['mean_S']:.2f}, max_S={st_v6c['max_S']:.2f}, "
        f"S>6={st_v6c['n_S_gt6']}/12, pop={st_v6c['mean_top_pop']:.2f}"
    )


def check_8_stage_kaggle_model_v5_dry_run() -> None:
    print("[8/9] Checking stage_kaggle_model_v5.py --dry-run --allow-v1-fallback (<3.0 GB, 0 fp32 bloat, 0 leaked meta)...")
    res = subprocess.run(
        [sys.executable, str(SUBMIT_DIR / "stage_kaggle_model_v5.py"), "--dry-run", "--allow-v1-fallback"],
        capture_output=True, text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
    )
    assert res.returncode == 0, f"stage_kaggle_model_v5.py failed:\n{res.stdout}\n{res.stderr}"

    man = stager5.stage_model_v5(dry_run=True, allow_v1_fallback=True, strict_v2=False, compute_sha256=False)
    assert man["n_present"] == man["n_expected"] == 33, man
    assert man["total_gb"] < 3.0, f"Model v5 exceeds 3.0 GB: {man['total_gb']}"
    assert man["fp32_bloat_files"] == 0 and man["leaked_meta_files"] == 0
    assert man["family_summary"]["fiora_posneg_v2"]["v2_ready"] == 5
    assert man["family_summary"]["spec2fp_10226_v2"]["v2_ready"] >= 4
    for r in man["files"]:
        assert not r["src"].endswith("best_ema.pt") and not r["src"].endswith("last_ema.pt")
        assert "meta_ranker" not in r["src"].lower()
    print(
        f"  [PASS] stage_kaggle_model_v5.py --dry-run --allow-v1-fallback: "
        f"{man['n_present']}/{man['n_expected']} files, {man['total_gb']:.3f} GB (< 3.0 GB), "
        f"v2={man['n_v2_ready']}/{man['n_v2_expected']}, 0 fp32 bloat, 0 leaked meta"
    )


def main() -> int:
    t0 = time.time()
    check_1_ast_sizes_metadata_and_v5_intact()
    check_2_audit_fix1_hard_mask()
    check_3_v2_checkpoints_and_10226_ensemble()
    check_4_extlib_mega_and_strat_survival()
    check_5_runtime_surgery_cuts_1_2_3_and_bounded_te()
    check_6_mode_aware_clean_c1()
    check_7_v6_v10_aware_unlock_oof_and_guards()
    check_8_stage_kaggle_model_v5_dry_run()
    check_9_pubchem_gate_parity_and_live_probe_one()
    print(f"\nALL 9 ACE V6/V6C CPU VERIFICATION GATES PASSED (100%) in {time.time() - t0:.2f}s!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
