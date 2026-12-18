#!/usr/bin/env python3
"""Build & Stage Team Ace v16 Gold (`casmi26-ace-v16-gold`) + Self-Contained Assets (`casmi26-ace-v16-assets`).

Built strictly on top of our proven `0.532` LB baseline (`submit/build/casmi26-ace-v12b`, untouched `v4g`/`e160`/`STRAT`,
untouched 25-model C1/C2/D3 execution through Cell 53), adding Cell 54 (`v16-gold-engine`) with:
  1. Hardened Cell 7 `_ace_resolve_model_dir_v12` (`ace_infer.py` check) + zero forbidden filenames in `casmi26-ace-v16-assets`.
  2. Self-contained private dataset `nischaydnk/casmi26-ace-v16-assets` (~328 MB) bundling:
     - All 5 folds of `Ace-FragCross-GNN v2` (`ace_v15_fragcross_v2_fold{0..4}_fp16.pt`, zero train/heldout ik14 overlap)
     - `GenFwdDAG-V12` (`v12_ep18_best.pt`, `v12b_ep14_best.pt`, `v12c_ep24_final.pt`) + `NeuralRRKM-V1` (`rrkm_v1_ep20_best.pt`)
     - `Stereo-Free NPX` (`physbreak_v1_bundle.pt` + feature extractors)
     - `ace_v16_ext.py`, `ace_guarded.py`, `ace_v14_pubchem_scanner.py`
  3. Four orthogonal post-v12b stages (atomic write, full fail-closed `try/except`, commit dry-run verification):
     - Stage 1: Guarded PubChem 106M Distinct-`ik14` Multi-Family Bridge (`super_graph_bridge` using 5-fold FC2 + GenFwdDAG-V12 + RRKM + NPX biological veto).
     - Stage 2: MassSpecGym-Safe 6-Family Clean Rank-1 Adjudicator + Narrow `NPX` Synthetic-Decoy Override (`library_max < 0.825`).
     - Stage 3: Same-Formula Ranks 2..15 Intra-Family Physics Refinement (`KEEP1=True`, `library_max < 0.80`).
     - Stage 4: Metric-Exact Tautomer `ik14` Deduplication + Lossless Empty-Slot Backfill (`<25 -> 25`) + `MASS-TOP8` (`KEEP1=True`).
"""
from __future__ import annotations

import ast
import base64
import json
import lzma
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASE_V12B = HERE / "build/casmi26-ace-v12b"
ASSETS_DIR = HERE / "build/casmi26-ace-v16-assets"
OUT_NB_DIR = HERE / "build/casmi26-ace-v16-gold"

FORBIDDEN_FILENAMES = {
    "manifest_v8.json",
    "manifest_v7.json",
    "ace_fragcross_ext.py",
    "ace_v12_swap_clf_universal.json",
    "ace_infer.py",
}


def stage_v16_assets(owner: str = "nischaydnk") -> str:
    if ASSETS_DIR.exists():
        shutil.rmtree(ASSETS_DIR)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    (ASSETS_DIR / "fc2_folds").mkdir()
    (ASSETS_DIR / "rayk_v12_rrkm").mkdir()
    (ASSETS_DIR / "physbreak_v2").mkdir()

    # 1. Unique marker file for instant discovery on Kaggle
    (ASSETS_DIR / "v16_manifest_anchor.txt").write_text("casmi26-ace-v16-assets\n", encoding="utf-8")

    # 2. Rename `ace_fragcross_ext.py` -> `_fc1_base_helpers.py` so Cell 7 NEVER confuses this dataset with `casmi26-ace-models`!
    shutil.copy2(HERE / "ace_fragcross_ext.py", ASSETS_DIR / "_fc1_base_helpers.py")
    fc2_src = (ROOT / "research_v15/ace_fragcross_v2_ext.py").read_text(encoding="utf-8")
    fc2_src = fc2_src.replace('sys.path.insert(0, "/workspace/casmi26/submit")', "")
    fc2_src = fc2_src.replace("from ace_fragcross_ext import (", "from _fc1_base_helpers import (")
    ast.parse(fc2_src, filename="ace_fragcross_v2_ext.py")
    (ASSETS_DIR / "ace_fragcross_v2_ext.py").write_text(fc2_src, encoding="utf-8")

    # 3. Copy all 5 folds of Ace-FragCross-GNN v2
    for fold in range(5):
        pt = ROOT / f"checkpoints/ace_v15_fragcross_v2/fold{fold}/ace_v15_fragcross_v2_fold{fold}_fp16.pt"
        assert pt.is_file(), f"Missing FC2 fold checkpoint: {pt}"
        shutil.copy2(pt, ASSETS_DIR / "fc2_folds" / pt.name)

    # 4. Copy GenFwdDAG-V12 + NeuralRRKM-V1 + kit helpers
    rayk_src = ROOT / "intel/dec13_hunt/rayk_v12_rrkm"
    for fn in (
        "comb_frag_gnn_kit.py",
        "comb_frag_tree.py",
        "ms_gen_fwd_dag_v12.py",
        "ms_neural_rrkm_v1.py",
        "rrkm_v1_ep20_best.pt",
        "v12_ep18_best.pt",
        "v12b_ep14_best.pt",
        "v12c_ep24_final.pt",
    ):
        shutil.copy2(rayk_src / fn, ASSETS_DIR / "rayk_v12_rrkm" / fn)
    shutil.copy2(
        ROOT / "external/kaggle_assets/jnliang_casmi26-scorer-v10-fwdfrag/v10_fwdfrag_kit.py",
        ASSETS_DIR / "rayk_v12_rrkm/v10_fwdfrag_kit.py",
    )
    shutil.copy2(
        ROOT / "external/kaggle_assets/jnliang_casmi26-scorer-v10-fwdfrag/v6_phys_kit.py",
        ASSETS_DIR / "rayk_v12_rrkm/v6_phys_kit.py",
    )

    # 5. Copy Stereo-Free NPX + PhysBreak bundle
    pb_src = ROOT / "intel/dec13_hunt/physbreak_v2"
    for fn in (
        "npx_features_and_train.py",
        "physbreak_features.py",
        "physbreak_model.py",
        "physbreak_v1_bundle.pt",
        "smarts_biotransform.py",
        "train_physbreak.py",
    ):
        shutil.copy2(pb_src / fn, ASSETS_DIR / "physbreak_v2" / fn)

    # 6. Copy Ace v16 engine + guarded bridge + PubChem readonly scanner
    shutil.copy2(HERE / "ace_v16_ext.py", ASSETS_DIR / "ace_v16_ext.py")
    shutil.copy2(HERE / "ace_guarded.py", ASSETS_DIR / "ace_guarded.py")
    shutil.copy2(HERE / "ace_v14_ext.py", ASSETS_DIR / "ace_v14_pubchem_scanner.py")

    # 7. Clean any __pycache__ / dataset-metadata before staging as Kaggle Model
    for pc in list(ASSETS_DIR.rglob("__pycache__")):
        shutil.rmtree(pc, ignore_errors=True)

    # Hard check: ZERO forbidden filenames anywhere in ASSETS_DIR
    all_names = {p.name for p in ASSETS_DIR.rglob("*") if p.is_file()}
    clash = all_names & FORBIDDEN_FILENAMES
    assert not clash, f"Forbidden filename(s) found in {ASSETS_DIR}: {clash}"
    return f"{owner}/casmi26-ace-v16-models/pyTorch/v1/1"


V16_PAYLOAD_CODE = r'''
from __future__ import annotations
import json, math, os, sys, time
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

RDLogger.DisableLog("rdApp.*")


@lru_cache(maxsize=262144)
def _calc_formula(smi: str) -> str:
    if not smi:
        return ""
    try:
        m = Chem.MolFromSmiles(smi)
        return rdMolDescriptors.CalcMolFormula(m) if m is not None else ""
    except Exception:
        return ""


def _dict_arr(d: dict | None, smis: list[str]) -> np.ndarray:
    if not isinstance(d, dict) or not d:
        return np.full(len(smis), np.nan, dtype=np.float64)
    out = np.full(len(smis), np.nan, dtype=np.float64)
    for i, s in enumerate(smis):
        v = d.get(s)
        if v is not None and isinstance(v, (int, float)) and math.isfinite(float(v)):
            out[i] = float(v)
    return out


def run_v16_gold_pipeline(
    work_dir: str | Path,
    ace_state: dict,
    c2_e160_state: dict,
    lib_max_global: dict,
    is_rerun: bool,
    budget_s: float,
    assets_dir: str | Path,
    spectra_parquet: str | Path,
) -> dict:
    t0 = time.monotonic()
    work = Path(work_dir)
    assets = Path(assets_dir)
    if str(assets) not in sys.path:
        sys.path.insert(0, str(assets))

    import ace_v9_ext
    import ace_fragcross_v2_ext as fc2_mod
    import ace_v16_ext as v16
    from ace_v14_pubchem_scanner import scan_pubchem_fpi_readonly_v14b

    sub_p = work / "submission.csv"
    df = pd.read_csv(sub_p, dtype=str, keep_default_na=False)
    assert df["molecule_id"].is_unique
    col = "smiles" if "smiles" in df.columns else "predicted_smiles"

    # 1. Build unified library_max map + mode/weak maps
    lib_map: dict[str, float] = {}
    ev_p = work / "frozen_candidate_evidence.parquet"
    ev_backfill: dict[str, list[str]] = defaultdict(list)
    if ev_p.is_file():
        ev_cols = pd.read_parquet(ev_p)
        if "library_max" in ev_cols.columns:
            lib_map = {str(k): float(v) for k, v in ev_cols.groupby("molecule_id")["library_max"].max().items()}
        s_col_ev = next((c for c in ("smiles", "canon_smiles", "candidate_smiles") if c in ev_cols.columns), None)
        if s_col_ev is not None:
            for mid_k, grp in ev_cols.groupby("molecule_id", sort=False):
                ev_backfill[str(mid_k)] = grp[s_col_ev].dropna().astype(str).tolist()[:40]
    for k, v in (lib_max_global or {}).items():
        lib_map[str(k)] = max(lib_map.get(str(k), 0.0), float(v))

    # Auxiliary lossless backfill CSVs generated earlier in v12b pipeline
    aux_backfill: dict[str, list[str]] = defaultdict(list)
    for csv_name in ("submission_pre_overlay.csv", "submission_pre_strat.csv", "submission_pre_ace_fuse_v12.csv"):
        cp = work / csv_name
        if cp.is_file():
            try:
                cdf = pd.read_csv(cp, dtype=str, keep_default_na=False)
                sc = "smiles" if "smiles" in cdf.columns else "predicted_smiles"
                for r in cdf.itertuples(index=False):
                    aux_backfill[str(r.molecule_id)].extend(
                        [t.strip() for t in str(getattr(r, sc)).split(";") if t.strip()]
                    )
            except Exception:
                pass

    masses = dict(ace_state.get("mol_mass") or {})
    mode_map = dict(ace_state.get("mol_mode_group") or {})
    weak_mids = set(str(x) for x in (ace_state.get("weak_mids") or ()))

    spec_df = pd.read_parquet(spectra_parquet)
    spectra_map = v16.pack_spectra_v16(spec_df)
    if not mode_map:
        for mid_k, sp_l in spectra_map.items():
            pols = {int(sp["polarity"]) for sp in sp_l}
            ads = {str(sp["adduct"]) for sp in sp_l}
            if any(("Na" in a or "K" in a) for a in ads) and pols == {1}:
                mode_map[mid_k] = "na_k"
            elif pols == {1, 0}:
                mode_map[mid_k] = "dual_mode"
            elif pols == {0}:
                mode_map[mid_k] = "neg_only"
            else:
                mode_map[mid_k] = "pos_only"

    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    # Load 5-fold Ace-FragCross-GNN v2
    fc2_models = []
    for f_i in range(5):
        ckpt_p = assets / "fc2_folds" / f"ace_v15_fragcross_v2_fold{f_i}_fp16.pt"
        m_f, info_f = fc2_mod.load_fragcross_v2_fold(ckpt_p, device=device)
        assert info_f["meta"]["train_heldout_ik14_overlap"] == 0
        fc2_models.append(m_f)

    # Load GenFwdDAG-V12 (v12a+v12b+v12c) + NeuralRRKM-V1 + Stereo-Free NPX
    rayk_eng = v16.RaykPhysEngine(
        assets / "rayk_v12_rrkm",
        assets / "physbreak_v2",
        device=device,
        zero_leak_cv=False,
    )

    audit = {
        "status": "ok",
        "is_rerun": bool(is_rerun),
        "device": device,
        "budget_s": round(float(budget_s), 1),
        "n_total": len(df),
        "stage1_scanned": 0,
        "stage1_changed": [],
        "stage1_r1_changed": [],
        "stage2_r1_consensus": [],
        "stage2_r1_npx_override": [],
        "stage3_tail_refined": 0,
        "stage4_deduped_slots": 0,
        "stage4_backfilled_slots": 0,
        "stage4_mass_top8_changed": 0,
    }

    cur_lists: dict[str, list[str]] = {}
    for r in df.itertuples(index=False):
        mid = str(r.molecule_id)
        cur_lists[mid] = [t.strip() for t in str(getattr(r, col)).split(";") if t.strip()][:25]

    # =========================================================================
    # STAGE 1: Guarded PubChem 106M Distinct-ik14 Multi-Family Bridge
    # =========================================================================
    pc_results: dict[str, list[dict]] = {}
    rem1 = budget_s - (time.monotonic() - t0)
    has_logits = all(isinstance(ace_state.get(k), dict) for k in ("z_s2_cal", "z_ul_cal", "z_dr_cal"))
    if has_logits and rem1 >= (420.0 if is_rerun else 60.0):
        logits = [ace_state[k] for k in ("z_s2_cal", "z_ul_cal", "z_dr_cal")]
        logits.append(ace_v9_ext.load_fpnet_analog_logits(work))
        scan_ids = [
            str(m) for m, smi_s in zip(df["molecule_id"], df[col])
            if str(m) in masses
            and (lib_map.get(str(m), 1.0) < 0.80 if is_rerun else (";" in str(smi_s)))
            and str(m) in spectra_map
            and all(
                str(m) in lg and np.isfinite(lg[str(m)]).all()
                and np.shape(lg[str(m)]) == (10226,) and np.std(lg[str(m)]) > 1e-6
                for lg in logits
            )
        ]
        if scan_ids:
            scan_cap = min(max(60.0, rem1 - (300.0 if is_rerun else 30.0)), 660.0)
            pc_results, pc_aud = scan_pubchem_fpi_readonly_v14b(
                scan_ids, masses, *logits,
                top_k_per_mol=40, max_seconds=scan_cap,
                mass_adjusted=True, distinct_keys=True,
            )
            audit["pubchem_scan"] = pc_aud
            if pc_aud.get("status") == "ok":
                audit["stage1_scanned"] = int(pc_aud.get("n_mols_scanned", 0))
                pc_mids = [m for m in scan_ids if len(pc_results.get(m, [])) >= 3]
                if pc_mids:
                    # Score all 40 PubChem distinct candidates with 5-fold FC2
                    pc_sets = [[e["smiles"] for e in pc_results[m]] for m in pc_mids]
                    fc2_s2, fc2_s1, _ = fc2_mod.score_queries_fragcross_v2(
                        fc2_models,
                        [spectra_map[m] for m in pc_mids],
                        pc_sets,
                        device=device,
                        use_fp16_amp=(device != "cpu"),
                        n_rdkit_workers=1,
                        graph_bs=512,
                        q_bs=16,
                        return_stage1=True,
                    )
                    pc_fc2 = {
                        m: (0.75 * np.asarray(s2, dtype=np.float64) + 0.25 * np.asarray(s1, dtype=np.float64))
                        for m, s2, s1 in zip(pc_mids, fc2_s2, fc2_s1)
                    }

                    # Identify queries eligible for active lead reorder / challenge (`incumbent in ckeys` & `pop < 10`)
                    fwd_mids, fwd_sets = [], []
                    eligible_bridge: dict[str, tuple[list[str], list[dict]]] = {}
                    need_npx_pc: set[str] = set()
                    for m in pc_mids:
                        orig = cur_lists.get(m, [])
                        entries = pc_results[m]
                        if not orig or len(entries) < 3:
                            continue
                        inc_ik, _ = v16.metric_ik14_and_mass(orig[0])
                        if not inc_ik:
                            continue
                        ckeys = []
                        for entry in entries:
                            kik, _ = v16.metric_ik14_and_mass(entry["smiles"])
                            ckeys.append(kik or "")
                            if kik == inc_ik and float(entry["pop"]) >= 10.0 and inc_ik not in ckeys[:-1]:
                                break
                        if len(ckeys) == len(entries) and inc_ik in ckeys:
                            eligible_bridge[m] = (ckeys, entries)
                            # Score Top-20 by (harvest + FC2) + incumbent + anchor overlap with GenFwdDAG-V12 & NeuralRRKM-V1
                            h_z = v16.z1d(np.array([e["harv_score"] for e in entries], dtype=np.float64))
                            g_z = v16.z1d(pc_fc2[m])
                            top20 = set(np.argsort(-(h_z + g_z), kind="stable")[:20].tolist())
                            orig_iks = {v16.metric_ik14_and_mass(s)[0] for s in orig}
                            for idx_e, kik in enumerate(ckeys):
                                if kik in orig_iks:
                                    top20.add(idx_e)
                            sub_idx = sorted(top20)
                            for ii in sub_idx:
                                need_npx_pc.add(entries[ii]["smiles"])
                            fwd_mids.append((m, sub_idx, len(entries)))
                            fwd_sets.append([entries[ii]["smiles"] for ii in sub_idx])

                    # Score Stereo-Free NPX ONLY on active eligible shortlist (~400 SMILES -> <2s!)
                    u_pc_smis = sorted(s for s in need_npx_pc if s)
                    npx_pc_map = dict(zip(u_pc_smis, rayk_eng.score_npx(u_pc_smis, cv_fold=None))) if u_pc_smis else {}

                    pc_fwd: dict[str, np.ndarray] = {}
                    if fwd_mids and (budget_s - (time.monotonic() - t0)) >= (180.0 if is_rerun else 25.0):
                        rk_out = rayk_eng.score_queries_fwd(
                            [spectra_map[m] for (m, _, _) in fwd_mids],
                            fwd_sets,
                            n_dag_workers=1,
                        )
                        for qi_f, (m, sub_idx, n_tot) in enumerate(fwd_mids):
                            arr = np.full(n_tot, np.nan, dtype=np.float64)
                            arr[sub_idx] = rk_out["fwd_blend"][qi_f]
                            pc_fwd[m] = arr

                    for m, (ckeys, entries) in eligible_bridge.items():
                        orig = cur_lists[m]
                        orig_keys = [v16.metric_ik14_and_mass(s)[0] or "" for s in orig]
                        if not all(orig_keys):
                            continue
                        harv = np.array([e["harv_score"] for e in entries], dtype=np.float64)
                        pops = np.array([e["pop"] for e in entries], dtype=np.float64)
                        npx_a = np.array([npx_pc_map.get(e["smiles"], np.nan) for e in entries], dtype=np.float64)
                        eff_lib = lib_map.get(m, 1.0) if is_rerun else min(lib_map.get(m, 0.0), 0.50)
                        prop_keys = v16.super_graph_bridge(
                            orig_keys, ckeys, harv, pc_fc2[m], pc_fwd.get(m), npx_a, eff_lib, pops
                        )
                        if prop_keys != orig_keys:
                            by_k = dict(zip(orig_keys, orig))
                            for kk, ee in zip(ckeys, entries):
                                if kk:
                                    by_k.setdefault(kk, ee["smiles"])
                            if all(kk in by_k for kk in prop_keys):
                                new_l = [by_k[kk] for kk in prop_keys[:25]]
                                if prop_keys[0] != orig_keys[0]:
                                    audit["stage1_r1_changed"].append(m)
                                audit["stage1_changed"].append(m)
                                cur_lists[m] = new_l

    # =========================================================================
    # STAGE 2 & STAGE 3: Clean 6-Family C2 + NPX Decoy Override + Same-Formula R2..15 Physics
    # =========================================================================
    rem2 = budget_s - (time.monotonic() - t0)
    cand_mids = [
        m for m, L in cur_lists.items()
        if len(L) >= 2 and m in spectra_map
        and (lib_map.get(m, 0.0) < 0.825 if is_rerun else True)
    ]
    if cand_mids and rem2 >= (150.0 if is_rerun else 25.0):
        cand_sets = [cur_lists[m] for m in cand_mids]
        fc2_c_s2, fc2_c_s1, _ = fc2_mod.score_queries_fragcross_v2(
            fc2_models,
            [spectra_map[m] for m in cand_mids],
            cand_sets,
            device=device,
            use_fp16_amp=(device != "cpu"),
            n_rdkit_workers=1,
            graph_bs=512,
            q_bs=16,
            return_stage1=True,
        )
        rk_c = rayk_eng.score_queries_fwd(
            [spectra_map[m] for m in cand_mids],
            cand_sets,
            n_dag_workers=1,
        )
        # Only Top-12 per query can ever participate in Stage 2 Rank-1 checks -> 2x faster NPX!
        u_c_smis = sorted({s for cs in cand_sets for s in cs[:12] if s})
        npx_c_map = dict(zip(u_c_smis, rayk_eng.score_npx(u_c_smis, cv_fold=None))) if u_c_smis else {}

        v10_out = (c2_e160_state or {}).get("_v10_out") or {}
        v9_out = (c2_e160_state or {}).get("_v9_out") or {}
        cp_out = (c2_e160_state or {}).get("_cp_out") or {}
        v11_out = (c2_e160_state or {}).get("_v11_out") or {}
        fi_out = ace_state.get("fiora_posneg") or {}
        cos_out = ace_state.get("cosmorin_ens") or {}
        ma_out = ace_state.get("msalign_super") or {}
        fc1_out = ace_state.get("fragcross_blend") or {}
        s10_out = ace_state.get("s2fp10226_fused") or {}
        u10_out = ace_state.get("ultrams10226_fused") or {}
        d10_out = ace_state.get("dreams10226_fused") or {}

        stage1_r1_set = set(audit["stage1_r1_changed"])

        for qi_c, m in enumerate(cand_mids):
            L = list(cur_lists[m])
            K = len(L)
            if K < 2:
                continue
            fc2_arr = 0.75 * np.asarray(fc2_c_s2[qi_c], dtype=np.float64) + 0.25 * np.asarray(fc2_c_s1[qi_c], dtype=np.float64)
            fwd_arr = np.asarray(rk_c["fwd_blend"][qi_c], dtype=np.float64)
            npx_arr = np.array([npx_c_map.get(s, np.nan) for s in L], dtype=np.float64)

            fms = [_calc_formula(s) for s in L]
            f0 = fms[0]
            mg = mode_map.get(m, "pos_only")
            is_weak = (m in weak_mids)

            # Build MassSpecGym-Clean 5-family scores on L
            jn_parts = [v16.z1d(_dict_arr(d.get(m), L)) for d in (v10_out, v9_out, cp_out, v11_out) if np.isfinite(_dict_arr(d.get(m), L)).sum() >= 2]
            z_jn = v16.z1d(np.mean(jn_parts, axis=0)) if jn_parts else np.zeros(K)
            z_rk = v16.z1d(fwd_arr)
            fam_fwd = v16.z1d(0.45 * z_jn + 0.55 * z_rk) if jn_parts else z_rk

            fi_raw = _dict_arr(fi_out.get(m), L)
            has_fi = np.isfinite(fi_raw).sum() >= 2
            fam_fi = v16.z1d(fi_raw) if has_fi else None

            cos_raw = _dict_arr(cos_out.get(m), L)
            has_cos = np.isfinite(cos_raw).sum() >= 2
            fam_cos = v16.z1d(cos_raw) if has_cos else None

            gc_parts = [v16.z1d(fc2_arr)]
            for d_g in (ma_out, fc1_out):
                arr_g = _dict_arr(d_g.get(m), L)
                if np.isfinite(arr_g).sum() >= 2:
                    gc_parts.append(v16.z1d(arr_g))
            fam_gc = v16.z1d(np.mean(gc_parts, axis=0))

            fp_parts = [v16.z1d(_dict_arr(d_f.get(m), L)) for d_f in (s10_out, u10_out, d10_out) if np.isfinite(_dict_arr(d_f.get(m), L)).sum() >= 2]
            fam_fp = v16.z1d(np.mean(fp_parts, axis=0)) if fp_parts else None

            avail_fams = [f for f in (fam_fwd, fam_fi, fam_cos, fam_gc, fam_fp) if f is not None]
            clean_z = v16.z1d(np.mean(avail_fams, axis=0))

            # STAGE 2: MassSpecGym-Safe Clean Rank-1 Adjudication (`m not in stage1_r1_set`)
            swapped_r1 = False
            if m not in stage1_r1_set and f0:
                # Rule 2A: Unanimous Clean Multi-Family Consensus on `weak_mids` or non-`pos_only`
                if (is_weak or mg != "pos_only") and len(avail_fams) >= 4:
                    cap_j = min(K, 12 if is_weak else 8)
                    best_j, best_sc = 0, clean_z[0]
                    for j in range(1, cap_j):
                        if fms[j] != f0:
                            continue
                        n_agree = sum(1 for fam in avail_fams if fam[j] - fam[0] >= 0.15)
                        if (
                            n_agree == len(avail_fams)
                            and clean_z[j] - clean_z[0] >= 0.95
                            and z_rk[j] - z_rk[0] >= 0.35
                            and v16.z1d(fc2_arr)[j] - v16.z1d(fc2_arr)[0] >= 0.25
                        ):
                            if math.isfinite(npx_arr[0]) and math.isfinite(npx_arr[j]) and (npx_arr[0] - npx_arr[j] > 1.5):
                                continue
                            if clean_z[j] > best_sc:
                                best_j, best_sc = j, float(clean_z[j])
                    if best_j > 0:
                        win_s = L.pop(best_j)
                        L.insert(0, win_s)
                        # Re-align arrays after swap
                        idx_perm = [best_j] + [ii for ii in range(K) if ii != best_j]
                        fc2_arr = fc2_arr[idx_perm]
                        fwd_arr = fwd_arr[idx_perm]
                        fms = [fms[ii] for ii in idx_perm]
                        swapped_r1 = True
                        audit["stage2_r1_consensus"].append(m)

                # Rule 2B: Narrow Stereo-Free NPX Synthetic-Decoy Override (Physics-Confirmed)
                if not swapped_r1 and math.isfinite(npx_arr[0]) and npx_arr[0] < -2.2:
                    cap_npx = min(K, 6)
                    best_j, best_npx = 0, -999.0
                    for j in range(1, cap_npx):
                        if fms[j] != f0 or not math.isfinite(npx_arr[j]):
                            continue
                        if (
                            npx_arr[j] > 0.80
                            and (npx_arr[j] - npx_arr[0]) >= 3.0
                            and clean_z[j] >= clean_z[0] - 0.10
                            and z_rk[j] >= z_rk[0] - 0.10
                        ):
                            if npx_arr[j] > best_npx:
                                best_j, best_npx = j, float(npx_arr[j])
                    if best_j > 0:
                        win_s = L.pop(best_j)
                        L.insert(0, win_s)
                        idx_perm = [best_j] + [ii for ii in range(K) if ii != best_j]
                        fc2_arr = fc2_arr[idx_perm]
                        fwd_arr = fwd_arr[idx_perm]
                        fms = [fms[ii] for ii in idx_perm]
                        audit["stage2_r1_npx_override"].append(m)

            # STAGE 3: Same-Formula Ranks 2..15 Intra-Family Physics Refinement (`KEEP1=True` strictly!)
            if lib_map.get(m, 0.0) < 0.80 and K >= 4:
                end_k = min(K, 15)
                # Group same-formula slots inside 1..end_k-1 so cross-formula slots never jump
                by_fm: dict[str, list[int]] = defaultdict(list)
                for pos_i in range(1, end_k):
                    if fms[pos_i]:
                        by_fm[fms[pos_i]].append(pos_i)
                changed_t = False
                L_new = list(L)
                for fm_k, slots in by_fm.items():
                    if len(slots) < 2:
                        continue
                    sl = np.array(slots, dtype=int)
                    # Gentle rank-preserving anchor z-score + 0.11 GenFwdDAG-V12/RRKM + 0.03 FC2-5f
                    base_rk = -np.log1p(np.arange(len(slots), dtype=np.float64))
                    sc_sl = 0.86 * v16.z1d(base_rk) + 0.11 * v16.z1d(fwd_arr[sl]) + 0.03 * v16.z1d(fc2_arr[sl])
                    ord_sl = np.argsort(-sc_sl, kind="stable")
                    if not np.array_equal(ord_sl, np.arange(len(slots))):
                        changed_t = True
                        for dst_p, src_o in zip(slots, ord_sl):
                            L_new[dst_p] = L[slots[int(src_o)]]
                if changed_t:
                    audit["stage3_tail_refined"] += 1
                    L = L_new

            cur_lists[m] = L

    # =========================================================================
    # STAGE 4: Metric-Exact Tautomer ik14 Dedup + Lossless <25 Backfill + MASS-TOP8
    # =========================================================================
    if (budget_s - (time.monotonic() - t0)) >= 20.0:
        for m in list(cur_lists.keys()):
            L = cur_lists[m]
            if not L:
                continue
            m_da = masses.get(m)
            mg = mode_map.get(m, "pos_only")
            center_ppm = -0.5 if mg == "neg_only" else -1.5

            # Assemble lossless backfill pool sorted by exact mass proximity to `m_da`
            bf_raw = []
            bf_raw.extend(aux_backfill.get(m, []))
            bf_raw.extend(ev_backfill.get(m, []))
            if m in pc_results:
                bf_raw.extend([e["smiles"] for e in pc_results[m]])
            if bf_raw and m_da and math.isfinite(float(m_da)) and float(m_da) > 50.0:
                uniq_bf = list(dict.fromkeys(s for s in bf_raw if s and ";" not in s))
                def _ppm_key(s_cand: str) -> float:
                    mw = v16.fast_exact_mass(s_cand)
                    if mw is None:
                        return 1e6
                    return abs((mw - float(m_da)) / float(m_da) * 1e6 - center_ppm)
                uniq_bf.sort(key=_ppm_key)
                bf_pool = [s for s in uniq_bf if _ppm_key(s) <= 15.0] + [s for s in uniq_bf if _ppm_key(s) > 15.0]
            else:
                bf_pool = bf_raw

            dedup_L, n_dd, n_bf = v16.dedup_and_backfill_top25(L, bf_pool, max_k=25)
            audit["stage4_deduped_slots"] += int(n_dd)
            audit["stage4_backfilled_slots"] += int(n_bf)

            # Apply MASS-TOP8 (`KEEP1=True`, Ranks 2..8 within 7 ppm of calibrated neutral mass)
            if len(dedup_L) >= 3 and m_da is not None and math.isfinite(float(m_da)):
                mt8_L, chg_mt8 = v16.apply_mass_top8_single(
                    dedup_L, float(m_da), center_ppm=center_ppm, band_ppm=7.0, top_k=8
                )
                if chg_mt8:
                    audit["stage4_mass_top8_changed"] += 1
                dedup_L = mt8_L

            cur_lists[m] = dedup_L[:25]

    # Validate & atomically write `submission.csv` ONLY on live competition rerun!
    n_final_changed = 0
    out_df = df.copy()
    for i, r in enumerate(df.itertuples(index=False)):
        mid = str(r.molecule_id)
        old_s = str(getattr(r, col))
        new_L = cur_lists.get(mid, [])
        if new_L:
            assert all(s and ";" not in s for s in new_L) and len(new_L) <= 25
            new_s = ";".join(new_L)
            if new_s != old_s:
                n_final_changed += 1
                out_df.at[i, col] = new_s

    audit["n_final_changed"] = n_final_changed
    audit["total_seconds"] = round(time.monotonic() - t0, 2)
    (work / "ace_v16_gold_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    if is_rerun and n_final_changed > 0:
        tmp_p = work / "submission_v16_gold.tmp"
        out_df.to_csv(tmp_p, index=False)
        tmp_p.replace(sub_p)

    return audit
'''


def build_v16_notebook(owner: str = "nischaydnk", restage_assets: bool = False) -> Path:
    ds_id = stage_v16_assets(owner=owner) if restage_assets else f"{owner}/casmi26-ace-v16-models/pyTorch/v1/1"

    meta = json.loads((BASE_V12B / "kernel-metadata.json").read_text(encoding="utf-8"))
    nb = json.loads((BASE_V12B / meta["code_file"]).read_text(encoding="utf-8"))
    assert len(nb["cells"]) == 55 and "000-v66ag-proof" in "".join(nb["cells"][-1]["source"])

    # 1. Harden Cell 7 (`_ace_resolve_model_dir_v12`) to resolve live `v1/13` + require `ace_infer.py`!
    c7_found = False
    for cell in nb["cells"]:
        src_7 = "".join(cell.get("source", []))
        if "def _ace_resolve_model_dir_v12(" in src_7:
            src_7 = src_7.replace("/v1/9'", "/v1/13'")
            old_for = "    for pat in ('manifest_v8.json', 'ace_fragcross_ext.py', 'ace_v12_swap_clf_universal.json', 'manifest_v7.json'):"
            new_for = "    for pat in ('ace_infer.py', 'manifest_v10b.json', 'manifest_v8.json', 'manifest_v7.json'):"
            assert old_for in src_7, "Expected pat tuple not found in Cell 7!"
            src_7 = src_7.replace(old_for, new_for, 1)
            old_snip = "        if hits:\n            return str(_ace_Path(hits[0]).parent)"
            new_snip = (
                "        hits = [h for h in hits if _ace_os.path.isfile(_ace_os.path.join(str(_ace_Path(h).parent), 'ace_infer.py'))]\n"
                "        if hits:\n            return str(_ace_Path(hits[0]).parent)"
            )
            assert old_snip in src_7, "Expected `_ace_resolve_model_dir_v12` snippet not found in Cell 7!"
            patched_7 = src_7.replace(old_snip, new_snip, 1)
            ast.parse(patched_7, filename="<cell7>")
            cell["source"] = patched_7.splitlines(True)
            c7_found = True
            break
    assert c7_found, "Cell 7 (`_ace_resolve_model_dir_v12`) not found!"

    # 2. Compress & embed Cell 54 (`v16-gold-engine`)
    ast.parse(V16_PAYLOAD_CODE, filename="<v16_payload>")
    enc_payload = base64.b85encode(lzma.compress(V16_PAYLOAD_CODE.encode("utf-8"), preset=9)).decode("ascii")

    cell54_src = f"""# ===== Team Ace v16 Gold: Multi-Family PubChem Bridge + Clean 6-Fam C2/NPX + Dedup/Backfill + MASS-TOP8 =====
import time as _v16_time
from pathlib import Path as _v16_Path
_v16_ns = {{}}
exec(__import__('lzma').decompress(__import__('base64').b85decode({enc_payload!r})).decode('utf-8'), _v16_ns)
_v16_live = bool(__import__('os').getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))
_v16_rem = 8.82 * 3600.0 - (_v16_time.time() - float(globals().get('NB_T0', _v16_time.time())))
try:
    _v16_assets = next(_v16_Path('/kaggle/input').rglob('v16_manifest_anchor.txt')).parent
    _v16_audit = _v16_ns['run_v16_gold_pipeline'](
        '/kaggle/working',
        globals().get('_ACE_STATE') or {{}},
        globals().get('_C2_E160_STATE') or {{}},
        globals().get('LIB_MAX') or {{}},
        _v16_live,
        min(2400.0 if _v16_live else 420.0, _v16_rem),
        _v16_assets,
        _v16_Path(COMP) / 'test.parquet',
    )
    print('[ace-v16-gold]', _v16_audit, flush=True)
    if not _v16_live:
        assert _v16_audit.get('status') == 'ok'
except Exception:
    import traceback
    traceback.print_exc()
    if not _v16_live:
        raise
"""
    ast.parse(cell54_src, filename="<cell54>")
    nb["cells"].insert(
        -1,
        {
            "cell_type": "code",
            "id": "ace-v16-gold",
            "execution_count": None,
            "outputs": [],
            "metadata": {},
            "source": cell54_src.splitlines(True),
        },
    )

    meta["model_sources"] = [
        f"{owner}/casmi26-ace-models/pyTorch/v1/13",
        ds_id,
    ]
    slug = "casmi26-ace-v16-gold"
    meta.update(
        id=f"{owner}/{slug}",
        title=slug,
        code_file=f"{slug}.ipynb",
        is_private=True,
    )

    OUT_NB_DIR.mkdir(parents=True, exist_ok=True)
    nb_bytes = json.dumps(nb, ensure_ascii=False).encode("utf-8")
    assert len(nb_bytes) < 1_048_576, f"Notebook exceeds 1 MiB limit: {len(nb_bytes)} bytes!"
    (OUT_NB_DIR / f"{slug}.ipynb").write_bytes(nb_bytes)
    (OUT_NB_DIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Built {OUT_NB_DIR / (slug + '.ipynb')} ({len(nb_bytes):,} bytes) + {ASSETS_DIR}")
    return OUT_NB_DIR


if __name__ == "__main__":
    build_v16_notebook()
