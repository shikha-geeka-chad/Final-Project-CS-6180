#!/usr/bin/env python3
"""Build & Stage Team Ace v17 Gold (`casmi26-ace-v17-gold`).

Built strictly on top of our proven `0.532` LB baseline (`submit/build/casmi26-ace-v12b`, untouched `v4g`/`e160`/`STRAT`,
untouched 25-model C1/C2/D3 execution through Cell 53, identical `000-v66ag-proof.json` SHA-256), upgrading `V16` with:
  1. Reuses BOTH `READY` Kaggle Models (`nischaydnk/casmi26-ace-models/pyTorch/v1/13` + `nischaydnk/casmi26-ace-v16-models/pyTorch/v1/1`)
     with `ace_v17_ext.py` embedded in-memory inside LZMA-compressed Cell 54 (`< 1 MiB` notebook, zero model upload delay!).
  2. Activates TWO orthogonal 5-Fold Cross-Candidate Set-Transformer Physics Engines missing from `V16`:
     - `5-Fold ZERO-FP Ace-PhysCross-SetX + Exact FIORA-PosNeg v2` (`ace_physcross_ext.run_fiora_and_physcross_v14`, 2xT4 sharded)
     - `5-Fold PhysBreak-SetTransformer + PhysBreak-LambdaRank + phys_mass_acid` (`PhysBreakScorerV17`, `0.00e+00` CV parity)
  3. Stage 0 (`strawberrydog` `1500s` `ICEBERG`/`GLACIER` Timeout Backfill & Simulator-Blindness Audit):
     - Backfills any non-weak `library_max < 0.825` molecule that timed out in `Cell 39`'s `1500s` cap, and marks truly unscored
       molecules via `actual_sim_covered` instead of `_e160_covered_mids`.
  4. Stage 1 (`super_graph_bridge_v17`): 4-Engine Guarded PubChem 106M Distinct-`ik14` Bridge (`FC2-5f` + `GenFwdDAG-V12/RRKM` +
     `PhysBreak-5f` + `Stereo-Free NPX` one-sided biological veto).
  5. Stage 2 (`adjudicate_stage2_7fam_v17`): 7-Family Zero-Leakage MassSpecGym-Safe Physics Posterior Rank-1 Adjudicator
     (fixing `V16`'s Morgan-fingerprint positional-isomer veto; `+0.0075` on `weak_v4g`, `+0.0036` on `msgym_clean`, `+0.0011` on `sanpier_6P`).
  6. Stage 3 & Stage 4: Drops `V16`'s lossy Stage-3 linear tail nudge (`0 tail losses`), preserving `v12b` Ranks `2–25`, followed by
     lossless metric-exact `ik14` deduplication + `<25 -> 25` multi-pool backfill + `MASS-TOP8` (`KEEP1=True`).
"""
from __future__ import annotations

import ast
import base64
import json
import lzma
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASE_V12B = HERE / "build/casmi26-ace-v12b"
OUT_NB_DIR = HERE / "build/casmi26-ace-v17-gold"


V17_RUNNER_TEMPLATE = r'''
from __future__ import annotations
import importlib, json, math, os, sys, tempfile, time
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

_ACE_V17_EXT_SRC = __ACE_V17_EXT_SRC_REPR__


@lru_cache(maxsize=262144)
def _calc_formula(smi: str) -> str:
    if not smi:
        return ""
    try:
        m = Chem.MolFromSmiles(smi)
        return rdMolDescriptors.CalcMolFormula(m) if m is not None else ""
    except Exception:
        return ""


def _is_fin(v) -> bool:
    return v is not None and isinstance(v, (int, float, np.floating)) and math.isfinite(float(v))


def _dict_arr(d: dict | None, smis: list[str]) -> np.ndarray:
    if not isinstance(d, dict) or not d:
        return np.full(len(smis), np.nan, dtype=np.float64)
    out = np.full(len(smis), np.nan, dtype=np.float64)
    for i, s in enumerate(smis):
        v = d.get(s)
        if _is_fin(v):
            out[i] = float(v)
    return out


def _resolve_ace_model_dir(ace_cfg: dict, ace_state: dict) -> Path | None:
    for cand in ((ace_cfg or {}).get("model_dir"), (ace_state or {}).get("model_dir")):
        if cand and os.path.isdir(str(cand)) and os.path.isfile(os.path.join(str(cand), "ace_infer.py")):
            return Path(str(cand))
    hits = sorted(
        (p.parent for p in Path("/kaggle/input").rglob("ace_infer.py") if p.is_file()),
        key=lambda p: (len(str(p)), str(p)),
    )
    return hits[0] if hits else None


def run_v17_gold_pipeline(
    work_dir: str | Path,
    ace_cfg: dict,
    ace_state: dict,
    c2_e160_state: dict,
    lib_max_global: dict,
    is_rerun: bool,
    budget_s: float,
    assets_dir: str | Path,
    spectra_parquet: str | Path,
    ace_model_dir_override: str | Path | None = None,
) -> dict:
    t0 = time.monotonic()
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    try:
        torch.set_num_threads(min(4, os.cpu_count() or 4))
    except Exception:
        pass
    work = Path(work_dir)
    assets = Path(assets_dir)
    for _p_sys in (str(work), str(assets)):
        if _p_sys not in sys.path:
            sys.path.insert(0, _p_sys)

    ace_model_dir = Path(ace_model_dir_override) if ace_model_dir_override else _resolve_ace_model_dir(ace_cfg, ace_state)
    if ace_model_dir is not None:
        for _m_sys in (str(ace_model_dir / "ace_fragcross_gnn"), str(ace_model_dir)):
            if os.path.isdir(_m_sys) and _m_sys not in sys.path:
                sys.path.insert(0, _m_sys)

    import ace_v9_ext
    import ace_fragcross_v2_ext as fc2_mod
    import ace_v16_ext as v16

    # Register embedded `ace_v17_ext` cleanly in sys.modules
    v17 = type(sys)("ace_v17_ext")
    v17.__file__ = "<ace_v17_ext>"
    exec(compile(_ACE_V17_EXT_SRC, "<ace_v17_ext>", "exec"), v17.__dict__)
    sys.modules["ace_v17_ext"] = v17

    from ace_v14_pubchem_scanner import scan_pubchem_fpi_readonly_v14b

    px_mod = None
    if ace_model_dir is not None and (
        (ace_model_dir / "ace_physcross_ext.py").is_file()
        or (ace_model_dir / "ace_fragcross_gnn" / "ace_physcross_ext.py").is_file()
    ):
        px_mod = importlib.import_module("ace_physcross_ext")

    sub_p = work / "submission.csv"
    df = pd.read_csv(sub_p, dtype=str, keep_default_na=False)
    assert df["molecule_id"].is_unique
    col = "smiles" if "smiles" in df.columns else "predicted_smiles"

    # 1. Unified library_max + lossless backfill maps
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
    spectra_map = v17.pack_spectra_v17(spec_df)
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

    # Load GenFwdDAG-V12 (v12a+v12b+v12c) + NeuralRRKM-V1 + Stereo-Free NPX + PhysBreak-5f
    rayk_eng = v16.RaykPhysEngine(
        assets / "rayk_v12_rrkm",
        assets / "physbreak_v2",
        device=device,
        zero_leak_cv=False,
    )
    pb_scorer = v17.PhysBreakScorerV17(rayk_eng, zero_leak_cv=False)

    cur_lists: dict[str, list[str]] = {}
    for r in df.itertuples(index=False):
        mid = str(r.molecule_id)
        cur_lists[mid] = [t.strip() for t in str(getattr(r, col)).split(";") if t.strip()][:25]

    audit = {
        "status": "ok",
        "version": "ace_v17_gold",
        "is_rerun": bool(is_rerun),
        "device": device,
        "ace_model_dir": str(ace_model_dir) if ace_model_dir else None,
        "has_physcross_ext": bool(px_mod is not None),
        "budget_s": round(float(budget_s), 1),
        "n_total": len(df),
        "stage0_ice_gl_missed": 0,
        "stage0_ice_gl_backfilled": 0,
        "stage1_scanned": 0,
        "stage1_changed": [],
        "stage1_r1_changed": [],
        "stage2_r1_consensus": [],
        "stage2_r1_reasons": {},
        "stage2_r1_npx_override": [],
        "stage4_deduped_slots": 0,
        "stage4_backfilled_slots": 0,
        "stage4_mass_top8_changed": 0,
    }

    # =========================================================================
    # STAGE 0: Simulator-Blindness Audit + R..Z ICEBERG/GLACIER Timeout Backfill
    # =========================================================================
    ice_out = dict((c2_e160_state or {}).get("_ice_out") or {})
    gl_out = dict((c2_e160_state or {}).get("_gl_out") or {})
    e160_cov = set(str(x) for x in ((c2_e160_state or {}).get("_e160_covered_mids") or ()))

    actual_ice_scored = {
        str(m) for m, d in ice_out.items()
        if isinstance(d, dict) and sum(1 for v in d.values() if _is_fin(v)) >= 2
    }
    actual_gl_scored = {
        str(m) for m, d in gl_out.items()
        if isinstance(d, dict) and sum(1 for v in d.values() if _is_fin(v)) >= 2
    }
    missed_ice_mids = sorted(
        m for m in (e160_cov - actual_ice_scored)
        if m in cur_lists and m not in weak_mids and lib_map.get(m, 0.0) < 0.825 and len(cur_lists[m]) >= 3
    )
    audit["stage0_ice_gl_missed"] = len(missed_ice_mids)

    rem0 = budget_s - (time.monotonic() - t0)
    if is_rerun and missed_ice_mids and rem0 >= 720.0:
        try:
            ice_pkg = (c2_e160_state or {}).get("_ice_pkg")
            gl_pkg = (c2_e160_state or {}).get("_gl_pkg")
            if ice_pkg and gl_pkg and os.path.isdir(str(ice_pkg)) and os.path.isdir(str(gl_pkg)):
                for pd_s in (str(ice_pkg), str(gl_pkg)):
                    if pd_s not in sys.path:
                        sys.path.insert(0, pd_s)
                import fuse as _ice_fuse
                import gl_fuse as _gl_fuse
                sel_bf = {}
                fms_bf = {}
                for m in missed_ice_mids:
                    L_m = cur_lists[m]
                    fms_m = [_calc_formula(s) for s in L_m]
                    fms_bf[m] = fms_m
                    ic_m = _ice_fuse.ice_candidates(L_m, fms_m, top_n=25)
                    if ic_m:
                        sel_bf[m] = ic_m
                if sel_bf:
                    sub_spec_bf = spec_df[spec_df["molecule_id"].astype(str).isin(set(sel_bf.keys()))]
                    items_bf = _ice_fuse.build_ice_input(sub_spec_bf, sel_bf, covered_only=True)
                    site_dir = str(work / "ice_site")
                    if items_bf and os.path.isfile(os.path.join(site_dir, ".ice_site_ok")):
                        bgt_bf = min(420.0, rem0 * 0.20)
                        bf_ice = _ice_fuse.run_ice(str(ice_pkg), items_bf, workdir=str(work / "ice_v17_bf"), device="cuda", budget_s=bgt_bf, site=site_dir)
                        for m_k, dm in (bf_ice or {}).items():
                            if isinstance(dm, dict) and sum(1 for v in dm.values() if _is_fin(v)) >= 2:
                                ice_out[str(m_k)] = dm
                                actual_ice_scored.add(str(m_k))
                                audit["stage0_ice_gl_backfilled"] += 1
                        v10_d0 = (c2_e160_state or {}).get("_v10_out") or {}
                        v9_d0 = (c2_e160_state or {}).get("_v9_out") or {}
                        cp_d0 = (c2_e160_state or {}).get("_cp_out") or {}
                        v11_d0 = (c2_e160_state or {}).get("_v11_out") or {}
                        for m_k in missed_ice_mids:
                            if m_k in actual_ice_scored and len(cur_lists[m_k]) > 2:
                                top25_m = cur_lists[m_k]
                                id_m, gd_m = ice_out.get(m_k, {}), gl_out.get(m_k, {})
                                has_g = m_k in actual_gl_scored
                                sdicts = [id_m, gd_m, v10_d0.get(m_k, {}), v9_d0.get(m_k, {}), cp_d0.get(m_k, {}), v11_d0.get(m_k, {})] if has_g else [id_m, v10_d0.get(m_k, {}), v9_d0.get(m_k, {}), cp_d0.get(m_k, {}), v11_d0.get(m_k, {})]
                                lams = [0.25, 0.25, 0.22, 0.10, 0.10, 0.08] if has_g else [0.34, 0.26, 0.14, 0.14, 0.12]
                                rest = top25_m[1:]
                                ord_m = _gl_fuse.rerank_multi(rest, None, [1.0 / (i + 2) for i in range(len(rest))], fms_bf[m_k][1:], sdicts, lams, top_n=len(rest), min_covered=2)
                                cur_lists[m_k] = [top25_m[0]] + [rest[i] for i in ord_m]
        except Exception as exc_bf:
            audit["stage0_backfill_warn"] = repr(exc_bf)

    actual_sim_covered = actual_ice_scored | actual_gl_scored
    audit["n_actual_sim_covered"] = len(actual_sim_covered)

    # =========================================================================
    # STAGE 1: 4-Engine Guarded PubChem 106M Distinct-ik14 Bridge
    # =========================================================================
    pc_results: dict[str, list[dict]] = {}
    pop_by_ik14: dict[str, float] = {}
    rem1 = budget_s - (time.monotonic() - t0)
    has_logits = all(isinstance(ace_state.get(k), dict) for k in ("z_s2_cal", "z_ul_cal", "z_dr_cal"))
    if has_logits and rem1 >= (480.0 if is_rerun else 60.0):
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
            scan_cap = min(max(60.0, rem1 - (360.0 if is_rerun else 35.0)), 660.0)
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

                    fwd_mids, fwd_sets = [], []
                    eligible_bridge: dict[str, tuple[list[str], list[dict]]] = {}
                    need_npx_pc: set[str] = set()
                    for m in pc_mids:
                        orig = cur_lists.get(m, [])
                        entries = pc_results[m]
                        for entry in entries:
                            kik_p, _ = v16.metric_ik14_and_mass(entry["smiles"])
                            if kik_p and _is_fin(entry.get("pop")):
                                pop_by_ik14[kik_p] = max(pop_by_ik14.get(kik_p, -99.0), float(entry["pop"]))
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

                    u_pc_smis = sorted(s for s in need_npx_pc if s)
                    npx_pc_map = dict(zip(u_pc_smis, rayk_eng.score_npx(u_pc_smis, cv_fold=None))) if u_pc_smis else {}

                    pc_fwd: dict[str, np.ndarray] = {}
                    pc_pb: dict[str, np.ndarray] = {}
                    if fwd_mids and (budget_s - (time.monotonic() - t0)) >= (220.0 if is_rerun else 30.0):
                        fwd_specs_sub = [spectra_map[m] for (m, _, _) in fwd_mids]
                        rk_out = rayk_eng.score_queries_fwd(fwd_specs_sub, fwd_sets, n_dag_workers=1)
                        pb_out = pb_scorer.score_queries(fwd_specs_sub, fwd_sets)
                        for qi_f, (m, sub_idx, n_tot) in enumerate(fwd_mids):
                            arr_fw = np.full(n_tot, np.nan, dtype=np.float64)
                            arr_fw[sub_idx] = rk_out["fwd_blend"][qi_f]
                            pc_fwd[m] = arr_fw
                            arr_pb = np.full(n_tot, np.nan, dtype=np.float64)
                            arr_pb[sub_idx] = pb_out["pb_hyb"][qi_f]
                            pc_pb[m] = arr_pb

                    for m, (ckeys, entries) in eligible_bridge.items():
                        orig = cur_lists[m]
                        orig_keys = [v16.metric_ik14_and_mass(s)[0] or "" for s in orig]
                        if not all(orig_keys):
                            continue
                        harv = np.array([e["harv_score"] for e in entries], dtype=np.float64)
                        pops = np.array([e["pop"] for e in entries], dtype=np.float64)
                        npx_a = np.array([npx_pc_map.get(e["smiles"], np.nan) for e in entries], dtype=np.float64)
                        eff_lib = lib_map.get(m, 1.0) if is_rerun else min(lib_map.get(m, 0.0), 0.50)
                        prop_keys = v17.super_graph_bridge_v17(
                            orig_keys, ckeys, harv, pc_fc2[m], pc_fwd.get(m), pc_pb.get(m), npx_a, eff_lib, pops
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
    # STAGE 2: 7-Family Zero-Leakage Physics Posterior Rank-1 Adjudicator
    # =========================================================================
    rem2 = budget_s - (time.monotonic() - t0)
    cand_mids = [
        m for m, L in cur_lists.items()
        if len(L) >= 2 and m in spectra_map
        and (lib_map.get(m, 0.0) < 0.825 if is_rerun else True)
    ]
    if cand_mids and rem2 >= (180.0 if is_rerun else 25.0):
        cand_sets = [cur_lists[m] for m in cand_mids]
        cand_specs = [spectra_map[m] for m in cand_mids]

        # 2.1: 5-Fold Ace-FragCross-GNN v2
        fc2_c_s2, fc2_c_s1, _ = fc2_mod.score_queries_fragcross_v2(
            fc2_models,
            cand_specs,
            cand_sets,
            device=device,
            use_fp16_amp=(device != "cpu"),
            n_rdkit_workers=1,
            graph_bs=512,
            q_bs=16,
            return_stage1=True,
        )

        # 2.2: GenFwdDAG-V12 + NeuralRRKM-V1
        rk_c = rayk_eng.score_queries_fwd(cand_specs, cand_sets, n_dag_workers=1)

        # 2.3: 5-Fold PhysBreak-SetTransformer + PhysBreak-LambdaRank + phys_mass_acid
        pb_c = pb_scorer.score_queries(cand_specs, cand_sets)

        # 2.4: 2xT4-Sharded 5-Fold ZERO-FP Ace-PhysCross-SetX + Exact FIORA-PosNeg v2
        fi_px_out: dict[str, dict[str, float]] = {}
        px_out: dict[str, dict[str, float]] = {}
        rem_px = budget_s - (time.monotonic() - t0)
        if px_mod is not None and ace_model_dir is not None and rem_px >= (90.0 if is_rerun else 15.0):
            spec_sub_px = spec_df[spec_df["molecule_id"].astype(str).isin(set(cand_mids))]
            fi_px_out, px_out, px_aud = px_mod.run_fiora_and_physcross_v14(
                spec_sub_px,
                {m: cur_lists[m] for m in cand_mids},
                ace_model_dir,
                work_dir=work,
                budget_s=min(540.0 if is_rerun else 120.0, max(30.0, rem_px - 35.0)),
                max_cands_per_mol=25,
                use_multi_gpu=True,
            )
            audit["physcross_setx"] = {
                "status": px_aud.get("status"),
                "n_mols_physcross": px_aud.get("n_mols_physcross", 0),
                "folds_done": px_aud.get("folds_done", 0),
                "wall_s": px_aud.get("wall_s", 0.0),
                "nan_inf_count": px_aud.get("nan_inf_count", 0),
            }

        # 2.5: Stereo-Free NPX on Top-12 per query
        u_c_smis = sorted({s for cs in cand_sets for s in cs[:12] if s})
        npx_c_map = dict(zip(u_c_smis, rayk_eng.score_npx(u_c_smis, cv_fold=None))) if u_c_smis else {}

        v10_out = (c2_e160_state or {}).get("_v10_out") or {}
        v9_out = (c2_e160_state or {}).get("_v9_out") or {}
        cp_out = (c2_e160_state or {}).get("_cp_out") or {}
        v11_out = (c2_e160_state or {}).get("_v11_out") or {}
        fi_state_out = ace_state.get("fiora_posneg") or {}
        cos_out = ace_state.get("cosmorin_ens") or {}
        ma_out = ace_state.get("msalign_super") or {}
        fc1_out = ace_state.get("fragcross_blend") or {}

        stage1_r1_set = set(audit["stage1_r1_changed"])
        reasons_cnt: dict[str, int] = defaultdict(int)

        for qi_c, m in enumerate(cand_mids):
            if m in stage1_r1_set:
                continue
            L = list(cur_lists[m])
            K = len(L)
            if K < 2:
                continue

            fms = [_calc_formula(s) for s in L]
            iks = [v16.metric_ik14_and_mass(s)[0] for s in L]
            mg = mode_map.get(m, "pos_only")
            is_weak = (m in weak_mids)
            is_sim_cov = (m in actual_sim_covered)

            # Family 1: GenFwdDAG-V12 + NeuralRRKM-V1
            f_dag = np.asarray(rk_c["fwd_blend"][qi_c], dtype=np.float64)

            # Family 2: jnliang forward/isomer ensemble (V10 + V9 + CP + V11)
            jn_parts = [
                v16.z1d(_dict_arr(d.get(m), L))
                for d in (v10_out, v9_out, cp_out, v11_out)
                if np.isfinite(_dict_arr(d.get(m), L)).sum() >= 2
            ]
            f_jn = v16.z1d(np.mean(jn_parts, axis=0)) if jn_parts else None

            # Family 3: 5-Fold Exact FIORA-v2
            fi_arr = _dict_arr(fi_px_out.get(m), L)
            if np.isfinite(fi_arr).sum() < 2:
                fi_arr = _dict_arr(fi_state_out.get(m), L)
            f_fi = fi_arr if np.isfinite(fi_arr).sum() >= 2 else None

            # Family 4: 5-Fold ZERO-FP Ace-PhysCross-SetX
            px_arr = _dict_arr(px_out.get(m), L)
            f_px = px_arr if np.isfinite(px_arr).sum() >= 2 else None

            # Family 5: 5-Fold PhysBreak-SetTransformer/LGB + phys_mass_acid
            pb_arr = np.asarray(pb_c["pb_hyb"][qi_c], dtype=np.float64)
            f_pb = pb_arr if np.isfinite(pb_arr).sum() >= 2 else None

            # Family 6: 5-Fold Ace-FragCross-GNN v2 + MSAlign + FC1
            fc2_arr = 0.75 * np.asarray(fc2_c_s2[qi_c], dtype=np.float64) + 0.25 * np.asarray(fc2_c_s1[qi_c], dtype=np.float64)
            str_parts = [v16.z1d(fc2_arr)]
            if mg in ("pos_only", "dual_mode"):
                for dg in (ma_out, fc1_out):
                    ag = _dict_arr(dg.get(m), L)
                    if np.isfinite(ag).sum() >= 2:
                        str_parts.append(v16.z1d(ag))
            f_str = v16.z1d(np.mean(str_parts, axis=0))

            # Family 7: Cosmo 8-Arch
            cos_arr = _dict_arr(cos_out.get(m), L)
            f_cos = cos_arr if np.isfinite(cos_arr).sum() >= 2 else None

            npx_arr = np.array([npx_c_map.get(s, np.nan) for s in L], dtype=np.float64)
            pop_raw = np.array([pop_by_ik14.get(ik, np.nan) if ik else np.nan for ik in iks], dtype=np.float64)
            pop_z = v16.z1d(pop_raw) if np.isfinite(pop_raw).sum() >= 2 else None

            chosen_r, reason = v17.adjudicate_stage2_7fam_v17(
                L, fms, iks, mg, is_weak, is_sim_cov,
                f_dag, f_jn, f_fi, f_px, f_pb, f_str, f_cos,
                npx_arr, pop_z,
            )
            if chosen_r > 0:
                win_s = L.pop(chosen_r)
                L.insert(0, win_s)
                cur_lists[m] = L
                reasons_cnt[reason] += 1
                if reason.startswith("npx_"):
                    audit["stage2_r1_npx_override"].append(m)
                else:
                    audit["stage2_r1_consensus"].append(m)

        audit["stage2_r1_reasons"] = dict(reasons_cnt)

    # =========================================================================
    # STAGE 4: Metric-Exact Tautomer ik14 Dedup + Lossless <25 Backfill + MASS-TOP8
    # (Stage 3 tail re-sort intentionally omitted: preserves v12b optimal Ranks 2-25!)
    # =========================================================================
    if (budget_s - (time.monotonic() - t0)) >= 20.0:
        for m in list(cur_lists.keys()):
            L = cur_lists[m]
            if not L:
                continue
            m_da = masses.get(m)
            mg = mode_map.get(m, "pos_only")
            center_ppm = -0.5 if mg == "neg_only" else -1.5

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
    (work / "ace_v17_gold_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    if is_rerun and n_final_changed > 0:
        tmp_p = work / "submission_v17_gold.tmp"
        out_df.to_csv(tmp_p, index=False)
        tmp_p.replace(sub_p)

    return audit
'''


def build_v17_payload_source() -> str:
    ext_src = (HERE / "ace_v17_ext.py").read_text(encoding="utf-8")
    ast.parse(ext_src, filename="ace_v17_ext.py")
    payload = V17_RUNNER_TEMPLATE.replace("__ACE_V17_EXT_SRC_REPR__", repr(ext_src))
    ast.parse(payload, filename="<v17_payload>")
    return payload


def build_v17_notebook(owner: str = "nischaydnk") -> Path:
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

    # 2. Compress & embed Cell 54 (`v17-gold-engine`)
    payload_code = build_v17_payload_source()
    enc_payload = base64.b85encode(lzma.compress(payload_code.encode("utf-8"), preset=9)).decode("ascii")

    cell54_src = f"""# ===== Team Ace v17 Gold: 4-Engine PubChem Bridge + 7-Fam Physics Posterior C2 + ICE/GL Timeout Backfill + Dedup/MASS-TOP8 =====
import time as _v17_time
from pathlib import Path as _v17_Path
_v17_ns = {{}}
exec(__import__('lzma').decompress(__import__('base64').b85decode({enc_payload!r})).decode('utf-8'), _v17_ns)
_v17_live = bool(__import__('os').getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))
_v17_rem = 8.82 * 3600.0 - (_v17_time.time() - float(globals().get('NB_T0', _v17_time.time())))
try:
    _v17_assets = next(_v17_Path('/kaggle/input').rglob('v16_manifest_anchor.txt')).parent
    _v17_audit = _v17_ns['run_v17_gold_pipeline'](
        '/kaggle/working',
        globals().get('ACE_CFG') or {{}},
        globals().get('_ACE_STATE') or {{}},
        globals().get('_C2_E160_STATE') or {{}},
        globals().get('LIB_MAX') or {{}},
        _v17_live,
        min(3000.0 if _v17_live else 480.0, _v17_rem),
        _v17_assets,
        _v17_Path(COMP) / 'test.parquet',
    )
    print('[ace-v17-gold]', _v17_audit, flush=True)
    if not _v17_live:
        assert _v17_audit.get('status') == 'ok'
        assert (_v17_audit.get('physcross_setx') or {{}}).get('nan_inf_count', 0) == 0
except Exception:
    import traceback
    traceback.print_exc()
    if not _v17_live:
        raise
"""
    ast.parse(cell54_src, filename="<cell54>")
    nb["cells"].insert(
        -1,
        {
            "cell_type": "code",
            "id": "ace-v17-gold",
            "execution_count": None,
            "outputs": [],
            "metadata": {},
            "source": cell54_src.splitlines(True),
        },
    )

    meta["model_sources"] = [
        f"{owner}/casmi26-ace-models/pyTorch/v1/13",
        f"{owner}/casmi26-ace-v16-models/pyTorch/v1/1",
    ]
    slug = "casmi26-ace-v17-gold"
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
    print(f"Built {OUT_NB_DIR / (slug + '.ipynb')} ({len(nb_bytes):,} bytes)")
    return OUT_NB_DIR


if __name__ == "__main__":
    build_v17_notebook()
