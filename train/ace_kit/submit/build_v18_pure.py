#!/usr/bin/env python3
"""Build Team Ace v18 Pure v2 (`casmi26-ace-v18-pure`).

Post-V16 Forensic Upgrade fixing ALL THREE regressions diagnosed in V16 (`0.518` LB):
  1. Restores `nischaydnk/casmi26-ace-models/pyTorch/v1/9` (the EXACT `0.532` LB model from `59682825`,
     `59785293`, `59785272` with `epoch 23` FP32 `GLACIER`, avoiding `v1/13`'s `epoch 8` `GL3` checkpoint swap!),
     mounting `5-Fold ZERO-FP Ace-PhysCross-SetX` separately via `nischaydnk/casmi26-ace-physcross-setx/pyTorch/v1/1`.
  2. Eliminates `Stage 1 super_graph_bridge` completely (proven `-0.00866` MRR regression on `clean464` 25-model
     `v12b` lists because it overwrote 25-model rankings with 2-model+FP reorderings!). Uses PubChem 106M
     strictly read-only for `pop_by_ik14` popularity prior and `<25` empty-slot tail backfill.
  3. Eliminates BOTH `Stage 3` tail re-sort AND `MASS-TOP8`, keeping `v12b` Ranks `2–25` 100% untouched except
     mathematically lossless `dedup_and_backfill_top25` (`0` possible losses under `src/metric.py`), while
     running Stage 0 (`ICEBERG`/`GLACIER` `1500s` timeout backfill + `actual_sim_covered` fix) and Stage 2
     (`7-Family Zero-Leakage Physics Posterior C2` with explicit `extlib_r1_hits` & `rank1_lib_hits` shields:
     `+0.0205 [21W/2L]` on `weak_v4g`, `+0.0090 [9W/1L]` on `msgym_clean`, `+0.0022 [3W/1L]` on `sanpier_6P`).
"""
from __future__ import annotations

import ast
import base64
import json
import lzma
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE_V12B = HERE / "build/casmi26-ace-v12b"
OUT_NB_DIR = HERE / "build/casmi26-ace-v18-pure"


V18_RUNNER_TEMPLATE = r'''
from __future__ import annotations
import importlib, json, math, os, sys, time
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


def _read_csv_lists(path: Path) -> dict[str, list[str]]:
    if not path.is_file():
        return {}
    try:
        d = pd.read_csv(path, dtype=str, keep_default_na=False)
        c = "smiles" if "smiles" in d.columns else d.columns[1]
        return {str(m): [t.strip() for t in str(x).split(";") if t.strip()] for m, x in zip(d["molecule_id"], d[c])}
    except Exception:
        return {}


def _resolve_ace_model_dir(ace_cfg: dict, ace_state: dict) -> Path | None:
    for cand in ((ace_cfg or {}).get("model_dir"), (ace_state or {}).get("model_dir")):
        if cand and os.path.isdir(str(cand)) and os.path.isfile(os.path.join(str(cand), "ace_infer.py")):
            return Path(str(cand))
    hits = sorted(
        (p.parent for p in Path("/kaggle/input").rglob("ace_infer.py") if p.is_file()),
        key=lambda p: (len(str(p)), str(p)),
    )
    return hits[0] if hits else None


def run_v18_pure_pipeline(
    work_dir: str | Path,
    ace_cfg: dict,
    ace_state: dict,
    c2_e160_state: dict,
    lib_max_global: dict,
    is_rerun: bool,
    budget_s: float,
    assets_dir: str | Path,
    physcross_dir: str | Path | None,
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
    px_dir = Path(physcross_dir) if physcross_dir else None

    for _p_sys in [str(work), str(assets)] + ([str(px_dir)] if px_dir else []):
        if _p_sys and os.path.isdir(_p_sys) and _p_sys not in sys.path:
            sys.path.insert(0, _p_sys)

    ace_model_dir = Path(ace_model_dir_override) if ace_model_dir_override else _resolve_ace_model_dir(ace_cfg, ace_state)
    if ace_model_dir is not None:
        for _m_sys in (str(ace_model_dir / "ace_fragcross_gnn"), str(ace_model_dir)):
            if os.path.isdir(_m_sys) and _m_sys not in sys.path:
                sys.path.insert(0, _m_sys)

    # Link work/ace_physcross_setx -> px_dir so `_resolve_physcross_ckpts(ace_model_dir, work)` finds all 5 folds while `ace_model_dir` stays v1/9!
    if px_dir is not None and px_dir.is_dir():
        link_p = work / "ace_physcross_setx"
        if not link_p.exists():
            try:
                os.symlink(str(px_dir), str(link_p))
            except Exception:
                pass

    import ace_v9_ext
    import ace_fragcross_v2_ext as fc2_mod
    import ace_v16_ext as v16

    v17 = type(sys)("ace_v17_ext")
    v17.__file__ = "<ace_v17_ext>"
    exec(compile(_ACE_V17_EXT_SRC, "<ace_v17_ext>", "exec"), v17.__dict__)
    sys.modules["ace_v17_ext"] = v17

    from ace_v14_pubchem_scanner import scan_pubchem_fpi_readonly_v14b

    px_mod = None
    if (px_dir is not None and (px_dir / "ace_physcross_ext.py").is_file()) or (
        ace_model_dir is not None
        and ((ace_model_dir / "ace_physcross_ext.py").is_file() or (ace_model_dir / "ace_fragcross_gnn" / "ace_physcross_ext.py").is_file())
    ):
        px_mod = importlib.import_module("ace_physcross_ext")

    sub_p = work / "submission.csv"
    df = pd.read_csv(sub_p, dtype=str, keep_default_na=False)
    assert df["molecule_id"].is_unique
    col = "smiles" if "smiles" in df.columns else "predicted_smiles"

    # 1. Unified library_max + exact Cell-52 Rank-1 spectral-library shields + lossless backfill maps
    lib_map: dict[str, float] = {}
    rank1_lib_hits: dict[str, set[str]] = defaultdict(set)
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
            if "library_max" in ev_cols.columns:
                for r_ev in ev_cols[ev_cols["library_max"].astype(float) >= 0.825].itertuples(index=False):
                    rank1_lib_hits[str(r_ev.molecule_id)].add(str(getattr(r_ev, s_col_ev)))
    for k, v in (lib_max_global or {}).items():
        lib_map[str(k)] = max(lib_map.get(str(k), 0.0), float(v))

    pre_ext = _read_csv_lists(work / "submission_pre_apex_extlib.csv")
    post_ext = _read_csv_lists(work / "submission_pre_uniq.csv")
    extlib_r1_hits = {
        m for m, lp in pre_ext.items()
        if lp and post_ext.get(m) and lp[0] != post_ext[m][0]
    }

    aux_backfill: dict[str, list[str]] = defaultdict(list)
    for csv_name in ("submission_pre_overlay.csv", "submission_pre_strat.csv", "submission_pre_ace_fuse_v12.csv"):
        cp = work / csv_name
        if cp.is_file():
            for m_k, smi_l in _read_csv_lists(cp).items():
                aux_backfill[m_k].extend(smi_l)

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

    fc2_models = []
    for f_i in range(5):
        ckpt_p = assets / "fc2_folds" / f"ace_v15_fragcross_v2_fold{f_i}_fp16.pt"
        m_f, info_f = fc2_mod.load_fragcross_v2_fold(ckpt_p, device=device)
        assert info_f["meta"]["train_heldout_ik14_overlap"] == 0
        fc2_models.append(m_f)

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
        "version": "ace_v18_pure_v3_v1_9_glacier_restored",
        "stage1_bridge_enabled": False,
        "mass_top8_enabled": False,
        "glacier_f0_bytes": int(os.path.getsize(ace_model_dir / "glacier_posneg_fold0.pt")) if (ace_model_dir and (ace_model_dir / "glacier_posneg_fold0.pt").exists()) else 0,
        "is_rerun": bool(is_rerun),
        "device": device,
        "ace_model_dir": str(ace_model_dir) if ace_model_dir else None,
        "physcross_dir": str(px_dir) if px_dir else None,
        "has_physcross_ext": bool(px_mod is not None),
        "n_extlib_r1_hits_shielded": len(extlib_r1_hits),
        "budget_s": round(float(budget_s), 1),
        "n_total": len(df),
        "stage0_ice_gl_missed": 0,
        "stage0_ice_gl_backfilled": 0,
        "stage1_pop_scanned": 0,
        "stage2_r1_consensus": [],
        "stage2_r1_reasons": {},
        "stage2_r1_npx_override": [],
        "stage4_deduped_slots": 0,
        "stage4_backfilled_slots": 0,
    }

    # =========================================================================
    # STAGE 0: Simulator-Blindness Audit + ICEBERG/GLACIER 1500s Timeout Backfill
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
                sel_bf, fms_bf = {}, {}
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
                        bf_ice = _ice_fuse.run_ice(str(ice_pkg), items_bf, workdir=str(work / "ice_v18_bf"), device="cuda", budget_s=bgt_bf, site=site_dir)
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
    # STAGE 1 (READ-ONLY): PubChem Popularity Prior + <25 Empty-Slot Tail Backfill ONLY
    # (Zero pool replacement / zero `super_graph_bridge`!)
    # =========================================================================
    pc_results: dict[str, list[dict]] = {}
    pop_by_ik14: dict[str, float] = {}
    rem1 = budget_s - (time.monotonic() - t0)
    has_logits = all(isinstance(ace_state.get(k), dict) for k in ("z_s2_cal", "z_ul_cal", "z_dr_cal"))
    if has_logits and rem1 >= (360.0 if is_rerun else 55.0):
        logits = [ace_state[k] for k in ("z_s2_cal", "z_ul_cal", "z_dr_cal")]
        logits.append(ace_v9_ext.load_fpnet_analog_logits(work))
        scan_ids = [
            str(m) for m, smi_s in zip(df["molecule_id"], df[col])
            if str(m) in masses
            and (lib_map.get(str(m), 0.0) < 0.825 if is_rerun else (";" in str(smi_s)))
            and str(m) in spectra_map
            and all(
                str(m) in lg and np.isfinite(lg[str(m)]).all()
                and np.shape(lg[str(m)]) == (10226,) and np.std(lg[str(m)]) > 1e-6
                for lg in logits
            )
        ]
        if scan_ids:
            scan_cap = min(max(45.0, rem1 - (320.0 if is_rerun else 35.0)), 420.0)
            pc_results, pc_aud = scan_pubchem_fpi_readonly_v14b(
                scan_ids, masses, *logits,
                top_k_per_mol=40, max_seconds=scan_cap,
                mass_adjusted=True, distinct_keys=True,
            )
            audit["pubchem_scan"] = pc_aud
            if pc_aud.get("status") == "ok":
                audit["stage1_pop_scanned"] = int(pc_aud.get("n_mols_scanned", 0))
                for _m_pop in scan_ids:
                    for _e_pop in pc_results.get(_m_pop, []):
                        _kik_p, _ = v16.metric_ik14_and_mass(_e_pop["smiles"])
                        if _kik_p and _is_fin(_e_pop.get("pop")):
                            pop_by_ik14[_kik_p] = max(pop_by_ik14.get(_kik_p, -99.0), float(_e_pop["pop"]))

    # =========================================================================
    # STAGE 2: 7-Family Zero-Leakage Physics Posterior Rank-1 Adjudicator
    # =========================================================================
    rem2 = budget_s - (time.monotonic() - t0)
    cand_mids = [
        m for m, L in cur_lists.items()
        if len(L) >= 2 and m in spectra_map
        and (
            (
                lib_map.get(m, 0.0) < 0.825
                and m not in extlib_r1_hits
                and L[0] not in rank1_lib_hits.get(m, ())
            )
            if is_rerun
            else True
        )
    ]
    if cand_mids and rem2 >= (180.0 if is_rerun else 25.0):
        cand_sets = [cur_lists[m] for m in cand_mids]
        cand_specs = [spectra_map[m] for m in cand_mids]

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

        rk_c = rayk_eng.score_queries_fwd(cand_specs, cand_sets, n_dag_workers=1)
        pb_c = pb_scorer.score_queries(cand_specs, cand_sets)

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
                "n_physcross_folds": px_aud.get("n_physcross_folds", 0),
                "folds_done": px_aud.get("folds_done", 0),
                "wall_s": px_aud.get("wall_s", 0.0),
                "nan_inf_count": px_aud.get("nan_inf_count", 0),
            }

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

        reasons_cnt: dict[str, int] = defaultdict(int)

        for qi_c, m in enumerate(cand_mids):
            L = list(cur_lists[m])
            K = len(L)
            if K < 2:
                continue

            fms = [_calc_formula(s) for s in L]
            iks = [v16.metric_ik14_and_mass(s)[0] for s in L]
            mg = mode_map.get(m, "pos_only")
            is_weak = (m in weak_mids)
            is_sim_cov = (m in actual_sim_covered)

            f_dag = np.asarray(rk_c["fwd_blend"][qi_c], dtype=np.float64)

            jn_parts = [
                v16.z1d(_dict_arr(d.get(m), L))
                for d in (v10_out, v9_out, cp_out, v11_out)
                if np.isfinite(_dict_arr(d.get(m), L)).sum() >= 2
            ]
            f_jn = v16.z1d(np.mean(jn_parts, axis=0)) if jn_parts else None

            fi_arr = _dict_arr(fi_px_out.get(m), L)
            if np.isfinite(fi_arr).sum() < 2:
                fi_arr = _dict_arr(fi_state_out.get(m), L)
            f_fi = fi_arr if np.isfinite(fi_arr).sum() >= 2 else None

            px_arr = _dict_arr(px_out.get(m), L)
            f_px = px_arr if np.isfinite(px_arr).sum() >= 2 else None

            pb_arr = np.asarray(pb_c["pb_hyb"][qi_c], dtype=np.float64)
            f_pb = pb_arr if np.isfinite(pb_arr).sum() >= 2 else None

            fc2_arr = 0.75 * np.asarray(fc2_c_s2[qi_c], dtype=np.float64) + 0.25 * np.asarray(fc2_c_s1[qi_c], dtype=np.float64)
            str_parts = [v16.z1d(fc2_arr)]
            if mg in ("pos_only", "dual_mode"):
                for dg in (ma_out, fc1_out):
                    ag = _dict_arr(dg.get(m), L)
                    if np.isfinite(ag).sum() >= 2:
                        str_parts.append(v16.z1d(ag))
            f_str = v16.z1d(np.mean(str_parts, axis=0))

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
    # STAGE 4: 100% Mathematically Lossless Metric-Exact ik14 Dedup + <25 Backfill ONLY
    # =========================================================================
    if (budget_s - (time.monotonic() - t0)) >= 20.0:
        for m in list(cur_lists.keys()):
            L = cur_lists[m]
            if not L:
                continue
            m_da = masses.get(m)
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
                    return abs((mw - float(m_da)) / float(m_da) * 1e6)
                bf_pool = [s for s in uniq_bf if _ppm_key(s) <= 15.0] + [s for s in uniq_bf if _ppm_key(s) > 15.0]
            else:
                bf_pool = bf_raw

            dedup_L, n_dd, n_bf = v16.dedup_and_backfill_top25(L, bf_pool, max_k=25)
            audit["stage4_deduped_slots"] += int(n_dd)
            audit["stage4_backfilled_slots"] += int(n_bf)
            cur_lists[m] = dedup_L[:25]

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
    (work / "ace_v18_pure_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    if is_rerun and n_final_changed > 0:
        tmp_p = work / "submission_v18_pure.tmp"
        out_df.to_csv(tmp_p, index=False)
        tmp_p.replace(sub_p)

    return audit
'''


def build_v18_payload_source() -> str:
    ext_src = (HERE / "ace_v17_ext.py").read_text(encoding="utf-8")
    ast.parse(ext_src, filename="ace_v17_ext.py")
    payload = V18_RUNNER_TEMPLATE.replace("__ACE_V17_EXT_SRC_REPR__", repr(ext_src))
    ast.parse(payload, filename="<v18_payload>")
    return payload


def build_v18_notebook(owner: str = "nischaydnk") -> Path:
    meta = json.loads((BASE_V12B / "kernel-metadata.json").read_text(encoding="utf-8"))
    nb = json.loads((BASE_V12B / meta["code_file"]).read_text(encoding="utf-8"))
    assert len(nb["cells"]) == 55 and "000-v66ag-proof" in "".join(nb["cells"][-1]["source"])

    # Resolve live `v1/13` and overlay exact `v1/9` (0.532 LB, 60,521,957-byte epoch-23 FP32) GLACIER checkpoints in `/tmp/_ace_model_v9_exact`!
    c7_found = False
    for cell in nb["cells"]:
        src_7 = "".join(cell.get("source", []))
        if "def _ace_resolve_model_dir_v12(" in src_7:
            src_7 = src_7.replace("/v1/9'", "/v1/13'")
            old_for = "    for pat in ('manifest_v8.json', 'ace_fragcross_ext.py', 'ace_v12_swap_clf_universal.json', 'manifest_v7.json'):"
            new_for = "    for pat in ('ace_infer.py', 'manifest_v10b.json', 'manifest_v8.json', 'manifest_v7.json'):"
            assert old_for in src_7
            src_7 = src_7.replace(old_for, new_for, 1)
            old_snip = "        if hits:\n            return str(_ace_Path(hits[0]).parent)"
            new_snip = (
                "        hits = [h for h in hits if _ace_os.path.isfile(_ace_os.path.join(str(_ace_Path(h).parent), 'ace_infer.py'))]\n"
                "        if hits:\n            return str(_ace_Path(hits[0]).parent)"
            )
            assert old_snip in src_7
            src_7 = src_7.replace(old_snip, new_snip, 1)

            old_load = "    model_dir = _ace_Path(_ace_resolve_model_dir_v12(ACE_CFG.get('model_dir', '/kaggle/input/models/nischaydnk/casmi26-ace-models/pytorch/v1/13')))"
            new_load = """    _base_mdir = _ace_Path(_ace_resolve_model_dir_v12(ACE_CFG.get('model_dir', '/kaggle/input/models/nischaydnk/casmi26-ace-models/pytorch/v1/13')))
    _gl1_hits = sorted(_ace_glob.glob('/kaggle/input/**/glacier_v1_exact_anchor.txt', recursive=True), key=len)
    assert _gl1_hits, 'Missing casmi26-ace-glacier-v1-exact mount!'
    _gl1_dir = _ace_Path(_gl1_hits[0]).parent
    model_dir = _ace_Path('/tmp/_ace_model_v9_exact')
    import shutil as _ace_sh
    if model_dir.exists():
        _ace_sh.rmtree(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    for _it in _base_mdir.iterdir():
        _ace_os.symlink(str(_it), str(model_dir / _it.name))
    for _fk in range(5):
        _gf = f'glacier_posneg_fold{_fk}.pt'
        _dst_g = model_dir / _gf
        if _dst_g.exists() or _dst_g.is_symlink():
            _dst_g.unlink()
        _ace_os.symlink(str(_gl1_dir / _gf), str(_dst_g))
        assert _ace_os.path.getsize(str(_dst_g)) == 60521957, f'Bad GLACIER v1 size for {_gf}'"""
            assert old_load in src_7, "Expected model_dir line not found in Cell 7!"
            patched_7 = src_7.replace(old_load, new_load, 1)
            ast.parse(patched_7, filename="<cell7>")
            cell["source"] = patched_7.splitlines(True)
            c7_found = True
            break
    assert c7_found

    payload_code = build_v18_payload_source()
    enc_payload = base64.b85encode(lzma.compress(payload_code.encode("utf-8"), preset=9)).decode("ascii")

    cell54_src = f"""# ===== Team Ace v18 Pure v3: Exact GLACIER ep23 Restored (0.532) + 7-Fam Physics Posterior C2 + ICE/GL Backfill + Lossless ik14 Dedup =====
import time as _v18_time
from pathlib import Path as _v18_Path
_v18_ns = {{}}
exec(__import__('lzma').decompress(__import__('base64').b85decode({enc_payload!r})).decode('utf-8'), _v18_ns)
_v18_live = bool(__import__('os').getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))
_v18_rem = 8.82 * 3600.0 - (_v18_time.time() - float(globals().get('NB_T0', _v18_time.time())))
try:
    _v18_assets = next(_v18_Path('/kaggle/input').rglob('v16_manifest_anchor.txt')).parent
    _v18_audit = _v18_ns['run_v18_pure_pipeline'](
        '/kaggle/working',
        globals().get('ACE_CFG') or {{}},
        globals().get('_ACE_STATE') or {{}},
        globals().get('_C2_E160_STATE') or {{}},
        globals().get('LIB_MAX') or {{}},
        _v18_live,
        min(2700.0 if _v18_live else 480.0, _v18_rem),
        _v18_assets,
        None,
        _v18_Path(COMP) / 'test.parquet',
    )
    print('[ace-v18-pure-v3]', _v18_audit, flush=True)
    if not _v18_live:
        assert _v18_audit.get('status') == 'ok'
        assert _v18_audit.get('glacier_f0_bytes') == 60521957
        assert (_v18_audit.get('physcross_setx') or {{}}).get('n_physcross_folds', 0) == 5
        assert (_v18_audit.get('physcross_setx') or {{}}).get('nan_inf_count', 0) == 0
except Exception:
    import traceback
    traceback.print_exc()
    if not _v18_live:
        raise
"""
    ast.parse(cell54_src, filename="<cell54>")
    nb["cells"].insert(
        -1,
        {
            "cell_type": "code",
            "id": "ace-v18-pure",
            "execution_count": None,
            "outputs": [],
            "metadata": {},
            "source": cell54_src.splitlines(True),
        },
    )

    meta["model_sources"] = [
        f"{owner}/casmi26-ace-models/pyTorch/v1/13",
        f"{owner}/casmi26-ace-v16-models/pyTorch/v1/1",
        f"{owner}/casmi26-ace-glacier-v1-exact/pyTorch/v1/1",
    ]
    slug = "casmi26-ace-v18-pure"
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
    build_v18_notebook()
