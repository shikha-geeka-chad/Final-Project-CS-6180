#!/usr/bin/env python3
"""Build Team Ace v14 (`casmi26-ace-v14-gold`) Kaggle Submission Notebook.

Fixes ALL 4 Confirmed `v9-v12b` Bugs & Integrates ALL Proven `0.550+` Levers:
  1. Preserves 100% of verified `sanpier-0531` foundation (`v4g` Cell 34, `e160` Cell 37, `STRAT` Cell 39
     100% byte-identical, Cut #3 `VT0 ONLY_MIDS`, `ExtLib-Mega` OFF).
  2. Skips `library_max >= 0.80` molecules BEFORE heavy GPU Stage-3 scoring on rerun (~25-30% faster!).
  3. Breaks Stage-1 PubChem 106M + `VT0` 47.7M + `e004` `base_tail` Keyholes:
     - Read-only 4-Way PubChem 106M `FingerprintIndex` scan + `e004`/`pc_lists`/`vt_lists`/`analog_cands`
       -> Stage-2 `Ace-MSAlign+ Super` (up to 120 cands) -> Unified Top-50 `S3_pool` (`poststrat[:25]` +
       Top-25 novel)!
     - Removes ALL hardcoded `[:25]` truncations in `Cosmorin 8-arch`, `Ace-MSAlign+`, `Ace-FragCross-GNN`,
       and `FIORA v2 + Ace-PhysCross-SetX`!
  4. Integrates 2 New Proven 0%-Leak 5-Fold Models (Model `v10`):
     - 5-fold FP16 `Ace-GLACIER-v3-HardContr` (`30.31 MB`/fold drop-in)
     - 5-fold FP16 ZERO-FP `Ace-PhysCross-SetX` (`6.56 MB`/fold, unified 2xT4 pass with exact `FIORA v2`!)
  5. Correct Stage Order & Bug-Free Fusion:
     - **C2 FIRST** (Calibrated Non-Library Rank-1 Unlock across Blind + Weak + Covered + PubChem/VT0 Keyhole,
       ZERO silent hard-blocks!)
     - **C1 SECOND** (Cross-Formula Ranks 2-25 `[0] + 1 + argsort(-sc[1:])`, gentle global `-np.log1p(ix) + 0.45*sig`,
       balanced 27-model orthogonal weights, `KEEP1=True` relative to C2!)
     - **D3 THIRD** (4-Family `MSNovelist v2+v3s1`, ZERO silent hard-blocks, adaptive `lock_k=15/5` + Rank-2 Tier-B!)

Does NOT push or submit anything to Kaggle automatically.
"""
from __future__ import annotations

import argparse
import ast
import base64
import copy
import json
import lzma
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import build_kaggle_notebook as _v5
import build_kaggle_notebook_v6 as _v6
import build_kaggle_notebook_v7 as _v7

DEFAULT_BASE_NB = _v5.DEFAULT_BASE_NB
DEFAULT_BASE_META = _v5.DEFAULT_BASE_META
DEFAULT_ACE_V14_EXT = SCRIPT_DIR / "ace_v14_ext.py"
DEFAULT_ACE_PX_EXT = SCRIPT_DIR / "ace_physcross_ext.py"
DEFAULT_CONFIG_V14 = SCRIPT_DIR / "v14_gold_config.json"


# ==============================================================================
# Ace v14 Bootstrap Cell (Pre-RDKit Safe + Model v10 Auto-Discovery + Offline HF)
# ==============================================================================
def _build_ace_v14_bootstrap_cell(cfg: dict[str, Any], ace_v14_ext_src: str, ace_px_ext_src: str) -> dict[str, Any]:
    ast.parse(ace_v14_ext_src, filename="ace_v14_ext.py")
    ast.parse(ace_px_ext_src, filename="ace_physcross_ext.py")

    rt = cfg.get("runtime_surgery") or {}
    assert not bool(rt.get("skip_e160_redundant_ice_gl", False)), "v14 HARD RULE: keep e160 untouched for STRAT parity!"
    assert not bool(rt.get("patch_v4g_pubchem_fpi", False)), "v14 HARD RULE: keep v4g untouched (readonly FPI runs post-STRAT)!"
    assert not bool((cfg.get("extlib_mega") or {}).get("enabled", False)), "v14 HARD RULE: extlib_mega MUST be disabled!"
    assert bool((cfg.get("fusion") or {}).get("cross_formula", True)), "v14 HARD RULE: cross_formula C1 MUST be True!"
    assert bool((cfg.get("fusion") or {}).get("keep1", True)), "v14 HARD RULE: C1 keep1 (relative to C2) MUST be True!"
    assert (cfg.get("swap") or {}).get("order") == "c2_before_c1", "v14 HARD RULE: C2 MUST run BEFORE C1!"
    assert (cfg.get("fusion") or {}).get("order") == "c1_after_c2", "v14 HARD RULE: C1 MUST run AFTER C2!"

    v14_bundle = {
        "ace_v14_ext.py": _v5._minify_python_for_embed(ace_v14_ext_src),
        "ace_physcross_ext.py": _v5._minify_python_for_embed(ace_px_ext_src),
    }
    bundle_bytes = json.dumps(v14_bundle, separators=(",", ":")).encode("utf-8")
    bundle_b85 = base64.b85encode(lzma.compress(bundle_bytes, preset=9)).decode("ascii")

    cfg_json = json.dumps(cfg, separators=(",", ":"), sort_keys=False)
    vt0_skip_flag = "1" if rt.get("patch_vt0_skip_restpos", True) else "0"
    s2_off = float((cfg.get("spec2fp_10226") or {}).get("logit_offset", 1.00))
    ul_off = float((cfg.get("ultrams_10226") or {}).get("logit_offset", 1.00))
    dr_off = float((cfg.get("dreams_10226") or {}).get("logit_offset", 1.00))

    src = f"""# ===== Team Ace v14 Bootstrap: Config + Model v10 Auto-Discovery + Offline HF + Embedded v14/PhysCross Ext =====
import base64 as _ace_b64, glob as _ace_glob, importlib as _ace_il, json as _ace_json, lzma as _ace_lz, os as _ace_os, sys as _ace_sys
from pathlib import Path as _ace_Path

_ace_os.environ['HF_HUB_OFFLINE'] = '1'
_ace_os.environ['TRANSFORMERS_OFFLINE'] = '1'
_ace_os.environ['TOKENIZERS_PARALLELISM'] = 'false'

ACE_CFG = _ace_json.loads(r'''{cfg_json}''')
_ACE_STATE = {{}}
_ACE_V14_BUNDLE_Z = {bundle_b85!r}


def _ace_resolve_model_dir_v14(cfg_dir):
    cands = [
        str(cfg_dir or ''),
        '/kaggle/input/models/nischaydnk/casmi26-ace-models/pytorch/v1/12',
        '/kaggle/input/casmi26-ace-models/pytorch/v1/12',
        '/kaggle/input/models/nischaydnk/casmi26-ace-models/pyTorch/v1/12',
        '/kaggle/input/casmi26-ace-models/pyTorch/v1/12',
        '/kaggle/input/models/nischaydnk/casmi26-ace-models/PyTorch/v1/12',
    ]
    for c in cands:
        if c and _ace_os.path.isfile(_ace_os.path.join(c, 'manifest_v10.json')):
            return c
    for pat in ('manifest_v10.json', 'ace_v13_physcross_setx_fold0_fp16.pt', 'manifest_v8.json'):
        hits = sorted(_ace_glob.glob(f'/kaggle/input/**/{{pat}}', recursive=True), key=len)
        if hits:
            p = _ace_Path(hits[0]).parent
            return str(p.parent if p.name in ('ace_physcross_setx', 'fold0') else p)
    return str(cfg_dir)


def _ace_load_modules_v14(work='/kaggle/working'):
    work_p = _ace_Path(work)
    work_p.mkdir(parents=True, exist_ok=True)
    model_dir = _ace_Path(_ace_resolve_model_dir_v14(ACE_CFG.get('model_dir', '/kaggle/input/models/nischaydnk/casmi26-ace-models/pytorch/v1/12')))
    ACE_CFG['model_dir'] = str(model_dir)
    _ace_os.environ['ACE_MODEL_DIR'] = str(model_dir)
    _ace_os.environ['ACE_WORK_DIR'] = str(work_p)
    _ace_os.environ['ACE_V5_PUBCHEM_FPI'] = '0'
    _ace_os.environ['ACE_V6_VT0_10226'] = '0'
    _ace_os.environ['ACE_V6_VT0_SKIP_RESTPOS'] = '{vt0_skip_flag}'
    _ace_os.environ['ACE_V6_S2_OFFSET'] = '{s2_off:.4f}'
    _ace_os.environ['ACE_V6_UL_OFFSET'] = '{ul_off:.4f}'
    _ace_os.environ['ACE_V7_DR_OFFSET'] = '{dr_off:.4f}'

    # Always write authoritative embedded ace_v14_ext.py & ace_physcross_ext.py to work_p first!
    v14_files = _ace_json.loads(_ace_lz.decompress(_ace_b64.b85decode(_ACE_V14_BUNDLE_Z)).decode('utf-8'))
    for fname, content in v14_files.items():
        (work_p / fname).write_text(content, encoding='utf-8')

    fc_dir = model_dir / 'ace_fragcross_gnn'
    if not fc_dir.is_dir():
        fc_tar = model_dir / 'ace_fragcross_gnn.tar'
        if fc_tar.is_file():
            import tarfile as _ace_tf
            with _ace_tf.open(str(fc_tar), 'r') as _tf:
                _tf.extractall(path=str(work_p))
            fc_dir = work_p / 'ace_fragcross_gnn'
    px_dir = model_dir / 'ace_physcross_setx'
    if not px_dir.is_dir():
        px_tar = model_dir / 'ace_physcross_setx.tar'
        if px_tar.is_file():
            import tarfile as _ace_tf
            with _ace_tf.open(str(px_tar), 'r') as _tf:
                _tf.extractall(path=str(work_p))
            px_dir = work_p / 'ace_physcross_setx'
    if not fc_dir.is_dir() and (model_dir / 'ace_fragcross_gnn.tar').is_file():
        import tarfile as _ace_tf
        with _ace_tf.open(str(model_dir / 'ace_fragcross_gnn.tar'), 'r') as _tf:
            _tf.extractall(path=str(work_p))
        fc_dir = work_p / 'ace_fragcross_gnn'
    px_dir = model_dir / 'ace_physcross_setx'
    if not px_dir.is_dir() and (model_dir / 'ace_physcross_setx.tar').is_file():
        import tarfile as _ace_tf
        with _ace_tf.open(str(model_dir / 'ace_physcross_setx.tar'), 'r') as _tf:
            _tf.extractall(path=str(work_p))
        px_dir = work_p / 'ace_physcross_setx'
    _pp_prev = _ace_os.environ.get('PYTHONPATH', '')
    _pp_parts = [p for p in [str(work_p), str(fc_dir), str(px_dir), str(model_dir)] + ([_pp_prev] if _pp_prev else []) if p and _ace_os.path.isdir(p)]
    _ace_os.environ['PYTHONPATH'] = ':'.join(dict.fromkeys(_pp_parts))

    for d in (str(model_dir), str(px_dir), str(fc_dir), str(work_p)):
        if d and _ace_os.path.isdir(d):
            if d in _ace_sys.path:
                _ace_sys.path.remove(d)
            _ace_sys.path.insert(0, d)

    import ace_infer
    ace_infer = _ace_il.reload(ace_infer)
    import ace_v6_ext
    ace_v6_ext = _ace_il.reload(ace_v6_ext)

    loaded = {{}}
    for _mname in ('ace_v7_ext', 'ace_v9_ext', 'ace_v10_ext', 'ace_v11_ext', 'ace_v12_ext', 'ace_v14_ext', 'ace_fragcross_ext', 'ace_physcross_ext'):
        try:
            loaded[_mname] = _ace_il.reload(_ace_il.import_module(_mname))
        except ModuleNotFoundError as _me:
            if 'rdkit' not in str(_me).lower():
                raise
            loaded[_mname] = None
    return ace_infer, ace_v6_ext, loaded


ace_infer, ace_v6_ext, _ace_loaded = _ace_load_modules_v14(str(globals().get('ROOT', '/kaggle/working')))
ace_v5_ext = ace_v6_ext
ace_v7_ext = _ace_loaded.get('ace_v7_ext')
ace_v9_ext = _ace_loaded.get('ace_v9_ext')
ace_v10_ext = _ace_loaded.get('ace_v10_ext')
ace_v11_ext = _ace_loaded.get('ace_v11_ext')
ace_v12_ext = _ace_loaded.get('ace_v12_ext')
ace_v14_ext = _ace_loaded.get('ace_v14_ext')
ace_fragcross_ext = _ace_loaded.get('ace_fragcross_ext')
ace_physcross_ext = _ace_loaded.get('ace_physcross_ext')
_cosmo_hits = sorted(_ace_glob.glob('/kaggle/input/**/em_fpformer_v1.pt', recursive=True), key=len)
_msal_ok = _ace_Path(ACE_CFG['model_dir'], 'ace_msalign', 'dreams_embedding_fp16.pt').is_file()
_fc_ok = _ace_Path(ACE_CFG['model_dir'], 'ace_fragcross_gnn', 'fold0', 'ace_fragcross_fold0_fp16.pt').is_file() or _ace_Path(ACE_CFG['model_dir'], 'ace_fragcross_gnn', 'ace_fragcross_fold0_fp16.pt').is_file()
_px_ok = _ace_Path(ACE_CFG['model_dir'], 'ace_physcross_setx', 'ace_v13_physcross_setx_fold0_fp16.pt').is_file()
_gl3_ok = _ace_Path(ACE_CFG['model_dir'], 'glacier_posneg_fold0.pt').is_file()
print(
    '[ace-v14] loaded from', ace_infer.__file__,
    '| tag=', ACE_CFG.get('version_tag'),
    '| model_dir=', ACE_CFG['model_dir'],
    '| cosmorin_dir=', (str(_ace_Path(_cosmo_hits[0]).parent) if _cosmo_hits else 'NOT_FOUND'),
    '| gl3=', _gl3_ok, '| px=', _px_ok, '| msalign=', _msal_ok, '| fragcross=', _fc_ok,
    '| order=C2->C1->D3 | cross_formula=', ACE_CFG['fusion'].get('cross_formula', True),
    '| w_log=', ACE_CFG['fusion'].get('w_log', 0.45),
    '| max_s3=', ACE_CFG['stage1_2_expansion'].get('max_s3_cands', 50),
    flush=True,
)
"""
    ast.parse(src, filename="ace_v14_bootstrap.py")
    return _v5._make_cell("code", src)


# ==============================================================================
# Post-STRAT Sync + Early lib>=0.80 Skip Cell
# ==============================================================================
def _build_poststrat_sync_cell_v14() -> dict[str, Any]:
    src = """# ===== Ace v14 Post-STRAT Sync + Early lib>=0.80 Skip (Saves ~25-30% GPU Time on Hidden Rerun!) =====
def _ace_sync_poststrat_cands_v14(work=None):
    import importlib, json, os, sys
    from pathlib import Path
    import pandas as pd

    work = str(work or globals().get('ROOT', '/kaggle/working'))
    is_rerun = bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))
    exp_cfg = ACE_CFG.get('stage1_2_expansion', {})
    lib_skip_tau = float(exp_cfg.get('lib_skip_tau', 0.80))

    md = str(ACE_CFG.get('model_dir', ''))
    fcd = os.path.join(md, 'ace_fragcross_gnn')
    _pp_prev = os.environ.get('PYTHONPATH', '')
    _pp_parts = [p for p in [work, fcd, md] + ([_pp_prev] if _pp_prev else []) if p and os.path.isdir(p)]
    os.environ['PYTHONPATH'] = ':'.join(dict.fromkeys(_pp_parts))

    for _d in (md, fcd, work):
        if _d and os.path.isdir(_d):
            if _d in sys.path:
                sys.path.remove(_d)
            sys.path.insert(0, _d)
    for _mn in ('ace_v7_ext', 'ace_v9_ext', 'ace_v10_ext', 'ace_v11_ext', 'ace_v12_ext', 'ace_v14_ext', 'ace_fragcross_ext', 'ace_physcross_ext'):
        if globals().get(_mn) is None:
            globals()[_mn] = importlib.reload(importlib.import_module(_mn))

    S = globals().get('_C2_E160_STATE')
    if not isinstance(S, dict):
        S = {}
        globals()['_C2_E160_STATE'] = S

    sub_p = Path(work) / 'submission.csv'
    sub = pd.read_csv(sub_p, dtype=str, keep_default_na=False)
    col = 'smiles' if 'smiles' in sub.columns else 'predicted_smiles'
    post_lists = {
        str(r.molecule_id): [t.strip() for t in str(getattr(r, col)).split(';') if t.strip()][:25]
        for r in sub.itertuples(index=False)
    }

    # Compute library_max EARLY so lib>=0.80 molecules are skipped BEFORE heavy GPU scoring on rerun!
    lib_map = {}
    ev_p = Path(work) / 'frozen_candidate_evidence.parquet'
    if ev_p.is_file():
        ev = pd.read_parquet(ev_p, columns=['molecule_id', 'library_max'])
        lib_map = {str(k): float(v) for k, v in ev.groupby('molecule_id')['library_max'].max().items()}
    lg = globals().get('LIB_MAX')
    if isinstance(lg, dict):
        for k, v in lg.items():
            lib_map[str(k)] = max(lib_map.get(str(k), 0.0), float(v))
    _ACE_STATE['lib_map'] = lib_map

    orig_fc = S.get('_fc_cands_by_mid') or {}
    orig_ice = S.get('_ice_cands_by_mid') or {}
    S['_e160_orig_fc_cands_by_mid'] = dict(orig_fc)
    S['_e160_orig_ice_cands_by_mid'] = dict(orig_ice)

    n_lib_skipped_early = 0
    if is_rerun:
        active_mids = []
        for m, L in post_lists.items():
            if len(L) < 2:
                continue
            if lib_skip_tau > 0.0 and float(lib_map.get(m, 0.0)) >= lib_skip_tau:
                n_lib_skipped_early += 1
                continue
            active_mids.append(m)
    else:
        smoke_keys = list(orig_fc.keys()) if orig_fc else list(post_lists.keys())[:12]
        active_mids = [str(m) for m in smoke_keys if len(post_lists.get(str(m)) or ()) >= 2]

    top25_active = {m: list(post_lists[m]) for m in active_mids}
    S['_fc_cands_by_mid'] = dict(top25_active)
    S['_ice_cands_by_mid'] = dict(top25_active)
    _ACE_STATE['top25_active'] = dict(top25_active)
    _ACE_STATE['active_mids'] = list(active_mids)
    _ACE_STATE['poststrat_lists'] = post_lists

    try:
        weak_mids = set(globals()['_weak_group'](work)) if callable(globals().get('_weak_group')) else set()
    except Exception:
        weak_mids = set()
    _ACE_STATE['weak_mids'] = weak_mids

    info = {
        'stage': 'ace_v14_poststrat_sync',
        'rerun': is_rerun,
        'n_total_mols': len(post_lists),
        'n_lib_skipped_early': n_lib_skipped_early,
        'n_active_mols': len(top25_active),
        'n_weak_active': sum(1 for m in top25_active if m in weak_mids),
        'n_nonweak_active': sum(1 for m in top25_active if m not in weak_mids),
    }
    print('[ace-v14-sync]', json.dumps(info), flush=True)
    return info


_ace_sync_poststrat_cands_v14()
"""
    return _v5._compress_code_cell(src, "Ace v14 Post-STRAT Sync + Early lib>=0.80 Skip")


# ==============================================================================
# Stage-1/2 Unified Pool Expansion + Ace-MSAlign+ Super (Top-120 -> Top-50 S3_pool)
# ==============================================================================
def _build_stage12_expansion_and_msalign_cell_v14() -> dict[str, Any]:
    src = """# ===== Ace v14 Stage-1/2 Unified Expansion (4-Way PubChem 106M + VT0 + e004 + Analog) + Ace-MSAlign+ Super -> Top-50 S3_pool =====
def _ace_run_stage12_and_msalign_v14(work=None):
    import gc, json, os, time, traceback
    from pathlib import Path
    import numpy as np
    import pandas as pd
    import torch

    t0 = time.time()
    work = str(work or globals().get('ROOT', '/kaggle/working'))
    is_rerun = bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))
    exp_cfg = ACE_CFG.get('stage1_2_expansion', {})
    ma_cfg = ACE_CFG.get('ace_msalign_super', {})
    el_h = (t0 - float(globals().get('NB_T0', t0))) / 3600.0

    ext6 = globals()['ace_v6_ext']
    ext14 = globals()['ace_v14_ext']
    S = globals().get('_C2_E160_STATE') or {}
    active_mids = list(_ACE_STATE.get('active_mids') or list((S.get('_fc_cands_by_mid') or {}).keys()))
    post_lists = _ACE_STATE.get('poststrat_lists') or {}

    comp = globals().get('COMP', None)
    if comp is not None and (Path(str(comp)) / 'test.parquet').is_file():
        test_pq = Path(str(comp)) / 'test.parquet'
    else:
        test_pq = sorted(
            [p for p in Path('/kaggle/input').rglob('test.parquet') if 'sample_submission' not in str(p)],
            key=lambda p: ('mass-spectra' not in str(p).lower(), len(str(p))),
        )[0]
    test_df = pd.read_parquet(str(test_pq))

    obs_mass = _ACE_STATE.get('mol_mass') or ext6.compute_query_mol_masses(test_df, apply_timstof_pos_efix=True)
    _ACE_STATE['mol_mass'] = obs_mass

    audit = {'stage': 'ace_v14_stage12_expand_and_msalign', 'status': 'init', 'rerun': is_rerun, 'session_h': round(el_h, 3)}
    try:
        z_s2_cal = _ACE_STATE.get('z_s2_cal') or {}
        z_ul_cal = _ACE_STATE.get('z_ul_cal') or {}
        z_dr_cal = _ACE_STATE.get('z_dr_cal') or {}

        if exp_cfg.get('enabled', True) and active_mids:
            fpi_max_s = float(exp_cfg.get('fpi_max_seconds_rerun', 210.0) if is_rerun else exp_cfg.get('fpi_max_seconds_commit', 35.0))
            s2_pool, prov_map, fp4_scores, pool_aud = ext14.build_unified_stage2_pool_v14(
                mids=active_mids,
                post_lists=post_lists,
                obs_mass_map=obs_mass,
                z_s2_cal=z_s2_cal, z_ul_cal=z_ul_cal, z_dr_cal=z_dr_cal,
                work_dir=work, model_dir=ACE_CFG['model_dir'],
                fpi_enabled=bool(exp_cfg.get('fpi_enabled', True)),
                fpi_top_k=int(exp_cfg.get('fpi_top_k', 40)),
                fpi_ppm=float(exp_cfg.get('fpi_ppm', 10.0)),
                fpi_pop_lam=float(exp_cfg.get('fpi_pop_lam', 0.15)),
                fpi_max_seconds=fpi_max_s,
                max_s2_cands=int(exp_cfg.get('max_s2_cands', 120)),
            )
            audit['pool_audit'] = pool_aud
        else:
            s2_pool = {m: list(post_lists.get(m) or [])[:25] for m in active_mids}
            prov_map = {m: {s: {'source': 'poststrat_top25', 'orig_rank': i, 'is_novel': False, 'pop': 0.0} for i, s in enumerate(L)} for m, L in s2_pool.items()}
            fp4_scores = {}

        _ACE_STATE['prov_map'] = prov_map
        _ACE_STATE['fp4_stage1'] = fp4_scores

        # Run Ace-MSAlign+ Super ONCE over full Stage-2 pool (up to 120 cands/mol — zero redundant Stage-3 rerun!)
        msal_sup = {}
        if ma_cfg.get('enabled', True) and (not is_rerun or el_h <= float(ma_cfg.get('start_max_h', 8.40))):
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            budget_s = float(ma_cfg.get('budget_s_rerun', 720.0) if is_rerun else ma_cfg.get('budget_s_commit', 240.0))
            abort_abs = float(globals().get('NB_T0', t0)) + float(ma_cfg.get('abort_h', 8.65)) * 3600.0 if is_rerun else None
            per_ch, msal_sup, ma_aud = ext14.score_ace_msalign_super_v14(
                test_df=test_df, cands_by_mid=s2_pool, model_dir=ACE_CFG['model_dir'], work_dir=work,
                device='cuda:0' if torch.cuda.is_available() else 'cpu',
                fp10226_cache=_ACE_STATE.get('fp10226_cache'),
                apply_timstof_pos_efix=bool(ma_cfg.get('apply_timstof_pos_efix', True)),
                max_cands_per_mol=int(ma_cfg.get('max_cands_per_mol', 120)),
                budget_s=budget_s, deadline_abs=abort_abs,
            )
            _ACE_STATE['msalign_channels'] = per_ch
            _ACE_STATE['msalign_super'] = msal_sup
            audit['msalign_audit'] = ma_aud
            if not is_rerun:
                assert ma_aud.get('n_folds_ace_msalign', 0) == 5, f'Expected 5/5 Ace-MSAlign+ folds: {ma_aud}'
                assert ma_aud.get('pretrained_ok', False), f'Expected pretrained MSAlign+: {ma_aud}'

        # Select unified Top-50 Stage-3 Pool (`poststrat[:25]` + Top-25 novel!)
        s3_pool, sel_aud = ext14.select_stage3_pool_v14(
            s2_pool=s2_pool, prov_map=prov_map, fp4_scores=fp4_scores, msalign_scores=msal_sup,
            max_s3_cands=int(exp_cfg.get('max_s3_cands', 50)),
            min_pc_slots=int(exp_cfg.get('min_pc_slots', 8)),
            min_vt_slots=int(exp_cfg.get('min_vt_slots', 4)),
        )
        _ACE_STATE['s3_pool'] = s3_pool
        S['_fc_cands_by_mid'] = dict(s3_pool)
        # Keep fast ICEBERG/IsoX scoped to poststrat[:25] to preserve ~3h T4 safety buffer!
        S['_ice_cands_by_mid'] = dict(_ACE_STATE.get('top25_active') or {m: L[:25] for m, L in s3_pool.items()})
        audit['s3_select'] = sel_aud

        # Score 3-Fam FP10226 dot products on ALL 50 S3_pool candidates (<3s on CPU!)
        fp_cache, _ = ext6._ensure_fp10226_cache(
            cands_by_mid=s3_pool, valid_mids=list(s3_pool.keys()),
            fp10226_cache=_ACE_STATE.get('fp10226_cache'), model_dir=ACE_CFG['model_dir'],
        )
        _ACE_STATE['fp10226_cache'] = fp_cache
        u_map, pk = fp_cache['smi_to_u'], fp_cache['fp_packed']
        for prefix, zmap, wbz, wcs in (
            ('s2fp10226', z_s2_cal, 0.65, 0.35),
            ('ultrams10226', z_ul_cal, 0.50, 0.50),
            ('dreams10226', z_dr_cal, 0.65, 0.35),
        ):
            d_bz_all, d_fu_all = _ACE_STATE.setdefault(f'{prefix}_bz', {}), _ACE_STATE.setdefault(f'{prefix}_fused', {})
            for m, L in s3_pool.items():
                zc = zmap.get(m)
                if zc is None:
                    continue
                zc = np.asarray(zc, dtype=np.float32)
                pz = 1.0 / (1.0 + np.exp(-np.clip(zc, -25.0, 25.0)))
                pn = float(np.linalg.norm(pz)) + 1e-8
                rbz, rcs = {}, {}
                for s in L:
                    u = u_map.get(s)
                    if u is None:
                        continue
                    b = np.unpackbits(pk[u])[:10226].astype(np.float32)
                    rbz[s] = float(b @ zc)
                    rcs[s] = float((b @ pz) / ((float(np.linalg.norm(b)) + 1e-8) * pn))
                zbz = ext14.zscore_dict_group(L, rbz)
                zcs = ext14.zscore_dict_group(L, rcs)
                d_bz_all[m] = rbz
                d_fu_all[m] = {s: wbz * zbz.get(s, 0.0) + wcs * zcs.get(s, 0.0) for s in L if s in rbz}

        audit['status'] = 'ok'
        audit['wall_s'] = round(time.time() - t0, 2)
    except Exception as exc:
        traceback.print_exc()
        audit['status'] = f'error: {repr(exc)[:200]}'
        if not is_rerun:
            raise
    finally:
        Path(work, 'ace_v14_stage12_audit.json').write_text(json.dumps(audit, indent=2, default=str), encoding='utf-8')
        print('[ace-S12-v14]', json.dumps({k: audit[k] for k in audit if k != 'msalign_audit'}, default=str), flush=True)
        if 'msalign_audit' in audit:
            print('[ace-M-v14]', json.dumps(audit['msalign_audit'], default=str), flush=True)
    return audit


_ace_run_stage12_and_msalign_v14()
"""
    return _v5._compress_code_cell(src, "Ace v14 Stage-1/2 Unified Expansion + Ace-MSAlign+ Super -> Top-50 S3_pool")


# ==============================================================================
# Upgrade G+PX (v14): Unified 2xT4 5-Fold Exact FIORA v2 + 5-Fold Ace-PhysCross-SetX
# ==============================================================================
def _build_upgrade_fiora_physcross_cell_v14() -> dict[str, Any]:
    src = """# ===== Upgrade G+PX (v14): Unified 2xT4 5-Fold Exact FIORA v2 + 5-Fold ZERO-FP Ace-PhysCross-SetX =====
def _ace_run_upgrade_fiora_physcross_v14(work=None):
    import gc, json, os, time, traceback
    from pathlib import Path
    import pandas as pd
    import torch

    t0 = time.time()
    work = str(work or globals().get('ROOT', '/kaggle/working'))
    cfg = ACE_CFG.get('ace_physcross_setx', {})
    is_rerun = bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))
    el_h = (t0 - float(globals().get('NB_T0', t0))) / 3600.0
    audit = {'stage': 'upgrade_g_px_v14', 'status': 'init', 'rerun': is_rerun, 'session_h': round(el_h, 3)}

    if not cfg.get('enabled', True):
        audit['status'] = 'disabled'
        Path(work, 'ace_physcross_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
        print('[ace-GPX-v14]', json.dumps(audit), flush=True)
        return audit

    if is_rerun and el_h > float(cfg.get('start_max_h', 8.45)):
        audit['status'] = f'skipped_session_h_{el_h:.2f}'
        Path(work, 'ace_physcross_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
        print('[ace-GPX-v14]', json.dumps(audit), flush=True)
        return audit

    try:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        S = globals().get('_C2_E160_STATE') or {}
        cands_map = _ACE_STATE.get('s3_pool') or S.get('_fc_cands_by_mid') or {}

        comp = globals().get('COMP', None)
        if comp is not None and (Path(str(comp)) / 'test.parquet').is_file():
            test_pq = Path(str(comp)) / 'test.parquet'
        else:
            test_pq = sorted(
                [p for p in Path('/kaggle/input').rglob('test.parquet') if 'sample_submission' not in str(p)],
                key=lambda p: ('mass-spectra' not in str(p).lower(), len(str(p))),
            )[0]
        test_df = pd.read_parquet(str(test_pq))

        px_ext = globals()['ace_physcross_ext']
        budget_s = float(cfg.get('budget_s_rerun', 900.0) if is_rerun else cfg.get('budget_s_commit', 240.0))
        fi_sc, px_sc, run_aud = px_ext.run_fiora_and_physcross_v14(
            test_df=test_df,
            cands_by_mid=cands_map,
            model_dir=ACE_CFG['model_dir'],
            work_dir=work,
            bs_max=int(cfg.get('bs_max', 56)),
            budget_s=budget_s,
            apply_timstof_pos_efix=bool(cfg.get('apply_timstof_pos_efix', True)),
            max_cands_per_mol=int(cfg.get('max_cands_per_mol', 50)),
            max_specs_per_mol=int(cfg.get('max_specs_per_mol', 10)),
            use_multi_gpu=bool(cfg.get('use_multi_gpu', True)),
        )
        _ACE_STATE['fiora_posneg'] = fi_sc
        _ACE_STATE['ace_physcross'] = px_sc
        audit.update(run_aud)
        if not is_rerun:
            assert run_aud.get('n_fiora_folds') == 5 and run_aud.get('n_physcross_folds') == 5, f'Expected 5/5 folds: {run_aud}'
            assert run_aud.get('nan_inf_count', -1) == 0, f'NaN/Inf detected: {run_aud}'
            assert run_aud.get('n_mols_physcross', 0) == len(cands_map), f'Expected all {len(cands_map)} commit mols: {run_aud}'
    except Exception as exc:
        traceback.print_exc()
        audit['status'] = f'error: {repr(exc)[:200]}'
        if not is_rerun:
            raise
    finally:
        Path(work, 'ace_physcross_audit.json').write_text(json.dumps(audit, indent=2, default=str), encoding='utf-8')
        print('[ace-GPX-v14]', json.dumps(audit, default=str), flush=True)
    return audit


_ace_run_upgrade_fiora_physcross_v14()
"""
    return _v5._compress_code_cell(src, "Upgrade G+PX (v14): Unified 2xT4 5-Fold Exact FIORA v2 + 5-Fold Ace-PhysCross-SetX")


# ==============================================================================
# Upgrade A (v14): 5-Fold Ace-GLACIER-v3-HardContr on Unified Top-50 S3_pool (NO [:25] cap!)
# ==============================================================================
def _build_upgrade_a_glacier_v14() -> dict[str, Any]:
    src = """# ===== Upgrade A (v14): 5-Fold Ace-GLACIER-v3-HardContr FP16 on Unified Top-50 S3_pool (2xT4 Sharded) =====
def _ace_run_upgrade_a_glacier_v14(work=None):
    import gc, json, os, time, traceback
    from pathlib import Path
    import pandas as pd
    import torch

    t0 = time.time()
    work = str(work or globals().get('ROOT', '/kaggle/working'))
    cfg = ACE_CFG.get('glacier_posneg', {})
    is_rerun = bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))
    nb_t0 = float(globals().get('NB_T0', t0))
    left_s = (8.75 * 3600.0 - (t0 - nb_t0)) if is_rerun else 3600.0
    audit = {'stage': 'upgrade_a_v14_glacier_v3_hardcontr', 'status': 'init', 'session_left_s': round(left_s, 1)}

    if not cfg.get('enabled', True):
        audit['status'] = 'disabled'
        _ACE_STATE['gl_posneg'] = {}
        Path(work, 'ace_glacier_posneg_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
        print('[ace-A-v14]', json.dumps(audit), flush=True)
        return audit

    S = globals().get('_C2_E160_STATE') or {}
    cands_map = _ACE_STATE.get('s3_pool') or S.get('_fc_cands_by_mid') or {}
    if not cands_map or (is_rerun and left_s < float(cfg.get('session_min_left_s', 300.0))):
        audit['status'] = 'skipped_empty_or_low_budget'
        _ACE_STATE['gl_posneg'] = {}
        Path(work, 'ace_glacier_posneg_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
        print('[ace-A-v14]', json.dumps(audit), flush=True)
        return audit

    ckpts = ace_infer.discover_glacier_checkpoints(ACE_CFG['model_dir'])
    if not ckpts:
        audit['status'] = 'missing_ckpts'
        _ACE_STATE['gl_posneg'] = {}
        Path(work, 'ace_glacier_posneg_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
        print('[ace-A-v14]', json.dumps(audit), flush=True)
        return audit

    try:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        comp = globals().get('COMP', None)
        if comp is not None and (Path(str(comp)) / 'test.parquet').is_file():
            test_pq = Path(str(comp)) / 'test.parquet'
        else:
            test_pq = sorted(
                [p for p in Path('/kaggle/input').rglob('test.parquet') if 'sample_submission' not in str(p)],
                key=lambda p: ('mass-spectra' not in str(p).lower(), len(str(p))),
            )[0]
        test_df = pd.read_parquet(str(test_pq))

        max_cands = int(ACE_CFG.get('stage1_2_expansion', {}).get('max_s3_cands', 50))
        cands_use = {str(m): list(dict.fromkeys(cs))[:max_cands] for m, cs in cands_map.items() if len(cs) >= 2}
        max_bgt = float(cfg.get('budget_s_rerun', 2100.0) if is_rerun else cfg.get('budget_s_commit', 240.0))
        budget_s = min(max_bgt, max(180.0, left_s - 360.0)) if is_rerun else max_bgt

        gl_out, gl_meta = ace_infer.run_glacier_posneg(
            test_df=test_df,
            cands_by_mid=cands_use,
            model_dir=ACE_CFG['model_dir'],
            gl_pkg=S.get('_gl_pkg'),
            workdir=os.path.join(work, 'ace_glpn_work'),
            device='cuda',
            budget_s=budget_s,
            bs_max=int(cfg.get('bs_max', 32)),
            apply_timstof_pos_efix=bool(cfg.get('apply_timstof_pos_efix', True)),
            use_multi_gpu=bool(cfg.get('use_multi_gpu', True)),
        )
        _ACE_STATE['gl_posneg'] = gl_out
        audit.update(gl_meta)
        if not is_rerun:
            assert gl_meta.get('n_folds') == 5, f'Expected 5/5 GLACIER-v3 folds: {gl_meta}'
            assert gl_meta.get('n_mols_scored', 0) == len(cands_use), f'Expected all {len(cands_use)} commit mols: {gl_meta}'
    except Exception as exc:
        traceback.print_exc()
        _ACE_STATE['gl_posneg'] = {}
        audit['status'] = f'error: {repr(exc)[:200]}'
        if not is_rerun:
            raise
    finally:
        audit['wall_s'] = round(time.time() - t0, 2)
        Path(work, 'ace_glacier_posneg_audit.json').write_text(json.dumps(audit, indent=2, default=str), encoding='utf-8')
        print('[ace-A-v14]', json.dumps({k: audit[k] for k in audit if k != 'shards'}, default=str), flush=True)
    return audit


_ace_run_upgrade_a_glacier_v14()
"""
    return _v5._compress_code_cell(src, "Upgrade A (v14): 5-Fold Ace-GLACIER-v3-HardContr on Top-50 S3_pool")


# ==============================================================================
# Upgrade N (v14): Un-truncated Cosmorin 8-Arch (Top-50 S3_pool!)
# ==============================================================================
def _build_upgrade_n_cosmorin_cell_v14() -> dict[str, Any]:
    src = """# ===== Upgrade N (v14): Cosmorin 8-Arch ZERO-FP / FragDiff / Graph on Unified Top-50 S3_pool =====
def _ace_run_upgrade_n_cosmorin_v14(work=None):
    import gc, json, os, time, traceback
    from pathlib import Path
    import pandas as pd
    import torch

    t0 = time.time()
    work = str(work or globals().get('ROOT', '/kaggle/working'))
    cfg = ACE_CFG.get('cosmorin_neon', {})
    is_rerun = bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))
    el_h = (t0 - float(globals().get('NB_T0', t0))) / 3600.0
    audit = {'stage': 'upgrade_n_v14_cosmorin_8arch', 'status': 'init', 'rerun': is_rerun, 'session_h': round(el_h, 3)}

    if not cfg.get('enabled', True):
        audit['status'] = 'disabled'
        Path(work, 'ace_cosmorin_neon_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
        print('[ace-N-v14]', json.dumps(audit), flush=True)
        return audit

    if is_rerun and el_h > float(cfg.get('start_max_h', 8.40)):
        audit['status'] = f'skipped_session_h_{el_h:.2f}'
        Path(work, 'ace_cosmorin_neon_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
        print('[ace-N-v14]', json.dumps(audit), flush=True)
        return audit

    try:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        S = globals().get('_C2_E160_STATE') or {}
        cands_map = _ACE_STATE.get('s3_pool') or S.get('_fc_cands_by_mid') or {}

        comp = globals().get('COMP', None)
        if comp is not None and (Path(str(comp)) / 'test.parquet').is_file():
            test_pq = Path(str(comp)) / 'test.parquet'
        else:
            test_pq = sorted(
                [p for p in Path('/kaggle/input').rglob('test.parquet') if 'sample_submission' not in str(p)],
                key=lambda p: ('mass-spectra' not in str(p).lower(), len(str(p))),
            )[0]
        test_df = pd.read_parquet(str(test_pq))

        ext14 = globals()['ace_v14_ext']
        budget_s = float(cfg.get('budget_s_rerun', 1200.0) if is_rerun else cfg.get('budget_s_commit', 300.0))
        abort_abs = float(globals().get('NB_T0', t0)) + float(cfg.get('abort_h', 8.65)) * 3600.0 if is_rerun else None
        per_m, cosmo_ens, run_aud = ext14.score_cosmorin_8arch_v14(
            test_df=test_df, cands_by_mid=cands_map, assets_root='/kaggle/input',
            device='cuda:0' if torch.cuda.is_available() else 'cpu',
            max_cands_per_mol=int(cfg.get('max_cands_per_mol', 50)),
            budget_s=budget_s, deadline_abs=abort_abs, cosmo_weights=cfg.get('model_weights'),
        )
        _ACE_STATE['cosmorin_scores'] = per_m
        _ACE_STATE['cosmorin_ens'] = cosmo_ens
        audit.update(run_aud)
        if not is_rerun:
            assert run_aud.get('all_eight_ok', False), f'Expected 8/8 Cosmorin models on commit: {run_aud}'
    except Exception as exc:
        traceback.print_exc()
        audit['status'] = f'error: {repr(exc)[:200]}'
        if not is_rerun:
            raise
    finally:
        Path(work, 'ace_cosmorin_neon_audit.json').write_text(json.dumps(audit, indent=2, default=str), encoding='utf-8')
        print('[ace-N-v14]', json.dumps(audit, default=str), flush=True)
    return audit


_ace_run_upgrade_n_cosmorin_v14()
"""
    return _v5._compress_code_cell(src, "Upgrade N (v14): Cosmorin 8-Arch on Top-50 S3_pool")


# ==============================================================================
# Upgrade FC (v14): Un-truncated 5-Fold ZERO-FP Ace-FragCross-GNN (Top-50 S3_pool!)
# ==============================================================================
def _build_upgrade_fc_fragcross_cell_v14() -> dict[str, Any]:
    src = """# ===== Upgrade FC (v14): 5-Fold ZERO-FP Ace-FragCross-GNN on Unified Top-50 S3_pool =====
def _ace_run_upgrade_fc_fragcross_v14(work=None):
    import gc, json, os, time, traceback
    from pathlib import Path
    import pandas as pd
    import torch

    t0 = time.time()
    work = str(work or globals().get('ROOT', '/kaggle/working'))
    cfg = ACE_CFG.get('ace_fragcross_gnn', {})
    is_rerun = bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))
    el_h = (t0 - float(globals().get('NB_T0', t0))) / 3600.0
    audit = {'stage': 'upgrade_fc_v14_ace_fragcross_gnn', 'status': 'init', 'rerun': is_rerun, 'session_h': round(el_h, 3)}

    if not cfg.get('enabled', True):
        audit['status'] = 'disabled'
        Path(work, 'ace_fragcross_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
        print('[ace-FC-v14]', json.dumps(audit), flush=True)
        return audit

    if is_rerun and el_h > float(cfg.get('start_max_h', 8.55)):
        audit['status'] = f'skipped_session_h_{el_h:.2f}'
        Path(work, 'ace_fragcross_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
        print('[ace-FC-v14]', json.dumps(audit), flush=True)
        return audit

    try:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        S = globals().get('_C2_E160_STATE') or {}
        cands_map = _ACE_STATE.get('s3_pool') or S.get('_fc_cands_by_mid') or {}

        comp = globals().get('COMP', None)
        if comp is not None and (Path(str(comp)) / 'test.parquet').is_file():
            test_pq = Path(str(comp)) / 'test.parquet'
        else:
            test_pq = sorted(
                [p for p in Path('/kaggle/input').rglob('test.parquet') if 'sample_submission' not in str(p)],
                key=lambda p: ('mass-spectra' not in str(p).lower(), len(str(p))),
            )[0]
        test_df = pd.read_parquet(str(test_pq))

        ext14 = globals()['ace_v14_ext']
        budget_s = float(cfg.get('budget_s_rerun', 420.0) if is_rerun else cfg.get('budget_s_commit', 180.0))
        per_ch, blend_sc, run_aud = ext14.run_ace_fragcross_v14(
            test_df=test_df, cands_by_mid=cands_map, model_dir=ACE_CFG['model_dir'], work_dir=work,
            device='cuda:0' if torch.cuda.is_available() else 'cpu',
            use_fp16_amp=bool(cfg.get('use_fp16_amp', True)),
            n_rdkit_workers=int(cfg.get('n_rdkit_workers', 2)),
            s2_weight=float(cfg.get('s2_weight', 0.75)),
            max_cands_per_mol=int(cfg.get('max_cands_per_mol', 50)),
            budget_s=budget_s,
        )
        _ACE_STATE['fragcross_channels'] = per_ch
        _ACE_STATE['fragcross_blend'] = blend_sc
        audit.update(run_aud)
        if not is_rerun:
            assert run_aud.get('n_folds') == 5, f'Expected 5/5 Ace-FragCross-GNN folds: {run_aud}'
            assert run_aud.get('n_mols_scored', 0) == len(cands_map), f'Expected all {len(cands_map)} commit mols: {run_aud}'
    except Exception as exc:
        traceback.print_exc()
        audit['status'] = f'error: {repr(exc)[:200]}'
        if not is_rerun:
            raise
    finally:
        Path(work, 'ace_fragcross_audit.json').write_text(json.dumps(audit, indent=2, default=str), encoding='utf-8')
        print('[ace-FC-v14]', json.dumps(audit, default=str), flush=True)
    return audit


_ace_run_upgrade_fc_fragcross_v14()
"""
    return _v5._compress_code_cell(src, "Upgrade FC (v14): 5-Fold ZERO-FP Ace-FragCross-GNN on Top-50 S3_pool")


# ==============================================================================
# Upgrade C2 FIRST (v14): Calibrated Non-Library Rank-1 Unlock (BEFORE C1!)
# ==============================================================================
def _build_upgrade_c2_first_cell_v14() -> dict[str, Any]:
    src = """# ===== Upgrade C2 FIRST (v14): Calibrated Non-Library Rank-1 Unlock (Blind + Weak + Covered + PubChem/VT0 Keyhole, BEFORE C1!) =====
def _ace_run_upgrade_c2_first_v14(work=None):
    import collections, json, math, os, shutil, time, traceback
    from pathlib import Path
    import numpy as np
    import pandas as pd

    t0 = time.time()
    work = str(work or globals().get('ROOT', '/kaggle/working'))
    cfg = ACE_CFG.get('swap', {})
    cfg_fusion = ACE_CFG.get('fusion', {})
    cfg_cosmo = ACE_CFG.get('cosmorin_neon', {})
    is_rerun = bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))
    el_h = (t0 - float(globals().get('NB_T0', t0))) / 3600.0
    ext10 = globals()['ace_v10_ext']
    ext14 = globals()['ace_v14_ext']

    audit = {
        'stage': 'upgrade_c2_first_v14_unlock', 'status': 'init', 'rerun': is_rerun,
        'session_h': round(el_h, 3), 'order': 'c2_before_c1',
        'lib_guard': cfg.get('lib_guard', 0.80),
        'n_fired_blind': 0, 'n_fired_weak': 0, 'n_fired_covered': 0, 'n_fired_keyhole': 0,
        'missing_scorer_warnings': [], 'fired': [],
    }
    if not cfg.get('enabled', True):
        audit['status'] = 'disabled'
        Path(work, 'ace_c2_swap_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
        print('[ace-C2-v14]', json.dumps(audit), flush=True)
        return audit

    if is_rerun and el_h > float(cfg.get('start_max_h', 8.75)):
        audit['status'] = f'skipped_session_h_{el_h:.2f}'
        Path(work, 'ace_c2_swap_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
        print('[ace-C2-v14]', json.dumps(audit), flush=True)
        return audit

    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import rdMolDescriptors
        from rdkit.Chem.MolStandardize import rdMolStandardize
        RDLogger.DisableLog('rdApp.*')
        te = rdMolStandardize.TautomerEnumerator()
        te.SetMaxTautomers(64)
        te.SetMaxTransforms(64)

        _fm_c, _ik_c = {}, {}
        def _fm(s):
            if s not in _fm_c:
                try:
                    m = Chem.MolFromSmiles(s) if s else None
                    _fm_c[s] = rdMolDescriptors.CalcMolFormula(m) if m is not None else None
                except Exception:
                    _fm_c[s] = None
            return _fm_c[s]

        def _ik(s):
            if s not in _ik_c:
                try:
                    m = Chem.MolFromSmiles(s) if s else None
                    if m is not None:
                        Chem.RemoveStereochemistry(m)
                        _ik_c[s] = Chem.MolToInchiKey(te.Canonicalize(m))[:14]
                    else:
                        _ik_c[s] = None
                except Exception:
                    _ik_c[s] = None
            return _ik_c[s]

        S = globals().get('_C2_E160_STATE') or {}
        sub_path = Path(work) / 'submission.csv'
        sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
        col = 'smiles' if 'smiles' in sub.columns else 'predicted_smiles'
        ids = [str(m) for m in sub.molecule_id]
        cur_lists = {str(m): [t.strip() for t in str(x).split(';') if t.strip()][:25] for m, x in zip(ids, sub[col])}

        comp = globals().get('COMP', None)
        if comp is not None and (Path(str(comp)) / 'test.parquet').is_file():
            tpq = Path(str(comp)) / 'test.parquet'
        else:
            tpq = sorted(
                [p for p in Path('/kaggle/input').rglob('test.parquet') if 'sample_submission' not in str(p)],
                key=lambda p: ('mass-spectra' not in str(p).lower(), len(str(p))),
            )[0]
        mol_mode_map = ext10.compute_query_mode_groups_v10(pd.read_parquet(str(tpq)))
        _ACE_STATE['mol_mode_group'] = mol_mode_map

        lib_map = dict(_ACE_STATE.get('lib_map') or {})
        guard = float(cfg.get('lib_guard', 0.80)) if is_rerun else None
        rank1_lib_hits = {}
        ev_p = Path(work) / 'frozen_candidate_evidence.parquet'
        if is_rerun and guard is not None and ev_p.is_file():
            ev = pd.read_parquet(ev_p, columns=['molecule_id', 'smiles', 'library_max'])
            for r in ev[ev['library_max'].astype(float) >= guard].itertuples(index=False):
                rank1_lib_hits.setdefault(str(r.molecule_id), set()).add(str(r.smiles))

        extlib_hits = set()
        pre_ext_p, pre_uniq_p = Path(work) / 'submission_pre_apex_extlib.csv', Path(work) / 'submission_pre_uniq.csv'
        if pre_ext_p.is_file() and pre_uniq_p.is_file():
            p1 = dict(pd.read_csv(pre_ext_p, dtype=str, keep_default_na=False).iloc[:, :2].values)
            p2 = dict(pd.read_csv(pre_uniq_p, dtype=str, keep_default_na=False).iloc[:, :2].values)
            extlib_hits = {str(m) for m, s1 in p1.items() if s1 and p2.get(m) and s1.split(';')[0] != p2[m].split(';')[0]}

        weak_mids = set(_ACE_STATE.get('weak_mids') or ())
        s3_pool = _ACE_STATE.get('s3_pool') or {}
        prov_map = _ACE_STATE.get('prov_map') or {}
        mol_mass_map = _ACE_STATE.get('mol_mass') or {}
        mol_ha_map = _ACE_STATE.get('mol_heavy_atoms') or {}
        high_mass_da = float(cfg.get('high_mass_da', 550.0))

        # Check scorer availability and emit clear telemetry warnings if anything is missing!
        for sname, st_key in (
            ('glacier_v3', 'gl_posneg'), ('fiora_v2', 'fiora_posneg'), ('physcross_setx', 'ace_physcross'),
            ('cosmorin_8arch', 'cosmorin_ens'), ('msalign_super', 'msalign_super'), ('fragcross_gnn', 'fragcross_blend'),
        ):
            if not (_ACE_STATE.get(st_key) or {}):
                audit['missing_scorer_warnings'].append(f'MISSING_{sname}')
                print(f'[ace-C2-v14] WARN: optional scorer {sname} empty — degrading gracefully!', flush=True)

        def _dmap_for_mid(mid):
            m_da = mol_mass_map.get(mid)
            is_hm = bool(m_da is not None and float(m_da) > high_mass_da)
            s10 = ((_ACE_STATE.get('s2fp10226_bz') or {}).get(mid) if is_hm else None) or (_ACE_STATE.get('s2fp10226_fused') or {}).get(mid) or {}
            u10 = ((_ACE_STATE.get('ultrams10226_bz') or {}).get(mid) if is_hm else None) or (_ACE_STATE.get('ultrams10226_fused') or {}).get(mid) or {}
            d10 = ((_ACE_STATE.get('dreams10226_bz') or {}).get(mid) if is_hm else None) or (_ACE_STATE.get('dreams10226_fused') or {}).get(mid) or {}
            msal_ch = _ACE_STATE.get('msalign_channels') or {}
            d = {
                'v10': (S.get('_v10_out') or {}).get(mid) or {},
                'v9': (S.get('_v9_out') or {}).get(mid) or {},
                'cp': (S.get('_cp_out') or {}).get(mid) or {},
                'v11': (S.get('_v11_out') or {}).get(mid) or {},
                'orig_gl': (S.get('_gl_out') or {}).get(mid) or {},
                'orig_ice': (S.get('_ice_out') or {}).get(mid) or {},
                'gl_posneg': (_ACE_STATE.get('gl_posneg') or {}).get(mid) or {},
                'fiora_posneg': (_ACE_STATE.get('fiora_posneg') or {}).get(mid) or {},
                'ace_physcross': (_ACE_STATE.get('ace_physcross') or {}).get(mid) or {},
                'ice_posneg': (_ACE_STATE.get('ice_posneg') or {}).get(mid) or {},
                'isomercross': (_ACE_STATE.get('isomercross') or {}).get(mid) or {},
                's2fp_10226': s10, 'ultrams_10226': u10, 'dreams_10226': d10,
                'cosmo_ens': (_ACE_STATE.get('cosmorin_ens') or {}).get(mid) or {},
                'ace_msalign_v4': (msal_ch.get('ace_msalign_v4') or {}).get(mid) or {},
                'pretrained_msalign': (msal_ch.get('pretrained_msalign') or {}).get(mid) or {},
                'ace_msalign_super': (_ACE_STATE.get('msalign_super') or {}).get(mid) or {},
                'ace_fragcross_blend': (_ACE_STATE.get('fragcross_blend') or {}).get(mid) or {},
                'fp4_stage1': (_ACE_STATE.get('fp4_stage1') or {}).get(mid) or {},
            }
            cosmo_all = _ACE_STATE.get('cosmorin_scores') or {}
            for cm in ext14.COSMO_MODEL_NAMES:
                d[cm] = (cosmo_all.get(cm) or {}).get(mid) or {}
            return d

        BAD = frozenset(('', 'C', 'CC', 'CCC'))
        # 1) sanpier_verbatim blind 4/4 agreement (preserved verbatim, cap_sanpier_blind=15)
        sp_cands = []
        N4_all = [S.get(n) or {} for n in ('_v10_out', '_v9_out', '_cp_out', '_v11_out')]
        for mid in ids:
            L = cur_lists.get(mid) or []
            if len(L) < 2 or L[0] in BAD or ext10.is_covered_runtime_sanpier(mid, S):
                continue
            if mid in extlib_hits or (guard is not None and lib_map.get(mid, 0.0) >= guard):
                continue
            N4 = [d.get(mid) or {} for d in N4_all]
            if not all(N4):
                continue
            lead, fl = L[0], _fm(L[0])
            same = [s for s in L[1:] if s not in BAD and fl and _fm(s) == fl]
            if not same:
                continue
            Z4 = [ext14.zscore_dict_group(L, d) for d in N4]
            rl = [ext14._fval(d, lead) for d in N4]
            if not all(math.isfinite(x) for x in rl):
                continue
            c_ok = []
            for c in same:
                rc = [ext14._fval(d, c) for d in N4]
                if not all(math.isfinite(x) for x in rc) or not all(x > y for x, y in zip(rc, rl)):
                    continue
                if not all(math.isfinite(z.get(c, math.nan)) and math.isfinite(z.get(lead, math.nan)) for z in Z4):
                    continue
                agreed = min(z[c] - z[lead] for z in Z4)
                c_ok.append((agreed, c))
            if not c_ok:
                continue
            kl = _ik(lead)
            if kl is None:
                continue
            c_ok.sort(key=lambda t: (-t[0], L.index(t[1])))
            pick = next(((m1, c) for m1, c in c_ok if _ik(c) is not None and _ik(c) != kl), None)
            if pick is not None:
                sp_cands.append(dict(mid=mid, lead=lead, chal=pick[1], branch='blind_sanpier_verbatim', metric=round(float(pick[0]), 6), second=0.0, is_novel=False, source='poststrat_top25'))
        sp_cands.sort(key=lambda e: (-e['metric'], e['mid']))
        chosen_sp = sp_cands[: int(cfg.get('cap_sanpier_blind', 15))]
        picked_mids = {e['mid'] for e in chosen_sp}

        # 2) Ace v14 Multi-Family Unlock across Blind, Weak, Covered, and PubChem/VT0 Keyhole!
        out_blind, out_weak, out_cov, out_kh = [], [], [], []
        rsn_counts = collections.Counter()
        eval_mids = list(_ACE_STATE.get('active_mids') or ids)

        for mid in eval_mids:
            if mid in picked_mids:
                continue
            L_base = cur_lists.get(mid) or []
            if len(L_base) < 2 or L_base[0] in BAD:
                continue
            pool = list(dict.fromkeys(L_base + list(s3_pool.get(mid) or [])))
            lead = pool[0]
            is_r1_lib = bool((mid in extlib_hits) or (lead in (rank1_lib_hits.get(mid) or ())))
            is_cov_rt = ext10.is_covered_runtime_sanpier(mid, S)
            stratum = 'blind' if not is_cov_rt else ('weak' if mid in weak_mids else 'covered')
            if stratum == 'blind' and not cfg.get('enable_blind_swap', True):
                continue
            if stratum == 'weak' and not cfg.get('enable_weak_swap', True):
                continue
            if stratum == 'covered' and not cfg.get('enable_covered_swap', True):
                continue

            fms = {s: _fm(s) for s in pool}
            cks = {s: _ik(s) for s in pool}
            mg = mol_mode_map.get(mid) or ('pos_only' if is_cov_rt else 'neg_only')
            entry, rsn = ext14.evaluate_c2_unlock_v14(
                pool_smis=pool, dmap=_dmap_for_mid(mid), prov_for_mid=prov_map.get(mid),
                mode_group=mg, stratum=stratum,
                cfg_fusion=cfg_fusion, cfg_cosmo=cfg_cosmo, cfg_swap=cfg,
                lib_cos=lib_map.get(mid, 0.0), lib_guard=guard,
                formulas=fms, canon_keys=cks, rank1_is_library_hit=is_r1_lib,
                neutral_mass=mol_mass_map.get(mid), max_heavy_atoms=mol_ha_map.get(mid),
            )
            if entry is None:
                rsn_counts[f'{stratum}:{rsn}'] += 1
                continue
            rec = dict(entry, mid=mid, metric=entry['p_gap'], second=entry['fwd_mean'])
            if entry['is_novel']:
                out_kh.append(rec)
            elif stratum == 'blind':
                out_blind.append(rec)
            elif stratum == 'weak':
                out_weak.append(rec)
            else:
                out_cov.append(rec)

        for arr in (out_blind, out_weak, out_cov, out_kh):
            arr.sort(key=lambda e: (-e['metric'], -e['second'], e['mid']))

        rem_b = max(0, int(cfg.get('cap_blind', 25)) - len(chosen_sp))
        sel_b = chosen_sp + out_blind[:rem_b]
        sel_w = out_weak[: int(cfg.get('cap_weak', 30))]
        sel_c = out_cov[: int(cfg.get('cap_covered', 15))]
        sel_k = out_kh[: int(cfg.get('cap_keyhole', 20))]

        sel_all = sel_b + sel_w + sel_c + sel_k
        audit['n_fired_blind'] = len(sel_b)
        audit['n_fired_weak'] = len(sel_w)
        audit['n_fired_covered'] = len(sel_c)
        audit['n_fired_keyhole'] = len(sel_k)
        audit['reason_counts'] = dict(rsn_counts)
        audit['fired'] = sel_all

        picks = {}
        for e in sel_all:
            assert e['mid'] not in picks
            assert e['lead'] != e['chal'] and _ik(e['lead']) != _ik(e['chal']) and not ({e['lead'], e['chal']} & BAD)
            picks[e['mid']] = (e['lead'], e['chal'])

        def _apply_swap(m, x):
            if m not in picks:
                return x
            L = [t.strip() for t in x.split(';') if t.strip()]
            lead, chal = picks[m]
            assert L and L[0] == lead
            rest = [t for t in L[1:] if t != chal]
            new_L = [chal, lead] + rest
            return ';'.join(new_L[:25])

        out_col = [_apply_swap(m, x) for m, x in zip(ids, sub[col])]
        res = sub.copy()
        res[col] = out_col
        assert len(res) == len(sub) and (res['molecule_id'].values == sub['molecule_id'].values).all()
        for s_out in res[col]:
            toks = [t for t in str(s_out).split(';') if t]
            assert 1 <= len(toks) <= 25 and len(set(toks)) == len(toks)

        audit['changed'] = len(picks)
        audit['wall_s'] = round(time.time() - t0, 2)
        if not is_rerun:
            res.to_csv(Path(work) / 'c2_real_dryrun.csv', index=False)
            audit['status'] = 'commit_dryrun_ok'
        else:
            if picks:
                shutil.copyfile(sub_path, Path(work) / 'submission_pre_c2_v14.csv')
                tmp = Path(work) / 'submission.c2_v14_tmp.csv'
                res.to_csv(tmp, index=False)
                assert pd.read_csv(tmp, dtype=str, keep_default_na=False).equals(res)
                os.replace(tmp, sub_path)
            audit['status'] = 'applied'
    except Exception as exc:
        traceback.print_exc()
        audit['status'] = f'error: {repr(exc)[:200]}'
        if not is_rerun:
            raise
    finally:
        Path(work, 'ace_c2_swap_audit.json').write_text(json.dumps(audit, indent=2, default=str), encoding='utf-8')
        print('[ace-C2-v14]', json.dumps({k: audit[k] for k in audit if k != 'fired'}, default=str), flush=True)
        for e in audit.get('fired', []):
            print('[ace-C2-v14-fire]', json.dumps(e, default=str), flush=True)
    return audit


_ace_run_upgrade_c2_first_v14()
"""
    return _v5._compress_code_cell(src, "Upgrade C2 FIRST (v14): Calibrated Non-Library Rank-1 Unlock (BEFORE C1)")


# ==============================================================================
# Upgrade C1 SECOND (v14): Cross-Formula Ranks 2-25 Fusion (AFTER C2!)
# ==============================================================================
def _build_upgrade_c1_after_c2_cell_v14() -> dict[str, Any]:
    src = """# ===== Upgrade C1 SECOND (v14): Cross-Formula Ranks 2-25 Fusion (-log1p + 0.45*sig, Balanced 27-Model, AFTER C2!) =====
def _ace_run_upgrade_c1_after_c2_v14(work=None):
    import json, math, os, shutil, time, traceback
    from pathlib import Path
    import pandas as pd

    t0 = time.time()
    work = str(work or globals().get('ROOT', '/kaggle/working'))
    cfg = ACE_CFG.get('fusion', {})
    cfg_cosmo = ACE_CFG.get('cosmorin_neon', {})
    is_rerun = bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))

    ext10 = globals()['ace_v10_ext']
    ext14 = globals()['ace_v14_ext']

    audit = {
        'stage': 'upgrade_c1_after_c2_v14_cross_formula_27m', 'status': 'init',
        'order': 'c1_after_c2', 'cross_formula': True, 'keep1': True,
        'w_log': float(cfg.get('w_log', 0.45)), 'rrf_alpha': float(cfg.get('rrf_alpha', 0.25)),
        'k_rrf': float(cfg.get('k_rrf', 4.0)), 'novel_ix_cap': float(cfg.get('novel_ix_cap', 28.0)),
        'lib_shield_tau': float(cfg.get('lib_shield_tau', 0.80)),
        'n_lib_shielded': 0, 'n_reranked': 0, 'n_changed': 0, 'n_r1_changed': 0,
        'n_novel_promoted_r2_25': 0, 'n_mols_with_novel_r2_25': 0,
    }
    if not cfg.get('enabled', True):
        audit['status'] = 'disabled'
        Path(work, 'ace_fusion_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
        print('[ace-C1-v14]', json.dumps(audit), flush=True)
        return audit

    try:
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog('rdApp.*')
        _ik_c = {}
        def _ik(s):
            if s not in _ik_c:
                try:
                    m = Chem.MolFromSmiles(s) if s else None
                    if m is not None:
                        Chem.RemoveStereochemistry(m)
                        _ik_c[s] = Chem.MolToInchiKey(m)[:14]
                    else:
                        _ik_c[s] = None
                except Exception:
                    _ik_c[s] = None
            return _ik_c[s]

        S = globals().get('_C2_E160_STATE') or {}
        sub_path = Path(work) / 'submission.csv'
        sub_cur = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
        col = 'smiles' if 'smiles' in sub_cur.columns else 'predicted_smiles'

        lib_map = dict(_ACE_STATE.get('lib_map') or {})
        lib_shield_tau = float(cfg.get('lib_shield_tau', 0.80))
        mol_mode_map = dict(_ACE_STATE.get('mol_mode_group') or {})
        mol_mass_map = _ACE_STATE.get('mol_mass') or {}
        mol_ha_map = _ACE_STATE.get('mol_heavy_atoms') or {}
        high_mass_da = float(cfg.get('high_mass_da', 550.0))
        s3_pool = _ACE_STATE.get('s3_pool') or {}
        active_set = set(_ACE_STATE.get('active_mids') or ())

        w_log = float(cfg.get('w_log', 0.45))
        rrf_alpha = float(cfg.get('rrf_alpha', 0.25))
        k_rrf = float(cfg.get('k_rrf', 4.0))
        novel_ix_cap = float(cfg.get('novel_ix_cap', 28.0))
        allow_nov = bool(cfg.get('allow_novel_into_r2_25', True))

        new_preds = []
        for row in sub_cur.itertuples(index=False):
            mid = str(row.molecule_id)
            cur_str = str(getattr(row, col))
            cur_L = [t.strip() for t in cur_str.split(';') if t.strip()][:25]
            if len(cur_L) < 3 or (active_set and mid not in active_set):
                new_preds.append(cur_str)
                continue
            if is_rerun and lib_shield_tau > 0.0 and float(lib_map.get(mid, 0.0)) >= lib_shield_tau:
                audit['n_lib_shielded'] += 1
                new_preds.append(cur_str)
                continue

            m_da = mol_mass_map.get(mid)
            ha_m = int(mol_ha_map.get(mid, 0))
            is_hm = bool(m_da is not None and float(m_da) > high_mass_da)
            s10 = ((_ACE_STATE.get('s2fp10226_bz') or {}).get(mid) if is_hm else None) or (_ACE_STATE.get('s2fp10226_fused') or {}).get(mid) or {}
            u10 = ((_ACE_STATE.get('ultrams10226_bz') or {}).get(mid) if is_hm else None) or (_ACE_STATE.get('ultrams10226_fused') or {}).get(mid) or {}
            d10 = ((_ACE_STATE.get('dreams10226_bz') or {}).get(mid) if is_hm else None) or (_ACE_STATE.get('dreams10226_fused') or {}).get(mid) or {}
            msal_ch = _ACE_STATE.get('msalign_channels') or {}
            dmap = {
                'v10': (S.get('_v10_out') or {}).get(mid) or {},
                'v9': (S.get('_v9_out') or {}).get(mid) or {},
                'cp': (S.get('_cp_out') or {}).get(mid) or {},
                'v11': (S.get('_v11_out') or {}).get(mid) or {},
                'orig_gl': (S.get('_gl_out') or {}).get(mid) or {},
                'orig_ice': (S.get('_ice_out') or {}).get(mid) or {},
                'gl_posneg': (_ACE_STATE.get('gl_posneg') or {}).get(mid) or {},
                'fiora_posneg': (_ACE_STATE.get('fiora_posneg') or {}).get(mid) or {},
                'ace_physcross': (_ACE_STATE.get('ace_physcross') or {}).get(mid) or {},
                'ice_posneg': (_ACE_STATE.get('ice_posneg') or {}).get(mid) or {},
                'isomercross': (_ACE_STATE.get('isomercross') or {}).get(mid) or {},
                's2fp_10226': s10, 'ultrams_10226': u10, 'dreams_10226': d10,
                'cosmo_ens': (_ACE_STATE.get('cosmorin_ens') or {}).get(mid) or {},
                'ace_msalign_v4': (msal_ch.get('ace_msalign_v4') or {}).get(mid) or {},
                'pretrained_msalign': (msal_ch.get('pretrained_msalign') or {}).get(mid) or {},
                'ace_msalign_super': (_ACE_STATE.get('msalign_super') or {}).get(mid) or {},
                'ace_fragcross_blend': (_ACE_STATE.get('fragcross_blend') or {}).get(mid) or {},
                'fp4_stage1': (_ACE_STATE.get('fp4_stage1') or {}).get(mid) or {},
            }
            cosmo_all = _ACE_STATE.get('cosmorin_scores') or {}
            for cm in ext14.COSMO_MODEL_NAMES:
                dmap[cm] = (cosmo_all.get(cm) or {}).get(mid) or {}

            mg = mol_mode_map.get(mid) or ('pos_only' if ext10.is_covered_runtime_sanpier(mid, S) else 'neg_only')
            extra_s3 = [s for s in (s3_pool.get(mid) or []) if s not in set(cur_L)]
            all_pool = cur_L + extra_s3
            cks = {s: _ik(s) for s in all_pool}

            reord, r_info = ext14.rerank_cross_formula_v14(
                cur_top25=cur_L, extra_s3_cands=extra_s3, dmap=dmap, mode_group=mg,
                cfg_fusion=cfg, cfg_cosmo=cfg_cosmo,
                neutral_mass=m_da, max_heavy_atoms=ha_m,
                w_log=w_log, rrf_alpha=rrf_alpha, k_rrf=k_rrf,
                novel_ix_cap=novel_ix_cap, allow_novel_into_r2_25=allow_nov, canon_keys=cks,
            )
            assert reord[0] == cur_L[0], f'KEEP1 violated for {mid}!'
            assert 1 <= len(reord) <= 25 and len(set(reord)) == len(reord)
            audit['n_reranked'] += 1
            if r_info.get('n_novel_in_top25', 0) > 0:
                audit['n_novel_promoted_r2_25'] += int(r_info['n_novel_in_top25'])
                audit['n_mols_with_novel_r2_25'] += 1
            new_str = ';'.join(reord)
            if new_str != cur_str:
                audit['n_changed'] += 1
            new_preds.append(new_str)

        out_df = sub_cur.copy()
        out_df[col] = new_preds
        assert len(out_df) == len(sub_cur) and (out_df['molecule_id'].values == sub_cur['molecule_id'].values).all()
        assert audit['n_r1_changed'] == 0

        shutil.copyfile(sub_path, Path(work) / 'submission_pre_ace_fuse_v14.csv')
        tmp = Path(work) / 'submission.ace_fuse_v14_tmp.csv'
        out_df.to_csv(tmp, index=False)
        assert pd.read_csv(tmp, dtype=str, keep_default_na=False).equals(out_df)
        os.replace(tmp, sub_path)
        audit['status'] = 'applied'
        audit['wall_s'] = round(time.time() - t0, 2)
    except Exception as exc:
        traceback.print_exc()
        audit['status'] = f'error: {repr(exc)[:200]}'
        if not is_rerun:
            raise
    finally:
        Path(work, 'ace_fusion_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
        print('[ace-C1-v14]', json.dumps(audit), flush=True)
    return audit


_ace_run_upgrade_c1_after_c2_v14()
"""
    return _v5._compress_code_cell(src, "Upgrade C1 SECOND (v14): Cross-Formula Ranks 2-25 Fusion (AFTER C2)")


# ==============================================================================
# Upgrade D3 THIRD (v14): Graceful Zero-Hard-Block MSNovelist v2 + v3s1
# ==============================================================================
def _build_upgrade_d3_cell_v14() -> dict[str, Any]:
    src = """# ===== Upgrade D3 THIRD (v14): Graceful 4-Family MSNovelist-10226 v2 + v3s1 (Adaptive lock_k=15/5 + Rank-2 Tier-B) =====
def _ace_run_upgrade_d3_v14(work=None):
    import gc, json, math, os, shutil, time, traceback
    from pathlib import Path
    import numpy as np
    import pandas as pd

    t0 = time.time()
    work = str(work or globals().get('ROOT', '/kaggle/working'))
    cfg = ACE_CFG.get('class3_msnovelist', {})
    is_rerun = bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))
    el_h = (t0 - float(globals().get('NB_T0', t0))) / 3600.0
    audit = {
        'stage': 'upgrade_d3_v14_graceful_4fam_msnovelist', 'status': 'init',
        'rerun': is_rerun, 'session_h': round(el_h, 3),
        'n_triggered': 0, 'n_mols_with_novel': 0, 'n_novel_total': 0,
        'n_tier_a_mols': 0, 'n_tier_a_injected_total': 0,
        'n_deep_miss_mols': 0, 'n_tier_b_promoted': 0, 'tier_b_mids': [],
    }

    ext6 = globals().get('ace_v6_ext')
    ext10 = globals().get('ace_v10_ext')
    ext11 = globals().get('ace_v11_ext')
    ext14 = globals().get('ace_v14_ext')
    if not cfg.get('enabled', True) or ext6 is None or ext10 is None or ext11 is None or ext14 is None:
        audit['status'] = 'disabled'
        Path(work, 'ace_d3_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
        print('[ace-D3-v14]', json.dumps(audit), flush=True)
        return audit

    if is_rerun and el_h > float(cfg.get('start_max_h', 8.70)):
        audit['status'] = f'skipped_session_h_{el_h:.2f}'
        Path(work, 'ace_d3_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
        print('[ace-D3-v14]', json.dumps(audit), flush=True)
        return audit

    budget_s = float(cfg.get('budget_s_rerun', 360.0) if is_rerun else cfg.get('budget_s_commit', 90.0))
    deadline = min(t0 + budget_s, float(globals().get('NB_T0', t0)) + float(cfg.get('abort_h', 8.92)) * 3600.0)

    try:
        sub_path = Path(work) / 'submission.csv'
        sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
        col = 'smiles' if 'smiles' in sub.columns else 'predicted_smiles'
        ids = [str(m) for m in sub.molecule_id]
        cur_lists = {str(m): [s.strip() for s in str(x).split(';') if s.strip()][:25] for m, x in zip(ids, sub[col])}

        comp = globals().get('COMP', None)
        if comp is not None and (Path(str(comp)) / 'test.parquet').is_file():
            test_pq = str(Path(str(comp)) / 'test.parquet')
        else:
            test_pq = str(sorted(
                [p for p in Path('/kaggle/input').rglob('test.parquet') if 'sample_submission' not in str(p)],
                key=lambda p: ('mass-spectra' not in str(p).lower(), len(str(p))),
            )[0])
        test_df = pd.read_parquet(test_pq)

        lib_map = dict(_ACE_STATE.get('lib_map') or {})
        extlib_b1 = set()
        pre_ext_p, pre_uniq_p = Path(work) / 'submission_pre_apex_extlib.csv', Path(work) / 'submission_pre_uniq.csv'
        if pre_ext_p.is_file() and pre_uniq_p.is_file():
            p1 = dict(pd.read_csv(pre_ext_p, dtype=str, keep_default_na=False).iloc[:, :2].values)
            p2 = dict(pd.read_csv(pre_uniq_p, dtype=str, keep_default_na=False).iloc[:, :2].values)
            extlib_b1 = {str(m) for m, s1 in p1.items() if s1 and p2.get(m) and s1.split(';')[0] != p2[m].split(';')[0]}

        obs_mass = _ACE_STATE.get('mol_mass') or ext6.compute_query_mol_masses(test_df, apply_timstof_pos_efix=True)
        z_s2_raw = _ACE_STATE.get('z_s2_raw') or {}
        z_ul_raw = _ACE_STATE.get('z_ul_raw') or {}
        z_dr_raw = _ACE_STATE.get('z_dr_raw') or {}
        z_s2_cal = _ACE_STATE.get('z_s2_cal') or {}
        z_ul_cal = _ACE_STATE.get('z_ul_cal') or {}
        z_dr_cal = _ACE_STATE.get('z_dr_cal') or {}
        gl_state = _ACE_STATE.get('gl_posneg') or {}
        fi_state = _ACE_STATE.get('fiora_posneg') or {}
        ma_state = _ACE_STATE.get('msalign_super') or {}
        fc_state = _ACE_STATE.get('fragcross_blend') or {}

        trigger_mids, trig_stats = ext10.select_d3_class3_trigger_mids(
            ids=ids, cur_lists=cur_lists, gl_state=gl_state, fi_state=fi_state,
            z_s2_raw=z_s2_raw, z_ul_raw=z_ul_raw, z_dr_raw=z_dr_raw,
            lib_map=lib_map, is_rerun=is_rerun,
            lib_skip_thr=float(cfg.get('lib_skip_thr', 0.80)),
            trigger_max_db_gl=float(cfg.get('trigger_max_db_gl', 0.40)),
            trigger_max_db_fi=float(cfg.get('trigger_max_db_fi', 0.40)),
            extlib_b1=extlib_b1,
        )
        if not is_rerun and len(trigger_mids) > 12:
            trigger_mids = trigger_mids[:12]
        audit['trigger_stats'] = trig_stats
        audit['n_triggered'] = len(trigger_mids)
        if not trigger_mids:
            audit['status'] = 'no_class3_triggered_mols'
            audit['wall_s'] = round(time.time() - t0, 2)
            Path(work, 'ace_d3_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
            print('[ace-D3-v14]', json.dumps(audit), flush=True)
            return audit

        dev_str = 'cuda:0' if __import__('torch').cuda.is_available() else 'cpu'
        gen_max_s = max(20.0, min(0.45 * budget_s, deadline - time.time() - 40.0))
        novel_by_mid, gen_meta = ext11.run_msnovelist_v2_v3s1_union_v11(
            trigger_mids=trigger_mids, obs_mass_map=obs_mass,
            z_s2_raw=z_s2_raw, z_ul_raw=z_ul_raw, z_dr_raw=z_dr_raw,
            existing_smis_by_mid=cur_lists, model_dir=ACE_CFG['model_dir'],
            device=dev_str, beam_size_each=int(cfg.get('beam_size_each', 32)),
            batch_size=8, max_novel_per_mol=int(cfg.get('max_novel_per_mol', 12)),
            max_seconds=gen_max_s,
        )
        audit['gen_meta'] = gen_meta
        audit['n_mols_with_novel'] = len(novel_by_mid)
        audit['n_novel_total'] = int(gen_meta.get('n_novel_total', 0))
        gc.collect()
        if not novel_by_mid:
            audit['status'] = 'no_novel_generated'
            audit['wall_s'] = round(time.time() - t0, 2)
            Path(work, 'ace_d3_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
            print('[ace-D3-v14]', json.dumps(audit), flush=True)
            return audit

        novel_cands_map = {m: [e['smiles'] for e in es] for m, es in novel_by_mid.items()}
        fi_novel, gl_novel, ma_union, fc_union = {}, {}, {}, {}

        rem_fi = deadline - time.time() - 30.0
        if rem_fi > 8.0:
            try:
                fi_res = ace_infer.run_fiora_posneg(
                    test_df=test_df, cands_by_mid=novel_cands_map, model_dir=ACE_CFG['model_dir'],
                    device=dev_str, bs_max=64, budget_s=min(65.0, rem_fi),
                    sim_mode='hybrid', avg_mode='score', apply_timstof_pos_efix=True,
                    use_multi_gpu=True, workdir=os.path.join(work, 'ace_d3_fiora_tmp'), chunk_mols=40,
                )
                fi_novel = fi_res.get('scores') or {}
            except Exception as _ef:
                audit['fi_novel_err'] = repr(_ef)[:160]

        rem_gl = deadline - time.time() - 20.0
        if rem_gl > 10.0:
            try:
                S = globals().get('_C2_E160_STATE') or {}
                gl_novel, _ = ace_infer.run_glacier_posneg(
                    test_df=test_df, cands_by_mid=novel_cands_map, model_dir=ACE_CFG['model_dir'],
                    gl_pkg=S.get('_gl_pkg'), workdir=os.path.join(work, 'ace_d3_glacier_tmp'),
                    device='cuda', budget_s=min(90.0, rem_gl), bs_max=32,
                    apply_timstof_pos_efix=True, use_multi_gpu=True, grace_s=30.0,
                )
            except Exception as _eg:
                audit['gl_novel_err'] = repr(_eg)[:160]

        _all_d3_map = {m: list(dict.fromkeys((cur_lists.get(m) or [])[:25] + [e['smiles'] for e in es])) for m, es in novel_by_mid.items()}
        fp_all_cache, _ = ext6._ensure_fp10226_cache(
            cands_by_mid=_all_d3_map, valid_mids=list(_all_d3_map.keys()),
            fp10226_cache=_ACE_STATE.get('fp10226_cache'), model_dir=ACE_CFG['model_dir'],
        )
        _ACE_STATE['fp10226_cache'] = fp_all_cache
        u_map, pk = fp_all_cache['smi_to_u'], fp_all_cache['fp_packed']

        rem_fc = deadline - time.time() - 12.0
        if rem_fc > 6.0:
            try:
                _, fc_union, _ = ext14.run_ace_fragcross_v14(
                    test_df=test_df, cands_by_mid=_all_d3_map, model_dir=ACE_CFG['model_dir'],
                    work_dir=work, device=dev_str, use_fp16_amp=True, n_rdkit_workers=1,
                    s2_weight=0.75, max_cands_per_mol=45, budget_s=min(35.0, rem_fc),
                )
            except Exception as _efc:
                audit['fc_d3_err'] = repr(_efc)[:160]

        rem_ma = deadline - time.time() - 8.0
        if rem_ma > 10.0:
            try:
                _, ma_union, _ = ext14.score_ace_msalign_super_v14(
                    test_df=test_df, cands_by_mid=_all_d3_map, model_dir=ACE_CFG['model_dir'],
                    work_dir=work, device=dev_str, fp10226_cache=fp_all_cache,
                    apply_timstof_pos_efix=True, max_cands_per_mol=45, budget_s=min(45.0, rem_ma),
                )
            except Exception as _ema:
                audit['ma_d3_err'] = repr(_ema)[:160]

        new_smiles_col = []
        for m, orig_s in zip(ids, sub[col]):
            L0 = cur_lists.get(m) or []
            nov_es = novel_by_mid.get(m)
            if not nov_es:
                new_smiles_col.append(orig_s)
                continue
            gl_m = dict(gl_state.get(m) or {}); gl_m.update(gl_novel.get(m) or {})
            fi_m = dict(fi_state.get(m) or {}); fi_m.update(fi_novel.get(m) or {})
            ma_m = ma_union.get(m) or ma_state.get(m) or {}
            fc_m = fc_union.get(m) or fc_state.get(m) or {}

            all_smis = list(dict.fromkeys(L0[:25] + [e['smiles'] for e in nov_es]))
            fp_m, fam_z = {}, []
            for fw, zmap, wbz, wcs in ((0.40, z_s2_cal, 0.65, 0.35), (0.15, z_ul_cal, 0.50, 0.50), (0.45, z_dr_cal, 0.65, 0.35)):
                zc = zmap.get(m)
                if zc is None:
                    continue
                zc = np.asarray(zc, dtype=np.float32)
                pz = 1.0 / (1.0 + np.exp(-np.clip(zc, -25.0, 25.0)))
                pn = float(np.linalg.norm(pz)) + 1e-8
                raw_bz, raw_cs = {}, {}
                for s in all_smis:
                    u = u_map.get(s)
                    if u is None:
                        continue
                    b = np.unpackbits(pk[u])[:10226].astype(np.float32)
                    raw_bz[s] = float(b @ zc)
                    raw_cs[s] = float((b @ pz) / ((float(np.linalg.norm(b)) + 1e-8) * pn))
                zbz = ext14.zscore_dict_group(all_smis, raw_bz)
                zcs = ext14.zscore_dict_group(all_smis, raw_cs)
                f_d = {s: wbz * zbz.get(s, 0.0) + wcs * zcs.get(s, 0.0) for s in all_smis if s in raw_bz}
                fam_z.append((fw, ext14.zscore_dict_group(all_smis, f_d)))
            if fam_z:
                for s in all_smis:
                    vals = [(w, d.get(s, math.nan)) for w, d in fam_z if math.isfinite(d.get(s, math.nan))]
                    if vals:
                        fp_m[s] = sum(w * v for w, v in vals) / sum(w for w, _ in vals)

            new_L, info = ext14.apply_d3_two_tier_v14(
                cur_list=L0, novel_entries=nov_es,
                gl_scores=gl_m, fi_scores=fi_m, fp_scores=fp_m, ma_scores=ma_m, fc_scores=fc_m,
                lib_max=lib_map.get(m, 0.0) if is_rerun else 0.0,
                is_extlib_b1=(m in extlib_b1),
                tier_a_enabled=bool(cfg.get('tier_a_enabled', True)),
                tier_a_lock_k=int(cfg.get('tier_a_lock_k', 15)),
                tier_a_lock_k_deep_miss=int(cfg.get('tier_a_lock_k_deep_miss', 5)),
                deep_miss_max_db_fwd=float(cfg.get('deep_miss_max_db_fwd', 0.30)),
                tier_a_max_k=int(cfg.get('top_k_inject', 6)),
                tier_b_enabled=bool(cfg.get('tier_b_enabled', True)),
                tier_b_target_rank=max(2, int(cfg.get('tier_b_target_rank', 2))),
                tier_b_cfg=cfg,
            )
            if info.get('tier_a_injected', 0) > 0:
                audit['n_tier_a_mols'] += 1
                audit['n_tier_a_injected_total'] += int(info['tier_a_injected'])
            if info.get('is_deep_miss'):
                audit['n_deep_miss_mols'] += 1
            if info.get('tier_b_promoted'):
                audit['n_tier_b_promoted'] += 1
                audit['tier_b_mids'].append(m)
            new_smiles_col.append(';'.join(new_L[:25]))

        out_df = sub.copy()
        out_df[col] = new_smiles_col
        assert len(out_df) == len(sub) and (out_df['molecule_id'].values == sub['molecule_id'].values).all()
        for s_out in out_df[col]:
            toks = [t for t in str(s_out).split(';') if t]
            assert 1 <= len(toks) <= 25 and len(set(toks)) == len(toks)

        audit['wall_s'] = round(time.time() - t0, 2)
        if not is_rerun:
            out_df.to_csv(Path(work) / 'ace_d3_dryrun.csv', index=False)
            audit['status'] = 'commit_dryrun_ok'
        else:
            shutil.copyfile(sub_path, Path(work) / 'submission_pre_ace_d3.csv')
            tmp = Path(work) / 'submission.ace_d3_tmp.csv'
            out_df.to_csv(tmp, index=False)
            assert pd.read_csv(tmp, dtype=str, keep_default_na=False).equals(out_df)
            os.replace(tmp, sub_path)
            audit['status'] = 'applied'
    except Exception as exc:
        traceback.print_exc()
        audit['status'] = f'error: {repr(exc)[:200]}'
        if not is_rerun:
            raise
    finally:
        Path(work, 'ace_d3_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
        print('[ace-D3-v14]', json.dumps(audit), flush=True)
    return audit


_ace_run_upgrade_d3_v14()
"""
    return _v5._compress_code_cell(src, "Upgrade D3 THIRD (v14): Graceful 4-Family MSNovelist v2 + v3s1")


# ==============================================================================
# Full Ace v14 Notebook Assembler
# ==============================================================================
def build_notebook_v14(
    base_nb_path: Path = DEFAULT_BASE_NB,
    base_meta_path: Path = DEFAULT_BASE_META,
    cfg: dict[str, Any] | None = None,
    ace_v14_ext_path: Path = DEFAULT_ACE_V14_EXT,
    ace_px_ext_path: Path = DEFAULT_ACE_PX_EXT,
    out_dir: Path = SCRIPT_DIR / "build" / "casmi26-ace-v14",
    kernel_slug: str = "nischaydnk/casmi26-ace-v14-gold",
    title: str = "casmi26-ace-v14-gold",
    is_private: bool = True,
) -> tuple[Path, Path]:
    if cfg is None:
        cfg = json.loads(DEFAULT_CONFIG_V14.read_text(encoding="utf-8"))

    nb = json.loads(base_nb_path.read_text(encoding="utf-8"))
    cells = nb["cells"]
    assert len(cells) == 43, f"Expected 43 cells in sanpier-0531 base, got {len(cells)}"
    assert "analog_cands.json" in "".join(cells[33]["source"])
    assert "b85decode(" in "".join(cells[34]["source"])
    assert "_E160_CELL35_Z" in "".join(cells[37]["source"])
    assert "def _weak_group" in "".join(cells[38]["source"])
    assert "STRAT_ON" in "".join(cells[39]["source"])
    assert "_C2_E160_STATE" in "".join(cells[41]["source"])
    assert "000-v66ag-proof.json" in "".join(cells[42]["source"])

    rt_cfg = cfg.get("runtime_surgery") or {}
    assert not bool(rt_cfg.get("skip_e160_redundant_ice_gl", False))
    assert not bool(rt_cfg.get("patch_v4g_pubchem_fpi", False))
    patch_vt0_skip = bool(rt_cfg.get("patch_vt0_skip_restpos", True))

    cell7_out = copy.deepcopy(cells[7])
    cell33_out = copy.deepcopy(cells[33])
    cell34_out = _v6._patch_vt0_cell(cells[34], enable_10226_blend=False, enable_skip_restpos=patch_vt0_skip)
    cell37_patched = _v5._patch_e160_cell(cells[37], skip_redundant_ice_gl=False)
    cell39_untouched = copy.deepcopy(cells[39])

    ace_v14_ext_src = ace_v14_ext_path.read_text(encoding="utf-8")
    ace_px_ext_src = ace_px_ext_path.read_text(encoding="utf-8")

    cell_ace_md = _v5._make_cell(
        "markdown",
        f"## Team Ace v14 (`{cfg.get('version_tag', 'ace_v14')}`)\n\n"
        "- **Untouched `sanpier-0531` Foundation**: `v4g`, `e160`, and `STRAT` 100% preserved.\n"
        "- **Model v10 (`nischaydnk/casmi26-ace-models/pyTorch/v1/10`)**: 100% offline **27-Model Super-Ensemble** "
        "(+5-fold FP16 `Ace-GLACIER-v3-HardContr` + 5-fold ZERO-FP `Ace-PhysCross-SetX`).\n"
        "- **Early `lib>=0.80` Skip + Stage-1/2 Unified Top-50 Pool**: skips library hits BEFORE heavy GPU scoring, "
        "expands non-lib mols to Top-50 (`poststrat[:25]` + Top-25 novel from 4-Way PubChem 106M + VT0 + `e004` + Analog).\n"
        "- **Bug-Free Order (`C2 -> C1 -> D3`)**: Calibrated C2 Rank-1 Unlock FIRST (ZERO silent hard-blocks) -> "
        "Cross-Formula C1 Ranks 2-25 (`-log1p(ix) + 0.45*sig`, balanced 27-model weights) SECOND -> Graceful D3 THIRD.\n",
    )

    cell_ace_boot = _build_ace_v14_bootstrap_cell(cfg, ace_v14_ext_src, ace_px_ext_src)
    cell_sync = _build_poststrat_sync_cell_v14()
    # Run 3-Fam FP10226 FIRST so z_s2_cal/z_ul_cal/z_dr_cal feed Stage-1/2 4-Way PubChem FPI scan!
    cell_up_b = _v7._build_upgrade_b_cell_v7()
    cell_s12_ma = _build_stage12_expansion_and_msalign_cell_v14()
    # Heavy Stage-3 forward physics & orthogonal neural stack on unified Top-50 S3_pool!
    cell_up_gpx = _build_upgrade_fiora_physcross_cell_v14()
    cell_up_a = _build_upgrade_a_glacier_v14()  # 5-fold Ace-GLACIER-v3-HardContr on ALL 50 S3_pool cands (NO [:25] cap!)
    cell_up_f = _v5._build_upgrade_f_cell()  # IsomerCross on Top-25
    cell_up_d = _v5._build_upgrade_d_cell()  # ICEBERG-PosNeg on S['_ice_cands_by_mid'] (Top-25!)
    cell_up_n = _build_upgrade_n_cosmorin_cell_v14()  # Cosmorin 8-arch on Top-50!
    cell_up_fc = _build_upgrade_fc_fragcross_cell_v14()  # FragCross-GNN on Top-50!
    # Final ranking: C2 FIRST -> C1 Cross-Formula SECOND -> D3 THIRD!
    cell_up_c2 = _build_upgrade_c2_first_cell_v14()
    cell_up_c1 = _build_upgrade_c1_after_c2_cell_v14()
    cell_up_d3 = _build_upgrade_d3_cell_v14()

    new_cells = (
        cells[:7]
        + [cell_ace_boot, cell7_out]
        + cells[8:33]
        + [cell33_out, cell34_out]
        + cells[35:37]
        + [cell_ace_md]
        + [cell37_patched]
        + [cells[38], cell39_untouched]
        + [cell_sync, cell_up_b, cell_s12_ma, cell_up_gpx, cell_up_a, cell_up_f, cell_up_d, cell_up_n, cell_up_fc]
        + [cell_up_c2, cell_up_c1, cell_up_d3]
        + [cells[42]]
    )

    out_nb = copy.deepcopy(nb)
    out_nb["cells"] = new_cells

    for idx, c in enumerate(out_nb["cells"]):
        if c.get("cell_type") == "code":
            ast.parse("".join(c.get("source", [])), filename=f"v14_cell_{idx:02d}.py")

    out_dir.mkdir(parents=True, exist_ok=True)
    nb_fname = f"{kernel_slug.split('/')[-1]}.ipynb"
    out_nb_path = out_dir / nb_fname
    out_nb_path.write_text(json.dumps(out_nb, separators=(",", ":")), encoding="utf-8")
    nb_bytes = out_nb_path.stat().st_size
    assert nb_bytes < 1_048_576, f"Notebook {out_nb_path} exceeds Kaggle 1 MiB limit: {nb_bytes:,} bytes!"

    base_meta = json.loads(base_meta_path.read_text(encoding="utf-8"))
    ds_sources = list(base_meta.get("dataset_sources") or [])
    for extra_ds in cfg.get("extra_dataset_sources") or []:
        if extra_ds and extra_ds not in ds_sources:
            ds_sources.append(extra_ds)
    assert "cosmorin/casmi26-neon-3neural-scorers" in ds_sources

    mdl_sources = list(base_meta.get("model_sources") or [])
    model_src = cfg.get("model_source_slug")
    if model_src and model_src not in mdl_sources:
        mdl_sources.append(model_src)

    out_meta = {
        "id": kernel_slug,
        "title": title,
        "code_file": nb_fname,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": bool(is_private),
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "keywords": ["gpu"],
        "dataset_sources": ds_sources,
        "kernel_sources": list(base_meta.get("kernel_sources") or []),
        "competition_sources": list(base_meta.get("competition_sources") or ["enveda-CASMI26-molecule-id-mass-spectra"]),
        "model_sources": mdl_sources,
        "docker_image": base_meta.get("docker_image"),
        "machine_shape": "NvidiaTeslaT4",
    }
    out_meta_path = out_dir / "kernel-metadata.json"
    out_meta_path.write_text(json.dumps(out_meta, indent=2), encoding="utf-8")
    return out_nb_path, out_meta_path


def main() -> int:
    ap = argparse.ArgumentParser(description="Build Team Ace v14 Kaggle submission notebook")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG_V14)
    ap.add_argument("--ace-v14-ext", type=Path, default=DEFAULT_ACE_V14_EXT)
    ap.add_argument("--ace-px-ext", type=Path, default=DEFAULT_ACE_PX_EXT)
    ap.add_argument("--out-dir", type=Path, default=SCRIPT_DIR / "build" / "casmi26-ace-v14")
    ap.add_argument("--kernel-slug", type=str, default="nischaydnk/casmi26-ace-v14-gold")
    ap.add_argument("--title", type=str, default="casmi26-ace-v14-gold")
    args = ap.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    nb_p, meta_p = build_notebook_v14(
        cfg=cfg,
        ace_v14_ext_path=args.ace_v14_ext,
        ace_px_ext_path=args.ace_px_ext,
        out_dir=args.out_dir,
        kernel_slug=args.kernel_slug,
        title=args.title,
        is_private=True,
    )
    nb_obj = json.loads(nb_p.read_text(encoding="utf-8"))
    meta_obj = json.loads(meta_p.read_text(encoding="utf-8"))
    print(
        f"[build-v14] SUCCESS: {nb_p} ({len(nb_obj['cells'])} cells, {nb_p.stat().st_size:,} B = {nb_p.stat().st_size / 1e3:.1f} KB < 1048.6 KB)\n"
        f"[build-v14] Metadata: {meta_p} | id={meta_obj['id']} | datasets={len(meta_obj['dataset_sources'])} | models={meta_obj['model_sources']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
