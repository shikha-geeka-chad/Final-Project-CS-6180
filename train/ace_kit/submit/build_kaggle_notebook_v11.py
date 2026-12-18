#!/usr/bin/env python3
"""Build Team Ace v11a (`casmi26-ace-v11a-msalign`) & v11b (`casmi26-ace-v11b-gold`) Kaggle Notebooks.

Combines:
  1. Bug-free `Ace v10-neon` foundation (`v4g` Cell 34 & `STRAT` Cell 39 100% byte-identical, untouched `e160`
     with original `ICE+GL`, Cut #3 `VT0 ONLY_MIDS`, `ExtLib-Mega` OFF, `Harvester` OFF).
  2. Model `v7` (`nischaydnk/casmi26-ace-models/pyTorch/v1/7`, 4.72 GB FP16) + `cosmorin/casmi26-neon-3neural-scorers`.
  3. NEW Upgrade M (`Ace-MSAlign+ Super`, 100% offline `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`):
     5-fold `v4_allpol_hyb` + 5-fold `v3_bins_lm` + zero-shot pretrained `MSAlign+` + `DreaMS_embedding` FP16 +
     offline `MolDeBERTa-base-123M-mtr` & `ChemBERTa-77M-MTR`.
  4. Post-STRAT 23-Model Mode-Aware Hybrid Z-RRF `C1` (`KEEP1=True`, `sig_scale=1.55`, `0.75*z + 0.25*RRF_k4`,
     `msalign_alpha`: `pos_only=0.14, dual_mode=0.10, neg_only=0.00, na_k=0.00`).
  5. Upgraded `C2`:
     - `v11a`: `Blind11+Cosmo+MSAlign` (`cap_covered=0, cap_weak=0, lib_guard=0.825`).
     - `v11b`: `Blind11+Cosmo+MSAlign` PLUS 6-Family `weak/restpos` Rank-1 Unlock (`enable_weak_swap=True`,
       `cap_weak=12`, `cap_covered=0`, `lib_guard=0.825`, `GL/FI/ICE/Cosmo8/3FamFP/AceMSAlign+`).
  6. Upgraded `D3`: `MSNovelist-10226 v2 + v3s1` (`B=32+32` union, `lock_k=15`):
     - `v11a`: Tail-Only (`tier_b_enabled=False`, `max_db <= 0.40`).
     - `v11b`: Optional 3-Family Strictly-Gated Tier-B (Rank 1 or Rank 2, `max_db <= 0.35`, `GL+FI+AceMSAlign+`).

Does NOT push or submit anything to Kaggle.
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
import build_kaggle_notebook_v10_neon as _v10

DEFAULT_BASE_NB = _v5.DEFAULT_BASE_NB
DEFAULT_BASE_META = _v5.DEFAULT_BASE_META
DEFAULT_ACE_V11_EXT = SCRIPT_DIR / "ace_v11_ext.py"
DEFAULT_CONFIG_V11A = SCRIPT_DIR / "v11a_msalign_config.json"


# ==============================================================================
# Ace v11 Bootstrap Cell (Pre-RDKit Safe + Embedded ace_v11_ext.py + Offline Env)
# ==============================================================================
def _build_ace_v11_bootstrap_cell(cfg: dict[str, Any], ace_v11_ext_src: str) -> dict[str, Any]:
    ast.parse(ace_v11_ext_src, filename="ace_v11_ext.py")

    # Hard bug-free invariants enforced at build time
    rt = cfg.get("runtime_surgery") or {}
    assert not bool(rt.get("skip_e160_redundant_ice_gl", False)), "v11 HARD RULE: skip_e160_redundant_ice_gl MUST be False!"
    assert not bool(rt.get("patch_v4g_pubchem_fpi", False)), "v11 HARD RULE: patch_v4g_pubchem_fpi MUST be False!"
    assert not bool(rt.get("patch_vt0_10226_logits", False)), "v11 HARD RULE: patch_vt0_10226_logits MUST be False!"
    assert not bool((cfg.get("extlib_mega") or {}).get("enabled", False)), "v11 HARD RULE: extlib_mega MUST be disabled!"
    assert not bool((cfg.get("harvester") or {}).get("enabled", False)), "v11 HARD RULE: harvester MUST be disabled!"
    assert bool((cfg.get("fusion") or {}).get("keep1", True)), "v11 HARD RULE: fusion.keep1 MUST be True!"
    assert bool((cfg.get("fusion") or {}).get("hybrid_zrrf", True)), "v11 HARD RULE: hybrid_zrrf MUST be True!"
    assert not bool((cfg.get("fusion") or {}).get("unit_var_lin", False)), "v11 HARD RULE: unit_var_lin MUST be False!"
    assert int((cfg.get("swap") or {}).get("cap_covered", 0)) == 0, "v11 HARD RULE: swap.cap_covered MUST be 0!"
    assert not bool((cfg.get("swap") or {}).get("enable_covered_swap", False)), "v11 HARD RULE: enable_covered_swap MUST be False!"
    assert int((cfg.get("class3_msnovelist") or {}).get("tier_a_lock_k", 15)) == 15, "v11 HARD RULE: D3 lock_k MUST be 15!"

    v11_bundle = {"ace_v11_ext.py": _v5._minify_python_for_embed(ace_v11_ext_src)}
    bundle_bytes = json.dumps(v11_bundle, separators=(",", ":")).encode("utf-8")
    bundle_b85 = base64.b85encode(lzma.compress(bundle_bytes, preset=9)).decode("ascii")

    cfg_json = json.dumps(cfg, separators=(",", ":"), sort_keys=False)
    vt0_skip_flag = "1" if rt.get("patch_vt0_skip_restpos", True) else "0"
    s2_off = float((cfg.get("spec2fp_10226") or {}).get("logit_offset", 1.00))
    ul_off = float((cfg.get("ultrams_10226") or {}).get("logit_offset", 1.00))
    dr_off = float((cfg.get("dreams_10226") or {}).get("logit_offset", 1.00))

    src = f"""# ===== Team Ace v11 Bootstrap: Config + Model v7 Auto-Discovery + Offline HF + Embedded v11 Ext (<1 MiB, Pre-RDKit Safe) =====
import base64 as _ace_b64, glob as _ace_glob, importlib as _ace_il, json as _ace_json, lzma as _ace_lz, os as _ace_os, sys as _ace_sys
from pathlib import Path as _ace_Path

_ace_os.environ['HF_HUB_OFFLINE'] = '1'
_ace_os.environ['TRANSFORMERS_OFFLINE'] = '1'
_ace_os.environ['TOKENIZERS_PARALLELISM'] = 'false'

ACE_CFG = _ace_json.loads(r'''{cfg_json}''')
_ACE_STATE = {{}}
_ACE_V11_BUNDLE_Z = {bundle_b85!r}


def _ace_resolve_model_dir_v11(cfg_dir):
    cands = [
        str(cfg_dir or ''),
        '/kaggle/input/models/nischaydnk/casmi26-ace-models/pytorch/v1/7',
        '/kaggle/input/casmi26-ace-models/pytorch/v1/7',
        '/kaggle/input/models/nischaydnk/casmi26-ace-models/pyTorch/v1/7',
        '/kaggle/input/casmi26-ace-models/pyTorch/v1/7',
        '/kaggle/input/models/nischaydnk/casmi26-ace-models/PyTorch/v1/7',
    ]
    for c in cands:
        if c and _ace_os.path.isfile(_ace_os.path.join(c, 'manifest_v7.json')):
            return c
    for pat in ('manifest_v7.json', 'msnovelist_10226_v3_s1_ema_fp16.pt', 'ace_msalign_ext.py', 'ace_v7_ext.py'):
        hits = sorted(_ace_glob.glob(f'/kaggle/input/**/{{pat}}', recursive=True), key=len)
        if hits:
            return str(_ace_Path(hits[0]).parent)
    return str(cfg_dir)


def _ace_load_modules_v11(work='/kaggle/working'):
    work_p = _ace_Path(work)
    work_p.mkdir(parents=True, exist_ok=True)
    model_dir = _ace_Path(_ace_resolve_model_dir_v11(ACE_CFG.get('model_dir', '/kaggle/input/models/nischaydnk/casmi26-ace-models/pytorch/v1/7')))
    ACE_CFG['model_dir'] = str(model_dir)
    _ace_os.environ['ACE_MODEL_DIR'] = str(model_dir)
    _ace_os.environ['ACE_WORK_DIR'] = str(work_p)
    _ace_os.environ['ACE_V5_PUBCHEM_FPI'] = '0'
    _ace_os.environ['ACE_V6_VT0_10226'] = '0'
    _ace_os.environ['ACE_V6_VT0_SKIP_RESTPOS'] = '{vt0_skip_flag}'
    _ace_os.environ['ACE_V6_S2_OFFSET'] = '{s2_off:.4f}'
    _ace_os.environ['ACE_V6_UL_OFFSET'] = '{ul_off:.4f}'
    _ace_os.environ['ACE_V7_DR_OFFSET'] = '{dr_off:.4f}'

    # Always write embedded ace_v11_ext.py to work_p and prepend work_p first so embedded version is authoritative!
    v11_files = _ace_json.loads(_ace_lz.decompress(_ace_b64.b85decode(_ACE_V11_BUNDLE_Z)).decode('utf-8'))
    for fname, content in v11_files.items():
        (work_p / fname).write_text(content, encoding='utf-8')

    for d in (str(model_dir), str(work_p)):
        if d and _ace_os.path.isdir(d):
            if d in _ace_sys.path:
                _ace_sys.path.remove(d)
            _ace_sys.path.insert(0, d)

    import ace_infer
    ace_infer = _ace_il.reload(ace_infer)
    import ace_v6_ext
    ace_v6_ext = _ace_il.reload(ace_v6_ext)

    ace_v7_ext = None
    try:
        import ace_v7_ext as _av7_mod
        ace_v7_ext = _ace_il.reload(_av7_mod)
    except ModuleNotFoundError as _e_v7:
        if 'rdkit' not in str(_e_v7).lower():
            raise

    ace_v10_ext = None
    try:
        import ace_v10_ext as _av10_mod
        ace_v10_ext = _ace_il.reload(_av10_mod)
    except ModuleNotFoundError as _e_v10:
        if 'rdkit' not in str(_e_v10).lower():
            raise

    ace_v11_ext = None
    try:
        import ace_v11_ext as _av11_mod
        ace_v11_ext = _ace_il.reload(_av11_mod)
    except ModuleNotFoundError as _e_v11:
        if 'rdkit' not in str(_e_v11).lower():
            raise

    return ace_infer, ace_v6_ext, ace_v7_ext, ace_v10_ext, ace_v11_ext


ace_infer, ace_v6_ext, ace_v7_ext, ace_v10_ext, ace_v11_ext = _ace_load_modules_v11(str(globals().get('ROOT', '/kaggle/working')))
ace_v5_ext = ace_v6_ext
_cosmo_hits = sorted(_ace_glob.glob('/kaggle/input/**/em_fpformer_v1.pt', recursive=True), key=len)
_msal_ok = _ace_Path(ACE_CFG['model_dir'], 'ace_msalign', 'dreams_embedding_fp16.pt').is_file() or _ace_Path(ACE_CFG['model_dir'], 'ace_msalign.tar').is_file()
_v3s1_ok = _ace_Path(ACE_CFG['model_dir'], 'msnovelist_10226_v3_s1_ema_fp16.pt').is_file()
print(
    '[ace-v11] loaded from', ace_infer.__file__,
    '| tag=', ACE_CFG.get('version_tag'),
    '| model_dir=', ACE_CFG['model_dir'],
    '| cosmorin_dir=', (str(_ace_Path(_cosmo_hits[0]).parent) if _cosmo_hits else 'NOT_FOUND'),
    '| msalign_v7=', _msal_ok, '| msnov_v3s1=', _v3s1_ok,
    '| weak_swap=', ACE_CFG['swap'].get('enable_weak_swap', False),
    '| cap_weak=', ACE_CFG['swap'].get('cap_weak', 0),
    '| d3_tier_b=', ACE_CFG['class3_msnovelist'].get('tier_b_enabled', False),
    '| sig_scale=', ACE_CFG['fusion']['sig_scale'],
    '| v10_ext=', ace_v10_ext is not None, '| v11_ext=', ace_v11_ext is not None,
    flush=True,
)
"""
    ast.parse(src, filename="ace_v11_bootstrap.py")
    return _v5._make_cell("code", src)


# ==============================================================================
# Post-STRAT Candidate Sync Cell (v11: reloads v7/v10/v11 ext cleanly after RDKit)
# ==============================================================================
def _build_poststrat_sync_cell_v11() -> dict[str, Any]:
    src = """# ===== Ace v11 Post-STRAT Candidate Sync (Unifies nonweak 6P + weak pre_overlay for 100% single-pass scoring) =====
def _ace_sync_poststrat_cands_v11(work=None):
    import importlib, json, os, sys
    from pathlib import Path
    import pandas as pd

    work = str(work or globals().get('ROOT', '/kaggle/working'))
    is_rerun = bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))

    for _d in (str(ACE_CFG.get('model_dir', '')), work):
        if _d and os.path.isdir(_d):
            if _d in sys.path:
                sys.path.remove(_d)
            sys.path.insert(0, _d)
    for _mod_name in ('ace_v7_ext', 'ace_v10_ext', 'ace_v11_ext'):
        if globals().get(_mod_name) is None:
            globals()[_mod_name] = importlib.reload(importlib.import_module(_mod_name))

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

    orig_fc = S.get('_fc_cands_by_mid') or {}
    orig_ice = S.get('_ice_cands_by_mid') or {}
    S['_e160_orig_fc_cands_by_mid'] = dict(orig_fc)
    S['_e160_orig_ice_cands_by_mid'] = dict(orig_ice)

    if is_rerun:
        active_mids = [m for m, L in post_lists.items() if len(L) >= 2]
    else:
        smoke_keys = list(orig_fc.keys()) if orig_fc else list(post_lists.keys())[:12]
        active_mids = [str(m) for m in smoke_keys if len(post_lists.get(str(m)) or ()) >= 2]

    synced = {m: list(post_lists[m]) for m in active_mids}
    S['_fc_cands_by_mid'] = synced
    S['_ice_cands_by_mid'] = synced

    try:
        weak_mids = set(globals()['_weak_group'](work)) if callable(globals().get('_weak_group')) else set()
    except Exception:
        weak_mids = set()
    _ACE_STATE['weak_mids'] = weak_mids
    _ACE_STATE['poststrat_lists'] = post_lists

    n_ice_orig = sum(1 for v in (S.get('_ice_out') or {}).values() if isinstance(v, dict) and any(x is not None for x in v.values()))
    n_gl_orig = sum(1 for v in (S.get('_gl_out') or {}).values() if isinstance(v, dict) and any(x is not None for x in v.values()))
    info = {
        'stage': 'ace_v11_poststrat_sync',
        'rerun': is_rerun,
        'n_active_mols': len(synced),
        'n_weak_active': sum(1 for m in synced if m in weak_mids),
        'n_nonweak_active': sum(1 for m in synced if m not in weak_mids),
        'e160_orig_ice_mols': n_ice_orig,
        'e160_orig_gl_mols': n_gl_orig,
    }
    print('[ace-v11-sync]', json.dumps(info), flush=True)
    return info


_ace_sync_poststrat_cands_v11()
"""
    return _v5._compress_code_cell(src, "Ace v11 Post-STRAT Candidate Sync (nonweak 6P + weak pre_overlay)")


# ==============================================================================
# Upgrade M (v11): Offline 5-Fold Ace-MSAlign+ Super (v4 + v3 + Pretrained MSAlign+)
# ==============================================================================
def _build_upgrade_m_msalign_cell_v11() -> dict[str, Any]:
    src = """# ===== Upgrade M (v11): Offline 5-Fold Ace-MSAlign+ Super (v4_allpol_hyb + v3_bins_lm + Zero-Shot MSAlign+) =====
def _ace_run_upgrade_m_msalign_v11(work=None):
    import gc, importlib, json, os, sys, time, traceback
    from pathlib import Path
    import pandas as pd
    import torch

    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'

    t0 = time.time()
    work = str(work or globals().get('ROOT', '/kaggle/working'))
    cfg = ACE_CFG.get('ace_msalign_super', {})
    is_rerun = bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))
    el_h = (t0 - float(globals().get('NB_T0', t0))) / 3600.0

    if globals().get('ace_v11_ext') is None:
        for _d in (str(ACE_CFG.get('model_dir', '')), work):
            if _d and os.path.isdir(_d) and _d not in sys.path:
                sys.path.insert(0, _d)
        globals()['ace_v11_ext'] = importlib.reload(importlib.import_module('ace_v11_ext'))
    ext11 = globals()['ace_v11_ext']

    audit = {
        'stage': 'upgrade_m_v11_ace_msalign_super', 'status': 'init',
        'rerun': is_rerun, 'session_h': round(el_h, 3),
    }
    if not cfg.get('enabled', True):
        audit['status'] = 'disabled'
        Path(work, 'ace_msalign_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
        print('[ace-M-v11]', json.dumps(audit), flush=True)
        return audit

    if is_rerun and el_h > float(cfg.get('start_max_h', 8.48)):
        audit['status'] = f'skipped_session_h_{el_h:.2f}'
        Path(work, 'ace_msalign_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
        print('[ace-M-v11]', json.dumps(audit), flush=True)
        return audit

    try:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        S = globals().get('_C2_E160_STATE') or {}
        cands_map = S.get('_fc_cands_by_mid') or {}
        if not cands_map:
            sub_p = Path(work) / 'submission.csv'
            sub = pd.read_csv(sub_p, dtype=str, keep_default_na=False)
            col = 'smiles' if 'smiles' in sub.columns else 'predicted_smiles'
            all_l = {str(r.molecule_id): [t.strip() for t in str(getattr(r, col)).split(';') if t.strip()][:25] for r in sub.itertuples(index=False)}
            cands_map = all_l if is_rerun else dict(list(all_l.items())[:12])

        comp = globals().get('COMP', None)
        if comp is not None and (Path(str(comp)) / 'test.parquet').is_file():
            test_pq = Path(str(comp)) / 'test.parquet'
        else:
            test_pq = sorted(
                [p for p in Path('/kaggle/input').rglob('test.parquet') if 'sample_submission' not in str(p)],
                key=lambda p: ('mass-spectra' not in str(p).lower(), len(str(p))),
            )[0]
        test_df = pd.read_parquet(str(test_pq))

        budget_s = float(cfg.get('budget_s_rerun', 480.0) if is_rerun else cfg.get('budget_s_commit', 240.0))
        abort_abs = (float(globals().get('NB_T0', t0)) + float(cfg.get('abort_h', 8.68)) * 3600.0) if is_rerun else None
        per_ch, super_sc, run_aud = ext11.score_ace_msalign_super_v11(
            test_df=test_df,
            cands_by_mid=cands_map,
            model_dir=ACE_CFG['model_dir'],
            work_dir=work,
            device='cuda:0' if torch.cuda.is_available() else 'cpu',
            fp10226_cache=_ACE_STATE.get('fp10226_cache'),
            apply_timstof_pos_efix=bool(cfg.get('apply_timstof_pos_efix', True)),
            budget_s=budget_s,
            deadline_abs=abort_abs,
        )
        _ACE_STATE['msalign_channels'] = per_ch
        _ACE_STATE['msalign_super'] = super_sc
        audit.update(run_aud)
        if not is_rerun:
            assert run_aud.get('n_folds_ace_msalign') == 5, f'Expected 5/5 Ace-MSAlign+ folds, got {run_aud}'
            assert run_aud.get('pretrained_ok') is True, f'Expected pretrained MSAlign+ ok, got {run_aud}'
            assert run_aud.get('n_mols_scored', 0) == len(cands_map), f'Expected all {len(cands_map)} commit mols scored: {run_aud}'
    except Exception as exc:
        traceback.print_exc()
        audit['status'] = f'error: {repr(exc)[:200]}'
        if not is_rerun:
            raise
    finally:
        Path(work, 'ace_msalign_audit.json').write_text(json.dumps(audit, indent=2, default=str), encoding='utf-8')
        print('[ace-M-v11]', json.dumps(audit, default=str), flush=True)
    return audit


_ace_run_upgrade_m_msalign_v11()
"""
    return _v5._compress_code_cell(src, "Upgrade M (v11): Offline 5-Fold Ace-MSAlign+ Super (v4 + v3 + Zero-Shot MSAlign+)")


# ==============================================================================
# Upgrade C1 (v11): Post-STRAT 23-Model Mode-Aware Hybrid Z-RRF (KEEP1=True)
# ==============================================================================
def _build_upgrade_c1_poststrat_cell_v11() -> dict[str, Any]:
    src = """# ===== Upgrade C1 (v11): Post-STRAT 23-Model Mode-Aware Hybrid Z-RRF (sig=1.55, KEEP1=True) =====
def _ace_run_upgrade_c1_poststrat_v11(work=None):
    import importlib, json, math, os, shutil, sys, time, traceback
    from pathlib import Path
    import pandas as pd

    t0 = time.time()
    work = str(work or globals().get('ROOT', '/kaggle/working'))
    cfg = ACE_CFG.get('fusion', {})
    cfg_cosmo = ACE_CFG.get('cosmorin_neon', {})
    audit = {
        'stage': 'upgrade_c1_v11_23m_hybrid_zrrf_fusion', 'status': 'init',
        'post_strat': True, 'keep1': bool(cfg.get('keep1', True)),
        'hybrid_zrrf': bool(cfg.get('hybrid_zrrf', True)),
        'rrf_alpha': float(cfg.get('rrf_alpha', 0.25)),
        'k_rrf': float(cfg.get('k_rrf', 4.0)),
        'sig_scale': float(cfg.get('sig_scale', 1.55)),
        'unit_var_lin': bool(cfg.get('unit_var_lin', False)),
        'lib_shield_tau': float(cfg.get('lib_shield_tau', 0.80)),
        'n_lib_shielded': 0,
        'n_mode_pos_only': 0, 'n_mode_neg_only': 0, 'n_mode_dual_mode': 0, 'n_mode_na_k': 0,
        'n_with_orig_gl': 0, 'n_with_orig_ice': 0, 'n_with_cosmorin': 0, 'n_with_all8_cosmorin': 0,
        'n_with_msalign': 0,
        'n_weak_reranked': 0, 'n_nonweak_reranked': 0, 'n_changed': 0, 'n_r1_changed': 0,
    }
    if not cfg.get('enabled', True):
        audit['status'] = 'disabled'
        print('[ace-C1-v11]', json.dumps(audit), flush=True)
        return audit

    is_rerun = bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))
    for _mn in ('ace_v10_ext', 'ace_v11_ext'):
        if globals().get(_mn) is None:
            for _d in (str(ACE_CFG.get('model_dir', '')), work):
                if _d and os.path.isdir(_d) and _d not in sys.path:
                    sys.path.insert(0, _d)
            globals()[_mn] = importlib.reload(importlib.import_module(_mn))
    ext10 = globals()['ace_v10_ext']
    ext11 = globals()['ace_v11_ext']

    glpn_out = _ACE_STATE.get('gl_posneg') or {}
    icepn_out = _ACE_STATE.get('ice_posneg') or {}
    fiora_out = _ACE_STATE.get('fiora_posneg') or {}
    s10_ch = str(ACE_CFG.get('spec2fp_10226', {}).get('channel', 'fused'))
    s10_out = _ACE_STATE.get(f's2fp10226_{s10_ch}') or _ACE_STATE.get('s2fp10226_fused') or {}
    s10_bz_out = _ACE_STATE.get('s2fp10226_bz') or {}
    u10_ch = str(ACE_CFG.get('ultrams_10226', {}).get('channel', 'fused'))
    u10_out = _ACE_STATE.get(f'ultrams10226_{u10_ch}') or _ACE_STATE.get('ultrams10226_fused') or {}
    u10_bz_out = _ACE_STATE.get('ultrams10226_bz') or {}
    d10_ch = str(ACE_CFG.get('dreams_10226', {}).get('channel', 'fused'))
    d10_out = _ACE_STATE.get(f'dreams10226_{d10_ch}') or _ACE_STATE.get('dreams10226_fused') or {}
    d10_bz_out = _ACE_STATE.get('dreams10226_bz') or {}
    icx_out = _ACE_STATE.get('isomercross') or {}
    cosmo_all = _ACE_STATE.get('cosmorin_scores') or {}
    msal_ch = _ACE_STATE.get('msalign_channels') or {}
    mol_mass_map = _ACE_STATE.get('mol_mass') or {}
    mol_ha_map = _ACE_STATE.get('mol_heavy_atoms') or {}
    high_mass_da = float(cfg.get('high_mass_da', 550.0))

    S = globals().get('_C2_E160_STATE') or {}
    v10_out = S.get('_v10_out') or {}
    v9_out = S.get('_v9_out') or {}
    cp_out = S.get('_cp_out') or {}
    v11_out = S.get('_v11_out') or {}
    orig_gl_out = S.get('_gl_out') or {}
    orig_ice_out = S.get('_ice_out') or {}

    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import rdMolDescriptors
        RDLogger.DisableLog('rdApp.*')

        comp = globals().get('COMP', None)
        if comp is not None and (Path(str(comp)) / 'test.parquet').is_file():
            tpq = Path(str(comp)) / 'test.parquet'
        else:
            hits = sorted(
                [p for p in Path('/kaggle/input').rglob('test.parquet') if 'sample_submission' not in str(p)],
                key=lambda p: ('mass-spectra' not in str(p).lower(), len(str(p))),
            )
            tpq = hits[0] if hits else None
        if tpq is not None and tpq.is_file():
            mol_mode_map = ext10.compute_query_mode_groups_v10(pd.read_parquet(tpq))
            _ACE_STATE['mol_mode_group'] = mol_mode_map
        else:
            mol_mode_map = dict(_ACE_STATE.get('mol_mode_group') or {})

        weak_mids = set(_ACE_STATE.get('weak_mids') or ())
        if not weak_mids and callable(globals().get('_weak_group')):
            try:
                weak_mids = set(globals()['_weak_group'](work))
            except Exception:
                weak_mids = set()

        sub_path = Path(work) / 'submission.csv'
        sub_cur = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
        col = 'smiles' if 'smiles' in sub_cur.columns else 'predicted_smiles'

        keep1 = bool(cfg.get('keep1', True))
        min_cov = int(cfg.get('min_covered', 2))
        rrf_alpha = float(cfg.get('rrf_alpha', 0.25)) if bool(cfg.get('hybrid_zrrf', True)) else 0.0
        k_rrf = float(cfg.get('k_rrf', 4.0))
        weighted_rrf = bool(cfg.get('weighted_rrf', True))
        sig_scale = float(cfg.get('sig_scale', 1.55))
        unit_var_lin = bool(cfg.get('unit_var_lin', False))
        lib_shield_tau = float(cfg.get('lib_shield_tau', 0.80))
        assert keep1, 'Ace v11 Post-STRAT C1 strictly requires KEEP1=True!'
        assert not unit_var_lin, 'Ace v11 strictly requires unit_var_lin=False!'

        lib_map = {}
        ev_p = Path(work) / 'frozen_candidate_evidence.parquet'
        if ev_p.is_file():
            ev = pd.read_parquet(ev_p, columns=['molecule_id', 'library_max'])
            lib_map = {str(k): float(v) for k, v in ev.groupby('molecule_id')['library_max'].max().items()}
        lg = globals().get('LIB_MAX')
        if isinstance(lg, dict):
            for k, v in lg.items():
                lib_map[str(k)] = max(lib_map.get(str(k), 0.0), float(v))

        _fm_cache = {}
        def _calc_fm(s):
            if s not in _fm_cache:
                try:
                    m_rd = Chem.MolFromSmiles(s) if s else None
                    _fm_cache[s] = rdMolDescriptors.CalcMolFormula(m_rd) if m_rd is not None else ''
                except Exception:
                    _fm_cache[s] = ''
            return _fm_cache[s]

        def _has_cov(d, smis):
            if not isinstance(d, dict) or not d:
                return False
            cnt = 0
            for s in smis:
                v = d.get(s)
                if v is not None and isinstance(v, (int, float)) and math.isfinite(float(v)):
                    cnt += 1
                    if cnt >= 2:
                        return True
            return False

        new_preds = []
        for row in sub_cur.itertuples(index=False):
            mid = str(row.molecule_id)
            cur_str = str(getattr(row, col))
            cur_L = [t.strip() for t in cur_str.split(';') if t.strip()][:25]
            if len(cur_L) < 3:
                new_preds.append(cur_str)
                continue
            if is_rerun and lib_shield_tau > 0.0 and float(lib_map.get(mid, 0.0)) >= lib_shield_tau:
                audit['n_lib_shielded'] += 1
                new_preds.append(cur_str)
                continue

            m_da = mol_mass_map.get(mid)
            ha_m = int(mol_ha_map.get(mid, 0))
            is_hm = bool(m_da is not None and float(m_da) > high_mass_da)
            d_s10 = (s10_bz_out.get(mid) or s10_out.get(mid) or {}) if is_hm else (s10_out.get(mid) or {})
            d_u10 = (u10_bz_out.get(mid) or u10_out.get(mid) or {}) if is_hm else (u10_out.get(mid) or {})
            d_d10 = (d10_bz_out.get(mid) or d10_out.get(mid) or {}) if is_hm else (d10_out.get(mid) or {})

            mg = mol_mode_map.get(mid)
            if mg not in ('pos_only', 'neg_only', 'dual_mode', 'na_k'):
                mg = 'pos_only' if ext10.is_covered_runtime_sanpier(mid, S) else 'neg_only'
            audit[f'n_mode_{mg}'] = audit.get(f'n_mode_{mg}', 0) + 1

            d_ogl = orig_gl_out.get(mid) or {}
            d_oice = orig_ice_out.get(mid) or {}
            if _has_cov(d_ogl, cur_L[1:]):
                audit['n_with_orig_gl'] += 1
            if _has_cov(d_oice, cur_L[1:]):
                audit['n_with_orig_ice'] += 1

            d_mv4 = (msal_ch.get('ace_msalign_v4') or {}).get(mid) or {}
            d_mpre = (msal_ch.get('pretrained_msalign') or {}).get(mid) or {}
            d_mv4v3 = (msal_ch.get('ace_msalign_v4v3') or {}).get(mid) or {}
            has_ma = _has_cov(d_mv4, cur_L[1:]) or _has_cov(d_mpre, cur_L[1:])
            if has_ma:
                audit['n_with_msalign'] += 1

            dmap = {
                'orig_gl': d_ogl, 'orig_ice': d_oice,
                'gl_posneg': glpn_out.get(mid) or {},
                'fiora_posneg': fiora_out.get(mid) or {},
                'ice_posneg': icepn_out.get(mid) or {},
                'v10': v10_out.get(mid) or {}, 'v9': v9_out.get(mid) or {},
                'cp': cp_out.get(mid) or {}, 'v11': v11_out.get(mid) or {},
                's2fp_10226': d_s10, 'ultrams_10226': d_u10, 'dreams_10226': d_d10,
                'isomercross': icx_out.get(mid) or {},
                'ace_msalign_v4': d_mv4,
                'pretrained_msalign': d_mpre,
                'ace_msalign_v4v3': d_mv4v3,
            }
            n_c_cov = 0
            for cm in ext10.COSMO_MODEL_NAMES:
                dc = (cosmo_all.get(cm) or {}).get(mid) or {}
                dmap[cm] = dc
                if _has_cov(dc, cur_L[1:]):
                    n_c_cov += 1
            if n_c_cov > 0:
                audit['n_with_cosmorin'] += 1
            if n_c_cov == 8:
                audit['n_with_all8_cosmorin'] += 1

            wmap = ext11.select_v11_23model_weights(
                mg, cfg_fusion=cfg, cfg_cosmo=cfg_cosmo,
                neutral_mass=m_da, max_heavy_atoms=ha_m, high_mass_da=high_mass_da,
                has_cosmorin=(n_c_cov > 0), has_msalign=has_ma,
            )
            tail = cur_L[1:]
            sdicts, lams = [], []
            for name, w in wmap.items():
                wf = float(w)
                if wf <= 0.0:
                    continue
                d = dmap.get(name)
                if _has_cov(d, tail):
                    sdicts.append(d)
                    lams.append(wf)

            if sdicts:
                fms = [_calc_fm(s) for s in tail]
                base_sc = [1.0 / (i + 2) for i in range(len(tail))]
                order = ext10.rerank_multi_hybrid_zrrf_v10(
                    tail, base_sc, fms, sdicts, lams,
                    top_n=len(tail), min_covered=min_cov,
                    rrf_alpha=rrf_alpha, k_rrf=k_rrf, weighted_rrf=weighted_rrf,
                    sig_scale=sig_scale, unit_var_lin=unit_var_lin,
                )
                reord = [cur_L[0]] + [tail[i] for i in order]
            else:
                reord = list(cur_L)

            if mid in weak_mids:
                audit['n_weak_reranked'] += 1
            else:
                audit['n_nonweak_reranked'] += 1

            assert reord[0] == cur_L[0], f'KEEP1 violated for {mid}!'
            assert 1 <= len(reord) <= 25 and len(set(reord)) == len(reord)
            new_str = ';'.join(reord)
            if new_str != cur_str:
                audit['n_changed'] += 1
                if reord[0] != cur_L[0]:
                    audit['n_r1_changed'] += 1
            new_preds.append(new_str)

        out_df = sub_cur.copy()
        out_df[col] = new_preds
        assert len(out_df) == len(sub_cur) and (out_df['molecule_id'].values == sub_cur['molecule_id'].values).all()
        assert audit['n_r1_changed'] == 0

        shutil.copyfile(sub_path, Path(work) / 'submission_pre_ace_fuse_v11.csv')
        tmp = Path(work) / 'submission.ace_fuse_v11_tmp.csv'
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
        print('[ace-C1-v11]', json.dumps(audit), flush=True)
    return audit


_ace_run_upgrade_c1_poststrat_v11()
"""
    return _v5._compress_code_cell(src, "Upgrade C1 (v11): Post-STRAT 23-Model Mode-Aware Hybrid Z-RRF Fusion")


# ==============================================================================
# Upgrade C2 (v11): Blind11+Cosmo+MSAlign + Optional v11b 6-Family Weak Unlock
# ==============================================================================
def _build_upgrade_c2_cell_v11() -> dict[str, Any]:
    src = """# ===== Upgrade C2 (v11): sanpier_verbatim + Blind11+Cosmo+MSAlign + Optional 6-Fam Weak Unlock (cap_covered=0) =====
import collections as _c2c, importlib as _c2il, json as _c2j, math as _c2m, os as _c2o, sys as _c2sys, time as _c2t, traceback as _c2tb
import numpy as _c2np
import pandas as _c2pd

_C2_BAD = frozenset(('', 'C', 'CC', 'CCC'))
_C2_BASE4 = ('_v10_out', '_v9_out', '_cp_out', '_v11_out')
_C2_LAMS_A = (0.48, 0.22, 0.16, 0.14)


class _C2Abort(Exception):
    pass


def _c2_f(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return _c2m.nan
    return v if _c2m.isfinite(v) else _c2m.nan


def _c2_chem():
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog('rdApp.*')
    te = rdMolStandardize.TautomerEnumerator()
    te.SetMaxTautomers(64)
    te.SetMaxTransforms(64)
    fc, kc = {}, {}

    def formula(s):
        if s not in fc:
            try:
                m = Chem.MolFromSmiles(s) if s else None
                fc[s] = rdMolDescriptors.CalcMolFormula(m) if m is not None else None
            except Exception:
                fc[s] = None
        return fc[s]

    def key(s):
        if s not in kc:
            try:
                m = Chem.MolFromSmiles(s) if s else None
                if m is not None:
                    Chem.RemoveStereochemistry(m)
                    k = Chem.MolToInchiKey(te.Canonicalize(m))[:14]
                else:
                    k = None
            except Exception:
                k = None
            kc[s] = k or None
        return kc[s]
    return formula, key


def _c2_z(L, d):
    a = _c2np.array([_c2_f(d.get(s)) if d else _c2m.nan for s in L], dtype=_c2np.float64)
    ok = _c2np.isfinite(a)
    if ok.sum() < 2:
        return {s: _c2m.nan for s in L}
    sd = float(_c2np.std(a[ok]))
    if sd < 1e-9:
        return {s: (0.0 if o else _c2m.nan) for s, o in zip(L, ok)}
    mu = float(_c2np.mean(a[ok]))
    return {s: ((float(v) - mu) / sd if o else _c2m.nan) for s, v, o in zip(L, a, ok)}


def _c2_lists(path):
    if not _c2o.path.isfile(path):
        return {}
    d = _c2pd.read_csv(path, dtype=str, keep_default_na=False)
    col = 'smiles' if 'smiles' in d.columns else d.columns[1]
    return {str(m): [t.strip() for t in str(x).split(';') if t.strip()] for m, x in zip(d.molecule_id, d[col])}


def _c2_extlib_r1_hits(work):
    pre = _c2_lists(_c2o.path.join(work, 'submission_pre_apex_extlib.csv'))
    post = _c2_lists(_c2o.path.join(work, 'submission_pre_uniq.csv'))
    if not pre or not post:
        return set()
    return {str(m) for m, lp in pre.items() if lp and post.get(m) and lp[0] != post[m][0]}


def _c2_libmax(work, g):
    lm = {}
    p = _c2o.path.join(work, 'frozen_candidate_evidence.parquet')
    if _c2o.path.isfile(p):
        ev = _c2pd.read_parquet(p, columns=['molecule_id', 'library_max'])
        lm = {str(k): float(v) for k, v in ev.groupby('molecule_id')['library_max'].max().items()}
    lg = g.get('LIB_MAX')
    if isinstance(lg, dict):
        for k, v in lg.items():
            lm[str(k)] = max(lm.get(str(k), 0.0), float(v))
    return lm


def _c2_rank1_lib_hits(work, guard_thr):
    hits = {}
    if guard_thr is None:
        return hits
    p = _c2o.path.join(work, 'frozen_candidate_evidence.parquet')
    if not _c2o.path.isfile(p):
        return hits
    try:
        ev = _c2pd.read_parquet(p, columns=['molecule_id', 'smiles', 'library_max'])
        for r in ev[ev['library_max'].astype(float) >= float(guard_thr)].itertuples(index=False):
            hits.setdefault(str(r.molecule_id), set()).add(str(r.smiles))
    except Exception:
        pass
    return hits


def _c2_score_dicts_for_mid_v11(mid, S, ace_state, high_mass_da, ext10):
    mol_mass_map = ace_state.get('mol_mass') or {}
    m_da = mol_mass_map.get(mid)
    is_hm = bool(m_da is not None and float(m_da) > float(high_mass_da))
    s10 = (ace_state.get('s2fp10226_bz') or {}).get(mid) if is_hm else (ace_state.get('s2fp10226_fused') or {}).get(mid)
    if not s10:
        s10 = (ace_state.get('s2fp10226_fused') or {}).get(mid) or {}
    u10 = (ace_state.get('ultrams10226_bz') or {}).get(mid) if is_hm else (ace_state.get('ultrams10226_fused') or {}).get(mid)
    if not u10:
        u10 = (ace_state.get('ultrams10226_fused') or {}).get(mid) or {}
    d10 = (ace_state.get('dreams10226_bz') or {}).get(mid) if is_hm else (ace_state.get('dreams10226_fused') or {}).get(mid)
    if not d10:
        d10 = (ace_state.get('dreams10226_fused') or {}).get(mid) or {}
    msal_ch = ace_state.get('msalign_channels') or {}
    d = {
        'v10': (S.get('_v10_out') or {}).get(mid) or {},
        'v9': (S.get('_v9_out') or {}).get(mid) or {},
        'cp': (S.get('_cp_out') or {}).get(mid) or {},
        'v11': (S.get('_v11_out') or {}).get(mid) or {},
        'orig_gl': (S.get('_gl_out') or {}).get(mid) or {},
        'orig_ice': (S.get('_ice_out') or {}).get(mid) or {},
        'gl_posneg': (ace_state.get('gl_posneg') or {}).get(mid) or {},
        'fiora_posneg': (ace_state.get('fiora_posneg') or {}).get(mid) or {},
        'ice_posneg': (ace_state.get('ice_posneg') or {}).get(mid) or {},
        'isomercross': (ace_state.get('isomercross') or {}).get(mid) or {},
        's2fp_10226': s10,
        'ultrams_10226': u10,
        'dreams_10226': d10,
        'cosmo_ens': (ace_state.get('cosmorin_ens') or {}).get(mid) or {},
        'ace_msalign_v4': (msal_ch.get('ace_msalign_v4') or {}).get(mid) or {},
        'pretrained_msalign': (msal_ch.get('pretrained_msalign') or {}).get(mid) or {},
        'ace_msalign_v4v3': (msal_ch.get('ace_msalign_v4v3') or {}).get(mid) or {},
        'ace_msalign_super': (ace_state.get('msalign_super') or {}).get(mid) or {},
    }
    cosmo_all = ace_state.get('cosmorin_scores') or {}
    for cm in ext10.COSMO_MODEL_NAMES:
        d[cm] = (cosmo_all.get(cm) or {}).get(mid) or {}
    return d


def _c2_select_blind_v11(final, S, ace_state, ext10, ext11, lib, guard, formula, key, cfg, deadline, extlib_hits=None, rank1_lib_hits=None):
    N4_all = [S.get(n) or {} for n in _C2_BASE4]
    st_sp, out_sp = _c2c.Counter(), []
    for mid, L0 in final.items():
        if _c2t.time() > deadline:
            raise _C2Abort('time guard in blind sanpier')
        L = list(dict.fromkeys(L0[:25]))
        if len(L) < 2 or L[0] in _C2_BAD or ext10.is_covered_runtime_sanpier(mid, S):
            continue
        if extlib_hits and mid in extlib_hits:
            st_sp['extlib_guarded'] += 1
            continue
        st_sp['lists'] += 1
        if guard is not None and lib.get(mid, 0.0) >= guard:
            st_sp['lib_guarded'] += 1
            continue
        N4 = [d.get(mid) or {} for d in N4_all]
        if not all(N4):
            st_sp['neural_missing'] += 1
            continue
        lead = L[0]
        fl = formula(lead)
        same = [s for s in L[1:] if s not in _C2_BAD and fl and formula(s) == fl]
        if not same:
            continue
        Z4 = [_c2_z(L, d) for d in N4]
        rl = [_c2_f(d.get(lead)) for d in N4]
        if not all(_c2m.isfinite(x) for x in rl):
            continue
        cands = []
        for c in same:
            rc = [_c2_f(d.get(c)) for d in N4]
            if not all(_c2m.isfinite(x) for x in rc) or not all(x > y for x, y in zip(rc, rl)):
                continue
            agreed = min(z[c] - z[lead] for z in Z4)
            fused = sum(l * ((z[c] if _c2m.isfinite(z[c]) else 0.0) - (z[lead] if _c2m.isfinite(z[lead]) else 0.0)) for l, z in zip(_C2_LAMS_A, Z4))
            if _c2m.isfinite(agreed) and _c2m.isfinite(fused):
                cands.append(((agreed, fused), c))
        if not cands:
            continue
        kl = key(lead)
        if kl is None:
            continue
        cands.sort(key=lambda t: (-t[0][0], -t[0][1], L.index(t[1])))
        pick = next(((m, c) for m, c in cands if key(c) is not None and key(c) != kl), None)
        if pick is None:
            continue
        (m1, m2), c = pick
        st_sp['eligible'] += 1
        out_sp.append(dict(mid=mid, lead=lead, chal=c, rank=L.index(c) + 1, metric=round(m1, 6), second=round(m2, 6), branch='blind_sanpier_verbatim', lib=round(lib.get(mid, 0.0), 4)))
    out_sp.sort(key=lambda e: (-e['metric'], -e['second'], e['mid']))
    cap_sp = int(cfg.get('cap_sanpier_blind', 15))
    chosen_sp = out_sp[:cap_sp]
    picked_mids = {e['mid'] for e in chosen_sp}

    st_ens, out_ens = _c2c.Counter(), []
    mol_modes = ace_state.get('mol_mode_group') or {}
    hm_da = float(cfg.get('high_mass_da', 550.0))
    for mid, L0 in final.items():
        if _c2t.time() > deadline:
            raise _C2Abort('time guard in blind ensemble')
        if mid in picked_mids:
            continue
        L = list(dict.fromkeys(L0[:25]))
        if len(L) < 2 or L[0] in _C2_BAD or ext10.is_covered_runtime_sanpier(mid, S):
            continue
        lead = L[0]
        is_r1_lib = bool((extlib_hits and mid in extlib_hits) or (rank1_lib_hits and lead in (rank1_lib_hits.get(mid) or ())))
        if is_r1_lib:
            st_ens['rank1_library_hit'] += 1
            continue
        fl = formula(lead)
        same = [s for s in L[1:] if s not in _C2_BAD and fl and formula(s) == fl]
        if not same:
            st_ens['no_isomer'] += 1
            continue
        sf_smis = [lead] + same
        sdicts = _c2_score_dicts_for_mid_v11(mid, S, ace_state, hm_da, ext10)
        ckeys = {s: key(s) for s in sf_smis}
        entry, rsn = ext11.evaluate_blind_ensemble_override_v11(
            sf_smis=sf_smis, score_dicts=sdicts, mode_group=str(mol_modes.get(mid, 'neg_only')),
            lib_cos=lib.get(mid, 0.0), lib_guard=guard,
            temp=float(cfg.get('blind_temp', 0.50)), tau_p=float(cfg.get('blind_tau_p', 0.35)),
            tau_fwd=float(cfg.get('blind_tau_fwd', 0.50)), min_agree=int(cfg.get('blind_min_agree', 3)),
            cosmo_blind_weight=float(cfg.get('cosmo_blind_weight', 0.15)),
            msalign_blind_weight_pos=float(cfg.get('msalign_blind_weight_pos', 0.12)),
            msalign_blind_weight_neg=float(cfg.get('msalign_blind_weight_neg', 0.00)),
            p_weights=cfg.get('p_weights'), p_weights_nak=cfg.get('p_weights_nak'),
            canon_keys=ckeys, rank1_is_library_hit=is_r1_lib,
        )
        if entry is None:
            st_ens[rsn] += 1
            continue
        st_ens['eligible'] += 1
        out_ens.append(dict(
            mid=mid, lead=entry['lead'], chal=entry['chal'], rank=L.index(entry['chal']) + 1,
            metric=entry['p_gap'], second=entry['fwd_gap'], n_agree=entry['n_agree'],
            mode_group=entry['mode_group'], used_cosmo=entry['used_cosmo'], used_msalign=entry['used_msalign'],
            branch='blind_11m_cosmo_msalign_v11', lib=round(lib.get(mid, 0.0), 4), dz=entry['dz'],
        ))
    out_ens.sort(key=lambda e: (-e['metric'], -e['second'], e['mid']))
    cap_tot = int(cfg.get('cap_blind', 25))
    rem_cap = max(0, cap_tot - len(chosen_sp))
    chosen_all = chosen_sp + out_ens[:rem_cap]
    return chosen_all, dict(sanpier=dict(st_sp, fired=len(chosen_sp)), ensemble=dict(st_ens, fired=min(len(out_ens), rem_cap)))


def _c2_select_weak_v11(final, S, ace_state, ext10, ext11, lib, guard, formula, key, cfg, cfg_fusion, cfg_cosmo, deadline, picked_mids, weak_mids, extlib_hits=None, rank1_lib_hits=None):
    st_wk, out_wk = _c2c.Counter(), []
    mol_modes = ace_state.get('mol_mode_group') or {}
    hm_da = float(cfg.get('high_mass_da', 550.0))
    for mid, L0 in final.items():
        if _c2t.time() > deadline:
            raise _C2Abort('time guard in weak unlock')
        if mid in picked_mids or mid not in weak_mids:
            continue
        L = list(dict.fromkeys(L0[:25]))
        if len(L) < 2 or L[0] in _C2_BAD:
            continue
        lead = L[0]
        is_r1_lib = bool((extlib_hits and mid in extlib_hits) or (rank1_lib_hits and lead in (rank1_lib_hits.get(mid) or ())))
        if is_r1_lib:
            st_wk['rank1_library_hit'] += 1
            continue
        fl = formula(lead)
        same = [s for s in L[1:] if s not in _C2_BAD and fl and formula(s) == fl]
        if not same:
            st_wk['no_isomer'] += 1
            continue
        sf_smis = [lead] + same
        sdicts = _c2_score_dicts_for_mid_v11(mid, S, ace_state, hm_da, ext10)
        ckeys = {s: key(s) for s in sf_smis}
        entry, rsn = ext11.evaluate_weak_6family_unlock_v11(
            sf_smis=sf_smis, score_dicts=sdicts,
            mode_group=str(mol_modes.get(mid, 'pos_only')),
            cfg_fusion=cfg_fusion, cfg_cosmo=cfg_cosmo,
            lib_cos=lib.get(mid, 0.0), lib_guard=guard,
            temp=float(cfg.get('weak_temp', 0.50)),
            tau_p=float(cfg.get('weak_tau_p', 0.50)),
            tau_fwd=float(cfg.get('weak_tau_fwd', 0.80)),
            gl_min=float(cfg.get('weak_gl_min', 0.35)),
            fi_min=float(cfg.get('weak_fi_min', 0.35)),
            ma_min=float(cfg.get('weak_ma_min', 0.00)),
            min_families=int(cfg.get('weak_min_families', 5)),
            canon_keys=ckeys, rank1_is_library_hit=is_r1_lib,
        )
        if entry is None:
            st_wk[rsn] += 1
            continue
        st_wk['eligible'] += 1
        out_wk.append(dict(
            mid=mid, lead=entry['lead'], chal=entry['chal'], rank=L.index(entry['chal']) + 1,
            metric=entry['p_gap'], second=entry['fwd_gap'], n_families=entry['n_families'],
            mode_group=entry['mode_group'], branch='weak_6fam_unlock_v11b',
            lib=round(lib.get(mid, 0.0), 4), dz=entry['dz'],
        ))
    out_wk.sort(key=lambda e: (-e['metric'], -e['second'], e['mid']))
    cap_wk = int(cfg.get('cap_weak', 0))
    chosen_wk = out_wk[:cap_wk]
    return chosen_wk, dict(st_wk, fired=len(chosen_wk))


def _ace_c2_run_v11(work='/kaggle/working', g=None):
    g = globals() if g is None else g
    cfg = ACE_CFG.get('swap', {})
    rerun = bool(g.get('IS_RERUN'))
    t0 = _c2t.time()
    el = (t0 - float(g['NB_T0'])) / 3600
    sub_path = _c2o.path.join(work, 'submission.csv')
    sub = _c2pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    assert list(sub.columns) == ['molecule_id', 'smiles'], list(sub.columns)
    ids = [str(m) for m in sub.molecule_id]

    for _mn in ('ace_v10_ext', 'ace_v11_ext'):
        if g.get(_mn) is None:
            for _d in (str(ACE_CFG.get('model_dir', '')), work):
                if _d and _c2o.path.isdir(_d) and _d not in _c2sys.path:
                    _c2sys.path.insert(0, _d)
            g[_mn] = _c2il.reload(_c2il.import_module(_mn))
    ext10 = g['ace_v10_ext']
    ext11 = g['ace_v11_ext']

    assert int(cfg.get('cap_covered', 0)) == 0, 'Ace v11 HARD RULE: cap_covered MUST be 0!'

    audit = dict(
        stage='upgrade_c2_v11_blind11_cosmo_msalign', rerun=rerun, session_h=round(el, 3),
        cap_sanpier_blind=int(cfg.get('cap_sanpier_blind', 15)), cap_blind=int(cfg.get('cap_blind', 25)),
        cap_covered=0, enable_weak_swap=bool(cfg.get('enable_weak_swap', False)),
        cap_weak=int(cfg.get('cap_weak', 0)),
        cosmo_blind_weight=float(cfg.get('cosmo_blind_weight', 0.15)),
        msalign_blind_weight_pos=float(cfg.get('msalign_blind_weight_pos', 0.12)),
        lib_guard=cfg.get('lib_guard', 0.825), molecules=len(ids),
    )
    picks, reason = {}, None
    try:
        if not cfg.get('enabled', True):
            raise _C2Abort('swap disabled in ACE_CFG')
        if rerun and el > float(cfg.get('start_max_h', 8.75)):
            raise _C2Abort(f'session {el:.2f} h > {cfg.get("start_max_h", 8.75)} h')
        deadline = float(g['NB_T0']) + float(cfg.get('abort_h', 8.85)) * 3600 if rerun else float('inf')
        S = g.get('_C2_E160_STATE')
        if not isinstance(S, dict):
            raise RuntimeError('e160 state not exported (_C2_E160_STATE missing)')
        ace_state = g.get('_ACE_STATE') or {}
        final = {m: [t for t in x.split(';') if t] for m, x in zip(ids, sub.smiles)}
        formula, key = _c2_chem()
        lib = _c2_libmax(work, g)
        guard = cfg.get('lib_guard', 0.825) if rerun else None
        extlib_hits = set(_c2_extlib_r1_hits(work))
        rank1_lib_hits = _c2_rank1_lib_hits(work, guard) if rerun else {}
        audit['n_runtime_covered'] = sum(1 for m in ids if ext10.is_covered_runtime_sanpier(m, S))
        audit['extlib_r1_hits'] = len(extlib_hits)

        sel_all = []
        if cfg.get('enable_blind_swap', True) and int(cfg.get('cap_blind', 25)) > 0:
            eb, sb = _c2_select_blind_v11(final, S, ace_state, ext10, ext11, lib, guard, formula, key, cfg, deadline, extlib_hits=extlib_hits, rank1_lib_hits=rank1_lib_hits)
            audit['blind_stats'] = sb
            sel_all.extend(eb)

        if bool(cfg.get('enable_weak_swap', False)) and int(cfg.get('cap_weak', 0)) > 0:
            weak_mids = set(ace_state.get('weak_mids') or ())
            if not weak_mids and callable(g.get('_weak_group')):
                try:
                    weak_mids = set(g['_weak_group'](work))
                except Exception:
                    weak_mids = set()
            picked_b = {e['mid'] for e in sel_all}
            ew, sw = _c2_select_weak_v11(
                final, S, ace_state, ext10, ext11, lib, guard, formula, key,
                cfg, ACE_CFG.get('fusion', {}), ACE_CFG.get('cosmorin_neon', {}),
                deadline, picked_b, weak_mids, extlib_hits=extlib_hits, rank1_lib_hits=rank1_lib_hits,
            )
            audit['weak_stats'] = sw
            sel_all.extend(ew)

        audit['fired'] = [dict(e) for e in sel_all]
        if not sel_all:
            raise _C2Abort('no molecule fired')
        for e in sel_all:
            assert e['mid'] not in picks, f"duplicate mid in swap selection: {e['mid']}"
            assert e['lead'] != e['chal'] and key(e['lead']) != key(e['chal']) and not ({e['lead'], e['chal']} & _C2_BAD), e
            picks[e['mid']] = (e['lead'], e['chal'])
    except _C2Abort as ex:
        reason = str(ex)
    except Exception:
        if not rerun:
            raise
        reason = 'error: ' + _c2tb.format_exc()[-1500:]
    if reason is not None:
        picks = {}

    def _c2_swap(m, x):
        if m not in picks:
            return x
        L = [t for t in x.split(';') if t]
        lead, chal = picks[m]
        assert L and L[0] == lead and chal in L[1:], (m, lead, chal)
        return ';'.join([chal, lead] + [t for t in L[1:] if t != chal])

    out = [_c2_swap(m, x) for m, x in zip(ids, sub.smiles)]
    res = sub.assign(smiles=out)
    assert len(res) == len(sub) and list(res.molecule_id) == list(sub.molecule_id)
    for _a, _b in zip(sub.smiles, res.smiles):
        _la, _lb = _a.split(';'), _b.split(';')
        assert _c2c.Counter(_la) == _c2c.Counter(_lb)
        if _a != _b:
            assert len(set(_lb)) == len(_lb) and all(_lb)

    audit['changed'] = int(sum(a != b for a, b in zip(sub.smiles, res.smiles)))
    assert audit['changed'] == len(picks)
    audit.update(written=len(picks), fallback_unchanged=reason is not None, reason=reason, seconds=round(_c2t.time() - t0, 1))
    _c2j.dump(audit, open(_c2o.path.join(work, 'ace_c2_swap_audit.json'), 'w'), indent=1, default=str)

    if not rerun:
        res.to_csv(_c2o.path.join(work, 'c2_real_dryrun.csv'), index=False)
        print('[ace-C2-v11] commit dry run ok (submission.csv unchanged): would fire', len(picks), '| reason:', reason, flush=True)
        return audit
    if not picks:
        print('[ace-C2-v11] NO CHANGE (list kept):', reason, flush=True)
        return audit

    sub.to_csv(_c2o.path.join(work, 'submission_pre_c2probe.csv'), index=False)
    tmp = sub_path + '.c2_tmp'
    res.to_csv(tmp, index=False)
    assert _c2pd.read_csv(tmp, dtype=str, keep_default_na=False).equals(res)
    _c2o.replace(tmp, sub_path)
    print('[ace-C2-v11] swap written: fires', len(picks), '|', _c2j.dumps({k: audit[k] for k in audit if k != 'fired'}, default=str), flush=True)
    for e in audit.get('fired', []):
        print('[ace-C2-v11]', _c2j.dumps(e, default=str), flush=True)
    return audit


if __name__ != 'c2_test':
    try:
        _ace_c2_run_v11()
    except Exception:
        _c2tb.print_exc()
        if not IS_RERUN:
            raise
        print('[ace-C2-v11] unexpected error: submission.csv preserved', flush=True)
"""
    return _v5._compress_code_cell(src, "Upgrade C2 (v11): Blind11+Cosmo+MSAlign + Optional 6-Fam Weak Unlock (cap_covered=0)")


# ==============================================================================
# Upgrade D3 (v11): MSNovelist-10226 v2 + v3s1 (B=32+32 Union) + Optional Tier-B
# ==============================================================================
def _build_upgrade_d3_cell_v11() -> dict[str, Any]:
    src = """# ===== Upgrade D3 (v11): MSNovelist-10226 v2 + v3s1 (B=32+32 Union, lock_k=15) =====
def _ace_run_upgrade_d3_v11(work=None):
    import gc, importlib, json, math, os, shutil, sys, time, traceback
    from pathlib import Path
    import numpy as np
    import pandas as pd

    t0 = time.time()
    work = str(work or globals().get('ROOT', '/kaggle/working'))
    cfg = ACE_CFG.get('class3_msnovelist', {})
    is_rerun = bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))
    el_h = (t0 - float(globals().get('NB_T0', t0))) / 3600.0
    audit = {
        'stage': 'upgrade_d3_v11_msnovelist_v2_v3s1_union', 'status': 'init',
        'rerun': is_rerun, 'session_h': round(el_h, 3),
        'beam_size_each': int(cfg.get('beam_size_each', 32)),
        'tier_a_lock_k': int(cfg.get('tier_a_lock_k', 15)),
        'tier_b_enabled': bool(cfg.get('tier_b_enabled', False)),
        'tier_b_target_rank': int(cfg.get('tier_b_target_rank', 2)),
        'trigger_max_db_gl': float(cfg.get('trigger_max_db_gl', 0.40)),
        'trigger_max_db_fi': float(cfg.get('trigger_max_db_fi', 0.40)),
        'n_triggered': 0, 'n_mols_with_novel': 0, 'n_novel_total': 0,
        'n_tier_a_mols': 0, 'n_tier_a_injected_total': 0,
        'n_tier_b_promoted': 0, 'tier_b_mids': [],
    }
    for _mod_name in ('ace_v7_ext', 'ace_v10_ext', 'ace_v11_ext'):
        if globals().get(_mod_name) is None:
            for _d in (str(ACE_CFG.get('model_dir', '')), work):
                if _d and os.path.isdir(_d) and _d not in sys.path:
                    sys.path.insert(0, _d)
            globals()[_mod_name] = importlib.reload(importlib.import_module(_mod_name))
    ext6 = globals().get('ace_v6_ext')
    ext7 = globals().get('ace_v7_ext')
    ext10 = globals().get('ace_v10_ext')
    ext11 = globals().get('ace_v11_ext')

    if not cfg.get('enabled', True) or ext7 is None or ext6 is None or ext10 is None or ext11 is None:
        audit['status'] = 'disabled'
        Path(work, 'ace_d3_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
        print('[ace-D3-v11]', json.dumps(audit), flush=True)
        return audit

    if is_rerun and el_h > float(cfg.get('start_max_h', 8.70)):
        audit['status'] = f'skipped_session_h_{el_h:.2f}'
        Path(work, 'ace_d3_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
        print('[ace-D3-v11]', json.dumps(audit), flush=True)
        return audit

    budget_s = float(cfg.get('budget_s_rerun', 240.0) if is_rerun else cfg.get('budget_s_commit', 60.0))
    deadline = min(t0 + budget_s, float(globals().get('NB_T0', t0)) + float(cfg.get('abort_h', 8.90)) * 3600.0)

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

        lib_map = {}
        ev_p = Path(work) / 'frozen_candidate_evidence.parquet'
        if ev_p.is_file():
            ev = pd.read_parquet(ev_p, columns=['molecule_id', 'library_max'])
            lib_map = {str(k): float(v) for k, v in ev.groupby('molecule_id')['library_max'].max().items()}
        lg = globals().get('LIB_MAX')
        if isinstance(lg, dict):
            for k, v in lg.items():
                lib_map[str(k)] = max(lib_map.get(str(k), 0.0), float(v))

        extlib_b1 = set()
        pre_ext_p = Path(work) / 'submission_pre_apex_extlib.csv'
        pre_uniq_p = Path(work) / 'submission_pre_uniq.csv'
        if pre_ext_p.is_file() and pre_uniq_p.is_file():
            p1 = dict(pd.read_csv(pre_ext_p, dtype=str, keep_default_na=False).values)
            p2 = dict(pd.read_csv(pre_uniq_p, dtype=str, keep_default_na=False).values)
            for m, s1 in p1.items():
                s2 = p2.get(m, '')
                if s1 and s2 and s1.split(';')[0] != s2.split(';')[0]:
                    extlib_b1.add(str(m))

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

        trigger_mids, trig_stats = ext10.select_d3_class3_trigger_mids(
            ids=ids, cur_lists=cur_lists, gl_state=gl_state, fi_state=fi_state,
            z_s2_raw=z_s2_raw, z_ul_raw=z_ul_raw, z_dr_raw=z_dr_raw,
            lib_map=lib_map, is_rerun=is_rerun,
            lib_skip_thr=float(cfg.get('lib_skip_thr', 0.85)),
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
            print('[ace-D3-v11]', json.dumps(audit), flush=True)
            return audit

        dev_str = 'cuda:0' if __import__('torch').cuda.is_available() else 'cpu'
        gen_max_s = max(15.0, min(0.55 * budget_s, deadline - time.time() - 35.0))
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
            print('[ace-D3-v11]', json.dumps(audit), flush=True)
            return audit

        novel_cands_map = {m: [e['smiles'] for e in es] for m, es in novel_by_mid.items()}
        fi_novel, gl_novel, ma_union = {}, {}, {}

        rem_fi = deadline - time.time() - 25.0
        if rem_fi > 8.0:
            try:
                fi_res = ace_infer.run_fiora_posneg(
                    test_df=test_df, cands_by_mid=novel_cands_map, model_dir=ACE_CFG['model_dir'],
                    device=dev_str, bs_max=64, budget_s=min(55.0, rem_fi),
                    sim_mode='hybrid', avg_mode='score', apply_timstof_pos_efix=True,
                    use_multi_gpu=True, workdir=os.path.join(work, 'ace_d3_fiora_tmp'), chunk_mols=40,
                )
                fi_novel = fi_res.get('scores') or {}
                audit['fi_novel_meta'] = fi_res.get('meta')
            except Exception as _ef:
                audit['fi_novel_err'] = repr(_ef)[:160]

        rem_gl = deadline - time.time() - 12.0
        if rem_gl > 10.0:
            try:
                S = globals().get('_C2_E160_STATE') or {}
                gl_novel, gl_meta = ace_infer.run_glacier_posneg(
                    test_df=test_df, cands_by_mid=novel_cands_map, model_dir=ACE_CFG['model_dir'],
                    gl_pkg=S.get('_gl_pkg'), workdir=os.path.join(work, 'ace_d3_glacier_tmp'),
                    device='cuda', budget_s=min(75.0, rem_gl), bs_max=32,
                    apply_timstof_pos_efix=True, use_multi_gpu=True, grace_s=30.0,
                )
                audit['gl_novel_meta'] = gl_meta
            except Exception as _eg:
                audit['gl_novel_err'] = repr(_eg)[:160]

        _all_d3_map = {m: list(dict.fromkeys((cur_lists.get(m) or [])[:25] + [e['smiles'] for e in es])) for m, es in novel_by_mid.items()}
        fp_all_cache, _ = ext6._ensure_fp10226_cache(
            cands_by_mid=_all_d3_map, valid_mids=list(_all_d3_map.keys()),
            fp10226_cache=_ACE_STATE.get('fp10226_cache'), model_dir=ACE_CFG['model_dir'],
        )
        _ACE_STATE['fp10226_cache'] = fp_all_cache
        u_map, pk = fp_all_cache['smi_to_u'], fp_all_cache['fp_packed']

        # When Tier-B is enabled, score combined DB+novel pools with Ace-MSAlign+ Super for 3-family dominance!
        rem_ma = deadline - time.time() - 8.0
        if bool(cfg.get('tier_b_enabled', False)) and rem_ma > 10.0:
            try:
                _, ma_union, ma_d3_aud = ext11.score_ace_msalign_super_v11(
                    test_df=test_df, cands_by_mid=_all_d3_map, model_dir=ACE_CFG['model_dir'],
                    work_dir=work, device=dev_str, fp10226_cache=fp_all_cache,
                    apply_timstof_pos_efix=True, budget_s=min(45.0, rem_ma),
                )
                audit['ma_d3_meta'] = {'status': ma_d3_aud.get('status'), 'n_mols': ma_d3_aud.get('n_mols_scored'), 'wall_s': ma_d3_aud.get('wall_s')}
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
                zbz = ext10.zscore_dict_group(all_smis, raw_bz)
                zcs = ext10.zscore_dict_group(all_smis, raw_cs)
                f_d = {s: wbz * zbz.get(s, 0.0) + wcs * zcs.get(s, 0.0) for s in all_smis if s in raw_bz}
                fam_z.append((fw, ext10.zscore_dict_group(all_smis, f_d)))
            if fam_z:
                for s in all_smis:
                    vals = [(w, d.get(s, math.nan)) for w, d in fam_z if math.isfinite(d.get(s, math.nan))]
                    if vals:
                        fp_m[s] = sum(w * v for w, v in vals) / sum(w for w, _ in vals)

            new_L, info = ext11.apply_d3_two_tier_v11(
                cur_list=L0, novel_entries=nov_es,
                gl_scores=gl_m, fi_scores=fi_m, fp_scores=fp_m, ma_scores=ma_m,
                lib_max=lib_map.get(m, 0.0) if is_rerun else 0.0,
                is_extlib_b1=(m in extlib_b1),
                tier_a_enabled=bool(cfg.get('tier_a_enabled', True)),
                tier_a_lock_k=int(cfg.get('tier_a_lock_k', 15)),
                tier_a_max_k=int(cfg.get('top_k_inject', 6)),
                tier_b_enabled=bool(cfg.get('tier_b_enabled', False)),
                tier_b_target_rank=int(cfg.get('tier_b_target_rank', 2)),
                tier_b_cfg=cfg,
            )
            if info.get('tier_a_injected', 0) > 0:
                audit['n_tier_a_mols'] += 1
                audit['n_tier_a_injected_total'] += int(info['tier_a_injected'])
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
        print('[ace-D3-v11]', json.dumps(audit), flush=True)
    return audit


_ace_run_upgrade_d3_v11()
"""
    return _v5._compress_code_cell(src, "Upgrade D3 (v11): MSNovelist-10226 v2 + v3s1 (B=32+32 Union, lock_k=15)")


# ==============================================================================
# Full Ace v11a / v11b Notebook Assembler
# ==============================================================================
def build_notebook_v11(
    base_nb_path: Path = DEFAULT_BASE_NB,
    base_meta_path: Path = DEFAULT_BASE_META,
    cfg: dict[str, Any] | None = None,
    ace_v11_ext_path: Path = DEFAULT_ACE_V11_EXT,
    out_dir: Path = SCRIPT_DIR / "build" / "casmi26-ace-v11a",
    kernel_slug: str = "nischaydnk/casmi26-ace-v11a-msalign",
    title: str = "casmi26-ace-v11a-msalign",
    is_private: bool = True,
) -> tuple[Path, Path]:
    if cfg is None:
        cfg = json.loads(DEFAULT_CONFIG_V11A.read_text(encoding="utf-8"))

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
    assert not bool(rt_cfg.get("patch_vt0_10226_logits", False))
    patch_vt0_skip = bool(rt_cfg.get("patch_vt0_skip_restpos", True))

    cell7_out = copy.deepcopy(cells[7])
    cell33_out = copy.deepcopy(cells[33])
    cell34_out = _v6._patch_vt0_cell(cells[34], enable_10226_blend=False, enable_skip_restpos=patch_vt0_skip)
    cell37_patched = _v5._patch_e160_cell(cells[37], skip_redundant_ice_gl=False)
    cell39_untouched = copy.deepcopy(cells[39])

    ace_v11_ext_src = ace_v11_ext_path.read_text(encoding="utf-8")

    cell_ace_md = _v5._make_cell(
        "markdown",
        f"## Team Ace v11 (`{cfg.get('version_tag', 'ace_v11')}`)\n\n"
        "- **Bug-Free Ace v10-neon Foundation**: `v4g` Cell 34 & `STRAT` Cell 39 100% byte-identical, untouched `e160`, Cut #3 `VT0 ONLY_MIDS`, `ExtLib-Mega` OFF.\n"
        "- **Model v7 (`nischaydnk/casmi26-ace-models/pyTorch/v1/7`)**: 100% offline (`HF_HUB_OFFLINE=1`) **23-Model Super-Ensemble** (`13 Ace + 8 Cosmorin + 5f Ace-MSAlign+ v4/v3 + Zero-Shot Pretrained MSAlign+`).\n"
        "- **Post-STRAT 23-Model Hybrid Z-RRF `C1`**: `sig_scale=1.55`, `0.75*z + 0.25*RRF_k4`, `KEEP1=True`, `lib_shield=0.80`.\n"
        f"- **C2**: `Blind11+Cosmo+MSAlign` (`cap_covered=0`) | `enable_weak_swap={cfg['swap'].get('enable_weak_swap', False)}` (`cap_weak={cfg['swap'].get('cap_weak', 0)}`).\n"
        f"- **D3**: `MSNovelist-10226 v2 + v3s1` (`B=32+32` union, `lock_k=15`, `tier_b_enabled={cfg['class3_msnovelist'].get('tier_b_enabled', False)}`).\n",
    )

    cell_ace_boot = _build_ace_v11_bootstrap_cell(cfg, ace_v11_ext_src)
    cell_sync = _build_poststrat_sync_cell_v11()
    cell_up_g = _v5._build_upgrade_g_cell()
    cell_up_f = _v5._build_upgrade_f_cell()
    cell_up_a = _v5._build_upgrade_a_cell()
    cell_up_d = _v5._build_upgrade_d_cell()
    cell_up_b = _v7._build_upgrade_b_cell_v7()
    cell_up_n = _v10._build_upgrade_n_cosmorin_cell_v10()
    cell_up_m = _build_upgrade_m_msalign_cell_v11()
    cell_up_c1 = _build_upgrade_c1_poststrat_cell_v11()
    cell_up_c2 = _build_upgrade_c2_cell_v11()
    cell_up_d3 = _build_upgrade_d3_cell_v11()

    # Exact Ace v11 Cell Order (54 cells, <1 MiB):
    #   v4g -> VT0 (Cut #3) -> e160 -> _weak_group -> STRAT ->
    #   Post-STRAT Sync -> G -> F -> A -> D -> B -> N (Cosmorin) -> M (Ace-MSAlign+) ->
    #   23m Hybrid Z-RRF C1 -> C2 -> D3 (MSNovelist v2+v3s1) -> Proof
    new_cells = (
        cells[:7]
        + [cell_ace_boot, cell7_out]
        + cells[8:33]
        + [cell33_out, cell34_out]
        + cells[35:37]
        + [cell_ace_md]
        + [cell37_patched]
        + [cells[38], cell39_untouched]
        + [cell_sync, cell_up_g, cell_up_f, cell_up_a, cell_up_d, cell_up_b, cell_up_n, cell_up_m]
        + [cell_up_c1, cell_up_c2, cell_up_d3]
        + [cells[42]]
    )

    out_nb = copy.deepcopy(nb)
    out_nb["cells"] = new_cells

    for idx, c in enumerate(out_nb["cells"]):
        if c.get("cell_type") == "code":
            ast.parse("".join(c.get("source", [])), filename=f"v11_cell_{idx:02d}.py")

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
    ap = argparse.ArgumentParser(description="Build Team Ace v11a / v11b Kaggle submission notebook")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG_V11A)
    ap.add_argument("--ace-v11-ext", type=Path, default=DEFAULT_ACE_V11_EXT)
    ap.add_argument("--out-dir", type=Path, default=SCRIPT_DIR / "build" / "casmi26-ace-v11a")
    ap.add_argument("--kernel-slug", type=str, default="nischaydnk/casmi26-ace-v11a-msalign")
    ap.add_argument("--title", type=str, default="casmi26-ace-v11a-msalign")
    args = ap.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    nb_p, meta_p = build_notebook_v11(
        cfg=cfg,
        ace_v11_ext_path=args.ace_v11_ext,
        out_dir=args.out_dir,
        kernel_slug=args.kernel_slug,
        title=args.title,
        is_private=True,
    )
    nb_obj = json.loads(nb_p.read_text(encoding="utf-8"))
    meta_obj = json.loads(meta_p.read_text(encoding="utf-8"))
    print(
        f"[build-v11] SUCCESS: {nb_p} ({len(nb_obj['cells'])} cells, {nb_p.stat().st_size:,} B = {nb_p.stat().st_size / 1e3:.1f} KB < 1048.6 KB)\n"
        f"[build-v11] Metadata: {meta_p} | id={meta_obj['id']} | datasets={len(meta_obj['dataset_sources'])} | models={meta_obj['model_sources']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
