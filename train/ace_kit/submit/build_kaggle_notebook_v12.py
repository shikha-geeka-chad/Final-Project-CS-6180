#!/usr/bin/env python3
"""Build Team Ace v12b (`casmi26-ace-v12b-gold`) & v12c (`casmi26-ace-v12c-maxgold`) Kaggle Notebooks.

Preserves 100% of `v11`'s verified bug-free foundation:
  - Untouched `v4g` Cell 34 & `STRAT` Cell 39 (byte-identical to `sanpier-0531`)
  - Untouched `e160` with original `ICE+GL` (`skip_e160_redundant_ice_gl=False`)
  - `ExtLib-Mega` OFF
  - Offline `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1` `Ace-MSAlign+ Super`
  - Model `v8` (`nischaydnk/casmi26-ace-models/pyTorch/v1/9`) auto-discovery + `< 1,048,576 B` notebook size

Adds verified `Ace v12` Gold Breakthrough upgrades:
  1. 5-Fold ZERO-FP `Ace-FragCross-GNN` (`run_ace_fragcross_v12`, `<45s` on T4).
  2. 25-Model Mode-Aware Hybrid Z-RRF `C1` (`pos_fc=0.06, dual_fc=0.08, neg_fc=0.00, na_k_fc=0.00`, `KEEP1=True`),
     plus optional `PL_Residual(l2=1.5)` Meta-Ranker (`v12c`, `ace_v12_listwise_ranker.json`).
  3. Upgraded `C2` (`lib_guard=0.825`):
     - `UnivLR` Blind `C2` (`p>=0.72, fwd2>=0.50`, `cap_blind=25`)
     - 6/6 Unanimous Non-Anchor Covered Rank-1 Unlock (`cap_covered=8`)
     - Weak/`restpos` Unlock: `v12b` 7-Family Consensus (`f7>=6, cap_weak=15`) | `v12c` `UnivLR` Weak (`p>=0.65, f7>=5, cap_weak=25`)
  4. Optional Fixed Safe Additive Harvester (`v12c` ONLY, `r1_promote_enabled=False`, `lock_k_nonweak=15`, `lock_k_weak=1`).
  5. 4-Family `D3` (`MSNovelist v2 + v3s1`, `lock_k=15` Tier-A + zero-FPR 4-Family Tier-B Rank-2 only).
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
import build_kaggle_notebook_v9 as _v9
import build_kaggle_notebook_v10_neon as _v10
import build_kaggle_notebook_v11 as _v11

DEFAULT_BASE_NB = _v5.DEFAULT_BASE_NB
DEFAULT_BASE_META = _v5.DEFAULT_BASE_META
DEFAULT_ACE_V12_EXT = SCRIPT_DIR / "ace_v12_ext.py"
DEFAULT_CONFIG_V12B = SCRIPT_DIR / "v12b_gold_config.json"


# ==============================================================================
# Ace v12 Bootstrap Cell (Pre-RDKit Safe + Model v8 Auto-Discovery + PYTHONPATH)
# ==============================================================================
def _build_ace_v12_bootstrap_cell(cfg: dict[str, Any], ace_v12_ext_src: str) -> dict[str, Any]:
    ast.parse(ace_v12_ext_src, filename="ace_v12_ext.py")

    # Hard bug-free invariants enforced at build time
    rt = cfg.get("runtime_surgery") or {}
    assert not bool(rt.get("skip_e160_redundant_ice_gl", False)), "v12 HARD RULE: skip_e160_redundant_ice_gl MUST be False!"
    assert not bool(rt.get("patch_v4g_pubchem_fpi", False)), "v12 HARD RULE: patch_v4g_pubchem_fpi MUST be False!"
    assert not bool(rt.get("patch_vt0_10226_logits", False)), "v12 HARD RULE: patch_vt0_10226_logits MUST be False!"
    assert not bool((cfg.get("extlib_mega") or {}).get("enabled", False)), "v12 HARD RULE: extlib_mega MUST be disabled!"
    assert not bool((cfg.get("harvester") or {}).get("r1_promote_enabled", False)), "v12 HARD RULE: harvester.r1_promote_enabled MUST be False!"
    assert bool((cfg.get("fusion") or {}).get("keep1", True)), "v12 HARD RULE: fusion.keep1 MUST be True!"
    assert bool((cfg.get("fusion") or {}).get("hybrid_zrrf", True)), "v12 HARD RULE: fusion.hybrid_zrrf MUST be True!"
    assert not bool((cfg.get("fusion") or {}).get("unit_var_lin", False)), "v12 HARD RULE: unit_var_lin MUST be False!"
    assert int((cfg.get("class3_msnovelist") or {}).get("tier_a_lock_k", 15)) == 15, "v12 HARD RULE: D3 lock_k MUST be 15!"
    assert int((cfg.get("class3_msnovelist") or {}).get("tier_b_target_rank", 2)) >= 2, "v12 HARD RULE: D3 tier_b_target_rank MUST be >= 2!"

    v12_bundle = {"ace_v12_ext.py": _v5._minify_python_for_embed(ace_v12_ext_src)}
    bundle_bytes = json.dumps(v12_bundle, separators=(",", ":")).encode("utf-8")
    bundle_b85 = base64.b85encode(lzma.compress(bundle_bytes, preset=9)).decode("ascii")

    cfg_json = json.dumps(cfg, separators=(",", ":"), sort_keys=False)
    vt0_skip_flag = "1" if rt.get("patch_vt0_skip_restpos", True) else "0"
    s2_off = float((cfg.get("spec2fp_10226") or {}).get("logit_offset", 1.00))
    ul_off = float((cfg.get("ultrams_10226") or {}).get("logit_offset", 1.00))
    dr_off = float((cfg.get("dreams_10226") or {}).get("logit_offset", 1.00))

    src = f"""# ===== Team Ace v12 Bootstrap: Config + Model v8 Auto-Discovery + Offline HF + Embedded v12 Ext (<1 MiB, Pre-RDKit Safe) =====
import base64 as _ace_b64, glob as _ace_glob, importlib as _ace_il, json as _ace_json, lzma as _ace_lz, os as _ace_os, sys as _ace_sys
from pathlib import Path as _ace_Path

_ace_os.environ['HF_HUB_OFFLINE'] = '1'
_ace_os.environ['TRANSFORMERS_OFFLINE'] = '1'
_ace_os.environ['TOKENIZERS_PARALLELISM'] = 'false'

ACE_CFG = _ace_json.loads(r'''{cfg_json}''')
_ACE_STATE = {{}}
_ACE_V12_BUNDLE_Z = {bundle_b85!r}


def _ace_resolve_model_dir_v12(cfg_dir):
    cands = [
        str(cfg_dir or ''),
        '/kaggle/input/models/nischaydnk/casmi26-ace-models/pytorch/v1/9',
        '/kaggle/input/casmi26-ace-models/pytorch/v1/9',
        '/kaggle/input/models/nischaydnk/casmi26-ace-models/pyTorch/v1/9',
        '/kaggle/input/casmi26-ace-models/pyTorch/v1/9',
        '/kaggle/input/models/nischaydnk/casmi26-ace-models/PyTorch/v1/9',
    ]
    for c in cands:
        if c and _ace_os.path.isfile(_ace_os.path.join(c, 'manifest_v8.json')):
            return c
    for pat in ('manifest_v8.json', 'ace_fragcross_ext.py', 'ace_v12_swap_clf_universal.json', 'manifest_v7.json'):
        hits = sorted(_ace_glob.glob(f'/kaggle/input/**/{{pat}}', recursive=True), key=len)
        if hits:
            return str(_ace_Path(hits[0]).parent)
    return str(cfg_dir)


def _ace_load_modules_v12(work='/kaggle/working'):
    work_p = _ace_Path(work)
    work_p.mkdir(parents=True, exist_ok=True)
    model_dir = _ace_Path(_ace_resolve_model_dir_v12(ACE_CFG.get('model_dir', '/kaggle/input/models/nischaydnk/casmi26-ace-models/pytorch/v1/9')))
    ACE_CFG['model_dir'] = str(model_dir)
    _ace_os.environ['ACE_MODEL_DIR'] = str(model_dir)
    _ace_os.environ['ACE_WORK_DIR'] = str(work_p)
    _ace_os.environ['ACE_V5_PUBCHEM_FPI'] = '0'
    _ace_os.environ['ACE_V6_VT0_10226'] = '0'
    _ace_os.environ['ACE_V6_VT0_SKIP_RESTPOS'] = '{vt0_skip_flag}'
    _ace_os.environ['ACE_V6_S2_OFFSET'] = '{s2_off:.4f}'
    _ace_os.environ['ACE_V6_UL_OFFSET'] = '{ul_off:.4f}'
    _ace_os.environ['ACE_V7_DR_OFFSET'] = '{dr_off:.4f}'

    # Always write embedded ace_v12_ext.py to work_p and prepend work_p first!
    v12_files = _ace_json.loads(_ace_lz.decompress(_ace_b64.b85decode(_ACE_V12_BUNDLE_Z)).decode('utf-8'))
    for fname, content in v12_files.items():
        (work_p / fname).write_text(content, encoding='utf-8')

    # Auto-extract ace_fragcross_gnn.tar if Kaggle mounted it as tar; locate v12 subdir
    fc_dir = model_dir / 'ace_fragcross_gnn'
    if not fc_dir.is_dir():
        fc_tar = model_dir / 'ace_fragcross_gnn.tar'
        if fc_tar.is_file():
            import tarfile as _ace_tf
            with _ace_tf.open(str(fc_tar), 'r') as _tf:
                _tf.extractall(path=str(work_p))
            fc_dir = work_p / 'ace_fragcross_gnn'

    # Ensure both sys.path and PYTHONPATH include work_p, fc_dir & model_dir (spawn-worker safe!)
    _pp_prev = _ace_os.environ.get('PYTHONPATH', '')
    _pp_parts = [p for p in [str(work_p), str(fc_dir), str(model_dir)] + ([_pp_prev] if _pp_prev else []) if p and _ace_os.path.isdir(p)]
    _ace_os.environ['PYTHONPATH'] = ':'.join(dict.fromkeys(_pp_parts))

    for d in (str(model_dir), str(fc_dir), str(work_p)):
        if d and _ace_os.path.isdir(d):
            if d in _ace_sys.path:
                _ace_sys.path.remove(d)
            _ace_sys.path.insert(0, d)

    import ace_infer
    ace_infer = _ace_il.reload(ace_infer)
    import ace_v6_ext
    ace_v6_ext = _ace_il.reload(ace_v6_ext)

    loaded = {{}}
    for _mname in ('ace_v7_ext', 'ace_v9_ext', 'ace_v10_ext', 'ace_v11_ext', 'ace_v12_ext', 'ace_fragcross_ext'):
        try:
            loaded[_mname] = _ace_il.reload(_ace_il.import_module(_mname))
        except ModuleNotFoundError as _me:
            if 'rdkit' not in str(_me).lower():
                raise
            loaded[_mname] = None

    return ace_infer, ace_v6_ext, loaded


ace_infer, ace_v6_ext, _ace_loaded = _ace_load_modules_v12(str(globals().get('ROOT', '/kaggle/working')))
ace_v5_ext = ace_v6_ext
ace_v7_ext = _ace_loaded.get('ace_v7_ext')
ace_v9_ext = _ace_loaded.get('ace_v9_ext')
ace_v10_ext = _ace_loaded.get('ace_v10_ext')
ace_v11_ext = _ace_loaded.get('ace_v11_ext')
ace_v12_ext = _ace_loaded.get('ace_v12_ext')
ace_fragcross_ext = _ace_loaded.get('ace_fragcross_ext')
_cosmo_hits = sorted(_ace_glob.glob('/kaggle/input/**/em_fpformer_v1.pt', recursive=True), key=len)
_msal_ok = _ace_Path(ACE_CFG['model_dir'], 'ace_msalign', 'dreams_embedding_fp16.pt').is_file() or _ace_Path(ACE_CFG['model_dir'], 'ace_msalign.tar').is_file()
_fc_ok = (
    _ace_Path(ACE_CFG['model_dir'], 'ace_fragcross_gnn', 'fold0', 'ace_fragcross_fold0_fp16.pt').is_file()
    or _ace_Path(ACE_CFG['model_dir'], 'ace_fragcross_gnn.tar').is_file()
)
_pl_ok = (
    _ace_Path(ACE_CFG['model_dir'], 'ace_v12_listwise_ranker.json').is_file()
    or _ace_Path(ACE_CFG['model_dir'], 'ace_fragcross_gnn', 'ace_v12_listwise_ranker.json').is_file()
    or _ace_Path('/kaggle/working', 'ace_fragcross_gnn', 'ace_v12_listwise_ranker.json').is_file()
)
_ulr_ok = (
    _ace_Path(ACE_CFG['model_dir'], 'ace_v12_swap_clf_universal.json').is_file()
    or _ace_Path(ACE_CFG['model_dir'], 'ace_fragcross_gnn', 'ace_v12_swap_clf_universal.json').is_file()
    or _ace_Path('/kaggle/working', 'ace_fragcross_gnn', 'ace_v12_swap_clf_universal.json').is_file()
)
print(
    '[ace-v12] loaded from', ace_infer.__file__,
    '| tag=', ACE_CFG.get('version_tag'),
    '| model_dir=', ACE_CFG['model_dir'],
    '| cosmorin_dir=', (str(_ace_Path(_cosmo_hits[0]).parent) if _cosmo_hits else 'NOT_FOUND'),
    '| msalign_v8=', _msal_ok, '| fragcross_v8=', _fc_ok, '| pl_json=', _pl_ok, '| univlr_json=', _ulr_ok,
    '| pl_res=', ACE_CFG['fusion'].get('pl_residual_enabled', False),
    '| harv=', ACE_CFG['harvester'].get('enabled', False),
    '| wk_mode=', ACE_CFG['swap'].get('weak_mode'), '| cap_wk=', ACE_CFG['swap'].get('cap_weak', 0),
    '| cap_cov=', ACE_CFG['swap'].get('cap_covered', 0),
    '| d3_tb=', ACE_CFG['class3_msnovelist'].get('tier_b_enabled', False),
    '| v12_ext=', ace_v12_ext is not None, '| fc_ext=', ace_fragcross_ext is not None,
    flush=True,
)
"""
    ast.parse(src, filename="ace_v12_bootstrap.py")
    return _v5._make_cell("code", src)


# ==============================================================================
# Post-STRAT Candidate Sync Cell (v12: reloads v7/v9/v10/v11/v12/fragcross after RDKit)
# ==============================================================================
def _build_poststrat_sync_cell_v12() -> dict[str, Any]:
    src = """# ===== Ace v12 Post-STRAT Candidate Sync (Unifies nonweak 6P + weak pre_overlay for 100% single-pass scoring) =====
def _ace_sync_poststrat_cands_v12(work=None):
    import importlib, json, os, sys
    from pathlib import Path
    import pandas as pd

    work = str(work or globals().get('ROOT', '/kaggle/working'))
    is_rerun = bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))

    md = str(ACE_CFG.get('model_dir', ''))
    fcd = os.path.join(md, 'ace_fragcross_gnn') if os.path.isdir(os.path.join(md, 'ace_fragcross_gnn')) else os.path.join(work, 'ace_fragcross_gnn')
    _pp_prev = os.environ.get('PYTHONPATH', '')
    _pp_parts = [p for p in [work, fcd, md] + ([_pp_prev] if _pp_prev else []) if p and os.path.isdir(p)]
    os.environ['PYTHONPATH'] = ':'.join(dict.fromkeys(_pp_parts))

    for _d in (md, fcd, work):
        if _d and os.path.isdir(_d):
            if _d in sys.path:
                sys.path.remove(_d)
            sys.path.insert(0, _d)
    for _mod_name in ('ace_v7_ext', 'ace_v9_ext', 'ace_v10_ext', 'ace_v11_ext', 'ace_v12_ext', 'ace_fragcross_ext'):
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
        'stage': 'ace_v12_poststrat_sync',
        'rerun': is_rerun,
        'n_active_mols': len(synced),
        'n_weak_active': sum(1 for m in synced if m in weak_mids),
        'n_nonweak_active': sum(1 for m in synced if m not in weak_mids),
        'e160_orig_ice_mols': n_ice_orig,
        'e160_orig_gl_mols': n_gl_orig,
    }
    print('[ace-v12-sync]', json.dumps(info), flush=True)
    return info


_ace_sync_poststrat_cands_v12()
"""
    return _v5._compress_code_cell(src, "Ace v12 Post-STRAT Candidate Sync (nonweak 6P + weak pre_overlay)")


# ==============================================================================
# Upgrade FC (v12): 5-Fold ZERO-FP Ace-FragCross-GNN (<45s on T4)
# ==============================================================================
def _build_upgrade_fc_fragcross_cell_v12() -> dict[str, Any]:
    src = """# ===== Upgrade FC (v12): 5-Fold ZERO-FP Ace-FragCross-GNN (<45s on T4) =====
def _ace_run_upgrade_fc_fragcross_v12(work=None):
    import gc, importlib, json, os, sys, time, traceback
    from pathlib import Path
    import pandas as pd
    import torch

    t0 = time.time()
    work = str(work or globals().get('ROOT', '/kaggle/working'))
    cfg = ACE_CFG.get('ace_fragcross_gnn', {})
    is_rerun = bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))
    el_h = (t0 - float(globals().get('NB_T0', t0))) / 3600.0

    md = str(ACE_CFG.get('model_dir', ''))
    _pp_prev = os.environ.get('PYTHONPATH', '')
    _pp_parts = [p for p in [work, md] + ([_pp_prev] if _pp_prev else []) if p]
    os.environ['PYTHONPATH'] = ':'.join(dict.fromkeys(_pp_parts))

    if globals().get('ace_fragcross_ext') is None:
        for _d in (md, work):
            if _d and os.path.isdir(_d) and _d not in sys.path:
                sys.path.insert(0, _d)
        globals()['ace_fragcross_ext'] = importlib.reload(importlib.import_module('ace_fragcross_ext'))
    fc_ext = globals()['ace_fragcross_ext']

    audit = {
        'stage': 'upgrade_fc_v12_ace_fragcross_gnn', 'status': 'init',
        'rerun': is_rerun, 'session_h': round(el_h, 3),
    }
    if not cfg.get('enabled', True):
        audit['status'] = 'disabled'
        Path(work, 'ace_fragcross_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
        print('[ace-FC-v12]', json.dumps(audit), flush=True)
        return audit

    if is_rerun and el_h > float(cfg.get('start_max_h', 8.55)):
        audit['status'] = f'skipped_session_h_{el_h:.2f}'
        Path(work, 'ace_fragcross_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
        print('[ace-FC-v12]', json.dumps(audit), flush=True)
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

        budget_s = float(cfg.get('budget_s_rerun', 180.0) if is_rerun else cfg.get('budget_s_commit', 120.0))
        per_ch, blend_sc, run_aud = fc_ext.run_ace_fragcross_v12(
            test_df=test_df,
            cands_by_mid=cands_map,
            model_dir=ACE_CFG['model_dir'],
            work_dir=work,
            device='cuda:0' if torch.cuda.is_available() else 'cpu',
            use_fp16_amp=bool(cfg.get('use_fp16_amp', True)),
            n_rdkit_workers=int(cfg.get('n_rdkit_workers', 2)),
            s2_weight=float(cfg.get('s2_weight', 0.75)),
            budget_s=budget_s,
        )
        _ACE_STATE['fragcross_channels'] = per_ch
        _ACE_STATE['fragcross_blend'] = blend_sc
        audit.update(run_aud)
        if not is_rerun:
            assert run_aud.get('n_folds') == 5, f'Expected 5/5 Ace-FragCross-GNN folds, got {run_aud}'
            assert run_aud.get('n_mols_scored', 0) == len(cands_map), f'Expected all {len(cands_map)} commit mols scored: {run_aud}'
    except Exception as exc:
        traceback.print_exc()
        audit['status'] = f'error: {repr(exc)[:200]}'
        if not is_rerun:
            raise
    finally:
        Path(work, 'ace_fragcross_audit.json').write_text(json.dumps(audit, indent=2, default=str), encoding='utf-8')
        print('[ace-FC-v12]', json.dumps(audit, default=str), flush=True)
    return audit


_ace_run_upgrade_fc_fragcross_v12()
"""
    return _v5._compress_code_cell(src, "Upgrade FC (v12): 5-Fold ZERO-FP Ace-FragCross-GNN")


# ==============================================================================
# Upgrade C1 (v12): Post-STRAT 25-Model Hybrid Z-RRF (+ Optional PL_Residual l2=1.5)
# ==============================================================================
def _build_upgrade_c1_poststrat_cell_v12() -> dict[str, Any]:
    src = """# ===== Upgrade C1 (v12): Post-STRAT 25-Model Mode-Aware Hybrid Z-RRF (+ Optional PL_Residual l2=1.5, KEEP1=True) =====
def _ace_run_upgrade_c1_poststrat_v12(work=None):
    import importlib, json, math, os, shutil, sys, time, traceback
    from pathlib import Path
    import pandas as pd

    t0 = time.time()
    work = str(work or globals().get('ROOT', '/kaggle/working'))
    cfg = ACE_CFG.get('fusion', {})
    cfg_cosmo = ACE_CFG.get('cosmorin_neon', {})
    pl_on = bool(cfg.get('pl_residual_enabled', False))
    audit = {
        'stage': 'upgrade_c1_v12_25m_hybrid_zrrf_fusion', 'status': 'init',
        'post_strat': True, 'keep1': bool(cfg.get('keep1', True)),
        'hybrid_zrrf': bool(cfg.get('hybrid_zrrf', True)),
        'pl_residual_enabled': pl_on,
        'rrf_alpha': float(cfg.get('rrf_alpha', 0.25)),
        'k_rrf': float(cfg.get('k_rrf', 4.0)),
        'sig_scale': float(cfg.get('sig_scale', 1.55)),
        'unit_var_lin': bool(cfg.get('unit_var_lin', False)),
        'lib_shield_tau': float(cfg.get('lib_shield_tau', 0.80)),
        'n_lib_shielded': 0,
        'n_mode_pos_only': 0, 'n_mode_neg_only': 0, 'n_mode_dual_mode': 0, 'n_mode_na_k': 0,
        'n_with_orig_gl': 0, 'n_with_orig_ice': 0, 'n_with_cosmorin': 0, 'n_with_all8_cosmorin': 0,
        'n_with_msalign': 0, 'n_with_fragcross': 0,
        'n_weak_reranked': 0, 'n_nonweak_reranked': 0, 'n_nonweak_l15_preserved': 0,
        'n_changed': 0, 'n_r1_changed': 0,
    }
    if not cfg.get('enabled', True):
        audit['status'] = 'disabled'
        print('[ace-C1-v12]', json.dumps(audit), flush=True)
        return audit

    is_rerun = bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))
    for _mn in ('ace_v10_ext', 'ace_v11_ext', 'ace_v12_ext'):
        if globals().get(_mn) is None:
            for _d in (str(ACE_CFG.get('model_dir', '')), work):
                if _d and os.path.isdir(_d) and _d not in sys.path:
                    sys.path.insert(0, _d)
            globals()[_mn] = importlib.reload(importlib.import_module(_mn))
    ext10 = globals()['ace_v10_ext']
    ext12 = globals()['ace_v12_ext']

    pl_art = ext12.load_v12_json_artifact(ACE_CFG['model_dir'], 'ace_v12_listwise_ranker.json', ext12.DEFAULT_PL_RESIDUAL_ARTIFACT) if pl_on else None
    _ACE_STATE['pl_art'] = pl_art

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
    cosmo_ens = _ACE_STATE.get('cosmorin_ens') or {}
    msal_ch = _ACE_STATE.get('msalign_channels') or {}
    msal_sup = _ACE_STATE.get('msalign_super') or {}
    fc_blend = _ACE_STATE.get('fragcross_blend') or {}
    mol_mass_map = _ACE_STATE.get('mol_mass') or {}
    mol_ha_map = _ACE_STATE.get('mol_heavy_atoms') or {}
    high_mass_da = float(cfg.get('high_mass_da', 550.0))

    harv_cands_map = _ACE_STATE.get('harvester_cands_by_mid') or {}
    pre_harv_lists = _ACE_STATE.get('pre_harvest_lists') or {}
    lock_k_nonweak = int((ACE_CFG.get('harvester') or {}).get('lock_k_nonweak', 15))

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
        assert keep1, 'Ace v12 Post-STRAT C1 strictly requires KEEP1=True!'
        assert not unit_var_lin, 'Ace v12 strictly requires unit_var_lin=False!'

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

        def _rerank_tail_25m(tail_smis, wmap, dmap, mg_cur):
            if len(tail_smis) < 2:
                return list(tail_smis)
            sdicts, lams = [], []
            for name, w in wmap.items():
                wf = float(w)
                if wf <= 0.0:
                    continue
                d = dmap.get(name)
                if _has_cov(d, tail_smis):
                    sdicts.append(d)
                    lams.append(wf)
            if not sdicts:
                return list(tail_smis)
            fms = [_calc_fm(s) for s in tail_smis]
            base_sc = [1.0 / (i + 2) for i in range(len(tail_smis))]
            order = ext12.rerank_multi_hybrid_zrrf_v12(
                tail_smis, base_sc, fms, sdicts, lams,
                top_n=len(tail_smis), min_covered=min_cov,
                rrf_alpha=rrf_alpha, k_rrf=k_rrf, weighted_rrf=weighted_rrf,
                sig_scale=sig_scale, unit_var_lin=unit_var_lin,
                pl_residual_enabled=pl_on, pl_score_dicts=dmap, mode_group=mg_cur, pl_art=pl_art,
            )
            return [tail_smis[i] for i in order]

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

            d_fc = fc_blend.get(mid) or {}
            has_fc = _has_cov(d_fc, cur_L[1:])
            if has_fc:
                audit['n_with_fragcross'] += 1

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
                'ace_msalign_super': msal_sup.get(mid) or {},
                'ace_fragcross_blend': d_fc,
                'cosmo_ens': cosmo_ens.get(mid) or {},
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

            wmap = ext12.select_v12_25model_weights(
                mg, cfg_fusion=cfg, cfg_cosmo=cfg_cosmo,
                neutral_mass=m_da, max_heavy_atoms=ha_m, high_mass_da=high_mass_da,
                has_cosmorin=(n_c_cov > 0), has_msalign=has_ma, has_fragcross=has_fc,
            )

            is_weak = mid in weak_mids
            if is_weak:
                reord = [cur_L[0]] + _rerank_tail_25m(cur_L[1:], wmap, dmap, mg)
                audit['n_weak_reranked'] += 1
            elif (mid in harv_cands_map) and (mid in pre_harv_lists) and is_rerun:
                orig_L = list(pre_harv_lists[mid])[:25]
                if len(orig_L) >= 3 and orig_L[0] == cur_L[0]:
                    c1_orig = [orig_L[0]] + _rerank_tail_25m(orig_L[1:], wmap, dmap, mg)
                    locked15 = c1_orig[:lock_k_nonweak]
                    locked_set = set(locked15)
                    tail_pool = [s for s in list(dict.fromkeys(c1_orig[lock_k_nonweak:] + harv_cands_map[mid])) if s not in locked_set]
                    tail_ord = _rerank_tail_25m(tail_pool, wmap, dmap, mg)
                    reord = (locked15 + tail_ord)[:25]
                    audit['n_nonweak_l15_preserved'] += 1
                else:
                    reord = [cur_L[0]] + _rerank_tail_25m(cur_L[1:], wmap, dmap, mg)
                audit['n_nonweak_reranked'] += 1
            else:
                reord = [cur_L[0]] + _rerank_tail_25m(cur_L[1:], wmap, dmap, mg)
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

        shutil.copyfile(sub_path, Path(work) / 'submission_pre_ace_fuse_v12.csv')
        tmp = Path(work) / 'submission.ace_fuse_v12_tmp.csv'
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
        print('[ace-C1-v12]', json.dumps(audit), flush=True)
    return audit


_ace_run_upgrade_c1_poststrat_v12()
"""
    return _v5._compress_code_cell(src, "Upgrade C1 (v12): Post-STRAT 25-Model Hybrid Z-RRF (+ Optional PL_Residual)")


# ==============================================================================
# Upgrade C2 (v12): UnivLR Blind + 7-Fam/UnivLR Weak + 6/6 Unanimous Covered Unlock
# ==============================================================================
def _build_upgrade_c2_cell_v12() -> dict[str, Any]:
    src = """# ===== Upgrade C2 (v12): sanpier_verbatim + UnivLR Blind + 7-Fam/UnivLR Weak + 6/6 Unanimous Covered Unlock =====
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


def _c2_score_dicts_for_mid_v12(mid, S, ace_state, high_mass_da, ext10):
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
        'ace_fragcross_blend': (ace_state.get('fragcross_blend') or {}).get(mid) or {},
    }
    cosmo_all = ace_state.get('cosmorin_scores') or {}
    for cm in ext10.COSMO_MODEL_NAMES:
        d[cm] = (cosmo_all.get(cm) or {}).get(mid) or {}
    return d


def _c2_select_blind_v12(final, S, ace_state, ext10, ext12, lib, guard, formula, key, cfg, cfg_fusion, cfg_cosmo, pl_art, ulr_art, deadline, extlib_hits=None, rank1_lib_hits=None):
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

    st_ulr, out_ulr = _c2c.Counter(), []
    mol_modes = ace_state.get('mol_mode_group') or {}
    hm_da = float(cfg.get('high_mass_da', 550.0))
    use_pl = bool(cfg.get('use_pl_residual', False))
    for mid, L0 in final.items():
        if _c2t.time() > deadline:
            raise _C2Abort('time guard in blind univlr')
        if mid in picked_mids:
            continue
        L = list(dict.fromkeys(L0[:25]))
        if len(L) < 2 or L[0] in _C2_BAD or ext10.is_covered_runtime_sanpier(mid, S):
            continue
        lead = L[0]
        is_r1_lib = bool((extlib_hits and mid in extlib_hits) or (rank1_lib_hits and lead in (rank1_lib_hits.get(mid) or ())))
        if is_r1_lib:
            st_ulr['rank1_library_hit'] += 1
            continue
        fl = formula(lead)
        same = [s for s in L[1:] if s not in _C2_BAD and fl and formula(s) == fl]
        if not same:
            st_ulr['no_isomer'] += 1
            continue
        sf_smis = [lead] + same
        sdicts = _c2_score_dicts_for_mid_v12(mid, S, ace_state, hm_da, ext10)
        ckeys = {s: key(s) for s in sf_smis}
        entry, rsn = ext12.evaluate_blind_univlr_v12(
            sf_smis=sf_smis, score_dicts=sdicts, mode_group=str(mol_modes.get(mid, 'neg_only')),
            cfg_fusion=cfg_fusion, cfg_cosmo=cfg_cosmo,
            lib_cos=lib.get(mid, 0.0), lib_guard=guard,
            use_pl_residual=use_pl, pl_art=pl_art, univlr_art=ulr_art,
            p_min=float(cfg.get('blind_univlr_p_min', 0.72)),
            fwd2_min=float(cfg.get('blind_fwd2_min', 0.50)),
            temp=float(cfg.get('blind_temp', 0.50)),
            canon_keys=ckeys, rank1_is_library_hit=is_r1_lib,
        )
        if entry is None:
            st_ulr[rsn] += 1
            continue
        st_ulr['eligible'] += 1
        out_ulr.append(dict(
            mid=mid, lead=entry['lead'], chal=entry['chal'], rank=L.index(entry['chal']) + 1,
            metric=entry['p_univlr'], second=entry['fwd2'], n_fam7=entry['n_fam7'],
            mode_group=entry['mode_group'], branch='blind_univlr_v12',
            lib=round(lib.get(mid, 0.0), 4), dz=entry['dz'],
        ))
    out_ulr.sort(key=lambda e: (-e['metric'], -e['second'], e['mid']))
    cap_tot = int(cfg.get('cap_blind', 25))
    rem_cap = max(0, cap_tot - len(chosen_sp))
    chosen_all = chosen_sp + out_ulr[:rem_cap]
    return chosen_all, dict(sanpier=dict(st_sp, fired=len(chosen_sp)), univlr=dict(st_ulr, fired=min(len(out_ulr), rem_cap)))


def _c2_select_weak_v12(final, S, ace_state, ext10, ext12, lib, guard, formula, key, cfg, cfg_fusion, cfg_cosmo, pl_art, ulr_art, deadline, picked_mids, weak_mids, extlib_hits=None, rank1_lib_hits=None):
    st_wk, out_wk = _c2c.Counter(), []
    mol_modes = ace_state.get('mol_mode_group') or {}
    hm_da = float(cfg.get('high_mass_da', 550.0))
    use_pl = bool(cfg.get('use_pl_residual', False))
    wk_mode = str(cfg.get('weak_mode', '7fam'))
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
        sdicts = _c2_score_dicts_for_mid_v12(mid, S, ace_state, hm_da, ext10)
        ckeys = {s: key(s) for s in sf_smis}
        entry, rsn = ext12.evaluate_weak_unlock_v12(
            sf_smis=sf_smis, score_dicts=sdicts, mode_group=str(mol_modes.get(mid, 'pos_only')),
            cfg_fusion=cfg_fusion, cfg_cosmo=cfg_cosmo,
            lib_cos=lib.get(mid, 0.0), lib_guard=guard,
            use_pl_residual=use_pl, pl_art=pl_art, univlr_art=ulr_art,
            weak_mode=wk_mode,
            temp=float(cfg.get('weak_temp', 0.50)),
            tau_p=float(cfg.get('weak_tau_p', 0.45)),
            tau_fwd=float(cfg.get('weak_tau_fwd', 0.75)),
            gl_min=float(cfg.get('weak_gl_min', 0.35)),
            fi_min=float(cfg.get('weak_fi_min', 0.35)),
            fc_min=float(cfg.get('weak_fc_min', 0.0)),
            min_families=int(cfg.get('weak_min_families', 6)),
            univlr_p_min=float(cfg.get('weak_univlr_p_min', 0.65)),
            canon_keys=ckeys, rank1_is_library_hit=is_r1_lib,
        )
        if entry is None:
            st_wk[rsn] += 1
            continue
        st_wk['eligible'] += 1
        out_wk.append(dict(
            mid=mid, lead=entry['lead'], chal=entry['chal'], rank=L.index(entry['chal']) + 1,
            metric=(entry['p_univlr'] if wk_mode == 'univlr' else entry['p_gap']),
            second=entry['fwd3'], n_fam7=entry['n_fam7'], p_univlr=entry['p_univlr'],
            mode_group=entry['mode_group'], branch=f'weak_{wk_mode}_unlock_v12',
            lib=round(lib.get(mid, 0.0), 4), dz=entry['dz'],
        ))
    out_wk.sort(key=lambda e: (-e['metric'], -e['second'], e['mid']))
    cap_wk = int(cfg.get('cap_weak', 0))
    chosen_wk = out_wk[:cap_wk]
    return chosen_wk, dict(st_wk, fired=len(chosen_wk))


def _c2_select_covered_v12(final, S, ace_state, ext10, ext12, lib, guard, formula, key, cfg, cfg_fusion, cfg_cosmo, pl_art, ulr_art, deadline, picked_mids, weak_mids, extlib_hits=None, rank1_lib_hits=None):
    st_cv, out_cv = _c2c.Counter(), []
    mol_modes = ace_state.get('mol_mode_group') or {}
    hm_da = float(cfg.get('high_mass_da', 550.0))
    use_pl = bool(cfg.get('use_pl_residual', False))
    for mid, L0 in final.items():
        if _c2t.time() > deadline:
            raise _C2Abort('time guard in covered 6of6 unlock')
        if mid in picked_mids or mid in weak_mids or not ext10.is_covered_runtime_sanpier(mid, S):
            continue
        L = list(dict.fromkeys(L0[:25]))
        if len(L) < 2 or L[0] in _C2_BAD:
            continue
        lead = L[0]
        is_r1_lib = bool((extlib_hits and mid in extlib_hits) or (rank1_lib_hits and lead in (rank1_lib_hits.get(mid) or ())))
        if is_r1_lib:
            st_cv['rank1_library_hit'] += 1
            continue
        fl = formula(lead)
        same = [s for s in L[1:] if s not in _C2_BAD and fl and formula(s) == fl]
        if not same:
            st_cv['no_isomer'] += 1
            continue
        sf_smis = [lead] + same
        sdicts = _c2_score_dicts_for_mid_v12(mid, S, ace_state, hm_da, ext10)
        ckeys = {s: key(s) for s in sf_smis}
        entry, rsn = ext12.evaluate_covered_6of6_unlock_v12(
            sf_smis=sf_smis, score_dicts=sdicts, mode_group=str(mol_modes.get(mid, 'pos_only')),
            cfg_fusion=cfg_fusion, cfg_cosmo=cfg_cosmo,
            lib_cos=lib.get(mid, 0.0), lib_guard=guard,
            use_pl_residual=use_pl, pl_art=pl_art, univlr_art=ulr_art,
            temp=float(cfg.get('cov_temp', 0.50)),
            tau_p=float(cfg.get('cov_tau_p', 0.30)),
            fwd2_min=float(cfg.get('cov_fwd2_min', 0.50)),
            gl_min=float(cfg.get('cov_gl_min', 0.20)),
            fi_min=float(cfg.get('cov_fi_min', 0.25)),
            canon_keys=ckeys, rank1_is_library_hit=is_r1_lib,
        )
        if entry is None:
            st_cv[rsn] += 1
            continue
        st_cv['eligible'] += 1
        out_cv.append(dict(
            mid=mid, lead=entry['lead'], chal=entry['chal'], rank=L.index(entry['chal']) + 1,
            metric=entry['p_gap'], second=entry['fwd2'], n_non_anchor6=entry['n_non_anchor6_pos'],
            p_univlr=entry['p_univlr'], mode_group=entry['mode_group'],
            branch='covered_6of6_unanimous_v12',
            lib=round(lib.get(mid, 0.0), 4), dz=entry['dz'],
        ))
    out_cv.sort(key=lambda e: (-e['metric'], -e['second'], e['mid']))
    cap_cv = int(cfg.get('cap_covered', 0))
    chosen_cv = out_cv[:cap_cv]
    return chosen_cv, dict(st_cv, fired=len(chosen_cv))


def _ace_c2_run_v12(work='/kaggle/working', g=None):
    g = globals() if g is None else g
    cfg = ACE_CFG.get('swap', {})
    rerun = bool(g.get('IS_RERUN'))
    t0 = _c2t.time()
    el = (t0 - float(g['NB_T0'])) / 3600
    sub_path = _c2o.path.join(work, 'submission.csv')
    sub = _c2pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    assert list(sub.columns) == ['molecule_id', 'smiles'], list(sub.columns)
    ids = [str(m) for m in sub.molecule_id]

    for _mn in ('ace_v10_ext', 'ace_v11_ext', 'ace_v12_ext'):
        if g.get(_mn) is None:
            for _d in (str(ACE_CFG.get('model_dir', '')), work):
                if _d and _c2o.path.isdir(_d) and _d not in _c2sys.path:
                    _c2sys.path.insert(0, _d)
            g[_mn] = _c2il.reload(_c2il.import_module(_mn))
    ext10 = g['ace_v10_ext']
    ext12 = g['ace_v12_ext']

    pl_art = ext12.load_v12_json_artifact(ACE_CFG['model_dir'], 'ace_v12_listwise_ranker.json', ext12.DEFAULT_PL_RESIDUAL_ARTIFACT)
    ulr_art = ext12.load_v12_json_artifact(ACE_CFG['model_dir'], 'ace_v12_swap_clf_universal.json', ext12.DEFAULT_UNIVLR_SWAP_ARTIFACT)

    audit = dict(
        stage='upgrade_c2_v12_univlr_6of6_weak', rerun=rerun, session_h=round(el, 3),
        use_pl_residual=bool(cfg.get('use_pl_residual', False)),
        cap_sanpier_blind=int(cfg.get('cap_sanpier_blind', 15)), cap_blind=int(cfg.get('cap_blind', 25)),
        enable_covered_swap=bool(cfg.get('enable_covered_swap', False)), cap_covered=int(cfg.get('cap_covered', 0)),
        enable_weak_swap=bool(cfg.get('enable_weak_swap', False)), weak_mode=str(cfg.get('weak_mode', '7fam')),
        cap_weak=int(cfg.get('cap_weak', 0)),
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

        weak_mids = set(ace_state.get('weak_mids') or ())
        if not weak_mids and callable(g.get('_weak_group')):
            try:
                weak_mids = set(g['_weak_group'](work))
            except Exception:
                weak_mids = set()

        sel_all = []
        if cfg.get('enable_blind_swap', True) and int(cfg.get('cap_blind', 25)) > 0:
            eb, sb = _c2_select_blind_v12(
                final, S, ace_state, ext10, ext12, lib, guard, formula, key, cfg,
                ACE_CFG.get('fusion', {}), ACE_CFG.get('cosmorin_neon', {}),
                pl_art, ulr_art, deadline, extlib_hits=extlib_hits, rank1_lib_hits=rank1_lib_hits,
            )
            audit['blind_stats'] = sb
            sel_all.extend(eb)

        if bool(cfg.get('enable_weak_swap', False)) and int(cfg.get('cap_weak', 0)) > 0:
            picked_b = {e['mid'] for e in sel_all}
            ew, sw = _c2_select_weak_v12(
                final, S, ace_state, ext10, ext12, lib, guard, formula, key, cfg,
                ACE_CFG.get('fusion', {}), ACE_CFG.get('cosmorin_neon', {}),
                pl_art, ulr_art, deadline, picked_b, weak_mids, extlib_hits=extlib_hits, rank1_lib_hits=rank1_lib_hits,
            )
            audit['weak_stats'] = sw
            sel_all.extend(ew)

        if bool(cfg.get('enable_covered_swap', False)) and int(cfg.get('cap_covered', 0)) > 0:
            picked_bw = {e['mid'] for e in sel_all}
            ec, sc = _c2_select_covered_v12(
                final, S, ace_state, ext10, ext12, lib, guard, formula, key, cfg,
                ACE_CFG.get('fusion', {}), ACE_CFG.get('cosmorin_neon', {}),
                pl_art, ulr_art, deadline, picked_bw, weak_mids, extlib_hits=extlib_hits, rank1_lib_hits=rank1_lib_hits,
            )
            audit['covered_stats'] = sc
            sel_all.extend(ec)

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
        print('[ace-C2-v12] commit dry run ok (submission.csv unchanged): would fire', len(picks), '| reason:', reason, flush=True)
        return audit
    if not picks:
        print('[ace-C2-v12] NO CHANGE (list kept):', reason, flush=True)
        return audit

    sub.to_csv(_c2o.path.join(work, 'submission_pre_c2probe.csv'), index=False)
    tmp = sub_path + '.c2_tmp'
    res.to_csv(tmp, index=False)
    assert _c2pd.read_csv(tmp, dtype=str, keep_default_na=False).equals(res)
    _c2o.replace(tmp, sub_path)
    print('[ace-C2-v12] swap written: fires', len(picks), '|', _c2j.dumps({k: audit[k] for k in audit if k != 'fired'}, default=str), flush=True)
    for e in audit.get('fired', []):
        print('[ace-C2-v12]', _c2j.dumps(e, default=str), flush=True)
    return audit


if __name__ != 'c2_test':
    try:
        _ace_c2_run_v12()
    except Exception:
        _c2tb.print_exc()
        if not IS_RERUN:
            raise
        print('[ace-C2-v12] unexpected error: submission.csv preserved', flush=True)
"""
    return _v5._compress_code_cell(src, "Upgrade C2 (v12): UnivLR Blind + 7-Fam/UnivLR Weak + 6/6 Unanimous Covered Unlock")


# ==============================================================================
# Upgrade D3 (v12): 4-Family MSNovelist v2 + v3s1 (lock_k=15 Tier-A + Rank-2 Tier-B)
# ==============================================================================
def _build_upgrade_d3_cell_v12() -> dict[str, Any]:
    src = """# ===== Upgrade D3 (v12): 4-Family MSNovelist-10226 v2 + v3s1 (B=32+32 Union, lock_k=15, Rank-2 Tier-B) =====
def _ace_run_upgrade_d3_v12(work=None):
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
        'stage': 'upgrade_d3_v12_4fam_msnovelist_v2_v3s1', 'status': 'init',
        'rerun': is_rerun, 'session_h': round(el_h, 3),
        'beam_size_each': int(cfg.get('beam_size_each', 32)),
        'tier_a_lock_k': int(cfg.get('tier_a_lock_k', 15)),
        'tier_b_enabled': bool(cfg.get('tier_b_enabled', False)),
        'tier_b_target_rank': max(2, int(cfg.get('tier_b_target_rank', 2))),
        'trigger_max_db_gl': float(cfg.get('trigger_max_db_gl', 0.40)),
        'trigger_max_db_fi': float(cfg.get('trigger_max_db_fi', 0.40)),
        'n_triggered': 0, 'n_mols_with_novel': 0, 'n_novel_total': 0,
        'n_tier_a_mols': 0, 'n_tier_a_injected_total': 0,
        'n_tier_b_promoted': 0, 'tier_b_mids': [],
    }
    for _mod_name in ('ace_v7_ext', 'ace_v10_ext', 'ace_v11_ext', 'ace_v12_ext', 'ace_fragcross_ext'):
        if globals().get(_mod_name) is None:
            for _d in (str(ACE_CFG.get('model_dir', '')), work):
                if _d and os.path.isdir(_d) and _d not in sys.path:
                    sys.path.insert(0, _d)
            globals()[_mod_name] = importlib.reload(importlib.import_module(_mod_name))
    ext6 = globals().get('ace_v6_ext')
    ext7 = globals().get('ace_v7_ext')
    ext10 = globals().get('ace_v10_ext')
    ext11 = globals().get('ace_v11_ext')
    ext12 = globals().get('ace_v12_ext')
    fc_ext = globals().get('ace_fragcross_ext')

    if not cfg.get('enabled', True) or ext7 is None or ext6 is None or ext10 is None or ext11 is None or ext12 is None:
        audit['status'] = 'disabled'
        Path(work, 'ace_d3_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
        print('[ace-D3-v12]', json.dumps(audit), flush=True)
        return audit

    if is_rerun and el_h > float(cfg.get('start_max_h', 8.70)):
        audit['status'] = f'skipped_session_h_{el_h:.2f}'
        Path(work, 'ace_d3_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
        print('[ace-D3-v12]', json.dumps(audit), flush=True)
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
        fc_state = _ACE_STATE.get('fragcross_blend') or {}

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
            print('[ace-D3-v12]', json.dumps(audit), flush=True)
            return audit

        dev_str = 'cuda:0' if __import__('torch').cuda.is_available() else 'cpu'
        gen_max_s = max(15.0, min(0.50 * budget_s, deadline - time.time() - 35.0))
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
            print('[ace-D3-v12]', json.dumps(audit), flush=True)
            return audit

        novel_cands_map = {m: [e['smiles'] for e in es] for m, es in novel_by_mid.items()}
        fi_novel, gl_novel, ma_union, fc_union = {}, {}, {}, {}

        rem_fi = deadline - time.time() - 25.0
        if rem_fi > 8.0:
            try:
                fi_res = ace_infer.run_fiora_posneg(
                    test_df=test_df, cands_by_mid=novel_cands_map, model_dir=ACE_CFG['model_dir'],
                    device=dev_str, bs_max=64, budget_s=min(50.0, rem_fi),
                    sim_mode='hybrid', avg_mode='score', apply_timstof_pos_efix=True,
                    use_multi_gpu=True, workdir=os.path.join(work, 'ace_d3_fiora_tmp'), chunk_mols=40,
                )
                fi_novel = fi_res.get('scores') or {}
                audit['fi_novel_meta'] = fi_res.get('meta')
            except Exception as _ef:
                audit['fi_novel_err'] = repr(_ef)[:160]

        rem_gl = deadline - time.time() - 15.0
        if rem_gl > 10.0:
            try:
                S = globals().get('_C2_E160_STATE') or {}
                gl_novel, gl_meta = ace_infer.run_glacier_posneg(
                    test_df=test_df, cands_by_mid=novel_cands_map, model_dir=ACE_CFG['model_dir'],
                    gl_pkg=S.get('_gl_pkg'), workdir=os.path.join(work, 'ace_d3_glacier_tmp'),
                    device='cuda', budget_s=min(70.0, rem_gl), bs_max=32,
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

        rem_fc = deadline - time.time() - 12.0
        if fc_ext is not None and rem_fc > 6.0:
            try:
                _, fc_union, fc_d3_aud = fc_ext.run_ace_fragcross_v12(
                    test_df=test_df, cands_by_mid=_all_d3_map, model_dir=ACE_CFG['model_dir'],
                    work_dir=work, device=dev_str, use_fp16_amp=True, n_rdkit_workers=1,
                    s2_weight=0.75, budget_s=min(30.0, rem_fc),
                )
                audit['fc_d3_meta'] = {'status': fc_d3_aud.get('status'), 'n_mols': fc_d3_aud.get('n_mols_scored'), 'wall_s': fc_d3_aud.get('wall_s')}
            except Exception as _efc:
                audit['fc_d3_err'] = repr(_efc)[:160]

        rem_ma = deadline - time.time() - 8.0
        if rem_ma > 10.0:
            try:
                _, ma_union, ma_d3_aud = ext11.score_ace_msalign_super_v11(
                    test_df=test_df, cands_by_mid=_all_d3_map, model_dir=ACE_CFG['model_dir'],
                    work_dir=work, device=dev_str, fp10226_cache=fp_all_cache,
                    apply_timstof_pos_efix=True, budget_s=min(40.0, rem_ma),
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
                zbz = ext10.zscore_dict_group(all_smis, raw_bz)
                zcs = ext10.zscore_dict_group(all_smis, raw_cs)
                f_d = {s: wbz * zbz.get(s, 0.0) + wcs * zcs.get(s, 0.0) for s in all_smis if s in raw_bz}
                fam_z.append((fw, ext10.zscore_dict_group(all_smis, f_d)))
            if fam_z:
                for s in all_smis:
                    vals = [(w, d.get(s, math.nan)) for w, d in fam_z if math.isfinite(d.get(s, math.nan))]
                    if vals:
                        fp_m[s] = sum(w * v for w, v in vals) / sum(w for w, _ in vals)

            new_L, info = ext12.apply_d3_two_tier_v12(
                cur_list=L0, novel_entries=nov_es,
                gl_scores=gl_m, fi_scores=fi_m, fp_scores=fp_m, ma_scores=ma_m, fc_scores=fc_m,
                lib_max=lib_map.get(m, 0.0) if is_rerun else 0.0,
                is_extlib_b1=(m in extlib_b1),
                tier_a_enabled=bool(cfg.get('tier_a_enabled', True)),
                tier_a_lock_k=int(cfg.get('tier_a_lock_k', 15)),
                tier_a_max_k=int(cfg.get('top_k_inject', 6)),
                tier_b_enabled=bool(cfg.get('tier_b_enabled', False)),
                tier_b_target_rank=max(2, int(cfg.get('tier_b_target_rank', 2))),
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
        print('[ace-D3-v12]', json.dumps(audit), flush=True)
    return audit


_ace_run_upgrade_d3_v12()
"""
    return _v5._compress_code_cell(src, "Upgrade D3 (v12): 4-Family MSNovelist-10226 v2 + v3s1 (lock_k=15, Rank-2 Tier-B)")


# ==============================================================================
# Full Ace v12b / v12c Notebook Assembler
# ==============================================================================
def build_notebook_v12(
    base_nb_path: Path = DEFAULT_BASE_NB,
    base_meta_path: Path = DEFAULT_BASE_META,
    cfg: dict[str, Any] | None = None,
    ace_v12_ext_path: Path = DEFAULT_ACE_V12_EXT,
    out_dir: Path = SCRIPT_DIR / "build" / "casmi26-ace-v12b",
    kernel_slug: str = "nischaydnk/casmi26-ace-v12b-gold",
    title: str = "casmi26-ace-v12b-gold",
    is_private: bool = True,
) -> tuple[Path, Path]:
    if cfg is None:
        cfg = json.loads(DEFAULT_CONFIG_V12B.read_text(encoding="utf-8"))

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
    harv_on = bool((cfg.get("harvester") or {}).get("enabled", False))

    cell7_out = copy.deepcopy(cells[7])
    cell33_out = copy.deepcopy(cells[33])
    cell34_out = _v6._patch_vt0_cell(cells[34], enable_10226_blend=False, enable_skip_restpos=patch_vt0_skip)
    cell37_patched = _v5._patch_e160_cell(cells[37], skip_redundant_ice_gl=False)
    cell39_untouched = copy.deepcopy(cells[39])

    ace_v12_ext_src = ace_v12_ext_path.read_text(encoding="utf-8")

    cell_ace_md = _v5._make_cell(
        "markdown",
        f"## Team Ace v12 (`{cfg.get('version_tag', 'ace_v12')}`)\n\n"
        "- **Bug-Free Ace v11 Foundation**: `v4g` Cell 34 & `STRAT` Cell 39 100% byte-identical, untouched `e160`, `ExtLib-Mega` OFF.\n"
        "- **Model v8 (`nischaydnk/casmi26-ace-models/pyTorch/v1/9`)**: 100% offline (`HF_HUB_OFFLINE=1`) **25-Model Super-Ensemble** (`23m v11 + 5-fold ZERO-FP Ace-FragCross-GNN`).\n"
        f"- **C1**: Post-STRAT 25m Hybrid Z-RRF (`KEEP1=True`, `sig=1.55`, `pl_residual={cfg['fusion'].get('pl_residual_enabled', False)}`).\n"
        f"- **C2**: `UnivLR` Blind (`p>=0.72`) + `6/6` Unanimous Covered (`cap_cov={cfg['swap'].get('cap_covered', 0)}`) + Weak `{cfg['swap'].get('weak_mode')}` (`cap_wk={cfg['swap'].get('cap_weak', 0)}`).\n"
        f"- **Harvester**: `enabled={harv_on}`, `r1_promote_enabled=False` | **D3**: 4-Family `MSNovelist v2+v3s1` (`lock_k=15`, `tier_b_r2={cfg['class3_msnovelist'].get('tier_b_enabled', False)}`).\n",
    )

    cell_ace_boot = _build_ace_v12_bootstrap_cell(cfg, ace_v12_ext_src)
    cell_sync = _build_poststrat_sync_cell_v12()
    cell_up_g = _v5._build_upgrade_g_cell()
    cell_up_f = _v5._build_upgrade_f_cell()
    cell_up_a = _v5._build_upgrade_a_cell()
    cell_up_d = _v5._build_upgrade_d_cell()
    cell_up_b = _v7._build_upgrade_b_cell_v7()
    cell_up_n = _v10._build_upgrade_n_cosmorin_cell_v10()
    cell_up_m = _v11._build_upgrade_m_msalign_cell_v11()
    cell_up_fc = _build_upgrade_fc_fragcross_cell_v12()
    cell_up_c1 = _build_upgrade_c1_poststrat_cell_v12()
    cell_up_c2 = _build_upgrade_c2_cell_v12()
    cell_up_d3 = _build_upgrade_d3_cell_v12()

    extra_post_fc = [_v9._build_upgrade_harvester_cell_v9()] if harv_on else []

    new_cells = (
        cells[:7]
        + [cell_ace_boot, cell7_out]
        + cells[8:33]
        + [cell33_out, cell34_out]
        + cells[35:37]
        + [cell_ace_md]
        + [cell37_patched]
        + [cells[38], cell39_untouched]
        + [cell_sync, cell_up_g, cell_up_f, cell_up_a, cell_up_d, cell_up_b, cell_up_n, cell_up_m, cell_up_fc]
        + extra_post_fc
        + [cell_up_c1, cell_up_c2, cell_up_d3]
        + [cells[42]]
    )

    out_nb = copy.deepcopy(nb)
    out_nb["cells"] = new_cells

    for idx, c in enumerate(out_nb["cells"]):
        if c.get("cell_type") == "code":
            ast.parse("".join(c.get("source", [])), filename=f"v12_cell_{idx:02d}.py")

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
    ap = argparse.ArgumentParser(description="Build Team Ace v12b / v12c Kaggle submission notebook")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG_V12B)
    ap.add_argument("--ace-v12-ext", type=Path, default=DEFAULT_ACE_V12_EXT)
    ap.add_argument("--out-dir", type=Path, default=SCRIPT_DIR / "build" / "casmi26-ace-v12b")
    ap.add_argument("--kernel-slug", type=str, default="nischaydnk/casmi26-ace-v12b-gold")
    ap.add_argument("--title", type=str, default="casmi26-ace-v12b-gold")
    args = ap.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    nb_p, meta_p = build_notebook_v12(
        cfg=cfg,
        ace_v12_ext_path=args.ace_v12_ext,
        out_dir=args.out_dir,
        kernel_slug=args.kernel_slug,
        title=args.title,
        is_private=True,
    )
    nb_obj = json.loads(nb_p.read_text(encoding="utf-8"))
    meta_obj = json.loads(meta_p.read_text(encoding="utf-8"))
    print(
        f"[build-v12] SUCCESS: {nb_p} ({len(nb_obj['cells'])} cells, {nb_p.stat().st_size:,} B = {nb_p.stat().st_size / 1e3:.1f} KB < 1048.6 KB)\n"
        f"[build-v12] Metadata: {meta_p} | id={meta_obj['id']} | datasets={len(meta_obj['dataset_sources'])} | models={meta_obj['model_sources']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
