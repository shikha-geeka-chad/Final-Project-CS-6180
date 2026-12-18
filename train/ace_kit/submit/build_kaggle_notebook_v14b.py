#!/usr/bin/env python3
"""Build Team Ace v14b (`casmi26-ace-v14b-gold`) Kaggle Submission Notebook.

Surgical, zero-regression upgrade of `Ace v14 Gold` unlocking 100%-coverage mass-sorted
4-Way PubChem 106M FingerprintIndex scanning:
  1. Preserves 100% of verified `Ace v14 Gold` (`sanpier-0531` foundation, 27-model weights,
     `C2 -> C1 -> D3` order, all C2/C1/D3 thresholds untouched!).
  2. Uses `scan_pubchem_fpi_readonly_v14b` (mass-sorted shard traversal + sparse byte-LUT
     dot product + targeted top-K SMILES decode, Pearson r = 1.00000000 vs `ace_v9_ext`).
  3. Raises `fpi_max_seconds_commit` (35 -> 180s), `fpi_max_seconds_rerun` (210 -> 1200s),
     `max_s2_cands` (70 -> 100), `min_pc_slots` (8 -> 12), and `ace_msalign_super.budget_s_rerun`
     (900 -> 1200s).
  4. Points cleanly to Kaggle Model `v10b` (`nischaydnk/casmi26-ace-models/pyTorch/v1/13`)
     and new kernel slug `nischaydnk/casmi26-ace-v14b-gold`.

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
import build_kaggle_notebook_v14 as _v14

DEFAULT_BASE_NB = _v5.DEFAULT_BASE_NB
DEFAULT_BASE_META = _v5.DEFAULT_BASE_META
DEFAULT_ACE_V14_EXT = SCRIPT_DIR / "ace_v14_ext.py"
DEFAULT_ACE_PX_EXT = SCRIPT_DIR / "ace_physcross_ext.py"
DEFAULT_CONFIG_V14B = SCRIPT_DIR / "v14b_gold_config.json"


def _build_ace_v14b_bootstrap_cell(cfg: dict[str, Any], ace_v14_ext_src: str, ace_px_ext_src: str) -> dict[str, Any]:
    ast.parse(ace_v14_ext_src, filename="ace_v14_ext.py")
    ast.parse(ace_px_ext_src, filename="ace_physcross_ext.py")

    rt = cfg.get("runtime_surgery") or {}
    assert not bool(rt.get("skip_e160_redundant_ice_gl", False)), "v14b HARD RULE: keep e160 untouched for STRAT parity!"
    assert not bool(rt.get("patch_v4g_pubchem_fpi", False)), "v14b HARD RULE: keep v4g untouched (readonly FPI runs post-STRAT)!"
    assert not bool((cfg.get("extlib_mega") or {}).get("enabled", False)), "v14b HARD RULE: extlib_mega MUST be disabled!"
    assert bool((cfg.get("fusion") or {}).get("cross_formula", True)), "v14b HARD RULE: cross_formula C1 MUST be True!"
    assert bool((cfg.get("fusion") or {}).get("keep1", True)), "v14b HARD RULE: C1 keep1 (relative to C2) MUST be True!"
    assert (cfg.get("swap") or {}).get("order") == "c2_before_c1", "v14b HARD RULE: C2 MUST run BEFORE C1!"
    assert (cfg.get("fusion") or {}).get("order") == "c1_after_c2", "v14b HARD RULE: C1 MUST run AFTER C2!"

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

    src = f"""# ===== Team Ace v14b Bootstrap: Config + Model v10b (v1/13) Auto-Discovery + Offline HF + Embedded v14/PhysCross Ext =====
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
        '/kaggle/input/models/nischaydnk/casmi26-ace-models/pytorch/v1/13',
        '/kaggle/input/casmi26-ace-models/pytorch/v1/13',
        '/kaggle/input/models/nischaydnk/casmi26-ace-models/pyTorch/v1/13',
        '/kaggle/input/casmi26-ace-models/pyTorch/v1/13',
        '/kaggle/input/models/nischaydnk/casmi26-ace-models/PyTorch/v1/13',
    ]
    for marker in ('manifest_v10b.json', 'manifest_v10.json'):
        for c in cands:
            if c and _ace_os.path.isfile(_ace_os.path.join(c, marker)):
                return c
    for pat in ('manifest_v10b.json', 'manifest_v10.json', 'ace_v13_physcross_setx_fold0_fp16.pt'):
        hits = sorted(_ace_glob.glob(f'/kaggle/input/**/{{pat}}', recursive=True), key=len)
        if hits:
            p = _ace_Path(hits[0]).parent
            return str(p.parent if p.name in ('ace_physcross_setx', 'fold0') else p)
    return str(cfg_dir)


def _ace_load_modules_v14(work='/kaggle/working'):
    work_p = _ace_Path(work)
    work_p.mkdir(parents=True, exist_ok=True)
    model_dir = _ace_Path(_ace_resolve_model_dir_v14(ACE_CFG.get('model_dir', '/kaggle/input/models/nischaydnk/casmi26-ace-models/pytorch/v1/13')))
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
_fpi_v14b_ok = bool(ace_v14_ext is not None and hasattr(ace_v14_ext, 'scan_pubchem_fpi_readonly_v14b'))
assert _fpi_v14b_ok, 'Expected scan_pubchem_fpi_readonly_v14b in ace_v14_ext!'
print(
    '[ace-v14b] loaded from', ace_infer.__file__,
    '| tag=', ACE_CFG.get('version_tag'),
    '| model_dir=', ACE_CFG['model_dir'],
    '| cosmorin_dir=', (str(_ace_Path(_cosmo_hits[0]).parent) if _cosmo_hits else 'NOT_FOUND'),
    '| fpi_v14b=', _fpi_v14b_ok,
    '| gl3=', _gl3_ok, '| px=', _px_ok, '| msalign=', _msal_ok, '| fragcross=', _fc_ok,
    '| order=C2->C1->D3 | cross_formula=', ACE_CFG['fusion'].get('cross_formula', True),
    '| max_s2=', ACE_CFG['stage1_2_expansion'].get('max_s2_cands', 100),
    '| max_s3=', ACE_CFG['stage1_2_expansion'].get('max_s3_cands', 50),
    '| min_pc_slots=', ACE_CFG['stage1_2_expansion'].get('min_pc_slots', 12),
    flush=True,
)
"""
    ast.parse(src, filename="ace_v14b_bootstrap.py")
    return _v5._make_cell("code", src)


def _build_stage12_expansion_and_msalign_cell_v14b() -> dict[str, Any]:
    src = """# ===== Ace v14b Stage-1/2 Unified Expansion (Mass-Sorted Sparse-LUT 4-Way PubChem 106M + VT0 + e004 + Analog) + Ace-MSAlign+ Super -> Top-50 S3_pool =====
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

    audit = {'stage': 'ace_v14b_stage12_expand_and_msalign', 'status': 'init', 'rerun': is_rerun, 'session_h': round(el_h, 3)}
    try:
        z_s2_cal = _ACE_STATE.get('z_s2_cal') or {}
        z_ul_cal = _ACE_STATE.get('z_ul_cal') or {}
        z_dr_cal = _ACE_STATE.get('z_dr_cal') or {}

        if exp_cfg.get('enabled', True) and active_mids:
            fpi_max_s = float(exp_cfg.get('fpi_max_seconds_rerun', 1200.0) if is_rerun else exp_cfg.get('fpi_max_seconds_commit', 180.0))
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
                max_s2_cands=int(exp_cfg.get('max_s2_cands', 100)),
            )
            audit['pool_audit'] = pool_aud
            if not is_rerun and bool(exp_cfg.get('fpi_enabled', True)):
                _fm = pool_aud.get('fpi_meta') or {}
                if _fm.get('pc_dir'):
                    assert _fm.get('status') == 'ok', f'Expected FPI status==ok on commit (not budget_capped): {_fm}'
                    _covered_mols = int(_fm.get('n_mols_scanned', 0)) + int(_fm.get('n_mols_empty_window', 0))
                    assert _covered_mols == len(active_mids), f'Expected 100% commit FPI coverage ({len(active_mids)} mols): {_fm}'
        else:
            s2_pool = {m: list(post_lists.get(m) or [])[:25] for m in active_mids}
            prov_map = {m: {s: {'source': 'poststrat_top25', 'orig_rank': i, 'is_novel': False, 'pop': 0.0} for i, s in enumerate(L)} for m, L in s2_pool.items()}
            fp4_scores = {}

        _ACE_STATE['prov_map'] = prov_map
        _ACE_STATE['fp4_stage1'] = fp4_scores

        # Run Ace-MSAlign+ Super ONCE over full Stage-2 pool (up to 100 cands/mol — zero redundant Stage-3 rerun!)
        msal_sup = {}
        if ma_cfg.get('enabled', True) and (not is_rerun or el_h <= float(ma_cfg.get('start_max_h', 8.40))):
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            budget_s = float(ma_cfg.get('budget_s_rerun', 1200.0) if is_rerun else ma_cfg.get('budget_s_commit', 240.0))
            abort_abs = float(globals().get('NB_T0', t0)) + float(ma_cfg.get('abort_h', 8.65)) * 3600.0 if is_rerun else None
            per_ch, msal_sup, ma_aud = ext14.score_ace_msalign_super_v14(
                test_df=test_df, cands_by_mid=s2_pool, model_dir=ACE_CFG['model_dir'], work_dir=work,
                device='cuda:0' if torch.cuda.is_available() else 'cpu',
                fp10226_cache=_ACE_STATE.get('fp10226_cache'),
                apply_timstof_pos_efix=bool(ma_cfg.get('apply_timstof_pos_efix', True)),
                max_cands_per_mol=int(ma_cfg.get('max_cands_per_mol', 100)),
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
            min_pc_slots=int(exp_cfg.get('min_pc_slots', 12)),
            min_vt_slots=int(exp_cfg.get('min_vt_slots', 4)),
        )
        _ACE_STATE['s3_pool'] = s3_pool
        S['_fc_cands_by_mid'] = dict(s3_pool)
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
        print('[ace-S12-v14b]', json.dumps({k: audit[k] for k in audit if k != 'msalign_audit'}, default=str), flush=True)
        if 'msalign_audit' in audit:
            print('[ace-M-v14b]', json.dumps(audit['msalign_audit'], default=str), flush=True)
    return audit


_ace_run_stage12_and_msalign_v14()
"""
    return _v5._compress_code_cell(src, "Ace v14b Stage-1/2 Mass-Sorted FPI + Ace-MSAlign+ Super -> Top-50 S3_pool")


def build_notebook_v14b(
    base_nb_path: Path = DEFAULT_BASE_NB,
    base_meta_path: Path = DEFAULT_BASE_META,
    cfg: dict[str, Any] | None = None,
    ace_v14_ext_path: Path = DEFAULT_ACE_V14_EXT,
    ace_px_ext_path: Path = DEFAULT_ACE_PX_EXT,
    out_dir: Path = SCRIPT_DIR / "build" / "casmi26-ace-v14b",
    kernel_slug: str = "nischaydnk/casmi26-ace-v14b-gold",
    title: str = "casmi26-ace-v14b-gold",
    is_private: bool = True,
) -> tuple[Path, Path]:
    if cfg is None:
        cfg = json.loads(DEFAULT_CONFIG_V14B.read_text(encoding="utf-8"))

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
        f"## Team Ace v14b (`{cfg.get('version_tag', 'ace_v14b')}`)\n\n"
        "- **Untouched `sanpier-0531` Foundation**: `v4g`, `e160`, and `STRAT` 100% preserved.\n"
        "- **Model v10b (`nischaydnk/casmi26-ace-models/pyTorch/v1/13`)**: 100% offline **27-Model Super-Ensemble** "
        "+ **100%-Coverage Mass-Sorted Sparse-LUT 4-Way PubChem 106M FPI Scanner** (`scan_pubchem_fpi_readonly_v14b`).\n"
        "- **Stage-1/2 Expansion**: `max_s2_cands=100`, `min_pc_slots=12`, `fpi_max_seconds_rerun=1200s`, `max_s3_cands=50`.\n"
        "- **Bug-Free Order (`C2 -> C1 -> D3`)**: Identical calibrated v14 thresholds & 27-model weights.\n",
    )

    cell_ace_boot = _build_ace_v14b_bootstrap_cell(cfg, ace_v14_ext_src, ace_px_ext_src)
    cell_sync = _v14._build_poststrat_sync_cell_v14()
    cell_up_b = _v7._build_upgrade_b_cell_v7()
    cell_s12_ma = _build_stage12_expansion_and_msalign_cell_v14b()
    cell_up_gpx = _v14._build_upgrade_fiora_physcross_cell_v14()
    cell_up_a = _v14._build_upgrade_a_glacier_v14()
    cell_up_f = _v5._build_upgrade_f_cell()
    cell_up_d = _v5._build_upgrade_d_cell()
    cell_up_n = _v14._build_upgrade_n_cosmorin_cell_v14()
    cell_up_fc = _v14._build_upgrade_fc_fragcross_cell_v14()
    cell_up_c2 = _v14._build_upgrade_c2_first_cell_v14()
    cell_up_c1 = _v14._build_upgrade_c1_after_c2_cell_v14()
    cell_up_d3 = _v14._build_upgrade_d3_cell_v14()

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
            ast.parse("".join(c.get("source", [])), filename=f"v14b_cell_{idx:02d}.py")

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
    ap = argparse.ArgumentParser(description="Build Team Ace v14b Kaggle submission notebook")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG_V14B)
    ap.add_argument("--ace-v14-ext", type=Path, default=DEFAULT_ACE_V14_EXT)
    ap.add_argument("--ace-px-ext", type=Path, default=DEFAULT_ACE_PX_EXT)
    ap.add_argument("--out-dir", type=Path, default=SCRIPT_DIR / "build" / "casmi26-ace-v14b")
    ap.add_argument("--kernel-slug", type=str, default="nischaydnk/casmi26-ace-v14b-gold")
    ap.add_argument("--title", type=str, default="casmi26-ace-v14b-gold")
    args = ap.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    nb_p, meta_p = build_notebook_v14b(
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
        f"[build-v14b] SUCCESS: {nb_p} ({len(nb_obj['cells'])} cells, {nb_p.stat().st_size:,} B = {nb_p.stat().st_size / 1e3:.1f} KB < 1048.6 KB)\n"
        f"[build-v14b] Metadata: {meta_p} | id={meta_obj['id']} | datasets={len(meta_obj['dataset_sources'])} | models={meta_obj['model_sources']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
