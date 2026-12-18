#!/usr/bin/env python3
"""Build Team Ace v7 Kaggle Submission Notebooks (Model v6) from verified sanpier-0531 + v6c baseline.

Key Ace v7 Upgrades (stacking cleanly on v6c Option 1 gate-parity recovery):
  1. Model v6 (`nischaydnk/casmi26-ace-models/pyTorch/v1/6`, 3.71 GB FP16-only):
     - 5f FIORA-PosNeg v2, 5f Spec2FP-10226 v2, FINAL 3f UltraMS-10226 v2,
       NEW 5f FP16-safe SSL DreaMS-10226, NEW MSNovelist-10226 v2 + offline formula solver,
       5f GLACIER-PosNeg v1, 5f ICEBERG-PosNeg v1, 5f IsomerCross-Pro v1, ExtLib-Mega-Clean.
  2. Cut #1 (e160 Cell 37): skip redundant [M+H]+ ICE/GL (-30-45m).
  3. Cut #2 (v4g Cell 34 PubChem 105.9M): 100% v6c Option 1 decoupled gate parity!
     - 4-way variance-matched blend (Spec2FP v2 + UltraMS v2 + DreaMS-10226 + FPNet) for RANKING ONLY.
     - Unmodified z_fpn strictly preserved for best_pool_fz, fz_top, raw_fz, & untruncated Pass-1 S_fpn.
  4. Cut #3 (VT0 Cell 34): hoisted ONLY_MIDS (notrestpos, -15-25m); patch_vt0_10226_logits=False.
  5. Upgrade B: 3-Family 10,226-bit Neural FP (5f Spec2FP v2 + 3f UltraMS v2 + 5f DreaMS-10226),
     caching raw/calibrated logits for Upgrade D3 (MSNovelist-10226 v2).
  6. Upgrade C1: Mode-Aware Clean Fusion (+DreaMS-10226 3-fam 0.40/0.15/0.45, unit_var=False, KEEP1).
  7. Upgrade C2: Blind (sanpier_verbatim) + Covered V10-Aware Rank-1 Unlock (+DreaMS-10226, strict lib guards).
  8. NEW Upgrade D3: MSNovelist-10226 v2 2-Tier Class-3 De Novo Rescue (Tier A Ranks 2-25 + ultra-strict
     Tier B Rank-1 with live 5f FIORA v2 + 5f GLACIER + 3-Fam FP rescoring, time-capped <= 240s).
  9. Notebook Size Safety: loads ace_infer/ace_v6_ext/ace_v7_ext directly from Model v6 (no inline code bloat),
     staying comfortably under Kaggle's 1,048,576 B (1 MiB) ceiling!
"""

from __future__ import annotations

import argparse
import ast
import base64
import copy
import hashlib
import json
import lzma
import re
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import build_kaggle_notebook as _v5
import build_kaggle_notebook_v6 as _v6

DEFAULT_BASE_NB = _v5.DEFAULT_BASE_NB
DEFAULT_BASE_META = _v5.DEFAULT_BASE_META


# ==============================================================================
# Cut #2 (v7): v4g Cell 34 PubChem — Decoupled 4-Way Ranking (S2+UL+DR+FPN) + Exact z_fpn Gate Parity
# ==============================================================================
_V4G_C34_RUNNER_BLEND_SNIPPET_V7 = r'''    del bank; torch.cuda.empty_cache()
    if os.environ.get('ACE_V5_PUBCHEM_FPI', '1') == '1' and tasks:
        try:
            _ace_work = os.environ.get('ACE_WORK_DIR', '/kaggle/working')
            _ace_mdir = os.environ.get('ACE_MODEL_DIR', '/kaggle/input/casmi26-ace-models/pytorch/v1/6')
            for _p_ace in (_ace_mdir, _ace_work):
                if _p_ace and os.path.isdir(_p_ace) and _p_ace not in sys.path:
                    sys.path.insert(0, _p_ace)
            import ace_v7_ext as _av7_pc
            _s2_off = float(os.environ.get('ACE_V6_S2_OFFSET', '1.00'))
            _ul_off = float(os.environ.get('ACE_V6_UL_OFFSET', '1.00'))
            _dr_off = float(os.environ.get('ACE_V7_DR_OFFSET', '1.00'))
            _cache_p = os.path.join(_ace_work, 'ace_v7_10226_logits.npz')
            _ens_res = _av7_pc.predict_10226_4way_ensemble_logits(
                te, mids=[str(t[0]) for t in tasks], model_dir=_ace_mdir, device=dev,
                s2_offset=_s2_off, ul_offset=_ul_off, dr_offset=_dr_off,
                apply_timstof_pos_efix=True, mask_domain_shortcuts=True,
                cache_path=_cache_p,
            )
            _z_s2_map = _ens_res.get('z_s2') or {}
            _z_ul_map = _ens_res.get('z_ul') or {}
            _z_dr_map = _ens_res.get('z_dr') or {}
            _blended, _new_tasks = 0, []
            for _mid_t, _tgt_t, _z_fpn in tasks:
                _ms = str(_mid_t)
                _z_s2 = _z_s2_map.get(_ms)
                _z_ul = _z_ul_map.get(_ms)
                _z_dr = _z_dr_map.get(_ms)
                if _z_s2 is not None or _z_ul is not None or _z_dr is not None:
                    _z_use = _av7_pc.blend_4way_10226_with_fpnet(_z_fpn, _z_s2, _z_ul, _z_dr, float(_tgt_t))
                    _blended += 1
                else:
                    _z_use = _z_fpn
                # Ace v6c/v7 invariant (Defect #1A): NEVER overwrite extra[_mid_t]['best_pool_fz']!
                # best_pool_fz, fz_top, raw_fz, and Pass-1 S_fpn strictly use unmodified z_fpn.
                _new_tasks.append((_mid_t, _tgt_t, _z_use, _z_fpn))
            tasks = _new_tasks
            print(f'[ace-v7-pc] decoupled 4-way 10226 ranking (S2+UL+DR+FPN) + exact z_fpn gate parity for {_blended}/{len(tasks)} mols | meta={_ens_res.get("meta")}', flush=True)
        except Exception as _ace_e:
            print('[ace-v7-pc] 4-way 10226 blend fallback to FPNet:', repr(_ace_e), flush=True)'''


def _patch_v4g_cell34_in_cell7_v7(cell: dict[str, Any]) -> dict[str, Any]:
    """Cut #2 (v7): Exact v6c Option 1 V17_PATCH (unmodified z_fpn gate parity) + 4-way S2+UL+DR+FPN ranking."""
    src = "".join(cell.get("source", []))
    m_b85 = re.search(r"b85decode\('([^']+)'\)", src)
    m_sha = re.search(r"hexdigest\(\)\s*==\s*'([0-9a-f]{64})'", src)
    if not m_b85 or not m_sha:
        raise RuntimeError("Could not locate b85 payload or sha256 guard in sanpier Cell 7!")
    b85_orig, sha_orig = m_b85.group(1), m_sha.group(1)
    body = lzma.decompress(base64.b85decode(b85_orig)).decode("utf-8")

    m_fb = re.search(r"FROZEN_B64\s*=\s*'([A-Za-z0-9+/=]+)'", body)
    m_fsha = re.search(r"FROZEN_SHA256\s*=\s*'([0-9a-f]{64})'", body)
    if not m_fb or not m_fsha:
        raise RuntimeError("Could not locate FROZEN_B64 or FROZEN_SHA256 in Cell 7 body!")
    fb_orig, fsha_orig = m_fb.group(1), m_fsha.group(1)

    nb_v4g = json.loads(base64.b64decode(fb_orig).decode("utf-8"))
    c34_src = "".join(nb_v4g["cells"][34]["source"])
    tree34 = ast.parse(c34_src)

    lits: dict[str, str] = {}
    for node in tree34.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            nm = node.targets[0].id
            if nm in ("CORE", "V17_PATCH", "RUNNER"):
                lits[nm] = ast.literal_eval(node.value)
    if set(lits.keys()) != {"CORE", "V17_PATCH", "RUNNER"}:
        raise RuntimeError(f"Unexpected v4g Cell 34 literals: {list(lits.keys())}")

    runner_anchor = "    del bank; torch.cuda.empty_cache()"
    if runner_anchor not in lits["RUNNER"]:
        raise RuntimeError("Expected anchor not found in v4g Cell 34 RUNNER!")

    # Reuse exact v6c verified _V4G_C34_FPI_V17_APPEND_V6 (exact z_fpn gate parity)!
    v17_append = _v6._V4G_C34_FPI_V17_APPEND_V6
    new_v17 = lits["V17_PATCH"] + v17_append
    new_runner = lits["RUNNER"].replace(runner_anchor, _V4G_C34_RUNNER_BLEND_SNIPPET_V7, 1)

    ast.parse(lits["CORE"] + new_v17, filename="v4g_c34_probe_core2_v7.py")
    ast.parse(new_runner, filename="v4g_c34_pc_runner_v7.py")

    write_anchor = "open('/kaggle/working/probe_core2.py', 'w').write(CORE + V17_PATCH)"
    if write_anchor not in c34_src:
        raise RuntimeError("Expected write_anchor not found in v4g Cell 34!")
    inject_c34 = (
        f"V17_PATCH = V17_PATCH + {v17_append!r}\n"
        f"RUNNER = RUNNER.replace({runner_anchor!r}, {_V4G_C34_RUNNER_BLEND_SNIPPET_V7!r}, 1)\n"
        + write_anchor
    )
    c34_new = c34_src.replace(write_anchor, inject_c34, 1)
    ast.parse(c34_new, filename="v4g_cell_34_patched_v7.py")

    nb_v4g["cells"][34]["source"] = c34_new.splitlines(keepends=True)
    frozen_bytes_new = json.dumps(nb_v4g, separators=(",", ":")).encode("utf-8")
    fb_new = base64.b64encode(frozen_bytes_new).decode("ascii")
    fsha_new = hashlib.sha256(frozen_bytes_new).hexdigest()

    body_new = body.replace(fb_orig, fb_new, 1).replace(fsha_orig, fsha_new, 1)
    ast.parse(body_new, filename="cell_07_body_patched_v7.py")

    body_bytes_new = body_new.encode("utf-8")
    b85_new = base64.b85encode(lzma.compress(body_bytes_new, preset=9)).decode("ascii")
    sha_new = hashlib.sha256(body_bytes_new).hexdigest()

    src_new = src.replace(b85_orig, b85_new, 1).replace(sha_orig, sha_new, 1)
    ast.parse(src_new, filename="cell_07_wrapper_patched_v7.py")
    patched = copy.deepcopy(cell)
    patched["source"] = src_new.splitlines(keepends=True)
    return patched


# ==============================================================================
# Ace v7 Bootstrap Cell (Lightweight — loads ace_infer/v6_ext/v7_ext from Model v6!)
# ==============================================================================
def _build_ace_v7_bootstrap_cell(cfg: dict[str, Any]) -> dict[str, Any]:
    cfg_json = json.dumps(cfg, separators=(",", ":"), sort_keys=False)
    rt = cfg.get("runtime_surgery") or {}
    fpi_flag = "1" if rt.get("patch_v4g_pubchem_fpi", True) else "0"
    vt0_10226_flag = "1" if rt.get("patch_vt0_10226_logits", False) else "0"
    vt0_skip_flag = "1" if rt.get("patch_vt0_skip_restpos", True) else "0"
    s2_off = float((cfg.get("spec2fp_10226") or {}).get("logit_offset", 1.00))
    ul_off = float((cfg.get("ultrams_10226") or {}).get("logit_offset", 1.00))
    dr_off = float((cfg.get("dreams_10226") or {}).get("logit_offset", 1.00))

    src = f"""# ===== Team Ace v7 Bootstrap: Config + Model v6 Auto-Discovery Loader (<1 MiB Safe) =====
import glob as _ace_glob, importlib as _ace_il, json as _ace_json, os as _ace_os, sys as _ace_sys
from pathlib import Path as _ace_Path

ACE_CFG = _ace_json.loads(r'''{cfg_json}''')
_ACE_STATE = {{}}


def _ace_resolve_model_dir(cfg_dir):
    cands = [
        str(cfg_dir or ''),
        '/kaggle/input/models/nischaydnk/casmi26-ace-models/pytorch/v1/6',
        '/kaggle/input/casmi26-ace-models/pytorch/v1/6',
        '/kaggle/input/models/nischaydnk/casmi26-ace-models/pyTorch/v1/6',
        '/kaggle/input/casmi26-ace-models/pyTorch/v1/6',
    ]
    for c in cands:
        if c and _ace_os.path.isfile(_ace_os.path.join(c, 'ace_v7_ext.py')):
            return c
    for pat in ('ace_v7_ext.py', 'manifest_v6.json', 'dreams_10226_fold0_fp16.pt'):
        hits = sorted(_ace_glob.glob(f'/kaggle/input/**/{{pat}}', recursive=True), key=len)
        if hits:
            return str(_ace_Path(hits[0]).parent)
    return str(cfg_dir)


def _ace_load_modules(work='/kaggle/working'):
    model_dir = _ace_Path(_ace_resolve_model_dir(ACE_CFG.get('model_dir', '/kaggle/input/casmi26-ace-models/pytorch/v1/6')))
    ACE_CFG['model_dir'] = str(model_dir)
    _ace_os.environ['ACE_MODEL_DIR'] = str(model_dir)
    _ace_os.environ['ACE_WORK_DIR'] = str(work)
    _ace_os.environ['ACE_V5_PUBCHEM_FPI'] = '{fpi_flag}'
    _ace_os.environ['ACE_V6_VT0_10226'] = '{vt0_10226_flag}'
    _ace_os.environ['ACE_V6_VT0_SKIP_RESTPOS'] = '{vt0_skip_flag}'
    _ace_os.environ['ACE_V6_S2_OFFSET'] = '{s2_off:.4f}'
    _ace_os.environ['ACE_V6_UL_OFFSET'] = '{ul_off:.4f}'
    _ace_os.environ['ACE_V7_DR_OFFSET'] = '{dr_off:.4f}'
    for d in (str(model_dir), str(work)):
        if d and _ace_os.path.isdir(d) and d not in _ace_sys.path:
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
    return ace_infer, ace_v6_ext, ace_v7_ext


ace_infer, ace_v6_ext, ace_v7_ext = _ace_load_modules(str(globals().get('ROOT', '/kaggle/working')))
ace_v5_ext = ace_v6_ext
_idx_p, _meta_p = ace_infer.discover_extlib_mega_files(ACE_CFG['model_dir'])
_msn_ok = _ace_Path(ACE_CFG['model_dir'], 'msnovelist_10226_v2_fp16.pt').is_file()
_fa_ok = _ace_Path(ACE_CFG['model_dir'], 'offline_formula_assets_v7.npz').is_file()
_dr_n = len(ace_infer.discover_checkpoints(ACE_CFG['model_dir'], patterns=('dreams_10226_fold*_fp16.pt', 'dreams_10226_fold*.pt')))
print(
    '[ace-v7] loaded from', ace_infer.__file__,
    '| model_dir=', ACE_CFG['model_dir'],
    '| glpn=', len(ace_infer.discover_glacier_checkpoints(ACE_CFG['model_dir'])),
    '| icepn=', len(ace_infer.discover_iceberg_checkpoints(ACE_CFG['model_dir'])),
    '| fiora_v2=', len(ace_infer.discover_fiora_checkpoints(ACE_CFG['model_dir'])),
    '| icx=', len(ace_infer.discover_isomercross_checkpoints(ACE_CFG['model_dir'])),
    '| s2_v2=', len(ace_infer.discover_spec2fp_10226_checkpoints(ACE_CFG['model_dir'])),
    '| ul_v2=', len(ace_infer.discover_ultrams_10226_checkpoints(ACE_CFG['model_dir'])),
    '| dreams=', _dr_n,
    '| msnovelist_v2=', _msn_ok, '| formula_assets=', _fa_ok,
    '| extlib_mega=', bool(_idx_p and _meta_p),
    '| ace_v7_ext_loaded=', ace_v7_ext is not None,
    flush=True,
)
"""
    ast.parse(src)
    return _v5._make_cell("code", src)


# ==============================================================================
# Upgrade B (v7): 3-Family 10,226-bit Neural FP (S2 v2 + UL v2 + DreaMS-10226)
# ==============================================================================
def _build_upgrade_b_cell_v7() -> dict[str, Any]:
    src = """# ===== Upgrade B (v7): 3-Family 10,226-Bit Neural FP (S2 v2 + UL v2 + 5f DreaMS-10226) + Logit Cache =====
def _ace_run_upgrade_b(work=None):
    import gc, json, os, time, traceback
    from pathlib import Path
    import pandas as pd

    t0 = time.time()
    work = str(work or globals().get('ROOT', '/kaggle/working'))
    s10_cfg = ACE_CFG.get('spec2fp_10226', {})
    u10_cfg = ACE_CFG.get('ultrams_10226', {})
    d10_cfg = ACE_CFG.get('dreams_10226', {})
    ext6 = globals().get('ace_v6_ext')
    ext7 = globals().get('ace_v7_ext')
    if ext7 is None:
        import importlib as _il_b7, sys as _sys_b7
        _mdir_b7 = str(ACE_CFG.get('model_dir', ''))
        if _mdir_b7 and os.path.isdir(_mdir_b7) and _mdir_b7 not in _sys_b7.path:
            _sys_b7.path.insert(0, _mdir_b7)
        import ace_v7_ext as _av7_b
        ext7 = _il_b7.reload(_av7_b)
        globals()['ace_v7_ext'] = ext7

    s10_audit = {'stage': 'upgrade_b_spec2fp_10226_v2', 'status': 'init'}
    u10_audit = {'stage': 'upgrade_b_ultrams_10226_v2', 'status': 'init'}
    d10_audit = {'stage': 'upgrade_b_dreams_10226', 'status': 'init'}

    is_rerun = bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))
    s10_ckpts = ace_infer.discover_spec2fp_10226_checkpoints(ACE_CFG['model_dir']) if (s10_cfg.get('enabled', True) and ext6 is not None) else []
    u10_ckpts = ace_infer.discover_ultrams_10226_checkpoints(ACE_CFG['model_dir']) if (u10_cfg.get('enabled', True) and ext6 is not None) else []
    d10_ckpts = ext7.discover_dreams_10226_checkpoints(ACE_CFG['model_dir']) if (d10_cfg.get('enabled', True) and ext7 is not None) else []

    _ACE_STATE.update(
        s2fp10226_bz={}, s2fp10226_cos={}, s2fp10226_fused={}, z_s2_raw={}, z_s2_cal={},
        ultrams10226_bz={}, ultrams10226_cos={}, ultrams10226_fused={}, z_ul_raw={}, z_ul_cal={},
        dreams10226_bz={}, dreams10226_cos={}, dreams10226_fused={}, z_dr_raw={}, z_dr_cal={},
        mol_mode_group={},
    )
    try:
        comp = globals().get('COMP', None)
        if comp is not None and (Path(str(comp)) / 'test.parquet').is_file():
            test_pq = str(Path(str(comp)) / 'test.parquet')
        else:
            test_pq = str(sorted(
                [p for p in Path('/kaggle/input').rglob('test.parquet') if 'sample_submission' not in str(p)],
                key=lambda p: ('mass-spectra' not in str(p).lower(), len(str(p))),
            )[0])
        test_df = pd.read_parquet(test_pq)

        if ext6 is not None:
            _ACE_STATE['mol_mode_group'] = ext6.compute_query_mode_groups(test_df)
            _ACE_STATE['mol_mass'] = ext6.compute_query_mol_masses(test_df, apply_timstof_pos_efix=True)

        if not any((s10_ckpts, u10_ckpts, d10_ckpts)):
            print('[ace-B-v7] no 10226 checkpoints found', flush=True)
            return s10_audit

        S = globals().get('_C2_E160_STATE') or {}
        fc_cands = S.get('_fc_cands_by_mid') or {}
        if not fc_cands:
            sub_df = pd.read_csv(os.path.join(work, 'submission.csv'), dtype=str, keep_default_na=False)
            col = 'smiles' if 'smiles' in sub_df.columns else 'predicted_smiles'
            fc_cands = {
                str(r.molecule_id): [s.strip() for s in str(getattr(r, col)).replace(' ', ';').split(';') if s.strip()][:25]
                for r in sub_df.itertuples(index=False)
            }
        else:
            fc_cands = {str(m): list(cs[:25]) for m, cs in fc_cands.items() if cs}

        if not is_rerun and len(fc_cands) > 12:
            fc_cands = {m: fc_cands[m] for m in list(fc_cands.keys())[:12]}

        dev_str = 'cuda:0' if __import__('torch').cuda.is_available() else 'cpu'
        fp10226_cache = _ACE_STATE.get('fp10226_cache')

        if s10_ckpts:
            t_s = time.time()
            s2_off = float(s10_cfg.get('logit_offset', 1.00))
            res10 = ext6.run_spec2fp_10226(
                test_df=test_df, cands_by_mid=fc_cands, model_dir=ACE_CFG['model_dir'],
                ckpt_paths=s10_ckpts, device=dev_str, logit_offset=s2_off,
                w_bz=float(s10_cfg.get('w_bz', 0.65)), w_cos=float(s10_cfg.get('w_cos', 0.35)),
                high_mass_da=float(s10_cfg.get('high_mass_da', 550.0)),
                apply_timstof_pos_efix=bool(s10_cfg.get('apply_timstof_pos_efix', True)),
                mask_domain_shortcuts=bool(s10_cfg.get('mask_domain_shortcuts', True)),
                fp10226_cache=fp10226_cache,
            )
            _ACE_STATE['s2fp10226_bz'] = res10['bz']
            _ACE_STATE['s2fp10226_cos'] = res10['cos']
            _ACE_STATE['s2fp10226_fused'] = res10['fused']
            _ACE_STATE['z_s2_cal'] = res10.get('z_cal') or {}
            _ACE_STATE['z_s2_raw'] = {m: (v - s2_off) for m, v in (res10.get('z_cal') or {}).items()}
            if res10.get('mol_mass'):
                _ACE_STATE['mol_mass'].update(res10['mol_mass'])
            if res10.get('fp10226_cache') is not None:
                fp10226_cache = res10['fp10226_cache']
                _ACE_STATE['fp10226_cache'] = fp10226_cache
                s2u = fp10226_cache['smi_to_u']
                ha_arr = fp10226_cache['heavy_atoms']
                _ACE_STATE['mol_heavy_atoms'] = {
                    mid: int(max((ha_arr[s2u[s]] for s in cs if s in s2u), default=0))
                    for mid, cs in fc_cands.items()
                }
            s10_audit.update(res10['meta'])
            s10_audit['wall_s'] = round(time.time() - t_s, 2)
            gc.collect()

        if u10_ckpts:
            t_u = time.time()
            ul_off = float(u10_cfg.get('logit_offset', 1.00))
            res_u10 = ext6.run_ultrams_10226(
                test_df=test_df, cands_by_mid=fc_cands, model_dir=ACE_CFG['model_dir'],
                ckpt_paths=u10_ckpts, device=dev_str, logit_offset=ul_off,
                w_bz=float(u10_cfg.get('w_bz', 0.50)), w_cos=float(u10_cfg.get('w_cos', 0.50)),
                high_mass_da=float(u10_cfg.get('high_mass_da', 550.0)),
                apply_timstof_pos_efix=bool(u10_cfg.get('apply_timstof_pos_efix', True)),
                mask_domain_shortcuts=bool(u10_cfg.get('mask_domain_shortcuts', True)),
                fp10226_cache=fp10226_cache,
            )
            _ACE_STATE['ultrams10226_bz'] = res_u10['bz']
            _ACE_STATE['ultrams10226_cos'] = res_u10['cos']
            _ACE_STATE['ultrams10226_fused'] = res_u10['fused']
            _ACE_STATE['z_ul_cal'] = res_u10.get('z_cal') or {}
            _ACE_STATE['z_ul_raw'] = {m: (v - ul_off) for m, v in (res_u10.get('z_cal') or {}).items()}
            if res_u10.get('fp10226_cache') is not None:
                fp10226_cache = res_u10['fp10226_cache']
                _ACE_STATE['fp10226_cache'] = fp10226_cache
            u10_audit.update(res_u10['meta'])
            u10_audit['wall_s'] = round(time.time() - t_u, 2)
            gc.collect()

        if d10_ckpts:
            t_d = time.time()
            dr_off = float(d10_cfg.get('logit_offset', 1.00))
            res_d10 = ext7.run_dreams_10226(
                test_df=test_df, cands_by_mid=fc_cands, model_dir=ACE_CFG['model_dir'],
                ckpt_paths=d10_ckpts, device=dev_str, logit_offset=dr_off,
                w_bz=float(d10_cfg.get('w_bz', 0.65)), w_cos=float(d10_cfg.get('w_cos', 0.35)),
                high_mass_da=float(d10_cfg.get('high_mass_da', 550.0)),
                apply_timstof_pos_efix=bool(d10_cfg.get('apply_timstof_pos_efix', True)),
                mask_domain_shortcuts=bool(d10_cfg.get('mask_domain_shortcuts', True)),
                fp10226_cache=fp10226_cache,
            )
            _ACE_STATE['dreams10226_bz'] = res_d10['bz']
            _ACE_STATE['dreams10226_cos'] = res_d10['cos']
            _ACE_STATE['dreams10226_fused'] = res_d10['fused']
            _ACE_STATE['z_dr_cal'] = res_d10.get('z_cal') or {}
            _ACE_STATE['z_dr_raw'] = res_d10.get('z_raw') or {}
            if res_d10.get('fp10226_cache') is not None:
                fp10226_cache = res_d10['fp10226_cache']
                _ACE_STATE['fp10226_cache'] = fp10226_cache
            d10_audit.update(res_d10['meta'])
            d10_audit['wall_s'] = round(time.time() - t_d, 2)
            gc.collect()
    except Exception as exc:
        traceback.print_exc()
        d10_audit['status'] = f'error: {repr(exc)[:200]}'
        if not is_rerun:
            raise
    finally:
        _ACE_STATE['s2fp10226_audit'] = s10_audit
        _ACE_STATE['ultrams10226_audit'] = u10_audit
        _ACE_STATE['dreams10226_audit'] = d10_audit
        Path(work, 'ace_spec2fp_10226_audit.json').write_text(json.dumps(s10_audit, indent=2), encoding='utf-8')
        Path(work, 'ace_ultrams_10226_audit.json').write_text(json.dumps(u10_audit, indent=2), encoding='utf-8')
        Path(work, 'ace_dreams_10226_audit.json').write_text(json.dumps(d10_audit, indent=2), encoding='utf-8')
        print('[ace-B-v7] S2=', json.dumps(s10_audit), '| UL=', json.dumps(u10_audit), '| DR=', json.dumps(d10_audit), flush=True)
    return d10_audit


_ace_run_upgrade_b()
"""
    return _v5._compress_code_cell(src, "Upgrade B (v7): 3-Family 10,226-Bit Neural FP (S2 v2 + UL v2 + 5f DreaMS-10226)")


# ==============================================================================
# Upgrade C1 (v7): Mode-Aware Clean Fusion (+DreaMS-10226 3-Fam 0.40/0.15/0.45)
# ==============================================================================
def _build_upgrade_c1_cell_v7() -> dict[str, Any]:
    src = """# ===== Upgrade C1 (v7): Mode-Aware Clean Fusion (+5f DreaMS-10226, unit_var=False, KEEP1, BEFORE STRAT) =====
def _ace_run_upgrade_c1(work=None):
    import json, math, os, re, shutil, sys, time, traceback
    from pathlib import Path
    import pandas as pd

    t0 = time.time()
    work = str(work or globals().get('ROOT', '/kaggle/working'))
    cfg = ACE_CFG.get('fusion', {})
    audit = {
        'stage': 'upgrade_c1_v7_mode_aware_3fam_fusion', 'status': 'init',
        'mode_specific': bool(cfg.get('mode_specific', True)),
        'n_mode_pos_only': 0, 'n_mode_neg_only': 0, 'n_mode_dual_mode': 0,
        'n_pos_ice_gl': 0, 'n_blind_with_both': 0,
        'n_with_fiora': 0, 'n_with_isomercross': 0, 'n_with_s2fp': 0, 'n_with_ultrams': 0, 'n_with_dreams': 0,
        'n_changed_vs_e160': 0, 'n_r1_changed': 0,
    }
    if not cfg.get('enabled', True):
        audit['status'] = 'disabled'
        print('[ace-C1-v7]', json.dumps(audit), flush=True)
        return audit

    is_rerun = bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))
    ext = globals().get('ace_v6_ext')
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
    mol_mass_map = _ACE_STATE.get('mol_mass') or {}
    mol_ha_map = _ACE_STATE.get('mol_heavy_atoms') or {}
    mol_mode_map = dict(_ACE_STATE.get('mol_mode_group') or {})
    high_mass_da = float(cfg.get('high_mass_da', 550.0))

    if not any((glpn_out, icepn_out, fiora_out, s10_out, u10_out, d10_out, icx_out)):
        audit['status'] = 'skipped_no_new_signals'
        print('[ace-C1-v7]', json.dumps(audit), flush=True)
        return audit

    S = globals().get('_C2_E160_STATE') or {}
    fc_cands = S.get('_fc_cands_by_mid')
    fms_by_mid = S.get('_fms_by_mid')
    seps_by_mid = S.get('_seps_by_mid') or {}
    ice_cands = S.get('_ice_cands_by_mid') or {}
    gl_pkg = S.get('_gl_pkg')

    if not isinstance(fc_cands, dict) or not isinstance(fms_by_mid, dict):
        audit['status'] = 'skipped_missing_e160_state'
        print('[ace-C1-v7]', json.dumps(audit), flush=True)
        return audit

    try:
        if gl_pkg and gl_pkg not in sys.path:
            sys.path.insert(0, gl_pkg)
        import gl_fuse as _gl_fuse

        sub_path = Path(work) / 'submission.csv'
        sub_cur = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
        col = 'smiles' if 'smiles' in sub_cur.columns else 'predicted_smiles'
        e160_cov_mids = set(str(x) for x in (S.get('_e160_covered_mids') or ()))
        v10_out = S.get('_v10_out') or {}
        v9_out = S.get('_v9_out') or {}
        cp_out = S.get('_cp_out') or {}
        v11_out = S.get('_v11_out') or {}

        keep1 = bool(cfg.get('keep1', True))
        min_cov = int(cfg.get('min_covered', 2))
        unit_var = bool(cfg.get('unit_var_composite', False))
        assert not unit_var, 'Ace v7 strictly requires unit_var_composite=False!'
        mode_specific = bool(cfg.get('mode_specific', True))
        audit['unit_var_composite'] = unit_var
        audit['n_e160_covered_mids'] = len(e160_cov_mids)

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

        def _select_active(weight_map, dict_map, smis):
            sdicts, raw_lams = [], []
            for name, w in weight_map.items():
                wf = float(w)
                if wf <= 0.0:
                    continue
                d = dict_map.get(name)
                if _has_cov(d, smis):
                    sdicts.append(d)
                    raw_lams.append(wf)
            tot = sum(raw_lams)
            if tot <= 0.0 or not sdicts:
                return [], []
            return sdicts, [w / tot for w in raw_lams]

        mode_table = cfg.get('mode_weights') or {}
        new_preds = []
        for row in sub_cur.itertuples(index=False):
            mid = str(row.molecule_id)
            cur_str = str(getattr(row, col))
            cands = fc_cands.get(mid)
            if not cands or mid not in ice_cands or len(cands) < 2:
                new_preds.append(cur_str)
                continue
            sep = seps_by_mid.get(mid, ';')
            top25 = list(cands[:25])
            fms = list(fms_by_mid.get(mid, [''] * len(top25)))

            d_glpn = glpn_out.get(mid) or {}
            d_icepn = icepn_out.get(mid) or {}
            d_fiora = fiora_out.get(mid) or {}
            m_da = mol_mass_map.get(mid)
            ha_m = int(mol_ha_map.get(mid, 0))
            is_hm = bool(m_da is not None and float(m_da) > high_mass_da)
            d_s10 = (s10_bz_out.get(mid) or s10_out.get(mid) or {}) if is_hm else (s10_out.get(mid) or {})
            d_u10 = (u10_bz_out.get(mid) or u10_out.get(mid) or {}) if is_hm else (u10_out.get(mid) or {})
            d_d10 = (d10_bz_out.get(mid) or d10_out.get(mid) or {}) if is_hm else (d10_out.get(mid) or {})
            d_icx = icx_out.get(mid) or {}

            is_cov_e160 = mid in e160_cov_mids
            if is_cov_e160:
                audit['n_pos_ice_gl'] += 1
            else:
                audit['n_blind_with_both'] += 1

            pool_smis = top25[1:] if (keep1 and len(top25) > 2) else top25
            if _has_cov(d_fiora, pool_smis): audit['n_with_fiora'] += 1
            if _has_cov(d_icx, pool_smis): audit['n_with_isomercross'] += 1
            if _has_cov(d_s10, pool_smis): audit['n_with_s2fp'] += 1
            if _has_cov(d_u10, pool_smis): audit['n_with_ultrams'] += 1
            if _has_cov(d_d10, pool_smis): audit['n_with_dreams'] += 1

            mg = mol_mode_map.get(mid)
            if mg not in ('pos_only', 'neg_only', 'dual_mode'):
                mg = 'pos_only' if is_cov_e160 else 'neg_only'
            audit[f'n_mode_{mg}'] = audit.get(f'n_mode_{mg}', 0) + 1

            if ext is not None and mode_specific:
                wmap = ext.select_v6_c1_weights(mg, cfg_fusion=cfg, neutral_mass=m_da, max_heavy_atoms=ha_m, high_mass_da=high_mass_da)
            else:
                wmap = dict(mode_table.get(mg) or mode_table.get('pos_only') or {})
            if is_hm and 'dreams_10226' in wmap:
                wmap['dreams_10226'] = float(wmap['dreams_10226']) * 1.35
            if is_hm or ha_m > 64:
                audit['n_high_mass_routed'] = audit.get('n_high_mass_routed', 0) + 1

            dmap = {
                'gl_posneg': d_glpn, 'fiora_posneg': d_fiora, 'ice_posneg': d_icepn,
                'v10': v10_out.get(mid) or {}, 'v9': v9_out.get(mid) or {},
                'cp': cp_out.get(mid) or {}, 'v11': v11_out.get(mid) or {},
                's2fp_10226': d_s10, 'ultrams_10226': d_u10, 'dreams_10226': d_d10, 'isomercross': d_icx,
            }
            sdicts, lams = _select_active(wmap, dmap, pool_smis)
            if not sdicts:
                new_preds.append(cur_str)
                continue

            if keep1 and len(top25) > 2:
                rest = top25[1:]
                order = _gl_fuse.rerank_multi(
                    rest, None, [1.0 / (i + 2) for i in range(len(rest))], fms[1:],
                    sdicts, lams, top_n=len(rest), min_covered=min_cov,
                )
                reord = [top25[0]] + [rest[i] for i in order]
                assert reord[0] == top25[0]
            else:
                order = _gl_fuse.rerank_multi(
                    top25, None, [1.0 / (i + 1) for i in range(len(top25))], fms,
                    sdicts, lams, top_n=len(top25), min_covered=min_cov,
                )
                reord = [top25[i] for i in order]

            assert len(reord) == len(top25) and sorted(reord) == sorted(top25)
            new_str = sep.join(reord + cands[25:])
            if new_str != cur_str:
                audit['n_changed_vs_e160'] += 1
                if reord[0] != cur_str.split(sep)[0]:
                    audit['n_r1_changed'] += 1
            new_preds.append(new_str)

        out_df = sub_cur.copy()
        out_df[col] = new_preds
        assert len(out_df) == len(sub_cur) and (out_df['molecule_id'].values == sub_cur['molecule_id'].values).all()
        for a, b in zip(sub_cur[col], out_df[col]):
            assert sorted(s for s in re.split('[; ]', a) if s) == sorted(s for s in re.split('[; ]', b) if s)

        shutil.copyfile(sub_path, Path(work) / 'submission_pre_ace_fuse.csv')
        tmp = Path(work) / 'submission.ace_fuse_tmp.csv'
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
        print('[ace-C1-v7]', json.dumps(audit), flush=True)
    return audit


_ace_run_upgrade_c1()
"""
    return _v5._compress_code_cell(src, "Upgrade C1 (v7): Mode-Aware Clean 3-Fam Fusion (+5f DreaMS-10226, unit_var=False)")


# ==============================================================================
# Upgrade C2 (v7): Blind + Covered V10-Aware Unlock (+5f DreaMS-10226)
# ==============================================================================
def _build_upgrade_c2_cell_v7() -> dict[str, Any]:
    # Reuse v6's exact C2 cell source, adding dreams_10226 into score_dicts!
    v6_c2_cell = _v6._build_upgrade_c2_cell_v6()
    raw_src = "".join(v6_c2_cell["source"])
    m_b85 = re.search(r"b85decode\('([^']+)'\)", raw_src)
    assert m_b85 is not None
    c2_src = lzma.decompress(base64.b85decode(m_b85.group(1))).decode("utf-8")

    # Inject dreams_10226 into _ace_c2_select_covered_v6 score_dicts
    anc1 = "    u10_bz_all = ace_state.get('ultrams10226_bz') or {}"
    rep1 = (
        "    u10_bz_all = ace_state.get('ultrams10226_bz') or {}\n"
        "    d10_all = ace_state.get('dreams10226_fused') or {}\n"
        "    d10_bz_all = ace_state.get('dreams10226_bz') or {}"
    )
    anc2 = "        d_u10 = (u10_bz_all.get(mid) or u10_all.get(mid) or {}) if is_hm else (u10_all.get(mid) or {})"
    rep2 = (
        "        d_u10 = (u10_bz_all.get(mid) or u10_all.get(mid) or {}) if is_hm else (u10_all.get(mid) or {})\n"
        "        d_d10 = (d10_bz_all.get(mid) or d10_all.get(mid) or {}) if is_hm else (d10_all.get(mid) or {})"
    )
    anc3 = "            'ultrams_10226': d_u10,"
    rep3 = "            'ultrams_10226': d_u10,\n            'dreams_10226': d_d10,"
    assert anc1 in c2_src and anc2 in c2_src and anc3 in c2_src
    c2_src = c2_src.replace(anc1, rep1, 1).replace(anc2, rep2, 1).replace(anc3, rep3, 1)
    c2_src = c2_src.replace("[ace-C2-v6]", "[ace-C2-v7]")
    ast.parse(c2_src, filename="upgrade_c2_v7.py")
    return _v5._compress_code_cell(c2_src, "Upgrade C2 (v7): Blind + V10-Aware Covered Rank-1 Unlock (+5f DreaMS-10226)")


# ==============================================================================
# NEW Upgrade D3 (v7): MSNovelist-10226 v2 2-Tier Class-3 De Novo Rescue (POST-C2)
# ==============================================================================
def _build_upgrade_d3_cell_v7() -> dict[str, Any]:
    src = """# ===== Upgrade D3 (v7): MSNovelist-10226 v2 2-Tier Class-3 De Novo Rescue (AFTER C2) =====
def _ace_run_upgrade_d3(work=None):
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
        'stage': 'upgrade_d3_msnovelist_v2_class3', 'status': 'init',
        'rerun': is_rerun, 'session_h': round(el_h, 3),
        'n_triggered': 0, 'n_mols_with_novel': 0, 'n_novel_total': 0,
        'n_tier_a_mols': 0, 'n_tier_a_injected_total': 0,
        'n_tier_b_promoted': 0, 'tier_b_mids': [],
    }
    ext7 = globals().get('ace_v7_ext')
    ext6 = globals().get('ace_v6_ext')
    if ext7 is None:
        import importlib as _il_d3, sys as _sys_d3
        _mdir_d3 = str(ACE_CFG.get('model_dir', ''))
        if _mdir_d3 and os.path.isdir(_mdir_d3) and _mdir_d3 not in _sys_d3.path:
            _sys_d3.path.insert(0, _mdir_d3)
        import ace_v7_ext as _av7_d3
        ext7 = _il_d3.reload(_av7_d3)
        globals()['ace_v7_ext'] = ext7

    if not cfg.get('enabled', True) or ext7 is None or ext6 is None:
        audit['status'] = 'disabled'
        Path(work, 'ace_d3_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
        print('[ace-D3-v7]', json.dumps(audit), flush=True)
        return audit

    if is_rerun and el_h > float(cfg.get('start_max_h', 8.70)):
        audit['status'] = f'skipped_session_h_{el_h:.2f}'
        Path(work, 'ace_d3_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
        print('[ace-D3-v7]', json.dumps(audit), flush=True)
        return audit

    budget_s = float(cfg.get('budget_s_rerun', 240.0) if is_rerun else cfg.get('budget_s_commit', 60.0))
    deadline = min(t0 + budget_s, float(globals().get('NB_T0', t0)) + float(cfg.get('abort_h', 8.90)) * 3600.0)

    try:
        sub_path = Path(work) / 'submission.csv'
        sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
        col = 'smiles' if 'smiles' in sub.columns else 'predicted_smiles'
        ids = [str(m) for m in sub.molecule_id]
        cur_lists = {str(m): [s.strip() for s in str(x).split(';') if s.strip()] for m, x in zip(ids, sub[col])}

        # Load test.parquet
        comp = globals().get('COMP', None)
        if comp is not None and (Path(str(comp)) / 'test.parquet').is_file():
            test_pq = str(Path(str(comp)) / 'test.parquet')
        else:
            test_pq = str(sorted(
                [p for p in Path('/kaggle/input').rglob('test.parquet') if 'sample_submission' not in str(p)],
                key=lambda p: ('mass-spectra' not in str(p).lower(), len(str(p))),
            )[0])
        test_df = pd.read_parquet(test_pq)

        # Library hit & ExtLib Band-1 guards
        lib_map = {}
        ev_p = Path(work) / 'frozen_candidate_evidence.parquet'
        if ev_p.is_file():
            ev = pd.read_parquet(ev_p, columns=['molecule_id', 'library_max'])
            lib_map = {str(k): float(v) for k, v in ev.groupby('molecule_id')['library_max'].max().items()}
        lg = globals().get('LIB_MAX')
        if isinstance(lg, dict):
            for k, v in lg.items():
                lib_map[str(k)] = max(lib_map.get(str(k), 0.0), float(v))

        extlib_b1 = set(_ACE_STATE.get('extlib_mega_band1_mids') or ())
        pre_ext_p = Path(work) / 'submission_pre_apex_extlib.csv'
        pre_uniq_p = Path(work) / 'submission_pre_uniq.csv'
        if pre_ext_p.is_file() and pre_uniq_p.is_file():
            p1 = dict(pd.read_csv(pre_ext_p, dtype=str, keep_default_na=False).values)
            p2 = dict(pd.read_csv(pre_uniq_p, dtype=str, keep_default_na=False).values)
            for m, s1 in p1.items():
                s2 = p2.get(m, '')
                if s1 and s2 and s1.split(';')[0] != s2.split(';')[0]:
                    extlib_b1.add(str(m))

        lib_skip = float(cfg.get('lib_skip_thr', 0.85))
        obs_mass = _ACE_STATE.get('mol_mass') or ext6.compute_query_mol_masses(test_df, apply_timstof_pos_efix=True)
        z_s2_raw = _ACE_STATE.get('z_s2_raw') or {}
        z_ul_raw = _ACE_STATE.get('z_ul_raw') or {}
        z_dr_raw = _ACE_STATE.get('z_dr_raw') or {}
        z_s2_cal = _ACE_STATE.get('z_s2_cal') or {}
        z_ul_cal = _ACE_STATE.get('z_ul_cal') or {}
        z_dr_cal = _ACE_STATE.get('z_dr_cal') or {}

        # Trigger molecules: non-library-hit (lib_max < 0.85), not ExtLib Band-1, valid MS2 3-fam FP logits
        trigger_mids = []
        for m in ids:
            if m in extlib_b1:
                continue
            if is_rerun and lib_map.get(m, 0.0) >= lib_skip:
                continue
            if (m in z_s2_raw) or (m in z_dr_raw) or (m in z_ul_raw):
                trigger_mids.append(m)
        if not is_rerun and len(trigger_mids) > 12:
            trigger_mids = trigger_mids[:12]

        # Prioritize sparse/weak pools first in case budget cap is reached
        gl_state = _ACE_STATE.get('gl_posneg') or {}
        fi_state = _ACE_STATE.get('fiora_posneg') or {}
        def _prio(m):
            L = cur_lists.get(m) or []
            if not L:
                return (-1, -1.0)
            g0 = gl_state.get(m, {}).get(L[0])
            f0 = fi_state.get(m, {}).get(L[0])
            fwd = 0.5 * ((float(g0) if g0 is not None else 0.0) + (float(f0) if f0 is not None else 0.0))
            return (0 if len(L) < 10 else 1, fwd)
        trigger_mids.sort(key=_prio)
        audit['n_triggered'] = len(trigger_mids)

        if not trigger_mids:
            audit['status'] = 'no_triggered_mols'
            Path(work, 'ace_d3_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
            print('[ace-D3-v7]', json.dumps(audit), flush=True)
            return audit

        dev_str = 'cuda:0' if __import__('torch').cuda.is_available() else 'cpu'
        gen_max_s = max(15.0, min(0.55 * budget_s, deadline - time.time() - 35.0))
        novel_by_mid, gen_meta = ext7.run_msnovelist_v2_class3_generation(
            trigger_mids=trigger_mids,
            obs_mass_map=obs_mass,
            z_s2_raw=z_s2_raw,
            z_ul_raw=z_ul_raw,
            z_dr_raw=z_dr_raw,
            existing_smis_by_mid=cur_lists,
            model_dir=ACE_CFG['model_dir'],
            device=dev_str,
            beam_size=int(cfg.get('beam_size', 48)),
            batch_size=8,
            max_novel_per_mol=int(cfg.get('max_novel_per_mol', 12)),
            max_seconds=gen_max_s,
        )
        audit['gen_meta'] = gen_meta
        audit['n_mols_with_novel'] = len(novel_by_mid)
        audit['n_novel_total'] = int(gen_meta.get('n_novel_total', 0))
        gc.collect()

        if not novel_by_mid:
            audit['status'] = 'no_novel_generated'
            Path(work, 'ace_d3_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
            print('[ace-D3-v7]', json.dumps(audit), flush=True)
            return audit

        # Live forward + 3-Fam FP rescoring on NOVEL candidates ONLY (fast!)
        novel_cands_map = {m: [e['smiles'] for e in es] for m, es in novel_by_mid.items()}
        fi_novel = {}
        gl_novel = {}

        rem_fi = deadline - time.time() - 25.0
        if rem_fi > 8.0:
            try:
                fi_res = ace_infer.run_fiora_posneg(
                    test_df=test_df, cands_by_mid=novel_cands_map, model_dir=ACE_CFG['model_dir'],
                    device=dev_str, bs_max=64, budget_s=min(60.0, rem_fi),
                    sim_mode='hybrid', avg_mode='score', apply_timstof_pos_efix=True,
                    use_multi_gpu=True, workdir=os.path.join(work, 'ace_d3_fiora_tmp'), chunk_mols=40,
                )
                fi_novel = fi_res.get('scores') or {}
                audit['fi_novel_meta'] = fi_res.get('meta')
            except Exception as _ef:
                audit['fi_novel_err'] = repr(_ef)[:160]

        rem_gl = deadline - time.time() - 10.0
        if rem_gl > 10.0:
            try:
                S = globals().get('_C2_E160_STATE') or {}
                gl_novel, gl_meta = ace_infer.run_glacier_posneg(
                    test_df=test_df, cands_by_mid=novel_cands_map, model_dir=ACE_CFG['model_dir'],
                    gl_pkg=S.get('_gl_pkg'), workdir=os.path.join(work, 'ace_d3_glacier_tmp'),
                    device='cuda', budget_s=min(90.0, rem_gl), bs_max=32,
                    apply_timstof_pos_efix=True, use_multi_gpu=True, grace_s=30.0,
                )
                audit['gl_novel_meta'] = gl_meta
            except Exception as _eg:
                audit['gl_novel_err'] = repr(_eg)[:160]

        # Merge ALL novel + active existing SMILES into fp10226_cache ONCE before per-mol loop (fast!)
        _all_d3_map = {m: list(dict.fromkeys((cur_lists.get(m) or [])[:25] + [e['smiles'] for e in es])) for m, es in novel_by_mid.items()}
        fp_all_cache, _ = ext6._ensure_fp10226_cache(
            cands_by_mid=_all_d3_map, valid_mids=list(_all_d3_map.keys()),
            fp10226_cache=_ACE_STATE.get('fp10226_cache'), model_dir=ACE_CFG['model_dir'],
        )
        _ACE_STATE['fp10226_cache'] = fp_all_cache
        u_map = fp_all_cache['smi_to_u']
        pk = fp_all_cache['fp_packed']

        tb_cfg = {
            'r1_glacier_max': float(cfg.get('r1_glacier_max', 0.40)),
            'r1_fiora_max': float(cfg.get('r1_fiora_max', 0.40)),
            'dn_glacier_min': float(cfg.get('dn_glacier_min', 0.40)),
            'dn_fiora_min': float(cfg.get('dn_fiora_min', 0.40)),
            'delta_fwd_min': float(cfg.get('delta_fwd_min', 0.20)),
            'delta_fp_min': float(cfg.get('delta_fp_min', 1.50)),
            'lib_guard': float(cfg.get('tier_b_lib_guard', 0.75)),
            'require_exact_formula': bool(cfg.get('require_exact_formula', True)),
        }
        if not cfg.get('tier_b_enabled', True):
            tb_cfg['delta_fp_min'] = 1e9  # effectively disable Tier B
        lock_k_weak = int(cfg.get('tier_a_lock_k_weak', 5))
        lock_k_strong = int(cfg.get('tier_a_lock_k_strong', 10))

        def _fval_d3(d, s):
            v = d.get(s)
            if v is None:
                return math.nan
            fv = float(v)
            return fv if math.isfinite(fv) else math.nan

        def _ace_d3_safe_two_tier(cur_list, novel_entries, gl_scores, fi_scores, fp_scores, lib_max_v, is_eb1, tier_a_k):
            # Order-preserving Class-3 2-Tier injection:
            # NEVER re-sorts existing DB candidates! Locks Ranks 1..10 when DB R1 is strong (0.00000 OOF-464 downside)
            # and Ranks 1..5 when DB R1 is weak (gl<=0.40 & fi<=0.40). Ultra-strict Tier B for Rank-1 Class-3 rescue.
            L = list(cur_list)
            if not novel_entries or is_eb1 or float(lib_max_v) >= 0.85:
                return L, {'tier_a_injected': 0, 'tier_b_promoted': False}
            all_s = list(dict.fromkeys(L[:25] + [str(e['smiles']) for e in novel_entries]))
            z_gl = ext6._zscore_dict_group(all_s, gl_scores)
            z_fi = ext6._zscore_dict_group(all_s, fi_scores)
            z_fp = ext6._zscore_dict_group(all_s, fp_scores)
            def _comb(s):
                pts = []
                for w, z in ((0.40, z_gl), (0.35, z_fi), (0.25, z_fp)):
                    v = z.get(s, math.nan)
                    if math.isfinite(v):
                        pts.append((w, v))
                return (sum(w * v for w, v in pts) / sum(w for w, _ in pts)) if pts else -1e9
            scored_nov = sorted(
                novel_entries,
                key=lambda e: (_comb(str(e['smiles'])), 1 if e.get('exact_formula') else 0, float(e.get('dec_logp', -1e9))),
                reverse=True,
            )[:max(1, int(tier_a_k))]
            ex_set = set(L)
            nov_smis = [str(e['smiles']) for e in scored_nov if str(e['smiles']) not in ex_set]
            if not nov_smis:
                return L, {'tier_a_injected': 0, 'tier_b_promoted': False}
            if not L:
                return nov_smis[:25], {'tier_a_injected': len(nov_smis[:25]), 'tier_b_promoted': True, 'promoted_smi': nov_smis[0]}
            lead = L[0]
            r1_gl = _fval_d3(gl_scores, lead)
            r1_fi = _fval_d3(fi_scores, lead)
            r1_fp = z_fp.get(lead, math.nan)
            r1_is_weak = bool(math.isfinite(r1_gl) and math.isfinite(r1_fi) and r1_gl <= tb_cfg['r1_glacier_max'] and r1_fi <= tb_cfg['r1_fiora_max'])
            promoted_smi = None
            if float(lib_max_v) < tb_cfg['lib_guard'] and r1_is_weak:
                for e in scored_nov:
                    s = str(e['smiles'])
                    if s not in nov_smis:
                        continue
                    if tb_cfg['require_exact_formula'] and not bool(e.get('exact_formula', False)):
                        continue
                    dn_gl = _fval_d3(gl_scores, s)
                    dn_fi = _fval_d3(fi_scores, s)
                    dn_fp = z_fp.get(s, math.nan)
                    if not (math.isfinite(dn_gl) and math.isfinite(dn_fi) and math.isfinite(dn_fp) and math.isfinite(r1_fp)):
                        continue
                    dfwd = 0.5 * (dn_gl + dn_fi) - 0.5 * (r1_gl + r1_fi)
                    dfp = dn_fp - r1_fp
                    if dn_gl >= tb_cfg['dn_glacier_min'] and dn_fi >= tb_cfg['dn_fiora_min'] and dfwd >= tb_cfg['delta_fwd_min'] and dfp >= tb_cfg['delta_fp_min']:
                        promoted_smi = s
                        break
            if promoted_smi is not None:
                rest_nov = [s for s in nov_smis if s != promoted_smi]
                new_L = list(dict.fromkeys([promoted_smi] + L[:lock_k_weak] + rest_nov + L[lock_k_weak:]))[:25]
                n_in = sum(1 for s in new_L if s in set(nov_smis))
                return new_L, {'tier_a_injected': int(n_in), 'tier_b_promoted': True, 'promoted_smi': promoted_smi}
            lk = lock_k_weak if r1_is_weak else lock_k_strong
            new_L = list(dict.fromkeys(L[:lk] + nov_smis + L[lk:]))[:25]
            assert new_L[:min(lk, len(L))] == L[:min(lk, len(L))]
            n_in = sum(1 for s in new_L if s in set(nov_smis))
            return new_L, {'tier_a_injected': int(n_in), 'tier_b_promoted': False, 'lock_k': lk}

        new_smiles_col = []
        for m, orig_s in zip(ids, sub[col]):
            L0 = cur_lists.get(m) or []
            nov_es = novel_by_mid.get(m)
            if not nov_es or not cfg.get('tier_a_enabled', True):
                new_smiles_col.append(orig_s)
                continue

            # Merge existing + novel GLACIER / FIORA / 3-Fam FP scores
            gl_m = dict(gl_state.get(m) or {})
            gl_m.update(gl_novel.get(m) or {})
            fi_m = dict(fi_state.get(m) or {})
            fi_m.update(fi_novel.get(m) or {})

            nov_smis = [e['smiles'] for e in nov_es]
            all_smis = list(dict.fromkeys(L0[:25] + nov_smis))
            fp_m = {}
            fam_z = []
            for fw, zmap, wbz, wcs in (
                (0.40, z_s2_cal, 0.65, 0.35),
                (0.15, z_ul_cal, 0.50, 0.50),
                (0.45, z_dr_cal, 0.65, 0.35),
            ):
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
                zbz = ext6._zscore_dict_group(all_smis, raw_bz)
                zcs = ext6._zscore_dict_group(all_smis, raw_cs)
                f_d = {s: wbz * zbz.get(s, 0.0) + wcs * zcs.get(s, 0.0) for s in all_smis if s in raw_bz}
                fam_z.append((fw, ext6._zscore_dict_group(all_smis, f_d)))
            if fam_z:
                for s in all_smis:
                    vals = [(w, d.get(s, math.nan)) for w, d in fam_z if math.isfinite(d.get(s, math.nan))]
                    if vals:
                        fp_m[s] = sum(w * v for w, v in vals) / sum(w for w, _ in vals)

            new_L, info = _ace_d3_safe_two_tier(
                cur_list=L0,
                novel_entries=nov_es,
                gl_scores=gl_m,
                fi_scores=fi_m,
                fp_scores=fp_m,
                lib_max_v=lib_map.get(m, 0.0) if is_rerun else 0.0,
                is_eb1=(m in extlib_b1),
                tier_a_k=int(cfg.get('top_k_inject', 6)),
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
        print('[ace-D3-v7]', json.dumps(audit), flush=True)
    return audit


_ace_run_upgrade_d3()
"""
    return _v5._compress_code_cell(src, "Upgrade D3 (v7): MSNovelist-10226 v2 2-Tier Class-3 De Novo Rescue (Post-C2)")


# ==============================================================================
# Full Ace v7 Notebook Assembler
# ==============================================================================
def build_notebook_v7(
    base_nb_path: Path,
    base_meta_path: Path,
    cfg: dict[str, Any],
    out_dir: Path,
    kernel_slug: str,
    title: str,
    is_private: bool = True,
) -> tuple[Path, Path]:
    nb = json.loads(base_nb_path.read_text(encoding="utf-8"))
    cells = nb["cells"]
    assert len(cells) == 43, f"Expected 43 cells in sanpier-0531 base, got {len(cells)}"

    assert "analog_cands.json" in "".join(cells[33]["source"]), "Cell 33 anchor mismatch"
    assert "b85decode(" in "".join(cells[34]["source"]), "Cell 34 (VT0) anchor mismatch"
    assert "_E160_CELL35_Z" in "".join(cells[37]["source"]), "Cell 37 anchor mismatch"
    assert "STRAT_ON" in "".join(cells[39]["source"]), "Cell 39 anchor mismatch"
    assert "_C2_E160_STATE" in "".join(cells[41]["source"]), "Cell 41 anchor mismatch"
    assert "000-v66ag-proof.json" in "".join(cells[42]["source"]), "Cell 42 anchor mismatch"

    rt_cfg = cfg.get("runtime_surgery") or {}
    patch_v4g_fpi = bool(rt_cfg.get("patch_v4g_pubchem_fpi", True))
    patch_vt0_10226 = bool(rt_cfg.get("patch_vt0_10226_logits", False))
    patch_vt0_skip = bool(rt_cfg.get("patch_vt0_skip_restpos", True))
    skip_e160_ig = bool(rt_cfg.get("skip_e160_redundant_ice_gl", True))

    cell7_out = _patch_v4g_cell34_in_cell7_v7(cells[7]) if patch_v4g_fpi else copy.deepcopy(cells[7])
    cell33_out = copy.deepcopy(cells[33])
    cell34_out = _v6._patch_vt0_cell(cells[34], enable_10226_blend=patch_vt0_10226, enable_skip_restpos=patch_vt0_skip)
    cell37_patched = _v5._patch_e160_cell(cells[37], skip_redundant_ice_gl=skip_e160_ig)
    cell39_patched = _v5._patch_strat_cell(cells[39])

    sw = cfg.get("swap") or {}
    c2_desc = (
        f"C2 uncovered-only sanpier_verbatim (cap_covered=0, lib_guard={sw.get('lib_guard')})"
        if not sw.get("enable_covered_swap", False) or int(sw.get("cap_covered", 0)) == 0
        else f"C2 K={sw.get('covered_min_agree')}/5 cap={sw.get('cap_covered')}"
    )
    pc_desc = (
        "Decoupled 4-way ranking (`S2+UL+DR+FPN`) + exact unmodified `z_fpn` gate parity"
        if patch_v4g_fpi
        else "OFF (`100%` untouched `sanpier-0531` `v4g` Cell 34 PubChem 105.9M — exact `v3a`/`0.531` parity)"
    )
    cell_ace_md = _v5._make_cell(
        "markdown",
        f"## Team Ace v7 (`{cfg.get('version_tag', 'ace_v7')}`)\n\n"
        "- **Model v6**: `5f FIORA v2`, `5f Spec2FP v2`, FINAL `3f UltraMS v2`, `5f DreaMS-10226`, `MSNovelist-10226 v2`, `5f GL/ICE/ICX`, `ExtLib-Mega-Clean`.\n"
        f"- **PubChem Cut #2**: {pc_desc}.\n"
        "- **VT0 Cut #3**: Hoisted `ONLY_MIDS` (`notrestpos`), original `FPNet` logits preserved.\n"
        f"- **Mode-Aware C1 + C2 + Safe D3**: 3-fam FP (`0.40/0.15/0.45`), `{c2_desc}`, order-preserving `MSNovelist-10226 v2` 2-Tier Class-3 rescue.\n",
    )
    cell_ace_boot = _build_ace_v7_bootstrap_cell(cfg)
    cell_up_m = _v6._build_upgrade_m_cell_v6()
    cell_up_g = _v5._build_upgrade_g_cell()
    cell_up_f = _v5._build_upgrade_f_cell()
    cell_up_a = _v5._build_upgrade_a_cell()
    cell_up_d = _v5._build_upgrade_d_cell()
    cell_up_b = _build_upgrade_b_cell_v7()
    cell_up_c1 = _build_upgrade_c1_cell_v7()
    cell_up_c2 = _build_upgrade_c2_cell_v7()
    cell_up_d3 = _build_upgrade_d3_cell_v7()

    new_cells = (
        cells[:7]
        + [cell_ace_boot, cell7_out]
        + cells[8:33]
        + [cell33_out, cell34_out]
        + cells[35:37]
        + [cell_ace_md]
        + [cell37_patched]
        + [cell_up_m, cell_up_g, cell_up_f, cell_up_a, cell_up_d, cell_up_b, cell_up_c1]
        + [cells[38], cell39_patched]
        + [cell_up_c2, cell_up_d3]
        + [cells[42]]
    )

    out_nb = copy.deepcopy(nb)
    out_nb["cells"] = new_cells

    for idx, c in enumerate(out_nb["cells"]):
        if c.get("cell_type") == "code":
            ast.parse("".join(c.get("source", [])), filename=f"v7_cell_{idx:02d}.py")

    out_dir.mkdir(parents=True, exist_ok=True)
    nb_fname = f"{kernel_slug.split('/')[-1]}.ipynb"
    out_nb_path = out_dir / nb_fname
    out_nb_path.write_text(json.dumps(out_nb, separators=(",", ":")), encoding="utf-8")
    nb_bytes = out_nb_path.stat().st_size
    assert nb_bytes < 1_048_576, f"Notebook {out_nb_path} exceeds Kaggle 1 MiB limit: {nb_bytes:,} bytes!"

    base_meta = json.loads(base_meta_path.read_text(encoding="utf-8"))
    ds_sources = list(base_meta.get("dataset_sources") or [])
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--kernel-slug", type=str, default=None)
    ap.add_argument("--title", type=str, default=None)
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()

    if args.all or args.config is None:
        targets = [
            (
                SCRIPT_DIR / "v7_config.json",
                SCRIPT_DIR / "build" / "casmi26-ace-v7",
                "nischaydnk/casmi26-ace-v7",
                "casmi26-ace-v7",
            ),
            (
                SCRIPT_DIR / "v7_sniper_config.json",
                SCRIPT_DIR / "build" / "casmi26-ace-v7-sniper",
                "nischaydnk/casmi26-ace-v7-sniper",
                "casmi26-ace-v7-sniper",
            ),
        ]
    else:
        assert args.out_dir is not None and args.kernel_slug is not None
        targets = [(args.config, args.out_dir, args.kernel_slug, args.title or args.kernel_slug.split("/")[-1])]

    for cfg_p, out_d, slug, title in targets:
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        nb_p, meta_p = build_notebook_v7(
            base_nb_path=DEFAULT_BASE_NB,
            base_meta_path=DEFAULT_BASE_META,
            cfg=cfg,
            out_dir=out_d,
            kernel_slug=slug,
            title=title,
            is_private=True,
        )
        nb_obj = json.loads(nb_p.read_text(encoding="utf-8"))
        meta_obj = json.loads(meta_p.read_text(encoding="utf-8"))
        print(
            f"[build-v7] SUCCESS: {nb_p} ({len(nb_obj['cells'])} cells, {nb_p.stat().st_size:,} B = {nb_p.stat().st_size / 1e3:.1f} KB < 1048.6 KB)\n"
            f"[build-v7] Metadata: {meta_p} | id={meta_obj['id']} | title={meta_obj['title']} | models={meta_obj['model_sources']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
