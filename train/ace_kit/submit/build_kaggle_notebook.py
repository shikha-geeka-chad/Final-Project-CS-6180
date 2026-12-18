#!/usr/bin/env python3
"""Build a self-contained Team Ace Kaggle GPU notebook from the verified sanpier-0531 base.

Injects three clean, modular, CV-tunable upgrades onto sanpier-0531 (LB 0.531):
  - Cell 37 (e160): 1-line surgical addition to `_C2_E160_STATE` export so pre-Step-6
    `_fc_cands_by_mid`, `_fms_by_mid`, `_seps_by_mid`, `_gl_pkg`, `_ice_pkg` are exposed
    with ZERO change to e160's execution.
  - Upgrade A (Cell 39): All-Polarity GLACIER-PosNeg (1..5-fold ensemble across all 10
    CASMI26 adducts, -0.00054858 Da fix, 2xT4 subprocess sharding).
  - Upgrade B (Cell 40): Spec2FP-Pro Multi-Spectrum Transformer (1..5-fold ensemble,
    exact Bernoulli LL + contrastive cosine on top-25 candidates, <15s on T4).
  - Upgrade C1 (Cell 41): Upgraded All-Polarity Same-Formula Isomer Fusion (Ranks 2-25,
    KEEP1, strict sum_lam=1.00) placed BEFORE STRAT so weak/restpos protection is preserved.
  - Cells 42-43: Unchanged sanpier-0531 `_weak_group` + `STRAT`.
  - Upgrade C2 (Cell 44): Upgraded Neural + Forward-Physics Rank-1 Swap placed AFTER STRAT
    with full backward compatibility, multiset assertions, and strict safety guards.
  - Cell 45: Unchanged sanpier-0531 final submission format & proof verification.

Also writes `kernel-metadata.json` ready for `kaggle kernels push -p <out-dir> --accelerator NvidiaTeslaT4`.
Does NOT push or submit anything automatically!
"""

from __future__ import annotations

import argparse
import ast
import base64
import copy
import hashlib
import json
import lzma
import os
import re
import zlib
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_BASE_NB = Path("/workspace/casmi26/team/sanpier-0531/casmi26-lb-0-531-neural-rank-1-swap.ipynb")
DEFAULT_BASE_META = Path("/workspace/casmi26/team/sanpier-0531/kernel-metadata.json")
DEFAULT_CFG_PATH = SCRIPT_DIR / "default_config.json"
DEFAULT_ACE_INFER = SCRIPT_DIR / "ace_infer.py"
DEFAULT_ACE_V5_EXT = SCRIPT_DIR / "ace_v5_ext.py"


def _make_cell(cell_type: str, source: str) -> dict[str, Any]:
    lines = source.splitlines(keepends=True)
    cell: dict[str, Any] = {
        "cell_type": cell_type,
        "metadata": {},
        "source": lines,
    }
    if cell_type == "code":
        cell["execution_count"] = None
        cell["outputs"] = []
    return cell


def _compress_code_cell(src: str, header: str) -> dict[str, Any]:
    """Losslessly LZMA+base85-compress a code cell so the final notebook stays strictly <1 MiB on Kaggle."""
    ast.parse(src)
    b85 = base64.b85encode(lzma.compress(src.encode("utf-8"), preset=9)).decode("ascii")
    wrapper = (
        f"# {header}\n"
        f"exec(__import__('lzma').decompress(__import__('base64').b85decode({b85!r})).decode('utf-8'), globals())\n"
    )
    ast.parse(wrapper)
    return _make_cell("code", wrapper)


def _minify_python_for_embed(src: str) -> str:
    """Strip comments, blank lines, and non-essential docstrings when embedding ace_infer.py in notebook."""
    tree = ast.parse(src)

    def _strip_docstrings(node: ast.AST) -> None:
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            body = getattr(node, "body", None)
            if body and isinstance(body[0], ast.Expr):
                val = body[0].value
                if isinstance(val, ast.Constant) and isinstance(val.value, str):
                    if len(body) > 1:
                        del body[0]
                    else:
                        body[0] = ast.Pass()
        for child in ast.iter_child_nodes(node):
            _strip_docstrings(child)

    _strip_docstrings(tree)
    ast.fix_missing_locations(tree)
    minified = ast.unparse(tree)
    ast.parse(minified)
    return minified


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _is_upstream_rescue_enabled(cfg: dict[str, Any]) -> bool:
    ur = cfg.get("upstream_rescue")
    if isinstance(ur, dict) and "enabled" in ur:
        return bool(ur["enabled"])
    return bool(cfg.get("enable_upstream_rescue", False))


def _patch_analog_cell(cell: dict[str, Any]) -> dict[str, Any]:
    """1-line surgical patch in Cell 33: expand analog_cands.json smiles head(5) -> head(50).

    Gracefully no-ops if the target pattern is not present.
    """
    src = "".join(cell.get("source", []))
    old_pair = "zip(top.ik14.head(5), top.smiles.head(5))"
    new_pair = "zip(top.ik14.head(50), top.smiles.head(50))"
    if old_pair in src:
        src_new = src.replace(old_pair, new_pair, 1)
    elif "top.smiles.head(5)" in src:
        src_new = src.replace("top.smiles.head(5)", "top.smiles.head(50)", 1)
    else:
        return copy.deepcopy(cell)
    ast.parse(src_new)
    patched = copy.deepcopy(cell)
    patched["source"] = src_new.splitlines(keepends=True)
    return patched


def _patch_strat_cell(cell: dict[str, Any]) -> dict[str, Any]:
    """Guard STRAT (Cell 39) so ExtLib-Mega-Clean Band-1 Rank-1 overrides survive on weak molecules."""
    src = "".join(cell.get("source", []))
    old_pick = "    pick = set(m for m in ids if (m in weak) == (STRAT_GROUP == 'weak'))"
    new_pick = (
        "    _ace_b1 = set(str(x) for x in ((globals().get('_ACE_STATE') or {}).get('extlib_mega_band1_mids') or ()))\n"
        "    pick = set(m for m in ids if ((m in weak) == (STRAT_GROUP == 'weak')) and not (STRAT_GROUP == 'weak' and m in _ace_b1))"
    )
    if old_pick not in src:
        raise RuntimeError("Expected STRAT pick line not found in Cell 39!")
    src_new = src.replace(old_pick, new_pick, 1)
    ast.parse(src_new)
    patched = copy.deepcopy(cell)
    patched["source"] = src_new.splitlines(keepends=True)
    return patched


def _patch_e160_cell(cell: dict[str, Any], skip_redundant_ice_gl: bool = False) -> dict[str, Any]:
    """Surgically extend Cell 37's _C2_E160_STATE export tuple and optionally apply Cut #1.

    Cut #1 (Red-Team Audit Fix #5, -30-45 min, 0 LB loss):
      Skips e160's redundant 2nd [M+H]+-only ICEBERG + GLACIER subprocess pass (v4g Cell 41 already
      ran it and our 5-fold all-polarity GLACIER-PosNeg + ICEBERG-PosNeg + FIORA-PosNeg immediately
      supersede it), while still exporting `_e160_covered_mids` so C2 covered-vs-blind classification
      remains 100% faithful to sanpier-0531.
    """
    src = "".join(cell.get("source", []))
    m = re.search(r"_E160_CELL35_Z\s*=\s*'([A-Za-z0-9+/=]+)'", src)
    if not m:
        raise RuntimeError("Could not find _E160_CELL35_Z compressed payload in Cell 37!")
    b64_orig = m.group(1)
    dec = zlib.decompress(base64.b64decode(b64_orig)).decode("utf-8")

    old_tuple = (
        "('_is_rerun', '_audit', '_v10_out', '_v9_out', '_cp_out', '_v11_out', "
        "'_ice_out', '_gl_out', '_ice_cands_by_mid', '_top25_by_mid')"
    )
    new_tuple = (
        "('_is_rerun', '_audit', '_v10_out', '_v9_out', '_cp_out', '_v11_out', "
        "'_ice_out', '_gl_out', '_ice_cands_by_mid', '_top25_by_mid', "
        "'_fc_cands_by_mid', '_fms_by_mid', '_seps_by_mid', '_gl_pkg', '_ice_pkg', '_e160_covered_mids')"
    )
    if old_tuple not in dec:
        raise RuntimeError("Expected _C2_E160_STATE export tuple not found inside decoded Cell 37!")
    dec_new = dec.replace(old_tuple, new_tuple, 1)

    # Always compute _e160_covered_mids and optionally skip redundant 2nd [M+H]+ ICE/GL pass
    old_step5 = (
        "        _ice_out, _gl_out = {}, {}\n"
        "        if _ice_cands_by_mid:\n"
        "            _left_now = (8.75 * 3600.0 - (_ig_time.time() - float(_nb_t0)) - 300.0) if isinstance(_nb_t0, (int, float)) else 3600.0\n"
        "            _bgt = min(1500.0, max(120.0, (_left_now - 360.0) * 0.45)) if _is_rerun else 240.0\n"
        "            _site_dir = str(_root / 'ice_site')\n"
        "            _items = _ice_fuse.build_ice_input(_test_df, _ice_cands_by_mid, covered_only=True)\n"
        "            _items_all = _ice_fuse.build_ice_input(_test_df, _ice_cands_by_mid, covered_only=False)\n"
        "            _gl_items, _audit['gl_h1n1'] = _fw_gl_items_h1n1(_items, _items_all)\n"
        "            if _ig_os.path.isfile(_ig_os.path.join(_site_dir, '.ice_site_ok')):"
    )
    new_step5 = (
        "        _ice_out, _gl_out, _e160_covered_mids = {}, {}, set()\n"
        "        if _ice_cands_by_mid:\n"
        "            _items = _ice_fuse.build_ice_input(_test_df, _ice_cands_by_mid, covered_only=True)\n"
        "            _items_all = _ice_fuse.build_ice_input(_test_df, _ice_cands_by_mid, covered_only=False)\n"
        "            _gl_items, _audit['gl_h1n1'] = _fw_gl_items_h1n1(_items, _items_all)\n"
        "            _e160_covered_mids = (\n"
        "                {str(_it['mid']) for _it in _items if _it.get('spectra')}\n"
        "                | {str(_it['mid']) for _it in _gl_items if _it.get('spectra')}\n"
        "            )\n"
        "            _skip_ig = bool((globals().get('ACE_CFG') or {}).get('runtime_surgery', {}).get('skip_e160_redundant_ice_gl', False))\n"
        "            _audit['ice_gl_skipped_by_ace_v5'] = _skip_ig\n"
        "            _audit['n_e160_covered_mids'] = len(_e160_covered_mids)\n"
        "        if _ice_cands_by_mid and not _audit.get('ice_gl_skipped_by_ace_v5'):\n"
        "            _left_now = (8.75 * 3600.0 - (_ig_time.time() - float(_nb_t0)) - 300.0) if isinstance(_nb_t0, (int, float)) else 3600.0\n"
        "            _bgt = min(1500.0, max(120.0, (_left_now - 360.0) * 0.45)) if _is_rerun else 240.0\n"
        "            _site_dir = str(_root / 'ice_site')\n"
        "            if _ig_os.path.isfile(_ig_os.path.join(_site_dir, '.ice_site_ok')):"
    )
    if old_step5 not in dec_new:
        raise RuntimeError("Expected Step 5 ICE/GL block not found inside decoded Cell 37!")
    dec_new = dec_new.replace(old_step5, new_step5, 1)

    old_assert = (
        "            if _ice_cands_by_mid:\n"
        "                assert _audit['n_ice_scored'] >= 1 and _audit['n_gl_scored'] >= 1"
    )
    new_assert = (
        "            if _ice_cands_by_mid and not _audit.get('ice_gl_skipped_by_ace_v5'):\n"
        "                assert _audit['n_ice_scored'] >= 1 and _audit['n_gl_scored'] >= 1"
    )
    if old_assert not in dec_new:
        raise RuntimeError("Expected commit-mode ICE/GL assertion not found inside decoded Cell 37!")
    dec_new = dec_new.replace(old_assert, new_assert, 1)

    ast.parse(dec_new)  # verify valid Python syntax

    b64_new = base64.b64encode(zlib.compress(dec_new.encode("utf-8"), level=9)).decode("ascii")
    src_new = src.replace(b64_orig, b64_new, 1)
    ast.parse(src_new)
    patched = copy.deepcopy(cell)
    patched["source"] = src_new.splitlines(keepends=True)
    return patched


_V4G_C34_FPI_V17_APPEND = r'''

# ---- Ace v5 Cut #2: FingerprintIndex single-pass full-10,226-bit PubChem scoring (-45-55 min & +LB) ----
_init_worker_ace_prev = init_worker
_probe_one_ace_prev = probe_one


def init_worker(pc_dir, bits_path, pool_meta_path, code_dir=None):
    _init_worker_ace_prev(pc_dir, bits_path, pool_meta_path, code_dir)
    _W['fp_idx'] = None
    if _POP_DIR and os.environ.get('ACE_V5_PUBCHEM_FPI', '1') == '1':
        try:
            import sys as _sys_fpi
            if _POP_DIR not in _sys_fpi.path:
                _sys_fpi.path.insert(0, _POP_DIR)
            from fingerprint_index import FingerprintIndex as _FPI
            _W['fp_idx'] = _FPI(_POP_DIR, collection='pubchem', cache_parts=4)
        except Exception as _fpi_e:
            _W['fp_idx'] = None
            _W['fp_idx_err'] = repr(_fpi_e)


def _window_bundle_fpi(target):
    """Exact parity with _window_bundle plus tier_rows (-1 for delta/growth supplements)."""
    target = float(target)
    tol = target * PPM * 1e-6
    smis = []
    parts = {key: [] for key in ('ls', 'lp', 'sm', 'np', 'lotus', 'syn', 'src_observed')}
    trows, counts = [], {}
    for store in _W['pc_stores']:
        a = int(np.searchsorted(store['mass'], target - tol, 'left'))
        b = int(np.searchsorted(store['mass'], target + tol, 'right'))
        counts[store['name']] = b - a
        if b <= a:
            continue
        off = np.asarray(store['off'][a:b + 1], np.int64)
        raw = bytes(store['buf'][off[0]:off[-1]])
        first = int(off[0])
        smis.extend(raw[int(off[i]) - first:int(off[i + 1]) - first].decode('ascii') for i in range(b - a))
        if store['name'] == 'tier':
            trows.append(np.arange(a, b, dtype=np.int64))
        else:
            trows.append(np.full(b - a, -1, dtype=np.int64))
        for key in parts:
            if key in store:
                values = np.asarray(store[key][a:b])
            else:
                values = np.full(b - a, 1 if key == 'src_observed' else 0, np.float32)
            parts[key].append(values)
    priors = {key: np.concatenate(values) if values else np.zeros(0, np.float32) for key, values in parts.items()}
    tier_rows = np.concatenate(trows) if trows else np.zeros(0, np.int64)
    _W['last_window_counts'] = counts
    return smis, priors, tier_rows


def probe_one(task):
    if _W.get('fp_idx') is None or os.environ.get('ACE_V5_PUBCHEM_FPI', '1') != '1':
        return _probe_one_ace_prev(task)
    try:
        mid, target, z = task
        t0 = time.time()
        chem = _W['chem']
        smis, window_priors, tier_rows = _window_bundle_fpi(float(target))
        n = len(smis)
        diag = dict(molecule_id=mid, n_window=n, n_pass1=0, n_pass2=0, n_keyed=0, n_in_pool=0, n_listed=0, fz_top=None, fpi=True)
        if n == 0:
            diag['secs'] = time.time() - t0
            return mid, [], [], [], diag

        z_f32 = np.asarray(z, dtype=np.float32)
        nb = len(z_f32)
        fz_all = np.full(n, -np.inf, dtype=np.float64)
        ok = np.zeros(n, dtype=bool)

        # Single-pass full-10,226-bit scoring via precomputed FingerprintIndex for all base tier rows
        base_pos = np.flatnonzero(tier_rows >= 0)
        if len(base_pos) > 0:
            fpi = _W['fp_idx']
            chunk_sz = 4096
            for c0 in range(0, len(base_pos), chunk_sz):
                bp = base_pos[c0:c0 + chunk_sz]
                packed, _forms, status = fpi.get(tier_rows[bp], view='public')
                valid_c = (status == 0)
                if np.any(valid_c):
                    bits_u = np.unpackbits(packed[valid_c], axis=1, bitorder='big')[:, :nb].astype(np.float32)
                    fz_all[bp[valid_c]] = bits_u @ z_f32
                    ok[bp[valid_c]] = True

        # Fallback to RDKit only for tiny delta/growth supplement rows or status != 0
        rem_pos = np.flatnonzero(~ok)
        if len(rem_pos) > 0:
            bits = _W['bits']
            for i in rem_pos:
                fp = chem.raw_fingerprint(smis[int(i)])
                if fp is not None:
                    fz_all[int(i)] = float(fp[bits].astype(np.float32) @ z_f32)
                    ok[int(i)] = True

        n_ok = int(ok.sum())
        n1 = min(PC_N1, n_ok)
        diag['n_pass1'] = n1
        if n1 == 0:
            diag['secs'] = time.time() - t0
            return mid, [], [], [], diag

        top1 = np.argpartition(-fz_all, n1 - 1)[:n1] if n1 < n else np.where(ok)[0]
        use_pop = ('ls' in _W) and _POP_LAM > 0
        pop = (np.asarray(window_priors['ls'], np.float32) + np.asarray(window_priors['lp'], np.float32)) if use_pop else np.zeros(n, np.float32)
        if use_pop and 'sm' in _W:
            pop = pop + _SRC_BONUS * ((np.asarray(window_priors['sm']) & _SRC_BITS) != 0).astype(np.float32)
        if use_pop and 'np' in _W:
            pop = pop + _NP_BONUS * (np.asarray(window_priors['np']) != 0).astype(np.float32)
        if use_pop and 'lotus' in _W:
            pop = pop + _LOTUS_W * _W['lotus_log'](window_priors['lotus'])
        if use_pop and 'syn' in _W:
            pop = pop + _SYN_W * np.asarray(window_priors['syn'], np.float32)
        if use_pop and 'parent_rows' in _W:
            _pr = _W['parent_rows']
            if len(base_pos) > 0 and len(_pr) > 0:
                _tr_b = tier_rows[base_pos]
                _pos = np.searchsorted(_pr, _tr_b)
                _hit = (_pos < len(_pr)) & (_pr[np.minimum(_pos, len(_pr) - 1)] == _tr_b)
                if np.any(_hit):
                    pop[base_pos[_hit]] -= _PARENT_PENALTY
        if use_pop and _POP_UNION > 0:
            pp = np.where(ok, pop, -np.inf)
            ku = min(_POP_UNION, n_ok)
            top1 = np.union1d(top1, np.argpartition(-pp, ku - 1)[:ku])

        idx = top1[ok[top1]]
        fz = fz_all[idx]
        diag['n_pass2'] = len(idx)
        if len(idx) == 0:
            diag['secs'] = time.time() - t0
            return mid, [], [], [], diag

        keyc = {}
        def key(j):
            if j not in keyc:
                keyc[j] = chem.score_key(smis[int(idx[j])])
                diag['n_keyed'] += 1
            return keyc[j]

        for j in np.argsort(-fz, kind='stable'):
            k = key(j)
            if k is not None and k not in _W['pool_keys']:
                diag['fz_top'] = float(fz[j])
                break

        zf = (fz - fz.mean()) / (fz.std() + 1e-9)
        _lam = _POP_LAM
        if use_pop and 'formula_count' in _W:
            _fc = _W['formula_count']
            _tr_idx = tier_rows[idx]
            _valid_tr = (_tr_idx >= 0) & (_tr_idx < len(_fc))
            _safe_tr = np.where(_valid_tr, _tr_idx, 0)
            _raw_cnt = np.asarray(_fc[_safe_tr], dtype=np.float64) if len(_fc) > 0 else np.full(len(idx), 1.0, dtype=np.float64)
            _count = np.maximum(np.where(_valid_tr, _raw_cnt, 1.0), 1.0)
            _lam = _POP_LAM * np.clip(np.log1p(_count) / np.log1p(1000.0), 0.5, 1.5)
        sc = zf + _lam * pop[idx]
        order = np.argsort(-sc, kind='stable')
        promotion_evidence = {}
        out, out_s, out_k, out_p, out_sc, seen = [], [], [], [], [], set()
        for j in order:
            k = key(j)
            if k is None or k in seen:
                continue
            seen.add(k)
            if k in _W['pool_keys']:
                diag['n_in_pool'] += 1
                continue
            ii = int(idx[j])
            out.append(smis[ii]); out_s.append(float(sc[j])); out_k.append(k)
            out_p.append(float(pop[ii])); out_sc.append(float(sc[j]))
            promotion_evidence[k] = dict(smiles=smis[ii], raw_fz=float(fz[j]), S=float(sc[j]), pop=float(pop[ii]))
            if len(out) >= K:
                break
        diag['n_listed'] = len(out)
        diag['promotion_evidence'] = promotion_evidence
        diag['S'] = float(out_sc[0]) if out_sc else 0.0
        diag['top_pop'] = float(out_p[0]) if out_p else 0.0
        diag['secs'] = time.time() - t0
        return mid, out, out_s, out_k, diag
    except Exception:
        return _probe_one_ace_prev(task)
'''

_V4G_C34_RUNNER_BLEND_SNIPPET = r'''    del bank; torch.cuda.empty_cache()
    if os.environ.get('ACE_V5_PUBCHEM_FPI', '1') == '1' and tasks:
        try:
            _ace_work = os.environ.get('ACE_WORK_DIR', '/kaggle/working')
            _ace_mdir = os.environ.get('ACE_MODEL_DIR', '/kaggle/input/casmi26-ace-models')
            for _p_ace in (_ace_mdir, _ace_work):
                if _p_ace and os.path.isdir(_p_ace) and _p_ace not in sys.path:
                    sys.path.insert(0, _p_ace)
            import ace_infer as _ai_pc, ace_v5_ext as _av5_pc
            _s2_ckpts = _ai_pc.discover_spec2fp_10226_checkpoints(_ace_mdir)
            if _s2_ckpts:
                _s2_res = _av5_pc.predict_spec2fp_10226_logits(
                    te, mids=[t[0] for t in tasks], ckpt_paths=_s2_ckpts, device=dev,
                    logit_offset=1.50, apply_timstof_pos_efix=True, mask_domain_shortcuts=True,
                )
                _z_s2_map = _s2_res.get('z_cal') or {}
                _blended, _new_tasks = 0, []
                for _mid_t, _tgt_t, _z_fpn in tasks:
                    _z_s2 = _z_s2_map.get(str(_mid_t))
                    if _z_s2 is not None and _z_s2.shape == _z_fpn.shape and np.all(np.isfinite(_z_s2)):
                        _s_fpn = float(np.std(_z_fpn)) + 1e-6
                        _s_s2 = float(np.std(_z_s2)) + 1e-6
                        _w_s2 = 0.80 if float(_tgt_t) > 550.0 else 0.65
                        _z_use = (_w_s2 * (_z_s2 * (_s_fpn / _s_s2)) + (1.0 - _w_s2) * _z_fpn).astype(np.float32)
                        _blended += 1
                        _tol_p = float(_tgt_t) * 10e-6
                        _ap = np.searchsorted(pmass, float(_tgt_t) - _tol_p, 'left')
                        _bp = np.searchsorted(pmass, float(_tgt_t) + _tol_p, 'right')
                        if _bp <= _ap:
                            _tol_p = float(_tgt_t) * 30e-6
                            _ap = np.searchsorted(pmass, float(_tgt_t) - _tol_p, 'left')
                            _bp = np.searchsorted(pmass, float(_tgt_t) + _tol_p, 'right')
                        if _bp > _ap:
                            _Fp = np.unpackbits(np.asarray(pfp[_ap:_bp]), axis=1)[:, :nbits].astype(np.float64)
                            extra[_mid_t]['best_pool_fz'] = float((_Fp @ _z_use.astype(np.float64)).max())
                        _new_tasks.append((_mid_t, _tgt_t, _z_use))
                    else:
                        _new_tasks.append((_mid_t, _tgt_t, _z_fpn))
                tasks = _new_tasks
                print(f'[ace-v5-pc] Spec2FP-10226 (z+1.50, {len(_s2_ckpts)}f) blended for {_blended}/{len(tasks)} mols', flush=True)
        except Exception as _ace_e:
            print('[ace-v5-pc] Spec2FP-10226 fallback to FPNet:', repr(_ace_e), flush=True)'''


def _patch_v4g_cell34_in_cell7(cell: dict[str, Any]) -> dict[str, Any]:
    """Cut #2 (-45-55 min & +LB): Patch embedded v4g Cell 34 inside sanpier Cell 7.

    Upgrades v4g Cell 34 (105.9M PubChem channel) to:
      1. Blend calibrated Spec2FP-10226 (z + 1.50, inst_id=0, bpi=-1.0) with FPNet (std-norm),
         with high-mass (>550 Da) weighting 0.80 S2 + 0.20 FPN and automatic fallback to FPNet.
      2. Use FingerprintIndex(POP, collection='pubchem').get(rows, view='public') for single-pass
         full-10,226-bit scoring (eliminating the 0.2157 ECFP4-only Pass-1 bottleneck and 99.5%+
         of on-the-fly RDKit work), preserving all downstream lsid/lpmid/lotus & STRAT schemas,
         with automatic try/except fallback to original V17_PATCH.
    Updates FROZEN_B64, FROZEN_SHA256, and Cell 7's outer SHA-256 verification cleanly.
    """
    src = "".join(cell.get("source", []))
    m_b85 = re.search(r"b85decode\('([^']+)'\)", src)
    m_sha = re.search(r"hexdigest\(\)\s*==\s*'([0-9a-f]{64})'", src)
    if not m_b85 or not m_sha:
        raise RuntimeError("Could not locate b85 payload or sha256 guard in sanpier Cell 7!")
    b85_orig = m_b85.group(1)
    sha_orig = m_sha.group(1)
    body = lzma.decompress(base64.b85decode(b85_orig)).decode("utf-8")

    m_fb = re.search(r"FROZEN_B64\s*=\s*'([A-Za-z0-9+/=]+)'", body)
    m_fsha = re.search(r"FROZEN_SHA256\s*=\s*'([0-9a-f]{64})'", body)
    if not m_fb or not m_fsha:
        raise RuntimeError("Could not locate FROZEN_B64 or FROZEN_SHA256 in Cell 7 body!")
    fb_orig = m_fb.group(1)
    fsha_orig = m_fsha.group(1)

    nb_v4g = json.loads(base64.b64decode(fb_orig).decode("utf-8"))
    c34_src = "".join(nb_v4g["cells"][34]["source"])
    tree34 = ast.parse(c34_src)

    # Extract CORE, V17_PATCH, RUNNER literals and verify exact patching + AST validity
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

    new_v17 = lits["V17_PATCH"] + _V4G_C34_FPI_V17_APPEND
    new_runner = lits["RUNNER"].replace(runner_anchor, _V4G_C34_RUNNER_BLEND_SNIPPET, 1)

    # AST-verify both inner generated scripts (`probe_core2.py` and `pc_runner.py`)!
    ast.parse(lits["CORE"] + new_v17, filename="v4g_c34_probe_core2.py")
    ast.parse(new_runner, filename="v4g_c34_pc_runner.py")

    # Patch outer Cell 34 cleanly before writing probe_core2.py & pc_runner.py
    write_anchor = "open('/kaggle/working/probe_core2.py', 'w').write(CORE + V17_PATCH)"
    if write_anchor not in c34_src:
        raise RuntimeError("Expected write_anchor not found in v4g Cell 34!")
    inject_c34 = (
        f"V17_PATCH = V17_PATCH + {_V4G_C34_FPI_V17_APPEND!r}\n"
        f"RUNNER = RUNNER.replace({runner_anchor!r}, {_V4G_C34_RUNNER_BLEND_SNIPPET!r}, 1)\n"
        + write_anchor
    )
    c34_new = c34_src.replace(write_anchor, inject_c34, 1)
    ast.parse(c34_new, filename="v4g_cell_34_patched.py")

    nb_v4g["cells"][34]["source"] = c34_new.splitlines(keepends=True)
    frozen_bytes_new = json.dumps(nb_v4g, separators=(",", ":")).encode("utf-8")
    fb_new = base64.b64encode(frozen_bytes_new).decode("ascii")
    fsha_new = hashlib.sha256(frozen_bytes_new).hexdigest()

    body_new = body.replace(fb_orig, fb_new, 1).replace(fsha_orig, fsha_new, 1)
    ast.parse(body_new, filename="cell_07_body_patched.py")

    body_bytes_new = body_new.encode("utf-8")
    b85_new = base64.b85encode(lzma.compress(body_bytes_new, preset=9)).decode("ascii")
    sha_new = hashlib.sha256(body_bytes_new).hexdigest()

    src_new = src.replace(b85_orig, b85_new, 1).replace(sha_orig, sha_new, 1)
    ast.parse(src_new, filename="cell_07_wrapper_patched.py")
    patched = copy.deepcopy(cell)
    patched["source"] = src_new.splitlines(keepends=True)
    return patched


def _build_ace_bootstrap_cell(
    cfg: dict[str, Any],
    ace_infer_src: str,
    ace_v5_ext_src: str | None = None,
) -> dict[str, Any]:
    """Bootstrap cell (placed BEFORE Cell 7 so v4g Cell 34 & all Ace stages share ACE_CFG + modules)."""
    ast.parse(ace_infer_src)
    bundle: dict[str, str] = {"ace_infer.py": _minify_python_for_embed(ace_infer_src)}
    if ace_v5_ext_src is not None:
        ast.parse(ace_v5_ext_src)
        bundle["ace_v5_ext.py"] = _minify_python_for_embed(ace_v5_ext_src)
    bundle_bytes = json.dumps(bundle, separators=(",", ":")).encode("utf-8")
    bundle_b85 = base64.b85encode(lzma.compress(bundle_bytes, preset=9)).decode("ascii")
    cfg_json = json.dumps(cfg, separators=(",", ":"))
    fpi_flag = "1" if bool((cfg.get("runtime_surgery") or {}).get("patch_v4g_pubchem_fpi", False)) else "0"
    src = f"""# ===== Team Ace v5 Bootstrap: Config + Self-Contained Module Loader =====
import base64 as _ace_b64, importlib as _ace_il, json as _ace_json, lzma as _ace_lz, os as _ace_os, sys as _ace_sys
from pathlib import Path as _ace_Path

ACE_CFG = _ace_json.loads(r'''{cfg_json}''')
_ACE_STATE = {{}}
_ACE_BUNDLE_Z = {bundle_b85!r}


def _ace_load_modules(work='/kaggle/working'):
    model_dir = _ace_Path(ACE_CFG.get('model_dir', '/kaggle/input/casmi26-ace-models'))
    _ace_os.environ['ACE_MODEL_DIR'] = str(model_dir)
    _ace_os.environ['ACE_WORK_DIR'] = str(work)
    _ace_os.environ['ACE_V5_PUBCHEM_FPI'] = '{fpi_flag}'
    files = _ace_json.loads(_ace_lz.decompress(_ace_b64.b85decode(_ACE_BUNDLE_Z)).decode('utf-8'))
    for fname, code in files.items():
        ext_f = model_dir / fname
        if not ext_f.is_file():
            (_ace_Path(work) / fname).write_text(code, encoding='utf-8')
    for d in (str(model_dir), str(work)):
        if d and _ace_os.path.isdir(d) and d not in _ace_sys.path:
            _ace_sys.path.insert(0, d)
    import ace_infer
    ace_infer = _ace_il.reload(ace_infer)
    ace_v5_ext = None
    if 'ace_v5_ext.py' in files or (model_dir / 'ace_v5_ext.py').is_file():
        import ace_v5_ext as _av5
        ace_v5_ext = _ace_il.reload(_av5)
    return ace_infer, ace_v5_ext


ace_infer, ace_v5_ext = _ace_load_modules(str(globals().get('ROOT', '/kaggle/working')))
_idx_p, _meta_p = ace_infer.discover_extlib_mega_files(ACE_CFG['model_dir'])
print(
    '[ace] loaded from', ace_infer.__file__,
    '| glpn=', len(ace_infer.discover_glacier_checkpoints(ACE_CFG['model_dir'])),
    '| icepn=', len(ace_infer.discover_iceberg_checkpoints(ACE_CFG['model_dir'])),
    '| fiora=', len(ace_infer.discover_fiora_checkpoints(ACE_CFG['model_dir'])),
    '| icx=', len(ace_infer.discover_isomercross_checkpoints(ACE_CFG['model_dir'])),
    '| s2_10226=', len(ace_infer.discover_spec2fp_10226_checkpoints(ACE_CFG['model_dir'])),
    '| ul_10226=', len(ace_infer.discover_ultrams_10226_checkpoints(ACE_CFG['model_dir'])),
    '| extlib_mega=', bool(_idx_p and _meta_p),
    flush=True,
)
"""
    ast.parse(src)
    return _make_cell("code", src)


def _build_upgrade_m_cell() -> dict[str, Any]:
    """Upgrade M — ExtLib-Mega-Clean Two-Band Gate (711K Pos+Neg, 100% NIST-free, ~1.3s CPU)."""
    src = """# ===== Upgrade M: ExtLib-Mega-Clean Two-Band Gate (711K Pos+Neg, 1.3s CPU) =====
def _ace_run_upgrade_m(work=None):
    import json, os, re, shutil, time, traceback
    from pathlib import Path
    import pandas as pd

    t0 = time.time()
    work = str(work or globals().get('ROOT', '/kaggle/working'))
    cfg = ACE_CFG.get('extlib_mega', {})
    audit = {'stage': 'upgrade_m_extlib_mega_two_band', 'status': 'init'}
    audit_path = Path(work) / 'ace_extlib_mega_audit.json'
    _ACE_STATE['extlib_mega_band1'] = {}
    _ACE_STATE['extlib_mega_band1_mids'] = set()
    _ACE_STATE['extlib_mega_band2'] = {}

    if not cfg.get('enabled', False) or globals().get('ace_v5_ext') is None:
        audit['status'] = 'disabled'
        audit_path.write_text(json.dumps(audit, indent=2), encoding='utf-8')
        print('[ace-M]', json.dumps(audit), flush=True)
        return audit

    is_rerun = bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))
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
        S = globals().get('_C2_E160_STATE') or {}
        fc_cands = S.get('_fc_cands_by_mid') or {}
        fms_by_mid = S.get('_fms_by_mid') or {}
        ice_cands = S.get('_ice_cands_by_mid') or {}
        mids_sub = list(fc_cands.keys())[:12] if (not is_rerun and len(fc_cands) > 12) else None

        res = ace_v5_ext.run_extlib_mega_two_band(
            test_df=test_df,
            model_dir=ACE_CFG['model_dir'],
            mids_subset=mids_sub,
            ppm_window=float(cfg.get('ppm_window', 12.0)),
            tol_da=float(cfg.get('tol_da', 0.015)),
            band1_ent=float(cfg.get('band1_ent', 0.92)),
            band1_min_k=int(cfg.get('band1_min_k', 5)),
            band2_ent_lo=float(cfg.get('band2_ent_lo', 0.75)),
            band2_min_k=int(cfg.get('band2_min_k', 4)),
            max_band2_per_mol=int(cfg.get('max_band2_per_mol', 3)),
            apply_timstof_pos_efix=bool(cfg.get('apply_timstof_pos_efix', True)),
        )
        b1_hits = res.get('band1_hits') or {}
        b2_cands = res.get('band2_cands') or {}
        _ACE_STATE['extlib_mega_band1'] = b1_hits
        _ACE_STATE['extlib_mega_band2'] = b2_cands
        audit.update(res.get('meta') or {})

        if not b1_hits and not b2_cands:
            audit['n_b1_promoted'] = 0
            audit['n_b2_injected'] = 0
            audit['wall_s'] = round(time.time() - t0, 2)
            return audit

        from rdkit import Chem, RDLogger
        from rdkit.Chem import rdMolDescriptors
        from rdkit.Chem.MolStandardize import rdMolStandardize
        RDLogger.DisableLog('rdApp.*')
        te = rdMolStandardize.TautomerEnumerator()
        te.SetMaxTautomers(64)
        te.SetMaxTransforms(64)

        def _ik14_and_fm(s):
            try:
                m = Chem.MolFromSmiles(s)
                if m is None or m.GetNumAtoms() == 0:
                    return None, ''
                fm = rdMolDescriptors.CalcMolFormula(m)
                mc = Chem.Mol(m)
                Chem.RemoveStereochemistry(mc)
                try:
                    mc = te.Canonicalize(mc)
                except Exception:
                    pass
                return Chem.MolToInchiKey(mc or m)[:14], fm
            except Exception:
                return None, ''

        lib_max = ace_infer._load_rescue_libmax(work)
        b1_guard = float(cfg.get('band1_lib_guard', 0.92))
        b2_guard = float(cfg.get('band2_lib_guard', 0.80))
        lock_k = max(5, int(cfg.get('band2_lock_top_k', 5)))

        sub_path = Path(work) / 'submission.csv'
        sub_df = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
        col = 'smiles' if 'smiles' in sub_df.columns else 'predicted_smiles'
        n_b1_applied, n_b2_applied = 0, 0
        b1_applied_mids = set()
        new_preds = []

        for row in sub_df.itertuples(index=False):
            mid = str(row.molecule_id)
            raw_s = str(getattr(row, col))
            sep = ';' if ';' in raw_s else (' ' if ' ' in raw_s else ';')
            L = [t.strip() for t in re.split(r'[; ]+', raw_s) if t.strip()][:25]
            if not L:
                new_preds.append(raw_s)
                continue
            lm = lib_max.get(mid, 0.0)
            changed = False

            # Band 1 (ent >= 0.92, K >= 5): eligible for direct Rank-1 override (1.2% FPR, 92.7% prec)
            h1 = b1_hits.get(mid)
            if h1 and h1.get('smiles') and lm < b1_guard:
                smi1 = str(h1['smiles'])
                ik1, fm1 = _ik14_and_fm(smi1)
                if ik1:
                    new_L = [smi1]
                    seen = {ik1}
                    for s in L:
                        ik_s, _ = _ik14_and_fm(s)
                        if ik_s and ik_s in seen:
                            continue
                        if ik_s:
                            seen.add(ik_s)
                        new_L.append(s)
                        if len(new_L) >= 25:
                            break
                    L = new_L[:25]
                    b1_applied_mids.add(mid)
                    n_b1_applied += 1
                    changed = True

            # Band 2 (0.75 <= ent < 0.92, K >= 4): inject into tail of candidate pool ONLY (NEVER Rank 1!)
            h2_list = b2_cands.get(mid) or []
            if h2_list and lm < b2_guard and len(L) > lock_k:
                existing_iks = set()
                for s in L:
                    ik_s, _ = _ik14_and_fm(s)
                    if ik_s:
                        existing_iks.add(ik_s)
                to_inject = []
                for h2 in h2_list:
                    smi2 = str(h2.get('smiles') or '')
                    ik2, _ = _ik14_and_fm(smi2)
                    if ik2 and ik2 not in existing_iks:
                        existing_iks.add(ik2)
                        to_inject.append(smi2)
                if to_inject:
                    if len(L) + len(to_inject) <= 25:
                        L = L + to_inject
                    else:
                        keep_n = max(lock_k, 25 - len(to_inject))
                        L = L[:keep_n] + to_inject[:25 - keep_n]
                    n_b2_applied += len(to_inject)
                    changed = True

            if changed:
                if isinstance(fc_cands, dict):
                    fc_cands[mid] = list(L)
                if isinstance(fms_by_mid, dict):
                    fms_by_mid[mid] = [_ik14_and_fm(s)[1] for s in L]
                if isinstance(ice_cands, dict):
                    fms_m = fms_by_mid.get(mid) or [_ik14_and_fm(s)[1] for s in L]
                    cnt_f = {}
                    for f in fms_m:
                        if f:
                            cnt_f[f] = cnt_f.get(f, 0) + 1
                    sf_c = [s for s, f in zip(L, fms_m) if f and cnt_f.get(f, 0) >= 2]
                    if sf_c:
                        ice_cands[mid] = sf_c
                new_preds.append(sep.join(L))
            else:
                new_preds.append(raw_s)

        _ACE_STATE['extlib_mega_band1_mids'] = b1_applied_mids
        audit['n_b1_promoted'] = n_b1_applied
        audit['n_b2_injected'] = n_b2_applied

        if n_b1_applied > 0 or n_b2_applied > 0:
            out_df = sub_df.copy()
            out_df[col] = new_preds
            shutil.copyfile(sub_path, Path(work) / 'submission_pre_extlib_mega.csv')
            tmp = Path(work) / 'submission.extlib_mega_tmp.csv'
            out_df.to_csv(tmp, index=False)
            os.replace(tmp, sub_path)
        audit['wall_s'] = round(time.time() - t0, 2)
    except Exception as exc:
        traceback.print_exc()
        audit['status'] = f'error: {repr(exc)[:200]}'
        if not is_rerun:
            raise
    finally:
        _ACE_STATE['extlib_mega_audit'] = audit
        audit_path.write_text(json.dumps(audit, indent=2), encoding='utf-8')
        print('[ace-M]', json.dumps(audit), flush=True)
    return audit


_ace_run_upgrade_m()
"""
    return _compress_code_cell(src, "Upgrade M: ExtLib-Mega-Clean Two-Band Gate (711K Pos+Neg, 1.3s CPU)")


def _build_upgrade_e_cell() -> dict[str, Any]:
    """Upgrade E — Pre-e160 Upstream Recall Rescue (injected between Cell 36 and Cell 37)."""
    src = """# ===== Upgrade E: Upstream Recall Rescue (Pre-e160 Wider-Pool Dual-Family Rescue) =====
def _ace_run_upgrade_e(work=None):
    import json, os, shutil, time, traceback
    from pathlib import Path
    import pandas as pd

    t0 = time.time()
    work = str(work or globals().get('ROOT', '/kaggle/working'))
    ur_cfg = dict(ACE_CFG.get('upstream_rescue') or {})
    if 'enabled' not in ur_cfg:
        ur_cfg['enabled'] = bool(ACE_CFG.get('enable_upstream_rescue', False))
    audit = {'stage': 'upgrade_e_upstream_recall_rescue', 'status': 'init'}
    audit_path = Path(work) / 'ace_upstream_rescue_audit.json'

    if not ur_cfg.get('enabled', False):
        audit['status'] = 'disabled'
        audit['wall_s'] = 0.0
        _ACE_STATE['upstream_rescue_audit'] = audit
        audit_path.write_text(json.dumps(audit, indent=2), encoding='utf-8')
        print('[ace-E]', json.dumps(audit), flush=True)
        return audit

    is_rerun = bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))
    sub_path = Path(work) / 'submission.csv'
    backup_bytes = sub_path.read_bytes() if sub_path.is_file() else None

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

        mids_subset = None
        if not is_rerun:
            e004_p = Path(work) / 'e004_candidate_inputs.json'
            if e004_p.is_file():
                try:
                    e004 = json.loads(e004_p.read_text(encoding='utf-8'))
                    bt = e004.get('base_tail') or {}
                    if bt:
                        mids_subset = list(bt.keys())[:12]
                except Exception:
                    mids_subset = None

        res = ace_infer.run_upstream_recall_rescue(
            work=work,
            test_df=test_df,
            cfg=ur_cfg,
            model_dir=ACE_CFG['model_dir'],
            lib_max_override=globals().get('LIB_MAX'),
            mids_subset=mids_subset,
            device='cuda:0' if __import__('torch').cuda.is_available() else 'cpu',
            dry_run=False,
        )
        audit = dict(res.get('audit') or audit)
        if res.get('fp_cache') is not None:
            _ACE_STATE['fp_cache'] = res['fp_cache']
        _ACE_STATE['upstream_rescue_s2fp'] = res.get('s2fp')
        _ACE_STATE['upstream_rescue_dreams'] = res.get('dreams')
    except Exception as exc:
        traceback.print_exc()
        # Strict zero-change fallback: restore original submission.csv if anything failed mid-flight
        if backup_bytes is not None and sub_path.is_file():
            try:
                if sub_path.read_bytes() != backup_bytes:
                    tmp_rb = Path(work) / 'submission.ace_rescue_rollback.csv'
                    tmp_rb.write_bytes(backup_bytes)
                    os.replace(tmp_rb, sub_path)
            except Exception:
                pass
        audit = {
            'stage': 'upgrade_e_upstream_recall_rescue',
            'status': f'error_fallback_unchanged: {repr(exc)[:200]}',
            'n_mols_rescued': 0,
            'n_cands_rescued': 0,
            'wall_s': round(time.time() - t0, 2),
        }
        audit_path.write_text(json.dumps(audit, indent=2), encoding='utf-8')
        if not is_rerun:
            raise
    finally:
        _ACE_STATE['upstream_rescue_audit'] = audit
        summary = {k: v for k, v in audit.items() if k not in ('rescued_examples', 's2fp_meta', 'dreams_meta')}
        print('[ace-E]', json.dumps(summary), flush=True)
    return audit


_ace_run_upgrade_e()
"""
    return _compress_code_cell(src, "Upgrade E: Upstream Recall Rescue (Pre-e160 Wider-Pool Dual-Family Rescue)")


def _build_upgrade_a_cell() -> dict[str, Any]:
    """Cell 39: Upgrade A — All-Polarity GLACIER-PosNeg 1..5-Fold Ensemble."""
    src = """# ===== Upgrade A: All-Polarity GLACIER-PosNeg (All 10 CASMI26 Adducts, 1..5-Fold Ensemble) =====
def _ace_run_upgrade_a(work=None):
    import json, os, time, traceback
    from pathlib import Path
    import pandas as pd

    t0 = time.time()
    work = str(work or globals().get('ROOT', '/kaggle/working'))
    cfg = ACE_CFG.get('glacier_posneg', {})
    audit = {'stage': 'upgrade_a_glacier_posneg', 'status': 'init'}
    if not cfg.get('enabled', True):
        audit['status'] = 'disabled'
        _ACE_STATE['gl_posneg'] = {}
        _ACE_STATE['gl_posneg_audit'] = audit
        return audit

    is_rerun = bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))
    S = globals().get('_C2_E160_STATE') or {}
    fc_cands = S.get('_fc_cands_by_mid') or {}
    ice_cands = S.get('_ice_cands_by_mid') or {}
    gl_pkg = S.get('_gl_pkg')

    nb_t0 = globals().get('NB_T0', None)
    left_s = (8.75 * 3600.0 - (time.time() - float(nb_t0)) - 300.0) if isinstance(nb_t0, (int, float)) else 3600.0
    audit['session_left_s'] = round(left_s, 1)
    if is_rerun and left_s < float(cfg.get('session_min_left_s', 360.0)):
        audit['status'] = 'skipped_session_guard'
        _ACE_STATE['gl_posneg'] = {}
        _ACE_STATE['gl_posneg_audit'] = audit
        print('[ace-A]', json.dumps(audit), flush=True)
        return audit

    ckpts = ace_infer.discover_glacier_checkpoints(ACE_CFG['model_dir'])
    if not ckpts:
        audit['status'] = 'no_checkpoints'
        _ACE_STATE['gl_posneg'] = {}
        _ACE_STATE['gl_posneg_audit'] = audit
        print('[ace-A]', json.dumps(audit), flush=True)
        return audit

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

        # Score ALL same-formula isomer candidates across ALL 10 adducts (including negative/Na/K!)
        cands_map = {str(m): list(cs) for m, cs in ice_cands.items() if cs}
        if not cands_map and fc_cands:
            cands_map = {str(m): list(cs[:25]) for m, cs in fc_cands.items() if len(cs) >= 2}
        if not is_rerun and len(cands_map) > 12:
            cands_map = {m: cands_map[m] for m in list(cands_map.keys())[:12]}

        max_bgt = float(cfg.get('budget_s_rerun', 1200.0) if is_rerun else cfg.get('budget_s_commit', 180.0))
        budget_s = min(max_bgt, max(120.0, left_s - 300.0)) if is_rerun else max_bgt

        glpn_out, meta = ace_infer.run_glacier_posneg(
            test_df=test_df,
            cands_by_mid=cands_map,
            ckpt_paths=ckpts,
            gl_pkg=gl_pkg,
            workdir=os.path.join(work, 'ace_glpn_work'),
            device='cuda',
            budget_s=budget_s,
            bs_max=int(cfg.get('bs_max', 32)),
            apply_timstof_pos_efix=bool(cfg.get('apply_timstof_pos_efix', True)),
            use_multi_gpu=bool(cfg.get('use_multi_gpu', True)),
        )
        _ACE_STATE['gl_posneg'] = glpn_out
        audit.update(meta)
        audit['wall_s'] = round(time.time() - t0, 2)
    except Exception as exc:
        traceback.print_exc()
        _ACE_STATE['gl_posneg'] = {}
        audit['status'] = f'error: {repr(exc)[:200]}'
        if not is_rerun:
            raise
    finally:
        _ACE_STATE['gl_posneg_audit'] = audit
        Path(work, 'ace_glacier_posneg_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
        print('[ace-A]', json.dumps({k: v for k, v in audit.items() if k != 'shards'}), flush=True)
    return audit


_ace_run_upgrade_a()
"""
    return _compress_code_cell(src, "Upgrade A: All-Polarity GLACIER-PosNeg (All 10 CASMI26 Adducts, 1..5-Fold)")


def _build_upgrade_d_cell() -> dict[str, Any]:
    """Cell 40: Upgrade D — All-Polarity ICEBERG 2.1-PosNeg 1..5-Fold Ensemble."""
    src = """# ===== Upgrade D: All-Polarity ICEBERG 2.1-PosNeg (All 10 CASMI26 Adducts, 1..5-Fold Ensemble) =====
def _ace_run_upgrade_d(work=None):
    import json, os, time, traceback
    from pathlib import Path
    import pandas as pd

    t0 = time.time()
    work = str(work or globals().get('ROOT', '/kaggle/working'))
    cfg = ACE_CFG.get('iceberg_posneg', {})
    audit = {'stage': 'upgrade_d_iceberg_posneg', 'status': 'init'}
    if not cfg.get('enabled', True):
        audit['status'] = 'disabled'
        _ACE_STATE['ice_posneg'] = {}
        _ACE_STATE['ice_posneg_audit'] = audit
        return audit

    is_rerun = bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))
    S = globals().get('_C2_E160_STATE') or {}
    fc_cands = S.get('_fc_cands_by_mid') or {}
    ice_cands = S.get('_ice_cands_by_mid') or {}
    ice_pkg = S.get('_ice_pkg')

    nb_t0 = globals().get('NB_T0', None)
    left_s = (8.75 * 3600.0 - (time.time() - float(nb_t0)) - 300.0) if isinstance(nb_t0, (int, float)) else 3600.0
    audit['session_left_s'] = round(left_s, 1)
    if is_rerun and left_s < float(cfg.get('session_min_left_s', 360.0)):
        audit['status'] = 'skipped_session_guard'
        _ACE_STATE['ice_posneg'] = {}
        _ACE_STATE['ice_posneg_audit'] = audit
        print('[ace-D]', json.dumps(audit), flush=True)
        return audit

    ckpts = ace_infer.discover_iceberg_checkpoints(ACE_CFG['model_dir'])
    if not ckpts:
        audit['status'] = 'no_checkpoints'
        _ACE_STATE['ice_posneg'] = {}
        _ACE_STATE['ice_posneg_audit'] = audit
        print('[ace-D]', json.dumps(audit), flush=True)
        return audit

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

        # Score ALL same-formula isomer candidates across ALL 10 adducts (including negative/Na/K!)
        cands_map = {str(m): list(cs) for m, cs in ice_cands.items() if cs}
        if not cands_map and fc_cands:
            cands_map = {str(m): list(cs[:25]) for m, cs in fc_cands.items() if len(cs) >= 2}
        if not is_rerun and len(cands_map) > 12:
            cands_map = {m: cands_map[m] for m in list(cands_map.keys())[:12]}

        max_bgt = float(cfg.get('budget_s_rerun', 1200.0) if is_rerun else cfg.get('budget_s_commit', 180.0))
        budget_s = min(max_bgt, max(120.0, left_s - 300.0)) if is_rerun else max_bgt

        icepn_out, meta = ace_infer.run_iceberg_posneg(
            test_df=test_df,
            cands_by_mid=cands_map,
            ckpt_paths=ckpts,
            ice_pkg=ice_pkg,
            workdir=os.path.join(work, 'ace_icepn_work'),
            device='cuda',
            budget_s=budget_s,
            bs_max=int(cfg.get('bs_max', 48)),
            max_nodes=int(cfg.get('max_nodes', 100)),
            w_ent=float(cfg.get('w_ent', 0.70)),
            w_cos=float(cfg.get('w_cos', 0.30)),
            apply_timstof_pos_efix=bool(cfg.get('apply_timstof_pos_efix', True)),
            use_multi_gpu=bool(cfg.get('use_multi_gpu', True)),
        )
        _ACE_STATE['ice_posneg'] = icepn_out
        audit.update(meta)
        audit['wall_s'] = round(time.time() - t0, 2)
    except Exception as exc:
        traceback.print_exc()
        _ACE_STATE['ice_posneg'] = {}
        audit['status'] = f'error: {repr(exc)[:200]}'
        if not is_rerun:
            raise
    finally:
        _ACE_STATE['ice_posneg_audit'] = audit
        Path(work, 'ace_iceberg_posneg_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
        print('[ace-D]', json.dumps({k: v for k, v in audit.items() if k != 'shards'}), flush=True)
    return audit


_ace_run_upgrade_d()
"""
    return _compress_code_cell(src, "Upgrade D: All-Polarity ICEBERG 2.1-PosNeg (All 10 CASMI26 Adducts, 1..5-Fold)")


def _build_upgrade_b_cell() -> dict[str, Any]:
    """Upgrade B + B2 — 10,226-bit Inverse-FP (Spec2FP-10226 5f + UltraMS-10226 3f) + Optional 8,359-bit Fallback."""
    src = """# ===== Upgrade B: 10,226-Bit Inverse-FP (Spec2FP-10226 z+1.50 + UltraMS-10226 z+1.25, inst_id=0, bpi=-1.0) =====
def _ace_run_upgrade_b(work=None):
    import gc, json, os, time, traceback
    from pathlib import Path
    import pandas as pd

    t0 = time.time()
    work = str(work or globals().get('ROOT', '/kaggle/working'))
    s10_cfg = ACE_CFG.get('spec2fp_10226', {})
    u10_cfg = ACE_CFG.get('ultrams_10226', {})
    cfg = ACE_CFG.get('spec2fp_pro', {})
    d_cfg = ACE_CFG.get('dreams_fp_pro', {})

    s10_audit = {'stage': 'upgrade_b_spec2fp_10226', 'status': 'init'}
    u10_audit = {'stage': 'upgrade_b_ultrams_10226', 'status': 'init'}
    audit = {'stage': 'upgrade_b_spec2fp_pro', 'status': 'init'}
    d_audit = {'stage': 'upgrade_b2_dreams_fp_pro', 'status': 'init'}

    is_rerun = bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))
    s10_on = bool(s10_cfg.get('enabled', False)) and globals().get('ace_v5_ext') is not None
    u10_on = bool(u10_cfg.get('enabled', False)) and globals().get('ace_v5_ext') is not None
    s2_enabled = bool(cfg.get('enabled', False))
    dr_enabled = bool(d_cfg.get('enabled', False))

    s10_ckpts = ace_infer.discover_spec2fp_10226_checkpoints(ACE_CFG['model_dir']) if s10_on else []
    u10_ckpts = ace_infer.discover_ultrams_10226_checkpoints(ACE_CFG['model_dir']) if u10_on else []
    s2_ckpts = ace_infer.discover_spec2fp_checkpoints(ACE_CFG['model_dir']) if s2_enabled else []
    dr_ckpts = ace_infer.discover_dreams_checkpoints(ACE_CFG['model_dir']) if dr_enabled else []

    _ACE_STATE.update(
        s2fp10226_bz={}, s2fp10226_cos={}, s2fp10226_fused={},
        ultrams10226_bz={}, ultrams10226_cos={}, ultrams10226_fused={},
        s2fp_ll={}, s2fp_cos={}, s2fp_fused={},
        dreams_ll={}, dreams_cos={}, dreams_fused={},
    )
    if not s10_on:
        s10_audit['status'] = 'disabled'
    elif not s10_ckpts:
        s10_audit['status'] = 'no_checkpoints'
    if not u10_on:
        u10_audit['status'] = 'disabled'
    elif not u10_ckpts:
        u10_audit['status'] = 'no_checkpoints'
    if not s2_enabled:
        audit['status'] = 'disabled'
    elif not s2_ckpts:
        audit['status'] = 'no_checkpoints'
    if not dr_enabled:
        d_audit['status'] = 'disabled'
    elif not dr_ckpts:
        d_audit['status'] = 'no_checkpoints'

    if not any((s10_ckpts, u10_ckpts, s2_ckpts, dr_ckpts)):
        print('[ace-B] no inverse-FP checkpoints enabled/found', flush=True)
        return s10_audit

    try:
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

        comp = globals().get('COMP', None)
        if comp is not None and (Path(str(comp)) / 'test.parquet').is_file():
            test_pq = str(Path(str(comp)) / 'test.parquet')
        else:
            test_pq = str(sorted(
                [p for p in Path('/kaggle/input').rglob('test.parquet') if 'sample_submission' not in str(p)],
                key=lambda p: ('mass-spectra' not in str(p).lower(), len(str(p))),
            )[0])
        test_df = pd.read_parquet(test_pq)
        dev_str = 'cuda:0' if __import__('torch').cuda.is_available() else 'cpu'

        fp10226_cache = _ACE_STATE.get('fp10226_cache')
        if s10_ckpts:
            t_s10 = time.time()
            res10 = ace_v5_ext.run_spec2fp_10226(
                test_df=test_df,
                cands_by_mid=fc_cands,
                model_dir=ACE_CFG['model_dir'],
                ckpt_paths=s10_ckpts,
                device=dev_str,
                logit_offset=float(s10_cfg.get('logit_offset', 1.50)),
                w_bz=float(s10_cfg.get('w_bz', 0.65)),
                w_cos=float(s10_cfg.get('w_cos', 0.35)),
                high_mass_da=float(s10_cfg.get('high_mass_da', 550.0)),
                apply_timstof_pos_efix=bool(s10_cfg.get('apply_timstof_pos_efix', True)),
                mask_domain_shortcuts=bool(s10_cfg.get('mask_domain_shortcuts', True)),
                fp10226_cache=fp10226_cache,
            )
            _ACE_STATE['s2fp10226_bz'] = res10['bz']
            _ACE_STATE['s2fp10226_cos'] = res10['cos']
            _ACE_STATE['s2fp10226_fused'] = res10['fused']
            _ACE_STATE['mol_mass'] = res10.get('mol_mass') or {}
            if res10.get('fp10226_cache') is not None:
                fp10226_cache = res10['fp10226_cache']
                _ACE_STATE['fp10226_cache'] = fp10226_cache
                # Record per-molecule max heavy atom count for Audit Fix #4 (>64 / >100 atom caps)
                s2u = fp10226_cache['smi_to_u']
                ha_arr = fp10226_cache['heavy_atoms']
                _ACE_STATE['mol_heavy_atoms'] = {
                    mid: int(max((ha_arr[s2u[s]] for s in cs if s in s2u), default=0))
                    for mid, cs in fc_cands.items()
                }
            s10_audit.update(res10['meta'])
            s10_audit['wall_s'] = round(time.time() - t_s10, 2)
            gc.collect()

        if u10_ckpts:
            t_u10 = time.time()
            res_u10 = ace_v5_ext.run_ultrams_10226(
                test_df=test_df,
                cands_by_mid=fc_cands,
                model_dir=ACE_CFG['model_dir'],
                ckpt_paths=u10_ckpts,
                device=dev_str,
                logit_offset=float(u10_cfg.get('logit_offset', 1.25)),
                w_bz=float(u10_cfg.get('w_bz', 0.50)),
                w_cos=float(u10_cfg.get('w_cos', 0.50)),
                high_mass_da=float(u10_cfg.get('high_mass_da', 550.0)),
                apply_timstof_pos_efix=bool(u10_cfg.get('apply_timstof_pos_efix', True)),
                mask_domain_shortcuts=bool(u10_cfg.get('mask_domain_shortcuts', True)),
                fp10226_cache=fp10226_cache,
            )
            _ACE_STATE['ultrams10226_bz'] = res_u10['bz']
            _ACE_STATE['ultrams10226_cos'] = res_u10['cos']
            _ACE_STATE['ultrams10226_fused'] = res_u10['fused']
            if not _ACE_STATE.get('mol_mass'):
                _ACE_STATE['mol_mass'] = res_u10.get('mol_mass') or {}
            if res_u10.get('fp10226_cache') is not None:
                fp10226_cache = res_u10['fp10226_cache']
                _ACE_STATE['fp10226_cache'] = fp10226_cache
            u10_audit.update(res_u10['meta'])
            u10_audit['wall_s'] = round(time.time() - t_u10, 2)
            gc.collect()

        fp_cache = _ACE_STATE.get('fp_cache')
        if s2_ckpts:
            t_s2 = time.time()
            _opt_f = lambda v: (float(v) if v is not None else None)
            res = ace_infer.run_spec2fp_pro(
                test_df=test_df,
                cands_by_mid=fc_cands,
                ckpt_paths=s2_ckpts,
                device=dev_str,
                w_ll=float(cfg.get('w_ll', 0.30)),
                w_cos=float(cfg.get('w_cos', 0.70)),
                w_ll_pos_only=_opt_f(cfg.get('w_ll_pos_only')),
                w_cos_pos_only=_opt_f(cfg.get('w_cos_pos_only')),
                w_ll_neg_dual=_opt_f(cfg.get('w_ll_neg_dual')),
                w_cos_neg_dual=_opt_f(cfg.get('w_cos_neg_dual')),
                apply_timstof_pos_efix=bool(cfg.get('apply_timstof_pos_efix', True)),
                mask_domain_shortcuts=bool(cfg.get('mask_domain_shortcuts', True)),
                canonicalize_tautomer=bool(cfg.get('canonicalize_tautomer', True)),
                fp_cache=fp_cache,
            )
            _ACE_STATE['s2fp_ll'] = res['ll']
            _ACE_STATE['s2fp_cos'] = res['cos']
            _ACE_STATE['s2fp_fused'] = res['fused']
            if res.get('fp_cache') is not None:
                fp_cache = res['fp_cache']
                _ACE_STATE['fp_cache'] = fp_cache
            audit.update(res['meta'])
            audit['wall_s'] = round(time.time() - t_s2, 2)

        if dr_ckpts:
            t_dr = time.time()
            res_d = ace_infer.run_dreams_fp_pro(
                test_df=test_df,
                cands_by_mid=fc_cands,
                ckpt_paths=dr_ckpts,
                device=dev_str,
                w_ll=float(d_cfg.get('w_ll', 0.50)),
                w_cos=float(d_cfg.get('w_cos', 0.50)),
                apply_timstof_pos_efix=bool(d_cfg.get('apply_timstof_pos_efix', True)),
                mask_domain_shortcuts=bool(d_cfg.get('mask_domain_shortcuts', True)),
                canonicalize_tautomer=bool(d_cfg.get('canonicalize_tautomer', True)),
                fp_cache=fp_cache,
            )
            _ACE_STATE['dreams_cos'] = res_d['d_cos']
            _ACE_STATE['dreams_ll'] = res_d['d_ll']
            _ACE_STATE['dreams_fused'] = res_d['fused']
            if res_d.get('fp_cache') is not None:
                _ACE_STATE['fp_cache'] = res_d['fp_cache']
            d_audit.update(res_d['meta'])
            d_audit['wall_s'] = round(time.time() - t_dr, 2)
    except Exception as exc:
        traceback.print_exc()
        s10_audit['status'] = f'error: {repr(exc)[:200]}'
        if not is_rerun:
            raise
    finally:
        _ACE_STATE['s2fp10226_audit'] = s10_audit
        _ACE_STATE['ultrams10226_audit'] = u10_audit
        _ACE_STATE['s2fp_audit'] = audit
        _ACE_STATE['dreams_audit'] = d_audit
        Path(work, 'ace_spec2fp_10226_audit.json').write_text(json.dumps(s10_audit, indent=2), encoding='utf-8')
        Path(work, 'ace_ultrams_10226_audit.json').write_text(json.dumps(u10_audit, indent=2), encoding='utf-8')
        print('[ace-B-10226] S2=', json.dumps(s10_audit), '| UL=', json.dumps(u10_audit), flush=True)
    return s10_audit


_ace_run_upgrade_b()
"""
    return _compress_code_cell(src, "Upgrade B: 10,226-Bit Inverse-FP (Spec2FP-10226 + UltraMS-10226, inst_id=0, bpi=-1.0)")


def _build_upgrade_f_cell() -> dict[str, Any]:
    """Upgrade F — IsomerCross-Pro Bi-Directional Physics Cross-Attention Reranker (1..5-Fold Ensemble)."""
    src = """# ===== Upgrade F: IsomerCross-Pro Bi-Directional Physics Cross-Attention Reranker =====
def _ace_run_upgrade_f(work=None):
    import json, os, time, traceback
    from pathlib import Path
    import pandas as pd

    t0 = time.time()
    work = str(work or globals().get('ROOT', '/kaggle/working'))
    cfg = ACE_CFG.get('isomercross_pro', {})
    audit = {'stage': 'upgrade_f_isomercross_pro', 'status': 'init'}
    audit_path = Path(work) / 'ace_isomercross_audit.json'
    if not cfg.get('enabled', True):
        audit['status'] = 'disabled'
        _ACE_STATE['isomercross'] = {}
        _ACE_STATE['isomercross_raw'] = {}
        _ACE_STATE['isomercross_z'] = {}
        _ACE_STATE['isomercross_audit'] = audit
        audit_path.write_text(json.dumps(audit, indent=2), encoding='utf-8')
        print('[ace-F]', json.dumps(audit), flush=True)
        return audit

    is_rerun = bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))
    ckpts = ace_infer.discover_isomercross_checkpoints(ACE_CFG['model_dir'])
    if not ckpts:
        audit['status'] = 'no_checkpoints'
        _ACE_STATE['isomercross'] = {}
        _ACE_STATE['isomercross_raw'] = {}
        _ACE_STATE['isomercross_z'] = {}
        _ACE_STATE['isomercross_audit'] = audit
        audit_path.write_text(json.dumps(audit, indent=2), encoding='utf-8')
        print('[ace-F]', json.dumps(audit), flush=True)
        return audit

    try:
        S = globals().get('_C2_E160_STATE') or {}
        fc_cands = S.get('_fc_cands_by_mid') or {}
        if not fc_cands:
            sub_df = pd.read_csv(os.path.join(work, 'submission.csv'), dtype=str, keep_default_na=False)
            col = 'smiles' if 'smiles' in sub_df.columns else 'predicted_smiles'
            cands_map = {
                str(r.molecule_id): [s.strip() for s in str(getattr(r, col)).replace(' ', ';').split(';') if s.strip()][:25]
                for r in sub_df.itertuples(index=False)
            }
        else:
            cands_map = {str(m): list(cs[:25]) for m, cs in fc_cands.items() if cs}

        if not is_rerun and len(cands_map) > 12:
            cands_map = {m: cands_map[m] for m in list(cands_map.keys())[:12]}

        comp = globals().get('COMP', None)
        if comp is not None and (Path(str(comp)) / 'test.parquet').is_file():
            test_pq = str(Path(str(comp)) / 'test.parquet')
        else:
            test_pq = str(sorted(
                [p for p in Path('/kaggle/input').rglob('test.parquet') if 'sample_submission' not in str(p)],
                key=lambda p: ('mass-spectra' not in str(p).lower(), len(str(p))),
            )[0])
        test_df = pd.read_parquet(test_pq)
        dev_str = 'cuda:0' if __import__('torch').cuda.is_available() else 'cpu'
        res = ace_infer.run_isomercross_pro(
            test_df=test_df,
            cands_by_mid=cands_map,
            ckpt_paths=ckpts,
            device=dev_str,
            apply_timstof_pos_efix=bool(cfg.get('apply_timstof_pos_efix', True)),
            score_mode=str(cfg.get('score_mode', 'zscore')),
            mol_batch_size=int(cfg.get('mol_batch_size', 8)),
        )
        _ACE_STATE['isomercross'] = res.get('scores') or {}
        _ACE_STATE['isomercross_raw'] = res.get('raw') or {}
        _ACE_STATE['isomercross_z'] = res.get('z') or {}
        audit.update(res.get('meta') or {'status': 'ok'})
        audit['wall_s'] = round(time.time() - t0, 2)
    except Exception as exc:
        traceback.print_exc()
        _ACE_STATE['isomercross'] = {}
        _ACE_STATE['isomercross_raw'] = {}
        _ACE_STATE['isomercross_z'] = {}
        audit['status'] = f'error: {repr(exc)[:200]}'
        if not is_rerun:
            raise
    finally:
        _ACE_STATE['isomercross_audit'] = audit
        audit_path.write_text(json.dumps(audit, indent=2), encoding='utf-8')
        print('[ace-F]', json.dumps(audit), flush=True)
    return audit


_ace_run_upgrade_f()
"""
    return _compress_code_cell(src, "Upgrade F: IsomerCross-Pro Bi-Directional Physics Cross-Attention Reranker")


def _build_upgrade_g_cell() -> dict[str, Any]:
    """Upgrade G — All-Polarity FIORA-PosNeg Bond-Cleavage Edge-Attention GNN (1..5-Fold Ensemble)."""
    src = """# ===== Upgrade G: All-Polarity FIORA-PosNeg Bond-Cleavage Edge-Attention GNN =====
def _ace_run_upgrade_g(work=None):
    import json, os, time, traceback
    from pathlib import Path
    import pandas as pd

    t0 = time.time()
    work = str(work or globals().get('ROOT', '/kaggle/working'))
    cfg = ACE_CFG.get('fiora_posneg', {})
    audit = {'stage': 'upgrade_g_fiora_posneg', 'status': 'init'}
    audit_path = Path(work) / 'ace_fiora_posneg_audit.json'
    if not cfg.get('enabled', True):
        audit['status'] = 'disabled'
        _ACE_STATE['fiora_posneg'] = {}
        _ACE_STATE['fiora_ent'] = {}
        _ACE_STATE['fiora_cos'] = {}
        _ACE_STATE['fiora_audit'] = audit
        audit_path.write_text(json.dumps(audit, indent=2), encoding='utf-8')
        print('[ace-G]', json.dumps(audit), flush=True)
        return audit

    is_rerun = bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))
    nb_t0 = globals().get('NB_T0', None)
    left_s = (8.75 * 3600.0 - (time.time() - float(nb_t0)) - 300.0) if isinstance(nb_t0, (int, float)) else 3600.0
    audit['session_left_s'] = round(left_s, 1)
    if is_rerun and left_s < float(cfg.get('session_min_left_s', 360.0)):
        audit['status'] = 'skipped_session_guard'
        _ACE_STATE['fiora_posneg'] = {}
        _ACE_STATE['fiora_ent'] = {}
        _ACE_STATE['fiora_cos'] = {}
        _ACE_STATE['fiora_audit'] = audit
        audit_path.write_text(json.dumps(audit, indent=2), encoding='utf-8')
        print('[ace-G]', json.dumps(audit), flush=True)
        return audit

    ckpts = ace_infer.discover_fiora_checkpoints(ACE_CFG['model_dir'])
    if not ckpts:
        audit['status'] = 'no_checkpoints'
        _ACE_STATE['fiora_posneg'] = {}
        _ACE_STATE['fiora_ent'] = {}
        _ACE_STATE['fiora_cos'] = {}
        _ACE_STATE['fiora_audit'] = audit
        audit_path.write_text(json.dumps(audit, indent=2), encoding='utf-8')
        print('[ace-G]', json.dumps(audit), flush=True)
        return audit

    try:
        S = globals().get('_C2_E160_STATE') or {}
        fc_cands = S.get('_fc_cands_by_mid') or {}
        ice_cands = S.get('_ice_cands_by_mid') or {}
        cands_map = {str(m): list(cs) for m, cs in ice_cands.items() if cs}
        if not cands_map and fc_cands:
            cands_map = {str(m): list(cs[:25]) for m, cs in fc_cands.items() if len(cs) >= 2}
        if not cands_map:
            sub_df = pd.read_csv(os.path.join(work, 'submission.csv'), dtype=str, keep_default_na=False)
            col = 'smiles' if 'smiles' in sub_df.columns else 'predicted_smiles'
            cands_map = {
                str(r.molecule_id): [s.strip() for s in str(getattr(r, col)).replace(' ', ';').split(';') if s.strip()][:25]
                for r in sub_df.itertuples(index=False)
            }
        if not is_rerun and len(cands_map) > 12:
            cands_map = {m: cands_map[m] for m in list(cands_map.keys())[:12]}

        comp = globals().get('COMP', None)
        if comp is not None and (Path(str(comp)) / 'test.parquet').is_file():
            test_pq = str(Path(str(comp)) / 'test.parquet')
        else:
            test_pq = str(sorted(
                [p for p in Path('/kaggle/input').rglob('test.parquet') if 'sample_submission' not in str(p)],
                key=lambda p: ('mass-spectra' not in str(p).lower(), len(str(p))),
            )[0])
        test_df = pd.read_parquet(test_pq)

        max_bgt = float(cfg.get('budget_s_rerun', 600.0) if is_rerun else cfg.get('budget_s_commit', 180.0))
        budget_s = min(max_bgt, max(120.0, left_s - 300.0)) if is_rerun else max_bgt

        res = ace_infer.run_fiora_posneg(
            test_df=test_df,
            cands_by_mid=cands_map,
            ckpt_paths=ckpts,
            device='cuda' if __import__('torch').cuda.is_available() else 'cpu',
            bs_max=int(cfg.get('bs_max', 64)),
            budget_s=budget_s,
            sim_mode=str(cfg.get('sim_mode', 'hybrid')),
            avg_mode=str(cfg.get('avg_mode', 'score')),
            apply_timstof_pos_efix=bool(cfg.get('apply_timstof_pos_efix', True)),
            use_multi_gpu=bool(cfg.get('use_multi_gpu', True)),
            workdir=os.path.join(work, 'ace_fiora_work'),
            chunk_mols=int(cfg.get('chunk_mols', 40)),
        )
        _ACE_STATE['fiora_posneg'] = res.get('scores') or {}
        _ACE_STATE['fiora_ent'] = res.get('entropy') or {}
        _ACE_STATE['fiora_cos'] = res.get('cosine') or {}
        audit.update(res.get('meta') or {'status': 'ok'})
        audit['wall_s'] = round(time.time() - t0, 2)
    except Exception as exc:
        traceback.print_exc()
        _ACE_STATE['fiora_posneg'] = {}
        _ACE_STATE['fiora_ent'] = {}
        _ACE_STATE['fiora_cos'] = {}
        audit['status'] = f'error: {repr(exc)[:200]}'
        if not is_rerun:
            raise
    finally:
        _ACE_STATE['fiora_audit'] = audit
        audit_path.write_text(json.dumps(audit, indent=2), encoding='utf-8')
        print('[ace-G]', json.dumps({k: v for k, v in audit.items() if k != 'shards'}), flush=True)
    return audit


_ace_run_upgrade_g()
"""
    return _compress_code_cell(src, "Upgrade G: All-Polarity FIORA-PosNeg Bond-Cleavage Edge-Attention GNN (1..5-Fold)")


def _build_upgrade_c1_cell() -> dict[str, Any]:
    """Cell 41: Upgrade C1 — Upgraded All-Polarity Same-Formula Isomer Fusion (Ranks 2-25, KEEP1, BEFORE STRAT)."""
    src = """# ===== Upgrade C1: Upgraded All-Polarity Isomer Fusion (Ranks 2-25, KEEP1, BEFORE STRAT) =====
def _ace_run_upgrade_c1(work=None):
    import json, math, os, re, shutil, sys, time, traceback
    from pathlib import Path
    import pandas as pd

    t0 = time.time()
    work = str(work or globals().get('ROOT', '/kaggle/working'))
    cfg = ACE_CFG.get('fusion', {})
    audit = {
        'stage': 'upgrade_c1_all_polarity_fusion',
        'status': 'init',
        'n_pos_ice_gl': 0,
        'n_pos_one_sim': 0,
        'n_blind_with_both': 0,
        'n_blind_with_glpn': 0,
        'n_blind_with_icepn': 0,
        'n_blind_no_glpn': 0,
        'n_with_fiora': 0,
        'n_with_isomercross': 0,
        'n_with_dreams': 0,
        'n_with_s2fp': 0,
        'n_changed_vs_e160': 0,
        'n_r1_changed': 0,
    }
    if not cfg.get('enabled', True):
        audit['status'] = 'disabled'
        print('[ace-C1]', json.dumps(audit), flush=True)
        return audit

    is_rerun = bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))
    glpn_out = _ACE_STATE.get('gl_posneg') or {}
    icepn_out = _ACE_STATE.get('ice_posneg') or {}
    fiora_out = _ACE_STATE.get('fiora_posneg') or {}
    s10_ch = str(ACE_CFG.get('spec2fp_10226', {}).get('channel', 'fused'))
    s10_out = _ACE_STATE.get(f's2fp10226_{s10_ch}') or _ACE_STATE.get('s2fp10226_fused') or {}
    s10_bz_out = _ACE_STATE.get('s2fp10226_bz') or {}
    u10_ch = str(ACE_CFG.get('ultrams_10226', {}).get('channel', 'fused'))
    u10_out = _ACE_STATE.get(f'ultrams10226_{u10_ch}') or _ACE_STATE.get('ultrams10226_fused') or {}
    u10_bz_out = _ACE_STATE.get('ultrams10226_bz') or {}
    s2fp_ch = str(ACE_CFG.get('spec2fp_pro', {}).get('channel', 'fused'))
    s2fp_out = _ACE_STATE.get(f's2fp_{s2fp_ch}') or _ACE_STATE.get('s2fp_fused') or {}
    dreams_ch = str(ACE_CFG.get('dreams_fp_pro', {}).get('channel', 'cos'))
    dreams_out = _ACE_STATE.get(f'dreams_{dreams_ch}') or _ACE_STATE.get('dreams_cos') or {}
    icx_out = _ACE_STATE.get('isomercross') or {}
    mol_mass_map = _ACE_STATE.get('mol_mass') or {}
    mol_ha_map = _ACE_STATE.get('mol_heavy_atoms') or {}
    high_mass_da = float(cfg.get('high_mass_da', 550.0))

    if not any((glpn_out, icepn_out, fiora_out, s10_out, u10_out, s2fp_out, dreams_out, icx_out)):
        audit['status'] = 'skipped_no_new_signals'
        print('[ace-C1]', json.dumps(audit), flush=True)
        return audit

    S = globals().get('_C2_E160_STATE') or {}
    fc_cands = S.get('_fc_cands_by_mid')
    fms_by_mid = S.get('_fms_by_mid')
    seps_by_mid = S.get('_seps_by_mid') or {}
    ice_cands = S.get('_ice_cands_by_mid') or {}
    gl_pkg = S.get('_gl_pkg')

    if not isinstance(fc_cands, dict) or not isinstance(fms_by_mid, dict):
        audit['status'] = 'skipped_missing_e160_state'
        print('[ace-C1]', json.dumps(audit), flush=True)
        return audit

    try:
        if gl_pkg and gl_pkg not in sys.path:
            sys.path.insert(0, gl_pkg)
        import gl_fuse as _gl_fuse

        sub_path = Path(work) / 'submission.csv'
        sub_cur = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
        col = 'smiles' if 'smiles' in sub_cur.columns else 'predicted_smiles'

        ice_out = S.get('_ice_out') or {}
        gl_out = S.get('_gl_out') or {}
        e160_cov_mids = set(str(x) for x in (S.get('_e160_covered_mids') or ()))
        v10_out = S.get('_v10_out') or {}
        v9_out = S.get('_v9_out') or {}
        cp_out = S.get('_cp_out') or {}
        v11_out = S.get('_v11_out') or {}

        keep1 = bool(cfg.get('keep1', True))
        min_cov = int(cfg.get('min_covered', 2))
        unit_var = bool(cfg.get('unit_var_composite', False))
        alpha_pos = float(cfg.get('alpha_pos', 1.00))
        alpha_pos_one = float(cfg.get('alpha_pos_one', alpha_pos))
        alpha_blind = float(cfg.get('alpha_blind', 1.00))
        audit['unit_var_composite'] = unit_var
        audit['alphas'] = {'pos': alpha_pos, 'pos_one': alpha_pos_one, 'blind': alpha_blind}
        audit['n_e160_covered_mids'] = len(e160_cov_mids)
        raw_comp_stds = []

        def _clean_val(v):
            try:
                return float(v) if v is not None and math.isfinite(float(v)) else None
            except (TypeError, ValueError):
                return None

        def _z_ddof1(vals):
            ok = [v is not None for v in vals]
            xs = [v for v, o in zip(vals, ok) if o]
            n = len(xs)
            if n < 2:
                return [0.0] * len(vals)
            mu = sum(xs) / n
            sd = math.sqrt(sum((x - mu) ** 2 for x in xs) / (n - 1))
            if not sd > 0.0:
                return [0.0] * len(vals)
            return [((v - mu) / sd) if o else 0.0 for v, o in zip(vals, ok)]

        def _build_unit_var_composite(smis, formulas, score_dicts, lams, min_covered=2):
            comp = {}
            groups = {}
            for i in range(len(smis)):
                groups.setdefault(formulas[i], []).append(i)
            g_stds = []
            for _f, idx in groups.items():
                if len(idx) < 2:
                    continue
                cols = []
                for d, lam in zip(score_dicts, lams):
                    v = [_clean_val(d.get(smis[i])) for i in idx]
                    cols.append((v, float(lam), sum(x is not None for x in v)))
                if not any(c >= max(2, min_covered) for _, _, c in cols):
                    continue
                raw = [0.0] * len(idx)
                for v, lam, c in cols:
                    if c >= 2:
                        zi = _z_ddof1(v)
                        for k in range(len(idx)):
                            raw[k] += lam * zi[k]
                n_g = len(idx)
                mu = sum(raw) / n_g
                sd = math.sqrt(sum((x - mu) ** 2 for x in raw) / (n_g - 1))
                g_stds.append(sd)
                if sd > 1e-8:
                    stdized = [(x - mu) / sd for x in raw]
                else:
                    stdized = [0.0] * n_g
                for k, i_pos in enumerate(idx):
                    comp[smis[i_pos]] = stdized[k]
            return comp, g_stds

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

            d_ice = ice_out.get(mid) or {}
            d_gl = gl_out.get(mid) or {}
            d_glpn = glpn_out.get(mid) or {}
            d_icepn = icepn_out.get(mid) or {}
            d_fiora = fiora_out.get(mid) or {}
            m_da = mol_mass_map.get(mid)
            ha_m = mol_ha_map.get(mid, 0)
            is_hm = bool(m_da is not None and float(m_da) > high_mass_da)
            # Audit Fix #4: On >550 Da molecules, anchor 10,226 retrieval strictly on calibrated b @ z (zero COS noise)
            d_s10 = (s10_bz_out.get(mid) or s10_out.get(mid) or {}) if is_hm else (s10_out.get(mid) or {})
            d_u10 = (u10_bz_out.get(mid) or u10_out.get(mid) or {}) if is_hm else (u10_out.get(mid) or {})
            d_s2fp = s2fp_out.get(mid) or {}
            d_dreams = dreams_out.get(mid) or {}
            d_icx = icx_out.get(mid) or {}
            d_v10 = v10_out.get(mid) or {}
            d_v9 = v9_out.get(mid) or {}
            d_cp = cp_out.get(mid) or {}
            d_v11 = v11_out.get(mid) or {}

            has_i = any(v is not None for v in d_ice.values())
            has_g = any(v is not None for v in d_gl.values())
            is_cov_e160 = mid in e160_cov_mids
            pool_smis = top25[1:] if (keep1 and len(top25) > 2) else top25
            has_glpn = _has_cov(d_glpn, pool_smis)
            has_icepn = _has_cov(d_icepn, pool_smis)
            if _has_cov(d_fiora, pool_smis):
                audit['n_with_fiora'] += 1
            if _has_cov(d_icx, pool_smis):
                audit['n_with_isomercross'] += 1
            if _has_cov(d_dreams, pool_smis):
                audit['n_with_dreams'] += 1
            if _has_cov(d_s10, pool_smis) or _has_cov(d_s2fp, pool_smis):
                audit['n_with_s2fp'] += 1

            if (has_i and has_g) or is_cov_e160:
                wmap = cfg['pos_ice_gl']
                dmap = {
                    'ice': d_ice, 'gl_orig': d_gl, 'gl_posneg': d_glpn, 'ice_posneg': d_icepn,
                    'fiora_posneg': d_fiora,
                    'v10': d_v10, 'v9': d_v9, 'cp': d_cp, 'v11': d_v11,
                    's2fp_10226': d_s10, 'ultrams_10226': d_u10,
                    's2fp': d_s2fp, 'dreams': d_dreams, 'isomercross': d_icx,
                }
                alpha_m = alpha_pos
                audit['n_pos_ice_gl'] += 1
            elif has_i or has_g:
                wmap = cfg['pos_one_sim']
                dmap = {
                    'ice_or_gl': (d_ice if has_i else d_gl), 'gl_posneg': d_glpn, 'ice_posneg': d_icepn,
                    'fiora_posneg': d_fiora,
                    'v10': d_v10, 'v9': d_v9, 'cp': d_cp, 'v11': d_v11,
                    's2fp_10226': d_s10, 'ultrams_10226': d_u10,
                    's2fp': d_s2fp, 'dreams': d_dreams, 'isomercross': d_icx,
                }
                alpha_m = alpha_pos_one
                audit['n_pos_one_sim'] += 1
            elif has_glpn and has_icepn and ('blind_with_both' in cfg):
                wmap = cfg['blind_with_both']
                dmap = {
                    'gl_posneg': d_glpn, 'ice_posneg': d_icepn, 'fiora_posneg': d_fiora,
                    'v10': d_v10, 'v9': d_v9, 'cp': d_cp, 'v11': d_v11,
                    's2fp_10226': d_s10, 'ultrams_10226': d_u10,
                    's2fp': d_s2fp, 'dreams': d_dreams, 'isomercross': d_icx,
                }
                alpha_m = alpha_blind
                audit['n_blind_with_both'] += 1
            elif has_glpn:
                wmap = cfg['blind_with_glpn']
                dmap = {
                    'gl_posneg': d_glpn, 'fiora_posneg': d_fiora,
                    'v10': d_v10, 'v9': d_v9, 'cp': d_cp, 'v11': d_v11,
                    's2fp_10226': d_s10, 'ultrams_10226': d_u10,
                    's2fp': d_s2fp, 'dreams': d_dreams, 'isomercross': d_icx,
                }
                alpha_m = alpha_blind
                audit['n_blind_with_glpn'] += 1
            elif has_icepn and ('blind_with_icepn' in cfg or 'blind_with_both' in cfg):
                wmap = cfg.get('blind_with_icepn') or cfg['blind_with_both']
                dmap = {
                    'ice_posneg': d_icepn, 'fiora_posneg': d_fiora,
                    'v10': d_v10, 'v9': d_v9, 'cp': d_cp, 'v11': d_v11,
                    's2fp_10226': d_s10, 'ultrams_10226': d_u10,
                    's2fp': d_s2fp, 'dreams': d_dreams, 'isomercross': d_icx,
                }
                alpha_m = alpha_blind
                audit['n_blind_with_icepn'] += 1
            else:
                wmap = cfg.get('blind_no_fwd') or cfg['blind_no_glpn']
                dmap = {
                    'fiora_posneg': d_fiora,
                    'v10': d_v10, 'v9': d_v9, 'cp': d_cp, 'v11': d_v11,
                    's2fp_10226': d_s10, 'ultrams_10226': d_u10,
                    's2fp': d_s2fp, 'dreams': d_dreams, 'isomercross': d_icx,
                }
                alpha_m = alpha_blind
                audit['n_blind_no_glpn'] += 1

            # Audit Fix #4: Mass-aware (>550 Da) & heavy-atom (>64 / >100) weight routing
            if globals().get('ace_v5_ext') is not None and (is_hm or ha_m > 64):
                wmap = ace_v5_ext.adjust_fusion_weights_for_mass(
                    wmap, neutral_mass=m_da, max_heavy_atoms=ha_m, high_mass_da=high_mass_da
                )
                audit['n_high_mass_routed'] = audit.get('n_high_mass_routed', 0) + 1

            sdicts, lams = _select_active(wmap, dmap, pool_smis)
            if not sdicts:
                new_preds.append(cur_str)
                continue

            if keep1 and len(top25) > 2:
                rest = top25[1:]
                if unit_var:
                    comp_d, g_stds = _build_unit_var_composite(rest, fms[1:], sdicts, lams, min_covered=min_cov)
                    raw_comp_stds.extend(g_stds)
                    if comp_d:
                        order = _gl_fuse.rerank_multi(
                            rest, None, [1.0 / (i + 2) for i in range(len(rest))], fms[1:],
                            [comp_d], [alpha_m], top_n=len(rest), min_covered=min_cov,
                        )
                    else:
                        order = list(range(len(rest)))
                else:
                    lams_use = lams if abs(alpha_m - 1.0) <= 1e-12 else [w * alpha_m for w in lams]
                    order = _gl_fuse.rerank_multi(
                        rest, None, [1.0 / (i + 2) for i in range(len(rest))], fms[1:],
                        sdicts, lams_use, top_n=len(rest), min_covered=min_cov,
                    )
                reord = [top25[0]] + [rest[i] for i in order]
                assert reord[0] == top25[0]
            else:
                if unit_var:
                    comp_d, g_stds = _build_unit_var_composite(top25, fms, sdicts, lams, min_covered=min_cov)
                    raw_comp_stds.extend(g_stds)
                    if comp_d:
                        order = _gl_fuse.rerank_multi(
                            top25, None, [1.0 / (i + 1) for i in range(len(top25))], fms,
                            [comp_d], [alpha_m], top_n=len(top25), min_covered=min_cov,
                        )
                    else:
                        order = list(range(len(top25)))
                else:
                    lams_use = lams if abs(alpha_m - 1.0) <= 1e-12 else [w * alpha_m for w in lams]
                    order = _gl_fuse.rerank_multi(
                        top25, None, [1.0 / (i + 1) for i in range(len(top25))], fms,
                        sdicts, lams_use, top_n=len(top25), min_covered=min_cov,
                    )
                reord = [top25[i] for i in order]

            assert len(reord) == len(top25) and sorted(reord) == sorted(top25)
            new_str = sep.join(reord + cands[25:])
            if new_str != cur_str:
                audit['n_changed_vs_e160'] += 1
                if reord[0] != cur_str.split(sep)[0]:
                    audit['n_r1_changed'] += 1
            new_preds.append(new_str)

        if raw_comp_stds:
            s_sorted = sorted(raw_comp_stds)
            audit['median_raw_composite_std'] = round(float(s_sorted[len(s_sorted) // 2]), 4)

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
        print('[ace-C1]', json.dumps(audit), flush=True)
    return audit


_ace_run_upgrade_c1()
"""
    return _compress_code_cell(src, "Upgrade C1: All-Polarity Isomer Fusion (Ranks 2-25, KEEP1, BEFORE STRAT)")


def _build_upgrade_c2_cell() -> dict[str, Any]:
    """Cell 44: Upgrade C2 — Upgraded Neural + Forward-Physics Rank-1 Swap (AFTER STRAT)."""
    src = """# ===== Upgrade C2: Upgraded Neural + Forward-Physics Rank-1 Swap (AFTER STRAT) =====
# Upgrades sanpier-0531 Cell 41 cleanly:
#   - On ICE-blind lists (negative mode, Na/K, unsimulable adducts): combines V10, V9, CP, V11
#     with all-polarity GLACIER-PosNeg and Spec2FP-Pro using CV-verified consensus rules.
#   - Optional ICE-covered non-library swap (strictly OFF by default until CV-verified).
#   - Preserves 100% of sanpier-0531 safety invariants: lib_max < 0.825 guard, same-formula
#     distinct tautomer-canonical InChIKey-14 check, multiset identity assertion, dry-run in
#     commit mode, and zero-change fallback on any error or timeout.
import collections as _c2c, json as _c2j, math as _c2m, os as _c2o, time as _c2t, traceback as _c2tb
import numpy as _c2np
import pandas as _c2pd

_C2_BAD = frozenset(('', 'C', 'CC', 'CCC'))
_C2_BASE4 = ('_v10_out', '_v9_out', '_cp_out', '_v11_out')
_C2_LAMS_A = (0.48, 0.22, 0.16, 0.14)  # exact sanpier-0531 Cell 41 arm-a secondary tie-break weights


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
    # Molecules where Stage 7 ExtLib changed Rank 1 (submission_pre_apex_extlib.csv != submission_pre_uniq.csv).
    pre = _c2_lists(_c2o.path.join(work, 'submission_pre_apex_extlib.csv'))
    post = _c2_lists(_c2o.path.join(work, 'submission_pre_uniq.csv'))
    if not pre or not post:
        return set()
    hits = set()
    for m, lp in pre.items():
        lq = post.get(m)
        if lp and lq and lp[0] != lq[0]:
            hits.add(str(m))
    return hits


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


def _ace_c2_is_covered_mid(mid, S):
    cov_set = S.get('_e160_covered_mids')
    if isinstance(cov_set, (set, list, tuple)) and len(cov_set) > 0:
        return str(mid) in cov_set
    di = (S.get('_ice_out') or {}).get(mid) or {}
    dg = (S.get('_gl_out') or {}).get(mid) or {}
    return any(v is not None for v in di.values()) or any(v is not None for v in dg.values())


def _ace_c2_select_blind_sanpier_verbatim(final, S, lib, guard, formula, key, deadline, extlib_hits=None):
    # Exact sanpier-0531 Cell 41 arm-a blind Rank-1 swap (strict 4/4 base4, zero external veto).
    N4_all = [S.get(n) or {} for n in _C2_BASE4]
    st, out = _c2c.Counter(), []
    for mid, L0 in final.items():
        if _c2t.time() > deadline:
            raise _C2Abort('time guard in blind swap')
        L = list(dict.fromkeys(L0[:25]))
        if len(L) < 2 or L[0] in _C2_BAD:
            continue
        if _ace_c2_is_covered_mid(mid, S):
            continue
        if extlib_hits and mid in extlib_hits:
            st['extlib_guarded'] += 1
            continue
        st['lists'] += 1
        if guard is not None and lib.get(mid, 0.0) >= guard:
            st['lib_guarded'] += 1
            continue
        N4 = [d.get(mid) or {} for d in N4_all]
        if not all(N4):
            st['neural_missing'] += 1
            continue
        lead = L[0]
        fl = formula(lead)
        same = [s for s in L[1:] if s not in _C2_BAD and fl and formula(s) == fl]
        if not same:
            st['no_isomer'] += 1
            continue
        st['with_isomer'] += 1
        Z4 = [_c2_z(L, d) for d in N4]
        rl = [_c2_f(d.get(lead)) for d in N4]
        if not all(_c2m.isfinite(x) for x in rl):
            st['leader_unscored'] += 1
            continue
        cands = []
        for c in same:
            rc = [_c2_f(d.get(c)) for d in N4]
            if not all(_c2m.isfinite(x) for x in rc) or not all(x > y for x, y in zip(rc, rl)):
                continue
            agreed = min(z[c] - z[lead] for z in Z4)
            fused = sum(
                l * ((z[c] if _c2m.isfinite(z[c]) else 0.0) - (z[lead] if _c2m.isfinite(z[lead]) else 0.0))
                for l, z in zip(_C2_LAMS_A, Z4)
            )
            if not (_c2m.isfinite(agreed) and _c2m.isfinite(fused)):
                continue
            dz4 = {
                'v10': Z4[0][c] - Z4[0][lead],
                'v9': Z4[1][c] - Z4[1][lead],
                'cp': Z4[2][c] - Z4[2][lead],
                'v11': Z4[3][c] - Z4[3][lead],
            }
            cands.append(((agreed, fused), c, dz4))
        if not cands:
            st['no_agreement'] += 1
            continue
        kl = key(lead)
        if kl is None:
            st['leader_key_none'] += 1
            continue
        cands.sort(key=lambda t: (-t[0][0], -t[0][1], L.index(t[1])))
        pick = next(((m, c, dzs) for m, c, dzs in cands if key(c) is not None and key(c) != kl), None)
        if pick is None:
            st['same_key_only'] += 1
            continue
        (m1, m2), c, dzs = pick
        st['eligible'] += 1
        out.append(dict(
            mid=mid, lead=lead, chal=c, rank=L.index(c) + 1,
            metric=round(m1, 6), second=round(m2, 6),
            n_agree=4, n_avail=4,
            lib=round(lib.get(mid, 0.0), 4), branch='blind',
            dz={k: round(v, 4) for k, v in dzs.items()},
        ))
    out.sort(key=lambda e: (-e['metric'], -e['second'], e['mid']))
    return out, st


def _ace_c2_select_blind(final, S, ace_state, lib, guard, formula, key, cfg, deadline, extlib_hits=None, weak_mids=None):
    blind_rule = str(cfg.get('blind_rule') or cfg.get('blind_consensus_mode', 'sanpier_verbatim'))
    if blind_rule == 'sanpier_verbatim':
        return _ace_c2_select_blind_sanpier_verbatim(final, S, lib, guard, formula, key, deadline, extlib_hits=extlib_hits)

    if blind_rule == 'sanpier_plus_additive':
        sp_out, sp_st = _ace_c2_select_blind_sanpier_verbatim(final, S, lib, guard, formula, key, deadline, extlib_hits=extlib_hits)
        cap_sp = int(cfg.get('cap_sanpier_blind', 15))
        sp_keep = sp_out[:cap_sp]
        sp_mids = {e['mid'] for e in sp_keep}

        N4_all = [S.get(n) or {} for n in _C2_BASE4]
        ice, gl = S.get('_ice_out') or {}, S.get('_gl_out') or {}
        glpn_all = ace_state.get('gl_posneg') or {}
        fiora_all = ace_state.get('fiora_posneg') or {}
        icepn_all = ace_state.get('ice_posneg') or {}
        icx_all = ace_state.get('isomercross') or {}
        req_glpn = float(cfg.get('additive_glpn_min_z', 0.50))
        req_fiora = float(cfg.get('additive_fiora_min_z', 0.50))
        req_use_fiora = bool(cfg.get('additive_require_fiora', bool(fiora_all)))
        req_icepn = float(cfg.get('additive_icepn_min_z', 0.50))
        req_icx = float(cfg.get('additive_icx_min_z', 0.25))
        req_b4 = int(cfg.get('additive_min_base4', 3))

        add_out = []
        for mid, L0 in final.items():
            if _c2t.time() > deadline:
                raise _C2Abort('time guard in blind additive swap')
            if mid in sp_mids:
                continue
            L = list(dict.fromkeys(L0[:25]))
            if len(L) < 2 or L[0] in _C2_BAD:
                continue
            if _ace_c2_is_covered_mid(mid, S):
                continue
            if guard is not None and lib.get(mid, 0.0) >= guard:
                continue
            if weak_mids and mid in weak_mids:
                sp_st['additive_weak_guarded'] += 1
                continue
            if extlib_hits and mid in extlib_hits:
                sp_st['additive_extlib_guarded'] += 1
                continue
            N4 = [d.get(mid) or {} for d in N4_all]
            d_glpn = glpn_all.get(mid) or {}
            d_fiora = fiora_all.get(mid) or {}
            d_icepn = icepn_all.get(mid) or {}
            d_icx = icx_all.get(mid) or {}
            if not all(N4) or not d_glpn or not d_icepn or not d_icx:
                continue
            if req_use_fiora and not d_fiora:
                continue
            lead = L[0]
            fl = formula(lead)
            same = [s for s in L[1:] if s not in _C2_BAD and fl and formula(s) == fl]
            if not same:
                continue
            Z_map = {
                'v10': _c2_z(L, N4[0]), 'v9': _c2_z(L, N4[1]),
                'cp': _c2_z(L, N4[2]), 'v11': _c2_z(L, N4[3]),
                'gl_posneg': _c2_z(L, d_glpn),
                'ice_posneg': _c2_z(L, d_icepn),
                'isomercross': _c2_z(L, d_icx),
            }
            if d_fiora:
                Z_map['fiora_posneg'] = _c2_z(L, d_fiora)
            cands = []
            for c in same:
                dzs = {}
                ok_fin = True
                for nm, zm in Z_map.items():
                    vc, vl = zm.get(c, _c2m.nan), zm.get(lead, _c2m.nan)
                    if not (_c2m.isfinite(vc) and _c2m.isfinite(vl)):
                        ok_fin = False
                        break
                    dzs[nm] = vc - vl
                if not ok_fin:
                    continue
                n_b4 = sum(1 for nm in ('v10', 'v9', 'cp', 'v11') if dzs[nm] > 0.0)
                ok_fi = (not req_use_fiora) or (('fiora_posneg' in dzs) and (dzs['fiora_posneg'] >= req_fiora))
                if (
                    dzs['gl_posneg'] >= req_glpn
                    and ok_fi
                    and dzs['ice_posneg'] >= req_icepn
                    and dzs['isomercross'] > req_icx
                    and n_b4 >= req_b4
                ):
                    phys_vals = [dzs['gl_posneg'], dzs['ice_posneg']]
                    if 'fiora_posneg' in dzs:
                        phys_vals.append(dzs['fiora_posneg'])
                    m1 = min(phys_vals)
                    m2 = float(_c2np.mean(list(dzs.values())))
                    cands.append(((m1, m2), c, dzs))
            if not cands:
                continue
            kl = key(lead)
            if kl is None:
                continue
            cands.sort(key=lambda t: (-t[0][0], -t[0][1], L.index(t[1])))
            pick = next(((m, c, dzs) for m, c, dzs in cands if key(c) is not None and key(c) != kl), None)
            if pick is None:
                continue
            (m1, m2), c, dzs = pick
            sp_st['additive_eligible'] += 1
            add_out.append(dict(
                mid=mid, lead=lead, chal=c, rank=L.index(c) + 1,
                metric=round(m1, 6), second=round(m2, 6),
                n_agree=sum(1 for x in dzs.values() if x > 0.0), n_avail=len(dzs),
                lib=round(lib.get(mid, 0.0), 4), branch='blind_additive',
                dz={k: round(v, 4) for k, v in dzs.items()},
            ))
        add_out.sort(key=lambda e: (-e['metric'], -e['second'], e['mid']))
        return sp_keep + add_out, sp_st

    N4_all = [S.get(n) or {} for n in _C2_BASE4]
    ice, gl = S.get('_ice_out') or {}, S.get('_gl_out') or {}
    glpn_all = (ace_state.get('gl_posneg') or {}) if cfg.get('blind_use_gl_posneg', True) else {}
    fiora_all = (ace_state.get('fiora_posneg') or {}) if cfg.get('blind_use_fiora_posneg', True) else {}
    icepn_all = (ace_state.get('ice_posneg') or {}) if cfg.get('blind_use_ice_posneg', True) else {}
    s2fp_ch = str(ACE_CFG.get('spec2fp_pro', {}).get('channel', 'fused'))
    s2fp_all = (ace_state.get(f's2fp_{s2fp_ch}') or ace_state.get('s2fp_fused') or {}) if cfg.get('blind_use_s2fp', True) else {}
    dreams_ch = str(ACE_CFG.get('dreams_fp_pro', {}).get('channel', 'cos'))
    dreams_all = (ace_state.get(f'dreams_{dreams_ch}') or ace_state.get('dreams_cos') or {}) if cfg.get('blind_use_dreams', False) else {}
    icx_all = (ace_state.get('isomercross') or {}) if cfg.get('blind_use_isomercross', False) else {}

    mode = blind_rule
    min_agree = int(cfg.get('blind_min_agree', 5))
    other_min_agree = int(cfg.get('blind_other_min_agree', 4))
    veto_min_z = float(cfg.get('blind_veto_min_z', 0.0))
    icepn_veto_min_z = float(cfg.get('blind_icepn_veto_min_z', -0.10))
    icx_veto_min_z = float(cfg.get('blind_icx_veto_min_z', -1e9))
    glpn_min_m = float(cfg.get('blind_glpn_min_margin', 0.10))
    icepn_min_m = float(cfg.get('blind_icepn_min_margin', 0.05))
    min_margin = float(cfg.get('blind_min_margin', 0.0))
    rank_by = str(cfg.get('blind_rank_by', 'fused_margin'))
    wcfg = cfg.get('blind_weights') or {
        'gl_posneg': 0.30, 'ice_posneg': 0.22, 's2fp': 0.12,
        'v10': 0.16, 'v9': 0.07, 'cp': 0.07, 'v11': 0.06,
    }

    st, out = _c2c.Counter(), []
    for mid, L0 in final.items():
        if _c2t.time() > deadline:
            raise _C2Abort('time guard in blind swap')
        L = list(dict.fromkeys(L0[:25]))
        if len(L) < 2 or L[0] in _C2_BAD:
            continue
        if _ace_c2_is_covered_mid(mid, S):
            continue
        st['lists'] += 1
        if guard is not None and lib.get(mid, 0.0) >= guard:
            st['lib_guarded'] += 1
            continue
        N4 = [d.get(mid) or {} for d in N4_all]
        if not all(N4):
            st['neural_missing'] += 1
            continue
        lead = L[0]
        fl = formula(lead)
        same = [s for s in L[1:] if s not in _C2_BAD and fl and formula(s) == fl]
        if not same:
            st['no_isomer'] += 1
            continue
        st['with_isomer'] += 1

        d_glpn = glpn_all.get(mid) or {}
        d_fiora = fiora_all.get(mid) or {}
        d_icepn = icepn_all.get(mid) or {}
        d_s2fp = s2fp_all.get(mid) or {}
        d_dreams = dreams_all.get(mid) or {}
        d_icx = icx_all.get(mid) or {}
        Z_map = {
            'v10': _c2_z(L, N4[0]),
            'v9': _c2_z(L, N4[1]),
            'cp': _c2_z(L, N4[2]),
            'v11': _c2_z(L, N4[3]),
            'gl_posneg': _c2_z(L, d_glpn) if d_glpn else {},
            'fiora_posneg': _c2_z(L, d_fiora) if d_fiora else {},
            'ice_posneg': _c2_z(L, d_icepn) if d_icepn else {},
            's2fp': _c2_z(L, d_s2fp) if d_s2fp else {},
            'dreams': _c2_z(L, d_dreams) if d_dreams else {},
            'isomercross': _c2_z(L, d_icx) if d_icx else {},
        }
        rl = [_c2_f(d.get(lead)) for d in N4]
        if not all(_c2m.isfinite(x) for x in rl):
            st['leader_unscored'] += 1
            continue

        cands = []
        for c in same:
            rc = [_c2_f(d.get(c)) for d in N4]
            if not all(_c2m.isfinite(x) for x in rc):
                continue
            dz_base4 = [Z_map[nm][c] - Z_map[nm][lead] for nm in ('v10', 'v9', 'cp', 'v11')]
            if not all(_c2m.isfinite(x) for x in dz_base4):
                continue

            dz_all = {'v10': dz_base4[0], 'v9': dz_base4[1], 'cp': dz_base4[2], 'v11': dz_base4[3]}
            for extra in ('gl_posneg', 'fiora_posneg', 'ice_posneg', 's2fp', 'dreams', 'isomercross'):
                zm = Z_map[extra]
                if zm and _c2m.isfinite(zm.get(c, _c2m.nan)) and _c2m.isfinite(zm.get(lead, _c2m.nan)):
                    dz_all[extra] = zm[c] - zm[lead]

            n_base4_pos = sum(1 for x in dz_base4 if x > 0.0)
            n_tot_avail = len(dz_all)
            n_tot_pos = sum(1 for x in dz_all.values() if x > 0.0)

            ok = False
            if mode == 'all_agree':
                ok = (n_tot_pos == n_tot_avail)
            elif mode == 'k_of_n':
                req = min(min_agree, n_tot_avail)
                ok = (n_tot_pos >= req)
                if ok and 'gl_posneg' in dz_all and dz_all['gl_posneg'] < glpn_min_m:
                    ok = False
            elif mode == 'dual_fwd_or_base4_veto':
                other_keys = [nm for nm in ('s2fp', 'dreams', 'isomercross', 'v10', 'v9', 'cp', 'v11') if nm in dz_all]
                n_other_pos = sum(1 for nm in other_keys if dz_all[nm] > 0.0)
                req_other = min(other_min_agree, len(other_keys))
                if 'gl_posneg' in dz_all and 'ice_posneg' in dz_all:
                    ok_dual = (
                        (dz_all['gl_posneg'] >= glpn_min_m)
                        and (dz_all['ice_posneg'] >= icepn_min_m)
                        and (n_other_pos >= req_other)
                        and (('isomercross' not in dz_all) or (dz_all['isomercross'] >= icx_veto_min_z))
                    )
                    ok_b4 = (
                        (n_base4_pos == 4)
                        and (dz_all['gl_posneg'] > veto_min_z)
                        and (dz_all['ice_posneg'] > icepn_veto_min_z)
                        and (('isomercross' not in dz_all) or (dz_all['isomercross'] >= icx_veto_min_z))
                    )
                    ok = ok_dual or ok_b4
                elif 'gl_posneg' in dz_all:
                    ok_glpn = (
                        (dz_all['gl_posneg'] >= glpn_min_m)
                        and (n_other_pos >= req_other)
                        and (('isomercross' not in dz_all) or (dz_all['isomercross'] >= icx_veto_min_z))
                    )
                    ok_b4 = (
                        (n_base4_pos == 4)
                        and (dz_all['gl_posneg'] > veto_min_z)
                        and (('isomercross' not in dz_all) or (dz_all['isomercross'] >= icx_veto_min_z))
                    )
                    ok = ok_glpn or ok_b4
                elif 'ice_posneg' in dz_all:
                    ok_icepn = (
                        (dz_all['ice_posneg'] >= icepn_min_m)
                        and (n_other_pos >= req_other)
                        and (('isomercross' not in dz_all) or (dz_all['isomercross'] >= icx_veto_min_z))
                    )
                    ok_b4 = (
                        (n_base4_pos == 4)
                        and (dz_all['ice_posneg'] > veto_min_z)
                        and (('isomercross' not in dz_all) or (dz_all['isomercross'] >= icx_veto_min_z))
                    )
                    ok = ok_icepn or ok_b4
                else:
                    ok = (
                        (n_base4_pos == 4)
                        and (('s2fp' not in dz_all) or (dz_all['s2fp'] >= veto_min_z))
                        and (('isomercross' not in dz_all) or (dz_all['isomercross'] >= icx_veto_min_z))
                    )
            elif mode == 'glpn_or_base4_veto':
                if 'gl_posneg' in dz_all:
                    other_keys = [nm for nm in ('s2fp', 'dreams', 'isomercross', 'v10', 'v9', 'cp', 'v11') if nm in dz_all]
                    n_other_pos = sum(1 for nm in other_keys if dz_all[nm] > 0.0)
                    req_other = min(other_min_agree, len(other_keys))
                    ok_glpn = (dz_all['gl_posneg'] >= glpn_min_m) and (n_other_pos >= req_other)
                    ok_b4 = (n_base4_pos == 4) and (dz_all['gl_posneg'] > veto_min_z)
                    ok = ok_glpn or ok_b4
                else:
                    ok = (n_base4_pos == 4) and (('s2fp' not in dz_all) or (dz_all['s2fp'] >= veto_min_z))
            else:  # 'base4_veto' (default: strict 4/4 base agreement + optional physics veto)
                ok = (n_base4_pos == 4)
                if ok:
                    for extra in ('gl_posneg', 'fiora_posneg', 'ice_posneg', 's2fp', 'dreams', 'isomercross'):
                        if extra in dz_all and dz_all[extra] < veto_min_z:
                            ok = False
                            break
            if not ok:
                continue

            min_m = min(dz_all.values())
            w_num, w_den = 0.0, 0.0
            for nm, dz in dz_all.items():
                ww = float(wcfg.get(nm, 0.0))
                if ww > 0.0:
                    w_num += ww * dz
                    w_den += ww
            fused_m = (w_num / w_den) if w_den > 0.0 else min_m

            primary = fused_m if rank_by == 'fused_margin' else min_m
            secondary = min_m if rank_by == 'fused_margin' else fused_m
            if primary < min_margin:
                continue
            cands.append(((primary, secondary), c, dict(dz_all)))

        if not cands:
            st['no_agreement'] += 1
            continue
        kl = key(lead)
        if kl is None:
            st['leader_key_none'] += 1
            continue
        cands.sort(key=lambda t: (-t[0][0], -t[0][1], L.index(t[1])))
        pick = next(((m, c, dzs) for m, c, dzs in cands if key(c) is not None and key(c) != kl), None)
        if pick is None:
            st['same_key_only'] += 1
            continue
        (m1, m2), c, dzs = pick
        st['eligible'] += 1
        out.append(dict(
            mid=mid, lead=lead, chal=c, rank=L.index(c) + 1,
            metric=round(m1, 6), second=round(m2, 6),
            n_agree=sum(1 for x in dzs.values() if x > 0.0), n_avail=len(dzs),
            lib=round(lib.get(mid, 0.0), 4), branch='blind',
            dz={k: round(v, 4) for k, v in dzs.items()},
        ))
    out.sort(key=lambda e: (-e['metric'], -e['second'], e['mid']))
    return out, st


def _ace_c2_select_covered(final, S, ace_state, lib, guard, formula, key, cfg, deadline, weak_mids=None, extlib_hits=None):
    if not cfg.get('enable_covered_swap', False) or int(cfg.get('cap_covered', 0)) <= 0:
        return [], _c2c.Counter(disabled=1)
    N4_all = [S.get(n) or {} for n in _C2_BASE4]
    ice, gl = S.get('_ice_out') or {}, S.get('_gl_out') or {}
    glpn_all = ace_state.get('gl_posneg') or {}
    fiora_all = ace_state.get('fiora_posneg') or {}
    icepn_all = ace_state.get('ice_posneg') or {}
    s10_all = ace_state.get('s2fp10226_fused') or {}
    s10_bz_all = ace_state.get('s2fp10226_bz') or {}
    u10_all = ace_state.get('ultrams10226_fused') or {}
    u10_bz_all = ace_state.get('ultrams10226_bz') or {}
    s2fp_ch = str(ACE_CFG.get('spec2fp_pro', {}).get('channel', 'fused'))
    s2fp_all = ace_state.get(f's2fp_{s2fp_ch}') or ace_state.get('s2fp_fused') or {}
    dreams_ch = str(ACE_CFG.get('dreams_fp_pro', {}).get('channel', 'cos'))
    dreams_all = (ace_state.get(f'dreams_{dreams_ch}') or ace_state.get('dreams_cos') or {}) if cfg.get('covered_use_dreams', False) else {}
    icx_all = ace_state.get('isomercross') or {}
    mol_mass_map = ace_state.get('mol_mass') or {}
    mol_ha_map = ace_state.get('mol_heavy_atoms') or {}
    high_mass_da = float(cfg.get('high_mass_da', 550.0))

    cov_mode = str(cfg.get('covered_consensus_mode', 'all_agree'))
    cov_max_rank = int(cfg.get('covered_max_rank', 5))
    min_m_req = float(cfg.get('covered_min_margin', 0.50))
    cov_min_phys = float(cfg.get('covered_min_phys_margin', min_m_req))
    cov_min_fwd = float(cfg.get('covered_min_fwd_margin', 0.65))
    cov_min_inv = float(cfg.get('covered_min_inv_margin', 0.25))
    cov_min_base4 = int(cfg.get('covered_min_base4_agree', 4))
    cov_min_post = float(cfg.get('covered_min_posterior', 0.65))
    cov_min_pgap = float(cfg.get('covered_min_post_gap', 0.35))
    cov_temp = max(0.10, float(cfg.get('covered_temp', 0.50)))
    cov_icx_min_z = float(cfg.get('covered_icx_min_z', 0.0))
    cov_dreams_min_z = float(cfg.get('covered_dreams_min_z', -0.10))

    st, out = _c2c.Counter(), []
    for mid, L0 in final.items():
        if _c2t.time() > deadline:
            raise _C2Abort('time guard in covered swap')
        L = list(dict.fromkeys(L0[:25]))
        if len(L) < 2 or L[0] in _C2_BAD:
            continue
        if not _ace_c2_is_covered_mid(mid, S):
            continue
        di, dg = ice.get(mid) or {}, gl.get(mid) or {}
        st['lists'] += 1
        if guard is not None and lib.get(mid, 0.0) >= guard:
            st['lib_guarded'] += 1
            continue
        if weak_mids and mid in weak_mids:
            st['weak_guarded'] += 1
            continue
        if extlib_hits and mid in extlib_hits:
            st['extlib_guarded'] += 1
            continue
        N4 = [d.get(mid) or {} for d in N4_all]
        if not all(N4):
            st['neural_missing'] += 1
            continue
        lead = L[0]
        fl = formula(lead)
        pool = L[1:cov_max_rank] if cov_max_rank >= 2 else L[1:]
        same = [s for s in pool if s not in _C2_BAD and fl and formula(s) == fl]
        if not same:
            st['no_isomer'] += 1
            continue
        st['with_isomer'] += 1

        m_da = mol_mass_map.get(mid)
        ha_m = int(mol_ha_map.get(mid, 0))
        is_hm = bool(m_da is not None and float(m_da) > high_mass_da)
        d_s10 = (s10_bz_all.get(mid) or s10_all.get(mid) or {}) if is_hm else (s10_all.get(mid) or {})
        d_u10 = (u10_bz_all.get(mid) or u10_all.get(mid) or {}) if is_hm else (u10_all.get(mid) or {})

        all_dicts = {
            'ice': di, 'gl_orig': dg,
            'gl_posneg': glpn_all.get(mid) or {},
            'fiora_posneg': fiora_all.get(mid) or {},
            'ice_posneg': icepn_all.get(mid) or {},
            'v10': N4[0], 'v9': N4[1], 'cp': N4[2], 'v11': N4[3],
            's2fp_10226': d_s10,
            'ultrams_10226': d_u10,
            's2fp': s2fp_all.get(mid) or {},
            'dreams': dreams_all.get(mid) or {},
            'isomercross': ({} if (is_hm or ha_m > 64) else (icx_all.get(mid) or {})),
        }
        Z_map = {k: _c2_z(L, d) for k, d in all_dicts.items() if d}

        # Pure-spectral within-molecule softmax posterior over same-formula group (ZERO catalog/RDKit priors!)
        post_map = {}
        if cov_mode == 'v5_posterior_unlock':
            sf_all = [lead] + [s for s in L[1:] if s not in _C2_BAD and fl and formula(s) == fl]
            _pw_cfg = cfg.get('p_weights') or {
                'gl_posneg': 0.24, 'fiora_posneg': 0.22, 'v10': 0.20,
                'ice_posneg': 0.12, 'isomercross': 0.04,
                's2fp_10226': 0.13, 'ultrams_10226': 0.05,
            }
            p_weights = {str(k): float(v) for k, v in _pw_cfg.items()}
            if 'ice_posneg' in p_weights:
                if ha_m > 100:
                    p_weights['ice_posneg'] = 0.0
                elif is_hm:
                    p_weights['ice_posneg'] *= 0.65
            if 'isomercross' in p_weights and (is_hm or ha_m > 64):
                p_weights['isomercross'] = 0.0
            raw_sc = []
            for s in sf_all:
                num, den = 0.0, 0.0
                for nm, ww in p_weights.items():
                    if ww > 0.0 and nm in Z_map:
                        v = Z_map[nm].get(s, _c2m.nan)
                        if _c2m.isfinite(v):
                            num += ww * v
                            den += ww
                raw_sc.append((num / den) if den > 0.0 else 0.0)
            mx_r = max(raw_sc) if raw_sc else 0.0
            exps = [_c2m.exp((r - mx_r) / cov_temp) for r in raw_sc]
            sum_e = sum(exps) or 1.0
            for s, ev in zip(sf_all, exps):
                post_map[s] = ev / sum_e

        cands = []
        for c in same:
            dzs = {}
            for nm, zm in Z_map.items():
                vc, vl = zm.get(c, _c2m.nan), zm.get(lead, _c2m.nan)
                if _c2m.isfinite(vc) and _c2m.isfinite(vl):
                    dzs[nm] = vc - vl

            if cov_mode == 'v5_posterior_unlock':
                # Pure-spectral unanimous 4-paradigm forward + 10,226 inverse-FP posterior-gated unlock
                req_fwd = ['gl_posneg', 'fiora_posneg']
                if ha_m <= 100 and 'ice_posneg' in Z_map:
                    req_fwd.append('ice_posneg')
                if (not is_hm) and ha_m <= 64 and 'isomercross' in Z_map:
                    req_fwd.append('isomercross')
                if not all(k in dzs for k in req_fwd):
                    continue
                if 's2fp_10226' not in dzs:
                    continue
                if not all(dzs[k] > 0.0 for k in req_fwd):
                    continue
                fwd_min = min(dzs[k] for k in req_fwd)
                if fwd_min < cov_min_fwd:
                    continue
                if dzs['s2fp_10226'] < cov_min_inv:
                    continue
                if 'ultrams_10226' in dzs and dzs['ultrams_10226'] < 0.0:
                    continue
                n_b4 = sum(1 for nm in ('v10', 'v9', 'cp', 'v11') if nm in dzs and dzs[nm] > 0.0)
                if n_b4 < cov_min_base4:
                    continue
                p_chal = float(post_map.get(c, 0.0))
                p_lead = float(post_map.get(lead, 1.0))
                p_gap = p_chal - p_lead
                if p_chal < cov_min_post or p_gap < cov_min_pgap:
                    continue
                dzs['p_chal'] = p_chal
                dzs['p_gap'] = p_gap
                cands.append(((p_gap, fwd_min), c, dzs))
            elif cov_mode == 'tri_fwd_all_paradigm':
                req_keys = ('ice', 'gl_posneg', 'ice_posneg', 's2fp', 'v10', 'v9', 'cp', 'v11')
                if not all(k in dzs for k in req_keys):
                    continue
                if dzs['ice'] <= 0.0 or dzs['gl_posneg'] <= 0.0 or dzs['ice_posneg'] <= 0.0 or dzs['s2fp'] <= 0.0:
                    continue
                if cfg.get('covered_use_isomercross', False) and ('isomercross' in dzs) and dzs['isomercross'] < cov_icx_min_z:
                    continue
                if cfg.get('covered_use_dreams', False) and ('dreams' in dzs) and dzs['dreams'] < cov_dreams_min_z:
                    continue
                n_b4 = sum(1 for nm in ('v10', 'v9', 'cp', 'v11') if dzs[nm] > 0.0)
                if n_b4 < cov_min_base4:
                    continue
                phys_m = min(dzs['gl_posneg'], dzs['ice_posneg'])
                if phys_m < cov_min_phys:
                    continue
                mean_m = float(_c2np.mean(list(dzs.values())))
                cands.append(((phys_m, mean_m), c, dzs))
            elif cov_mode == 'all_paradigm':
                req_keys = ('ice', 'gl_posneg', 's2fp', 'v10', 'v9', 'cp', 'v11')
                if not all(k in dzs for k in req_keys):
                    continue
                if dzs['ice'] <= 0.0 or dzs['gl_posneg'] <= 0.0 or dzs['s2fp'] <= 0.0:
                    continue
                n_b4 = sum(1 for nm in ('v10', 'v9', 'cp', 'v11') if dzs[nm] > 0.0)
                if n_b4 < cov_min_base4:
                    continue
                phys_m = min(dzs['ice'], dzs['gl_posneg'])
                if phys_m < cov_min_phys:
                    continue
                mean_m = float(_c2np.mean(list(dzs.values())))
                cands.append(((phys_m, mean_m), c, dzs))
            else:
                if len(dzs) < 5 or not all(v > 0.0 for v in dzs.values()):
                    continue
                mm = min(dzs.values())
                mean_m = float(_c2np.mean(list(dzs.values())))
                if mm < min_m_req:
                    continue
                cands.append(((mm, mean_m), c, dzs))
        if not cands:
            st['no_agreement'] += 1
            continue
        kl = key(lead)
        if kl is None:
            st['leader_key_none'] += 1
            continue
        cands.sort(key=lambda t: (-t[0][0], -t[0][1], L.index(t[1])))
        pick = next(((m, c, dzs) for m, c, dzs in cands if key(c) is not None and key(c) != kl), None)
        if pick is None:
            st['same_key_only'] += 1
            continue
        (m1, m2), c, dzs = pick
        st['eligible'] += 1
        out.append(dict(
            mid=mid, lead=lead, chal=c, rank=L.index(c) + 1,
            metric=round(m1, 6), second=round(m2, 6),
            n_agree=sum(1 for x in dzs.values() if x > 0.0), n_avail=len(dzs),
            lib=round(lib.get(mid, 0.0), 4), branch='covered',
            dz={k: round(v, 4) for k, v in dzs.items()},
        ))
    out.sort(key=lambda e: (-e['metric'], -e['second'], e['mid']))
    return out, st


def _ace_c2_run(work='/kaggle/working', g=None):
    g = globals() if g is None else g
    cfg = ACE_CFG.get('swap', {})
    rerun = bool(g.get('IS_RERUN'))
    t0 = _c2t.time()
    el = (t0 - float(g['NB_T0'])) / 3600
    sub_path = _c2o.path.join(work, 'submission.csv')
    sub = _c2pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    assert list(sub.columns) == ['molecule_id', 'smiles'], list(sub.columns)
    ids = [str(m) for m in sub.molecule_id]
    blind_rule = str(cfg.get('blind_rule') or cfg.get('blind_consensus_mode', 'sanpier_verbatim'))
    audit = dict(
        stage='upgrade_c2_rank1_swap', rerun=rerun, session_h=round(el, 3),
        cap_blind=int(cfg.get('cap_blind', 15)), cap_covered=int(cfg.get('cap_covered', 0)),
        lib_guard=cfg.get('lib_guard', 0.825),
        covered_lib_guard=cfg.get('covered_lib_guard', cfg.get('lib_guard', 0.825)),
        blind_rule=blind_rule,
        mode=blind_rule,
        covered_mode=cfg.get('covered_consensus_mode', 'all_agree'),
        molecules=len(ids),
    )
    picks, reason = {}, None
    try:
        if not cfg.get('enabled', True):
            raise _C2Abort('swap disabled in ACE_CFG')
        if rerun and el > float(cfg.get('start_max_h', 8.80)):
            raise _C2Abort(f'session {el:.2f} h > {cfg.get("start_max_h", 8.80)} h')
        deadline = float(g['NB_T0']) + float(cfg.get('abort_h', 8.90)) * 3600 if rerun else float('inf')
        S = g.get('_C2_E160_STATE')
        if not isinstance(S, dict):
            raise RuntimeError('e160 state not exported (_C2_E160_STATE missing)')
        ace_state = g.get('_ACE_STATE') or {}
        final = {m: [t for t in x.split(';') if t] for m, x in zip(ids, sub.smiles)}
        formula, key = _c2_chem()
        lib = _c2_libmax(work, g)
        guard = cfg.get('lib_guard', 0.825) if rerun else None
        cov_guard = cfg.get('covered_lib_guard', guard) if rerun else None
        try:
            weak_mids = set(g['_weak_group'](work)) if callable(g.get('_weak_group')) else set()
        except Exception:
            weak_mids = set()
        extlib_hits = set(_c2_extlib_r1_hits(work)) | set(ace_state.get('extlib_mega_band1_mids') or ())
        audit['weak_group_size'] = len(weak_mids)
        audit['extlib_r1_hits'] = len(extlib_hits)

        sel_all = []
        if cfg.get('enable_blind_swap', True) and int(cfg.get('cap_blind', 15)) > 0:
            eb, sb = _ace_c2_select_blind(
                final, S, ace_state, lib, guard, formula, key, cfg, deadline,
                extlib_hits=extlib_hits, weak_mids=weak_mids,
            )
            cap_b = int(cfg.get('cap_blind', 15))
            audit['blind_stats'] = dict(sb, eligible=len(eb), fired=min(len(eb), cap_b))
            sel_all.extend(eb[:cap_b])
        if cfg.get('enable_covered_swap', False) and int(cfg.get('cap_covered', 0)) > 0:
            ec, sc = _ace_c2_select_covered(
                final, S, ace_state, lib, cov_guard, formula, key, cfg, deadline,
                weak_mids=weak_mids, extlib_hits=extlib_hits,
            )
            cap_c = int(cfg.get('cap_covered', 0))
            audit['covered_stats'] = dict(sc, eligible=len(ec), fired=min(len(ec), cap_c))
            sel_all.extend(ec[:cap_c])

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
        print('[ace-C2] commit dry run ok (submission.csv unchanged): would fire', len(picks), '| reason:', reason, flush=True)
        return audit
    if not picks:
        print('[ace-C2] NO CHANGE (list kept):', reason, flush=True)
        return audit

    sub.to_csv(_c2o.path.join(work, 'submission_pre_c2probe.csv'), index=False)
    tmp = sub_path + '.c2_tmp'
    res.to_csv(tmp, index=False)
    assert _c2pd.read_csv(tmp, dtype=str, keep_default_na=False).equals(res)
    _c2o.replace(tmp, sub_path)
    print('[ace-C2] swap written: fires', len(picks), '|', _c2j.dumps({k: audit[k] for k in audit if k != 'fired'}, default=str), flush=True)
    for e in audit.get('fired', []):
        print('[ace-C2]', _c2j.dumps(e, default=str), flush=True)
    return audit


if __name__ != 'c2_test':
    try:
        _ace_c2_run()
    except Exception:
        _c2tb.print_exc()
        if not IS_RERUN:
            raise
        print('[ace-C2] unexpected error: submission.csv preserved', flush=True)
"""
    return _compress_code_cell(src, "Upgrade C2: Neural + Forward-Physics Rank-1 Swap (AFTER STRAT)")


def build_notebook(
    base_nb_path: Path,
    base_meta_path: Path,
    cfg: dict[str, Any],
    ace_infer_path: Path,
    out_dir: Path,
    kernel_slug: str,
    title: str,
    is_private: bool = True,
    ace_v5_ext_path: Path | None = DEFAULT_ACE_V5_EXT,
) -> tuple[Path, Path]:
    nb = json.loads(base_nb_path.read_text(encoding="utf-8"))
    cells = nb["cells"]
    assert len(cells) == 43, f"Expected 43 cells in sanpier-0531 base, got {len(cells)}"

    # Verify anchor cells before splicing
    assert "analog_cands.json" in "".join(cells[33]["source"]), "Cell 33 anchor mismatch"
    assert "submission_pre_overlay.csv" in "".join(cells[36]["source"]), "Cell 36 anchor mismatch"
    assert "_E160_CELL35_Z" in "".join(cells[37]["source"]), "Cell 37 anchor mismatch"
    assert "def _weak_group" in "".join(cells[38]["source"]), "Cell 38 anchor mismatch"
    assert "STRAT_ON" in "".join(cells[39]["source"]), "Cell 39 anchor mismatch"
    assert "_C2_E160_STATE" in "".join(cells[41]["source"]), "Cell 41 anchor mismatch"
    assert "000-v66ag-proof.json" in "".join(cells[42]["source"]), "Cell 42 anchor mismatch"

    ace_infer_src = ace_infer_path.read_text(encoding="utf-8")
    ace_v5_ext_src = (
        ace_v5_ext_path.read_text(encoding="utf-8")
        if (ace_v5_ext_path is not None and ace_v5_ext_path.is_file())
        else None
    )

    rt_cfg = cfg.get("runtime_surgery") or {}
    patch_v4g_fpi = bool(rt_cfg.get("patch_v4g_pubchem_fpi", False))
    skip_e160_ig = bool(rt_cfg.get("skip_e160_redundant_ice_gl", False))

    cell7_out = _patch_v4g_cell34_in_cell7(cells[7]) if patch_v4g_fpi else copy.deepcopy(cells[7])
    cell33_out = _patch_analog_cell(cells[33]) if _is_upstream_rescue_enabled(cfg) else copy.deepcopy(cells[33])
    cell37_patched = _patch_e160_cell(cells[37], skip_redundant_ice_gl=skip_e160_ig)
    cell39_patched = _patch_strat_cell(cells[39])
    cell_ace_md = _make_cell(
        "markdown",
        f"## Team Ace v5 Upgrades (`{cfg.get('version_tag', 'ace_v5')}`)\n\n"
        "- **Runtime Surgery**: Cut #1 skips redundant `e160` `[M+H]+` ICE/GL (`-30-45m`); Cut #2 upgrades `v4g` Cell 34 to `FingerprintIndex` + calibrated `Spec2FP-10226 (z+1.50)` + `FPNet` (`-45-55m` & `+LB`).\n"
        "- **Upgrade M (`ExtLib-Mega-Clean` Two-Band Gate)**: 711K Pos+Neg NIST-free (`1.3s` CPU). Band 1 (`ent>=0.92, K>=5`) direct Rank-1; Band 2 (`0.75-0.92, K>=4`) pool injection ONLY.\n"
        "- **Reordered 4-Paradigm 5-Fold Forward Stack**: `FIORA-PosNeg` (`420s`) -> `IsomerCross-Pro` (`~1m`) -> `GLACIER-PosNeg` (`900s`) -> `ICEBERG-PosNeg` (`900s`).\n"
        "- **Upgrade B (`10,226`-Bit Inverse-FP)**: `Spec2FP-10226` 5f (`z+1.50`) + `UltraMS-10226` 3f (1-fold-at-a-time, `z+1.25` + `COS`), all hard-masked `inst_id=0, base_peak_log=-1.0`, high-mass `>550 Da` pure `b@z` + `GLACIER/FIORA` routing.\n"
        "- **Upgrade C1 + C2 (Zero-Leak Pure-Spectral Fusion & Swap)**: Zero catalog/RDKit priors.\n",
    )
    cell_ace_boot = _build_ace_bootstrap_cell(cfg, ace_infer_src, ace_v5_ext_src)
    cell_up_e = _build_upgrade_e_cell()
    cell_up_m = _build_upgrade_m_cell()
    cell_up_g = _build_upgrade_g_cell()
    cell_up_f = _build_upgrade_f_cell()
    cell_up_a = _build_upgrade_a_cell()
    cell_up_d = _build_upgrade_d_cell()
    cell_up_b = _build_upgrade_b_cell()
    cell_up_c1 = _build_upgrade_c1_cell()
    cell_up_c2_md = _make_cell(
        "markdown",
        "## Upgrade C2: Pure-Spectral Neural + Forward-Physics Rank-1 Swap (Post-STRAT)\n",
    )
    cell_up_c2 = _build_upgrade_c2_cell()

    # Bootstrap runs BEFORE Cell 7 so ACE_MODEL_DIR + ace_v5_ext.py are ready for patched v4g Cell 34.
    # Reordered forward stack: ExtLib-Mega -> FIORA (420s) -> IsomerCross -> GLACIER (900s) -> ICEBERG (900s) -> 10226 Inverse-FP -> C1
    post_e160_cells = [
        cell_up_m,
        cell_up_g,
        cell_up_f,
        cell_up_a,
        cell_up_d,
        cell_up_b,
        cell_up_c1,
    ]
    pre_e160_cells = [cell_ace_md] + ([cell_up_e] if _is_upstream_rescue_enabled(cfg) else [])

    new_cells = (
        cells[:7]
        + [cell_ace_boot, cell7_out]
        + cells[8:33]
        + [cell33_out]
        + cells[34:37]
        + pre_e160_cells
        + [cell37_patched]
        + post_e160_cells
        + [cells[38], cell39_patched]
        + [cell_up_c2_md, cell_up_c2]
        + [cells[42]]
    )

    out_nb = copy.deepcopy(nb)
    out_nb["cells"] = new_cells

    # Syntax-check EVERY code cell in the generated notebook
    for idx, c in enumerate(out_nb["cells"]):
        if c.get("cell_type") == "code":
            code = "".join(c.get("source", []))
            ast.parse(code, filename=f"cell_{idx:02d}.py")

    out_dir.mkdir(parents=True, exist_ok=True)
    nb_fname = f"{kernel_slug.split('/')[-1]}.ipynb"
    out_nb_path = out_dir / nb_fname
    nb_json = json.dumps(out_nb, separators=(",", ":"))
    out_nb_path.write_text(nb_json, encoding="utf-8")
    nb_bytes = out_nb_path.stat().st_size
    assert nb_bytes < 1_048_576, f"Generated notebook {out_nb_path} exceeds Kaggle 1 MiB limit: {nb_bytes:,} bytes!"

    # Build clean kernel-metadata.json for `kaggle kernels push`
    base_meta = json.loads(base_meta_path.read_text(encoding="utf-8"))
    ds_sources = list(base_meta.get("dataset_sources") or [])
    model_ds = cfg.get("model_dataset_slug")
    if model_ds and model_ds not in ds_sources:
        ds_sources.append(model_ds)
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


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate Team Ace CASMI26 Kaggle submission notebook from sanpier-0531")
    p.add_argument("--base-nb", type=Path, default=DEFAULT_BASE_NB)
    p.add_argument("--base-meta", type=Path, default=DEFAULT_BASE_META)
    p.add_argument("--config", type=Path, default=None, help="Optional JSON overrides merged onto default_config.json")
    p.add_argument("--ace-infer", type=Path, default=DEFAULT_ACE_INFER)
    p.add_argument("--out-dir", type=Path, default=SCRIPT_DIR / "build" / "casmi26-ace-v1")
    p.add_argument("--kernel-slug", type=str, default="nischaydnk/casmi26-ace-v1-posneg-s2fp")
    p.add_argument("--title", type=str, default="CASMI26 Ace v1 | GLACIER-PosNeg + Spec2FP-Pro")
    p.add_argument("--public", action="store_true", help="Mark kernel public (default: private)")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cfg = json.loads(DEFAULT_CFG_PATH.read_text(encoding="utf-8"))
    if args.config is not None:
        override = json.loads(args.config.read_text(encoding="utf-8"))
        cfg = _deep_merge(cfg, override)

    nb_path, meta_path = build_notebook(
        base_nb_path=args.base_nb,
        base_meta_path=args.base_meta,
        cfg=cfg,
        ace_infer_path=args.ace_infer,
        out_dir=args.out_dir,
        kernel_slug=args.kernel_slug,
        title=args.title,
        is_private=not args.public,
    )
    nb_obj = json.loads(nb_path.read_text(encoding="utf-8"))
    meta_obj = json.loads(meta_path.read_text(encoding="utf-8"))
    print(
        f"[build] SUCCESS: {nb_path} ({len(nb_obj['cells'])} cells, {nb_path.stat().st_size / 1e3:.1f} KB)\n"
        f"[build] Metadata: {meta_path} | id={meta_obj['id']} | datasets={len(meta_obj['dataset_sources'])} | "
        f"gpu={meta_obj['enable_gpu']} | internet={meta_obj['enable_internet']} | private={meta_obj['is_private']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
