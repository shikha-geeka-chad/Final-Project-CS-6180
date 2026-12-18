#!/usr/bin/env python3
"""Build Team Ace v6 Kaggle GPU Notebooks (v6a-sniper & v6b-balanced) from sanpier-0531.

Keeps ALL Ace v5 files completely intact and writes Ace v6 notebooks pointing to
Kaggle Model v5 (`nischaydnk/casmi26-ace-models/pyTorch/v1/5`), strictly < 1 MiB.

Key Ace v6 Upgrades over Ace v5:
  - Cut #1 (Cell 37 e160): Skip redundant [M+H]+ ICE/GL pass while exporting `_e160_covered_mids`
    using `_it['mid']` and non-empty `_it.get('spectra')` (-30-45 min, 0 LB loss).
  - Cut #2 (Cell 7 -> v4g Cell 34 PubChem 105.9M): FingerprintIndex single-pass full 10,226-bit
    scoring (real `parent_rows` searchsorted + `formula_count`, 0 stubs) upgraded to 3-way v2 blend:
    `Spec2FP-10226 v2 (z+1.00)` + `UltraMS-10226 v2 (z+1.00)` + `FPNet`
    (`0.45/0.10/0.45` <=550 Da; `0.60/0.15/0.25` >550 Da), cached atomically to `ace_v6_10226_logits.npz`.
  - Cut #3 (Cell 34 VT0 47.7M Virtual NPs): `_patch_vt0_cell()` hoists `strat` (`notrestpos`)
    BEFORE `subprocess.Popen` (`cfg['ONLY_MIDS']`, skipping ~67.5% wasted `restpos` CPU work =
    -15-25 min saved!) AND blends the same 3-way v2 10,226-bit logits (reusing the atomic cache!).
  - Upgrade M / G / F / A / D / B: `ExtLib-Mega-Clean` (Band-1 survives STRAT), `FIORA-PosNeg v2` 5f,
    `IsomerCross-Pro` 5f, `GLACIER-PosNeg` 5f, `ICEBERG-PosNeg` 5f, `Spec2FP-10226 v2` 5f (`z+1.00`),
    `UltraMS-10226 v2` 3f (`z+1.00`), plus `mol_mode_group` (`pos_only / neg_only / dual_mode`).
  - Upgrade C1: Clean 0%-leak mode-aware fusion (`pos_only / neg_only / dual_mode`,
    `unit_var_composite=False`, `sum=1.00`, `KEEP1`, >550 Da & >64/>100 HA routing).
  - Upgrade C2: `v6_v10_aware_unlock` reading live `_C2_E160_STATE['_v10_out']` with calibrated
    posterior (`T=0.50`), forward margin (`>=0.75`), K-of-5 agreement, and strict
    `rank1_not_library_hit` guard (`lib_cos < 0.75`, not in ExtLib/Band-1 hits, not weak).

Does NOT push or submit anything to Kaggle.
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
from pathlib import Path
from typing import Any

import build_kaggle_notebook as _v5

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_BASE_NB = _v5.DEFAULT_BASE_NB
DEFAULT_BASE_META = _v5.DEFAULT_BASE_META
DEFAULT_ACE_INFER = SCRIPT_DIR / "ace_infer.py"
DEFAULT_ACE_V6_EXT = SCRIPT_DIR / "ace_v6_ext.py"


# ==============================================================================
# Cut #2 (v6c clean recovery): v4g Cell 34 PubChem 105.9M — Decoupled 3-Way Ranking + Exact z_fpn Gate Parity
# ==============================================================================
_V4G_C34_FPI_V17_APPEND_V6 = r'''

# ---- Ace v6c Cut #2 (Clean Decoupled): FingerprintIndex single-pass + exact v3a z_fpn gate & S calibration ----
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
    if len(task) >= 4:
        mid, target, z_use, z_fpn = task[0], task[1], task[2], task[3]
    else:
        mid, target, z_fpn = task[0], task[1], task[2]
        z_use = z_fpn
    if _W.get('fp_idx') is None or os.environ.get('ACE_V5_PUBCHEM_FPI', '1') != '1':
        return _probe_one_ace_prev((mid, target, z_fpn))
    try:
        t0 = time.time()
        chem = _W['chem']
        smis, window_priors, tier_rows = _window_bundle_fpi(float(target))
        n = len(smis)
        diag = dict(molecule_id=mid, n_window=n, n_pass1=0, n_pass2=0, n_keyed=0, n_in_pool=0, n_listed=0, fz_top=None, fpi=True, decoupled_v6c=True)
        if n == 0:
            diag['secs'] = time.time() - t0
            return mid, [], [], [], diag

        z_fpn_f32 = np.asarray(z_fpn, dtype=np.float32)
        z_use_f32 = np.asarray(z_use, dtype=np.float32)
        nb = len(z_fpn_f32)
        has_blend = (
            (z_use is not z_fpn)
            and (z_use_f32.shape == z_fpn_f32.shape)
            and bool(np.all(np.isfinite(z_use_f32)))
            and (not np.array_equal(z_use_f32, z_fpn_f32))
        )
        sel_e = _W['sel_e']
        z_fpn_e = z_fpn_f32[sel_e]

        sc1_ecfp = np.full(n, -np.inf, dtype=np.float64)
        fz_fpn_all = np.full(n, -np.inf, dtype=np.float64)
        fz_use_all = np.full(n, -np.inf, dtype=np.float64) if has_blend else fz_fpn_all
        ok = np.zeros(n, dtype=bool)

        # Single-pass FingerprintIndex scoring: ECFP4 Pass-1 proxy (for exact v3a ref set) + z_fpn (gates) + z_use (ranking)
        base_pos = np.flatnonzero(tier_rows >= 0)
        if len(base_pos) > 0:
            fpi = _W['fp_idx']
            Z2 = np.column_stack((z_fpn_f32, z_use_f32)) if has_blend else None
            chunk_sz = 4096
            for c0 in range(0, len(base_pos), chunk_sz):
                bp = base_pos[c0:c0 + chunk_sz]
                packed, _forms, status = fpi.get(tier_rows[bp], view='public')
                valid_c = (status == 0)
                if np.any(valid_c):
                    bits_u = np.unpackbits(packed[valid_c], axis=1, bitorder='big')[:, :nb].astype(np.float32)
                    bp_v = bp[valid_c]
                    sc1_ecfp[bp_v] = bits_u[:, sel_e] @ z_fpn_e
                    if has_blend:
                        sc2 = bits_u @ Z2
                        fz_fpn_all[bp_v] = sc2[:, 0]
                        fz_use_all[bp_v] = sc2[:, 1]
                    else:
                        fz_fpn_all[bp_v] = bits_u @ z_fpn_f32
                    ok[bp_v] = True

        # Fallback to RDKit only for tiny delta/growth supplement rows or status != 0
        rem_pos = np.flatnonzero(~ok)
        if len(rem_pos) > 0:
            bits = _W['bits']
            for i in rem_pos:
                ii_r = int(i)
                fp = chem.raw_fingerprint(smis[ii_r])
                if fp is not None:
                    fp_sel = fp[bits].astype(np.float32)
                    sc1_ecfp[ii_r] = float(fp_sel[sel_e] @ z_fpn_e)
                    fz_fpn_all[ii_r] = float(fp_sel @ z_fpn_f32)
                    if has_blend:
                        fz_use_all[ii_r] = float(fp_sel @ z_use_f32)
                    ok[ii_r] = True

        n_ok = int(ok.sum())
        n1 = min(PC_N1, n_ok)
        diag['n_pass1'] = n1
        if n1 == 0:
            diag['secs'] = time.time() - t0
            return mid, [], [], [], diag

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

        # Exact v3a ECFP4 Pass-1 reference set (untruncated full-fz variance -> exact S calibration & pop prior balance!)
        top1_ref = np.argpartition(-sc1_ecfp, n1 - 1)[:n1] if n1 < n else np.where(ok)[0]
        if use_pop and _POP_UNION > 0:
            pp = np.where(ok, pop, -np.inf)
            ku = min(_POP_UNION, n_ok)
            top1_ref = np.union1d(top1_ref, np.argpartition(-pp, ku - 1)[:ku])
        ref_idx = top1_ref[ok[top1_ref]]
        if len(ref_idx) == 0:
            diag['secs'] = time.time() - t0
            return mid, [], [], [], diag

        fz_fpn_ref = fz_fpn_all[ref_idx]
        mu_fpn = float(fz_fpn_ref.mean())
        sd_fpn = float(fz_fpn_ref.std()) + 1e-9

        if has_blend:
            fz_use_ref = fz_use_all[ref_idx]
            mu_use = float(fz_use_ref.mean())
            sd_use = float(fz_use_ref.std()) + 1e-9
            top1_use = np.argpartition(-fz_use_all, n1 - 1)[:n1] if n1 < n else np.where(ok)[0]
            idx = np.union1d(ref_idx, top1_use[ok[top1_use]])
        else:
            idx = ref_idx
        diag['n_pass2'] = len(idx)

        keyc = {}
        def key_at(ii_w):
            if ii_w not in keyc:
                keyc[ii_w] = chem.score_key(smis[ii_w])
                diag['n_keyed'] += 1
            return keyc[ii_w]

        # Channel gate quantity fz_top strictly from unmodified z_fpn over ECFP4 ref_idx (100% parity with sanpier-0531/v3a!)
        for _r_j in np.argsort(-fz_fpn_ref, kind='stable'):
            _ii_w = int(ref_idx[_r_j])
            k = key_at(_ii_w)
            if k is not None and k not in _W['pool_keys']:
                diag['fz_top'] = float(fz_fpn_ref[_r_j])
                break

        fz_fpn = fz_fpn_all[idx]
        zf_fpn = (fz_fpn - mu_fpn) / sd_fpn
        _lam = _POP_LAM
        if use_pop and 'formula_count' in _W:
            _fc = _W['formula_count']
            _tr_idx = tier_rows[idx]
            _valid_tr = (_tr_idx >= 0) & (_tr_idx < len(_fc))
            _safe_tr = np.where(_valid_tr, _tr_idx, 0)
            _raw_cnt = np.asarray(_fc[_safe_tr], dtype=np.float64) if len(_fc) > 0 else np.full(len(idx), 1.0, dtype=np.float64)
            _count = np.maximum(np.where(_valid_tr, _raw_cnt, 1.0), 1.0)
            _lam = _POP_LAM * np.clip(np.log1p(_count) / np.log1p(1000.0), 0.5, 1.5)
        sc_gate = zf_fpn + _lam * pop[idx]
        if has_blend:
            zf_use = (fz_use_all[idx] - mu_use) / sd_use
            sc_rank = zf_use + _lam * pop[idx]
        else:
            sc_rank = sc_gate

        order = np.argsort(-sc_rank, kind='stable')
        promotion_evidence = {}
        out, out_s, out_k, out_p, out_sg, seen = [], [], [], [], [], set()
        for j in order:
            ii = int(idx[j])
            k = key_at(ii)
            if k is None or k in seen:
                continue
            seen.add(k)
            if k in _W['pool_keys']:
                diag['n_in_pool'] += 1
                continue
            out.append(smis[ii])
            out_s.append(float(sc_rank[j]))
            out_k.append(k)
            out_p.append(float(pop[ii]))
            out_sg.append(float(sc_gate[j]))
            # Gate evidence strictly uses unmodified z_fpn raw_fz and untruncated v3a-calibrated S_fpn!
            promotion_evidence[k] = dict(
                smiles=smis[ii],
                raw_fz=float(fz_fpn[j]),
                S=float(sc_gate[j]),
                pop=float(pop[ii]),
            )
            if len(out) >= K:
                break
        diag['n_listed'] = len(out)
        diag['promotion_evidence'] = promotion_evidence
        diag['S'] = float(out_sg[0]) if out_sg else 0.0
        diag['top_pop'] = float(out_p[0]) if out_p else 0.0
        diag['secs'] = time.time() - t0
        return mid, out, out_s, out_k, diag
    except Exception:
        _fb = (task[0], task[1], task[3] if len(task) >= 4 else task[2])
        return _probe_one_ace_prev(_fb)
'''

_V4G_C34_RUNNER_BLEND_SNIPPET_V6 = r'''    del bank; torch.cuda.empty_cache()
    if os.environ.get('ACE_V5_PUBCHEM_FPI', '1') == '1' and tasks:
        try:
            _ace_work = os.environ.get('ACE_WORK_DIR', '/kaggle/working')
            _ace_mdir = os.environ.get('ACE_MODEL_DIR', '/kaggle/input/casmi26-ace-models/pytorch/v1/5')
            for _p_ace in (_ace_mdir, _ace_work):
                if _p_ace and os.path.isdir(_p_ace) and _p_ace not in sys.path:
                    sys.path.insert(0, _p_ace)
            import ace_v6_ext as _av6_pc
            _s2_off = float(os.environ.get('ACE_V6_S2_OFFSET', '1.00'))
            _ul_off = float(os.environ.get('ACE_V6_UL_OFFSET', '1.00'))
            _cache_p = os.path.join(_ace_work, 'ace_v6_10226_logits.npz')
            _ens_res = _av6_pc.predict_10226_ensemble_logits(
                te, mids=[str(t[0]) for t in tasks], model_dir=_ace_mdir, device=dev,
                s2_offset=_s2_off, ul_offset=_ul_off,
                apply_timstof_pos_efix=True, mask_domain_shortcuts=True,
                cache_path=_cache_p,
            )
            _z_s2_map = _ens_res.get('z_s2') or {}
            _z_ul_map = _ens_res.get('z_ul') or {}
            _z_ens_map = _ens_res.get('z_ens') or {}
            _blended, _new_tasks = 0, []
            for _mid_t, _tgt_t, _z_fpn in tasks:
                _ms = str(_mid_t)
                _z_s2 = _z_s2_map.get(_ms)
                _z_ul = _z_ul_map.get(_ms)
                if _z_s2 is not None or _z_ul is not None:
                    _z_use = _av6_pc.blend_3way_10226_with_fpnet(_z_fpn, _z_s2, _z_ul, float(_tgt_t))
                    _blended += 1
                elif _ms in _z_ens_map:
                    _z_use = _av6_pc.blend_ace_10226_with_fpnet(_z_fpn, _z_ens_map[_ms], float(_tgt_t))
                    _blended += 1
                else:
                    _z_use = _z_fpn
                # Ace v6c fix (Defect #1A): NEVER overwrite extra[_mid_t]['best_pool_fz']!
                # best_pool_fz stays strictly unmodified z_fpn; pass both (z_use, z_fpn) to probe_one.
                _new_tasks.append((_mid_t, _tgt_t, _z_use, _z_fpn))
            tasks = _new_tasks
            print(f'[ace-v6c-pc] decoupled 3-way 10226 v2 ranking + exact z_fpn gate parity (S2+UL+FPN, z+{_s2_off:.2f}/{_ul_off:.2f}) for {_blended}/{len(tasks)} mols | meta={_ens_res.get("meta")}', flush=True)
        except Exception as _ace_e:
            print('[ace-v6c-pc] 10226 v2 blend fallback to FPNet:', repr(_ace_e), flush=True)'''


def _patch_v4g_cell34_in_cell7_v6(cell: dict[str, Any]) -> dict[str, Any]:
    """Cut #2 (v6): Patch v4g Cell 34 inside sanpier Cell 7 for FingerprintIndex + 3-way v2 10,226 blend."""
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

    new_v17 = lits["V17_PATCH"] + _V4G_C34_FPI_V17_APPEND_V6
    new_runner = lits["RUNNER"].replace(runner_anchor, _V4G_C34_RUNNER_BLEND_SNIPPET_V6, 1)

    ast.parse(lits["CORE"] + new_v17, filename="v4g_c34_probe_core2_v6.py")
    ast.parse(new_runner, filename="v4g_c34_pc_runner_v6.py")

    write_anchor = "open('/kaggle/working/probe_core2.py', 'w').write(CORE + V17_PATCH)"
    if write_anchor not in c34_src:
        raise RuntimeError("Expected write_anchor not found in v4g Cell 34!")
    inject_c34 = (
        f"V17_PATCH = V17_PATCH + {_V4G_C34_FPI_V17_APPEND_V6!r}\n"
        f"RUNNER = RUNNER.replace({runner_anchor!r}, {_V4G_C34_RUNNER_BLEND_SNIPPET_V6!r}, 1)\n"
        + write_anchor
    )
    c34_new = c34_src.replace(write_anchor, inject_c34, 1)
    ast.parse(c34_new, filename="v4g_cell_34_patched_v6.py")

    nb_v4g["cells"][34]["source"] = c34_new.splitlines(keepends=True)
    frozen_bytes_new = json.dumps(nb_v4g, separators=(",", ":")).encode("utf-8")
    fb_new = base64.b64encode(frozen_bytes_new).decode("ascii")
    fsha_new = hashlib.sha256(frozen_bytes_new).hexdigest()

    body_new = body.replace(fb_orig, fb_new, 1).replace(fsha_orig, fsha_new, 1)
    ast.parse(body_new, filename="cell_07_body_patched_v6.py")

    body_bytes_new = body_new.encode("utf-8")
    b85_new = base64.b85encode(lzma.compress(body_bytes_new, preset=9)).decode("ascii")
    sha_new = hashlib.sha256(body_bytes_new).hexdigest()

    src_new = src.replace(b85_orig, b85_new, 1).replace(sha_orig, sha_new, 1)
    ast.parse(src_new, filename="cell_07_wrapper_patched_v6.py")
    patched = copy.deepcopy(cell)
    patched["source"] = src_new.splitlines(keepends=True)
    return patched


# ==============================================================================
# Cut #3 (v6): sanpier Cell 34 (VT0 Virtual NPs) — ONLY_MIDS Hoist + 3-Way v2 Blend
# ==============================================================================
_VT0_ONLY_MIDS_SNIPPET = r'''    _only_mids = set(str(x) for x in (CFG.pop('ONLY_MIDS', None) or ()))
    groups = list(te.groupby('molecule_id', sort=False))
    if _only_mids:
        groups = [g for g in groups if str(g[0]) in _only_mids]
        print(f'[ace-v6-vt0] ONLY_MIDS pre-filter: {len(groups)} notrestpos molecules (skipping restpos)', flush=True)'''

_VT0_BLEND_SNIPPET = r'''    del bank
    if dev == 'cuda':
        torch.cuda.empty_cache()
    if os.environ.get('ACE_V6_VT0_10226', '1') == '1' and tasks:
        try:
            _ace_work = os.environ.get('ACE_WORK_DIR', '/kaggle/working')
            _ace_mdir = os.environ.get('ACE_MODEL_DIR', '/kaggle/input/casmi26-ace-models/pytorch/v1/5')
            for _p_ace in (_ace_mdir, _ace_work):
                if _p_ace and os.path.isdir(_p_ace) and _p_ace not in sys.path:
                    sys.path.insert(0, _p_ace)
            import ace_v6_ext as _av6_vt
            _vt_dev = 'cuda:0' if torch.cuda.is_available() else 'cpu'
            _s2_off = float(os.environ.get('ACE_V6_S2_OFFSET', '1.00'))
            _ul_off = float(os.environ.get('ACE_V6_UL_OFFSET', '1.00'))
            _cache_p = os.path.join(_ace_work, 'ace_v6_10226_logits.npz')
            _ens_res = _av6_vt.predict_10226_ensemble_logits(
                te, mids=[str(t[0]) for t in tasks], model_dir=_ace_mdir, device=_vt_dev,
                s2_offset=_s2_off, ul_offset=_ul_off,
                apply_timstof_pos_efix=True, mask_domain_shortcuts=True,
                cache_path=_cache_p,
            )
            _z_s2_map = _ens_res.get('z_s2') or {}
            _z_ul_map = _ens_res.get('z_ul') or {}
            _z_ens_map = _ens_res.get('z_ens') or {}
            _blended, _new_tasks = 0, []
            for _tk in tasks:
                _mid_t, _tgt_t, _z_fpn = _tk[0], _tk[1], _tk[2]
                _ms = str(_mid_t)
                _z_s2 = _z_s2_map.get(_ms)
                _z_ul = _z_ul_map.get(_ms)
                if _z_s2 is not None or _z_ul is not None:
                    _z_use = _av6_vt.blend_3way_10226_with_fpnet(_z_fpn, _z_s2, _z_ul, float(_tgt_t))
                    _blended += 1
                elif _ms in _z_ens_map:
                    _z_use = _av6_vt.blend_ace_10226_with_fpnet(_z_fpn, _z_ens_map[_ms], float(_tgt_t))
                    _blended += 1
                else:
                    _z_use = _z_fpn
                if _z_use is not _z_fpn:
                    _tol_p = float(_tgt_t) * 10e-6
                    _ap = np.searchsorted(pmass, float(_tgt_t) - _tol_p, 'left')
                    _bp = np.searchsorted(pmass, float(_tgt_t) + _tol_p, 'right')
                    if _bp > _ap:
                        _Fp = np.unpackbits(np.asarray(pfp[_ap:_bp]), axis=1)[:, :nbits].astype(np.float64)
                        _pf = _Fp @ _z_use.astype(np.float64)
                        extra[_mid_t]['best_pool_fz'] = float(_pf.max())
                        extra[_mid_t]['pool_fz_mean'] = float(_pf.mean())
                _new_tasks.append((_mid_t, _tgt_t, _z_use) + tuple(_tk[3:]))
            tasks = _new_tasks
            print(f'[ace-v6-vt0] 3-way 10226 v2 blend (S2+UL+FPN, z+{_s2_off:.2f}/{_ul_off:.2f}) for {_blended}/{len(tasks)} mols | meta={_ens_res.get("meta")}', flush=True)
        except Exception as _ace_vt_e:
            print('[ace-v6-vt0] 10226 v2 blend fallback to FPNet:', repr(_ace_vt_e), flush=True)'''

_VT0_HOIST_STRAT_BLOCK = """    strat = None                               # hoisted pre-runner by Ace v6 Cut #3 to skip discarded restpos mols
    if VT_RULE.get('strat'):
        assert VT_RULE['strat'] in ('restpos', 'notrestpos'), VT_RULE['strat']
        ev, pre = os.path.join(work, 'frozen_candidate_evidence.parquet'), os.path.join(work, 'submission_pre_apex_extlib.csv')
        if VT_RULE.get('noext'):               # notebook without the ExtLib cell: no list was changed by it
            assert not os.path.exists(pre), 'noext rule but submission_pre_apex_extlib.csv exists'
        if os.path.exists(ev) and (os.path.exists(pre) or VT_RULE.get('noext')):
            lm = pd.read_parquet(ev, columns=['molecule_id', 'library_max']).groupby('molecule_id').library_max.max().to_dict()
            pr = dict(pd.read_csv(pre, dtype=str, keep_default_na=False).values) if os.path.exists(pre) else {}
            te = pd.read_parquet(test, columns=['molecule_id', 'ionization_mode'])
            po = te.assign(p=te.ionization_mode.astype(str).str.lower().str.startswith('pos')).groupby('molecule_id').p.all().to_dict()
            _same = (lambda a, b: a.split(';')[0] == b.split(';')[0]) if VT_RULE.get('cmp1') else (lambda a, b: a == b)
            pu = os.path.join(work, 'submission_pre_uniq.csv')
            cur = dict(pd.read_csv(pu, dtype=str, keep_default_na=False).values) if (VT_RULE.get('cmp1') and os.path.exists(pu)) else {}
            if cur:
                print(f"[vt] stratum test reads rank 1 before UNIQ ({sum(cur.get(m, x).split(';')[0] != x.split(';')[0] for m, x in zip(sub.molecule_id, sub.smiles))} rank-1 changes by UNIQ)", flush=True)
            strat = {str(m) for m, x in zip(sub.molecule_id, sub.smiles) if not lm.get(m, 0.0) >= 0.825 and _same(pr.get(m, x), cur.get(m, x)) and bool(po.get(m, False))}
            if VT_RULE['strat'] == 'notrestpos':
                strat = {str(m) for m in sub.molecule_id} - strat
            print(f"[vt] stratum {VT_RULE['strat']}: {len(strat)} of {len(sub)} molecules", flush=True)
        else:
            assert not is_rerun, 'stratum inputs missing'     # commit run on dummy lists: every molecule counts as in the stratum
    if is_rerun and strat and os.environ.get('ACE_V6_VT0_SKIP_RESTPOS', '1') == '1':
        cfg['ONLY_MIDS'] = sorted(strat)
        print(f"[ace-v6-vt0] hoisted ONLY_MIDS={len(cfg['ONLY_MIDS'])}/{len(sub)} (skipping {len(sub) - len(cfg['ONLY_MIDS'])} discarded restpos mols)", flush=True)
"""


def _patch_vt0_cell(
    cell: dict[str, Any],
    enable_10226_blend: bool = True,
    enable_skip_restpos: bool = True,
) -> dict[str, Any]:
    """Cut #3 (Ace v6): Surgically patch sanpier Cell 34 (VT0 Virtual NPs).

    1. Hoists `strat` (`notrestpos`) BEFORE `subprocess.Popen` so `vt_runner.py` receives
       `cfg['ONLY_MIDS'] = sorted(strat)` during scoring rerun (eliminating ~67.5% wasted CPU
       on discarded `restpos` mols, saving 15-25 min with 0 change to any active molecule!).
    2. Upgrades `vt_runner.py` 10,226-bit query logits to the exact 3-way v2 blend
       (`Spec2FP-10226 v2 z+1.00` + `UltraMS-10226 v2 z+1.00` + `FPNet`, reusing PubChem's
       atomic `.npz` cache in <0.1s), with full try/except fallback to FPNet.
    3. Re-encodes `_VT_FILES['vt_runner.py']`, verifies `ast.parse` on all 3 layers, and
       updates Cell 34's outer SHA-256 verification guard.
    """
    if not enable_10226_blend and not enable_skip_restpos:
        return copy.deepcopy(cell)

    src = "".join(cell.get("source", []))
    m_b85 = re.search(r"b85decode\('([^']+)'\)", src)
    m_sha = re.search(r"hexdigest\(\)\s*==\s*'([0-9a-f]{64})'", src)
    if not m_b85 or not m_sha:
        raise RuntimeError("Could not locate b85 payload or sha256 guard in sanpier Cell 34 (VT0)!")
    b85_orig = m_b85.group(1)
    sha_orig = m_sha.group(1)
    body = lzma.decompress(base64.b85decode(b85_orig)).decode("utf-8")

    # 1. Decode & patch _VT_FILES['vt_runner.py']
    m_vtr = re.search(r"'vt_runner\.py'\s*:\s*'([A-Za-z0-9+/=]+)'", body)
    if not m_vtr:
        raise RuntimeError("Could not locate _VT_FILES['vt_runner.py'] inside Cell 34 body!")
    vtr_b64_orig = m_vtr.group(1)
    vtr_src = base64.b64decode(vtr_b64_orig).decode("utf-8")
    vtr_new = vtr_src

    if enable_skip_restpos:
        grp_anchor = "    groups = list(te.groupby('molecule_id', sort=False))"
        if grp_anchor not in vtr_new:
            raise RuntimeError("Expected groups anchor not found in vt_runner.py!")
        vtr_new = vtr_new.replace(grp_anchor, _VT0_ONLY_MIDS_SNIPPET, 1)

    if enable_10226_blend:
        bank_anchor = (
            "    del bank\n"
            "    if dev == 'cuda':\n"
            "        torch.cuda.empty_cache()"
        )
        if bank_anchor not in vtr_new:
            raise RuntimeError("Expected del bank anchor not found in vt_runner.py!")
        vtr_new = vtr_new.replace(bank_anchor, _VT0_BLEND_SNIPPET, 1)

    ast.parse(vtr_new, filename="vt_runner_patched_v6.py")
    vtr_b64_new = base64.b64encode(vtr_new.encode("utf-8")).decode("ascii")
    body_new = body.replace(vtr_b64_orig, vtr_b64_new, 1)

    # 2. Hoist strat calculation BEFORE subprocess.Popen(cmd) in outer _vt_overlay
    if enable_skip_restpos:
        cmd_anchor = (
            "    cmd = [sys.executable, os.path.join(vdir, 'vt_runner.py'), v3code, v3mod, pool, vt, fold0, test, out, str(os.cpu_count() or 4),\n"
            "           json.dumps(cfg), sub_path] + ([] if is_rerun else [str(VT_SMOKE_N)])"
        )
        if cmd_anchor not in body_new:
            raise RuntimeError("Expected cmd anchor not found in Cell 34 _vt_overlay!")

        old_strat_start = "    strat = None                               # rule['strat'] = 'restpos': overlay only where library_max < 0.825, ExtLib left the list alone and every spectrum is positive"
        old_strat_end = "    _probe = VT_RULE.get('mode') in ('vonly', 'vnew') or bool(VT_RULE.get('probe'))   # probe: molecules outside the stratum / not scored count as 'C'"
        if old_strat_start not in body_new or old_strat_end not in body_new:
            raise RuntimeError("Expected post-runner strat block not found in Cell 34 _vt_overlay!")

        # Inject hoisted strat block immediately before cmd = [...]
        body_new = body_new.replace(cmd_anchor, _VT0_HOIST_STRAT_BLOCK + cmd_anchor, 1)
        # Remove the now-redundant post-runner strat recomputation block
        i_start = body_new.index(old_strat_start)
        i_end = body_new.index(old_strat_end)
        body_new = body_new[:i_start] + "    # strat hoisted pre-runner by Ace v6 Cut #3\n" + body_new[i_end:]

    ast.parse(body_new, filename="cell_34_vt0_body_patched_v6.py")

    body_bytes_new = body_new.encode("utf-8")
    b85_new = base64.b85encode(lzma.compress(body_bytes_new, preset=9)).decode("ascii")
    sha_new = hashlib.sha256(body_bytes_new).hexdigest()

    src_new = src.replace(b85_orig, b85_new, 1).replace(sha_orig, sha_new, 1)
    ast.parse(src_new, filename="cell_34_vt0_wrapper_patched_v6.py")
    patched = copy.deepcopy(cell)
    patched["source"] = src_new.splitlines(keepends=True)
    return patched


# ==============================================================================
# Ace v6 Bootstrap + Upgraded M / B / C1 / C2 Cells
# ==============================================================================
def _build_ace_v6_bootstrap_cell(
    cfg: dict[str, Any],
    ace_infer_src: str,
    ace_v6_ext_src: str,
) -> dict[str, Any]:
    """Bootstrap cell (placed BEFORE Cell 7 so v4g Cell 34, VT0 Cell 34 & all Ace stages share ACE_CFG + modules)."""
    ast.parse(ace_infer_src)
    ast.parse(ace_v6_ext_src)
    bundle = {
        "ace_infer.py": _v5._minify_python_for_embed(ace_infer_src),
        "ace_v6_ext.py": _v5._minify_python_for_embed(ace_v6_ext_src),
    }
    bundle_bytes = json.dumps(bundle, separators=(",", ":")).encode("utf-8")
    bundle_b85 = base64.b85encode(lzma.compress(bundle_bytes, preset=9)).decode("ascii")
    cfg_json = json.dumps(cfg, separators=(",", ":"))
    rt = cfg.get("runtime_surgery") or {}
    fpi_flag = "1" if bool(rt.get("patch_v4g_pubchem_fpi", True)) else "0"
    vt0_10226_flag = "1" if bool(rt.get("patch_vt0_10226_logits", True)) else "0"
    vt0_skip_flag = "1" if bool(rt.get("patch_vt0_skip_restpos", True)) else "0"
    s2_off = float((cfg.get("spec2fp_10226") or {}).get("logit_offset", 1.00))
    ul_off = float((cfg.get("ultrams_10226") or {}).get("logit_offset", 1.00))

    src = f"""# ===== Team Ace v6 Bootstrap: Config + Self-Contained Module Loader =====
import base64 as _ace_b64, importlib as _ace_il, json as _ace_json, lzma as _ace_lz, os as _ace_os, sys as _ace_sys
from pathlib import Path as _ace_Path

ACE_CFG = _ace_json.loads(r'''{cfg_json}''')
_ACE_STATE = {{}}
_ACE_BUNDLE_Z = {bundle_b85!r}


def _ace_load_modules(work='/kaggle/working'):
    model_dir = _ace_Path(ACE_CFG.get('model_dir', '/kaggle/input/casmi26-ace-models/pytorch/v1/5'))
    _ace_os.environ['ACE_MODEL_DIR'] = str(model_dir)
    _ace_os.environ['ACE_WORK_DIR'] = str(work)
    _ace_os.environ['ACE_V5_PUBCHEM_FPI'] = '{fpi_flag}'
    _ace_os.environ['ACE_V6_VT0_10226'] = '{vt0_10226_flag}'
    _ace_os.environ['ACE_V6_VT0_SKIP_RESTPOS'] = '{vt0_skip_flag}'
    _ace_os.environ['ACE_V6_S2_OFFSET'] = '{s2_off:.4f}'
    _ace_os.environ['ACE_V6_UL_OFFSET'] = '{ul_off:.4f}'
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
    import ace_v6_ext
    ace_v6_ext = _ace_il.reload(ace_v6_ext)
    return ace_infer, ace_v6_ext


ace_infer, ace_v6_ext = _ace_load_modules(str(globals().get('ROOT', '/kaggle/working')))
ace_v5_ext = ace_v6_ext  # backward-compatible alias
_idx_p, _meta_p = ace_infer.discover_extlib_mega_files(ACE_CFG['model_dir'])
print(
    '[ace-v6] loaded from', ace_infer.__file__, '| ext=', ace_v6_ext.__file__,
    '| glpn=', len(ace_infer.discover_glacier_checkpoints(ACE_CFG['model_dir'])),
    '| icepn=', len(ace_infer.discover_iceberg_checkpoints(ACE_CFG['model_dir'])),
    '| fiora_v2=', len(ace_infer.discover_fiora_checkpoints(ACE_CFG['model_dir'])),
    '| icx=', len(ace_infer.discover_isomercross_checkpoints(ACE_CFG['model_dir'])),
    '| s2_10226_v2=', len(ace_infer.discover_spec2fp_10226_checkpoints(ACE_CFG['model_dir'])),
    '| ul_10226_v2=', len(ace_infer.discover_ultrams_10226_checkpoints(ACE_CFG['model_dir'])),
    '| extlib_mega=', bool(_idx_p and _meta_p),
    flush=True,
)
"""
    ast.parse(src)
    return _v5._make_cell("code", src)


def _build_upgrade_m_cell_v6() -> dict[str, Any]:
    """Upgrade M — ExtLib-Mega-Clean Two-Band Gate (uses ace_v6_ext, bounded TE 64/64)."""
    cell = _v5._build_upgrade_m_cell()
    # Upgrade M in v5 already calls ace_v5_ext (aliased to ace_v6_ext) with SetMaxTautomers(64) & SetMaxTransforms(64)
    return cell


def _build_upgrade_b_cell_v6() -> dict[str, Any]:
    """Upgrade B (v6) — 10,226-Bit Inverse-FP v2 (S2 z+1.00 + UL z+1.00) + mol_mode_group cache."""
    src = """# ===== Upgrade B: 10,226-Bit Inverse-FP v2 (Spec2FP v2 z+1.00 + UltraMS v2 z+1.00, inst_id=0, bpi=-1.0) =====
def _ace_run_upgrade_b(work=None):
    import gc, json, os, time, traceback
    from pathlib import Path
    import pandas as pd

    t0 = time.time()
    work = str(work or globals().get('ROOT', '/kaggle/working'))
    s10_cfg = ACE_CFG.get('spec2fp_10226', {})
    u10_cfg = ACE_CFG.get('ultrams_10226', {})
    ext = globals().get('ace_v6_ext') or globals().get('ace_v5_ext')

    s10_audit = {'stage': 'upgrade_b_spec2fp_10226_v2', 'status': 'init'}
    u10_audit = {'stage': 'upgrade_b_ultrams_10226_v2', 'status': 'init'}

    is_rerun = bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))
    s10_on = bool(s10_cfg.get('enabled', True)) and ext is not None
    u10_on = bool(u10_cfg.get('enabled', True)) and ext is not None

    s10_ckpts = ace_infer.discover_spec2fp_10226_checkpoints(ACE_CFG['model_dir']) if s10_on else []
    u10_ckpts = ace_infer.discover_ultrams_10226_checkpoints(ACE_CFG['model_dir']) if u10_on else []

    _ACE_STATE.update(
        s2fp10226_bz={}, s2fp10226_cos={}, s2fp10226_fused={},
        ultrams10226_bz={}, ultrams10226_cos={}, ultrams10226_fused={},
        mol_mode_group={},
    )
    if not s10_on:
        s10_audit['status'] = 'disabled'
    elif not s10_ckpts:
        s10_audit['status'] = 'no_checkpoints'
    if not u10_on:
        u10_audit['status'] = 'disabled'
    elif not u10_ckpts:
        u10_audit['status'] = 'no_checkpoints'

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

        # Always compute per-molecule mode_group ('pos_only' / 'neg_only' / 'dual_mode') for Mode-Aware Clean C1!
        if ext is not None:
            _ACE_STATE['mol_mode_group'] = ext.compute_query_mode_groups(test_df)
            _ACE_STATE['mol_mass'] = ext.compute_query_mol_masses(test_df, apply_timstof_pos_efix=True)

        if not any((s10_ckpts, u10_ckpts)):
            print('[ace-B-v6] no 10226 checkpoints enabled/found; cached mol_mode_group=', len(_ACE_STATE['mol_mode_group']), flush=True)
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
            t_s10 = time.time()
            res10 = ext.run_spec2fp_10226(
                test_df=test_df,
                cands_by_mid=fc_cands,
                model_dir=ACE_CFG['model_dir'],
                ckpt_paths=s10_ckpts,
                device=dev_str,
                logit_offset=float(s10_cfg.get('logit_offset', 1.00)),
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
            s10_audit['wall_s'] = round(time.time() - t_s10, 2)
            gc.collect()

        if u10_ckpts:
            t_u10 = time.time()
            res_u10 = ext.run_ultrams_10226(
                test_df=test_df,
                cands_by_mid=fc_cands,
                model_dir=ACE_CFG['model_dir'],
                ckpt_paths=u10_ckpts,
                device=dev_str,
                logit_offset=float(u10_cfg.get('logit_offset', 1.00)),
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
            if res_u10.get('fp10226_cache') is not None:
                fp10226_cache = res_u10['fp10226_cache']
                _ACE_STATE['fp10226_cache'] = fp10226_cache
            u10_audit.update(res_u10['meta'])
            u10_audit['wall_s'] = round(time.time() - t_u10, 2)
            gc.collect()
    except Exception as exc:
        traceback.print_exc()
        s10_audit['status'] = f'error: {repr(exc)[:200]}'
        if not is_rerun:
            raise
    finally:
        _ACE_STATE['s2fp10226_audit'] = s10_audit
        _ACE_STATE['ultrams10226_audit'] = u10_audit
        Path(work, 'ace_spec2fp_10226_audit.json').write_text(json.dumps(s10_audit, indent=2), encoding='utf-8')
        Path(work, 'ace_ultrams_10226_audit.json').write_text(json.dumps(u10_audit, indent=2), encoding='utf-8')
        print('[ace-B-v6] S2=', json.dumps(s10_audit), '| UL=', json.dumps(u10_audit), '| modes=', len(_ACE_STATE.get('mol_mode_group') or {}), flush=True)
    return s10_audit


_ace_run_upgrade_b()
"""
    return _v5._compress_code_cell(src, "Upgrade B: 10,226-Bit Inverse-FP v2 (S2 z+1.00 + UL z+1.00) + Mode Cache")


def _build_upgrade_c1_cell_v6() -> dict[str, Any]:
    """Upgrade C1 (v6) — Clean Mode-Aware Fusion (pos_only / neg_only / dual_mode, unit_var=False, sum=1.00)."""
    src = """# ===== Upgrade C1: Ace v6 Mode-Aware Clean Isomer Fusion (Ranks 2-25, KEEP1, unit_var=False, BEFORE STRAT) =====
def _ace_run_upgrade_c1(work=None):
    import json, math, os, re, shutil, sys, time, traceback
    from pathlib import Path
    import pandas as pd

    t0 = time.time()
    work = str(work or globals().get('ROOT', '/kaggle/working'))
    cfg = ACE_CFG.get('fusion', {})
    audit = {
        'stage': 'upgrade_c1_v6_mode_aware_fusion',
        'status': 'init',
        'mode_specific': bool(cfg.get('mode_specific', True)),
        'n_mode_pos_only': 0,
        'n_mode_neg_only': 0,
        'n_mode_dual_mode': 0,
        'n_pos_ice_gl': 0,
        'n_blind_with_both': 0,
        'n_with_fiora': 0,
        'n_with_isomercross': 0,
        'n_with_s2fp': 0,
        'n_with_ultrams': 0,
        'n_changed_vs_e160': 0,
        'n_r1_changed': 0,
    }
    if not cfg.get('enabled', True):
        audit['status'] = 'disabled'
        print('[ace-C1-v6]', json.dumps(audit), flush=True)
        return audit

    is_rerun = bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))
    ext = globals().get('ace_v6_ext') or globals().get('ace_v5_ext')
    glpn_out = _ACE_STATE.get('gl_posneg') or {}
    icepn_out = _ACE_STATE.get('ice_posneg') or {}
    fiora_out = _ACE_STATE.get('fiora_posneg') or {}
    s10_ch = str(ACE_CFG.get('spec2fp_10226', {}).get('channel', 'fused'))
    s10_out = _ACE_STATE.get(f's2fp10226_{s10_ch}') or _ACE_STATE.get('s2fp10226_fused') or {}
    s10_bz_out = _ACE_STATE.get('s2fp10226_bz') or {}
    u10_ch = str(ACE_CFG.get('ultrams_10226', {}).get('channel', 'fused'))
    u10_out = _ACE_STATE.get(f'ultrams10226_{u10_ch}') or _ACE_STATE.get('ultrams10226_fused') or {}
    u10_bz_out = _ACE_STATE.get('ultrams10226_bz') or {}
    icx_out = _ACE_STATE.get('isomercross') or {}
    mol_mass_map = _ACE_STATE.get('mol_mass') or {}
    mol_ha_map = _ACE_STATE.get('mol_heavy_atoms') or {}
    mol_mode_map = dict(_ACE_STATE.get('mol_mode_group') or {})
    high_mass_da = float(cfg.get('high_mass_da', 550.0))

    if not any((glpn_out, icepn_out, fiora_out, s10_out, u10_out, icx_out)):
        audit['status'] = 'skipped_no_new_signals'
        print('[ace-C1-v6]', json.dumps(audit), flush=True)
        return audit

    S = globals().get('_C2_E160_STATE') or {}
    fc_cands = S.get('_fc_cands_by_mid')
    fms_by_mid = S.get('_fms_by_mid')
    seps_by_mid = S.get('_seps_by_mid') or {}
    ice_cands = S.get('_ice_cands_by_mid') or {}
    gl_pkg = S.get('_gl_pkg')

    if not isinstance(fc_cands, dict) or not isinstance(fms_by_mid, dict):
        audit['status'] = 'skipped_missing_e160_state'
        print('[ace-C1-v6]', json.dumps(audit), flush=True)
        return audit

    try:
        if gl_pkg and gl_pkg not in sys.path:
            sys.path.insert(0, gl_pkg)
        import gl_fuse as _gl_fuse

        # Populate mol_mode_group from test.parquet if Upgrade B was skipped/disabled
        if not mol_mode_map and ext is not None:
            try:
                comp = globals().get('COMP', None)
                tpq = (Path(str(comp)) / 'test.parquet') if comp is not None else None
                if tpq is not None and tpq.is_file():
                    mol_mode_map = ext.compute_query_mode_groups(pd.read_parquet(tpq))
                    _ACE_STATE['mol_mode_group'] = mol_mode_map
            except Exception:
                pass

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
        assert not unit_var, 'Ace v6 strictly requires unit_var_composite=False!'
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

        mode_table = cfg.get('mode_weights') or (ext.V6_MODE_C1_WEIGHTS if ext is not None else {})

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
            d_icx = icx_out.get(mid) or {}
            d_v10 = v10_out.get(mid) or {}
            d_v9 = v9_out.get(mid) or {}
            d_cp = cp_out.get(mid) or {}
            d_v11 = v11_out.get(mid) or {}

            is_cov_e160 = mid in e160_cov_mids
            if is_cov_e160:
                audit['n_pos_ice_gl'] += 1
            else:
                audit['n_blind_with_both'] += 1

            pool_smis = top25[1:] if (keep1 and len(top25) > 2) else top25
            if _has_cov(d_fiora, pool_smis):
                audit['n_with_fiora'] += 1
            if _has_cov(d_icx, pool_smis):
                audit['n_with_isomercross'] += 1
            if _has_cov(d_s10, pool_smis):
                audit['n_with_s2fp'] += 1
            if _has_cov(d_u10, pool_smis):
                audit['n_with_ultrams'] += 1

            mg = mol_mode_map.get(mid)
            if mg not in ('pos_only', 'neg_only', 'dual_mode'):
                mg = 'pos_only' if is_cov_e160 else 'neg_only'
            audit[f'n_mode_{mg}'] = audit.get(f'n_mode_{mg}', 0) + 1

            if ext is not None and mode_specific:
                wmap = ext.select_v6_c1_weights(
                    mg, cfg_fusion=cfg, neutral_mass=m_da, max_heavy_atoms=ha_m, high_mass_da=high_mass_da
                )
            else:
                wmap = dict(mode_table.get(mg) or mode_table.get('pos_only') or {})
                if ext is not None and (is_hm or ha_m > 64):
                    wmap = ext.adjust_fusion_weights_for_mass(
                        wmap, neutral_mass=m_da, max_heavy_atoms=ha_m, high_mass_da=high_mass_da
                    )
            if is_hm or ha_m > 64:
                audit['n_high_mass_routed'] = audit.get('n_high_mass_routed', 0) + 1

            dmap = {
                'gl_posneg': d_glpn, 'fiora_posneg': d_fiora, 'ice_posneg': d_icepn,
                'v10': d_v10, 'v9': d_v9, 'cp': d_cp, 'v11': d_v11,
                's2fp_10226': d_s10, 'ultrams_10226': d_u10, 'isomercross': d_icx,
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
        print('[ace-C1-v6]', json.dumps(audit), flush=True)
    return audit


_ace_run_upgrade_c1()
"""
    return _v5._compress_code_cell(src, "Upgrade C1: Ace v6 Mode-Aware Clean Isomer Fusion (pos/neg/dual, unit_var=False)")


def _build_upgrade_c2_cell_v6() -> dict[str, Any]:
    """Upgrade C2 (v6) — Blind (sanpier_verbatim) + Covered (v6_v10_aware_unlock with rank1_not_library_hit guard)."""
    src = """# ===== Upgrade C2: Ace v6 Blind + Live V10-Aware Covered Rank-1 Unlock (AFTER STRAT) =====
import collections as _c2c, json as _c2j, math as _c2m, os as _c2o, time as _c2t, traceback as _c2tb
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


def _c2_rank1_lib_hits(work, guard_thr):
    # Per-candidate library hit lookup from frozen_candidate_evidence.parquet (rank1_not_library_hit guard)
    hits = {}
    if guard_thr is None:
        return hits
    p = _c2o.path.join(work, 'frozen_candidate_evidence.parquet')
    if not _c2o.path.isfile(p):
        return hits
    try:
        ev = _c2pd.read_parquet(p, columns=['molecule_id', 'smiles', 'library_max'])
        sub_ev = ev[ev['library_max'].astype(float) >= float(guard_thr)]
        for r in sub_ev.itertuples(index=False):
            hits.setdefault(str(r.molecule_id), set()).add(str(r.smiles))
    except Exception:
        pass
    return hits


def _ace_c2_is_covered_mid(mid, S):
    cov_set = S.get('_e160_covered_mids')
    if isinstance(cov_set, (set, list, tuple)) and len(cov_set) > 0:
        return str(mid) in cov_set
    di = (S.get('_ice_out') or {}).get(mid) or {}
    dg = (S.get('_gl_out') or {}).get(mid) or {}
    return any(v is not None for v in di.values()) or any(v is not None for v in dg.values())


def _ace_c2_select_blind_sanpier_verbatim(final, S, lib, guard, formula, key, deadline, extlib_hits=None):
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


def _ace_c2_select_covered_v6(
    final, S, ace_state, lib, guard, formula, key, cfg, deadline,
    weak_mids=None, extlib_hits=None, rank1_lib_hits=None,
):
    if not cfg.get('enable_covered_swap', False) or int(cfg.get('cap_covered', 0)) <= 0:
        return [], _c2c.Counter(disabled=1)

    cov_mode = str(cfg.get('covered_consensus_mode', 'v6_v10_aware_unlock'))
    v10_all = S.get('_v10_out') or {}
    glpn_all = ace_state.get('gl_posneg') or {}
    fiora_all = ace_state.get('fiora_posneg') or {}
    icepn_all = ace_state.get('ice_posneg') or {}
    s10_all = ace_state.get('s2fp10226_fused') or {}
    s10_bz_all = ace_state.get('s2fp10226_bz') or {}
    u10_all = ace_state.get('ultrams10226_fused') or {}
    u10_bz_all = ace_state.get('ultrams10226_bz') or {}
    mol_mass_map = ace_state.get('mol_mass') or {}
    mol_ha_map = ace_state.get('mol_heavy_atoms') or {}
    high_mass_da = float(cfg.get('high_mass_da', 550.0))

    cov_max_rank = int(cfg.get('covered_max_rank', 25))
    cov_temp = max(0.10, float(cfg.get('covered_temp', 0.50)))
    tau_p = float(cfg.get('covered_tau_p', 0.30))
    tau_fwd = float(cfg.get('covered_tau_fwd', 0.75))
    min_agree = int(cfg.get('covered_min_agree', 5))
    req_r1_not_lib = bool(cfg.get('rank1_not_library_hit', True))
    agree_models = tuple(cfg.get('agree_models') or ('gl_posneg', 'fiora_posneg', 'ice_posneg', 's2fp_10226', 'ultrams_10226'))
    fwd_models = tuple(cfg.get('fwd_models') or ('gl_posneg', 'fiora_posneg'))
    p_weights = dict(cfg.get('p_weights') or {
        'gl_posneg': 0.28, 'fiora_posneg': 0.24, 'v10': 0.28,
        's2fp_10226': 0.13, 'ultrams_10226': 0.07,
    })

    ext = globals().get('ace_v6_ext') or globals().get('ace_v5_ext')
    st, out = _c2c.Counter(), []

    for mid, L0 in final.items():
        if _c2t.time() > deadline:
            raise _C2Abort('time guard in covered swap')
        L = list(dict.fromkeys(L0[:25]))
        if len(L) < 2 or L[0] in _C2_BAD:
            continue
        if not _ace_c2_is_covered_mid(mid, S):
            continue
        st['lists'] += 1
        lead = L[0]

        # Strict rank1_not_library_hit guard: block library hits, ExtLib Rank-1, ExtLib-Mega Band-1, and weak mols
        is_r1_lib = bool(
            req_r1_not_lib and (
                (extlib_hits and mid in extlib_hits)
                or (rank1_lib_hits and lead in (rank1_lib_hits.get(mid) or ()))
            )
        )
        if is_r1_lib:
            st['rank1_library_hit'] += 1
            continue
        if guard is not None and lib.get(mid, 0.0) >= guard:
            st['lib_guarded'] += 1
            continue
        if weak_mids and mid in weak_mids:
            st['weak_guarded'] += 1
            continue

        fl = formula(lead)
        pool = L[1:cov_max_rank] if cov_max_rank >= 2 else L[1:]
        same = [s for s in pool if s not in _C2_BAD and fl and formula(s) == fl]
        if not same:
            st['no_isomer'] += 1
            continue
        st['with_isomer'] += 1
        sf_smis = [lead] + same

        m_da = mol_mass_map.get(mid)
        ha_m = int(mol_ha_map.get(mid, 0))
        is_hm = bool(m_da is not None and float(m_da) > high_mass_da)
        d_s10 = (s10_bz_all.get(mid) or s10_all.get(mid) or {}) if is_hm else (s10_all.get(mid) or {})
        d_u10 = (u10_bz_all.get(mid) or u10_all.get(mid) or {}) if is_hm else (u10_all.get(mid) or {})

        score_dicts = {
            'v10': v10_all.get(mid) or {},
            'gl_posneg': glpn_all.get(mid) or {},
            'fiora_posneg': fiora_all.get(mid) or {},
            'ice_posneg': icepn_all.get(mid) or {},
            's2fp_10226': d_s10,
            'ultrams_10226': d_u10,
        }
        canon_keys = {s: key(s) for s in sf_smis}

        if cov_mode in ('v6_v10_aware_unlock', 'v6_v10_unlock') and ext is not None:
            entry, reason = ext.evaluate_v6_v10_unlock_group(
                sf_smis=sf_smis,
                score_dicts=score_dicts,
                lib_cos=lib.get(mid, 0.0),
                lib_guard=guard,
                p_weights=p_weights,
                temp=cov_temp,
                tau_p=tau_p,
                tau_fwd=tau_fwd,
                min_agree=min_agree,
                agree_models=agree_models,
                fwd_models=fwd_models,
                max_heavy_atoms=ha_m,
                canon_keys=canon_keys,
                rank1_is_library_hit=is_r1_lib,
            )
            if entry is None:
                st[reason] += 1
                continue
            st['eligible'] += 1
            out.append(dict(
                mid=mid,
                lead=entry['lead'],
                chal=entry['chal'],
                rank=L.index(entry['chal']) + 1,
                metric=round(float(entry['p_gap']), 6),
                second=round(float(entry['fwd_gap']), 6),
                n_agree=int(entry['n_agree']),
                n_avail=int(entry['n_avail']),
                lib=round(lib.get(mid, 0.0), 4),
                branch='covered_v6_v10_unlock',
                dz=entry['dz'],
            ))
        else:
            st['unsupported_cov_mode'] += 1
            continue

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
    blind_rule = str(cfg.get('blind_rule') or 'sanpier_verbatim')
    audit = dict(
        stage='upgrade_c2_v6_rank1_swap', rerun=rerun, session_h=round(el, 3),
        cap_blind=int(cfg.get('cap_blind', 15)), cap_covered=int(cfg.get('cap_covered', 10)),
        lib_guard=cfg.get('lib_guard', 0.825),
        covered_lib_guard=cfg.get('covered_lib_guard', 0.75),
        rank1_not_library_hit=bool(cfg.get('rank1_not_library_hit', True)),
        blind_rule=blind_rule,
        covered_mode=cfg.get('covered_consensus_mode', 'v6_v10_aware_unlock'),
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
        cov_guard = cfg.get('covered_lib_guard', 0.75) if rerun else None
        try:
            weak_mids = set(g['_weak_group'](work)) if callable(g.get('_weak_group')) else set()
        except Exception:
            weak_mids = set()
        extlib_hits = set(_c2_extlib_r1_hits(work)) | set(ace_state.get('extlib_mega_band1_mids') or ())
        rank1_lib_hits = _c2_rank1_lib_hits(work, cov_guard) if bool(cfg.get('rank1_not_library_hit', True)) else {}
        audit['weak_group_size'] = len(weak_mids)
        audit['extlib_r1_hits'] = len(extlib_hits)
        audit['rank1_lib_hit_mols'] = len(rank1_lib_hits)

        sel_all = []
        if cfg.get('enable_blind_swap', True) and int(cfg.get('cap_blind', 15)) > 0:
            eb, sb = _ace_c2_select_blind_sanpier_verbatim(
                final, S, lib, guard, formula, key, deadline, extlib_hits=extlib_hits,
            )
            cap_b = int(cfg.get('cap_blind', 15))
            audit['blind_stats'] = dict(sb, eligible=len(eb), fired=min(len(eb), cap_b))
            sel_all.extend(eb[:cap_b])
        if cfg.get('enable_covered_swap', False) and int(cfg.get('cap_covered', 0)) > 0:
            ec, sc = _ace_c2_select_covered_v6(
                final, S, ace_state, lib, cov_guard, formula, key, cfg, deadline,
                weak_mids=weak_mids, extlib_hits=extlib_hits, rank1_lib_hits=rank1_lib_hits,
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
        print('[ace-C2-v6] commit dry run ok (submission.csv unchanged): would fire', len(picks), '| reason:', reason, flush=True)
        return audit
    if not picks:
        print('[ace-C2-v6] NO CHANGE (list kept):', reason, flush=True)
        return audit

    sub.to_csv(_c2o.path.join(work, 'submission_pre_c2probe.csv'), index=False)
    tmp = sub_path + '.c2_tmp'
    res.to_csv(tmp, index=False)
    assert _c2pd.read_csv(tmp, dtype=str, keep_default_na=False).equals(res)
    _c2o.replace(tmp, sub_path)
    print('[ace-C2-v6] swap written: fires', len(picks), '|', _c2j.dumps({k: audit[k] for k in audit if k != 'fired'}, default=str), flush=True)
    for e in audit.get('fired', []):
        print('[ace-C2-v6]', _c2j.dumps(e, default=str), flush=True)
    return audit


if __name__ != 'c2_test':
    try:
        _ace_c2_run()
    except Exception:
        _c2tb.print_exc()
        if not IS_RERUN:
            raise
        print('[ace-C2-v6] unexpected error: submission.csv preserved', flush=True)
"""
    return _v5._compress_code_cell(src, "Upgrade C2: Ace v6 Blind + Live V10-Aware Covered Rank-1 Unlock (AFTER STRAT)")


# ==============================================================================
# Full Ace v6 Notebook Assembler
# ==============================================================================
def build_notebook_v6(
    base_nb_path: Path,
    base_meta_path: Path,
    cfg: dict[str, Any],
    ace_infer_path: Path,
    ace_v6_ext_path: Path,
    out_dir: Path,
    kernel_slug: str,
    title: str,
    is_private: bool = True,
) -> tuple[Path, Path]:
    nb = json.loads(base_nb_path.read_text(encoding="utf-8"))
    cells = nb["cells"]
    assert len(cells) == 43, f"Expected 43 cells in sanpier-0531 base, got {len(cells)}"

    # Verify sanpier-0531 anchor cells before splicing
    assert "analog_cands.json" in "".join(cells[33]["source"]), "Cell 33 anchor mismatch"
    assert "b85decode(" in "".join(cells[34]["source"]), "Cell 34 (VT0) anchor mismatch"
    assert "submission_pre_overlay.csv" in "".join(cells[36]["source"]), "Cell 36 anchor mismatch"
    assert "_E160_CELL35_Z" in "".join(cells[37]["source"]), "Cell 37 anchor mismatch"
    assert "def _weak_group" in "".join(cells[38]["source"]), "Cell 38 anchor mismatch"
    assert "STRAT_ON" in "".join(cells[39]["source"]), "Cell 39 anchor mismatch"
    assert "_C2_E160_STATE" in "".join(cells[41]["source"]), "Cell 41 anchor mismatch"
    assert "000-v66ag-proof.json" in "".join(cells[42]["source"]), "Cell 42 anchor mismatch"

    ace_infer_src = ace_infer_path.read_text(encoding="utf-8")
    ace_v6_ext_src = ace_v6_ext_path.read_text(encoding="utf-8")

    rt_cfg = cfg.get("runtime_surgery") or {}
    patch_v4g_fpi = bool(rt_cfg.get("patch_v4g_pubchem_fpi", True))
    patch_vt0_10226 = bool(rt_cfg.get("patch_vt0_10226_logits", True))
    patch_vt0_skip = bool(rt_cfg.get("patch_vt0_skip_restpos", True))
    skip_e160_ig = bool(rt_cfg.get("skip_e160_redundant_ice_gl", True))

    cell7_out = _patch_v4g_cell34_in_cell7_v6(cells[7]) if patch_v4g_fpi else copy.deepcopy(cells[7])
    cell33_out = _v5._patch_analog_cell(cells[33]) if _v5._is_upstream_rescue_enabled(cfg) else copy.deepcopy(cells[33])
    cell34_out = _patch_vt0_cell(
        cells[34], enable_10226_blend=patch_vt0_10226, enable_skip_restpos=patch_vt0_skip
    )
    cell37_patched = _v5._patch_e160_cell(cells[37], skip_redundant_ice_gl=skip_e160_ig)
    cell39_patched = _v5._patch_strat_cell(cells[39])

    sw = cfg.get("swap") or {}
    vt0_desc = (
        "Hoisted `ONLY_MIDS` (`notrestpos`, `-15-25m` saved) + 3-way v2 10,226-bit blend."
        if patch_vt0_10226
        else "Hoisted `ONLY_MIDS` (`notrestpos`, `-15-25m` saved); original `FPNet` logits preserved (`patch_vt0_10226_logits=false`)."
    )
    c2_desc = (
        f"`v6_v10_aware_unlock` (`K={sw.get('covered_min_agree')}/5`, `tau_p={sw.get('covered_tau_p')}`, `tau_fwd={sw.get('covered_tau_fwd')}`, `cap_covered={sw.get('cap_covered')}`, `rank1_not_library_hit=True`)."
        if sw.get("enable_covered_swap") and int(sw.get("cap_covered", 0)) > 0
        else f"`sanpier_verbatim` blind-only (`cap_blind={sw.get('cap_blind', 15)}`, `cap_covered=0`)."
    )
    cell_ace_md = _v5._make_cell(
        "markdown",
        f"## Team Ace v6 Upgrades (`{cfg.get('version_tag', 'ace_v6')}`)\n\n"
        "- **Cut #1 (`e160` Cell 37)**: Skip redundant `[M+H]+` ICE/GL (`-30-45m`, exports `_e160_covered_mids`).\n"
        "- **Cut #2 (`v4g` Cell 34 PubChem 105.9M)**: `FingerprintIndex` single-pass decoupled 3-way v2 ranking (`Spec2FP v2 + UltraMS v2 + FPNet`, `z+1.00`) + exact unmodified `z_fpn` gate parity (`best_pool_fz`, `fz_top`, `raw_fz`, & ECFP4 Pass-1 untruncated `S_fpn`).\n"
        f"- **Cut #3 (`VT0` Cell 34 Virtual NPs 47.7M)**: {vt0_desc}\n"
        f"- **Model (`{cfg.get('model_source_slug', 'nischaydnk/casmi26-ace-models/pyTorch/v1/5')}`)**: `FIORA-PosNeg v2` 5f, `Spec2FP-10226 v2` 5f, `UltraMS-10226 v2` 3f, `GLACIER-PosNeg` 5f, `ICEBERG-PosNeg` 5f, `IsomerCross-Pro` 5f, `ExtLib-Mega-Clean`.\n"
        f"- **Mode-Aware Clean C1 + C2**: `pos_only/neg_only/dual_mode` (`unit_var=False`, `sum=1.00`); {c2_desc}\n",
    )
    cell_ace_boot = _build_ace_v6_bootstrap_cell(cfg, ace_infer_src, ace_v6_ext_src)
    cell_up_m = _build_upgrade_m_cell_v6()
    cell_up_g = _v5._build_upgrade_g_cell()
    cell_up_f = _v5._build_upgrade_f_cell()
    cell_up_a = _v5._build_upgrade_a_cell()
    cell_up_d = _v5._build_upgrade_d_cell()
    cell_up_b = _build_upgrade_b_cell_v6()
    cell_up_c1 = _build_upgrade_c1_cell_v6()
    cell_up_c2_md = _v5._make_cell(
        "markdown",
        "## Upgrade C2: Ace v6 Blind + Live V10-Aware Covered Rank-1 Unlock (Post-STRAT)\n",
    )
    cell_up_c2 = _build_upgrade_c2_cell_v6()

    post_e160_cells = [
        cell_up_m,
        cell_up_g,
        cell_up_f,
        cell_up_a,
        cell_up_d,
        cell_up_b,
        cell_up_c1,
    ]
    pre_e160_cells = [cell_ace_md]

    new_cells = (
        cells[:7]
        + [cell_ace_boot, cell7_out]
        + cells[8:33]
        + [cell33_out, cell34_out]
        + cells[35:37]
        + pre_e160_cells
        + [cell37_patched]
        + post_e160_cells
        + [cells[38], cell39_patched]
        + [cell_up_c2_md, cell_up_c2]
        + [cells[42]]
    )

    out_nb = copy.deepcopy(nb)
    out_nb["cells"] = new_cells

    for idx, c in enumerate(out_nb["cells"]):
        if c.get("cell_type") == "code":
            ast.parse("".join(c.get("source", [])), filename=f"v6_cell_{idx:02d}.py")

    out_dir.mkdir(parents=True, exist_ok=True)
    nb_fname = f"{kernel_slug.split('/')[-1]}.ipynb"
    out_nb_path = out_dir / nb_fname
    nb_json = json.dumps(out_nb, separators=(",", ":"))
    out_nb_path.write_text(nb_json, encoding="utf-8")
    nb_bytes = out_nb_path.stat().st_size
    assert nb_bytes < 1_048_576, f"Generated notebook {out_nb_path} exceeds Kaggle 1 MiB limit: {nb_bytes:,} bytes!"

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
    p = argparse.ArgumentParser(description="Build Team Ace v6 Kaggle submission notebooks from sanpier-0531")
    p.add_argument("--base-nb", type=Path, default=DEFAULT_BASE_NB)
    p.add_argument("--base-meta", type=Path, default=DEFAULT_BASE_META)
    p.add_argument("--ace-infer", type=Path, default=DEFAULT_ACE_INFER)
    p.add_argument("--ace-v6-ext", type=Path, default=DEFAULT_ACE_V6_EXT)
    p.add_argument("--config", type=Path, default=None, help="Single v6 JSON config to build")
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--kernel-slug", type=str, default=None)
    p.add_argument("--title", type=str, default=None)
    p.add_argument("--all", action="store_true", help="Build both v6a-sniper and v6b-balanced notebooks")
    p.add_argument("--public", action="store_true", help="Mark kernel public (default: private)")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    targets: list[tuple[Path, Path, str, str]] = []
    if args.all or args.config is None:
        targets = [
            (
                SCRIPT_DIR / "v6a_sniper_config.json",
                SCRIPT_DIR / "build" / "casmi26-ace-v6a-sniper",
                "nischaydnk/casmi26-ace-v6a-sniper",
                "CASMI26 Ace v6a Sniper | v2 10226 + VT0 + Mode-C1 + V10-Unlock K=5/5",
            ),
            (
                SCRIPT_DIR / "v6b_balanced_config.json",
                SCRIPT_DIR / "build" / "casmi26-ace-v6b-balanced",
                "nischaydnk/casmi26-ace-v6b-balanced",
                "CASMI26 Ace v6b Balanced | v2 10226 + VT0 + Mode-C1 + V10-Unlock K=4/5",
            ),
            (
                SCRIPT_DIR / "v6c_clean_recovery_config.json",
                SCRIPT_DIR / "build" / "casmi26-ace-v6c-clean-recovery",
                "nischaydnk/casmi26-ace-v6c-clean-recovery",
                "CASMI26 Ace v6c Clean Recovery | Decoupled PubChem Gate Parity + Mode-C1",
            ),
        ]
    else:
        assert args.out_dir is not None and args.kernel_slug is not None
        targets = [(args.config, args.out_dir, args.kernel_slug, args.title or args.kernel_slug)]

    for cfg_p, out_d, slug, title in targets:
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        nb_p, meta_p = build_notebook_v6(
            base_nb_path=args.base_nb,
            base_meta_path=args.base_meta,
            cfg=cfg,
            ace_infer_path=args.ace_infer,
            ace_v6_ext_path=args.ace_v6_ext,
            out_dir=out_d,
            kernel_slug=slug,
            title=title,
            is_private=not args.public,
        )
        nb_obj = json.loads(nb_p.read_text(encoding="utf-8"))
        meta_obj = json.loads(meta_p.read_text(encoding="utf-8"))
        print(
            f"[build-v6] SUCCESS: {nb_p} ({len(nb_obj['cells'])} cells, {nb_p.stat().st_size:,} B = {nb_p.stat().st_size / 1e3:.1f} KB < 1 MiB)\n"
            f"[build-v6] Metadata: {meta_p} | id={meta_obj['id']} | models={meta_obj['model_sources']} | "
            f"gpu={meta_obj['enable_gpu']} | internet={meta_obj['enable_internet']} | private={meta_obj['is_private']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
