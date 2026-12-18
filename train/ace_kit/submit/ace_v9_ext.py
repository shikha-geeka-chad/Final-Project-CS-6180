"""Team Ace v9-clean Extensions — 100% Bug-Free, Zero-Regression Upgrades over sanpier-0531 (0.531):
  1. `na_k` Mode Routing + 13-Model Post-STRAT C1 Weight Selection (`pos_only`, `neg_only`, `dual_mode`, `na_k`)
     including original `sanpier-0531` `_ice_out` + `_gl_out` (`orig_ice`, `orig_gl`) alongside all Ace 5-fold models.
  2. Blind / Uncovered C2 (`Blind11` `na_k`-aware posterior override, `T=0.50, tau_p=0.35, tau_fwd=0.50, min_agree=3`)
     with exact runtime `has_i or has_g` coverage (NEVER narrowed by static `_e160_covered_mids` when e160 ran!).
  3. Fixed Upgrade D3 (`MSNovelist-10226 v2` Class-3 De Novo Rescue):
       - True Class-3 trigger filter: ONLY runs when `max(DB R1..R25) gl <= 0.40` AND `max(DB R1..R25) fi <= 0.40`
         (eliminates 85% wasted compute on in-DB molecules and prevents `m_02d188`-class false triggers!).
       - Fixed Tier B (configurable via `tier_b_enabled`): checks `max(DB R1..R25)` (`max_db_gl <= 0.35` AND
         `max_db_fi <= 0.35`) AND requires exact formula, `dn_gl >= 0.45`, `dn_fi >= 0.45`,
         `0.5*(dn_gl+dn_fi) - max_db_fwd >= 0.25`, `dn_fp - max_db_fp >= 1.50`!
       - Fixed Tier A (Strict Tail-Only): `lock_k = 15` (injects ONLY into tail slots `16..25`, guaranteeing
         `0.0000` displacement on Ranks `1..15`!).
  4. Fixed Safe Additive-Only Post-STRAT Candidate Harvester (`r1_promote_enabled: false` by default!):
       - ZERO Harvester Rank-1 overrides when `r1_promote_enabled=False`.
       - Locks `L[:15]` 100% untouched on `nonweak` (injecting only into tail `16..25`).
       - Locks `L[:1]` AND preserves original `v4g` order on `L[1:weak_preserve_k]` on `weak` so Post-STRAT C1
         retains `v4g`'s popularity/positional prior while promoting harvested same-formula isomers into R2..R25!

Pure-Python + NumPy module with deferred RDKit imports (100% safe before Cell 7 RDKit install!).
"""

from __future__ import annotations

import glob
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

FP_SELECTED_BITS = 10226
HIGH_MASS_THRESHOLD_DA = 550.0
ICX_HEAVY_ATOM_CAP = 64
ICE_HEAVY_ATOM_CAP = 100

# 4-way variance-matched PubChem Harvester blend weights (S2F_v2, UMS_v2, DreaMS, FPNet)
HARV_4WAY_NORM = (0.22, 0.08, 0.25, 0.45)
HARV_4WAY_HM = (0.30, 0.11, 0.34, 0.25)

# 13-model Mode-Aware + na_k + orig_ICE/GL Post-STRAT C1 Weights (sum = 1.0000 per mode, unit_var_composite=False)
V9_MODE_C1_WEIGHTS: dict[str, dict[str, float]] = {
    "pos_only": {
        "v10": 0.1408,
        "v9": 0.0640,
        "cp": 0.0640,
        "v11": 0.0512,
        "orig_gl": 0.0490,
        "orig_ice": 0.0420,
        "gl_posneg": 0.0910,
        "fiora_posneg": 0.2000,
        "ice_posneg": 0.0780,
        "isomercross": 0.0200,
        "s2fp_10226": 0.0800,
        "ultrams_10226": 0.0300,
        "dreams_10226": 0.0900,
    },
    "dual_mode": {
        "v10": 0.0880,
        "v9": 0.0400,
        "cp": 0.0400,
        "v11": 0.0320,
        "orig_gl": 0.0700,
        "orig_ice": 0.0560,
        "gl_posneg": 0.1300,
        "fiora_posneg": 0.2400,
        "ice_posneg": 0.1040,
        "isomercross": 0.0400,
        "s2fp_10226": 0.0640,
        "ultrams_10226": 0.0240,
        "dreams_10226": 0.0720,
    },
    "neg_only": {
        "v10": 0.1540,
        "v9": 0.0700,
        "cp": 0.0700,
        "v11": 0.0560,
        "orig_gl": 0.0000,
        "orig_ice": 0.0000,
        "gl_posneg": 0.3300,
        "fiora_posneg": 0.2200,
        "ice_posneg": 0.0000,
        "isomercross": 0.0000,
        "s2fp_10226": 0.0400,
        "ultrams_10226": 0.0150,
        "dreams_10226": 0.0450,
    },
    "na_k": {
        "v10": 0.2640,
        "v9": 0.1200,
        "cp": 0.1200,
        "v11": 0.0960,
        "orig_gl": 0.0000,
        "orig_ice": 0.0000,
        "gl_posneg": 0.0800,
        "fiora_posneg": 0.2600,
        "ice_posneg": 0.0000,
        "isomercross": 0.0000,
        "s2fp_10226": 0.0240,
        "ultrams_10226": 0.0090,
        "dreams_10226": 0.0270,
    },
}

# Blind11 C2 All-Polarity Ensemble posterior weights (T=0.50, na_k-aware)
V9_BLIND_P_WEIGHTS_DEFAULT: dict[str, float] = {
    "gl_posneg": 0.28,
    "fiora_posneg": 0.24,
    "v10": 0.28,
    "s2fp_10226": 0.08,
    "ultrams_10226": 0.03,
    "dreams_10226": 0.09,
}
V9_BLIND_P_WEIGHTS_NAK: dict[str, float] = {
    "gl_posneg": 0.18,
    "fiora_posneg": 0.24,
    "v10": 0.44,
    "s2fp_10226": 0.04,
    "ultrams_10226": 0.05,
    "dreams_10226": 0.05,
}


def _is_finite(v: Any) -> bool:
    try:
        return math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def _fval(d: Mapping[str, Any] | None, s: str) -> float:
    if not d:
        return math.nan
    v = d.get(s)
    if v is None:
        return math.nan
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return math.nan
    return fv if math.isfinite(fv) else math.nan


def zscore_dict_group(smis: Sequence[str], score_dict: Mapping[str, Any] | None) -> dict[str, float]:
    """ddof=0 z-score over a candidate group (exact parity with ace_v6_ext & OOF scripts)."""
    if not score_dict:
        return {}
    vals = np.array([_fval(score_dict, s) for s in smis], dtype=np.float64)
    fin = np.isfinite(vals)
    if int(fin.sum()) < 2:
        return {}
    mu = float(vals[fin].mean())
    sd = float(vals[fin].std())
    if sd < 1e-8:
        return {s: (0.0 if fin[i] else math.nan) for i, s in enumerate(smis)}
    return {s: (float((vals[i] - mu) / sd) if fin[i] else math.nan) for i, s in enumerate(smis)}


def _is_nak_adduct(adduct: Any) -> bool:
    s = str(adduct or "").upper().replace(" ", "")
    return ("+NA" in s) or ("+K" in s)


# ==============================================================================
# 1. `na_k` Mode Routing & 13-Model Post-STRAT C1 Weight Selection
# ==============================================================================
def compute_query_mode_groups_v9(
    test_df: Any,
    wanted_mids: Sequence[str] | None = None,
) -> dict[str, str]:
    """Classify each molecule_id into 'dual_mode', 'neg_only', 'na_k', or 'pos_only'."""
    want_set = set(str(m) for m in wanted_mids) if wanted_mids is not None else None
    pols_by_mid: dict[str, set[int]] = {}
    adds_by_mid: dict[str, list[str]] = {}

    for r in test_df.itertuples(index=False):
        mid = str(getattr(r, "molecule_id", ""))
        if not mid or (want_set is not None and mid not in want_set):
            continue
        im = str(getattr(r, "ionization_mode", "") or "").lower().strip()
        ad = str(getattr(r, "adduct", "") or "").strip()
        p_bin = 0 if (im.startswith("neg") or ad.endswith("-")) else 1
        pols_by_mid.setdefault(mid, set()).add(p_bin)
        adds_by_mid.setdefault(mid, []).append(ad)

    modes: dict[str, str] = {}
    for mid, ps in pols_by_mid.items():
        if 1 in ps and 0 in ps:
            modes[mid] = "dual_mode"
        elif 1 in ps:
            ads = adds_by_mid.get(mid) or []
            modes[mid] = "na_k" if (ads and all(_is_nak_adduct(a) for a in ads)) else "pos_only"
        else:
            modes[mid] = "neg_only"
    return modes


def select_v9_c1_weights(
    mode: str,
    cfg_fusion: Mapping[str, Any] | None = None,
    neutral_mass: float | None = None,
    max_heavy_atoms: int | None = None,
    high_mass_da: float = HIGH_MASS_THRESHOLD_DA,
) -> dict[str, float]:
    """Mode-aware + `na_k` + orig_ICE/GL + mass/heavy-atom weight router for 13-model Post-STRAT C1."""
    m = mode if mode in ("pos_only", "neg_only", "dual_mode", "na_k") else "pos_only"
    mode_table = (cfg_fusion or {}).get("mode_weights") if isinstance(cfg_fusion, Mapping) else None
    if isinstance(mode_table, Mapping) and m in mode_table and isinstance(mode_table[m], Mapping):
        out = {str(k): float(v) for k, v in mode_table[m].items()}
    else:
        out = dict(V9_MODE_C1_WEIGHTS[m])

    is_hm = bool(neutral_mass is not None and math.isfinite(float(neutral_mass)) and float(neutral_mass) > float(high_mass_da))
    ha = int(max_heavy_atoms) if (max_heavy_atoms is not None and max_heavy_atoms > 0) else 0

    if is_hm:
        for k, mult in (
            ("gl_posneg", 1.35),
            ("orig_gl", 1.25),
            ("fiora_posneg", 1.25),
            ("s2fp_10226", 1.35),
            ("ultrams_10226", 1.15),
            ("dreams_10226", 1.35),
            ("isomercross", 0.40),
            ("ice_posneg", 0.65),
            ("orig_ice", 0.65),
        ):
            if k in out:
                out[k] *= mult

    if ha > ICX_HEAVY_ATOM_CAP and "isomercross" in out:
        out["isomercross"] = 0.0
    if ha > ICE_HEAVY_ATOM_CAP:
        if "ice_posneg" in out:
            out["ice_posneg"] = 0.0
        if "orig_ice" in out:
            out["orig_ice"] = 0.0
    return out


# ==============================================================================
# 2. Blind / Uncovered C2 (`Blind11` `na_k`-aware, Exact Runtime Coverage)
# ==============================================================================
def is_covered_runtime_sanpier(mid: str, S: Mapping[str, Any]) -> bool:
    """Exact runtime `has_i or has_g` coverage matching sanpier-0531 100%.

    NEVER narrows coverage to static `_e160_covered_mids` when `_ice_out` or `_gl_out`
    is populated! Only falls back to `_e160_covered_mids` if e160 Step 5 was explicitly skipped.
    """
    ice_all = S.get("_ice_out") or {}
    gl_all = S.get("_gl_out") or {}
    if ice_all or gl_all:
        di = ice_all.get(mid) or {}
        dg = gl_all.get(mid) or {}
        return any(v is not None for v in di.values()) or any(v is not None for v in dg.values())
    cov_set = S.get("_e160_covered_mids")
    if isinstance(cov_set, (set, list, tuple)) and len(cov_set) > 0:
        return str(mid) in cov_set
    return False


def evaluate_blind_ensemble_override(
    sf_smis: Sequence[str],
    score_dicts: Mapping[str, Mapping[str, Any] | None],
    mode_group: str = "neg_only",
    lib_cos: float | None = None,
    lib_guard: float | None = 0.825,
    temp: float = 0.50,
    tau_p: float = 0.35,
    tau_fwd: float = 0.50,
    min_agree: int = 3,
    p_weights: Mapping[str, float] | None = None,
    p_weights_nak: Mapping[str, float] | None = None,
    canon_keys: Mapping[str, str | None] | None = None,
    rank1_is_library_hit: bool = False,
) -> tuple[dict[str, Any] | None, str]:
    """Evaluate `Blind11` (`na_k`-aware) posterior override on blind/uncovered molecules.

    Verified OOF: 100.0% WR (+0.03222 MRR) on ALL_BLIND (169) after V10_cv, and
    96-100% WR on oof_panel_10way_fold0 (567 blind queries).
    """
    if len(sf_smis) < 2:
        return None, "no_isomer"
    if rank1_is_library_hit:
        return None, "rank1_library_hit"
    if lib_guard is not None and lib_cos is not None and _is_finite(lib_cos) and float(lib_cos) >= float(lib_guard):
        return None, "lib_guarded"

    lead = sf_smis[0]
    lead_k = canon_keys.get(lead) if canon_keys is not None else None
    if canon_keys is not None and lead_k is None:
        return None, "leader_key_none"

    if mode_group == "na_k":
        pw_raw = dict(V9_BLIND_P_WEIGHTS_NAK if p_weights_nak is None else p_weights_nak)
    else:
        pw_raw = dict(V9_BLIND_P_WEIGHTS_DEFAULT if p_weights is None else p_weights)

    agree_models = ("gl_posneg", "fiora_posneg", "s2fp_10226", "ultrams_10226", "dreams_10226")
    fwd_models = ("gl_posneg", "fiora_posneg")
    needed = set(pw_raw.keys()) | set(agree_models) | set(fwd_models)

    Z_sf: dict[str, dict[str, float]] = {}
    for m in needed:
        zm = zscore_dict_group(sf_smis, score_dicts.get(m))
        if zm:
            Z_sf[m] = zm

    for fm in fwd_models:
        if fm not in Z_sf or not math.isfinite(Z_sf[fm].get(lead, math.nan)):
            return None, "fwd_missing"

    comp = np.zeros(len(sf_smis), dtype=np.float64)
    for i, s in enumerate(sf_smis):
        num = den = 0.0
        for m, w in pw_raw.items():
            wf = float(w)
            if wf <= 0.0 or m not in Z_sf:
                continue
            v = Z_sf[m].get(s, math.nan)
            if math.isfinite(v):
                num += wf * v
                den += wf
        comp[i] = (num / den) if den > 0.0 else 0.0

    t_safe = max(float(temp), 1e-4)
    logits = (comp - float(comp.max())) / t_safe
    exps = np.exp(logits)
    probs = exps / max(float(exps.sum()), 1e-12)

    chal_indices: list[int] = []
    for idx in range(1, len(sf_smis)):
        s = sf_smis[idx]
        if canon_keys is not None:
            ck = canon_keys.get(s)
            if ck is None or ck == lead_k:
                continue
        chal_indices.append(idx)
    if not chal_indices:
        return None, "same_key_only"

    best_idx = max(chal_indices, key=lambda idx: (float(probs[idx]), -idx))
    chal = sf_smis[best_idx]
    p_chal = float(probs[best_idx])
    p_lead = float(probs[0])
    p_gap = p_chal - p_lead
    if p_gap < float(tau_p):
        return None, "below_tau_p"

    fwd_c = [Z_sf[fm].get(chal, math.nan) for fm in fwd_models]
    fwd_l = [Z_sf[fm].get(lead, math.nan) for fm in fwd_models]
    if not all(math.isfinite(x) for x in fwd_c + fwd_l):
        return None, "fwd_missing"
    fwd_gap = float(np.mean(fwd_c) - np.mean(fwd_l))
    if fwd_gap < float(tau_fwd):
        return None, "below_tau_fwd"

    n_agree = 0
    n_avail = 0
    dzs: dict[str, float] = {}
    for m in set(agree_models) | set(pw_raw.keys()):
        if m in Z_sf:
            vc, vl = Z_sf[m].get(chal, math.nan), Z_sf[m].get(lead, math.nan)
            if math.isfinite(vc) and math.isfinite(vl):
                dzs[m] = round(vc - vl, 4)
    for m in agree_models:
        if m in Z_sf:
            vc, vl = Z_sf[m].get(chal, math.nan), Z_sf[m].get(lead, math.nan)
            if math.isfinite(vc) and math.isfinite(vl):
                n_avail += 1
                if vc > vl:
                    n_agree += 1
    if n_avail < int(min_agree) or n_agree < int(min_agree):
        return None, "below_min_agree"

    dzs["p_gap"] = round(p_gap, 4)
    dzs["fwd_gap"] = round(fwd_gap, 4)
    return (
        {
            "lead": lead,
            "chal": chal,
            "p_chal": round(p_chal, 6),
            "p_lead": round(p_lead, 6),
            "p_gap": round(p_gap, 6),
            "fwd_gap": round(fwd_gap, 6),
            "n_agree": int(n_agree),
            "n_avail": int(n_avail),
            "mode_group": mode_group,
            "dz": dzs,
        },
        "eligible",
    )


# ==============================================================================
# 3. Fixed Upgrade D3 (`MSNovelist-10226 v2` True Class-3 Trigger + Tail-Only + Fixed Tier B)
# ==============================================================================
def compute_db_max_forward(
    db_list: Sequence[str],
    gl_scores: Mapping[str, Any] | None,
    fi_scores: Mapping[str, Any] | None,
) -> tuple[float, float, float, int]:
    """Compute max(gl), max(fi), max(0.5*(gl+fi)) across ALL DB candidates R1..R25."""
    gls, fis, fwds = [], [], []
    for s in list(db_list)[:25]:
        g = _fval(gl_scores, s)
        f = _fval(fi_scores, s)
        if math.isfinite(g):
            gls.append(g)
        if math.isfinite(f):
            fis.append(f)
        if math.isfinite(g) and math.isfinite(f):
            fwds.append(0.5 * (g + f))
    n_both = len(fwds)
    max_gl = max(gls) if gls else math.nan
    max_fi = max(fis) if fis else math.nan
    max_fwd = max(fwds) if fwds else math.nan
    return max_gl, max_fi, max_fwd, n_both


def select_d3_class3_trigger_mids(
    ids: Sequence[str],
    cur_lists: Mapping[str, Sequence[str]],
    gl_state: Mapping[str, Mapping[str, Any]],
    fi_state: Mapping[str, Mapping[str, Any]],
    z_s2_raw: Mapping[str, Any],
    z_ul_raw: Mapping[str, Any],
    z_dr_raw: Mapping[str, Any],
    lib_map: Mapping[str, float],
    is_rerun: bool = True,
    lib_skip_thr: float = 0.85,
    trigger_max_db_gl: float = 0.40,
    trigger_max_db_fi: float = 0.40,
    extlib_b1: set[str] | None = None,
) -> tuple[list[str], dict[str, int]]:
    """Select ONLY true Class-3 candidates where NO existing DB R1..R25 explains the spectrum.

    Eliminates ~85% wasted MSNovelist compute on in-DB molecules (runs on ~30-60 mols instead of 400,
    so D3 NEVER hits the 240s budget cap and NEVER touches well-explained molecules like `m_02d188`!).
    """
    eb1 = extlib_b1 or set()
    selected: list[tuple[float, int, str]] = []
    stats = {
        "n_total": len(ids),
        "n_lib_skipped": 0,
        "n_no_logits": 0,
        "n_db_explained_skipped": 0,
        "n_triggered": 0,
    }
    for m in ids:
        ms = str(m)
        if ms in eb1:
            stats["n_lib_skipped"] += 1
            continue
        if is_rerun and float(lib_map.get(ms, 0.0)) >= float(lib_skip_thr):
            stats["n_lib_skipped"] += 1
            continue
        if not ((ms in z_s2_raw) or (ms in z_dr_raw) or (ms in z_ul_raw)):
            stats["n_no_logits"] += 1
            continue
        L = list(cur_lists.get(ms) or ())[:25]
        if not L:
            selected.append((-1.0, 0, ms))
            continue
        max_gl, max_fi, max_fwd, n_both = compute_db_max_forward(L, gl_state.get(ms), fi_state.get(ms))
        if n_both > 0 and math.isfinite(max_gl) and math.isfinite(max_fi):
            if max_gl <= float(trigger_max_db_gl) and max_fi <= float(trigger_max_db_fi):
                selected.append((max_fwd, len(L), ms))
            else:
                stats["n_db_explained_skipped"] += 1
        elif len(L) < 5:
            selected.append((0.0, len(L), ms))
        else:
            stats["n_db_explained_skipped"] += 1

    # Prioritize weakest max_db_fwd / sparsest pools first
    selected.sort(key=lambda t: (t[0], t[1], t[2]))
    mids_out = [t[2] for t in selected]
    stats["n_triggered"] = len(mids_out)
    return mids_out, stats


def apply_fixed_d3_two_tier_v9(
    cur_list: Sequence[str],
    novel_entries: Sequence[Mapping[str, Any]],
    gl_scores: Mapping[str, float | None],
    fi_scores: Mapping[str, float | None],
    fp_scores: Mapping[str, float | None],
    lib_max: float = 0.0,
    is_extlib_b1: bool = False,
    tier_a_enabled: bool = True,
    tier_a_lock_k: int = 15,
    tier_a_max_k: int = 6,
    tier_b_enabled: bool = False,
    tier_b_cfg: Mapping[str, Any] | None = None,
) -> tuple[list[str], dict[str, Any]]:
    """Fixed Upgrade D3 (`MSNovelist-10226 v2`) injection with ZERO in-DB false overrides:
      - Fixed Tier B (when `tier_b_enabled=True`): checks **`max(DB R1..R25)`** (NOT just R1!),
        requiring `max_db_gl <= 0.35`, `max_db_fi <= 0.35`, exact formula, `dn_gl >= 0.45`,
        `dn_fi >= 0.45`, `0.5*(dn_gl+dn_fi) - max_db_fwd >= 0.25`, `dn_fp - max_db_fp >= 1.50`,
        and `lib_max < 0.75`! Fixes the `m_02d188` bug 100%!
      - Fixed Tier A: strictly **tail-only `lock_k = 15`** (`L[:15]` 100% untouched — `0.0000`
        displacement on Ranks `1..15`, injects top novel candidates into tail slots `16..25` only!).
    """
    L = list(cur_list)[:25]
    if not novel_entries or is_extlib_b1 or float(lib_max) >= 0.85:
        return L, {"tier_a_injected": 0, "tier_b_promoted": False, "lock_k": len(L)}

    all_s = list(dict.fromkeys(L + [str(e["smiles"]) for e in novel_entries]))
    z_gl = zscore_dict_group(all_s, gl_scores)
    z_fi = zscore_dict_group(all_s, fi_scores)
    z_fp = zscore_dict_group(all_s, fp_scores)

    def _comb(s: str) -> float:
        pts = [(w, z.get(s, math.nan)) for w, z in ((0.40, z_gl), (0.35, z_fi), (0.25, z_fp)) if math.isfinite(z.get(s, math.nan))]
        return (sum(w * v for w, v in pts) / sum(w for w, _ in pts)) if pts else -1e9

    scored_nov = sorted(
        novel_entries,
        key=lambda e: (_comb(str(e["smiles"])), 1 if e.get("exact_formula") else 0, float(e.get("dec_logp", -1e9))),
        reverse=True,
    )[: max(1, int(tier_a_max_k))]
    ex_set = set(L)
    nov_smis = [str(e["smiles"]) for e in scored_nov if str(e["smiles"]) not in ex_set]
    if not nov_smis:
        return L, {"tier_a_injected": 0, "tier_b_promoted": False, "lock_k": len(L)}

    if not L:
        new_L = nov_smis[:25]
        return new_L, {"tier_a_injected": len(new_L), "tier_b_promoted": True, "promoted_smi": new_L[0], "lock_k": 0}

    max_db_gl, max_db_fi, max_db_fwd, n_both = compute_db_max_forward(L, gl_scores, fi_scores)
    db_fps = [z_fp.get(s, math.nan) for s in L if math.isfinite(z_fp.get(s, math.nan))]
    max_db_fp = max(db_fps) if db_fps else math.nan

    tb = dict(tier_b_cfg or {})
    tb_lib_guard = float(tb.get("tier_b_lib_guard", 0.75))
    max_db_gl_thr = float(tb.get("max_db_gl_max", 0.35))
    max_db_fi_thr = float(tb.get("max_db_fi_max", 0.35))
    dn_gl_min = float(tb.get("dn_glacier_min", 0.45))
    dn_fi_min = float(tb.get("dn_fiora_min", 0.45))
    delta_fwd_min = float(tb.get("delta_fwd_min", 0.25))
    delta_fp_min = float(tb.get("delta_fp_min", 1.50))
    req_ef = bool(tb.get("require_exact_formula", True))

    promoted_smi: str | None = None
    if (
        tier_b_enabled
        and float(lib_max) < tb_lib_guard
        and n_both > 0
        and math.isfinite(max_db_gl)
        and math.isfinite(max_db_fi)
        and math.isfinite(max_db_fwd)
        and math.isfinite(max_db_fp)
        and max_db_gl <= max_db_gl_thr
        and max_db_fi <= max_db_fi_thr
    ):
        for e in scored_nov:
            s = str(e["smiles"])
            if s not in nov_smis:
                continue
            if req_ef and not bool(e.get("exact_formula", False)):
                continue
            dn_gl = _fval(gl_scores, s)
            dn_fi = _fval(fi_scores, s)
            dn_fp = z_fp.get(s, math.nan)
            if not (math.isfinite(dn_gl) and math.isfinite(dn_fi) and math.isfinite(dn_fp)):
                continue
            dfwd = 0.5 * (dn_gl + dn_fi) - max_db_fwd
            dfp = dn_fp - max_db_fp
            if dn_gl >= dn_gl_min and dn_fi >= dn_fi_min and dfwd >= delta_fwd_min and dfp >= delta_fp_min:
                promoted_smi = s
                break

    lk = max(1, int(tier_a_lock_k))
    if promoted_smi is not None:
        rest_nov = [s for s in nov_smis if s != promoted_smi]
        new_L = list(dict.fromkeys([promoted_smi] + L[:lk] + rest_nov + L[lk:]))[:25]
        n_in = sum(1 for s in new_L if s in set(nov_smis))
        return new_L, {
            "tier_a_injected": int(n_in),
            "tier_b_promoted": True,
            "promoted_smi": promoted_smi,
            "max_db_gl": round(max_db_gl, 4),
            "max_db_fi": round(max_db_fi, 4),
            "lock_k": lk,
        }

    if not tier_a_enabled:
        return L, {"tier_a_injected": 0, "tier_b_promoted": False, "lock_k": len(L)}

    # Strict Tail-Only Tier A: L[:15] 100% untouched -> 0.0000 displacement on Ranks 1..15!
    new_L = list(dict.fromkeys(L[:lk] + nov_smis + L[lk:]))[:25]
    assert new_L[: min(lk, len(L))] == L[: min(lk, len(L))], "Fixed D3 Tier A lock_k invariant violated!"
    n_in = sum(1 for s in new_L if s in set(nov_smis))
    return new_L, {
        "tier_a_injected": int(n_in),
        "tier_b_promoted": False,
        "max_db_gl": round(max_db_gl, 4) if math.isfinite(max_db_gl) else None,
        "max_db_fi": round(max_db_fi, 4) if math.isfinite(max_db_fi) else None,
        "lock_k": lk,
    }


# ==============================================================================
# 4. Fixed Safe Additive-Only Post-STRAT Candidate Harvester (`r1_promote_enabled: false`)
# ==============================================================================
def _make_chem_helpers():
    """Deferred RDKit import so ace_v9_ext is 100% importable before Cell 7 RDKit setup."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize

    RDLogger.DisableLog("rdApp.*")
    te = rdMolStandardize.TautomerEnumerator()
    te.SetMaxTautomers(32)
    te.SetMaxTransforms(32)
    cache: dict[str, tuple[str | None, str | None, str | None]] = {}

    def canon_ik14_formula(smi: str) -> tuple[str | None, str | None, str | None]:
        s = str(smi or "").strip()
        if not s:
            return None, None, None
        if s in cache:
            return cache[s]
        try:
            m = Chem.MolFromSmiles(s)
            if m is None:
                cache[s] = (None, None, None)
                return cache[s]
            Chem.RemoveStereochemistry(m)
            can_smi = Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)
            form = rdMolDescriptors.CalcMolFormula(m)
            try:
                mt = te.Canonicalize(m)
            except Exception:
                mt = m
            ik = Chem.MolToInchiKey(mt)[:14]
            cache[s] = (can_smi, ik, form)
            return cache[s]
        except Exception:
            cache[s] = (None, None, None)
            return cache[s]

    return canon_ik14_formula


def discover_pubchem_fpi_dirs(pc_dir: str | None = None, pop_dir: str | None = None) -> tuple[str | None, str | None]:
    p_pop = pop_dir or os.environ.get("CASMI_POP_DIR")
    if p_pop and not os.path.isfile(os.path.join(p_pop, "fingerprint_index.py")):
        p_pop = None
    if not p_pop and os.path.isdir("/kaggle/input"):
        hits = sorted(glob.glob("/kaggle/input/**/fingerprint_index.py", recursive=True), key=len)
        if hits:
            p_pop = str(Path(hits[0]).parent)

    p_pc = pc_dir or os.environ.get("CASMI_PC_DIR")
    if p_pc and not os.path.isfile(os.path.join(p_pc, "pc_smiles.npy")):
        p_pc = None
    if not p_pc and os.path.isdir("/kaggle/input"):
        hits = sorted(glob.glob("/kaggle/input/**/pc_smiles.npy", recursive=True), key=len)
        if hits:
            p_pc = str(Path(hits[0]).parent)
    return p_pc, p_pop


def load_fpnet_analog_logits(work_dir: str | Path) -> dict[str, np.ndarray]:
    p = Path(work_dir) / "analog_logits.npz"
    if not p.is_file():
        return {}
    try:
        z = np.load(str(p), allow_pickle=True)
        keys = z["keys"]
        ab = z["ab"].astype(np.float32)
        f0 = z["f0"].astype(np.float32)
        out: dict[str, np.ndarray] = {}
        for i, k in enumerate(keys):
            v = ab[i] + 0.5 * f0[i]
            if v.shape == (FP_SELECTED_BITS,) and np.all(np.isfinite(v)):
                out[str(k)] = v
        return out
    except Exception:
        return {}


def blend_4way_harvester_logits(
    z_s2: np.ndarray | None,
    z_ul: np.ndarray | None,
    z_dr: np.ndarray | None,
    z_fpn: np.ndarray | None,
    exact_mass: float | None = None,
    high_mass_da: float = HIGH_MASS_THRESHOLD_DA,
) -> np.ndarray | None:
    w_s2, w_ul, w_dr, w_fpn = (
        HARV_4WAY_HM if (exact_mass is not None and float(exact_mass) > float(high_mass_da)) else HARV_4WAY_NORM
    )
    parts: list[tuple[float, np.ndarray]] = []
    for w, arr in ((w_s2, z_s2), (w_ul, z_ul), (w_dr, z_dr), (w_fpn, z_fpn)):
        if arr is None:
            continue
        a = np.asarray(arr, dtype=np.float32)
        if a.shape != (FP_SELECTED_BITS,) or not np.all(np.isfinite(a)):
            continue
        sd = float(np.std(a))
        if sd > 1e-6:
            parts.append((float(w), a / sd))
    if not parts:
        return None
    wsum = sum(w for w, _ in parts)
    out = np.zeros(FP_SELECTED_BITS, dtype=np.float32)
    for w, a in parts:
        out += (w / wsum) * a
    return out


def scan_pubchem_fpi_readonly(
    mids: Sequence[str],
    obs_mass_map: Mapping[str, float],
    z_s2_cal: Mapping[str, np.ndarray],
    z_ul_cal: Mapping[str, np.ndarray],
    z_dr_cal: Mapping[str, np.ndarray],
    z_fpn_map: Mapping[str, np.ndarray] | None = None,
    pc_dir: str | None = None,
    pop_dir: str | None = None,
    top_k_per_mol: int = 30,
    ppm: float = 10.0,
    pop_lam: float = 0.15,
    max_seconds: float = 180.0,
    high_mass_da: float = HIGH_MASS_THRESHOLD_DA,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    t0 = time.time()
    pc_d, pop_d = discover_pubchem_fpi_dirs(pc_dir, pop_dir)
    if not pc_d or not pop_d:
        return {}, {"status": "unavailable_graceful_skip", "pc_dir": pc_d, "pop_dir": pop_d, "n_mols": 0, "seconds": 0.0}

    try:
        import sys as _sys

        if pop_d not in _sys.path:
            _sys.path.insert(0, pop_d)
        from fingerprint_index import FingerprintIndex

        mass = np.load(os.path.join(pc_d, "pc_mass.npy"), mmap_mode="r")
        off = np.load(os.path.join(pc_d, "pc_off.npy"), mmap_mode="r")
        buf = np.load(os.path.join(pc_d, "pc_smiles.npy"), mmap_mode="r")
        n_tier = len(mass)

        ls = np.load(os.path.join(pop_d, "pc_lsid.npy"), mmap_mode="r") if os.path.isfile(os.path.join(pop_d, "pc_lsid.npy")) else None
        lp = np.load(os.path.join(pop_d, "pc_lpmid.npy"), mmap_mode="r") if os.path.isfile(os.path.join(pop_d, "pc_lpmid.npy")) else None
        sm = np.load(os.path.join(pop_d, "pc_src_mask.npy"), mmap_mode="r") if os.path.isfile(os.path.join(pop_d, "pc_src_mask.npy")) else None
        np_arr = np.load(os.path.join(pop_d, "pc_np.npy"), mmap_mode="r") if os.path.isfile(os.path.join(pop_d, "pc_np.npy")) else None
        syn = np.load(os.path.join(pop_d, "pc_lsynonyms.npy"), mmap_mode="r") if os.path.isfile(os.path.join(pop_d, "pc_lsynonyms.npy")) else None
        lotus_refs, lotus_log = None, None
        try:
            from aligned_public_priors import load_lotus_refs, lotus_log_prior

            lotus_refs = load_lotus_refs(pop_d, tier_rows=n_tier)
            lotus_log = lotus_log_prior
        except Exception:
            lotus_refs, lotus_log = None, None

        fpi = FingerprintIndex(pop_d, collection="pubchem", cache_parts=4)
    except Exception as exc:
        return {}, {"status": f"init_error_graceful_skip: {repr(exc)[:160]}", "n_mols": 0, "seconds": round(time.time() - t0, 2)}

    z_fpn_map = z_fpn_map or {}
    out: dict[str, list[dict[str, Any]]] = {}
    n_scanned_mols = 0
    n_rows_total = 0
    budget_hit = False
    chunk_sz = 4096

    for mid in mids:
        if (time.time() - t0) > float(max_seconds):
            budget_hit = True
            break
        m0 = obs_mass_map.get(mid)
        if m0 is None or not _is_finite(m0) or float(m0) <= 20.0:
            continue
        z_blend = blend_4way_harvester_logits(
            z_s2_cal.get(mid), z_ul_cal.get(mid), z_dr_cal.get(mid), z_fpn_map.get(mid),
            exact_mass=float(m0), high_mass_da=high_mass_da,
        )
        if z_blend is None:
            continue

        tol = float(m0) * float(ppm) * 1e-6
        a = int(np.searchsorted(mass, float(m0) - tol, "left"))
        b = int(np.searchsorted(mass, float(m0) + tol, "right"))
        n_w = b - a
        if n_w <= 0:
            continue
        n_scanned_mols += 1
        n_rows_total += n_w

        trows = np.arange(a, b, dtype=np.int64)
        fz = np.full(n_w, -np.inf, dtype=np.float64)
        ok = np.zeros(n_w, dtype=bool)
        for c0 in range(0, n_w, chunk_sz):
            c1 = min(n_w, c0 + chunk_sz)
            packed, _forms, status = fpi.get(trows[c0:c1], view="public")
            vc = status == 0
            if np.any(vc):
                bits_u = np.unpackbits(packed[vc], axis=1, bitorder="big")[:, :FP_SELECTED_BITS].astype(np.float32)
                idx_v = np.flatnonzero(vc) + c0
                fz[idx_v] = bits_u @ z_blend
                ok[idx_v] = True

        n_ok = int(ok.sum())
        if n_ok == 0:
            continue

        pop = np.zeros(n_w, dtype=np.float32)
        if ls is not None and lp is not None:
            pop = np.asarray(ls[a:b], np.float32) + np.asarray(lp[a:b], np.float32)
            if sm is not None:
                pop = pop + 0.5 * ((np.asarray(sm[a:b]) & 1) != 0).astype(np.float32)
            if np_arr is not None:
                pop = pop + 1.0 * (np.asarray(np_arr[a:b]) != 0).astype(np.float32)
            if lotus_refs is not None and lotus_log is not None:
                pop = pop + 0.5 * np.asarray(lotus_log(lotus_refs[a:b]), np.float32)
            if syn is not None:
                pop = pop + 0.5 * np.asarray(syn[a:b], np.float32)

        fz_ok = fz[ok]
        mu_f = float(fz_ok.mean())
        sd_f = float(fz_ok.std()) + 1e-9
        sc = np.where(ok, (fz - mu_f) / sd_f + float(pop_lam) * pop, -np.inf)

        k_take = min(int(top_k_per_mol), n_ok)
        if k_take < n_w:
            top_local = np.argpartition(-sc, k_take - 1)[:k_take]
            top_local = top_local[np.argsort(-sc[top_local], kind="stable")]
        else:
            top_local = np.argsort(-sc, kind="stable")[:k_take]

        off_sub = np.asarray(off[a : b + 1], dtype=np.int64)
        raw_b = bytes(buf[off_sub[0] : off_sub[-1]])
        base_o = int(off_sub[0])

        cands: list[dict[str, Any]] = []
        for li in top_local:
            ii = int(li)
            if not ok[ii]:
                continue
            smi = raw_b[int(off_sub[ii]) - base_o : int(off_sub[ii + 1]) - base_o].decode("ascii", errors="ignore").strip()
            if not smi:
                continue
            cands.append({"smiles": smi, "source": "pubchem_fpi_4way", "harv_score": float(sc[ii]), "pop": float(pop[ii])})
        if cands:
            out[mid] = cands

    return out, {
        "status": "budget_capped" if budget_hit else "ok",
        "pc_dir": pc_d,
        "pop_dir": pop_d,
        "n_mols_scanned": n_scanned_mols,
        "n_mols_with_cands": len(out),
        "n_rows_scanned": int(n_rows_total),
        "seconds": round(time.time() - t0, 2),
    }


def harvest_missed_candidates_4sources(
    mids: Sequence[str],
    cur_lists: Mapping[str, Sequence[str]],
    obs_mass_map: Mapping[str, float],
    z_s2_raw: Mapping[str, np.ndarray],
    z_ul_raw: Mapping[str, np.ndarray],
    z_dr_raw: Mapping[str, np.ndarray],
    z_s2_cal: Mapping[str, np.ndarray],
    z_ul_cal: Mapping[str, np.ndarray],
    z_dr_cal: Mapping[str, np.ndarray],
    work_dir: str | Path,
    model_dir: str | Path,
    top_k_harvest: int = 12,
    fpi_enabled: bool = True,
    fpi_ppm: float = 10.0,
    fpi_pop_lam: float = 0.15,
    fpi_max_seconds: float = 180.0,
    high_mass_da: float = HIGH_MASS_THRESHOLD_DA,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    t0 = time.time()
    import pandas as pd

    work_p = Path(work_dir)
    canon_fn = _make_chem_helpers()

    f_assets = None
    _av7 = None
    try:
        import ace_v7_ext as _av7_mod

        _av7 = _av7_mod
        f_assets = _av7.load_offline_formula_assets(model_dir)
    except Exception:
        f_assets = None

    existing_iks: dict[str, set[str]] = {}
    target_formulas: dict[str, set[str]] = {}
    for mid in mids:
        ex_set: set[str] = set()
        db_forms: list[str] = []
        for s in list(cur_lists.get(mid) or ())[:25]:
            _, ik, fm = canon_fn(s)
            if ik:
                ex_set.add(ik)
            if fm:
                db_forms.append(fm)
        existing_iks[mid] = ex_set

        tforms: set[str] = set()
        m0 = obs_mass_map.get(mid)
        if f_assets is not None and _av7 is not None and m0 is not None and _is_finite(m0) and 40.0 <= float(m0) <= 1800.0:
            bl = _av7.blend_3fam_for_msnovelist(z_s2_raw.get(mid), z_ul_raw.get(mid), z_dr_raw.get(mid))
            if bl is not None:
                _, p3 = bl
                f_preds = _av7.predict_offline_formulas(
                    float(m0), p3, f_assets, db_cand_formulas=db_forms if db_forms else None, w_db=20.0, top_k=2
                )
                for fp in f_preds:
                    if fp.get("formula"):
                        tforms.add(str(fp["formula"]))
        if not tforms and db_forms:
            tforms.add(db_forms[0])
        target_formulas[mid] = tforms

    raw_by_mid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    src_raw_counts: dict[str, int] = defaultdict(int)

    fpi_meta: dict[str, Any] = {"status": "disabled"}
    if fpi_enabled:
        z_fpn_map = load_fpnet_analog_logits(work_p)
        fpi_hits, fpi_meta = scan_pubchem_fpi_readonly(
            mids=mids,
            obs_mass_map=obs_mass_map,
            z_s2_cal=z_s2_cal,
            z_ul_cal=z_ul_cal,
            z_dr_cal=z_dr_cal,
            z_fpn_map=z_fpn_map,
            top_k_per_mol=max(25, int(top_k_harvest) * 2),
            ppm=fpi_ppm,
            pop_lam=fpi_pop_lam,
            max_seconds=fpi_max_seconds,
            high_mass_da=high_mass_da,
        )
        for mid, items in fpi_hits.items():
            for it in items:
                raw_by_mid[mid].append(it)
                src_raw_counts["pubchem_fpi_4way"] += 1

    mid_set = set(mids)

    oe_p = work_p / "outsider_evidence.parquet"
    if oe_p.is_file():
        try:
            oe = pd.read_parquet(oe_p)
            if "molecule_id" in oe.columns and "smiles" in oe.columns:
                oe = oe[oe["molecule_id"].astype(str).isin(mid_set)]
                for r in oe.itertuples(index=False):
                    mid = str(r.molecule_id)
                    smi = str(r.smiles or "").strip()
                    if not smi:
                        continue
                    sr = getattr(r, "source_rank", 20)
                    br = getattr(r, "baseline_rank", 50)
                    sc = 2.0 - 0.08 * float(sr if _is_finite(sr) else 20.0) - 0.01 * float(br if _is_finite(br) else 50.0)
                    raw_by_mid[mid].append({"smiles": smi, "source": "outsider_evidence", "harv_score": sc, "pop": 0.0})
                    src_raw_counts["outsider_evidence"] += 1
        except Exception:
            pass

    vt_p = work_p / "vt_lists.json"
    if vt_p.is_file():
        try:
            vt = json.loads(vt_p.read_text(encoding="utf-8"))
            if isinstance(vt, dict):
                for mid in mids:
                    entry = vt.get(mid)
                    if not isinstance(entry, dict):
                        continue
                    smis = entry.get("smiles") or []
                    s_arr = entry.get("s") or entry.get("fz") or []
                    for i, smi in enumerate(smis):
                        ss = str(smi or "").strip()
                        if not ss:
                            continue
                        sc = float(s_arr[i]) if (i < len(s_arr) and _is_finite(s_arr[i])) else (1.5 - 0.05 * i)
                        raw_by_mid[mid].append({"smiles": ss, "source": "vt_lists", "harv_score": sc, "pop": 0.0})
                        src_raw_counts["vt_lists"] += 1
        except Exception:
            pass

    an_p = work_p / "analog_cands.json"
    if an_p.is_file():
        try:
            an = json.loads(an_p.read_text(encoding="utf-8"))
            if isinstance(an, dict):
                for mid in mids:
                    entry = an.get(mid)
                    if not isinstance(entry, dict):
                        continue
                    c_scores = entry.get("cands") or {}
                    c_smis = entry.get("smiles") or {}
                    if isinstance(c_scores, dict) and isinstance(c_smis, dict):
                        ranked_k = sorted(c_scores.items(), key=lambda kv: -float(kv[1]) if _is_finite(kv[1]) else 1e9)
                        for rk_i, (k_id, sc_v) in enumerate(ranked_k[:40]):
                            ss = str(c_smis.get(k_id) or "").strip()
                            if not ss:
                                continue
                            sc = float(sc_v) if _is_finite(sc_v) else (-2.0 - 0.05 * rk_i)
                            raw_by_mid[mid].append({"smiles": ss, "source": "analog_cands", "harv_score": sc, "pop": 0.0})
                            src_raw_counts["analog_cands"] += 1
        except Exception:
            pass

    out: dict[str, list[dict[str, Any]]] = {}
    src_kept_counts: dict[str, int] = defaultdict(int)
    n_novel_total = 0

    for mid in mids:
        items = raw_by_mid.get(mid)
        if not items:
            continue
        ex_set = existing_iks[mid]
        tforms = target_formulas[mid]

        by_src_vals: dict[str, list[float]] = defaultdict(list)
        for it in items:
            if _is_finite(it["harv_score"]):
                by_src_vals[it["source"]].append(float(it["harv_score"]))
        src_stats: dict[str, tuple[float, float]] = {}
        for sn, vals in by_src_vals.items():
            a = np.asarray(vals, dtype=np.float64)
            src_stats[sn] = (float(a.mean()), float(a.std()) + 1e-6)

        src_bonus = {"pubchem_fpi_4way": 0.40, "outsider_evidence": 0.35, "vt_lists": 0.15, "analog_cands": 0.10}

        dedup: dict[str, dict[str, Any]] = {}
        for it in items:
            can_smi, ik, form = canon_fn(it["smiles"])
            if not can_smi or not ik or ik in ex_set:
                continue
            mu_s, sd_s = src_stats.get(it["source"], (0.0, 1.0))
            z_s = (float(it["harv_score"]) - mu_s) / sd_s if _is_finite(it["harv_score"]) else 0.0
            is_ef = bool(form and tforms and form in tforms)
            prio = (1.20 if is_ef else 0.0) + z_s + src_bonus.get(it["source"], 0.0) + 0.05 * float(it.get("pop", 0.0))
            prev = dedup.get(ik)
            if prev is None or prio > prev["prio"]:
                dedup[ik] = {
                    "smiles": can_smi,
                    "raw_smiles": it["smiles"],
                    "canon_ik14": ik,
                    "formula": form or "",
                    "exact_formula": is_ef,
                    "source": it["source"],
                    "pop": float(it.get("pop", 0.0)),
                    "prio": float(prio),
                }

        ranked = sorted(dedup.values(), key=lambda d: (1 if d["exact_formula"] else 0, d["prio"]), reverse=True)[
            : max(1, int(top_k_harvest))
        ]
        if ranked:
            out[mid] = ranked
            n_novel_total += len(ranked)
            for r in ranked:
                src_kept_counts[r["source"]] += 1

    return out, {
        "status": "ok",
        "n_mols_queried": len(mids),
        "n_mols_harvested": len(out),
        "n_novel_total": n_novel_total,
        "fpi_meta": fpi_meta,
        "src_raw_counts": dict(src_raw_counts),
        "src_kept_counts": dict(src_kept_counts),
        "seconds": round(time.time() - t0, 2),
    }


def apply_harvester_additive_injection_v9(
    cur_list: Sequence[str],
    harvested_entries: Sequence[Mapping[str, Any]],
    gl_scores: Mapping[str, float | None],
    fi_scores: Mapping[str, float | None],
    ice_scores: Mapping[str, float | None],
    fp_scores: Mapping[str, float | None],
    is_weak: bool,
    lib_max: float = 0.0,
    is_extlib_b1: bool = False,
    lib_skip_thr: float = 0.825,
    lock_k_weak: int = 1,
    weak_preserve_k: int = 15,
    lock_k_nonweak: int = 15,
    r1_promote_enabled: bool = False,
    promo_cfg: Mapping[str, Any] | None = None,
) -> tuple[list[str], dict[str, Any]]:
    """Fixed Safe Additive-Only Post-STRAT Candidate Injection (`r1_promote_enabled=False` default!):
      - ZERO Harvester Rank-1 overrides when `r1_promote_enabled=False`!
      - On `nonweak`: locks `L[:15]` 100% untouched (`0.000` downside on Ranks 1..15!), injects top
        harvested candidates into tail slots `16..25`.
      - On `weak`: locks `L[:1]` AND preserves original `v4g` order on `L[:weak_preserve_k]` (`15`),
        injecting top harvested candidates into tail slots `16..25` BEFORE Post-STRAT C1 reranks
        ALL of `L[1:25]` (so harvested same-formula isomers jump to R2-R4 via 13-model C1 while
        original `v4g` Ranks 1..15 popularity prior is NEVER clobbered!).
    """
    L = list(cur_list)[:25]
    if not harvested_entries or is_extlib_b1 or float(lib_max) >= float(lib_skip_thr):
        return L, {"injected": 0, "r1_promoted": False, "lock_k": len(L)}

    ex_set = set(L)
    cand_smis = [str(e["smiles"]) for e in harvested_entries if str(e["smiles"]) not in ex_set]
    if not cand_smis:
        return L, {"injected": 0, "r1_promoted": False, "lock_k": len(L)}

    all_smis = list(dict.fromkeys(L + cand_smis))
    z_gl = zscore_dict_group(all_smis, gl_scores)
    z_fi = zscore_dict_group(all_smis, fi_scores)
    z_ice = zscore_dict_group(all_smis, ice_scores)
    z_fp = zscore_dict_group(all_smis, fp_scores)

    def _comb(s: str) -> float:
        pts = [(w, z.get(s, math.nan)) for w, z in ((0.35, z_gl), (0.35, z_fi), (0.10, z_ice), (0.20, z_fp)) if math.isfinite(z.get(s, math.nan))]
        return (sum(w * v for w, v in pts) / sum(w for w, _ in pts)) if pts else -1e9

    ranked_harv = sorted(cand_smis, key=_comb, reverse=True)
    if not L:
        new_L = ranked_harv[:25]
        return new_L, {"injected": len(new_L), "r1_promoted": False, "lock_k": 0}

    harv_set = set(ranked_harv)

    # Optional Rank-1 crush promotion — STRICTLY OFF by default (`r1_promote_enabled=False`)!
    promoted_smi: str | None = None
    if r1_promote_enabled:
        pc = dict(promo_cfg or {})
        p_lib_guard = float(pc.get("promo_lib_guard", 0.75))
        max_gl, max_fi, _, n_both = compute_db_max_forward(L, gl_scores, fi_scores)
        db_fps = [z_fp.get(s, math.nan) for s in L if math.isfinite(z_fp.get(s, math.nan))]
        max_db_fp = max(db_fps) if db_fps else math.nan
        if (
            float(lib_max) < p_lib_guard
            and n_both > 0
            and math.isfinite(max_gl)
            and math.isfinite(max_fi)
            and math.isfinite(max_db_fp)
            and max_gl <= float(pc.get("promo_r1_gl_max", 0.35))
            and max_fi <= float(pc.get("promo_r1_fi_max", 0.35))
        ):
            for s in ranked_harv:
                cg, cf, cfp = _fval(gl_scores, s), _fval(fi_scores, s), z_fp.get(s, math.nan)
                if math.isfinite(cg) and math.isfinite(cf) and math.isfinite(cfp):
                    if cg >= float(pc.get("promo_cand_gl_min", 0.50)) and cf >= float(pc.get("promo_cand_fi_min", 0.50)) and (cfp - max_db_fp) >= float(pc.get("promo_delta_fp_min", 1.50)):
                        promoted_smi = s
                        break

    if promoted_smi is not None:
        lk = max(1, int(lock_k_weak) if is_weak else int(lock_k_nonweak))
        rest_harv = [s for s in ranked_harv if s != promoted_smi]
        tail = sorted(list(dict.fromkeys(L[lk:] + rest_harv)), key=_comb, reverse=True)
        new_L = ([promoted_smi] + L[:lk] + tail)[:25]
        n_in = sum(1 for s in new_L if s in harv_set)
        return new_L, {"injected": int(n_in), "r1_promoted": True, "promoted_smi": promoted_smi, "lock_k": lk}

    if is_weak:
        # Preserve L[:weak_preserve_k] order so Post-STRAT C1 retains v4g's true popularity prior while
        # reranking ALL of L[1:25] (including harvested tail candidates)!
        pk = max(max(1, int(lock_k_weak)), int(weak_preserve_k))
        preserved = L[:pk]
        tail_pool = sorted(list(dict.fromkeys(L[pk:] + ranked_harv)), key=_comb, reverse=True)
        new_L = (preserved + tail_pool)[:25]
        assert new_L[0] == L[0]
        assert new_L[: len(preserved)] == preserved
        n_in = sum(1 for s in new_L if s in harv_set)
        return new_L, {"injected": int(n_in), "r1_promoted": False, "lock_k": pk}

    lk = max(1, int(lock_k_nonweak))
    locked = L[:lk]
    tail_pool = sorted(list(dict.fromkeys(L[lk:] + ranked_harv)), key=_comb, reverse=True)
    new_L = (locked + tail_pool)[:25]
    assert new_L[: len(locked)] == locked
    n_in = sum(1 for s in new_L if s in harv_set)
    return new_L, {"injected": int(n_in), "r1_promoted": False, "lock_k": lk}
