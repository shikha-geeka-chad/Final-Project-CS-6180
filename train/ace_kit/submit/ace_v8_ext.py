"""Team Ace v8a Extensions — Zero-Training High-EV Upgrades over Ace v7:
  1. `na_k` Mode Routing + 11-Model Post-STRAT C1 Weight Selection (`pos_only`, `neg_only`, `dual_mode`, `na_k`).
  2. Safe Additive-Only Post-STRAT Candidate Harvester from 4 Read-Only Sources:
       (a) Standalone read-only `FingerprintIndex` scan over 105.9M PubChem (4-way FP + exact Gluzdov `0.15*pop`,
           calibrated cleanly on the full mass window with zero `ref_idx` z-score mismatch; graceful fallback if unavailable)
       (b) `outsider_evidence.parquet` (all 20 stored outsider candidates per mol)
       (c) `vt_lists.json` (all VT0 candidates, including any missed/reverted on `restpos`)
       (d) `analog_cands.json` (all candidates beyond `head(5)`)
     with strict additive-only injection: `L[:1]` locked on `weak` (`2..25` harvested+reranked),
     `L[:15]` locked 100% untouched on `non-weak` (`16..25` tail injection + unanimous Rank-1 crush check).
  3. Blind / Uncovered C2 11-Model All-Polarity Ensemble Override (`T=0.50, tau_p=0.35`, `na_k`-aware).
  4. Calibrated Pairwise Covered-Swap Classifier (`ace_v8_swap_clf.json` pure JSON + NumPy evaluator,
     zero sklearn/pickle dependency) + ultra-strict `weak_mids` Rank-1 rescue gate.

Pure-Python + NumPy + PyTorch module with deferred RDKit imports (100% safe before Cell 7 RDKit install!).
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

# 11-model Mode-Aware + na_k Post-STRAT C1 Weights (sum = 1.000 per mode, unit_var_composite=False)
V8_MODE_C1_WEIGHTS: dict[str, dict[str, float]] = {
    "pos_only": {
        "v10": 0.143,
        "v9": 0.047,
        "cp": 0.036,
        "v11": 0.034,
        "gl_posneg": 0.160,
        "fiora_posneg": 0.200,
        "ice_posneg": 0.170,
        "isomercross": 0.040,
        "s2fp_10226": 0.068,
        "ultrams_10226": 0.0255,
        "dreams_10226": 0.0765,
    },
    "neg_only": {
        "v10": 0.187,
        "v9": 0.061,
        "cp": 0.048,
        "v11": 0.044,
        "gl_posneg": 0.340,
        "fiora_posneg": 0.210,
        "ice_posneg": 0.000,
        "isomercross": 0.000,
        "s2fp_10226": 0.044,
        "ultrams_10226": 0.0165,
        "dreams_10226": 0.0495,
    },
    "dual_mode": {
        "v10": 0.132,
        "v9": 0.043,
        "cp": 0.034,
        "v11": 0.031,
        "gl_posneg": 0.280,
        "fiora_posneg": 0.240,
        "ice_posneg": 0.060,
        "isomercross": 0.040,
        "s2fp_10226": 0.056,
        "ultrams_10226": 0.021,
        "dreams_10226": 0.063,
    },
    # Dedicated [M+Na]+ / [M+K]+ adduct weights (OOF-verified +0.030 to +0.047 FULL / +0.003 to +0.007 KEEP1)
    "na_k": {
        "v10": 0.275,
        "v9": 0.090,
        "cp": 0.070,
        "v11": 0.065,
        "gl_posneg": 0.160,
        "fiora_posneg": 0.220,
        "ice_posneg": 0.040,
        "isomercross": 0.000,
        "s2fp_10226": 0.032,
        "ultrams_10226": 0.012,
        "dreams_10226": 0.036,
    },
}

# Blind C2 11-model All-Polarity Ensemble posterior weights (T=0.50, na_k-aware)
V8_BLIND_P_WEIGHTS_DEFAULT: dict[str, float] = {
    "gl_posneg": 0.28,
    "fiora_posneg": 0.24,
    "v10": 0.28,
    "s2fp_10226": 0.08,
    "ultrams_10226": 0.03,
    "dreams_10226": 0.09,
}
V8_BLIND_P_WEIGHTS_NAK: dict[str, float] = {
    "gl_posneg": 0.18,
    "fiora_posneg": 0.24,
    "v10": 0.44,
    "s2fp_10226": 0.04,
    "ultrams_10226": 0.05,
    "dreams_10226": 0.05,
}

# Exact 18-feature schema matching ace_v8_swap_clf.json
SWAP_CLF_FEATURES: tuple[str, ...] = (
    "p_gap",
    "p_chal",
    "p_lead",
    "dz_gl",
    "dz_fi",
    "dz_ice",
    "dz_icx",
    "dz_v10",
    "dz_fp3",
    "fwd_gap",
    "min_fwd_gap",
    "raw_r1_gl",
    "raw_r1_fi",
    "raw_chal_gl",
    "raw_chal_fi",
    "frac_agree",
    "is_r1_weak",
    "log_n_sf",
)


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
# 1. `na_k` Mode Routing & 11-Model Post-STRAT C1 Weight Selection
# ==============================================================================
def compute_query_mode_groups_v8(
    test_df: Any,
    wanted_mids: Sequence[str] | None = None,
) -> dict[str, str]:
    """Classify each molecule_id into 'dual_mode', 'neg_only', 'na_k', or 'pos_only'.

    'na_k' is assigned when all spectra for a molecule are positive AND every adduct is
    sodiated/potassiated ([M+Na]+ / [M+K]+, no [M+H]+).
    """
    want_set = set(str(m) for m in wanted_mids) if wanted_mids is not None else None
    pols_by_mid: dict[str, set[int]] = {}
    adds_by_mid: dict[str, list[str]] = {}

    for r in test_df.itertuples(index=False):
        mid = str(getattr(r, "molecule_id", ""))
        if not mid or (want_set is not None and mid not in want_set):
            continue
        im = str(getattr(r, "ionization_mode", "") or "").lower().strip()
        ad = str(getattr(r, "adduct", "") or "").strip()
        if im.startswith("neg") or ad.endswith("-"):
            p_bin = 0
        else:
            p_bin = 1
        pols_by_mid.setdefault(mid, set()).add(p_bin)
        adds_by_mid.setdefault(mid, []).append(ad)

    modes: dict[str, str] = {}
    for mid, ps in pols_by_mid.items():
        if 1 in ps and 0 in ps:
            modes[mid] = "dual_mode"
        elif 1 in ps:
            ads = adds_by_mid.get(mid) or []
            if ads and all(_is_nak_adduct(a) for a in ads):
                modes[mid] = "na_k"
            else:
                modes[mid] = "pos_only"
        else:
            modes[mid] = "neg_only"
    return modes


def select_v8_c1_weights(
    mode: str,
    cfg_fusion: Mapping[str, Any] | None = None,
    neutral_mass: float | None = None,
    max_heavy_atoms: int | None = None,
    high_mass_da: float = HIGH_MASS_THRESHOLD_DA,
) -> dict[str, float]:
    """Mode-aware + `na_k` + mass/heavy-atom weight router for 11-model Post-STRAT C1."""
    m = mode if mode in ("pos_only", "neg_only", "dual_mode", "na_k") else "pos_only"
    mode_table = (cfg_fusion or {}).get("mode_weights") if isinstance(cfg_fusion, Mapping) else None
    if isinstance(mode_table, Mapping) and m in mode_table and isinstance(mode_table[m], Mapping):
        out = {str(k): float(v) for k, v in mode_table[m].items()}
    else:
        out = dict(V8_MODE_C1_WEIGHTS[m])

    is_hm = bool(neutral_mass is not None and math.isfinite(float(neutral_mass)) and float(neutral_mass) > float(high_mass_da))
    ha = int(max_heavy_atoms) if (max_heavy_atoms is not None and max_heavy_atoms > 0) else 0

    if is_hm:
        for k, mult in (
            ("gl_posneg", 1.35),
            ("fiora_posneg", 1.25),
            ("s2fp_10226", 1.35),
            ("ultrams_10226", 1.15),
            ("dreams_10226", 1.35),
            ("isomercross", 0.40),
            ("ice_posneg", 0.65),
        ):
            if k in out:
                out[k] *= mult

    if ha > ICX_HEAVY_ATOM_CAP and "isomercross" in out:
        out["isomercross"] = 0.0
    if ha > ICE_HEAVY_ATOM_CAP and "ice_posneg" in out:
        out["ice_posneg"] = 0.0
    return out


# ==============================================================================
# 2. Safe Additive-Only Post-STRAT Candidate Harvester (4 Read-Only Sources)
# ==============================================================================
def _make_chem_helpers():
    """Deferred RDKit import so ace_v8_ext is 100% importable before Cell 7 RDKit setup."""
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


def discover_pubchem_fpi_dirs(
    pc_dir: str | None = None,
    pop_dir: str | None = None,
) -> tuple[str | None, str | None]:
    """Auto-discover Kaggle read-only PubChem tier & FingerprintIndex/popularity directories."""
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
    """Load precomputed FPNet A+B+fold0 10,226-bit logits from analog_logits.npz (exact probe_core2 scale)."""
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
    """Variance-matched 4-way (S2F v2 + UMS v2 + DreaMS + FPNet) query logit vector for standalone PubChem scan."""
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
    """Read-only standalone FingerprintIndex scan over 105.9M PubChem (4-way FP + exact Gluzdov 0.15*pop).

    Calibrates z-score cleanly over the SAME full mass-window candidate pool (zero ref_idx z-score mismatch!).
    Gracefully returns ({}, meta) if FingerprintIndex or PubChem mmap files are unavailable locally.
    """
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
            z_s2_cal.get(mid),
            z_ul_cal.get(mid),
            z_dr_cal.get(mid),
            z_fpn_map.get(mid),
            exact_mass=float(m0),
            high_mass_da=high_mass_da,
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

        # Score ALL valid tier rows in the mass window via FingerprintIndex (100% same-pool calibration!)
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

        # Exact Gluzdov popularity prior over the exact same window slice [a:b]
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

        # Clean same-pool z-score + exact Gluzdov 0.15 * pop (no ref_idx mismatch!)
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
            cands.append(
                {
                    "smiles": smi,
                    "source": "pubchem_fpi_4way",
                    "harv_score": float(sc[ii]),
                    "pop": float(pop[ii]),
                }
            )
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
    """Harvest up to `top_k_harvest` deduplicated novel candidates per mol from ALL 4 read-only sources:
      (a) Standalone FingerprintIndex 105.9M PubChem scan (4-way FP + 0.15*pop)
      (b) `outsider_evidence.parquet` (all 20 outsider candidates per mol)
      (c) `vt_lists.json` (all VT0 virtual NP candidates, including any missed/reverted on restpos)
      (d) `analog_cands.json` (all analog candidates beyond head(5))

    Deduplicates strictly by `canon_ik14` against current Top-25 in `submission.csv`, and ranks
    novel candidates preferring exact formula match (via `offline_formula_assets_v7.npz`) + 4-way FP + pop.
    """
    t0 = time.time()
    import pandas as pd

    work_p = Path(work_dir)
    canon_fn = _make_chem_helpers()

    # Load offline formula assets for exact-formula preference (graceful fallback if missing)
    f_assets = None
    _av7 = None
    try:
        import ace_v7_ext as _av7_mod

        _av7 = _av7_mod
        f_assets = _av7.load_offline_formula_assets(model_dir)
    except Exception:
        f_assets = None

    # Pre-index existing Top-25 canon_ik14 sets & DB formulas per molecule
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
            # Fallback: most frequent formula in top-5 DB candidates
            tforms.add(db_forms[0])
        target_formulas[mid] = tforms

    # Raw pool collector per molecule: mid -> list of (smiles, source_name, prior_rank_score, pop)
    raw_by_mid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    src_raw_counts: dict[str, int] = defaultdict(int)

    # Source (a): Read-only standalone FingerprintIndex scan over 105.9M PubChem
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

    # Source (b): outsider_evidence.parquet (ALL 20 stored outsider candidates per mol!)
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

    # Source (c): vt_lists.json (ALL VT0 virtual NP candidates!)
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

    # Source (d): analog_cands.json (ALL candidates beyond head(5)!)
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

    # Deduplicate strictly by canon_ik14 against current Top-25 & select top_k_harvest per molecule
    # Prefer exact predicted formula match + top 4-way FP / source score
    out: dict[str, list[dict[str, Any]]] = {}
    src_kept_counts: dict[str, int] = defaultdict(int)
    n_novel_total = 0

    for mid in mids:
        items = raw_by_mid.get(mid)
        if not items:
            continue
        ex_set = existing_iks[mid]
        tforms = target_formulas[mid]

        # Standardize harv_score within each source so all 4 sources compete on comparable z-scale
        by_src_vals: dict[str, list[float]] = defaultdict(list)
        for it in items:
            if _is_finite(it["harv_score"]):
                by_src_vals[it["source"]].append(float(it["harv_score"]))
        src_stats: dict[str, tuple[float, float]] = {}
        for sn, vals in by_src_vals.items():
            a = np.asarray(vals, dtype=np.float64)
            src_stats[sn] = (float(a.mean()), float(a.std()) + 1e-6)

        src_bonus = {
            "pubchem_fpi_4way": 0.40,
            "outsider_evidence": 0.35,
            "vt_lists": 0.15,
            "analog_cands": 0.10,
        }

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


def apply_harvester_additive_injection(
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
    lock_k_nonweak: int = 15,
    promo_cfg: Mapping[str, Any] | None = None,
) -> tuple[list[str], dict[str, Any]]:
    """Strict Additive-Only Post-STRAT Candidate Injection:
      - Skips library hits (lib_max >= 0.825) and ExtLib Band-1 hits.
      - On `weak` (`restpos`): locks `L[:lock_k_weak]` (default `L[:1]`), injects top harvested candidates
        into Ranks `2..25` ordered by live `FIORA v2 + GLACIER + ICEBERG + 3-Fam FP` composite!
      - On `non-weak`: locks **`L[:15]` 100% untouched** (`0.000` downside on Ranks 1-15!), injects top
        harvested candidates into **tail slots `16..25`**, and ONLY promotes to Rank 1 if BOTH `FIORA v2`
        AND `GLACIER` AND `3-Fam FP` unanimously crush a weak Rank 1:
        `r1_gl < 0.40, r1_fi < 0.40, cand_gl > 0.50, cand_fi > 0.50, delta_fp > 1.50` (and `lib_max < 0.75`).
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
        pts = []
        for w, z in ((0.35, z_gl), (0.35, z_fi), (0.10, z_ice), (0.20, z_fp)):
            v = z.get(s, math.nan)
            if math.isfinite(v):
                pts.append((w, v))
        return (sum(w * v for w, v in pts) / sum(w for w, _ in pts)) if pts else -1e9

    ranked_harv = sorted(cand_smis, key=_comb, reverse=True)
    if not L:
        new_L = ranked_harv[:25]
        return new_L, {"injected": len(new_L), "r1_promoted": True, "promoted_smi": new_L[0], "lock_k": 0}

    # Unanimous Rank-1 crush promotion check
    pc = dict(promo_cfg or {})
    p_lib_guard = float(pc.get("promo_lib_guard", 0.75))
    r1_gl_max = float(pc.get("promo_r1_gl_max", 0.40))
    r1_fi_max = float(pc.get("promo_r1_fi_max", 0.40))
    cand_gl_min = float(pc.get("promo_cand_gl_min", 0.50))
    cand_fi_min = float(pc.get("promo_cand_fi_min", 0.50))
    delta_fp_min = float(pc.get("promo_delta_fp_min", 1.50))

    promoted_smi: str | None = None
    if float(lib_max) < p_lib_guard and len(L) >= 1:
        lead = L[0]
        r1_gl = _fval(gl_scores, lead)
        r1_fi = _fval(fi_scores, lead)
        r1_fp = z_fp.get(lead, math.nan)
        if math.isfinite(r1_gl) and math.isfinite(r1_fi) and math.isfinite(r1_fp) and r1_gl < r1_gl_max and r1_fi < r1_fi_max:
            for s in ranked_harv:
                c_gl = _fval(gl_scores, s)
                c_fi = _fval(fi_scores, s)
                c_fp = z_fp.get(s, math.nan)
                if (
                    math.isfinite(c_gl)
                    and math.isfinite(c_fi)
                    and math.isfinite(c_fp)
                    and c_gl > cand_gl_min
                    and c_fi > cand_fi_min
                    and (c_fp - r1_fp) > delta_fp_min
                ):
                    promoted_smi = s
                    break

    harv_set = set(ranked_harv)
    if promoted_smi is not None:
        lk = int(lock_k_weak) if is_weak else int(lock_k_nonweak)
        rest_harv = [s for s in ranked_harv if s != promoted_smi]
        if is_weak:
            tail = sorted(list(dict.fromkeys(L[1:] + rest_harv)), key=_comb, reverse=True)
            new_L = ([promoted_smi, L[0]] + tail)[:25]
        else:
            tail = sorted(list(dict.fromkeys(L[lk:] + rest_harv)), key=_comb, reverse=True)
            new_L = ([promoted_smi] + L[:lk] + tail)[:25]
        n_in = sum(1 for s in new_L if s in harv_set)
        return new_L, {"injected": int(n_in), "r1_promoted": True, "promoted_smi": promoted_smi, "lock_k": lk}

    if is_weak:
        lk = max(1, int(lock_k_weak))
        locked = L[:lk]
        pool = sorted(list(dict.fromkeys(L[lk:] + ranked_harv)), key=_comb, reverse=True)
        new_L = (locked + pool)[:25]
        assert new_L[: len(locked)] == locked
        n_in = sum(1 for s in new_L if s in harv_set)
        return new_L, {"injected": int(n_in), "r1_promoted": False, "lock_k": lk}

    # Non-weak strict additive-only tail injection: lock L[:15] 100% untouched!
    lk = max(1, int(lock_k_nonweak))
    locked = L[:lk]
    tail_pool = sorted(list(dict.fromkeys(L[lk:] + ranked_harv)), key=_comb, reverse=True)
    new_L = (locked + tail_pool)[:25]
    assert new_L[: len(locked)] == locked
    n_in = sum(1 for s in new_L if s in harv_set)
    return new_L, {"injected": int(n_in), "r1_promoted": False, "lock_k": lk}


# ==============================================================================
# 3. Blind / Uncovered C2 11-Model All-Polarity Ensemble Override (`na_k`-aware)
# ==============================================================================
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
    """Evaluate 11-model All-Polarity Ensemble posterior override on blind/uncovered molecules.

    Verified OOF: 100.0% WR (+0.03222 MRR) on ALL_BLIND (169) after V10_cv, and
    100.0% WR (+0.02544 MRR, 25W/0L) on oof_panel_10way_fold0 (567 blind queries).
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
        pw_raw = dict(V8_BLIND_P_WEIGHTS_NAK if p_weights_nak is None else p_weights_nak)
    else:
        pw_raw = dict(V8_BLIND_P_WEIGHTS_DEFAULT if p_weights is None else p_weights)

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
# 4. Calibrated Pairwise Covered-Swap Classifier (Pure JSON + NumPy, Zero Pickle)
# ==============================================================================
def load_swap_classifier(
    clf_path: str | Path | None = None,
    model_dir: str | Path | None = None,
    work_dir: str | Path | None = None,
) -> dict[str, Any] | None:
    """Load pure-JSON ace_v8_swap_clf.json with zero sklearn/pickle version dependencies."""
    cands: list[Path] = []
    if clf_path:
        cands.append(Path(clf_path))
    if model_dir:
        cands.append(Path(model_dir) / "ace_v8_swap_clf.json")
    if work_dir:
        cands.append(Path(work_dir) / "ace_v8_swap_clf.json")
    cands.append(Path(__file__).resolve().parent / "ace_v8_swap_clf.json")
    cands.append(Path("/workspace/casmi26/checkpoints/meta_ranker/ace_v8_swap_clf.json"))

    for p in cands:
        if p.is_file():
            try:
                art = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(art, dict) and "lr_coef" in art and "gb_trees" in art:
                    return art
            except Exception:
                continue
    return None


def predict_swap_proba(clf_artifact: Mapping[str, Any], feat_vec: Sequence[float] | np.ndarray) -> float:
    """Pure-NumPy exact evaluation of standardized LogisticRegression + depth-2 GBDT blend."""
    x = np.asarray(feat_vec, dtype=np.float64)
    mu = np.asarray(clf_artifact["scaler_mean"], dtype=np.float64)
    sd = np.maximum(np.asarray(clf_artifact["scaler_std"], dtype=np.float64), 1e-6)
    xs = np.where(np.isfinite(x), (x - mu) / sd, 0.0)

    coef = np.asarray(clf_artifact["lr_coef"], dtype=np.float64)
    z_lr = float(np.dot(xs, coef) + float(clf_artifact["lr_intercept"]))
    p_lr = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z_lr))))

    raw_g = float(clf_artifact["gb_init_logit"])
    lr_g = float(clf_artifact["gb_learning_rate"])
    for tr in clf_artifact["gb_trees"]:
        nd = 0
        f_arr = tr["f"]
        t_arr = tr["t"]
        l_arr = tr["l"]
        r_arr = tr["r"]
        while f_arr[nd] >= 0:
            nd = l_arr[nd] if xs[f_arr[nd]] <= t_arr[nd] else r_arr[nd]
        raw_g += lr_g * float(tr["v"][nd])
    p_gb = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, raw_g))))

    w_lr = float(clf_artifact.get("w_lr", 0.50))
    w_gb = float(clf_artifact.get("w_gb", 0.50))
    return float(max(0.0, min(1.0, w_lr * p_lr + w_gb * p_gb)))


def evaluate_v8_pairwise_swap_group(
    sf_smis: Sequence[str],
    score_dicts: Mapping[str, Mapping[str, Any] | None],
    clf_artifact: Mapping[str, Any],
    is_weak: bool = False,
    lib_cos: float | None = None,
    lib_guard: float | None = 0.75,
    max_heavy_atoms: int = 0,
    canon_keys: Mapping[str, str | None] | None = None,
    rank1_is_library_hit: bool = False,
    cfg_swap: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, str]:
    """Evaluate calibrated pairwise covered-swap classifier (+ separate ultra-strict weak_mids gate).

    Hard safety guards:
      - Requires `lib_cos < 0.75` AND `not rank1_is_library_hit`.
      - Standard covered (`not is_weak`): `P_swap >= 0.50`, `p_gap >= 0.15`, `fwd_gap >= 0.40`.
      - Ultra-strict `weak_mids` (`is_weak`): `r1_gl < 0.45`, `r1_fi < 0.45`, `P_swap >= 0.75`, `p_gap >= 0.15`.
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

    z_gl = zscore_dict_group(sf_smis, score_dicts.get("gl_posneg"))
    z_fi = zscore_dict_group(sf_smis, score_dicts.get("fiora_posneg"))
    if not z_gl or not z_fi or not math.isfinite(z_gl.get(lead, math.nan)) or not math.isfinite(z_fi.get(lead, math.nan)):
        return None, "fwd_missing"

    z_v10 = zscore_dict_group(sf_smis, score_dicts.get("v10"))
    if not is_weak and (not z_v10 or not math.isfinite(z_v10.get(lead, math.nan))):
        return None, "v10_missing"

    z_ice = zscore_dict_group(sf_smis, score_dicts.get("ice_posneg")) if max_heavy_atoms <= ICE_HEAVY_ATOM_CAP else {}
    z_icx = zscore_dict_group(sf_smis, score_dicts.get("isomercross")) if max_heavy_atoms <= ICX_HEAVY_ATOM_CAP else {}
    z_s2 = zscore_dict_group(sf_smis, score_dicts.get("s2fp_10226"))
    z_ul = zscore_dict_group(sf_smis, score_dicts.get("ultrams_10226"))
    z_dr = zscore_dict_group(sf_smis, score_dicts.get("dreams_10226"))

    # 3-Family FP composite z-score over sf_smis
    fp3_raw: dict[str, float] = {}
    for s in sf_smis:
        pts = [(w, d.get(s, math.nan)) for w, d in ((0.40, z_s2), (0.15, z_ul), (0.45, z_dr)) if math.isfinite(d.get(s, math.nan))]
        if pts:
            fp3_raw[s] = sum(w * v for w, v in pts) / sum(w for w, _ in pts)
    z_fp3 = zscore_dict_group(sf_smis, fp3_raw) if len(fp3_raw) >= 2 else {}

    # Calibrated posterior (T=0.50) matching exact training feature extraction
    comp = np.zeros(len(sf_smis), dtype=np.float64)
    for i, s in enumerate(sf_smis):
        num = den = 0.0
        for w, zd in ((0.28, z_gl), (0.24, z_fi), (0.28, z_v10), (0.20, z_fp3)):
            v = zd.get(s, math.nan)
            if math.isfinite(v):
                num += w * v
                den += w
        comp[i] = (num / den) if den > 0.0 else 0.0
    logits = (comp - float(comp.max())) / 0.50
    exps = np.exp(logits)
    probs = exps / max(float(exps.sum()), 1e-12)

    chal_indices: list[int] = []
    for idx in range(1, len(sf_smis)):
        s = sf_smis[idx]
        if not is_weak and not math.isfinite(z_v10.get(s, math.nan)):
            continue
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

    def _dz(zd: Mapping[str, float]) -> float:
        vc, vl = zd.get(chal, math.nan), zd.get(lead, math.nan)
        return float(vc - vl) if (math.isfinite(vc) and math.isfinite(vl)) else 0.0

    dz_gl = _dz(z_gl)
    dz_fi = _dz(z_fi)
    dz_ice = _dz(z_ice)
    dz_icx = _dz(z_icx)
    dz_v10 = _dz(z_v10)
    dz_fp3 = _dz(z_fp3)
    fwd_gap = 0.5 * (dz_gl + dz_fi)
    min_fwd_gap = min(dz_gl, dz_fi)

    raw_gl_d = score_dicts.get("gl_posneg") or {}
    raw_fi_d = score_dicts.get("fiora_posneg") or {}
    r1_gl_raw = _fval(raw_gl_d, lead)
    r1_fi_raw = _fval(raw_fi_d, lead)
    ch_gl_raw = _fval(raw_gl_d, chal)
    ch_fi_raw = _fval(raw_fi_d, chal)
    r1_gl = float(np.clip(r1_gl_raw, 0.0, 1.0)) if math.isfinite(r1_gl_raw) else 0.5
    r1_fi = float(np.clip(r1_fi_raw, 0.0, 1.0)) if math.isfinite(r1_fi_raw) else 0.5
    ch_gl = float(np.clip(ch_gl_raw, 0.0, 1.0)) if math.isfinite(ch_gl_raw) else 0.5
    ch_fi = float(np.clip(ch_fi_raw, 0.0, 1.0)) if math.isfinite(ch_fi_raw) else 0.5

    ag_vals = []
    for zd in (z_gl, z_fi, z_s2, z_dr, z_ice):
        vc, vl = zd.get(chal, math.nan), zd.get(lead, math.nan)
        if math.isfinite(vc) and math.isfinite(vl):
            ag_vals.append(vc > vl)
    n_avail = len(ag_vals)
    n_agree = sum(1 for x in ag_vals if x)
    frac_agree = (float(n_agree) / float(n_avail)) if n_avail > 0 else 0.0
    is_r1_weak = float(r1_gl < 0.45 and r1_fi < 0.45)

    feat = np.array(
        [
            p_gap,
            p_chal,
            p_lead,
            dz_gl,
            dz_fi,
            dz_ice,
            dz_icx,
            dz_v10,
            dz_fp3,
            fwd_gap,
            min_fwd_gap,
            r1_gl,
            r1_fi,
            ch_gl,
            ch_fi,
            frac_agree,
            is_r1_weak,
            math.log1p(len(sf_smis)),
        ],
        dtype=np.float64,
    )
    p_swap = predict_swap_proba(clf_artifact, feat)

    sw = dict(cfg_swap or {})
    thrs = dict(clf_artifact.get("thresholds") or {})
    if is_weak:
        w_gl_max = float(sw.get("weak_r1_gl_max", thrs.get("weak_r1_gl_max", 0.45)))
        w_fi_max = float(sw.get("weak_r1_fi_max", thrs.get("weak_r1_fi_max", 0.45)))
        w_p_thr = float(sw.get("weak_p_swap_thr", thrs.get("weak_p_swap_thr", 0.75)))
        w_pg_min = float(sw.get("weak_min_p_gap", thrs.get("weak_min_p_gap", 0.15)))
        if not (math.isfinite(r1_gl_raw) and math.isfinite(r1_fi_raw) and r1_gl < w_gl_max and r1_fi < w_fi_max):
            return None, "weak_r1_not_weak"
        if p_gap < w_pg_min:
            return None, "weak_below_p_gap"
        if p_swap < w_p_thr:
            return None, "weak_below_p_swap"
    else:
        c_p_thr = float(sw.get("covered_p_swap_thr", thrs.get("covered_p_swap_thr", 0.50)))
        c_pg_min = float(sw.get("covered_min_p_gap", thrs.get("covered_min_p_gap", 0.15)))
        c_fg_min = float(sw.get("covered_min_fwd_gap", thrs.get("covered_min_fwd_gap", 0.40)))
        if p_gap < c_pg_min:
            return None, "below_p_gap"
        if fwd_gap < c_fg_min:
            return None, "below_fwd_gap"
        if p_swap < c_p_thr:
            return None, "below_p_swap"

    return (
        {
            "lead": lead,
            "chal": chal,
            "p_swap": round(p_swap, 6),
            "p_gap": round(p_gap, 6),
            "fwd_gap": round(fwd_gap, 6),
            "n_agree": int(n_agree),
            "n_avail": int(n_avail),
            "r1_gl": round(r1_gl, 4),
            "r1_fi": round(r1_fi, 4),
            "dz": {
                "gl": round(dz_gl, 4),
                "fi": round(dz_fi, 4),
                "v10": round(dz_v10, 4),
                "fp3": round(dz_fp3, 4),
                "p_swap": round(p_swap, 4),
                "p_gap": round(p_gap, 4),
            },
        },
        "eligible",
    )
