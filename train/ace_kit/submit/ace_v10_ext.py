"""Team Ace v10-neon Extensions — 21-Model Hybrid Z-RRF Super-Ensemble on Bug-Free Ace v9-pure Foundation:
  1. Runtime Wrapper for `cosmorin/casmi26-neon-3neural-scorers` (ALL 8 orthogonal zero-leakage PyTorch
     architectures: EM-FPFormer, SpecConvResNet-FP, CrossAttn-SpecMol v3, IsoSet-CrossAttn v2,
     ZERO-FP MolGraph-2D v2, ZERO-FP AtomPeak-Bridge v1, FragDiff-EMFormer v2, FragDiff-Bridge v1).
     Loads architecture definitions directly from the attached Kaggle dataset (ZERO notebook bloat!),
     with per-model CUDA cache clearing, budget guard, and graceful fallback.
  2. Mode-Aware 21-Model Hybrid Z-RRF (`0.75*z + 0.25*RRF_k4`, `sig_scale=1.80`, strict `KEEP1=True`)
     slot-preserving same-formula Post-STRAT C1 fusion:
     - 13 Ace models (V10/V9/CP/V11 + orig_ICE/GL + 5f GLACIER-PosNeg + 5f FIORA v2 + 5f ICEBERG-PosNeg
       + 5f IsomerCross + 5f Spec2FP v2 + 3f UltraMS v2 + 5f DreaMS-10226)
     - PLUS 8 cosmorin architectures with mode-specific `cosmo_alpha` (`pos_only=0.16, dual_mode=0.06,
       neg_only=0.22, na_k=0.25`), preserving 5/5 positive folds on BOTH 100%-zero-leak `val_enveda_np`
       AND `clean464` across ALL 4 modes!
  3. `Blind11+Cosmo` (`na_k`-aware, `w_cosmo=0.15`) C2 Rank-1 override on blind/uncovered molecules
     (`cap_covered=0`, `cap_weak=0`, exact runtime `has_i or has_g` coverage).
  4. Fixed Tail-Only `D3` (`MSNovelist-10226 v2`, `max_db <= 0.40` trigger, `lock_k = 15`, `max_db <= 0.35`).

Pure-Python + NumPy module with deferred RDKit/Torch imports (100% safe before Cell 7 RDKit install!).
"""

from __future__ import annotations

import gc
import importlib.util
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

FP_SELECTED_BITS = 10226
HIGH_MASS_THRESHOLD_DA = 550.0
ICX_HEAVY_ATOM_CAP = 64
ICE_HEAVY_ATOM_CAP = 100

COSMO_MODEL_NAMES: Tuple[str, ...] = (
    "cosmo_em",
    "cosmo_cv",
    "cosmo_xa3",
    "cosmo_iso2",
    "cosmo_mg2",
    "cosmo_apb",
    "cosmo_fd2",
    "cosmo_fdb",
)

COSMO_DEFAULT_WEIGHTS: Dict[str, float] = {
    "cosmo_em": 0.19,
    "cosmo_cv": 0.15,
    "cosmo_xa3": 0.10,
    "cosmo_iso2": 0.07,
    "cosmo_mg2": 0.07,
    "cosmo_apb": 0.11,
    "cosmo_fd2": 0.21,
    "cosmo_fdb": 0.10,
}

V10_COSMO_ALPHA_BY_MODE: Dict[str, float] = {
    "pos_only": 0.16,
    "dual_mode": 0.06,
    "neg_only": 0.22,
    "na_k": 0.25,
}

V10_ACE13_MODE_WEIGHTS: Dict[str, Dict[str, float]] = {
    "pos_only": {
        "v10": 0.1408, "v9": 0.0640, "cp": 0.0640, "v11": 0.0512,
        "orig_gl": 0.0490, "orig_ice": 0.0420,
        "gl_posneg": 0.0910, "fiora_posneg": 0.2000, "ice_posneg": 0.0780, "isomercross": 0.0200,
        "s2fp_10226": 0.0800, "ultrams_10226": 0.0300, "dreams_10226": 0.0900,
    },
    "dual_mode": {
        "v10": 0.0880, "v9": 0.0400, "cp": 0.0400, "v11": 0.0320,
        "orig_gl": 0.0700, "orig_ice": 0.0560,
        "gl_posneg": 0.1300, "fiora_posneg": 0.2400, "ice_posneg": 0.1040, "isomercross": 0.0400,
        "s2fp_10226": 0.0640, "ultrams_10226": 0.0240, "dreams_10226": 0.0720,
    },
    "neg_only": {
        "v10": 0.1540, "v9": 0.0700, "cp": 0.0700, "v11": 0.0560,
        "orig_gl": 0.0000, "orig_ice": 0.0000,
        "gl_posneg": 0.3300, "fiora_posneg": 0.2200, "ice_posneg": 0.0000, "isomercross": 0.0000,
        "s2fp_10226": 0.0400, "ultrams_10226": 0.0150, "dreams_10226": 0.0450,
    },
    "na_k": {
        "v10": 0.2640, "v9": 0.1200, "cp": 0.1200, "v11": 0.0960,
        "orig_gl": 0.0000, "orig_ice": 0.0000,
        "gl_posneg": 0.0800, "fiora_posneg": 0.2600, "ice_posneg": 0.0000, "isomercross": 0.0000,
        "s2fp_10226": 0.0240, "ultrams_10226": 0.0090, "dreams_10226": 0.0270,
    },
}

V10_BLIND_P_WEIGHTS_DEFAULT: Dict[str, float] = {
    "gl_posneg": 0.28, "fiora_posneg": 0.24, "v10": 0.28,
    "s2fp_10226": 0.08, "ultrams_10226": 0.03, "dreams_10226": 0.09,
}
V10_BLIND_P_WEIGHTS_NAK: Dict[str, float] = {
    "gl_posneg": 0.18, "fiora_posneg": 0.24, "v10": 0.44,
    "s2fp_10226": 0.04, "ultrams_10226": 0.05, "dreams_10226": 0.05,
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


def zscore_dict_group(smis: Sequence[str], score_dict: Mapping[str, Any] | None) -> Dict[str, float]:
    """ddof=0 z-score over a candidate group."""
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


def _z_ddof1_vec(vals: np.ndarray) -> np.ndarray:
    """Exact gl_fuse ddof=1 z-score; missing / std=0 / n<2 -> 0.0."""
    v = np.asarray(vals, dtype=np.float64)
    ok = np.isfinite(v)
    n = int(ok.sum())
    if n < 2:
        return np.zeros_like(v, dtype=np.float64)
    xs = v[ok]
    mu = float(xs.mean())
    sd = float(math.sqrt(float(np.sum((xs - mu) ** 2)) / (n - 1)))
    if sd <= 1e-12:
        return np.zeros_like(v, dtype=np.float64)
    return np.where(ok, (v - mu) / sd, 0.0)


def _is_nak_adduct(adduct: Any) -> bool:
    s = str(adduct or "").upper().replace(" ", "")
    return ("+NA" in s) or ("+K" in s)


def compute_query_mode_groups_v10(
    test_df: Any,
    wanted_mids: Sequence[str] | None = None,
) -> Dict[str, str]:
    """Classify each molecule_id into 'dual_mode', 'neg_only', 'na_k', or 'pos_only'."""
    want_set = set(str(m) for m in wanted_mids) if wanted_mids is not None else None
    pols_by_mid: Dict[str, set[int]] = {}
    adds_by_mid: Dict[str, List[str]] = {}
    for r in test_df.itertuples(index=False):
        mid = str(getattr(r, "molecule_id", ""))
        if not mid or (want_set is not None and mid not in want_set):
            continue
        im = str(getattr(r, "ionization_mode", "") or "").lower().strip()
        ad = str(getattr(r, "adduct", "") or "").strip()
        p_bin = 0 if (im.startswith("neg") or ad.endswith("-")) else 1
        pols_by_mid.setdefault(mid, set()).add(p_bin)
        adds_by_mid.setdefault(mid, []).append(ad)
    modes: Dict[str, str] = {}
    for mid, ps in pols_by_mid.items():
        if 1 in ps and 0 in ps:
            modes[mid] = "dual_mode"
        elif 1 in ps:
            ads = adds_by_mid.get(mid) or []
            modes[mid] = "na_k" if (ads and all(_is_nak_adduct(a) for a in ads)) else "pos_only"
        else:
            modes[mid] = "neg_only"
    return modes


def is_covered_runtime_sanpier(mid: str, S: Mapping[str, Any]) -> bool:
    """Exact runtime `has_i or has_g` coverage matching sanpier-0531 100%."""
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


# ==============================================================================
# 1. Runtime Runner for `cosmorin/casmi26-neon-3neural-scorers` (All 8 Archs)
# ==============================================================================
def _load_py_mod(path: Path, mod_name: str):
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {mod_name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _find_first_file(root: Path, filename: str, must_contain: Optional[str] = None) -> Optional[Path]:
    if not root.exists():
        return None
    direct = root / filename
    if direct.is_file() and (must_contain is None or must_contain in str(direct)):
        return direct
    hits = []
    for p in root.rglob(filename):
        if p.is_file() and (must_contain is None or must_contain in str(p)):
            hits.append(p)
    if not hits:
        return None
    hits.sort(key=lambda p: len(str(p)))
    return hits[0]


def score_cosmorin_8arch_v10(
    test_df: Any,
    cands_by_mid: Mapping[str, Sequence[str]],
    assets_root: str | Path = "/kaggle/input",
    models_dir_override: str | Path | None = None,
    casmi_code_override: str | Path | None = None,
    fp_bits_override: str | Path | None = None,
    device: Optional[str] = None,
    budget_s: float = 900.0,
    deadline_abs: Optional[float] = None,
    cosmo_weights: Mapping[str, float] | None = None,
) -> Tuple[Dict[str, Dict[str, Dict[str, float]]], Dict[str, Dict[str, float]], Dict[str, Any]]:
    """Score ALL 8 orthogonal cosmorin neural architectures on `cands_by_mid`.

    Returns:
      - `per_model_scores`: {model_name: {mid: {smi: float}}} for each succeeded model in COSMO_MODEL_NAMES
      - `cosmo_ens_scores`: {mid: {smi: float}} weighted z-composite across succeeded cosmorin models
      - `audit`: rich status/timing/coverage dictionary
    """
    import torch

    t0 = time.time()
    assets_p = Path(assets_root)
    if device is None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    hard_deadline = min(t0 + float(budget_s), float(deadline_abs)) if deadline_abs is not None else (t0 + float(budget_s))

    audit: Dict[str, Any] = {
        "stage": "upgrade_n_v10_cosmorin_8arch",
        "status": "init",
        "device": device,
        "n_mols_in": len(cands_by_mid),
        "models_succeeded": [],
        "models_failed": {},
        "timings": {},
        "all_eight_ok": False,
    }

    # Resolve cosmorin models directory (fast direct Kaggle paths first, rglob fallback)
    if models_dir_override is not None:
        models_dir = Path(models_dir_override)
    else:
        em_hit = None
        for _cand in (
            assets_p / "casmi26-neon-3neural-scorers" / "em_fpformer_v1.pt",
            assets_p / "datasets" / "cosmorin" / "casmi26-neon-3neural-scorers" / "em_fpformer_v1.pt",
        ):
            if _cand.is_file():
                em_hit = _cand
                break
        if em_hit is None:
            em_hit = _find_first_file(assets_p, "em_fpformer_v1.pt")
        if em_hit is None:
            audit["status"] = "missing_cosmorin_dataset"
            return {}, {}, audit
        models_dir = em_hit.parent
    audit["models_dir"] = str(models_dir)

    # Resolve casmi/chem.py & casmi/fpnet6.py (fast direct Kaggle paths first)
    if casmi_code_override is not None:
        casmi_code_dir = str(Path(casmi_code_override))
    else:
        fp6_hit = None
        for _cand in (
            assets_p / "casmi26-attributed-v4g-reproduction-assets" / "casmi26-v4b-models" / "code" / "casmi" / "fpnet6.py",
            assets_p / "datasets" / "dmitriigluzdov" / "casmi26-attributed-v4g-reproduction-assets" / "casmi26-v4b-models" / "code" / "casmi" / "fpnet6.py",
        ):
            if _cand.is_file():
                fp6_hit = _cand
                break
        if fp6_hit is None:
            fp6_hit = _find_first_file(assets_p, "fpnet6.py")
        if fp6_hit is None:
            audit["status"] = "missing_casmi_fpnet6"
            return {}, {}, audit
        casmi_code_dir = str(fp6_hit.parent.parent)

    for _mk in [k for k in list(sys.modules.keys()) if k == "casmi" or k.startswith("casmi.")]:
        sys.modules.pop(_mk, None)
    if casmi_code_dir in sys.path:
        sys.path.remove(casmi_code_dir)
    sys.path.insert(0, casmi_code_dir)
    from casmi import chem as chem_mod, fpnet6 as fpnet6_mod  # type: ignore
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")

    # Resolve fp_bits.npy (+ pool_meta.parquet / pool_fp.npy if present for 10x faster FP lookup!)
    if fp_bits_override is not None:
        fp_bits_p = Path(fp_bits_override)
    else:
        fp_bits_p = None
        for _cand in (
            assets_p / "casmi26-attributed-v4g-reproduction-assets" / "casmi26-v2-pool" / "fp_bits.npy",
            assets_p / "datasets" / "dmitriigluzdov" / "casmi26-attributed-v4g-reproduction-assets" / "casmi26-v2-pool" / "fp_bits.npy",
            assets_p / "casmi26-fold-safe-fpnet" / "fp_bits.npy",
        ):
            if _cand.is_file():
                fp_bits_p = _cand
                break
        if fp_bits_p is None:
            fp_bits_p = _find_first_file(assets_p, "fp_bits.npy", must_contain="v2") or _find_first_file(assets_p, "fp_bits.npy")
    if fp_bits_p is None or not fp_bits_p.is_file():
        audit["status"] = "missing_fp_bits"
        return {}, {}, audit
    pool_meta_p = fp_bits_p.parent / "pool_meta.parquet"
    pool_fp_p = fp_bits_p.parent / "pool_fp.npy"

    # Load cosmorin helper modules directly from dataset
    n5 = _load_py_mod(models_dir / "neon_5neural_fusion.py", "cosmo_n5")
    n4 = _load_py_mod(models_dir / "neon4_isoset_fusion.py", "cosmo_n4")
    n7 = _load_py_mod(models_dir / "neon5_molgraph_fusion.py", "cosmo_n7")
    n8 = _load_py_mod(models_dir / "neon6_fragdiff_fusion.py", "cosmo_n8")
    n17 = _load_py_mod(models_dir / "neon17_e160_12arch_fdb_fusion.py", "cosmo_n17")

    fp_bits = np.load(str(fp_bits_p))
    nbits = int(len(fp_bits))

    active_mids = [str(m) for m, L in cands_by_mid.items() if len(L) >= 2]
    audit["n_active_mols"] = len(active_mids)
    if not active_mids:
        audit["status"] = "no_active_mols"
        return {}, {}, audit

    cands_clean: Dict[str, List[str]] = {m: list(cands_by_mid[m])[:25] for m in active_mids}
    uniq_smis = sorted({s for m in active_mids for s in cands_clean[m]})
    smi_to_u = {s: i for i, s in enumerate(uniq_smis)}

    # 1. Shared FP + formula/element + 2D Graph featurization (computed ONCE for all 8 models!)
    t_fp = time.time()
    fp_map, fp_stats = n5._extract_shortlist_fps(uniq_smis, fp_bits, pool_meta_p, pool_fp_p, chem_mod)
    _, el_map = n4._extract_formulas_and_elems(uniq_smis, chem_mod)
    t_g = time.time()
    u_atoms, u_pair, u_gdesc, u_gvalid = n7._featurize_2d_graphs(uniq_smis)
    audit["fp_stats"] = fp_stats
    audit["fp_seconds"] = round(t_g - t_fp, 2)
    audit["graph_seconds"] = round(time.time() - t_g, 2)
    audit["graph_valid"] = int(u_gvalid.sum())
    audit["graph_fail"] = int((~u_gvalid).sum())

    u_fp = np.zeros((len(uniq_smis), nbits), dtype=np.float32)
    for u_idx, s in enumerate(uniq_smis):
        v = fp_map.get(s)
        if v is not None:
            u_fp[u_idx] = v

    fp_by_mol: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    el_by_mol: Dict[str, np.ndarray] = {}
    uidx_by_mol: Dict[str, np.ndarray] = {}
    for mid in active_mids:
        top = cands_clean[mid]
        K = len(top)
        mat = np.zeros((K, nbits), dtype=np.float32)
        valid = np.zeros(K, dtype=bool)
        el_cnt = np.zeros((K, len(n4.ELEMS)), dtype=np.float32)
        uidx = np.zeros(K, dtype=np.int32)
        for j, s in enumerate(top):
            v = fp_map.get(s)
            if v is not None:
                mat[j] = v
                valid[j] = True
            el_cnt[j] = el_map[s]
            uidx[j] = smi_to_u[s]
        fp_by_mol[mid] = (mat, valid)
        el_by_mol[mid] = n4._elem_counts_to_feats(el_cnt, mat.sum(axis=1))
        uidx_by_mol[mid] = uidx

    active_set = set(active_mids)
    spec_sub = test_df[test_df["molecule_id"].astype(str).isin(active_set)]
    s_items, s_spans, m_items, m_spans = n5.build_items_for_molecules(active_mids, spec_sub, chem_mod, fpnet6_mod)
    n_adduct = int(len(chem_mod.ADDUCT_LIST))
    audit["n_single_specs"] = len(s_items)
    audit["n_merged_specs"] = len(m_items)

    raw_arrs: Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]] = {}

    def _time_left() -> float:
        return hard_deadline - time.time()

    def _clear_gpu():
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Model 1: EM-FPFormer
    p_em = models_dir / "em_fpformer_v1.pt"
    if p_em.is_file() and _time_left() > 15.0:
        tm = time.time()
        try:
            with torch.inference_mode():
                ck = torch.load(str(p_em), map_location="cpu", weights_only=False)
                cfg = dict(ck["cfg"]); cfg["n_adduct"] = n_adduct
                model = n5.EMFPFormer(**cfg).to(device); model.load_state_dict(ck["state_dict"]); model.eval()
                def _run_em(items):
                    if not items: return np.zeros((0, model.nbits), np.float32), np.zeros((0, model.emb_dim), np.float32)
                    zs, embs = [], []
                    for i in range(0, len(items), 128):
                        z, emb, _ = model.encode_spectra(*n5._collate_items(items[i:i+128], device))
                        zs.append(z.float().cpu().numpy()); embs.append(emb.float().cpu().numpy())
                    return np.concatenate(zs, 0), np.concatenate(embs, 0)
                sz, se = _run_em(s_items); mz, me = _run_em(m_items)
                out = {}
                for i, mid in enumerate(active_mids):
                    cfp, valid = fp_by_mol[mid]
                    a, b = s_spans[i]; ma, mb = m_spans[i]
                    pz, pe = [], []
                    if b > a: pz.append(sz[a:b].mean(0)); pe.append(se[a:b].mean(0))
                    if mb > ma: pz.append(mz[ma:mb].mean(0)); pe.append(me[ma:mb].mean(0))
                    if not pz or len(cfp) == 0: continue
                    mol_z = np.mean(pz, 0); em_v = np.mean(pe, 0); mol_emb = em_v / max(float(np.linalg.norm(em_v)), 1e-8)
                    fz = cfp @ mol_z
                    memb = model.encode_molecules(torch.as_tensor(cfp, device=device, dtype=torch.float32)).float().cpu().numpy()
                    out[mid] = (n5._zscore(0.45 * n5._zscore(fz, valid) + 0.55 * n5._zscore(memb @ mol_emb, valid), valid), valid)
                del model, ck
            raw_arrs["cosmo_em"] = out
            audit["timings"]["cosmo_em"] = round(time.time() - tm, 2)
        except Exception as exc:
            audit["models_failed"]["cosmo_em"] = repr(exc)[:180]
        finally:
            _clear_gpu()

    # Model 2: SpecConvResNet-FP
    p_cv = models_dir / "specconv_fp_v1.pt"
    if p_cv.is_file() and _time_left() > 15.0:
        tm = time.time()
        try:
            with torch.inference_mode():
                ck = torch.load(str(p_cv), map_location="cpu", weights_only=False)
                cfg = dict(ck["cfg"]); cfg["n_adduct"] = n_adduct
                model = n5.SpecConvResNetFP(**cfg).to(device); model.load_state_dict(ck["state_dict"]); model.eval()
                def _run_cv(items):
                    if not items: return np.zeros((0, model.nbits), np.float32), np.zeros((0, model.emb_dim), np.float32)
                    zs, embs = [], []
                    for i in range(0, len(items), 128):
                        chunk = items[i:i+128]
                        N = max(1, min(128, max((len(x["mz"]) for x in chunk), default=1)))
                        mz_a = np.zeros((len(chunk), N), np.float32); it_a = np.zeros((len(chunk), N), np.float32); pad_a = np.ones((len(chunk), N), bool)
                        for j, x in enumerate(chunk):
                            n = min(len(x["mz"]), N); mz_a[j, :n] = x["mz"][:n]; it_a[j, :n] = x["it"][:n]; pad_a[j, :n] = False
                        prec = np.array([x["prec"] for x in chunk], np.float32)
                        grid = n5.spectra_to_binned_grid(mz_a, it_a, pad_a, prec)
                        z, emb, _ = model.encode_spectra(
                            torch.as_tensor(grid, device=device), torch.as_tensor(prec, device=device),
                            torch.as_tensor([x["adduct_ix"] for x in chunk], device=device, dtype=torch.long),
                            torch.as_tensor([x["ce"] for x in chunk], device=device, dtype=torch.float32),
                            torch.as_tensor([x["ce_known"] for x in chunk], device=device, dtype=torch.float32),
                            torch.as_tensor([min(x["n_merged"] / 4.0, 1.0) for x in chunk], device=device, dtype=torch.float32),
                            torch.as_tensor([x["mode"] for x in chunk], device=device, dtype=torch.float32),
                        )
                        zs.append(z.float().cpu().numpy()); embs.append(emb.float().cpu().numpy())
                    return np.concatenate(zs, 0), np.concatenate(embs, 0)
                sz, se = _run_cv(s_items); mz, me = _run_cv(m_items)
                out = {}
                for i, mid in enumerate(active_mids):
                    cfp, valid = fp_by_mol[mid]
                    a, b = s_spans[i]; ma, mb = m_spans[i]
                    pz, pe = [], []
                    if b > a: pz.append(sz[a:b].mean(0)); pe.append(se[a:b].mean(0))
                    if mb > ma: pz.append(mz[ma:mb].mean(0)); pe.append(me[ma:mb].mean(0))
                    if not pz or len(cfp) == 0: continue
                    mol_z = np.mean(pz, 0); em_v = np.mean(pe, 0); mol_emb = em_v / max(float(np.linalg.norm(em_v)), 1e-8)
                    fz = cfp @ mol_z
                    memb = model.encode_molecules(torch.as_tensor(cfp, device=device, dtype=torch.float32)).float().cpu().numpy()
                    out[mid] = (n5._zscore(0.40 * n5._zscore(fz, valid) + 0.60 * n5._zscore(memb @ mol_emb, valid), valid), valid)
                del model, ck
            raw_arrs["cosmo_cv"] = out
            audit["timings"]["cosmo_cv"] = round(time.time() - tm, 2)
        except Exception as exc:
            audit["models_failed"]["cosmo_cv"] = repr(exc)[:180]
        finally:
            _clear_gpu()

    # Model 3: CrossAttn-SpecMol v3 (50/50 indiv + merged)
    p_xa = models_dir / "cross_attn_v3.pt"
    if not p_xa.is_file():
        p_xa = models_dir / "cross_attn_v2.pt"
    if p_xa.is_file() and _time_left() > 15.0:
        tm = time.time()
        try:
            with torch.inference_mode():
                ck = torch.load(str(p_xa), map_location="cpu", weights_only=False)
                cfg = dict(ck["cfg"]); cfg["n_adduct"] = n_adduct
                model = n5.CrossAttnSpecMol(**cfg).to(device); model.load_state_dict(ck["state_dict"], strict=True); model.eval()
                def _enc_xa(items):
                    res = []
                    for st_i in range(0, len(items), 64):
                        st, sp = model.encode_spectrum_tokens(*n5._collate_items(items[st_i:st_i+64], device, max_p=128))
                        st_c, sp_c = st.cpu(), sp.cpu()
                        for j in range(st_c.shape[0]): res.append((st_c[j], sp_c[j]))
                    return res
                per_s = _enc_xa(s_items); per_m = _enc_xa(m_items) if m_items else []
                def _eval_xa(sp_list, cq):
                    S = len(sp_list); max_L = max(t[0].shape[0] for t in sp_list)
                    st_b = torch.zeros((S, max_L, model.d), device=device); sp_b = torch.ones((S, max_L), dtype=torch.bool, device=device)
                    for j, (st_i, sp_i) in enumerate(sp_list):
                        L = st_i.shape[0]; st_b[j, :L] = st_i.to(device); sp_b[j, :L] = sp_i.to(device)
                    return model.cross_score(st_b, sp_b, cq.unsqueeze(0).expand(S, -1, -1, -1)).mean(0).float().cpu().numpy()
                out = {}
                for i, mid in enumerate(active_mids):
                    cfp, valid = fp_by_mol[mid]; K = len(cfp)
                    a, b = s_spans[i]; ma, mb = m_spans[i]
                    if (b <= a and mb <= ma) or K == 0: continue
                    cq = model.encode_candidates_tokens(torch.as_tensor(cfp, device=device, dtype=torch.float32))
                    s_sc = _eval_xa([per_s[k] for k in range(a, min(b, a+6))], cq) if b > a else np.zeros(K, np.float32)
                    if mb > ma:
                        m_sc = _eval_xa([per_m[k] for k in range(ma, mb)], cq)
                        sm_sc = 0.5 * (s_sc + m_sc) if b > a else m_sc
                    else:
                        sm_sc = s_sc
                    out[mid] = (n5._zscore(sm_sc, valid), valid)
                del model, ck
            raw_arrs["cosmo_xa3"] = out
            audit["timings"]["cosmo_xa3"] = round(time.time() - tm, 2)
        except Exception as exc:
            audit["models_failed"]["cosmo_xa3"] = repr(exc)[:180]
        finally:
            _clear_gpu()

    # Model 4: IsoSet-CrossAttn v2
    p_iso = models_dir / "isoset_crossattn_v2.pt"
    if not p_iso.is_file():
        p_iso = models_dir / "isoset_crossattn_v1.pt"
    if p_iso.is_file() and _time_left() > 15.0:
        tm = time.time()
        try:
            with torch.inference_mode():
                ck = torch.load(str(p_iso), map_location="cpu", weights_only=False)
                cfg = dict(ck["cfg"]); cfg["n_adduct"] = n_adduct
                model = n4.IsoSetCrossAttn(**cfg).to(device); model.load_state_dict(ck["state_dict"]); model.eval()
                spec_toks, spec_pads = [], []
                for i in range(0, len(s_items), 64):
                    st, sp, _ = model.encode_spectrum_tokens(*n5._collate_items(s_items[i:i+64], device))
                    spec_toks.append(st.cpu()); spec_pads.append(sp.cpu())
                per_spec = [(st[j], sp[j]) for st, sp in zip(spec_toks, spec_pads) for j in range(st.shape[0])]
                out = {}
                for i, mid in enumerate(active_mids):
                    cfp, valid = fp_by_mol[mid]; el_f = el_by_mol[mid]; K = len(cfp)
                    a, b = s_spans[i]
                    if b <= a or K == 0: continue
                    sp_idx = list(range(a, min(b, a+6))); S = len(sp_idx)
                    max_L = max(per_spec[k][0].shape[0] for k in sp_idx)
                    st_b = torch.zeros((S, max_L, model.d), device=device); sp_b = torch.ones((S, max_L), dtype=torch.bool, device=device)
                    for j, k in enumerate(sp_idx):
                        L = per_spec[k][0].shape[0]; st_b[j, :L] = per_spec[k][0].to(device); sp_b[j, :L] = per_spec[k][1].to(device)
                    fp_t = torch.as_tensor(cfp, device=device, dtype=torch.float32)
                    el_t = torch.as_tensor(el_f, device=device, dtype=torch.float32).unsqueeze(0)
                    cand_pad = torch.as_tensor(~valid, device=device, dtype=torch.bool).unsqueeze(0)
                    h_abs, h_rel = model.project_unique_fps(fp_t)
                    cq, eh = model.build_candidate_queries(h_abs.unsqueeze(0), h_rel.unsqueeze(0), el_t, cand_pad)
                    sc_set, sc_ind = model.score_list(st_b, sp_b, cq.expand(S, -1, -1, -1), eh.expand(S, -1, -1), cand_pad.expand(S, -1))
                    out[mid] = (n5._zscore((0.75 * sc_set + 0.25 * sc_ind).mean(0).cpu().numpy(), valid), valid)
                del model, ck
            raw_arrs["cosmo_iso2"] = out
            audit["timings"]["cosmo_iso2"] = round(time.time() - tm, 2)
        except Exception as exc:
            audit["models_failed"]["cosmo_iso2"] = repr(exc)[:180]
        finally:
            _clear_gpu()

    # Models 5 & 6: ZERO-FP MolGraph-2D v2 + AtomPeak-Bridge v1 (shared 2D Graphormer backbone!)
    p_mg = models_dir / "molgraph_2d_v2.pt"
    if not p_mg.is_file():
        p_mg = models_dir / "molgraph_2d_v1.pt"
    p_apb = models_dir / "atompeak_bridge_v1.pt"
    if p_mg.is_file() and _time_left() > 20.0:
        tm = time.time()
        model_mg = None
        try:
            with torch.inference_mode():
                ck = torch.load(str(p_mg), map_location="cpu", weights_only=False)
                cfg = dict(ck["cfg"]); cfg["n_adduct"] = n_adduct
                model_mg = n7.MolGraph2DInfer(**cfg).to(device)
                sd = {k: v for k, v in ck["state_dict"].items() if not k.startswith(("fp_head.", "gdesc_head.", "log_fp_scale"))}
                model_mg.load_state_dict(sd, strict=True); model_mg.eval()
                def _run_mg(items):
                    if not items: return np.zeros((0, model_mg.emb_dim), np.float32)
                    embs = []
                    for i in range(0, len(items), 128):
                        embs.append(model_mg.encode_spectra(*n5._collate_items(items[i:i+128], device)).float().cpu().numpy())
                    return np.concatenate(embs, 0)
                se = _run_mg(s_items); me = _run_mg(m_items)
                U = len(uniq_smis); all_gemb = np.zeros((U, model_mg.emb_dim), np.float32)
                for i in range(0, U, 384):
                    all_gemb[i:i+384] = model_mg.encode_graphs(
                        torch.as_tensor(u_atoms[i:i+384], device=device),
                        torch.as_tensor(u_pair[i:i+384], device=device),
                        torch.as_tensor(u_gdesc[i:i+384], device=device), chunk_size=384,
                    ).float().cpu().numpy()
                out_mg = {}
                for i, mid in enumerate(active_mids):
                    uidx = uidx_by_mol[mid]; _, valid = fp_by_mol[mid]; gvalid = valid & u_gvalid[uidx]
                    a, b = s_spans[i]; ma, mb = m_spans[i]; pe = []
                    if b > a: pe.append(se[a:b].mean(0))
                    if mb > ma: pe.append(me[ma:mb].mean(0))
                    if not pe or len(uidx) == 0: continue
                    em_v = np.mean(pe, 0); mol_emb = em_v / max(float(np.linalg.norm(em_v)), 1e-8)
                    out_mg[mid] = (n5._zscore(all_gemb[uidx] @ mol_emb, gvalid), gvalid)
                raw_arrs["cosmo_mg2"] = out_mg
                audit["timings"]["cosmo_mg2"] = round(time.time() - tm, 2)

                if p_apb.is_file() and _time_left() > 20.0:
                    t_ap = time.time()
                    try:
                        ck_br = torch.load(str(p_apb), map_location="cpu", weights_only=False)
                        bridge = n17.AtomPeakBridgeInfer(**ck_br["cfg"]).to(device)
                        bridge.load_state_dict(ck_br["state_dict"], strict=True); bridge.eval()
                        def _enc_apb(items):
                            res = []
                            for start in range(0, len(items), 64):
                                args = n17._apb_collate_items(items[start:start+64], device, max_p=96)
                                mz_t, it_t, pad_t = args[0], args[1], args[2]
                                xs, sp = n17._extract_mg2_spec_tokens_infer(model_mg, *args)
                                st = bridge.refine_spectra(xs, sp, mz_t)
                                sit = torch.cat([torch.ones(mz_t.shape[0], 1, device=device, dtype=mz_t.dtype) * 0.25, it_t.masked_fill(pad_t, 0.0)], dim=1)
                                for j in range(st.shape[0]): res.append((st[j].cpu(), sp[j].cpu(), sit[j].cpu()))
                            return res
                        per_s = _enc_apb(s_items); per_m = _enc_apb(m_items) if m_items else []
                        def _eval_apb(sp_list, at, ap, g_t, cpad_1):
                            S = len(sp_list); max_l = max(t[0].shape[0] for t in sp_list)
                            st_b = torch.zeros((S, max_l, bridge.d), device=device); sp_b = torch.ones((S, max_l), dtype=torch.bool, device=device); sit_b = torch.zeros((S, max_l), device=device)
                            for j, (st_i, sp_i, sit_i) in enumerate(sp_list):
                                L = st_i.shape[0]; st_b[j, :L] = st_i.to(device); sp_b[j, :L] = sp_i.to(device); sit_b[j, :L] = sit_i.to(device)
                            K = at.shape[0]
                            c_idx = torch.arange(K, device=device, dtype=torch.long).unsqueeze(0).expand(S, -1)
                            sc_set, sc_ind = bridge.score_candidates(st_b, sp_b, sit_b, at, ap, g_t, c_idx, cand_pad=cpad_1.expand(S, -1))
                            return (0.75 * sc_set + 0.25 * sc_ind).mean(0).float().cpu().numpy()
                        out_apb = {}
                        for i, mid in enumerate(active_mids):
                            uidx = uidx_by_mol[mid]; _, valid = fp_by_mol[mid]; gvalid = valid & u_gvalid[uidx]; K = len(uidx)
                            a, b = s_spans[i]; ma, mb = m_spans[i]
                            if (b <= a and mb <= ma) or K == 0: continue
                            a_t = torch.as_tensor(u_atoms[uidx], device=device); p_t = torch.as_tensor(u_pair[uidx], device=device); g_t = torch.as_tensor(u_gdesc[uidx], device=device)
                            xa, ap, n_max = n17._extract_mg2_atom_tokens_infer(model_mg, a_t, p_t, g_t, chunk_size=64)
                            at = bridge.refine_atoms_chunked(xa, ap, a_t[:, :n_max, :], p_t[:, :n_max, :n_max], chunk_size=64)
                            cpad_1 = torch.as_tensor(~gvalid, device=device, dtype=torch.bool).unsqueeze(0)
                            s_comb = _eval_apb([per_s[k] for k in range(a, min(b, a+6))], at, ap, g_t, cpad_1) if b > a else np.zeros(K, np.float32)
                            if mb > ma:
                                m_comb = _eval_apb([per_m[k] for k in range(ma, mb)], at, ap, g_t, cpad_1)
                                sm_comb = 0.5 * (s_comb + m_comb) if b > a else m_comb
                            else:
                                sm_comb = s_comb
                            out_apb[mid] = (n5._zscore(sm_comb, gvalid), gvalid)
                        del bridge, ck_br
                        raw_arrs["cosmo_apb"] = out_apb
                        audit["timings"]["cosmo_apb"] = round(time.time() - t_ap, 2)
                    except Exception as exc_ap:
                        audit["models_failed"]["cosmo_apb"] = repr(exc_ap)[:180]
                del ck
        except Exception as exc:
            audit["models_failed"]["cosmo_mg2"] = repr(exc)[:180]
        finally:
            if model_mg is not None:
                del model_mg
            _clear_gpu()

    # Models 7 & 8: FragDiff-EMFormer v2 + FragDiff-Bridge v1 (shared Pairwise-Δm/z backbone!)
    p_fd = models_dir / "fragdiff_v2.pt"
    if not p_fd.is_file():
        p_fd = models_dir / "fragdiff_v1.pt"
    p_fdb = models_dir / "fragdiff_bridge_v1.pt"
    if p_fd.is_file() and _time_left() > 20.0:
        tm = time.time()
        model_fd = None
        try:
            with torch.inference_mode():
                ck = torch.load(str(p_fd), map_location="cpu", weights_only=False)
                cfg = dict(ck["cfg"]); cfg["n_adduct"] = n_adduct
                model_fd = n8.FragDiffEMFormerInfer(**cfg).to(device)
                sd = {k: v for k, v in ck["state_dict"].items() if not k.startswith(("gdesc_head.", "log_fp_scale", "log_tan_scale", "log_emb_scale"))}
                model_fd.load_state_dict(sd, strict=True); model_fd.eval()
                want_fdb = p_fdb.is_file() and _time_left() > 25.0
                def _run_fd(items, keep_tokens=False):
                    if not items: return np.zeros((0, model_fd.nbits), np.float32), np.zeros((0, model_fd.emb_dim), np.float32), []
                    zs, embs, toks = [], [], []
                    for i in range(0, len(items), 128):
                        args = n8._collate_items_fd(items[i:i+128], device)
                        if keep_tokens:
                            z, emb, xf, sp = n17._extract_fd2_spec_tokens_infer(model_fd, *args)
                            mz_b, it_b, pad_b = args[0], args[1], args[2]
                            sit_b = torch.cat([torch.ones(mz_b.shape[0], 1, device=device, dtype=mz_b.dtype) * 0.25, it_b.masked_fill(pad_b, 0.0)], dim=1)
                            xf_c, sp_c, mz_c, sit_c = xf.cpu(), sp.cpu(), mz_b.cpu(), sit_b.cpu()
                            for j in range(xf_c.shape[0]): toks.append((xf_c[j], sp_c[j], mz_c[j], sit_c[j]))
                        else:
                            z, emb = model_fd.encode_spectra(*args)
                        zs.append(z.float().cpu().numpy()); embs.append(emb.float().cpu().numpy())
                    return np.concatenate(zs, 0), np.concatenate(embs, 0), toks
                sz, se, s_toks = _run_fd(s_items, keep_tokens=want_fdb)
                mz_f, me_f, _ = _run_fd(m_items, keep_tokens=False)
                U = len(uniq_smis); all_memb = np.zeros((U, model_fd.emb_dim), np.float32)
                for i in range(0, U, 512):
                    all_memb[i:i+512] = model_fd.encode_molecules(
                        torch.as_tensor(u_fp[i:i+512], device=device, dtype=torch.float32),
                        torch.as_tensor(u_gdesc[i:i+512], device=device, dtype=torch.float32),
                    ).float().cpu().numpy()
                out_fd = {}
                for i, mid in enumerate(active_mids):
                    uidx = uidx_by_mol[mid]; cfp, valid = fp_by_mol[mid]
                    a, b = s_spans[i]; ma, mb = m_spans[i]; pz, pe = [], []
                    if b > a: pz.append(sz[a:b].mean(0)); pe.append(se[a:b].mean(0))
                    if mb > ma: pz.append(mz_f[ma:mb].mean(0)); pe.append(me_f[ma:mb].mean(0))
                    if not pz or len(cfp) == 0: continue
                    mol_z = np.mean(pz, 0); em_v = np.mean(pe, 0); mol_emb = em_v / max(float(np.linalg.norm(em_v)), 1e-8)
                    fz = cfp @ mol_z
                    p_prob = 1.0 / (1.0 + np.exp(-np.clip(mol_z, -20.0, 20.0)))
                    inter = cfp @ p_prob
                    tan = inter / (cfp.sum(1) + float(p_prob.sum()) - inter + 1e-4)
                    esim = all_memb[uidx] @ mol_emb
                    out_fd[mid] = (n5._zscore(0.30 * n5._zscore(fz, valid) + 0.20 * n5._zscore(tan, valid) + 0.50 * n5._zscore(esim, valid), valid), valid)
                raw_arrs["cosmo_fd2"] = out_fd
                audit["timings"]["cosmo_fd2"] = round(time.time() - tm, 2)

                if want_fdb and _time_left() > 15.0:
                    t_br = time.time()
                    try:
                        ck_br = torch.load(str(p_fdb), map_location="cpu", weights_only=False)
                        bridge = n17.FragDiffBridgeInfer(**ck_br["cfg"]).to(device)
                        bridge.load_state_dict(ck_br["state_dict"], strict=True); bridge.eval()
                        ref_spec = []
                        for start in range(0, len(s_toks), 64):
                            chunk = s_toks[start:start+64]
                            max_l = max(t[0].shape[0] for t in chunk); B_c = len(chunk)
                            xf_b = torch.zeros((B_c, max_l, ck["cfg"]["d"]), device=device)
                            sp_b = torch.ones((B_c, max_l), dtype=torch.bool, device=device)
                            mz_b = torch.zeros((B_c, max_l - 1), device=device)
                            for j, (xf_i, sp_i, mz_i, _) in enumerate(chunk):
                                L = xf_i.shape[0]; xf_b[j, :L] = xf_i.to(device); sp_b[j, :L] = sp_i.to(device); mz_b[j, :L-1] = mz_i.to(device)
                            st_b = bridge.refine_spectra(xf_b, sp_b, mz_b).cpu()
                            for j, (_, sp_i, _, sit_i) in enumerate(chunk):
                                L = sp_i.shape[0]; ref_spec.append((st_b[j, :L], sp_i, sit_i))
                        all_abs = np.zeros((U, 256), dtype=np.float32); all_diff = np.zeros((U, 192), dtype=np.float32)
                        for i in range(0, U, 512):
                            ua, ud = bridge.preproject_unique_fp(torch.as_tensor(u_fp[i:i+512], device=device, dtype=torch.float32))
                            all_abs[i:i+512] = ua.float().cpu().numpy(); all_diff[i:i+512] = ud.float().cpu().numpy()
                        out_fdb = {}
                        for i, mid in enumerate(active_mids):
                            uidx = uidx_by_mol[mid]; cfp, valid = fp_by_mol[mid]; K = len(cfp)
                            a, b = s_spans[i]
                            if b <= a or K == 0: continue
                            sp_list = [ref_spec[k] for k in range(a, min(b, a+6))]; S = len(sp_list)
                            max_l = max(t[0].shape[0] for t in sp_list)
                            st_b = torch.zeros((S, max_l, bridge.d), device=device); sp_b = torch.ones((S, max_l), dtype=torch.bool, device=device); sit_b = torch.zeros((S, max_l), device=device)
                            for j, (st_i, sp_i, sit_i) in enumerate(sp_list):
                                L = st_i.shape[0]; st_b[j, :L] = st_i.to(device); sp_b[j, :L] = sp_i.to(device); sit_b[j, :L] = sit_i.to(device)
                            ua_t = torch.as_tensor(all_abs[uidx], device=device, dtype=torch.float32)
                            ud_t = torch.as_tensor(all_diff[uidx], device=device, dtype=torch.float32)
                            gd_t = torch.as_tensor(u_gdesc[uidx], device=device, dtype=torch.float32)
                            c_idx = torch.arange(K, device=device, dtype=torch.long).unsqueeze(0).expand(S, -1)
                            sc_set, sc_ind = bridge.score_candidates(st_b, sp_b, sit_b, ua_t, ud_t, gd_t, c_idx)
                            out_fdb[mid] = (n5._zscore((0.75 * sc_set + 0.25 * sc_ind).mean(0).float().cpu().numpy(), valid), valid)
                        del bridge, ck_br
                        raw_arrs["cosmo_fdb"] = out_fdb
                        audit["timings"]["cosmo_fdb"] = round(time.time() - t_br, 2)
                    except Exception as exc_br:
                        audit["models_failed"]["cosmo_fdb"] = repr(exc_br)[:180]
                del ck
        except Exception as exc:
            audit["models_failed"]["cosmo_fd2"] = repr(exc)[:180]
        finally:
            if model_fd is not None:
                del model_fd
            _clear_gpu()

    # Convert to clean {model_name: {mid: {smi: float}}} (omitting invalid/non-finite entries!)
    per_model_scores: Dict[str, Dict[str, Dict[str, float]]] = {}
    for mname, by_mid in raw_arrs.items():
        md: Dict[str, Dict[str, float]] = {}
        for mid, (arr, valid_m) in by_mid.items():
            smis = cands_clean[mid]
            d_m = {}
            for j, s in enumerate(smis):
                if bool(valid_m[j]) and math.isfinite(float(arr[j])):
                    d_m[s] = float(arr[j])
            if len(d_m) >= 2:
                md[mid] = d_m
        per_model_scores[mname] = md

    # Build weighted cosmorin composite for Blind11+Cosmo C2
    cw = dict(COSMO_DEFAULT_WEIGHTS if cosmo_weights is None else cosmo_weights)
    cosmo_ens_scores: Dict[str, Dict[str, float]] = {}
    for mid in active_mids:
        smis = cands_clean[mid]
        acc = np.zeros(len(smis), dtype=np.float64)
        wsum = np.zeros(len(smis), dtype=np.float64)
        for mname, md in per_model_scores.items():
            w = float(cw.get(mname, 0.0))
            if w <= 0.0:
                continue
            zm = zscore_dict_group(smis, md.get(mid))
            if not zm:
                continue
            for j, s in enumerate(smis):
                v = zm.get(s, math.nan)
                if math.isfinite(v):
                    acc[j] += w * v
                    wsum[j] += w
        ok = wsum > 0.0
        if int(ok.sum()) >= 2:
            cosmo_ens_scores[mid] = {smis[j]: float(acc[j] / wsum[j]) for j in range(len(smis)) if ok[j]}

    audit["models_succeeded"] = sorted(per_model_scores.keys())
    audit["n_models_succeeded"] = len(per_model_scores)
    audit["all_eight_ok"] = (len(per_model_scores) == 8)
    audit["n_mols_with_ens"] = len(cosmo_ens_scores)
    audit["wall_s"] = round(time.time() - t0, 2)
    audit["status"] = "ok" if per_model_scores else "all_models_failed"
    return per_model_scores, cosmo_ens_scores, audit


# ==============================================================================
# 2. Mode-Aware 21-Model Hybrid Z-RRF (`0.75*z + 0.25*RRF_k4`) Post-STRAT C1
# ==============================================================================
def select_v10_21model_weights(
    mode: str,
    cfg_fusion: Mapping[str, Any] | None = None,
    cfg_cosmo: Mapping[str, Any] | None = None,
    neutral_mass: float | None = None,
    max_heavy_atoms: int | None = None,
    high_mass_da: float = HIGH_MASS_THRESHOLD_DA,
    has_cosmorin: bool = True,
) -> Dict[str, float]:
    """Build combined 21-model (13 Ace + 8 Cosmorin) mode/mass/HA weight dict."""
    m = mode if mode in ("pos_only", "neg_only", "dual_mode", "na_k") else "pos_only"
    mode_table = (cfg_fusion or {}).get("mode_weights") if isinstance(cfg_fusion, Mapping) else None
    if isinstance(mode_table, Mapping) and m in mode_table and isinstance(mode_table[m], Mapping):
        ace_w = {str(k): float(v) for k, v in mode_table[m].items()}
    else:
        ace_w = dict(V10_ACE13_MODE_WEIGHTS[m])

    is_hm = bool(neutral_mass is not None and math.isfinite(float(neutral_mass)) and float(neutral_mass) > float(high_mass_da))
    ha = int(max_heavy_atoms) if (max_heavy_atoms is not None and max_heavy_atoms > 0) else 0
    if is_hm:
        for k, mult in (
            ("gl_posneg", 1.35), ("orig_gl", 1.25), ("fiora_posneg", 1.25),
            ("s2fp_10226", 1.35), ("ultrams_10226", 1.15), ("dreams_10226", 1.35),
            ("isomercross", 0.40), ("ice_posneg", 0.65), ("orig_ice", 0.65),
        ):
            if k in ace_w:
                ace_w[k] *= mult
    if ha > ICX_HEAVY_ATOM_CAP and "isomercross" in ace_w:
        ace_w["isomercross"] = 0.0
    if ha > ICE_HEAVY_ATOM_CAP:
        if "ice_posneg" in ace_w:
            ace_w["ice_posneg"] = 0.0
        if "orig_ice" in ace_w:
            ace_w["orig_ice"] = 0.0

    ace_tot = sum(max(0.0, v) for v in ace_w.values())
    if ace_tot > 0.0:
        ace_w = {k: max(0.0, v) / ace_tot for k, v in ace_w.items()}

    if not has_cosmorin:
        return ace_w

    alpha_map = (cfg_fusion or {}).get("cosmo_alpha_by_mode") if isinstance(cfg_fusion, Mapping) else None
    alpha_c = float((alpha_map or V10_COSMO_ALPHA_BY_MODE).get(m, V10_COSMO_ALPHA_BY_MODE[m]))
    alpha_c = max(0.0, min(0.50, alpha_c))

    cw_raw = (cfg_cosmo or {}).get("model_weights") if isinstance(cfg_cosmo, Mapping) else None
    cw = {str(k): float(v) for k, v in (cw_raw or COSMO_DEFAULT_WEIGHTS).items()}
    cw_tot = sum(max(0.0, v) for v in cw.values())
    if cw_tot <= 0.0 or alpha_c <= 0.0:
        return ace_w
    cw = {k: max(0.0, v) / cw_tot for k, v in cw.items()}

    out = {k: (1.0 - alpha_c) * v for k, v in ace_w.items()}
    for k, v in cw.items():
        out[k] = alpha_c * v
    return out


def rerank_multi_hybrid_zrrf_v10(
    smis: Sequence[str],
    base_scores: Sequence[float],
    formulas: Sequence[str],
    score_dicts: Sequence[Mapping[str, Any]],
    lams: Sequence[float],
    top_n: int = 25,
    min_covered: int = 2,
    rrf_alpha: float = 0.25,
    k_rrf: float = 4.0,
    weighted_rrf: bool = True,
    sig_scale: float = 1.80,
    unit_var_lin: bool = True,
    tie_eps: float = 1e-9,
) -> List[int]:
    """Slot-preserving same-formula Hybrid Z-RRF (`0.75*z + 0.25*RRF_k4`) reranker.

    Exact generalization of `gl_fuse.rerank_multi`:
      - Groups indices `0..min(top_n, n)-1` by exact molecular formula.
      - For each same-formula group with >= 2 members and >= `min_covered` covered by at least 1 scorer:
        * Computes ddof=1 z-score `z_k` per active scorer (uncovered -> 0.0).
        * `lin = sum(w_k * z_k)` (normalized so active `sum(w_k) == 1.0`), optionally unit-variance standardized.
        * `z_rrf = z_ddof1(sum(w_k / (k_rrf + rank_k)))` (weighted or unweighted RRF across active scorers).
        * `sig = z_ddof1((1 - rrf_alpha) * z_lin + rrf_alpha * z_rrf)`.
        * `fused = z_ddof1(base_scores) + sig_scale * sig`.
      - Puts members back into the EXACT same slots (100% slot-preserving across different formulas!).
    """
    n = len(smis)
    order = list(range(n))
    if n < 2 or not score_dicts:
        return order

    m = min(int(top_n), n)
    groups: Dict[str, List[int]] = {}
    for i in range(m):
        groups.setdefault(str(formulas[i]), []).append(i)

    for _, idx in groups.items():
        g_len = len(idx)
        if g_len < 2:
            continue
        z_cols: List[np.ndarray] = []
        ws: List[float] = []
        max_cov = 0
        for sd, lam in zip(score_dicts, lams):
            wf = float(lam)
            if wf <= 0.0 or not isinstance(sd, Mapping):
                continue
            vals = np.array([_fval(sd, smis[i]) for i in idx], dtype=np.float64)
            cov = int(np.isfinite(vals).sum())
            if cov > max_cov:
                max_cov = cov
            if cov >= 2:
                z_cols.append(_z_ddof1_vec(vals))
                ws.append(wf)
        if max_cov < max(2, int(min_covered)) or not z_cols:
            continue

        wsum = sum(ws)
        ws = [w / wsum for w in ws]
        lin = np.zeros(g_len, dtype=np.float64)
        for w, zc in zip(ws, z_cols):
            lin += w * zc
        z_lin = _z_ddof1_vec(lin) if unit_var_lin else lin

        ra = float(rrf_alpha)
        if ra > 0.0 and len(z_cols) >= 2:
            rrf_raw = np.zeros(g_len, dtype=np.float64)
            for w, zc in zip(ws, z_cols):
                o = np.argsort(-zc, kind="stable")
                rk = np.empty(g_len, dtype=np.float64)
                rk[o] = np.arange(g_len, dtype=np.float64)
                rrf_raw += (w if weighted_rrf else 1.0) / (float(k_rrf) + rk)
            z_rrf = _z_ddof1_vec(rrf_raw)
            comb = (1.0 - ra) * z_lin + ra * z_rrf
            sig = _z_ddof1_vec(comb) if unit_var_lin else comb
        else:
            sig = z_lin

        z_prior = _z_ddof1_vec(np.array([float(base_scores[i]) for i in idx], dtype=np.float64))
        fused = z_prior + float(sig_scale) * sig
        if len(z_cols) >= 2 and tie_eps > 0.0:
            keys = [round(float(x) / tie_eps) for x in fused]
        else:
            keys = [float(x) for x in fused]
        new_idx = [idx[k] for k in sorted(range(g_len), key=lambda k: (-keys[k], k))]
        for slot, src in zip(idx, new_idx):
            order[slot] = src
    return order


# ==============================================================================
# 3. `Blind11+Cosmo` C2 (`na_k`-aware, `w_cosmo=0.15`, `cap_covered=0`)
# ==============================================================================
def evaluate_blind_ensemble_override_v10(
    sf_smis: Sequence[str],
    score_dicts: Mapping[str, Mapping[str, Any] | None],
    mode_group: str = "neg_only",
    lib_cos: float | None = None,
    lib_guard: float | None = 0.825,
    temp: float = 0.50,
    tau_p: float = 0.35,
    tau_fwd: float = 0.50,
    min_agree: int = 3,
    cosmo_blind_weight: float = 0.15,
    p_weights: Mapping[str, float] | None = None,
    p_weights_nak: Mapping[str, float] | None = None,
    canon_keys: Mapping[str, str | None] | None = None,
    rank1_is_library_hit: bool = False,
) -> Tuple[Optional[Dict[str, Any]], str]:
    """`Blind11+Cosmo` posterior override on blind/uncovered molecules.

    Verified OOF on ALL_BLIND (169):
      - vs V10_cv:    100.0% WR (9W/0L/1N), +0.03399 MRR (+0.00177 over v9-pure!)
      - vs V10_final:  90.9% WR (10W/1L/1N), +0.03498 MRR (+0.00868 over v9-pure, 50% fewer losses!)
      - vs ENP_BLIND: 100.0% WR (3W/0L vs V10_cv, 4W/0L vs V10_final)!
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
        pw_raw = dict(V10_BLIND_P_WEIGHTS_NAK if p_weights_nak is None else p_weights_nak)
    else:
        pw_raw = dict(V10_BLIND_P_WEIGHTS_DEFAULT if p_weights is None else p_weights)

    wc = max(0.0, min(0.35, float(cosmo_blind_weight)))
    has_cos = bool(score_dicts.get("cosmo_ens"))
    if wc > 0.0 and has_cos:
        pw_raw = {k: v * (1.0 - wc) for k, v in pw_raw.items()}
        pw_raw["cosmo_ens"] = wc

    agree_models = ("gl_posneg", "fiora_posneg", "s2fp_10226", "ultrams_10226", "dreams_10226")
    fwd_models = ("gl_posneg", "fiora_posneg")
    needed = set(pw_raw.keys()) | set(agree_models) | set(fwd_models)

    Z_sf: Dict[str, Dict[str, float]] = {}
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

    chal_indices: List[int] = []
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

    n_agree = n_avail = 0
    dzs: Dict[str, float] = {}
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
            "lead": lead, "chal": chal,
            "p_chal": round(p_chal, 6), "p_lead": round(p_lead, 6),
            "p_gap": round(p_gap, 6), "fwd_gap": round(fwd_gap, 6),
            "n_agree": int(n_agree), "n_avail": int(n_avail),
            "mode_group": mode_group, "used_cosmo": bool("cosmo_ens" in Z_sf and wc > 0.0),
            "dz": dzs,
        },
        "eligible",
    )


# ==============================================================================
# 4. Fixed Tail-Only Upgrade D3 (`MSNovelist-10226 v2`, `lock_k=15`, `max_db<=0.35`)
# ==============================================================================
def compute_db_max_forward(
    db_list: Sequence[str],
    gl_scores: Mapping[str, Any] | None,
    fi_scores: Mapping[str, Any] | None,
) -> Tuple[float, float, float, int]:
    gls, fis, fwds = [], [], []
    for s in list(db_list)[:25]:
        g = _fval(gl_scores, s)
        f = _fval(fi_scores, s)
        if math.isfinite(g): gls.append(g)
        if math.isfinite(f): fis.append(f)
        if math.isfinite(g) and math.isfinite(f): fwds.append(0.5 * (g + f))
    return (max(gls) if gls else math.nan, max(fis) if fis else math.nan, max(fwds) if fwds else math.nan, len(fwds))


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
) -> Tuple[List[str], Dict[str, int]]:
    eb1 = extlib_b1 or set()
    selected: List[Tuple[float, int, str]] = []
    stats = {"n_total": len(ids), "n_lib_skipped": 0, "n_no_logits": 0, "n_db_explained_skipped": 0, "n_triggered": 0}
    for m in ids:
        ms = str(m)
        if ms in eb1 or (is_rerun and float(lib_map.get(ms, 0.0)) >= float(lib_skip_thr)):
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
    selected.sort(key=lambda t: (t[0], t[1], t[2]))
    mids_out = [t[2] for t in selected]
    stats["n_triggered"] = len(mids_out)
    return mids_out, stats


def apply_fixed_d3_two_tier_v10(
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
) -> Tuple[List[str], Dict[str, Any]]:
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
    promoted_smi: Optional[str] = None
    if (
        tier_b_enabled and float(lib_max) < float(tb.get("tier_b_lib_guard", 0.75))
        and n_both > 0 and math.isfinite(max_db_gl) and math.isfinite(max_db_fi)
        and math.isfinite(max_db_fwd) and math.isfinite(max_db_fp)
        and max_db_gl <= float(tb.get("max_db_gl_max", 0.35))
        and max_db_fi <= float(tb.get("max_db_fi_max", 0.35))
    ):
        for e in scored_nov:
            s = str(e["smiles"])
            if s not in nov_smis or (bool(tb.get("require_exact_formula", True)) and not bool(e.get("exact_formula", False))):
                continue
            dn_gl, dn_fi, dn_fp = _fval(gl_scores, s), _fval(fi_scores, s), z_fp.get(s, math.nan)
            if not (math.isfinite(dn_gl) and math.isfinite(dn_fi) and math.isfinite(dn_fp)):
                continue
            if (
                dn_gl >= float(tb.get("dn_glacier_min", 0.45))
                and dn_fi >= float(tb.get("dn_fiora_min", 0.45))
                and (0.5 * (dn_gl + dn_fi) - max_db_fwd) >= float(tb.get("delta_fwd_min", 0.25))
                and (dn_fp - max_db_fp) >= float(tb.get("delta_fp_min", 1.50))
            ):
                promoted_smi = s
                break

    lk = max(1, int(tier_a_lock_k))
    if promoted_smi is not None:
        rest_nov = [s for s in nov_smis if s != promoted_smi]
        new_L = list(dict.fromkeys([promoted_smi] + L[:lk] + rest_nov + L[lk:]))[:25]
        return new_L, {"tier_a_injected": sum(1 for s in new_L if s in set(nov_smis)), "tier_b_promoted": True, "promoted_smi": promoted_smi, "lock_k": lk}
    if not tier_a_enabled:
        return L, {"tier_a_injected": 0, "tier_b_promoted": False, "lock_k": len(L)}
    new_L = list(dict.fromkeys(L[:lk] + nov_smis + L[lk:]))[:25]
    assert new_L[: min(lk, len(L))] == L[: min(lk, len(L))], "Fixed D3 Tier A lock_k invariant violated!"
    return new_L, {
        "tier_a_injected": sum(1 for s in new_L if s in set(nov_smis)),
        "tier_b_promoted": False,
        "max_db_gl": round(max_db_gl, 4) if math.isfinite(max_db_gl) else None,
        "max_db_fi": round(max_db_fi, 4) if math.isfinite(max_db_fi) else None,
        "lock_k": lk,
    }
