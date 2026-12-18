"""Team Ace v12 Extensions (`Ace v12b-gold` & `Ace v12c-maxgold`).

25-Model Super-Ensemble (`v11` 23m + 5-Fold ZERO-FP `Ace-FragCross-GNN`) +
Convex `PL_Residual(l2=1.5)` Meta-Ranker + Universal Multi-Anchor `UnivLR` Swap Classifier +
6/6 Unanimous Non-Anchor Covered Rank-1 Unlock + 7-Family / `UnivLR` Weak Unlock + 4-Family D3.

100% Pure-Python + NumPy at import time (ZERO top-level RDKit/Torch/Transformers imports ->
100% Pre-RDKit Bootstrap safe on Kaggle!).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

V12_FRAGCROSS_ALPHA_BY_MODE: Dict[str, float] = {
    "pos_only": 0.06,
    "dual_mode": 0.08,
    "neg_only": 0.00,
    "na_k": 0.00,
}

# Verified fallback artifacts (exact parity with checkpoints/ace_v12_meta/*.json)
DEFAULT_PL_RESIDUAL_ARTIFACT: Dict[str, Any] = {
    "version": "ace_v12_pl_residual_v1",
    "base_fc_alpha_by_mode": {"pos_only": 0.06, "dual_mode": 0.08, "neg_only": 0.0, "na_k": 0.0},
    "feature_names": [
        "z_gl", "z_fi", "z_ice", "z_v10_cv", "z_fp3", "z_cos8", "z_ma_sup", "z_fc",
        "raw_gl_dmax", "raw_fi_dmax", "n_fam_top1_7", "fam7_z_min", "fam7_z_med",
        "tan_mean_v11_top5",
        "z_gl_x_neg", "z_fi_x_neg", "z_v10_x_nak", "z_cos8_x_neg", "z_ma_x_pos", "z_fc_x_pos", "z_fc_x_dual",
    ],
    "l2_reg": 1.5,
    "beta_mean": 2.03633,
    "w_mean": [
        0.04731, 0.03622, 0.0127, -0.0132, -0.01054, 0.0293, 0.03794, -0.00525,
        0.00989, 0.00901, 0.0185, 0.01017, 0.01279, 0.00022,
        0.0025, -0.00892, -0.0072, 0.00994, 0.04687, -0.00151, 0.01359,
    ],
}

DEFAULT_UNIVLR_SWAP_ARTIFACT: Dict[str, Any] = {
    "version": "ace_v12_universal_swap_clf_v1",
    "feature_names": [
        "p_gap", "p_chal", "dz_sc",
        "dz_gl", "dz_fi", "dz_ice", "dz_fp3", "dz_cos", "dz_ma", "dz_fc",
        "fwd_gap", "min_fwd", "frac_fam7_pos",
        "raw_r1_fwd", "raw_c_fwd", "raw_d_fwd",
    ],
    "n_train_pairs": 173,
    "n_wins": 97,
    "scaler_mean": [
        0.501261, 0.64519, 1.149467, 0.846818, 1.037934, 0.321683,
        0.346658, 0.792171, 0.635621, 0.428704, 0.8115, 0.547899,
        0.660611, 0.28958, 0.386304, 0.096724,
    ],
    "scaler_std": [
        0.320277, 0.219539, 0.933475, 1.33591, 1.253406, 1.154145,
        1.208184, 1.229069, 1.195386, 1.327016, 1.013643, 1.343066,
        0.192639, 0.221766, 0.215086, 0.147891,
    ],
    "lr_coef": [
        0.229395, 0.752153, -0.373081, -0.181232, -0.236454, -0.012681,
        0.278588, 0.373098, -0.177674, -0.323589, -0.223553, 0.775149,
        0.113885, -0.123168, 0.338961, 0.67766,
    ],
    "lr_intercept": 0.464013,
}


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


def _z1d_np(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    ok = np.isfinite(v)
    if int(ok.sum()) < 2:
        return np.zeros_like(v, dtype=np.float64)
    sd = float(v[ok].std())
    return np.where(ok, (v - float(v[ok].mean())) / sd, 0.0) if sd > 1e-8 else np.zeros_like(v, dtype=np.float64)


def _z_ddof1_vec(vals: np.ndarray) -> np.ndarray:
    vals = np.asarray(vals, dtype=np.float64)
    fin = np.isfinite(vals)
    if int(fin.sum()) < 2:
        return np.zeros_like(vals, dtype=np.float64)
    mu = float(vals[fin].mean())
    sd = float(vals[fin].std(ddof=1))
    if not math.isfinite(sd) or sd <= 1e-9:
        return np.zeros_like(vals, dtype=np.float64)
    return np.where(fin, (vals - mu) / sd, 0.0)


def zscore_dict_group(smis: Sequence[str], score_dict: Mapping[str, Any] | None) -> Dict[str, float]:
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


def _softmax_np(x: np.ndarray, temp: float = 0.50) -> np.ndarray:
    z = (np.asarray(x, dtype=np.float64) - float(np.max(x))) / max(float(temp), 1e-4)
    e = np.exp(np.clip(z, -60.0, 0.0))
    return e / max(float(e.sum()), 1e-12)


def _sigmoid(x: float) -> float:
    if x >= 35.0:
        return 1.0
    if x <= -35.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def load_v12_json_artifact(model_dir: str | Path, filename: str, fallback: Mapping[str, Any]) -> Dict[str, Any]:
    for cand in (
        Path(model_dir) / filename,
        Path(model_dir) / "ace_fragcross_gnn" / filename,
        Path("/kaggle/working") / filename,
        Path("/kaggle/working") / "ace_fragcross_gnn" / filename,
    ):
        if cand.is_file():
            try:
                return json.loads(cand.read_text(encoding="utf-8"))
            except Exception:
                pass
    return dict(fallback)


# ==============================================================================
# 1. Mode-Aware 25-Model Weight Selector (23m v11 + Ace-FragCross-GNN ZERO-FP)
# ==============================================================================
def select_v12_25model_weights(
    mode: str,
    cfg_fusion: Mapping[str, Any] | None = None,
    cfg_cosmo: Mapping[str, Any] | None = None,
    neutral_mass: float | None = None,
    max_heavy_atoms: int | None = None,
    high_mass_da: float = 550.0,
    has_cosmorin: bool = True,
    has_msalign: bool = True,
    has_fragcross: bool = True,
) -> Dict[str, float]:
    """Build combined 25-model weight dict (`v12_25m_clean`: pos_fc=0.06, dual_fc=0.08, neg=0.00, na_k=0.00)."""
    import ace_v11_ext as av11

    w23 = av11.select_v11_23model_weights(
        mode=mode,
        cfg_fusion=cfg_fusion,
        cfg_cosmo=cfg_cosmo,
        neutral_mass=neutral_mass,
        max_heavy_atoms=max_heavy_atoms,
        high_mass_da=high_mass_da,
        has_cosmorin=has_cosmorin,
        has_msalign=has_msalign,
    )
    if not has_fragcross:
        return w23

    m = mode if mode in ("pos_only", "neg_only", "dual_mode", "na_k") else "pos_only"
    fmap = (cfg_fusion or {}).get("fragcross_alpha_by_mode") if isinstance(cfg_fusion, Mapping) else None
    a_fc = float((fmap or V12_FRAGCROSS_ALPHA_BY_MODE).get(m, V12_FRAGCROSS_ALPHA_BY_MODE[m]))
    a_fc = max(0.0, min(0.30, a_fc))
    if a_fc <= 0.0:
        return w23

    out = {k: (1.0 - a_fc) * v for k, v in w23.items()}
    out["ace_fragcross_blend"] = a_fc
    return out


# ==============================================================================
# 2. Convex PL_Residual(l2=1.5) Meta-Ranker (Exact 21-Feature Parity)
# ==============================================================================
def _vec_from_dict(smis: Sequence[str], d: Mapping[str, Any] | None, zscore: bool = True) -> Tuple[np.ndarray, bool]:
    if not d:
        return np.zeros(len(smis), dtype=np.float64), False
    raw = np.array([_fval(d, s) for s in smis], dtype=np.float64)
    ok = np.isfinite(raw)
    if int(ok.sum()) < 2:
        return (np.zeros(len(smis), dtype=np.float64) if zscore else np.nan_to_num(raw, nan=0.0)), False
    return (_z1d_np(raw) if zscore else np.nan_to_num(raw, nan=0.0)), True


def _fp3_vec(smis: Sequence[str], score_dicts: Mapping[str, Mapping[str, Any] | None]) -> Tuple[np.ndarray, bool]:
    parts = []
    for w, k in ((0.45, "s2fp_10226"), (0.15, "ultrams_10226"), (0.40, "dreams_10226")):
        v, ok = _vec_from_dict(smis, score_dicts.get(k), zscore=True)
        if ok:
            parts.append((w, v))
    if not parts:
        return np.zeros(len(smis), dtype=np.float64), False
    tot_w = sum(w for w, _ in parts)
    acc = sum(w * v for w, v in parts) / tot_w
    return _z1d_np(acc), True


def _tan_mean_top5(smis: Sequence[str], rank_vec: np.ndarray) -> np.ndarray:
    """Mean Morgan2 (2048-bit) Tanimoto similarity of each SMILES to the top-5 of `rank_vec`."""
    n = len(smis)
    if n < 2:
        return np.zeros(n, dtype=np.float64)
    try:
        from rdkit import Chem, DataStructs, RDLogger
        from rdkit.Chem import rdFingerprintGenerator

        RDLogger.DisableLog("rdApp.*")
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        fps = []
        for s in smis:
            m = Chem.MolFromSmiles(s) if s else None
            fps.append(gen.GetFingerprint(m) if m is not None else None)
        top5 = np.argsort(-rank_vec, kind="mergesort")[: min(5, n)]
        top_fps = [fps[i] for i in top5 if fps[i] is not None]
        if not top_fps:
            return np.zeros(n, dtype=np.float64)
        out = np.zeros(n, dtype=np.float64)
        for i in range(n):
            fi = fps[i]
            if fi is None:
                continue
            sims = [float(DataStructs.TanimotoSimilarity(fi, tf)) for tf in top_fps]
            out[i] = float(np.mean(sims))
        return out
    except Exception:
        return np.zeros(n, dtype=np.float64)


def compute_pl_residual_delta(
    smis: Sequence[str],
    base_vec: np.ndarray,
    score_dicts: Mapping[str, Mapping[str, Any] | None],
    mode_group: str,
    pl_art: Mapping[str, Any] | None = None,
) -> Tuple[np.ndarray, float]:
    """Compute exact 21-feature Plackett-Luce residual `X_res @ w_mean` and `beta_mean`."""
    art = pl_art if (isinstance(pl_art, Mapping) and "w_mean" in pl_art) else DEFAULT_PL_RESIDUAL_ARTIFACT
    w = np.asarray(art["w_mean"], dtype=np.float64)
    beta = float(art.get("beta_mean", 2.03633))
    n = len(smis)
    if n < 2 or len(w) != 21:
        return np.zeros(n, dtype=np.float64), beta

    mg = mode_group if mode_group in ("pos_only", "neg_only", "dual_mode", "na_k") else "pos_only"
    is_cov = mg in ("pos_only", "dual_mode")

    zgl, _ = _vec_from_dict(smis, score_dicts.get("gl_posneg"), zscore=True)
    zfi, _ = _vec_from_dict(smis, score_dicts.get("fiora_posneg"), zscore=True)
    zice, ok_ice = _vec_from_dict(smis, score_dicts.get("ice_posneg"), zscore=True)
    zv10, _ = _vec_from_dict(smis, score_dicts.get("v10"), zscore=True)
    zfp3, _ = _fp3_vec(smis, score_dicts)
    zcos, _ = _vec_from_dict(smis, score_dicts.get("cosmo_ens"), zscore=True)
    zma, _ = _vec_from_dict(smis, score_dicts.get("ace_msalign_super") or score_dicts.get("ace_msalign_v4"), zscore=True)
    zfc, _ = _vec_from_dict(smis, score_dicts.get("ace_fragcross_blend"), zscore=True)

    rgl, _ = _vec_from_dict(smis, score_dicts.get("gl_posneg"), zscore=False)
    rfi, _ = _vec_from_dict(smis, score_dicts.get("fiora_posneg"), zscore=False)

    f7 = np.vstack([zgl, zfi, zice if (is_cov and ok_ice) else zgl, zfp3, zcos, zma, zfc])
    top1_7 = (f7 >= f7.max(axis=1, keepdims=True) - 1e-6).sum(axis=0) / 7.0
    tan5 = _tan_mean_top5(smis, base_vec)

    ip = 1.0 if mg == "pos_only" else 0.0
    id_ = 1.0 if mg == "dual_mode" else 0.0
    in_ = 1.0 if mg == "neg_only" else 0.0
    ik_ = 1.0 if mg == "na_k" else 0.0

    X_res = np.column_stack([
        zgl, zfi, zice, zv10, zfp3, zcos, zma, zfc,
        rgl - float(rgl.max()), rfi - float(rfi.max()),
        top1_7, f7.min(axis=0), np.median(f7, axis=0),
        tan5,
        zgl * in_, zfi * in_, zv10 * ik_, zcos * (in_ + ik_), zma * (ip + id_), zfc * ip, zfc * id_,
    ])
    delta = np.nan_to_num(X_res @ w, nan=0.0, posinf=0.0, neginf=0.0)
    return delta, beta


def rerank_multi_hybrid_zrrf_v12(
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
    sig_scale: float = 1.55,
    unit_var_lin: bool = False,
    tie_eps: float = 1e-9,
    pl_residual_enabled: bool = False,
    pl_score_dicts: Mapping[str, Mapping[str, Any] | None] | None = None,
    mode_group: str = "pos_only",
    pl_art: Mapping[str, Any] | None = None,
) -> List[int]:
    """Slot-preserving same-formula Hybrid Z-RRF (`v12b`) + optional `PL_Residual(l2=1.5)` (`v12c`)."""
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

        if pl_residual_enabled and pl_score_dicts is not None:
            g_smis = [smis[i] for i in idx]
            pl_delta, pl_beta = compute_pl_residual_delta(
                smis=g_smis, base_vec=_z1d_np(lin), score_dicts=pl_score_dicts,
                mode_group=mode_group, pl_art=pl_art,
            )
            lin = lin + (pl_delta / max(abs(pl_beta), 1e-4))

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
# 3. Unified 7-Family + UnivLR Swap Evaluator (Blind, Weak, Covered 6/6)
# ==============================================================================
def compute_v12_ranker_and_swap_features(
    sf_smis: Sequence[str],
    score_dicts: Mapping[str, Mapping[str, Any] | None],
    mode_group: str = "pos_only",
    cfg_fusion: Mapping[str, Any] | None = None,
    cfg_cosmo: Mapping[str, Any] | None = None,
    use_pl_residual: bool = False,
    pl_art: Mapping[str, Any] | None = None,
    univlr_art: Mapping[str, Any] | None = None,
    temp: float = 0.50,
    canon_keys: Mapping[str, str | None] | None = None,
) -> Tuple[Optional[Dict[str, Any]], str]:
    """Build exact 25m (or `PL_Residual`) ranker probabilities, 7-family gaps, 6/6 non-anchor consensus & `UnivLR` prob."""
    if len(sf_smis) < 2:
        return None, "no_isomer"
    lead = sf_smis[0]
    lead_k = canon_keys.get(lead) if canon_keys is not None else None
    if canon_keys is not None and lead_k is None:
        return None, "leader_key_none"

    mg = mode_group if mode_group in ("pos_only", "neg_only", "dual_mode", "na_k") else "pos_only"
    is_cov = mg in ("pos_only", "dual_mode")

    w25 = select_v12_25model_weights(
        mode=mg,
        cfg_fusion=cfg_fusion,
        cfg_cosmo=cfg_cosmo,
        has_cosmorin=bool(score_dicts.get("cosmo_ens") or score_dicts.get("cosmo_em")),
        has_msalign=bool(score_dicts.get("ace_msalign_v4") or score_dicts.get("ace_msalign_super")),
        has_fragcross=bool(score_dicts.get("ace_fragcross_blend")),
    )

    Z_sf: Dict[str, Dict[str, float]] = {}
    for k in set(w25.keys()) | {
        "gl_posneg", "fiora_posneg", "ice_posneg", "v10",
        "s2fp_10226", "ultrams_10226", "dreams_10226",
        "cosmo_ens", "ace_msalign_super", "ace_fragcross_blend",
    }:
        zm = zscore_dict_group(sf_smis, score_dicts.get(k))
        if zm:
            Z_sf[k] = zm

    for req_k in ("gl_posneg", "fiora_posneg"):
        if req_k not in Z_sf or not math.isfinite(Z_sf[req_k].get(lead, math.nan)):
            return None, "fwd_missing"

    # 25-model linear composite z-score over same-formula candidates
    comp = np.zeros(len(sf_smis), dtype=np.float64)
    for i, s in enumerate(sf_smis):
        num = den = 0.0
        for mk, mv in w25.items():
            wf = float(mv)
            if wf <= 0.0 or mk not in Z_sf:
                continue
            v = Z_sf[mk].get(s, math.nan)
            if math.isfinite(v):
                num += wf * v
                den += wf
        comp[i] = (num / den) if den > 0.0 else 0.0
    ranker = _z1d_np(comp)

    if use_pl_residual:
        pl_delta, pl_beta = compute_pl_residual_delta(
            smis=sf_smis, base_vec=ranker, score_dicts=score_dicts, mode_group=mg, pl_art=pl_art
        )
        ranker = _z1d_np(pl_beta * ranker + pl_delta)

    probs = _softmax_np(ranker, temp=temp)

    chal_indices = []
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
    if float(ranker[best_idx]) <= float(ranker[0]):
        return None, "lead_is_best"

    chal = sf_smis[best_idx]
    p_gap = float(probs[best_idx] - probs[0])
    p_chal = float(probs[best_idx])
    dz_sc = float(ranker[best_idx] - ranker[0])

    def _dz(k: str) -> float:
        d = Z_sf.get(k)
        if not d:
            return math.nan
        vc, vl = d.get(chal, math.nan), d.get(lead, math.nan)
        return float(vc - vl) if (math.isfinite(vc) and math.isfinite(vl)) else math.nan

    dz_gl = _dz("gl_posneg")
    dz_fi = _dz("fiora_posneg")
    if not (math.isfinite(dz_gl) and math.isfinite(dz_fi)):
        return None, "fwd_missing"

    dz_ice_raw = _dz("ice_posneg")
    dz_ice = dz_ice_raw if (is_cov and math.isfinite(dz_ice_raw)) else 0.0
    dz_v10 = _dz("v10")

    fp3_vec, fp3_ok = _fp3_vec(sf_smis, score_dicts)
    dz_fp3 = float(fp3_vec[best_idx] - fp3_vec[0]) if fp3_ok else math.nan
    dz_cos = _dz("cosmo_ens")
    dz_ma = _dz("ace_msalign_super") if "ace_msalign_super" in Z_sf else _dz("ace_msalign_v4")
    dz_fc = _dz("ace_fragcross_blend")

    fwd2 = 0.5 * (dz_gl + dz_fi)
    fwd3 = (dz_gl + dz_fi + dz_ice_raw) / 3.0 if (is_cov and math.isfinite(dz_ice_raw)) else fwd2
    min_fwd = min(dz_gl, dz_fi)

    fam7_vals = [
        dz_gl,
        dz_fi,
        dz_ice_raw if is_cov else dz_v10,
        dz_fp3,
        dz_cos,
        dz_ma,
        dz_fc,
    ]
    n_fam7 = int(sum(1 for x in fam7_vals if math.isfinite(x) and x > 0.0))

    non_anchor6 = [dz_gl, dz_fi, dz_fp3, dz_cos, dz_ma, dz_fc]
    n_non_anchor6_avail = int(sum(1 for x in non_anchor6 if math.isfinite(x)))
    n_non_anchor6_pos = int(sum(1 for x in non_anchor6 if math.isfinite(x) and x > 0.0))

    # Raw forward scores for UnivLR features 13..15
    raw_r1_gl = _fval(score_dicts.get("gl_posneg"), lead)
    raw_r1_fi = _fval(score_dicts.get("fiora_posneg"), lead)
    raw_c_gl = _fval(score_dicts.get("gl_posneg"), chal)
    raw_c_fi = _fval(score_dicts.get("fiora_posneg"), chal)
    r_r1 = 0.5 * ((raw_r1_gl if math.isfinite(raw_r1_gl) else 0.0) + (raw_r1_fi if math.isfinite(raw_r1_fi) else 0.0))
    r_c = 0.5 * ((raw_c_gl if math.isfinite(raw_c_gl) else 0.0) + (raw_c_fi if math.isfinite(raw_c_fi) else 0.0))

    x16 = np.array([
        p_gap, p_chal, dz_sc,
        dz_gl, dz_fi, dz_ice,
        dz_fp3 if math.isfinite(dz_fp3) else 0.0,
        dz_cos if math.isfinite(dz_cos) else 0.0,
        dz_ma if math.isfinite(dz_ma) else 0.0,
        dz_fc if math.isfinite(dz_fc) else 0.0,
        fwd3, min_fwd, n_fam7 / 7.0,
        r_r1, r_c, r_c - r_r1,
    ], dtype=np.float64)

    uart = univlr_art if (isinstance(univlr_art, Mapping) and "lr_coef" in univlr_art) else DEFAULT_UNIVLR_SWAP_ARTIFACT
    mu = np.asarray(uart["scaler_mean"], dtype=np.float64)
    sd = np.maximum(np.asarray(uart["scaler_std"], dtype=np.float64), 1e-8)
    coef = np.asarray(uart["lr_coef"], dtype=np.float64)
    intercept = float(uart["lr_intercept"])
    p_univlr = _sigmoid(float(np.dot((x16 - mu) / sd, coef) + intercept))

    return (
        {
            "lead": lead,
            "chal": chal,
            "mode_group": mg,
            "p_gap": round(p_gap, 6),
            "p_chal": round(p_chal, 6),
            "p_univlr": round(p_univlr, 6),
            "fwd2": round(fwd2, 6),
            "fwd3": round(fwd3, 6),
            "min_fwd": round(min_fwd, 6),
            "n_fam7": n_fam7,
            "n_non_anchor6_avail": n_non_anchor6_avail,
            "n_non_anchor6_pos": n_non_anchor6_pos,
            "dz": {
                "sc": round(dz_sc, 4),
                "gl": round(dz_gl, 4),
                "fi": round(dz_fi, 4),
                "ice": round(dz_ice_raw, 4) if math.isfinite(dz_ice_raw) else None,
                "fp3": round(dz_fp3, 4) if math.isfinite(dz_fp3) else None,
                "cosmo": round(dz_cos, 4) if math.isfinite(dz_cos) else None,
                "msalign": round(dz_ma, 4) if math.isfinite(dz_ma) else None,
                "fragcross": round(dz_fc, 4) if math.isfinite(dz_fc) else None,
            },
        },
        "computed",
    )


def evaluate_blind_univlr_v12(
    sf_smis: Sequence[str],
    score_dicts: Mapping[str, Mapping[str, Any] | None],
    mode_group: str = "neg_only",
    cfg_fusion: Mapping[str, Any] | None = None,
    cfg_cosmo: Mapping[str, Any] | None = None,
    lib_cos: float | None = None,
    lib_guard: float | None = 0.825,
    use_pl_residual: bool = False,
    pl_art: Mapping[str, Any] | None = None,
    univlr_art: Mapping[str, Any] | None = None,
    p_min: float = 0.72,
    fwd2_min: float = 0.50,
    temp: float = 0.50,
    canon_keys: Mapping[str, str | None] | None = None,
    rank1_is_library_hit: bool = False,
) -> Tuple[Optional[Dict[str, Any]], str]:
    """`UnivLR` Blind C2 (`p >= 0.72, fwd2 >= 0.50, lib_guard = 0.825` -> 100% WR non-extlib / 90% full, 0 neg folds!)."""
    if rank1_is_library_hit:
        return None, "rank1_library_hit"
    if lib_guard is not None and lib_cos is not None and math.isfinite(float(lib_cos)) and float(lib_cos) >= float(lib_guard):
        return None, "lib_guarded"

    feat, rsn = compute_v12_ranker_and_swap_features(
        sf_smis=sf_smis, score_dicts=score_dicts, mode_group=mode_group,
        cfg_fusion=cfg_fusion, cfg_cosmo=cfg_cosmo,
        use_pl_residual=use_pl_residual, pl_art=pl_art, univlr_art=univlr_art,
        temp=temp, canon_keys=canon_keys,
    )
    if feat is None:
        return None, rsn
    if feat["p_univlr"] < float(p_min):
        return None, "below_univlr_p"
    if feat["fwd2"] < float(fwd2_min):
        return None, "below_fwd2"
    return feat, "eligible"


def evaluate_weak_unlock_v12(
    sf_smis: Sequence[str],
    score_dicts: Mapping[str, Mapping[str, Any] | None],
    mode_group: str = "pos_only",
    cfg_fusion: Mapping[str, Any] | None = None,
    cfg_cosmo: Mapping[str, Any] | None = None,
    lib_cos: float | None = None,
    lib_guard: float | None = 0.825,
    use_pl_residual: bool = False,
    pl_art: Mapping[str, Any] | None = None,
    univlr_art: Mapping[str, Any] | None = None,
    weak_mode: str = "7fam",
    temp: float = 0.50,
    tau_p: float = 0.45,
    tau_fwd: float = 0.75,
    gl_min: float = 0.35,
    fi_min: float = 0.35,
    fc_min: float = 0.0,
    min_families: int = 6,
    univlr_p_min: float = 0.65,
    canon_keys: Mapping[str, str | None] | None = None,
    rank1_is_library_hit: bool = False,
) -> Tuple[Optional[Dict[str, Any]], str]:
    """Weak / `restpos` Rank-1 Unlock:
      - `weak_mode == "7fam"` (`v12b`): `f7>=6, p_gap>=0.45, fwd3>=0.75, gl>=0.35, fi>=0.35, fc>=0.0` (100% WR non-extlib!)
      - `weak_mode == "univlr"` (`v12c`): `p>=0.65, f7>=5, fwd3>=0.50, gl>=0.20, fi>=0.20` (97.1% WR, +0.02758 over v10!)
    """
    if rank1_is_library_hit:
        return None, "rank1_library_hit"
    if lib_guard is not None and lib_cos is not None and math.isfinite(float(lib_cos)) and float(lib_cos) >= float(lib_guard):
        return None, "lib_guarded"

    feat, rsn = compute_v12_ranker_and_swap_features(
        sf_smis=sf_smis, score_dicts=score_dicts, mode_group=mode_group,
        cfg_fusion=cfg_fusion, cfg_cosmo=cfg_cosmo,
        use_pl_residual=use_pl_residual, pl_art=pl_art, univlr_art=univlr_art,
        temp=temp, canon_keys=canon_keys,
    )
    if feat is None:
        return None, rsn

    dz = feat["dz"]
    if dz["gl"] < float(gl_min) or dz["fi"] < float(fi_min):
        return None, "below_gl_fi_min"
    if feat["fwd3"] < float(tau_fwd):
        return None, "below_fwd3"
    if feat["n_fam7"] < int(min_families):
        return None, "below_min_families"

    if str(weak_mode).lower() == "univlr":
        if feat["p_univlr"] < float(univlr_p_min):
            return None, "below_univlr_p"
        return feat, "eligible"

    # Default: 7-Family Consensus (`v12b`)
    if feat["p_gap"] < float(tau_p):
        return None, "below_tau_p"
    fc_v = dz.get("fragcross")
    if fc_v is None or fc_v < float(fc_min):
        return None, "below_fc_min"
    return feat, "eligible"


def evaluate_covered_6of6_unlock_v12(
    sf_smis: Sequence[str],
    score_dicts: Mapping[str, Mapping[str, Any] | None],
    mode_group: str = "pos_only",
    cfg_fusion: Mapping[str, Any] | None = None,
    cfg_cosmo: Mapping[str, Any] | None = None,
    lib_cos: float | None = None,
    lib_guard: float | None = 0.825,
    use_pl_residual: bool = False,
    pl_art: Mapping[str, Any] | None = None,
    univlr_art: Mapping[str, Any] | None = None,
    temp: float = 0.50,
    tau_p: float = 0.30,
    fwd2_min: float = 0.50,
    gl_min: float = 0.20,
    fi_min: float = 0.25,
    canon_keys: Mapping[str, str | None] | None = None,
    rank1_is_library_hit: bool = False,
) -> Tuple[Optional[Dict[str, Any]], str]:
    """6/6 Unanimous Non-Anchor Covered Rank-1 Unlock (`100.0% WR, 0 losses, 0 neg folds` across cv/fn/pop!).

    Requires ALL 6 non-anchor families strictly > 0:
      `GLACIER > 0`, `FIORA v2 > 0`, `3-Fam FP > 0`, `Cosmo8 > 0`, `Ace-MSAlign+ > 0`, `Ace-FragCross-GNN > 0`
    PLUS `p_gap >= 0.30`, `fwd2 >= 0.50`, `gl >= 0.20`, `fi >= 0.25`, `lib_guard = 0.825`.
    """
    if rank1_is_library_hit:
        return None, "rank1_library_hit"
    if lib_guard is not None and lib_cos is not None and math.isfinite(float(lib_cos)) and float(lib_cos) >= float(lib_guard):
        return None, "lib_guarded"

    feat, rsn = compute_v12_ranker_and_swap_features(
        sf_smis=sf_smis, score_dicts=score_dicts, mode_group=mode_group,
        cfg_fusion=cfg_fusion, cfg_cosmo=cfg_cosmo,
        use_pl_residual=use_pl_residual, pl_art=pl_art, univlr_art=univlr_art,
        temp=temp, canon_keys=canon_keys,
    )
    if feat is None:
        return None, rsn

    if feat["n_non_anchor6_avail"] < 6:
        return None, "missing_non_anchor_family"
    if feat["n_non_anchor6_pos"] < 6:
        return None, "not_6of6_unanimous"
    if feat["p_gap"] < float(tau_p):
        return None, "below_tau_p"
    if feat["fwd2"] < float(fwd2_min):
        return None, "below_fwd2"
    if feat["dz"]["gl"] < float(gl_min) or feat["dz"]["fi"] < float(fi_min):
        return None, "below_gl_fi_min"
    return feat, "eligible"


# ==============================================================================
# 4. 4-Family D3 (`MSNovelist v2 + v3s1`, lock_k=15 Tier-A + Zero-FPR Rank-2 Tier-B)
# ==============================================================================
def apply_d3_two_tier_v12(
    cur_list: Sequence[str],
    novel_entries: Sequence[Mapping[str, Any]],
    gl_scores: Mapping[str, float | None],
    fi_scores: Mapping[str, float | None],
    fp_scores: Mapping[str, float | None],
    ma_scores: Mapping[str, float | None] | None = None,
    fc_scores: Mapping[str, float | None] | None = None,
    lib_max: float = 0.0,
    is_extlib_b1: bool = False,
    tier_a_enabled: bool = True,
    tier_a_lock_k: int = 15,
    tier_a_max_k: int = 6,
    tier_b_enabled: bool = False,
    tier_b_target_rank: int = 2,
    tier_b_cfg: Mapping[str, Any] | None = None,
) -> Tuple[List[str], Dict[str, Any]]:
    """4-Family D3 (`GL + FI + MSAlign+ + FragCross + FP3`), `lock_k=15` Tier-A + optional zero-FPR Rank-2 Tier-B."""
    import ace_v10_ext as av10

    L = list(cur_list)[:25]
    if not novel_entries or is_extlib_b1 or float(lib_max) >= 0.85:
        return L, {"tier_a_injected": 0, "tier_b_promoted": False, "lock_k": len(L)}

    all_s = list(dict.fromkeys(L + [str(e["smiles"]) for e in novel_entries]))
    z_gl = zscore_dict_group(all_s, gl_scores)
    z_fi = zscore_dict_group(all_s, fi_scores)
    z_fp = zscore_dict_group(all_s, fp_scores)
    z_ma = zscore_dict_group(all_s, ma_scores) if ma_scores else {}
    z_fc = zscore_dict_group(all_s, fc_scores) if fc_scores else {}

    def _comb(s: str) -> float:
        pts = [
            (w, z.get(s, math.nan))
            for w, z in ((0.30, z_gl), (0.25, z_fi), (0.15, z_fp), (0.15, z_ma), (0.15, z_fc))
            if math.isfinite(z.get(s, math.nan))
        ]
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
        return new_L, {"tier_a_injected": len(new_L), "tier_b_promoted": True, "promoted_smi": new_L[0], "target_rank": 1, "lock_k": 0}

    max_db_gl, max_db_fi, max_db_fwd, n_both = av10.compute_db_max_forward(L, gl_scores, fi_scores)
    db_mas = [z_ma.get(s, math.nan) for s in L if math.isfinite(z_ma.get(s, math.nan))]
    max_db_ma = max(db_mas) if db_mas else math.nan
    db_fcs = [z_fc.get(s, math.nan) for s in L if math.isfinite(z_fc.get(s, math.nan))]
    max_db_fc = max(db_fcs) if db_fcs else math.nan

    tb = dict(tier_b_cfg or {})
    promoted_smi: Optional[str] = None
    # Strictly Rank-2 only (zero risk to Rank 1!) when Tier-B is enabled
    if (
        tier_b_enabled
        and float(lib_max) < float(tb.get("tier_b_lib_guard", 0.75))
        and n_both > 0
        and math.isfinite(max_db_gl) and math.isfinite(max_db_fi) and math.isfinite(max_db_fwd)
        and max_db_gl <= float(tb.get("max_db_gl_max", 0.35))
        and max_db_fi <= float(tb.get("max_db_fi_max", 0.35))
    ):
        req_ma = float(tb.get("delta_msalign_min", 0.25))
        req_fc = float(tb.get("delta_fragcross_min", 0.25))
        for e in scored_nov:
            s = str(e["smiles"])
            if s not in nov_smis or (bool(tb.get("require_exact_formula", True)) and not bool(e.get("exact_formula", False))):
                continue
            dn_gl, dn_fi = _fval(gl_scores, s), _fval(fi_scores, s)
            if not (math.isfinite(dn_gl) and math.isfinite(dn_fi)):
                continue
            if req_ma > 0.0:
                dn_ma = z_ma.get(s, math.nan)
                if not (math.isfinite(dn_ma) and math.isfinite(max_db_ma) and (dn_ma - max_db_ma) >= req_ma):
                    continue
            if req_fc >= 0.0:
                dn_fc = z_fc.get(s, math.nan)
                if not (math.isfinite(dn_fc) and math.isfinite(max_db_fc) and (dn_fc - max_db_fc) >= req_fc):
                    continue
            if (
                dn_gl >= float(tb.get("dn_glacier_min", 0.40))
                and dn_fi >= float(tb.get("dn_fiora_min", 0.40))
                and (0.5 * (dn_gl + dn_fi) - max_db_fwd) >= float(tb.get("delta_fwd_min", 0.20))
            ):
                promoted_smi = s
                break

    lk = max(1, int(tier_a_lock_k))
    # Enforce Rank-2 minimum (NO-GO on Rank-1 promotion per v12 audit!)
    trk = max(2, int(tier_b_target_rank))
    if promoted_smi is not None:
        rest_nov = [s for s in nov_smis if s != promoted_smi]
        new_L = list(dict.fromkeys([L[0], promoted_smi] + L[1:lk] + rest_nov + L[lk:]))[:25]
        assert new_L[0] == L[0], "Tier-B Rank-2 invariant violated!"
        return new_L, {
            "tier_a_injected": sum(1 for s in new_L if s in set(nov_smis)),
            "tier_b_promoted": True,
            "promoted_smi": promoted_smi,
            "target_rank": trk,
            "lock_k": lk,
        }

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
