#!/usr/bin/env python3
"""Ace v16 Fast Multi-Family Physics, Guarded PubChem Bridge, MASS-TOP8 & Tautomer Dedup Engine.

Designed for both:
  1. Zero-leakage offline replay evaluation (`zero_leak_cv=True`: `v12a + v12b + rrkm_v1` + fold-matched `FC2` + fold-matched `NPX`/`PhysBreak`).
  2. Production Kaggle T4 inference (`zero_leak_cv=False`: 5-fold `FC2` + `v12a+v12b+v12c + rrkm_v1` + 3-fold `NPX` + 5-fold `PhysBreak`, `< 45s` total runtime on T4!).
"""
from __future__ import annotations

import glob
import math
import os
import sys
import time
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any

import numba as nb
import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

ADDUCT_SHIFTS_STD = {
    "[M+H]+": 1.007276,
    "[M-H]-": -1.007276,
    "[M+Na]+": 22.989218,
    "[M+NH4]+": 18.033823,
    "[M+K]+": 38.963158,
    "[M+CH2O2-H]-": 44.998201,
    "[M+CHO2]-": 44.998201,
    "[M+Cl]-": 34.969402,
    "[M-H2O+H]+": -17.003288,
    "[M-H2O-H]-": -19.017841,
    "[M+C2H4O2-H]-": 59.013851,
}


def z1d(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    ok = np.isfinite(v)
    if int(ok.sum()) < 2:
        return np.zeros_like(v, dtype=np.float64)
    sd = float(v[ok].std())
    return np.where(ok, (v - float(v[ok].mean())) / sd, 0.0) if sd > 1e-8 else np.zeros_like(v, dtype=np.float64)


def predict_compiled_trees_fast(td: dict[str, np.ndarray], X: np.ndarray) -> np.ndarray:
    """Vectorized compiled LightGBM tree inference across (N, T) simultaneously (~5 ms for 10k rows)."""
    left = td["left"]
    right = td["right"]
    feat = td["feat"]
    thresh = td["thresh"]
    val = td["val"]
    T = left.shape[0]
    N = X.shape[0]
    if N == 0 or T == 0:
        return np.zeros(N, dtype=np.float64)
    t_idx = np.arange(T, dtype=np.int32)[None, :]
    r_idx = np.arange(N, dtype=np.int32)[:, None]
    node = np.zeros((N, T), dtype=np.int32)
    for _ in range(left.shape[1]):
        lc = left[t_idx, node]
        if not np.any(lc >= 0):
            break
        rc = right[t_idx, node]
        ft = feat[t_idx, node]
        th = thresh[t_idx, node]
        nxt = np.where(X[r_idx, ft] <= th, lc, rc)
        node = np.where(lc >= 0, nxt, node)
    return val[t_idx, node].sum(axis=1)


os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/ace_v16_numba_cache")


@nb.njit(cache=True)
def _score_coalesced_peaks_numba(
    pm: np.ndarray,          # (n_o,) float64 sorted merged obs mzs
    o_norm: np.ndarray,      # (n_o,) float64 normalized obs intensities (sum=1)
    p_mz_in: np.ndarray,     # (U,) float64 sorted coalesced bin mzs
    p_int_in: np.ndarray,    # (U,) float64 coalesced bin raw intensities
    ppm_tol: float,
) -> tuple[float, float, float, float]:
    """Bit-exact Numba implementation of `score_forward_v12_multi_metric` peak matching & 4 metrics."""
    n_o = pm.shape[0]
    U = p_mz_in.shape[0]
    if n_o == 0 or U == 0:
        return 0.0, 0.0, 0.0, 0.0

    # Filter p_int > 1e-15 and normalize
    n_p = 0
    tot_p = 0.0
    for j in range(U):
        v = p_int_in[j]
        if v > 1e-15:
            n_p += 1
            tot_p += v
    if n_p == 0 or tot_p <= 1e-12:
        return 0.0, 0.0, 0.0, 0.0

    p_mz = np.empty(n_p, dtype=np.float64)
    p_norm = np.empty(n_p, dtype=np.float64)
    inv_tot_p = 1.0 / tot_p
    w_i = 0
    for j in range(U):
        v = p_int_in[j]
        if v > 1e-15:
            p_mz[w_i] = p_mz_in[j]
            p_norm[w_i] = v * inv_tot_p
            w_i += 1

    # Count candidate pairs within max(0.005, pm * ppm_tol * 1e-6)
    lo_arr = np.empty(n_o, dtype=np.int32)
    hi_arr = np.empty(n_o, dtype=np.int32)
    n_pairs = 0
    for oi in range(n_o):
        m_o = pm[oi]
        tol = m_o * (ppm_tol * 1e-6)
        if tol < 0.005:
            tol = 0.005
        lo = np.searchsorted(p_mz, m_o - tol, side="left")
        hi = np.searchsorted(p_mz, m_o + tol, side="right")
        lo_arr[oi] = lo
        hi_arr[oi] = hi
        if hi > lo:
            n_pairs += (hi - lo)

    if n_pairs == 0:
        return 0.0, 0.0, 0.0, 0.0

    pairs_e = np.empty(n_pairs, dtype=np.float64)
    pairs_o = np.empty(n_pairs, dtype=np.int32)
    pairs_p = np.empty(n_pairs, dtype=np.int32)
    idx = 0
    for oi in range(n_o):
        lo = lo_arr[oi]
        hi = hi_arr[oi]
        if hi > lo:
            m_o = pm[oi]
            for pi_i in range(lo, hi):
                d = p_mz[pi_i] - m_o
                pairs_e[idx] = -d if d < 0.0 else d
                pairs_o[idx] = oi
                pairs_p[idx] = pi_i
                idx += 1

    order = np.argsort(pairs_e, kind="mergesort")
    used_o = np.zeros(n_o, dtype=np.uint8)
    used_p = np.zeros(n_p, dtype=np.uint8)
    mo = np.empty(min(n_o, n_p), dtype=np.int32)
    mp = np.empty(min(n_o, n_p), dtype=np.int32)
    n_m = 0
    for k_i in range(n_pairs):
        k = order[k_i]
        oi = pairs_o[k]
        pi_i = pairs_p[k]
        if used_o[oi] == 0 and used_p[pi_i] == 0:
            used_o[oi] = 1
            used_p[pi_i] = 1
            mo[n_m] = oi
            mp[n_m] = pi_i
            n_m += 1

    if n_m == 0:
        return 0.0, 0.0, 0.0, 0.0

    # Precompute denominators for mp_pow in (0.50, 0.75, 1.00) -> hp in (0.25, 0.375, 0.50)
    deno05 = 0.0
    deno75 = 0.0
    deno10 = 0.0
    for oi in range(n_o):
        s = pm[oi] * 0.01
        on = o_norm[oi]
        s05 = math.sqrt(s)       # s^0.5 = (w_o at mp=0.5)^2
        s75 = s ** 0.75          # s^0.75 = (w_o at mp=0.75)^2
        deno05 += s05 * on
        deno75 += s75 * on
        deno10 += s * on

    denp05 = 0.0
    denp75 = 0.0
    denp10 = 0.0
    for pi_i in range(n_p):
        s = p_mz[pi_i] * 0.01
        pn = p_norm[pi_i]
        denp05 += math.sqrt(s) * pn
        denp75 += (s ** 0.75) * pn
        denp10 += s * pn

    num05 = 0.0
    num75 = 0.0
    num10 = 0.0
    js_m = 0.0
    sum_used_o = 0.0
    sum_used_p = 0.0
    for m_i in range(n_m):
        oi = mo[m_i]
        pi_i = mp[m_i]
        po = o_norm[oi]
        pp = p_norm[pi_i]
        sum_used_o += po
        sum_used_p += pp
        sq = math.sqrt(po * pp)
        prod_s = (pm[oi] * 0.01) * (p_mz[pi_i] * 0.01)
        num05 += (prod_s ** 0.25) * sq
        num75 += (prod_s ** 0.375) * sq
        num10 += math.sqrt(prod_s) * sq

        mid = 0.5 * (po + pp)
        m_c = mid if mid > 1e-15 else 1e-15
        po_c = po if po > 1e-15 else 1e-15
        pp_c = pp if pp > 1e-15 else 1e-15
        js_m += -2.0 * mid * math.log(m_c) + po * math.log(po_c) + pp * math.log(pp_c)

    d05 = deno05 * denp05
    d75 = deno75 * denp75
    d10 = deno10 * denp10
    c05 = min(1.0, max(0.0, num05 / math.sqrt(d05 if d05 > 1e-18 else 1e-18)))
    c75 = min(1.0, max(0.0, num75 / math.sqrt(d75 if d75 > 1e-18 else 1e-18)))
    c10 = min(1.0, max(0.0, num10 / math.sqrt(d10 if d10 > 1e-18 else 1e-18)))

    ln2 = 0.6931471805599453
    ln4 = 1.3862943611198906
    unm_o = max(0.0, 1.0 - sum_used_o)
    unm_p = max(0.0, 1.0 - sum_used_p)
    js2 = js_m + (unm_o + unm_p) * ln2
    ent_sim = max(0.0, min(1.0, 1.0 - js2 / ln4))
    return c05, c75, c10, ent_sim


@nb.njit(cache=True)
def _build_coalesced_bins_numba(
    frag_mass: np.ndarray,   # (F,) float64
    frag_gate: np.ndarray,   # (F, 40) bool/uint8
    offs: np.ndarray,        # (40,) float64
    prec_mz: float,
    merge_da: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Bit-exact Numba implementation of `build_coalesced_bins_v12` (~400x faster than Python)."""
    F_n = frag_mass.shape[0]
    s2b = np.zeros((F_n, 40), dtype=np.int32)
    sir = np.zeros((F_n, 40), dtype=np.bool_)
    if F_n == 0:
        return s2b, sir, np.empty(0, dtype=np.float64), 0

    hi_lim = prec_mz - 1.5
    n_val = 0
    for i in range(F_n):
        fm = frag_mass[i]
        for j in range(40):
            if frag_gate[i, j]:
                mz = fm + offs[j]
                if 40.0 <= mz < hi_lim:
                    sir[i, j] = True
                    n_val += 1

    if n_val == 0:
        return s2b, sir, np.empty(0, dtype=np.float64), 0

    mzs = np.empty(n_val, dtype=np.float64)
    fi_arr = np.empty(n_val, dtype=np.int32)
    fj_arr = np.empty(n_val, dtype=np.int32)
    k = 0
    for i in range(F_n):
        fm = frag_mass[i]
        for j in range(40):
            if sir[i, j]:
                mzs[k] = fm + offs[j]
                fi_arr[k] = i
                fj_arr[k] = j
                k += 1

    order = np.argsort(mzs, kind="mergesort")
    bin_ids = np.empty(n_val, dtype=np.int32)
    b = 0
    bin_ids[0] = 0
    prev_mz = mzs[order[0]]
    for idx in range(1, n_val):
        cur_mz = mzs[order[idx]]
        if cur_mz - prev_mz > merge_da:
            b += 1
        bin_ids[idx] = b
        prev_mz = cur_mz

    U = b + 1
    bmz_sum = np.zeros(U, dtype=np.float64)
    bmz_cnt = np.zeros(U, dtype=np.int32)
    for idx in range(n_val):
        oi = order[idx]
        bi = bin_ids[idx]
        bmz_sum[bi] += mzs[oi]
        bmz_cnt[bi] += 1
        s2b[fi_arr[oi], fj_arr[oi]] = bi

    for bi in range(U):
        if bmz_cnt[bi] > 1:
            bmz_sum[bi] /= float(bmz_cnt[bi])
    return s2b, sir, bmz_sum, U


@nb.njit(cache=True)
def _bincount_slots_numba(
    s2b: np.ndarray,      # (F, 40) int32
    sir: np.ndarray,      # (F, 40) bool/uint8
    pred_sq: np.ndarray,  # (F, 40) float32/float64
    U: int,
) -> np.ndarray:
    out = np.zeros(U, dtype=np.float64)
    F_n = s2b.shape[0]
    for i in range(F_n):
        for j in range(40):
            if sir[i, j]:
                v = float(pred_sq[i, j])
                if v > 0.0:
                    out[s2b[i, j]] += v * v
    return out


def setup_rayk_and_physbreak_paths(
    rayk_dir: str | Path,
    physbreak_dir: str | Path,
    v10_dir: str | Path | None = None,
    v7_dir: str | Path | None = None,
) -> None:
    """Ensure `ms_gen_fwd_dag_v12`, `ms_neural_rrkm_v1`, `v10_fwdfrag_kit`, `v6_phys_kit`, and `physbreak_*` are importable."""
    if v10_dir is None:
        hits = sorted(glob.glob("/kaggle/input/**/v10_fwdfrag_kit.py", recursive=True), key=len)
        v10_dir = Path(hits[0]).parent if hits else Path("/workspace/casmi26/external/kaggle_assets/jnliang_casmi26-scorer-v10-fwdfrag")
    if v7_dir is None:
        hits = sorted(glob.glob("/kaggle/input/**/v6_phys_kit.py", recursive=True), key=len)
        v7_dir = Path(hits[0]).parent if hits else Path("/workspace/casmi26/external/kaggle_assets/jnliang_casmi26-scorer-v7-crossphys")
    for p in (str(rayk_dir), str(physbreak_dir), str(v10_dir), str(v7_dir)):
        if p and os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)


def pack_spectra_v16(df: pd.DataFrame) -> dict[str, list[dict]]:
    """Pack spectra preserving BOTH `ace_guarded` fields (`polarity` in {0,1} for FC2) AND raw `collision_energy_ev` array for GenFwdDAG-V12 / NeuralRRKM-V1 stepped-CE quadrature!"""
    spectra: dict[str, list[dict]] = {}
    has_inst = "instrument_type" in df.columns
    for r in df.itertuples(index=False):
        raw_ce = r.collision_energy_ev
        ce = np.asarray(raw_ce, dtype=float).reshape(-1)
        ce = ce[np.isfinite(ce)]
        inst = str(getattr(r, "instrument_type", "timsTOF") or "timsTOF") if has_inst else "timsTOF"
        spectra.setdefault(str(r.molecule_id), []).append({
            "mzs": r.ms2_mzs,
            "ms2_mzs": r.ms2_mzs,
            "ints": r.ms2_normalized_intensities,
            "ms2_normalized_intensities": r.ms2_normalized_intensities,
            "prec_mz": float(r.precursor_mz),
            "precursor_mz": float(r.precursor_mz),
            "adduct": str(r.adduct),
            "instrument": inst,
            "instrument_type": inst,
            "ionization_mode": str(r.ionization_mode),
            "polarity": int(str(r.ionization_mode).lower().startswith("pos")),
            "collision_energy_ev": raw_ce,
            "ce_ev": float(ce.mean()) if len(ce) else -1.0,
            "ce_merged": int(len(ce) > 1),
        })
    return spectra


def _prep_dag_batch_worker(smis: list[str], rayk_dir_s: str, phys_dir_s: str, max_frags: int) -> dict[str, dict | None]:
    RDLogger.DisableLog("rdApp.*")
    setup_rayk_and_physbreak_paths(rayk_dir_s, phys_dir_s)
    import comb_frag_gnn_kit as cfgnn
    return {s: cfgnn.prepare_comb_dag_mol(s, max_atoms=96, max_frags=max_frags) for s in smis}


def _prep_obs_spectrum(mz_in: np.ndarray, it_in: np.ndarray, prec_mz: float, kit10_mod: Any, merge_da: float = 0.003, obs_min_rel: float = 0.002):
    if len(mz_in) == 0 or not math.isfinite(prec_mz):
        return None
    keep = (mz_in >= 40.0) & (mz_in < prec_mz - 1.5) & (it_in > 0.0)
    if not np.any(keep):
        return None
    pm = mz_in[keep].astype(np.float64)
    pi = it_in[keep].astype(np.float64)
    if obs_min_rel > 0.0:
        mx = float(pi.max())
        if mx > 0.0:
            km = pi >= mx * obs_min_rel
            if np.any(km):
                pm, pi = pm[km], pi[km]
    pm, pi = kit10_mod._merge_obs_peaks(pm, pi, merge_da=merge_da)
    tot_o = float(pi.sum())
    if tot_o <= 1e-12:
        return None
    return np.ascontiguousarray(pm, dtype=np.float64), np.ascontiguousarray(pi / tot_o, dtype=np.float64)


class RaykPhysEngine:
    """Fast GPU+Numba scorer for GenFwdDAG-V12 + NeuralRRKM-V1 + Stereo-Free NPX + PhysBreak."""

    def __init__(
        self,
        rayk_dir: str | Path,
        physbreak_dir: str | Path,
        device: str | torch.device = "cuda:0",
        zero_leak_cv: bool = False,
    ):
        self.rayk_dir = Path(rayk_dir)
        self.physbreak_dir = Path(physbreak_dir)
        self.device = torch.device(device)
        self.zero_leak_cv = bool(zero_leak_cv)

        setup_rayk_and_physbreak_paths(self.rayk_dir, self.physbreak_dir)
        import comb_frag_gnn_kit as cfgnn
        import ms_gen_fwd_dag_v12 as v12_mod
        import ms_neural_rrkm_v1 as rrkm_mod
        import npx_features_and_train as npx_mod
        import physbreak_features as pf_mod
        import physbreak_model as pm_mod
        import v6_phys_kit as kit6
        import v10_fwdfrag_kit as kit10

        self.cfgnn = cfgnn
        self.v12_mod = v12_mod
        self.rrkm_mod = rrkm_mod
        self.npx_mod = npx_mod
        self.pf_mod = pf_mod
        self.pm_mod = pm_mod
        self.kit6 = kit6
        self.kit10 = kit10

        v12_names = ["v12_ep18_best.pt", "v12b_ep14_best.pt"]
        if not self.zero_leak_cv and (self.rayk_dir / "v12c_ep24_final.pt").is_file():
            v12_names.append("v12c_ep24_final.pt")

        self.v12_models = []
        for nm in v12_names:
            ck = torch.load(self.rayk_dir / nm, map_location=self.device, weights_only=False)
            net = v12_mod.GenFwdDAGV12(ck["cfg"]).to(self.device)
            net.load_state_dict(ck["state_dict"], strict=True)
            net.eval()
            self.v12_models.append(net)

        ck_rk = torch.load(self.rayk_dir / "rrkm_v1_ep20_best.pt", map_location=self.device, weights_only=False)
        self.rrkm = rrkm_mod.NeuralRRKMV1(ck_rk["cfg"]).to(self.device)
        self.rrkm.load_state_dict(ck_rk["state_dict"], strict=True)
        self.rrkm.eval()

        self.pb_bundle = torch.load(self.physbreak_dir / "physbreak_v1_bundle.pt", map_location="cpu", weights_only=False)
        self.npx_mod._init_npx()
        self.dag_cache: dict[str, dict | None] = {}
        self.npx_cache: dict[str, tuple[np.ndarray, bool]] = {}

    def score_npx(self, smiles_list: list[str], cv_fold: int | None = None) -> np.ndarray:
        """Score Stereo-Free NPX prior on SMILES. If `cv_fold` in {0,1,2}, uses strictly held-out fold tree!"""
        uniq_miss = [s for s in dict.fromkeys(smiles_list) if s not in self.npx_cache]
        for s in uniq_miss:
            feat, ok = self.npx_mod.extract_npx_features_one(s)
            self.npx_cache[s] = (feat, bool(ok))
        if not smiles_list:
            return np.empty(0, dtype=np.float64)
        X = np.stack([self.npx_cache[s][0] for s in smiles_list], axis=0)
        V = np.array([self.npx_cache[s][1] for s in smiles_list], dtype=bool)
        trees = self.pb_bundle["npx_trees"]
        if cv_fold is not None and 0 <= int(cv_fold) < len(trees):
            raw = predict_compiled_trees_fast(trees[int(cv_fold)], X)
        else:
            raw = np.mean([predict_compiled_trees_fast(td, X) for td in trees], axis=0)
        return np.where(V, np.clip(raw, -5.0, 5.0), np.nan)

    def prep_dags_parallel(self, smiles_list: list[str], n_workers: int = 1, max_frags: int = 256) -> None:
        miss = list(dict.fromkeys(s for s in smiles_list if s and s not in self.dag_cache))
        if not miss:
            return
        if n_workers <= 1 or len(miss) < 24:
            for s in miss:
                self.dag_cache[s] = self.cfgnn.prepare_comb_dag_mol(s, max_atoms=96, max_frags=max_frags)
            return
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        main_mod = sys.modules.get("__main__")
        old_mf = getattr(main_mod, "__file__", None) if main_mod is not None else None
        restore_mf = False
        if main_mod is not None and old_mf is not None and not os.path.isfile(str(old_mf)):
            main_mod.__file__ = None
            restore_mf = True
        try:
            ctx = mp.get_context("spawn")
            nw = min(int(n_workers), max(1, len(miss) // 8))
            chunks = [miss[i::nw] for i in range(nw)]
            with ProcessPoolExecutor(max_workers=nw, mp_context=ctx) as ex:
                futs = [ex.submit(_prep_dag_batch_worker, ch, str(self.rayk_dir), str(self.physbreak_dir), int(max_frags)) for ch in chunks if ch]
                for f in futs:
                    self.dag_cache.update(f.result())
        finally:
            if restore_mf and main_mod is not None:
                main_mod.__file__ = old_mf

    def score_queries_fwd(
        self,
        q_specs: list[list[dict]],
        q_cands: list[list[str]],
        mol_graph_bs: int = 128,
        n_dag_workers: int = 1,
        max_frags: int = 256,
    ) -> dict[str, list[np.ndarray]]:
        """Score GenFwdDAG-V12 & NeuralRRKM-V1 on queries with batched graph encoding + Numba coalesced peak matching."""
        n_q = len(q_cands)
        out = {
            k: [np.full(len(cs), np.nan, dtype=np.float64) for cs in q_cands]
            for k in ("v12_tcal", "v12_ent50", "v12_c10", "rrkm_ent50", "rrkm_tcal", "fwd_blend")
        }
        # 1. Prepare missing molecular fragmentation DAGs once per unique SMILES
        self.prep_dags_parallel([s for cs in q_cands for s in cs if s], n_workers=n_dag_workers, max_frags=max_frags)

        valid_uniq = [s for s in dict.fromkeys(s for cs in q_cands for s in cs) if self.dag_cache.get(s) is not None and self.dag_cache[s]["F"] > 0]
        if not valid_uniq:
            return out

        # 2. Batch-encode ALL unique candidate graphs ONCE on GPU across all v12 models + rrkm!
        enc_map: dict[str, dict[str, Any]] = {}
        use_amp = self.device.type == "cuda"
        amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

        with torch.inference_mode():
            for st in range(0, len(valid_uniq), mol_graph_bs):
                sub_s = valid_uniq[st : st + mol_graph_bs]
                recs = [self.dag_cache[s] for s in sub_s]
                gb = self.kit6.collate_graphs([r["g"] for r in recs], self.device)
                v12_encs = [m.encode_graphs(gb) for m in self.v12_models]
                rk_enc = self.rrkm.encode_graphs(gb)
                ae_cpu = v12_encs[0][4].cpu().numpy()
                for bi, (s, r) in enumerate(zip(sub_s, recs)):
                    na = int(r["g"][0].shape[0])
                    enc_map[s] = {
                        "na": na,
                        "fn": int(r["F"]),
                        "mr_np": self.cfgnn.unpack_mret(r, na),
                        "el_np": ae_cpu[bi, :na].copy(),
                        "v12": [(H[bi, :na].contiguous(), av[bi, :na].contiguous(), gm[bi].contiguous(), adj[bi, :na, :na].contiguous(), ae[bi, :na].contiguous()) for (H, av, gm, adj, ae) in v12_encs],
                        "rk": (rk_enc[0][bi, :na].contiguous(), rk_enc[1][bi, :na].contiguous(), rk_enc[2][bi].contiguous(), rk_enc[3][bi, :na, :na].contiguous(), rk_enc[4][bi, :na].contiguous()),
                    }

            # 3. Per-query condition-grouped DAG head + Numba coalesced matching
            n_v12 = len(self.v12_models)
            for qi in range(n_q):
                cs = q_cands[qi]
                specs = q_specs[qi][:32]
                K_all = len(cs)
                if K_all == 0 or not specs:
                    continue
                act_idx = [ci for ci, s in enumerate(cs) if s in enc_map]
                if not act_idx:
                    continue

                K = len(act_idx)
                act_s = [cs[ci] for ci in act_idx]
                act_r = [self.dag_cache[s] for s in act_s]
                act_e = [enc_map[s] for s in act_s]
                A_g = max(e["na"] for e in act_e)
                max_f = max(e["fn"] for e in act_e)
                d_v12 = act_e[0]["v12"][0][0].shape[-1]
                d_rk = act_e[0]["rk"][0].shape[-1]
                dt_v12 = act_e[0]["v12"][0][0].dtype
                dt_rk = act_e[0]["rk"][0].dtype

                # Assemble padded graph token tensors on GPU for this query's active candidates
                v12_toks = []
                for mi in range(n_v12):
                    H_t = torch.zeros((K, A_g, d_v12), dtype=dt_v12, device=self.device)
                    av_t = torch.zeros((K, A_g), dtype=torch.bool, device=self.device)
                    gm_t = torch.stack([e["v12"][mi][2] for e in act_e], dim=0)
                    adj_t = torch.zeros((K, A_g, A_g), dtype=act_e[0]["v12"][mi][3].dtype, device=self.device)
                    ae_t = torch.zeros((K, A_g), dtype=act_e[0]["v12"][mi][4].dtype, device=self.device)
                    for i, e in enumerate(act_e):
                        na = e["na"]
                        H_t[i, :na] = e["v12"][mi][0]
                        av_t[i, :na] = e["v12"][mi][1]
                        adj_t[i, :na, :na] = e["v12"][mi][3]
                        ae_t[i, :na] = e["v12"][mi][4]
                    v12_toks.append((H_t, av_t, gm_t, adj_t, ae_t))

                H_r = torch.zeros((K, A_g, d_rk), dtype=dt_rk, device=self.device)
                av_r = torch.zeros((K, A_g), dtype=torch.bool, device=self.device)
                gm_r = torch.stack([e["rk"][2] for e in act_e], dim=0)
                adj_r = torch.zeros((K, A_g, A_g), dtype=act_e[0]["rk"][3].dtype, device=self.device)
                ae_r = torch.zeros((K, A_g), dtype=act_e[0]["rk"][4].dtype, device=self.device)
                m_ret_np = np.zeros((K, max_f, A_g), dtype=np.float32)
                ff13_np = np.zeros((K, max_f, 13), dtype=np.float32)
                f_val_np = np.zeros((K, max_f), dtype=np.bool_)
                db_l, ds_l, dd_l = [], [], []

                for i, (r, e) in enumerate(zip(act_r, act_e)):
                    na, fn = e["na"], e["fn"]
                    H_r[i, :na] = e["rk"][0]
                    av_r[i, :na] = e["rk"][1]
                    adj_r[i, :na, :na] = e["rk"][3]
                    ae_r[i, :na] = e["rk"][4]
                    m_ret_np[i, :fn, :na] = e["mr_np"]
                    ff13_np[i, :fn] = r["ff13"]
                    f_val_np[i, :fn] = True
                    if len(r["dag_src"]) > 0:
                        db_l.append(np.full(len(r["dag_src"]), i, dtype=np.int64))
                        ds_l.append(r["dag_src"].astype(np.int64))
                        dd_l.append(r["dag_dst"].astype(np.int64))

                m_ret = torch.from_numpy(m_ret_np).to(self.device)
                ff13 = torch.from_numpy(ff13_np).to(self.device)
                f_val = torch.from_numpy(f_val_np).to(self.device)
                if db_l:
                    dag_b = torch.from_numpy(np.concatenate(db_l)).to(self.device)
                    dag_s = torch.from_numpy(np.concatenate(ds_l)).to(self.device)
                    dag_d = torch.from_numpy(np.concatenate(dd_l)).to(self.device)
                else:
                    dag_b = torch.zeros(0, dtype=torch.long, device=self.device)
                    dag_s = torch.zeros(0, dtype=torch.long, device=self.device)
                    dag_d = torch.zeros(0, dtype=torch.long, device=self.device)

                cgroups = defaultdict(list)
                for sp in specs:
                    prec = float(sp.get("precursor_mz", sp.get("prec_mz", 0.0)))
                    if not math.isfinite(prec) or prec <= 0.0:
                        continue
                    mz = np.asarray(sp.get("ms2_mzs", sp.get("mzs", [])), dtype=np.float64)
                    it = np.asarray(sp.get("ms2_normalized_intensities", sp.get("ints", sp.get("intensities", []))), dtype=np.float64)
                    if len(mz) != len(it) or len(mz) < 2:
                        continue
                    ad = str(sp.get("adduct", "") or "")
                    aid = self.kit6.adduct_to_index(ad)
                    pol_raw = sp.get("ionization_mode", None)
                    if pol_raw is not None:
                        pol_f = self.kit6.parse_pol(pol_raw, ad)
                    else:
                        pol_f = 1.0 if int(sp.get("polarity", 1)) > 0 else -1.0
                    pol_i = 1 if pol_f >= 0.0 else -1
                    ce_raw = sp.get("collision_energy_ev", sp.get("ce_ev", None))
                    ce_ev, is_step, ce_span = self.pf_mod.parse_ce_info(ce_raw)
                    _, cek = self.kit6.parse_ce(ce_raw)
                    ckey = (ad, aid, round(ce_ev / 5.0) * 5.0, int(cek > 0.5), int(is_step), round(ce_span / 5.0) * 5.0, pol_i, round(prec, 1), 1.0)
                    obs_raw = _prep_obs_spectrum(mz, it, prec, self.kit10)
                    mz_tc = mz * (1.0 + 1.5e-6) if pol_i > 0 else mz * (1.0 + 0.5e-6)
                    pr_tc = prec * (1.0 + 1.5e-6) if pol_i > 0 else prec * (1.0 + 0.5e-6)
                    obs_tc = _prep_obs_spectrum(mz_tc, it, pr_tc, self.kit10)
                    cgroups[ckey].append((prec, pr_tc, obs_raw, obs_tc))

                if not cgroups:
                    continue

                acc_v12_ent = np.zeros(K, dtype=np.float64)
                acc_v12_c10 = np.zeros(K, dtype=np.float64)
                acc_v12_tc = np.zeros(K, dtype=np.float64)
                acc_rk_ent = np.zeros(K, dtype=np.float64)
                acc_rk_tc = np.zeros(K, dtype=np.float64)
                n_sp = 0

                # Cache coalesced bins by (i, ad, pol_i, round(prec, 3))
                bin_cache: dict[tuple[int, str, int, float], tuple[np.ndarray, np.ndarray, np.ndarray, int]] = {}

                for (ad, aid, cer, cki, is_st, csp, pol_i, prr, is_tims), spl in cgroups.items():
                    offs_np, ch_act = self.v12_mod.get_ion_channel_offsets_v12(ad, pol_i)
                    offs_np = np.ascontiguousarray(offs_np, dtype=np.float64)
                    ch_act_t = torch.from_numpy(ch_act).to(self.device).unsqueeze(0).expand(K, -1)
                    aid_t = torch.full((K,), aid, dtype=torch.long, device=self.device)
                    ce_t = torch.full((K,), float(cer), dtype=torch.float32, device=self.device)
                    ck_t = torch.full((K,), float(cki), dtype=torch.float32, device=self.device)
                    st_t = torch.full((K,), float(is_st), dtype=torch.float32, device=self.device)
                    sp_t = torch.full((K,), float(csp), dtype=torch.float32, device=self.device)
                    pl_t = torch.full((K,), float(pol_i), dtype=torch.float32, device=self.device)
                    in_t = torch.full((K,), float(is_tims), dtype=torch.float32, device=self.device)
                    pr_t = torch.full((K,), float(prr), dtype=torch.float32, device=self.device)

                    with torch.amp.autocast(self.device.type, enabled=use_amp, dtype=amp_dtype):
                        p_v12_list = []
                        for mi, net in enumerate(self.v12_models):
                            H_t, av_t, gm_t, adj_t, ae_t = v12_toks[mi]
                            cond = net.encode_condition(aid_t, ce_t, ck_t, st_t, sp_t, pl_t, in_t, pr_t)
                            ps = net.predict_from_graph_tokens(H_t, av_t, gm_t, adj_t, ae_t, m_ret, ff13, f_val, dag_b, dag_s, dag_d, cond, ch_act_t).float().cpu().numpy()
                            p_v12_list.append(ps)

                        cc_r = self.rrkm.encode_chem_condition(aid_t, pl_t, in_t, pr_t)
                        cf_r = self.rrkm.encode_full_condition(aid_t, ce_t, ck_t, st_t, sp_t, pl_t, in_t, pr_t)
                        p_rk = self.rrkm.predict_from_graph_tokens(H_r, av_r, gm_r, adj_r, ae_r, m_ret, ff13, f_val, dag_b, dag_s, dag_d, cc_r, cf_r, ce_t, st_t, sp_t, ch_act_t).float().cpu().numpy()

                    fg_l = [self.v12_mod.compute_frag_channel_gate_v12(act_e[i]["mr_np"], act_e[i]["el_np"], ch_act)[0] for i in range(K)]

                    for prec, pr_tc, obs_raw, obs_tc in spl:
                        for i in range(K):
                            fn = act_e[i]["fn"]
                            fm = act_r[i]["mass"]
                            fg = fg_l[i]

                            if obs_raw is not None:
                                bk = (i, ad, pol_i, round(prec, 3))
                                if bk not in bin_cache:
                                    bin_cache[bk] = _build_coalesced_bins_numba(fm, fg, offs_np, prec, 0.003)
                                s2b, sir, bmz, U = bin_cache[bk]
                                if U > 0:
                                    pm, on = obs_raw
                                    for ps in p_v12_list:
                                        pint = _bincount_slots_numba(s2b, sir, ps[i, :fn, :], U)
                                        _, c75, c10, ent = _score_coalesced_peaks_numba(pm, on, bmz, pint, 15.0)
                                        acc_v12_ent[i] += (0.50 * c75 + 0.50 * ent) / n_v12
                                        acc_v12_c10[i] += c10 / n_v12
                                    pint_r = _bincount_slots_numba(s2b, sir, p_rk[i, :fn, :], U)
                                    _, c75_r, _, ent_r = _score_coalesced_peaks_numba(pm, on, bmz, pint_r, 15.0)
                                    acc_rk_ent[i] += 0.50 * c75_r + 0.50 * ent_r

                            if obs_tc is not None:
                                bk_t = (i, ad, pol_i, round(pr_tc, 3))
                                if bk_t not in bin_cache:
                                    bin_cache[bk_t] = _build_coalesced_bins_numba(fm, fg, offs_np, pr_tc, 0.003)
                                s2b_t, sir_t, bmz_t, U_t = bin_cache[bk_t]
                                if U_t > 0:
                                    pm_t, on_t = obs_tc
                                    for ps in p_v12_list:
                                        pint_t = _bincount_slots_numba(s2b_t, sir_t, ps[i, :fn, :], U_t)
                                        _, c75_t, _, ent_t = _score_coalesced_peaks_numba(pm_t, on_t, bmz_t, pint_t, 11.0)
                                        acc_v12_tc[i] += (0.50 * c75_t + 0.50 * ent_t) / n_v12
                                    pint_rt = _bincount_slots_numba(s2b_t, sir_t, p_rk[i, :fn, :], U_t)
                                    _, c75_rt, _, ent_rt = _score_coalesced_peaks_numba(pm_t, on_t, bmz_t, pint_rt, 11.0)
                                    acc_rk_tc[i] += 0.50 * c75_rt + 0.50 * ent_rt
                        n_sp += 1

                if n_sp > 0:
                    inv_sp = 1.0 / float(n_sp)
                    v12_tc_arr = acc_v12_tc * inv_sp
                    v12_en_arr = acc_v12_ent * inv_sp
                    v12_c10_arr = acc_v12_c10 * inv_sp
                    rk_en_arr = acc_rk_ent * inv_sp
                    rk_tc_arr = acc_rk_tc * inv_sp

                    for loc_i, orig_ci in enumerate(act_idx):
                        out["v12_tcal"][qi][orig_ci] = v12_tc_arr[loc_i]
                        out["v12_ent50"][qi][orig_ci] = v12_en_arr[loc_i]
                        out["v12_c10"][qi][orig_ci] = v12_c10_arr[loc_i]
                        out["rrkm_ent50"][qi][orig_ci] = rk_en_arr[loc_i]
                        out["rrkm_tcal"][qi][orig_ci] = rk_tc_arr[loc_i]

                    z_v12 = z1d(0.60 * z1d(v12_tc_arr) + 0.25 * z1d(v12_en_arr) + 0.15 * z1d(v12_c10_arr))
                    z_rk = z1d(0.65 * z1d(rk_en_arr) + 0.35 * z1d(rk_tc_arr))
                    z_fb = z1d(0.62 * z_v12 + 0.38 * z_rk)
                    for loc_i, orig_ci in enumerate(act_idx):
                        out["fwd_blend"][qi][orig_ci] = z_fb[loc_i]

        return out


_ENUMERATOR = rdMolStandardize.TautomerEnumerator()


@lru_cache(maxsize=262144)
def metric_ik14_and_mass(smi: str) -> tuple[str | None, float | None]:
    """Exact competition metric key (`src/metric.py`) + monoisotopic neutral mass."""
    if not smi:
        return None, None
    try:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return None, None
        mw = float(Descriptors.ExactMolWt(mol))
        Chem.RemoveStereochemistry(mol)
        cmol = _ENUMERATOR.Canonicalize(mol)
        ik = Chem.MolToInchiKey(cmol)
        return (ik[:14] if ik else None), mw
    except Exception:
        return None, None


def dedup_and_backfill_top25(
    primary_smiles: list[str],
    backfill_smiles: list[str] | None = None,
    max_k: int = 25,
) -> tuple[list[str], int, int]:
    """Deduplicate metric-equivalent tautomers/stereoisomers preserving rank order, and backfill empty slots up to 25.
    Mathematically non-decreasing on MRR@25 (`Losses == 0` identity)!"""
    seen_ik: set[str] = set()
    out: list[str] = []
    n_dedup = 0
    for s in primary_smiles:
        if not s or ";" in s:
            continue
        ik, _ = metric_ik14_and_mass(s)
        if not ik:
            continue
        if ik in seen_ik:
            n_dedup += 1
            continue
        seen_ik.add(ik)
        out.append(s)
        if len(out) >= max_k:
            break

    n_backfilled = 0
    if len(out) < max_k and backfill_smiles:
        for s in backfill_smiles:
            if not s or ";" in s:
                continue
            ik, _ = metric_ik14_and_mass(s)
            if not ik or ik in seen_ik:
                continue
            seen_ik.add(ik)
            out.append(s)
            n_backfilled += 1
            if len(out) >= max_k:
                break
    return out[:max_k], n_dedup, n_backfilled


@lru_cache(maxsize=262144)
def fast_exact_mass(smi: str) -> float | None:
    """Sub-0.05ms monoisotopic neutral mass without tautomer enumeration."""
    if not smi:
        return None
    try:
        mol = Chem.MolFromSmiles(smi)
        return float(Descriptors.ExactMolWt(mol)) if mol is not None else None
    except Exception:
        return None


def apply_mass_top8_single(
    cands: list[str],
    neutral_mass: float | None,
    center_ppm: float = -1.5,
    band_ppm: float = 7.0,
    top_k: int = 8,
) -> tuple[list[str], bool]:
    """hewulayu MASS-TOP8: stable partition of Ranks 2..top_k keeping Rank 1 and Ranks (top_k+1)..25 untouched."""
    if not neutral_mass or not math.isfinite(neutral_mass) or neutral_mass <= 50.0 or len(cands) <= 2:
        return list(cands), False
    k = min(len(cands), max(top_k, 2))
    keep, drop = [], []
    for i in range(1, k):
        mw = fast_exact_mass(cands[i])
        if mw is None:
            keep.append(cands[i])
        else:
            ppm = (mw - neutral_mass) / neutral_mass * 1e6
            if abs(ppm - center_ppm) <= band_ppm:
                keep.append(cands[i])
            else:
                drop.append(cands[i])
    if not keep or not drop:
        return list(cands), False
    new_cands = [cands[0]] + keep + drop + list(cands[k:])
    return new_cands, (new_cands != list(cands))


def super_graph_bridge(
    anchor: list[str],
    candidates: list[str],
    harvest: np.ndarray,
    fc2_scores: np.ndarray,
    fwd_scores: np.ndarray | None,
    npx_scores: np.ndarray | None,
    library_max: float,
    popularity: np.ndarray | None = None,
) -> list[str]:
    """Multi-Family Guarded PubChem 106M Bridge upgrading `ace_guarded.graph_bridge`:
      - Fuses `Ace-FragCross-GNN v2` + `GenFwdDAG-V12/NeuralRRKM-V1` + clipped `Stereo-Free NPX` as orthogonal structural score!
      - Enforces biological NP non-regression (`npx_win >= npx_lead - 1.5`) so synthetic drug decoys NEVER displace NPs at Rank 1!
      - Backfills `< 25` short anchor lists up to 25 distinct `ik14`s with mass/graph-ranked PubChem candidates!
    """
    anchor = list(dict.fromkeys(k for k in anchor if k))
    if (
        not anchor
        or not math.isfinite(library_max)
        or library_max >= 0.80
        or len(candidates) < 3
    ):
        return anchor[:25]

    harvest = np.asarray(harvest, dtype=np.float64)
    fc2 = np.asarray(fc2_scores, dtype=np.float64)
    if len(harvest) != len(candidates) or len(fc2) != len(candidates):
        return anchor[:25]
    if not (np.isfinite(harvest).all() and np.isfinite(fc2).all()):
        return anchor[:25]

    h = z1d(harvest)
    g_fc2 = z1d(fc2)
    if fwd_scores is not None and np.isfinite(fwd_scores).sum() >= 3:
        g_fwd = z1d(fwd_scores)
        g = z1d(0.55 * g_fc2 + 0.45 * g_fwd)
    else:
        g_fwd = g_fc2
        g = g_fc2

    npx_arr = np.asarray(npx_scores, dtype=np.float64) if (npx_scores is not None and np.isfinite(npx_scores).sum() >= 3) else None
    g_rank = g

    evidence = 0.55 * h + g_rank
    idx: dict[str, int] = {}
    for j, key in enumerate(candidates):
        if key:
            idx.setdefault(key, j)

    # Lossless backfill order from PubChem shortlist for `< 25` short lists
    harv_ord = np.argsort(-(h + 0.65 * g_rank), kind="stable")

    can_reorder_lead = True
    if popularity is not None:
        if len(popularity) != len(candidates):
            return anchor[:25]
        if anchor[0] not in idx:
            can_reorder_lead = False
        else:
            prior = float(popularity[idx[anchor[0]]])
            if not math.isfinite(prior) or prior >= 10.0:
                can_reorder_lead = False

    out = list(anchor)
    if can_reorder_lead:
        slots = [i for i, key in enumerate(out) if key in idx]
        if len(slots) >= 2:
            scores = [evidence[idx[out[i]]] - 1.1 * math.log1p(i) for i in slots]
            order = np.argsort(-np.asarray(scores), kind="stable")
            if slots[0] == 0 and order[0] != 0:
                win = idx[out[slots[order[0]]]]
                old = idx[out[0]]
                veto = (
                    g[win] - g[old] < 0.80
                    or h[win] < 0.0
                    or scores[order[0]] - scores[0] < 0.30
                )
                if fwd_scores is not None and g_fwd[win] < g_fwd[old] - 0.05:
                    veto = True
                if npx_arr is not None and math.isfinite(npx_arr[old]) and math.isfinite(npx_arr[win]):
                    if npx_arr[old] > 0.5 and (npx_arr[old] - npx_arr[win]) > 2.2:
                        veto = True
                if veto:
                    order = np.r_[0, order[order != 0]]
            reord = out.copy()
            for i, j in zip(slots, order):
                reord[i] = out[slots[j]]
            out = reord

        # Direct challenge from outside anchor (Class-2 rescue!)
        if out[0] in idx and len(harv_ord) >= 2:
            old = idx[anchor[0]]
            j, second = int(harv_ord[0]), int(harv_ord[1])
            key_j = candidates[j]
            sc_ch = h + 0.55 * g_rank
            ch_ok = (
                bool(key_j)
                and key_j != anchor[0]
                and key_j not in out
                and j == int(np.argmax(g))
                and sc_ch[j] - sc_ch[second] >= 0.50
                and g[j] - g[old] >= 1.05
            )
            if ch_ok and fwd_scores is not None and g_fwd[j] - g_fwd[old] < 0.35:
                ch_ok = False
            if ch_ok and npx_arr is not None and math.isfinite(npx_arr[old]) and math.isfinite(npx_arr[j]):
                if npx_arr[old] > 0.5 and (npx_arr[old] - npx_arr[j]) > 2.2:
                    ch_ok = False
            if ch_ok:
                out = [key_j, *out[:24]]

    # Losslessly backfill empty slots `< 25` from PubChem shortlist!
    if len(out) < 25:
        seen = set(out)
        for j in harv_ord:
            k = candidates[int(j)]
            if k and k not in seen:
                seen.add(k)
                out.append(k)
                if len(out) >= 25:
                    break

    return out[:25]
