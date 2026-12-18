"""Benchmark ExtLib-Mega-Clean vs taeyangg4 on val_enveda_np, Fold-0 NP strata, and test.parquet.

Measures:
  1. Hit rate, Top-1 Recall, and Top-1 Precision at cosine >= 0.80 and entropy >= 0.75 (K >= 4 / 5)
     on val_enveda_np (n=250) and val_fold0_np (n=1,000: neg_only, neg_spectra_only, na_k, pos_only).
  2. Strict Cross-Library (excluding matching ingest_lib source families) precision & recall.
  3. True-Structure-Masked False Positive Rate (FPR) audit to calibrate safe Rank-1 thresholds.
  4. Visible test.parquet (400 molecules, 1,213 spectra) CPU lookup latency & hit counts.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from numba import njit

sys.path.insert(0, "/workspace/casmi26/src")
from build_extlib_mega import CANON_ADDUCTS, norm_adduct, clean_peaks_arr

OUT_DIR = Path("/workspace/casmi26/external/extlib_mega")


@njit(cache=True)
def _cosine_and_entropy_pair(
    qmz: np.ndarray, qit: np.ndarray, lmz: np.ndarray, lit: np.ndarray, tol_da: float = 0.015
) -> Tuple[float, float, int]:
    """Compute (sqrt-cosine, flash-entropy similarity, n_matched_peaks) on sorted peak arrays.

    Both qit and lit are linear intensities normalized to max=1.0.
    """
    na = len(qmz)
    nb = len(lmz)
    if na == 0 or nb == 0:
        return 0.0, 0.0, 0

    # --- 1. Sqrt-intensity cosine (greedy two-pointer within tol_da) ---
    # Also compute Flash Entropy simultaneously on peaks >= 0.01
    norm_a = 0.0
    for i in range(na):
        norm_a += qit[i]  # sum(sqrt(it)^2) = sum(it)
    norm_b = 0.0
    for j in range(nb):
        norm_b += lit[j]
    denom = math.sqrt(norm_a * norm_b)
    if denom <= 0.0:
        return 0.0, 0.0, 0

    dot = 0.0
    matched = 0
    i = 0
    j = 0
    while i < na and j < nb:
        diff = qmz[i] - lmz[j]
        if abs(diff) <= tol_da:
            dot += math.sqrt(qit[i] * lit[j])
            matched += 1
            i += 1
            j += 1
        elif diff < 0.0:
            i += 1
        else:
            j += 1
    cos_sim = dot / denom
    if cos_sim > 1.0:
        cos_sim = 1.0

    if matched == 0:
        return cos_sim, 0.0, 0

    # --- 2. Flash Spectral Entropy similarity (Li et al. Nature Methods 2021) ---
    # Weight each spectrum if H < 3.0, normalize to probability sums, then merge
    def _weighted_probs(it_arr, n_len):
        tot = 0.0
        for k in range(n_len):
            if it_arr[k] >= 0.01:
                tot += it_arr[k]
        if tot <= 0.0:
            return np.zeros(n_len, dtype=np.float64), 0.0
        s = 0.0
        for k in range(n_len):
            if it_arr[k] >= 0.01:
                p = it_arr[k] / tot
                s -= p * math.log(p)
        out_p = np.zeros(n_len, dtype=np.float64)
        if s < 3.0:
            w = (1.0 + s) / 4.0
            wtot = 0.0
            for k in range(n_len):
                if it_arr[k] >= 0.01:
                    v = it_arr[k] ** w
                    out_p[k] = v
                    wtot += v
            s2 = 0.0
            if wtot > 0.0:
                for k in range(n_len):
                    if out_p[k] > 0.0:
                        out_p[k] /= wtot
                        s2 -= out_p[k] * math.log(out_p[k])
            return out_p, max(0.0, s2)
        else:
            for k in range(n_len):
                if it_arr[k] >= 0.01:
                    out_p[k] = it_arr[k] / tot
            return out_p, max(0.0, s)

    pa, sa = _weighted_probs(qit, na)
    pb, sb = _weighted_probs(lit, nb)

    # Merge two probability distributions (weights 0.5 each)
    sab = 0.0
    i = 0
    j = 0
    while i < na and j < nb:
        if pa[i] <= 0.0:
            i += 1
            continue
        if pb[j] <= 0.0:
            j += 1
            continue
        diff = qmz[i] - lmz[j]
        if abs(diff) <= tol_da:
            pm = 0.5 * (pa[i] + pb[j])
            sab -= pm * math.log(pm)
            i += 1
            j += 1
        elif diff < 0.0:
            pm = 0.5 * pa[i]
            sab -= pm * math.log(pm)
            i += 1
        else:
            pm = 0.5 * pb[j]
            sab -= pm * math.log(pm)
            j += 1
    while i < na:
        if pa[i] > 0.0:
            pm = 0.5 * pa[i]
            sab -= pm * math.log(pm)
        i += 1
    while j < nb:
        if pb[j] > 0.0:
            pm = 0.5 * pb[j]
            sab -= pm * math.log(pm)
        j += 1

    ent_sim = 1.0 - (2.0 * sab - sa - sb) / math.log(4.0)
    if ent_sim < 0.0:
        ent_sim = 0.0
    elif ent_sim > 1.0:
        ent_sim = 1.0
    return cos_sim, ent_sim, matched


@njit(cache=True)
def search_window_csr(
    qmz: np.ndarray,
    qit: np.ndarray,
    lo: int,
    hi: int,
    off: np.ndarray,
    lmz_all: np.ndarray,
    lit_all: np.ndarray,
    allow_mask: np.ndarray,
    tol_da: float = 0.015,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = hi - lo
    cos_out = np.zeros(n, dtype=np.float32)
    ent_out = np.zeros(n, dtype=np.float32)
    k_out = np.zeros(n, dtype=np.int16)
    for idx in range(n):
        row = lo + idx
        if not allow_mask[row]:
            continue
        a = off[row]
        b = off[row + 1]
        c, e, k = _cosine_and_entropy_pair(qmz, qit, lmz_all[a:b], lit_all[a:b], tol_da)
        cos_out[idx] = c
        ent_out[idx] = e
        k_out[idx] = k
    return cos_out, ent_out, k_out


class CSRSpectralIndex:
    def __init__(self, name: str, meta: pd.DataFrame, off: np.ndarray, mz: np.ndarray, it: np.ndarray):
        self.name = name
        self.meta = meta
        self.off = off.astype(np.int64, copy=False)
        self.mz = mz.astype(np.float64, copy=False)
        self.it = it.astype(np.float64, copy=False)
        self.pol = meta["polarity"].to_numpy(dtype=np.int8)
        self.mass = meta["exact_mass"].to_numpy(dtype=np.float64)
        self.ik14 = meta["canon_ik14"].to_numpy()
        self.source_lib = meta["source_lib"].astype(str).to_numpy() if "source_lib" in meta.columns else np.full(len(meta), name)
        # Partition indices for pol == -1 and pol == +1 (sorted by polarity, exact_mass)
        self.neg_end = int(np.searchsorted(self.pol, 0, side="left"))
        self.pos_start = self.neg_end
        self.neg_mass = self.mass[: self.neg_end]
        self.pos_mass = self.mass[self.pos_start :]
        self.allow_all = np.ones(len(meta), dtype=np.bool_)

    def query_molecule(
        self,
        spectra: List[Tuple[int, float, np.ndarray, np.ndarray]],
        ppm_lo: float = 12.0,
        ppm_hi: float = 12.0,
        tol_da: float = 0.015,
        allow_mask: Optional[np.ndarray] = None,
        min_peaks: int = 4,
    ) -> dict:
        mask = self.allow_all if allow_mask is None else allow_mask
        best_cos = -1.0
        best_cos_ik = None
        best_cos_k = 0
        best_cos_src = None
        best_ent = -1.0
        best_ent_ik = None
        best_ent_k = 0
        best_ent_src = None
        n_candidates = 0

        for pol, nm, qmz, qit in spectra:
            if pol == -1:
                arr_m = self.neg_mass
                base = 0
            else:
                arr_m = self.pos_mass
                base = self.pos_start
            if len(arr_m) == 0:
                continue
            lo = int(np.searchsorted(arr_m, nm * (1.0 - ppm_lo * 1e-6), side="left")) + base
            hi = int(np.searchsorted(arr_m, nm * (1.0 + ppm_hi * 1e-6), side="right")) + base
            if hi <= lo:
                continue
            n_candidates += hi - lo
            cs, es, ks = search_window_csr(qmz, qit, lo, hi, self.off, self.mz, self.it, mask, tol_da)
            for idx in range(hi - lo):
                k = int(ks[idx])
                if k < min_peaks:
                    continue
                row = lo + idx
                c = float(cs[idx])
                if c > best_cos:
                    best_cos = c
                    best_cos_ik = str(self.ik14[row])
                    best_cos_k = k
                    best_cos_src = str(self.source_lib[row])
                e = float(es[idx])
                if e > best_ent:
                    best_ent = e
                    best_ent_ik = str(self.ik14[row])
                    best_ent_k = k
                    best_ent_src = str(self.source_lib[row])

        return dict(
            best_cos=best_cos, best_cos_ik=best_cos_ik, best_cos_k=best_cos_k, best_cos_src=best_cos_src,
            best_ent=best_ent, best_ent_ik=best_ent_ik, best_ent_k=best_ent_k, best_ent_src=best_ent_src,
            n_candidates=n_candidates,
        )


def build_taeyangg4_index(mega_meta: pd.DataFrame) -> CSRSpectralIndex:
    """Build CSR index for taeyangg4 (baseline ExtLib in sanpier-0531) in <5 seconds.

    Uses inferred neutral mass from (precursor_mz, adduct) and stores raw normalized_smiles
    as temporary key; canonicalizes on-the-fly for matched hits (100% exact metric parity).
    """
    t4_dir = Path("/workspace/casmi26/external/kaggle_assets/taeyangg4_casmi26-extlib-gnps-full")
    meta = pd.read_parquet(t4_dir / "ext_meta.parquet")
    ext_mz = np.load(t4_dir / "ext_mz.npy", mmap_mode="r")
    ext_in = np.load(t4_dir / "ext_in.npy", mmap_mode="r")

    rows = []
    mzs_list = []
    its_list = []
    for idx, r in enumerate(meta.itertuples(index=False)):
        ad = norm_adduct(r.adduct)
        if ad is None or ad not in CANON_ADDUCTS:
            continue
        n_m, z_abs, delta, pol = CANON_ADDUCTS[ad]
        pmz = float(r.precursor_mz)
        if not math.isfinite(pmz) or pmz <= 0:
            continue
        nm = (pmz * z_abs - delta) / n_m
        mz_r = ext_mz[idx]
        in_r = ext_in[idx]
        nz = mz_r > 0
        if int(nz.sum()) < 3:
            continue
        mz_c = mz_r[nz].astype(np.float64)
        it_c = (in_r[nz].astype(np.float64)) ** 2  # undo sqrt stored by taeyangg4
        mx = float(it_c.max())
        if mx <= 0:
            continue
        it_c /= mx
        o = np.argsort(mz_c)
        rows.append((str(r.normalized_smiles or ""), nm, pol, str(r.source_library or "")))
        mzs_list.append(mz_c[o].astype(np.float32))
        its_list.append(it_c[o].astype(np.float16))

    df = pd.DataFrame(rows, columns=["canon_ik14", "exact_mass", "polarity", "source_lib"])
    order = np.lexsort((df["exact_mass"].to_numpy(), df["polarity"].to_numpy()))
    df = df.iloc[order].reset_index(drop=True)
    mzs_sorted = [mzs_list[i] for i in order]
    its_sorted = [its_list[i] for i in order]
    off = np.zeros(len(df) + 1, dtype=np.int64)
    for i, a in enumerate(mzs_sorted):
        off[i + 1] = off[i] + len(a)
    mz_all = np.concatenate(mzs_sorted)
    it_all = np.concatenate(its_sorted)
    idx_obj = CSRSpectralIndex("taeyangg4", df, off, mz_all, it_all)
    idx_obj.keys_are_smiles = True
    return idx_obj


def prepare_queries(spec_df: pd.DataFrame, polarity_filter: Optional[int] = None) -> Dict[str, List[Tuple[int, float, np.ndarray, np.ndarray]]]:
    """Group spectra by molecule_id into list of (polarity, inferred_neutral_mass, mz, it)."""
    qmap: Dict[str, List[Tuple[int, float, np.ndarray, np.ndarray]]] = {}
    for r in spec_df.itertuples(index=False):
        ad = norm_adduct(r.adduct)
        if ad is None or ad not in CANON_ADDUCTS:
            continue
        n_m, z_abs, delta, pol = CANON_ADDUCTS[ad]
        if polarity_filter is not None and pol != polarity_filter:
            continue
        pmz = float(r.precursor_mz)
        nm = (pmz * z_abs - delta) / n_m
        cleaned = clean_peaks_arr(r.ms2_mzs, r.ms2_normalized_intensities, pmz)
        if cleaned is None:
            continue
        qmap.setdefault(str(r.molecule_id), []).append(
            (pol, nm, cleaned[0].astype(np.float64), cleaned[1].astype(np.float64))
        )
    return qmap


def eval_set(
    idx: CSRSpectralIndex,
    qmap: Dict[str, List[Tuple[int, float, np.ndarray, np.ndarray]]],
    gt_map: Dict[str, str],
    mol_ids: List[str],
    *,
    exclude_source_fn=None,
    mask_self_ik14: bool = False,
    cos_tau: float = 0.80,
    ent_tau: float = 0.75,
    min_peaks: int = 4,
) -> dict:
    n = len(mol_ids)
    cos_hits = cos_tp = 0
    ent_hits = ent_tp = 0
    hyb_hits = hyb_tp = 0
    keys_are_smiles = getattr(idx, "keys_are_smiles", False)
    _canon_cache: Dict[str, Optional[str]] = {}
    if keys_are_smiles:
        from metric import canonicalize_smiles_to_ik14

        def _to_ik(val):
            if val is None:
                return None
            if val not in _canon_cache:
                _canon_cache[val] = canonicalize_smiles_to_ik14(val)[0]
            return _canon_cache[val]
    else:
        def _to_ik(val):
            return val

    for mid in mol_ids:
        specs = qmap.get(mid, [])
        if not specs:
            continue
        true_ik = gt_map[mid]
        allow = None
        if exclude_source_fn is not None or mask_self_ik14:
            allow = idx.allow_all.copy()
            if exclude_source_fn is not None:
                allow &= exclude_source_fn(mid)
            if mask_self_ik14:
                allow &= (idx.ik14 != true_ik)
        res = idx.query_molecule(specs, allow_mask=allow, min_peaks=min_peaks)
        c_hit = res["best_cos"] >= cos_tau
        e_hit = res["best_ent"] >= ent_tau
        if c_hit:
            cos_hits += 1
            if _to_ik(res["best_cos_ik"]) == true_ik:
                cos_tp += 1
        if e_hit:
            ent_hits += 1
            if _to_ik(res["best_ent_ik"]) == true_ik:
                ent_tp += 1
        if c_hit or e_hit:
            hyb_hits += 1
            pred = _to_ik(res["best_cos_ik"]) if c_hit else _to_ik(res["best_ent_ik"])
            if pred == true_ik:
                hyb_tp += 1
    return dict(
        n=n,
        cos_hits=cos_hits, cos_tp=cos_tp,
        cos_recall=round(cos_tp / max(1, n), 4),
        cos_prec=round(cos_tp / max(1, cos_hits), 4) if cos_hits else None,
        ent_hits=ent_hits, ent_tp=ent_tp,
        ent_recall=round(ent_tp / max(1, n), 4),
        ent_prec=round(ent_tp / max(1, ent_hits), 4) if ent_hits else None,
        hyb_hits=hyb_hits, hyb_tp=hyb_tp,
        hyb_recall=round(hyb_tp / max(1, n), 4),
        hyb_prec=round(hyb_tp / max(1, hyb_hits), 4) if hyb_hits else None,
    )


def main() -> None:
    t0 = time.time()
    print("=== Loading ExtLib-Mega-Clean & taeyangg4 indices ===", flush=True)
    mega_meta = pd.read_parquet(OUT_DIR / "extlib_mega_meta.parquet")
    npz = np.load(OUT_DIR / "extlib_mega_index.npz")
    mega_idx = CSRSpectralIndex("ExtLib-Mega-Clean", mega_meta, npz["off"], npz["mz"], npz["it"])
    t4_idx = build_taeyangg4_index(mega_meta)

    # Warm up Numba JIT
    _ = _cosine_and_entropy_pair(np.array([100.0, 150.0]), np.array([1.0, 0.5]), np.array([100.0, 150.0]), np.array([1.0, 0.5]))
    print(f"Indices loaded & JIT warmed in {time.time()-t0:.1f}s", flush=True)

    # Source-family masks for strict cross-library audit on val_fold0_np
    src_lower = np.char.lower(mega_idx.source_lib.astype(str))
    is_msnlib = np.array(["msnlib" in s for s in src_lower], dtype=np.bool_)
    is_gnps = np.array([("gnps" in s or "multiplex" in s) for s in src_lower], dtype=np.bool_)
    is_mb = np.array([("massbank" in s or "samartalwar" in s) for s in src_lower], dtype=np.bool_)
    is_riken = np.array(["riken" in s for s in src_lower], dtype=np.bool_)
    is_mona = np.array(["mona" in s for s in src_lower], dtype=np.bool_)
    is_msdial = np.array(["ms-dial" in s or "msdial" in s for s in src_lower], dtype=np.bool_)

    results: dict = {}

    # 1. val_enveda_np (n=250, timsTOF Bruker NP!)
    print("\n--- Benchmark 1: val_enveda_np (n=250) ---", flush=True)
    ve_spec = pd.read_parquet("/workspace/casmi26/data/cv_benchmark/val_enveda_np.parquet")
    ve_gt = pd.read_parquet("/workspace/casmi26/data/cv_benchmark/val_enveda_np_gt.parquet")
    ve_gt_map = dict(zip(ve_gt["molecule_id"].astype(str), ve_gt["canon_ik14"].astype(str)))
    ve_mols = ve_gt["molecule_id"].astype(str).tolist()
    ve_q_all = prepare_queries(ve_spec)
    ve_q_neg = prepare_queries(ve_spec, polarity_filter=-1)
    ve_neg_mols = [m for m in ve_mols if m in ve_q_neg]

    results["val_enveda_np"] = {
        "all_spectra_n250": {
            "taeyangg4": eval_set(t4_idx, ve_q_all, ve_gt_map, ve_mols),
            "extlib_mega": eval_set(mega_idx, ve_q_all, ve_gt_map, ve_mols),
            "extlib_mega_k5": eval_set(mega_idx, ve_q_all, ve_gt_map, ve_mols, min_peaks=5),
            "extlib_mega_fpr_masked_self": eval_set(mega_idx, ve_q_all, ve_gt_map, ve_mols, mask_self_ik14=True),
            "extlib_mega_fpr_masked_self_k5": eval_set(mega_idx, ve_q_all, ve_gt_map, ve_mols, mask_self_ik14=True, min_peaks=5),
        },
        "neg_spectra_only_n148": {
            "taeyangg4": eval_set(t4_idx, ve_q_neg, ve_gt_map, ve_neg_mols),
            "extlib_mega": eval_set(mega_idx, ve_q_neg, ve_gt_map, ve_neg_mols),
            "extlib_mega_fpr_masked_self": eval_set(mega_idx, ve_q_neg, ve_gt_map, ve_neg_mols, mask_self_ik14=True),
        },
    }
    print(json.dumps(results["val_enveda_np"], indent=2), flush=True)

    # 2. val_fold0_np (n=1,000: neg_np / na_k / pos_np)
    print("\n--- Benchmark 2: val_fold0_np (n=1,000) ---", flush=True)
    v0_spec = pd.read_parquet("/workspace/casmi26/data/cv_benchmark/val_fold0_np.parquet")
    v0_gt = pd.read_parquet("/workspace/casmi26/data/cv_benchmark/val_fold0_np_gt.parquet")
    v0_gt_map = dict(zip(v0_gt["molecule_id"].astype(str), v0_gt["canon_ik14"].astype(str)))
    v0_libs = dict(zip(v0_gt["molecule_id"].astype(str), v0_gt["ingest_libs"].astype(str)))
    v0_q_all = prepare_queries(v0_spec)
    v0_q_neg = prepare_queries(v0_spec, polarity_filter=-1)

    has_nak = set(v0_spec.loc[v0_spec["adduct"].isin(["[M+Na]+", "[M+K]+"]), "molecule_id"].astype(str))
    mols_all = v0_gt["molecule_id"].astype(str).tolist()
    mols_neg_only = v0_gt.loc[v0_gt["mode_group"] == "neg_only", "molecule_id"].astype(str).tolist()
    mols_has_neg = [m for m in mols_all if m in v0_q_neg]
    mols_nak = [m for m in mols_all if m in has_nak]
    mols_pos_only = v0_gt.loc[v0_gt["mode_group"] == "pos_only", "molecule_id"].astype(str).tolist()

    def cross_lib_mask(mid: str) -> np.ndarray:
        libs = v0_libs.get(mid, "").lower()
        ok = np.ones(len(mega_idx.meta), dtype=np.bool_)
        if "pluskal" in libs:
            ok &= ~is_msnlib
        if "gnps" in libs:
            ok &= ~is_gnps
        if "massbank" in libs:
            ok &= ~is_mb
        if "riken" in libs:
            ok &= ~is_riken
        if "mona" in libs:
            ok &= ~is_mona
        if "msdial" in libs:
            ok &= ~is_msdial
        return ok

    results["val_fold0_np"] = {}
    for sname, smols, qdict in [
        ("all_n1000", mols_all, v0_q_all),
        ("neg_only_n100", mols_neg_only, v0_q_all),
        ("neg_spectra_only_n450", mols_has_neg, v0_q_neg),
        ("na_k_n133", mols_nak, v0_q_all),
        ("pos_only_n550", mols_pos_only, v0_q_all),
    ]:
        results["val_fold0_np"][sname] = {
            "taeyangg4": eval_set(t4_idx, qdict, v0_gt_map, smols),
            "extlib_mega_full": eval_set(mega_idx, qdict, v0_gt_map, smols),
            "extlib_mega_cross_lib": eval_set(mega_idx, qdict, v0_gt_map, smols, exclude_source_fn=cross_lib_mask),
            "extlib_mega_fpr_masked_self": eval_set(mega_idx, qdict, v0_gt_map, smols, mask_self_ik14=True),
        }
    print(json.dumps(results["val_fold0_np"], indent=2), flush=True)

    # 3. Visible test.parquet (400 molecules, 1,213 spectra) latency & hit rate
    print("\n--- Benchmark 3: Visible test.parquet (400 molecules) CPU Latency ---", flush=True)
    te = pd.read_parquet("/workspace/casmi26/data/test.parquet")
    te_q = prepare_queries(te)
    te_mols = sorted(te_q.keys())
    t_s = time.time()
    cos_h = ent_h = hyb_h = neg_h = 0
    total_cands = 0
    for mid in te_mols:
        res = mega_idx.query_molecule(te_q[mid], min_peaks=4)
        total_cands += res["n_candidates"]
        c = res["best_cos"] >= 0.80
        e = res["best_ent"] >= 0.75
        if c:
            cos_h += 1
        if e:
            ent_h += 1
        if c or e:
            hyb_h += 1
    dt_te = time.time() - t_s

    # Also test negative-only spectra in test.parquet
    te_q_neg = prepare_queries(te, polarity_filter=-1)
    for mid in te_q_neg:
        res = mega_idx.query_molecule(te_q_neg[mid], min_peaks=4)
        if res["best_cos"] >= 0.80 or res["best_ent"] >= 0.75:
            neg_h += 1

    # Compare vs taeyangg4 on test.parquet
    t_t4 = time.time()
    t4_cos_h = t4_ent_h = t4_hyb_h = t4_neg_h = 0
    for mid in te_mols:
        res = t4_idx.query_molecule(te_q[mid], min_peaks=4)
        if res["best_cos"] >= 0.80: t4_cos_h += 1
        if res["best_ent"] >= 0.75: t4_ent_h += 1
        if res["best_cos"] >= 0.80 or res["best_ent"] >= 0.75: t4_hyb_h += 1
    dt_t4 = time.time() - t_t4
    for mid in te_q_neg:
        res = t4_idx.query_molecule(te_q_neg[mid], min_peaks=4)
        if res["best_cos"] >= 0.80 or res["best_ent"] >= 0.75: t4_neg_h += 1

    results["test_visible_400"] = {
        "n_molecules": len(te_mols),
        "n_neg_molecules": len(te_q_neg),
        "extlib_mega": {
            "cpu_seconds": round(dt_te, 3),
            "avg_candidates_per_mol": round(total_cands / max(1, len(te_mols)), 1),
            "cos_080_hits": cos_h,
            "ent_075_hits": ent_h,
            "hyb_hits": hyb_h,
            "neg_spectra_hyb_hits": neg_h,
        },
        "taeyangg4": {
            "cpu_seconds": round(dt_t4, 3),
            "cos_080_hits": t4_cos_h,
            "ent_075_hits": t4_ent_h,
            "hyb_hits": t4_hyb_h,
            "neg_spectra_hyb_hits": t4_neg_h,
        },
    }
    print(json.dumps(results["test_visible_400"], indent=2), flush=True)

    (OUT_DIR / "benchmark_results.json").write_text(json.dumps(results, indent=2))
    print(f"\nSaved benchmark results to {OUT_DIR / 'benchmark_results.json'} (total {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
