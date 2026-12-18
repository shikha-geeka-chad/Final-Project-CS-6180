#!/usr/bin/env python3
"""Build & cache leak-free OOF score tables across ALL 7 model families + ExtLib-Mega-Clean + FPNet.

STRICTLY CPU-ONLY (CUDA_VISIBLE_DEVICES="", 16 threads).

Produces 3 aligned Parquet tables in /workspace/casmi26/checkpoints/meta_ranker/:
  1. oof_panel_10way_fold0.parquet  (1,041 mols, 7,619 cand rows: neg_np=350, na_k=200, pos_np=250, val_enveda_np=241)
       - 4 Forward/Isomer paradigms (Fold 0): GLACIER-PosNeg, ICEBERG 2.1-PosNeg, IsomerCross-Pro, FIORA-PosNeg (ent/cos/hyb)
       - 3 Inverse-FP families (Fold 0): Spec2FP-Pro, DreaMS-FP-Pro v2, UltraMS-FP-Pro (ll/cos/fused)
       - FPNet (val_enveda_np): fold0_full (leak-free) & ab_full (sanpier anchor)
       - ExtLib-Mega-Clean (strict cross-library AND masked-self)
       - Catalog & RDKit molecular features
  2. oof_val_enveda_np_full.parquet (250 mols, 21,497 cand rows: full +-10 ppm candidate pool)
       - FPNet (fold0_full & ab_full), Spec2FP-Pro, DreaMS-FP-Pro v2, UltraMS-FP-Pro
       - ExtLib-Mega-Clean (cross-instrument AND masked-self)
       - Catalog & RDKit molecular features
  3. oof_5fold_invfp.parquet        (7,500 mols: val_fold{0..4}_np 5,000 + val_fold{0..4}_timstof 2,500; 786,447 rows)
       - Spec2FP-Pro (5 folds), DreaMS-FP-Pro v2 (folds 0..2), UltraMS-FP-Pro (fold 0)
       - ExtLib-Mega-Clean (strict cross-library)
       - Catalog & leak-free OOF membership priors
"""

from __future__ import annotations

import inspect
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "16")
os.environ.setdefault("MKL_NUM_THREADS", "16")
os.environ.setdefault("POLARS_MAX_THREADS", "16")

import numpy as np
import pandas as pd
import polars as pl
import torch
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Descriptors, QED, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")
torch.set_num_threads(16)
assert not torch.cuda.is_available(), "CUDA MUST BE DISABLED for CPU-only meta-ranker build!"

sys.path.insert(0, "/workspace/casmi26/src")
sys.path.insert(0, "/workspace/casmi26/src/models")

import cv_eval
from benchmark_extlib_mega import CSRSpectralIndex, _cosine_and_entropy_pair, search_window_csr
from build_extlib_mega import CANON_ADDUCTS, clean_peaks_arr, norm_adduct
from build_fingerprints import FP_PACKED_BYTES, compute_fp_packed
from fp_10226_spec import compute_fp_10226_batch, load_fp_bits, unpack_fp_10226
from pack_spectra import (
    ADDUCT_ALIASES,
    ADDUCT_TO_ID,
    MAX_PEAKS,
    PRECURSOR_MZ_MARGIN,
    REL_INT_FLOOR,
    normalize_adduct,
    preprocess_spectrum_peaks,
)
from train_dreams_fp import DreaMSFPPro
from train_spec2fp_pro import (
    BENCH_DIR,
    CATALOG_PATH,
    ENVEDA180_LIB_ID,
    FORMULA_DIM,
    NP_VAL_LIB_IDS,
    PACKED_DIR,
    SEED,
    PackedDataStore,
    Spec2FPPro,
    _select_foldk_split,
    _zscore_np,
    build_adduct_tables,
    featurize_formulas,
)
from train_ultrams_fp import UltraMSFPPro

OUT_DIR = Path("/workspace/casmi26/checkpoints/meta_ranker")
OUT_DIR.mkdir(parents=True, exist_ok=True)

EXTLIB_DIR = Path("/workspace/casmi26/external/extlib_mega")
PANEL_LOGITS_PATH = EXTLIB_DIR / "meta_10226" / "panel_logits.npz"
CAND_FP10226_PATH = Path("/workspace/casmi26/data/cv_benchmark/cand_fp10226_packed.npy")

# Extra adduct aliases used by glacier/iceberg/fiora panel cache
EXTRA_ADDUCT_MAP = {
    "[M+CHO2]-": "[M+CH2O2-H]-",
    "[M-H4O2+H]+": "[M-2H2O+H]+",
}

INST_NAME_TO_ID = {
    "timsTOF": 1,
    "Orbitrap": 2,
    "QTOF": 3,
    "QFT/FTICR": 4,
}


def map_panel_adduct_id(ad: str) -> tuple[int, int]:
    ad_norm = EXTRA_ADDUCT_MAP.get(ad, ad)
    ad_norm = normalize_adduct(ad_norm)
    aid = ADDUCT_TO_ID.get(ad_norm, 0)
    pol = 0 if ad_norm.endswith("-") else 1
    return aid, pol


def load_extlib_index_and_masks() -> tuple[CSRSpectralIndex, dict[str, np.ndarray]]:
    t0 = time.time()
    mega_meta = pd.read_parquet(EXTLIB_DIR / "extlib_mega_meta.parquet")
    npz = np.load(EXTLIB_DIR / "extlib_mega_index.npz")
    idx = CSRSpectralIndex("ExtLib-Mega-Clean", mega_meta, npz["off"], npz["mz"], npz["it"])
    # Warm up Numba JIT
    _ = _cosine_and_entropy_pair(
        np.array([100.0, 150.0]), np.array([1.0, 0.5]),
        np.array([100.0, 150.0]), np.array([1.0, 0.5]),
    )
    src_lower = [str(s).lower() for s in idx.source_lib]
    bun_lower = [str(s).lower() for s in mega_meta["source_bundle"].tolist()]
    src_masks = {
        "pluskal": np.array(["msnlib" in s for s in src_lower], dtype=np.bool_),
        "gnps": np.array([("gnps" in s or "multiplex" in s or "gnps" in b) for s, b in zip(src_lower, bun_lower)], dtype=np.bool_),
        "massbank": np.array([("massbank" in s or "samartalwar" in s or "massbank" in b) for s, b in zip(src_lower, bun_lower)], dtype=np.bool_),
        "riken": np.array(["riken" in s for s in src_lower], dtype=np.bool_),
        "mona": np.array(["mona" in s for s in src_lower], dtype=np.bool_),
        "msdial": np.array([("ms-dial" in s or "msdial" in s) for s in src_lower], dtype=np.bool_),
        "spectraverse": np.array([("spectraverse" in s or "spectraverse" in b) for s, b in zip(src_lower, bun_lower)], dtype=np.bool_),
    }
    print(f"[extlib] Loaded ExtLib-Mega-Clean ({len(mega_meta):,} spectra) in {time.time() - t0:.1f}s", flush=True)
    return idx, src_masks


_ALLOW_MASK_CACHE: dict[str, np.ndarray | None] = {}


def build_cross_lib_allow_mask(
    libs_str: str,
    n_lib: int,
    src_masks: dict[str, np.ndarray],
) -> np.ndarray | None:
    libs = (libs_str or "").lower()
    if libs in _ALLOW_MASK_CACHE:
        return _ALLOW_MASK_CACHE[libs]
    if not libs or libs in ("enveda-np-examples", "enveda-180", "drug_plus", "masaryk"):
        _ALLOW_MASK_CACHE[libs] = None
        return None  # already 100% cross-library / cross-instrument!
    ok = np.ones(n_lib, dtype=np.bool_)
    changed = False
    for key, mask in src_masks.items():
        if key in libs:
            ok &= ~mask
            changed = True
    res = ok if changed else None
    _ALLOW_MASK_CACHE[libs] = res
    return res


def _finalize_extlib_dicts(
    cand_iks: list[str],
    best_ent: dict[str, float],
    best_ent_k5: dict[str, float],
    best_cos: dict[str, float],
    best_k: dict[str, int],
    best_pol_mask: dict[str, int],
) -> dict[str, np.ndarray]:
    n_c = len(cand_iks)
    top1_ik, top1_e, top1_k = None, 0.0, 0
    top2_e = 0.0
    for ik, e in best_ent.items():
        if e > top1_e:
            top2_e = top1_e
            top1_e = e
            top1_ik = ik
            top1_k = best_k.get(ik, 0)
        elif e > top2_e:
            top2_e = e

    out_ent = np.zeros(n_c, dtype=np.float32)
    out_ent_k5 = np.zeros(n_c, dtype=np.float32)
    out_cos = np.zeros(n_c, dtype=np.float32)
    out_k = np.zeros(n_c, dtype=np.int16)
    out_margin = np.zeros(n_c, dtype=np.float32)
    out_is_top1 = np.zeros(n_c, dtype=np.int8)
    out_band1 = np.zeros(n_c, dtype=np.int8)
    out_band2 = np.zeros(n_c, dtype=np.int8)
    out_pol_match = np.zeros(n_c, dtype=np.int8)
    mol_max_ent = np.full(n_c, top1_e, dtype=np.float32)
    mol_max_k = np.full(n_c, top1_k, dtype=np.int16)

    for j, ik in enumerate(cand_iks):
        e = best_ent.get(ik, 0.0)
        e5 = best_ent_k5.get(ik, 0.0)
        c = best_cos.get(ik, 0.0)
        k = best_k.get(ik, 0)
        out_ent[j] = e
        out_ent_k5[j] = e5
        out_cos[j] = c
        out_k[j] = k
        out_pol_match[j] = best_pol_mask.get(ik, 0)
        if top1_e > 0.0:
            if ik == top1_ik:
                out_margin[j] = top1_e - top2_e
                out_is_top1[j] = 1
            else:
                out_margin[j] = e - top1_e
        if e5 >= 0.92:
            out_band1[j] = 1
        elif 0.75 <= e < 0.92 and k >= 4:
            out_band2[j] = 1

    return {
        "ent": out_ent,
        "ent_k5": out_ent_k5,
        "cos": out_cos,
        "k": out_k,
        "margin": out_margin,
        "is_top1": out_is_top1,
        "band1": out_band1,
        "band2": out_band2,
        "pol_match": out_pol_match,
        "mol_max_ent": mol_max_ent,
        "mol_max_k": mol_max_k,
    }


def query_extlib_per_candidate(
    idx: CSRSpectralIndex,
    spectra: list[tuple[int, float, np.ndarray, np.ndarray]],
    cand_iks: list[str],
    *,
    allow_mask: np.ndarray | None = None,
    true_ik_for_masked: str | None = None,
    ppm_lo: float = 12.0,
    ppm_hi: float = 12.0,
    tol_da: float = 0.015,
) -> dict[str, np.ndarray] | tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Return exact per-candidate ExtLib-Mega-Clean features in a SINGLE pass.
    If true_ik_for_masked is provided, returns (full_xlib_dict, masked_self_dict).
    """
    mask = idx.allow_all if allow_mask is None else allow_mask

    best_ent: dict[str, float] = {}
    best_ent_k5: dict[str, float] = {}
    best_cos: dict[str, float] = {}
    best_k: dict[str, int] = {}
    best_pol_mask: dict[str, int] = {}

    for pol, nm, qmz, qit in spectra:
        if pol == -1:
            arr_m = idx.neg_mass
            base = 0
            pbit = 1
        else:
            arr_m = idx.pos_mass
            base = idx.pos_start
            pbit = 2
        if len(arr_m) == 0:
            continue
        lo = int(np.searchsorted(arr_m, nm * (1.0 - ppm_lo * 1e-6), side="left")) + base
        hi = int(np.searchsorted(arr_m, nm * (1.0 + ppm_hi * 1e-6), side="right")) + base
        if hi <= lo:
            continue
        cs, es, ks = search_window_csr(qmz, qit, lo, hi, idx.off, idx.mz, idx.it, mask, tol_da)
        for i in range(hi - lo):
            k = int(ks[i])
            if k < 4:
                continue
            row = lo + i
            ik = str(idx.ik14[row])
            e = float(es[i])
            c = float(cs[i])
            if e > best_ent.get(ik, -1.0):
                best_ent[ik] = e
                best_k[ik] = k
            if k >= 5 and e > best_ent_k5.get(ik, -1.0):
                best_ent_k5[ik] = e
            if c > best_cos.get(ik, -1.0):
                best_cos[ik] = c
            best_pol_mask[ik] = best_pol_mask.get(ik, 0) | pbit

    full_res = _finalize_extlib_dicts(cand_iks, best_ent, best_ent_k5, best_cos, best_k, best_pol_mask)
    if true_ik_for_masked is None:
        return full_res

    ms_ent = {k: v for k, v in best_ent.items() if k != true_ik_for_masked}
    ms_ent5 = {k: v for k, v in best_ent_k5.items() if k != true_ik_for_masked}
    ms_cos = {k: v for k, v in best_cos.items() if k != true_ik_for_masked}
    ms_k = {k: v for k, v in best_k.items() if k != true_ik_for_masked}
    ms_pol = {k: v for k, v in best_pol_mask.items() if k != true_ik_for_masked}
    ms_res = _finalize_extlib_dicts(cand_iks, ms_ent, ms_ent5, ms_cos, ms_k, ms_pol)
    return full_res, ms_res


def compute_rdkit_desc_cache(smiles_list: list[str]) -> dict[str, tuple[int, int, float, float, float]]:
    """Compute (num_heavy_atoms, num_rings, clogp, qed, exact_mass) per unique SMILES."""
    uniq = list(dict.fromkeys(smiles_list))
    out: dict[str, tuple[int, int, float, float, float]] = {}
    for smi in uniq:
        mol = Chem.MolFromSmiles(smi) if smi else None
        if mol is None:
            out[smi] = (0, 0, 0.0, 0.0, 0.0)
        else:
            try:
                q = float(QED.qed(mol))
            except Exception:
                q = 0.0
            out[smi] = (
                int(mol.GetNumHeavyAtoms()),
                int(rdMolDescriptors.CalcNumRings(mol)),
                float(Crippen.MolLogP(mol)),
                q,
                float(Descriptors.ExactMolWt(mol)),
            )
    return out


def instantiate_inv_model(ckpt_path: str, cls: Any, adduct_tables: tuple) -> Any:
    adduct_mult, adduct_off, adduct_chg, adduct_vocab_size = adduct_tables
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = ck["config"]
    sig = set(inspect.signature(cls.__init__).parameters.keys())
    kw = dict(
        adduct_vocab_size=adduct_vocab_size,
        adduct_mult=adduct_mult,
        adduct_off=adduct_off,
        adduct_chg=adduct_chg,
    )
    for k, v in cfg.items():
        if k in sig and k not in kw:
            kw[k] = v
    for k in ("dropout", "backbone_dropout"):
        if k in sig:
            kw[k] = 0.0
    if "use_grad_checkpoint" in sig:
        kw["use_grad_checkpoint"] = False
    m = cls(**kw)
    m.load_state_dict(ck["state_dict"], strict=True)
    m.eval()
    return m


def build_panel_spec_batch(groups: list[tuple]) -> dict[str, Any]:
    """Pack data_cache_fold0 panel group spectra into exact Spec2FP/DreaMS/UltraMS tensor dict."""
    peak_mzs, peak_ints, n_peaks = [], [], []
    prec_mzs, adduct_ids, pols = [], [], []
    ce_evs, ce_merged, ce_mins, ce_maxs, inst_ids, bp_logs = [], [], [], [], [], []
    bag_mol, bag_slot = [], []
    max_bag = 1

    for m_idx, (gid, form, recs, cands) in enumerate(groups):
        if len(recs) > max_bag:
            max_bag = len(recs)
        for slot_i, rec in enumerate(recs):
            _, _, _, _, ad, ce, instr, prec, peaks, _ = rec
            mzs = peaks[:, 0].astype(np.float64)
            its = peaks[:, 1].astype(np.float64)
            pmz = float(prec)
            p_mz, p_it, npk = preprocess_spectrum_peaks(mzs, its, pmz, MAX_PEAKS, PRECURSOR_MZ_MARGIN, REL_INT_FLOOR)
            aid, pol = map_panel_adduct_id(str(ad))
            ce_f = float(ce) if (ce is not None and math.isfinite(float(ce)) and float(ce) >= 0) else -1.0
            iid = INST_NAME_TO_ID.get(str(instr), 0)

            peak_mzs.append(p_mz)
            peak_ints.append(p_it)
            n_peaks.append(npk)
            prec_mzs.append(pmz)
            adduct_ids.append(aid)
            pols.append(pol)
            ce_evs.append(ce_f)
            ce_merged.append(0)
            ce_mins.append(ce_f)
            ce_maxs.append(ce_f)
            inst_ids.append(iid)
            bp_logs.append(-1.0)
            bag_mol.append(m_idx)
            bag_slot.append(slot_i)

    return {
        "peak_mz": torch.from_numpy(np.stack(peak_mzs, axis=0).astype(np.float32)),
        "peak_int": torch.from_numpy(np.stack(peak_ints, axis=0).astype(np.float32)),
        "n_peaks": torch.tensor(n_peaks, dtype=torch.int16),
        "precursor_mz": torch.tensor(prec_mzs, dtype=torch.float32),
        "adduct_id": torch.tensor(adduct_ids, dtype=torch.int16),
        "polarity": torch.tensor(pols, dtype=torch.int8),
        "ce_ev": torch.tensor(ce_evs, dtype=torch.float32),
        "ce_is_merged": torch.tensor(ce_merged, dtype=torch.int8),
        "ce_min": torch.tensor(ce_mins, dtype=torch.float32),
        "ce_max": torch.tensor(ce_maxs, dtype=torch.float32),
        "inst_id": torch.tensor(inst_ids, dtype=torch.int8),
        "base_peak_log": torch.tensor(bp_logs, dtype=torch.float32),
        "bag_mol_idx": torch.tensor(bag_mol, dtype=torch.long),
        "bag_slot_idx": torch.tensor(bag_slot, dtype=torch.long),
        "n_mols": len(groups),
        "max_bag": max_bag,
    }


def score_inv_models_on_panel(
    dc: dict[str, Any],
    cand_fp_packed: np.ndarray,
    cand_mass: np.ndarray,
    cand_form_feat: np.ndarray,
    cand_key_to_row: dict[str, int],
) -> dict[str, dict[str, dict[str, np.ndarray]]]:
    """Compute exact (ll, cos, fused) for Spec2FP-Pro, DreaMS-FP-Pro v2, and UltraMS-FP-Pro
    across ALL 4 Fold-0 10-way isomer panels (1,041 molecules, 7,619 candidate pairs).

    - For val_enveda_np (241): reuses EXACT saved oof_preds_val_enveda_np.npz!
    - For neg_np (350), na_k (200), pos_np (250): runs exact Fold-0 EMA fp16 checkpoints in CPU bf16!
    """
    cache_path = OUT_DIR / "panel_fold0_invfp_raw_cache.pkl"
    if cache_path.exists():
        print(f"[invfp-panel] Loading cached {cache_path}", flush=True)
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    adduct_tables = build_adduct_tables(PACKED_DIR)
    non_enp_panels = [("neg_np", dc["vg_neg"]), ("na_k", dc["vg_na"]), ("pos_np", dc["vg_pos"])]
    all_non_enp = dc["vg_neg"] + dc["vg_na"] + dc["vg_pos"]
    non_enp_batch = build_panel_spec_batch(all_non_enp)
    print(
        f"[invfp-panel] Packed non-enveda panel: {len(all_non_enp)} mols, "
        f"{non_enp_batch['peak_mz'].shape[0]} specs",
        flush=True,
    )

    # Unpack all unique candidate 8,359-bit FPs once (6,793 x 8,359 float32 ~ 227 MB)
    cand_fp_bits = np.unpackbits(cand_fp_packed, axis=-1, bitorder="big")[:, :8359].astype(np.float32)
    cand_fp_t = torch.from_numpy(cand_fp_bits)
    cand_mass_t = torch.from_numpy(cand_mass.astype(np.float32))
    cand_form_t = torch.from_numpy(cand_form_feat.astype(np.float32))

    models_spec = [
        ("spec2fp", "/workspace/casmi26/checkpoints/spec2fp_pro/fold0/best_ema_fp16.pt",
         "/workspace/casmi26/checkpoints/spec2fp_pro/fold0/oof_preds_val_enveda_np.npz", Spec2FPPro),
        ("dreams", "/workspace/casmi26/checkpoints/dreams_fp_pro/fold0_v2/best_ema_fp16.pt",
         "/workspace/casmi26/checkpoints/dreams_fp_pro/fold0_v2/oof_preds_val_enveda_np.npz", DreaMSFPPro),
        ("ultrams", "/workspace/casmi26/checkpoints/ultrams_fp_pro/fold0/best_ema_fp16.pt",
         "/workspace/casmi26/checkpoints/ultrams_fp_pro/fold0/oof_preds_val_enveda_np.npz", UltraMSFPPro),
    ]

    results: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for mname, ckpt_p, enp_npz_p, cls in models_spec:
        t0 = time.time()
        model = instantiate_inv_model(ckpt_p, cls, adduct_tables)

        # 1. Encode all unique candidates once (~1.5s on CPU!)
        embs = []
        with torch.no_grad():
            for i0 in range(0, len(cand_fp_t), 1024):
                i1 = min(len(cand_fp_t), i0 + 1024)
                embs.append(model.encode_molecules(cand_fp_t[i0:i1], cand_mass_t[i0:i1], cand_form_t[i0:i1]).float())
        cand_emb = F.normalize(torch.cat(embs, dim=0), dim=-1).numpy()
        dt_c = time.time() - t0
        print(f"  [{mname}] Encoded {len(cand_emb):,} candidates in {dt_c:.1f}s", flush=True)

        # 2. Encode non-enveda 800 molecules in chunks on CPU bf16
        t1 = time.time()
        n_non = len(all_non_enp)
        fp_l_chunks, q_s_chunks = [], []
        chunk_mols = 64
        with torch.no_grad():
            for m0 in range(0, n_non, chunk_mols):
                m1 = min(n_non, m0 + chunk_mols)
                s_mask = (non_enp_batch["bag_mol_idx"] >= m0) & (non_enp_batch["bag_mol_idx"] < m1)
                sub_b = {
                    k: (v[s_mask] if isinstance(v, torch.Tensor) else v)
                    for k, v in non_enp_batch.items()
                }
                sub_b["bag_mol_idx"] = sub_b["bag_mol_idx"] - m0
                sub_b["n_mols"] = m1 - m0
                with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                    fl, qs, _ = model.forward_spectra_to_mol(sub_b)
                fp_l_chunks.append(fl.float().numpy())
                q_s_chunks.append(F.normalize(qs.float(), dim=-1).numpy())
        non_fp_l = np.concatenate(fp_l_chunks, axis=0)
        non_q_s = np.concatenate(q_s_chunks, axis=0)
        print(f"  [{mname}] Encoded 800 non-enveda panel mols ({non_enp_batch['peak_mz'].shape[0]} specs) in {time.time() - t1:.1f}s", flush=True)

        # 3. Load exact saved oof_preds_val_enveda_np.npz for val_enveda_np!
        enp_z = np.load(enp_npz_p, allow_pickle=True)
        enp_mid2i = {str(m): i for i, m in enumerate(enp_z["molecule_ids"])}
        enp_fp_l = enp_z["fp_logits"].astype(np.float32)
        enp_q_s = enp_z["q_spec"].astype(np.float32)
        enp_q_s = enp_q_s / np.maximum(np.linalg.norm(enp_q_s, axis=-1, keepdims=True), 1e-8)

        # 4. Compute exact per-molecule candidate scores (ll, cos, fused)
        model_out: dict[str, dict[str, np.ndarray]] = {}

        def _score_group_list(pname: str, grps: list[tuple], get_lq_fn) -> None:
            pdict: dict[str, np.ndarray] = {}
            for local_i, (gid, form, recs, cands) in enumerate(grps):
                fl, qs = get_lq_fn(local_i, gid)
                fl_t = torch.from_numpy(fl)
                lp = F.logsigmoid(fl_t).numpy()
                l1 = F.logsigmoid(-fl_t).numpy()
                w_ll = (lp - l1).astype(np.float32)
                b_ll = float(l1.sum())

                rows = np.array([cand_key_to_row[f"{ck}||{csmi}"] for ck, csmi in cands], dtype=np.int64)
                ll = (cand_fp_bits[rows] @ w_ll + b_ll).astype(np.float64)
                co = (cand_emb[rows] @ qs).astype(np.float64)
                fu = 0.65 * _zscore_np(ll) + 0.35 * _zscore_np(co)
                pdict[gid] = np.stack([ll, co, fu], axis=1).astype(np.float32)
            model_out[pname] = pdict

        off = 0
        for pname, grps in non_enp_panels:
            _off = off
            _score_group_list(pname, grps, lambda i, g, o=_off: (non_fp_l[o + i], non_q_s[o + i]))
            off += len(grps)

        _score_group_list("val_enveda_np", dc["vg_enveda_np"], lambda i, g: (enp_fp_l[enp_mid2i[g]], enp_q_s[enp_mid2i[g]]))
        results[mname] = model_out
        del model

    with open(cache_path, "wb") as f:
        pickle.dump(results, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[invfp-panel] Cached 3-family panel OOF scores -> {cache_path}", flush=True)
    return results


def build_table1_panel_10way(
    ext_idx: CSRSpectralIndex,
    src_masks: dict[str, np.ndarray],
    cat_by_ik: dict[str, dict[str, Any]],
) -> pl.DataFrame:
    out_p = OUT_DIR / "oof_panel_10way_fold0.parquet"
    if out_p.exists():
        print(f"[table1] Already exists: {out_p} — reloading", flush=True)
        return pl.read_parquet(out_p)

    t0 = time.time()
    print("\n=== BUILDING TABLE 1: FOLD-0 10-WAY ISOMER PANEL (1,041 mols, ALL 7 FAMILIES) ===", flush=True)
    with open("/workspace/casmi26/checkpoints/glacier_posneg/fold0/data_cache_fold0.pkl", "rb") as f:
        dc = pickle.load(f)
    with open("/workspace/casmi26/checkpoints/iceberg_posneg/fold0/val_preds_glacier_fold0.pkl", "rb") as f:
        cache_gl = pickle.load(f)
    with open("/workspace/casmi26/checkpoints/iceberg_posneg/fold0/val_preds_iceberg_fold0.pkl", "rb") as f:
        cache_ic = pickle.load(f)
    with open("/workspace/casmi26/checkpoints/isomercross_pro/fold0/val_preds_isomercross_fold0.pkl", "rb") as f:
        xc_preds = pickle.load(f)
    with open("/workspace/casmi26/checkpoints/fiora_posneg/fold0/val_preds_fiora_fold0.pkl", "rb") as f:
        fi_obj = pickle.load(f)
    fi_scores = fi_obj["panel_scores"]

    import train_iceberg_posneg as tip
    ice_runner = tip.setup_iceberg_env()

    panels = [
        ("neg_np", dc["vg_neg"]),
        ("na_k", dc["vg_na"]),
        ("pos_np", dc["vg_pos"]),
        ("val_enveda_np", dc["vg_enveda_np"]),
    ]
    enp_modes = dc["vg_enveda_modes"]

    # Build ingest_libs map per canon_ik14 from packed_spectra (for strict cross-lib ExtLib masking!)
    with open(os.path.join(PACKED_DIR, "meta_vocab.json")) as f:
        lib_id_to_name = {int(k): v for k, v in json.load(f)["lib_id_to_name"].items()}
    um = pl.read_parquet(os.path.join(PACKED_DIR, "unique_canon_mols.parquet"), columns=["mol_idx", "canon_ik14"])
    mol_offs = np.load(os.path.join(PACKED_DIR, "mol_spec_offsets.npy"))
    mol_sids = np.load(os.path.join(PACKED_DIR, "mol_spec_indices.npy"))
    spec_libs = np.load(os.path.join(PACKED_DIR, "lib_id.npy"))
    ik_to_mol_idx = dict(zip(um["canon_ik14"].to_list(), um["mol_idx"].to_list()))

    def get_libs_for_ik(ik: str) -> str:
        mi = ik_to_mol_idx.get(ik)
        if mi is None:
            return ""
        sids = mol_sids[mol_offs[mi] : mol_offs[mi + 1]]
        lids = np.unique(spec_libs[sids])
        return ",".join(lib_id_to_name.get(int(x), "") for x in lids)

    # Collect unique (ck, csmi) across all 1,041 panel groups for shared FP computation
    uniq_keys: list[str] = []
    uniq_iks: list[str] = []
    uniq_smis: list[str] = []
    uniq_forms: list[str] = []
    key_to_row: dict[str, int] = {}
    for _, grps in panels:
        for _, form, _, cands in grps:
            for ck, csmi in cands:
                k = f"{ck}||{csmi}"
                if k not in key_to_row:
                    key_to_row[k] = len(uniq_keys)
                    uniq_keys.append(k)
                    uniq_iks.append(ck)
                    uniq_smis.append(csmi)
                    uniq_forms.append(form)

    print(f"[table1] Computing RDKit descriptors for {len(uniq_keys):,} unique candidates...", flush=True)
    rd_desc = compute_rdkit_desc_cache(uniq_smis)
    inv_cache_path = OUT_DIR / "panel_fold0_invfp_raw_cache.pkl"
    if inv_cache_path.exists():
        print(f"[invfp-panel] Loading cached {inv_cache_path}", flush=True)
        with open(inv_cache_path, "rb") as f:
            inv_scores = pickle.load(f)
    else:
        train_fp = np.load(os.path.join(PACKED_DIR, "mol_fp_packed.npy"), mmap_mode="r")
        cand_fp_packed = np.empty((len(uniq_keys), FP_PACKED_BYTES), dtype=np.uint8)
        todo_i, todo_smi = [], []
        for i, (ik, smi) in enumerate(zip(uniq_iks, uniq_smis)):
            mi = ik_to_mol_idx.get(ik)
            if mi is not None:
                cand_fp_packed[i] = train_fp[mi]
            else:
                todo_i.append(i)
                todo_smi.append(smi)
        if todo_smi:
            pk, _ = compute_fp_packed(todo_smi, n_workers=16, chunksize=256)
            for j, i in enumerate(todo_i):
                cand_fp_packed[i] = pk[j]
        cand_mass = np.array([rd_desc[s][4] for s in uniq_smis], dtype=np.float32)
        cand_form_feat = featurize_formulas(uniq_forms).astype(np.float32)
        inv_scores = score_inv_models_on_panel(dc, cand_fp_packed, cand_mass, cand_form_feat, key_to_row)

    # Compute exact FPNet (ab_full & fold0_full) for all 241 val_enveda_np panel molecules
    print("[table1] Computing exact FPNet (fold0_full & ab_full) for val_enveda_np panel...", flush=True)
    plog = np.load(PANEL_LOGITS_PATH, allow_pickle=True)
    plog_k2i = {str(k): i for i, k in enumerate(plog["keys"])}
    fp10226_cat = np.load(CAND_FP10226_PATH, mmap_mode="r")
    fp_bits = load_fp_bits()
    enp_smis_needed = list({csmi for _, _, _, cands in dc["vg_enveda_np"] for ck, csmi in cands if ck not in cat_by_ik})
    enp_extra_fp10226: dict[str, np.ndarray] = {}
    if enp_smis_needed:
        pk_ex, _ = compute_fp_10226_batch(enp_smis_needed, fp_bits=fp_bits, n_workers=16)
        for s, row in zip(enp_smis_needed, pk_ex):
            enp_extra_fp10226[s] = row

    ve_gt = cv_eval.load_val_gt("val_enveda_np")
    ve_mid2ik = dict(zip(ve_gt["molecule_id"].to_list(), ve_gt["canon_ik14"].to_list()))

    # Assemble row-by-row aligned table
    rows: list[dict[str, Any]] = []
    n_lib = len(ext_idx.meta)

    for pname, grps in panels:
        tp0 = time.time()
        print(f"  [table1] Processing panel {pname} (n={len(grps)})...", flush=True)
        for gid, form, recs, cands in grps:
            true_ik = cands[0][0]
            # Mode group
            if pname == "val_enveda_np":
                mode_grp = enp_modes.get(gid, "pos_only")
            else:
                pols = {0 if str(r[4]).endswith("-") else 1 for r in recs}
                if pols == {0, 1}:
                    mode_grp = "dual_mode"
                elif pols == {0}:
                    mode_grp = "neg_only"
                else:
                    mode_grp = "pos_only"

            # Prepare query spectra for GLACIER/ICEBERG & ExtLib-Mega-Clean
            q_preps = []
            ext_specs = []
            for rec in recs:
                _, _, _, _, ad, ce, instr, prec, peaks, _ = rec
                qm, qp = ice_runner.prep_query(
                    peaks[:, 0].astype(np.float64), peaks[:, 1].astype(np.float64),
                    ice_runner.FLOOR, ice_runner.TOPK, ice_runner.POWER, ice_runner.ENTW,
                )
                if len(qm) > 0:
                    q_preps.append((ad, instr, float(ce), qm, qp))
                ad_c = norm_adduct(EXTRA_ADDUCT_MAP.get(str(ad), str(ad)))
                if ad_c is not None and ad_c in CANON_ADDUCTS:
                    n_m, z_abs, delta, pol_e = CANON_ADDUCTS[ad_c]
                    pmz = float(prec)
                    nm = (pmz * z_abs - delta) / n_m
                    cleaned = clean_peaks_arr(peaks[:, 0], peaks[:, 1], pmz)
                    if cleaned is not None:
                        ext_specs.append((pol_e, nm, cleaned[0].astype(np.float64), cleaned[1].astype(np.float64)))

            # GLACIER & ICEBERG raw scores
            gl_arr = np.full(len(cands), np.nan, dtype=np.float64)
            ic_arr = np.full(len(cands), np.nan, dtype=np.float64)
            for ci, (_, csmi) in enumerate(cands):
                gg = [
                    float(ice_runner.entropy_sim(qm, qp, cache_gl[(csmi, ad, instr, ce)][0], cache_gl[(csmi, ad, instr, ce)][1], ice_runner.TOL, ice_runner.PPM))
                    for ad, instr, ce, qm, qp in q_preps if (csmi, ad, instr, ce) in cache_gl
                ]
                ii = [
                    float(ice_runner.entropy_sim(qm, qp, cache_ic[(csmi, ad, instr, ce)][0], cache_ic[(csmi, ad, instr, ce)][1], ice_runner.TOL, ice_runner.PPM))
                    for ad, instr, ce, qm, qp in q_preps if (csmi, ad, instr, ce) in cache_ic
                ]
                if gg:
                    gl_arr[ci] = float(np.mean(gg))
                if ii:
                    ic_arr[ci] = float(np.mean(ii))

            xc_arr = xc_preds[pname][gid].astype(np.float64)
            fi_ent = fi_scores["entropy"][pname][gid].astype(np.float64)
            fi_cos = fi_scores["cosine"][pname][gid].astype(np.float64)
            fi_hyb = fi_scores["hybrid"][pname][gid].astype(np.float64)

            s2_arr = inv_scores["spec2fp"][pname][gid]
            dr_arr = inv_scores["dreams"][pname][gid]
            ul_arr = inv_scores["ultrams"][pname][gid]

            # FPNet scores (for val_enveda_np only)
            fpn_f0 = np.full(len(cands), np.nan, dtype=np.float64)
            fpn_ab = np.full(len(cands), np.nan, dtype=np.float64)
            if pname == "val_enveda_np":
                pl_i = plog_k2i.get(ve_mid2ik.get(gid, true_ik))
                if pl_i is not None:
                    z_f0 = plog["fold0"][pl_i].astype(np.float32)
                    z_ab = plog["ab"][pl_i].astype(np.float32)
                    pks = []
                    for ck, csmi in cands:
                        ci_info = cat_by_ik.get(ck)
                        if ci_info is not None:
                            pks.append(fp10226_cat[ci_info["cand_idx"]])
                        else:
                            pks.append(enp_extra_fp10226[csmi])
                    fps = unpack_fp_10226(np.stack(pks, axis=0), dtype=np.float32)
                    fpn_f0 = (fps @ z_f0).astype(np.float64)
                    fpn_ab = (fps @ z_ab).astype(np.float64)

            # ExtLib-Mega-Clean: strict cross-library AND masked-self in ONE pass!
            cand_iks = [ck for ck, _ in cands]
            libs_s = "" if pname == "val_enveda_np" else get_libs_for_ik(true_ik)
            xlib_mask = build_cross_lib_allow_mask(libs_s, n_lib, src_masks)
            ext_xlib, ext_ms = query_extlib_per_candidate(
                ext_idx, ext_specs, cand_iks, allow_mask=xlib_mask, true_ik_for_masked=true_ik
            )

            true_mass = rd_desc[cands[0][1]][4]
            for ci, (ck, csmi) in enumerate(cands):
                ha, rings, clogp, qed, cmass = rd_desc[csmi]
                cinfo = cat_by_ik.get(ck)
                rows.append({
                    "panel": pname,
                    "molecule_id": gid,
                    "true_ik14": true_ik,
                    "canon_ik14": ck,
                    "canon_smiles": csmi,
                    "is_true": ci == 0,
                    "mode_group": mode_grp,
                    "n_spectra": len(recs),
                    "n_cands": len(cands),
                    "exact_mass": cmass,
                    "mass_diff_ppm": (cmass - true_mass) / max(true_mass, 1.0) * 1e6,
                    "same_formula": True,
                    "num_heavy_atoms": ha,
                    "num_rings": rings,
                    "clogp": clogp,
                    "qed": qed,
                    "in_train_oof": bool(cinfo["in_train"] and cinfo["train_fold"] != 0) if cinfo else False,
                    "in_coconut": bool(cinfo["in_coconut"]) if cinfo else False,
                    "in_np_table": bool(cinfo["in_np_table"]) if cinfo else False,
                    "in_pubchemlite": bool(cinfo["in_pubchemlite"]) if cinfo else False,
                    "pcl_lsid": float(cinfo["pcl_lsid"]) if cinfo else 0.0,
                    "pcl_lpmid": float(cinfo["pcl_lpmid"]) if cinfo else 0.0,
                    "pcl_lpatent": float(cinfo["pcl_lpatent"]) if cinfo else 0.0,
                    "pcl_lotus_refs": int(cinfo["pcl_lotus_refs"]) if cinfo else 0,
                    "pcl_np": int(cinfo["pcl_np"]) if cinfo else 0,
                    # 4 Forward / Isomer paradigms
                    "glacier_raw": float(gl_arr[ci]),
                    "iceberg_raw": float(ic_arr[ci]),
                    "isomercross_raw": float(xc_arr[ci]),
                    "fiora_ent": float(fi_ent[ci]),
                    "fiora_cos": float(fi_cos[ci]),
                    "fiora_hyb": float(fi_hyb[ci]),
                    # 3 Inverse-FP families
                    "spec2fp_ll": float(s2_arr[ci, 0]),
                    "spec2fp_cos": float(s2_arr[ci, 1]),
                    "spec2fp_fus": float(s2_arr[ci, 2]),
                    "dreams_ll": float(dr_arr[ci, 0]),
                    "dreams_cos": float(dr_arr[ci, 1]),
                    "dreams_fus": float(dr_arr[ci, 2]),
                    "ultrams_ll": float(ul_arr[ci, 0]),
                    "ultrams_cos": float(ul_arr[ci, 1]),
                    "ultrams_fus": float(ul_arr[ci, 2]),
                    # FPNet (val_enveda_np only)
                    "fpnet_fold0": float(fpn_f0[ci]),
                    "fpnet_ab": float(fpn_ab[ci]),
                    # ExtLib-Mega-Clean (strict cross-library)
                    "extlib_ent": float(ext_xlib["ent"][ci]),
                    "extlib_ent_k5": float(ext_xlib["ent_k5"][ci]),
                    "extlib_cos": float(ext_xlib["cos"][ci]),
                    "extlib_k": int(ext_xlib["k"][ci]),
                    "extlib_margin": float(ext_xlib["margin"][ci]),
                    "extlib_is_top1": int(ext_xlib["is_top1"][ci]),
                    "extlib_band1": int(ext_xlib["band1"][ci]),
                    "extlib_band2": int(ext_xlib["band2"][ci]),
                    "extlib_pol_match": int(ext_xlib["pol_match"][ci]),
                    "mol_extlib_max_ent": float(ext_xlib["mol_max_ent"][ci]),
                    # ExtLib-Mega-Clean (masked-self: true structure absent!)
                    "extlib_ms_ent": float(ext_ms["ent"][ci]),
                    "extlib_ms_ent_k5": float(ext_ms["ent_k5"][ci]),
                    "extlib_ms_cos": float(ext_ms["cos"][ci]),
                    "extlib_ms_k": int(ext_ms["k"][ci]),
                    "extlib_ms_margin": float(ext_ms["margin"][ci]),
                    "extlib_ms_band1": int(ext_ms["band1"][ci]),
                    "extlib_ms_band2": int(ext_ms["band2"][ci]),
                    "mol_extlib_ms_max_ent": float(ext_ms["mol_max_ent"][ci]),
                })
        print(f"  [table1] Done panel {pname} in {time.time() - tp0:.1f}s (rows={len(rows):,})", flush=True)

    df = pl.DataFrame(rows)
    df.write_parquet(out_p, compression="zstd")
    print(f"[table1] Saved {out_p} ({len(df):,} rows, {df['molecule_id'].n_unique()} mols) in {time.time() - t0:.1f}s", flush=True)
    return df


def build_table2_val_enveda_np_full(
    ext_idx: CSRSpectralIndex,
    cat_by_ik: dict[str, dict[str, Any]],
) -> pl.DataFrame:
    out_p = OUT_DIR / "oof_val_enveda_np_full.parquet"
    if out_p.exists():
        print(f"[table2] Already exists: {out_p} — reloading", flush=True)
        return pl.read_parquet(out_p)

    t0 = time.time()
    print("\n=== BUILDING TABLE 2: FULL +-10 PPM val_enveda_np (250 mols, 21,497 cands) ===", flush=True)
    ve_gt = cv_eval.load_val_gt("val_enveda_np")
    ve_vc = cv_eval.load_val_candidates("val_enveda_np")
    ve_spec = pd.read_parquet(os.path.join(BENCH_DIR, "val_enveda_np.parquet"))

    # Prepare ExtLib-Mega-Clean queries for val_enveda_np
    from benchmark_extlib_mega import prepare_queries
    ve_q = prepare_queries(ve_spec)

    # Load 3-family OOF candidate scores (exact row alignment with val_candidates!)
    s2 = pl.read_parquet("/workspace/casmi26/checkpoints/spec2fp_pro/fold0/oof_cand_scores_val_enveda_np.parquet")
    dr = pl.read_parquet("/workspace/casmi26/checkpoints/dreams_fp_pro/fold0_v2/oof_cand_scores_val_enveda_np.parquet")
    ul = pl.read_parquet("/workspace/casmi26/checkpoints/ultrams_fp_pro/fold0/oof_cand_scores_val_enveda_np.parquet")

    assert s2["molecule_id"].to_list() == ve_vc["molecule_id"].to_list()
    assert s2["canon_ik14"].to_list() == ve_vc["canon_ik14"].to_list()
    assert dr["canon_ik14"].to_list() == ve_vc["canon_ik14"].to_list()
    assert ul["canon_ik14"].to_list() == ve_vc["canon_ik14"].to_list()

    # Exact FPNet scores from panel_logits.npz x cand_fp10226_packed.npy
    plog = np.load(PANEL_LOGITS_PATH, allow_pickle=True)
    plog_k2i = {str(k): i for i, k in enumerate(plog["keys"])}
    fp10226_cat = np.load(CAND_FP10226_PATH, mmap_mode="r")

    mid2gt = {r["molecule_id"]: r for r in ve_gt.iter_rows(named=True)}
    rd_desc = compute_rdkit_desc_cache(ve_vc["canon_smiles"].unique().to_list())

    n_rows = len(ve_vc)
    fpnet_f0 = np.zeros(n_rows, dtype=np.float32)
    fpnet_ab = np.zeros(n_rows, dtype=np.float32)

    ext_cols = {k: np.zeros(n_rows, dtype=np.float32) for k in [
        "extlib_ent", "extlib_ent_k5", "extlib_cos", "extlib_k", "extlib_margin",
        "extlib_is_top1", "extlib_band1", "extlib_band2", "extlib_pol_match", "mol_extlib_max_ent",
        "extlib_ms_ent", "extlib_ms_ent_k5", "extlib_ms_cos", "extlib_ms_k", "extlib_ms_margin",
        "extlib_ms_band1", "extlib_ms_band2", "mol_extlib_ms_max_ent",
    ]}

    # Iterate by molecule_id slices
    mids = ve_vc["molecule_id"].to_list()
    cidxs = ve_vc["cand_idx"].to_numpy()
    iks = ve_vc["canon_ik14"].to_list()
    mol_bounds: dict[str, tuple[int, int]] = {}
    i0 = 0
    while i0 < n_rows:
        m = mids[i0]
        i1 = i0 + 1
        while i1 < n_rows and mids[i1] == m:
            i1 += 1
        mol_bounds[m] = (i0, i1)
        i0 = i1

    mode_col = []
    n_spec_col = []
    n_cands_col = []
    true_ik_col = []
    ha_col, ring_col, clogp_col, qed_col = [], [], [], []
    pcl_lpat, pcl_lotus, pcl_np = [], [], []

    for mid, (a, b) in mol_bounds.items():
        gt_r = mid2gt[mid]
        tik = gt_r["canon_ik14"]
        pl_i = plog_k2i[tik]
        fps = unpack_fp_10226(fp10226_cat[cidxs[a:b]], dtype=np.float32)
        fpnet_f0[a:b] = fps @ plog["fold0"][pl_i].astype(np.float32)
        fpnet_ab[a:b] = fps @ plog["ab"][pl_i].astype(np.float32)

        specs = ve_q.get(mid, [])
        c_iks = iks[a:b]
        ex, ems = query_extlib_per_candidate(
            ext_idx, specs, c_iks, allow_mask=None, true_ik_for_masked=tik
        )

        for k in ["ent", "ent_k5", "cos", "k", "margin", "is_top1", "band1", "band2", "pol_match"]:
            ext_cols[f"extlib_{k}"][a:b] = ex[k]
        ext_cols["mol_extlib_max_ent"][a:b] = ex["mol_max_ent"]
        for k in ["ent", "ent_k5", "cos", "k", "margin", "band1", "band2"]:
            ext_cols[f"extlib_ms_{k}"][a:b] = ems[k]
        ext_cols["mol_extlib_ms_max_ent"][a:b] = ems["mol_max_ent"]

    for r in ve_vc.iter_rows(named=True):
        mid = r["molecule_id"]
        gt_r = mid2gt[mid]
        a, b = mol_bounds[mid]
        mode_col.append(gt_r["mode_group"])
        n_spec_col.append(int(gt_r["n_spectra"]))
        n_cands_col.append(b - a)
        true_ik_col.append(gt_r["canon_ik14"])
        ha, rg, lp, qd, _ = rd_desc[r["canon_smiles"]]
        ha_col.append(ha)
        ring_col.append(rg)
        clogp_col.append(lp)
        qed_col.append(qd)
        ci = cat_by_ik.get(r["canon_ik14"])
        pcl_lpat.append(float(ci["pcl_lpatent"]) if ci else 0.0)
        pcl_lotus.append(int(ci["pcl_lotus_refs"]) if ci else 0)
        pcl_np.append(int(ci["pcl_np"]) if ci else 0)

    df = ve_vc.with_columns([
        pl.Series("true_ik14", true_ik_col),
        pl.Series("mode_group", mode_col),
        pl.Series("n_spectra", n_spec_col, dtype=pl.Int32),
        pl.Series("n_cands", n_cands_col, dtype=pl.Int32),
        pl.Series("num_heavy_atoms", ha_col, dtype=pl.Int32),
        pl.Series("num_rings", ring_col, dtype=pl.Int32),
        pl.Series("clogp", clogp_col, dtype=pl.Float32),
        pl.Series("qed", qed_col, dtype=pl.Float32),
        pl.col("in_train_fold_ne0").alias("in_train_oof"),
        pl.Series("pcl_lpatent", pcl_lpat, dtype=pl.Float32),
        pl.Series("pcl_lotus_refs", pcl_lotus, dtype=pl.Int32),
        pl.Series("pcl_np", pcl_np, dtype=pl.Int32),
        pl.Series("spec2fp_ll", s2["score_ll"].to_numpy().astype(np.float32)),
        pl.Series("spec2fp_cos", s2["score_cos"].to_numpy().astype(np.float32)),
        pl.Series("spec2fp_fus", s2["score_fused"].to_numpy().astype(np.float32)),
        pl.Series("dreams_ll", dr["score_ll"].to_numpy().astype(np.float32)),
        pl.Series("dreams_cos", dr["score_cos"].to_numpy().astype(np.float32)),
        pl.Series("dreams_fus", dr["score_fused"].to_numpy().astype(np.float32)),
        pl.Series("ultrams_ll", ul["score_ll"].to_numpy().astype(np.float32)),
        pl.Series("ultrams_cos", ul["score_cos"].to_numpy().astype(np.float32)),
        pl.Series("ultrams_fus", ul["score_fused"].to_numpy().astype(np.float32)),
        pl.Series("fpnet_fold0", fpnet_f0),
        pl.Series("fpnet_ab", fpnet_ab),
        *[pl.Series(k, v) for k, v in ext_cols.items()],
    ])
    df.write_parquet(out_p, compression="zstd")
    print(f"[table2] Saved {out_p} ({len(df):,} rows, 250 mols) in {time.time() - t0:.1f}s", flush=True)
    return df


def build_table3_5fold_invfp(
    ext_idx: CSRSpectralIndex,
    src_masks: dict[str, np.ndarray],
    cat_df: pl.DataFrame,
) -> pl.DataFrame:
    out_p = OUT_DIR / "oof_5fold_invfp.parquet"
    if out_p.exists():
        print(f"[table3] Already exists: {out_p} — reloading", flush=True)
        return pl.read_parquet(out_p)

    t0 = time.time()
    print("\n=== BUILDING TABLE 3: FULL 5-FOLD OOF (5,000 NP + 2,500 timsTOF = 7,500 mols) ===", flush=True)

    # Load packed_spectra metadata for exact ExtLib-Mega-Clean queries on folds 1..4
    with open(os.path.join(PACKED_DIR, "meta_vocab.json")) as f:
        lib_id_to_name = {int(k): v for k, v in json.load(f)["lib_id_to_name"].items()}
    with open(os.path.join(PACKED_DIR, "adduct_vocab.json")) as f:
        id_to_adduct = {int(k): v for k, v in json.load(f)["id_to_adduct"].items()}

    cat_masses = cat_df["exact_mass"].to_numpy()
    cat_iks = cat_df["canon_ik14"].to_list()
    cat_forms = cat_df["canon_formula"].to_list()
    cat_in_tr = cat_df["in_train"].to_numpy()
    cat_tr_fold = cat_df["train_fold"].to_numpy()
    cat_in_coco = cat_df["in_coconut"].to_numpy()
    cat_in_np = cat_df["in_np_table"].to_numpy()
    cat_in_pcl = cat_df["in_pubchemlite"].to_numpy()
    cat_lsid = cat_df["pcl_lsid"].to_numpy()
    cat_lpmid = cat_df["pcl_lpmid"].to_numpy()
    cat_lpat = cat_df["pcl_lpatent"].to_numpy()
    cat_lotus = cat_df["pcl_lotus_refs"].to_numpy()
    cat_pnp = cat_df["pcl_np"].to_numpy()
    ik_to_cidx = {ik: i for i, ik in enumerate(cat_iks)}

    from benchmark_extlib_mega import prepare_queries
    n_lib = len(ext_idx.meta)

    def _packed_specs_to_extlib(batch: dict[str, Any], mol_idx_local: int) -> list[tuple[int, float, np.ndarray, np.ndarray]]:
        mask = (batch["bag_mol_idx"] == mol_idx_local).numpy()
        idxs = np.where(mask)[0]
        out_sp = []
        for s_i in idxs:
            aid = int(batch["adduct_id"][s_i].item())
            ad_str = id_to_adduct.get(aid, "")
            ad_c = norm_adduct(ad_str)
            if ad_c is None or ad_c not in CANON_ADDUCTS:
                continue
            n_m, z_abs, delta, pol_e = CANON_ADDUCTS[ad_c]
            pmz = float(batch["precursor_mz"][s_i].item())
            nm = (pmz * z_abs - delta) / n_m
            npk = int(batch["n_peaks"][s_i].item())
            if npk < 3:
                continue
            mz = batch["peak_mz"][s_i, :npk].numpy().astype(np.float64)
            it = batch["peak_int"][s_i, :npk].numpy().astype(np.float64)
            cleaned = clean_peaks_arr(mz, it, pmz)
            if cleaned is not None:
                out_sp.append((pol_e, nm, cleaned[0].astype(np.float64), cleaned[1].astype(np.float64)))
        return out_sp

    parts: list[pl.DataFrame] = []
    dev_cpu = torch.device("cpu")

    # Fold 0: directly from val_candidates.parquet + val_fold0_{np,timstof}_gt.parquet
    for btype in ["np", "timstof"]:
        bname = f"val_fold0_{btype}"
        gt = cv_eval.load_val_gt(bname)
        vc = cv_eval.load_val_candidates(bname)
        sp_df = pd.read_parquet(os.path.join(BENCH_DIR, f"{bname}.parquet"))
        qmap = prepare_queries(sp_df)

        s2 = pl.read_parquet(f"/workspace/casmi26/checkpoints/spec2fp_pro/fold0/oof_cand_scores_{bname}.parquet")
        dr = pl.read_parquet(f"/workspace/casmi26/checkpoints/dreams_fp_pro/fold0_v2/oof_cand_scores_{bname}.parquet")
        ul = pl.read_parquet(f"/workspace/casmi26/checkpoints/ultrams_fp_pro/fold0/oof_cand_scores_{bname}.parquet")
        assert s2["canon_ik14"].to_list() == vc["canon_ik14"].to_list()

        mid2gt = {r["molecule_id"]: r for r in gt.iter_rows(named=True)}
        n_r = len(vc)
        mids = vc["molecule_id"].to_list()
        iks = vc["canon_ik14"].to_list()
        ext_e = np.zeros(n_r, dtype=np.float32)
        ext_e5 = np.zeros(n_r, dtype=np.float32)
        ext_c = np.zeros(n_r, dtype=np.float32)
        ext_k = np.zeros(n_r, dtype=np.int16)
        ext_m = np.zeros(n_r, dtype=np.float32)
        ext_b1 = np.zeros(n_r, dtype=np.int8)
        ext_b2 = np.zeros(n_r, dtype=np.int8)
        ext_mmax = np.zeros(n_r, dtype=np.float32)

        i0 = 0
        while i0 < n_r:
            mid = mids[i0]
            i1 = i0 + 1
            while i1 < n_r and mids[i1] == mid:
                i1 += 1
            gt_r = mid2gt[mid]
            libs_s = str(gt_r.get("ingest_libs", ""))
            allow = build_cross_lib_allow_mask(libs_s, n_lib, src_masks)
            ex = query_extlib_per_candidate(ext_idx, qmap.get(mid, []), iks[i0:i1], allow_mask=allow)
            ext_e[i0:i1] = ex["ent"]
            ext_e5[i0:i1] = ex["ent_k5"]
            ext_c[i0:i1] = ex["cos"]
            ext_k[i0:i1] = ex["k"]
            ext_m[i0:i1] = ex["margin"]
            ext_b1[i0:i1] = ex["band1"]
            ext_b2[i0:i1] = ex["band2"]
            ext_mmax[i0:i1] = ex["mol_max_ent"]
            i0 = i1

        cidx_arr = vc["cand_idx"].to_numpy()
        df0 = pl.DataFrame({
            "bench_type": [btype] * n_r,
            "val_fold": np.zeros(n_r, dtype=np.int8),
            "molecule_id": mids,
            "true_ik14": [mid2gt[m]["canon_ik14"] for m in mids],
            "canon_ik14": iks,
            "mode_group": [mid2gt[m]["mode_group"] for m in mids],
            "n_spectra": np.array([int(mid2gt[m]["n_spectra"]) for m in mids], dtype=np.int16),
            "exact_mass": vc["exact_mass"].to_numpy().astype(np.float64),
            "mass_diff_ppm": vc["mass_diff_ppm"].to_numpy().astype(np.float32),
            "same_formula": vc["same_formula"].to_numpy(),
            "is_true": vc["is_true"].to_numpy(),
            "in_train_oof": vc["in_train_fold_ne0"].to_numpy(),
            "in_coconut": vc["in_coconut"].to_numpy(),
            "in_np_table": vc["in_np_table"].to_numpy(),
            "in_pubchemlite": vc["in_pubchemlite"].to_numpy(),
            "pcl_lsid": vc["pcl_lsid"].to_numpy().astype(np.float32),
            "pcl_lpmid": vc["pcl_lpmid"].to_numpy().astype(np.float32),
            "pcl_lpatent": cat_lpat[cidx_arr].astype(np.float32),
            "pcl_lotus_refs": cat_lotus[cidx_arr].astype(np.int32),
            "pcl_np": cat_pnp[cidx_arr].astype(np.int8),
            "spec2fp_ll": s2["score_ll"].to_numpy().astype(np.float32),
            "spec2fp_cos": s2["score_cos"].to_numpy().astype(np.float32),
            "spec2fp_fus": s2["score_fused"].to_numpy().astype(np.float32),
            "dreams_ll": dr["score_ll"].to_numpy().astype(np.float32),
            "dreams_cos": dr["score_cos"].to_numpy().astype(np.float32),
            "dreams_fus": dr["score_fused"].to_numpy().astype(np.float32),
            "ultrams_ll": ul["score_ll"].to_numpy().astype(np.float32),
            "ultrams_cos": ul["score_cos"].to_numpy().astype(np.float32),
            "ultrams_fus": ul["score_fused"].to_numpy().astype(np.float32),
            "extlib_ent": ext_e,
            "extlib_ent_k5": ext_e5,
            "extlib_cos": ext_c,
            "extlib_k": ext_k,
            "extlib_margin": ext_m,
            "extlib_band1": ext_b1,
            "extlib_band2": ext_b2,
            "mol_extlib_max_ent": ext_mmax,
        })
        parts.append(df0)
        print(f"  [fold0] {bname}: {len(df0):,} rows done", flush=True)

    # Folds 1..4: deterministically reconstruct exact val_fold{k}_{np,timstof} splits from PackedDataStore!
    for vf in range(1, 5):
        store = PackedDataStore(PACKED_DIR, val_fold=vf)
        rng = np.random.default_rng(SEED + vf * 777)
        sp_np = _select_foldk_split(
            store=store, val_fold=vf, allowed_lib_ids=NP_VAL_LIB_IDS,
            mode_quotas={"pos_only": 550, "dual_mode": 350, "neg_only": 100},
            min_specs=1, max_specs=16, prefix=f"f{vf}np",
            exclude_mol_idxs=set(), rng=rng, device=dev_cpu,
        )
        sp_tt = _select_foldk_split(
            store=store, val_fold=vf, allowed_lib_ids={ENVEDA180_LIB_ID},
            mode_quotas={"dual_mode": 220, "pos_only": 180, "neg_only": 100},
            min_specs=2, max_specs=16, prefix=f"f{vf}tt",
            exclude_mol_idxs=set(sp_np["mol_idxs"].tolist()), rng=rng, device=dev_cpu,
        )

        for btype, sp in [("np", sp_np), ("timstof", sp_tt)]:
            bname = f"val_fold{vf}_{btype}"
            s2 = pl.read_parquet(f"/workspace/casmi26/checkpoints/spec2fp_pro/fold{vf}/oof_cand_scores_{bname}.parquet")
            dr_p = f"/workspace/casmi26/checkpoints/dreams_fp_pro/fold{vf}_v2/oof_cand_scores_{bname}.parquet"
            dr = pl.read_parquet(dr_p) if os.path.exists(dr_p) else None

            n_r = len(s2)
            mids = s2["molecule_id"].to_list()
            iks = s2["canon_ik14"].to_list()

            # Build per-mol lookup from sp
            mid_to_local = {m: i for i, m in enumerate(sp["mol_ids"])}
            modes_map = sp["modes_by_mol"]
            mol_idxs_arr = sp["mol_idxs"]
            batch = sp["batch"]
            bag_mol_np = batch["bag_mol_idx"].numpy()
            nspec_counts = np.bincount(bag_mol_np, minlength=len(sp["mol_ids"]))

            true_ik_col = []
            mode_col = []
            nspec_col = np.zeros(n_r, dtype=np.int16)
            emass_col = np.zeros(n_r, dtype=np.float64)
            ppm_col = np.zeros(n_r, dtype=np.float32)
            sf_col = np.zeros(n_r, dtype=np.bool_)
            ist_col = np.zeros(n_r, dtype=np.bool_)
            cidx_col = np.zeros(n_r, dtype=np.int32)

            ext_e = np.zeros(n_r, dtype=np.float32)
            ext_e5 = np.zeros(n_r, dtype=np.float32)
            ext_c = np.zeros(n_r, dtype=np.float32)
            ext_k = np.zeros(n_r, dtype=np.int16)
            ext_m = np.zeros(n_r, dtype=np.float32)
            ext_b1 = np.zeros(n_r, dtype=np.int8)
            ext_b2 = np.zeros(n_r, dtype=np.int8)
            ext_mmax = np.zeros(n_r, dtype=np.float32)

            i0 = 0
            while i0 < n_r:
                mid = mids[i0]
                i1 = i0 + 1
                while i1 < n_r and mids[i1] == mid:
                    i1 += 1
                li = mid_to_local[mid]
                mi = int(mol_idxs_arr[li])
                tik = store.mol_canon_ik14[mi]
                tm = float(store.mol_exact_mass[mi])
                tf = store.mol_canon_formula[mi]
                mg = modes_map[mid]
                nsp = int(nspec_counts[li])

                # Strict cross-lib mask from store lib_id of this molecule
                sids_m = store.mol_spec_indices[store.mol_spec_offsets[mi] : store.mol_spec_offsets[mi + 1]]
                libs_s = ",".join(lib_id_to_name.get(int(x), "") for x in np.unique(store.lib_id[sids_m]))
                allow = build_cross_lib_allow_mask(libs_s, n_lib, src_masks)
                ext_specs = _packed_specs_to_extlib(batch, li)
                ex = query_extlib_per_candidate(ext_idx, ext_specs, iks[i0:i1], allow_mask=allow)
                ext_e[i0:i1] = ex["ent"]
                ext_e5[i0:i1] = ex["ent_k5"]
                ext_c[i0:i1] = ex["cos"]
                ext_k[i0:i1] = ex["k"]
                ext_m[i0:i1] = ex["margin"]
                ext_b1[i0:i1] = ex["band1"]
                ext_b2[i0:i1] = ex["band2"]
                ext_mmax[i0:i1] = ex["mol_max_ent"]

                for j in range(i0, i1):
                    ck = iks[j]
                    ci = ik_to_cidx[ck]
                    cidx_col[j] = ci
                    cm = float(cat_masses[ci])
                    emass_col[j] = cm
                    ppm_col[j] = (cm - tm) / tm * 1e6
                    sf_col[j] = (cat_forms[ci] == tf)
                    ist_col[j] = (ck == tik)
                    nspec_col[j] = nsp
                    true_ik_col.append(tik)
                    mode_col.append(mg)
                i0 = i1

            assert int(ist_col.sum()) == len(sp["mol_ids"]), (
                f"Parity mismatch on {bname}: found {int(ist_col.sum())} true hits vs {len(sp['mol_ids'])} mols!"
            )

            nan_arr = np.full(n_r, np.nan, dtype=np.float32)
            dfk = pl.DataFrame({
                "bench_type": [btype] * n_r,
                "val_fold": np.full(n_r, vf, dtype=np.int8),
                "molecule_id": mids,
                "true_ik14": true_ik_col,
                "canon_ik14": iks,
                "mode_group": mode_col,
                "n_spectra": nspec_col,
                "exact_mass": emass_col,
                "mass_diff_ppm": ppm_col,
                "same_formula": sf_col,
                "is_true": ist_col,
                "in_train_oof": (cat_in_tr[cidx_col] & (cat_tr_fold[cidx_col] != vf)),
                "in_coconut": cat_in_coco[cidx_col],
                "in_np_table": cat_in_np[cidx_col],
                "in_pubchemlite": cat_in_pcl[cidx_col],
                "pcl_lsid": cat_lsid[cidx_col].astype(np.float32),
                "pcl_lpmid": cat_lpmid[cidx_col].astype(np.float32),
                "pcl_lpatent": cat_lpat[cidx_col].astype(np.float32),
                "pcl_lotus_refs": cat_lotus[cidx_col].astype(np.int32),
                "pcl_np": cat_pnp[cidx_col].astype(np.int8),
                "spec2fp_ll": s2["score_ll"].to_numpy().astype(np.float32),
                "spec2fp_cos": s2["score_cos"].to_numpy().astype(np.float32),
                "spec2fp_fus": s2["score_fused"].to_numpy().astype(np.float32),
                "dreams_ll": dr["score_ll"].to_numpy().astype(np.float32) if dr is not None else nan_arr,
                "dreams_cos": dr["score_cos"].to_numpy().astype(np.float32) if dr is not None else nan_arr,
                "dreams_fus": dr["score_fused"].to_numpy().astype(np.float32) if dr is not None else nan_arr,
                "ultrams_ll": nan_arr,
                "ultrams_cos": nan_arr,
                "ultrams_fus": nan_arr,
                "extlib_ent": ext_e,
                "extlib_ent_k5": ext_e5,
                "extlib_cos": ext_c,
                "extlib_k": ext_k,
                "extlib_margin": ext_m,
                "extlib_band1": ext_b1,
                "extlib_band2": ext_b2,
                "mol_extlib_max_ent": ext_mmax,
            })
            parts.append(dfk)
            print(f"  [fold{vf}] {bname}: {len(dfk):,} rows (true_hits={int(ist_col.sum())}, dreams={'yes' if dr is not None else 'no'})", flush=True)

    full = pl.concat(parts)
    full.write_parquet(out_p, compression="zstd")
    print(f"[table3] Saved {out_p} ({len(full):,} rows, {full['molecule_id'].n_unique()} mols) in {time.time() - t0:.1f}s", flush=True)
    return full


def main() -> None:
    t0 = time.time()
    ext_idx, src_masks = load_extlib_index_and_masks()
    cat_df = cv_eval.load_candidate_catalog()
    cat_by_ik = {r["canon_ik14"]: r for r in cat_df.iter_rows(named=True)}

    t1 = build_table1_panel_10way(ext_idx, src_masks, cat_by_ik)
    t2 = build_table2_val_enveda_np_full(ext_idx, cat_by_ik)
    t3 = build_table3_5fold_invfp(ext_idx, src_masks, cat_df)

    print(
        f"\n=== ALL 3 OOF TABLES BUILT IN {time.time() - t0:.1f}s ===\n"
        f"  1. oof_panel_10way_fold0.parquet : {len(t1):,} rows ({t1['molecule_id'].n_unique()} mols)\n"
        f"  2. oof_val_enveda_np_full.parquet: {len(t2):,} rows ({t2['molecule_id'].n_unique()} mols)\n"
        f"  3. oof_5fold_invfp.parquet       : {len(t3):,} rows ({t3['molecule_id'].n_unique()} mols)",
        flush=True,
    )


if __name__ == "__main__":
    main()
