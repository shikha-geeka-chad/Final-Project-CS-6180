#!/usr/bin/env python3
"""Precompute frozen molecule & spectrum representations for 5-Fold All-Polarity Ace-MSAlign+.

Uses GPUs 0..4 ONLY (never touches GPU 5, 6, or 7!) and 24 CPU workers.
Produces `/workspace/casmi26/data/msalign_cache/`:
  1. Unified 849K molecule table (`mol_index.parquet`) + hard same-formula / mass decoy index
  2. `mol_moldeberta.npy` (849K x 768, fp16) — SaeedLab/MolDeBERTa-base-123M-mtr
  3. `mol_chemberta.npy`  (849K x 384, fp16) — DeepChem/ChemBERTa-77M-MTR
  4. `mol_rdkit2d.npy`    (849K x 48, fp32)  — standardized physicochemical & functional descriptors
  5. `mol_fp10226_packed.npy` (849K x 1279, uint8) — unified 10,226-bit fingerprints
  6. ~1.4M high-diversity all-polarity spectra (`spec_meta.npz`) + `spec_dreams_emb.npy` (fp16, 1024-d)
  7. Per-fold molecule-level `q_dreams` (512-d) & `q_s2fv2` (512-d) from our 5-fold DreaMS-10226 & Spec2FP-10226 v2
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import multiprocessing as mp
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import torch

ROOT = Path("/workspace/casmi26")
PACKED_DIR = ROOT / "data" / "packed_spectra"
EXTLIB_DIR = PACKED_DIR / "extlib_mega_10226_all"
BENCH_DIR = ROOT / "data" / "cv_benchmark"
CACHE_DIR = ROOT / "data" / "msalign_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

OOF464_P = Path("/tmp/ace_v8_oof464_enriched.parquet")
DREAMS_EMB_CKPT = ROOT / "external" / "dreams" / "embedding_model.ckpt"
MOLDEBERTA_ID = "SaeedLab/MolDeBERTa-base-123M-mtr"
MOLDEBERTA_REV = "7d06a5f39098837a6f33ed095e2fa7706e30f8b9"
CHEMBERTA_ID = "DeepChem/ChemBERTa-77M-MTR"

GPUS = [0, 1, 2, 3, 4]  # Strictly subset of 0..6; GPUs 5,6 busy & GPU 7 strictly reserved!

# 48 RDKit 2D physicochemical & functional group descriptors (isomer-discriminating!)
SMARTS_PATTERNS = [
    "[CX3](=O)[OX2H1]",        # carboxylic acid
    "[CX3](=O)[OX2][#6]",      # ester
    "[CX3](=O)[NX3]",          # amide
    "[CX3]=[OX1]",             # carbonyl
    "[OX2H]",                  # hydroxyl
    "[OX2H][cX3]:[c]",         # phenol
    "[OD2]([#6])[#6]",         # ether
    "[NX3;H2,H1;!$(NC=O)]",    # primary/secondary amine
    "[NX3;H0;!$(NC=O);!$([N+](=O)[O-])]",  # tertiary amine
    "[$([NX3](=O)=O),$([NX3+](=O)[O-])]",  # nitro
    "[SX4](=O)(=O)",           # sulfone/sulfonamide
    "[PX4](=O)",               # phosphate/phosphonate
    "[#7;a]",                  # aromatic nitrogen
    "[#8;a]",                  # aromatic oxygen
    "[#16;a]",                 # aromatic sulfur
    "[F,Cl,Br,I]",             # halogen
    "[CX2]#[NX1]",             # nitrile
    "[CX3]=[CX3]",             # alkene
]


def _rdkit2d_worker(smiles_chunk: list[str]) -> np.ndarray:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, GraphDescriptors, Lipinski, QED, rdMolDescriptors

    RDLogger.DisableLog("rdApp.*")
    smarts_mols = [Chem.MolFromSmarts(p) for p in SMARTS_PATTERNS]
    out = np.zeros((len(smiles_chunk), 48), dtype=np.float32)
    for i, smi in enumerate(smiles_chunk):
        m = Chem.MolFromSmiles(smi) if smi else None
        if m is None:
            continue
        try:
            em = float(Descriptors.ExactMolWt(m))
            ha = float(m.GetNumHeavyAtoms())
            out[i, 0] = math.log1p(max(0.0, em))
            out[i, 1] = em - round(em)
            out[i, 2] = ha / 50.0
            out[i, 3] = float(Descriptors.MolLogP(m))
            out[i, 4] = float(Descriptors.TPSA(m)) / 100.0
            out[i, 5] = float(rdMolDescriptors.CalcNumHBD(m))
            out[i, 6] = float(rdMolDescriptors.CalcNumHBA(m))
            out[i, 7] = float(rdMolDescriptors.CalcNumRotatableBonds(m))
            out[i, 8] = float(rdMolDescriptors.CalcFractionCSP3(m))
            out[i, 9] = float(rdMolDescriptors.CalcNumRings(m))
            out[i, 10] = float(rdMolDescriptors.CalcNumAromaticRings(m))
            out[i, 11] = float(rdMolDescriptors.CalcNumAliphaticRings(m))
            out[i, 12] = float(rdMolDescriptors.CalcNumSaturatedRings(m))
            out[i, 13] = float(rdMolDescriptors.CalcNumHeterocycles(m))
            out[i, 14] = float(rdMolDescriptors.CalcNumAromaticHeterocycles(m))
            out[i, 15] = float(rdMolDescriptors.CalcNumBridgeheadAtoms(m))
            out[i, 16] = float(rdMolDescriptors.CalcNumSpiroAtoms(m))
            out[i, 17] = float(rdMolDescriptors.CalcLabuteASA(m)) / 100.0
            out[i, 18] = float(QED.qed(m))
            out[i, 19] = math.log1p(max(0.0, float(GraphDescriptors.BertzCT(m))))
            out[i, 20] = float(GraphDescriptors.HallKierAlpha(m))
            out[i, 21] = float(GraphDescriptors.Kappa1(m)) / 20.0
            out[i, 22] = float(GraphDescriptors.Kappa2(m)) / 20.0
            out[i, 23] = float(GraphDescriptors.Chi0v(m)) / 20.0
            out[i, 24] = float(GraphDescriptors.Chi1v(m)) / 20.0
            # Element counts
            el = defaultdict(int)
            for a in m.GetAtoms():
                el[a.GetAtomicNum()] += 1
            out[i, 25] = el[6] / 30.0   # C
            out[i, 26] = el[7] / 10.0   # N
            out[i, 27] = el[8] / 10.0   # O
            out[i, 28] = el[16] / 5.0   # S
            out[i, 29] = el[15] / 5.0   # P
            # Functional groups (18 SMARTS -> indices 30..47)
            for j, pat in enumerate(smarts_mols):
                if pat is not None:
                    out[i, 30 + j] = float(min(10, len(m.GetSubstructMatches(pat))))
        except Exception:
            pass
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    return out


def compute_rdkit2d_parallel(smiles_list: list[str], n_workers: int = 24) -> np.ndarray:
    chunk = max(1, (len(smiles_list) + n_workers * 4 - 1) // (n_workers * 4))
    chunks = [smiles_list[i : i + chunk] for i in range(0, len(smiles_list), chunk)]
    mats = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for res in ex.map(_rdkit2d_worker, chunks):
            mats.append(res)
    return np.concatenate(mats, axis=0)


def stage1_build_molecules() -> None:
    t0 = time.time()
    mol_pq = CACHE_DIR / "mol_index.parquet"
    rd2d_p = CACHE_DIR / "mol_rdkit2d.npy"
    fp_p = CACHE_DIR / "mol_fp10226_packed.npy"
    decoy_p = CACHE_DIR / "decoy_index.npz"
    if mol_pq.exists() and rd2d_p.exists() and fp_p.exists() and decoy_p.exists():
        print("[stage1] Molecule table, RDKit2D, FP10226, and decoy index already exist; skipping.", flush=True)
        return

    print("[stage1] Building unified 849K molecule table + FP10226 + RDKit2D + decoy index...", flush=True)
    u_tr = pl.read_parquet(PACKED_DIR / "unique_canon_mols.parquet", columns=["mol_idx", "canon_ik14", "canon_smiles", "canon_formula", "exact_mass", "fold", "is_enveda_np"])
    u_ex = pl.read_parquet(EXTLIB_DIR / "unique_ext_mols.parquet", columns=["ext_mol_idx", "canon_ik14", "canon_smiles", "canon_formula", "exact_mass"])
    u_ca = pl.read_parquet(BENCH_DIR / "candidate_catalog.parquet", columns=["cand_idx", "canon_ik14", "canon_smiles", "canon_formula", "exact_mass"])
    enp_gt = pl.read_parquet(BENCH_DIR / "val_enveda_np_gt.parquet", columns=["canon_ik14"])
    enp_iks = set(enp_gt["canon_ik14"].to_list())

    # Fold-0..4 GT files (ensure all heldout val_enveda_np are marked)
    o464 = pd.read_parquet(OOF464_P, columns=["canon_ik14", "canon_smiles", "exact_mass"]).drop_duplicates("canon_ik14")

    # Build master dict keyed by canon_ik14
    records: dict[str, dict[str, Any]] = {}
    for r in u_ca.iter_rows(named=True):
        ik = str(r["canon_ik14"])
        records[ik] = {
            "canon_ik14": ik,
            "canon_smiles": str(r["canon_smiles"]),
            "canon_formula": str(r["canon_formula"] or ""),
            "exact_mass": float(r["exact_mass"]),
            "fold": -1,
            "is_enveda_np": ik in enp_iks,
            "train_mol_idx": -1,
            "ext_mol_idx": -1,
            "cand_idx": int(r["cand_idx"]),
        }
    for r in u_tr.iter_rows(named=True):
        ik = str(r["canon_ik14"])
        rec = records.get(ik)
        if rec is None:
            rec = {
                "canon_ik14": ik,
                "canon_smiles": str(r["canon_smiles"]),
                "canon_formula": str(r["canon_formula"] or ""),
                "exact_mass": float(r["exact_mass"]),
                "fold": int(r["fold"]),
                "is_enveda_np": bool(r["is_enveda_np"]) or (ik in enp_iks),
                "train_mol_idx": int(r["mol_idx"]),
                "ext_mol_idx": -1,
                "cand_idx": -1,
            }
            records[ik] = rec
        else:
            rec["fold"] = int(r["fold"])
            rec["is_enveda_np"] = rec["is_enveda_np"] or bool(r["is_enveda_np"])
            rec["train_mol_idx"] = int(r["mol_idx"])
            if not rec["canon_formula"] and r["canon_formula"]:
                rec["canon_formula"] = str(r["canon_formula"])
    for r in u_ex.iter_rows(named=True):
        ik = str(r["canon_ik14"])
        rec = records.get(ik)
        if rec is None:
            rec = {
                "canon_ik14": ik,
                "canon_smiles": str(r["canon_smiles"]),
                "canon_formula": str(r["canon_formula"] or ""),
                "exact_mass": float(r["exact_mass"]),
                "fold": -1,
                "is_enveda_np": ik in enp_iks,
                "train_mol_idx": -1,
                "ext_mol_idx": int(r["ext_mol_idx"]),
                "cand_idx": -1,
            }
            records[ik] = rec
        else:
            rec["ext_mol_idx"] = int(r["ext_mol_idx"])
            if not rec["canon_formula"] and r["canon_formula"]:
                rec["canon_formula"] = str(r["canon_formula"])

    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, rdMolDescriptors
    RDLogger.DisableLog("rdApp.*")
    extra_o464 = 0
    for r in o464.itertuples(index=False):
        ik = str(r.canon_ik14)
        if ik not in records:
            smi = str(r.canon_smiles)
            m = Chem.MolFromSmiles(smi)
            form = rdMolDescriptors.CalcMolFormula(m) if m is not None else ""
            em = float(Descriptors.ExactMolWt(m)) if m is not None else float(r.exact_mass)
            records[ik] = {
                "canon_ik14": ik,
                "canon_smiles": smi,
                "canon_formula": form,
                "exact_mass": em,
                "fold": -1,
                "is_enveda_np": ik in enp_iks,
                "train_mol_idx": -1,
                "ext_mol_idx": -1,
                "cand_idx": -1,
            }
            extra_o464 += 1

    rows = list(records.values())
    n_mol = len(rows)
    for uid, rec in enumerate(rows):
        rec["uid"] = uid
    mol_df = pl.DataFrame(rows)
    mol_df.write_parquet(mol_pq)
    print(f"[stage1] Wrote mol_index.parquet: {n_mol:,} unique molecules (extra_o464={extra_o464}) ({time.time()-t0:.1f}s)", flush=True)

    # Assemble unified fp10226_packed.npy (n_mol, 1279) uint8
    ca_fp = np.load(BENCH_DIR / "cand_fp10226_packed.npy", mmap_mode="r")
    tr_fp = np.load(PACKED_DIR / "fp10226_packed.npy", mmap_mode="r")
    ex_fp = np.load(EXTLIB_DIR / "fp10226_packed.npy", mmap_mode="r")
    fp_all = np.zeros((n_mol, 1279), dtype=np.uint8)
    c_idx = mol_df["cand_idx"].to_numpy()
    t_idx = mol_df["train_mol_idx"].to_numpy()
    e_idx = mol_df["ext_mol_idx"].to_numpy()

    m_c = c_idx >= 0
    fp_all[m_c] = ca_fp[c_idx[m_c]]
    m_t = (~m_c) & (t_idx >= 0)
    if m_t.any():
        fp_all[m_t] = tr_fp[t_idx[m_t]]
    m_e = (~m_c) & (~m_t) & (e_idx >= 0)
    if m_e.any():
        fp_all[m_e] = ex_fp[e_idx[m_e]]
    m_rem = (~m_c) & (~m_t) & (~m_e)
    if m_rem.any():
        sys.path.insert(0, str(ROOT / "src"))
        from fp_10226_spec import compute_fp_10226_batch
        rem_uids = np.where(m_rem)[0]
        rem_smis = [rows[u]["canon_smiles"] for u in rem_uids.tolist()]
        fp_rem, _ = compute_fp_10226_batch(rem_smis, n_workers=8)
        fp_all[rem_uids] = fp_rem
        print(f"[stage1] Computed FP10226 for {len(rem_uids)} extra OOF464 molecules", flush=True)
    np.save(fp_p, fp_all)
    del fp_all
    print(f"[stage1] Saved mol_fp10226_packed.npy ({time.time()-t0:.1f}s)", flush=True)

    # Compute 48-d RDKit2D descriptors
    smis = mol_df["canon_smiles"].to_list()
    rd2d = compute_rdkit2d_parallel(smis, n_workers=24)
    # Standardize using robust clip + mean/std on all molecules
    mu = rd2d.mean(axis=0, keepdims=True)
    sd = np.maximum(rd2d.std(axis=0, keepdims=True), 1e-4)
    rd2d_std = np.clip((rd2d - mu) / sd, -10.0, 10.0).astype(np.float32)
    np.save(rd2d_p, rd2d_std)
    np.savez(CACHE_DIR / "rdkit2d_scaler.npz", mean=mu.astype(np.float32), std=sd.astype(np.float32))
    print(f"[stage1] Saved mol_rdkit2d.npy {rd2d_std.shape} ({time.time()-t0:.1f}s)", flush=True)

    # Build hard same-formula & exact-mass sorted decoy index
    forms = mol_df["canon_formula"].to_list()
    masses = mol_df["exact_mass"].to_numpy().astype(np.float32)
    f_to_uids: dict[str, list[int]] = defaultdict(list)
    for u, f in enumerate(forms):
        if f:
            f_to_uids[f].append(u)
    f_list = sorted(f_to_uids.keys())
    f_to_id = {f: i for i, f in enumerate(f_list)}
    mol_fid = np.array([f_to_id.get(f, -1) for f in forms], dtype=np.int32)
    f_offsets = np.zeros(len(f_list) + 1, dtype=np.int32)
    flat_uids = []
    for i, f in enumerate(f_list):
        ul = f_to_uids[f]
        flat_uids.extend(ul)
        f_offsets[i + 1] = len(flat_uids)
    f_uids = np.array(flat_uids, dtype=np.int32)
    mass_order = np.argsort(masses, kind="mergesort").astype(np.int32)
    mass_sorted = masses[mass_order]
    np.savez(
        decoy_p,
        mol_fid=mol_fid,
        f_offsets=f_offsets,
        f_uids=f_uids,
        mass_order=mass_order,
        mass_sorted=mass_sorted,
    )
    print(f"[stage1] Saved decoy_index.npz: {len(f_list):,} formulas ({time.time()-t0:.1f}s)", flush=True)


def _encode_mol_lm_worker(rank: int, gpu_id: int, model_kind: str, smis_slice: list[str], out_path: str) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    import torch
    from transformers import AutoModel, AutoTokenizer

    device = torch.device("cuda:0")
    if model_kind == "moldeberta":
        tok = AutoTokenizer.from_pretrained(MOLDEBERTA_ID, revision=MOLDEBERTA_REV)
        mdl = AutoModel.from_pretrained(MOLDEBERTA_ID, revision=MOLDEBERTA_REV, use_safetensors=True).eval().to(device)
        max_len = min(int(mdl.config.max_position_embeddings), int(tok.model_max_length), 256)
        dim = 768
        bs = 512
    else:
        tok = AutoTokenizer.from_pretrained(CHEMBERTA_ID)
        mdl = AutoModel.from_pretrained(CHEMBERTA_ID).eval().to(device)
        max_len = min(int(mdl.config.max_position_embeddings), int(tok.model_max_length), 256)
        dim = 384
        bs = 1024

    # Sort by length for 2.5x faster transformer padding efficiency, then unsort!
    n = len(smis_slice)
    order = sorted(range(n), key=lambda i: len(smis_slice[i]))
    sorted_smis = [smis_slice[i] for i in order]
    out_sorted = np.zeros((n, dim), dtype=np.float16)

    t0 = time.time()
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for start in range(0, n, bs):
            end = min(n, start + bs)
            b = tok(sorted_smis[start:end], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
            b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
            h = mdl(**b).last_hidden_state[:, 0].float().cpu().numpy().astype(np.float16)
            out_sorted[start:end] = h
            if rank == 0 and ((start // bs) % 100 == 0 or end == n):
                print(f"  [{model_kind} gpu={gpu_id}] {end:,}/{n:,} ({time.time()-t0:.1f}s)", flush=True)

    out = np.empty_like(out_sorted)
    out[order] = out_sorted
    np.save(out_path, out)


def stage2_encode_mol_lms() -> None:
    mol_df = pl.read_parquet(CACHE_DIR / "mol_index.parquet", columns=["canon_smiles"])
    smis = mol_df["canon_smiles"].to_list()
    n = len(smis)
    ctx = mp.get_context("spawn")

    for kind, fname in (("moldeberta", "mol_moldeberta.npy"), ("chemberta", "mol_chemberta.npy")):
        final_p = CACHE_DIR / fname
        if final_p.exists():
            print(f"[stage2] {fname} already exists; skipping.", flush=True)
            continue
        t0 = time.time()
        print(f"[stage2] Encoding {n:,} molecules with {kind} across GPUs {GPUS}...", flush=True)
        n_g = len(GPUS)
        bounds = [int(round(i * n / n_g)) for i in range(n_g + 1)]
        part_paths = [str(CACHE_DIR / f"_tmp_{kind}_p{r}.npy") for r in range(n_g)]
        procs = []
        for r, gid in enumerate(GPUS):
            p = ctx.Process(target=_encode_mol_lm_worker, args=(r, gid, kind, smis[bounds[r] : bounds[r + 1]], part_paths[r]))
            p.start()
            procs.append(p)
        for p in procs:
            p.join()
            assert p.exitcode == 0, f"Worker failed for {kind} exit={p.exitcode}"
        parts = [np.load(pp) for pp in part_paths]
        full = np.concatenate(parts, axis=0)
        assert full.shape[0] == n and np.isfinite(full).all()
        np.save(final_p, full)
        for pp in part_paths:
            os.remove(pp)
        print(f"[stage2] Saved {fname} {full.shape} in {time.time()-t0:.1f}s", flush=True)


def _select_diverse_spectra_for_source(
    mol_spec_offsets: np.ndarray,
    mol_spec_indices: np.ndarray,
    polarity: np.ndarray,
    adduct_id: np.ndarray,
    ce_ev: np.ndarray,
    mol_to_uid: np.ndarray,
    max_per_mol: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    """Select up to max_per_mol maximally diverse spectra per molecule (prioritizing neg, non-[M+H]+, diverse CE)."""
    sel_rows: list[int] = []
    sel_uids: list[int] = []
    n_mols = len(mol_spec_offsets) - 1
    for m in range(n_mols):
        uid = int(mol_to_uid[m])
        if uid < 0:
            continue
        lo = int(mol_spec_offsets[m])
        hi = int(mol_spec_offsets[m + 1])
        if hi <= lo:
            continue
        idxs = mol_spec_indices[lo:hi]
        if len(idxs) <= max_per_mol:
            for r in idxs.tolist():
                sel_rows.append(int(r))
                sel_uids.append(uid)
            continue
        # Group by (polarity, adduct_id, ce_bucket) and round-robin prioritizing neg first!
        buckets: dict[tuple[int, int, int], list[int]] = defaultdict(list)
        for r in idxs.tolist():
            pol = int(polarity[r])
            ad = int(adduct_id[r])
            ce = float(ce_ev[r])
            ceb = -1 if (not math.isfinite(ce) or ce < 0) else (0 if ce < 18 else (1 if ce < 35 else 2))
            buckets[(pol, ad, ceb)].append(int(r))
        # Sort keys: negative polarity first (pol == 0 -> 0), then rare adducts (ad > 1), then diverse CE
        keys = sorted(buckets.keys(), key=lambda k: (0 if k[0] == 0 else 1, 0 if k[1] != 1 else 1, k[1], k[2]))
        chosen: list[int] = []
        round_i = 0
        while len(chosen) < max_per_mol:
            added = False
            for k in keys:
                lst = buckets[k]
                if round_i < len(lst):
                    chosen.append(lst[round_i])
                    added = True
                    if len(chosen) >= max_per_mol:
                        break
            if not added:
                break
            round_i += 1
        for r in chosen:
            sel_rows.append(r)
            sel_uids.append(uid)
    return np.array(sel_rows, dtype=np.int32), np.array(sel_uids, dtype=np.int32)


def _encode_dreams_worker(
    rank: int,
    gpu_id: int,
    src_flags: np.ndarray,
    orig_rows: np.ndarray,
    prec_mzs: np.ndarray,
    out_path: str,
) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    import torch
    sys.path.insert(0, str(ROOT / "src" / "models"))
    from bench_pretrained_msalign import DreaMSEmbeddingModel

    device = torch.device("cuda:0")
    model = DreaMSEmbeddingModel().to(device).eval()
    model.load_ckpt(DREAMS_EMB_CKPT)

    tr_mz = np.load(PACKED_DIR / "peak_mz.npy", mmap_mode="r")
    tr_it = np.load(PACKED_DIR / "peak_int.npy", mmap_mode="r")
    ex_mz = np.load(EXTLIB_DIR / "peak_mz.npy", mmap_mode="r")
    ex_it = np.load(EXTLIB_DIR / "peak_int.npy", mmap_mode="r")

    n = len(orig_rows)
    out = np.zeros((n, 1024), dtype=np.float16)
    bs = 512
    L = 101  # 1 precursor + up to 100 peaks (exact DreaMS_embedding spec!)
    t0 = time.time()
    buf = np.zeros((bs, L, 2), dtype=np.float32)

    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for start in range(0, n, bs):
            end = min(n, start + bs)
            b = end - start
            buf[:b].fill(0.0)
            sf = src_flags[start:end]
            rw = orig_rows[start:end]
            pm = prec_mzs[start:end]
            buf[:b, 0, 0] = pm
            buf[:b, 0, 1] = 1.1

            m0 = sf == 0
            if m0.any():
                r0 = rw[m0]
                mz0_full = tr_mz[r0].astype(np.float32)
                it0_full = tr_it[r0].astype(np.float32)
                # Keep top-100 MOST INTENSE peaks sorted by m/z (matching DreaMS_embedding exactly!)
                n0 = len(r0)
                mz0 = np.zeros((n0, 100), dtype=np.float32)
                it0 = np.zeros((n0, 100), dtype=np.float32)
                for ii in range(n0):
                    row_mz = mz0_full[ii]
                    row_it = it0_full[ii]
                    valid = (row_mz > 0.0) & (row_it > 0.0)
                    vmz = row_mz[valid]
                    vit = row_it[valid]
                    nv = len(vmz)
                    if nv > 100:
                        sel = np.argpartition(-vit, 100)[:100]
                        vmz = vmz[sel]
                        vit = vit[sel]
                        o = np.argsort(vmz)
                        vmz, vit = vmz[o], vit[o]
                        nv = 100
                    if nv > 0:
                        mx = float(vit.max())
                        if mx > 0.0:
                            vit = vit / mx
                        mz0[ii, :nv] = vmz
                        it0[ii, :nv] = vit
                buf[:b][m0, 1:101, 0] = mz0
                buf[:b][m0, 1:101, 1] = it0
            m1 = sf == 1
            if m1.any():
                r1 = rw[m1]
                mz1 = ex_mz[r1].astype(np.float32)
                it1 = ex_it[r1].astype(np.float32)
                mx1 = np.maximum(it1.max(axis=1, keepdims=True), 1e-12)
                it1 = it1 / mx1
                buf[:b][m1, 1:65, 0] = mz1
                buf[:b][m1, 1:65, 1] = it1

            x = torch.from_numpy(buf[:b]).to(device, non_blocking=True)
            _, h_hd = model(x)
            out[start:end] = h_hd.float().cpu().numpy().astype(np.float16)
            if rank == 0 and ((start // bs) % 100 == 0 or end == n):
                print(f"  [dreams_emb gpu={gpu_id}] {end:,}/{n:,} ({time.time()-t0:.1f}s)", flush=True)

    np.save(out_path, out)


def stage3_select_and_encode_spectra() -> None:
    meta_p = CACHE_DIR / "spec_meta.npz"
    emb_p = CACHE_DIR / "spec_dreams_emb.npy"
    if meta_p.exists() and emb_p.exists():
        print("[stage3] spec_meta.npz & spec_dreams_emb.npy already exist; skipping.", flush=True)
        return

    t0 = time.time()
    if meta_p.exists():
        print("[stage3] Reusing existing spec_meta.npz and re-encoding spec_dreams_emb.npy with top-100 intense peaks...", flush=True)
        m = np.load(meta_p)
        src_flags = m["src_flags"]
        orig_rows = m["orig_rows"]
        prec_mz = m["prec_mz"]
        n_tot = len(orig_rows)
    else:
        print("[stage3] Selecting high-diversity all-polarity spectra from train + ExtLib-Mega-Clean...", flush=True)
        mol_df = pl.read_parquet(CACHE_DIR / "mol_index.parquet", columns=["uid", "train_mol_idx", "ext_mol_idx", "exact_mass"])
        n_tr_mols = int(mol_df["train_mol_idx"].max()) + 1
        n_ex_mols = int(mol_df["ext_mol_idx"].max()) + 1
        tr_to_uid = np.full(n_tr_mols, -1, dtype=np.int32)
        ex_to_uid = np.full(n_ex_mols, -1, dtype=np.int32)
        uids = mol_df["uid"].to_numpy()
        tm = mol_df["train_mol_idx"].to_numpy()
        em = mol_df["ext_mol_idx"].to_numpy()
        tr_to_uid[tm[tm >= 0]] = uids[tm >= 0]
        ex_to_uid[em[em >= 0]] = uids[em >= 0]
        mol_mass = mol_df["exact_mass"].to_numpy().astype(np.float32)

        tr_off = np.load(PACKED_DIR / "mol_spec_offsets.npy")
        tr_idx = np.load(PACKED_DIR / "mol_spec_indices.npy")
        tr_pol = np.load(PACKED_DIR / "polarity.npy")
        tr_ad = np.load(PACKED_DIR / "adduct_id.npy")
        tr_ce = np.load(PACKED_DIR / "ce_ev.npy")
        tr_cem = np.load(PACKED_DIR / "ce_is_merged.npy")
        tr_pmz = np.load(PACKED_DIR / "precursor_mz.npy")
        tr_rows, tr_uids = _select_diverse_spectra_for_source(tr_off, tr_idx, tr_pol, tr_ad, tr_ce, tr_to_uid, max_per_mol=6)

        ex_off = np.load(EXTLIB_DIR / "mol_spec_offsets.npy")
        ex_idx = np.load(EXTLIB_DIR / "mol_spec_indices.npy")
        ex_pol = np.load(EXTLIB_DIR / "polarity.npy")
        ex_ad = np.load(EXTLIB_DIR / "adduct_id.npy")
        ex_ce = np.load(EXTLIB_DIR / "ce_ev.npy")
        ex_cem = np.load(EXTLIB_DIR / "ce_is_merged.npy")
        ex_pmz = np.load(EXTLIB_DIR / "precursor_mz.npy")
        ex_rows, ex_uids = _select_diverse_spectra_for_source(ex_off, ex_idx, ex_pol, ex_ad, ex_ce, ex_to_uid, max_per_mol=6)

        n_tr_s, n_ex_s = len(tr_rows), len(ex_rows)
        n_tot = n_tr_s + n_ex_s
        src_flags = np.concatenate([np.zeros(n_tr_s, dtype=np.uint8), np.ones(n_ex_s, dtype=np.uint8)])
        orig_rows = np.concatenate([tr_rows, ex_rows]).astype(np.int32)
        mol_uids = np.concatenate([tr_uids, ex_uids]).astype(np.int32)
        polarity = np.concatenate([tr_pol[tr_rows], ex_pol[ex_rows]]).astype(np.int8)
        adduct_id = np.concatenate([tr_ad[tr_rows], ex_ad[ex_rows]]).astype(np.int16)
        ce_ev = np.concatenate([tr_ce[tr_rows], ex_ce[ex_rows]]).astype(np.float32)
        ce_is_merged = np.concatenate([tr_cem[tr_rows], ex_cem[ex_rows]]).astype(np.uint8)
        prec_mz = np.concatenate([tr_pmz[tr_rows], ex_pmz[ex_rows]]).astype(np.float32)
        exact_mass = mol_mass[mol_uids]

        n_neg = int((polarity == 0).sum())
        print(f"[stage3] Selected {n_tot:,} diverse spectra (train={n_tr_s:,}, extlib={n_ex_s:,}, neg={n_neg:,} [{100*n_neg/n_tot:.1f}%]) ({time.time()-t0:.1f}s)", flush=True)
        np.savez(
            meta_p,
            src_flags=src_flags,
            orig_rows=orig_rows,
            mol_uids=mol_uids,
            polarity=polarity,
            adduct_id=adduct_id,
            ce_ev=ce_ev,
            ce_is_merged=ce_is_merged,
            prec_mz=prec_mz,
            exact_mass=exact_mass,
        )

    # Encode with DreaMS_embedding across GPUs 0..4
    ctx = mp.get_context("spawn")
    n_g = len(GPUS)
    bounds = [int(round(i * n_tot / n_g)) for i in range(n_g + 1)]
    part_paths = [str(CACHE_DIR / f"_tmp_dreams_p{r}.npy") for r in range(n_g)]
    procs = []
    for r, gid in enumerate(GPUS):
        s, e = bounds[r], bounds[r + 1]
        p = ctx.Process(
            target=_encode_dreams_worker,
            args=(r, gid, src_flags[s:e], orig_rows[s:e], prec_mz[s:e], part_paths[r]),
        )
        p.start()
        procs.append(p)
    for p in procs:
        p.join()
        assert p.exitcode == 0, f"DreaMS worker failed exit={p.exitcode}"
    parts = [np.load(pp) for pp in part_paths]
    full = np.concatenate(parts, axis=0)
    assert full.shape == (n_tot, 1024) and np.isfinite(full).all()
    np.save(emb_p, full)
    for pp in part_paths:
        os.remove(pp)
    print(f"[stage3] Saved spec_dreams_emb.npy {full.shape} in {time.time()-t0:.1f}s", flush=True)


def _extract_penult_fold_worker(fold: int, gpu_id: int) -> None:
    """Extract molecule-level q_dreams (512-d) and q_s2fv2 (512-d) for fold k on GPU gpu_id."""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    import torch
    sys.path.insert(0, str(ROOT / "submit"))
    import ace_v6_ext as av6
    import ace_v7_ext as av7

    out_p = CACHE_DIR / f"mol_penult_fold{fold}.npz"
    if out_p.exists():
        print(f"[stage4 fold{fold}] Already exists; skipping.", flush=True)
        return

    t0 = time.time()
    device = torch.device("cuda:0")
    meta = np.load(CACHE_DIR / "spec_meta.npz")
    src_flags = meta["src_flags"]
    orig_rows = meta["orig_rows"]
    mol_uids = meta["mol_uids"]
    polarity = meta["polarity"]
    adduct_id = meta["adduct_id"]
    ce_ev = meta["ce_ev"]
    ce_is_merged = meta["ce_is_merged"]
    prec_mz = meta["prec_mz"]

    tr_mz = np.load(PACKED_DIR / "peak_mz.npy", mmap_mode="r")
    tr_it = np.load(PACKED_DIR / "peak_int.npy", mmap_mode="r")
    tr_np = np.load(PACKED_DIR / "n_peaks.npy", mmap_mode="r")
    tr_cmin = np.load(PACKED_DIR / "ce_min.npy", mmap_mode="r")
    tr_cmax = np.load(PACKED_DIR / "ce_max.npy", mmap_mode="r")

    ex_mz = np.load(EXTLIB_DIR / "peak_mz.npy", mmap_mode="r")
    ex_it = np.load(EXTLIB_DIR / "peak_int.npy", mmap_mode="r")
    ex_np = np.load(EXTLIB_DIR / "n_peaks.npy", mmap_mode="r")
    ex_cmin = np.load(EXTLIB_DIR / "ce_min.npy", mmap_mode="r")
    ex_cmax = np.load(EXTLIB_DIR / "ce_max.npy", mmap_mode="r")

    # Group selected spectra by unique mol_uid (cap bag size = 8)
    by_uid: dict[int, list[int]] = defaultdict(list)
    for si, u in enumerate(mol_uids.tolist()):
        if len(by_uid[u]) < 8:
            by_uid[u].append(si)
    uniq_uids = np.array(sorted(by_uid.keys()), dtype=np.int32)
    n_u = len(uniq_uids)

    dr_ckpt = ROOT / "checkpoints" / "dreams_10226" / f"fold{fold}" / "best_ema_fp16.pt"
    s2_ckpt = ROOT / "checkpoints" / "spec2fp_10226_v2" / f"fold{fold}" / "best_ema_fp16.pt"
    dr_mdl = av7.load_dreams_10226_checkpoint(str(dr_ckpt), device=device, mask_domain_shortcuts=True)
    s2_mdl = av6.load_spec2fp_10226_checkpoint(str(s2_ckpt), device=device, mask_domain_shortcuts=True)

    q_dr = np.zeros((n_u, 512), dtype=np.float16)
    q_s2 = np.zeros((n_u, 512), dtype=np.float16)

    mol_bs = 256
    with torch.inference_mode():
        for start in range(0, n_u, mol_bs):
            end = min(n_u, start + mol_bs)
            cur_uids = uniq_uids[start:end]
            s_list = []
            bag_mol = []
            bag_slot = []
            max_bag = 1
            for mi, u in enumerate(cur_uids.tolist()):
                sidxs = by_uid[u]
                max_bag = max(max_bag, len(sidxs))
                for sl, si in enumerate(sidxs):
                    s_list.append(si)
                    bag_mol.append(mi)
                    bag_slot.append(sl)
            s_arr = np.array(s_list, dtype=np.int64)
            sf = src_flags[s_arr]
            rw = orig_rows[s_arr]
            ns = len(s_arr)

            pmz = np.zeros((ns, 128), dtype=np.float32)
            pit = np.zeros((ns, 128), dtype=np.float32)
            npk = np.zeros(ns, dtype=np.int64)
            cmin = np.zeros(ns, dtype=np.float32)
            cmax = np.zeros(ns, dtype=np.float32)

            m0 = sf == 0
            if m0.any():
                r0 = rw[m0]
                pmz[m0] = tr_mz[r0].astype(np.float32)
                pit[m0] = tr_it[r0].astype(np.float32)
                npk[m0] = tr_np[r0].astype(np.int64)
                cmin[m0] = tr_cmin[r0].astype(np.float32)
                cmax[m0] = tr_cmax[r0].astype(np.float32)
            m1 = sf == 1
            if m1.any():
                r1 = rw[m1]
                pmz[m1, :64] = ex_mz[r1].astype(np.float32)
                pit[m1, :64] = ex_it[r1].astype(np.float32)
                npk[m1] = ex_np[r1].astype(np.int64)
                cmin[m1] = ex_cmin[r1].astype(np.float32)
                cmax[m1] = ex_cmax[r1].astype(np.float32)

            batch = {
                "peak_mz": torch.from_numpy(pmz).to(device),
                "peak_int": torch.from_numpy(pit).to(device),
                "n_peaks": torch.from_numpy(npk).to(device),
                "precursor_mz": torch.from_numpy(prec_mz[s_arr].astype(np.float32)).to(device),
                "adduct_id": torch.from_numpy(adduct_id[s_arr].astype(np.int64)).to(device),
                "polarity": torch.from_numpy(polarity[s_arr].astype(np.int64)).to(device),
                "ce_ev": torch.from_numpy(ce_ev[s_arr].astype(np.float32)).to(device),
                "ce_is_merged": torch.from_numpy(ce_is_merged[s_arr].astype(np.int64)).to(device),
                "ce_min": torch.from_numpy(cmin).to(device),
                "ce_max": torch.from_numpy(cmax).to(device),
                "inst_id": torch.zeros(ns, dtype=torch.long, device=device),
                "base_peak_log": torch.full((ns,), -1.0, dtype=torch.float32, device=device),
                "bag_mol_idx": torch.tensor(bag_mol, dtype=torch.long, device=device),
                "bag_slot_idx": torch.tensor(bag_slot, dtype=torch.long, device=device),
                "n_mols": end - start,
                "max_bag": max_bag,
            }
            with torch.amp.autocast("cuda", dtype=torch.float16):
                _, qd, _ = dr_mdl.forward_spectra_to_mol(batch)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, qs, _ = s2_mdl.forward_spectra_to_mol(batch)
            q_dr[start:end] = qd.float().cpu().numpy().astype(np.float16)
            q_s2[start:end] = qs.float().cpu().numpy().astype(np.float16)
            if fold == 0 and ((start // mol_bs) % 200 == 0 or end == n_u):
                print(f"  [stage4 fold0 gpu={gpu_id}] {end:,}/{n_u:,} mols ({time.time()-t0:.1f}s)", flush=True)

    np.savez(out_p, uids=uniq_uids, q_dreams=q_dr, q_s2fv2=q_s2)
    print(f"[stage4 fold{fold}] Saved {out_p} ({n_u:,} mols) in {time.time()-t0:.1f}s", flush=True)


def stage4_extract_penultimate_5fold() -> None:
    t0 = time.time()
    print(f"[stage4] Extracting 5-fold Pos+Neg DreaMS-10226 & Spec2FPv2 penultimate embeddings across GPUs {GPUS}...", flush=True)
    ctx = mp.get_context("spawn")
    procs = []
    for k, gid in enumerate(GPUS):
        p = ctx.Process(target=_extract_penult_fold_worker, args=(k, gid))
        p.start()
        procs.append(p)
    for p in procs:
        p.join()
        assert p.exitcode == 0, f"stage4 fold worker failed exit={p.exitcode}"
    print(f"[stage4] All 5 folds extracted in {time.time()-t0:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=str, default="all", choices=("all", "1", "2", "3", "4"))
    args = ap.parse_args()
    if args.stage in ("all", "1"):
        stage1_build_molecules()
    if args.stage in ("all", "2"):
        stage2_encode_mol_lms()
    if args.stage in ("all", "3"):
        stage3_select_and_encode_spectra()
    if args.stage in ("all", "4"):
        stage4_extract_penultimate_5fold()


if __name__ == "__main__":
    main()
