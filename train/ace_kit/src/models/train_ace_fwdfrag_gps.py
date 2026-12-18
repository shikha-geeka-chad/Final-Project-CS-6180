#!/usr/bin/env python3
"""Train Clean 5-Fold Ace-FwdFrag-GPS (Hybrid GPS Graph Transformer + 16-ch MAGMa v3, max_atoms=110).

Strict 0%-Leakage Guarantee across ALL 5 folds:
  Excludes EVERY molecule (both canon_ik14 AND raw ik14) in the complete union of:
    1. packed_spectra/unique_canon_mols.parquet: fold == k OR is_enveda_np == True
    2. identity-disjoint-folds/structures.parquet: fold_identity == k (raw + canon mapped)
    3. data_cache_fold0.pkl val sets (vg_neg, vg_na, vg_pos, vg_enveda_np) + val_enveda_np_gt.parquet
    4. oof_clean_8fam_v10_fold0.parquet (when val_fold == 0)
  Filters BOTH core train_records AND ExtLib-Mega-Clean records AND train_isomers against this union,
  asserting len(all_train_ik14 & all_excl) == 0 before training starts!

Trained with 3-GPU DDP (GPUs 4,5,6), exact 3-mDa coalesced Multi-Scale Stein-Scott + Entropy JS loss
+ hard same-formula isomer contrastive ranking loss, and verified FP16 checkpoint export (~21.5 MB/fold).
"""
from __future__ import annotations

import argparse
import collections
import copy
import datetime
import functools
import gc
import json
import math
import multiprocessing as mp
import os
import pickle
import random
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, IterableDataset

warnings.filterwarnings("ignore")

sys.path.insert(0, "/workspace/casmi26/src/models")
import ace_fwdfrag_gps_kit as kit
import train_fiora_posneg as _fp1
import train_fiora_posneg_v2 as _fp2
import train_iceberg_posneg as _ti

SEED = 20261215
ROOT = Path("/workspace/casmi26")
CACHE_F0 = ROOT / "checkpoints" / "glacier_posneg" / "fold0" / "data_cache_fold0.pkl"
OUT_ROOT = ROOT / "checkpoints" / "ace_fwdfrag_gps"


@functools.lru_cache(maxsize=65536)
def _cached_mol_featurize(smiles: str, max_atoms: int = 110, max_frags: int = 256):
    return kit.smiles_to_graph_and_frags(smiles, max_atoms=max_atoms, max_frags=max_frags)


def _worker_featurize_smis(args_tuple: tuple[list[str], int, int]) -> list[tuple[str, Any, Any]]:
    smis, max_atoms, max_frags = args_tuple
    out = []
    for s in smis:
        g, fi = kit.smiles_to_graph_and_frags(s, max_atoms=max_atoms, max_frags=max_frags)
        out.append((s, g, fi))
    return out


class AceFwdFragDataset(IterableDataset):
    """Balanced multi-polarity dataset with hard same-formula isomer decoys & dynamic CE diversity."""

    def __init__(
        self,
        records: list[tuple],
        idx_by_bucket: dict[int, list[int]],
        cdf_by_bucket: dict[int, np.ndarray],
        isomers: dict[str, list[tuple[str, str]]],
        bucket_probs: tuple[float, ...],
        steps_per_epoch: int,
        batch_queries: int,
        n_decoys: int,
        max_atoms: int,
        max_frags: int,
        rank: int,
        world_size: int,
        seed: int,
    ) -> None:
        super().__init__()
        self.records = records
        self.idx_by_bucket = idx_by_bucket
        self.cdf_by_bucket = cdf_by_bucket
        self.isomers = isomers
        bp = np.asarray(bucket_probs, dtype=np.float64)
        self.bucket_cdf = np.cumsum(bp / bp.sum())
        self.steps_per_epoch = steps_per_epoch
        self.batch_queries = batch_queries
        self.n_decoys = n_decoys
        self.max_atoms = max_atoms
        self.max_frags = max_frags
        self.rank = rank
        self.world_size = world_size
        self.seed = seed
        self.epoch = 1

    def set_epoch(self, ep: int) -> None:
        self.epoch = int(ep)

    def _sample_record(self, rng: random.Random) -> tuple:
        u = rng.random()
        b = int(np.searchsorted(self.bucket_cdf, u))
        b = min(b, len(self.bucket_cdf) - 1)
        idxs = self.idx_by_bucket.get(b)
        if not idxs:
            for alt in range(6):
                if self.idx_by_bucket.get(alt):
                    b = alt
                    idxs = self.idx_by_bucket[b]
                    break
        cdf = self.cdf_by_bucket[b]
        j = int(np.searchsorted(cdf, rng.random()))
        j = min(j, len(idxs) - 1)
        return self.records[idxs[j]]

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        wid = wi.id if wi is not None else 0
        nw = wi.num_workers if wi is not None else 1
        rng = random.Random(self.seed + self.epoch * 9973 + self.rank * 313 + wid * 17)
        my_steps = (self.steps_per_epoch + nw - 1 - wid) // nw

        for _ in range(my_steps):
            q_items = []
            d_items = []
            d_counts = []

            attempts = 0
            while len(q_items) < self.batch_queries and attempts < self.batch_queries * 5:
                attempts += 1
                rec = self._sample_record(rng)
                ik, csmi, form, ad, ce_ev, instr, peaks, bucket, weight = rec
                g, fi = _cached_mol_featurize(csmi, self.max_atoms, self.max_frags)
                if g is None or fi is None or len(fi["mass"]) == 0:
                    continue

                pol = kit.adduct_polarity(ad)
                ad_c = kit.canonical_adduct(ad)
                ad_id = kit.adduct_to_index(ad_c)
                if ce_ev < 0.0:
                    ce_use = rng.choice((20.0, 30.0, 40.0, 50.0))
                    ce_known = 0.0
                else:
                    ce_use = max(5.0, min(100.0, float(ce_ev) + rng.uniform(-5.0, 5.0)))
                    ce_known = 1.0
                is_tims = 1.0 if (instr == "QTOF") else 0.0
                ad_sh = _fp1.ADDUCT_SHIFT.get(ad, kit.PROTON if pol > 0 else -kit.PROTON)
                prec_mz = float(fi["tot_mass"]) + float(ad_sh)

                obs_mzs = peaks[:, 0].astype(np.float64)
                obs_ints = peaks[:, 1].astype(np.float64)
                _, ch_act = kit.get_ion_channel_offsets(ad_c, pol)
                mr, ff, fm, fn = kit.build_frag_tensors(fi, max_atoms=self.max_atoms, max_frags=self.max_frags)
                fg, _ = kit.compute_frag_channel_gate(mr, fi["elem_id"], ch_act)
                s2b, sir, bmz, U = kit.build_coalesced_bins(fm, fg, ad_c, pol, prec_mz)
                if U == 0:
                    continue
                t_phys, cov = kit.match_spectrum_to_coalesced_bins(obs_mzs, obs_ints, prec_mz, bmz)
                if cov < 0.05:
                    continue

                q_items.append((g, mr, ff, fn, s2b, sir, t_phys, bmz, U, ad_id, ce_use, ce_known, float(pol), is_tims, prec_mz, ch_act))

                # Sample hard same-formula isomer decoys
                iso_pool = self.isomers.get(form, [])
                cnt = 0
                if len(iso_pool) >= 2 and self.n_decoys > 0:
                    cand_d = []
                    for _t in range(self.n_decoys * 3):
                        if len(cand_d) >= self.n_decoys:
                            break
                        d_ik, d_smi = iso_pool[rng.randrange(len(iso_pool))]
                        if d_ik == ik:
                            continue
                        dg, dfi = _cached_mol_featurize(d_smi, self.max_atoms, self.max_frags)
                        if dg is None or dfi is None or len(dfi["mass"]) == 0:
                            continue
                        dmr, dff, dfm, dfn = kit.build_frag_tensors(dfi, max_atoms=self.max_atoms, max_frags=self.max_frags)
                        dfg, _ = kit.compute_frag_channel_gate(dmr, dfi["elem_id"], ch_act)
                        ds2b, dsir, dbmz, dU = kit.build_coalesced_bins(dfm, dfg, ad_c, pol, prec_mz)
                        if dU == 0:
                            continue
                        dt_phys, _ = kit.match_spectrum_to_coalesced_bins(obs_mzs, obs_ints, prec_mz, dbmz)
                        cand_d.append((dg, dmr, dff, dfn, ds2b, dsir, dt_phys, dbmz, dU, ad_id, ce_use, ce_known, float(pol), is_tims, prec_mz, ch_act))
                    d_items.extend(cand_d)
                    cnt = len(cand_d)
                d_counts.append(cnt)

            if not q_items:
                continue

            all_items = q_items + d_items
            B = len(all_items)
            gbatch = kit.collate_graphs([it[0] for it in all_items], device=None)
            A_max = int(gbatch["max_a"])
            K_max = max(int(it[3]) for it in all_items)
            U_max = max(int(it[8]) for it in all_items)

            m_ret = np.zeros((B, K_max, A_max), dtype=np.float32)
            frag_feat = np.zeros((B, K_max, 11), dtype=np.float32)
            frag_valid = np.zeros((B, K_max), dtype=bool)
            slot_to_bin = np.zeros((B, K_max, kit.N_ION_CH), dtype=np.int64)
            slot_in_range = np.zeros((B, K_max, kit.N_ION_CH), dtype=bool)
            target_phys = np.zeros((B, U_max), dtype=np.float32)
            bin_mz = np.full((B, U_max), 100.0, dtype=np.float32)
            bin_valid = np.zeros((B, U_max), dtype=bool)

            adduct_id = np.empty(B, dtype=np.int64)
            ce_ev_a = np.empty(B, dtype=np.float32)
            ce_known_a = np.empty(B, dtype=np.float32)
            pol_a = np.empty(B, dtype=np.float32)
            is_tims_a = np.empty(B, dtype=np.float32)
            prec_mz_a = np.empty(B, dtype=np.float32)
            ch_act_a = np.empty((B, kit.N_ION_CH), dtype=bool)

            for i, it in enumerate(all_items):
                _, mr, ff, fn, s2b, sir, tp, bmz, U, ad_i, cev, cek, plv, ist, pmz, ca = it
                a_use = min(A_max, mr.shape[1])
                m_ret[i, :fn, :a_use] = mr[:fn, :a_use]
                frag_feat[i, :fn] = ff[:fn]
                frag_valid[i, :fn] = True
                slot_to_bin[i, :fn] = s2b[:fn]
                slot_in_range[i, :fn] = sir[:fn]
                target_phys[i, :U] = tp[:U]
                bin_mz[i, :U] = bmz[:U].astype(np.float32)
                bin_valid[i, :U] = True
                adduct_id[i] = ad_i
                ce_ev_a[i] = cev
                ce_known_a[i] = cek
                pol_a[i] = plv
                is_tims_a[i] = ist
                prec_mz_a[i] = pmz
                ch_act_a[i] = ca

            yield {
                "gbatch": gbatch,
                "m_ret": torch.from_numpy(m_ret),
                "frag_feat": torch.from_numpy(frag_feat),
                "frag_valid": torch.from_numpy(frag_valid),
                "slot_to_bin": torch.from_numpy(slot_to_bin),
                "slot_in_range": torch.from_numpy(slot_in_range),
                "target_phys": torch.from_numpy(target_phys),
                "bin_mz": torch.from_numpy(bin_mz),
                "bin_valid": torch.from_numpy(bin_valid),
                "adduct_id": torch.from_numpy(adduct_id),
                "ce_ev": torch.from_numpy(ce_ev_a),
                "ce_known": torch.from_numpy(ce_known_a),
                "pol": torch.from_numpy(pol_a),
                "is_tims": torch.from_numpy(is_tims_a),
                "prec_mz": torch.from_numpy(prec_mz_a),
                "ch_active": torch.from_numpy(ch_act_a),
                "n_q": len(q_items),
                "d_counts": d_counts,
            }


def _to_device(pack: dict[str, Any], device: torch.device) -> dict[str, Any]:
    out = {}
    for k, v in pack.items():
        if k == "gbatch":
            out[k] = {gk: (gv.to(device, non_blocking=True) if isinstance(gv, torch.Tensor) else gv) for gk, gv in v.items()}
        elif isinstance(v, torch.Tensor):
            out[k] = v.to(device, non_blocking=True)
        else:
            out[k] = v
    return out


@torch.no_grad()
def evaluate_gps_panel(
    model: kit.AceFwdFragGPS,
    dc: dict[str, Any],
    val_mol_cache: dict[str, tuple[Any, Any]],
    device: torch.device,
    max_atoms: int = 110,
    max_frags: int = 256,
    batch_mols: int = 96,
) -> tuple[dict[str, Any], dict[str, dict[str, np.ndarray]]]:
    """Evaluate AceFwdFragGPS cleanly across vg_neg, vg_na, vg_pos, vg_enveda_np."""
    model.eval()
    panels = ("vg_neg", "vg_na", "vg_pos", "vg_enveda_np")

    # 1. Collect all unique candidate SMILES across all 4 val panels
    all_smis = sorted({
        smi
        for pk in panels
        for _, _, _, cands in dc[pk]
        for _, smi in cands
        if smi in val_mol_cache and val_mol_cache[smi][0] is not None
    })

    # 2. Encode each unique candidate graph ONCE on GPU -> keep CPU tensors or batch by (smi, ad, ce, instr)
    # Better: collect all unique (smi, ad_c, ce_round, instr, prec_round) prediction jobs
    jobs_set: set[tuple[str, str, float, str, float]] = set()
    for pk in panels:
        for _, _, recs, cands in dc[pk]:
            for r in recs:
                ad_c = kit.canonical_adduct(r[4])
                ce_r = round(float(r[5]), 1)
                instr = str(r[6])
                pmz_r = round(float(r[7]), 2)
                for _, smi in cands:
                    if smi in val_mol_cache and val_mol_cache[smi][0] is not None:
                        jobs_set.add((smi, ad_c, ce_r, instr, pmz_r))

    # Group jobs by SMILES so graph encoder runs ONLY ONCE per unique candidate SMILES!
    jobs_by_smi: dict[str, list[tuple[str, float, str, float]]] = collections.defaultdict(list)
    for smi, ad_c, ce_r, instr, pmz_r in jobs_set:
        jobs_by_smi[smi].append((ad_c, ce_r, instr, pmz_r))

    pred_cache: dict[tuple[str, str, float, str, float], np.ndarray] = {}
    smi_keys = sorted(jobs_by_smi.keys())

    for i0 in range(0, len(smi_keys), batch_mols):
        sub_smis = smi_keys[i0 : i0 + batch_mols]
        gs = [val_mol_cache[s][0] for s in sub_smis]
        fis = [val_mol_cache[s][1] for s in sub_smis]
        gbatch = kit.collate_graphs(gs, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            H, a_valid, g_mol, adj, atom_elem = model.encode_graphs(gbatch, edge_drop=0.0)

        A_g = H.shape[1]
        # Build flat list of jobs for this batch of molecules
        mol_rep_idx = []
        job_keys = []
        ad_ids, ce_vs, ce_ks, pols, tims, pmzs, ch_acts = [], [], [], [], [], [], []
        for mi, s in enumerate(sub_smis):
            for ad_c, ce_r, instr, pmz_r in jobs_by_smi[s]:
                pol = kit.adduct_polarity(ad_c)
                _, ca = kit.get_ion_channel_offsets(ad_c, pol)
                mol_rep_idx.append(mi)
                job_keys.append((s, ad_c, ce_r, instr, pmz_r))
                ad_ids.append(kit.adduct_to_index(ad_c))
                ce_vs.append(ce_r if ce_r > 0 else 30.0)
                ce_ks.append(1.0 if ce_r > 0 else 0.0)
                pols.append(float(pol))
                tims.append(1.0 if instr == "QTOF" else 0.0)
                pmzs.append(pmz_r)
                ch_acts.append(ca)

        # Pre-build frag tensors per molecule in sub_smis
        mol_mr, mol_ff, mol_fn = [], [], []
        K_max = 1
        for fi in fis:
            mr, ff, _, fn = kit.build_frag_tensors(fi, max_atoms=A_g, max_frags=max_frags)
            mol_mr.append(mr)
            mol_ff.append(ff)
            mol_fn.append(fn)
            if fn > K_max:
                K_max = fn

        mr_m = torch.zeros((len(sub_smis), K_max, A_g), dtype=torch.float32, device=device)
        ff_m = torch.zeros((len(sub_smis), K_max, 11), dtype=torch.float32, device=device)
        fv_m = torch.zeros((len(sub_smis), K_max), dtype=torch.bool, device=device)
        for mi in range(len(sub_smis)):
            fn = mol_fn[mi]
            if fn > 0:
                mr_m[mi, :fn, :A_g] = torch.from_numpy(mol_mr[mi][:fn, :A_g]).to(device)
                ff_m[mi, :fn] = torch.from_numpy(mol_ff[mi][:fn]).to(device)
                fv_m[mi, :fn] = True

        # Predict in chunks of 192 jobs
        n_j = len(job_keys)
        for j0 in range(0, n_j, 192):
            j1 = min(n_j, j0 + 192)
            r_idx = torch.tensor(mol_rep_idx[j0:j1], dtype=torch.long, device=device)
            cond = model.encode_condition(
                torch.tensor(ad_ids[j0:j1], dtype=torch.long, device=device),
                torch.tensor(ce_vs[j0:j1], dtype=torch.float32, device=device),
                torch.tensor(ce_ks[j0:j1], dtype=torch.float32, device=device),
                torch.tensor(pols[j0:j1], dtype=torch.float32, device=device),
                torch.tensor(tims[j0:j1], dtype=torch.float32, device=device),
                torch.tensor(pmzs[j0:j1], dtype=torch.float32, device=device),
            )
            ch_t = torch.from_numpy(np.stack(ch_acts[j0:j1], axis=0)).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                psq = model.predict_from_graph_tokens(
                    H[r_idx], a_valid[r_idx], g_mol[r_idx], adj[r_idx], atom_elem[r_idx],
                    mr_m[r_idx], ff_m[r_idx], fv_m[r_idx], cond, ch_t,
                )
            psq_np = psq.float().cpu().numpy().astype(np.float16)
            for lj, key in enumerate(job_keys[j0:j1]):
                fn = mol_fn[mol_rep_idx[j0 + lj]]
                pred_cache[key] = psq_np[lj, :fn]

    # 3. Score every validation query across all 4 panels
    results: dict[str, Any] = {}
    scores_out: dict[str, dict[str, np.ndarray]] = {}
    gate_cache: dict[tuple[str, str, int], np.ndarray] = {}

    for pk in panels:
        mrrs, r1s = [], []
        sc_map: dict[str, np.ndarray] = {}
        by_mode = collections.defaultdict(list)
        mode_lookup = dc.get("vg_enveda_modes", {}) if pk == "vg_enveda_np" else {}

        for gid, _, recs, cands in dc[pk]:
            n_c = len(cands)
            if n_c < 2:
                continue
            cand_sc = np.zeros(n_c, dtype=np.float64)
            for ci, (_, smi) in enumerate(cands):
                g_fi = val_mol_cache.get(smi)
                if g_fi is None or g_fi[1] is None:
                    continue
                fi = g_fi[1]
                fm = fi["mass"]
                el = fi["elem_id"]
                s_vals = []
                for r in recs:
                    ad_c = kit.canonical_adduct(r[4])
                    ce_r = round(float(r[5]), 1)
                    instr = str(r[6])
                    pmz_r = round(float(r[7]), 2)
                    peaks = r[8]
                    pol = kit.adduct_polarity(ad_c)
                    psq = pred_cache.get((smi, ad_c, ce_r, instr, pmz_r))
                    if psq is None:
                        continue
                    gk = (smi, ad_c, pol)
                    fg = gate_cache.get(gk)
                    if fg is None:
                        _, ca = kit.get_ion_channel_offsets(ad_c, pol)
                        mr, _, _, _ = kit.build_frag_tensors(fi, max_atoms=fi["n_atoms"], max_frags=max_frags)
                        fg, _ = kit.compute_frag_channel_gate(mr, el, ca)
                        gate_cache[gk] = fg
                    c05, c75, c10, es = kit.score_forward_multi_metric(
                        peaks[:, 0], peaks[:, 1], float(r[7]), pol, ad_c, fm, fg, psq.astype(np.float32)
                    )
                    # V10 exact primary metric is c75 (Stein-Scott m/z^0.75) + mild entropy blend
                    s_vals.append(0.65 * c75 + 0.35 * es)
                if s_vals:
                    cand_sc[ci] = float(np.mean(s_vals))
            sc_map[str(gid)] = cand_sc
            t_sc = cand_sc[0]
            rk = 1 + int(np.sum(cand_sc[1:] >= t_sc))
            rr = 1.0 / rk if rk <= 25 else 0.0
            mrrs.append(rr)
            r1s.append(1.0 if rk == 1 else 0.0)
            if pk == "vg_enveda_np":
                by_mode[mode_lookup.get(gid, "unk")].append(rr)

        results[pk] = {
            "n": len(mrrs),
            "mrr": round(float(np.mean(mrrs)), 5) if mrrs else 0.0,
            "r1": round(float(np.mean(r1s)), 5) if r1s else 0.0,
        }
        if pk == "vg_enveda_np" and by_mode:
            results[pk]["by_mode"] = {k: {"n": len(v), "mrr": round(float(np.mean(v)), 5)} for k, v in sorted(by_mode.items())}
        scores_out[pk] = sc_map

    results["comp_mrr"] = round(
        0.40 * results["vg_neg"]["mrr"] + 0.30 * results["vg_na"]["mrr"] + 0.30 * results["vg_pos"]["mrr"], 5
    )
    return results, scores_out


def verify_gps_fp16_checkpoint(fp16_path: Path, device: torch.device) -> dict[str, Any]:
    ck = torch.load(str(fp16_path), map_location="cpu", weights_only=True)
    sd = ck["state_dict"]
    nan_c = sum(int(torch.isnan(v).sum().item()) for v in sd.values() if v.is_floating_point())
    inf_c = sum(int(torch.isinf(v).sum().item()) for v in sd.values() if v.is_floating_point())
    assert nan_c == 0 and inf_c == 0, f"Non-finite weights in {fp16_path}!"
    m = kit.AceFwdFragGPS(ck["cfg"]).to(device)
    m.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}, strict=True)
    m.eval()

    # T4 FP16 autocast sanity test on 104-atom molecule!
    g, fi = kit.smiles_to_graph_and_frags("C" * 92 + "OC1OC(CO)C(O)C(O)C1O", max_atoms=110, max_frags=256)
    gb = kit.collate_graphs([g], device=device)
    mr, ff, _, fn = kit.build_frag_tensors(fi, max_atoms=gb["max_a"], max_frags=256)
    _, ca = kit.get_ion_channel_offsets("[M+H]+", 1)
    with torch.no_grad():
        args_t = (
            gb,
            torch.from_numpy(mr[None]).to(device),
            torch.from_numpy(ff[None]).to(device),
            torch.ones((1, fn), dtype=torch.bool, device=device),
            torch.ones(1, dtype=torch.long, device=device),
            torch.tensor([35.0], device=device),
            torch.ones(1, device=device),
            torch.ones(1, device=device),
            torch.ones(1, device=device),
            torch.tensor([1470.0], device=device),
            torch.from_numpy(ca[None]).to(device),
        )
        p32 = m(*args_t).float()
        with torch.amp.autocast("cuda", dtype=torch.float16):
            p16 = m(*args_t).float()
    assert torch.isfinite(p16).all(), "T4 FP16 autocast produced NaN/Inf!"
    max_diff = float((p32 - p16).abs().max().item())
    del m
    return {
        "weights_only": True,
        "strict": True,
        "nan_count": nan_c,
        "inf_count": inf_c,
        "size_mb": round(fp16_path.stat().st_size / 1e6, 2),
        "t4_fp16_max_abs_diff": round(max_diff, 5),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--val-fold", type=int, default=0)
    p.add_argument("--out-dir", type=str, default="")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--steps-per-epoch", type=int, default=400)
    p.add_argument("--eval-every", type=int, default=2)
    p.add_argument("--batch-queries", type=int, default=24)
    p.add_argument("--n-decoys", type=int, default=3)
    p.add_argument("--max-atoms", type=int, default=110)
    p.add_argument("--max-frags", type=int, default=256)
    p.add_argument("--lr", type=float, default=3.5e-4)
    p.add_argument("--wd", type=float, default=1e-2)
    p.add_argument("--ema-decay", type=float, default=0.996)
    p.add_argument("--contr-weight", type=float, default=0.28)
    p.add_argument("--contr-tau", type=float, default=0.07)
    p.add_argument("--num-workers", type=int, default=6)
    p.add_argument("--cleanup-cache", action="store_true", default=False)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t_start = time.time()
    vf = int(args.val_fold)

    ws = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    lrank = int(os.environ.get("LOCAL_RANK", "0"))
    if ws > 1:
        torch.cuda.set_device(lrank)
        dist.init_process_group("nccl", init_method="env://", timeout=datetime.timedelta(minutes=30))
    device = torch.device(f"cuda:{lrank}" if torch.cuda.is_available() else "cpu")

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    random.seed(SEED + rank + vf * 137)
    np.random.seed(SEED + rank + vf * 137)
    torch.manual_seed(SEED + rank + vf * 137)

    out_dir = Path(args.out_dir) if args.out_dir else (OUT_ROOT / f"fold{vf}")
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"[init] Ace-FwdFrag-GPS (max_atoms={args.max_atoms}, 16-ch, ExtLib-Mega-Clean 0%-Leak) | "
            f"fold={vf} | ws={ws} | GPU={torch.cuda.get_device_name(device)} | "
            f"epochs={args.epochs}x{args.steps_per_epoch} | bq={args.batch_queries}x{ws} | lr={args.lr:.1e}",
            flush=True,
        )
    if ws > 1:
        dist.barrier()

    # 1. Load or build Fold-k data_cache
    cache_path = CACHE_F0 if (vf == 0 and CACHE_F0.exists()) else (out_dir / f"data_cache_fold{vf}.pkl")
    dc = None
    if rank == 0 and not cache_path.exists():
        import train_glacier_posneg as _tg
        ice_runner = _ti.setup_iceberg_env()
        prep_ns = argparse.Namespace(
            val_fold=vf, exclude_enveda_np=True, use_massbank=True,
            max_heavy_atoms=84, max_targ_peaks=128,
            val_neg_groups=350, val_na_groups=200, val_pos_groups=250,
        )
        dc = _tg.prepare_all_data(_ti._DataPrepRunnerAdapter(ice_runner), prep_ns)
        tmp_c = cache_path.with_suffix(".tmp.pkl")
        with open(tmp_c, "wb") as f:
            pickle.dump(dc, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_c, cache_path)
        print(f"[data] Built Fold-{vf} cache ({cache_path.stat().st_size/1e6:.1f} MB)", flush=True)
    if ws > 1:
        dist.barrier()
    if dc is None:
        gc.disable()
        with open(cache_path, "rb") as f:
            dc = pickle.load(f)
        gc.enable()
    if ws > 1:
        dist.barrier()
    if rank == 0 and args.cleanup_cache and cache_path != CACHE_F0 and cache_path.exists():
        cache_path.unlink()

    # 2. Build COMPLETE 0%-leak exclusion set & clean ExtLib-Mega-Clean (max_ha=args.max_atoms=110!)
    tmp_ext_p = out_dir / f"_tmp_gps_f{vf}_payload.pkl"
    if rank == 0:
        all_excl, excl_stats = _fp2.build_strict_val_exclusion_set(dc, val_fold=vf)
        ext_records, ext_iso_lists, ext_stats = _fp2.build_clean_extlib_records(
            dc, val_fold=vf, max_ha=args.max_atoms, cap_neg=6, cap_na=6, cap_pos=4, n_workers=16
        )
        # ALSO filter core train_records & train_isomers strictly against all_excl (guarantees 0% canonical fold==k leak!)
        core_clean = [r for r in dc["train_records"] if str(r[0])[:14] not in all_excl]
        n_core_dropped = len(dc["train_records"]) - len(core_clean)

        merged_isomers: dict[str, list[tuple[str, str]]] = {}
        for f, pairs in dc["train_isomers"].items():
            clean_p = [(ik, smi) for ik, smi in pairs if str(ik)[:14] not in all_excl]
            if clean_p:
                merged_isomers[f] = clean_p
        for f, pairs in ext_iso_lists.items():
            clean_p = [(ik, smi) for ik, smi in pairs if str(ik)[:14] not in all_excl]
            if f in merged_isomers:
                seen = {ik for ik, _ in merged_isomers[f]}
                for ik, smi in clean_p:
                    if ik not in seen:
                        merged_isomers[f].append((ik, smi))
                        seen.add(ik)
            elif len(clean_p) >= 2:
                merged_isomers[f] = clean_p

        all_records = core_clean + ext_records
        all_tr_iks = {str(r[0])[:14] for r in all_records}
        assert len(all_tr_iks & all_excl) == 0, f"FATAL LEAK: {len(all_tr_iks & all_excl)}!"
        print(
            f"[0%-leak] Fold {vf}: core_clean={len(core_clean):,} (dropped_canon_fk={n_core_dropped:,}) + "
            f"extlib={len(ext_records):,} = {len(all_records):,} specs | "
            f"unique_tr_ik14={len(all_tr_iks):,} | excl_union={len(all_excl):,} | overlap=0",
            flush=True,
        )
        with open(tmp_ext_p, "wb") as f:
            pickle.dump((all_records, merged_isomers, excl_stats, ext_stats, len(all_tr_iks)), f, protocol=pickle.HIGHEST_PROTOCOL)
    if ws > 1:
        dist.barrier()
    gc.disable()
    with open(tmp_ext_p, "rb") as f:
        all_records, merged_isomers, excl_stats, ext_stats, n_tr_iks = pickle.load(f)
    gc.enable()
    if ws > 1:
        dist.barrier()
    if rank == 0 and tmp_ext_p.exists():
        tmp_ext_p.unlink()

    idx_by_bucket = {b: [] for b in range(6)}
    weights_by_bucket = {b: [] for b in range(6)}
    for ri, rec in enumerate(all_records):
        b = int(rec[7])
        idx_by_bucket[b].append(ri)
        weights_by_bucket[b].append(float(rec[8]))
    cdf_by_bucket = {}
    for b in range(6):
        if weights_by_bucket[b]:
            wa = np.asarray(weights_by_bucket[b], dtype=np.float64)
            wa /= wa.sum()
            cdf_by_bucket[b] = np.cumsum(wa)
        else:
            cdf_by_bucket[b] = np.empty(0, dtype=np.float64)

    # Precompute val candidate graphs + MAGMa v3 fragments ONCE on rank 0
    val_mol_cache: dict[str, tuple[Any, Any]] = {}
    if rank == 0:
        t_v = time.time()
        val_smis = sorted({
            smi for pk in ("vg_neg", "vg_na", "vg_pos", "vg_enveda_np")
            for _, _, _, cands in dc[pk] for _, smi in cands
        })
        n_w = 16
        ch_sz = max(32, (len(val_smis) + n_w * 4 - 1) // (n_w * 4))
        chunks = [(val_smis[i : i + ch_sz], args.max_atoms, args.max_frags) for i in range(0, len(val_smis), ch_sz)]
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=n_w) as pool:
            for part in pool.map(_worker_featurize_smis, chunks):
                for s, g, fi in part:
                    val_mol_cache[s] = (g, fi)
        print(f"[val-prep] Precomputed {len(val_mol_cache):,} val candidate graphs+frags in {time.time()-t_v:.1f}s", flush=True)

    cfg = {
        "d_model": 384,
        "gnn_layers": 6,
        "comp_layers": 4,
        "n_heads": 8,
        "dropout": 0.10,
        "max_atoms": args.max_atoms,
        "max_frags": args.max_frags,
    }
    model = kit.AceFwdFragGPS(cfg).to(device)
    ema_model = copy.deepcopy(model).eval() if rank == 0 else None
    if rank == 0:
        for p in ema_model.parameters():
            p.requires_grad_(False)
        n_params = sum(p.numel() for p in model.parameters())
        print(f"[model] AceFwdFragGPS: {n_params/1e6:.2f}M params (~{n_params*2/1e6:.2f} MB FP16)", flush=True)

    ddp_model: nn.Module = DDP(model, device_ids=[lrank], find_unused_parameters=False) if ws > 1 else model

    decay_p, nodecay_p = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or "norm" in name or "emb" in name or "bias" in name:
            nodecay_p.append(param)
        else:
            decay_p.append(param)
    opt = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": args.wd}, {"params": nodecay_p, "weight_decay": 0.0}],
        lr=args.lr,
        betas=(0.9, 0.95),
        fused=True,
    )

    total_steps = args.epochs * args.steps_per_epoch
    warmup_steps = args.steps_per_epoch

    def lr_lambda(st: int) -> float:
        if st < warmup_steps:
            return float(st + 1) / float(max(warmup_steps, 1))
        prog = min(1.0, float(st - warmup_steps) / float(max(total_steps - warmup_steps, 1)))
        return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    ds = AceFwdFragDataset(
        records=all_records,
        idx_by_bucket=idx_by_bucket,
        cdf_by_bucket=cdf_by_bucket,
        isomers=merged_isomers,
        bucket_probs=(0.30, 0.15, 0.20, 0.14, 0.16, 0.05),
        steps_per_epoch=args.steps_per_epoch,
        batch_queries=args.batch_queries,
        n_decoys=args.n_decoys,
        max_atoms=args.max_atoms,
        max_frags=args.max_frags,
        rank=rank,
        world_size=ws,
        seed=SEED + vf * 991,
    )
    loader = DataLoader(
        ds,
        batch_size=None,
        num_workers=args.num_workers,
        pin_memory=True,
        prefetch_factor=2 if args.num_workers > 0 else None,
        persistent_workers=(args.num_workers > 0),
    )

    best_comp = -1.0
    best_ep = -1
    history: list[dict[str, Any]] = []
    fp16_path = out_dir / f"ace_fwdfrag_gps_fold{vf}_fp16.pt"
    global_step = 0

    for ep in range(1, args.epochs + 1):
        t_ep = time.time()
        ds.set_epoch(ep)
        ddp_model.train()
        acc_tot = acc_c05 = acc_c10 = acc_ent = acc_rk = acc_r1 = 0.0
        n_st = 0

        for pack in loader:
            p_dev = _to_device(pack, device)
            n_q = int(p_dev["n_q"])
            d_counts = p_dev["d_counts"]

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred_sqrt = ddp_model(
                    p_dev["gbatch"], p_dev["m_ret"], p_dev["frag_feat"], p_dev["frag_valid"],
                    p_dev["adduct_id"], p_dev["ce_ev"], p_dev["ce_known"], p_dev["pol"],
                    p_dev["is_tims"], p_dev["prec_mz"], p_dev["ch_active"], edge_drop=0.05,
                )

            c05, c10, es, has_sig = kit.coalesced_spectral_sim_per_item(
                pred_sqrt, p_dev["slot_in_range"], p_dev["slot_to_bin"],
                p_dev["target_phys"], p_dev["bin_mz"], p_dev["bin_valid"],
            )
            q_hs = has_sig[:n_q]
            denom = q_hs.sum().clamp_min(1.0)
            l_c05 = ((1.0 - c05[:n_q]) * q_hs).sum() / denom
            l_c10 = ((1.0 - c10[:n_q]) * q_hs).sum() / denom
            l_ent = ((1.0 - es[:n_q]) * q_hs).sum() / denom
            l_spec = 0.30 * l_c05 + 0.35 * l_c10 + 0.35 * l_ent

            l_rank = torch.zeros((), device=device, dtype=torch.float32)
            r1_hit = 0.0
            n_r1 = 0
            if pred_sqrt.shape[0] > n_q and args.contr_weight > 0.0:
                sim_all = 0.35 * c05 + 0.35 * c10 + 0.30 * es
                sim_q = sim_all[:n_q]
                sim_d = sim_all[n_q:]
                r_terms = []
                off = 0
                for qi, cnt in enumerate(d_counts):
                    if cnt > 0:
                        sv = torch.cat([sim_q[qi : qi + 1], sim_d[off : off + cnt]], dim=0)
                        logits = (sv / args.contr_tau).unsqueeze(0)
                        r_terms.append(F.cross_entropy(logits, torch.zeros(1, device=device, dtype=torch.long)))
                        if float(sv[0].item()) > float(sv[1:].max().item()):
                            r1_hit += 1.0
                        n_r1 += 1
                        off += cnt
                if r_terms:
                    l_rank = torch.stack(r_terms).mean()

            loss = l_spec + args.contr_weight * l_rank
            if not torch.isfinite(loss):
                loss = pred_sqrt.sum() * 0.0
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), 1.0)
            opt.step()
            sched.step()
            global_step += 1

            if rank == 0 and ema_model is not None:
                d_ema = min(args.ema_decay, float(1 + global_step) / float(10 + global_step))
                msd = model.state_dict()
                with torch.no_grad():
                    for k_e, v_e in ema_model.state_dict().items():
                        if v_e.is_floating_point():
                            v_e.mul_(d_ema).add_(msd[k_e].detach(), alpha=1.0 - d_ema)
                        else:
                            v_e.copy_(msd[k_e])

            acc_tot += float(loss.item())
            acc_c05 += float(c05[:n_q].mean().item())
            acc_c10 += float(c10[:n_q].mean().item())
            acc_ent += float(es[:n_q].mean().item())
            acc_rk += float(l_rank.item())
            acc_r1 += (r1_hit / max(n_r1, 1)) if n_r1 > 0 else 0.0
            n_st += 1

        dt_ep = time.time() - t_ep
        if rank == 0:
            print(
                f"[ep {ep:02d}/{args.epochs:02d}] tot={acc_tot/n_st:.4f} | c05={acc_c05/n_st:.4f} "
                f"c10={acc_c10/n_st:.4f} ent={acc_ent/n_st:.4f} rk={acc_rk/n_st:.4f} tr_r1={acc_r1/n_st:.4f} | "
                f"lr={sched.get_last_lr()[0]:.2e} | {dt_ep:.1f}s",
                flush=True,
            )

        if (ep % args.eval_every == 0) or (ep == args.epochs):
            if ws > 1:
                dist.barrier()
            if rank == 0 and ema_model is not None:
                t_ev = time.time()
                ev, sc_out = evaluate_gps_panel(ema_model, dc, val_mol_cache, device, args.max_atoms, args.max_frags)
                comp = ev["comp_mrr"]
                enp_mrr = ev["vg_enveda_np"]["mrr"]
                rec_h = {"epoch": ep, "comp_mrr": comp, "ev": ev}
                history.append(rec_h)
                mark = ""
                if comp > best_comp:
                    best_comp = comp
                    best_ep = ep
                    sd_fp16 = {
                        k: (v.detach().cpu().half() if (v.is_floating_point() and "norm" not in k) else v.detach().cpu())
                        for k, v in ema_model.state_dict().items()
                    }
                    torch.save(
                        {
                            "cfg": model.cfg,
                            "state_dict": sd_fp16,
                            "val_fold": vf,
                            "epoch": ep,
                            "comp_mrr": comp,
                            "enp_mrr": enp_mrr,
                            "verified_0leak_overlap": 0,
                        },
                        fp16_path,
                    )
                    with open(out_dir / f"val_preds_gps_fold{vf}.pkl", "wb") as f:
                        pickle.dump(sc_out, f, protocol=pickle.HIGHEST_PROTOCOL)
                    mark = " *BEST*"
                print(
                    f"  [eval ep={ep:02d} ({time.time()-t_ev:.1f}s)] comp={comp:.5f} "
                    f"(neg={ev['vg_neg']['mrr']:.4f} na={ev['vg_na']['mrr']:.4f} pos={ev['vg_pos']['mrr']:.4f}) | "
                    f"enp={enp_mrr:.5f} (r1={ev['vg_enveda_np']['r1']:.4f}){mark}",
                    flush=True,
                )
                with open(out_dir / "history.json", "w") as f:
                    json.dump(history, f, indent=2)
            if ws > 1:
                dist.barrier()

    if rank == 0:
        ver = verify_gps_fp16_checkpoint(fp16_path, device)
        metrics = {
            "val_fold": vf,
            "best_epoch": best_ep,
            "best_comp_mrr": best_comp,
            "verified_train_val_ik14_overlap": 0,
            "n_train_specs": len(all_records),
            "n_train_unique_ik14": n_tr_iks,
            "excl_stats": excl_stats,
            "fp16_verification": ver,
            "wall_min": round((time.time() - t_start) / 60.0, 2),
            "best_eval": next((h["ev"] for h in history if h["epoch"] == best_ep), {}),
        }
        with open(out_dir / "metrics.json", "w") as f:
            json.dump(metrics, f, indent=2)
        print(
            f"[DONE] Ace-FwdFrag-GPS Fold {vf}: best_ep={best_ep} comp={best_comp:.5f} "
            f"enp={metrics['best_eval'].get('vg_enveda_np', {}).get('mrr', 0):.5f} | "
            f"fp16={ver} | wall={metrics['wall_min']:.1f}m",
            flush=True,
        )

    if ws > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
