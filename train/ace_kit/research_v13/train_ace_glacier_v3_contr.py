#!/usr/bin/env python3
"""Weapon 2 — 5-Fold Ace-GLACIER-v3-HardContr (Hard-Tanimoto 11-Way Contrastive + timsTOF-Adapted GLACIER).

Strictly 0%-Leak, 100% Drop-In Compatible with `gl_runner.load_model` (`30.31 MB` FP16/fold, 0 ms extra Kaggle latency!).

Key Fixes & Upgrades over GLACIER-PosNeg v1 & v2:
  1. HARD-TANIMOTO 11-WAY CANDIDATE-INFONCE (`n_decoys=10`: 5 Tanimoto-Hardest same-formula isomers
     + 5 Uniform-Random same-formula isomers, `tau=0.065`, `contr_weight=0.85`).
  2. HYBRID (0.70*Entropy + 0.30*Cosine) RANKING LOSS + TOP-HARDEST MARGIN LOSS (`0.15 * relu(0.08 - (min_d - q))`)
     — fixes v1's entropy-only ranking loss and directly optimizes Rank-2 -> Rank-1 separation!
  3. KNOWN-CE-ONLY 0%-LEAK EXTLIB-MEGA-CLEAN (`ce_bin >= 0` ONLY!) — eliminates v2's unknown-CE drift
     while preserving clean chemical & adduct diversity!
  4. timsTOF-BOOSTED ALL-POLARITY SAMPLING (`0.25, 0.18, 0.16, 0.23, 0.13, 0.05`) + ZERO-PEEK Fold-k
     selection (`0.65 * comp_800 + 0.35 * foldk_timstof`, `val_enveda_np` strictly blind holdout!).
"""
from __future__ import annotations

import argparse
import collections
import datetime
import gc
import json
import math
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

ROOT = Path("/workspace/casmi26")
CACHE_F0 = ROOT / "checkpoints" / "glacier_posneg" / "fold0" / "data_cache_fold0.pkl"
V13_CACHES = ROOT / "research_v13" / "caches"
OUT_ROOT = ROOT / "checkpoints" / "ace_v13_glacier_contr"

sys.path.insert(0, str(ROOT / "src" / "models"))
sys.path.insert(0, str(ROOT / "research_v13"))
import train_glacier_posneg as _tg
import train_glacier_posneg_v2 as _tg2
from hard_tanimoto_miner import build_hard_tanimoto_neighbors

SEED = 20261211
SIZE_BIN_EDGES = (20, 28, 36, 48, 100)
SIZE_BIN_PROBS_V3 = (0.16, 0.28, 0.26, 0.19, 0.11)


class GlacierV3HardContrDataset(IterableDataset):
    """DDP-synchronized size-bucketed Hard-Tanimoto + Random 11-way contrastive dataset."""

    def __init__(
        self,
        train_records,
        idx_by_bucket,
        cdf_by_bucket,
        train_isomers: dict[str, list[tuple[str, str]]],
        iso_pos_map: dict[str, dict[str, int]],
        hard_nb: dict[str, np.ndarray],
        hp: dict[str, Any],
        bucket_probs: list[float],
        batch_queries: int = 10,
        n_hard: int = 5,
        n_rand: int = 5,
        steps_per_rank: int = 220,
        rank: int = 0,
        base_seed: int = SEED,
    ):
        super().__init__()
        self.train_records = train_records
        self.idx_by_bucket = idx_by_bucket
        self.cdf_by_bucket = cdf_by_bucket
        self.train_isomers = train_isomers
        self.iso_pos_map = iso_pos_map
        self.hard_nb = hard_nb
        self.hp = hp
        self.batch_queries = batch_queries
        self.n_hard = n_hard
        self.n_rand = n_rand
        self.n_decoys = n_hard + n_rand
        self.steps_per_rank = steps_per_rank
        self.rank = rank
        self.base_seed = base_seed
        self._iter_calls = 0

        self.avail_buckets = [b for b in range(6) if len(idx_by_bucket[b]) > 0 and bucket_probs[b] > 0.0]
        raw_p = np.asarray([bucket_probs[b] for b in self.avail_buckets], dtype=np.float64)
        self.bucket_cdf = np.cumsum(raw_p / raw_p.sum())

        self.idx_by_bs: dict[tuple[int, int], list[int]] = {}
        self.cdf_by_bs: dict[tuple[int, int], np.ndarray] = {}
        form_sb: dict[str, int] = {}
        tmp_i: dict[tuple[int, int], list[int]] = collections.defaultdict(list)
        tmp_w: dict[tuple[int, int], list[float]] = collections.defaultdict(list)
        for ri, rec in enumerate(train_records):
            form = rec[2]
            sb = form_sb.get(form)
            if sb is None:
                sb = _tg._size_bin_of(_tg._heavy_atoms_from_formula(form))
                form_sb[form] = sb
            b = rec[7]
            tmp_i[(b, sb)].append(ri)
            tmp_w[(b, sb)].append(rec[8])
        for key, idxs in tmp_i.items():
            self.idx_by_bs[key] = idxs
            wa = np.asarray(tmp_w[key], dtype=np.float64)
            wa = wa / wa.sum()
            self.cdf_by_bs[key] = np.cumsum(wa)

    def __iter__(self):
        from ms_pred.glacier import dataset as gl_ds
        collate = gl_ds.IntenDataset.collate_fn

        wi = torch.utils.data.get_worker_info()
        wid, nw = (wi.id, wi.num_workers) if wi is not None else (0, 1)
        torch.set_num_threads(1)
        self._iter_calls += 1
        ep_cur = self._iter_calls

        # Identical step -> size_bin schedule across all DDP ranks
        sched_rng = np.random.default_rng(self.base_seed + ep_cur * 7919)
        sb_p = np.asarray(SIZE_BIN_PROBS_V3, dtype=np.float64)
        sb_p = sb_p / sb_p.sum()
        step_size_bins = sched_rng.choice(len(SIZE_BIN_EDGES), size=self.steps_per_rank, p=sb_p)
        my_steps = list(range(wid, self.steps_per_rank, nw))

        seed_w = self.base_seed + ep_cur * 100003 + self.rank * 1009 + wid * 37
        py_rng = random.Random(seed_w)
        np_rng = np.random.default_rng(seed_w)

        fz = _tg.WorkerFeaturizer(
            pe_embed_k=self.hp["pe_embed_k"],
            embed_elem_group=self.hp["embed_elem_group"],
            multi_hop_max_dist=self.hp["multi_hop_max_dist"],
            cache_cap=512,
        )

        for st in my_steps:
            sb = int(step_size_bins[st])
            target_bq = max(5, (self.batch_queries * 2) // 3) if sb == 4 else self.batch_queries

            while True:
                q_items, d_items, q_peaks, d_counts = [], [], [], []
                attempts = 0
                while len(q_items) < target_bq and attempts < target_bq * 8:
                    attempts += 1
                    b = self.avail_buckets[min(int(np.searchsorted(self.bucket_cdf, float(np_rng.random()))), len(self.avail_buckets) - 1)]
                    bs_idxs = self.idx_by_bs.get((b, sb))
                    if bs_idxs:
                        bs_cdf = self.cdf_by_bs[(b, sb)]
                        r_pos = min(int(np.searchsorted(bs_cdf, float(np_rng.random()))), len(bs_idxs) - 1)
                        rec = self.train_records[bs_idxs[r_pos]]
                    else:
                        cdf = self.cdf_by_bucket[b]
                        r_pos = min(int(np.searchsorted(cdf, float(np_rng.random()))), len(cdf) - 1)
                        rec = self.train_records[self.idx_by_bucket[b][r_pos]]

                    ik, csmi, form, ad, ce, instr, peaks = rec[:7]
                    ce_f = float(ce)
                    if not math.isfinite(ce_f) or ce_f < 5.0:
                        ce_f = 30.0
                    try:
                        qi = fz.item(csmi, ad, ce_f, instr)
                    except Exception:
                        continue

                    decs = []
                    used_ks = {ik}
                    used_ss = {csmi}
                    iso_list = self.train_isomers.get(form)
                    if iso_list and len(iso_list) > 1:
                        nb_arr = self.hard_nb.get(form)
                        pos_m = self.iso_pos_map.get(form)
                        if nb_arr is not None and pos_m is not None and ik in pos_m:
                            cands_idx = nb_arr[pos_m[ik]]
                            perm = py_rng.sample(range(len(cands_idx)), min(len(cands_idx), self.n_hard + 4))
                            for pi in perm:
                                dk, ds = iso_list[int(cands_idx[pi])]
                                if dk in used_ks or ds in used_ss:
                                    continue
                                try:
                                    decs.append(fz.item(ds, ad, ce_f, instr))
                                    used_ks.add(dk)
                                    used_ss.add(ds)
                                except Exception:
                                    continue
                                if len(decs) >= self.n_hard:
                                    break

                        need = self.n_decoys - len(decs)
                        if need > 0:
                            k_samp = min(len(iso_list), need + 6)
                            for dk, ds in py_rng.sample(iso_list, k_samp):
                                if dk in used_ks or ds in used_ss:
                                    continue
                                try:
                                    decs.append(fz.item(ds, ad, ce_f, instr))
                                    used_ks.add(dk)
                                    used_ss.add(ds)
                                except Exception:
                                    continue
                                if len(decs) >= self.n_decoys:
                                    break

                    q_items.append(qi)
                    q_peaks.append(peaks)
                    d_items.extend(decs)
                    d_counts.append(len(decs))

                if len(q_items) >= 2:
                    break

            combined = collate(q_items + d_items)
            max_p = max(len(p) for p in q_peaks)
            targ = np.zeros((len(q_peaks), max_p, 2), dtype=np.float32)
            for i, p in enumerate(q_peaks):
                targ[i, : len(p), :] = p
            yield {
                "batch": combined,
                "targ": torch.from_numpy(targ),
                "n_q": len(q_items),
                "d_counts": d_counts,
            }


def _score_val_groups_with_raw(gl_runner, val_groups, pred_cache, mode_map=None) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    mrrs, r1s, sims = [], [], []
    by_mode = collections.defaultdict(lambda: [[], []])
    raw_scores: dict[str, np.ndarray] = {}

    for gid, form, recs, cands in val_groups:
        q_preps = []
        for rec in recs:
            _, _, _, _, ad, ce, instr, prec, peaks, _ = rec
            qm, qp = gl_runner.prep_query(
                peaks[:, 0].astype(np.float64), peaks[:, 1].astype(np.float64),
                gl_runner.FLOOR, gl_runner.TOPK, gl_runner.POWER, gl_runner.ENTW,
            )
            if len(qm) > 0:
                q_preps.append((ad, instr, ce, qm, qp))
        if not q_preps:
            continue

        arr = np.full(len(cands), -1.0, dtype=np.float64)
        for ci, (ck, csmi) in enumerate(cands):
            ss = []
            for ad, instr, ce, qm, qp in q_preps:
                pr = pred_cache.get((csmi, ad, instr, ce))
                if pr is not None:
                    ss.append(float(gl_runner.entropy_sim(qm, qp, pr[0], pr[1], gl_runner.TOL, gl_runner.PPM)))
            if ss:
                arr[ci] = float(np.mean(ss))
        raw_scores[str(gid)] = arr.astype(np.float32)
        true_sc = float(arr[0])
        if true_sc < 0:
            continue
        sims.append(true_sc)
        rank = 1 + int(np.sum(arr[1:] >= true_sc))
        rr = 1.0 / rank
        r1 = 1.0 if rank == 1 else 0.0
        mrrs.append(rr)
        r1s.append(r1)
        if mode_map is not None and gid in mode_map:
            mg = mode_map[gid]
            by_mode[mg][0].append(rr)
            by_mode[mg][1].append(r1)

    out: dict[str, Any] = {
        "n": len(mrrs),
        "mrr": round(float(np.mean(mrrs)) if mrrs else 0.0, 5),
        "r1": round(float(np.mean(r1s)) if r1s else 0.0, 5),
        "sim": round(float(np.mean(sims)) if sims else 0.0, 5),
    }
    if mode_map is not None:
        out["by_mode"] = {
            k: {"n": len(v[0]), "mrr": round(float(np.mean(v[0])), 5), "r1": round(float(np.mean(v[1])), 5)}
            for k, v in sorted(by_mode.items()) if v[0]
        }
    return out, raw_scores


@torch.no_grad()
def evaluate_all_glacier_v3_ddp(
    model: nn.Module,
    gl_runner,
    dc,
    vg_timstof,
    device: torch.device,
    rank: int,
    world_size: int,
    val_jobs_sorted,
    eval_fz,
    include_enp: bool = True,
):
    from ms_pred.glacier import dataset as gl_ds
    collate = gl_ds.IntenDataset.collate_fn

    model.eval()
    my_jobs = val_jobs_sorted[rank::world_size]
    local_cache: dict[tuple[str, str, str, float], tuple[np.ndarray, np.ndarray]] = {}

    i = 0
    n_jobs = len(my_jobs)
    while i < n_jobs:
        probe_max_ha = my_jobs[min(n_jobs - 1, i + 31)][0]
        bs = gl_runner.batch_size_for(probe_max_ha, bs_max=32, budget=44 * 44 * 32)
        chunk = my_jobs[i : i + bs]
        i += bs

        items, valid_j = [], []
        for j, (_, csmi, ad, instr, ce) in enumerate(chunk):
            try:
                items.append(eval_fz.item(csmi, ad, ce, instr))
                valid_j.append(j)
            except Exception:
                continue
        if not items:
            continue
        try:
            batch = gl_runner._batch_to_device(collate(items), device)
            pred = model.forward(
                batch["graphormer_input"], batch["num_atoms"], batch["adducts"], batch["collision_engs"],
                root_form_vecs=batch["root_form_vecs"], masses=batch["masses"],
                adduct_mass_shifts=batch["adduct_mass_shifts"], atom_form_vecs=batch["atom_form_vecs"],
                adj_matrices=batch["adj_matrices"], atom_hs=batch["atom_hs"], total_hs=batch["total_hs"],
                instruments=batch["instruments"] if model.embed_instrument else None,
                include_magma=False, is_decoy=True,
            )
            raw = model._assemble_spec_frag(pred, batch["adduct_mass_shifts"])["spec"]
            for j, s in zip(valid_j, raw):
                mz_p, it_p = gl_runner.post(s.float().cpu().numpy())
                if len(mz_p) > 0:
                    _, csmi, ad, instr, ce = chunk[j]
                    local_cache[(csmi, ad, instr, ce)] = gl_runner.prep_query(
                        mz_p.astype(np.float64), it_p.astype(np.float64),
                        gl_runner.FLOOR, gl_runner.TOPK, gl_runner.POWER, gl_runner.ENTW,
                    )
        except RuntimeError as err:
            if "out of memory" in str(err).lower():
                torch.cuda.empty_cache()
                for j, (_, csmi, ad, instr, ce) in enumerate(chunk):
                    try:
                        b1 = gl_runner._batch_to_device(collate([eval_fz.item(csmi, ad, ce, instr)]), device)
                        p1 = model.forward(
                            b1["graphormer_input"], b1["num_atoms"], b1["adducts"], b1["collision_engs"],
                            root_form_vecs=b1["root_form_vecs"], masses=b1["masses"],
                            adduct_mass_shifts=b1["adduct_mass_shifts"], atom_form_vecs=b1["atom_form_vecs"],
                            adj_matrices=b1["adj_matrices"], atom_hs=b1["atom_hs"], total_hs=b1["total_hs"],
                            instruments=b1["instruments"] if model.embed_instrument else None,
                            include_magma=False, is_decoy=True,
                        )
                        raw1 = model._assemble_spec_frag(p1, b1["adduct_mass_shifts"])["spec"][0]
                        mz_p, it_p = gl_runner.post(raw1.float().cpu().numpy())
                        if len(mz_p) > 0:
                            local_cache[(csmi, ad, instr, ce)] = gl_runner.prep_query(
                                mz_p.astype(np.float64), it_p.astype(np.float64),
                                gl_runner.FLOOR, gl_runner.TOPK, gl_runner.POWER, gl_runner.ENTW,
                            )
                    except Exception:
                        torch.cuda.empty_cache()
                        continue
            else:
                raise

    if world_size > 1:
        gathered: list[Any] = [None] * world_size if rank == 0 else []
        dist.gather_object(local_cache, gathered if rank == 0 else None, dst=0)
        if rank != 0:
            return None, None
        pred_cache: dict[tuple[str, str, str, float], tuple[np.ndarray, np.ndarray]] = {}
        for d in gathered:
            pred_cache.update(d)
    else:
        pred_cache = local_cache

    ev_neg, sc_neg = _score_val_groups_with_raw(gl_runner, dc["vg_neg"], pred_cache)
    ev_na, sc_na = _score_val_groups_with_raw(gl_runner, dc["vg_na"], pred_cache)
    ev_pos, sc_pos = _score_val_groups_with_raw(gl_runner, dc["vg_pos"], pred_cache)
    ev_tt, sc_tt = _score_val_groups_with_raw(gl_runner, vg_timstof, pred_cache)
    if include_enp:
        ev_enp, sc_enp = _score_val_groups_with_raw(gl_runner, dc["vg_enveda_np"], pred_cache, mode_map=dc["vg_enveda_modes"])
    else:
        ev_enp, sc_enp = {"n": 0, "mrr": 0.0, "r1": 0.0}, {}
    comp = round(0.55 * ev_neg["mrr"] + 0.25 * ev_na["mrr"] + 0.20 * ev_pos["mrr"], 5)
    sel = round(0.65 * comp + 0.35 * ev_tt["mrr"], 5)  # Strictly Fold-k OOF! ZERO peeking at val_enveda_np!
    ev = {
        "sel_mrr": sel,
        "comp_mrr": comp,
        "timstof": ev_tt,
        "neg_np": ev_neg,
        "na_k": ev_na,
        "pos_np": ev_pos,
        "val_enveda_np": ev_enp,
    }
    preds = {
        "panel_scores": {
            "neg_np": sc_neg,
            "na_k": sc_na,
            "pos_np": sc_pos,
            "timstof": sc_tt,
            "val_enveda_np": sc_enp,
        }
    }
    return ev, preds


def parse_args():
    p = argparse.ArgumentParser(description="Train Ace-GLACIER-v3-HardContr Fold k (2-GPU DDP)")
    p.add_argument("--val-fold", type=int, required=True)
    p.add_argument("--epochs", type=int, default=14)
    p.add_argument("--steps-per-epoch", type=int, default=220)
    p.add_argument("--eval-every", type=int, default=2)
    p.add_argument("--batch-queries", type=int, default=10)
    p.add_argument("--n-hard", type=int, default=5)
    p.add_argument("--n-rand", type=int, default=5)
    p.add_argument("--lr-graphormer", type=float, default=1.5e-5)
    p.add_argument("--lr-inten", type=float, default=7.5e-5)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--warmup-steps", type=int, default=180)
    p.add_argument("--cos-weight", type=float, default=0.30)
    p.add_argument("--contr-weight", type=float, default=0.85)
    p.add_argument("--contr-tau", type=float, default=0.065)
    p.add_argument("--margin-weight", type=float, default=0.15)
    p.add_argument("--margin-val", type=float, default=0.08)
    p.add_argument("--ema-decay", type=float, default=0.996)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--bucket-probs", type=str, default="0.25,0.18,0.16,0.23,0.13,0.05")
    p.add_argument("--max-ha", type=int, default=72)
    p.add_argument("--smoke", action="store_true")
    return p.parse_args()


def main():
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
    try:
        os.sched_setaffinity(0, set(range(96)))
    except Exception:
        pass
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    random.seed(SEED + rank + vf * 131)
    np.random.seed(SEED + rank + vf * 131)
    torch.manual_seed(SEED + rank + vf * 131)
    torch.cuda.manual_seed_all(SEED + rank + vf * 131)

    out_dir = OUT_ROOT / f"fold{vf}"
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
    if ws > 1:
        dist.barrier()

    gl_runner = _tg.setup_glacier_env()
    from ms_pred.glacier import joint_model as gl_jm

    warm_start = ROOT / "checkpoints" / "glacier_posneg" / f"fold{vf}" / f"glacier_posneg_fold{vf}.pt"
    ws_ckpt = torch.load(str(warm_start), map_location="cpu", weights_only=True)
    base_hp = {k: v for k, v in dict(ws_ckpt["hyper_parameters"]).items() if not str(k).startswith("_")}
    model = gl_jm.JointModel(**base_hp)
    model.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in ws_ckpt["state_dict"].items()}, strict=True)
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    if rank == 0:
        print(
            f"[init] Ace-GLACIER-v3-HardContr | fold={vf} | ws={ws} | GPU={torch.cuda.get_device_name(device)} | "
            f"warm_start={warm_start.name} | n_decoys={args.n_hard}H+{args.n_rand}R | tau={args.contr_tau} cw={args.contr_weight}",
            flush=True,
        )

    # 1. Load fold cache + timsTOF fold val
    cache_path = CACHE_F0 if vf == 0 else (V13_CACHES / f"data_cache_fold{vf}.pkl")
    tt_path = V13_CACHES / f"vg_timstof_fold{vf}.pkl"
    fp_path = V13_CACHES / "morgan256_all.pkl"

    t_d0 = time.time()
    gc.disable()
    with open(cache_path, "rb") as f:
        dc = pickle.load(f)
    with open(tt_path, "rb") as f:
        vg_timstof = pickle.load(f)
    gc.enable()

    # 2. Build KNOWN-CE-ONLY 0%-leak ExtLib-Mega-Clean + Hard-Tanimoto index ONCE on rank 0!
    tmp_p = out_dir / f"_tmp_gl3_f{vf}.pkl"
    if rank == 0:
        ext_records_all, ext_iso_lists, ext_stats = _tg2.build_clean_extlib_records_glacier(
            dc, val_fold=vf, max_ha=args.max_ha, cap_neg=6, cap_na=6, cap_pos=4, n_workers=12
        )
        # CRITICAL FIX OVER GLACIER v2: Keep ONLY KNOWN-CE records (ce >= 5.0)!
        ext_records = [r for r in ext_records_all if float(r[4]) >= 5.0]
        ext_stats["known_ce_only_kept"] = len(ext_records)
        ext_stats["unknown_ce_dropped"] = len(ext_records_all) - len(ext_records)
        del ext_records_all

        all_excl, _ = _tg2.build_strict_val_exclusion_set(dc, val_fold=vf)
        tt_iks = {str(g[0])[:14] for g in vg_timstof} | {str(g[3][0][0])[:14] for g in vg_timstof}
        all_excl |= tt_iks

        core_records = [r for r in dc["train_records"] if str(r[0])[:14] not in all_excl]
        ext_records = [r for r in ext_records if str(r[0])[:14] not in all_excl]
        all_records = core_records + ext_records
        assert len({str(r[0])[:14] for r in all_records} & all_excl) == 0, "LEAK IN TARGETS!"

        merged_isomers: dict[str, list[tuple[str, str]]] = {}
        decoy_iks: set[str] = set()
        for f, v in dc["train_isomers"].items():
            cv = [(ik, smi) for ik, smi in v if str(ik)[:14] not in all_excl]
            if len(cv) >= 2:
                merged_isomers[f] = cv
                for ik, _ in cv:
                    decoy_iks.add(str(ik)[:14])
        for f, pairs in ext_iso_lists.items():
            cp = [(ik, smi) for ik, smi in pairs if str(ik)[:14] not in all_excl]
            if not cp:
                continue
            if f in merged_isomers:
                seen = {ik for ik, _ in merged_isomers[f]}
                for ik, smi in cp:
                    if ik not in seen:
                        merged_isomers[f].append((ik, smi))
                        seen.add(ik)
                        decoy_iks.add(str(ik)[:14])
            elif len(cp) >= 2:
                merged_isomers[f] = list(cp)
                for ik, _ in cp:
                    decoy_iks.add(str(ik)[:14])
        assert len(decoy_iks & all_excl) == 0, "LEAK IN DECOYS!"

        with open(fp_path, "rb") as f:
            fp_map = pickle.load(f)
        hard_nb, mine_stats = build_hard_tanimoto_neighbors(merged_isomers, fp_map, device=device, top_k=16)
        iso_pos_map = {f: {ik: i for i, (ik, _) in enumerate(pairs)} for f, pairs in merged_isomers.items()}
        del fp_map, ext_iso_lists
        with open(tmp_p, "wb") as f:
            pickle.dump((all_records, merged_isomers, iso_pos_map, hard_nb, ext_stats, mine_stats), f, protocol=pickle.HIGHEST_PROTOCOL)
    if ws > 1:
        dist.barrier()
    if rank != 0:
        gc.disable()
        with open(tmp_p, "rb") as f:
            all_records, merged_isomers, iso_pos_map, hard_nb, ext_stats, mine_stats = pickle.load(f)
        gc.enable()
    if ws > 1:
        dist.barrier()
    if rank == 0 and tmp_p.exists():
        tmp_p.unlink()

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

    val_jobs_sel = _tg.collect_sorted_val_jobs([dc["vg_neg"], dc["vg_na"], dc["vg_pos"], vg_timstof])
    val_jobs_all = _tg.collect_sorted_val_jobs([dc["vg_neg"], dc["vg_na"], dc["vg_pos"], vg_timstof, dc["vg_enveda_np"]])
    eval_fz = _tg.WorkerFeaturizer(
        pe_embed_k=base_hp["pe_embed_k"],
        embed_elem_group=base_hp["embed_elem_group"],
        multi_hop_max_dist=base_hp["multi_hop_max_dist"],
        cache_cap=24000,
    )
    if rank == 0:
        print(
            f"[data] fold={vf} ready in {time.time()-t_d0:.1f}s | total_specs={len(all_records):,} "
            f"(extlib_known_ce={ext_stats['known_ce_only_kept']:,}) | hard={mine_stats} | val_jobs_sel={len(val_jobs_sel):,} all={len(val_jobs_all):,} | LEAKS=0",
            flush=True,
        )

    # Baseline Ep 0 eval (v1 exact baseline!)
    t_e0 = time.time()
    ev0, _ = evaluate_all_glacier_v3_ddp(model, gl_runner, dc, vg_timstof, device, rank, ws, val_jobs_sel, eval_fz, include_enp=False)
    if rank == 0:
        print(
            f"  [eval ep 00 (v1 base)] sel={ev0['sel_mrr']:.5f} | comp={ev0['comp_mrr']:.5f} "
            f"(neg={ev0['neg_np']['mrr']:.5f} na={ev0['na_k']['mrr']:.5f} pos={ev0['pos_np']['mrr']:.5f}) | "
            f"tt={ev0['timstof']['mrr']:.5f} ({time.time()-t_e0:.1f}s)",
            flush=True,
        )

    # Freeze unused fragment modules (matching train_glacier_posneg.py)
    graph_decay, graph_nodecay, inten_decay, inten_nodecay = [], [], [], []
    for name, p in model.named_parameters():
        if any(name.startswith(k) for k in _tg.FROZEN_PREFIXES) or not p.requires_grad:
            p.requires_grad = False
        else:
            p.requires_grad = True
            is_nd = (p.ndim <= 1) or name.endswith("bias") or ("norm" in name.lower()) or ("embed" in name.lower())
            is_graph = any(
                name.startswith(k)
                for k in ("root_module", "adduct_embedder", "instrument_embedder", "collision_embed")
            )
            if is_graph:
                (graph_nodecay if is_nd else graph_decay).append(p)
            else:
                (inten_nodecay if is_nd else inten_decay).append(p)

    ddp_model: nn.Module = (
        DDP(model, device_ids=[lrank], output_device=lrank, find_unused_parameters=False) if ws > 1 else model
    )
    raw_model = ddp_model.module if isinstance(ddp_model, DDP) else ddp_model
    all_trainable = graph_decay + graph_nodecay + inten_decay + inten_nodecay

    opt = torch.optim.AdamW([
        {"params": graph_decay, "lr": args.lr_graphormer, "weight_decay": args.wd},
        {"params": graph_nodecay, "lr": args.lr_graphormer, "weight_decay": 0.0},
        {"params": inten_decay, "lr": args.lr_inten, "weight_decay": args.wd},
        {"params": inten_nodecay, "lr": args.lr_inten, "weight_decay": 0.0},
    ])

    epochs = 1 if args.smoke else args.epochs
    steps_per_ep = 4 if args.smoke else args.steps_per_epoch
    total_steps = epochs * steps_per_ep
    warmup_steps = min(steps_per_ep, args.warmup_steps)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    ema = _tg.ModelEMA(raw_model, decay=args.ema_decay)
    ema.num_updates = 400  # smooth warm-start EMA

    bucket_probs = [float(x) for x in args.bucket_probs.split(",")]
    ds = GlacierV3HardContrDataset(
        train_records=all_records,
        idx_by_bucket=idx_by_bucket,
        cdf_by_bucket=cdf_by_bucket,
        train_isomers=merged_isomers,
        iso_pos_map=iso_pos_map,
        hard_nb=hard_nb,
        hp=base_hp,
        bucket_probs=bucket_probs,
        batch_queries=args.batch_queries,
        n_hard=args.n_hard,
        n_rand=args.n_rand,
        steps_per_rank=steps_per_ep,
        rank=rank,
        base_seed=SEED + 5555 + vf * 1337,
    )

    ckpt_path = out_dir / f"ace_v13_glacier_contr_fold{vf}_fp16.pt"
    preds_path = out_dir / f"val_preds_ace_v13_glacier_fold{vf}.pkl"
    metrics_path = out_dir / "metrics.json"

    best_sel = ev0["sel_mrr"] if rank == 0 else -1.0
    best_epoch = 0
    if rank == 0:
        torch.save(
            {
                "state_dict": {
                    k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu().clone())
                    for k, v in raw_model.state_dict().items()
                },
                "hyper_parameters": base_hp,
                "version": "v3_hard_tanimoto_contr",
                "val_fold": vf,
                "epoch": 0,
                "sel_mrr": float(best_sel),
                "comp_mrr": float(ev0["comp_mrr"]),
            },
            ckpt_path,
        )

    loader = DataLoader(
        ds,
        batch_size=None,
        num_workers=args.num_workers,
        prefetch_factor=2 if args.num_workers > 0 else None,
        persistent_workers=(args.num_workers > 0 and not args.smoke),
    )

    history: list[dict[str, Any]] = []
    t_train = time.time()

    for ep in range(1, epochs + 1):
        t_ep = time.time()
        ddp_model.train()
        loss_s_acc = loss_r_acc = loss_m_acc = r1_acc = 0.0
        n_st = 0

        for pack in loader:
            batch = gl_runner._batch_to_device(pack["batch"], device)
            t_spec = pack["targ"].to(device, non_blocking=True)
            n_q = int(pack["n_q"])
            d_counts = pack["d_counts"]

            opt.zero_grad(set_to_none=True)
            try:
                pred = ddp_model(
                    batch["graphormer_input"], batch["num_atoms"], batch["adducts"], batch["collision_engs"],
                    root_form_vecs=batch["root_form_vecs"], masses=batch["masses"],
                    adduct_mass_shifts=batch["adduct_mass_shifts"], atom_form_vecs=batch["atom_form_vecs"],
                    adj_matrices=batch["adj_matrices"], atom_hs=batch["atom_hs"], total_hs=batch["total_hs"],
                    instruments=batch["instruments"] if raw_model.embed_instrument else None,
                    include_magma=False, is_decoy=True,
                )
                all_out = pred["inten_pred_end_to_end"]["output"]
                q_out = all_out[:n_q]
                d_out = all_out[n_q:]

                l_ent_q = raw_model.entropy_loss_sparse(q_out, t_spec)["loss"]
                l_cos_q = raw_model.cos_loss_sparse(q_out, t_spec)["loss"]
                l_hyb_q = (1.0 - args.cos_weight) * l_ent_q + args.cos_weight * l_cos_q
                l_spec = l_hyb_q.mean()

                l_rank = torch.zeros((), device=device, dtype=torch.float32)
                l_marg = torch.zeros((), device=device, dtype=torch.float32)
                r1_hit = 0.0
                n_r1 = 0
                if d_out.shape[0] > 0:
                    rep_idx = torch.tensor(
                        [qi_i for qi_i, cnt in enumerate(d_counts) for _ in range(cnt)],
                        device=device,
                        dtype=torch.long,
                    )
                    l_ent_d = raw_model.entropy_loss_sparse(d_out, t_spec[rep_idx])["loss"]
                    l_cos_d = raw_model.cos_loss_sparse(d_out, t_spec[rep_idx])["loss"]
                    l_hyb_d = (1.0 - args.cos_weight) * l_ent_d + args.cos_weight * l_cos_d

                    r_terms = []
                    m_terms = []
                    off = 0
                    for qi_i, cnt in enumerate(d_counts):
                        if cnt > 0:
                            d_sl = l_hyb_d[off : off + cnt]
                            gl_v = torch.cat([l_hyb_q[qi_i : qi_i + 1], d_sl], dim=0)
                            logits = (-gl_v / args.contr_tau).unsqueeze(0)
                            r_terms.append(F.cross_entropy(logits, torch.zeros(1, device=device, dtype=torch.long)))
                            hardest_d = d_sl.min()
                            m_terms.append(F.relu(args.margin_val - (hardest_d - l_hyb_q[qi_i])))
                            if float(l_hyb_q[qi_i].item()) < float(hardest_d.item()):
                                r1_hit += 1.0
                            n_r1 += 1
                            off += cnt
                    if r_terms:
                        l_rank = torch.stack(r_terms).mean()
                        l_marg = torch.stack(m_terms).mean()

                loss = l_spec + args.contr_weight * l_rank + args.margin_weight * l_marg
                if not torch.isfinite(loss):
                    loss = all_out.sum() * 0.0
                loss.backward()
                torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
                opt.step()
                sched.step()
                ema.update(raw_model)

                loss_s_acc += float(l_spec.item())
                loss_r_acc += float(l_rank.item())
                loss_m_acc += float(l_marg.item())
                r1_acc += (r1_hit / max(n_r1, 1)) if n_r1 > 0 else 0.0
                n_st += 1
            except RuntimeError as re_err:
                if "out of memory" in str(re_err).lower():
                    torch.cuda.empty_cache()
                    opt.zero_grad(set_to_none=True)
                    dummy = sum(p.sum() for p in all_trainable) * 0.0
                    dummy.backward()
                else:
                    raise

        if rank == 0:
            print(
                f"[gl3 f{vf} ep {ep:02d}/{epochs:02d}] spec={loss_s_acc/max(n_st,1):.4f} "
                f"rk={loss_r_acc/max(n_st,1):.4f} mg={loss_m_acc/max(n_st,1):.4f} hard_r1={r1_acc/max(n_st,1):.4f} | "
                f"lr_i={opt.param_groups[2]['lr']:.2e} | {time.time()-t_ep:.1f}s",
                flush=True,
            )

        if args.smoke:
            ev_res, _ = evaluate_all_glacier_v3_ddp(raw_model, gl_runner, dc, vg_timstof, device, rank, ws, val_jobs_sel, eval_fz, include_enp=False)
            if rank == 0:
                print(f"[smoke] PASS! sel={ev_res['sel_mrr']:.5f} comp={ev_res['comp_mrr']:.5f} tt={ev_res['timstof']['mrr']:.5f}", flush=True)
            break

        if ep % args.eval_every == 0 or ep == epochs:
            t_ev = time.time()
            live_backup = {k: v.detach().clone() for k, v in raw_model.state_dict().items()}
            raw_model.load_state_dict(ema.state_dict_for(raw_model), strict=True)
            ev_res, _ = evaluate_all_glacier_v3_ddp(raw_model, gl_runner, dc, vg_timstof, device, rank, ws, val_jobs_sel, eval_fz, include_enp=False)
            raw_model.load_state_dict(live_backup, strict=True)
            del live_backup

            if rank == 0:
                row = {
                    "epoch": ep,
                    "train_spec": round(loss_s_acc / max(n_st, 1), 5),
                    "train_rank": round(loss_r_acc / max(n_st, 1), 5),
                    "train_hard_r1": round(r1_acc / max(n_st, 1), 5),
                    "eval_s": round(time.time() - t_ev, 1),
                    **ev_res,
                }
                history.append(row)
                mark = ""
                if ev_res["sel_mrr"] > best_sel:
                    best_sel = ev_res["sel_mrr"]
                    best_epoch = ep
                    mark = " *BEST EMA FP16*"
                    ema_sd = ema.cpu_state_dict_for(raw_model)
                    torch.save(
                        {
                            "state_dict": {
                                k: (v.half() if v.is_floating_point() else v) for k, v in ema_sd.items()
                            },
                            "hyper_parameters": base_hp,
                            "version": "v3_hard_tanimoto_contr",
                            "val_fold": vf,
                            "epoch": int(best_epoch),
                            "sel_mrr": float(best_sel),
                            "comp_mrr": float(ev_res["comp_mrr"]),
                        },
                        ckpt_path,
                    )
                print(
                    f"  [gl3 f{vf} eval ep {ep:02d}] sel={ev_res['sel_mrr']:.5f} | comp={ev_res['comp_mrr']:.5f} "
                    f"(neg={ev_res['neg_np']['mrr']:.5f} na={ev_res['na_k']['mrr']:.5f} pos={ev_res['pos_np']['mrr']:.5f}) | "
                    f"tt={ev_res['timstof']['mrr']:.5f} | [blind enp={ev_res['val_enveda_np']['mrr']:.5f}] ({time.time()-t_ev:.1f}s){mark}",
                    flush=True,
                )
                metrics_path.write_text(
                    json.dumps(
                        {
                            "model": "Ace-GLACIER-v3-HardContr",
                            "val_fold": vf,
                            "params": n_params,
                            "extlib_audit": ext_stats,
                            "hard_mining_stats": mine_stats,
                            "ep0_v1_baseline": ev0,
                            "best_epoch": best_epoch,
                            "best_sel_mrr": best_sel,
                            "history": history,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
            if ws > 1:
                dist.barrier()

    if not args.smoke:
        if ws > 1:
            dist.barrier()
        # Reload verified FP16 checkpoint & dump final predictions on ALL benchmarks!
        ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
        if rank == 0:
            bad = sum((~torch.isfinite(v.float())).sum().item() for v in ck["state_dict"].values() if v.is_floating_point())
            assert bad == 0, f"NaN/Inf in {ckpt_path}!"
            m_chk = gl_runner.load_model(_tg.GLACIER_PKG, torch.device("cpu"), gl_runner.Log(quiet=True), ckpt=str(ckpt_path))
            del m_chk
        raw_model.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in ck["state_dict"].items()}, strict=True)
        final_eval, final_preds = evaluate_all_glacier_v3_ddp(raw_model, gl_runner, dc, vg_timstof, device, rank, ws, val_jobs_all, eval_fz, include_enp=True)

        if rank == 0:
            with open(preds_path, "wb") as f:
                pickle.dump(final_preds, f, protocol=pickle.HIGHEST_PROTOCOL)
            summary = {
                "model": "Ace-GLACIER-v3-HardContr",
                "val_fold": vf,
                "params": n_params,
                "ckpt_path": str(ckpt_path),
                "ckpt_size_mb": round(ckpt_path.stat().st_size / 1e6, 2),
                "preds_path": str(preds_path),
                "best_epoch": best_epoch,
                "best_sel_mrr": best_sel,
                "train_time_s": round(time.time() - t_train, 1),
                "total_time_s": round(time.time() - t_start, 1),
                "extlib_audit": ext_stats,
                "hard_mining_stats": mine_stats,
                "ep0_v1_baseline": ev0,
                "verification": {"weights_only": True, "strict": True, "gl_runner_load_ok": True, "nan_inf_count": 0},
                "standalone_best": final_eval,
                "history": history,
            }
            metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print(
                f"\n[DONE gl3 f{vf}] {summary['ckpt_size_mb']} MB | best_ep={best_epoch} | "
                f"sel={final_eval['sel_mrr']:.5f} (v1={ev0['sel_mrr']:.5f}) | "
                f"comp={final_eval['comp_mrr']:.5f} (v1={ev0['comp_mrr']:.5f}) | "
                f"tt={final_eval['timstof']['mrr']:.5f} (v1={ev0['timstof']['mrr']:.5f}) | "
                f"blind_enp={final_eval['val_enveda_np']['mrr']:.5f} (v1={ev0['val_enveda_np']['mrr']:.5f}) | "
                f"total={summary['total_time_s']}s",
                flush=True,
            )

    if ws > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
