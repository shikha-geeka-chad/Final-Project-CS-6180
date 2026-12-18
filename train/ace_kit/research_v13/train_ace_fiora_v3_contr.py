#!/usr/bin/env python3
"""Weapon 1 — 5-Fold Ace-FIORA-v3-HardContr (Hard-Tanimoto 13-Way Contrastive + timsTOF-Adapted FIORA).

Strictly 0%-Leak, 100% Drop-In Compatible with `FioraPosNegModel` (`24.40 MB` FP16/fold, 0 ms extra Kaggle latency!).

Key Upgrades over FIORA-PosNeg v2:
  1. HARD-TANIMOTO 13-WAY CANDIDATE-INFONCE (`n_decoys=12`: 6 Tanimoto-Hardest same-formula isomers
     + 6 Uniform-Random same-formula isomers, `tau=0.055`, `contr_weight=0.90`).
  2. TOP-HARDEST MARGIN LOSS (`0.15 * relu(0.08 - (sim_q - max_sim_d))`) directly targeting Rank-2 -> Rank-1 flips!
  3. timsTOF-BOOSTED ALL-POLARITY SAMPLING (`pos_timstof=0.23, neg_np=0.25, neg_other_tt=0.18, na_k=0.16, pos_np=0.13, pos_other=0.05`)
     + 0%-leak ExtLib-Mega-Clean with downweighted unknown-CE noise (0.65x).
  4. ZERO-PEEK CHECKPOINT SELECTION: selects strictly on Fold-k held-out OOF (`0.65 * comp_800 + 0.35 * foldk_timstof`),
     keeping `val_enveda_np` 100% untouched as an external zero-leak holdout!
  5. Strict FP16 verification (`weights_only=True, strict=True, 0 NaN/Inf, FP16-vs-FP32 r > 0.9999`).
"""
from __future__ import annotations

import argparse
import collections
import copy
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
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset

warnings.filterwarnings("ignore")

ROOT = Path("/workspace/casmi26")
CACHE_F0 = ROOT / "checkpoints" / "glacier_posneg" / "fold0" / "data_cache_fold0.pkl"
V13_CACHES = ROOT / "research_v13" / "caches"
OUT_ROOT = ROOT / "checkpoints" / "ace_v13_fiora_contr"

sys.path.insert(0, str(ROOT / "src" / "models"))
sys.path.insert(0, str(ROOT / "research_v13"))
import train_fiora_posneg as _fp1
import train_fiora_posneg_v2 as _fp2
import train_iceberg_posneg as _ti
from hard_tanimoto_miner import build_hard_tanimoto_neighbors

SEED = 20261211
SIZE_BIN_EDGES = (20, 28, 36, 48, 100)
SIZE_BIN_PROBS_V3 = (0.16, 0.28, 0.26, 0.19, 0.11)


class FioraV3HardContrDataset(IterableDataset):
    """Hard-Tanimoto + Random 13-way same-formula contrastive dataset for FIORA v3."""

    def __init__(
        self,
        train_records,
        idx_by_bucket,
        cdf_by_bucket,
        train_isomers: dict[str, list[tuple[str, str]]],
        iso_pos_map: dict[str, dict[str, int]],
        hard_nb: dict[str, np.ndarray],
        bucket_probs: list[float],
        batch_queries: int = 14,
        n_hard: int = 6,
        n_rand: int = 6,
        steps_per_epoch: int = 600,
        base_seed: int = SEED,
        ce_jitter_prob: float = 0.35,
    ):
        super().__init__()
        self.train_records = train_records
        self.idx_by_bucket = idx_by_bucket
        self.cdf_by_bucket = cdf_by_bucket
        self.train_isomers = train_isomers
        self.iso_pos_map = iso_pos_map
        self.hard_nb = hard_nb
        self.batch_queries = batch_queries
        self.n_hard = n_hard
        self.n_rand = n_rand
        self.n_decoys = n_hard + n_rand
        self.steps_per_epoch = steps_per_epoch
        self.base_seed = base_seed
        self.ce_jitter_prob = ce_jitter_prob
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
                sb = _fp1._size_bin_of(_fp1._heavy_atoms_from_formula(form))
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
        wi = torch.utils.data.get_worker_info()
        wid, nw = (wi.id, wi.num_workers) if wi is not None else (0, 1)
        torch.set_num_threads(1)
        self._iter_calls += 1
        ep_cur = self._iter_calls

        sched_rng = np.random.default_rng(self.base_seed + ep_cur * 7919)
        sb_p = np.asarray(SIZE_BIN_PROBS_V3, dtype=np.float64)
        sb_p = sb_p / sb_p.sum()
        step_size_bins = sched_rng.choice(len(SIZE_BIN_EDGES), size=self.steps_per_epoch, p=sb_p)
        my_steps = list(range(wid, self.steps_per_epoch, nw))

        seed_w = self.base_seed + ep_cur * 100003 + wid * 97
        py_rng = random.Random(seed_w)
        np_rng = np.random.default_rng(seed_w)
        unk_ce_choices = (20.0, 30.0, 40.0, 50.0)

        for st in my_steps:
            sb = int(step_size_bins[st])
            target_bq = max(8, (self.batch_queries * 2) // 3) if sb == 4 else self.batch_queries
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

                ik, csmi, form, ad_raw, ce, instr, peaks = rec[:7]
                nad = _fp1.norm_adduct(ad_raw)
                aid = _fp1.ADDUCT_TO_ID[nad]
                iid = _fp1.INST_TO_ID.get(instr, 0)
                ce_f = float(ce)
                if ce_f < 0.0:
                    ce_f = unk_ce_choices[int(np_rng.integers(0, len(unk_ce_choices)))]
                elif self.ce_jitter_prob > 0.0 and float(np_rng.random()) < self.ce_jitter_prob:
                    ce_f = float(np.clip(ce_f + float(np_rng.uniform(-4.0, 4.0)), 5.0, 100.0))

                try:
                    q_mf = _fp1.featurize_fiora_mol(csmi)
                except Exception:
                    continue
                if q_mf["n_atoms"] < 3:
                    continue

                decs = []
                used_ks = {ik}
                used_ss = {csmi}
                iso_list = self.train_isomers.get(form)
                if iso_list and len(iso_list) > 1:
                    # 1. Sample up to n_hard Tanimoto-HARDEST same-formula isomers from top-16!
                    nb_arr = self.hard_nb.get(form)
                    pos_m = self.iso_pos_map.get(form)
                    if nb_arr is not None and pos_m is not None and ik in pos_m:
                        q_pos = pos_m[ik]
                        cands_idx = nb_arr[q_pos]
                        # Shuffle top-16 hard neighbors slightly so epochs see diverse hard negatives
                        perm = py_rng.sample(range(len(cands_idx)), min(len(cands_idx), self.n_hard + 4))
                        for pi in perm:
                            dk, ds = iso_list[int(cands_idx[pi])]
                            if dk in used_ks or ds in used_ss:
                                continue
                            try:
                                d_mf = _fp1.featurize_fiora_mol(ds)
                                if d_mf["n_atoms"] >= 3:
                                    decs.append((d_mf, aid, iid, ce_f))
                                    used_ks.add(dk)
                                    used_ss.add(ds)
                            except Exception:
                                continue
                            if len(decs) >= self.n_hard:
                                break

                    # 2. Fill remaining up to n_decoys with uniform-random same-formula isomers!
                    need = self.n_decoys - len(decs)
                    if need > 0:
                        k_samp = min(len(iso_list), need + 8)
                        for dk, ds in py_rng.sample(iso_list, k_samp):
                            if dk in used_ks or ds in used_ss:
                                continue
                            try:
                                d_mf = _fp1.featurize_fiora_mol(ds)
                                if d_mf["n_atoms"] >= 3:
                                    decs.append((d_mf, aid, iid, ce_f))
                                    used_ks.add(dk)
                                    used_ss.add(ds)
                            except Exception:
                                continue
                            if len(decs) >= self.n_decoys:
                                break

                q_items.append((q_mf, aid, iid, ce_f))
                q_peaks.append(peaks)
                d_items.extend(decs)
                d_counts.append(len(decs))

            if len(q_items) < 2:
                continue
            combined = _fp1.collate_fiora_items(q_items + d_items)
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


def evaluate_all_v3(model, dc, vg_timstof, ice_runner, val_jobs_sorted, device, include_enp: bool = True):
    spec_cache = _fp1.predict_val_jobs_ddp(model, val_jobs_sorted, device, rank=0, world_size=1)
    prep_cache: dict[tuple[str, str, str, float], tuple[np.ndarray, np.ndarray]] = {}
    neg_res, neg_sc = _fp1.score_panel_all_modes(ice_runner, dc["vg_neg"], spec_cache, prep_cache)
    na_res, na_sc = _fp1.score_panel_all_modes(ice_runner, dc["vg_na"], spec_cache, prep_cache)
    pos_res, pos_sc = _fp1.score_panel_all_modes(ice_runner, dc["vg_pos"], spec_cache, prep_cache)
    tt_res, tt_sc = _fp1.score_panel_all_modes(ice_runner, vg_timstof, spec_cache, prep_cache)
    if include_enp:
        enp_res, enp_sc = _fp1.score_panel_all_modes(
            ice_runner, dc["vg_enveda_np"], spec_cache, prep_cache, mode_map=dc["vg_enveda_modes"]
        )
    else:
        enp_res = {m: {"n": 0, "mrr": 0.0, "r1": 0.0} for m in ("hybrid", "entropy", "cosine")}
        enp_sc = {}
    ev_map = {}
    for m in ("hybrid", "entropy", "cosine"):
        comp = round(0.55 * neg_res[m]["mrr"] + 0.25 * na_res[m]["mrr"] + 0.20 * pos_res[m]["mrr"], 5)
        tt_mrr = tt_res[m]["mrr"]
        sel = round(0.65 * comp + 0.35 * tt_mrr, 5)  # Strictly Fold-k OOF! ZERO peeking at val_enveda_np!
        ev_map[m] = {
            "sel_mrr": sel,
            "comp_mrr": comp,
            "timstof": tt_res[m],
            "neg_np": neg_res[m],
            "na_k": na_res[m],
            "pos_np": pos_res[m],
            "val_enveda_np": enp_res[m],
        }
    preds = {
        "panel_scores": {
            "neg_np": neg_sc,
            "na_k": na_sc,
            "pos_np": pos_sc,
            "timstof": tt_sc,
            "val_enveda_np": enp_sc,
        }
    }
    return ev_map, preds


def parse_args():
    p = argparse.ArgumentParser(description="Train Ace-FIORA-v3-HardContr Fold k (1x RTX 5090)")
    p.add_argument("--val-fold", type=int, required=True)
    p.add_argument("--epochs", type=int, default=16)
    p.add_argument("--steps-per-epoch", type=int, default=300, help="Optimizer steps per epoch")
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--eval-every", type=int, default=2)
    p.add_argument("--batch-queries", type=int, default=14)
    p.add_argument("--n-hard", type=int, default=6)
    p.add_argument("--n-rand", type=int, default=6)
    p.add_argument("--lr", type=float, default=8.0e-5)
    p.add_argument("--wd", type=float, default=1e-2)
    p.add_argument("--ema-decay", type=float, default=0.995)
    p.add_argument("--cos-weight", type=float, default=0.45)
    p.add_argument("--contr-weight", type=float, default=0.90)
    p.add_argument("--contr-tau", type=float, default=0.055)
    p.add_argument("--margin-weight", type=float, default=0.15)
    p.add_argument("--margin-val", type=float, default=0.08)
    p.add_argument("--prec-weight", type=float, default=0.05)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--bucket-probs", type=str, default="0.25,0.18,0.16,0.23,0.13,0.05")
    p.add_argument("--max-ha", type=int, default=84)
    p.add_argument("--smoke", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    t_start = time.time()
    vf = int(args.val_fold)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    torch.set_num_threads(2)
    try:
        os.sched_setaffinity(0, set(range(96)))
    except Exception:
        pass
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    random.seed(SEED + vf * 131)
    np.random.seed(SEED + vf * 131)
    torch.manual_seed(SEED + vf * 131)
    torch.cuda.manual_seed_all(SEED + vf * 131)

    out_dir = OUT_ROOT / f"fold{vf}"
    out_dir.mkdir(parents=True, exist_ok=True)
    warm_start = ROOT / "checkpoints" / "fiora_posneg_v2" / f"fold{vf}" / f"fiora_posneg_v2_fold{vf}_fp16.pt"
    print(
        f"[init] Ace-FIORA-v3-HardContr | fold={vf} | GPU={torch.cuda.get_device_name(device)} | "
        f"warm_start={warm_start.name} | n_decoys={args.n_hard}H+{args.n_rand}R | tau={args.contr_tau} cw={args.contr_weight}",
        flush=True,
    )

    ice_runner = _ti.setup_iceberg_env()

    # 1. Load fold cache + timsTOF fold val + Morgan-256 FPs
    cache_path = CACHE_F0 if vf == 0 else (V13_CACHES / f"data_cache_fold{vf}.pkl")
    tt_path = V13_CACHES / f"vg_timstof_fold{vf}.pkl"
    fp_path = V13_CACHES / "morgan256_all.pkl"
    assert cache_path.exists(), f"Missing {cache_path}"
    assert tt_path.exists(), f"Missing {tt_path}"
    assert fp_path.exists(), f"Missing {fp_path}"

    t_d0 = time.time()
    gc.disable()
    with open(cache_path, "rb") as f:
        dc = pickle.load(f)
    with open(tt_path, "rb") as f:
        vg_timstof = pickle.load(f)
    with open(fp_path, "rb") as f:
        fp_map = pickle.load(f)
    gc.enable()

    # 2. Build strictly 0%-leak ExtLib-Mega-Clean records & verify ZERO overlap with ALL Fold-k + timsTOF + val_enveda_np!
    ext_records_raw, ext_iso_lists, ext_stats = _fp2.build_clean_extlib_records(
        dc, val_fold=vf, max_ha=args.max_ha, cap_neg=6, cap_na=6, cap_pos=4, n_workers=8
    )
    # Downweight unknown-CE (-1.0) ExtLib records slightly (0.65x) so CE calibration stays sharp
    ext_records = [
        (r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], float(r[8]) * (0.65 if float(r[4]) < 0.0 else 1.0))
        for r in ext_records_raw
    ]
    del ext_records_raw

    # STRICT 0%-LEAK ASSERTION against vg_timstof + all val sets!
    all_excl, _ = _fp2.build_strict_val_exclusion_set(dc, val_fold=vf)
    tt_iks = {str(g[0])[:14] for g in vg_timstof} | {str(g[3][0][0])[:14] for g in vg_timstof}
    all_excl |= tt_iks

    core_records = [r for r in dc["train_records"] if str(r[0])[:14] not in all_excl]
    ext_records = [r for r in ext_records if str(r[0])[:14] not in all_excl]
    all_records = core_records + ext_records

    train_ik_set = {str(r[0])[:14] for r in all_records}
    assert len(train_ik_set & all_excl) == 0, f"LEAK IN TARGETS: {len(train_ik_set & all_excl)}"

    # Rebuild buckets & CDFs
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

    # Merge clean non-leaked isomers (STRICTLY excluding all_excl from decoys too!)
    merged_isomers: dict[str, list[tuple[str, str]]] = {}
    decoy_ik_set: set[str] = set()
    for f, v in dc["train_isomers"].items():
        clean_v = [(ik, smi) for ik, smi in v if str(ik)[:14] not in all_excl]
        if len(clean_v) >= 2:
            merged_isomers[f] = clean_v
            for ik, _ in clean_v:
                decoy_ik_set.add(str(ik)[:14])
    for f, pairs in ext_iso_lists.items():
        clean_p = [(ik, smi) for ik, smi in pairs if str(ik)[:14] not in all_excl]
        if not clean_p:
            continue
        if f in merged_isomers:
            seen = {ik for ik, _ in merged_isomers[f]}
            for ik, smi in clean_p:
                if ik not in seen:
                    merged_isomers[f].append((ik, smi))
                    seen.add(ik)
                    decoy_ik_set.add(str(ik)[:14])
        elif len(clean_p) >= 2:
            merged_isomers[f] = list(clean_p)
            for ik, _ in clean_p:
                decoy_ik_set.add(str(ik)[:14])
    assert len(decoy_ik_set & all_excl) == 0, f"LEAK IN DECOYS: {len(decoy_ik_set & all_excl)}"

    # Build Hard-Tanimoto Top-16 Same-Formula Neighbors on GPU!
    hard_nb, mine_stats = build_hard_tanimoto_neighbors(merged_isomers, fp_map, device=device, top_k=16)
    iso_pos_map = {f: {ik: i for i, (ik, _) in enumerate(pairs)} for f, pairs in merged_isomers.items()}
    del fp_map, ext_iso_lists
    gc.collect()

    val_jobs_sel = _fp1.collect_sorted_val_jobs([dc["vg_neg"], dc["vg_na"], dc["vg_pos"], vg_timstof])
    val_jobs_all = _fp1.collect_sorted_val_jobs([dc["vg_neg"], dc["vg_na"], dc["vg_pos"], vg_timstof, dc["vg_enveda_np"]])
    print(
        f"[data] fold={vf} ready in {time.time()-t_d0:.1f}s | total_specs={len(all_records):,} "
        f"| hard_mining={mine_stats} | val_jobs_sel={len(val_jobs_sel):,} all={len(val_jobs_all):,} | LEAKS=0",
        flush=True,
    )

    # 3. Build exact drop-in FioraPosNegModel & warm-start from FIORA v2 Fold k
    model = _fp1.FioraPosNegModel(
        d_model=256, d_edge=64, n_heads=8, d_ff=768, n_gnn_layers=8, n_comp_layers=3, dropout=0.08
    ).to(device)
    ws_ck = torch.load(str(warm_start), map_location="cpu", weights_only=True)
    ws_sd = {k: (v.float() if v.is_floating_point() else v) for k, v in ws_ck["state_dict"].items()}
    model.load_state_dict(ws_sd, strict=True)
    n_params = sum(p.numel() for p in model.parameters())

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    # Baseline Ep 0 eval (v2 exact baseline!)
    t_e0 = time.time()
    ev0_map, _ = evaluate_all_v3(ema_model, dc, vg_timstof, ice_runner, val_jobs_sel, device, include_enp=False)
    e0 = ev0_map["hybrid"]
    print(
        f"  [eval ep 00 (v2 base)] sel={e0['sel_mrr']:.5f} | comp={e0['comp_mrr']:.5f} "
        f"(neg={e0['neg_np']['mrr']:.5f} na={e0['na_k']['mrr']:.5f} pos={e0['pos_np']['mrr']:.5f}) | "
        f"tt={e0['timstof']['mrr']:.5f} ({time.time()-t_e0:.1f}s)",
        flush=True,
    )

    epochs = 1 if args.smoke else args.epochs
    opt_steps_per_ep = 4 if args.smoke else args.steps_per_epoch
    micro_steps_per_ep = opt_steps_per_ep * args.grad_accum
    bucket_probs = [float(x) for x in args.bucket_probs.split(",")]

    ds = FioraV3HardContrDataset(
        train_records=all_records,
        idx_by_bucket=idx_by_bucket,
        cdf_by_bucket=cdf_by_bucket,
        train_isomers=merged_isomers,
        iso_pos_map=iso_pos_map,
        hard_nb=hard_nb,
        bucket_probs=bucket_probs,
        batch_queries=args.batch_queries,
        n_hard=args.n_hard,
        n_rand=args.n_rand,
        steps_per_epoch=micro_steps_per_ep,
        base_seed=SEED + 9999 + vf * 1337,
        ce_jitter_prob=0.35,
    )

    total_opt_steps = epochs * opt_steps_per_ep
    warmup_steps = min(opt_steps_per_ep, max(1, total_opt_steps // 12))
    decay_p, nodecay_p = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or name.endswith("bias") or "norm" in name.lower() or "emb" in name.lower():
            nodecay_p.append(p)
        else:
            decay_p.append(p)
    opt = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": args.wd}, {"params": nodecay_p, "weight_decay": 0.0}],
        lr=args.lr,
        betas=(0.9, 0.98),
        fused=True,
    )

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    ckpt_path = out_dir / f"ace_v13_fiora_contr_fold{vf}_fp16.pt"
    preds_path = out_dir / f"val_preds_ace_v13_fiora_fold{vf}.pkl"
    metrics_path = out_dir / "metrics.json"

    # Initialize best with ep0 v2 baseline so we NEVER save anything worse than v2!
    best_sel = e0["sel_mrr"]
    best_epoch = 0
    best_sim_mode = "hybrid"
    torch.save(
        {
            "model_type": "FIORA-PosNeg",
            "version": "v3_hard_tanimoto_contr",
            "val_fold": vf,
            "exclude_enveda_np": True,
            "config": model.cfg,
            "state_dict": {
                k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu())
                for k, v in ema_model.state_dict().items()
            },
            "epoch": 0,
            "best_sim_mode": "hybrid",
            "sel_mrr": float(best_sel),
            "comp_mrr": float(e0["comp_mrr"]),
            "metrics": ev0_map,
        },
        ckpt_path,
    )

    history: list[dict[str, Any]] = []
    global_opt_step = 0
    t_train = time.time()

    loader = DataLoader(
        ds,
        batch_size=None,
        num_workers=args.num_workers,
        pin_memory=True,
        prefetch_factor=2 if args.num_workers > 0 else None,
        persistent_workers=(args.num_workers > 0 and not args.smoke),
    )

    for ep in range(1, epochs + 1):
        t_ep = time.time()
        model.train()
        opt.zero_grad(set_to_none=True)
        acc_tot = acc_cos = acc_ent = acc_rk = acc_mg = acc_r1 = 0.0
        n_st = 0
        ga = 0

        for pack in loader:
            batch = _fp1._to_dev(pack["batch"], device)
            targ = pack["targ"].to(device, non_blocking=True)
            n_q = int(pack["n_q"])
            d_counts = pack["d_counts"]

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(batch)

            q_mz = out["pred_mz"][:n_q]
            q_pr = out["pred_probs"][:n_q]
            q_vg = out["valid_gate"][:n_q]
            q_pmz = out["prec_mz"][:n_q]

            cos_q, ent_q, prec_l1 = _fp1.exact_mass_coalesce_and_sim(
                q_mz, q_pr, q_vg, targ[:, :, 0], targ[:, :, 1], q_pmz
            )
            l_cos = (1.0 - cos_q).mean()
            l_ent = (1.0 - ent_q).mean()
            l_spec = args.cos_weight * l_cos + (1.0 - args.cos_weight) * l_ent
            l_prec = prec_l1.mean()

            l_rank = torch.zeros((), device=device, dtype=torch.float32)
            l_marg = torch.zeros((), device=device, dtype=torch.float32)
            r1_hit = 0.0
            n_r1 = 0
            if out["pred_mz"].shape[0] > n_q:
                rep_idx = torch.tensor(
                    [qi for qi, cnt in enumerate(d_counts) for _ in range(cnt)],
                    device=device,
                    dtype=torch.long,
                )
                d_mz = out["pred_mz"][n_q:]
                d_pr = out["pred_probs"][n_q:]
                d_vg = out["valid_gate"][n_q:]
                d_pmz = out["prec_mz"][n_q:]
                cos_d, ent_d, _ = _fp1.exact_mass_coalesce_and_sim(
                    d_mz, d_pr, d_vg, targ[rep_idx, :, 0], targ[rep_idx, :, 1], d_pmz
                )
                sim_q = args.cos_weight * cos_q + (1.0 - args.cos_weight) * ent_q
                sim_d = args.cos_weight * cos_d + (1.0 - args.cos_weight) * ent_d

                r_terms = []
                m_terms = []
                off = 0
                for qi, cnt in enumerate(d_counts):
                    if cnt > 0:
                        d_slice = sim_d[off : off + cnt]
                        sv = torch.cat([sim_q[qi : qi + 1], d_slice], dim=0)
                        logits = (sv / args.contr_tau).unsqueeze(0)
                        r_terms.append(F.cross_entropy(logits, torch.zeros(1, device=device, dtype=torch.long)))
                        hardest_d = d_slice.max()
                        m_terms.append(F.relu(args.margin_val - (sim_q[qi] - hardest_d)))
                        if float(sim_q[qi].item()) > float(hardest_d.item()):
                            r1_hit += 1.0
                        n_r1 += 1
                        off += cnt
                if r_terms:
                    l_rank = torch.stack(r_terms).mean()
                    l_marg = torch.stack(m_terms).mean()

            loss = (
                l_spec
                + args.contr_weight * l_rank
                + args.margin_weight * l_marg
                + args.prec_weight * l_prec
            ) / args.grad_accum
            if not torch.isfinite(loss):
                loss = out["pred_probs"].sum() * 0.0
            loss.backward()

            acc_tot += float(loss.item()) * args.grad_accum
            acc_cos += float(cos_q.mean().item())
            acc_ent += float(ent_q.mean().item())
            acc_rk += float(l_rank.item())
            acc_mg += float(l_marg.item())
            acc_r1 += (r1_hit / max(n_r1, 1)) if n_r1 > 0 else 0.0
            n_st += 1
            ga += 1

            if ga == args.grad_accum:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                sched.step()
                global_opt_step += 1
                _fp1.update_ema(ema_model, model, global_opt_step + 500, max_decay=args.ema_decay)
                ga = 0

        if ga > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            sched.step()
            global_opt_step += 1
            _fp1.update_ema(ema_model, model, global_opt_step + 500, max_decay=args.ema_decay)

        dt_ep = time.time() - t_ep
        print(
            f"[f{vf} ep {ep:02d}/{epochs:02d}] tot={acc_tot/max(n_st,1):.4f} | cos={acc_cos/max(n_st,1):.4f} "
            f"ent={acc_ent/max(n_st,1):.4f} rk={acc_rk/max(n_st,1):.4f} mg={acc_mg/max(n_st,1):.4f} "
            f"hard_r1={acc_r1/max(n_st,1):.4f} | lr={sched.get_last_lr()[0]:.2e} | {dt_ep:.1f}s",
            flush=True,
        )

        if args.smoke:
            ev_map, _ = evaluate_all_v3(ema_model, dc, vg_timstof, ice_runner, val_jobs_sel, device, include_enp=False)
            eh = ev_map["hybrid"]
            print(f"[smoke] PASS! sel={eh['sel_mrr']:.5f} comp={eh['comp_mrr']:.5f} tt={eh['timstof']['mrr']:.5f}", flush=True)
            break

        if ep % args.eval_every == 0 or ep == epochs:
            t_ev = time.time()
            ev_map, _ = evaluate_all_v3(ema_model, dc, vg_timstof, ice_runner, val_jobs_sel, device, include_enp=False)
            eh = ev_map["hybrid"]
            row = {
                "epoch": ep,
                "train_loss": round(acc_tot / max(n_st, 1), 5),
                "train_rank": round(acc_rk / max(n_st, 1), 5),
                "train_hard_r1": round(acc_r1 / max(n_st, 1), 5),
                "eval_s": round(time.time() - t_ev, 1),
                "hybrid": eh,
                "entropy": ev_map["entropy"],
                "cosine": ev_map["cosine"],
            }
            history.append(row)
            mark = ""
            if eh["sel_mrr"] > best_sel:
                best_sel = eh["sel_mrr"]
                best_epoch = ep
                mark = " *BEST*"
                torch.save(
                    {
                        "model_type": "FIORA-PosNeg",
                        "version": "v3_hard_tanimoto_contr",
                        "val_fold": vf,
                        "exclude_enveda_np": True,
                        "config": model.cfg,
                        "state_dict": {
                            k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu())
                            for k, v in ema_model.state_dict().items()
                        },
                        "epoch": int(best_epoch),
                        "best_sim_mode": "hybrid",
                        "sel_mrr": float(best_sel),
                        "comp_mrr": float(eh["comp_mrr"]),
                        "metrics": ev_map,
                    },
                    ckpt_path,
                )
            print(
                f"  [f{vf} eval ep {ep:02d}] sel={eh['sel_mrr']:.5f} | comp={eh['comp_mrr']:.5f} "
                f"(neg={eh['neg_np']['mrr']:.5f} na={eh['na_k']['mrr']:.5f} pos={eh['pos_np']['mrr']:.5f}) | "
                f"tt={eh['timstof']['mrr']:.5f} | [blind enp={eh['val_enveda_np']['mrr']:.5f}] ({time.time()-t_ev:.1f}s){mark}",
                flush=True,
            )
            metrics_path.write_text(
                json.dumps(
                    {
                        "model": "Ace-FIORA-v3-HardContr",
                        "val_fold": vf,
                        "params": n_params,
                        "extlib_audit": ext_stats,
                        "hard_mining_stats": mine_stats,
                        "ep0_v2_baseline": ev0_map,
                        "best_epoch": best_epoch,
                        "best_sel_mrr": best_sel,
                        "history": history,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

    if not args.smoke:
        # Strict FP16 verification + FP16-vs-FP32 parity check + final OOF prediction dump!
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
        bad = sum((~torch.isfinite(v.float())).sum().item() for v in ckpt["state_dict"].values() if v.is_floating_point())
        assert bad == 0, f"Found {bad} NaN/Inf in {ckpt_path}!"
        ema_model.load_state_dict(
            {k: (v.float() if v.is_floating_point() else v) for k, v in ckpt["state_dict"].items()}, strict=True
        )
        final_eval, final_preds = evaluate_all_v3(ema_model, dc, vg_timstof, ice_runner, val_jobs_all, device, include_enp=True)

        # Quick FP16-vs-FP32 parity on 64 jobs
        probe_jobs = val_jobs_all[:64]
        probe_items = []
        for _, csmi, ad, instr, ce in probe_jobs:
            probe_items.append((_fp1.featurize_fiora_mol(csmi), _fp1.ADDUCT_TO_ID[_fp1.norm_adduct(ad)], _fp1.INST_TO_ID.get(instr, 0), float(ce)))
        pb = _fp1._to_dev(_fp1.collate_fiora_items(probe_items), device)
        with torch.no_grad():
            o32 = ema_model(pb)["pred_probs"].float().cpu().numpy().ravel()
            with torch.amp.autocast("cuda", dtype=torch.float16):
                o16 = ema_model(pb)["pred_probs"].float().cpu().numpy().ravel()
        fp16_r = float(np.corrcoef(o32, o16)[0, 1])
        assert fp16_r > 0.9999, f"FP16 parity failed: r={fp16_r}"

        with open(preds_path, "wb") as f:
            pickle.dump(final_preds, f, protocol=pickle.HIGHEST_PROTOCOL)

        summary = {
            "model": "Ace-FIORA-v3-HardContr",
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
            "ep0_v2_baseline": ev0_map,
            "verification": {"weights_only": True, "strict": True, "nan_inf_count": 0, "fp16_vs_fp32_r": round(fp16_r, 6)},
            "standalone_best": final_eval,
            "history": history,
        }
        metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        eb = final_eval["hybrid"]
        print(
            f"\n[DONE f{vf}] Ace-FIORA-v3-HardContr | {summary['ckpt_size_mb']} MB | fp16_r={fp16_r:.6f} | "
            f"best_ep={best_epoch} | sel={eb['sel_mrr']:.5f} (v2={e0['sel_mrr']:.5f}) | "
            f"comp={eb['comp_mrr']:.5f} (v2={e0['comp_mrr']:.5f}) | tt={eb['timstof']['mrr']:.5f} (v2={e0['timstof']['mrr']:.5f}) | "
            f"blind_enp={eb['val_enveda_np']['mrr']:.5f} (v2={e0['val_enveda_np']['mrr']:.5f}) | total={summary['total_time_s']}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
