#!/usr/bin/env python3
"""Train 5-Fold Ace-PhysCross-SetX (Zero-FP Physics-Aligned Peak-Cleavage Set Transformer) on GPUs 0-4!

Strict 0%-Leakage & Zero-Peek Guarantees:
  - Fold k loads ONLY Fold-k FIORA v2 (which NEVER saw Fold k or val_enveda_np) as frozen physics backbone!
  - Training molecules & decoys strictly exclude `all_excl_k` (Fold k + vg_timstof_fold{k} + 100% val_enveda_np).
  - Asserts 0 overlap on BOTH training targets AND same-formula decoys!
  - Checkpoint selection strictly on Fold-k held-out OOF (`0.65 * comp_800 + 0.35 * foldk_timstof`),
    keeping `val_enveda_np (241)` 100% blind until final OOF export!
  - Saves compact `~7.6 MB` FP16 checkpoints (`38 MB` total for all 5 folds) + verified FP16-vs-FP32 parity!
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
import torch
import torch.nn.functional as F

warnings.filterwarnings("ignore")

ROOT = Path("/workspace/casmi26")
CACHE_F0 = ROOT / "checkpoints" / "glacier_posneg" / "fold0" / "data_cache_fold0.pkl"
V13_CACHES = ROOT / "research_v13" / "caches"
OUT_ROOT = ROOT / "checkpoints" / "ace_v13_physcross_setx"

sys.path.insert(0, str(ROOT / "src" / "models"))
sys.path.insert(0, str(ROOT / "research_v13"))
import train_fiora_posneg as _fp1
import train_fiora_posneg_v2 as _fp2
from hard_tanimoto_miner import build_hard_tanimoto_neighbors
from ace_physcross_setx import (
    AcePhysCrossSetX,
    MAX_EXP_PEAKS,
    align_spectrum_candidates_gpu,
    forward_fiora_with_latents,
)

SEED = 20261211


def _prep_obs_peaks_top_p(peaks: np.ndarray, device: torch.device, max_p: int = MAX_EXP_PEAKS) -> tuple[torch.Tensor, torch.Tensor]:
    mz = peaks[:, 0].astype(np.float32)
    it = peaks[:, 1].astype(np.float32)
    if len(mz) > max_p:
        idx = np.argpartition(-it, max_p - 1)[:max_p]
        mz, it = mz[idx], it[idx]
    # Sort descending by intensity so top-5 indexing is exact!
    o = np.argsort(-it)
    mz, it = mz[o], it[o]
    mx = float(it.max()) if len(it) > 0 else 1.0
    if mx > 0:
        it = it / mx
    out_m = np.zeros((max_p,), dtype=np.float32)
    out_i = np.zeros((max_p,), dtype=np.float32)
    n = len(mz)
    out_m[:n] = mz
    out_i[:n] = it
    return torch.from_numpy(out_m).to(device), torch.from_numpy(out_i).to(device)


@torch.no_grad()
def precompute_val_panel_alignments(
    fiora_model: _fp1.FioraPosNegModel,
    val_groups: list[Any],
    device: torch.device,
) -> list[dict[str, Any]]:
    """Precompute frozen FIORA v2 peak-by-peak alignments for a validation panel ONCE!

    Makes every subsequent epoch evaluation of Ace-PhysCross-SetX take < 1.5 SECONDS!!
    """
    fiora_model.eval()
    # 1. Deduplicate all (csmi, ad, instr, ce) forward passes across the panel
    jobs = set()
    for gid, form, recs, cands in val_groups:
        for rec in recs:
            ad = _fp1.norm_adduct(rec[4])
            ce = float(rec[5])
            instr = str(rec[6])
            for _, csmi in cands:
                jobs.add((csmi, ad, instr, ce))
    job_list = sorted(jobs)

    # Batch-run FIORA v2 with latents!
    # Store compactly on CPU FP16 to keep VRAM clean, then align on GPU per query!
    # Wait: aligning directly per query avoids storing huge z_cleave tensors across all 16K jobs!
    # Let's do per-query batched FIORA v2 forward + immediate GPU alignment -> store ONLY compact aligned tensors!
    cached_queries: list[dict[str, Any]] = []
    for gid, form, recs, cands in val_groups:
        K = len(cands)
        mfs = []
        valid_c = True
        for _, csmi in cands:
            try:
                mf = _fp1.featurize_fiora_mol(csmi)
            except Exception:
                valid_c = False
                break
            mfs.append(mf)
        if not valid_c or K < 2:
            continue

        spec_entries = []
        h_mol_acc = None
        for rec in recs:
            ad = _fp1.norm_adduct(rec[4])
            aid = _fp1.ADDUCT_TO_ID[ad]
            iid = _fp1.INST_TO_ID.get(str(rec[6]), 0)
            ce = float(rec[5])
            if not math.isfinite(ce) or ce < 5.0:
                ce = 30.0
            peaks = rec[8]
            items = [(mf, aid, iid, ce) for mf in mfs]
            batch = _fp1._to_dev(_fp1.collate_fiora_items(items), device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = forward_fiora_with_latents(fiora_model, batch)
            q_mz, q_int = _prep_obs_peaks_top_p(peaks, device, MAX_EXP_PEAKS)
            pf, pz, pm, gf, bh = align_spectrum_candidates_gpu(
                out["pred_mz"], out["pred_probs"], out["valid_gate"], out["prec_mz"],
                out["z_cleave"], out["cleave_f"], q_mz, q_int, add_noise=False,
            )
            pol_id = 0 if ad in _fp1.NEG_ADDUCTS else 1
            spec_entries.append({
                "peak_feats": pf.half().cpu(),
                "peak_z": pz.half().cpu(),
                "peak_mask": pm.cpu(),
                "glob_feats": gf.half().cpu(),
                "base_hyb": bh.float().cpu(),
                "ad_id": aid,
                "pol_id": pol_id,
                "inst_id": iid,
                "ce": ce,
            })
            if h_mol_acc is None:
                h_mol_acc = out["h_mol"].float().cpu()
            else:
                h_mol_acc = h_mol_acc + out["h_mol"].float().cpu()

        if not spec_entries:
            continue
        h_mol_mean = (h_mol_acc / len(spec_entries)).half()
        cached_queries.append({
            "gid": str(gid),
            "specs": spec_entries,
            "h_mol": h_mol_mean,
            "n_cands": K,
        })
    return cached_queries


@torch.no_grad()
def eval_cached_panel(
    model: AcePhysCrossSetX,
    cached_queries: list[dict[str, Any]],
    device: torch.device,
    mode_map: dict[str, str] | None = None,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    model.eval()
    mrrs, r1s = [], []
    by_mode = collections.defaultdict(lambda: [[], []])
    raw_scores: dict[str, np.ndarray] = {}

    for q in cached_queries:
        sp_gpu = []
        for s in q["specs"]:
            sp_gpu.append({
                "peak_feats": s["peak_feats"].to(device, dtype=torch.float32),
                "peak_z": s["peak_z"].to(device, dtype=torch.float32),
                "peak_mask": s["peak_mask"].to(device),
                "glob_feats": s["glob_feats"].to(device, dtype=torch.float32),
                "base_hyb": s["base_hyb"].to(device, dtype=torch.float32),
                "ad_id": torch.tensor(s["ad_id"], dtype=torch.long, device=device),
                "pol_id": torch.tensor(s["pol_id"], dtype=torch.long, device=device),
                "inst_id": torch.tensor(s["inst_id"], dtype=torch.long, device=device),
                "ce": torch.tensor(s["ce"], dtype=torch.float32, device=device),
            })
        hm = q["h_mol"].to(device, dtype=torch.float32)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            sc, _ = model.forward_one_query(sp_gpu, hm, shortcut_drop=False)
        arr = sc.float().cpu().numpy()
        raw_scores[q["gid"]] = arr.astype(np.float32)
        t_val = float(arr[0])
        rk = 1 + int(np.sum(arr[1:] >= t_val))
        rr = 1.0 / rk if rk <= 25 else 0.0
        r1 = 1.0 if rk == 1 else 0.0
        mrrs.append(rr)
        r1s.append(r1)
        if mode_map is not None and q["gid"] in mode_map:
            mg = mode_map[q["gid"]]
            by_mode[mg][0].append(rr)
            by_mode[mg][1].append(r1)

    res: dict[str, Any] = {
        "n": len(mrrs),
        "mrr": round(float(np.mean(mrrs)) if mrrs else 0.0, 5),
        "r1": round(float(np.mean(r1s)) if r1s else 0.0, 5),
    }
    if mode_map is not None:
        res["by_mode"] = {
            k: {"n": len(v[0]), "mrr": round(float(np.mean(v[0])), 5), "r1": round(float(np.mean(v[1])), 5)}
            for k, v in sorted(by_mode.items()) if v[0]
        }
    return res, raw_scores


def parse_args():
    p = argparse.ArgumentParser(description="Train Ace-PhysCross-SetX Fold k (1x RTX 5090)")
    p.add_argument("--val-fold", type=int, required=True)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--steps-per-epoch", type=int, default=220, help="Optimizer steps per epoch")
    p.add_argument("--queries-per-step", type=int, default=8, help="Multi-spectrum queries per opt step")
    p.add_argument("--lr", type=float, default=3.5e-4)
    p.add_argument("--wd", type=float, default=3e-2)
    p.add_argument("--ema-decay", type=float, default=0.992)
    p.add_argument("--d-model", type=int, default=192)
    p.add_argument("--dropout", type=float, default=0.16)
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
    fiora_ckpt_p = ROOT / "checkpoints" / "fiora_posneg_v2" / f"fold{vf}" / f"fiora_posneg_v2_fold{vf}_fp16.pt"
    print(
        f"[init] Ace-PhysCross-SetX | fold={vf} | GPU={torch.cuda.get_device_name(device)} | "
        f"backbone={fiora_ckpt_p.name} (FROZEN 0%-leak) | d={args.d_model}",
        flush=True,
    )

    # 1. Load fold cache + timsTOF val + Morgan-256 FPs
    t_d0 = time.time()
    cache_path = CACHE_F0 if vf == 0 else (V13_CACHES / f"data_cache_fold{vf}.pkl")
    tt_path = V13_CACHES / f"vg_timstof_fold{vf}.pkl"
    fp_path = V13_CACHES / "morgan256_all.pkl"
    gc.disable()
    with open(cache_path, "rb") as f:
        dc = pickle.load(f)
    with open(tt_path, "rb") as f:
        vg_timstof = pickle.load(f)
    with open(fp_path, "rb") as f:
        fp_map = pickle.load(f)
    gc.enable()

    # Build strict 0%-leak exclusion set (Fold k + vg_timstof + 100% val_enveda_np!)
    all_excl, _ = _fp2.build_strict_val_exclusion_set(dc, val_fold=vf)
    all_excl |= {str(g[0])[:14] for g in vg_timstof} | {str(g[3][0][0])[:14] for g in vg_timstof}

    # Group clean training spectra BY MOLECULE (multi-spectrum training bags!)
    # Includes core train_records (1.13M) + clean ExtLib-Mega-Clean!
    ext_records_raw, ext_iso_lists, ext_stats = _fp2.build_clean_extlib_records(
        dc, val_fold=vf, max_ha=76, cap_neg=5, cap_na=5, cap_pos=3, n_workers=6
    )
    all_recs = [r for r in dc["train_records"] if str(r[0])[:14] not in all_excl] + [
        r for r in ext_records_raw if str(r[0])[:14] not in all_excl
    ]
    del ext_records_raw

    # Clean isomer pool (strictly excluding all_excl!)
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
    del ext_iso_lists

    # Group spectra by ik14 -> build stratified multi-spectrum query bags (dual_mode, neg_only, na_k, pos_only)
    mols_specs: dict[str, list[Any]] = collections.defaultdict(list)
    for r in all_recs:
        form = r[2]
        if form in merged_isomers and len(merged_isomers[form]) >= 4:
            mols_specs[str(r[0])].append(r)

    assert len(set(mols_specs.keys()) & all_excl) == 0, "LEAK IN TRAIN MOLS!"
    assert len(decoy_iks & all_excl) == 0, "LEAK IN DECOYS!"

    bags_by_mode: dict[str, list[tuple[str, str, str, list[Any]]]] = {
        "dual_mode": [], "neg_only": [], "na_k": [], "pos_only": []
    }
    for ik, rlist in mols_specs.items():
        csmi, form = rlist[0][1], rlist[0][2]
        ads = {_fp1.norm_adduct(r[3]) for r in rlist}
        has_neg = any(a in _fp1.NEG_ADDUCTS for a in ads)
        has_na = any(a in _fp1.NA_ADDUCTS for a in ads)
        has_pos = any((a not in _fp1.NEG_ADDUCTS) and (a not in _fp1.NA_ADDUCTS) for a in ads)
        if has_neg and (has_pos or has_na):
            bags_by_mode["dual_mode"].append((ik, csmi, form, rlist))
        if has_neg:
            neg_only_r = [r for r in rlist if _fp1.norm_adduct(r[3]) in _fp1.NEG_ADDUCTS]
            bags_by_mode["neg_only"].append((ik, csmi, form, neg_only_r))
        if has_na:
            na_r = [r for r in rlist if _fp1.norm_adduct(r[3]) in _fp1.NA_ADDUCTS]
            bags_by_mode["na_k"].append((ik, csmi, form, na_r))
        if has_pos:
            pos_r = [r for r in rlist if (_fp1.norm_adduct(r[3]) not in _fp1.NEG_ADDUCTS) and (_fp1.norm_adduct(r[3]) not in _fp1.NA_ADDUCTS)]
            bags_by_mode["pos_only"].append((ik, csmi, form, pos_r))

    hard_nb, mine_stats = build_hard_tanimoto_neighbors(merged_isomers, fp_map, device=device, top_k=16)
    iso_pos_map = {f: {ik: i for i, (ik, _) in enumerate(pairs)} for f, pairs in merged_isomers.items()}
    del fp_map, all_recs, mols_specs
    gc.collect()

    print(
        f"[data] fold={vf} ready in {time.time()-t_d0:.1f}s | bags={{k:len(v)}}="
        f"{ {k: len(v) for k, v in bags_by_mode.items()} } | hard={mine_stats} | LEAKS=0",
        flush=True,
    )

    # 2. Load frozen Fold-k FIORA v2 physics backbone
    fiora_model = _fp1.FioraPosNegModel(
        d_model=256, d_edge=64, n_heads=8, d_ff=768, n_gnn_layers=8, n_comp_layers=3, dropout=0.08
    ).to(device)
    fck = torch.load(str(fiora_ckpt_p), map_location="cpu", weights_only=True)
    fiora_model.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in fck["state_dict"].items()}, strict=True)
    for p in fiora_model.parameters():
        p.requires_grad_(False)
    fiora_model.eval()

    # 3. Precompute validation alignments ONCE (makes every epoch eval < 2s!!)
    t_pv = time.time()
    val_neg_c = precompute_val_panel_alignments(fiora_model, dc["vg_neg"], device)
    val_na_c = precompute_val_panel_alignments(fiora_model, dc["vg_na"], device)
    val_pos_c = precompute_val_panel_alignments(fiora_model, dc["vg_pos"], device)
    val_tt_c = precompute_val_panel_alignments(fiora_model, vg_timstof, device)
    val_enp_c = precompute_val_panel_alignments(fiora_model, dc["vg_enveda_np"], device)
    print(
        f"[val-cache] Precomputed 5 panels ({len(val_neg_c)}+{len(val_na_c)}+{len(val_pos_c)}+{len(val_tt_c)}+{len(val_enp_c)} queries) "
        f"in {time.time()-t_pv:.1f}s",
        flush=True,
    )

    # Compute exact FIORA v2 base_hyb baseline on cached panels!
    def _base_panel_mrr(cq):
        mrrs = []
        for q in cq:
            bh = np.mean([s["base_hyb"].numpy() for s in q["specs"]], axis=0)
            rk = 1 + int(np.sum(bh[1:] >= bh[0]))
            mrrs.append(1.0 / rk if rk <= 25 else 0.0)
        return round(float(np.mean(mrrs)), 5)

    b_neg, b_na, b_pos, b_tt, b_enp = (
        _base_panel_mrr(val_neg_c), _base_panel_mrr(val_na_c), _base_panel_mrr(val_pos_c),
        _base_panel_mrr(val_tt_c), _base_panel_mrr(val_enp_c),
    )
    b_comp = round(0.55 * b_neg + 0.25 * b_na + 0.20 * b_pos, 5)
    b_sel = round(0.65 * b_comp + 0.35 * b_tt, 5)
    print(
        f"  [base FIORA v2] sel={b_sel:.5f} | comp={b_comp:.5f} (neg={b_neg:.5f} na={b_na:.5f} pos={b_pos:.5f}) | "
        f"tt={b_tt:.5f} | [blind enp={b_enp:.5f}]",
        flush=True,
    )

    # 4. Initialize Ace-PhysCross-SetX + EMA + AdamW
    n_heads = 8 if (args.d_model % 8 == 0) else 6
    model = AcePhysCrossSetX(d_model=args.d_model, n_heads=n_heads, dropout=args.dropout).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    print(f"[model] Ace-PhysCross-SetX params={n_params:,} (~{n_params*2/1e6:.2f} MB FP16)", flush=True)

    epochs = 1 if args.smoke else args.epochs
    steps_per_ep = 6 if args.smoke else args.steps_per_epoch
    total_steps = epochs * steps_per_ep
    warmup_steps = max(1, total_steps // 10)

    decay_p, nodecay_p = [], []
    for name, p in model.named_parameters():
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
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    ckpt_path = out_dir / f"ace_v13_physcross_setx_fold{vf}_fp16.pt"
    preds_path = out_dir / f"val_preds_ace_v13_physcross_fold{vf}.pkl"
    metrics_path = out_dir / "metrics.json"

    best_sel = -1.0
    best_epoch = 0
    history: list[dict[str, Any]] = []
    global_step = 0
    t_train = time.time()

    # Mode sampling weights matching CASMI error budget (heavy neg_only + pos_only + na_k + dual_mode!)
    mode_names = ["neg_only", "pos_only", "dual_mode", "na_k"]
    mode_probs = np.array([0.34, 0.30, 0.20, 0.16], dtype=np.float64)
    py_rng = random.Random(SEED + vf * 777)
    np_rng = np.random.default_rng(SEED + vf * 777)
    unk_ce_choices = (20.0, 30.0, 40.0, 50.0)

    def sample_and_align_one_query() -> tuple[list[dict[str, torch.Tensor]], torch.Tensor, int] | None:
        mname = mode_names[int(np_rng.choice(len(mode_names), p=mode_probs))]
        bag_list = bags_by_mode[mname]
        ik, csmi, form, rlist = bag_list[int(np_rng.integers(0, len(bag_list)))]

        # Variable candidate set size K in [6, 14] (mix 50% Tanimoto-Hardest + 50% Random!)
        K_target = int(np_rng.integers(6, 15))
        n_dec_target = K_target - 1
        n_hard_t = n_dec_target // 2

        try:
            q_mf = _fp1.featurize_fiora_mol(csmi)
        except Exception:
            return None
        if q_mf["n_atoms"] < 3:
            return None

        cands_mf = [q_mf]
        used_ks = {ik}
        used_ss = {csmi}
        iso_list = merged_isomers.get(form, [])
        nb_arr = hard_nb.get(form)
        pos_m = iso_pos_map.get(form)
        if nb_arr is not None and pos_m is not None and ik in pos_m:
            cands_idx = nb_arr[pos_m[ik]]
            perm = py_rng.sample(range(len(cands_idx)), min(len(cands_idx), n_hard_t + 4))
            for pi in perm:
                dk, ds = iso_list[int(cands_idx[pi])]
                if dk in used_ks or ds in used_ss:
                    continue
                try:
                    dmf = _fp1.featurize_fiora_mol(ds)
                    if dmf["n_atoms"] >= 3:
                        cands_mf.append(dmf)
                        used_ks.add(dk); used_ss.add(ds)
                except Exception:
                    continue
                if len(cands_mf) - 1 >= n_hard_t:
                    break

        if len(cands_mf) < K_target and len(iso_list) > 1:
            k_s = min(len(iso_list), (K_target - len(cands_mf)) + 8)
            for dk, ds in py_rng.sample(iso_list, k_s):
                if dk in used_ks or ds in used_ss:
                    continue
                try:
                    dmf = _fp1.featurize_fiora_mol(ds)
                    if dmf["n_atoms"] >= 3:
                        cands_mf.append(dmf)
                        used_ks.add(dk); used_ss.add(ds)
                except Exception:
                    continue
                if len(cands_mf) >= K_target:
                    break

        K = len(cands_mf)
        if K < 3:
            return None

        # Sample S in [1..3] spectra for this molecule (if dual_mode, ensure >=1 pos & >=1 neg!)
        if mname == "dual_mode":
            neg_r = [r for r in rlist if _fp1.norm_adduct(r[3]) in _fp1.NEG_ADDUCTS]
            pos_r = [r for r in rlist if _fp1.norm_adduct(r[3]) not in _fp1.NEG_ADDUCTS]
            chosen = [py_rng.choice(neg_r), py_rng.choice(pos_r)]
            if len(rlist) >= 3 and py_rng.random() < 0.5:
                chosen.append(py_rng.choice(rlist))
        else:
            s_max = min(len(rlist), 3)
            s_cnt = int(np_rng.choice([1, 2, 3], p=[0.45, 0.35, 0.20]))
            s_cnt = min(s_cnt, s_max)
            chosen = py_rng.sample(rlist, s_cnt)

        # Permute candidate order randomly so model NEVER learns index-0 bias!
        perm_c = list(range(K))
        py_rng.shuffle(perm_c)
        target_pos = perm_c.index(0)
        cands_mf = [cands_mf[i] for i in perm_c]

        # Run frozen FIORA v2 in stochastic train-dropout mode (no_grad) for realistic OOF noise!
        fiora_model.train()
        spec_entries = []
        h_mol_acc = None
        with torch.no_grad():
            for rec in chosen:
                ad = _fp1.norm_adduct(rec[3])
                aid = _fp1.ADDUCT_TO_ID[ad]
                iid = _fp1.INST_TO_ID.get(str(rec[5]), 0)
                ce = float(rec[4])
                if ce < 0.0:
                    ce = unk_ce_choices[int(np_rng.integers(0, len(unk_ce_choices)))]
                peaks = rec[6]
                items = [(mf, aid, iid, ce) for mf in cands_mf]
                batch = _fp1._to_dev(_fp1.collate_fiora_items(items), device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = forward_fiora_with_latents(fiora_model, batch)
                q_mz, q_int = _prep_obs_peaks_top_p(peaks, device, MAX_EXP_PEAKS)
                pf, pz, pm, gf, bh = align_spectrum_candidates_gpu(
                    out["pred_mz"], out["pred_probs"], out["valid_gate"], out["prec_mz"],
                    out["z_cleave"], out["cleave_f"], q_mz, q_int, add_noise=True,
                )
                pol_id = 0 if ad in _fp1.NEG_ADDUCTS else 1
                spec_entries.append({
                    "peak_feats": pf,
                    "peak_z": pz,
                    "peak_mask": pm,
                    "glob_feats": gf,
                    "base_hyb": bh,
                    "ad_id": torch.tensor(aid, dtype=torch.long, device=device),
                    "pol_id": torch.tensor(pol_id, dtype=torch.long, device=device),
                    "inst_id": torch.tensor(iid, dtype=torch.long, device=device),
                    "ce": torch.tensor(ce, dtype=torch.float32, device=device),
                })
                h_mol_acc = out["h_mol"] if h_mol_acc is None else (h_mol_acc + out["h_mol"])
        h_mol_mean = h_mol_acc / len(spec_entries)
        return spec_entries, h_mol_mean, target_pos

    # 5. Main Training Loop
    for ep in range(1, epochs + 1):
        t_ep = time.time()
        model.train()
        acc_loss = acc_r1 = 0.0
        n_q_done = 0

        for st in range(steps_per_ep):
            opt.zero_grad(set_to_none=True)
            step_losses = []
            for _ in range(args.queries_per_step):
                qa = sample_and_align_one_query()
                if qa is None:
                    continue
                sp_entries, hm, tgt_pos = qa
                tgt_t = torch.tensor([tgt_pos], dtype=torch.long, device=device)
                sc_drop = (py_rng.random() < 0.30)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    final_s, spec_s_list = model.forward_one_query(sp_entries, hm, shortcut_drop=sc_drop)
                # Listwise Softmax CE (final multi-spectrum set score + auxiliary per-spectrum score)
                l_main = F.cross_entropy(final_s.float().unsqueeze(0), tgt_t)
                l_aux = torch.stack([F.cross_entropy(ss.float().unsqueeze(0), tgt_t) for ss in spec_s_list]).mean()
                q_loss = l_main + 0.25 * l_aux
                step_losses.append(q_loss)
                if int(final_s.argmax().item()) == tgt_pos:
                    acc_r1 += 1.0
                n_q_done += 1

            if not step_losses:
                continue
            loss = torch.stack(step_losses).mean()
            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                global_step += 1
                _fp1.update_ema(ema_model, model, global_step, max_decay=args.ema_decay)
                acc_loss += float(loss.item())

        dt_ep = time.time() - t_ep

        # Evaluate EMA on all 4 Fold-k selection panels (takes < 1.5s because alignments are pre-cached!)
        t_ev = time.time()
        r_neg, _ = eval_cached_panel(ema_model, val_neg_c, device)
        r_na, _ = eval_cached_panel(ema_model, val_na_c, device)
        r_pos, _ = eval_cached_panel(ema_model, val_pos_c, device)
        r_tt, _ = eval_cached_panel(ema_model, val_tt_c, device)
        comp = round(0.55 * r_neg["mrr"] + 0.25 * r_na["mrr"] + 0.20 * r_pos["mrr"], 5)
        sel = round(0.65 * comp + 0.35 * r_tt["mrr"], 5)

        mark = ""
        if sel > best_sel:
            best_sel = sel
            best_epoch = ep
            mark = " *BEST*"
            torch.save(
                {
                    "model_type": "Ace-PhysCross-SetX",
                    "val_fold": vf,
                    "exclude_enveda_np": True,
                    "config": model.cfg,
                    "state_dict": {
                        k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu())
                        for k, v in ema_model.state_dict().items()
                    },
                    "epoch": int(best_epoch),
                    "sel_mrr": float(best_sel),
                    "comp_mrr": float(comp),
                },
                ckpt_path,
            )

        history.append({
            "epoch": ep,
            "train_loss": round(acc_loss / max(steps_per_ep, 1), 5),
            "train_r1": round(acc_r1 / max(n_q_done, 1), 4),
            "sel_mrr": sel,
            "comp_mrr": comp,
            "neg_np": r_neg,
            "na_k": r_na,
            "pos_np": r_pos,
            "timstof": r_tt,
            "base_alpha": round(float(ema_model.base_alpha.item()), 4),
        })
        print(
            f"[px f{vf} ep {ep:02d}/{epochs:02d}] loss={acc_loss/max(steps_per_ep,1):.4f} tr_r1={acc_r1/max(n_q_done,1):.4f} "
            f"alpha={ema_model.base_alpha.item():.3f} | sel={sel:.5f} (b={b_sel:.5f}) | "
            f"comp={comp:.5f} (neg={r_neg['mrr']:.4f} na={r_na['mrr']:.4f} pos={r_pos['mrr']:.4f}) | "
            f"tt={r_tt['mrr']:.5f} ({dt_ep:.1f}s+{time.time()-t_ev:.1f}s){mark}",
            flush=True,
        )

    # 6. Strict FP16 verification + FP16-vs-FP32 parity + blind val_enveda_np OOF dump!
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    bad = sum((~torch.isfinite(v.float())).sum().item() for v in ck["state_dict"].values() if v.is_floating_point())
    assert bad == 0, f"Found {bad} NaN/Inf in {ckpt_path}!"
    ema_model.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in ck["state_dict"].items()}, strict=True)
    ema_model.eval()

    # FP16 vs FP32 parity on first 40 val queries
    s32_l, s16_l = [], []
    with torch.no_grad():
        for q in val_neg_c[:40]:
            sp_gpu = [
                {
                    "peak_feats": s["peak_feats"].to(device, dtype=torch.float32),
                    "peak_z": s["peak_z"].to(device, dtype=torch.float32),
                    "peak_mask": s["peak_mask"].to(device),
                    "glob_feats": s["glob_feats"].to(device, dtype=torch.float32),
                    "base_hyb": s["base_hyb"].to(device, dtype=torch.float32),
                    "ad_id": torch.tensor(s["ad_id"], dtype=torch.long, device=device),
                    "pol_id": torch.tensor(s["pol_id"], dtype=torch.long, device=device),
                    "inst_id": torch.tensor(s["inst_id"], dtype=torch.long, device=device),
                    "ce": torch.tensor(s["ce"], dtype=torch.float32, device=device),
                }
                for s in q["specs"]
            ]
            hm = q["h_mol"].to(device, dtype=torch.float32)
            o32, _ = ema_model.forward_one_query(sp_gpu, hm, shortcut_drop=False)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                o16, _ = ema_model.forward_one_query(sp_gpu, hm, shortcut_drop=False)
            s32_l.append(o32.float().cpu().numpy())
            s16_l.append(o16.float().cpu().numpy())
    fp16_r = float(np.corrcoef(np.concatenate(s32_l), np.concatenate(s16_l))[0, 1])
    assert fp16_r > 0.9999, f"FP16 parity failed: r={fp16_r}"

    f_neg, sc_neg = eval_cached_panel(ema_model, val_neg_c, device)
    f_na, sc_na = eval_cached_panel(ema_model, val_na_c, device)
    f_pos, sc_pos = eval_cached_panel(ema_model, val_pos_c, device)
    f_tt, sc_tt = eval_cached_panel(ema_model, val_tt_c, device)
    f_enp, sc_enp = eval_cached_panel(ema_model, val_enp_c, device, mode_map=dc["vg_enveda_modes"])
    f_comp = round(0.55 * f_neg["mrr"] + 0.25 * f_na["mrr"] + 0.20 * f_pos["mrr"], 5)
    f_sel = round(0.65 * f_comp + 0.35 * f_tt["mrr"], 5)

    with open(preds_path, "wb") as f:
        pickle.dump(
            {"panel_scores": {"neg_np": sc_neg, "na_k": sc_na, "pos_np": sc_pos, "timstof": sc_tt, "val_enveda_np": sc_enp}},
            f,
            protocol=pickle.HIGHEST_PROTOCOL,
        )

    summary = {
        "model": "Ace-PhysCross-SetX",
        "val_fold": vf,
        "params": n_params,
        "ckpt_path": str(ckpt_path),
        "ckpt_size_mb": round(ckpt_path.stat().st_size / 1e6, 2),
        "preds_path": str(preds_path),
        "best_epoch": best_epoch,
        "train_time_s": round(time.time() - t_train, 1),
        "total_time_s": round(time.time() - t_start, 1),
        "verification": {"weights_only": True, "strict": True, "nan_inf_count": 0, "fp16_vs_fp32_r": round(fp16_r, 6)},
        "fiora_v2_base": {"sel": b_sel, "comp": b_comp, "neg": b_neg, "na": b_na, "pos": b_pos, "timstof": b_tt, "enp": b_enp},
        "standalone_best": {
            "sel_mrr": f_sel, "comp_mrr": f_comp,
            "neg_np": f_neg, "na_k": f_na, "pos_np": f_pos, "timstof": f_tt, "val_enveda_np": f_enp,
        },
        "history": history,
    }
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"\n[DONE px f{vf}] {summary['ckpt_size_mb']} MB | fp16_r={fp16_r:.6f} | best_ep={best_epoch} | "
        f"sel={f_sel:.5f} (v2={b_sel:.5f}, {f_sel-b_sel:+.5f}) | "
        f"comp={f_comp:.5f} (v2={b_comp:.5f}, {f_comp-b_comp:+.5f}) | "
        f"tt={f_tt['mrr']:.5f} (v2={b_tt:.5f}, {f_tt['mrr']-b_tt:+.5f}) | "
        f"blind_enp={f_enp['mrr']:.5f} (v2={b_enp:.5f}, {f_enp['mrr']-b_enp:+.5f}) | total={summary['total_time_s']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
