#!/usr/bin/env python3
"""Drop-in ICEBERG 2.1-PosNeg verification, single-GPU throughput benchmark, and
2-Paradigm Forward Ensemble check (`0.5 * GLACIER-PosNeg + 0.5 * ICEBERG-PosNeg`)
on the exact Fold-0 4-benchmark panel (`neg_np`, `na_k`, `pos_np`, `val_enveda_np`).

Usage (run on GPUs 4-7 ONLY — never touch GPUs 0-3):
  1) CUDA_VISIBLE_DEVICES=4,5,6,7 torchrun --nproc_per_node=4 --master_port=29512 \
       /workspace/casmi26/src/eval_iceberg_glacier_ensemble.py --mode glacier
  2) CUDA_VISIBLE_DEVICES=4,5,6,7 torchrun --nproc_per_node=4 --master_port=29512 \
       /workspace/casmi26/src/eval_iceberg_glacier_ensemble.py --mode iceberg
  3) /venv/main/bin/python \
       /workspace/casmi26/src/eval_iceberg_glacier_ensemble.py --mode ensemble
"""
from __future__ import annotations

import argparse
import collections
import datetime
import json
import os
import pickle
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

warnings.filterwarnings("ignore", category=SyntaxWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)

CACHE_PATH = Path("/workspace/casmi26/checkpoints/glacier_posneg/fold0/data_cache_fold0.pkl")
GLACIER_CKPT = Path("/workspace/casmi26/checkpoints/glacier_posneg/fold0/glacier_posneg_fold0.pt")
ICEBERG_CKPT = Path("/workspace/casmi26/checkpoints/iceberg_posneg/fold0/iceberg_inten_posneg_fold0.pt")
OUT_DIR = Path("/workspace/casmi26/checkpoints/iceberg_posneg/fold0")

NEG_ADDUCTS = {"[M-H]-", "[M+Cl]-", "[M-H2O-H]-", "[M+CHO2]-"}
NA_ADDUCTS = {"[M+Na]+", "[M+K]+"}


def init_ddp():
    ws = int(os.environ.get("WORLD_SIZE", "1"))
    rk = int(os.environ.get("RANK", "0"))
    lrk = int(os.environ.get("LOCAL_RANK", "0"))
    if ws > 1:
        torch.cuda.set_device(lrk)
        dist.init_process_group(backend="nccl", init_method="env://", timeout=datetime.timedelta(minutes=30))
    dev = torch.device(f"cuda:{lrk}" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    return dev, rk, ws


def load_val_panel():
    with open(CACHE_PATH, "rb") as f:
        db = pickle.load(f)
    return db["vg_neg"], db["vg_na"], db["vg_pos"], db["vg_enveda_np"], db["vg_enveda_modes"]


def collect_sorted_val_jobs(vg_list) -> list[tuple[int, str, str, str, float]]:
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    jobs = set()
    ha_cache: dict[str, int] = {}
    for groups in vg_list:
        for _, _, recs, cands in groups:
            for rec in recs:
                ad, ce, instr = rec[4], rec[5], rec[6]
                for _, csmi in cands:
                    if csmi not in ha_cache:
                        m = Chem.MolFromSmiles(csmi)
                        ha_cache[csmi] = int(m.GetNumHeavyAtoms()) if m is not None else 40
                    jobs.add((ha_cache[csmi], csmi, ad, instr, ce))
    return sorted(jobs)


@torch.no_grad()
def run_glacier_val():
    dev, rank, ws = init_ddp()
    sys.path.insert(0, "/workspace/casmi26/src/models")
    import train_glacier_posneg as tgp

    t0 = time.time()
    gl_runner = tgp.setup_glacier_env()
    log = gl_runner.Log(quiet=True)
    model = gl_runner.load_model(tgp.GLACIER_PKG, dev, log, ckpt=str(GLACIER_CKPT))
    model.eval()

    vg_neg, vg_na, vg_pos, vg_enveda_np, _ = load_val_panel()
    jobs = collect_sorted_val_jobs([vg_neg, vg_na, vg_pos, vg_enveda_np])
    my_jobs = jobs[rank::ws]

    from ms_pred.glacier import dataset as gl_ds

    collate = gl_ds.IntenDataset.collate_fn
    fz = gl_runner.Featurizer(model, cache=8192)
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
                items.append(fz.item(csmi, ad, ce, instr))
                valid_j.append(j)
            except Exception:
                continue
        if not items:
            continue
        b = gl_runner._batch_to_device(collate(items), dev)
        pred = model.forward(
            b["graphormer_input"], b["num_atoms"], b["adducts"], b["collision_engs"],
            root_form_vecs=b["root_form_vecs"], masses=b["masses"],
            adduct_mass_shifts=b["adduct_mass_shifts"], atom_form_vecs=b["atom_form_vecs"],
            adj_matrices=b["adj_matrices"], atom_hs=b["atom_hs"], total_hs=b["total_hs"],
            instruments=b["instruments"] if model.embed_instrument else None,
            include_magma=False, is_decoy=True,
        )
        raw = model._assemble_spec_frag(pred, b["adduct_mass_shifts"])["spec"]
        for j, s in zip(valid_j, raw):
            mz_p, it_p = gl_runner.post(s.float().cpu().numpy())
            if len(mz_p) > 0:
                _, csmi, ad, instr, ce = chunk[j]
                local_cache[(csmi, ad, instr, ce)] = gl_runner.prep_query(
                    mz_p.astype(np.float64), it_p.astype(np.float64),
                    gl_runner.FLOOR, gl_runner.TOPK, gl_runner.POWER, gl_runner.ENTW,
                )

    if ws > 1:
        gathered: list[Any] = [None] * ws if rank == 0 else []
        dist.gather_object(local_cache, gathered if rank == 0 else None, dst=0)
        if rank == 0:
            pred_cache = {}
            for d in gathered:
                pred_cache.update(d)
    else:
        pred_cache = local_cache

    if rank == 0:
        out_p = OUT_DIR / "val_preds_glacier_fold0.pkl"
        with open(out_p, "wb") as f:
            pickle.dump(pred_cache, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"[glacier] Saved {len(pred_cache):,}/{len(jobs):,} preds -> {out_p} in {time.time() - t0:.1f}s", flush=True)

    if ws > 1:
        dist.barrier()
        dist.destroy_process_group()


@torch.no_grad()
def run_iceberg_val_and_bench():
    dev, rank, ws = init_ddp()
    sys.path.insert(0, "/workspace/casmi26/src/models")
    import train_iceberg_posneg as tip

    t0 = time.time()
    ice_runner = tip.setup_iceberg_env()
    from ms_pred.iceberg import gen_model as gm_mod, inten_model as im_mod, joint_model as jm_mod

    c_gen = torch.load(os.path.join(tip.ICEBERG_PKG, "ckpt", "gen.pt"), map_location="cpu", weights_only=True)
    gen_hp = {k: v for k, v in dict(c_gen["hyper_parameters"]).items() if not str(k).startswith("_")}
    gen_model = gm_mod.FragGNN(**gen_hp)
    gen_model.load_state_dict(c_gen["state_dict"], strict=True)
    gen_model = gen_model.to(dev).eval()

    c_int = torch.load(str(ICEBERG_CKPT), map_location="cpu", weights_only=True)
    inten_hp = {k: v for k, v in dict(c_int["hyper_parameters"]).items() if not str(k).startswith("_")}
    inten_model = im_mod.IntenGNN(**inten_hp)
    inten_model.load_state_dict(c_int["state_dict"], strict=True)
    inten_model = inten_model.to(dev).eval()

    vg_neg, vg_na, vg_pos, vg_enveda_np, _ = load_val_panel()
    jobs = collect_sorted_val_jobs([vg_neg, vg_na, vg_pos, vg_enveda_np])
    my_jobs = jobs[rank::ws]

    eval_fz = tip.RootGraphFeaturizer(
        add_hs=bool(gen_hp.get("add_hs", True)),
        embed_elem_group=bool(gen_hp.get("embed_elem_group", True)),
        pe_embed_k=int(gen_hp.get("pe_embed_k", 14)),
        cache_cap=6000,
    )
    val_dag_chunks = tip.build_val_dag_cache(
        gen_model=gen_model, my_jobs=my_jobs, eval_fz=eval_fz, device=dev, max_nodes=100, eval_bs=48
    )

    local_cache: dict[tuple[str, str, str, float], tuple[np.ndarray, np.ndarray]] = {}
    for keys, cpu_inp in val_dag_chunks:
        inp = tip._move_inten_inputs(cpu_inp, dev)
        out = inten_model.forward(
            graphs=inp["graphs"], root_repr=inp["root_repr"], ind_maps=inp["ind_maps"],
            num_frags=inp["num_frags"], broken=inp["broken"], collision_engs=inp["collision_engs"],
            precursor_mzs=inp["precursor_mzs"], adducts=inp["adducts"],
            instruments=inp["instruments"] if inten_model.embed_instrument else None,
            max_add_hs=inp["max_add_hs"], max_remove_hs=inp["max_remove_hs"],
            masses=inp["masses"], root_forms=inp["root_forms"], frag_forms=inp["frag_forms"],
        )
        out_specs = out["output"][:, :, 0, :]
        masses = inp["masses"]
        if not inten_model.include_unshifted_mz:
            masses = masses[:, :, :1, :].contiguous()
        num_frags = inp["num_frags"]
        for idx_i, key in enumerate(keys):
            nf = int(num_frags[idx_i].item())
            om = masses[idx_i, :nf].reshape(-1)
            oi = out_specs[idx_i, :nf].reshape(-1)
            sp_np = torch.stack((om, oi), dim=1).float().cpu().numpy()
            mz_p, it_p = ice_runner.post(sp_np)
            if len(mz_p) > 0:
                local_cache[key] = ice_runner.prep_query(
                    mz_p.astype(np.float64), it_p.astype(np.float64),
                    ice_runner.FLOOR, ice_runner.TOPK, ice_runner.POWER, ice_runner.ENTW,
                )

    if ws > 1:
        gathered: list[Any] = [None] * ws if rank == 0 else []
        dist.gather_object(local_cache, gathered if rank == 0 else None, dst=0)
        if rank == 0:
            pred_cache = {}
            for d in gathered:
                pred_cache.update(d)
    else:
        pred_cache = local_cache

    if rank == 0:
        out_p = OUT_DIR / "val_preds_iceberg_fold0.pkl"
        with open(out_p, "wb") as f:
            pickle.dump(pred_cache, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"[iceberg] Saved {len(pred_cache):,}/{len(jobs):,} preds -> {out_p} in {time.time() - t0:.1f}s", flush=True)

        # Single-GPU ice_runner.py drop-in verification & throughput benchmark on rank 0 (GPU 4)!
        jm = jm_mod.JointModel(gen_model, inten_model).to(dev)
        jm.eval()

        # 1. All-polarity drop-in smoke test via ice_runner.Predictor._run path
        log = ice_runner.Log(quiet=True)
        predictor = ice_runner.Predictor(jm, str(dev), bs=48, log=log)
        smoke_smis = [
            "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
            "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",
        ]
        smoke_adducts = ["[M+H]+", "[M-H]-", "[M+Na]+", "[M+CHO2]-", "[M+NH4]+", "[M-H2O+H]+"]
        smoke_counts = {}
        for ad in smoke_adducts:
            outs = predictor._run(smoke_smis, ad, "QTOF", 30.0)
            smoke_counts[ad] = [int(len(o[0])) for o in outs]

        # 2. Exact single-GPU throughput on 1,000 val_enveda_np jobs!
        enp_jobs = collect_sorted_val_jobs([vg_enveda_np])[:1000]

        # 2a. End-to-end JointModel.predict_mol via ice_runner.Predictor.predict (cold RDKit + FragGNN + IntenGNN + post)
        pred_jobs = {(csmi, ad, instr, ce) for _, csmi, ad, instr, ce in enp_jobs}
        predictor_bench = ice_runner.Predictor(jm, str(dev), bs=48, log=log)
        # Warmup 1 small batch
        _ = predictor_bench._run(smoke_smis, "[M+H]+", "QTOF", 30.0)
        torch.cuda.synchronize(dev)
        t_b0 = time.time()
        predictor_bench.predict(pred_jobs, deadline=float("inf"))
        torch.cuda.synchronize(dev)
        dt_ice_runner_e2e = time.time() - t_b0
        n_ice_done = predictor_bench.n_pred - predictor_bench.n_fail

        # 2b. Fast pre-featurized + batched-DAG end-to-end (RootGraphFeaturizer + run_frozen_gen_from_roots + IntenGNN)
        fz_cold = tip.RootGraphFeaturizer(
            add_hs=bool(gen_hp.get("add_hs", True)),
            embed_elem_group=bool(gen_hp.get("embed_elem_group", True)),
            pe_embed_k=int(gen_hp.get("pe_embed_k", 14)),
            cache_cap=6000,
        )
        torch.cuda.synchronize(dev)
        t_f0 = time.time()
        fast_chunks = tip.build_val_dag_cache(
            gen_model=gen_model, my_jobs=enp_jobs, eval_fz=fz_cold, device=dev, max_nodes=100, eval_bs=48
        )
        torch.cuda.synchronize(dev)
        t_f1 = time.time()
        n_fast = 0
        for keys, cpu_inp in fast_chunks:
            inp = tip._move_inten_inputs(cpu_inp, dev)
            out = inten_model.forward(
                graphs=inp["graphs"], root_repr=inp["root_repr"], ind_maps=inp["ind_maps"],
                num_frags=inp["num_frags"], broken=inp["broken"], collision_engs=inp["collision_engs"],
                precursor_mzs=inp["precursor_mzs"], adducts=inp["adducts"],
                instruments=inp["instruments"] if inten_model.embed_instrument else None,
                max_add_hs=inp["max_add_hs"], max_remove_hs=inp["max_remove_hs"],
                masses=inp["masses"], root_forms=inp["root_forms"], frag_forms=inp["frag_forms"],
            )
            out_specs = out["output"][:, :, 0, :]
            masses = inp["masses"]
            if not inten_model.include_unshifted_mz:
                masses = masses[:, :, :1, :].contiguous()
            num_frags = inp["num_frags"]
            for idx_i in range(len(keys)):
                nf = int(num_frags[idx_i].item())
                om = masses[idx_i, :nf].reshape(-1)
                oi = out_specs[idx_i, :nf].reshape(-1)
                _ = ice_runner.post(torch.stack((om, oi), dim=1).float().cpu().numpy())
                n_fast += 1
        torch.cuda.synchronize(dev)
        t_f2 = time.time()

        bench = {
            "ckpt_path": str(ICEBERG_CKPT),
            "ckpt_size_mb": round(ICEBERG_CKPT.stat().st_size / 1e6, 2),
            "weights_only_load": True,
            "strict_state_dict": True,
            "gpu_name": torch.cuda.get_device_name(dev),
            "all_polarity_smoke_peaks": smoke_counts,
            "n_jobs_benchmarked": len(enp_jobs),
            "ice_runner_e2e_specs_per_sec_1gpu": round(n_ice_done / max(dt_ice_runner_e2e, 1e-6), 2),
            "ice_runner_e2e_s": round(dt_ice_runner_e2e, 2),
            "ice_runner_n_fail": int(predictor_bench.n_fail),
            "fast_dag_plus_inten_e2e_specs_per_sec_1gpu": round(n_fast / max(t_f2 - t_f0, 1e-6), 2),
            "cached_dag_inten_only_specs_per_sec_1gpu": round(n_fast / max(t_f2 - t_f1, 1e-6), 2),
            "fast_dag_gen_s": round(t_f1 - t_f0, 2),
            "cached_dag_inten_s": round(t_f2 - t_f1, 2),
        }
        (OUT_DIR / "throughput_and_verify.json").write_text(json.dumps(bench, indent=2), encoding="utf-8")
        print(f"[verify+bench] {json.dumps(bench, indent=2)}", flush=True)

    if ws > 1:
        dist.barrier()
        dist.destroy_process_group()


def _score_blend(ice_runner, val_groups, cache_gl, cache_ic, w_gl: float, mode_map=None) -> dict[str, Any]:
    w_ic = 1.0 - w_gl
    mrrs, r1s, sims = [], [], []
    by_mode = collections.defaultdict(lambda: [[], []])
    by_ad_cat = collections.defaultdict(lambda: [[], []])

    for gid, form, recs, cands in val_groups:
        q_preps = []
        for rec in recs:
            _, _, _, _, ad, ce, instr, prec, peaks, _ = rec
            qm, qp = ice_runner.prep_query(
                peaks[:, 0].astype(np.float64), peaks[:, 1].astype(np.float64),
                ice_runner.FLOOR, ice_runner.TOPK, ice_runner.POWER, ice_runner.ENTW,
            )
            if len(qm) > 0:
                q_preps.append((ad, instr, ce, qm, qp))
        if not q_preps:
            continue

        scores = []
        per_cat_scores = collections.defaultdict(list)
        for c_idx, (ck, csmi) in enumerate(cands):
            ss = []
            cat_ss = collections.defaultdict(list)
            for ad, instr, ce, qm, qp in q_preps:
                key = (csmi, ad, instr, ce)
                pr_g = cache_gl.get(key)
                pr_i = cache_ic.get(key)
                s_g = float(ice_runner.entropy_sim(qm, qp, pr_g[0], pr_g[1], ice_runner.TOL, ice_runner.PPM)) if pr_g is not None else np.nan
                s_i = float(ice_runner.entropy_sim(qm, qp, pr_i[0], pr_i[1], ice_runner.TOL, ice_runner.PPM)) if pr_i is not None else np.nan

                if w_gl >= 0.9999:
                    s_val = s_g
                elif w_gl <= 0.0001:
                    s_val = s_i
                else:
                    if np.isfinite(s_g) and np.isfinite(s_i):
                        s_val = w_gl * s_g + w_ic * s_i
                    elif np.isfinite(s_g):
                        s_val = s_g
                    elif np.isfinite(s_i):
                        s_val = s_i
                    else:
                        s_val = np.nan

                if np.isfinite(s_val):
                    ss.append(s_val)
                    ac = "neg" if ad in NEG_ADDUCTS else ("na_k" if ad in NA_ADDUCTS else "pos")
                    cat_ss[ac].append(s_val)

            scores.append((ck, float(np.mean(ss)) if ss else -1.0))
            for ac, vals in cat_ss.items():
                per_cat_scores[ac].append((c_idx, float(np.mean(vals))))

        true_sc = scores[0][1]
        if true_sc < 0:
            continue
        sims.append(true_sc)
        rank = 1 + sum(1 for _, sc in scores[1:] if sc >= true_sc)
        rr = 1.0 / rank
        r1 = 1.0 if rank == 1 else 0.0
        mrrs.append(rr)
        r1s.append(r1)

        if mode_map is not None and gid in mode_map:
            mg = mode_map[gid]
            by_mode[mg][0].append(rr)
            by_mode[mg][1].append(r1)
            for ac, c_list in per_cat_scores.items():
                c_dict = dict(c_list)
                if 0 in c_dict and len(c_dict) >= 2:
                    t_ac = c_dict[0]
                    rk_ac = 1 + sum(1 for ci, sc in c_dict.items() if ci != 0 and sc >= t_ac)
                    by_ad_cat[ac][0].append(1.0 / rk_ac)
                    by_ad_cat[ac][1].append(1.0 if rk_ac == 1 else 0.0)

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
        out["by_adduct_group"] = {
            k: {"n": len(v[0]), "mrr": round(float(np.mean(v[0])), 5), "r1": round(float(np.mean(v[1])), 5)}
            for k, v in sorted(by_ad_cat.items()) if v[0]
        }
    return out


def run_ensemble():
    sys.path.insert(0, "/workspace/casmi26/src/models")
    import train_iceberg_posneg as tip

    ice_runner = tip.setup_iceberg_env()
    vg_neg, vg_na, vg_pos, vg_enveda_np, vg_enveda_modes = load_val_panel()

    with open(OUT_DIR / "val_preds_glacier_fold0.pkl", "rb") as f:
        cache_gl = pickle.load(f)
    with open(OUT_DIR / "val_preds_iceberg_fold0.pkl", "rb") as f:
        cache_ic = pickle.load(f)

    overlap = len(set(cache_gl.keys()) & set(cache_ic.keys()))
    print(f"[ensemble] Loaded GLACIER={len(cache_gl):,} preds, ICEBERG={len(cache_ic):,} preds, overlap={overlap:,}", flush=True)

    results = {}
    for w_gl in (1.0, 0.0, 0.5, 0.6, 0.4, 0.7, 0.3):
        tag = f"gl{int(round(w_gl*100))}_ic{int(round((1-w_gl)*100))}"
        ev_neg = _score_blend(ice_runner, vg_neg, cache_gl, cache_ic, w_gl)
        ev_na = _score_blend(ice_runner, vg_na, cache_gl, cache_ic, w_gl)
        ev_pos = _score_blend(ice_runner, vg_pos, cache_gl, cache_ic, w_gl)
        ev_enp = _score_blend(ice_runner, vg_enveda_np, cache_gl, cache_ic, w_gl, mode_map=vg_enveda_modes)
        comp = round(0.55 * ev_neg["mrr"] + 0.25 * ev_na["mrr"] + 0.20 * ev_pos["mrr"], 5)
        results[tag] = {
            "w_glacier": w_gl,
            "w_iceberg": round(1.0 - w_gl, 2),
            "comp_mrr": comp,
            "neg_np": ev_neg,
            "na_k": ev_na,
            "pos_np": ev_pos,
            "val_enveda_np": ev_enp,
        }
        print(
            f"  {tag:10s} | comp={comp:.5f} | neg_np={ev_neg['mrr']:.5f} (r1={ev_neg['r1']:.4f}) | "
            f"na_k={ev_na['mrr']:.5f} (r1={ev_na['r1']:.4f}) | pos_np={ev_pos['mrr']:.5f} (r1={ev_pos['r1']:.4f}) | "
            f"val_enveda_np={ev_enp['mrr']:.5f} (r1={ev_enp['r1']:.4f})",
            flush=True,
        )

    out_json = OUT_DIR / "ensemble_fold0_results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[ensemble] Saved full results -> {out_json}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["glacier", "iceberg", "ensemble"], required=True)
    args = p.parse_args()
    if args.mode == "glacier":
        run_glacier_val()
    elif args.mode == "iceberg":
        run_iceberg_val_and_bench()
    else:
        run_ensemble()


if __name__ == "__main__":
    main()
