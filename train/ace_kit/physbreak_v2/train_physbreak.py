"""Zero-Leakage Multi-Condition Physical Breakdown Trainer (`train_physbreak.py`).

Trains TWO complementary physical isomer ranking paradigms strictly on `train.parquet`
(`strict_cv_train_mask` for Stage-1 zero-leakage CV on `TimNP-CV-500` & `ENP-206`,
followed by full `in_train` refit for Kaggle deployment):
  1. `PhysBreak-SetTransformer`: 5-Fold Scaffold-Disjoint Pairwise-Physics Set-Transformer
  2. `PhysBreak-LambdaRank`:     5-Fold Scaffold-Disjoint Monotone LightGBM `lambdarank`
                                 compiled into an exact 0-dependency vectorized NumPy tree tensor!

Saves:
  - `cache/timnp_cv500/physbreak_cv_oof_top25.npz` (strictly zero-leakage Stage-1 CV predictions)
  - `models/physbreak_v1/` (Rule #750330 CC0-1.0 Kaggle dataset bundle including weights,
    compiled tree tensors, training code, configs, SHA256 manifest, and README.md).
"""
from __future__ import annotations

import hashlib
import json
import math
import multiprocessing as mp
import os
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(r"f:\周靖智kaggle比赛")
DATA_DIR = ROOT_DIR / "cache" / "scorer_data"
EVAL_DIR = ROOT_DIR / "cache" / "timnp_cv500"
OUT_MODEL_DIR = ROOT_DIR / "models" / "physbreak_v1"

sys.path.insert(0, str(ROOT_DIR / "src"))
import physbreak_features as pf

ADDUCT_VOCAB_REV = {
    0: "[M+H]+",
    1: "[M+Na]+",
    2: "[M+NH4]+",
    3: "[M+K]+",
    4: "[M-H2O+H]+",
    5: "[M-H]-",
    6: "[M+Cl]-",
    7: "[M+FA-H]-",
    8: "[M+Ac-H]-",
}


_WORKER_CAND_CACHE: dict[str, dict | None] = {}


def _worker_prep_smiles(smiles_chunk: list[str]) -> dict[str, dict | None]:
    return {s: pf.prepare_candidate_phys(s) for s in smiles_chunk}


def _worker_score_slates_selfcache(slates_chunk: list[tuple[list[dict], list[str]]]) -> tuple[np.ndarray, np.ndarray]:
    """Extract (B_chunk, K, 64) features inside worker process using process-local SMILES cache (tiny IPC!)."""
    global _WORKER_CAND_CACHE
    n_c = len(slates_chunk)
    K = len(slates_chunk[0][1])
    X = np.zeros((n_c, K, pf.N_PHYS_FEATS), dtype=np.float32)
    V = np.zeros((n_c, K), dtype=bool)
    for i, (spectra, cand_smis) in enumerate(slates_chunk):
        f, v = pf.extract_slate_phys_features(spectra, cand_smis, cand_cache=_WORKER_CAND_CACHE, tims_ppm_offset=-1.5)
        X[i, : len(cand_smis)] = f
        V[i, : len(cand_smis)] = v
    if len(_WORKER_CAND_CACHE) > 35000:
        _WORKER_CAND_CACHE.clear()
    return X, V


def compile_lgb_booster_to_numpy(booster) -> dict[str, np.ndarray]:
    """Compile LightGBM Booster trees into flat NumPy arrays for 0-dependency exact inference."""
    dump = booster.dump_model()
    trees = dump["tree_info"]
    n_trees = len(trees)

    max_nodes = 0
    parsed_trees = []
    for t in trees:
        nodes = []

        def visit(node: dict) -> int:
            idx = len(nodes)
            nodes.append(None)
            if "leaf_value" in node:
                nodes[idx] = (-1, -1, 0, 0.0, float(node["leaf_value"]))
            else:
                # LightGBM numeric default: value <= threshold goes left, > threshold goes right
                feat = int(node["split_feature"])
                thr = float(node["threshold"])
                lc = visit(node["left_child"])
                rc = visit(node["right_child"])
                nodes[idx] = (lc, rc, feat, thr, 0.0)
            return idx

        visit(t["tree_structure"])
        max_nodes = max(max_nodes, len(nodes))
        parsed_trees.append(nodes)

    left = np.full((n_trees, max_nodes), -1, dtype=np.int32)
    right = np.full((n_trees, max_nodes), -1, dtype=np.int32)
    feat = np.zeros((n_trees, max_nodes), dtype=np.int32)
    thresh = np.zeros((n_trees, max_nodes), dtype=np.float64)
    val = np.zeros((n_trees, max_nodes), dtype=np.float64)

    for ti, nodes in enumerate(parsed_trees):
        for ni, (lc, rc, ft, th, vl) in enumerate(nodes):
            left[ti, ni] = lc
            right[ti, ni] = rc
            feat[ti, ni] = ft
            thresh[ti, ni] = th
            val[ti, ni] = vl

    return {
        "left": left,
        "right": right,
        "feat": feat,
        "thresh": thresh,
        "val": val,
    }


def predict_compiled_trees(tree_dict: dict[str, np.ndarray], X: np.ndarray) -> np.ndarray:
    """Vectorized pure-NumPy evaluation of compiled LightGBM trees on X: (N, F)."""
    X64 = np.asarray(X, dtype=np.float64)
    N = X64.shape[0]
    left = tree_dict["left"]
    right = tree_dict["right"]
    feat = tree_dict["feat"]
    thresh = tree_dict["thresh"]
    val = tree_dict["val"]
    n_trees = left.shape[0]

    out = np.zeros(N, dtype=np.float64)
    row_idx = np.arange(N)
    for t in range(n_trees):
        lc_t = left[t]
        rc_t = right[t]
        ft_t = feat[t]
        th_t = thresh[t]
        vl_t = val[t]
        node = np.zeros(N, dtype=np.int32)
        while True:
            is_internal = lc_t[node] >= 0
            if not np.any(is_internal):
                break
            act = np.flatnonzero(is_internal)
            nd = node[act]
            f_vals = X64[act, ft_t[nd]]
            go_left = f_vals <= th_t[nd]
            node[act] = np.where(go_left, lc_t[nd], rc_t[nd])
        out += vl_t[node]
    return out


def build_eval_timnp500_features(n_workers: int = 10) -> tuple[np.ndarray, np.ndarray]:
    cache_p = EVAL_DIR / "timnp500_phys64.npz"
    if cache_p.exists():
        z = np.load(cache_p)
        return z["X"].astype(np.float32), z["V"].astype(bool)

    t0 = time.time()
    test_df = pd.read_parquet(EVAL_DIR / "timnp500_test_spectra.parquet")
    sub_df = pd.read_csv(EVAL_DIR / "timnp500_base_top25.csv")

    qrows = defaultdict(list)
    for r in test_df.itertuples(index=False):
        qrows[str(r.molecule_id)].append(
            {
                "mzs": np.asarray(r.ms2_mzs, dtype=np.float64),
                "intensities": np.asarray(r.ms2_normalized_intensities, dtype=np.float64),
                "precursor_mz": float(r.precursor_mz),
                "adduct": str(r.adduct),
                "ionization_mode": str(r.ionization_mode),
                "collision_energy_ev": r.collision_energy_ev,
            }
        )

    cands_list = [str(r.smiles).split(";")[:25] for r in sub_df.itertuples(index=False)]
    mids_list = [str(r.molecule_id) for r in sub_df.itertuples(index=False)]
    uniq_smis = sorted({s for cs in cands_list for s in cs})

    chunks = [uniq_smis[i::n_workers] for i in range(n_workers)]
    cand_cache = {}
    with mp.Pool(n_workers) as pool:
        for d in pool.map(_worker_prep_smiles, chunks):
            cand_cache.update(d)

    N = len(mids_list)
    X = np.zeros((N, 25, pf.N_PHYS_FEATS), dtype=np.float32)
    V = np.zeros((N, 25), dtype=bool)
    for i, (mid_s, cs) in enumerate(zip(mids_list, cands_list)):
        f, v = pf.extract_slate_phys_features(qrows[mid_s], cs, cand_cache=cand_cache, tims_ppm_offset=-1.5)
        X[i, : len(cs)] = f
        V[i, : len(cs)] = v

    np.savez_compressed(cache_p, X=X, V=V)
    print(f"[physbreak-eval] Built TimNP-CV-500 (500 x 25 x 64) in {time.time()-t0:.1f}s -> {cache_p}", flush=True)
    return X, V


def build_training_slates(
    n_slates: int = 10000,
    k_cands: int = 16,
    use_full_train: bool = False,
    n_workers: int = 10,
    seed: int = 20261213,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build real Bruker timsTOF multi-spectrum isomer slates from `strict_cv_train_mask` (or full `in_train`).
    Every decoy is ALSO drawn strictly from the allowed training molecule pool so `train_vs_pool` bias is impossible!
    """
    tag = "full" if use_full_train else "strict_cv"
    cache_p = DATA_DIR / f"physbreak_slates_{tag}_{n_slates}x{k_cands}.npz"
    if cache_p.exists():
        z = np.load(cache_p, allow_pickle=True)
        return z["X"].astype(np.float32), z["V"].astype(bool), z["scaffolds"]

    t0 = time.time()
    rng = np.random.default_rng(seed)
    mols = pd.read_parquet(DATA_DIR / "mol_meta.parquet", columns=["smiles", "formula", "mass", "scaffold", "is_np", "in_train"])
    tmeta = np.load(DATA_DIR / "timnp_cv500_meta.npz")
    if use_full_train:
        allowed_mask = mols["in_train"].values.astype(bool)
    else:
        allowed_mask = tmeta["strict_cv_train_mask"].astype(bool)

    smeta = np.load(DATA_DIR / "spec_meta.npz")
    mol_idx = smeta["mol_idx"].astype(np.int32)
    prec_mz = smeta["prec_mz"].astype(np.float32)
    adduct_id = smeta["adduct_id"].astype(np.uint8)
    pol_arr = smeta["pol"].astype(np.int8)
    ce_ev = smeta["ce_ev"].astype(np.float32)
    ce_step = smeta["ce_is_stepped"].astype(np.uint8)
    ce_span = smeta["ce_span"].astype(np.float32)
    spec_is_tims = np.load(DATA_DIR / "spec_is_tims.npy")
    spec_ptr = np.load(DATA_DIR / "spec_ptr.npy", mmap_mode="r")
    peak_mz = np.load(DATA_DIR / "peak_mz.npy", mmap_mode="r")
    peak_int = np.load(DATA_DIR / "peak_int.npy", mmap_mode="r")

    # Index Bruker timsTOF spectra per allowed training molecule
    tims_rows = np.flatnonzero((spec_is_tims == 1) & allowed_mask[mol_idx])
    m_of_r = mol_idx[tims_rows]
    ord_m = np.argsort(m_of_r, kind="stable")
    tims_rows_s = tims_rows[ord_m]
    m_of_r_s = m_of_r[ord_m]
    u_mols, u_st, u_cnt = np.unique(m_of_r_s, return_index=True, return_counts=True)
    by_mol_tims = {int(m): tims_rows_s[st : st + cn] for m, st, cn in zip(u_mols, u_st, u_cnt)}

    # Build formula -> allowed_mids and mass-sorted allowed_mids for hard isomer decoy sampling
    allowed_mids = np.flatnonzero(allowed_mask).astype(np.int32)
    masses_all = mols["mass"].values.astype(np.float64)
    formulas_all = mols["formula"].values
    smiles_all = mols["smiles"].values
    scaf_all = mols["scaffold"].values
    is_np_all = mols["is_np"].values.astype(bool)

    by_formula = defaultdict(list)
    for m in allowed_mids:
        by_formula[formulas_all[m]].append(int(m))
    allowed_masses = masses_all[allowed_mids]  # already sorted because mol_meta is mass-sorted!

    # Prioritize allowed timsTOF molecules that have >=1 same-formula isomer or <6 ppm neighbor & NP/multi-spec!
    cand_queries = []
    weights = []
    for m in u_mols:
        im = int(m)
        ms = masses_all[im]
        if not (160.0 <= ms <= 750.0):
            continue
        same_f = len(by_formula[formulas_all[im]]) - 1
        tol_da = max(0.004, ms * 8e-6)
        lo = int(np.searchsorted(allowed_masses, ms - tol_da, side="left"))
        hi = int(np.searchsorted(allowed_masses, ms + tol_da, side="right"))
        n_near = (hi - lo) - 1
        if same_f < 1 and n_near < 2:
            continue
        n_sp = len(by_mol_tims[im])
        w = (3.5 if is_np_all[im] else 1.0) * (2.0 if same_f >= 2 else 1.0) * (1.6 if n_sp >= 3 else 1.0)
        cand_queries.append(im)
        weights.append(w)

    probs = np.array(weights, dtype=np.float64)
    probs /= probs.sum()
    n_pick = min(n_slates, len(cand_queries))
    chosen_q = rng.choice(np.array(cand_queries, dtype=np.int32), size=n_pick, replace=False, p=probs)

    # Assemble slates (target always placed at index 0;PhysBreakSetTransformer is 100% permutation-equivariant!)
    raw_slates = []
    scaffolds_chosen = []
    needed_smis = set()
    for im in chosen_q:
        im = int(im)
        fm = formulas_all[im]
        ms = masses_all[im]
        iso = [x for x in by_formula[fm] if x != im]
        if len(iso) > k_cands - 1:
            decoys = rng.choice(iso, size=k_cands - 1, replace=False).tolist()
        else:
            decoys = list(iso)
            rem = (k_cands - 1) - len(decoys)
            if rem > 0:
                for ppm_w in (8.0, 25.0, 80.0):
                    tol = max(0.005, ms * ppm_w * 1e-6)
                    lo = int(np.searchsorted(allowed_masses, ms - tol, side="left"))
                    hi = int(np.searchsorted(allowed_masses, ms + tol, side="right"))
                    pool_near = [int(allowed_mids[idx]) for idx in range(lo, hi) if int(allowed_mids[idx]) != im and int(allowed_mids[idx]) not in decoys]
                    if len(pool_near) >= rem:
                        decoys.extend(rng.choice(pool_near, size=rem, replace=False).tolist())
                        break
                if len(decoys) < k_cands - 1:
                    # Pad with nearest mass neighbors
                    pos_c = int(np.searchsorted(allowed_masses, ms))
                    st_i = max(0, pos_c - k_cands * 2)
                    en_i = min(len(allowed_mids), pos_c + k_cands * 2)
                    extra = [int(allowed_mids[idx]) for idx in range(st_i, en_i) if int(allowed_mids[idx]) != im and int(allowed_mids[idx]) not in decoys]
                    decoys.extend(extra[: (k_cands - 1 - len(decoys))])

        cids = [im] + decoys[: k_cands - 1]
        csmis = [str(smiles_all[c]) for c in cids]
        needed_smis.update(csmis)

        srows = by_mol_tims[im]
        if len(srows) > 12:
            srows = rng.choice(srows, size=12, replace=False)
        spectra = []
        for sr in srows:
            isr = int(sr)
            p0, p1 = int(spec_ptr[isr]), int(spec_ptr[isr + 1])
            mzs = np.array(peak_mz[p0:p1], dtype=np.float64)
            its = np.array(peak_int[p0:p1], dtype=np.float64)
            pol_v = int(pol_arr[isr])
            ad_str = ADDUCT_VOCAB_REV.get(int(adduct_id[isr]), "[M+H]+" if pol_v >= 0 else "[M-H]-")
            ce_v = float(ce_ev[isr])
            if ce_step[isr] > 0 and ce_span[isr] > 1.5:
                half = 0.5 * float(ce_span[isr])
                ce_repr = [max(5.0, ce_v - half), ce_v, ce_v + half]
            else:
                ce_repr = ce_v
            spectra.append(
                {
                    "mzs": mzs,
                    "intensities": its,
                    "precursor_mz": float(prec_mz[isr]),
                    "adduct": ad_str,
                    "ionization_mode": "positive" if pol_v >= 0 else "negative",
                    "collision_energy_ev": ce_repr,
                }
            )
        raw_slates.append((spectra, csmis))
        scaffolds_chosen.append(str(scaf_all[im]))

    print(f"[physbreak-train] Scoring {len(raw_slates):,} slates ({len(needed_smis):,} unique SMILES) across {n_workers} workers...", flush=True)
    t_p = time.time()
    slate_chunks = [raw_slates[st : st + 200] for st in range(0, len(raw_slates), 200)]
    X_parts, V_parts = [], []
    with mp.Pool(n_workers) as pool:
        for xp, vp in pool.map(_worker_score_slates_selfcache, slate_chunks):
            X_parts.append(xp)
            V_parts.append(vp)
    X = np.concatenate(X_parts, axis=0)
    V = np.concatenate(V_parts, axis=0)
    print(f"[physbreak-train] Scored {len(raw_slates):,} slates in {time.time()-t_p:.1f}s!", flush=True)
    scaf_arr = np.array(scaffolds_chosen, dtype=object)
    np.savez_compressed(cache_p, X=X, V=V, scaffolds=scaf_arr)
    print(f"[physbreak-train] Saved {X.shape} slates -> {cache_p} in {time.time()-t0:.1f}s", flush=True)
    return X, V, scaf_arr


def assign_scaffold_folds(scaffolds: np.ndarray, n_folds: int = 5) -> np.ndarray:
    scaf_to_idx = defaultdict(list)
    for i, s in enumerate(scaffolds):
        scaf_to_idx[str(s)].append(i)
    groups = sorted(scaf_to_idx.values(), key=len, reverse=True)
    folds = np.zeros(len(scaffolds), dtype=np.int32)
    fold_counts = [0] * n_folds
    for g in groups:
        f = int(np.argmin(fold_counts))
        for idx in g:
            folds[idx] = f
        fold_counts[f] += len(g)
    return folds


def train_5fold_ensemble(X: np.ndarray, V: np.ndarray, scaffolds: np.ndarray, device: str = "cuda"):
    import lightgbm as lgb
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    import physbreak_model as pm

    n_folds = 5
    folds = assign_scaffold_folds(scaffolds, n_folds=n_folds)
    N, K, F_dim = X.shape

    valid_flat = X[V]
    feat_mean = torch.from_numpy(valid_flat.mean(axis=0).astype(np.float32))
    feat_std = torch.from_numpy(np.maximum(valid_flat.std(axis=0), 1e-4).astype(np.float32))

    st_models = []
    lgb_compiled = []
    oof_st = np.zeros((N, K), dtype=np.float64)
    oof_lgb = np.zeros((N, K), dtype=np.float64)

    # Monotone constraints: enforce non-negative direction on core physical match features
    mono = [0] * F_dim
    for pos_col in (0, 1, 3, 7, 8, 9, 12, 14, 18, 19, 30, 31, 39, 42, 49, 52, 53, 54):
        mono[pos_col] = 1

    for f in range(n_folds):
        tr_idx = np.flatnonzero(folds != f)
        va_idx = np.flatnonzero(folds == f)

        # 1. Train PhysBreakSetTransformer on fold f
        torch.manual_seed(202600 + f)
        net = pm.PhysBreakSetTransformer(in_dim=F_dim, d_model=128, n_layers=3, n_heads=4, dropout=0.15).to(device)
        net.set_normalizer(feat_mean.to(device), feat_std.to(device))
        opt = torch.optim.AdamW(net.parameters(), lr=1.2e-3, weight_decay=2e-4)
        epochs = 22
        ds = TensorDataset(
            torch.from_numpy(X[tr_idx]),
            torch.from_numpy(V[tr_idx]),
        )
        dl = DataLoader(ds, batch_size=128, shuffle=True)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(dl))

        X_va_t = torch.from_numpy(X[va_idx]).to(device)
        V_va_t = torch.from_numpy(V[va_idx]).to(device)

        best_mrr = -1.0
        best_sd = None
        for ep in range(1, epochs + 1):
            net.train()
            for xb, vb in dl:
                xb = xb.to(device)
                vb = vb.to(device)
                # Random candidate permutation per batch to guarantee zero slot-0 shortcut!
                B_b = xb.shape[0]
                perm = torch.argsort(torch.rand((B_b, K), device=device), dim=1)
                inv_target = torch.argmax((perm == 0).long(), dim=1)
                xb_p = torch.gather(xb, 1, perm.unsqueeze(-1).expand(-1, -1, F_dim))
                vb_p = torch.gather(vb, 1, perm)

                opt.zero_grad(set_to_none=True)
                lg = net(xb_p, vb_p)
                loss = pm.listwise_hybrid_loss(lg, inv_target, vb_p)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
                sched.step()

            net.eval()
            with torch.inference_mode():
                va_lg = net(X_va_t, V_va_t).cpu().numpy()
                rks = 1 + np.sum(va_lg[:, 1:] >= va_lg[:, 0:1], axis=1)
                mrr_va = float(np.mean(1.0 / rks))
                if mrr_va > best_mrr:
                    best_mrr = mrr_va
                    best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

        net.load_state_dict(best_sd)
        net.eval()
        with torch.inference_mode():
            oof_st[va_idx] = net(X_va_t, V_va_t).cpu().numpy()
        st_models.append(best_sd)

        # 2. Train Monotone LightGBM LambdaRank on fold f
        X_tr_2d = X[tr_idx].reshape(-1, F_dim)
        y_tr_2d = np.zeros((len(tr_idx), K), dtype=np.float32)
        y_tr_2d[:, 0] = 1.0
        y_tr_2d = y_tr_2d.reshape(-1)
        g_tr = np.full(len(tr_idx), K, dtype=np.int32)

        X_va_2d = X[va_idx].reshape(-1, F_dim)
        y_va_2d = np.zeros((len(va_idx), K), dtype=np.float32)
        y_va_2d[:, 0] = 1.0
        y_va_2d = y_va_2d.reshape(-1)
        g_va = np.full(len(va_idx), K, dtype=np.int32)

        dtr = lgb.Dataset(X_tr_2d, label=y_tr_2d, group=g_tr)
        dva = lgb.Dataset(X_va_2d, label=y_va_2d, group=g_va, reference=dtr)
        params = {
            "objective": "lambdarank",
            "metric": "ndcg",
            "ndcg_eval_at": [1, 3, 5],
            "learning_rate": 0.045,
            "num_leaves": 31,
            "max_depth": 6,
            "min_child_samples": 50,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "reg_alpha": 1.0,
            "reg_lambda": 5.0,
            "monotone_constraints": mono,
            "verbosity": -1,
            "seed": 202610 + f,
            "n_jobs": 8,
        }
        bst = lgb.train(
            params,
            dtr,
            num_boost_round=320,
            valid_sets=[dva],
            callbacks=[lgb.early_stopping(35, verbose=False)],
        )
        comp_t = compile_lgb_booster_to_numpy(bst)
        pred_lgb = bst.predict(X_va_2d)
        pred_np = predict_compiled_trees(comp_t, X_va_2d)
        max_diff = float(np.max(np.abs(pred_lgb - pred_np)))
        assert max_diff < 1e-6, f"Compiled tree mismatch: {max_diff}"
        oof_lgb[va_idx] = pred_np.reshape(len(va_idx), K)
        lgb_compiled.append(comp_t)

        rks_l = 1 + np.sum(oof_lgb[va_idx, 1:] >= oof_lgb[va_idx, 0:1], axis=1)
        print(f"  [fold {f}] SetTransformer MRR={best_mrr:.5f} | LambdaRank MRR={float(np.mean(1.0/rks_l)):.5f} (trees={comp_t['left'].shape[0]}, diff={max_diff:.2e})", flush=True)

    return st_models, lgb_compiled, oof_st, oof_lgb


def predict_physbreak_bundle(st_states: list[dict], lgb_trees: list[dict], X_eval: np.ndarray, V_eval: np.ndarray, device: str = "cuda") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import torch
    import physbreak_model as pm

    N, K, F_dim = X_eval.shape
    xt = torch.from_numpy(X_eval).to(device)
    vt = torch.from_numpy(V_eval).to(device)
    sc_st = np.zeros((N, K), dtype=np.float64)
    for sd in st_states:
        net = pm.PhysBreakSetTransformer(in_dim=F_dim, d_model=128, n_layers=3, n_heads=4, dropout=0.0).to(device)
        net.load_state_dict(sd, strict=True)
        net.eval()
        with torch.inference_mode():
            sc_st += net(xt, vt).cpu().numpy() / len(st_states)

    x2d = X_eval.reshape(-1, F_dim)
    sc_lgb = np.zeros((N, K), dtype=np.float64)
    for td in lgb_trees:
        p = predict_compiled_trees(td, x2d).reshape(N, K)
        sc_lgb += p / len(lgb_trees)
    sc_lgb = np.where(V_eval, sc_lgb, -1e4)

    # Per-slate z-score blend (55% SetTransformer + 45% Monotone LambdaRank)
    sc_ens = np.full((N, K), np.nan, dtype=np.float32)
    for i in range(N):
        ok = V_eval[i]
        if ok.sum() < 2:
            continue
        z1 = (sc_st[i, ok] - sc_st[i, ok].mean()) / max(float(sc_st[i, ok].std()), 1e-6)
        z2 = (sc_lgb[i, ok] - sc_lgb[i, ok].mean()) / max(float(sc_lgb[i, ok].std()), 1e-6)
        sc_ens[i, ok] = (0.55 * z1 + 0.45 * z2).astype(np.float32)
    return sc_ens, np.where(V_eval, sc_st, np.nan).astype(np.float32), np.where(V_eval, sc_lgb, np.nan).astype(np.float32)


def main():
    t0 = time.time()
    OUT_MODEL_DIR.mkdir(parents=True, exist_ok=True)

    X_eval, V_eval = build_eval_timnp500_features(n_workers=6)
    t25 = np.load(EVAL_DIR / "cv_v7g_top25_cache.npz", allow_pickle=True)
    val_mids = t25["val_mids"].astype(np.int32)
    val_is_enp = t25["val_is_enp"].astype(bool)
    top25_cids = t25["top25_cids"].astype(np.int32)

    # Stage 1: Strict Zero-Leakage CV Training (`strict_cv_train_mask`, ZERO overlap with TimNP-CV-500 or ENP-206!)
    print("\n=== STAGE 1: ZERO-LEAKAGE STRICT-CV TRAINING ===", flush=True)
    X_cv, V_cv, scaf_cv = build_training_slates(n_slates=7500, k_cands=16, use_full_train=False, n_workers=6, seed=20261213)
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    st_cv, lgb_cv, _, _ = train_5fold_ensemble(X_cv, V_cv, scaf_cv, device=device)

    ens_cv, st_only_cv, lgb_only_cv = predict_physbreak_bundle(st_cv, lgb_cv, X_eval, V_eval, device=device)
    raw_phys = np.where(V_eval, X_eval[:, :, 0] * 0.62 + X_eval[:, :, 12] * 0.23 + X_eval[:, :, 14] * 0.15, np.nan).astype(np.float32)

    def _mrr(mat, mask=None):
        rrs, t1s = [], []
        for i in range(len(val_mids)):
            if mask is not None and not mask[i]:
                continue
            pos = np.flatnonzero(top25_cids[i] == val_mids[i])
            if len(pos) == 0:
                rrs.append(0.0); t1s.append(0.0)
            else:
                p = int(pos[0])
                cl = np.where(np.isfinite(mat[i]), mat[i], -1e9)
                ord_i = np.argsort(-cl, kind="stable")
                rk = int(np.flatnonzero(ord_i == p)[0]) + 1
                rrs.append(1.0 / rk); t1s.append(1.0 if rk == 1 else 0.0)
        return float(np.mean(rrs)), float(np.mean(t1s))

    for nm, mat in [("raw_phys64_heuristic", raw_phys), ("physbreak_st_cv", st_only_cv), ("physbreak_lgb_cv", lgb_only_cv), ("physbreak_ens_cv", ens_cv)]:
        ma, ta = _mrr(mat)
        me, te = _mrr(mat, mask=val_is_enp)
        print(f"  [{nm:<22}] ALL-500 MRR={ma:.5f} T1={ta:.4f} | ENP-206 MRR={me:.5f} T1={te:.4f}", flush=True)

    cv_out_p = EVAL_DIR / "physbreak_cv_oof_top25.npz"
    np.savez_compressed(
        cv_out_p,
        ours_physbreak_cv=ens_cv,
        ours_physbreak_st_cv=st_only_cv,
        ours_physbreak_lgb_cv=lgb_only_cv,
    )

    # Also merge directly into `all_models_oof_top25.npz` if it already exists!
    all_oof_p = EVAL_DIR / "all_models_oof_top25.npz"
    if all_oof_p.exists():
        ex = dict(np.load(all_oof_p, allow_pickle=True))
        ex["ours_physbreak_cv"] = ens_cv
        ex["ours_physbreak_st_cv"] = st_only_cv
        ex["ours_physbreak_lgb_cv"] = lgb_only_cv
        np.savez_compressed(all_oof_p, **ex)
        print(f"  Merged `ours_physbreak_cv` into {all_oof_p}", flush=True)

    # Stage 2: Full Refit on 14,000 `in_train` timsTOF slates for Kaggle deployment!
    print("\n=== STAGE 2: FULL `train.parquet` REFIT FOR KAGGLE DEPLOYMENT ===", flush=True)
    X_full, V_full, scaf_full = build_training_slates(n_slates=10000, k_cands=16, use_full_train=True, n_workers=6, seed=20261214)
    st_refit, lgb_refit, _, _ = train_5fold_ensemble(X_full, V_full, scaf_full, device=device)

    bundle_pt = OUT_MODEL_DIR / "physbreak_v1_bundle.pt"
    torch.save(
        {
            "arch": "PhysBreakIsomerNetV1",
            "in_dim": pf.N_PHYS_FEATS,
            "d_model": 128,
            "n_layers": 3,
            "n_heads": 4,
            "st_folds_refit": st_refit,
            "lgb_folds_refit": lgb_refit,
            "st_folds_cv": st_cv,
            "lgb_folds_cv": lgb_cv,
            "provenance": {
                "training_data": "Competition train.parquet ONLY (EXTLIB_NIST_CLEAN=True, zero external spectra, zero NIST)",
                "timnp_cv500_mrr25": round(_mrr(ens_cv)[0], 5),
                "enp206_mrr25": round(_mrr(ens_cv, mask=val_is_enp)[0], 5),
            },
        },
        bundle_pt,
    )

    # Copy full training & inference Python source + README + dataset-metadata.json (Rule #750330 CC0-1.0!)
    for src_fn in ("physbreak_features.py", "physbreak_model.py", "train_physbreak.py"):
        shutil.copy2(ROOT_DIR / "src" / src_fn, OUT_MODEL_DIR / src_fn)

    sha_manifest = {}
    for fp in sorted(OUT_MODEL_DIR.glob("*")):
        if fp.is_file() and fp.name not in ("sha256.json", "dataset-metadata.json"):
            sha_manifest[fp.name] = hashlib.sha256(fp.read_bytes()).hexdigest()
    (OUT_MODEL_DIR / "sha256.json").write_text(json.dumps(sha_manifest, indent=2), encoding="utf-8")

    readme_txt = f"""# CASMI 2026 PhysBreak-IsomerNet v1 (Zero-Leakage Physical Breakdown & Isomer Scorer)

- **License**: CC0-1.0
- **Training Data Provenance**: Trained **100% exclusively on official competition `train.parquet`** (`EXTLIB_NIST_CLEAN = True`; zero NIST spectra, zero external spectral libraries, zero test data).
- **Architecture**:
  1. `physbreak_features.py`: 64-feature exact submass-conservation bond-cleavage engine (1-bond, 2-bond retro-Diels-Alder/ring opening, 3-bond bridge x ring, exact complement substituent neutral losses, 30 functional-group-gated natural-product neutral losses, `20/40/60/stepped` eV collision-energy breakdown kinetic alignment, dual-polarity ionization plausibility, and Bruker `timsTOF` `-1.5 ppm` calibrated mass accuracy).
  2. `PhysBreakSetTransformer` (`physbreak_model.py`): 5-fold scaffold-disjoint Pairwise-Physics-Biased Candidate-Slate Set-Transformer.
  3. `PhysBreakLambdaRank` (`train_physbreak.py`): 5-fold scaffold-disjoint monotone LightGBM `lambdarank` compiled into exact zero-dependency NumPy tree arrays.
- **Zero-Leakage Validation (`strict_cv_train_mask`, zero InChIKey-14 or Murcko scaffold overlap)**:
  - `TimNP-CV-500` (`N=500` real Enveda `timsTOF` NPs) Top-25 rerank MRR@25: `{_mrr(ens_cv)[0]:.5f}`
  - `ENP-206` (`N=206` unseen `enveda-np-examples`) Top-25 rerank MRR@25: `{_mrr(ens_cv, mask=val_is_enp)[0]:.5f}`
- **Reproducibility**: Run `python train_physbreak.py`.
"""
    (OUT_MODEL_DIR / "README.md").write_text(readme_txt, encoding="utf-8")

    ds_meta = {
        "title": "CASMI26 PhysBreak IsomerNet V1",
        "id": "zjzdgrzh/casmi26-physbreak-isomer-v1",
        "licenses": [{"name": "CC0-1.0"}],
    }
    (OUT_MODEL_DIR / "dataset-metadata.json").write_text(json.dumps(ds_meta, indent=2), encoding="utf-8")
    print(f"\n[physbreak-done] Complete bundle written to {OUT_MODEL_DIR} in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    mp.freeze_support()
    main()
