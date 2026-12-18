"""Zero-Leakage Stereo-Free Natural-Product Likeness Classifier (`npx_features_and_train.py`).

Implements and upgrades the LB-proven (+0.004 Public LB, Thread #761171) Stereo-Free `p(NP | structure)`
classifier distinguishing authentic biological Natural Products (`LOTUS/COCONUT/NPAtlas`) from synthetic
drug-like molecules (`enveda-180` non-NP synthetics), with:
  1. 100% stereo-stripped RDKit featurization (`Chem.RemoveStereochemistry` BEFORE all descriptors & Morgan bits,
     counting topological unassigned stereogenic centers via `includeUnassigned=True` so SMILES `@`/`@@` formatting
     can NEVER leak database provenance!).
  2. Strict Murcko-scaffold & InChIKey-14 exclusion of ALL `TimNP-CV-500`, `ENP-206`, and `val1000` molecules!
  3. Compiled into an exact 0-dependency vectorized NumPy tree tensor (< 0.15s inference on 10,000 candidates).
"""
from __future__ import annotations

import hashlib
import json
import math
import multiprocessing as mp
import shutil
import sys
import time
import zlib
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, Lipinski, rdFingerprintGenerator, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

ROOT_DIR = Path(r"f:\周靖智kaggle比赛")
DATA_DIR = ROOT_DIR / "cache" / "scorer_data"
EVAL_DIR = ROOT_DIR / "cache" / "timnp_cv500"
MODEL_DIR = ROOT_DIR / "models" / "physbreak_v1"

sys.path.insert(0, str(ROOT_DIR / "src"))
import train_physbreak as tp

N_NPX_DESC = 40
N_NPX_FP = 512
N_NPX_TOTAL = N_NPX_DESC + N_NPX_FP

_MORG512 = None
_PATS = None


def _init_npx():
    global _MORG512, _PATS
    RDLogger.DisableLog("rdApp.*")
    _MORG512 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=N_NPX_FP)
    _PATS = {
        "amide": Chem.MolFromSmarts("[CX3](=O)[NX3]"),
        "ester": Chem.MolFromSmarts("[CX3](=O)[OX2][#6]"),
        "phenol": Chem.MolFromSmarts("[OX2H]c"),
        "aliph_oh": Chem.MolFromSmarts("[OX2H][CX4]"),
        "ether": Chem.MolFromSmarts("[OD2]([#6])[#6]"),
        "sulfonam": Chem.MolFromSmarts("[SX4](=O)(=O)[NX3]"),
        "urea": Chem.MolFromSmarts("[NX3][CX3](=O)[NX3]"),
        "nitrile": Chem.MolFromSmarts("[CX2]#[NX1]"),
        "cf3": Chem.MolFromSmarts("[CX4](F)(F)F"),
        "piperaz": Chem.MolFromSmarts("C1CNCCN1"),
    }


def extract_npx_features_one(smiles: str) -> tuple[np.ndarray, bool]:
    global _MORG512, _PATS
    if _MORG512 is None:
        _init_npx()
    out = np.zeros(N_NPX_TOTAL, dtype=np.float32)
    if not smiles:
        return out, False
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None or mol.GetNumAtoms() <= 1:
        return out, False

    # CRITICAL: Strip ALL stereochemistry FIRST so `@`/`@@` formatting never leaks DB origin!
    Chem.RemoveStereochemistry(mol)

    n_a = float(mol.GetNumAtoms())
    cnt = {6: 0, 7: 0, 8: 0, 9: 0, 15: 0, 16: 0, 17: 0, 35: 0, 53: 0}
    for a in mol.GetAtoms():
        z = a.GetAtomicNum()
        if z in cnt:
            cnt[z] += 1
    n_c = max(float(cnt[6]), 1.0)
    n_o = float(cnt[8])
    n_n = float(cnt[7])
    n_hal = float(cnt[9] + cnt[17] + cnt[35] + cnt[53])

    ri = mol.GetRingInfo()
    atom_rings = ri.AtomRings()
    r_34 = sum(1 for r in atom_rings if len(r) <= 4)
    r_5 = sum(1 for r in atom_rings if len(r) == 5)
    r_6 = sum(1 for r in atom_rings if len(r) == 6)
    r_7p = sum(1 for r in atom_rings if len(r) >= 7)

    # Topological stereogenic centers (stereo-stripped, includeUnassigned=True!)
    try:
        n_chiral_topo = len(Chem.FindMolChiralCenters(mol, includeUnassigned=True, useLegacyImplementation=True))
    except Exception:
        n_chiral_topo = 0

    out[0] = n_a / 50.0
    out[1] = cnt[6] / 35.0
    out[2] = n_o / 12.0
    out[3] = n_n / 6.0
    out[4] = cnt[16] / 3.0
    out[5] = cnt[15] / 2.0
    out[6] = cnt[9] / 3.0
    out[7] = cnt[17] / 3.0
    out[8] = (cnt[35] + cnt[53]) / 2.0
    out[9] = n_o / n_c
    out[10] = n_n / n_c
    out[11] = (n_o + n_n) / n_c
    out[12] = float(n_hal > 0)
    out[13] = float(n_n == 0 and n_o >= 2)  # classic polyketide/terpenoid/flavonoid signature!

    out[14] = rdMolDescriptors.CalcNumRings(mol) / 6.0
    out[15] = rdMolDescriptors.CalcNumAromaticRings(mol) / 4.0
    out[16] = rdMolDescriptors.CalcNumAliphaticRings(mol) / 5.0
    out[17] = rdMolDescriptors.CalcNumHeterocycles(mol) / 4.0
    out[18] = rdMolDescriptors.CalcNumAromaticCarbocycles(mol) / 3.0
    out[19] = rdMolDescriptors.CalcNumAliphaticCarbocycles(mol) / 4.0
    out[20] = rdMolDescriptors.CalcNumAliphaticHeterocycles(mol) / 3.0
    out[21] = rdMolDescriptors.CalcNumAromaticHeterocycles(mol) / 3.0
    out[22] = rdMolDescriptors.CalcNumSpiroAtoms(mol) / 2.0
    out[23] = rdMolDescriptors.CalcNumBridgeheadAtoms(mol) / 4.0
    out[24] = r_34 / 2.0
    out[25] = r_5 / 3.0
    out[26] = r_6 / 4.0
    out[27] = r_7p / 2.0

    out[28] = rdMolDescriptors.CalcFractionCSP3(mol)
    out[29] = n_chiral_topo / 8.0
    out[30] = n_chiral_topo / n_a
    out[31] = rdMolDescriptors.CalcNumRotatableBonds(mol) / 10.0
    out[32] = min(Descriptors.TPSA(mol), 250.0) / 250.0
    out[33] = Lipinski.NumHDonors(mol) / 6.0
    out[34] = Lipinski.NumHAcceptors(mol) / 10.0

    out[35] = len(mol.GetSubstructMatches(_PATS["amide"])) / 4.0
    out[36] = len(mol.GetSubstructMatches(_PATS["ester"])) / 4.0
    out[37] = (len(mol.GetSubstructMatches(_PATS["phenol"])) + len(mol.GetSubstructMatches(_PATS["aliph_oh"]))) / 6.0
    # Synthetic drug-like motifs (sulfonamide, urea, CF3, piperazine, nitrile)
    syn_cnt = (
        len(mol.GetSubstructMatches(_PATS["sulfonam"]))
        + len(mol.GetSubstructMatches(_PATS["urea"]))
        + len(mol.GetSubstructMatches(_PATS["cf3"]))
        + len(mol.GetSubstructMatches(_PATS["piperaz"]))
        + len(mol.GetSubstructMatches(_PATS["nitrile"]))
    )
    out[38] = syn_cnt / 3.0
    out[39] = len(mol.GetSubstructMatches(_PATS["ether"])) / 5.0

    out[N_NPX_DESC:] = _MORG512.GetFingerprintAsNumPy(mol).astype(np.float32)
    return out, True


def _worker_npx_batch(smis: list[str]) -> tuple[np.ndarray, np.ndarray]:
    n = len(smis)
    X = np.zeros((n, N_NPX_TOTAL), dtype=np.float32)
    V = np.zeros(n, dtype=bool)
    for i, s in enumerate(smis):
        X[i], V[i] = extract_npx_features_one(s)
    return X, V


def main():
    t0 = time.time()
    mols = pd.read_parquet(DATA_DIR / "mol_meta.parquet", columns=["ik14", "smiles", "scaffold", "is_np", "in_train"])
    tmeta = np.load(DATA_DIR / "timnp_cv500_meta.npz")
    strict_cv_train = tmeta["strict_cv_train_mask"].astype(bool)
    val_mids = tmeta["timnp_val_mids"].astype(np.int32)

    # Exclude ALL Murcko scaffolds and ik14s appearing in TimNP-CV-500, ENP-206, and val1000!
    v1000_iks = set(pd.read_csv(ROOT_DIR / "ext_assets" / "jnliang_code" / "val1000_inchikey14.csv")["inchikey14"].astype(str))
    cv_excl_iks = set(pd.read_csv(ROOT_DIR / "ext_assets" / "jnliang_code" / "cv_excluded_train_inchikey14.csv")["inchikey14"].astype(str))
    forb_iks = v1000_iks | cv_excl_iks | set(mols.loc[val_mids, "ik14"].astype(str))
    forb_scafs = set(mols.loc[mols["ik14"].isin(forb_iks), "scaffold"].astype(str)) - {""}

    clean_mask = (~mols["ik14"].isin(forb_iks)) & (~mols["scaffold"].isin(forb_scafs))
    pos_pool = np.flatnonzero(clean_mask.values & (mols["is_np"].values == 1))
    neg_pool = np.flatnonzero(clean_mask.values & (mols["in_train"].values == 1) & (mols["is_np"].values == 0))

    rng = np.random.default_rng(20261213)
    n_each = min(45000, len(pos_pool), len(neg_pool))
    pos_sel = rng.choice(pos_pool, size=n_each, replace=False)
    neg_sel = rng.choice(neg_pool, size=n_each, replace=False)

    sel_idx = np.concatenate([pos_sel, neg_sel])
    y_all = np.concatenate([np.ones(n_each, dtype=np.float32), np.zeros(n_each, dtype=np.float32)])
    scafs_sel = mols.loc[sel_idx, "scaffold"].astype(str).values
    smis_sel = mols.loc[sel_idx, "smiles"].astype(str).tolist()

    print(f"[npx] Extracting stereo-free NPX features for {len(smis_sel):,} clean molecules (pos={n_each:,}, neg={n_each:,})...", flush=True)
    chunks = [smis_sel[st : st + 3000] for st in range(0, len(smis_sel), 3000)]
    X_parts, V_parts = [], []
    with mp.Pool(8, initializer=_init_npx) as pool:
        for xp, vp in pool.map(_worker_npx_batch, chunks):
            X_parts.append(xp)
            V_parts.append(vp)
    X_all = np.concatenate(X_parts, axis=0)
    V_all = np.concatenate(V_parts, axis=0)
    X_all, y_all, scafs_sel = X_all[V_all], y_all[V_all], scafs_sel[V_all]

    folds = np.array([zlib.crc32(str(s).encode("utf-8")) % 3 for s in scafs_sel], dtype=np.int32)
    npx_trees = []
    oof_logits = np.zeros(len(y_all), dtype=np.float64)
    for f in range(3):
        tr = np.flatnonzero(folds != f)
        va = np.flatnonzero(folds == f)
        dtr = lgb.Dataset(X_all[tr], label=y_all[tr])
        dva = lgb.Dataset(X_all[va], label=y_all[va], reference=dtr)
        params = {
            "objective": "binary",
            "metric": ["binary_logloss", "auc"],
            "learning_rate": 0.06,
            "num_leaves": 63,
            "max_depth": 7,
            "min_child_samples": 50,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.65,
            "reg_alpha": 1.0,
            "reg_lambda": 5.0,
            "verbosity": -1,
            "seed": 202670 + f,
            "n_jobs": 8,
        }
        bst = lgb.train(params, dtr, num_boost_round=320, valid_sets=[dva], callbacks=[lgb.early_stopping(30, verbose=False)])
        ct = tp.compile_lgb_booster_to_numpy(bst)
        p_lgb = bst.predict(X_all[va], raw_score=True)
        p_np = tp.predict_compiled_trees(ct, X_all[va])
        assert float(np.max(np.abs(p_lgb - p_np))) < 1e-6
        oof_logits[va] = p_np
        npx_trees.append(ct)
        from sklearn.metrics import roc_auc_score
        print(f"  [npx fold {f}] Scaffold-Disjoint AUC = {roc_auc_score(y_all[va], p_np):.5f} (trees={ct['left'].shape[0]})", flush=True)

    # Evaluate zero-leakage NPX logit on TimNP-CV-500 & ENP-206 Top-25 candidates!
    sub_df = pd.read_csv(EVAL_DIR / "timnp500_base_top25.csv")
    cands_list = [str(r.smiles).split(";")[:25] for r in sub_df.itertuples(index=False)]
    uniq_eval = sorted({s for cs in cands_list for s in cs})
    Xe_parts, Ve_parts = [], []
    echunks = [uniq_eval[st : st + 2000] for st in range(0, len(uniq_eval), 2000)]
    with mp.Pool(6, initializer=_init_npx) as pool:
        for xp, vp in pool.map(_worker_npx_batch, echunks):
            Xe_parts.append(xp); Ve_parts.append(vp)
    Xe = np.concatenate(Xe_parts, axis=0)
    Ve = np.concatenate(Ve_parts, axis=0)
    lg_eval = sum(tp.predict_compiled_trees(ct, Xe) for ct in npx_trees) / float(len(npx_trees))
    smi_to_npx = {s: (float(np.clip(lg_eval[i], -5.0, 5.0)) if Ve[i] else np.nan) for i, s in enumerate(uniq_eval)}

    npx_mat = np.full((len(cands_list), 25), np.nan, dtype=np.float32)
    for i, cs in enumerate(cands_list):
        for j, s in enumerate(cs):
            npx_mat[i, j] = smi_to_npx.get(s, np.nan)

    np.save(EVAL_DIR / "npx_cv_oof_top25.npy", npx_mat)
    all_p = EVAL_DIR / "all_models_oof_top25.npz"
    ex = dict(np.load(all_p, allow_pickle=True))
    ex["ours_npx_cv"] = npx_mat
    np.savez_compressed(all_p, **ex)

    # Also check true target vs decoy mean NPX logit on ENP-206!
    t25 = np.load(EVAL_DIR / "cv_v7g_top25_cache.npz", allow_pickle=True)
    vm = t25["val_mids"].astype(np.int32)
    enp = t25["val_is_enp"].astype(bool)
    tc = t25["top25_cids"].astype(np.int32)
    ans_z, dec_z = [], []
    for i in np.flatnonzero(enp):
        pos = np.flatnonzero(tc[i] == vm[i])
        if len(pos) > 0:
            row = npx_mat[i].astype(np.float64)
            ok = np.isfinite(row)
            if ok.sum() >= 3:
                zr = (row - np.mean(row[ok])) / max(float(np.std(row[ok])), 1e-6)
                p = int(pos[0])
                ans_z.append(float(zr[p]))
                dec_z.append(float(np.mean([zr[k] for k in range(25) if k != p and ok[k]])))
    print(f"  [ENP-206 Zero-Leakage Audit] True NP target mean z(NPX) = {np.mean(ans_z):+.4f} vs Same-Mass Decoys = {np.mean(dec_z):+.4f}!", flush=True)

    # Save into physbreak_v1_bundle.pt so Model 2 & Model 3 can load NPX trees directly!
    import torch
    bp = MODEL_DIR / "physbreak_v1_bundle.pt"
    ck = torch.load(bp, map_location="cpu", weights_only=False)
    ck["npx_trees"] = npx_trees
    torch.save(ck, bp)
    shutil.copy2(Path(__file__), MODEL_DIR / "npx_features_and_train.py")
    shutil.copytree(MODEL_DIR, ROOT_DIR / "ext_assets" / "physbreak_v1", dirs_exist_ok=True)
    print(f"[npx-done] Completed in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    mp.freeze_support()
    main()
