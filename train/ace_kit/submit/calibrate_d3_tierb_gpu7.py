#!/usr/bin/env python3
"""GPU-7 Calibration of 3-Family Strictly-Gated D3 Tier-B Class-3 Promotion (Rank 1 vs Rank 2).

Evaluates MSNovelist v2 + v3s1 (B=32+32 union) + live 5f GLACIER-PosNeg + 5f FIORA v2 + 5f Ace-MSAlign+ Super:
  1. Unmasked In-DB False Positive Rate on ALL 241 MS2 val_enveda_np queries (must be 0/241 false R1 promotions!).
  2. Masked-DB Class-3 MRR@25 lift on val_enveda_np (241) for Tier-A only vs Tier-B Rank-1 vs Tier-B Rank-2!
"""

from __future__ import annotations

import gc
import json
import math
import os
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import torch

ROOT = Path("/workspace/casmi26")
SUBMIT = ROOT / "submit"
V7_DIR = ROOT / "models_pkg_v7"
BENCH_DIR = ROOT / "data" / "cv_benchmark"
DATA_CACHE_F0 = ROOT / "checkpoints" / "glacier_posneg" / "fold0" / "data_cache_fold0.pkl"

sys.path.insert(0, str(SUBMIT))
sys.path.insert(0, str(V7_DIR))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "models"))

import ace_infer as ai
import ace_msalign_ext as amx
import ace_v6_ext as av6
import ace_v7_ext as av7
from bench_pretrained_msalign import AlignmentModel, DreaMSEmbeddingModel, binned_spectrum, normalize_adduct, parse_ce, preprocess_dreams_spec
from eval_msnovelist_10226_benchmark import MSBUDDY_JSON, formula_exact_mass, load_aligned_logits
from eval_msnovelist_10226_v2_benchmark import DRM_ENP_NPZ, S2F_ENP_NPZ, UMS_ENP_NPZ, fit_leakfree_fp_blend_weights
from fp_10226_spec import load_fp_bits, unpack_fp_10226


def z1d(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    ok = np.isfinite(v)
    if ok.sum() < 2:
        return np.zeros_like(v)
    sd = float(v[ok].std())
    return np.where(ok, (v - float(v[ok].mean())) / sd, 0.0) if sd > 1e-8 else np.zeros_like(v)


def run_v2_v3s1_beam_union(
    mids: list[str],
    p_ens3: dict[str, np.ndarray],
    obs_mass: dict[str, float],
    db_forms: dict[str, list[str]],
    ex_iks: dict[str, set[str]],
    device: torch.device,
    beam_each: int = 32,
) -> dict[str, list[dict[str, Any]]]:
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    import re
    _ELEM14 = ["C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I", "Si", "B", "Se"]
    _EIDX = {e: i for i, e in enumerate(_ELEM14)}
    def formula_to_counts14(fs: str) -> np.ndarray:
        c = np.zeros(14, dtype=np.float32)
        for sym, cnt in re.findall(r"([A-Z][a-z]?)(\d*)", str(fs or "")):
            v = float(int(cnt) if cnt else 1)
            if sym in _EIDX: c[_EIDX[sym]] += v
            else: c[13] += v
        return c

    msb = json.load(open(MSBUDDY_JSON))
    msb_preds = msb.get("top10_preds_10_10_efix", {})

    jobs = []
    for mid in mids:
        pr = msb_preds.get(mid, [])
        if pr:
            f_str = pr[0]["formula"]
            em = float(formula_exact_mass(f_str))
        elif db_forms.get(mid):
            f_str = db_forms[mid][0]
            em = float(obs_mass[mid])
        else:
            continue
        c14 = formula_to_counts14(f_str)
        dbe = float(c14[0] - 0.5 * (c14[1] + c14[6] + c14[7] + c14[8] + c14[9]) + 0.5 * c14[2] + 1.0)
        jobs.append({"mid": mid, "p3": p_ens3[mid], "counts14": c14.astype(np.float32), "exact_mass": em, "dbe": dbe, "formula": f_str})

    novel_by_mid: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for ck_name in ("msnovelist_10226_v2_fp16.pt", "msnovelist_10226_v3_s1_ema_fp16.pt"):
        ck = torch.load(str(V7_DIR / ck_name), map_location="cpu", weights_only=True)
        cfg = ck["config"]
        mdl = av7.MSNovelist10226(
            vocab_size=int(cfg["vocab_size"]), max_seq_len=int(cfg["max_seq_len"]),
            d_model=int(cfg["d_model"]), n_heads=int(cfg["n_heads"]),
            n_enc_layers=int(cfg["n_enc_layers"]), n_dec_layers=int(cfg["n_dec_layers"]),
            d_ff=int(cfg["d_ff"]), dropout=0.0, n_elements=int(cfg["n_elements"]),
        )
        mdl.load_state_dict(ck["state_dict"], strict=True)
        mdl = mdl.to(device).eval()
        vocab = list(ck["vocab"])
        pad_id, bos_id, eos_id = int(ck["pad_id"]), int(ck["bos_id"]), int(ck["eos_id"])

        with torch.inference_mode():
            for i0 in range(0, len(jobs), 32):
                chunk = jobs[i0 : i0 + 32]
                fp_t = torch.from_numpy(np.stack([j["p3"] for j in chunk], axis=0)).to(device)
                ec_t = torch.from_numpy(np.stack([j["counts14"] for j in chunk], axis=0)).to(device)
                em_t = torch.tensor([j["exact_mass"] for j in chunk], dtype=torch.float32, device=device)
                db_t = torch.tensor([j["dbe"] for j in chunk], dtype=torch.float32, device=device)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    seqs, scores = mdl.beam_search(fp_t, ec_t, em_t, db_t, bos_id=bos_id, eos_id=eos_id, pad_id=pad_id, beam_size=beam_each)
                seqs_np = seqs.cpu().numpy()
                scores_np = scores.cpu().numpy()
                for bi, j in enumerate(chunk):
                    mid = j["mid"]; tgt_f = j["formula"]; exs = ex_iks.get(mid, set())
                    for ki in range(seqs_np.shape[1]):
                        toks = []
                        for tid in seqs_np[bi, ki, 1:]:
                            t = int(tid)
                            if t == eos_id or t == pad_id:
                                break
                            if 0 <= t < len(vocab):
                                toks.append(vocab[t])
                        raw_smi = "".join(toks)
                        if not raw_smi:
                            continue
                        m_rd = Chem.MolFromSmiles(raw_smi)
                        if m_rd is None:
                            continue
                        Chem.RemoveStereochemistry(m_rd)
                        can_smi = Chem.MolToSmiles(m_rd, isomericSmiles=False, canonical=True)
                        ik = Chem.MolToInchiKey(m_rd)[:14]
                        form = rdMolDescriptors.CalcMolFormula(m_rd)
                        if not can_smi or not ik or ik in exs:
                            continue
                        sc = float(scores_np[bi, ki])
                        is_ef = bool(form == tgt_f)
                        prev = novel_by_mid[mid].get(ik)
                        if prev is None:
                            novel_by_mid[mid][ik] = {
                                "smiles": can_smi, "canon_ik14": ik, "formula": form or "",
                                "target_formula": tgt_f, "exact_formula": is_ef, "dec_logp": sc, "cnt": 1,
                            }
                        else:
                            prev["cnt"] += 1
                            prev["dec_logp"] = max(prev["dec_logp"], sc) + 0.35
                            prev["exact_formula"] = prev["exact_formula"] or is_ef
        del mdl, ck
        torch.cuda.empty_cache()

    out = {}
    for mid, d in novel_by_mid.items():
        out[mid] = sorted(d.values(), key=lambda r: (1 if r["exact_formula"] else 0, r["dec_logp"]), reverse=True)[:12]
    return out


def score_msalign_super_offline(
    test_df: pd.DataFrame,
    cands_by_mid: dict[str, list[str]],
    device: torch.device,
) -> dict[str, dict[str, float]]:
    """Run offline 5f Ace-MSAlign+ v4/v3 + Pretrained MSAlign+ from Model v7 on cands_by_mid."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    from transformers import AutoModel, AutoTokenizer

    mids = [m for m, L in cands_by_mid.items() if len(L) >= 2]
    if not mids:
        return {}
    ms_dir = V7_DIR / "ace_msalign"
    uniq_smis = sorted({s for m in mids for s in cands_by_mid[m]})
    smi_to_u = {s: i for i, s in enumerate(uniq_smis)}

    # 1. MolDeBERTa + ChemBERTa + Morgan4096 + RDKit2D + FP10226
    tok_m = AutoTokenizer.from_pretrained(str(ms_dir / "moldeberta"), local_files_only=True)
    mdl_m = AutoModel.from_pretrained(str(ms_dir / "moldeberta"), local_files_only=True, use_safetensors=True).to(device).eval()
    mdb_parts = []
    with torch.inference_mode():
        for i in range(0, len(uniq_smis), 128):
            b = {k: v.to(device) for k, v in tok_m(uniq_smis[i:i+128], padding=True, truncation=True, max_length=128, return_tensors="pt").items()}
            mdb_parts.append(mdl_m(**b).last_hidden_state[:, 0].float().cpu().numpy())
    cand_mdb = np.concatenate(mdb_parts, axis=0).astype(np.float32)
    del mdl_m; torch.cuda.empty_cache()

    tok_c = AutoTokenizer.from_pretrained(str(ms_dir / "chemberta"), local_files_only=True)
    mdl_c = AutoModel.from_pretrained(str(ms_dir / "chemberta"), local_files_only=True, use_safetensors=True).to(device).eval()
    chb_parts = []
    with torch.inference_mode():
        for i in range(0, len(uniq_smis), 256):
            b = {k: v.to(device) for k, v in tok_c(uniq_smis[i:i+256], padding=True, truncation=True, max_length=256, return_tensors="pt").items()}
            chb_parts.append(mdl_c(**b).last_hidden_state[:, 0].float().cpu().numpy())
    cand_chb = np.concatenate(chb_parts, axis=0).astype(np.float32)
    del mdl_c; torch.cuda.empty_cache()

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    cand_m4096 = np.zeros((len(uniq_smis), 4096), dtype=np.float32)
    for i, s in enumerate(uniq_smis):
        m = Chem.MolFromSmiles(s)
        if m is not None:
            DataStructs.ConvertToNumpyArray(gen.GetFingerprint(m), cand_m4096[i])

    fp_cache, _ = av6._ensure_fp10226_cache(cands_by_mid=cands_by_mid, valid_mids=mids, fp10226_cache=None, model_dir=V7_DIR)
    cand_fp_pk = np.zeros((len(uniq_smis), 1279), dtype=np.uint8)
    for i, s in enumerate(uniq_smis):
        u = fp_cache["smi_to_u"].get(s)
        if u is not None:
            cand_fp_pk[i] = fp_cache["fp_packed"][u]

    # 2. Collect spectra
    sub_df = test_df[test_df["molecule_id"].astype(str).isin(set(mids))]
    spec_rows = []
    mol_slices = []
    by_mid_rows = defaultdict(list)
    for r in sub_df.itertuples(index=False):
        by_mid_rows[str(r.molecule_id)].append(r)

    modes = {}
    for mid in mids:
        sl = []
        pols = set(); ads = []
        for r in by_mid_rows[mid]:
            mzs = np.asarray(r.ms2_mzs, dtype=np.float32)
            its = np.asarray(r.ms2_normalized_intensities, dtype=np.float32)
            pmz = float(r.precursor_mz)
            ad_s = str(r.adduct)
            im_s = str(getattr(r, "ionization_mode", "") or "").lower()
            pol = 0 if ("neg" in im_s or ad_s.endswith("-")) else 1
            pols.add(pol); ads.append(ad_s)
            ce_v = parse_ce(getattr(r, "collision_energy_ev", None))
            sl.append(len(spec_rows))
            spec_rows.append({"mzs": mzs, "ints": its, "prec_mz": pmz, "adduct_s": ad_s, "adduct_id": amx.adduct_to_id(ad_s), "pol": pol, "ce": ce_v})
        mol_slices.append(sl)
        if 1 in pols and 0 in pols: modes[mid] = "dual_mode"
        elif 1 in pols: modes[mid] = "na_k" if (ads and all(("+NA" in a.upper() or "+K" in a.upper()) for a in ads)) else "pos_only"
        else: modes[mid] = "neg_only"

    # 3. DreaMS_embedding FP16
    ck_dr = torch.load(str(ms_dir / "dreams_embedding_fp16.pt"), map_location="cpu", weights_only=True)
    dr_mdl = DreaMSEmbeddingModel().to(device).eval()
    dr_mdl.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in ck_dr["state_dict"].items()}, strict=True)
    spec_t = np.stack([preprocess_dreams_spec(s["mzs"], s["ints"], s["prec_mz"], max_peaks=100) for s in spec_rows], axis=0)
    dr_parts = []
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
        for i in range(0, len(spec_t), 128):
            _, hd = dr_mdl(torch.from_numpy(spec_t[i:i+128]).to(device))
            dr_parts.append(hd.float().cpu().numpy())
    spec_dreams = np.concatenate(dr_parts, axis=0).astype(np.float32)
    del dr_mdl; torch.cuda.empty_cache()

    # 4. Pretrained MSAlign+ (4 models)
    spec_bins = np.stack([binned_spectrum(s["mzs"], s["ints"]) for s in spec_rows], axis=0)
    ck_pre = torch.load(str(ms_dir / "pretrained_msalign_fp16.pt"), map_location="cpu", weights_only=True)
    pre_scores = {nm: [] for nm in ("dreams_moldeberta", "dreams_fingerprint", "bins_moldeberta", "bins_fingerprint")}
    mol_cidxs = [np.array([smi_to_u[s] for s in cands_by_mid[m]], dtype=np.int64) for m in mids]
    for nm, smat, mmat in [
        ("dreams_moldeberta", spec_dreams, cand_mdb),
        ("dreams_fingerprint", spec_dreams, cand_m4096),
        ("bins_moldeberta", spec_bins, cand_mdb),
        ("bins_fingerprint", spec_bins, cand_m4096),
    ]:
        ent = ck_pre["models"][nm]
        dims = ent["input_dimensions"]
        mdl = AlignmentModel(ent["config"], dims).to(device).eval()
        mdl.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in ent["state_dict"].items()}, strict=True)
        vocab = dims.get("adduct_vocabulary") or []
        ad_lut = {v: i for i, v in enumerate(vocab)}
        unk = int(dims.get("unknown_adduct_index", len(vocab)))
        ad_ids = np.array([ad_lut.get(normalize_adduct(s["adduct_s"]), unk) for s in spec_rows], dtype=np.int64)
        ces = np.array([s["ce"] for s in spec_rows], dtype=np.float32)
        with torch.inference_mode():
            mz_l = [torch.nn.functional.normalize(mdl.encode_molecule(torch.from_numpy(mmat[i:i+512]).to(device)), dim=-1).cpu() for i in range(0, len(mmat), 512)]
            mol_z = torch.cat(mz_l, 0).numpy()
            sz_l = []
            for i in range(0, len(smat), 256):
                meta = {"adduct": torch.from_numpy(ad_ids[i:i+256]).to(device), "collision_energy": torch.from_numpy(ces[i:i+256]).to(device)}
                sz_l.append(torch.nn.functional.normalize(mdl.encode_spectrum(torch.from_numpy(smat[i:i+256]).to(device), meta), dim=-1).cpu())
            spec_z = torch.cat(sz_l, 0).numpy()
            temp = float(mdl.temperature.detach().cpu())
        for mi, sl in enumerate(mol_slices):
            cidx = mol_cidxs[mi]
            pre_scores[nm].append(((spec_z[sl] @ mol_z[cidx].T) / temp).mean(axis=0).astype(np.float32))
        del mdl; torch.cuda.empty_cache()

    # 5. 5-fold Ace-MSAlign+ (v4_allpol_hyb + v3_bins_lm) using exact per-fold q_dreams & q_s2f
    valid_mids, arrays, mol_spec_lists = ai._pack_test_df_for_spec2fp(test_df, mids, apply_timstof_pos_efix=True, mask_domain_shortcuts=True)
    vm_to_i = {m: i for i, m in enumerate(valid_mids)}
    spec_mz64 = np.zeros((len(spec_rows), 128), dtype=np.float32)
    spec_it64 = np.zeros((len(spec_rows), 128), dtype=np.float32)
    for i, s in enumerate(spec_rows):
        ok = np.isfinite(s["mzs"]) & np.isfinite(s["ints"]) & (s["mzs"] > 0) & (s["mzs"] <= s["prec_mz"] + 2.0) & (s["ints"] > 0)
        mz, it = s["mzs"][ok], s["ints"][ok]
        if len(mz) > 0:
            it = it / max(float(it.max()), 1e-12)
            if len(mz) > 128:
                sel = np.argpartition(-it, 128)[:128]; mz, it = mz[sel], it[sel]
            o = np.argsort(mz); mz, it = mz[o], it[o]
            n = min(len(mz), 128); spec_mz64[i, :n] = mz[:n]; spec_it64[i, :n] = it[:n]
    spec_ad = np.array([s["adduct_id"] for s in spec_rows], dtype=np.int64)
    spec_pol = np.array([s["pol"] for s in spec_rows], dtype=np.int8)
    spec_ce = np.array([s["ce"] if math.isfinite(s["ce"]) else -1.0 for s in spec_rows], dtype=np.float32)
    spec_cem = np.zeros(len(spec_rows), dtype=np.int64)
    spec_pmz = np.array([s["prec_mz"] for s in spec_rows], dtype=np.float32)

    v4_acc = [np.zeros(len(cands_by_mid[m]), dtype=np.float64) for m in mids]
    v3_acc = [np.zeros(len(cands_by_mid[m]), dtype=np.float64) for m in mids]
    cand_rd2d = None

    for k in range(5):
        views, info = amx.load_fold_bundle(ms_dir / f"ace_msalign_v4v3_fold{k}_fp16.pt", device=device)
        if cand_rd2d is None:
            cand_rd2d = amx.compute_rdkit2d_smiles(uniq_smis, info["rd2d_mean"], info["rd2d_std"])
        # Extract q_dreams & q_s2f for fold k
        dr_m = av7.load_dreams_10226_checkpoint(str(V7_DIR / f"dreams_10226_fold{k}_fp16.pt"), device=device, mask_domain_shortcuts=True)
        s2_m = av6.load_spec2fp_10226_checkpoint(str(V7_DIR / f"spec2fp_10226_fold{k}_fp16.pt"), device=device, mask_domain_shortcuts=True)
        q_dr = np.zeros((len(mids), 512), dtype=np.float32)
        q_s2 = np.zeros((len(mids), 512), dtype=np.float32)
        with torch.inference_mode():
            for i0 in range(0, len(valid_mids), 64):
                i1 = min(len(valid_mids), i0 + 64)
                ord_l, bm, bs_i, mb = [], [], [], 1
                for loc_i, g_i in enumerate(range(i0, i1)):
                    sids = mol_spec_lists[g_i]; mb = max(mb, len(sids))
                    for slot, sid in enumerate(sids):
                        ord_l.append(sid); bm.append(loc_i); bs_i.append(slot)
                batch = {kk: torch.from_numpy(vv[np.array(ord_l, dtype=np.int64)]).to(device) for kk, vv in arrays.items()}
                batch.update({"bag_mol_idx": torch.tensor(bm, dtype=torch.long, device=device), "bag_slot_idx": torch.tensor(bs_i, dtype=torch.long, device=device), "n_mols": i1 - i0, "max_bag": mb})
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    _, qd, _ = dr_m.forward_spectra_to_mol(batch)
                    _, qs, _ = s2_m.forward_spectra_to_mol(batch)
                qd_np = qd.float().cpu().numpy(); qs_np = qs.float().cpu().numpy()
                for loc_i, g_i in enumerate(range(i0, i1)):
                    m_idx = mids.index(valid_mids[g_i])
                    q_dr[m_idx] = qd_np[loc_i]; q_s2[m_idx] = qs_np[loc_i]
        del dr_m, s2_m; torch.cuda.empty_cache()

        out_k = amx.score_bundle_on_precomputed(
            views, info["view_weights"], spec_dreams, spec_mz64, spec_it64,
            spec_ad, spec_pol, spec_ce, spec_cem, spec_pmz,
            mol_slices, q_dr, q_s2, cand_mdb, cand_chb, cand_rd2d, cand_fp_pk, mol_cidxs,
            device=device, use_fp16_autocast=True,
        )
        for mi in range(len(mids)):
            v4_acc[mi] += z1d(out_k["v4_allpol_hyb"][mi]) / 5.0
            v3_acc[mi] += z1d(out_k["v3_bins_lm"][mi]) / 5.0
        del views; torch.cuda.empty_cache()

    res = {}
    for mi, mid in enumerate(mids):
        zpre = z1d(
            0.38 * z1d(pre_scores["dreams_moldeberta"][mi])
            + 0.30 * z1d(pre_scores["dreams_fingerprint"][mi])
            + 0.20 * z1d(pre_scores["bins_moldeberta"][mi])
            + 0.12 * z1d(pre_scores["bins_fingerprint"][mi])
        )
        zv4 = z1d(v4_acc[mi])
        zv3 = z1d(v3_acc[mi])
        zsup = z1d(0.55 * zv4 + 0.45 * zpre) if modes[mid] in ("pos_only", "dual_mode") else z1d(0.85 * zv4 + 0.15 * zv3)
        res[mid] = {s: float(zsup[j]) for j, s in enumerate(cands_by_mid[mid])}
    return res


def main() -> None:
    t0 = time.time()
    dev = torch.device("cuda:0")
    gt_df = pl.read_parquet(BENCH_DIR / "val_enveda_np_gt.parquet")
    mol_ids = gt_df["molecule_id"].to_list()
    gt_iks = dict(zip(mol_ids, gt_df["canon_ik14"].to_list()))
    gt_masses = dict(zip(mol_ids, gt_df["exact_mass"].to_numpy().astype(float)))
    enp_spec = pd.read_parquet(BENCH_DIR / "val_enveda_np.parquet")
    ms2_mids = sorted(set(enp_spec["molecule_id"].astype(str).tolist()) & set(mol_ids))

    blend_w = fit_leakfree_fp_blend_weights(dev)
    w3 = blend_w["ens3_s2f_ums_drm"]["weights"]; b3 = blend_w["ens3_s2f_ums_drm"]["bias"]
    z_s2f = np.clip(load_aligned_logits(S2F_ENP_NPZ, mol_ids), -25.0, 25.0)
    z_ums = np.clip(load_aligned_logits(UMS_ENP_NPZ, mol_ids), -25.0, 25.0)
    z_drm = np.clip(load_aligned_logits(DRM_ENP_NPZ, mol_ids), -25.0, 25.0)
    z_ens3_arr = (w3[0] * z_s2f + w3[1] * z_ums + w3[2] * z_drm + b3).astype(np.float32)
    p_ens3_arr = (1.0 / (1.0 + np.exp(-np.clip(z_ens3_arr, -25.0, 25.0)))).astype(np.float32)
    mid_to_i = {m: i for i, m in enumerate(mol_ids)}
    p_ens3 = {m: p_ens3_arr[mid_to_i[m]] for m in ms2_mids}
    z_ens3 = {m: z_ens3_arr[mid_to_i[m]] for m in ms2_mids}

    # Load DB candidate pools (unmasked & masked)
    cand_fp = np.load(BENCH_DIR / "cand_fp10226_packed.npy", mmap_mode="r")
    vc = pl.read_parquet(BENCH_DIR / "val_candidates.parquet", columns=["val_name", "molecule_id", "cand_idx", "canon_ik14", "canon_smiles"]).filter(pl.col("val_name") == "val_enveda_np")
    by_mol = vc.partition_by("molecule_id", as_dict=True, maintain_order=True)
    db_unmasked: dict[str, list[tuple[str, str, float]]] = {}
    db_masked: dict[str, list[tuple[str, str, float]]] = {}
    for m in ms2_mids:
        mdf = by_mol[(m,)]
        c_idxs = mdf["cand_idx"].to_numpy().astype(np.int64)
        c_iks = mdf["canon_ik14"].to_list()
        c_smis = mdf["canon_smiles"].to_list()
        c_fp = unpack_fp_10226(cand_fp[c_idxs], dtype=np.float32)
        sc = (c_fp @ (z_ens3[m] + 1.0)).astype(np.float64)
        rows = sorted([(c_smis[j], c_iks[j], float(sc[j])) for j in range(len(c_idxs))], key=lambda x: -x[2])
        db_unmasked[m] = rows[:25]
        db_masked[m] = [r for r in rows if r[1] != gt_iks[m]][:25]

    # Load unmasked OOF464 to find which of the 241 unmasked queries pass max(DB R1..R25) gl<=0.35 & fi<=0.35
    o464 = pd.read_parquet("/tmp/ace_v10_oof464_with_cosmorin.parquet")
    enp_o = o464[o464["panel"] == "val_enveda_np"]
    unmasked_trig = []
    for qid, g in enp_o.groupby("qid", sort=False):
        mid = str(qid).split("||")[1]
        mgl = float(np.nanmax(g["glacier_posneg"].to_numpy(float)))
        mfi = float(np.nanmax(g["fiora_v2_hyb"].to_numpy(float)))
        if mgl <= 0.35 and mfi <= 0.35:
            unmasked_trig.append(mid)
    print(f"[1/4] Unmasked val_enveda_np (241) passing max(DB) gl<=0.35 & fi<=0.35: {len(unmasked_trig)}/241", flush=True)

    # Generate MSNovelist v2 + v3s1 (B=32+32 union) on ALL 241 MS2 molecules (both masked-DB and unmasked-DB!)
    # For masked-DB: ex_iks excludes gt_ik (since gt is masked out of DB!). For unmasked-DB: ex_iks includes gt_ik!
    ex_masked = {m: {r[1] for r in db_masked[m]} for m in ms2_mids}
    ex_unmasked = {m: {r[1] for r in db_unmasked[m]} for m in unmasked_trig}
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    db_forms = {}
    for m in ms2_mids:
        fms = []
        for smi, _, _ in db_masked[m][:15]:
            mm = Chem.MolFromSmiles(smi)
            if mm is not None:
                fms.append(rdMolDescriptors.CalcMolFormula(mm))
        db_forms[m] = fms

    t_gen = time.time()
    nov_masked = run_v2_v3s1_beam_union(ms2_mids, p_ens3, gt_masses, db_forms, ex_masked, dev, beam_each=32)
    nov_unmasked = run_v2_v3s1_beam_union(unmasked_trig, p_ens3, gt_masses, db_forms, ex_unmasked, dev, beam_each=32)
    print(f"[2/4] Generated MSNovelist v2+v3s1 B=32+32 union in {time.time()-t_gen:.1f}s | masked={len(nov_masked)}/241 | unmasked_trig={len(nov_unmasked)}/{len(unmasked_trig)}", flush=True)

    # Assemble union of all SMILES per molecule to score ONCE with live FIORA v2, GLACIER-PosNeg, and Ace-MSAlign+ Super
    all_cands: dict[str, list[str]] = {}
    for m in ms2_mids:
        s_set = [r[0] for r in db_unmasked[m]] + [r[0] for r in db_masked[m]] + [e["smiles"] for e in nov_masked.get(m, [])] + [e["smiles"] for e in nov_unmasked.get(m, [])]
        all_cands[m] = list(dict.fromkeys(s_set))

    t_sc = time.time()
    fi_res = ai.run_fiora_posneg(test_df=enp_spec, cands_by_mid=all_cands, model_dir=V7_DIR, device="cuda:0", bs_max=64, budget_s=300.0, sim_mode="hybrid", avg_mode="score", apply_timstof_pos_efix=True, use_multi_gpu=False, workdir="/tmp/d3_cal_fiora")
    fi_sc = fi_res.get("scores") or {}
    gl_sc, _ = ai.run_glacier_posneg(test_df=enp_spec, cands_by_mid=all_cands, model_dir=V7_DIR, gl_pkg=None, workdir="/tmp/d3_cal_gl", device="cuda", budget_s=300.0, bs_max=32, apply_timstof_pos_efix=True, use_multi_gpu=False)
    ma_sc = score_msalign_super_offline(enp_spec, all_cands, dev)
    print(f"[3/4] Scored all {sum(len(v) for v in all_cands.values())} mol-cand pairs with FIORA v2 + GLACIER + Ace-MSAlign+ Super in {time.time()-t_sc:.1f}s", flush=True)

    # 4. Sweep Tier-B thresholds (Rank 1 vs Rank 2) on BOTH Unmasked In-DB (241) AND Masked-DB Class-3 (241)!
    print("\n" + "=" * 105)
    print("UNLOCK 2: 3-FAMILY STRICTLY-GATED D3 TIER-B CALIBRATION (Unmasked In-DB FPR vs Masked-DB Class-3 MRR@25)")
    print("=" * 105)

    def eval_tierb(max_db_fwd_thr: float, dn_min: float, dfwd_min: float, dma_min: float, target_rank: int) -> dict[str, Any]:
        # A. Unmasked In-DB FPR across ALL 241 queries
        fp_r1 = fp_r2 = 0
        for m in unmasked_trig:
            L = [r[0] for r in db_unmasked[m]]
            gls = [gl_sc.get(m, {}).get(s) for s in L if gl_sc.get(m, {}).get(s) is not None]
            fis = [fi_sc.get(m, {}).get(s) for s in L if fi_sc.get(m, {}).get(s) is not None]
            mas = [ma_sc.get(m, {}).get(s) for s in L if ma_sc.get(m, {}).get(s) is not None]
            if not gls or not fis or not mas:
                continue
            mgl, mfi, mma = max(gls), max(fis), max(mas)
            if not (mgl <= max_db_fwd_thr and mfi <= max_db_fwd_thr):
                continue
            mfwd = max(0.5 * (gl_sc[m][s] + fi_sc[m][s]) for s in L if s in gl_sc.get(m, {}) and s in fi_sc.get(m, {}) and gl_sc[m][s] is not None and fi_sc[m][s] is not None)
            for e in nov_unmasked.get(m, []):
                if not e["exact_formula"]:
                    continue
                s = e["smiles"]
                dg = gl_sc.get(m, {}).get(s); dfi = fi_sc.get(m, {}).get(s); dma = ma_sc.get(m, {}).get(s)
                if dg is None or dfi is None or dma is None:
                    continue
                if dg >= dn_min and dfi >= dn_min and (0.5 * (dg + dfi) - mfwd) >= dfwd_min and (dma - mma) >= dma_min:
                    if target_rank == 1: fp_r1 += 1
                    else: fp_r2 += 1
                    break

        # B. Masked-DB Class-3 MRR@25 across ALL 241 queries (baseline Tier-A lock_k=15 vs Tier-B)
        mrr_ta = []
        mrr_tb = []
        n_tb_fire = n_tb_hit = 0
        for m in ms2_mids:
            L = [r[0] for r in db_masked[m]]
            novs = nov_masked.get(m, [])
            # Rank novel by live GL+FI+MA
            def _nsc(e):
                s = e["smiles"]
                g = gl_sc.get(m, {}).get(s) or 0.0
                f = fi_sc.get(m, {}).get(s) or 0.0
                ma = ma_sc.get(m, {}).get(s) or 0.0
                return 0.40 * g + 0.35 * f + 0.25 * (ma * 0.2 + 0.5)
            nov_ranked = sorted(novs, key=lambda e: (_nsc(e), 1 if e["exact_formula"] else 0, e["dec_logp"]), reverse=True)[:6]
            nov_smis = [e["smiles"] for e in nov_ranked]
            nov_ik_map = {e["smiles"]: e["canon_ik14"] for e in nov_ranked}
            true_ik = gt_iks[m]

            # Tier-A only (lock_k=15)
            L_ta = (L[:15] + nov_smis + L[15:])[:25]
            rk_ta = next((i + 1 for i, s in enumerate(L_ta) if nov_ik_map.get(s) == true_ik), None)
            mrr_ta.append(1.0 / rk_ta if rk_ta else 0.0)

            # Tier-B check
            gls = [gl_sc.get(m, {}).get(s) for s in L if gl_sc.get(m, {}).get(s) is not None]
            fis = [fi_sc.get(m, {}).get(s) for s in L if fi_sc.get(m, {}).get(s) is not None]
            mas = [ma_sc.get(m, {}).get(s) for s in L if ma_sc.get(m, {}).get(s) is not None]
            promo = None
            if gls and fis and mas and max(gls) <= max_db_fwd_thr and max(fis) <= max_db_fwd_thr:
                mfwd = max(0.5 * (gl_sc[m][s] + fi_sc[m][s]) for s in L if s in gl_sc.get(m, {}) and s in fi_sc.get(m, {}) and gl_sc[m][s] is not None and fi_sc[m][s] is not None)
                mma = max(mas)
                for e in nov_ranked:
                    if not e["exact_formula"]:
                        continue
                    s = e["smiles"]
                    dg = gl_sc.get(m, {}).get(s); dfi = fi_sc.get(m, {}).get(s); dma = ma_sc.get(m, {}).get(s)
                    if dg is None or dfi is None or dma is None:
                        continue
                    if dg >= dn_min and dfi >= dn_min and (0.5 * (dg + dfi) - mfwd) >= dfwd_min and (dma - mma) >= dma_min:
                        promo = s
                        break
            if promo is not None:
                n_tb_fire += 1
                if nov_ik_map.get(promo) == true_ik:
                    n_tb_hit += 1
                rest_n = [s for s in nov_smis if s != promo]
                if target_rank == 1:
                    L_tb = ([promo] + L[:15] + rest_n + L[15:])[:25]
                else:
                    L_tb = ([L[0], promo] + L[1:15] + rest_n + L[15:])[:25]
            else:
                L_tb = L_ta
            rk_tb = next((i + 1 for i, s in enumerate(L_tb) if nov_ik_map.get(s) == true_ik), None)
            mrr_tb.append(1.0 / rk_tb if rk_tb else 0.0)

        return {
            "fp_r1": fp_r1, "fp_r2": fp_r2,
            "ta_mrr": float(np.mean(mrr_ta)), "tb_mrr": float(np.mean(mrr_tb)),
            "dMRR_c3": float(np.mean(mrr_tb) - np.mean(mrr_ta)),
            "c3_fires": n_tb_fire, "c3_hits": n_tb_hit,
            "c3_prec": n_tb_hit / max(n_tb_fire, 1),
        }

    for trk in (1, 2):
        print(f"\n--- Target Rank = {trk} ---")
        for mdb, dn_min, dfwd, dma in [
            (0.35, 0.45, 0.25, 0.50),
            (0.35, 0.50, 0.25, 0.50),
            (0.35, 0.50, 0.30, 0.75),
            (0.35, 0.55, 0.30, 0.75),
            (0.35, 0.55, 0.35, 1.00),
            (0.35, 0.60, 0.35, 1.00),
            (0.35, 0.60, 0.40, 1.25),
            (0.30, 0.50, 0.30, 0.75),
            (0.30, 0.55, 0.35, 1.00),
        ]:
            r = eval_tierb(mdb, dn_min, dfwd, dma, trk)
            fp_v = r["fp_r1"] if trk == 1 else r["fp_r2"]
            print(
                f"  maxDB<={mdb:.2f} dn>={dn_min:.2f} dfwd>={dfwd:.2f} dMA>={dma:.2f} | "
                f"InDB_FP={fp_v}/241 | C3_fire={r['c3_fires']:2d} hits={r['c3_hits']:2d} (prec={r['c3_prec']:.3f}) | "
                f"MaskedC3: TA={r['ta_mrr']:.5f} -> TB={r['tb_mrr']:.5f} (d={r['dMRR_c3']:+.5f})"
            )

    print(f"\n[DONE] Calibration completed in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
