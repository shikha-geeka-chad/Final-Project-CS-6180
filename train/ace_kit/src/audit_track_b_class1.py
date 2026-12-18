#!/usr/bin/env python3
"""Track B CPU Audit: GNPS-NIST14-MATCHES + Dec 1-3 GNPS2 / MSnLib Class-1 Audit.

Audits:
  - GNPS-NIST14-MATCHES.mgf (explicitly host-allowed in Kaggle thread 745832!)
  - BMDMS-NP.mgf, BERKELEY-LAB.mgf, MCE-DRUG.mgf, HMDB.mgf
  - MSNLIB-POSITIVE.mgf, MSNLIB-NEGATIVE.mgf, Dec 3 msnlib_ms2.parquet

Measures:
  1. Exact count of genuinely NOVEL canon_ik14 (and novel (canon_ik14, adduct) pairs) beyond:
     - train.parquet + taeyangg4 + samartalwar (sanpier's built-in libraries)
     - ExtLib-Mega-Clean
  2. Strict adduct-matched spectral search + forward-physics verification (FIORA v2 / GLACIER)
     on val_enveda_np (n=250):
     - Unmasked Band-1 recall & precision
     - True-Structure-Masked Self FPR (STRICT 0/250 gate!)
  3. Hits on visible test.parquet (400 molecules).
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/workspace/casmi26")
AUDIT_DIR = ROOT / "external" / "track_b_audit"
sys.path.insert(0, str(ROOT / "src"))
from build_extlib_mega import CANON_ADDUCTS, clean_peaks_arr, norm_adduct
from benchmark_extlib_mega import _cosine_and_entropy_pair, search_window_csr

ADDUCT_NAME_RE = re.compile(r"(\[[0-9]?M[^\]]*\][0-9]?[+-]|\bM[+-][A-Za-z0-9+-]+)\s*$")


def _canon_smiles_worker(smiles_list: list[str]) -> list[tuple[str, str, float]]:
    RDLogger.DisableLog("rdApp.*")
    te = rdMolStandardize.TautomerEnumerator()
    te.SetMaxTautomers(32)
    te.SetMaxTransforms(32)
    out = []
    for s in smiles_list:
        if not s or not isinstance(s, str):
            out.append(("", "", -1.0))
            continue
        s = s.strip()
        if not s or s.upper() in ("N/A", "NA", "NONE", "NULL"):
            out.append(("", "", -1.0))
            continue
        try:
            mol = Chem.MolFromSmiles(s)
            if mol is None:
                out.append(("", "", -1.0))
                continue
            # Keep largest organic fragment
            frags = Chem.GetMolFrags(mol, asMols=True)
            if len(frags) > 1:
                mol = max(frags, key=lambda m: m.GetNumHeavyAtoms())
            Chem.RemoveStereochemistry(mol)
            try:
                mol = te.Canonicalize(mol)
            except Exception:
                pass
            ik = Chem.MolToInchiKey(mol)[:14]
            csmi = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
            em = float(Descriptors.ExactMolWt(mol))
            out.append((ik, csmi, em))
        except Exception:
            out.append(("", "", -1.0))
    return out


def canonicalize_smiles_parallel(unique_smiles: list[str], n_workers: int = 16) -> dict[str, tuple[str, str, float]]:
    if not unique_smiles:
        return {}
    chunk = max(1, (len(unique_smiles) + n_workers * 4 - 1) // (n_workers * 4))
    chunks = [unique_smiles[i : i + chunk] for i in range(0, len(unique_smiles), chunk)]
    res: dict[str, tuple[str, str, float]] = {}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for ch, out in zip(chunks, ex.map(_canon_smiles_worker, chunks)):
            for s, tup in zip(ch, out):
                res[s] = tup
    return res


def infer_adduct_from_meta(adduct_raw: str, name_raw: str, ionmode_raw: str, prec_mz: float, exact_mass: float) -> str | None:
    # 1. Explicit adduct field
    ad = norm_adduct(adduct_raw)
    if ad is not None:
        return ad
    # 2. Parse from NAME (e.g. "Spectral Match to Phe-Leu from NIST14 M+H", "Chrysin [M+H]+")
    if name_raw:
        m = ADDUCT_NAME_RE.search(name_raw.strip())
        if m:
            ad = norm_adduct(m.group(1))
            if ad is not None:
                return ad
        for tok in reversed(name_raw.strip().split()):
            ad = norm_adduct(tok)
            if ad is not None:
                return ad
    # 3. Infer from precursor_mz - exact_mass + polarity
    if exact_mass > 0 and prec_mz > 0:
        pol = 0
        im = (ionmode_raw or "").lower()
        if "pos" in im or im == "+":
            pol = 1
        elif "neg" in im or im == "-":
            pol = -1
        best_ad, best_err = None, 0.05
        for k, (n_m, z, delta, p) in CANON_ADDUCTS.items():
            if pol != 0 and p != pol:
                continue
            theo = (n_m * exact_mass + delta) / z
            err = abs(prec_mz - theo)
            if err < best_err:
                best_err = err
                best_ad = k
        return best_ad
    return None


def parse_mgf_file(path: Path, source_name: str) -> list[dict[str, Any]]:
    rows = []
    meta: dict[str, str] = {}
    mzs: list[float] = []
    ints: list[float] = []
    in_ions = False
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s == "BEGIN IONS":
                meta = {}
                mzs = []
                ints = []
                in_ions = True
                continue
            if s == "END IONS":
                in_ions = False
                smi = meta.get("SMILES", "").strip()
                if smi and smi.upper() not in ("N/A", "NA", "NONE") and len(mzs) >= 3:
                    try:
                        pmz = float(meta.get("PEPMASS", "0").split()[0])
                    except Exception:
                        pmz = 0.0
                    if pmz > 0:
                        rows.append({
                            "source": source_name,
                            "smiles": smi,
                            "prec_mz": pmz,
                            "adduct_raw": meta.get("ADDUCT", ""),
                            "name_raw": meta.get("NAME", ""),
                            "ionmode": meta.get("IONMODE", ""),
                            "mzs": mzs,
                            "ints": ints,
                        })
                continue
            if not in_ions:
                continue
            if "=" in s:
                k, v = s.split("=", 1)
                meta[k.strip().upper()] = v.strip()
            else:
                parts = s.split()
                if len(parts) >= 2:
                    try:
                        mzs.append(float(parts[0]))
                        ints.append(float(parts[1]))
                    except Exception:
                        pass
    return rows


def main() -> None:
    t0 = time.time()
    print("[init] Loading reference canon_ik14 sets (train + taeyangg4 + samartalwar + ExtLib-Mega)...", flush=True)

    # 1. Build reference canon_ik14 sets
    uc = pl.read_parquet(ROOT / "data" / "packed_spectra" / "unique_canon_mols.parquet", columns=["canon_ik14"])
    train_iks = set(uc["canon_ik14"].to_list())

    # taeyangg4 & samartalwar & extlib_mega
    em_meta = pl.read_parquet(ROOT / "external" / "extlib_mega" / "extlib_mega_meta.parquet", columns=["canon_ik14", "adduct", "polarity", "source_bundle"])
    extlib_iks = set(em_meta["canon_ik14"].to_list())
    extlib_pairs = set(zip(em_meta["canon_ik14"].to_list(), em_meta["adduct"].to_list()))
    t4_iks = set(em_meta.filter(pl.col("source_bundle") == "taeyangg4")["canon_ik14"].to_list())
    sam_iks = set(em_meta.filter(pl.col("source_bundle") == "samartalwar_mb")["canon_ik14"].to_list())

    # Also check raw taeyangg4 ext_meta.parquet directly in case NIST14 rows were in taeyangg4!
    t4_raw = pl.read_parquet(ROOT / "external" / "kaggle_assets" / "taeyangg4_casmi26-extlib-gnps-full" / "ext_meta.parquet")
    print(f"  train_iks={len(train_iks):,} | t4_clean_iks={len(t4_iks):,} | sam_iks={len(sam_iks):,} | extlib_mega_iks={len(extlib_iks):,} | t4_raw_rows={len(t4_raw):,} cols={t4_raw.columns}", flush=True)
    t4_raw_smis = [s for s in t4_raw["smiles"].drop_nulls().unique().to_list() if isinstance(s, str)] if "smiles" in t4_raw.columns else []
    t4_raw_ik_col = None
    for c in ("canon_ik14", "ik14", "inchikey14", "inchikey"):
        if c in t4_raw.columns:
            t4_raw_ik_col = c
            break
    t4_raw_iks = set(str(x)[:14] for x in t4_raw[t4_raw_ik_col].drop_nulls().to_list()) if t4_raw_ik_col else set()
    sam_raw = pl.read_parquet(ROOT / "external" / "kaggle_assets" / "samartalwar_casmi-2026-spectral-library-massbankharmonized" / "structures_with_fingerprints.parquet")
    sam_raw_ik_col = next((c for c in ("canon_ik14", "ik14", "inchikey14", "inchikey") if c in sam_raw.columns), None)
    sam_raw_iks = set(str(x)[:14] for x in sam_raw[sam_raw_ik_col].drop_nulls().to_list()) if sam_raw_ik_col else set()

    sanpier_iks = train_iks | t4_iks | sam_iks | t4_raw_iks | sam_raw_iks
    all_existing_iks = sanpier_iks | extlib_iks
    print(f"  sanpier_built_in_iks={len(sanpier_iks):,} | all_existing_with_extlib={len(all_existing_iks):,}", flush=True)

    # 2. Parse all Track B MGF files
    mgf_files = [
        ("GNPS-NIST14-MATCHES", AUDIT_DIR / "GNPS-NIST14-MATCHES.mgf"),
        ("BMDMS-NP", AUDIT_DIR / "BMDMS-NP.mgf"),
        ("BERKELEY-LAB", AUDIT_DIR / "BERKELEY-LAB.mgf"),
        ("MCE-DRUG", AUDIT_DIR / "MCE-DRUG.mgf"),
        ("HMDB", AUDIT_DIR / "HMDB.mgf"),
        ("MSNLIB-POSITIVE", AUDIT_DIR / "MSNLIB-POSITIVE.mgf"),
        ("MSNLIB-NEGATIVE", AUDIT_DIR / "MSNLIB-NEGATIVE.mgf"),
    ]
    all_raw: list[dict[str, Any]] = []
    for name, p in mgf_files:
        if not p.exists():
            continue
        rows = parse_mgf_file(p, name)
        print(f"  Parsed {name:22s}: {len(rows):7,} raw spectra with SMILES ({time.time()-t0:.1f}s)", flush=True)
        all_raw.extend(rows)

    # 3. Also load Dec 3 msnlib_ms2.parquet (extract unique smiles first, then only keep novel or process all)
    msn_df = pl.read_parquet(
        AUDIT_DIR / "msnlib_ms2.parquet",
        columns=["smiles", "inchikey", "precursor_mz", "adduct", "ionmode", "mzs", "intensities"],
    )
    print(f"  Loaded msnlib_ms2.parquet: {len(msn_df):,} rows ({time.time()-t0:.1f}s)", flush=True)

    # Canonicalize ALL unique SMILES across MGFs + msnlib_ms2 in parallel!
    uniq_smis = list(set(r["smiles"] for r in all_raw) | set(s for s in msn_df["smiles"].drop_nulls().to_list() if isinstance(s, str)))
    print(f"[rdkit] Canonicalizing {len(uniq_smis):,} unique SMILES across Track B sources...", flush=True)
    smi_map = canonicalize_smiles_parallel(uniq_smis, n_workers=16)
    print(f"[rdkit] Canonicalized {len(smi_map):,} SMILES ({time.time()-t0:.1f}s)", flush=True)

    # 4. Validate, clean peaks, deduplicate, and compute novel statistics!
    stats_by_src: dict[str, dict[str, Any]] = {}
    novel_records: list[dict[str, Any]] = []  # Strictly novel beyond sanpier_iks (for Class-1 supplement audit)
    all_clean_records: list[dict[str, Any]] = []  # All valid spectra from GNPS-NIST14-MATCHES + novel beyond sanpier

    def process_record(src: str, smi: str, prec_mz: float, adduct_raw: str, name_raw: str, ionmode: str, mzs_in, ints_in, acc: dict[str, Any]):
        acc["raw"] += 1
        ik, csmi, em = smi_map.get(smi, ("", "", -1.0))
        if not ik or em <= 0:
            return
        ad = infer_adduct_from_meta(adduct_raw, name_raw, ionmode, prec_mz, em)
        if ad is None or ad not in CANON_ADDUCTS:
            return
        n_m, z, delta, pol = CANON_ADDUCTS[ad]
        theo = (n_m * em + delta) / z
        if abs(prec_mz - theo) > 0.05:
            return
        cleaned = clean_peaks_arr(mzs_in, ints_in, prec_mz, is_sqrt=False)
        if cleaned is None:
            return
        acc["valid"] += 1
        acc["iks"].add(ik)
        if pol > 0:
            acc["pos_iks"].add(ik)
        else:
            acc["neg_iks"].add(ik)
        is_nov_sanpier = ik not in sanpier_iks
        is_nov_extlib = ik not in all_existing_iks
        if is_nov_sanpier:
            acc["nov_sanpier_iks"].add(ik)
            if pol < 0:
                acc["nov_sanpier_neg_iks"].add(ik)
        if is_nov_extlib:
            acc["nov_extlib_iks"].add(ik)
            if pol < 0:
                acc["nov_extlib_neg_iks"].add(ik)
        # Keep for spectral search audit:
        # Keep ALL GNPS-NIST14-MATCHES + ALL spectra novel beyond sanpier_iks!
        if src == "GNPS-NIST14-MATCHES" or is_nov_sanpier:
            rec = {
                "source": src,
                "canon_ik14": ik,
                "canon_smiles": csmi,
                "exact_mass": em,
                "adduct": ad,
                "polarity": pol,
                "prec_mz": float(prec_mz),
                "mz": cleaned[0],
                "it": cleaned[1],
                "nov_sanpier": is_nov_sanpier,
                "nov_extlib": is_nov_extlib,
            }
            all_clean_records.append(rec)
            if is_nov_sanpier:
                novel_records.append(rec)

    def new_acc() -> dict[str, Any]:
        return {
            "raw": 0, "valid": 0, "iks": set(), "pos_iks": set(), "neg_iks": set(),
            "nov_sanpier_iks": set(), "nov_sanpier_neg_iks": set(),
            "nov_extlib_iks": set(), "nov_extlib_neg_iks": set(),
        }

    # Process MGF rows
    by_src_acc: dict[str, dict[str, Any]] = defaultdict(new_acc)
    for r in all_raw:
        process_record(r["source"], r["smiles"], r["prec_mz"], r["adduct_raw"], r["name_raw"], r["ionmode"], r["mzs"], r["ints"], by_src_acc[r["source"]])

    # Process msnlib_ms2.parquet rows (only parse peak strings for valid/novel rows to keep CPU fast!)
    acc_msn = by_src_acc["MSnLib_Dec3_HF"]
    smis_col = msn_df["smiles"].to_list()
    pmz_col = msn_df["precursor_mz"].to_list()
    ad_col = msn_df["adduct"].to_list()
    im_col = msn_df["ionmode"].to_list()
    mzs_col = msn_df["mzs"].to_list()
    ints_col = msn_df["intensities"].to_list()
    for i in range(len(smis_col)):
        acc_msn["raw"] += 1
        smi = smis_col[i]
        if not smi:
            continue
        ik, csmi, em = smi_map.get(smi, ("", "", -1.0))
        if not ik or em <= 0:
            continue
        pmz = float(pmz_col[i]) if pmz_col[i] is not None else 0.0
        ad = infer_adduct_from_meta(str(ad_col[i] or ""), "", str(im_col[i] or ""), pmz, em)
        if ad is None or ad not in CANON_ADDUCTS:
            continue
        n_m, z, delta, pol = CANON_ADDUCTS[ad]
        if abs(pmz - (n_m * em + delta) / z) > 0.05:
            continue
        acc_msn["valid"] += 1
        acc_msn["iks"].add(ik)
        if pol > 0:
            acc_msn["pos_iks"].add(ik)
        else:
            acc_msn["neg_iks"].add(ik)
        is_nov_sanpier = ik not in sanpier_iks
        is_nov_extlib = ik not in all_existing_iks
        if is_nov_sanpier:
            acc_msn["nov_sanpier_iks"].add(ik)
            if pol < 0:
                acc_msn["nov_sanpier_neg_iks"].add(ik)
        if is_nov_extlib:
            acc_msn["nov_extlib_iks"].add(ik)
            if pol < 0:
                acc_msn["nov_extlib_neg_iks"].add(ik)
        if is_nov_sanpier and mzs_col[i] and ints_col[i]:
            try:
                mz_a = np.fromstring(mzs_col[i], sep=",", dtype=np.float64)
                it_a = np.fromstring(ints_col[i], sep=",", dtype=np.float64)
                cleaned = clean_peaks_arr(mz_a, it_a, pmz, is_sqrt=False)
                if cleaned is not None:
                    rec = {
                        "source": "MSnLib_Dec3_HF",
                        "canon_ik14": ik,
                        "canon_smiles": csmi,
                        "exact_mass": em,
                        "adduct": ad,
                        "polarity": pol,
                        "prec_mz": pmz,
                        "mz": cleaned[0],
                        "it": cleaned[1],
                        "nov_sanpier": is_nov_sanpier,
                        "nov_extlib": is_nov_extlib,
                    }
                    all_clean_records.append(rec)
                    novel_records.append(rec)
            except Exception:
                pass

    union_nov_sanpier = set()
    union_nov_extlib = set()
    union_nov_extlib_neg = set()
    for src, acc in by_src_acc.items():
        union_nov_sanpier |= acc["nov_sanpier_iks"]
        union_nov_extlib |= acc["nov_extlib_iks"]
        union_nov_extlib_neg |= acc["nov_extlib_neg_iks"]
        stats_by_src[src] = {
            "raw": acc["raw"],
            "valid": acc["valid"],
            "unique_ik14": len(acc["iks"]),
            "pos_ik14": len(acc["pos_iks"]),
            "neg_ik14": len(acc["neg_iks"]),
            "novel_vs_sanpier_ik14": len(acc["nov_sanpier_iks"]),
            "novel_vs_sanpier_neg_ik14": len(acc["nov_sanpier_neg_iks"]),
            "novel_vs_extlib_ik14": len(acc["nov_extlib_iks"]),
            "novel_vs_extlib_neg_ik14": len(acc["nov_extlib_neg_iks"]),
        }
        print(f"  [SUMMARY {src:20s}] valid={acc['valid']:7,} | uniq_ik14={len(acc['iks']):6,} | nov_vs_sanpier={len(acc['nov_sanpier_iks']):6,} | nov_vs_extlib={len(acc['nov_extlib_iks']):6,} (neg={len(acc['nov_extlib_neg_iks']):5,})", flush=True)

    print(f"\n[UNION] Total novel canon_ik14 vs sanpier={len(union_nov_sanpier):,} | vs ExtLib-Mega={len(union_nov_extlib):,} (neg={len(union_nov_extlib_neg):,}) | audit_pool_spectra={len(all_clean_records):,}", flush=True)

    # 5. Build precursor-sorted CSR index on all_clean_records (GNPS-NIST14 + all novel beyond sanpier)
    all_clean_records.sort(key=lambda r: r["prec_mz"])
    n_lib = len(all_clean_records)
    lib_prec = np.array([r["prec_mz"] for r in all_clean_records], dtype=np.float64)
    lib_adduct = np.array([r["adduct"] for r in all_clean_records], dtype=object)
    lib_ik = np.array([r["canon_ik14"] for r in all_clean_records], dtype=object)
    lib_smi = np.array([r["canon_smiles"] for r in all_clean_records], dtype=object)
    lib_src = np.array([r["source"] for r in all_clean_records], dtype=object)
    lib_nov_ext = np.array([r["nov_extlib"] for r in all_clean_records], dtype=bool)
    off = np.zeros(n_lib + 1, dtype=np.int64)
    for i, r in enumerate(all_clean_records):
        off[i + 1] = off[i] + len(r["mz"])
    lmz_all = np.concatenate([r["mz"] for r in all_clean_records]).astype(np.float32) if n_lib else np.zeros(0, np.float32)
    lit_all = np.concatenate([r["it"] for r in all_clean_records]).astype(np.float32) if n_lib else np.zeros(0, np.float32)

    # 6. Audit on val_enveda_np (n=250): Unmasked Band-1 AND Masked-Self FPR + Forward-Physics Check!
    enp_spec = pd.read_parquet(ROOT / "data" / "cv_benchmark" / "val_enveda_np.parquet")
    enp_gt = pd.read_parquet(ROOT / "data" / "cv_benchmark" / "val_enveda_np_gt.parquet")
    mid2true = dict(zip(enp_gt["molecule_id"].astype(str), enp_gt["canon_ik14"].astype(str)))

    # Load cached FIORA v2 / GLACIER scores on val_enveda_np from OOF464 if available
    oof464 = pd.read_parquet("/tmp/ace_v8_oof464_enriched.parquet")
    oof_enp = oof464[oof464["panel"] == "val_enveda_np"]
    fwd_lookup: dict[tuple[str, str], tuple[float, float]] = {}
    for r in oof_enp.itertuples(index=False):
        fwd_lookup[(str(r.molecule_id), str(r.canon_ik14))] = (float(r.glacier_posneg), float(r.fiora_v2_hyb))

    def search_dataset(spec_df: pd.DataFrame, mask_true: dict[str, str] | None = None, prec_tol: float = 0.02, only_nov_ext: bool = False) -> dict[str, dict[str, Any]]:
        mol_best: dict[str, dict[str, Any]] = {}
        for mid, g in spec_df.groupby("molecule_id", sort=False):
            m = str(mid)
            masked_ik = mask_true.get(m, "") if mask_true is not None else ""
            cand_best: dict[str, tuple[float, float, int, str, str, bool]] = {}
            for r in g.itertuples(index=False):
                ad = norm_adduct(str(r.adduct))
                if ad is None:
                    continue
                pmz = float(r.precursor_mz)
                cleaned = clean_peaks_arr(r.ms2_mzs, r.ms2_normalized_intensities, pmz, is_sqrt=False)
                if cleaned is None:
                    continue
                qmz, qit = cleaned[0], cleaned[1].astype(np.float32)
                lo = int(np.searchsorted(lib_prec, pmz - prec_tol, side="left"))
                hi = int(np.searchsorted(lib_prec, pmz + prec_tol, side="right"))
                if hi <= lo:
                    continue
                allow = (lib_adduct[lo:hi] == ad)
                if masked_ik:
                    allow = allow & (lib_ik[lo:hi] != masked_ik)
                if only_nov_ext:
                    allow = allow & lib_nov_ext[lo:hi]
                if not allow.any():
                    continue
                full_allow = np.zeros(n_lib, dtype=np.bool_)
                full_allow[lo:hi] = allow
                cos_arr, ent_arr, k_arr = search_window_csr(qmz, qit, lo, hi, off, lmz_all, lit_all, full_allow, 0.015)
                for idx in range(hi - lo):
                    if not allow[idx]:
                        continue
                    ent = float(ent_arr[idx])
                    cos = float(cos_arr[idx])
                    kk = int(k_arr[idx])
                    if ent < 0.70 and cos < 0.75:
                        continue
                    row_i = lo + idx
                    ik = str(lib_ik[row_i])
                    prev = cand_best.get(ik)
                    if prev is None or ent > prev[0]:
                        cand_best[ik] = (ent, cos, kk, str(lib_smi[row_i]), str(lib_src[row_i]), bool(lib_nov_ext[row_i]))
            if cand_best:
                ranked = sorted(cand_best.items(), key=lambda kv: -kv[1][0])
                top_ik, (ent1, cos1, k1, smi1, src1, nov1) = ranked[0]
                ent2 = ranked[1][1][0] if len(ranked) > 1 else 0.0
                mol_best[m] = {
                    "top_ik": top_ik, "top_smi": smi1, "src": src1, "nov_ext": nov1,
                    "ent": ent1, "cos": cos1, "k": k1, "margin": ent1 - ent2,
                }
        return mol_best

    enp_unm = search_dataset(enp_spec, mask_true=None)
    enp_msk = search_dataset(enp_spec, mask_true=mid2true)

    thresholds = [
        ("ent>=0.75_k>=4", 0.75, 0.0, 4, 0.0),
        ("ent>=0.80_k>=5", 0.80, 0.0, 5, 0.0),
        ("ent>=0.85_k>=5_m>=0.05", 0.85, 0.80, 5, 0.05),
        ("ent>=0.90_k>=6_m>=0.05", 0.90, 0.85, 6, 0.05),
        ("ent>=0.92_k>=6_m>=0.08", 0.92, 0.88, 6, 0.08),
    ]
    enp_audit: dict[str, Any] = {}
    print("\n[VAL_ENVEDA_NP (n=250) BAND-1 & MASKED-SELF FPR AUDIT]", flush=True)
    for name, te, tc, tk, tm in thresholds:
        u_hits = [m for m, d in enp_unm.items() if d["ent"] >= te and d["cos"] >= tc and d["k"] >= tk and d["margin"] >= tm]
        u_tp = sum(1 for m in u_hits if enp_unm[m]["top_ik"] == mid2true.get(m))
        m_fp = [m for m, d in enp_msk.items() if d["ent"] >= te and d["cos"] >= tc and d["k"] >= tk and d["margin"] >= tm]
        # Forward-physics verified (GLACIER >= 0.45 or FIORA >= 0.45 when in OOF464)
        m_fp_fwd = []
        for m in m_fp:
            gl, fi = fwd_lookup.get((m, enp_msk[m]["top_ik"]), (-1.0, -1.0))
            if gl >= 0.45 or fi >= 0.45:
                m_fp_fwd.append(m)
        enp_audit[name] = {
            "unmasked_hits": len(u_hits),
            "unmasked_tp": u_tp,
            "unmasked_prec": round(u_tp / len(u_hits), 4) if u_hits else 1.0,
            "masked_self_fp": len(m_fp),
            "masked_self_fp_rate": f"{len(m_fp)}/250",
            "masked_self_fp_after_fwd": len(m_fp_fwd),
            "masked_fp_examples": [{"mid": m, **enp_msk[m]} for m in m_fp[:5]],
        }
        print(f"  {name:24s}: unmasked={u_tp}/{len(u_hits)} | masked_self_FPR={len(m_fp)}/250 (after fwd={len(m_fp_fwd)}/250)", flush=True)

    # 7. Audit on visible test.parquet (400 molecules)
    test_df = pd.read_parquet(ROOT / "data" / "test.parquet")
    test_hits_all = search_dataset(test_df, mask_true=None)
    test_hits_nov_ext = search_dataset(test_df, mask_true=None, only_nov_ext=True)
    test_audit: dict[str, Any] = {}
    print("\n[TEST.PARQUET (400 MOLS) HIT AUDIT]", flush=True)
    for name, te, tc, tk, tm in thresholds:
        h_all = [m for m, d in test_hits_all.items() if d["ent"] >= te and d["cos"] >= tc and d["k"] >= tk and d["margin"] >= tm]
        h_nov = [m for m, d in test_hits_nov_ext.items() if d["ent"] >= te and d["cos"] >= tc and d["k"] >= tk and d["margin"] >= tm]
        by_s = defaultdict(int)
        for m in h_all:
            by_s[test_hits_all[m]["src"]] += 1
        by_s_nov = defaultdict(int)
        for m in h_nov:
            by_s_nov[test_hits_nov_ext[m]["src"]] += 1
        test_audit[name] = {
            "hits_all_pool": len(h_all),
            "hits_by_src": dict(by_s),
            "hits_strictly_novel_beyond_extlib": len(h_nov),
            "novel_hits_by_src": dict(by_s_nov),
            "sample_novel_hits": [{"mid": m, **test_hits_nov_ext[m]} for m in h_nov[:10]],
        }
        print(f"  {name:24s}: hits_all={len(h_all):3d} {dict(by_s)} | strictly_novel_beyond_extlib={len(h_nov):3d} {dict(by_s_nov)}", flush=True)

    report = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "reference_counts": {
            "train_ik14": len(train_iks),
            "sanpier_builtin_ik14": len(sanpier_iks),
            "all_existing_with_extlib_ik14": len(all_existing_iks),
        },
        "sources": stats_by_src,
        "union_novel_vs_sanpier_ik14": len(union_nov_sanpier),
        "union_novel_vs_extlib_ik14": len(union_nov_extlib),
        "union_novel_vs_extlib_neg_ik14": len(union_nov_extlib_neg),
        "val_enveda_np_audit": enp_audit,
        "test_400_audit": test_audit,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_p = AUDIT_DIR / "track_b_class1_audit_report.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(f"\n[done] Track B audit complete in {time.time()-t0:.1f}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
