"""Build ExtLib-Mega-Clean: All-Polarity (Pos+Neg), 100% NIST-Free External Spectral Library.

Merges, compliance-audits, RDKit-2026.03.3 canonicalizes, adduct-normalizes, precursor-validates,
and deduplicates 7 clean open-licensed external MS/MS spectral libraries:
  1. aryanawasthiteykik/casmi26-gnps-community-cc0 (CC0)
  2. sergiomalv/casmi-open-msms-spectra (CC0 / CC-BY / CC-BY-SA; includes MultiMS2 NEXUS)
  3. yehudaitkin/casmi-zenodo-top128-novel-spectra (CC-BY-4.0)
  4. Spectraverse v1.0.3 (Zenodo 23745627, CC-BY-4.0)
  5. MassBank 2026.11 (Zenodo 24082491 / GitHub 2026.11 release, CC-BY / CC0 / CC-BY-SA)
  6. taeyangg4/casmi26-extlib-gnps-full (CC0 / CC-BY; NIST14 rows explicitly dropped)
  7. samartalwar/massbank-harmonized (CC-BY / CC0 / CC-BY-SA; non-CASMI subset)

Outputs (in /workspace/casmi26/external/extlib_mega/):
  - extlib_mega_meta.parquet  : Precursor-sorted metadata table
  - extlib_mega_index.npz     : Compact CSR peak index (mz float32, it float16, off int64)
  - extlib_mega_clean.parquet : Unified compact parquet (with mzs/ints float32/float16 lists)
  - extlib_mega_novel.parquet : Strict subset excluding (canon_ik14, adduct) already in train.parquet
  - build_stats.json          : Full breakdown & compliance audit report
"""

from __future__ import annotations

import hashlib
import json
import math
import multiprocessing as mp
import os
import re
import sys
import time
import signal
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, "/workspace/casmi26/src")
from metric import EXPECTED_RDKIT_VERSION

import rdkit
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")
assert rdkit.__version__ == EXPECTED_RDKIT_VERSION

OUT_DIR = Path("/workspace/casmi26/external/extlib_mega")
RAW_DIR = OUT_DIR / "raw"

# Exact monoisotopic masses matching casmi/chem.py
_MASS = dict(
    C=12.0, H=1.00782503207, N=14.0030740048, O=15.9949146196,
    Na=22.9897692809, K=38.96370668, Cl=34.96885268, Br=78.9183371,
    Li=7.01600455, F=18.99840322,
)
_E = 0.00054857990
_H2O = 2 * _MASS["H"] + _MASS["O"]
_NH3 = _MASS["N"] + 3 * _MASS["H"]


def _ad(n: int, z: int, delta: float, sign: int) -> Tuple[int, int, float, int]:
    return (n, z, delta - sign * z * _E, sign)


# Canonical CASMI26 adduct table: adduct -> (n_M, |z|, mass_delta, polarity)
CANON_ADDUCTS: Dict[str, Tuple[int, int, float, int]] = {
    "[M+H]+": _ad(1, 1, _MASS["H"], +1),
    "[M+NH4]+": _ad(1, 1, _MASS["N"] + 4 * _MASS["H"], +1),
    "[M+Na]+": _ad(1, 1, _MASS["Na"], +1),
    "[M+K]+": _ad(1, 1, _MASS["K"], +1),
    "[M+Li]+": _ad(1, 1, _MASS["Li"], +1),
    "[M-H2O+H]+": _ad(1, 1, _MASS["H"] - _H2O, +1),
    "[M-2H2O+H]+": _ad(1, 1, _MASS["H"] - 2 * _H2O, +1),
    "[M-NH3+H]+": _ad(1, 1, _MASS["H"] - _NH3, +1),
    "[M-H2O]+": _ad(1, 1, -_H2O, +1),
    "[M]+": _ad(1, 1, 0.0, +1),
    "[M+2H]2+": _ad(1, 2, 2 * _MASS["H"], +1),
    "[M+CH3OH+H]+": _ad(1, 1, _MASS["C"] + 5 * _MASS["H"] + _MASS["O"], +1),
    "[M+CH3CN+H]+": _ad(1, 1, 2 * _MASS["C"] + 4 * _MASS["H"] + _MASS["N"], +1),
    "[M+CH3CN+Na]+": _ad(1, 1, _MASS["Na"] + 2 * _MASS["C"] + 3 * _MASS["H"] + _MASS["N"], +1),
    "[2M+H]+": _ad(2, 1, _MASS["H"], +1),
    "[2M+Na]+": _ad(2, 1, _MASS["Na"], +1),
    "[2M+K]+": _ad(2, 1, _MASS["K"], +1),
    "[2M+NH4]+": _ad(2, 1, _MASS["N"] + 4 * _MASS["H"], +1),
    "[M-H]-": _ad(1, 1, -_MASS["H"], -1),
    "[M-H2O-H]-": _ad(1, 1, -_MASS["H"] - _H2O, -1),
    "[M+CH2O2-H]-": _ad(1, 1, _MASS["C"] + _MASS["H"] + 2 * _MASS["O"], -1),
    "[M+C2H4O2-H]-": _ad(1, 1, 2 * _MASS["C"] + 3 * _MASS["H"] + 2 * _MASS["O"], -1),
    "[M+Cl]-": _ad(1, 1, _MASS["Cl"], -1),
    "[M+Br]-": _ad(1, 1, _MASS["Br"], -1),
    "[M+Na-2H]-": _ad(1, 1, _MASS["Na"] - 2 * _MASS["H"], -1),
    "[M+K-2H]-": _ad(1, 1, _MASS["K"] - 2 * _MASS["H"], -1),
    "[M-2H]2-": _ad(1, 2, -2 * _MASS["H"], -1),
    "[M]-": _ad(1, 1, 0.0, -1),
    "[2M-H]-": _ad(2, 1, -_MASS["H"], -1),
    "[2M+CH2O2-H]-": _ad(2, 1, _MASS["C"] + _MASS["H"] + 2 * _MASS["O"], -1),
    "[2M+C2H4O2-H]-": _ad(2, 1, 2 * _MASS["C"] + 3 * _MASS["H"] + 2 * _MASS["O"], -1),
    "[2M+Cl]-": _ad(2, 1, _MASS["Cl"], -1),
}

ADDUCT_ALIASES: Dict[str, str] = {
    "[M+H]+": "[M+H]+", "M+H": "[M+H]+", "[M+H]1+": "[M+H]+", "[M+H]+*": "[M+H]+",
    "[M+NH4]+": "[M+NH4]+", "M+NH4": "[M+NH4]+",
    "[M+Na]+": "[M+Na]+", "M+Na": "[M+Na]+",
    "[M+K]+": "[M+K]+", "M+K": "[M+K]+",
    "[M+Li]+": "[M+Li]+",
    "[M-H2O+H]+": "[M-H2O+H]+", "[M+H-H2O]+": "[M-H2O+H]+", "M+H-H2O": "[M-H2O+H]+",
    "[M-2H2O+H]+": "[M-2H2O+H]+", "[M+H-2H2O]+": "[M-2H2O+H]+", "M+H-2H2O": "[M-2H2O+H]+",
    "[M-NH3+H]+": "[M-NH3+H]+", "[M+H-NH3]+": "[M-NH3+H]+",
    "[M-H2O]+": "[M-H2O]+",
    "[M]+": "[M]+", "[M]+*": "[M]+", "M+": "[M]+",
    "[M+2H]2+": "[M+2H]2+",
    "[M+CH3OH+H]+": "[M+CH3OH+H]+", "[M+CH5O]+": "[M+CH3OH+H]+",
    "[M+CH3CN+H]+": "[M+CH3CN+H]+", "[M+ACN+H]+": "[M+CH3CN+H]+", "[M+C2H4N]+": "[M+CH3CN+H]+",
    "[M+CH3CN+Na]+": "[M+CH3CN+Na]+", "[M+ACN+Na]+": "[M+CH3CN+Na]+",
    "[2M+H]+": "[2M+H]+", "[2M+Na]+": "[2M+Na]+", "[2M+K]+": "[2M+K]+", "[2M+NH4]+": "[2M+NH4]+",
    "[M-H]-": "[M-H]-", "M-H": "[M-H]-", "[M-H]1-": "[M-H]-",
    "[M-H2O-H]-": "[M-H2O-H]-", "[M-H-H2O]-": "[M-H2O-H]-", "M-H-H2O": "[M-H2O-H]-",
    "[M+CH2O2-H]-": "[M+CH2O2-H]-", "[M+HCOO]-": "[M+CH2O2-H]-", "[M+HCOOH-H]-": "[M+CH2O2-H]-",
    "[M+FA-H]-": "[M+CH2O2-H]-", "M+FA-H": "[M+CH2O2-H]-", "M+HCOO": "[M+CH2O2-H]-",
    "[M+C2H4O2-H]-": "[M+C2H4O2-H]-", "[M+CH3COO]-": "[M+C2H4O2-H]-", "[M+CH3COOH-H]-": "[M+C2H4O2-H]-",
    "[M+HAc-H]-": "[M+C2H4O2-H]-", "[M+AcO]-": "[M+C2H4O2-H]-",
    "[M+Cl]-": "[M+Cl]-", "M+Cl": "[M+Cl]-",
    "[M+Br]-": "[M+Br]-",
    "[M+Na-2H]-": "[M+Na-2H]-", "[M+Na-H2]-": "[M+Na-2H]-",
    "[M+K-2H]-": "[M+K-2H]-", "[M+K-H2]-": "[M+K-2H]-",
    "[M-2H]2-": "[M-2H]2-", "[M-H2]2-": "[M-2H]2-",
    "[M]-": "[M]-", "[M]-*": "[M]-",
    "[2M-H]-": "[2M-H]-",
    "[2M+CH2O2-H]-": "[2M+CH2O2-H]-", "[2M+HCOO]-": "[2M+CH2O2-H]-", "[2M+FA-H]-": "[2M+CH2O2-H]-",
    "[2M+C2H4O2-H]-": "[2M+C2H4O2-H]-", "[2M+CH3COO]-": "[2M+C2H4O2-H]-",
    "[2M+Cl]-": "[2M+Cl]-",
}

RESTRICTED_RE = re.compile(
    r"nist|wiley|mzcloud|commercial|proprietary|restricted|all rights reserved",
    re.IGNORECASE,
)

MAX_PEAKS = 64
PEAK_FLOOR = 0.002
MIN_PEAKS = 3
PREC_TOL_DA = 0.05


def norm_adduct(raw: object) -> Optional[str]:
    if not isinstance(raw, str):
        return None
    s = raw.strip()
    if s in ADDUCT_ALIASES:
        return ADDUCT_ALIASES[s]
    s2 = s.replace(" ", "")
    return ADDUCT_ALIASES.get(s2)


def clean_peaks_arr(
    mz_in, it_in, prec_mz: float, is_sqrt: bool = False
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    mz = np.asarray(mz_in, dtype=np.float64)
    it = np.asarray(it_in, dtype=np.float64)
    n = min(len(mz), len(it))
    if n < MIN_PEAKS:
        return None
    mz, it = mz[:n], it[:n]
    ok = np.isfinite(mz) & np.isfinite(it) & (mz > 0.0) & (mz <= prec_mz + 2.0) & (it > 0.0)
    if int(ok.sum()) < MIN_PEAKS:
        return None
    mz, it = mz[ok], it[ok]
    if is_sqrt:
        it = it * it
    mx = float(it.max())
    if mx <= 0.0:
        return None
    it = it / mx
    ok2 = it >= PEAK_FLOOR
    if int(ok2.sum()) < MIN_PEAKS:
        return None
    mz, it = mz[ok2], it[ok2]
    if len(mz) > MAX_PEAKS:
        sel = np.argpartition(-it, MAX_PEAKS)[:MAX_PEAKS]
        mz, it = mz[sel], it[sel]
    o = np.argsort(mz)
    return mz[o].astype(np.float32), it[o].astype(np.float16)


def ce_to_bin(val) -> int:
    """Bucket collision energy into coarse bins: -1=unknown, 0=<15, 1=15-30, 2=30-50, 3=>=50."""
    try:
        if val is None:
            return -1
        if isinstance(val, (list, tuple, np.ndarray)):
            arr = [float(x) for x in val if x is not None and math.isfinite(float(x)) and float(x) >= 0]
            if not arr:
                return -1
            v = float(np.mean(arr))
        elif isinstance(val, str):
            nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", val)]
            if not nums:
                return -1
            v = float(np.mean(nums))
        else:
            v = float(val)
        if not math.isfinite(v) or v < 0:
            return -1
        if v < 15.0:
            return 0
        if v < 30.0:
            return 1
        if v < 50.0:
            return 2
        return 3
    except Exception:
        return -1


def parse_spectraverse_mgf(mgf_path: Path) -> List[dict]:
    """Stream-parse Spectraverse v1.0.3 MGF."""
    t0 = time.time()
    records: List[dict] = []
    dropped_compliance = 0
    in_ions = False
    meta: Dict[str, str] = {}
    mzs: List[float] = []
    its: List[float] = []

    with open(mgf_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s == "BEGIN IONS":
                in_ions = True
                meta = {}
                mzs = []
                its = []
                continue
            if s == "END IONS":
                in_ions = False
                src = meta.get("SOURCE", "")
                if RESTRICTED_RE.search(src) or RESTRICTED_RE.search(meta.get("TITLE", "")):
                    dropped_compliance += 1
                    continue
                ad = norm_adduct(meta.get("ADDUCT", ""))
                smi = meta.get("SMILES", "").strip()
                if not ad or not smi or len(mzs) < MIN_PEAKS:
                    continue
                try:
                    pmz = float(meta.get("PRECURSOR_MZ", "nan"))
                except ValueError:
                    continue
                if not math.isfinite(pmz) or pmz <= 0:
                    continue
                cleaned = clean_peaks_arr(mzs, its, pmz)
                if cleaned is None:
                    continue
                ce_raw = meta.get("COLLISION_ENERGY_1", "")
                if ce_raw in ("", "nan", "NaN"):
                    ce_raw = meta.get("NORMALIZED_COLLISION_ENERGY_1", "")
                records.append(dict(
                    source_bundle="spectraverse_1.0.3",
                    source_lib=f"sv:{src}",
                    smiles=smi,
                    adduct=ad,
                    precursor_mz=pmz,
                    ce_bin=ce_to_bin(ce_raw),
                    instrument=meta.get("INSTRUMENT_TYPE", ""),
                    mzs=cleaned[0],
                    ints=cleaned[1],
                ))
                continue
            if not in_ions:
                continue
            if "=" in s and not s[0].isdigit():
                k, v = s.split("=", 1)
                meta[k.strip()] = v.strip()
            else:
                parts = s.split()
                if len(parts) >= 2:
                    try:
                        mzs.append(float(parts[0]))
                        its.append(float(parts[1]))
                    except ValueError:
                        pass
    print(f"[spectraverse] parsed {len(records):,} clean spectra (dropped_compliance={dropped_compliance}) in {time.time()-t0:.1f}s", flush=True)
    return records


def parse_massbank_msp(msp_path: Path) -> List[dict]:
    """Stream-parse MassBank 2026.11 RIKEN-format MSP with strict compliance filter."""
    t0 = time.time()
    records: List[dict] = []
    dropped_compliance = 0
    meta: Dict[str, str] = {}
    mzs: List[float] = []
    its: List[float] = []
    reading_peaks = False

    def flush():
        nonlocal dropped_compliance
        if not meta:
            return
        comment = meta.get("Comment", "")
        if RESTRICTED_RE.search(comment) or RESTRICTED_RE.search(meta.get("NAME", "")):
            dropped_compliance += 1
            return
        ad = norm_adduct(meta.get("PRECURSORTYPE", ""))
        smi = meta.get("SMILES", "").strip()
        if not ad or not smi or len(mzs) < MIN_PEAKS:
            return
        try:
            pmz = float(meta.get("PRECURSORMZ", "nan"))
        except ValueError:
            return
        if not math.isfinite(pmz) or pmz <= 0:
            return
        cleaned = clean_peaks_arr(mzs, its, pmz)
        if cleaned is None:
            return
        records.append(dict(
            source_bundle="massbank_2026_11",
            source_lib="massbank_2026_11",
            smiles=smi,
            adduct=ad,
            precursor_mz=pmz,
            ce_bin=ce_to_bin(meta.get("COLLISIONENERGY", "")),
            instrument=meta.get("INSTRUMENTTYPE", ""),
            mzs=cleaned[0],
            ints=cleaned[1],
        ))

    with open(msp_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s:
                if meta:
                    flush()
                    meta = {}
                    mzs = []
                    its = []
                    reading_peaks = False
                continue
            if not reading_peaks:
                if ":" in s:
                    k, v = s.split(":", 1)
                    ku = k.strip()
                    meta[ku] = v.strip()
                    if ku.lower() == "num peaks":
                        reading_peaks = True
            else:
                parts = s.split()
                if len(parts) >= 2:
                    try:
                        mzs.append(float(parts[0]))
                        its.append(float(parts[1]))
                    except ValueError:
                        pass
        if meta:
            flush()
    print(f"[massbank_2026_11] parsed {len(records):,} clean spectra (dropped_compliance={dropped_compliance}) in {time.time()-t0:.1f}s", flush=True)
    return records


def load_gnps_cc0(path: Path) -> List[dict]:
    t0 = time.time()
    df = pd.read_parquet(path)
    records: List[dict] = []
    dropped_compliance = 0
    for r in df.itertuples(index=False):
        lib = str(r.library or "")
        sid = str(r.spectrum_id or "")
        if RESTRICTED_RE.search(lib) or RESTRICTED_RE.search(sid):
            dropped_compliance += 1
            continue
        ad = norm_adduct(r.adduct)
        smi = str(r.normalized_smiles or "").strip()
        pmz = float(r.precursor_mz) if r.precursor_mz is not None else float("nan")
        if not ad or not smi or not math.isfinite(pmz) or pmz <= 0:
            continue
        cleaned = clean_peaks_arr(r.ms2_mzs, r.ms2_normalized_intensities, pmz)
        if cleaned is None:
            continue
        records.append(dict(
            source_bundle="gnps_cc0",
            source_lib=f"gnps_cc0:{lib}",
            smiles=smi,
            adduct=ad,
            precursor_mz=pmz,
            ce_bin=ce_to_bin(r.collision_energy_ev),
            instrument=str(r.instrument_type or ""),
            mzs=cleaned[0],
            ints=cleaned[1],
        ))
    print(f"[gnps_cc0] loaded {len(records):,} clean spectra (dropped_compliance={dropped_compliance}) in {time.time()-t0:.1f}s", flush=True)
    return records


def load_open_msms(path: Path) -> List[dict]:
    t0 = time.time()
    df = pd.read_parquet(path)
    records: List[dict] = []
    dropped_compliance = 0
    for r in df.itertuples(index=False):
        src = str(r.source or "")
        lib = str(r.library or "")
        lic = str(r.licence or "")
        if RESTRICTED_RE.search(src) or RESTRICTED_RE.search(lib) or RESTRICTED_RE.search(lic):
            dropped_compliance += 1
            continue
        ad = norm_adduct(r.adduct)
        smi = str(r.smiles or "").strip()
        pmz = float(r.precursor_mz) if r.precursor_mz is not None else float("nan")
        if not ad or not smi or not math.isfinite(pmz) or pmz <= 0:
            continue
        cleaned = clean_peaks_arr(r.ms2_mzs, r.ms2_normalized_intensities, pmz)
        if cleaned is None:
            continue
        records.append(dict(
            source_bundle="open_msms",
            source_lib=f"open_msms:{src}:{lib}",
            smiles=smi,
            adduct=ad,
            precursor_mz=pmz,
            ce_bin=ce_to_bin(r.collision_energy_ev),
            instrument=str(r.instrument_type or ""),
            mzs=cleaned[0],
            ints=cleaned[1],
        ))
    print(f"[open_msms] loaded {len(records):,} clean spectra (dropped_compliance={dropped_compliance}) in {time.time()-t0:.1f}s", flush=True)
    return records


def load_zenodo_novel(path: Path) -> List[dict]:
    t0 = time.time()
    df = pd.read_parquet(path)
    records: List[dict] = []
    dropped_compliance = 0
    for r in df.itertuples(index=False):
        src = str(r.source or "")
        rid = str(r.source_record_id or "")
        if RESTRICTED_RE.search(src) or RESTRICTED_RE.search(rid):
            dropped_compliance += 1
            continue
        ad = norm_adduct(r.adduct)
        smi = str(r.smiles or "").strip()
        pmz = float(r.precursor_mz) if r.precursor_mz is not None else float("nan")
        if not ad or not smi or not math.isfinite(pmz) or pmz <= 0:
            continue
        cleaned = clean_peaks_arr(r.mzs, r.intensities, pmz)
        if cleaned is None:
            continue
        records.append(dict(
            source_bundle="zenodo_novel",
            source_lib=f"zenodo_novel:{src}",
            smiles=smi,
            adduct=ad,
            precursor_mz=pmz,
            ce_bin=-1,
            instrument="",
            mzs=cleaned[0],
            ints=cleaned[1],
        ))
    print(f"[zenodo_novel] loaded {len(records):,} clean spectra (dropped_compliance={dropped_compliance}) in {time.time()-t0:.1f}s", flush=True)
    return records


def load_taeyangg4(dir_path: Path) -> List[dict]:
    t0 = time.time()
    meta = pd.read_parquet(dir_path / "ext_meta.parquet")
    ext_mz = np.load(dir_path / "ext_mz.npy", mmap_mode="r")
    ext_in = np.load(dir_path / "ext_in.npy", mmap_mode="r")
    records: List[dict] = []
    dropped_compliance = 0
    for idx, r in enumerate(meta.itertuples(index=False)):
        lib = str(r.source_library or "")
        lic = str(r.licence or "")
        if RESTRICTED_RE.search(lib) or RESTRICTED_RE.search(lic):
            dropped_compliance += 1
            continue
        ad = norm_adduct(r.adduct)
        smi = str(r.normalized_smiles or "").strip()
        pmz = float(r.precursor_mz) if r.precursor_mz is not None else float("nan")
        if not ad or not smi or not math.isfinite(pmz) or pmz <= 0:
            continue
        mz_row = ext_mz[idx]
        in_row = ext_in[idx]
        nz = mz_row > 0
        if int(nz.sum()) < MIN_PEAKS:
            continue
        # NOTE: taeyangg4 stores sqrt(intensity/max) per BUILD.json!
        cleaned = clean_peaks_arr(mz_row[nz], in_row[nz], pmz, is_sqrt=True)
        if cleaned is None:
            continue
        records.append(dict(
            source_bundle="taeyangg4",
            source_lib=f"taeyangg4:{lib}",
            smiles=smi,
            adduct=ad,
            precursor_mz=pmz,
            ce_bin=-1,
            instrument=str(r.instrument_type or ""),
            mzs=cleaned[0],
            ints=cleaned[1],
        ))
    print(f"[taeyangg4] loaded {len(records):,} clean spectra (dropped_compliance={dropped_compliance}) in {time.time()-t0:.1f}s", flush=True)
    return records


def load_samartalwar(path: Path) -> List[dict]:
    t0 = time.time()
    df = pd.read_parquet(path)
    records: List[dict] = []
    dropped_compliance = 0
    for r in df.itertuples(index=False):
        if bool(getattr(r, "is_casmi_subset", False)):
            continue
        src = str(r.source or "")
        lic = str(r.license or "")
        cpr = str(r.copyright or "")
        if RESTRICTED_RE.search(src) or RESTRICTED_RE.search(lic) or RESTRICTED_RE.search(cpr):
            dropped_compliance += 1
            continue
        ad = norm_adduct(r.adduct)
        smi = str(r.smiles or "").strip()
        pmz = float(r.precursor_mz) if r.precursor_mz is not None else float("nan")
        if not ad or not smi or not math.isfinite(pmz) or pmz <= 0:
            continue
        cleaned = clean_peaks_arr(r.mzs, r.intensities, pmz)
        if cleaned is None:
            continue
        records.append(dict(
            source_bundle="samartalwar_mb",
            source_lib=f"samartalwar:{r.source_institution or src}",
            smiles=smi,
            adduct=ad,
            precursor_mz=pmz,
            ce_bin=ce_to_bin(r.collision_energy),
            instrument=str(r.instrument_type or ""),
            mzs=cleaned[0],
            ints=cleaned[1],
        ))
    print(f"[samartalwar_mb] loaded {len(records):,} clean spectra (dropped_compliance={dropped_compliance}) in {time.time()-t0:.1f}s", flush=True)
    return records


_TAUT_ENUM = None


class _CanonTimeout(Exception):
    pass


def _alarm_handler(signum, frame):
    raise _CanonTimeout()


def _init_canon_worker():
    global _TAUT_ENUM
    RDLogger.DisableLog("rdApp.*")
    _TAUT_ENUM = rdMolStandardize.TautomerEnumerator()
    signal.signal(signal.SIGALRM, _alarm_handler)


def _canon_one_safe(smi: str) -> Tuple[Optional[str], Optional[str], float, str]:
    """Exact RDKit 2026.03.3 metric canonicalization + mass/formula with 2s timeout guard.

    Drops giant polymers (>1800 Da / >130 heavy atoms / >400 chars) which are outside CASMI26
    mass range (157-1159 Da) and can hang RDKit's TautomerEnumerator indefinitely.
    """
    if not isinstance(smi, str) or not smi or len(smi) > 400:
        return (None, None, float("nan"), "")
    try:
        mol = Chem.MolFromSmiles(smi)
        if mol is None or mol.GetNumHeavyAtoms() > 130:
            return (None, None, float("nan"), "")
        mass = float(Descriptors.ExactMolWt(mol))
        if not math.isfinite(mass) or mass < 20.0 or mass > 1800.0:
            return (None, None, float("nan"), "")
        Chem.RemoveStereochemistry(mol)
        signal.alarm(2)
        try:
            cmol = _TAUT_ENUM.Canonicalize(mol)
        except _CanonTimeout:
            # Fallback to stereo-stripped InChIKey14 if tautomer enumeration times out (>2s)
            cmol = mol
        finally:
            signal.alarm(0)
        ik = Chem.MolToInchiKey(cmol)
        if not ik or len(ik) < 14:
            return (None, None, float("nan"), "")
        csmi = Chem.MolToSmiles(cmol, canonical=True)
        form = rdMolDescriptors.CalcMolFormula(cmol)
        return (ik[:14], csmi, float(Descriptors.ExactMolWt(cmol)), form)
    except Exception:
        signal.alarm(0)
        return (None, None, float("nan"), "")


def _canon_chunk_worker(chunk: List[str]) -> List[Tuple[Optional[str], Optional[str], float, str]]:
    return [_canon_one_safe(s) for s in chunk]


def canonicalize_all_safe(smiles_list: List[str], n_workers: int = 64) -> List[Tuple[Optional[str], Optional[str], float, str]]:
    n = len(smiles_list)
    chunksize = 256
    chunks = [smiles_list[i : i + chunksize] for i in range(0, n, chunksize)]
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=n_workers, initializer=_init_canon_worker) as pool:
        res = pool.map(_canon_chunk_worker, chunks)
    out: List[Tuple[Optional[str], Optional[str], float, str]] = []
    for c in res:
        out.extend(c)
    return out


def _load_one_source(name: str) -> Tuple[str, List[dict]]:
    if name == "gnps_cc0":
        return name, load_gnps_cc0(RAW_DIR / "gnps_cc0/gnps_cc0_trainschema.parquet")
    if name == "open_msms":
        return name, load_open_msms(RAW_DIR / "open_msms/public_spectra.parquet")
    if name == "zenodo_novel":
        return name, load_zenodo_novel(RAW_DIR / "zenodo_novel/novel.parquet")
    if name == "spectraverse_1.0.3":
        return name, parse_spectraverse_mgf(RAW_DIR / "spectraverse/spectraverse-1.0.3.mgf")
    if name == "massbank_2026_11":
        return name, parse_massbank_msp(RAW_DIR / "massbank_2026_11/MassBank_RIKENformat.msp")
    if name == "taeyangg4":
        return name, load_taeyangg4(Path("/workspace/casmi26/external/kaggle_assets/taeyangg4_casmi26-extlib-gnps-full"))
    if name == "samartalwar_mb":
        return name, load_samartalwar(Path("/workspace/casmi26/external/kaggle_assets/samartalwar_casmi-2026-spectral-library-massbankharmonized/spectra.parquet"))
    raise ValueError(name)


def spec_fingerprint(mzs: np.ndarray, ints: np.ndarray) -> Tuple[int, int, int]:
    """Coarse top-3 peak m/z signature (0.05 Da bins) to collapse exact duplicate spectra."""
    order = np.argsort(-ints.astype(np.float32))[:3]
    top_bins = sorted(int(round(float(mzs[i]) * 20.0)) for i in order)
    while len(top_bins) < 3:
        top_bins.append(0)
    return (top_bins[0], top_bins[1], top_bins[2])


def main() -> None:
    t_all = time.time()
    print("=== Building ExtLib-Mega-Clean (All-Polarity, 100% NIST-Free) ===", flush=True)

    # 1. Load all 7 clean open sources IN PARALLEL
    source_names = [
        "gnps_cc0", "open_msms", "zenodo_novel", "spectraverse_1.0.3",
        "massbank_2026_11", "taeyangg4", "samartalwar_mb",
    ]
    all_recs: List[dict] = []
    source_raw_counts: Dict[str, int] = {}
    with ProcessPoolExecutor(max_workers=7) as ex:
        for name, recs in ex.map(_load_one_source, source_names):
            source_raw_counts[name] = len(recs)
            all_recs.extend(recs)
    print(f"Total parsed clean spectra across 7 sources: {len(all_recs):,} ({time.time()-t_all:.1f}s)", flush=True)

    # 2. Canonicalize ALL unique SMILES with exact RDKit 2026.03.3 metric canonicalizer (+2s timeout guard)
    t1 = time.time()
    uniq_smi = sorted({r["smiles"] for r in all_recs})
    print(f"Canonicalizing {len(uniq_smi):,} unique SMILES across 64 CPU workers...", flush=True)
    canon_res = canonicalize_all_safe(uniq_smi, n_workers=64)
    smi_map: Dict[str, Tuple[str, str, float, str]] = {}
    for smi, (ik14, csmi, mass, form) in zip(uniq_smi, canon_res):
        if ik14 is not None and csmi is not None and math.isfinite(mass) and mass > 20.0:
            smi_map[smi] = (ik14, csmi, mass, form)
    print(f"Canonicalized {len(smi_map):,}/{len(uniq_smi):,} valid SMILES in {time.time()-t1:.1f}s", flush=True)

    # 3. Precursor m/z consistency validation + deduplication
    # Priority order: keep richer / more authoritative metadata first
    t2 = time.time()
    kept_pre_dedup = 0
    dropped_smiles = 0
    dropped_prec = 0
    dedup_seen: Dict[Tuple[str, str, int, Tuple[int, int, int]], dict] = {}
    # Also cap at most 4 distinct spectra per (canon_ik14, adduct, ce_bin) by peak count
    bucket_counts: Dict[Tuple[str, str, int], List[Tuple[int, Tuple[str, str, int, Tuple[int, int, int]]]]] = {}

    for r in all_recs:
        info = smi_map.get(r["smiles"])
        if info is None:
            dropped_smiles += 1
            continue
        ik14, csmi, exact_mass, formula = info
        ad = r["adduct"]
        n_m, z_abs, delta, pol = CANON_ADDUCTS[ad]
        theo_pmz = (n_m * exact_mass + delta) / z_abs
        if abs(r["precursor_mz"] - theo_pmz) > max(PREC_TOL_DA, theo_pmz * 50e-6):
            dropped_prec += 1
            continue
        kept_pre_dedup += 1
        fp_sig = spec_fingerprint(r["mzs"], r["ints"])
        dkey = (ik14, ad, r["ce_bin"], fp_sig)
        n_pk = len(r["mzs"])
        prev = dedup_seen.get(dkey)
        if prev is None or n_pk > len(prev["mzs"]):
            r["canon_ik14"] = ik14
            r["canon_smiles"] = csmi
            r["exact_mass"] = exact_mass
            r["formula"] = formula
            r["polarity"] = pol
            r["theo_precursor_mz"] = theo_pmz
            dedup_seen[dkey] = r

    # Cap per (canon_ik14, adduct, ce_bin) at 4 richest spectra to keep library ultra-compact & balanced
    by_bucket: Dict[Tuple[str, str, int], List[dict]] = {}
    for r in dedup_seen.values():
        bkey = (r["canon_ik14"], r["adduct"], r["ce_bin"])
        by_bucket.setdefault(bkey, []).append(r)

    final_recs: List[dict] = []
    for bkey, items in by_bucket.items():
        if len(items) > 4:
            items.sort(key=lambda x: len(x["mzs"]), reverse=True)
            items = items[:4]
        final_recs.extend(items)

    print(
        f"Validated {kept_pre_dedup:,} (dropped_smiles={dropped_smiles:,}, dropped_prec_err={dropped_prec:,}) "
        f"-> after dedup & bucket cap: {len(final_recs):,} spectra in {time.time()-t2:.1f}s",
        flush=True,
    )

    # 4. Cross-reference against train.parquet & taeyangg4
    t3 = time.time()
    tr = pd.read_parquet(
        "/workspace/casmi26/data/train_meta_canon.parquet",
        columns=["canon_ik14", "adduct", "ionization_mode", "ingest_lib"],
    )
    train_ik14 = set(tr["canon_ik14"].dropna().astype(str))
    train_pairs = set(zip(tr["canon_ik14"].astype(str), tr["adduct"].astype(str)))
    train_neg_ik14 = set(tr.loc[tr["ionization_mode"] == "negative", "canon_ik14"].dropna().astype(str))

    # Canonicalize taeyangg4 keys for exact apples-to-apples comparison
    t4_meta = pd.read_parquet(
        "/workspace/casmi26/external/kaggle_assets/taeyangg4_casmi26-extlib-gnps-full/ext_meta.parquet",
        columns=["normalized_smiles", "ionization_mode", "source_library"],
    )
    t4_ik14 = {smi_map[s][0] for s in t4_meta["normalized_smiles"].dropna().astype(str) if s in smi_map}
    t4_neg_ik14 = {
        smi_map[s][0]
        for s in t4_meta.loc[t4_meta["ionization_mode"] == "negative", "normalized_smiles"].dropna().astype(str)
        if s in smi_map
    }
    print(
        f"Reference sets: train_ik14={len(train_ik14):,} (neg={len(train_neg_ik14):,}), "
        f"taeyangg4_ik14={len(t4_ik14):,} (neg={len(t4_neg_ik14):,}) ({time.time()-t3:.1f}s)",
        flush=True,
    )

    # 5. Sort by (polarity, exact_mass, canon_ik14) for blazing-fast binary search
    final_recs.sort(key=lambda r: (r["polarity"], r["exact_mass"], r["canon_ik14"], r["adduct"]))

    n_final = len(final_recs)
    offsets = np.zeros(n_final + 1, dtype=np.int64)
    total_peaks = sum(len(r["mzs"]) for r in final_recs)
    all_mz = np.empty(total_peaks, dtype=np.float32)
    all_it = np.empty(total_peaks, dtype=np.float16)

    pos = 0
    rows_meta = []
    for i, r in enumerate(final_recs):
        k = len(r["mzs"])
        all_mz[pos : pos + k] = r["mzs"]
        all_it[pos : pos + k] = r["ints"]
        pos += k
        offsets[i + 1] = pos
        ik = r["canon_ik14"]
        ad = r["adduct"]
        rows_meta.append((
            ik,
            r["canon_smiles"],
            r["formula"],
            r["exact_mass"],
            r["theo_precursor_mz"],
            r["precursor_mz"],
            ad,
            int(r["polarity"]),
            int(r["ce_bin"]),
            k,
            r["source_bundle"],
            r["source_lib"],
            r["instrument"],
            ik in train_ik14,
            (ik, ad) in train_pairs,
            ik in t4_ik14,
        ))

    meta_df = pd.DataFrame(
        rows_meta,
        columns=[
            "canon_ik14", "canon_smiles", "formula", "exact_mass", "theo_precursor_mz",
            "precursor_mz", "adduct", "polarity", "ce_bin", "num_peaks",
            "source_bundle", "source_lib", "instrument",
            "in_train_ik14", "in_train_pair", "in_taeyangg4_ik14",
        ],
    )
    meta_df["exact_mass"] = meta_df["exact_mass"].astype(np.float64)
    meta_df["theo_precursor_mz"] = meta_df["theo_precursor_mz"].astype(np.float32)
    meta_df["precursor_mz"] = meta_df["precursor_mz"].astype(np.float32)
    meta_df["polarity"] = meta_df["polarity"].astype(np.int8)
    meta_df["ce_bin"] = meta_df["ce_bin"].astype(np.int8)
    meta_df["num_peaks"] = meta_df["num_peaks"].astype(np.int16)

    # Save ultra-fast CSR index + metadata parquet
    meta_path = OUT_DIR / "extlib_mega_meta.parquet"
    npz_path = OUT_DIR / "extlib_mega_index.npz"
    meta_df.to_parquet(meta_path, index=False, compression="zstd")
    np.savez_compressed(
        npz_path,
        off=offsets,
        mz=all_mz,
        it=all_it,
        exact_mass=meta_df["exact_mass"].to_numpy(dtype=np.float64),
        precursor_mz=meta_df["precursor_mz"].to_numpy(dtype=np.float32),
        polarity=meta_df["polarity"].to_numpy(dtype=np.int8),
    )

    # Save compact unified parquet (with mzs/ints float32 lists) + novel-only parquet
    # Use PyArrow Fixed/ListArray directly from CSR buffers (super fast & low RAM!)
    t4 = time.time()
    pa_off = pa.array(offsets, type=pa.int64())
    pa_mzs = pa.LargeListArray.from_arrays(pa_off, pa.array(all_mz, type=pa.float32()))
    pa_its = pa.LargeListArray.from_arrays(pa_off, pa.array(all_it.astype(np.float32), type=pa.float32()))
    tbl = pa.Table.from_pandas(meta_df, preserve_index=False)
    tbl = tbl.append_column("ms2_mzs", pa_mzs).append_column("ms2_intensities", pa_its)
    clean_pq = OUT_DIR / "extlib_mega_clean.parquet"
    pq.write_table(tbl, clean_pq, compression="zstd", compression_level=6)

    # Novel-only subset (NOT in_train_pair: novel structures + novel adduct/polarity pairs not in train)
    novel_mask = pa.array(~meta_df["in_train_pair"].to_numpy())
    novel_tbl = tbl.filter(novel_mask)
    novel_pq = OUT_DIR / "extlib_mega_novel.parquet"
    pq.write_table(novel_tbl, novel_pq, compression="zstd", compression_level=6)
    print(f"Wrote parquet & CSR artifacts in {time.time()-t4:.1f}s", flush=True)

    # 6. Compute full exact statistics
    uniq_all = set(meta_df["canon_ik14"])
    uniq_pos = set(meta_df.loc[meta_df["polarity"] == 1, "canon_ik14"])
    uniq_neg = set(meta_df.loc[meta_df["polarity"] == -1, "canon_ik14"])
    novel_vs_train = uniq_all - train_ik14
    novel_vs_train_and_t4 = uniq_all - train_ik14 - t4_ik14
    novel_neg_vs_train = uniq_neg - train_neg_ik14
    novel_neg_vs_train_and_t4 = uniq_neg - train_neg_ik14 - t4_neg_ik14

    stats = dict(
        total_spectra=int(n_final),
        total_peaks=int(total_peaks),
        avg_peaks=round(total_peaks / max(1, n_final), 2),
        unique_canon_ik14=len(uniq_all),
        pos_spectra=int((meta_df["polarity"] == 1).sum()),
        neg_spectra=int((meta_df["polarity"] == -1).sum()),
        pos_unique_ik14=len(uniq_pos),
        neg_unique_ik14=len(uniq_neg),
        novel_ik14_not_in_train=len(novel_vs_train),
        novel_ik14_not_in_train_and_not_in_taeyangg4=len(novel_vs_train_and_t4),
        novel_neg_ik14_not_in_train_neg=len(novel_neg_vs_train),
        novel_neg_ik14_not_in_train_neg_and_not_in_taeyangg4_neg=len(novel_neg_vs_train_and_t4),
        novel_pair_spectra=int((~meta_df["in_train_pair"]).sum()),
        novel_pair_pos_spectra=int(((~meta_df["in_train_pair"]) & (meta_df["polarity"] == 1)).sum()),
        novel_pair_neg_spectra=int(((~meta_df["in_train_pair"]) & (meta_df["polarity"] == -1)).sum()),
        by_adduct=meta_df["adduct"].value_counts().to_dict(),
        by_source_bundle=meta_df["source_bundle"].value_counts().to_dict(),
        source_raw_counts=source_raw_counts,
        file_sizes_mb={
            "extlib_mega_meta.parquet": round(meta_path.stat().st_size / 1e6, 2),
            "extlib_mega_index.npz": round(npz_path.stat().st_size / 1e6, 2),
            "extlib_mega_clean.parquet": round(clean_pq.stat().st_size / 1e6, 2),
            "extlib_mega_novel.parquet": round(novel_pq.stat().st_size / 1e6, 2),
        },
        compliance_nist_rows=0,
        elapsed_seconds=round(time.time() - t_all, 1),
    )
    (OUT_DIR / "build_stats.json").write_text(json.dumps(stats, indent=2))
    print("\n=== BUILD STATS ===")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
