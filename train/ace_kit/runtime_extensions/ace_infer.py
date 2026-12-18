#!/usr/bin/env python3
"""Team Ace Standalone Inference Module for CASMI 2026 (CPU / Single-GPU / 2xT4).

Provides exact training-parity 1-fold to K-fold ensemble inference for:
  - Upgrade A: All-Polarity timsTOF-Adapted GLACIER-PosNeg (`glacier_posneg_fold*.pt`)
      * Covers ALL 10 CASMI26 adducts (4 negative, Na/K, 4 positive) via native
        `ms_pred.common.ion2onehot_pos` rows (NO positive-only gate, NO H1N1 proxy hack!).
      * Exact -0.00054858 Da electron-mass fix on positive timsTOF spectra.
      * 35x faster NumPy `_fast_random_walk_pe` + single-pass Graphormer featurization
        shared across all folds + automatic 2-GPU subprocess sharding on Kaggle 2xT4.
  - Upgrade B: Spec2FP-Pro Multi-Spectrum Exact-Mass-Defect Peak Transformer (`spec2fp_pro_fold*.pt`)
      * Exact `pack_spectra.py` preprocessing + -0.00054858 Da positive timsTOF fix.
      * Exact 8,359-bit multi-paradigm RDKit fingerprints (Morgan r2 4096 + r3 2048
        + RDKit path6 2048 + MACCS 167) + 27-d formula features (shared cache via
        `featurize_candidates_8359`).
      * Per-fold exact Bernoulli LL + per-fold contrastive cosine averaged across folds.
      * Runs in <15s on a single Tesla T4 (400 test molecules x top-25 candidates).
  - Upgrade B2: DreaMS-FP-Pro Pretrained GeMS DreaMS Backbone (`dreams_fp_pro_fold*.pt`)
      * Pure-PyTorch `DreaMSBackbone` + `DreaMSFPPro` (0 external `dreams`/`msml` deps,
        PyTorch <2.4 `RMSNorm` fallback, FP32 Fourier features + FP16 T4 autocast,
        exact O(B*L^2) Graphormer attention bias, -0.00054858 Da positive timsTOF fix).
      * Reuses the 8,359-bit RDKit FP + 27-d formula feature cache from `Spec2FP-Pro`
        (zero duplicate RDKit work!).
      * Returns both `d_cos` (contrastive cosine, primary diversity signal) and `d_ll`.
  - Upgrade D: All-Polarity timsTOF-Adapted ICEBERG 2.1-PosNeg (`iceberg_inten_posneg_fold*.pt`)
      * Covers ALL 10 CASMI26 adducts (4 negative, Na/K, 4 positive) via native
        `ms_pred.common.ion2onehot_pos` rows + -0.00054858 Da positive timsTOF fix.
      * Uses frozen `gen.pt` (`FragGNN`) + block-diagonal `fast_random_walk_pe` + zero-sync
        DGL ops + pure-tensor batched `run_frozen_gen_from_roots` (2.1x faster than standard
        `ice_runner.py` AND shares DAG generation across all loaded `IntenGNN` folds!).
      * Exact spectral similarity (`0.70 * entropy + 0.30 * cosine`, 0.01 Da / 20 ppm)
        aggregated across all spectra of each molecule, with 2xT4 subprocess sharding.
  - Upgrade E: Upstream Recall Rescue (`run_upstream_recall_rescue`)
      * Collects wider upstream pools already on disk (`e004_candidate_inputs.json`,
        `p5tail_e1.json`, `vt_lists.json`, `analog_cands.json`, `outsider_neural_features.parquet`),
        deduplicated by RDKit canonical `ik14` (<=250/mol) with exact timsTOF neutral-mass check.
      * Jointly scores `(top-25 U wider pool)` with shared-FP `Spec2FP-Pro` + `DreaMS-FP-Pro`,
        hard-skips Class-1 anchors (`lib_max >= 0.80` or ExtLib Rank-1 hit), hard-locks
        Ranks 1-5, and rescues up to 4 high-confidence outsiders into tail Ranks 16-25.
  - Upgrade F: IsomerCross-Pro Bi-Directional Physics Cross-Attention Reranker (`isomercross_pro_fold*.pt`)
      * Standalone pure-PyTorch ~21.5M-param 4-layer Graph Transformer + 4-layer Spectrum
        Transformer + 3-layer Bi-Directional Cross-Attention with fast O(N) RDKit 1/2-bond
        DFS cleavage physics RBF matching + Morgan r=2 2048 + MACCS 167 substructure head.
      * Exact -0.00054858 Da positive timsTOF fix, multi-spectrum chunking (S <= 6 per chunk),
        FP16 T4 autocast (~9s for 400x25), strict=True fold loading, and clean raw/z-score
        averaging across all discovered fold0..fold4 checkpoints.
  - Upgrade G: All-Polarity FIORA-PosNeg Bond-Cleavage Edge-Attention GNN (`fiora_posneg_fold*.pt`)
      * Standalone pure-PyTorch 12.15M-param 8-layer Hybrid Edge-Attention GNN + FiLM +
        global SPD attention + subgraph/Stevenson charge-affinity pooling + 3-layer Cleavage
        Competition Transformer predicting 22 atom-gated exact-mass ion channels across
        K <= 192 bitmask bond cleavages (all 10+ CASMI26 adducts, zero PyG/DGL deps).
      * Exact -0.00054858 Da positive timsTOF fix, 3-mDa single-linkage coalescing, exact
        +/-15 ppm / +/-0.015 Da weighted sqrt-cosine + exact spectral entropy similarity
        (hybrid = 0.5*ent + 0.5*cos), shared candidate featurization cache across all folds,
        FP16 T4 autocast, and 2xT4 subprocess sharding with budget_s & partial flush.

Can be imported directly (locally for CV & inside Kaggle notebooks) OR invoked as an
isolated subprocess CLI (`python ace_infer.py --mode glacier|iceberg|fiora ...`) so `ms_pred`/`dgl`
shims never pollute the notebook process.
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import functools
import gc
import glob
import importlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import types
import warnings
from collections import OrderedDict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ==============================================================================
# Shared Physical & Preprocessing Constants (100% Parity with Training Scripts)
# ==============================================================================
ELECTRON_MASS = 0.000548579909
MAX_PEAKS = 128
PRECURSOR_MZ_MARGIN = 2.0
REL_INT_FLOOR = 1e-4

FP_TOTAL_BITS = 8359
FP_PACKED_BYTES = 1045

FP_10226_BITS = 10226
FP_10226_BYTES = 1279
FP_10226_BITORDER = "big"

DEFAULT_MODEL_DIR = "/kaggle/input/casmi26-ace-models"

# All 10 CASMI 2026 adducts (+ aliases) -> native ms_pred.common.ion2onehot_pos keys
GLACIER_ADDUCT_MAP: dict[str, str] = {
    # Negative mode (rows 9, 10, 11, 12)
    "[M-H]-": "[M-H]-",
    "[M-H]1-": "[M-H]-",
    "M-H": "[M-H]-",
    "[M+Cl]-": "[M+Cl]-",
    "[M+Cl]1-": "[M+Cl]-",
    "[M-H2O-H]-": "[M-H2O-H]-",
    "[M-H-H2O]-": "[M-H2O-H]-",
    "[M-H2O-H]1-": "[M-H2O-H]-",
    "[M+CHO2]-": "[M+CHO2]-",
    "[M+CH2O2-H]-": "[M+CHO2]-",
    "[M+CH2O2-H]1-": "[M+CHO2]-",
    "[M+FA-H]-": "[M+CHO2]-",
    "[M+HCOO]-": "[M+CHO2]-",
    "[M+HCOOH-H]-": "[M+CHO2]-",
    # Sodiated / Potassiated (rows 1, 2)
    "[M+Na]+": "[M+Na]+",
    "[M+Na]1+": "[M+Na]+",
    "[M+K]+": "[M+K]+",
    "[M+K]1+": "[M+K]+",
    # Positive mode (rows 0, 3, 4, 6)
    "[M+H]+": "[M+H]+",
    "[M+H]1+": "[M+H]+",
    "[M+NH4]+": "[M+NH4]+",
    "[M+NH4]1+": "[M+NH4]+",
    "[M+H4N]+": "[M+NH4]+",
    "[M-H2O+H]+": "[M-H2O+H]+",
    "[M+H-H2O]+": "[M-H2O+H]+",
    "[M-H2O+H]1+": "[M-H2O+H]+",
    "[M-2H2O+H]+": "[M-H4O2+H]+",
    "[M-H4O2+H]+": "[M-H4O2+H]+",
    "[M+H-2H2O]+": "[M-H4O2+H]+",
}
GLACIER_NEG_ADDUCTS = frozenset({"[M-H]-", "[M+Cl]-", "[M-H2O-H]-", "[M+CHO2]-"})
GLACIER_NA_ADDUCTS = frozenset({"[M+Na]+", "[M+K]+"})
GLACIER_SUM_CE = (20.0, 40.0, 60.0)

# Spec2FP-Pro canonical adduct vocabulary (47 entries, exact parity with pack_spectra.py)
CANONICAL_ADDUCTS: list[str] = [
    "<UNK>",             # 0
    "[M+H]+",            # 1
    "[M-H]-",            # 2
    "[M+NH4]+",          # 3
    "[M+Na]+",           # 4
    "[M+K]+",            # 5
    "[M-H2O+H]+",        # 6
    "[M-2H2O+H]+",       # 7
    "[M+CH2O2-H]-",      # 8
    "[M+Cl]-",           # 9
    "[M-H2O-H]-",        # 10
    "[2M+Na]+",          # 11
    "[2M+H]+",           # 12
    "[2M-H]-",           # 13
    "[M]+",              # 14
    "[M+C2H4O2-H]-",     # 15
    "[M+2H]2+",          # 16
    "[2M+Na-2H]-",       # 17
    "[2M+CH2O2-H]-",     # 18
    "[M-H2O]+",          # 19
    "[M-2H]-",           # 20
    "[2M+NH4]+",         # 21
    "[M]-",              # 22
    "[2M+C2H4O2-H]-",    # 23
    "[M+C2H4N]+",        # 24
    "[M+3H]3+",          # 25
    "[M+2Na-H]+",        # 26
    "[2M+K]+",           # 27
    "[M+Ca]2+",          # 28
    "[M+CH5O]+",         # 29
    "[M-H2N]+",          # 30
    "[M-CH3]-",          # 31
    "[M-2H]2-",          # 32
    "[2M+Ca]2+",         # 33
    "[M+K-2H]-",         # 34
    "[M+Br]-",           # 35
    "[M+C2F3O2]-",       # 36
    "[M+C2H3NNa]+",      # 37
    "[M+Na-2H]-",        # 38
    "[M+H-O3S]+",        # 39
    "[M-H5O3]+",         # 40
    "[2M-HO]+",          # 41
    "[3M+Na]+",          # 42
    "[2M-H3O2]+",        # 43
    "[M+Ca-H]+",         # 44
    "[3M-H]-",           # 45
    "[M+Li]+",           # 46
]
ADDUCT_TO_ID: dict[str, int] = {a: i for i, a in enumerate(CANONICAL_ADDUCTS)}

ADDUCT_ALIASES: dict[str, str] = {
    "M+H": "[M+H]+",
    "[M+H]": "[M+H]+",
    "[M+H]1+": "[M+H]+",
    "M+H+": "[M+H]+",
    "M-H": "[M-H]-",
    "[M-H]": "[M-H]-",
    "[M-H]1-": "[M-H]-",
    "M-H-": "[M-H]-",
    "M+NH4": "[M+NH4]+",
    "[M+NH4]1+": "[M+NH4]+",
    "[M+H4N]+": "[M+NH4]+",
    "M+Na": "[M+Na]+",
    "[M+Na]1+": "[M+Na]+",
    "M+K": "[M+K]+",
    "[M+K]1+": "[M+K]+",
    "M+Cl": "[M+Cl]-",
    "[M+Cl]1-": "[M+Cl]-",
    "M+Br": "[M+Br]-",
    "[M+Br]1-": "[M+Br]-",
    "M+Li": "[M+Li]+",
    "[M+Li]1+": "[M+Li]+",
    "[M+H-H2O]+": "[M-H2O+H]+",
    "M+H-H2O": "[M-H2O+H]+",
    "M-H2O+H": "[M-H2O+H]+",
    "[M-H2O+H]1+": "[M-H2O+H]+",
    "[M+H-H2O]1+": "[M-H2O+H]+",
    "[M-HO]+": "[M-H2O+H]+",
    "[M+H-2H2O]+": "[M-2H2O+H]+",
    "M+H-2H2O": "[M-2H2O+H]+",
    "M-2H2O+H": "[M-2H2O+H]+",
    "[M-H4O2+H]+": "[M-2H2O+H]+",
    "[M-H3O2]+": "[M-2H2O+H]+",
    "[M-H-H2O]-": "[M-H2O-H]-",
    "M-H-H2O": "[M-H2O-H]-",
    "M-H2O-H": "[M-H2O-H]-",
    "[M-H2O-H]1-": "[M-H2O-H]-",
    "[M+H-3H2O]+": "[M-H5O3]+",
    "[M-3H2O+H]+": "[M-H5O3]+",
    "[M+FA-H]-": "[M+CH2O2-H]-",
    "M+FA-H": "[M+CH2O2-H]-",
    "[M+HCOO]-": "[M+CH2O2-H]-",
    "M+HCOO": "[M+CH2O2-H]-",
    "[M+HCOOH-H]-": "[M+CH2O2-H]-",
    "[M+CHO2]-": "[M+CH2O2-H]-",
    "[M+CH2O2-H]1-": "[M+CH2O2-H]-",
    "[M+Hac-H]-": "[M+C2H4O2-H]-",
    "[M+HAc-H]-": "[M+C2H4O2-H]-",
    "[M+Ac-H]-": "[M+C2H4O2-H]-",
    "[M+CH3COO]-": "[M+C2H4O2-H]-",
    "[M+CH3COOH-H]-": "[M+C2H4O2-H]-",
    "[M+C2H3O2]-": "[M+C2H4O2-H]-",
    "[M+TFA-H]-": "[M+C2F3O2]-",
    "[M+CF3COO]-": "[M+C2F3O2]-",
    "[M+ACN+H]+": "[M+C2H4N]+",
    "[M+C2H3N+H]+": "[M+C2H4N]+",
    "[M+CH3CN+H]+": "[M+C2H4N]+",
    "[M+ACN+Na]+": "[M+C2H3NNa]+",
    "[M+C2H3N+Na]+": "[M+C2H3NNa]+",
    "[M+CH3OH+H]+": "[M+CH5O]+",
    "[M+MeOH+H]+": "[M+CH5O]+",
    "[M-NH3+H]+": "[M-H2N]+",
    "[M+H-NH3]+": "[M-H2N]+",
    "[2M+FA-H]-": "[2M+CH2O2-H]-",
    "[2M+HCOO]-": "[2M+CH2O2-H]-",
    "[2M+Hac-H]-": "[2M+C2H4O2-H]-",
    "[2M+HAc-H]-": "[2M+C2H4O2-H]-",
    "[2M+Ac-H]-": "[2M+C2H4O2-H]-",
    "[2M+H]1+": "[2M+H]+",
    "[2M+Na]1+": "[2M+Na]+",
    "[2M-H]1-": "[2M-H]-",
    "[2M+NH4]1+": "[2M+NH4]+",
    "[2M+K]1+": "[2M+K]+",
    "[2M+Na-H2]-": "[2M+Na-2H]-",
    "[M-H2]2-": "[M-2H]2-",
    "[M+K-H2]-": "[M+K-2H]-",
    "[M+Na-H2]-": "[M+Na-2H]-",
    "[M+H2]2+": "[M+2H]2+",
    "[M+H3]3+": "[M+3H]3+",
    "[M+2Na-H]1+": "[M+2Na-H]+",
    "[M]1+": "[M]+",
    "[M]1-": "[M]-",
}

_CANON_LOWER: dict[str, str] = {a.lower(): a for a in CANONICAL_ADDUCTS if a != "<UNK>"}
_ALIAS_LOWER: dict[str, str] = {k.lower(): v for k, v in ADDUCT_ALIASES.items()}
_WS_RE = re.compile(r"\s+")

# Exact IUPAC monoisotopic masses for Spec2FP-Pro adduct physics buffers
_E = 0.000548579909
_H = 1.00782503223
_C = 12.0
_N = 14.00307400443
_O = 15.99491461957
_F = 18.99840316273
_LI = 7.0160034366
_NA = 22.9897692820
_S = 31.9720711744
_CL = 34.968852682
_K = 38.9637064864
_CA = 39.962590863
_BR = 78.9183376
_H2O = 2 * _H + _O
_NH4 = _N + 4 * _H
_NH3 = _N + 3 * _H
_CH2O2 = _C + 2 * _H + 2 * _O
_C2H4O2 = 2 * _C + 4 * _H + 2 * _O
_ACN = 2 * _C + 3 * _H + _N
_MEOH = _C + 4 * _H + _O
_TFA = 2 * _C + _H + 3 * _F + 2 * _O

ADDUCT_MASS_PARAMS_BY_NAME: dict[str, tuple[float, float, float]] = {
    "<UNK>": (1.0, 0.0, 1.0),
    "[M+H]+": (1.0, _H - _E, 1.0),
    "[M-H]-": (1.0, -_H + _E, 1.0),
    "[M+NH4]+": (1.0, _NH4 - _E, 1.0),
    "[M+Na]+": (1.0, _NA - _E, 1.0),
    "[M+K]+": (1.0, _K - _E, 1.0),
    "[M-H2O+H]+": (1.0, -_H2O + _H - _E, 1.0),
    "[M-2H2O+H]+": (1.0, -2 * _H2O + _H - _E, 1.0),
    "[M+CH2O2-H]-": (1.0, _CH2O2 - _H + _E, 1.0),
    "[M+Cl]-": (1.0, _CL + _E, 1.0),
    "[M-H2O-H]-": (1.0, -_H2O - _H + _E, 1.0),
    "[2M+Na]+": (2.0, _NA - _E, 1.0),
    "[2M+H]+": (2.0, _H - _E, 1.0),
    "[2M-H]-": (2.0, -_H + _E, 1.0),
    "[M]+": (1.0, -_E, 1.0),
    "[M+C2H4O2-H]-": (1.0, _C2H4O2 - _H + _E, 1.0),
    "[M+2H]2+": (1.0, 2 * (_H - _E), 2.0),
    "[2M+Na-2H]-": (2.0, _NA - 2 * _H + _E, 1.0),
    "[2M+CH2O2-H]-": (2.0, _CH2O2 - _H + _E, 1.0),
    "[M-H2O]+": (1.0, -_H2O - _E, 1.0),
    "[M-2H]-": (1.0, -2 * _H + _E, 1.0),
    "[2M+NH4]+": (2.0, _NH4 - _E, 1.0),
    "[M]-": (1.0, _E, 1.0),
    "[2M+C2H4O2-H]-": (2.0, _C2H4O2 - _H + _E, 1.0),
    "[M+C2H4N]+": (1.0, _ACN + _H - _E, 1.0),
    "[M+3H]3+": (1.0, 3 * (_H - _E), 3.0),
    "[M+2Na-H]+": (1.0, 2 * _NA - _H - _E, 1.0),
    "[2M+K]+": (2.0, _K - _E, 1.0),
    "[M+Ca]2+": (1.0, _CA - 2 * _E, 2.0),
    "[M+CH5O]+": (1.0, _MEOH + _H - _E, 1.0),
    "[M-H2N]+": (1.0, -_NH3 + _H - _E, 1.0),
    "[M-CH3]-": (1.0, -(_C + 3 * _H) + _E, 1.0),
    "[M-2H]2-": (1.0, -2 * _H + 2 * _E, 2.0),
    "[2M+Ca]2+": (2.0, _CA - 2 * _E, 2.0),
    "[M+K-2H]-": (1.0, _K - 2 * _H + _E, 1.0),
    "[M+Br]-": (1.0, _BR + _E, 1.0),
    "[M+C2F3O2]-": (1.0, _TFA - _H + _E, 1.0),
    "[M+C2H3NNa]+": (1.0, _ACN + _NA - _E, 1.0),
    "[M+Na-2H]-": (1.0, _NA - 2 * _H + _E, 1.0),
    "[M+H-O3S]+": (1.0, _H - (3 * _O + _S) - _E, 1.0),
    "[M-H5O3]+": (1.0, -3 * _H2O + _H - _E, 1.0),
    "[2M-HO]+": (2.0, -_H2O + _H - _E, 1.0),
    "[3M+Na]+": (3.0, _NA - _E, 1.0),
    "[2M-H3O2]+": (2.0, -2 * _H2O + _H - _E, 1.0),
    "[M+Ca-H]+": (1.0, _CA - _H - _E, 1.0),
    "[3M-H]-": (3.0, -_H + _E, 1.0),
    "[M+Li]+": (1.0, _LI - _E, 1.0),
}

ELEMENTS = ["C", "H", "N", "O", "S", "P", "F", "Cl", "Br", "I", "Si", "B"]
EL_TO_IDX = {e: i for i, e in enumerate(ELEMENTS)}
FORMULA_DIM = (len(ELEMENTS) + 1) * 2 + 1  # 27
_FORMULA_RE = re.compile(r"([A-Z][a-z]?)(\d*)")


# ==============================================================================
# Checkpoint & Package Auto-Discovery
# ==============================================================================
def discover_checkpoints(
    model_dir: str | Path = DEFAULT_MODEL_DIR,
    patterns: Sequence[str] = (),
    fallback_roots: Sequence[str] = ("/kaggle/input",),
) -> list[str]:
    """Discover sorted unique checkpoint paths matching patterns in model_dir (or fallback_roots)."""
    found: list[str] = []
    seen: set[str] = set()

    def _scan(root: str | Path) -> None:
        r = str(root)
        if not r or not os.path.isdir(r):
            return
        for pat in patterns:
            for p in sorted(glob.glob(os.path.join(r, "**", pat), recursive=True)):
                rp = os.path.realpath(p)
                if os.path.isfile(p) and rp not in seen:
                    seen.add(rp)
                    found.append(p)

    _scan(model_dir)
    if not found:
        for fr in fallback_roots:
            _scan(fr)
    return sorted(found)


def discover_glacier_checkpoints(model_dir: str | Path = DEFAULT_MODEL_DIR) -> list[str]:
    return discover_checkpoints(
        model_dir,
        patterns=("glacier_posneg_fold*.pt", "glacier_posneg*.pt"),
    )


def discover_iceberg_checkpoints(model_dir: str | Path = DEFAULT_MODEL_DIR) -> list[str]:
    return discover_checkpoints(
        model_dir,
        patterns=("iceberg_inten_posneg_fold*.pt", "iceberg_inten_posneg*.pt"),
    )


def discover_spec2fp_checkpoints(model_dir: str | Path = DEFAULT_MODEL_DIR) -> list[str]:
    ckpts = discover_checkpoints(
        model_dir,
        patterns=("spec2fp_pro_fold*.pt", "spec2fp_pro*_fp16.pt", "spec2fp_pro*.pt"),
    )
    if not ckpts and os.path.isdir(str(model_dir)) and "dreams" not in str(model_dir).lower():
        # Also support local fold*/best_ema_fp16.pt layout
        ckpts = discover_checkpoints(
            model_dir,
            patterns=("best_ema_fp16.pt", "best_ema.pt"),
            fallback_roots=(),
        )
    return ckpts


def discover_dreams_checkpoints(model_dir: str | Path = DEFAULT_MODEL_DIR) -> list[str]:
    ckpts = discover_checkpoints(
        model_dir,
        patterns=("dreams_fp_pro_fold*.pt", "dreams_fp_pro*_fp16.pt", "dreams_fp_pro*.pt"),
    )
    if not ckpts and os.path.isdir(str(model_dir)) and "dreams" in str(model_dir).lower():
        # Also support local checkpoints/dreams_fp_pro/fold*/best_ema_fp16.pt layout
        ckpts = discover_checkpoints(
            model_dir,
            patterns=("best_ema_fp16.pt", "best_ema.pt"),
            fallback_roots=(),
        )
    return ckpts


def discover_isomercross_checkpoints(model_dir: str | Path = DEFAULT_MODEL_DIR) -> list[str]:
    return discover_checkpoints(
        model_dir,
        patterns=("isomercross_pro_fold*.pt", "isomercross_pro*.pt"),
    )


def discover_fiora_checkpoints(model_dir: str | Path = DEFAULT_MODEL_DIR) -> list[str]:
    return discover_checkpoints(
        model_dir,
        patterns=("fiora_posneg_fold*.pt", "fiora_posneg*.pt"),
    )


def discover_spec2fp_10226_checkpoints(model_dir: str | Path = DEFAULT_MODEL_DIR) -> list[str]:
    ckpts = discover_checkpoints(
        model_dir,
        patterns=("spec2fp_10226_fold*.pt", "spec2fp_10226*_fp16.pt", "spec2fp_10226*.pt"),
    )
    if not ckpts and os.path.isdir(str(model_dir)) and "spec2fp_10226" in str(model_dir).lower():
        ckpts = discover_checkpoints(
            model_dir,
            patterns=("best_ema_fp16.pt", "best_ema.pt"),
            fallback_roots=(),
        )
    return ckpts


def discover_ultrams_10226_checkpoints(model_dir: str | Path = DEFAULT_MODEL_DIR) -> list[str]:
    ckpts = discover_checkpoints(
        model_dir,
        patterns=("ultrams_10226_fold*.pt", "ultrams_10226*_fp16.pt", "ultrams_10226*.pt"),
    )
    if not ckpts and os.path.isdir(str(model_dir)) and "ultrams_10226" in str(model_dir).lower():
        ckpts = discover_checkpoints(
            model_dir,
            patterns=("best_ema_fp16.pt", "best_ema.pt"),
            fallback_roots=(),
        )
    return ckpts


def discover_extlib_mega_files(model_dir: str | Path = DEFAULT_MODEL_DIR) -> tuple[str | None, str | None]:
    """Locate (extlib_mega_index.npz, extlib_mega_meta.parquet) in model_dir, /kaggle/input, or local workspace."""
    search_roots = [str(model_dir), "/workspace/casmi26/external/extlib_mega", "/kaggle/input"]
    idx_p = None
    meta_p = None
    for root in search_roots:
        if not root or not os.path.isdir(root):
            continue
        if idx_p is None:
            hits = sorted(glob.glob(os.path.join(root, "**", "extlib_mega_index.npz"), recursive=True), key=len)
            if hits:
                idx_p = hits[0]
        if meta_p is None:
            hits = sorted(glob.glob(os.path.join(root, "**", "extlib_mega_meta.parquet"), recursive=True), key=len)
            if hits:
                meta_p = hits[0]
        if idx_p and meta_p:
            break
    return idx_p, meta_p


def discover_fp_bits_10226(model_dir: str | Path = DEFAULT_MODEL_DIR) -> str:
    """Locate canonical 10,226-bit fp_bits.npy matching PubChem/VT0/v2-pool."""
    candidates = [
        os.path.join(str(model_dir), "fp_bits.npy"),
        "/kaggle/input/datasets/dmitriigluzdov/casmi26-fold-safe-fpnet/fp_bits.npy",
        "/kaggle/input/casmi26-fold-safe-fpnet/fp_bits.npy",
        "/kaggle/input/datasets/ahmedberatozer/casmi26-v2-pool/fp_bits.npy",
        "/kaggle/input/casmi26-v2-pool/fp_bits.npy",
        "/workspace/casmi26/external/kaggle_assets/dmitriigluzdov_casmi26-fold-safe-fpnet/fp_bits.npy",
    ]
    for p in candidates:
        if p and os.path.isfile(p):
            return p
    for root in (str(model_dir), "/kaggle/input"):
        if root and os.path.isdir(root):
            hits = sorted(glob.glob(os.path.join(root, "**", "fp_bits.npy"), recursive=True), key=len)
            if hits:
                return hits[0]
    raise FileNotFoundError("Could not locate 10,226-bit fp_bits.npy")


def discover_clean_meta_config(model_dir: str | Path = DEFAULT_MODEL_DIR) -> str | None:
    """Locate ace_v5_clean_config.json (0%-leak pure-spectral fusion + calibrated gate config)."""
    for root in (str(model_dir), "/workspace/casmi26/checkpoints/meta_ranker", "/kaggle/input"):
        if not root or not os.path.isdir(root):
            continue
        p0 = os.path.join(root, "ace_v5_clean_config.json")
        if os.path.isfile(p0):
            return p0
        hits = sorted(glob.glob(os.path.join(root, "**", "ace_v5_clean_config.json"), recursive=True), key=len)
        if hits:
            return hits[0]
    return None


def discover_glacier_pkg(explicit: str | None = None) -> str:
    """Locate ahmedberatozer/casmi26-glacier package directory (Kaggle or local)."""
    candidates: list[str] = []
    if explicit:
        candidates.append(explicit)
    candidates.extend([
        "/workspace/casmi26/external/forward_models/ahmedberatozer_casmi26-glacier",
    ])
    for c in candidates:
        if c and os.path.isfile(os.path.join(c, "gl_runner.py")):
            return c
    hits = sorted(
        (p for p in glob.glob("/kaggle/input/**/gl_runner.py", recursive=True) if "glacier" in p.lower()),
        key=len,
    )
    if hits:
        return os.path.dirname(hits[0])
    raise FileNotFoundError("Could not locate ahmedberatozer/casmi26-glacier (gl_runner.py)")


def discover_iceberg_pkg(explicit: str | None = None) -> str:
    """Locate ahmedberatozer/casmi26-iceberg package directory (Kaggle or local)."""
    candidates: list[str] = []
    if explicit:
        candidates.append(explicit)
    candidates.extend([
        "/workspace/casmi26/external/forward_models/ahmedberatozer_casmi26-iceberg",
    ])
    for c in candidates:
        if c and os.path.isfile(os.path.join(c, "ice_runner.py")):
            return c
    hits = sorted(
        (p for p in glob.glob("/kaggle/input/**/ice_runner.py", recursive=True) if "iceberg" in p.lower()),
        key=len,
    )
    if not hits:
        hits = sorted(glob.glob("/kaggle/input/**/ice_runner.py", recursive=True), key=len)
    if hits:
        return os.path.dirname(hits[0])
    raise FileNotFoundError("Could not locate ahmedberatozer/casmi26-iceberg (ice_runner.py)")


# ==============================================================================
# Preprocessing Helpers (Exact Parity with pack_spectra.py & train_spec2fp_pro.py)
# ==============================================================================
def normalize_adduct(raw: str | None) -> str:
    if not isinstance(raw, str):
        return "<UNK>"
    s = _WS_RE.sub("", raw.strip())
    if not s:
        return "<UNK>"
    if s in ADDUCT_TO_ID:
        return s
    if s in ADDUCT_ALIASES:
        return ADDUCT_ALIASES[s]
    sl = s.lower()
    if sl in _CANON_LOWER:
        return _CANON_LOWER[sl]
    if sl in _ALIAS_LOWER:
        return _ALIAS_LOWER[sl]
    return "<UNK>"


def encode_adduct(raw: str | None) -> int:
    return ADDUCT_TO_ID[normalize_adduct(raw)]


def encode_instrument(raw: str | None) -> int:
    if not isinstance(raw, str):
        return 0
    s = raw.strip().lower()
    if not s or s in ("nan", "n/a", "null", "none", "unknown"):
        return 0
    if "timstof" in s:
        return 1
    if "orbitrap" in s or "exactive" in s or "qehf" in s:
        return 2
    if "qtof" in s or "q-tof" in s or "tof" in s or "maxis" in s or "impact" in s or "synapt" in s:
        return 3
    if "qft" in s or "itft" in s or "fticr" in s or "ft" in s:
        return 4
    return 0


def encode_polarity(raw: str | None, adduct: str | None = None) -> int:
    if isinstance(raw, str) and raw.strip():
        s = raw.strip().lower()
        if s.startswith("pos") or s in ("+", "1", "+1"):
            return 1
        if s.startswith("neg") or s in ("-", "0", "-1"):
            return 0
    if isinstance(adduct, str) and adduct.strip().endswith("-"):
        return 0
    return 1


def extract_ce_features_from_list(ce_list: Any) -> tuple[float, int, float, float]:
    if ce_list is None:
        return (-1.0, 0, -1.0, -1.0)
    if isinstance(ce_list, (int, float)):
        v = float(ce_list)
        if math.isfinite(v):
            av = abs(v)
            return (av, 0, av, av)
        return (-1.0, 0, -1.0, -1.0)
    try:
        vals = [abs(float(v)) for v in ce_list if v is not None and math.isfinite(float(v))]
    except TypeError:
        return (-1.0, 0, -1.0, -1.0)
    if not vals:
        return (-1.0, 0, -1.0, -1.0)
    is_merged = 1 if len(vals) > 1 else 0
    return (float(sum(vals) / len(vals)), is_merged, float(min(vals)), float(max(vals)))


def preprocess_spectrum_peaks(
    mzs: Any,
    ints: Any,
    precursor_mz: float,
    max_peaks: int = MAX_PEAKS,
    mz_margin: float = PRECURSOR_MZ_MARGIN,
    rel_floor: float = REL_INT_FLOOR,
) -> tuple[np.ndarray, np.ndarray, int]:
    out_mz = np.zeros(max_peaks, dtype=np.float32)
    out_int = np.zeros(max_peaks, dtype=np.float32)
    if mzs is None or ints is None:
        return out_mz, out_int, 0
    mz_arr = np.asarray(mzs, dtype=np.float64)
    int_arr = np.asarray(ints, dtype=np.float64)
    n = min(len(mz_arr), len(int_arr))
    if n == 0:
        return out_mz, out_int, 0
    if len(mz_arr) != len(int_arr):
        mz_arr = mz_arr[:n]
        int_arr = int_arr[:n]

    mz_cap = float(precursor_mz) + mz_margin
    mask = (
        np.isfinite(mz_arr)
        & np.isfinite(int_arr)
        & (mz_arr > 0.0)
        & (mz_arr <= mz_cap)
        & (int_arr > 0.0)
    )
    if not np.any(mask):
        return out_mz, out_int, 0

    mz_f = mz_arr[mask]
    int_f = int_arr[mask]
    max_i = float(int_f.max())
    if max_i <= 0.0 or not math.isfinite(max_i):
        return out_mz, out_int, 0
    int_f = int_f / max_i

    floor_mask = int_f >= rel_floor
    if not np.any(floor_mask):
        return out_mz, out_int, 0
    mz_f = mz_f[floor_mask]
    int_f = int_f[floor_mask]

    k = len(mz_f)
    if k > max_peaks:
        top_idx = np.argpartition(int_f, -max_peaks)[-max_peaks:]
        mz_f = mz_f[top_idx]
        int_f = int_f[top_idx]
        k = max_peaks

    if k > 1:
        order = np.argsort(mz_f, kind="mergesort")
        mz_f = mz_f[order]
        int_f = int_f[order]

    out_mz[:k] = mz_f.astype(np.float32)
    out_int[:k] = int_f.astype(np.float32)
    return out_mz, out_int, int(k)


def build_adduct_tables_inline() -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    n_add = len(CANONICAL_ADDUCTS)
    mult = np.ones(n_add, dtype=np.float32)
    off = np.zeros(n_add, dtype=np.float32)
    chg = np.ones(n_add, dtype=np.float32)
    for idx, name in enumerate(CANONICAL_ADDUCTS):
        m, o, z = ADDUCT_MASS_PARAMS_BY_NAME.get(name, (1.0, 0.0, 1.0))
        mult[idx] = m
        off[idx] = o
        chg[idx] = z
    return mult, off, chg, n_add


def featurize_formulas(formulas: Sequence[str | None]) -> np.ndarray:
    n = len(formulas)
    counts = np.zeros((n, len(ELEMENTS) + 1), dtype=np.float32)
    for i, f in enumerate(formulas):
        if not f:
            continue
        for el, cnt_s in _FORMULA_RE.findall(f):
            cnt = float(cnt_s) if cnt_s else 1.0
            j = EL_TO_IDX.get(el, len(ELEMENTS))
            counts[i, j] += cnt
    rdb = (
        2.0 * counts[:, 0]
        + 2.0
        + counts[:, 2]
        + counts[:, 5]
        - counts[:, 1]
        - counts[:, 6]
        - counts[:, 7]
        - counts[:, 8]
        - counts[:, 9]
    ) * 0.5
    out = np.empty((n, FORMULA_DIM), dtype=np.float32)
    out[:, :13] = counts / 20.0
    out[:, 13:26] = np.log1p(counts) / 4.0
    out[:, 26] = np.clip(rdb, -5.0, 100.0) / 20.0
    return out


def _zscore_np(x: np.ndarray) -> np.ndarray:
    ok = np.isfinite(x)
    if int(ok.sum()) < 2:
        return np.zeros_like(x, dtype=np.float64)
    sd = float(np.std(x[ok]))
    if sd < 1e-8:
        return np.zeros_like(x, dtype=np.float64)
    mu = float(np.mean(x[ok]))
    return np.where(ok, (x - mu) / sd, 0.0)


# ==============================================================================
# UPGRADE B: Spec2FP-Pro Model Definition & Multi-Fold Inference (<15s on T4)
# ==============================================================================
class GPUFPUnpacker(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        shifts = torch.tensor([7, 6, 5, 4, 3, 2, 1, 0], dtype=torch.uint8)
        self.register_buffer("shifts", shifts, persistent=False)

    def forward(self, packed: torch.Tensor) -> torch.Tensor:
        bits = ((packed.unsqueeze(-1) >> self.shifts) & 1).reshape(packed.shape[0], -1)
        return bits[:, :FP_TOTAL_BITS].float()


class ExactMassFourierEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        fine_cycles = [
            1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0,
            48.0, 64.0, 96.0, 128.0, 192.0, 256.0, 384.0, 512.0, 768.0, 1024.0,
        ]
        coarse_wavelengths = [
            2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0, 48.0,
            64.0, 96.0, 128.0, 192.0, 256.0, 384.0, 512.0, 768.0, 1024.0, 1536.0, 2048.0,
        ]
        fine_omega = torch.tensor([2.0 * math.pi * f for f in fine_cycles], dtype=torch.float32)
        coarse_omega = torch.tensor([2.0 * math.pi / w for w in coarse_wavelengths], dtype=torch.float32)
        self.register_buffer("fine_omega", fine_omega, persistent=False)
        self.register_buffer("coarse_omega", coarse_omega, persistent=False)
        self.out_dim = 2 * (len(fine_cycles) + len(coarse_wavelengths))  # 82

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        defect = xf - torch.round(xf)
        ang_f = defect.unsqueeze(-1) * self.fine_omega
        ang_c = xf.unsqueeze(-1) * self.coarse_omega
        ang = torch.cat([ang_f, ang_c], dim=-1)
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(F, "rms_norm"):
            return F.rms_norm(x, (self.dim,), self.weight.to(x.dtype), self.eps)
        inv = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps).to(x.dtype)
        return x * inv * self.weight.to(x.dtype)


class SwiGLUFFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(self.drop(F.silu(gate) * up))


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.05) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_drop = dropout
        self.resid_drop = nn.Dropout(dropout)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLUFFN(d_model, d_ff, dropout=dropout)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        B, L, D = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.attn_drop if self.training else 0.0,
            is_causal=False,
        )
        y = y.transpose(1, 2).contiguous().view(B, L, D)
        x = x + self.resid_drop(self.out_proj(y))
        x = x + self.resid_drop(self.ffn(self.norm2(x)))
        return x


class AttentionPool(nn.Module):
    def __init__(self, d_model: int, n_queries: int = 1) -> None:
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.scorer = nn.Linear(d_model, n_queries, bias=False)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        scores = self.scorer(h).squeeze(-1)
        scores = scores.masked_fill(~valid_mask, -1e4)
        weights = F.softmax(scores.float(), dim=-1).to(x.dtype)
        any_valid = valid_mask.any(dim=-1, keepdim=True).to(x.dtype)
        weights = weights * any_valid
        return torch.bmm(weights.unsqueeze(1), x).squeeze(1)


class MolEncoder(nn.Module):
    def __init__(self, d_hidden: int = 1024, d_out: int = 512, dropout: float = 0.1) -> None:
        super().__init__()
        self.mass_enc = ExactMassFourierEncoder()
        in_dim = FP_TOTAL_BITS + self.mass_enc.out_dim + 2 + FORMULA_DIM  # 8470
        self.in_proj = nn.Linear(in_dim, d_hidden)
        self.in_norm = RMSNorm(d_hidden)
        self.drop = nn.Dropout(dropout)
        self.res_norm = RMSNorm(d_hidden)
        self.res_fc1 = nn.Linear(d_hidden, d_hidden)
        self.res_fc2 = nn.Linear(d_hidden, d_hidden)
        self.out_norm = RMSNorm(d_hidden)
        self.out_fc1 = nn.Linear(d_hidden, d_out)
        self.out_fc2 = nn.Linear(d_out, d_out)

    def forward(
        self,
        fp_bits: torch.Tensor,
        exact_mass: torch.Tensor,
        formula_feat: torch.Tensor,
    ) -> torch.Tensor:
        mass_f = self.mass_enc(exact_mass)
        mass_s = torch.stack(
            [exact_mass.float() / 1000.0, (exact_mass.float() - torch.round(exact_mass.float())) * 2.0],
            dim=-1,
        )
        x = torch.cat([fp_bits, mass_f, mass_s, formula_feat], dim=-1)
        h = self.drop(F.silu(self.in_norm(self.in_proj(x))))
        r = self.res_fc2(self.drop(F.silu(self.res_fc1(self.res_norm(h)))))
        h = h + self.drop(r)
        z = self.out_fc2(F.silu(self.out_fc1(self.out_norm(h))))
        return F.normalize(z.float(), dim=-1)


class Spec2FPPro(nn.Module):
    """Exact inference-parity Spec2FP-Pro architecture matching train_spec2fp_pro.py."""

    def __init__(
        self,
        adduct_vocab_size: int = 47,
        adduct_mult: np.ndarray | None = None,
        adduct_off: np.ndarray | None = None,
        adduct_chg: np.ndarray | None = None,
        d_model: int = 512,
        n_heads: int = 8,
        d_ff: int = 1536,
        n_spec_layers: int = 8,
        n_mol_layers: int = 2,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.adduct_vocab_size = adduct_vocab_size
        self.fourier = ExactMassFourierEncoder()

        if adduct_mult is None:
            adduct_mult, adduct_off, adduct_chg, _ = build_adduct_tables_inline()
            if len(adduct_mult) != adduct_vocab_size:
                adduct_mult = np.ones(adduct_vocab_size, dtype=np.float32)
                adduct_off = np.zeros(adduct_vocab_size, dtype=np.float32)
                adduct_chg = np.ones(adduct_vocab_size, dtype=np.float32)
        self.register_buffer("adduct_mult", torch.tensor(adduct_mult, dtype=torch.float32))
        self.register_buffer("adduct_off", torch.tensor(adduct_off, dtype=torch.float32))
        self.register_buffer("adduct_chg", torch.tensor(adduct_chg, dtype=torch.float32))

        self.rank_emb = nn.Embedding(MAX_PEAKS + 1, 32)
        self.adduct_emb = nn.Embedding(adduct_vocab_size + 1, 64)
        self.polarity_emb = nn.Embedding(2, 32)
        self.inst_emb = nn.Embedding(5, 32)

        peak_in_dim = self.fourier.out_dim * 2 + 10 + 32
        self.peak_proj = nn.Sequential(
            nn.Linear(peak_in_dim, d_model),
            RMSNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        cls_in_dim = self.fourier.out_dim * 2 + 64 + 32 + 32 + 11
        self.cls_proj = nn.Sequential(
            nn.Linear(cls_in_dim, d_model),
            RMSNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.cls_bias = nn.Parameter(torch.zeros(1, 1, d_model))
        self.peak_meta_bias = nn.Linear(64 + 32 + 32 + 11, d_model, bias=False)

        self.spec_blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, dropout=dropout)
            for _ in range(n_spec_layers)
        ])
        self.spec_norm = RMSNorm(d_model)
        self.spec_pool = AttentionPool(d_model)
        self.spec_out_proj = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            RMSNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
            RMSNorm(d_model),
        )

        self.mol_cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.bag_meta_proj = nn.Linear(64 + 32 + 32 + 11, d_model)
        self.mol_blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, dropout=dropout)
            for _ in range(n_mol_layers)
        ])
        self.mol_norm = RMSNorm(d_model)
        self.mol_pool = AttentionPool(d_model)
        self.mol_out_proj = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            RMSNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
            RMSNorm(d_model),
        )

        self.fp_head = nn.Linear(d_model, FP_TOTAL_BITS)
        self.spec_contrast_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.mol_encoder = MolEncoder(d_hidden=1024, d_out=d_model, dropout=0.10)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07), dtype=torch.float32))

    def encode_spectra(
        self,
        peak_mz: torch.Tensor,
        peak_int: torch.Tensor,
        n_peaks: torch.Tensor,
        precursor_mz: torch.Tensor,
        adduct_id: torch.Tensor,
        polarity: torch.Tensor,
        ce_ev: torch.Tensor,
        ce_is_merged: torch.Tensor,
        ce_min: torch.Tensor,
        ce_max: torch.Tensor,
        inst_id: torch.Tensor,
        base_peak_log: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        N, L = peak_mz.shape
        device = peak_mz.device

        aid_clamped = adduct_id.long().clamp(0, self.adduct_vocab_size - 1)
        a_mult = self.adduct_mult[aid_clamped]
        a_off = self.adduct_off[aid_clamped]
        a_chg = self.adduct_chg[aid_clamped]
        implied_mass = ((precursor_mz.float() * a_chg - a_off) / a_mult).clamp(min=10.0, max=3000.0)

        peak_valid = (peak_mz > 0.0) & (peak_int > 0.0)
        pmz = peak_mz.float()
        pint = peak_int.float().clamp(min=0.0, max=1.0)
        prec = precursor_mz.float().unsqueeze(1)
        nl = (prec - pmz).clamp(min=-2.0, max=2000.0) * peak_valid.float()

        mz_defect = (pmz - torch.round(pmz)) * 2.0
        nl_defect = (nl - torch.round(nl)) * 2.0
        rel_mz = (pmz / (prec + 1e-6)).clamp(0.0, 1.5)
        is_prec = ((pmz - prec).abs() < 0.05).float() * peak_valid.float()

        mz_fourier = self.fourier(pmz)
        nl_fourier = self.fourier(nl)

        sort_score = pint.masked_fill(~peak_valid, -1.0)
        order = torch.argsort(sort_score, dim=-1, descending=True)
        ranks = torch.empty_like(order)
        rank_arange = torch.arange(L, device=device).unsqueeze(0).expand(N, L)
        ranks.scatter_(1, order, rank_arange)
        ranks = ranks.masked_fill(~peak_valid, MAX_PEAKS)
        rank_e = self.rank_emb(ranks)

        peak_scalars = torch.stack([
            pint,
            torch.sqrt(pint + 1e-8) * peak_valid.float(),
            torch.log1p(pint * 100.0) / math.log(101.0),
            torch.pow(pint + 1e-8, 0.25) * peak_valid.float(),
            pmz / 1000.0,
            nl / 1000.0,
            rel_mz,
            mz_defect,
            nl_defect,
            is_prec,
        ], dim=-1)
        peak_feat = torch.cat([mz_fourier, nl_fourier, peak_scalars, rank_e], dim=-1)

        add_e = self.adduct_emb(aid_clamped)
        pol_e = self.polarity_emb(polarity.long().clamp(0, 1))
        inst_e = self.inst_emb(inst_id.long().clamp(0, 4))

        ce_f = ce_ev.float()
        ce_miss = (ce_f < 0.0).float()
        ce_norm = torch.where(ce_f >= 0.0, ce_f.clamp(0.0, 150.0) / 100.0, torch.zeros_like(ce_f))
        cemin_f = ce_min.float()
        cemin_norm = torch.where(cemin_f >= 0.0, cemin_f.clamp(0.0, 150.0) / 100.0, torch.zeros_like(cemin_f))
        cemax_f = ce_max.float()
        cemax_norm = torch.where(cemax_f >= 0.0, cemax_f.clamp(0.0, 150.0) / 100.0, torch.zeros_like(cemax_f))

        bpi_f = base_peak_log.float()
        bpi_miss = (bpi_f < 0.0).float()
        bpi_norm = torch.where(bpi_f >= 0.0, bpi_f.clamp(0.0, 25.0) / 20.0, torch.zeros_like(bpi_f))
        npk_norm = torch.log1p(n_peaks.float()) / math.log(MAX_PEAKS + 1.0)

        meta_scalars = torch.stack([
            ce_miss, ce_norm, cemin_norm, cemax_norm, ce_is_merged.float(),
            bpi_miss, bpi_norm, npk_norm,
            precursor_mz.float() / 1000.0,
            implied_mass / 1000.0,
            (implied_mass - torch.round(implied_mass)) * 2.0,
        ], dim=-1)
        meta_vec = torch.cat([add_e, pol_e, inst_e, meta_scalars], dim=-1)

        prec_fourier = self.fourier(precursor_mz.float())
        impm_fourier = self.fourier(implied_mass)
        cls_feat = torch.cat([prec_fourier, impm_fourier, meta_vec], dim=-1)

        cls_tok = self.cls_proj(cls_feat).unsqueeze(1) + self.cls_bias
        peak_toks = self.peak_proj(peak_feat) + self.peak_meta_bias(meta_vec).unsqueeze(1)
        peak_toks = peak_toks * peak_valid.unsqueeze(-1).to(peak_toks.dtype)

        x = torch.cat([cls_tok, peak_toks], dim=1)
        cls_valid = torch.ones((N, 1), dtype=torch.bool, device=device)
        full_valid = torch.cat([cls_valid, peak_valid], dim=1)
        attn_bias = torch.zeros((N, 1, 1, 1 + L), dtype=x.dtype, device=device)
        attn_bias.masked_fill_(~full_valid.unsqueeze(1).unsqueeze(2), -1e4)

        for blk in self.spec_blocks:
            x = blk(x, attn_mask=attn_bias)

        x = self.spec_norm(x)
        cls_out = x[:, 0, :]
        peak_pool = self.spec_pool(x[:, 1:, :], peak_valid)
        z_s = self.spec_out_proj(torch.cat([cls_out, peak_pool], dim=-1))
        return z_s, meta_vec

    def aggregate_molecule(
        self,
        z_s: torch.Tensor,
        meta_vec: torch.Tensor,
        bag_mol_idx: torch.Tensor,
        bag_slot_idx: torch.Tensor,
        n_mols: int,
        max_bag: int,
    ) -> torch.Tensor:
        device = z_s.device
        D = z_s.shape[-1]
        spec_tok = z_s + self.bag_meta_proj(meta_vec)
        bag_x = torch.zeros((n_mols, max_bag, D), dtype=spec_tok.dtype, device=device)
        bag_valid = torch.zeros((n_mols, max_bag), dtype=torch.bool, device=device)
        bag_x[bag_mol_idx, bag_slot_idx] = spec_tok
        bag_valid[bag_mol_idx, bag_slot_idx] = True

        mol_cls = self.mol_cls_token.expand(n_mols, 1, D).to(bag_x.dtype)
        x = torch.cat([mol_cls, bag_x], dim=1)
        cls_valid = torch.ones((n_mols, 1), dtype=torch.bool, device=device)
        full_valid = torch.cat([cls_valid, bag_valid], dim=1)
        attn_bias = torch.zeros((n_mols, 1, 1, 1 + max_bag), dtype=x.dtype, device=device)
        attn_bias.masked_fill_(~full_valid.unsqueeze(1).unsqueeze(2), -1e4)

        for blk in self.mol_blocks:
            x = blk(x, attn_mask=attn_bias)

        x = self.mol_norm(x)
        cls_out = x[:, 0, :]
        pool_out = self.mol_pool(x[:, 1:, :], bag_valid)
        return self.mol_out_proj(torch.cat([cls_out, pool_out], dim=-1))

    def forward_spectra_to_mol(self, batch: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z_s, meta_vec = self.encode_spectra(
            peak_mz=batch["peak_mz"],
            peak_int=batch["peak_int"],
            n_peaks=batch["n_peaks"],
            precursor_mz=batch["precursor_mz"],
            adduct_id=batch["adduct_id"],
            polarity=batch["polarity"],
            ce_ev=batch["ce_ev"],
            ce_is_merged=batch["ce_is_merged"],
            ce_min=batch["ce_min"],
            ce_max=batch["ce_max"],
            inst_id=batch["inst_id"],
            base_peak_log=batch["base_peak_log"],
        )
        h_mol = self.aggregate_molecule(
            z_s=z_s,
            meta_vec=meta_vec,
            bag_mol_idx=batch["bag_mol_idx"],
            bag_slot_idx=batch["bag_slot_idx"],
            n_mols=int(batch["n_mols"]),
            max_bag=int(batch["max_bag"]),
        )
        mol_fp_logits = self.fp_head(h_mol)
        spec_fp_logits = self.fp_head(z_s)
        q_spec = F.normalize(self.spec_contrast_proj(h_mol).float(), dim=-1)
        return mol_fp_logits, q_spec, spec_fp_logits

    def encode_molecules(
        self,
        fp_bits: torch.Tensor,
        exact_mass: torch.Tensor,
        formula_feat: torch.Tensor,
    ) -> torch.Tensor:
        return self.mol_encoder(fp_bits, exact_mass, formula_feat)


def load_spec2fp_checkpoint(ckpt_path: str, device: torch.device) -> Spec2FPPro:
    """Load a Spec2FP-Pro checkpoint (fp32 or fp16) into float32 eval mode on device."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck.get("config") or {}
    sd = ck["state_dict"]
    adduct_mult, adduct_off, adduct_chg, n_add = build_adduct_tables_inline()
    vocab_sz = int(cfg.get("adduct_vocab_size", n_add))
    model = Spec2FPPro(
        adduct_vocab_size=vocab_sz,
        adduct_mult=adduct_mult if vocab_sz == n_add else None,
        adduct_off=adduct_off if vocab_sz == n_add else None,
        adduct_chg=adduct_chg if vocab_sz == n_add else None,
        d_model=int(cfg.get("d_model", 512)),
        n_heads=int(cfg.get("n_heads", 8)),
        d_ff=int(cfg.get("d_ff", 1536)),
        n_spec_layers=int(cfg.get("n_spec_layers", 8)),
        n_mol_layers=int(cfg.get("n_mol_layers", 2)),
        dropout=float(cfg.get("dropout", 0.05)),
    )
    model.load_state_dict(sd, strict=True)
    model = model.to(device).eval()
    return model


def make_bounded_tautomer_enumerator(max_tautomers: int = 64, max_transforms: int = 64):
    """Create an RDKit TautomerEnumerator bounded to avoid polyphenol/polyketide CPU hangs."""
    from rdkit.Chem.MolStandardize import rdMolStandardize

    te = rdMolStandardize.TautomerEnumerator()
    te.SetMaxTautomers(int(max_tautomers))
    te.SetMaxTransforms(int(max_transforms))
    return te


def featurize_candidates_8359(
    unique_smiles: Sequence[str],
    canonicalize_tautomer: bool = True,
) -> dict[str, Any]:
    """Compute shared 8,359-bit RDKit FP + exact_mass + 27-d formula feature cache.

    Shared by both `run_spec2fp_pro` and `run_dreams_fp_pro` so RDKit fingerprint
    generation runs ONCE per unique candidate SMILES (zero duplicate RDKit work!).
    """
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator, rdMolDescriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize

    t0 = time.time()
    RDLogger.DisableLog("rdApp.*")
    mgen_r2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    mgen_r3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048)
    rgen_p6 = rdFingerprintGenerator.GetRDKitFPGenerator(maxPath=6, fpSize=2048)
    te = make_bounded_tautomer_enumerator(64, 64) if canonicalize_tautomer else None

    # Deduplicate preserving order
    dedup_smiles: list[str] = []
    smi_to_u: dict[str, int] = {}
    for s in unique_smiles:
        if s not in smi_to_u:
            smi_to_u[s] = len(dedup_smiles)
            dedup_smiles.append(s)

    n = len(dedup_smiles)
    fp_packed = np.zeros((n, FP_PACKED_BYTES), dtype=np.uint8)
    exact_mass = np.zeros(n, dtype=np.float32)
    formulas: list[str] = [""] * n
    valid = np.zeros(n, dtype=bool)
    bits = np.zeros(FP_TOTAL_BITS, dtype=np.uint8)
    maccs_arr = np.zeros(167, dtype=np.uint8)

    for i, smi in enumerate(dedup_smiles):
        if not isinstance(smi, str) or not smi:
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        if te is not None:
            try:
                m_copy = Chem.Mol(mol)
                Chem.RemoveStereochemistry(m_copy)
                mol_c = te.Canonicalize(m_copy)
                if mol_c is not None:
                    mol = mol_c
            except Exception:
                pass
        try:
            bits.fill(0)
            bits[0:4096] = mgen_r2.GetFingerprintAsNumPy(mol)
            bits[4096:6144] = mgen_r3.GetFingerprintAsNumPy(mol)
            bits[6144:8192] = rgen_p6.GetFingerprintAsNumPy(mol)
            maccs = MACCSkeys.GenMACCSKeys(mol)
            DataStructs.ConvertToNumpyArray(maccs, maccs_arr)
            bits[8192:8359] = maccs_arr
            fp_packed[i] = np.packbits(bits, bitorder="big")
            exact_mass[i] = float(Descriptors.ExactMolWt(mol))
            formulas[i] = rdMolDescriptors.CalcMolFormula(mol)
            valid[i] = True
        except Exception:
            continue

    formula_feat = featurize_formulas(formulas)
    return {
        "unique_smiles": dedup_smiles,
        "smi_to_u": smi_to_u,
        "fp_packed": fp_packed,
        "exact_mass": exact_mass,
        "formula_feat": formula_feat,
        "formulas": formulas,
        "valid": valid,
        "canonicalize_tautomer": bool(canonicalize_tautomer),
        "fp_seconds": round(time.time() - t0, 3),
    }


def _ensure_fp_cache(
    cands_by_mid: Mapping[str, Sequence[str]],
    valid_mids: Sequence[str],
    fp_cache: dict[str, Any] | None = None,
    canonicalize_tautomer: bool = True,
) -> tuple[dict[str, Any], float]:
    """Reuse an existing 8,359-bit FP cache (extending only missing SMILES if any)."""
    needed: list[str] = []
    seen_need: set[str] = set()
    for mid in valid_mids:
        for s in cands_by_mid[mid]:
            if s not in seen_need:
                seen_need.add(s)
                needed.append(s)

    if fp_cache is None or bool(fp_cache.get("canonicalize_tautomer", True)) != bool(canonicalize_tautomer):
        t0 = time.time()
        cache = featurize_candidates_8359(needed, canonicalize_tautomer=canonicalize_tautomer)
        return cache, time.time() - t0

    smi_to_u: dict[str, int] = fp_cache["smi_to_u"]
    missing = [s for s in needed if s not in smi_to_u]
    if not missing:
        return fp_cache, 0.0

    t0 = time.time()
    ext = featurize_candidates_8359(missing, canonicalize_tautomer=canonicalize_tautomer)
    base_n = len(fp_cache["unique_smiles"])
    new_unique = list(fp_cache["unique_smiles"]) + list(ext["unique_smiles"])
    new_smi_to_u = dict(smi_to_u)
    for j, s in enumerate(ext["unique_smiles"]):
        new_smi_to_u[s] = base_n + j
    merged = {
        "unique_smiles": new_unique,
        "smi_to_u": new_smi_to_u,
        "fp_packed": np.concatenate([fp_cache["fp_packed"], ext["fp_packed"]], axis=0),
        "exact_mass": np.concatenate([fp_cache["exact_mass"], ext["exact_mass"]], axis=0),
        "formula_feat": np.concatenate([fp_cache["formula_feat"], ext["formula_feat"]], axis=0),
        "formulas": list(fp_cache.get("formulas") or [""] * base_n) + list(ext["formulas"]),
        "valid": np.concatenate([fp_cache["valid"], ext["valid"]], axis=0),
        "canonicalize_tautomer": bool(canonicalize_tautomer),
        "fp_seconds": round(float(fp_cache.get("fp_seconds", 0.0)) + (time.time() - t0), 3),
    }
    return merged, time.time() - t0


def _featurize_candidate_smiles_for_spec2fp(
    unique_smiles: Sequence[str],
    canonicalize_tautomer: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute (fp_packed [U,1045], exact_mass [U], formula_feat [U,27], valid [U]) with RDKit."""
    c = featurize_candidates_8359(unique_smiles, canonicalize_tautomer=canonicalize_tautomer)
    return c["fp_packed"], c["exact_mass"], c["formula_feat"], c["valid"]


def _pack_test_df_for_spec2fp(
    test_df: Any,
    wanted_mids: Sequence[str],
    apply_timstof_pos_efix: bool = True,
    mask_domain_shortcuts: bool = True,
) -> tuple[list[str], dict[str, np.ndarray], list[list[int]]]:
    """Pack raw competition test DataFrame rows for `wanted_mids` identically to pack_spectra.py."""
    wanted_set = set(str(m) for m in wanted_mids)
    by_mid: dict[str, list[Any]] = collections.defaultdict(list)
    for r in test_df.itertuples(index=False):
        mid = str(r.molecule_id)
        if mid in wanted_set:
            by_mid[mid].append(r)

    valid_mids: list[str] = []
    mol_spec_lists: list[list[int]] = []
    rows_flat: list[Any] = []

    for mid in wanted_mids:
        m = str(mid)
        rs = by_mid.get(m)
        if not rs:
            continue
        s_indices: list[int] = []
        for r in rs:
            try:
                prec = float(r.precursor_mz)
            except Exception:
                continue
            if not math.isfinite(prec) or prec <= 0.0:
                continue
            pmz, pint, k = preprocess_spectrum_peaks(
                getattr(r, "ms2_mzs", None),
                getattr(r, "ms2_normalized_intensities", None),
                prec,
            )
            if k <= 0:
                continue
            idx = len(rows_flat)
            rows_flat.append((r, pmz, pint, k, prec))
            s_indices.append(idx)
        if s_indices:
            valid_mids.append(m)
            mol_spec_lists.append(s_indices)

    n = len(rows_flat)
    peak_mz = np.zeros((n, MAX_PEAKS), dtype=np.float32)
    peak_int = np.zeros((n, MAX_PEAKS), dtype=np.float32)
    n_peaks = np.zeros(n, dtype=np.int16)
    precursor_mz = np.zeros(n, dtype=np.float32)
    adduct_id = np.zeros(n, dtype=np.int16)
    polarity = np.zeros(n, dtype=np.int8)
    ce_ev = np.full(n, -1.0, dtype=np.float32)
    ce_is_merged = np.zeros(n, dtype=np.int8)
    ce_min = np.full(n, -1.0, dtype=np.float32)
    ce_max = np.full(n, -1.0, dtype=np.float32)
    inst_id = np.zeros(n, dtype=np.int8)
    base_peak_log = np.full(n, -1.0, dtype=np.float32)

    for i, (r, pmz, pint, k, prec) in enumerate(rows_flat):
        peak_mz[i] = pmz
        peak_int[i] = pint
        n_peaks[i] = k
        precursor_mz[i] = prec
        ad_raw = getattr(r, "adduct", None)
        adduct_id[i] = encode_adduct(ad_raw)
        polarity[i] = encode_polarity(getattr(r, "ionization_mode", None), ad_raw)
        inst_id[i] = encode_instrument(getattr(r, "instrument_type", None))
        cm, ism, cmn, cmx = extract_ce_features_from_list(getattr(r, "collision_energy_ev", None))
        ce_ev[i] = cm
        ce_is_merged[i] = ism
        ce_min[i] = cmn
        ce_max[i] = cmx
        bpi = getattr(r, "base_peak_intensity", None)
        try:
            bpi_f = float(bpi) if bpi is not None else -1.0
            if math.isfinite(bpi_f) and bpi_f >= 0.0:
                base_peak_log[i] = float(math.log1p(bpi_f))
        except Exception:
            pass

    if apply_timstof_pos_efix and n > 0:
        tt_pos = (inst_id == 1) & (polarity == 1)
        if np.any(tt_pos):
            precursor_mz[tt_pos] -= ELECTRON_MASS
            pmz_sub = peak_mz[tt_pos]
            nz = pmz_sub > 0.0
            pmz_sub[nz] -= ELECTRON_MASS
            peak_mz[tt_pos] = pmz_sub

    # Red-Team Audit Fix A (+0.0517 free fix): hard-mask spurious timsTOF/enveda-180 domain shortcuts
    # AFTER applying the positive timsTOF -0.00054858 Da electron-mass correction above.
    if mask_domain_shortcuts and n > 0:
        inst_id[:] = 0
        base_peak_log[:] = -1.0

    arrays = {
        "peak_mz": peak_mz,
        "peak_int": peak_int,
        "n_peaks": n_peaks,
        "precursor_mz": precursor_mz,
        "adduct_id": adduct_id,
        "polarity": polarity,
        "ce_ev": ce_ev,
        "ce_is_merged": ce_is_merged,
        "ce_min": ce_min,
        "ce_max": ce_max,
        "inst_id": inst_id,
        "base_peak_log": base_peak_log,
    }
    return valid_mids, arrays, mol_spec_lists


@torch.no_grad()
def run_spec2fp_pro(
    test_df: Any,
    cands_by_mid: Mapping[str, Sequence[str]],
    model_dir: str | Path = DEFAULT_MODEL_DIR,
    ckpt_paths: Sequence[str] | None = None,
    device: str | torch.device | None = None,
    w_ll: float = 0.30,
    w_cos: float = 0.70,
    w_ll_pos_only: float | None = None,
    w_cos_pos_only: float | None = None,
    w_ll_neg_dual: float | None = None,
    w_cos_neg_dual: float | None = None,
    apply_timstof_pos_efix: bool = True,
    mask_domain_shortcuts: bool = True,
    canonicalize_tautomer: bool = True,
    mol_batch_size: int = 128,
    cand_batch_size: int = 2048,
    fp_cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run 1..K-fold Spec2FP-Pro inference on all molecules & candidate SMILES.

    Accepts an optional `fp_cache` from `featurize_candidates_8359` (shared with
    `run_dreams_fp_pro` to eliminate duplicate RDKit work!).

    Returns:
      {
        "ll":       {mid: {smi: float | None}},
        "cos":      {mid: {smi: float | None}},
        "fused":    {mid: {smi: float | None}},
        "fp_cache": cache_dict,
        "meta":     {...},
      }
    """
    t0 = time.time()
    ckpts = list(ckpt_paths) if ckpt_paths is not None else discover_spec2fp_checkpoints(model_dir)
    if not ckpts:
        return {
            "ll": {}, "cos": {}, "fused": {}, "fp_cache": fp_cache,
            "meta": {"status": "no_checkpoints", "n_folds": 0, "seconds": 0.0},
        }

    if device is None:
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)
    use_amp = dev.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    wanted_mids = [str(m) for m in cands_by_mid.keys() if cands_by_mid.get(m)]
    valid_mids, arrays, mol_spec_lists = _pack_test_df_for_spec2fp(
        test_df,
        wanted_mids,
        apply_timstof_pos_efix=apply_timstof_pos_efix,
        mask_domain_shortcuts=mask_domain_shortcuts,
    )
    if not valid_mids:
        return {
            "ll": {}, "cos": {}, "fused": {}, "fp_cache": fp_cache,
            "meta": {"status": "no_valid_spectra", "n_folds": len(ckpts), "seconds": round(time.time() - t0, 2)},
        }

    cache, t_fp = _ensure_fp_cache(
        cands_by_mid=cands_by_mid,
        valid_mids=valid_mids,
        fp_cache=fp_cache,
        canonicalize_tautomer=canonicalize_tautomer,
    )
    smi_to_u: dict[str, int] = cache["smi_to_u"]
    fp_packed: np.ndarray = cache["fp_packed"]
    cand_mass: np.ndarray = cache["exact_mass"]
    cand_form: np.ndarray = cache["formula_feat"]
    cand_valid: np.ndarray = cache["valid"]

    unpacker = GPUFPUnpacker().to(dev)
    n_mols = len(valid_mids)

    # Accumulators per molecule -> candidate index in cands_by_mid[mid]
    ll_acc: dict[str, np.ndarray] = {}
    cos_acc: dict[str, np.ndarray] = {}
    cand_u_by_mid: dict[str, np.ndarray] = {}
    cand_ok_by_mid: dict[str, np.ndarray] = {}
    active_u_set: set[int] = set()
    for mid in valid_mids:
        cs = list(cands_by_mid[mid])
        u_idx = np.array([smi_to_u[s] for s in cs], dtype=np.int64)
        cand_u_by_mid[mid] = u_idx
        cand_ok_by_mid[mid] = cand_valid[u_idx]
        active_u_set.update(u_idx.tolist())
        ll_acc[mid] = np.zeros(len(cs), dtype=np.float64)
        cos_acc[mid] = np.zeros(len(cs), dtype=np.float64)

    active_u = np.array(sorted(active_u_set), dtype=np.int64)
    n_active = len(active_u)
    u_to_local = {int(u): i for i, u in enumerate(active_u)}
    cand_local_by_mid = {
        mid: np.array([u_to_local[int(u)] for u in u_idx], dtype=np.int64)
        for mid, u_idx in cand_u_by_mid.items()
    }
    act_fp = fp_packed[active_u]
    act_mass = cand_mass[active_u]
    act_form = cand_form[active_u]
    n_valid_active = int(cand_valid[active_u].sum()) if n_active > 0 else 0

    n_folds_ok = 0
    for ck_p in ckpts:
        model = load_spec2fp_checkpoint(ck_p, dev)
        try:
            # 1) Encode all molecules in batches
            fp_logits_parts: list[torch.Tensor] = []
            q_spec_parts: list[torch.Tensor] = []
            for m0 in range(0, n_mols, mol_batch_size):
                m1 = min(n_mols, m0 + mol_batch_size)
                ord_list: list[int] = []
                bag_mol: list[int] = []
                bag_slot: list[int] = []
                max_bag = 1
                for local_mi, global_mi in enumerate(range(m0, m1)):
                    s_ids = mol_spec_lists[global_mi]
                    if len(s_ids) > max_bag:
                        max_bag = len(s_ids)
                    for slot_i, sid in enumerate(s_ids):
                        ord_list.append(sid)
                        bag_mol.append(local_mi)
                        bag_slot.append(slot_i)
                ord_arr = np.array(ord_list, dtype=np.int64)
                batch = {
                    k: torch.from_numpy(v[ord_arr]).to(dev, non_blocking=True)
                    for k, v in arrays.items()
                }
                batch["bag_mol_idx"] = torch.tensor(bag_mol, dtype=torch.long, device=dev)
                batch["bag_slot_idx"] = torch.tensor(bag_slot, dtype=torch.long, device=dev)
                batch["n_mols"] = m1 - m0
                batch["max_bag"] = max_bag

                with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                    fpl, qs, _ = model.forward_spectra_to_mol(batch)
                fp_logits_parts.append(fpl.float())
                q_spec_parts.append(qs.float())

            fp_logits_all = torch.cat(fp_logits_parts, dim=0)  # (n_mols, 8359)
            q_spec_all = torch.cat(q_spec_parts, dim=0)        # (n_mols, 512)
            log_p = F.logsigmoid(fp_logits_all)
            log_1mp = F.logsigmoid(-fp_logits_all)
            ll_weights_all = log_p - log_1mp                   # (n_mols, 8359)
            ll_const_all = log_1mp.sum(dim=-1)                 # (n_mols,)

            # 2) Encode all active unique candidates ONCE for this fold
            cand_emb_chunks: list[np.ndarray] = []
            for i0 in range(0, n_active, cand_batch_size):
                i1 = min(n_active, i0 + cand_batch_size)
                fp_b = unpacker(torch.from_numpy(act_fp[i0:i1]).to(dev))
                m_b = torch.from_numpy(act_mass[i0:i1]).to(dev)
                f_b = torch.from_numpy(act_form[i0:i1]).to(dev)
                with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                    e_b = model.encode_molecules(fp_b, m_b, f_b)
                cand_emb_chunks.append(e_b.float().cpu().numpy())
            cand_emb_all = (
                np.concatenate(cand_emb_chunks, axis=0)
                if cand_emb_chunks
                else np.zeros((0, 512), dtype=np.float32)
            )
            q_spec_np = q_spec_all.cpu().numpy()

            # 3) Score per molecule
            for mi, mid in enumerate(valid_mids):
                loc_idx = cand_local_by_mid[mid]
                if len(loc_idx) == 0:
                    continue
                c_fp_t = unpacker(torch.from_numpy(act_fp[loc_idx]).to(dev))
                s_ll = (c_fp_t @ ll_weights_all[mi] + ll_const_all[mi]).cpu().numpy().astype(np.float64)
                s_cos = (cand_emb_all[loc_idx] @ q_spec_np[mi]).astype(np.float64)
                ll_acc[mid] += s_ll
                cos_acc[mid] += s_cos
            n_folds_ok += 1
        finally:
            del model
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()

    out_ll: dict[str, dict[str, float | None]] = {}
    out_cos: dict[str, dict[str, float | None]] = {}
    out_fused: dict[str, dict[str, float | None]] = {}
    inv_f = 1.0 / max(1, n_folds_ok)

    def _resolve_pair(a: float | None, b: float | None, da: float, db: float) -> tuple[float, float]:
        if a is None and b is None:
            return float(da), float(db)
        if a is not None and b is not None:
            return float(a), float(b)
        if a is not None:
            af = float(a)
            return af, max(0.0, 1.0 - af)
        bf = float(b)  # type: ignore[arg-type]
        return max(0.0, 1.0 - bf), bf

    pos_w_ll, pos_w_cos = _resolve_pair(w_ll_pos_only, w_cos_pos_only, w_ll, w_cos)
    nd_w_ll, nd_w_cos = _resolve_pair(w_ll_neg_dual, w_cos_neg_dual, w_ll, w_cos)
    pol_arr = arrays["polarity"]
    n_pos_only = 0
    n_neg_dual = 0

    for mi, mid in enumerate(valid_mids):
        cs = list(cands_by_mid[mid])
        ok = cand_ok_by_mid[mid]
        s_ll = np.where(ok, ll_acc[mid] * inv_f, np.nan)
        s_cos = np.where(ok, cos_acc[mid] * inv_f, np.nan)
        pols_m = pol_arr[mol_spec_lists[mi]]
        is_pos_only = bool(np.any(pols_m == 1) and not np.any(pols_m == 0))
        if is_pos_only:
            mw_ll, mw_cos = pos_w_ll, pos_w_cos
            n_pos_only += 1
        else:
            mw_ll, mw_cos = nd_w_ll, nd_w_cos
            n_neg_dual += 1
        s_f = mw_ll * _zscore_np(s_ll) + mw_cos * _zscore_np(s_cos)
        out_ll[mid] = {s: (float(v) if ok[i] and math.isfinite(float(v)) else None) for i, (s, v) in enumerate(zip(cs, s_ll))}
        out_cos[mid] = {s: (float(v) if ok[i] and math.isfinite(float(v)) else None) for i, (s, v) in enumerate(zip(cs, s_cos))}
        out_fused[mid] = {s: (float(v) if ok[i] and math.isfinite(float(v)) else None) for i, (s, v) in enumerate(zip(cs, s_f))}

    return {
        "ll": out_ll,
        "cos": out_cos,
        "fused": out_fused,
        "fp_cache": cache,
        "meta": {
            "status": "ok",
            "n_folds": n_folds_ok,
            "ckpts": [os.path.basename(p) for p in ckpts],
            "n_mols": len(valid_mids),
            "n_pos_only": n_pos_only,
            "n_neg_dual": n_neg_dual,
            "w_pos_only": [round(pos_w_ll, 4), round(pos_w_cos, 4)],
            "w_neg_dual": [round(nd_w_ll, 4), round(nd_w_cos, 4)],
            "n_spectra": int(arrays["peak_mz"].shape[0]),
            "n_unique_cands": n_active,
            "n_valid_cands": n_valid_active,
            "fp_cache_reused": bool(fp_cache is not None and t_fp == 0.0),
            "fp_seconds": round(t_fp, 3),
            "seconds": round(time.time() - t0, 2),
            "device": str(dev),
        },
    }


# ==============================================================================
# UPGRADE B2: DreaMS-FP-Pro Standalone Pure-PyTorch Backbone & Multi-Fold Inference
# ==============================================================================
class DreaMSFourierFeatures(nn.Module):
    """Exact DreaMS `lin_float_int` Fourier encoder (5,997 freqs -> 11,994 cos/sin dims, FP32)."""

    def __init__(self, x_min: float = 1e-4, x_max: float = 1000.0) -> None:
        super().__init__()
        freqs = [1.0 / (x_min * i) for i in range(2, math.ceil(1.0 / x_min), 2)] + [
            1.0 / (1.0 * i) for i in range(2, math.ceil(x_max), 1)
        ]
        b = torch.tensor(freqs, dtype=torch.float32).unsqueeze(0)  # (1, 5997)
        self.b = nn.Parameter(b, requires_grad=False)
        # Preserve exact pretrained alias parameter name for strict=True state_dict loading
        self.register_parameter("Fourier frequencies", self.b)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Always compute phase multiplication & trig in float32 for exact mDa mass-defect fidelity
        ang = (2.0 * math.pi) * (x.float() @ self.b.float())
        return torch.cat((torch.cos(ang), torch.sin(ang)), dim=-1).to(x.dtype)

    def num_features(self) -> int:
        return 2 * int(self.b.shape[1])


class DreaMSFeedForwardMLP(nn.Module):
    """Matches DreaMS `dreams.models.layers.feed_forward.FeedForward` state_dict keys exactly."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dim: int,
        depth: int,
        dropout: float = 0.1,
        act_last: bool = True,
        bias: bool = True,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        for l_idx in range(depth):
            d1 = hidden_dim if l_idx != 0 else in_dim
            d2 = hidden_dim if l_idx != depth - 1 else out_dim
            layers.append(nn.Linear(d1, d2, bias=bias))
            if l_idx != depth - 1:
                layers.append(nn.Dropout(p=dropout))
            if l_idx != depth - 1 or act_last:
                layers.append(nn.ReLU())
        self.ff = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ff(x)


class DreaMSMultiheadAttention(nn.Module):
    """Matches DreaMS `MultiheadAttention` (`no_transformer_bias=True`, Graphormer bias)."""

    def __init__(self, d_model: int = 1024, n_heads: int = 8, att_dropout: float = 0.1) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim ** -0.5
        self.dropout = att_dropout
        self.weights = nn.Parameter(torch.empty(4 * d_model, d_model))

    def forward(
        self,
        x: torch.Tensor,
        padding_mask: torch.Tensor | None,
        graphormer_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bs, n, d = x.shape
        q, k, v = F.linear(x, self.weights[: 3 * d]).chunk(3, dim=-1)
        q = q.reshape(bs, n, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(bs, n, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(bs, n, self.n_heads, self.head_dim).transpose(1, 2)

        # Compute attention logits + Graphormer bias + softmax in float32 (safe under FP16 T4 autocast!)
        att = torch.matmul(q.float(), k.float().transpose(-2, -1)) * self.scale
        if graphormer_bias is not None:
            att = att + graphormer_bias.float()
        if padding_mask is not None:
            att = att.masked_fill(padding_mask.unsqueeze(1).unsqueeze(-1), -1e9)
        att = F.softmax(att, dim=-1).to(v.dtype)
        att = F.dropout(att, p=self.dropout, training=self.training)
        out = torch.matmul(att, v)
        out = out.transpose(1, 2).contiguous().reshape(bs, n, d)
        return F.linear(out, self.weights[3 * d :])


class DreaMSTransformerFFN(nn.Module):
    """Matches DreaMS Transformer FFN (`in_proj`, `out_proj`, ReLU, no bias)."""

    def __init__(self, d_model: int = 1024, ff_dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = ff_dropout
        self.in_proj = nn.Linear(d_model, 4 * d_model, bias=False)
        self.out_proj = nn.Linear(4 * d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.relu(self.in_proj(x))
        y = F.dropout(y, p=self.dropout, training=self.training)
        return self.out_proj(y)


class DreaMSTransformerEncoder(nn.Module):
    """Matches DreaMS 7-layer Pre-Norm TransformerEncoder (`atts`, `ffs`, `scales`)."""

    def __init__(
        self,
        d_model: int = 1024,
        n_heads: int = 8,
        n_layers: int = 7,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.n_layers = n_layers
        self.residual_dropout = dropout
        self.atts = nn.ModuleList([DreaMSMultiheadAttention(d_model, n_heads, dropout) for _ in range(n_layers)])
        self.ffs = nn.ModuleList([DreaMSTransformerFFN(d_model, dropout) for _ in range(n_layers)])
        self.scales = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_layers * 2 + 1)])

    def forward(
        self,
        x: torch.Tensor,
        padding_mask: torch.Tensor,
        graphormer_bias: torch.Tensor,
    ) -> torch.Tensor:
        x = F.dropout(x, p=self.residual_dropout, training=self.training)
        for i in range(self.n_layers):
            res = x
            x = self.atts[i](self.scales[2 * i](x), padding_mask, graphormer_bias)
            x = res + F.dropout(x, p=self.residual_dropout, training=self.training)
            res = x
            x = self.ffs[i](self.scales[2 * i + 1](x))
            x = res + F.dropout(x, p=self.residual_dropout, training=self.training)
        return self.scales[-1](x)


class DreaMSBackbone(nn.Module):
    """Standalone pure-PyTorch 95.5M-param DreaMS backbone (0 external deps, O(B*L^2) Graphormer bias)."""

    def __init__(
        self,
        d_fourier: int = 980,
        d_peak: int = 44,
        ff_fourier_d: int = 512,
        ff_fourier_depth: int = 5,
        n_heads: int = 8,
        n_layers: int = 7,
        dropout: float = 0.1,
        max_mz: float = 1000.0,
    ) -> None:
        super().__init__()
        self.d_fourier = d_fourier
        self.d_peak = d_peak
        self.d_model = d_fourier + d_peak  # 1024
        self.max_mz = max_mz

        self.fourier_enc = DreaMSFourierFeatures(x_min=1e-4, x_max=max_mz)
        self.ff_fourier = DreaMSFeedForwardMLP(
            in_dim=self.fourier_enc.num_features(),
            out_dim=d_fourier,
            hidden_dim=ff_fourier_d,
            depth=ff_fourier_depth,
            dropout=dropout,
            act_last=True,
            bias=True,
        )
        self.ff_peak = DreaMSFeedForwardMLP(
            in_dim=2,
            out_dim=d_peak,
            hidden_dim=d_peak,
            depth=1,
            dropout=dropout,
            act_last=True,
            bias=True,
        )
        self.transformer_encoder = DreaMSTransformerEncoder(
            d_model=self.d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            dropout=dropout,
        )

    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        """spec: (N, 1 + L, 2) where [:, 0] = (prec_mz, 1.1) and [:, 1:] = (mz, rel_int), padded (0, 0)."""
        padding_mask = spec[:, :, 0] == 0
        norm_spec = torch.stack([spec[:, :, 0] / self.max_mz, spec[:, :, 1]], dim=-1)
        peak_embs = self.ff_peak(norm_spec)
        fourier_features = self.ff_fourier(self.fourier_enc(spec[..., [0]]))
        x = torch.cat([peak_embs, fourier_features], dim=-1)

        # Exact O(N * L^2) algebraic reduction of pairwise Graphormer m/z-diff attention bias
        f_sum = fourier_features.float().sum(dim=-1)
        graphormer_bias = (f_sum.unsqueeze(2) - f_sum.unsqueeze(1)).unsqueeze(1)
        return self.transformer_encoder(x, padding_mask, graphormer_bias)


class DreaMSFPPro(nn.Module):
    """Exact inference-parity DreaMS-FP-Pro architecture matching train_dreams_fp.py."""

    def __init__(
        self,
        adduct_vocab_size: int = 47,
        adduct_mult: np.ndarray | None = None,
        adduct_off: np.ndarray | None = None,
        adduct_chg: np.ndarray | None = None,
        d_head: int = 512,
        n_mol_heads: int = 8,
        d_mol_ff: int = 1536,
        n_mol_layers: int = 2,
        max_peaks: int = 60,
        dropout: float = 0.05,
        backbone_dropout: float = 0.10,
        eval_spec_chunk: int = 256,
    ) -> None:
        super().__init__()
        self.d_head = d_head
        self.d_backbone = 1024
        self.max_peaks = max_peaks
        self.adduct_vocab_size = adduct_vocab_size
        self.eval_spec_chunk = eval_spec_chunk

        self.backbone = DreaMSBackbone(dropout=backbone_dropout)

        if adduct_mult is None:
            adduct_mult, adduct_off, adduct_chg, _ = build_adduct_tables_inline()
            if len(adduct_mult) != adduct_vocab_size:
                adduct_mult = np.ones(adduct_vocab_size, dtype=np.float32)
                adduct_off = np.zeros(adduct_vocab_size, dtype=np.float32)
                adduct_chg = np.ones(adduct_vocab_size, dtype=np.float32)
        self.register_buffer("adduct_mult", torch.tensor(adduct_mult, dtype=torch.float32))
        self.register_buffer("adduct_off", torch.tensor(adduct_off, dtype=torch.float32))
        self.register_buffer("adduct_chg", torch.tensor(adduct_chg, dtype=torch.float32))

        self.mass_fourier = ExactMassFourierEncoder()
        self.adduct_emb = nn.Embedding(adduct_vocab_size + 1, 64)
        self.polarity_emb = nn.Embedding(2, 32)
        self.inst_emb = nn.Embedding(5, 32)

        self.spec_pool = AttentionPool(self.d_backbone)
        meta_dim = 64 + 32 + 32 + 11  # 139
        self.meta_mass_dim = meta_dim + self.mass_fourier.out_dim * 2  # 303
        self.spec_fusion = nn.Sequential(
            nn.Linear(2 * self.d_backbone + self.meta_mass_dim, d_head),
            RMSNorm(d_head),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_head, d_head),
            RMSNorm(d_head),
        )

        self.mol_cls_token = nn.Parameter(torch.randn(1, 1, d_head) * 0.02)
        self.bag_meta_proj = nn.Linear(meta_dim, d_head)
        self.mol_blocks = nn.ModuleList(
            [TransformerBlock(d_head, n_mol_heads, d_mol_ff, dropout=dropout) for _ in range(n_mol_layers)]
        )
        self.mol_norm = RMSNorm(d_head)
        self.mol_pool = AttentionPool(d_head)
        self.mol_out_proj = nn.Sequential(
            nn.Linear(2 * d_head, d_head),
            RMSNorm(d_head),
            nn.SiLU(),
            nn.Linear(d_head, d_head),
            RMSNorm(d_head),
        )

        self.fp_head = nn.Linear(d_head, FP_TOTAL_BITS)
        self.spec_contrast_proj = nn.Sequential(
            nn.Linear(d_head, d_head),
            nn.SiLU(),
            nn.Linear(d_head, d_head),
        )
        self.mol_encoder = MolEncoder(d_hidden=1024, d_out=d_head, dropout=0.10)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07), dtype=torch.float32))

    def _prepare_dreams_tokens(
        self,
        peak_mz: torch.Tensor,
        peak_int: torch.Tensor,
        precursor_mz: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert packed (N, L) peaks -> DreaMS (N, 1 + max_peaks, 2) tokens + peak_valid mask."""
        N, L = peak_mz.shape
        device = peak_mz.device
        pmz = peak_mz.float()
        pint = peak_int.float().clamp(min=0.0, max=1.0)
        valid = (pmz > 0.0) & (pint > 0.0)

        k = min(self.max_peaks, L)
        if L > k:
            score = pint.masked_fill(~valid, -1.0)
            _, top_idx = torch.topk(score, k=k, dim=-1, largest=True, sorted=False)
            pmz = torch.gather(pmz, 1, top_idx)
            pint = torch.gather(pint, 1, top_idx)
            valid = torch.gather(valid, 1, top_idx)

        sort_key = torch.where(valid, pmz, torch.full_like(pmz, 1e9))
        order = torch.argsort(sort_key, dim=-1)
        pmz = torch.gather(pmz, 1, order)
        pint = torch.gather(pint, 1, order)
        valid = torch.gather(valid, 1, order)

        pmz = torch.where(valid, pmz, torch.zeros_like(pmz))
        pint = torch.where(valid, pint, torch.zeros_like(pint))

        mx = pint.max(dim=-1, keepdim=True).values.clamp(min=1e-6)
        pint = torch.where(valid, pint / mx, torch.zeros_like(pint))

        prec_tok = torch.stack(
            [precursor_mz.float().clamp(min=1.0), torch.full((N,), 1.1, device=device, dtype=torch.float32)],
            dim=-1,
        ).unsqueeze(1)
        peak_toks = torch.stack([pmz, pint], dim=-1)
        spec = torch.cat([prec_tok, peak_toks], dim=1)
        return spec, valid

    def _encode_spectra_chunk(
        self,
        peak_mz: torch.Tensor,
        peak_int: torch.Tensor,
        n_peaks: torch.Tensor,
        precursor_mz: torch.Tensor,
        adduct_id: torch.Tensor,
        polarity: torch.Tensor,
        ce_ev: torch.Tensor,
        ce_is_merged: torch.Tensor,
        ce_min: torch.Tensor,
        ce_max: torch.Tensor,
        inst_id: torch.Tensor,
        base_peak_log: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        aid_clamped = adduct_id.long().clamp(0, self.adduct_vocab_size - 1)
        a_mult = self.adduct_mult[aid_clamped]
        a_off = self.adduct_off[aid_clamped]
        a_chg = self.adduct_chg[aid_clamped]
        implied_mass = ((precursor_mz.float() * a_chg - a_off) / a_mult).clamp(min=10.0, max=3000.0)

        spec_toks, peak_valid = self._prepare_dreams_tokens(peak_mz, peak_int, precursor_mz)
        h_seq = self.backbone(spec_toks)  # (N, 1+k, 1024)
        h_prec = h_seq[:, 0, :]
        h_pool = self.spec_pool(h_seq[:, 1:, :], peak_valid)

        add_e = self.adduct_emb(aid_clamped)
        pol_e = self.polarity_emb(polarity.long().clamp(0, 1))
        inst_e = self.inst_emb(inst_id.long().clamp(0, 4))

        ce_f = ce_ev.float()
        ce_miss = (ce_f < 0.0).float()
        ce_norm = torch.where(ce_f >= 0.0, ce_f.clamp(0.0, 150.0) / 100.0, torch.zeros_like(ce_f))
        cemin_f = ce_min.float()
        cemin_norm = torch.where(cemin_f >= 0.0, cemin_f.clamp(0.0, 150.0) / 100.0, torch.zeros_like(cemin_f))
        cemax_f = ce_max.float()
        cemax_norm = torch.where(cemax_f >= 0.0, cemax_f.clamp(0.0, 150.0) / 100.0, torch.zeros_like(cemax_f))

        bpi_f = base_peak_log.float()
        bpi_miss = (bpi_f < 0.0).float()
        bpi_norm = torch.where(bpi_f >= 0.0, bpi_f.clamp(0.0, 25.0) / 20.0, torch.zeros_like(bpi_f))
        npk_norm = torch.log1p(n_peaks.float()) / math.log(MAX_PEAKS + 1.0)

        meta_scalars = torch.stack(
            [
                ce_miss, ce_norm, cemin_norm, cemax_norm, ce_is_merged.float(),
                bpi_miss, bpi_norm, npk_norm,
                precursor_mz.float() / 1000.0,
                implied_mass / 1000.0,
                (implied_mass - torch.round(implied_mass)) * 2.0,
            ],
            dim=-1,
        )
        meta_vec = torch.cat([add_e, pol_e, inst_e, meta_scalars], dim=-1)  # (N, 139)
        prec_f = self.mass_fourier(precursor_mz.float())
        impm_f = self.mass_fourier(implied_mass)

        fused_in = torch.cat(
            [h_prec, h_pool, prec_f.to(h_prec.dtype), impm_f.to(h_prec.dtype), meta_vec.to(h_prec.dtype)],
            dim=-1,
        )
        z_s = self.spec_fusion(fused_in)
        return z_s, meta_vec

    def encode_spectra(self, batch: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        N = int(batch["peak_mz"].shape[0])
        if (not self.training) and N > self.eval_spec_chunk:
            z_chunks, m_chunks = [], []
            for i0 in range(0, N, self.eval_spec_chunk):
                i1 = min(N, i0 + self.eval_spec_chunk)
                zc, mc = self._encode_spectra_chunk(
                    peak_mz=batch["peak_mz"][i0:i1],
                    peak_int=batch["peak_int"][i0:i1],
                    n_peaks=batch["n_peaks"][i0:i1],
                    precursor_mz=batch["precursor_mz"][i0:i1],
                    adduct_id=batch["adduct_id"][i0:i1],
                    polarity=batch["polarity"][i0:i1],
                    ce_ev=batch["ce_ev"][i0:i1],
                    ce_is_merged=batch["ce_is_merged"][i0:i1],
                    ce_min=batch["ce_min"][i0:i1],
                    ce_max=batch["ce_max"][i0:i1],
                    inst_id=batch["inst_id"][i0:i1],
                    base_peak_log=batch["base_peak_log"][i0:i1],
                )
                z_chunks.append(zc)
                m_chunks.append(mc)
            return torch.cat(z_chunks, dim=0), torch.cat(m_chunks, dim=0)

        return self._encode_spectra_chunk(
            peak_mz=batch["peak_mz"],
            peak_int=batch["peak_int"],
            n_peaks=batch["n_peaks"],
            precursor_mz=batch["precursor_mz"],
            adduct_id=batch["adduct_id"],
            polarity=batch["polarity"],
            ce_ev=batch["ce_ev"],
            ce_is_merged=batch["ce_is_merged"],
            ce_min=batch["ce_min"],
            ce_max=batch["ce_max"],
            inst_id=batch["inst_id"],
            base_peak_log=batch["base_peak_log"],
        )

    def aggregate_molecule(
        self,
        z_s: torch.Tensor,
        meta_vec: torch.Tensor,
        bag_mol_idx: torch.Tensor,
        bag_slot_idx: torch.Tensor,
        n_mols: int,
        max_bag: int,
    ) -> torch.Tensor:
        device = z_s.device
        D = z_s.shape[-1]

        spec_tok = z_s + self.bag_meta_proj(meta_vec.to(z_s.dtype))
        bag_x = torch.zeros((n_mols, max_bag, D), dtype=spec_tok.dtype, device=device)
        bag_valid = torch.zeros((n_mols, max_bag), dtype=torch.bool, device=device)
        bag_x[bag_mol_idx, bag_slot_idx] = spec_tok
        bag_valid[bag_mol_idx, bag_slot_idx] = True

        mol_cls = self.mol_cls_token.expand(n_mols, 1, D).to(bag_x.dtype)
        x = torch.cat([mol_cls, bag_x], dim=1)
        cls_valid = torch.ones((n_mols, 1), dtype=torch.bool, device=device)
        full_valid = torch.cat([cls_valid, bag_valid], dim=1)
        attn_bias = torch.zeros((n_mols, 1, 1, 1 + max_bag), dtype=x.dtype, device=device)
        attn_bias.masked_fill_(~full_valid.unsqueeze(1).unsqueeze(2), -1e4)

        for blk in self.mol_blocks:
            x = blk(x, attn_mask=attn_bias)

        x = self.mol_norm(x)
        cls_out = x[:, 0, :]
        pool_out = self.mol_pool(x[:, 1:, :], bag_valid)
        return self.mol_out_proj(torch.cat([cls_out, pool_out], dim=-1))

    def forward_spectra_to_mol(self, batch: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z_s, meta_vec = self.encode_spectra(batch)
        h_mol = self.aggregate_molecule(
            z_s=z_s,
            meta_vec=meta_vec,
            bag_mol_idx=batch["bag_mol_idx"],
            bag_slot_idx=batch["bag_slot_idx"],
            n_mols=int(batch["n_mols"]),
            max_bag=int(batch["max_bag"]),
        )
        mol_fp_logits = self.fp_head(h_mol)
        spec_fp_logits = self.fp_head(z_s)
        q_spec = F.normalize(self.spec_contrast_proj(h_mol).float(), dim=-1)
        return mol_fp_logits, q_spec, spec_fp_logits

    def encode_molecules(
        self,
        fp_bits: torch.Tensor,
        exact_mass: torch.Tensor,
        formula_feat: torch.Tensor,
    ) -> torch.Tensor:
        return self.mol_encoder(fp_bits, exact_mass, formula_feat)


def load_dreams_checkpoint(
    ckpt_path: str,
    device: torch.device,
    eval_spec_chunk: int = 256,
) -> DreaMSFPPro:
    """Load a DreaMS-FP-Pro checkpoint (fp32 or fp16) strictly (`strict=True`) into eval mode."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck.get("config") or {}
    sd = ck["state_dict"]
    adduct_mult, adduct_off, adduct_chg, n_add = build_adduct_tables_inline()
    vocab_sz = int(cfg.get("adduct_vocab_size", n_add))
    model = DreaMSFPPro(
        adduct_vocab_size=vocab_sz,
        adduct_mult=adduct_mult if vocab_sz == n_add else None,
        adduct_off=adduct_off if vocab_sz == n_add else None,
        adduct_chg=adduct_chg if vocab_sz == n_add else None,
        d_head=int(cfg.get("d_head", 512)),
        n_mol_heads=int(cfg.get("n_mol_heads", 8)),
        d_mol_ff=int(cfg.get("d_mol_ff", 1536)),
        n_mol_layers=int(cfg.get("n_mol_layers", 2)),
        max_peaks=int(cfg.get("max_peaks", 60)),
        dropout=float(cfg.get("dropout", 0.05)),
        backbone_dropout=float(cfg.get("backbone_dropout", 0.10)),
        eval_spec_chunk=int(eval_spec_chunk),
    )
    model.load_state_dict(sd, strict=True)
    model = model.to(device).eval()
    return model


@torch.no_grad()
def run_dreams_fp_pro(
    test_df: Any,
    cands_by_mid: Mapping[str, Sequence[str]],
    model_dir: str | Path = DEFAULT_MODEL_DIR,
    ckpt_paths: Sequence[str] | None = None,
    device: str | torch.device | None = None,
    w_ll: float = 0.50,
    w_cos: float = 0.50,
    apply_timstof_pos_efix: bool = True,
    mask_domain_shortcuts: bool = True,
    canonicalize_tautomer: bool = True,
    mol_batch_size: int = 64,
    cand_batch_size: int = 2048,
    eval_spec_chunk: int = 256,
    fp_cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run 1..K-fold DreaMS-FP-Pro inference on all molecules & candidate SMILES.

    Reuses the shared 8,359-bit RDKit FP + 27-d formula cache (`fp_cache`) from
    `featurize_candidates_8359` / `run_spec2fp_pro` to cut duplicate RDKit work to zero!

    Returns:
      {
        "d_cos":    {mid: {smi: float | None}},  # contrastive cosine (primary diversity signal!)
        "d_ll":     {mid: {smi: float | None}},  # exact Bernoulli LL
        "cos":      alias of d_cos,
        "ll":       alias of d_ll,
        "fused":    {mid: {smi: float | None}},
        "fp_cache": cache_dict,
        "meta":     {...},
      }
    """
    t0 = time.time()
    ckpts = list(ckpt_paths) if ckpt_paths is not None else discover_dreams_checkpoints(model_dir)
    if not ckpts:
        return {
            "d_cos": {}, "d_ll": {}, "cos": {}, "ll": {}, "fused": {}, "fp_cache": fp_cache,
            "meta": {"status": "no_checkpoints", "n_folds": 0, "seconds": 0.0},
        }

    if device is None:
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)
    use_amp = dev.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    wanted_mids = [str(m) for m in cands_by_mid.keys() if cands_by_mid.get(m)]
    valid_mids, arrays, mol_spec_lists = _pack_test_df_for_spec2fp(
        test_df,
        wanted_mids,
        apply_timstof_pos_efix=apply_timstof_pos_efix,
        mask_domain_shortcuts=mask_domain_shortcuts,
    )
    if not valid_mids:
        return {
            "d_cos": {}, "d_ll": {}, "cos": {}, "ll": {}, "fused": {}, "fp_cache": fp_cache,
            "meta": {"status": "no_valid_spectra", "n_folds": len(ckpts), "seconds": round(time.time() - t0, 2)},
        }

    cache, t_fp = _ensure_fp_cache(
        cands_by_mid=cands_by_mid,
        valid_mids=valid_mids,
        fp_cache=fp_cache,
        canonicalize_tautomer=canonicalize_tautomer,
    )
    smi_to_u: dict[str, int] = cache["smi_to_u"]
    fp_packed: np.ndarray = cache["fp_packed"]
    cand_mass: np.ndarray = cache["exact_mass"]
    cand_form: np.ndarray = cache["formula_feat"]
    cand_valid: np.ndarray = cache["valid"]

    unpacker = GPUFPUnpacker().to(dev)
    n_mols = len(valid_mids)

    ll_acc: dict[str, np.ndarray] = {}
    cos_acc: dict[str, np.ndarray] = {}
    cand_u_by_mid: dict[str, np.ndarray] = {}
    cand_ok_by_mid: dict[str, np.ndarray] = {}
    active_u_set: set[int] = set()
    for mid in valid_mids:
        cs = list(cands_by_mid[mid])
        u_idx = np.array([smi_to_u[s] for s in cs], dtype=np.int64)
        cand_u_by_mid[mid] = u_idx
        cand_ok_by_mid[mid] = cand_valid[u_idx]
        active_u_set.update(u_idx.tolist())
        ll_acc[mid] = np.zeros(len(cs), dtype=np.float64)
        cos_acc[mid] = np.zeros(len(cs), dtype=np.float64)

    active_u = np.array(sorted(active_u_set), dtype=np.int64)
    n_active = len(active_u)
    u_to_local = {int(u): i for i, u in enumerate(active_u)}
    cand_local_by_mid = {
        mid: np.array([u_to_local[int(u)] for u in u_idx], dtype=np.int64)
        for mid, u_idx in cand_u_by_mid.items()
    }
    act_fp = fp_packed[active_u]
    act_mass = cand_mass[active_u]
    act_form = cand_form[active_u]
    n_valid_active = int(cand_valid[active_u].sum()) if n_active > 0 else 0

    n_folds_ok = 0
    for ck_p in ckpts:
        model = load_dreams_checkpoint(ck_p, dev, eval_spec_chunk=eval_spec_chunk)
        try:
            fp_logits_parts: list[torch.Tensor] = []
            q_spec_parts: list[torch.Tensor] = []
            for m0 in range(0, n_mols, mol_batch_size):
                m1 = min(n_mols, m0 + mol_batch_size)
                ord_list: list[int] = []
                bag_mol: list[int] = []
                bag_slot: list[int] = []
                max_bag = 1
                for local_mi, global_mi in enumerate(range(m0, m1)):
                    s_ids = mol_spec_lists[global_mi]
                    if len(s_ids) > max_bag:
                        max_bag = len(s_ids)
                    for slot_i, sid in enumerate(s_ids):
                        ord_list.append(sid)
                        bag_mol.append(local_mi)
                        bag_slot.append(slot_i)
                ord_arr = np.array(ord_list, dtype=np.int64)
                batch = {
                    k: torch.from_numpy(v[ord_arr]).to(dev, non_blocking=True)
                    for k, v in arrays.items()
                }
                batch["bag_mol_idx"] = torch.tensor(bag_mol, dtype=torch.long, device=dev)
                batch["bag_slot_idx"] = torch.tensor(bag_slot, dtype=torch.long, device=dev)
                batch["n_mols"] = m1 - m0
                batch["max_bag"] = max_bag

                with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                    fpl, qs, _ = model.forward_spectra_to_mol(batch)
                fp_logits_parts.append(fpl.float())
                q_spec_parts.append(qs.float())

            fp_logits_all = torch.cat(fp_logits_parts, dim=0)  # (n_mols, 8359)
            q_spec_all = torch.cat(q_spec_parts, dim=0)        # (n_mols, 512)
            log_p = F.logsigmoid(fp_logits_all)
            log_1mp = F.logsigmoid(-fp_logits_all)
            ll_weights_all = log_p - log_1mp
            ll_const_all = log_1mp.sum(dim=-1)

            cand_emb_chunks: list[np.ndarray] = []
            for i0 in range(0, n_active, cand_batch_size):
                i1 = min(n_active, i0 + cand_batch_size)
                fp_b = unpacker(torch.from_numpy(act_fp[i0:i1]).to(dev))
                m_b = torch.from_numpy(act_mass[i0:i1]).to(dev)
                f_b = torch.from_numpy(act_form[i0:i1]).to(dev)
                with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                    e_b = model.encode_molecules(fp_b, m_b, f_b)
                cand_emb_chunks.append(e_b.float().cpu().numpy())
            cand_emb_all = (
                np.concatenate(cand_emb_chunks, axis=0)
                if cand_emb_chunks
                else np.zeros((0, 512), dtype=np.float32)
            )
            q_spec_np = q_spec_all.cpu().numpy()

            for mi, mid in enumerate(valid_mids):
                loc_idx = cand_local_by_mid[mid]
                if len(loc_idx) == 0:
                    continue
                c_fp_t = unpacker(torch.from_numpy(act_fp[loc_idx]).to(dev))
                s_ll = (c_fp_t @ ll_weights_all[mi] + ll_const_all[mi]).cpu().numpy().astype(np.float64)
                s_cos = (cand_emb_all[loc_idx] @ q_spec_np[mi]).astype(np.float64)
                ll_acc[mid] += s_ll
                cos_acc[mid] += s_cos
            n_folds_ok += 1
        finally:
            del model
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()

    out_ll: dict[str, dict[str, float | None]] = {}
    out_cos: dict[str, dict[str, float | None]] = {}
    out_fused: dict[str, dict[str, float | None]] = {}
    inv_f = 1.0 / max(1, n_folds_ok)
    for mid in valid_mids:
        cs = list(cands_by_mid[mid])
        ok = cand_ok_by_mid[mid]
        s_ll = np.where(ok, ll_acc[mid] * inv_f, np.nan)
        s_cos = np.where(ok, cos_acc[mid] * inv_f, np.nan)
        s_f = w_ll * _zscore_np(s_ll) + w_cos * _zscore_np(s_cos)
        out_ll[mid] = {s: (float(v) if ok[i] and math.isfinite(float(v)) else None) for i, (s, v) in enumerate(zip(cs, s_ll))}
        out_cos[mid] = {s: (float(v) if ok[i] and math.isfinite(float(v)) else None) for i, (s, v) in enumerate(zip(cs, s_cos))}
        out_fused[mid] = {s: (float(v) if ok[i] and math.isfinite(float(v)) else None) for i, (s, v) in enumerate(zip(cs, s_f))}

    return {
        "d_cos": out_cos,
        "d_ll": out_ll,
        "cos": out_cos,
        "ll": out_ll,
        "fused": out_fused,
        "fp_cache": cache,
        "meta": {
            "status": "ok",
            "n_folds": n_folds_ok,
            "ckpts": [os.path.basename(p) for p in ckpts],
            "n_mols": len(valid_mids),
            "n_spectra": int(arrays["peak_mz"].shape[0]),
            "n_unique_cands": n_active,
            "n_valid_cands": n_valid_active,
            "fp_cache_reused": bool(fp_cache is not None and t_fp == 0.0),
            "fp_seconds": round(t_fp, 3),
            "seconds": round(time.time() - t0, 2),
            "device": str(dev),
        },
    }


# ==============================================================================
# UPGRADE F: IsomerCross-Pro Bi-Directional Physics Cross-Attention Reranker
# ==============================================================================
ICX_H_MASS = 1.00782503223
ICX_PROTON_MASS = 1.00727646662
ICX_MAX_ATOMS = 64
ICX_MAX_CLEAVE = 40
ICX_MAX_SPECS = 6
ICX_MAX_PEAKS = 48
ICX_FP_DIM = 2048 + 167  # 2215

ICX_ADDUCT_LIST: list[str] = [
    "[M+H]+", "[M-H]-", "[M+Na]+", "[M+CHO2]-", "[M+NH4]+",
    "[M+Cl]-", "[M+K]+", "[M-H2O+H]+", "[M-H4O2+H]+", "[M-H2O-H]-",
]
ICX_ADDUCT_TO_ID: dict[str, int] = {a: i for i, a in enumerate(ICX_ADDUCT_LIST)}
ICX_ADDUCT_ALIAS: dict[str, str] = {
    "[M-H-H2O]-": "[M-H2O-H]-",
    "[M-H2O-H]1-": "[M-H2O-H]-",
    "[M+CH2O2-H]-": "[M+CHO2]-",
    "[M+CH2O2-H]1-": "[M+CHO2]-",
    "[M+FA-H]-": "[M+CHO2]-",
    "[M+HCOO]-": "[M+CHO2]-",
    "[M+HCOOH-H]-": "[M+CHO2]-",
    "[M+H-H2O]+": "[M-H2O+H]+",
    "[M-H2O+H]1+": "[M-H2O+H]+",
    "[M-2H2O+H]+": "[M-H4O2+H]+",
    "[M+H-2H2O]+": "[M-H4O2+H]+",
    "[M+H]1+": "[M+H]+",
    "[M-H]1-": "[M-H]-",
    "[M+Na]1+": "[M+Na]+",
    "[M+NH4]1+": "[M+NH4]+",
    "[M+H4N]+": "[M+NH4]+",
    "[M+Cl]1-": "[M+Cl]-",
    "[M+K]1+": "[M+K]+",
}
ICX_ADDUCT_SHIFT: dict[str, float] = {
    "[M+H]+": 1.007276,
    "[M-H]-": -1.007276,
    "[M+Na]+": 22.989218,
    "[M+CHO2]-": 44.998201,
    "[M+NH4]+": 18.033823,
    "[M+Cl]-": 34.969402,
    "[M+K]+": 38.963158,
    "[M-H2O+H]+": -17.003288,
    "[M-H4O2+H]+": -35.013853,
    "[M-H2O-H]-": -19.018940,
}
ICX_NEG_ADDUCTS = frozenset({"[M-H]-", "[M+Cl]-", "[M-H2O-H]-", "[M+CHO2]-"})
ICX_INST_TO_ID: dict[str, int] = {"QTOF": 0, "Orbitrap": 1}
ICX_ATOM_Z_MAP: dict[int, int] = {
    6: 0, 7: 1, 8: 2, 9: 3, 15: 4, 16: 5, 17: 6, 35: 7, 53: 8, 5: 9, 14: 10, 34: 11,
}
ICX_MONO_MASS: dict[int, float] = {
    1: 1.00782503, 5: 11.00930536, 6: 12.0000000, 7: 14.00307400, 8: 15.99491462,
    9: 18.99840316, 14: 27.97692653, 15: 30.97376200, 16: 31.97207117,
    17: 34.96885268, 34: 79.9165218, 35: 78.9183376, 53: 126.9044719,
}

_ICX_MORGAN_GEN: Any = None
_ICX_RDKIT_READY: bool = False


def _icx_no_autocast(dev_type: str):
    if dev_type == "cuda":
        return torch.amp.autocast(device_type="cuda", enabled=False)
    return contextlib.nullcontext()


def _icx_init_rdkit() -> None:
    global _ICX_MORGAN_GEN, _ICX_RDKIT_READY
    if not _ICX_RDKIT_READY:
        from rdkit import RDLogger
        from rdkit.Chem import rdFingerprintGenerator
        RDLogger.DisableLog("rdApp.*")
        _ICX_MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        _ICX_RDKIT_READY = True


def icx_norm_adduct(ad: str | None) -> str:
    s = str(ad or "").strip()
    s = ICX_ADDUCT_ALIAS.get(s, s)
    return s if s in ICX_ADDUCT_TO_ID else "[M+H]+"


def _icx_instr_token(instr_raw: Any) -> str:
    if instr_raw is None or (isinstance(instr_raw, float) and math.isnan(instr_raw)):
        return "QTOF"
    t = str(instr_raw).strip().lower()
    if any(k in t for k in ("orbitrap", "qft", "ftms", "hybrid ft", "itft", "exactive", "ft-icr", "fticr")):
        return "Orbitrap"
    return "QTOF"


def _icx_spectrum_ce(ce_ev: Any, ce_orig: Any, ce_units: Any) -> float:
    ce_val = float("nan")
    if isinstance(ce_units, str) and ce_units.strip() == "NCE":
        if ce_orig is not None:
            nums = [float(x) for x in re.findall(r"[0-9]+\.?[0-9]*", str(ce_orig))]
            if nums:
                ce_val = float(np.mean(nums))
    else:
        if ce_ev is not None:
            if isinstance(ce_ev, (int, float)):
                fv = float(ce_ev)
                if math.isfinite(fv):
                    ce_val = fv
            else:
                try:
                    vals = [float(v) for v in ce_ev if v is not None and math.isfinite(float(v))]
                    if vals:
                        ce_val = float(np.mean(vals))
                except TypeError:
                    pass
    if not math.isfinite(ce_val):
        return 30.0
    ceb = float(np.round(ce_val / 5.0) * 5.0)
    if ceb < 5.0:
        ceb = 5.0
    return ceb


def _icx_clean_target_peaks(
    mz: Any,
    it: Any,
    prec: float,
    max_peaks: int = 128,
) -> np.ndarray | None:
    """Exact parity with train_glacier_posneg.clean_target_peaks (safe fallback if 1-2 peaks)."""
    mz_a = np.asarray(mz, dtype=np.float64)
    it_a = np.asarray(it, dtype=np.float64)
    n = min(len(mz_a), len(it_a))
    if n == 0:
        return None
    mz_a, it_a = mz_a[:n], it_a[:n]
    m = np.isfinite(mz_a) & np.isfinite(it_a) & (mz_a > 0.0) & (mz_a <= prec + 2.0) & (it_a > 0.0)
    if not np.any(m):
        return None
    mz_a, it_a = mz_a[m], it_a[m]
    mx = float(it_a.max())
    if mx <= 0.0 or not math.isfinite(mx):
        return None
    it_a = it_a / mx
    keep = it_a >= 0.002
    if np.any(keep):
        mz_a, it_a = mz_a[keep], it_a[keep]
    if len(mz_a) == 0:
        return None
    if len(mz_a) > max_peaks:
        idx = np.argsort(-it_a)[:max_peaks]
        mz_a, it_a = mz_a[idx], it_a[idx]
    o = np.argsort(mz_a)
    return np.stack([mz_a[o], it_a[o]], axis=-1).astype(np.float32)


def _icx_empty_cand_feat() -> dict[str, Any]:
    return {
        "valid": False,
        "n_atoms": 1,
        "atom_z": np.zeros(ICX_MAX_ATOMS, dtype=np.int64),
        "atom_f": np.zeros((ICX_MAX_ATOMS, 10), dtype=np.float32),
        "bond": np.zeros((ICX_MAX_ATOMS, ICX_MAX_ATOMS), dtype=np.uint8),
        "spd": np.full((ICX_MAX_ATOMS, ICX_MAX_ATOMS), 6, dtype=np.uint8),
        "n_cleave": 0,
        "cleave_mass": np.zeros(ICX_MAX_CLEAVE, dtype=np.float32),
        "cleave_f": np.zeros((ICX_MAX_CLEAVE, 6), dtype=np.float32),
        "cleave_ep": np.full((ICX_MAX_CLEAVE, 2), -1, dtype=np.int16),
        "fp": np.zeros(ICX_FP_DIM, dtype=np.uint8),
        "exact_mw": 200.0,
    }


@functools.lru_cache(maxsize=65536)
def icx_featurize_candidate(smi: str) -> dict[str, Any]:
    """RDKit graph + O(N) DFS 1/2-bond cleavage masses + Morgan r=2 2048 & MACCS 167."""
    _icx_init_rdkit()
    from rdkit import Chem
    from rdkit.Chem import Descriptors, MACCSkeys

    if not isinstance(smi, str) or not smi:
        return _icx_empty_cand_feat()
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return _icx_empty_cand_feat()
    mol = Chem.RemoveHs(mol)
    n_tot = mol.GetNumAtoms()
    if n_tot == 0:
        return _icx_empty_cand_feat()

    exact_mw = float(Descriptors.ExactMolWt(mol))
    n = min(n_tot, ICX_MAX_ATOMS)

    fp = np.zeros(ICX_FP_DIM, dtype=np.uint8)
    fp[:2048] = _ICX_MORGAN_GEN.GetFingerprintAsNumPy(mol)
    for bit in MACCSkeys.GenMACCSKeys(mol).GetOnBits():
        if bit < 167:
            fp[2048 + bit] = 1

    min_ring = [0] * n_tot
    for ring in mol.GetRingInfo().AtomRings():
        rl = len(ring)
        for idx in ring:
            if min_ring[idx] == 0 or rl < min_ring[idx]:
                min_ring[idx] = rl

    atom_z = np.zeros(ICX_MAX_ATOMS, dtype=np.int64)
    atom_f = np.zeros((ICX_MAX_ATOMS, 10), dtype=np.float32)
    atom_mass, atom_in_ring, atom_hetero = [0.0] * n_tot, [False] * n_tot, [False] * n_tot
    hyb_map = {
        Chem.rdchem.HybridizationType.SP: 1.0,
        Chem.rdchem.HybridizationType.SP2: 2.0,
        Chem.rdchem.HybridizationType.SP3: 3.0,
        Chem.rdchem.HybridizationType.SP3D: 4.0,
        Chem.rdchem.HybridizationType.SP3D2: 5.0,
    }
    pt = Chem.GetPeriodicTable()
    for i, a in enumerate(mol.GetAtoms()):
        z, nh = a.GetAtomicNum(), a.GetTotalNumHs()
        m_a = ICX_MONO_MASS.get(z, pt.GetMostCommonIsotopeMass(z))
        atom_mass[i] = m_a + nh * ICX_H_MASS
        ir = a.IsInRing()
        atom_in_ring[i], atom_hetero[i] = ir, (z != 6)
        if i < n:
            atom_z[i] = ICX_ATOM_Z_MAP.get(z, 12)
            atom_f[i] = (
                min(a.GetDegree(), 6) / 6.0,
                max(-2, min(2, a.GetFormalCharge())) / 2.0,
                hyb_map.get(a.GetHybridization(), 0.0) / 5.0,
                1.0 if a.GetIsAromatic() else 0.0,
                min(nh, 4) / 4.0,
                1.0 if ir else 0.0,
                min(min_ring[i], 8) / 8.0,
                m_a / 100.0,
                1.0 if (z in (7, 8) and nh > 0) else 0.0,
                1.0 if (z in (7, 8, 9)) else 0.0,
            )

    bond_mat = np.zeros((ICX_MAX_ATOMS, ICX_MAX_ATOMS), dtype=np.uint8)
    for i in range(n):
        bond_mat[i, i] = 5
    adj: list[list[tuple[int, bool, bool]]] = [[] for _ in range(n_tot)]
    bt_map = {
        Chem.rdchem.BondType.SINGLE: 1,
        Chem.rdchem.BondType.DOUBLE: 2,
        Chem.rdchem.BondType.TRIPLE: 3,
        Chem.rdchem.BondType.AROMATIC: 4,
    }
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bt = bt_map.get(b.GetBondType(), 1)
        is_s, in_r = (bt == 1), b.IsInRing()
        adj[u].append((v, is_s, in_r))
        adj[v].append((u, is_s, in_r))
        if u < n and v < n:
            bond_mat[u, v] = bond_mat[v, u] = bt

    spd_mat = np.full((ICX_MAX_ATOMS, ICX_MAX_ATOMS), 6, dtype=np.uint8)
    spd_mat[:n, :n] = np.minimum(Chem.GetDistanceMatrix(mol)[:n, :n], 6.0).astype(np.uint8)

    # O(N) iterative DFS for all acyclic single-bond subtree masses
    visited, parent = [False] * n_tot, [-1] * n_tot
    tin, tout, sub_mass = [0] * n_tot, [0] * n_tot, [0.0] * n_tot
    bridges: list[tuple[int, int, float, int, int, float]] = []
    timer = 0
    for root in range(n_tot):
        if visited[root]:
            continue
        order, stack = [], [(root, -1, 0)]
        visited[root] = True
        while stack:
            u, p, st = stack.pop()
            if st == 0:
                timer += 1
                tin[u], parent[u] = timer, p
                stack.append((u, p, 1))
                for v, _, _ in adj[u]:
                    if not visited[v]:
                        visited[v] = True
                        stack.append((v, u, 0))
            else:
                tout[u] = timer
                order.append(u)
        comp_mass = sum(atom_mass[x] for x in order)
        for u in order:
            sm = atom_mass[u]
            for v, is_s, in_r in adj[u]:
                if parent[v] == u:
                    sm += sub_mass[v]
                    if is_s and not in_r:
                        bridges.append((u, v, sub_mass[v], tin[v], tout[v], comp_mass))
            sub_mass[u] = sm

    cleave_mass = np.zeros(ICX_MAX_CLEAVE, dtype=np.float32)
    cleave_f = np.zeros((ICX_MAX_CLEAVE, 6), dtype=np.float32)
    cleave_ep = np.full((ICX_MAX_CLEAVE, 2), -1, dtype=np.int16)
    seen_bins: set[int] = set()
    kc, inv_mw = 0, 1.0 / max(exact_mw, 1.0)

    def _add(m_val: float, u_i: int, v_i: int, is_two: float) -> None:
        nonlocal kc
        if kc >= ICX_MAX_CLEAVE or m_val < 14.0 or m_val > exact_mw - 1.0:
            return
        bkey = int(round(m_val * 500.0))
        if bkey in seen_bins:
            return
        seen_bins.add(bkey)
        cleave_mass[kc] = m_val
        cleave_f[kc] = (
            m_val / 500.0,
            max(exact_mw - m_val, 0.0) / 500.0,
            m_val * inv_mw,
            is_two,
            1.0 if (atom_hetero[u_i] or atom_hetero[v_i]) else 0.0,
            1.0 if (atom_in_ring[u_i] or atom_in_ring[v_i]) else 0.0,
        )
        cleave_ep[kc, 0] = u_i if u_i < n else -1
        cleave_ep[kc, 1] = v_i if v_i < n else -1
        kc += 1

    for u, v, sm, _, _, cm in bridges:
        _add(sm, u, v, 0.0)
        _add(cm - sm, u, v, 0.0)
    if kc < ICX_MAX_CLEAVE and len(bridges) >= 2:
        for i, (ui, vi, smi, ti_in, ti_out, cmi) in enumerate(bridges):
            for j, (uj, vj, smj, tj_in, tj_out, _) in enumerate(bridges):
                if i == j or kc >= ICX_MAX_CLEAVE:
                    break
                if ti_in < tj_in <= ti_out:
                    dm_v = smi - smj
                    _add(dm_v, ui, vj, 1.0)
                    _add(cmi - dm_v, ui, vj, 1.0)

    return {
        "valid": True,
        "n_atoms": n,
        "atom_z": atom_z,
        "atom_f": atom_f,
        "bond": bond_mat,
        "spd": spd_mat,
        "n_cleave": kc,
        "cleave_mass": cleave_mass,
        "cleave_f": cleave_f,
        "cleave_ep": cleave_ep,
        "fp": fp,
        "exact_mw": exact_mw,
    }


def icx_encode_spectra_pack(
    spec_list: Sequence[tuple[str, float, str, float, np.ndarray]],
) -> dict[str, np.ndarray]:
    """Pack up to ICX_MAX_SPECS=6 spectra into fixed (6*48=288) token arrays."""
    L = ICX_MAX_SPECS * ICX_MAX_PEAKS
    mz = np.zeros(L, dtype=np.float32)
    nl = np.zeros(L, dtype=np.float32)
    inten = np.zeros(L, dtype=np.float32)
    rank_f = np.zeros(L, dtype=np.float32)
    ad_id = np.zeros(L, dtype=np.int64)
    pol = np.zeros(L, dtype=np.int64)
    inst = np.zeros(L, dtype=np.int64)
    ce_arr = np.zeros(L, dtype=np.float32)
    ad_shift = np.zeros(L, dtype=np.float32)
    pol_shift = np.zeros(L, dtype=np.float32)
    spec_id = np.zeros(L, dtype=np.int64)
    mask = np.zeros(L, dtype=np.bool_)

    for s_idx, (ad_raw, ce, instr, prec, peaks) in enumerate(spec_list[:ICX_MAX_SPECS]):
        ad = icx_norm_adduct(ad_raw)
        is_pos = 0 if ad in ICX_NEG_ADDUCTS else 1
        p_mz = np.asarray(peaks[:, 0], dtype=np.float32)
        p_it = np.asarray(peaks[:, 1], dtype=np.float32)
        if len(p_mz) == 0:
            continue
        order = np.argsort(-p_it)[:ICX_MAX_PEAKS]
        p_mz, p_it = p_mz[order], p_it[order]
        mx = float(p_it.max())
        if mx > 0.0:
            p_it = p_it / mx
        k = len(p_mz)
        st, en = s_idx * ICX_MAX_PEAKS, s_idx * ICX_MAX_PEAKS + k
        mz[st:en] = p_mz
        nl[st:en] = np.clip(float(prec) - p_mz, -5.0, 2000.0)
        inten[st:en] = p_it
        rank_f[st:en] = np.arange(k, dtype=np.float32) / float(ICX_MAX_PEAKS)
        ad_id[st:en] = ICX_ADDUCT_TO_ID[ad]
        pol[st:en] = is_pos
        inst[st:en] = ICX_INST_TO_ID.get(instr, 0)
        ce_arr[st:en] = float(ce)
        ad_shift[st:en] = ICX_ADDUCT_SHIFT[ad]
        pol_shift[st:en] = ICX_PROTON_MASS if is_pos else -ICX_PROTON_MASS
        spec_id[st:en] = s_idx
        mask[st:en] = True

    return {
        "mz": mz, "nl": nl, "inten": inten, "rank_f": rank_f,
        "ad_id": ad_id, "pol": pol, "inst": inst, "ce": ce_arr,
        "ad_shift": ad_shift, "pol_shift": pol_shift, "spec_id": spec_id, "mask": mask,
    }


def _icx_make_spec_chunks(
    spec_recs: Sequence[tuple[str, float, str, float, np.ndarray]],
    exact_mw: float | None = None,
) -> list[dict[str, np.ndarray]]:
    """Sort molecule spectra by (adduct, ce) and split round-robin into S<=6 chunks."""
    ordered = sorted(spec_recs, key=lambda r: (icx_norm_adduct(r[0]), float(r[1])))
    n_chunks = max(1, (len(ordered) + ICX_MAX_SPECS - 1) // ICX_MAX_SPECS)
    chunks: list[list[tuple[str, float, str, float, np.ndarray]]] = [[] for _ in range(n_chunks)]
    for i, (ad_raw, ce, instr, raw_prec, peaks) in enumerate(ordered):
        nad = icx_norm_adduct(ad_raw)
        prec_use = float(raw_prec)
        if exact_mw is not None and (not math.isfinite(prec_use) or prec_use <= 50.0):
            prec_use = float(exact_mw) + ICX_ADDUCT_SHIFT[nad]
        chunks[i % n_chunks].append((nad, float(ce), instr, prec_use, peaks))
    return [icx_encode_spectra_pack(ch) for ch in chunks if ch]


class ICXMultiScaleFourier(nn.Module):
    def __init__(
        self,
        n_global: int = 16,
        defect_periods: tuple[float, ...] = (1.0, 0.5, 0.2, 0.1, 0.03, 0.01, 0.003, 0.001),
    ) -> None:
        super().__init__()
        self.register_buffer(
            "freqs_g",
            torch.tensor(2.0 * math.pi / np.geomspace(0.002, 1000.0, n_global), dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "freqs_d",
            torch.tensor(2.0 * math.pi / np.asarray(defect_periods, dtype=np.float64), dtype=torch.float32),
            persistent=False,
        )
        self.out_dim = 2 * (n_global + len(defect_periods))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with _icx_no_autocast(x.device.type):
            xf = x.float()
            ag = xf.unsqueeze(-1) * self.freqs_g
            ad = (xf - torch.round(xf)).unsqueeze(-1) * self.freqs_d
            return torch.cat([torch.sin(ag), torch.cos(ag), torch.sin(ad), torch.cos(ad)], dim=-1)


class ICXPreLNTransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.08,
        is_cross: bool = False,
        norm_type: str = "layernorm",
    ) -> None:
        super().__init__()
        norm_cls = RMSNorm if norm_type == "rmsnorm" else nn.LayerNorm
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.is_cross = is_cross
        self.norm1 = norm_cls(d_model)
        self.norm_kv = norm_cls(d_model) if is_cross else None
        self.q_proj = nn.Linear(d_model, d_model)
        self.kv_proj = nn.Linear(d_model, 2 * d_model)
        self.o_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.norm2 = norm_cls(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        kv: torch.Tensor | None = None,
        attn_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, Lq, D = x.shape
        q_in = self.norm1(x)
        kv_in = self.norm_kv(kv) if (self.is_cross and kv is not None and self.norm_kv is not None) else q_in
        Lk = kv_in.shape[1]
        q = self.q_proj(q_in).view(B, Lq, self.n_heads, self.head_dim).transpose(1, 2)
        k, v = self.kv_proj(kv_in).view(B, Lk, 2, self.n_heads, self.head_dim).unbind(dim=2)
        out = F.scaled_dot_product_attention(
            q,
            k.transpose(1, 2),
            v.transpose(1, 2),
            attn_mask=attn_bias.to(q.dtype) if attn_bias is not None else None,
            dropout_p=self.drop.p if self.training else 0.0,
        )
        x = x + self.drop(self.o_proj(out.transpose(1, 2).contiguous().view(B, Lq, D)))
        return x + self.ffn(self.norm2(x))


class ICXAttnPool(nn.Module):
    def __init__(self, d_model: int, norm_type: str = "layernorm") -> None:
        super().__init__()
        norm_cls = RMSNorm if norm_type == "rmsnorm" else nn.LayerNorm
        self.scorer = nn.Sequential(
            norm_cls(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        w = self.scorer(x).squeeze(-1).masked_fill(~mask, -1e4)
        a = F.softmax(w, dim=-1).masked_fill(~mask, 0.0)
        return (x * a.unsqueeze(-1)).sum(dim=1)


class IsomerCrossPro(nn.Module):
    """Exact standalone pure-PyTorch IsomerCross-Pro (~21.5M params, strict=True parity)."""

    def __init__(
        self,
        d_model: int = 320,
        n_heads: int = 8,
        d_ff: int = 1280,
        n_graph_layers: int = 4,
        n_spec_layers: int = 4,
        n_cross_layers: int = 3,
        dropout: float = 0.08,
        norm_type: str = "layernorm",
    ) -> None:
        super().__init__()
        norm_cls = RMSNorm if norm_type == "rmsnorm" else nn.LayerNorm
        self.d_model = d_model
        self.n_heads = n_heads
        self.cfg = dict(
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            n_graph_layers=n_graph_layers,
            n_spec_layers=n_spec_layers,
            n_cross_layers=n_cross_layers,
            dropout=dropout,
        )

        self.register_buffer("h_shifts", torch.tensor([-2, -1, 0, 1, 2], dtype=torch.float32) * ICX_H_MASS, persistent=False)
        self.register_buffer("sigmas", torch.tensor([0.008, 0.03, 0.12], dtype=torch.float32), persistent=False)

        # Candidate encoders + 4-layer Graph Transformer
        self.fp_enc = nn.Sequential(
            nn.Linear(ICX_FP_DIM, d_model), norm_cls(d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, d_model),
        )
        self.atom_z_emb = nn.Embedding(13, 64)
        self.atom_enc = nn.Sequential(
            nn.Linear(64 + 10, d_model), norm_cls(d_model), nn.GELU(), nn.Linear(d_model, d_model),
        )
        self.cleave_fourier = ICXMultiScaleFourier(n_global=12, defect_periods=(1.0, 0.25, 0.05, 0.01))
        self.cleave_enc = nn.Sequential(
            nn.Linear(6 + self.cleave_fourier.out_dim, d_model), norm_cls(d_model), nn.GELU(), nn.Linear(d_model, d_model),
        )
        self.cand_type_emb = nn.Embedding(3, d_model)
        self.bond_bias = nn.Embedding(6, n_heads)
        self.spd_bias = nn.Embedding(7, n_heads)
        self.cleave_ep_bias = nn.Parameter(torch.zeros(n_heads))
        self.fp_global_bias = nn.Parameter(torch.zeros(n_heads))
        self.graph_layers = nn.ModuleList([
            ICXPreLNTransformerBlock(d_model, n_heads, d_ff, dropout, False, norm_type=norm_type)
            for _ in range(n_graph_layers)
        ])

        # Spectrum encoders + 4-layer Spectrum Transformer + Spec->FP dense substructure head
        self.mz_fourier = ICXMultiScaleFourier(n_global=16)
        self.nl_fourier = ICXMultiScaleFourier(n_global=16)
        self.ad_emb = nn.Embedding(len(ICX_ADDUCT_LIST), 32)
        self.pol_emb = nn.Embedding(2, 8)
        self.inst_emb = nn.Embedding(2, 8)
        peak_in_dim = self.mz_fourier.out_dim + self.nl_fourier.out_dim + 9 + 32 + 8 + 8 + 4
        self.peak_enc = nn.Sequential(
            nn.Linear(peak_in_dim, d_model), norm_cls(d_model), nn.GELU(), nn.Linear(d_model, d_model),
        )
        self.same_spec_bias = nn.Parameter(torch.zeros(n_heads))
        self.same_mz_bias = nn.Parameter(torch.zeros(n_heads))
        self.spec_layers = nn.ModuleList([
            ICXPreLNTransformerBlock(d_model, n_heads, d_ff, dropout, False, norm_type=norm_type)
            for _ in range(n_spec_layers)
        ])
        self.pool_spec0 = ICXAttnPool(d_model, norm_type=norm_type)
        self.spec_to_fp = nn.Sequential(
            norm_cls(d_model), nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, ICX_FP_DIM),
        )

        # Physics + FP-agreement fusion before Bi-Directional Cross-Attention
        self.peak_phys_proj = nn.Sequential(nn.Linear(12, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, d_model))
        self.cleave_phys_proj = nn.Sequential(nn.Linear(12, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, d_model))
        self.fp_agree_proj = nn.Sequential(nn.Linear(ICX_FP_DIM, 64), nn.GELU())
        self.fp_contra_proj = nn.Sequential(nn.Linear(ICX_FP_DIM, 64), nn.GELU())
        self.fp_miss_proj = nn.Sequential(nn.Linear(ICX_FP_DIM, 64), nn.GELU())
        self.fp_fuse = nn.Linear(192, d_model)
        self.phys_attn_proj = nn.Linear(9, n_heads, bias=False)
        self.phys_norm_p = norm_cls(d_model)
        self.phys_norm_c = norm_cls(d_model)
        self.phys_norm_fp = norm_cls(d_model)

        # 3-layer Bi-Directional Cross-Attention (Cand <-> Spec)
        self.c2s_layers = nn.ModuleList([
            ICXPreLNTransformerBlock(d_model, n_heads, d_ff, dropout, True, norm_type=norm_type)
            for _ in range(n_cross_layers)
        ])
        self.s2c_layers = nn.ModuleList([
            ICXPreLNTransformerBlock(d_model, n_heads, d_ff, dropout, True, norm_type=norm_type)
            for _ in range(n_cross_layers)
        ])

        # Zero-shortcut spectrum-conditioned delta & bilinear scoring head
        self.proj_cand = nn.Sequential(norm_cls(d_model * 2), nn.Linear(d_model * 2, d_model))
        self.proj_spec = nn.Sequential(norm_cls(d_model), nn.Linear(d_model, d_model))
        self.pool_cleave = ICXAttnPool(d_model, norm_type=norm_type)
        self.pool_spec_d = ICXAttnPool(d_model, norm_type=norm_type)
        head_in = d_model * 6 + 9 + 5
        self.head = nn.Sequential(
            norm_cls(head_in),
            nn.Linear(head_in, 512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Linear(256, 1),
        )

    def encode_spectra(
        self, spec: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mz, nl, it, mask = spec["mz"], spec["nl"], spec["inten"], spec["mask"]
        prec_est = (mz + nl).clamp(min=1.0)
        ce = spec["ce"]
        ce_f = torch.stack([
            ce / 100.0,
            torch.log1p(ce.clamp(min=0.0)) / 5.0,
            torch.sin(ce / 25.0),
            torch.cos(ce / 25.0),
        ], dim=-1)
        raw_f = torch.stack([
            mz / 500.0,
            nl / 500.0,
            mz / prec_est,
            it,
            torch.sqrt(it.clamp(min=0.0)),
            torch.log1p(100.0 * it.clamp(min=0.0)) / 5.0,
            spec["rank_f"],
            (spec["rank_f"] < (10.0 / ICX_MAX_PEAKS)).float(),
            (nl.abs() < 1.5).float(),
        ], dim=-1)
        x = torch.cat([
            self.mz_fourier(mz),
            self.nl_fourier(nl),
            raw_f,
            self.ad_emb(spec["ad_id"]),
            self.pol_emb(spec["pol"]),
            self.inst_emb(spec["inst"]),
            ce_f,
        ], dim=-1)
        h = self.peak_enc(x)
        with _icx_no_autocast(mz.device.type):
            same_sp = (spec["spec_id"].unsqueeze(2) == spec["spec_id"].unsqueeze(1)).float()
            dmz = (mz.float().unsqueeze(2) - mz.float().unsqueeze(1)) / 0.02
            same_mz = torch.exp(-0.5 * (dmz * dmz).clamp(max=50.0))
            bias = (
                same_sp.unsqueeze(1) * self.same_spec_bias.view(1, -1, 1, 1)
                + same_mz.unsqueeze(1) * self.same_mz_bias.view(1, -1, 1, 1)
            )
            bias = bias.masked_fill(~mask.unsqueeze(1).unsqueeze(2), -1e4)
        for blk in self.spec_layers:
            h = blk(h, attn_bias=bias)
        p_spec0 = self.pool_spec0(h, mask)
        fp_logits = self.spec_to_fp(p_spec0)
        return h, mask, p_spec0, fp_logits

    def encode_candidates(
        self, cand: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, device = cand["atom_z"].shape[0], cand["atom_z"].device
        N, K, L = ICX_MAX_ATOMS, ICX_MAX_CLEAVE, 1 + ICX_MAX_ATOMS + ICX_MAX_CLEAVE
        h_fp = self.fp_enc(cand["fp"].float()).unsqueeze(1) + self.cand_type_emb.weight[0]
        h_at = self.atom_enc(torch.cat([self.atom_z_emb(cand["atom_z"]), cand["atom_f"]], dim=-1)) + self.cand_type_emb.weight[1]
        h_cl = self.cleave_enc(torch.cat([cand["cleave_f"], self.cleave_fourier(cand["cleave_mass"])], dim=-1)) + self.cand_type_emb.weight[2]
        h = torch.cat([h_fp, h_at, h_cl], dim=1)

        atom_mask = torch.arange(N, device=device).unsqueeze(0) < cand["n_atoms"].unsqueeze(1)
        cleave_mask = torch.arange(K, device=device).unsqueeze(0) < cand["n_cleave"].unsqueeze(1)
        cand_mask = torch.cat([torch.ones((B, 1), dtype=torch.bool, device=device), atom_mask, cleave_mask], dim=1)

        bias = torch.zeros((B, self.n_heads, L, L), dtype=h.dtype, device=device)
        bias[:, :, 1 : 1 + N, 1 : 1 + N] = (
            self.bond_bias(cand["bond"].long()) + self.spd_bias(cand["spd"].long())
        ).permute(0, 3, 1, 2)
        fp_b = self.fp_global_bias.view(1, self.n_heads, 1)
        bias[:, :, 0, :] = fp_b
        bias[:, :, :, 0] = fp_b
        ep = cand["cleave_ep"].long()
        for side in (0, 1):
            a_idx = ep[:, :, side]
            valid_ep = (a_idx >= 0) & cleave_mask
            if valid_ep.any():
                b_i, k_i = valid_ep.nonzero(as_tuple=True)
                at_i = a_idx[b_i, k_i]
                eb = self.cleave_ep_bias.to(bias.dtype)
                bias[b_i, :, 1 + N + k_i, 1 + at_i] += eb
                bias[b_i, :, 1 + at_i, 1 + N + k_i] += eb
        bias = bias.masked_fill(~cand_mask.unsqueeze(1).unsqueeze(2), -1e4)
        for blk in self.graph_layers:
            h = blk(h, attn_bias=bias)
        return h, cand_mask, atom_mask, cleave_mask

    def compute_physics(
        self,
        spec: dict[str, torch.Tensor],
        cleave_mass: torch.Tensor,
        cleave_mask: torch.Tensor,
        repeat_c: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        with _icx_no_autocast(cleave_mass.device.type):
            mz = spec["mz"].float().repeat_interleave(repeat_c, dim=0)
            nl = spec["nl"].float().repeat_interleave(repeat_c, dim=0)
            it = spec["inten"].float().repeat_interleave(repeat_c, dim=0)
            pmask = spec["mask"].repeat_interleave(repeat_c, dim=0)
            ash = spec["ad_shift"].float().repeat_interleave(repeat_c, dim=0)
            psh = spec["pol_shift"].float().repeat_interleave(repeat_c, dim=0)
            is_top10 = (spec["rank_f"].repeat_interleave(repeat_c, dim=0) < (10.0 / ICX_MAX_PEAKS)).float()
            cm, cmask = cleave_mass.float(), cleave_mask
            pair_invalid = (~pmask.unsqueeze(2)) | (~cmask.unsqueeze(1))

            def _rbf(delta: torch.Tensor) -> torch.Tensor:
                err = (delta.unsqueeze(-1) - self.h_shifts).abs().amin(dim=-1).masked_fill(pair_invalid, 1e4)
                z = err.unsqueeze(-1) / self.sigmas
                return torch.exp(-0.5 * (z * z).clamp(max=50.0))

            k_pol = _rbf((mz - psh).unsqueeze(2) - cm.unsqueeze(1))
            k_add = _rbf((mz - ash).unsqueeze(2) - cm.unsqueeze(1))
            k_nl = _rbf(nl.unsqueeze(2) - cm.unsqueeze(1))

            p_max_pol, p_max_add, p_max_nl = k_pol.amax(dim=2), k_add.amax(dim=2), k_nl.amax(dim=2)
            p_cnt = torch.log1p(torch.stack([k_pol[..., 1].sum(2), k_add[..., 1].sum(2), k_nl[..., 1].sum(2)], dim=-1))
            peak_phys = torch.cat([p_max_pol, p_max_add, p_max_nl, p_cnt], dim=-1)

            w_it = it * pmask.float()
            tot_it = w_it.sum(dim=1, keepdim=True).clamp(min=1e-6)
            w_norm = (w_it / tot_it).unsqueeze(2).unsqueeze(3)
            c_max = torch.stack([(w_it.unsqueeze(2) * k[..., 1]).amax(1) for k in (k_pol, k_add, k_nl)], dim=-1)
            cleave_phys = torch.cat([
                (w_norm * k_pol).sum(1),
                (w_norm * k_add).sum(1),
                (w_norm * k_nl).sum(1),
                c_max,
            ], dim=-1)

            w_t10, tot_it_1d = w_it * is_top10, tot_it.squeeze(1)
            tot_t10 = w_t10.sum(dim=1).clamp(min=1e-6)
            m_ion_t = torch.maximum(p_max_pol[..., 0], p_max_add[..., 0])
            m_ion_m = torch.maximum(p_max_pol[..., 1], p_max_add[..., 1])
            m_nl_m = p_max_nl[..., 1]
            m_any_t = torch.maximum(m_ion_t, p_max_nl[..., 0])
            m_any_m = torch.maximum(m_ion_m, m_nl_m)
            c_hit = torch.maximum(torch.maximum(k_pol[..., 1], k_add[..., 1]), k_nl[..., 1]).amax(1)
            global_phys = torch.stack([
                (w_it * m_any_t).sum(1) / tot_it_1d,
                (w_it * m_any_m).sum(1) / tot_it_1d,
                (w_t10 * m_any_t).sum(1) / tot_t10,
                (w_t10 * m_any_m).sum(1) / tot_t10,
                (w_it * m_ion_m).sum(1) / tot_it_1d,
                (w_it * m_nl_m).sum(1) / tot_it_1d,
                (pmask.float() * m_any_m).sum(1) / pmask.float().sum(1).clamp(min=1.0),
                (cmask.float() * c_hit).sum(1) / cmask.float().sum(1).clamp(min=1.0),
                torch.log1p(cmask.float().sum(1)) / 4.0,
            ], dim=-1)
            return peak_phys, cleave_phys, global_phys, torch.cat([k_pol, k_add, k_nl], dim=-1)

    def score_encoded(
        self,
        h_spec_q: torch.Tensor,
        spec_mask_q: torch.Tensor,
        p_spec0_q: torch.Tensor,
        fp_logits_q: torch.Tensor,
        spec_raw: dict[str, torch.Tensor],
        h_cand: torch.Tensor,
        cand_mask: torch.Tensor,
        atom_mask: torch.Tensor,
        cleave_mask: torch.Tensor,
        cleave_mass: torch.Tensor,
        cand_fp: torch.Tensor,
        repeat_c: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B_pair, Lp = h_cand.shape[0], h_spec_q.shape[1]
        N, Lc = ICX_MAX_ATOMS, 1 + ICX_MAX_ATOMS + ICX_MAX_CLEAVE

        h_s0 = h_spec_q.repeat_interleave(repeat_c, dim=0)
        s_mask = spec_mask_q.repeat_interleave(repeat_c, dim=0)
        p_s0 = p_spec0_q.repeat_interleave(repeat_c, dim=0)
        fp_lg = fp_logits_q.repeat_interleave(repeat_c, dim=0)

        with _icx_no_autocast(h_cand.device.type):
            p_fp = torch.sigmoid(fp_lg.float()).clamp(1e-5, 1.0 - 1e-5)
            y_fp = cand_fp.float()
            inter = (p_fp * y_fp).sum(dim=-1)
            psum, ysum = p_fp.sum(dim=-1), y_fp.sum(dim=-1)
            tanimoto = inter / (psum + ysum - inter + 1e-6)
            cosine = inter / (p_fp.norm(dim=-1) * y_fp.norm(dim=-1) + 1e-6)
            f1 = 2.0 * inter / (psum + ysum + 1e-6)
            bayes_ll = (y_fp * torch.log(p_fp) + (1.0 - y_fp) * torch.log(1.0 - p_fp)).mean(dim=-1) * 20.0
            prec_sc = inter / (ysum + 1e-6)
            fp_scalars = torch.stack([tanimoto, cosine, f1, bayes_ll, prec_sc], dim=-1)

        peak_phys, cleave_phys, global_phys, pair_9 = self.compute_physics(spec_raw, cleave_mass, cleave_mask, repeat_c)

        h_s = self.phys_norm_p(h_s0 + self.peak_phys_proj(peak_phys.to(h_s0.dtype)))
        h_c = h_cand.clone()
        info_w = torch.sqrt((p_fp * (1.0 - p_fp)).clamp(min=1e-4))
        fp_ctx = self.fp_fuse(torch.cat([
            self.fp_agree_proj((y_fp * p_fp).to(h_c.dtype)),
            self.fp_contra_proj(((y_fp - p_fp) * info_w).to(h_c.dtype)),
            self.fp_miss_proj(((1.0 - y_fp) * p_fp).to(h_c.dtype)),
        ], dim=-1))
        h_c[:, 0, :] = self.phys_norm_fp(h_c[:, 0, :] + fp_ctx)
        h_c[:, 1 + N :, :] = self.phys_norm_c(h_c[:, 1 + N :, :] + self.cleave_phys_proj(cleave_phys.to(h_c.dtype)))

        phys_s2c = self.phys_attn_proj(pair_9.to(h_s.dtype)).permute(0, 3, 1, 2)
        bias_c2s = torch.zeros((B_pair, self.n_heads, Lc, Lp), dtype=h_s.dtype, device=h_s.device)
        bias_c2s[:, :, 1 + N :, :] = phys_s2c.transpose(2, 3)
        bias_c2s = bias_c2s.masked_fill(~s_mask.unsqueeze(1).unsqueeze(2), -1e4)
        bias_s2c = torch.zeros((B_pair, self.n_heads, Lp, Lc), dtype=h_s.dtype, device=h_s.device)
        bias_s2c[:, :, :, 1 + N :] = phys_s2c
        bias_s2c = bias_s2c.masked_fill(~cand_mask.unsqueeze(1).unsqueeze(2), -1e4)

        for c2s, s2c in zip(self.c2s_layers, self.s2c_layers):
            h_c, h_s = c2s(h_c, kv=h_s, attn_bias=bias_c2s), s2c(h_s, kv=h_c, attn_bias=bias_s2c)

        at_m = atom_mask.unsqueeze(-1).to(h_c.dtype)
        at_cnt = at_m.sum(dim=1).clamp(min=1.0)
        p_atom0 = (h_cand[:, 1 : 1 + N, :] * at_m).sum(dim=1) / at_cnt
        d_fp = h_c[:, 0, :] - h_cand[:, 0, :]
        d_atom = ((h_c[:, 1 : 1 + N, :] - h_cand[:, 1 : 1 + N, :]) * at_m).sum(dim=1) / at_cnt
        d_cl = h_c[:, 1 + N :, :] - h_cand[:, 1 + N :, :]
        d_cl_attn = self.pool_cleave(d_cl, cleave_mask)
        has_cl = cleave_mask.any(dim=1, keepdim=True)
        d_cl_max = torch.where(
            has_cl,
            d_cl.masked_fill(~cleave_mask.unsqueeze(-1), -1e4).amax(dim=1),
            torch.zeros_like(d_cl_attn),
        )
        d_spec = self.pool_spec_d(h_s - h_s0, s_mask)

        u_c = F.normalize(self.proj_cand(torch.cat([h_cand[:, 0, :], p_atom0], dim=-1)).float(), dim=-1)
        v_s = F.normalize(self.proj_spec(p_s0).float(), dim=-1)
        bilin = (u_c * v_s).to(h_c.dtype)

        feat = torch.cat([
            d_fp, d_atom, d_cl_attn, d_cl_max, d_spec, bilin,
            global_phys.to(h_c.dtype), fp_scalars.to(h_c.dtype),
        ], dim=-1)
        return self.head(feat).squeeze(-1), u_c, v_s

    def forward(
        self,
        spec: dict[str, torch.Tensor],
        cand: dict[str, torch.Tensor],
        n_cands: int,
    ) -> torch.Tensor:
        h_s, s_m, p_s0, fp_lg = self.encode_spectra(spec)
        h_c, c_m, a_m, cl_m = self.encode_candidates(cand)
        logits, _, _ = self.score_encoded(
            h_s, s_m, p_s0, fp_lg, spec,
            h_c, c_m, a_m, cl_m, cand["cleave_mass"], cand["fp"],
            repeat_c=n_cands,
        )
        return logits.view(-1, n_cands)


def load_isomercross_checkpoint(ckpt_path: str, device: torch.device) -> IsomerCrossPro:
    """Load an IsomerCross-Pro checkpoint (fp16 or fp32) strictly (`strict=True`) into eval mode."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck.get("config") or {}
    sd = {k: v.float() for k, v in ck["state_dict"].items()}
    model = IsomerCrossPro(
        d_model=int(cfg.get("d_model", 320)),
        n_heads=int(cfg.get("n_heads", 8)),
        d_ff=int(cfg.get("d_ff", 1280)),
        n_graph_layers=int(cfg.get("n_graph_layers", 4)),
        n_spec_layers=int(cfg.get("n_spec_layers", 4)),
        n_cross_layers=int(cfg.get("n_cross_layers", 3)),
        dropout=float(cfg.get("dropout", 0.08)),
        norm_type=str(cfg.get("norm_type", "layernorm")),
    )
    model.load_state_dict(sd, strict=True)
    return model.to(device).eval()


def _icx_pack_test_df(
    test_df: Any,
    wanted_mids: Sequence[str],
    apply_timstof_pos_efix: bool = True,
) -> tuple[dict[str, list[tuple[str, float, str, float, np.ndarray]]], int]:
    """Extract clean all-polarity spectra per molecule with exact -0.00054858 Da timsTOF pos fix."""
    wanted_set = set(str(m) for m in wanted_mids)
    by_mid: dict[str, list[tuple[str, float, str, float, np.ndarray]]] = collections.defaultdict(list)
    n_specs = 0
    for r in test_df.itertuples(index=False):
        mid = str(r.molecule_id)
        if mid not in wanted_set:
            continue
        try:
            prec = float(r.precursor_mz)
        except Exception:
            continue
        if not math.isfinite(prec) or prec <= 50.0:
            continue
        ad_raw = getattr(r, "adduct", None)
        ad = icx_norm_adduct(ad_raw)
        is_neg = ad in ICX_NEG_ADDUCTS
        instr_raw = getattr(r, "instrument_type", None)
        instr_s = "" if (instr_raw is None or (isinstance(instr_raw, float) and math.isnan(instr_raw))) else str(instr_raw)

        mz_raw = getattr(r, "ms2_mzs", None)
        it_raw = getattr(r, "ms2_normalized_intensities", None)
        if mz_raw is None or it_raw is None:
            continue
        mz_a = np.asarray(mz_raw, dtype=np.float64)
        it_a = np.asarray(it_raw, dtype=np.float64)
        if apply_timstof_pos_efix and (not is_neg) and ("timstof" in instr_s.lower()):
            prec = prec - ELECTRON_MASS
            mz_a = np.where(mz_a > 0.0, mz_a - ELECTRON_MASS, mz_a)

        peaks = _icx_clean_target_peaks(mz_a, it_a, prec, max_peaks=128)
        if peaks is None or len(peaks) == 0:
            continue
        ce = _icx_spectrum_ce(
            getattr(r, "collision_energy_ev", None),
            getattr(r, "collision_energy_orig", None),
            getattr(r, "collision_energy_orig_units", None),
        )
        instr_tok = _icx_instr_token(instr_s)
        by_mid[mid].append((ad, ce, instr_tok, float(prec), peaks))
        n_specs += 1
    return by_mid, n_specs


@torch.no_grad()
def run_isomercross_pro(
    test_df: Any,
    cands_by_mid: Mapping[str, Sequence[str]],
    model_dir: str | Path = DEFAULT_MODEL_DIR,
    ckpt_paths: Sequence[str] | None = None,
    device: str | torch.device | None = None,
    apply_timstof_pos_efix: bool = True,
    score_mode: str = "zscore",
    mol_batch_size: int = 8,
    max_pairs_per_batch: int = 200,
) -> dict[str, Any]:
    """Run 1..K-fold IsomerCross-Pro cross-attention inference on all molecules & candidates.

    Auto-discovers all `isomercross_pro_fold*.pt` checkpoints if `ckpt_paths` is None,
    applies exact `-0.00054858 Da` positive timsTOF fix, chunks multi-spectra (`S <= 6`),
    uses FP16 autocast on T4 (`~9s` for 400x25), and averages both raw logits and
    per-fold z-scores cleanly across all loaded folds.

    Returns:
      {
        "scores": {mid: {smi: float | None}},   # z-score averaged across folds (or raw if score_mode=="raw")
        "raw":    {mid: {smi: float | None}},   # raw logit mean across folds (bit-exact for 1 fold!)
        "z":      {mid: {smi: float | None}},   # per-fold z-score mean across folds
        "meta":   {...},
      }
    """
    t0 = time.time()
    ckpts = list(ckpt_paths) if ckpt_paths is not None else discover_isomercross_checkpoints(model_dir)
    if not ckpts:
        return {
            "scores": {}, "raw": {}, "z": {},
            "meta": {"status": "no_checkpoints", "n_folds": 0, "seconds": 0.0},
        }

    if device is None:
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)
    use_amp = dev.type == "cuda"
    if use_amp:
        try:
            bf16_ok = bool(torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability(dev)[0] >= 8)
        except Exception:
            bf16_ok = False
        amp_dtype = torch.bfloat16 if bf16_ok else torch.float16
    else:
        amp_dtype = torch.float32

    wanted_mids = [str(m) for m in cands_by_mid.keys() if cands_by_mid.get(m)]
    specs_by_mid, n_total_specs = _icx_pack_test_df(
        test_df, wanted_mids, apply_timstof_pos_efix=apply_timstof_pos_efix
    )
    valid_mids = [m for m in wanted_mids if specs_by_mid.get(m)]
    if not valid_mids:
        return {
            "scores": {}, "raw": {}, "z": {},
            "meta": {"status": "no_valid_spectra", "n_folds": len(ckpts), "seconds": round(time.time() - t0, 2)},
        }

    # Featurize every unique candidate SMILES ONCE across all molecules & folds
    t_f0 = time.time()
    feat_map: dict[str, dict[str, Any]] = {}
    for mid in valid_mids:
        for s in cands_by_mid[mid]:
            if s not in feat_map:
                feat_map[s] = icx_featurize_candidate(s)
    t_feat = time.time() - t_f0
    n_valid_unique = sum(1 for f in feat_map.values() if f.get("valid", False))

    # Build spectrum chunks per molecule and group by (n_cands, n_chunks) for zero-pad batching
    chunks_by_mid: dict[str, list[dict[str, np.ndarray]]] = {}
    cand_ok_by_mid: dict[str, np.ndarray] = {}
    raw_acc: dict[str, np.ndarray] = {}
    z_acc: dict[str, np.ndarray] = {}
    buckets: dict[tuple[int, int], list[str]] = collections.defaultdict(list)
    n_total_chunks = 0

    for mid in valid_mids:
        cs = list(cands_by_mid[mid])
        cfs = [feat_map[s] for s in cs]
        ok_arr = np.array([bool(f.get("valid", False)) for f in cfs], dtype=bool)
        cand_ok_by_mid[mid] = ok_arr
        first_valid_mw = next((float(f["exact_mw"]) for f in cfs if f.get("valid", False)), None)
        sp_chunks = _icx_make_spec_chunks(specs_by_mid[mid], exact_mw=first_valid_mw)
        chunks_by_mid[mid] = sp_chunks
        n_total_chunks += len(sp_chunks)
        raw_acc[mid] = np.zeros(len(cs), dtype=np.float64)
        z_acc[mid] = np.zeros(len(cs), dtype=np.float64)
        buckets[(len(cs), len(sp_chunks))].append(mid)

    _CAND_KEYS = (
        "n_atoms", "atom_z", "atom_f", "bond", "spd",
        "n_cleave", "cleave_mass", "cleave_f", "cleave_ep", "fp",
    )

    n_folds_ok = 0
    for ck_p in ckpts:
        model = load_isomercross_checkpoint(ck_p, dev)
        try:
            for (n_cands, n_chunks), b_mids in buckets.items():
                if n_cands == 0 or n_chunks == 0:
                    continue
                bs_q = max(1, min(int(mol_batch_size), int(max_pairs_per_batch) // max(n_cands, 1)))
                for i0 in range(0, len(b_mids), bs_q):
                    sub_mids = b_mids[i0 : i0 + bs_q]
                    bq = len(sub_mids)
                    flat_cf = [feat_map[s] for m in sub_mids for s in cands_by_mid[m]]
                    cand_b = {
                        k: (
                            torch.from_numpy(np.stack([c[k] for c in flat_cf], axis=0)).to(dev, non_blocking=True)
                            if isinstance(flat_cf[0][k], np.ndarray)
                            else torch.tensor([c[k] for c in flat_cf], dtype=torch.long, device=dev)
                        )
                        for k in _CAND_KEYS
                    }
                    with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                        hc, cm, am, clm = model.encode_candidates(cand_b)
                        acc = torch.zeros(bq * n_cands, dtype=torch.float32, device=dev)
                        for ci in range(n_chunks):
                            sp_list_ci = [chunks_by_mid[m][ci] for m in sub_mids]
                            sp_b = {
                                k: torch.from_numpy(np.stack([sp[k] for sp in sp_list_ci], axis=0)).to(dev, non_blocking=True)
                                for k in sp_list_ci[0]
                            }
                            hs, sm, ps0, fpl = model.encode_spectra(sp_b)
                            lg, _, _ = model.score_encoded(
                                hs, sm, ps0, fpl, sp_b,
                                hc, cm, am, clm, cand_b["cleave_mass"], cand_b["fp"],
                                repeat_c=n_cands,
                            )
                            acc += lg.float()
                    logits_np = (acc / float(n_chunks)).view(bq, n_cands).cpu().numpy().astype(np.float64)
                    for bi, mid in enumerate(sub_mids):
                        ok = cand_ok_by_mid[mid]
                        sc = np.where(ok, logits_np[bi], np.nan)
                        raw_acc[mid] += np.where(ok, sc, 0.0)
                        z_acc[mid] += np.where(ok, _zscore_np(sc), 0.0)
            n_folds_ok += 1
        finally:
            del model
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()

    out_raw: dict[str, dict[str, float | None]] = {}
    out_z: dict[str, dict[str, float | None]] = {}
    inv_f = 1.0 / max(1, n_folds_ok)
    for mid in valid_mids:
        cs = list(cands_by_mid[mid])
        ok = cand_ok_by_mid[mid]
        r_arr = np.where(ok, raw_acc[mid] * inv_f, np.nan)
        z_arr = np.where(ok, z_acc[mid] * inv_f, np.nan)
        out_raw[mid] = {
            s: (float(v) if ok[i] and math.isfinite(float(v)) else None)
            for i, (s, v) in enumerate(zip(cs, r_arr))
        }
        out_z[mid] = {
            s: (float(v) if ok[i] and math.isfinite(float(v)) else None)
            for i, (s, v) in enumerate(zip(cs, z_arr))
        }

    out_scores = out_raw if score_mode == "raw" else out_z
    return {
        "scores": out_scores,
        "raw": out_raw,
        "z": out_z,
        "meta": {
            "status": "ok",
            "n_folds": n_folds_ok,
            "ckpts": [os.path.basename(p) for p in ckpts],
            "n_mols": len(valid_mids),
            "n_spectra": n_total_specs,
            "n_chunks": n_total_chunks,
            "n_unique_cands": len(feat_map),
            "n_valid_cands": n_valid_unique,
            "score_mode": score_mode,
            "amp_dtype": str(amp_dtype),
            "feat_seconds": round(t_feat, 3),
            "seconds": round(time.time() - t0, 2),
            "device": str(dev),
        },
    }


# ==============================================================================
# UPGRADE G: All-Polarity FIORA-PosNeg Bond-Cleavage Edge-Attention GNN
# ==============================================================================
FIORA_H_MASS = 1.00782503223
FIORA_PROTON_MASS = 1.00727646662
FIORA_MAX_ATOMS_CAP = 96
FIORA_MAX_CLEAVE = 192
FIORA_N_CHANNELS = 22

FIORA_ADDUCT_LIST: list[str] = [
    "[M+H]+", "[M-H]-", "[M+Na]+", "[M+CHO2]-", "[M+NH4]+",
    "[M+Cl]-", "[M+K]+", "[M-H2O+H]+", "[M-H4O2+H]+", "[M-H2O-H]-",
    "[M+C2H4O2-H]-",
]
FIORA_ADDUCT_TO_ID: dict[str, int] = {a: i for i, a in enumerate(FIORA_ADDUCT_LIST)}
FIORA_ADDUCT_ALIAS: dict[str, str] = {
    "[M-H-H2O]-": "[M-H2O-H]-",
    "[M-H2O-H]1-": "[M-H2O-H]-",
    "[M+CH2O2-H]-": "[M+CHO2]-",
    "[M+CH2O2-H]1-": "[M+CHO2]-",
    "[M+FA-H]-": "[M+CHO2]-",
    "[M+HCOO]-": "[M+CHO2]-",
    "[M+HCOOH-H]-": "[M+CHO2]-",
    "[M+H-H2O]+": "[M-H2O+H]+",
    "[M-H2O+H]1+": "[M-H2O+H]+",
    "[M-2H2O+H]+": "[M-H4O2+H]+",
    "[M+H-2H2O]+": "[M-H4O2+H]+",
    "[M+Ac-H]-": "[M+C2H4O2-H]-",
    "[M+Hac-H]-": "[M+C2H4O2-H]-",
    "[M+HAc-H]-": "[M+C2H4O2-H]-",
    "[M+CH3COO]-": "[M+C2H4O2-H]-",
    "[M+CH3COOH-H]-": "[M+C2H4O2-H]-",
    "[M+H]1+": "[M+H]+",
    "[M-H]1-": "[M-H]-",
    "[M+Na]1+": "[M+Na]+",
    "[M+NH4]1+": "[M+NH4]+",
    "[M+H4N]+": "[M+NH4]+",
    "[M+Cl]1-": "[M+Cl]-",
    "[M+K]1+": "[M+K]+",
}
FIORA_ADDUCT_SHIFT: dict[str, float] = {
    "[M+H]+": 1.00727646662,
    "[M-H]-": -1.00727646662,
    "[M+Na]+": 22.989218,
    "[M+CHO2]-": 44.998201,
    "[M+NH4]+": 18.033823,
    "[M+Cl]-": 34.969402,
    "[M+K]+": 38.963158,
    "[M-H2O+H]+": -17.003288,
    "[M-H4O2+H]+": -35.013853,
    "[M-H2O-H]-": -19.018940,
    "[M+C2H4O2-H]-": 59.013851,
}
FIORA_NEG_ADDUCTS = frozenset({"[M-H]-", "[M+Cl]-", "[M-H2O-H]-", "[M+CHO2]-", "[M+C2H4O2-H]-"})
FIORA_NA_ADDUCTS = frozenset({"[M+Na]+", "[M+K]+"})
FIORA_INST_TO_ID: dict[str, int] = {"QTOF": 0, "Orbitrap": 1}

FIORA_ATOM_Z_MAP: dict[int, int] = {
    6: 0, 7: 1, 8: 2, 9: 3, 15: 4, 16: 5, 17: 6, 35: 7, 53: 8, 5: 9, 14: 10, 34: 11,
}
FIORA_MONO_MASS: dict[int, float] = {
    1: 1.00782503223, 5: 11.00930536, 6: 12.0000000, 7: 14.00307400443,
    8: 15.99491461957, 9: 18.99840316273, 14: 27.97692653465,
    15: 30.97376199842, 16: 31.9720711744, 17: 34.968852682,
    34: 79.9165218, 35: 78.9183376, 53: 126.9044719,
}
FIORA_REARR_DM = np.array([
    18.010564684,  # -H2O
    36.021129368,  # -2H2O
    27.994914620,  # -CO
    43.989829240,  # -CO2
    17.026549101,  # -NH3
    42.010564684,  # -CH2CO
    32.026214748,  # -CH3OH
    46.005479304,  # -HCOOH
    162.05282342,  # -C6H10O5 (hexose)
    79.956815000,  # -SO3
    35.976677714,  # -HCl
], dtype=np.float64)

_FIORA_LOG4 = math.log(4.0)
_FIORA_SIM_EPS = 1e-9
_FIORA_ENT_FLOOR = 0.002
_FIORA_ENT_TOPK = 256
_FIORA_ENT_POWER = 1.0
_FIORA_ENT_ENTW = True
_FIORA_ENT_TOL = 0.01
_FIORA_ENT_PPM = 20.0


def fiora_norm_adduct(ad: str | None) -> str:
    s = str(ad or "").strip()
    s = FIORA_ADDUCT_ALIAS.get(s, s)
    return s if s in FIORA_ADDUCT_TO_ID else "[M+H]+"


def _fiora_build_adduct_channel_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute exact (11, 22) channel mass offsets & adduct metadata (float64)."""
    offs = np.zeros((len(FIORA_ADDUCT_LIST), FIORA_N_CHANNELS), dtype=np.float64)
    is_metal_arr = np.zeros(len(FIORA_ADDUCT_LIST), dtype=np.bool_)
    ad_shift_arr = np.zeros(len(FIORA_ADDUCT_LIST), dtype=np.float64)
    h5 = np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=np.float64) * FIORA_H_MASS
    h3 = np.array([-1.0, 0.0, 1.0], dtype=np.float64) * FIORA_H_MASS
    for i, ad in enumerate(FIORA_ADDUCT_LIST):
        is_neg = ad in FIORA_NEG_ADDUCTS
        is_met = ad in FIORA_NA_ADDUCTS
        base = -FIORA_PROTON_MASS if is_neg else FIORA_PROTON_MASS
        ad_sh = FIORA_ADDUCT_SHIFT[ad]
        is_metal_arr[i] = is_met
        ad_shift_arr[i] = ad_sh
        if is_met:
            offs[i, 0:5] = ad_sh + h5
            offs[i, 5:8] = base + h3
            offs[i, 8:19] = ad_sh - FIORA_REARR_DM
            offs[i, 19:22] = base - np.array([18.010564684, 27.994914620, 43.989829240])
        else:
            offs[i, 0:5] = base + h5
            offs[i, 5] = ad_sh
            offs[i, 6] = base - 3.0 * FIORA_H_MASS
            offs[i, 7] = (ad_sh - 18.010564684) if abs(ad_sh - base) > 2.0 else (base + 3.0 * FIORA_H_MASS)
            offs[i, 8:19] = base - FIORA_REARR_DM
            offs[i, 19:22] = base - np.array([132.04225874, 146.05790880, 16.03130013])
    return offs, is_metal_arr, ad_shift_arr


FIORA_ADDUCT_CHAN_OFFS_NP, FIORA_ADDUCT_IS_METAL_NP, FIORA_ADDUCT_SHIFT_NP = _fiora_build_adduct_channel_tables()


def _fiora_bond_bde_cost(b: Any) -> float:
    """Chemically grounded BDE-like cleavage cost (lower = more labile in CID)."""
    if b.GetIsAromatic():
        return 3.4
    bt = b.GetBondTypeAsDouble()
    if bt >= 2.5:
        return 3.8
    if bt >= 1.5:
        return 3.0
    a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
    z1, z2 = a1.GetAtomicNum(), a2.GetAtomicNum()
    in_r = b.IsInRing()
    if z1 != 6 or z2 != 6:
        if {z1, z2} & {15, 16, 17, 35, 53}:
            return 0.9 if not in_r else 1.4
        if not in_r:
            for a in (a1, a2):
                if a.GetAtomicNum() == 6:
                    o_cnt = sum(1 for nb in a.GetNeighbors() if nb.GetAtomicNum() == 8)
                    if o_cnt >= 2 or any(
                        b2.GetBondTypeAsDouble() == 2.0 and b2.GetOtherAtom(a).GetAtomicNum() == 8
                        for b2 in a.GetBonds()
                    ):
                        return 0.85
            return 1.15
        return 1.55
    if not in_r:
        for a in (a1, a2):
            if a.GetIsAromatic() or any(nb.GetAtomicNum() != 6 for nb in a.GetNeighbors()):
                return 1.45
        return 1.85
    return 2.25


def _fiora_empty_mol() -> dict[str, Any]:
    return {
        "valid": False,
        "n_atoms": 1,
        "atom_z": np.zeros(1, dtype=np.int64),
        "atom_f": np.zeros((1, 14), dtype=np.float32),
        "adj": np.zeros((1, 1), dtype=np.bool_),
        "edge_f": np.zeros((1, 1, 10), dtype=np.float16),
        "spd": np.zeros((1, 1), dtype=np.uint8),
        "mol_elem": np.zeros(10, dtype=np.float32),
        "exact_mw": 100.0,
        "n_rings": 0,
        "n_cleave": 1,
        "ret_mask": np.ones((1, 1), dtype=np.uint8),
        "cleave_ep": np.full((1, 4), -1, dtype=np.int16),
        "cleave_f": np.zeros((1, 24), dtype=np.float32),
        "frag_mass": np.array([100.0], dtype=np.float64),
        "frag_elem": np.zeros((1, 6), dtype=np.int16),
    }


@functools.lru_cache(maxsize=16384)
def featurize_fiora_mol(smi: str) -> dict[str, Any]:
    """Exact bit-for-bit FIORA 2D graph + bitmask bond-cleavage enumerator (K <= 192, N <= 96)."""
    _icx_init_rdkit()
    from rdkit import Chem

    mol = Chem.MolFromSmiles(str(smi)) if smi else None
    if mol is None:
        return _fiora_empty_mol()
    mol = Chem.RemoveHs(mol)
    n_tot = mol.GetNumAtoms()
    if n_tot == 0:
        return _fiora_empty_mol()
    n = FIORA_MAX_ATOMS_CAP if n_tot > FIORA_MAX_ATOMS_CAP else n_tot

    pt = Chem.GetPeriodicTable()
    ri = mol.GetRingInfo()
    atom_rings = ri.AtomRings()
    bond_rings = ri.BondRings()
    n_rings = len(atom_rings)

    min_ring_a = [0] * n_tot
    cnt_ring_a = [0] * n_tot
    for ring in atom_rings:
        rl = len(ring)
        for idx in ring:
            cnt_ring_a[idx] += 1
            if min_ring_a[idx] == 0 or rl < min_ring_a[idx]:
                min_ring_a[idx] = rl

    min_ring_b = [0] * mol.GetNumBonds()
    for bring in bond_rings:
        rl = len(bring)
        for bi in bring:
            if min_ring_b[bi] == 0 or rl < min_ring_b[bi]:
                min_ring_b[bi] = rl

    hyb_map = {
        Chem.rdchem.HybridizationType.SP: 1.0,
        Chem.rdchem.HybridizationType.SP2: 2.0,
        Chem.rdchem.HybridizationType.SP3: 3.0,
        Chem.rdchem.HybridizationType.SP3D: 4.0,
        Chem.rdchem.HybridizationType.SP3D2: 5.0,
    }

    atom_z = np.zeros(n, dtype=np.int64)
    atom_f = np.zeros((n, 14), dtype=np.float32)
    atom_mass = np.zeros(n_tot, dtype=np.float64)
    atom_z_raw = np.zeros(n_tot, dtype=np.int32)
    elem_counts = np.zeros(10, dtype=np.float32)
    elem_idx_map = {6: 0, 7: 1, 8: 2, 16: 3, 15: 4, 9: 5, 17: 6, 35: 7, 53: 8}

    for i, a in enumerate(mol.GetAtoms()):
        z = a.GetAtomicNum()
        nh = a.GetTotalNumHs()
        m_a = FIORA_MONO_MASS.get(z, pt.GetMostCommonIsotopeMass(z))
        atom_mass[i] = m_a + nh * FIORA_H_MASS
        atom_z_raw[i] = z
        if z in elem_idx_map:
            elem_counts[elem_idx_map[z]] += 1.0
        elem_counts[9] += float(nh)
        if i < n:
            atom_z[i] = FIORA_ATOM_Z_MAP.get(z, 12)
            n_het_nb = sum(1 for nb in a.GetNeighbors() if nb.GetAtomicNum() != 6)
            is_carb = 0.0
            if z == 6:
                for b2 in a.GetBonds():
                    if b2.GetBondTypeAsDouble() == 2.0 and b2.GetOtherAtom(a).GetAtomicNum() == 8:
                        is_carb = 1.0
                        break
            atom_f[i] = (
                min(a.GetDegree(), 6) / 6.0,
                max(-2, min(2, a.GetFormalCharge())) / 2.0,
                hyb_map.get(a.GetHybridization(), 0.0) / 5.0,
                1.0 if a.GetIsAromatic() else 0.0,
                min(nh, 4) / 4.0,
                1.0 if a.IsInRing() else 0.0,
                min(min_ring_a[i], 8) / 8.0,
                min(cnt_ring_a[i], 3) / 3.0,
                m_a / 100.0,
                1.0 if (z in (7, 8) and nh > 0) else 0.0,
                1.0 if (z in (7, 8, 9)) else 0.0,
                min(n_het_nb, 4) / 4.0,
                is_carb,
                1.0 if a.GetChiralTag() != Chem.rdchem.ChiralType.CHI_UNSPECIFIED else 0.0,
            )

    tot_mass = float(atom_mass.sum())
    mol_elem = elem_counts / np.array([30.0, 10.0, 15.0, 4.0, 3.0, 6.0, 4.0, 2.0, 2.0, 50.0], dtype=np.float32)

    adj = np.zeros((n, n), dtype=np.bool_)
    edge_f = np.zeros((n, n, 10), dtype=np.float32)
    adj_mask = [0] * n_tot
    bonds_info = []
    bt_idx_map = {
        Chem.rdchem.BondType.SINGLE: 0,
        Chem.rdchem.BondType.DOUBLE: 1,
        Chem.rdchem.BondType.TRIPLE: 2,
        Chem.rdchem.BondType.AROMATIC: 3,
    }
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bi = b.GetIdx()
        ir = b.IsInRing()
        bc = _fiora_bond_bde_cost(b)
        bti = bt_idx_map.get(b.GetBondType(), 0)
        is_het = 1.0 if (atom_z_raw[u] != 6 or atom_z_raw[v] != 6) else 0.0
        adj_mask[u] |= (1 << v)
        adj_mask[v] |= (1 << u)
        bonds_info.append((u, v, bi, ir, bc, is_het))
        if u < n and v < n:
            adj[u, v] = adj[v, u] = True
            ef = np.zeros(10, dtype=np.float32)
            ef[bti] = 1.0
            ef[4] = 1.0 if b.GetIsConjugated() else 0.0
            ef[5] = 1.0 if ir else 0.0
            ef[6] = min(min_ring_b[bi], 8) / 8.0
            ef[7] = 1.0 if (bti == 0 and not ir) else 0.0
            ef[8] = bc / 4.0
            ef[9] = is_het
            edge_f[u, v] = ef
            edge_f[v, u] = ef

    spd = np.minimum(Chem.GetDistanceMatrix(mol)[:n, :n], 7.0).astype(np.uint8)

    all_mask = (1 << n_tot) - 1
    visited = [False] * n_tot
    parent = [-1] * n_tot
    sub_mask = [0] * n_tot
    bridges = []
    adj_list: list[list[tuple[int, bool, float, float]]] = [[] for _ in range(n_tot)]
    for u, v, bi, ir, bc, is_het in bonds_info:
        adj_list[u].append((v, ir, bc, is_het))
        adj_list[v].append((u, ir, bc, is_het))

    for root in range(n_tot):
        if visited[root]:
            continue
        order, stack = [], [(root, -1, 0)]
        visited[root] = True
        while stack:
            u, p, st = stack.pop()
            if st == 0:
                parent[u] = p
                stack.append((u, p, 1))
                for v, _, _, _ in adj_list[u]:
                    if not visited[v]:
                        visited[v] = True
                        stack.append((v, u, 0))
            else:
                order.append(u)
        for u in order:
            m = 1 << u
            for v, ir, bc, is_het in adj_list[u]:
                if parent[v] == u:
                    m |= sub_mask[v]
                    if not ir:
                        bridges.append((u, v, sub_mask[v], bc, is_het))
            sub_mask[u] = m

    events: dict[int, tuple[int, float, int, int, int, int, float, float]] = {
        all_mask: (0, 0.0, -1, -1, -1, -1, 0.0, 0.0)
    }

    def add_ev(mask: int, ctype: int, cost: float, u1: int, v1: int, u2: int, v2: int, ih: float, ir_c: float) -> None:
        if mask == 0 or mask == all_mask:
            return
        prev = events.get(mask)
        if prev is None or cost < prev[1]:
            events[mask] = (ctype, cost, u1, v1, u2, v2, ih, ir_c)

    # 1. All 1-bond acyclic cleavages (both sides)
    for u, v, sm, bc, ih in bridges:
        add_ev(sm, 1, bc, v, u, v, u, ih, 0.0)
        add_ev(all_mask ^ sm, 1, bc, u, v, u, v, ih, 0.0)

    # 2. All 2-bond ring-opening cleavages via bitmask BFS
    ring_cuts = []
    bond_by_idx = {bi: (u, v, bc, ih) for u, v, bi, ir, bc, ih in bonds_info}
    seen_pairs: set[tuple[int, int]] = set()
    for br in bond_rings:
        rlen = len(br)
        if rlen > 14:
            continue
        for i in range(rlen):
            b1 = br[i]
            for j in range(i + 1, rlen):
                b2 = br[j]
                pk = (b1, b2) if b1 < b2 else (b2, b1)
                if pk in seen_pairs:
                    continue
                seen_pairs.add(pk)
                u1, v1, c1, ih1 = bond_by_idx[b1]
                u2, v2, c2, ih2 = bond_by_idx[b2]
                adj_mask[u1] ^= (1 << v1)
                adj_mask[v1] ^= (1 << u1)
                adj_mask[u2] ^= (1 << v2)
                adj_mask[v2] ^= (1 << u2)
                vis = 1 << u1
                front = vis
                while front:
                    nxt = 0
                    f = front
                    while f:
                        lsb = f & -f
                        nxt |= adj_mask[lsb.bit_length() - 1]
                        f ^= lsb
                    front = nxt & ~vis
                    vis |= front
                adj_mask[u1] ^= (1 << v1)
                adj_mask[v1] ^= (1 << u1)
                adj_mask[u2] ^= (1 << v2)
                adj_mask[v2] ^= (1 << u2)
                if vis != all_mask and vis != 0:
                    c12 = c1 + c2
                    ih12 = max(ih1, ih2)
                    r_u2, r_v2 = (u2, v2) if ((vis >> u2) & 1) else (v2, u2)
                    ring_cuts.append((vis, c12, u1, v1, r_u2, r_v2, ih12))
                    add_ev(vis, 2, c12, u1, v1, r_u2, r_v2, ih12, 1.0)
                    add_ev(all_mask ^ vis, 2, c12, v1, u1, r_v2, r_u2, ih12, 1.0)

    # 3. 2-bond bridge-bridge cleavages
    bridges_sorted = sorted(bridges, key=lambda x: x[3])[:26]
    for i in range(len(bridges_sorted)):
        u1, v1, m1, c1, ih1 = bridges_sorted[i]
        for j in range(i + 1, len(bridges_sorted)):
            u2, v2, m2, c2, ih2 = bridges_sorted[j]
            c12 = c1 + c2
            ih12 = max(ih1, ih2)
            if (m1 & m2) == m2:
                diff = m1 ^ m2
                add_ev(diff, 3, c12, v1, u1, u2, v2, ih12, 0.0)
                add_ev(all_mask ^ diff, 3, c12, u1, v1, v2, u2, ih12, 0.0)
            elif (m1 & m2) == m1:
                diff = m2 ^ m1
                add_ev(diff, 3, c12, v2, u2, u1, v1, ih12, 0.0)
                add_ev(all_mask ^ diff, 3, c12, u2, v2, v1, u1, ih12, 0.0)
            elif (m1 & m2) == 0:
                add_ev(all_mask ^ (m1 | m2), 3, c12, u1, v1, u2, v2, ih12, 0.0)

    # 4. 3-bond labile bridge x ring cleavages
    ring_sorted = sorted(ring_cuts, key=lambda x: x[1])[:24]
    for u1, v1, m1, c1, ih1 in bridges_sorted[:16]:
        for rm, c2, ru1, rv1, ru2, rv2, ih2 in ring_sorted:
            if (rm & m1) == m1:
                add_ev(rm ^ m1, 4, c1 + c2, u1, v1, ru1, rv1, max(ih1, ih2), 1.0)
            comp_rm = all_mask ^ rm
            if (comp_rm & m1) == m1:
                add_ev(comp_rm ^ m1, 4, c1 + c2, u1, v1, rv1, ru1, max(ih1, ih2), 1.0)

    items = sorted(events.items(), key=lambda kv: (0 if kv[1][0] == 0 else 1, kv[1][1], kv[1][0]))[:FIORA_MAX_CLEAVE]
    K = len(items)

    ret_mask = np.zeros((K, n), dtype=np.uint8)
    cleave_ep = np.full((K, 4), -1, dtype=np.int16)
    cleave_f = np.zeros((K, 24), dtype=np.float32)
    frag_mass = np.zeros(K, dtype=np.float64)
    frag_elem = np.zeros((K, 6), dtype=np.int16)

    tot_ec = np.array([
        elem_counts[0], elem_counts[1], elem_counts[2],
        elem_counts[3], elem_counts[4], elem_counts[6],
    ], dtype=np.float32)
    ec_scale = np.array([20.0, 6.0, 10.0, 3.0, 2.0, 3.0], dtype=np.float32)
    inv_mw = 1.0 / max(tot_mass, 1.0)
    inv_n = 1.0 / max(float(n_tot), 1.0)

    for k, (mask, (ctype, cost, u1, v1, u2, v2, ih, ir_c)) in enumerate(items):
        m_val = 0.0
        c = nn_e = o = s_e = p = cl = n_ret = 0
        mm = mask
        while mm:
            lsb = mm & -mm
            idx = lsb.bit_length() - 1
            m_val += atom_mass[idx]
            n_ret += 1
            if idx < n:
                ret_mask[k, idx] = 1
            z = atom_z_raw[idx]
            if z == 6:
                c += 1
            elif z == 7:
                nn_e += 1
            elif z == 8:
                o += 1
            elif z == 16:
                s_e += 1
            elif z == 15:
                p += 1
            elif z == 17:
                cl += 1
            mm ^= lsb
        frag_mass[k] = m_val
        frag_elem[k] = (c, nn_e, o, s_e, p, cl)
        cleave_ep[k, 0] = u1 if (0 <= u1 < n) else -1
        cleave_ep[k, 1] = v1 if (0 <= v1 < n) else -1
        cleave_ep[k, 2] = u2 if (0 <= u2 < n) else -1
        cleave_ep[k, 3] = v2 if (0 <= v2 < n) else -1

        cf = cleave_f[k]
        cf[ctype] = 1.0
        cf[5] = min(cost, 12.0) / 6.0
        cf[6] = m_val / 500.0
        cf[7] = max(tot_mass - m_val, 0.0) / 500.0
        cf[8] = m_val * inv_mw
        cf[9] = n_ret * inv_n
        cf[10] = ih
        cf[11] = ir_c
        ret_ec = np.array([c, nn_e, o, s_e, p, cl], dtype=np.float32)
        leave_ec = np.maximum(tot_ec - ret_ec, 0.0)
        cf[12:18] = ret_ec / ec_scale
        cf[18:24] = leave_ec / ec_scale

    return {
        "valid": True,
        "n_atoms": n,
        "atom_z": atom_z,
        "atom_f": atom_f,
        "adj": adj,
        "edge_f": edge_f.astype(np.float16),
        "spd": spd,
        "mol_elem": mol_elem,
        "exact_mw": tot_mass,
        "n_rings": n_rings,
        "n_cleave": K,
        "ret_mask": ret_mask,
        "cleave_ep": cleave_ep,
        "cleave_f": cleave_f,
        "frag_mass": frag_mass,
        "frag_elem": frag_elem,
    }


def collate_fiora_items(items: Sequence[tuple[dict[str, Any], int, int, float]]) -> dict[str, torch.Tensor]:
    """Dynamically pad a batch of (mol_feat, adduct_id, inst_id, ce) to batch max (N, K)."""
    B = len(items)
    N = max(it[0]["n_atoms"] for it in items)
    K = max(it[0]["n_cleave"] for it in items)

    atom_z = np.zeros((B, N), dtype=np.int64)
    atom_f = np.zeros((B, N, 14), dtype=np.float32)
    atom_mask = np.zeros((B, N), dtype=np.bool_)
    adj = np.zeros((B, N, N), dtype=np.bool_)
    edge_f = np.zeros((B, N, N, 10), dtype=np.float32)
    spd = np.full((B, N, N), 7, dtype=np.uint8)
    mol_elem = np.zeros((B, 10), dtype=np.float32)
    exact_mw = np.zeros(B, dtype=np.float64)
    n_atoms_arr = np.zeros(B, dtype=np.float32)
    n_rings_arr = np.zeros(B, dtype=np.float32)

    ret_mask = np.zeros((B, K, N), dtype=np.uint8)
    cleave_mask = np.zeros((B, K), dtype=np.bool_)
    cleave_ep = np.full((B, K, 4), -1, dtype=np.int16)
    cleave_f = np.zeros((B, K, 24), dtype=np.float32)
    frag_mass = np.zeros((B, K), dtype=np.float64)
    frag_elem = np.zeros((B, K, 6), dtype=np.int16)

    ad_id = np.zeros(B, dtype=np.int64)
    inst_id = np.zeros(B, dtype=np.int64)
    ce_arr = np.zeros(B, dtype=np.float32)

    for b, (mf, aid, iid, ce) in enumerate(items):
        na, nc = mf["n_atoms"], mf["n_cleave"]
        atom_z[b, :na] = mf["atom_z"]
        atom_f[b, :na] = mf["atom_f"]
        atom_mask[b, :na] = True
        adj[b, :na, :na] = mf["adj"]
        edge_f[b, :na, :na] = mf["edge_f"]
        spd[b, :na, :na] = mf["spd"]
        mol_elem[b] = mf["mol_elem"]
        exact_mw[b] = mf["exact_mw"]
        n_atoms_arr[b] = float(na)
        n_rings_arr[b] = float(mf["n_rings"])

        ret_mask[b, :nc, :na] = mf["ret_mask"]
        cleave_mask[b, :nc] = True
        cleave_ep[b, :nc] = mf["cleave_ep"]
        cleave_f[b, :nc] = mf["cleave_f"]
        frag_mass[b, :nc] = mf["frag_mass"]
        frag_elem[b, :nc] = mf["frag_elem"]

        ad_id[b] = aid
        inst_id[b] = iid
        ce_arr[b] = ce

    return {
        "atom_z": torch.from_numpy(atom_z),
        "atom_f": torch.from_numpy(atom_f),
        "atom_mask": torch.from_numpy(atom_mask),
        "adj": torch.from_numpy(adj),
        "edge_f": torch.from_numpy(edge_f),
        "spd": torch.from_numpy(spd),
        "mol_elem": torch.from_numpy(mol_elem),
        "exact_mw": torch.from_numpy(exact_mw),
        "n_atoms": torch.from_numpy(n_atoms_arr),
        "n_rings": torch.from_numpy(n_rings_arr),
        "ret_mask": torch.from_numpy(ret_mask),
        "cleave_mask": torch.from_numpy(cleave_mask),
        "cleave_ep": torch.from_numpy(cleave_ep),
        "cleave_f": torch.from_numpy(cleave_f),
        "frag_mass": torch.from_numpy(frag_mass),
        "frag_elem": torch.from_numpy(frag_elem),
        "ad_id": torch.from_numpy(ad_id),
        "inst_id": torch.from_numpy(inst_id),
        "ce": torch.from_numpy(ce_arr),
    }


class FioraEdgeAttnBlock(nn.Module):
    """FIORA Bond-Conditioned Local Edge-Attention GNN + Edge Update + Optional Global Attn + FiLM."""

    def __init__(
        self,
        d_model: int = 256,
        d_edge: int = 64,
        n_heads: int = 8,
        d_ff: int = 768,
        dropout: float = 0.08,
        with_global: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_edge = d_edge
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.with_global = with_global

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.e_bias = nn.Linear(d_edge, n_heads, bias=False)
        self.e_val = nn.Linear(d_edge, d_model, bias=False)
        self.local_out = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

        self.e_norm = nn.LayerNorm(d_edge)
        self.eu_proj = nn.Linear(d_model, d_edge, bias=False)
        self.ev_proj = nn.Linear(d_model, d_edge, bias=False)
        self.ee_proj = nn.Linear(d_edge, d_edge)
        self.e_out = nn.Linear(d_edge, d_edge)

        if with_global:
            self.g_norm = nn.LayerNorm(d_model)
            self.g_qkv = nn.Linear(d_model, 3 * d_model)
            self.g_out = nn.Linear(d_model, d_model)

        self.film = nn.Linear(d_model, 2 * d_model)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        h: torch.Tensor,
        e: torch.Tensor,
        cond: torch.Tensor,
        adj_self: torch.Tensor,
        adj_only: torch.Tensor,
        atom_mask: torch.Tensor,
        spd_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, N, D = h.shape
        H, hd = self.n_heads, self.head_dim

        x = self.norm1(h)
        q, k, v = self.qkv(x).view(B, N, 3, H, hd).unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * (hd ** -0.5)
        scores = scores + self.e_bias(e).permute(0, 3, 1, 2)
        scores = scores.masked_fill(~adj_self.unsqueeze(1), -1e4)
        alpha = F.softmax(scores, dim=-1)
        alpha = alpha.masked_fill(~adj_self.unsqueeze(1), 0.0)

        agg_v = torch.matmul(alpha, v).transpose(1, 2).contiguous().view(B, N, D)
        alpha_e = alpha.mean(dim=1) * adj_only.to(alpha.dtype)
        agg_e = self.e_val(torch.einsum("bij,bijd->bid", alpha_e, e))
        h = h + self.drop(self.local_out(agg_v + agg_e))

        eu = self.eu_proj(h)
        ev = self.ev_proj(h)
        e_in = self.e_norm(e)
        e_upd = self.e_out(F.gelu(eu.unsqueeze(2) + ev.unsqueeze(1) + self.ee_proj(e_in)))
        e = e + self.drop(e_upd) * adj_only.unsqueeze(-1).to(e.dtype)

        if self.with_global:
            gx = self.g_norm(h)
            gq, gk, gv = self.g_qkv(gx).view(B, N, 3, H, hd).unbind(dim=2)
            g_out = F.scaled_dot_product_attention(
                gq.transpose(1, 2),
                gk.transpose(1, 2),
                gv.transpose(1, 2),
                attn_mask=spd_bias.to(gq.dtype) if spd_bias is not None else None,
                dropout_p=self.drop.p if self.training else 0.0,
            )
            h = h + self.drop(self.g_out(g_out.transpose(1, 2).contiguous().view(B, N, D)))

        gamma, beta = self.film(cond).chunk(2, dim=-1)
        h_mod = self.norm2(h) * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1)
        h = h + self.ffn(h_mod)
        h = h * atom_mask.unsqueeze(-1).to(h.dtype)
        return h, e


class CleaveTransformerBlock(nn.Module):
    """Pre-LN Competition Transformer across cleavage events with FiLM conditioning."""

    def __init__(self, d_model: int = 256, n_heads: int = 8, d_ff: int = 768, dropout: float = 0.08) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.o_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.film = nn.Linear(d_model, 2 * d_model)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, cond: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        B, K, D = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(B, K, 3, self.n_heads, self.head_dim).unbind(dim=2)
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            attn_mask=attn_bias.to(q.dtype),
            dropout_p=self.drop.p if self.training else 0.0,
        )
        x = x + self.drop(self.o_proj(out.transpose(1, 2).contiguous().view(B, K, D)))
        gamma, beta = self.film(cond).chunk(2, dim=-1)
        x_mod = self.norm2(x) * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1)
        return x + self.ffn(x_mod)


class FioraPosNegModel(nn.Module):
    """All-Polarity FIORA-PosNeg Bond-Cleavage Edge-Attention GNN Forward Spectrum Generator (12,150,153 params)."""

    def __init__(
        self,
        d_model: int = 256,
        d_edge: int = 64,
        n_heads: int = 8,
        d_ff: int = 768,
        n_gnn_layers: int = 8,
        n_comp_layers: int = 3,
        dropout: float = 0.08,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_edge = d_edge
        self.n_heads = n_heads
        self.cfg = dict(
            d_model=d_model,
            d_edge=d_edge,
            n_heads=n_heads,
            d_ff=d_ff,
            n_gnn_layers=n_gnn_layers,
            n_comp_layers=n_comp_layers,
            dropout=dropout,
        )

        self.register_buffer("chan_offs", torch.tensor(FIORA_ADDUCT_CHAN_OFFS_NP, dtype=torch.float64), persistent=False)
        self.register_buffer("ad_is_metal", torch.tensor(FIORA_ADDUCT_IS_METAL_NP, dtype=torch.bool), persistent=False)
        self.register_buffer("ad_shift", torch.tensor(FIORA_ADDUCT_SHIFT_NP, dtype=torch.float64), persistent=False)
        self.register_buffer("ce_centers", torch.linspace(5.0, 100.0, 16, dtype=torch.float32), persistent=False)
        neg_mask_list = [ad in FIORA_NEG_ADDUCTS for ad in FIORA_ADDUCT_LIST]
        self.register_buffer("ad_is_neg", torch.tensor(neg_mask_list, dtype=torch.long), persistent=False)

        self.ad_emb = nn.Embedding(len(FIORA_ADDUCT_LIST), 32)
        self.pol_emb = nn.Embedding(2, 8)
        self.inst_emb = nn.Embedding(2, 8)
        cond_in = 32 + 8 + 8 + 16 + 2 + 4 + 10
        self.cond_enc = nn.Sequential(
            nn.Linear(cond_in, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        self.atom_z_emb = nn.Embedding(13, 64)
        self.atom_enc = nn.Sequential(
            nn.Linear(64 + 14, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.edge_enc = nn.Sequential(
            nn.Linear(10, d_edge),
            nn.LayerNorm(d_edge),
            nn.GELU(),
            nn.Linear(d_edge, d_edge),
        )
        self.spd_bias = nn.Embedding(8, n_heads)

        self.gnn_layers = nn.ModuleList([
            FioraEdgeAttnBlock(
                d_model=d_model,
                d_edge=d_edge,
                n_heads=n_heads,
                d_ff=d_ff,
                dropout=dropout,
                with_global=(i % 2 == 1),
            )
            for i in range(n_gnn_layers)
        ])

        self.stack_indices = [i for i in range(n_gnn_layers) if (i % 2 == 1)]
        self.layer_stack_proj = nn.Sequential(
            nn.Linear(d_model * len(self.stack_indices), d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        self.charge_scorer = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Linear(d_model * 2, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )

        ev_in = d_model * 9 + d_edge + 24 + 1
        self.event_enc = nn.Sequential(
            nn.Linear(ev_in, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
        )

        self.comp_layers = nn.ModuleList([
            CleaveTransformerBlock(d_model=d_model, n_heads=n_heads, d_ff=d_ff, dropout=dropout)
            for _ in range(n_comp_layers)
        ])

        self.out_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, FIORA_N_CHANNELS),
        )
        self.ad_chan_bias = nn.Embedding(len(FIORA_ADDUCT_LIST), FIORA_N_CHANNELS)
        nn.init.zeros_(self.ad_chan_bias.weight)

    def _compute_exact_mz_and_gate(
        self,
        frag_mass: torch.Tensor,
        frag_elem: torch.Tensor,
        exact_mw: torch.Tensor,
        ad_id: torch.Tensor,
        cleave_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with _icx_no_autocast(frag_mass.device.type):
            offs = self.chan_offs[ad_id]
            prec_mz = exact_mw + self.ad_shift[ad_id]
            mz64 = frag_mass.unsqueeze(-1) + offs.unsqueeze(1)

            C = frag_elem[:, :, 0]
            N_e = frag_elem[:, :, 1]
            O = frag_elem[:, :, 2]
            S = frag_elem[:, :, 3]
            Cl = frag_elem[:, :, 5]
            is_met = self.ad_is_metal[ad_id].unsqueeze(1)

            gate = torch.ones_like(mz64, dtype=torch.bool)
            gate[:, :, 8] = O >= 1
            gate[:, :, 9] = O >= 2
            gate[:, :, 10] = (C >= 1) & (O >= 1)
            gate[:, :, 11] = (C >= 1) & (O >= 2)
            gate[:, :, 12] = N_e >= 1
            gate[:, :, 13] = (C >= 2) & (O >= 1)
            gate[:, :, 14] = (C >= 1) & (O >= 1)
            gate[:, :, 15] = (C >= 1) & (O >= 2)
            gate[:, :, 16] = (C >= 6) & (O >= 5)
            gate[:, :, 17] = (S >= 1) & (O >= 3)
            gate[:, :, 18] = Cl >= 1

            gate[:, :, 19] = torch.where(is_met, O >= 1, (C >= 5) & (O >= 4))
            gate[:, :, 20] = torch.where(is_met, (C >= 1) & (O >= 1), (C >= 6) & (O >= 4))
            gate[:, :, 21] = torch.where(is_met, (C >= 1) & (O >= 2), C >= 2)

            gate = gate & cleave_mask.unsqueeze(-1) & (mz64 > 20.0) & (mz64 <= prec_mz.view(-1, 1, 1) + 2.0)
            any_valid = gate.flatten(1).any(dim=1)
            if not any_valid.all():
                gate[~any_valid, 0, 5] = True
            return mz64.float(), gate, prec_mz.float()

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        atom_z = batch["atom_z"]
        atom_f = batch["atom_f"]
        atom_mask = batch["atom_mask"]
        adj = batch["adj"]
        edge_f = batch["edge_f"]
        spd = batch["spd"]
        ad_id = batch["ad_id"]
        inst_id = batch["inst_id"]
        ce = batch["ce"]

        B, N = atom_z.shape
        K = batch["cleave_mask"].shape[1]
        device = atom_z.device

        ce_rbf = torch.exp(-0.5 * ((ce.unsqueeze(-1) - self.ce_centers) / 8.0) ** 2)
        ce_sc = torch.stack([ce / 100.0, torch.log1p(ce.clamp(min=0.0)) / 5.0], dim=-1)
        mw_f = batch["exact_mw"].float()
        size_f = torch.stack([
            mw_f / 1000.0,
            torch.log1p(mw_f.clamp(min=1.0)) / 7.0,
            batch["n_atoms"] / 64.0,
            batch["n_rings"] / 8.0,
        ], dim=-1)
        pol_id = 1 - self.ad_is_neg[ad_id]
        cond_raw = torch.cat([
            self.ad_emb(ad_id),
            self.pol_emb(pol_id),
            self.inst_emb(inst_id),
            ce_rbf,
            ce_sc,
            size_f,
            batch["mol_elem"],
        ], dim=-1)
        cond = self.cond_enc(cond_raw)

        h = self.atom_enc(torch.cat([self.atom_z_emb(atom_z), atom_f], dim=-1))
        h = h * atom_mask.unsqueeze(-1).to(h.dtype)
        e = self.edge_enc(edge_f) * adj.unsqueeze(-1).to(h.dtype)

        eye = torch.eye(N, dtype=torch.bool, device=device).unsqueeze(0)
        adj_self = adj | (eye & atom_mask.unsqueeze(1))
        spd_b = self.spd_bias(spd.long()).permute(0, 3, 1, 2)
        spd_b = spd_b.masked_fill(~atom_mask.unsqueeze(1).unsqueeze(2), -1e4)

        stacked = []
        for idx_l, layer in enumerate(self.gnn_layers):
            h, e = layer(h, e, cond, adj_self, adj, atom_mask, spd_b if layer.with_global else None)
            if idx_l in self.stack_indices:
                stacked.append(h)

        h_node = self.layer_stack_proj(torch.cat(stacked, dim=-1)) * atom_mask.unsqueeze(-1).to(h.dtype)
        n_at_cnt = atom_mask.float().sum(dim=1, keepdim=True).clamp(min=1.0)
        h_mol = (h_node.float().sum(dim=1) / n_at_cnt).to(h_node.dtype)

        ret_m = batch["ret_mask"].bool()
        leave_m = atom_mask.unsqueeze(1) & (~ret_m)
        ret_mf = ret_m.to(h_node.dtype)
        leave_mf = leave_m.to(h_node.dtype)
        n_ret = ret_mf.sum(dim=-1, keepdim=True).clamp(min=1.0)
        n_leave = leave_mf.sum(dim=-1, keepdim=True).clamp(min=1.0)

        h_ret_mean = torch.bmm(ret_mf, h_node) / n_ret
        h_leave_mean = torch.bmm(leave_mf, h_node) / n_leave

        chg_in = torch.cat([h_node, cond.unsqueeze(1).expand(-1, N, -1)], dim=-1)
        a_chg = self.charge_scorer(chg_in).squeeze(-1).float()
        a_chg_ret = a_chg.unsqueeze(1).masked_fill(~ret_m, -1e4)
        a_chg_leave = a_chg.unsqueeze(1).masked_fill(~leave_m, -1e4)

        w_ret = F.softmax(a_chg_ret, dim=-1).masked_fill(~ret_m, 0.0).to(h_node.dtype)
        w_leave = F.softmax(a_chg_leave, dim=-1).masked_fill(~leave_m, 0.0).to(h_node.dtype)
        h_ret_chg = torch.bmm(w_ret, h_node)
        h_leave_chg = torch.bmm(w_leave, h_node)

        has_leave = leave_m.any(dim=-1)
        lse_ret = torch.logsumexp(a_chg_ret, dim=-1)
        lse_leave = torch.where(has_leave, torch.logsumexp(a_chg_leave, dim=-1), torch.zeros_like(lse_ret))
        chg_margin = ((lse_ret - lse_leave) / 5.0).clamp(-5.0, 5.0).unsqueeze(-1).to(h_node.dtype)

        ep = batch["cleave_ep"].long()
        b_idx = torch.arange(B, device=device).view(B, 1)
        ep_u1 = ep[:, :, 0].clamp(min=0)
        ep_v1 = ep[:, :, 1].clamp(min=0)
        ep_u2 = ep[:, :, 2].clamp(min=0)
        ep_v2 = ep[:, :, 3].clamp(min=0)
        has_ep1 = (ep[:, :, 0] >= 0).unsqueeze(-1).to(h_node.dtype)
        has_ep2 = (ep[:, :, 2] >= 0).unsqueeze(-1).to(h_node.dtype)

        h_ep_ret = 0.5 * (h_node[b_idx, ep_u1] * has_ep1 + h_node[b_idx, ep_u2] * has_ep2)
        h_ep_leave = 0.5 * (h_node[b_idx, ep_v1] * has_ep1 + h_node[b_idx, ep_v2] * has_ep2)
        e_cut = 0.5 * (e[b_idx, ep_u1, ep_v1] * has_ep1 + e[b_idx, ep_u2, ep_v2] * has_ep2)

        ev_feat = torch.cat([
            h_ret_mean,
            h_leave_mean,
            h_ret_chg,
            h_leave_chg,
            h_ep_ret,
            h_ep_leave,
            h_ep_ret - h_ep_leave,
            e_cut,
            h_mol.unsqueeze(1).expand(-1, K, -1),
            cond.unsqueeze(1).expand(-1, K, -1),
            batch["cleave_f"].to(h_node.dtype),
            chg_margin,
        ], dim=-1)
        z = self.event_enc(ev_feat)

        cmask = batch["cleave_mask"]
        c_bias = torch.zeros((B, 1, 1, K), dtype=z.dtype, device=device).masked_fill(~cmask.view(B, 1, 1, K), -1e4)
        for blk in self.comp_layers:
            z = blk(z, cond, c_bias)

        logits = self.out_head(z) + self.ad_chan_bias(ad_id).unsqueeze(1)
        pred_mz, valid_gate, prec_mz = self._compute_exact_mz_and_gate(
            batch["frag_mass"], batch["frag_elem"], batch["exact_mw"], ad_id, cmask
        )

        flat_logits = logits.float().flatten(1)
        flat_gate = valid_gate.flatten(1)
        flat_mz = pred_mz.flatten(1)
        flat_probs = F.softmax(flat_logits.masked_fill(~flat_gate, -1e9), dim=-1)
        flat_probs = flat_probs * flat_gate.float()
        flat_probs = flat_probs / flat_probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)

        return {
            "pred_mz": flat_mz,
            "pred_probs": flat_probs,
            "valid_gate": flat_gate,
            "prec_mz": prec_mz,
        }


def fiora_exact_spec_to_numpy_peaks(
    mz_row: np.ndarray,
    prob_row: np.ndarray,
    valid_row: np.ndarray,
    coalesce_da: float = 0.003,
    min_rel: float = 0.001,
    max_peaks: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    """Single-linkage 3-mDa coalescing into sorted (mz, rel_intensity) float64 arrays."""
    m = valid_row & (prob_row > 1e-7)
    if not np.any(m):
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    mz = mz_row[m].astype(np.float64)
    pr = prob_row[m].astype(np.float64)
    order = np.argsort(mz)
    mz, pr = mz[order], pr[order]

    splits = np.nonzero(np.diff(mz) > coalesce_da)[0] + 1
    starts = np.concatenate(([0], splits))
    c_pr = np.add.reduceat(pr, starts)
    c_mz = np.add.reduceat(mz * pr, starts) / np.maximum(c_pr, 1e-12)

    mx = float(c_pr.max())
    if mx <= 0.0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    rel = c_pr / mx
    keep = rel >= min_rel
    c_mz, rel = c_mz[keep], rel[keep]
    if len(c_mz) > max_peaks:
        top = np.argsort(-rel)[:max_peaks]
        c_mz, rel = c_mz[top], rel[top]
        o2 = np.argsort(c_mz)
        c_mz, rel = c_mz[o2], rel[o2]
    return c_mz, rel


def fiora_exact_cosine_score_np(
    qmz: np.ndarray,
    qit: np.ndarray,
    pmz: np.ndarray,
    pit: np.ndarray,
) -> float:
    """Exact-mass +/-15 ppm / +/-0.015 Da weighted sqrt-cosine (mz^0.5 * sqrt(I))."""
    if len(qmz) == 0 or len(pmz) == 0:
        return 0.0
    idx = np.searchsorted(qmz, pmz)
    n_q = len(qmz)
    i_r = np.minimum(idx, n_q - 1)
    i_l = np.maximum(idx - 1, 0)
    d_r = np.abs(qmz[i_r] - pmz)
    d_l = np.abs(qmz[i_l] - pmz)
    choose_l = (idx > 0) & ((idx >= n_q) | (d_l <= d_r))
    best_q = np.where(choose_l, i_l, i_r)
    best_d = np.where(choose_l, d_l, d_r)
    tol = np.maximum(0.015, 15e-6 * qmz[best_q])
    hit = best_d <= tol

    p_on_q = np.zeros(n_q, dtype=np.float64)
    if np.any(hit):
        np.add.at(p_on_q, best_q[hit], pit[hit])
    unm = ~hit
    dot = float(np.sum(qmz * np.sqrt(p_on_q * qit)))
    p_nsq = float(np.sum(qmz * p_on_q) + (np.sum(pmz[unm] * pit[unm]) if np.any(unm) else 0.0))
    q_nsq = float(np.sum(qmz * qit))
    denom = math.sqrt(max(p_nsq * q_nsq, 1e-24))
    return float(min(1.0, max(0.0, dot / denom))) if denom > 0.0 else 0.0


def fiora_prep_query(
    mz: np.ndarray,
    it: np.ndarray,
    floor: float = _FIORA_ENT_FLOOR,
    topk: int = _FIORA_ENT_TOPK,
    power: float = _FIORA_ENT_POWER,
    ent_weight: bool = _FIORA_ENT_ENTW,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact bit-for-bit pure-NumPy port of ice_runner.prep_query (entropy-weighted probability vector)."""
    mz_a = np.asarray(mz, dtype=np.float64)
    it_a = np.asarray(it, dtype=np.float64)
    if len(mz_a) == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    mx = float(it_a.max())
    if mx <= 0.0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    idx = np.flatnonzero(it_a >= floor * mx)
    if len(idx) == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    if len(idx) > topk:
        o = np.argsort(it_a[idx])[len(idx) - topk :]
        idx = np.sort(idx[o])
    om = mz_a[idx].astype(np.float64, copy=True)
    oi = it_a[idx].astype(np.float64, copy=True)
    p = oi ** power if power != 1.0 else oi.copy()
    s = float(p.sum())
    if s <= 0.0:
        return om, p
    p /= s
    if ent_weight:
        pos = p > 0.0
        S = float(-np.sum(p[pos] * np.log(p[pos]))) if np.any(pos) else 0.0
        if S < 3.0:
            w = 0.25 + 0.25 * S
            p = p ** w
            s2 = float(p.sum())
            if s2 > 0.0:
                p /= s2
    return om, p


def fiora_entropy_sim(
    qmz: np.ndarray,
    qp: np.ndarray,
    cmz: np.ndarray,
    cp: np.ndarray,
    tol: float = _FIORA_ENT_TOL,
    ppm_tol: float = _FIORA_ENT_PPM,
) -> float:
    """Exact bit-for-bit pure-Python/NumPy port of ice_runner.entropy_sim (0.01 Da / 20 ppm)."""
    n = len(qmz)
    m = len(cmz)
    if n == 0 or m == 0:
        return 0.0
    pos_a = qp > 0.0
    SA = float(-np.sum(qp[pos_a] * np.log(qp[pos_a]))) if np.any(pos_a) else 0.0
    pos_b = cp > 0.0
    SB = float(-np.sum(cp[pos_b] * np.log(cp[pos_b]))) if np.any(pos_b) else 0.0
    SAB = 0.0
    i = 0
    j = 0
    ppm_scale = ppm_tol * 1e-6
    _log = math.log
    ql = qmz.tolist()
    qpl = qp.tolist()
    cl = cmz.tolist()
    cpl = cp.tolist()
    while i < n and j < m:
        qi = ql[i]
        pt = qi * ppm_scale
        t = pt if pt > tol else tol
        d = qi - cl[j]
        if d < -t:
            v = qpl[i] * 0.5
            i += 1
        elif d > t:
            v = cpl[j] * 0.5
            j += 1
        else:
            v = (qpl[i] + cpl[j]) * 0.5
            i += 1
            j += 1
        if v > 0.0:
            SAB -= v * _log(v)
    while i < n:
        v = qpl[i] * 0.5
        if v > 0.0:
            SAB -= v * _log(v)
        i += 1
    while j < m:
        v = cpl[j] * 0.5
        if v > 0.0:
            SAB -= v * _log(v)
        j += 1
    s = 1.0 - (2.0 * SAB - SA - SB) / _FIORA_LOG4
    if s < _FIORA_SIM_EPS:
        return 0.0
    if s > 1.0:
        return 1.0
    return float(s)


def load_fiora_checkpoint(ckpt_path: str, device: torch.device) -> FioraPosNegModel:
    """Load a FIORA-PosNeg checkpoint strictly (`weights_only=True`, `strict=True`) into eval mode."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = ck.get("config") or {}
    sd = {
        k: (v.float() if v.is_floating_point() else v)
        for k, v in ck["state_dict"].items()
    }
    model = FioraPosNegModel(
        d_model=int(cfg.get("d_model", 256)),
        d_edge=int(cfg.get("d_edge", 64)),
        n_heads=int(cfg.get("n_heads", 8)),
        d_ff=int(cfg.get("d_ff", 768)),
        n_gnn_layers=int(cfg.get("n_gnn_layers", 8)),
        n_comp_layers=int(cfg.get("n_comp_layers", 3)),
        dropout=float(cfg.get("dropout", 0.08)),
    )
    model.load_state_dict(sd, strict=True)
    return model.to(device).eval()


def build_fiora_posneg_items(
    test_df: Any,
    cands_by_mid: Mapping[str, Sequence[str]],
    apply_timstof_pos_efix: bool = True,
) -> list[dict[str, Any]]:
    """Extract clean all-polarity spectra per molecule with exact -0.00054858 Da timsTOF pos fix."""
    wanted_set = {str(m) for m, cs in cands_by_mid.items() if cs}
    by_mid: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in test_df.itertuples(index=False):
        mid = str(r.molecule_id)
        if mid not in wanted_set:
            continue
        try:
            prec = float(r.precursor_mz)
        except Exception:
            continue
        if not math.isfinite(prec) or prec <= 50.0:
            continue
        ad_raw = getattr(r, "adduct", None)
        ad = fiora_norm_adduct(ad_raw)
        is_neg = ad in FIORA_NEG_ADDUCTS
        instr_raw = getattr(r, "instrument_type", None)
        instr_s = "" if (instr_raw is None or (isinstance(instr_raw, float) and math.isnan(instr_raw))) else str(instr_raw)

        mz_raw = getattr(r, "ms2_mzs", None)
        it_raw = getattr(r, "ms2_normalized_intensities", None)
        if mz_raw is None or it_raw is None:
            continue
        mz_a = np.asarray(mz_raw, dtype=np.float64)
        it_a = np.asarray(it_raw, dtype=np.float64)
        if apply_timstof_pos_efix and (not is_neg) and ("timstof" in instr_s.lower()):
            prec = prec - ELECTRON_MASS
            mz_a = np.where(mz_a > 0.0, mz_a - ELECTRON_MASS, mz_a)

        peaks = _icx_clean_target_peaks(mz_a, it_a, prec, max_peaks=128)
        if peaks is None or len(peaks) == 0:
            continue
        ce = _icx_spectrum_ce(
            getattr(r, "collision_energy_ev", None),
            getattr(r, "collision_energy_orig", None),
            getattr(r, "collision_energy_orig_units", None),
        )
        instr_tok = _icx_instr_token(instr_s)
        by_mid[mid].append({
            "ad": ad,
            "ce": float(ce),
            "instr": instr_tok,
            "prec": float(prec),
            "mz": peaks[:, 0].astype(np.float64).tolist(),
            "it": peaks[:, 1].astype(np.float64).tolist(),
        })

    items: list[dict[str, Any]] = []
    for mid, cands in cands_by_mid.items():
        m = str(mid)
        sp = by_mid.get(m)
        if sp and cands:
            items.append({"mid": m, "spectra": sp, "cands": [str(c) for c in cands]})
    return items


@torch.no_grad()
def run_fiora_posneg_worker(
    ckpt_paths: Sequence[str],
    items: Sequence[dict[str, Any]],
    out_json: str | None = None,
    device: str = "cuda",
    budget_s: float = 600.0,
    bs_max: int = 64,
    chunk_mols: int = 40,
    avg_mode: str = "score",
    quiet: bool = False,
) -> tuple[dict[str, dict[str, dict[str, float | None]]], dict[str, Any]]:
    """Single-device FIORA-PosNeg worker with shared candidate featurization, batching & partial flush."""
    t0 = time.time()
    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    use_amp = dev.type == "cuda"
    if use_amp:
        try:
            bf16_ok = bool(torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability(dev)[0] >= 8)
        except Exception:
            bf16_ok = False
        amp_dtype = torch.bfloat16 if bf16_ok else torch.float16
    else:
        amp_dtype = torch.float32

    out_hyb: dict[str, dict[str, float | None]] = {
        str(it["mid"]): {str(c): None for c in it["cands"]} for it in items
    }
    out_ent: dict[str, dict[str, float | None]] = {
        str(it["mid"]): {str(c): None for c in it["cands"]} for it in items
    }
    out_cos: dict[str, dict[str, float | None]] = {
        str(it["mid"]): {str(c): None for c in it["cands"]} for it in items
    }

    def _flush() -> None:
        if not out_json:
            return
        tmp = f"{out_json}.tmp{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump({"hybrid": out_hyb, "entropy": out_ent, "cosine": out_cos}, fh, allow_nan=False)
        os.replace(tmp, out_json)

    meta: dict[str, Any] = {
        "status": "init",
        "device": str(dev),
        "amp_dtype": str(amp_dtype),
        "n_folds": len(ckpt_paths),
        "ckpts": [os.path.basename(p) for p in ckpt_paths],
        "n_items": len(items),
        "avg_mode": avg_mode,
        "mols_done": 0,
        "jobs_done": 0,
        "budget_hit": False,
    }
    _flush()

    if not items or not ckpt_paths:
        meta["status"] = "empty"
        meta["seconds"] = round(time.time() - t0, 2)
        if out_json:
            with open(out_json + ".meta.json", "w", encoding="utf-8") as fh:
                json.dump(meta, fh, indent=2)
        return {"hybrid": out_hyb, "entropy": out_ent, "cosine": out_cos}, meta

    # 1. Featurize every unique candidate SMILES ONCE across all spectra & folds
    t_f0 = time.time()
    feat_map: dict[str, dict[str, Any]] = {}
    for it in items:
        for s in it["cands"]:
            if s not in feat_map:
                feat_map[s] = featurize_fiora_mol(s)
    meta["n_unique_cands"] = len(feat_map)
    meta["n_valid_cands"] = sum(1 for f in feat_map.values() if f.get("valid", False))
    meta["feat_seconds"] = round(time.time() - t_f0, 3)

    # 2. Load all fold checkpoints onto device (~24 MB fp16 / 48 MB fp32 per fold)
    t_l0 = time.time()
    models = [load_fiora_checkpoint(p, dev) for p in ckpt_paths]
    n_folds = len(models)
    meta["load_seconds"] = round(time.time() - t_l0, 3)

    # Cache: (smi, ad, instr, ce) -> list of (raw_mz, raw_rel, ent_mz, ent_p) of length n_folds (or 1 if avg_mode=='spectrum')
    spec_cache: dict[tuple[str, str, str, float], list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = {}
    budget_hit = False

    try:
        for ch_start in range(0, len(items), max(1, int(chunk_mols))):
            if (time.time() - t0) >= float(budget_s):
                budget_hit = True
                break
            chunk_items = items[ch_start : ch_start + max(1, int(chunk_mols))]

            # Collect unique uncached prediction jobs for this chunk, sorted by n_atoms
            need_jobs: dict[tuple[str, str, str, float], int] = {}
            for it in chunk_items:
                for sp in it["spectra"]:
                    ad, instr, ce = sp["ad"], sp["instr"], float(sp["ce"])
                    for csmi in it["cands"]:
                        mf = feat_map[csmi]
                        if not mf.get("valid", False):
                            continue
                        key = (csmi, ad, instr, ce)
                        if key not in spec_cache and key not in need_jobs:
                            need_jobs[key] = int(mf["n_atoms"])

            sorted_jobs = sorted(need_jobs.keys(), key=lambda k: need_jobs[k])
            for bi in range(0, len(sorted_jobs), max(1, int(bs_max))):
                if (time.time() - t0) >= float(budget_s):
                    budget_hit = True
                    break
                batch_keys = sorted_jobs[bi : bi + max(1, int(bs_max))]
                col_items = [
                    (
                        feat_map[csmi],
                        FIORA_ADDUCT_TO_ID[ad],
                        FIORA_INST_TO_ID.get(instr, 0),
                        float(ce),
                    )
                    for (csmi, ad, instr, ce) in batch_keys
                ]
                batch_t = {
                    k: v.to(dev, non_blocking=(dev.type == "cuda"))
                    for k, v in collate_fiora_items(col_items).items()
                }

                if avg_mode == "spectrum":
                    prob_acc = None
                    mz_ref = None
                    vg_ref = None
                    for mdl in models:
                        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                            out = mdl(batch_t)
                        if prob_acc is None:
                            prob_acc = out["pred_probs"].float()
                            mz_ref = out["pred_mz"].float().cpu().numpy()
                            vg_ref = out["valid_gate"].cpu().numpy()
                        else:
                            prob_acc = prob_acc + out["pred_probs"].float()
                    prs_avg = (prob_acc / float(n_folds)).cpu().numpy()
                    for j, key in enumerate(batch_keys):
                        pmz, prel = fiora_exact_spec_to_numpy_peaks(mz_ref[j], prs_avg[j], vg_ref[j])
                        emz, ep = fiora_prep_query(pmz, prel) if len(pmz) > 0 else (pmz, prel)
                        spec_cache[key] = [(pmz, prel, emz, ep)]
                else:
                    fold_preds: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
                    for mdl in models:
                        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                            out = mdl(batch_t)
                        fold_preds.append((
                            out["pred_mz"].float().cpu().numpy(),
                            out["pred_probs"].float().cpu().numpy(),
                            out["valid_gate"].cpu().numpy(),
                        ))
                    for j, key in enumerate(batch_keys):
                        entries = []
                        for mzs, prs, vgs in fold_preds:
                            pmz, prel = fiora_exact_spec_to_numpy_peaks(mzs[j], prs[j], vgs[j])
                            emz, ep = fiora_prep_query(pmz, prel) if len(pmz) > 0 else (pmz, prel)
                            entries.append((pmz, prel, emz, ep))
                        spec_cache[key] = entries

                meta["jobs_done"] += len(batch_keys)

            # Score all molecules in this chunk whose predictions are available
            for it in chunk_items:
                mid = str(it["mid"])
                q_preps = []
                for sp in it["spectra"]:
                    qm_r = np.asarray(sp["mz"], dtype=np.float64)
                    qi_r = np.asarray(sp["it"], dtype=np.float64)
                    qm_e, qp_e = fiora_prep_query(qm_r, qi_r)
                    if len(qm_e) > 0:
                        q_preps.append((sp["ad"], sp["instr"], float(sp["ce"]), qm_e, qp_e, qm_r, qi_r))
                if not q_preps:
                    continue
                scored_any = False
                for csmi in it["cands"]:
                    se_l: list[float] = []
                    sc_l: list[float] = []
                    sh_l: list[float] = []
                    for ad, instr, ce, qm_e, qp_e, qm_r, qi_r in q_preps:
                        entries = spec_cache.get((csmi, ad, instr, ce))
                        if not entries:
                            continue
                        fe_l: list[float] = []
                        fc_l: list[float] = []
                        fh_l: list[float] = []
                        for pmz, prel, emz, ep in entries:
                            if len(pmz) == 0:
                                continue
                            s_e = fiora_entropy_sim(qm_e, qp_e, emz, ep) if len(emz) > 0 else 0.0
                            s_c = fiora_exact_cosine_score_np(qm_r, qi_r, pmz, prel)
                            fe_l.append(s_e)
                            fc_l.append(s_c)
                            fh_l.append(0.5 * s_e + 0.5 * s_c)
                        if fh_l:
                            se_l.append(float(np.mean(fe_l)))
                            sc_l.append(float(np.mean(fc_l)))
                            sh_l.append(float(np.mean(fh_l)))
                    if sh_l:
                        out_ent[mid][csmi] = float(np.mean(se_l))
                        out_cos[mid][csmi] = float(np.mean(sc_l))
                        out_hyb[mid][csmi] = float(np.mean(sh_l))
                        scored_any = True
                if scored_any:
                    meta["mols_done"] += 1

            _flush()
            if budget_hit:
                break
    finally:
        del models
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    meta["budget_hit"] = budget_hit
    meta["status"] = "budget_partial" if budget_hit else "ok"
    meta["seconds"] = round(time.time() - t0, 2)
    _flush()
    if out_json:
        with open(out_json + ".meta.json", "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2)
    if not quiet:
        print(f"[fiora-worker] {json.dumps(meta)}", file=sys.stderr, flush=True)
    return {"hybrid": out_hyb, "entropy": out_ent, "cosine": out_cos}, meta


def run_fiora_posneg(
    test_df: Any,
    cands_by_mid: Mapping[str, Sequence[str]],
    model_dir: str | Path = DEFAULT_MODEL_DIR,
    ckpt_paths: Sequence[str] | None = None,
    device: str | torch.device | None = None,
    bs_max: int = 64,
    budget_s: float = 600.0,
    sim_mode: str = "hybrid",
    avg_mode: str = "score",
    apply_timstof_pos_efix: bool = True,
    use_multi_gpu: bool = True,
    workdir: str | None = None,
    chunk_mols: int = 40,
) -> dict[str, Any]:
    """Run 1..K-fold All-Polarity FIORA-PosNeg forward inference (CPU / 1xGPU / 2xT4 shard).

    Returns:
      {
        "scores":  {mid: {smi: float | None}},  # selected by sim_mode ("hybrid" default)
        "hybrid":  {mid: {smi: float | None}},  # 0.5*entropy + 0.5*cosine
        "entropy": {mid: {smi: float | None}},  # exact spectral entropy sim
        "cosine":  {mid: {smi: float | None}},  # exact +/-15ppm / +/-0.015 Da weighted sqrt-cosine
        "meta":    {...},
      }
    """
    t0 = time.time()
    ckpts = list(ckpt_paths) if ckpt_paths is not None else discover_fiora_checkpoints(model_dir)
    if not ckpts:
        return {
            "scores": {}, "hybrid": {}, "entropy": {}, "cosine": {},
            "meta": {"status": "no_checkpoints", "n_folds": 0, "seconds": 0.0},
        }

    items = build_fiora_posneg_items(test_df, cands_by_mid, apply_timstof_pos_efix=apply_timstof_pos_efix)
    if not items:
        return {
            "scores": {}, "hybrid": {}, "entropy": {}, "cosine": {},
            "meta": {"status": "no_items", "n_folds": len(ckpts), "seconds": round(time.time() - t0, 2)},
        }

    if device is None:
        dev_str = "cuda:0" if torch.cuda.is_available() else "cpu"
    else:
        dev_str = str(device)
    dev_type = "cuda" if (dev_str.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    n_gpu = torch.cuda.device_count() if dev_type == "cuda" else 0
    n_shards = 2 if (use_multi_gpu and n_gpu >= 2 and len(items) >= 24) else 1

    if n_shards == 2:
        wdir = workdir or tempfile.mkdtemp(prefix="ace_fiora_")
        os.makedirs(wdir, exist_ok=True)
        shards = [items[0::2], items[1::2]]
        procs = []
        out_paths = []
        this_py = os.path.abspath(__file__)
        for si, sh in enumerate(shards):
            inp_p = os.path.join(wdir, f"fiora_in_s{si}.json")
            out_p = os.path.join(wdir, f"fiora_out_s{si}.json")
            out_paths.append(out_p)
            with open(inp_p, "w", encoding="utf-8") as fh:
                json.dump(sh, fh, allow_nan=False)
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(si)
            cmd = [
                sys.executable, this_py,
                "--mode", "fiora",
                "--inp", inp_p,
                "--out", out_p,
                "--ckpts", *ckpts,
                "--device", "cuda:0",
                "--budget", str(float(budget_s)),
                "--bs", str(int(bs_max)),
                "--chunk-mols", str(int(chunk_mols)),
                "--avg-mode", str(avg_mode),
                "--quiet",
            ]
            procs.append(subprocess.Popen(cmd, env=env))
        rcs = [p.wait() for p in procs]
        out_hyb: dict[str, dict[str, float | None]] = {}
        out_ent: dict[str, dict[str, float | None]] = {}
        out_cos: dict[str, dict[str, float | None]] = {}
        shard_metas = []
        for out_p in out_paths:
            if os.path.isfile(out_p):
                d = json.load(open(out_p, encoding="utf-8"))
                out_hyb.update(d.get("hybrid") or {})
                out_ent.update(d.get("entropy") or {})
                out_cos.update(d.get("cosine") or {})
            mp = out_p + ".meta.json"
            if os.path.isfile(mp):
                shard_metas.append(json.load(open(mp, encoding="utf-8")))
        res_all = {"hybrid": out_hyb, "entropy": out_ent, "cosine": out_cos}
        meta = {
            "status": "ok" if all(rc == 0 for rc in rcs) else f"partial_rc_{rcs}",
            "n_shards": 2,
            "n_folds": len(ckpts),
            "ckpts": [os.path.basename(p) for p in ckpts],
            "n_mols": len(items),
            "mols_scored": sum(1 for d in out_hyb.values() if any(v is not None for v in d.values())),
            "sim_mode": sim_mode,
            "avg_mode": avg_mode,
            "seconds": round(time.time() - t0, 2),
            "shards": shard_metas,
        }
    else:
        out_p = os.path.join(workdir, "fiora_out.json") if workdir else None
        if workdir:
            os.makedirs(workdir, exist_ok=True)
        res_all, wmeta = run_fiora_posneg_worker(
            ckpt_paths=ckpts,
            items=items,
            out_json=out_p,
            device=dev_str if dev_type == "cuda" else "cpu",
            budget_s=budget_s,
            bs_max=bs_max,
            chunk_mols=chunk_mols,
            avg_mode=avg_mode,
            quiet=True,
        )
        out_hyb = res_all["hybrid"]
        meta = dict(wmeta)
        meta["n_shards"] = 1
        meta["n_mols"] = len(items)
        meta["mols_scored"] = sum(1 for d in out_hyb.values() if any(v is not None for v in d.values()))
        meta["sim_mode"] = sim_mode
        meta["seconds"] = round(time.time() - t0, 2)

    out_scores = res_all.get(sim_mode, res_all["hybrid"])
    return {
        "scores": out_scores,
        "hybrid": res_all["hybrid"],
        "entropy": res_all["entropy"],
        "cosine": res_all["cosine"],
        "meta": meta,
    }


# ==============================================================================
# UPGRADE A: All-Polarity GLACIER-PosNeg Multi-Fold Inference (All 10 Adducts)
# ==============================================================================
def _fast_random_walk_pe(mol: Any, node_features: Any, k: int = 14) -> torch.Tensor:
    """Bit-identical (2.98e-8 fp32) 35x faster NumPy random_walk_pe matching train_glacier_posneg.py."""
    from rdkit import Chem
    adj = Chem.rdmolops.GetAdjacencyMatrix(mol, useBO=True).astype(np.float32)
    row_sum = adj.sum(axis=1, keepdims=True) + np.float32(1e-30)
    P = adj / row_sum
    n = P.shape[0]
    pe = np.empty((n, k), dtype=np.float32)
    out = P
    pe[:, 0] = np.diag(out)
    for step in range(1, k):
        out = out @ P
        pe[:, step] = np.diag(out)
    return torch.from_numpy(pe)


def _setup_glacier_env(gl_pkg: str) -> Any:
    """Import ahmedberatozer/casmi26-glacier cleanly with native PyTorch + RDKit 2026.03.3."""
    warnings.filterwarnings("ignore", category=SyntaxWarning)
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    warnings.filterwarnings("ignore", category=UserWarning)

    for p in reversed([
        os.path.join(gl_pkg, "shim"),
        os.path.join(gl_pkg, "src"),
        gl_pkg,
    ]):
        while p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)

    # Append Kaggle's pre-built ice_site (which provides offline einops wheel) at the END of sys.path
    # so native RDKit 2026.03 stays first while einops is always importable without internet.
    for site_cand in (
        os.environ.get("ACE_ICE_SITE", ""),
        "/kaggle/working/ice_site",
    ):
        if site_cand and os.path.isdir(site_cand) and site_cand not in sys.path:
            sys.path.append(site_cand)

    import gl_runner

    if "pytorch_lightning" not in sys.modules:
        pl_stub = types.ModuleType("pytorch_lightning")
        pl_stub.__path__ = []

        class _LM(nn.Module):
            def save_hyperparameters(self, *a: Any, **k: Any) -> None:
                pass

            def freeze(self) -> None:
                for p in self.parameters():
                    p.requires_grad = False
                self.eval()

        pl_stub.LightningModule = _LM
        sys.modules["pytorch_lightning"] = pl_stub
        sys.meta_path.insert(0, gl_runner._StubFinder(["pytorch_lightning"]))

    for name in (
        "ms_pred.common.plot_utils",
        "ms_pred.nn_utils.tune_utils",
        "ms_pred.nn_utils.base_hyperopt",
    ):
        if name not in sys.modules:
            sys.modules[name] = types.ModuleType(name)
    for fn in ("plot_mol_as_vector", "plot_compare_ms", "plot_ms"):
        setattr(sys.modules["ms_pred.common.plot_utils"], fn, lambda *a, **k: None)

    missing = []
    for m in ("pygmtools", "h5py", "multiprocess", "platformdirs", "torchmetrics"):
        try:
            importlib.import_module(m)
        except BaseException:
            for k in [k for k in list(sys.modules) if k.split(".")[0] == m]:
                del sys.modules[k]
            missing.append(m)
    if missing:
        sys.meta_path.insert(0, gl_runner._StubFinder(missing))

    import ms_pred.common.chem_utils as cu
    cache_root = os.path.join(tempfile.gettempdir(), "ace_posneg_ms_pred_cache")
    cu.user_cache_dir = lambda name, *x, **k: os.path.join(cache_root, name)
    return gl_runner


def build_glacier_posneg_items(
    test_df: Any,
    cands_by_mid: Mapping[str, Sequence[str]],
    apply_timstof_pos_efix: bool = True,
) -> list[dict[str, Any]]:
    """Build all-polarity GLACIER-PosNeg input items covering ALL 10 CASMI26 adducts."""
    by_mid: dict[str, list[Any]] = collections.defaultdict(list)
    for r in test_df.itertuples(index=False):
        by_mid[str(r.molecule_id)].append(r)

    def _flist(x: Any) -> list[float] | None:
        if x is None:
            return None
        try:
            return [float(v) for v in x]
        except TypeError:
            return None

    def _str(x: Any) -> str | None:
        if x is None or (isinstance(x, float) and math.isnan(x)):
            return None
        return str(x)

    items: list[dict[str, Any]] = []
    for mid, cands in cands_by_mid.items():
        m = str(mid)
        if not cands:
            continue
        spectra: list[dict[str, Any]] = []
        for r in by_mid.get(m, []):
            try:
                ad_raw = (_str(getattr(r, "adduct", None)) or "").strip()
                ad = GLACIER_ADDUCT_MAP.get(ad_raw)
                if ad is None:
                    continue
                prec = float(r.precursor_mz)
                if not math.isfinite(prec) or prec <= 50.0:
                    continue
                mz = _flist(r.ms2_mzs) or []
                it = _flist(r.ms2_normalized_intensities) or []
                if len(mz) < 2 or len(mz) != len(it):
                    continue
                instr_raw = _str(getattr(r, "instrument_type", None)) or ""
                is_neg = ad in GLACIER_NEG_ADDUCTS
                if apply_timstof_pos_efix and (not is_neg) and ("timstof" in instr_raw.lower()):
                    prec = prec - ELECTRON_MASS
                    mz = [v - ELECTRON_MASS if v > 0.0 else v for v in mz]
                spectra.append({
                    "mz": mz,
                    "it": it,
                    "prec": prec,
                    "adduct": ad,
                    "mode": "negative" if is_neg else "positive",
                    "instrument": instr_raw,
                    "ce_ev": _flist(getattr(r, "collision_energy_ev", None)),
                    "ce_orig": _str(getattr(r, "collision_energy_orig", None)),
                    "ce_units": _str(getattr(r, "collision_energy_orig_units", None)),
                })
            except Exception:
                continue
        if spectra:
            items.append({"mid": m, "spectra": spectra, "cands": [str(c) for c in cands]})
    return items


class _FastGLFeaturizer:
    """Fast Graphormer featurizer with 35x faster NumPy random_walk_pe & LRU cache."""

    def __init__(self, pe_embed_k: int, embed_elem_group: bool, multi_hop_max_dist: int, cache_cap: int = 8192) -> None:
        from ms_pred.glacier import dataset as gl_ds
        import ms_pred.common as common

        self.common = common
        self.tp = gl_ds.TreeProcessor(
            pe_embed_k=pe_embed_k,
            root_encode="graphormer",
            embed_elem_group=embed_elem_group,
            multi_hop_max_dist=multi_hop_max_dist,
        )
        if pe_embed_k > 0:
            self.tp.get_pe_for_tensor = lambda mol, nf, _k=pe_embed_k: _fast_random_walk_pe(mol, nf, k=_k)
        self.cache: OrderedDict[tuple[str, str], dict[str, Any]] = OrderedDict()
        self.cap = cache_cap

    def item(self, smi_c: str, adduct: str, ce: float, instr: str) -> dict[str, Any]:
        common = self.common
        key = (smi_c, adduct)
        feat = self.cache.get(key)
        if feat is None:
            tree = {"root_canonical_smiles": smi_c, "adduct": adduct, "collision_energy": ce}
            feat = self.tp.featurize_tree(tree, include_inten_targs=False, include_frag_targs=False)
            self.cache[key] = feat
            if len(self.cache) > self.cap:
                self.cache.popitem(last=False)
        else:
            self.cache.move_to_end(key)
        feat_copy = dict(feat)
        feat_copy["collision_energy"] = float(ce)
        it = {
            "name": "",
            "adduct": common.ion2onehot_pos[adduct],
            "precursor": 0.0,
            "instrument": common.instrument2onehot_pos.get(
                instr, common.instrument2onehot_pos.get("Orbitrap", 0)
            ),
        }
        it.update(feat_copy)
        return it


@torch.no_grad()
def run_glacier_posneg_worker(
    gl_pkg: str,
    ckpt_paths: Sequence[str],
    items: Sequence[dict[str, Any]],
    out_json: str,
    device: str = "cuda",
    budget_s: float = 1200.0,
    bs_max: int = 32,
    chunk_jobs: int = 500,
    quiet: bool = False,
) -> dict[str, Any]:
    """Single-process GLACIER-PosNeg multi-fold inference worker (shares featurization across all folds)."""
    t_start = time.time()
    deadline = t_start + budget_s if budget_s > 0 else float("inf")

    result: dict[str, dict[str, float | None]] = {
        str(m["mid"]): {c: None for c in m.get("cands") or []}
        for m in items
    }
    meta: dict[str, Any] = {
        "model": "glacier_posneg",
        "status": "init",
        "n_folds": len(ckpt_paths),
        "ckpts": [os.path.basename(p) for p in ckpt_paths],
        "n_mols": len(result),
        "n_mols_scored": 0,
        "n_cands": sum(len(v) for v in result.values()),
        "n_scored": 0,
        "n_jobs_pred": 0,
        "n_jobs_fail": 0,
        "errors": [],
    }

    def _write_out() -> None:
        tmp = f"{out_json}.tmp{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(result, f, allow_nan=False)
        os.replace(tmp, out_json)
        tmp_m = f"{out_json}.meta.tmp{os.getpid()}"
        with open(tmp_m, "w", encoding="utf-8") as f:
            json.dump(meta, f, allow_nan=False)
        os.replace(tmp_m, out_json + ".meta.json")

    _write_out()

    if not ckpt_paths or not items:
        meta.update(status="empty", seconds=round(time.time() - t_start, 2))
        _write_out()
        return meta

    try:
        gl_runner = _setup_glacier_env(gl_pkg)
        from ms_pred.glacier import dataset as gl_ds
        from ms_pred.glacier import joint_model as gl_jm
        collate = gl_ds.IntenDataset.collate_fn

        dev = torch.device(device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu")
        if dev.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        meta["device"] = str(dev)

        # Load all fold checkpoints (each ~58 MB -> 5 folds = ~0.3 GB VRAM!)
        models: list[nn.Module] = []
        base_hp: dict[str, Any] | None = None
        for ck_p in ckpt_paths:
            try:
                raw = torch.load(ck_p, map_location="cpu", weights_only=True)
            except Exception:
                raw = torch.load(ck_p, map_location="cpu", weights_only=False)
            hp = {k: v for k, v in dict(raw["hyper_parameters"]).items() if not str(k).startswith("_")}
            gl_runner._align_onehot_tables(raw["state_dict"])
            m = gl_jm.JointModel(**hp)
            m.load_state_dict(raw["state_dict"], strict=True)
            m = m.to(dev).eval()
            m.freeze()
            m._predict_prepared = True
            models.append(m)
            if base_hp is None:
                base_hp = hp

        assert base_hp is not None and models
        fz = _FastGLFeaturizer(
            pe_embed_k=int(base_hp["pe_embed_k"]),
            embed_elem_group=bool(base_hp["embed_elem_group"]),
            multi_hop_max_dist=int(base_hp["multi_hop_max_dist"]),
            cache_cap=8192,
        )
        meta["t_load"] = round(time.time() - t_start, 2)

        # Prepare per-molecule all-polarity plans (ALL 10 adducts!)
        plans: dict[str, list[tuple[np.ndarray, np.ndarray, str, str, float]]] = {}
        for mol in items:
            mid = str(mol["mid"])
            pl_list = []
            for sp in mol.get("spectra") or []:
                ad = GLACIER_ADDUCT_MAP.get(str(sp.get("adduct") or "").strip())
                if ad is None:
                    continue
                try:
                    qm, qp = gl_runner.prep_spectrum(sp)
                    if len(qm) == 0:
                        continue
                    ce = gl_runner.ce_bucket(gl_runner.spectrum_ce(sp))
                    instr = gl_runner.instr_token(sp)
                    pl_list.append((qm, qp, ad, instr, float(ce)))
                except Exception:
                    continue
            plans[mid] = pl_list

        # Canonicalize unique candidate SMILES once via gl_runner.smiles_ok
        okc: dict[str, bool] = {}
        canon_map: dict[str, tuple[str, int]] = {}
        for mol in items:
            for c in mol.get("cands") or []:
                if c not in okc:
                    ok, _ = gl_runner.smiles_ok(c)
                    okc[c] = ok
                    if ok:
                        cc = gl_runner._CANON[c]
                        canon_map[c] = (cc[0], cc[1])

        # Prediction cache: (csmi, ad, instr, ce) -> list[tuple[np.ndarray, np.ndarray] | None] (len == n_folds)
        pcache: dict[tuple[str, str, str, float], list[tuple[np.ndarray, np.ndarray] | None]] = {}
        n_folds = len(models)

        def _predict_keys(keys_need: list[tuple[str, str, str, float]]) -> bool:
            keys_sorted = sorted(
                keys_need,
                key=lambda k: (heavy_by_csmi.get(k[0], 40), k[0], k[1], k[2], k[3]),
            )
            i = 0
            n_k = len(keys_sorted)
            while i < n_k:
                if time.time() > deadline:
                    return False
                probe_ha = max(heavy_by_csmi.get(k[0], 40) for k in keys_sorted[i : i + bs_max])
                bs = gl_runner.batch_size_for(probe_ha, bs_max=bs_max, budget=44 * 44 * bs_max)
                sub = keys_sorted[i : i + bs]
                i += len(sub)

                feat_items, valid_pos = [], []
                for pos, (csmi, ad, instr, ce) in enumerate(sub):
                    try:
                        feat_items.append(fz.item(csmi, ad, float(ce), instr))
                        valid_pos.append(pos)
                    except Exception:
                        pcache[(csmi, ad, instr, ce)] = [None] * n_folds
                        meta["n_jobs_fail"] += 1

                if not feat_items:
                    continue

                def _run_batch(f_items: list[dict[str, Any]], f_keys: list[tuple[str, str, str, float]]) -> None:
                    b = gl_runner._batch_to_device(collate(f_items), dev)
                    per_key: list[list[tuple[np.ndarray, np.ndarray] | None]] = [
                        [None] * n_folds for _ in range(len(f_keys))
                    ]
                    for fi, mdl in enumerate(models):
                        raw = mdl.predict_inten_frag_batch(b)["spec"]
                        for bi, s in enumerate(raw):
                            mz_p, it_p = gl_runner.post(s.float().cpu().numpy())
                            if len(mz_p) > 0:
                                per_key[bi][fi] = (mz_p.astype(np.float64), it_p.astype(np.float64))
                    for bi, k in enumerate(f_keys):
                        pcache[k] = per_key[bi]
                        meta["n_jobs_pred"] += 1

                sub_keys = [sub[pos] for pos in valid_pos]
                try:
                    _run_batch(feat_items, sub_keys)
                except RuntimeError as err:
                    if "out of memory" in str(err).lower() and dev.type == "cuda":
                        torch.cuda.empty_cache()
                        for f_it, f_k in zip(feat_items, sub_keys):
                            try:
                                _run_batch([f_it], [f_k])
                            except Exception:
                                if dev.type == "cuda":
                                    torch.cuda.empty_cache()
                                pcache[f_k] = [None] * n_folds
                                meta["n_jobs_fail"] += 1
                    else:
                        for f_k in sub_keys:
                            pcache[f_k] = [None] * n_folds
                            meta["n_jobs_fail"] += 1
            return True

        heavy_by_csmi: dict[str, int] = {csmi: nh for csmi, nh in canon_map.values()}

        def _score_mol(mid: str, cands: list[str]) -> dict[str, float | None]:
            pl_list = plans[mid]
            res_m: dict[str, float | None] = {}
            sum_cache: dict[tuple[str, str, str, int], tuple[np.ndarray, np.ndarray] | None] = {}
            prep_pred_cache: dict[tuple[str, str, str, float, int], tuple[np.ndarray, np.ndarray] | None] = {}

            for c in cands:
                if c not in canon_map:
                    res_m[c] = None
                    continue
                csmi = canon_map[c][0]
                sims_spec: list[float] = []
                for qm, qp, ad, instr, ceb in pl_list:
                    fold_sims: list[float] = []
                    for fi in range(n_folds):
                        if math.isfinite(ceb):
                            pk = (csmi, ad, instr, ceb, fi)
                            if pk not in prep_pred_cache:
                                entry = pcache.get((csmi, ad, instr, ceb))
                                pr = entry[fi] if entry is not None else None
                                prep_pred_cache[pk] = (
                                    gl_runner.prep_query(
                                        pr[0], pr[1], gl_runner.FLOOR, gl_runner.TOPK, gl_runner.POWER, gl_runner.ENTW
                                    )
                                    if pr is not None
                                    else None
                                )
                            pp_pair = prep_pred_cache[pk]
                        else:
                            sk = (csmi, ad, instr, fi)
                            if sk not in sum_cache:
                                parts = []
                                for ce_v in GLACIER_SUM_CE:
                                    entry = pcache.get((csmi, ad, instr, ce_v))
                                    if entry is not None and entry[fi] is not None:
                                        parts.append(entry[fi])
                                if len(parts) == len(GLACIER_SUM_CE):
                                    mm, ii = gl_runner.merge(parts)
                                    sum_cache[sk] = gl_runner.prep_query(
                                        mm, ii, gl_runner.FLOOR, gl_runner.TOPK, gl_runner.POWER, gl_runner.ENTW
                                    )
                                else:
                                    sum_cache[sk] = None
                            pp_pair = sum_cache[sk]
                        if pp_pair is None or len(pp_pair[0]) == 0:
                            continue
                        sv = float(gl_runner.entropy_sim(qm, qp, pp_pair[0], pp_pair[1], gl_runner.TOL, gl_runner.PPM))
                        if math.isfinite(sv):
                            fold_sims.append(sv)
                    if fold_sims:
                        sims_spec.append(float(np.mean(fold_sims)))
                res_m[c] = float(np.mean(sims_spec)) if sims_spec else None
            return res_m

        chunk: list[tuple[str, list[str]]] = []
        chunk_keys: set[tuple[str, str, str, float]] = set()

        def _flush() -> bool:
            nonlocal chunk, chunk_keys
            if not chunk:
                return True
            need = [k for k in chunk_keys if k not in pcache]
            ok_fin = _predict_keys(need)
            any_scored = False
            for mid_c, cands_c in chunk:
                sc = _score_mol(mid_c, cands_c)
                n_sc = sum(v is not None for v in sc.values())
                if n_sc > 0:
                    result[mid_c].update(sc)
                    meta["n_mols_scored"] += 1
                    meta["n_scored"] += n_sc
                    any_scored = True
            if ok_fin or any_scored:
                _write_out()
                if not quiet:
                    print(
                        f"[glacier_posneg] scored {meta['n_mols_scored']}/{meta['n_mols']} mols "
                        f"({meta['n_jobs_pred']} unique jobs, {time.time() - t_start:.1f}s)"
                        f"{'' if ok_fin else ' [partial budget flush]'}",
                        flush=True,
                    )
            chunk, chunk_keys = [], set()
            return ok_fin

        stopped = False
        for mol in items:
            mid = str(mol["mid"])
            pl_list = plans.get(mid)
            if not pl_list:
                continue
            cands = [c for c in dict.fromkeys(mol.get("cands") or []) if okc.get(c, False)]
            if not cands:
                continue
            chunk.append((mid, cands))
            for _, _, ad, instr, ceb in pl_list:
                for c in cands:
                    csmi = canon_map[c][0]
                    if math.isfinite(ceb):
                        chunk_keys.add((csmi, ad, instr, ceb))
                    else:
                        for ce_v in GLACIER_SUM_CE:
                            chunk_keys.add((csmi, ad, instr, ce_v))
            if len(chunk_keys) >= chunk_jobs:
                if not _flush():
                    stopped = True
                    break
        if not stopped and not _flush():
            stopped = True

        dt = time.time() - t_start
        meta.update(
            status="budget" if stopped else "ok",
            seconds=round(dt, 2),
            jobs_per_s=round(meta["n_jobs_pred"] / max(dt, 1e-6), 2),
        )
        _write_out()
        return meta
    except BaseException as exc:
        meta["status"] = "error"
        meta["errors"].append(repr(exc)[:500])
        meta["seconds"] = round(time.time() - t_start, 2)
        _write_out()
        return meta


def run_glacier_posneg(
    test_df: Any,
    cands_by_mid: Mapping[str, Sequence[str]],
    model_dir: str | Path = DEFAULT_MODEL_DIR,
    ckpt_paths: Sequence[str] | None = None,
    gl_pkg: str | None = None,
    workdir: str = "/tmp/ace_glpn_work",
    device: str = "cuda",
    budget_s: float = 1200.0,
    bs_max: int = 32,
    chunk_jobs: int = 500,
    apply_timstof_pos_efix: bool = True,
    use_multi_gpu: bool = True,
    python: str | None = None,
    grace_s: float = 180.0,
) -> tuple[dict[str, dict[str, float | None]], dict[str, Any]]:
    """Run all-polarity GLACIER-PosNeg in isolated subprocess(es) (auto-shards across 2xT4)."""
    t0 = time.time()
    ckpts = list(ckpt_paths) if ckpt_paths is not None else discover_glacier_checkpoints(model_dir)
    if not ckpts:
        return {}, {"status": "no_checkpoints", "n_folds": 0, "seconds": 0.0}

    pkg = discover_glacier_pkg(gl_pkg)
    items = build_glacier_posneg_items(test_df, cands_by_mid, apply_timstof_pos_efix=apply_timstof_pos_efix)
    if not items:
        return {}, {"status": "no_items", "n_folds": len(ckpts), "seconds": round(time.time() - t0, 2)}

    os.makedirs(workdir, exist_ok=True)
    n_gpus = torch.cuda.device_count() if (device.startswith("cuda") and torch.cuda.is_available()) else 0
    n_shards = min(2, n_gpus) if (use_multi_gpu and n_gpus >= 2 and len(items) >= 4) else 1

    # Load-balance shards by estimated job count (n_spectra * n_cands) descending round-robin
    items_sorted = sorted(items, key=lambda it: -(len(it["spectra"]) * len(it["cands"])))
    shards: list[list[dict[str, Any]]] = [[] for _ in range(n_shards)]
    for idx, it in enumerate(items_sorted):
        shards[idx % n_shards].append(it)

    script_path = os.path.abspath(__file__)
    py_exe = python or sys.executable
    procs: list[tuple[int, subprocess.Popen[str], str]] = []

    for si, sh_items in enumerate(shards):
        fin = os.path.join(workdir, f"glpn_in_s{si}.json")
        fout = os.path.join(workdir, f"glpn_out_s{si}.json")
        for f in (fout, fout + ".meta.json"):
            if os.path.exists(f):
                os.remove(f)
        with open(fin, "w", encoding="utf-8") as f:
            json.dump(sh_items, f)

        cmd = [
            py_exe, script_path,
            "--mode", "glacier",
            "--gl-pkg", pkg,
            "--inp", fin,
            "--out", fout,
            "--device", "cuda:0" if n_gpus >= 1 else "cpu",
            "--budget", str(float(budget_s)),
            "--bs", str(int(bs_max)),
            "--chunk-jobs", str(int(chunk_jobs)),
            "--ckpts", *ckpts,
        ]
        env = os.environ.copy()
        ice_site_cand = os.path.join(os.path.dirname(os.path.abspath(workdir)), "ice_site")
        if os.path.isdir(ice_site_cand):
            env["ACE_ICE_SITE"] = ice_site_cand
        if n_shards > 1:
            env["CUDA_VISIBLE_DEVICES"] = str(si)
        procs.append((si, subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env), fout))

    merged: dict[str, dict[str, float | None]] = {}
    shard_metas: list[dict[str, Any]] = []
    timeout_total = (budget_s + grace_s) if budget_s > 0 else None

    for si, proc, fout in procs:
        try:
            rem = max(5.0, (t0 + timeout_total) - time.time()) if timeout_total is not None else None
            stdout, _ = proc.communicate(timeout=rem)
        except subprocess.TimeoutExpired:
            proc.kill()
            stdout, _ = proc.communicate()
        if os.path.isfile(fout):
            try:
                merged.update(json.load(open(fout, encoding="utf-8")))
            except Exception:
                pass
        if os.path.isfile(fout + ".meta.json"):
            try:
                shard_metas.append(json.load(open(fout + ".meta.json", encoding="utf-8")))
            except Exception:
                pass

    n_mols_scored = sum(1 for v in merged.values() if isinstance(v, dict) and any(x is not None for x in v.values()))
    n_cands_scored = sum(sum(1 for x in v.values() if x is not None) for v in merged.values() if isinstance(v, dict))
    meta_out = {
        "status": "ok" if n_mols_scored > 0 else "empty",
        "n_folds": len(ckpts),
        "ckpts": [os.path.basename(p) for p in ckpts],
        "n_shards": n_shards,
        "n_mols_in": len(items),
        "n_mols_scored": n_mols_scored,
        "n_cands_scored": n_cands_scored,
        "seconds": round(time.time() - t0, 2),
        "shards": shard_metas,
    }
    return merged, meta_out


# ==============================================================================
# UPGRADE D: All-Polarity ICEBERG 2.1-PosNeg Multi-Fold Inference (All 10 Adducts)
# ==============================================================================
try:
    from numba import njit as _ace_njit
except Exception:  # pragma: no cover
    def _ace_njit(*a: Any, **k: Any) -> Any:
        if a and callable(a[0]):
            return a[0]
        return lambda f: f


@_ace_njit(cache=False, fastmath=True)
def _matched_cosine_sim(
    qmz: np.ndarray,
    qp: np.ndarray,
    cmz: np.ndarray,
    cp: np.ndarray,
    tol: float,
    ppm_tol: float,
) -> float:
    """Exact peak-matched cosine similarity at the same 0.01 Da / 20 ppm tolerance as entropy_sim."""
    n = len(qmz)
    m = len(cmz)
    if n == 0 or m == 0:
        return 0.0
    nq2 = 0.0
    for x in range(n):
        nq2 += qp[x] * qp[x]
    nc2 = 0.0
    for x in range(m):
        nc2 += cp[x] * cp[x]
    if nq2 <= 0.0 or nc2 <= 0.0:
        return 0.0
    dot = 0.0
    i = 0
    j = 0
    while i < n and j < m:
        t = tol
        pt = qmz[i] * ppm_tol * 1e-6
        if pt > t:
            t = pt
        d = qmz[i] - cmz[j]
        if d < -t:
            i += 1
        elif d > t:
            j += 1
        else:
            dot += qp[i] * cp[j]
            i += 1
            j += 1
    c = dot / math.sqrt(nq2 * nc2)
    if c < 1e-9:
        return 0.0
    if c > 1.0:
        return 1.0
    return c


def _install_fast_ice_dgl_ops() -> None:
    """Zero-sync DGL ops matching train_iceberg_posneg.py (bit-exact FP32 math)."""
    import dgl
    from dgl.backend import pytorch as dgl_F
    import ms_pred.nn_utils as _nnu
    import ms_pred.nn_utils.nn_utils as _nnu_mod
    import ms_pred.nn_utils.dgl_graph_ops as _dgl_ops

    def fast_slice_batched_graph(bg: Any, batch_idx: torch.Tensor) -> tuple[Any, torch.Tensor, torch.Tensor]:
        device = batch_idx.device
        nn_t = bg.batch_num_nodes()
        ne_t = bg.batch_num_edges()
        old_node_off = torch.cumsum(nn_t, 0) - nn_t
        old_edge_off = torch.cumsum(ne_t, 0) - ne_t
        sizes = nn_t[batch_idx]
        offsets = torch.cumsum(sizes, 0) - sizes
        sizes_e = ne_t[batch_idx]
        offsets_e = torch.cumsum(sizes_e, 0) - sizes_e
        tot_n = int(sizes.sum().item())
        tot_e = int(sizes_e.sum().item())
        old_node_idx = (
            torch.arange(tot_n, device=device)
            - torch.repeat_interleave(offsets, sizes)
            + torch.repeat_interleave(old_node_off[batch_idx], sizes)
        )
        new_h = bg.ndata["h"][old_node_idx]
        new_n_id = bg.ndata["n_id"][old_node_idx]
        src, dst = bg.edges()
        edge_pos = (
            torch.arange(tot_e, device=device)
            - torch.repeat_interleave(offsets_e, sizes_e)
            + torch.repeat_interleave(old_edge_off[batch_idx], sizes_e)
        )
        edge_j = torch.repeat_interleave(torch.arange(batch_idx.numel(), device=device), sizes_e)
        old_frag = batch_idx[edge_j]
        new_src = (src[edge_pos] - old_node_off[old_frag]) + offsets[edge_j]
        new_dst = (dst[edge_pos] - old_node_off[old_frag]) + offsets[edge_j]
        new_bg = dgl.graph((new_src, new_dst), num_nodes=tot_n)
        new_bg.ndata["h"] = new_h
        new_bg.ndata["n_id"] = new_n_id
        new_bg.edata["e"] = bg.edata["e"][edge_pos]
        new_bg.edata["e_ind"] = bg.edata["e_ind"][edge_pos]
        new_bg.set_batch_num_nodes(sizes)
        new_bg.set_batch_num_edges(sizes_e)
        return new_bg, sizes, offsets

    def fast_batched_mask_subgraph(batched_graphs: Any, mask: torch.Tensor, nnodes_new: torch.Tensor) -> Any:
        ngraphs = batched_graphs.batch_size
        device = batched_graphs.device
        new_graphs = dgl.node_subgraph(batched_graphs, mask)
        newgraph_ids = torch.arange(ngraphs, device=device).repeat_interleave(nnodes_new)
        u, v = new_graphs.edges()
        f_u = newgraph_ids[u]
        f_v = newgraph_ids[v]
        edge_frag_ids = f_u[f_u == f_v]
        num_edges_per_frag = torch.bincount(edge_frag_ids, minlength=ngraphs)
        new_graphs.set_batch_num_nodes(nnodes_new)
        new_graphs.set_batch_num_edges(num_edges_per_frag)
        return new_graphs

    def fast_connected_components(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
        device = edge_index.device
        src, dst = edge_index
        labels = torch.arange(1, num_nodes + 1, device=device)
        while True:
            prev = labels
            for _ in range(3):
                new_labels = labels.clone()
                new_labels.scatter_reduce_(0, dst, labels[src], reduce="amin", include_self=True)
                new_labels.scatter_reduce_(0, src, labels[dst], reduce="amin", include_self=True)
                labels = new_labels
            if torch.equal(labels, prev):
                break
        deg = torch.zeros(num_nodes, device=device, dtype=torch.long)
        deg.scatter_add_(0, src, torch.ones_like(src))
        deg.scatter_add_(0, dst, torch.ones_like(dst))
        iso = deg == 0
        non_iso_labels = labels[~iso]
        _, inv = torch.unique(non_iso_labels, return_inverse=True)
        out = torch.zeros(num_nodes, device=device, dtype=torch.long)
        out[~iso] = inv + 1
        return out

    def fast_self_attention(self: Any, x: torch.Tensor, mem: torch.Tensor, lengths_x: Any, lengths_mem: Any) -> torch.Tensor:
        device = x.device
        if not isinstance(lengths_x, torch.Tensor):
            lengths_x = torch.as_tensor(lengths_x, dtype=torch.long, device=device)
        elif lengths_x.device != device or lengths_x.dtype != torch.long:
            lengths_x = lengths_x.to(device=device, dtype=torch.long)
        if lengths_mem is lengths_x:
            lengths_mem = lengths_x
        elif not isinstance(lengths_mem, torch.Tensor):
            lengths_mem = torch.as_tensor(lengths_mem, dtype=torch.long, device=device)
        elif lengths_mem.device != device or lengths_mem.dtype != torch.long:
            lengths_mem = lengths_mem.to(device=device, dtype=torch.long)

        batch_size = int(lengths_x.numel())
        max_len_x = int(lengths_x.max().item())
        max_len_mem = max_len_x if (lengths_mem is lengths_x) else int(lengths_mem.max().item())

        queries = self.proj_q(x).view(-1, self.num_heads, self.d_head)
        keys = self.proj_k(mem).view(-1, self.num_heads, self.d_head)
        values = self.proj_v(mem).view(-1, self.num_heads, self.d_head)

        queries = dgl_F.pad_packed_tensor(queries, lengths_x, 0)
        keys = dgl_F.pad_packed_tensor(keys, lengths_mem, 0)
        values = dgl_F.pad_packed_tensor(values, lengths_mem, 0)

        e = torch.einsum("bxhd,byhd->bhxy", queries, keys) * (self.d_head ** -0.5)
        mask = _nnu_mod._gen_mask(lengths_x, lengths_mem, max_len_x, max_len_mem)
        e = e.masked_fill(mask == 0, -float("inf"))
        alpha = torch.softmax(e, dim=-1)
        alpha = alpha.masked_fill(mask == 0, 0.0)
        out = torch.einsum("bhxy,byhd->bxhd", alpha, values)
        out = self.proj_o(
            out.contiguous().view(batch_size, max_len_x, self.num_heads * self.d_head)
        )
        return dgl_F.pack_padded_tensor(out, lengths_x)

    _dgl_ops.slice_batched_graph = fast_slice_batched_graph
    _nnu.slice_batched_graph = fast_slice_batched_graph
    _dgl_ops.batched_mask_subgraph = fast_batched_mask_subgraph
    _nnu.batched_mask_subgraph = fast_batched_mask_subgraph
    _dgl_ops.connected_components = fast_connected_components
    _nnu_mod.MultiHeadAttention.self_attention = fast_self_attention


def _install_fast_ice_random_walk_pe() -> None:
    """Exact batched 3D block-diagonal random_walk_pe matching train_iceberg_posneg.py."""
    import torch_scatter
    import ms_pred.nn_utils as _nnu
    import ms_pred.nn_utils.nn_utils as _nnu_mod

    def fast_random_walk_pe(g: Any, k: int, eweight_name: str | None = None) -> torch.Tensor:
        device = g.device
        N = g.num_nodes()
        M = g.num_edges()
        if N == 0:
            return torch.zeros((0, k), device=device, dtype=torch.float32)

        bnn = g.batch_num_nodes()
        B = int(bnn.numel())
        max_n = int(bnn.max().item())
        row, col = g.edges()

        if eweight_name is None:
            value = torch.ones(M, device=device, dtype=torch.float32)
        else:
            value = g.edata[eweight_name].squeeze().to(device=device, dtype=torch.float32)

        value_norm = torch_scatter.scatter(value, row, dim_size=N, reduce="sum")[row] + 1e-30
        value = value / value_norm

        gid = torch.repeat_interleave(torch.arange(B, device=device), bnn)
        offsets = torch.cumsum(bnn, dim=0) - bnn
        local_id = torch.arange(N, device=device) - offsets[gid]

        adj = torch.zeros((B, max_n, max_n), device=device, dtype=torch.float32)
        if M > 0:
            adj[gid[row], local_id[row], local_id[col]] = value

        diag_idx = torch.arange(max_n, device=device)
        pe_3d = torch.empty((B, max_n, k), device=device, dtype=torch.float32)
        out = adj
        pe_3d[:, :, 0] = out[:, diag_idx, diag_idx]
        for step in range(1, k):
            out = torch.bmm(out, adj)
            pe_3d[:, :, step] = out[:, diag_idx, diag_idx]

        return pe_3d[gid, local_id]

    _nnu.random_walk_pe = fast_random_walk_pe
    _nnu_mod.random_walk_pe = fast_random_walk_pe


def _setup_iceberg_env(ice_pkg: str) -> Any:
    """Import ahmedberatozer/casmi26-iceberg cleanly with native PyTorch + RDKit 2026.03.3."""
    warnings.filterwarnings("ignore", category=SyntaxWarning)
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    warnings.filterwarnings("ignore", category=UserWarning)

    for p in reversed([
        os.path.join(ice_pkg, "shim"),
        os.path.join(ice_pkg, "src"),
        ice_pkg,
    ]):
        while p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)

    # Append Kaggle's pre-built ice_site at the END of sys.path so native RDKit 2026.03 stays
    # first (matching train_iceberg_posneg.py) while offline einops is always importable.
    for site_cand in (
        os.environ.get("ACE_ICE_SITE", ""),
        "/kaggle/working/ice_site",
    ):
        if site_cand and os.path.isdir(site_cand) and site_cand not in sys.path:
            sys.path.append(site_cand)

    import ice_runner

    if "pytorch_lightning" not in sys.modules:
        pl_stub = types.ModuleType("pytorch_lightning")
        pl_stub.__path__ = []

        class _LM(nn.Module):
            def save_hyperparameters(self, *a: Any, **k: Any) -> None:
                pass

            def freeze(self) -> None:
                for p in self.parameters():
                    p.requires_grad = False
                self.eval()

        pl_stub.LightningModule = _LM
        sys.modules["pytorch_lightning"] = pl_stub
        sys.meta_path.insert(0, ice_runner._StubFinder(["pytorch_lightning"]))

    for name in (
        "ms_pred.common.plot_utils",
        "ms_pred.nn_utils.tune_utils",
        "ms_pred.nn_utils.base_hyperopt",
    ):
        if name not in sys.modules:
            sys.modules[name] = types.ModuleType(name)
    for fn in ("plot_mol_as_vector", "plot_compare_ms", "plot_ms"):
        setattr(sys.modules["ms_pred.common.plot_utils"], fn, lambda *a, **k: None)

    missing = []
    for m in ("pygmtools", "h5py", "multiprocess", "platformdirs", "torchmetrics"):
        try:
            importlib.import_module(m)
        except BaseException:
            for k in [k for k in list(sys.modules) if k.split(".")[0] == m]:
                del sys.modules[k]
            missing.append(m)
    if missing:
        sys.meta_path.insert(0, ice_runner._StubFinder(missing))

    import ms_pred.common.chem_utils as cu
    cache_root = os.path.join(tempfile.gettempdir(), "ace_posneg_iceberg_ms_pred_cache")
    cu.user_cache_dir = lambda name, *x, **k: os.path.join(cache_root, name)

    ice_runner._speed_patches()
    _install_fast_ice_random_walk_pe()
    _install_fast_ice_dgl_ops()
    return ice_runner


class _FastIceRootFeaturizer:
    """Fast CPU root-graph featurizer with LRU cache matching train_iceberg_posneg.py."""

    def __init__(self, add_hs: bool, embed_elem_group: bool, pe_embed_k: int, cache_cap: int = 8192) -> None:
        import ms_pred.common as common
        import ms_pred.iceberg.dag_data as dag_data
        import ms_pred.magma.fragmentation as fragmentation

        self.common = common
        self.fragmentation = fragmentation
        self.tp = dag_data.TreeProcessor(
            root_encode="gnn",
            pe_embed_k=pe_embed_k,
            add_hs=add_hs,
            embed_elem_group=embed_elem_group,
        )
        self.cache: OrderedDict[str, tuple[Any, np.ndarray, int]] = OrderedDict()
        self.cap = cache_cap

    def featurize(self, smi_c: str) -> tuple[Any, np.ndarray, int]:
        hit = self.cache.get(smi_c)
        if hit is not None:
            self.cache.move_to_end(smi_c)
            return hit

        engine = self.fragmentation.FragmentEngine(smi_c, mol_str_canonicalized=True)
        root_frag = engine.get_root_frag()
        rg = self.tp.featurize_frag(frag=root_frag, engine=engine, add_random_walk=False)["graph"]
        rf = self.common.form_from_smi(smi_c)
        rf_vec = self.common.formula_to_dense(rf).astype(np.float32)
        natoms = int(engine.natoms)

        val = (rg, rf_vec, natoms)
        self.cache[smi_c] = val
        if len(self.cache) > self.cap:
            self.cache.popitem(last=False)
        return val


@torch.no_grad()
def _run_frozen_gen_from_roots(
    gen_model: nn.Module,
    root_graphs: list[Any],
    root_form_vec: torch.Tensor,
    natoms: torch.Tensor,
    adduct_ids: torch.Tensor,
    collision_engs: torch.Tensor,
    instrument_ids: torch.Tensor | None,
    device: torch.device,
    max_nodes: int = 100,
    threshold: float = 0.0,
) -> tuple[dict[str, torch.Tensor], Any]:
    """Exact pure-tensor port of FragGNN.predict_mol matching train_iceberg_posneg.py."""
    import dgl
    from ms_pred import nn_utils
    from ms_pred.magma.fragmentation import FRAGMENT_ENGINE_PARAMS

    batch_size = int(natoms.shape[0])
    max_depth = int(FRAGMENT_ENGINE_PARAMS["max_tree_depth"])

    root_form_vec = root_form_vec.to(device=device, dtype=torch.float32)
    natoms = natoms.to(device=device, dtype=torch.long)
    adducts = adduct_ids.to(device=device, dtype=torch.long)
    collision_engs = collision_engs.to(device=device, dtype=torch.float32)
    instruments = (
        instrument_ids.to(device=device, dtype=torch.long)
        if (gen_model.embed_instrument and instrument_ids is not None)
        else None
    )
    precursor_mzs = torch.zeros(batch_size, device=device, dtype=torch.float32)

    base_root = dgl.batch([g.clone() for g in root_graphs]).to(device)
    root_repr = base_root.clone()
    gen_model.tree_processor.add_pe_embed(root_repr)

    depth = 0
    mol_batch_ids = torch.arange(batch_size, device=device, dtype=torch.long)
    max_atoms = int(natoms.max().item())
    frags_bin = torch.arange(max_atoms, device=device)[None, :] < natoms[:, None]
    broken_nums = torch.zeros(batch_size, device=device, dtype=torch.float32)
    frag_form_vecs = root_form_vec
    accu_prob = torch.ones_like(broken_nums)

    all_pred_prob = torch.zeros((batch_size, max_nodes), device=device, dtype=torch.float32)
    all_pred_broken_bond = torch.zeros((batch_size, max_nodes), device=device, dtype=torch.float32)
    all_pred_frags = torch.zeros((batch_size, max_nodes, max_atoms), device=device, dtype=torch.bool)
    all_pred_frag_mass = torch.zeros((batch_size, max_nodes), device=device, dtype=torch.float32)
    all_pred_frag_form_vecs = torch.zeros(
        (batch_size, max_nodes, root_form_vec.shape[-1]), device=device, dtype=torch.float32
    )
    all_pred_prob[:, 0] = accu_prob
    all_pred_frags[:, 0, :] = frags_bin
    all_pred_frag_mass[:, 0] = nn_utils.form_vec_to_mass(root_form_vec)
    all_pred_frag_form_vecs[:, 0, :] = root_form_vec

    frag_batch = base_root.clone()
    all_pred_graph_spectrum_hash = torch.zeros(
        (batch_size, max_nodes, frag_batch.ndata["h"].shape[1]), device=device, dtype=torch.float32
    )
    all_pred_graph_spectrum_hash[:, 0, :] = nn_utils.msg_passing_frag_graph_hash(frag_batch)

    while depth < max_depth:
        gen_model.tree_processor.add_pe_embed(frag_batch)

        pred_leaving = gen_model.forward(
            graphs=frag_batch,
            root_repr=root_repr,
            ind_maps=mol_batch_ids,
            broken=broken_nums,
            collision_engs=collision_engs,
            precursor_mzs=precursor_mzs,
            adducts=adducts if gen_model.embed_adduct else None,
            instruments=instruments if gen_model.embed_instrument else None,
            root_forms=root_form_vec,
            frag_forms=frag_form_vecs,
        )

        cur_max_atoms = pred_leaving.shape[1]
        accu_prob = accu_prob.unsqueeze(-1) * pred_leaving
        graph_batch_sizes = torch.bincount(mol_batch_ids, minlength=batch_size)
        accu_prob = nn_utils.pad_packed_tensor(accu_prob, graph_batch_sizes, 0).view(batch_size, -1)

        temp_prev_prob = torch.cat((all_pred_prob, accu_prob), dim=1)
        prev_kept_indices = torch.argsort(temp_prev_prob, dim=1, descending=True)[:, : max_nodes * 2]

        select_mask = (prev_kept_indices >= max_nodes) & (
            temp_prev_prob[torch.arange(batch_size, device=device).unsqueeze(-1), prev_kept_indices]
            > threshold
        )
        select_batch_idx, pos_idx = select_mask.nonzero(as_tuple=True)
        sel_idx = prev_kept_indices[select_batch_idx, pos_idx] - max_nodes
        sel_prob = accu_prob[select_batch_idx, sel_idx]
        frag_batch_idx = (torch.cumsum(graph_batch_sizes, dim=0) - graph_batch_sizes).repeat_interleave(
            torch.bincount(select_batch_idx, minlength=batch_size)
        ) + sel_idx // cur_max_atoms
        broken_nums_per_frag = broken_nums[frag_batch_idx]

        if len(sel_idx) == 0:
            break

        new_frag_batch, broken_bond_orders, new_info = nn_utils.batch_remove_single_atoms(
            frag_batch,
            frag_batch_idx,
            sel_idx % cur_max_atoms,
            {
                "sel_prob": sel_prob,
                "mol_batch_id": select_batch_idx,
                "broken_bonds": broken_nums_per_frag,
            },
        )
        if new_frag_batch is None:
            break
        broken_bond_orders += new_info["broken_bonds"]

        count_per_mol_batch = torch.bincount(new_info["mol_batch_id"], minlength=batch_size)
        c_off = torch.cumsum(count_per_mol_batch, dim=0) - count_per_mol_batch
        frag_pos = torch.arange(int(count_per_mol_batch.sum().item()), device=device) - c_off.repeat_interleave(
            count_per_mol_batch
        )
        node_ids = new_frag_batch.ndata["n_id"]
        batch_num_nodes = new_frag_batch.batch_num_nodes()
        frag_ids = torch.repeat_interleave(
            torch.arange(len(batch_num_nodes), device=device), batch_num_nodes
        )
        mol_per_node = new_info["mol_batch_id"][frag_ids]
        pos_per_node = frag_pos[frag_ids]
        temp_new_frag_bin = torch.zeros(
            (batch_size, int(count_per_mol_batch.max().item()), max_atoms),
            device=device,
            dtype=torch.bool,
        )
        temp_new_frag_bin[mol_per_node, pos_per_node, node_ids] = True
        temp_new_frag_bin = torch.cat((all_pred_frags, temp_new_frag_bin), dim=1)

        new_accu_prob = nn_utils.pad_packed_tensor(new_info["sel_prob"], count_per_mol_batch, 0)
        temp_new_prob = torch.cat((all_pred_prob, new_accu_prob), dim=1)

        if gen_model.root_encode == "gnn":
            gen_model.tree_processor.rm_pe_embed(new_frag_batch)
        new_frag_hash = nn_utils.msg_passing_frag_graph_hash(new_frag_batch)
        temp_frag_hash = torch.cat(
            (
                all_pred_graph_spectrum_hash,
                nn_utils.pad_packed_tensor(new_frag_hash, count_per_mol_batch, 0),
            ),
            dim=1,
        )

        tmp_max_frag = max_nodes + int(count_per_mol_batch.max().item())
        frag_id_batch_idx = torch.arange(batch_size, device=device).unsqueeze(-1).expand(-1, tmp_max_frag)
        _, uniq_frag_inv_idx = nn_utils.np_like_unique(
            torch.cat((frag_id_batch_idx.unsqueeze(-1), temp_frag_hash), dim=-1).view(
                -1, temp_frag_hash.shape[-1] + 1
            ),
            dim=0,
        )
        uniq_frag_mask = torch.zeros_like(temp_new_prob, dtype=torch.bool)
        uniq_frag_mask[uniq_frag_inv_idx // tmp_max_frag, uniq_frag_inv_idx % tmp_max_frag] = True
        temp_new_prob[~uniq_frag_mask & (temp_new_prob > 0)] = -1

        new_kept_indices = torch.argsort(temp_new_prob, dim=1, descending=True)[:, :max_nodes]
        all_pred_prob = torch.gather(temp_new_prob, 1, new_kept_indices)

        temp_batch_idx = torch.arange(batch_size, device=device).unsqueeze(1).expand(-1, new_kept_indices.shape[1])
        all_pred_frags = temp_new_frag_bin[temp_batch_idx, new_kept_indices]

        new_bb = nn_utils.pad_packed_tensor(broken_bond_orders, count_per_mol_batch, 0)
        temp_new_bb = torch.cat((all_pred_broken_bond, new_bb), dim=1)
        all_pred_broken_bond = torch.gather(temp_new_bb, 1, new_kept_indices)

        temp_mask = (new_kept_indices >= max_nodes) & (all_pred_prob > threshold)
        temp_idx, pos_idx = temp_mask.nonzero(as_tuple=True)
        temp_offset = torch.cumsum(count_per_mol_batch, 0) - count_per_mol_batch
        new_kept_indices_flat = (
            new_kept_indices[temp_idx, pos_idx]
            - max_nodes
            + temp_offset.repeat_interleave(torch.bincount(temp_idx, minlength=batch_size))
        )

        if len(new_kept_indices_flat) == 0:
            break

        frag_batch, _, _ = nn_utils.slice_batched_graph(new_frag_batch, new_kept_indices_flat)
        mol_batch_ids = new_info["mol_batch_id"][new_kept_indices_flat]
        broken_nums = broken_bond_orders[new_kept_indices_flat]
        accu_prob = new_info["sel_prob"][new_kept_indices_flat]

        frag_form_vecs = nn_utils.frag_to_form_vec(frag_batch, gen_model.add_hs, gen_model.embed_elem_group)
        temp_rerank_mask = new_kept_indices < max_nodes
        temp_rerank_idx, _ = temp_rerank_mask.nonzero(as_tuple=True)
        all_pred_frag_mass[temp_rerank_mask] = all_pred_frag_mass[
            temp_rerank_idx, new_kept_indices[temp_rerank_mask]
        ]
        all_pred_frag_mass[temp_idx, pos_idx] = nn_utils.form_vec_to_mass(frag_form_vecs)
        all_pred_frag_form_vecs[temp_rerank_mask] = all_pred_frag_form_vecs[
            temp_rerank_idx, new_kept_indices[temp_rerank_mask]
        ]
        all_pred_frag_form_vecs[temp_idx, pos_idx] = frag_form_vecs
        all_pred_graph_spectrum_hash[temp_rerank_mask] = all_pred_graph_spectrum_hash[
            temp_rerank_idx, new_kept_indices[temp_rerank_mask]
        ]
        all_pred_graph_spectrum_hash[temp_idx, pos_idx] = new_frag_hash[new_kept_indices_flat]

        depth += 1

    if gen_model.root_encode == "gnn":
        gen_model.tree_processor.rm_pe_embed(root_repr)

    frag_preds = {
        "frags": all_pred_frags,
        "probs": all_pred_prob,
        "brokens": all_pred_broken_bond,
        "masses_no_adduct": all_pred_frag_mass,
        "frag_form_vecs": all_pred_frag_form_vecs,
        "root_form_vec": root_form_vec,
        "natoms": natoms,
        "nfrags": torch.sum(all_pred_prob > threshold, dim=-1),
    }
    return frag_preds, root_repr


@torch.no_grad()
def _build_inten_inputs(
    frag_preds: dict[str, torch.Tensor],
    root_reprs: Any,
    adducts_str: list[str],
    ces: torch.Tensor,
    instr_ids: torch.Tensor,
    device: torch.device,
) -> dict[str, Any]:
    """Assemble IntenGNN inputs from frozen FragGNN output (shared across all IntenGNN folds)."""
    import ms_pred.common as common
    from ms_pred import nn_utils
    from ms_pred.magma.fragmentation import FRAGMENT_ENGINE_PARAMS

    max_broken_bonds = int(FRAGMENT_ENGINE_PARAMS["max_broken_bonds"])
    batch_size = len(adducts_str)
    num_frags = frag_preds["nfrags"]
    max_nfrags = int(torch.max(num_frags).item())
    ind_maps = torch.arange(batch_size, device=device).repeat_interleave(num_frags)

    rep_roots, _, _ = nn_utils.slice_batched_graph(root_reprs, ind_maps)
    frag_mask = nn_utils.pack_padded_tensor(frag_preds["frags"], num_frags)
    frag_graphs = nn_utils.batched_mask_subgraph(
        rep_roots,
        nn_utils.pack_padded_tensor(frag_mask, frag_preds["natoms"].repeat_interleave(num_frags)),
        frag_mask.sum(dim=-1),
    )

    broken_bonds = frag_preds["brokens"]
    nhs = frag_preds["frag_form_vecs"][:, :, common.element_to_ind["H"]]
    max_add_hs = broken_bonds[:, :max_nfrags]
    max_remove_hs = torch.min(broken_bonds, nhs)[:, :max_nfrags]

    h_mass = float(common.CHEM_MASSES[common.element_to_ind["H"]].item())
    shift_ar = (torch.arange(max_broken_bonds * 2 + 1, device=device)[None, None, :] - max_broken_bonds) * h_mass
    mass_offset = (
        torch.tensor(
            [
                (common.ion2mass[add], -common.ELECTRON_MASS)
                if common.is_positive_adduct(add[-1])
                else (common.ion2mass[add], common.ELECTRON_MASS)
                for add in adducts_str
            ],
            device=device,
            dtype=torch.float32,
        )[:, :, None]
        + shift_ar
    )
    masses = frag_preds["masses_no_adduct"][:, :max_nfrags, None, None] + mass_offset[:, None, :, :]

    adduct_t = torch.tensor(
        [common.ion2onehot_pos[a] for a in adducts_str], device=device, dtype=torch.float32
    )
    ce_t = ces.to(device=device, dtype=torch.float32)
    prec_t = torch.zeros(batch_size, device=device, dtype=torch.float32)
    inst_t = instr_ids.to(device=device, dtype=torch.float32)

    return {
        "graphs": frag_graphs,
        "root_repr": root_reprs,
        "ind_maps": ind_maps,
        "num_frags": num_frags,
        "broken": broken_bonds,
        "collision_engs": ce_t,
        "precursor_mzs": prec_t,
        "adducts": adduct_t,
        "instruments": inst_t,
        "max_add_hs": max_add_hs,
        "max_remove_hs": max_remove_hs,
        "masses": masses,
        "root_forms": frag_preds["root_form_vec"],
        "frag_forms": frag_preds["frag_form_vecs"][:, :max_nfrags],
    }


def _ice_canon_smiles(smi: str, common: Any) -> tuple[str | None, int]:
    """Validate & canonicalize a candidate SMILES for ICEBERG 2.1-PosNeg."""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    if not isinstance(smi, str) or not smi:
        return None, 0
    try:
        m = Chem.MolFromSmiles(smi)
        if m is None or m.GetNumAtoms() == 0:
            return None, 0
        els = set(common.VALID_ELEMENTS)
        for at in m.GetAtoms():
            if at.GetSymbol() not in els:
                return None, 0
        m_no_h = Chem.RemoveHs(m)
        if m_no_h.GetNumAtoms() == 0 or m_no_h.GetNumAtoms() > 100:
            return None, 0
        try:
            r = common.smiles_from_inchi(common.inchi_from_smiles(common.rm_stereo(smi)))
            if r:
                mc = Chem.MolFromSmiles(r)
                if mc is not None and mc.GetNumAtoms() > 0:
                    return Chem.MolToSmiles(mc), int(mc.GetNumHeavyAtoms())
        except Exception:
            pass
        Chem.RemoveStereochemistry(m_no_h)
        cs = Chem.MolToSmiles(m_no_h)
        if cs:
            return cs, int(m_no_h.GetNumHeavyAtoms())
    except Exception:
        pass
    return None, 0


def build_iceberg_posneg_items(
    test_df: Any,
    cands_by_mid: Mapping[str, Sequence[str]],
    apply_timstof_pos_efix: bool = True,
) -> list[dict[str, Any]]:
    """Build all-polarity ICEBERG 2.1-PosNeg input items covering ALL 10 CASMI26 adducts."""
    return build_glacier_posneg_items(
        test_df=test_df,
        cands_by_mid=cands_by_mid,
        apply_timstof_pos_efix=apply_timstof_pos_efix,
    )


@torch.no_grad()
def run_iceberg_posneg_worker(
    ice_pkg: str,
    ckpt_paths: Sequence[str],
    items: Sequence[dict[str, Any]],
    out_json: str,
    device: str = "cuda",
    budget_s: float = 1200.0,
    bs_max: int = 48,
    max_nodes: int = 100,
    chunk_jobs: int = 500,
    w_ent: float = 0.70,
    w_cos: float = 0.30,
    quiet: bool = False,
) -> dict[str, Any]:
    """Single-process ICEBERG 2.1-PosNeg multi-fold worker (shares frozen FragGNN DAG across all folds!)."""
    t_start = time.time()
    deadline = t_start + budget_s if budget_s > 0 else float("inf")

    result: dict[str, dict[str, float | None]] = {
        str(m["mid"]): {c: None for c in m.get("cands") or []}
        for m in items
    }
    meta: dict[str, Any] = {
        "model": "iceberg_posneg",
        "status": "init",
        "n_folds": len(ckpt_paths),
        "ckpts": [os.path.basename(p) for p in ckpt_paths],
        "w_ent": float(w_ent),
        "w_cos": float(w_cos),
        "max_nodes": int(max_nodes),
        "n_mols": len(result),
        "n_mols_scored": 0,
        "n_cands": sum(len(v) for v in result.values()),
        "n_scored": 0,
        "n_jobs_pred": 0,
        "n_jobs_fail": 0,
        "errors": [],
    }

    def _write_out() -> None:
        tmp = f"{out_json}.tmp{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(result, f, allow_nan=False)
        os.replace(tmp, out_json)
        tmp_m = f"{out_json}.meta.tmp{os.getpid()}"
        with open(tmp_m, "w", encoding="utf-8") as f:
            json.dump(meta, f, allow_nan=False)
        os.replace(tmp_m, out_json + ".meta.json")

    _write_out()

    if not ckpt_paths or not items:
        meta.update(status="empty", seconds=round(time.time() - t_start, 2))
        _write_out()
        return meta

    try:
        ice_runner = _setup_iceberg_env(ice_pkg)
        import ms_pred.common as common
        from ms_pred.iceberg import gen_model as gm_mod, inten_model as im_mod

        dev = torch.device(device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu")
        if dev.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        meta["device"] = str(dev)

        # Load frozen FragGNN (gen.pt) ONCE
        gen_ckpt_path = os.path.join(ice_pkg, "ckpt", "gen.pt")
        c_gen = torch.load(gen_ckpt_path, map_location="cpu", weights_only=True)
        gen_hp = {k: v for k, v in dict(c_gen["hyper_parameters"]).items() if not str(k).startswith("_")}
        gen_model = gm_mod.FragGNN(**gen_hp)
        gen_model.load_state_dict(c_gen["state_dict"], strict=True)
        gen_model = gen_model.to(dev).eval()
        for p in gen_model.parameters():
            p.requires_grad = False

        # Load all IntenGNN fold checkpoints (each 16.56 MB -> 5 folds = ~83 MB VRAM!)
        inten_models: list[nn.Module] = []
        for ck_p in ckpt_paths:
            try:
                raw = torch.load(ck_p, map_location="cpu", weights_only=True)
            except Exception:
                raw = torch.load(ck_p, map_location="cpu", weights_only=False)
            ihp = {k: v for k, v in dict(raw["hyper_parameters"]).items() if not str(k).startswith("_")}
            im = im_mod.IntenGNN(**ihp)
            im.load_state_dict(raw["state_dict"], strict=True)
            im = im.to(dev).eval()
            for p in im.parameters():
                p.requires_grad = False
            inten_models.append(im)

        fz = _FastIceRootFeaturizer(
            add_hs=bool(gen_hp.get("add_hs", True)),
            embed_elem_group=bool(gen_hp.get("embed_elem_group", True)),
            pe_embed_k=int(gen_hp.get("pe_embed_k", 14)),
            cache_cap=8192,
        )
        meta["t_load"] = round(time.time() - t_start, 2)

        # Prepare per-molecule all-polarity plans (ALL 10 CASMI26 adducts!)
        plans: dict[str, list[tuple[np.ndarray, np.ndarray, str, str, float]]] = {}
        for mol in items:
            mid = str(mol["mid"])
            pl_list = []
            for sp in mol.get("spectra") or []:
                ad = GLACIER_ADDUCT_MAP.get(str(sp.get("adduct") or "").strip())
                if ad is None or ad not in common.ion2onehot_pos:
                    continue
                try:
                    qm, qp = ice_runner.prep_spectrum(sp)
                    if len(qm) == 0:
                        continue
                    ce = ice_runner.ce_bucket(ice_runner.spectrum_ce(sp))
                    instr = ice_runner.instr_token(sp)
                    pl_list.append((qm, qp, ad, instr, float(ce)))
                except Exception:
                    continue
            plans[mid] = pl_list

        # Validate & canonicalize unique candidate SMILES once
        okc: dict[str, bool] = {}
        canon_map: dict[str, tuple[str, int]] = {}
        for mol in items:
            for c in mol.get("cands") or []:
                if c not in okc:
                    cs, nh = _ice_canon_smiles(c, common)
                    okc[c] = cs is not None
                    if cs is not None:
                        canon_map[c] = (cs, nh)

        heavy_by_csmi: dict[str, int] = {csmi: nh for csmi, nh in canon_map.values()}
        n_folds = len(inten_models)
        pcache: dict[tuple[str, str, str, float], list[tuple[np.ndarray, np.ndarray] | None]] = {}

        def _run_batch(
            r_graphs: list[Any],
            r_forms: list[np.ndarray],
            r_nats: list[int],
            r_ads: list[str],
            r_ad_ids: list[int],
            r_ces: list[float],
            r_ins: list[int],
            r_keys: list[tuple[str, str, str, float]],
        ) -> None:
            # 1) Generate structural DAGs ONCE via frozen FragGNN (shared across all IntenGNN folds!)
            frag_preds, root_reprs = _run_frozen_gen_from_roots(
                gen_model=gen_model,
                root_graphs=r_graphs,
                root_form_vec=torch.from_numpy(np.stack(r_forms, axis=0)),
                natoms=torch.tensor(r_nats, dtype=torch.long),
                adduct_ids=torch.tensor(r_ad_ids, dtype=torch.long),
                collision_engs=torch.tensor(r_ces, dtype=torch.float32),
                instrument_ids=torch.tensor(r_ins, dtype=torch.long),
                device=dev,
                max_nodes=max_nodes,
                threshold=0.0,
            )
            inten_inp = _build_inten_inputs(
                frag_preds=frag_preds,
                root_reprs=root_reprs,
                adducts_str=r_ads,
                ces=torch.tensor(r_ces, dtype=torch.float32),
                instr_ids=torch.tensor(r_ins, dtype=torch.long),
                device=dev,
            )

            # 2) Run all IntenGNN folds on the SAME shared DAG inputs!
            per_key: list[list[tuple[np.ndarray, np.ndarray] | None]] = [
                [None] * n_folds for _ in range(len(r_keys))
            ]
            num_frags = inten_inp["num_frags"]
            for fi, im in enumerate(inten_models):
                out = im.forward(
                    graphs=inten_inp["graphs"],
                    root_repr=inten_inp["root_repr"],
                    ind_maps=inten_inp["ind_maps"],
                    num_frags=num_frags,
                    broken=inten_inp["broken"],
                    collision_engs=inten_inp["collision_engs"],
                    precursor_mzs=inten_inp["precursor_mzs"],
                    adducts=inten_inp["adducts"],
                    instruments=inten_inp["instruments"] if im.embed_instrument else None,
                    max_add_hs=inten_inp["max_add_hs"],
                    max_remove_hs=inten_inp["max_remove_hs"],
                    masses=inten_inp["masses"],
                    root_forms=inten_inp["root_forms"],
                    frag_forms=inten_inp["frag_forms"],
                )
                out_specs = out["output"][:, :, 0, :]
                masses = inten_inp["masses"]
                if not im.include_unshifted_mz:
                    masses = masses[:, :, :1, :].contiguous()
                for bi in range(len(r_keys)):
                    nf = int(num_frags[bi].item())
                    om = masses[bi, :nf].reshape(-1)
                    oi = out_specs[bi, :nf].reshape(-1)
                    sp_np = torch.stack((om, oi), dim=1).float().cpu().numpy()
                    mz_p, it_p = ice_runner.post(sp_np)
                    if len(mz_p) > 0:
                        per_key[bi][fi] = (mz_p.astype(np.float64), it_p.astype(np.float64))

            for bi, k in enumerate(r_keys):
                pcache[k] = per_key[bi]
                meta["n_jobs_pred"] += 1

        def _predict_keys(keys_need: list[tuple[str, str, str, float]]) -> bool:
            keys_sorted = sorted(
                keys_need,
                key=lambda k: (heavy_by_csmi.get(k[0], 40), k[0], k[1], k[2], k[3]),
            )
            i = 0
            n_k = len(keys_sorted)
            default_ins = int(common.instrument2onehot_pos.get("QTOF", 1))
            while i < n_k:
                if time.time() > deadline:
                    return False
                probe_ha = max(heavy_by_csmi.get(k[0], 40) for k in keys_sorted[i : i + bs_max])
                bs = (
                    bs_max
                    if probe_ha <= 32
                    else (max(12, bs_max // 2) if probe_ha <= 48 else max(6, bs_max // 4))
                )
                sub = keys_sorted[i : i + bs]
                i += len(sub)

                r_graphs: list[Any] = []
                r_forms: list[np.ndarray] = []
                r_nats: list[int] = []
                r_ads: list[str] = []
                r_ad_ids: list[int] = []
                r_ces: list[float] = []
                r_ins: list[int] = []
                r_keys: list[tuple[str, str, str, float]] = []

                for csmi, ad, instr, ce in sub:
                    try:
                        rg, rf_vec, nat = fz.featurize(csmi)
                        ad_id = int(common.ion2onehot_pos[ad])
                        ins_id = int(common.instrument2onehot_pos.get(instr, default_ins))
                    except Exception:
                        pcache[(csmi, ad, instr, ce)] = [None] * n_folds
                        meta["n_jobs_fail"] += 1
                        continue
                    r_graphs.append(rg)
                    r_forms.append(rf_vec)
                    r_nats.append(nat)
                    r_ads.append(ad)
                    r_ad_ids.append(ad_id)
                    r_ces.append(float(ce))
                    r_ins.append(ins_id)
                    r_keys.append((csmi, ad, instr, ce))

                if not r_graphs:
                    continue

                try:
                    _run_batch(r_graphs, r_forms, r_nats, r_ads, r_ad_ids, r_ces, r_ins, r_keys)
                except RuntimeError as err:
                    if "out of memory" in str(err).lower() and dev.type == "cuda":
                        torch.cuda.empty_cache()
                        for bi in range(len(r_graphs)):
                            try:
                                _run_batch(
                                    [r_graphs[bi]], [r_forms[bi]], [r_nats[bi]],
                                    [r_ads[bi]], [r_ad_ids[bi]], [r_ces[bi]], [r_ins[bi]], [r_keys[bi]],
                                )
                            except Exception:
                                torch.cuda.empty_cache()
                                pcache[r_keys[bi]] = [None] * n_folds
                                meta["n_jobs_fail"] += 1
                    else:
                        for f_k in r_keys:
                            pcache[f_k] = [None] * n_folds
                            meta["n_jobs_fail"] += 1
            return True

        def _score_mol(mid: str, cands: list[str]) -> dict[str, float | None]:
            pl_list = plans[mid]
            res_m: dict[str, float | None] = {}
            sum_cache: dict[tuple[str, str, str, int], tuple[np.ndarray, np.ndarray] | None] = {}
            prep_pred_cache: dict[tuple[str, str, str, float, int], tuple[np.ndarray, np.ndarray] | None] = {}
            w_tot = float(w_ent) + float(w_cos)
            we = float(w_ent) / w_tot if w_tot > 0.0 else 1.0
            wc = float(w_cos) / w_tot if w_tot > 0.0 else 0.0

            for c in cands:
                if c not in canon_map:
                    res_m[c] = None
                    continue
                csmi = canon_map[c][0]
                sims_spec: list[float] = []
                for qm, qp, ad, instr, ceb in pl_list:
                    fold_sims: list[float] = []
                    for fi in range(n_folds):
                        if math.isfinite(ceb):
                            pk = (csmi, ad, instr, ceb, fi)
                            if pk not in prep_pred_cache:
                                entry = pcache.get((csmi, ad, instr, ceb))
                                pr = entry[fi] if entry is not None else None
                                prep_pred_cache[pk] = (
                                    ice_runner.prep_query(
                                        pr[0], pr[1], ice_runner.FLOOR, ice_runner.TOPK, ice_runner.POWER, ice_runner.ENTW
                                    )
                                    if pr is not None
                                    else None
                                )
                            pp_pair = prep_pred_cache[pk]
                        else:
                            sk = (csmi, ad, instr, fi)
                            if sk not in sum_cache:
                                parts = []
                                for ce_v in GLACIER_SUM_CE:
                                    entry = pcache.get((csmi, ad, instr, ce_v))
                                    if entry is not None and entry[fi] is not None:
                                        parts.append(entry[fi])
                                if len(parts) == len(GLACIER_SUM_CE):
                                    mm, ii = ice_runner.merge(parts)
                                    sum_cache[sk] = ice_runner.prep_query(
                                        mm, ii, ice_runner.FLOOR, ice_runner.TOPK, ice_runner.POWER, ice_runner.ENTW
                                    )
                                else:
                                    sum_cache[sk] = None
                            pp_pair = sum_cache[sk]
                        if pp_pair is None or len(pp_pair[0]) == 0:
                            continue
                        s_ent = float(ice_runner.entropy_sim(qm, qp, pp_pair[0], pp_pair[1], ice_runner.TOL, ice_runner.PPM))
                        if wc > 0.0:
                            s_cos = float(_matched_cosine_sim(qm, qp, pp_pair[0], pp_pair[1], ice_runner.TOL, ice_runner.PPM))
                            sv = we * s_ent + wc * s_cos
                        else:
                            sv = s_ent
                        if math.isfinite(sv):
                            fold_sims.append(sv)
                    if fold_sims:
                        sims_spec.append(float(np.mean(fold_sims)))
                res_m[c] = float(np.mean(sims_spec)) if sims_spec else None
            return res_m

        chunk: list[tuple[str, list[str]]] = []
        chunk_keys: set[tuple[str, str, str, float]] = set()

        def _flush() -> bool:
            nonlocal chunk, chunk_keys
            if not chunk:
                return True
            need = [k for k in chunk_keys if k not in pcache]
            ok_fin = _predict_keys(need)
            any_scored = False
            for mid_c, cands_c in chunk:
                sc = _score_mol(mid_c, cands_c)
                n_sc = sum(v is not None for v in sc.values())
                if n_sc > 0:
                    result[mid_c].update(sc)
                    meta["n_mols_scored"] += 1
                    meta["n_scored"] += n_sc
                    any_scored = True
            if ok_fin or any_scored:
                _write_out()
                if not quiet:
                    print(
                        f"[iceberg_posneg] scored {meta['n_mols_scored']}/{meta['n_mols']} mols "
                        f"({meta['n_jobs_pred']} unique jobs, {time.time() - t_start:.1f}s)"
                        f"{'' if ok_fin else ' [partial budget flush]'}",
                        flush=True,
                    )
            chunk, chunk_keys = [], set()
            return ok_fin

        stopped = False
        for mol in items:
            mid = str(mol["mid"])
            pl_list = plans.get(mid)
            if not pl_list:
                continue
            cands = [c for c in dict.fromkeys(mol.get("cands") or []) if okc.get(c, False)]
            if not cands:
                continue
            chunk.append((mid, cands))
            for _, _, ad, instr, ceb in pl_list:
                for c in cands:
                    csmi = canon_map[c][0]
                    if math.isfinite(ceb):
                        chunk_keys.add((csmi, ad, instr, ceb))
                    else:
                        for ce_v in GLACIER_SUM_CE:
                            chunk_keys.add((csmi, ad, instr, ce_v))
            if len(chunk_keys) >= chunk_jobs:
                if not _flush():
                    stopped = True
                    break
        if not stopped and not _flush():
            stopped = True

        dt = time.time() - t_start
        meta.update(
            status="budget" if stopped else "ok",
            seconds=round(dt, 2),
            jobs_per_s=round(meta["n_jobs_pred"] / max(dt, 1e-6), 2),
        )
        _write_out()
        return meta
    except BaseException as exc:
        meta["status"] = "error"
        meta["errors"].append(repr(exc)[:500])
        meta["seconds"] = round(time.time() - t_start, 2)
        _write_out()
        return meta


def run_iceberg_posneg(
    test_df: Any,
    cands_by_mid: Mapping[str, Sequence[str]],
    model_dir: str | Path = DEFAULT_MODEL_DIR,
    ckpt_paths: Sequence[str] | None = None,
    ice_pkg: str | None = None,
    workdir: str = "/tmp/ace_icepn_work",
    device: str = "cuda",
    budget_s: float = 1200.0,
    bs_max: int = 48,
    max_nodes: int = 100,
    chunk_jobs: int = 500,
    w_ent: float = 0.70,
    w_cos: float = 0.30,
    apply_timstof_pos_efix: bool = True,
    use_multi_gpu: bool = True,
    python: str | None = None,
    grace_s: float = 180.0,
) -> tuple[dict[str, dict[str, float | None]], dict[str, Any]]:
    """Run all-polarity ICEBERG 2.1-PosNeg in isolated subprocess(es) (auto-shards across 2xT4)."""
    t0 = time.time()
    ckpts = list(ckpt_paths) if ckpt_paths is not None else discover_iceberg_checkpoints(model_dir)
    if not ckpts:
        return {}, {"status": "no_checkpoints", "n_folds": 0, "seconds": 0.0}

    pkg = discover_iceberg_pkg(ice_pkg)
    items = build_iceberg_posneg_items(test_df, cands_by_mid, apply_timstof_pos_efix=apply_timstof_pos_efix)
    if not items:
        return {}, {"status": "no_items", "n_folds": len(ckpts), "seconds": round(time.time() - t0, 2)}

    os.makedirs(workdir, exist_ok=True)
    n_gpus = torch.cuda.device_count() if (device.startswith("cuda") and torch.cuda.is_available()) else 0
    n_shards = min(2, n_gpus) if (use_multi_gpu and n_gpus >= 2 and len(items) >= 4) else 1

    # Load-balance shards by estimated job count (n_spectra * n_cands) descending round-robin
    items_sorted = sorted(items, key=lambda it: -(len(it["spectra"]) * len(it["cands"])))
    shards: list[list[dict[str, Any]]] = [[] for _ in range(n_shards)]
    for idx, it in enumerate(items_sorted):
        shards[idx % n_shards].append(it)

    script_path = os.path.abspath(__file__)
    py_exe = python or sys.executable
    procs: list[tuple[int, subprocess.Popen[str], str]] = []

    for si, sh_items in enumerate(shards):
        fin = os.path.join(workdir, f"icepn_in_s{si}.json")
        fout = os.path.join(workdir, f"icepn_out_s{si}.json")
        for f in (fout, fout + ".meta.json"):
            if os.path.exists(f):
                os.remove(f)
        with open(fin, "w", encoding="utf-8") as f:
            json.dump(sh_items, f)

        cmd = [
            py_exe, script_path,
            "--mode", "iceberg",
            "--ice-pkg", pkg,
            "--inp", fin,
            "--out", fout,
            "--device", "cuda:0" if n_gpus >= 1 else "cpu",
            "--budget", str(float(budget_s)),
            "--bs", str(int(bs_max)),
            "--max-nodes", str(int(max_nodes)),
            "--chunk-jobs", str(int(chunk_jobs)),
            "--w-ent", str(float(w_ent)),
            "--w-cos", str(float(w_cos)),
            "--ckpts", *ckpts,
        ]
        env = os.environ.copy()
        ice_site_cand = os.path.join(os.path.dirname(os.path.abspath(workdir)), "ice_site")
        if os.path.isdir(ice_site_cand):
            env["ACE_ICE_SITE"] = ice_site_cand
        if n_shards > 1:
            env["CUDA_VISIBLE_DEVICES"] = str(si)
        procs.append((si, subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env), fout))

    merged: dict[str, dict[str, float | None]] = {}
    shard_metas: list[dict[str, Any]] = []
    timeout_total = (budget_s + grace_s) if budget_s > 0 else None

    for si, proc, fout in procs:
        try:
            rem = max(5.0, (t0 + timeout_total) - time.time()) if timeout_total is not None else None
            stdout, _ = proc.communicate(timeout=rem)
        except subprocess.TimeoutExpired:
            proc.kill()
            stdout, _ = proc.communicate()
        if os.path.isfile(fout):
            try:
                merged.update(json.load(open(fout, encoding="utf-8")))
            except Exception:
                pass
        if os.path.isfile(fout + ".meta.json"):
            try:
                shard_metas.append(json.load(open(fout + ".meta.json", encoding="utf-8")))
            except Exception:
                pass

    n_mols_scored = sum(1 for v in merged.values() if isinstance(v, dict) and any(x is not None for x in v.values()))
    n_cands_scored = sum(sum(1 for x in v.values() if x is not None) for v in merged.values() if isinstance(v, dict))
    meta_out = {
        "status": "ok" if n_mols_scored > 0 else "empty",
        "n_folds": len(ckpts),
        "ckpts": [os.path.basename(p) for p in ckpts],
        "n_shards": n_shards,
        "n_mols_in": len(items),
        "n_mols_scored": n_mols_scored,
        "n_cands_scored": n_cands_scored,
        "w_ent": float(w_ent),
        "w_cos": float(w_cos),
        "seconds": round(time.time() - t0, 2),
        "shards": shard_metas,
    }
    return merged, meta_out


# ==============================================================================
# UPGRADE E: Upstream Recall Rescue (Pre-e160 Wider-Pool Dual-Family Rescue)
# ==============================================================================
_RESCUE_BAD_SMILES = frozenset(("", "C", "CC", "CCC"))


def _compute_query_neutral_masses(
    test_df: Any,
    apply_timstof_pos_efix: bool = True,
) -> dict[str, float]:
    """Compute per-molecule median consensus neutral mass (Da) from test_df with timsTOF fix."""
    by_mid: dict[str, list[float]] = collections.defaultdict(list)
    for r in test_df.itertuples(index=False):
        try:
            mid = str(r.molecule_id)
            prec = float(r.precursor_mz)
            if not math.isfinite(prec) or prec <= 50.0:
                continue
            ad_raw = getattr(r, "adduct", None)
            ad = normalize_adduct(ad_raw)
            if ad == "<UNK>" or ad not in ADDUCT_MASS_PARAMS_BY_NAME:
                continue
            pol = encode_polarity(getattr(r, "ionization_mode", None), ad_raw)
            inst = encode_instrument(getattr(r, "instrument_type", None))
            if apply_timstof_pos_efix and inst == 1 and pol == 1:
                prec -= ELECTRON_MASS
            mult, off, chg = ADDUCT_MASS_PARAMS_BY_NAME[ad]
            nm = (prec * chg - off) / mult
            if math.isfinite(nm) and 20.0 <= nm <= 3000.0:
                by_mid[mid].append(float(nm))
        except Exception:
            continue
    return {mid: float(np.median(vals)) for mid, vals in by_mid.items() if vals}


def _load_rescue_libmax(
    work: str | Path,
    lib_max_override: Mapping[str, float] | None = None,
) -> dict[str, float]:
    import pandas as pd

    lm: dict[str, float] = {}
    ev_path = os.path.join(str(work), "frozen_candidate_evidence.parquet")
    if os.path.isfile(ev_path):
        try:
            ev = pd.read_parquet(ev_path, columns=["molecule_id", "library_max"])
            for k, v in ev.groupby("molecule_id")["library_max"].max().items():
                vf = float(v)
                if math.isfinite(vf):
                    lm[str(k)] = vf
        except Exception:
            pass
    if isinstance(lib_max_override, Mapping):
        for k, v in lib_max_override.items():
            try:
                vf = float(v)
                if math.isfinite(vf):
                    lm[str(k)] = max(lm.get(str(k), 0.0), vf)
            except Exception:
                pass
    return lm


def _detect_extlib_r1_hits(work: str | Path) -> set[str]:
    """Return molecule_ids where ExtLib changed Rank 1 (Class-1 anchor shield)."""
    import pandas as pd

    work_s = str(work)
    pre_path = os.path.join(work_s, "submission_pre_apex_extlib.csv")
    if not os.path.isfile(pre_path):
        return set()
    post_path = None
    for cand_name in (
        "submission_pre_uniq.csv",
        "submission_pre_p5tail.csv",
        "submission_pre_fr325.csv",
        "submission_before_vt.csv",
        "submission_pre_overlay.csv",
    ):
        cp = os.path.join(work_s, cand_name)
        if os.path.isfile(cp):
            post_path = cp
            break
    if post_path is None:
        return set()

    def _read_r1(path: str) -> dict[str, str]:
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        col = "smiles" if "smiles" in df.columns else "predicted_smiles"
        out: dict[str, str] = {}
        for m, s in zip(df["molecule_id"], df[col]):
            parts = [t.strip() for t in str(s).replace(" ", ";").split(";") if t.strip()]
            out[str(m)] = parts[0] if parts else ""
        return out

    try:
        r1_pre = _read_r1(pre_path)
        r1_post = _read_r1(post_path)
        return {
            m for m, s_pre in r1_pre.items()
            if s_pre and m in r1_post and r1_post[m] and r1_post[m] != s_pre
        }
    except Exception:
        return set()


def _load_upstream_pool_sources(work: str | Path) -> dict[str, Any]:
    """Load all already-materialized upstream candidate pool files from `work` safely."""
    import pandas as pd

    work_s = str(work)
    sources: dict[str, Any] = {
        "e004": {},
        "p5": {},
        "vt": {},
        "analog": {},
        "outsider_by_mid": {},
    }

    def _read_json(fname: str) -> dict[str, Any]:
        p = os.path.join(work_s, fname)
        if os.path.isfile(p):
            try:
                obj = json.load(open(p, encoding="utf-8"))
                return obj if isinstance(obj, dict) else {}
            except Exception:
                return {}
        return {}

    sources["e004"] = _read_json("e004_candidate_inputs.json")
    p5_raw = _read_json("p5tail_e1.json")
    sources["p5"] = p5_raw.get("molecules_data") if isinstance(p5_raw.get("molecules_data"), dict) else {}
    sources["vt"] = _read_json("vt_lists.json")
    sources["analog"] = _read_json("analog_cands.json")

    out_pq = os.path.join(work_s, "outsider_neural_features.parquet")
    if os.path.isfile(out_pq):
        try:
            odf = pd.read_parquet(out_pq)
            smi_col = next((c for c in ("smiles", "candidate_smiles", "smi") if c in odf.columns), None)
            if "molecule_id" in odf.columns and smi_col is not None:
                by_mid: dict[str, list[str]] = collections.defaultdict(list)
                for m, s in zip(odf["molecule_id"], odf[smi_col]):
                    if isinstance(s, str) and s.strip():
                        by_mid[str(m)].append(s.strip())
                sources["outsider_by_mid"] = dict(by_mid)
        except Exception:
            pass
    return sources


def _iter_raw_outsiders_for_mol(mid: str, sources: Mapping[str, Any], p5_gen_cap: int = 60) -> list[tuple[str, str]]:
    """Yield `(source_name, smiles)` pairs in strict priority order for molecule `mid`."""
    out: list[tuple[str, str]] = []
    e004 = sources.get("e004") or {}

    # 1. fusion_overflow (ranks 26-40 of 2-engine fusion)
    fo = (e004.get("fusion_overflow") or {}).get(mid)
    if isinstance(fo, list):
        for s in fo:
            if isinstance(s, str) and s.strip():
                out.append(("fusion_overflow", s.strip()))

    # 2. base_tail (Engine 1 ranks 1-60)
    bt = (e004.get("base_tail") or {}).get(mid)
    if isinstance(bt, list):
        for s in bt:
            if isinstance(s, str) and s.strip():
                out.append(("base_tail", s.strip()))

    # 3. engine2 (Engine 2 ranks 1-40)
    e2 = (e004.get("engine2") or {}).get(mid)
    e2_list = e2.get("smiles") if isinstance(e2, dict) else (e2 if isinstance(e2, list) else None)
    if isinstance(e2_list, list):
        for s in e2_list:
            if isinstance(s, str) and s.strip():
                out.append(("engine2", s.strip()))

    # 4. pubchem (PubChem 106M ranks 1-25)
    pc = (e004.get("pubchem") or {}).get(mid)
    pc_list = pc.get("pc") if isinstance(pc, dict) else (pc if isinstance(pc, list) else None)
    if isinstance(pc_list, list):
        for s in pc_list:
            if isinstance(s, str) and s.strip():
                out.append(("pubchem", s.strip()))

    # 5. p5tail_e1 (base 60 + gen <=p5_gen_cap)
    p5m = (sources.get("p5") or {}).get(mid)
    if isinstance(p5m, dict):
        p5_base = p5m.get("base")
        if isinstance(p5_base, list):
            for entry in p5_base:
                s = entry[0] if (isinstance(entry, (list, tuple)) and len(entry) >= 1) else entry
                if isinstance(s, str) and s.strip():
                    out.append(("p5_base", s.strip()))
        p5_gen = p5m.get("gen")
        if isinstance(p5_gen, list):
            for entry in p5_gen[:p5_gen_cap]:
                # p5tail_e1 gen entries have schema [ik14, smiles, parent_idx]
                if isinstance(entry, (list, tuple)) and len(entry) >= 2:
                    s = entry[1]
                elif isinstance(entry, str):
                    s = entry
                else:
                    s = None
                if isinstance(s, str) and s.strip():
                    out.append(("p5_gen", s.strip()))

    # 6. vt_lists (top 50 virtual NPs)
    vtm = (sources.get("vt") or {}).get(mid)
    vt_list = vtm.get("smiles") if isinstance(vtm, dict) else (vtm if isinstance(vtm, list) else None)
    if isinstance(vt_list, list):
        for s in vt_list:
            if isinstance(s, str) and s.strip():
                out.append(("vt_lists", s.strip()))

    # 7. analog_cands (top 50 ranked biotransformation analogs after Cell 33 patch)
    acm = (sources.get("analog") or {}).get(mid)
    if isinstance(acm, dict):
        ac_smis = acm.get("smiles")
        ac_scores = acm.get("cands") if isinstance(acm.get("cands"), dict) else {}
        if isinstance(ac_smis, dict):
            ordered_keys = sorted(ac_smis.keys(), key=lambda k: -float(ac_scores.get(k, -1e9)))
            for k in ordered_keys:
                s = ac_smis.get(k)
                if isinstance(s, str) and s.strip():
                    out.append(("analog_cands", s.strip()))
        elif isinstance(ac_smis, list):
            for s in ac_smis:
                if isinstance(s, str) and s.strip():
                    out.append(("analog_cands", s.strip()))

    # 8. outsider_neural_features.parquet (if materialized)
    for s in (sources.get("outsider_by_mid") or {}).get(mid, []):
        if isinstance(s, str) and s.strip():
            out.append(("outsider_neural", s.strip()))

    return out


def run_upstream_recall_rescue(
    work: str | Path,
    test_df: Any,
    cfg: Mapping[str, Any] | None = None,
    model_dir: str | Path = DEFAULT_MODEL_DIR,
    s2fp_ckpts: Sequence[str] | None = None,
    dreams_ckpts: Sequence[str] | None = None,
    lib_max_override: Mapping[str, float] | None = None,
    mids_subset: Sequence[str] | None = None,
    device: str | torch.device | None = None,
    dry_run: bool = False,
    score_override: Mapping[str, Mapping[str, Mapping[str, float | None]]] | None = None,
) -> dict[str, Any]:
    """Upgrade E: Pre-e160 Upstream Recall Rescue using shared-FP Spec2FP-Pro + DreaMS-FP-Pro.

    Strictly gated, hard-skips Class-1 anchors (`lib_max >= 0.80` or ExtLib Rank-1 hit),
    hard-locks Ranks 1-5, requires exact timsTOF neutral mass consistency (`|ppm + 1.5| <= 10.0`),
    prioritizes same-formula isomers matching Ranks 1-3, rescues up to `max_rescues=4`
    outsiders into tail Ranks 16-25 ONLY, NEVER touches `submission_pre_overlay.csv`,
    and writes `ace_upstream_rescue_audit.json` with zero-change fallback on any error.
    """
    import shutil
    import pandas as pd
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, rdMolDescriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize

    t0 = time.time()
    work_s = str(work)
    c = dict(cfg or {})
    audit: dict[str, Any] = {
        "stage": "upgrade_e_upstream_recall_rescue",
        "status": "init",
        "n_mols_total": 0,
        "n_mols_eligible": 0,
        "n_mols_skipped_lib_guard": 0,
        "n_mols_skipped_extlib": 0,
        "n_mols_skipped_weak_stratum": 0,
        "n_mols_skipped_other": 0,
        "n_mols_rescued": 0,
        "n_cands_rescued": 0,
        "n_same_formula_rescued": 0,
        "n_novel_formula_rescued": 0,
        "sources_breakdown": {},
        "scoring_mode": "none",
        "wall_s": 0.0,
    }
    audit_path = os.path.join(work_s, "ace_upstream_rescue_audit.json")

    def _save_audit() -> None:
        audit["wall_s"] = round(time.time() - t0, 2)
        try:
            with open(audit_path, "w", encoding="utf-8") as f:
                json.dump(audit, f, indent=2)
        except Exception:
            pass

    if not c.get("enabled", False):
        audit["status"] = "disabled"
        _save_audit()
        return {"audit": audit, "s2fp": None, "dreams": None, "fp_cache": None}

    sub_path = os.path.join(work_s, "submission.csv")
    if not os.path.isfile(sub_path):
        audit["status"] = "missing_submission"
        _save_audit()
        return {"audit": audit, "s2fp": None, "dreams": None, "fp_cache": None}

    # Hyperparameters & hard safety guards
    lib_guard = float(c.get("lib_guard", 0.80))
    lock_top_k = max(5, int(c.get("lock_top_k", 5)))
    evict_start_idx = max(lock_top_k, int(c.get("evict_start_rank", 16)) - 1)  # 0-based index 15 = Rank 16
    max_pool_per_mol = int(c.get("max_pool_per_mol", 250))
    max_rescues = int(c.get("max_rescues", 4))
    ppm_offset = float(c.get("ppm_offset", 1.5))
    max_ppm = float(c.get("max_ppm", 10.0))
    z_floor = float(c.get("z_floor", 1.0))
    tail_gap = float(c.get("tail_gap", 0.50))
    allow_novel_formula = bool(c.get("allow_novel_formula", True))
    novel_formula_z_floor = float(c.get("novel_formula_z_floor", 1.75))
    novel_formula_max_ppm = float(c.get("novel_formula_max_ppm", 5.0))
    w_s_ll = float(c.get("w_s_ll", 0.40))
    w_s_cos = float(c.get("w_s_cos", 0.40))
    w_d_cos = float(c.get("w_d_cos", 0.20))
    w_fb_ll = float(c.get("w_fallback_s_ll", 0.60))
    w_fb_cos = float(c.get("w_fallback_s_cos", 0.40))
    apply_efix = bool(c.get("apply_timstof_pos_efix", True))
    canon_taut = bool(c.get("canonicalize_tautomer", True))
    p5_gen_cap = int(c.get("p5_gen_cap", 60))
    skip_weak_stratum = bool(c.get("skip_weak_stratum", False))
    weak_lib_tau = float(c.get("weak_lib_tau", 0.825))

    # Resolve checkpoints early before doing RDKit pool work
    if score_override is None:
        s2_ckpts = list(s2fp_ckpts) if s2fp_ckpts is not None else discover_spec2fp_checkpoints(model_dir)
        dr_ckpts = list(dreams_ckpts) if dreams_ckpts is not None else discover_dreams_checkpoints(model_dir)
        if not s2_ckpts:
            audit["status"] = "no_spec2fp_checkpoints"
            _save_audit()
            return {"audit": audit, "s2fp": None, "dreams": None, "fp_cache": None}
    else:
        s2_ckpts = []
        dr_ckpts = []

    sub_df = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    col = "smiles" if "smiles" in sub_df.columns else "predicted_smiles"
    audit["n_mols_total"] = int(len(sub_df))

    lib_max = _load_rescue_libmax(work_s, lib_max_override=lib_max_override)
    extlib_r1_hits = _detect_extlib_r1_hits(work_s)
    weak_stratum_mids: set[str] = set()
    if skip_weak_stratum and test_df is not None:
        try:
            pol_flags: dict[str, list[bool]] = collections.defaultdict(list)
            for r in test_df.itertuples(index=False):
                m_id = str(getattr(r, "molecule_id", ""))
                imode = str(getattr(r, "ionization_mode", "")).strip().lower()
                pol_flags[m_id].append(imode.startswith("pos"))
            for m_id, flags in pol_flags.items():
                if flags and all(flags) and (lib_max.get(m_id, 0.0) < weak_lib_tau) and (m_id not in extlib_r1_hits):
                    weak_stratum_mids.add(m_id)
        except Exception:
            weak_stratum_mids = set()
    query_masses = _compute_query_neutral_masses(test_df, apply_timstof_pos_efix=apply_efix)
    sources = _load_upstream_pool_sources(work_s)
    subset_set = set(str(m) for m in mids_subset) if mids_subset is not None else None

    RDLogger.DisableLog("rdApp.*")
    te = make_bounded_tautomer_enumerator(64, 64)
    chem_cache: dict[str, tuple[str | None, float | None, str | None]] = {}

    def _chem_info(smi: str) -> tuple[str | None, float | None, str | None]:
        hit = chem_cache.get(smi)
        if hit is not None:
            return hit
        if not isinstance(smi, str) or not smi or smi in _RESCUE_BAD_SMILES:
            chem_cache[smi] = (None, None, None)
            return (None, None, None)
        try:
            mol = Chem.MolFromSmiles(smi)
            if mol is None or mol.GetNumAtoms() == 0:
                chem_cache[smi] = (None, None, None)
                return (None, None, None)
            emass = float(Descriptors.ExactMolWt(mol))
            form = rdMolDescriptors.CalcMolFormula(mol)
            try:
                mc = Chem.Mol(mol)
                Chem.RemoveStereochemistry(mc)
                mc = te.Canonicalize(mc)
                ik14 = Chem.MolToInchiKey(mc)[:14] if mc is not None else Chem.MolToInchiKey(mol)[:14]
            except Exception:
                ik14 = Chem.MolToInchiKey(mol)[:14]
            val = (ik14 or None, emass, form or None)
        except Exception:
            val = (None, None, None)
        chem_cache[smi] = val
        return val

    # 1) Filter eligible molecules and build canonical-ik14 deduplicated wider pools
    top25_by_mid: dict[str, list[str]] = {}
    sep_by_mid: dict[str, str] = {}
    extra_tail_by_mid: dict[str, list[str]] = {}
    f_top_by_mid: dict[str, set[str]] = {}
    outsider_meta_by_mid: dict[str, list[dict[str, Any]]] = {}
    pool_by_mid: dict[str, list[str]] = {}

    for row in sub_df.itertuples(index=False):
        mid = str(row.molecule_id)
        if subset_set is not None and mid not in subset_set:
            continue
        raw_s = str(getattr(row, col))
        sep = ";" if ";" in raw_s else (" " if " " in raw_s else ";")
        toks = [t.strip() for t in re.split(r"[; ]+", raw_s) if t.strip()]
        if len(toks) < 25 or toks[0] in _RESCUE_BAD_SMILES:
            audit["n_mols_skipped_other"] += 1
            continue
        if lib_max.get(mid, 0.0) >= lib_guard:
            audit["n_mols_skipped_lib_guard"] += 1
            continue
        if mid in extlib_r1_hits:
            audit["n_mols_skipped_extlib"] += 1
            continue
        if skip_weak_stratum and mid in weak_stratum_mids:
            audit["n_mols_skipped_weak_stratum"] += 1
            continue

        L25 = toks[:25]
        seen_ik14: set[str] = set()
        seen_smi: set[str] = set(L25)
        f_top: set[str] = set()
        n_valid_top25 = 0
        for idx_s, s in enumerate(L25):
            ik14, _, form = _chem_info(s)
            if ik14 is not None:
                seen_ik14.add(ik14)
                n_valid_top25 += 1
            if idx_s < 3 and form:
                f_top.add(form)
        if n_valid_top25 < 5:
            audit["n_mols_skipped_other"] += 1
            continue

        m_query = query_masses.get(mid)
        raw_outs = _iter_raw_outsiders_for_mol(mid, sources, p5_gen_cap=p5_gen_cap)
        if not raw_outs:
            audit["n_mols_skipped_other"] += 1
            continue

        max_outsiders = max(0, max_pool_per_mol - len(L25))
        scan_cap = max(600, 3 * max_outsiders)
        same_f_outs: list[dict[str, Any]] = []
        other_f_outs: list[dict[str, Any]] = []

        for src_name, smi in raw_outs:
            if len(same_f_outs) + len(other_f_outs) >= scan_cap:
                break
            if smi in seen_smi or smi in _RESCUE_BAD_SMILES:
                continue
            ik14, emass, form = _chem_info(smi)
            if ik14 is None or emass is None or ik14 in seen_ik14:
                continue
            ppm_val: float | None = None
            if m_query is not None and m_query > 0.0:
                ppm_val = (emass - m_query) / m_query * 1e6
                if abs(ppm_val + ppm_offset) > max_ppm:
                    continue
            seen_ik14.add(ik14)
            seen_smi.add(smi)
            is_sf = bool(form and form in f_top)
            rec = {
                "smiles": smi,
                "ik14": ik14,
                "exact_mass": emass,
                "formula": form,
                "ppm": ppm_val,
                "source": src_name,
                "same_formula": is_sf,
            }
            if is_sf:
                same_f_outs.append(rec)
            else:
                other_f_outs.append(rec)

        # Prioritize same-formula isomers matching Ranks 1-3 before applying pool cap
        chosen_outs = (same_f_outs + other_f_outs)[:max_outsiders]
        if not chosen_outs:
            audit["n_mols_skipped_other"] += 1
            continue

        audit["n_mols_eligible"] += 1
        top25_by_mid[mid] = L25
        sep_by_mid[mid] = sep
        extra_tail_by_mid[mid] = toks[25:]
        f_top_by_mid[mid] = f_top
        outsider_meta_by_mid[mid] = chosen_outs
        pool_by_mid[mid] = L25 + [o["smiles"] for o in chosen_outs]

    if not pool_by_mid:
        audit["status"] = "no_eligible_molecules"
        _save_audit()
        return {"audit": audit, "s2fp": None, "dreams": None, "fp_cache": None}

    pool_sizes = [len(v) for v in pool_by_mid.values()]
    audit["pool_stats"] = {
        "min": int(min(pool_sizes)),
        "median": float(np.median(pool_sizes)),
        "max": int(max(pool_sizes)),
    }

    # 2) Jointly score (top-25 U wider pool) using shared 8,359-bit FP cache
    s2fp_res: dict[str, Any] | None = None
    dreams_res: dict[str, Any] | None = None
    fp_cache: dict[str, Any] | None = None

    if score_override is not None:
        s_ll_map = score_override.get("s_ll") or {}
        s_cos_map = score_override.get("s_cos") or {}
        d_cos_map = score_override.get("d_cos") or {}
        audit["scoring_mode"] = "override+dreams" if d_cos_map else "override_s2fp_only"
    else:
        all_pool_smis: list[str] = []
        for cs in pool_by_mid.values():
            all_pool_smis.extend(cs)
        fp_cache = featurize_candidates_8359(all_pool_smis, canonicalize_tautomer=canon_taut)
        s2fp_res = run_spec2fp_pro(
            test_df=test_df,
            cands_by_mid=pool_by_mid,
            ckpt_paths=s2_ckpts,
            device=device,
            apply_timstof_pos_efix=apply_efix,
            mask_domain_shortcuts=True,
            canonicalize_tautomer=canon_taut,
            fp_cache=fp_cache,
        )
        s_ll_map = s2fp_res["ll"]
        s_cos_map = s2fp_res["cos"]
        audit["s2fp_meta"] = s2fp_res["meta"]

        if dr_ckpts:
            dreams_res = run_dreams_fp_pro(
                test_df=test_df,
                cands_by_mid=pool_by_mid,
                ckpt_paths=dr_ckpts,
                device=device,
                apply_timstof_pos_efix=apply_efix,
                mask_domain_shortcuts=True,
                canonicalize_tautomer=canon_taut,
                fp_cache=fp_cache,
            )
            d_cos_map = dreams_res["d_cos"]
            audit["dreams_meta"] = dreams_res["meta"]
            audit["scoring_mode"] = "spec2fp+dreams"
        else:
            d_cos_map = {}
            audit["scoring_mode"] = "spec2fp_only"

    # 3) Apply precision-guarded rescue per eligible molecule
    rescued_lists: dict[str, list[str]] = {}
    sources_counter: collections.Counter[str] = collections.Counter()
    rescued_examples: list[dict[str, Any]] = []

    for mid, pool_smis in pool_by_mid.items():
        L25 = top25_by_mid[mid]
        outs = outsider_meta_by_mid[mid]
        d_sll = s_ll_map.get(mid) or {}
        d_scos = s_cos_map.get(mid) or {}
        d_dcos = d_cos_map.get(mid) or {}

        def _arr(d: Mapping[str, float | None]) -> np.ndarray:
            vals = []
            for s in pool_smis:
                v = d.get(s)
                if v is None:
                    vals.append(np.nan)
                else:
                    vf = float(v)
                    vals.append(vf if math.isfinite(vf) else np.nan)
            return np.array(vals, dtype=np.float64)

        a_sll = _arr(d_sll)
        a_scos = _arr(d_scos)
        a_dcos = _arr(d_dcos)

        if int(np.isfinite(a_sll).sum()) < 2 or int(np.isfinite(a_scos).sum()) < 2:
            continue

        z_sll = _zscore_np(a_sll)
        z_scos = _zscore_np(a_scos)
        has_dreams = int(np.isfinite(a_dcos).sum()) >= 2
        if has_dreams:
            z_dcos = _zscore_np(a_dcos)
            wt_sum = w_s_ll + w_s_cos + w_d_cos
            s_rescue = (w_s_ll * z_sll + w_s_cos * z_scos + w_d_cos * z_dcos) / max(wt_sum, 1e-9)
            valid_mask = np.isfinite(a_sll) & np.isfinite(a_scos) & np.isfinite(a_dcos)
        else:
            wt_sum = w_fb_ll + w_fb_cos
            s_rescue = (w_fb_ll * z_sll + w_fb_cos * z_scos) / max(wt_sum, 1e-9)
            valid_mask = np.isfinite(a_sll) & np.isfinite(a_scos)
        s_rescue = np.where(valid_mask, s_rescue, np.nan)

        tail_indices = list(range(evict_start_idx, len(L25)))
        tail_scores = [float(s_rescue[i]) for i in tail_indices if math.isfinite(float(s_rescue[i]))]
        tail_max = max(tail_scores) if tail_scores else -1e9
        min_req_score = max(z_floor, tail_max + tail_gap)

        eligible_outs: list[dict[str, Any]] = []
        for oi, rec in enumerate(outs):
            p_idx = len(L25) + oi
            sc = float(s_rescue[p_idx])
            if not math.isfinite(sc) or sc < min_req_score:
                continue
            if rec["same_formula"]:
                ok_formula = True
            else:
                ppm_ok = (rec["ppm"] is None) or (abs(float(rec["ppm"]) + ppm_offset) <= novel_formula_max_ppm)
                ok_formula = allow_novel_formula and (sc >= novel_formula_z_floor) and ppm_ok
            if not ok_formula:
                continue
            rec_copy = dict(rec)
            rec_copy["score"] = sc
            eligible_outs.append(rec_copy)

        if not eligible_outs:
            continue

        # Prioritize same-formula isomers matching Ranks 1-3, then highest S_rescue
        eligible_outs.sort(key=lambda r: (0 if r["same_formula"] else 1, -r["score"]))
        selected = eligible_outs[:max_rescues]

        # Evict lowest-scoring tail slots strictly within Ranks 16-25 (indices 15..24)
        tail_sorted_asc = sorted(
            tail_indices,
            key=lambda idx: (float(s_rescue[idx]) if math.isfinite(float(s_rescue[idx])) else -1e9, -idx),
        )
        evict_slots: list[int] = []
        accepted: list[dict[str, Any]] = []
        for cand_rec, slot_idx in zip(selected, tail_sorted_asc):
            slot_sc = float(s_rescue[slot_idx])
            if (not math.isfinite(slot_sc)) or (cand_rec["score"] >= slot_sc + 0.25):
                evict_slots.append(slot_idx)
                accepted.append(cand_rec)

        if not accepted:
            continue

        evict_set = set(evict_slots)
        surviving_tail = [L25[i] for i in tail_indices if i not in evict_set]
        accepted_sorted = sorted(accepted, key=lambda r: -r["score"])
        new_L25 = list(L25[:evict_start_idx]) + surviving_tail + [r["smiles"] for r in accepted_sorted]

        # Strict post-rescue invariants
        assert len(new_L25) == len(L25) == 25, f"length invariant violated for {mid}"
        assert new_L25[:lock_top_k] == L25[:lock_top_k], f"top-{lock_top_k} lock violated for {mid}"
        assert new_L25[:evict_start_idx] == L25[:evict_start_idx], f"top-{evict_start_idx} lock violated for {mid}"
        surviving_ik14s = {_chem_info(s)[0] for s in (L25[:evict_start_idx] + surviving_tail) if _chem_info(s)[0]}
        rescued_ik14s = [r["ik14"] for r in accepted_sorted]
        assert len(set(rescued_ik14s)) == len(rescued_ik14s), f"duplicate rescued ik14 for {mid}"
        assert surviving_ik14s.isdisjoint(rescued_ik14s), f"rescued ik14 collides with existing top-25 for {mid}"

        rescued_lists[mid] = new_L25
        audit["n_mols_rescued"] += 1
        audit["n_cands_rescued"] += len(accepted_sorted)
        for r in accepted_sorted:
            sources_counter[r["source"]] += 1
            if r["same_formula"]:
                audit["n_same_formula_rescued"] += 1
            else:
                audit["n_novel_formula_rescued"] += 1
        if len(rescued_examples) < 20:
            rescued_examples.append({
                "mid": mid,
                "n_rescued": len(accepted_sorted),
                "sources": [r["source"] for r in accepted_sorted],
                "max_z": round(max(r["score"] for r in accepted_sorted), 4),
                "tail_max_z": round(tail_max, 4),
                "same_formula_count": sum(1 for r in accepted_sorted if r["same_formula"]),
            })

    audit["sources_breakdown"] = dict(sources_counter)
    audit["rescued_examples"] = rescued_examples

    if not rescued_lists:
        audit["status"] = "no_rescues"
        _save_audit()
        return {"audit": audit, "s2fp": s2fp_res, "dreams": dreams_res, "fp_cache": fp_cache}

    # 4) Atomically update submission.csv (NEVER touch submission_pre_overlay.csv!)
    new_col: list[str] = []
    for row in sub_df.itertuples(index=False):
        mid = str(row.molecule_id)
        cur_s = str(getattr(row, col))
        if mid in rescued_lists:
            sep = sep_by_mid[mid]
            new_col.append(sep.join(rescued_lists[mid] + extra_tail_by_mid[mid]))
        else:
            new_col.append(cur_s)

    out_df = sub_df.copy()
    out_df[col] = new_col
    assert len(out_df) == len(sub_df) and (out_df["molecule_id"].values == sub_df["molecule_id"].values).all()

    if not dry_run:
        backup_path = os.path.join(work_s, "submission_pre_ace_rescue.csv")
        shutil.copyfile(sub_path, backup_path)
        tmp_path = os.path.join(work_s, "submission.ace_rescue_tmp.csv")
        out_df.to_csv(tmp_path, index=False)
        assert pd.read_csv(tmp_path, dtype=str, keep_default_na=False).equals(out_df)
        os.replace(tmp_path, sub_path)
        audit["status"] = "applied"
    else:
        audit["status"] = "dry_run"

    _save_audit()
    return {
        "audit": audit,
        "s2fp": s2fp_res,
        "dreams": dreams_res,
        "fp_cache": fp_cache,
        "out_df": out_df,
    }


# ==============================================================================
# Subprocess CLI Entrypoint (for isolated GLACIER-PosNeg / ICEBERG-PosNeg / FIORA-PosNeg execution)
# ==============================================================================
def _cli_main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Team Ace Standalone Inference Worker")
    ap.add_argument("--mode", choices=["glacier", "iceberg", "fiora"], required=True)
    ap.add_argument("--gl-pkg", default="")
    ap.add_argument("--ice-pkg", default="")
    ap.add_argument("--inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--budget", type=float, default=1200.0)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--chunk-jobs", type=int, default=500)
    ap.add_argument("--chunk-mols", type=int, default=40)
    ap.add_argument("--avg-mode", default="score")
    ap.add_argument("--max-nodes", type=int, default=100)
    ap.add_argument("--w-ent", type=float, default=0.70)
    ap.add_argument("--w-cos", type=float, default=0.30)
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)

    if a.mode == "glacier":
        items = json.load(open(a.inp, encoding="utf-8"))
        run_glacier_posneg_worker(
            gl_pkg=a.gl_pkg,
            ckpt_paths=a.ckpts,
            items=items,
            out_json=a.out,
            device=a.device,
            budget_s=a.budget,
            bs_max=a.bs,
            chunk_jobs=a.chunk_jobs,
            quiet=a.quiet,
        )
    elif a.mode == "iceberg":
        items = json.load(open(a.inp, encoding="utf-8"))
        run_iceberg_posneg_worker(
            ice_pkg=a.ice_pkg,
            ckpt_paths=a.ckpts,
            items=items,
            out_json=a.out,
            device=a.device,
            budget_s=a.budget,
            bs_max=a.bs,
            max_nodes=a.max_nodes,
            chunk_jobs=a.chunk_jobs,
            w_ent=a.w_ent,
            w_cos=a.w_cos,
            quiet=a.quiet,
        )
    elif a.mode == "fiora":
        items = json.load(open(a.inp, encoding="utf-8"))
        run_fiora_posneg_worker(
            ckpt_paths=a.ckpts,
            items=items,
            out_json=a.out,
            device=a.device,
            budget_s=a.budget,
            bs_max=a.bs,
            chunk_mols=a.chunk_mols,
            avg_mode=a.avg_mode,
            quiet=a.quiet,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
