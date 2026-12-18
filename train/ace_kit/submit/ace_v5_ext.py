"""Team Ace v5 Extensions: 10,226-bit Inverse-FP (Spec2FP-10226 & UltraMS-10226),
ExtLib-Mega-Clean Two-Band Gate, and Mass-Aware (>550 Da) Safety Routing.

Standalone pure-PyTorch + NumPy/RDKit module (zero external repo deps at Kaggle runtime).
Implements Red-Team Audit Fixes #1, #2, #3, #4:
  - Audit Fix #1: Hard-mask inst_id=0, base_peak_log=-1.0 for ALL inverse-FP models
    (applied strictly AFTER positive timsTOF -0.00054858 Da electron-mass fix).
  - Audit Fix #3: Calibrated b @ z offsets (Spec2FP-10226 z+1.50, UltraMS-10226 z+1.25).
  - Audit Fix #4: High-mass (>550 Da) safety — pure calibrated b @ z (zero COS noise)
    and GLACIER-PosNeg + FIORA-PosNeg forward anchoring (IsomerCross truncates >64 atoms,
    ICEBERG drops >100 atoms).
  - ExtLib-Mega-Clean Two-Band Gate: Band 1 (ent >= 0.92, K >= 5) eligible for direct Rank-1;
    Band 2 (0.75 <= ent < 0.92, K >= 4) injected into candidate pool ONLY for 4-paradigm
    physics adjudication (NEVER blind Rank-1).
  - Strict 1-fold-at-a-time loading with del model; gc.collect(); torch.cuda.empty_cache()
    to stay comfortably under Kaggle's 29 GB system RAM and 15 GB T4 VRAM limits.
"""

from __future__ import annotations

import gc
import hashlib
import math
import os
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from numba import njit as _numba_njit
except Exception:  # pragma: no cover
    def _numba_njit(*args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return lambda fn: fn

import ace_infer as _ai

FP_10226_BITS = 10226
FP_10226_BYTES = 1279
FP_10226_BITORDER = "big"
FP_10226_SHA256 = "c3869e86449d6fed6e79e9655f8a7d35bd55c3138ecddfc1dae5072627e78677"

SPEC2FP_10226_DEFAULT_OFFSET = 1.50
ULTRAMS_10226_DEFAULT_OFFSET = 1.25
HIGH_MASS_THRESHOLD_DA = 550.0
ICX_HEAVY_ATOM_CAP = 64
ICE_HEAVY_ATOM_CAP = 100

EXTLIB_BAND1_ENT = 0.92
EXTLIB_BAND1_MIN_K = 5
EXTLIB_BAND2_ENT_LO = 0.75
EXTLIB_BAND2_MIN_K = 4

_ELECTRON_MASS = 0.000548579909
_FP_BITS_CACHE: np.ndarray | None = None
_RDKIT_GENS_10226: dict[str, Any] | None = None


def _release_torch(model: Any = None) -> None:
    if model is not None:
        del model
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass


# ==============================================================================
# 1. Exact 10,226-bit Fingerprint Specification & Shared Candidate Cache
# ==============================================================================
def load_fp_bits_10226(
    fp_bits_path: str | Path | None = None,
    model_dir: str | Path = _ai.DEFAULT_MODEL_DIR,
    verify_sha256: bool = True,
) -> np.ndarray:
    global _FP_BITS_CACHE
    if fp_bits_path is None and _FP_BITS_CACHE is not None:
        return _FP_BITS_CACHE
    path = Path(fp_bits_path) if fp_bits_path is not None else Path(_ai.discover_fp_bits_10226(model_dir))
    if not path.is_file():
        raise FileNotFoundError(f"Missing 10,226-bit fp_bits.npy at {path}")
    if verify_sha256:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != FP_10226_SHA256:
            raise ValueError(f"fp_bits.npy SHA-256 mismatch: expected {FP_10226_SHA256}, got {digest}")
    bits = np.load(path).astype(np.int32, copy=False)
    if bits.shape != (FP_10226_BITS,) or not np.all(np.diff(bits) > 0):
        raise ValueError(f"Invalid fp_bits.npy shape/order: {bits.shape}")
    if fp_bits_path is None:
        _FP_BITS_CACHE = bits
    return bits


def _get_rdkit_gens_10226() -> dict[str, Any]:
    global _RDKIT_GENS_10226
    if _RDKIT_GENS_10226 is None:
        from rdkit import RDLogger
        from rdkit.Chem import rdFingerprintGenerator as g

        RDLogger.DisableLog("rdApp.*")
        _RDKIT_GENS_10226 = {
            "ecfp4": g.GetMorganGenerator(radius=2, fpSize=4096),
            "ecfp6": g.GetMorganGenerator(radius=3, fpSize=4096),
            "fcfp4": g.GetMorganGenerator(
                radius=2, fpSize=2048, atomInvariantsGenerator=g.GetMorganFeatureAtomInvGen()
            ),
            "rdk6": g.GetRDKitFPGenerator(fpSize=2048, maxPath=6),
            "ap": g.GetAtomPairGenerator(fpSize=2048),
            "tt": g.GetTopologicalTorsionGenerator(fpSize=2048),
        }
    return _RDKIT_GENS_10226


def featurize_candidates_10226(
    smiles_list: Sequence[str],
    fp_bits: np.ndarray | None = None,
    model_dir: str | Path = _ai.DEFAULT_MODEL_DIR,
) -> dict[str, Any]:
    """Compute packed (U, 1279) big-endian 10,226-bit FPs + mass + 27-d formula + heavy atom counts.

    Exact byte-for-byte match to fp_10226_spec.py / PubChem 105.9M / VT0 / v2-pool.
    Note: does NOT run TautomerEnumerator before fingerprinting (exact parity with fp_10226_spec.py).
    """
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, MACCSkeys, rdMolDescriptors

    RDLogger.DisableLog("rdApp.*")
    bits = load_fp_bits_10226(model_dir=model_dir) if fp_bits is None else fp_bits
    gens = _get_rdkit_gens_10226()

    uniq_smis: list[str] = []
    smi_to_u: dict[str, int] = {}
    for s in smiles_list:
        if s not in smi_to_u:
            smi_to_u[s] = len(uniq_smis)
            uniq_smis.append(s)

    U = len(uniq_smis)
    fp_packed = np.zeros((U, FP_10226_BYTES), dtype=np.uint8)
    exact_mass = np.zeros(U, dtype=np.float32)
    heavy_atoms = np.zeros(U, dtype=np.int32)
    formulas: list[str | None] = [None] * U
    valid = np.zeros(U, dtype=bool)

    for i, smi in enumerate(uniq_smis):
        if not isinstance(smi, str) or not smi:
            continue
        try:
            mol = Chem.MolFromSmiles(smi)
            if mol is None or mol.GetNumAtoms() == 0:
                continue
            parts = [
                gens[nm].GetFingerprintAsNumPy(mol).astype(np.uint8)
                for nm in ("ecfp4", "ecfp6", "fcfp4", "rdk6", "ap", "tt")
            ]
            parts.append(np.array(list(MACCSkeys.GenMACCSKeys(mol)), dtype=np.uint8))
            raw = np.concatenate(parts)
            sel = raw[bits]
            fp_packed[i] = np.packbits(sel, bitorder=FP_10226_BITORDER)
            exact_mass[i] = float(Descriptors.ExactMolWt(mol))
            heavy_atoms[i] = int(mol.GetNumHeavyAtoms())
            formulas[i] = rdMolDescriptors.CalcMolFormula(mol)
            valid[i] = True
        except Exception:
            continue

    formula_feat = _ai.featurize_formulas(formulas)
    return {
        "uniq_smis": uniq_smis,
        "smi_to_u": smi_to_u,
        "fp_packed": fp_packed,
        "exact_mass": exact_mass,
        "heavy_atoms": heavy_atoms,
        "formula_feat": formula_feat,
        "valid": valid,
    }


def _ensure_fp10226_cache(
    cands_by_mid: Mapping[str, Sequence[str]],
    valid_mids: Sequence[str],
    fp10226_cache: dict[str, Any] | None,
    model_dir: str | Path = _ai.DEFAULT_MODEL_DIR,
    fp_bits: np.ndarray | None = None,
) -> tuple[dict[str, Any], float]:
    t0 = time.time()
    wanted: list[str] = []
    for mid in valid_mids:
        wanted.extend(cands_by_mid.get(mid) or ())
    if fp10226_cache is not None and "smi_to_u" in fp10226_cache:
        s2u = fp10226_cache["smi_to_u"]
        missing = [s for s in wanted if s not in s2u]
        if not missing:
            return fp10226_cache, 0.0
        extra = featurize_candidates_10226(missing, fp_bits=fp_bits, model_dir=model_dir)
        base_u = len(fp10226_cache["uniq_smis"])
        merged_smis = list(fp10226_cache["uniq_smis"]) + list(extra["uniq_smis"])
        merged_s2u = dict(s2u)
        for s, idx in extra["smi_to_u"].items():
            merged_s2u[s] = base_u + idx
        merged = {
            "uniq_smis": merged_smis,
            "smi_to_u": merged_s2u,
            "fp_packed": np.concatenate([fp10226_cache["fp_packed"], extra["fp_packed"]], axis=0),
            "exact_mass": np.concatenate([fp10226_cache["exact_mass"], extra["exact_mass"]], axis=0),
            "heavy_atoms": np.concatenate([fp10226_cache["heavy_atoms"], extra["heavy_atoms"]], axis=0),
            "formula_feat": np.concatenate([fp10226_cache["formula_feat"], extra["formula_feat"]], axis=0),
            "valid": np.concatenate([fp10226_cache["valid"], extra["valid"]], axis=0),
        }
        return merged, time.time() - t0
    return featurize_candidates_10226(wanted, fp_bits=fp_bits, model_dir=model_dir), time.time() - t0


class GPUFP10226Unpacker(nn.Module):
    """Unpack (B, 1279) uint8 big-endian packed FPs -> (B, 10226) float32."""

    def __init__(self) -> None:
        super().__init__()
        shifts = torch.tensor([7, 6, 5, 4, 3, 2, 1, 0], dtype=torch.uint8)
        self.register_buffer("shifts", shifts, persistent=False)

    def forward(self, packed: torch.Tensor) -> torch.Tensor:
        bits = ((packed.unsqueeze(-1) >> self.shifts) & 1).reshape(packed.shape[0], -1)
        return bits[:, :FP_10226_BITS].float()


class MolEncoder10226(nn.Module):
    """Molecule encoder: (10,226-bit FP + exact_mass + 27-d formula) -> L2-normalized 512-d."""

    def __init__(self, d_hidden: int = 1024, d_out: int = 512, dropout: float = 0.10) -> None:
        super().__init__()
        self.mass_enc = _ai.ExactMassFourierEncoder()
        in_dim = FP_10226_BITS + self.mass_enc.out_dim + 2 + _ai.FORMULA_DIM  # 10337
        self.in_proj = nn.Linear(in_dim, d_hidden)
        self.in_norm = _ai.RMSNorm(d_hidden)
        self.drop = nn.Dropout(dropout)
        self.res_norm = _ai.RMSNorm(d_hidden)
        self.res_fc1 = nn.Linear(d_hidden, d_hidden)
        self.res_fc2 = nn.Linear(d_hidden, d_hidden)
        self.out_norm = _ai.RMSNorm(d_hidden)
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


# ==============================================================================
# 2. Spec2FP-10226 Model & Inference (Calibrated z + 1.50, inst_id=0, bpi=-1.0)
# ==============================================================================
class Spec2FP10226(nn.Module):
    """Exact inference architecture matching train_spec2fp_10226.py (strict=True)."""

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
        mask_domain_shortcuts: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.adduct_vocab_size = adduct_vocab_size
        self.mask_domain_shortcuts = mask_domain_shortcuts
        self.fourier = _ai.ExactMassFourierEncoder()

        if adduct_mult is None:
            adduct_mult, adduct_off, adduct_chg, _ = _ai.build_adduct_tables_inline()
        self.register_buffer("adduct_mult", torch.tensor(adduct_mult, dtype=torch.float32))
        self.register_buffer("adduct_off", torch.tensor(adduct_off, dtype=torch.float32))
        self.register_buffer("adduct_chg", torch.tensor(adduct_chg, dtype=torch.float32))

        self.rank_emb = nn.Embedding(_ai.MAX_PEAKS + 1, 32)
        self.adduct_emb = nn.Embedding(adduct_vocab_size + 1, 64)
        self.polarity_emb = nn.Embedding(2, 32)
        self.inst_emb = nn.Embedding(5, 32)

        peak_in_dim = self.fourier.out_dim * 2 + 10 + 32
        self.peak_proj = nn.Sequential(
            nn.Linear(peak_in_dim, d_model),
            _ai.RMSNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        cls_in_dim = self.fourier.out_dim * 2 + 64 + 32 + 32 + 11
        self.cls_proj = nn.Sequential(
            nn.Linear(cls_in_dim, d_model),
            _ai.RMSNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.cls_bias = nn.Parameter(torch.zeros(1, 1, d_model))
        self.peak_meta_bias = nn.Linear(64 + 32 + 32 + 11, d_model, bias=False)

        self.spec_blocks = nn.ModuleList(
            [_ai.TransformerBlock(d_model, n_heads, d_ff, dropout=dropout) for _ in range(n_spec_layers)]
        )
        self.spec_norm = _ai.RMSNorm(d_model)
        self.spec_pool = _ai.AttentionPool(d_model)
        self.spec_out_proj = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            _ai.RMSNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
            _ai.RMSNorm(d_model),
        )

        self.mol_cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.bag_meta_proj = nn.Linear(64 + 32 + 32 + 11, d_model)
        self.mol_blocks = nn.ModuleList(
            [_ai.TransformerBlock(d_model, n_heads, d_ff, dropout=dropout) for _ in range(n_mol_layers)]
        )
        self.mol_norm = _ai.RMSNorm(d_model)
        self.mol_pool = _ai.AttentionPool(d_model)
        self.mol_out_proj = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            _ai.RMSNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
            _ai.RMSNorm(d_model),
        )

        self.fp_head = nn.Linear(d_model, FP_10226_BITS)
        self.spec_contrast_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.mol_encoder = MolEncoder10226(d_hidden=1024, d_out=d_model, dropout=0.10)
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
        implied_mass = (
            (precursor_mz.float() * self.adduct_chg[aid_clamped] - self.adduct_off[aid_clamped])
            / self.adduct_mult[aid_clamped]
        ).clamp(min=10.0, max=3000.0)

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
        ranks = ranks.masked_fill(~peak_valid, _ai.MAX_PEAKS)
        rank_e = self.rank_emb(ranks)

        peak_scalars = torch.stack(
            [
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
            ],
            dim=-1,
        )
        peak_feat = torch.cat([mz_fourier, nl_fourier, peak_scalars, rank_e], dim=-1)

        add_e = self.adduct_emb(aid_clamped)
        pol_e = self.polarity_emb(polarity.long().clamp(0, 1))

        # Audit Fix #1: Hard-mask inst_id=0 and base_peak_log=-1.0
        if self.mask_domain_shortcuts:
            inst_idx = torch.zeros_like(inst_id, dtype=torch.long)
            bpi_f = torch.full_like(base_peak_log.float(), -1.0)
        else:
            inst_idx = inst_id.long().clamp(0, 4)
            bpi_f = base_peak_log.float()
        inst_e = self.inst_emb(inst_idx)

        ce_f = ce_ev.float()
        ce_miss = (ce_f < 0.0).float()
        ce_norm = torch.where(ce_f >= 0.0, ce_f.clamp(0.0, 150.0) / 100.0, torch.zeros_like(ce_f))
        cemin_f = ce_min.float()
        cemin_norm = torch.where(cemin_f >= 0.0, cemin_f.clamp(0.0, 150.0) / 100.0, torch.zeros_like(cemin_f))
        cemax_f = ce_max.float()
        cemax_norm = torch.where(cemax_f >= 0.0, cemax_f.clamp(0.0, 150.0) / 100.0, torch.zeros_like(cemax_f))
        bpi_miss = (bpi_f < 0.0).float()
        bpi_norm = torch.where(bpi_f >= 0.0, bpi_f.clamp(0.0, 25.0) / 20.0, torch.zeros_like(bpi_f))
        npk_norm = torch.log1p(n_peaks.float()) / math.log(_ai.MAX_PEAKS + 1.0)

        meta_scalars = torch.stack(
            [
                ce_miss, ce_norm, cemin_norm, cemax_norm, ce_is_merged.float(),
                bpi_miss, bpi_norm, npk_norm, precursor_mz.float() / 1000.0,
                implied_mass / 1000.0, (implied_mass - torch.round(implied_mass)) * 2.0,
            ],
            dim=-1,
        )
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
        z_s = self.spec_out_proj(torch.cat([x[:, 0, :], self.spec_pool(x[:, 1:, :], peak_valid)], dim=-1))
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
        return self.mol_out_proj(torch.cat([x[:, 0, :], self.mol_pool(x[:, 1:, :], bag_valid)], dim=-1))

    def forward_spectra_to_mol(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
        self, fp_bits: torch.Tensor, exact_mass: torch.Tensor, formula_feat: torch.Tensor
    ) -> torch.Tensor:
        return self.mol_encoder(fp_bits, exact_mass, formula_feat)


def load_spec2fp_10226_checkpoint(
    ckpt_path: str,
    device: torch.device,
    mask_domain_shortcuts: bool = True,
) -> Spec2FP10226:
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = payload["state_dict"] if isinstance(payload, dict) and "state_dict" in payload else payload
    cfg = payload.get("config", {}) if isinstance(payload, dict) else {}
    adduct_mult, adduct_off, adduct_chg, n_add = _ai.build_adduct_tables_inline()
    model = Spec2FP10226(
        adduct_vocab_size=int(cfg.get("adduct_vocab_size", n_add)),
        adduct_mult=adduct_mult,
        adduct_off=adduct_off,
        adduct_chg=adduct_chg,
        d_model=int(cfg.get("d_model", 512)),
        n_heads=int(cfg.get("n_heads", 8)),
        d_ff=int(cfg.get("d_ff", 1536)),
        n_spec_layers=int(cfg.get("n_spec_layers", 8)),
        n_mol_layers=int(cfg.get("n_mol_layers", 2)),
        dropout=0.0,
        mask_domain_shortcuts=bool(mask_domain_shortcuts),
    )
    clean_sd = {k: (v.float() if torch.is_floating_point(v) else v) for k, v in sd.items()}
    model.load_state_dict(clean_sd, strict=True)
    model.to(device).eval()
    return model


# ==============================================================================
# 3. UltraMS-10226 Pure-PyTorch Backbone + Model (1-Fold-at-a-Time RAM Safe)
# ==============================================================================
class _SoftCodebookLookup(nn.Module):
    def __init__(self, num_codes: int, d_out: int, val_min: float = 0.0, val_max: float = 1.0,
                 alpha_init: float = 0.1, circular: bool = False) -> None:
        super().__init__()
        self.circular = circular
        self.val_range = float(val_max - val_min)
        self.codebook = nn.Embedding(num_codes, d_out)
        self.register_buffer("centers", torch.linspace(val_min, val_max, num_codes, dtype=torch.float32))
        self.alpha = nn.Parameter(torch.full((num_codes,), alpha_init, dtype=torch.float32))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        orig_dtype = values.dtype
        v = values.float()
        diff = v.unsqueeze(-1) - self.centers.float()
        if self.circular:
            abs_diff = diff.abs()
            diff = torch.minimum(abs_diff, self.val_range - abs_diff)
        weights = torch.softmax(-diff.pow(2) / (self.alpha.float().abs() + 1e-6), dim=-1)
        out = weights @ self.codebook.weight.float()
        return out.to(orig_dtype)


class _MultiResMzCodebook(nn.Module):
    def __init__(self, d_out: int = 512, mz_max: float = 2000.0, coarse_num: int = 2000) -> None:
        super().__init__()
        d_each = d_out // 4
        d_last = d_out - 3 * d_each
        self.level0 = _SoftCodebookLookup(200, d_each, 0.0, mz_max, 100.0, circular=False)
        self.level1 = _SoftCodebookLookup(coarse_num, d_each, 0.0, mz_max, 1.0, circular=False)
        self.level2 = _SoftCodebookLookup(200, d_each, 0.0, 1.0, 0.01, circular=True)
        self.level3 = _SoftCodebookLookup(200, d_last, 0.0, 0.1, 0.001, circular=True)

    def forward(self, mz: torch.Tensor) -> torch.Tensor:
        mz_f = mz.float()
        return torch.cat(
            (
                self.level0(mz_f),
                self.level1(mz_f),
                self.level2(torch.fmod(mz_f.abs(), 1.0)),
                self.level3(torch.fmod(mz_f.abs(), 0.1)),
            ),
            dim=-1,
        ).to(mz.dtype)


class _CodebookIntEmb(nn.Module):
    def __init__(self, d_out: int = 512, num_codes: int = 100) -> None:
        super().__init__()
        self.lookup = _SoftCodebookLookup(num_codes, d_out, 0.0, 1.0, 0.1, circular=False)

    def forward(self, intensity: torch.Tensor) -> torch.Tensor:
        return self.lookup(intensity)


class _CodebookPeakEncoder(nn.Module):
    def __init__(self, d_model: int = 1024, mz_dim: int = 512, int_dim: int = 512,
                 int_num_codes: int = 100, mz_max: float = 2000.0, coarse_num: int = 2000) -> None:
        super().__init__()
        self.mz_codebook = _MultiResMzCodebook(mz_dim, mz_max=mz_max, coarse_num=coarse_num)
        self.int_codebook = _CodebookIntEmb(int_dim, int_num_codes)
        self.mz_type_emb = nn.Parameter(torch.zeros(mz_dim))
        self.int_type_emb = nn.Parameter(torch.zeros(int_dim))
        self.proj = nn.Linear(mz_dim + int_dim, d_model)

    def forward(self, peaks: torch.Tensor) -> torch.Tensor:
        mz = self.mz_codebook(peaks[..., 0]) + self.mz_type_emb.to(peaks.dtype)
        it = self.int_codebook(peaks[..., 1]) + self.int_type_emb.to(peaks.dtype)
        return self.proj(torch.cat((mz, it), dim=-1))


class _PureBertEmbeddings(nn.Module):
    def __init__(self, hidden_size: int = 1024, max_position_embeddings: int = 152,
                 type_vocab_size: int = 2, layer_norm_eps: float = 1e-6, dropout: float = 0.0) -> None:
        super().__init__()
        self.position_embeddings = nn.Embedding(max_position_embeddings, hidden_size)
        self.token_type_embeddings = nn.Embedding(type_vocab_size, hidden_size)
        self.LayerNorm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.dropout = nn.Dropout(dropout)

    def forward(self, inputs_embeds: torch.Tensor) -> torch.Tensor:
        pos_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device).unsqueeze(0)
        tok_type = self.token_type_embeddings.weight[0].view(1, 1, -1).to(inputs_embeds.dtype)
        return self.dropout(self.LayerNorm(inputs_embeds + self.position_embeddings(pos_ids).to(inputs_embeds.dtype) + tok_type))


class _PureBertSelfAttention(nn.Module):
    def __init__(self, hidden_size: int = 1024, num_heads: int = 16) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)

    def forward(self, hidden_states: torch.Tensor, attn_mask: torch.Tensor | None) -> torch.Tensor:
        bs, sl, dim = hidden_states.shape
        q = self.query(hidden_states).view(bs, sl, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.key(hidden_states).view(bs, sl, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.value(hidden_states).view(bs, sl, self.num_heads, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=0.0, is_causal=False)
        return y.transpose(1, 2).contiguous().view(bs, sl, dim)


class _PureBertSelfOutput(nn.Module):
    def __init__(self, hidden_size: int = 1024, layer_norm_eps: float = 1e-6, dropout: float = 0.0) -> None:
        super().__init__()
        self.dense = nn.Linear(hidden_size, hidden_size)
        self.LayerNorm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.dropout = nn.Dropout(dropout)

    def forward(self, hidden_states: torch.Tensor, input_tensor: torch.Tensor) -> torch.Tensor:
        return self.LayerNorm(self.dropout(self.dense(hidden_states)) + input_tensor)


class _PureBertAttention(nn.Module):
    def __init__(self, hidden_size: int = 1024, num_heads: int = 16, layer_norm_eps: float = 1e-6, dropout: float = 0.0) -> None:
        super().__init__()
        self.self = _PureBertSelfAttention(hidden_size, num_heads)
        self.output = _PureBertSelfOutput(hidden_size, layer_norm_eps, dropout)

    def forward(self, hidden_states: torch.Tensor, attn_mask: torch.Tensor | None) -> torch.Tensor:
        return self.output(self.self(hidden_states, attn_mask), hidden_states)


class _PureBertIntermediate(nn.Module):
    def __init__(self, hidden_size: int = 1024, intermediate_size: int = 4096) -> None:
        super().__init__()
        self.dense = nn.Linear(hidden_size, intermediate_size)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.dense(hidden_states), approximate="none")


class _PureBertOutput(nn.Module):
    def __init__(self, hidden_size: int = 1024, intermediate_size: int = 4096, layer_norm_eps: float = 1e-6, dropout: float = 0.0) -> None:
        super().__init__()
        self.dense = nn.Linear(intermediate_size, hidden_size)
        self.LayerNorm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.dropout = nn.Dropout(dropout)

    def forward(self, hidden_states: torch.Tensor, input_tensor: torch.Tensor) -> torch.Tensor:
        return self.LayerNorm(self.dropout(self.dense(hidden_states)) + input_tensor)


class _PureBertLayer(nn.Module):
    def __init__(self, hidden_size: int = 1024, num_heads: int = 16, intermediate_size: int = 4096,
                 layer_norm_eps: float = 1e-6, dropout: float = 0.0) -> None:
        super().__init__()
        self.attention = _PureBertAttention(hidden_size, num_heads, layer_norm_eps, dropout)
        self.intermediate = _PureBertIntermediate(hidden_size, intermediate_size)
        self.output = _PureBertOutput(hidden_size, intermediate_size, layer_norm_eps, dropout)

    def forward(self, hidden_states: torch.Tensor, attn_mask: torch.Tensor | None) -> torch.Tensor:
        a = self.attention(hidden_states, attn_mask)
        return self.output(self.intermediate(a), a)


class _PureBertEncoder(nn.Module):
    def __init__(self, num_layers: int = 16, hidden_size: int = 1024, num_heads: int = 16,
                 intermediate_size: int = 4096, layer_norm_eps: float = 1e-6, dropout: float = 0.0) -> None:
        super().__init__()
        self.layer = nn.ModuleList(
            [_PureBertLayer(hidden_size, num_heads, intermediate_size, layer_norm_eps, dropout) for _ in range(num_layers)]
        )

    def forward(self, hidden_states: torch.Tensor, attn_mask: torch.Tensor | None) -> torch.Tensor:
        x = hidden_states
        for blk in self.layer:
            x = blk(x, attn_mask)
        return x


class _PureBertModel(nn.Module):
    def __init__(self, num_layers: int = 16, hidden_size: int = 1024, num_heads: int = 16,
                 intermediate_size: int = 4096, max_position_embeddings: int = 152,
                 layer_norm_eps: float = 1e-6, dropout: float = 0.0) -> None:
        super().__init__()
        self.embeddings = _PureBertEmbeddings(hidden_size, max_position_embeddings, 2, layer_norm_eps, dropout)
        self.encoder = _PureBertEncoder(num_layers, hidden_size, num_heads, intermediate_size, layer_norm_eps, dropout)

    def forward(self, inputs_embeds: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        x = self.embeddings(inputs_embeds)
        sdpa_mask = attention_mask.bool().unsqueeze(1).unsqueeze(2)
        return self.encoder(x, sdpa_mask)


class UltraMSBackbone(nn.Module):
    """Exact pure-PyTorch 203.30M-param UltraMS backbone (matches train_ultrams_fp.py)."""

    def __init__(self, d_model: int = 1024, num_heads: int = 16, num_layers: int = 16,
                 dim_feedforward: int = 4096, max_peaks_pos: int = 150, dropout: float = 0.0) -> None:
        super().__init__()
        self.d_model = d_model
        self.max_seq_len = max_peaks_pos + 2
        self.peak_encoder = _CodebookPeakEncoder(d_model=d_model, mz_dim=512, int_dim=512)
        self.cls_emb = nn.Parameter(torch.zeros(1, 1, d_model))
        self.precursor_type_emb = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_emb = nn.Embedding(self.max_seq_len, d_model)
        self.dropout = nn.Dropout(dropout)
        self.encoder = _PureBertModel(num_layers, d_model, num_heads, dim_feedforward, self.max_seq_len, 1e-6, dropout)

    def forward(
        self,
        spectra: torch.Tensor,
        attention_mask: torch.Tensor,
        precursor_mz: torch.Tensor,
        meta_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bs = spectra.shape[0]
        peak_emb = self.peak_encoder(spectra)
        cls_emb = self.cls_emb.expand(bs, 1, -1).to(peak_emb.dtype)
        prec_in = torch.stack((precursor_mz.float(), torch.full_like(precursor_mz.float(), 1.1)), dim=-1).unsqueeze(1)
        prec_emb = self.peak_encoder(prec_in).to(peak_emb.dtype) + self.precursor_type_emb.to(peak_emb.dtype)
        if meta_bias is not None:
            mb = meta_bias.unsqueeze(1).to(peak_emb.dtype)
            cls_emb = cls_emb + mb
            prec_emb = prec_emb + mb
        emb = torch.cat((cls_emb, prec_emb, peak_emb), dim=1)
        pos = torch.arange(emb.shape[1], device=spectra.device).unsqueeze(0)
        emb = self.dropout(emb + self.pos_emb(pos).to(emb.dtype))
        full_attn = torch.cat((torch.ones((bs, 2), dtype=torch.bool, device=spectra.device), attention_mask.bool()), dim=1)
        return self.encoder(emb, full_attn)


class UltraMS10226(nn.Module):
    """Exact inference architecture matching train_ultrams_10226.py (strict=True)."""

    def __init__(
        self,
        adduct_vocab_size: int = 47,
        adduct_mult: np.ndarray | None = None,
        adduct_off: np.ndarray | None = None,
        adduct_chg: np.ndarray | None = None,
        d_head: int = 512,
        n_mol_heads: int = 8,
        d_mol_ff: int = 1024,
        n_mol_layers: int = 2,
        mol_enc_hidden: int = 512,
        max_peaks: int = 100,
        eval_spec_chunk: int = 128,
        mask_domain_shortcuts: bool = True,
    ) -> None:
        super().__init__()
        self.d_head = d_head
        self.d_backbone = 1024
        self.max_peaks = max_peaks
        self.adduct_vocab_size = adduct_vocab_size
        self.eval_spec_chunk = eval_spec_chunk
        self.mask_domain_shortcuts = mask_domain_shortcuts

        self.backbone = UltraMSBackbone(dropout=0.0)
        if adduct_mult is None:
            adduct_mult, adduct_off, adduct_chg, _ = _ai.build_adduct_tables_inline()
        self.register_buffer("adduct_mult", torch.tensor(adduct_mult, dtype=torch.float32))
        self.register_buffer("adduct_off", torch.tensor(adduct_off, dtype=torch.float32))
        self.register_buffer("adduct_chg", torch.tensor(adduct_chg, dtype=torch.float32))

        self.mass_fourier = _ai.ExactMassFourierEncoder()
        self.adduct_emb = nn.Embedding(adduct_vocab_size + 1, 64)
        self.polarity_emb = nn.Embedding(2, 32)
        self.inst_emb = nn.Embedding(5, 32)
        meta_dim = 64 + 32 + 32 + 11  # 139
        self.meta_mass_dim = meta_dim + self.mass_fourier.out_dim * 2  # 303
        self.meta_to_backbone = nn.Linear(meta_dim, self.d_backbone, bias=False)

        self.spec_pool = _ai.AttentionPool(self.d_backbone)
        self.spec_fusion = nn.Sequential(
            nn.Linear(3 * self.d_backbone + self.meta_mass_dim, d_head),
            _ai.RMSNorm(d_head),
            nn.SiLU(),
            nn.Dropout(0.0),
            nn.Linear(d_head, d_head),
            _ai.RMSNorm(d_head),
        )

        self.mol_cls_token = nn.Parameter(torch.randn(1, 1, d_head) * 0.02)
        self.bag_meta_proj = nn.Linear(meta_dim, d_head)
        self.mol_blocks = nn.ModuleList(
            [_ai.TransformerBlock(d_head, n_mol_heads, d_mol_ff, dropout=0.0) for _ in range(n_mol_layers)]
        )
        self.mol_norm = _ai.RMSNorm(d_head)
        self.mol_pool = _ai.AttentionPool(d_head)
        self.mol_out_proj = nn.Sequential(
            nn.Linear(2 * d_head, d_head),
            _ai.RMSNorm(d_head),
            nn.SiLU(),
            nn.Linear(d_head, d_head),
            _ai.RMSNorm(d_head),
        )

        self.fp_head = nn.Linear(d_head, FP_10226_BITS)
        self.spec_contrast_proj = nn.Sequential(
            nn.Linear(d_head, d_head),
            nn.SiLU(),
            nn.Linear(d_head, d_head),
        )
        self.mol_encoder = MolEncoder10226(d_hidden=mol_enc_hidden, d_out=d_head, dropout=0.0)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07), dtype=torch.float32))

    def _prepare_ultrams_tokens(self, peak_mz: torch.Tensor, peak_int: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        N, L = peak_mz.shape
        pmz = peak_mz.float()
        pint = peak_int.float().clamp(min=0.0)
        valid = (pmz > 0.0) & (pint > 0.0)
        k = min(self.max_peaks, L)
        if L > k:
            _, top_idx = torch.topk(pint.masked_fill(~valid, -1.0), k=k, dim=-1, largest=True, sorted=False)
            pmz = torch.gather(pmz, 1, top_idx)
            pint = torch.gather(pint, 1, top_idx)
            valid = torch.gather(valid, 1, top_idx)
        max_valid = max(1, min(k, int(valid.sum(dim=-1).max().item()) if N > 0 else 1))
        order = torch.argsort(torch.where(valid, pmz, torch.full_like(pmz, 1e9)), dim=-1)[:, :max_valid]
        pmz = torch.where(torch.gather(valid, 1, order), torch.gather(pmz, 1, order), torch.zeros_like(order, dtype=pmz.dtype))
        valid = torch.gather(valid, 1, order)
        pint = torch.where(valid, torch.gather(pint, 1, order), torch.zeros_like(pmz))
        mx = pint.max(dim=-1, keepdim=True).values.clamp(min=1e-6)
        pint = torch.where(valid, (pint / mx).clamp(0.0, 1.0), torch.zeros_like(pint))
        return torch.stack([pmz, pint], dim=-1), valid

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
        implied_mass = (
            (precursor_mz.float() * self.adduct_chg[aid_clamped] - self.adduct_off[aid_clamped])
            / self.adduct_mult[aid_clamped]
        ).clamp(min=10.0, max=3000.0)

        add_e = self.adduct_emb(aid_clamped)
        pol_e = self.polarity_emb(polarity.long().clamp(0, 1))
        # Audit Fix #1: Hard-mask inst_id=0 and base_peak_log=-1.0
        if self.mask_domain_shortcuts:
            inst_idx = torch.zeros_like(inst_id, dtype=torch.long)
            bpi_f = torch.full_like(base_peak_log.float(), -1.0)
        else:
            inst_idx = inst_id.long().clamp(0, 4)
            bpi_f = base_peak_log.float()
        inst_e = self.inst_emb(inst_idx)

        ce_f = ce_ev.float()
        ce_miss = (ce_f < 0.0).float()
        ce_norm = torch.where(ce_f >= 0.0, ce_f.clamp(0.0, 150.0) / 100.0, torch.zeros_like(ce_f))
        cemin_f = ce_min.float()
        cemin_norm = torch.where(cemin_f >= 0.0, cemin_f.clamp(0.0, 150.0) / 100.0, torch.zeros_like(cemin_f))
        cemax_f = ce_max.float()
        cemax_norm = torch.where(cemax_f >= 0.0, cemax_f.clamp(0.0, 150.0) / 100.0, torch.zeros_like(cemax_f))
        bpi_miss = (bpi_f < 0.0).float()
        bpi_norm = torch.where(bpi_f >= 0.0, bpi_f.clamp(0.0, 25.0) / 20.0, torch.zeros_like(bpi_f))
        npk_norm = torch.log1p(n_peaks.float()) / math.log(_ai.MAX_PEAKS + 1.0)

        meta_scalars = torch.stack(
            [
                ce_miss, ce_norm, cemin_norm, cemax_norm, ce_is_merged.float(),
                bpi_miss, bpi_norm, npk_norm, precursor_mz.float() / 1000.0,
                implied_mass / 1000.0, (implied_mass - torch.round(implied_mass)) * 2.0,
            ],
            dim=-1,
        )
        meta_vec = torch.cat([add_e, pol_e, inst_e, meta_scalars], dim=-1)
        spec_toks, peak_valid = self._prepare_ultrams_tokens(peak_mz, peak_int)
        prec_clamped = precursor_mz.float().clamp(min=1.0)
        meta_bias = self.meta_to_backbone(meta_vec)
        h_seq = self.backbone(spec_toks, peak_valid, prec_clamped, meta_bias=meta_bias)
        h_cls, h_prec = h_seq[:, 0, :], h_seq[:, 1, :]
        h_pool = self.spec_pool(h_seq[:, 2:, :], peak_valid)
        prec_f = self.mass_fourier(prec_clamped).to(h_cls.dtype)
        impm_f = self.mass_fourier(implied_mass).to(h_cls.dtype)
        z_s = self.spec_fusion(torch.cat([h_cls, h_prec, h_pool, prec_f, impm_f, meta_vec.to(h_cls.dtype)], dim=-1))
        return z_s, meta_vec

    def encode_spectra(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        N = int(batch["peak_mz"].shape[0])
        if N > self.eval_spec_chunk:
            z_chunks, m_chunks = [], []
            for i0 in range(0, N, self.eval_spec_chunk):
                i1 = min(N, i0 + self.eval_spec_chunk)
                zc, mc = self._encode_spectra_chunk(
                    peak_mz=batch["peak_mz"][i0:i1], peak_int=batch["peak_int"][i0:i1],
                    n_peaks=batch["n_peaks"][i0:i1], precursor_mz=batch["precursor_mz"][i0:i1],
                    adduct_id=batch["adduct_id"][i0:i1], polarity=batch["polarity"][i0:i1],
                    ce_ev=batch["ce_ev"][i0:i1], ce_is_merged=batch["ce_is_merged"][i0:i1],
                    ce_min=batch["ce_min"][i0:i1], ce_max=batch["ce_max"][i0:i1],
                    inst_id=batch["inst_id"][i0:i1], base_peak_log=batch["base_peak_log"][i0:i1],
                )
                z_chunks.append(zc)
                m_chunks.append(mc)
            return torch.cat(z_chunks, dim=0), torch.cat(m_chunks, dim=0)
        return self._encode_spectra_chunk(
            peak_mz=batch["peak_mz"], peak_int=batch["peak_int"], n_peaks=batch["n_peaks"],
            precursor_mz=batch["precursor_mz"], adduct_id=batch["adduct_id"], polarity=batch["polarity"],
            ce_ev=batch["ce_ev"], ce_is_merged=batch["ce_is_merged"], ce_min=batch["ce_min"],
            ce_max=batch["ce_max"], inst_id=batch["inst_id"], base_peak_log=batch["base_peak_log"],
        )

    def aggregate_molecule(
        self, z_s: torch.Tensor, meta_vec: torch.Tensor,
        bag_mol_idx: torch.Tensor, bag_slot_idx: torch.Tensor, n_mols: int, max_bag: int,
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
        full_valid = torch.cat([torch.ones((n_mols, 1), dtype=torch.bool, device=device), bag_valid], dim=1)
        attn_bias = torch.zeros((n_mols, 1, 1, 1 + max_bag), dtype=x.dtype, device=device)
        attn_bias.masked_fill_(~full_valid.unsqueeze(1).unsqueeze(2), -1e4)
        for blk in self.mol_blocks:
            x = blk(x, attn_mask=attn_bias)
        x = self.mol_norm(x)
        return self.mol_out_proj(torch.cat([x[:, 0, :], self.mol_pool(x[:, 1:, :], bag_valid)], dim=-1))

    def forward_spectra_to_mol(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z_s, meta_vec = self.encode_spectra(batch)
        h_mol = self.aggregate_molecule(
            z_s, meta_vec, batch["bag_mol_idx"], batch["bag_slot_idx"], int(batch["n_mols"]), int(batch["max_bag"])
        )
        mol_fp_logits = self.fp_head(h_mol)
        spec_fp_logits = self.fp_head(z_s)
        q_spec = F.normalize(self.spec_contrast_proj(h_mol).float(), dim=-1)
        return mol_fp_logits, q_spec, spec_fp_logits

    def encode_molecules(
        self, fp_bits: torch.Tensor, exact_mass: torch.Tensor, formula_feat: torch.Tensor
    ) -> torch.Tensor:
        return self.mol_encoder(fp_bits, exact_mass, formula_feat)


def load_ultrams_10226_checkpoint(
    ckpt_path: str,
    device: torch.device,
    eval_spec_chunk: int = 128,
    mask_domain_shortcuts: bool = True,
) -> UltraMS10226:
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = payload["state_dict"] if isinstance(payload, dict) and "state_dict" in payload else payload
    cfg = payload.get("config", {}) if isinstance(payload, dict) else {}
    adduct_mult, adduct_off, adduct_chg, n_add = _ai.build_adduct_tables_inline()
    model = UltraMS10226(
        adduct_vocab_size=int(cfg.get("adduct_vocab_size", n_add)),
        adduct_mult=adduct_mult,
        adduct_off=adduct_off,
        adduct_chg=adduct_chg,
        d_head=int(cfg.get("d_head", 512)),
        n_mol_heads=int(cfg.get("n_mol_heads", 8)),
        d_mol_ff=int(cfg.get("d_mol_ff", 1024)),
        n_mol_layers=int(cfg.get("n_mol_layers", 2)),
        mol_enc_hidden=int(cfg.get("mol_enc_hidden", 512)),
        max_peaks=int(cfg.get("max_peaks", 100)),
        eval_spec_chunk=int(eval_spec_chunk),
        mask_domain_shortcuts=bool(mask_domain_shortcuts),
    )
    clean_sd = {k: (v.float() if torch.is_floating_point(v) else v) for k, v in sd.items()}
    model.load_state_dict(clean_sd, strict=True)
    model.to(device).eval()
    return model


# ==============================================================================
# 4. Unified 10,226-bit Runners (Calibrated b @ z + High-Mass >550 Da Safety)
# ==============================================================================
def compute_query_mol_masses(
    test_df: Any,
    wanted_mids: Sequence[str] | None = None,
    apply_timstof_pos_efix: bool = True,
) -> dict[str, float]:
    """Compute median implied neutral mass (Da) per molecule_id from test_df."""
    masses = _ai._compute_query_neutral_masses(test_df, apply_timstof_pos_efix=apply_timstof_pos_efix)
    if wanted_mids is None:
        return masses
    return {str(m): masses[str(m)] for m in wanted_mids if str(m) in masses}


@torch.no_grad()
def predict_spec2fp_10226_logits(
    test_df: Any,
    mids: Sequence[str] | None = None,
    model_dir: str | Path = _ai.DEFAULT_MODEL_DIR,
    ckpt_paths: Sequence[str] | None = None,
    device: str | torch.device | None = None,
    logit_offset: float = SPEC2FP_10226_DEFAULT_OFFSET,
    apply_timstof_pos_efix: bool = True,
    mask_domain_shortcuts: bool = True,
    mol_batch_size: int = 128,
) -> dict[str, Any]:
    """Predict fold-averaged calibrated 10,226-bit logits (z_cal = z + 1.50) for PubChem/VT0/pool retrieval.

    Strictly loads 1 fold at a time and frees RAM/VRAM between folds.
    """
    t0 = time.time()
    ckpts = list(ckpt_paths) if ckpt_paths is not None else _ai.discover_spec2fp_10226_checkpoints(model_dir)
    if not ckpts:
        return {"z_cal": {}, "z_raw": {}, "mol_mass": {}, "meta": {"status": "no_checkpoints", "n_folds": 0}}

    dev = torch.device(device) if device is not None else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_amp = dev.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    wanted_mids = (
        [str(m) for m in mids]
        if mids is not None
        else list(dict.fromkeys(str(m) for m in test_df["molecule_id"].tolist()))
    )
    valid_mids, arrays, mol_spec_lists = _ai._pack_test_df_for_spec2fp(
        test_df, wanted_mids,
        apply_timstof_pos_efix=apply_timstof_pos_efix,
        mask_domain_shortcuts=mask_domain_shortcuts,
    )
    mol_mass = compute_query_mol_masses(test_df, valid_mids, apply_timstof_pos_efix=apply_timstof_pos_efix)
    if not valid_mids:
        return {"z_cal": {}, "z_raw": {}, "mol_mass": mol_mass, "meta": {"status": "no_valid_spectra", "n_folds": 0}}

    n_mols = len(valid_mids)
    z_sum = np.zeros((n_mols, FP_10226_BITS), dtype=np.float64)
    n_ok = 0

    for ck_p in ckpts:
        model = load_spec2fp_10226_checkpoint(ck_p, dev, mask_domain_shortcuts=mask_domain_shortcuts)
        try:
            parts: list[np.ndarray] = []
            for m0 in range(0, n_mols, mol_batch_size):
                m1 = min(n_mols, m0 + mol_batch_size)
                ord_list, bag_mol, bag_slot, max_bag = [], [], [], 1
                for local_mi, global_mi in enumerate(range(m0, m1)):
                    s_ids = mol_spec_lists[global_mi]
                    if len(s_ids) > max_bag:
                        max_bag = len(s_ids)
                    for slot_i, sid in enumerate(s_ids):
                        ord_list.append(sid)
                        bag_mol.append(local_mi)
                        bag_slot.append(slot_i)
                ord_arr = np.array(ord_list, dtype=np.int64)
                batch = {k: torch.from_numpy(v[ord_arr]).to(dev, non_blocking=True) for k, v in arrays.items()}
                batch["bag_mol_idx"] = torch.tensor(bag_mol, dtype=torch.long, device=dev)
                batch["bag_slot_idx"] = torch.tensor(bag_slot, dtype=torch.long, device=dev)
                batch["n_mols"] = m1 - m0
                batch["max_bag"] = max_bag
                with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                    mol_fp_logits, _, _ = model.forward_spectra_to_mol(batch)
                parts.append(mol_fp_logits.float().cpu().numpy())
            z_sum += np.concatenate(parts, axis=0)
            n_ok += 1
        finally:
            _release_torch(model)

    z_raw_arr = (z_sum / float(max(n_ok, 1))).astype(np.float32)
    z_cal_arr = (z_raw_arr + float(logit_offset)).astype(np.float32)
    z_raw = {mid: z_raw_arr[i] for i, mid in enumerate(valid_mids)}
    z_cal = {mid: z_cal_arr[i] for i, mid in enumerate(valid_mids)}
    return {
        "z_cal": z_cal,
        "z_raw": z_raw,
        "mol_mass": mol_mass,
        "meta": {
            "status": "ok",
            "n_folds": n_ok,
            "n_mols": n_mols,
            "logit_offset": float(logit_offset),
            "mask_domain_shortcuts": bool(mask_domain_shortcuts),
            "seconds": round(time.time() - t0, 2),
        },
    }


@torch.no_grad()
def _run_10226_candidate_scorer(
    family: str,
    test_df: Any,
    cands_by_mid: Mapping[str, Sequence[str]],
    ckpts: Sequence[str],
    model_dir: str | Path,
    device: str | torch.device | None,
    logit_offset: float,
    w_bz: float,
    w_cos: float,
    high_mass_da: float,
    apply_timstof_pos_efix: bool,
    mask_domain_shortcuts: bool,
    mol_batch_size: int,
    cand_batch_size: int,
    fp10226_cache: dict[str, Any] | None,
    fp_bits: np.ndarray | None,
) -> dict[str, Any]:
    t0 = time.time()
    if not ckpts:
        return {
            "bz": {}, "cos": {}, "fused": {}, "z_cal": {}, "mol_mass": {},
            "fp10226_cache": fp10226_cache,
            "meta": {"status": "no_checkpoints", "family": family, "n_folds": 0, "seconds": 0.0},
        }

    dev = torch.device(device) if device is not None else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_amp = dev.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    wanted_mids = [str(m) for m in cands_by_mid.keys() if cands_by_mid.get(m)]
    valid_mids, arrays, mol_spec_lists = _ai._pack_test_df_for_spec2fp(
        test_df, wanted_mids,
        apply_timstof_pos_efix=apply_timstof_pos_efix,
        mask_domain_shortcuts=mask_domain_shortcuts,
    )
    mol_mass = compute_query_mol_masses(test_df, valid_mids, apply_timstof_pos_efix=apply_timstof_pos_efix)
    if not valid_mids:
        return {
            "bz": {}, "cos": {}, "fused": {}, "z_cal": {}, "mol_mass": mol_mass,
            "fp10226_cache": fp10226_cache,
            "meta": {"status": "no_valid_spectra", "family": family, "n_folds": len(ckpts), "seconds": round(time.time() - t0, 2)},
        }

    cache, t_fp = _ensure_fp10226_cache(
        cands_by_mid=cands_by_mid, valid_mids=valid_mids,
        fp10226_cache=fp10226_cache, model_dir=model_dir, fp_bits=fp_bits,
    )
    smi_to_u = cache["smi_to_u"]
    fp_packed = cache["fp_packed"]
    cand_mass = cache["exact_mass"]
    cand_form = cache["formula_feat"]
    cand_valid = cache["valid"]

    unpacker = GPUFP10226Unpacker().to(dev)
    n_mols = len(valid_mids)

    bz_acc: dict[str, np.ndarray] = {}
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
        bz_acc[mid] = np.zeros(len(cs), dtype=np.float64)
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

    z_sum = np.zeros((n_mols, FP_10226_BITS), dtype=np.float64)
    n_folds_ok = 0

    # STRICT 1-fold-at-a-time loading & immediate release (RAM/VRAM safe!)
    for ck_p in ckpts:
        if family == "spec2fp_10226":
            model = load_spec2fp_10226_checkpoint(ck_p, dev, mask_domain_shortcuts=mask_domain_shortcuts)
        else:
            model = load_ultrams_10226_checkpoint(ck_p, dev, mask_domain_shortcuts=mask_domain_shortcuts)
        try:
            fp_logits_parts: list[torch.Tensor] = []
            q_spec_parts: list[torch.Tensor] = []
            for m0 in range(0, n_mols, mol_batch_size):
                m1 = min(n_mols, m0 + mol_batch_size)
                ord_list, bag_mol, bag_slot, max_bag = [], [], [], 1
                for local_mi, global_mi in enumerate(range(m0, m1)):
                    s_ids = mol_spec_lists[global_mi]
                    if len(s_ids) > max_bag:
                        max_bag = len(s_ids)
                    for slot_i, sid in enumerate(s_ids):
                        ord_list.append(sid)
                        bag_mol.append(local_mi)
                        bag_slot.append(slot_i)
                ord_arr = np.array(ord_list, dtype=np.int64)
                batch = {k: torch.from_numpy(v[ord_arr]).to(dev, non_blocking=True) for k, v in arrays.items()}
                batch["bag_mol_idx"] = torch.tensor(bag_mol, dtype=torch.long, device=dev)
                batch["bag_slot_idx"] = torch.tensor(bag_slot, dtype=torch.long, device=dev)
                batch["n_mols"] = m1 - m0
                batch["max_bag"] = max_bag
                with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                    mol_fp_logits, q_spec, _ = model.forward_spectra_to_mol(batch)
                fp_logits_parts.append(mol_fp_logits.float().cpu())
                q_spec_parts.append(q_spec.float().cpu())

            all_z_raw = torch.cat(fp_logits_parts, dim=0)  # (n_mols, 10226)
            all_z_cal = all_z_raw + float(logit_offset)    # Audit Fix #3: calibrated b @ z
            all_q = torch.cat(q_spec_parts, dim=0)         # (n_mols, 512)
            z_sum += all_z_raw.numpy()

            # Encode all active candidates with MolEncoder10226
            m_parts: list[torch.Tensor] = []
            for c0 in range(0, n_active, cand_batch_size):
                c1 = min(n_active, c0 + cand_batch_size)
                pk_t = torch.from_numpy(act_fp[c0:c1]).to(dev)
                ms_t = torch.from_numpy(act_mass[c0:c1]).to(dev)
                fm_t = torch.from_numpy(act_form[c0:c1]).to(dev)
                fp_b = unpacker(pk_t)
                with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                    m_emb = model.encode_molecules(fp_b, ms_t, fm_t)
                m_parts.append(m_emb.float().cpu())
            all_m = torch.cat(m_parts, dim=0) if m_parts else torch.zeros((0, 512), dtype=torch.float32)

            # Score each molecule's candidates: calibrated b @ (z + offset) and COS
            all_z_cal_np = all_z_cal.numpy()
            all_q_np = all_q.numpy()
            all_m_np = all_m.numpy()
            for mi, mid in enumerate(valid_mids):
                loc = cand_local_by_mid[mid]
                if len(loc) == 0:
                    continue
                pk_sub = act_fp[loc]
                bits_sub = np.unpackbits(pk_sub, axis=1, bitorder=FP_10226_BITORDER)[:, :FP_10226_BITS].astype(np.float32)
                bz_m = bits_sub @ all_z_cal_np[mi]
                cos_m = all_m_np[loc] @ all_q_np[mi]
                bz_acc[mid] += bz_m
                cos_acc[mid] += cos_m
            n_folds_ok += 1
        finally:
            _release_torch(model)

    inv_f = 1.0 / float(max(n_folds_ok, 1))
    z_cal_out = {
        mid: ((z_sum[i] * inv_f) + float(logit_offset)).astype(np.float32)
        for i, mid in enumerate(valid_mids)
    }

    bz_out: dict[str, dict[str, float | None]] = {}
    cos_out: dict[str, dict[str, float | None]] = {}
    fused_out: dict[str, dict[str, float | None]] = {}
    n_high_mass = 0

    for mid in valid_mids:
        cs = list(cands_by_mid[mid])
        ok = cand_ok_by_mid[mid]
        bz_v = np.where(ok, bz_acc[mid] * inv_f, np.nan)
        cos_v = np.where(ok, cos_acc[mid] * inv_f, np.nan)
        z_bz = _ai._zscore_np(bz_v)
        z_cos = _ai._zscore_np(cos_v)

        # Audit Fix #4: High-mass (>550 Da) safety — zero COS noise, anchor on pure calibrated b @ z!
        m_da = mol_mass.get(mid)
        if m_da is None and len(cs) > 0:
            u0 = smi_to_u.get(cs[0])
            if u0 is not None and cand_valid[u0]:
                m_da = float(cand_mass[u0])
        is_high_mass = bool(m_da is not None and m_da > float(high_mass_da))
        if is_high_mass:
            n_high_mass += 1
            fus_v = z_bz
        else:
            fus_v = float(w_bz) * z_bz + float(w_cos) * z_cos

        bz_out[mid] = {s: (float(bz_v[i]) if ok[i] and math.isfinite(bz_v[i]) else None) for i, s in enumerate(cs)}
        cos_out[mid] = {s: (float(cos_v[i]) if ok[i] and math.isfinite(cos_v[i]) else None) for i, s in enumerate(cs)}
        fused_out[mid] = {s: (float(fus_v[i]) if ok[i] and math.isfinite(fus_v[i]) else None) for i, s in enumerate(cs)}

    return {
        "bz": bz_out,
        "cos": cos_out,
        "fused": fused_out,
        "z_cal": z_cal_out,
        "mol_mass": mol_mass,
        "fp10226_cache": cache,
        "meta": {
            "status": "ok",
            "family": family,
            "n_folds": n_folds_ok,
            "n_mols": n_mols,
            "n_high_mass_bz_only": n_high_mass,
            "logit_offset": float(logit_offset),
            "high_mass_da": float(high_mass_da),
            "mask_domain_shortcuts": bool(mask_domain_shortcuts),
            "fp_s": round(t_fp, 2),
            "seconds": round(time.time() - t0, 2),
        },
    }


def run_spec2fp_10226(
    test_df: Any,
    cands_by_mid: Mapping[str, Sequence[str]],
    model_dir: str | Path = _ai.DEFAULT_MODEL_DIR,
    ckpt_paths: Sequence[str] | None = None,
    device: str | torch.device | None = None,
    logit_offset: float = SPEC2FP_10226_DEFAULT_OFFSET,
    w_bz: float = 0.65,
    w_cos: float = 0.35,
    high_mass_da: float = HIGH_MASS_THRESHOLD_DA,
    apply_timstof_pos_efix: bool = True,
    mask_domain_shortcuts: bool = True,
    mol_batch_size: int = 128,
    cand_batch_size: int = 2048,
    fp10226_cache: dict[str, Any] | None = None,
    fp_bits: np.ndarray | None = None,
) -> dict[str, Any]:
    ckpts = list(ckpt_paths) if ckpt_paths is not None else _ai.discover_spec2fp_10226_checkpoints(model_dir)
    return _run_10226_candidate_scorer(
        family="spec2fp_10226",
        test_df=test_df, cands_by_mid=cands_by_mid, ckpts=ckpts,
        model_dir=model_dir, device=device, logit_offset=logit_offset,
        w_bz=w_bz, w_cos=w_cos, high_mass_da=high_mass_da,
        apply_timstof_pos_efix=apply_timstof_pos_efix,
        mask_domain_shortcuts=mask_domain_shortcuts,
        mol_batch_size=mol_batch_size, cand_batch_size=cand_batch_size,
        fp10226_cache=fp10226_cache, fp_bits=fp_bits,
    )


def run_ultrams_10226(
    test_df: Any,
    cands_by_mid: Mapping[str, Sequence[str]],
    model_dir: str | Path = _ai.DEFAULT_MODEL_DIR,
    ckpt_paths: Sequence[str] | None = None,
    device: str | torch.device | None = None,
    logit_offset: float = ULTRAMS_10226_DEFAULT_OFFSET,
    w_bz: float = 0.50,
    w_cos: float = 0.50,
    high_mass_da: float = HIGH_MASS_THRESHOLD_DA,
    apply_timstof_pos_efix: bool = True,
    mask_domain_shortcuts: bool = True,
    mol_batch_size: int = 64,
    cand_batch_size: int = 2048,
    fp10226_cache: dict[str, Any] | None = None,
    fp_bits: np.ndarray | None = None,
) -> dict[str, Any]:
    ckpts = list(ckpt_paths) if ckpt_paths is not None else _ai.discover_ultrams_10226_checkpoints(model_dir)
    return _run_10226_candidate_scorer(
        family="ultrams_10226",
        test_df=test_df, cands_by_mid=cands_by_mid, ckpts=ckpts,
        model_dir=model_dir, device=device, logit_offset=logit_offset,
        w_bz=w_bz, w_cos=w_cos, high_mass_da=high_mass_da,
        apply_timstof_pos_efix=apply_timstof_pos_efix,
        mask_domain_shortcuts=mask_domain_shortcuts,
        mol_batch_size=mol_batch_size, cand_batch_size=cand_batch_size,
        fp10226_cache=fp10226_cache, fp_bits=fp_bits,
    )


# ==============================================================================
# 5. ExtLib-Mega-Clean Two-Band Gate (711K Pos+Neg, 100% NIST-Free, ~1.3s CPU)
# ==============================================================================
@_numba_njit(cache=False)
def _flash_cos_ent_pair(
    qmz: np.ndarray, qit: np.ndarray, lmz: np.ndarray, lit: np.ndarray, tol_da: float = 0.015
) -> tuple[float, float, int]:
    na = len(qmz)
    nb = len(lmz)
    if na == 0 or nb == 0:
        return 0.0, 0.0, 0

    norm_a = 0.0
    for i in range(na):
        norm_a += qit[i]
    norm_b = 0.0
    for j in range(nb):
        norm_b += lit[j]
    denom = math.sqrt(norm_a * norm_b)
    if denom <= 0.0:
        return 0.0, 0.0, 0

    dot = 0.0
    matched = 0
    i = 0
    j = 0
    while i < na and j < nb:
        diff = qmz[i] - lmz[j]
        if abs(diff) <= tol_da:
            dot += math.sqrt(qit[i] * lit[j])
            matched += 1
            i += 1
            j += 1
        elif diff < 0.0:
            i += 1
        else:
            j += 1
    cos_sim = min(1.0, dot / denom)
    if matched == 0:
        return cos_sim, 0.0, 0

    # Weighted Flash Spectral Entropy (Li et al. Nature Methods 2021)
    pa = np.zeros(na, dtype=np.float64)
    tot_a = 0.0
    for k in range(na):
        if qit[k] >= 0.01:
            tot_a += qit[k]
    sa = 0.0
    if tot_a > 0.0:
        s0 = 0.0
        for k in range(na):
            if qit[k] >= 0.01:
                p = qit[k] / tot_a
                s0 -= p * math.log(p)
        if s0 < 3.0:
            w = (1.0 + s0) / 4.0
            wtot = 0.0
            for k in range(na):
                if qit[k] >= 0.01:
                    v = qit[k] ** w
                    pa[k] = v
                    wtot += v
            if wtot > 0.0:
                for k in range(na):
                    if pa[k] > 0.0:
                        pa[k] /= wtot
                        sa -= pa[k] * math.log(pa[k])
        else:
            for k in range(na):
                if qit[k] >= 0.01:
                    pa[k] = qit[k] / tot_a
            sa = s0
    if sa < 0.0:
        sa = 0.0

    pb = np.zeros(nb, dtype=np.float64)
    tot_b = 0.0
    for k in range(nb):
        if lit[k] >= 0.01:
            tot_b += lit[k]
    sb = 0.0
    if tot_b > 0.0:
        s0 = 0.0
        for k in range(nb):
            if lit[k] >= 0.01:
                p = lit[k] / tot_b
                s0 -= p * math.log(p)
        if s0 < 3.0:
            w = (1.0 + s0) / 4.0
            wtot = 0.0
            for k in range(nb):
                if lit[k] >= 0.01:
                    v = lit[k] ** w
                    pb[k] = v
                    wtot += v
            if wtot > 0.0:
                for k in range(nb):
                    if pb[k] > 0.0:
                        pb[k] /= wtot
                        sb -= pb[k] * math.log(pb[k])
        else:
            for k in range(nb):
                if lit[k] >= 0.01:
                    pb[k] = lit[k] / tot_b
            sb = s0
    if sb < 0.0:
        sb = 0.0

    sab = 0.0
    i = 0
    j = 0
    while i < na and j < nb:
        if pa[i] <= 0.0:
            i += 1
            continue
        if pb[j] <= 0.0:
            j += 1
            continue
        diff = qmz[i] - lmz[j]
        if abs(diff) <= tol_da:
            pm = 0.5 * (pa[i] + pb[j])
            sab -= pm * math.log(pm)
            i += 1
            j += 1
        elif diff < 0.0:
            pm = 0.5 * pa[i]
            sab -= pm * math.log(pm)
            i += 1
        else:
            pm = 0.5 * pb[j]
            sab -= pm * math.log(pm)
            j += 1
    while i < na:
        if pa[i] > 0.0:
            pm = 0.5 * pa[i]
            sab -= pm * math.log(pm)
        i += 1
    while j < nb:
        if pb[j] > 0.0:
            pm = 0.5 * pb[j]
            sab -= pm * math.log(pm)
        j += 1

    ent_sim = 1.0 - (2.0 * sab - sa - sb) / math.log(4.0)
    if ent_sim < 0.0:
        ent_sim = 0.0
    elif ent_sim > 1.0:
        ent_sim = 1.0
    return cos_sim, ent_sim, matched


@_numba_njit(cache=False)
def _search_csr_window(
    qmz: np.ndarray,
    qit: np.ndarray,
    lo: int,
    hi: int,
    off: np.ndarray,
    lmz_all: np.ndarray,
    lit_all: np.ndarray,
    tol_da: float = 0.015,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = hi - lo
    cos_out = np.zeros(n, dtype=np.float32)
    ent_out = np.zeros(n, dtype=np.float32)
    k_out = np.zeros(n, dtype=np.int16)
    for idx in range(n):
        row = lo + idx
        a = off[row]
        b = off[row + 1]
        c, e, k = _flash_cos_ent_pair(qmz, qit, lmz_all[a:b], lit_all[a:b], tol_da)
        cos_out[idx] = c
        ent_out[idx] = e
        k_out[idx] = k
    return cos_out, ent_out, k_out


def classify_extlib_mega_hit(
    ent: float,
    matched_k: int,
    band1_ent: float = EXTLIB_BAND1_ENT,
    band1_min_k: int = EXTLIB_BAND1_MIN_K,
    band2_ent_lo: float = EXTLIB_BAND2_ENT_LO,
    band2_min_k: int = EXTLIB_BAND2_MIN_K,
) -> str:
    """Two-Band Gate classifier for ExtLib-Mega-Clean.

    Returns:
      - 'band1': ent >= 0.92 and K >= 5 -> direct Rank-1 override eligible (1.2% FPR, 92.7% prec)
      - 'band2': (0.75 <= ent < 0.92 and K >= 4) or (ent >= 0.92 and K == 4) -> pool injection ONLY
      - 'reject': below threshold -> ignored
    """
    if not math.isfinite(ent):
        return "reject"
    if ent >= float(band1_ent) and int(matched_k) >= int(band1_min_k):
        return "band1"
    if ent >= float(band2_ent_lo) and int(matched_k) >= int(band2_min_k):
        return "band2"
    return "reject"


def _prep_extlib_query_peaks(
    mzs: Any,
    ints: Any,
    prec_mz: float,
    apply_efix: bool = False,
    max_peaks: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    mz_a = np.asarray(mzs, dtype=np.float64)
    it_a = np.asarray(ints, dtype=np.float64)
    if mz_a.size == 0 or it_a.size == 0 or mz_a.size != it_a.size:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    if apply_efix:
        mz_a = mz_a - _ELECTRON_MASS
        prec_mz = prec_mz - _ELECTRON_MASS
    ok = np.isfinite(mz_a) & np.isfinite(it_a) & (mz_a > 0.0) & (mz_a <= prec_mz + 2.0) & (it_a > 0.0)
    if not np.any(ok):
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    mz_a = mz_a[ok]
    it_a = it_a[ok]
    mx = float(it_a.max())
    if mx <= 0.0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    it_a = it_a / mx
    keep = it_a >= 0.002
    mz_a, it_a = mz_a[keep], it_a[keep]
    if mz_a.size > max_peaks:
        top = np.argpartition(-it_a, max_peaks - 1)[:max_peaks]
        mz_a, it_a = mz_a[top], it_a[top]
    ord_i = np.argsort(mz_a, kind="mergesort")
    return np.ascontiguousarray(mz_a[ord_i], dtype=np.float64), np.ascontiguousarray(it_a[ord_i], dtype=np.float64)


def run_extlib_mega_two_band(
    test_df: Any,
    model_dir: str | Path = _ai.DEFAULT_MODEL_DIR,
    index_path: str | Path | None = None,
    meta_path: str | Path | None = None,
    mids_subset: Sequence[str] | None = None,
    ppm_window: float = 12.0,
    tol_da: float = 0.015,
    band1_ent: float = EXTLIB_BAND1_ENT,
    band1_min_k: int = EXTLIB_BAND1_MIN_K,
    band2_ent_lo: float = EXTLIB_BAND2_ENT_LO,
    band2_min_k: int = EXTLIB_BAND2_MIN_K,
    max_band2_per_mol: int = 3,
    apply_timstof_pos_efix: bool = True,
) -> dict[str, Any]:
    """Search 711K all-polarity NIST-free ExtLib-Mega-Clean on CPU (~1.3s for 400 mols).

    Returns:
      {
        "band1_hits": {mid: {"smiles", "canon_ik14", "formula", "ent", "cos", "k", "source_lib", "adduct"}},
        "band2_cands": {mid: [up to max_band2_per_mol dicts sorted by ent desc]},
        "meta": {...},
      }
    """
    t0 = time.time()
    if index_path is None or meta_path is None:
        d_idx, d_meta = _ai.discover_extlib_mega_files(model_dir)
        index_path = index_path or d_idx
        meta_path = meta_path or d_meta
    if not index_path or not meta_path or not os.path.isfile(str(index_path)) or not os.path.isfile(str(meta_path)):
        return {
            "band1_hits": {},
            "band2_cands": {},
            "meta": {"status": "missing_extlib_mega_files", "seconds": round(time.time() - t0, 2)},
        }

    z = np.load(str(index_path))
    off = z["off"].astype(np.int64, copy=False)
    lmz = z["mz"].astype(np.float64, copy=False)
    lit = z["it"].astype(np.float64, copy=False)
    pol = z["polarity"].astype(np.int8, copy=False)
    mass = z["exact_mass"].astype(np.float64, copy=False)

    meta_df = pd.read_parquet(
        str(meta_path),
        columns=["canon_ik14", "canon_smiles", "formula", "adduct", "source_lib"],
    )
    ik14_arr = meta_df["canon_ik14"].astype(str).to_numpy()
    smi_arr = meta_df["canon_smiles"].astype(str).to_numpy()
    form_arr = meta_df["formula"].astype(str).to_numpy()
    add_arr = meta_df["adduct"].astype(str).to_numpy()
    src_arr = meta_df["source_lib"].astype(str).to_numpy()

    neg_end = int(np.searchsorted(pol, 0, side="left"))
    neg_mass = mass[:neg_end]
    pos_mass = mass[neg_end:]

    adduct_mult, adduct_off, adduct_chg, n_add = _ai.build_adduct_tables_inline()
    subset_set = set(str(m) for m in mids_subset) if mids_subset is not None else None

    # Group spectra by molecule_id
    by_mid: dict[str, list[tuple[int, float, np.ndarray, np.ndarray]]] = {}
    for r in test_df.itertuples(index=False):
        mid = str(getattr(r, "molecule_id", ""))
        if not mid or (subset_set is not None and mid not in subset_set):
            continue
        ad_raw = getattr(r, "adduct", None)
        aid = _ai.encode_adduct(ad_raw)
        if aid <= 0 or aid >= n_add:
            continue
        p_bin = _ai.encode_polarity(getattr(r, "ionization_mode", None), ad_raw)
        p_sign = 1 if p_bin == 1 else -1
        inst = _ai.encode_instrument(getattr(r, "instrument_type", None))
        efix = bool(apply_timstof_pos_efix and inst == 1 and p_bin == 1)
        try:
            pmz = float(getattr(r, "precursor_mz", np.nan))
        except Exception:
            continue
        if not math.isfinite(pmz) or pmz <= 0.0:
            continue
        pmz_adj = pmz - (_ELECTRON_MASS if efix else 0.0)
        nm = (pmz_adj * float(adduct_chg[aid]) - float(adduct_off[aid])) / float(adduct_mult[aid])
        if not math.isfinite(nm) or nm <= 10.0:
            continue
        qmz, qit = _prep_extlib_query_peaks(
            getattr(r, "ms2_mzs", None), getattr(r, "ms2_normalized_intensities", None), pmz, apply_efix=efix
        )
        if len(qmz) < 3:
            continue
        by_mid.setdefault(mid, []).append((p_sign, nm, qmz, qit))

    band1_hits: dict[str, dict[str, Any]] = {}
    band2_cands: dict[str, list[dict[str, Any]]] = {}
    n_cands_scanned = 0

    for mid, specs in by_mid.items():
        # Track best hit per canon_ik14 across all spectra of this molecule
        best_by_ik: dict[str, dict[str, Any]] = {}
        for p_sign, nm, qmz, qit in specs:
            if p_sign == -1:
                arr_m, base = neg_mass, 0
            else:
                arr_m, base = pos_mass, neg_end
            if len(arr_m) == 0:
                continue
            lo = int(np.searchsorted(arr_m, nm * (1.0 - ppm_window * 1e-6), side="left")) + base
            hi = int(np.searchsorted(arr_m, nm * (1.0 + ppm_window * 1e-6), side="right")) + base
            if hi <= lo:
                continue
            n_cands_scanned += hi - lo
            cs, es, ks = _search_csr_window(qmz, qit, lo, hi, off, lmz, lit, tol_da)
            for idx in range(hi - lo):
                k_val = int(ks[idx])
                e_val = float(es[idx])
                if k_val < band2_min_k or e_val < band2_ent_lo:
                    continue
                row = lo + idx
                ik = str(ik14_arr[row])
                prev = best_by_ik.get(ik)
                # Prefer higher band/ent, breaking ties by k then cos
                c_val = float(cs[idx])
                band = classify_extlib_mega_hit(e_val, k_val, band1_ent, band1_min_k, band2_ent_lo, band2_min_k)
                if band == "reject":
                    continue
                score_key = (1 if band == "band1" else 0, e_val, k_val, c_val)
                if prev is None or score_key > prev["_key"]:
                    best_by_ik[ik] = {
                        "_key": score_key,
                        "band": band,
                        "smiles": str(smi_arr[row]),
                        "canon_ik14": ik,
                        "formula": str(form_arr[row]),
                        "ent": round(e_val, 5),
                        "cos": round(c_val, 5),
                        "k": k_val,
                        "adduct": str(add_arr[row]),
                        "source_lib": str(src_arr[row]),
                    }

        if not best_by_ik:
            continue
        ranked = sorted(best_by_ik.values(), key=lambda d: d["_key"], reverse=True)
        for d in ranked:
            d.pop("_key", None)

        if ranked[0]["band"] == "band1":
            band1_hits[mid] = ranked[0]
            b2 = [d for d in ranked[1:] if d["band"] in ("band1", "band2")][:max_band2_per_mol]
            if b2:
                band2_cands[mid] = b2
        else:
            b2 = [d for d in ranked if d["band"] == "band2"][:max_band2_per_mol]
            if b2:
                band2_cands[mid] = b2

    del z, off, lmz, lit, pol, mass, meta_df
    gc.collect()

    return {
        "band1_hits": band1_hits,
        "band2_cands": band2_cands,
        "meta": {
            "status": "ok",
            "n_mols_queried": len(by_mid),
            "n_cands_scanned": int(n_cands_scanned),
            "n_band1_hits": len(band1_hits),
            "n_band2_mols": len(band2_cands),
            "band1_ent": float(band1_ent),
            "band1_min_k": int(band1_min_k),
            "band2_ent_lo": float(band2_ent_lo),
            "band2_min_k": int(band2_min_k),
            "seconds": round(time.time() - t0, 2),
        },
    }


# ==============================================================================
# 6. Audit Fix #4: High-Mass (>550 Da) & Heavy-Atom-Aware Fusion Weight Router
# ==============================================================================
def adjust_fusion_weights_for_mass(
    weight_map: Mapping[str, float],
    neutral_mass: float | None = None,
    max_heavy_atoms: int | None = None,
    high_mass_da: float = HIGH_MASS_THRESHOLD_DA,
) -> dict[str, float]:
    """Adjust pure-spectral fusion weights for high-mass (>550 Da) / heavy-atom molecules.

    Enforces Red-Team Audit Fix #4:
      - Above 550 Da: anchors forward reranking on GLACIER-PosNeg + FIORA-PosNeg
        (boosts gl_posneg x1.35, fiora_posneg x1.25) and calibrated 10,226 b@z
        (s2fp_10226_bz x1.35, ultrams_10226_bz x1.15; zero COS keys).
      - When heavy_atoms > 64: zeroes IsomerCross (truncates at ICX_MAX_ATOMS=64).
      - When heavy_atoms > 100: zeroes ICEBERG (drops >100 heavy atoms).
    """
    out = {str(k): float(v) for k, v in weight_map.items()}
    is_hm = bool(neutral_mass is not None and math.isfinite(neutral_mass) and neutral_mass > float(high_mass_da))
    ha = int(max_heavy_atoms) if (max_heavy_atoms is not None and max_heavy_atoms > 0) else 0

    if is_hm:
        if "gl_posneg" in out:
            out["gl_posneg"] *= 1.35
        if "fiora_posneg" in out:
            out["fiora_posneg"] *= 1.25
        if "s2fp_10226" in out:
            out["s2fp_10226"] *= 1.35
        if "ultrams_10226" in out:
            out["ultrams_10226"] *= 1.15
        if "isomercross" in out:
            out["isomercross"] *= 0.40
        if "ice_posneg" in out:
            out["ice_posneg"] *= 0.65
        if "dreams" in out:
            out["dreams"] *= 0.50

    if ha > ICX_HEAVY_ATOM_CAP and "isomercross" in out:
        out["isomercross"] = 0.0
    if ha > ICE_HEAVY_ATOM_CAP:
        if "ice_posneg" in out:
            out["ice_posneg"] = 0.0
        if "ice" in out:
            out["ice"] = 0.0
    return out
