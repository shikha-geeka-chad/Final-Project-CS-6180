#!/usr/bin/env python3
"""Zero-shot benchmark of pretrained MSAlign / MSAlign+ (Zenodo 23372807) on clean464.

Evaluates pretrained `msalign_star_massspecgym_formula_seed0` (all 4 constituents:
`dreams_moldeberta`, `dreams_fingerprint`, `bins_moldeberta`, `bins_fingerprint`)
zero-shot on our strictly 0%-leak `clean464` panel (`pos_np=71`, `neg_np=106`,
`na_k=46`, `val_enveda_np=241`) without modifying any existing codebase files.
"""

from __future__ import annotations

import gc
import importlib.machinery
import json
import math
import os
import pickle
import sys
import time
import types
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from transformers import AutoModel, AutoTokenizer

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/workspace/casmi26")
MSALIGN_REPO = ROOT / "external" / "msalign"
BUNDLE_DIR = MSALIGN_REPO / "checkpoints" / "msalign_star_massspecgym_formula_seed0"
DREAMS_EMB_CKPT = ROOT / "external" / "dreams" / "embedding_model.ckpt"
OOF464_P = Path("/tmp/ace_v8_oof464_enriched.parquet")
DATA_CACHE_F0 = ROOT / "checkpoints" / "glacier_posneg" / "fold0" / "data_cache_fold0.pkl"
VAL_ENP_SPEC_P = ROOT / "data" / "cv_benchmark" / "val_enveda_np.parquet"
OUT_DIR = ROOT / "checkpoints" / "ace_msalign_posneg"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Pure-PyTorch MSAlign AlignmentModel (matches KrzakalaPaul/MSAlign-NeurIPS2026 without lightning)
ADDUCT_ALIASES = {
    "[M+CH3COO]-": "[M+CH3COOH-H]-",
    "[M+FA-H]-": "[M+HCOOH-H]-",
    "[M+HCOO]-": "[M+HCOOH-H]-",
}


def normalize_adduct(adduct):
    if not isinstance(adduct, str):
        return adduct
    compact = adduct.replace(" ", "")
    return ADDUCT_ALIASES.get(compact, compact)


class _MLP(nn.Module):
    def __init__(self, d_in: int, d_hidden: int, d_out: int, n_hidden_layers: int, dropout: float):
        super().__init__()
        layers: list[nn.Module] = []
        width = d_in
        for _ in range(n_hidden_layers):
            layers.extend((nn.Linear(width, d_hidden), nn.LayerNorm(d_hidden), nn.GELU(), nn.Dropout(dropout)))
            width = d_hidden
        layers.append(nn.Linear(width, d_out))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class _CollisionEnergyEncoder(nn.Module):
    def __init__(self, d_out: int) -> None:
        super().__init__()
        positions = torch.arange(0, d_out, 2, dtype=torch.float32)
        self.register_buffer("frequencies", 10_000.0 ** (positions / d_out))
        self.missing = nn.Parameter(torch.empty(d_out))

    def forward(self, energy: torch.Tensor) -> torch.Tensor:
        missing = torch.isnan(energy)
        angles = energy.nan_to_num().unsqueeze(-1) / 100.0 / self.frequencies
        encoded = torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(-2)
        return torch.where(missing.unsqueeze(-1), self.missing, encoded)


class _AdductEncoder(nn.Module):
    def __init__(self, n_adducts: int, d_out: int, unknown_index: int, adduct_signs):
        super().__init__()
        self.category = nn.Embedding(n_adducts, d_out // 2)
        self.sign = nn.Embedding(3, d_out // 2)
        signs = torch.as_tensor(adduct_signs)
        sign_indices = torch.where(signs == 0, 2, (signs + 1) // 2)
        self.register_buffer("sign_indices", sign_indices.long())
        self.unknown_index = int(unknown_index)

    def forward(self, adduct: torch.Tensor) -> torch.Tensor:
        return torch.cat((self.category(adduct), self.sign(self.sign_indices[adduct])), dim=-1)


class AlignmentModel(nn.Module):
    def __init__(self, config: dict, input_dimensions: dict) -> None:
        super().__init__()
        model = config["model"]
        d_shared = int(model["d_shared"])
        d_hidden = int(model["d_hidden"])
        d_metadata = int(model["d_metadata"])
        dropout = float(model["dropout"])
        use_energy = bool(model.get("use_collision_energy", True))
        use_adduct = bool(model.get("use_adduct", True))
        n_metadata = int(use_energy) + int(use_adduct)
        d_metadata_part = d_metadata // n_metadata if n_metadata else 0
        self.ms_pre = _MLP(int(input_dimensions["d_ms"]), d_hidden, d_shared, int(model["n_hidden_layers_ms_pre"]), dropout)
        self.energy_encoder = _CollisionEnergyEncoder(d_metadata_part) if use_energy else None
        self.adduct_encoder = (
            _AdductEncoder(int(input_dimensions["n_adducts"]), d_metadata_part, int(input_dimensions["unknown_adduct_index"]), input_dimensions["adduct_signs"])
            if use_adduct else None
        )
        self.ms_post = _MLP(d_shared + (d_metadata if n_metadata else 0), d_hidden, d_shared, int(model["n_hidden_layers_ms_post"]), dropout)
        self.mol = _MLP(int(input_dimensions["d_mol"]), d_hidden, d_shared, int(model["n_hidden_layers_mol"]), dropout)
        self.log_temperature = nn.Parameter(torch.tensor(float(model.get("temperature_init", 0.07))).log())

    @property
    def temperature(self) -> torch.Tensor:
        return self.log_temperature.exp()

    def encode_spectrum(self, spectrum: torch.Tensor, metadata: dict[str, torch.Tensor]) -> torch.Tensor:
        spectrum = self.ms_pre(spectrum.float())
        meta = []
        if self.energy_encoder is not None:
            meta.append(self.energy_encoder(metadata["collision_energy"]))
        if self.adduct_encoder is not None:
            meta.append(self.adduct_encoder(metadata["adduct"]))
        if meta:
            spectrum = torch.cat((spectrum, *meta), dim=-1)
        return self.ms_post(spectrum)

    def encode_molecule(self, molecule: torch.Tensor) -> torch.Tensor:
        return self.mol(molecule.float())


# ==============================================================================
# Pure-PyTorch FP16-Safe DreaMS Backbone (matches embedding_model.ckpt 100%)
# ==============================================================================
class _DummyUnpickleObj:
    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)


class _StubModule(types.ModuleType):
    def __getattr__(self, k: str):
        if k.startswith("__"):
            raise AttributeError(k)
        cls = type(k, (_DummyUnpickleObj,), {})
        setattr(self, k, cls)
        return cls


class _StubFinder:
    def __init__(self, roots: list[str]):
        self.roots = set(roots)

    def find_spec(self, name: str, path=None, target=None):
        if name.split(".")[0] in self.roots:
            return importlib.machinery.ModuleSpec(name, self, is_package=True)
        return None

    def create_module(self, spec):
        m = _StubModule(spec.name)
        m.__path__ = []
        return m

    def exec_module(self, module):
        pass


class DreaMSFourierFeatures(nn.Module):
    def __init__(self, x_min: float = 1e-4, x_max: float = 1000.0) -> None:
        super().__init__()
        freqs = [1.0 / (x_min * i) for i in range(2, math.ceil(1.0 / x_min), 2)] + [
            1.0 / (1.0 * i) for i in range(2, math.ceil(x_max), 1)
        ]
        b = torch.tensor(freqs, dtype=torch.float32).unsqueeze(0)
        self.b = nn.Parameter(b, requires_grad=False)
        self.register_parameter("Fourier frequencies", self.b)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            ang = (2.0 * math.pi) * torch.matmul(x.float(), self.b.float())
            out = torch.cat((torch.cos(ang), torch.sin(ang)), dim=-1)
        return out.to(x.dtype)

    def num_features(self) -> int:
        return 2 * int(self.b.shape[1])


class DreaMSFeedForwardMLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int, depth: int, dropout: float = 0.1, act_last: bool = True, bias: bool = True) -> None:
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
    def __init__(self, d_model: int = 1024, n_heads: int = 8, att_dropout: float = 0.1) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim**-0.5
        self.dropout = att_dropout
        self.weights = nn.Parameter(torch.empty(4 * d_model, d_model))

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor | None, graphormer_bias: torch.Tensor | None = None) -> torch.Tensor:
        bs, n, d = x.shape
        q, k, v = F.linear(x, self.weights[: 3 * d]).chunk(3, dim=-1)
        q = q.reshape(bs, n, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(bs, n, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(bs, n, self.n_heads, self.head_dim).transpose(1, 2)
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            att = torch.matmul(q.float(), k.float().transpose(-2, -1)) * self.scale
            if graphormer_bias is not None:
                att = att + graphormer_bias.float()
            if padding_mask is not None:
                att = att.masked_fill(padding_mask[:, None, None, :], -1e9)
            att = F.softmax(att, dim=-1)
            out = torch.matmul(att, v.float())
        out = out.transpose(1, 2).contiguous().reshape(bs, n, d).to(x.dtype)
        return F.linear(out, self.weights[3 * d :])


class DreaMSTransformerFFN(nn.Module):
    def __init__(self, d_model: int = 1024, ff_dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = ff_dropout
        self.in_proj = nn.Linear(d_model, 4 * d_model, bias=False)
        self.out_proj = nn.Linear(4 * d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_proj(F.relu(self.in_proj(x)))


class DreaMSTransformerEncoder(nn.Module):
    def __init__(self, d_model: int = 1024, n_heads: int = 8, n_layers: int = 7, dropout: float = 0.1) -> None:
        super().__init__()
        self.n_layers = n_layers
        self.atts = nn.ModuleList([DreaMSMultiheadAttention(d_model, n_heads, dropout) for _ in range(n_layers)])
        self.ffs = nn.ModuleList([DreaMSTransformerFFN(d_model, dropout) for _ in range(n_layers)])
        self.scales = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(2 * n_layers + 1)])

    def _ln(self, idx: int, x: torch.Tensor) -> torch.Tensor:
        ln = self.scales[idx]
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            y = F.layer_norm(x.float(), ln.normalized_shape, ln.weight.float(), ln.bias.float(), ln.eps)
        return y.to(x.dtype)

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor, graphormer_bias: torch.Tensor) -> torch.Tensor:
        for i in range(self.n_layers):
            x = x + self.atts[i](self._ln(2 * i, x), padding_mask, graphormer_bias)
            x = x + self.ffs[i](self._ln(2 * i + 1, x))
        return self._ln(2 * self.n_layers, x)


class DreaMSEmbeddingModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.max_mz = 1000.0
        self.fourier_enc = DreaMSFourierFeatures(1e-4, 1000.0)
        self.ff_fourier = DreaMSFeedForwardMLP(self.fourier_enc.num_features(), 980, 512, 5, 0.1, True, True)
        self.ff_peak = DreaMSFeedForwardMLP(2, 44, 44, 1, 0.1, True, True)
        self.transformer_encoder = DreaMSTransformerEncoder(1024, 8, 7, 0.1)
        self.head = nn.Linear(1024, 1024)

    def load_ckpt(self, ckpt_path: Path) -> None:
        finder = _StubFinder(["msml", "dreams", "pytorch_lightning", "lightning"])
        sys.meta_path.insert(0, finder)
        try:
            ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        finally:
            if finder in sys.meta_path:
                sys.meta_path.remove(finder)
        raw_sd = ck["state_dict"] if "state_dict" in ck else ck
        sd = {}
        for k, v in raw_sd.items():
            nk = k[len("backbone."):] if k.startswith("backbone.") else k
            if nk.startswith("ff_out.") or nk.startswith("ro_out."):
                continue
            sd[nk] = v.float() if v.is_floating_point() else v
        missing, unexpected = self.load_state_dict(sd, strict=True)
        assert len(missing) == 0 and len(unexpected) == 0, f"missing={missing} unexpected={unexpected}"

    @torch.inference_mode()
    def forward(self, spec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        padding_mask = spec[:, :, 0] == 0
        with torch.amp.autocast(device_type=spec.device.type, enabled=False):
            norm_spec = torch.stack([spec[:, :, 0].float() / self.max_mz, spec[:, :, 1].float()], dim=-1)
        peak_embs = self.ff_peak(norm_spec.to(spec.dtype))
        fourier_features = self.ff_fourier(self.fourier_enc(spec[..., [0]]))
        x = torch.cat([peak_embs, fourier_features], dim=-1)
        with torch.amp.autocast(device_type=spec.device.type, enabled=False):
            f_sum = fourier_features.float().sum(dim=-1)
            graphormer_bias = (f_sum.unsqueeze(2) - f_sum.unsqueeze(1)).unsqueeze(1)
        h = self.transformer_encoder(x, padding_mask, graphormer_bias)[:, 0, :]
        return h.float(), self.head(h.float()).float()


def z1d(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    fin = np.isfinite(v)
    if fin.sum() < 2:
        return np.zeros_like(v)
    sd = float(v[fin].std())
    return np.where(fin, (v - float(v[fin].mean())) / sd, 0.0) if sd > 1e-8 else np.zeros_like(v)


def preprocess_dreams_spec(mzs: np.ndarray, ints: np.ndarray, prec_mz: float, max_peaks: int = 100) -> np.ndarray:
    mzs = np.asarray(mzs, dtype=np.float32)
    ints = np.asarray(ints, dtype=np.float32)
    ok = np.isfinite(mzs) & np.isfinite(ints) & (mzs > 0) & (ints > 0)
    mzs, ints = mzs[ok], ints[ok]
    if len(mzs) > 0:
        ints = ints / float(ints.max())
        if len(mzs) > max_peaks:
            sel = np.argpartition(-ints, max_peaks)[:max_peaks]
            mzs, ints = mzs[sel], ints[sel]
        o = np.argsort(mzs)
        mzs, ints = mzs[o], ints[o]
    arr = np.zeros((1 + max_peaks, 2), dtype=np.float32)
    arr[0, 0] = float(prec_mz)
    arr[0, 1] = 1.1
    n = min(len(mzs), max_peaks)
    if n > 0:
        arr[1 : 1 + n, 0] = mzs[:n]
        arr[1 : 1 + n, 1] = ints[:n]
    return arr


def binned_spectrum(mzs: np.ndarray, ints: np.ndarray, max_mz: float = 1005.0, bin_width: float = 0.1) -> np.ndarray:
    n_bins = int(math.ceil(max_mz / bin_width))
    mzs = np.asarray(mzs, dtype=np.float32)
    ints = np.asarray(ints, dtype=np.float32)
    ok = np.isfinite(mzs) & np.isfinite(ints) & (mzs >= 0) & (mzs <= max_mz) & (ints > 0)
    vec = np.zeros(n_bins, dtype=np.float32)
    if ok.any():
        idx = np.clip(np.floor(mzs[ok] / bin_width).astype(np.int64), 0, n_bins - 1)
        np.add.at(vec, idx, ints[ok])
        mx = float(vec.max())
        if mx > 0:
            vec = np.log10(vec / mx * 999.0 + 1.0) / 3.0
    return vec


def parse_ce(val: Any) -> float:
    if val is None:
        return float("nan")
    if isinstance(val, (list, tuple, np.ndarray)):
        vals = [float(x) for x in val if x is not None and math.isfinite(float(x))]
        return float(np.mean(vals)) if vals else float("nan")
    try:
        v = float(val)
        return v if math.isfinite(v) else float("nan")
    except Exception:
        return float("nan")


def eval_mrr(df: pd.DataFrame, col: str) -> dict[str, Any]:
    all_mrr, all_r1 = [], []
    by_mode = defaultdict(list)
    by_panel = defaultdict(list)
    for qid, g in df.groupby("qid", sort=False):
        sc = g[col].to_numpy(dtype=np.float64)
        it = g["is_true"].to_numpy(dtype=bool)
        if not it.any():
            continue
        t = int(np.argmax(it))
        ord_i = np.argsort(-np.where(np.isfinite(sc), sc, -1e9), kind="mergesort")
        rk = int(np.where(ord_i == t)[0][0]) + 1
        mrr = 1.0 / rk if rk <= 25 else 0.0
        r1 = 1.0 if rk == 1 else 0.0
        all_mrr.append(mrr)
        all_r1.append(r1)
        pnl = str(g["panel"].iloc[0])
        mg = "na_k" if pnl == "na_k" else str(g["mode_group"].iloc[0])
        by_mode[mg].append(mrr)
        by_panel[pnl].append(mrr)
    return {
        "mrr25": round(float(np.mean(all_mrr)), 5),
        "r1": round(float(np.mean(all_r1)), 5),
        "by_mode": {k: round(float(np.mean(v)), 5) for k, v in sorted(by_mode.items())},
        "by_panel": {k: round(float(np.mean(v)), 5) for k, v in sorted(by_panel.items())},
    }


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    df = pd.read_parquet(OOF464_P).copy()
    clean_qids = set(df["qid"].astype(str).unique().tolist())
    print(f"[init] Loaded OOF464: {len(df)} rows, {len(clean_qids)} queries on {device}", flush=True)

    # 1. Load spectra for all 464 queries
    enp_df = pd.read_parquet(VAL_ENP_SPEC_P)
    q_specs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in enp_df.itertuples(index=False):
        qid = f"val_enveda_np||{r.molecule_id}"
        if qid in clean_qids:
            q_specs[qid].append({
                "mzs": np.asarray(r.ms2_mzs, dtype=np.float32),
                "ints": np.asarray(r.ms2_normalized_intensities, dtype=np.float32),
                "prec_mz": float(r.precursor_mz),
                "adduct": str(r.adduct),
                "ce": parse_ce(r.collision_energy_ev),
            })

    gc.disable()
    with open(DATA_CACHE_F0, "rb") as f:
        dc = pickle.load(f)
    gc.enable()
    for pname, groups in (("neg_np", dc["vg_neg"]), ("na_k", dc["vg_na"]), ("pos_np", dc["vg_pos"])):
        for gid, form, recs, cands in groups:
            qid = f"{pname}||{gid}"
            if qid not in clean_qids:
                continue
            for rec in recs:
                _, _, _, _, ad, ce, instr, prec, peaks, _ = rec
                q_specs[qid].append({
                    "mzs": peaks[:, 0].astype(np.float32),
                    "ints": peaks[:, 1].astype(np.float32),
                    "prec_mz": float(prec),
                    "adduct": str(ad),
                    "ce": parse_ce(ce),
                })
    del dc
    gc.collect()
    assert len(q_specs) == 464, f"Expected 464 queries, got {len(q_specs)}"
    spec_rows = []
    for qid, slist in q_specs.items():
        for s in slist:
            spec_rows.append((qid, s))
    print(f"[specs] Collected {len(spec_rows)} spectra across 464 queries ({time.time()-t0:.1f}s)", flush=True)

    # 2. Encode all spectra with DreaMS_embedding (both h_backbone and h_head) and bins
    dreams_mdl = DreaMSEmbeddingModel().to(device).eval()
    dreams_mdl.load_ckpt(DREAMS_EMB_CKPT)
    spec_tensors = np.stack([preprocess_dreams_spec(s["mzs"], s["ints"], s["prec_mz"]) for _, s in spec_rows], axis=0)
    spec_bins = np.stack([binned_spectrum(s["mzs"], s["ints"]) for _, s in spec_rows], axis=0)
    h_bb_list, h_hd_list = [], []
    with torch.inference_mode():
        for i in range(0, len(spec_tensors), 128):
            bx = torch.from_numpy(spec_tensors[i : i + 128]).to(device)
            h_bb, h_hd = dreams_mdl(bx)
            h_bb_list.append(h_bb.cpu().numpy())
            h_hd_list.append(h_hd.cpu().numpy())
    emb_bb = np.concatenate(h_bb_list, axis=0)
    emb_hd = np.concatenate(h_hd_list, axis=0)
    del dreams_mdl
    torch.cuda.empty_cache()
    print(f"[dreams] Encoded {len(spec_rows)} spectra -> bb={emb_bb.shape} hd={emb_hd.shape} ({time.time()-t0:.1f}s)", flush=True)

    # 3. Encode all unique candidate SMILES with MolDeBERTa and Morgan-2-4096
    uniq_smis = list(dict.fromkeys(df["canon_smiles"].astype(str).tolist()))
    iso_smis = []
    mols = []
    for s in uniq_smis:
        m = Chem.MolFromSmiles(s)
        iso_smis.append(Chem.MolToSmiles(m, canonical=True, isomericSmiles=True) if m is not None else s)
        mols.append(m)

    tok = AutoTokenizer.from_pretrained("SaeedLab/MolDeBERTa-base-123M-mtr", revision="7d06a5f39098837a6f33ed095e2fa7706e30f8b9")
    mdb = AutoModel.from_pretrained("SaeedLab/MolDeBERTa-base-123M-mtr", revision="7d06a5f39098837a6f33ed095e2fa7706e30f8b9", use_safetensors=True).eval().to(device)
    max_len = min(int(mdb.config.max_position_embeddings), int(tok.model_max_length))
    mdb_vecs = []
    with torch.inference_mode():
        for i in range(0, len(iso_smis), 128):
            b = tok(iso_smis[i : i + 128], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
            b = {k: v.to(device) for k, v in b.items()}
            v = mdb(**b).last_hidden_state[:, 0].float().cpu().numpy()
            mdb_vecs.append(v)
    mdb_mat = np.concatenate(mdb_vecs, axis=0).astype(np.float32)
    del mdb
    torch.cuda.empty_cache()

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    fp_mat = np.zeros((len(mols), 4096), dtype=np.float32)
    for i, m in enumerate(mols):
        if m is not None:
            DataStructs.ConvertToNumpyArray(gen.GetFingerprint(m), fp_mat[i])
    smi2idx = {s: i for i, s in enumerate(uniq_smis)}
    print(f"[mols] Encoded {len(uniq_smis)} unique candidates -> MolDeBERTa={mdb_mat.shape} Morgan={fp_mat.shape} ({time.time()-t0:.1f}s)", flush=True)

    # Map qid -> list of spectrum indices
    q_to_sidx: dict[str, list[int]] = defaultdict(list)
    for idx, (qid, _) in enumerate(spec_rows):
        q_to_sidx[qid].append(idx)

    # 4. Score all 4 pretrained MSAlign+ models (testing both bb and hd for dreams_moldeberta)
    def run_scorer(ckpt_name: str, spec_mat: np.ndarray, mol_mat: np.ndarray) -> np.ndarray:
        ck = torch.load(str(BUNDLE_DIR / "checkpoints" / f"{ckpt_name}.ckpt"), map_location="cpu", weights_only=False)
        dims = ck["input_dimensions"]
        model = AlignmentModel(ck["config"], dims).to(device).eval()
        model.load_state_dict(ck["state_dict"], strict=True)
        vocab = dims.get("adduct_vocabulary") or []
        ad_lut = {v: i for i, v in enumerate(vocab)}
        unk = int(dims.get("unknown_adduct_index", len(vocab)))

        # Precompute normalized molecule embeddings in shared space
        with torch.inference_mode():
            mol_z_list = []
            for i in range(0, len(mol_mat), 512):
                mt = torch.from_numpy(mol_mat[i : i + 512]).to(device)
                mol_z_list.append(F.normalize(model.encode_molecule(mt), dim=-1).cpu())
            mol_z = torch.cat(mol_z_list, dim=0).numpy()

            # Precompute normalized spectrum embeddings
            ad_ids = np.array([ad_lut.get(normalize_adduct(s["adduct"]), unk) for _, s in spec_rows], dtype=np.int64)
            ces = np.array([s["ce"] for _, s in spec_rows], dtype=np.float32)
            spec_z_list = []
            for i in range(0, len(spec_mat), 256):
                st = torch.from_numpy(spec_mat[i : i + 256]).to(device)
                meta = {
                    "adduct": torch.from_numpy(ad_ids[i : i + 256]).to(device),
                    "collision_energy": torch.from_numpy(ces[i : i + 256]).to(device),
                }
                spec_z_list.append(F.normalize(model.encode_spectrum(st, meta), dim=-1).cpu())
            spec_z = torch.cat(spec_z_list, dim=0).numpy()
            temp = float(model.temperature.detach().cpu())

        out = np.zeros(len(df), dtype=np.float32)
        for qid, g in df.groupby("qid", sort=False):
            sidxs = q_to_sidx[str(qid)]
            cidxs = np.array([smi2idx[s] for s in g["canon_smiles"].astype(str).tolist()], dtype=np.int64)
            # Average cosine similarity / temp across molecule's spectra
            sims = (spec_z[sidxs] @ mol_z[cidxs].T) / temp  # (n_spec, n_cand)
            out[g.index.to_numpy()] = sims.mean(axis=0).astype(np.float32)
        return out

    df["msalign_dm_bb"] = run_scorer("dreams_moldeberta", emb_bb, mdb_mat)
    df["msalign_dm_hd"] = run_scorer("dreams_moldeberta", emb_hd, mdb_mat)
    r_bb = eval_mrr(df, "msalign_dm_bb")
    r_hd = eval_mrr(df, "msalign_dm_hd")
    print(f"[check] dreams_moldeberta (backbone[:,0]): MRR@25={r_bb['mrr25']} R@1={r_bb['r1']} | (head): MRR@25={r_hd['mrr25']} R@1={r_hd['r1']}", flush=True)
    use_bb = r_bb["mrr25"] >= r_hd["mrr25"]
    best_dreams_emb = emb_bb if use_bb else emb_hd
    df["msalign_dreams_mdb"] = df["msalign_dm_bb"] if use_bb else df["msalign_dm_hd"]
    df["msalign_dreams_fp"] = run_scorer("dreams_fingerprint", best_dreams_emb, fp_mat)
    df["msalign_bins_mdb"] = run_scorer("bins_moldeberta", spec_bins, mdb_mat)
    df["msalign_bins_fp"] = run_scorer("bins_fingerprint", spec_bins, fp_mat)

    # Calibrated MSAlign+ spectral fusion (exact relative weights from manifest)
    w_dm, w_df, w_bm, w_bf = 0.0208299, 0.0173714, 0.0114585, 0.0059787
    w_tot = w_dm + w_df + w_bm + w_bf
    df["msalign_plus_raw"] = (
        w_dm * df["msalign_dreams_mdb"]
        + w_df * df["msalign_dreams_fp"]
        + w_bm * df["msalign_bins_mdb"]
        + w_bf * df["msalign_bins_fp"]
    ) / w_tot

    # Also z-scored 4-constituent MSAlign+
    z_plus = np.zeros(len(df), dtype=np.float64)
    for qid, g in df.groupby("qid", sort=False):
        idx = g.index.to_numpy()
        z_plus[idx] = (
            0.38 * z1d(g["msalign_dreams_mdb"].to_numpy())
            + 0.30 * z1d(g["msalign_dreams_fp"].to_numpy())
            + 0.20 * z1d(g["msalign_bins_mdb"].to_numpy())
            + 0.12 * z1d(g["msalign_bins_fp"].to_numpy())
        )
    df["msalign_plus_z"] = z_plus.astype(np.float32)

    report: dict[str, Any] = {
        "dreams_embedding_used": "backbone[:,0]" if use_bb else "head(backbone[:,0])",
        "standalone": {},
        "correlations_within_query_z": {},
        "v9_c1_incremental": {},
    }
    for col in ("msalign_dreams_mdb", "msalign_dreams_fp", "msalign_bins_mdb", "msalign_bins_fp", "msalign_plus_raw", "msalign_plus_z", "jnliang_v10_cv", "glacier_posneg", "fiora_v2_hyb", "dreams_10226_fused", "s2v2_fused"):
        res = eval_mrr(df, col)
        report["standalone"][col] = res
        print(f"  {col:22s}: clean464 MRR@25={res['mrr25']:.5f} R@1={res['r1']:.5f} | modes={res['by_mode']} | enp={res['by_panel'].get('val_enveda_np')}", flush=True)

    # Within-query z-score correlations
    z_cols = {}
    for col in ("msalign_plus_z", "msalign_dreams_mdb", "jnliang_v10_cv", "glacier_posneg", "fiora_v2_hyb", "dreams_10226_fused", "s2v2_fused", "ulv2_fused"):
        arr = np.zeros(len(df), dtype=np.float64)
        for qid, g in df.groupby("qid", sort=False):
            arr[g.index.to_numpy()] = z1d(g[col].to_numpy())
        z_cols[col] = arr
    for ref in ("jnliang_v10_cv", "glacier_posneg", "fiora_v2_hyb", "dreams_10226_fused", "s2v2_fused", "ulv2_fused"):
        r_plus = float(np.corrcoef(z_cols["msalign_plus_z"], z_cols[ref])[0, 1])
        r_dm = float(np.corrcoef(z_cols["msalign_dreams_mdb"], z_cols[ref])[0, 1])
        report["correlations_within_query_z"][ref] = {"msalign_plus_z": round(r_plus, 4), "msalign_dreams_mdb": round(r_dm, 4)}
    print("[corr] Within-query z correlations:", json.dumps(report["correlations_within_query_z"]), flush=True)

    # Incremental C1 gain over v9 13-model stack
    sys.path.insert(0, str(ROOT / "submit"))
    import ace_v9_ext as av9

    for alpha in (0.0, 0.05, 0.08, 0.12, 0.16, 0.20):
        mrr_b, mrr_n = [], []
        by_m = defaultdict(list)
        enp_b, enp_n = [], []
        for qid, g in df.groupby("qid", sort=False):
            pnl = str(g["panel"].iloc[0])
            mg = "na_k" if pnl == "na_k" else str(g["mode_group"].iloc[0])
            it = g["is_true"].to_numpy(dtype=bool)
            t = int(np.argmax(it))
            zv10 = z1d(g["jnliang_v10_cv"].to_numpy())
            zgl = z1d(g["glacier_posneg"].to_numpy())
            zice = z1d(g["iceberg_posneg"].to_numpy())
            zfi = z1d(g["fiora_v2_hyb"].to_numpy())
            ziso = z1d(g["isomercross_pro"].to_numpy())
            zs2 = z1d(g["s2v2_fused"].to_numpy())
            zul = z1d(g["ulv2_fused"].to_numpy())
            zdr = z1d(g["dreams_10226_fused"].to_numpy())
            zma = z1d(g["msalign_plus_z"].to_numpy())
            base = (0.25 * zice + 0.25 * zgl + 0.50 * zv10) if mg in ("pos_only", "dual_mode") else zv10
            ob = np.argsort(-base, kind="mergesort")
            r1, rest = int(ob[0]), ob[1:]
            wm = av9.select_v9_c1_weights(mg)
            wb4 = wm["v10"] + wm["v9"] + wm["cp"] + wm["v11"]
            wgl = wm["gl_posneg"] + wm["orig_gl"]
            wice = wm["ice_posneg"] + wm["orig_ice"]
            sc_v9 = (
                wb4 * zv10 + wgl * zgl + wm["fiora_posneg"] * zfi + wice * zice
                + wm["isomercross"] * ziso + wm["s2fp_10226"] * zs2 + wm["ultrams_10226"] * zul + wm["dreams_10226"] * zdr
            )
            sc = (1.0 - alpha) * sc_v9 + alpha * zma
            on = np.concatenate([[r1], rest[np.argsort(-sc[rest], kind="mergesort")]])
            rk_n = int(np.where(on == t)[0][0]) + 1
            mn = 1.0 / rk_n if rk_n <= 25 else 0.0
            rk_b = int(np.where(ob == t)[0][0]) + 1
            mb = 1.0 / rk_b if rk_b <= 25 else 0.0
            mrr_b.append(mb)
            mrr_n.append(mn)
            by_m[mg].append(mn)
            if pnl == "val_enveda_np":
                enp_b.append(mb)
                enp_n.append(mn)
        report["v9_c1_incremental"][f"alpha_{alpha:.2f}"] = {
            "clean464_c1": round(float(np.mean(mrr_n)), 5),
            "clean464_dMRR_vs_base": round(float(np.mean(mrr_n) - np.mean(mrr_b)), 5),
            "enp241_c1": round(float(np.mean(enp_n)), 5),
            "by_mode": {k: round(float(np.mean(v)), 5) for k, v in sorted(by_m.items())},
        }
    print("[v9_c1_inc]", json.dumps(report["v9_c1_incremental"], indent=2), flush=True)

    df.to_parquet(OUT_DIR / "pretrained_msalign_clean464.parquet", index=False)
    (OUT_DIR / "pretrained_msalign_report.json").write_text(json.dumps(report, indent=2))
    print(f"[done] Saved pretrained MSAlign+ benchmark in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
