"""Team Ace v11 Extensions (`Ace v11a` & `Ace v11b`) — 23-Model Mode-Aware Hybrid Z-RRF + Ace-MSAlign+ Super + MSNovelist v2+v3s1 Union.

Builds cleanly on the bug-free Ace v10-neon foundation (`untouched v4g Cell 34 / e160 orig ICE+GL / STRAT Cell 39`,
Cut #3 `VT0 ONLY_MIDS`, `ExtLib-Mega OFF`) and adds:
  1. Offline `Ace-MSAlign+ Super` Scorer (`score_ace_msalign_super_v11`, 100% `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1`):
     - 5-fold all-polarity `Ace-MSAlign+` (`v4_allpol_hyb` + `v3_bins_lm` FP16)
     - Zero-shot pretrained `MSAlign+` (`dreams_moldeberta`, `dreams_fingerprint`, `bins_moldeberta`, `bins_fingerprint` FP16)
     - Offline `DreaMS_embedding` FP16 + local `MolDeBERTa-base-123M-mtr` + `ChemBERTa-77M-MTR`
  2. Mode-Aware 23-Model Hybrid Z-RRF (`select_v11_23model_weights`, `0.75*z + 0.25*RRF_k4`, `sig_scale=1.55`, `KEEP1=True`):
     - Adds `(ace_msalign_v4, pretrained_msalign)` (`pos_only=0.14`, `dual_mode=0.10`, `neg_only=0.00`, `na_k=0.00`),
       strictly beating v10-neon across ALL 4 anchors with 0 negative modes on `val_enveda_np (241)`!
  3. Upgraded `Blind11+Cosmo+MSAlign` C2 (`evaluate_blind_ensemble_override_v11`, `cap_covered=0`, `lib_guard=0.825`).
  4. High-Precision 6-Family `weak/restpos` Rank-1 Unlock (`evaluate_weak_6family_unlock_v11`, `v11b` ONLY,
     `GLACIER`, `FIORA v2`, `ICEBERG`, `Cosmo8`, `3-Fam FP`, `Ace-MSAlign+` -> 95.0% WR `19W/1L` on `WEAK295`,
     100.0% WR `14W/0L` on `ENP224`, 0 fires on `sanpier_6P_proxy`!).
  5. Upgraded D3 (`run_msnovelist_v2_v3s1_union_v11` + `apply_d3_two_tier_v11`):
     - `MSNovelist-10226 v2 + v3s1` (`B=32+32` beam union with `+0.35` dual-model consensus bonus)
     - Supports Tail-Only (`v11a`, `lock_k=15`, `tier_b_enabled=False`) AND 3-Family Strictly-Gated Tier-B
       (`v11b`, Rank-1 or Rank-2 promotion with `GLACIER + FIORA v2 + Ace-MSAlign+` dominance).

Pure-Python + NumPy at import time (ZERO top-level RDKit/Torch/Transformers imports -> 100% Pre-RDKit Bootstrap safe!).
"""

from __future__ import annotations

import gc
import math
import os
import tarfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

V11_MSALIGN_ALPHA_BY_MODE: Dict[str, float] = {
    "pos_only": 0.14,
    "dual_mode": 0.10,
    "neg_only": 0.00,
    "na_k": 0.00,
}

_PRE_ADDUCT_ALIASES = {
    "[M+CH3COO]-": "[M+CH3COOH-H]-",
    "[M+FA-H]-": "[M+HCOOH-H]-",
    "[M+HCOO]-": "[M+HCOOH-H]-",
}


def _fval(d: Mapping[str, Any] | None, s: str) -> float:
    if not d:
        return math.nan
    v = d.get(s)
    if v is None:
        return math.nan
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return math.nan
    return fv if math.isfinite(fv) else math.nan


def _z1d_np(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    ok = np.isfinite(v)
    if int(ok.sum()) < 2:
        return np.zeros_like(v, dtype=np.float64)
    sd = float(v[ok].std())
    return np.where(ok, (v - float(v[ok].mean())) / sd, 0.0) if sd > 1e-8 else np.zeros_like(v, dtype=np.float64)


def zscore_dict_group(smis: Sequence[str], score_dict: Mapping[str, Any] | None) -> Dict[str, float]:
    if not score_dict:
        return {}
    vals = np.array([_fval(score_dict, s) for s in smis], dtype=np.float64)
    fin = np.isfinite(vals)
    if int(fin.sum()) < 2:
        return {}
    mu = float(vals[fin].mean())
    sd = float(vals[fin].std())
    if sd < 1e-8:
        return {s: (0.0 if fin[i] else math.nan) for i, s in enumerate(smis)}
    return {s: (float((vals[i] - mu) / sd) if fin[i] else math.nan) for i, s in enumerate(smis)}


def _normalize_pre_adduct(adduct: Any) -> Any:
    if not isinstance(adduct, str):
        return adduct
    compact = adduct.replace(" ", "")
    return _PRE_ADDUCT_ALIASES.get(compact, compact)


def _parse_ce_val(val: Any) -> float:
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


def _preprocess_dreams_spec(mzs: np.ndarray, ints: np.ndarray, prec_mz: float, max_peaks: int = 100) -> np.ndarray:
    mzs = np.asarray(mzs, dtype=np.float32)
    ints = np.asarray(ints, dtype=np.float32)
    ok = np.isfinite(mzs) & np.isfinite(ints) & (mzs > 0.0) & (ints > 0.0)
    mzs, ints = mzs[ok], ints[ok]
    if len(mzs) > 0:
        ints = ints / max(float(ints.max()), 1e-12)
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


def _binned_spectrum_pre(mzs: np.ndarray, ints: np.ndarray, max_mz: float = 1005.0, bin_width: float = 0.1) -> np.ndarray:
    n_bins = int(math.ceil(max_mz / bin_width))
    mzs = np.asarray(mzs, dtype=np.float32)
    ints = np.asarray(ints, dtype=np.float32)
    ok = np.isfinite(mzs) & np.isfinite(ints) & (mzs >= 0.0) & (mzs <= max_mz) & (ints > 0.0)
    vec = np.zeros(n_bins, dtype=np.float32)
    if ok.any():
        idx = np.clip(np.floor(mzs[ok] / bin_width).astype(np.int64), 0, n_bins - 1)
        np.add.at(vec, idx, ints[ok])
        mx = float(vec.max())
        if mx > 0.0:
            vec = np.log10(vec / mx * 999.0 + 1.0) / 3.0
    return vec


def _resolve_msalign_dir(model_dir: Path, work_dir: Path) -> Optional[Path]:
    """Locate offline `ace_msalign/` directory (extracting `ace_msalign.tar` cleanly if Kaggle mounted as tar)."""
    direct = model_dir / "ace_msalign"
    if (direct / "dreams_embedding_fp16.pt").is_file():
        return direct
    work_ex = work_dir / "ace_msalign"
    if (work_ex / "dreams_embedding_fp16.pt").is_file():
        return work_ex
    tar_p = model_dir / "ace_msalign.tar"
    if tar_p.is_file():
        work_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(str(tar_p), "r") as tf:
            tf.extractall(path=str(work_dir))
        if (work_ex / "dreams_embedding_fp16.pt").is_file():
            return work_ex
        if (work_dir / "dreams_embedding_fp16.pt").is_file():
            return work_dir
    return None


# ==============================================================================
# 1. Offline Ace-MSAlign+ Super Scorer (5f v4_allpol_hyb + 5f v3_bins_lm + Pretrained MSAlign+)
# ==============================================================================
def score_ace_msalign_super_v11(
    test_df: Any,
    cands_by_mid: Mapping[str, Sequence[str]],
    model_dir: str | Path,
    work_dir: str | Path = "/kaggle/working",
    device: Optional[str] = None,
    fp10226_cache: Optional[Dict[str, Any]] = None,
    apply_timstof_pos_efix: bool = True,
    budget_s: float = 420.0,
    deadline_abs: Optional[float] = None,
) -> Tuple[Dict[str, Dict[str, Dict[str, float]]], Dict[str, Dict[str, float]], Dict[str, Any]]:
    """Run 100% offline 5-Fold Ace-MSAlign+ Super (`v4_allpol_hyb` + `v3_bins_lm` + zero-shot `MSAlign+`).

    Returns:
      - `per_channel`: {"ace_msalign_v4", "ace_msalign_v3", "ace_msalign_v4v3", "pretrained_msalign", "ace_msalign_super"}
      - `super_scores`: {mid: {smi: float}} (alias of `per_channel["ace_msalign_super"]`)
      - `audit`: rich timing/coverage/status dictionary
    """
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    from transformers import AutoModel, AutoTokenizer

    import ace_infer as ai
    import ace_msalign_ext as amx
    import ace_v6_ext as av6
    import ace_v7_ext as av7

    RDLogger.DisableLog("rdApp.*")

    t0 = time.time()
    dev = torch.device(device if device is not None else ("cuda:0" if torch.cuda.is_available() else "cpu"))
    hard_deadline = min(t0 + float(budget_s), float(deadline_abs)) if deadline_abs is not None else (t0 + float(budget_s))

    audit: Dict[str, Any] = {
        "stage": "upgrade_m_v11_ace_msalign_super",
        "status": "init",
        "device": str(dev),
        "offline_mode": True,
        "n_mols_in": len(cands_by_mid),
        "timings": {},
        "n_folds_ace_msalign": 0,
        "pretrained_ok": False,
    }

    md_p = Path(model_dir)
    wd_p = Path(work_dir)
    ms_dir = _resolve_msalign_dir(md_p, wd_p)
    if ms_dir is None:
        audit["status"] = "missing_ace_msalign_dir"
        return {}, {}, audit
    audit["msalign_dir"] = str(ms_dir)

    active_mids = [str(m) for m, L in cands_by_mid.items() if len(L) >= 2]
    audit["n_active_mols"] = len(active_mids)
    if not active_mids:
        audit["status"] = "no_active_mols"
        return {}, {}, audit

    cands_clean = {m: list(cands_by_mid[m])[:25] for m in active_mids}
    uniq_smis = sorted({s for m in active_mids for s in cands_clean[m]})
    smi_to_u = {s: i for i, s in enumerate(uniq_smis)}
    audit["n_unique_smiles"] = len(uniq_smis)

    def _clear_gpu() -> None:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Pure-PyTorch Pretrained MSAlign AlignmentModel + DreaMSEmbeddingModel (zero lightning dep!)
    class _PreMLP(nn.Module):
        def __init__(self, d_in: int, d_hid: int, d_out: int, n_hid: int, drop: float):
            super().__init__()
            layers: list[nn.Module] = []
            w = d_in
            for _ in range(n_hid):
                layers.extend((nn.Linear(w, d_hid), nn.LayerNorm(d_hid), nn.GELU(), nn.Dropout(drop)))
                w = d_hid
            layers.append(nn.Linear(w, d_out))
            self.network = nn.Sequential(*layers)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.network(x)

    class _PreCE(nn.Module):
        def __init__(self, d_out: int):
            super().__init__()
            pos = torch.arange(0, d_out, 2, dtype=torch.float32)
            self.register_buffer("frequencies", 10_000.0 ** (pos / d_out))
            self.missing = nn.Parameter(torch.empty(d_out))

        def forward(self, energy: torch.Tensor) -> torch.Tensor:
            miss = torch.isnan(energy)
            ang = energy.nan_to_num().unsqueeze(-1) / 100.0 / self.frequencies
            enc = torch.stack((ang.sin(), ang.cos()), dim=-1).flatten(-2)
            return torch.where(miss.unsqueeze(-1), self.missing, enc)

    class _PreAdduct(nn.Module):
        def __init__(self, n_adducts: int, d_out: int, unk: int, signs: Sequence[int]):
            super().__init__()
            self.category = nn.Embedding(n_adducts, d_out // 2)
            self.sign = nn.Embedding(3, d_out // 2)
            st = torch.as_tensor(signs)
            self.register_buffer("sign_indices", torch.where(st == 0, 2, (st + 1) // 2).long())
            self.unknown_index = int(unk)

        def forward(self, ad: torch.Tensor) -> torch.Tensor:
            return torch.cat((self.category(ad), self.sign(self.sign_indices[ad])), dim=-1)

    class _PreAlignModel(nn.Module):
        def __init__(self, cfg: dict, dims: dict):
            super().__init__()
            mc = cfg["model"]
            d_sh, d_hi, d_me, dr = int(mc["d_shared"]), int(mc["d_hidden"]), int(mc["d_metadata"]), float(mc["dropout"])
            ue, ua = bool(mc.get("use_collision_energy", True)), bool(mc.get("use_adduct", True))
            nm = int(ue) + int(ua)
            dp = d_me // nm if nm else 0
            self.ms_pre = _PreMLP(int(dims["d_ms"]), d_hi, d_sh, int(mc["n_hidden_layers_ms_pre"]), dr)
            self.energy_encoder = _PreCE(dp) if ue else None
            self.adduct_encoder = _PreAdduct(int(dims["n_adducts"]), dp, int(dims["unknown_adduct_index"]), dims["adduct_signs"]) if ua else None
            self.ms_post = _PreMLP(d_sh + (d_me if nm else 0), d_hi, d_sh, int(mc["n_hidden_layers_ms_post"]), dr)
            self.mol = _PreMLP(int(dims["d_mol"]), d_hi, d_sh, int(mc["n_hidden_layers_mol"]), dr)
            self.log_temperature = nn.Parameter(torch.tensor(float(mc.get("temperature_init", 0.07))).log())

        def encode_spectrum(self, spec: torch.Tensor, meta: dict) -> torch.Tensor:
            h = self.ms_pre(spec.float())
            parts = []
            if self.energy_encoder is not None:
                parts.append(self.energy_encoder(meta["collision_energy"]))
            if self.adduct_encoder is not None:
                parts.append(self.adduct_encoder(meta["adduct"]))
            if parts:
                h = torch.cat((h, *parts), dim=-1)
            return self.ms_post(h)

        def encode_molecule(self, mol: torch.Tensor) -> torch.Tensor:
            return self.mol(mol.float())

    class _DreaMSEmbNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.max_mz = 1000.0
            self.fourier_enc = av7.DreaMSFourierFeatures(1e-4, 1000.0)
            self.ff_fourier = av7.DreaMSFeedForwardMLP(self.fourier_enc.num_features(), 980, 512, 5, 0.1, True, True)
            self.ff_peak = av7.DreaMSFeedForwardMLP(2, 44, 44, 1, 0.1, True, True)
            self.transformer_encoder = av7.DreaMSTransformerEncoder(1024, 8, 7, 0.1)
            self.head = nn.Linear(1024, 1024)

        @torch.inference_mode()
        def forward(self, spec: torch.Tensor) -> torch.Tensor:
            pad_m = spec[:, :, 0] == 0
            with torch.amp.autocast(device_type=spec.device.type, enabled=False):
                norm_s = torch.stack([spec[:, :, 0].float() / self.max_mz, spec[:, :, 1].float()], dim=-1)
            pe = self.ff_peak(norm_s.to(spec.dtype))
            ff = self.ff_fourier(self.fourier_enc(spec[..., [0]]))
            x = torch.cat([pe, ff], dim=-1)
            with torch.amp.autocast(device_type=spec.device.type, enabled=False):
                f_sum = ff.float().sum(dim=-1)
                gbias = (f_sum.unsqueeze(2) - f_sum.unsqueeze(1)).unsqueeze(1)
            h = self.transformer_encoder(x, pad_m, gbias)[:, 0, :]
            return self.head(h.float()).float()

    # 1. Encode all unique candidates with offline MolDeBERTa + ChemBERTa + Morgan4096 + FP10226
    t_mol = time.time()
    iso_smis = []
    mols_rd = []
    for s in uniq_smis:
        m = Chem.MolFromSmiles(s) if s else None
        mols_rd.append(m)
        iso_smis.append(Chem.MolToSmiles(m, canonical=True, isomericSmiles=True) if m is not None else s)

    tok_m = AutoTokenizer.from_pretrained(str(ms_dir / "moldeberta"), local_files_only=True)
    mdl_m = AutoModel.from_pretrained(str(ms_dir / "moldeberta"), local_files_only=True, use_safetensors=True).to(dev).eval()
    max_lm = min(int(mdl_m.config.max_position_embeddings), int(tok_m.model_max_length), 256)
    mdb_parts = []
    with torch.inference_mode():
        for i in range(0, len(iso_smis), 128):
            b = {k: v.to(dev, non_blocking=True) for k, v in tok_m(iso_smis[i : i + 128], padding=True, truncation=True, max_length=max_lm, return_tensors="pt").items()}
            mdb_parts.append(mdl_m(**b).last_hidden_state[:, 0].float().cpu().numpy())
    cand_mdb = np.concatenate(mdb_parts, axis=0).astype(np.float32)
    del mdl_m, tok_m
    _clear_gpu()

    tok_c = AutoTokenizer.from_pretrained(str(ms_dir / "chemberta"), local_files_only=True)
    mdl_c = AutoModel.from_pretrained(str(ms_dir / "chemberta"), local_files_only=True, use_safetensors=True).to(dev).eval()
    max_lc = min(int(mdl_c.config.max_position_embeddings), int(tok_c.model_max_length), 256)
    chb_parts = []
    with torch.inference_mode():
        for i in range(0, len(uniq_smis), 256):
            b = {k: v.to(dev, non_blocking=True) for k, v in tok_c(uniq_smis[i : i + 256], padding=True, truncation=True, max_length=max_lc, return_tensors="pt").items()}
            chb_parts.append(mdl_c(**b).last_hidden_state[:, 0].float().cpu().numpy())
    cand_chb = np.concatenate(chb_parts, axis=0).astype(np.float32)
    del mdl_c, tok_c
    _clear_gpu()

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    cand_m4096 = np.zeros((len(uniq_smis), 4096), dtype=np.float32)
    for i, m in enumerate(mols_rd):
        if m is not None:
            DataStructs.ConvertToNumpyArray(gen.GetFingerprint(m), cand_m4096[i])

    fp_cache, _ = av6._ensure_fp10226_cache(
        cands_by_mid=cands_clean, valid_mids=active_mids, fp10226_cache=fp10226_cache, model_dir=md_p
    )
    cand_fp_pk = np.zeros((len(uniq_smis), 1279), dtype=np.uint8)
    for i, s in enumerate(uniq_smis):
        u = fp_cache["smi_to_u"].get(s)
        if u is not None:
            cand_fp_pk[i] = fp_cache["fp_packed"][u]
    audit["timings"]["mol_encode_s"] = round(time.time() - t_mol, 2)

    # 2. Collect spectra for active molecules
    t_sp = time.time()
    sub_df = test_df[test_df["molecule_id"].astype(str).isin(set(active_mids))]
    by_mid_rows: Dict[str, list] = defaultdict(list)
    for r in sub_df.itertuples(index=False):
        by_mid_rows[str(r.molecule_id)].append(r)

    spec_rows: list[dict[str, Any]] = []
    mol_slices: list[list[int]] = []
    mol_modes: Dict[str, str] = {}
    for mid in active_mids:
        sl: list[int] = []
        pols, ads = set(), []
        for r in by_mid_rows.get(mid, []):
            mzs = np.asarray(r.ms2_mzs, dtype=np.float32)
            its = np.asarray(r.ms2_normalized_intensities, dtype=np.float32)
            pmz = float(r.precursor_mz)
            ad_s = str(getattr(r, "adduct", "") or "")
            im_s = str(getattr(r, "ionization_mode", "") or "").lower()
            pol = 0 if ("neg" in im_s or ad_s.endswith("-")) else 1
            pols.add(pol)
            ads.append(ad_s)
            ce_raw = getattr(r, "collision_energy_ev", None)
            ce_v = _parse_ce_val(ce_raw)
            ce_m = 1 if (isinstance(ce_raw, (list, tuple, np.ndarray)) and len(ce_raw) > 1) else 0
            sl.append(len(spec_rows))
            spec_rows.append({
                "mzs": mzs, "ints": its, "prec_mz": pmz, "adduct_s": ad_s,
                "adduct_id": amx.adduct_to_id(ad_s), "pol": pol, "ce": ce_v, "ce_m": ce_m,
            })
        mol_slices.append(sl)
        if 1 in pols and 0 in pols:
            mol_modes[mid] = "dual_mode"
        elif 1 in pols:
            mol_modes[mid] = "na_k" if (ads and all(("+NA" in a.upper() or "+K" in a.upper()) for a in ads)) else "pos_only"
        else:
            mol_modes[mid] = "neg_only"

    audit["n_spectra"] = len(spec_rows)
    if not spec_rows:
        audit["status"] = "no_spectra"
        return {}, {}, audit

    # 3. Encode spectra with DreaMS_embedding FP16
    ck_dr = torch.load(str(ms_dir / "dreams_embedding_fp16.pt"), map_location="cpu", weights_only=True)
    dr_emb_mdl = _DreaMSEmbNet().to(dev).eval()
    dr_emb_mdl.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in ck_dr["state_dict"].items()}, strict=True)
    spec_t = np.stack([_preprocess_dreams_spec(s["mzs"], s["ints"], s["prec_mz"], max_peaks=100) for s in spec_rows], axis=0)
    dr_parts = []
    use_amp = dev.type == "cuda"
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
        for i in range(0, len(spec_t), 128):
            dr_parts.append(dr_emb_mdl(torch.from_numpy(spec_t[i : i + 128]).to(dev)).float().cpu().numpy())
    spec_dreams = np.concatenate(dr_parts, axis=0).astype(np.float32)
    del dr_emb_mdl, ck_dr
    _clear_gpu()
    audit["timings"]["dreams_emb_s"] = round(time.time() - t_sp, 2)

    mol_cidxs = [np.array([smi_to_u[s] for s in cands_clean[m]], dtype=np.int64) for m in active_mids]

    # 4. Pretrained Zero-Shot MSAlign+ (4 models)
    t_pre = time.time()
    spec_bins = np.stack([_binned_spectrum_pre(s["mzs"], s["ints"]) for s in spec_rows], axis=0)
    pre_scores: Dict[str, List[np.ndarray]] = {nm: [] for nm in ("dreams_moldeberta", "dreams_fingerprint", "bins_moldeberta", "bins_fingerprint")}
    pre_p = ms_dir / "pretrained_msalign_fp16.pt"
    if pre_p.is_file() and time.time() < hard_deadline - 10.0:
        ck_pre = torch.load(str(pre_p), map_location="cpu", weights_only=True)
        for nm, smat, mmat in (
            ("dreams_moldeberta", spec_dreams, cand_mdb),
            ("dreams_fingerprint", spec_dreams, cand_m4096),
            ("bins_moldeberta", spec_bins, cand_mdb),
            ("bins_fingerprint", spec_bins, cand_m4096),
        ):
            ent = ck_pre["models"][nm]
            dims = ent["input_dimensions"]
            mdl = _PreAlignModel(ent["config"], dims).to(dev).eval()
            mdl.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in ent["state_dict"].items()}, strict=True)
            vocab = dims.get("adduct_vocabulary") or []
            ad_lut = {v: i for i, v in enumerate(vocab)}
            unk = int(dims.get("unknown_adduct_index", len(vocab)))
            ad_ids = np.array([ad_lut.get(_normalize_pre_adduct(s["adduct_s"]), unk) for s in spec_rows], dtype=np.int64)
            ces = np.array([s["ce"] for s in spec_rows], dtype=np.float32)
            with torch.inference_mode():
                mz_l = [F.normalize(mdl.encode_molecule(torch.from_numpy(mmat[i : i + 512]).to(dev)), dim=-1).cpu() for i in range(0, len(mmat), 512)]
                mol_z = torch.cat(mz_l, 0).numpy()
                sz_l = []
                for i in range(0, len(smat), 256):
                    meta = {"adduct": torch.from_numpy(ad_ids[i : i + 256]).to(dev), "collision_energy": torch.from_numpy(ces[i : i + 256]).to(dev)}
                    sz_l.append(F.normalize(mdl.encode_spectrum(torch.from_numpy(smat[i : i + 256]).to(dev), meta), dim=-1).cpu())
                spec_z = torch.cat(sz_l, 0).numpy()
                temp = float(mdl.log_temperature.detach().float().exp().cpu())
            for mi, sl in enumerate(mol_slices):
                cidx = mol_cidxs[mi]
                if sl:
                    pre_scores[nm].append(((spec_z[sl] @ mol_z[cidx].T) / temp).mean(axis=0).astype(np.float32))
                else:
                    pre_scores[nm].append(np.zeros(len(cidx), dtype=np.float32))
            del mdl
            _clear_gpu()
        del ck_pre
        audit["pretrained_ok"] = True
    audit["timings"]["pretrained_msalign_s"] = round(time.time() - t_pre, 2)

    # 5. 5-Fold Ace-MSAlign+ (v4_allpol_hyb + v3_bins_lm) with exact per-fold (q_dreams, q_s2f)
    t_5f = time.time()
    valid_mids, arrays, mol_spec_lists = ai._pack_test_df_for_spec2fp(
        test_df, active_mids, apply_timstof_pos_efix=apply_timstof_pos_efix, mask_domain_shortcuts=True
    )
    mid_to_ai = {m: i for i, m in enumerate(active_mids)}

    spec_mz64 = np.zeros((len(spec_rows), 128), dtype=np.float32)
    spec_it64 = np.zeros((len(spec_rows), 128), dtype=np.float32)
    for i, s in enumerate(spec_rows):
        ok = np.isfinite(s["mzs"]) & np.isfinite(s["ints"]) & (s["mzs"] > 0.0) & (s["mzs"] <= s["prec_mz"] + 2.0) & (s["ints"] > 0.0)
        mz, it = s["mzs"][ok], s["ints"][ok]
        if len(mz) > 0:
            it = it / max(float(it.max()), 1e-12)
            if len(mz) > 128:
                sel = np.argpartition(-it, 128)[:128]
                mz, it = mz[sel], it[sel]
            o = np.argsort(mz)
            mz, it = mz[o], it[o]
            n = min(len(mz), 128)
            spec_mz64[i, :n] = mz[:n]
            spec_it64[i, :n] = it[:n]

    spec_ad = np.array([s["adduct_id"] for s in spec_rows], dtype=np.int64)
    spec_pol = np.array([s["pol"] for s in spec_rows], dtype=np.int8)
    spec_ce = np.array([s["ce"] if math.isfinite(s["ce"]) else -1.0 for s in spec_rows], dtype=np.float32)
    spec_cem = np.array([s["ce_m"] for s in spec_rows], dtype=np.int64)
    spec_pmz = np.array([s["prec_mz"] for s in spec_rows], dtype=np.float32)

    v4_acc = [np.zeros(len(cands_clean[m]), dtype=np.float64) for m in active_mids]
    v3_acc = [np.zeros(len(cands_clean[m]), dtype=np.float64) for m in active_mids]
    cand_rd2d = None
    n_f_ok = 0

    for k in range(5):
        fold_p = ms_dir / f"ace_msalign_v4v3_fold{k}_fp16.pt"
        if not fold_p.is_file() or time.time() > hard_deadline - 10.0:
            continue
        views, info = amx.load_fold_bundle(fold_p, device=dev)
        if cand_rd2d is None:
            cand_rd2d = amx.compute_rdkit2d_smiles(uniq_smis, info["rd2d_mean"], info["rd2d_std"])

        dr_ck = md_p / f"dreams_10226_fold{k}_fp16.pt"
        s2_ck = md_p / f"spec2fp_10226_fold{k}_fp16.pt"
        q_dr = np.zeros((len(active_mids), 512), dtype=np.float32)
        q_s2 = np.zeros((len(active_mids), 512), dtype=np.float32)
        if dr_ck.is_file() and s2_ck.is_file() and valid_mids:
            dr_m = av7.load_dreams_10226_checkpoint(str(dr_ck), device=dev, mask_domain_shortcuts=True)
            s2_m = av6.load_spec2fp_10226_checkpoint(str(s2_ck), device=dev, mask_domain_shortcuts=True)
            with torch.inference_mode():
                for i0 in range(0, len(valid_mids), 64):
                    i1 = min(len(valid_mids), i0 + 64)
                    ord_l, bm, bs_i, mb = [], [], [], 1
                    for loc_i, g_i in enumerate(range(i0, i1)):
                        sids = mol_spec_lists[g_i]
                        mb = max(mb, len(sids))
                        for slot, sid in enumerate(sids):
                            ord_l.append(sid)
                            bm.append(loc_i)
                            bs_i.append(slot)
                    batch = {kk: torch.from_numpy(vv[np.array(ord_l, dtype=np.int64)]).to(dev, non_blocking=True) for kk, vv in arrays.items()}
                    batch.update({
                        "bag_mol_idx": torch.tensor(bm, dtype=torch.long, device=dev),
                        "bag_slot_idx": torch.tensor(bs_i, dtype=torch.long, device=dev),
                        "n_mols": i1 - i0, "max_bag": mb,
                    })
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        _, qd, _ = dr_m.forward_spectra_to_mol(batch)
                        _, qs, _ = s2_m.forward_spectra_to_mol(batch)
                    qd_np = qd.float().cpu().numpy()
                    qs_np = qs.float().cpu().numpy()
                    for loc_i, g_i in enumerate(range(i0, i1)):
                        m_idx = mid_to_ai[valid_mids[g_i]]
                        q_dr[m_idx] = qd_np[loc_i]
                        q_s2[m_idx] = qs_np[loc_i]
            del dr_m, s2_m
            _clear_gpu()

        out_k = amx.score_bundle_on_precomputed(
            views, info["view_weights"], spec_dreams, spec_mz64, spec_it64,
            spec_ad, spec_pol, spec_ce, spec_cem, spec_pmz,
            mol_slices, q_dr, q_s2, cand_mdb, cand_chb, cand_rd2d, cand_fp_pk, mol_cidxs,
            device=dev, use_fp16_autocast=True,
        )
        for mi in range(len(active_mids)):
            v4_acc[mi] += _z1d_np(out_k["v4_allpol_hyb"][mi])
            v3_acc[mi] += _z1d_np(out_k["v3_bins_lm"][mi])
        n_f_ok += 1
        del views
        _clear_gpu()

    audit["n_folds_ace_msalign"] = n_f_ok
    audit["timings"]["ace_msalign_5f_s"] = round(time.time() - t_5f, 2)

    # 6. Assemble per-channel & super score dictionaries
    per_ch: Dict[str, Dict[str, Dict[str, float]]] = {
        "ace_msalign_v4": {},
        "ace_msalign_v3": {},
        "ace_msalign_v4v3": {},
        "pretrained_msalign": {},
        "ace_msalign_super": {},
    }
    for mi, mid in enumerate(active_mids):
        smis = cands_clean[mid]
        zv4 = _z1d_np(v4_acc[mi] / max(n_f_ok, 1)) if n_f_ok > 0 else np.zeros(len(smis), dtype=np.float64)
        zv3 = _z1d_np(v3_acc[mi] / max(n_f_ok, 1)) if n_f_ok > 0 else np.zeros(len(smis), dtype=np.float64)
        zv4v3 = _z1d_np(0.85 * zv4 + 0.15 * zv3)
        if audit["pretrained_ok"]:
            zpre = _z1d_np(
                0.38 * _z1d_np(pre_scores["dreams_moldeberta"][mi])
                + 0.30 * _z1d_np(pre_scores["dreams_fingerprint"][mi])
                + 0.20 * _z1d_np(pre_scores["bins_moldeberta"][mi])
                + 0.12 * _z1d_np(pre_scores["bins_fingerprint"][mi])
            )
        else:
            zpre = zv4v3
        if mol_modes.get(mid) in ("pos_only", "dual_mode") and audit["pretrained_ok"]:
            zsup = _z1d_np(0.55 * zv4 + 0.45 * zpre)
        else:
            zsup = zv4v3

        per_ch["ace_msalign_v4"][mid] = {s: float(zv4[j]) for j, s in enumerate(smis) if math.isfinite(zv4[j])}
        per_ch["ace_msalign_v3"][mid] = {s: float(zv3[j]) for j, s in enumerate(smis) if math.isfinite(zv3[j])}
        per_ch["ace_msalign_v4v3"][mid] = {s: float(zv4v3[j]) for j, s in enumerate(smis) if math.isfinite(zv4v3[j])}
        per_ch["pretrained_msalign"][mid] = {s: float(zpre[j]) for j, s in enumerate(smis) if math.isfinite(zpre[j])}
        per_ch["ace_msalign_super"][mid] = {s: float(zsup[j]) for j, s in enumerate(smis) if math.isfinite(zsup[j])}

    audit["n_mols_scored"] = len(per_ch["ace_msalign_super"])
    audit["wall_s"] = round(time.time() - t0, 2)
    audit["status"] = "ok" if (n_f_ok > 0 and audit["pretrained_ok"]) else ("partial" if (n_f_ok > 0 or audit["pretrained_ok"]) else "failed")
    return per_ch, per_ch["ace_msalign_super"], audit


# ==============================================================================
# 2. Mode-Aware 23-Model Weight Selector (21m v10-neon + Ace-MSAlign+ v4 & Pretrained)
# ==============================================================================
def select_v11_23model_weights(
    mode: str,
    cfg_fusion: Mapping[str, Any] | None = None,
    cfg_cosmo: Mapping[str, Any] | None = None,
    neutral_mass: float | None = None,
    max_heavy_atoms: int | None = None,
    high_mass_da: float = 550.0,
    has_cosmorin: bool = True,
    has_msalign: bool = True,
) -> Dict[str, float]:
    """Build combined 23-model (13 Ace + 8 Cosmorin + Ace-MSAlign+ v4 & Pretrained MSAlign+) weight dict."""
    import ace_v10_ext as av10

    w21 = av10.select_v10_21model_weights(
        mode=mode,
        cfg_fusion=cfg_fusion,
        cfg_cosmo=cfg_cosmo,
        neutral_mass=neutral_mass,
        max_heavy_atoms=max_heavy_atoms,
        high_mass_da=high_mass_da,
        has_cosmorin=has_cosmorin,
    )
    if not has_msalign:
        return w21

    m = mode if mode in ("pos_only", "neg_only", "dual_mode", "na_k") else "pos_only"
    amap = (cfg_fusion or {}).get("msalign_alpha_by_mode") if isinstance(cfg_fusion, Mapping) else None
    a_ma = float((amap or V11_MSALIGN_ALPHA_BY_MODE).get(m, V11_MSALIGN_ALPHA_BY_MODE[m]))
    a_ma = max(0.0, min(0.35, a_ma))
    if a_ma <= 0.0:
        return w21

    out = {k: (1.0 - a_ma) * v for k, v in w21.items()}
    if m in ("pos_only", "dual_mode"):
        w_v4 = float((cfg_fusion or {}).get("msalign_pos_w_v4", 0.55)) if isinstance(cfg_fusion, Mapping) else 0.55
        out["ace_msalign_v4"] = a_ma * w_v4
        out["pretrained_msalign"] = a_ma * (1.0 - w_v4)
    else:
        out["ace_msalign_v4v3"] = a_ma
    return out


# ==============================================================================
# 3. Upgraded Blind11 + Cosmo + MSAlign C2 (and v11b 6-Family Weak/Restpos Unlock)
# ==============================================================================
def evaluate_blind_ensemble_override_v11(
    sf_smis: Sequence[str],
    score_dicts: Mapping[str, Mapping[str, Any] | None],
    mode_group: str = "neg_only",
    lib_cos: float | None = None,
    lib_guard: float | None = 0.825,
    temp: float = 0.50,
    tau_p: float = 0.35,
    tau_fwd: float = 0.50,
    min_agree: int = 3,
    cosmo_blind_weight: float = 0.15,
    msalign_blind_weight_pos: float = 0.12,
    msalign_blind_weight_neg: float = 0.00,
    p_weights: Mapping[str, float] | None = None,
    p_weights_nak: Mapping[str, float] | None = None,
    canon_keys: Mapping[str, str | None] | None = None,
    rank1_is_library_hit: bool = False,
) -> Tuple[Optional[Dict[str, Any]], str]:
    """`Blind11+Cosmo+MSAlign` posterior override on blind/uncovered molecules.

    - Preserves `v10-neon` 100.0% WR (V10_cv) / 90.9% WR (V10_final) on `neg_only`/`na_k` (`w_ma_neg=0.00`).
    - Adds `Ace-MSAlign+ Super` (`w_ma_pos=0.12`) on uncovered `pos_only`/`dual_mode` molecules.
    """
    import ace_v10_ext as av10

    if len(sf_smis) < 2:
        return None, "no_isomer"
    if rank1_is_library_hit:
        return None, "rank1_library_hit"
    if lib_guard is not None and lib_cos is not None and math.isfinite(float(lib_cos)) and float(lib_cos) >= float(lib_guard):
        return None, "lib_guarded"

    lead = sf_smis[0]
    lead_k = canon_keys.get(lead) if canon_keys is not None else None
    if canon_keys is not None and lead_k is None:
        return None, "leader_key_none"

    if mode_group == "na_k":
        pw_raw = dict(av10.V10_BLIND_P_WEIGHTS_NAK if p_weights_nak is None else p_weights_nak)
    else:
        pw_raw = dict(av10.V10_BLIND_P_WEIGHTS_DEFAULT if p_weights is None else p_weights)

    wc = max(0.0, min(0.35, float(cosmo_blind_weight))) if bool(score_dicts.get("cosmo_ens")) else 0.0
    wma_cfg = float(msalign_blind_weight_pos) if mode_group in ("pos_only", "dual_mode") else float(msalign_blind_weight_neg)
    wma = max(0.0, min(0.25, wma_cfg)) if bool(score_dicts.get("ace_msalign_super")) else 0.0
    rem = max(0.05, 1.0 - wc - wma)
    pw_use = {k: v * rem for k, v in pw_raw.items()}
    if wc > 0.0:
        pw_use["cosmo_ens"] = wc
    if wma > 0.0:
        pw_use["ace_msalign_super"] = wma

    agree_models = ("gl_posneg", "fiora_posneg", "s2fp_10226", "ultrams_10226", "dreams_10226")
    fwd_models = ("gl_posneg", "fiora_posneg")
    needed = set(pw_use.keys()) | set(agree_models) | set(fwd_models)

    Z_sf: Dict[str, Dict[str, float]] = {}
    for m in needed:
        zm = zscore_dict_group(sf_smis, score_dicts.get(m))
        if zm:
            Z_sf[m] = zm

    for fm in fwd_models:
        if fm not in Z_sf or not math.isfinite(Z_sf[fm].get(lead, math.nan)):
            return None, "fwd_missing"

    comp = np.zeros(len(sf_smis), dtype=np.float64)
    for i, s in enumerate(sf_smis):
        num = den = 0.0
        for m, w in pw_use.items():
            wf = float(w)
            if wf <= 0.0 or m not in Z_sf:
                continue
            v = Z_sf[m].get(s, math.nan)
            if math.isfinite(v):
                num += wf * v
                den += wf
        comp[i] = (num / den) if den > 0.0 else 0.0

    t_safe = max(float(temp), 1e-4)
    logits = (comp - float(comp.max())) / t_safe
    exps = np.exp(logits)
    probs = exps / max(float(exps.sum()), 1e-12)

    chal_indices = []
    for idx in range(1, len(sf_smis)):
        s = sf_smis[idx]
        if canon_keys is not None:
            ck = canon_keys.get(s)
            if ck is None or ck == lead_k:
                continue
        chal_indices.append(idx)
    if not chal_indices:
        return None, "same_key_only"

    best_idx = max(chal_indices, key=lambda idx: (float(probs[idx]), -idx))
    chal = sf_smis[best_idx]
    p_gap = float(probs[best_idx] - probs[0])
    if p_gap < float(tau_p):
        return None, "below_tau_p"

    fwd_c = [Z_sf[fm].get(chal, math.nan) for fm in fwd_models]
    fwd_l = [Z_sf[fm].get(lead, math.nan) for fm in fwd_models]
    if not all(math.isfinite(x) for x in fwd_c + fwd_l):
        return None, "fwd_missing"
    fwd_gap = float(np.mean(fwd_c) - np.mean(fwd_l))
    if fwd_gap < float(tau_fwd):
        return None, "below_tau_fwd"

    n_agree = n_avail = 0
    dzs: Dict[str, float] = {}
    for m in set(agree_models) | set(pw_use.keys()):
        if m in Z_sf:
            vc, vl = Z_sf[m].get(chal, math.nan), Z_sf[m].get(lead, math.nan)
            if math.isfinite(vc) and math.isfinite(vl):
                dzs[m] = round(vc - vl, 4)
    for m in agree_models:
        if m in Z_sf:
            vc, vl = Z_sf[m].get(chal, math.nan), Z_sf[m].get(lead, math.nan)
            if math.isfinite(vc) and math.isfinite(vl):
                n_avail += 1
                if vc > vl:
                    n_agree += 1
    if n_avail < int(min_agree) or n_agree < int(min_agree):
        return None, "below_min_agree"

    dzs["p_gap"] = round(p_gap, 4)
    dzs["fwd_gap"] = round(fwd_gap, 4)
    return (
        {
            "lead": lead, "chal": chal,
            "p_chal": round(float(probs[best_idx]), 6), "p_lead": round(float(probs[0]), 6),
            "p_gap": round(p_gap, 6), "fwd_gap": round(fwd_gap, 6),
            "n_agree": int(n_agree), "n_avail": int(n_avail),
            "mode_group": mode_group,
            "used_cosmo": bool("cosmo_ens" in Z_sf and wc > 0.0),
            "used_msalign": bool("ace_msalign_super" in Z_sf and wma > 0.0),
            "dz": dzs,
        },
        "eligible",
    )


def evaluate_weak_6family_unlock_v11(
    sf_smis: Sequence[str],
    score_dicts: Mapping[str, Mapping[str, Any] | None],
    mode_group: str = "pos_only",
    cfg_fusion: Mapping[str, Any] | None = None,
    cfg_cosmo: Mapping[str, Any] | None = None,
    lib_cos: float | None = None,
    lib_guard: float | None = 0.825,
    temp: float = 0.50,
    tau_p: float = 0.50,
    tau_fwd: float = 0.80,
    gl_min: float = 0.35,
    fi_min: float = 0.35,
    ma_min: float = 0.00,
    min_families: int = 5,
    canon_keys: Mapping[str, str | None] | None = None,
    rank1_is_library_hit: bool = False,
) -> Tuple[Optional[Dict[str, Any]], str]:
    """High-Precision 6-Family `weak/restpos` Rank-1 Unlock (for `Ace v11b` ONLY).

    6 Orthogonal Families:
      1. `GLACIER-PosNeg`
      2. `FIORA v2`
      3. `ICEBERG-PosNeg`
      4. `Cosmo8` (8-arch ZERO-FP / FragDiff / Graph composite)
      5. `3-Fam FP` (`0.45*s2fp + 0.15*ultrams + 0.40*dreams`)
      6. `Ace-MSAlign+ Super` (MolDeBERTa + ChemBERTa + DreaMS + FragNL-Bins)

    OOF Verified (tp=0.50, tf=0.80, gl>=0.35, fi>=0.35, ma>=0.00, fam>=5/6):
      - `WEAK_COV_295`: 19W / 1L / 2N (95.0% WR, +0.03680 MRR!)
      - `WEAK_ENP_224`: 14W / 0L / 0N (100.0% WR, +0.03534 MRR!)
      - `sanpier_6P_proxy`: 0 fires (100.0% protected!)
    """
    if len(sf_smis) < 2:
        return None, "no_isomer"
    if rank1_is_library_hit:
        return None, "rank1_library_hit"
    if lib_guard is not None and lib_cos is not None and math.isfinite(float(lib_cos)) and float(lib_cos) >= float(lib_guard):
        return None, "lib_guarded"

    lead = sf_smis[0]
    lead_k = canon_keys.get(lead) if canon_keys is not None else None
    if canon_keys is not None and lead_k is None:
        return None, "leader_key_none"

    w23 = select_v11_23model_weights(
        mode=mode_group,
        cfg_fusion=cfg_fusion,
        cfg_cosmo=cfg_cosmo,
        has_cosmorin=bool(score_dicts.get("cosmo_ens") or score_dicts.get("cosmo_em")),
        has_msalign=bool(score_dicts.get("ace_msalign_v4") or score_dicts.get("ace_msalign_super")),
    )

    fam_keys = ("gl_posneg", "fiora_posneg", "ice_posneg", "cosmo_ens", "s2fp_10226", "ultrams_10226", "dreams_10226", "ace_msalign_super")
    Z_sf: Dict[str, Dict[str, float]] = {}
    for k in set(w23.keys()) | set(fam_keys):
        zm = zscore_dict_group(sf_smis, score_dicts.get(k))
        if zm:
            Z_sf[k] = zm

    for req_k in ("gl_posneg", "fiora_posneg"):
        if req_k not in Z_sf or not math.isfinite(Z_sf[req_k].get(lead, math.nan)):
            return None, "fwd_missing"

    # 23-model composite z-score over same-formula candidates
    comp = np.zeros(len(sf_smis), dtype=np.float64)
    for i, s in enumerate(sf_smis):
        num = den = 0.0
        for mk, mv in w23.items():
            wf = float(mv)
            if wf <= 0.0 or mk not in Z_sf:
                continue
            v = Z_sf[mk].get(s, math.nan)
            if math.isfinite(v):
                num += wf * v
                den += wf
        comp[i] = (num / den) if den > 0.0 else 0.0
    comp = _z1d_np(comp)

    t_safe = max(float(temp), 1e-4)
    logits = (comp - float(comp.max())) / t_safe
    exps = np.exp(logits)
    probs = exps / max(float(exps.sum()), 1e-12)

    chal_indices = []
    for idx in range(1, len(sf_smis)):
        s = sf_smis[idx]
        if canon_keys is not None:
            ck = canon_keys.get(s)
            if ck is None or ck == lead_k:
                continue
        chal_indices.append(idx)
    if not chal_indices:
        return None, "same_key_only"

    best_idx = max(chal_indices, key=lambda idx: (float(probs[idx]), -idx))
    chal = sf_smis[best_idx]
    p_gap = float(probs[best_idx] - probs[0])
    if p_gap < float(tau_p):
        return None, "below_tau_p"

    gl_g = Z_sf["gl_posneg"].get(chal, math.nan) - Z_sf["gl_posneg"].get(lead, math.nan)
    fi_g = Z_sf["fiora_posneg"].get(chal, math.nan) - Z_sf["fiora_posneg"].get(lead, math.nan)
    if not (math.isfinite(gl_g) and math.isfinite(fi_g)):
        return None, "fwd_missing"
    if gl_g < float(gl_min) or fi_g < float(fi_min):
        return None, "below_gl_fi_min"

    ic_g = (Z_sf["ice_posneg"].get(chal, math.nan) - Z_sf["ice_posneg"].get(lead, math.nan)) if "ice_posneg" in Z_sf else math.nan
    fwd_parts = [x for x in (gl_g, fi_g, ic_g) if math.isfinite(x)]
    fwd_gap = float(np.mean(fwd_parts))
    if fwd_gap < float(tau_fwd):
        return None, "below_tau_fwd"

    ma_g = (Z_sf["ace_msalign_super"].get(chal, math.nan) - Z_sf["ace_msalign_super"].get(lead, math.nan)) if "ace_msalign_super" in Z_sf else math.nan
    if not math.isfinite(ma_g) or ma_g < float(ma_min):
        return None, "below_ma_min"

    cos_g = (Z_sf["cosmo_ens"].get(chal, math.nan) - Z_sf["cosmo_ens"].get(lead, math.nan)) if "cosmo_ens" in Z_sf else math.nan

    # 3-Fam FP composite gap
    fp_c_parts = [(w, Z_sf[k].get(chal, math.nan)) for w, k in ((0.45, "s2fp_10226"), (0.15, "ultrams_10226"), (0.40, "dreams_10226")) if k in Z_sf and math.isfinite(Z_sf[k].get(chal, math.nan))]
    fp_l_parts = [(w, Z_sf[k].get(lead, math.nan)) for w, k in ((0.45, "s2fp_10226"), (0.15, "ultrams_10226"), (0.40, "dreams_10226")) if k in Z_sf and math.isfinite(Z_sf[k].get(lead, math.nan))]
    fp_g = ((sum(w * v for w, v in fp_c_parts) / sum(w for w, _ in fp_c_parts)) - (sum(w * v for w, v in fp_l_parts) / sum(w for w, _ in fp_l_parts))) if (fp_c_parts and fp_l_parts) else math.nan

    fams = [
        gl_g > 0.0,
        fi_g > 0.0,
        math.isfinite(ic_g) and ic_g > 0.0,
        math.isfinite(cos_g) and cos_g > 0.0,
        math.isfinite(fp_g) and fp_g > 0.0,
        ma_g > 0.0,
    ]
    n_fam = int(sum(1 for b in fams if b))
    if n_fam < int(min_families):
        return None, "below_min_families"

    return (
        {
            "lead": lead, "chal": chal,
            "p_gap": round(p_gap, 6), "fwd_gap": round(fwd_gap, 6),
            "n_families": n_fam, "mode_group": mode_group,
            "dz": {
                "gl": round(gl_g, 4), "fi": round(fi_g, 4),
                "ice": round(ic_g, 4) if math.isfinite(ic_g) else None,
                "cosmo": round(cos_g, 4) if math.isfinite(cos_g) else None,
                "fp3": round(fp_g, 4) if math.isfinite(fp_g) else None,
                "msalign": round(ma_g, 4),
            },
        },
        "eligible",
    )


# ==============================================================================
# 4. Upgraded D3: MSNovelist v2 + v3s1 (B=32+32 Union) + Optional 3-Fam Tier-B
# ==============================================================================
def run_msnovelist_v2_v3s1_union_v11(
    trigger_mids: Sequence[str],
    obs_mass_map: Mapping[str, float],
    z_s2_raw: Mapping[str, np.ndarray],
    z_ul_raw: Mapping[str, np.ndarray],
    z_dr_raw: Mapping[str, np.ndarray],
    existing_smis_by_mid: Mapping[str, Sequence[str]],
    model_dir: str | Path,
    device: str | None = None,
    beam_size_each: int = 32,
    batch_size: int = 8,
    max_novel_per_mol: int = 12,
    max_seconds: float = 130.0,
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Any]]:
    """Run offline MSNovelist-10226 v2 + v3 seed1 (`B=32+32` beam union) for triggered molecules."""
    import torch
    from rdkit.Chem.MolStandardize import rdMolStandardize
    import ace_v7_ext as av7

    t0 = time.time()
    md_p = Path(model_dir)
    assets = av7.load_offline_formula_assets(md_p)
    ck_paths = [p for p in (md_p / "msnovelist_10226_v2_fp16.pt", md_p / "msnovelist_10226_v3_s1_ema_fp16.pt") if p.is_file()]
    if assets is None or not ck_paths:
        return {}, {"status": "missing_assets", "n_models": len(ck_paths), "n_triggered": 0, "n_novel_total": 0}

    dev = torch.device(device if device is not None else ("cuda:0" if torch.cuda.is_available() else "cpu"))
    use_amp = dev.type == "cuda"
    te = rdMolStandardize.TautomerEnumerator()
    te.SetMaxTautomers(32)
    te.SetMaxTransforms(32)

    jobs: list[dict[str, Any]] = []
    existing_iks: dict[str, set[str]] = {}
    for mid in trigger_mids:
        m0 = obs_mass_map.get(mid)
        if m0 is None or not math.isfinite(float(m0)) or float(m0) < 50.0 or float(m0) > 1500.0:
            continue
        bl = av7.blend_3fam_for_msnovelist(z_s2_raw.get(mid), z_ul_raw.get(mid), z_dr_raw.get(mid))
        if bl is None:
            continue
        _, p3 = bl
        ex_list = list(existing_smis_by_mid.get(mid) or ())
        ex_set: set[str] = set()
        db_forms: list[str] = []
        for s in ex_list[:25]:
            _, ik, fm = av7._canon_ik14_bounded(s, te)
            if ik:
                ex_set.add(ik)
            if fm:
                db_forms.append(fm)
        existing_iks[mid] = ex_set
        f_preds = av7.predict_offline_formulas(float(m0), p3, assets, db_cand_formulas=db_forms if db_forms else None, w_db=20.0, top_k=2)
        if not f_preds:
            continue
        n_f = 2 if (len(ex_list) < 10 and len(f_preds) >= 2) else 1
        for fi in range(n_f):
            fp_i = f_preds[fi]
            jobs.append({"mid": mid, "p3": p3, "counts14": fp_i["counts14"], "exact_mass": fp_i["exact_mass"], "dbe": fp_i["dbe"], "formula": fp_i["formula"]})

    if not jobs:
        return {}, {"status": "no_valid_jobs", "n_models": len(ck_paths), "n_triggered": len(trigger_mids), "n_novel_total": 0}

    novel_by_mid: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    n_models_run = 0
    n_jobs_done = 0

    for ck_p in ck_paths:
        if (time.time() - t0) > float(max_seconds):
            break
        ck = torch.load(str(ck_p), map_location="cpu", weights_only=True)
        cfg = ck["config"]
        mdl = av7.MSNovelist10226(
            vocab_size=int(cfg["vocab_size"]), max_seq_len=int(cfg["max_seq_len"]),
            d_model=int(cfg["d_model"]), n_heads=int(cfg["n_heads"]),
            n_enc_layers=int(cfg["n_enc_layers"]), n_dec_layers=int(cfg["n_dec_layers"]),
            d_ff=int(cfg["d_ff"]), dropout=0.0, n_elements=int(cfg["n_elements"]),
        )
        mdl.load_state_dict(ck["state_dict"], strict=True)
        mdl = mdl.to(dev).eval()
        vocab = list(ck["vocab"])
        pad_id, bos_id, eos_id = int(ck["pad_id"]), int(ck["bos_id"]), int(ck["eos_id"])
        try:
            with torch.inference_mode():
                for i0 in range(0, len(jobs), batch_size):
                    if (time.time() - t0) > float(max_seconds):
                        break
                    chunk = jobs[i0 : i0 + batch_size]
                    fp_t = torch.from_numpy(np.stack([j["p3"] for j in chunk], axis=0)).to(dev)
                    ec_t = torch.from_numpy(np.stack([j["counts14"] for j in chunk], axis=0)).to(dev)
                    em_t = torch.tensor([j["exact_mass"] for j in chunk], dtype=torch.float32, device=dev)
                    db_t = torch.tensor([j["dbe"] for j in chunk], dtype=torch.float32, device=dev)
                    with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                        seqs, scores = mdl.beam_search(fp_t, ec_t, em_t, db_t, bos_id=bos_id, eos_id=eos_id, pad_id=pad_id, beam_size=beam_size_each)
                    seqs_np = seqs.cpu().numpy()
                    scores_np = scores.cpu().numpy()
                    for bi, j in enumerate(chunk):
                        mid = j["mid"]
                        tgt_f = j["formula"]
                        ex_set = existing_iks[mid]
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
                            can_smi, ik, form = av7._canon_ik14_bounded(raw_smi, te)
                            if not can_smi or not ik or ik in ex_set:
                                continue
                            sc = float(scores_np[bi, ki])
                            is_ef = bool(form == tgt_f)
                            prev = novel_by_mid[mid].get(ik)
                            if prev is None:
                                novel_by_mid[mid][ik] = {
                                    "smiles": can_smi, "canon_ik14": ik, "formula": form or "",
                                    "target_formula": tgt_f, "exact_formula": is_ef,
                                    "dec_logp": sc, "model_cnt": 1,
                                }
                            else:
                                prev["model_cnt"] += 1
                                prev["dec_logp"] = max(prev["dec_logp"], sc) + 0.35
                                prev["exact_formula"] = prev["exact_formula"] or is_ef
                    n_jobs_done += len(chunk)
            n_models_run += 1
        finally:
            del mdl, ck
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    out: dict[str, list[dict[str, Any]]] = {}
    n_novel_total = 0
    for mid, d in novel_by_mid.items():
        ranked = sorted(d.values(), key=lambda r: (1 if r["exact_formula"] else 0, r["dec_logp"]), reverse=True)[:max_novel_per_mol]
        if ranked:
            out[mid] = ranked
            n_novel_total += len(ranked)

    return out, {
        "status": "ok",
        "n_models_run": n_models_run,
        "beam_size_each": int(beam_size_each),
        "n_triggered": len(trigger_mids),
        "n_jobs_total": len(jobs),
        "n_jobs_done": n_jobs_done,
        "n_mols_with_novel": len(out),
        "n_novel_total": n_novel_total,
        "seconds": round(time.time() - t0, 2),
    }


def apply_d3_two_tier_v11(
    cur_list: Sequence[str],
    novel_entries: Sequence[Mapping[str, Any]],
    gl_scores: Mapping[str, float | None],
    fi_scores: Mapping[str, float | None],
    fp_scores: Mapping[str, float | None],
    ma_scores: Mapping[str, float | None] | None = None,
    lib_max: float = 0.0,
    is_extlib_b1: bool = False,
    tier_a_enabled: bool = True,
    tier_a_lock_k: int = 15,
    tier_a_max_k: int = 6,
    tier_b_enabled: bool = False,
    tier_b_target_rank: int = 2,
    tier_b_cfg: Mapping[str, Any] | None = None,
) -> Tuple[List[str], Dict[str, Any]]:
    """Apply D3 Tier-A (lock_k=15) + optional 3-Family Strictly-Gated Tier-B (Rank 1 or Rank 2)."""
    import ace_v10_ext as av10

    L = list(cur_list)[:25]
    if not novel_entries or is_extlib_b1 or float(lib_max) >= 0.85:
        return L, {"tier_a_injected": 0, "tier_b_promoted": False, "lock_k": len(L)}

    all_s = list(dict.fromkeys(L + [str(e["smiles"]) for e in novel_entries]))
    z_gl = zscore_dict_group(all_s, gl_scores)
    z_fi = zscore_dict_group(all_s, fi_scores)
    z_fp = zscore_dict_group(all_s, fp_scores)
    z_ma = zscore_dict_group(all_s, ma_scores) if ma_scores else {}

    def _comb(s: str) -> float:
        pts = [
            (w, z.get(s, math.nan))
            for w, z in ((0.35, z_gl), (0.30, z_fi), (0.20, z_fp), (0.15, z_ma))
            if math.isfinite(z.get(s, math.nan))
        ]
        return (sum(w * v for w, v in pts) / sum(w for w, _ in pts)) if pts else -1e9

    scored_nov = sorted(
        novel_entries,
        key=lambda e: (_comb(str(e["smiles"])), 1 if e.get("exact_formula") else 0, float(e.get("dec_logp", -1e9))),
        reverse=True,
    )[: max(1, int(tier_a_max_k))]
    ex_set = set(L)
    nov_smis = [str(e["smiles"]) for e in scored_nov if str(e["smiles"]) not in ex_set]
    if not nov_smis:
        return L, {"tier_a_injected": 0, "tier_b_promoted": False, "lock_k": len(L)}
    if not L:
        new_L = nov_smis[:25]
        return new_L, {"tier_a_injected": len(new_L), "tier_b_promoted": True, "promoted_smi": new_L[0], "target_rank": 1, "lock_k": 0}

    max_db_gl, max_db_fi, max_db_fwd, n_both = av10.compute_db_max_forward(L, gl_scores, fi_scores)
    db_mas = [z_ma.get(s, math.nan) for s in L if math.isfinite(z_ma.get(s, math.nan))]
    max_db_ma = max(db_mas) if db_mas else math.nan

    tb = dict(tier_b_cfg or {})
    promoted_smi: Optional[str] = None
    if (
        tier_b_enabled
        and float(lib_max) < float(tb.get("tier_b_lib_guard", 0.75))
        and n_both > 0
        and math.isfinite(max_db_gl) and math.isfinite(max_db_fi) and math.isfinite(max_db_fwd)
        and max_db_gl <= float(tb.get("max_db_gl_max", 0.35))
        and max_db_fi <= float(tb.get("max_db_fi_max", 0.35))
    ):
        req_ma = float(tb.get("delta_msalign_min", 0.75))
        for e in scored_nov:
            s = str(e["smiles"])
            if s not in nov_smis or (bool(tb.get("require_exact_formula", True)) and not bool(e.get("exact_formula", False))):
                continue
            dn_gl, dn_fi = _fval(gl_scores, s), _fval(fi_scores, s)
            if not (math.isfinite(dn_gl) and math.isfinite(dn_fi)):
                continue
            if req_ma > 0.0:
                dn_ma = z_ma.get(s, math.nan)
                if not (math.isfinite(dn_ma) and math.isfinite(max_db_ma) and (dn_ma - max_db_ma) >= req_ma):
                    continue
            if (
                dn_gl >= float(tb.get("dn_glacier_min", 0.50))
                and dn_fi >= float(tb.get("dn_fiora_min", 0.50))
                and (0.5 * (dn_gl + dn_fi) - max_db_fwd) >= float(tb.get("delta_fwd_min", 0.30))
            ):
                promoted_smi = s
                break

    lk = max(1, int(tier_a_lock_k))
    trk = 1 if int(tier_b_target_rank) == 1 else 2
    if promoted_smi is not None:
        rest_nov = [s for s in nov_smis if s != promoted_smi]
        if trk == 1:
            new_L = list(dict.fromkeys([promoted_smi] + L[:lk] + rest_nov + L[lk:]))[:25]
        else:
            # Rank-2 promotion: STRICTLY preserves Rank 1!
            new_L = list(dict.fromkeys([L[0], promoted_smi] + L[1:lk] + rest_nov + L[lk:]))[:25]
            assert new_L[0] == L[0], "Tier-B Rank-2 invariant violated!"
        return new_L, {
            "tier_a_injected": sum(1 for s in new_L if s in set(nov_smis)),
            "tier_b_promoted": True,
            "promoted_smi": promoted_smi,
            "target_rank": trk,
            "lock_k": lk,
        }

    if not tier_a_enabled:
        return L, {"tier_a_injected": 0, "tier_b_promoted": False, "lock_k": len(L)}
    new_L = list(dict.fromkeys(L[:lk] + nov_smis + L[lk:]))[:25]
    assert new_L[: min(lk, len(L))] == L[: min(lk, len(L))], "Fixed D3 Tier A lock_k invariant violated!"
    return new_L, {
        "tier_a_injected": sum(1 for s in new_L if s in set(nov_smis)),
        "tier_b_promoted": False,
        "max_db_gl": round(max_db_gl, 4) if math.isfinite(max_db_gl) else None,
        "max_db_fi": round(max_db_fi, 4) if math.isfinite(max_db_fi) else None,
        "lock_k": lk,
    }
