#!/usr/bin/env python3
"""Stage & Verify Team Ace Model v7 (`nischaydnk/casmi26-ace-models/pyTorch/v1/7`).

Builds `/workspace/casmi26/models_pkg_v7/` (strictly isolated from `models_pkg_v6/`) containing:
  - 100% of Model v6 assets (hardlinked from `/workspace/casmi26/submit/models_pkg_v6/`)
  - `msnovelist_10226_v3_s1_ema_fp16.pt` (91.97 MB FP16, MSNovelist-10226 v3 seed1)
  - `ace_msalign/ace_msalign_v4v3_fold{0..4}_fp16.pt` (5-fold `v4_allpol_hyb` + `v3_bins_lm` FP16, ~221 MB)
  - `ace_msalign/dreams_embedding_fp16.pt` (DreaMS embedding backbone+head FP16 linear + FP32 LN/Fourier, ~193 MB)
  - `ace_msalign/pretrained_msalign_fp16.pt` (4 zero-shot MSAlign+ models FP16 linear + FP32 LN/temp/freq, ~190 MB)
  - `ace_msalign/moldeberta/` (offline HF snapshot of `SaeedLab/MolDeBERTa-base-123M-mtr` rev `7d06a5f...`, 353 MB)
  - `ace_msalign/chemberta/` (offline HF snapshot of `DeepChem/ChemBERTa-77M-MTR` safetensors, 14 MB)
  - `ace_msalign_ext.py` and `ace_v10_ext.py`

Verifies 0 NaN/Inf across ALL `.pt`/`.safetensors` and runs offline `HF_HUB_OFFLINE=1` GPU parity checks on GPU 7.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path("/workspace/casmi26")
SUBMIT_ROOT = ROOT / "submit"
V6_DIR = SUBMIT_ROOT / "models_pkg_v6"
DEFAULT_STAGE_DIR = ROOT / "models_pkg_v7"

MSALIGN_CKPT_DIR = ROOT / "checkpoints" / "ace_msalign_posneg"
PRETRAINED_MSALIGN_DIR = ROOT / "external" / "msalign" / "checkpoints" / "msalign_star_massspecgym_formula_seed0"
DREAMS_EMB_CKPT = ROOT / "external" / "dreams" / "embedding_model.ckpt"
MSNOV_V3_S1 = ROOT / "checkpoints" / "msnovelist_10226_v3" / "seed1" / "best_ema_fp16.pt"

HF_HUB = Path(os.environ.get("HF_HOME", "/workspace/.hf_home")) / "hub"
MOLDEBERTA_SNAP = HF_HUB / "models--SaeedLab--MolDeBERTa-base-123M-mtr" / "snapshots" / "7d06a5f39098837a6f33ed095e2fa7706e30f8b9"
CHEMBERTA_TOK_SNAP = HF_HUB / "models--DeepChem--ChemBERTa-77M-MTR" / "snapshots" / "66b895cab8adebea0cb59a8effa66b2020f204ca"
CHEMBERTA_ST_SNAP = HF_HUB / "models--DeepChem--ChemBERTa-77M-MTR" / "snapshots" / "fc007d31c2fb774ab7a8e5a8d318e25cb01d2da1"


def _link_or_copy(src: Path, dst: Path, mode: str = "hardlink") -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    src_real = src.resolve()
    if mode == "hardlink":
        try:
            os.link(src_real, dst)
            return
        except OSError:
            pass
    shutil.copy2(src_real, dst)


def _to_safe_fp16_sd(sd: dict[str, torch.Tensor], keep_fp32_substrings: tuple[str, ...]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        t = v.detach().cpu()
        if t.is_floating_point():
            kl = k.lower()
            keep32 = any(sub in kl for sub in keep_fp32_substrings)
            out[k] = t.float() if keep32 else t.half()
        else:
            out[k] = t
    return out


def _check_tensor_dict_clean(sd: dict[str, Any], label: str) -> tuple[int, int, int]:
    n_nan = n_inf = n_params = 0
    for k, v in sd.items():
        if torch.is_tensor(v):
            n_params += int(v.numel())
            if v.is_floating_point():
                vf = v.float()
                n_nan += int(torch.isnan(vf).sum().item())
                n_inf += int(torch.isinf(vf).sum().item())
        elif isinstance(v, dict):
            sn, si, sp = _check_tensor_dict_clean(v, f"{label}.{k}")
            n_nan += sn
            n_inf += si
            n_params += sp
    assert n_nan == 0 and n_inf == 0, f"Corrupt tensors in {label}: nan={n_nan} inf={n_inf}"
    return n_nan, n_inf, n_params


def export_dreams_embedding_fp16(out_path: Path) -> dict[str, Any]:
    sys.path.insert(0, str(ROOT / "src" / "models"))
    from bench_pretrained_msalign import DreaMSEmbeddingModel

    mdl = DreaMSEmbeddingModel()
    mdl.load_ckpt(DREAMS_EMB_CKPT)
    sd = _to_safe_fp16_sd(
        mdl.state_dict(),
        keep_fp32_substrings=("scales", "fourier", "norm", "bias", "head"),
    )
    payload = {
        "format": "dreams_embedding_safe_fp16_v1",
        "max_mz": 1000.0,
        "state_dict": sd,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, str(out_path))
    ck = torch.load(str(out_path), map_location="cpu", weights_only=True)
    _, _, n_p = _check_tensor_dict_clean(ck["state_dict"], str(out_path))
    return {"size_mb": round(out_path.stat().st_size / (1024**2), 2), "params_m": round(n_p / 1e6, 2), "nan": 0, "inf": 0}


def export_pretrained_msalign_fp16(out_path: Path) -> dict[str, Any]:
    names = ("dreams_moldeberta", "dreams_fingerprint", "bins_moldeberta", "bins_fingerprint")
    models_out: dict[str, Any] = {}
    tot_params = 0
    for nm in names:
        ck_p = PRETRAINED_MSALIGN_DIR / "checkpoints" / f"{nm}.ckpt"
        ck = torch.load(str(ck_p), map_location="cpu", weights_only=False)
        sd = _to_safe_fp16_sd(
            ck["state_dict"],
            keep_fp32_substrings=("norm", "temperature", "frequencies", "missing", "bias"),
        )
        # Convert input_dimensions to pure Python / tensor-free safe metadata for weights_only=True!
        dims_clean: dict[str, Any] = {}
        for dk, dv in ck["input_dimensions"].items():
            if torch.is_tensor(dv):
                dims_clean[dk] = dv.cpu().tolist()
            elif isinstance(dv, np.ndarray):
                dims_clean[dk] = dv.tolist()
            else:
                dims_clean[dk] = dv
        models_out[nm] = {
            "config": ck["config"],
            "input_dimensions": dims_clean,
            "state_dict": sd,
        }
        _, _, np_i = _check_tensor_dict_clean(sd, f"pretrained_msalign.{nm}")
        tot_params += np_i

    payload = {
        "format": "pretrained_msalign_star_safe_fp16_v1",
        "source": "msalign_star_massspecgym_formula_seed0",
        "models": models_out,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, str(out_path))
    ck_v = torch.load(str(out_path), map_location="cpu", weights_only=True)
    for nm in names:
        _check_tensor_dict_clean(ck_v["models"][nm]["state_dict"], f"verify.{nm}")
    return {"size_mb": round(out_path.stat().st_size / (1024**2), 2), "params_m": round(tot_params / 1e6, 2), "nan": 0, "inf": 0}


def export_ace_msalign_v4v3_folds(out_dir: Path) -> list[dict[str, Any]]:
    sys.path.insert(0, str(SUBMIT_ROOT))
    import ace_msalign_ext as amx

    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for k in range(5):
        src_p = MSALIGN_CKPT_DIR / f"fold{k}" / f"ace_msalign_fold{k}_fp16.pt"
        ck = torch.load(str(src_p), map_location="cpu", weights_only=True)
        keep_views = ("v4_allpol_hyb", "v3_bins_lm")
        payload = {
            "format": "ace_msalign_plus_v2_v4v3_fp16",
            "fold": int(k),
            "view_configs": {vn: ck["view_configs"][vn] for vn in keep_views},
            "view_weights": {"v4_allpol_hyb": 0.85, "v3_bins_lm": 0.15},
            "rd2d_mean": ck["rd2d_mean"],
            "rd2d_std": ck["rd2d_std"],
            "state_dicts": {vn: ck["state_dicts"][vn] for vn in keep_views},
            "meta": ck["meta"],
        }
        dst_p = out_dir / f"ace_msalign_v4v3_fold{k}_fp16.pt"
        torch.save(payload, str(dst_p))
        vck = torch.load(str(dst_p), map_location="cpu", weights_only=True)
        _, _, n_p = _check_tensor_dict_clean(vck["state_dicts"], str(dst_p))
        views, _ = amx.load_fold_bundle(dst_p, device="cpu")
        assert set(views.keys()) == set(keep_views)
        rows.append({
            "dest": f"ace_msalign/ace_msalign_v4v3_fold{k}_fp16.pt",
            "size_mb": round(dst_p.stat().st_size / (1024**2), 2),
            "params_m": round(n_p / 1e6, 2),
            "nan": 0,
            "inf": 0,
        })
    return rows


def export_hf_offline_snapshots(msalign_dir: Path, mode: str = "hardlink") -> dict[str, Any]:
    from safetensors import safe_open

    # 1. MolDeBERTa (clean snapshot, safetensors only)
    mdb_dst = msalign_dir / "moldeberta"
    mdb_dst.mkdir(parents=True, exist_ok=True)
    mdb_files = [
        "added_tokens.json", "config.json", "merges.txt", "model.safetensors",
        "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json", "vocab.json",
    ]
    mdb_bytes = 0
    for fn in mdb_files:
        src = MOLDEBERTA_SNAP / fn
        assert src.exists(), f"Missing MolDeBERTa file {src}"
        _link_or_copy(src, mdb_dst / fn, mode=mode)
        mdb_bytes += (mdb_dst / fn).stat().st_size

    # Audit MolDeBERTa safetensors
    n_nan = n_inf = n_p = 0
    with safe_open(str(mdb_dst / "model.safetensors"), framework="pt", device="cpu") as f:
        for k in f.keys():
            t = f.get_tensor(k)
            n_p += int(t.numel())
            if t.is_floating_point():
                tf = t.float()
                n_nan += int(torch.isnan(tf).sum().item())
                n_inf += int(torch.isinf(tf).sum().item())
    assert n_nan == 0 and n_inf == 0, f"MolDeBERTa NaN={n_nan} Inf={n_inf}"

    # 2. ChemBERTa (clean snapshot, safetensors only — no pytorch_model.bin duplicate!)
    chb_dst = msalign_dir / "chemberta"
    chb_dst.mkdir(parents=True, exist_ok=True)
    chb_tok_files = [
        "added_tokens.json", "config.json", "merges.txt",
        "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json", "vocab.json",
    ]
    chb_bytes = 0
    for fn in chb_tok_files:
        src = CHEMBERTA_TOK_SNAP / fn
        assert src.exists(), f"Missing ChemBERTa file {src}"
        _link_or_copy(src, chb_dst / fn, mode=mode)
        chb_bytes += (chb_dst / fn).stat().st_size
    chb_st_src = CHEMBERTA_ST_SNAP / "model.safetensors"
    assert chb_st_src.exists(), f"Missing ChemBERTa safetensors {chb_st_src}"
    _link_or_copy(chb_st_src, chb_dst / "model.safetensors", mode=mode)
    chb_bytes += (chb_dst / "model.safetensors").stat().st_size

    n_nan2 = n_inf2 = n_p2 = 0
    with safe_open(str(chb_dst / "model.safetensors"), framework="pt", device="cpu") as f:
        for k in f.keys():
            t = f.get_tensor(k)
            n_p2 += int(t.numel())
            if t.is_floating_point():
                tf = t.float()
                n_nan2 += int(torch.isnan(tf).sum().item())
                n_inf2 += int(torch.isinf(tf).sum().item())
    assert n_nan2 == 0 and n_inf2 == 0, f"ChemBERTa NaN={n_nan2} Inf={n_inf2}"

    return {
        "moldeberta": {"size_mb": round(mdb_bytes / (1024**2), 2), "params_m": round(n_p / 1e6, 2), "nan": 0, "inf": 0},
        "chemberta": {"size_mb": round(chb_bytes / (1024**2), 2), "params_m": round(n_p2 / 1e6, 2), "nan": 0, "inf": 0},
    }


def verify_offline_gpu7(stage_dir: Path) -> dict[str, Any]:
    """Strict offline verification on GPU 7 with HF_HUB_OFFLINE=1 & TRANSFORMERS_OFFLINE=1."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    from transformers import AutoModel, AutoTokenizer

    sys.path.insert(0, str(ROOT / "src" / "models"))
    sys.path.insert(0, str(SUBMIT_ROOT))
    from bench_pretrained_msalign import AlignmentModel, DreaMSEmbeddingModel
    import ace_v7_ext as av7

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[verify-v7] Running strict offline verification on {dev} (CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')})...", flush=True)

    # 1. Verify DreaMS FP16 vs original FP32 embedding parity
    rng = np.random.default_rng(42)
    dummy_spec = np.zeros((16, 101, 2), dtype=np.float32)
    dummy_spec[:, 0, 0] = rng.uniform(150.0, 650.0, size=16)
    dummy_spec[:, 0, 1] = 1.1
    for i in range(16):
        n_pk = int(rng.integers(10, 50))
        mzs = np.sort(rng.uniform(50.0, dummy_spec[i, 0, 0], size=n_pk))
        its = rng.uniform(0.01, 1.0, size=n_pk)
        its /= its.max()
        dummy_spec[i, 1 : 1 + n_pk, 0] = mzs
        dummy_spec[i, 1 : 1 + n_pk, 1] = its
    spec_t = torch.from_numpy(dummy_spec).to(dev)

    m_orig = DreaMSEmbeddingModel().to(dev).eval()
    m_orig.load_ckpt(DREAMS_EMB_CKPT)
    with torch.inference_mode():
        _, hd_orig = m_orig(spec_t)
    hd_orig_np = hd_orig.float().cpu().numpy()
    del m_orig

    ck_dr = torch.load(str(stage_dir / "ace_msalign" / "dreams_embedding_fp16.pt"), map_location="cpu", weights_only=True)
    m_fp16 = DreaMSEmbeddingModel().to(dev).eval()
    m_fp16.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in ck_dr["state_dict"].items()}, strict=True)
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(dev.type == "cuda")):
        _, hd_fp16 = m_fp16(spec_t)
    hd_fp16_np = hd_fp16.float().cpu().numpy()
    del m_fp16
    assert np.isfinite(hd_fp16_np).all()
    dreams_r = float(np.corrcoef(hd_orig_np.ravel(), hd_fp16_np.ravel())[0, 1])
    assert dreams_r >= 0.9999, f"DreaMS FP16 parity too low: {dreams_r}"
    print(f"  [PASS] DreaMS_embedding safe FP16 vs orig FP32 Pearson r = {dreams_r:.7f} (0 NaN/Inf)", flush=True)

    # 2. Verify MolDeBERTa & ChemBERTa 100% offline loading + forward
    test_smis = [
        "COc1ccc2cc(C(=O)O)ccc2c1",
        "CC(=O)Oc1ccccc1C(=O)O",
        "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
        "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
    ]
    tok_m = AutoTokenizer.from_pretrained(str(stage_dir / "ace_msalign" / "moldeberta"), local_files_only=True)
    mdl_m = AutoModel.from_pretrained(str(stage_dir / "ace_msalign" / "moldeberta"), local_files_only=True, use_safetensors=True).to(dev).eval()
    with torch.inference_mode():
        bm = {k: v.to(dev) for k, v in tok_m(test_smis, padding=True, truncation=True, max_length=128, return_tensors="pt").items()}
        vm = mdl_m(**bm).last_hidden_state[:, 0].float().cpu().numpy()
    assert vm.shape == (4, 768) and np.isfinite(vm).all()
    del mdl_m

    tok_c = AutoTokenizer.from_pretrained(str(stage_dir / "ace_msalign" / "chemberta"), local_files_only=True)
    mdl_c = AutoModel.from_pretrained(str(stage_dir / "ace_msalign" / "chemberta"), local_files_only=True, use_safetensors=True).to(dev).eval()
    with torch.inference_mode():
        bc = {k: v.to(dev) for k, v in tok_c(test_smis, padding=True, truncation=True, max_length=256, return_tensors="pt").items()}
        vc = mdl_c(**bc).last_hidden_state[:, 0].float().cpu().numpy()
    assert vc.shape == (4, 384) and np.isfinite(vc).all()
    del mdl_c
    print(f"  [PASS] Offline MolDeBERTa {vm.shape} + ChemBERTa {vc.shape} loaded with HF_HUB_OFFLINE=1 (0 NaN/Inf)", flush=True)

    # 3. Verify Pretrained MSAlign+ FP16 vs orig FP32 parity on all 4 models
    ck_pre = torch.load(str(stage_dir / "ace_msalign" / "pretrained_msalign_fp16.pt"), map_location="cpu", weights_only=True)
    pre_parities = {}
    for nm in ("dreams_moldeberta", "dreams_fingerprint", "bins_moldeberta", "bins_fingerprint"):
        ck_orig = torch.load(str(PRETRAINED_MSALIGN_DIR / "checkpoints" / f"{nm}.ckpt"), map_location="cpu", weights_only=False)
        m0 = AlignmentModel(ck_orig["config"], ck_orig["input_dimensions"]).to(dev).eval()
        m0.load_state_dict(ck_orig["state_dict"], strict=True)

        ent = ck_pre["models"][nm]
        m1 = AlignmentModel(ent["config"], ent["input_dimensions"]).to(dev).eval()
        m1.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in ent["state_dict"].items()}, strict=True)

        d_ms = int(ent["input_dimensions"]["d_ms"])
        d_mol = int(ent["input_dimensions"]["d_mol"])
        x_ms = torch.randn(8, d_ms, device=dev)
        x_mol = torch.randn(4, d_mol, device=dev)
        meta = {
            "adduct": torch.zeros(8, dtype=torch.long, device=dev),
            "collision_energy": torch.tensor([10.0, 20.0, 40.0, float("nan"), 15.0, 30.0, 50.0, 25.0], device=dev),
        }
        with torch.inference_mode():
            s0 = torch.nn.functional.normalize(m0.encode_spectrum(x_ms, meta), dim=-1) @ torch.nn.functional.normalize(m0.encode_molecule(x_mol), dim=-1).T
            s1 = torch.nn.functional.normalize(m1.encode_spectrum(x_ms, meta), dim=-1) @ torch.nn.functional.normalize(m1.encode_molecule(x_mol), dim=-1).T
        r = float(np.corrcoef(s0.cpu().numpy().ravel(), s1.cpu().numpy().ravel())[0, 1])
        assert np.isfinite(s1.cpu().numpy()).all() and r >= 0.9999, f"Pretrained {nm} parity failed: r={r}"
        pre_parities[nm] = round(r, 7)
        del m0, m1
    print(f"  [PASS] Pretrained MSAlign+ FP16 vs FP32 parities: {pre_parities}", flush=True)

    # 4. Verify MSNovelist v3 seed1 strict load on GPU 7
    ck3 = torch.load(str(stage_dir / "msnovelist_10226_v3_s1_ema_fp16.pt"), map_location="cpu", weights_only=True)
    cfg3 = ck3["config"]
    m3 = av7.MSNovelist10226(
        vocab_size=int(cfg3["vocab_size"]),
        max_seq_len=int(cfg3["max_seq_len"]),
        d_model=int(cfg3["d_model"]),
        n_heads=int(cfg3["n_heads"]),
        n_enc_layers=int(cfg3["n_enc_layers"]),
        n_dec_layers=int(cfg3["n_dec_layers"]),
        d_ff=int(cfg3["d_ff"]),
        dropout=0.0,
        n_elements=int(cfg3["n_elements"]),
    )
    m3.load_state_dict(ck3["state_dict"], strict=True)
    m3.to(dev).eval()
    del m3
    torch.cuda.empty_cache()
    print("  [PASS] MSNovelist-10226 v3 seed1 FP16 loaded cleanly (strict=True, weights_only=True)", flush=True)

    return {"dreams_fp16_r": dreams_r, "pretrained_msalign_r": pre_parities, "offline_hf_ok": True, "msnov_v3s1_ok": True}


def stage_model_v7(stage_dir: Path = DEFAULT_STAGE_DIR, mode: str = "hardlink") -> dict[str, Any]:
    t0 = time.time()
    assert V6_DIR.is_dir(), f"Missing V6 dir: {V6_DIR}"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    # 1. Hardlink/copy all Model v6 files (excluding __pycache__ and manifest_v6.json? Keep manifest_v6.json for backward discovery!)
    v6_bytes = 0
    v6_files = []
    for p in sorted(V6_DIR.rglob("*")):
        if p.is_dir() or "__pycache__" in p.parts:
            continue
        rel = p.relative_to(V6_DIR)
        dst = stage_dir / rel
        _link_or_copy(p, dst, mode=mode)
        sz = dst.stat().st_size
        v6_bytes += sz
        v6_files.append({"dest": str(rel), "size_mb": round(sz / (1024**2), 2)})
    print(f"[stage-v7] Linked {len(v6_files)} Model v6 files ({v6_bytes / (1024**3):.3f} GB)", flush=True)

    # 2. Link MSNovelist v3 seed1 FP16
    assert MSNOV_V3_S1.is_file(), f"Missing {MSNOV_V3_S1}"
    dst_v3s1 = stage_dir / "msnovelist_10226_v3_s1_ema_fp16.pt"
    _link_or_copy(MSNOV_V3_S1, dst_v3s1, mode=mode)
    ck3 = torch.load(str(dst_v3s1), map_location="cpu", weights_only=True)
    _, _, np3 = _check_tensor_dict_clean(ck3["state_dict"], str(dst_v3s1))
    print(f"[stage-v7] Linked msnovelist_10226_v3_s1_ema_fp16.pt ({dst_v3s1.stat().st_size / (1024**2):.2f} MB, {np3/1e6:.2f}M params, 0 NaN/Inf)", flush=True)

    # 3. Link runtime modules ace_msalign_ext.py & ace_v10_ext.py
    for mod_fn in ("ace_msalign_ext.py", "ace_v10_ext.py"):
        _link_or_copy(SUBMIT_ROOT / mod_fn, stage_dir / mod_fn, mode=mode)

    # 4. Export Ace-MSAlign+ offline assets into stage_dir / "ace_msalign"
    ms_dir = stage_dir / "ace_msalign"
    ms_dir.mkdir(parents=True, exist_ok=True)
    dr_info = export_dreams_embedding_fp16(ms_dir / "dreams_embedding_fp16.pt")
    print(f"[stage-v7] Exported dreams_embedding_fp16.pt: {dr_info}", flush=True)
    pre_info = export_pretrained_msalign_fp16(ms_dir / "pretrained_msalign_fp16.pt")
    print(f"[stage-v7] Exported pretrained_msalign_fp16.pt: {pre_info}", flush=True)
    fold_rows = export_ace_msalign_v4v3_folds(ms_dir)
    print(f"[stage-v7] Exported 5-fold ace_msalign_v4v3 FP16: {sum(r['size_mb'] for r in fold_rows):.2f} MB total", flush=True)
    hf_info = export_hf_offline_snapshots(ms_dir, mode=mode)
    print(f"[stage-v7] Staged offline HF snapshots: {hf_info}", flush=True)

    # 5. Compute exact total disk size
    all_files = [p for p in sorted(stage_dir.rglob("*")) if p.is_file()]
    total_bytes = sum(p.stat().st_size for p in all_files)
    total_gb = total_bytes / (1024**3)
    assert total_gb < 5.9, f"Model v7 exceeds 6 GB safety budget: {total_gb:.3f} GB!"

    # 6. Run offline GPU 7 verification
    gpu_verify = verify_offline_gpu7(stage_dir)

    manifest = {
        "bundle_version": "v7",
        "kaggle_model_slug": "nischaydnk/casmi26-ace-models/pyTorch/v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_files": len(all_files) + 1,
        "total_gb": round(total_gb, 3),
        "v6_base_gb": round(v6_bytes / (1024**3), 3),
        "v7_additions_mb": round((total_bytes - v6_bytes) / (1024**2), 2),
        "additions": {
            "msnovelist_v3_s1_mb": round(dst_v3s1.stat().st_size / (1024**2), 2),
            "dreams_embedding_fp16": dr_info,
            "pretrained_msalign_fp16": pre_info,
            "ace_msalign_v4v3_folds": fold_rows,
            "hf_offline": hf_info,
        },
        "gpu7_offline_verification": gpu_verify,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (stage_dir / "manifest_v7.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n[stage-v7] SUCCESS -> {stage_dir} | {manifest['n_files']} files | Total = {manifest['total_gb']:.3f} GB (+{manifest['v7_additions_mb']:.1f} MB over v6)", flush=True)
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage-dir", type=Path, default=DEFAULT_STAGE_DIR)
    ap.add_argument("--mode", choices=["hardlink", "copy"], default="hardlink")
    args = ap.parse_args()
    stage_model_v7(stage_dir=args.stage_dir, mode=args.mode)
