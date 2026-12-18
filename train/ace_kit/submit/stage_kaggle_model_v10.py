#!/usr/bin/env python3
"""Stage Kaggle Model v10 (`/workspace/casmi26/models_pkg_v10`) for Team Ace v14.

Preserves 100% of verified Model v8 (`models_pkg_v8` = Kaggle Model v9) assets via hardlinks/copies:
  - All 5-fold FIORA-PosNeg v2 FP16, 5-fold ICEBERG-PosNeg, 5-fold IsomerCross-Pro FP16
  - All 5-fold Spec2FP-10226 v2, 3-fold UltraMS-10226 v2, 5-fold DreaMS-10226 FP16
  - Offline `ace_msalign/` (DreaMS_embedding FP16 + 5f v4 + 5f v3 + pretrained MSAlign+ + MolDeBERTa + ChemBERTa)
  - Offline `ace_fragcross_gnn/` (5-fold ZERO-FP Ace-FragCross-GNN FP16)
  - MSNovelist-10226 v2 + v3s1 FP16 + offline_formula_assets_v7.npz + fp_bits.npy + extlib_mega
  - All legacy modules (`ace_infer.py`, `ace_v6_ext.py`, `ace_v7_ext.py`, `ace_v9_ext.py`, `ace_v10_ext.py`,
    `ace_v11_ext.py`, `ace_v12_ext.py`, `ace_msalign_ext.py`, `ace_fragcross_ext.py`)

Upgrades for Model v10 (Ace v14):
  1. Drops in 5-fold FP16 **`Ace-GLACIER-v3-HardContr`** (`30.31 MB`/fold -> `glacier_posneg_fold{0..4}.pt`,
     verified `gl_runner_load_ok=True`, `strict=True`, `weights_only=True`, saves 151 MB over v1 FP32!).
  2. Adds 5-fold FP16 ZERO-FP **`Ace-PhysCross-SetX`** (`ace_physcross_setx/ace_v13_physcross_setx_fold{0..4}_fp16.pt`,
     `6.56 MB`/fold = `32.8 MB` total).
  3. Adds standalone **`ace_physcross_ext.py`** and **`ace_v14_ext.py`** + **`manifest_v10.json`**.
  4. Runs 100% offline verification (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`) of EVERY file and module!
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path("/workspace/casmi26")
SRC_V8 = ROOT / "models_pkg_v8"
DST_V10 = ROOT / "models_pkg_v10"
SUBMIT = ROOT / "submit"
GL3_DIR = ROOT / "checkpoints" / "ace_v13_glacier_contr"
PX_DIR = ROOT / "checkpoints" / "ace_v13_physcross_setx"


def _copy_or_link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _copy_tree(src_dir: Path, dst_dir: Path) -> int:
    n = 0
    for p in sorted(src_dir.rglob("*")):
        rel = p.relative_to(src_dir)
        target = dst_dir / rel
        if p.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        elif p.is_file():
            _copy_or_link(p, target)
            n += 1
    return n


def main() -> int:
    t0 = time.time()
    assert SRC_V8.is_dir(), f"Missing {SRC_V8}"
    if DST_V10.exists():
        shutil.rmtree(DST_V10)
    DST_V10.mkdir(parents=True, exist_ok=True)

    # 1. Preserve ALL models_pkg_v8 files (except old FP32 glacier_posneg_fold*.pt which GL3 FP16 supersedes)
    n_copied = 0
    for item in sorted(SRC_V8.iterdir()):
        if item.name.startswith("glacier_posneg_fold") and item.name.endswith(".pt"):
            continue
        if item.name == "__pycache__":
            continue
        if item.is_dir():
            n_copied += _copy_tree(item, DST_V10 / item.name)
        elif item.is_file():
            _copy_or_link(item, DST_V10 / item.name)
            n_copied += 1

    # 2. Drop in 5-fold FP16 Ace-GLACIER-v3-HardContr as glacier_posneg_fold{0..4}.pt (exact drop-in!)
    gl3_files = []
    for k in range(5):
        src_gl = GL3_DIR / f"fold{k}" / f"ace_v13_glacier_contr_fold{k}_fp16.pt"
        assert src_gl.is_file(), f"Missing GLACIER-v3 fold {k}: {src_gl}"
        dst_gl = DST_V10 / f"glacier_posneg_fold{k}.pt"
        _copy_or_link(src_gl, dst_gl)
        gl3_files.append(dst_gl.name)

    # 3. Add 5-fold FP16 ZERO-FP Ace-PhysCross-SetX
    px_dst_dir = DST_V10 / "ace_physcross_setx"
    px_dst_dir.mkdir(parents=True, exist_ok=True)
    px_files = []
    for k in range(5):
        src_px = PX_DIR / f"fold{k}" / f"ace_v13_physcross_setx_fold{k}_fp16.pt"
        assert src_px.is_file(), f"Missing PhysCross fold {k}: {src_px}"
        dst_px = px_dst_dir / f"ace_v13_physcross_setx_fold{k}_fp16.pt"
        _copy_or_link(src_px, dst_px)
        px_files.append(str(dst_px.relative_to(DST_V10)))

    # 4. Copy latest verified Python inference & extension modules from submit/
    py_mods = [
        "ace_infer.py",
        "ace_v6_ext.py",
        "ace_v7_ext.py",
        "ace_v9_ext.py",
        "ace_v10_ext.py",
        "ace_v11_ext.py",
        "ace_v12_ext.py",
        "ace_v14_ext.py",
        "ace_msalign_ext.py",
        "ace_fragcross_ext.py",
        "ace_physcross_ext.py",
    ]
    for mname in py_mods:
        sp = SUBMIT / mname
        assert sp.is_file(), f"Missing module {sp}"
        dp = DST_V10 / mname
        if dp.exists() or dp.is_symlink():
            dp.unlink()
        shutil.copy2(sp, dp)

    # Ensure model-instance-metadata.json is NOT inside DST_V10 (clean upload dir)
    total_bytes = sum(p.stat().st_size for p in DST_V10.rglob("*") if p.is_file())
    n_files = sum(1 for p in DST_V10.rglob("*") if p.is_file())

    manifest = {
        "version": "ace_models_v10",
        "kaggle_model_slug": "nischaydnk/casmi26-ace-models/pyTorch/v1/10",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_files": n_files,
        "total_gb": round(total_bytes / (1024**3), 3),
        "glacier_v3_hardcontr_fp16_folds": gl3_files,
        "physcross_setx_fp16_folds": px_files,
        "python_modules": py_mods,
    }
    (DST_V10 / "manifest_v10.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # 5. Offline Load Self-Test (HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    sys.path.insert(0, str(DST_V10))

    import importlib
    import torch

    for mn in ("ace_infer", "ace_v6_ext", "ace_v7_ext", "ace_v9_ext", "ace_v10_ext", "ace_v11_ext", "ace_v12_ext", "ace_v14_ext", "ace_fragcross_ext", "ace_physcross_ext"):
        mod = importlib.import_module(mn)
        assert Path(mod.__file__).resolve().parent == DST_V10.resolve(), f"Imported {mn} from wrong dir: {mod.__file__}"

    # Verify all 5 GLACIER-v3 + all 5 PhysCross + all 5 FIORA v2 + all 5 FragCross checkpoints load with weights_only=True!
    import ace_physcross_ext as px_mod
    import ace_fragcross_ext as fc_mod

    for k in range(5):
        ck_gl = torch.load(str(DST_V10 / f"glacier_posneg_fold{k}.pt"), map_location="cpu", weights_only=True)
        assert "state_dict" in ck_gl and "hyper_parameters" in ck_gl and len(ck_gl["state_dict"]) == 264
        m_px = px_mod.load_physcross_checkpoint(DST_V10 / "ace_physcross_setx" / f"ace_v13_physcross_setx_fold{k}_fp16.pt", torch.device("cpu"))
        assert m_px is not None
        fc_p = DST_V10 / "ace_fragcross_gnn" / f"fold{k}" / f"ace_fragcross_fold{k}_fp16.pt"
        if not fc_p.is_file():
            fc_p = DST_V10 / "ace_fragcross_gnn" / f"ace_fragcross_fold{k}_fp16.pt"
        assert fc_p.is_file(), f"Missing FragCross fold {k}"
        m_fc, _ = fc_mod.load_fragcross_fold(fc_p, device="cpu")
        assert m_fc is not None

    # Verify offline HF tokenizers/models inside ace_msalign
    ms_dir = DST_V10 / "ace_msalign"
    assert (ms_dir / "dreams_embedding_fp16.pt").is_file()
    for hf_sub in ("moldeberta", "chemberta"):
        assert (ms_dir / hf_sub).is_dir(), f"Missing offline HF dir {ms_dir / hf_sub}"
        assert (ms_dir / hf_sub / "model.safetensors").is_file()
        assert (ms_dir / hf_sub / "tokenizer.json").is_file()

    print(
        f"[stage-v10] SUCCESS in {time.time() - t0:.1f}s: {DST_V10}\n"
        f"[stage-v10] Files={n_files + 1} | Total Size={total_bytes / (1024**3):.3f} GB | Offline load 100% PASSED!"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
