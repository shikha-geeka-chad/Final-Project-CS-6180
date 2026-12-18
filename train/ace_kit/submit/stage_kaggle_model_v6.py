#!/usr/bin/env python3
"""Stage Team Ace v7 Kaggle Model Bundle (Model v6) — FP16-Only, 0%-Leak, 100% Final.

Packages ALL verified Ace v7 checkpoints & offline assets for:
  nischaydnk/casmi26-ace-models/pyTorch/v1 (Version 6, ~3.75 GB):
  - 5/5 FIORA-PosNeg v2   (fold0..4, +ExtLib-Mega-Clean)
  - 5/5 Spec2FP-10226 v2  (fold0..4, +ExtLib-Mega-Clean, c*=+1.00)
  - 3/3 FINAL UltraMS-10226 v2 (fold0 ep14, fold1 ep12, fold2 ep12 — replaces v5's snapshots!)
  - 5/5 DreaMS-10226      (fold0..4, FP16-safe SSL backbone, 0 NaN up to 1,801 Da)
  - MSNovelist-10226 v2   (96.44 MB FP16, real OOF deconvolution, 0.5581 zero-DB MRR@25)
  - offline_formula_assets_v7.npz (1.60 MB pure-Python Python-3.13-safe formula solver)
  - Kept proven: 5/5 GLACIER-PosNeg v1, 5/5 ICEBERG-PosNeg v1, 5/5 IsomerCross-Pro v1,
    ExtLib-Mega-Clean (711K), canonical fp_bits.npy, ace_infer.py, ace_v6_ext.py, ace_v7_ext.py.

Does NOT upload anything to Kaggle.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import torch

CKPT_ROOT = Path("/workspace/casmi26/checkpoints")
EXTLIB_ROOT = Path("/workspace/casmi26/external/extlib_mega")
FP_BITS_SRC = Path(
    "/workspace/casmi26/external/kaggle_assets/dmitriigluzdov_casmi26-fold-safe-fpnet/fp_bits.npy"
)
SUBMIT_ROOT = Path("/workspace/casmi26/submit")
DEFAULT_STAGE_DIR = SUBMIT_ROOT / "models_pkg_v6"
FP_BITS_SHA256 = "c3869e86449d6fed6e79e9655f8a7d35bd55c3138ecddfc1dae5072627e78677"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_bundle_spec_v6() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    # 1. Proven 5f GLACIER-PosNeg v1
    for k in range(5):
        items.append({"family": "glacier_posneg", "dest": f"glacier_posneg_fold{k}.pt", "src": CKPT_ROOT / "glacier_posneg" / f"fold{k}" / f"glacier_posneg_fold{k}.pt"})
    # 2. Proven 5f ICEBERG-PosNeg v1
    for k in range(5):
        items.append({"family": "iceberg_posneg", "dest": f"iceberg_inten_posneg_fold{k}.pt", "src": CKPT_ROOT / "iceberg_posneg" / f"fold{k}" / f"iceberg_inten_posneg_fold{k}.pt"})
    # 3. Proven 5f IsomerCross-Pro v1
    for k in range(5):
        items.append({"family": "isomercross_pro", "dest": f"isomercross_pro_fold{k}_fp16.pt", "src": CKPT_ROOT / "isomercross_pro" / f"fold{k}" / f"isomercross_pro_fold{k}_fp16.pt"})
    # 4. 5f FIORA-PosNeg v2
    for k in range(5):
        items.append({"family": "fiora_posneg_v2", "dest": f"fiora_posneg_fold{k}_fp16.pt", "src": CKPT_ROOT / "fiora_posneg_v2" / f"fold{k}" / f"fiora_posneg_v2_fold{k}_fp16.pt"})
    # 5. 5f Spec2FP-10226 v2
    for k in range(5):
        items.append({"family": "spec2fp_10226_v2", "dest": f"spec2fp_10226_fold{k}_fp16.pt", "src": CKPT_ROOT / "spec2fp_10226_v2" / f"fold{k}" / "best_ema_fp16.pt"})
    # 6. FINAL 3/3 UltraMS-10226 v2 (fold0 ep14, fold1 ep12, fold2 ep12)
    for k in range(3):
        items.append({"family": "ultrams_10226_v2", "dest": f"ultrams_10226_fold{k}_fp16.pt", "src": CKPT_ROOT / "ultrams_10226_v2" / f"fold{k}" / "best_ema_fp16.pt"})
    # 7. NEW: 5/5 FP16-Safe SSL DreaMS-10226
    for k in range(5):
        items.append({"family": "dreams_10226", "dest": f"dreams_10226_fold{k}_fp16.pt", "src": CKPT_ROOT / "dreams_10226" / f"fold{k}" / "best_ema_fp16.pt"})
    # 8. NEW: MSNovelist-10226 v2 (96.44 MB FP16) + pure-Python offline formula solver asset
    items.append({"family": "msnovelist_v2", "dest": "msnovelist_10226_v2_fp16.pt", "src": CKPT_ROOT / "msnovelist_10226_v2" / "best_ema_fp16.pt"})
    items.append({"family": "msnovelist_v2", "dest": "offline_formula_assets_v7.npz", "src": SUBMIT_ROOT / "offline_formula_assets_v7.npz"})
    # 9. ExtLib-Mega-Clean
    items.append({"family": "extlib_mega", "dest": "extlib_mega/extlib_mega_index.npz", "src": EXTLIB_ROOT / "extlib_mega_index.npz"})
    items.append({"family": "extlib_mega", "dest": "extlib_mega/extlib_mega_meta.parquet", "src": EXTLIB_ROOT / "extlib_mega_meta.parquet"})
    # 10. Canonical fp_bits.npy + runtime modules
    items.append({"family": "assets_and_code", "dest": "fp_bits.npy", "src": FP_BITS_SRC})
    items.append({"family": "assets_and_code", "dest": "ace_infer.py", "src": SUBMIT_ROOT / "ace_infer.py"})
    items.append({"family": "assets_and_code", "dest": "ace_v6_ext.py", "src": SUBMIT_ROOT / "ace_v6_ext.py"})
    items.append({"family": "assets_and_code", "dest": "ace_v7_ext.py", "src": SUBMIT_ROOT / "ace_v7_ext.py"})
    return items


def audit_pt_file(path: Path) -> dict[str, Any]:
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
    n_nan = n_inf = n_params = 0
    for v in sd.values():
        if torch.is_tensor(v) and torch.is_floating_point(v):
            vf = v.float()
            n_nan += int(torch.isnan(vf).sum().item())
            n_inf += int(torch.isinf(vf).sum().item())
            n_params += int(vf.numel())
    assert n_nan == 0 and n_inf == 0, f"Corrupt checkpoint {path}: nan={n_nan} inf={n_inf}"
    ep = ck.get("epoch") if isinstance(ck, dict) else None
    return {"params_m": round(n_params / 1e6, 2), "epoch": ep, "nan": n_nan, "inf": n_inf}


def stage_model_v6(stage_dir: Path = DEFAULT_STAGE_DIR, mode: str = "hardlink", audit_pt: bool = True) -> dict[str, Any]:
    spec = build_bundle_spec_v6()
    missing = [str(it["src"]) for it in spec if not Path(it["src"]).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing required Model v6 files: {missing}")

    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    total_bytes = 0
    fam_bytes: dict[str, int] = {}

    for it in spec:
        src = Path(it["src"])
        dst = stage_dir / it["dest"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        if mode == "hardlink":
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
        elif mode == "copy":
            shutil.copy2(src, dst)
        else:
            os.symlink(src.resolve(), dst)

        sz = src.stat().st_size
        total_bytes += sz
        fam_bytes[it["family"]] = fam_bytes.get(it["family"], 0) + sz
        row: dict[str, Any] = {"family": it["family"], "dest": it["dest"], "size_mb": round(sz / (1024 * 1024), 2)}
        if it["dest"] == "fp_bits.npy":
            sha = _sha256_file(src)
            assert sha == FP_BITS_SHA256, f"fp_bits.npy SHA mismatch: {sha}"
            row["sha256"] = sha
        if audit_pt and dst.suffix == ".pt":
            row["pt_audit"] = audit_pt_file(dst)
        rows.append(row)

    manifest = {
        "bundle_version": "v6",
        "kaggle_model_slug": "nischaydnk/casmi26-ace-models/pyTorch/v1",
        "n_files": len(rows),
        "total_gb": round(total_bytes / (1024**3), 3),
        "family_mb": {k: round(v / (1024**2), 2) for k, v in fam_bytes.items()},
        "files": rows,
    }
    (stage_dir / "manifest_v6.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    # Write kaggle model-metadata.json? Kaggle `models instances versions create` uses dir directly!
    print(f"[stage-v6] Staged {len(rows)} files -> {stage_dir} | Total = {manifest['total_gb']:.3f} GB ({mode})")
    for k, v in manifest["family_mb"].items():
        print(f"  {k:20s}: {v:8.2f} MB")
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage-dir", type=Path, default=DEFAULT_STAGE_DIR)
    ap.add_argument("--mode", choices=["hardlink", "copy", "symlink"], default="hardlink")
    ap.add_argument("--skip-pt-audit", action="store_true")
    args = ap.parse_args()
    stage_model_v6(stage_dir=args.stage_dir, mode=args.mode, audit_pt=not args.skip_pt_audit)
