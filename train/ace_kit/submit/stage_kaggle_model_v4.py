#!/usr/bin/env python3
"""Stage Team Ace v5 Kaggle Model Bundle (v4) — FP16-Only, Zero-Leak, Zero-Bloat.

Packages all verified fp16 checkpoints + ExtLib-Mega-Clean + canonical 10,226-bit fp_bits.npy
using symlinks by default (or --dry-run / --mode hardlink / --mode copy) so local disk usage
stays minimal. Strictly forbids fp32 bloat (best_ema.pt / last_ema.pt) and leaked Meta-Ranker
weights trained on oof_panel_10way_fold0.parquet.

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

CKPT_ROOT = Path("/workspace/casmi26/checkpoints")
EXTLIB_ROOT = Path("/workspace/casmi26/external/extlib_mega")
FP_BITS_SRC = Path("/workspace/casmi26/external/kaggle_assets/dmitriigluzdov_casmi26-fold-safe-fpnet/fp_bits.npy")
SUBMIT_ROOT = Path("/workspace/casmi26/submit")
DEFAULT_STAGE_DIR = SUBMIT_ROOT / "models_pkg_v4"

FP_BITS_SHA256 = "c3869e86449d6fed6e79e9655f8a7d35bd55c3138ecddfc1dae5072627e78677"

# Exact expected model bundle specification (dest_name -> (family, src_path, required_for_full_v5))
def build_bundle_spec() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    # 1. 5-fold GLACIER-PosNeg (fp16/compact ~58 MB each)
    for k in range(5):
        items.append({
            "family": "glacier_posneg",
            "dest": f"glacier_posneg_fold{k}.pt",
            "src": CKPT_ROOT / "glacier_posneg" / f"fold{k}" / f"glacier_posneg_fold{k}.pt",
            "required": True,
        })

    # 2. 5-fold ICEBERG-PosNeg (~16 MB each)
    for k in range(5):
        items.append({
            "family": "iceberg_posneg",
            "dest": f"iceberg_inten_posneg_fold{k}.pt",
            "src": CKPT_ROOT / "iceberg_posneg" / f"fold{k}" / f"iceberg_inten_posneg_fold{k}.pt",
            "required": True,
        })

    # 3. 5-fold IsomerCross-Pro (fp16 ~42 MB each)
    for k in range(5):
        items.append({
            "family": "isomercross_pro",
            "dest": f"isomercross_pro_fold{k}_fp16.pt",
            "src": CKPT_ROOT / "isomercross_pro" / f"fold{k}" / f"isomercross_pro_fold{k}_fp16.pt",
            "required": True,
        })

    # 4. 5-fold FIORA-PosNeg (fp16 ~24 MB each)
    for k in range(5):
        items.append({
            "family": "fiora_posneg",
            "dest": f"fiora_posneg_fold{k}_fp16.pt",
            "src": CKPT_ROOT / "fiora_posneg" / f"fold{k}" / f"fiora_posneg_fold{k}_fp16.pt",
            "required": True,
        })

    # 5. 5-fold Spec2FP-10226 (fp16 ~107 MB each; graceful if higher folds still training)
    for k in range(5):
        items.append({
            "family": "spec2fp_10226",
            "dest": f"spec2fp_10226_fold{k}_fp16.pt",
            "src": CKPT_ROOT / "spec2fp_10226" / f"fold{k}" / "best_ema_fp16.pt",
            "required": (k == 0),
        })

    # 6. 3-fold UltraMS-10226 (fp16 ~427 MB each; graceful if higher folds still training)
    for k in range(3):
        items.append({
            "family": "ultrams_10226",
            "dest": f"ultrams_10226_fold{k}_fp16.pt",
            "src": CKPT_ROOT / "ultrams_10226" / f"fold{k}" / "best_ema_fp16.pt",
            "required": (k == 0),
        })

    # 7. ExtLib-Mega-Clean (711K Pos+Neg, 100% NIST-free, 85 MB total)
    items.append({
        "family": "extlib_mega",
        "dest": "extlib_mega/extlib_mega_index.npz",
        "src": EXTLIB_ROOT / "extlib_mega_index.npz",
        "required": True,
    })
    items.append({
        "family": "extlib_mega",
        "dest": "extlib_mega/extlib_mega_meta.parquet",
        "src": EXTLIB_ROOT / "extlib_mega_meta.parquet",
        "required": True,
    })

    # 8. Canonical 10,226-bit fp_bits.npy + Ace v5 inference modules
    items.append({
        "family": "assets_and_code",
        "dest": "fp_bits.npy",
        "src": FP_BITS_SRC,
        "required": True,
    })
    items.append({
        "family": "assets_and_code",
        "dest": "ace_infer.py",
        "src": SUBMIT_ROOT / "ace_infer.py",
        "required": True,
    })
    items.append({
        "family": "assets_and_code",
        "dest": "ace_v5_ext.py",
        "src": SUBMIT_ROOT / "ace_v5_ext.py",
        "required": True,
    })

    return items


def _fmt_mb(n_bytes: int) -> str:
    return f"{n_bytes / (1024 * 1024):7.2f} MB"


def stage_model_v4(
    stage_dir: Path = DEFAULT_STAGE_DIR,
    mode: str = "symlink",
    dry_run: bool = False,
    allow_pending: bool = True,
) -> dict[str, Any]:
    spec = build_bundle_spec()
    present_rows: list[dict[str, Any]] = []
    missing_rows: list[dict[str, Any]] = []
    family_bytes: dict[str, int] = {}
    family_counts: dict[str, tuple[int, int]] = {}

    for item in spec:
        fam = item["family"]
        src = Path(item["src"])
        dest = item["dest"]

        # Guard: strictly forbid fp32 bloat or leaked meta_ranker artifacts
        src_name = src.name.lower()
        assert src_name not in ("best_ema.pt", "last_ema.pt"), f"Forbidden fp32 checkpoint: {src}"
        assert "meta_ranker" not in str(src).lower(), f"Forbidden leaked meta_ranker artifact: {src}"

        have, tot = family_counts.get(fam, (0, 0))
        if src.is_file():
            sz = src.stat().st_size
            if dest == "fp_bits.npy":
                digest = hashlib.sha256(src.read_bytes()).hexdigest()
                if digest != FP_BITS_SHA256:
                    raise ValueError(f"fp_bits.npy SHA-256 mismatch: {digest}")
            present_rows.append({
                "family": fam,
                "dest": dest,
                "src": str(src),
                "bytes": sz,
            })
            family_bytes[fam] = family_bytes.get(fam, 0) + sz
            family_counts[fam] = (have + 1, tot + 1)
        else:
            missing_rows.append({
                "family": fam,
                "dest": dest,
                "src": str(src),
                "required": bool(item["required"]),
            })
            family_counts[fam] = (have, tot + 1)

    missing_required = [m for m in missing_rows if m["required"]]
    if missing_required and not allow_pending:
        raise FileNotFoundError(f"Missing required files: {missing_required}")

    total_bytes = sum(r["bytes"] for r in present_rows)

    if not dry_run:
        stage_dir.mkdir(parents=True, exist_ok=True)
        for r in present_rows:
            dst_path = stage_dir / r["dest"]
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            if dst_path.exists() or dst_path.is_symlink():
                dst_path.unlink()
            src_path = Path(r["src"])
            if mode == "symlink":
                os.symlink(src_path, dst_path)
            elif mode == "hardlink":
                os.link(src_path, dst_path)
            elif mode == "copy":
                shutil.copy2(src_path, dst_path)
            else:
                raise ValueError(f"Unknown mode: {mode}")

    manifest = {
        "version": "ace_v5_kaggle_model_v4",
        "mode": "dry_run" if dry_run else mode,
        "stage_dir": str(stage_dir),
        "n_present": len(present_rows),
        "n_missing_pending": len(missing_rows),
        "total_bytes": total_bytes,
        "total_gb": round(total_bytes / (1024 ** 3), 3),
        "family_summary": {
            fam: {
                "present": family_counts[fam][0],
                "expected": family_counts[fam][1],
                "mb": round(family_bytes.get(fam, 0) / (1024 * 1024), 2),
            }
            for fam in family_counts
        },
        "files": present_rows,
        "pending_files": missing_rows,
    }
    if not dry_run:
        (stage_dir / "manifest_v4.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return manifest


def print_manifest(manifest: dict[str, Any]) -> None:
    print(f"=== Ace v5 Kaggle Model v4 Staging Manifest ({manifest['mode']}) ===")
    print(f"Target dir : {manifest['stage_dir']}")
    print(f"Present    : {manifest['n_present']} files | Pending: {manifest['n_missing_pending']} files")
    print(f"Total size : {manifest['total_bytes']:,} bytes ({manifest['total_gb']:.3f} GB) [FP16-only, 0 fp32 bloat, 0 leaked meta]")
    print("\n--- Per-Family Summary ---")
    for fam, info in manifest["family_summary"].items():
        status = "READY" if info["present"] == info["expected"] else f"PARTIAL ({info['present']}/{info['expected']})"
        print(f"  {fam:<18s}: {info['present']}/{info['expected']} files | {info['mb']:8.2f} MB | {status}")
    print("\n--- Staged File List ---")
    for r in manifest["files"]:
        print(f"  [OK]   {_fmt_mb(r['bytes'])}  {r['dest']:<42s} <- {r['src']}")
    if manifest["pending_files"]:
        print("\n--- Pending (Training in Progress) ---")
        for m in manifest["pending_files"]:
            print(f"  [WAIT] {'--':>10s}  {m['dest']:<42s} <- {m['src']}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage Ace v5 Kaggle Model v4 bundle (FP16-only, zero-leak).")
    ap.add_argument("--stage-dir", type=Path, default=DEFAULT_STAGE_DIR)
    ap.add_argument("--mode", choices=["symlink", "hardlink", "copy"], default="symlink")
    ap.add_argument("--dry-run", action="store_true", help="Print manifest & size checks without writing files")
    ap.add_argument("--strict", action="store_true", help="Fail if any fold is still pending training")
    args = ap.parse_args()

    manifest = stage_model_v4(
        stage_dir=args.stage_dir,
        mode=args.mode,
        dry_run=args.dry_run,
        allow_pending=not args.strict,
    )
    print_manifest(manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
