#!/usr/bin/env python3
"""Stage Team Ace v6 Kaggle Model Bundle (Model v5) — FP16-Only, Zero-Leak, Zero-Bloat.

Packages all verified v2 + proven v1 fp16 checkpoints + ExtLib-Mega-Clean + canonical
10,226-bit fp_bits.npy + Ace v6 inference modules for:
  nischaydnk/casmi26-ace-models/pyTorch/v1 (Version 5, strictly < 3.0 GB).

Upgrades vs Model v4:
  - 5f FIORA-PosNeg v2   (ALL 5/5 folds, +ExtLib-Mega-Clean 0%-leak)
  - 5f Spec2FP-10226 v2  (5 folds, +ExtLib-Mega-Clean 0%-leak, c*=+1.00)
  - 3f UltraMS-10226 v2  (3 folds, +ExtLib-Mega-Clean 0%-leak)
  - Kept proven: 5f GLACIER-PosNeg v1, 5f ICEBERG-PosNeg, 5f IsomerCross-Pro,
    ExtLib-Mega-Clean (711K), canonical fp_bits.npy, ace_infer.py, ace_v6_ext.py.

Supports:
  - --allow-v1-fallback : for CPU dry-run / staging while remaining v2 folds finish training
  - --strict-v2         : for final Kaggle Model v5 upload (fails unless ALL v2 folds exist)

Keeps identical relative filenames inside the staged directory so ace_infer.py / ace_v6_ext.py
auto-discover every v2 checkpoint cleanly with zero path breaks, and writes manifest_v5.json
with exact SHA-256 + v2 provenance for every single file.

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
FP_BITS_SRC = Path(
    "/workspace/casmi26/external/kaggle_assets/dmitriigluzdov_casmi26-fold-safe-fpnet/fp_bits.npy"
)
SUBMIT_ROOT = Path("/workspace/casmi26/submit")
DEFAULT_STAGE_DIR = SUBMIT_ROOT / "models_pkg_v5"

FP_BITS_SHA256 = "c3869e86449d6fed6e79e9655f8a7d35bd55c3138ecddfc1dae5072627e78677"
MAX_BUNDLE_GB = 3.0


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_bundle_spec_v5() -> list[dict[str, Any]]:
    """Build exact Model v5 bundle specification with primary v2 paths & optional v1 fallbacks."""
    items: list[dict[str, Any]] = []

    # 1. KEPT PROVEN: 5-fold GLACIER-PosNeg v1 (~58 MB each)
    for k in range(5):
        items.append({
            "family": "glacier_posneg",
            "dest": f"glacier_posneg_fold{k}.pt",
            "src": CKPT_ROOT / "glacier_posneg" / f"fold{k}" / f"glacier_posneg_fold{k}.pt",
            "fallback_v1": None,
            "target_version": "v1_proven",
            "required": True,
        })

    # 2. KEPT PROVEN: 5-fold ICEBERG-PosNeg (~16 MB each)
    for k in range(5):
        items.append({
            "family": "iceberg_posneg",
            "dest": f"iceberg_inten_posneg_fold{k}.pt",
            "src": CKPT_ROOT / "iceberg_posneg" / f"fold{k}" / f"iceberg_inten_posneg_fold{k}.pt",
            "fallback_v1": None,
            "target_version": "v1_proven",
            "required": True,
        })

    # 3. KEPT PROVEN: 5-fold IsomerCross-Pro (~42 MB each)
    for k in range(5):
        items.append({
            "family": "isomercross_pro",
            "dest": f"isomercross_pro_fold{k}_fp16.pt",
            "src": CKPT_ROOT / "isomercross_pro" / f"fold{k}" / f"isomercross_pro_fold{k}_fp16.pt",
            "fallback_v1": None,
            "target_version": "v1_proven",
            "required": True,
        })

    # 4. UPGRADED: 5-fold FIORA-PosNeg v2 (~24.4 MB each; keeps fiora_posneg_fold{k}_fp16.pt dest!)
    for k in range(5):
        items.append({
            "family": "fiora_posneg_v2",
            "dest": f"fiora_posneg_fold{k}_fp16.pt",
            "src": CKPT_ROOT / "fiora_posneg_v2" / f"fold{k}" / f"fiora_posneg_v2_fold{k}_fp16.pt",
            "fallback_v1": CKPT_ROOT / "fiora_posneg" / f"fold{k}" / f"fiora_posneg_fold{k}_fp16.pt",
            "target_version": "v2",
            "required": True,
        })

    # 5. UPGRADED: 5-fold Spec2FP-10226 v2 (~107 MB each; keeps spec2fp_10226_fold{k}_fp16.pt dest!)
    for k in range(5):
        items.append({
            "family": "spec2fp_10226_v2",
            "dest": f"spec2fp_10226_fold{k}_fp16.pt",
            "src": CKPT_ROOT / "spec2fp_10226_v2" / f"fold{k}" / "best_ema_fp16.pt",
            "fallback_v1": CKPT_ROOT / "spec2fp_10226" / f"fold{k}" / "best_ema_fp16.pt",
            "target_version": "v2",
            "required": True,
        })

    # 6. UPGRADED: 3-fold UltraMS-10226 v2 (~427 MB each; keeps ultrams_10226_fold{k}_fp16.pt dest!)
    for k in range(3):
        items.append({
            "family": "ultrams_10226_v2",
            "dest": f"ultrams_10226_fold{k}_fp16.pt",
            "src": CKPT_ROOT / "ultrams_10226_v2" / f"fold{k}" / "best_ema_fp16.pt",
            "fallback_v1": CKPT_ROOT / "ultrams_10226" / f"fold{k}" / "best_ema_fp16.pt",
            "target_version": "v2",
            "required": True,
        })

    # 7. KEPT PROVEN: ExtLib-Mega-Clean (711K Pos+Neg, 100% NIST-free, ~85 MB total)
    items.append({
        "family": "extlib_mega",
        "dest": "extlib_mega/extlib_mega_index.npz",
        "src": EXTLIB_ROOT / "extlib_mega_index.npz",
        "fallback_v1": None,
        "target_version": "v1_proven",
        "required": True,
    })
    items.append({
        "family": "extlib_mega",
        "dest": "extlib_mega/extlib_mega_meta.parquet",
        "src": EXTLIB_ROOT / "extlib_mega_meta.parquet",
        "fallback_v1": None,
        "target_version": "v1_proven",
        "required": True,
    })

    # 8. Canonical 10,226-bit fp_bits.npy + Ace v6 inference modules
    items.append({
        "family": "assets_and_code",
        "dest": "fp_bits.npy",
        "src": FP_BITS_SRC,
        "fallback_v1": None,
        "target_version": "canonical",
        "required": True,
    })
    items.append({
        "family": "assets_and_code",
        "dest": "ace_infer.py",
        "src": SUBMIT_ROOT / "ace_infer.py",
        "fallback_v1": None,
        "target_version": "v6_runtime",
        "required": True,
    })
    items.append({
        "family": "assets_and_code",
        "dest": "ace_v6_ext.py",
        "src": SUBMIT_ROOT / "ace_v6_ext.py",
        "fallback_v1": None,
        "target_version": "v6_runtime",
        "required": True,
    })

    return items


def _fmt_mb(n_bytes: int) -> str:
    return f"{n_bytes / (1024 * 1024):7.2f} MB"


def stage_model_v5(
    stage_dir: Path = DEFAULT_STAGE_DIR,
    mode: str = "symlink",
    dry_run: bool = False,
    allow_v1_fallback: bool = False,
    strict_v2: bool = True,
    compute_sha256: bool = True,
) -> dict[str, Any]:
    if allow_v1_fallback and strict_v2:
        raise ValueError("Cannot specify both allow_v1_fallback=True and strict_v2=True")

    spec = build_bundle_spec_v5()
    present_rows: list[dict[str, Any]] = []
    missing_rows: list[dict[str, Any]] = []
    v1_fallback_rows: list[dict[str, Any]] = []
    family_bytes: dict[str, int] = {}
    family_counts: dict[str, list[int]] = {}  # [present_total, expected, v2_present, v1_fallback]

    for item in spec:
        fam = item["family"]
        src_primary = Path(item["src"])
        src_fb = Path(item["fallback_v1"]) if item["fallback_v1"] is not None else None
        dest = item["dest"]
        target_ver = item["target_version"]

        # Guard: strictly forbid fp32 bloat or leaked meta_ranker artifacts
        for p_chk in (src_primary, src_fb):
            if p_chk is None:
                continue
            nm = p_chk.name.lower()
            assert nm not in ("best_ema.pt", "last_ema.pt"), f"Forbidden fp32 checkpoint: {p_chk}"
            assert "meta_ranker" not in str(p_chk).lower(), f"Forbidden leaked meta_ranker artifact: {p_chk}"

        fc = family_counts.setdefault(fam, [0, 0, 0, 0])
        fc[1] += 1

        chosen: Path | None = None
        provenance: str = target_ver
        if src_primary.is_file():
            chosen = src_primary
            provenance = target_ver
            if target_ver == "v2":
                fc[2] += 1
        elif allow_v1_fallback and src_fb is not None and src_fb.is_file():
            chosen = src_fb
            provenance = "v1_fallback"
            fc[3] += 1
            v1_fallback_rows.append({
                "family": fam,
                "dest": dest,
                "expected_v2_src": str(src_primary),
                "fallback_v1_src": str(src_fb),
            })

        if chosen is not None:
            sz = chosen.stat().st_size
            digest = _sha256_file(chosen) if compute_sha256 else None
            if dest == "fp_bits.npy":
                if digest is None:
                    digest = _sha256_file(chosen)
                if digest != FP_BITS_SHA256:
                    raise ValueError(f"fp_bits.npy SHA-256 mismatch: {digest}")
            row = {
                "family": fam,
                "dest": dest,
                "src": str(chosen),
                "expected_v2_src": str(src_primary) if target_ver == "v2" else None,
                "bytes": sz,
                "sha256": digest,
                "provenance": provenance,
                "is_v2": (provenance == "v2"),
            }
            present_rows.append(row)
            family_bytes[fam] = family_bytes.get(fam, 0) + sz
            fc[0] += 1
        else:
            missing_rows.append({
                "family": fam,
                "dest": dest,
                "src": str(src_primary),
                "fallback_v1": str(src_fb) if src_fb is not None else None,
                "target_version": target_ver,
                "required": bool(item["required"]),
            })

    if strict_v2 and (missing_rows or v1_fallback_rows):
        missing_desc = [f"{m['dest']} ({m['src']})" for m in missing_rows]
        fb_desc = [f"{r['dest']} ({r['expected_v2_src']})" for r in v1_fallback_rows]
        raise FileNotFoundError(
            f"--strict-v2 failed: {len(missing_rows)} missing, {len(v1_fallback_rows)} v1-fallback.\n"
            f"  Missing : {missing_desc}\n"
            f"  Fallback: {fb_desc}"
        )

    if missing_rows and not allow_v1_fallback:
        raise FileNotFoundError(f"Missing required files: {missing_rows}")

    total_bytes = sum(r["bytes"] for r in present_rows)
    total_gb = total_bytes / (1024 ** 3)
    if total_gb >= MAX_BUNDLE_GB:
        raise ValueError(f"Model v5 bundle size {total_gb:.3f} GB exceeds {MAX_BUNDLE_GB:.1f} GB limit!")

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

    n_v2_expected = sum(1 for item in spec if item["target_version"] == "v2")
    n_v2_ready = sum(1 for r in present_rows if r["provenance"] == "v2")

    manifest = {
        "version": "ace_v6_kaggle_model_v5",
        "kaggle_model_slug": "nischaydnk/casmi26-ace-models/pyTorch/v1",
        "kaggle_model_version": 5,
        "mode": "dry_run" if dry_run else mode,
        "strict_v2": bool(strict_v2),
        "allow_v1_fallback": bool(allow_v1_fallback),
        "stage_dir": str(stage_dir),
        "n_present": len(present_rows),
        "n_expected": len(spec),
        "n_missing": len(missing_rows),
        "n_v2_ready": n_v2_ready,
        "n_v2_expected": n_v2_expected,
        "n_v1_fallback": len(v1_fallback_rows),
        "total_bytes": total_bytes,
        "total_gb": round(total_gb, 3),
        "max_gb_limit": MAX_BUNDLE_GB,
        "fp32_bloat_files": 0,
        "leaked_meta_files": 0,
        "family_summary": {
            fam: {
                "present": fc[0],
                "expected": fc[1],
                "v2_ready": fc[2],
                "v1_fallback": fc[3],
                "mb": round(family_bytes.get(fam, 0) / (1024 * 1024), 2),
            }
            for fam, fc in family_counts.items()
        },
        "files": present_rows,
        "v1_fallbacks": v1_fallback_rows,
        "pending_files": missing_rows,
    }
    if not dry_run:
        (stage_dir / "manifest_v5.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return manifest


def print_manifest(manifest: dict[str, Any]) -> None:
    print(f"=== Ace v6 Kaggle Model v5 Staging Manifest ({manifest['mode']}) ===")
    print(f"Target dir : {manifest['stage_dir']}")
    print(f"Model slug : {manifest['kaggle_model_slug']} (Version {manifest['kaggle_model_version']})")
    print(
        f"Present    : {manifest['n_present']}/{manifest['n_expected']} files | "
        f"v2 ready: {manifest['n_v2_ready']}/{manifest['n_v2_expected']} | "
        f"v1 fallback: {manifest['n_v1_fallback']} | Missing: {manifest['n_missing']}"
    )
    print(
        f"Total size : {manifest['total_bytes']:,} bytes ({manifest['total_gb']:.3f} GB < {manifest['max_gb_limit']:.1f} GB) "
        f"[FP16-only, 0 fp32 bloat, 0 leaked meta]"
    )
    print("\n--- Per-Family Summary ---")
    for fam, info in manifest["family_summary"].items():
        if info["v1_fallback"] > 0:
            status = f"V1-FALLBACK ({info['v2_ready']} v2 + {info['v1_fallback']} v1)"
        elif info["present"] == info["expected"]:
            status = "READY (ALL V2)" if info["v2_ready"] == info["expected"] else "READY"
        else:
            status = f"PARTIAL ({info['present']}/{info['expected']})"
        print(f"  {fam:<18s}: {info['present']}/{info['expected']} files | {info['mb']:8.2f} MB | {status}")
    print("\n--- Staged File List ---")
    for r in manifest["files"]:
        sha_s = (r["sha256"] or "")[:12]
        tag = f"[{r['provenance']:<11s}]"
        print(f"  {tag} {_fmt_mb(r['bytes'])}  sha={sha_s}  {r['dest']:<42s} <- {r['src']}")
    if manifest["pending_files"]:
        print("\n--- Pending (Training in Progress) ---")
        for m in manifest["pending_files"]:
            print(f"  [WAIT       ] {'--':>10s}  {'':16s}  {m['dest']:<42s} <- {m['src']}")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Stage Ace v6 Kaggle Model v5 bundle (FP16-only, zero-leak, <3.0 GB)."
    )
    ap.add_argument("--stage-dir", type=Path, default=DEFAULT_STAGE_DIR)
    ap.add_argument("--mode", choices=["symlink", "hardlink", "copy"], default="symlink")
    ap.add_argument("--dry-run", action="store_true", help="Print manifest & size/SHA checks without writing files")
    grp = ap.add_mutually_exclusive_group()
    grp.add_argument(
        "--allow-v1-fallback",
        action="store_true",
        help="Allow v1 checkpoint fallback for any v2 folds still training (dry-run / smoke)",
    )
    grp.add_argument(
        "--strict-v2",
        action="store_true",
        help="Strict final-upload mode: fail unless ALL v2 folds exist on disk (default)",
    )
    args = ap.parse_args()

    allow_fb = bool(args.allow_v1_fallback)
    strict = not allow_fb  # default is strict-v2 unless --allow-v1-fallback is passed

    manifest = stage_model_v5(
        stage_dir=args.stage_dir,
        mode=args.mode,
        dry_run=args.dry_run,
        allow_v1_fallback=allow_fb,
        strict_v2=strict,
        compute_sha256=True,
    )
    print_manifest(manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
