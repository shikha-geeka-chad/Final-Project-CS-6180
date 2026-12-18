"""Exact 10,226-bit fingerprint specification matching PubChem 105.9M, VT0 47.7M, and v2-pool.

Matches byte-for-byte:
  - `ahmedberatozer/casmi26-v3-models/code/casmi/chem.py` (`raw_fingerprint`)
  - `ahmedberatozer/casmi26-v2-pool/fp_bits.npy` & `pool_fp.npy`
  - `dmitriigluzdov/casmi26-fold-safe-fpnet/fp_bits.npy`
  - `dmitriigluzdov/casmi26-pubchem-popularity-prior` (`FingerprintIndex(..., view='public')`,
    105,875,489 PubChem structures, 1,279 bytes/row, `bitorder='big'`)
  - `ishankarnick/casmi26-vt0` (`vt_core.py` scoring over 47.7M virtual natural products)

Layout (RDKit 2026.03.3):
  Raw concatenated vector: 16,551 uint8 bits across 7 blocks:
    0..4096      (4096): ecfp4  GetMorganGenerator(radius=2, fpSize=4096)                     -> 1464 selected [    0..1464)
    4096..8192   (4096): ecfp6  GetMorganGenerator(radius=3, fpSize=4096)                     -> 3278 selected [ 1464..4742)
    8192..10240  (2048): fcfp4  GetMorganGenerator(radius=2, fpSize=2048, MorganFeatureInv)   ->  792 selected [ 4742..5534)
    10240..12288 (2048): rdk6   GetRDKitFPGenerator(fpSize=2048, maxPath=6)                   -> 2048 selected [ 5534..7582)
    12288..14336 (2048): ap     GetAtomPairGenerator(fpSize=2048)                             -> 1678 selected [ 7582..9260)
    14336..16384 (2048): tt     GetTopologicalTorsionGenerator(fpSize=2048)                   ->  827 selected [ 9260..10087)
    16384..16551 ( 167): maccs  MACCSkeys.GenMACCSKeys(mol)                                   ->  139 selected [10087..10226)

  Selected bits: `fp_bits.npy` (10,226 sorted int32 indices, SHA-256
    c3869e86449d6fed6e79e9655f8a7d35bd55c3138ecddfc1dae5072627e78677).
  Packed format: `np.packbits(fp_10226, axis=-1, bitorder='big')` -> 1,279 uint8 bytes/mol
    (MSB-first within each byte, final 6 padding bits zero).
"""

from __future__ import annotations

import hashlib
import multiprocessing as mp
import os
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import rdkit
from rdkit import Chem, RDLogger
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

EXPECTED_RDKIT_VERSION = "2026.03.3"
FP_RAW_BITS = 16551
FP_SELECTED_BITS = 10226
FP_PACKED_BYTES = 1279  # ceil(10226 / 8)
FP_BITORDER = "big"
FP_BITS_SHA256 = "c3869e86449d6fed6e79e9655f8a7d35bd55c3138ecddfc1dae5072627e78677"

FP_BLOCKS = (
    ("ecfp4", 4096, 0, 4096, 0, 1464),
    ("ecfp6", 4096, 4096, 8192, 1464, 4742),
    ("fcfp4", 2048, 8192, 10240, 4742, 5534),
    ("rdk6", 2048, 10240, 12288, 5534, 7582),
    ("ap", 2048, 12288, 14336, 7582, 9260),
    ("tt", 2048, 14336, 16384, 9260, 10087),
    ("maccs", 167, 16384, 16551, 10087, 10226),
)

DEFAULT_FP_BITS_PATHS = (
    "/workspace/casmi26/external/kaggle_assets/dmitriigluzdov_casmi26-fold-safe-fpnet/fp_bits.npy",
    "/kaggle/input/datasets/dmitriigluzdov/casmi26-fold-safe-fpnet/fp_bits.npy",
    "/kaggle/input/casmi26-fold-safe-fpnet/fp_bits.npy",
    "/kaggle/input/datasets/ahmedberatozer/casmi26-v2-pool/fp_bits.npy",
    "/kaggle/input/casmi26-v2-pool/fp_bits.npy",
)

_GENS: dict | None = None
_CACHED_BITS: np.ndarray | None = None


def load_fp_bits(path: str | Path | None = None, verify_sha256: bool = True) -> np.ndarray:
    """Load and verify the canonical 10,226-bit selection index array."""
    global _CACHED_BITS
    if path is None and _CACHED_BITS is not None:
        return _CACHED_BITS

    resolved: Path | None = None
    if path is not None:
        resolved = Path(path)
    else:
        for cand in DEFAULT_FP_BITS_PATHS:
            p = Path(cand)
            if p.is_file():
                resolved = p
                break
    if resolved is None or not resolved.is_file():
        raise FileNotFoundError(
            "Could not locate fp_bits.npy in default locations; pass path explicitly."
        )

    if verify_sha256:
        digest = hashlib.sha256(resolved.read_bytes()).hexdigest()
        if digest != FP_BITS_SHA256:
            raise ValueError(
                f"fp_bits.npy SHA-256 mismatch: expected {FP_BITS_SHA256}, got {digest}"
            )

    bits = np.load(resolved).astype(np.int32, copy=False)
    if bits.shape != (FP_SELECTED_BITS,) or not np.all(np.diff(bits) > 0):
        raise ValueError(f"Invalid fp_bits array: shape={bits.shape}")
    if path is None:
        _CACHED_BITS = bits
    return bits


def _get_gens() -> dict:
    """Lazily construct RDKit fingerprint generators (per process)."""
    global _GENS
    if _GENS is None:
        g = rdFingerprintGenerator
        _GENS = {
            "ecfp4": g.GetMorganGenerator(radius=2, fpSize=4096),
            "ecfp6": g.GetMorganGenerator(radius=3, fpSize=4096),
            "fcfp4": g.GetMorganGenerator(
                radius=2,
                fpSize=2048,
                atomInvariantsGenerator=g.GetMorganFeatureAtomInvGen(),
            ),
            "rdk6": g.GetRDKitFPGenerator(fpSize=2048, maxPath=6),
            "ap": g.GetAtomPairGenerator(fpSize=2048),
            "tt": g.GetTopologicalTorsionGenerator(fpSize=2048),
        }
    return _GENS


def compute_raw_16551(smiles: str) -> Optional[np.ndarray]:
    """Compute the full 16,551-bit raw uint8 (0/1) fingerprint for a SMILES string."""
    if not isinstance(smiles, str) or not smiles:
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        gens = _get_gens()
        parts = [
            gens[name].GetFingerprintAsNumPy(mol).astype(np.uint8)
            for name in ("ecfp4", "ecfp6", "fcfp4", "rdk6", "ap", "tt")
        ]
        parts.append(np.array(list(MACCSkeys.GenMACCSKeys(mol)), dtype=np.uint8))
        out = np.concatenate(parts)
        assert out.shape == (FP_RAW_BITS,)
        return out
    except Exception:
        return None


def compute_fp_10226(
    smiles: str,
    fp_bits: np.ndarray | None = None,
    *,
    packed: bool = False,
) -> Optional[np.ndarray]:
    """Compute the exact 10,226-bit fingerprint (unpacked uint8 or packed 1,279-byte big-endian)."""
    raw = compute_raw_16551(smiles)
    if raw is None:
        return None
    bits = load_fp_bits() if fp_bits is None else fp_bits
    sel = raw[bits]
    if packed:
        return np.packbits(sel, bitorder=FP_BITORDER)
    return sel


def pack_fp_10226(bits: np.ndarray) -> np.ndarray:
    """Pack (..., 10226) {0,1} array into (..., 1279) uint8 big-endian bytes."""
    arr = np.asarray(bits, dtype=np.uint8)
    if arr.shape[-1] != FP_SELECTED_BITS:
        raise ValueError(f"Expected last dim {FP_SELECTED_BITS}, got {arr.shape[-1]}")
    return np.packbits(arr, axis=-1, bitorder=FP_BITORDER)


def unpack_fp_10226(packed: np.ndarray, dtype=np.uint8) -> np.ndarray:
    """Unpack (..., 1279) uint8 big-endian bytes into (..., 10226) array."""
    arr = np.asarray(packed, dtype=np.uint8)
    if arr.shape[-1] != FP_PACKED_BYTES:
        raise ValueError(f"Expected last dim {FP_PACKED_BYTES}, got {arr.shape[-1]}")
    out = np.unpackbits(arr, axis=-1, bitorder=FP_BITORDER)[..., :FP_SELECTED_BITS]
    return out if dtype is np.uint8 else out.astype(dtype)


def unpack_fp_10226_torch(packed_tensor):
    """GPU/CPU PyTorch unpack matching `casmi.fpnet.unpack_gpu` (bitorder='big')."""
    import torch

    shifts = torch.arange(7, -1, -1, device=packed_tensor.device, dtype=torch.uint8)
    bits = (packed_tensor.unsqueeze(-1) >> shifts) & 1
    return bits.reshape(*packed_tensor.shape[:-1], -1)[..., :FP_SELECTED_BITS].float()


def _worker_init(fp_bits_arr: np.ndarray) -> None:
    global _GENS, _CACHED_BITS
    RDLogger.DisableLog("rdApp.*")
    _GENS = None
    _CACHED_BITS = fp_bits_arr
    _get_gens()


def _worker_chunk(smiles_chunk: list[str]) -> tuple[np.ndarray, np.ndarray]:
    bits = _CACHED_BITS
    n = len(smiles_chunk)
    packed = np.zeros((n, FP_PACKED_BYTES), dtype=np.uint8)
    valid = np.zeros(n, dtype=bool)
    for i, smi in enumerate(smiles_chunk):
        fp = compute_fp_10226(smi, bits, packed=True)
        if fp is not None:
            packed[i] = fp
            valid[i] = True
    return packed, valid


def compute_fp_10226_batch(
    smiles_list: Sequence[str],
    fp_bits: np.ndarray | None = None,
    *,
    n_workers: int | None = None,
    chunksize: int = 2048,
) -> tuple[np.ndarray, np.ndarray]:
    """Parallel CPU computation of packed (N, 1279) uint8 fingerprints + (N,) valid mask."""
    bits = load_fp_bits() if fp_bits is None else fp_bits
    n = len(smiles_list)
    if n == 0:
        return np.zeros((0, FP_PACKED_BYTES), dtype=np.uint8), np.zeros(0, dtype=bool)

    if n_workers is None:
        n_workers = min(64, max(1, (os.cpu_count() or 1) // 3))

    if n_workers <= 1 or n < 1000:
        return _worker_chunk(list(smiles_list))

    chunks = [list(smiles_list[i : i + chunksize]) for i in range(0, n, chunksize)]
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=n_workers, initializer=_worker_init, initargs=(bits,)) as pool:
        results = pool.map(_worker_chunk, chunks)

    packed = np.concatenate([r[0] for r in results], axis=0)
    valid = np.concatenate([r[1] for r in results], axis=0)
    return packed, valid


if __name__ == "__main__":
    assert rdkit.__version__ == EXPECTED_RDKIT_VERSION, (
        f"Expected RDKit {EXPECTED_RDKIT_VERSION}, got {rdkit.__version__}"
    )
    bits = load_fp_bits()
    caffeine = "Cn1cnc2c1c(=O)n(C)c(=O)n2C"
    fp_u = compute_fp_10226(caffeine, bits, packed=False)
    fp_p = compute_fp_10226(caffeine, bits, packed=True)
    assert fp_u is not None and fp_p is not None
    assert fp_u.shape == (FP_SELECTED_BITS,)
    assert fp_p.shape == (FP_PACKED_BYTES,)
    assert np.array_equal(unpack_fp_10226(fp_p), fp_u)
    print(
        f"fp_10226_spec self-test PASSED (RDKit {rdkit.__version__}, "
        f"caffeine active bits={int(fp_u.sum())}/{FP_SELECTED_BITS}, packed={len(fp_p)}B)"
    )
