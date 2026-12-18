#!/usr/bin/env python3
"""Fast GPU-accelerated Hard-Tanimoto Same-Formula Isomer Neighbor Miner (0%-Leak).

Given a fold's strictly 0%-leak `merged_isomers: dict[str, list[tuple[ik14, csmi]]]` and
precomputed `morgan256_all.pkl` (csmi -> uint8[32] packed 256-bit Morgan FP), builds:
  hard_neighbors: dict[str, np.ndarray]
    For each formula with >= 3 isomers, an int32 array of shape (M, min(top_k, M-1))
    listing the indices of the highest-Tanimoto same-formula isomers for each molecule i.
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch


@torch.no_grad()
def build_hard_tanimoto_neighbors(
    merged_isomers: dict[str, list[tuple[str, str]]],
    fp_map: dict[str, bytes],
    device: torch.device,
    top_k: int = 16,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    t0 = time.time()
    hard_nb: dict[str, np.ndarray] = {}
    n_formulas_mined = 0
    n_mols_mined = 0
    mean_top1_tans: list[float] = []

    for form, pairs in merged_isomers.items():
        M = len(pairs)
        if M < 3:
            continue
        k_use = min(top_k, M - 1)
        # If M <= top_k + 1, all other isomers are already included
        if M <= top_k + 1:
            idx = np.empty((M, k_use), dtype=np.int32)
            all_i = np.arange(M, dtype=np.int32)
            for i in range(M):
                idx[i] = np.delete(all_i, i)[:k_use]
            hard_nb[form] = idx
            n_formulas_mined += 1
            n_mols_mined += M
            continue

        # Unpack 256-bit Morgan FPs into (M, 256) float16 on GPU
        packed = np.zeros((M, 32), dtype=np.uint8)
        for i, (_, smi) in enumerate(pairs):
            b = fp_map.get(smi)
            if b is not None:
                packed[i] = np.frombuffer(b, dtype=np.uint8)
        bits = np.unpackbits(packed, axis=1)  # (M, 256) uint8 {0,1}
        x = torch.from_numpy(bits).to(device=device, dtype=torch.float16)  # (M, 256)
        pop = x.float().sum(dim=1)  # (M,)

        # Process in chunks of 2048 rows if a formula is huge (>2048 isomers)
        out_idx = np.empty((M, k_use), dtype=np.int32)
        chunk = 2048
        for r0 in range(0, M, chunk):
            r1 = min(M, r0 + chunk)
            inter = torch.matmul(x[r0:r1], x.T).float()  # (C, M)
            union = (pop[r0:r1, None] + pop[None, :] - inter).clamp(min=1.0)
            tan = inter / union
            # Mask self-similarity
            ar = torch.arange(r0, r1, device=device)
            tan[torch.arange(r1 - r0, device=device), ar] = -1.0
            vals, inds = torch.topk(tan, k=k_use, dim=1, largest=True, sorted=True)
            out_idx[r0:r1] = inds.cpu().numpy().astype(np.int32)
            if r0 == 0 and len(mean_top1_tans) < 5000:
                mean_top1_tans.append(float(vals[:, 0].mean().item()))

        hard_nb[form] = out_idx
        n_formulas_mined += 1
        n_mols_mined += M

    stats = {
        "formulas_mined": n_formulas_mined,
        "mols_mined": n_mols_mined,
        "mean_top1_tanimoto": round(float(np.mean(mean_top1_tans)) if mean_top1_tans else 0.0, 4),
        "mine_s": round(time.time() - t0, 2),
    }
    return hard_nb, stats
