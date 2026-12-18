#!/usr/bin/env python3
"""Standalone Kaggle-Ready Model & Inference Engine for 5-Fold Ace-FragCross-GNN v2 (`Ace v15`).

100% ZERO-FINGERPRINT, ZERO-FORMULA-SHORTCUT, ALL-POLARITY & ALL-ADDUCT Architecture:
  1. 2D Molecular Graph Encoder (`FragGraphEncoderV2`, 6-layer Edge-Gated GINE+ with Virtual Node)
     + Pure-Numba Exact 1-Bond Acyclic & 2-Bond Ring-Cut Fragment Bank (`MAX_CUTS=48`, `<0.05 ms/mol`).
     - ZERO Morgan/MACCS/FP10226 fingerprints, ZERO ExactMolWt / atom-count formula shortcuts!
     - Each structural cut carries its exact monoisotopic neutral fragment mass, cut physics flags,
       and incident GNN atom embeddings (`H_atoms[u], H_atoms[v]`).
  2. All-Polarity & Instrument-Aware MS/MS Peak Transformer (`PeakTransformerEncoderV2`, 4 layers, `d=256`):
     - Top-64 peaks sorted by intensity descending.
     - Multi-scale sinusoidal Fourier encodings of BOTH fragment `peak_mz` AND neutral loss
       `prec_mz - peak_mz` (sub-Da mass defect), pairwise `|mz_i - mz_j|` attention bias,
       plus `(adduct_id, polarity, inst_id, ce_ev, ce_is_merged)` conditioning!
     - Outputs BOTH Top-32 individual peak tokens `P_toks [32, 64]` AND 8 global spectrum slots `S_slots [8, 256]`.
  3. Differentiable Adduct-Aware Exact-Mass Peak <-> Cut-Fragment Resonance Head (`ExactMassResonanceCrossHead`):
     - Evaluates 13 exact ion & neutral-loss H-transfer channels (`[F+H+/-2H]`, `[F+Adduct+/-H]`,
       `NL=[Prec-mz] vs [F+/-2H]`) across ALL adducts (`[M+H]+, [M-H]-, [M+Na]+, [M+K]+, [M+NH4]+,
       [M+Cl]-, [M+CH2O2-H]-, [M-H2O+H]+`, etc.) in ONE fast FP32 pass!
     - Cross-attends observed peaks with matching candidate cut embeddings AND computes within-pool
       K-isomer diagnostic peak-explanation differentials (`std_K`-weighted peak uniqueness!).
     - Fused with Bidirectional Slot Cross-Attention (`S_slots [8] <-> H_slots [16]`) for multi-step
       rearrangements beyond 1/2-bond cuts.
  4. Polarity-Balanced Quality Multi-Spectrum Pool + 3-Layer K-Isomer Differential Set Transformer.

T4 FP16 Safety:
  - All LayerNorms, Fourier encodings, exact-mass resonance diffs, segmented softmax / `index_add_`,
    and cross-attention softmax execute strictly in FP32 (`autocast(enabled=False)`).
  - Compact ~21 MB FP16/fold (~105 MB total for 5 folds), 100% offline-loadable (`weights_only=True`).
"""

from __future__ import annotations

import math
import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from numba import njit

# Reuse exact canonical RDKit graph featurizer & adduct vocabulary from ace_fragcross_ext (read-only!)
sys.path.insert(0, "/workspace/casmi26/submit")
from ace_fragcross_ext import (
    ADDUCT_ALIASES,
    ADDUCT_TO_ID,
    ATOM_Z_MAP,
    MAX_PEAKS,
    N_ADDUCTS,
    N_ATOM_Z,
    EdgeGatedGINELayer,
    MultiScaleMassFourier,
    PeakTransformerLayer,
    SafeLayerNorm,
    adduct_to_id,
    featurize_smiles_csr,
    pack_top64_peaks,
)

MAX_CUTS = 48
RES_PEAKS = 32
N_INSTS = 5  # 0:other/unk, 1:timsTOF, 2:Orbitrap, 3:QTOF, 4:QFT/FTICR

# Exact monoisotopic masses matching ATOM_Z_MAP:
# {6:0, 7:1, 8:2, 16:3, 15:4, 9:5, 17:6, 35:7, 53:8, 5:9, 14:10, 34:11, 11:12, 19:13}
ATOM_MONO_MASS = np.array([
    12.0000000,   # 0: C
    14.0030740,   # 1: N
    15.9949146,   # 2: O
    31.9720712,   # 3: S
    30.9737620,   # 4: P
    18.9984032,   # 5: F
    34.9688527,   # 6: Cl
    78.9183376,   # 7: Br
    126.9044719,  # 8: I
    11.0093052,   # 9: B
    27.9769265,   # 10: Si
    79.9165218,   # 11: Se
    22.9897693,   # 12: Na
    38.9637065,   # 13: K
    12.0000000,   # 14: other
    0.0,          # 15: dummy
], dtype=np.float64)
H_MONO_MASS = 1.007825032
E_MASS = 0.00054858

# Exact adduct ion delta mass (added to neutral fragment M to form [M + Adduct])
ADDUCT_DELTA_MASS = np.zeros(N_ADDUCTS, dtype=np.float32)
ADDUCT_DELTA_MASS[0] = 1.007276      # <UNK>
ADDUCT_DELTA_MASS[1] = 1.007276      # [M+H]+
ADDUCT_DELTA_MASS[2] = -1.007276     # [M-H]-
ADDUCT_DELTA_MASS[3] = 18.033826     # [M+NH4]+
ADDUCT_DELTA_MASS[4] = 22.989218     # [M+Na]+
ADDUCT_DELTA_MASS[5] = 38.963158     # [M+K]+
ADDUCT_DELTA_MASS[6] = -17.003288    # [M-H2O+H]+
ADDUCT_DELTA_MASS[7] = -35.013853    # [M-2H2O+H]+
ADDUCT_DELTA_MASS[8] = 44.998203     # [M+CH2O2-H]-
ADDUCT_DELTA_MASS[9] = 34.969402     # [M+Cl]-
ADDUCT_DELTA_MASS[10] = -19.018390   # [M-H2O-H]-
ADDUCT_DELTA_MASS[11] = 22.989218    # [2M+Na]+ (fragment retains Na+)
ADDUCT_DELTA_MASS[12] = 1.007276     # [2M+H]+
ADDUCT_DELTA_MASS[13] = -1.007276    # [2M-H]-
ADDUCT_DELTA_MASS[14] = -0.000549    # [M]+
ADDUCT_DELTA_MASS[15] = 59.013853    # [M+C2H4O2-H]-
ADDUCT_DELTA_MASS[16] = 1.007276     # [M+2H]2+
ADDUCT_DELTA_MASS[17] = 20.974666    # [2M+Na-2H]-
ADDUCT_DELTA_MASS[18] = 44.998203    # [2M+CH2O2-H]-
ADDUCT_DELTA_MASS[19] = -18.011113   # [M-H2O]+
ADDUCT_DELTA_MASS[20] = -2.014552    # [M-2H]-
ADDUCT_DELTA_MASS[21] = 18.033826    # [2M+NH4]+
ADDUCT_DELTA_MASS[22] = 0.000549     # [M]-
ADDUCT_DELTA_MASS[23] = 59.013853    # [2M+C2H4O2-H]-
ADDUCT_DELTA_MASS[24] = 42.033826    # [M+ACN+H]+
ADDUCT_DELTA_MASS[25] = 1.007276     # [M+3H]3+
ADDUCT_DELTA_MASS[26] = 44.971160    # [M+2Na-H]+
ADDUCT_DELTA_MASS[27] = 38.963158    # [2M+K]+
ADDUCT_DELTA_MASS[28] = 19.980745    # [M+Ca]2+
ADDUCT_DELTA_MASS[29] = 33.033491    # [M+CH5O]+
ADDUCT_DELTA_MASS[30] = -16.019273   # [M-NH3+H]+
ADDUCT_DELTA_MASS[31] = -15.022927   # [M-CH3]-
ADDUCT_DELTA_MASS[32] = -1.007276    # [M-2H]2-
ADDUCT_DELTA_MASS[33] = 19.980745    # [2M+Ca]2+
ADDUCT_DELTA_MASS[34] = 36.948606    # [M+K-2H]-
ADDUCT_DELTA_MASS[35] = 78.918886    # [M+Br]-
ADDUCT_DELTA_MASS[36] = 112.985586   # [M+TFA]-
ADDUCT_DELTA_MASS[37] = 64.015768    # [M+ACN+Na]+
ADDUCT_DELTA_MASS[38] = 20.974666    # [M+Na-2H]-
ADDUCT_DELTA_MASS[39] = -78.949540   # [M+H-SO3]+
ADDUCT_DELTA_MASS[40] = -53.024417   # [M-H5O3]+
ADDUCT_DELTA_MASS[41] = -17.003288   # [2M-HO]+
ADDUCT_DELTA_MASS[42] = 22.989218    # [3M+Na]+
ADDUCT_DELTA_MASS[43] = -35.013853   # [2M-H3O2]+
ADDUCT_DELTA_MASS[44] = 38.954763    # [M+Ca-H]+
ADDUCT_DELTA_MASS[45] = -1.007276    # [3M-H]-
ADDUCT_DELTA_MASS[46] = 7.015455     # [M+Li]+


def inst_str_to_id(inst: object) -> int:
    s = str(inst or "").strip().lower()
    if "tims" in s:
        return 1
    if "orbitrap" in s or "orbi" in s:
        return 2
    if "qtof" in s or "tof" in s:
        return 3
    if "ft" in s or "icr" in s:
        return 4
    return 0


def _amp_dev(x: torch.Tensor) -> str:
    return x.device.type if x.device.type in ("cuda", "cpu") else "cpu"


# ==============================================================================
# Ultra-Fast Pure-Numba 1-Bond Acyclic + 2-Bond Ring-Cut Exact Fragment Bank
# ==============================================================================
@njit(cache=True)
def _extract_cuts_csr_batch_numba(
    node_offsets: np.ndarray,
    edge_offsets: np.ndarray,
    node_cat: np.ndarray,
    edge_src: np.ndarray,
    edge_dst: np.ndarray,
    edge_cat: np.ndarray,
    atom_mass_lut: np.ndarray,
    max_cuts: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract up to `max_cuts` exact 1-bond acyclic & 2-bond ring-cut fragments per molecule in CSR.

    Returns:
      cut_mass:  (N_mol, max_cuts) float32  (monoisotopic neutral mass of fragment, 0 if pad)
      cut_u:     (N_mol, max_cuts) int16    (local atom idx 1 on cut boundary)
      cut_v:     (N_mol, max_cuts) int16    (local atom idx 2 on cut boundary)
      cut_flags: (N_mol, max_cuts) uint8
        bit0: valid
        bit1: is_1bond
        bit2: is_2ring
        bit3: is_brics
        bit4: is_hetero_bond
        bit5: is_carbonyl_adj
        bit6: is_exocyclic
        bit7: has_aromatic_end
    """
    n_mol = len(node_offsets) - 1
    out_mass = np.zeros((n_mol, max_cuts), dtype=np.float32)
    out_u = np.zeros((n_mol, max_cuts), dtype=np.int16)
    out_v = np.zeros((n_mol, max_cuts), dtype=np.int16)
    out_fl = np.zeros((n_mol, max_cuts), dtype=np.uint8)

    # Scratch buffers sized up to 256 heavy atoms
    max_n = 256
    adj_off = np.zeros(max_n + 1, dtype=np.int32)
    adj_cur = np.zeros(max_n, dtype=np.int32)
    adj_nbr = np.zeros(1024, dtype=np.int32)
    adj_eid = np.zeros(1024, dtype=np.int32)
    queue = np.zeros(max_n, dtype=np.int32)
    vis = np.zeros(max_n, dtype=np.int32)
    atom_m = np.zeros(max_n, dtype=np.float64)

    # Undirected bond buffers
    bu = np.zeros(512, dtype=np.int32)
    bv = np.zeros(512, dtype=np.int32)
    bfl = np.zeros(512, dtype=np.uint8)
    brb = np.zeros(512, dtype=np.uint8)
    ring_bonds = np.zeros(64, dtype=np.int32)

    # Candidate cut pool per molecule before top-`max_cuts` selection
    cap_c = 192
    c_mass = np.zeros(cap_c, dtype=np.float32)
    c_u = np.zeros(cap_c, dtype=np.int16)
    c_v = np.zeros(cap_c, dtype=np.int16)
    c_fl = np.zeros(cap_c, dtype=np.uint8)
    c_prio = np.zeros(cap_c, dtype=np.int32)

    vis_stamp = 0

    for mi in range(n_mol):
        ns = int(node_offsets[mi])
        ne = int(node_offsets[mi + 1])
        es = int(edge_offsets[mi])
        ee = int(edge_offsets[mi + 1])
        n = ne - ns
        if n <= 2 or n >= max_n or ee <= es:
            continue

        # 1. Atom masses + total neutral mass
        m_tot = 0.0
        for i in range(n):
            zi = int(node_cat[ns + i, 0])
            if zi > 15:
                zi = 14
            hs = int(node_cat[ns + i, 4])
            am = atom_mass_lut[zi] + hs * 1.007825032
            atom_m[i] = am
            m_tot += am
        if m_tot < 30.0:
            continue

        # 2. Collect undirected bonds (u < v) & build compact local adjacency list
        for i in range(n + 1):
            adj_off[i] = 0
        n_ub = 0
        n_rb = 0
        for e in range(es, ee):
            u = int(edge_src[e])
            v = int(edge_dst[e])
            if u < v and u < n and v < n and n_ub < 512:
                ef = edge_cat[e, 3]
                rb = edge_cat[e, 2]
                bu[n_ub] = u
                bv[n_ub] = v
                bfl[n_ub] = ef
                brb[n_ub] = rb
                adj_off[u + 1] += 1
                adj_off[v + 1] += 1
                if (ef & 2) != 0 and n_rb < 64:
                    ring_bonds[n_rb] = n_ub
                    n_rb += 1
                n_ub += 1
        if n_ub == 0:
            continue

        for i in range(n):
            adj_off[i + 1] += adj_off[i]
            adj_cur[i] = adj_off[i]
        if adj_off[n] > 1024:
            continue
        for bi in range(n_ub):
            u = bu[bi]
            v = bv[bi]
            pu = adj_cur[u]
            adj_nbr[pu] = v
            adj_eid[pu] = bi
            adj_cur[u] = pu + 1
            pv = adj_cur[v]
            adj_nbr[pv] = u
            adj_eid[pv] = bi
            adj_cur[v] = pv + 1

        n_c = 0

        # 3. 1-Bond Acyclic Cuts (highest priority — direct single-bond MS/MS cleavages!)
        for bi in range(n_ub):
            ef = int(bfl[bi])
            if (ef & 2) != 0:
                continue  # ring bond -> handled in 2-bond ring cuts
            u = bu[bi]
            v = bv[bi]
            vis_stamp += 1
            q0 = 0
            q1 = 1
            queue[0] = u
            vis[u] = vis_stamp
            m_a = atom_m[u]
            cnt_a = 1
            while q0 < q1:
                cur = queue[q0]
                q0 += 1
                a0 = adj_off[cur]
                a1 = adj_off[cur + 1]
                for ai in range(a0, a1):
                    if adj_eid[ai] == bi:
                        continue
                    nb = adj_nbr[ai]
                    if vis[nb] != vis_stamp:
                        vis[nb] = vis_stamp
                        queue[q1] = nb
                        q1 += 1
                        m_a += atom_m[nb]
                        cnt_a += 1
            if cnt_a == n:
                continue  # somehow cyclic
            m_b = m_tot - m_a

            # Build cut physics flags
            is_brics = 1 if (ef & 4) != 0 else 0
            is_het = 1 if (ef & 16) != 0 else 0
            is_cadj = 1 if (ef & 64) != 0 else 0
            is_exo = 1 if (ef & 32) != 0 else 0
            is_arom = 1 if (((node_cat[ns + u, 6] & 1) != 0) or ((node_cat[ns + v, 6] & 1) != 0)) else 0
            fl = np.uint8(
                1 | (1 << 1) | (is_brics << 3) | (is_het << 4) | (is_cadj << 5) | (is_exo << 6) | (is_arom << 7)
            )
            prio = 1000 + is_brics * 120 + is_cadj * 80 + is_exo * 60 + is_het * 40

            if m_a >= 14.0 and m_b >= 14.0:
                if n_c < cap_c:
                    c_mass[n_c] = np.float32(m_a)
                    c_u[n_c] = np.int16(u)
                    c_v[n_c] = np.int16(v)
                    c_fl[n_c] = fl
                    c_prio[n_c] = prio + int(m_a * 0.1)
                    n_c += 1
                if n_c < cap_c:
                    c_mass[n_c] = np.float32(m_b)
                    c_u[n_c] = np.int16(v)
                    c_v[n_c] = np.int16(u)
                    c_fl[n_c] = fl
                    c_prio[n_c] = prio + int(m_b * 0.1)
                    n_c += 1

        # 4. 2-Bond Ring Cuts (Retro-Diels-Alder / heterocycle cleavages!)
        # Limit to up to 24 ring bonds prioritized by heteroatom/carbonyl/non-aromatic ring bonds
        rb_lim = n_rb if n_rb <= 24 else 24
        for ii in range(rb_lim):
            b1 = ring_bonds[ii]
            rb1 = int(brb[b1])
            ef1 = int(bfl[b1])
            u1 = bu[b1]
            v1 = bv[b1]
            for jj in range(ii + 1, rb_lim):
                if n_c >= cap_c - 1:
                    break
                b2 = ring_bonds[jj]
                rb2 = int(brb[b2])
                # Only pair bonds of compatible ring size (e.g. both in 5- or 6- or 7+-ring)
                if rb1 != rb2:
                    continue
                ef2 = int(bfl[b2])
                u2 = bu[b2]
                v2 = bv[b2]

                vis_stamp += 1
                q0 = 0
                q1 = 1
                queue[0] = u1
                vis[u1] = vis_stamp
                m_a = atom_m[u1]
                cnt_a = 1
                while q0 < q1:
                    cur = queue[q0]
                    q0 += 1
                    a0 = adj_off[cur]
                    a1 = adj_off[cur + 1]
                    for ai in range(a0, a1):
                        eid = adj_eid[ai]
                        if eid == b1 or eid == b2:
                            continue
                        nb = adj_nbr[ai]
                        if vis[nb] != vis_stamp:
                            vis[nb] = vis_stamp
                            queue[q1] = nb
                            q1 += 1
                            m_a += atom_m[nb]
                            cnt_a += 1
                if cnt_a == n or cnt_a < 2 or (n - cnt_a) < 2:
                    continue
                m_b = m_tot - m_a
                if m_a < 26.0 or m_b < 26.0:
                    continue

                is_brics = 1 if (((ef1 & 4) != 0) or ((ef2 & 4) != 0)) else 0
                is_het = 1 if (((ef1 & 16) != 0) or ((ef2 & 16) != 0)) else 0
                is_cadj = 1 if (((ef1 & 64) != 0) or ((ef2 & 64) != 0)) else 0
                is_arom = 1 if (((node_cat[ns + u1, 6] & 1) != 0) and ((node_cat[ns + u2, 6] & 1) != 0)) else 0
                fl = np.uint8(
                    1 | (1 << 2) | (is_brics << 3) | (is_het << 4) | (is_cadj << 5) | (is_arom << 7)
                )
                prio = 400 + is_het * 90 + is_cadj * 70 + is_brics * 50 - is_arom * 60

                # Store endpoints u1, u2 (for side A) and v1, v2 (for side B)
                # Ensure u_a is on side A
                ua = u1
                va = u2 if vis[u2] == vis_stamp else v2
                ub = v1
                vb = v2 if vis[v2] != vis_stamp else u2

                if n_c < cap_c:
                    c_mass[n_c] = np.float32(m_a)
                    c_u[n_c] = np.int16(ua)
                    c_v[n_c] = np.int16(va)
                    c_fl[n_c] = fl
                    c_prio[n_c] = prio
                    n_c += 1
                if n_c < cap_c:
                    c_mass[n_c] = np.float32(m_b)
                    c_u[n_c] = np.int16(ub)
                    c_v[n_c] = np.int16(vb)
                    c_fl[n_c] = fl
                    c_prio[n_c] = prio
                    n_c += 1

        if n_c == 0:
            continue

        # 5. Deduplicate by (mass to 0.002 Da, is_1bond) keeping highest priority, then pick top `max_cuts`!
        # Simple O(n_c^2) insertion selection since n_c <= 192 is super fast in Numba!
        n_kept = 0
        for _ in range(max_cuts):
            best_i = -1
            best_p = -1
            for i in range(n_c):
                if c_prio[i] > best_p:
                    best_p = c_prio[i]
                    best_i = i
            if best_i < 0:
                break
            bm = c_mass[best_i]
            b1b = c_fl[best_i] & 2
            c_prio[best_i] = -2  # consumed
            # Check duplicate against already kept
            dup = False
            for j in range(n_kept):
                if (out_fl[mi, j] & 2) == b1b and abs(out_mass[mi, j] - bm) < 0.0025:
                    dup = True
                    break
            if dup:
                continue
            out_mass[mi, n_kept] = bm
            out_u[mi, n_kept] = c_u[best_i]
            out_v[mi, n_kept] = c_v[best_i]
            out_fl[mi, n_kept] = c_fl[best_i]
            n_kept += 1
            if n_kept >= max_cuts:
                break

    return out_mass, out_u, out_v, out_fl


def extract_cuts_for_csr(csr: Mapping[str, np.ndarray], max_cuts: int = MAX_CUTS) -> dict[str, np.ndarray]:
    """Compute exact 1-bond & 2-bond ring-cut banks for every molecule in a CSR dict."""
    cm, cu, cv, cfl = _extract_cuts_csr_batch_numba(
        np.ascontiguousarray(csr["node_offsets"], dtype=np.int32),
        np.ascontiguousarray(csr["edge_offsets"], dtype=np.int32),
        np.ascontiguousarray(csr["node_cat"], dtype=np.uint8),
        np.ascontiguousarray(csr["edge_src"], dtype=np.uint16),
        np.ascontiguousarray(csr["edge_dst"], dtype=np.uint16),
        np.ascontiguousarray(csr["edge_cat"], dtype=np.uint8),
        ATOM_MONO_MASS,
        int(max_cuts),
    )
    return {"cut_mass": cm, "cut_u": cu, "cut_v": cv, "cut_flags": cfl}


def collate_csr_with_cuts(
    csr: Mapping[str, np.ndarray],
    cuts: Mapping[str, np.ndarray],
    uids: np.ndarray,
) -> dict[str, np.ndarray | int]:
    """Slice graph CSR + cut bank for arbitrary UIDs into a contiguous GPU-ready batch."""
    no = csr["node_offsets"]
    eo = csr["edge_offsets"]
    u_arr = np.asarray(uids, dtype=np.int64)
    n_g = len(u_arr)

    n_starts = no[u_arr]
    n_lens = no[u_arr + 1] - n_starts
    e_starts = eo[u_arr]
    e_lens = eo[u_arr + 1] - e_starts

    tot_n = int(n_lens.sum())
    tot_e = int(e_lens.sum())

    n_cum = np.zeros(n_g, dtype=np.int64)
    if n_g > 1:
        np.cumsum(n_lens[:-1], out=n_cum[1:])
    node_batch = np.repeat(np.arange(n_g, dtype=np.int64), n_lens)
    n_local = np.arange(tot_n, dtype=np.int64) - np.repeat(n_cum, n_lens)
    n_src_idx = np.repeat(n_starts, n_lens) + n_local

    node_cat = csr["node_cat"][n_src_idx]
    node_cont = csr["node_cont"][n_src_idx]

    if tot_e > 0:
        e_cum = np.zeros(n_g, dtype=np.int64)
        if n_g > 1:
            np.cumsum(e_lens[:-1], out=e_cum[1:])
        e_local = np.arange(tot_e, dtype=np.int64) - np.repeat(e_cum, e_lens)
        e_src_idx = np.repeat(e_starts, e_lens) + e_local
        node_base_per_edge = np.repeat(n_cum, e_lens)
        edge_src = csr["edge_src"][e_src_idx].astype(np.int64) + node_base_per_edge
        edge_dst = csr["edge_dst"][e_src_idx].astype(np.int64) + node_base_per_edge
        edge_cat = csr["edge_cat"][e_src_idx]
    else:
        edge_src = np.zeros(0, dtype=np.int64)
        edge_dst = np.zeros(0, dtype=np.int64)
        edge_cat = np.zeros((0, 4), dtype=np.uint8)

    # Globalize cut_u / cut_v atom indices into the collated batch!
    cm = np.asarray(cuts["cut_mass"][u_arr], dtype=np.float32)
    cfl = np.asarray(cuts["cut_flags"][u_arr], dtype=np.uint8)
    cu_loc = np.asarray(cuts["cut_u"][u_arr], dtype=np.int64)
    cv_loc = np.asarray(cuts["cut_v"][u_arr], dtype=np.int64)
    valid_c = (cfl & 1) != 0
    # Clamp safely to valid atom range [0, n_lens[g]-1] then add n_cum[g]
    max_loc = np.maximum(n_lens - 1, 0)[:, None]
    cu_glob = np.where(valid_c, np.minimum(np.maximum(cu_loc, 0), max_loc) + n_cum[:, None], 0)
    cv_glob = np.where(valid_c, np.minimum(np.maximum(cv_loc, 0), max_loc) + n_cum[:, None], 0)

    return {
        "node_cat": node_cat,
        "node_cont": node_cont,
        "edge_src": edge_src,
        "edge_dst": edge_dst,
        "edge_cat": edge_cat,
        "node_batch": node_batch,
        "cut_mass": cm,
        "cut_u": cu_glob,
        "cut_v": cv_glob,
        "cut_flags": cfl,
        "n_graphs": n_g,
    }


# ==============================================================================
# 1. Graph Encoder V2 (GINE+ with Cut-Boundary Contextual Embeddings!)
# ==============================================================================
class FragGraphEncoderV2(nn.Module):
    """6-layer Edge-Gated GINE+ producing 16 substructure slots, g_mol, AND 48 cut-fragment embeddings."""

    def __init__(
        self,
        d: int = 256,
        n_layers: int = 6,
        n_slots: int = 16,
        d_slot: int = 128,
        d_cut: int = 64,
        dropout: float = 0.12,
    ) -> None:
        super().__init__()
        self.d = d
        self.n_slots = n_slots
        self.d_slot = d_slot
        self.d_cut = d_cut

        self.emb_z = nn.Embedding(N_ATOM_Z, 48)
        self.emb_deg = nn.Embedding(8, 16)
        self.emb_fc = nn.Embedding(6, 12)
        self.emb_hyb = nn.Embedding(6, 16)
        self.emb_hs = nn.Embedding(5, 12)
        self.emb_ch = nn.Embedding(4, 8)
        self.emb_hb = nn.Embedding(4, 12)
        self.emb_rc = nn.Embedding(5, 12)
        self.node_in = nn.Linear(48 + 16 + 12 + 16 + 12 + 8 + 12 + 12 + 12, d)
        self.node_in_ln = SafeLayerNorm(d)

        self.emb_bt = nn.Embedding(5, 32)
        self.emb_st = nn.Embedding(6, 16)
        self.emb_rb = nn.Embedding(6, 16)
        self.edge_in = nn.Linear(32 + 16 + 16 + 7, d)
        self.edge_in_ln = SafeLayerNorm(d)

        self.layers = nn.ModuleList([EdgeGatedGINELayer(d, dropout=dropout) for _ in range(n_layers)])
        self.vn_mlps = nn.ModuleList([
            nn.Sequential(SafeLayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, d))
            for _ in range(n_layers // 2)
        ])

        self.brics_edge_proj = nn.Linear(d, d)
        self.atom_final_ln = SafeLayerNorm(d)

        # 16 learned substructure slots
        self.slot_k = nn.Linear(d, d_slot, bias=False)
        self.slot_v = nn.Linear(d, d_slot, bias=False)
        self.slot_q = nn.Parameter(torch.randn(n_slots, d_slot) * (1.0 / math.sqrt(d_slot)))
        self.slot_out = nn.Sequential(
            SafeLayerNorm(d_slot), nn.Linear(d_slot, d), nn.GELU(), nn.Linear(d, d), SafeLayerNorm(d)
        )

        # Global graph readout
        self.global_out = nn.Sequential(
            nn.Linear(d * 3, d), SafeLayerNorm(d), nn.GELU(), nn.Linear(d, d), SafeLayerNorm(d)
        )

        # Cut-fragment contextual embedding: [h[u], h[v], h[u]-h[v], g_mol, cut_flags(8), mass_fourier(16)] -> d_cut
        self.cut_atom_proj = nn.Linear(d, d_cut)
        self.cut_glob_proj = nn.Linear(d, d_cut)
        self.cut_mass_fourier = MultiScaleMassFourier(n_freqs=8, min_period=1.0, max_period=500.0)  # 16-d
        self.cut_mlp = nn.Sequential(
            nn.Linear(d_cut * 4 + 8 + 16, d_cut * 2),
            SafeLayerNorm(d_cut * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_cut * 2, d_cut),
            SafeLayerNorm(d_cut),
        )

        self.register_buffer("bit_shifts_8", torch.arange(8, dtype=torch.uint8), persistent=False)
        self.register_buffer("bit_shifts_7", torch.arange(7, dtype=torch.uint8), persistent=False)

    def slot_orthogonality_loss(self) -> torch.Tensor:
        with torch.amp.autocast(device_type=_amp_dev(self.slot_q), enabled=False):
            q = F.normalize(self.slot_q.float(), p=2, dim=-1)
            gram = q @ q.T
            eye = torch.eye(self.n_slots, device=q.device, dtype=torch.float32)
            return ((gram - eye) ** 2).mean()

    def forward(
        self,
        node_cat: torch.Tensor,
        node_cont: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        edge_cat: torch.Tensor,
        node_batch: torch.Tensor,
        cut_mass: torch.Tensor,   # [n_graphs, 48] float32
        cut_u: torch.Tensor,      # [n_graphs, 48] long
        cut_v: torch.Tensor,      # [n_graphs, 48] long
        cut_flags: torch.Tensor,  # [n_graphs, 48] uint8
        n_graphs: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns: H_slots [G, 16, d], g_mol [G, d], cut_emb [G, 48, d_cut], cut_mass [G, 48], cut_flags [G, 48]."""
        dev = node_cat.device
        n_nodes = node_cat.shape[0]
        nc = node_cat.long()
        a_flags = ((node_cat[:, 6].unsqueeze(-1) >> self.bit_shifts_8) & 1).float()
        n_in = torch.cat([
            self.emb_z(nc[:, 0].clamp(0, N_ATOM_Z - 1)),
            self.emb_deg(nc[:, 1].clamp(0, 7)),
            self.emb_fc(nc[:, 2].clamp(0, 5)),
            self.emb_hyb(nc[:, 3].clamp(0, 5)),
            self.emb_hs(nc[:, 4].clamp(0, 4)),
            self.emb_ch(nc[:, 5].clamp(0, 3)),
            self.emb_hb(nc[:, 7].clamp(0, 3)),
            self.emb_rc(nc[:, 8].clamp(0, 4)),
            a_flags,
            node_cont.float().nan_to_num(0.0).clamp(-3.0, 3.0),
        ], dim=-1)
        h = self.node_in_ln(F.gelu(self.node_in(n_in)))

        if edge_src.numel() > 0:
            ec = edge_cat.long()
            e_flags = ((edge_cat[:, 3].unsqueeze(-1) >> self.bit_shifts_7) & 1).float()
            e_in = torch.cat([
                self.emb_bt(ec[:, 0].clamp(0, 4)),
                self.emb_st(ec[:, 1].clamp(0, 5)),
                self.emb_rb(ec[:, 2].clamp(0, 5)),
                e_flags,
            ], dim=-1)
            e = self.edge_in_ln(F.gelu(self.edge_in(e_in)))
            is_cleavable = ((edge_cat[:, 3] & ((1 << 2) | (1 << 3) | (1 << 5))) != 0).float()
        else:
            e = torch.zeros((0, self.d), dtype=h.dtype, device=dev)
            is_cleavable = torch.zeros(0, dtype=torch.float32, device=dev)

        with torch.amp.autocast(device_type=_amp_dev(h), enabled=False):
            g_cnt = torch.zeros(n_graphs, dtype=torch.float32, device=dev)
            g_cnt.index_add_(0, node_batch, torch.ones(n_nodes, dtype=torch.float32, device=dev))
            g_cnt = g_cnt.clamp(min=1.0).unsqueeze(-1)

        vn = torch.zeros((n_graphs, self.d), dtype=h.dtype, device=dev)
        for li, layer in enumerate(self.layers):
            h, e = layer(h, e, edge_src, edge_dst)
            if (li % 2 == 1) and (li // 2 < len(self.vn_mlps)):
                with torch.amp.autocast(device_type=_amp_dev(h), enabled=False):
                    g_sum = torch.zeros((n_graphs, self.d), dtype=torch.float32, device=dev)
                    g_sum.index_add_(0, node_batch, h.float())
                    g_mean = (g_sum / g_cnt).to(h.dtype)
                vn = vn + self.vn_mlps[li // 2](vn + g_mean)
                h = h + vn[node_batch]

        if edge_src.numel() > 0:
            e_clv = self.brics_edge_proj(e) * (0.25 + 0.75 * is_cleavable.to(e.dtype).unsqueeze(-1))
            with torch.amp.autocast(device_type=_amp_dev(h), enabled=False):
                clv_agg = torch.zeros((n_nodes, self.d), dtype=torch.float32, device=dev)
                clv_agg.index_add_(0, edge_dst, e_clv.float())
            h = self.atom_final_ln(h + 0.25 * clv_agg.to(h.dtype))
        else:
            h = self.atom_final_ln(h)

        # 16 substructure slots (FP32 segmented softmax)
        k_tok = self.slot_k(h)
        v_tok = self.slot_v(h)
        with torch.amp.autocast(device_type=_amp_dev(h), enabled=False):
            logits = (k_tok.float() @ self.slot_q.float().T) * (1.0 / math.sqrt(self.d_slot))
            nb_exp = node_batch.unsqueeze(-1).expand(-1, self.n_slots)
            max_g = torch.full((n_graphs, self.n_slots), -1e9, dtype=torch.float32, device=dev)
            max_g.scatter_reduce_(0, nb_exp, logits, reduce="amax", include_self=True)
            w = torch.exp((logits - max_g[node_batch]).clamp(-30.0, 0.0))
            denom = torch.zeros((n_graphs, self.n_slots), dtype=torch.float32, device=dev)
            denom.index_add_(0, node_batch, w)
            alpha = w / denom[node_batch].clamp(min=1e-8)

            v_f = v_tok.float()
            slot_chunks = []
            for s0 in range(0, self.n_slots, 4):
                s1 = min(self.n_slots, s0 + 4)
                wv = alpha[:, s0:s1].unsqueeze(-1) * v_f.unsqueeze(1)
                acc = torch.zeros((n_graphs, s1 - s0, self.d_slot), dtype=torch.float32, device=dev)
                acc.index_add_(0, node_batch, wv)
                slot_chunks.append(acc)
            h_slots_raw = torch.cat(slot_chunks, dim=1)

            hf = h.float()
            g_sum = torch.zeros((n_graphs, self.d), dtype=torch.float32, device=dev)
            g_sum.index_add_(0, node_batch, hf)
            g_mean = g_sum / g_cnt

            g_max = torch.full((n_graphs, self.d), -1e9, dtype=torch.float32, device=dev)
            g_max.scatter_reduce_(0, node_batch.unsqueeze(-1).expand(-1, self.d), hf, reduce="amax", include_self=True)
            g_max = torch.where(g_max < -1e8, torch.zeros_like(g_max), g_max)

            cw = (1.0 + 2.0 * node_cont[:, 1].float().clamp(min=0.0)).unsqueeze(-1)
            cw_sum = torch.zeros((n_graphs, 1), dtype=torch.float32, device=dev)
            cw_sum.index_add_(0, node_batch, cw)
            gc_sum = torch.zeros((n_graphs, self.d), dtype=torch.float32, device=dev)
            gc_sum.index_add_(0, node_batch, hf * cw)
            g_clv = gc_sum / cw_sum.clamp(min=1e-6)

        h_slots = self.slot_out(h_slots_raw.to(h.dtype))
        g_mol = self.global_out(torch.cat([g_mean, g_max, g_clv], dim=-1).to(h.dtype))

        # Contextualized Cut-Fragment Embeddings [G, 48, d_cut]
        ha_c = self.cut_atom_proj(h)  # [N_nodes, d_cut]
        cu_safe = cut_u.long().clamp(0, max(0, n_nodes - 1))
        cv_safe = cut_v.long().clamp(0, max(0, n_nodes - 1))
        hu = ha_c[cu_safe]  # [G, 48, d_cut]
        hv = ha_c[cv_safe]  # [G, 48, d_cut]
        gm_c = self.cut_glob_proj(g_mol).unsqueeze(1).expand(-1, cut_mass.shape[1], -1)
        c_bits = ((cut_flags.unsqueeze(-1) >> self.bit_shifts_8) & 1).to(h.dtype)  # [G, 48, 8]
        c_mf = self.cut_mass_fourier(cut_mass).to(h.dtype)  # [G, 48, 16]
        cut_valid = ((cut_flags & 1) != 0).to(h.dtype).unsqueeze(-1)
        cut_emb = self.cut_mlp(torch.cat([hu, hv, hu - hv, gm_c, c_bits, c_mf], dim=-1)) * cut_valid

        return h_slots, g_mol, cut_emb, cut_mass, cut_flags


# ==============================================================================
# 2. All-Polarity & Instrument-Aware MS/MS Peak Transformer V2
# ==============================================================================
class AllPolarityInstMetaEncoder(nn.Module):
    """Encodes adduct, polarity, instrument (timsTOF/Orbitrap/QTOF/QFT), and CE (ZERO prec_mz shortcut!)."""

    def __init__(self, n_adducts: int = N_ADDUCTS, n_insts: int = N_INSTS, d_out: int = 96) -> None:
        super().__init__()
        self.adduct_emb = nn.Embedding(n_adducts, 32)
        self.pol_emb = nn.Embedding(3, 16)
        self.inst_emb = nn.Embedding(n_insts, 16)
        self.ce_merged_emb = nn.Embedding(2, 8)
        self.ce_missing = nn.Parameter(torch.zeros(24))
        nn.init.normal_(self.ce_missing, std=0.02)
        pos = torch.arange(0, 24, 2, dtype=torch.float32)
        self.register_buffer("ce_freqs", 10_000.0 ** (pos / 24.0), persistent=False)
        self.proj = nn.Linear(32 + 16 + 16 + 8 + 24, d_out)
        self.ln = SafeLayerNorm(d_out)
        self.d_out = d_out

    def forward(
        self,
        adduct_id: torch.Tensor,
        polarity: torch.Tensor,
        inst_id: torch.Tensor,
        ce_ev: torch.Tensor,
        ce_is_merged: torch.Tensor,
    ) -> torch.Tensor:
        ad = adduct_id.long().clamp(0, self.adduct_emb.num_embeddings - 1)
        pol = polarity.long().clamp(0, 2)
        ins = inst_id.long().clamp(0, self.inst_emb.num_embeddings - 1)
        cem = ce_is_merged.long().clamp(0, 1)
        e_ad = self.adduct_emb(ad)
        e_pol = self.pol_emb(pol)
        e_ins = self.inst_emb(ins)
        e_cem = self.ce_merged_emb(cem)
        with torch.amp.autocast(device_type=_amp_dev(ce_ev), enabled=False):
            cef = ce_ev.float()
            miss = (~torch.isfinite(cef)) | (cef < 0.0)
            ang = cef.nan_to_num(0.0).clamp(0.0, 300.0).unsqueeze(-1) / 100.0 / self.ce_freqs.float()
            ce_sin = torch.stack((ang.sin(), ang.cos()), dim=-1).flatten(-2)
            e_ce = torch.where(miss.unsqueeze(-1), self.ce_missing.float(), ce_sin)
        h = torch.cat([e_ad, e_pol, e_ins, e_cem, e_ce.to(e_ad.dtype)], dim=-1)
        return self.ln(F.gelu(self.proj(h)))


class PeakTransformerEncoderV2(nn.Module):
    """4-layer MS/MS Peak Transformer returning BOTH Top-32 Peak Tokens AND 8 Spectrum Slots."""

    def __init__(
        self,
        d: int = 256,
        d_cut: int = 64,
        n_layers: int = 4,
        n_heads: int = 8,
        n_slots: int = 8,
        dropout: float = 0.12,
    ) -> None:
        super().__init__()
        self.d = d
        self.n_heads = n_heads
        self.n_slots = n_slots

        self.mz_fourier = MultiScaleMassFourier(n_freqs=32, min_period=0.05, max_period=1000.0)   # 64-d
        self.nl_fourier = MultiScaleMassFourier(n_freqs=32, min_period=0.05, max_period=600.0)    # 64-d
        self.diff_fourier = MultiScaleMassFourier(n_freqs=12, min_period=0.05, max_period=300.0)  # 24-d
        self.rank_emb = nn.Embedding(MAX_PEAKS + 1, 32)
        self.meta_enc = AllPolarityInstMetaEncoder(n_adducts=N_ADDUCTS, n_insts=N_INSTS, d_out=96)

        self.peak_in = nn.Linear(64 + 64 + 32 + 6 + 96, d)
        self.peak_in_ln = SafeLayerNorm(d)

        self.pair_mlp = nn.Sequential(nn.Linear(24 + 2, 48), nn.GELU(), nn.Linear(48, n_heads))

        self.cls_base = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.cls_meta = nn.Linear(96, d)

        self.layers = nn.ModuleList([PeakTransformerLayer(d, n_heads=n_heads, dropout=dropout) for _ in range(n_layers)])
        self.final_ln = SafeLayerNorm(d)

        # Project top-32 peak tokens into shared cut-resonance space [32, d_cut]
        self.peak_to_cut = nn.Sequential(nn.Linear(d, d_cut), SafeLayerNorm(d_cut))

        # 8 learned global spectrum slots
        self.slot_q = nn.Parameter(torch.randn(n_slots, d) * (1.0 / math.sqrt(d)))
        self.slot_k = nn.Linear(d, d, bias=False)
        self.slot_v = nn.Linear(d, d, bias=False)
        self.slot_out = nn.Sequential(SafeLayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, d), SafeLayerNorm(d))

        self.global_out = nn.Sequential(
            nn.Linear(d * 2 + 96, d), SafeLayerNorm(d), nn.GELU(), nn.Linear(d, d), SafeLayerNorm(d)
        )

    def slot_orthogonality_loss(self) -> torch.Tensor:
        with torch.amp.autocast(device_type=_amp_dev(self.slot_q), enabled=False):
            q = F.normalize(self.slot_q.float(), p=2, dim=-1)
            gram = q @ q.T
            eye = torch.eye(self.n_slots, device=q.device, dtype=torch.float32)
            return ((gram - eye) ** 2).mean()

    def forward(
        self,
        peak_mz: torch.Tensor,
        peak_int: torch.Tensor,
        prec_mz: torch.Tensor,
        adduct_id: torch.Tensor,
        polarity: torch.Tensor,
        inst_id: torch.Tensor,
        ce_ev: torch.Tensor,
        ce_is_merged: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns: S_slots [N_s, 8, d], s_spec [N_s, d], meta_emb [N_s, 96], P_toks32 [N_s, 32, d_cut]."""
        bs, seq_p = peak_mz.shape
        dev = peak_mz.device

        meta_emb = self.meta_enc(adduct_id, polarity, inst_id, ce_ev, ce_is_merged)

        with torch.amp.autocast(device_type=_amp_dev(peak_mz), enabled=False):
            mz = peak_mz.float().clamp(min=0.0, max=3000.0)
            it = peak_int.float().clamp(min=0.0, max=1.0)
            pm = prec_mz.float().clamp(min=50.0, max=3000.0).unsqueeze(-1)
            valid = (mz > 0.0) & (it > 0.0)

            nl = (pm - mz).clamp(min=0.0, max=2000.0)
            rel_mz = (mz / pm).clamp(min=0.0, max=1.5)
            log_it = torch.log1p(it * 100.0) / math.log(101.0)
            sqrt_it = torch.sqrt(it.clamp(min=0.0))
            is_prec = ((pm - mz).abs() < 2.0).float() * valid.float()
            has_nl = ((pm - mz) > 2.0).float() * valid.float()
            mz_md = mz - torch.floor(mz)

            f_mz = self.mz_fourier(mz)
            f_nl = self.nl_fourier(nl)
            scalars = torch.stack([log_it, sqrt_it, rel_mz, is_prec, has_nl, mz_md], dim=-1)

            dmz = (mz.unsqueeze(2) - mz.unsqueeze(1)).abs().clamp(max=1000.0)
            f_dmz = self.diff_fourier(dmz)
            dmz_log = torch.log1p(dmz) / 7.0
            dmz_md = dmz - torch.floor(dmz)
            pair_in = torch.cat([f_dmz, dmz_log.unsqueeze(-1), dmz_md.unsqueeze(-1)], dim=-1)

        ranks = torch.arange(seq_p, device=dev).unsqueeze(0).expand(bs, seq_p)
        e_rank = self.rank_emb(ranks)
        m_exp = meta_emb.unsqueeze(1).expand(bs, seq_p, -1)

        p_in = torch.cat([f_mz.to(e_rank.dtype), f_nl.to(e_rank.dtype), e_rank, scalars.to(e_rank.dtype), m_exp], dim=-1)
        p_tok = self.peak_in_ln(F.gelu(self.peak_in(p_in))) * valid.to(e_rank.dtype).unsqueeze(-1)

        cls_tok = self.cls_base.expand(bs, 1, self.d) + self.cls_meta(meta_emb).unsqueeze(1)
        x = torch.cat([cls_tok, p_tok], dim=1)
        pad_mask = torch.cat([torch.zeros((bs, 1), dtype=torch.bool, device=dev), ~valid], dim=1)

        pb_peaks = self.pair_mlp(pair_in.to(p_tok.dtype)).permute(0, 3, 1, 2)
        pair_bias = torch.zeros((bs, self.n_heads, seq_p + 1, seq_p + 1), dtype=pb_peaks.dtype, device=dev)
        pair_bias[:, :, 1:, 1:] = pb_peaks

        for layer in self.layers:
            x = layer(x, pad_mask, pair_bias=pair_bias)
        x = self.final_ln(x)

        cls_out = x[:, 0]
        pk_out = x[:, 1:]
        p_toks32 = self.peak_to_cut(pk_out[:, :RES_PEAKS]) * valid[:, :RES_PEAKS].to(x.dtype).unsqueeze(-1)

        k_s = self.slot_k(x)
        v_s = self.slot_v(x)
        with torch.amp.autocast(device_type=_amp_dev(x), enabled=False):
            q_s = self.slot_q.float().unsqueeze(0).expand(bs, -1, -1)
            att = torch.matmul(q_s, k_s.float().transpose(-2, -1)) * (1.0 / math.sqrt(self.d))
            att = att.masked_fill(pad_mask[:, None, :], -1e9)
            pr = F.softmax(att, dim=-1)
            slots = torch.matmul(pr, v_s.float())

            iw = (it * valid.float()).unsqueeze(-1)
            pk_pool = (pk_out.float() * iw).sum(dim=1) / iw.sum(dim=1).clamp(min=1e-6)

        s_slots = self.slot_out(slots.to(x.dtype))
        s_spec = self.global_out(torch.cat([cls_out, pk_pool.to(x.dtype), meta_emb], dim=-1))
        return s_slots, s_spec, meta_emb, p_toks32


# ==============================================================================
# 3. Exact-Mass Peak <-> Cut-Fragment Resonance + Bidirectional Slot Cross-Head
# ==============================================================================
class ExactMassResonanceCrossHead(nn.Module):
    """Combines Exact-Mass Peak<->Cut-Fragment Physics Resonance with Bidirectional Slot Cross-Attention."""

    def __init__(self, d: int = 256, d_attn: int = 128, d_cut: int = 64, dropout: float = 0.14) -> None:
        super().__init__()
        self.d = d
        self.d_attn = d_attn
        self.d_cut = d_cut
        self.register_buffer("adduct_delta_lut", torch.from_numpy(ADDUCT_DELTA_MASS), persistent=False)

        # Bidirectional Slot Cross-Attention (captures multi-step rearrangements & global chemistry)
        self.q_s2m = nn.Linear(d, d_attn, bias=False)
        self.k_s2m = nn.Linear(d, d_attn, bias=False)
        self.v_s2m = nn.Linear(d, d_attn, bias=False)
        self.s2m_mlp = nn.Sequential(nn.Linear(d_attn * 3, d), SafeLayerNorm(d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, d))

        self.q_m2s = nn.Linear(d, d_attn, bias=False)
        self.k_m2s = nn.Linear(d, d_attn, bias=False)
        self.v_m2s = nn.Linear(d, d_attn, bias=False)
        self.m2s_mlp = nn.Sequential(nn.Linear(d_attn * 3, d), SafeLayerNorm(d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, d))

        self.glob_s = nn.Linear(d, d_attn)
        self.glob_m = nn.Linear(d, d_attn)

        # Exact-Mass Peak <-> Cut Resonance fusion:
        #   matched_cut_prod_mean(64) + matched_cut_prod_max(64) + matched_cut_diff_mean(64) + res_stats(12) + peak_diff(12) -> d
        self.res_mlp = nn.Sequential(
            nn.Linear(d_cut * 3 + 12 + 12, d),
            SafeLayerNorm(d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d, d),
        )

        # Final per-(spec, cand) match vector fusion: s2m(d) + m2s(d) + res(d) + g_prod(da) + sim_stats(10) -> d
        self.fuse = nn.Sequential(
            nn.Linear(d * 3 + d_attn + 10, d),
            SafeLayerNorm(d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d, d),
            SafeLayerNorm(d),
        )
        self.stage1_head = nn.Linear(d, 1)
        self.log_temp = nn.Parameter(torch.tensor(math.log(12.0), dtype=torch.float32))

    def forward(
        self,
        s_slots: torch.Tensor,    # [B, M, 8, d]
        s_spec: torch.Tensor,     # [B, M, d]
        p_toks32: torch.Tensor,   # [B, M, 32, d_cut]
        peak_mz32: torch.Tensor,  # [B, M, 32] float32
        peak_it32: torch.Tensor,  # [B, M, 32] float32
        prec_mz: torch.Tensor,    # [B, M] float32
        adduct_id: torch.Tensor,  # [B, M] long
        spec_pol: torch.Tensor,   # [B, M] long (0=neg, 1=pos)
        h_slots: torch.Tensor,    # [B, K, 16, d]
        g_mol: torch.Tensor,      # [B, K, d]
        cut_emb: torch.Tensor,    # [B, K, 48, d_cut]
        cut_mass: torch.Tensor,   # [B, K, 48] float32
        cut_flags: torch.Tensor,  # [B, K, 48] uint8
        cand_mask: torch.Tensor,  # [B, K] bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns: u_pair [B, M, K, d], s1_spec [B, M, K], res_diff_feat [B, M, K, 12]."""
        scale = 1.0 / math.sqrt(self.d_attn)

        qs = self.q_s2m(s_slots)
        km = self.k_s2m(h_slots)
        vm = self.v_s2m(h_slots)

        qm = self.q_m2s(h_slots)
        ks = self.k_m2s(s_slots)
        vs = self.v_m2s(s_slots)

        gs = self.glob_s(s_spec)
        gm = self.glob_m(g_mol)

        with torch.amp.autocast(device_type=_amp_dev(s_slots), enabled=False):
            qs_f, km_f, vm_f = qs.float(), km.float(), vm.float()
            qm_f, ks_f, vs_f = qm.float(), ks.float(), vs.float()
            gs_f, gm_f = gs.float(), gm.float()

            # --- Part A: Bidirectional Slot Cross-Attention ---
            att_s2m = torch.einsum("bmsd,bkfd->bmksf", qs_f, km_f) * scale
            p_s2m = F.softmax(att_s2m, dim=-1)
            matched_m = torch.einsum("bmksf,bkfd->bmksd", p_s2m, vm_f)
            qs_exp = qs_f[:, :, None, :, :]
            s2m_prod = qs_exp * matched_m
            s2m_feat = torch.cat([s2m_prod.mean(dim=3), s2m_prod.amax(dim=3), (qs_exp - matched_m).abs().mean(dim=3)], dim=-1)

            att_m2s = torch.einsum("bkfd,bmsd->bmkfs", qm_f, ks_f) * scale
            p_m2s = F.softmax(att_m2s, dim=-1)
            matched_s = torch.einsum("bmkfs,bmsd->bmkfd", p_m2s, vs_f)
            qm_exp = qm_f[:, None, :, :, :]
            m2s_prod = qm_exp * matched_s
            m2s_feat = torch.cat([m2s_prod.mean(dim=3), m2s_prod.amax(dim=3), (qm_exp - matched_s).abs().mean(dim=3)], dim=-1)

            sn = F.normalize(qs_f, p=2, dim=-1)
            mn = F.normalize(km_f, p=2, dim=-1)
            cmat = torch.einsum("bmsd,bkfd->bmksf", sn, mn)
            s_best = cmat.amax(dim=-1)
            m_best = cmat.amax(dim=-2)
            g_cos = (F.normalize(gs_f, p=2, dim=-1)[:, :, None, :] * F.normalize(gm_f, p=2, dim=-1)[:, None, :, :]).sum(dim=-1)
            sim_stats = torch.stack([
                s_best.mean(dim=-1), s_best.amax(dim=-1), s_best.amin(dim=-1), s_best.std(dim=-1, unbiased=False),
                m_best.mean(dim=-1), m_best.amax(dim=-1), m_best.amin(dim=-1), m_best.std(dim=-1, unbiased=False),
                cmat.mean(dim=(-2, -1)), g_cos,
            ], dim=-1)
            g_prod = gs_f[:, :, None, :] * gm_f[:, None, :, :]

            # --- Part B: Differentiable 13-Channel Adduct-Aware Exact-Mass Peak <-> Cut Resonance ---
            pmz = peak_mz32.float()                     # [B, M, 32]
            pit = peak_it32.float().clamp(0.0, 1.0)     # [B, M, 32]
            p_valid = (pmz > 0.0) & (pit > 0.0)         # [B, M, 32]
            prec = prec_mz.float().clamp(min=50.0)      # [B, M]
            # Exclude precursor peak itself from fragment cut matching so every isomer isn't identically matched on prec!
            is_frag_pk = p_valid & ((prec.unsqueeze(-1) - pmz).abs() > 2.0)

            cm = cut_mass.float()                       # [B, K, 48]
            c_valid = ((cut_flags & 1) != 0)            # [B, K, 48]
            c_1b = ((cut_flags & 2) != 0).float()       # [B, K, 48]
            c_2r = ((cut_flags & 4) != 0).float()       # [B, K, 48]
            c_br = ((cut_flags & 8) != 0).float()       # [B, K, 48]

            ad_delta = self.adduct_delta_lut[adduct_id.long().clamp(0, N_ADDUCTS - 1)].float()  # [B, M]
            pol_h = torch.where(spec_pol == 0, -1.007276, 1.007276).float()                     # [B, M]
            tol = torch.clamp(pmz * 25e-6, min=0.018)[:, :, None, :, None]                      # [B, M, 1, 32, 1]
            inv_2tol2 = 0.5 / (tol * tol)

            # Broadcast shapes: obs [B, M, 1, 32, 1], cut [B, 1, K, 1, 48]
            obs_e = pmz[:, :, None, :, None]
            nl_e = (prec.unsqueeze(-1) - pmz).clamp(min=0.0)[:, :, None, :, None]
            cm_e = cm[:, None, :, None, :]
            pair_valid = (is_frag_pk[:, :, None, :, None] & c_valid[:, None, :, None, :]).float()

            # Channel 1: Protonated / Deprotonated fragment ion (+/-2 H transfer)
            dm_h = obs_e - (cm_e + pol_h[:, :, None, None, None])
            h_sh = torch.round(dm_h / H_MONO_MASS).clamp(-2.0, 2.0)
            err_h = dm_h - h_sh * H_MONO_MASS
            res_h = torch.exp(-(err_h * err_h) * inv_2tol2) * pair_valid

            # Channel 2: Adduct-retaining fragment ion (crucial for [M+Na]+, [M+K]+, [M+Cl]-, [M+CHO2]-!)
            dm_ad = obs_e - (cm_e + ad_delta[:, :, None, None, None])
            ad_sh = torch.round(dm_ad / H_MONO_MASS).clamp(-1.0, 1.0)
            err_ad = dm_ad - ad_sh * H_MONO_MASS
            res_ad = torch.exp(-(err_ad * err_ad) * inv_2tol2) * pair_valid

            # Channel 3: Neutral-loss cut match (adduct-INDEPENDENT!)
            dm_nl = nl_e - cm_e
            nl_sh = torch.round(dm_nl / H_MONO_MASS).clamp(-2.0, 2.0)
            err_nl = dm_nl - nl_sh * H_MONO_MASS
            res_nl = torch.exp(-(err_nl * err_nl) * inv_2tol2) * pair_valid

            res_best = torch.maximum(torch.maximum(res_h, res_ad), res_nl)  # [B, M, K, 32, 48]

            # Per-peak resonance intensity & structural cut coverage [B, M, K, 32]
            pk_best = res_best.amax(dim=-1)
            pk_h = res_h.amax(dim=-1)
            pk_ad = res_ad.amax(dim=-1)
            pk_nl = res_nl.amax(dim=-1)
            pk_1b = (res_best * c_1b[:, None, :, None, :]).amax(dim=-1)
            pk_2r = (res_best * c_2r[:, None, :, None, :]).amax(dim=-1)
            pk_br = (res_best * c_br[:, None, :, None, :]).amax(dim=-1)
            pk_hits = torch.log1p((res_best > 0.35).float().sum(dim=-1)) / 3.0

            # Intensity weights over fragment peaks [B, M, 1, 32]
            iw = (torch.sqrt(pit) * is_frag_pk.float())[:, :, None, :]
            iw_sum = iw.sum(dim=-1).clamp(min=1e-5)           # [B, M, 1]
            iw_norm = iw / iw_sum.unsqueeze(-1)               # [B, M, 1, 32]
            n_fpk = is_frag_pk.float().sum(dim=-1, keepdim=True).clamp(min=1.0)  # [B, M, 1]

            # Top-5 & Top-10 peak weights
            iw5 = iw[:, :, :, :5]
            iw5_n = iw5 / iw5.sum(dim=-1, keepdim=True).clamp(min=1e-5)
            iw10 = iw[:, :, :, :10]
            iw10_n = iw10 / iw10.sum(dim=-1, keepdim=True).clamp(min=1e-5)

            res_stats = torch.stack([
                (pk_best * iw_norm).sum(dim=-1),
                (pk_h * iw_norm).sum(dim=-1),
                (pk_ad * iw_norm).sum(dim=-1),
                (pk_nl * iw_norm).sum(dim=-1),
                (pk_1b * iw_norm).sum(dim=-1),
                (pk_2r * iw_norm).sum(dim=-1),
                (pk_br * iw_norm).sum(dim=-1),
                (pk_best[:, :, :, :5] * iw5_n).sum(dim=-1),
                (pk_best[:, :, :, :10] * iw10_n).sum(dim=-1),
                ((pk_best > 0.40).float() * is_frag_pk[:, :, None, :].float()).sum(dim=-1) / n_fpk,
                (pk_hits * iw_norm).sum(dim=-1),
                ((1.0 - pk_best[:, :, :, :3]) * (iw[:, :, :, :3] / iw[:, :, :, :3].sum(dim=-1, keepdim=True).clamp(min=1e-5))).sum(dim=-1),
            ], dim=-1)  # [B, M, K, 12]

            # --- Part C: WITHIN-POOL K-ISOMER DIAGNOSTIC PEAK DIFFERENTIAL FEATURES [B, M, K, 12] ---
            cm_k = cand_mask[:, None, :, None].float()  # [B, 1, K, 1]
            k_cnt = cm_k.sum(dim=2, keepdim=True).clamp(min=1.0)
            pk_mu = (pk_best * cm_k).sum(dim=2, keepdim=True) / k_cnt
            pk_var = (((pk_best - pk_mu) ** 2) * cm_k).sum(dim=2, keepdim=True) / k_cnt
            pk_sd = torch.sqrt(pk_var.clamp(min=1e-6))
            pk_z = ((pk_best - pk_mu) / (pk_sd + 0.05)).clamp(-4.0, 4.0) * cm_k
            pk_max_k = pk_best.masked_fill(~cand_mask[:, None, :, None], -1e4).amax(dim=2, keepdim=True)
            pk_max_k = torch.where(pk_max_k < -1e3, torch.zeros_like(pk_max_k), pk_max_k)
            pk_dmax = (pk_best - pk_max_k) * cm_k

            # Diagnostic weight: upweight peaks where competing isomers DISAGREE!
            diag_w = iw * (pk_sd > 0.12).float()
            diag_wn = diag_w / diag_w.sum(dim=-1, keepdim=True).clamp(min=1e-5)

            # Also 1-bond differential across K!
            p1_mu = (pk_1b * cm_k).sum(dim=2, keepdim=True) / k_cnt
            p1_sd = torch.sqrt(((((pk_1b - p1_mu) ** 2) * cm_k).sum(dim=2, keepdim=True) / k_cnt).clamp(min=1e-6))
            p1_z = ((pk_1b - p1_mu) / (p1_sd + 0.05)).clamp(-4.0, 4.0) * cm_k

            # Also NL differential across K!
            pn_mu = (pk_nl * cm_k).sum(dim=2, keepdim=True) / k_cnt
            pn_sd = torch.sqrt(((((pk_nl - pn_mu) ** 2) * cm_k).sum(dim=2, keepdim=True) / k_cnt).clamp(min=1e-6))
            pn_z = ((pk_nl - pn_mu) / (pn_sd + 0.05)).clamp(-4.0, 4.0) * cm_k

            # Also Adduct-ion differential across K (huge for Na/K!)
            pa_mu = (pk_ad * cm_k).sum(dim=2, keepdim=True) / k_cnt
            pa_sd = torch.sqrt(((((pk_ad - pa_mu) ** 2) * cm_k).sum(dim=2, keepdim=True) / k_cnt).clamp(min=1e-6))
            pa_z = ((pk_ad - pa_mu) / (pa_sd + 0.05)).clamp(-4.0, 4.0) * cm_k

            res_diff_feat = torch.stack([
                (pk_z * iw_norm).sum(dim=-1),
                (pk_z * diag_wn).sum(dim=-1),
                (pk_dmax * iw_norm).sum(dim=-1),
                (pk_dmax * diag_wn).sum(dim=-1),
                (pk_z[:, :, :, :10] * iw10_n).sum(dim=-1),
                (p1_z * iw_norm).sum(dim=-1),
                (p1_z * diag_wn).sum(dim=-1),
                (pn_z * iw_norm).sum(dim=-1),
                (pa_z * iw_norm).sum(dim=-1),
                ((pk_best > 0.45).float() * (pk_mu < 0.25).float() * iw_norm).sum(dim=-1),  # unique peak hits!
                ((pk_best < 0.15).float() * (pk_max_k > 0.50).float() * iw_norm).sum(dim=-1),  # unique misses!
                ((pk_sd * iw_norm).sum(dim=-1) * 4.0).expand_as(pk_best[:, :, :, 0]),
            ], dim=-1)  # [B, M, K, 12]

            # --- Part D: Resonance-Weighted Cut Embedding Interaction with Top-32 Peak Tokens ---
            w_cut = res_best / (res_best.sum(dim=-1, keepdim=True) + 0.05)  # [B, M, K, 32, 48]
            matched_cut = torch.einsum("bmkpc,bkcd->bmkpd", w_cut, cut_emb.float())  # [B, M, K, 32, 64]
            pt_f = p_toks32.float()[:, :, None, :, :]                                # [B, M, 1, 32, 64]
            pc_prod = pt_f * matched_cut                                             # [B, M, K, 32, 64]
            pc_diff = (pt_f - matched_cut).abs()
            pc_mean = (pc_prod * iw_norm.unsqueeze(-1)).sum(dim=3)                   # [B, M, K, 64]
            pc_max = pc_prod.amax(dim=3)                                             # [B, M, K, 64]
            pc_dmean = (pc_diff * iw_norm.unsqueeze(-1)).sum(dim=3)                  # [B, M, K, 64]
            res_in = torch.cat([pc_mean, pc_max, pc_dmean, res_stats, res_diff_feat], dim=-1)

            temp = self.log_temp.float().clamp(-1.0, 4.0).exp()

        u_s2m = self.s2m_mlp(s2m_feat.to(s_slots.dtype))
        u_m2s = self.m2s_mlp(m2s_feat.to(s_slots.dtype))
        u_res = self.res_mlp(res_in.to(s_slots.dtype))
        u_pair = self.fuse(torch.cat([u_s2m, u_m2s, u_res, g_prod.to(s_slots.dtype), sim_stats.to(s_slots.dtype)], dim=-1))
        s1_lin = self.stage1_head(u_pair).squeeze(-1)

        with torch.amp.autocast(device_type=_amp_dev(s_slots), enabled=False):
            s1_spec = s1_lin.float() + temp * g_cos
        return u_pair, s1_spec, res_diff_feat


class MultiSpecAttentionPoolV2(nn.Module):
    """Polarity-balanced quality-gated attention pooling across M spectra of a query molecule."""

    def __init__(self, d: int = 256, d_meta: int = 96) -> None:
        super().__init__()
        self.gate_mlp = nn.Sequential(
            nn.Linear(d * 2 + d_meta, 128), SafeLayerNorm(128), nn.GELU(), nn.Linear(128, 1)
        )
        self.out_ln = SafeLayerNorm(d)

    def forward(
        self,
        u_pair: torch.Tensor,         # [B, M, K, d]
        s1_spec: torch.Tensor,        # [B, M, K]
        res_diff: torch.Tensor,       # [B, M, K, 12]
        s_spec: torch.Tensor,         # [B, M, d]
        meta_emb: torch.Tensor,       # [B, M, 96]
        spec_mask: torch.Tensor,      # [B, M] bool
        spec_pol: torch.Tensor,       # [B, M] int
        cand_mask: torch.Tensor,      # [B, K] bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.amp.autocast(device_type=_amp_dev(u_pair), enabled=False):
            cm = cand_mask[:, None, :, None].float()
            c_cnt = cm.sum(dim=2).clamp(min=1.0)
            u_cand_mean = (u_pair.float() * cm).sum(dim=2) / c_cnt

        gate_in = torch.cat([s_spec, u_cand_mean.to(s_spec.dtype), meta_emb], dim=-1)
        gate_logits = self.gate_mlp(gate_in).squeeze(-1)

        with torch.amp.autocast(device_type=_amp_dev(u_pair), enabled=False):
            gl = gate_logits.float().masked_fill(~spec_mask, -1e9)
            w_attn = F.softmax(gl, dim=1) * spec_mask.float()
            w_attn = w_attn / w_attn.sum(dim=1, keepdim=True).clamp(min=1e-8)

            is_pos = spec_mask & (spec_pol == 1)
            is_neg = spec_mask & (spec_pol == 0)
            both = is_pos.any(dim=1, keepdim=True) & is_neg.any(dim=1, keepdim=True)
            n_pos = is_pos.float().sum(dim=1, keepdim=True).clamp(min=1.0)
            n_neg = is_neg.float().sum(dim=1, keepdim=True).clamp(min=1.0)
            n_all = spec_mask.float().sum(dim=1, keepdim=True).clamp(min=1.0)
            w_bal = torch.where(
                both,
                0.5 * is_pos.float() / n_pos + 0.5 * is_neg.float() / n_neg,
                spec_mask.float() / n_all,
            )
            w = 0.60 * w_attn + 0.40 * w_bal

            u_mol = torch.einsum("bm,bmkd->bkd", w, u_pair.float())
            s1_mol = torch.einsum("bm,bmk->bk", w, s1_spec.float())
            rd_mol = torch.einsum("bm,bmkf->bkf", w, res_diff.float())

        return self.out_ln(u_mol.to(u_pair.dtype)), s1_mol, rd_mol


class IsomerSetRerankerV2(nn.Module):
    """3-Layer Permutation-Equivariant Candidate-Set Isomer-Diff Transformer with Peak-Uniqueness Context."""

    def __init__(self, d: int = 256, n_heads: int = 8, n_layers: int = 3, dropout: float = 0.15) -> None:
        super().__init__()
        self.d = d
        # [u_k, u_k - mean, u_k - max, (u_k - mean)/(std+0.1), g_k - g_mean, s1_z (1), rd_mol (12)] = 5*d + 13
        self.in_proj = nn.Sequential(
            nn.Linear(d * 5 + 13, d), SafeLayerNorm(d), nn.GELU(), nn.Dropout(dropout)
        )
        self.layers = nn.ModuleList([PeakTransformerLayer(d, n_heads=n_heads, dropout=dropout) for _ in range(n_layers)])
        self.final_ln = SafeLayerNorm(d)
        self.res_head = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        self.res_scale = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))

    def forward(
        self,
        u_mol: torch.Tensor,      # [B, K, d]
        g_mol: torch.Tensor,      # [B, K, d]
        s1_mol: torch.Tensor,     # [B, K]
        rd_mol: torch.Tensor,     # [B, K, 12]
        cand_mask: torch.Tensor,  # [B, K] bool
    ) -> torch.Tensor:
        with torch.amp.autocast(device_type=_amp_dev(u_mol), enabled=False):
            uf = u_mol.float()
            gf = g_mol.float()
            s1f = s1_mol.float()
            rdf = rd_mol.float().clamp(-6.0, 6.0)
            cm = cand_mask.unsqueeze(-1).float()
            cnt = cm.sum(dim=1, keepdim=True).clamp(min=1.0)

            u_mean = (uf * cm).sum(dim=1, keepdim=True) / cnt
            u_var = (((uf - u_mean) ** 2) * cm).sum(dim=1, keepdim=True) / cnt
            u_std = torch.sqrt(u_var.clamp(min=1e-4))
            u_max = uf.masked_fill(~cand_mask.unsqueeze(-1), -1e9).amax(dim=1, keepdim=True)
            u_max = torch.where(u_max < -1e8, torch.zeros_like(u_max), u_max)
            g_mean = (gf * cm).sum(dim=1, keepdim=True) / cnt

            s1_mean = (s1f * cand_mask.float()).sum(dim=1, keepdim=True) / cnt.squeeze(-1)
            s1_var = (((s1f - s1_mean) ** 2) * cand_mask.float()).sum(dim=1, keepdim=True) / cnt.squeeze(-1)
            s1_z = ((s1f - s1_mean) / torch.sqrt(s1_var.clamp(min=1e-4))).clamp(-6.0, 6.0)

            feats = torch.cat([
                uf, uf - u_mean, uf - u_max,
                ((uf - u_mean) / (u_std + 0.1)).clamp(-6.0, 6.0),
                gf - g_mean, s1_z.unsqueeze(-1), rdf,
            ], dim=-1) * cm

        x = self.in_proj(feats.to(u_mol.dtype))
        pad_mask = ~cand_mask
        for layer in self.layers:
            x = layer(x, pad_mask, pair_bias=None)
        x = self.final_ln(x)
        delta = self.res_head(x).squeeze(-1)

        with torch.amp.autocast(device_type=_amp_dev(u_mol), enabled=False):
            s2 = s1f + self.res_scale.float().clamp(-3.0, 3.0) * delta.float()
        return s2


# ==============================================================================
# Full End-to-End Ace-FragCross-GNN v2 Model
# ==============================================================================
class AceFragCrossGNNv2(nn.Module):
    """End-to-End 100% ZERO-FP Physics-Resonant Peak<->Cut Cross-Attention & Isomer-Diff Set Transformer."""

    def __init__(
        self,
        d: int = 256,
        n_gnn_layers: int = 6,
        n_spec_layers: int = 4,
        n_set_layers: int = 3,
        n_mol_slots: int = 16,
        n_spec_slots: int = 8,
        d_slot: int = 128,
        d_attn: int = 128,
        d_cut: int = 64,
        n_heads: int = 8,
        dropout: float = 0.12,
    ) -> None:
        super().__init__()
        self.config = {
            "d": d,
            "n_gnn_layers": n_gnn_layers,
            "n_spec_layers": n_spec_layers,
            "n_set_layers": n_set_layers,
            "n_mol_slots": n_mol_slots,
            "n_spec_slots": n_spec_slots,
            "d_slot": d_slot,
            "d_attn": d_attn,
            "d_cut": d_cut,
            "n_heads": n_heads,
            "dropout": dropout,
        }
        self.graph_enc = FragGraphEncoderV2(
            d=d, n_layers=n_gnn_layers, n_slots=n_mol_slots, d_slot=d_slot, d_cut=d_cut, dropout=dropout
        )
        self.spec_enc = PeakTransformerEncoderV2(
            d=d, d_cut=d_cut, n_layers=n_spec_layers, n_heads=n_heads, n_slots=n_spec_slots, dropout=dropout
        )
        self.cross_head = ExactMassResonanceCrossHead(d=d, d_attn=d_attn, d_cut=d_cut, dropout=dropout)
        self.spec_pool = MultiSpecAttentionPoolV2(d=d, d_meta=96)
        self.set_reranker = IsomerSetRerankerV2(d=d, n_heads=n_heads, n_layers=n_set_layers, dropout=dropout)

    def encode_graphs(
        self,
        node_cat: torch.Tensor,
        node_cont: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        edge_cat: torch.Tensor,
        node_batch: torch.Tensor,
        cut_mass: torch.Tensor,
        cut_u: torch.Tensor,
        cut_v: torch.Tensor,
        cut_flags: torch.Tensor,
        n_graphs: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.graph_enc(
            node_cat, node_cont, edge_src, edge_dst, edge_cat, node_batch,
            cut_mass, cut_u, cut_v, cut_flags, n_graphs,
        )

    def encode_spectra(
        self,
        peak_mz: torch.Tensor,
        peak_int: torch.Tensor,
        prec_mz: torch.Tensor,
        adduct_id: torch.Tensor,
        polarity: torch.Tensor,
        inst_id: torch.Tensor,
        ce_ev: torch.Tensor,
        ce_is_merged: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.spec_enc(peak_mz, peak_int, prec_mz, adduct_id, polarity, inst_id, ce_ev, ce_is_merged)

    def score_encoded_sets(
        self,
        s_slots: torch.Tensor,
        s_spec: torch.Tensor,
        meta_emb: torch.Tensor,
        p_toks32: torch.Tensor,
        peak_mz32: torch.Tensor,
        peak_it32: torch.Tensor,
        prec_mz: torch.Tensor,
        adduct_id: torch.Tensor,
        spec_mask: torch.Tensor,
        spec_pol: torch.Tensor,
        h_slots: torch.Tensor,
        g_mol: torch.Tensor,
        cut_emb: torch.Tensor,
        cut_mass: torch.Tensor,
        cut_flags: torch.Tensor,
        cand_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        u_pair, s1_spec, res_diff = self.cross_head(
            s_slots, s_spec, p_toks32, peak_mz32, peak_it32, prec_mz, adduct_id, spec_pol,
            h_slots, g_mol, cut_emb, cut_mass, cut_flags, cand_mask,
        )
        u_mol, s1_mol, rd_mol = self.spec_pool(
            u_pair, s1_spec, res_diff, s_spec, meta_emb, spec_mask, spec_pol, cand_mask
        )
        s2_mol = self.set_reranker(u_mol, g_mol, s1_mol, rd_mol, cand_mask)
        return s2_mol, s1_mol, s1_spec

    def orthogonality_loss(self) -> torch.Tensor:
        return self.graph_enc.slot_orthogonality_loss() + self.spec_enc.slot_orthogonality_loss()


# ==============================================================================
# Compact FP16 Checkpoint Save / Load (T4-Safe, weights_only=True, strict=True)
# ==============================================================================
def _to_fp16_safe_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for k, v in model.state_dict().items():
        t = v.detach().cpu()
        if t.is_floating_point():
            keep_fp32 = (
                t.ndim <= 1
                or "ln" in k.lower()
                or "norm" in k.lower()
                or "log_temp" in k
                or "res_scale" in k
                or "slot_q" in k
            )
            out[k] = t.float() if keep_fp32 else t.half()
        else:
            out[k] = t
    return out


def save_fragcross_v2_fold_fp16(
    path: str | Path,
    model: AceFragCrossGNNv2,
    fold: int,
    meta: dict[str, Any],
) -> float:
    payload = {
        "format": "ace_fragcross_gnn_v2_fp16",
        "fold": int(fold),
        "config": dict(model.config),
        "state_dict": _to_fp16_safe_state_dict(model),
        "meta": meta,
    }
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, str(p))
    return p.stat().st_size / (1024.0 * 1024.0)


def load_fragcross_v2_fold(
    path: str | Path,
    device: str | torch.device = "cuda:0",
    dtype: torch.dtype = torch.float32,
) -> tuple[AceFragCrossGNNv2, dict[str, Any]]:
    ck = torch.load(str(path), map_location="cpu", weights_only=True)
    model = AceFragCrossGNNv2(**ck["config"])
    sd = {k: (v.to(dtype) if v.is_floating_point() else v) for k, v in ck["state_dict"].items()}
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()
    return model, {
        "format": ck.get("format", ""),
        "fold": ck.get("fold", -1),
        "config": ck["config"],
        "meta": ck.get("meta", {}),
    }


# ==============================================================================
# High-Speed Offline Kaggle Inference Engine (400 mols x 50 cands in < 45s on 2xT4!)
# ==============================================================================
@torch.inference_mode()
def score_queries_fragcross_v2(
    models: Sequence[AceFragCrossGNNv2],
    query_spectra: Sequence[Sequence[Mapping[str, Any]]],
    query_cand_smiles: Sequence[Sequence[str]],
    device: str | torch.device = "cuda:0",
    use_fp16_amp: bool = True,
    n_rdkit_workers: int = 4,
    graph_bs: int = 1024,
    spec_bs: int = 512,
    q_bs: int = 64,
    max_specs_per_mol: int = 12,
    return_stage1: bool = False,
) -> tuple[list[np.ndarray], dict[str, float]] | tuple[list[np.ndarray], list[np.ndarray], dict[str, float]]:
    import time

    t0 = time.time()
    dev = torch.device(device)
    n_q = len(query_cand_smiles)
    assert len(query_spectra) == n_q

    # 1. Deduplicate candidate SMILES & featurize 2D molecular graphs + 1/2-bond cuts ONCE!
    uniq_smis: list[str] = []
    smi_to_id: dict[str, int] = {}
    q_cand_ids: list[np.ndarray] = []
    for c_smis in query_cand_smiles:
        ids = np.empty(len(c_smis), dtype=np.int64)
        for j, s in enumerate(c_smis):
            cid = smi_to_id.get(s)
            if cid is None:
                cid = len(uniq_smis)
                smi_to_id[s] = cid
                uniq_smis.append(s)
            ids[j] = cid
        q_cand_ids.append(ids)

    t_g0 = time.time()
    csr = featurize_smiles_csr(uniq_smis, n_workers=n_rdkit_workers)
    t_rdkit = time.time() - t_g0
    t_c0 = time.time()
    cuts = extract_cuts_for_csr(csr, max_cuts=MAX_CUTS)
    t_cuts = time.time() - t_c0

    # 2. Pack all query spectra ONCE!
    t_s0 = time.time()
    all_mz, all_it, all_pm, all_ad, all_pol, all_ins, all_ce, all_cem = [], [], [], [], [], [], [], []
    q_spec_ids: list[list[int]] = []
    for sp_list in query_spectra:
        sl = []
        sp_use = list(sp_list)[:max_specs_per_mol]
        for sp in sp_use:
            if "mz64" in sp and "it64" in sp:
                mz64 = np.asarray(sp["mz64"], dtype=np.float32)[:MAX_PEAKS]
                it64 = np.asarray(sp["it64"], dtype=np.float32)[:MAX_PEAKS]
            else:
                mz64, it64 = pack_top64_peaks(sp["mzs"], sp["ints"], float(sp.get("prec_mz", 0.0)))
            ad_id = int(sp["adduct_id"]) if "adduct_id" in sp else adduct_to_id(sp.get("adduct", ""))
            pol = int(sp.get("polarity", 1))
            ins = int(sp["inst_id"]) if "inst_id" in sp else inst_str_to_id(sp.get("instrument", ""))
            ce = float(sp.get("ce_ev", -1.0))
            if not math.isfinite(ce):
                ce = -1.0
            cem = int(sp.get("ce_merged", 0))
            pm = float(sp.get("prec_mz", 300.0))
            if not math.isfinite(pm) or pm <= 0.0:
                pm = 300.0
            sl.append(len(all_mz))
            all_mz.append(mz64)
            all_it.append(it64)
            all_pm.append(pm)
            all_ad.append(ad_id)
            all_pol.append(pol)
            all_ins.append(ins)
            all_ce.append(ce)
            all_cem.append(cem)
        q_spec_ids.append(sl)

    n_spec = len(all_mz)
    if n_spec == 0 or len(uniq_smis) == 0:
        empty = [np.zeros(len(c), dtype=np.float32) for c in query_cand_smiles]
        timings = {"rdkit_s": round(t_rdkit, 3), "cuts_s": round(t_cuts, 3), "gpu_s": 0.0, "total_s": round(time.time() - t0, 3)}
        return (empty, empty, timings) if return_stage1 else (empty, timings)

    spec_mz_t = torch.from_numpy(np.stack(all_mz, axis=0))
    spec_it_t = torch.from_numpy(np.stack(all_it, axis=0))
    spec_pm_t = torch.from_numpy(np.array(all_pm, dtype=np.float32))
    spec_ad_t = torch.from_numpy(np.array(all_ad, dtype=np.int64))
    spec_pol_t = torch.from_numpy(np.array(all_pol, dtype=np.int64))
    spec_ins_t = torch.from_numpy(np.array(all_ins, dtype=np.int64))
    spec_ce_t = torch.from_numpy(np.array(all_ce, dtype=np.float32))
    spec_cem_t = torch.from_numpy(np.array(all_cem, dtype=np.int64))
    t_pack = time.time() - t_s0

    # 3. Run GPU encoding & scoring per fold
    t_gpu0 = time.time()
    n_folds = len(models)
    acc_s2 = [np.zeros(len(c), dtype=np.float64) for c in query_cand_smiles]
    acc_s1 = [np.zeros(len(c), dtype=np.float64) for c in query_cand_smiles]
    amp_dtype = torch.float16 if (use_fp16_amp and dev.type == "cuda") else torch.float32
    amp_enabled = bool(use_fp16_amp and dev.type == "cuda")

    n_uniq = len(uniq_smis)
    graph_chunks = []
    for s in range(0, n_uniq, graph_bs):
        e = min(n_uniq, s + graph_bs)
        graph_chunks.append(collate_csr_with_cuts(csr, cuts, np.arange(s, e, dtype=np.int64)))

    all_mz32_gpu = spec_mz_t[:, :RES_PEAKS].to(dev)
    all_it32_gpu = spec_it_t[:, :RES_PEAKS].to(dev)
    all_pm_gpu = spec_pm_t.to(dev)
    all_ad_gpu = spec_ad_t.to(dev)

    for mdl in models:
        mdl.eval()
        hs_l, gm_l, ce_l, cm_l, cf_l = [], [], [], [], []
        for ch in graph_chunks:
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=amp_enabled):
                hs, gm, cemb, cmass, cfl = mdl.encode_graphs(
                    torch.from_numpy(ch["node_cat"]).to(dev, non_blocking=True),
                    torch.from_numpy(ch["node_cont"]).to(dev, non_blocking=True),
                    torch.from_numpy(ch["edge_src"]).to(dev, non_blocking=True),
                    torch.from_numpy(ch["edge_dst"]).to(dev, non_blocking=True),
                    torch.from_numpy(ch["edge_cat"]).to(dev, non_blocking=True),
                    torch.from_numpy(ch["node_batch"]).to(dev, non_blocking=True),
                    torch.from_numpy(ch["cut_mass"]).to(dev, non_blocking=True),
                    torch.from_numpy(ch["cut_u"]).to(dev, non_blocking=True),
                    torch.from_numpy(ch["cut_v"]).to(dev, non_blocking=True),
                    torch.from_numpy(ch["cut_flags"]).to(dev, non_blocking=True),
                    int(ch["n_graphs"]),
                )
            hs_l.append(hs.half() if amp_enabled else hs.float())
            gm_l.append(gm.half() if amp_enabled else gm.float())
            ce_l.append(cemb.half() if amp_enabled else cemb.float())
            cm_l.append(cmass.float())
            cf_l.append(cfl)
        all_hs = torch.cat(hs_l, dim=0)
        all_gm = torch.cat(gm_l, dim=0)
        all_ce = torch.cat(ce_l, dim=0)
        all_cm = torch.cat(cm_l, dim=0)
        all_cf = torch.cat(cf_l, dim=0)

        ss_l, sg_l, sm_l, pt_l = [], [], [], []
        for s in range(0, n_spec, spec_bs):
            e = min(n_spec, s + spec_bs)
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=amp_enabled):
                sl_t, sg_t, me_t, p32_t = mdl.encode_spectra(
                    spec_mz_t[s:e].to(dev, non_blocking=True),
                    spec_it_t[s:e].to(dev, non_blocking=True),
                    spec_pm_t[s:e].to(dev, non_blocking=True),
                    spec_ad_t[s:e].to(dev, non_blocking=True),
                    spec_pol_t[s:e].to(dev, non_blocking=True),
                    spec_ins_t[s:e].to(dev, non_blocking=True),
                    spec_ce_t[s:e].to(dev, non_blocking=True),
                    spec_cem_t[s:e].to(dev, non_blocking=True),
                )
            ss_l.append(sl_t.half() if amp_enabled else sl_t.float())
            sg_l.append(sg_t.half() if amp_enabled else sg_t.float())
            sm_l.append(me_t.half() if amp_enabled else me_t.float())
            pt_l.append(p32_t.half() if amp_enabled else p32_t.float())
        all_ss = torch.cat(ss_l, dim=0)
        all_sg = torch.cat(sg_l, dim=0)
        all_sm = torch.cat(sm_l, dim=0)
        all_pt = torch.cat(pt_l, dim=0)

        for qs in range(0, n_q, q_bs):
            qe = min(n_q, qs + q_bs)
            bs_cur = qe - qs
            max_m = max(1, max(len(q_spec_ids[q]) for q in range(qs, qe)))
            max_k = max(1, max(len(q_cand_ids[q]) for q in range(qs, qe)))

            s_idx_mat = np.zeros((bs_cur, max_m), dtype=np.int64)
            s_msk_mat = np.zeros((bs_cur, max_m), dtype=bool)
            s_pol_mat = np.ones((bs_cur, max_m), dtype=np.int64)
            c_idx_mat = np.zeros((bs_cur, max_k), dtype=np.int64)
            c_msk_mat = np.zeros((bs_cur, max_k), dtype=bool)

            for bi, q in enumerate(range(qs, qe)):
                sl = q_spec_ids[q]
                if sl:
                    s_idx_mat[bi, : len(sl)] = sl
                    s_msk_mat[bi, : len(sl)] = True
                    s_pol_mat[bi, : len(sl)] = [all_pol[i] for i in sl]
                ci = q_cand_ids[q]
                if len(ci) > 0:
                    c_idx_mat[bi, : len(ci)] = ci
                    c_msk_mat[bi, : len(ci)] = True

            s_idx_t = torch.from_numpy(s_idx_mat).to(dev)
            c_idx_t = torch.from_numpy(c_idx_mat).to(dev)
            s_msk_t = torch.from_numpy(s_msk_mat).to(dev)
            s_pol_t = torch.from_numpy(s_pol_mat).to(dev)
            c_msk_t = torch.from_numpy(c_msk_mat).to(dev)

            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=amp_enabled):
                s2, s1, _ = mdl.score_encoded_sets(
                    all_ss[s_idx_t],
                    all_sg[s_idx_t],
                    all_sm[s_idx_t],
                    all_pt[s_idx_t],
                    all_mz32_gpu[s_idx_t],
                    all_it32_gpu[s_idx_t],
                    all_pm_gpu[s_idx_t],
                    all_ad_gpu[s_idx_t],
                    s_msk_t,
                    s_pol_t,
                    all_hs[c_idx_t],
                    all_gm[c_idx_t],
                    all_ce[c_idx_t],
                    all_cm[c_idx_t],
                    all_cf[c_idx_t],
                    c_msk_t,
                )
            s2_np = s2.float().cpu().numpy()
            s1_np = s1.float().cpu().numpy()
            for bi, q in enumerate(range(qs, qe)):
                kc = len(q_cand_ids[q])
                if kc > 0:
                    acc_s2[q] += s2_np[bi, :kc] / n_folds
                    acc_s1[q] += s1_np[bi, :kc] / n_folds

        del all_hs, all_gm, all_ce, all_cm, all_cf, all_ss, all_sg, all_sm, all_pt

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t_gpu = time.time() - t_gpu0
    timings = {
        "rdkit_s": round(t_rdkit, 3),
        "cuts_s": round(t_cuts, 3),
        "pack_s": round(t_pack, 3),
        "gpu_s": round(t_gpu, 3),
        "total_s": round(time.time() - t0, 3),
        "n_unique_smiles": n_uniq,
        "n_spectra": n_spec,
    }
    out_s2 = [a.astype(np.float32) for a in acc_s2]
    if return_stage1:
        return out_s2, [a.astype(np.float32) for a in acc_s1], timings
    return out_s2, timings
