#!/usr/bin/env python3
"""GenFwdDAG-V12: 100% Generative Fragmentation-DAG Forward MS/MS Spectrum Predictor
with 40 Atom-Gated Physical Ion Channels, Adduct-Retention Rearrangements, and
Native Stepped-CE Conditioning.

Strictly generative (zero decoy sampling during training):
  - Hybrid GPS Molecular Encoder: 6 local GINE blocks interleaved with 3 Global Atom
    Multi-Head Self-Attention blocks.
  - 4-Layer CE-Gated Bidirectional Fragmentation-DAG Message Passing (parent -> child
    cascade + child -> parent depletion) interleaved with Global Fragment Competition
    Self-Attention.
  - 40 Exact Atom-Gated Physical Ion Channels:
      * ch  0..4:  direct cleavage base + {-2H, -1H, 0H, +1H, +2H}
      * ch  5..9:  adduct-retention family [frag+M]+, [frag+M-H2O]+, [frag+M-2H2O]+,
                   [frag+M-CO]+, [frag+M-CO2]+ (active on Na/K/NH4 positive adducts)
      * ch 10..17: core rearrangements (-H2O, -2H2O, -CO, -CO2, -NH3, -CH2CO, -CH3OH, -HCOOH)
      * ch 18..39: 22 extended atom-gated NP/CID neutral losses (-3H2O, -H2O-CO2, -2CO,
                   -CO-CO2, -H2O-NH3, -CH3, -CH4, -C2H2, -C2H4, -C3H6, -C4H8, -HCN,
                   -CH2O, -C2H5OH, -CH3COOH, -C2H2O2, -C6H10O5, -C6H10O4, -C5H8O4,
                   -SO3, -HPO3, -HCl)
  - 8-Element Fragment Composition Features [C, N, O, S, P, F, Cl, Br].
  - Native Stepped-CE & Instrument Conditioning (ce_ev, ce_known, ce_is_stepped, ce_span, is_inst_t).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
for _p in (str(_THIS_DIR), str(_THIS_DIR.parent / "data/external_scorers/jnliang/v10")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import v6_phys_kit as kit6  # noqa: E402
import v10_fwdfrag_kit as kit10  # noqa: E402

H_MASS = 1.00782503223
PROTON = 1.00727646662
NA_ION = 22.989218
K_ION = 38.963158
NH4_ION = 18.033823

N_ION_CH = 40
DH_SHIFTS = np.array([-2.0 * H_MASS, -1.0 * H_MASS, 0.0, 1.0 * H_MASS, 2.0 * H_MASS], dtype=np.float64)

# Adduct-retention shifts (channels 5..9): M - {0, H2O, 2H2O, CO, CO2}
ADDUCT_RET_NL = np.array([0.0, 18.01056468, 36.02112936, 27.99491462, 43.98982924], dtype=np.float64)

# 30 concerted neutral-loss / rearrangement channels (channels 10..39)
# Each tuple: (name, delta_mass_da, req_C, req_N, req_O, req_S, req_P, req_Cl)
REARR_SPECS_V12 = (
    # Core 8 (ch 10..17)
    ("-H2O",      18.01056468, 0, 0, 1, 0, 0, 0),
    ("-2H2O",     36.02112936, 0, 0, 2, 0, 0, 0),
    ("-CO",       27.99491462, 1, 0, 1, 0, 0, 0),
    ("-CO2",      43.98982924, 1, 0, 2, 0, 0, 0),
    ("-NH3",      17.02654910, 0, 1, 0, 0, 0, 0),
    ("-CH2CO",    42.01056468, 2, 0, 1, 0, 0, 0),
    ("-CH3OH",    32.02621475, 1, 0, 1, 0, 0, 0),
    ("-HCOOH",    46.00547930, 1, 0, 2, 0, 0, 0),
    # Extended 22 (ch 18..39)
    ("-3H2O",     54.03169404, 0, 0, 3, 0, 0, 0),
    ("-H2O-CO2",  62.00039392, 1, 0, 3, 0, 0, 0),
    ("-2CO",      55.98982924, 2, 0, 2, 0, 0, 0),
    ("-CO-CO2",   71.98474386, 2, 0, 3, 0, 0, 0),
    ("-H2O-NH3",  35.03711378, 0, 1, 1, 0, 0, 0),
    ("-CH3",      15.02347510, 1, 0, 0, 0, 0, 0),
    ("-CH4",      16.03130013, 1, 0, 0, 0, 0, 0),
    ("-C2H2",     26.01565006, 2, 0, 0, 0, 0, 0),
    ("-C2H4",     28.03130013, 2, 0, 0, 0, 0, 0),
    ("-C3H6",     42.04695019, 3, 0, 0, 0, 0, 0),
    ("-C4H8",     56.06260026, 4, 0, 0, 0, 0, 0),
    ("-HCN",      27.01089904, 1, 1, 0, 0, 0, 0),
    ("-CH2O",     30.01056468, 1, 0, 1, 0, 0, 0),
    ("-C2H5OH",   46.04186481, 2, 0, 1, 0, 0, 0),
    ("-CH3COOH",  60.02112937, 2, 0, 2, 0, 0, 0),
    ("-C2H2O2",   58.00547930, 2, 0, 2, 0, 0, 0),
    ("-C6H10O5", 162.05282342, 6, 0, 5, 0, 0, 0),
    ("-C6H10O4", 146.05790880, 6, 0, 4, 0, 0, 0),
    ("-C5H8O4",  132.04225874, 5, 0, 4, 0, 0, 0),
    ("-SO3",      79.95681486, 0, 0, 3, 1, 0, 0),
    ("-HPO3",     79.96633052, 0, 0, 3, 0, 1, 0),
    ("-HCl",      35.97667770, 0, 0, 0, 0, 0, 1),
)
assert len(REARR_SPECS_V12) == 30
REARR_DM_V12 = np.array([x[1] for x in REARR_SPECS_V12], dtype=np.float64)
REARR_REQ_NP = np.array([x[2:] for x in REARR_SPECS_V12], dtype=np.int32)  # (30, 6): C, N, O, S, P, Cl

ELEM_C = int(kit6.ELEM_MAP[6])
ELEM_N = int(kit6.ELEM_MAP[7])
ELEM_O = int(kit6.ELEM_MAP[8])
ELEM_S = int(kit6.ELEM_MAP[16])
ELEM_F = int(kit6.ELEM_MAP[9])
ELEM_P = int(kit6.ELEM_MAP[15])
ELEM_CL = int(kit6.ELEM_MAP[17])
ELEM_BR = int(kit6.ELEM_MAP[35])


def get_ion_channel_offsets_v12(adduct: str, pol: int) -> tuple[np.ndarray, np.ndarray]:
    """Return exact (40,) mass offsets added to neutral fragment mass & (40,) adduct-level active mask."""
    a = str(adduct).strip()
    base = PROTON if pol > 0 else -PROTON
    offs = np.zeros(N_ION_CH, dtype=np.float64)
    active = np.zeros(N_ION_CH, dtype=bool)

    offs[0:5] = base + DH_SHIFTS
    active[0:5] = True

    if pol > 0 and ("Na" in a):
        m_ion = NA_ION
        offs[5:10] = m_ion - ADDUCT_RET_NL
        active[5:10] = True
    elif pol > 0 and ("K" in a):
        m_ion = K_ION
        offs[5:10] = m_ion - ADDUCT_RET_NL
        active[5:10] = True
    elif pol > 0 and ("NH4" in a):
        m_ion = NH4_ION
        offs[5:10] = m_ion - ADDUCT_RET_NL
        active[5:10] = True
    else:
        offs[5:10] = base
        active[5:10] = False

    offs[10:40] = base - REARR_DM_V12
    active[10:40] = True
    return offs, active


def compute_frag_channel_gate_v12(
    m_ret: np.ndarray,     # (F, A) float32/bool
    elem_id: np.ndarray,   # (A,) uint8/int
    ch_act: np.ndarray,    # (40,) bool
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact per-fragment (F, 40) physical gate & (F, 8) normalized [C,N,O,S,P,F,Cl,Br] features."""
    F_n = m_ret.shape[0]
    A = min(m_ret.shape[1], len(elem_id))
    gate = np.broadcast_to(ch_act[None, :], (F_n, N_ION_CH)).copy()
    if F_n == 0 or A == 0:
        return gate, np.zeros((F_n, 8), dtype=np.float32)

    mr = m_ret[:, :A] > 0.5
    el = elem_id[:A]
    fC = mr[:, el == ELEM_C].sum(axis=1)
    fN = mr[:, el == ELEM_N].sum(axis=1)
    fO = mr[:, el == ELEM_O].sum(axis=1)
    fS = mr[:, el == ELEM_S].sum(axis=1)
    fP = mr[:, el == ELEM_P].sum(axis=1)
    fF = mr[:, el == ELEM_F].sum(axis=1)
    fCl = mr[:, el == ELEM_CL].sum(axis=1)
    fBr = mr[:, el == ELEM_BR].sum(axis=1)

    # Adduct-retention rearrangement gates (ch 6..9)
    gate[:, 6] &= (fO >= 1)
    gate[:, 7] &= (fO >= 2)
    gate[:, 8] &= (fC >= 1) & (fO >= 1)
    gate[:, 9] &= (fC >= 1) & (fO >= 2)

    # 30 rearrangement gates (ch 10..39)
    counts6 = np.stack([fC, fN, fO, fS, fP, fCl], axis=-1)  # (F, 6)
    ok30 = np.all(counts6[:, None, :] >= REARR_REQ_NP[None, :, :], axis=-1)  # (F, 30)
    gate[:, 10:40] &= ok30

    elem_feat = np.stack([
        np.log1p(fC).astype(np.float32) / 4.0,
        np.log1p(fN).astype(np.float32) / 2.5,
        np.log1p(fO).astype(np.float32) / 3.0,
        np.log1p(fS).astype(np.float32) / 2.0,
        np.log1p(fP).astype(np.float32) / 2.0,
        np.log1p(fF).astype(np.float32) / 2.0,
        np.log1p(fCl).astype(np.float32) / 2.0,
        np.log1p(fBr).astype(np.float32) / 2.0,
    ], axis=-1)
    return gate, elem_feat


def compute_frag_channel_gate_v12_torch(
    m_ret: torch.Tensor,      # (B, K, A) float32
    atom_elem: torch.Tensor,  # (B, A) long
    ch_act: torch.Tensor,     # (B, 40) bool
    rearr_req: torch.Tensor,  # (30, 6) float32 buffer on same device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized GPU bit-exact parity with `compute_frag_channel_gate_v12`."""
    B, K, _ = m_ret.shape
    mr = (m_ret > 0.5).float()

    def _cnt(code: int) -> torch.Tensor:
        return (mr * (atom_elem == code).float().unsqueeze(1)).sum(dim=-1)

    fC = _cnt(ELEM_C)
    fN = _cnt(ELEM_N)
    fO = _cnt(ELEM_O)
    fS = _cnt(ELEM_S)
    fP = _cnt(ELEM_P)
    fF = _cnt(ELEM_F)
    fCl = _cnt(ELEM_CL)
    fBr = _cnt(ELEM_BR)

    gate = ch_act.unsqueeze(1).expand(B, K, N_ION_CH).clone()
    gate[:, :, 6] &= (fO >= 0.5)
    gate[:, :, 7] &= (fO >= 1.5)
    gate[:, :, 8] &= (fC >= 0.5) & (fO >= 0.5)
    gate[:, :, 9] &= (fC >= 0.5) & (fO >= 1.5)

    counts6 = torch.stack([fC, fN, fO, fS, fP, fCl], dim=-1)  # (B, K, 6)
    ok30 = (counts6.unsqueeze(2) >= (rearr_req.view(1, 1, 30, 6) - 0.5)).all(dim=-1)  # (B, K, 30)
    gate[:, :, 10:40] &= ok30

    elem_feat = torch.stack([
        torch.log1p(fC) / 4.0,
        torch.log1p(fN) / 2.5,
        torch.log1p(fO) / 3.0,
        torch.log1p(fS) / 2.0,
        torch.log1p(fP) / 2.0,
        torch.log1p(fF) / 2.0,
        torch.log1p(fCl) / 2.0,
        torch.log1p(fBr) / 2.0,
    ], dim=-1)
    return gate, elem_feat


def build_coalesced_bins_v12(
    frag_mass: np.ndarray,     # (F,) float64
    frag_gate: np.ndarray,     # (F, 40) bool
    adduct: str,
    pol: int,
    prec_mz: float,
    merge_da: float = 0.003,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Group all physically active & atom-gated (F, 40) slots in [40, prec_mz - 1.5) into 3-mDa bins."""
    F_n = len(frag_mass)
    slot_to_bin = np.zeros((F_n, N_ION_CH), dtype=np.int32)
    slot_in_range = np.zeros((F_n, N_ION_CH), dtype=bool)
    if F_n == 0:
        return slot_to_bin, slot_in_range, np.empty(0, dtype=np.float64), 0

    offs, _ = get_ion_channel_offsets_v12(adduct, pol)
    ion_mz = frag_mass[:, None] + offs[None, :]
    in_rng = (ion_mz >= 40.0) & (ion_mz < prec_mz - 1.5) & frag_gate[:F_n, :]
    slot_in_range = in_rng

    flat_valid = np.flatnonzero(in_rng.ravel())
    if len(flat_valid) == 0:
        return slot_to_bin, slot_in_range, np.empty(0, dtype=np.float64), 0

    mzs = ion_mz.ravel()[flat_valid]
    order = np.argsort(mzs, kind="mergesort")
    s_mzs = mzs[order]
    s_flat = flat_valid[order]

    if len(s_mzs) == 1:
        bin_ids = np.zeros(1, dtype=np.int32)
    else:
        breaks = np.empty(len(s_mzs), dtype=np.int32)
        breaks[0] = 0
        breaks[1:] = (np.diff(s_mzs) > merge_da).astype(np.int32)
        bin_ids = np.cumsum(breaks, dtype=np.int32)

    U = int(bin_ids[-1]) + 1
    counts = np.bincount(bin_ids, minlength=U)
    bin_mz = np.bincount(bin_ids, weights=s_mzs, minlength=U) / np.maximum(counts, 1)

    flat_out = slot_to_bin.ravel()
    flat_out[s_flat] = bin_ids
    return slot_to_bin, slot_in_range, bin_mz, U


def score_forward_v12_multi_metric(
    obs_mzs: np.ndarray,
    obs_ints: np.ndarray,
    prec_mz: float,
    pol: int,
    adduct: str,
    frag_mass: np.ndarray,
    frag_gate: np.ndarray,
    pred_sqrt: np.ndarray,
    ppm_tol: float = 15.0,
    merge_da: float = 0.003,
    obs_min_rel: float = 0.002,
) -> tuple[float, float, float, float]:
    """Strict Cauchy-Schwarz (<= 1.0) 40-ch coalesced scorer -> (cos05, cos075, cos10, ent_sim)."""
    F_n = len(frag_mass)
    if F_n == 0 or len(obs_mzs) == 0:
        return 0.0, 0.0, 0.0, 0.0
    keep = (obs_mzs >= 40.0) & (obs_mzs < prec_mz - 1.5) & (obs_ints > 0.0)
    if not np.any(keep):
        return 0.0, 0.0, 0.0, 0.0
    pm = obs_mzs[keep].astype(np.float64)
    pi = obs_ints[keep].astype(np.float64)
    if obs_min_rel > 0.0:
        mx = float(pi.max())
        if mx > 0.0:
            km = pi >= mx * obs_min_rel
            if np.any(km):
                pm, pi = pm[km], pi[km]
    pm, pi = kit10._merge_obs_peaks(pm, pi, merge_da=merge_da)
    tot_o = float(pi.sum())
    if tot_o <= 1e-12:
        return 0.0, 0.0, 0.0, 0.0
    o_norm = pi / tot_o

    s2b, sir, p_mz, U = build_coalesced_bins_v12(frag_mass, frag_gate, adduct, pol, prec_mz, merge_da=merge_da)
    if U == 0:
        return 0.0, 0.0, 0.0, 0.0

    psq = np.maximum(pred_sqrt[:F_n, :].astype(np.float64), 0.0)
    p_int = np.bincount(s2b.ravel(), weights=((psq * psq) * sir).ravel(), minlength=U)
    nz = p_int > 1e-15
    if not np.any(nz):
        return 0.0, 0.0, 0.0, 0.0
    p_mz, p_int = p_mz[nz], p_int[nz]
    tot_p = float(p_int.sum())
    if tot_p <= 1e-12:
        return 0.0, 0.0, 0.0, 0.0
    p_norm = p_int / tot_p

    n_o, n_p = len(pm), len(p_mz)
    tol = np.maximum(0.005, pm * (ppm_tol * 1e-6))
    lo_idx = np.searchsorted(p_mz, pm - tol, side="left")
    hi_idx = np.searchsorted(p_mz, pm + tol, side="right")

    pairs_e, pairs_o, pairs_p = [], [], []
    for oi in range(n_o):
        a, b = int(lo_idx[oi]), int(hi_idx[oi])
        if a < b:
            m_o = pm[oi]
            for pi_i in range(a, b):
                pairs_e.append(abs(p_mz[pi_i] - m_o))
                pairs_o.append(oi)
                pairs_p.append(pi_i)

    used_o = np.zeros(n_o, dtype=bool)
    used_p = np.zeros(n_p, dtype=bool)
    m_o_list, m_p_list = [], []
    if pairs_e:
        for k in np.argsort(pairs_e):
            oi, pi_i = pairs_o[k], pairs_p[k]
            if not used_o[oi] and not used_p[pi_i]:
                used_o[oi] = True
                used_p[pi_i] = True
                m_o_list.append(oi)
                m_p_list.append(pi_i)

    if not m_o_list:
        return 0.0, 0.0, 0.0, 0.0

    mo = np.array(m_o_list, dtype=np.int32)
    mp_idx = np.array(m_p_list, dtype=np.int32)
    sq_prod = np.sqrt(o_norm[mo] * p_norm[mp_idx])

    c_vals = []
    pm100, pp100 = pm / 100.0, p_mz / 100.0
    for mp_pow in (0.50, 0.75, 1.00):
        hp = 0.5 * mp_pow
        wo, wp = np.power(pm100, hp), np.power(pp100, hp)
        den_o = float(np.sum((wo * wo) * o_norm))
        den_p = float(np.sum((wp * wp) * p_norm))
        num = float(np.sum(wo[mo] * wp[mp_idx] * sq_prod))
        c_vals.append(min(1.0, max(0.0, num / math.sqrt(max(den_o * den_p, 1e-18)))))

    ln2 = math.log(2.0)
    po, pp = o_norm[mo], p_norm[mp_idx]
    mid = 0.5 * (po + pp)
    js_m = float(np.sum(
        -2.0 * mid * np.log(np.maximum(mid, 1e-15))
        + po * np.log(np.maximum(po, 1e-15))
        + pp * np.log(np.maximum(pp, 1e-15))
    ))
    js2 = js_m + (float(o_norm[~used_o].sum()) + float(p_norm[~used_p].sum())) * ln2
    ent_sim = max(0.0, min(1.0, 1.0 - js2 / math.log(4.0)))
    return c_vals[0], c_vals[1], c_vals[2], ent_sim


class DAGBidirectionalBlock(nn.Module):
    """CE-gated bidirectional sparse DAG message passing + global fragment competition attention."""

    def __init__(self, d: int = 384, n_heads: int = 8, dropout: float = 0.10):
        super().__init__()
        self.norm_dag = nn.LayerNorm(d)
        self.msg_p2c = nn.Linear(d, d)
        self.msg_c2p = nn.Linear(d, d)
        self.cond_gate = nn.Linear(d, 2 * d)
        self.dag_merge = nn.Sequential(
            nn.Linear(d * 3, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d, d),
            nn.Dropout(dropout),
        )
        self.comp = kit10.FragCompetitionBlock(d=d, n_heads=n_heads, dropout=dropout)

    def forward(
        self,
        fh: torch.Tensor,          # (B, K, d)
        f_valid: torch.Tensor,     # (B, K) bool
        cond: torch.Tensor,        # (B, d)
        dag_b: torch.Tensor,       # (E,) long batch idx
        dag_src: torch.Tensor,     # (E,) long parent frag idx
        dag_dst: torch.Tensor,     # (E,) long child frag idx
    ) -> torch.Tensor:
        B, K, d = fh.shape
        x = self.norm_dag(fh)
        agg_p2c = x.new_zeros((B * K, d))
        agg_c2p = x.new_zeros((B * K, d))
        deg_in = x.new_zeros((B * K, 1))
        deg_out = x.new_zeros((B * K, 1))

        if dag_b.numel() > 0:
            x_flat = x.reshape(B * K, d)
            src_flat = dag_b * K + dag_src
            dst_flat = dag_b * K + dag_dst
            ones = x.new_ones((dag_b.numel(), 1))

            m_p2c = self.msg_p2c(x_flat[src_flat]).to(agg_p2c.dtype)
            agg_p2c.index_add_(0, dst_flat, m_p2c)
            deg_in.index_add_(0, dst_flat, ones)

            m_c2p = self.msg_c2p(x_flat[dst_flat]).to(agg_c2p.dtype)
            agg_c2p.index_add_(0, src_flat, m_c2p)
            deg_out.index_add_(0, src_flat, ones)

        agg_p2c = (agg_p2c / deg_in.clamp_min(1.0)).view(B, K, d)
        agg_c2p = (agg_c2p / deg_out.clamp_min(1.0)).view(B, K, d)

        gates = torch.sigmoid(self.cond_gate(cond)).unsqueeze(1)  # (B, 1, 2d)
        g_p2c, g_c2p = gates.chunk(2, dim=-1)
        upd = self.dag_merge(torch.cat([x, g_p2c * agg_p2c, g_c2p * agg_c2p], dim=-1))
        fh = (fh + upd) * f_valid.unsqueeze(-1).to(fh.dtype)
        return self.comp(fh, f_valid)


class GenFwdDAGV12(nn.Module):
    """Hybrid GPS Molecular Encoder + 4-Layer CE-Gated Bidirectional DAG Transformer -> 40-Ch Intensities."""

    def __init__(self, cfg: dict | None = None):
        super().__init__()
        cfg = dict(cfg or {})
        d = int(cfg.get("d_model", 384))
        gnn_layers = int(cfg.get("gnn_layers", 6))
        dag_layers = int(cfg.get("dag_layers", 4))
        n_heads = int(cfg.get("n_heads", 8))
        dropout = float(cfg.get("dropout", 0.10))
        ff_dim = int(cfg.get("ff_dim", 13))
        self.cfg = {
            "arch": "GenFwdDAGV12",
            "d_model": d,
            "gnn_layers": gnn_layers,
            "dag_layers": dag_layers,
            "n_heads": n_heads,
            "dropout": dropout,
            "max_atoms": int(cfg.get("max_atoms", 96)),
            "max_frags": int(cfg.get("max_frags", 256)),
            "ff_dim": ff_dim,
            "n_ion_ch": N_ION_CH,
        }

        self.register_buffer("rearr_req", torch.tensor(REARR_REQ_NP, dtype=torch.float32), persistent=False)

        # Hybrid GPS Molecular Encoder
        self.atom_embs = nn.ModuleList([nn.Embedding(dim, d) for dim in kit6.ATOM_CAT_DIMS])
        self.atom_in_norm = nn.LayerNorm(d)
        self.edge_emb = nn.Embedding(kit6.EDGE_CAT_DIM, d)
        self.gnn_layers = nn.ModuleList([kit6.GINEBlock(d, dropout=dropout) for _ in range(gnn_layers)])
        self.global_blocks = nn.ModuleList([kit10.GlobalAtomAttnBlock(d, n_heads, dropout) for _ in range(gnn_layers // 2)])
        self.atom_norm = nn.LayerNorm(d)
        self.mol_proj = nn.Sequential(nn.Linear(d * 2, d), nn.LayerNorm(d), nn.GELU())

        # Spectrum conditioning: adduct(32) + ce_rbf(16) + [ce_kn, ce_is_stepped, ce_span/100, pol, is_inst_t, prec/1000](6)
        self.register_buffer("ce_centers", torch.linspace(0.0, 1.0, 16), persistent=False)
        self.adduct_emb = nn.Embedding(len(kit6.ADDUCTS_V4) + 1, 32)
        self.cond_mlp = nn.Sequential(
            nn.Linear(32 + 16 + 6, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.film_gamma = nn.Linear(d, d)
        self.film_beta = nn.Linear(d, d)

        # Differentiable Stevenson's Rule
        self.chg_query = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))

        # Fragment input: 7*d + ff_dim(13) + elem_feat(8) + [n_broken, max_chg_ret_s, chg_margin](3)
        self.frag_in = nn.Sequential(
            nn.Linear(d * 7 + ff_dim + 11, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d, d),
            nn.LayerNorm(d),
        )
        self.dag_blocks = nn.ModuleList([DAGBidirectionalBlock(d, n_heads, dropout) for _ in range(dag_layers)])
        self.out_norm = nn.LayerNorm(d)
        self.out_head = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, N_ION_CH),
        )

    def encode_graphs(
        self, gbatch: dict, edge_drop: float = 0.0
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        af = gbatch["atom_feat"]
        x = self.atom_embs[0](af[:, 0])
        for ci in range(1, len(kit6.ATOM_CAT_DIMS)):
            x = x + self.atom_embs[ci](af[:, ci])
        x = self.atom_in_norm(x)
        e = self.edge_emb(gbatch["edge_feat"]) if gbatch["edge_feat"].numel() > 0 else x.new_zeros((0, x.shape[-1]))
        src, dst = gbatch["edge_src"], gbatch["edge_dst"]

        bsz, max_a = int(gbatch["M"]), int(gbatch["max_a"])
        mol_idx, local_pos = gbatch["mol_idx"], gbatch["local_pos"]
        a_valid = torch.zeros((bsz, max_a), dtype=torch.bool, device=x.device)
        a_valid[mol_idx, local_pos] = True
        atom_elem = torch.zeros((bsz, max_a), dtype=torch.long, device=x.device)
        atom_elem[mol_idx, local_pos] = af[:, 0]

        for li, layer in enumerate(self.gnn_layers):
            x = layer(x, src, dst, e, edge_drop=edge_drop if self.training else 0.0)
            if (li % 2) == 1:
                H_tmp = x.new_zeros((bsz, max_a, x.shape[-1]))
                H_tmp[mol_idx, local_pos] = x
                H_tmp = self.global_blocks[li // 2](H_tmp, a_valid)
                x = H_tmp[mol_idx, local_pos]

        x = self.atom_norm(x)
        H = x.new_zeros((bsz, max_a, x.shape[-1]))
        H[mol_idx, local_pos] = x

        adj = torch.zeros((bsz, max_a, max_a), dtype=torch.float32, device=x.device)
        if src.numel() > 0:
            adj[mol_idx[src], local_pos[src], local_pos[dst]] = 1.0

        av_f = a_valid.unsqueeze(-1).float()
        h_mean = (H * av_f).sum(dim=1) / av_f.sum(dim=1).clamp_min(1.0)
        h_max = H.masked_fill(~a_valid.unsqueeze(-1), -1e4).max(dim=1).values
        h_max = torch.where(a_valid.any(dim=1, keepdim=True), h_max, torch.zeros_like(h_max))
        g_mol = self.mol_proj(torch.cat([h_mean, h_max], dim=-1))
        return H, a_valid, g_mol, adj, atom_elem

    def encode_condition(
        self,
        adduct_id: torch.Tensor,
        ce_ev: torch.Tensor,
        ce_known: torch.Tensor,
        ce_is_stepped: torch.Tensor,
        ce_span: torch.Tensor,
        pol: torch.Tensor,
        is_inst_t: torch.Tensor,
        prec_mz: torch.Tensor,
    ) -> torch.Tensor:
        ce_n = (ce_ev.clamp(0.0, 100.0) / 100.0).unsqueeze(-1)
        ce_rbf = torch.exp(-0.5 * ((ce_n - self.ce_centers.unsqueeze(0)) / 0.10) ** 2) * ce_known.unsqueeze(-1)
        a_emb = self.adduct_emb(adduct_id.clamp(0, len(kit6.ADDUCTS_V4)))
        scalars = torch.stack([
            ce_known,
            ce_is_stepped,
            ce_span.clamp(0.0, 100.0) / 100.0,
            pol,
            is_inst_t,
            prec_mz / 1000.0,
        ], dim=-1)
        return self.cond_mlp(torch.cat([a_emb, ce_rbf, scalars], dim=-1))

    def predict_from_graph_tokens(
        self,
        H: torch.Tensor,
        a_valid: torch.Tensor,
        g_mol: torch.Tensor,
        adj: torch.Tensor,
        atom_elem: torch.Tensor,
        m_ret: torch.Tensor,
        frag_feat: torch.Tensor,     # (B, K, 13)
        frag_valid: torch.Tensor,    # (B, K)
        dag_b: torch.Tensor,         # (E,)
        dag_src: torch.Tensor,       # (E,)
        dag_dst: torch.Tensor,       # (E,)
        cond: torch.Tensor,          # (B, d)
        ch_active: torch.Tensor,     # (B, 40) bool
    ) -> torch.Tensor:
        B, K, A_m = m_ret.shape
        A_g = H.shape[1]
        d = H.shape[-1]
        if A_m > A_g:
            m_ret = m_ret[:, :, :A_g]
        elif A_m < A_g:
            m_ret = F.pad(m_ret, (0, A_g - A_m))

        av_f = a_valid.float().unsqueeze(1)
        m_ret = m_ret * av_f
        m_lost = (av_f - m_ret).clamp_min(0.0)

        frag_gate, elem_feat = compute_frag_channel_gate_v12_torch(m_ret, atom_elem, ch_active, self.rearr_req)

        w_ret = m_ret / m_ret.sum(dim=-1, keepdim=True).clamp_min(1.0)
        w_lost = m_lost / m_lost.sum(dim=-1, keepdim=True).clamp_min(1.0)
        u_ret = torch.bmm(w_ret.to(H.dtype), H)
        u_lost = torch.bmm(w_lost.to(H.dtype), H)

        ret_bnd_deg = m_ret * torch.bmm(m_lost, adj)
        lost_bnd_deg = m_lost * torch.bmm(m_ret, adj)
        n_broken = (ret_bnd_deg.sum(dim=-1, keepdim=True) / 4.0).clamp(0.0, 3.0)

        w_bnd_ret = ret_bnd_deg / ret_bnd_deg.sum(dim=-1, keepdim=True).clamp_min(1.0)
        w_bnd_lost = lost_bnd_deg / lost_bnd_deg.sum(dim=-1, keepdim=True).clamp_min(1.0)
        u_bnd_ret = torch.bmm(w_bnd_ret.to(H.dtype), H)
        u_bnd_lost = torch.bmm(w_bnd_lost.to(H.dtype), H)

        q_chg = self.chg_query(cond)
        chg_logit = ((H.float() * q_chg.float().unsqueeze(1)).sum(dim=-1) / math.sqrt(float(d))).clamp(-10.0, 10.0)
        ret_mask = m_ret > 0.5
        lost_mask = m_lost > 0.5
        ret_scores = chg_logit.unsqueeze(1).masked_fill(~ret_mask, -1e4)
        w_chg = torch.softmax(ret_scores, dim=-1) * m_ret
        w_chg = w_chg / w_chg.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        u_ret_chg = torch.bmm(w_chg.to(H.dtype), H)

        has_ret = ret_mask.any(dim=-1, keepdim=True)
        has_lost = lost_mask.any(dim=-1, keepdim=True)
        max_chg_ret = torch.where(has_ret, ret_scores.max(dim=-1, keepdim=True).values, chg_logit.new_zeros((B, K, 1)))
        lost_scores = chg_logit.unsqueeze(1).masked_fill(~lost_mask, -1e4)
        max_chg_lost = torch.where(has_lost, lost_scores.max(dim=-1, keepdim=True).values, max_chg_ret)
        chg_margin = ((max_chg_ret - max_chg_lost) / 5.0).clamp(-3.0, 3.0)
        max_chg_ret_s = (max_chg_ret / 5.0).clamp(-3.0, 3.0)

        g_exp = g_mol.unsqueeze(1).expand(B, K, -1)
        f_ext = torch.cat([
            frag_feat.to(H.dtype), elem_feat.to(H.dtype),
            n_broken.to(H.dtype), max_chg_ret_s.to(H.dtype), chg_margin.to(H.dtype),
        ], dim=-1)
        fh = self.frag_in(torch.cat([u_ret, u_ret_chg, u_lost, u_bnd_ret, u_bnd_lost, u_ret * u_lost, g_exp, f_ext], dim=-1))

        gamma = self.film_gamma(cond).unsqueeze(1)
        beta = self.film_beta(cond).unsqueeze(1)
        fh = (fh * (1.0 + 0.25 * torch.tanh(gamma)) + beta) * frag_valid.unsqueeze(-1).to(H.dtype)

        for blk in self.dag_blocks:
            fh = blk(fh, frag_valid, cond, dag_b, dag_src, dag_dst)

        logits = self.out_head(self.out_norm(fh)).float()
        pred_sqrt = F.softplus(logits - 1.5)
        mask = frag_valid.unsqueeze(-1) & frag_gate
        return pred_sqrt * mask.float()

    def forward(
        self,
        gbatch: dict,
        m_ret: torch.Tensor,
        frag_feat: torch.Tensor,
        frag_valid: torch.Tensor,
        dag_b: torch.Tensor,
        dag_src: torch.Tensor,
        dag_dst: torch.Tensor,
        adduct_id: torch.Tensor,
        ce_ev: torch.Tensor,
        ce_known: torch.Tensor,
        ce_is_stepped: torch.Tensor,
        ce_span: torch.Tensor,
        pol: torch.Tensor,
        is_inst_t: torch.Tensor,
        prec_mz: torch.Tensor,
        ch_active: torch.Tensor,
        edge_drop: float = 0.0,
    ) -> torch.Tensor:
        H, a_valid, g_mol, adj, atom_elem = self.encode_graphs(gbatch, edge_drop=edge_drop)
        cond = self.encode_condition(adduct_id, ce_ev, ce_known, ce_is_stepped, ce_span, pol, is_inst_t, prec_mz)
        return self.predict_from_graph_tokens(
            H, a_valid, g_mol, adj, atom_elem, m_ret, frag_feat, frag_valid,
            dag_b, dag_src, dag_dst, cond, ch_active,
        )


def coalesced_spectral_loss_v12(
    pred_sqrt: torch.Tensor,      # (B, K, 40)
    slot_in_range: torch.Tensor,  # (B, K, 40) bool
    slot_to_bin: torch.Tensor,    # (B, K, 40) long
    target_phys: torch.Tensor,    # (B, U_max)
    bin_mz: torch.Tensor,         # (B, U_max)
    bin_valid: torch.Tensor,      # (B, U_max) bool
    ent_weight: float = 0.30,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Multi-scale coalesced spectral loss: 0.25*cos05 + 0.25*cos075 + 0.20*cos10 + 0.30*JS_entropy."""
    B, U_max = target_phys.shape
    pred_int_slot = (pred_sqrt * pred_sqrt) * slot_in_range.float()
    pred_phys = pred_int_slot.new_zeros((B, U_max))
    pred_phys.scatter_add_(1, slot_to_bin.reshape(B, -1), pred_int_slot.reshape(B, -1))

    bm = bin_valid.float()
    pred_phys = pred_phys * bm
    y_phys = target_phys * bm
    has_sig = (y_phys.sum(dim=-1) >= 0.05).float()
    denom = has_sig.sum().clamp_min(1.0)

    p_dist = pred_phys / pred_phys.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    y_dist = y_phys / y_phys.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    p_sq = torch.sqrt(p_dist + 1e-10) * bm
    y_sq = torch.sqrt(y_dist.clamp_min(0.0) + 1e-12) * (y_dist > 0).float() * bm

    mz_s = bin_mz.clamp_min(40.0) / 100.0

    def _cos_loss(mp_pow: float) -> torch.Tensor:
        w = torch.pow(mz_s, 0.5 * mp_pow) * bm
        pw, yw = p_sq * w, y_sq * w
        c = (pw * yw).sum(dim=-1) / (pw.norm(dim=-1).clamp_min(1e-6) * yw.norm(dim=-1).clamp_min(1e-6))
        return ((1.0 - c) * has_sig).sum() / denom

    l_cos05 = _cos_loss(0.50)
    l_cos075 = _cos_loss(0.75)
    l_cos10 = _cos_loss(1.00)

    mid = 0.5 * (p_dist + y_dist)
    kl_p = (p_dist * (torch.log(p_dist.clamp_min(1e-9)) - torch.log(mid.clamp_min(1e-9)))).sum(dim=-1)
    kl_y = (y_dist * (torch.log(y_dist.clamp_min(1e-9)) - torch.log(mid.clamp_min(1e-9)))).sum(dim=-1)
    js_norm = 0.5 * (kl_p + kl_y) / math.log(2.0)
    l_ent = (js_norm * has_sig).sum() / denom

    if abs(ent_weight - 0.30) < 1e-6:
        loss = 0.25 * l_cos05 + 0.25 * l_cos075 + 0.20 * l_cos10 + 0.30 * l_ent
    else:
        rem = max(0.0, 1.0 - float(ent_weight))
        loss = rem * (0.25 / 0.70) * l_cos05 + rem * (0.25 / 0.70) * l_cos075 + rem * (0.20 / 0.70) * l_cos10 + float(ent_weight) * l_ent
    return loss, l_cos05, l_cos075, l_cos10, l_ent


if __name__ == "__main__":
    import comb_frag_gnn_kit as cfgnn

    net = GenFwdDAGV12()
    print(f"GenFwdDAGV12 params = {sum(p.numel() for p in net.parameters())/1e6:.3f}M")

    smis = [
        "COc1ccc(C2Oc3cc(O)cc(O)c3C(=O)C2O)cc1O",  # flavonoid (no N/S/P/Cl)
        "CN1CCC23C4Oc5c(O)ccc(c52)CC1C3C=CC4O",   # alkaloid (C, N, O)
        "CCCCCC",                                  # alkane (only C)
        "CC(=O)Oc1ccc(OS(=O)(=O)O)cc1Cl",          # sulfated chlorinated aromatic
    ]
    adds = ["[M+H]+", "[M+Na]+", "[M+NH4]+", "[M-H]-"]
    pols = [1, 1, 1, -1]
    precs = [319.08, 308.13, 104.14, 264.96]

    recs = [cfgnn.prepare_comb_dag_mol(s, max_atoms=96, max_frags=64) for s in smis]
    gs = [r["g"] for r in recs]
    gb = kit6.collate_graphs(gs, torch.device("cpu"))
    B = len(smis)
    K = max(r["F"] for r in recs)
    A = int(gb["max_a"])

    m_ret = torch.zeros((B, K, A), dtype=torch.float32)
    ff = torch.zeros((B, K, 13), dtype=torch.float32)
    fv = torch.zeros((B, K), dtype=torch.bool)
    s2b = torch.zeros((B, K, N_ION_CH), dtype=torch.long)
    sir = torch.zeros((B, K, N_ION_CH), dtype=torch.bool)
    db_l, ds_l, dd_l = [], [], []
    ch_act_list, fg_list, u_list, bmz_list, tgt_list = [], [], [], [], []

    _, _, _, _, atom_elem_t = net.encode_graphs(gb)
    for i, r in enumerate(recs):
        fn = r["F"]
        na = int(r.get("na", r["g"][0].shape[0]))
        n_lo = min(64, na)
        bits_lo = (np.uint64(1) << np.arange(n_lo, dtype=np.uint64))[None, :]
        mr = np.zeros((fn, A), dtype=np.float32)
        mr[:, :n_lo] = ((r["mlo"][:, None] & bits_lo) != 0).astype(np.float32)
        if na > 64:
            n_hi = na - 64
            bits_hi = (np.uint32(1) << np.arange(n_hi, dtype=np.uint32))[None, :]
            mr[:, 64:na] = ((r["mhi"][:, None] & bits_hi) != 0).astype(np.float32)
        m_ret[i, :fn, :A] = torch.from_numpy(mr)
        ff[i, :fn] = torch.from_numpy(r["ff13"])
        fv[i, :fn] = True
        if len(r["dag_src"]) > 0:
            db_l.append(torch.full((len(r["dag_src"]),), i, dtype=torch.long))
            ds_l.append(torch.from_numpy(r["dag_src"].astype(np.int64)))
            dd_l.append(torch.from_numpy(r["dag_dst"].astype(np.int64)))
        _, ca = get_ion_channel_offsets_v12(adds[i], pols[i])
        ch_act_list.append(ca)
        fg_np, _ = compute_frag_channel_gate_v12(mr, atom_elem_t[i].numpy(), ca)
        fg_list.append(fg_np)
        sb, sr, bmz, U = build_coalesced_bins_v12(r["mass"], fg_np, adds[i], pols[i], precs[i])
        s2b[i, :fn] = torch.from_numpy(sb)
        sir[i, :fn] = torch.from_numpy(sr)
        u_list.append(U)
        bmz_list.append(bmz)
        tp, _ = kit10.match_spectrum_to_coalesced_bins(bmz[:min(10, U)], np.ones(min(10, U)), precs[i], bmz) if U > 0 else (np.zeros(0, np.float32), 0.0)
        tgt_list.append(tp)

    # Verify exact physical gating
    assert not fg_list[0][:, 5:10].any(), "[M+H]+ must have adduct-retention ch 5..9 OFF"
    assert not fg_list[0][:, 14].any(), "Flavonoid has no N -> -NH3 (ch14) must be OFF"
    assert fg_list[1][:, 5:10].any(), "[M+Na]+ alkaloid must have adduct-retention ch 5..9 ON"
    assert fg_list[2][:, 5].any() and not fg_list[2][:, 6:10].any(), "[M+NH4]+ alkane: ch5 ON, O-dependent ch6..9 OFF"
    assert fg_list[3][0, 37] and fg_list[3][0, 39], "Sulfated chlorinated precursor must have -SO3 (37) and -HCl (39) ON"

    ch_act_t = torch.from_numpy(np.stack(ch_act_list, axis=0))
    fg_torch, _ = compute_frag_channel_gate_v12_torch(m_ret, atom_elem_t, ch_act_t, net.rearr_req)
    for i, r in enumerate(recs):
        fn = r["F"]
        assert np.array_equal(fg_torch[i, :fn].numpy(), fg_list[i]), f"NumPy vs Torch 40-ch gate mismatch at {i}"
    print("[TEST 1 PASS] 40-ch atom-gating physical checks & NumPy==Torch bit-exact parity OK!")

    dag_b = torch.cat(db_l) if db_l else torch.zeros(0, dtype=torch.long)
    dag_s = torch.cat(ds_l) if ds_l else torch.zeros(0, dtype=torch.long)
    dag_d = torch.cat(dd_l) if dd_l else torch.zeros(0, dtype=torch.long)
    U_max = max(max(u_list), 1)
    tgt_t = torch.zeros((B, U_max))
    bmz_t = torch.full((B, U_max), 100.0)
    bval_t = torch.zeros((B, U_max), dtype=torch.bool)
    for i, U in enumerate(u_list):
        if U > 0:
            tgt_t[i, :U] = torch.from_numpy(tgt_list[i])
            bmz_t[i, :U] = torch.from_numpy(bmz_list[i].astype(np.float32))
            bval_t[i, :U] = True

    pred = net(
        gb, m_ret, ff, fv, dag_b, dag_s, dag_d,
        torch.ones(B, dtype=torch.long),
        torch.full((B,), 40.0), torch.ones(B),
        torch.tensor([0.0, 1.0, 1.0, 0.0]), torch.tensor([0.0, 40.0, 40.0, 0.0]),
        torch.tensor([float(p) for p in pols]), torch.ones(B),
        torch.tensor(precs, dtype=torch.float32), ch_act_t,
    )
    assert (pred[0, :, 5:10] == 0).all() and (pred[0, :, 14] == 0).all(), "Gate not enforced in model output"
    loss, lc05, lc75, lc10, le = coalesced_spectral_loss_v12(pred, sir, s2b, tgt_t, bmz_t, bval_t)
    loss.backward()
    assert torch.isfinite(loss) and all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters())
    c05, c75, c10, es = score_forward_v12_multi_metric(
        recs[0]["mass"][:10] + PROTON, np.ones(10), precs[0], 1, "[M+H]+",
        recs[0]["mass"], fg_list[0], pred[0, :recs[0]["F"]].detach().numpy(),
    )
    assert 0.0 <= c75 <= 1.0 + 1e-9 and 0.0 <= es <= 1.0 + 1e-9
    print(f"[TEST 2 PASS] GenFwdDAGV12 forward+backward+scorer OK! loss={loss.item():.4f} metrics=({c05:.4f},{c75:.4f},{c10:.4f},{es:.4f})")
