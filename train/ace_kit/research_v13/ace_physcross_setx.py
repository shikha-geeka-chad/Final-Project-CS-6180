#!/usr/bin/env python3
"""Ace-PhysCross-SetX: Physics-Grounded Exact-Cleavage x Experimental-Peak Cross-Attention
& K-Isomer Differential Set Transformer (100% ZERO-FP, ~3.8M params / ~7.6 MB FP16/fold).

Bridges the #1 gap between:
  - Forward bond-cleavage simulators (FIORA v2: exact bitmask 1/2/3-bond cleavages + exact m/z)
  - Multi-spectrum K-isomer differential set reasoning (comparing ALL K isomers peak-by-peak
    simultaneously across all 1..M experimental spectra of a query molecule!).

Architecture:
  1. Uses frozen 0%-leak Fold-k FIORA-PosNeg v2 backbone to produce per-(cand, spec):
     - exact theoretical m/z (K, M), predicted ion probabilities (K, M), valid gate (K, M)
     - contextualized cleavage embeddings z_cleave (K, K_cl, 256) & global graph emb h_mol (K, 256)
     - physical cleavage features cleave_f (K, K_cl, 24)
  2. Vectorized GPU Exact-Mass Peak-by-Peak Alignment (+/-15 ppm / +/-0.015 Da) against top P=48
     experimental peaks, computing:
     - per-(cand, peak) match intensity, signed residual, log-ratio, exact ppm error,
       cleavage BDE cost, cleavage type (1-bond / 2-ring / 2-bridge / 3-bond), n_hits,
       and probability-weighted matched cleavage embedding z_peak_phys (K, P, 256).
     - WITHIN-POOL K-ISOMER PEAK DIFFERENTIAL FEATURES across all K candidates simultaneously:
       z-scored match, gap to max, structural explanation uniqueness, cleavage cost advantage,
       pool disagreement std, and pool explanation fraction!
     - Global per-(cand, spec) physical summary (16 features: cos, ent, neutral-loss cos,
       precursor match, observed explained frac, 1-bond explained frac, predicted false-positive
       unmatched mass, top-5 unmatched pred & top-5 unexplained obs peaks, etc.) + K-isomer z-scores!
  3. 2-Layer Within-Spectrum Peak Transformer + Learned Peak-Importance Attention Pooling.
  4. End-to-End Multi-Spectrum Quality-Gated Attention Pooling across S spectra (adduct/pol/CE/entropy).
  5. 2-Layer K-Isomer Differential Set Transformer across all K candidates -> final calibrated logits!
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path("/workspace/casmi26")
sys.path.insert(0, str(ROOT / "src" / "models"))
import train_fiora_posneg as _fp1

MAX_EXP_PEAKS = 64
N_CHANNELS = _fp1.N_CHANNELS  # 22


def forward_fiora_with_latents(model: _fp1.FioraPosNegModel, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Run exact FioraPosNegModel forward AND return contextualized z_cleave (B, K_cl, 256) & h_mol (B, 256)."""
    atom_z = batch["atom_z"]
    atom_f = batch["atom_f"]
    atom_mask = batch["atom_mask"]
    adj = batch["adj"]
    edge_f = batch["edge_f"]
    spd = batch["spd"]
    ad_id = batch["ad_id"]
    inst_id = batch["inst_id"]
    ce = batch["ce"]

    B, N = atom_z.shape
    K_cl = batch["cleave_mask"].shape[1]
    device = atom_z.device

    ce_rbf = torch.exp(-0.5 * ((ce.unsqueeze(-1) - model.ce_centers) / 8.0) ** 2)
    ce_sc = torch.stack([ce / 100.0, torch.log1p(ce.clamp(min=0.0)) / 5.0], dim=-1)
    mw_f = batch["exact_mw"].float()
    size_f = torch.stack([
        mw_f / 1000.0,
        torch.log1p(mw_f.clamp(min=1.0)) / 7.0,
        batch["n_atoms"] / 64.0,
        batch["n_rings"] / 8.0,
    ], dim=-1)
    pol_id = 1 - model.ad_is_neg[ad_id]
    cond_raw = torch.cat([
        model.ad_emb(ad_id),
        model.pol_emb(pol_id),
        model.inst_emb(inst_id),
        ce_rbf,
        ce_sc,
        size_f,
        batch["mol_elem"],
    ], dim=-1)
    cond = model.cond_enc(cond_raw)

    h = model.atom_enc(torch.cat([model.atom_z_emb(atom_z), atom_f], dim=-1))
    h = h * atom_mask.unsqueeze(-1).to(h.dtype)
    e = model.edge_enc(edge_f) * adj.unsqueeze(-1).to(h.dtype)

    eye = torch.eye(N, dtype=torch.bool, device=device).unsqueeze(0)
    adj_self = adj | (eye & atom_mask.unsqueeze(1))
    spd_b = model.spd_bias(spd.long()).permute(0, 3, 1, 2)
    spd_b = spd_b.masked_fill(~atom_mask.unsqueeze(1).unsqueeze(2), -1e4)

    stacked = []
    for idx_l, layer in enumerate(model.gnn_layers):
        h, e = layer(h, e, cond, adj_self, adj, atom_mask, spd_b if layer.with_global else None)
        if idx_l in model.stack_indices:
            stacked.append(h)

    h_node = model.layer_stack_proj(torch.cat(stacked, dim=-1)) * atom_mask.unsqueeze(-1).to(h.dtype)
    n_at_cnt = atom_mask.float().sum(dim=1, keepdim=True).clamp(min=1.0)
    h_mol = (h_node.float().sum(dim=1) / n_at_cnt).to(h_node.dtype)

    ret_m = batch["ret_mask"].bool()
    leave_m = atom_mask.unsqueeze(1) & (~ret_m)
    ret_mf = ret_m.to(h_node.dtype)
    leave_mf = leave_m.to(h_node.dtype)
    n_ret = ret_mf.sum(dim=-1, keepdim=True).clamp(min=1.0)
    n_leave = leave_mf.sum(dim=-1, keepdim=True).clamp(min=1.0)

    h_ret_mean = torch.bmm(ret_mf, h_node) / n_ret
    h_leave_mean = torch.bmm(leave_mf, h_node) / n_leave

    chg_in = torch.cat([h_node, cond.unsqueeze(1).expand(-1, N, -1)], dim=-1)
    a_chg = model.charge_scorer(chg_in).squeeze(-1).float()
    a_chg_ret = a_chg.unsqueeze(1).masked_fill(~ret_m, -1e4)
    a_chg_leave = a_chg.unsqueeze(1).masked_fill(~leave_m, -1e4)

    w_ret = F.softmax(a_chg_ret, dim=-1).masked_fill(~ret_m, 0.0).to(h_node.dtype)
    w_leave = F.softmax(a_chg_leave, dim=-1).masked_fill(~leave_m, 0.0).to(h_node.dtype)
    h_ret_chg = torch.bmm(w_ret, h_node)
    h_leave_chg = torch.bmm(w_leave, h_node)

    has_leave = leave_m.any(dim=-1)
    lse_ret = torch.logsumexp(a_chg_ret, dim=-1)
    lse_leave = torch.where(has_leave, torch.logsumexp(a_chg_leave, dim=-1), torch.zeros_like(lse_ret))
    chg_margin = ((lse_ret - lse_leave) / 5.0).clamp(-5.0, 5.0).unsqueeze(-1).to(h_node.dtype)

    ep = batch["cleave_ep"].long()
    b_idx = torch.arange(B, device=device).view(B, 1)
    ep_u1 = ep[:, :, 0].clamp(min=0)
    ep_v1 = ep[:, :, 1].clamp(min=0)
    ep_u2 = ep[:, :, 2].clamp(min=0)
    ep_v2 = ep[:, :, 3].clamp(min=0)
    has_ep1 = (ep[:, :, 0] >= 0).unsqueeze(-1).to(h_node.dtype)
    has_ep2 = (ep[:, :, 2] >= 0).unsqueeze(-1).to(h_node.dtype)

    h_ep_ret = 0.5 * (h_node[b_idx, ep_u1] * has_ep1 + h_node[b_idx, ep_u2] * has_ep2)
    h_ep_leave = 0.5 * (h_node[b_idx, ep_v1] * has_ep1 + h_node[b_idx, ep_v2] * has_ep2)
    e_cut = 0.5 * (e[b_idx, ep_u1, ep_v1] * has_ep1 + e[b_idx, ep_u2, ep_v2] * has_ep2)

    ev_feat = torch.cat([
        h_ret_mean, h_leave_mean, h_ret_chg, h_leave_chg,
        h_ep_ret, h_ep_leave, h_ep_ret - h_ep_leave, e_cut,
        h_mol.unsqueeze(1).expand(-1, K_cl, -1),
        cond.unsqueeze(1).expand(-1, K_cl, -1),
        batch["cleave_f"].to(h_node.dtype),
        chg_margin,
    ], dim=-1)
    z = model.event_enc(ev_feat)

    cmask = batch["cleave_mask"]
    c_bias = torch.zeros((B, 1, 1, K_cl), dtype=z.dtype, device=device).masked_fill(~cmask.view(B, 1, 1, K_cl), -1e4)
    for blk in model.comp_layers:
        z = blk(z, cond, c_bias)

    logits = model.out_head(z) + model.ad_chan_bias(ad_id).unsqueeze(1)
    pred_mz, valid_gate, prec_mz = model._compute_exact_mz_and_gate(
        batch["frag_mass"], batch["frag_elem"], batch["exact_mw"], ad_id, cmask
    )

    flat_logits = logits.float().flatten(1)
    flat_gate = valid_gate.flatten(1)
    flat_mz = pred_mz.flatten(1)
    flat_probs = F.softmax(flat_logits.masked_fill(~flat_gate, -1e9), dim=-1)
    flat_probs = flat_probs * flat_gate.float()
    flat_probs = flat_probs / flat_probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)

    return {
        "pred_mz": flat_mz,          # (B, K_cl*22) float32
        "pred_probs": flat_probs,    # (B, K_cl*22) float32
        "valid_gate": flat_gate,     # (B, K_cl*22) bool
        "prec_mz": prec_mz,          # (B,) float32
        "z_cleave": z.float(),       # (B, K_cl, 256) float32
        "h_mol": h_mol.float(),      # (B, 256) float32
        "cleave_f": batch["cleave_f"].float(),  # (B, K_cl, 24)
    }


@torch.no_grad()
def align_spectrum_candidates_gpu(
    pred_mz: torch.Tensor,       # (K, M) float32, M = K_cl * 22
    pred_p: torch.Tensor,        # (K, M) float32
    valid_p: torch.Tensor,       # (K, M) bool
    prec_mz: torch.Tensor,       # (K,) float32
    z_cleave: torch.Tensor,      # (K, K_cl, 256) float32
    cleave_f: torch.Tensor,      # (K, K_cl, 24) float32
    q_mz: torch.Tensor,          # (P,) float32 (padded with 0)
    q_int: torch.Tensor,         # (P,) float32 (normalized max=1, padded with 0)
    add_noise: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact GPU peak-by-peak physical alignment + K-isomer differential features for ONE spectrum across K candidates.

    Returns:
      peak_feats: (K, P, 28) float32  (obs peak + cand physical match + K-isomer differential features)
      peak_z:     (K, P, 256) float32 (probability-weighted matched cleavage embedding)
      peak_mask:  (P,) bool           (valid observed peaks)
      glob_feats: (K, 32) float32     (16 global physical match summaries + their 16 K-isomer z-scores!)
      base_hyb:   (K,) float32        (exact 0.5*cos + 0.5*ent baseline similarity)
    """
    K, M = pred_mz.shape
    K_cl = z_cleave.shape[1]
    P = q_mz.shape[0]
    device = pred_mz.device
    eps = 1e-8

    if add_noise:
        # Realistic out-of-sample prediction noise injection during training (zero leakage!)
        jitter = torch.exp(torch.randn_like(pred_p) * 0.20)
        drop_m = (torch.rand_like(pred_p) > 0.08).float()
        pred_p = pred_p * jitter * drop_m * valid_p.float()
        pred_p = pred_p / pred_p.sum(dim=-1, keepdim=True).clamp(min=1e-12)

    q_valid = (q_int > 0.0) & (q_mz > 0.0)  # (P,)
    q_int_sum = (q_int * q_valid.float()).sum().clamp(min=eps)
    q_prob = (q_int * q_valid.float()) / q_int_sum  # sum = 1
    q_sqrt_p = torch.sqrt(q_prob.clamp(min=0.0))

    # Exact +/-15 ppm / +/-0.015 Da match matrix between all (K, M) theoretical channels & (P,) obs peaks
    # Memory: K<=16, M<=4224, P<=48 -> 16*4224*48*4B = ~13 MB (super fast!)
    dm = pred_mz.unsqueeze(2) - q_mz.view(1, 1, P)  # (K, M, P)
    abs_dm = dm.abs()
    tol = torch.clamp(q_mz * 15e-6, min=0.015).view(1, 1, P)  # (1, 1, P)
    in_tol = (abs_dm <= tol) & valid_p.unsqueeze(2) & q_valid.view(1, 1, P)  # (K, M, P)
    in_tol_f = in_tol.float()

    # 1. Per-(cand, peak) matched predicted intensity & physical cleavage stats
    p_w = pred_p.unsqueeze(2) * in_tol_f  # (K, M, P)
    p_match = p_w.sum(dim=1)              # (K, P)
    sqrt_pm = torch.sqrt(p_match.clamp(min=0.0))
    n_hits = in_tol_f.sum(dim=1)          # (K, P)
    has_match = (n_hits > 0.5).float()    # (K, P)

    # Best signed ppm error among matching channels
    abs_dm_m = abs_dm.masked_fill(~in_tol, 1e9)
    best_abs, best_m_idx = abs_dm_m.min(dim=1)  # (K, P)
    signed_best = torch.gather(dm, 1, best_m_idx.unsqueeze(1)).squeeze(1)
    best_ppm = torch.where(has_match > 0.5, (signed_best / tol.squeeze(1)).clamp(-1.0, 1.0), torch.zeros_like(signed_best))

    # Cleavage-level features expanded to (K, M) -> match-pooled to (K, P)
    # cleave_f: [0..4]=ctype onehot (prec, 1b, 2ring, 2br, 3b), [5]=cost/6
    cl_cost = cleave_f[:, :, 5].unsqueeze(-1).expand(-1, -1, N_CHANNELS).reshape(K, M)  # (K, M)
    cl_type = cleave_f[:, :, :5].unsqueeze(2).expand(-1, -1, N_CHANNELS, -1).reshape(K, M, 5)  # (K, M, 5)

    cost_m = cl_cost.unsqueeze(2).masked_fill(~in_tol, 3.0)
    min_cost = cost_m.min(dim=1).values  # (K, P) in [0..3], 3.0 if unmatched
    min_cost = torch.where(has_match > 0.5, min_cost, torch.full_like(min_cost, 2.5))

    # Probability-weighted cleavage type fractions & matched cleavage embedding z_peak_phys (K, P, 256)
    # Reshape p_w (K, K_cl, 22, P) -> sum over 22 channels -> w_cl (K, K_cl, P)
    w_cl = p_w.view(K, K_cl, N_CHANNELS, P).sum(dim=2)  # (K, K_cl, P)
    # Also fallback to uniform over matching cleavages if p_match ~ 0
    h_cl = in_tol_f.view(K, K_cl, N_CHANNELS, P).sum(dim=2)  # (K, K_cl, P)
    w_cl_norm = torch.where(
        w_cl.sum(dim=1, keepdim=True) > 1e-7,
        w_cl / w_cl.sum(dim=1, keepdim=True).clamp(min=1e-9),
        h_cl / h_cl.sum(dim=1, keepdim=True).clamp(min=1.0),
    )  # (K, K_cl, P)
    peak_z = torch.bmm(w_cl_norm.transpose(1, 2), z_cleave) * has_match.unsqueeze(-1)  # (K, P, 256)

    # Best cleavage type flags (any matching 1-bond, 2-ring, 2-bridge, 3-bond, precursor)
    ctype_hit = (torch.bmm(w_cl_norm.transpose(1, 2), cleave_f[:, :, :5]) * has_match.unsqueeze(-1))  # (K, P, 5)

    # 2. Exact baseline cos_sim & ent_sim (matching exact_mass_coalesce_and_sim!)
    # Check which predicted channels matched ANY observed peak
    m_matched_any = in_tol.any(dim=2)  # (K, M)
    u_unmatched = valid_p & (~m_matched_any)
    p_unm = pred_p * u_unmatched.float()

    q_mz_e = q_mz.unsqueeze(0)  # (1, P)
    q_i_pos = q_int.unsqueeze(0).clamp(min=0.0) * q_valid.float().unsqueeze(0)
    dot = (q_mz_e * torch.sqrt(p_match.clamp(min=0.0) * q_i_pos + 1e-16) * q_valid.float().unsqueeze(0)).sum(dim=1)
    p_nsq = (q_mz_e * p_match).sum(dim=1) + (pred_mz * p_unm).sum(dim=1)
    t_nsq = (q_mz_e * q_i_pos).sum(dim=1)
    cos_sim = (dot / (torch.sqrt(p_nsq.clamp(min=eps) * t_nsq.clamp(min=eps)) + eps)).clamp(0.0, 1.0)

    # Exact spectral entropy similarity (POWER=0.5)
    t_pow = torch.sqrt(q_i_pos + 1e-16) * q_valid.float().unsqueeze(0)
    qt = t_pow / t_pow.sum(dim=1, keepdim=True).clamp(min=eps)
    pm_pow = torch.sqrt(p_match.clamp(min=0.0) + 1e-16) * (p_match > 0.0).float()
    pu_pow = torch.sqrt(p_unm.clamp(min=0.0) + 1e-16) * u_unmatched.float()
    p_pow_sum = (pm_pow.sum(dim=1, keepdim=True) + pu_pow.sum(dim=1, keepdim=True)).clamp(min=eps)
    qpm = pm_pow / p_pow_sum
    qpu = pu_pow / p_pow_sum
    h_t = -(qt * torch.log(qt.clamp(min=1e-12))).sum(dim=1)
    h_p = -(qpm * torch.log(qpm.clamp(min=1e-12))).sum(dim=1) - (qpu * torch.log(qpu.clamp(min=1e-12))).sum(dim=1)
    mix_m = 0.5 * (qpm + qt)
    mix_u = 0.5 * qpu
    h_mix = -(mix_m * torch.log(mix_m.clamp(min=1e-12))).sum(dim=1) - (mix_u * torch.log(mix_u.clamp(min=1e-12))).sum(dim=1)
    ent_sim = (1.0 - (2.0 * h_mix - h_p - h_t) / math.log(4.0)).clamp(0.0, 1.0)
    base_hyb = 0.5 * cos_sim + 0.5 * ent_sim

    # 3. Neutral-loss cosine (prec - mz)
    q_nl = (prec_mz.mean() - q_mz).clamp(min=0.0)
    q_nl_v = q_valid & (q_nl > 2.0) & (q_mz > 40.0)
    p_nl = (prec_mz.unsqueeze(1) - pred_mz).clamp(min=0.0)
    nl_tol = torch.clamp(q_nl * 20e-6, min=0.015).view(1, 1, P)
    nl_in = ((p_nl.unsqueeze(2) - q_nl.view(1, 1, P)).abs() <= nl_tol) & valid_p.unsqueeze(2) & q_nl_v.view(1, 1, P)
    p_nl_m = (pred_p.unsqueeze(2) * nl_in.float()).sum(dim=1)
    nl_dot = (torch.sqrt(p_nl_m * q_i_pos + 1e-16) * q_nl_v.float().unsqueeze(0)).sum(dim=1)
    nl_t_n = (q_i_pos * q_nl_v.float().unsqueeze(0)).sum(dim=1).clamp(min=eps)
    nl_p_n = (pred_p * (valid_p & (p_nl > 2.0)).float()).sum(dim=1).clamp(min=eps)
    nl_cos = (nl_dot / (torch.sqrt(nl_t_n * nl_p_n) + eps)).clamp(0.0, 1.0)

    # 4. Global 16 physical match summary features per candidate
    obs_expl_frac = (q_prob.unsqueeze(0) * has_match).sum(dim=1)
    obs_1b_expl_frac = (q_prob.unsqueeze(0) * ctype_hit[:, :, 1]).sum(dim=1)
    pred_unm_mass = p_unm.sum(dim=1)
    top5_unm_pred = torch.topk(p_unm, k=min(5, M), dim=1).values.sum(dim=1)
    # Top-5 observed peaks unexplained (q_mz/q_int are sorted descending by intensity!)
    top5_m = q_valid[:5].float().unsqueeze(0)
    top5_obs_unexpl = ((1.0 - has_match[:, :5]) * q_prob[:5].unsqueeze(0) * top5_m).sum(dim=1)
    n_obs_matched_frac = (has_match * q_valid.float().unsqueeze(0)).sum(dim=1) / q_valid.float().sum().clamp(min=1.0)
    w_ppm_mae = (best_ppm.abs() * q_prob.unsqueeze(0) * has_match).sum(dim=1) / obs_expl_frac.clamp(min=1e-4)
    mean_m_cost = (min_cost * q_prob.unsqueeze(0) * has_match).sum(dim=1) / obs_expl_frac.clamp(min=1e-4)
    p_prec_f = (pred_p * ((pred_mz - prec_mz.unsqueeze(1)).abs() <= 0.05).float() * valid_p.float()).sum(dim=1)
    q_prec_f = (q_prob * ((q_mz - prec_mz.mean()).abs() <= 0.05).float()).sum().expand(K)
    prec_diff = (p_prec_f - q_prec_f).abs()
    spec_ent_sc = (-(q_prob * torch.log(q_prob.clamp(min=1e-12))) * q_valid.float()).sum().expand(K) / 4.0
    n_pk_sc = (torch.log1p(q_valid.float().sum()) / 4.0).expand(K)

    # Cosine on sqrt(q_prob) vs sqrt(p_match) WITHOUT m/z weighting (complementary low-mass diagnostic!)
    sq_dot = (sqrt_pm * q_sqrt_p.unsqueeze(0) * q_valid.float().unsqueeze(0)).sum(dim=1)
    sq_pn = p_match.sum(dim=1) + p_unm.sum(dim=1)
    unw_cos = (sq_dot / torch.sqrt(sq_pn.clamp(min=eps))).clamp(0.0, 1.0)

    g16 = torch.stack([
        cos_sim, ent_sim, base_hyb, nl_cos, unw_cos,
        obs_expl_frac, obs_1b_expl_frac, pred_unm_mass, top5_unm_pred,
        top5_obs_unexpl, n_obs_matched_frac, w_ppm_mae, mean_m_cost,
        prec_diff, spec_ent_sc, n_pk_sc,
    ], dim=-1)  # (K, 16)

    # K-isomer z-scores of all 16 global summaries (strictly permutation-equivariant across K!)
    if K >= 2:
        g_mu = g16.mean(dim=0, keepdim=True)
        g_sd = g16.std(dim=0, keepdim=True, unbiased=False).clamp(min=1e-4)
        g16_z = ((g16 - g_mu) / g_sd).clamp(-5.0, 5.0)
    else:
        g16_z = torch.zeros_like(g16)
    glob_feats = torch.cat([g16, g16_z], dim=-1)  # (K, 32)

    # 5. Per-(cand, peak) 28-dim features:
    #    - 6 obs peak features: mz/500, nl/500, mz/prec, q_sqrt_p, log1p(q_int*100)/5, is_prec_peak
    #    - 16 cand match features: sqrt_pm, signed_resid, log_ratio, has_match, best_ppm, abs_ppm,
    #                              min_cost, log1p(n_hits)/3, ctype_hit(5), p_match, q_prob*has_match, sqrt_pm*q_sqrt_p
    #    - 6 K-isomer PEAK-BY-PEAK differential features:
    #        p_match_z, p_match_diff_max, has_match_diff, cost_adv, pool_disagree_std, pool_explain_frac
    pmz_mean = prec_mz.mean().clamp(min=50.0)
    obs_6 = torch.stack([
        q_mz / 500.0,
        q_nl / 500.0,
        (q_mz / pmz_mean).clamp(0.0, 1.2),
        q_sqrt_p,
        torch.log1p(q_int.clamp(min=0.0) * 100.0) / 5.0,
        ((q_mz - pmz_mean).abs() <= 0.05).float(),
    ], dim=-1).unsqueeze(0).expand(K, -1, -1)  # (K, P, 6)

    signed_resid = q_sqrt_p.unsqueeze(0) - sqrt_pm
    log_ratio = torch.log((p_match + 1e-4) / (q_prob.unsqueeze(0) + 1e-4)).clamp(-6.0, 6.0) / 6.0
    cand_16 = torch.cat([
        torch.stack([
            sqrt_pm,
            signed_resid,
            log_ratio,
            has_match,
            best_ppm,
            best_ppm.abs(),
            min_cost / 2.5,
            torch.log1p(n_hits) / 3.0,
            p_match,
            q_prob.unsqueeze(0) * has_match,
            sqrt_pm * q_sqrt_p.unsqueeze(0),
        ], dim=-1),
        ctype_hit,
    ], dim=-1)  # (K, P, 16)

    if K >= 2:
        pm_mu = sqrt_pm.mean(dim=0, keepdim=True)
        pm_sd = sqrt_pm.std(dim=0, keepdim=True, unbiased=False)
        pm_z = ((sqrt_pm - pm_mu) / pm_sd.clamp(min=1e-3)).clamp(-5.0, 5.0)
        pm_dmax = sqrt_pm - sqrt_pm.max(dim=0, keepdim=True).values
        hm_mu = has_match.mean(dim=0, keepdim=True)
        hm_diff = has_match - hm_mu
        cost_adv = (min_cost.mean(dim=0, keepdim=True) - min_cost) / 2.5
        pool_std = pm_sd.expand(K, -1) * 5.0
        pool_hm = hm_mu.expand(K, -1)
    else:
        pm_z = pm_dmax = hm_diff = cost_adv = pool_std = pool_hm = torch.zeros_like(sqrt_pm)

    diff_6 = torch.stack([pm_z, pm_dmax, hm_diff, cost_adv, pool_std, pool_hm], dim=-1)  # (K, P, 6)
    peak_feats = torch.cat([obs_6, cand_16, diff_6], dim=-1) * q_valid.float().view(1, P, 1)  # (K, P, 28)

    return peak_feats, peak_z, q_valid, glob_feats, base_hyb


class SetAttnBlock(nn.Module):
    """Pre-LN Multi-Head Self-Attention + SwiGLU-style GELU FFN (permutation-equivariant)."""

    def __init__(self, d: int, n_heads: int = 6, dropout: float = 0.12):
        super().__init__()
        self.n_heads = n_heads
        self.hd = d // n_heads
        self.norm1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.o_proj = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(
            nn.Linear(d, d * 3),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d * 3, d),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        # x: (B, L, D), mask: (B, L) bool (True = valid)
        B, L, D = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(B, L, 3, self.n_heads, self.hd).unbind(dim=2)
        attn_bias = None
        if mask is not None:
            attn_bias = torch.zeros((B, 1, 1, L), dtype=q.dtype, device=x.device).masked_fill(~mask.view(B, 1, 1, L), -1e4)
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
            attn_mask=attn_bias, dropout_p=self.drop.p if self.training else 0.0,
        )
        x = x + self.drop(self.o_proj(out.transpose(1, 2).contiguous().view(B, L, D)))
        x = x + self.ffn(self.norm2(x))
        if mask is not None:
            x = x * mask.unsqueeze(-1).to(x.dtype)
        return x


class AcePhysCrossSetX(nn.Module):
    """Physics-Aligned Peak-by-Peak Cross-Attention + Multi-Spectrum + K-Isomer Set Transformer."""

    def __init__(self, d_model: int = 192, n_heads: int = 6, dropout: float = 0.15):
        super().__init__()
        self.cfg = dict(d_model=d_model, n_heads=n_heads, dropout=dropout)
        self.d_model = d_model

        # Spectrum condition embedding (adduct, pol, inst, CE)
        self.ad_emb = nn.Embedding(len(_fp1.ADDUCT_LIST), 16)
        self.pol_emb = nn.Embedding(2, 8)
        self.inst_emb = nn.Embedding(2, 8)
        self.cond_proj = nn.Sequential(nn.Linear(16 + 8 + 8 + 2, 64), nn.LayerNorm(64), nn.GELU())

        # Peak token encoder: peak_feats(28) + proj(peak_z: 256 -> 96) + cond(64) -> d_model
        self.z_peak_proj = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 96), nn.GELU())
        self.peak_in = nn.Sequential(
            nn.Linear(28 + 96 + 64, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

        # 2-layer Within-Spectrum Peak Transformer + learned peak-importance pooling
        self.peak_blocks = nn.ModuleList([SetAttnBlock(d_model, n_heads=n_heads, dropout=dropout) for _ in range(2)])
        self.peak_pool_attn = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1))

        # Per-(cand, spec) fusion: [peak_pool(D), peak_max(D), glob_feats(32), cond(64)] -> D
        self.spec_fuse = nn.Sequential(
            nn.Linear(d_model * 2 + 32 + 64, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        # Auxiliary single-spectrum ranking head (provides strong supervision for every spectrum!)
        self.spec_score_head = nn.Linear(d_model, 1)

        # Multi-spectrum quality-gated attention pooling across S spectra per molecule
        self.spec_gate = nn.Sequential(
            nn.LayerNorm(d_model + 64 + 4),
            nn.Linear(d_model + 64 + 4, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

        # Molecule graph differential context: [h_mol - mean_K(h_mol)] (256 -> 64)
        self.hmol_proj = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 64), nn.GELU())

        # Final candidate pre-set projection: [v_spec_pool(D), v_spec_max(D), h_mol_diff(64), glob_mean(32)] -> D
        self.cand_in = nn.Sequential(
            nn.Linear(d_model * 2 + 64 + 32, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # 2-layer K-Isomer Differential Set Transformer across all K candidates!
        self.set_blocks = nn.ModuleList([SetAttnBlock(d_model, n_heads=n_heads, dropout=dropout) for _ in range(2)])
        self.out_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )
        # Learnable residual blend on base_hyb_z (initialized gently at 1.0, dropped 30% during training!)
        self.base_alpha = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))

    def forward_one_query(
        self,
        spec_list: list[dict[str, torch.Tensor]],  # S items, each has peak_feats(K,P,28), peak_z(K,P,256), peak_mask(P,), glob_feats(K,32), base_hyb(K,), ad_id, pol_id, inst_id, ce
        h_mol: torch.Tensor,                       # (K, 256)
        shortcut_drop: bool = False,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Score K candidates jointly across S experimental spectra for one query molecule."""
        K = h_mol.shape[0]
        device = h_mol.device

        spec_embs = []
        spec_gates = []
        spec_logits = []
        base_hybs = []
        glob_list = []

        for sp in spec_list:
            pf = sp["peak_feats"]   # (K, P, 28)
            pz = sp["peak_z"]       # (K, P, 256)
            pm = sp["peak_mask"]    # (P,)
            gf = sp["glob_feats"]   # (K, 32)
            bh = sp["base_hyb"]     # (K,)
            P = pf.shape[1]

            ad_e = self.ad_emb(sp["ad_id"])
            po_e = self.pol_emb(sp["pol_id"])
            in_e = self.inst_emb(sp["inst_id"])
            ce_v = sp["ce"]
            ce_f = torch.stack([ce_v / 100.0, torch.log1p(ce_v.clamp(min=0.0)) / 5.0])
            c64 = self.cond_proj(torch.cat([ad_e, po_e, in_e, ce_f], dim=-1))  # (64,)

            z96 = self.z_peak_proj(pz)  # (K, P, 96)
            x = self.peak_in(torch.cat([pf, z96, c64.view(1, 1, 64).expand(K, P, -1)], dim=-1))  # (K, P, D)
            pm_k = pm.unsqueeze(0).expand(K, -1)
            for blk in self.peak_blocks:
                x = blk(x, mask=pm_k)

            # Learned peak-importance attention pooling + masked max pooling
            a_log = self.peak_pool_attn(x).squeeze(-1).masked_fill(~pm_k, -1e4)  # (K, P)
            a_w = F.softmax(a_log, dim=-1).masked_fill(~pm_k, 0.0)
            x_att = torch.bmm(a_w.unsqueeze(1), x).squeeze(1)  # (K, D)
            x_max = x.masked_fill(~pm_k.unsqueeze(-1), -1e4).max(dim=1).values
            x_max = torch.where(pm.any(), x_max, torch.zeros_like(x_max))

            u = self.spec_fuse(torch.cat([x_att, x_max, gf, c64.unsqueeze(0).expand(K, -1)], dim=-1))  # (K, D)
            spec_embs.append(u)
            spec_logits.append(self.spec_score_head(u).squeeze(-1))  # (K,)
            base_hybs.append(bh)
            glob_list.append(gf)

            # Spectrum quality gate (uses pool-mean u + condition + spectrum informativeness stats)
            sp_stat = torch.stack([
                gf[:, 14].mean(),  # spec_ent_sc
                gf[:, 15].mean(),  # n_pk_sc
                bh.std(unbiased=False) * 5.0 if K >= 2 else torch.zeros((), device=device),
                bh.max(),
            ])
            spec_gates.append(self.spec_gate(torch.cat([u.mean(dim=0), c64, sp_stat], dim=-1)).squeeze(-1))

        # Pool across S spectra via quality-gated softmax attention + max
        U = torch.stack(spec_embs, dim=1)  # (K, S, D)
        G_raw = torch.stack(spec_gates, dim=0)  # (S,)
        G_w = F.softmax(G_raw, dim=0)  # (S,)
        v_att = (U * G_w.view(1, -1, 1)).sum(dim=1)  # (K, D)
        v_max = U.max(dim=1).values                  # (K, D)
        g_mean = torch.stack(glob_list, dim=1).mean(dim=1)  # (K, 32)

        # Molecule graph differential context
        h_diff = self.hmol_proj(h_mol - h_mol.mean(dim=0, keepdim=True)) if K >= 2 else self.hmol_proj(h_mol * 0.0)

        # 2-Layer K-Isomer Differential Set Transformer across all K candidates!
        c_tok = self.cand_in(torch.cat([v_att, v_max, h_diff, g_mean], dim=-1)).unsqueeze(0)  # (1, K, D)
        for sblk in self.set_blocks:
            c_tok = sblk(c_tok, mask=None)
        delta_s = self.out_head(c_tok).squeeze(0).squeeze(-1)  # (K,)

        # Residual over FIORA v2 base_hyb z-score (with shortcut dropout during training!)
        bh_mean = torch.stack(base_hybs, dim=0).mean(dim=0)  # (K,)
        if K >= 2:
            bh_z = (bh_mean - bh_mean.mean()) / bh_mean.std(unbiased=False).clamp(min=1e-4)
        else:
            bh_z = torch.zeros_like(bh_mean)

        if shortcut_drop:
            final_s = delta_s
        else:
            final_s = self.base_alpha.clamp(0.0, 3.0) * bh_z + delta_s

        return final_s, spec_logits
