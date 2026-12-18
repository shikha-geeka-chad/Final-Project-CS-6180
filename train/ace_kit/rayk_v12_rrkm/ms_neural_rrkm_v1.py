#!/usr/bin/env python3
"""NeuralRRKM-V1: Differentiable RRKM Kinetic Cascade on the Combinatorial Fragmentation DAG.

Physical inductive biases (100% generative, zero decoy bias):
  1. CE-independent molecular electronic encoder (6-layer GINE + 3-block Global Transformer)
     producing atom embeddings H, per-atom proton-affinity / acidity proxy `pa_atom`,
     and per-atom cleavage-site stabilization `stab_atom`.
  2. Exact broken-bond cleavage-site encoder for every DAG edge u -> v using matrix
     linearity `M_adj = m_ret @ adj` (identifying exact cleaved atoms on both retained
     and lost sides without materializing O(E * A^2) tensors) + Stevenson's rule
     charge-retention driving force `delta_pa = PA(v) - PA(u \\ v)`.
  3. Differentiable 5-step RRKM Markov kinetic cascade on the acyclic containment DAG
     with exact ion-flux conservation (`sum_u obs_pop[u] == 1.0`), RRKM degrees-of-freedom
     kinetic shift `T_eff(u, CE) ~ CE / N_atoms(u)^0.65`, and 3-point thermal quadrature
     over `[CE - 0.5*span, CE, CE + 0.5*span]` for stepped collision-energy spectra.
  4. 40 atom-gated physical ion & neutral-loss channels with response calibration.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
ROOT = THIS_DIR.parent
for _p in (str(THIS_DIR), str(ROOT / "src"), str(ROOT / "data/external_scorers/jnliang/v10")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ms_gen_fwd_dag_v12 as v12  # noqa: E402
import v6_phys_kit as kit6  # noqa: E402
import v10_fwdfrag_kit as kit10  # noqa: E402


DEFAULT_RRKM_CFG = {
    "d_model": 320,
    "gnn_layers": 6,
    "dag_layers": 2,
    "n_heads": 8,
    "d_bond": 64,
    "cascade_steps": 5,
    "dropout": 0.10,
    "ff_dim": 13,
}


class NeuralRRKMV1(nn.Module):
    """Differentiable RRKM kinetic cascade forward fragmenter with 40 atom-gated channels."""

    def __init__(self, cfg: dict | None = None):
        super().__init__()
        c = dict(DEFAULT_RRKM_CFG)
        if cfg:
            c.update(cfg)
        self.cfg = c
        d = int(c["d_model"])
        d_bond = int(c["d_bond"])
        n_heads = int(c["n_heads"])
        dropout = float(c["dropout"])
        ff_dim = int(c["ff_dim"])
        gnn_layers = int(c["gnn_layers"])
        dag_layers = int(c["dag_layers"])
        self.cascade_steps = int(c["cascade_steps"])

        # Atom & bond embeddings (same vocabulary as v6_phys_kit)
        self.atom_embs = nn.ModuleList([nn.Embedding(dim, d) for dim in kit6.ATOM_CAT_DIMS])
        self.atom_in_norm = nn.LayerNorm(d)
        self.edge_emb = nn.Embedding(kit6.EDGE_CAT_DIM, d)

        self.gnn_layers = nn.ModuleList([kit6.GINEBlock(d, dropout=dropout) for _ in range(gnn_layers)])
        self.global_blocks = nn.ModuleList([kit10.GlobalAtomAttnBlock(d, n_heads, dropout) for _ in range(gnn_layers // 2)])
        self.atom_norm = nn.LayerNorm(d)
        self.mol_proj = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.LayerNorm(d))

        # Chemical (CE-independent) and full (CE-dependent) condition encoders
        self.adduct_emb = nn.Embedding(len(kit6.ADDUCTS_V4) + 1, 48)
        self.register_buffer("ce_centers", torch.linspace(0.0, 1.0, 16))
        self.chem_cond_mlp = nn.Sequential(
            nn.Linear(48 + 3, d),
            nn.GELU(),
            nn.Linear(d, d),
            nn.LayerNorm(d),
        )
        self.full_cond_mlp = nn.Sequential(
            nn.Linear(48 + 16 + 6, d),
            nn.GELU(),
            nn.Linear(d, d),
            nn.LayerNorm(d),
        )

        # Intrinsic per-atom thermochemical heads (conditioned on cond_chem)
        self.pa_query = nn.Linear(d, d)
        self.pa_atom_head = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        self.stab_atom_head = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        self.bond_proj = nn.Sequential(nn.Linear(d, d_bond), nn.LayerNorm(d_bond))

        # Intrinsic per-fragment node encoder (5*d pools + g_mol + 8 elem + ff13 + 5 thermo scalars)
        node_in_dim = 6 * d + 8 + ff_dim + 5
        self.node_proj = nn.Sequential(
            nn.Linear(node_in_dim, d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d, d),
            nn.LayerNorm(d),
        )
        self.dag_blocks = nn.ModuleList([v12.DAGBidirectionalBlock(d, n_heads, dropout) for _ in range(dag_layers)])
        self.node_norm = nn.LayerNorm(d)

        # Edge kinetics MLP: [x_u, x_v, x_u - x_v, h_step_ret, h_step_lost, h_step_neu, 4 scalars] -> (raw_ea, log_A)
        edge_in_dim = 3 * d + 3 * d_bond + 4
        self.edge_mlp = nn.Sequential(
            nn.Linear(edge_in_dim, d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 2),
        )

        # Node survival MLP: X_node -> (s_base, raw_s_slope)
        self.surv_mlp = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 2),
        )

        # RRKM temperature parameters (strictly positive via softplus) + adduct/pol modulation
        self.log_t0 = nn.Parameter(torch.tensor(0.20, dtype=torch.float32))
        self.log_t1 = nn.Parameter(torch.tensor(-0.50, dtype=torch.float32))
        self.alpha_pa = nn.Parameter(torch.tensor(0.35, dtype=torch.float32))
        self.t_mod_head = nn.Sequential(nn.Linear(d, d // 4), nn.GELU(), nn.Linear(d // 4, 1))

        # 40-channel atom-gated distribution + response calibration (conditioned on full CE cond)
        self.ch_head = nn.Sequential(
            nn.Linear(2 * d, d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d, v12.N_ION_CH),
        )
        self.resp_head = nn.Sequential(
            nn.Linear(2 * d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, v12.N_ION_CH),
        )

        self.register_buffer("rearr_req", torch.from_numpy(v12.REARR_REQ_NP.copy()))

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

    def encode_chem_condition(
        self,
        adduct_id: torch.Tensor,
        pol: torch.Tensor,
        is_inst_t: torch.Tensor,
        prec_mz: torch.Tensor,
    ) -> torch.Tensor:
        a_emb = self.adduct_emb(adduct_id.clamp(0, len(kit6.ADDUCTS_V4)))
        scalars = torch.stack([pol, is_inst_t, prec_mz / 1000.0], dim=-1)
        return self.chem_cond_mlp(torch.cat([a_emb, scalars], dim=-1))

    def encode_full_condition(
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
        return self.full_cond_mlp(torch.cat([a_emb, ce_rbf, scalars], dim=-1))

    def _run_rrkm_cascade(
        self,
        ce_vec: torch.Tensor,       # (B,) fp32
        na_u: torch.Tensor,         # (B, K) fp32
        frag_valid: torch.Tensor,   # (B, K) bool
        dag_b: torch.Tensor,        # (E,) long
        dag_src: torch.Tensor,      # (E,) long
        dag_dst: torch.Tensor,      # (E,) long
        E_a: torch.Tensor,          # (E,) fp32
        log_A: torch.Tensor,        # (E,) fp32
        delta_pa: torch.Tensor,     # (E,) fp32
        s_base: torch.Tensor,       # (B, K) fp32
        s_slope: torch.Tensor,      # (B, K) fp32
        t_mod: torch.Tensor,        # (B,) fp32
    ) -> torch.Tensor:
        """Exact ion-conserving 5-step Markov RRKM kinetic cascade in strict float32."""
        B, K = na_u.shape
        N = B * K
        device = na_u.device

        # RRKM kinetic shift: T_eff scales with CE / N_atoms^0.65
        t0 = F.softplus(self.log_t0.float()) + 0.05
        t1 = F.softplus(self.log_t1.float())
        ce_scaled = ce_vec.float().clamp(1.0, 120.0).unsqueeze(1) / (na_u.float().clamp_min(1.0) ** 0.65)
        T_eff = ((t0 + t1 * ce_scaled) * t_mod.float().unsqueeze(1)).clamp_min(0.10)  # (B, K)

        s_logit = (s_base.float() - s_slope.float() * T_eff).clamp(-20.0, 20.0)
        s_flat = s_logit.reshape(N)

        E = dag_b.numel()
        if E == 0:
            obs = torch.zeros((B, K), dtype=torch.float32, device=device)
            obs[:, 0] = 1.0
            return obs

        src_flat = dag_b * K + dag_src
        dst_flat = dag_b * K + dag_dst
        T_src = T_eff[dag_b, dag_src]
        k_logit = (log_A.float() - E_a.float() / T_src + self.alpha_pa.float() * delta_pa.float()).clamp(-20.0, 20.0)
        # Mask invalid destination nodes just in case
        dst_ok = frag_valid[dag_b, dag_dst]
        k_logit = k_logit.masked_fill(~dst_ok, -30.0)

        # Numerically stable segment-softmax per parent node u over {survive(u)} U {u -> v}
        max_logit = s_flat.clone()
        max_logit.scatter_reduce_(0, src_flat, k_logit, reduce="amax", include_self=True)

        exp_surv = torch.exp((s_flat - max_logit).clamp(-30.0, 0.0))
        exp_edge = torch.exp((k_logit - max_logit[src_flat]).clamp(-30.0, 0.0)) * dst_ok.float()

        denom = exp_surv.clone().index_add_(0, src_flat, exp_edge).clamp_min(1e-12)
        P_surv = exp_surv / denom
        P_edge = exp_edge / denom[src_flat]

        # 5-step Markov cascade starting from 100% population at precursor root (index 0)
        active = torch.zeros(N, dtype=torch.float32, device=device)
        active[0::K] = 1.0
        obs = torch.zeros(N, dtype=torch.float32, device=device)
        for _ in range(self.cascade_steps):
            obs = obs + active * P_surv
            nxt = torch.zeros(N, dtype=torch.float32, device=device)
            nxt.index_add_(0, dst_flat, active[src_flat] * P_edge)
            active = nxt
        obs = obs + active
        return obs.view(B, K)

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
        cond_chem: torch.Tensor,     # (B, d)
        cond_full: torch.Tensor,     # (B, d)
        ce_ev: torch.Tensor,         # (B,)
        ce_is_stepped: torch.Tensor, # (B,)
        ce_span: torch.Tensor,       # (B,)
        ch_active: torch.Tensor,     # (B, 40) bool
        return_aux: bool = False,
    ):
        B, K, A_m = m_ret.shape
        A_g = H.shape[1]
        d = H.shape[-1]
        if A_m > A_g:
            m_ret = m_ret[:, :, :A_g]
        elif A_m < A_g:
            m_ret = F.pad(m_ret, (0, A_g - A_m))

        av_f = a_valid.float().unsqueeze(1)
        m_ret = m_ret.float() * av_f
        m_lost = (av_f - m_ret).clamp_min(0.0)
        na_u = m_ret.sum(dim=-1).clamp_min(1.0)
        na_mol = av_f.sum(dim=-1).clamp_min(1.0)

        frag_gate, elem_feat = v12.compute_frag_channel_gate_v12_torch(m_ret, atom_elem, ch_active, self.rearr_req)

        # Intrinsic per-atom proton affinity & stabilization
        q_pa = self.pa_query(cond_chem)
        h_chem = H + cond_chem.unsqueeze(1)
        pa_dot = (H.float() * q_pa.float().unsqueeze(1)).sum(dim=-1) / math.sqrt(float(d))
        pa_atom = (pa_dot + self.pa_atom_head(h_chem).squeeze(-1).float()).clamp(-10.0, 10.0)
        stab_atom = self.stab_atom_head(h_chem).squeeze(-1).float().clamp(-10.0, 10.0)
        H_bond = self.bond_proj(H)  # (B, A, d_bond)

        # Fragment-level pools
        w_ret = m_ret / na_u.unsqueeze(-1)
        w_lost = m_lost / m_lost.sum(dim=-1, keepdim=True).clamp_min(1.0)
        u_ret = torch.bmm(w_ret.to(H.dtype), H)
        u_lost = torch.bmm(w_lost.to(H.dtype), H)

        M_adj = torch.bmm(m_ret, adj)  # (B, K, A) — reused for exact DAG-edge broken bonds!
        ret_bnd_deg = m_ret * torch.bmm(m_lost, adj)
        lost_bnd_deg = m_lost * M_adj
        w_bnd_ret = ret_bnd_deg / ret_bnd_deg.sum(dim=-1, keepdim=True).clamp_min(1.0)
        w_bnd_lost = lost_bnd_deg / lost_bnd_deg.sum(dim=-1, keepdim=True).clamp_min(1.0)
        u_bnd_ret = torch.bmm(w_bnd_ret.to(H.dtype), H)
        u_bnd_lost = torch.bmm(w_bnd_lost.to(H.dtype), H)

        ret_mask = m_ret > 0.5
        has_ret = ret_mask.any(dim=-1)
        pa_ret_masked = pa_atom.unsqueeze(1).masked_fill(~ret_mask, -1e4)
        pa_ret_max = torch.where(has_ret, pa_ret_masked.max(dim=-1).values, torch.zeros_like(na_u))
        pa_ret_lse = torch.where(has_ret, torch.logsumexp(pa_ret_masked, dim=-1), torch.zeros_like(na_u)).clamp(-10.0, 15.0)
        w_chg = torch.softmax(pa_ret_masked, dim=-1) * m_ret
        w_chg = w_chg / w_chg.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        u_ret_chg = torch.bmm(w_chg.to(H.dtype), H)

        stab_bnd = (w_bnd_ret * stab_atom.unsqueeze(1)).sum(dim=-1)
        n_broken = (ret_bnd_deg.sum(dim=-1) / 4.0).clamp(0.0, 3.0)
        thermo_s = torch.stack([
            pa_ret_max / 5.0,
            pa_ret_lse / 5.0,
            stab_bnd / 5.0,
            n_broken,
            na_u / na_mol,
        ], dim=-1)

        g_exp = g_mol.unsqueeze(1).expand(-1, K, -1)
        x_in = torch.cat([
            u_ret, u_lost, u_bnd_ret, u_bnd_lost, u_ret_chg, g_exp,
            elem_feat.to(H.dtype), frag_feat.to(H.dtype), thermo_s.to(H.dtype),
        ], dim=-1)
        X = self.node_proj(x_in)
        for blk in self.dag_blocks:
            X = blk(X, frag_valid, cond_chem, dag_b, dag_src, dag_dst)
        X = self.node_norm(X)

        # Edge kinetics (chunked by 4096 edges for low peak VRAM)
        E = dag_b.numel()
        if E > 0:
            ea_parts, la_parts, dpa_parts = [], [], []
            chunk = 4096
            for i0 in range(0, E, chunk):
                i1 = min(E, i0 + chunk)
                cb = dag_b[i0:i1]
                cu = dag_src[i0:i1]
                cv = dag_dst[i0:i1]

                mu = m_ret[cb, cu]
                mv = m_ret[cb, cv]
                m_step = (mu - mv).clamp_min(0.0)
                step_bnd_ret = mv * (M_adj[cb, cu] - M_adj[cb, cv]).clamp_min(0.0)
                step_bnd_lost = m_step * M_adj[cb, cv]

                w_sr = step_bnd_ret / step_bnd_ret.sum(dim=-1, keepdim=True).clamp_min(1.0)
                w_sl = step_bnd_lost / step_bnd_lost.sum(dim=-1, keepdim=True).clamp_min(1.0)
                w_sn = m_step / m_step.sum(dim=-1, keepdim=True).clamp_min(1.0)

                hb = H_bond[cb]  # (chunk, A, d_bond)
                h_sr = torch.einsum("ea,ead->ed", w_sr.to(hb.dtype), hb)
                h_sl = torch.einsum("ea,ead->ed", w_sl.to(hb.dtype), hb)
                h_sn = torch.einsum("ea,ead->ed", w_sn.to(hb.dtype), hb)

                step_mask = m_step > 0.5
                has_step = step_mask.any(dim=-1)
                pa_lost_c = pa_atom[cb].masked_fill(~step_mask, -1e4).max(dim=-1).values
                pa_lost_c = torch.where(has_step, pa_lost_c, torch.zeros_like(pa_lost_c))
                dpa_c = (pa_ret_max[cb, cv] - pa_lost_c).clamp(-10.0, 10.0)

                n_sb = (step_bnd_ret.sum(dim=-1, keepdim=True) / 3.0).clamp(0.0, 3.0)
                dm_c = (frag_feat[cb, cu, 0] - frag_feat[cb, cv, 0]).unsqueeze(-1)
                dc_c = (frag_feat[cb, cv, 4] - frag_feat[cb, cu, 4]).unsqueeze(-1)

                xu = X[cb, cu]
                xv = X[cb, cv]
                e_in = torch.cat([
                    xu, xv, xu - xv, h_sr, h_sl, h_sn,
                    n_sb.to(xu.dtype), (dpa_c / 5.0).unsqueeze(-1).to(xu.dtype),
                    dm_c.to(xu.dtype), dc_c.to(xu.dtype),
                ], dim=-1)
                e_out = self.edge_mlp(e_in).float()
                ea_parts.append(F.softplus(e_out[:, 0]) + 0.05)
                la_parts.append(e_out[:, 1].clamp(-12.0, 12.0))
                dpa_parts.append(dpa_c)

            E_a = torch.cat(ea_parts, dim=0)
            log_A = torch.cat(la_parts, dim=0)
            delta_pa = torch.cat(dpa_parts, dim=0)
        else:
            E_a = X.new_zeros((0,), dtype=torch.float32)
            log_A = X.new_zeros((0,), dtype=torch.float32)
            delta_pa = X.new_zeros((0,), dtype=torch.float32)

        surv_out = self.surv_mlp(X).float()
        s_base = surv_out[:, :, 0]
        s_slope = F.softplus(surv_out[:, :, 1])
        t_mod = (0.5 + F.softplus(self.t_mod_head(cond_chem).squeeze(-1).float())).clamp(0.25, 4.0)

        # Differentiable RRKM kinetic cascade in strict float32 + 3-point stepped-CE quadrature
        with torch.amp.autocast("cuda", enabled=False):
            obs_mid = self._run_rrkm_cascade(
                ce_ev, na_u, frag_valid, dag_b, dag_src, dag_dst,
                E_a, log_A, delta_pa, s_base, s_slope, t_mod,
            )
            is_st_mask = (ce_is_stepped > 0.5) & (ce_span > 1.0)
            if is_st_mask.any():
                ce_lo = (ce_ev - 0.5 * ce_span).clamp(5.0, 120.0)
                ce_hi = (ce_ev + 0.5 * ce_span).clamp(5.0, 120.0)
                obs_lo = self._run_rrkm_cascade(
                    ce_lo, na_u, frag_valid, dag_b, dag_src, dag_dst,
                    E_a, log_A, delta_pa, s_base, s_slope, t_mod,
                )
                obs_hi = self._run_rrkm_cascade(
                    ce_hi, na_u, frag_valid, dag_b, dag_src, dag_dst,
                    E_a, log_A, delta_pa, s_base, s_slope, t_mod,
                )
                is_st_f = is_st_mask.float().unsqueeze(1)
                obs_pop = (1.0 - is_st_f) * obs_mid + is_st_f * ((obs_lo + obs_mid + obs_hi) / 3.0)
            else:
                obs_pop = obs_mid

        # 40-channel atom-gated split + response calibration
        xc_full = torch.cat([X, cond_full.unsqueeze(1).expand(-1, K, -1)], dim=-1)
        ch_logits = self.ch_head(xc_full).float()
        ch_logits = ch_logits.masked_fill(~frag_gate, -1e4)
        p_ch = torch.softmax(ch_logits, dim=-1) * frag_gate.float()
        resp = F.softplus(self.resp_head(xc_full).float()) + 0.05

        pred_sq = torch.sqrt((obs_pop.unsqueeze(-1) * p_ch * resp).clamp_min(0.0) + 1e-10)
        pred_sq = pred_sq * frag_gate.float() * frag_valid.float().unsqueeze(-1)
        if return_aux:
            return pred_sq, {"obs_pop": obs_pop, "E_a": E_a, "log_A": log_A, "delta_pa": delta_pa}
        return pred_sq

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
        return_aux: bool = False,
    ):
        H, a_val, g_mol, adj, atom_elem = self.encode_graphs(gbatch, edge_drop=edge_drop)
        cond_chem = self.encode_chem_condition(adduct_id, pol, is_inst_t, prec_mz)
        cond_full = self.encode_full_condition(
            adduct_id, ce_ev, ce_known, ce_is_stepped, ce_span, pol, is_inst_t, prec_mz
        )
        return self.predict_from_graph_tokens(
            H, a_val, g_mol, adj, atom_elem, m_ret, frag_feat, frag_valid,
            dag_b, dag_src, dag_dst, cond_chem, cond_full, ce_ev, ce_is_stepped, ce_span,
            ch_active, return_aux=return_aux,
        )


def _unit_test() -> None:
    import comb_frag_gnn_kit as cfgnn

    smis = [
        "CC(=O)Oc1ccccc1C(=O)O",  # Aspirin
        "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",  # Caffeine
    ]
    recs = [cfgnn.prepare_comb_dag_mol(s, max_atoms=96, max_frags=64) for s in smis]
    assert all(r is not None for r in recs)

    device = torch.device("cpu")
    model = NeuralRRKMV1().to(device)
    n_p = sum(p.numel() for p in model.parameters())
    print(f"[NeuralRRKM-V1 UnitTest] params={n_p/1e6:.3f}M")

    gb = kit6.collate_graphs([r["g"] for r in recs], device)
    B = len(recs)
    max_k = max(r["F"] for r in recs)
    A_g = int(gb["max_a"])
    m_ret = torch.zeros((B, max_k, A_g), dtype=torch.float32)
    ff13 = torch.zeros((B, max_k, 13), dtype=torch.float32)
    f_val = torch.zeros((B, max_k), dtype=torch.bool)
    db_l, ds_l, dd_l = [], [], []
    for i, r in enumerate(recs):
        fn = r["F"]
        m_ret[i, :fn, :A_g] = torch.from_numpy(cfgnn.unpack_mret(r, A_g))
        ff13[i, :fn] = torch.from_numpy(r["ff13"])
        f_val[i, :fn] = True
        if len(r["dag_src"]) > 0:
            db_l.append(torch.full((len(r["dag_src"]),), i, dtype=torch.long))
            ds_l.append(torch.from_numpy(r["dag_src"].astype(np.int64)))
            dd_l.append(torch.from_numpy(r["dag_dst"].astype(np.int64)))
    dag_b = torch.cat(db_l)
    dag_s = torch.cat(ds_l)
    dag_d = torch.cat(dd_l)

    _, ca = v12.get_ion_channel_offsets_v12("[M+H]+", 1)
    ch_act = torch.from_numpy(ca).unsqueeze(0).expand(B, -1)

    # Test BOTH single-CE (sample 0) and 3-point stepped-CE (sample 1)
    pred, aux = model(
        gb, m_ret, ff13, f_val, dag_b, dag_s, dag_d,
        torch.tensor([0, 0], dtype=torch.long),
        torch.tensor([30.0, 40.0]),
        torch.tensor([1.0, 1.0]),
        torch.tensor([0.0, 1.0]),
        torch.tensor([0.0, 40.0]),
        torch.tensor([1.0, 1.0]),
        torch.tensor([1.0, 1.0]),
        torch.tensor([181.05, 195.09]),
        ch_act,
        return_aux=True,
    )
    obs_sums = aux["obs_pop"].sum(dim=1)
    print(f"[NeuralRRKM-V1 UnitTest] obs_pop sums={obs_sums.tolist()}, E_a min={aux['E_a'].min().item():.4f}")
    assert torch.allclose(obs_sums, torch.ones(B), atol=1e-5), f"Conservation failed: {obs_sums}"
    assert torch.isfinite(pred).all(), "Non-finite pred!"

    loss = pred.pow(2).mean()
    loss.backward()
    for name, p in [
        ("log_t0", model.log_t0),
        ("log_t1", model.log_t1),
        ("alpha_pa", model.alpha_pa),
        ("pa_atom_head", model.pa_atom_head[0].weight),
        ("edge_mlp", model.edge_mlp[0].weight),
        ("ch_head", model.ch_head[0].weight),
    ]:
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum().item() > 0.0, f"Bad grad on {name}"
    print("[NeuralRRKM-V1 UnitTest] ALL CHECKS PASSED (exact conservation + non-zero grads + 0 NaNs)!")


if __name__ == "__main__":
    _unit_test()
