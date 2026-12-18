#!/usr/bin/env python3
"""CombFrag-GNN-DAG: Message Passing over the Combinatorial Fragmentation DAG + Molecular Graph.

Pairs 4-layer bond-aware GINE (`kit6.GINEBlock`) on the candidate molecular graph with
3-layer CE-gated bidirectional message passing over each molecule's Sparse Combinatorial
Fragmentation DAG (`A_p2c`: parent -> child cascades, `A_c2p`: child -> parent depletion)
interleaved with global fragment competition self-attention, predicting 14-channel
atom-gated coalesced intensities (`kit10.coalesced_spectral_loss_v10`).
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT / "src"), str(ROOT / "data/external_scorers/jnliang/v10")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import comb_frag_tree as cft  # noqa: E402
import v6_phys_kit as kit6  # noqa: E402
import v10_fwdfrag_kit as kit10  # noqa: E402


def prepare_comb_dag_mol(
    smiles: str,
    max_atoms: int = 96,
    max_frags: int = 192,
) -> dict | None:
    """Enumerate pure combinatorial subgraphs + sparse containment DAG without dense matrices."""
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None or mol.GetNumAtoms() <= 1 or mol.GetNumAtoms() > max_atoms:
        return None
    g = kit6.smiles_to_graph(smiles, max_atoms=max_atoms)
    if g is None:
        return None
    fi = cft.enumerate_comb_frags(smiles, max_frags_out=1200)
    if fi is None or len(fi["mass"]) == 0:
        return None

    na_tot = int(fi["n_atoms"])
    if na_tot <= 1 or na_tot > max_atoms:
        return None
    el = np.array(
        [kit6.ELEM_MAP.get(a.GetAtomicNum(), 0) for a in mol.GetAtoms()][:na_tot],
        dtype=np.uint8,
    )
    tot_mass = max(float(fi["tot_mass"]), 1.0)

    pure_ix = np.flatnonzero(~fi["is_nl"])
    if len(pure_ix) == 0:
        return None

    lim = max(1, max_frags - 1)
    if len(pure_ix) > lim:
        top_sub = np.argsort(fi["cost"][pure_ix], kind="mergesort")[:lim]
        pure_ix = pure_ix[top_sub]
    # Sort ascending by mass
    pure_ix = pure_ix[np.argsort(fi["mass"][pure_ix], kind="mergesort")]

    F_sub = len(pure_ix)
    F = F_sub + 1

    all_mass = np.empty(F, dtype=np.float64)
    all_mass[0] = tot_mass
    all_mass[1:] = fi["mass"][pure_ix]

    all_cost = np.empty(F, dtype=np.float32)
    all_cost[0] = 0.0
    all_cost[1:] = fi["cost"][pure_ix]

    all_depth = np.empty(F, dtype=np.uint8)
    all_depth[0] = 0
    all_depth[1:] = fi["depth"][pure_ix]

    all_lo = np.empty(F, dtype=np.uint64)
    all_hi = np.empty(F, dtype=np.uint32)
    n_lo = min(64, na_tot)
    n_hi = max(0, na_tot - 64)
    all_lo[0] = np.uint64((1 << n_lo) - 1)
    all_hi[0] = np.uint32((1 << n_hi) - 1)
    all_lo[1:] = fi["mask_lo"][pure_ix]
    all_hi[1:] = fi["mask_hi"][pure_ix]

    # Atom count per fragment mask
    na_vec = np.empty(F, dtype=np.int32)
    for k in range(F):
        na_vec[k] = int(all_lo[k]).bit_count() + int(all_hi[k]).bit_count()

    # Build sparse combinatorial containment DAG: <= 3 closest parents per child j
    dag_srcs: list[int] = []
    dag_dsts: list[int] = []
    in_deg = np.zeros(F, dtype=np.float32)
    out_deg = np.zeros(F, dtype=np.float32)

    all_lo_py = [int(x) for x in all_lo]
    all_hi_py = [int(x) for x in all_hi]
    na_py = [int(x) for x in na_vec]
    dp_py = [int(x) for x in all_depth]
    cost_py = [float(x) for x in all_cost]
    mass_py = [float(x) for x in all_mass]

    for j in range(1, F):
        j_lo, j_hi, j_na, j_dp, j_m = all_lo_py[j], all_hi_py[j], na_py[j], dp_py[j], mass_py[j]
        cands = []
        for i in range(F):
            if i == j or na_py[i] <= j_na or dp_py[i] > j_dp:
                continue
            if (j_m > mass_py[i] - 12.0):
                continue
            if (j_lo & all_lo_py[i]) == j_lo and (j_hi & all_hi_py[i]) == j_hi:
                cands.append((na_py[i] - j_na, cost_py[i], i))
        if not cands and j_na < na_py[0] and mass_py[0] > j_m:
            cands.append((na_py[0] - j_na, 0.0, 0))
        if cands:
            cands.sort(key=lambda t: (t[0], t[1]))
            for _, _, pi in cands[:3]:
                dag_srcs.append(pi)
                dag_dsts.append(j)
                in_deg[j] += 1.0
                out_deg[pi] += 1.0

    dag_src = np.asarray(dag_srcs, dtype=np.int16)
    dag_dst = np.asarray(dag_dsts, dtype=np.int16)

    na_f = na_vec.astype(np.float32)
    ff13 = np.zeros((F, 13), dtype=np.float32)
    ff13[:, 0] = (all_mass / 1000.0).astype(np.float32)
    ff13[:, 1] = np.clip(all_mass / tot_mass, 0.0, 1.5).astype(np.float32)
    ff13[:, 2] = (np.log1p(na_f) / 4.5).astype(np.float32)
    ff13[:, 3] = np.clip(na_f / float(na_tot), 0.0, 1.0).astype(np.float32)
    ff13[:, 4] = np.clip(all_cost / 6.0, 0.0, 2.0).astype(np.float32)
    ff13[:, 5] = np.exp(-0.5 * all_cost).astype(np.float32)
    ff13[:, 6] = (all_depth == 0).astype(np.float32)
    ff13[:, 7] = (all_depth == 1).astype(np.float32)
    ff13[:, 8] = (all_depth == 2).astype(np.float32)
    ff13[:, 9] = (all_depth == 3).astype(np.float32)
    ff13[:, 10] = (all_depth == 4).astype(np.float32)
    ff13[:, 11] = (np.log1p(in_deg) / 2.0).astype(np.float32)
    ff13[:, 12] = (np.log1p(out_deg) / 3.0).astype(np.float32)

    return {
        "g": g,
        "el": el,
        "na": na_tot,
        "F": F,
        "mass": all_mass,
        "cost": all_cost,
        "mlo": all_lo,
        "mhi": all_hi,
        "ff13": ff13,
        "dag_src": dag_src,
        "dag_dst": dag_dst,
    }


def unpack_mret(mol_dict: dict, A_max: int) -> np.ndarray:
    """Unpack compact (mlo, mhi) bitmasks into (F, A_max) float32 atom retention matrix."""
    F = int(mol_dict["F"])
    na = min(int(mol_dict["na"]), A_max)
    m_ret = np.zeros((F, A_max), dtype=np.float32)
    n_lo = min(64, na)
    if n_lo > 0:
        bits_lo = (np.uint64(1) << np.arange(n_lo, dtype=np.uint64))[None, :]
        m_ret[:, :n_lo] = ((mol_dict["mlo"][:, None] & bits_lo) != 0).astype(np.float32)
    if na > 64:
        n_hi = na - 64
        bits_hi = (np.uint32(1) << np.arange(n_hi, dtype=np.uint32))[None, :]
        m_ret[:, 64:na] = ((mol_dict["mhi"][:, None] & bits_hi) != 0).astype(np.float32)
    return m_ret


def unpack_dag_adj(mol_dict: dict, K_max: int) -> tuple[np.ndarray, np.ndarray]:
    """Build BDE-weighted row-normalized A_p2c (child<-parents) and A_c2p (parent<-children)."""
    A_p2c = np.zeros((K_max, K_max), dtype=np.float32)
    A_c2p = np.zeros((K_max, K_max), dtype=np.float32)
    src = mol_dict["dag_src"]
    dst = mol_dict["dag_dst"]
    if len(src) == 0:
        return A_p2c, A_c2p
    s = src.astype(np.int64)
    d = dst.astype(np.int64)
    valid = (s < K_max) & (d < K_max)
    s, d = s[valid], d[valid]
    if len(s) == 0:
        return A_p2c, A_c2p
    cost = mol_dict.get("cost")
    if cost is not None:
        c = np.asarray(cost, dtype=np.float32)
        w_p2c = np.exp(-0.5 * np.maximum(c[d] - c[s], 0.0)).astype(np.float32)
        w_c2p = np.exp(-0.5 * np.maximum(c[d], 0.0)).astype(np.float32)
    else:
        w_p2c = np.ones(len(s), dtype=np.float32)
        w_c2p = np.ones(len(s), dtype=np.float32)
    A_p2c[d, s] = w_p2c
    row_p = A_p2c.sum(axis=1, keepdims=True)
    np.divide(A_p2c, np.maximum(row_p, 1e-8), out=A_p2c)
    A_c2p[s, d] = w_c2p
    row_c = A_c2p.sum(axis=1, keepdims=True)
    np.divide(A_c2p, np.maximum(row_c, 1e-8), out=A_c2p)
    return A_p2c, A_c2p


class FragDAGBlock(nn.Module):
    """CE-gated Parent->Child / Child->Parent DAG message passing + Global Fragment Competition."""

    def __init__(self, d: int = 128, n_heads: int = 4, dropout: float = 0.10):
        super().__init__()
        self.norm_dag = nn.LayerNorm(d)
        self.lin_down = nn.Linear(d, d)
        self.lin_up = nn.Linear(d, d)
        self.ce_gate = nn.Linear(d, 2 * d)
        self.norm1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(
            nn.Linear(d, d * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d * 2, d),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,      # (B, K, d)
        valid: torch.Tensor,  # (B, K) bool
        A_p2c: torch.Tensor,  # (B, K, K) float32
        A_c2p: torch.Tensor,  # (B, K, K) float32
        cond: torch.Tensor,   # (B, d)
    ) -> torch.Tensor:
        vf = valid.unsqueeze(-1).to(x.dtype)
        h_n = self.norm_dag(x)
        m_down = self.lin_down(torch.bmm(A_p2c.to(x.dtype), h_n))
        m_up = self.lin_up(torch.bmm(A_c2p.to(x.dtype), h_n))
        g_down, g_up = torch.sigmoid(self.ce_gate(cond)).chunk(2, dim=-1)
        x = x + (g_down.unsqueeze(1) * m_down + g_up.unsqueeze(1) * m_up) * vf

        kpm = ~valid
        all_pad = kpm.all(dim=1)
        if all_pad.any():
            kpm = kpm.clone()
            kpm[all_pad, 0] = False
        q = self.norm1(x)
        h, _ = self.attn(q, q, q, key_padding_mask=kpm, need_weights=False)
        x = x + h
        x = x + self.ff(self.norm2(x))
        return x * vf


class CombFragGNNDAG(nn.Module):
    """Lightweight (1.1M param) Molecular GINE + Sparse Combinatorial Fragmentation DAG Scorer."""

    def __init__(self, cfg: dict | None = None):
        super().__init__()
        cfg = dict(cfg or {})
        d = int(cfg.get("d_model", 128))
        gnn_layers = int(cfg.get("gnn_layers", 4))
        dag_layers = int(cfg.get("dag_layers", 3))
        n_heads = int(cfg.get("n_heads", 4))
        dropout = float(cfg.get("dropout", 0.10))
        use_gps = bool(cfg.get("use_gps", False))
        self.use_gps = use_gps
        self.cfg = {
            "arch": "CombFragGNNDAG",
            "d_model": d,
            "gnn_layers": gnn_layers,
            "dag_layers": dag_layers,
            "n_heads": n_heads,
            "dropout": dropout,
            "use_gps": use_gps,
            "max_atoms": int(cfg.get("max_atoms", 96)),
            "max_frags": int(cfg.get("max_frags", 192)),
            "n_ion_ch": kit10.N_ION_CH,
        }

        self.atom_embs = nn.ModuleList([nn.Embedding(dim, d) for dim in kit6.ATOM_CAT_DIMS])
        self.atom_in_norm = nn.LayerNorm(d)
        self.edge_emb = nn.Embedding(kit6.EDGE_CAT_DIM, d)
        self.gnn_layers = nn.ModuleList([kit6.GINEBlock(d, dropout=dropout) for _ in range(gnn_layers)])
        if use_gps:
            self.global_blocks = nn.ModuleList([kit10.GlobalAtomAttnBlock(d, n_heads, dropout) for _ in range(gnn_layers // 2)])
        self.atom_norm = nn.LayerNorm(d)
        self.mol_proj = nn.Sequential(nn.Linear(d * 2, d), nn.LayerNorm(d), nn.GELU())

        self.register_buffer("ce_centers", torch.linspace(0.0, 1.0, 16), persistent=False)
        self.adduct_emb = nn.Embedding(len(kit6.ADDUCTS_V4) + 1, 32)
        self.cond_mlp = nn.Sequential(
            nn.Linear(32 + 16 + 4, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.film_gamma = nn.Linear(d, d)
        self.film_beta = nn.Linear(d, d)
        self.chg_query = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))

        # Fragment input: 7*d + frag_feat(13) + elem_feat(3) + [n_broken, max_chg_ret, chg_margin](3) = 7*d + 19
        self.frag_in = nn.Sequential(
            nn.Linear(d * 7 + 19, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d, d),
            nn.LayerNorm(d),
        )
        self.dag_blocks = nn.ModuleList([FragDAGBlock(d, n_heads, dropout) for _ in range(dag_layers)])
        self.out_norm = nn.LayerNorm(d)
        self.out_head = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, kit10.N_ION_CH),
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
            if self.use_gps and (li % 2) == 1:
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
        pol: torch.Tensor,
        is_tims: torch.Tensor,
        prec_mz: torch.Tensor,
    ) -> torch.Tensor:
        ce_n = (ce_ev.clamp(0.0, 100.0) / 100.0).unsqueeze(-1)
        ce_rbf = torch.exp(-0.5 * ((ce_n - self.ce_centers.unsqueeze(0)) / 0.10) ** 2) * ce_known.unsqueeze(-1)
        a_emb = self.adduct_emb(adduct_id.clamp(0, len(kit6.ADDUCTS_V4)))
        scalars = torch.stack([ce_known, pol, is_tims, prec_mz / 1000.0], dim=-1)
        return self.cond_mlp(torch.cat([a_emb, ce_rbf, scalars], dim=-1))

    def predict_from_graph_tokens(
        self,
        H: torch.Tensor,
        a_valid: torch.Tensor,
        g_mol: torch.Tensor,
        adj: torch.Tensor,
        atom_elem: torch.Tensor,
        m_ret: torch.Tensor,
        frag_feat: torch.Tensor,   # (B, K, 13)
        frag_valid: torch.Tensor,
        A_p2c: torch.Tensor,       # (B, K, K)
        A_c2p: torch.Tensor,       # (B, K, K)
        cond: torch.Tensor,
        ch_active: torch.Tensor,   # (B, 14) bool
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

        frag_gate, elem_feat = kit10.compute_frag_channel_gate_torch(m_ret, atom_elem, ch_active)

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
            fh = blk(fh, frag_valid, A_p2c, A_c2p, cond)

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
        A_p2c: torch.Tensor,
        A_c2p: torch.Tensor,
        adduct_id: torch.Tensor,
        ce_ev: torch.Tensor,
        ce_known: torch.Tensor,
        pol: torch.Tensor,
        is_tims: torch.Tensor,
        prec_mz: torch.Tensor,
        ch_active: torch.Tensor,
        edge_drop: float = 0.0,
    ) -> torch.Tensor:
        H, a_valid, g_mol, adj, atom_elem = self.encode_graphs(gbatch, edge_drop=edge_drop)
        cond = self.encode_condition(adduct_id, ce_ev, ce_known, pol, is_tims, prec_mz)
        return self.predict_from_graph_tokens(
            H, a_valid, g_mol, adj, atom_elem, m_ret, frag_feat, frag_valid, A_p2c, A_c2p, cond, ch_active
        )


def _smoke_test() -> None:
    torch.set_num_threads(8)
    smis = [
        ("caffeine", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", 195.0877),
        ("isoquercitrin", "O=c1c(O[C@@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12", 465.1028),
    ]
    t0 = time.time()
    for tag, cfg in [
        ("v1_d128", dict(d_model=128, gnn_layers=4, dag_layers=3, n_heads=4, max_frags=192, use_gps=False)),
        ("v2_gps_d256", dict(d_model=256, gnn_layers=6, dag_layers=3, n_heads=8, max_frags=256, use_gps=True)),
    ]:
        mols = []
        for name, s, pmz in smis:
            d = prepare_comb_dag_mol(s, max_atoms=96, max_frags=cfg["max_frags"])
            assert d is not None and d["F"] > 5 and len(d["dag_src"]) > 0 and "cost" in d, (name, d)
            na_f = np.array([int(d["mlo"][k]).bit_count() + int(d["mhi"][k]).bit_count() for k in range(d["F"])])
            assert np.all(na_f[d["dag_src"]] > na_f[d["dag_dst"]]), "Cycle or non-descending edge!"
            mols.append((d, pmz))

        B = len(mols)
        gb = kit6.collate_graphs([m[0]["g"] for m in mols], torch.device("cpu"))
        A_max = int(gb["max_a"])
        K_max = max(m[0]["F"] for m in mols)

        m_ret = torch.zeros((B, K_max, A_max), dtype=torch.float32)
        ff13 = torch.zeros((B, K_max, 13), dtype=torch.float32)
        fval = torch.zeros((B, K_max), dtype=torch.bool)
        ap2c = torch.zeros((B, K_max, K_max), dtype=torch.float32)
        ac2p = torch.zeros((B, K_max, K_max), dtype=torch.float32)
        s2b = torch.zeros((B, K_max, kit10.N_ION_CH), dtype=torch.long)
        sir = torch.zeros((B, K_max, kit10.N_ION_CH), dtype=torch.bool)
        ch_act_l, bmzs, tgts, us = [], [], [], []

        for i, (d, pmz) in enumerate(mols):
            nf = d["F"]
            mr_np = unpack_mret(d, d["na"])
            m_ret[i, :nf, : d["na"]] = torch.from_numpy(mr_np)
            ff13[i, :nf] = torch.from_numpy(d["ff13"])
            fval[i, :nf] = True
            p2c, c2p = unpack_dag_adj(d, K_max)
            # Verify BDE-weighted A_p2c rows sum to 1.0 wherever node has incoming edges
            rs = p2c.sum(axis=1)
            nz = rs > 0
            assert np.any(nz) and np.allclose(rs[nz], 1.0, atol=1e-5), rs[nz]
            ap2c[i] = torch.from_numpy(p2c)
            ac2p[i] = torch.from_numpy(c2p)
            _, ca = kit10.get_ion_channel_offsets_v10("[M+H]+", 1)
            ch_act_l.append(ca)
            fg, _ = kit10.compute_frag_channel_gate(mr_np, d["el"], ca)
            sb, sr, bmz, U = kit10.build_coalesced_bins_v10(d["mass"], fg, "[M+H]+", 1, pmz, merge_da=0.003)
            s2b[i, :nf] = torch.from_numpy(sb)
            sir[i, :nf] = torch.from_numpy(sr)
            tgt = np.zeros(U, dtype=np.float32)
            if U > 0:
                tgt[max(0, U // 2 - 2) : min(U, U // 2 + 2)] = 0.25
            tgts.append(tgt); bmzs.append(bmz); us.append(U)

        U_max = max(us)
        tgt_t = torch.zeros((B, U_max), dtype=torch.float32)
        bmz_t = torch.full((B, U_max), 100.0, dtype=torch.float32)
        bval_t = torch.zeros((B, U_max), dtype=torch.bool)
        for i in range(B):
            U = us[i]
            tgt_t[i, :U] = torch.from_numpy(tgts[i])
            bmz_t[i, :U] = torch.from_numpy(bmzs[i].astype(np.float32))
            bval_t[i, :U] = True

        net = CombFragGNNDAG(cfg)
        n_params = sum(p.numel() for p in net.parameters())
        ts = time.time()
        pred = net(
            gb, m_ret, ff13, fval, ap2c, ac2p,
            torch.ones(B, dtype=torch.long),
            torch.full((B,), 30.0),
            torch.ones(B),
            torch.ones(B),
            torch.zeros(B),
            torch.tensor([m[1] for m in mols], dtype=torch.float32),
            torch.from_numpy(np.stack(ch_act_l, axis=0)),
            edge_drop=0.05,
        )
        assert pred.shape == (B, K_max, kit10.N_ION_CH)
        loss, _, _, _ = kit10.coalesced_spectral_loss_v10(pred, sir, s2b, tgt_t, bmz_t, bval_t)
        assert torch.isfinite(loss), loss
        loss.backward()
        step_ms = 1000.0 * (time.time() - ts)

        chk = [
            ("gnn_layers", net.gnn_layers[0].msg_lin.weight.grad),
            ("dag_lin_down", net.dag_blocks[0].lin_down.weight.grad),
            ("dag_lin_up", net.dag_blocks[0].lin_up.weight.grad),
            ("dag_ce_gate", net.dag_blocks[0].ce_gate.weight.grad),
            ("out_head", net.out_head[0].weight.grad),
        ]
        if cfg["use_gps"]:
            chk.append(("global_blocks", net.global_blocks[0].attn.out_proj.weight.grad))
        for grp_name, t_grad in chk:
            assert t_grad is not None and torch.isfinite(t_grad).all() and float(t_grad.abs().max()) > 0.0, grp_name
        print(f"[{tag}] params={n_params/1e6:.3f}M | step_ms={step_ms:.1f} ms | loss={float(loss.detach()):.4f} | PASS")
    print(f"ALL SMOKE CHECKS PASSED in {time.time()-t0:.2f}s")


if __name__ == "__main__":
    _smoke_test()
