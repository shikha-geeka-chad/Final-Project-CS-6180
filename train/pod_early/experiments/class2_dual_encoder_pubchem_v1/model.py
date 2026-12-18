"""Warm-started spectrum tower and residual fingerprint/GINE structure tower."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class GINEBlock(nn.Module):
    """GINEConv-style message passing with explicit bond features."""
    def __init__(self, width: int, edge_dim: int):
        super().__init__()
        self.edge_projection = nn.Linear(edge_dim, width)
        self.epsilon = nn.Parameter(torch.zeros(()))
        self.update = nn.Sequential(
            nn.Linear(width, width * 2),
            nn.GELU(),
            nn.Linear(width * 2, width),
            nn.LayerNorm(width),
        )

    def forward(self, h, edge_index, edge_attr):
        if edge_index.shape[1]:
            src, dst = edge_index[0], edge_index[1]
            message = F.relu(h[src] + self.edge_projection(edge_attr))
            aggregate = torch.zeros_like(h).index_add(0, dst, message)
        else:
            aggregate = torch.zeros_like(h)
        return self.update((1.0 + self.epsilon) * h + aggregate)


class StructureTower(nn.Module):
    def __init__(self, node_dim=41, edge_dim=8, width=256, layers=4):
        super().__init__()
        self.node_projection = nn.Sequential(nn.Linear(node_dim, width), nn.GELU(), nn.LayerNorm(width))
        self.convs = nn.ModuleList([GINEBlock(width, edge_dim) for _ in range(layers)])
        self.graph_readout = nn.Sequential(nn.Linear(2 * width, width), nn.GELU(), nn.LayerNorm(width))
        self.fp_projection = nn.Sequential(
            nn.Linear(512, 512), nn.GELU(), nn.Linear(512, width)
        )
        self.graph_gate = nn.Parameter(torch.full((width,), 0.1))
        self.fusion_norm = nn.LayerNorm(width)

    def forward(self, fp_bits, node_x, edge_index, edge_attr, node_graph, num_graphs):
        h = self.node_projection(node_x)
        for conv in self.convs:
            h = h + conv(h, edge_index, edge_attr)
        summed = torch.zeros((num_graphs, h.shape[-1]), device=h.device, dtype=h.dtype)
        summed.index_add_(0, node_graph, h)
        count = torch.bincount(node_graph, minlength=num_graphs).clamp_min(1).to(h.dtype).unsqueeze(-1)
        mean = summed / count
        maxed = torch.full_like(summed, -torch.inf)
        maxed.scatter_reduce_(0, node_graph[:, None].expand_as(h), h, reduce="amax", include_self=True)
        maxed = torch.where(torch.isfinite(maxed), maxed, torch.zeros_like(maxed))
        graph_vec = self.graph_readout(torch.cat((mean, maxed), dim=-1))
        fp_vec = self.fp_projection(fp_bits)
        fused = self.fusion_norm(fp_vec + self.graph_gate * graph_vec)
        return F.normalize(fused, p=2, dim=-1)


class DualEncoder(nn.Module):
    def __init__(self, spectrum_model: nn.Module, node_dim=41, edge_dim=8, width=256):
        super().__init__()
        self.spectrum = spectrum_model
        self.spectrum_projection = nn.Sequential(
            nn.Linear(256, 512), nn.GELU(), nn.Linear(512, width)
        )
        self.structure = StructureTower(node_dim, edge_dim, width=width, layers=4)
        self.log_temp = nn.Parameter(torch.tensor(float(torch.log(torch.tensor(0.07)))))

    def encode_spectrum(self, inputs):
        hidden = self.spectrum.encode(*inputs)
        z = F.normalize(self.spectrum_projection(hidden), p=2, dim=-1)
        fp_logits = self.spectrum.fingerprint_head(hidden)
        return z, fp_logits

    def temperature(self):
        return self.log_temp.exp().clamp(0.02, 0.20)

