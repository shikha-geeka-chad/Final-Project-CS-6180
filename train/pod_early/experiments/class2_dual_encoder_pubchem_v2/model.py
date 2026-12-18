"""Dual Encoder V2: warm-started towers plus normalized formula regression."""
from __future__ import annotations
import importlib.util,sys
from pathlib import Path
from torch import nn
ROOT=Path(__file__).resolve().parents[2]
_spec=importlib.util.spec_from_file_location('class2_dual_encoder_v1_model',ROOT/'experiments/class2_dual_encoder_pubchem_v1/model.py')
_module=importlib.util.module_from_spec(_spec);sys.modules[_spec.name]=_module;_spec.loader.exec_module(_module)
DualEncoder=_module.DualEncoder

class DualEncoderV2(DualEncoder):
    def __init__(self,spectrum_model,node_dim=41,edge_dim=8,width=256):
        super().__init__(spectrum_model,node_dim=node_dim,edge_dim=edge_dim,width=width)
        self.formula_head=nn.Sequential(nn.LayerNorm(256),nn.Linear(256,128),nn.GELU(),nn.Linear(128,12))

    def encode_spectrum_v2(self,inputs):
        hidden=self.spectrum.encode(*inputs)
        from torch.nn import functional as F
        z=F.normalize(self.spectrum_projection(hidden),p=2,dim=-1)
        fp_logits=self.spectrum.fingerprint_head(hidden)
        formula_prediction=self.formula_head(hidden)
        return z,fp_logits,formula_prediction
