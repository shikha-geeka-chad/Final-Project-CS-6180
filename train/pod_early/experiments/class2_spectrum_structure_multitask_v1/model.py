"""Mass-aware spectrum encoder with probabilistic structure-description heads."""
import math
import torch
from torch import nn

class PeakMassEncoder(nn.Module):
    def __init__(self,width=256,periods_da=(0.01,0.1,1.0,10.0,100.0)):
        super().__init__()
        self.register_buffer('angular_frequency_per_da',torch.tensor([2*math.pi/p for p in periods_da],dtype=torch.float32))
        self.projection=nn.Sequential(nn.Linear(6+2*len(periods_da),width),nn.GELU(),nn.Linear(width,width),nn.LayerNorm(width))
    def forward(self,peak_x):
        with torch.autocast(device_type=peak_x.device.type,enabled=False):
            phase=peak_x[...,6:7].float()*self.angular_frequency_per_da
            fourier=torch.cat((torch.sin(phase),torch.cos(phase)),dim=-1)
            feat=torch.cat((peak_x[...,:6].float(),fourier),dim=-1)
        return self.projection(feat)

class SpectrumStructureModel(nn.Module):
    def __init__(self,num_adducts,num_instruments,width=256,layers=4,heads=8,feedforward=1024,dropout=.1,max_peaks=128,ring_classes=16,periods_da=(.01,.1,1.,10.,100.)):
        super().__init__()
        self.peak_proj=PeakMassEncoder(width,periods_da)
        self.meta_proj=nn.Sequential(nn.Linear(5,width),nn.LayerNorm(width))
        self.adduct_embed=nn.Embedding(num_adducts,width)
        self.instrument_embed=nn.Embedding(num_instruments,width)
        self.src_pos=nn.Embedding(max_peaks+1,width)
        self.encoder=nn.TransformerEncoder(nn.TransformerEncoderLayer(width,heads,feedforward,dropout,batch_first=True,norm_first=True),layers,enable_nested_tensor=False)
        # Primary target: 512 Morgan bit probabilities. Auxiliary targets provide coarse structure cues.
        self.fingerprint_head=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,512))
        self.ring_head=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,128),nn.GELU(),nn.Linear(128,3*ring_classes))
        self.group_head=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,128),nn.GELU(),nn.Linear(128,4))
        self.ring_classes=ring_classes
    def encode(self,peak_x,peak_pad,meta_x,adduct_id,instrument_id):
        b,n,_=peak_x.shape
        meta=(self.meta_proj(meta_x)+self.adduct_embed(adduct_id.long())+self.instrument_embed(instrument_id.long())).unsqueeze(1)
        src=torch.cat((meta,self.peak_proj(peak_x)),dim=1)
        src=src+self.src_pos(torch.arange(n+1,device=src.device))[None]
        src_pad=torch.cat((torch.zeros((b,1),dtype=torch.bool,device=peak_pad.device),peak_pad),dim=1)
        memory=self.encoder(src,src_key_padding_mask=src_pad)
        return memory[:,0]
    def forward(self,peak_x,peak_pad,meta_x,adduct_id,instrument_id):
        pooled=self.encode(peak_x,peak_pad,meta_x,adduct_id,instrument_id)
        return {'fingerprint_logits':self.fingerprint_head(pooled),
                'ring_logits':self.ring_head(pooled).view(-1,3,self.ring_classes),
                'group_logits':self.group_head(pooled)}
