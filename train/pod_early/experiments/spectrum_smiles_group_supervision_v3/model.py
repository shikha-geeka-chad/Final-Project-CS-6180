"""V2 mass-encoded spectrum-to-SMILES Transformer with an encoder group head."""

import math
import torch
from torch import nn


class PeakMassEncoder(nn.Module):
    """Six existing peak features plus Fourier features of actual fragment m/z in Da."""

    def __init__(self, width, periods_da):
        super().__init__()
        if not periods_da or any(float(p) <= 0 for p in periods_da):
            raise ValueError("Fourier periods must be positive numbers of daltons")
        self.register_buffer("angular_frequency_per_da",
                             torch.tensor([2*math.pi/float(p) for p in periods_da], dtype=torch.float32))
        self.projection = nn.Sequential(nn.Linear(6+2*len(periods_da), width), nn.GELU(),
                                        nn.Linear(width, width), nn.LayerNorm(width))

    def forward(self, peak_x):
        # Autocast must not round m/z or phases to bf16 before sine/cosine.
        with torch.autocast(device_type=peak_x.device.type, enabled=False):
            phase = peak_x[..., 6:7].float() * self.angular_frequency_per_da
            fourier = torch.cat((torch.sin(phase), torch.cos(phase)), dim=-1)
            features = torch.cat((peak_x[..., :6].float(), fourier), dim=-1)
        return self.projection(features)


class SpectrumSmilesTransformer(nn.Module):
    def __init__(self, vocab_size, num_adducts, num_instruments, width=256,
                 encoder_layers=4, decoder_layers=4, heads=8, feedforward=1024,
                 dropout=0.1, max_peaks=128, max_tokens=128,
                 mass_periods_da=(0.01, 0.1, 1.0, 10.0, 100.0)):
        super().__init__()
        self.peak_proj = PeakMassEncoder(width, mass_periods_da)
        self.meta_proj = nn.Sequential(nn.Linear(5, width), nn.LayerNorm(width))
        self.adduct_embed = nn.Embedding(num_adducts, width)
        self.instrument_embed = nn.Embedding(num_instruments, width)
        self.src_pos = nn.Embedding(max_peaks + 1, width)
        self.token_embed = nn.Embedding(vocab_size, width, padding_idx=0)
        self.tgt_pos = nn.Embedding(max_tokens, width)
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(width, heads, feedforward, dropout,
                                       batch_first=True, norm_first=True), encoder_layers,
            enable_nested_tensor=False)
        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(width, heads, feedforward, dropout,
                                       batch_first=True, norm_first=True), decoder_layers)
        self.norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, vocab_size)
        self.group_head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 128),
                                        nn.GELU(), nn.Linear(128, 4))

    def encode(self, peak_x, peak_pad, meta_x, adduct_id, instrument_id):
        batch, peaks, _ = peak_x.shape
        meta = (self.meta_proj(meta_x) + self.adduct_embed(adduct_id)
                + self.instrument_embed(instrument_id)).unsqueeze(1)
        src = torch.cat((meta, self.peak_proj(peak_x)), dim=1)
        src = src + self.src_pos(torch.arange(peaks + 1, device=src.device))[None]
        src_pad = torch.cat((torch.zeros((batch, 1), device=peak_pad.device, dtype=torch.bool), peak_pad), dim=1)
        return self.encoder(src, src_key_padding_mask=src_pad), src_pad

    def decode(self, target_in, memory, src_pad):
        length = target_in.shape[1]
        target = self.token_embed(target_in) + self.tgt_pos(torch.arange(length, device=target_in.device))[None]
        causal = torch.triu(torch.ones(length, length, device=target_in.device, dtype=torch.bool), diagonal=1)
        hidden = self.decoder(target, memory, tgt_mask=causal,
                              tgt_key_padding_mask=target_in.eq(0), memory_key_padding_mask=src_pad)
        return self.output(self.norm(hidden))

    def forward(self, peak_x, peak_pad, meta_x, adduct_id, instrument_id, target_in):
        memory, src_pad = self.encode(peak_x, peak_pad, meta_x, adduct_id, instrument_id)
        return self.decode(target_in, memory, src_pad)

    def group_logits_from_memory(self, memory):
        # The metadata token has attended to every unmasked fragment peak.
        return self.group_head(memory[:, 0, :])

    def predict_group_logits(self, peak_x, peak_pad, meta_x, adduct_id, instrument_id):
        memory, _ = self.encode(peak_x, peak_pad, meta_x, adduct_id, instrument_id)
        return self.group_logits_from_memory(memory)
