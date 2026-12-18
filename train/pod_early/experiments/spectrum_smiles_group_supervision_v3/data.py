"""Memory-mapped all-row dataset, dynamic target padding, and full-coverage batches."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BUCKET_LIMITS = (32, 48, 64, 80, 96, 128, 160, 224, 320, 448, 1024)
BATCH_BY_BUCKET = (192, 192, 160, 128, 96, 64, 48, 32, 16, 8, 4)


class Corpus:
    def __init__(self):
        self.settings = json.loads((HERE / "dataset_settings.json").read_text())
        self.peak_raw = np.load(HERE / "peak_raw.npy", mmap_mode="r")
        self.peak_count = np.load(HERE / "peak_count.npy", mmap_mode="r")
        self.meta_x = np.load(HERE / "meta_x.npy", mmap_mode="r")
        self.precursor = np.load(HERE / "precursor_mz.npy", mmap_mode="r")
        self.adduct_id = np.load(HERE / "adduct_id.npy", mmap_mode="r")
        self.instrument_id = np.load(HERE / "instrument_id.npy", mmap_mode="r")
        self.target_flat = np.load(HERE / "target_flat.npy", mmap_mode="r")
        self.target_offsets = np.load(HERE / "target_offsets.npy", mmap_mode="r")
        self.target_length = np.load(HERE / "target_length.npy", mmap_mode="r")
        self.partition_code = np.load(HERE / "partition_code.npy", mmap_mode="r")
        self.train_indices = np.load(HERE / "train_indices.npy", mmap_mode="r")
        self.development_indices = np.load(HERE / "development_indices.npy", mmap_mode="r")
        self.final_indices = np.load(HERE / "final_indices.npy", mmap_mode="r")
        self.group_labels = np.load(HERE / "group_labels.npy", mmap_mode="r")
        self.group_label_known = np.load(HERE / "group_label_known.npy", mmap_mode="r")
        n = len(self.partition_code)
        assert self.peak_raw.shape == (n, 128, 2) and len(self.target_offsets) == n+1
        assert len(self.train_indices) == int((self.partition_code == 0).sum())
        assert len(self.development_indices) == int((self.partition_code == 1).sum())
        assert len(self.final_indices) == int((self.partition_code == 2).sum())
        assert self.group_labels.shape == (n, 4) and len(self.group_label_known) == n
        assert np.all(self.group_label_known[self.train_indices] == 1)
        assert np.all(self.group_label_known[self.development_indices] == 1)
        assert not self.group_label_known[self.final_indices].any()

    def group_targets(self, indices, device="cuda"):
        indices = np.asarray(indices, dtype=np.int64)
        assert np.all(self.group_label_known[indices] == 1)
        return torch.from_numpy(np.asarray(self.group_labels[indices], dtype=np.float32).copy()).to(device, non_blocking=True)

    def inputs(self, indices, device="cuda"):
        indices = np.asarray(indices, dtype=np.int64)
        raw = torch.from_numpy(np.asarray(self.peak_raw[indices]).copy()).to(device, non_blocking=True)
        counts = torch.from_numpy(np.asarray(self.peak_count[indices]).copy()).to(device, non_blocking=True)
        precursor = torch.from_numpy(np.asarray(self.precursor[indices]).copy()).to(device, non_blocking=True)
        mask = torch.arange(128, device=device)[None] >= counts[:, None]
        mz, intensity = raw[..., 0], raw[..., 1]
        p = precursor[:, None]
        peak_x = torch.stack((
            torch.clamp(mz/500, 0, 4),
            torch.log1p(mz)/7,
            torch.clamp(mz/torch.clamp(p, min=1), 0, 4),
            torch.clamp((p-mz)/500, -1, 4),
            intensity,
            torch.log1p(intensity*100)/5), dim=-1)
        # Unclamped fragment m/z in daltons is reserved for the local Fourier encoder.
        peak_x = torch.cat((peak_x, mz[..., None]), dim=-1)
        peak_x = peak_x.masked_fill(mask[..., None], 0)
        meta = torch.from_numpy(np.asarray(self.meta_x[indices]).copy()).to(device, non_blocking=True)
        adduct = torch.from_numpy(np.asarray(self.adduct_id[indices], dtype=np.int64).copy()).to(device, non_blocking=True)
        instrument = torch.from_numpy(np.asarray(self.instrument_id[indices], dtype=np.int64).copy()).to(device, non_blocking=True)
        return peak_x, mask, meta, adduct, instrument

    def batch(self, indices, device="cuda"):
        indices = np.asarray(indices, dtype=np.int64)
        lengths = np.asarray(self.target_length[indices], dtype=np.int32)
        if not len(lengths) or np.any(lengths < 2) or lengths.max() > self.settings["max_tokens"]:
            raise ValueError("Missing or overlong target; never truncate")
        padded_length = int(((lengths.max()+7)//8)*8)
        target = np.zeros((len(indices), padded_length), dtype=np.int64)
        for j, index in enumerate(indices):
            start = int(self.target_offsets[index])
            length = int(lengths[j])
            target[j, :length] = self.target_flat[start:start+length]
        assert not (target == 3).any(), "Unknown SMILES token in targets"
        token = torch.from_numpy(target).to(device, non_blocking=True)
        return (*self.inputs(indices, device), token)

    def schedule(self, epoch: int):
        """Exactly one visit to every train row, shuffled within length buckets."""
        rng = np.random.default_rng(20261027 + epoch)
        train = np.asarray(self.train_indices)
        lengths = np.asarray(self.target_length[train])
        buckets = np.searchsorted(BUCKET_LIMITS, lengths, side="left")
        if int(buckets.max()) >= len(BUCKET_LIMITS):
            raise ValueError("Training target exceeds position capacity")
        batches = []
        bucket_rows = {}
        for bucket, batch_size in enumerate(BATCH_BY_BUCKET):
            rows = train[buckets == bucket].copy()
            bucket_rows[str(BUCKET_LIMITS[bucket])] = len(rows)
            rng.shuffle(rows)
            batches.extend(rows[start:start+batch_size] for start in range(0, len(rows), batch_size))
        batches = [batches[i] for i in rng.permutation(len(batches))]
        assert sum(len(x) for x in batches) == len(train)
        return batches, bucket_rows
