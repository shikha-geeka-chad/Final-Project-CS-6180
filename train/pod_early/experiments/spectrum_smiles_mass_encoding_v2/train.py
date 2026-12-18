"""Train the existing 4+4 Transformer on every eligible spectrum row; resumable."""

from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
from model import SpectrumSmilesTransformer  # noqa: E402
from model_v1 import SpectrumSmilesTransformer as V1SpectrumSmilesTransformer  # noqa: E402
from data import Corpus, BUCKET_LIMITS, BATCH_BY_BUCKET  # noqa: E402

MAX_EPOCHS = 3
LEARNING_RATE = 3e-4
MIN_LEARNING_RATE = 3e-5
WEIGHT_DECAY = 0.01
CHECKPOINT_STEPS = 2000
SEED = 20261027
MASS_PERIODS_DA = (0.01, 0.1, 1.0, 10.0, 100.0)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def make_model(settings, vocabulary):
    shared = dict(vocab_size=len(vocabulary["tokens"]),
                  num_adducts=len(settings["adduct_vocabulary"])+1,
                  num_instruments=len(settings["instrument_vocabulary"])+1,
                  width=256, encoder_layers=4, decoder_layers=4,
                  heads=8, feedforward=1024, dropout=0.1,
                  max_peaks=settings["max_peaks"], max_tokens=settings["max_tokens"])
    # V1 and v2 start every unchanged layer at identical parameters under the
    # same seed. Restore v1's post-construction RNG state for dropout sampling.
    before = torch.get_rng_state()
    old = V1SpectrumSmilesTransformer(**shared)
    old_weights = old.state_dict()
    after_old = torch.get_rng_state()
    torch.set_rng_state(before)
    model = SpectrumSmilesTransformer(**shared, mass_periods_da=MASS_PERIODS_DA)
    new_weights = model.state_dict()
    for name, value in old_weights.items():
        if not name.startswith("peak_proj."):
            assert name in new_weights and new_weights[name].shape == value.shape
            new_weights[name] = value
    model.load_state_dict(new_weights)
    torch.set_rng_state(after_old)
    del old
    return model


def loss_sum(model, batch):
    peak_x, peak_pad, meta_x, adduct_id, instrument_id, target = batch
    logits = model(peak_x, peak_pad, meta_x, adduct_id, instrument_id, target[:, :-1])
    labels = target[:, 1:]
    loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), labels.reshape(-1),
                           ignore_index=0, reduction="sum")
    return loss, labels.ne(0).sum()


@torch.no_grad()
def development_nll(model, corpus, indices):
    model.eval()
    total_loss = total_tokens = 0
    # Small held-out set; group by target length to avoid padding waste.
    order = np.asarray(indices)[np.argsort(corpus.target_length[indices], kind="stable")]
    for start in range(0, len(order), 64):
        batch = corpus.batch(order[start:start+64])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, tokens = loss_sum(model, batch)
        total_loss += float(loss)
        total_tokens += int(tokens)
    return total_loss/total_tokens


def save_atomic(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temp)
    os.replace(temp, path)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("high")
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    corpus = Corpus()
    tiny = json.loads((HERE / "tiny_check_results.json").read_text())
    assert tiny["greedy_exact_strings"] == 8 and tiny["schedule_exactly_once"]
    settings = json.loads((HERE / "dataset_settings.json").read_text())
    vocabulary = json.loads((HERE / "vocab.json").read_text())
    data_manifest = json.loads((HERE / "data_manifest.json").read_text())
    split_manifest = json.loads((HERE / "split_manifest.json").read_text())
    assert len(corpus.train_indices) == split_manifest["partition_spectra"]["train"]
    assert len(corpus.development_indices) == split_manifest["partition_spectra"]["development"]
    assert len(corpus.final_indices) == split_manifest["partition_spectra"]["final_holdout"]
    assert data_manifest["target_truncations"] == data_manifest["unknown_target_tokens"] == 0
    schedule, bucket_rows = corpus.schedule(1)
    steps_per_epoch = len(schedule)
    config = {"architecture_source": "experiments/spectrum_smiles_mass_encoding_v2/model.py",
              "model_source_sha256": sha256(HERE / "model.py"),
              "v1_architecture_source_sha256": sha256(HERE / "model_v1.py"),
              "data_source_sha256": sha256(HERE / "data.py"),
              "mass_periods_da": list(MASS_PERIODS_DA),
              "shared_layer_initialization": "Copy all non-peak_proj initial state from v1 architecture constructed under same seed; restore v1 post-construction CPU RNG state",
              "split_freeze_sha256": sha256(HERE / "split_freeze.json"),
              "data_manifest_sha256": sha256(HERE / "data_manifest.json"),
              "dataset_settings_sha256": sha256(HERE / "dataset_settings.json"),
              "vocabulary_sha256": sha256(HERE / "vocab.json"),
              "max_epochs": MAX_EPOCHS, "steps_per_epoch": steps_per_epoch,
              "training_rows_per_epoch": len(corpus.train_indices),
              "bucket_limits": list(BUCKET_LIMITS), "batch_by_bucket": list(BATCH_BY_BUCKET),
              "bucket_training_rows": bucket_rows,
              "optimizer": "fused AdamW", "learning_rate": LEARNING_RATE,
              "minimum_learning_rate": MIN_LEARNING_RATE,
              "weight_decay": WEIGHT_DECAY, "gradient_clip_norm": 1.0,
              "precision": "bf16 autocast, fp32 parameters",
              "seed": SEED, "checkpoint_every_batches": CHECKPOINT_STEPS,
              "checkpoint_selection": "lowest full development next-token NLL after each complete epoch",
              "final_holdout_opened_during_training": False}
    config_path = HERE / "train_config.json"
    if config_path.exists():
        assert json.loads(config_path.read_text()) == config, "Training configuration changed on resume"
    else:
        config_path.write_text(json.dumps(config, indent=2) + "\n")
    model = make_model(settings, vocabulary).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE,
                                  weight_decay=WEIGHT_DECAY, fused=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps_per_epoch*MAX_EPOCHS,
                                                           eta_min=MIN_LEARNING_RATE)
    latest = HERE / "latest.pt"
    history = []
    epoch = 1
    next_batch = 0
    epoch_loss = epoch_tokens = 0
    global_steps = 0
    best_dev = float("inf")
    elapsed_before = 0.0
    if latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=False)
        assert state["config_sha256"] == sha256(config_path)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        epoch = state["epoch"]
        next_batch = state["next_batch"]
        epoch_loss = state["epoch_loss"]
        epoch_tokens = state["epoch_tokens"]
        global_steps = state["global_steps"]
        best_dev = state["best_dev"]
        history = state["history"]
        elapsed_before = state["elapsed_seconds"]
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        np.random.set_state(state["numpy_rng"])
        random.setstate(state["python_rng"])
        print(f"Resuming epoch {epoch}, batch {next_batch}/{steps_per_epoch}", flush=True)
    started = time.monotonic()
    print(f"Parameters {sum(x.numel() for x in model.parameters()):,}; training rows {len(corpus.train_indices):,}; "
          f"batches/epoch {steps_per_epoch:,}; development rows {len(corpus.development_indices):,}", flush=True)

    def checkpoint():
        save_atomic(latest, {"config_sha256": sha256(config_path),
                             "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                             "scheduler": scheduler.state_dict(), "epoch": epoch,
                             "next_batch": next_batch, "epoch_loss": epoch_loss,
                             "epoch_tokens": epoch_tokens, "global_steps": global_steps,
                             "best_dev": best_dev, "history": history,
                             "elapsed_seconds": elapsed_before+time.monotonic()-started,
                             "torch_rng": torch.get_rng_state(),
                             "cuda_rng": torch.cuda.get_rng_state_all(),
                             "numpy_rng": np.random.get_state(),
                             "python_rng": random.getstate()})

    while epoch <= MAX_EPOCHS:
        schedule, bucket_rows_now = corpus.schedule(epoch)
        assert len(schedule) == steps_per_epoch and bucket_rows_now == bucket_rows
        model.train()
        for batch_number in range(next_batch, steps_per_epoch):
            batch = corpus.batch(schedule[batch_number])
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                total, tokens = loss_sum(model, batch)
                loss = total/tokens
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}, batch {batch_number}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            epoch_loss += float(total.detach())
            epoch_tokens += int(tokens)
            global_steps += 1
            next_batch = batch_number+1
            if global_steps % 500 == 0:
                elapsed = elapsed_before+time.monotonic()-started
                print(f"Epoch {epoch} batch {next_batch}/{steps_per_epoch}; token NLL {epoch_loss/epoch_tokens:.4f}; "
                      f"LR {scheduler.get_last_lr()[0]:.2e}; elapsed {elapsed/60:.1f} min; "
                      f"GPU peak {torch.cuda.max_memory_allocated()/2**30:.1f} GiB", flush=True)
            if global_steps % CHECKPOINT_STEPS == 0:
                checkpoint()
        dev_nll = development_nll(model, corpus, corpus.development_indices)
        elapsed = elapsed_before+time.monotonic()-started
        record = {"epoch": epoch, "training_rows_seen": len(corpus.train_indices),
                  "training_batches": steps_per_epoch, "training_token_nll": epoch_loss/epoch_tokens,
                  "development_token_nll": dev_nll, "elapsed_minutes": elapsed/60}
        history.append(record)
        with (HERE / "training_history.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(record))
            writer.writeheader(); writer.writerows(history)
        print(json.dumps(record), flush=True)
        if dev_nll < best_dev:
            best_dev = dev_nll
            save_atomic(HERE / "best.pt", {"model": model.state_dict(), "selected_epoch": epoch,
                                           "development_token_nll": dev_nll,
                                           "config_sha256": sha256(config_path)})
        epoch += 1
        next_batch = 0
        epoch_loss = epoch_tokens = 0
        checkpoint()
    summary = {"epochs_completed": MAX_EPOCHS, "best_development_token_nll": best_dev,
               "selected_epoch": torch.load(HERE / "best.pt", map_location="cpu", weights_only=False)["selected_epoch"],
               "training_rows_each_epoch": len(corpus.train_indices),
               "development_rows_each_epoch": len(corpus.development_indices),
               "total_training_updates": global_steps,
               "elapsed_minutes": (elapsed_before+time.monotonic()-started)/60}
    (HERE / "training_results.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
