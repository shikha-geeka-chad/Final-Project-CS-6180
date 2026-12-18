"""Fine-tune the existing multitask encoder with hard-candidate ranking loss."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
BASE = ROOT / "experiments/class2_spectrum_structure_multitask_v1"
V3 = ROOT / "experiments/spectrum_smiles_group_supervision_v3"
sys.path.insert(0, str(V3))
sys.path.insert(0, str(BASE))
from model import SpectrumStructureModel
from data import Corpus

SEED = 20261104
EPOCHS = 3
BATCH = 192
LR = 1e-5
MIN_LR = 3e-6
WEIGHT_DECAY = 0.01
FP_WEIGHT = 1.0
RING_WEIGHT = 0.1
GROUP_WEIGHT = 0.1
RANK_WEIGHT = 0.25
RANK_MARGIN = 0.05
K = 4
CKPT_EVERY = 1000


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def soft_tanimoto(prob, bits):
    overlap = (prob * bits).sum(dim=-1)
    p_sum = prob.sum(dim=-1)
    b_sum = bits.sum(dim=-1)
    if p_sum.ndim < b_sum.ndim:
        p_sum = p_sum.unsqueeze(-1)
    return overlap / (p_sum + b_sum - overlap).clamp_min(1e-12)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for full-data fine-tuning")
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("high")
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.cuda.reset_peak_memory_stats()

    corpus = Corpus()
    labels = np.load(BASE / "structure_labels.npz")
    targets = {k: labels[k] for k in ("fingerprint", "ring_counts", "group_labels")}
    row_sid = np.load(BASE / "row_structure_index.npy", mmap_mode="r")
    hard_neg = np.load(HERE / "pubchem_hard_negative_row_ids.npy", mmap_mode="r")
    hard_keys = np.load(HERE / "pubchem_hard_negative_metric_keys.npy", mmap_mode="r")
    hard_fp_packed = np.load(HERE / "pubchem_hard_negative_fingerprints_packed.npy", mmap_mode="r")
    train_rows = np.asarray(corpus.train_indices, dtype=np.int64)
    train_sids = np.unique(np.asarray(row_sid[train_rows], dtype=np.int32))
    assert hard_neg.shape == (len(labels["metric_key"]), K)
    assert hard_keys.shape == hard_neg.shape
    assert hard_fp_packed.shape == (len(labels["metric_key"]), K, 64)
    assert len(train_rows) == 2_337_266 and len(train_sids) == 266_155
    assert np.all(row_sid[train_rows] >= 0)
    assert np.all(corpus.partition_code[train_rows] == 0)
    selected = pd.read_parquet(ROOT / "experiments/class2_pubchem_fingerprint_v1/selected_spectra.parquet")
    tune = set(selected.loc[selected.partition.eq("tune"), "metric_key"])
    confirm = set(selected.loc[selected.partition.eq("confirm"), "metric_key"])
    training_keys = set(labels["metric_key"][train_sids].tolist())
    reserved_keys = set(np.load(HERE / "reserved_identity_keys.npy", mmap_mode="r").astype("U14").tolist())
    assert len(tune) == len(confirm) == 200 and tune.isdisjoint(confirm)
    assert not (training_keys & tune) and not (training_keys & confirm)
    assert not (training_keys & reserved_keys), "Fitting identities intersect a previously reserved evaluation identity"
    neg_batch = np.asarray(hard_neg[train_sids])
    valid_neg = neg_batch >= 0
    truth_keys = np.broadcast_to(labels["metric_key"][train_sids, None].astype("S14"), valid_neg.shape)
    assert np.all(hard_keys[train_sids][valid_neg] != truth_keys[valid_neg])
    assert not (set(hard_keys[train_sids][valid_neg].astype("U14").tolist()) & reserved_keys), "Reserved evaluation identity used as a wrong candidate label"
    packed_valid = np.asarray(hard_fp_packed[train_sids])[valid_neg]
    assert packed_valid.ndim == 2 and packed_valid.shape[1] == 64
    nonfit_sids = np.setdiff1d(np.arange(len(labels["metric_key"]), dtype=np.int64), train_sids)
    assert not np.any(hard_neg[nonfit_sids] >= 0), "Negative labels must be absent from all nonfitting identities"

    settings = json.loads((V3 / "dataset_settings.json").read_text())
    cfg = {
        "experiment": "Class 2 hard-negative fine-tuning of spectrum-to-structure fingerprint model",
        "source_checkpoint_sha256": sha(BASE / "best.pt"),
        "hard_negative_cache_sha256": sha(HERE / "pubchem_hard_negative_fingerprints_packed.npy"),
        "negative_mining_manifest_sha256": sha(HERE / "pubchem_hard_negative_mining.json"),
        "data_sha256": sha(ROOT / "data/train.parquet"),
        "split_sha256": sha(V3 / "split_freeze.json"),
        "row_assignments_sha256": sha(V3 / "row_assignments.parquet"),
        "label_manifest_sha256": sha(BASE / "label_manifest.json"),
        "fit_structures": len(train_sids),
        "fit_spectra_each_epoch": len(train_rows),
        "candidate_pool": "actual attached 105,875,489-row PubChem tier; query-derived neutral mass ±10 ppm",
        "negative_mining": "deterministic sample of 16 PubChem rows per fitting identity; exclude the truth and every reserved evaluation key; top 4 remaining distinct wrong official-key structures under frozen start checkpoint's soft Tanimoto; fixed Morgan fingerprints used in pairwise loss",
        "equivalent_negative_identity_rule": "wrong candidate official stereo-free canonical-tautomer InChIKey14 differs from the truth official key",
        "negative_source": "pubchem_hard_negative_fingerprints_packed.npy",
        "negative_window_sample_size": 16,
        "reserved_identity_keys_sha256": sha(HERE / "reserved_identity_keys.npy"),
        "reserved_identity_sources_sha256": sha(HERE / "reserved_identity_sources.json"),
        "fp": {"radius": 2, "bits": 512, "include_chirality": False},
        "loss": "1.0 * fingerprint BCE + 0.1 * ring CE + 0.1 * group BCE + 0.25 * pairwise softplus ranking loss",
        "ranking_margin": RANK_MARGIN,
        "negative_count": K,
        "checkpoint_selection": "highest fingerprint-only PubChem top-25 MRR on existing 200-identity tune set; ties use higher top-25 then rank-1 count",
        "epochs": EPOCHS,
        "batch_size": BATCH,
        "optimizer": "fused AdamW",
        "learning_rate": LR,
        "minimum_learning_rate": MIN_LR,
        "weight_decay": WEIGHT_DECAY,
        "precision": "bf16 autocast; fp32 parameters and loss calculations",
        "seed": SEED,
        "fixed_v1_used_for_fit_or_selection": False,
        "final_holdout_used": False,
        "visible_test_used": False,
    }
    config_path = HERE / "train_config.json"
    if config_path.exists():
        assert json.loads(config_path.read_text()) == cfg, "Settings changed on resume"
    else:
        config_path.write_text(json.dumps(cfg, indent=2) + "\n")

    model = SpectrumStructureModel(
        len(settings["adduct_vocabulary"]) + 1,
        len(settings["instrument_vocabulary"]) + 1,
        ring_classes=16,
    ).cuda()
    model.load_state_dict(torch.load(BASE / "best.pt", map_location="cpu", weights_only=False)["model"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY, fused=True)
    steps_per_epoch = (len(train_rows) + BATCH - 1) // BATCH
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=steps_per_epoch * EPOCHS, eta_min=MIN_LR
    )

    latest = HERE / "latest.pt"
    start_epoch, cursor, history, global_step, elapsed_before = 1, 0, [], 0, 0.0
    resume_partial = None
    if latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=False)
        assert state["config_sha256"] == sha(config_path)
        assert state["hard_negative_cache_sha256"] == sha(HERE / "pubchem_hard_negative_fingerprints_packed.npy")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch, cursor = state["epoch"], state["cursor"]
        history, global_step = state["history"], state["global_step"]
        elapsed_before = state["elapsed_seconds"]
        resume_partial = state.get("partial_epoch_state")
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        np.random.set_state(state["numpy_rng"])
        random.setstate(state["python_rng"])
        print(f"Resuming epoch {start_epoch}, batch {cursor}/{steps_per_epoch}", flush=True)

    started = time.monotonic()

    current_partial = None

    def checkpoint(epoch, position):
        tmp = latest.with_suffix(".pt.tmp")
        torch.save({
            "config_sha256": sha(config_path),
            "hard_negative_cache_sha256": sha(HERE / "pubchem_hard_negative_fingerprints_packed.npy"),
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "cursor": position,
            "history": history,
            "global_step": global_step,
            "elapsed_seconds": elapsed_before + time.monotonic() - started,
            "partial_epoch_state": current_partial,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all(),
            "numpy_rng": np.random.get_state(),
            "python_rng": random.getstate(),
        }, tmp)
        os.replace(tmp, latest)

    print(
        f"Fine-tune from {BASE/'best.pt'}; {len(train_sids):,} fit identities, "
            f"{len(train_rows):,} rows/epoch, {int(valid_neg.sum()):,} identity-negative slots",
        flush=True,
    )
    for epoch in range(start_epoch, EPOCHS + 1):
        rng = np.random.default_rng(SEED + epoch)
        order = rng.permutation(train_rows)
        assert len(order) == len(train_rows) and len(np.unique(order)) == len(train_rows)
        model.train()
        totals = {k: 0.0 for k in ("fp", "ring", "group", "rank", "total")}
        valid_seen = 0
        seen = 0
        if epoch == start_epoch and cursor and resume_partial is not None:
            totals.update(resume_partial["totals"])
            valid_seen = resume_partial["valid_seen"]
            seen = resume_partial["seen"]
        for batchno, start in enumerate(range(0, len(order), BATCH)):
            if epoch == start_epoch and batchno < cursor:
                continue
            ix = order[start : start + BATCH]
            sid = np.asarray(row_sid[ix], dtype=np.int64)
            inputs = corpus.inputs(ix, device="cuda")
            yfp = torch.from_numpy(np.asarray(targets["fingerprint"][sid], dtype=np.float32)).cuda(non_blocking=True)
            yr = torch.from_numpy(np.asarray(targets["ring_counts"][sid], dtype=np.int64)).cuda(non_blocking=True)
            yg = torch.from_numpy(np.asarray(targets["group_labels"][sid], dtype=np.float32)).cuda(non_blocking=True)
            neg_rows = np.asarray(hard_neg[sid], dtype=np.int64)
            neg_valid = torch.as_tensor(neg_rows >= 0, dtype=torch.bool, device="cuda")
            packed_batch = np.asarray(hard_fp_packed[sid])
            neg_fp_np = np.unpackbits(packed_batch, axis=-1, bitorder="little").astype(np.float32)
            neg_fp = torch.from_numpy(neg_fp_np).cuda(non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(*inputs)
                lf = F.binary_cross_entropy_with_logits(pred["fingerprint_logits"].float(), yfp)
                lr = F.cross_entropy(pred["ring_logits"].float().reshape(-1, 16), yr.reshape(-1))
                lg = F.binary_cross_entropy_with_logits(pred["group_logits"].float(), yg)
                probability = pred["fingerprint_logits"].float().sigmoid()
                positive_score = soft_tanimoto(probability, yfp)
                negative_score = soft_tanimoto(probability[:, None, :], neg_fp)
                pair_loss = F.softplus(RANK_MARGIN + negative_score - positive_score[:, None])
                if neg_valid.any():
                    lrank = pair_loss.masked_select(neg_valid).mean()
                else:
                    lrank = pair_loss.sum() * 0.0
                loss = FP_WEIGHT * lf + RING_WEIGHT * lr + GROUP_WEIGHT * lg + RANK_WEIGHT * lrank
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at epoch {epoch} batch {batchno}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            global_step += 1
            cursor = batchno + 1
            count = len(ix)
            seen += count
            valid_seen += int(neg_valid.sum().item())
            for name, value in (("fp", lf), ("ring", lr), ("group", lg), ("rank", lrank), ("total", loss)):
                totals[name] += float(value.detach()) * count
            current_partial = {"totals": totals.copy(), "valid_seen": valid_seen, "seen": seen}
            if global_step % 500 == 0:
                print(
                    f"epoch={epoch} batch={cursor}/{steps_per_epoch} rows={seen:,} "
                    f"fp/ring/group/rank={totals['fp']/seen:.4f}/{totals['ring']/seen:.4f}/"
                    f"{totals['group']/seen:.4f}/{totals['rank']/seen:.4f} "
                    f"valid_pairs={valid_seen:,} lr={scheduler.get_last_lr()[0]:.2e} "
                    f"gpu_peak={torch.cuda.max_memory_allocated()/2**30:.2f}GiB",
                    flush=True,
                )
            if global_step % CKPT_EVERY == 0:
                checkpoint(epoch, cursor)

        assert seen == len(train_rows), f"Epoch visited {seen} rows, expected {len(train_rows)}"
        record = {
            "epoch": epoch,
            "training_rows_seen": seen,
        "identity_negative_slots_seen": valid_seen,
            "train_fp_bce": totals["fp"] / seen,
            "train_ring_ce": totals["ring"] / seen,
            "train_group_bce": totals["group"] / seen,
            "train_pairwise_rank_loss": totals["rank"] / seen,
            "train_total_loss": totals["total"] / seen,
            "elapsed_minutes": (elapsed_before + time.monotonic() - started) / 60,
        }
        history.append(record)
        with (HERE / "training_history.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(record))
            writer.writeheader()
            writer.writerows(history)
        epoch_path = HERE / f"epoch_{epoch}.pt"
        torch.save({"model": model.state_dict(), "epoch": epoch, "config_sha256": sha(config_path)}, epoch_path)
        print(json.dumps(record), flush=True)
        cursor = 0
        current_partial = None
        resume_partial = None
        checkpoint(epoch + 1, 0)

    summary = {
        "epochs_completed": len(history),
        "training_structures": len(train_sids),
        "training_spectra_each_epoch": len(train_rows),
        "updates": global_step,
        "elapsed_minutes": (elapsed_before + time.monotonic() - started) / 60,
        "gpu": torch.cuda.get_device_name(0),
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "checkpoint_selection_pending": "score epoch checkpoints on fixed tune candidate windows; confirmation remains unmodified",
    }
    (HERE / "training_results.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
