"""Before full fitting, verify masking, shifting, coverage, and tiny overfit."""

import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
from model import SpectrumSmilesTransformer  # noqa: E402
from data import Corpus  # noqa: E402


def loss_fn(model, batch):
    p, mask, meta, adduct, instrument, target = batch
    logits = model(p, mask, meta, adduct, instrument, target[:, :-1])
    labels = target[:, 1:]
    return F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]),
                           labels.reshape(-1), ignore_index=0)


@torch.no_grad()
def exact_greedy(model, batch):
    model.eval()
    p, mask, meta, adduct, instrument, target = batch
    memory, src_mask = model.encode(p, mask, meta, adduct, instrument)
    output = torch.ones((len(target), 1), device="cuda", dtype=torch.long)
    for _ in range(target.shape[1]-1):
        next_id = model.decode(output, memory, src_mask)[:, -1].argmax(-1)
        output = torch.cat((output, next_id[:, None]), dim=1)
        if next_id.eq(2).all():
            break
    correct = 0
    for i in range(len(target)):
        true = target[i].tolist()
        wanted = true[:true.index(2)+1]
        pred = output[i].tolist()
        pred = pred[:pred.index(2)+1] if 2 in pred else pred
        correct += pred == wanted
    return correct


def main():
    assert torch.cuda.is_available()
    torch.set_num_threads(8)
    torch.manual_seed(20261027)
    corpus = Corpus()
    schedule, buckets = corpus.schedule(1)
    visited = np.concatenate(schedule)
    assert len(visited) == len(corpus.train_indices)
    assert np.array_equal(np.sort(visited), np.asarray(corpus.train_indices)), "Missing or duplicated training row"
    assert len(corpus.development_indices) == 1937 and len(corpus.final_indices) == 1869
    candidates = np.asarray(corpus.train_indices)
    chosen = candidates[(corpus.target_length[candidates] <= 64) & (corpus.peak_count[candidates] >= 10)][:8]
    assert len(chosen) == 8
    batch = corpus.batch(chosen)
    settings = json.loads((HERE / "dataset_settings.json").read_text())
    vocab = json.loads((HERE / "vocab.json").read_text())
    model = SpectrumSmilesTransformer(len(vocab["tokens"]), len(settings["adduct_vocabulary"])+1,
                                      len(settings["instrument_vocabulary"])+1,
                                      max_peaks=128, max_tokens=1024).cuda()
    model.eval()
    p, mask, meta, adduct, instrument, target = batch
    with torch.no_grad():
        memory, src_mask = model.encode(p, mask, meta, adduct, instrument)
        target_in = target[:, :-1].clone()
        before = model.decode(target_in, memory, src_mask)
        changed = target_in.clone()
        changed[:, 7] = (changed[:, 7]+1) % len(vocab["tokens"])
        after = model.decode(changed, memory, src_mask)
        causal_error = float((before[:, :7]-after[:, :7]).abs().max())
        assert causal_error < 1e-5, f"Decoder sees future token: {causal_error}"
        p_changed = p.clone()
        p_changed[mask] = 123.0
        padded_memory, padded_mask = model.encode(p_changed, mask, meta, adduct, instrument)
        padded_logits = model.decode(target_in, padded_memory, padded_mask)
        padding_error = float((before-padded_logits).abs().max())
        assert padding_error < 1e-5, f"Padded source peaks affect logits: {padding_error}"
        nearby = p[:1].clone()
        nearby[:, 0, 6] += 0.001
        near_encoded = model.peak_proj(nearby)
        original_encoded = model.peak_proj(p[:1])
        mass_embedding_difference = float((near_encoded[:, 0]-original_encoded[:, 0]).abs().max())
        assert torch.isfinite(near_encoded).all() and mass_embedding_difference > 1e-6
        p_changed = p.clone(); p_changed[:, 0, 0] += 0.5
        other_memory, other_mask = model.encode(p_changed, mask, meta, adduct, instrument)
        cross_difference = float((before-model.decode(target_in, other_memory, other_mask)).abs().max())
        assert cross_difference > 1e-6, "Decoder does not use encoded peaks"
        labels = target[:, 1:]
        real_loss = F.cross_entropy(before.reshape(-1, before.shape[-1]), labels.reshape(-1),
                                    ignore_index=0, reduction="sum")
        tampered = before.clone(); tampered[labels.eq(0)] = 100.0
        pad_loss = F.cross_entropy(tampered.reshape(-1, tampered.shape[-1]), labels.reshape(-1),
                                   ignore_index=0, reduction="sum")
        assert torch.allclose(real_loss, pad_loss), "Padding contributes to target loss"
        assert target[0, 0] == 1 and (target == 3).sum() == 0
        assert all(target[i, int(corpus.target_length[chosen[i]])-1] == 2 for i in range(8))
        longest = int(np.asarray(corpus.train_indices)[np.argmax(corpus.target_length[corpus.train_indices])])
        longest_batch = corpus.batch([longest])
        assert int(corpus.target_length[longest]) <= longest_batch[-1].shape[1]
        assert longest_batch[-1][0, int(corpus.target_length[longest])-1] == 2
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, fused=True)
    started = time.monotonic()
    initial = float(loss_fn(model, batch))
    final_loss = initial
    exact = 0
    for step in range(1, 601):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = loss_fn(model, batch)
        loss.backward()
        optimizer.step()
        if step % 50 == 0:
            model.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                final_loss = float(loss_fn(model, batch))
                exact = exact_greedy(model, batch)
            print(f"Tiny overfit step {step}: NLL {final_loss:.4f}; exact {exact}/8", flush=True)
            if exact == 8 and final_loss < 0.05:
                break
    result = {"tiny_training_spectra": 8, "steps": step, "initial_token_nll": initial,
              "final_token_nll": final_loss, "greedy_exact_strings": exact,
              "causal_mask_max_earlier_logit_difference": causal_error,
              "source_padding_max_logit_difference": padding_error,
              "fragment_mz_shift_da_for_embedding_check": 0.001,
              "nearby_mz_embedding_max_difference": mass_embedding_difference,
              "cross_attention_peak_change_max_logit_difference": cross_difference,
              "padding_ignored_in_loss": True,
              "longest_training_target_tokens": int(corpus.target_length[longest]),
              "train_rows_in_one_epoch_schedule": len(visited),
              "schedule_exactly_once": True, "bucket_rows": buckets,
              "seconds": time.monotonic()-started}
    (HERE / "tiny_check_results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)
    assert exact == 8 and final_loss < 0.05, "Tiny-batch overfitting failed; do not start full training"


if __name__ == "__main__":
    main()
