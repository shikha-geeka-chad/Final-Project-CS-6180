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
from train import GROUP_LOSS_WEIGHT, joint_losses  # noqa: E402


def losses(model, batch, groups):
    token_sum, token_count, group_bce = joint_losses(model, batch, groups)
    return token_sum/token_count, group_bce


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
    group_targets = corpus.group_targets(chosen)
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
        group_before = model.group_logits_from_memory(memory)
        group_after_padding = model.group_logits_from_memory(padded_memory)
        group_padding_error = float((group_before-group_after_padding).abs().max())
        assert group_padding_error < 1e-5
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
    initial_token, initial_group = losses(model, batch, group_targets)
    initial = float(initial_token.detach())
    initial_group = float(initial_group.detach())
    final_loss = initial
    final_group = initial_group
    exact = 0
    group_exact_bits = 0
    group_head_gradient_nonzero = False
    for step in range(1, 601):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            token_loss, group_loss = losses(model, batch, group_targets)
            loss = token_loss + GROUP_LOSS_WEIGHT*group_loss
        loss.backward()
        if step == 1:
            group_head_gradient_nonzero = bool(model.group_head[-1].weight.grad.abs().sum() > 0)
            assert group_head_gradient_nonzero
        optimizer.step()
        if step % 50 == 0:
            model.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                final_token, final_aux = losses(model, batch, group_targets)
                final_loss, final_group = float(final_token), float(final_aux)
                exact = exact_greedy(model, batch)
                group_logits = model.predict_group_logits(p, mask, meta, adduct, instrument)
                group_exact_bits = int((group_logits.sigmoid().ge(0.5) == group_targets.bool()).sum())
            print(f"Tiny overfit step {step}: token NLL {final_loss:.4f}; group BCE {final_group:.4f}; SMILES exact {exact}/8; group bits {group_exact_bits}/32", flush=True)
            if exact == 8 and final_loss < 0.05 and group_exact_bits == 32:
                break
    result = {"tiny_training_spectra": 8, "steps": step, "initial_token_nll": initial,
              "final_token_nll": final_loss, "greedy_exact_strings": exact,
              "initial_group_bce": initial_group, "final_group_bce": final_group,
              "exact_group_bits": group_exact_bits, "group_head_gradient_nonzero": group_head_gradient_nonzero,
              "causal_mask_max_earlier_logit_difference": causal_error,
              "source_padding_max_logit_difference": padding_error,
              "group_head_source_padding_max_logit_difference": group_padding_error,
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
    assert exact == 8 and final_loss < 0.05 and group_exact_bits == 32, "Tiny-batch overfitting failed; do not start full training"


if __name__ == "__main__":
    main()
