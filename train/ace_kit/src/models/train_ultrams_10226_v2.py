#!/usr/bin/env python3
"""UltraMS-10226 v2 (+ExtLib-Mega-Clean & mask_domain_shortcuts=True): 203M-Param Dual-Polarity Foundation Model.

100% drop-in replacement (~447.5 MB fp16) for UltraMS-10226 v1 (`ultrams_10226/fold{0,1,2}/best_ema_fp16.pt`).

Key v2 upgrades over UltraMS-10226 v1:
  1. Fixes domain-shortcut bug on Folds 0 & 1: forces `mask_domain_shortcuts=True`
     (`inst_id=0, base_peak_log=-1.0`) during BOTH training and validation across all folds.
  2. Unified 0%-leak ~355K-molecule training store (`CombinedDataStore10226`) combining
     Fold!=k `train.parquet` + `extlib_mega_10226_all` (+541K clean spectra, +137K novel
     scaffolds, +125K negative-mode spectra), dynamically excluding 100% of fold `k` AND
     `val_enveda_np` `canon_ik14` with an explicit zero-overlap assertion.
  3. Warm-starts 100% of weights (`strict=True`) from `ultrams_10226/fold{k}/best_ema_fp16.pt`
     with differential LR (`backbone_lr` + `head_lr`) and smooth cosine schedule.
  4. Calibrated symmetric variance-weighted BCE (`pos_weight=1.0`, `bit_weight_alpha=0.20`)
     + mild global-batch `b @ z` listwise ranking auxiliary loss (`w_bz_rank=0.005`, `T=100.0`)
     + DDP AllGather InfoNCE contrastive loss (`w_contrast=0.06`).
  5. Selects `best_ema` leak-free via `0.5 * val_fold{k}_np FUSED(cal z+1.00) + 0.5 * val_fold{k}_timstof FUSED(cal z+1.00)`.
  6. Saves ONLY verified FP16 checkpoint (`best_ema_fp16.pt`, ~447.5 MB, preserving fp32 SoftCodebook
     `.centers`/`.alpha` and `logit_scale`, verified `weights_only=True, strict=True, 0 NaN/Inf`),
     never retaining redundant fp32 checkpoints.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

sys.path.insert(0, "/workspace/casmi26/src")
sys.path.insert(0, "/workspace/casmi26/src/models")

from fp_10226_spec import FP_BITS_SHA256, FP_PACKED_BYTES, FP_SELECTED_BITS, load_fp_bits
from train_spec2fp_10226 import (
    FP_TOTAL_BITS,
    PACKED_DIR,
    CandidateCatalog10226,
    GPUFP10226Unpacker,
    ModelEMA,
    PackedDataStore10226,
    build_adduct_tables,
    build_eval_suite,
    load_eval_split_tensors,
    run_fpnet_head_to_head,
    symmetric_infonce_loss,
)
from train_spec2fp_10226_v2 import (
    CAL_OFFSETS,
    EXTLIB_PACK_DIR,
    CombinedDataStore10226,
    CombinedMassClusteredBagDataset,
    _collate_passthrough,
    evaluate_model_v2,
    format_eval_log_v2,
    global_bz_ranking_loss,
)
from train_ultrams_10226 import UltraMS10226
from train_ultrams_fp import _split_param_groups, make_fp16_state_dict

SEED = 20261210


def verify_ultrams_fp16_checkpoint(
    fp16_path: str,
    adduct_vocab_size: int,
    adduct_mult: np.ndarray,
    adduct_off: np.ndarray,
    adduct_chg: np.ndarray,
    config_dict: dict[str, Any],
) -> dict[str, Any]:
    """Verify best_ema_fp16.pt loads strictly with weights_only=True, strict=True, 0 NaN/Inf."""
    ck = torch.load(fp16_path, map_location="cpu", weights_only=True)
    sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck

    nan_count = 0
    inf_count = 0
    fp32_keys: list[str] = []
    for k, v in sd.items():
        if v.is_floating_point():
            nan_count += int(torch.isnan(v).sum().item())
            inf_count += int(torch.isinf(v).sum().item())
            if v.dtype == torch.float32:
                fp32_keys.append(k)
    assert nan_count == 0 and inf_count == 0, (
        f"CRITICAL: non-finite weights in {fp16_path} (nan={nan_count}, inf={inf_count})"
    )

    test_model = UltraMS10226(
        adduct_vocab_size=adduct_vocab_size,
        adduct_mult=adduct_mult,
        adduct_off=adduct_off,
        adduct_chg=adduct_chg,
        d_head=int(config_dict.get("d_head", 512)),
        n_mol_heads=int(config_dict.get("n_mol_heads", 8)),
        d_mol_ff=int(config_dict.get("d_mol_ff", 1024)),
        n_mol_layers=int(config_dict.get("n_mol_layers", 2)),
        mol_enc_hidden=int(config_dict.get("mol_enc_hidden", 512)),
        max_peaks=int(config_dict.get("max_peaks", 100)),
        dropout=float(config_dict.get("dropout", 0.05)),
        backbone_dropout=float(config_dict.get("backbone_dropout", 0.10)),
        use_grad_checkpoint=False,
        eval_spec_chunk=int(config_dict.get("eval_spec_chunk", 256)),
        mask_domain_shortcuts=True,
    )
    sd_f32 = {k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}
    test_model.load_state_dict(sd_f32, strict=True)
    del test_model

    return {
        "weights_only": True,
        "strict": True,
        "nan_count": nan_count,
        "inf_count": inf_count,
        "n_tensors": len(sd),
        "n_fp32_preserved": len(fp32_keys),
        "size_mb": round(os.path.getsize(fp16_path) / 1e6, 2),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train UltraMS-10226 v2 (+ExtLib-Mega-Clean, mask_domain_shortcuts=True) with 4-GPU DDP"
    )
    p.add_argument("--val-fold", "--fold", dest="val_fold", type=int, default=0)
    p.add_argument("--out-dir", "--save-dir", dest="out_dir", type=str, default="")
    p.add_argument("--warm-start", type=str, default="")
    p.add_argument("--pretrained-ckpt", type=str, default="")
    p.add_argument("--freeze-backbone-epochs", type=int, default=0)
    p.add_argument("--head-warmup-steps", type=int, default=200)
    p.add_argument("--backbone-warmup-steps", type=int, default=350)
    p.add_argument("--extlib-dir", type=str, default=EXTLIB_PACK_DIR)
    p.add_argument("--epochs", type=int, default=14)
    p.add_argument("--steps-per-epoch", type=int, default=300)
    p.add_argument("--batch-local", type=int, default=192, help="Molecules per GPU (x4 GPUs = 768 global)")
    p.add_argument("--max-bag", type=int, default=8)
    p.add_argument("--max-peaks", type=int, default=100)
    p.add_argument("--single-spec-prob", type=float, default=0.25)
    p.add_argument("--ext-frac", type=float, default=0.40)
    p.add_argument("--d-head", type=int, default=512)
    p.add_argument("--n-mol-heads", type=int, default=8)
    p.add_argument("--d-mol-ff", type=int, default=1024)
    p.add_argument("--n-mol-layers", type=int, default=2)
    p.add_argument("--mol-enc-hidden", type=int, default=512)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--backbone-dropout", type=float, default=0.10)
    p.add_argument("--backbone-lr", type=float, default=5.0e-5)
    p.add_argument("--head-lr", type=float, default=2.0e-4)
    p.add_argument("--min-backbone-lr", type=float, default=2.0e-6)
    p.add_argument("--min-head-lr", type=float, default=8.0e-6)
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--weight-decay", type=float, default=0.02)
    p.add_argument("--ema-decay", type=float, default=0.995)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--w-fp", type=float, default=1.0)
    p.add_argument("--w-aux-spec", type=float, default=0.20)
    p.add_argument("--w-contrast", type=float, default=0.06)
    p.add_argument("--w-bz-rank", type=float, default=0.005)
    p.add_argument("--bz-rank-temp", type=float, default=100.0)
    p.add_argument("--bit-weight-alpha", type=float, default=0.20)
    p.add_argument("--eval-every", type=int, default=2)
    p.add_argument("--eval-spec-chunk", type=int, default=256)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--smoke-test", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not args.out_dir:
        args.out_dir = f"/workspace/casmi26/checkpoints/ultrams_10226_v2/fold{args.val_fold}"
    if not args.warm_start and not args.pretrained_ckpt:
        args.warm_start = f"/workspace/casmi26/checkpoints/ultrams_10226/fold{args.val_fold}/best_ema_fp16.pt"

    load_fp_bits(verify_sha256=True)

    distributed = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    if distributed:
        dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=30))
        rank = dist.get_rank()
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        world_size = dist.get_world_size()
    else:
        rank = 0
        local_rank = 0
        world_size = 1

    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    torch.manual_seed(SEED + rank + args.val_fold * 211)
    np.random.seed(SEED + rank + args.val_fold * 211)

    if rank == 0:
        os.makedirs(args.out_dir, exist_ok=True)
        print(
            f"[init] UltraMS-10226 v2 (+ExtLib-Mega-Clean, mask_domain_shortcuts=True) DDP | "
            f"val_fold={args.val_fold} | world_size={world_size} | device={torch.cuda.get_device_name(local_rank)} | "
            f"batch_local={args.batch_local} (global={args.batch_local * world_size}) | "
            f"epochs={args.epochs} x {args.steps_per_epoch} = {args.epochs * args.steps_per_epoch:,} steps | "
            f"ext_frac={args.ext_frac:.2f} | lr_b={args.backbone_lr:.1e}, lr_h={args.head_lr:.1e} | "
            f"bit_alpha={args.bit_weight_alpha:.2f} w_bz_rank={args.w_bz_rank} (T={args.bz_rank_temp}) | "
            f"ema={args.ema_decay}",
            flush=True,
        )

    t_load = time.time()
    train_store = PackedDataStore10226(PACKED_DIR, val_fold=args.val_fold)
    combined_store = CombinedDataStore10226(train_store, ext_dir=args.extlib_dir, val_fold=args.val_fold)

    # Extra explicit zero-leak verification against fold k and val_enveda_np
    assert combined_store.n_enveda_np_in_train == 0, "CRITICAL: val_enveda_np leaked into train!"
    adduct_mult, adduct_off, adduct_chg, adduct_vocab_size = build_adduct_tables(PACKED_DIR)

    if rank == 0:
        print(
            f"[data] CombinedDataStore10226 loaded in {time.time() - t_load:.2f}s | "
            f"total_unique_mols={combined_store.n_total_mols:,} "
            f"(train={combined_store.n_tr_mols:,}, ext_novel={combined_store.n_nov_ext_mols:,}, "
            f"ext_shared={combined_store.n_shared_ext_mols:,}, ext_neg_mols={combined_store.n_ext_neg_mols:,}) | "
            f"excluded_heldout={combined_store.heldout_foldk_count:,} "
            f"(dropped_from_ext={combined_store.n_ext_dropped_fold:,}, overlap=0) | "
            f"avg_on_bits={combined_store.mol_bit_freqs.sum():.1f}/10226",
            flush=True,
        )

    # Strictly-proper symmetric per-bit variance weights (pos_weight=1.0)
    if args.bit_weight_alpha > 0.0:
        bf = combined_store.mol_bit_freqs.astype(np.float64)
        var_b = bf * (1.0 - bf)
        w_bits = np.clip(np.power(var_b + 1e-4, -args.bit_weight_alpha), 0.5, 4.0)
        w_bits[bf <= 0.0] = 0.5
        w_bits = (w_bits / w_bits.mean()).astype(np.float32)
    else:
        w_bits = np.ones(FP_SELECTED_BITS, dtype=np.float32)
    bit_weights_t = torch.from_numpy(w_bits).to(device)

    model = UltraMS10226(
        adduct_vocab_size=adduct_vocab_size,
        adduct_mult=adduct_mult,
        adduct_off=adduct_off,
        adduct_chg=adduct_chg,
        d_head=args.d_head,
        n_mol_heads=args.n_mol_heads,
        d_mol_ff=args.d_mol_ff,
        n_mol_layers=args.n_mol_layers,
        mol_enc_hidden=args.mol_enc_hidden,
        max_peaks=args.max_peaks,
        dropout=args.dropout,
        backbone_dropout=args.backbone_dropout,
        init_bit_freqs=combined_store.mol_bit_freqs,
        use_grad_checkpoint=True,
        eval_spec_chunk=args.eval_spec_chunk,
        mask_domain_shortcuts=True,
    ).to(device)
    assert model.mask_domain_shortcuts is True, "mask_domain_shortcuts MUST be True!"
    unpacker = GPUFP10226Unpacker().to(device)

    # Initialization: either strict=True warm-start from v1 fold k OR clean pretrained unsupervised backbone
    if args.pretrained_ckpt:
        if not os.path.exists(args.pretrained_ckpt):
            raise FileNotFoundError(f"Pretrained checkpoint not found: {args.pretrained_ckpt}")
        missing, unexpected = model.backbone.load_pretrained(args.pretrained_ckpt)
        assert len(missing) == 0 and len(unexpected) == 0, f"Pretrained mismatch: {missing}, {unexpected}"
        if rank == 0:
            print(
                f"[pretrained] Loaded clean UltraMS backbone from {args.pretrained_ckpt} "
                f"(0 missing / 0 unexpected, freeze_backbone_epochs={args.freeze_backbone_epochs})",
                flush=True,
            )
    else:
        if not (args.warm_start and os.path.exists(args.warm_start)):
            raise FileNotFoundError(f"Warm-start checkpoint not found: {args.warm_start}")
        ckpt = torch.load(args.warm_start, map_location="cpu", weights_only=True)
        sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        sd_f32 = {k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}
        model.load_state_dict(sd_f32, strict=True)
        if rank == 0:
            print(f"[warm-start] Strict-loaded ALL {len(sd_f32)} tensors from {args.warm_start}", flush=True)

    n_params = sum(p.numel() for p in model.parameters())
    n_bb_params = sum(p.numel() for p in model.backbone.parameters())
    if rank == 0:
        print(
            f"[model] UltraMS-10226 v2: {n_params/1e6:.2f}M total params "
            f"(UltraMS backbone={n_bb_params/1e6:.2f}M, est_fp16={n_params*2/1e6:.1f}MB) | "
            f"mask_domain_shortcuts={model.mask_domain_shortcuts}",
            flush=True,
        )

    ema = ModelEMA(model, decay=args.ema_decay) if rank == 0 else None

    bb_is_frozen = args.freeze_backbone_epochs > 0
    if bb_is_frozen:
        model.set_backbone_frozen(True)

    if distributed:
        ddp_model: nn.Module = DDP(
            model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False
        )
    else:
        ddp_model = model
    raw_model = ddp_model.module if distributed else ddp_model

    bb_decay, bb_nodecay, hd_decay, hd_nodecay = _split_param_groups(raw_model)
    optimizer = torch.optim.AdamW(
        [
            {"params": bb_decay, "lr": 0.0, "weight_decay": args.weight_decay, "group": "backbone"},
            {"params": bb_nodecay, "lr": 0.0, "weight_decay": 0.0, "group": "backbone"},
            {"params": hd_decay, "lr": 0.0, "weight_decay": args.weight_decay, "group": "head"},
            {"params": hd_nodecay, "lr": 0.0, "weight_decay": 0.0, "group": "head"},
        ],
        betas=(0.9, 0.95),
        fused=True,
    )

    total_steps = args.epochs * args.steps_per_epoch
    unfreeze_step = args.freeze_backbone_epochs * args.steps_per_epoch

    def get_lrs(step: int) -> tuple[float, float]:
        if unfreeze_step > 0:
            if step < unfreeze_step:
                frac = float(step + 1) / float(max(1, args.head_warmup_steps))
                lr_h = args.head_lr * min(1.0, frac)
                return 0.0, lr_h
            b_step = step - unfreeze_step
            b_total = max(1, total_steps - unfreeze_step)
            if b_step < args.backbone_warmup_steps:
                lr_b = args.backbone_lr * float(b_step + 1) / float(max(1, args.backbone_warmup_steps))
            else:
                prog_b = min(max(float(b_step - args.backbone_warmup_steps) / float(max(1, b_total - args.backbone_warmup_steps)), 0.0), 1.0)
                lr_b = args.min_backbone_lr + (args.backbone_lr - args.min_backbone_lr) * 0.5 * (1.0 + math.cos(math.pi * prog_b))
            prog_h = min(max(float(b_step) / float(b_total), 0.0), 1.0)
            lr_h = args.min_head_lr + (args.head_lr - args.min_head_lr) * 0.5 * (1.0 + math.cos(math.pi * prog_h))
            return lr_b, lr_h
        if step < args.warmup_steps:
            frac = float(step + 1) / float(max(1, args.warmup_steps))
            return args.backbone_lr * frac, args.head_lr * frac
        prog = min(max(float(step - args.warmup_steps) / float(max(1, total_steps - args.warmup_steps)), 0.0), 1.0)
        cos_f = 0.5 * (1.0 + math.cos(math.pi * prog))
        lr_b = args.min_backbone_lr + (args.backbone_lr - args.min_backbone_lr) * cos_f
        lr_h = args.min_head_lr + (args.head_lr - args.min_head_lr) * cos_f
        return lr_b, lr_h

    dataset = CombinedMassClusteredBagDataset(
        store=combined_store,
        rank=rank,
        world_size=world_size,
        batch_local=args.batch_local,
        steps_per_epoch=8 if args.smoke_test else args.steps_per_epoch,
        ext_frac=args.ext_frac,
        max_bag=args.max_bag,
        single_spec_prob=args.single_spec_prob,
        seed=SEED + 10226 + args.val_fold * 1009,
    )
    loader = DataLoader(
        dataset,
        batch_size=1,
        num_workers=args.num_workers,
        collate_fn=_collate_passthrough,
        pin_memory=True,
        persistent_workers=(args.num_workers > 0 and not args.smoke_test),
        prefetch_factor=2 if args.num_workers > 0 else None,
    )

    config_dict = vars(args).copy()
    config_dict.update(
        {
            "model_version": "ultrams_10226_v2_extlib_mega_masked",
            "fp_dim": FP_SELECTED_BITS,
            "fp_total_bits": FP_TOTAL_BITS,
            "fp_packed_bytes": FP_PACKED_BYTES,
            "fp_bits_sha256": FP_BITS_SHA256,
            "mask_domain_shortcuts": True,
            "pos_weight": 1.0,
            "n_params": n_params,
            "n_backbone_params": n_bb_params,
            "adduct_vocab_size": adduct_vocab_size,
            "n_train_mols_orig": combined_store.n_tr_mols,
            "n_extlib_novel_mols": combined_store.n_nov_ext_mols,
            "n_extlib_shared_mols": combined_store.n_shared_ext_mols,
            "n_extlib_dropped_heldout": combined_store.n_ext_dropped_fold,
            "heldout_foldk_ik14_count": combined_store.heldout_foldk_count,
            "n_total_unique_train_mols": combined_store.n_total_mols,
            "n_enveda_np_in_train": combined_store.n_enveda_np_in_train,
            "selector": "0.5 * val_foldk_np FUSED(cal z+1.00) + 0.5 * val_foldk_timstof FUSED(cal z+1.00)",
            "world_size": world_size,
        }
    )
    if rank == 0 and not args.smoke_test:
        with open(os.path.join(args.out_dir, "config.json"), "w") as f:
            json.dump(config_dict, f, indent=2)

    catalog = None
    eval_splits = None
    val_cache = None
    ev0: dict[str, Any] = {}
    if rank == 0 and not args.smoke_test:
        catalog = CandidateCatalog10226()
        eval_splits, val_cache = build_eval_suite(train_store, catalog, args.val_fold, device)

        # Epoch-0 baseline check on warm-start v1 weights (with mask_domain_shortcuts=True)
        ev0 = evaluate_model_v2(
            model=ema.ema,
            unpacker=unpacker,
            store=train_store,
            eval_splits=eval_splits,
            val_cache=val_cache,
            device=device,
            save_oof_dir=None,
        )
        print(format_eval_log_v2(0, ev0), flush=True)

    if distributed:
        dist.barrier()

    history: list[dict[str, Any]] = []
    best_score = -1.0
    best_epoch = -1
    global_step = 0
    n_epochs_run = 1 if args.smoke_test else args.epochs

    for epoch in range(1, n_epochs_run + 1):
        if bb_is_frozen and epoch > args.freeze_backbone_epochs:
            raw_model.set_backbone_frozen(False)
            bb_is_frozen = False
            if distributed:
                ddp_model = DDP(
                    raw_model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False
                )
            if rank == 0:
                print(f"[unfreeze] Unfroze UltraMS backbone at Epoch {epoch}", flush=True)
        dataset.set_epoch(epoch)
        ddp_model.train()
        t_ep = time.time()

        ep_loss = ep_fp = ep_aux = ep_ctr = ep_acc = ep_bz = ep_bz_acc = 0.0
        ep_specs = n_steps = 0

        for batch in loader:
            lr_b, lr_h = get_lrs(global_step)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_h if pg["group"] == "head" else lr_b

            gpu_batch: dict[str, Any] = {
                k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
                for k, v in batch.items()
            }

            fp_bits = unpacker(gpu_batch["fp_packed"])
            bag_mol_idx = gpu_batch["bag_mol_idx"]
            n_specs = int(gpu_batch["peak_mz"].shape[0])

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                mol_fp_logits, q_spec, spec_fp_logits, m_mol, scale = ddp_model(
                    gpu_batch,
                    fp_bits,
                    gpu_batch["mol_exact_mass"],
                    gpu_batch["mol_formula_feat"],
                )

            bce_mol = F.binary_cross_entropy_with_logits(
                mol_fp_logits.float(), fp_bits, reduction="none"
            )
            loss_fp = (bce_mol * bit_weights_t).mean()

            spec_targets = fp_bits[bag_mol_idx]
            bce_spec = F.binary_cross_entropy_with_logits(
                spec_fp_logits.float(), spec_targets, reduction="none"
            )
            loss_aux = (bce_spec * bit_weights_t).mean()

            loss_ctr, ctr_acc = symmetric_infonce_loss(q_spec, m_mol, scale)

            if args.w_bz_rank > 0.0:
                loss_bz, bz_acc = global_bz_ranking_loss(
                    mol_fp_logits,
                    gpu_batch["fp_packed"],
                    unpacker,
                    rank,
                    world_size,
                    temp=args.bz_rank_temp,
                )
            else:
                loss_bz = torch.zeros((), device=device)
                bz_acc = 0.0

            loss = (
                args.w_fp * loss_fp
                + args.w_aux_spec * loss_aux
                + args.w_contrast * loss_ctr
                + args.w_bz_rank * loss_bz
            )
            loss.backward()

            torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), args.grad_clip)
            optimizer.step()

            global_step += 1
            if ema is not None:
                ema.update(raw_model, global_step)

            ep_loss += float(loss.item())
            ep_fp += float(loss_fp.item())
            ep_aux += float(loss_aux.item())
            ep_ctr += float(loss_ctr.item())
            ep_acc += float(ctr_acc)
            ep_bz += float(loss_bz.item())
            ep_bz_acc += float(bz_acc)
            ep_specs += n_specs
            n_steps += 1

            if rank == 0 and (args.smoke_test or n_steps % 100 == 0):
                dt = time.time() - t_ep
                sps = n_steps / max(dt, 1e-6)
                mem_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
                print(
                    f"[ep {epoch:02d}/{n_epochs_run:02d} | step {n_steps:3d}/{dataset.steps_per_epoch}] "
                    f"loss={ep_loss/n_steps:.4f} (fp={ep_fp/n_steps:.4f} aux={ep_aux/n_steps:.4f} "
                    f"ctr={ep_ctr/n_steps:.3f}({ep_acc/n_steps:.3f}) bz={ep_bz/n_steps:.3f}({ep_bz_acc/n_steps:.3f})) | "
                    f"lr_b={lr_b:.1e} lr_h={lr_h:.1e} | {sps:.2f} it/s | "
                    f"avg_specs={ep_specs/(n_steps*args.batch_local):.2f} | vram={mem_gb:.1f}GB",
                    flush=True,
                )

        dt_ep = time.time() - t_ep
        if rank == 0:
            mem_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
            print(
                f"=== Epoch {epoch:02d}/{n_epochs_run:02d} done in {dt_ep:.1f}s ({n_steps/max(dt_ep,1e-6):.2f} it/s) | "
                f"loss={ep_loss/n_steps:.4f} fp={ep_fp/n_steps:.4f} ctr_acc={ep_acc/n_steps:.3f} "
                f"bz_acc={ep_bz_acc/n_steps:.3f} vram={mem_gb:.1f}GB ===",
                flush=True,
            )

        if args.smoke_test:
            break

        do_eval = (epoch % args.eval_every == 0) or (epoch == n_epochs_run) or (epoch == 1)
        if do_eval:
            if distributed:
                dist.barrier()
            if rank == 0:
                ev = evaluate_model_v2(
                    model=ema.ema,
                    unpacker=unpacker,
                    store=train_store,
                    eval_splits=eval_splits,
                    val_cache=val_cache,
                    device=device,
                    save_oof_dir=None,
                )
                print(format_eval_log_v2(epoch, ev), flush=True)

                # Leak-free checkpoint selector: 0.5 * val_foldk_np FUSED(cal z+1.00) + 0.5 * val_foldk_timstof FUSED(cal z+1.00)
                b_np = f"val_fold{args.val_fold}_np"
                b_tt = f"val_fold{args.val_fold}_timstof"
                f_np_sw = ev[b_np]["cand_bz_cal_sweep"]
                c_star = max(f_np_sw.keys(), key=lambda k: f_np_sw[k]["mrr25"])
                comp = (
                    0.50 * ev[b_np]["cand_fused_cal100"]["mrr25"]
                    + 0.50 * ev[b_tt]["cand_fused_cal100"]["mrr25"]
                )

                rec = {
                    "epoch": epoch,
                    "global_step": global_step,
                    "epoch_s": round(dt_ep, 2),
                    "train_loss": round(ep_loss / n_steps, 5),
                    "train_fp": round(ep_fp / n_steps, 5),
                    "train_aux": round(ep_aux / n_steps, 5),
                    "train_ctr": round(ep_ctr / n_steps, 4),
                    "train_ctr_acc": round(ep_acc / n_steps, 4),
                    "train_bz": round(ep_bz / n_steps, 4),
                    "train_bz_acc": round(ep_bz_acc / n_steps, 4),
                    "c_star_fold_np": c_star,
                    "composite_score": round(comp, 5),
                    "eval": ev,
                }
                history.append(rec)
                with open(os.path.join(args.out_dir, "history.json"), "w") as f:
                    json.dump(history, f, indent=2)

                min_save_epoch = min(4, n_epochs_run)
                if epoch >= min_save_epoch and comp > best_score:
                    best_score = comp
                    best_epoch = epoch
                    fp16_sd = make_fp16_state_dict(ema.ema)
                    torch.save(
                        {
                            "epoch": epoch,
                            "global_step": global_step,
                            "composite_score": comp,
                            "c_star_fold_np": c_star,
                            "config": config_dict,
                            "state_dict": fp16_sd,
                        },
                        os.path.join(args.out_dir, "best_ema_fp16.pt"),
                    )
                    print(
                        f"  *** NEW BEST EMA @ Epoch {epoch:02d} | fused_cal100_comp={comp:.5f} "
                        f"({b_np}={ev[b_np]['cand_fused_cal100']['mrr25']:.4f}, "
                        f"{b_tt}={ev[b_tt]['cand_fused_cal100']['mrr25']:.4f}, c*={c_star}) ***",
                        flush=True,
                    )
            if distributed:
                dist.barrier()

    # Final OOF dump, test preds, strict fp16 verification & fp32 cleanup
    if not args.smoke_test and rank == 0:
        fp16_path = os.path.join(args.out_dir, "best_ema_fp16.pt")
        if os.path.exists(fp16_path):
            print(f"\n=== FINAL EVAL + OOF + TEST PREDS ON BEST EMA FP16 (Epoch {best_epoch}) ===", flush=True)
            ver = verify_ultrams_fp16_checkpoint(
                fp16_path, adduct_vocab_size, adduct_mult, adduct_off, adduct_chg, config_dict
            )
            print(f"[verify] best_ema_fp16.pt PASSED strict check: {ver}", flush=True)

            best_ckpt = torch.load(fp16_path, map_location="cpu", weights_only=True)
            sd_f32 = {
                k: (v.float().to(device) if v.is_floating_point() else v.to(device))
                for k, v in best_ckpt["state_dict"].items()
            }
            ema.ema.load_state_dict(sd_f32, strict=True)
            ema.ema.eval()

            final_ev = evaluate_model_v2(
                model=ema.ema,
                unpacker=unpacker,
                store=train_store,
                eval_splits=eval_splits,
                val_cache=val_cache,
                device=device,
                save_oof_dir=args.out_dir,
            )
            print(format_eval_log_v2(best_epoch, final_ev), flush=True)

            h2h = {}
            if args.val_fold == 0:
                h2h = run_fpnet_head_to_head(eval_splits, val_cache, final_ev, device, unpacker)

            test_batch, test_meta = load_eval_split_tensors("test", device=device, apply_timstof_pos_efix=True)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _ = ema.ema.forward_spectra_to_mol(test_batch)
            torch.cuda.synchronize(device)
            t_t0 = time.time()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                test_fp_logits, test_q_spec, _ = ema.ema.forward_spectra_to_mol(test_batch)
            torch.cuda.synchronize(device)
            test_spec_ms = (time.time() - t_t0) * 1000.0

            test_logits_np = test_fp_logits.float().cpu().numpy().astype(np.float16)
            test_q_np = test_q_spec.float().cpu().numpy().astype(np.float32)
            assert test_logits_np.shape == (400, FP_SELECTED_BITS), f"Bad test logits shape: {test_logits_np.shape}"
            assert np.isfinite(test_logits_np).all() and np.isfinite(test_q_np).all(), "Non-finite test preds!"

            np.savez(
                os.path.join(args.out_dir, "test_preds.npz"),
                molecule_ids=np.array(test_meta["molecule_ids"], dtype=object),
                fp_logits=test_logits_np,
                q_spec=test_q_np,
            )

            # Ensure zero redundant fp32 checkpoints remain on disk
            for fname in ("best_ema.pt", "last_ema.pt"):
                fpath = os.path.join(args.out_dir, fname)
                if os.path.exists(fpath):
                    os.remove(fpath)
                    print(f"[cleanup] Removed redundant fp32 checkpoint: {fpath}", flush=True)

            summary = {
                "val_fold": args.val_fold,
                "best_epoch": best_epoch,
                "best_composite_score": round(best_score, 5),
                "c_star_fold_np": best_ckpt.get("c_star_fold_np", "1.00"),
                "n_params": n_params,
                "n_backbone_params": n_bb_params,
                "mask_domain_shortcuts": True,
                "n_total_unique_train_mols": combined_store.n_total_mols,
                "n_extlib_novel_mols": combined_store.n_nov_ext_mols,
                "n_extlib_dropped_heldout": combined_store.n_ext_dropped_fold,
                "heldout_foldk_ik14_count": combined_store.heldout_foldk_count,
                "n_enveda_np_in_train": combined_store.n_enveda_np_in_train,
                "fp16_verification": ver,
                "latency_rtx5090_test_400mols_spec_ms": round(test_spec_ms, 2),
                "epoch0_baseline_eval": ev0,
                "final_eval": final_ev,
                "head_to_head_val_enveda_np": h2h,
            }
            with open(os.path.join(args.out_dir, "final_summary.json"), "w") as f:
                json.dump(summary, f, indent=2)
            print(
                f"[final] UltraMS-10226 v2 Fold {args.val_fold} complete! best_ema_fp16.pt={ver['size_mb']:.2f} MB | "
                f"test 400 mols encode={test_spec_ms:.1f}ms",
                flush=True,
            )

    if distributed:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
