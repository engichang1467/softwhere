"""Flamingo-style caption alignment for the TextAware VLM.

Ported from expedition-tayavision ``pipeline/train_flamingo.py`` (commit
7e088f1), made device-agnostic for TPU v6e, CUDA and CPU. Only the resampler,
the gated cross-attention blocks and the ``<image>`` marker offset train. The
vision tower and the language model stay frozen. The tanh gates start at zero,
so step 0 is exactly the frozen text-only LLM.

  python -m textaware.train --data-dir /mnt/data/llava-pretrain
  torchrun --nproc_per_node=4 -m textaware.train --data-dir ... (multi-chip)
  python -m textaware.train --resampler perceiver ...          (ablation)
"""

from __future__ import annotations

import argparse
import json
import math
import uuid
from functools import partial
from pathlib import Path

import torch
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

import textaware  # noqa: F401  (puts lookwhere/ on sys.path)
from device_utils import (
    amp_autocast,
    cleanup_distributed,
    get_amp_dtype,
    init_distributed,
    load_state_dict_cpu,
    make_grad_scaler,
    save_checkpoint_cpu,
    seed_all,
)
from wandb_xprof import init_wandb_run


def parse_args(argv=None):
    from textaware.config import DEFAULT_LLM, LLM_NAMES

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True, help="LLaVA-Pretrain root with blip_laion_cc_sbu_558k.json")
    p.add_argument("--output-dir", default="personal/textaware")
    p.add_argument("--resume", default=None, help="run id under --output-dir to resume")
    p.add_argument("--device", default=None, help="tpu | cuda | cpu (default: softwhere_config)")
    p.add_argument("--llm", choices=tuple(LLM_NAMES), default=DEFAULT_LLM)
    p.add_argument("--cache-dir", help="Hugging Face cache for pretrained models and tokenizers")
    p.add_argument("--lookwhere-checkpoint", help="Use sparse DINOv2 from lookwhere_dinov2.pt")
    p.add_argument("--selector-head", help="Optional pretrained TokenLearner SR head state dict")
    # Resampler
    p.add_argument("--selection-mode", choices=("image_only", "question_aware"), default="image_only")
    p.add_argument("--resampler", choices=("softwhere", "perceiver"), default="softwhere")
    p.add_argument("--num-foveal-tokens", type=int)
    p.add_argument("--softwhere-variant", choices=("v10", "v11"), default="v10")
    p.add_argument("--softwhere-agg", choices=("max", "mean", "logsumexp"), default="max")
    p.add_argument("--topk-patches", type=int, help="Default 72 for LookWhere, 32 for SigLIP2")
    p.add_argument("--nms-min-dist", type=int, default=2)
    p.add_argument("--num-latent-tokens", type=int, default=64)
    p.add_argument("--perceiver-depth", type=int, default=2)
    # Cross-attention
    p.add_argument("--cross-attn-every-n-layers", type=int, default=4)
    p.add_argument("--xattn-heads", type=int, default=8)
    p.add_argument("--xattn-head-dim", type=int, default=64)
    # Optimisation
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=8, help="global micro-batch")
    p.add_argument("--grad-acc-steps", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--warmup-ratio", type=float, default=0.03)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--diversity-loss-weight", type=float)
    p.add_argument("--max-seq-len", type=int, default=2048)
    p.add_argument("--max-steps", type=int, default=0, help="stop after this many optimiser steps (0 = all)")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--save-steps", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--wandb-project", default="softwhere-textaware")
    p.add_argument("--wandb-mode", default=None)
    args = p.parse_args(argv)
    if args.diversity_loss_weight is None:
        args.diversity_loss_weight = 0.0 if args.lookwhere_checkpoint else 0.1
    return args


def build_model_config(args):
    from textaware.config import LLM_NAMES, TextAwareConfig

    return TextAwareConfig(
        llm_model_name=LLM_NAMES[args.llm],
        cache_dir=args.cache_dir,
        lookwhere_checkpoint=args.lookwhere_checkpoint,
        selector_head=args.selector_head,
        selection_mode=args.selection_mode,
        resampler_type=args.resampler,
        num_foveal_tokens=args.num_foveal_tokens,
        softwhere_variant=args.softwhere_variant,
        softwhere_agg=args.softwhere_agg,
        softwhere_topk_patches=args.topk_patches,
        softwhere_nms_min_dist=args.nms_min_dist,
        num_latent_tokens=args.num_latent_tokens,
        perceiver_depth=args.perceiver_depth,
        cross_attn_every_n_layers=args.cross_attn_every_n_layers,
        xattn_num_heads=args.xattn_heads,
        xattn_head_dim=args.xattn_head_dim,
    )


def _unwrap(model):
    return model.module if isinstance(model, DDP) else model


def save_trainable(path, model, optimizer, lr_scheduler, step: int) -> None:
    """Save only the trainable Flamingo stack plus optimiser state, on CPU."""
    raw = _unwrap(model)
    save_checkpoint_cpu(
        {
            "step": step,
            "llm_model_name": raw.config.llm_model_name,
            "llm_revision": raw.config.llm_revision,
            "resampler": raw.resampler.state_dict(),
            "xattn_blocks": raw.xattn_blocks.state_dict(),
            "media_marker_delta": raw.media_marker_delta,
            "optimizer": optimizer.state_dict(),
            "lr_scheduler": lr_scheduler.state_dict(),
        },
        path,
    )


def load_trainable(model, ckpt: dict) -> None:
    """Restore the trainable stack in place.

    In-place loads stay visible through the decoder wrappers, which hold
    unregistered references to the xattn blocks.
    """
    raw = _unwrap(model)
    if "llm_model_name" not in ckpt and raw.language_model.config.model_type == "qwen3":
        raise ValueError("Legacy checkpoints predate Qwen3. Specify the original Tiny Aya --llm base or global.")
    if "llm_model_name" in ckpt and (ckpt["llm_model_name"], ckpt.get("llm_revision")) != (
        raw.config.llm_model_name, raw.config.llm_revision
    ):
        raise ValueError("Checkpoint language model or revision differs from the requested backbone")
    raw.resampler.load_state_dict(ckpt["resampler"])
    raw.xattn_blocks.load_state_dict(ckpt["xattn_blocks"])
    delta = ckpt.get("media_marker_delta")
    if delta is not None and raw.media_marker_delta is not None:
        with torch.no_grad():
            raw.media_marker_delta.copy_(delta)


def latest_checkpoint(run_dir: Path) -> Path | None:
    ckpts = sorted(run_dir.glob("checkpoint_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
    return ckpts[-1] if ckpts else None


def build_lr_scheduler(optimizer, total_steps: int, warmup_ratio: float, lr: float):
    """Linear warmup then cosine decay to 1% of the peak learning rate."""
    warmup = int(total_steps * warmup_ratio)
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[
            torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1e-8 / lr, total_iters=warmup),
            torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, total_steps - warmup), eta_min=lr * 0.01
            ),
        ],
        milestones=[warmup],
    )


def epoch_indices(n: int, epoch: int, rank: int, world_size: int, seed: int) -> list[int]:
    """This rank's shuffled sample order for ``epoch``, reproducible on resume."""
    sampler = DistributedSampler(range(n), num_replicas=world_size, rank=rank, shuffle=True, seed=seed)
    sampler.set_epoch(epoch)
    return list(sampler)


def main(argv=None):
    args = parse_args(argv)
    from textaware.data import AlignmentDataset, FlamingoProcessor, collate_fn
    from textaware.model import TextAwareForConditionalGeneration

    dist_ctx = init_distributed(args.device)
    device = dist_ctx.device
    seed_all(args.seed, device)
    if args.batch_size % dist_ctx.world_size:
        raise ValueError(f"--batch-size {args.batch_size} must divide by world size {dist_ctx.world_size}")
    per_rank_bs = args.batch_size // dist_ctx.world_size

    run_id = args.resume or uuid.uuid4().hex
    run_dir = Path(args.output_dir) / run_id
    model_config = build_model_config(args)
    compute_dtype = get_amp_dtype(device)
    model_config.dtype = compute_dtype
    if dist_ctx.is_main:
        run_dir.mkdir(parents=True, exist_ok=True)
        # Snapshot the pretrained sources before model construction embeds their configs.
        run_config = {"args": vars(args), "model_config": model_config.to_dict()}
        print(f"run {run_id} on {device} x{dist_ctx.world_size}, per-rank batch {per_rank_bs}")

    model = TextAwareForConditionalGeneration(model_config)
    processor = FlamingoProcessor(model_config)
    model.setup_tokenizer(processor.tokenizer)  # registers <image>, resizes embeddings
    trainable = model.configure_trainable_parameters()

    model.to(device)
    if not model_config.lookwhere_checkpoint:
        model.vision_encoder.to(dtype=compute_dtype)
    model.language_model.to(dtype=compute_dtype)
    model.language_model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    if dist_ctx.is_main:
        n_train = sum(p.numel() for p in trainable)
        print(
            f"{args.resampler}: {model.num_media_tokens} media tokens/image, "
            f"xattn at layers {model.xattn_layer_indices}, {n_train / 1e6:.1f}M trainable"
        )
    raw = model
    if dist_ctx.enabled:
        model = DDP(model, device_ids=[dist_ctx.local_rank] if device.type == "cuda" else None)

    dataset = AlignmentDataset(processor, args.data_dir, args.max_seq_len)
    steps_per_epoch = math.ceil(math.ceil(len(dataset) / dist_ctx.world_size) / per_rank_bs)
    total_opt_steps = args.epochs * steps_per_epoch // args.grad_acc_steps
    if args.max_steps:
        total_opt_steps = min(total_opt_steps, args.max_steps)

    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    lr_scheduler = build_lr_scheduler(optimizer, total_opt_steps, args.warmup_ratio, args.lr)
    scaler = make_grad_scaler(device)

    step = 0  # micro-steps completed
    ckpt_path = latest_checkpoint(run_dir) if args.resume else None
    if ckpt_path is not None:
        ckpt = load_state_dict_cpu(ckpt_path)
        load_trainable(model, ckpt)
        optimizer.load_state_dict(ckpt["optimizer"])
        lr_scheduler.load_state_dict(ckpt["lr_scheduler"])
        step = ckpt["step"]
        if dist_ctx.is_main:
            print(f"resumed {ckpt_path} at micro-step {step}")

    # Validate a resumed checkpoint before replacing the original run metadata.
    if dist_ctx.is_main:
        (run_dir / "config.json").write_text(
            json.dumps(run_config, indent=2, default=str)
        )
    collate = partial(collate_fn, pad_token_id=processor.tokenizer.pad_token_id)
    model.train()
    acc = {k: torch.zeros((), device=device) for k in ("loss", "ce_loss", "diversity_loss", "spatial_kl")}

    with init_wandb_run(
        name=run_id,
        job_type="textaware-align",
        device=device,
        config={**vars(args), **model_config.to_dict()},
        project=args.wandb_project,
        mode=args.wandb_mode,
        enabled=dist_ctx.is_main,
        run_id=run_id,
        resume="allow",
    ) as run:
        done = False
        for epoch in range(step // steps_per_epoch, args.epochs):
            indices = epoch_indices(len(dataset), epoch, dist_ctx.rank, dist_ctx.world_size, args.seed)
            skip = step - epoch * steps_per_epoch
            loader = DataLoader(
                dataset,
                batch_size=per_rank_bs,
                sampler=indices[skip * per_rank_bs:],
                collate_fn=collate,
                num_workers=args.num_workers,
                pin_memory=(device.type == "cuda"),
                persistent_workers=args.num_workers > 0,
            )
            for batch in loader:
                batch = {k: v.to(device, non_blocking=True) if v is not None else None for k, v in batch.items()}
                with amp_autocast(device):
                    out = model(**batch, use_cache=False)
                    ce = out.loss.float() / args.grad_acc_steps
                    div = out.diversity_loss.float() / args.grad_acc_steps
                kl = out.spatial_kl / args.grad_acc_steps if out.spatial_kl is not None else ce.new_zeros(())
                loss = ce + kl + args.diversity_loss_weight * div
                scaler.scale(loss).backward()
                for k, v in (("loss", loss), ("ce_loss", ce), ("diversity_loss", div), ("spatial_kl", kl)):
                    acc[k] += v.detach()
                step += 1

                if step % args.grad_acc_steps:
                    continue
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                lr_scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step = step // args.grad_acc_steps

                if dist_ctx.is_main:
                    log = {f"train/{k}": v.item() for k, v in acc.items()}
                    log.update({
                        "train/step": opt_step,
                        "train/grad_norm": grad_norm.item(),
                        "train/lr": lr_scheduler.get_last_lr()[0],
                        **{f"train/{k}": v for k, v in raw.gate_values().items()},
                    })
                    if run is not None:
                        run.log(log)
                    print(f"epoch {epoch} step {opt_step} loss {log['train/loss']:.4f}", flush=True)
                    if opt_step % args.save_steps == 0:
                        save_trainable(run_dir / f"checkpoint_{step}.pt", model, optimizer, lr_scheduler, step)
                for v in acc.values():
                    v.zero_()
                if args.max_steps and opt_step >= args.max_steps:
                    done = True
                    break
            if done:
                break

        if dist_ctx.is_main:
            save_trainable(run_dir / f"checkpoint_{step}.pt", model, optimizer, lr_scheduler, step)
            print(f"saved {run_dir / f'checkpoint_{step}.pt'}")
    cleanup_distributed()


if __name__ == "__main__":
    main()
