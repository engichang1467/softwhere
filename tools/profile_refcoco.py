"""Profile a frozen RefCOCO training snapshot in a separate four-rank process.

Replay three warmups and five forward/backward microbatches including DDP,
without optimizer writes, logging, disk fetches or validation inside the window.
The matched seed, checksum and training step are mandatory. Inputs are the
first eight full shuffled batches of the training split, staged before capture.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import torch

from tools.profile_textaware import _capture, _require, _seal


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("pilot", "data-dir", "lookwhere-checkpoint", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--cache-dir")
    parser.add_argument("--seed", type=int, choices=(42, 43), required=True)
    parser.add_argument("--arm", choices=list("ACXBD"), required=True)
    parser.add_argument("--update", type=int, required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--engineering", action="store_true")
    a = parser.parse_args(argv)
    if a.update < 1 or len(a.checkpoint_sha256) != 64 or set(a.checkpoint_sha256) - set("0123456789abcdef"):
        parser.error("A positive optimizer update and lowercase SHA-256 are required")
    if a.output.exists() or a.output.is_symlink() or any(
        a.output.resolve().is_relative_to(root.resolve()) for root in (a.pilot, a.data_dir)
    ):
        parser.error("Use a fresh output outside the pilot and dataset directories")
    return a


def check_protocol(p, engineering, audit):
    _require(p["world_size"] == 4 and p["device_type"] == "tpu" and p["dataset"] == "refcoco"
             and p["engineering"] is engineering and p["manifest"] == audit, "Wrong protocol")
    _require(p["batch_size"] > 0 and p["batch_size"] % 4 == 0 and p["grad_acc_steps"] > 0
             and p["effective_batch"] == p["batch_size"] * p["grad_acc_steps"], "Invalid batch")
    if not engineering:
        _require(p["distill_steps"] == 600 and p["max_steps"] == 2000 and p["effective_batch"] == 256,
                 "Not a matched TPU pilot")
    return p["batch_size"] // 4


def prepare(args, ctx):
    from textaware import train
    from textaware.evaluate import checkpoint_spec, restore
    from textaware.refcoco import Alignment, digest

    train.seed_all(args.seed, ctx.device)
    spec = checkpoint_spec(args, args.seed, args.arm, digest(args.lookwhere_checkpoint), update=args.update)
    _, checkpoint, identity, steps, p = spec
    local = check_protocol(p, args.engineering, digest(args.data_dir / "audit.json"))
    _require(digest(checkpoint) == args.checkpoint_sha256, "Changed checkpoint")
    model, processor = restore(spec, ctx.device, donor_prompt=args.arm == "X")
    _require(digest(checkpoint) == args.checkpoint_sha256, "Checkpoint changed during restore")
    processor.question_aware = True
    trainable = model.configure_trainable_parameters()
    _require(all(t.dtype == torch.float32 for t in trainable), "Trainable storage is not FP32")
    model.language_model.activation_checkpointing_enable(
        activation_checkpointing_kwargs={"use_reentrant": False}
    )
    model.train()
    dataset = Alignment(processor, args.data_dir, p["max_seq_len"], args.arm,
                        "engineering" if args.engineering else "fit")
    order = train.epoch_indices(len(dataset), 0, ctx.rank, ctx.world_size, args.seed)
    _require(len(dataset) >= 8 * p["batch_size"] and len(order) >= 8 * local,
             "Need eight complete global microbatches")
    batches = []
    for start in range(0, 8 * local, local):
        b = train._fixed_collate([dataset[i] for i in order[start:start + local]],
                                 pad_token_id=processor.tokenizer.pad_token_id, length=p["max_seq_len"])
        _require(b["labels"].ne(-100).any(1).all().item() and b["question_mask"].any(1).all().item()
                 and b["input_ids"].eq(model.image_token_id).sum(1).eq(1).all().item(), "Invalid prompt")
        if args.arm == "X":
            _require(all(k in b for k in ("selector_input_ids", "selector_question_mask",
                                          "selector_attention_mask"))
                     and b["selector_question_mask"].any(1).all().item(), "Missing donor prompt")
        batches.append({k: v.to(ctx.device) if v is not None else None for k, v in b.items()})
    info = dict(arm=args.arm, seed=args.seed, warmup=3, active=5, optimizer_update=args.update,
                checkpoint_sha256=args.checkpoint_sha256, head_sha256=identity["selector_sha256"],
                micro_step=steps, batch_size=p["batch_size"], grad_acc_steps=p["grad_acc_steps"],
                audit_sha256=p["manifest"], engineering=args.engineering, dataset="refcoco",
                teacher_sha256=p["teacher"], llm_revision=p["llm_revision"],
                scope="train-mode forward, backward and DDP, staged inputs, no optimizer step")
    return model, batches, info


def main(argv=None):
    args = options(argv)
    os.environ.update(HF_HUB_OFFLINE="1", WANDB_MODE="disabled")
    from textaware import train
    from device_utils import all_reduce_sum, synchronize

    ctx = train.init_distributed("tpu")
    try:
        _require(ctx.enabled and ctx.world_size == 4 and ctx.device.type == "tpu", "Need four TPU ranks")
        raw, batches, info = prepare(args, ctx)
        digest = hashlib.sha256(json.dumps(info, sort_keys=True).encode()).digest()
        local = torch.tensor(list(digest), dtype=torch.int32, device=ctx.device)
        _require(torch.equal(all_reduce_sum(local.clone()).cpu(), local.cpu() * 4), "Rank mismatch")
        model = torch.nn.parallel.DistributedDataParallel(raw)
        if ctx.is_main:
            args.output.mkdir(mode=0o700, parents=True)
        torch.distributed.barrier()
        _capture(model, batches, info, args.output, ctx)
        torch.distributed.barrier()
        failed = True
        try:
            if ctx.is_main:
                _seal(args.output, info)
            failed = False
        finally:
            status = torch.tensor([int(failed)], dtype=torch.int32, device=ctx.device)
            if all_reduce_sum(status).item() and not failed:
                raise RuntimeError("Invalid trace on rank zero")
        synchronize(ctx.device)
        torch.distributed.barrier()
    finally:
        train.cleanup_distributed()
    if ctx.is_main:
        print("Verified four XPlanes and four traces", flush=True)


if __name__ == "__main__":
    main()
