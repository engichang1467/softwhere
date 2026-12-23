"""Replay only verified localized pilots. No optimizer step, logging or fresh imagery."""
from argparse import Namespace
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist

import textaware  # noqa: F401
from device_utils import all_reduce_sum, cleanup_distributed, get_amp_dtype, init_distributed
from textaware import data, train
from textaware.evaluate import restore
from textaware.mixed_regions import collate_mixed
from textaware.pilot import digest
from textaware.region_model import RegionModel
from textaware.region_protocol import RegionPlan, configuration, require
from tools.profile_textaware import _capture, _seal
from tools.replay_textaware import _panel, _score, _consensus, _write, verify
from tools.textaware_recovery_audit import _bytes, _json, _sha
from tools.train_textaware_regions import parser

PANELS = {
    "color": "4ea9ef758fc1d7823ea81bc45b7d55ac667eaa9e31f9aa86e68b7bc86735d532",
    "relation": "a56cf15fa69a0129c75fe362f4c83b97e7342b569deb62ab098af5aa78eb16f9",
    "smoke": "a34954f9c71814f0b10249c64f51ea3348c282f16418b896c7c8c33cf03d029b",
}


def verified(opts):
    """The post-training audit is mandatory even for read-only profiling."""
    from tools.audit_textaware_regions import audit
    require(opts.receipt.is_file() and not opts.receipt.is_symlink(), "Missing training receipt")
    signed = _json(opts.receipt)
    report = audit(opts)
    tag = opts.trial + str(opts.seed)
    ck = opts.output / tag / f"checkpoint_{opts.stop*64}.pt"
    require(_bytes(signed) == _bytes(report) and signed["updates"] == opts.stop
            and signed["microbatches"] == opts.stop * 64 and digest(ck) == signed["checkpoint_sha256"]
            and signed["pilot"]["trial"] == opts.trial and signed["pilot"]["seed"] == opts.seed,
            "Checkpoint or receipt changed")
    return report, ck


def profile(opts, report, path, settings, ctx):
    """Five active mixed microsteps after three warmups, no parameters updated."""
    cfg = train.build_model_config(settings)
    cfg.dtype = get_amp_dtype(ctx.device)
    model = RegionModel(cfg)
    processor = data.FlamingoProcessor(cfg)
    processor.question_aware = True
    model.setup_tokenizer(processor.tokenizer)
    model.to(ctx.device)
    model.language_model.to(dtype=cfg.dtype)
    model.configure_trainable_parameters()
    model.language_model.activation_checkpointing_enable(
        activation_checkpointing_kwargs={"use_reentrant": False})
    model.pilot = report["pilot"]
    train.load_trainable(model, train.load_state_dict_cpu(path))
    model.train()
    mix = RegionPlan(opts.trial, opts.seed, opts.panels, opts.root)
    dataset = mix.mix(data.AlignmentDataset(processor, opts.captions, 129), ctx)
    require(mix.order == report["pilot"]["order_sha256"], "Profile input order changed")
    batches = []
    for key in dataset.indices(0)[:8]:
        batch = collate_mixed([dataset[key]], pad_token_id=processor.tokenizer.pad_token_id, length=128)
        mix.prepare(batch, key)
        batches.append({k: v.to(ctx.device) for k, v in batch.items()})
    info = dict(arm=opts.trial, seed=opts.seed, world_size=4, batch_size=4, grad_acc_steps=64,
                active=5, warmup=3, localized_active=2, optimizer_updates=0, fixed_padding=True,
                phase="localized_training_replay", updates_at_restore=opts.stop,
                checkpoint_sha256=digest(path), selector_sha256=settings.head_digest,
                order_sha256=mix.order)
    _consensus(info, ctx)
    ddp = torch.nn.parallel.DistributedDataParallel(model)
    _capture(ddp, batches, info, opts.result, ctx)
    dist.barrier()
    failed = True
    try:
        if ctx.is_main:
            _seal(opts.result, info)
        failed = False
    finally:
        status = torch.tensor([int(failed)], dtype=torch.int32, device=ctx.device)
        if all_reduce_sum(status).item() and not failed:
            raise RuntimeError("Profile failed verification")


def _rank_bindings(registration, shards):
    """Bind each verified JSONL digest and its counters to the trial and checkpoint."""
    require(len(shards) == registration["world_size"] == 4, "Incomplete localized ranks")
    # Registration is fixed before scoring. Never include the completion itself.
    return [_sha(dict(registration=registration, rank=rank, receipt=receipt))
            for rank, receipt in enumerate(shards)]


def restore_localized(settings, path, report, device):
    """Restore a verified localized fit with its original caption protocol."""
    require(settings.dataset == "llava-pretrain" and not settings.engineering,
            "Localized replay requires LLaVA settings")
    settings.selector_head = None
    cfg = train.build_model_config(settings)
    protocol = {"dataset": settings.dataset, "development_only": True}
    return restore((cfg, path, report["pilot"], report["microbatches"], protocol), device)


def score(opts, report, path, settings, ctx):
    """Pass native LayerNorm/connector inputs at inference, including for LX."""
    start = time.perf_counter()
    smoke = opts.panel == "smoke"
    require(smoke or opts.stop == 128, "Partial fit is smoke-only")
    manifest = (opts.panels.parent if smoke else opts.panels) / (opts.panel + ".jsonl")
    args = Namespace(manifest=manifest, manifest_sha256=PANELS[opts.panel], root=opts.root,
                     dense=not smoke, budgets=[72], mode="smoke" if smoke else "score")
    rows = _panel(args)
    model, processor = restore_localized(settings, path, report, ctx.device)
    model.language_model.to(dtype=torch.bfloat16)
    model.eval()
    reg = dict(arm=settings.arm, trial=opts.trial, seed=opts.seed, checkpoint_sha256=digest(path),
               teacher_sha256=digest(opts.lookwhere_checkpoint), pilot_updates=opts.stop,
               horizon=2000, development_only=True, image_count=len(rows),
               manifest_sha256=args.manifest_sha256, budgets=[72], mode=args.mode,
               dense=args.dense, world_size=4)
    require(reg["checkpoint_sha256"] == report["checkpoint_sha256"], "Checkpoint changed")
    _consensus(reg, ctx)
    if ctx.is_main:
        _write(opts.result / "registration.json", reg)
    dist.barrier()
    _score(model, processor, args, opts.result, rows, opts.seed, settings.arm, ctx)
    dist.barrier()
    if ctx.is_main:
        shards, _ = verify(opts.result, reg, rows)
        require(digest(args.manifest) == reg["manifest_sha256"], "Manifest changed")
        _write(opts.result / "complete.json", dict(
            reg, rank_bindings_sha256=_rank_bindings(reg, shards),
            elapsed_s=time.perf_counter() - start, max_shard_s=max(s["wall_s"] for s in shards),
            decodes=sum(s["decodes"] for s in shards)))
    dist.barrier()


def main():
    p = parser()
    p.add_argument("--panel", required=True, choices=tuple(PANELS) + ("profile",))
    p.add_argument("--receipt", required=True, type=Path)
    p.add_argument("--result", required=True, type=Path)
    opts = p.parse_args()
    require(not opts.result.exists() and not opts.result.is_symlink()
            and opts.result.name == opts.trial + str(opts.seed), "New tagged folder required")
    for path in (opts.pilot, opts.output, opts.root, opts.panels, opts.captions):
        require(not opts.result.resolve().is_relative_to(path.resolve()), "Keep inputs immutable")
    require(opts.stop == 128 or opts.panel == "smoke", "Need completed localized pilot")
    os.environ.update(HF_HUB_OFFLINE="1", WANDB_MODE="disabled")
    settings = configuration(opts)
    report, path = verified(opts)
    ctx = init_distributed("tpu")
    try:
        require(ctx.enabled and ctx.world_size == 4 and ctx.device.type == "tpu", "Need four TPU ranks")
        train.seed_all(opts.seed, ctx.device)
        _consensus((report["checkpoint_sha256"], opts.panel, str(opts.result)), ctx)
        if ctx.is_main:
            opts.result.mkdir(mode=0o700, parents=True)
        dist.barrier()
        if opts.panel == "profile":
            profile(opts, report, path, settings, ctx)
        else:
            score(opts, report, path, settings, ctx)
        require(digest(path) == report["checkpoint_sha256"], "Post-replay checksum mismatch")
    finally:
        cleanup_distributed()
    if ctx.is_main:
        print(f"Verified {opts.trial}{opts.seed} {opts.panel} on four ranks")


if __name__ == "__main__":
    main()
