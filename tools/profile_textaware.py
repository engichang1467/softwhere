"""Replay a registered TextAware pilot checkpoint in a fresh four-rank process.

Stage S completes 600 updates. A-D stop at 128 on a 2,000-update schedule.
The saved training arguments must certify this stop. Never select the latest file.

One annotation = one train-mode forward and backward with DDP reduction.
The first shuffled global microbatches of epoch zero are staged before
capture. No optimizer, clipping, answer check, logging or checkpoint writes.
The private output is usable only after a zero launcher exit and capture.json.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch


DISTILL_UPDATES = 600
ALIGNMENT_STOP = 128
ALIGNMENT_HORIZON = 2000


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    from textaware.precision import RESTORE_MODES

    p.add_argument("--trainable-precision", choices=RESTORE_MODES, default="auto")
    p.add_argument("--pilot-dir", "--pilot", type=Path, required=True, help="Parent of seed-42 and seed-43")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--lookwhere-checkpoint", type=Path, required=True)
    p.add_argument("--cache-dir", type=Path)
    p.add_argument("--output", type=Path, required=True, help="Fresh private profile directory")
    p.add_argument("--arm", choices=list("SABCD"), required=True)
    p.add_argument("--seed", type=int, choices=(42, 43), required=True)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--active", type=int, choices=range(1, 6), default=5)
    p.add_argument("--checkpoint-sha256", help="Optional pin of distill.pt or checkpoint_8192.pt")
    args = p.parse_args(argv)
    if args.warmup < 1:
        p.error("At least one warmup is required")
    return args


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _file(path):
    _require(path.is_file() and not path.is_symlink() and path.stat().st_size, "Missing or unsafe pilot file")
    return path


def _read_state(path, expected=None):
    # Bind the digest and deserialization to one open file, even across an atomic rename.
    with _file(path).open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        _require(expected is None or checksum == expected, "Checkpoint digest mismatch")
        stream.seek(0)
        return torch.load(stream, map_location="cpu", weights_only=True), checksum


def _verify_stack(expected, saved):
    _require(expected.keys() == saved.keys(), "Incomplete state dict")
    for name, t in expected.items():
        x = saved[name]
        _require(isinstance(x, torch.Tensor) and x.shape == t.shape and x.dtype == t.dtype
                 and torch.isfinite(x).all().item(), "Invalid trainable tensor")


def _check_boundary(optimizer, scheduler, completed, horizon):
    """Check optimizer position and the actual serialized warmup/cosine horizon."""
    from textaware.train import check_pilot_update

    check_pilot_update(optimizer, scheduler, completed)
    warmup = int(.03 * horizon)
    parts = scheduler.get("_schedulers", [])
    _require(scheduler.get("_milestones") == [warmup] and len(parts) == 2
             and parts[0].get("total_iters") == warmup
             and parts[1].get("T_max") == horizon - warmup
             and parts[1].get("last_epoch") == completed - warmup,
             "Wrong pilot scheduler horizon or progress")


def _checkpoint(args, ctx):
    """Bind final state to the pilot, frozen inputs and complete optimizer boundary."""
    from textaware import pilot, train
    from textaware.config import QWEN3_REVISION, TextAwareConfig

    folder = args.pilot_dir / f"seed-{args.seed}"
    path = _file(folder / "protocol.json")
    raw_protocol = path.read_bytes()
    spec = json.loads(raw_protocol)
    study_id = spec.pop("study_id")
    manifest = args.data_dir / "blip_laion_cc_sbu_558k.json"
    _require(spec["manifest"] == _sha(manifest) and spec["teacher"] == _sha(args.lookwhere_checkpoint),
             "Changed training manifest or teacher")
    _require(all(type(spec[k]) is int and spec[k] > 0 for k in (
        "batch_size", "grad_acc_steps", "examples", "max_steps", "distill_steps", "max_seq_len"))
        and spec["seed"] == args.seed and spec["llm_revision"] == QWEN3_REVISION
        and spec["world_size"] == ctx.world_size == 4 and spec["device_type"] == ctx.device.type
        and spec["batch_size"] % ctx.world_size == 0
        and spec["effective_batch"] == spec["grad_acc_steps"] * spec["batch_size"]
        and (spec["sites"], spec["maps"], spec["distance"]) == (72, 4, 2), "Pilot protocol mismatch")
    _require((spec["distill_steps"], spec["max_steps"]) == (DISTILL_UPDATES, ALIGNMENT_HORIZON)
             and (spec["batch_size"], spec["grad_acc_steps"]) == (4, 64) and spec["warmup_ratio"] == .03,
             "Wrong registered pilot horizon or microbatch shape")
    n = args.warmup + args.active
    _require(n <= spec["grad_acc_steps"] and n * spec["batch_size"] <= spec["examples"],
             "Replay exceeds one accumulation window or the unpadded epoch")
    shared = _file(folder / "selector.pt")
    common = _file(folder / "distill.pt")
    pin = args.checkpoint_sha256
    distill, distill_hash = _read_state(common, pin if args.arm == "S" else None)
    _check_boundary(distill["optimizer"], distill["scheduler"], DISTILL_UPDATES, DISTILL_UPDATES)
    head, selector_hash = _read_state(shared)
    _require(distill["protocol"] == spec and type(distill["step"]) is int
             and distill["step"] == distill["scheduler"]["last_epoch"] == spec["distill_steps"],
             "Incomplete or mismatched distillation")
    _verify_stack(head, distill["head"])
    _require(head and all(torch.equal(x, distill["head"][k]) for k, x in head.items()),
             "Selector differs from completed distillation")
    identity = dict(seed=args.seed, selector_sha256=selector_hash, arm=args.arm)
    info = dict(**identity, protocol_sha256=hashlib.sha256(raw_protocol).hexdigest(), distill_sha256=distill_hash,
                batch_size=spec["batch_size"],
                grad_acc_steps=spec["grad_acc_steps"], warmup=args.warmup, active=args.active,
                optimizer_updates=0, world_size=ctx.world_size)
    if args.arm == "S":
        config = TextAwareConfig(lookwhere_checkpoint=str(args.lookwhere_checkpoint),
                                 softwhere_variant=spec["variant"], softwhere_agg=spec["aggregation"])
        checksum, state = distill_hash, head
        info.update(dtype="torch.float32", updates_at_restore=distill["step"],
                    schedule_updates=spec["distill_steps"])
    else:
        run = folder / f"{folder.name}-{args.arm}"
        settings = json.loads(_file(run / "config.json").read_bytes())["args"]
        # train.run_alignment records the pause in config.json, separately
        # from schedule["updates"]. Its checkpoint filename counts microbatches.
        completed = settings.get("stop_after_updates")
        _require(type(completed) is int and completed == ALIGNMENT_STOP
                 and type(settings["max_steps"]) is int and settings["max_steps"] == ALIGNMENT_HORIZON,
                 "Expected the registered stop at 128 of 2000 alignment updates")
        mode, connector = pilot.ARMS[args.arm]
        _require(settings["arm"] == args.arm and settings["head_digest"] == identity["selector_sha256"]
                 and settings["wandb_id"] == f"{study_id}-{args.arm}" and settings["llm"] == "qwen3"
                 and (settings["selection_mode"], settings["connector_type"]) == (mode, connector)
                 and settings["diversity_loss_weight"] == 0, "Wrong alignment arm or shared selector")
        schedule = {k: spec[k] for k in ("max_seq_len", "seed", "batch_size", "grad_acc_steps",
                                          "lr", "weight_decay", "warmup_ratio", "max_grad_norm")}
        _require(all(settings[k] == v for k, v in schedule.items())
                 and all(settings[k] == spec[k] for k in ("max_steps", "distill_steps",
                         "cross_attn_every_n_layers", "xattn_heads", "xattn_head_dim")),
                 "Alignment settings differ from pilot")
        dtype = train.get_amp_dtype(ctx.device)
        schedule.update(updates=spec["max_steps"], fixed_padding=settings["fixed_padding"],
                        dtype=str(dtype), world_size=ctx.world_size, diversity_loss_weight=0.0)
        settings.update(lookwhere_checkpoint=str(args.lookwhere_checkpoint),
                        selector_head=str(shared), cache_dir=str(args.cache_dir) if args.cache_dir else None)
        config = train.build_model_config(argparse.Namespace(**settings))
        config.dtype = dtype
        _require((config.num_foveal_tokens, config.softwhere_topk_patches, config.softwhere_nms_min_dist,
                  config.softwhere_variant, config.softwhere_agg) == (4, 72, 2, spec["variant"], spec["aggregation"]),
                 "Different sparse selection configuration")
        steps = completed * spec["grad_acc_steps"]
        checkpoint = _file(run / f"checkpoint_{steps}.pt")
        state, checksum = _read_state(checkpoint, pin)
        _require(state["pilot"] == identity and state["llm_model_name"] == config.llm_model_name
                 and state["llm_revision"] == config.llm_revision, "Checkpoint model identity mismatch")
        _require(type(state["step"]) is int and state["step"] == steps
                 and state["grad_acc_steps"] == spec["grad_acc_steps"] and state.get("schedule") == schedule
                 and state["lr_scheduler"]["last_epoch"] == completed,
                 "Incomplete checkpoint or wrong schedule")
        _check_boundary(state.pop("optimizer"), state["lr_scheduler"], completed, schedule["updates"])
        info.update(dtype=str(dtype), updates_at_restore=completed, schedule_updates=schedule["updates"],
                    fixed_padding=schedule["fixed_padding"], max_seq_len=spec["max_seq_len"])
    info["microbatches_at_restore"] = info["updates_at_restore"] * info["grad_acc_steps"]
    info["checkpoint_sha256"] = checksum
    return config, state, manifest, spec["examples"], info


def _batches(dataset, info, rank, device, model, tokenizer):
    """Use the same full, non-padded sampler prefix as the pilot on each rank."""
    from textaware import data, train

    local = info["batch_size"] // info["world_size"]
    n = info["warmup"] + info["active"]
    order = train.epoch_indices(len(dataset), 0, rank, info["world_size"], info["seed"])[:local*n]
    _require(len(set(order)) == local*n, "Incomplete replay subset")
    batches = []
    for start in range(0, len(order), local):
        items = [dataset[i] for i in order[start:start+local]]
        if info["arm"] == "S":
            batches.append(torch.stack(items).to(device))
            continue
        pad = tokenizer.pad_token_id
        batch = (train._fixed_collate(items, pad_token_id=pad, length=info["max_seq_len"])
                 if info["fixed_padding"] else data.collate_fn(items, pad_token_id=pad))
        valid = (batch["question_mask"].any(1) & batch["input_ids"].eq(model.image_token_id).sum(1).eq(1)
                 & batch["labels"].ne(-100).any(1))
        _require(valid.all().item() and len(batch["pixel_values"]) == local, "Invalid alignment example")
        batches.append({k: v.to(device) for k, v in batch.items()})
    return batches


def _prepare(args, ctx):
    from textaware import data, pilot, train
    from textaware.model import TextAwareForConditionalGeneration

    config, state, manifest, examples, info = _checkpoint(args, ctx)
    train.seed_all(args.seed, ctx.device)
    if args.arm == "S":
        # SpatialDistiller keeps the teacher in eval mode and the student in train mode.
        raw = pilot.SpatialDistiller(config)
        _verify_stack(raw.head.state_dict(), state)
        raw.head.load_state_dict(state)
        raw.to(ctx.device)
        dataset, tokenizer = pilot.Images(manifest), None
    else:
        raw = TextAwareForConditionalGeneration(config)
        raw.pilot = dict(arm=args.arm, seed=args.seed, selector_sha256=info["selector_sha256"])
        processor = data.FlamingoProcessor(config)
        processor.question_aware = True
        tokenizer = processor.tokenizer
        raw.setup_tokenizer(tokenizer)
        _require(not info["fixed_padding"] or tokenizer.pad_token_id not in (None, raw.image_token_id),
                 "Invalid padding token for alignment")
        raw.configure_trainable_parameters()
        # Validate the original CPU tensors before copying. Historical B/D
        # profiles need their BF16 blocks back after the #67 training setup.
        train.load_trainable(raw, state, precision=args.trainable_precision)
        info.update(trainable_precision=args.trainable_precision, restored_precision=raw.restored_precision)
        raw.to(ctx.device)
        raw.language_model.to(dtype=config.dtype)
        if hasattr(raw.language_model, "activation_checkpointing_enable"):
            raw.language_model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
        else:
            raw.language_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        raw.train()
        dataset = data.AlignmentDataset(processor, args.data_dir, info["max_seq_len"] + int(info["fixed_padding"]))
    del state
    _require(len(dataset) == examples, "Dataset cardinality mismatch")
    batches = _batches(dataset, info, ctx.rank, ctx.device, raw, tokenizer)
    return raw, batches, info


def _backward(model, batch, info, device):
    from textaware.train import amp_autocast

    scale = info["grad_acc_steps"]
    if info["arm"] == "S":
        loss = model(batch) / scale
    else:
        with amp_autocast(device):
            out = model(**batch, use_cache=False)
            ce = out.loss.float() / scale
            div = out.diversity_loss.float() / scale
        loss = ce + out.spatial_kl / scale + 0.0 * div
    loss.backward()
    return loss.detach()


def _capture(model, batches, info, output, ctx):
    from device_utils import synchronize
    from wandb_xprof import XProfCapture

    n = info["warmup"] + info["active"]
    _require(len(batches) == n, "Wrong microbatch count")
    label = f"textaware_{info['arm']}_r{ctx.rank}"
    model.zero_grad(set_to_none=True)
    synchronize(ctx.device)
    if ctx.enabled:
        torch.distributed.barrier()
    losses = []
    with XProfCapture(ctx.device, label, n, enabled=True, start_step=info["warmup"],
                      active_steps=info["active"], profile_dir=output / f"rank-{ctx.rank}") as trace:
        for i, batch in enumerate(batches):
            # The wrapper synchronizes inside each active annotation. Warmup
            # uses the same computation with an explicit drain before capture.
            if i < info["warmup"]:
                losses.append(_backward(model, batch, info, ctx.device))
                synchronize(ctx.device)
            else:
                with trace.step_context(i, label=label):
                    losses.append(_backward(model, batch, info, ctx.device))
    synchronize(ctx.device)
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    _require(grads and all(g is not None for g in grads), "Missing replay gradient")
    norms = torch.stack([g.detach().float().norm() for g in grads])
    _require(torch.isfinite(torch.stack(losses)).all().item() and torch.isfinite(norms).all().item()
             and norms.max().item() > 0, "Invalid replay loss or gradients")
    model.zero_grad(set_to_none=True)


def _seal(output, info):
    """Rank zero checks original Kineto markers against the requested capture."""
    from tools.textaware_profile_figures import _read, _timing

    records = []
    expected = (f"textaware_{info['arm']}", info["warmup"], info["active"])
    for rank in range(4):
        folder = output / f"rank-{rank}"
        _, plane = _read(folder, "*.xplane.pb")
        _, trace = _read(folder, "*.trace.json")
        signature, _ = _timing(json.loads(trace), rank)
        _require(signature == expected, "Missing or incorrect synchronized capture")
        records.append(dict(rank=rank, xplane_sha256=hashlib.sha256(plane).hexdigest(),
                            trace_sha256=hashlib.sha256(trace).hexdigest()))
        del plane, trace
    _require(all(len({row[k] for row in records}) == 4 for k in ("xplane_sha256", "trace_sha256")),
             "Repeated rank capture")
    receipt = dict(**info, ranks=records)
    with (output / "capture.json").open("x") as f:
        json.dump(receipt, f, allow_nan=False, sort_keys=True, indent=2)
        f.write("\n")
    return receipt


def main(argv=None):
    args = parse_args(argv)
    os.environ.update(HF_HUB_OFFLINE="1", WANDB_MODE="disabled")
    from textaware import train
    from device_utils import all_reduce_sum

    _require(not args.output.exists() and not args.output.is_symlink(), "Choose a fresh profile directory")
    _require(not any(args.output.resolve().is_relative_to((args.pilot_dir / f"seed-{s}").resolve())
                     for s in (42, 43)), "Keep profiles outside checkpoint directories")
    ctx = train.init_distributed("tpu")
    try:
        _require(ctx.enabled and ctx.world_size == 4 and ctx.device.type == "tpu", "Require four TPU ranks")
        raw, batches, info = _prepare(args, ctx)
        # Check identity before DDP can overwrite divergent initial parameters.
        digest = hashlib.sha256(json.dumps(info, sort_keys=True).encode()).digest()
        local = torch.tensor(list(digest), dtype=torch.int32, device=ctx.device)
        _require(torch.equal(all_reduce_sum(local.clone()).cpu(), local.cpu() * ctx.world_size),
                 "Ranks restored different pilot evidence")
        model = torch.nn.parallel.DistributedDataParallel(raw)
        if ctx.is_main:
            args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
        torch.distributed.barrier()
        _capture(model, batches, info, args.output, ctx)
        torch.distributed.barrier()
        # Keep every rank alive while rank zero parses the traces and closes the receipt.
        # Read the status on the host even when _seal raises, preserving its original error.
        failed = True
        try:
            if ctx.is_main:
                _seal(args.output, info)
            failed = False
        finally:
            status = torch.tensor([int(failed)], dtype=torch.int32, device=ctx.device)
            if all_reduce_sum(status).item() and not failed:
                raise RuntimeError("Rank zero failed to seal the profile capture")
    finally:
        train.cleanup_distributed()
    if ctx.is_main:
        print(f"Verified {args.arm} seed {args.seed} on four ranks with {args.active} active microbatches")


if __name__ == "__main__":
    main()
