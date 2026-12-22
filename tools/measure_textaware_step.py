"""Four-chip TextAware C benchmark. Launch via tpu/run_textaware_steps.sh only."""

import argparse
import gc
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter

import torch
import torch.distributed as dist

import textaware  # noqa: F401  (adds lookwhere/ to sys.path)
from device_utils import all_reduce_sum, cleanup_distributed, init_distributed, synchronize
from textaware.fixed_media import validate_single_image
from textaware.step_input import input_sha256
from textaware.step_parity import capture_step
from textaware.step_probe import component_probe
from textaware.step_restore import build_step
from textaware.step_trials import (
    PATHS, compare, keys, measure, rank_windows, require, schedule, source,
    state_hash, to_device, valid_count, width,
)
from textaware.update_control import backward_microbatch
from tools.profile_textaware import _seal
from tools.replay_textaware import _consensus


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--seed", type=int, choices=(42, 43), required=True)
    for key in ("pilot", "data-dir", "cache-dir", "lookwhere-checkpoint", "output", "sock-dir"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--mode", choices=("smoke", "recovery", "bridge", "screen", "components", "pairs",
                                          "profile"), required=True)
    parser.add_argument("--candidate", choices=PATHS)
    args = parser.parse_args(argv)
    if args.mode in ("screen", "pairs"):
        schedule(args.seed, args.mode, args.candidate)
    elif (args.mode == "profile") != (args.candidate is not None):
        parser.error("Specify the path for profiles only or select a registered timing comparison")
    return args


def write(path, record):
    with path.open("x") as f:
        print(json.dumps(record, allow_nan=False, sort_keys=True), file=f)


def check_inputs(args, step, ctx, indices):
    digests = []
    # Do not prime timed trials in the timing process. This check has a separate job.
    for path in ("native", "ray", "ray"):
        batches = list(source(step, ctx, args.sock_dir, indices, path))
        digests.append(input_sha256(batches, **keys(step)))
        for batch in batches:
            validate_single_image(batch, **keys(step))
        del batches
    require(len(set(digests)) == 1, "Native and Ray inputs differ")
    step.restore()
    a = state_hash(capture_step(step.raw, step.optimizer))
    step.restore()
    require(a == state_hash(capture_step(step.raw, step.optimizer)), "Different starting state")
    _consensus(a, ctx)
    return dict(input_sha256=digests[0], verified_rows=64, ray_passes=2, start_sha256=a)


def profile(args, step, ctx, indices):
    """Warm three, measure five, ending with an ordinary synchronized backward."""
    from wandb_xprof import XProfCapture

    path = args.candidate
    size = width(path)
    count = 64 // size
    out = args.output / "profile"
    label = f"textaware_C_r{ctx.rank}"
    step.restore()
    inputs = list(source(step, ctx, args.sock_dir, indices, path))
    input_hash = input_sha256(inputs, **keys(step))
    require(len(inputs) == count, "Incomplete buffer")
    info = dict(**step.info, phase="training_microbatch_replay", path=path,
                updates_at_restore=128, schedule_updates=2000, optimizer_updates=0,
                warmup=3, active=5, world_size=4, grad_acc_steps=count, batch_size=4 * size,
                fixed_padding=True, deferred=path == "deferred")
    _consensus(info, ctx)
    if ctx.is_main:
        out.mkdir(mode=0o700)
    synchronize(ctx.device)
    dist.barrier()
    # Profile the final eight accumulation positions. The first seven can
    # defer reductions. Include the final reduction even for that variant.
    losses = []
    def micro(i):
        b = inputs[i - 8]
        if path == "fixed":
            validate_single_image(b, **keys(step))
        values = to_device(b, ctx.device)
        valid_count(values, step, size)
        ce, kl, _, _ = backward_microbatch(
            step.ddp, values, batch_per_rank=size, micro=count - 8 + i,
            grad_acc_steps=count, no_sync=path == "deferred", scaler=step.scaler,
            fixed_media=path == "fixed")
        losses.append(ce + kl)

    with XProfCapture(ctx.device, label, 8, enabled=True, start_step=3, active_steps=5,
                      profile_dir=out / f"rank-{ctx.rank}") as trace:
        for i in range(8):
            if i < 3:
                micro(i)
                synchronize(ctx.device)
            else:
                with trace.step_context(i, label=label):
                    micro(i)
    synchronize(ctx.device)
    grads = [p.grad for p in step.trainable]
    require(all(g is not None for g in grads) and torch.isfinite(torch.stack(losses)).all().item(),
            "Invalid traced update")
    norms = torch.stack([g.detach().float().norm() for g in grads])
    require(torch.isfinite(norms).all().item() and norms.max().item() > 0, "Bad replay gradient")
    step.ddp.zero_grad(set_to_none=True)
    dist.barrier()
    failed = True
    try:
        if ctx.is_main:
            _seal(out, info)
        failed = False
    finally:
        flag = torch.tensor([int(failed)], dtype=torch.int32, device=ctx.device)
        if all_reduce_sum(flag).item() and not failed:
            raise RuntimeError("Profile verification failed")
    return dict(input_sha256=input_hash, active=5, warmup=3, optimizer_updates=0)

def bridge(args, step, ctx, indices):
    """Observe first-use drift separately. Never time these updates as a candidate."""
    previous = None
    records = []
    for phase in ("cold", "warm", "repeat"):
        # measure() restores the same checkpoint and RNG before every step.
        row = measure(step, ctx, args.sock_dir, indices, "native", 0, audit=True)
        _consensus([row.record["start_sha256"], row.record["end_sha256"]], ctx)
        row.record.update(phase=phase, sequence=len(records))
        row.record["comparison"] = compare(previous if previous is not None else row, row)
        records.append(row.record)
        previous = row
        if ctx.is_main:
            print(f"Native {phase} audit complete", flush=True)
    return dict(records=records)


def trials(args, step, ctx, windows):
    """Keep at most one reference and one comparator. Close a pair before moving on."""
    plan = schedule(args.seed, args.mode, args.candidate)
    records, controls = [], {}
    journal = args.output / f"journal-{ctx.rank}.jsonl"
    if journal.exists() or journal.is_symlink():
        raise FileExistsError("Choose a fresh attempt for every rank")
    started = False
    for phase, w, treatments in plan:
        completed = {}
        for path in treatments:
            result = measure(step, ctx, args.sock_dir, windows[w], path, w, audit=phase != "warm")
            entry = result.record
            _consensus([entry[k] for k in ("start_sha256", "end_sha256", "path", "window")], ctx)
            expected = controls.setdefault(w, entry["input_sha256"])
            require(entry["input_sha256"] == expected, "Per-rank training input changed")
            entry.update(phase=phase, sequence=len(records))
            records.append(entry)
            if ctx.is_main:
                print(f"{args.mode} {phase} {w} {path} r0 elapsed {entry['elapsed_s']:.3f}s", flush=True)
            if phase != "warm":
                completed[path] = result
            del result
        if phase == "screen" and "native" in completed:
            baseline = completed["native"]
        if phase == "pair":
            baseline = completed["native"]
        for result in completed.values():
            result.record["comparison"] = compare(baseline, result)
        # Only scalar diagnostics enter the journal. Preserve verified partial
        # progress separately, never infer completion from this journal.
        with journal.open("a" if started else "x") as out:
            started = True
            for rec in records[-len(treatments):]:
                print(json.dumps(rec, allow_nan=False, sort_keys=True), file=out)
        if phase == "pair":
            del baseline
        if completed:
            del result
        del completed
        gc.collect()
    return dict(records=records)


def seal(root, info):
    receipts = [json.loads((root / f"rank-{rank}.json").read_bytes()) for rank in range(4)]
    require(all(row["rank"] == r and row["source"] == info for r, row in enumerate(receipts)),
            "Wrong source or missing TPU rank")
    hashes = [sha256((root / f"rank-{rank}.json").read_bytes()).hexdigest() for rank in range(4)]
    write(root / "complete.json", dict(source=info, rank_sha256=hashes))


def main(argv=None):
    args = parse(argv)
    require(os.environ.get("HF_HUB_OFFLINE") == "1" and os.environ.get("WANDB_MODE") == "disabled",
            "Require frozen inputs and a separate results export")
    require(args.output.is_dir() and not args.output.is_symlink()
            and not any(args.output.resolve().is_relative_to(p.resolve()) for p in
                        (args.pilot, args.data_dir, args.cache_dir, args.lookwhere_checkpoint.parent))
            and not (args.output / "complete.json").exists(), "Choose a fresh output directory")
    ctx = init_distributed("tpu")
    try:
        require(ctx.world_size == 4 and ctx.enabled and ctx.device.type == "tpu", "Need four TPU ranks")
        start = perf_counter()
        step = build_step(args, ctx)
        design = rank_windows(args.seed, len(step.dataset))
        order_sha256 = sha256(json.dumps(design, separators=(",", ":")).encode()).hexdigest()
        info = dict(**step.info, mode=args.mode, candidate=args.candidate, order_sha256=order_sha256)
        _consensus(info, ctx)
        windows = design[ctx.rank]
        synchronize(step.device)
        init_s = perf_counter() - start
        if args.mode in ("smoke", "recovery"):
            report = check_inputs(args, step, ctx, windows[0])
            if args.mode == "smoke":
                row = measure(step, ctx, args.sock_dir, windows[0], "native", 0, audit=True)
                require(row.record["input_sha256"] == report["input_sha256"]
                        and row.record["start_sha256"] == report["start_sha256"], "Input or restore drift")
                _consensus(row.record["end_sha256"], ctx)
                report.update(smoke=row.record, self_check=compare(row, row))
        elif args.mode == "bridge":
            report = bridge(args, step, ctx, windows[0])
        elif args.mode == "components":
            step.restore()
            host = list(source(step, ctx, args.sock_dir, windows[0], "native"))
            report = dict(input_sha256=input_sha256(host, **keys(step)),
                          components=component_probe(step, host[0], ctx))
        elif args.mode == "profile":
            report = profile(args, step, ctx, windows[0])
        else:
            report = trials(args, step, ctx, windows)
        write(args.output / f"rank-{ctx.rank}.json", dict(
            source=info, rank=ctx.rank, init_s=init_s, **report))
        dist.barrier()
        if ctx.is_main:
            seal(args.output, info)
        dist.barrier()
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
