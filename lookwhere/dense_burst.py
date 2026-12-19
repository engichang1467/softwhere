"""Bounded, unprofiled input and activation tests on the complete ADE training index."""

import json
import statistics
import time

import torch

from .dense_audit import digest, write_json
from .dense_batches import ReplayRows, rank_batches
from .dense_engine import create_probe, train_step
from .dense_ray import _arrays, _cached, _core

# No epoch loop or ability to increase exposure from a launcher argument.
PAIRS, STEPS, WARMUP, BATCH = 6, 8, 3, 32
ARMS = {
    "core": (_core, False),
    "array": (_arrays, False),
    "cached": (_cached, False),
    "retained": (_cached, True),
}
TESTS = {
    "transport": ("core", "array"),
    "index": ("array", "cached"),
    "memory": ("cached", "retained"),
    "combined": ("core", "retained"),
}


def _cpu_tree(item):
    if isinstance(item, torch.Tensor):
        return item.detach().cpu().clone()
    if isinstance(item, dict):
        return {k: _cpu_tree(v) for k, v in item.items()}
    if isinstance(item, (tuple, list)):
        return [_cpu_tree(v) for v in item]
    return item


def _equal(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, torch.Tensor):
        return a.dtype == b.dtype and torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_equal(v, b[k]) for k, v in a.items())
    if isinstance(a, list):
        return len(a) == len(b) and all(_equal(x, y) for x, y in zip(a, b, strict=True))
    return a == b


def _plan(rank, world, count):
    if world != 4 or count != 18176:
        raise ValueError("Expected the full fit index on four ranks")
    batches = list(rank_batches(count, BATCH, rank, world))[:WARMUP + PAIRS * STEPS]
    return batches[:WARMUP], [batches[j:j + STEPS] for j in range(WARMUP, len(batches), STEPS)]


def _window(ctx, policies, assignment, seed, ref, batch_plan, arm, depth, barrier):
    import ray

    decode, retain = ARMS[arm]
    probe, optimizer = create_probe(seed, ctx.device)
    reader = decode(ray, ref, batch_plan, depth)
    losses, seen, waits = [], [], []
    barrier(ctx)
    timestamp = time.time()
    start = time.perf_counter()
    try:
        for _ in batch_plan:
            begin = time.perf_counter()
            batch = next(reader)
            waits.append(time.perf_counter() - begin)
            values = train_step(policies, probe, optimizer, batch, assignment, ctx.device,
                                chunk=1, retain_pixels=retain)
            if values["rows"] != BATCH:
                raise RuntimeError("Missing rows in timing window")
            seen.extend(batch[2])
            losses.append(values)
        barrier(ctx)
        elapsed = time.perf_counter() - start
        stop = time.time()
    finally:
        reader.close()
    state = _cpu_tree([probe.state_dict(), optimizer.state_dict(), losses, seen])
    metrics = dict(arm=arm, start_unix=timestamp, stop_unix=stop, seconds=elapsed,
                   wait_s=sum(waits), first_input_s=waits[0], mean_ce=statistics.mean(x["ce"] for x in losses),
                   ids_sha256=digest(seen), trace_sha256=digest(losses))
    return state, metrics


def summarize(rows, order):
    """Use slowest-rank elapsed time. Keep the complete cold first batch."""
    if len(rows) != 4 or any(len(x) != 2 * PAIRS for x in rows):
        raise ValueError("Missing rank windows")
    pairs = []
    for i in range(PAIRS):
        record = {}
        for j, label in enumerate(order if i % 2 == 0 else order[::-1]):
            arms = [rank[2 * i + j] for rank in rows]
            if any(x["arm"] != label for x in arms) or len({x["trace_sha256"] for x in arms}) != 1:
                raise ValueError("Rank ordering or training trace disagrees")
            seconds = max(x["seconds"] for x in arms)
            record[label] = dict(seconds=seconds, images_s=BATCH * STEPS / seconds,
                                 wait_ms=1e3 * statistics.mean(a["wait_s"] for a in arms) / STEPS)
        base, test = order
        record["gain_pct"] = 100 * (record[test]["images_s"] / record[base]["images_s"] - 1)
        pairs.append(record)
    return dict(pairs=pairs, median_gain_pct=statistics.median(p["gain_pct"] for p in pairs),
                min_gain_pct=min(p["gain_pct"] for p in pairs),
                all_over_five=all(p["gain_pct"] > 5 for p in pairs))


def _profile_arm(ctx, args, policies, assignment, config, ref, windows, arm, barrier, open_output):
    """Time one continuous stream, then trace eight distinct steps separately."""
    import ray
    from .device_utils import synchronize
    from .wandb_xprof import XProfCapture, finish_distributed_run, init_wandb_run

    decode, retain = ARMS[arm]
    n = 4 * STEPS
    config.update(profile_fit=True, profile_policy=arm, arms=[arm], pairs=0, measured_steps_per_arm=n,
                  train_count=BATCH * n, retain_pixels=retain, loader=arm)
    open_output(args.output, config, False, ctx)
    probe, opt = create_probe(args.seed, ctx.device)
    plan = [b for window in windows for b in window]
    reader = decode(ray, ref, plan, args.workers)

    def step():
        stats = train_step(policies, probe, opt, next(reader), assignment, ctx.device, chunk=1,
                           retain_pixels=retain)
        if stats["rows"] != BATCH:
            raise RuntimeError("Incomplete probe update")
        return stats

    folder = args.output / "xprof" / f"rank-{ctx.rank}"
    history = []
    with init_wandb_run(name=args.output.name, job_type="dense-speed", device=ctx.device,
                        enabled=ctx.is_main, config=config, tags=["ade150", "profile", arm]) as run:
        try:
            for _ in range(WARMUP):
                step()
            barrier(ctx)
            stamp = time.time()
            started = time.perf_counter()
            for _ in range(n):
                history.append(step())
            barrier(ctx)
            elapsed = time.perf_counter() - started
            report = dict(start_unix=stamp, stop_unix=time.time(), elapsed_s=elapsed, trace_sha256=digest(history))
            write_json(args.output / f"rank-{ctx.rank}.json", report)
            barrier(ctx)
            with XProfCapture(ctx.device, args.output.name, 8, enabled=True, start_step=3, active_steps=5,
                              profile_dir=folder) as trace:
                for i in range(8):
                    with trace.step_context(i, label="dense_probe_fit"):
                        step()
                        synchronize(ctx.device)
        finally:
            reader.close()
        if not any(folder.rglob("*.xplane.pb")):
            raise RuntimeError("Missing per-chip profile")
        barrier(ctx)
        if ctx.is_main:
            records = [json.loads((args.output / f"rank-{i}.json").read_bytes()) for i in range(4)]
            if len({r["trace_sha256"] for r in records}) != 1:
                raise RuntimeError("Training traces disagree between ranks")
            for i, stats in enumerate(history, 1):
                run.log({"probe/step": i, **{f"probe/{k}": v for k, v in stats.items()}})
            rate = n * BATCH / max(r["elapsed_s"] for r in records)
            result = dict(images_s=rate, trace_sha256=report["trace_sha256"],
                          ranks_sha256=digest(records), identity=digest(config))
            trace.log_to_wandb(run, title=f"Probe training · {arm} · queue {args.workers}")
            run.summary.update(result)
            write_json(args.output / "metrics.json", dict(config=config, result=result,
                       wandb_url=run.url, wandb_id=run.id))
            print(f"Warm {arm} throughput {rate:.2f} images/s", flush=True)
    finish_distributed_run(ctx)
    if ctx.is_main:
        write_json(args.output / "complete.json", result)


def execute(args, ctx, *, prepare, barrier, open_output):
    import ray
    from .wandb_xprof import finish_distributed_run, init_wandb_run

    profile = args.change in ("trace-core", "trace-retained")
    if args.mode != "speed" or (not profile and args.change not in TESTS) or args.workers not in (2, 3):
        raise ValueError("Expected a bounded comparison on two or three CPU workers per rank")
    order = TESTS.get(args.change, ())
    policies, train, _, hashes, assignment, config, _ = prepare(args, ctx)
    warmup, windows = _plan(ctx.rank, ctx.world_size, len(train))
    ref = ray.put(ReplayRows(train, hashes, args.seed, 518))
    config.update(mode="speed", change=args.change, arms=list(order), pairs=PAIRS,
                  index_rows=len(train), train_count=PAIRS * STEPS * BATCH, eval_count=0,
                  warmup_steps=WARMUP, measured_steps_per_arm=PAIRS * STEPS, eval_k=[],
                  loader="paired-ray", evaluation_split=None)
    if profile:
        return _profile_arm(ctx, args, policies, assignment, config, ref, windows,
                            args.change.removeprefix("trace-"), barrier, open_output)
    open_output(args.output, config, False, ctx)
    history = []
    with init_wandb_run(name=args.output.name, job_type="dense-speed", device=ctx.device,
                        enabled=ctx.is_main, config=config, tags=["ade150", "short", args.change]) as run:
        for i, plan in enumerate([warmup, *windows]):
            reference = None
            for arm in (order if i == 0 or i % 2 == 1 else order[::-1]):
                state, stats = _window(ctx, policies, assignment, args.seed, ref, plan, arm, args.workers, barrier)
                if reference is None:
                    reference = state
                elif not _equal(reference, state):
                    raise ValueError(f"Parity failed at window {i} for {arm}")
                if i:
                    history.append(stats)
                if ctx.is_main:
                    print(f"Window {i}/{PAIRS} {arm}: {stats['seconds']:.3f}s", flush=True)
        write_json(args.output / f"rank-{ctx.rank}.json", history)
        barrier(ctx)
        if ctx.is_main:
            rows = [json.loads((args.output / f"rank-{r}.json").read_bytes()) for r in range(4)]
            result = summarize(rows, order)
            result.update(identity=digest(config), ranks_sha256=digest(rows), exact=True)
            for i, pair in enumerate(result["pairs"], 1):
                metrics = {"comparison/pair": i, "comparison/gain_pct": pair["gain_pct"]}
                for arm in order:
                    metrics.update({f"{arm}/{key}": value for key, value in pair[arm].items()})
                run.log(metrics)
            run.summary.update({key: val for key, val in result.items() if key != "pairs"})
            write_json(args.output / "metrics.json", dict(config=config, result=result,
                       wandb_url=run.url, wandb_id=run.id))
    finish_distributed_run(ctx)
    if ctx.is_main:
        write_json(args.output / "complete.json", result)
