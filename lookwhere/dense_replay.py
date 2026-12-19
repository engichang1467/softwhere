"""Run a training-only smoke check, a training-only calibration, or the sealed replay.

Use python -m lookwhere.dense_replay. This module never creates cloud resources.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, nullcontext
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.distributed as dist

from .dense_audit import HEADS, digest, verify_inputs, write_json
from .dense_batches import pair_donors, train_order
from .dense_loader import loader_for, ray_client
from .dense_engine import (create_probe, merge_ranks, restore_progress, save_progress,
                           save_rank, score_step, train_step)
from .dense_overlap import load_overlap
from .dense_policies import BUDGETS, load_policies
from .dense_protocol import (ADE_GROUPS_SHA256, ADE_SHA256, git_revision, group_splits, load_splits,
                             verify_local_files, verify_registration)
from .dense_readout import balanced_policy_assignment
from .dense_recovery import bind_source, restore_for_scoring
from .device_utils import (cleanup_distributed, get_amp_dtype, init_distributed,
                           seed_all, synchronize)


def _barrier(ctx):
    if ctx.enabled:
        dist.barrier()
    synchronize(ctx.device)


def _verify_shared_files(rows, source, ctx):
    """All ranks must agree on the audited inputs before model construction."""
    failure = None
    try:
        verify_local_files(rows, source, ctx.rank, ctx.world_size)
    except (OSError, KeyError, ValueError) as error:
        failure = error
    if ctx.enabled:
        bad = torch.tensor([float(failure is not None)], dtype=torch.float32, device=ctx.device)
        dist.all_reduce(bad)
        if bad.item() and failure is None:
            raise ValueError("Another rank could not verify its assigned images and masks")
    if failure is not None:
        raise failure


def _prepare(args, ctx):
    smoke = args.mode == "smoke"
    pilot = args.mode in {"pilot", "speed"}
    commit = git_revision(require_clean=not smoke)
    if not smoke:
        if (ctx.device.type != "tpu" or ctx.world_size != 4 or get_amp_dtype(ctx.device) != torch.bfloat16):
            raise ValueError("Study A and pilot require four TorchTPU ranks with BF16 extractor autocast")
        if not args.groups or (not pilot and (not args.registration or not args.registration_sha256)):
            raise ValueError("Missing preregistration, published digest or split groups")
        groups = load_overlap(args.groups, audit=args.audit)
        if digest(groups) != ADE_GROUPS_SHA256:
            raise ValueError("The ADE split membership differs from the audited groups")
        if not pilot:
            verify_registration(args.registration, args.registration_sha256, commit, groups)
    else:
        groups = None

    train, evaluation, hashes = load_splits(args.root, args.audit, smoke=smoke, train_only=pilot)
    if pilot:
        from .dense_pilot import pilot_splits
        train, evaluation, hashes = pilot_splits(
            train, groups, args.seed, limit_fit=args.limit_fit, limit_eval=args.limit_eval)
    source = json.loads((args.audit / "manifest.json").read_bytes())
    if digest(source) != ADE_SHA256:
        raise ValueError("Audited image manifest changed")
    if pilot and args.limit_fit is None and (len(train), len(evaluation)) != (18176, 2019):
        raise ValueError("Unexpected unrestricted training-only population")
    _verify_shared_files(train + evaluation, source, ctx)
    if args.mode == "study-a":
        train, hashes = group_splits(train, evaluation, groups)
    pins = verify_inputs(args.assets)
    _barrier(ctx)
    seed_all(args.seed, ctx.device)
    policies = load_policies(
        args.assets / "lookwhere_dinov2.pt", {label: args.assets / label for label in HEADS},
        ctx.device, seed=args.seed, lookthere_checkpoint=args.assets / "lookthere90.pt",
    )
    train = train_order(train, args.seed)
    dense_fit = getattr(args, "fit_policy", "balanced") == "dense"
    assignment = ({r.id: "dense" for r in train} if dense_fit else
                  balanced_policy_assignment([r.id for r in train], policies.names, args.seed))
    donors = {rows[i].id: rows[other].id for rows in (train, evaluation)
              for i, other in enumerate(pair_donors(rows, hashes, args.seed))}
    info = dict(
        mode=args.mode, commit=commit, seed=args.seed, backend=ctx.device.type,
        profile_policy=f"t2{args.seed}_d2" if args.profile else None,
        world_size=ctx.world_size, batch=ctx.world_size if smoke else 32, train_k=72,
        loader=args.loader, workers=args.workers, chunk=args.chunk,
        retain_pixels=args.retain_pixels, profile_fit=args.profile_fit, transfer_window=args.transfer_window,
        score_chunk=args.score_chunk, policy_batch=args.policy_batch, metric_workers=args.metric_workers,
        eval_k=list(args.budgets), train_count=len(train), eval_count=len(evaluation),
        grid=37, resolution=518, maps=4, distance=2, probe="768x150", optimizer="AdamW",
        learning_rate=0.001, weight_decay=0.01, epochs=1, assignment_sha256=digest(assignment),
        training_order_sha256=digest([r.id for r in train]), policies=list(policies.names),
        registration_sha256=args.registration_sha256 if args.mode == "study-a" else None,
        groups_sha256=None if smoke else ADE_GROUPS_SHA256,
        evaluation_split={"smoke": "train_smoke", "pilot": "train_calibration", "study-a": "val", "speed": None}[args.mode],
        evaluation_order_sha256=digest([r.id for r in evaluation]),
        ade_sha256=ADE_SHA256, checkpoints=pins, common_allocation=args.common,
        assignment_counts=dict(Counter(assignment.values())), donor_sha256=digest(donors),
    )
    if dense_fit:
        info.update(train_k=37**2, fit_policy="dense", projection="direct_raster")
    if ctx.is_main:
        if args.mode == "speed":
            print(f"Verified index of {len(train)} fit rows for bounded timing only", flush=True)
        else:
            print(f"Verified {len(train)} fitting and {len(evaluation)} {info['evaluation_split']} rows", flush=True)
    return policies, train, evaluation, hashes, assignment, info, groups


def _open_output(path, info, resume, ctx):
    if ctx.is_main:
        if resume:
            if (path / "complete.json").exists() or json.loads((path / "run.json").read_bytes()) != info:
                raise ValueError("Already complete or incompatible run directory")
        else:
            path.mkdir(parents=True, mode=0o700, exist_ok=False)
            write_json(path / "run.json", info)
    _barrier(ctx)
    if json.loads((path / "run.json").read_bytes()) != info:
        raise ValueError("Distributed ranks disagree on configuration")


def _fit(args, ctx, train, hashes, assignment, policies, info, run):
    probe, optimizer = create_probe(args.seed, ctx.device)
    identity = digest(info)
    path = args.output / "readout.pt"
    batch = info["batch"]
    steps = math.ceil(len(train) / batch)
    start = restore_progress(path, identity, probe, optimizer, steps) if args.resume else 0
    loader = loader_for(args.loader, train, hashes, args.seed, ctx, batch, args.workers, start=start)
    fit_start = time.time()
    begin = time.perf_counter()
    for step, rows in enumerate(loader, start=start + 1):
        values = train_step(policies, probe, optimizer, rows, assignment, ctx.device,
                            chunk=args.chunk, retain_pixels=args.retain_pixels,
                            dense_fit=info.get("fit_policy") == "dense")
        if values["rows"] != min(batch, len(train) - batch * (step - 1)):
            raise RuntimeError("Distributed row count mismatch")
        if ctx.is_main and run is not None:
            elapsed = time.perf_counter() - begin
            seen = min(batch * step, len(train)) - start * batch
            run.log({f"probe/{metric}": value for metric, value in values.items()} |
                    {"probe/step": step, "probe/images_per_s": seen / elapsed,
                     "probe/loader_wait_ms": loader.wait[-1] * 1e3})
            if step <= 3 or step % 25 == 0 or step == steps:
                print(f"Fit {step}/{steps} CE {values['ce']:.5f} ({seen/elapsed:.2f} images/s)", flush=True)
        if step % 100 == 0 or step == steps:
            if ctx.is_main:
                save_progress(path, identity, probe, optimizer, step)
            _barrier(ctx)

    write_json(args.output / f"fit-time-{ctx.rank}.json",
               dict(start_unix=fit_start, stop_unix=time.time(), resumed_step=start,
                    input_wait_s=loader.wait, rank=ctx.rank))
    # Check committed weights on every rank, including a smoke or resumed run.
    reference, restored = create_probe(args.seed, ctx.device)
    if restore_progress(path, identity, reference, restored, steps) != steps:
        raise RuntimeError("Incomplete probe checkpoint")
    for local, saved in zip(probe.parameters(), reference.parameters(), strict=True):
        if not torch.equal(local.detach().cpu(), saved.detach().cpu()) or not torch.isfinite(saved).all().item():
            raise RuntimeError("Readout disagrees with the committed weights")
    return reference.eval().requires_grad_(False)


def _profile_fit(args, ctx, train, hashes, assignment, policies, info, run):
    """Do not mutate the timed readout or recovery cursor during profiling."""
    from .wandb_xprof import XProfCapture

    probe, optimizer = create_probe(args.seed, ctx.device)
    steps = math.ceil(len(train) / info["batch"])
    if restore_progress(args.output / "readout.pt", digest(info), probe, optimizer, steps) != steps:
        raise RuntimeError("Need a completed fit before profiling")
    loader = loader_for(args.loader, train, hashes, args.seed, ctx, info["batch"], args.workers)
    folder = args.output / "xprof" / f"rank-{ctx.rank}"
    _barrier(ctx)
    with (closing(iter(loader)) as reader,
          XProfCapture(ctx.device, args.output.name, 8, enabled=True, start_step=3,
                       active_steps=5, profile_dir=folder) as trace):
        for step in range(8):
            with trace.step_context(step, label="dense_probe_fit"):
                train_step(policies, probe, optimizer, next(reader), assignment, ctx.device,
                           chunk=args.chunk, retain_pixels=args.retain_pixels,
                           dense_fit=info.get("fit_policy") == "dense")
                synchronize(ctx.device)
    _barrier(ctx)
    if ctx.is_main:
        label = "saved" if args.retain_pixels else "recomputed"
        trace.log_to_wandb(run, title=f"Probe training · {label} pixel activations · K={info['train_k']}")
    _barrier(ctx)
    if not any(folder.rglob("*.xplane.pb")):
        raise RuntimeError("Missing training trace on this rank")


def _profile(args, ctx, policies, probe, loader, run):
    from .wandb_xprof import XProfCapture

    # Profile just one frozen selector per rank. Replaying all 13 arms in
    # each active step can saturate the per-host event limit.
    from .dense_engine import _features, _fp32_matmuls
    from .dense_readout import dense_argmax
    method = f"t2{args.seed}_d2"
    folder = args.output / "xprof" / f"rank-{ctx.rank}"
    with (closing(iter(loader)) as reader,
          XProfCapture(ctx.device, args.output.name, 8, enabled=True, start_step=3,
                       active_steps=5, profile_dir=folder) as trace):
        for step in range(8):
            with trace.step_context(step, label=method), torch.no_grad(), _fp32_matmuls():
                images = next(reader)[0].contiguous().to(ctx.device)
                prefix, sites = policies.select_one(images, 72, method)
                if args.policy_batch > 1:
                    # Isolate shape and memory costs. Replicating this one
                    # policy is not a throughput or accuracy comparison.
                    images = torch.cat([images] * args.policy_batch)
                    prefix = torch.cat([prefix] * args.policy_batch)
                    sites = torch.cat([sites] * args.policy_batch)
                features = _features(policies, images, prefix, sites)
                labels = dense_argmax(features, sites, probe, chunk_size=args.score_chunk)
                labels.to(torch.uint8).cpu()
                synchronize(ctx.device)
    _barrier(ctx)
    if ctx.is_main:
        trace.log_to_wandb(run, title=f"{args.mode} {method} × {args.policy_batch} at K=72")
    _barrier(ctx)
    if not any(folder.rglob("*.xplane.pb")):
        raise RuntimeError("No XProf trace. Keep scoring results and diagnose profiling separately.")

def _evaluate(args, ctx, evaluation, hashes, policies, probe, groups, info, run, counts_pool):
    loader = loader_for(args.loader, evaluation, hashes, args.seed, ctx, info["batch"], args.workers)
    readout_sha = hashlib.sha256((args.output / "readout.pt").read_bytes()).hexdigest()
    identity = digest([info, readout_sha])
    report = {}
    for k in args.budgets:
        _barrier(ctx)
        wall_start = time.time()
        started = time.perf_counter()
        results, batch_times = [], []
        previous = started
        for i, rows in enumerate(loader, 1):
            results.append(score_step(policies, probe, rows, ctx.device, k=k, chunk=args.score_chunk,
                                      policy_batch=args.policy_batch, counts_pool=counts_pool,
                                      transfer_window=args.transfer_window,
                                      common=args.common and k == 72, verify_standalone=args.mode == "smoke"))
            now = time.perf_counter()
            batch_times.append(now - previous)
            previous = now
            if ctx.is_main and (i == 1 or i % 10 == 0 or i == len(loader)):
                print(f"Replay K={k} batch {i}/{len(loader)}", flush=True)
        _barrier(ctx)
        elapsed = time.perf_counter() - started
        write_json(args.output / f"k{k}-time-{ctx.rank}.json",
                   dict(start_unix=wall_start, stop_unix=time.time(), elapsed_s=elapsed, rank=ctx.rank,
                        input_wait_s=loader.wait, batch_s=batch_times,
                        predictions_sha256=digest([r["predictions_sha256"] for r in results])))
        shards = [args.output / f"k{k}-rank{rank}.npz" for rank in range(ctx.world_size)]
        save_rank(shards[ctx.rank], results, identity=identity, rank=ctx.rank, k=k)
        del results
        _barrier(ctx)
        if ctx.is_main:
            timing = [json.loads((args.output / f"k{k}-time-{i}.json").read_bytes())
                      for i in range(ctx.world_size)]
            merged = merge_ranks(shards, [row.id for row in evaluation], identity=identity, k=k)
            detail = dict(images=len(merged["ids"]), policies=len(merged["methods"]),
                          shard_sha256=merged["shard_sha256"], selection_sha256=merged["selection_sha256"])
            detail["predictions_sha256"] = digest([t["predictions_sha256"] for t in timing])
            report[str(k)] = detail
            if groups is not None:
                from .dense_analysis import analyze_replay
                from .dense_coverage import analyze_coverage

                validation = groups["val"] if args.mode == "study-a" else []
                exact = [r["id"] for r in validation if "train_val_sha256" in r["flags"]]
                near = [r["id"] for r in validation if "train_val_near_group" in r["flags"]]
                partners = pair_donors(evaluation, hashes, args.seed)
                donors = {r.id: evaluation[j].id for r, j in zip(evaluation, partners, strict=True)}
                stats = analyze_replay(merged, args.seed, exclude_exact=exact, exclude_near=near,
                                       donor_ids=donors, scene_ids={r.id: hashes[r.id][1] for r in evaluation})
                if args.mode == "pilot":
                    stats["study"] = "train_calibration"
                    stats["splits"] = {"calibration": stats["splits"]["all"]}
                coverage = analyze_coverage(merged, evaluation, args.seed, official=args.mode == "study-a")
                detail.update(multi_policy_seconds=elapsed, timing=timing, analysis=stats, coverage=coverage)
                if run is not None:
                    metrics = {f"k{k}/multi_policy_seconds": elapsed, f"k{k}/images": len(evaluation)}
                    metrics[f"k{k}/images_per_s"] = len(evaluation) / elapsed
                    metrics[f"k{k}/max_rank_input_wait_s"] = max(sum(t["input_wait_s"]) for t in timing)
                    for split, summary in stats["splits"].items():
                        for method, values in summary["methods"].items():
                            metrics[f"k{k}/{split}/{method}/miou_pct"] = values["miou_pct"]
                        for method, values in summary["comparisons"].items():
                            for name, value in values.items():
                                metrics[f"k{k}/{split}/vs_{method}/{name}"] = value
                    for method, values in coverage["methods"].items():
                        metrics[f"k{k}/{method}/crowded_recall_pct"] = values["crowded_recall_pct"]
                    run.log(metrics)
                    run.summary[f"k{k}_predictions_sha256"] = detail["predictions_sha256"]
                    run.summary[f"k{k}_selection_sha256"] = merged["selection_sha256"]
            write_json(args.output / f"k{k}-report.json", detail)
        _barrier(ctx)
    if ctx.is_main:
        write_json(args.output / "scoring.json", report)
    _barrier(ctx)
    if args.profile:
        _profile(args, ctx, policies, probe, loader, run)
    return report


def execute(args, ctx):
    from .wandb_xprof import finish_distributed_run, init_wandb_run

    policies, train, evaluation, hashes, assignment, info, groups = _prepare(args, ctx)
    source = None
    if args.score_from is not None:
        source = json.loads((args.score_from / "run.json").read_bytes())
        info["score_source"] = bind_source(info, source, args.score_sha256)
    _open_output(args.output, info, args.resume, ctx)
    if args.resume and (args.profile or args.profile_fit) and (args.output / "xprof").exists():
        raise ValueError("Archive the previous profile directory before resuming")
    logging = args.mode != "smoke" and ctx.is_main
    with init_wandb_run(name=args.output.name, job_type="dense-replay", device=ctx.device,
                        enabled=logging, config=info, tags=["ade150", "frozen-probe", args.mode]) as run:
        if source is None:
            probe = _fit(args, ctx, train, hashes, assignment, policies, info, run)
        else:
            probe = restore_for_scoring(args, ctx, info, source, _barrier)
        with (ThreadPoolExecutor(args.metric_workers) if args.metric_workers else nullcontext()) as pool:
            report = _evaluate(args, ctx, evaluation, hashes, policies, probe, groups, info, run, pool)
        if args.profile_fit:
            _profile_fit(args, ctx, train, hashes, assignment, policies, info, run)
        if ctx.is_main:
            with (args.output / "readout.pt").open("rb") as f:
                checksum = hashlib.file_digest(f, "sha256").hexdigest()
            outcome = dict(mode=args.mode, identity=digest(info), readout_sha256=checksum,
                           profile=args.profile or args.profile_fit, scoring_sha256=digest(report))
            if run is not None:
                run.summary.update(outcome)
                write_json(args.output / "metrics.json", dict(config=info, result=outcome,
                           wandb_url=run.url, wandb_id=run.id))
            print(json.dumps(outcome, sort_keys=True))
    if args.mode != "smoke":
        finish_distributed_run(ctx)
    if ctx.is_main:
        write_json(args.output / "complete.json", outcome)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("mode", choices=("smoke", "pilot", "study-a", "speed"))
    parser.add_argument("--change", choices=("transport", "index", "memory", "combined",
                                             "trace-core", "trace-retained"))
    parser.add_argument("--root", type=Path, default=Path("personal/dense-data"))
    parser.add_argument("--audit", type=Path, default=Path("personal/ade-audit"))
    parser.add_argument("--assets", type=Path, default=Path("personal/dense-assets"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=(42, 43), default=42)
    parser.add_argument("--budgets", type=int, choices=BUDGETS, nargs="+", default=[72])
    parser.add_argument("--score-chunk", type=int, help="Readout chunk in evaluation only")
    parser.add_argument("--metric-workers", type=int, choices=(0, 2, 4), default=0)
    parser.add_argument("--transfer-window", type=int, choices=(1, 2, 4, 8), default=1,
                        help="Group byte transfers without changing the extractor shape")
    parser.add_argument("--policy-batch", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--chunk", type=int, default=1)
    parser.add_argument("--loader", choices=("native", "ray-core", "ray-array", "ray-cached", "ray-data"), default="native")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--limit-fit", type=int, help="Pilot engineering check only")
    parser.add_argument("--limit-eval", type=int, help="Pilot engineering check only")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--groups", type=Path)
    parser.add_argument("--registration", type=Path)
    parser.add_argument("--registration-sha256")
    parser.add_argument("--common", action="store_true", help="Also replay shared allocation at K=72")
    parser.add_argument("--fit-policy", choices=("balanced", "dense"), default="balanced",
                        help="Fit on balanced sparse assignments or all raster sites (K=72 pilot scoring only)")
    parser.add_argument("--retain-pixels", action="store_true", help="Save each pixel CE chunk for backward")
    parser.add_argument("--profile-fit", action="store_true", help="Profile a separate copy of the probe fit")
    parser.add_argument("--profile", action="store_true", help="Separate 3+5 replay after scoring")
    parser.add_argument("--score-from", type=Path, help="Fully fitted pilot directory for score-only recovery")
    parser.add_argument("--score-sha256", help="Pinned SHA256 of the prior readout.pt")
    args = parser.parse_args(argv)
    if args.fit_policy == "dense" and (
            args.mode != "pilot" or args.budgets != [72] or not args.common or args.score_from is not None
            or args.policy_batch != 1 or args.chunk != 1 or args.transfer_window != 1):
        parser.error("Dense fitting requires a K=72 --common pilot without score imports or grouping")
    if (args.score_from is None) != (args.score_sha256 is None):
        parser.error("Supply --score-from and --score-sha256 together")
    if args.score_from is not None and (
            args.mode != "pilot" or args.resume or args.profile_fit or not args.common
            or tuple(args.budgets) != BUDGETS or args.limit_fit is not None or args.limit_eval is not None):
        parser.error("Score-only recovery requires a fresh full five-budget pilot output")
    if (args.mode == "speed") != (args.change is not None):
        parser.error("Use --change only with speed, and always specify it there")
    if args.mode == "speed" and (args.resume or args.profile or args.common or args.loader != "ray-core"
                                 or args.budgets != [72] or args.chunk != 1 or args.policy_batch != 1
                                 or args.metric_workers or args.score_chunk is not None):
        parser.error("The speed check uses its own paired settings")
    if args.transfer_window > 1 and (args.policy_batch != 1 or args.mode != "pilot" or args.profile):
        parser.error("Grouped transfers require a single-policy extractor in an unprofiled pilot")
    if args.mode != "pilot" and (args.retain_pixels or args.profile_fit):
        parser.error("Profiled training and retained activations require the training-only pilot")
    if args.profile_fit and args.profile:
        parser.error("Use separate runs for training and prediction profiles")
    if args.profile_fit and args.limit_fit is not None and args.limit_fit < 256:
        parser.error("Use at least 256 fitting rows for training profiling")
    if args.score_chunk is None:
        args.score_chunk = args.chunk
    if args.score_chunk < 1 or args.score_chunk > 32:
        parser.error("Scoring chunk must be between 1 and 32")
    if args.limit_fit is not None or args.limit_eval is not None:
        if args.mode != "pilot" or min(args.limit_fit or 0, args.limit_eval or 0) < 2:
            parser.error("Only a pilot can set both fitting and evaluation limits (at least two each)")
        if args.profile and args.limit_eval < 256:
            parser.error("Use at least 256 calibration rows for profiling")
    if args.mode == "study-a" and (args.policy_batch != 1 or args.chunk != 1):
        parser.error("Grouped BF16 extraction and alternative training chunks failed exact parity")
    if args.mode == "study-a" and (tuple(args.budgets) != BUDGETS or not args.common):
        parser.error("Study A requires --budgets 16 72 128 136 219 and --common")
    if args.mode != "study-a" and (args.registration or args.registration_sha256):
        parser.error("Training-only modes cannot consume a Study A registration")
    if len(set(args.budgets)) != len(args.budgets) or args.workers < 0 or args.chunk < 1:
        parser.error("Use distinct budgets, nonnegative workers and a positive chunk size")
    if args.mode == "smoke" and args.profile:
        parser.error("Training-only smoke checks do not collect performance evidence")
    if (args.common or args.profile) and 72 not in args.budgets:
        parser.error("Include 72 for common allocation or XProf")
    os.umask(0o077)
    ctx = init_distributed()
    try:
        with ray_client(args.loader):
            if args.mode == "speed":
                from . import dense_burst
                dense_burst.execute(args, ctx, prepare=_prepare, barrier=_barrier, open_output=_open_output)
            else:
                execute(args, ctx)
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
