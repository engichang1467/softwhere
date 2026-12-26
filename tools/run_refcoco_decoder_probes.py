"""Frozen K72 first-disagreement diagnostics or one isolated four-rank profile.

Run after sealing the full replay. Preserve the companion layout on every rank.
Use a fresh output root for each attempt. Neither mode scores a new checkpoint.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import fcntl
from functools import lru_cache
import gc
import math
import os
from pathlib import Path

import torch

from tools import run_refcoco_decoder as primary
from tools.run_refcoco_decoder import require


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("data-dir", "pilot", "lookwhere-checkpoint", "scores", "output", "replay"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cache-dir")
    parser.add_argument("--probe", choices=("trace", "profile"), required=True)
    parser.add_argument("--host-level", choices=(0, 1, 2), type=int, default=2,
                        help="TPU profile host tracing only. Use 0 for device-focused retries.")
    parser.add_argument("--fit", choices=primary.TAGS)
    parser.add_argument("--decoder", choices=primary.ENDPOINTS)
    parser.add_argument("--registration-sha256", required=True)
    parser.add_argument("--annotations-only", action="store_true",
                        help="Record Kineto CPU annotations and all TPU events, omitting CPU operators")
    parser.set_defaults(resume=False, smoke=False)
    args = parser.parse_args(argv)
    if args.probe == "profile" and (not args.fit or not args.decoder):
        parser.error("Profile exactly one fit and decoder per process group")
    if args.probe == "trace" and (args.decoder or args.host_level != 2 or args.annotations_only):
        parser.error("A diagnostic trace requires both endpoints")
    return args


def require_disjoint(root, output):
    src, dest = root.resolve(), output.resolve()
    require(not src.is_relative_to(dest) and not dest.is_relative_to(src),
            "Replay and probe roots overlap")


def validate_replay(args, driver, job, work, ctx, stack):
    """Lock the completed replay against resume and re-read its sealed batches."""
    root = args.replay
    primary.source._private(root, directory=True)
    require_disjoint(root, args.output)
    if ctx.is_main:
        fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        stack.callback(os.close, fd)
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
    digest = driver.fingerprint(job)
    require(digest == args.registration_sha256 and not job["smoke"] and
            driver.fingerprint(primary.source._read(root / "registration.json")) == digest,
            "Replay environment or registration changed")
    seal = primary.source._read(root / "complete.json")
    require(seal["registration"] == digest and seal["smoke"] is False
            and seal["paired_judgments"] == 81088, "Unsealed primary replay")
    # Read-only validation. Do not rebuild or replace a missing completion seal.
    for tag in primary.TAGS:
        digests = []
        for rank, shard in enumerate(work):
            folder = root / tag / f"rank-{rank}"
            primary.source._private(folder, directory=True)
            for b, tasks in enumerate(shard):
                path, _ = primary.paths(driver, root, job, tag, rank, b, tasks)
                primary.source._private(path)
                digests.append(driver.digest(path))
        require(seal["cells"][tag] == dict(recipients=10136, sha256=driver.fingerprint(digests)),
                "Incomplete or changed primary cell")
    return driver.fingerprint(seal)


def witnesses(rows, condition):
    """Use the registered recipient and at most one separate exploratory witness."""
    require(len(rows) == 128 and condition in primary.CONDITIONS, "Require first original batch")
    def changed(row):
        x = row[condition]
        return x["scalar"]["tokens"] != x["fixed"]["tokens"]
    yield 0, "registered"
    if not changed(rows[0]):
        other = next((j for j, row in enumerate(rows) if changed(row)), None)
        if other is not None:
            yield other, "exploratory"


def trace_rows(model, processor, entries, rows, trace):
    out = []
    for condition in primary.CONDITIONS:
        for i, group in witnesses(rows, condition):
            a, b = (rows[i][condition][k]["tokens"] for k in primary.ENDPOINTS)
            result = trace(model, processor, entries, condition, a, b, index=i,
                           fixed_batch=[r[condition]["fixed"]["tokens"] for r in rows])
            require(all(type(v) in (float, int) and math.isfinite(v) for v in result.values())
                    and result["diverged"] == int(a != b), "Unverified frontier")
            if a != b:
                step = result["step"]
                require(result.get("fixed_rows_verified") == len(rows) and
                        result["endpoint_flip"] == 1 and 1 <= step <= min(len(a), len(b)) and
                        result["cached_mask_steps"] == step and a[:step-1] == b[:step-1] and
                        a[step-1] != b[step-1], "Invalid first disagreement")
            out.append(dict(condition=condition, group=group, observation=result))
    return out


def restore(args, driver, ctx, tag, specs, data, reg):
    from textaware.refcoco_reuse import resident_reader

    driver.seed_all(int(tag[:2]), ctx.device)
    model, processor = driver.restore(specs[tag], ctx.device)
    require(not model.training and model.pilot == specs[tag][2] and
            model.config.softwhere_topk_patches == model.num_media_tokens == 72 and
            model.config.selection_mode == "question_aware", "Wrong restored fit")
    if ctx.is_main:
        require(driver.digest(specs[tag][1]) == reg["checkpoints"][tag] and
                driver.digest(args.lookwhere_checkpoint) == reg["teacher"], "Changed checkpoint")
    read = resident_reader(lru_cache(maxsize=8)(
        lambda i: driver.pixels(args.data_dir, data[0][i])), ctx.device)
    return model, processor, read


def trace_summary(driver, output, registration):
    """Read back all private, digest-bound probe records and export only numeric observations."""
    groups, repeats = {}, {}
    for tag in registration["fits"]:
        observations = []
        for rank in range(4):
            p = primary.source._read(output / f"{tag}-{rank}.json")
            records = p["records"]
            repeat = p["prefill"]
            require((repeat is not None) == tag.endswith("D"), "Unexpected prefill control")
            if repeat is not None:
                repeats.setdefault(tag, []).append(repeat)
            require(driver.fingerprint([registration, tag, rank, records, repeat]) == p["sha256"],
                    "Changed frontier receipt")
            for cond in primary.CONDITIONS:
                cohort = [v for v in records if v["condition"] == cond]
                require([v["group"] for v in cohort] in (["registered"], ["registered", "exploratory"])
                        and (len(cohort) == 1 or (not cohort[0]["observation"]["diverged"] and
                                                cohort[1]["observation"]["diverged"])),
                        "Invalid witness coverage")
            require(all(v["condition"] in primary.CONDITIONS for v in records), "Unknown condition")
            observations.extend(records)
        groups[tag] = observations
    return dict(registration=driver.fingerprint(registration), fits=groups, prefill=repeats)


@torch.inference_mode()
def run(args, driver, ctx):
    require(ctx.enabled and ctx.world_size == 4 and ctx.rank == ctx.local_rank and
            ctx.device.type == "tpu" and ctx.backend == "tpu_dist", "Require one four-chip TPU host")
    if args.probe == "trace":
        from tools import refcoco_decoder_frontier as probe
    else:
        from tools import refcoco_decoder_profile as probe
    device, rank = ctx.device, ctx.rank
    output = args.output
    with ExitStack() as stack:
        with driver._together(device, "sealed replay"):
            job, parent, data, specs, base, work = primary.setup(args, driver, rank, stack)
            seal = validate_replay(args, driver, job, work, ctx, stack)
            tags = [args.fit] if args.fit else list(primary.TAGS)
            reg = dict(schema="decoder-probes-v1", replay=seal, fits=tags,
                       checkpoints={t: job["checkpoints"][t] for t in tags},
                       probe=args.probe, decoder=args.decoder, host_level=args.host_level,
                       annotations_only=args.annotations_only,
                       code=[driver.digest(Path(f)) for f in (__file__, probe.__file__)])
        driver._consensus([reg, str(output.resolve())], ctx)
        with driver._workspace(args, ctx, reg):
            for tag in tags:
                with driver._together(device, "probe preparation"):
                    tasks = work[rank][0]
                    require(len(tasks) == 64, "Unexpected number of original companions")
                    path, key = primary.paths(driver, args.replay, job, tag, rank, 0, tasks)
                    rows = primary.read_batch(driver, path, key, tasks)
                    model, processor, read = restore(args, driver, ctx, tag, specs, data, base)
                    old = args.scores / tag / f"rank-{rank}" / "batch-000000.details"
                    with driver.amp_autocast(device):
                        entries = primary.prepare_entries(driver, model, processor, data, read, tasks, True,
                                                          primary.source._read(old)["payload"])
                    driver.synchronize(device)
                if args.probe == "trace":
                    with driver._together(device, "same-prefix diagnostics"):
                        with driver.amp_autocast(device):
                            records = trace_rows(model, processor, entries, rows, probe.trace)
                            prefill = probe.repeat_prefill(model, processor, entries) if tag.endswith("D") else None
                        digest = driver.fingerprint([reg, tag, rank, records, prefill])
                        driver._write(output / f"{tag}-{rank}.json", dict(records=records, prefill=prefill,
                                                                         sha256=digest))
                else:
                    count = 1 if args.decoder == "scalar" else len(rows)
                    expected = [r["matched"][args.decoder]["tokens"] for r in rows[:count]]
                    profile = probe.profile(model, processor, entries, decoder=args.decoder,
                                            output=output/"capture", ctx=ctx, driver=driver,
                                            expected=expected, host_level=args.host_level,
                                            annotations_only=args.annotations_only)
                with driver._together(device, "probe release"):
                    del entries, read, model, processor
                    gc.collect()
                    driver.synchronize(device)
                    if ctx.is_main:
                        print("Verified", tag, args.probe, args.decoder or "both", flush=True)
            with driver._together(device, "probe verification"):
                if ctx.is_main:
                    primary.source._recheck(args, driver, parent, specs)
                    if args.probe == "trace":
                        summary = trace_summary(driver, output, reg)
                    else:
                        require(profile["active_markers"] == 20 and
                                profile == primary.source._read(output / "capture" / "capture.json"),
                                "Incomplete capture")
                        summary = dict(registration=driver.fingerprint(reg),
                                       capture_sha256=driver.digest(output / "capture" / "capture.json"),
                                       checked_recipients_per_rank=len(expected),
                                       input_sha256=profile["input_sha256"])
                    driver._write(output / "complete.json", summary)
                    if args.probe == "profile":
                        print("Sealed decoder capture", summary["capture_sha256"], flush=True)


def main(argv=None):
    args = parse(argv)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", WANDB_MODE="disabled",
                      WANDB_LOG_XPROF_ARTIFACT="false")
    from textaware import distributed_refcoco as driver

    ctx = driver.init_distributed("tpu")
    try:
        run(args, driver, ctx)
    finally:
        driver.cleanup_distributed()


if __name__ == "__main__":
    main()
