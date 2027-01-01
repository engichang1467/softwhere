"""Private telemetry for one four-chip reader job at a time.

All ranks call profile_steps with a fresh shared directory and a rank-local
inference callback. Keep warmups, synchronized traces and unprofiled job
timings separate. The caller owns launcher status and log checks.

Start one 'sample' process per job with a unique stop file. Create the file
when the job ends, wait for the sampler, then use 'summary' on the CPU.
Only the sample subcommand invokes tpu-info. No uploader or model entry point.

    python -m tools.reader_telemetry sample --job measure-42 --output job.jsonl --stop-file job.stop
    python -m tools.reader_telemetry summary --samples job.jsonl --profile-dir trace --output metrics.json

Use distinct job labels per attempt. In a multi-seed summary, profiles follow
the order of the repeated --profile-dir options. Verify seed attribution with
the launch records. Keep job times, traces and the JSON output private.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import redirect_stdout
from datetime import datetime, timezone
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
import re
import shutil
from statistics import fmean, median
import subprocess
from tempfile import TemporaryDirectory
import time

RANKS = 4
WARMUP = 3
ACTIVE = 5
READER_FAMILY = "B"
INTERVENTION = "A"
LABEL = f"textaware_{INTERVENTION}"
PROFILE = dict(reader_family=READER_FAMILY, intervention=INTERVENTION,
               phase="native_vision_decode", world_size=RANKS, warmup=WARMUP,
               active=ACTIVE, host_level=0, annotations_only=True)
GIB = 1 << 30
METRICS = ("hbm_usage", "duty_cycle_percent", "tensorcore_utilization")


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _regular(path):
    return path.is_file() and not path.is_symlink() and path.stat().st_size > 0


def discover_xplanes(profile_dir: Path) -> dict[int, Path]:
    """TorchTPU worker_rank appends _<rank> to the host basename in each rank tree."""
    root = Path(profile_dir)
    _require(root.is_dir() and root.absolute() == root.resolve(), "unsafe profile root")
    files = {}
    for rank in range(RANKS):
        folder = root / f"rank-{rank}"
        _require(folder.is_dir() and not folder.is_symlink(), "missing or linked rank")
        planes = list(folder.rglob("*.xplane.pb"))
        _require(len(planes) == 1, "expected one XPlane per rank")
        path = planes[0]
        _require(_regular(path) and path.absolute() == path.resolve()
                 and path.name.endswith(f"_{rank}.xplane.pb"), "empty, linked or misbound XPlane")
        files[rank] = path
    _require(set(root.rglob("*.xplane.pb")) == set(files.values()), "unexpected XPlane")
    return files


def _capture(device, folder, rank, callback, profiler):
    for _ in range(WARMUP):
        callback()
        profiler.synchronize(device)
    label = f"{LABEL}_r{rank}"
    # XProfCapture treats profiling as optional. Its teardown catches exceptions
    # and prints a warning. In this job both startup and teardown must succeed.
    messages = StringIO()
    with redirect_stdout(messages), profiler.XProfCapture(
        device, label, WARMUP + ACTIVE, enabled=True, start_step=WARMUP,
        active_steps=ACTIVE, profile_dir=folder, tpu_host_tracer_level=0,
        tpu_annotations_only=True,
    ) as trace:
        for step in range(WARMUP, WARMUP + ACTIVE):
            with trace.step_context(step, label=label):
                _require(trace._active and trace._prof is not None, "profiler did not start")
                callback()
    _require(trace._finished and "profiler teardown error" not in messages.getvalue().lower(),
             "profiler teardown failed")
    profiler.synchronize(device)


def profile_steps(ctx, profile_dir: Path, callback):
    """Call callback() 3+5 times per rank. Rank zero returns the private capture receipt.

    All four workers must enter. The callback owns input preparation and
    autocast and must not perform collectives. Its return value is discarded.
    """
    import torch
    from lookwhere import wandb_xprof
    from lookwhere.dense_hybrid_latency import owner_turn
    from textaware.offline_profile import _seal
    from tools import frozen_b

    root = Path(profile_dir)

    def setup():
        _require(ctx.enabled and ctx.backend == "tpu_dist" and ctx.world_size == RANKS
                 and ctx.rank == ctx.local_rank and 0 <= ctx.rank < RANKS
                 and ctx.device.type == "tpu", "expected four local TPU workers")
        _require(callable(callback) and root.name and root.absolute() == root.resolve(),
                 "invalid callback or profile path")
        return frozen_b.sha([str(root.resolve()), PROFILE])

    key = frozen_b.coordinated(ctx, "profile setup", setup)
    frozen_b.d3.consensus(ctx, key)

    def prepare():
        if ctx.is_main:
            root.mkdir(mode=0o700, parents=True, exist_ok=True)
            _require(not any(root.iterdir()), "profile directory must be fresh")
            for rank in range(RANKS):
                (root / f"rank-{rank}").mkdir(mode=0o700)

    frozen_b.coordinated(ctx, "profile directories", prepare)
    # One active profiler per host. Peers wait on host receipts, outside TPU
    # collectives. An unsuccessful owner signals failure to all other ranks.
    with torch.inference_mode():
        for rank in range(RANKS):
            with owner_turn(root, rank, ctx.rank, key, timeout=3600) as owner:
                if owner:
                    _capture(ctx.device, root / f"rank-{rank}", rank, callback, wandb_xprof)

    def seal():
        if ctx.is_main:
            discover_xplanes(root)
            return _seal(root, PROFILE, LABEL)

    return frozen_b.coordinated(ctx, "profile readback", seal)


def profile_summary(profile_dir: Path):
    """Reauthenticate capture files before CPU conversion. Emit numeric fields only."""
    from tools import report_refcoco_decoder_profiles as decoder
    from tools import report_refcoco_profiles as report
    from tools import textaware_profile_figures as figures

    planes = discover_xplanes(profile_dir)
    seal = profile_dir / "capture.json"
    _require(_regular(seal), "missing profile seal")
    receipt = json.loads(seal.read_bytes())
    _require(receipt["active_markers"] == RANKS * ACTIVE
             and all(receipt.get(k) == v for k, v in PROFILE.items())
             and len(receipt["timing"]) == RANKS, "unexpected profile settings")
    result = []
    for key in ("xplane_sha256", "trace_sha256"):
        _require(len(receipt["ranks"]) == RANKS
                 and len({r[key] for r in receipt["ranks"]}) == RANKS, "duplicate profile")
    for rank, path in planes.items():
        pins = receipt["ranks"][rank]
        _require(pins["rank"] == rank, "rank order drift")
        _, trace = figures._read(profile_dir / f"rank-{rank}", "*.trace.json")
        _require(sha256(trace).hexdigest() == pins["trace_sha256"], "changed trace")
        _require(decoder._check_filter(trace) >= ACTIVE, "missing annotations")
        timing = report._timing(trace, INTERVENTION, rank, receipt["timing"][rank])
        del trace
        plane = path.read_bytes()
        _require(sha256(plane).hexdigest() == pins["xplane_sha256"], "changed XPlane")
        # Preserve the XPlane basename for XProf. Isolate the converter cache
        # per rank and never write derived files into the capture directory.
        with TemporaryDirectory() as scratch:
            raw = decoder._convert(plane, path.name, Path(scratch))
            stats = decoder._counters(*raw)
        del plane, raw
        _require(stats["roofline"] is not None or stats["duty_cycle_pct"] is not None,
                 "unreadable XProf program and overview")
        result.append(dict(
            rank=rank, marker_ms=[t / 1e9 for t in timing["marker_duration_ps"]],
            marker_p50_ms=timing["marker_p50_ms"],
            tpu_event_union_ms=[t / 1e9 for t in timing["tpu_event_union_ps"]],
            duty_cycle_pct=stats["duty_cycle_pct"], mxu_utilization_pct=stats["mxu_utilization_pct"],
            allocator_peak_hbm_gib=(stats["memory"] or {}).get("peak_hbm_gib"),
            memory_status=stats["memory_status"], roofline=stats["roofline"],
            roofline_efficiency_pct=stats["roofline_efficiency_pct"],
        ))
    return dict(**PROFILE, ranks=result)


def _job(value):
    _require(isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", value),
             "expected a short job label")
    return value


def _utc(stamp):
    dt = datetime.fromisoformat(stamp)
    _require(dt.tzinfo is not None, "timestamp needs a UTC offset")
    return dt.astimezone(timezone.utc).isoformat(timespec="microseconds")


def _percent(value):
    if value is not None:
        _require(type(value) in (int, float) and 0 <= value <= 100, "invalid percentage")
    return value


def _index(items, key):
    result = {}
    for item in items:
        i = item[key]
        _require(type(i) is int and 0 <= i < RANKS and i not in result, "invalid chip ID")
        result[i] = item
    return result


def _utilization(items, key, field):
    # tpu-info may return an error string or no values even with exit status 0.
    if items is None or (isinstance(items, str) and items.startswith("ERROR:")):
        return {}
    return {i: _percent(row[field]) for i, row in _index(items, key).items()}


def _sample(job, data):
    """Project tpu-info query JSON to v6e's one core per chip, by ID, never list order."""
    metrics = data["metrics"]
    memory = _index(metrics["hbm_usage"], "device_id")
    _require(len(memory) == RANKS, "incomplete HBM counters")
    duty = _utilization(metrics.get("duty_cycle_percent"), "device_id", "duty_cycle_pct")
    tc = _utilization(metrics.get("tensorcore_utilization"), "core_id", "utilization")
    chips = []
    for i in range(RANKS):
        h = memory[i]
        used, total = h["memory_usage"], h["total_memory"]
        _require(type(used) is int and type(total) is int and 0 <= used <= total and total > 0,
                 "invalid HBM usage")
        chips.append(dict(device_id=i, memory_usage=used, total_memory=total,
                          duty_cycle_pct=_percent(duty.get(i, h.get("duty_cycle_pct")))))
    return dict(job=_job(job), timestamp=_utc(data["timestamp"]),
                metrics=dict(hbm_usage=chips, tensorcore_utilization=[
                    dict(core_id=i, utilization=tc[i]) for i in sorted(tc)]))


def _private(path):
    return open(path, "x", encoding="utf-8", opener=lambda p, f: os.open(p, f, 0o600))


def _query():
    proc = subprocess.run(
        ["tpu-info", "query", "--metric", *METRICS, "--format", "json"],
        timeout=12, capture_output=True, check=True,
    )
    return json.loads(proc.stdout)


def sample(job, output, stop_file, interval=6, max_seconds=43200):
    """One private chronological file per invocation. No retries of the measured job."""
    _job(job)
    _require(1 <= interval <= 300 and 1 <= max_seconds <= 43200, "invalid sampler bounds")
    _require(stop_file.resolve() != output.resolve() and not os.path.lexists(stop_file),
             "expected a fresh, separate stop file")
    _require(shutil.which("tpu-info"), "put the isolated tpu-info executable on PATH")
    deadline = time.monotonic() + max_seconds
    seen = 0
    with _private(output) as stream:
        while not os.path.lexists(stop_file):
            now = time.monotonic()
            if now >= deadline:
                raise TimeoutError("sampler expired without a stop file")
            try:
                row = _sample(job, _query())
            except (subprocess.SubprocessError, ValueError, TypeError, KeyError):
                # Record coverage gaps without persisting stderr or arbitrary query fields.
                row = dict(job=job, timestamp=datetime.now(timezone.utc).isoformat(), missed=True)
            else:
                seen += 1
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            wake = min(deadline, now + interval)
            while not os.path.lexists(stop_file) and (left := wake - time.monotonic()) > 0:
                time.sleep(min(0.5, left))
    _require(seen, "no complete four-chip samples")


def _stats(values):
    valid = [v for v in values if v is not None]
    return dict(count=len(valid), mean=fmean(valid) if valid else None,
                median=median(valid) if valid else None, peak=max(valid, default=None))


def _job_summary(job, polls):
    valid = [r for r in polls if not r.get("missed")]
    _require(valid, "job has no complete HBM samples")
    times = [datetime.fromisoformat(r["timestamp"]) for r in valid]
    gaps = [(b - a).total_seconds() for a, b in zip(times, times[1:])]
    _require(all(g > 0 for g in gaps), "duplicate sample time")
    chips = []
    for i in range(RANKS):
        series = []
        capacities = set()
        for row in valid:
            metrics = row["metrics"]
            h = metrics["hbm_usage"][i]
            capacities.add(h["total_memory"])
            tc = _index(metrics["tensorcore_utilization"], "core_id").get(i)
            series.append(dict(timestamp=row["timestamp"], hbm_bytes=h["memory_usage"],
                               tensorcore_pct=tc["utilization"] if tc else None,
                               duty_cycle_pct=h["duty_cycle_pct"]))
        _require(len(capacities) == 1, "HBM capacity changed")
        chips.append(dict(device_id=i, capacity_bytes=capacities.pop(),
                          sampled_peak_hbm_gib=max(x["hbm_bytes"] for x in series) / GIB,
                          tensorcore_pct=_stats(x["tensorcore_pct"] for x in series),
                          duty_cycle_pct=_stats(x["duty_cycle_pct"] for x in series), series=series))
    return dict(job=job, samples=len(valid), missed_polls=len(polls)-len(valid),
                first=valid[0]["timestamp"], last=valid[-1]["timestamp"],
                max_gap_seconds=max(gaps, default=None),
                sampled_peak_hbm_gib=max(c["sampled_peak_hbm_gib"] for c in chips), chips=chips)


def summarize(paths):
    """Private summary. Time order spans launches, with no pooling across job labels."""
    jobs = defaultdict(list)
    for path in paths:
        _require(_regular(path), "missing or empty sampler file")
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                _require(line.endswith("\n"), "torn telemetry row")
                raw = json.loads(line)
                job = _job(raw["job"])
                if raw.get("missed") is True:
                    row = dict(missed=True, timestamp=_utc(raw["timestamp"]))
                else:
                    row = _sample(job, raw)
                jobs[job].append(row)
    return sorted((_job_summary(job, sorted(rows, key=lambda row: row["timestamp"]))
                   for job, rows in jobs.items()), key=lambda item: item["first"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    poll = commands.add_parser("sample", allow_abbrev=False)
    poll.add_argument("--job", required=True)
    poll.add_argument("--output", type=Path, required=True)
    poll.add_argument("--stop-file", type=Path, required=True)
    poll.add_argument("--interval", type=float, default=6)
    poll.add_argument("--max-seconds", type=int, default=43200)
    stats = commands.add_parser("summary", allow_abbrev=False)
    stats.add_argument("--samples", type=Path, nargs="+", default=[])
    stats.add_argument("--profile-dir", type=Path, action="append", default=[],
                       help="One sealed capture root per seed, in reporting order. Repeat as needed.")
    stats.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "sample":
        sample(args.job, args.output, args.stop_file, args.interval, args.max_seconds)
        return
    if not args.samples and not args.profile_dir:
        parser.error("provide --samples or --profile-dir")
    _require(len({p.resolve() for p in args.profile_dir}) == len(args.profile_dir),
             "duplicate profile directory")
    data = dict(schema="reader-telemetry-v1", jobs=summarize(args.samples),
                profiles=[profile_summary(p) for p in args.profile_dir])
    payload = json.dumps(data, sort_keys=True, allow_nan=False)
    with _private(args.output) as stream:
        stream.write(payload + "\n")


if __name__ == "__main__":
    main()
