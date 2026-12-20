"""Bind one post-fit PR55 Kineto capture to its published rank summary.

The caller verifies the exact trace bytes. Only meta is suitable for release.
This module returns separate, unmerged trace lines. Enclosing module and op
intervals can overlap. Trace-line coverage cannot establish hardware utilization,
operation counts executed by the hardware, FLOPs or unprofiled latency.
"""

from collections.abc import Mapping
from decimal import Decimal
from math import isfinite, ulp
import re
from statistics import median


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _number(value):
    _require(type(value) in (float, int, str), "Missing numeric trace field")
    try:
        x = float(value)
    except (ValueError, OverflowError):
        raise ValueError("Invalid numeric trace field") from None
    _require(isfinite(x), "Nonfinite trace field")
    return x


def _identifier(x):
    return type(x) is int or (type(x) is str and bool(x.strip()))


def _metadata(events, prefix):
    processes, threads, markers = {}, {}, []
    devices, process_aliases, thread_aliases = set(), set(), set()
    blank_pids, blank_count = set(), 0
    for e in events:
        _require(isinstance(e, dict) and isinstance(e.get("name", ""), str), "Invalid trace event")
        name = e.get("name", "")
        if e.get("ph") == "X":
            _require(("pid" not in e or _identifier(e["pid"]))
                     and ("tid" not in e or _identifier(e["tid"])), "Invalid trace lane identifier")
        if "ts" in e:
            _number(e["ts"])
        if "dur" in e:
            _require(_number(e["dur"]) >= 0, "Negative trace duration")
        if name.startswith(prefix):
            markers.append(e)
        if name not in ("process_name", "thread_name"):
            continue
        args, pid, tid = e.get("args"), e.get("pid"), e.get("tid")
        _require(e.get("ph", "M") == "M" and _identifier(pid) and isinstance(args, dict)
                 and isinstance(args.get("name"), str)
                 and (args["name"].strip() or (name == "thread_name" and args["name"] == "")),
                 "Malformed lane metadata")
        title = args["name"]
        if name == "thread_name":
            _require(_identifier(tid), "Missing thread identifier")
            if title == "":
                blank_pids.add(pid)
                blank_count += 1
            if threads.setdefault((pid, tid), title) != title:
                thread_aliases.add((pid, tid))
        else:
            if title.startswith("/device:TPU:"):
                devices.add(pid)
            if processes.setdefault(pid, title) != title:
                process_aliases.add(pid)

    # Metadata can follow events. Any TPU name ever attached to a PID binds
    # that process and all its threads, even if its first name was a host name.
    _require(devices.isdisjoint(process_aliases)
             and all(pid not in devices for pid, _ in thread_aliases), "Conflicting TPU metadata")
    _require(devices.isdisjoint(blank_pids), "Blank TPU thread name")
    aliases = dict(host_process_aliases=len(process_aliases), host_thread_aliases=len(thread_aliases),
                   host_blank_thread_names=blank_count)
    core = [p for p in devices if re.fullmatch(r"/device:TPU:[0-9]+", processes[p])]
    _require(len(core) == 1, "Missing or ambiguous TensorCore process")
    main = core[0]
    sparse = [p for p in devices if re.fullmatch(r"/device:TPU:[0-9]+ SparseCore 0", processes[p])]
    _require(len(sparse) <= 1 and (not sparse or processes[sparse[0]] == processes[main] + " SparseCore 0"),
             "Mismatched SparseCore process")

    lanes = {}
    for j, (pid, title) in enumerate(((main, "XLA Ops"), (main, "XLA Modules"),
                                       (sparse[0] if sparse else None, "Sparse Core Modules"))):
        matches = [key for key, value in threads.items() if key[0] == pid and value == title]
        _require(len(matches) == 1 or (j == 2 and not matches), "Missing or ambiguous device lane")
        if matches:
            lanes[matches[0]] = j
    return devices, lanes, markers, aliases


def _zero(e):
    """Only explicit numeric zero widths were omitted from the old TPU count."""
    dur = e.get("dur")
    _require(type(dur) in (int, float, str) and dur != "", "Missing TPU duration")
    zero = dur == 0
    if zero:
        _require(_number(e.get("ts")) >= 0 and _identifier(e.get("tid")), "Invalid zero-width event")
    # Optional picosecond metadata only corroborates zero versus positive.
    # Do not rescale it or substitute it for a host-aligned trace duration.
    args = e.get("args", {})
    _require(isinstance(args, dict), "Malformed TPU event arguments")
    if "device_duration_ps" in args:
        ps = args["device_duration_ps"]
        _require(type(ps) in (str, int) and str(ps).isascii() and str(ps).isdecimal()
                 and (not str(ps).strip("0")) == zero, "Invalid or conflicting device duration")
    return zero


def _legacy(e):
    """Reproduce the published start + duration in floating-point microseconds."""
    start, dur = _number(e.get("ts")), _number(e.get("dur"))
    end = start + dur
    _require(e.get("ph") == "X" and start >= 0 and isfinite(end) and end > start,
             "Invalid complete trace span")
    return start, end


def _span(e, origin):
    # Subtract before scaling. Decimal preserves integer and decimal-string
    # offsets when the inputs are mixed. Already parsed floats retain only
    # their supplied precision. Round the duration independently, ties to even.
    ts, dur = e["ts"], e["dur"]
    try:
        delta = (ts - origin if type(ts) is type(origin) and type(ts) in (int, float)
                 else Decimal(ts) - Decimal(origin))
        start = round(delta * 1000)
        width = round((Decimal(dur) if type(dur) is str else dur) * 1000)
    except (ArithmeticError, ValueError):
        raise ValueError("Invalid nanosecond conversion") from None
    _require(width > 0, "Trace duration vanishes at nanosecond precision")
    return start, start + width


def _windows(markers, devices, prefix):
    _require(len(markers) == 5, "Expected exactly five host markers")
    markers.sort(key=lambda e: _number(e.get("ts")))
    origin = markers[0]["ts"]
    raw, windows = [], []
    for j, e in enumerate(markers, 3):
        _require(e["name"] == prefix + str(j) and _identifier(e.get("pid"))
                 and e["pid"] not in devices, "Unexpected host annotation")
        a, b = _legacy(e)
        x, y = _span(e, origin)
        _require(not raw or (a >= raw[-1][1] and x >= windows[-1][1]), "Overlapping host steps")
        # The old subtraction can round by an epoch-dependent amount.
        _require(abs((b - a)*1000 - (y - x)) <= .5 + 1000*ulp(b) + ulp(float(y - x)),
                 "Marker widths disagree across time units")
        raw.append((a, b))
        windows.append((x, y))
    return raw, windows, origin


def extract(events, label: str, proof: Mapping) -> tuple[list, list, list, list, dict]:
    """Return (windows, ops, modules, sparse, meta) from parsed traceEvents.

    Each sorted private list holds half-open integer ns pairs relative to #3.
    Keep untrimmed events, including negative starts and spans outside windows.
    The caller clips and unions each lane independently. Absent sparse work
    gives an empty list. #3..#7 are synchronized annotations for inputs 4..8
    after the primer at input 0. The live survival audit is disabled in capture.

    meta contains the five original activity fields (profiled_p50_ms is in ms)
    plus ops_events, modules_events and sparse_events across the whole trace.
    tpu_events and min_step_events include all positive complete TPU events,
    including nested overlays. They only check agreement with the receipt.
    zero_tpu counts excluded zero-width TPU events across all lanes, including
    the subsets zero_ops, zero_modules and zero_sparse. host_process_aliases
    and host_thread_aliases count distinct host keys with multiple names.
    host_blank_thread_names counts explicit empty host thread records, including repeats.
    """
    match = re.fullmatch(r"[a-z][a-z0-9_]*_r([0-3])", label) if isinstance(label, str) else None
    _require(match and isinstance(proof, Mapping) and type(proof.get("rank")) is int
             and proof["rank"] == int(match[1]) and proof.get("method", label) == label,
             "Mismatched profile label or rank")
    _require(isinstance(events, list) and type(proof.get("events")) is int
             and proof["events"] == len(events), "Trace event count changed")
    devices, lanes, markers, aliases = _metadata(events, label + "#")
    raw, windows, origin = _windows(markers, devices, label + "#")
    counts = [0] * 5
    spans = ([], [], [])
    zeros = [0, 0, 0]
    total = zero_tpu = 0
    for e in events:
        if e.get("ph") != "X" or e.get("pid") not in devices:
            continue
        lane = lanes.get((e["pid"], e.get("tid")))
        if _zero(e):
            zero_tpu += 1
            if lane is not None:
                zeros[lane] += 1
            continue
        start, end = _legacy(e)
        total += 1
        for j, (left, right) in enumerate(raw):
            if start < right and end > left:
                counts[j] += 1
        if lane is not None:
            spans[lane].append(_span(e, origin))
    _require(min(counts) > 0 and spans[0] and spans[1], "Missing TPU activity or core spans")
    meta = dict(events=len(events), active=len(raw), tpu_events=total, min_step_events=min(counts))
    _require(all(type(proof.get(k)) is int and proof[k] == v for k, v in meta.items()),
             "Profile activity differs from receipt")
    p50 = median(b - a for a, b in raw) / 1000
    _require(_number(proof.get("profiled_p50_ms")) == p50, "Profile median differs from receipt")
    meta["profiled_p50_ms"] = p50
    meta.update(aliases, zero_tpu=zero_tpu)
    for name, lane, dropped in zip(("ops", "modules", "sparse"), spans, zeros, strict=True):
        lane.sort()
        meta[name + "_events"] = len(lane)
        meta["zero_" + name] = dropped
    return windows, *spans, meta
