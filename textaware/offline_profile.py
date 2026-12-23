"""Bounded, isolated four-rank TorchTPU replay for offline TextAware inference.

Call capture on all ranks with a fresh shared args.output and the device from
device_utils.init_distributed("tpu"). The caller owns the model, input staging,
autocast, process group and final cleanup. Supply an equivalent workload for
each of eight step() calls, including cache state for a fixed decode position.
The first three calls warm up, the remaining five are synchronized annotations.

Only capture.json is aggregate evidence. Rank directories and launcher logs
remain private. Require a clean launcher exit and check stderr for XProf event
limit warnings too. Trace coverage is descriptive, not hardware utilization or
unprofiled serving latency.
"""

from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import re

import torch
import torch.distributed as dist

from device_utils import all_reduce_sum, synchronize
from tools.textaware_profile_figures import _read, _timing
from wandb_xprof import XProfCapture


_WARMUP, _ACTIVE, _RANKS = 3, 5, 4
_WARNING = re.compile(r"truncat(?:ed|ing) trace|trace (?:was )?truncated|hit (?:maximum )?event limit", re.I)
_LOSS = re.compile(r"truncat|event.?limit|dropped.?events|events.?dropped", re.I)


@contextmanager
def _together(device, phase):
    """A host-visible rendezvous even if a local Python check fails."""
    failed = True
    try:
        yield
        failed = False
    finally:
        status = torch.tensor([int(failed)], device=device, dtype=torch.int32)
        if all_reduce_sum(status).item() and not failed:
            raise RuntimeError(f"Another rank failed during offline profile {phase}")


def _coverage(spans, start, end):
    """Union of TPU slices clipped to a host marker, converting Kineto us to ms."""
    cursor = start
    used = 0.
    for left, right in spans:
        if left >= end:
            break
        if right > cursor:
            used += min(right, end) - max(left, cursor)
            cursor = min(right, end)
            if cursor == end:
                break
    if used <= 0:
        raise ValueError("Missing TPU interval coverage")
    return used / 1000


def _incomplete(value):
    """Look for loss flags in metadata and diagnostics, excluding the bulk event list."""
    if isinstance(value, dict):
        return any((_LOSS.search(k) and bool(v)) or _incomplete(v)
                   for k, v in value.items() if k != "traceEvents")
    if isinstance(value, list):
        return any(map(_incomplete, value))
    return isinstance(value, str) and bool(_WARNING.search(value))


def _measure(trace, label, rank):
    """Check the exact Kineto window. Never export names, paths or timestamps."""
    events = trace["traceEvents"]
    pids = {e["pid"] for e in events if e.get("name") == "process_name"
            and e.get("args", {}).get("name", "").startswith("/device:TPU:")}
    if not pids:
        raise ValueError("Missing TPU device metadata")
    if _incomplete(trace):
        raise ValueError("Trace reports truncation or dropped events")
    signature, durations = _timing(trace, rank)
    if signature != (label, _WARMUP, _ACTIVE):
        raise ValueError("Unexpected offline profile window")
    markers, spans = [], []
    for e in events:
        name = e.get("name", "")
        if (_WARNING.search(name) or e.get("ph") == "M" and _incomplete(e.get("args"))
                or _WARNING.search(str(e.get("args", {}).get("message", "")))):
            raise ValueError("Trace reports truncation")
        if e.get("ph") != "X":
            continue
        if e.get("cat") == "user_annotation" and name.startswith(label + "_r"):
            markers.append((e["ts"], e["ts"] + e["dur"], name))
        if e.get("pid") in pids and e.get("dur", 0) > 0:
            a, b = e["ts"], e["ts"] + e["dur"]
            if not math.isfinite(a) or not math.isfinite(b):
                raise ValueError("Invalid TPU interval")
            spans.append((a, b))
    markers.sort()
    expected = [f"{label}_r{rank}#{i}" for i in range(_WARMUP, _WARMUP + _ACTIVE)]
    if [name for _, _, name in markers] != expected:
        raise ValueError("Wrong rank or step labels")
    spans.sort()
    covered = [_coverage(spans, a, b) for a, b, _ in markers]
    return dict(rank=rank, active_steps=len(markers), marker_ms=durations, tpu_event_union_ms=covered)


def _seal(root, info, label):
    """Verify one rank at a time. Preserve the PR59 renderer's rank digest schema."""
    records, timing = [], []
    if {p.name for p in root.glob("rank-*")} != {f"rank-{r}" for r in range(_RANKS)}:
        raise ValueError("Expected exactly four profile ranks")
    for rank in range(_RANKS):
        folder = root / f"rank-{rank}"
        if not folder.is_dir() or folder.is_symlink():
            raise ValueError("Invalid rank directory")
        _, plane = _read(folder, "*.xplane.pb")
        plane_sha = hashlib.sha256(plane).hexdigest()
        del plane
        _, raw = _read(folder, "*.trace.json")
        timing.append(_measure(json.loads(raw), label, rank))
        records.append(dict(rank=rank, xplane_sha256=plane_sha, trace_sha256=hashlib.sha256(raw).hexdigest()))
        del raw
    for key in ("xplane_sha256", "trace_sha256"):
        if len({r[key] for r in records}) != _RANKS:
            raise ValueError("Duplicate profile capture")
    result = dict(**info, ranks=records, timing=timing, active_markers=sum(r["active_steps"] for r in timing))
    payload = json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n"
    with (root / "capture.json").open("x", encoding="utf-8") as stream:
        stream.write(payload)
    return result


def capture(args, step, device, rank, world_size):
    """Return a JSON-safe receipt on rank zero and None elsewhere.

    Only args.output is required. Optional arm A-D and seed 42/43 enable the
    PR59 renderer. Optional profile_phase is prefill, decode or offline.
    Use a separate directory for each phase, seed, arm and static shape.
    """
    if (getattr(device, "type", None) != "tpu" or not dist.is_initialized()
            or dist.get_backend() != "tpu_dist" or dist.get_world_size() != _RANKS):
        raise RuntimeError("Expected an initialized four-rank tpu_dist group")
    with _together(device, "configuration"):
        if (type(rank) is not int or rank != dist.get_rank()
                or type(world_size) is not int or world_size != _RANKS or not callable(step)):
            raise ValueError("Invalid rank, world size or step")
        root = args.output
        if not isinstance(root, Path) or not root.name or root.name == ".." or root.is_symlink() or root.exists():
            raise ValueError("Use a fresh dedicated profile directory")
        arm, seed = getattr(args, "arm", None), getattr(args, "seed", None)
        phase = getattr(args, "profile_phase", "offline")
        if (arm not in (None, "A", "B", "C", "D") or phase not in ("offline", "prefill", "decode")
                or seed is not None and (type(seed) is not int or seed not in (42, 43))):
            raise ValueError("Invalid offline profile labels")
        info = dict(arm=arm, seed=seed, phase=phase, world_size=world_size, warmup=_WARMUP, active=_ACTIVE)
        label = "textaware_" + (arm or "offline")
        digest = hashlib.sha256(json.dumps([str(root.resolve()), info], sort_keys=True).encode()).digest()
        identity = torch.tensor(list(digest), device=device, dtype=torch.int32)
    total = all_reduce_sum(identity.clone()).cpu()
    with _together(device, "identity"):
        if not torch.equal(total, identity.cpu() * world_size):
            raise ValueError("Ranks disagree on profile output or settings")
    with _together(device, "setup"):
        if rank == 0:
            root.mkdir(mode=0o700, parents=True, exist_ok=False)
        synchronize(device)
    name = f"{label}_r{rank}"
    # Drain every warmup and wait for the slowest rank before enabling tracing.
    with _together(device, "warmup"), torch.inference_mode():
        for _ in range(_WARMUP):
            step()
            synchronize(device)
    with _together(device, "capture"), torch.inference_mode():
        with XProfCapture(device, name, _WARMUP + _ACTIVE, enabled=True, start_step=_WARMUP,
                          active_steps=_ACTIVE, profile_dir=root / f"rank-{rank}") as trace:
            for i in range(_WARMUP, _WARMUP + _ACTIVE):
                # step_context drains the device before closing the host annotation.
                with trace.step_context(i, label=name):
                    step()
        synchronize(device)
    with _together(device, "verification"):
        receipt = _seal(root, info, label) if rank == 0 else None
    return receipt
