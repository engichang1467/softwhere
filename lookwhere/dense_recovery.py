"""Authenticate a completed pilot readout without relaxing the training resume guard."""

import hashlib
import io
import json
import re
import time

from .dense_audit import digest, write_json
from .dense_engine import create_probe, restore_progress
from .dense_operating_point import BUDGETS


def bind_source(info, source, checksum):
    """Only the scoring revision may change. Earlier manifests omit three defaults."""
    if (not re.fullmatch("[0-9a-f]{64}", checksum)
            or not re.fullmatch("[0-9a-f]{40}", source["commit"])
            or info["mode"] != "pilot" or info["evaluation_split"] != "train_calibration"
            or info["registration_sha256"] is not None or info["profile_fit"]
            or (info["train_count"], info["eval_count"], info["batch"]) != (18176, 2019, 32)
            or info["eval_k"] != list(BUDGETS) or not info["common_allocation"]
            or "score_source" in source or "score_source" in info):
        raise ValueError("Score-only recovery requires a pinned full training-only pilot")
    expected = dict(profile_fit=False, retain_pixels=False, transfer_window=1)
    expected.update(source)
    expected["commit"] = info["commit"]
    if digest(expected) != digest(info):
        raise ValueError("Pilot inputs or execution settings changed")
    return dict(commit=source["commit"], identity=digest(source), readout_sha256=checksum)


def readout_identity(root, info, checksum):
    """Bind the copied bytes to the archived manifest and the current scoring manifest."""
    if "score_source" not in info:
        return digest(info)
    current = info.copy()
    bound = current.pop("score_source")
    original = json.loads((root / "source.json").read_bytes())
    if bound != bind_source(current, original, checksum):
        raise ValueError("Source manifest or checkpoint changed")
    return bound["identity"]


def restore_for_scoring(args, ctx, info, source, barrier):
    """Load an immutable copy on each rank. No fit iterator or optimizer updates."""
    root = args.output
    path = root / "readout.pt"
    raw = (args.score_from / "readout.pt").read_bytes()
    if hashlib.sha256(raw).hexdigest() != args.score_sha256:
        raise ValueError("Wrong source readout SHA256")
    if ctx.is_main:
        write_json(root / "source.json", source)
        with path.open("xb") as stream:
            stream.write(raw)
    barrier(ctx)
    start = time.time()
    checksum = hashlib.sha256(path.read_bytes()).hexdigest()
    identity = readout_identity(root, info, checksum)
    probe, optimizer = create_probe(args.seed, ctx.device)
    steps = info["train_count"] // info["batch"]
    cursor = restore_progress(io.BytesIO(raw), identity, probe, optimizer, steps)
    if (cursor != steps or len(optimizer.state) != len(list(probe.parameters()))
            or any(float(s["step"]) != steps for s in optimizer.state.values())):
        raise ValueError("Score-only replay requires a fully fitted checkpoint")
    write_json(root / f"fit-time-{ctx.rank}.json",
               dict(start_unix=start, stop_unix=time.time(), phase="restore", resumed_step=cursor,
                    updates=0, input_wait_s=[], rank=ctx.rank))
    return probe.eval().requires_grad_(False)
