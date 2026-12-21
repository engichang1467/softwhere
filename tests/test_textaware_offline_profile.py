"""Synthetic CPU-only traces. Never initialize a process group, device or live profiler."""

from contextlib import contextmanager, nullcontext
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest
import torch

from textaware import offline_profile as profile
from tools.textaware_profile_figures import _check_capture


@pytest.fixture
def root():
    with TemporaryDirectory(dir=".") as temp:
        yield Path(temp) / "replay"


def example(rank, arm="C"):
    events = [dict(name="process_name", pid=7, args={"name": "/device:TPU:0"})]
    for i in range(3, 8):
        start = i * 1000
        events.append(dict(name=f"textaware_{arm}_r{rank}#{i}", cat="user_annotation", pid=1,
                           ph="X", ts=start, dur=200))
        # Two nested device lanes, a gap, a second clipped slice and unrelated CPU work.
        for a, b in [(-10, 70), (30, 100), (40, 60), (180, 210), (200, 260)]:
            events.append(dict(name="private-op", ph="X", pid=7, ts=start+a, dur=b-a))
        events.append(dict(name="private-host", ph="X", pid=3, ts=start, dur=200))
    return dict(traceEvents=events[::-1], internal="never-publish")


def archive(root, arm="C"):
    files = []
    for rank in range(4):
        folder = root / f"rank-{rank}" / "plugins" / "profile"
        folder.mkdir(parents=True)
        plane = folder / "private-host.xplane.pb"
        trace = folder / "private-host.pt.trace.json"
        plane.write_bytes(bytes([rank]))
        trace.write_text(json.dumps(example(rank, arm)))
        files.append((plane, trace))
    return files


def simulated(monkeypatch, rank, *, peer_failed=0, mismatch=False):
    device = SimpleNamespace(type="tpu")
    events = []
    tensor = torch.tensor

    def cpu_tensor(values, *, device, dtype):
        assert device.type == "tpu" and dtype == torch.int32
        return tensor(values, dtype=dtype)

    def reduce(t):
        if t.numel() == 32:
            return t * 4 + int(mismatch)
        events.append(("status", t.item()))
        if sum(type(x) is tuple for x in events) == peer_failed:
            return t + 1
        return t

    class FakeCapture(nullcontext):
        def __init__(self, dev, name, n, **kwargs):
            super().__init__(self)
            assert dev is device and n == 8
            assert kwargs["start_step"] == 3 and kwargs["active_steps"] == 5 and kwargs["enabled"]
            assert kwargs["profile_dir"].name == f"rank-{rank}"
            self.name = name
            self.root = kwargs["profile_dir"].parent

        @contextmanager
        def step_context(self, index, label):
            assert label == self.name
            events.append(f"{label}#{index}")
            yield
            events.append("drained")

        def __exit__(self, *args):
            if rank == 0 and args[0] is None:
                archive(self.root, self.name.split("_")[1])
            events.append("closed")

    monkeypatch.setattr(profile, "dist", SimpleNamespace(
        get_rank=lambda: rank, get_world_size=lambda: 4, is_initialized=lambda: True,
        get_backend=lambda: "tpu_dist"))
    monkeypatch.setattr(profile, "XProfCapture", FakeCapture)
    monkeypatch.setattr(profile, "synchronize", lambda d: events.append("sync"))
    monkeypatch.setattr(profile, "all_reduce_sum", reduce)
    monkeypatch.setattr(torch, "tensor", cpu_tensor)
    return device, events


@pytest.mark.parametrize("rank", range(4))
def test_capture_order_and_private_receipt(root, monkeypatch, rank):
    device, events = simulated(monkeypatch, rank)
    args = SimpleNamespace(output=root, arm="C", seed=43, profile_phase="decode", extra="never-publish")

    def step():
        assert torch.is_inference_mode_enabled()
        events.append("step")
        return "never-publish"

    receipt = profile.capture(args, step, device, rank, 4)
    timeline = [x for x in events if isinstance(x, str)]
    assert timeline == ["sync"] + ["step", "sync"] * 3 + [
        event for i in range(3, 8) for event in (f"textaware_C_r{rank}#{i}", "step", "drained")
    ] + ["closed", "sync"]
    assert events[-2:] == [("status", 0), ("status", 0)]
    if rank:
        assert receipt is None and not (root / "capture.json").exists()
        return
    raw = (root / "capture.json").read_text()
    assert json.loads(raw) == receipt
    assert all(k not in raw for k in ("private", "never-publish", str(root), "traceEvents", "hostname"))
    assert receipt["active_markers"] == 20 and receipt["phase"] == "decode"
    assert receipt["warmup"] == 3 and receipt["active"] == 5
    assert root.stat().st_mode & 0o077 == 0
    _check_capture(root, "C", 43, ("textaware_C", 3, 5), receipt["ranks"])
    for r, (record, timing) in enumerate(zip(receipt["ranks"], receipt["timing"], strict=True)):
        assert record["rank"] == r
        assert record["xplane_sha256"] == hashlib.sha256(bytes([r])).hexdigest()
        assert record["trace_sha256"] == hashlib.sha256(json.dumps(example(r)).encode()).hexdigest()
        assert timing == dict(rank=r, active_steps=5, marker_ms=[.2]*5, tpu_event_union_ms=[.12]*5)


@pytest.mark.parametrize("fault", ["missing", "wrong-rank", "no-rank", "overlap", "truncated",
                                    "warning", "limit", "dropped", "device", "empty-step", "infinite",
                                    "nested", "diagnostic", "message"])
def test_reject_bad_window(fault):
    trace = example(2)
    events = trace["traceEvents"]
    mark = next(e for e in events if e.get("cat") == "user_annotation")
    if fault == "missing":
        events.remove(mark)
    elif fault == "wrong-rank":
        mark["name"] = "textaware_C_r0#7"
    elif fault == "no-rank":
        mark["name"] = "textaware_C#7"
    elif fault == "overlap":
        mark["ts"] = 6100
    elif fault == "truncated":
        trace["truncated"] = True
    elif fault == "warning":
        trace["warnings"] = ["Hit maximum event limit, truncating trace"]
    elif fault == "limit":
        events.append({"name": "Hit maximum event limit"})
    elif fault == "dropped":
        trace["droppedEvents"] = 3
    elif fault == "nested":
        trace["metadata"] = {"session": {"eventLimitReached": True}}
    elif fault == "diagnostic":
        events.append(dict(name="profiler", ph="M", args={"events_dropped": 42}))
    elif fault == "message":
        events.append(dict(name="profiler", args={"message": "Truncating trace"}))
    elif fault == "device":
        events.pop()
    elif fault == "empty-step":
        events[:] = [e for e in events if not (e.get("pid") == 7 and e.get("ts", 0) >= 6900)]
    else:
        events.append(dict(name="aux", ph="X", pid=7, ts=0, dur=float("inf")))
    with pytest.raises(ValueError):
        profile._measure(trace, "textaware_C", 2)


@pytest.mark.parametrize("fault", ["duplicate", "foreign", "lost", "extra", "torn", "symlink"])
def test_no_incomplete_receipt(root, fault):
    files = archive(root)
    plane, trace = files[-1]
    if fault == "duplicate":
        plane.write_bytes(files[0][0].read_bytes())
    elif fault == "foreign":
        trace.write_text(json.dumps(example(0)))
    elif fault == "lost":
        plane.unlink()
    elif fault == "extra":
        (root / "rank-4").mkdir()
    elif fault == "torn":
        trace.write_text("{")
    else:
        trace.unlink()
        trace.symlink_to(files[0][1].resolve())
    with pytest.raises(ValueError):
        profile._seal(root, {}, "textaware_C")
    assert not (root / "capture.json").exists()


@pytest.mark.parametrize("fault", ["step", "seal", "folder", "mismatch", "rank", "phase", "world"])
def test_local_failure_is_signalled(root, monkeypatch, fault):
    device, events = simulated(monkeypatch, 0, mismatch=fault == "mismatch")
    args = SimpleNamespace(output=root, arm="C", seed=42)

    def fail(*args):
        raise ValueError("synthetic failure")

    if fault == "seal":
        monkeypatch.setattr(profile, "_seal", fail)
    if fault == "folder":
        root.mkdir()
    if fault == "phase":
        args.profile_phase = "private-host"
    with pytest.raises(ValueError, match="synthetic failure" if fault in ("seal", "step") else None):
        profile.capture(args, fail if fault == "step" else lambda: None, device,
                        1 if fault == "rank" else 0, 2 if fault == "world" else 4)
    assert events[-1] == ("status", 1)
    assert not (root / "capture.json").exists()


def test_peer_waits_through_failed_seal(root, monkeypatch):
    device, events = simulated(monkeypatch, 3, peer_failed=6)
    with pytest.raises(RuntimeError, match="verification"):
        profile.capture(SimpleNamespace(output=root), lambda: None, device, 3, 4)
    assert events[-3:] == ["sync", ("status", 0), ("status", 0)]


def test_never_initializes_a_group(root, monkeypatch):
    device, _ = simulated(monkeypatch, 0)
    monkeypatch.setattr(profile.dist, "is_initialized", lambda: False)
    with pytest.raises(RuntimeError, match="initialized"):
        profile.capture(SimpleNamespace(output=root), lambda: None, device, 0, 4)
    assert not root.exists()


def test_output_only_and_warmup_rendezvous(root, monkeypatch):
    device, events = simulated(monkeypatch, 0)
    report = profile.capture(SimpleNamespace(output=root), lambda: events.append("step"), device, 0, 4)
    assert report["phase"] == "offline" and report["arm"] is report["seed"] is None
    assert events[events.index("textaware_offline_r0#3")-2:events.index("textaware_offline_r0#3")] == [
        "sync", ("status", 0)]


@pytest.mark.parametrize("rank", [0, 3])
def test_active_failure_closes_trace_before_error_reduction(root, monkeypatch, rank):
    device, events = simulated(monkeypatch, rank)

    def step():
        if "drained" in events:
            raise RuntimeError("Failed active step")

    with pytest.raises(RuntimeError, match="Failed active step"):
        profile.capture(SimpleNamespace(output=root), step, device, rank, 4)
    assert events[-2:] == ["closed", ("status", 1)]
    assert not (root / "capture.json").exists()
