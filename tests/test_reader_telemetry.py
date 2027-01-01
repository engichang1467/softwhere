"""Only synthetic records and fake profile contexts. Never invoke tpu-info or hardware."""
from contextlib import contextmanager
import json
from types import SimpleNamespace

import pytest

from tools import reader_telemetry as rt


def poll(job="measure-42", second=0):
    return {
        "job": job,
        "timestamp": f"2027-01-01T00:00:{second:02d}Z",
        "private": "OMIT_ME",
        "metrics": {
            "hbm_usage": [dict(device_id=i, memory_usage=(i+1)*rt.GIB + second,
                               total_memory=32*rt.GIB, duty_cycle_pct=0) for i in (1, 2, 0, 3)],
            "duty_cycle_percent": [dict(device_id=i, duty_cycle_pct=50+i) for i in reversed(range(4))],
            "tensorcore_utilization": [dict(core_id=i, utilization=10*i) for i in range(4)],
            "do_not_copy": "OMIT_ME",
        },
    }


def test_private_summary_from_multiple_jobs(tmp_path):
    a, b = tmp_path / "log-a", tmp_path / "log-b"
    late = poll("measure-43", 40)
    late["metrics"]["tensorcore_utilization"] = "ERROR: OMIT_ME"
    b.write_text(json.dumps(late) + "\n")
    early = poll()
    normalized = rt._sample(early["job"], early)
    assert "OMIT_ME" not in json.dumps(normalized)
    gap = {"job": early["job"], "timestamp": poll(second=4)["timestamp"], "missed": True}
    a.write_text("".join(json.dumps(x)+"\n" for x in (poll(second=9), gap, normalized)))
    out = tmp_path / "report"
    args = ["summary", "--samples", str(b), str(a), "--output", str(out)]
    rt.main(args)
    assert out.stat().st_mode & 0o077 == 0
    assert "OMIT_ME" not in out.read_text()
    jobs = json.loads(out.read_text())["jobs"]
    first, last = jobs
    assert [r["job"] for r in jobs] == ["measure-42", "measure-43"]
    assert (first["samples"], first["missed_polls"], first["max_gap_seconds"]) == (2, 1, 9)
    assert first["sampled_peak_hbm_gib"] == 4 + 9/rt.GIB
    for i, chip in enumerate(first["chips"]):
        assert chip["device_id"] == i and chip["capacity_bytes"] == 32*rt.GIB
        assert chip["tensorcore_pct"]["mean"] == 10*i
        assert chip["duty_cycle_pct"]["median"] == 50+i
        assert chip["series"][0]["timestamp"] == first["first"] < first["last"]
        assert chip["series"][1]["hbm_bytes"] == (i+1)*rt.GIB + 9
        assert last["chips"][i]["tensorcore_pct"]["count"] == 0
        assert last["chips"][i]["tensorcore_pct"]["peak"] is None
    with pytest.raises(FileExistsError):
        rt.main(args)


@pytest.mark.parametrize("issue", ["missing", "dup", "bool", "negative", "over", "nan", "utc", "tag"])
def test_reject_malformed_samples(issue):
    row = poll()
    metrics = row["metrics"]
    memory = metrics["hbm_usage"]
    if issue == "missing":
        memory.pop()
    elif issue == "dup":
        memory[0]["device_id"] = 2
    elif issue == "bool":
        memory[0]["device_id"] = True
    elif issue == "negative":
        memory[0]["memory_usage"] = -1
    elif issue == "over":
        metrics["duty_cycle_percent"][0]["duty_cycle_pct"] = 101
    elif issue == "nan":
        metrics["tensorcore_utilization"][1]["utilization"] = float("nan")
    elif issue == "utc":
        row["timestamp"] = "2027-01-01T04:05:06"
    else:
        row["job"] = "../identity"
    with pytest.raises(ValueError):
        rt._sample(row["job"], row)


@pytest.mark.parametrize("issue", ["duplicate", "capacity", "torn", "all_missed"])
def test_record_integrity(tmp_path, issue):
    start, end = poll(), poll(second=5)
    if issue == "duplicate":
        end["timestamp"] = "2027-01-01T01:00:00+01:00"
    if issue == "capacity":
        end["metrics"]["hbm_usage"][0]["total_memory"] += 1
    if issue == "all_missed":
        start["missed"] = end["missed"] = True
    path = tmp_path / "records.jsonl"
    path.write_text(json.dumps(start)+"\n"+json.dumps(end)+("" if issue == "torn" else "\n"))
    with pytest.raises(ValueError):
        rt.summarize([path])


@pytest.mark.parametrize("failure", [None, "startup", "teardown", "callback"])
def test_capture_contract(tmp_path, failure):
    sequence = []

    class Capture:
        def __init__(self, device, name, total, **kwargs):
            assert device == "stub" and name == "textaware_A_r2" and total == 8
            assert kwargs == dict(enabled=True, start_step=3, active_steps=5, profile_dir=tmp_path,
                                  tpu_host_tracer_level=0, tpu_annotations_only=True)
            self._prof = object()
            self._active = failure != "startup"
            self._finished = False

        def __enter__(self):
            sequence.append("start")
            return self

        def __exit__(self, *args):
            self._finished = True
            if failure == "teardown":
                print("[xprof] Warning: profiler teardown error (synthetic).")

        @contextmanager
        def step_context(self, step, label):
            assert label == "textaware_A_r2"
            sequence.append(step)
            yield

    def callback():
        if failure == "callback" and sequence[-1:] == [3]:
            raise ValueError("synthetic callback")
        sequence.append("invoke")

    stub = SimpleNamespace(XProfCapture=Capture, synchronize=lambda device: sequence.append("sync"))
    if failure:
        with pytest.raises(ValueError):
            rt._capture("stub", tmp_path, 2, callback, stub)
        if failure == "startup":
            assert sequence.count("invoke") == 3
    else:
        rt._capture("stub", tmp_path, 2, callback, stub)
        assert sequence[:7] == ["invoke", "sync"] * 3 + ["start"]
        assert sequence[7:] == [x for i in range(3, 8) for x in (i, "invoke")] + ["sync"]


def traces(root):
    planes = []
    for rank in range(4):
        folder = root / f"rank-{rank}" / "plugins" / "profile" / "capture"
        folder.mkdir(parents=True)
        plane = folder / f"PRIVATE_HOST_{rank}.xplane.pb"
        plane.write_bytes(bytes([rank]))
        planes.append(plane)
        events = [dict(name="process_name", pid=3, ph="M", args={"name": "/device:TPU:0"})]
        for i in range(3, 8):
            events.append(dict(name=f"textaware_A_r{rank}#{i}", cat="user_annotation", ph="X",
                               pid=1, tid=2, ts=100*i, dur=50))
            events.append(dict(name="PRIVATE_OP", ph="X", pid=3, tid=4, ts=100*i+1, dur=20))
        trace = dict(traceEvents=events, distributedInfo=dict(rank=rank, world_size=4, backend="tpu_dist"))
        (folder / "private.pt.trace.json").write_text(json.dumps(trace))
    return planes


@pytest.mark.parametrize("issue", ["missing", "duplicate", "empty", "symlink", "wrong_rank", "stray"])
def test_safe_discovery(tmp_path, issue):
    planes = traces(tmp_path)
    assert rt.discover_xplanes(tmp_path) == dict(enumerate(planes))
    first = planes[0]
    if issue in ("missing", "symlink"):
        first.unlink()
        if issue == "symlink":
            first.symlink_to(planes[1])
    elif issue == "empty":
        first.write_bytes(b"")
    elif issue == "duplicate":
        (first.parent/"extra_0.xplane.pb").write_bytes(b"x")
    elif issue == "wrong_rank":
        first.rename(first.parent/"wrong_1.xplane.pb")
    else:
        (tmp_path/"extra.xplane.pb").write_bytes(b"x")
    with pytest.raises(ValueError):
        rt.discover_xplanes(tmp_path)


def test_sealed_profile_cpu_summary(tmp_path, monkeypatch):
    from textaware.offline_profile import _seal
    from tools import report_refcoco_decoder_profiles as decoder

    planes = traces(tmp_path)
    receipt = _seal(tmp_path, rt.PROFILE, rt.LABEL)
    assert receipt["active_markers"] == 20

    def convert(plane, name, scratch):
        assert name == f"PRIVATE_HOST_{plane[0]}.xplane.pb"
        overview = [dict(p=dict(device_duty_cycle_percent="11%", hardware_utilization_unavailable="true",
                                mxu_utilization_percent=0, hostname="PRIVATE_HOST"))]
        values = dict(operation="Program", step="Total", include_infeed_outfeed=True,
                      measured_flop_rate=100, hbm_bw=30, total_time=80, roofline_efficiency=.2)
        roof = dict(p=dict(peak_flop_rate=200, peak_hbm_bw=90), cols=[{"id": k} for k in values],
                    rows=[{"c": [{"v": v} for v in values.values()]}])
        return None, overview, roof

    monkeypatch.setattr(decoder, "_convert", convert)
    result = rt.profile_summary(tmp_path)
    assert (result["reader_family"], result["intervention"]) == ("B", "A")
    assert "arm" not in result and len(result["ranks"]) == 4
    assert "PRIVATE" not in json.dumps(result) and str(tmp_path) not in json.dumps(result)
    for i, row in enumerate(result["ranks"]):
        assert row["rank"] == i and row["marker_ms"] == [.05]*5
        assert row["tpu_event_union_ms"] == [.02]*5
        assert row["duty_cycle_pct"] == 11 and row["mxu_utilization_pct"] is None
        assert row["allocator_peak_hbm_gib"] is None
        assert row["roofline"]["program_compute_pct"] == 50
        assert row["roofline_efficiency_pct"] == 20
    monkeypatch.setattr(decoder, "_convert", lambda *args: (None, None, None))
    with pytest.raises(ValueError, match="unreadable"):
        rt.profile_summary(tmp_path)
    planes[0].write_bytes(b"altered")
    with pytest.raises(ValueError, match="changed XPlane"):
        rt.profile_summary(tmp_path)


def test_profile_steps_synthetic_handoff(tmp_path, monkeypatch):
    """One simulated rank and three fabricated peers. No device or profiler calls."""
    pytest.importorskip("transformers")
    from lookwhere import dense_hybrid_latency
    from tools import frozen_b

    ctx = SimpleNamespace(enabled=True, backend="tpu_dist", world_size=4, rank=0, local_rank=0,
                          device=SimpleNamespace(type="tpu"), is_main=True)
    root = tmp_path / "trace"
    steps = []
    ownership = []

    @contextmanager
    def turn(path, number, rank, plan, *, timeout):
        assert path == root and rank == 0 and len(plan) == 64
        ownership.append(number)
        yield number == rank

    def fake_capture(device, folder, rank, callback, profiler):
        assert device is ctx.device and folder == root / "rank-0" and rank == 0
        assert profiler.__name__.endswith("wandb_xprof")
        for _ in range(8):
            callback()
        traces(root)

    monkeypatch.setattr(frozen_b, "coordinated", lambda ctx, phase, f: f())
    monkeypatch.setattr(frozen_b.d3, "consensus", lambda ctx, key: None)
    monkeypatch.setattr(dense_hybrid_latency, "owner_turn", turn)
    monkeypatch.setattr(rt, "_capture", fake_capture)
    result = rt.profile_steps(ctx, root, lambda: steps.append(1))
    assert ownership == [0, 1, 2, 3] and len(steps) == 8
    assert result["active_markers"] == 20 and result["intervention"] == "A"
    assert result["reader_family"] == "B" and "arm" not in result
    with pytest.raises(ValueError, match="fresh"):
        rt.profile_steps(ctx, root, lambda: pytest.fail("stale attempt"))


def test_duplicate_profile_and_missing_evidence(tmp_path):
    args = ["summary", "--output", str(tmp_path / "unused")]
    with pytest.raises(ValueError, match="duplicate profile"):
        rt.main([*args, "--profile-dir", str(tmp_path), "--profile-dir", str(tmp_path)])
    traces(tmp_path)
    with pytest.raises(ValueError, match="missing profile seal"):
        rt.profile_summary(tmp_path)
