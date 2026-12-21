"""Only fabricated captures. No device, network, training, or archived inputs."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image
import pytest

from tools import textaware_profile_figures as fig


def memory():
    # Beyond 2**53, subtraction in FP64 would lose the 1 ps separation.
    base = 2**58
    shot = lambda offset, size: dict(timeOffsetPs=str(base + offset), aggregationStats=dict(
        heapAllocatedBytes=str(size), stackReservedBytes="1", peakBytesInUse="19"))
    summary = dict(memoryCapacity="24", peakStats={"peakBytesInUse": "12"}, peakBytesUsageLifetime="19")
    return {"memoryProfilePerAllocator": {"0": dict(profileSummary=summary, memoryProfileSnapshots=[
        shot(10**9, 8), shot(1, 11), shot(0, 4)])}}


def roof():
    cols = ["operation", "step", "include_infeed_outfeed", "measured_flop_rate", "hbm_bw", "total_time"]
    return dict(cols=[dict(id=x) for x in cols], p=dict(peak_flop_rate=100, peak_hbm_bw=12),
                rows=[dict(c=[{"v": x} for x in row]) for row in (
                    ("Program", "Total", True, 40, 3, 10),
                    ("Program", "Total", False, 20, 2, 9),
                    ("secret-op", "Total", True, 2, 1, 1))])


def events(i, count=2):
    meta = dict(name="process_name", pid=3, args=dict(name="/device:TPU:0"))
    ev = [meta, dict(name="ProfilerStep#0", cat="user_annotation", ph="X", ts=0, dur=20000)]
    for j in range(count):
        ev += [dict(name=f"private_r{i}#{j+4}", cat="user_annotation", ph="X", ts=j*5000, dur=1000+j*2000+i),
               dict(name="sensitive", ph="X", pid=3, ts=j*5000+10, dur=20)]
    return {"traceEvents": ev[::-1]}


@pytest.fixture
def temp():
    with TemporaryDirectory(dir=".") as d:
        yield Path(d)


def archive(temp, trace=True):
    root = temp / "private"
    for i in range(4):
        folder = root / f"rank-{i}" / "plugins" / "profile"
        folder.mkdir(parents=True)
        (folder / "host-private.xplane.pb").write_bytes(bytes([i]))
        if trace:
            (folder / "private.pt.trace.json").write_text(json.dumps(events(i)))
    return root


def test_exact_time_sort_and_capture_vs_lifetime():
    r, (x, y) = fig._memory(memory())
    assert x == [0, 1e-9, 1]
    assert y == [5/fig.GIB, 12/fig.GIB, 9/fig.GIB]
    assert r["sampled_peak_gib"] == r["peak_hbm_gib"] == 12/fig.GIB
    assert r["lifetime_peak_gib"] == 19/fig.GIB
    data = memory()
    data["memoryProfilePerAllocator"]["0"]["profileSummary"]["peakStats"]["peakBytesInUse"] = "11"
    with pytest.raises(ValueError, match="exceeds"):
        fig._memory(data)


def test_explicit_unsupported_counters():
    meta = dict(device_duty_cycle_percent="38.3%", hardware_utilization_unavailable="true",
                mxu_utilization_percent="0.0%")
    assert fig._overview([dict(p=meta)]) == dict(duty_cycle_pct=38.3, mxu_utilization_pct=None)
    meta.update(hardware_utilization_unavailable=False, device_duty_cycle_percent="NaN")
    assert fig._overview([dict(p=meta)]) == dict(duty_cycle_pct=None, mxu_utilization_pct=0)
    assert fig._roofline(None) is None
    data = roof()
    r = fig._roofline([data])
    assert (r["program_compute_pct"], r["program_hbm_bw_pct"]) == (40, 25)
    assert r["hbm_flop_per_byte"] == pytest.approx(40e9/(3*fig.GIB))
    data["rows"].append(data["rows"][0])
    assert fig._roofline(data) is None
    data["rows"] = data["rows"][1:2]
    assert fig._roofline(data) is None


def test_marker_integrity():
    assert fig._timing(events(0, 1), 0)[1] == [1.0]
    with pytest.raises(ValueError, match="rank"):
        fig._timing(events(1), 0)
    with pytest.raises(ValueError, match="truncation"):
        fig._timing(dict(events(0), event_limit_reached=True), 0)
    trace = events(0)
    trace["traceEvents"][1]["ts"] = 500
    with pytest.raises(ValueError, match="overlapping"):
        fig._timing(trace, 0)
    trace = events(0)
    trace["traceEvents"].pop(0)
    with pytest.raises(ValueError, match="TPU activity"):
        fig._timing(trace, 0)


def test_public_cli(temp, monkeypatch):
    root = archive(temp)
    out = temp / "out"
    monkeypatch.setattr(fig, "_decode", lambda *args: (memory(), None, roof()))
    fig.main([str(root), "--output", str(out), "--arm", "D", "--seed", "42"])
    report = json.loads((out / "summary.json").read_bytes())
    assert report["active_steps"] == 2 and len(report["ranks"]) == 4
    assert len({r["trace_sha256"] for r in report["ranks"]}) == 4
    assert report["ranks"][0]["marker_median_ms"] == 2
    assert report["figures"] == ["hbm.png", "latency.png", "roofline.png"]
    assert {p.name for p in out.iterdir()} == {*report["figures"], "summary.json"}
    for p in out.iterdir():
        for token in (b"private", b"secret-op", b"sensitive", str(temp.resolve()).encode()):
            assert token not in p.read_bytes()
        if p.suffix == ".png":
            with Image.open(p) as image:
                assert image.size == (1800, 1050)
                image.verify()
    with pytest.raises(ValueError, match="fresh"):
        fig.render(root, out, arm="D", seed=42)


def test_no_invented_latency_or_roofline(temp, monkeypatch):
    root = archive(temp, trace=False)
    monkeypatch.setattr(fig, "_decode", lambda *args: (memory(), None, None))
    r = fig.render(root, temp / "out", arm="S", seed=43)
    assert r["figures"] == ["hbm.png"]
    assert r["active_steps"] is None and r["timing_scope"] is None
    assert all(row[k] is None for row in r["ranks"] for k in
               ("trace_bytes", "trace_sha256", "duty_cycle_pct", "marker_median_ms", "roofline"))


@pytest.mark.parametrize("fault", ["rank", "duplicate", "plane", "steps", "title", "partial"])
def test_fail_closed(temp, fault, monkeypatch):
    root = archive(temp)
    monkeypatch.setattr(fig, "_decode", lambda *args: (memory(), None, None))
    folder = root / "rank-2" / "plugins" / "profile"
    if fault == "rank":
        (root / "rank-4").mkdir()
    elif fault == "duplicate":
        (folder / "host-private.xplane.pb").write_bytes(bytes([0]))
    elif fault == "plane":
        (folder / "extra.xplane.pb").write_bytes(b"x")
    elif fault == "steps":
        (folder / "private.pt.trace.json").write_text(json.dumps(events(2, 1)))
    elif fault == "partial":
        (folder / "private.pt.trace.json").unlink()
    out = temp / "out"
    with pytest.raises(ValueError):
        fig.render(root, out, arm="private" if fault == "title" else "C", seed=42)
    assert not out.exists()

def test_chart_extents_and_public_text():
    from itertools import combinations
    from unittest.mock import patch

    r, series = fig._memory(memory())
    data = dict(arm="stage1", seed=43, active_steps=1, ranks=[
        dict(r, peak_hbm_gib=17.43, capacity_gib=31.24, roofline=fig._roofline(roof()),
             duty_cycle_pct=99.99) for _ in range(4)])
    for plot in (fig._allocator(data, [series]*4), fig._latency(data, [[555.127]]*4), fig._roof(data)):
        renderer = plot.canvas.get_renderer()
        with patch.object(renderer, "draw_text", wraps=renderer.draw_text) as draw:
            plot.canvas.draw()
        boxes = []
        for call in draw.call_args_list:
            t = call.kwargs.get("mtext")
            if t is None:
                continue
            if not t.get_visible() or not t.get_text().strip():
                continue
            assert "secret-op" not in t.get_text()
            b = t.get_window_extent(plot.canvas.get_renderer())
            if b.width and b.height:
                assert b.x0 >= 0 and b.x1 <= plot.bbox.width and b.y0 >= 0 and b.y1 <= plot.bbox.height
                boxes.append((t.get_text(), b))
        assert len(boxes) > 10
        for (s, a), (t, b) in combinations(boxes, 2):
            assert not a.overlaps(b), (s, t)
        plot.clear()

