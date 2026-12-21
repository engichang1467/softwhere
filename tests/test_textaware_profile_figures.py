"""Only fabricated captures. No device, network, training, or archived inputs."""
import hashlib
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


def _check_text(plot):
    from itertools import combinations
    from unittest.mock import patch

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


def test_chart_extents_and_public_text():
    r, series = fig._memory(memory())
    data = dict(arm="stage1", seed=43, active_steps=1, ranks=[
        dict(r, peak_hbm_gib=17.43, capacity_gib=31.24, roofline=fig._roofline(roof()),
             duty_cycle_pct=99.99) for _ in range(4)])
    for plot in (fig._allocator(data, [series]*4), fig._latency(data, [[555.127]]*4), fig._roof(data)):
        _check_text(plot)


# S42 aggregate counters from the pilot. All sample times and component splits
# below are synthetic. Exercise both exact and undersampled maxima on every rank.
PEAKS = (277934592, 271350784, 274400768, 270940672)
LIFETIME = 229472768
CAPACITY = 33546043392


def small_window(rank, gap):
    peak = PEAKS[rank]
    stack = 32 * 2**20

    def stats(used, counter):
        return dict(heapAllocatedBytes=str(used - stack), stackReservedBytes=str(stack),
                    peakBytesInUse=str(counter))

    summary = dict(memoryCapacity=str(CAPACITY), peakBytesUsageLifetime=str(LIFETIME),
                   peakStats=stats(peak, peak))
    points = [dict(timeOffsetPs=str(t), aggregationStats=stats(used, LIFETIME))
              for t, used in [(10**9, peak-gap), (0, peak//2)]]
    return {"memoryProfilePerAllocator": {"0": dict(profileSummary=summary, memoryProfileSnapshots=points)}}


@pytest.mark.parametrize("gap", [0, 512])
def test_small_lifetime_does_not_replace_window_peak(temp, monkeypatch, gap):
    root = archive(temp)
    out = temp / "out"
    monkeypatch.setattr(fig, "_decode", lambda blob, *_: (small_window(blob[0], gap), None, None))
    report = fig.render(root, out, arm="S", seed=42)
    assert report == json.loads((out / "summary.json").read_bytes())
    assert report["max_peak_hbm_gib"] == max(PEAKS)/fig.GIB
    for peak, row in zip(PEAKS, report["ranks"], strict=True):
        assert row["lifetime_peak_gib"] is None
        assert row["lifetime_counter_bytes"] == LIFETIME
        assert row["lifetime_peak_unavailable_reason"] == "counter_below_capture_peak"
        assert row["capacity_gib"] == CAPACITY/fig.GIB
        assert row["peak_hbm_gib"] == peak/fig.GIB
        assert row["sampled_peak_gib"] == (peak-gap)/fig.GIB
    plot = fig._allocator(report, [fig._memory(small_window(i, gap))[1] for i in range(4)])
    assert any("Lifetime peak unavailable for all ranks" in t.get_text() for t in plot.texts)
    for peak, ax in zip(PEAKS, plot.axes, strict=True):
        assert ax.get_ylim() == (0, 1.1 * max(PEAKS)/fig.GIB)
        assert list(ax.lines[0].get_ydata()) == [peak/fig.GIB]*2
    _check_text(plot)


@pytest.mark.parametrize("value", [0, "11", 12, "19", 24, None])
def test_lifetime_counter_status_and_absence(value):
    payload = memory()
    summary = payload["memoryProfilePerAllocator"]["0"]["profileSummary"]
    if value is None:
        del summary["peakBytesUsageLifetime"]
    else:
        summary["peakBytesUsageLifetime"] = value
    r, _ = fig._memory(payload)
    if value is None:
        assert r["lifetime_counter_bytes"] is r["lifetime_peak_gib"] is None
        assert r["lifetime_peak_unavailable_reason"] == "not_reported"
    else:
        assert type(r["lifetime_counter_bytes"]) is int and r["lifetime_counter_bytes"] == int(value)
        if int(value) >= 12:
            assert r["lifetime_peak_gib"] == int(value)/fig.GIB
            assert r["lifetime_peak_unavailable_reason"] is None
        else:
            assert r["lifetime_peak_gib"] is None
            assert r["lifetime_peak_unavailable_reason"] == "counter_below_capture_peak"


@pytest.mark.parametrize("scope,field,bad", [
    ("summary", "memoryCapacity", 0),
    ("summary", "memoryCapacity", PEAKS[0]-1),
    ("summary", "memoryCapacity", str(CAPACITY)+".0"),
    ("summary", "peakBytesUsageLifetime", True),
    ("summary", "peakBytesUsageLifetime", -1),
    ("summary", "peakBytesUsageLifetime", "x"),
    ("summary", "peakBytesUsageLifetime", float(LIFETIME)),
    ("summary", "peakBytesUsageLifetime", CAPACITY+1),
    ("peak", "peakBytesInUse", CAPACITY+1),
    ("peak", "peakBytesInUse", 0),
    ("peak", "peakBytesInUse", PEAKS[0]+1),
    ("peak", "heapAllocatedBytes", -1),
    ("sample", "stackReservedBytes", "bad"),
    ("sample", "heapAllocatedBytes", PEAKS[0]-32*2**20+1),
    ("sample", "peakBytesInUse", CAPACITY+1),
    ("snapshot", "timeOffsetPs", -1),
])
def test_smaller_lifetime_never_relaxes_allocator_checks(scope, field, bad):
    payload = small_window(0, 512)
    alloc = payload["memoryProfilePerAllocator"]["0"]
    summary, snapshot = alloc["profileSummary"], alloc["memoryProfileSnapshots"][0]
    sections = dict(summary=summary, peak=summary["peakStats"], snapshot=snapshot,
                    sample=snapshot["aggregationStats"])
    sections[scope][field] = bad
    with pytest.raises(ValueError):
        fig._memory(payload)


@pytest.mark.parametrize("fault", [None, "arm", "seed", "active", "warmup", "rank", "trace", "plane", "label"])
def test_receipt_and_title_agree(temp, monkeypatch, fault):
    root = archive(temp)
    records = []
    for i in range(4):
        folder = root / f"rank-{i}" / "plugins" / "profile"
        t = folder / "private.pt.trace.json"
        label = "textaware_D" if fault == "label" else "textaware_S"
        t.write_text(t.read_text().replace("private_r", label+"_r"))
        records.append(dict(rank=i, trace_sha256=hashlib.sha256(t.read_bytes()).hexdigest(),
                            xplane_sha256=hashlib.sha256(bytes([i])).hexdigest()))
    receipt = dict(arm="S", seed=42, warmup=4, active=2, ranks=records, internal="private")
    if fault == "rank":
        records.reverse()
    elif fault in {"trace", "plane"}:
        records[0]["trace_sha256" if fault == "trace" else "xplane_sha256"] = "0"*64
    elif fault == "arm":
        receipt["arm"] = "D"
    elif fault in {"seed", "active", "warmup"}:
        receipt[fault] += 1
    if fault != "label":
        (root / "capture.json").write_text(json.dumps(receipt))
    monkeypatch.setattr(fig, "_decode", lambda blob, *_: (small_window(blob[0], 512), None, None))
    out = temp / "result"
    if fault:
        with pytest.raises(ValueError, match="replay|capture|marker"):
            fig.render(root, out, arm="S", seed=42)
        assert not out.exists()
    else:
        report = fig.render(root, out, arm="S", seed=42)
        assert report["active_steps"] == 2
        assert "private" not in (out / "summary.json").read_text()

