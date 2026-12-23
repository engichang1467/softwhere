"""Synthetic captures only. Public rendering must need neither XProf nor torch."""

import builtins
import json

import matplotlib as mpl
from PIL import Image
import pytest

from tools import textaware_profile_figures as fig


def _source(root, arm, start=3, count=5):
    for i in range(4):
        folder = root / f"rank-{i}"
        folder.mkdir(parents=True)
        (folder / "hidden-host.xplane.pb").write_bytes(bytes([i]))
        events = [dict(name="process_name", pid=3, args={"name": "/device:TPU:0"})]
        for j in range(count):
            t = 1700000000000000 + 5000*j
            events += [dict(name=f"textaware_{arm}_r{i}#{j+start}", cat="user_annotation",
                            ph="X", ts=t, dur=1000+j*200+i),
                       dict(name="hidden_kernel", pid=3, ph="X", ts=t+20, dur=50)]
        (folder / "hidden-host.trace.json").write_text(json.dumps(dict(traceEvents=events[::-1])))


def _fake_decoder(monkeypatch, size, roof):
    def decode(blob, *_):
        rank = blob[0]
        values = [fig.GIB*(2 if i % 5 else 3) for i in range(size)]
        values[size//2] = 7*fig.GIB
        snaps = [dict(timeOffsetPs=str(2**58 + i*10**8),
                      aggregationStats=dict(heapAllocatedBytes=v, stackReservedBytes=0))
                 for i, v in enumerate(values)]
        summary = dict(memoryCapacity=32*fig.GIB, peakStats=dict(peakBytesInUse=7*fig.GIB+512),
                       peakBytesUsageLifetime=(5 if rank == 0 else 9)*fig.GIB)
        allocator = dict(profileSummary=summary, memoryProfileSnapshots=snaps[::-1])
        overview = [dict(p=dict(device_duty_cycle_percent=22+rank, hostname="hidden-host"))]
        return {"memoryProfilePerAllocator": {"0": allocator}}, overview, rank

    def program(rank):
        if roof and rank != 1:
            return dict(fig._program(100000, 1000+rank, 1500, 80), name="hidden_kernel")
        return None

    monkeypatch.setattr(fig, "_decode", decode)
    monkeypatch.setattr(fig, "_roofline", program)


def _standalone(arm="C", seed=42):
    def row(i):
        return dict(rank=i, capacity_gib=31.25, peak_hbm_gib=7.5, lifetime_below_peak=False,
                    samples=3, points=[[0, 1], [0, 6], [1, 3]], marker_ms=[1, 2, 3, 4, 5],
                    duty_cycle_pct=0 if i == 0 else None,
                    roofline=dict(peak_gflops=10, measured_gflops=3, peak_hbm_gib_s=8, hbm_gib_s=1))
    return dict(arm=arm, seed=seed, warmup=3, active_steps=5, ranks=[row(i) for i in range(4)])


@pytest.mark.parametrize("n", [1, 2, 255, 256, 257, 258, 1205, 16000])
def test_preserve_extrema_and_ties(n):
    times = [i/10 for i in range(n)]
    used = [i%19 if i<n//2 else 3 for i in range(n)]
    points = fig._points(times, used)
    assert len(points) == min(n, 256)
    assert points[0] == [times[0], used[0]] and points[-1] == [times[-1], used[-1]]
    assert all(a[0] < b[0] for a, b in zip(points, points[1:]))
    if n <= 256:
        assert points == [list(p) for p in zip(times, used)]
    else:
        for i in range(127):
            values = used[1+(n-2)*i//127:1+(n-2)*(i+1)//127]
            assert sorted(p[1] for p in points[1+i*2:3+i*2]) == [min(values), max(values)]


@pytest.mark.parametrize("arm,seed,size,roof", [("LC", 42, 1137, True), ("C", 43, 4, False)])
def test_cli_private_to_public_byte_match(tmp_path, monkeypatch, arm, seed, size, roof):
    root, output, clean = tmp_path/"hidden-source", tmp_path/"gallery", tmp_path/"fresh"
    _source(root, arm)
    _fake_decoder(monkeypatch, size, roof)
    args = [str(root), "--arm", arm, "--seed", str(seed)]
    fig.main([*args, "--output", str(output), "--plot-data"])
    raw = (output/"chart.json").read_text()
    data = json.loads(raw)
    assert set(data) == {"arm", "seed", "warmup", "active_steps", "ranks"}
    assert not any(s in raw for s in ("hidden", "sha256", "bytes", "trace", "host", "operation",
                                      str(2**58), "1700000000000000", str(tmp_path)))
    assert {s for s in data.values() if isinstance(s, str)} == {arm}
    for i, row in enumerate(data["ranks"]):
        assert set(row) == {"rank", "capacity_gib", "peak_hbm_gib", "lifetime_below_peak", "samples",
                            "points", "marker_ms", "duty_cycle_pct", "roofline"}
        assert row["rank"] == i and row["lifetime_below_peak"] == (i == 0)
        assert row["points"][0][0] == 0 and row["points"][-1][0] == (size-1)/10
        assert len(row["points"]) == min(size, 256) and row["samples"] == size
        assert max(p[1] for p in row["points"]) == 7 < row["peak_hbm_gib"]
        assert row["marker_ms"] == [(1000+j*200+i)/1000 for j in range(5)]
        if roof and i != 1:
            assert set(row["roofline"]) == {"peak_gflops", "measured_gflops", "peak_hbm_gib_s", "hbm_gib_s"}
        else:
            assert row["roofline"] is None
        if not roof:
            assert row["duty_cycle_pct"] is None

    summary, series, _ = fig._public_inputs(data)
    plot = fig._allocator(summary, series)
    plot.canvas.draw()
    assert any("thinned" in t.get_text() for t in plot.texts) == (size > 256)
    assert any("Lifetime peak unavailable for rank 0" in t.get_text() for t in plot.texts)
    assert all(plot.bbox.contains(*t.get_window_extent().max) for t in plot.texts)
    plot.clear()
    names = ["hbm.png", "latency.png"] + (["roofline.png"] if roof else [])
    assert {p.name for p in output.iterdir()} == {*names, "summary.json", "chart.json"}
    legacy = tmp_path/"legacy"
    # The legacy renderer inherits process styles. Compare against its standalone defaults.
    with mpl.rc_context({k: v for k, v in mpl.rcParamsDefault.items() if k != "backend"}):
        fig.main([*args, "--output", str(legacy)])
    assert {p.name for p in legacy.iterdir()} == {*names, "summary.json"}
    assert (legacy/"summary.json").read_bytes() == (output/"summary.json").read_bytes()
    for name in names:
        assert ((legacy/name).read_bytes() == (output/name).read_bytes()) == (size <= 256 or name != "hbm.png")

    def forbidden(*args, **kwargs):
        pytest.fail("Private input accessed")

    original = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name.split(".")[0] in ("lookwhere", "xprof", "torch"):
            forbidden()
        return original(name, *args, **kwargs)

    for name in ("_read", "_decode", "_rank", "_roofline", "_timing", "_memory"):
        monkeypatch.setattr(fig, name, forbidden)
    monkeypatch.setattr(builtins, "__import__", guarded)
    with mpl.rc_context({"font.size": 14, "axes.facecolor": "red", "savefig.bbox": "tight"}):
        assert fig.render_public(data, clean) == names
    assert {p.name for p in clean.iterdir()} == set(names)
    for name in names:
        assert (clean/name).read_bytes() == (output/name).read_bytes()
        with Image.open(clean/name) as image:
            assert image.size == (1800, 1050)
            image.verify()
    with pytest.raises(ValueError, match="fresh"):
        fig.render_public(data, clean)


@pytest.mark.parametrize("arm", ["LA", "LC", "LX", "C"])
@pytest.mark.parametrize("seed", [42, 43])
def test_titles_and_program_arithmetic(arm, seed):
    data = _standalone(arm, seed)
    report, series, durations = fig._public_inputs(data)
    assert report["arm"] == arm and report["seed"] == seed and report["active_steps"] == 5
    assert report["ranks"][2]["roofline"] == fig._program(10, 3, 8, 1)
    assert series[0] == ([0, 0, 1], [1, 6, 3]) and durations[3] == [1, 2, 3, 4, 5]


@pytest.mark.parametrize("path,value", [
    (("arm",), "LC/hidden"), (("seed",), "42"), (("warmup",), 3.0), (("active_steps",), 3),
    (("extra",), "secret"), (("ranks",), []), (("ranks", 1, "rank"), 0),
    (("ranks", 0, "trace_sha256"), "hidden"), (("ranks", 0, "rank"), False),
    (("ranks", 0, "capacity_gib"), float("inf")), (("ranks", 0, "peak_hbm_gib"), 32),
    (("ranks", 0, "samples"), 4), (("ranks", 0, "lifetime_below_peak"), 1),
    (("ranks", 0, "marker_ms"), [5]*4), (("ranks", 0, "marker_ms", 0), 0),
    (("ranks", 0, "marker_ms", 0), float("nan")), (("ranks", 0, "marker_ms", 0), 1797875309),
    (("ranks", 0, "points", 0, 0), 1), (("ranks", 0, "points", 2, 0), -1),
    (("ranks", 0, "points", 2, 1), 8), (("ranks", 0, "points", 2, 1), True),
    (("ranks", 0, "points", 1), [0, 0, "raw"]), (("ranks", 0, "points", 1, 0), 1.2),
    (("ranks", 0, "points", 2, 1), float("nan")), (("ranks", 0, "points", 2, 0), float("inf")),
    (("ranks", 0, "duty_cycle_pct"), 101), (("ranks", 0, "roofline", "operation"), "private"),
    (("ranks", 0, "roofline", "hbm_gib_s"), 0), (("ranks", 0, "roofline", "measured_gflops"), 11),
    (("ranks", 0, "roofline", "peak_gflops"), "45"), (("ranks", 0, "roofline", "hbm_gib_s"), float("nan")),
])
def test_reject_malformed_chart(tmp_path, path, value):
    data = _standalone()
    target = data
    for part in path[:-1]:
        target = target[part]
    target[path[-1]] = value
    with pytest.raises(ValueError):
        fig.render_public(data, tmp_path/"invalid")
    assert not (tmp_path/"invalid").exists()


def test_missing_keys_and_oversized_series():
    data = _standalone()
    del data["ranks"][2]["marker_ms"]
    with pytest.raises(ValueError):
        fig._public_inputs(data)
    data = _standalone()
    data["ranks"][2].update(samples=257, points=[[i, 0] for i in range(257)])
    with pytest.raises(ValueError):
        fig._public_inputs(data)


@pytest.mark.parametrize("start,count", [(4, 5), (3, 1)])
def test_reject_wrong_coverage_on_opt_in_only(tmp_path, monkeypatch, start, count):
    root = tmp_path/"synthetic"
    _source(root, "LX", start, count)
    _fake_decoder(monkeypatch, 5, False)
    with pytest.raises(ValueError, match="marker indices"):
        fig.render(root, tmp_path/"bad", arm="LX", seed=43, plot_data=True)
    assert not (tmp_path/"bad").exists()
