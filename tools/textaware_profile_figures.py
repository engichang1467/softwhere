"""Offline TextAware XProf report. Only aggregate values leave the private capture.

Use the original rank directories. XProf resolves embedded host references by
the original XPlane basename. A sibling Kineto trace supplies synchronized
step durations. Bare XPlanes support allocator and program metrics only.
When present, capture.json must match the requested replay and source files.
For the four-rank 3+5 replays, --plot-data also writes chart.json. Pass that
decoded object to render_public(data, output) to reproduce only the PNGs,
without the original traces, conversion tools, or private summary.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median
from tempfile import TemporaryDirectory

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import LogLocator, FormatStrFormatter
import numpy as np


GIB = 2**30
_PLOT_ARMS = ("LA", "LC", "LX", "C")
_MAX_POINTS = 256
_PROGRAM_KEYS = ("peak_gflops", "measured_gflops", "peak_hbm_gib_s", "hbm_gib_s")
ARMS = ("S", "A", "B", "C", "D", "stage1", "LA", "LC", "LX")
COLORS = ("#006d77", "#334fa0", "#a34418", "#86438d")
INK, MUTED = "#142b44", "#50667c"


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _integer(v):
    _check(type(v) is int or (isinstance(v, str) and v.isdecimal()), "Invalid allocator integer")
    _check(int(v) >= 0, "Negative allocator counter")
    return int(v)


def _memory(payload):
    """Use integer picoseconds until differencing. Equal times retain source order."""
    alloc = payload["memoryProfilePerAllocator"]["0"]
    summary = alloc["profileSummary"]
    capacity = _integer(summary.get("memoryCapacity"))
    stats = summary["peakStats"]
    peak = _integer(stats.get("peakBytesInUse"))
    _check(0 < peak <= capacity, "Invalid capture peak or capacity")
    if "heapAllocatedBytes" in stats or "stackReservedBytes" in stats:
        total = _integer(stats.get("heapAllocatedBytes")) + _integer(stats.get("stackReservedBytes"))
        _check(total == peak, "Inconsistent capture peak breakdown")

    # XProf can report a separate lifetime counter below the observed window.
    # Retain that value verbatim without interpreting it as a lifetime maximum.
    lifetime = summary.get("peakBytesUsageLifetime")
    reason = "not_reported"
    if lifetime is not None:
        lifetime = _integer(lifetime)
        _check(lifetime <= capacity, "Lifetime counter exceeds capacity")
        reason = "counter_below_capture_peak" if lifetime < peak else None
    points = []
    for snap in alloc["memoryProfileSnapshots"]:
        stats = snap["aggregationStats"]
        used = _integer(stats.get("heapAllocatedBytes")) + _integer(stats.get("stackReservedBytes"))
        if "peakBytesInUse" in stats:
            _check(_integer(stats["peakBytesInUse"]) <= capacity, "Snapshot counter exceeds capacity")
        _check(used <= peak, "Sample exceeds capture peak")
        points.append((_integer(snap.get("timeOffsetPs")), used))
    _check(points, "Missing HBM timeline")
    points.sort(key=lambda p: p[0])
    times = [(t - points[0][0]) / 1e9 for t, _ in points]
    totals = [v / GIB for _, v in points]
    return dict(capacity_gib=capacity / GIB, peak_hbm_gib=peak / GIB,
                lifetime_counter_bytes=lifetime, lifetime_peak_unavailable_reason=reason,
                lifetime_peak_gib=lifetime / GIB if reason is None else None,
                sampled_peak_gib=max(totals), samples=len(totals), span_ms=times[-1]), (times, totals)


def _percent(value):
    try:
        v = float(str(value).strip().removesuffix("%"))
    except ValueError:
        return None
    return v if 0 <= v <= 100 else None


def _overview(payload):
    first = payload[0] if isinstance(payload, list) and payload else {}
    meta = (first.get("p") or {}) if isinstance(first, dict) else {}
    # XProf may fill unsupported hardware counters with literal zeros.
    available = str(meta.get("hardware_utilization_unavailable", "")).lower() == "false"
    return dict(duty_cycle_pct=_percent(meta.get("device_duty_cycle_percent")),
                mxu_utilization_pct=_percent(meta.get("mxu_utilization_percent")) if available else None)


def _roofline(payload):
    """Read only the inclusive Program total. Never export op names or substitute a second row."""
    if not payload:
        return None
    from lookwhere.wandb_xprof import _parse_gviz_rows, parse_xprof_payloads

    table = payload[0] if isinstance(payload, list) else payload
    if not isinstance(table, dict) or not table.get("cols") or not table.get("rows"):
        return None
    rows = _parse_gviz_rows(table)
    selected = [i for i, r in enumerate(rows) if r.get("operation") == "Program"
                and r.get("step") == "Total" and r.get("include_infeed_outfeed") is True]
    if len(selected) != 1:
        return None
    i, = selected
    # The generic parser defaults missing fields to zero, so validate first.
    raw = rows[i]
    try:
        checks = [float(raw[k]) for k in ("measured_flop_rate", "hbm_bw", "total_time")]
        checks += [float(table["p"][k]) for k in ("peak_flop_rate", "peak_hbm_bw")]
        if not all(math.isfinite(x) and x > 0 for x in checks):
            return None
    except (KeyError, ValueError, TypeError):
        return None
    filtered = dict(table, rows=[table["rows"][i]])
    s = parse_xprof_payloads(roofline=filtered)["summary"]
    peak, rate = s["xprof/peak_gflops"], s["xprof/measured_gflops"]
    limit, bw = s["xprof/peak_hbm_bw_gibs"], s["xprof/hbm_bw_gibs"]
    return _program(peak, rate, limit, bw)


def _program(peak, rate, limit, bw):
    return dict(peak_gflops=peak, measured_gflops=rate, peak_hbm_gib_s=limit, hbm_gib_s=bw,
                hbm_flop_per_byte=rate * 1e9 / (bw * GIB),
                program_compute_pct=100 * rate / peak, program_hbm_bw_pct=100 * bw / limit)


def _decode(blob, basename, scratch):
    from xprof.convert import raw_to_tool_data as rtd

    # Native conversion can create an all-hosts op-stats cache. Isolate each rank.
    def convert(tool):
        raw, _ = rtd.xspace_to_tools_data_from_byte_string(
            [blob], [str(scratch.resolve() / basename)], tool, {"use_saved_result": False})
        return json.loads(raw) if raw else None

    memory = convert("memory_profile")
    _check(memory, "Missing XProf memory profile")
    optional = []
    for tool in ("overview_page", "roofline_model"):
        try:
            optional.append(convert(tool))
        except (RuntimeError, ValueError, TypeError):
            optional.append(None)
    return memory, *optional


def _timing(trace, rank):
    """Count explicit XProfCapture.step_context scopes only. Kineto times are microseconds."""
    events = trace["traceEvents"]
    _check(not any(v for k, v in trace.items() if re.search(r"truncat|event.?limit", k, re.I)),
           "Trace reports truncation")
    devices = {e["pid"] for e in events if e.get("name") == "process_name"
               and e.get("args", {}).get("name", "").startswith("/device:TPU:")}
    markers = []
    for e in events:
        name = e.get("name", "")
        if e.get("cat") != "user_annotation" or name.startswith("ProfilerStep#"):
            continue
        match = re.fullmatch(r"(.+)#([0-9]+)", name)
        if not match:
            continue
        label, step = match.groups()
        suffix = re.search(r"_r([0-9]+)$", label)
        _check(not suffix or int(suffix[1]) == rank, "Wrong marker rank")
        t, d = float(e["ts"]), float(e["dur"])
        _check(e.get("ph") == "X" and math.isfinite(t + d) and d > 0, "Invalid marker")
        markers.append((t, t + d, int(step), re.sub(r"_r[0-9]+$", "", label), d))
    markers.sort()
    _check(markers and len({m[3] for m in markers}) == 1 and all(
        a[1] <= b[0] and a[2] + 1 == b[2] for a, b in zip(markers, markers[1:])),
        "Missing, mixed, overlapping or nonconsecutive step markers")
    device = [(e["ts"], e["ts"] + e["dur"]) for e in events
              if e.get("pid") in devices and e.get("ph") == "X" and e.get("dur", 0) > 0]
    _check(all(any(x < b and y > a for x, y in device) for a, b, *_ in markers),
           "Missing TPU activity during annotated step")
    return (markers[0][3], markers[0][2], len(markers)), [m[4] / 1000 for m in markers]


def _read(folder, pattern, optional=False):
    paths = list(folder.rglob(pattern))
    if not paths and optional:
        return None, None
    _check(len(paths) == 1 and paths[0].is_file() and not paths[0].is_symlink()
           and paths[0].resolve().is_relative_to(folder.resolve()), "Missing, duplicate or unsafe capture")
    blob = paths[0].read_bytes()
    _check(blob, "Empty capture")
    return paths[0].name, blob


def _rank(root, rank, scratch):
    folder = root / f"rank-{rank}"
    _check(folder.is_dir() and not folder.is_symlink(), "Invalid rank directory")
    name, plane = _read(folder, "*.xplane.pb")
    memory, overview, roofline = _decode(plane, name, scratch)
    stats, series = _memory(memory)
    record = dict(rank=rank, xplane_sha256=hashlib.sha256(plane).hexdigest(), xplane_bytes=len(plane),
                  **stats, **_overview(overview), roofline=_roofline(roofline))
    _, trace = _read(folder, "*.trace.json", optional=True)
    signature, durations = None, []
    if trace is not None:
        signature, durations = _timing(json.loads(trace), rank)
    record.update(trace_sha256=hashlib.sha256(trace).hexdigest() if trace else None,
                  trace_bytes=len(trace) if trace else None, active_steps=len(durations) or None,
                  marker_median_ms=median(durations) if durations else None,
                  marker_max_ms=max(durations, default=None))
    return record, series, signature, durations


def _check_capture(root, arm, seed, signature, ranks):
    """Match PR59's private replay receipt without propagating any of its extra fields."""
    arm = "S" if arm == "stage1" else arm
    label = f"textaware_{arm}"
    if signature and signature[0].startswith("textaware_"):
        _check(signature[0] == label, "Replay marker disagrees with requested arm")
    path = root / "capture.json"
    if not path.exists() and not path.is_symlink():
        return  # Standalone XProfCapture and earlier capacity probes have no receipt.
    _check(path.is_file() and not path.is_symlink(), "Unsafe capture receipt")
    receipt = json.loads(path.read_bytes())
    _check((receipt.get("arm"), receipt.get("seed")) == (arm, seed), "Wrong capture arm or seed")
    _check(signature == (label, receipt.get("warmup"), receipt.get("active")), "Wrong replay window")
    fields = ("rank", "xplane_sha256", "trace_sha256")
    _check(receipt.get("ranks") == [{k: r[k] for k in fields} for r in ranks], "Changed replay capture")


def _page(summary, title, subtitle, note):
    fig = Figure(figsize=(12, 7), facecolor="white")
    FigureCanvasAgg(fig)
    fig.text(.06, .94, f"TEXTAWARE    /    {summary['arm']}    /    SEED {summary['seed']}    /    XPROF",
             fontsize=10, color=COLORS[0], weight="bold")
    fig.text(.06, .865, title, fontsize=21, color=INK, weight="bold")
    fig.text(.06, .818, subtitle, fontsize=11, color=MUTED)
    fig.text(.06, .045, note, fontsize=10, color=MUTED, linespacing=1.5)
    return fig


def _axes(fig, rect):
    ax = fig.add_axes(rect)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6, colors=MUTED, labelsize=9)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e1e9f1")
    return ax


def _allocator(summary, timeline):
    ranks = summary["ranks"]
    below = [str(i) for i, r in enumerate(ranks)
             if r["lifetime_peak_unavailable_reason"] == "counter_below_capture_peak"]
    note = "Allocator 0. Each timeline starts at its first device sample and may span only part of a step."
    if summary.get("thinned"):
        note = ("Allocator 0. Offsets start at each rank’s first sample. Longer timelines were thinned to "
                "256 points using endpoints and bin extrema.")
    if below:
        where = "all ranks" if len(below) == len(ranks) else ("rank " if len(below) == 1 else "ranks ") + ", ".join(below)
        note += f"\nLifetime peak unavailable for {where} because the reported lifetime counter falls below the capture peak."
    else:
        note += "\nThe dashed line uses the window peak even when sampling misses the exact maximum."
    fig = _page(summary, "Allocator HBM across the capture",
                "Heap allocated plus stack reserved, in GiB. Dashed lines mark capture peaks on a shared zero-based scale.",
                note)
    xmax = max(r["span_ms"] for r in ranks)
    ymax = max(r["peak_hbm_gib"] for r in ranks)
    for i, (r, (times, used)) in enumerate(zip(ranks, timeline, strict=True)):
        ax = _axes(fig, [.09 + (i % 2)*.47, .53 - (i // 2)*.32, .388, .185])
        ax.set_title(f"Rank {i}    ·    {r['peak_hbm_gib']:.3f} GiB peak    /    {r['capacity_gib']:.2f} GiB capacity",
                     loc="left", fontsize=11, color=INK, pad=10)
        ax.set_ylim(0, ymax*1.10)
        ax.axhline(r["peak_hbm_gib"], color=INK, ls="--", lw=1, zorder=3)
        ax.fill_between(times, used, step="post", alpha=.13, color=COLORS[i])
        ax.step(times, used, where="post", color=COLORS[i], lw=1.4, marker=".", ms=3)
        if xmax:
            ax.set_xlim(0, xmax*1.02)
        else:
            ax.set_xticks([0])
        if i > 1:
            ax.set_xlabel("Device sample offset (ms)", fontsize=10, color=MUTED)
    return fig


def _latency(summary, durations):
    n = summary["active_steps"]
    marker = "marker" if n == 1 else "markers"
    fig = _page(summary, "Profiled step duration",
                f"{n} synchronized {marker} per rank. Bars show the median. Dots show individual durations.",
                "Markers include synchronization and profiler overhead. A marker may cover only a microbatch.\n"
                "These windows cannot establish unprofiled throughput, update latency or serving performance.")
    ax = _axes(fig, [.1, .20, .83, .52])
    peak = max(map(max, durations))
    for rank, values in enumerate(durations):
        mid = median(values)
        ax.bar(rank, mid, width=.55, color=COLORS[rank], alpha=.85)
        ax.scatter(rank + np.linspace(-.18, .18, len(values)+2)[1:-1], values, s=38,
                   color=INK, edgecolor="white", zorder=3)
        ax.text(rank, max(values)+.05*peak, f"{mid:,.2f} ms", ha="center", color=INK, weight="bold")
    ax.set_ylim(0, 1.2*peak)
    ax.set_ylabel("Elapsed time (ms)", color=MUTED)
    ax.set_xticks(range(4), [f"Rank {i}" for i in range(4)])
    return fig


def _roof(summary):
    fig = _page(summary, "Program throughput and the HBM limit",
                "Inclusive Program totals across the capture. The envelope uses XProf peak compute and HBM bandwidth.",
                "Compute and bandwidth use XProf peaks. Duty comes from the overview.\n"
                "Points can overlap. A dash indicates an unavailable counter. The envelope alone cannot identify a bottleneck.")
    ax = _axes(fig, [.10, .23, .425, .49])
    ax.set(xscale="log", yscale="log", xlabel="Program FLOP per byte transferred to or from HBM",
           ylabel="Program TFLOP/s")
    ax.minorticks_off()
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
        axis.set_major_formatter(FormatStrFormatter("%g"))
    rows = summary["ranks"]
    rr = [r["roofline"] for r in rows if r["roofline"]]
    x = [v["hbm_flop_per_byte"] for v in rr]
    x += [v["peak_gflops"]*1e9/(v["peak_hbm_gib_s"]*GIB) for v in rr]
    extent = np.geomspace(min(x)/5, max(x)*5, 256)
    for i, label in enumerate(("Rank", "Duty", "Compute", "HBM BW")):
        fig.text(.62+.096*i, .66, label, color=MUTED, fontsize=10, ha="center")

    for i, row in enumerate(rows):
        v = row["roofline"]
        if v:
            ax.plot(extent, np.minimum(v["peak_gflops"], extent*v["peak_hbm_gib_s"]*GIB/1e9)/1000,
                    color=INK, lw=1.3)
            ax.scatter(v["hbm_flop_per_byte"], v["measured_gflops"]/1000, s=90,
                       color=COLORS[i], edgecolor="white", zorder=4)
        y = .58 - i*.085
        fig.text(.62, y, str(i), color=COLORS[i], weight="bold", ha="center")
        for j, val in enumerate((row["duty_cycle_pct"], (v or {}).get("program_compute_pct"),
                                 (v or {}).get("program_hbm_bw_pct")), 1):
            fig.text(.62+.096*j, y, "—" if val is None else f"{val:.2f}%", ha="center", color=INK)
    return fig


def _points(times, used):
    """Keep both endpoints and the earliest minimum and latest maximum per index bin."""
    n = len(times)
    _check(n == len(used) and n > 0, "Invalid sample lengths")
    if n <= _MAX_POINTS:
        return [[t, v] for t, v in zip(times, used)]
    bins = (_MAX_POINTS - 2) // 2
    keep = [0]
    for i in range(bins):
        start = 1 + (n-2)*i//bins
        stop = 1 + (n-2)*(i+1)//bins
        # Every interior bin contains at least two samples, even for n=257.
        low = min(range(start, stop), key=used.__getitem__)
        high = max(range(stop-1, start-1, -1), key=used.__getitem__)
        keep.extend(sorted((low, high)))
    keep.append(n-1)
    return [[times[i], used[i]] for i in keep]


def _chart(summary, series, durations):
    """Explicitly project the drawing inputs. Never copy arbitrary receipt fields."""
    rows = []
    show_roof = any(row["roofline"] for row in summary["ranks"])
    for row, (times, used), markers in zip(summary["ranks"], series, durations, strict=True):
        roof = row["roofline"]
        points = _points(times, used)
        _check(max(p[1] for p in points) == row["sampled_peak_gib"] and points[-1][0] == row["span_ms"],
               "Changed HBM samples")
        rows.append(dict(rank=row["rank"], capacity_gib=row["capacity_gib"], peak_hbm_gib=row["peak_hbm_gib"],
                         lifetime_below_peak=row["lifetime_peak_unavailable_reason"] == "counter_below_capture_peak",
                         samples=row["samples"], points=points, marker_ms=markers,
                         duty_cycle_pct=row["duty_cycle_pct"] if show_roof else None,
                         roofline=None if roof is None else {key: roof[key] for key in _PROGRAM_KEYS}))
    return dict(arm=summary["arm"], seed=summary["seed"], warmup=3,
                active_steps=summary["active_steps"], ranks=rows)


def _fields(value, keys):
    _check(type(value) is dict and value.keys() == set(keys), "Unexpected chart fields")


def _number(x, low, high):
    return type(x) in (int, float) and low <= x <= high


def _public_inputs(data):
    """Validate the closed chart schema before creating any output or labels."""
    _fields(data, ("arm", "seed", "warmup", "active_steps", "ranks"))
    _check(type(data["arm"]) is str and data["arm"] in _PLOT_ARMS and
           type(data["seed"]) is int and data["seed"] in (42, 43), "Invalid chart title")
    _check(type(data["warmup"]) is type(data["active_steps"]) is int and
           (data["warmup"], data["active_steps"]) == (3, 5), "Expected three warmups and five markers")
    _check(type(data["ranks"]) is list and len(data["ranks"]) == 4, "Expected four chart ranks")
    ranks, series, durations = [], [], []
    thinned = False
    for i, row in enumerate(data["ranks"]):
        _fields(row, ("rank", "capacity_gib", "peak_hbm_gib", "lifetime_below_peak", "samples",
                      "points", "marker_ms", "duty_cycle_pct", "roofline"))
        _check(type(row["rank"]) is int and row["rank"] == i, "Invalid rank order")
        cap, peak = row["capacity_gib"], row["peak_hbm_gib"]
        _check(_number(cap, 1/GIB, 2**33) and _number(peak, 1/GIB, cap), "Invalid HBM limits")
        _check(type(row["lifetime_below_peak"]) is bool, "Invalid lifetime status")
        points, n = row["points"], row["samples"]
        _check(type(n) is int and 0 < n < 2**63 and type(points) is list and len(points) == min(n, _MAX_POINTS),
               "Incorrect HBM sample count")
        thinned |= n > _MAX_POINTS
        times, used = [], []
        for point in points:
            _check(type(point) is list and len(point) == 2 and _number(point[1], 0, peak)
                   and _number(point[0], times[-1] if times else 0, 86_400_000), "Invalid device sample")
            times.append(point[0])
            used.append(point[1])
        _check(times[0] == 0, "HBM offsets must start at zero")
        markers = row["marker_ms"]
        _check(type(markers) is list and len(markers) == 5
               and all(_number(d, 1e-9, 86_400_000) for d in markers), "Invalid marker durations")
        duty, roof = row["duty_cycle_pct"], row["roofline"]
        _check(duty is None or _number(duty, 0, 100), "Invalid duty cycle")
        if roof is not None:
            _fields(roof, _PROGRAM_KEYS)
            p, r, h, b = (roof[k] for k in _PROGRAM_KEYS)
            _check(_number(p, 1e-12, 1e12) and _number(h, 1e-12, 1e12)
                   and _number(r, 1e-12, p) and _number(b, 1e-12, h), "Invalid roofline rates")
            roof = _program(p, r, h, b)
        reason = "counter_below_capture_peak" if row["lifetime_below_peak"] else None
        ranks.append(dict(peak_hbm_gib=peak, capacity_gib=cap, span_ms=times[-1],
                          lifetime_peak_unavailable_reason=reason, duty_cycle_pct=duty, roofline=roof))
        series.append((times, used))
        durations.append(markers)
    _check(any(r["roofline"] for r in ranks) or all(r["duty_cycle_pct"] is None for r in ranks),
           "Unused duty counter")
    return dict(arm=data["arm"], seed=data["seed"], active_steps=5, ranks=ranks, thinned=thinned), series, durations


def _draw(folder, summary, series, durations):
    figures = []

    def save(fig, name):
        fig.savefig(folder / name, dpi=150)
        figures.append(name)
        fig.clear()

    save(_allocator(summary, series), "hbm.png")
    if summary["active_steps"]:
        save(_latency(summary, durations), "latency.png")
    if any(r["roofline"] for r in summary["ranks"]):
        save(_roof(summary), "roofline.png")
    return figures


def _draw_chart(data, folder):
    inputs = _public_inputs(data)
    # Isolate replay from process-wide styles and local matplotlibrc settings.
    with mpl.rc_context({k: v for k, v in mpl.rcParamsDefault.items() if k != "backend"}):
        return _draw(folder, *inputs)


def render_public(data, output):
    """Draw PNGs from decoded chart.json in a fresh directory. Return filenames."""
    _check(str(output).strip() and output is not None, "Expected an output directory")
    output = Path(output)
    _check(not output.exists() and not output.is_symlink(), "Use a fresh output directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        public = Path(tmp) / "plots"
        public.mkdir()
        figures = _draw_chart(data, public)
        public.rename(output)
    return figures


def render(root: Path, output: Path, *, arm: str, seed: int, plot_data: bool = False) -> dict:
    """Generate a fresh public directory after validating all four private captures."""
    _check(str(root).strip() and str(output).strip(), "Expected nonempty paths")
    root, output = Path(root), Path(output)
    _check(arm in ARMS and type(seed) is int and seed in (42, 43), "Invalid public title")
    _check(not output.exists() and not output.is_symlink(), "Use a fresh output directory")
    _check(not output.resolve().is_relative_to(root.resolve()), "Keep output outside private profiles")
    _check({p.name for p in root.glob("rank-*")} == {f"rank-{i}" for i in range(4)}, "Wrong rank set")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        rows = []
        for i in range(4):
            with TemporaryDirectory(dir=tmp) as scratch:
                rows.append(_rank(root, i, Path(scratch)))
        ranks, series, signatures, times = zip(*rows, strict=True)
        _check(len(set(signatures)) == 1, "Different step coverage across ranks")
        _check_capture(root, arm, seed, signatures[0], ranks)
        active = ranks[0]["active_steps"]
        for field in (("xplane_sha256", "trace_sha256") if active else ("xplane_sha256",)):
            _check(len({r[field] for r in ranks}) == 4, "Duplicate capture")

        public = Path(tmp) / "public"
        public.mkdir()
        result = dict(arm=arm, seed=seed, ranks=list(ranks), active_steps=active,
                      max_peak_hbm_gib=max(r["peak_hbm_gib"] for r in ranks),
                      figures=[], timing_scope="Synchronized profiled markers" if active else None)

        if plot_data:
            _check(signatures[0] and signatures[0][1:] == (3, 5), "Expected marker indices 3 through 7")
            chart = _chart(result, series, times)
            result["figures"] = _draw_chart(chart, public)
            (public / "chart.json").write_text(json.dumps(chart, allow_nan=False, sort_keys=True) + "\n")
        else:
            result["figures"] = _draw(public, result, series, times)
        (public / "summary.json").write_text(json.dumps(result, allow_nan=False, sort_keys=True, indent=2) + "\n")
        public.rename(output)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--seed", type=int, choices=(42, 43), required=True)
    parser.add_argument("--plot-data", action="store_true",
                        help="Also export bounded chart.json for LA/LC/LX/C with 3 warmups and 5 active steps")
    args = parser.parse_args(argv)
    result = render(**vars(args))
    print("Verified four ranks, capture peak %.3f GiB" % result["max_peak_hbm_gib"])


if __name__ == "__main__":
    main()
