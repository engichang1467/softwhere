"""Offline K72 XProf figures for disposable K72 captures, never latency inputs.

Use the credit-{seed} directory as root, including for optional smoke jobs
with arm=role="smoke". Each root holds profiles.json from
dense_ownership_run.profile_receipt and
xprof/rank-{0..3}/ with one XPlane and one Chrome trace each. Use step_context
with the label "{arm}_r{rank}" on steps 3..7. Optional monitor.jsonl contains
job-scoped tpu/observe41.py samples. Display slots have no assumed rank mapping.
"""

import hashlib
import json
import math
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from .dense_credit_protocol import ALL_CELLS as ARMS

GIB = 1 << 30
COLORS = ("#006598", "#c24b18", "#008367", "#7941a0")
COUNTERS = ("hbm_pct", "tensorcore_pct", "duty_pct")


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _number(value, maximum=math.inf):
    _require(type(value) in (int, float, str), "Missing XProf number")
    x = float(value)
    _require(math.isfinite(x) and 0 <= x <= maximum, "Invalid profile number")
    return x


def _percent(value):
    return _number(str(value).removesuffix("%"), 100)


def _integer(value):
    # XProf stores picoseconds and byte counts as decimal strings.
    _require(type(value) in (str, int) and str(value).isdecimal(), "Invalid timestamp or byte count")
    return int(value)


def _verified(folder, pattern, expected):
    paths = list(folder.rglob(pattern))
    _require(len(paths) == 1 and not paths[0].is_symlink(), "Missing or ambiguous capture")
    path = paths[0]
    data = path.read_bytes()
    _require(data and hashlib.sha256(data).hexdigest() == expected, "Capture checksum mismatch")
    return path.name, data


def _activity(data, label):
    events = json.loads(data)["traceEvents"]
    pids = {e["pid"] for e in events if e.get("name") == "process_name"
            and e.get("args", {}).get("name", "").startswith("/device:TPU:")}
    labels = [f"{label}#{i}" for i in range(3, 8)]
    steps, device = [], []
    for event in events:
        name = event.get("name", "")
        marker = name.startswith(label + "#")
        if not marker and (event.get("pid") not in pids or event.get("ph") != "X" or not event.get("dur")):
            continue
        start, dur = _number(event["ts"]), _number(event["dur"])
        end = start + dur
        _require(event.get("ph") == "X" and math.isfinite(end) and start < end, "Invalid profile span")
        if marker:
            steps.append((start, end, name))
        else:
            device.append((start, end))
    steps.sort()
    _require([s[2] for s in steps] == labels and all(a[1] <= b[0] for a, b in zip(steps, steps[1:])),
             "Missing, overlapping or reordered steps")
    minimum = min(sum(x < b and y > a for x, y in device) for a, b, _ in steps)
    _require(minimum > 0, "Missing TPU activity in a profile step")
    return dict(active=len(steps), events=len(events), tpu_events=len(device), min_step_events=minimum,
                profiled_p50_ms=median(b - a for a, b, _ in steps) / 1000)


def _decode(plane_name, data):
    from xprof.convert import raw_to_tool_data

    # XProf writes ALL_HOSTS.op_stats_v2.pb even for in-memory conversion.
    # A fresh private directory per rank isolates caches and preserves the source.
    with TemporaryDirectory() as scratch:
        path = str(Path(scratch) / plane_name)
        for tool in ("overview_page", "roofline_model", "memory_profile"):
            raw, _ = raw_to_tool_data.xspace_to_tools_data_from_byte_string(
                [data], [path], tool, {"use_saved_result": False})
            _require(raw, "Empty XProf " + tool)
            yield json.loads(raw)


def _roofline(table):
    cols = [col["id"] for col in table["cols"]]
    _require(len(set(cols)) == len(cols), "Ambiguous roofline columns")
    totals = []
    for row in table["rows"]:
        fields = dict(zip(cols, (v["v"] for v in row["c"]), strict=True))
        if (fields["operation"] == "Program" and fields["step"] == "Total"
                and fields["include_infeed_outfeed"] is True):
            totals.append(fields)
    _require(len(totals) == 1, "Expected one inclusive program total")
    row, meta = totals[0], table["p"]
    peak, bw = _number(meta["peak_flop_rate"]), _number(meta["peak_hbm_bw"])
    ridge = _number(meta["hbm_ridge_point"])
    _require(min(peak, bw, ridge, _number(row["total_time"])) > 0, "Missing roofline scale")
    measured = _number(row["hbm_bw"])
    intensity = _number(row["hbm_operational_intensity"])
    # Never forward arbitrary program, operation or source strings.
    bound = row.get("bound_by")
    if bound not in ("HBM", "Compute", "VMEM", "VMEM Read", "VMEM Write", "CMEM", "CMEM Read", "CMEM Write"):
        bound = None
    return dict(include_infeed_outfeed=True, bound_by=bound, peak_gflops=peak, peak_hbm_gib_s=bw,
                hbm_ridge_flop_byte=ridge, hbm_intensity_flop_byte=intensity,
                measured_gflops=_number(row["measured_flop_rate"]), hbm_gib_s=measured,
                hbm_bandwidth_pct=100 * measured / bw,
                roofline_efficiency_pct=100 * _number(row["roofline_efficiency"]),
                compute_efficiency_pct=100 * _number(row["compute_efficiency"]))


def _memory(payload):
    allocators = payload["memoryProfilePerAllocator"]
    _require(len(allocators) == 1, "Expected a single TPU allocator per rank")
    allocator = next(iter(allocators.values()))
    summary = allocator["profileSummary"]
    capacity = _integer(summary["memoryCapacity"])
    peak = _integer(summary["peakStats"]["peakBytesInUse"])
    _require(0 < peak <= capacity, "Invalid HBM high-water mark")
    # memoryProfileSnapshots only describes allocations at peak. Its order
    # and coverage are unsuitable for reconstructing a full sample timeline.
    timeline = []
    for item in allocator.get("sampledTimelineSnapshots", []):
        stats = item["aggregationStats"]
        usage = _integer(stats["heapAllocatedBytes"]) + _integer(stats["stackReservedBytes"])
        _require(usage <= capacity, "Sample exceeds HBM capacity")
        timeline.append((_integer(item["timeOffsetPs"]), usage / GIB))
    timeline.sort(key=lambda point: point[0])
    samples = [(float(t - timeline[0][0]) / 1e9, used) for t, used in timeline]
    allocations = [_integer(s["activityMetadata"]["allocationBytes"])
                   for s in allocator.get("memoryProfileSnapshots", [])
                   if "allocationBytes" in s.get("activityMetadata", {})]
    return dict(peak_hbm_gib=peak / GIB, hbm_capacity_gib=capacity / GIB,
                peak_hbm_pct=100 * peak / capacity, timeline_samples=len(samples),
                largest_snapshot_allocation_bytes=max(allocations, default=None)), samples


def _rank(folder, proof, label, rank):
    _require(type(proof["rank"]) is int and proof["rank"] == rank and proof["method"] == label
             and type(proof["active"]) is int and proof["active"] == 5,
             "Wrong rank, arm or step count in profiles.json")
    _, trace = _verified(folder, "*.trace.json", proof["trace_sha256"])
    activity = _activity(trace, label)
    del trace
    name, plane = _verified(folder, "*.xplane.pb", proof["xplane_sha256"])
    overview, roofline, memory = _decode(name, plane)
    p = overview[0]["p"]
    # The overview can emit a placeholder '0.0%' on unsupported hardware.
    mxu = None
    if str(p.get("hardware_utilization_unavailable")).lower() == "false" and "mxu_utilization_percent" in p:
        mxu = _percent(p["mxu_utilization_percent"])
    stats, samples = _memory(memory)
    return dict(rank=rank, xplane_sha256=proof["xplane_sha256"], trace_sha256=proof["trace_sha256"],
                duty_cycle_pct=_percent(p["device_duty_cycle_percent"]), mxu_utilization_pct=mxu,
                **activity, **stats, **_roofline(roofline[0])), samples


def _monitor(path):
    """Preserve complete four-slot observations when reordering tpu-top samples."""
    if not path.exists():
        return None, []
    _require(path.is_file() and not path.is_symlink(), "Invalid monitor file")
    samples = {}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            t = _number(row["unix"])
            _require(all(isinstance(row[k], list) and len(row[k]) == 4 for k in COUNTERS),
                     "Expected four monitor slots")
            values = {k: [_number(v, 100) for v in row[k]] for k in COUNTERS}
            _require(samples.setdefault(t, values) == values, "Conflicting monitor timestamp")
    if not samples:
        return None, []
    times = sorted(samples)
    points = [(t - times[0], samples[t]) for t in times]
    slots = []
    for i in range(4):
        slot = {"slot": i}
        for key in COUNTERS:
            values = [row[key][i] for _, row in points]
            slot["median_" + key] = median(values)
            slot["max_" + key] = max(values)
        slots.append(slot)
    gaps = sum(b - a > 5 for a, b in zip(times, times[1:]))
    return dict(samples=len(points), span_s=times[-1] - times[0], gaps_over_5s=gaps, slots=slots), points


def _proofs(root, identity):
    """Cross-check the PR54 completion record when present, without a W&B client."""
    path = root / "profiles.json"
    _require(path.is_file() and not path.is_symlink(), "Missing profile receipts")
    raw = path.read_bytes()
    receipts = json.loads(raw)
    _require(isinstance(receipts, list) and len(receipts) == 4, "Expected four profile receipts")
    config_file, complete = root / "config.json", root / "complete.json"
    _require(not config_file.is_symlink() and not complete.is_symlink(), "Invalid job files")
    if config_file.exists() or complete.exists():
        cfg = json.loads(config_file.read_bytes())
        _require(cfg.get("world_size") == 4 and all(cfg.get(k) == v for k, v in identity.items()),
                 "Mislabeled profile job")
        if complete.exists():
            done = json.loads(complete.read_bytes())
            canonical = json.dumps(receipts, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
            _require(done["config"] == cfg and done["profiles_sha256"] in
                     {hashlib.sha256(b).hexdigest() for b in (raw, canonical)}, "Changed profile receipt")
    return receipts


def _job(row, seen):
    seed, role, arm = row["seed"], row["role"], row["arm"]
    from .dense_tile_contract import TILE

    _require(type(seed) is int and seed in (42, 43)
             and (arm in ARMS or (arm in TILE.arms and role == "score")), "Unknown seed or arm")
    roles = (arm,) if arm in ("targets", "smoke") else ("train", "eval", "evaluation", "score")
    _require(role in roles, "Unknown capture role")
    root = Path(row["root"])
    key = dict(seed=seed, role=role, arm=arm)
    receipts = _proofs(root, key)
    folder = root / "xprof"
    _require(not folder.is_symlink() and not any(p.is_symlink() for p in folder.glob("rank-*")),
             "Linked profile directory")
    _require({p.name for p in folder.glob("rank-*")} == {f"rank-{i}" for i in range(4)},
             "Incorrect rank set")
    ranks, timelines = [], []
    for i, proof in enumerate(sorted(receipts, key=lambda p: p["rank"])):
        for k in ("xplane_sha256", "trace_sha256"):
            _require(proof[k] not in seen, "Repeated profile evidence")
            seen.add(proof[k])
        metrics, points = _rank(folder / f"rank-{i}", proof, f"{arm}_r{i}", i)
        ranks.append(metrics)
        timelines.append(points)
    monitor, readings = _monitor(root / "monitor.jsonl")
    stem = f"credit-{seed}-{role}-{arm}"
    figures = [stem + "-xprof.png"]
    if monitor:
        figures.append(stem + "-monitor.png")
    report = dict(**key, ranks=ranks, monitor=monitor, figures=figures,
                  max_peak_hbm_gib=max(r["peak_hbm_gib"] for r in ranks),
                  median_duty_cycle_pct=median(r["duty_cycle_pct"] for r in ranks),
                  median_roofline_efficiency_pct=median(r["roofline_efficiency_pct"] for r in ranks))
    json.dumps(report, allow_nan=False)
    return report, timelines, readings


def _canvas(report, subtitle, height):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(12, height), facecolor="white")
    FigureCanvasAgg(fig)
    job = {"targets": "FROZEN LABELS", "smoke": "SMOKE TEST"}.get(
        report["arm"], f"{report['role'].upper()}    /    {report['arm'].upper()}")
    header = f"K72    /    {job}    /    SEED {report['seed']}"
    fig.text(.07, .95, header, fontsize=15, fontweight="bold", color="#132d42")
    fig.text(.07, .909, subtitle, fontsize=10, color="#455f72")
    return fig


def _style(ax, title, ylabel, xlabel=None):
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color="#132d42", pad=9)
    ax.set_ylabel(ylabel, fontsize=9)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9)
    ax.tick_params(labelsize=9, colors="#455f72")
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#9fb2bd")
    ax.grid(axis="y", color="#e1e9ed", linewidth=.7)
    ax.set_axisbelow(True)


def _plot_profile(path, report, timelines):
    import numpy as np

    ranks = report["ranks"]
    fig = _canvas(report, "XProf   /   Five synchronized steps per rank after three warmups   /   "
                  "Disposable capture, separate from measured work", 7.5)
    (history, peaks), (util, roof) = fig.subplots(2, 2)
    fig.subplots_adjust(left=.08, right=.97, bottom=.135, top=.813, hspace=.63, wspace=.24)
    for i, points in enumerate(timelines):
        if points:
            t, usage = zip(*points)
            history.plot(t, usage, color=COLORS[i], lw=1, alpha=.85, label=f"R{i}",
                         marker="." if len(t) == 1 else None)
    if any(timelines):
        history.legend(ncol=4, fontsize=8, frameon=False, loc="upper right")
        history.margins(y=.18)
    else:
        history.text(.5, .5, "No timeline samples", ha="center", transform=history.transAxes)
    _style(history, "Sampled heap and reserved stack", "GiB", "ms from each rank’s first sample")
    history.set_ylim(bottom=0)
    bars = peaks.bar(range(4), [r["peak_hbm_gib"] for r in ranks], color=COLORS, width=.6)
    peaks.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
    peaks.set_ylim(0, 1.22 * report["max_peak_hbm_gib"])
    peaks.set_xticks(range(4), [f"Rank {i}" for i in range(4)])
    _style(peaks, "Allocator high-water mark", "GiB")

    fields = [("duty_cycle_pct", "Device duty"), ("hbm_bandwidth_pct", "HBM BW"),
              ("roofline_efficiency_pct", "Roofline")]
    if any(r["mxu_utilization_pct"] is not None for r in ranks):
        fields.append(("mxu_utilization_pct", "MXU"))
    for i, rank in enumerate(ranks):
        for j, (field, _) in enumerate(fields):
            if rank[field] is not None:
                util.bar(j + (i - 1.5) * .2, rank[field], width=.18, color=COLORS[i])
    util.set_xticks(range(len(fields)), [name for _, name in fields])
    _style(util, "Program utilization by rank", "%")
    util.set_ylim(bottom=0)
    # XProf reports binary GiB/s and decimal GFLOP/s. Draw a ceiling
    # from each distinct hardware scale, never a fit to observed points.
    hardware = {(r["peak_gflops"], r["peak_hbm_gib_s"]) for r in ranks}
    for peak, bw in sorted(hardware):
        gb = bw * GIB / 1e9
        ridge = peak / gb
        x = [0.1, ridge, max(2 * ridge, max(r["hbm_intensity_flop_byte"] for r in ranks) * 1.2)]
        roof.plot(x, np.minimum(np.array(x) * gb, peak), color="#455f72", lw=1.5)
        roof.axvline(ridge, color="#9fb2bd", ls=":", lw=1)
    for i, rank in enumerate(ranks):
        roof.scatter(rank["hbm_intensity_flop_byte"], rank["measured_gflops"], color=COLORS[i],
                     marker=("o", "s", "^", "x")[i], s=44, zorder=4, alpha=.85)
    roof.set_xscale("log")
    roof.set_yscale("log")
    _style(roof, "HBM roofline and measured program", "GFLOP/s", "HBM intensity (FLOP/byte)")
    note = "Program totals include infeed and outfeed. Points can overlap. "
    if len(fields) == 3:
        note += "MXU counters unavailable."
    fig.text(.07, .028, note, fontsize=9, color="#455f72")
    fig.savefig(path, dpi=160)
    fig.clear()


def _plot_monitor(path, report, readings):
    fig = _canvas(report, "Job-scoped tpu-top observations   /   Display slots are independent of XProf ranks", 8)
    axes = fig.subplots(3, 1, sharex=True)
    fig.subplots_adjust(left=.08, right=.97, bottom=.12, top=.84, hspace=.47)
    for ax, key, name in zip(axes, COUNTERS, ("HBM occupancy", "TensorCore activity", "Duty cycle")):
        for i, color in enumerate(COLORS):
            x, y = [], []
            for t, row in readings:
                if x and t - x[-1] > 5:
                    x.append(t)
                    y.append(math.nan)
                x.append(t)
                y.append(row[key][i])
            ax.plot(x, y, marker=".", markersize=2.5, linewidth=.9, alpha=.8, color=color, label=f"Slot {i}")
        ax.set_ylim(-2, 102)
        _style(ax, name, "%")
    axes[0].legend(ncol=4, loc="lower right", bbox_to_anchor=(1, 1), frameon=False, fontsize=9)
    axes[-1].set_xlabel("Seconds from first monitor sample")
    fig.text(.07, .026, "Gaps longer than five seconds are left open. Samples may include warmup and teardown.",
             fontsize=9, color="#455f72")
    fig.savefig(path, dpi=160)
    fig.clear()


def profile_figures(rows, out):
    """Verify captures, emit public PNGs and return JSON-safe summaries in input order.

    Pass dicts with seed, arm, role and private job root. The caller authenticates
    the jobs and their receipts. Rank numbers are local to each job. Only measured
    counters, digests and public labels are returned. Missing telemetry is null.
    """
    out = Path(out)
    jobs, evidence, names = [], set(), set()
    for row in rows:
        report, timelines, readings = _job(row, evidence)
        for name in report["figures"]:
            _require(name not in names, "Duplicate profile job")
            names.add(name)
        jobs.append((report, timelines, readings))
    _require(jobs, "No profile jobs provided")
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as temp:
        stage = Path(temp)
        for report, timelines, readings in jobs:
            _plot_profile(stage / report["figures"][0], report, timelines)
            if readings:
                _plot_monitor(stage / report["figures"][1], report, readings)
        for name in names:
            target = out / name
            _require(not target.is_symlink() and (not target.exists() or
                     target.read_bytes() == (stage / name).read_bytes()), "Conflicting profile figure")
        for name in sorted(names):
            if not (out / name).exists():
                (stage / name).rename(out / name)
    return [report for report, _, _ in jobs]
