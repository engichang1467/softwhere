"""Standalone public device figures from a PRIVATE reader-telemetry-v1 summary.

Pass the two measure jobs together. Profiles, when included, MUST be in seed
42 then 43 order as in the reader_telemetry summary command. Chip and rank
arrays are ordered 0..3. Do not put the source summary inside the public folder.

    python plot_devices.py --input private.json --output figures
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from statistics import fmean, median
from tempfile import TemporaryDirectory

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, FuncFormatter
import numpy as np

READERS = ("B42", "B43")
GIB = 2**30
SIGNALS = ("hbm_gib", "tensorcore_pct", "duty_cycle_pct")
SPREADS = ("hbm_gib", "tensorcore_pp", "duty_cycle_pp")
UNITS = {
    "elapsed_s": "s", "gaps": "s", "hbm_gib": "GiB", "pct": "%", "pp": "pp",
    "marker_ms": "ms", "tpu_event_union_ms": "ms", "gflops": "GFLOP/s",
    "hbm_gib_s": "GiB/s", "hbm_flop_per_byte": "FLOP/byte",
}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def unique(items):
    d = dict(items)
    require(len(d) == len(items), "duplicate JSON keys")
    return d


def number(x, low=0, high=math.inf, *, optional=False):
    if optional and x is None:
        return None
    require(type(x) in (float, int) and math.isfinite(x) and low <= x <= high,
            "invalid numeric metric")
    return x


def whole(x, low=0):
    require(type(x) is int and x >= low, "invalid count")
    return x


def timestamp(raw):
    value = datetime.fromisoformat(raw)
    require(value.tzinfo is not None, "timezone missing")
    return value.astimezone(timezone.utc)


def indexed(items, key):
    require(isinstance(items, list) and len(items) == 4, "expected four devices")
    by_id = {whole(r[key]): r for r in items}
    require(set(by_id) == set(range(4)), "duplicate or unexpected device ordinal")
    return [by_id[i] for i in range(4)]


def stats(values):
    x = [v for v in values if v is not None]
    return dict(n=len(x), mean=fmean(x) if x else None, median=median(x) if x else None,
                p95=float(np.percentile(x, 95, method="linear")) if x else None,
                peak=max(x, default=None))


def measurement(job):
    """Build new numeric fields only. Do not forward job labels, input summaries or time origins."""
    count = whole(job["samples"], 1)
    chips = []
    clock = None
    for row in indexed(job["chips"], "device_id"):
        points = row["series"]
        require(len(points) == count, "sample count mismatch")
        times = [timestamp(p["timestamp"]) for p in points]
        if clock is None:
            clock = times
        require(times == clock, "different polling instants across chips")
        capacity = whole(row["capacity_bytes"], 1)
        used = [whole(p["hbm_bytes"]) for p in points]
        require(max(used) <= capacity, "HBM exceeds capacity")
        series = {"hbm_gib": [v / GIB for v in used]}
        for k in SIGNALS[1:]:
            series[k] = [number(p.get(k), 0, 100, optional=True) for p in points]
        summary = {k: stats(v) for k, v in series.items()}
        peak = summary["hbm_gib"]["peak"]
        require(peak == number(row["sampled_peak_hbm_gib"]), "inconsistent chip HBM peak")
        chips.append(dict(capacity_gib=capacity / GIB, series=series, summary=summary))

    elapsed = [(t - clock[0]).total_seconds() for t in clock]
    gaps = [b - a for a, b in zip(elapsed, elapsed[1:])]
    require(all(g > 0 for g in gaps), "non-increasing samples")
    peak = max(c["summary"]["hbm_gib"]["peak"] for c in chips)
    require(peak == number(job["sampled_peak_hbm_gib"]), "inconsistent job HBM peak")
    require(timestamp(job["first"]) == clock[0] and timestamp(job["last"]) == clock[-1],
            "job coverage mismatch")
    spreads = {}
    for source, key in zip(SIGNALS, SPREADS, strict=True):
        grouped = zip(*(c["series"][source] for c in chips), strict=True)
        values = [None if None in v else max(v) - min(v) for v in grouped]
        spreads[key] = dict(series=values, summary=stats(values))
    return dict(samples=count, missed_polls=whole(job["missed_polls"]), elapsed_s=elapsed,
                median_gap_s=median(gaps) if gaps else None, max_gap_s=max(gaps, default=None),
                sampled_peak_hbm_gib=peak, chips=chips, spread=spreads)


def program(row):
    if row is None:
        return None
    # These four counters describe the inclusive Program Total, not individual operations.
    required = ("peak_gflops", "measured_gflops", "peak_hbm_gib_s", "hbm_gib_s")
    data = {k: number(row[k]) for k in required}
    require(min(data.values()) > 0, "invalid program throughput")
    for k in ("hbm_flop_per_byte", "program_compute_pct", "program_hbm_bw_pct"):
        data[k] = number(row.get(k), optional=True)
    ai = data["hbm_flop_per_byte"]
    if ai is not None:
        require(ai > 0 and math.isclose(ai, data["measured_gflops"]*1e9/(data["hbm_gib_s"]*GIB)),
                "inconsistent roofline units")
    return data


def native_profile(profile):
    require(profile["reader_family"] == "B" and profile["intervention"] == "A"
            and profile["phase"] == "native_vision_decode" and profile["world_size"] == 4
            and profile["warmup"] == 3 and profile["active"] == 5
            and profile["host_level"] == 0 and profile["annotations_only"] is True,
            "wrong profile condition")
    ranks = []
    for row in indexed(profile["ranks"], "rank"):
        marker = [number(x) for x in row["marker_ms"]]
        union = [number(x) for x in row["tpu_event_union_ms"]]
        require(len(marker) == len(union) == 5 and all(0 < u <= m for m, u in zip(marker, union)),
                "invalid active marker coverage")
        require(math.isclose(median(marker), number(row["marker_p50_ms"])),
                "inconsistent marker median")
        measures = {k: number(row.get(k), 0, 100, optional=True)
                    for k in ("duty_cycle_pct", "mxu_utilization_pct", "roofline_efficiency_pct")}
        peak = number(row.get("allocator_peak_hbm_gib"), optional=True)
        require(peak is None or (peak > 0 and row.get("memory_status") == "verified"),
                "unverified allocator peak")
        ranks.append(dict(marker_ms=marker, marker_p50_ms=median(marker), tpu_event_union_ms=union,
                          event_coverage_pct=[100*u/m for m, u in zip(marker, union)],
                          allocator_peak_hbm_gib=peak, roofline=program(row.get("roofline")), **measures))
    return dict(warmup_per_rank=3, active_per_rank=5, ranks=ranks)


def reduce_summary(source):
    require(source["schema"] == "reader-telemetry-v1", "unexpected telemetry schema")
    jobs = {r["job"]: r for r in source["jobs"]}
    require(len(source["jobs"]) == 2 and set(jobs) == {"measure-42", "measure-43"},
            "supply exactly the two measurement jobs")
    measured = {r: measurement(jobs["measure-" + r[1:]]) for r in READERS}
    profiles = source.get("profiles", [])
    require(isinstance(profiles, list) and len(profiles) in (0, 2),
            "supply both profiles in seed order or neither")
    native = None
    if profiles:
        native = {}
        for reader, profile in zip(READERS, profiles, strict=True):
            if "seed" in profile:
                require(profile["seed"] == int(reader[1:]), "profile seed mismatch")
            native[reader] = native_profile(profile)
    return {"units": UNITS, "measurements": measured, "profiles_native_A": native}


# All text below comes from fixed labels and the numeric public projection.
INK, MUTED, RULE, PAPER = "#122F43", "#475F70", "#D3DFE5", "#F8FAFB"
BLUE, ORANGE, TEAL, VIOLET = "#1265A8", "#B34A14", "#007869", "#78488A"
COLORS = (BLUE, TEAL, VIOLET, ORANGE)
LEFT, RIGHT = .07, .967
MARKERS = ("o", "s", "^", "D")


def fmt(value, precision=1):
    return "—" if value is None else f"{value:,.{precision}f}"


def start(height, title, subtitle, kind, footer):
    fig = plt.figure(figsize=(14.4, height), facecolor=PAPER)
    text = fig.text
    text(LEFT, 1-.35/height, "SOFTWHERE    /    TEXTAWARE     •     FROZEN READERS     /     UPDATE 128",
         size=10, weight="bold", color=TEAL)
    text(RIGHT, 1-.35/height, kind, size=10, color=MUTED, ha="right", weight="bold")
    text(LEFT, 1-.84/height, title, size=23, color=INK, weight="bold")
    text(LEFT, 1-1.17/height, subtitle, size=11.5, color=MUTED)
    text(LEFT, .22/height, footer, size=10.3, color=MUTED)
    for y in (1-1.9/height, .53/height):
        fig.add_artist(Line2D([LEFT, RIGHT], [y, y], transform=fig.transFigure, color=RULE, lw=1))
    return fig


def columns(fig, axes, notes):
    y = 1-1.71/fig.get_figheight()
    for reader, ax, note in zip(READERS, axes, notes, strict=True):
        box = ax.get_position()
        fig.text(box.x0, y, reader, fontsize=15, color=INK, weight="bold")
        fig.text(box.x1, y, note, fontsize=10, ha="right", color=MUTED)


def style(ax, grid="y"):
    ax.set_facecolor("white")
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis=grid, color=RULE, lw=.65)
    ax.tick_params(axis="both", labelsize=9.5, length=0, colors=MUTED, pad=5)
    ax.margins(x=0)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)


def label(ax, title, note="", color=INK):
    ax.set_title(title, loc="left", fontsize=11, color=color, weight="bold", pad=7)
    if note:
        ax.set_title(note, loc="right", fontsize=9.8, color=MUTED, pad=7)


def line(ax, job, values, color, divisor, *, dashed=False):
    # Insert a break across long sampling gaps without altering measured points.
    x, y = [], []
    last = None
    for seconds, v in zip(job["elapsed_s"], values, strict=True):
        if last is not None and seconds-last > 2*job["median_gap_s"]:
            x.append(np.nan)
            y.append(np.nan)
        x.append(seconds/divisor)
        y.append(v if v is not None else np.nan)
        last = seconds
    ax.plot(x, y, color=color, lw=1.25, alpha=.93, linestyle="--" if dashed else "-",
            marker="o", markersize=2 if len(values) > 100 else 3, markeredgewidth=0,
            clip_on=False, zorder=3)


def blank(ax):
    ax.text(.5, .5, "No complete readings", color=MUTED, fontsize=10,
            ha="center", va="center", transform=ax.transAxes)


def time_grid(measured, kind):
    jobs = [measured[r] for r in READERS]
    height = 9.4 if kind == "spread" else 10.9
    duration = max(j["elapsed_s"][-1] for j in jobs)
    divisor, xlabel = (60, "Elapsed minutes") if duration >= 180 else (1, "Elapsed seconds")
    details = {
        "hbm": (
            "Sampled HBM by chip",
            "Resident device memory in GiB. Each panel spans zero to the largest reported chip capacity.",
            "The largest device reading is a sampled peak. Short spikes between polls can go unobserved.",
        ),
        "utilization": (
            "TensorCore utilization and duty cycle",
            "Both counters are sampled percentages. Panel labels give medians over available samples with equal weight per poll.",
            "Blue is solid and orange is dashed. A dash in a label means the counter was unavailable.",
        ),
        "spread": (
            "Imbalance across the four chips",
            "Spread is the largest minus the smallest chip reading at each poll. Each counter requires four valid readings.",
            "pp = percentage points. A spread alone cannot establish the cause of a delay.",
        ),
    }
    title, subtitle, caution = details[kind]
    fig = start(height, title, subtitle, "MEASUREMENT JOBS    /    V6E × 4", caution)
    nrows = 3 if kind == "spread" else 4
    axes = fig.subplots(nrows, 2, squeeze=False)
    fig.subplots_adjust(left=LEFT, right=RIGHT, top=1-2.44/height, bottom=1.42/height,
                        hspace=.62, wspace=.16)
    columns(fig, axes[0], [
        f"{j['samples']:,} polls    ·    {j['missed_polls']:,} missed    ·    "
        f"longest gap {fmt(j['max_gap_s'])} s" for j in jobs])
    cap = max(chip["capacity_gib"] for j in jobs for chip in j["chips"])
    for i, row in enumerate(axes):
        if kind == "spread":
            k = SPREADS[i]
            high = max(j["spread"][k]["summary"]["peak"] or 0 for j in jobs)
            limit = max(high*1.08, .001 if i == 0 else .1)
        for j, ax in zip(jobs, row, strict=True):
            style(ax)
            ax.set_xlim(0, max(1, duration/divisor) * 1.012)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=7, min_n_ticks=3))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.tick_params(axis="x", pad=9)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=3, min_n_ticks=2))
            if i == nrows-1:
                ax.set_xlabel(xlabel + " since first poll", labelpad=6, fontsize=10)
            else:
                ax.tick_params(labelbottom=False)
            if kind == "spread":
                item = j["spread"][k]
                m = item["summary"]
                metric = ("HBM  /  GiB", "TensorCore  /  pp", "Duty cycle  /  pp")[i]
                digits = (4 if high < .1 else 2) if i == 0 else 2
                label(ax, metric, f"n = {m['n']:,}     median {fmt(m['median'], digits)}     "
                      f"p95 {fmt(m['p95'], digits)}")
                ax.set_ylim(0, limit)
                ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
                if m["n"]:
                    line(ax, j, item["series"], (TEAL, BLUE, ORANGE)[i], divisor)
                else:
                    blank(ax)
                continue
            data = j["chips"][i]
            s = data["summary"]
            if kind == "hbm":
                m = s["hbm_gib"]
                label(ax, f"Chip {i}", f"median {fmt(m['median'], 2)}     "
                      f"peak {fmt(m['peak'], 2)} / {fmt(data['capacity_gib'], 2)} GiB", COLORS[i])
                ax.set_ylim(0, cap)
                ax.axhline(data["capacity_gib"], color=MUTED, lw=.9, ls=":", clip_on=False)
                line(ax, j, data["series"]["hbm_gib"], COLORS[i], divisor)
            else:
                label(ax, f"Chip {i}")
                ax.set_ylim(0, 100)
                ax.set_yticks([0, 50, 100], ["0%", "50%", "100%"])
                available = False
                for key, name, color, pos, dashed in (
                    ("tensorcore_pct", "TensorCore", BLUE, .64, False),
                    ("duty_cycle_pct", "Duty cycle", ORANGE, 1., True),
                ):
                    m = s[key]
                    value = "—" if not m["n"] else fmt(m["median"]) + "%"
                    ax.text(pos, 1.095, f"{name}  {value}", color=color, fontsize=10, ha="right",
                            weight="bold", transform=ax.transAxes)
                    if m["n"]:
                        line(ax, j, data["series"][key], color, divisor, dashed=dashed)
                        available = True
                if not available:
                    blank(ax)
    fig.text(RIGHT, .22/height, "Lines break at missing values or gaps >2× median interval.",
             color=MUTED, ha="right", size=9.5)
    return fig


def timing_grid(native):
    fig = start(
        9.3, "Native vision and decode under XProf",
        "Intervention A    /    Three warmups and five active steps per rank. Dots show steps. Diamonds and row labels show medians.",
        "XPROF    /    SEPARATE CAPTURES",
        "Event coverage is the union of TPU intervals inside each marker. It differs from duty cycle. Profile times include instrumentation.",
    )
    axes = fig.subplots(2, 2)
    fig.subplots_adjust(left=.117, right=RIGHT, top=.731, bottom=.163, hspace=.58, wspace=.33)
    columns(fig, axes[0], ["4 ranks    ·    20 active markers"] * 2)
    durations = [x for r in READERS for a in native[r]["ranks"] for x in a["marker_ms"]]
    a, b = min(durations), max(durations)
    pad = max((b-a)*.1, b*.01)
    for col, reader in enumerate(READERS):
        for i, key in enumerate(("marker_ms", "event_coverage_pct")):
            ax = axes[i, col]
            style(ax, "x")
            label(ax, "Synchronized marker duration" if i == 0 else "TPU event coverage")
            ax.set_xlabel("Milliseconds" if i == 0 else "Share of marker duration (%)", labelpad=7)
            ax.set_xlim((max(0, a-pad), b+pad) if i == 0 else (-2, 102))
            ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
            ax.ticklabel_format(axis="x", style="plain", useOffset=False)
            ax.set_ylim(3.6, -.6)
            labels = []
            for rank, row in enumerate(native[reader]["ranks"]):
                color = COLORS[rank]
                values = row[key]
                med = median(values)
                labels.append(f"R{rank}   {med:,.1f}" + (" ms" if i == 0 else "%"))
                ax.hlines(rank, min(values), max(values), color=color, lw=2, alpha=.45)
                ax.scatter(values, rank+np.linspace(-.19, .19, 5), s=23, color=color,
                           lw=.6, edgecolors="white", zorder=3)
                ax.scatter([med], [rank], marker="D", s=47, color=INK,
                           lw=.9, edgecolors="white", zorder=4)
            ax.set_yticks(range(4), labels, fontweight="bold")
            for item, color in zip(ax.get_yticklabels(), COLORS):
                item.set_color(color)
    return fig


def log_ticks(axis, limits):
    low, high = limits
    marks = [m * 10.**k for k in range(math.floor(math.log10(low)), math.ceil(math.log10(high))+1)
             for m in (1, 2, 5) if low <= m * 10.**k <= high]
    axis.set_ticks(marks[::max(1, math.ceil(len(marks)/7))])
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_formatter(mpl.ticker.NullFormatter())


def roofline_grid(native):
    rows = [[r["roofline"] for r in native[reader]["ranks"]] for reader in READERS]
    observed = [r for group in rows for r in group if r and r["hbm_flop_per_byte"] is not None]
    if not observed:
        return None
    fig = start(
        9.15, "Program throughput and HBM roofline",
        "Intervention A    /    Native vision and decode. Each point is an inclusive XProf Program total. Both axes use logarithmic scales.",
        "XPROF    /    SEPARATE CAPTURES",
        "The roof uses XProf peak compute and HBM bandwidth. Efficiency is the XProf-reported value. Dashes indicate unavailable counters.",
    )
    grid = fig.add_gridspec(2, 2, height_ratios=[3.55, 1.87], left=.086, right=RIGHT,
                            top=.736, bottom=.091, wspace=.22, hspace=.39)
    plots = [fig.add_subplot(grid[0, i]) for i in range(2)]
    ceilings = {(r["peak_gflops"]/1e3, r["peak_hbm_gib_s"]*GIB/1e12) for r in observed}
    xs = [r["hbm_flop_per_byte"] for r in observed] + [peak/slope for peak, slope in ceilings]
    ys = [r["measured_gflops"]/1e3 for r in observed] + [peak for peak, _ in ceilings]
    xlim = (min(xs)/2, max(xs)*2)
    ylim = (min(min(ys)*.55, max(ys)*.07), max(ys)*1.65)
    columns(fig, plots, [f"{sum(bool(r and r['hbm_flop_per_byte']) for r in group)} of 4 program points"
                         for group in rows])
    for col, (ax, group) in enumerate(zip(plots, rows, strict=True)):
        style(ax, "both")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        log_ticks(ax.xaxis, xlim)
        log_ticks(ax.yaxis, ylim)
        ax.tick_params(which="minor", length=0)
        ax.set_ylabel("Measured TFLOP/s")
        ax.set_xlabel("Arithmetic intensity  (FLOP/byte)", labelpad=6)
        caps = {(r["peak_gflops"]/1e3, r["peak_hbm_gib_s"]*GIB/1e12)
                for r in group if r and r["hbm_flop_per_byte"] is not None}
        for peak, slope in sorted(caps):
            x = np.array([xlim[0], peak/slope, xlim[1]])
            ax.plot(x, np.minimum(peak, slope*x), lw=1.7, color=INK)
            ax.vlines(peak/slope, ylim[0], peak, color=MUTED, ls=":", lw=.9)
        if not caps:
            blank(ax)
        if len(caps) == 1:
            peak, slope = next(iter(caps))
            label(ax, f"Peak {peak:,.1f} TFLOP/s", f"HBM ceiling {slope*1e12/GIB:,.1f} GiB/s")
        elif len(caps) > 1:
            label(ax, "Rank-specific ceilings")
        table = fig.add_subplot(grid[1, col])
        table.set_axis_off()
        table.set_xlim(0, 1)
        table.set_ylim(0, 1)
        for title, x in zip(("FLOP/byte", "TFLOP/s", "GiB/s", "Efficiency"), (.34, .55, .75, .99)):
            table.text(x, .92, title, ha="right", va="center", color=MUTED, weight="bold", size=10)
        table.text(.01, .92, "Rank", va="center", color=MUTED, weight="bold", size=10)
        for rank, r in enumerate(group):
            color, marker = COLORS[rank], MARKERS[rank]
            y = .71 - .19*rank
            table.axhline(y+.105, color=RULE, lw=.75)
            table.scatter(.023, y, color=color, s=37, marker=marker)
            table.text(.06, y, f"R{rank}", va="center", color=color, weight="bold", size=11)
            values = ["—"]*4
            if r:
                ai = r["hbm_flop_per_byte"]
                rate = r["measured_gflops"]/1e3
                eff = native[READERS[col]]["ranks"][rank]["roofline_efficiency_pct"]
                values = [fmt(ai, 2), fmt(rate, 3), fmt(r["hbm_gib_s"], 2),
                          "—" if eff is None else f"{eff:.2f}%"]
                if ai is not None:
                    ax.scatter(ai, rate, marker=marker, s=79, facecolors=color, alpha=.85,
                               edgecolors="white", linewidths=1, zorder=4)
            for v, x in zip(values, (.34, .55, .75, .99)):
                table.text(x, y, v, va="center", ha="right", size=11, color=INK)
    return fig


def figures(public):
    for name in ("hbm", "utilization", "spread"):
        yield name, time_grid(public["measurements"], name)
    if public["profiles_native_A"] is not None:
        yield "xprof_timing", timing_grid(public["profiles_native_A"])
        roof = roofline_grid(public["profiles_native_A"])
        if roof is not None:
            yield "xprof_roofline", roof


def publish(source, out):
    require(source.is_file() and not source.is_symlink(), "expected a private summary file")
    require(not out.is_symlink(), "expected a public output directory")
    require(not source.resolve().is_relative_to(out.resolve()), "keep input outside public output")
    public = reduce_summary(json.loads(source.read_bytes(), object_pairs_hook=unique))
    payload = json.dumps(public, allow_nan=False, indent=2) + "\n"
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    names = ["devices.json"]
    with TemporaryDirectory(dir=out) as tmp, mpl.rc_context({
        "font.family": "DejaVu Sans", "font.size": 10.5, "figure.dpi": 110,
        "text.color": INK, "path.simplify": False, "axes.unicode_minus": False,
    }):
        root = Path(tmp)
        (root/"devices.json").write_text(payload, encoding="utf-8")
        for kind, fig in figures(public):
            name = f"devices_{kind}.png"
            try:
                fig.savefig(root/name, dpi=180, metadata={"Software": None})
            finally:
                plt.close(fig)
            names.append(name)
        for optional in ("devices_xprof_timing.png", "devices_xprof_roofline.png"):
            require(optional in names or not (out/optional).exists(),
                    "use a fresh output folder to avoid stale profile figures")
        for name in names[1:] + names[:1]:
            (root/name).replace(out/name)
    return names


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        names = publish(args.input, args.output)
    except (ValueError, KeyError, OSError, OverflowError, TypeError) as err:
        # Input strings and local filenames may be sensitive.
        parser.exit(1, f"Device report rejected ({type(err).__name__}). Check the private summary and output folder.\n")
    print("Public files:", ", ".join(names))


if __name__ == "__main__":
    main()
