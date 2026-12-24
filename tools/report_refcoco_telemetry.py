"""Offline RefCOCO fit telemetry from numeric_top JSONL and optional training updates.csv.

Use --scope pilot (default), eng or small. The sampler tags a poll with the
most recently written alignment journal if its mtime is less than six seconds
old. The step is a proximity tag, not an interval boundary. Never interpolate
between polls, infer time coverage or infer per-device throughput. A display
slot identifies a rank only with an independently checked rank-by-slot map.
"""
import argparse
import csv
import hashlib
import io
import json
import math
from datetime import datetime, timedelta
from pathlib import Path
from statistics import median

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle


BATCH = {"pilot": 256, "eng": 8, "small": 4}
SCOPE = {"pilot": "Pilot", "eng": "32-image engineering", "small": "Four-image smoke"}
ARMS = {"A": "Image MLP", "C": "Recipient MLP", "X": "Donor MLP",
        "B": "Image gated", "D": "Recipient gated"}
FIELDS = ("peak_hbm_pct", "median_tensorcore_pct", "median_duty_pct")
TITLES = ("Sampled peak HBM", "Median TensorCore", "Median duty cycle")
INK, MUTED, PALE = "#142B42", "#496074", "#F0F4F7"
ACCENT = ("#275C96", "#007461", "#95410D")
COLORS = ("#13589A", "#D4631B", "#008370", "#8147A6")


def _lanes(scope):
    if scope not in BATCH:
        raise ValueError("Unknown training scope")
    return ([f"pilot/{seed}/{arm}" for seed in (42, 43) for arm in ARMS]
            if scope == "pilot" else [f"{scope}/42/C"])


# No distillation tag is emitted by numeric_top. Only alignment journals match.
TAGS = {}
for _scope in BATCH:
    for _key in _lanes(_scope):
        _, _seed, _arm = _key.split("/")
        TAGS[_scope, f"seed-{_seed}-{_arm}"] = _key
STAGES = set(TAGS.values()) | {"pilot/42/S", "pilot/43/S", "eng/42/S", "small/42/S"}


def _unique(pairs):
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("Duplicate telemetry key")
    return value


def _nonfinite(_):
    raise ValueError("Nonfinite telemetry value")


def _samples(path, scope):
    lanes = {k: [] for k in _lanes(scope)}
    counts = dict(total=0, untagged=0, invalid_tag=0, other_scope=0, included=0)
    previous = None
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            item = json.loads(line, object_pairs_hook=_unique, parse_constant=_nonfinite)
            if not isinstance(item, dict) or set(item) != {"time_utc", "tag", "hbm_mxu_duty_pct"}:
                raise ValueError("Unexpected snapshot schema")
            try:
                stamp = datetime.fromisoformat(item["time_utc"])
            except (TypeError, ValueError):
                raise ValueError("Malformed poll time") from None
            if stamp.utcoffset() != timedelta(0) or (previous is not None and stamp <= previous):
                raise ValueError("Need strictly increasing UTC poll times")
            previous = stamp
            values = item["hbm_mxu_duty_pct"]
            if not isinstance(values, dict) or set(values) != {"0", "1", "2", "3"}:
                raise ValueError("Expected all four display slots")
            pane = [values[str(i)] for i in range(4)]
            if any(not isinstance(v, list) or len(v) != 3 or
                   any(type(x) not in (int, float) or not 0 <= x <= 100 for x in v) for v in pane):
                raise ValueError("Expected three finite percentages per slot")
            counts["total"] += 1
            tag = item["tag"]
            if tag is None:
                counts["untagged"] += 1
                continue
            if (not isinstance(tag, list) or len(tag) != 3 or
                    not all(isinstance(v, str) for v in tag[:2]) or tuple(tag[:2]) not in TAGS
                    or type(tag[2]) is not int or not 1 <= tag[2] <= 128):
                counts["invalid_tag"] += 1
                continue
            key = TAGS[tuple(tag[:2])]
            if key not in lanes:
                counts["other_scope"] += 1
                continue
            rows = lanes[key]
            if rows and tag[2] < rows[-1][0]:
                raise ValueError("Regressing update tags need separate attributable captures")
            rows.append((tag[2], pane))
            counts["included"] += 1
    if not counts["included"]:
        raise ValueError("No valid tagged alignment samples in the requested scope")
    return lanes, counts


def _updates(path, scope):
    """Validate the numeric subset exported by tools.report_refcoco_tpu."""
    lanes = {k: [] for k in _lanes(scope)}
    if path is None:
        return lanes
    with Path(path).open(encoding="utf-8", newline="") as stream:
        table = csv.DictReader(stream)
        fields = table.fieldnames or []
        required = {"stage", "update", "perf/step_ms", "perf/imgs_per_sec"}
        if len(fields) != len(set(fields)) or not required.issubset(fields):
            raise ValueError("Invalid updates.csv header")
        for row in table:
            key = row["stage"]
            if key not in STAGES or None in row:
                raise ValueError("Unexpected training stage or column count")
            if key not in lanes:
                continue
            series = lanes[key]
            if row["update"] != str(len(series)+1) or len(series) >= 128:
                raise ValueError("Expected a contiguous alignment update prefix")
            try:
                ms, speed = float(row["perf/step_ms"]), float(row["perf/imgs_per_sec"])
            except (TypeError, ValueError):
                raise ValueError("Invalid tracker number") from None
            if not (ms > 0 and speed > 0 and math.isfinite(ms) and math.isfinite(speed)
                    and math.isclose(ms*speed, 1000*BATCH[scope], rel_tol=1e-10)):
                raise ValueError("Tracker rate and duration disagree with effective batch")
            series.append((ms, speed))
    return lanes


def collect(samples, *, updates=None, scope="pilot", rank_by_slot=None):
    """Return aggregate summaries and private plotting series. Export only the summary."""
    if rank_by_slot is not None and (len(rank_by_slot) != 4 or any(type(i) is not int for i in rank_by_slot)
                                     or set(rank_by_slot) != set(range(4))):
        raise ValueError("Rank mapping must be a permutation of 0..3")
    panes, counts = _samples(samples, scope)
    times = _updates(updates, scope)
    result = dict(scope=scope, polls=counts, rank_by_slot=list(rank_by_slot) if rank_by_slot is not None else None,
                  effective_batch=BATCH[scope], lanes={},
                  method=dict(tag="latest alignment journal modified within six seconds",
                              sensor_weight="one per tagged poll, including zeros",
                              throughput="global tracker examples per second from update 6",
                              rank_source="caller" if rank_by_slot is not None else "unverified",
                              time_coverage_inferred=False))
    for key, rows in panes.items():
        steps = {step for step, _ in rows}
        series = times[key]
        if series and steps and max(steps) > len(series):
            raise ValueError("Tagged step exceeds available tracker history")
        # Same denominator as the training report. Do not average rates,
        # divide by four, or weight these observations by monitor frequency.
        warm = series[5:]
        lane = dict(polls=len(rows), tagged_updates=len(steps), first_tag=min(steps, default=None),
                    last_tag=max(steps, default=None), tracker_updates=len(series), timed_updates=len(warm),
                    global_tracker_examples_s=(1000*BATCH[scope]*len(warm)/math.fsum(ms for ms, _ in warm)
                                        if warm else None))
        slots = []
        for i in range(4):
            observed = [pane[i] for _, pane in rows]
            values = [op(v[j] for v in observed) if observed else None
                      for j, op in enumerate((max, median, median))]
            slots.append(dict(slot=i, rank=None if rank_by_slot is None else rank_by_slot[i],
                              positive_duty_polls=sum(v[2] > 0 for v in observed),
                              **dict(zip(FIELDS, values, strict=True))))
        result["lanes"][key] = dict(**lane, slots=slots)
    return result, panes, times


def _display(points, limit):
    """Keep endpoints and bucket extrema for display only, without spanning gaps."""
    if type(limit) is not int or limit < 4:
        raise ValueError("Display limit must be at least four points")
    if len(points) <= limit:
        return points
    n = (limit-2)//2
    keep = {0, len(points)-1}
    for k in range(n):
        bucket = range(1 + k*(len(points)-2)//n, 1 + (k+1)*(len(points)-2)//n)
        for op in (min, max):
            keep.add(op(bucket, key=lambda i: points[i][1]))
    return [points[i] for i in sorted(keep)]


def _page(height, title, subtitle):
    fig = Figure(figsize=(16, height/100), dpi=100, facecolor="white")
    FigureCanvasAgg(fig)

    def text(x, y, content, size=11, color=INK, bold=False, ha="left"):
        fig.text(x/1600, 1-y/height, content, fontsize=size, color=color, ha=ha, va="center",
                 weight="bold" if bold else "normal")

    def rect(x, y, width, h, color):
        fig.add_artist(Rectangle((x/1600, 1-(y+h)/height), width/1600, h/height,
                                 transform=fig.transFigure, facecolor=color, edgecolor="none", zorder=-1))

    rect(40, 24, 6, 57, ACCENT[1])
    text(65, 40, title, 20, bold=True)
    text(65, 74, subtitle, 11, MUTED)
    return fig, text, rect


def _slot_labels(result):
    order = result["rank_by_slot"]
    return [f"Slot {i}" for i in range(4)] if order is None else [f"Rank {i}" for i in order]


def _overview(data):
    lanes, counts = data["lanes"], data["polls"]
    bottom = 174 + 50*len(lanes)
    fig, text, rect = _page(
        bottom + 143, "RefCOCO   /   Sampled TPU activity and training speed",
        f"{SCOPE[data['scope']]}     •     Four chips     •     {counts['included']:,} tagged polls"
        f"     •     {counts['untagged']:,} untagged, {counts['invalid_tag']:,} invalid and "
        f"{counts['other_scope']:,} other-scope polls excluded")
    text(40, 142, "Seed    Arm", bold=True)
    for x, title, subtitle in ((275, "Polls", "count"), (365, "Tagged", "updates"),
                               (1475, "Global rate", "examples/s")):
        text(x, 121, title, bold=True, ha="center")
        text(x, 149, subtitle, 10, MUTED, ha="center")
    for j, title in enumerate(TITLES):
        x = 430 + 316*j
        text(x+146, 121, title+" (%)", 12, ACCENT[j], True, "center")
        for i, label in enumerate(_slot_labels(data)):
            text(x+36+73*i, 149, label, 10, MUTED, ha="center")
    for row, (key, lane) in enumerate(lanes.items()):
        _, seed, arm = key.split("/")
        y = 174+50*row
        rect(35, y, 1530, 48, PALE if row % 2 == 0 else "#FAFBFC")
        text(46, y+24, seed, 11, MUTED)
        text(91, y+24, arm+"   "+ARMS[arm], 10, bold=True)
        text(275, y+24, f"{lane['polls']:,}", ha="center")
        text(365, y+24, str(lane["tagged_updates"]), ha="center")
        rate = lane["global_tracker_examples_s"]
        text(1475, y+24, "—" if rate is None else f"{rate:,.2f}", bold=True, ha="center")
        for j, field in enumerate(FIELDS):
            for i, slot in enumerate(lane["slots"]):
                v = slot[field]
                x = 430 + 316*j + 73*i
                if v is not None:
                    shade = tuple(1-(1-c)*v/100 for c in to_rgb(ACCENT[j]))
                    rect(x, y, 71, 48, shade)
                text(x+35, y+24, "—" if v is None else f"{v:.1f}", 11,
                     "white" if v is not None and v >= 67 else INK, ha="center")
    text(40, bottom+29, "Polls carry the latest journal step seen within six seconds. Repeated steps count as separate polls. Tagged updates count distinct steps.", 11)
    text(40, bottom+60, "Peak HBM is sampled occupancy. Medians include measured zeros. A dash means unavailable. Polls may repeat a display refresh and miss peaks.", 11, MUTED)
    text(40, bottom+91, "Tracker rate uses global examples divided by summed tracker time from update 6. These are training observations. No time coverage is inferred.", 11, MUTED)
    text(40, bottom+119, "Cell shading runs from 0 to 100% for each sensor. "+(
        "Slot numbers follow the TPU display. Rank binding is unknown." if data["rank_by_slot"] is None
        else "Rank labels use the caller-supplied display mapping."), 10, MUTED)
    return fig


def _traces(data, panes, times, seed, limit):
    keys = [key for key in data["lanes"] if key.split("/")[1] == seed]
    height = 303+153*len(keys)
    fig, text, _ = _page(height, f"RefCOCO   /   Training traces   /   Seed {seed}",
                         f"{SCOPE[data['scope']]}     •     Device readings by journal tag and global rate by logged update")
    for i, label in enumerate(_slot_labels(data)):
        x = 1060 + i*123
        fig.add_artist(Line2D([x/1600], [1-53/height], transform=fig.transFigure, marker="o",
                              markersize=8, color=COLORS[i], linestyle="none"))
        text(x+14, 53, label, 10)
    ceiling = 1.05*max((rate for k in keys for _, rate in times[k]), default=1.)
    titles = ("HBM occupancy (%)", "TensorCore (%)", "Duty cycle (%)", "Tracker (examples/s)")
    for j, title in enumerate(titles):
        text(337 + 358*j, 122, title, 12, bold=True, ha="center")
    for row, key in enumerate(keys):
        arm = key.split("/")[-1]
        top = 148 + 153*row
        text(39, top+24, arm, 16, bold=True)
        text(39, top+52, f"{len(panes[key]):,} polls", 10, MUTED)
        text(39, top+76, f"{len(times[key])} steps", 10, MUTED)
        for j in range(4):
            ax = fig.add_axes([(186+358*j)/1600, 1-(top+114)/height, 302/1600, 114/height])
            ax.set_xlim(-2, 131)
            ax.set_xticks((1, 32, 64, 96, 128))
            if j < 3:
                ax.set_yticks((0, 50, 100))
                ax.set_ylim(-4, 104)
            else:
                ax.set_ylim(-0.04*ceiling, ceiling)
                ax.locator_params(axis="y", nbins=3)
            ax.spines[:].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#D6DFE6", linewidth=0.75)
            ax.tick_params(axis="both", labelsize=9, colors=MUTED, length=0, pad=4)
            ax.set_facecolor("#F8FAFC")
            if j == 3:
                series = [[(i, v[1]) for i, v in enumerate(times[key], 1)]]
            else:
                series = [[(step, pane[i][j]) for step, pane in panes[key]] for i in range(4)]
            if not series[0]:
                ax.text(0.5, 0.5, "No tracker history" if j == 3 else "No tagged polls",
                        transform=ax.transAxes, ha="center", va="center", color=MUTED,
                        bbox={"facecolor": "#F8FAFC", "edgecolor": "none"})
            for i, points in enumerate(series):
                if points:
                    xs, ys = zip(*_display(points, limit))
                    ax.scatter(xs, ys, color=INK if j == 3 else COLORS[i], s=10 if j == 3 else 13,
                               alpha=0.76 if j == 3 else 0.60, linewidths=0)
    text(40, height-103, "Horizontal axes show optimizer updates 1–128. The journal was updated within six seconds. A tag does not identify which step was executing.", 11)
    text(40, height-71, "Tracker points include startup and represent global rates. Slots may overlap. Missing observations stay blank. The monitor does not provide per-chip rates.", 11, MUTED)
    text(40, height-39, f"Plots show at most {limit} points per series and preserve endpoints and bucket extrema. Every tagged poll enters the summaries.", 10, MUTED)
    return fig


def report(samples, output, *, updates=None, scope="pilot", rank_by_slot=None, max_points=160):
    """Render a fresh aggregate-only bundle. Never copy raw rows or timestamps."""
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError("A new output directory is required")
    if type(max_points) is not int or max_points < 4:
        raise ValueError("Display limit must be at least four points")
    data, panes, times = collect(samples, updates=updates, scope=scope, rank_by_slot=rank_by_slot)
    files = {"telemetry.json": (json.dumps(data, indent=2, allow_nan=False)+"\n").encode()}
    stream = io.StringIO()
    rows = [dict(lane=key, **{k: v for k, v in lane.items() if k != "slots"}, **slot)
            for key, lane in data["lanes"].items() for slot in lane["slots"]]
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    files["telemetry.csv"] = stream.getvalue().encode()

    def pages():
        yield "overview", _overview(data)
        for seed in sorted({key.split("/")[1] for key in panes}):
            if any(panes[k] or times[k] for k in panes if k.split("/")[1] == seed):
                yield "seed-"+seed, _traces(data, panes, times, seed, max_points)

    pdf = io.BytesIO()
    with PdfPages(pdf, metadata={"CreationDate": None, "ModDate": None}) as document:
        for name, figure in pages():
            image = io.BytesIO()
            figure.savefig(image, format="png", dpi=144)
            files[name+".png"] = image.getvalue()
            document.savefig(figure)
            figure.clear()
    files["telemetry.pdf"] = pdf.getvalue()
    files["SHA256SUMS"] = "".join(f"{hashlib.sha256(v).hexdigest()}  {k}\n"
                                   for k, v in sorted(files.items())).encode()
    output.mkdir()
    for name, payload in files.items():
        with (output/name).open("xb") as f:
            f.write(payload)
    return data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", required=True, type=Path, help="numeric_top JSONL snapshots")
    parser.add_argument("--updates", type=Path, help="Optional updates.csv from report_refcoco_tpu")
    parser.add_argument("--scope", choices=tuple(BATCH), default="pilot")
    parser.add_argument("--rank-by-slot", type=int, nargs=4, metavar="RANK",
                        help="Rank for slots 0..3, only if independently verified for every selected lane")
    parser.add_argument("--max-points", type=int, default=160, help="Display cap per trace only")
    parser.add_argument("--output", type=Path, required=True, help="New aggregate directory")
    result = report(**vars(parser.parse_args(argv)))
    print(json.dumps(result["polls"], sort_keys=True))


if __name__ == "__main__":
    main()
