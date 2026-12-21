"""Reproduce the TextAware C training-step figures from a public aggregate JSON.

Usage: python -m tools.plot_textaware_steps aggregates.json --output NEW
Only the standard library and Matplotlib are needed. No training package imports.
"""

import argparse
from fractions import Fraction
from io import BytesIO
import json
import math
from pathlib import Path
from statistics import median

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle


SEEDS = ("42", "43")
NAMES = {
    "native": "Native B1", "repeat": "Native repeat", "host": "Host staged",
    "resident": "Device resident", "ray": "Ray input", "deferred": "Deferred sync",
    "fixed": "Fixed media", "b2": "B2", "b4": "B4", "b8": "B8",
}
WIDTHS = {"b2", "b4", "b8"}
CANDIDATES = {"resident", "ray", "deferred", "fixed"} | WIDTHS
SENSORS = ("hbm", "duty", "tc")
EXAMPLES = 256
SLOTS = EXAMPLES * 72
THRESHOLD = Fraction(21, 20)
INK, GRAY, LINE, PALE = "#132c42", "#4c6276", "#d9e3ea", "#f1f6fa"
TEAL, BLUE, PLUM, AMBER = "#00756b", "#305ca2", "#7b4a93", "#ab4c19"


def _require(ok):
    if not ok:
        raise ValueError("Invalid or inconsistent TextAware step aggregate")


def _fields(obj, keys):
    _require(type(obj) is dict and obj.keys() == set(keys))


def _number(v, low=0, high=1e12):
    return type(v) in (int, float) and low <= v <= high


def _measurement(m):
    _fields(m, ("rate", "wait_ms", "tail_ms", "grad", "clip", "delta", "rel", "exact",
                "train_sites", "tokens", "greedy", *SENSORS, "elapsed_s"))
    elapsed = m["elapsed_s"]
    _require(_number(elapsed, 1e-6, 86400) and _number(m["rate"])
             and math.isclose(m["rate"] * elapsed, EXAMPLES, rel_tol=1e-5))
    _require(all(_number(m[k], 0, 1000*elapsed) for k in ("wait_ms", "tail_ms")))
    _require(all(_number(m[k]) for k in ("grad", "clip", "delta", "rel")))
    _require(all(type(m[k]) is int for k in ("train_sites", "tokens", "greedy")))
    _require(0 <= m["train_sites"] <= SLOTS and EXAMPLES <= m["tokens"] <= EXAMPLES*128
             and 0 <= m["greedy"] <= m["tokens"])
    _require(type(m["exact"]) is bool and (not m["exact"] or
             m["rel"] == m["train_sites"] == m["greedy"] == 0))
    for k in SENSORS:
        values = m[k]
        _require(values is None or (type(values) is list and len(values) == 4
                                    and all(_number(x, 0, 100) for x in values)))


def _validate(data):
    _fields(data, ("seeds", "candidate"))
    _require(type(data["candidate"]) is str and data["candidate"] in CANDIDATES)
    _fields(data["seeds"], SEEDS)
    for rec in data["seeds"].values():
        _fields(rec, ("screen", "pairs", "components", "startup_s", "teardown_s"))
        screen = rec["screen"]
        _require(type(screen) is dict and set(NAMES) - WIDTHS <= screen.keys() <= set(NAMES))
        for m in screen.values():
            _measurement(m)
            _require(m["tokens"] == screen["native"]["tokens"])
        _require(type(rec["pairs"]) is list and len(rec["pairs"]) == 6)
        for pair in rec["pairs"]:
            _fields(pair, ("native", "candidate"))
            for m in pair.values():
                _measurement(m)
            _require(pair["native"]["tokens"] == pair["candidate"]["tokens"])
        _fields(rec["components"], ("native", "local"))
        for row in rec["components"].values():
            _require(type(row) is list and len(row) == 4 and all(_number(v, 0, 86400000) for v in row))
        _require(all(_number(rec[k], 0, 86400) for k in ("startup_s", "teardown_s")))


def _pair_rates(pair):
    # Use the decimal durations instead of the displayed, potentially rounded rates.
    return tuple(EXAMPLES / Fraction(str(pair[k]["elapsed_s"])) for k in ("native", "candidate"))


def _gain(pair):
    # Equal exposure: trial rate / native rate = native seconds / trial seconds.
    # Match textaware.step_parity.paired_times without importing the training stack.
    native, trial = _pair_rates(pair)
    ratio = trial / native
    return 100*(ratio - 1), ratio > THRESHOLD


def _num(x, digits=3):
    if not x:
        return "0"
    return format(float(x), f".{digits}g").replace("-", "−")


def _signed_rate(value):
    return ("+" if value > 0 else "") + _num(value, 4)


def _pct(x):
    value = float(x)
    if x != 5 and round(value, 2) == 5:
        return ("<" if x < 5 else ">") + "5.00"
    if abs(value) >= 1000 or 0 < abs(value) < .005:
        return _num(value)
    return (f"{value:+.2f}" if value else "0.00").replace("-", "−")


def _text(ax, x, y, text, size=10.2, color=INK, bold=False, align="left"):
    ax.text(x, y, text, fontsize=size, color=color, va="center", ha=align,
            weight="bold" if bold else "normal", zorder=5)


def _mid(ax, x, y, text, size=10.2, color=INK, bold=False):
    _text(ax, x, y, text, size, color, bold, "center")


def _line(ax, x, y, x2, y2, color=LINE, width=.85, **kwargs):
    ax.plot([x, x2], [y, y2], color=color, lw=width, solid_capstyle="butt", **kwargs)


def _rect(ax, x, y, w, h, color):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=color, edgecolor="none"))


def _bar(ax, x, y, w, value, maximum, color, h=8):
    _rect(ax, x, y-h/2, w, h, LINE)
    _rect(ax, x, y-h/2, w*value/(maximum or 1), h, color)


def _headers(ax, y, labels, size=9.7):
    for x, label in labels:
        _mid(ax, x, y, label, size, GRAY, True)


def _page(index, title, description, notes):
    fig = Figure(figsize=(12, 7.6), dpi=120, facecolor="white")
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1200), ylim=(760, 0))
    ax.set_axis_off()
    _rect(ax, 33, 22, 6, 14, TEAL)
    _text(ax, 50, 29, "TEXTAWARE   /   C   /   K72     •     TRAINING REPLAY", 10, TEAL, True)
    _text(ax, 1166, 29, "4 TPU chips    /    Seeds 42 and 43", 10, GRAY, True, "right")
    _text(ax, 33, 63, title, 20, INK, True)
    _text(ax, 34, 96, description, 10.8, GRAY)
    _line(ax, 34, 116, 1166, 116)
    _line(ax, 34, 687, 1166, 687)
    for j, note in enumerate(notes):
        _text(ax, 34, 710+22*j, note, 9.8, GRAY)
    _text(ax, 1166, 721, f"{index:02} / 07", 10, TEAL, True, "right")
    return fig, ax


def _paths(data):
    return [k for k in NAMES if any(k in d["screen"] for d in data["seeds"].values())]


def _pairs(data):
    for seed in SEEDS:
        for j, pair in enumerate(data["seeds"][seed]["pairs"], 1):
            yield seed, j, pair


def _timing(data):
    name = NAMES[data["candidate"]]
    fig, ax = _page(1, f"Training throughput    /    {name} vs native B1",
        "Each rate is 256 examples divided by the slowest rank’s elapsed seconds. Throughput gain is 100 × (trial rate / native rate − 1).",
        ("The rule requires more than 5% throughput gain in all six pairs per seed using unrounded durations. Exactly 5% misses the cutoff.",
         "Restore and warmup are separate. Page 7 reports exactness independently. These training updates cannot establish serving speed."))
    rows = list(_pairs(data))
    results = [_gain(p) for _, _, p in rows]
    rates = [_pair_rates(p) for _, _, p in rows]
    values = [float(s) for s, _ in results]
    def limit(v):
        unit = 10**math.floor(math.log10(v))
        return math.ceil(1.04*v/unit*2)*unit/2

    lo, hi = -limit(max(3, -min(values))), limit(max(8, max(values)))

    def pos(v):
        return 447 + 342*(v-lo)/(hi-lo)

    for i, seed in enumerate(SEEDS):
        x = 34+573*i
        _rect(ax, x, 130, 558, 64, PALE)
        _text(ax, x+13, 162, f"Seed {seed}", 11.5, BLUE, True)
        sample = results[6*i:6*i+6]
        delta = median(b-a for a, b in rates[6*i:6*i+6])
        count = sum(w for _, w in sample)
        for dx, label, value in ((162, "Median Δ ex/s", _signed_rate(delta)),
                                 (282, "Median gain", _pct(median(s for s, _ in sample))+"%"),
                                 (391, "Over 5%", f"{count} / 6"),
                                 (493, "Throughput rule", "Met" if count == 6 else "Missed")):
            _mid(ax, x+dx, 148, label, 9.2, GRAY, True)
            _mid(ax, x+dx, 175, value, 11, TEAL if dx < 493 or count == 6 else AMBER, True)
    _mid(ax, 277, 206, "Examples per second", 9.1, GRAY, True)
    _headers(ax, 225, ((55, "Seed"), (111, "Pair"), (190, "Native"), (277, "Trial"), (368, "Δ ex/s"),
                       (618, "Throughput gain (%)    ·    dotted line at 5%"), (856, "Gain (%)"),
                       (977, "Over 5%"), (1105, "Exact")))
    for j in range(12):
        if j % 2 == 0:
            _rect(ax, 34, 239+33*j, 1132, 33, PALE)
    _line(ax, 34, 437, 1166, 437, GRAY)
    _line(ax, pos(0), 239, pos(0), 635, GRAY)
    _line(ax, pos(5), 239, pos(5), 635, AMBER, 1.65, ls=":")
    for j, ((seed, index, pair), (s, win)) in enumerate(zip(rows, results)):
        y = 255.5+33*j
        col = TEAL if win else BLUE
        _mid(ax, 56, y, seed, 10, GRAY, True)
        _mid(ax, 114, y, str(index))
        native, trial = rates[j]
        _mid(ax, 190, y, _num(native, 5))
        _mid(ax, 277, y, _num(trial, 5))
        _mid(ax, 368, y, _signed_rate(trial-native), 9.7, col, True)
        _line(ax, pos(0), y, pos(float(s)), y, col, 3.1)
        ax.plot(pos(float(s)), y, "o", color=col, ms=6, zorder=4)
        _mid(ax, 856, y, _pct(s), 10.1, col, True)
        _mid(ax, 977, y, "Yes" if win else "No", 10.1, col)
        exact = pair["candidate"]["exact"]
        _mid(ax, 1105, y, "Yes" if exact else "No", 10.1, INK if exact else AMBER, True)
    ticks = [lo, hi]
    for v in (0, 5):
        if all(abs(pos(v)-pos(t)) > 38 for t in ticks):
            ticks.append(v)
    for x in ticks:
        _mid(ax, pos(x), 654, _num(x), 9.5, AMBER if x == 5 else GRAY)
    return fig


def _screen(data):
    fig, ax = _page(2, "Training input and update throughput",
        f"One screen update per entry, with 256 examples per update. Bars share a scale. Paired candidate = {NAMES[data['candidate']]}.",
        ("Wall is the slowest rank’s elapsed time. Wait and tail are four-rank medians. Input can overlap computation. The intervals do not add to wall time.",
         "Host staged and device resident exclude input preparation. B2, B4 and B8 denote examples per chip per microbatch. Dashes indicate no run."))
    names = _paths(data)
    high = max(m["rate"] for r in data["seeds"].values() for m in r["screen"].values())
    pitch = 396/len(names)
    _text(ax, 36, 177, "Screen path", 10, GRAY, True)
    for i, seed in enumerate(SEEDS):
        x = 193+i*492
        _mid(ax, x+234, 141, f"Seed {seed}", 12, INK, True)
        _headers(ax, 177, ((x+85, "Examples/s"), (x+224, "Wall (s)"), (x+322, "Wait (ms)"), (x+419, "Tail (ms)")))
    for j, key in enumerate(names):
        y = 199+(j+.5)*pitch
        if key == data["candidate"]:
            _rect(ax, 34, y-pitch/2, 1132, pitch, PALE)
        _line(ax, 34, y-pitch/2, 1166, y-pitch/2)
        col = TEAL if key == data["candidate"] else BLUE if key in ("native", "repeat") else GRAY
        _text(ax, 36, y, NAMES[key], 10.5, col, True)
        for i, seed in enumerate(SEEDS):
            x = 193+i*492
            m = data["seeds"][seed]["screen"].get(key)
            if m is None:
                _mid(ax, x+230, y, "—", 11, GRAY)
                continue
            _bar(ax, x, y, 104, m["rate"], high, col, 10)
            _text(ax, x+175, y, _num(m["rate"], 4), 10, col, True, "right")
            for dx, metric in ((224, "elapsed_s"), (322, "wait_ms"), (419, "tail_ms")):
                _mid(ax, x+dx, y, _num(m[metric], 4), 10)
    _line(ax, 673, 133, 673, 595)
    _rect(ax, 34, 607, 1132, 59, PALE)
    _text(ax, 46, 636, "Outside update", 10, INK, True)
    for i, seed in enumerate(SEEDS):
        r = data["seeds"][seed]
        _mid(ax, 425+492*i, 636, f"Startup  {_num(r['startup_s'], 4)} s      /      Teardown  {_num(r['teardown_s'], 4)} s",
             10.5, GRAY, True)
    return fig


def _components(data):
    fig, ax = _page(3, "Inside a fenced B1 microbatch",
        "Three warmups and five measured microbatches per mode and chip. Local uses DDP no_sync. Both modes reduce the validity count.",
        ("Each panel has its own scale. Fences wait for device work. Native minus local includes overlap changes and cannot isolate collective duration.",
         "Below the panels, wait is cumulative input wait. Tail runs from gradient unscaling through optimizer and drain, including deferred work."))
    for k, title in enumerate(("Host to device", "Global validity check", "Forward", "Backward")):
        x, y = 34+(k%2)*575, 135+(k//2)*177
        _rect(ax, x, y, 557, 163, PALE)
        _text(ax, x+15, y+22, title+"   /   ms", 11.8, INK, True)
        _headers(ax, y+22, ((376+x, "Time"), (482+x, "Native − local")), 9)
        vals = [r["components"][mode][k] for r in data["seeds"].values() for mode in ("native", "local")]
        for j, seed in enumerate(SEEDS):
            c = data["seeds"][seed]["components"]
            cy = y+61+55*j
            _text(ax, x+16, cy+9, seed, 10.3, INK, True)
            for m, (mode, label, col) in enumerate((("native", "Native", BLUE), ("local", "Local", TEAL))):
                v = c[mode][k]
                _text(ax, x+53, cy+20*m, label, 9.4, col, True)
                _bar(ax, x+116, cy+20*m, 211, v, max(vals), col)
                _mid(ax, x+376, cy+20*m, _num(v, 4), 9.4, INK)
            _mid(ax, x+483, cy+9, _num(c["native"][k] - c["local"][k], 4), 10.2, INK, True)
    _text(ax, 34, 512, f"Separate paired updates    /    Native B1 and {NAMES[data['candidate']]}",
          12, INK, True)
    _text(ax, 1166, 512, "Median of 6 per seed   ·   ms per update", 10, GRAY, True, "right")
    _headers(ax, 552, ((115, "Seed"), (330, "Native wait"), (570, "Trial wait"), (820, "Native tail"), (1052, "Trial tail")))
    for j, seed in enumerate(SEEDS):
        y = 591+j*49
        _line(ax, 34, y-23, 1166, y-23)
        _mid(ax, 115, y, seed, 11, INK, True)
        for x, part, field in ((330, "native", "wait_ms"), (570, "candidate", "wait_ms"),
                               (820, "native", "tail_ms"), (1052, "candidate", "tail_ms")):
            value = median(p[part][field] for p in data["seeds"][seed]["pairs"])
            _mid(ax, x, y, _num(value, 5), 11, BLUE if part == "native" else TEAL, True)
    return fig


def _screen_rows(data):
    for seed in SEEDS:
        for k in NAMES:
            if k in data["seeds"][seed]["screen"]:
                yield seed, NAMES[k], data["seeds"][seed]["screen"][k]


def _sensors(data, paired):
    if paired:
        rows = [(seed, f"{i}   {label}", p[key]) for seed, i, p in _pairs(data)
                for label, key in (("Native", "native"), ("Trial", "candidate"))]
        desc = f"Trial = {NAMES[data['candidate']]}. Six pairs per seed. Each row covers one 256-example update across four chips."
        title = "Chip readings across the six paired windows"
    else:
        rows = list(_screen_rows(data))
        desc = f"{len(rows)} screen updates across both seeds. Each cell gives one chip’s reading. Darker shades indicate higher values on a 0–100% scale."
        title = "Chip readings during the input screen"
    fig, ax = _page(5 if paired else 4, title, desc,
        ("Sampled HBM occupancy is a lower bound on the window maximum. Short excursions can fall between samples. A dash means unavailable.",
         "Duty and displayed TensorCore are monitor medians. Display fallbacks are possible. These percentages cannot establish model FLOP utilization."))
    _headers(ax, 168, ((58, "Seed"), (132, "Pair / path" if paired else "Screen path")))
    for col, label in enumerate(("Sampled HBM max (%)", "Duty median (%)", "TensorCore median (%)")):
        cx = 216+321*col
        _mid(ax, cx+150, 140, label, 11, (BLUE, TEAL, PLUM)[col], True)
        _headers(ax, 168, [(cx+37.5+75*i, f"Chip {i}") for i in range(4)], 9)
    pitch = 483/len(rows)
    for j, (seed, label, m) in enumerate(rows):
        y = 185+(j+.5)*pitch
        new_seed = not j or seed != rows[j-1][0]
        if new_seed or (paired and not j % 2):
            _line(ax, 34, y-pitch/2, 1166, y-pitch/2, GRAY if new_seed else LINE)
        if new_seed:
            _mid(ax, 58, y, seed, 10.2, INK, True)
        trial = label.endswith("Trial") if paired else label == NAMES[data["candidate"]]
        _text(ax, 88, y, label, 9.5, TEAL if trial else INK, trial)
        for k, key in enumerate(SENSORS):
            for chip in range(4):
                x = 216 + 321*k + 75*chip
                if m[key] is None:
                    _mid(ax, x+37.5, y, "—", 9, GRAY)
                    continue
                v = m[key][chip]
                fill = mpl.colors.to_rgba((BLUE, TEAL, PLUM)[k], .045+.38*v/100)
                _rect(ax, x+1, y-pitch/2+1.3, 73, pitch-2.6, fill)
                _mid(ax, x+37.5, y, _num(v), 9.2)
    return fig


def _gradients(data):
    rows = list(_screen_rows(data))
    fig, ax = _page(6, "Clipping and optimizer drift in the screen",
        f"{len(rows)} updates. Gradient bars share a zero baseline. The clip threshold is 1. Update L2 is the norm of the AdamW parameter displacement.",
        ("Drift is 100 × the L2 difference between updates divided by native update L2. Sites count changed positions in 256 × 72 ordered training slots.",
         "Token changes compare teacher-forced argmax values on supervised tokens. Exact also checks gradients, weights, moments, sites and log probabilities."))
    _headers(ax, 143, ((341, "Gradient L2"), (564, "Update"), (681, "Drift"), (800, "Sites changed"),
                       (952, "Tokens changed"), (1110, "Exact")))
    _headers(ax, 168, ((55, "Seed"), (131, "Screen path"), (285, "Pre-clip"), (439, "Post-clip"),
                       (564, "L2"), (681, "% of native"), (800, "/ 18,432"), (952, "/ supervised"), (1110, "checks")), 9.2)
    high = max(m[k] for _, _, m in rows for k in ("grad", "clip"))
    pitch = 480/len(rows)
    for j, (seed, path, m) in enumerate(rows):
        y = 187+(j+.5)*pitch
        if j % 2 == 0:
            _rect(ax, 34, y-pitch/2, 1132, pitch, PALE)
        if not j or seed != rows[j-1][0]:
            _line(ax, 34, y-pitch/2, 1166, y-pitch/2, GRAY)
        _mid(ax, 55, y, seed, 9.7, GRAY)
        _text(ax, 88, y, path, 9.5, INK, path == NAMES[data["candidate"]])
        for x, key, col in ((218, "grad", BLUE), (373, "clip", TEAL)):
            _bar(ax, x, y, 61, m[key], high, col, 7)
            _text(ax, x+128, y, _num(m[key]), 9.3, col, True, "right")
        _mid(ax, 564, y, _num(m["delta"], 4), 9.5)
        _mid(ax, 681, y, _num(m["rel"]*100), 9.6, AMBER if m["rel"] else GRAY)
        _mid(ax, 800, y, f"{m['train_sites']:,}", 9.6)
        _mid(ax, 952, y, f"{m['greedy']:,} / {m['tokens']:,}", 9.5)
        _mid(ax, 1110, y, "Yes" if m["exact"] else "No", 9.7, TEAL if m["exact"] else AMBER, True)
    return fig


def _parity(data):
    fig, ax = _page(7, f"Paired update checks for {NAMES[data['candidate']]}",
        "Read each arrow from native B1 to the trial. Drift compares AdamW displacements from the same restored state, relative to native update L2.",
        ("Each pair uses 256 matched examples. Site changes count ordered training slots. Token changes use teacher-forced argmax on reference tokens.",
         "Exact checks also include optimizer moments and supervised log probabilities. Matching rounded norms alone cannot establish equality."))
    _headers(ax, 142, ((240, "Pre-clip L2"), (431, "Post-clip L2"), (626, "Update L2"), (779, "Drift"),
                       (876, "Sites"), (1014, "Tokens"), (1134, "Exact")))
    _headers(ax, 168, ((55, "Seed"), (111, "Pair"), (240, "Native → trial"), (431, "Native → trial"),
                       (626, "Native → trial"), (779, "%"), (876, "/ 18,432"), (1014, "/ supervised"), (1134, "checks")), 9)
    for j, (seed, i, pair) in enumerate(_pairs(data)):
        y = 202+32*j
        if i % 2:
            _rect(ax, 34, y-16, 1132, 32, PALE)
        if i == 1:
            _line(ax, 34, y-16, 1166, y-16, GRAY)
        a, b = pair["native"], pair["candidate"]
        _mid(ax, 55, y, seed, 10, GRAY, True)
        _mid(ax, 111, y, str(i), 10)
        for x, key in ((240, "grad"), (431, "clip"), (626, "delta")):
            _mid(ax, x, y, _num(a[key], 4)+"  →  "+_num(b[key], 4), 9.3)
        _mid(ax, 779, y, _num(b["rel"]*100), 9.5, AMBER if b["rel"] else GRAY)
        _mid(ax, 876, y, f"{b['train_sites']:,}", 9.5)
        _mid(ax, 1014, y, f"{b['greedy']:,} / {b['tokens']:,}", 9.3)
        _mid(ax, 1134, y, "Yes" if b["exact"] else "No", 10, TEAL if b["exact"] else AMBER, True)
    for j, seed in enumerate(SEEDS):
        rows = [p["candidate"] for p in data["seeds"][seed]["pairs"]]
        x = 34+j*574
        _rect(ax, x, 590, 558, 76, PALE)
        _text(ax, x+13, 628, f"Seed {seed}", 11.5, INK, True)
        for dx, title, key, total in ((188, "Changed sites", "train_sites", SLOTS*6),
                                      (360, "Changed tokens", "greedy", sum(r["tokens"] for r in rows)),
                                      (495, "Exact pairs", "exact", 6)):
            _mid(ax, x+dx, 612, title, 9.7, GRAY, True)
            _mid(ax, x+dx, 642, f"{sum(r[key] for r in rows):,} / {total:,}", 10.5, INK, True)
    return fig


PAGES = (("01-pairs.png", _timing), ("02-screen.png", _screen), ("03-components.png", _components),
         ("04-screen-chips.png", lambda d: _sensors(d, False)),
         ("05-paired-chips.png", lambda d: _sensors(d, True)),
         ("06-gradients.png", _gradients), ("07-parity.png", _parity))


def _check_labels(fig):
    fig.canvas.draw()
    renderer, seen = fig.canvas.get_renderer(), []
    for label in fig.axes[0].texts:
        box = label.get_window_extent(renderer)
        if not (fig.bbox.contains(*box.min) and fig.bbox.contains(*box.max)):
            raise ValueError("Clipped plot label")
        for other, text in seen:
            if box.overlaps(other):
                raise ValueError(f"Overlapping plot labels {text!r} and {label.get_text()!r}")
        seen.append((box, label.get_text()))


def render(data: dict, output: Path):
    """Validate the closed input schema and create the full gallery in a fresh folder."""
    _validate(data)
    if not str(output).strip():
        raise ValueError("Empty output")
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError("Use a fresh gallery directory")
    metadata = {"Creator": "TextAware", "Title": "TextAware training steps", "CreationDate": None, "ModDate": None}
    assets, pdf = {}, BytesIO()
    defaults = {k: v for k, v in mpl.rcParamsDefault.items() if k != "backend"}
    defaults.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "text.usetex": False})
    with mpl.rc_context(defaults), PdfPages(pdf, metadata=metadata) as book:
        for name, draw in PAGES:
            fig = draw(data)
            _check_labels(fig)
            buf = BytesIO()
            fig.savefig(buf, format="png", dpi=120, metadata={"Software": "TextAware"})
            assets[name] = buf.getvalue()
            book.savefig(fig)
            fig.clear()
    assets["steps.pdf"] = pdf.getvalue()
    output.mkdir(parents=True, exist_ok=False)
    for name, content in assets.items():
        with (output/name).open("xb") as stream:
            stream.write(content)


def _unique(items):
    obj = dict(items)
    _require(len(items) == len(obj))
    return obj


def _path(value):
    if not value.strip():
        raise argparse.ArgumentTypeError("Expected a nonempty path")
    return Path(value)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("json", type=_path)
    parser.add_argument("--output", type=_path, required=True)
    args = parser.parse_args(argv)
    with args.json.open("rb") as stream:
        blob = stream.read(262145)
    _require(len(blob) <= 262144)
    render(json.loads(blob, object_pairs_hook=_unique), args.output)


if __name__ == "__main__":
    main()
