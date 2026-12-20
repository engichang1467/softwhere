"""Render the PR55 timing audit from aggregate millisecond records only.

render(data, out) expects two seed keys ('42', '43') with seven jobs each.
Every job supplies four simultaneous ranks, each with five steps in marker
order #3..#7. The adapter has already clipped and merged spans on aligned
clocks. No event, timestamp, identifier, profile path or model input is read.

Coverage is time on a named trace line inside a synchronized host annotation.
The XLA Modules and Sparse Core Modules lines form one union. Their overlap
with TensorCore XLA Ops counts once in the four-part partition. A gap is any
contiguous time outside the XLA Ops union, including leading and trailing
time. Neither gaps nor coverage establish device idleness or utilization.

The scheduled marker contrast is #7 minus the median of #3..#6 on each
rank separately, then the median and extrema of those four differences.
The unprofiled contrast is provided as a median of matched block changes,
including the survival audit where applicable. The two clocks stay separate.
"""

import math
from numbers import Integral, Real
from statistics import median

import plates as p


_SEEDS = ("42", "43")
_FITS = (("control", "Task only"), ("exchange", "Frozen exchange"),
         ("replay", "Frozen replay"), ("live_exchange", "Live exchange"),
         ("live_replay", "Live replay"))
_JOBS = _FITS + (("smoke", "Smoke"), ("targets", "Targets"))
_PARTS = ("ops_in_modules", "ops_only", "modules_no_ops", "neither")
_COLORS = (p.NAVY, p.PINE, p.OCHRE, "#AABACA")
_THRESHOLD = 1_000_000


def _need(ok, msg):
    if not ok:
        raise ValueError(msg)


def _real(v, signed=False):
    _need(isinstance(v, Real) and not isinstance(v, bool) and math.isfinite(v)
          and (signed or v >= 0), "Invalid numeric aggregate")
    return float(v)


def _count(v):
    _need(isinstance(v, Integral) and not isinstance(v, bool) and v >= 0, "Invalid count")
    return int(v)


def _equal(a, b):
    _need(math.isclose(a, b, rel_tol=1e-13, abs_tol=1e-9), "Inconsistent coverage partition")


def _step(c, events):
    duration, ops, modules, longest = (_real(c[k]) for k in ("duration", "ops", "modules_union", "longest_gap"))
    shared, ops_only, module_only, neither = (_real(c[k]) for k in _PARTS)
    count = _count(c["op_spans"])
    _need(duration > 0 and count <= events and (count > 0) == (ops > 0), "Invalid marker or XLA Ops count")
    _equal(shared+ops_only, ops)
    _equal(shared+module_only, modules)
    _equal(math.fsum((shared, ops_only, module_only, neither)), duration)
    # With k raw spans there are at most k+1 uncovered intervals.
    outside = module_only+neither
    _need(longest <= outside + 1e-9 and outside <= (count+1)*longest + 1e-9
          and (outside > 0) == (longest > 0), "Impossible longest gap")


def _validate(data):
    try:
        _need(set(data) == set(_SEEDS), "Expected both seeds")
        matched = set()
        for s in _SEEDS:
            for arm, _ in _JOBS:
                job = data[s][arm]
                _need(len(job["ranks"]) == 4, "Expected four ranks")
                for rank in job["ranks"]:
                    events = _count(rank["events"])
                    _need(len(rank["steps"]) == 5 and events >= 5, "Expected five markers per trace")
                    for cell in rank["steps"]:
                        _step(cell, events)
                    _need(_real(rank["duty"]) <= 100 and _real(rank["capacity"]) > 0
                          and _real(rank["peak"]) <= rank["capacity"], "Invalid profile metadata")
                    for key in ("roofline", "hbm_bw"):
                        _real(rank[key])
                warm = job["unprofiled"]
                if arm in ("smoke", "targets"):
                    _need(warm is None, "Auxiliary jobs are outside the fit timing comparison")
                else:
                    _need(0 < _count(warm["count"]) <= 70 and _real(warm["regular"]) > 0
                          and _real(warm["scheduled"]) > 0, "Invalid matched timing support")
                    _real(warm["delta"], signed=True)
                    matched.add(int(warm["count"]))
        _need(len(matched) == 1, "Mismatched clean window counts")
    except (TypeError, KeyError, IndexError, OverflowError) as exc:
        raise ValueError("Incomplete PR55 profile summary") from exc


def _rows(data):
    for j, (key, name) in enumerate(_FITS):
        for q, seed in enumerate(_SEEDS):
            yield 2*j+q, name, seed, data[seed][key]


def _value(c, key):
    return c["modules_no_ops"]+c["neither"] if key == "outside" else c[key]


def _deltas(job, key):
    return [_value(r["steps"][4], key)-median(_value(c, key) for c in r["steps"][:4])
            for r in job["ranks"]]


def _shares(job, scheduled):
    """Equal weight for each rank and marker, irrespective of duration."""
    cells = [c for r in job["ranks"] for c in (r["steps"][4:] if scheduled else r["steps"][:4])]
    return tuple(math.fsum(100*(c[k]/c["duration"]) for c in cells)/len(cells) for k in _PARTS)


def _fmt(x, signed=False):
    if x == 0:
        return "0"
    a = abs(x)
    sign = "−" if x < 0 else "+" if signed else ""
    if a < .01 or a >= 100_000:
        value = f"{a:.1e}".replace("e-0", "e-").replace("e+0", "e+").replace("-", "−")
    else:
        value = f"{a:.2f}" if a < 100 else f"{a:.1f}"
    return sign+value


def _bounds(values):
    return f"[{_fmt(min(values))}, {_fmt(max(values))}]"


def _page(i, section, title, deck, read, a, b):
    return p.page(read, title, deck, section, i, len(_PAGES), (a, b),
                  series="K72   /   SAVED TRACES   ·   POST HOC")


def _box(f, x, y, w, h, color, alpha=1.):
    f.add_artist(p.Rectangle((x, y), w, h, facecolor=color, edgecolor="none",
                             transform=f.transFigure, alpha=alpha, zorder=-2))


def _left(f, i, name, s, y, dy):
    if i % 2 == 0:
        p.note(f, .05, y-dy/2, name, 11, p.INK, True)
    p.note(f, .177, y, s, 10.7, p.MUTED, True, "center")


def _head(f, y):
    p.note(f, .05, y, "Fit", 10.5, p.MUTED, True)
    p.note(f, .177, y, "Seed", 10.5, p.MUTED, True, "center")


def _axis(f, x, bottom, w, top, peak, signed=False):
    ax = p.panel(f, x, bottom, w, top-bottom)
    ax.set_facecolor("none")
    limit = peak or 1.
    ax.set(xlim=((-1.09 if signed else -.045)*limit, 1.09*limit), ylim=(bottom, top), yticks=[])
    ticks = [-limit, 0, limit] if signed else [0, limit/2, limit]
    ax.set_xticks(ticks, [_fmt(t) for t in ticks], fontsize=8.9)
    ax.axvline(0, color=p.MUTED, lw=.8, zorder=0)
    return ax


def _windows(data):
    f = _page(1, "Host markers", "Five synchronized windows in each fit profile",
              "Milliseconds from input fetch through device synchronization. Each cell shows the four-rank median and [minimum, maximum].",
              "Marker #7 is the scheduled credit step in the four pair arms. Task only has the same input position without pair loss.",
              "After evaluation, each profile restarts at the initial weights. An unmarked primer at index 0 precedes three warmups. Live profiles omit the survival audit.",
              "Ranks run together. Darker means longer on one scale. Frozen uses initial pair labels. Live recomputes decisions at the current head.")
    _head(f, .710)
    xs = [.275+.149*k for k in range(5)]
    for k, x in enumerate(xs):
        color = p.NAVY if k < 4 else p.PINE
        p.note(f, x, .747, f"Marker #{k+3}", 12.3, color, True, "center")
        p.note(f, x, .71, f"Input index {k+4}", 10.8, p.MUTED, False, "center")
    peak = max(median(r["steps"][k]["duration"] for r in job["ranks"])
               for _, _, _, job in _rows(data) for k in range(5))
    dy = .0493
    for i, name, s, job in _rows(data):
        y = .657-dy*i
        _left(f, i, name, s, y, dy)
        if i and i % 2 == 0:
            p.rule(f, .05, .195, y+dy/2)
        for k, x in enumerate(xs):
            spans = [r["steps"][k]["duration"] for r in job["ranks"]]
            mid = median(spans)
            _box(f, x-.072, y-.0227, .144, .0454, p.NAVY, .035+.23*math.sqrt(mid/peak))
            p.note(f, x, y+.0094, _fmt(mid), 11.1, p.INK, True, "center")
            p.note(f, x, y-.0105, _bounds(spans), 9.2, p.INK, False, "center")
    return f


def _pct(x):
    if 0 < x < .05:
        return "<0.1"
    if 99.95 <= x < 100-1e-10:
        return ">99.9"
    return f"{x:.1f}"


def _coverage(data):
    f = _page(2, "Line coverage", "Where do the recorded spans overlap?",
              "Mean percentage of each host marker. Each window has equal weight across the four ranks, with 16 windows for #3–6 and four for #7.",
              "The four shares partition time. The two line totals can overlap. XLA Ops coverage does not measure hardware duty.",
              "Ops means the TensorCore XLA Ops line. Modules combine XLA Modules and Sparse Core Modules by interval union. Each span is clipped to its marker.",
              "Neither means no recorded span on those lines. Other work can run during that time. Rounding may affect displayed sums.")
    labels = ("Both", "Ops only", "Modules only", "Neither")
    p.legend(f, list(zip(labels, (*_COLORS[:3], p.MUTED))), spacing=.118)
    p.note(f, .715, .735, "Partition, %", 11.3, p.INK, True, "center")
    p.note(f, .891, .735, "Line totals, %", 11.3, p.INK, True, "center")
    p.rule(f, .585, .827, .71)
    p.rule(f, .842, .948, .71)
    xs = (.596, .660, .727, .797, .858, .927)
    _head(f, .683)
    p.note(f, .229, .683, "Marker", 10.3, p.MUTED, True, "center")
    p.note(f, .405, .683, "Share of marker duration", 10.3, p.MUTED, True, "center")
    for x, label in zip(xs, ("Both", "Ops only", "Mod only", "Neither", "Ops", "Modules")):
        p.note(f, x, .683, label, 9.9, p.MUTED, True, "center")
    dy = .047
    for i, name, s, job in _rows(data):
        y = .636-i*dy
        _left(f, i, name, s, y, dy)
        if i and i % 2 == 0:
            p.rule(f, .05, .948, y+dy/2)
        for q, title in enumerate(("#3–6", "#7")):
            yy = y+.0106-.0212*q
            p.note(f, .229, yy, title, 9.8, p.INK, bool(q), "center")
            parts = _shares(job, q)
            x = .267
            for val, color in zip(parts, _COLORS):
                w = .284*val/100
                _box(f, x, yy-.0075, w, .015, color)
                x += w
            vals = (*parts, parts[0]+parts[1], parts[0]+parts[2])
            for j, (x, v) in enumerate(zip(xs, vals)):
                p.note(f, x, yy, _pct(v), 9.9, p.INK if j < 4 else p.NAVY, bool(q), "center")
    return f


def _contrast(data):
    f = _page(3, "Within ranks", "What changes at the scheduled position?",
              "Marker #7 minus the median of #3–6 on the same rank. Positive means longer. Each line spans the rank range in milliseconds.",
              "Points show the median across four ranks. Each quantity has its own median, so the last two need not add to the first.",
              "Uncovered time is the part of a host marker outside the recorded XLA Ops union. It can include modules, input, transfers or synchronization.",
              "There is one scheduled position per profile. The task-only row provides timing context for the same position. These are descriptive differences.")
    columns = (("duration", "Host marker"), ("ops", "XLA Ops covered"), ("outside", "Without XLA Ops"))
    peak = max(abs(v) for _, _, _, job in _rows(data) for key, _ in columns for v in _deltas(job, key))
    _head(f, .697)
    for j, (key, title) in enumerate(columns):
        x = .211+.249*j
        p.note(f, x+.115, .736, title+"  ·  ms", 12.2, p.INK, True, "center")
        p.rule(f, x, x+.235, .71)
        p.note(f, x+.052, .683, "Rank range", 10.1, p.MUTED, True, "center")
        p.note(f, x+.177, .683, "Median  [min, max]", 10.1, p.MUTED, True, "center")
        ax = _axis(f, x, .216, .109, .656, peak, signed=True)
        for i, name, s, job in _rows(data):
            dy, y = .0433, .626-.0433*i
            if not j:
                _left(f, i, name, s, y, dy)
                if i % 2 == 0:
                    _box(f, .046, y-dy*.49, .907, dy*.98, p.LIGHT, .66)
            ds = _deltas(job, key)
            color = (p.INK, p.NAVY, p.OCHRE)[j]
            ax.hlines(y, min(ds), max(ds), lw=2, color=color)
            ax.scatter(median(ds), y, color=color, s=46, edgecolor=p.PAPER, lw=.65, zorder=3)
            p.note(f, x+.177, y+.009, _fmt(median(ds), True), 10.5, color, True, "center")
            p.note(f, x+.177, y-.010, _bounds(ds), 9.2, p.INK, False, "center")
    return f


def _gap_stats(job):
    prior, now, outside, counts = [], [], [], []
    for rank in job["ranks"]:
        steps = rank["steps"]
        prior.append(median(c["longest_gap"] for c in steps[:4]))
        now.append(steps[4]["longest_gap"])
        outside.append(_value(steps[4], "outside"))
        counts.append(steps[4]["op_spans"])
    return median(prior), median(now), min(now), max(now), median(outside), median(counts)


def _gaps(data):
    f = _page(4, "Uncovered intervals", "How long is the largest gap on the XLA Ops line?",
              "Gaps include the edges of each synchronized marker. A continuous gap can be shorter than the total time outside XLA Ops.",
              "A gap can contain work on other lines. Its duration alone cannot establish a stall or a recoverable saving.",
              "For each rank, take the longest gap per marker. Prior is the median for #3–6. Dots show medians across ranks. The gray line spans the #7 range.",
              "The last columns give rank medians for total uncovered time and raw XLA Ops spans intersecting #7. Overlapping spans count separately here.")
    p.legend(f, [("Prior", p.NAVY), ("Marker #7", p.PINE)], spacing=.107)
    p.note(f, .551, .732, "Longest gap, ms", 11.5, p.INK, True, "center")
    p.note(f, .858, .732, "Marker #7", 11.5, p.INK, True, "center")
    p.rule(f, .265, .759, .71)
    p.rule(f, .78, .948, .71)
    _head(f, .68)
    for x, label in ((.331, "Rank medians"), (.497, "Prior"), (.57, "#7"),
                     (.687, "#7 [min, max]"), (.822, "Outside, ms"), (.915, "Spans")):
        p.note(f, x, .68, label, 10.4, p.MUTED, True, "center")
    rows = [(i, name, s, _gap_stats(job)) for i, name, s, job in _rows(data)]
    peak = max(max(v[0], v[3]) for _, _, _, v in rows)
    ax = _axis(f, .21, .223, .24, .655, peak)
    for i, name, s, (prior, now, lo, hi, outside, spans) in rows:
        dy, y = .042, .626-.042*i
        _left(f, i, name, s, y, dy)
        if i % 2 == 0:
            _box(f, .046, y-dy*.49, .905, dy*.98, p.LIGHT, .65)
        ax.hlines(y-.006, lo, hi, lw=2.8, color="#93A4B4")
        ax.plot((prior, now), (y+.006, y-.006), color=p.MUTED, lw=1)
        for q, (x, v) in enumerate(((.497, prior), (.57, now))):
            ax.scatter(v, y+.006-.012*q, s=45, marker=("o", "D")[q], color=p.COLORS[q],
                       edgecolor=p.PAPER, lw=.7, zorder=3)
            p.note(f, x, y, _fmt(v), 10.5, p.COLORS[q], True, "center")
        p.note(f, .687, y, _bounds((lo, hi)), 10.2, p.INK, False, "center")
        p.note(f, .822, y, _fmt(outside), 10.7, p.INK, True, "center")
        p.note(f, .915, y, f"{spans:,.1f}".removesuffix(".0"), 10.3, p.INK, False, "center")
    return f


def _training(data):
    f = _page(5, "Unprofiled training", "Scheduled steps during the original training runs",
              "Warm rank-zero times in milliseconds, from input fetch through synchronization. A positive difference means the scheduled slot took longer.",
              "Compute the scheduled time minus the prior four-step median inside each block, then take the median of those differences.",
              "The paired median may differ from the difference of medians. The first window, checkpoint crossings and diagnostic windows are excluded.",
              "Live timings include the survival audit omitted in profiles. Task only uses matched positions without pair loss. The blocks share a training run.")
    p.legend(f, [("Prior four-step median", p.NAVY), ("Scheduled position", p.PINE)], spacing=.198)
    p.note(f, .813, .733, "Paired difference, ms", 11.6, p.INK, True, "center")
    p.rule(f, .051, .626, .71)
    p.rule(f, .653, .948, .71)
    _head(f, .678)
    for x, name in ((.231, "Blocks"), (.362, "Medians across blocks"), (.506, "Prior"), (.591, "Scheduled"),
                    (.763, "Scheduled − prior"), (.914, "Median")):
        p.note(f, x, .678, name, 10.3, p.MUTED, True, "center")
    rows = [(i, name, s, job["unprofiled"]) for i, name, s, job in _rows(data)]
    peak = max(max(t["regular"], t["scheduled"]) for _, _, _, t in rows)
    diff = max(abs(t["delta"]) for _, _, _, t in rows)
    durations = _axis(f, .274, .223, .181, .655, peak)
    changes = _axis(f, .653, .223, .219, .655, diff, signed=True)
    for i, name, s, t in rows:
        dy, y = .042, .626-.042*i
        _left(f, i, name, s, y, dy)
        if i and i % 2 == 0:
            p.rule(f, .05, .948, y+dy/2)
        p.note(f, .231, y, str(int(t["count"])), 10.6, p.MUTED, False, "center")
        durations.plot((t["regular"], t["scheduled"]), (y+.006, y-.006), lw=1.15, color=p.MUTED)
        for q, (key, x) in enumerate((("regular", .506), ("scheduled", .591))):
            durations.scatter(t[key], y+.006-.012*q, s=45, marker=("o", "D")[q], c=p.COLORS[q],
                              edgecolor=p.PAPER, lw=.7, zorder=3)
            p.note(f, x, y, _fmt(t[key]), 10.8, p.COLORS[q], True, "center")
        delta = t["delta"]
        color = p.RUST if delta > 0 else p.PINE if delta < 0 else p.MUTED
        changes.barh(y, delta, height=.021, color=color)
        p.note(f, .946, y, _fmt(delta, True), 11.1, color, True, "right")
    return f


def _inventory(data):
    f = _page(6, "Capture inventory", "Trace entries behind the timing summaries",
              "10 fits, 2 smoke checks and 2 target jobs. Four ranks per job give 56 traces and 280 active windows, including 200 fit windows.",
              "Review traces with at least one million entries. Shorter traces can also be incomplete.",
              "Cells count all trace entries in one capture. They include host records, metadata and device events. They do not count executed instructions.",
              "Smoke and target preparation provide context only. Both seeds use the same fit configurations in opposite orders. The original PR55 decision stands.")
    p.note(f, .05, .732, "One capture per rank", 12.4, p.INK, True)
    counts = [r["events"] for s in _SEEDS for k, _ in _JOBS for r in data[s][k]["ranks"]]
    flagged = sum(int(n >= _THRESHOLD) for n in counts)
    p.note(f, .948, .732, f"{flagged} of {len(counts)} traces at or above 1,000,000 entries",
           11.3, p.RUST if flagged else p.INK, True, "right")
    for j, s in enumerate(_SEEDS):
        left = .05+.465*j
        p.rule(f, left, left+.433, .701)
        p.note(f, left, .666, "Seed "+s, 12.3, p.INK, True)
        for q in range(4):
            p.note(f, left+.163+.077*q, .666, f"Rank {q}", 10.4, p.MUTED, True, "center")
        for i, (key, name) in enumerate(_JOBS):
            y = .609-.055*i-.052*(i >= 5)
            if i == 5:
                p.rule(f, left, left+.433, y+.076)
                p.note(f, left, y+.047, "Auxiliary captures", 10.3, p.MUTED, True)
            p.note(f, left, y, name, 10.8, p.INK, True)
            for q, rank in enumerate(data[s][key]["ranks"]):
                total = int(rank["events"])
                review = total >= _THRESHOLD
                x = left+.163+.077*q
                _box(f, x-.037, y-.024, .074, .048, p.RUST if review else p.NAVY,
                     .17 if review else .04+.14*total/max(counts))
                p.note(f, x, y, f"{total:,}", 10.3, p.RUST if review else p.INK, review, "center")
    return f


_PAGES = (("windows", _windows), ("coverage", _coverage), ("contrast", _contrast),
          ("gaps", _gaps), ("training", _training), ("inventory", _inventory))


def render(data, out):
    """Validate both seeds and emit six standalone PNGs plus profile-timing.pdf in a new directory."""
    _validate(data)
    with p.mpl.rc_context(), p.document(out, "profile-timing", "PR55 | Synchronized trace windows") as save:
        for i, (name, draw) in enumerate(_PAGES, 1):
            f = draw(data)
            try:
                save(f, f"x{i:02d}-{name}")
            finally:
                p.plt.close(f)
