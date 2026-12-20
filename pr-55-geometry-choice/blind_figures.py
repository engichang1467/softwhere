"""Post hoc PR55 figures for choosing one saved K72 fit by patch locations.

render(data, folder) takes the aggregate study for seeds "42" and "43".
Each reference has miou, crowded and covered. Each rule adds counts
in default arm order, ties and neutral_, delta_, ci_, adj_, range_ values
for miou and crowded. No per-image decisions or model inputs are needed.

Scores are percentages. Differences are rule minus reference in percentage
points. Neutral uses the ratios of expected pooled counts after shuffling
the rule's arm choices among images. Only its crowded recall can be rebuilt
from arm shares and aggregate hits. Pooled mIoU needs the underlying class
totals. Use the supplied paired linked-scene intervals and the separate
range over global tie orders. These summaries cannot establish performance
on new seeds, new scenes or deployed inference.
"""

import math
from numbers import Integral, Real

import plates as p


_SEEDS = ("42", "43")
_RULES = (("retain", "Retain"), ("medoid", "Medoid"), ("spread", "Spread"))
_ARMS = ("control", "exchange", "replay", "live_exchange", "live_replay")
_METRICS = (("miou", "Pooled mIoU"), ("crowded", "Crowded recall"))
_PALETTE = (p.MUTED, p.OCHRE, p.RUST, p.NAVY, p.PINE)
_N, _HITS = 2019, 8489
_TOL = 1e-8


def _need(ok, reason):
    if not ok:
        raise ValueError(reason)


def _count(x, cap):
    _need(isinstance(x, Integral) and not isinstance(x, bool) and 0 <= x <= cap, "Invalid aggregate count")
    return int(x)


def _pct(x, signed=False):
    _need(isinstance(x, Real) and not isinstance(x, bool) and math.isfinite(x)
          and (-100 if signed else 0) <= x <= 100, "Invalid percentage or point difference")
    return float(x)


def _pair(x):
    _need(isinstance(x, (tuple, list)) and len(x) == 2, "Expected two endpoints")
    a, b = (_pct(v, True) for v in x)
    _need(a <= b, "Descending endpoints")
    return a, b


def _score(raw):
    r = dict(miou=_pct(raw["miou"]), crowded=_pct(raw["crowded"]), covered=_count(raw["covered"], _HITS))
    _need(abs(r["crowded"]-100*r["covered"]/_HITS) <= _TOL, "Wrong crowded hit denominator")
    return r


def _rule(raw, refs):
    r = _score(raw)
    counts = raw["counts"]
    _need(isinstance(counts, (tuple, list)) and len(counts) == len(_ARMS), "Expected five arm counts")
    r["counts"] = counts = tuple(_count(v, _N) for v in counts)
    _need(sum(counts) == _N, "Incomplete choice frequencies")
    r["ties"] = _count(raw["ties"], _N)
    for m, _ in _METRICS:
        neutral, delta = "neutral_"+m, "delta_"+m
        r[neutral], r[delta] = _pct(raw[neutral]), _pct(raw[delta], True)
        _need(abs(r[m]-r[neutral]-r[delta]) <= _TOL, "Wrong sign or unit in rule minus mix")
        for prefix in ("ci_", "adj_", "range_"):
            r[prefix+m] = _pair(raw[prefix+m])
        lo, hi = r["ci_"+m]
        a, b = r["adj_"+m]
        _need(a <= lo+_TOL and b >= hi-_TOL, "Adjusted interval narrower than nominal")
        # A percentile interval may miss the estimate. The default order is
        # necessarily represented in the exhaustive, non-bootstrap range.
        left, right = r["range_"+m]
        _need(left-_TOL <= r[delta] <= right+_TOL, "Default contrast outside tie range")
        _need(r["ties"] or right-left <= _TOL, "Order sensitivity without tied choices")
    expected = sum(n*refs[k]["covered"] for n, k in zip(counts, _ARMS, strict=True))
    _need(abs(100*expected/(_N*_HITS)-r["neutral_crowded"]) <= _TOL, "Wrong frequency-matched recall")
    return r


def _validate(data):
    view = {}
    try:
        # The small rendering contract also accepts a full reporter payload.
        # If present, its metadata must agree with the fixed denominators and labels.
        _need(tuple(data.get("arms", _ARMS)) == _ARMS, "Wrong tie priority")
        for key, expected in dict(images=_N, components=_HITS, scenes=2010, crowded_images=810,
                                  draws=20000, bootstrap_seed=42, family=12, budget=72).items():
            if key in data:
                _need(_count(data[key], expected) == expected, "Changed study protocol")
        study = data["study"]
        _need(set(study) == set(_SEEDS), "Expected two seed summaries")
        for seed in _SEEDS:
            cell = study[seed]
            refs = {k: _score(cell["refs"][k]) for k in ("frozen", "grid", "lookwhere", *_ARMS)}
            rules = {k: _rule(cell["rules"][k], refs) for k, _ in _RULES}
            view[seed] = dict(refs=refs, rules=rules)
    except (AttributeError, KeyError, TypeError, OverflowError, IndexError) as exc:
        raise ValueError("Incomplete location study summary") from exc
    return view


def _pp(x):
    if not x:
        return "0"
    if abs(x) < .001:
        return f"{x:+.1e}".replace("e-0", "e-").replace("-", "−")
    return p.signed(x, 3)


def _interval(pair):
    return "[" + ", ".join(_pp(x) for x in pair) + "]"


def _page(i, topic, title, sub, key, a, b):
    return p.page(key, title, sub, topic, i, len(_PAGES), (a, b),
                  series="K72   /   LOCATION-ONLY CHOICES   ·   POST HOC")


def _box(f, x, y, w, h, color=p.LIGHT, alpha=1.):
    f.add_artist(p.Rectangle((x, y), w, h, transform=f.transFigure, facecolor=color,
                             edgecolor="none", alpha=alpha, zorder=-2))


def _axis(f, x, y, w, h, values):
    """Use an identical linear scale for all rows passed to this panel."""
    ax = p.panel(f, x, y, w, h)
    ax.set_facecolor("none")
    left, right = min(0., *values), max(0., *values)
    margin = .08*(right-left) or 1
    ax.set(xlim=(left-margin, right+margin), ylim=(y, y+h), xticks=[], yticks=[])
    ax.spines["bottom"].set_visible(False)
    return ax


def _rows(data):
    for key, name in _RULES:
        for i, seed in enumerate(_SEEDS):
            yield name, seed, p.COLORS[i], data[seed]["rules"][key]


def _outcomes(data):
    f = _page(1, "Fixed references", "How do the location rules compare with fixed choices?",
              "Each rule picks one of five saved outputs per image and seed on the same 2,019 images. No new fitting or inference.",
              "Check the same rule in both seeds for mIoU above grid and recall at most 0.50 pp below the untouched selector.",
              "Dots show differences from the untouched selector in percentage points (pp). Orange marks grid. Recall pools 8,489 components in 810 images.",
              "Retain is the main diagnostic. LookWhere D2 is a separate reference. Best fit is the highest single-fit value per metric, possibly from different fits.")
    # Match the horizontal scale across seeds within each metric.
    scales = {m: [v[m]-d["refs"]["frozen"][m] for d in data.values()
                  for v in (*d["refs"].values(), *d["rules"].values())] for m, _ in _METRICS}
    for i, seed in enumerate(_SEEDS):
        panel, y, ink = data[seed], .733-.284*i, p.COLORS[i]
        refs = panel["refs"]
        scores = [(label, panel["rules"][k]) for k, label in _RULES]
        best = {key: max(refs[k][key] for k in _ARMS) for key in ("miou", "crowded", "covered")}
        scores.extend((("LookWhere D2", refs["lookwhere"]), ("Best fit", best)))
        _box(f, .05, y-.021, .898, .042, ink, .075)
        p.note(f, .060, y, "Seed "+seed, 12.5, ink, True)
        p.note(f, .051, y-.051, "Choice", 10, p.MUTED, True)
        p.note(f, .551, y-.051, "Hits", 10, p.MUTED, True, "right")
        for j, (label, row) in enumerate(scores):
            yy = y-.088-.036*j
            p.note(f, .051, yy, label, 10.7, ink if j < 3 else p.MUTED, j < 3)
            p.note(f, .551, yy, f"{row['covered']:,}", 10.6, p.MUTED, False, "right")
        p.rule(f, .05, .948, y-.178)
        for j, (m, label) in enumerate(_METRICS):
            left, dx = ((.148, 0), (.56, .451))[j]
            initial, grid = refs["frozen"][m], refs["grid"][m]
            p.note(f, left, y, f"{label}    ·    Untouched {initial:.3f}%    ·    Grid {grid:.3f}%", 10.8, p.INK, True)
            for pos, sub in ((.202, "Score %"), (.408, "Δ untouched"), (.489, "Δ grid")):
                p.note(f, pos+dx, y-.051, sub, 10, p.MUTED, True, "right")
            p.note(f, .269+dx, y-.051, "Gap in pp", 10, p.MUTED, True, "center")
            diff = [r[m]-initial for _, r in scores]
            ax = _axis(f, .216+dx, y-.25, .106, .18, scales[m])
            ax.axvline(0, ls="--", lw=1.1, color=p.MUTED)
            ax.axvline(grid-initial, lw=1.8, color=p.OCHRE)
            for n, (_, row) in enumerate(scores):
                yy, value = y-.088-.036*n, row[m]
                color = ink if n < 3 else p.MUTED
                ax.plot([0, diff[n]], [yy, yy], color=color, alpha=.53, lw=2)
                ax.plot(diff[n], yy, "o", color=color, ms=5.8, mec=p.PAPER, mew=.6)
                for pos, text in ((.202, f"{value:.3f}"), (.408, _pp(diff[n])), (.489, _pp(value-grid))):
                    p.note(f, pos+dx, yy, text, 10.7, color, n < 3, "right")
    return f


def _mix(data):
    f = _page(2, "Frequency matching", "Does matching the choice to the image help?",
              "The mix uses ratios of expected pooled counts under a random shuffle of the rule’s chosen arms across images at fixed frequencies.",
              "A positive difference favors the location rule over its mix. Each dot is a difference in percentage points (pp).",
              "All 20,000 paired resamples draw 2,010 linked scenes. Each draw updates arm shares and uses classes with positive union on both sides.",
              "Thick lines show nominal 95% intervals. Thin lines apply Bonferroni across 12 contrasts. Dashed lines mark zero. These are post hoc comparisons.")
    rows = list(_rows(data))
    for j, (m, name) in enumerate(_METRICS):
        y = .736-.284*j
        p.note(f, .051, y, name, 13.5, p.INK, True)
        for x, label in ((.268, "Rule %"), (.342, "Mix %"), (.644, "Δ pp")):
            p.note(f, x, y, label, 10.7, p.MUTED, True, "right")
        for x, label in ((.454, "Rule − mix  ·  pp"), (.727, "95% interval"), (.876, "Adjusted interval")):
            p.note(f, x, y, label, 10.7, p.MUTED, True, "center")
        p.rule(f, .05, .948, y-.021)
        values = [v for _, _, _, r in rows for v in (*r["adj_"+m], r["delta_"+m])]
        ax = _axis(f, .354, y-.258, .202, .228, values)
        ax.axvline(0, ls="--", lw=1.1, color=p.MUTED)
        for i, (rule, seed, ink, r) in enumerate(rows):
            yy = y-.048-.038*i-.005*(i//2)
            if i%2 == 0:
                p.note(f, .051, yy-.019, rule, 11.5, p.INK, True)
                if i == 2:
                    _box(f, .05, yy-.058, .898, .078)
            p.note(f, .141, yy, "Seed "+seed, 10.4, ink, True)
            for x, key in ((.268, m), (.342, "neutral_"+m)):
                p.note(f, x, yy, f"{r[key]:.3f}", 10.6, p.INK, False, "right")
            delta = r["delta_"+m]
            p.note(f, .644, yy, _pp(delta), 10.7, ink, True, "right")
            for key, x, lw in (("adj_", .876, 1.35), ("ci_", .727, 4.1)):
                interval = r[key+m]
                p.note(f, x, yy, _interval(interval), 10.1, p.INK, False, "center")
                ax.plot(interval, (yy, yy), lw=lw, color=ink, solid_capstyle="butt")
            ax.plot(delta, yy, "o", ms=7, color=ink, mew=1.1, mec=p.PAPER)
    return f


def _allocation(data):
    f = _page(3, "Arm shares", "Which of the five saved fits does each rule choose?",
              "Each bar accounts for all 2,019 images in one seed. The five columns give choice shares in percent. Ties count images with multiple winners.",
              "The leftmost tied arm wins. E means exchange and R means replay. Frozen keeps initial preferences. Live updates them.",
              "Retain maximizes shared sites with the untouched selector. Medoid maximizes total site overlap with the other four candidates.",
              "Spread minimizes the sum of squared distances from all 1,369 grid locations to the nearest selected site. All candidates select 72 sites.")
    p.note(f, .051, .723, "Rule", 11, p.MUTED, True)
    p.note(f, .133, .723, "Seed", 10.5, p.MUTED, True, "center")
    p.note(f, .304, .723, "Share of images", 11, p.MUTED, True, "center")
    p.note(f, .918, .723, "Tied", 11, p.MUTED, True, "center")
    centers = [.494+.081*k for k in range(5)]
    for x, label, color in zip(centers, ("Task only", "Frozen E", "Frozen R", "Live E", "Live R"),
                               _PALETTE, strict=True):
        p.note(f, x, .723, label, 10.6, color, True, "center")
        p.rule(f, x-.031, x+.031, .695, color, 3)
    for i, (rule, seed, ink, r) in enumerate(_rows(data)):
        y = .646-.076*i-.019*(i//2)
        if i%2 == 0:
            if i:
                p.rule(f, .05, .948, y+.049)
            p.note(f, .051, y-.038, rule, 12, p.INK, True)
        p.note(f, .133, y, seed, 12, ink, True, "center")
        start = .159
        for x, n, color in zip(centers, r["counts"], _PALETTE, strict=True):
            width = .289*n/_N
            _box(f, start, y-.016, width, .032, color)
            start += width
            p.note(f, x, y+.011, f"{100*n/_N:.2f}%", 10.6, color, True, "center")
            p.note(f, x, y-.014, f"{n:,}", 9.6, p.MUTED, False, "center")
        tied = r["ties"]
        _box(f, .880, y-.026, .072, .052, p.VIOLET, .08)
        p.note(f, .916, y+.011, f"{100*tied/_N:.2f}%", 10.6, p.VIOLET, True, "center")
        p.note(f, .916, y-.014, f"{tied:,}", 9.6, p.MUTED, False, "center")
    return f


def _ties(data):
    f = _page(4, "Tie sensitivity", "How far can the result move when ties break differently?",
              "Each of 120 priority orders applies to all images. The mix follows each order’s arm shares. Dots mark the default order.",
              "The range measures sensitivity to tie priority. It carries no confidence level. No order was selected for performance.",
              "The dashed tick marks zero. A range spanning both signs means that changing priority can reverse which side scores higher.",
              "Choices vary by image and seed. The earlier label-assisted result shared one choice across seeds and linked images, so it cannot bound these rules.")
    rows = list(_rows(data))
    p.note(f, .051, .727, "Rule and seed", 11.5, p.MUTED, True)
    for i, (rule, seed, ink, _) in enumerate(rows):
        y = .628-.077*i-.013*(i//2)
        if i%2 == 0:
            if i:
                p.rule(f, .05, .948, y+.048)
            p.note(f, .051, y-.042, rule, 12, p.INK, True)
        p.note(f, .133, y, seed, 12, ink, True)
    for j, (m, label) in enumerate(_METRICS):
        x = .186+.392*j
        extent = max(abs(v) for _, _, _, r in rows for v in (*r["range_"+m], r["delta_"+m])) or 1
        p.note(f, x+.181, .743, label+"   ·   rule − mix (pp)", 12.5, p.INK, True, "center")
        centers = (x+.051, x+.181, x+.311)
        for center, title in zip(centers, ("Lowest", "Default", "Highest"), strict=True):
            p.note(f, center, .698, title, 10.4, p.MUTED, True, "center")
        ax = _axis(f, x, .19, .362, .487, (-extent, extent))
        for i, (_, _, ink, r) in enumerate(rows):
            y = .628-.077*i-.013*(i//2)
            a, b = r["range_"+m]
            v = r["delta_"+m]
            ax.axhline(y+.014, color=p.LINE, lw=1)
            ax.plot([0, 0], [y-.002, y+.033], ls="--", lw=1.15, color=p.MUTED)
            ax.plot([a, b], [y+.014]*2, "|-", lw=3.1, color=ink, mew=1.6, ms=10)
            ax.plot(v, y+.014, "o", color=ink, mec=p.PAPER, mew=1, ms=7.5)
            for center, val in zip(centers, (a, v, b), strict=True):
                main = center == centers[1]
                p.note(f, center, y-.017, _pp(val), 11, ink if main else p.MUTED, main, "center")
    return f


_PAGES = (("outcomes", _outcomes), ("mix", _mix), ("allocation", _allocation), ("ties", _ties))


def render(data, folder):
    """Create four checked PNGs and choice.pdf in a new directory. No input text is rendered."""
    view = _validate(data)
    with p.mpl.rc_context(), p.document(folder, "choice", "PR55 | Choices from K72 positions") as save:
        for i, (name, draw) in enumerate(_PAGES, 1):
            f = draw(view)
            try:
                save(f, f"b{i:02d}-{name}")
            finally:
                p.plt.close(f)
