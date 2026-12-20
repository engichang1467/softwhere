"""Offline PR55 map-order gallery. Only the aggregate rendering record is used.

render(data, out) writes five PNGs and map-order.pdf in a fresh directory.
Inputs come from the paired stored-score decomposition in order_protocol.md.
R and E denote the completed live replay and live exchange fits. Every gain
and loss uses E at the SAME execution order. Map identities are zero-based
internally and one-based in figures. All estimates and intervals are in pp
except explicit hit counts and endpoint recall percentages.

Supply bootstrap intervals computed after averaging within image. The gallery
never averages interval endpoints or treats permutations as independent draws.
The pure-head shifts use pooled counts only. All interpretation is post hoc.
"""

from itertools import permutations
import math
from numbers import Integral, Real

import plates as p


_SEEDS = ("42", "43")
_ORDERS = tuple("".join(str(x + 1) for x in order) for order in permutations(range(4)))
_SCOPES = ("native", "average")
_HEADS = ("e", "r")
_N = 8489
_WIDTH = .433


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _number(x):
    _require(isinstance(x, Real) and not isinstance(x, bool) and math.isfinite(x),
             "Expected finite numeric aggregate")
    return float(x)


def _count(x, limit):
    _require(isinstance(x, Integral) and not isinstance(x, bool) and 0 <= x <= limit,
             "Invalid component or population count")
    return int(x)


def _same(a, b):
    _require(math.isclose(a, b, abs_tol=1e-8, rel_tol=1e-10), "Inconsistent point decomposition")


def _ci(row, expected, limit=100):
    point, low, high = (_number(row[k]) for k in ("estimate", "low", "high"))
    _same(point, expected)
    # Percentile bounds need not contain the point estimate.
    _require(-limit-1e-8 <= low <= high <= limit+1e-8, "Invalid paired interval")
    return point, low, high


def _record(row):
    gain, loss = (_number(row[k]) for k in ("gain", "loss"))
    _require(max(abs(gain), abs(loss), abs(gain - loss)) <= 100+1e-8, "Invalid map contribution")
    return gain, loss, _ci(row["net"], gain - loss)


def _endpoints(orders, k):
    """Native, equal-order mean and shift from unrounded hit totals."""
    first = int(orders[0][k])
    total = sum(int(row[k]) for row in orders)
    return 100*first/_N, 100*total/(24*_N), 100*(24*first-total)/(24*_N)


def _check_seed(d):
    _require(_count(d["components"], _N) == _N and _count(d["images"], 810) == 810,
             "Wrong crowded development population")
    orders = d["orders"]
    _require(tuple(row["order"] for row in orders) == _ORDERS, "Expected 24 orders in lexicographic order")
    for row in orders:
        e, r, g, l = (_count(row[k], _N) for k in ("e", "r", "gained", "lost"))
        _require(r - e == g - l and l <= e and e + g <= _N, "Impossible counts at one execution order")

    e, r = (_endpoints(orders, k) for k in _HEADS)
    gain, loss = (_endpoints(orders, k) for k in ("gained", "lost"))
    expected = [y - x for x, y in zip(e, r)]
    _ci(d["gap"]["difference"], expected[2], limit=200)
    _require(len(d["maps"]) == 4, "Expected four map identities")
    for i, key in enumerate(_SCOPES):
        _ci(d["gap"][key], expected[i])
        rows = [_record(m[key]) for m in d["maps"]]
        _same(math.fsum(row[0] for row in rows), gain[i])
        _same(math.fsum(row[1] for row in rows), loss[i])
        _same(math.fsum(row[2][0] for row in rows), expected[i])
    for m in d["maps"]:
        _require(len(m["positions"]) == 4, "Expected four execution positions")
        pos = [_record(row) for row in m["positions"]]
        for j in (0, 1):
            _same(math.fsum(row[j] for row in pos) / 4, _record(m["average"])[j])


def _validated(data):
    try:
        _require(_count(data["draws"], 20_000) == 20_000 and set(data["seeds"]) == set(_SEEDS),
                 "Expected both seeds and the paired scene bootstrap")
        for seed in _SEEDS:
            _check_seed(data["seeds"][seed])
        return data["seeds"]
    except (KeyError, TypeError, OverflowError) as error:
        raise ValueError("Incomplete PR55 order aggregate") from error


def _pp(x, places=3):
    x = float(x)
    if x == 0:
        return "0"
    if abs(x) < 10 ** -places:
        return f"{x:+.1e}".replace("e-0", "e-").replace("-", "−")
    return p.signed(x, places)


def _interval(ci, places=3):
    return f"[{_pp(ci['low'], places)}, {_pp(ci['high'], places)}]"


def _peak(values):
    return max(abs(float(x)) for x in values) or 1.


def _box(f, x, y, w, h, color, alpha=1.):
    f.add_artist(p.Rectangle((x, y), w, h, facecolor=color, edgecolor="none",
                             alpha=alpha, transform=f.transFigure, zorder=-1))


def _shade(f, x, y, w, h, value, limit):
    color = p.PINE if value > 0 else p.RUST if value < 0 else p.MUTED
    _box(f, x, y, w, h, color, .065 + .18 * abs(value) / limit)
    return color


def _page(i, section, title, deck, reading, foot1, foot2):
    return p.page(reading, title, deck, section, i, len(_PAGES), (foot1, foot2),
                  series="K72   /   MAP ORDER   ·   POST HOC")


def _axis(f, left, bottom, width, height, limit):
    ax = p.panel(f, left, bottom, width, height)
    ax.set_facecolor("none")
    ax.set(xlim=(-1.08 * limit, 1.08 * limit), ylim=(bottom, bottom + height), yticks=[])
    ax.set_xticks([-limit, 0, limit], [_pp(-limit), "0", _pp(limit)], fontsize=9)
    ax.axvline(0, color=p.MUTED, lw=.9, zorder=0)
    return ax


def _mark(ax, y, ci, color, marker="o"):
    ax.hlines(y, ci["low"], ci["high"], lw=2.3, color=color)
    ax.scatter(ci["estimate"], y, s=65, c=color, marker=marker, edgecolor="white", lw=.85, zorder=3)


def _gaps(d):
    f = _page(1, "Paired estimates", "How map order changes the replay gap",
              "Crowded recall for live replay (R) minus live exchange (E)    /    8,489 components in 810 development images",
              "The native gap minus the mean gap equals the replay shift minus the exchange shift.",
              "Paired 95% intervals use 20,000 whole-scene draws across 2,010 scenes (PCG64 seed 42). Head shifts are point estimates only.",
              "Native uses 1234. The mean gives all 24 execution orders equal weight. Both seeds share images. The PR55 decision stands.")
    p.note(f, .05, .726, "Replay minus exchange", 14, p.INK, True)
    p.note(f, .39, .726, "Estimate [95% interval], pp", 10.8, p.MUTED, True)
    p.note(f, .623, .726, "Each head on its own", 14, p.INK, True)
    labels = (("native", "Native"), ("average", "Mean"), ("difference", "Native − mean"))
    peak = _peak(c[k] for s in _SEEDS for c in (d[s]["gap"][key] for key, _ in labels)
                 for k in ("estimate", "low", "high"))
    ax = _axis(f, .174, .255, .193, .433, peak)
    for i, (key, label) in enumerate(labels):
        y = .649 - .148 * i
        p.note(f, .05, y-.028, label, 11, p.INK, True)
        for j, s in enumerate(_SEEDS):
            yy, color = y - .056 * j, p.COLORS[j]
            ci = d[s]["gap"][key]
            p.note(f, .161, yy, s, 10.7, color, True, "right")
            _mark(ax, yy, ci, color)
            p.note(f, .39, yy, _pp(ci["estimate"]), 11, color, True)
            p.note(f, .461, yy, _interval(ci), 10.5)
        if i < 2:
            p.rule(f, .05, .598, y-.103, p.LIGHT)
    for j, s in enumerate(_SEEDS):
        y = .658 - .247 * j
        rows = d[s]["orders"]
        p.note(f, .623, y, "Seed " + s, 12.5, p.COLORS[j], True)
        for x, name in zip((.761, .849, .94), ("Native %", "Mean %", "Shift, pp")):
            p.note(f, x, y, name, 10.6, p.MUTED, True, "right")
        for i, key in enumerate(_HEADS):
            yy = y - .066 * (i + 1)
            native, mean, shift = _endpoints(rows, key)
            _box(f, .618, yy-.026, .33, .052, p.LIGHT if i == 0 else "#E6F3F0")
            p.note(f, .625, yy, key.upper(), 12, p.INK, True)
            for x, v in zip((.761, .849, .94), (f"{native:.3f}", f"{mean:.3f}", _pp(shift))):
                p.note(f, x, yy, v, 11.5, p.INK, x == .94, "right")
    p.note(f, .623, .201, "Shift = native minus mean, in percentage points.", 10.6, p.MUTED)
    return f


def _orders(d):
    f = _page(2, "All permutations", "The two fitted heads under every map order",
              "E and R count distinct component hits. Gap is 100 × (R − E) / 8,489 in percentage points. Green favors replay, red favors exchange.",
              "Read the digits left to right. Order 1234 is native. Each map picks 18 sites under shared distance-two suppression.",
              "Live exchange (E) and live replay (R) use the same images and execution order in each comparison. Shading shares a zero and scale.",
              "The 24 orders form the complete set of permutations. They are dependent comparisons on reused scenes, with no order selected for deployment.")
    peak = _peak(int(row["r"]) - int(row["e"]) for s in _SEEDS for row in d[s]["orders"])
    for half in range(2):
        x = .05 + .465 * half
        p.note(f, x+.002, .692, "Order", 11, p.MUTED, True)
        for j, s in enumerate(_SEEDS):
            left = x + .06 + .189 * j
            p.note(f, left+.09, .735, "Seed " + s, 12, p.COLORS[j], True, "center")
            for dx, name in zip((.042, .098, .177), ("E", "R", "Gap")):
                p.note(f, left+dx, .692, name, 10.6, p.MUTED, True, "right")
        for i in range(12):
            k = half * 12 + i
            y = .654 - .0337 * i
            if i % 6 == 0:
                p.rule(f, x, x+_WIDTH, y+.017, p.LINE, 1.3)
            if k == 0:
                _box(f, x-.001, y-.015, .055, .03, p.NAVY)
            p.note(f, x+.026, y, _ORDERS[k], 11.1, p.PAPER if k == 0 else p.INK, True, "center")
            for j, s in enumerate(_SEEDS):
                left = x + .06 + .189 * j
                row = d[s]["orders"][k]
                gap = int(row["r"]) - int(row["e"])
                for dx, key in ((.042, "e"), (.098, "r")):
                    p.note(f, left+dx, y, f"{row[key]:,}", 10.9, p.INK, k == 0, "right")
                color = _shade(f, left+.108, y-.015, .075, .03, gap, peak)
                p.note(f, left+.177, y, _pp(100*gap/_N), 10.8, color, True, "right")
    for j, s in enumerate(_SEEDS):
        deltas = [int(row["r"]) - int(row["e"]) for row in d[s]["orders"]]
        counts = (sum(v > 0 for v in deltas), deltas.count(0), sum(v < 0 for v in deltas))
        x = .05 + .465*j
        p.rule(f, x, x+_WIDTH, .25)
        p.note(f, x, .208, "Seed " + s, 11.7, p.COLORS[j], True)
        for i, (name, color) in enumerate(zip(("positive", "zero", "negative"), (p.PINE, p.MUTED, p.RUST))):
            p.note(f, x+.105+.115*i, .208, f"{counts[i]} {name}", 11.4, color, True)
    return f


def _maps(d):
    f = _page(3, "Map contributions", "Replacing one map at a time",
              "Signed Shapley contributions to crowded recall    /    live replay (R) minus live exchange (E)    /    paired 95% intervals in pp",
              "For a fixed execution order, the four contributions sum to the gap. Their averages sum to the mean gap.",
              "Starting with E, replace outputs with R in all 24 insertion sequences. Average each map’s marginal change over those sequences.",
              "Insertion sequence and suppression order vary independently. Mixed scores may be outside the training distribution.")
    p.legend(f, [("Native 1234", p.NAVY), ("Mean of 24 orders", p.PINE)], spacing=.165)
    p.note(f, .947, .733, "Positive values increase the replay gap.", 11, p.MUTED, False, "right")
    peak = _peak(m[scope]["net"][k] for s in _SEEDS for m in d[s]["maps"]
                 for scope in _SCOPES for k in ("low", "high", "estimate"))
    for j, s in enumerate(_SEEDS):
        left = .05 + .465*j
        p.note(f, left, .668, "Seed " + s, 13, p.INK, True)
        p.note(f, left+_WIDTH, .668, "Estimate [95% interval]", 10.9, p.MUTED, True, "right")
        ax = _axis(f, left+.056, .25, .162, .383, peak)
        for i, m in enumerate(d[s]["maps"]):
            y = .586 - .096*i
            p.note(f, left, y, f"Map {i+1}", 11.2, p.INK, True)
            if i % 2 == 0:
                _box(f, left-.004, y-.046, _WIDTH+.008, .092, p.LIGHT, .65)
            for q, scope in enumerate(_SCOPES):
                yy, ci, color = y+.020-.04*q, m[scope]["net"], p.COLORS[q]
                _mark(ax, yy, ci, color, "o" if q == 0 else "D")
                p.note(f, left+.294, yy, _pp(ci["estimate"]), 10.8, color, True, "right")
                p.note(f, left+_WIDTH, yy, _interval(ci), 10.1, p.INK, False, "right")
    return f


def _positions(d):
    f = _page(4, "Priority", "How a map’s contribution varies with its turn",
              "Rows identify maps. Columns give the position at which a map makes its 18 picks. Each cell averages the six orders with that placement.",
              "The mean across each row recovers that map’s contribution averaged over all 24 orders.",
              "Each cell shows live replay minus live exchange attribution and a paired 95% scene interval in percentage points. Shading uses the estimate.",
              "Even a diagonal cell averages six orders. This decomposition describes priority sensitivity and cannot identify a training mechanism.")
    peak = _peak(pos["net"]["estimate"] for s in _SEEDS for m in d[s]["maps"] for pos in m["positions"])
    for j, s in enumerate(_SEEDS):
        left = .05+.465*j
        p.note(f, left, .725, "Seed " + s, 13, p.INK, True)
        for k, label in enumerate(("First", "Second", "Third", "Fourth")):
            p.note(f, left+.101+.095*k, .661, label, 11.4, p.MUTED, True, "center")
        for i, m in enumerate(d[s]["maps"]):
            y = .582-.099*i
            p.note(f, left, y, f"Map {i+1}", 11.2, p.INK, True)
            for k, pos in enumerate(m["positions"]):
                ci = pos["net"]
                x, val = left+.101+.095*k, ci["estimate"]
                color = _shade(f, x-.046, y-.047, .092, .094, val, peak)
                p.note(f, x, y+.014, _pp(val), 13.5, color, True, "center")
                p.note(f, x, y-.021, _interval(ci, 2), 8.9, p.INK, False, "center")
    p.legend(f, [("Negative", p.RUST), ("Zero", p.MUTED), ("Positive", p.PINE)], y=.197, spacing=.13)
    p.note(f, .947, .197, "Shared intensity scale across both seeds", 10.9, p.MUTED, False, "right")
    return f


def _turnover(d):
    f = _page(5, "Distinct components", "Attributing gains and losses separately",
              "A gain is a component newly hit by replay. A loss is a component only exchange hit. Compare heads at the same execution order.",
              "Net = gain minus loss. A negative loss term means the replacement reduced losses.",
              "Each total counts a component at most once per image. Bars show signed contributions to gains and losses, on one scale for both seeds.",
              "These values describe the specified replacement game on reused development scenes. Neither training effects nor dense accuracy follow.")
    p.legend(f, [("Gain term", p.PINE), ("Loss term", p.OCHRE)], spacing=.15)
    p.note(f, .948, .733, "Percentage points of crowded recall", 11, p.MUTED, False, "right")
    peak = _peak(m[scope][k] for s in _SEEDS for m in d[s]["maps"]
                 for scope in _SCOPES for k in ("gain", "loss"))
    for j, s in enumerate(_SEEDS):
        left = .05 + .465*j
        p.note(f, left, .675, "Seed " + s, 13, p.INK, True)
        columns = ((.287, "Gain", p.PINE), (.36, "Loss", p.OCHRE), (.433, "Net", p.INK))
        for dx, name, color in columns:
            p.note(f, left+dx, .675, name, 10.9, color, True, "right")
        ax = _axis(f, left+.06, .245, .151, .384, peak)
        for i, scope in enumerate(_SCOPES):
            start = .61 - i*.208
            records = [m[scope] for m in d[s]["maps"]]
            g, l = (_endpoints(d[s]["orders"], k)[i] for k in ("gained", "lost"))
            _box(f, left-.004, start-.149-.017, _WIDTH+.008, .035, p.LIGHT)
            for k, entry in enumerate([*records, dict(gain=g, loss=l, net=d[s]["gap"][scope])]):
                y = start-.0373*k
                total = k == 4
                if total:
                    label = "Native total" if i == 0 else "Order mean total"
                else:
                    label = f"Map {k + 1}"
                    ax.barh(y+.0068, entry["gain"], height=.011, color=p.PINE)
                    ax.barh(y-.0068, entry["loss"], height=.011, color=p.OCHRE)
                p.note(f, left, y, label, 10.5, p.INK, total)
                a, b = entry["gain"], entry["loss"]
                for (dx, _, color), v in zip(columns, (a, b, entry["net"]["estimate"])):
                    p.note(f, left+dx, y, _pp(v), 10.6, color, total, "right")
    return f


_PAGES = (("gaps", _gaps), ("orders", _orders), ("maps", _maps),
          ("positions", _positions), ("turnover", _turnover))


def render(data, out):
    """Validate a two-seed aggregate and emit a checked, deterministic gallery."""
    seeds = _validated(data)
    with p.mpl.rc_context(), p.document(out, "map-order", "PR55 | K72 map order and crowded recall") as save:
        for i, (name, draw) in enumerate(_PAGES, 1):
            f = draw(seeds)
            try:
                save(f, f"m{i:02d}-{name}")
            finally:
                p.plt.close(f)
