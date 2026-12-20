"""One post hoc PR55 appendix page for constrained, shared routing.

render(data, out) consumes only scene and image summaries. Each has floor0,
floor1, grid0, grid1, best, tight, strict and rows in order of w = 0,...,8. Suffixes
0 and 1 denote seeds 42 and 43. Each row describes one feasible assignment
with per-seed pooled mIoU percentages and distinct crowded hits. The same
method is chosen for both seeds per unit, using the known labels.

Let g_s be the pooled mIoU of this assignment minus that seed's grid in pp.
For all assignments, min(g_0,g_1) <= (w*g_0+(8-w)*g_1)/8. Thus the smallest
of the nine certified weighted ceilings bounds the best attainable minimum.
The largest attained minimum bounds it from below. Only a strictly positive
lower or a nonpositive upper resolves the sign check before rounding.
Endpoints arrive rounded outwards to 1e-8 pp. No statistical or predictive
interpretation applies. The renderer does not reconstruct the certificates.
"""

from fractions import Fraction
from numbers import Real
import math

import plates as p
from routing_plates import _axis, _box, _count, _fmt, _need, _score


_FLOORS = (5094, 5081)
_UNIT = Fraction(1, 10**8)
_TOL = Fraction(1, 10**10)


def _pp(v):
    _need(isinstance(v, Real) and not isinstance(v, bool) and math.isfinite(v) and -100 <= v <= 100,
          "Invalid mIoU excess")
    x = Fraction(str(v))
    _need((x/_UNIT).denominator == 1, "Expected an outward-rounded endpoint")
    return x


def _panel(raw):
    floors = tuple(_count(raw[k]) for k in ("floor0", "floor1"))
    grids = tuple(_score(raw[k]) for k in ("grid0", "grid1"))
    _need(floors == _FLOORS, "Wrong crowded hit floors")
    _need(len(raw["rows"]) == 9, "Expected nine weights")
    rows = []
    for w, r in enumerate(raw["rows"]):
        _need(_count(r["w"]) == w, "Expected ascending weights from 0 to 8")
        hits = tuple(_count(r[k]) for k in ("hits0", "hits1"))
        _need(all(h >= f for h, f in zip(hits, floors)), "Assignment misses a crowded hit floor")
        quality = tuple(_score(r[k]) for k in ("miou0", "miou1"))
        gains = tuple(q-g for q, g in zip(quality, grids))
        lower, upper = _pp(r["attained"]), _pp(r["ceiling"])
        _need(-_TOL <= min(gains)-lower <= _UNIT+_TOL, "Wrong attained minimum or rounding direction")
        rows.append(dict(w=w, quality=quality, hits=hits, gains=gains, lower=lower, upper=upper))
    # Exact tie-breaking belongs to the solver. Distinct exact endpoints
    # may print identically, so only check membership in the rounded extrema.
    best, tight = (rows[_count(raw[k])] for k in ("best", "tight"))
    lo, hi = best["lower"], tight["upper"]
    _need(lo == max(r["lower"] for r in rows) and hi == min(r["upper"] for r in rows),
          "Invalid best or tight weight")
    _need(lo <= hi, "Empty simultaneous bracket")
    verdict = raw["strict"]
    _need(type(verdict) is int and verdict in (-1, 0, 1), "Invalid strict decision")
    _need((verdict == 1 and lo >= 0 and hi > 0) or
          (verdict == -1 and hi <= 0) or (verdict == 0 and lo <= 0 < hi),
          "Decision inconsistent with displayed endpoints")
    return dict(rows=rows, grids=grids, best=best, tight=tight, strict=verdict)


def _check_upper(bound, candidates):
    """Every feasible assignment supplies a lower bound at every weight."""
    for row in bound["rows"]:
        w = row["w"]
        for candidate in candidates["rows"]:
            a, b = candidate["gains"]
            _need(w*a+(8-w)*b <= 8*(row["upper"]+_TOL), "Weighted ceiling excludes a feasible assignment")


def _validate(data):
    try:
        scene, image = (_panel(data[scale]) for scale in ("scene", "image"))
    except (IndexError, KeyError, TypeError, OverflowError) as exc:
        raise ValueError("Incomplete routing appendix") from exc
    _need(scene["grids"] == image["grids"], "Grid changed with routing units")
    _check_upper(scene, scene)
    _check_upper(image, image)
    # Every scene assignment is also feasible when linked images may split.
    _check_upper(image, scene)
    return scene, image


def _status(panel):
    if panel["strict"] == 1:
        return "Feasible with labels", p.PINE
    if panel["strict"] == -1:
        return "Ruled out", p.RUST
    return "Unresolved", p.OCHRE


def _endpoint(value, direction):
    return _fmt(value, direction, signed=True)



def _bracket(f, y, title, panel):
    status, color = _status(panel)
    _box(f, .050, y-.028, .898, .056, color, .075)
    p.note(f, .060, y, title, 12.1, p.INK, True)
    p.note(f, .214, y, status, 11.8, color, True)
    for x, key, field, label, mode, ink in (
        (.402, "best", "lower", "Lower", "down", p.NAVY),
        (.682, "tight", "upper", "Upper", "up", p.VIOLET),
    ):
        r = panel[key]
        p.note(f, x, y, f"{label}   {_endpoint(r[field], mode)} pp   ({r['w']}/8)", 11.4, ink, True)


def _appendix(scene, image):
    f = p.page(
        "A positive lower proves feasibility on these labels. An upper at or below zero rules it out. We decide before rounding.",
        "Can a shared assignment beat both grids at the hit floors?",
        "Use one of five fits per scene for both seeds. Maximize the smaller mIoU gain over grid with recall at most 0.50 pp below initial.",
        "Simultaneous bounds", 1, 1,
        ("Each row minimizes cost using labels. Seed 42 gets the weight shown and seed 43 the rest. Each floor allows 42 fewer hits out of 8,489.",
         "Take the highest attained minimum and the lowest ceiling. Each weighted gain is at least the smaller seed gain. No predictive rule is tested."),
        series="K72   /   LABEL-ASSISTED ROUTING   ·   POST HOC")
    _bracket(f, .730, "2,010 scenes", scene)
    _bracket(f, .210, "2,019 images", image)
    for j, x in enumerate((.050, .382)):
        p.note(f, x, .659, f"Seed {42+j}   ·   grid {_fmt(scene['grids'][j])}%   ·   ≥ {_FLOORS[j]:,} hits",
               10.7, p.INK, True)
    p.note(f, .948, .659, "Gains over grid in pp", 10.7, p.MUTED, True, "right")
    p.rule(f, .05, .948, .633)
    p.note(f, .051, .604, "42 weight", 10.5, p.MUTED, True)
    headers = ((.245, "42 mIoU %", p.MUTED), (.316, "42 hits", p.MUTED),
               (.454, "43 mIoU %", p.MUTED), (.525, "43 hits", p.MUTED),
               (.667, "Attained min", p.NAVY), (.947, "Ceiling", p.VIOLET))
    for x, label, color in headers:
        p.note(f, x, .604, label, 10.5, color, True, "right")
    p.note(f, .752, .604, "Dashed = 0", 10.5, p.MUTED, False, "center")
    lo = min(0, min(r["lower"] for r in scene["rows"]))
    hi = max(0, max(r["upper"] for r in scene["rows"]))
    ax = _axis(f, .678, .258, .146, .324, lo, hi)
    ax.axvline(0, color=p.MUTED, lw=1.2, ls="--")

    for r in scene["rows"]:
        w = r["w"]
        y = .564-.036*w
        if w % 2 == 0:
            _box(f, .050, y-.017, .898, .034, p.LIGHT, .65)
        p.note(f, .052, y, f"{w}/8", 11.2, p.INK, True)
        for j, x in enumerate((.245, .454)):
            p.note(f, x, y, _fmt(r["quality"][j]), 11, p.INK, False, "right")
            p.note(f, x+.071, y, f"{r['hits'][j]:,}", 11, p.MUTED, False, "right")
        for x, field, key, mode, color in ((.667, "lower", "best", "down", p.NAVY),
                                          (.947, "upper", "tight", "up", p.VIOLET)):
            selected = w == scene[key]["w"]
            if selected:
                _box(f, x-.117, y-.017, .119, .034, color, .11)
            p.note(f, x, y, _endpoint(r[field], mode), 11.2, color, selected, "right")
        a, b = float(r["lower"]), float(r["upper"])
        ax.plot([a, b], [y, y], lw=2.7, color="#A6B8CD")
        ax.plot(b, y, "|", ms=11, mew=2.1, color=p.VIOLET)
        ax.plot(a, y, "o", ms=5.5, color=p.NAVY)
    return f


def render(data, out):
    """Create r08-simultaneous.png and cap.pdf in a new directory."""
    scene, image = _validate(data)
    with p.mpl.rc_context(), p.document(out, "cap", "PR55 | Shared choices under both hit floors") as save:
        f = _appendix(scene, image)
        try:
            save(f, "r08-simultaneous")
        finally:
            p.plt.close(f)
