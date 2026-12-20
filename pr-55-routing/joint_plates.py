"""Shared-seed sensitivity for PR55, using only aggregate label-assisted bounds.

render(data, out) consumes data[scene or image][live or five]. Each fit name
is fixed per unit across both seeds. The two seeds keep their own predictions.
A positive margin is a common surplus of hits above both floors. A negative
margin is minus the smallest attainable worst shortfall. Maximizing the sum,
the smaller surplus and mean pooled mIoU are three separate objectives.

The first, second and joint evaluation rows score complete assignments chosen
using seed 42 costs, seed 43 costs and combined costs respectively. Transfer
reuses identical labeled units. Scores describe these saved outputs only.
The bounds on mean mIoU impose no recall floor. They need neither coincide
with the cost minimizer's score nor preserve ordering across relaxations.
"""

from fractions import Fraction
from numbers import Integral

import plates as p
from routing_plates import _axis, _box, _fmt, _hits, _need, _score


_POOLS = (("live", "Live pair"), ("five", "All five"))
_COSTS = (("joint", "Both seeds"), ("first", "Seed 42"), ("second", "Seed 43"))
_FLOORS = (5094, 5081)
_COMPONENTS = 8489
_EPS = Fraction(2, 10**8)


def _integer(x, low=0, high=_COMPONENTS):
    _need(isinstance(x, Integral) and not isinstance(x, bool) and low <= x <= high,
          "Invalid aggregate hit or frontier count")
    return int(x)


def _objective(a, b):
    """Largest worst surplus, then most total hits, then most seed 42 hits."""
    return min(a-_FLOORS[0], b-_FLOORS[1]), a+b, a


def _cell(row):
    c = {key: _integer(row[key]) for key in ("floor0", "floor1", "max0", "max1", "best0", "best1")}
    _need((c["floor0"], c["floor1"]) == _FLOORS, "Changed seed floors")
    maximum = c["maxsum"] = _integer(row["maxsum"], 0, 2*_COMPONENTS)
    c["frontier_size"] = _integer(row["frontier_size"], 1, _COMPONENTS+1)
    c["margin"] = _integer(row["margin"], -max(_FLOORS))
    x, y, a, b = c["max0"], c["max1"], c["best0"], c["best1"]
    winner = _objective(a, b)
    _need(a <= x and b <= y and max(x, y, a+b) <= maximum <= x+y, "Inconsistent attainable hits")
    _need(winner[0] == c["margin"], "Wrong common margin")
    # A maximum-sum assignment reaches at least (maximum-y, maximum-x).
    _need(winner >= _objective(maximum-y, maximum-x), "Maximum sum contradicts reported margin")
    c["witness"], c["upper"] = _score(row["witness"]), _score(row["upper"])
    _need(c["witness"] <= c["upper"], "Mean mIoU bracket reversed")
    c["evaluations"] = {}
    for key, _ in _COSTS:
        record = row["evaluations"][key]
        e = {k: _score(record[k]) for k in ("miou0", "miou1", "avg")}
        h, k = _integer(record["hits0"]), _integer(record["hits1"])
        e.update(hits0=h, hits1=k)
        _need(h <= x and k <= y and h+k <= maximum and _objective(h, k) <= winner,
              "Assignment contradicts hit optima")
        _need(abs(e["avg"]-(e["miou0"]+e["miou1"])/2) <= _EPS, "Incorrect mean mIoU")
        _need(e["avg"] <= c["witness"]+_EPS, "Attained mean omits a better evaluation")
        c["evaluations"][key] = e
    return c


def _validate(data):
    try:
        view = {scale: {pool: _cell(data[scale][pool]) for pool, _ in _POOLS}
                for scale in ("scene", "image")}
    except (IndexError, TypeError, KeyError, OverflowError) as exc:
        raise ValueError("Missing or malformed shared routing aggregates") from exc
    for scale in view.values():
        _nested(scale["live"], scale["five"])
    for pool, _ in _POOLS:
        _nested(view["scene"][pool], view["image"][pool])
    return view


def _nested(a, b):
    # Only exact objectives are ordered. Neither seed's margin-achieving
    # count, a chosen assignment's score nor a computed upper has to improve.
    _need(all(a[k] <= b[k] for k in ("max0", "max1", "maxsum")) and
          _objective(a["best0"], a["best1"]) <= _objective(b["best0"], b["best1"]),
          "Larger feasible set reduced an exact optimum")


def _page(i, section, title, deck, read, footer):
    return p.page(read, title, deck, section, i, 2, footer,
                  series="K72   /   SHARED CHOICES   ·   POST HOC ADDENDUM")



def _shared(data):
    f = _page(1, "Crowded hits", "Can the same scene choices meet both recall floors?",
              "With label access, choose one method per linked scene for both seeds. Each seed supplies its own saved output for that method.",
              "The common margin maximizes the smaller of the two hit surpluses. Its magnitude when negative is the smallest worst shortfall.",
              ("Each floor allows 42 fewer hits than that seed’s untouched selector, within 0.50 pp of crowded recall over 8,489 components.",
               "Shared counts attain the common margin. The best sum can use another assignment. Each component can count once per seed."))
    differences = [data["scene"][key][metric+str(j)]-floor
                   for key, _ in _POOLS for j, floor in enumerate(_FLOORS) for metric in ("best", "max")]
    for i, (key, name) in enumerate(_POOLS):
        c, y = data["scene"][key], .731-.209*i
        margin = c["margin"]
        color = p.PINE if margin >= 0 else p.RUST
        status = "Both floors feasible" if margin >= 0 else "No shared choice meets both"
        _box(f, .05, y-.023, .898, .046, color, .08)
        p.note(f, .061, y, name+"    /    2,010 scenes", 12.5, p.INK, True)
        p.note(f, .412, y, "Common margin   "+_hits(margin)+" hits", 12, color, True)
        p.note(f, .936, y, status, 12, color, True, "right")
        for x, title, ink in ((.170, "Floor", p.OCHRE), (.260, "Separate max", p.VIOLET),
                              (.351, "Shared", p.NAVY), (.440, "Surplus", p.MUTED)):
            p.note(f, x, y-.056, title, 10.5, ink, True, "right")
        p.note(f, .585, y-.056, "Hits relative to floor", 10.5, p.MUTED, True, "center")
        ax = _axis(f, .467, y-.169, .235, .091, min(0, *differences), max(0, *differences))
        ax.axvline(0, lw=1.5, color=p.OCHRE, ls="--")
        for j, floor in enumerate(_FLOORS):
            yy = y-.100-.046*j
            best, top = c["best"+str(j)], c["max"+str(j)]
            p.note(f, .051, yy, "Seed "+str(42+j), 11.5, p.INK, True)
            for x, text, ink in ((.170, f"{floor:,}", p.OCHRE), (.260, f"{top:,}", p.VIOLET),
                                 (.351, f"{best:,}", p.NAVY), (.440, _hits(best-floor), p.INK)):
                p.note(f, x, yy, text, 11.5, ink, True, "right")
            ax.axhline(yy, color=p.LINE, lw=.8, zorder=0)
            ax.plot([best-floor, top-floor], [yy, yy], lw=3, color=p.LINE)
            ax.plot(top-floor, yy, "s", color=p.VIOLET, ms=8)
            ax.plot(best-floor, yy, "o", color=p.NAVY, ms=7, mec=p.PAPER, mew=1)
        sums = (("Separate sum", c["max0"]+c["max1"], p.VIOLET),
                ("Best shared sum", c["maxsum"], p.INK),
                ("Sum at margin", c["best0"]+c["best1"], p.NAVY))
        for j, (label, value, ink) in enumerate(sums):
            p.note(f, .735, y-.056-.045*j, label, 11, ink)
            p.note(f, .942, y-.056-.045*j, f"{value:,}", 11.5, ink, True, "right")

    p.rule(f, .05, .948, .342)
    p.note(f, .051, .301, "2,019 separate images", 12, p.INK, True)
    headers = ((.365, "Separate max 42 / 43"), (.570, "Shared 42 / 43"), (.746, "Margin in hits"), (.942, "Best shared sum"))
    for x, label in headers:
        p.note(f, x, .301, label, 11, p.MUTED, True, "right")
    for i, (key, name) in enumerate(_POOLS):
        c, y = data["image"][key], .252-.044*i
        p.note(f, .051, y, name, 11.5, p.INK, True)
        values = ((f"{c['max0']:,}   /   {c['max1']:,}", p.VIOLET),
                  (f"{c['best0']:,}   /   {c['best1']:,}", p.NAVY),
                  (_hits(c["margin"]), p.PINE if c["margin"] >= 0 else p.RUST),
                  (f"{c['maxsum']:,}", p.INK))
        for (x, _), (label, ink) in zip(headers, values, strict=True):
            p.note(f, x, y, label, 11.5, ink, True, "right")
    return f


def _transfer(data):
    f = _page(2, "Transfer", "How do the same assignments score across seeds?",
              "For each scene, minimize the label-based cost from both seeds or one seed. Apply that choice to both sets of saved predictions.",
              "The tinted cells score a choice on the other seed using the same labeled images. This cannot establish generalization.",
              ("The objective averages the two pooled mIoUs with equal weight and imposes no hit floor. Each row scores one shared assignment.",
               "Cost bounds the IoU loss from below. Its minimizer need not maximize mean mIoU. The best attained mean also includes fixed fits."))
    for i, (key, name) in enumerate(_POOLS):
        c, y = data["scene"][key], .732-.252*i
        _box(f, .05, y-.024, .898, .048, p.LIGHT)
        p.note(f, .061, y, name+"    /    2,010 scenes", 12, p.INK, True)
        p.note(f, .368, y, "Attained mean   "+_fmt(c["witness"], "down")+"%", 11.5, p.NAVY, True)
        p.note(f, .937, y, "Mean ceiling   "+_fmt(c["upper"], "up")+"%", 11.5, p.PINE, True, "right")
        p.note(f, .051, y-.062, "Cost source", 11, p.MUTED, True)
        for x, label in ((.337, "42 mIoU %"), (.438, "42 hits"), (.615, "43 mIoU %"),
                         (.716, "43 hits"), (.938, "Mean mIoU %")):
            p.note(f, x, y-.062, label, 11, p.MUTED, True, "right")
        for j, (source, label) in enumerate(_COSTS):
            row, yy = c["evaluations"][source], y-.106-.045*j
            p.note(f, .051, yy, label, 11.5, p.INK, j == 0)
            for idx, x in enumerate((.337, .615)):
                other = j == 2-idx
                color = p.VIOLET if other else p.INK
                if other:
                    _box(f, x-.135, yy-.020, .249, .040, color, .10)
                p.note(f, x, yy, _fmt(row["miou"+str(idx)]), 11.5, color, other, "right")
                p.note(f, x+.101, yy, f"{row['hits'+str(idx)]:,}", 11.5, color, other, "right")
            p.note(f, .938, yy, _fmt(row["avg"]), 11.5, p.INK, True, "right")
    p.rule(f, .05, .948, .245)
    p.note(f, .051, .201, "Image routing · mean %", 11.5, p.MUTED, True)
    for i, (key, name) in enumerate(_POOLS):
        cell = data["image"][key]
        text = name+"    "+_fmt(cell["witness"], "down")+"  to  "+_fmt(cell["upper"], "up")
        p.note(f, .269+.352*i, .201, text, 11, p.INK, True)
    return f


def render(data, out):
    """Create r06-shared.png, r07-transfer.png and joint.pdf in a new directory."""
    view = _validate(data)
    with p.mpl.rc_context(), p.document(out, "joint", "PR55 | Label-assisted shared choices") as save:
        for stem, draw in (("r06-shared", _shared), ("r07-transfer", _transfer)):
            f = draw(view)
            try:
                save(f, stem)
            finally:
                p.plt.close(f)
