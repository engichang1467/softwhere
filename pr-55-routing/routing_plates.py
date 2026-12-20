"""Post hoc PR55 bounds for label-assisted choice among saved fitted outputs.

render(data, out) accepts two aggregate seed records, each with refs, scene
and image. Pools live and five include, respectively, both live fits and all
five trained fits. One route chooses one entire output per unit across all
classes. The independent relaxation can choose incompatible fits by class.
The witness is a feasible pooled mIoU scored on the known labels. The upper
endpoint is an analytical bound. Overlap does not certify an exact optimum.

All input scores are percentages. Differences use percentage points (pp).
Retain the adapter's decimal numbers as rational values, rounding witnesses
down and ceilings up only for display. Unconstrained lower bounds can also
use the best fixed fit. The image-minus-scene bracket uses nested feasible
sets, not a difference between two arbitrary witnesses. No label maps,
assignments, model outputs, identities or paths are consumed as plot data.
"""

from fractions import Fraction
from numbers import Integral, Real
import math

import plates as p


_SEEDS = ("42", "43")
_POOLS = (("live", "Live pair"), ("five", "All five"))
_FLOORS = (("live", "Live exchange"), ("initial", "Untouched"),
           ("within", "Within 0.50 pp"), ("maximum", "Maximum hits"))
_REFS = ("live_exchange", "live_replay", "frozen", "lookwhere", "grid")
_DEN = 8489
_HALF = Fraction(1, 2)
_TOL = Fraction(1, 10**10)


def _need(ok, reason):
    if not ok:
        raise ValueError(reason)


def _count(x):
    _need(isinstance(x, Integral) and not isinstance(x, bool) and 0 <= x <= _DEN,
          "Invalid unit or component count")
    return int(x)


def _score(x):
    _need(isinstance(x, Real) and not isinstance(x, bool) and math.isfinite(x) and 0 <= x <= 100,
          "Invalid score percentage")
    return Fraction(str(x))


def _reference(r):
    hits = _count(r["covered"])
    recall = Fraction(100*hits, _DEN)
    _need(abs(_score(r["crowded"])-recall) <= _TOL, "Wrong crowded denominator")
    return dict(miou=_score(r["miou"]), covered=hits, crowded=recall)


def _cell(raw, units, refs):
    _need(_count(raw["units"]) == units and _count(raw["components"]) == _DEN,
          "Wrong routing population")
    c = {k: _score(raw[k]) for k in ("best", "witness", "upper", "independent")}
    c.update({k: _count(raw[k]) for k in ("constant_hits", "max_hits")})
    _need(c["constant_hits"] <= c["max_hits"], "Fixed fit exceeds the hit ceiling")
    _need(max(c["best"], c["witness"]) <= c["upper"] <= c["independent"],
          "Inconsistent unconstrained bounds")
    initial = refs["frozen"]["covered"]
    floors = (refs["live_exchange"]["covered"], initial,
              max(0, initial-_DEN//200), c["max_hits"])
    constrained = {}
    for (k, _), minimum in zip(_FLOORS, floors, strict=True):
        t = raw["constraints"][k]
        _need(_count(t["minimum"]) == minimum, "Incorrect recall floor")
        if minimum > c["max_hits"]:
            _need(t["witness"] is None and t["upper"] is None, "Spurious score for infeasible floor")
            constrained[k] = dict(minimum=minimum, witness=None, upper=None)
            continue
        w, u = _score(t["witness"]), _score(t["upper"])
        _need(w <= u <= c["upper"], "Inconsistent constrained bounds")
        for r in (refs["live_exchange"], refs["live_replay"]):
            _need(r["covered"] < minimum or r["miou"] <= u, "Known feasible fit exceeds constrained ceiling")
        constrained[k] = dict(minimum=minimum, witness=w, upper=u)
    c["constraints"] = constrained
    return c


def _nested(sub, sup):
    """Compare feasible sets without assuming heuristic witness values are ordered."""
    _need(sub["max_hits"] <= sup["max_hits"] and sub["independent"] <= sup["independent"]
          and max(sub["best"], sub["witness"]) <= sup["upper"], "Inconsistent nested bounds")
    for a in sub["constraints"].values():
        if a["witness"] is None:
            continue
        for b in sup["constraints"].values():
            if b["minimum"] <= a["minimum"]:
                _need(b["upper"] is not None and a["witness"] <= b["upper"],
                      "Feasible assignment contradicts a looser ceiling")


def _validate(data):
    result = {}
    try:
        _need(set(data) == set(_SEEDS), "Expected both seeds")
        for seed in _SEEDS:
            raw = data[seed]
            refs = {k: _reference(raw["refs"][k]) for k in _REFS}
            view = dict(refs=refs)
            for scale, units in (("scene", 2010), ("image", 2019)):
                view[scale] = {k: _cell(raw[scale][k], units, refs) for k, _ in _POOLS}
                live, five = (view[scale][k] for k, _ in _POOLS)
                for field, metric in (("best", "miou"), ("constant_hits", "covered")):
                    fixed = max(refs[k][metric] for k in ("live_exchange", "live_replay"))
                    _need(fixed == live[field] <= five[field], "Mismatched fixed fits")
                _nested(live, five)
                for k, _ in _POOLS:
                    _nested(view[scale][k], view[scale][k])
            for k, _ in _POOLS:
                a, b = view["scene"][k], view["image"][k]
                _need(all(a[key] == b[key] for key in ("best", "constant_hits")), "Changed fixed endpoint")
                _nested(a, b)
            result[seed] = view
    except (TypeError, KeyError, OverflowError, IndexError) as exc:
        raise ValueError("Incomplete routing summary") from exc
    return result


def _increase(scene, image):
    """Enclose the gain in best possible mIoU when linked images may split."""
    lo = max(Fraction(0), max(image["best"], image["witness"])-scene["upper"])
    hi = image["upper"]-max(scene["best"], scene["witness"])
    _need(0 <= lo <= hi, "Invalid image-minus-scene bracket")
    return lo, hi


def _fmt(x, mode="nearest", digits=8, signed=False):
    """Quantize rational values outward for a bound and to nearest for a reference."""
    z = Fraction(x)*10**digits
    k = {"down": math.floor, "up": math.ceil, "nearest": round}[mode](z)
    sign = "−" if k < 0 else "+" if signed and k else ""
    whole, frac = divmod(abs(k), 10**digits)
    return f"{sign}{whole}.{frac:0{digits}d}"


def _hits(n):
    return p.signed(n, 0) if n else "0"


def _page(i, section, title, deck, read, a, b):
    return p.page(read, title, deck, section, i, len(_PAGES), (a, b),
                  series="K72   /   LABEL-ASSISTED CEILINGS   ·   POST HOC")


def _box(f, x, y, width, height, color, alpha=1.):
    f.add_artist(p.Rectangle((x, y), width, height, facecolor=color, edgecolor="none",
                             alpha=alpha, zorder=-2, transform=f.transFigure))


def _axis(f, x, y, w, h, lo, hi):
    ax = p.panel(f, x, y, w, h)
    ax.set_facecolor("none")
    left, right = float(lo), float(hi)
    margin = .08*(right-left) if left < right else .5
    ax.set(xlim=(left-margin, right+margin), ylim=(y, y+h), xticks=[], yticks=[])
    ax.spines["bottom"].set_visible(False)
    return ax


def _bound(data):
    f = _page(1, "Dense quality", "How high could pooled mIoU reach with one fit per scene?",
              "A label-assisted assignment chooses one complete fit per linked scene. Both live fits are available in each pool.",
              "The witness and ceiling bracket the best score on this fixed panel. The range reflects the gap left by the bound.",
              "The live pair comprises live exchange and live replay. The larger pool adds task only and the two fits trained with frozen decisions.",
              "The classwise ceiling allows a separate fit per class per scene. The joint ceiling requires a single fit per scene across classes.")
    cols = ((.542, "Fixed best", "best", p.MUTED, "nearest"),
            (.658, "Witness", "witness", p.NAVY, "down"),
            (.774, "Joint ceiling", "upper", p.PINE, "up"),
            (.890, "Classwise", "independent", p.VIOLET, "up"))
    span = [0, _HALF]
    for panel in data.values():
        ref = panel["refs"]["live_exchange"]["miou"]
        span.extend([panel["refs"]["grid"]["miou"]-ref, panel["scene"]["five"]["independent"]-ref])
    lo, hi = min(span), max(span)
    for j, seed in enumerate(_SEEDS):
        panel, y = data[seed], .735-.282*j
        base = panel["refs"]["live_exchange"]["miou"]
        grid = panel["refs"]["grid"]["miou"]
        _box(f, .05, y-.023, .898, .046, p.LIGHT)
        p.note(f, .061, y, "Seed "+seed, 13, p.COLORS[j], True)
        for x, label, v, color in ((.185, "Live exchange", base, p.INK),
                                   (.465, "Target (+0.50 pp)", base+_HALF, p.OCHRE),
                                   (.763, "Grid", grid, p.RUST)):
            p.note(f, x, y, f"{label}   {_fmt(v)}%", 11, color, True)
        p.note(f, .051, y-.060, "Pool", 10.5, p.MUTED, True)
        p.note(f, .307, y-.060, "Change vs live exchange  ·  pp", 10.5, p.MUTED, True, "center")
        for x, label, _, color, _ in cols:
            p.note(f, x, y-.060, label+" %", 10.5, color, True, "center")
        ax = _axis(f, .151, y-.193, .315, .112, lo, hi)
        for v, color, ls in ((0, p.MUTED, "-"), (_HALF, p.OCHRE, "--"), (grid-base, p.RUST, ":")):
            ax.axvline(float(v), color=color, lw=1.4, ls=ls)
        for i, (k, name) in enumerate(_POOLS):
            c, yy = panel["scene"][k], y-.108-.057*i
            p.note(f, .051, yy, name, 11.5, p.INK, True)
            ax.axhline(yy, lw=.8, color=p.LINE, zorder=0)
            ax.plot([float(c[v]-base) for v in ("witness", "upper")], [yy, yy], lw=5, color=p.PINE)
            for (x, _, key, color, mode), marker, ms in zip(cols, ("s", "o", "|", "D"), (6, 7, 14, 5)):
                p.note(f, x, yy, _fmt(c[key], mode), 11, color, key in ("witness", "upper"), "center")
                ax.plot(float(c[key]-base), yy, marker, color=color, ms=ms, mew=2 if key == "upper" else 1)
        for v in (lo, hi):
            ax.text(float(v), y-.214, p.signed(float(v), 2), ha="center", va="center", color=p.MUTED, size=10)
    return f


def _recall(data):
    f = _page(2, "Crowded recall", "How many crowded components could any route cover?",
              "Each scene contributes its largest available hit count. Adding these maxima gives the exact ceiling for each pool.",
              "Fixed shows the best single fit by hits. The route that maximizes hits may differ from the one that maximizes mIoU.",
              "Each hit is one distinct covered component on one of the 810 crowded images. Both seeds use the same 8,489 components.",
              "Dots show hit differences from the untouched selector. D2 means matched LookWhere. Neither reference is a routing choice.")

    def rows(d):
        refs = d["refs"]
        for name, key in zip(("Live exchange", "Live replay", "Untouched", "LookWhere D2", "Grid"), _REFS):
            yield name, refs[key]["covered"], p.MUTED
        for key, name in _POOLS:
            yield name+" fixed", d["scene"][key]["constant_hits"], p.NAVY
            yield name+" max", d["scene"][key]["max_hits"], p.PINE

    extent = max(1, max(abs(h-d["refs"]["frozen"]["covered"]) for d in data.values() for _, h, _ in rows(d)))
    for i, seed in enumerate(_SEEDS):
        d, x = data[seed], .05+.464*i
        base, d2 = (d["refs"][r]["covered"] for r in ("frozen", "lookwhere"))
        p.note(f, x, .733, "Seed "+seed, 15, p.COLORS[i], True)
        p.note(f, x+.43, .733, "Hit differences vs references", 11.5, p.MUTED, False, "right")
        for dx, title in ((.110, "vs initial"), (.258, "Hits"), (.325, "Recall %"), (.383, "Δ initial"), (.434, "Δ D2")):
            p.note(f, x+dx, .680, title, 10, p.MUTED, True, "left" if dx == .110 else "right")
        ax = _axis(f, x+.109, .204, .098, .45, -extent, extent)
        ax.axvline(0, color=p.LINE, lw=1.5)
        for j, (name, h, color) in enumerate(rows(d)):
            y = .632-.048*j-.013*(int(j >= 5)+int(j >= 7))
            if j in (5, 7):
                p.rule(f, x, x+.434, y+.030)
            if j in (6, 8):
                _box(f, x-.004, y-.021, .441, .042, p.PINE, .07)
            p.note(f, x, y, name, 10.5, color, j >= 5)
            ax.plot([0, h-base], [y, y], lw=2, color=color)
            ax.plot(h-base, y, "o", color=color, ms=6)
            for dx, value in ((.258, f"{h:,}"), (.325, _fmt(Fraction(100*h, _DEN), digits=3)),
                              (.383, _hits(h-base)), (.434, _hits(h-d2))):
                p.note(f, x+dx, y, value, 10.3, color, j in (6, 8), "right")
    return f



def _trade(data):
    f = _page(3, "Joint constraints", "What mIoU remains possible at a crowded hit floor?",
              "Each cell imposes a minimum on the same scene choices used to score mIoU. Both endpoints give pooled mIoU in percent.",
              "An infeasible floor exceeds the exact number of hits achievable by that pool. No mIoU value exists for that case.",
              "Within 0.50 pp allows at most 42 fewer hits than the untouched selector. The last row requires the pool’s own maximum.",
              "W gives a feasible assignment using labels. U gives the ceiling after charging a nonnegative price for the hit constraint.")
    p.note(f, .051, .731, "Required minimum", 11, p.INK, True)
    p.note(f, .051, .682, "W    Witness %", 11, p.NAVY, True)
    p.note(f, .051, .647, "U     Ceiling %", 11, p.PINE, True)
    for i, (k, name) in enumerate(_FLOORS):
        y = .574-i*.111
        p.note(f, .051, y+.016, name, 12, p.INK, True)
        hint = ("Live exchange fit", "Initial selector", "Initial minus 42 hits", "Best scene choices")[i]
        p.note(f, .051, y-.017, hint, 10.5, p.MUTED)
    for j, seed in enumerate(_SEEDS):
        x0 = .222+.368*j
        _box(f, x0, .693, .358, .065, p.COLORS[j], .08)
        p.note(f, x0+.179, .725, f"Seed {seed}    ·    mIoU target {_fmt(data[seed]['refs']['live_exchange']['miou']+_HALF)}%",
               11.5, p.COLORS[j], True, "center")
        for k, (pool, name) in enumerate(_POOLS):
            x = x0+.091+.176*k
            p.note(f, x, .655, name, 12.5, p.INK, True, "center")
            for i, (key, _) in enumerate(_FLOORS):
                t = data[seed]["scene"][pool]["constraints"][key]
                y = .574-i*.111
                missing = t["upper"] is None
                _box(f, x-.085, y-.051, .170, .102, p.RUST if missing else p.LIGHT, .08 if missing else .85)
                p.note(f, x, y+.031, f"≥ {t['minimum']:,} hits", 10, p.MUTED, False, "center")
                if missing:
                    p.note(f, x, y-.015, "Infeasible", 12.5, p.RUST, True, "center")
                else:
                    p.note(f, x, y+.001, "W   "+_fmt(t["witness"], "down"), 11, p.NAVY, True, "center")
                    p.note(f, x, y-.031, "U    "+_fmt(t["upper"], "up"), 11, p.PINE, True, "center")
    return f


def _scenes(data):
    f = _page(4, "Unit sensitivity", "What if linked images could choose separately?",
              "The 2,010 linked scenes stay together in the primary calculation. Independent choices on 2,019 images relax that restriction.",
              "The true maximum cannot fall when images can split. The feasible assignments found under each rule may differ.",
              "The mIoU gain lies between max(0, image lower − scene upper) and image upper − scene lower. Endpoints use outward rounding.",
              "Hit gains subtract exact crowded maxima. Choices are free and use the labels throughout. Neither gain estimates future performance.")
    for x, label in ((.051, "Seed / pool"), (.268, "Linked scenes"), (.455, "Separate images"),
                     (.678, "Possible mIoU gain"), (.866, "Hit ceiling")):
        p.note(f, x, .733, label, 12, p.INK, True, "left" if x == .051 else "center")
    for x, label in ((.268, "Pooled mIoU %"), (.455, "Pooled mIoU %"), (.678, "Images − scenes  ·  pp"),
                     (.866, "Scenes → images")):
        p.note(f, x, .694, label, 10.5, p.MUTED, False, "center")
    span = max(_increase(d["scene"][k], d["image"][k])[1] for d in data.values() for k, _ in _POOLS)
    for j, seed in enumerate(_SEEDS):
        for i, (pool, name) in enumerate(_POOLS):
            y = .615-.236*j-.110*i
            scene, image = (data[seed][k][pool] for k in ("scene", "image"))
            p.rule(f, .05, .948, y+.055, p.COLORS[j] if i == 0 else p.LINE)
            p.note(f, .051, y, seed+"   "+name, 12, p.COLORS[j], True)
            for x, cell in ((.268, scene), (.455, image)):
                lower = max(cell["witness"], cell["best"])
                p.note(f, x, y+.018, "≥  "+_fmt(lower, "down"), 11.5, p.NAVY, True, "center")
                p.note(f, x, y-.018, "≤  "+_fmt(cell["upper"], "up"), 11.5, p.PINE, True, "center")
            a, b = _increase(scene, image)
            p.note(f, .678, y+.019, _fmt(a, "down")+"  to  "+_fmt(b, "up"), 10.5, p.INK, True, "center")
            ax = _axis(f, .564, y-.038, .228, .037, 0, span)
            ax.plot([0, float(span)], [y-.02]*2, lw=2, color=p.LINE)
            ax.plot([float(a), float(b)], [y-.02]*2, "|-", ms=10, mew=2, lw=4, color=p.COLORS[j])
            s, t = scene["max_hits"], image["max_hits"]
            p.note(f, .866, y+.018, f"{s:,} → {t:,}", 11, p.INK, True, "center")
            p.note(f, .866, y-.018, _hits(t-s)+" hits", 11, p.MUTED, False, "center")
    p.note(f, .051, .198, "Each mIoU range encloses a maximum.", 10.5, p.MUTED)
    p.note(f, .947, .198, "All gain bars use the same scale from zero to "+_fmt(span, "up")+" pp.",
           10.5, p.MUTED, False, "right")
    return f



def _proof(_data):
    f = _page(5, "Reader guide", "Why the upper endpoint holds for every assignment",
              "A route z chooses fit a for each unit i. I and U count intersection and union for class c. Pool counts before taking each ratio.",
              "A ceiling below a target rules it out for the saved outputs. A witness at the target proves existence on these labels only.",
              "For a hit floor m, h counts hits and λ is any nonnegative price. Maximizing the final expression tightens the ceiling.",
              "The witness uses actual pooled counts. Generalization and the original statistical decision rule remain outside this calculation.")
    rows = (
        ("Optimize each class", "Allow a separate fit per unit and class. The highest pooled ratio A/B for each class satisfies this identity.",
         r"$S_{iac}=B_c I_{iac}-A_c U_{iac}\qquad \sum_i \max_a S_{iac}=0"
         r"\qquad d_{iac}=\max_b S_{ibc}-S_{iac}\ \geq\ 0$"),
        ("Charge each choice", "Replacing a route’s positive union by the largest possible union H can only shrink its penalty.",
         r"$\mathrm{IoU}_c(z)=\frac{A_c}{B_c}-\frac{\sum_i d_{i z_i c}}{B_c\sum_i U_{i z_i c}}"
         r"\qquad H_c=\sum_i\max_a U_{iac}\ \geq\ \sum_i U_{i z_i c}$"),
        ("Share one fit", "Sum penalties over all 150 classes before choosing a fit. Rounding penalties down preserves the ceiling.",
         r"$K_{ia}=\sum_c\left\lfloor\frac{10^{12}\,d_{iac}}{B_c H_c}\right\rfloor"
         r"\qquad \mathrm{mIoU}_{\%}(z)\ \leq\ \frac{100}{150}\left(\sum_c\frac{A_c}{B_c}-"
         r"\frac{\sum_i\min_a K_{ia}}{10^{12}}\right)$"),
        ("Require enough hits", "Replace the sum of minimum penalties above with the largest certified lower bound on feasible penalties.",
         r"$\sum_i h_{i z_i}\geq m\qquad\Longrightarrow\qquad\sum_i K_{i z_i}"
         r"\ \geq\ \lambda m+\sum_i\min_a(K_{ia}-\lambda h_{ia})\qquad\lambda\geq0$"),
    )
    for i, (title, line, formula) in enumerate(rows):
        y = .728-i*.145
        c = p.COLORS[i//2]
        _box(f, .05, y-.092, .194, .122, c, .07)
        p.note(f, .064, y, f"0{i+1}", 11.5, c, True)
        p.note(f, .064, y-.049, title, 12.2, p.INK, True)
        p.note(f, .265, y+.006, line, 11.2, p.MUTED)
        p.note(f, .265, y-.055, formula, 13.7, c)
    return f


_PAGES = (("bound", _bound), ("recall", _recall), ("trade", _trade),
          ("scenes", _scenes), ("proof", _proof))


def render(data, out):
    """Write five checked PNGs and routing.pdf to a new directory from aggregate counts only."""
    view = _validate(data)
    with p.mpl.rc_context(), p.document(out, "routing", "PR55 | Label-assisted routing bounds") as save:
        for i, (name, draw) in enumerate(_PAGES, 1):
            f = draw(view)
            try:
                save(f, f"r{i:02d}-{name}")
            finally:
                p.plt.close(f)
