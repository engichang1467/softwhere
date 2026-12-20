"""Aggregate-only figures for the PR55 post hoc density decomposition.

render(data, out) reads the two string-keyed seed summaries from the adapter.
'live' and 'frozen' compare final replay with exchange under each credit source.
'interaction' subtracts the frozen contrast from the live one. The other
comparisons subtract a reference from live replay. Percentage-point intervals
are supplied upstream, paired over scenes. No interval arithmetic is used.

For each mask, pool intersections and unions globally before averaging over
classes with positive union. Bit i selects the candidate in group i. The
inputs are eight such levels, NOT group scores. We verify each attribution by
all six insertion orders and check conservation of the separate symmetric
ratio allocation. We never recover a pooled score by averaging subgroup mIoUs.
The mixtures only allocate observed differences on reused calibration images.
"""

from itertools import permutations
import math
from numbers import Integral, Real

import plates as p


_SEEDS = ("42", "43")
_GROUPS = ("0–2", "3–5", "6+")
_SIZES = (663, 546, 810)
_COLORS = (p.NAVY, p.OCHRE, p.PINE)
_MAIN = (("live", "Live"), ("frozen", "Frozen"), ("interaction", "Interaction"))
_CONTROLS = (("initial", "Untouched head"), ("task", "Task only"),
             ("grid", "Grid"), ("d2", "LookWhere D2"))
_TURNS = (("more", "More"), ("less", "Fewer"), ("swapped", "Swapped"), ("unchanged", "Unchanged"))


def _need(ok, text):
    if not ok:
        raise ValueError(text)


def _number(v):
    _need(isinstance(v, Real) and not isinstance(v, bool) and math.isfinite(v), "Invalid aggregate value")
    return float(v)


def _count(v, *, signed=False):
    _need(isinstance(v, Integral) and not isinstance(v, bool) and (signed or v >= 0), "Invalid aggregate count")
    return int(v)


def _same(x, y, name):
    _need(math.isclose(x, y, rel_tol=1e-10, abs_tol=1e-8), name)


def _score(v):
    v = _number(v)
    _need(0 <= v <= 100, "Expected mIoU in percent")
    return v


def _interval(row, expected):
    est, lo, hi = (_number(row[k]) for k in ("estimate", "low", "high"))
    _need(lo <= hi, "Reversed paired interval")
    _same(est, expected, "Wrong full-panel attribution")


def _game(row, interaction):
    values = tuple((_number if interaction else _score)(v) for v in row["values"])
    _need(len(values) == 8 and len(row["effects"]) == 3, "Expected eight mixtures and three density groups")
    _interval(row["gap"], values[7]-values[0])
    terms = [[], [], []]
    for order in permutations(range(3)):
        mask = 0
        for i in order:
            nxt = mask | (1 << i)
            terms[i].append(values[nxt]-values[mask])
            mask = nxt
    for effect, deltas in zip(row["effects"], terms, strict=True):
        _interval(effect, math.fsum(deltas)/6)
    _same(math.fsum(c["estimate"] for c in row["effects"]), row["gap"]["estimate"], "Nonadditive contributions")
    return values


def _turnover(row):
    crowd = row["bins"][2]
    images, pixels, hits, ratios = 0, 0, 0, []
    for key, _ in _TURNS:
        t = row["turnover"][key]
        n, up, down, flat, g, l, px = (_count(t[k]) for k in
                                       ("n", "up", "down", "flat", "gained", "lost", "pixels"))
        net = _count(t["net_pixels"], signed=True)
        ratio = _number(t["ratio"])
        _need(up+down+flat == n and abs(net) <= px and (down or net >= up) and (up or net <= -down),
              "Inconsistent correct-pixel signs")
        _need(n or (g == l == px == 0 and abs(ratio) <= 1e-8), "Nonempty contribution on empty support")
        _need({"more": g-l >= n, "less": l-g >= n, "swapped": g == l and g >= n,
               "unchanged": g == l == 0}[key], "Inconsistent hit turnover")
        images += n
        pixels += px
        hits += g+l
        ratios.append(ratio)
    _need(images == crowd["n"] and pixels == crowd["pixels"] and hits <= crowd["targets"],
          "Wrong crowded turnover support")
    _same(math.fsum(ratios), crowd["ratio"], "Crowded ratio contributions do not sum")


def _validate(data):
    support = None
    try:
        _need(set(data) == set(_SEEDS), "Expected both calibration seeds")
        for seed in _SEEDS:
            ref = data[seed]
            games = {}
            for k, _ in _MAIN+_CONTROLS:
                r = ref[k]
                games[k] = _game(r, k == "interaction")
                if k == "interaction":
                    for i in range(8):
                        _same(games[k][i], games["live"][i]-games["frozen"][i], "Wrong interaction orientation")
                    continue
                bins = r["bins"]
                pop = tuple(tuple(_count(b[f]) for f in ("n", "pixels", "targets")) for b in bins)
                _need(tuple(v[0] for v in pop) == _SIZES and pop[0][2] <= 2*_SIZES[0]
                      and 3*_SIZES[1] <= pop[1][2] <= 5*_SIZES[1] and pop[2][2] >= 6*_SIZES[2],
                      "Unexpected density groups")
                if support is None:
                    support = pop
                _need(pop == support, "Mismatched density supports")
                for b in bins:
                    _score(b["candidate"])
                    _score(b["base"])
                _same(math.fsum(_number(b["ratio"]) for b in bins), r["gap"]["estimate"],
                      "Ratio contributions do not sum")
                _turnover(r)
                if k not in ("live", "frozen"):
                    _same(games[k][7], games["live"][7], "Changed live replay endpoint")
                    for a, b in zip(bins, ref["live"]["bins"], strict=True):
                        _same(a["candidate"], b["candidate"], "Changed live replay group score")
    except (KeyError, IndexError, TypeError, OverflowError) as exc:
        raise ValueError("Incomplete density aggregate") from exc


def _fmt(x, digits=3, signed=True):
    x = float(x)
    if x == 0:
        return "0"
    if abs(x) < 10**-digits:
        label = f"{x:+.1e}" if signed else f"{x:.1e}"
        return label.replace("e-0", "e-").replace("-", "−")
    return p.signed(x, digits) if signed else f"{x:.{digits}f}"


def _ci(c):
    return f"[{_fmt(c['low'])}, {_fmt(c['high'])}]"


def _page(i, section, title, deck, reading, a, b):
    return p.page(reading, title, deck, section, i, len(_PAGES), (a, b),
                  series="K72   /   DENSITY   ·   POST HOC")


def _box(f, x, y, w, h, color=p.LIGHT, alpha=1., z=-2):
    f.add_artist(p.Rectangle((x, y), w, h, facecolor=color, edgecolor="none",
                             transform=f.transFigure, alpha=alpha, zorder=z))


def _axis(f, x, bottom, width, top, limit):
    ax = p.panel(f, x, bottom, width, top-bottom)
    ax.set_facecolor("none")
    limit = limit or 1.
    ax.set(xlim=(-1.09*limit, 1.09*limit), ylim=(bottom, top), yticks=[])
    ax.set_xticks([-limit, 0, limit], [_fmt(-limit), "0", _fmt(limit)], fontsize=8.6)
    ax.axvline(0, lw=.85, color=p.MUTED, zorder=0)
    return ax


def _attribution(data):
    f = _page(1, "Paired attribution", "Where does the full-panel mIoU gap come from?",
              "Replay minus exchange with live or frozen training pairs. The interaction subtracts the frozen gap from the live gap.",
              "Each density row contributes to the same pooled mIoU gap. The three contributions add to the total before rounding.",
              "Groups use the number of eligible 3–25 cell components per image before selection. Each contribution averages six replacement orders.",
              "Descriptive 95% intervals use 20,000 paired draws of 2,010 linked scenes (PCG64 seed 42). The original PR55 decision stands.")
    p.note(f, .05, .735, "Contrast", 11.7, p.INK, True)
    p.note(f, .14, .735, "Components", 11.1, p.MUTED, True)
    p.note(f, .14, .687, "and images", 10.7, p.MUTED)
    rows = [(k, i, .626-.145*j-.031*i) for j, (k, _) in enumerate(_MAIN) for i in range(4)]
    for j, (_, label) in enumerate(_MAIN):
        y = rows[4*j][2]
        _box(f, .046, y-.016, .907, .033)
        p.note(f, .05, y, label, 11.5, p.INK, True)
        for i, (group, n, color) in enumerate(zip(("All", *_GROUPS), (sum(_SIZES), *_SIZES), (p.INK, *_COLORS))):
            yy = y-.031*i
            p.note(f, .14, yy, group, 10.7, color, True)
            p.note(f, .216, yy, f"{n:,}", 10.1, p.MUTED, False, "right")
    peak = max(abs(c[k]) for s in _SEEDS for name, _ in _MAIN
               for c in (data[s][name]["gap"], *data[s][name]["effects"]) for k in ("estimate", "low", "high"))
    for j, seed in enumerate(_SEEDS):
        x = .239+.366*j
        p.note(f, x, .735, "Seed "+seed, 13, p.INK, True)
        p.rule(f, x, x+.342, .713)
        for dx, label in ((.124, "Full mIoU, pp"), (.191, "Estimate"), (.342, "95% interval")):
            p.note(f, x+dx, .681, label, 10.5, p.MUTED, True, "right")
        ax = _axis(f, x, .22, .124, .65, peak)
        for key, i, y in rows:
            r = data[seed][key]
            c = r["gap"] if i == 0 else r["effects"][i-1]
            color = (p.INK, *_COLORS)[i]
            ax.hlines(y, c["low"], c["high"], lw=2.1, color=color)
            ax.scatter(c["estimate"], y, s=48, c=color, marker="o" if i else "D",
                       edgecolor=p.PAPER, lw=.75, zorder=3)
            p.note(f, x+.191, y, _fmt(c["estimate"]), 10.8, color, True, "right")
            p.note(f, x+.342, y, _ci(c), 10.2, p.INK, not i, "right")
    return f


def _controls(data):
    f = _page(2, "References", "Live replay against four reference policies",
              "Every difference is live replay minus the named reference. The untouched head has no PR55 updates. Task only uses no pair loss.",
              "The diamond gives the net difference. Opposite signs can cancel even when individual groups contribute substantially.",
              "Bars stack positive and negative Shapley contributions separately. The three numeric columns correspond to the same density groups.",
              "All values are percentage points of full-panel mIoU. Paired 95% scene intervals refer to the net gap. No selection uses these comparisons.")
    p.legend(f, list(zip(("0–2 components", "3–5 components", "6+ components"), _COLORS)), spacing=.175)
    p.note(f, .947, .733, "Positive favors live replay", 11, p.INK, True, "right")
    rows = [(name, seed, .617-.101*i-.041*j, [c["estimate"] for c in data[seed][key]["effects"]],
             data[seed][key]["gap"]) for i, (key, name) in enumerate(_CONTROLS) for j, seed in enumerate(_SEEDS)]
    peak = max(math.fsum(max(0, sign*v) for v in vals) for _, _, _, vals, _ in rows for sign in (-1, 1))
    ax = _axis(f, .219, .229, .249, .654, peak)
    p.note(f, .05, .682, "Reference", 10.7, p.MUTED, True)
    p.note(f, .192, .682, "Seed", 10.6, p.MUTED, True, "center")
    p.note(f, .344, .682, "Contribution, pp", 10.6, p.MUTED, True, "center")
    xs = (.535, .601, .667, .754, .947)
    for x, label, color in zip(xs, (*_GROUPS, "Net, pp", "Net 95% interval"), (*_COLORS, p.MUTED, p.MUTED)):
        p.note(f, x, .682, label, 10.7, color, True, "right")
    for i, (name, seed, y, vals, gap) in enumerate(rows):
        if i % 2 == 0:
            p.note(f, .05, y-.02, name, 11.6, p.INK, True)
            if i:
                p.rule(f, .05, .947, y+.03)
        p.note(f, .192, y, seed, 11, p.MUTED, True, "center")
        start = [0., 0.]
        for x, v, color in zip(xs[:3], vals, _COLORS):
            side = int(v < 0)
            ax.barh(y, v, left=start[side], height=.023, color=color)
            start[side] += v
            p.note(f, x, y, _fmt(v), 10.8, color, True, "right")
        ax.scatter(gap["estimate"], y, s=62, marker="D", color=p.INK, edgecolor=p.PAPER, lw=1, zorder=3)
        p.note(f, xs[3], y, _fmt(gap["estimate"]), 11, p.INK, True, "right")
        p.note(f, xs[4], y, _ci(gap), 10.9, p.INK, False, "right")
    return f


def _games(data):
    f = _page(3, "Replacement orders", "Six paths through the same eight mixtures",
              "Read each code from left to right for 0–2, 3–5 and 6+ components. E uses exchange predictions. R uses replay predictions.",
              "Each connection replaces one group. Average its change in pooled mIoU across all six paths to get its Shapley contribution.",
              "Each score pools intersections and unions over 2,019 images for 150 classes, then averages IoU over classes with positive union.",
              "The mixtures combine saved counts on reused development images. They cannot establish the performance of a deployable routing rule.")
    p.legend(f, [("Live credit", p.NAVY), ("Frozen credit", p.PINE)], spacing=.143)
    p.note(f, .948, .733, "Scores show full-panel mIoU in percent", 11.5, p.MUTED, True, "right")
    for j, seed in enumerate(_SEEDS):
        x0 = .05 + j*.465
        p.note(f, x0, .665, "Seed "+seed, 13.5, p.INK, True)
        nodes = {}
        for i, masks in enumerate(((0,), (1, 2, 4), (3, 5, 6), (7,))):
            x = x0+.043+.115*i
            for k, mask in enumerate(masks):
                nodes[mask] = (x, .426+.154*((len(masks)-1)/2-k))
        for mask, (x, y) in nodes.items():
            for bit in (1, 2, 4):
                if not mask & bit:
                    xx, yy = nodes[mask | bit]
                    f.add_artist(p.Line2D([x+.034, xx-.034], [y, yy], lw=1.65, color="#ACBDCA",
                                          transform=f.transFigure, zorder=-3))
            _box(f, x-.042, y-.066, .084, .132, p.LIGHT if mask in (0, 7) else "#F5F7FA")
            code = "".join("R" if mask & 1 << i else "E" for i in range(3))
            p.note(f, x, y+.037, code, 11.9, p.INK, True, "center")
            for q, key in enumerate(("live", "frozen")):
                value = data[seed][key]["values"][mask]
                p.note(f, x, y-.002-.035*q, _fmt(value, 4, signed=False), 11.2, p.COLORS[q], True, "center")
        for mask, title in ((0, "All exchange"), (7, "All replay")):
            x, y = nodes[mask]
            p.note(f, x, y-.099, title, 10.7, p.MUTED, True, "center")
    return f


def _sensitivity(data):
    f = _page(4, "Sensitivity", "Two ways to allocate the same mIoU gap",
              "Replay minus exchange. The chart enlarges the difference between allocations. The shaded columns score each group on its own.",
              "A group’s own gap can differ in sign from its contribution to the full gap. Group scores cannot be averaged to recover full mIoU.",
              "Shapley averages replacement orders. The symmetric split allocates each class ratio change using both endpoints on common class support.",
              "Standalone mIoU pools each group’s pixels and averages over its classes with positive union. E is exchange. R is replay.")
    p.note(f, .05, .733, "Contributions to pooled mIoU, pp", 12, p.INK, True)
    p.note(f, .794, .733, "Standalone mIoU", 12, p.INK, True, "center")
    p.rule(f, .647, .948, .709)
    p.rule(f, .05, .617, .709)
    columns = ((.05, "Fit pair"), (.148, "Group"), (.315, "Symmetric − Shapley, pp"),
               (.487, "Shapley"), (.572, "Symmetric"), (.703, "Valid pixels"),
               (.797, "E %"), (.855, "R %"), (.921, "Δ pp"))
    for i, (x, label) in enumerate(columns):
        p.note(f, x, .681, label, 10.1, p.MUTED, True, "left" if not i else "center")
    rows = [(k, title, s, i, .625-.103*(2*j+q)-.033*i, data[s][k]["effects"][i]["estimate"],
             data[s][k]["bins"][i]) for j, (k, title) in enumerate(_MAIN[:2])
            for q, s in enumerate(_SEEDS) for i in range(3)]
    # Keep sub-rounding arithmetic noise below plotting resolution.
    peak = max(1e-4, max(abs(b["ratio"]-a) for _, _, _, _, _, a, b in rows))
    ax = _axis(f, .195, .226, .244, .651, peak)
    for _, title, seed, i, y, a, b in rows:
        if not i:
            p.note(f, .05, y-.033, f"{title}  {seed}", 11, p.INK, True)
            p.rule(f, .05, .948, y+.018)
        p.note(f, .148, y, _GROUPS[i], 10.9, _COLORS[i], True, "center")
        ratio = b["ratio"]
        delta = ratio-a
        ax.hlines(y, 0, delta, lw=1.8, color=p.VIOLET)
        ax.scatter(delta, y, marker="o", c=p.VIOLET, s=42, edgecolor=p.PAPER, lw=.6, zorder=3)
        for x, v, color in ((.487, a, p.NAVY), (.572, ratio, p.OCHRE)):
            p.note(f, x, y, _fmt(v, 4), 10.4, color, True, "center")
        _box(f, .647, y-.0155, .301, .031, p.LIGHT, .68)
        p.note(f, .703, y, f"{b['pixels']:,}", 10.1, p.MUTED, False, "center")
        for x, key in ((.797, "base"), (.855, "candidate")):
            p.note(f, x, y, _fmt(b[key], 3, signed=False), 10.3, p.INK, False, "center")
        p.note(f, .921, y, _fmt(b["candidate"]-b["base"]), 10.5, p.INK, True, "center")
    return f


def _turns(data):
    f = _page(5, "Crowded images", "Component hits and correct pixels on the same images",
              "Live replay minus live exchange or the untouched head. Each comparison partitions the same 810 crowded images by changes in hits.",
              "Swapped means equal counts with a different hit set. Unchanged means identical hits. Each distinct component counts once.",
              "Bars show the share of images with fewer, equal or more correct pixels in each row. Net pixels sums signed changes in correct counts.",
              "The last column uses the symmetric split of full mIoU. Changes on one image may involve different pixels. No causal link follows.")
    p.note(f, .05, .743, "Images by change in hits", 11.6, p.INK, True)
    p.note(f, .322, .743, "Components", 11.1, p.INK, True, "center")
    p.note(f, .525, .743, "Images by change in correct pixels", 11.2, p.INK, True, "center")
    p.note(f, .744, .743, "Support", 11.1, p.INK, True, "center")
    p.note(f, .876, .743, "Signed change", 11.1, p.INK, True, "center")
    for a, b in ((.05, .267), (.279, .368), (.389, .67), (.695, .793), (.806, .948)):
        p.rule(f, a, b, .721)
    for x, label in ((.05, "Reference"), (.16, "Hit set")):
        p.note(f, x, .691, label, 10.4, p.MUTED, True)
    for x, label in ((.251, "n"), (.301, "Gained"), (.352, "Lost"), (.459, "Within row"),
                     (.744, "Valid pixels"), (.849, "Net pixels"), (.921, "mIoU pp")):
        p.note(f, x, .691, label, 10, p.MUTED, True, "center")
    signs = ((.556, "down", p.RUST), (.607, "flat", p.MUTED), (.656, "up", p.PINE))
    for x, key, color in signs:
        p.note(f, x, .691, key.title(), 10, color, True, "center")
    for j, (k, reference) in enumerate((("live", "Live exchange"), ("initial", "Untouched"))):
        for q, seed in enumerate(_SEEDS):
            top = .645-.117*(2*j+q)
            if not q:
                _box(f, .046, top-.094, .907, .109, p.LIGHT, .61)
            p.note(f, .05, top-.023, reference, 10.8, p.INK, True)
            p.note(f, .05, top-.058, "Seed "+seed, 10.2, p.MUTED, True)
            for i, (name, label) in enumerate(_TURNS):
                t = data[seed][k]["turnover"][name]
                y = top-.0265*i
                p.note(f, .16, y, label, 10.1, p.INK, False)
                for x, field in ((.251, "n"), (.301, "gained"), (.352, "lost"), (.744, "pixels")):
                    p.note(f, x, y, f"{t[field]:,}", 10, p.INK, field == "n", "center")
                start = .389
                for x, key, color in signs:
                    w = .136*t[key]/t["n"] if t["n"] else 0
                    _box(f, start, y-.008, w, .016, color)
                    start += w
                    p.note(f, x, y, f"{t[key]:,}", 10.1, color, True, "center")
                p.note(f, .876, y, _fmt(t["net_pixels"], 0), 9.9, p.INK, False, "right")
                p.note(f, .948, y, _fmt(t["ratio"], 4), 10.2, p.INK, True, "right")
    p.note(f, .05, .183, "Rows group images after selection. For each comparison, the four pp values sum to the symmetric 6+ contribution before rounding.",
           10.4, p.MUTED)
    return f


_PAGES = (("attribution", _attribution), ("controls", _controls), ("games", _games),
          ("sensitivity", _sensitivity), ("turnover", _turns))


def render(data, out):
    """Validate normalized seed summaries and write five checked PNGs and a PDF to a fresh folder."""
    _validate(data)
    with p.mpl.rc_context(), p.document(out, "density-transfer", "PR55 | Component density and pooled mIoU") as save:
        for i, (name, draw) in enumerate(_PAGES, 1):
            f = draw(data)
            try:
                save(f, f"d{i:02d}-{name}")
            finally:
                p.plt.close(f)
