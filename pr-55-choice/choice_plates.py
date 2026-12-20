"""Six aggregate-only plates for the fixed PR55 calibration choices.

render(data, out) consumes data[seed][arm][scope], with string seeds 42 and
43, the five final fits and scopes all / crowd. No input arrays or model
calls enter rendering. X is the old selection and Y the adjacent alternative.
P is the site favored by the original replay loss, even when P is X. Rival
means the other site. We transport a historical direction, never a current
loss. Counts for a single seed and fit are always kept together.

The full cohort comprises the pre-existing FP64-confirmed reversal cases.
Crowd is its nested subset with at least six eligible components. Rank is
the one-based position on the original owner map among sites available
after D2 suppression. Both rank histograms use final scores. The two
prefixes, original and fitted, end immediately before the old slot.

All hit changes are signed totals on each fit's both-eligible subset.
original_effect compares the two pre-fit layouts in preferred-minus-rival
order. forced_effect keeps the fitted prefix and greedily rebuilds suffixes
after forcing each member. vs_natural subtracts the unforced fitted layout
from the preferred force. These are changes in distinct hit counts only.
"""

from numbers import Integral

import plates as p


_FULL = {"42": 147, "43": 157}
_ARMS = (("control", "Task only"), ("exchange", "Frozen exchange"),
         ("replay", "Frozen replay"), ("live_exchange", "Live exchange"),
         ("live_replay", "Live replay"))
_COUNTS = ("n", "x", "y", "strict_x", "strict_y", "ties_x", "ties_y",
           "both", "winner", "rival", "third", "preferred_any", "original_effect",
           "forced_effect", "vs_natural", "forced_gain", "forced_loss", "change_count")
_DELTAS = ("original_effect", "forced_effect", "vs_natural")
_HIST = ("old_rank", "rank")
_RANK_COLORS = (p.PINE, p.NAVY, p.VIOLET, p.OCHRE, "#92A5BA", p.RUST)
_CHOICE_COLORS = (p.RUST, p.OCHRE, "#889CB2", p.VIOLET, p.PINE)


def _need(ok, msg):
    if not ok:
        raise ValueError(msg)


def _integer(x):
    _need(isinstance(x, Integral) and not isinstance(x, bool), "Counts must be integers")
    return int(x)


def _row(raw):
    # Allowlist fields and cast before any subtraction, including uint inputs.
    c = {k: _integer(raw[k]) for k in _COUNTS}
    for k in _HIST:
        c[k] = tuple(_integer(v) for v in raw[k])
    return c


def _check(c):
    n, b = c["n"], c["both"]
    _need(all(c[k] >= 0 for k in _COUNTS if k not in _DELTAS), "Negative count or invalid subset")
    _need(c["x"]+c["y"] == n and c["strict_x"]+c["ties_x"] <= c["x"]
          and c["strict_y"]+c["ties_y"] <= c["y"], "Inconsistent replay directions")
    for k in _HIST:
        _need(len(c[k]) == 6 and min(c[k]) >= 0 and sum(c[k]) == n, "Invalid preferred rank histogram")
    strict = c["strict_x"]+c["strict_y"]
    ties = c["ties_x"]+c["ties_y"]
    first, blocked = c["rank"][0], c["rank"][-1]
    _need(c["old_rank"][-1] == 0 and c["old_rank"][0] <= strict+ties,
          "Impossible rank on the original prefix")
    _need(c["winner"]+c["rival"]+c["third"] == b <= n-blocked,
          "Inconsistent both-eligible outcomes")
    _need(c["winner"] <= strict+ties and c["rival"] <= n-strict
          and c["winner"] <= first <= c["winner"]+n-blocked-b,
          "Inconsistent competition at the old slot")
    _need(first <= c["preferred_any"] <= n-c["rival"], "Invalid K72 membership")
    gained, lost, changed = c["forced_gain"], c["forced_loss"], c["change_count"]
    _need(changed <= b and changed <= gained+lost and max(gained, lost) <= 72*b
          and gained-lost == c["forced_effect"] and abs(gained-lost) <= 72*changed,
          "Invalid forced turnover")
    _need(abs(c["original_effect"]) <= 72*b and abs(c["vs_natural"]) <= 72*(b-c["winner"]),
          "Invalid component comparison support")


def _validated(data):
    try:
        _need(set(data) == set(_FULL), "Expected seeds 42 and 43")
        view = {}
        for seed, size in _FULL.items():
            view[seed] = {}
            cohort = None
            for arm, _ in _ARMS:
                pair = {k: _row(data[seed][arm][k]) for k in ("all", "crowd")}
                full, crowd = pair["all"], pair["crowd"]
                _check(full)
                _check(crowd)
                _need(full["n"] == size, "Wrong fixed reversal cohort")
                # Every count is additive, including the signed component sums.
                rest = {k: full[k]-crowd[k] for k in _COUNTS}
                for k in _HIST:
                    rest[k] = tuple(a-b for a, b in zip(full[k], crowd[k], strict=True))
                _check(rest)
                support = tuple(c[k] for c in (full, crowd) for k in ("n", "x", "y"))
                if cohort is None:
                    cohort = support
                _need(support == cohort, "Replay directions changed across fits")
                view[seed][arm] = pair
        return view
    except (KeyError, TypeError, IndexError, OverflowError) as exc:
        raise ValueError("Incomplete choice summary") from exc


def _directions(c):
    """Strict agreement within each direction, half-tie balanced rate, X leads."""
    x = c["strict_x"]/c["x"] if c["x"] else None
    y = c["strict_y"]/c["y"] if c["y"] else None
    avg = None
    if x is not None and y is not None:
        avg = ((c["strict_x"]+.5*c["ties_x"])/c["x"]
               + (c["strict_y"]+.5*c["ties_y"])/c["y"])/2
    lead = c["strict_x"]+c["y"]-c["strict_y"]-c["ties_y"]
    return x, y, avg, lead


def _partition(c):
    """D2 can remove either site. Restrict the three slot outcomes to intact pairs."""
    blocked = c["rank"][-1]
    return blocked, c["n"]-blocked-c["both"], c["third"], c["rival"], c["winner"]


def _pct(x):
    return "—" if x is None else f"{100*x:.1f}%"


def _signed(n):
    return p.signed(n, 0) if n else "0"


def _page(i, section, title, deck, read, a, b):
    return p.page(read, title, deck, section, i, len(_PAGES), (a, b),
                  series="K72   /   FIXED CHOICES   ·   POST HOC")


def _rows(data, scope="all"):
    for i, (arm, label) in enumerate(_ARMS):
        for j, seed in enumerate(_FULL):
            yield 2*i+j, label, seed, data[seed][arm][scope]


def _box(f, x, y, width, height, color, alpha=1.):
    f.add_artist(p.Rectangle((x, y), width, height, transform=f.transFigure,
                             facecolor=color, edgecolor="none", zorder=-2, alpha=alpha))


def _head(f, y):
    p.note(f, .05, y, "Final fit", 10.7, p.MUTED, True)
    p.note(f, .178, y, "Seed", 10.6, p.MUTED, True, "center")


def _left(f, i, label, seed, y, dy):
    if i % 2 == 0:
        live = label.startswith("Live ")
        if live:
            _box(f, .041, y-dy/2-.013, .003, .026, p.PINE)
        p.note(f, .05, y-dy/2, label, 10.9, p.INK, live)
        if i:
            p.rule(f, .05, .948, y+dy/2)
    p.note(f, .178, y, seed, 10.6, p.MUTED, True, "center")


def _stack(f, x, y, width, height, counts, colors):
    total = sum(counts)
    for n, color in zip(counts, colors, strict=True):
        w = width*n/total if total else 0.
        _box(f, x, y-height/2, w, height, color)
        x += w


def _signed_axis(f, left, width, peak):
    peak = peak or 1
    ax = p.panel(f, left, .223, width, .43)
    ax.set(xlim=(-1.1*peak, 1.1*peak), ylim=(.223, .653), yticks=[])
    ax.set_facecolor("none")
    ax.set_xticks([-peak, 0, peak], [_signed(-peak), "0", _signed(peak)], fontsize=9.1)
    ax.axvline(0, color=p.MUTED, lw=.9, zorder=0)
    return ax


def _direction(data):
    f = _page(1, "Score direction", "Does the owner map still favor the original site?",
              "X is the original pick. Y is its neighbor. The replay preference comes from the original loss on FP64-confirmed reversals.",
              "Balance gives each direction equal weight and exact ties half credit. Always favoring X gives 50% when both strata exist.",
              "Blue and green dots show strict X and Y agreement before masking. Diamonds show the balanced mean. A dash indicates an absent direction.",
              "Each seed reuses its own pre-fit calibration probes across all five fits. Frozen and live refer to training labels. The probes were separate from training.")
    _head(f, .678)
    for a, b, label in ((.206, .39, "Raw score counts"), (.406, .516, "Replay favors X"),
                        (.532, .644, "Replay favors Y"), (.66, .948, "Strict agreement and balanced mean")):
        p.note(f, (a+b)/2, .735, label, 11.4, p.INK, True, "center")
        p.rule(f, a, b, .71)
    for x, label in ((.219, "n"), (.269, "X > Y"), (.319, "Y > X"), (.37, "Tie"),
                     (.444, "Strict / X"), (.505, "Tie"), (.57, "Strict / Y"), (.632, "Tie"),
                     (.77, "X and Y by direction"), (.921, "Balance")):
        p.note(f, x, .679, label, 10, p.MUTED, True, "center")
    ax = p.panel(f, .666, .223, .216, .432)
    ax.set_facecolor("none")
    ax.set(xlim=(-.025, 1.025), ylim=(.223, .655), yticks=[])
    ax.set_xticks([0, .5, 1], ["0%", "50%", "100%"], fontsize=9.2)
    ax.axvline(.5, lw=1.2, ls="--", color=p.MUTED)
    for i, name, s, c in _rows(data):
        y = .628-.042*i
        _left(f, i, name, s, y, .042)
        rx, ry, bal, xlead = _directions(c)
        ties = c["ties_x"]+c["ties_y"]
        counts = (c["n"], xlead, c["n"]-xlead-ties, ties)
        for x, total in zip((.219, .269, .319, .37), counts):
            p.note(f, x, y, str(total), 11.2, p.INK, x == .269, "center")
        for k, x, color in (("x", .444, p.NAVY), ("y", .57, p.PINE)):
            label = f"{c['strict_'+k]} / {c[k]}"
            p.note(f, x, y, label, 10.5, color, True, "center")
            p.note(f, x+.061, y, str(c["ties_"+k]), 10.5, p.MUTED, False, "center")
        for v, color, offset in ((rx, p.NAVY, .006), (ry, p.PINE, -.006)):
            if v is not None:
                ax.scatter(v, y+offset, color=color, edgecolor=p.PAPER, s=40, lw=.65, zorder=3)
        if bal is not None:
            ax.scatter(bal, y, color=p.VIOLET, marker="D", edgecolor=p.PAPER, s=51, lw=.7, zorder=4)
        p.note(f, .921, y, _pct(bal), 11.2, p.VIOLET, True, "center")
    return f


def _ranks(data):
    f = _page(2, "Rank competition", "Where does the replay-preferred site rank?",
              "Use the same final scores at the old slot. Change only the earlier picks from the original prefix to the fitted prefix.",
              "Rank 1 wins among all eligible sites. A blocked site has no eligible rank. The old prefix leaves both options eligible.",
              "Earlier picks exclude themselves and all sites within one grid step along both axes. The lower flat site index wins an exact score tie.",
              "Each bar includes the full seed cohort. These are rank distributions. Individual movements between bins cannot be read from their totals.")
    bins = ("1", "2", "3–5", "6–18", "19+", "Blocked")
    p.legend(f, [(f"Rank {bins[0]}", p.PINE), ("2", p.NAVY), ("3–5", p.VIOLET),
                 ("6–18", p.OCHRE), ("19+", p.MUTED), ("Blocked", p.RUST)], spacing=.089)
    p.note(f, .947, .733, "Counts by eligible rank or exclusion", 11.1, p.INK, True, "right")
    _head(f, .684)
    xs = (.596, .643, .692, .745, .795, .855)
    for x, label in zip((.231, .423, *xs, .925), ("Prefix", "Share of all probes", *bins, "Eligible")):
        p.note(f, x, .684, label, 10.1, p.MUTED, True, "center")
    for i, name, s, c in _rows(data):
        y = .637-.047*i
        _left(f, i, name, s, y, .047)
        for j, (field, title) in enumerate((("old_rank", "Original"), ("rank", "Fitted"))):
            yy, counts = y+.0106-.0212*j, c[field]
            p.note(f, .231, yy, title, 9.8, p.INK, bool(j), "center")
            _stack(f, .271, yy, .292, .015, counts, _RANK_COLORS)
            for x, count in zip(xs, counts):
                p.note(f, x, yy, str(count), 10, p.INK, bool(j), "center")
            p.note(f, .925, yy, str(c["n"]-counts[-1]), 10, p.NAVY, True, "center")
    return f


def _choice(data):
    f = _page(3, "Natural choices", "What happens to the pair at the original slot?",
              "P is the site preferred by pre-fit replay. The rival is the other member of the pair. Each bar partitions all probes under the fitted prefix.",
              "Only the last three segments have both sites available. A third site can win even when the score favors P over its rival.",
              "P blocked includes prior selection of P. Only P means P remains eligible but the rival does not. Both sums the three slot outcomes.",
              "Any counts P anywhere among the 72 natural picks, including an earlier slot. This overlaps the bar categories. Counts use no forced choices.")
    colors = (p.RUST, p.OCHRE, p.MUTED, p.VIOLET, p.PINE)
    p.legend(f, list(zip(("P blocked", "Only P", "Third wins", "Rival wins", "P wins"), colors)), spacing=.125)
    p.note(f, .948, .733, "Counts per fit", 11.3, p.INK, True, "right")
    _head(f, .671)
    xs = (.548, .614, .679, .731, .784, .855, .923)
    for x, label in zip((.225, .37, *xs), ("n", "Observed outcome", "P blocked", "Only P",
                                                    "Third", "Rival", "P wins", "Both", "Any")):
        p.note(f, x, .671, label, 10.2, p.MUTED, True, "center")
    for i, name, s, c in _rows(data):
        y = .626-.045*i
        _left(f, i, name, s, y, .045)
        p.note(f, .225, y, str(c["n"]), 10.6, p.INK, True, "center")
        counts = _partition(c)
        _stack(f, .258, y, .238, .025, counts, _CHOICE_COLORS)
        _box(f, .649, y-.019, .164, .038, "#E8F4F2")
        for j, (x, v) in enumerate(zip(xs, (*counts, c["both"], c["preferred_any"]))):
            p.note(f, x, y, str(v), 11.3, colors[j] if j < 5 else p.INK, j in (4, 5, 6), "center")
    return f


def _effect(data):
    f = _page(4, "Forced layouts", "How do the two forced choices change component hits?",
              "Signed totals compare distinct component hits where both sites remain eligible. Positive means more hits for the historically preferred choice.",
              "The fitted comparison forces each site at the old slot and rebuilds all later picks. Natural uses the unforced fitted layout.",
              "Pre-fit uses the original and replay layouts on the same probes as the fitted comparison. The eligible probes vary by fit. A dash means no support.",
              "Both forces keep the fitted prefix and scores fixed. These geometric differences cannot establish a change in loss or segmentation quality.")
    p.legend(f, [("Pre-fit", p.NAVY), ("Fitted", p.PINE)], spacing=.102)
    p.note(f, .469, .733, "Preferred minus rival", 11.7, p.INK, True, "center")
    p.note(f, .811, .733, "Fitted preferred minus natural", 11.7, p.VIOLET, True, "center")
    p.rule(f, .28, .652, .707)
    p.rule(f, .675, .948, .707)
    _head(f, .675)
    for x, label in ((.235, "Both / n"), (.395, "Component hits"), (.552, "Pre-fit"),
                     (.622, "Fitted"), (.773, "Component hits"), (.922, "Total")):
        p.note(f, x, .675, label, 10.6, p.MUTED, True, "center")
    peak = max(abs(c[k]) for _, _, _, c in _rows(data) for k in _DELTAS)
    pair = _signed_axis(f, .281, .228, peak)
    natural = _signed_axis(f, .675, .204, peak)
    for i, name, s, c in _rows(data):
        y = .626-.042*i
        _left(f, i, name, s, y, .042)
        p.note(f, .235, y, f"{c['both']} / {c['n']}", 10.3, p.MUTED, True, "center")
        a, b, v = (c[k] for k in _DELTAS)
        if c["both"]:
            pair.plot((a, b), (y+.006, y-.006), color=p.MUTED, lw=1.2)
            for j, score in enumerate((a, b)):
                pair.scatter(score, y+.006-.012*j, c=p.COLORS[j], marker=("o", "D")[j],
                             edgecolor=p.PAPER, lw=.7, s=48, zorder=3)
            natural.barh(y, v, height=.021, color=p.VIOLET)
            natural.scatter(v, y, s=23, color=p.VIOLET, zorder=3)
        for x, value, color in ((.552, a, p.NAVY), (.622, b, p.PINE), (.922, v, p.VIOLET)):
            p.note(f, x, y, _signed(value) if c["both"] else "—", 11.3, color, True, "center")
    return f


def _turnover(data):
    f = _page(5, "Component turnover", "A small net change can conceal gains and losses",
              "Compare the two forced layouts on fitted scores. Gained components appear only under the preferred force. Lost ones appear only under its rival.",
              "A probe can gain one region and lose another without changing its hit count. Count each distinct component once per image.",
              "Net equals gained minus lost. The right bar counts probes with different numbers of hits, divided by all both-eligible probes in that fit.",
              "The totals include component swaps at equal counts. These columns alone cannot count probes with such swaps. A dash means no support.")
    p.legend(f, [("Lost", p.RUST), ("Gained", p.PINE)], x=.221, spacing=.097)
    p.note(f, .533, .731, "Distinct components", 11.5, p.INK, True, "center")
    p.note(f, .811, .731, "Probes with a different hit count", 11.5, p.NAVY, True, "center")
    p.rule(f, .204, .642, .707)
    p.rule(f, .656, .948, .707)
    _head(f, .673)
    for x, label in ((.324, "Losses left, gains right"), (.474, "Lost"), (.542, "Gained"),
                     (.61, "Net"), (.714, "Changed / both"), (.838, "Share"), (.927, "%")):
        p.note(f, x, .673, label, 10.2, p.MUTED, True, "center")
    peak = max(max(c["forced_gain"], c["forced_loss"]) for _, _, _, c in _rows(data))
    ax = _signed_axis(f, .207, .23, peak)
    for i, name, s, c in _rows(data):
        y = .626-.042*i
        _left(f, i, name, s, y, .042)
        b, diff = c["both"], c["change_count"]
        loss, gain = c["forced_loss"], c["forced_gain"]
        if b:
            ax.barh(y, -loss, height=.022, color=p.RUST)
            ax.barh(y, gain, height=.022, color=p.PINE)
            _box(f, .781, y-.01, .11, .02, p.LIGHT)
            _box(f, .781, y-.01, .11*diff/b, .02, p.NAVY)
        for x, v, color in ((.474, f"{loss:,}", p.RUST), (.542, f"{gain:,}", p.PINE),
                            (.61, _signed(gain-loss), p.INK)):
            p.note(f, x, y, v if b else "—", 11.2, color, True, "center")
        p.note(f, .714, y, f"{diff} / {b}", 10.8, p.INK, False, "center")
        p.note(f, .927, y, _pct(diff/b if b else None), 10.9, p.NAVY, True, "center")
    return f


def _crowd(data):
    f = _page(6, "Crowded subset", "From the old preference to the fitted choice",
              "Crowded images have at least six eligible components. Each seed’s probes are a subset of its fixed reversals. P is the replay-preferred site.",
              "Both counts pairs still available at the old slot. Only those pairs enter the slot outcomes and the three geometric totals.",
              "Balance weights X and Y directions equally. Old and Fit count P ranked first under each prefix. Block counts P blocked under the fitted prefix.",
              "Old and Forced compare preferred minus rival hits. Natural subtracts unforced hits from forced preferred hits. These counts leave the PR55 decision unchanged.")
    for a, b, title in ((.201, .347, "Fixed probes"), (.36, .504, "P rank"), (.516, .716, "Slot counts"),
                        (.731, .948, "Signed component totals")):
        p.note(f, (a+b)/2, .736, title, 11.3, p.INK, True, "center")
        p.rule(f, a, b, .707)
    _head(f, .674)
    xs = (.22, .266, .321, .38, .43, .48, .538, .589, .642, .696, .764, .841, .919)
    fields = ("n", "X / Y", "Balance", "Old", "Fit", "Block", "Both", "P wins", "Rival", "Third",
              "Old", "Forced", "Natural")
    for x, title in zip(xs, fields):
        p.note(f, x, .674, title, 9.9, p.MUTED, True, "center")
    peak = max(abs(c[k]) for _, _, _, c in _rows(data, "crowd") for k in _DELTAS) or 1
    for i, name, s, c in _rows(data, "crowd"):
        y = .628-.044*i
        _left(f, i, name, s, y, .044)
        n = c["n"]
        for x, val in zip(xs[:3], (str(n), f"{c['x']}/{c['y']}", _pct(_directions(c)[2]))):
            p.note(f, x, y, val, 10.3, p.INK, x == xs[2], "center")
        ranks = (c["old_rank"][0], c["rank"][0], c["rank"][-1])
        slot = (c["both"], c["winner"], c["rival"], c["third"])
        for x, v in zip(xs[3:10], (*ranks, *slot)):
            if n:
                _box(f, x-.023, y-.019, .046, .038, p.NAVY, .045+.22*v/n)
            p.note(f, x, y, str(v), 10.8, p.INK, x == xs[6], "center")
        for x, key in zip(xs[10:], _DELTAS):
            val = c[key]
            color = p.PINE if val > 0 else p.RUST if val < 0 else p.MUTED
            if c["both"]:
                _box(f, x-.035, y-.019, .07, .038, color, .055+.17*abs(val)/peak)
            p.note(f, x, y, _signed(val) if c["both"] else "—", 11.2, color, True, "center")
    p.note(f, .051, .187, "Blue shading uses the full crowded cohort within each seed. A dash marks an empty direction or force comparison.", 10.7, p.MUTED)
    return f


_PAGES = (("direction", _direction), ("ranks", _ranks), ("choice", _choice),
          ("effect", _effect), ("turnover", _turnover), ("crowd", _crowd))


def render(data, out):
    """Write six checked PNGs and choice.pdf to a fresh directory."""
    view = _validated(data)
    with p.mpl.rc_context(), p.document(out, "choice", "PR55 | Fixed choices under fitted selectors") as save:
        for i, (name, draw) in enumerate(_PAGES, 1):
            f = draw(view)
            try:
                save(f, f"q{i:02d}-{name}")
            finally:
                p.plt.close(f)
