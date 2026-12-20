"""PR55 fixed calibration decision gallery, using the aggregate adapter only.

render(data, out) takes string keys '42' and '43'. Each cell supplies support,
ok, robust and actions. Calibration probes are fixed before training. The
two crowded cohorts overlap. Each effects record supplies a signed component
count (net), its estimate per 100 of all 8,489 eligible components, and a
paired scene interval (low, high) computed upstream. We never subtract CI
endpoints. E exchanges one site, R replays the suffix. A positive original
minus alternative cross-entropy favors replacement. A positive spatial net
means more distinct components hit. The final score and layout diagnostics
describe the old pair, with no assumption it was a training decision.
"""

from numbers import Integral, Real
import math

import plates as p


_SEEDS = ("42", "43")
_ARMS = (("control", "Task only"), ("exchange", "Frozen E"), ("replay", "Frozen R"),
         ("live_exchange", "Live E"), ("live_replay", "Live R"))
_GROUPS = (("ok", "Legal"), ("robust", "Confirmed"))
_COMPARISONS = (("E", "E − original"), ("R", "R − original"), ("cascade", "R − E"))
_SIGNS = ("aligned", "opposed", "ties", "flat")
_ACTIONS = ("n", "preferred", "ties", "available", "chosen", "match", "any_preferred", "any_other")
_GEOM = ("n", "added", "lost", "different", "positive", "negative", "newsites")
_SWITCHES = (("switchE", "RE − EE", "Use R rule on E"),
             ("switchR", "RR − ER", "Use R rule on R"),
             ("joint", "RR − EE", "Change both"),
             ("room", "BR − RR", "Unused room on R"))
_COMPONENTS = 8489


def _need(cond, message):
    if not cond:
        raise ValueError(message)


def _int(v, upper, lower=0):
    _need(isinstance(v, Integral) and not isinstance(v, bool) and lower <= v <= upper,
          "Invalid aggregate count")
    return int(v)


def _ci(rec):
    n = _int(rec["net"], _COMPONENTS, -_COMPONENTS)
    est, lo, hi = (rec[k] for k in ("estimate", "low", "high"))
    _need(all(isinstance(v, Real) and not isinstance(v, bool) and math.isfinite(v)
              for v in (est, lo, hi)) and -100.00000001 <= lo <= hi <= 100.00000001,
          "Invalid coverage interval")
    _need(math.isclose(est, 100*n/_COMPONENTS, abs_tol=1e-8), "Expected percentage points of all components")
    return n


def _support(s):
    _need(tuple(_int(s[k], limit) for k, limit in
                (("total", 2019), ("crowded", 810), ("components", _COMPONENTS))) == (2019, 810, _COMPONENTS),
          "Wrong calibration panel")
    for a, b, c in (("total", "eligible", "robust"), ("crowded", "eligible_crowded", "robust_crowded")):
        _int(s[c], _int(s[b], s[a]))
    outer = [s[k] for k in ("total", "eligible", "robust")]
    inner = [s[k] for k in ("crowded", "eligible_crowded", "robust_crowded")]
    sizes = [int(a)-int(b) for a, b in zip(outer, inner)]
    _need(sizes[0] >= sizes[1] >= sizes[2] >= 0, "Inconsistent nested support")


def _cohort(v, n, confirmed):
    geom = v["geometry"]
    change = {}
    for k, _ in _COMPARISONS:
        size, added, lost, different, pos, neg, moved = (
            _int(geom[k][field], _COMPONENTS if field in ("added", "lost") else n) for field in _GEOM)
        _need(size == n and pos+neg <= different <= moved and added+lost <= _COMPONENTS
              and different <= added+lost and added >= different-neg and lost >= different-pos
              and (different > 0 or added+lost == 0), "Inconsistent spatial counts")
        change[k] = added-lost
    _need(change["R"]-change["E"] == change["cascade"], "Invalid cascade net")
    for k in ("EE", "RR", "ER"):
        aligned, opposed, ties, flat = (_int(v["agreement"][k][j], n) for j in _SIGNS)
        g = geom[k[-1]]
        _need(aligned+opposed+ties+flat == n and flat == n-int(g["positive"])-int(g["negative"])
              and (not confirmed or ties == 0), "Invalid agreement partition")
    if confirmed:
        agree = v["agreement"]
        _need(geom["cascade"]["newsites"] == n and agree["RR"]["aligned"] == agree["ER"]["opposed"],
              "Confirmed reversals must change site sets and reverse signs")
    nets = {key: _ci(v["effects"][key]) for key in
            ("EE", "RE", "AE", "BE", "ER", "RR", "AR", "BR", "switchE", "switchR", "joint", "room")}
    for k in ("E", "R"):
        e, r, a, best = (nets[prefix+k] for prefix in "ERAB")
        g = geom[k]
        _need(a == change[k] and max(e, r, a, int(g["positive"])) <= best <= g["added"]
              and min(e, r) >= a-best and (g["positive"] or best == 0)
              and (g["negative"] or best == a), "Invalid proposal totals")
        if confirmed:
            _need(e+r == a, "Confirmed signs must select opposite choices")
    for key, left, right in (("switchE", "RE", "EE"), ("switchR", "RR", "ER"),
                             ("joint", "RR", "EE"), ("room", "BR", "RR")):
        _need(nets[key] == nets[left]-nets[right], "Invalid direction of paired difference")


def _actions(row, n):
    count, pref, ties, both, pick, match, plus, minus = (_int(row[k], n) for k in _ACTIONS)
    _need(count == n and pref+ties <= n and both >= pick >= match
          and plus+minus <= n and match <= plus and pick-match <= minus
          and match <= pref+ties and pick-match <= n-pref,
          "Invalid final score or selection counts")


def _validate(data):
    try:
        _need(set(data) == set(_SEEDS), "Expected both PR55 seeds")
        for seed in _SEEDS:
            cell = data[seed]
            support = cell["support"]
            _support(support)
            _cohort(cell["ok"], support["eligible_crowded"], False)
            _cohort(cell["robust"], support["robust_crowded"], True)
            for group, items, keys in (("geometry", ("E", "R", "cascade"), _GEOM),
                                       ("agreement", ("EE", "RR", "ER"), _SIGNS)):
                for item in items:
                    _need(all(cell["robust"][group][item][k] <= cell["ok"][group][item][k]
                              for k in keys), "Confirmed subset exceeds legal cohort")
            for arm, _ in _ARMS:
                outer, inner = (cell["actions"][scope][arm] for scope in ("all", "crowded"))
                _actions(outer, support["robust"])
                _actions(inner, support["robust_crowded"])
                rest = {k: int(outer[k])-int(inner[k]) for k in _ACTIONS}
                _actions(rest, int(support["robust"])-int(support["robust_crowded"]))
    except (TypeError, KeyError, OverflowError) as exc:
        raise ValueError("Incomplete signal aggregate") from exc


def _page(i, label, title, deck, reading, first, second):
    return p.page(reading, title, deck, label, i, len(_PAGES), (first, second),
                  series="K72   /   FIXED PROBES   ·   POST HOC")


def _box(f, x, y, w, h, color, alpha=1.):
    f.add_artist(p.Rectangle((x, y), w, h, transform=f.transFigure, facecolor=color,
                             edgecolor="none", alpha=alpha, zorder=-1))


def _pp(x, places=3):
    if not x:
        return "0"
    if abs(x) < 10**-places:
        return f"{x:+.1e}".replace("e-0", "e-").replace("-", "−")
    return p.signed(x, places)


def _bounds(c, places=3):
    return f"[{_pp(c['low'], places)}, {_pp(c['high'], places)}]"


def _rate(n, d):
    return f"{100*n/d:.1f}%" if d else "—"


def _ink(x):
    return p.PINE if x > 0 else p.RUST if x < 0 else p.MUTED


def _support_page(data):
    f = _page(1, "Support", "Which fixed decisions reach crowded images?",
              "One attempt per image from the frozen PR53 panel. Both seeds reuse the same development images. The PR55 decision stands.",
              "The confirmed reversals are a subset of the legal, nonvoid pairs. Percentages use the full group above each bar.",
              "Exchange swaps one site. Replay forces that swap and rebuilds later picks. Opposite cross-entropy (CE) preferences define a reversal.",
              "Confirmation requires different sets and both margins above 0.0001 nats per valid pixel, with direction and margin checked in FP64.")
    for j, seed in enumerate(_SEEDS):
        x = .05 + .465*j
        s = data[seed]["support"]
        p.note(f, x, .726, "Seed "+seed, 15, p.INK, True)
        for i, (title, group, a, b) in enumerate((
                ("All calibration images", "total", "eligible", "robust"),
                ("Crowded images only", "crowded", "eligible_crowded", "robust_crowded"))):
            y = .651 - .24*i
            total = s[group]
            p.note(f, x, y, title, 12.4, p.INK, True)
            p.note(f, x+.43, y, f"{total:,} images", 11.8, p.MUTED, True, "right")
            p.rule(f, x, x+.43, y-.026)
            for k, (name, field) in enumerate((("Legal, nonvoid", a), ("Confirmed", b))):
                yy, n, color = y-.066-.062*k, s[field], p.COLORS[k]
                p.note(f, x, yy, name, 11.5, color, True)
                _box(f, x+.111, yy-.013, .193, .026, p.LIGHT)
                _box(f, x+.111, yy-.013, .193*n/total, .026, color)
                p.note(f, x+.358, yy, f"{n:,}", 12.1, p.INK, True, "right")
                p.note(f, x+.43, yy, _rate(n, total), 11.2, color, True, "right")
    p.note(f, .05, .205, "Crowded means at least six eligible components per image. The 810 images contain 8,489 components of 3–25 cells.", 11.4, p.MUTED)
    return f


def _blocks(f, data):
    """Twelve rows, in the same order on the geometry and agreement pages."""
    p.note(f, .05, .693, "Seed  /  cohort", 11, p.MUTED, True)
    for j, seed in enumerate(_SEEDS):
        for i, (scope, title) in enumerate(_GROUPS):
            group = 2*j+i
            y = .643-.119*group
            if group % 2 == 0:
                _box(f, .046, y-.086, .906, .105, p.LIGHT, .64)
            cell = data[seed][scope]
            n = cell["geometry"]["E"]["n"]
            p.note(f, .051, y-.014, seed+"   "+title, 11.3, p.COLORS[i], True)
            p.note(f, .051, y-.054, f"{n:,} images", 10.5, p.MUTED)
            yield cell, y, n


def _geometry(data):
    f = _page(2, "Physical change", "Which proposals change what gets hit?",
              "Exchange (E) and replay (R) force the same alternative. The R − E comparison isolates the changed suffix on that proposal.",
              "The Set and Hits columns count images with different site sets and hit identities. Equal counts can hide turnover.",
              "More, Even and Fewer split changed hit identities by net count. Added and Lost count distinct components, once per image.",
              "Bars share a scale across both seeds and both crowded cohorts. Every row applies the indicated change regardless of CE.")
    p.note(f, .161, .693, "Comparison", 11, p.MUTED, True)
    p.note(f, .402, .742, "Images", 12, p.INK, True, "center")
    p.note(f, .77, .742, "Distinct components", 12, p.INK, True, "center")
    columns = (.303, .365, .431, .495, .565, .821, .886, .946)
    for x, label in zip(columns, ("Set", "Hits", "More", "Even", "Fewer", "Lost", "Added", "Net")):
        p.note(f, x, .693, label, 10.7, p.MUTED, True, "right")
    x0 = .682
    p.note(f, x0-.01, .693, "Lost", 10.5, p.RUST, True, "right")
    p.note(f, x0+.01, .693, "Added", 10.5, p.PINE, True)
    peak = max(data[s][scope]["geometry"][k][a] for s in _SEEDS for scope, _ in _GROUPS
               for k, _ in _COMPARISONS for a in ("added", "lost")) or 1
    for cell, y, _ in _blocks(f, data):
        _box(f, x0-.0005, y-.083, .001, .102, p.MUTED)
        for i, (key, title) in enumerate(_COMPARISONS):
            g = cell["geometry"][key]
            yy = y-.034*i
            p.note(f, .161, yy, title, 11.2, p.INK, i == 2)
            n, pos, neg, a, b = (int(g[k]) for k in ("different", "positive", "negative", "added", "lost"))
            _box(f, x0-.081*b/peak, yy-.008, .081*b/peak, .016, p.RUST)
            _box(f, x0, yy-.008, .081*a/peak, .016, p.PINE)
            for x, value in zip(columns, (g["newsites"], n, pos, n-pos-neg, neg, b, a, a-b)):
                total = x == columns[-1]
                p.note(f, x, yy, _pp(value, 0) if total else f"{value:,}", 11.2,
                       _ink(value) if total else p.INK, total, "right")
    return f


def _agreement(data):
    f = _page(3, "Preference signs", "When does lower loss favor more hits?",
              "Compare the sign of original minus alternative cross-entropy (CE) with the change in crowded component hits.",
              "A flat hit count takes priority. Among nonflat cases, CE margins within ±0.000001 count as ties.",
              "The first letter supplies the CE sign. The second applies exchange (E) or replay (R). Confirmed ER and RR use opposite CE signs by design.",
              "Bars include all images in the row. Agreement on decisive cases divides aligned by aligned plus opposed. A dash means no support.")
    colors = (p.PINE, p.RUST, p.OCHRE, "#60768D")
    p.legend(f, list(zip(("Aligned", "Opposed", "CE tie", "Flat hits"), colors)), spacing=.138)
    p.note(f, .948, .733, "Counts and conditional agreement", 11.2, p.MUTED, True, "right")
    p.note(f, .169, .693, "Rule", 10.8, p.MUTED, True)
    p.note(f, .376, .693, "Share of the crowded cohort", 10.8, p.MUTED, True, "center")
    columns = (.599, .684, .752, .818)
    for x, label in zip(columns, ("Aligned", "Opposed", "CE tie", "Flat")):
        p.note(f, x, .693, label, 10.6, p.MUTED, True, "right")
    p.note(f, .946, .693, "On decisive", 10.6, p.MUTED, True, "right")
    for cell, y, n in _blocks(f, data):
        for j, name in enumerate(("EE", "RR", "ER")):
            yy, x = y-.034*j, .218
            p.note(f, .169, yy, name, 11.2, p.INK, True)
            counts = [int(cell["agreement"][name][k]) for k in _SIGNS]
            for end, value, color in zip(columns, counts, colors):
                w = .303*value/n if n else 0.
                _box(f, x, yy-.009, w, .018, color)
                x += w
                p.note(f, end, yy, f"{value:,}", 11, p.INK, False, "right")
            p.note(f, .946, yy, _rate(counts[0], sum(counts[:2])), 11.5, p.INK, True, "right")
    return f


def _proposals(data):
    f = _page(4, "Proposal opportunity", "What can one proposal per image change?",
              "The first letter sets the rule. The second applies direct exchange (E) or suffix replay (R). Net counts hits relative to the original.",
              "A always switches. B switches only for more hits, an upper bound using labels for this one proposal.",
              "E and R switch only for a CE drop above 0.000001. The point estimates use all 8,489 components, with zero change outside each cohort.",
              "Points and paired 95% intervals are in percentage points (pp). 20,000 paired draws use all 2,010 linked scenes (PCG64 seed 42).")
    p.legend(f, [("Legal, nonvoid", p.NAVY), ("Confirmed", p.PINE)], spacing=.155)
    p.note(f, .948, .733, "Crowded images only    /    positive means more hits", 11.4, p.MUTED, True, "right")
    keys = ("AE", "EE", "RE", "BE", "AR", "ER", "RR", "BR")
    peak = max(abs(data[s][scope]["effects"][k][v]) for s in _SEEDS for scope, _ in _GROUPS
               for k in keys for v in ("estimate", "low", "high")) or 1.
    for i, code in enumerate(keys):
        y = .622-.051*i-.015*(i >= 4)
        if i % 2 == 0:
            _box(f, .046, y-.025, .906, .05, p.LIGHT, .63)
        if i == 4:
            p.rule(f, .05, .948, y+.033)
        p.note(f, .05, y, code, 11.1, p.INK, True)
        p.note(f, .088, y, {"A":"Always", "B":"Best", "E":"CE on E", "R":"CE on R"}[code[0]],
               10.4, p.MUTED)
    p.note(f, .05, .682, "Code    Rule", 10.6, p.MUTED, True)
    for j, seed in enumerate(_SEEDS):
        x = .164+.403*j
        p.note(f, x, .682, "Seed "+seed, 12.5, p.INK, True)
        for dx, label in ((.171, "Net"), (.239, "pp"), (.381, "95% interval")):
            p.note(f, x+dx, .682, label, 10.6, p.MUTED, True, "right")
        ax = p.panel(f, x, .221, .125, .43)
        ax.set_facecolor("none")
        ax.set(xlim=(-peak*1.12, peak*1.12), ylim=(.221, .651), yticks=[])
        ax.set_xticks([-peak, 0, peak], [_pp(-peak), "0", _pp(peak)], fontsize=8.7)
        ax.axvline(0, color=p.MUTED, lw=.85, zorder=0)
        for i, code in enumerate(keys):
            for q, (scope, _) in enumerate(_GROUPS):
                y = .622-.051*i-.015*(i >= 4)+.012-.024*q
                rec = data[seed][scope]["effects"][code]
                color = p.COLORS[q]
                ax.hlines(y, rec["low"], rec["high"], lw=1.9, color=color)
                ax.scatter(rec["estimate"], y, s=37, c=color, marker=("o", "D")[q],
                           edgecolor=p.PAPER, lw=.6, zorder=3)
                p.note(f, x+.171, y, _pp(rec["net"], 0), 9.8, color, False, "right")
                p.note(f, x+.239, y, _pp(rec["estimate"]), 10, color, True, "right")
                p.note(f, x+.381, y, _bounds(rec), 9.8, p.INK, False, "right")
    return f


def _paired(data):
    f = _page(5, "Paired differences", "Separating the decision rule from its application",
              "Read each difference as first policy minus second. A positive value means the first policy hits more distinct components.",
              "Unused room compares the label-aware best choice with replay CE on the same replay proposal.",
              "The first letter chooses by exchange CE (E), replay CE (R) or more hits (B). The second applies exchange (E) or replay (R).",
              "Each interval uses the paired difference on 20,000 whole-scene draws. The cohorts overlap. These descriptive intervals are unadjusted.")
    peak = max(abs(data[s][scope]["effects"][k]["estimate"]) for s in _SEEDS
               for scope, _ in _GROUPS for k, _, _ in _SWITCHES) or 1.
    for i, (key, code, name) in enumerate(_SWITCHES):
        y = .596-.108*i
        p.note(f, .05, y+.016, code, 13, p.INK, True)
        p.note(f, .05, y-.018, name, 11.2, p.MUTED)
        for j, seed in enumerate(_SEEDS):
            x0 = .207 + .376*j
            if not i:
                p.note(f, x0+.178, .744, "Seed "+seed, 12.1, p.INK, True, "center")
                p.rule(f, x0, x0+.359, .717)
            for q, (scope, title) in enumerate(_GROUPS):
                x = x0+.088+.183*q
                if not i:
                    p.note(f, x, .683, title, 11.6, p.COLORS[q], True, "center")
                rec = data[seed][scope]["effects"][key]
                est = rec["estimate"]
                _box(f, x-.088, y-.05, .176, .1, _ink(est), .065+.16*abs(est)/peak)
                net = rec["net"]
                unit = "hit" if abs(net) == 1 else "hits"
                label = f"{_pp(net, 0)} {unit}   ·   {_pp(est)} pp"
                p.note(f, x, y+.015, label, 11.6, _ink(est), True, "center")
                p.note(f, x, y-.021, _bounds(rec), 10.6, p.INK, False, "center")
    p.note(f, .05, .19, "Crowded cohorts   /   percentage points of 8,489 components   /   paired 95% intervals   /   common shading scale", 10.7, p.MUTED)
    return f


def _expression(data):
    f = _page(6, "Final fits", "Do final heads express the old replay preference?",
              "Each column counts FP64-confirmed decisions. Score means the owner map strictly favors the old replay preference. Tie is exact.",
              "Both sites must be legal at the old slot under the final prefix for either Pick or Match to count.",
              "Pick counts either site at that slot. Match counts the replay-preferred site there. Any+ and Any− count preferred and other anywhere.",
              "Shading shows each count divided by n. The probes were fixed before training. Agreement cannot establish exposure or a causal pathway.")
    fields = (("Score", .116), ("Tie", .157), ("Both", .206), ("Pick", .255),
              ("Match", .307), ("Any+", .36), ("Any−", .413))
    for j, (scope, label) in enumerate((("all", "All confirmed"), ("crowded", "Crowded confirmed"))):
        left = .05+.465*j
        p.note(f, left, .742, label, 13.3, p.INK, True)
        p.note(f, left+.23, .742, "Registered slot", 10.8, p.NAVY, True, "center")
        p.note(f, left+.387, .742, "Anywhere", 10.8, p.VIOLET, True, "center")
        p.rule(f, left+.183, left+.332, .718, p.NAVY)
        p.rule(f, left+.336, left+.437, .718, p.VIOLET)
        p.note(f, left, .692, "Final fit", 10.9, p.MUTED, True)
        for name, dx in fields:
            p.note(f, left+dx, .692, name, 10.4, p.MUTED, True, "center")
        for i, seed in enumerate(_SEEDS):
            arms = data[seed]["actions"][scope]
            n = int(arms["control"]["n"])
            y = .645-.237*i
            p.note(f, left, y, f"Seed {seed}    /    n = {n:,}", 11.3, p.INK, True)
            p.rule(f, left+.129, left+.437, y)
            for k, (arm, title) in enumerate(_ARMS):
                yy = y-.041-.035*k
                p.note(f, left, yy, title, 11, p.INK, k == 0)
                for a, ((_, dx), key) in enumerate(zip(fields, _ACTIONS[1:])):
                    value = arms[arm][key]
                    color = p.PINE if a < 2 else p.NAVY if a < 5 else p.VIOLET
                    w = .038 if a < 2 else .046
                    _box(f, left+dx-w/2, yy-.016, w, .032, color, .04+(.22*value/n if n else 0.))
                    p.note(f, left+dx, yy, f"{value:,}", 10.9, p.INK, False, "center")
    p.note(f, .05, .186, "Task only uses no pair loss. Frozen and live refer to the source of exchange (E) or replay (R) training decisions.", 10.6, p.MUTED)
    return f


_PAGES = (("support", _support_page), ("geometry", _geometry), ("agreement", _agreement),
          ("proposals", _proposals), ("contrasts", _paired), ("expression", _expression))


def render(data, out):
    """Validate both seeds before writing six PNGs and credit-signal.pdf to a fresh folder."""
    _validate(data)
    with p.mpl.rc_context(), p.document(out, "credit-signal", "PR55 | Fixed CE probes and crowded coverage") as save:
        for i, (name, draw) in enumerate(_PAGES, 1):
            f = draw(data)
            try:
                save(f, f"s{i:02d}-{name}")
            finally:
                p.plt.close(f)
