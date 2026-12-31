"""Pure offline diagnostic functions. No model, network or training interface."""

import math
from itertools import product

import numpy as np

from tools.oi_mask_audit import SIZE, THRESHOLD, N, agrees, point
from tools.synthetic_blind import overlap
from tools.vg_retired_draw import require

SOURCES = ("displaced", "incumbent", "noun", "generic")
PRIMARY = ("priority", "repair_top", "repair_generic")
CONTRASTS = (*PRIMARY, "exact_gain", "assigned_room", "rejected_valid")


def where(pt, mask, order):
    """Return -1 missing, 0 background, 1 or 2 in request-relative order."""
    if pt is None:
        return -1
    require(len(pt) == 2 and all(0 <= v < SIZE for v in pt), "bad point")
    label = int(mask[math.floor(pt[1]), math.floor(pt[0])])
    return 0 if label == 0 else 1 + order.index(label - 1)


def opportunities(labels):
    """Each row represents a color request. Columns are top and saved alternate."""
    require(
        len(labels) == 2
        and all(len(row) == 2 for row in labels)
        and all(v in (-1, 0, 1, 2) for row in labels for v in row),
        "invalid slots",
    )
    pairs = list(product(*labels))
    top = pairs[0]
    hits = [int(v == (1, 2)) for v in pairs]
    a = hits[0]
    r = int(top == (2, 1))
    collapsed = int(top[0] > 0 and top[0] == top[1])
    f = max(hits)
    m = int(bool(f) or (2, 1) in pairs)
    u = int({1, 2} <= set(labels[0]) | set(labels[1]))
    require(a <= f <= m <= u and a + r <= m, "incorrect reachability")
    parts = dict.fromkeys(("wrong_only", "right_only", "both_alt", "neither"), 0)
    if collapsed:
        right = top[0] - 1
        wrong = 1 - right
        which = [i for i in (wrong, right) if labels[i][1] == 3 - top[0]]
        name = (
            "neither"
            if not which
            else "both_alt"
            if len(which) == 2
            else ("wrong_only" if which[0] == wrong else "right_only")
        )
        parts[name] = 1
        require(m == u and f == int(wrong in which) and m == int(bool(which)), "collapse mismatch")
    return {
        "top": a,
        "reversed": r,
        "collapsed": collapsed,
        "residual": 1 - a - r - collapsed,
        "order_mean": (a + r) / 2,
        "assigned": f,
        "matching": m,
        "union": u,
        "first_alt": hits[2],
        "second_alt": hits[1],
        "two_alt": hits[3],
        "collapsed_saved": collapsed * f,
        "collapsed_extra": collapsed * (m - f),
        "outside_saved": (1 - a - r - collapsed) * f,
        "reversal_saved": r * f,
        **parts,
    }


def collision(tops):
    return all(p is not None for p in tops) and overlap(tops[0]["box"], tops[1]["box"]) > 0.50


def choose(tops, alternate, keep):
    """This decision must not see a target, mask, pointer, prompt or confidence."""
    require(len(tops) == 2 and keep in (0, 1), "bad incumbent")
    if not collision(tops) or alternate is None or overlap(tops[keep]["box"], alternate["box"]) > 0.50:
        return tops, False
    picked = list(tops)
    picked[1 - keep] = alternate
    return picked, True


def repair_choices(proposals, noun, generic):
    tops = [p[0] for p in proposals]
    result = {key: [] for key in SOURCES}
    for k in (0, 1):
        options = [proposals[1 - k][1], proposals[k][1], noun[1], generic[1]]
        for key, alt in zip(SOURCES, options, strict=True):
            selected, changed = choose(tops, alt, k)
            result[key].append((selected, changed, alt is not None))
    return result


def verification(pts, pointer, correct, pointer_correct):
    """Partition errors in the unmodified verifier, with inclusive threshold ties."""
    require(len(pts) == len(pointer) == 2, "bad paired points")
    rad = THRESHOLD * math.hypot(SIZE, SIZE)
    missing = any(p is None for p in (*pts, *pointer))
    d = s1 = s2 = False
    if not missing:
        d = any(math.dist(a, b) > rad for a, b in zip(pts, pointer, strict=True))
        s1 = math.dist(*pts) < rad
        s2 = math.dist(*pointer) < rad
    s = s1 or s2
    accepted = not (missing or d or s)
    require(accepted == agrees(pts, pointer), "verifier drift")
    fn = correct and not accepted
    out = {
        "tp": accepted and correct,
        "fp": accepted and not correct,
        "fn": fn,
        "tn": not accepted and not correct,
        "distance": fn and d and not s,
        "separation": fn and s and not d,
        "joint": fn and d and s,
        "missing": fn and missing,
        "detector_close": fn and s1,
        "pointer_close": fn and s2,
        "pointer_correct": fn and pointer_correct,
        "extra_fp_without_distance": not correct and d and not s,
        "extra_fp_without_separation": not correct and s and not d,
    }
    require(sum(out[k] for k in ("distance", "separation", "joint", "missing")) == fn, "FN partition")
    return {k: int(v) for k, v in out.items()}


def photo(proposals, noun, generic, pointer, mask, order):
    decisions = repair_choices(proposals, noun, generic)

    def locate(p):
        return where(point(p), mask, order)

    def hits(boxes):
        return [locate(b) for b in boxes] == [1, 2]

    labels = [[locate(p) for p in choices] for choices in proposals]
    reach = opportunities(labels)
    reach["available"] = sum(row[1] is not None for row in proposals)
    tops = [row[0] for row in proposals]
    trigger = collision(tops)
    a = reach["top"]
    rates = {}
    for key, choices in decisions.items():
        correct = sum(int(hits(s)) for s, _, _ in choices) / 2
        rates[key] = {
            "offered": sum(int(available and trigger) for _, _, available in choices) / 2,
            "changed": sum(int(change) for _, change, _ in choices) / 2,
            "success": correct,
            "rescues": correct * (1 - a),
            "harms": a * (1 - correct),
            "rescued_collapse": correct * reach["collapsed"],
            "unchanged_failure": (1 - a) * (1 - correct),
            "other_points": sum(
                int(locate(p) == 2 - j) for s, _, _ in choices for j, p in enumerate(s)
            )
            / 2,
        }
    q = rates["displaced"]["success"]
    require(q <= reach["assigned"], "repair exceeded ceiling")
    ver = verification(
        [point(x) for x in tops], pointer, a, [where(p, mask, order) for p in pointer] == [1, 2]
    )
    room = reach["assigned"] - a
    contrasts = [
        room - ver["fn"],
        q - a,
        q - rates["generic"]["success"],
        a - reach["order_mean"],
        room,
        ver["fn"],
    ]
    return {
        "reach": reach,
        "repairs": rates,
        "verification": ver,
        "contrasts": contrasts,
        "trigger": {"fired": int(trigger), "collapsed": int(trigger and reach["collapsed"])},
    }


def intervals(matrix, draws=50000):
    """Percentile intervals from the identical 450 photo indices for all effects."""
    x = np.asarray(matrix, dtype=float)
    require(
        x.shape == (N, 2, len(CONTRASTS))
        and np.isfinite(x).all()
        and (np.abs(x) <= 1).all()
        and (2 * x == np.rint(2 * x)).all(),
        "invalid contrast array",
    )
    rng = np.random.Generator(np.random.PCG64(112))
    out = np.empty((draws, 2, len(CONTRASTS)))
    for i in range(0, draws, 250):
        dest = out[i : i + 250]
        ids = rng.integers(N, size=(len(dest), N))
        dest[:] = x[ids].mean(axis=1) * 100
    alpha = 0.05 / (2 * len(PRIMARY) * 2)
    ci = np.quantile(out, [0.025, 0.975, alpha, 1 - alpha], axis=0, method="linear")
    result = []
    for j in range(2):
        result.append(
            {
                key: [float(x[:, j, k].mean() * 100), *ci[: 4 if key in PRIMARY else 2, j, k].tolist()]
                for k, key in enumerate(CONTRASTS)
            }
        )
    return result


def decide(effects):
    priority = "unresolved"
    if all(e["priority"][3] > 0 for e in effects):
        priority = "proposals"
    if all(e["priority"][4] < 0 for e in effects):
        priority = "verifier"
    test = all(e[k][3] > 0 for e in effects for k in ("repair_top", "repair_generic"))
    return priority, test
