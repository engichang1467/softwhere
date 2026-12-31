"""Fresh repair validation. Requires a sealed queue, with no learning or tuning."""

import argparse
import math
import os
from pathlib import Path

import numpy as np
from scipy.stats import beta

from tools.oi_failure import SOURCES, collision, repair_choices
from tools.oi_fresh_queue import evidence, ticket
from tools.oi_mask_audit import MODELS, agrees, classify, point
from tools.repair_power import ALPHA, planning
from tools.repair_power import evidence as test_evidence
from tools.synthetic_panel import read
from tools.vg_retired_draw import require, write

DRAWS = 50000
PRIMARY = ("incumbent", "noun")


def plan(receipts, model, i):
    """Construct decisions using only preselected proposals. No labels or masks."""
    records = receipts[model]
    colors = [records[ticket(model, i, "color", j)] for j in (0, 1)]
    tops = [v[0] for v in colors]
    options = repair_choices(
        colors, records[ticket(model, i, "noun")], records[ticket(model, i, "blind")]
    )
    return tops, options


def outcome(decision, mask, order, pointer):
    tops, arms = decision
    xy = [point(v) for v in tops]
    tag = classify(xy, mask, order)[0]
    scores = np.zeros((2, 4), dtype=int)
    use = np.zeros_like(scores, dtype=bool)
    offered = np.zeros_like(use)
    passed = [agrees(xy, pointer)]
    trigger = collision(tops)
    for k in (0, 1):
        for j, name in enumerate(SOURCES):
            pair, changed, exists = arms[name][k]
            use[k, j] = changed
            offered[k, j] = trigger and exists
            require((changed and offered[k, j]) or (not changed and pair == tops), "invalid fallback")
            points = [point(x) for x in pair]
            scores[k, j] = classify(points, mask, order)[0] == "both"
            if j == 0:
                passed.append(agrees(points, pointer))
    return tag, trigger, scores, use, offered, passed


def lower(k, n, alpha):
    return float(beta.ppf(alpha, k, n - k + 1)) if k else 0.0


def upper(k, n, alpha):
    return float(beta.isf(alpha, k + 1, n - k)) if k < n else 1.0


def verification(valid, passed, alpha=0.05 / 8):
    """Exact lower bounds on both denominators. Never pool the orders."""
    n = len(valid)
    a = int(passed.sum())
    tp = int(valid[passed].sum())
    fn = int(valid.sum()) - tp
    p = lower(tp, a, alpha)
    c = lower(a, n, alpha)
    return {
        "tp": tp,
        "fp": a - tp,
        "fn": fn,
        "tn": n - a - fn,
        "accept": a,
        "coverage": a / n,
        "precision": tp / a if a else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "useful": tp / n,
        "precision_lb": p,
        "coverage_lb": c,
        "passes": a > 0 and p >= 0.9 and c >= 0.20,
    }


def opportunities(a, b, t):
    require(a.shape == b.shape == (len(t), 2), "both incumbents required")
    return {
        label: int((t[:, None] & (a == x) & (b == y)).sum())
        for x, y, label in [
            (1, 1, "both"),
            (1, 0, "own_only"),
            (0, 1, "other_only"),
            (0, 0, "neither"),
        ]
    }


def matched(original, own, control, both):
    """Return full-panel means, averaging orders after simultaneous fallback."""
    require(
        both.dtype == bool and own.shape == control.shape == both.shape == (len(original), 2),
        "invalid opportunities",
    )
    return tuple(np.where(both, p, original[:, None]).mean(1) for p in (own, control))


def intervals(x, weights):
    require(x.ndim == 1 and np.isin(2 * x, [-2, -1, 0, 1, 2]).all(), "invalid paired differences")
    bootstrap = weights @ x / len(x)
    lb, l, h = np.quantile(bootstrap, [ALPHA, 0.025, 0.975], method="linear")
    return {
        "pp": float(100 * x.mean()),
        "lo": float(100 * l),
        "hi": float(100 * h),
        "lower": float(100 * lb),
        "degenerate": bool(np.ptp(x) == 0),
    }


def contrast(x, weights, primary):
    out = intervals(x, weights)
    if primary:
        e, p = test_evidence(x)
        out.update(
            log_e=e,
            p_upper=p,
            passes=bool(e >= math.log(1 / ALPHA) and out["pp"] >= 1),
            counts=np.bincount((2 * x + 2).astype(int), minlength=5).tolist(),
        )
    return out


def summarize(rows, weights):
    n = len(rows)
    tags, t, scores, use, offered, passes = map(np.array, zip(*rows, strict=True))
    original = (tags == "both").astype(int)
    active = t.astype(bool)
    baseline = int(original.sum())
    collapsed = tags == "collapsed"
    require(
        scores.shape == (n, 2, 4)
        and (scores[~use] == np.broadcast_to(original[:, None, None], scores.shape)[~use]).all(),
        "unavailable changed",
    )
    own = scores[:, :, 0]
    losses = int(((original == 1) & (own.min(1) == 0)).sum())
    harm = upper(losses, n, 0.025)
    valid = [original, *own.T]
    screens = [verification(v, a) for v, a in zip(valid, passes.T, strict=True)]
    result = {
        "top": baseline,
        "collapsed": int(collapsed.sum()),
        "trigger": int(active.sum()),
        "triggered_collapse": int((active & collapsed).sum()),
        "harm": {"any": losses, "bound": harm, "conditional": losses / baseline if baseline else None},
        "verifier": screens,
        "rules": {},
        "contrasts": {},
    }
    common = use.all(axis=2)
    for j, name in enumerate(SOURCES):
        y = scores[:, :, j]
        diff = y - original[:, None]
        result["rules"][name] = {
            "offered": int(offered[:, :, j].sum()),
            "changes": int(use[:, :, j].sum()),
            "hits": y.sum(axis=0).tolist(),
            "rescues": (diff > 0).sum(axis=0).tolist(),
            "breaks": (diff < 0).sum(axis=0).tolist(),
            "gain": intervals(diff.mean(1), weights),
            "common_hits": int(np.where(common, y, original[:, None]).sum()),
        }
        if j == 0:
            continue
        both = use[:, :, 0] & use[:, :, j]
        left, right = matched(original, own, y, both)
        raw = own - y
        delta = left - right
        result["contrasts"][name] = {
            "resources": opportunities(use[:, :, 0], use[:, :, j], active),
            "own_hits": int(2 * left.sum()),
            "other_hits": int(2 * right.sum()),
            "effect": contrast(delta, weights, name in PRIMARY),
            "unmatched": intervals(raw.mean(1), weights),
            "common": intervals((raw * common).mean(1), weights),
        }
        if name == "incumbent":
            result["uniform_permutation"] = float((left + right).mean() / 2)
    result["common_orders"] = int(common.sum())
    lift = result["rules"]["displaced"]["gain"]
    result["repair"] = lift["pp"] >= 5 and lift["lo"] > 0 and harm <= 0.02
    result["additional"] = all(result["contrasts"][x]["effect"]["passes"] for x in PRIMARY)
    result["screen"] = all(v["passes"] for v in screens[1:])
    return result


def bootstrap(n, draws=DRAWS):
    rng = np.random.Generator(np.random.PCG64(113))
    weights = np.empty((draws, n), dtype=float)
    for start in range(0, draws, 500):
        w = weights[start : start + 500]
        samples = rng.integers(n, size=w.shape)
        flat = samples + np.arange(len(w))[:, None] * n
        w[:] = np.bincount(flat.ravel(), minlength=w.size).reshape(w.shape)
    return weights


def validate_screen(screened):
    # All terminal reasons from the inherited mask inspector plus the
    # independent duplicate screen. Preserve sparse counts in the report.
    reasons = {"alignment", "unstable_color", "same_color", "mask_size", "overlap",
               "duplicate", "geometry", "invalid_mask", "known", "invalid", "unavailable"}
    require(
        set(screened) == {"rejected", "n", "scanned", "screen_seconds"}
        and isinstance(screened["rejected"], dict)
        and set(screened["rejected"]) <= reasons
        and all(type(n) is int and n >= 0 for n in screened["rejected"].values()),
        "check technical exclusions before export",
    )


def run(root, ram, detectors, out):
    deck, masks, receipts = evidence(root, ram, detectors)
    n = len(deck)
    screened = read(root / "screen.json")
    validate_screen(screened)
    panel = {
        "n": n,
        "screened": screened,
        "draws": DRAWS,
        "seed": 113,
        "calls": {k: len(receipts[k]) for k in (*MODELS, "clip")},
        "models": {},
        "training": False,
        "release": False,
    }
    ptr = [[receipts["clip"][ticket("clip", i, "color", j)] for j in (0, 1)] for i in range(n)]
    decisions = {key: [plan(receipts, key, i) for i in range(n)] for key in MODELS}
    weights = bootstrap(n)
    for key in MODELS:
        rows = [
            outcome(d, m, r["order"], p)
            for d, m, r, p in zip(decisions[key], masks, deck, ptr, strict=True)
        ]
        panel["models"][key] = summarize(rows, weights)
    panel["criteria"] = {
        k: all(x[k] for x in panel["models"].values()) for k in ("repair", "additional", "screen")
    }
    out.mkdir(parents=True, exist_ok=True)
    write(out / "audit.json", panel)
    write(out / "power.json", planning(n))
    print("All receipts scored", n, panel["calls"], panel["criteria"])


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "ram", "detectors", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    run(args.root, args.ram, args.detectors, args.out)
