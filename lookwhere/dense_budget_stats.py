"""Paired scene statistics. Treat every seed and every rotation separately."""

from collections import Counter

import numpy as np

from .dense_budget import BUDGETS, METHODS, WIDTHS
from .dense_budget_latency import PAIRS
from .dense_budget_probes import PROBES, ROBUST, SKIPS, TIE, confirmed, reverse
from .dense_physical_stats import DRAWS, component_hits, pooled, recall_draws
from .dense_stats import _bootstrap_scores, miou


def interval(values, samples, *, adjusted=False):
    lo, hi = np.quantile(samples, [.025, .975])
    row = dict(estimate=float(values), lower=float(lo), upper=float(hi))
    if adjusted:
        # Eight two-sided contrasts share the family error rate.
        a, b = np.quantile(samples, [.025/8, 1-.025/8])
        row.update(lower_adjusted=float(a), upper_adjusted=float(b))
    return row


def _record(seed, metric, values, samples, out, contrasts, present=None):
    for j, m in enumerate(METHODS):
        out.append(dict(seed=seed, method=m, metric=metric, k=BUDGETS[m],
                        **interval(values[j], samples[:, j])))
    for a, b in PAIRS:
        i, j = METHODS.index(a), METHODS.index(b)
        primary = metric == "crowded" and a != "skip64" and b == "soft72"
        row = interval(values[i]-values[j], samples[:, i]-samples[:, j], adjusted=primary)
        if present is not None:
            x, y = present[:, i], present[:, j]
            row.update(gained=int((x & ~y).sum()), lost=int((y & ~x).sum()))
        contrasts.append(dict(seed=seed, candidate=a, reference=b, metric=metric, **row))


def quality(seed, labels, scene, panel, *, draws=DRAWS):
    """Index the real physical prefix, excluding all host-only padding."""
    if len(labels) != 2019 or len(np.unique(scene)) != 2010:
        raise ValueError("Incomplete calibration population")
    sizes, hits = component_hits(labels, panel["sites"], budgets=BUDGETS)
    absolute, differences = [], []
    for name, threshold, target, population in (
            ("crowded", 6, 1, (810, 8489)), ("eligible", 3, 1, (1356, 10615)),
            ("crowded_two", 6, 2, (810, 8489)), ("eligible_two", 3, 2, (1356, 10615))):
        denom = sizes * (sizes >= threshold)
        if ((denom > 0).sum(), denom.sum()) != population:
            raise ValueError("Component definition or grouping changed")
        present = (hits >= target) & (denom[:, None, None] > 0)
        counts = present.sum(-1)
        _record(seed, name, 100 * counts.sum(0) / denom.sum(), recall_draws(counts, denom, scene, draws),
                absolute, differences, present)
        for row, total in zip(absolute[-len(METHODS):], counts.sum(0), strict=True):
            row.update(images=population[0], numerator=int(total), denominator=population[1])
    table = panel["counts"]
    valid = table[:, 0].sum((1, 2)) // 2
    correct = table[:, :, 0].sum(-1)
    if np.any(table.sum((2, 3)) != 2*valid[:, None]) or (correct > valid[:, None]).any():
        raise ValueError("Unpaired pixel counts")
    _record(seed, "pixel_accuracy", 100 * correct.sum(0) / valid.sum(),
            recall_draws(correct, valid, scene, draws), absolute, differences)
    for row, total in zip(absolute[-len(METHODS):], correct.sum(0), strict=True):
        row.update(images=len(labels), numerator=int(total), denominator=int(valid.sum()))
    means = [100 * miou(table[:, j]) for j in range(len(METHODS))]
    samples = 100 * _bootstrap_scores(pooled(table, scene).astype(float), draws, 42, 128)
    _record(seed, "miou", means, samples, absolute, differences)
    return absolute, differences


def ratio_intervals(pairs, scene, draws):
    """One shared whole-scene draw for each numerator/denominator pair."""
    matrix = np.column_stack([v for pair in pairs.values() for v in pair]).astype(np.float64)
    group = pooled(matrix, scene)
    n = len(group)
    rng = np.random.default_rng(42)
    values = group.sum(0).reshape(-1, 2)
    samples = np.empty((draws, len(pairs)))
    for start in range(0, draws, 256):
        rows = min(draws-start, 256)
        idx = rng.integers(n, size=(rows, n)) + n * np.arange(rows)[:, None]
        w = np.bincount(idx.ravel(), minlength=rows*n).reshape(rows, n)
        num, den = (w @ group).reshape(rows, -1, 2).transpose(2, 0, 1)
        samples[start:start+rows] = np.divide(num, den, where=den > 0, out=np.full_like(num, np.nan))
    result = {}
    for j, (name, (num, den)) in enumerate(zip(pairs, values, strict=True)):
        valid = np.isfinite(samples[:, j])
        result[name] = dict(numerator=float(num), denominator=int(den), draws=int(valid.sum()))
        if den:
            result[name].update(interval(num/den, samples[valid, j]))
    return result


def probe_tables(seed, name, data, scene, *, draws=DRAWS):
    rows = [r[name] for r in data]
    k = PROBES[name]
    totals = Counter(r["outcome"] for r in rows)
    if set(totals) - {*SKIPS, "tie", "void", "exchange_only", "replay_only",
                      "both_prefer_alternative", "both_prefer_original"}:
        raise ValueError("Unrecognized probe outcome")
    attempted = np.ones(len(rows), dtype=int)
    legal = np.array([not r["skip"] for r in rows])
    scored = np.array(["loss" in r for r in rows])
    accepted = scored & np.array([r["outcome"] != "tie" for r in rows])
    different = np.array([r.get("changed", 0) > 0 for r in rows])
    changed_order = np.array([r.get("slots", 0) > 0 for r in rows])
    changed_map = np.array([r.get("later_map", False) for r in rows])
    flipped = np.array([r["outcome"] in ("exchange_only", "replay_only") for r in rows])
    robust = different & np.array([bool(r.get("loss")) and reverse(r["loss"], ROBUST) for r in rows])
    checked = np.array([confirmed(r) for r in rows])

    def crosscheck(r):
        if "fp64" not in r:
            return False
        a, b, _ = r["loss"]
        u, v, _ = r["fp64"]
        return reverse(r["fp64"], TIE) and ((a > b) == (u > v))

    checked_sign = np.array([crosscheck(r) for r in rows])
    last = legal & np.array([r["step"] == k-1 for r in rows])
    if ((flipped & ~changed_order).any() or (checked & ~robust).any() or (last & changed_order).any()
            or (robust & ~flipped).any() or (different & ~changed_order).any()
            or (checked_sign & ~flipped).any() or (checked & ~checked_sign).any()
            or (accepted & ~legal).any() or legal.sum() != scored.sum() + totals["void"]
            or any(("fp64" in r) != bool(flip) for r, flip in zip(rows, flipped, strict=True))):
        raise ValueError("Inconsistent probe decisions")
    base, direct, replay = np.array([r.get("loss", (0., 0., 0.)) for r in rows]).T
    directions = np.array([r["outcome"] == "exchange_only" for r in rows])
    pairs = {
        "legal_pct": (100*legal, attempted),
        "accepted_pct": (100*accepted, attempted),
        "changed_order_pct": (100*changed_order, legal),
        "changed_set_pct": (100*different, legal),
        "changed_later_map_pct": (100*changed_map, legal),
        "changed_slots": ([r.get("slots", 0) for r in rows], legal),
        "changed_sites": ([r.get("changed", 0) for r in rows], legal),
        "reversed_pct": (100*flipped, attempted),
        "reversed_per_accepted_pct": (100*flipped, accepted),
        "exchange_only_pct": (100*directions, attempted),
        "replay_only_pct": (100*(flipped & ~directions), attempted),
        "robust_pct": (100*robust, attempted),
        "confirmed_pct": (100*checked, attempted),
        "confirmed_per_changed_pct": (100*checked, different),
        "confirmed_per_accepted_pct": (100*checked, accepted),
        "confirmed_exchange_only_pct": (100*(checked & directions), attempted),
        "confirmed_replay_only_pct": (100*(checked & ~directions), attempted),
        "mismatch_pct": (100*np.array([r["mismatch"] for r in rows]), attempted),
        "native_ce": (base, scored), "exchange_ce": (direct, scored), "replay_ce": (replay, scored),
        "native_minus_exchange": (base-direct, scored), "native_minus_replay": (base-replay, scored),
        "exchange_minus_replay": (direct-replay, scored),
        "exchange_minus_replay_accepted": ((direct-replay)*accepted, accepted),
        "abs_replay_gain_robust": (np.abs(base-replay)*robust, robust),
        "abs_replay_gain_per_attempt": (np.abs(base-replay)*robust, attempted),
        "abs_replay_gain_confirmed": (np.abs(base-replay)*checked, checked),
        "abs_replay_gain_confirmed_per_attempt": (np.abs(base-replay)*checked, attempted),
    }
    estimates = ratio_intervals(pairs, scene, draws)
    owners = np.array([r["owner"] for r in rows])
    histogram = []
    for owner in range(1 if name == "matched72" else 4):
        mask = owners == owner
        histogram.append(dict(seed=seed, method=name, owner=owner, attempts=int(mask.sum()),
                              legal=int(legal[mask].sum()), changed=int(different[mask].sum()),
                              accepted=int(accepted[mask].sum()), reversed=int(flipped[mask].sum()),
                              confirmed=int(checked[mask].sum()), later_map=int(changed_map[mask].sum()),
                              score_owner_mismatch=sum(r["mismatch"] for r, use in zip(rows, mask, strict=True)
                                                       if use),
                              confirmed_exchange_only=int((checked & directions & mask).sum()),
                              confirmed_replay_only=int((checked & ~directions & mask).sum())))
    if (sum(r["attempts"] for r in histogram) != len(rows)
            or any(r["confirmed_exchange_only"] + r["confirmed_replay_only"] != r["confirmed"]
                   for r in histogram)):
        raise ValueError("Invalid owner totals")
    gate = all(estimates[m]["lower"] > 1 for m in ("robust_pct", "confirmed_pct"))
    counts = dict(seed=seed, method=name, k=k, attempts=len(rows), legal=int(legal.sum()),
                  suffix_conflicts=totals["exchange: illegal"], no_neighbor=totals["no eligible neighbor"],
                  fallback=totals["original: fallback"] + totals["replay: fallback"],
                  void=totals["void"], ties=totals["tie"], accepted=int(accepted.sum()),
                  changed_order=int(changed_order.sum()), changed_sets=int(different.sum()),
                  later_map=int(changed_map.sum()), unchanged=int((legal & ~changed_order).sum()),
                  last_legal=int(last.sum()), reversed=int(flipped.sum()), reversed_confirmed=int(checked_sign.sum()),
                  exchange_only=totals["exchange_only"], replay_only=totals["replay_only"],
                  prefer_both=totals["both_prefer_alternative"], prefer_neither=totals["both_prefer_original"],
                  robust=int(robust.sum()), confirmed=int(checked.sum()),
                  confirmed_exchange_only=int((directions & checked).sum()),
                  confirmed_replay_only=int((~directions & checked).sum()),
                  numeric_disagreements=int((flipped & ~checked_sign).sum()),
                  order_only_reversed=int((flipped & ~different).sum()),
                  original_fallback=totals["original: fallback"], replay_fallback=totals["replay: fallback"],
                  pilot_pass=gate if name == "soft72" else None)
    return counts, [dict(seed=seed, method=name, k=k, metric=m, **v) for m, v in estimates.items()], histogram


def screens(contrasts, timings):
    """Every rotation has to meet both timing thresholds at one common K."""
    cells = {(r["seed"], r["metric"], r["candidate"], r["reference"]): r for r in contrasts}
    if set(timings) != {(s, r) for s in (42, 43) for r in "AB"}:
        raise ValueError("Incomplete sessions")
    result = []
    for k in WIDTHS:
        m = f"soft{k}"
        keep = [0.] if k == 72 else [cells[s, "crowded", m, "soft72"]["lower"] for s in (42, 43)]
        comparisons = {}
        for ref in dict.fromkeys((f"grid{k}", f"matched{k}", "grid72", "matched72")):
            speed = [r[f"{m}_vs_{ref}"] for r in timings.values()]
            gaps = [cells[s, "miou", m, ref]["estimate"] for s in (42, 43)]
            comparisons[ref] = dict(speed=all(c["screen"] for c in speed),
                                    speed_sessions=sum(c["screen"] for c in speed),
                                    worst_ratio=max(c["pooled_median_ratio"] for c in speed),
                                    fewest_wins=min(c["wins"] for c in speed),
                                    max_required_ms=max(c["joint_required_ms"] for c in speed),
                                    quality=min(gaps) >= 0.5, minimum_miou_pp=min(gaps))
        beats_72 = comparisons["grid72"]["speed"] and comparisons["matched72"]["speed"]
        speed = all(c["speed"] for c in comparisons.values())
        accurate = all(c["quality"] for c in comparisons.values())
        crowded = round(min(keep), 12) >= -.5
        result.append(dict(k=k, method=m, faster_than_k72=beats_72, faster=speed,
                           accurate=accurate, retained=crowded,
                           crowded_min_lower_pp=min(keep),
                           joint=speed and accurate and crowded, comparisons=comparisons))
    return result


def specificity(seed, data, scene, *, draws=DRAWS):
    """Paired descriptive difference. The two policies need not select the same neighbor."""
    left, right = ([r[name] for r in data] for name in ("soft72", "matched72"))
    if any(x["step"] != y["step"] for x, y in zip(left, right, strict=True)):
        raise ValueError("K72 decision draws are not paired")
    pairs = {}
    for metric, event in (
            ("legal", lambda x: not x["skip"]),
            ("changed_sets", lambda x: bool(x.get("changed"))),
            ("reversed", lambda x: x["outcome"] in ("exchange_only", "replay_only")),
            ("confirmed", confirmed)):
        delta = np.array([int(event(x)) - int(event(y)) for x, y in zip(left, right, strict=True)])
        pairs[metric] = (100*delta, np.ones(len(delta)))
    return [dict(seed=seed, metric=name, **r) for name, r in ratio_intervals(pairs, scene, draws).items()]
