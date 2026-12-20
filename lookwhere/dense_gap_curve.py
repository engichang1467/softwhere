"""Replay fixed K72 removals and certify per-image coverage after every decision."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from .dense_disruption import require_d2
from .dense_gap_inputs import POLICIES, SOURCES, load_inputs
from .dense_gap_oracle import solve
from .dense_hybrid import _BORDER, _D2, vacancies


ARMS = ("cap8", "rank8")
STEPS = 9
GROUPS = {"crowded": 6, "eligible": 3}


def targets(labels, sites):
    return set(labels[sites].tolist()) - {-1}


def certify(labels, original, fixed, tail, budget):
    """Upper bound independent of the bitset optimizer, with an integer fallback.

    Ignore conflicts between representatives when computing the cheap bound.
    When it is loose, solve an independent binary program over remaining cells.
    Each distinct new hit can use exactly one representative. Interior fillers
    can always be added after packing (at most 71*9+72 excluded cells).
    """
    final = np.concatenate((fixed, tail))
    require_d2(final)
    if np.isin(tail, original).any() or _BORDER[tail].sum() > budget:
        raise ValueError("Witness uses forbidden original or border sites")
    present = targets(labels, fixed)
    gained = len(targets(labels, tail) - present)
    if not len(tail):
        return 0
    # Only labelled slots capable of adding a new component matter.
    candidates = np.flatnonzero(labels >= 0)
    omit = np.isin(candidates, original) | np.isin(labels[candidates], list(present))
    candidates = candidates[~omit]
    valid = (_D2[np.ix_(candidates, fixed)] >= 4).all(1)
    ids = candidates[valid]
    edge = _BORDER[ids]
    interior = len(targets(labels, ids[~edge]))
    upper = min(len(tail), len(targets(labels, ids)), interior + budget)
    if gained == upper:
        return 0
    if gained > upper:
        raise ValueError("Impossible witness cardinality")
    from scipy.optimize import Bounds, LinearConstraint, milp

    kinds = labels[ids]
    cells = np.stack(divmod(ids, 37), axis=1)
    too_close = np.abs(cells[:, None] - cells[None, :]).max(2) < 2
    rows, cols = np.nonzero(np.triu(too_close & (kinds[:, None] != kinds), k=1))
    conflict = np.zeros((len(rows), len(ids)), dtype=int)
    conflict[np.arange(len(rows)), rows] = 1
    conflict[np.arange(len(rows)), cols] = 1
    constraints = np.vstack([np.ones(len(ids)), edge, np.unique(kinds)[:, None] == kinds, conflict])
    bounds = np.r_[len(tail), budget, np.ones(len(constraints)-2)]
    res = milp(-np.ones(len(ids)), integrality=1, bounds=Bounds(0, 1),
               constraints=LinearConstraint(constraints, -np.inf, bounds),
               options={"mip_rel_gap": 0.0, "time_limit": 10})
    if (not res.success or not np.isfinite([res.fun, res.mip_dual_bound]).all()
            or abs(res.fun + gained) > 1e-7 or abs(res.mip_dual_bound + gained) > 1e-7):
        raise ValueError("Witness lacks a matching independent upper bound")
    return 1


def replay(labels, layouts, maps):
    """Return the removal path, realized hits, optimal suffix and legal witnesses."""
    native = layouts["native"]
    slots = vacancies(maps, 8)
    kept = np.delete(np.arange(72), slots)
    anchors = native[kept]
    allowance = int(_BORDER[native[slots]].sum())
    old = targets(labels, native)
    initial = targets(labels, anchors)
    if not initial <= old:
        raise ValueError("Anchor hits must be native hits")
    shape = (len(ARMS), STEPS)
    realized, optimal, restored, novel, fallback = (np.zeros(shape, np.int32) for _ in range(5))
    witness = np.empty((*shape, 72), dtype=np.int16)
    identity = np.zeros(STEPS, np.int32)
    check = np.full(72, -1, np.int64)
    check[kept] = anchors
    for step in range(STEPS):
        if step:
            check[slots[step-1]] = native[slots[step-1]]
        identity[step] = len(targets(labels, check[check >= 0]))
    if not np.array_equal(native, check) or identity[-1] != len(old) or (np.diff(identity) < 0).any():
        raise ValueError("Native slot reinstatement failed")
    for a, arm in enumerate(ARMS):
        actual = layouts[arm]
        require_d2(actual)
        if (not np.array_equal(actual[kept], anchors) or np.isin(actual[slots], native).any()
                or _BORDER[actual[slots]].sum() > allowance):
            raise ValueError("Illegal realized layout")
        for step in range(STEPS):
            prefix = actual[slots[:step]]
            fixed = np.r_[anchors, prefix]
            left = allowance - int(_BORDER[prefix].sum())
            hits = targets(labels, fixed)
            restored[a, step] = len((hits & old) - initial)
            novel[a, step] = len(hits - old)
            realized[a, step] = len(hits)
            tail = solve(native, fixed, labels, 8-step, left)
            fallback[a, step] = certify(labels, native, fixed, tail, left)
            row = actual.copy()
            row[slots[step:]] = tail
            witness[a, step] = row
            optimal[a, step] = len(targets(labels, row))
        if not np.array_equal(witness[a, -1], actual):
            raise ValueError("Terminal witness mismatch")
    losses = -np.diff(optimal, axis=1)
    if (np.any(realized != len(initial) + restored + novel) or np.any(np.diff(realized, axis=1) < 0)
            or np.any(optimal < realized) or np.any(losses < 0) or optimal[0, 0] != optimal[1, 0]
            or np.any(losses.sum(1) != optimal[:, 0] - realized[:, -1])):
        raise ValueError("Inconsistent prefix decomposition")
    return dict(identity=identity, realized=realized, optimal=optimal, restored=restored,
                novel=novel, fallback=fallback, witness=witness)


def samples(numerators, denominators, scene, draws=20_000):
    """Pooled percentage point changes over whole scenes including empty ones."""
    scene = np.asarray(scene)
    if (scene.shape != denominators.shape or scene.ndim != 1 or len(numerators) != len(scene)
            or not np.array_equal(np.unique(scene), np.arange(len(np.unique(scene))))):
        raise ValueError("Expected one canonical scene number per image")
    n = int(scene.max()) + 1
    pooled = np.zeros((n, 1 + numerators.shape[1]), dtype=np.float64)
    np.add.at(pooled, scene, np.column_stack((denominators, numerators)))
    rng = np.random.default_rng(42)
    reps = np.empty((draws, numerators.shape[1]))
    for i in range(0, draws, 128):
        width = min(128, draws-i)
        ids = rng.integers(n, size=(width, n)) + n * np.arange(width)[:, None]
        weights = np.bincount(ids.ravel(), minlength=n*width).reshape(width, n)
        totals = weights @ pooled
        if np.any(totals[:, 0] <= 0):
            raise ValueError("Undefined component draw")
        reps[i:i+width] = totals[:, 1:] * 100 / totals[:, :1]
    return np.quantile(reps, [.025, .975, .0125, .9875], axis=0).T


def summarize(rows, sizes, scene, threshold):
    keep = sizes >= threshold
    total = int(sizes[keep].sum())
    by_image = rows["identity"][:, -1]
    actual = rows["realized"]
    best = rows["optimal"]
    # Concatenate prefix profiles by arm, then recompute all contrasts on the same draw.
    scores = np.stack((actual, best), axis=-1)
    delta = (scores - by_image[:, None, None, None]).reshape(len(sizes), -1)
    ci = samples(delta * keep[:, None], sizes * keep, scene).reshape(*scores.shape[1:], 4)
    initial = rows["identity"][keep].sum(0)
    native = int(initial[-1])
    result = dict(images=int(keep.sum()), components=total, native=native,
                  native_reinsertion=initial.tolist(), anchors=int(initial[0]),
                  lost_on_removal=native-int(initial[0]))
    for j, name in enumerate(ARMS):
        path = []
        for step in range(STEPS):
            hits, maximum = map(int, scores[keep, j, step].sum(0))
            restored = int(rows["restored"][keep, j, step].sum())
            new = int(rows["novel"][keep, j, step].sum())
            path.append(dict(
                step=step, hits=hits, restored=restored, new=new, missed=native-hits+new,
                max_hits=maximum, remaining_gain=maximum-hits,
                forfeited=path[-1]["max_hits"]-maximum if step else 0,
                actual_pp=[100*(hits-native)/total, *ci[j, step, 0].tolist()],
                ceiling_pp=[100*(maximum-native)/total, *ci[j, step, 1].tolist()]))
        result[name] = path
    result["passes_ceiling"] = bool(round(result["cap8"][0]["ceiling_pp"][1], 12) >= -.5)
    margin = best[keep, 0, 0] - by_image[keep]
    result["native_hit_count_attainable_images"] = int((margin >= 0).sum())
    result["shortfall"] = int(-margin[margin < 0].sum())
    result["surplus"] = int(margin[margin > 0].sum())
    return result


def native_only(labels, native):
    """Secondary analysis: permit only original hits to count as recovered."""
    return np.where(np.isin(labels, labels[native]), labels, -1)


def decision(data):
    """Keep each seed and each source separate. Only crowded SoftWhere is primary."""
    if set(data) != {42, 43}:
        raise ValueError("Require both frozen seeds")
    if any(data[s]["inputs"]["seed"] != s for s in data):
        raise ValueError("Wrong registered seed")
    for name in ("scene_order_sha256", "canonical_labels_sha256", "matched_layouts_sha256"):
        if data[42]["inputs"][name] != data[43]["inputs"][name]:
            raise ValueError("Different calibration data or matched controls")
    if data[42]["matched"]["crowded"] != data[43]["matched"]["crowded"]:
        raise ValueError("Matched results changed after ordering by seed")
    lower = [data[s]["soft"]["crowded"]["cap8"][0]["ceiling_pp"][1] for s in (42, 43)]
    if not np.isfinite(lower).all():
        raise ValueError("Nonfinite lower bound")
    return all(round(v, 12) >= -.5 for v in lower)


def run_seed(root, output, seed):
    labels, scene, layouts, provenance = load_inputs(root, seed)
    sizes = labels.max(1).astype(np.int64) + 1
    result = dict(inputs=provenance, draws=20_000, bootstrap_seed=42)
    for source in SOURCES:
        cases, restricted = [], []
        for i, row in enumerate(labels):
            choices = {k: layouts[source][k][i] for k in POLICIES}
            maps = 4 if source == "soft" else 1
            cases.append(replay(row, choices, maps))
            restricted.append(replay(native_only(row, choices["native"]), choices, maps))
        arrays = {k: np.stack([case[k] for case in cases]) for k in cases[0]}
        stats = {key: summarize(arrays, sizes, scene, value) for key, value in GROUPS.items()}
        # Same pooled denominator for both questions. Removing new target labels
        # changes the objective, not the definition of an eligible scene.
        constrained = {k: np.stack([case[k] for case in restricted]) for k in restricted[0]}
        if (not np.array_equal(constrained["identity"], arrays["identity"])
                or not np.array_equal(constrained["restored"], arrays["restored"])
                or constrained["novel"].any() or np.any(constrained["optimal"] > arrays["optimal"])):
            raise ValueError("Restoration ceiling disagrees with unrestricted solution")
        stats["native_only"] = {k: summarize(constrained, sizes, scene, v) for k, v in GROUPS.items()}
        private = output / f"witness-{seed}-{source}.npz"
        with private.open("xb") as stream:
            np.savez_compressed(stream, **arrays, scene=scene, sizes=sizes,
                                **{f"native_{k}": v for k, v in constrained.items()})
        result[source] = dict(**stats, certifications=int(arrays["optimal"].size),
                              integer_checks=int(arrays["fallback"].sum()),
                              native_integer_checks=int(constrained["fallback"].sum()),
                              witness_sha256=hashlib.sha256(private.read_bytes()).hexdigest())
        print(seed, source, "crowded", stats["crowded"]["cap8"][0]["ceiling_pp"], flush=True)
    with (output / f"coverage-{seed}.json").open("x") as f:
        json.dump(result, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, required=True, help="Fresh private directory")
    parser.add_argument("--seed", type=int, choices=(42, 43), help="Omit to run and check both seeds")
    args = parser.parse_args()
    os.umask(0o077)
    args.output.mkdir(parents=True, exist_ok=False)
    if args.seed is not None:
        run_seed(args.root, args.output, args.seed)
        return
    data = {}
    for seed in (42, 43):
        run_seed(args.root, args.output, seed)
        data[seed] = json.loads((args.output / f"coverage-{seed}.json").read_bytes())
    with (args.output / "decision.json").open("x") as f:
        json.dump(dict(coverage_feasible=decision(data)), f)


if __name__ == "__main__":
    main()
