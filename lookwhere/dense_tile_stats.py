"""Paired, whole-scene statistics for PR #58. No file or model access."""

from collections.abc import Mapping, Sequence
from itertools import combinations

import numpy as np

from .dense_credit_stats import _CHUNK, _CLASSES, _IMAGES, _METRICS, _SCENES, _percent, _validate
from .dense_disruption import GRID, K, require_d2
from .dense_live_stats import Estimates, Panel, _contrast, _pp
from .dense_stats import _integer


METHODS = ("grid", "native", "matched", "soft", "soft_shift", "teacher", "teacher_shift")
_POLICIES = ("soft", "teacher")
# Later minus earlier, so both primary comparisons subtract the shifted control.
_ORDER = ("grid", "native", "matched", "soft_shift", "soft", "teacher_shift", "teacher")
_ROWS = np.array([2, 6, 11, 16, 20, 25, 30, 34])
_CENTERS = (_ROWS[:, None] * GRID + np.arange(2, 35, 4)).ravel()
_OFFSETS = np.array([-38, -37, -36, -1, 0, 1, 36, 37, 38])


def _scene_index(scenes):
    ids = np.asarray(scenes, dtype=object)
    if ids.shape != (_IMAGES,) or any(not isinstance(s, str) or not s.strip() for s in ids):
        raise ValueError("Expected a scene ID for each of 2,019 calibration images")
    unique, index = np.unique(ids, return_inverse=True)
    if len(unique) != _SCENES:
        raise ValueError("Expected 2,010 distinct calibration scenes")
    return index


def _draws(table, draws):
    """Yield paired sums, with every scene in the frame including zero-target scenes."""
    flat = table.reshape(_SCENES, -1)
    rng = np.random.Generator(np.random.PCG64(42))
    for start in range(0, draws, _CHUNK):
        n = min(_CHUNK, draws - start)
        sample = rng.integers(_SCENES, size=(n, _SCENES))
        sample += _SCENES * np.arange(n)[:, None]
        counts = np.bincount(sample.ravel(), minlength=n * _SCENES)
        weights = counts.reshape(n, _SCENES).astype(np.float64)
        yield start, (weights @ flat).reshape(n, *table.shape[1:])


def _crowded(targets, center, matched):
    keep = targets >= 6
    if (keep.sum(), targets[keep].sum(), center[keep].sum(), matched[keep].sum()) != (810, 8489, 3304, 5559):
        raise ValueError("Wrong crowded population or grid/LookWhere hit count")
    return keep


def _sites(sites):
    if (not isinstance(sites, np.ndarray) or sites.shape != (_IMAGES, K)
            or sites.dtype.kind not in "iu" or sites.min() < 0 or sites.max() >= GRID**2):
        raise ValueError("Expected 72 integer sites per image")


def _offsets(sites):
    _sites(sites)
    delta = sites.astype(np.int64, copy=False) - _CENTERS
    # One legal offset per ordered tile implies distinctness and D2 by construction.
    if not np.isin(delta, _OFFSETS).all():
        raise ValueError("Site outside its assigned 3 by 3 tile")
    return delta


def geometry(capacity: Mapping[str, np.ndarray], matched_hits: np.ndarray,
             scenes: Sequence[str], *, draws: int = 20_000) -> dict:
    """Summarize one authenticated ordering of the certified matching witnesses.

    The caller certifies the per-image graph optima and aligns the two orders
    by image ID. Counts below are pooled over crowded images only.
    """
    draws = _integer(draws, "draws")
    scene = _scene_index(scenes)
    names = ("targets", "reachable", "maximum", "center_hits")
    if (not isinstance(capacity, Mapping) or any(
            not isinstance(capacity.get(k), np.ndarray) or capacity[k].shape != (_IMAGES,)
            or capacity[k].dtype != np.int64 for k in names)
            or not isinstance(capacity.get("sites"), np.ndarray) or capacity["sites"].dtype != np.int64):
        raise ValueError("Expected aligned int64 capacity counts and sites")
    targets, reachable, maximum, center = (capacity[k] for k in names)
    if (not isinstance(matched_hits, np.ndarray) or matched_hits.shape != (_IMAGES,)
            or matched_hits.dtype.kind not in "iu" or (matched_hits < 0).any()
            or (matched_hits > np.minimum(K, targets)).any()):
        raise ValueError("Invalid matched hits")
    if ((targets > GRID**2 // 3).any() or (reachable > targets).any() or (maximum > reachable).any()
            or (maximum > K).any() or (center > maximum).any() or (center < 0).any()):
        raise ValueError("Inconsistent capacity counts")
    # In a maximum matching, every reachable component touches a matched
    # tile (or there is an augmenting edge). Each such tile sees at most nine.
    if (reachable > 9 * maximum).any():
        raise ValueError("Impossible reachability for the supplied matching")
    moved = np.count_nonzero(_offsets(capacity["sites"]), axis=1)
    if (moved > maximum).any() or (maximum - center > moved).any():
        raise ValueError("Witness moves inconsistent with matching and center hits")
    keep = _crowded(targets, center, matched_hits)
    pooled = {k: int(capacity[k][keep].sum()) for k in names}
    total, possible, best, grid = (pooled[k] for k in names)
    matched = int(matched_hits[keep].sum())
    # Pool the paired count difference over the same denominator within each draw.
    table = np.zeros((_SCENES, 2))
    diff = maximum - matched_hits.astype(np.int64, copy=False)
    np.add.at(table, scene[keep], np.column_stack((diff[keep], targets[keep])))
    samples = np.empty(draws)
    for start, sums in _draws(table, draws):
        if (sums[:, 1] <= 0).any():
            raise ValueError("Empty crowded bootstrap denominator")
        samples[start:start + len(sums)] = 100 * sums[:, 0] / sums[:, 1]
    low, high = np.quantile(samples, [.025, .975]).tolist()
    return dict(images=_IMAGES, scenes=_SCENES, crowded_images=int(keep.sum()), **pooled,
                matched_hits=matched, inaccessible=total - possible, competition=possible - best,
                ceiling_pct=100 * best / total, center_pct=100 * grid / total, matched_pct=100 * matched / total,
                delta=100 * (best - matched) / total, low=low, high=high,
                **{"pass": 200 * (best - matched) >= total and low > 0})


def _panel(arms: Panel):
    if not isinstance(arms, Mapping) or set(arms) != set(METHODS):
        raise ValueError("Expected all seven K72 placement methods")
    grid = arms["grid"]
    for name in METHODS:
        arm = arms[name]
        _validate(arm)
        if any(not np.array_equal(arm[k], grid[k]) for k in ("targets", "pixels")):
            raise ValueError(f"Unpaired per-image counts for {name}")
        _sites(arm.get("sites"))
    targets = grid["targets"]
    small = targets >= 3
    crowded = _crowded(targets, grid["hits"], arms["matched"]["hits"])
    if (grid["pixels"].sum() != 488_668_796 or (small.sum(), targets[small].sum()) != (1356, 10615)
            or arms["native"]["hits"][crowded].sum() not in (5136, 5123)):
        raise ValueError("Wrong calibration population or native hit count")
    if (grid["sites"] != _CENTERS).any():
        raise ValueError("Changed fixed grid")
    for name in ("native", "matched"):
        require_d2(arms[name]["sites"])
    for name in _POLICIES:
        original = _offsets(arms[name]["sites"])
        shifted = _offsets(arms[name + "_shift"]["sites"])
        if not np.array_equal(shifted, np.roll(original, K // 2, axis=1)):
            raise ValueError("Expected a four-row shift of the same image's offsets")


def compare(arms: Panel, scenes: Sequence[str], *, draws: int = 20_000) -> dict[str, Estimates]:
    """All 21 paired differences for one seed. Scores are percentages, deltas in pp.

    Only crowded recall for each policy versus its shift in both seeds uses
    the two-sided 98.75% bounds. Other comparisons use nominal 95% bounds.
    """
    draws = _integer(draws, "draws")
    scene = _scene_index(scenes)
    _panel(arms)
    table = np.zeros((_SCENES, len(METHODS), 2, _CLASSES + 3))
    for j, name in enumerate(METHODS):
        row = arms[name]
        hits, targets = row["hits"], row["targets"]
        crowded, small = targets >= 6, targets >= 3
        np.add.at(table[:, j, 0], scene, np.column_stack((
            row["intersection"], row["correct"], hits * crowded, hits * small)))
        np.add.at(table[:, j, 1], scene, np.column_stack((
            row["union"], row["pixels"], targets * crowded, targets * small)))
    values = np.empty((draws + 1, len(METHODS), len(_METRICS)))
    values[0] = _percent(table.sum(axis=0))
    for start, sums in _draws(table, draws):
        values[start + 1:start + 1 + len(sums)] = _percent(sums)
    scores = {name: values[:, j] for j, name in enumerate(METHODS)}
    return {f"{a}-{b}": _contrast(scores[a], scores[b]) for b, a in combinations(_ORDER, 2)}


def _checks(panel, name):
    grid, matched = name + "-grid", name + "-matched"
    primary = _pp(panel, name + "-" + name + "_shift", "crowded_recall", "adj_low") > 0
    checks = dict(
        miou_grid_gain=_pp(panel, grid, "miou", "delta") >= .50,
        miou_grid_low=_pp(panel, grid, "miou", "low") > 0,
        miou_matched_gain=_pp(panel, matched, "miou", "delta") >= .50,
        miou_matched_low=_pp(panel, matched, "miou", "low") > 0,
        crowded_matched=_pp(panel, matched, "crowded_recall", "low") >= -.50,
    )
    secondary = all(checks.values())
    return dict(primary=primary, **checks, secondary=secondary, **{"pass": primary and secondary})


def decision(by_seed: Mapping[int, Mapping[str, Estimates]]) -> dict:
    """Screen one common policy in both seeds. Secondary flags show quality alone.

    A pass qualifies that policy for follow-up timing only. Repeated teacher
    layouts across the two calibration orders are an implementation check.
    """
    if (not isinstance(by_seed, Mapping) or set(by_seed) != {42, 43}
            or any(type(s) is not int for s in by_seed)):
        raise ValueError("Expected exactly integer training seeds 42 and 43")
    checks = {seed: {p: _checks(by_seed[seed], p) for p in _POLICIES} for seed in (42, 43)}
    policies = {p: {k: all(row[p][k] for row in checks.values()) for k in ("primary", "secondary", "pass")}
                for p in _POLICIES}
    return {"by_seed": checks, "by_policy": policies, "pass": any(p["pass"] for p in policies.values())}
