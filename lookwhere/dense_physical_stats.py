"""Scene-paired coverage and dense mask scores. Seeds are reported separately."""

import numpy as np

from .dense_gap_latency import comparison
from .dense_physical import BUDGETS, METHODS
from .dense_stats import _bootstrap_scores, miou


DRAWS = 20_000
CANDIDATES = ("soft_full64", "soft_skip64")
CONTROLS = ("grid64", "grid72", "matched64", "matched72")
REFERENCES = ("soft_rank72", "soft_native72")
COST_PAIRS = (
    ("soft_full64", "soft_rank72"), ("soft_skip64", "soft_full64"),
    ("soft_skip64", "soft_rank72"), ("soft_skip64", "soft_native72"),
    ("soft_full64", "soft_native72"), ("matched64", "matched72"), ("grid64", "grid72"), ("soft_rank72", "soft_native72"),
) + tuple((a, b) for a in CANDIDATES + REFERENCES for b in CONTROLS)


def timing_stats(ns):
    if ns.shape != (32, 32, len(METHODS)):
        raise ValueError("Incomplete timing design")
    draws = np.random.default_rng(42).integers(32, size=(DRAWS, 32))
    result = {}
    for arm, ref in COST_PAIRS:
        a, b = ns[:, :, METHODS.index(arm)], ns[:, :, METHODS.index(ref)]
        stats = comparison(a, b, draws)
        diff = (np.median(a, axis=1) - np.median(b, axis=1)) / 1e6
        stats["difference_ci_ms"] = np.quantile(np.median(diff[draws], axis=1), [.025, .975]).tolist()
        result[f"{arm}_vs_{ref}"] = stats
    return result


def component_hits(labels, sites, *, budgets=BUDGETS):
    """Count sites per component. Multiple visits still count as one covered target."""
    n = len(labels)
    if (labels.shape != (n, 37**2) or labels.dtype.kind != "i" or labels.min() < -1
            or labels.max() >= 37**2 or sites.shape != (n, len(budgets), 72)):
        raise ValueError("Bad component table")
    sizes = labels.max(axis=1).astype(np.int64) + 1
    hits = np.zeros((n, len(budgets), sizes.max()), dtype=np.int16)
    for j, k in enumerate(budgets.values()):
        idx = sites[:, j, :k]
        if idx.min() < 0 or idx.max() >= 37**2 or (sites[:, j, k:] != -1).any():
            raise ValueError("Invalid real sites or host suffix")
        picked = np.take_along_axis(labels, idx, axis=1)
        i, col = np.nonzero(picked >= 0)
        np.add.at(hits[:, j], (i, picked[i, col]), 1)
    return sizes, hits


def pooled(rows, scene):
    if (scene.shape != (len(rows),) or scene.dtype.kind not in "iu"
            or not np.array_equal(np.unique(scene), np.arange(len(set(scene))))):
        raise ValueError("Expected canonical scene labels")
    result = np.zeros((int(scene.max())+1, *rows.shape[1:]), dtype=rows.dtype)
    np.add.at(result, scene, rows)
    return result


def recall_draws(numerator, denominator, scene, draws=DRAWS):
    """Include zero-target scenes in the sampling frame."""
    group = pooled(np.column_stack((denominator, numerator)), scene)
    rng = np.random.default_rng(42)
    n = len(group)
    scores = np.empty((draws, numerator.shape[1]))
    for start in range(0, draws, 128):
        width = min(128, draws - start)
        ix = rng.integers(n, size=(width, n)) + n * np.arange(width)[:, None]
        count = np.bincount(ix.ravel(), minlength=n*width).reshape(width, n)
        total = count @ group
        if (total[:, 0] <= 0).any():
            raise ValueError("Empty paired denominator")
        scores[start:start+width] = 100.0 * total[:, 1:] / total[:, :1]
    return scores


def contrasts(values, samples):
    result = {}
    for arm, ref in COST_PAIRS:
        i, j = METHODS.index(arm), METHODS.index(ref)
        bounds = np.quantile(samples[:, i] - samples[:, j], [.025, .975, .00625, .99375])
        result[f"{arm}_vs_{ref}"] = dict(
            pp=float(values[i] - values[j]), ci95=bounds[:2].tolist(), ci9875=bounds[2:].tolist())
    return result


def quality(labels, scene, panel, *, draws=DRAWS):
    sizes, hits = component_hits(labels, panel["sites"])
    counts = panel["counts"]
    if len(labels) != 2019 or len(np.unique(scene)) != 2010:
        raise ValueError("Only the complete calibration population is eligible")
    tables, samples = {}, {}
    for name, threshold, target, population in (
            ("crowded", 6, 1, (810, 8489)), ("eligible", 3, 1, (1356, 10615)),
            ("crowded_two", 6, 2, (810, 8489)), ("eligible_two", 3, 2, (1356, 10615))):
        included = sizes >= threshold
        denom = sizes * included
        if (included.sum(), denom.sum()) != population:
            raise ValueError("Component population changed")
        present = (hits >= target) & included[:, None, None]
        numer = present.sum(axis=-1)
        totals = numer.sum(0)
        values = 100 * totals / denom.sum()
        samples[name] = recall_draws(numer, denom, scene, draws)
        diffs = contrasts(values, samples[name])
        for arm, ref in COST_PAIRS:
            a = present[:, METHODS.index(arm)]
            b = present[:, METHODS.index(ref)]
            diffs[f"{arm}_vs_{ref}"].update(gained=int((a & ~b).sum()), lost=int((b & ~a).sum()))
        tables[name] = dict(images=population[0], targets=population[1], hits=totals.tolist(),
                            percent=values.tolist(), contrasts=diffs)
    samples["miou"] = 100 * _bootstrap_scores(pooled(counts, scene).astype(float), draws, 42, 128)
    scores = [100 * miou(counts[:, j]) for j in range(len(METHODS))]
    tables["miou"] = dict(images=len(counts), percent=scores, contrasts=contrasts(scores, samples["miou"]))
    floor = all(round(tables["crowded"]["contrasts"][f"soft_full64_vs_{r}"]["ci95"][0], 12)
                >= -0.5 for r in REFERENCES)
    return dict(tables=tables, methods=list(METHODS), draws=draws, bootstrap_seed=42,
                crowded_screen=floor), samples
