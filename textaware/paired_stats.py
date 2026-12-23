"""Prespecified image-paired contrasts for the TextAware pilot."""

from math import ceil
from statistics import NormalDist

import numpy as np


BUDGETS = (16, 72, 128, 136)
CONNECTORS = {"mlp": ("A", "C"), "gated": ("B", "D")}
METRICS = ("target_recall", "answer_accuracy")
# Two metrics x two contrasts x two training seeds, at 72 sites only.
FAMILY = 8


def paired_intervals(effects, *, family=FAMILY):
    """One set of bootstrap image counts for every column, including both seeds."""
    n, columns = effects.shape
    if not n or not columns or not np.isfinite(effects).all():
        raise ValueError("Expected a finite, nonempty paired effect matrix")
    rng = np.random.default_rng(42)
    draws = np.empty((20_000, columns))
    for start in range(0, len(draws), 250):
        ids = rng.integers(n, size=(250, n))
        counts = np.zeros((250, n), dtype=np.int32)
        np.add.at(counts, (np.arange(250)[:, None], ids), 1)
        draws[start:start+250] = counts @ effects / n
    tails = [0.025, 0.975, 0.025 / family, 1 - 0.025 / family]
    return np.quantile(draws, tails, axis=0).T


def plan_size(disagreements, minimum_gain, *, family=FAMILY):
    """Approximate 80% power for an absolute improvement, measured in fractions.

    E[mean(D1,D2)^2] <= mean(E[D1^2],E[D2^2]) for signed binary
    differences D. Use the upper Wilson estimate for discordance with the
    image count as the effective sample size, including when no pairs differ.
    """
    if not 0 < minimum_gain < 1:
        raise ValueError("Minimum gain must lie between 0 and 1")
    n, p = len(disagreements), np.mean(disagreements)
    z = NormalDist().inv_cdf(0.975)
    upper = (p + z*z/(2*n) + z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))) / (1 + z*z/n)
    factor = NormalDist().inv_cdf(1 - 0.025 / family) + NormalDist().inv_cdf(0.8)
    return ceil(upper * (factor / minimum_gain)**2)


def analyze(scores, *, primary, seeds, connectors, budgets, images, development=None,
            minimum_gain=None, eligible=True):
    """Each cell is [image, question, metric]. No dropping missing questions."""
    if primary not in connectors or 72 not in budgets:
        raise ValueError("The primary connector and 72-site budget are required")
    n = len(images)
    if not n or len(set(images)) != n:
        raise ValueError("Expected unique nonempty image identities")
    summary, contrasts, effects = {}, {}, []
    required = 200
    if development is not None:
        if development["primary"] != primary or set(development["images"]).intersection(images):
            raise ValueError("Development must use the same primary connector and separate images")
        if development["split"] != "development" or not development.get("required_images"):
            raise ValueError("Missing development power plan")
        required = max(200, development["required_images"])

    def cell(seed, arm, k, condition):
        key = (seed, arm, k, condition)
        x = np.asarray(scores.get(key), dtype=float)
        if x.shape != (n, 2, 2) or not np.isin(x, [0, 1]).all():
            raise ValueError(f"Incomplete or invalid paired scores for {key}")
        summary[f"{seed}/{arm}/{k}/{condition}"] = dict(zip(METRICS, x.mean(axis=(0, 1)).tolist()))
        return x

    def add(name, difference, confirm):
        nonlocal required
        for j, metric in enumerate(METRICS):
            paired = difference[:, :, j]
            effects.append(paired.mean(axis=1))
            entry = {"primary": confirm, "difference": float(paired.mean())}
            if confirm:
                entry["discordance"] = float(np.abs(paired).mean())
                if minimum_gain is not None:
                    entry["planned_images"] = plan_size(np.abs(paired), minimum_gain)
                    required = max(required, entry["planned_images"])
            contrasts[f"{name}/{metric}"] = entry

    for seed in seeds:
        for k in budgets:
            gains = {}
            for connector in connectors:
                control, aware = CONNECTORS[connector]
                matched = cell(seed, aware, k, "matched")
                gains[connector] = matched - cell(seed, control, k, "image_only")
                swapped = matched - cell(seed, aware, k, "swapped")
                confirm = connector == primary and k == 72
                add(f"{seed}/{k}/{aware}-{control}", gains[connector], confirm)
                add(f"{seed}/{k}/{aware}-swap", swapped, confirm)
            if len(gains) == 2:
                add(f"{seed}/{k}/interaction", gains["gated"] - gains["mlp"], False)

    intervals = paired_intervals(np.column_stack(effects))
    lower = []
    for entry, bounds in zip(contrasts.values(), intervals):
        entry["nominal_95"] = bounds[:2].tolist()
        if entry["primary"]:
            entry["bonferroni_95"] = bounds[2:].tolist()
            lower.append(bounds[2])
    complete = set(seeds) == {42, 43} and len(lower) == FAMILY
    if development is None and (not complete or minimum_gain is None):
        required = None
    status = "exploratory"
    reasons = []
    if development is None:
        reasons.append("No independent development power plan")
    if not complete:
        reasons.append("Both training seeds and all primary contrasts are required")
    if not eligible:
        reasons.append("Image freshness, review or training schedule unconfirmed")
    if n < (required or 200):
        reasons.append("Insufficient paired images")
    if not reasons:
        status = "pass" if min(lower) > 0 else "fail"
    return dict(status=status, exploratory_reasons=reasons, primary=primary, images=images, image_count=n,
                split="confirmation" if development else "development", required_images=required,
                minimum_gain=development["minimum_gain"] if development else minimum_gain,
                draws=20_000, bootstrap_seed=42, family_size=FAMILY, means=summary, contrasts=contrasts)
