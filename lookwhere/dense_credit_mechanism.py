"""Exploratory PR #54 diagnostics on the fixed PR #53 reversal panel."""

from collections.abc import Mapping, Sequence
from typing import TypedDict

import numpy as np

from .dense_disruption import GRID, K, require_d2
from .dense_stats import _integer


_IMAGES, _SCENES = 2019, 2010
_CONFIRMED = {42: 147, 43: 157}
_PAIRS = (("replay", "exchange"), ("replay1", "exchange1"))
_ARMS = ("control", "exchange", "replay", "exchange1", "replay1")
_BOOTSTRAP_SEED = 42


class ArmSummary(TypedDict):
    agreed: int
    margin_ties: int
    agreement_pct: float
    signed_margin: float


class Difference(TypedDict):
    delta: float
    low: float
    high: float


class SiteChanges(TypedDict):
    equal_sets: int
    equal_sets_pct: float
    changed_sets: int
    changed_sets_pct: float
    changed_orders: int
    changed_orders_pct: float
    order_only: int
    order_only_pct: float
    mean_changed_sites: float
    mean_changed_slots: float


class ConfirmedSiteChanges(SiteChanges):
    denominator: int


class Contrast(TypedDict):
    agreement_pp: Difference
    signed_margin: Difference
    sites: SiteChanges
    sites_confirmed: ConfirmedSiteChanges


class Mechanism(TypedDict):
    seed: int
    images: int
    scenes: int
    confirmed: int
    confirmed_scenes: int
    bootstrap_seed: int
    draws: int
    arms: dict[str, ArmSummary]
    contrasts: dict[str, Contrast]


def _panel(arms, seed, names=_ARMS):
    if not isinstance(arms, Mapping) or set(arms) != set(names):
        raise ValueError("Expected exactly the five trained credit arms")
    reference = None
    for name in names:
        row = arms[name]
        if not isinstance(row, Mapping):
            raise ValueError("Expected a loaded evaluation per arm")
        signs, margins, sites = (row.get(k) for k in ("signs", "margins", "sites"))
        if (not isinstance(signs, np.ndarray) or signs.shape != (_IMAGES,) or signs.dtype.kind != "i"
                or not np.isin(signs, (-1, 0, 1)).all() or np.count_nonzero(signs) != _CONFIRMED[seed]):
            raise ValueError("Wrong PR #53 reversal count or signs")
        if reference is None:
            reference = signs
        elif not np.array_equal(reference, signs):
            raise ValueError("Unpaired PR #53 reversal signs")
        # Each margin is a difference of two finite FP32 live scores.
        if (not isinstance(margins, np.ndarray) or margins.shape != (_IMAGES,) or margins.dtype.kind != "f"
                or not np.isfinite(margins).all() or (margins[signs == 0] != 0).any()
                or float(np.abs(margins).max()) > 2 * float(np.finfo(np.float32).max)):
            raise ValueError("Invalid or off-panel margins")
        if not isinstance(sites, np.ndarray) or sites.shape != (_IMAGES, K):
            raise ValueError("Expected one ordered K72 layout per image")
    for name in names:
        require_d2(arms[name]["sites"])
    return reference


def _sites(a, b) -> SiteChanges:
    """Count replay-only sites once. A permutation changes slots but no sites."""
    n = len(a)
    occupied = np.zeros((n, GRID**2), dtype=bool)
    np.put_along_axis(occupied, b, True, axis=1)
    displaced = (~np.take_along_axis(occupied, a, axis=1)).sum(axis=1)
    slots = (a != b).sum(axis=1)
    changed, orders = int(np.count_nonzero(displaced)), int(np.count_nonzero(slots))
    equal, order_only = n - changed, orders - changed
    return dict(equal_sets=equal, equal_sets_pct=100 * equal / n,
                changed_sets=changed, changed_sets_pct=100 * changed / n,
                changed_orders=orders, changed_orders_pct=100 * orders / n,
                order_only=order_only, order_only_pct=100 * order_only / n,
                mean_changed_sites=float(displaced.mean()), mean_changed_slots=float(slots.mean()))


def _intervals(scene, keep, values, draws):
    # Aggregate paired differences before resampling. Both arms have exactly
    # the same panel, so each draw has one common image denominator.
    differences = [values[a] - values[b] for a, b in _PAIRS]
    table = np.zeros((_SCENES, 1 + 2 * len(_PAIRS)), dtype=np.float64)
    np.add.at(table, scene, np.column_stack((keep, *differences)))
    rng = np.random.Generator(np.random.PCG64(_BOOTSTRAP_SEED))
    estimates = np.empty((draws, table.shape[1] - 1))
    for start in range(0, draws, 128):
        count = min(128, draws - start)
        sample = rng.integers(_SCENES, size=(count, _SCENES))
        sample += _SCENES * np.arange(count)[:, None]
        weights = np.bincount(sample.ravel(), minlength=count * _SCENES).reshape(count, _SCENES)
        totals = weights @ table
        if (totals[:, 0] <= 0).any():
            raise ValueError("Empty reversal panel in a scene draw")
        estimates[start:start + count] = totals[:, 1:] / totals[:, :1]
    return np.quantile(estimates, [.025, .975], axis=0).T.tolist()


def _summaries(arms, seed, names):
    signs = _panel(arms, seed, names)
    keep = signs != 0
    confirmed = int(keep.sum())
    summaries: dict[str, ArmSummary] = {}
    values = {}
    for name in names:
        signed = signs * arms[name]["margins"].astype(np.float64)
        chosen = signed[keep]
        agreed = int((chosen > 0).sum())
        summaries[name] = dict(agreed=agreed, margin_ties=int((chosen == 0).sum()),
                               agreement_pct=100 * agreed / confirmed, signed_margin=float(chosen.mean()))
        values[name] = np.column_stack((100.0 * (signed > 0), signed))
    return keep, confirmed, summaries, values


def observed_panel(arms, seed, names):
    """Audit the PR53 diagnostic on a different arm set without reusing PR54 contrasts."""
    keep, confirmed, summaries, _ = _summaries(arms, seed, names)
    return dict(seed=seed, images=len(keep), confirmed=confirmed, arms=summaries)


def mechanism(arms: Mapping[str, Mapping[str, np.ndarray]], scene_ids: Sequence[str],
              seed: int, *, draws: int = 20_000) -> Mechanism:
    """Summarize one seed's aligned load_evaluation outputs without pooling fits.

    Agreement requires a strictly positive signed owner-score margin. Exact
    ties remain in the denominator. Contrasts subtract exchange from replay,
    with nominal paired 95% percentile intervals over all calibration scenes.
    sites covers all calibration images. sites_confirmed uses only the fixed
    PR #53 reversal images, including live ties. Its denominator counts images
    and includes each confirmed image in a linked scene.
    Changed orders include any differing slot. Order-only rows have identical
    sets. Mean changed sites counts replay additions per image, once each.
    """
    seed = _integer(seed, "seed")
    draws = _integer(draws, "draws")
    if seed not in _CONFIRMED:
        raise ValueError("Expected training seed 42 or 43")
    ids = np.asarray(scene_ids, dtype=object)
    if ids.shape != (_IMAGES,) or any(not isinstance(s, str) or not s.strip() for s in ids):
        raise ValueError("Expected one nonempty scene ID per image")
    unique, scene = np.unique(ids, return_inverse=True)
    if len(unique) != _SCENES:
        raise ValueError("Expected 2,010 distinct scenes")

    keep, confirmed, summaries, values = _summaries(arms, seed, _ARMS)
    bounds = _intervals(scene, keep, values, draws)
    contrasts: dict[str, Contrast] = {}
    for j, (a, b) in enumerate(_PAIRS):
        left, right = summaries[a], summaries[b]
        x, y = arms[a]["sites"], arms[b]["sites"]
        lo, hi = bounds[2 * j]
        low, high = bounds[2 * j + 1]
        contrasts[f"{a}_vs_{b}"] = dict(
            agreement_pp=dict(delta=left["agreement_pct"] - right["agreement_pct"], low=lo, high=hi),
            signed_margin=dict(delta=left["signed_margin"] - right["signed_margin"], low=low, high=high),
            sites=_sites(x, y),
            sites_confirmed=ConfirmedSiteChanges(denominator=confirmed, **_sites(x[keep], y[keep])))
    return dict(seed=seed, images=_IMAGES, scenes=_SCENES, confirmed=confirmed,
                confirmed_scenes=int(np.unique(scene[keep]).size), bootstrap_seed=_BOOTSTRAP_SEED,
                draws=draws, arms=summaries, contrasts=contrasts)
