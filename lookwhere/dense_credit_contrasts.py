"""K72 paired training contrasts and the two-seed development decision."""

from collections.abc import Mapping
from numbers import Real

import numpy as np

from .dense_credit_stats import _validate, paired


_CONTRASTS = (
    "replay-exchange", "replay-control", "exchange-control",
    "replay1-exchange1", "replay1-control", "exchange1-control",
    "replay1-replay", "exchange1-exchange",
    "replay-frozen", "control-frozen",
    "replay-lookwhere", "replay-grid", "replay1-lookwhere", "replay1-grid",
)
_ARMS = frozenset(arm for name in _CONTRASTS for arm in name.split("-"))


def _check_panel(arms):
    """Check every arm before spending any draws on a partial or shifted panel."""
    if not isinstance(arms, Mapping) or set(arms) != _ARMS:
        raise ValueError("Expected the three K72 references and five trained arms")
    reference = arms["frozen"]
    _validate(reference)
    if reference["pixels"].sum() != 488_668_796:
        raise ValueError("Unexpected calibration valid pixel population")
    targets = reference["targets"]
    for k, images, components in ((3, 1356, 10615), (6, 810, 8489)):
        keep = targets >= k
        if (keep.sum(), targets[keep].sum()) != (images, components):
            raise ValueError(f"Unexpected K72 component population at threshold {k}")
    for name in sorted(_ARMS - {"frozen"}):
        arm = arms[name]
        _validate(arm)
        for field in ("pixels", "targets"):
            if not np.array_equal(arm[field], reference[field]):
                raise ValueError(f"Unpaired per-image {field} for {name}")


def compare(arms, scene_ids, *, draws=20_000):
    """Compare one training seed on authenticated, image-aligned calibration rows.

    Each name is left minus right in percentage points. Seed 42 fixes the same
    canonical scene multiplicities across all pairs and both training seeds.
    The caller supplies the ordered IDs used by references and load_evaluation.
    """
    _check_panel(arms)
    result = {}
    for name in _CONTRASTS:
        left, right = name.split("-")
        result[name] = paired(arms[left], arms[right], scene_ids, draws=draws, seed=42)
    return result


def _pp(panel, contrast, metric, field):
    try:
        value = panel[contrast][metric][field]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Missing {contrast} {metric} {field}") from exc
    if isinstance(value, bool) or not isinstance(value, Real) or not -100 <= value <= 100:
        raise ValueError(f"Invalid {contrast} {metric} {field}")
    return float(value)


def decision(by_seed):
    """Apply docs/replay-credit.md to unrounded estimates, separately by fit.

    Only primary mIoU uses its 97.5% adjusted lower endpoint. Crowded recall
    uses nominal 95% lower endpoints. Every-step and frozen gaps are descriptive.
    """
    if (not isinstance(by_seed, Mapping) or set(by_seed) != {42, 43}
            or any(type(s) is not int for s in by_seed)):
        raise ValueError("Expected exactly integer training seeds 42 and 43")
    flags = {}
    for seed in (42, 43):
        panel = by_seed[seed]
        checks = dict(
            miou_gain=_pp(panel, "replay-exchange", "miou", "delta") >= .50,
            miou_adj_low=_pp(panel, "replay-exchange", "miou", "adj_low") > 0,
            miou_vs_control=_pp(panel, "replay-control", "miou", "delta") > 0,
            crowded_vs_exchange=_pp(panel, "replay-exchange", "crowded_recall", "low") >= -.50,
            crowded_vs_control=_pp(panel, "replay-control", "crowded_recall", "low") >= -.50,
        )
        flags[seed] = {**checks, "pass": all(checks.values())}
    return {"by_seed": flags, "pass": all(row["pass"] for row in flags.values())}
