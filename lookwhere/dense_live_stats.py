"""Paired K72 inference for live versus initialization-time replay credit."""

from collections.abc import Mapping, Sequence
from numbers import Real

import numpy as np

from .dense_credit_contrasts import _check_panel
from .dense_credit_mechanism import Mechanism, mechanism as _mechanism
from .dense_credit_stats import _CHUNK, _METRICS, _SCENES, _group, _percent
from .dense_stats import _integer


_TRAINED = ("control", "exchange", "replay", "live_exchange", "live_replay")
_ARMS = (*_TRAINED, "frozen", "lookwhere", "grid")
# The second PR #54 pair supplies a schema for the live arms. All four
# PR #55 credit arms use the same cadence.
_ALIASES = {"live_exchange": "exchange1", "live_replay": "replay1"}
_LIVE = "live_replay-live_exchange"
_CONTROL = "live_replay-control"
_PAIRS = (
    _LIVE, "replay-exchange", _CONTROL, "live_exchange-control",
    "replay-control", "exchange-control", "live_replay-replay", "live_exchange-exchange",
    "live_replay-frozen", "replay-frozen", "control-frozen",
    "live_replay-lookwhere", "live_replay-grid", "replay-lookwhere", "replay-grid",
)
# Two mIoU contrasts in each of two training seeds.
_QUANTILES = (.025, .975, .025 / 4, 1 - .025 / 4)

Panel = Mapping[str, dict[str, np.ndarray]]
Estimates = dict[str, dict[str, float]]


def _scores(arms: Panel, scene_ids: Sequence[str], draws: int) -> dict[str, np.ndarray]:
    """Row zero holds observed percentages. Each later row is one paired draw."""
    if not isinstance(arms, Mapping) or set(arms) != set(_ARMS):
        raise ValueError("Expected the five PR #55 training arms and three K72 references")
    _check_panel({_ALIASES.get(k, k): v for k, v in arms.items()})
    # Group in pairs using the exact PR #54 per-image thresholds and canonical
    # scene order. Retain all scenes, including those without any components.
    table = np.concatenate([_group(arms[a], arms[b], scene_ids)
                            for a, b in zip(_ARMS[::2], _ARMS[1::2], strict=True)], axis=1)
    scores = np.empty((draws + 1, len(_ARMS), len(_METRICS)))
    scores[0] = _percent(table.sum(axis=0))
    flat = table.reshape(_SCENES, -1)
    rng = np.random.Generator(np.random.PCG64(42))
    for start in range(0, draws, _CHUNK):
        n = min(_CHUNK, draws - start)
        sample = rng.integers(_SCENES, size=(n, _SCENES))
        sample += _SCENES * np.arange(n)[:, None]
        counts = np.bincount(sample.ravel(), minlength=n * _SCENES)
        weights = counts.reshape(n, _SCENES).astype(np.float64)
        totals = (weights @ flat).reshape(n, *table.shape[1:])
        scores[1 + start:1 + start + n] = _percent(totals)
    return {name: scores[:, j] for j, name in enumerate(_ARMS)}


def _contrast(a: np.ndarray, b: np.ndarray) -> Estimates:
    delta = a - b
    bounds = np.quantile(delta[1:], _QUANTILES, axis=0)
    result = {}
    for j, metric in enumerate(_METRICS):
        low, high, adj_low, adj_high = bounds[:, j].tolist()
        result[metric] = dict(a=float(a[0, j]), b=float(b[0, j]), delta=float(delta[0, j]),
                              low=low, high=high, adj_low=adj_low, adj_high=adj_high)
    return result


def compare(arms: Panel, scene_ids: Sequence[str], *, draws: int = 20_000) -> dict[str, Estimates]:
    """One training seed, with nominal 95% and adjusted 98.75% paired bounds.

    Ordinary contrasts subtract arm percentages. For interaction, a and b
    are live and frozen-label replay-minus-exchange gaps in percentage points.
    The frozen reference is the unchanged K72 initialization evaluated in PR #53.
    """
    scores = _scores(arms, scene_ids, _integer(draws, "draws"))
    live = scores["live_replay"] - scores["live_exchange"]
    frozen = scores["replay"] - scores["exchange"]
    result = {"interaction": _contrast(live, frozen)}
    for pair in _PAIRS:
        a, b = pair.split("-")
        result[pair] = _contrast(scores[a], scores[b])
    return result


def _pp(panel, contrast, metric, field) -> float:
    try:
        value = panel[contrast][metric][field]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Missing {contrast} {metric} {field}") from exc
    limit = 200 if contrast == "interaction" else 100
    if isinstance(value, bool) or not isinstance(value, Real) or not -limit <= value <= limit:
        raise ValueError(f"Invalid {contrast} {metric} {field}")
    return float(value)


def decision(by_seed: Mapping[int, Mapping[str, Estimates]]) -> dict:
    """Apply the six unrounded development criteria separately to each fit."""
    if (not isinstance(by_seed, Mapping) or set(by_seed) != {42, 43}
            or any(type(s) is not int for s in by_seed)):
        raise ValueError("Expected exactly integer training seeds 42 and 43")
    flags = {}
    for seed in (42, 43):
        panel = by_seed[seed]
        checks = dict(
            interaction_adj_low=_pp(panel, "interaction", "miou", "adj_low") > 0,
            miou_gain=_pp(panel, _LIVE, "miou", "delta") >= .50,
            miou_adj_low=_pp(panel, _LIVE, "miou", "adj_low") > 0,
            miou_vs_control=_pp(panel, _CONTROL, "miou", "delta") > 0,
            crowded_vs_exchange=_pp(panel, _LIVE, "crowded_recall", "low") >= -.50,
            crowded_vs_control=_pp(panel, _CONTROL, "crowded_recall", "low") >= -.50,
        )
        flags[seed] = {**checks, "pass": all(checks.values())}
    return {"by_seed": flags, "pass": all(row["pass"] for row in flags.values())}


def mechanism(arms: Panel, scene_ids: Sequence[str], seed: int, *, draws: int = 20_000) -> Mechanism:
    """Compare both label pairs on the fixed PR #53 confirmed decisions.

    Supply the five trained arms alone or the complete compare panel. The
    three reference layouts have no role in the paired margin diagnostics.
    """
    if not isinstance(arms, Mapping) or set(arms) not in (set(_TRAINED), set(_ARMS)):
        raise ValueError("Expected the five PR #55 training arms")
    adapted = {_ALIASES.get(k, k): arms[k] for k in _TRAINED}
    result = _mechanism(adapted, scene_ids, seed, draws=draws)
    result["arms"] = {k: result["arms"][_ALIASES.get(k, k)] for k in _TRAINED}
    pairs = result["contrasts"]
    pairs["live_replay_vs_live_exchange"] = pairs.pop("replay1_vs_exchange1")
    return result
