"""Paired K72 inference for the frozen-teacher every-step weight study."""

from collections.abc import Mapping, Sequence
from itertools import combinations, product

import numpy as np

from .dense_credit_contrasts import _check_panel
from .dense_credit_mechanism import Mechanism, mechanism as _mechanism
from .dense_credit_stats import _CHUNK, _CLASSES, _METRICS, _SCENES, _group, _percent
from .dense_live_stats import Estimates, Panel, _contrast, _pp
from .dense_stats import _integer


_TRAINED = ("control", "exchange1", "replay1", "uniform_exchange", "uniform_replay",
            "flip_exchange", "flip_replay")
_REFS = ("frozen", "lookwhere", "grid")
_ARMS = (*_TRAINED, *_REFS)
_FLIP = "flip_replay-flip_exchange"
_CONTROL = "flip_replay-control"
_UNIFORM = "flip_replay-uniform_replay"


def _adapt(arms: Panel, scheme: str) -> dict:
    """Use the first PR #54 pair as a schema for one reduced-weight pair."""
    return dict(control=arms["control"], exchange1=arms["exchange1"], replay1=arms["replay1"],
                exchange=arms[scheme + "_exchange"], replay=arms[scheme + "_replay"])


def _scores(arms: Panel, scenes: Sequence[str], draws: int) -> dict[str, np.ndarray]:
    if not isinstance(arms, Mapping) or set(arms) != set(_ARMS):
        raise ValueError("Expected seven weight-study fits and three K72 references")
    refs = {k: arms[k] for k in _REFS}
    for scheme in ("uniform", "flip"):
        _check_panel({**refs, **_adapt(arms, scheme)})

    # Group once per arm, including zero-target scenes. Limit temporary storage
    # to one pair while constructing the ten-arm sufficient-statistics table.
    table = np.empty((_SCENES, len(_ARMS), 2, _CLASSES + 3))
    for i in range(0, len(_ARMS), 2):
        a, b = _ARMS[i:i + 2]
        table[:, i:i + 2] = _group(arms[a], arms[b], scenes)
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
    return {k: scores[:, j] for j, k in enumerate(_ARMS)}


def compare(arms: Panel, scenes: Sequence[str], *, draws: int = 20_000) -> dict[str, Estimates]:
    """One training seed. Each pair is left minus right in percentage points.

    For interaction, a and b are the flip and uniform replay advantages.
    Form their difference inside every draw. Only the interaction and flip
    replay advantage in mIoU use the 98.75% bounds for the four-test family.
    """
    scores = _scores(arms, scenes, _integer(draws, "draws"))
    flip = scores["flip_replay"] - scores["flip_exchange"]
    uniform = scores["uniform_replay"] - scores["uniform_exchange"]
    result = {"interaction": _contrast(flip, uniform)}
    # Later minus earlier in the registered arm list, irrespective of run order.
    for b, a in combinations(_TRAINED, 2):
        result[f"{a}-{b}"] = _contrast(scores[a], scores[b])
    for a, b in product(_TRAINED, _REFS):
        result[f"{a}-{b}"] = _contrast(scores[a], scores[b])
    return result


def decision(by_seed_contrasts: Mapping[int, Mapping[str, Estimates]]) -> dict:
    """Require all seven unrounded criteria in each seed independently."""
    if (not isinstance(by_seed_contrasts, Mapping) or set(by_seed_contrasts) != {42, 43}
            or any(type(s) is not int for s in by_seed_contrasts)):
        raise ValueError("Expected exactly integer training seeds 42 and 43")
    flags = {}
    for seed in (42, 43):
        panel = by_seed_contrasts[seed]
        checks = dict(
            interaction_adj_low=_pp(panel, "interaction", "miou", "adj_low") > 0,
            miou_gain=_pp(panel, _FLIP, "miou", "delta") >= .50,
            miou_adj_low=_pp(panel, _FLIP, "miou", "adj_low") > 0,
            miou_vs_control=_pp(panel, _CONTROL, "miou", "delta") > 0,
            miou_vs_uniform=_pp(panel, _UNIFORM, "miou", "delta") > 0,
            crowded_vs_exchange=_pp(panel, _FLIP, "crowded_recall", "low") >= -.50,
            crowded_vs_control=_pp(panel, _CONTROL, "crowded_recall", "low") >= -.50,
        )
        flags[seed] = {**checks, "pass": all(checks.values())}
    return {"by_seed": flags, "pass": all(row["pass"] for row in flags.values())}


def mechanism(arms: Panel, scenes: Sequence[str], seed: int, *, draws: int = 20_000) -> Mechanism:
    """Compare replay with exchange under each weighting on the fixed PR #53 panel.

    Both calls validate the same control signs and use identical scene draws.
    The seven trained arms suffice. Reference policies have no fitted margins.
    """
    if not isinstance(arms, Mapping) or set(arms) not in (set(_TRAINED), set(_ARMS)):
        raise ValueError("Expected all seven weight-study fits")
    uniform = _mechanism(_adapt(arms, "uniform"), scenes, seed, draws=draws)
    flip = _mechanism(_adapt(arms, "flip"), scenes, seed, draws=draws)
    result = uniform.copy()
    result["arms"] = {k: uniform["arms"][k] for k in ("control", "exchange1", "replay1")}
    result["contrasts"] = {"replay1_vs_exchange1": uniform["contrasts"]["replay1_vs_exchange1"]}
    for scheme, panel in (("uniform", uniform), ("flip", flip)):
        for branch in ("exchange", "replay"):
            result["arms"][f"{scheme}_{branch}"] = panel["arms"][branch]
        key = f"{scheme}_replay_vs_{scheme}_exchange"
        result["contrasts"][key] = panel["contrasts"]["replay_vs_exchange"]
    return result
