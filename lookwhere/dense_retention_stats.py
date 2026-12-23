"""PR #57 paired calibration inference for hard masks and component retention."""

from collections.abc import Mapping, Sequence
from itertools import combinations, product

import numpy as np

from .dense_credit_contrasts import _check_panel
from .dense_credit_stats import _CHUNK, _CLASSES, _IMAGES, _METRICS, _SCENES, _group, _percent
from .dense_disruption import GRID, K, require_d2
from .dense_live_stats import Estimates, Panel, _QUANTILES, _pp
from .dense_stats import _integer


_TRAINED = ("control", "metric", "protect", "combined", "shuffled")
_REFS = ("frozen", "lookwhere", "grid")
_ARMS = (*_TRAINED, *_REFS)
_ENDPOINTS = (*_METRICS, "retention")
_FROZEN = "combined-frozen"


def _coverage(arms: Panel, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return crowded counts per image and arm, with distinct targets keyed within image."""
    if not isinstance(arms, Mapping) or set(arms) != set(_ARMS):
        raise ValueError("Expected five retention fits and three K72 references")
    # Reuse the PR #54 population and per-image count checks for five fits.
    _check_panel(dict(control=arms["control"], exchange=arms["metric"], replay=arms["protect"],
                      exchange1=arms["combined"], replay1=arms["shuffled"], **{k: arms[k] for k in _REFS}))
    if (not isinstance(labels, np.ndarray) or labels.dtype != np.int16
            or labels.shape != (_IMAGES, GRID**2) or labels.min() < -1 or labels.max() >= GRID**2 // 3):
        raise ValueError("Expected aligned int16 component labels on the 37x37 grid")
    targets = labels.max(axis=1).astype(np.int64) + 1
    if not np.array_equal(targets, arms["frozen"]["targets"]):
        raise ValueError("Labels disagree with per-image target counts")
    # Check contiguous IDs and 3–25 cells per target before looking at any selections.
    width = int(targets.max())
    i, j = np.nonzero(labels >= 0)
    sizes = np.bincount(i * width + labels[i, j], minlength=_IMAGES * width).reshape(_IMAGES, width)
    eligible = sizes[np.arange(width) < targets[:, None]]
    if eligible.min() < 3 or eligible.max() > 25:
        raise ValueError("Missing component ID or invalid component size")

    def present(name):
        sites = arms[name].get("sites")
        if not isinstance(sites, np.ndarray) or sites.shape != (_IMAGES, K):
            raise ValueError("Expected one ordered K72 layout per image")
        require_d2(sites)
        chosen = np.take_along_axis(labels, sites, axis=1)
        hit = np.zeros((_IMAGES, width + 1), dtype=bool)
        np.put_along_axis(hit, chosen + 1, True, axis=1)
        hit = hit[:, 1:]  # Column zero catches ignored sites, including background.
        if not np.array_equal(hit.sum(axis=1), arms[name]["hits"]):
            raise ValueError(f"Sites disagree with per-image hit counts for {name}")
        hit[targets < 6] = False
        return hit

    initial = present("frozen")
    if not initial.any():
        raise ValueError("No initially covered crowded components")
    covered = np.empty((_IMAGES, len(_ARMS)), dtype=np.int64)
    retained = np.empty_like(covered)
    for j, name in enumerate(_ARMS):
        hit = initial if name == "frozen" else present(name)
        covered[:, j] = hit.sum(axis=1)
        retained[:, j] = (hit & initial).sum(axis=1)
    return covered, retained


def transitions(arms: Panel, labels: np.ndarray) -> dict[str, dict[str, int | float]]:
    """Counts on crowded images relative to the frozen head. Retention is a percentage."""
    covered, retained = _coverage(arms, labels)
    initial = int(covered[:, _ARMS.index("frozen")].sum())
    result = {}
    for name, now, kept in zip(_ARMS, covered.sum(0).tolist(), retained.sum(0).tolist(), strict=True):
        result[name] = dict(initially_covered=initial, retained=kept, lost=initial - kept,
                            newly_acquired=now - kept, covered=now, retention=100 * kept / initial)
    return result


def _scores(arms: Panel, scenes: Sequence[str], labels: np.ndarray, draws: int) -> dict[str, np.ndarray]:
    covered, retained = _coverage(arms, labels)
    # Append one numerator/denominator column to the PR #54 scene totals.
    table = np.zeros((_SCENES, len(_ARMS), 2, _CLASSES + 4))
    for j in range(0, len(_ARMS), 2):
        a, b = _ARMS[j:j + 2]
        table[:, j:j + 2, :, :-1] = _group(arms[a], arms[b], scenes)
    _, scene = np.unique(np.asarray(scenes, dtype=object), return_inverse=True)
    np.add.at(table[:, :, 0, -1], scene, retained)
    initial = covered[:, _ARMS.index("frozen")]
    np.add.at(table[:, :, 1, -1], scene, initial[:, None])

    scores = np.empty((draws + 1, len(_ARMS), len(_ENDPOINTS)))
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
        scores[start + 1:start + n + 1] = _percent(totals)
    return {name: scores[:, j] for j, name in enumerate(_ARMS)}


def _contrast(a: np.ndarray, b: np.ndarray) -> Estimates:
    delta = a - b
    bounds = np.quantile(delta[1:], _QUANTILES, axis=0)
    result = {}
    for j, name in enumerate(_ENDPOINTS):
        low, high, adj_low, adj_high = bounds[:, j].tolist()
        result[name] = dict(a=float(a[0, j]), b=float(b[0, j]), delta=float(delta[0, j]),
                            low=low, high=high, adj_low=adj_low, adj_high=adj_high)
    return result


def compare(arms: Panel, scenes: Sequence[str], labels: np.ndarray, *, draws: int = 20_000) -> dict[str, Estimates]:
    """All 25 contrasts for one seed. Scores are percentages, differences in pp.

    The four adjusted endpoints are combined minus frozen mIoU and combined
    minus shuffled retention in both seeds. Crowded recall uses nominal
    bounds. The comparison with protect uses observed mIoU alone.
    """
    scores = _scores(arms, scenes, labels, _integer(draws, "draws"))
    result = {}
    for b, a in combinations(_TRAINED, 2):
        if b == "combined":
            a, b = b, a
        result[f"{a}-{b}"] = _contrast(scores[a], scores[b])
    for a, b in product(_TRAINED, _REFS):
        result[f"{a}-{b}"] = _contrast(scores[a], scores[b])
    return result


def decision(by_seed: Mapping[int, Mapping[str, Estimates]]) -> dict:
    """Apply every gate to unrounded endpoints separately in each training seed."""
    if (not isinstance(by_seed, Mapping) or set(by_seed) != {42, 43}
            or any(type(s) is not int for s in by_seed)):
        raise ValueError("Expected exactly integer training seeds 42 and 43")
    flags = {}
    for seed in (42, 43):
        panel = by_seed[seed]
        checks = dict(
            miou_gain=_pp(panel, _FROZEN, "miou", "delta") >= .50,
            miou_adj_low=_pp(panel, _FROZEN, "miou", "adj_low") > 0,
            retention_adj_low=_pp(panel, "combined-shuffled", "retention", "adj_low") > 0,
            miou_vs_protect=_pp(panel, "combined-protect", "miou", "delta") > 0,
            crowded_vs_frozen=_pp(panel, _FROZEN, "crowded_recall", "low") >= -.50,
        )
        flags[seed] = {**checks, "pass": all(checks.values())}
    return {"by_seed": flags, "pass": all(row["pass"] for row in flags.values())}
