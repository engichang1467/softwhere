"""Post hoc PR55 sensitivity to a global arm priority for exact score ties.

The caller supplies one authenticated image panel in the common column order
control, exchange, replay, live_exchange, live_replay. Locations alone define
the supplied scores. Labels are used only to evaluate the resulting choices.
No resampling, model calls or file access. The ranges describe tie dependence
on the saved panel and carry no sampling or generalization interpretation.
"""

from collections.abc import Mapping
from fractions import Fraction
from itertools import permutations

import numpy as np


_RULES = ("retain", "medoid", "spread")
_ARMS = 5


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _array(x, shape):
    _require(isinstance(x, np.ndarray) and not np.ma.isMaskedArray(x)
             and x.dtype == np.int64 and x.shape == shape, "Expected an aligned int64 array")
    return np.asarray(x)


def _inputs(batch, scores):
    _require(isinstance(batch, Mapping) and isinstance(scores, Mapping)
             and set(scores) == set(_RULES), "Missing batch or unexpected rules")
    x = batch.get("I")
    _require(isinstance(x, np.ndarray) and x.ndim == 3
             and 1 <= x.shape[0] <= 2019 and x.shape[1] == _ARMS and 1 <= x.shape[2] <= 150,
             "Expected image by five arms by class counts")
    n, a, _ = x.shape
    if "unit" in batch:
        _require(np.array_equal(_array(batch["unit"], (n,)), np.arange(n)), "Image units required")
    i, u = (_array(batch.get(k), x.shape) for k in ("I", "U"))
    hits = _array(batch.get("hits"), (n, a))
    targets = _array(batch.get("targets"), (n,))
    _require(i.min() >= 0 and np.all(i <= u) and u.max() <= 518**2, "Invalid dense counts")
    _require(np.all((targets == 0) | (targets >= 6)) and targets.max() <= 1369//3
             and hits.min() >= 0 and hits.max() <= 72 and np.all(hits <= targets[:, None]),
             "Invalid crowded counts")
    components = int(targets.sum())
    _require(components > 0, "Missing crowded support")
    return (i, u, hits), components, {k: _array(scores[k], (n, a)) for k in _RULES}


def _miou(i, u):
    _require(np.all(u > 0), "Missing pooled class support")
    return Fraction(100, len(u)) * sum(Fraction(int(x), int(y)) for x, y in zip(i, u, strict=True))


def _rule(score, arrays, totals, components):
    n = len(score)
    top = score == score.max(axis=1, keepdims=True)
    ties = int(np.count_nonzero(top.sum(axis=1) > 1))
    # A single priority order picks the same arm on every row with the
    # same set of maximizing arms. There are at most 31 distinct sets.
    winners, group, sizes = np.unique(top, axis=0, return_inverse=True, return_counts=True)
    rows = np.arange(len(winners))

    def pool(x):
        pooled = np.zeros((len(rows), *x.shape[1:]), dtype=np.int64)
        np.add.at(pooled, group.reshape(-1), x)
        return pooled

    i, u, h = map(pool, arrays)
    all_i, all_u, all_h = totals
    done = set()
    dm, dh = [], []
    for order in permutations(range(_ARMS)):
        chosen = tuple(order[j] for j in winners[:, order].argmax(axis=1))
        if chosen in done:
            continue
        done.add(chosen)
        arm = np.asarray(chosen, dtype=np.int64)
        counts = np.zeros(_ARMS, dtype=np.int64)
        np.add.at(counts, arm, sizes)
        ix = rows, arm
        covered = int(h[ix].sum())
        miou = _miou(i[ix].sum(0), u[ix].sum(0))
        crowded = Fraction(100*covered, components)
        # Fixed counts give every image probability counts[a]/n for arm a.
        # The common divisor n cancels in each ratio of expected I and U.
        # All dot products are <= n**2 * 518**2 < 2**41, even for all ties.
        neutral_miou = _miou(counts @ all_i, counts @ all_u)
        neutral_crowded = Fraction(100*int(counts @ all_h), n*components)
        dm.append(miou-neutral_miou)
        dh.append(crowded-neutral_crowded)
        if len(done) == 1:  # permutations starts with the lower-ID priority.
            result = dict(counts=counts.tolist(), ties=ties, covered=covered,
                          miou=float(miou), crowded=float(crowded),
                          neutral_miou=float(neutral_miou), neutral_crowded=float(neutral_crowded),
                          delta_miou=float(dm[0]), delta_crowded=float(dh[0]))
    result["range_miou"] = [float(min(dm)), float(max(dm))]
    result["range_crowded"] = [float(min(dh)), float(max(dh))]
    return result


def sensitivity(batch: Mapping, scores: Mapping) -> dict:
    """Return JSON-safe retain, medoid and spread summaries for one seed.

    Pass cohort(..., grouped=False) and higher-is-better int64[n,5] scores.
    Use counts across all n images, including noncrowded and void images.
    The primary order favors the lowest arm index. counts gives five image
    totals, ties counts images with multiple maximizing arms, and covered
    counts distinct crowded hits. miou and crowded are pooled percentages.
    neutral_miou and neutral_crowded use expected pooled counts under a
    uniform reshuffle preserving arm frequencies. delta_miou and delta_crowded
    subtract these neutral percentages from the corresponding observed scores.
    Positive values favor the location rule. range_miou and range_crowded
    give [min, max] deltas in pp across all 120 global orders, each using its
    own neutral counts. All ratios and differences stay exact until output.
    Missing class or crowded support raises ValueError.
    """
    arrays, components, fields = _inputs(batch, scores)
    totals = tuple(x.sum(0) for x in arrays)
    return {k: _rule(fields[k], arrays, totals, components) for k in _RULES}
