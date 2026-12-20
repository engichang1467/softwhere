"""Post hoc PR55 map replacement attribution on the crowded calibration panel.

outcomes[i, p, s] holds gained and lost distinct components for image i
relative to live exchange (E) at the SAME execution order ORDERS[p].
Mask bit 1 << m replaces map identity m with live replay (R), independent
of its execution position. Positive net means more coverage under R.
Gain and loss are distinct games. Their marginal contributions can be
negative, e.g. when a replacement undoes a previous loss.

Native means execution (0, 1, 2, 3). Average weights each of the 24 orders
equally. For map m at position j, average the six orders placing m there.
Insertion paths used to verify Shapley values never change execution order.
The intervals are nominal paired scene percentiles conditional on these
two fits. Permutations are a finite design, not additional observations.
This replacement game cannot identify a training mechanism or hybrid mIoU.
"""

from itertools import permutations

import numpy as np

from concordance import weights


ORDERS = tuple(permutations(range(4)))
_FACTORS = (6, 2, 2, 6)  # |S|! (3 - |S|)!
_SCALE = 24 * 24  # insertion and execution averages, exact until reporting
_VIEWS = ("native", "average", "native_minus_average")


def _positive(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"Expected positive integer {name}")
    return int(value)


def _validate(outcomes, targets, scene, n_scenes):
    if any(not isinstance(x, np.ndarray) or x.dtype != np.int64 for x in (outcomes, targets, scene)):
        raise ValueError("Counts and scene indices must be int64 arrays")
    if (targets.ndim != 1 or not targets.size or scene.shape != targets.shape
            or outcomes.shape != (len(targets), 24, 16, 2)):
        raise ValueError("Expected aligned images by 24 orders, 16 masks and two counts")
    if (targets.min() < 6 or targets.max() > 37**2 // 3
            or scene.min() < 0 or scene.max() >= n_scenes):
        raise ValueError("Invalid crowded targets or scene index")
    if n_scenes == 2010 or len(targets) == 810:
        if ((len(targets), int(targets.sum()), n_scenes) != (810, 8489, 2010)
                or len(np.unique(scene)) < 810 - (2019 - 2010)):
            raise ValueError("Unexpected PR55 calibration population")
    if outcomes.min() < 0 or outcomes.max() > 72 or outcomes[:, :, 0].any():
        raise ValueError("Expected distinct K72 counts and zero change at the empty mask")
    # For each image/order there must be a feasible common E hit count H:
    # max(loss) <= H <= min(targets - max(gain), 72 - max(gain - loss)).
    gain, loss = outcomes[..., 0], outcomes[..., 1]
    minimum = loss.max(axis=2)
    if ((minimum + gain.max(axis=2) > targets[:, None]).any()
            or (minimum + (gain - loss).max(axis=2) > 72).any()):
        raise ValueError("Incompatible gains and losses for one same-order E endpoint")


def _shapley24(y):
    """Return 24 times each attribution, axes image, execution, identity, game."""
    phi = np.zeros((*y.shape[:2], 4, 2), dtype=np.int64)
    for m in range(4):
        bit = 1 << m
        for mask in range(16):
            if not mask & bit:
                phi[:, :, m] += _FACTORS[mask.bit_count()] * (y[:, :, mask | bit] - y[:, :, mask])

    # Independently telescope the 24 insertion paths at every fixed execution.
    paths = np.zeros_like(phi)
    for insertion in permutations(range(4)):
        mask = 0
        for m in insertion:
            nxt = mask + 2**m
            paths[:, :, m] += y[:, :, nxt] - y[:, :, mask]
            mask = nxt
    if not np.array_equal(paths, phi):
        raise ArithmeticError("Subset weights and insertion paths disagree")
    if not np.array_equal(phi.sum(axis=2), 24 * (y[:, :, 15] - y[:, :, 0])):
        raise ArithmeticError("Per-image gain or loss conservation failed")
    return phi


def _cells(y):
    """Collapse execution orders within each image before any scene resampling."""
    phi = _shapley24(y)
    cells = {}
    for m in (None, 0, 1, 2, 3):
        effect = 24 * y[:, :, 15] if m is None else phi[:, :, m]
        native = effect[:, 0] * 24
        average = effect.sum(axis=1)
        cells[m, "native"] = native
        cells[m, "average"] = average
        cells[m, "native_minus_average"] = native - average
        if m is None:
            continue
        for j in range(4):
            selected = [p for p, order in enumerate(ORDERS) if order[j] == m]
            if len(selected) != 6:
                raise ArithmeticError("Unbalanced execution positions")
            cells[m, j] = effect[:, selected].sum(axis=1) * 4
        if not np.array_equal(sum(cells[m, j] for j in range(4)), 4 * average):
            raise ArithmeticError("Position averages do not recover map attribution")
    for view in _VIEWS:
        if not np.array_equal(sum(cells[m, view] for m in range(4)), cells[None, view]):
            raise ArithmeticError("Map effects do not recover the endpoint gap")
    return cells


def _summaries(cells, targets, scene, n_scenes, draws):
    # Each column is one contrast measured on the same images. A scene with no
    # crowded images stays in the sampling frame with a zero denominator term.
    values = np.stack(list(cells.values()), axis=1)
    pooled = np.zeros((n_scenes, len(cells) + 1), dtype=np.float64)
    np.add.at(pooled[:, 0], scene, targets)
    np.add.at(pooled[:, 1:], scene, values[..., 0] - values[..., 1])
    counts = values.sum(axis=0)
    total = int(targets.sum())
    net = counts[:, 0] - counts[:, 1]
    if pooled[:, 0].sum() != total or not np.array_equal(pooled[:, 1:].sum(axis=0), net):
        raise ArithmeticError("Scene totals changed the pooled contrast")

    boot = np.empty((draws, len(cells)))
    start = 0
    for w in weights(n_scenes, draws):
        sums = w @ pooled
        if (sums[:, 0] <= 0).any():
            raise ValueError("Empty crowded denominator in a bootstrap draw")
        boot[start:start + len(w)] = 100 * sums[:, 1:] / (_SCALE * sums[:, :1])
        start += len(w)
    if start != draws:
        raise ArithmeticError("Incomplete scene bootstrap")
    lo, hi = np.quantile(boot, (.025, .975), axis=0, overwrite_input=True)
    result = {}
    for col, key in enumerate(cells):
        gain, loss = counts[col].tolist()
        result[key] = dict(gain=gain / _SCALE, loss=loss / _SCALE, net=int(net[col]) / _SCALE,
                           gain_pp=100 * gain / (_SCALE * total), loss_pp=100 * loss / (_SCALE * total),
                           net_pp=dict(estimate=100 * int(net[col]) / (_SCALE * total),
                                       low=float(lo[col]), high=float(hi[col])))
    return result


def analyze(outcomes, targets, scene, *, n_scenes=2010, draws=20_000):
    """Return aggregate counts and percentage points only, for one paired seed.

    Supply int64 arrays [810,24,16,2], [810], [810]. Scene is the canonical
    lexicographic index in the full panel, including noncrowded scenes. Only
    synthetic fixtures use a smaller sampling frame. Keys in maps are zero-based
    identity strings, keys in by_position are one-based position strings.
    Each reported net is gain minus loss. All pp use pooled crowded targets.
    Native minus average is differenced per image, including for its interval.
    """
    n_scenes = _positive(n_scenes, "n_scenes")
    draws = _positive(draws, "draws")
    _validate(outcomes, targets, scene, n_scenes)
    table = _summaries(_cells(outcomes), targets, scene, n_scenes, draws)

    def views(m):
        return {k: table[m, k] for k in _VIEWS}

    maps = {str(m): dict(**views(m), by_position={str(j+1): table[m, j] for j in range(4)})
            for m in range(4)}
    return dict(images=len(targets), targets=int(targets.sum()), n_scenes=n_scenes,
                draws=draws, bootstrap_seed=42, gap=views(None), maps=maps)
