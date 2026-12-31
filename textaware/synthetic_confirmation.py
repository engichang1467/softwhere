"""Issue #79 arithmetic on synthetic binary outcomes only. No data or model loader."""
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

READERS = ("B42", "B43")
SEEDS = (42, 43, 44)
CONTROLS = ("fixed_image", "learned_image", "four_by_18", "answer",
            "reward", "paired_h", "unpaired_detail", "random_sign")
ARMS = ("paired", "ordinary", "half", *CONTROLS)
CELLS = ("H_own", "H_swap", "R_own", "R_swap", "R4_own", "R4_swap")
EFFECTS = ("H_minus_ordinary", "H_minus_half", "D_H", "H_minus_R", "T",
           "T_minus_ordinary", "H_minus_R4", "D_H_minus_D_R4")
DRAWS = 10_000
EPS = 1e-14
SCRIPTED = frozenset((i, 0) for i in range(100))


@dataclass(frozen=True)
class Observation:
    reader: str
    photo: int
    pair: int
    seed: int
    direction: int
    # Rows are ARMS and columns are CELLS. Every row is evaluated on the same request.
    valid: np.ndarray
    iou: np.ndarray


def _table(rows, expected_pairs):
    by_key = {}
    roster = defaultdict(set)
    for row in rows:
        if (row.reader not in READERS or type(row.seed) is not int or row.seed not in SEEDS
                or type(row.direction) is not int or row.direction not in (0, 1)
                or any(type(i) is not int or i < 0 for i in (row.photo, row.pair))):
            raise ValueError("invalid reader, seed or pair key")
        if (row.valid.shape != (len(ARMS), len(CELLS)) or row.valid.dtype != np.bool_
                or row.iou.shape != row.valid.shape or not np.isfinite(row.iou).all()
                or (row.iou < 0).any() or (row.iou > 1).any()):
            raise ValueError("invalid cell matrix")
        key = (row.reader, row.photo, row.pair, row.seed, row.direction)
        if key in by_key:
            raise ValueError("duplicate score")
        roster[row.photo].add(row.pair)
        by_key[key] = row.valid & (row.iou >= .5)
    if len(roster) < 2:
        raise ValueError("need at least two artificial photos")
    if {(photo, pair) for photo, pairs in roster.items() for pair in pairs} != expected_pairs:
        raise ValueError("scripted roster mismatch")
    expected = sum(map(len, roster.values())) * 2 * len(READERS) * len(SEEDS)
    if len(by_key) != expected:
        raise ValueError("missing direction, seed or reader")
    return by_key, roster


def _summaries(observation):
    # Count repairs and harms on binary outcomes before averaging, never by
    # differencing two aggregate accuracies.
    a = observation.astype(float)
    paired, ordinary, half = a[:3]
    def effects(x):
        h, swap, r, r_swap, four, four_swap = x
        dh = h - swap
        return dh, dh - (r - r_swap), dh - (four - four_swap)
    dh, t, four_t = effects(paired)
    _, ot, ordinary_four_t = effects(ordinary)
    primary = [paired[0] - ordinary[0], paired[0] - half[0], dh, paired[0] - paired[2],
               t, t - ot, paired[0] - paired[4], four_t]
    reference = np.stack([ordinary, half, np.tile(paired[2:4], 3),
                          np.tile(paired[4:6], 3)])
    delta = paired - reference
    return np.concatenate([primary, paired[0] - a[3:, 0], a.flatten(),
                           (delta > 0).flatten(), (delta < 0).flatten(),
                           [ordinary[0]-ordinary[4], ordinary_four_t]])


def photo_vectors(rows, *, expected_pairs=SCRIPTED):
    """Reduce directions, then pairs per photo, then aligned scorer seeds per reader."""
    records, roster = _table(rows, expected_pairs)

    def pair_vector(reader, photo, pair, seed):
        return np.mean([_summaries(records[reader, photo, pair, seed, d]) for d in (0, 1)], axis=0)

    def photo_vector(reader, photo):
        return np.mean([np.mean([pair_vector(reader, photo, p, seed)
                                 for p in sorted(roster[photo])], axis=0) for seed in SEEDS], axis=0)

    vectors = np.array([[photo_vector(r, p) for p in sorted(roster)] for r in READERS])
    return vectors


def holm(p):
    if (len(p) != len(CONTROLS) or not np.isfinite(p).all()
            or np.any(np.asarray(p) < 0) or np.any(np.asarray(p) > 1)):
        raise ValueError("require eight valid probabilities")
    order = np.argsort(p, kind="stable")
    result = np.empty(len(order))
    result[order] = np.minimum(1., np.maximum.accumulate(np.asarray(p)[order] * np.arange(len(p), 0, -1)))
    return result


def _draws(values):
    """Each draw uses the same whole-photo multiplicities in every arm and reader."""
    n = values.shape[1]
    rng = np.random.default_rng(42)
    flat = values[:, :, :16].transpose(1, 0, 2).reshape(n, -1)
    chunks = []
    for start in range(0, DRAWS, 256):
        counts = rng.multinomial(n, np.full(n, 1 / n), size=min(256, DRAWS - start))
        chunks.append((counts @ flat) / n)
    return np.concatenate(chunks).reshape(DRAWS, len(READERS), 16)


def _report(values, draws):
    point = values.mean(0)
    lower = np.quantile(draws[:, :8], .05, axis=0)
    constant = np.ptp(values[:, :16], axis=0) <= EPS
    # Treat numerical noise at zero conservatively for this binary-outcome fixture.
    lower[np.abs(lower) <= EPS] = 0.
    passed = (lower > 0) & ~constant[:8]
    # Center each bootstrap distribution at zero under the null.
    p = (1 + ((draws[:, 8:] - point[8:16]) >= point[8:16] - EPS).sum(0)) / (DRAWS + 1)
    p[constant[8:]] = 1.
    adjusted = holm(p)
    cells = point[16:16+len(ARMS)*6].reshape(len(ARMS), 6)
    changes = point[16+len(ARMS)*6:-2].reshape(2, 4, 6)
    return dict(
        six=bool(passed[:6].all()), eight=bool(passed.all()),
        effects={name: dict(estimate=float(point[i]), lower95=float(lower[i]),
                            constant=bool(constant[i]), passed=bool(passed[i]),
                            discordant_photos=int(np.count_nonzero(np.abs(values[:, i]) > EPS)))
                 for i, name in enumerate(EFFECTS)},
        matched={name: dict(delta=float(point[8+i]), raw_p=float(p[i]), holm_p=float(adjusted[i]),
                            constant=bool(constant[8+i]), supported=bool(adjusted[i] <= .05))
                 for i, name in enumerate(CONTROLS)},
        accuracy={arm: dict(zip(CELLS, row.tolist())) for arm, row in zip(ARMS, cells)},
        changes={name: {cell: dict(repairs=float(changes[0, i, j]), harms=float(changes[1, i, j]))
                        for j, cell in enumerate(CELLS[:stop])}
                 for i, (name, stop) in enumerate((("ordinary", 6), ("half", 6), ("R", 2), ("R4", 2)))},
        ordinary_R4=dict(matched=float(point[-2]), interaction=float(point[-1])),
    )


def assess(rows):
    vectors = photo_vectors(rows)
    draws = _draws(vectors)
    return {r: _report(vectors[i], draws[:, i]) for i, r in enumerate(READERS)}
