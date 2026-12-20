"""Synthetic checks against direct enumeration, independent of bitsets."""

from itertools import combinations

import numpy as np
import pytest

from lookwhere.dense_gap_oracle import native_d2_conflicts, solve


def cell(y, x):
    return 37 * y + x


def edge(i):
    y, x = divmod(int(i), 37)
    return y in (0, 36) or x in (0, 36)


def separated(a, b):
    ay, ax = divmod(int(a), 37)
    by, bx = divmod(int(b), 37)
    return max(abs(ay-by), abs(ax-bx)) >= 2


def case(remaining, budget):
    anchors = [cell(y, x) for y in range(3, 19, 2)
               for x in range(3, 19, 2)]
    removed = [cell(0 if j < budget else 20, 2*j+2)
               for j in range(8)]
    prefix = [cell(24, 2*j+2) for j in range(8-remaining)]
    return (np.asarray(anchors + removed, dtype=np.int64),
            np.asarray(anchors + prefix, dtype=np.int64),
            np.full(1369, -1, dtype=np.int64))


def check(native, fixed, labels, remaining, budget):
    answer = solve(native, fixed, labels, remaining, budget)
    assert answer.shape == (remaining,)
    assert answer.dtype == np.int64
    assert np.array_equal(answer, solve(native, fixed, labels,
                                        remaining, budget))
    assert np.all((answer >= 0) & (answer < 1369))
    assert not set(answer).intersection(native)
    assert sum(map(edge, answer)) <= budget
    final = np.concatenate([fixed, answer])
    assert len(set(final)) == 72
    assert all(separated(a, b) for a, b in combinations(final, 2))
    return len(set(labels[answer]) - set(labels[fixed]) - {-1})


def brute(native, fixed, labels, remaining, budget):
    """Independent sparse-target enumeration with no search pruning."""
    present = set(labels[fixed]) | {-1}
    original = set(native)
    candidates = [
        i for i in np.flatnonzero(labels >= 0)
        if i not in original and labels[i] not in present
        and all(separated(i, f) for f in fixed)
    ]
    best = 0
    for size in range(1, min(remaining, len(candidates)) + 1):
        for choices in combinations(candidates, size):
            if sum(map(edge, choices)) > budget:
                continue
            if all(separated(a, b) for a, b in combinations(choices, 2)):
                best = max(best, len({labels[i] for i in choices}))
    return best


@pytest.mark.parametrize("remaining,budget", [
    (0, 0), (0, 8), (1, 8), (8, 0), (8, 8),
])
def test_empty_targets_and_legal_fillers(remaining, budget):
    n, f, y = case(remaining, budget)
    assert check(n, f, y, remaining, budget) == 0


def test_greedy_trap_requires_skipping_component():
    n, f, y = case(2, 0)
    # The center singleton blocks both sides. Opposite sides are legal.
    y[[cell(29, 29), cell(30, 29)]] = 0
    y[cell(30, 30)] = 100000
    y[[cell(29, 31), cell(30, 31)]] = 73
    y[n[-1]] = 90               # Forbidden original.
    y[cell(2, 2)] = 91          # Adjacent to a fixed site.
    y[f[0]] = y[cell(32, 32)] = 92  # Already covered.
    assert check(n, f, y, 2, 0) == 2
    assert set(y[solve(n, f, y, 2, 0)]) == {0, 73}


def test_border_budget_and_duplicate_label_choices():
    n, f, y = case(3, 1)
    y[cell(36, 26)] = 0
    y[cell(36, 30)] = 1
    y[cell(36, 34)] = 2
    y[cell(30, 26)] = 0
    y[cell(30, 30)] = 3
    assert check(n, f, y, 3, 1) == 3

    n, f, y = case(3, 0)
    y[[cell(36, 25), cell(36, 30)]] = [0, 1]
    assert check(n, f, y, 3, 0) == 0


def test_prefix_spends_border_allowance():
    n, f, y = case(7, 1)
    f[-1] = cell(36, 30)
    y[cell(36, 26)] = 0
    assert check(n, f, y, 7, 0) == 0
    with pytest.raises(ValueError, match="Border allowance"):
        solve(n, f, y, 7, 1)


def test_discarded_native_conflict_is_auditable():
    n, f, y = case(8, 0)
    assert native_d2_conflicts(n) == 0
    n[-1] = cell(3, 4)
    assert native_d2_conflicts(n) == 2
    assert check(n, f, y, 8, 0) == 0
    f[1] = n[-1]
    with pytest.raises(ValueError, match="D2"):
        solve(n, f, y, 8, 0)


def test_exhaustive_sparse_random_instances():
    rng = np.random.default_rng(42)
    region = np.array([cell(y, x) for y in range(32, 37)
                       for x in range(28, 37)])
    for _ in range(80):
        remaining = int(rng.integers(1, 6))
        budget = int(rng.integers(0, 5))
        n, f, y = case(remaining, budget)
        ids = rng.choice(region, size=9, replace=False)
        y[ids] = rng.choice([0, 3, 11, 27, 100003, 999999], size=9)
        y[f[0]] = 27
        y[n[-1]] = 400
        y[cell(2, 2)] = 401
        assert check(n, f, y, remaining, budget) == brute(
            n, f, y, remaining, budget)


def test_optimal_prefix_witness_and_terminal_identity():
    n, f, y = case(8, 2)
    y[::3] = np.arange(len(y[::3])) % 17
    witness = solve(n, f, y, 8, 2)
    optimum = len(set(y[np.concatenate([f, witness])]) - {-1})
    for j in range(9):
        prefix = np.concatenate([f, witness[:j]])
        left = 2 - sum(map(edge, witness[:j]))
        tail = solve(n, prefix, y, 8-j, left)
        assert len(set(y[np.concatenate([prefix, tail])]) - {-1}) == optimum


def test_invalid_inputs():
    n, f, y = case(8, 0)
    with pytest.raises(ValueError):
        solve(n, f, y.astype(float), 8, 0)
    with pytest.raises(ValueError):
        solve(n, f, y, True, 0)
    with pytest.raises(ValueError):
        solve(n, f, y, 8, -1)
    with pytest.raises(ValueError):
        solve(n, f[:-1], y, 8, 0)
    bad = n.copy()
    bad[-1] = bad[0]
    with pytest.raises(ValueError):
        solve(bad, f, y, 8, 0)
    y[7] = -2
    with pytest.raises(ValueError):
        solve(n, f, y, 8, 0)
