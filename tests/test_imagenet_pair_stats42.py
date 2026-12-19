"""Regression checks for paired H5 final-minus-dense validation."""

import json

import numpy as np
import pytest

from tools.imagenet_pair_stats42 import contingency, paired, paired_counts


@pytest.fixture
def inputs():
    dense = np.zeros((50_000, 2), dtype=bool)
    return dense, dense.copy(), np.arange(50_000) >= 49_201


def test_no_disagreements_and_public_schema(inputs):
    dense, _, overlap = inputs
    dense[:, 1] = True
    result = paired(dense, dense, overlap)
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert set(result) == {"official", "disjoint"}
    for split, n in (("official", 50_000), ("disjoint", 49_201)):
        assert set(result[split]) == {"top1", "top5"}
        for name, both in (("top1", 0), ("top5", n)):
            assert result[split][name] == dict(
                n=n, both=both, gained=0, lost=0, neither=n - both, delta_pp=0,
                low_pp=0, high_pp=0, adj_low_pp=0, adj_high_pp=0, mcnemar_p=1,
            )


def test_exact_mcnemar_and_exclusion(inputs):
    dense, native, overlap = inputs
    native[:11] = True
    dense[7:11] = True
    native[7, 0] = False
    result = paired(dense, native, overlap)
    top1, top5 = result["official"].values()
    assert (top1["both"], top1["gained"], top1["lost"], top1["neither"]) == (3, 7, 1, 49_989)
    assert top1["delta_pp"] == 0.012
    assert top1["mcnemar_p"] == 2 * (1 + 8) / 2**8
    assert top5["mcnemar_p"] == 2 / 2**7

    dense[overlap] = True
    changed = paired(dense, native, overlap)
    assert changed["official"]["top1"]["lost"] == 800
    assert changed["disjoint"] == result["disjoint"]
    assert changed["disjoint"]["top1"]["delta_pp"] == 600 / 49_201


def test_joint_draws_and_adjusted_percentiles():
    # Identical paired gains occur on both sides of the overlap boundary.
    counts = np.array([7000, 13000, 799, 12000, 17201])
    cases = np.array([[0, 0, 0, 0, 0], [0, 0, 1, 1, 0], [0, 0, 1, 1, 1],
                      [0, 1, 0, 0, 0], [1, 1, 0, 1, 0]], dtype=bool)
    rows = np.repeat(cases, counts, axis=0)
    result = paired(rows[:, :2], rows[:, 2:4], rows[:, 4])
    assert paired_counts(contingency(rows[:, :2], rows[:, 2:4], rows[:, 4])) == result
    assert result == paired(rows[::-1, :2], rows[::-1, 2:4], rows[::-1, 4])

    for split, n in (("official", 50_000), ("disjoint", 49_201)):
        sizes = counts if split == "official" else counts[[0, 1, 3, 4]]
        draws = np.random.default_rng(42).multinomial(n, sizes / n, size=20_000)
        gains = draws[:, 1:-2].sum(axis=1)
        for metric, losses in (("top1", draws[:, -1]), ("top5", draws[:, -2])):
            expected = np.percentile(100 * (gains - losses) / n, [2.5, 97.5, 0.625, 99.375])
            row = result[split][metric]
            actual = [row[k] for k in ("low_pp", "high_pp", "adj_low_pp", "adj_high_pp")]
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("index", [0, 1, 2])
def test_reject_invalid_arrays(inputs, index):
    args = list(inputs)
    arr = args[index]
    for bad in (None, arr[:-1], arr[..., None], arr.astype(np.uint8), np.ma.array(arr)):
        args[index] = bad
        with pytest.raises(ValueError, match="boolean array"):
            paired(*args)


@pytest.mark.parametrize("index", [0, 1])
def test_reject_inconsistent_correctness_even_on_overlap(inputs, index):
    inputs[index][-1, 0] = True
    with pytest.raises(ValueError, match="top-1"):
        paired(*inputs)


@pytest.mark.parametrize("count", [798, 800])
def test_reject_wrong_overlap_count(inputs, count):
    with pytest.raises(ValueError, match="799"):
        paired(*inputs[:2], np.arange(50_000) < count)


def test_public_table_order_and_json_round_trip():
    expected = [[[1, 2, 3], [4, 5, 6], [7, 8, 49_165]],
                [[9, 10, 11], [12, 13, 14], [15, 16, 699]]]
    cells = np.repeat(list(np.ndindex(2, 3, 3)), np.ravel(expected), axis=0)
    hits = np.array([[False, False], [False, True], [True, True]])
    inputs = hits[cells[:, 1]], hits[cells[:, 2]], cells[:, 0].astype(bool)
    counts = contingency(*inputs)
    assert counts == expected
    assert all(type(n) is int for block in counts for row in block for n in row)
    replay = paired_counts(json.loads(json.dumps(counts, allow_nan=False)))
    assert replay == paired(*inputs)
    assert replay["official"]["top1"]["gained"] == 3 + 6 + 11 + 14
    assert replay["disjoint"]["top5"]["lost"] == 4 + 7


@pytest.mark.parametrize("bad", [None, [], [[0] * 9] * 2, [[[1], [2]], [[3]]]])
def test_reject_bad_table_shape(bad):
    with pytest.raises(ValueError):
        paired_counts(bad)


@pytest.mark.parametrize("bad", [-1, 0.0, False, "0", None, 2**64])
def test_reject_invalid_cell_even_if_totals_would_pass(inputs, bad):
    counts = contingency(*inputs)
    counts[0][0][1] = bad
    if bad == -1:
        counts[0][0][0] += 1
    with pytest.raises(ValueError, match="integer counts"):
        paired_counts(counts)


def test_reject_wrong_population_sizes_with_correct_total(inputs):
    counts = contingency(*inputs)
    counts[0][0][0] -= 1
    counts[1][0][0] += 1
    with pytest.raises(ValueError, match="799"):
        paired_counts(counts)
