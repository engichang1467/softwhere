"""Synthetic count games only. The oracle enumerates all six insertion paths."""

from fractions import Fraction
from itertools import permutations

import numpy as np
import pytest

from density_game import allocate


def _oracle(a, b):
    values = []
    for mask in range(8):
        chosen = [a[g] if mask & (1 << g) else b[g] for g in range(3)]
        ious = []
        for c in range(a.shape[-1]):
            union = sum(int(x[1, c]) for x in chosen)
            if union:
                ious.append(Fraction(sum(int(x[0, c]) for x in chosen), union))
        values.append(100 * sum(ious) / len(ious))
    effects = [Fraction(0)] * 3
    for order in permutations(range(3)):
        mask = 0
        for g in order:
            after = mask | (1 << g)
            effects[g] += (values[after] - values[mask]) / 6
            mask = after
    return np.array(values, dtype=float), np.array(effects, dtype=float)


def _counts(confusion):
    intersection = np.diagonal(confusion, axis1=-2, axis2=-1)
    union = confusion.sum(-1) + confusion.sum(-2) - intersection
    return np.stack((intersection, union), axis=-2)


def _paired_tables(shape, classes):
    # Permute predictions within each ground-truth row, preserving pixel support.
    rng = np.random.default_rng(211)
    a = rng.integers(0, 9, size=(*shape, 3, classes, classes), dtype=np.int64)
    a[..., 0, 0, 0] += 1
    b = rng.permuted(a, axis=-1)
    return _counts(a), _counts(b)


def test_pooled_before_dividing_and_subset_specific_support():
    # Ten true class-0 pixels. B alone mislabels one pixel as class 1.
    # Group 2 is empty. Class 2 is absent under every subset.
    a = np.zeros((3, 2, 3), dtype=np.int64)
    a[0, :, 0] = 1
    a[1, :, 0] = 9
    b = a.copy()
    b[0, 0, 0] = 0
    b[0, 1, 1] = 1
    with np.errstate(all="raise"):
        out = allocate(a, b)
    assert set(out) == {"values", "effects", "gap"}
    assert out["gap"].shape == () and out["gap"] == 55
    np.testing.assert_array_equal(out["values"], [45., 100.] * 4)
    np.testing.assert_array_equal(out["effects"], [55., 0., 0.])
    # Equal per-group mIoU averaging would instead give 50 percent for B.
    assert out["values"][0] != 50


def test_three_groups_change_support_and_empty_intersections_are_valid():
    # Each group has one correct pixel under A, with a different predicted-only
    # class under B. One class is absent in every subset.
    a = np.zeros((3, 2, 5), dtype=np.float64)
    a[:, :, 0] = 1
    b = np.zeros_like(a)
    b[:, 1, 0] = 1
    b[np.arange(3), 1, np.arange(1, 4)] = 1
    out = allocate(a, b)
    assert out["values"][0] == 0 and out["values"][7] == 100
    np.testing.assert_allclose(out["effects"], [100/3]*3, rtol=0, atol=1e-13)
    for mask in range(8):
        k = mask.bit_count()
        assert out["values"][mask] == pytest.approx(100*k / (3*(4-k)))


@pytest.mark.parametrize("shape,c", [((), 2), ((1,), 3), ((2, 1, 4), 7), ((3, 2), 13)])
def test_six_exact_paths_and_all_subsets_noncontiguous(shape, c):
    a, b = _paired_tables(shape, c)
    a = a.astype(np.float64)[..., ::-1]
    b = b[..., ::-1]
    a.flags.writeable = b.flags.writeable = False
    out = allocate(a, b)
    assert out["values"].shape == shape + (8,)
    assert out["effects"].shape == shape + (3,)
    assert out["gap"].shape == shape
    assert all(v.dtype == np.float64 for v in out.values())
    for index in np.ndindex(shape):
        values, effects = _oracle(a[index], b[index])
        np.testing.assert_allclose(out["values"][index], values, rtol=0, atol=1e-12)
        np.testing.assert_allclose(out["effects"][index], effects, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(out["gap"], out["values"][..., 7] - out["values"][..., 0])
    np.testing.assert_allclose(out["effects"].sum(-1), out["gap"], rtol=0, atol=1e-12)


def test_swap_antisymmetry_and_group_bit_permutations():
    a, b = _paired_tables((5,), 9)
    out, swapped = allocate(a, b), allocate(b, a)
    np.testing.assert_array_equal(swapped["values"], out["values"][:, ::-1])
    np.testing.assert_array_equal(swapped["gap"], -out["gap"])
    np.testing.assert_array_equal(swapped["effects"], -out["effects"])
    for order in permutations(range(3)):
        permuted = allocate(a[:, order], b[:, order])
        bits = [sum(1 << order[g] for g in range(3) if m & (1 << g)) for m in range(8)]
        np.testing.assert_array_equal(permuted["values"], out["values"][:, bits])
        np.testing.assert_array_equal(permuted["effects"], out["effects"][:, order])


def test_full_bootstrap_chunk_with_empty_groups():
    rng = np.random.default_rng(55)
    truth = rng.integers(100, 2000, size=(128, 3, 150))
    truth[::3, 1] = 0
    truth[..., -1] = 0

    def counts():
        errors = np.minimum(rng.integers(0, 100, size=truth.shape), truth)
        # Send each class's errors to the next class.
        return np.stack((truth - errors, truth + np.roll(errors, 1, axis=-1)), axis=-2)

    a, b = counts(), counts().astype(np.float64)
    out = allocate(a, b)
    assert out["values"].shape == (128, 8)
    assert out["effects"].shape == (128, 3)
    assert out["gap"].shape == (128,)
    np.testing.assert_array_equal(out["effects"][::3, 1], 0)
    np.testing.assert_allclose(out["effects"].sum(-1), out["gap"], rtol=0, atol=1e-12)
    for i in (0, 61, 127):
        values, effects = _oracle(a[i], b[i])
        np.testing.assert_allclose(out["values"][i], values, rtol=0, atol=1e-12)
        np.testing.assert_allclose(out["effects"][i], effects, rtol=0, atol=1e-12)


@pytest.mark.parametrize("classes", [1, 7])
def test_identical_controls(classes):
    a, _ = _paired_tables((4,), classes)
    out = allocate(a, a.astype(np.float64))
    np.testing.assert_array_equal(out["effects"], 0)
    np.testing.assert_array_equal(out["gap"], 0)
    np.testing.assert_array_equal(out["values"], np.repeat(out["values"][:, :1], 8, axis=1))
    if classes == 1:
        np.testing.assert_array_equal(out["values"], 100)


@pytest.mark.parametrize("dtype,n", [(np.int64, 2**63-1), (np.float64, 2.**60)])
def test_high_counts_preserve_integer_mass_and_pooling(dtype, n):
    a = np.zeros((3, 2, 2), dtype=dtype)
    a[:, :, 0] = n
    b = np.zeros_like(a)
    b[:, 1, :] = n
    with np.errstate(all="raise"):
        out = allocate(a, b)
    values, effects = _oracle(a, b)
    np.testing.assert_allclose(out["values"], values, rtol=0, atol=1e-12)
    np.testing.assert_allclose(out["effects"], effects, rtol=0, atol=1e-12)
    if dtype == np.int64:
        b[1, 1, :] -= 1
        with pytest.raises(ValueError, match="pixel"):
            allocate(a, b)


def test_alignment_per_group_and_draw_even_if_overall_totals_match():
    a = np.full((2, 3, 2, 2), 2, dtype=np.int64)
    b = a.copy()
    b[0, 0, :, 0] += 1
    b[0, 1, :, 0] -= 1
    b[1] = 2*a[1] - b[0]
    assert np.array_equal(a.sum(axis=0), b.sum(axis=0))
    assert np.array_equal(a.sum(axis=1), b.sum(axis=1))
    with pytest.raises(ValueError, match="pixel"):
        allocate(a, b)
    a[0, 1, 1, 0] += 1
    with pytest.raises(ValueError, match="pixel"):
        allocate(a, a)


def test_all_void_and_one_void_draw_refused_before_division():
    a = np.ones((2, 3, 2, 5), dtype=np.int64)
    a[1] = 0
    with np.errstate(all="raise"):
        for x in (a, a[1]):
            with pytest.raises(ValueError, match="void"):
                allocate(x, x)


@pytest.mark.parametrize("value", [-1., 0.5, 2., np.inf, -np.inf, np.nan])
def test_invalid_intersections(value):
    x = np.ones((3, 2, 2), dtype=np.float64)
    y = x.copy()
    y[2, 0, 0] = value
    for args in ((x, y), (y, x)):
        with pytest.raises(ValueError):
            allocate(*args)


@pytest.mark.parametrize("shape", [(3, 2), (3, 2, 0), (2, 3, 2), (3, 1, 4), (1, 3, 2, 4), (3, 2, 7)])
def test_invalid_or_unpaired_shapes(shape):
    with pytest.raises(ValueError):
        allocate(np.ones(shape), np.ones((3, 2, 4)))


def test_invalid_types():
    x = np.ones((3, 2, 4))
    for y in (x.tolist(), x.astype(np.float32), x.astype(np.int32), x.astype(bool),
              x.astype(object), np.ma.array(x, mask=False)):
        with pytest.raises(ValueError):
            allocate(x, y)


def test_zero_endpoint_gap_can_hide_compensating_effects():
    # Two groups each contain one true class-0 pixel. A gets only the
    # first right, B only the second. The pooled endpoint scores tie.
    a = np.zeros((3, 2, 2), dtype=np.int64)
    a[0, :, 0] = 1
    a[1, 1, :] = 1
    b = a[[1, 0, 2]]
    out = allocate(a, b)
    np.testing.assert_array_equal(out["values"], [25., 100., 0., 25.] * 2)
    np.testing.assert_array_equal(out["effects"], [50., -50., 0.])
    assert out["gap"] == 0
