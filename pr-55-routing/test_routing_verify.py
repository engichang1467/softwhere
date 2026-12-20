"""Synthetic routing tests. The small oracle enumerates whole-arm assignments."""

from copy import deepcopy
from fractions import Fraction
from itertools import product
from math import ceil, floor

import numpy as np
import pytest

from routing_verify import verify


SCALE = 10**12


def exhaustive(I, U):
    """Form loss tables from explicit one-unit reroutes of each class optimum.

    Replacing the selected arm at one unit loses (optimal ratio - achieved
    ratio) * achieved union in numerator units. This avoids taking a maximum
    over the verifier's linear residuals in the test oracle.
    """
    n, arms, classes = I.shape
    source_i, source_u = I.tolist(), U.tolist()
    routes = {}
    for route in product(range(arms), repeat=n):
        totals = [[sum(data[j][k][c] for j, k in enumerate(route))
                   for c in range(classes)] for data in (source_i, source_u)]
        i, u = totals
        ratios = [Fraction(x, y) for x, y in zip(i, u, strict=True)]
        routes[route] = (i, u, ratios)
    by_class = np.empty((n, classes), np.int64)
    high = [[0]*arms for _ in range(n)]
    low = [[0]*arms for _ in range(n)]
    A, B, opt = [], [], []
    for c in range(classes):
        winner = max(routes, key=lambda z: routes[z][2][c])
        i, u, ratio = routes[winner]
        by_class[:, c] = winner
        A.append(i[c])
        B.append(u[c])
        opt.append(ratio[c])
        denominators = [r[1][c] for r in routes.values()]
        for j in range(n):
            for k in range(arms):
                variant = winner[:j] + (k,) + winner[j+1:]
                _, new_u, new_ratio = routes[variant]
                loss = (ratio[c] - new_ratio[c]) * new_u[c]
                high[j][k] += floor(SCALE * loss / max(denominators))
                low[j][k] += floor(SCALE * loss / min(denominators))
    weight = Fraction(100, classes)
    independent = sum(opt) * weight
    upper = independent - weight * Fraction(sum(map(min, high)), SCALE)
    achieved = {r: sum(vals[2])*weight for r, vals in routes.items()}
    cert = dict(A=np.array(A, np.int64), B=np.array(B, np.int64), classes=by_class,
                cost=np.array(high, np.int64), lower_cost=np.array(low, np.int64),
                independent=independent, upper=upper)
    return cert, achieved


def test_exhaust_every_supported_two_by_two_by_two_panel():
    count = strict = attained = sharpened = 0
    for cells in product(((0, 0), (0, 1), (1, 2)), repeat=8):
        I, U = np.array(cells, dtype=np.int16).T.reshape(2, 2, 2, 2)
        if not U.min(1).sum(0).all():
            continue
        cert, achieved = exhaustive(I, U)
        assert verify(I, U, cert) is None
        optimum = max(achieved.values())
        assert optimum <= cert["upper"] <= cert["independent"] <= 100
        for key in ("cost", "lower_cost"):
            witness = tuple(cert[key].argmin(axis=1))
            assert achieved[witness] <= optimum
        count += 1
        strict += optimum < cert["upper"]
        attained += optimum == cert["upper"]
        sharpened += cert["upper"] < cert["independent"]
    assert count == 3136 and strict and attained and sharpened


def test_conflicting_class_optima_and_unrounded_upper():
    I = np.array([[[1, 0], [0, 1]]], np.uint64)
    U = np.full_like(I, 3)
    cert, achieved = exhaustive(I, U)
    assert cert["independent"] == Fraction(100, 3)
    assert max(achieved.values()) == Fraction(50, 3)
    assert cert["upper"] - max(achieved.values()) == Fraction(1, 60_000_000_000)
    assert cert["cost"].tolist() == [[SCALE//3, SCALE//3]]
    assert verify(I, U, cert) is None
    rounded = Fraction(ceil(cert["upper"] * 10**8), 10**8)
    assert rounded > cert["upper"]
    with pytest.raises(ValueError, match="upper"):
        verify(I, U, dict(cert, upper=rounded))


def test_floor_each_class_before_sum_including_nonminimum_actions():
    I = np.array([[[2, 2], [0, 0]]])
    U = np.full_like(I, 3)
    cert, _ = exhaustive(I, U)
    verify(I, U, cert)
    assert cert["cost"][0, 1] == 2 * (2*SCALE//3)
    assert 4*SCALE//3 == cert["cost"][0, 1] + 1
    for key in ("cost", "lower_cost"):
        bad = deepcopy(cert)
        bad[key][0, 1] = 4*SCALE//3
        with pytest.raises(ValueError, match=key):
            verify(I, U, bad)


@pytest.mark.parametrize("arms", [2, 3, 4, 5])
def test_nonuniform_bounds_and_immutable_strided_arrays(arms):
    U = (1 + np.arange(3*5*4).reshape(3, 5, 4) % 7)[:, :arms, ::-1]
    I = np.arange(U.size).reshape(U.shape) % (U + 1)
    cert, achieved = exhaustive(I, U)
    assert (cert["cost"] < cert["lower_cost"]).any()
    arrays = [I, U, *[v for v in cert.values() if type(v) is np.ndarray]]
    before = [x.copy() for x in arrays]
    for x in arrays:
        x.flags.writeable = False
    verify(I, U, cert)
    for x, original in zip(arrays, before, strict=True):
        np.testing.assert_array_equal(x, original)
    assert max(achieved.values()) <= cert["upper"]


def test_feasible_tied_witness_and_infeasible_rescaling():
    I = np.array([[[1], [2], [3]]])
    U = 2 * I
    cert, _ = exhaustive(I, U)
    assert cert["independent"] == cert["upper"] == 50
    assert not cert["cost"].any() and not cert["lower_cost"].any()
    # A tied class choice is valid only with its own exact totals.
    cert["A"][0], cert["B"][0] = 3, 6
    with pytest.raises(ValueError, match="totals"):
        verify(I, U, cert)
    cert["classes"][0, 0] = 2
    verify(I, U, cert)


def test_nonoptimal_but_measured_witness_is_rejected():
    I = np.array([[[1], [0]]])
    U = np.array([[[2], [1]]])
    cert, _ = exhaustive(I, U)
    cert["classes"][0, 0] = 1
    cert["A"][0], cert["B"][0] = 0, 1
    with pytest.raises(ValueError, match="optimality"):
        verify(I, U, cert)


@pytest.mark.parametrize("unit_ratio", [0, 1])
def test_all_classes_at_extremes(unit_ratio):
    U = np.ones((2, 2, 150), np.uint32)
    I = U * unit_ratio
    cert, _ = exhaustive(I, U)
    verify(I, U, cert)
    assert cert["independent"] == cert["upper"] == 100*unit_ratio


def test_large_unsigned_counts_exact_sum_cap_and_scaled_products():
    I = np.array([[[1_199_999_999], [0]]], np.uint64)
    U = np.array([[[1_200_000_000], [1_199_999_999]]], np.uint64)
    cert, _ = exhaustive(I, U)
    with np.errstate(over="raise", invalid="raise"):
        verify(I, U, cert)
    assert cert["upper"] == Fraction(100*1_199_999_999, 1_200_000_000)
    assert cert["cost"][0, 1] > 999_999_000_000


def test_valid_counts_but_unrepresentable_lower_cost_must_fail():
    I = np.array([[[1], [0]]])
    U = np.array([[[1], [1_200_000_000]]])
    cert = dict(A=np.array([1]), B=np.array([1]), classes=np.array([[0]]),
                cost=np.array([[0, SCALE]]), lower_cost=np.array([[0, 0]]),
                independent=Fraction(100), upper=Fraction(100))
    assert 1_200_000_000*SCALE > np.iinfo(np.int64).max
    with pytest.raises(ValueError, match="cannot fit.*lower_cost"):
        verify(I, U, cert)


@pytest.mark.parametrize("field", ["A", "B", "classes", "cost", "lower_cost", "independent", "upper"])
def test_missing_wrong_type_wrong_shape_and_corrupted_fields(field):
    I = np.array([[[1, 0], [0, 1]], [[0, 1], [1, 0]]], np.int64)
    U = np.full_like(I, 2)
    cert, _ = exhaustive(I, U)
    value = cert.pop(field)
    with pytest.raises(ValueError):
        verify(I, U, cert)
    if isinstance(value, np.ndarray):
        changed = value.copy()
        changed.flat[0] += 1
        invalid = [value.astype(float), value.astype(np.int32), value.astype(np.uint64),
                   value.astype(bool), np.ma.array(value), value.tolist(), value[None], changed]
    else:
        invalid = [float(value), str(value), int(value), value + Fraction(1, 10**30)]
    for bad in invalid:
        with pytest.raises(ValueError):
            verify(I, U, dict(cert, **{field: bad}))


@pytest.mark.parametrize("bad", [-1, 2, 2**63 - 1])
def test_arm_domain_even_when_identical(bad):
    I = U = np.ones((1, 2, 1), dtype=np.int64)
    cert, _ = exhaustive(I, U)
    cert["classes"][0, 0] = bad
    with pytest.raises(ValueError, match="invalid arm"):
        verify(I, U, cert)


def test_inconsistent_and_malformed_counts_and_metadata():
    I = np.zeros((1, 2, 2), np.int64)
    U = np.ones_like(I)
    cert, _ = exhaustive(I, U)
    for i, u in ((I[:, :1], U), (I.reshape(-1), U.reshape(-1)), (I.astype(bool), U),
                 (I, U.astype(float)), (np.ma.array(I), U), (I, U.tolist()), (None, U),
                 (I - 1, U), (I + 2, U), (I, -U), (I, U - 1),
                 (I, np.array([[[1, 0], [0, 1]]])), (I, U * 600_000_001),
                 (I, np.full_like(U, 2**64 - 1, dtype=np.uint64)),
                 (np.full_like(I, 2**64 - 1, dtype=np.uint64), U)):
        with pytest.raises(ValueError):
            verify(i, u, cert)
    for bad in (None, [], dict(cert, PRIVATE_FIELD="DO_NOT_EMIT")):
        with pytest.raises(ValueError) as err:
            verify(I, U, bad)
        assert "PRIVATE_FIELD" not in str(err.value) and "DO_NOT_EMIT" not in str(err.value)


@pytest.mark.parametrize("shape", [(0, 2, 1), (1, 2, 0), (1, 0, 1), (1, 1, 2),
                                   (1, 6, 1), (2501, 2, 1), (1, 2, 151)])
def test_invalid_dimensions(shape):
    counts = np.ones(shape, dtype=np.int64)
    with pytest.raises(ValueError, match="dimensions"):
        verify(counts, counts, {})
