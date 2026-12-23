"""Synthetic labels only. Exhaustive small cases and adversarial certificates."""

from itertools import product

import numpy as np
import pytest

from lookwhere import dense_tile_capacity as tc
from lookwhere.dense_budget import grid


_CENTERS = np.array([37*y + x for y in (2, 6, 11, 16, 20, 25, 30, 34)
                     for x in (2, 6, 10, 14, 18, 22, 26, 30, 34)])
_OPTIONS = _CENTERS[:, None] + [-38, -37, -36, -1, 0, 1, 36, 37, 38]


def _empty(n=1):
    return np.full((n, 1369), -1, dtype=np.int16)


def test_geometry_and_empty_images():
    centers, options = tc._geometry()
    np.testing.assert_array_equal(centers, grid(72))
    np.testing.assert_array_equal(centers, _CENTERS)
    np.testing.assert_array_equal(options, _OPTIONS)
    assert np.unique(options).size == 648
    y, x = divmod(options, 37)
    assert min(y.min(), x.min()) == 1 and max(y.max(), x.max()) == 35
    # All 9 x 9 cross-tile pairs, including opposing diagonal moves.
    a, b = np.triu_indices(72, 1)
    assert np.maximum(abs(y[a, :, None] - y[b, None]), abs(x[a, :, None] - x[b, None])).min() == 2
    labels = _empty(2)
    result = tc.capacity(labels)
    assert tc.verify_certificate(labels, result) is None
    assert set(result) == {"targets", "reachable", "maximum", "center_hits", "sites"}
    for key, values in result.items():
        assert values.dtype == np.int64
        if key == "sites":
            np.testing.assert_array_equal(values, np.tile(_CENTERS, (2, 1)))
        else:
            assert values.shape == (2,) and not values.any()


def test_full_geometry_and_competition_above_budget():
    labels = _empty(2)
    labels[0, _OPTIONS] = np.arange(72)[:, None]
    labels[1, _OPTIONS] = np.arange(216).repeat(3).reshape(72, 9)
    labels.flags.writeable = False
    result = tc.capacity(labels)
    assert result["targets"].tolist() == result["reachable"].tolist() == [72, 216]
    assert result["maximum"].tolist() == result["center_hits"].tolist() == [72, 72]
    np.testing.assert_array_equal(result["sites"], np.tile(_OPTIONS[:, 0], (2, 1)))
    reversed_result = tc.capacity(labels[::-1])
    for key in result:
        np.testing.assert_array_equal(result[key][::-1], reversed_result[key])


def _competition():
    labels = _empty()
    pixels = labels.reshape(37, 37)
    pixels[1, 1:4] = 0  # Two targets compete for cell zero.
    pixels[2, 1:4] = 1
    pixels[2, 5:11] = 2  # Cells one and two can only hit the same target.
    pixels[0, :3] = 3  # Outside every tile.
    return labels


def test_hall_shortfall_unreachable_and_duplicate_center_filler():
    labels = _competition()
    result = tc.capacity(labels)
    assert [result[k].item() for k in ("targets", "reachable", "maximum", "center_hits")] == [4, 3, 2, 2]
    picks = result["sites"][0]
    assert picks[:3].tolist() == [38, 79, 84]
    np.testing.assert_array_equal(picks[2:], _CENTERS[2:])
    assert labels[0, picks[1]] == labels[0, picks[2]] == 2
    # Turning the filler into a second moved representative for label two
    # preserves all counts but breaks the one-component-per-match rule.
    picks[2] -= 1
    with pytest.raises(ValueError, match="distinct"):
        tc.verify_certificate(labels, result)


def test_exhaustive_three_tiles_all_private_and_shared_target_subsets():
    # Independent optimum over 9**3 layouts for each of 32 graphs.
    labels = _empty(32)
    segments = [(3, 1), (3, 5), (3, 9), (1, 3), (1, 7)]
    choices = list(product(*_OPTIONS[:3]))
    expected = []
    for mask, row in enumerate(labels):
        count = 0
        for bit, (y, x) in enumerate(segments):
            if mask & (1 << bit):
                row[37*y+x:37*y+x+3] = count
                count += 1
        expected.append(max(len(set(row[list(ids)]) - {-1}) for ids in choices))
    result = tc.capacity(labels)
    np.testing.assert_array_equal(result["maximum"], expected)
    # Private target in cell zero, shared target in zero/one. Taking the
    # smaller site for cell zero greedily loses one target without reassignment.
    assert result["maximum"][9] == 2
    assert result["sites"][9, :2].tolist() == [112, 42]


def _chain():
    labels = _empty(2)
    row = labels[1].reshape(37, 37)
    for j in range(8):
        row[1, 3 + 4*j:6 + 4*j] = j
    row[2, 1:4] = 8
    return labels


def test_reject_plausible_nonmaximum_witness_independently(monkeypatch):
    labels = _chain()
    result = tc.capacity(labels)
    assert result["maximum"].tolist() == [0, 9]
    # Eight genuine low-ID hits. The last cell is unmatched and can gain
    # one hit only by rerouting all eight earlier assignments.
    result["sites"][1] = _CENTERS
    result["sites"][1, :8] = 40 + 4*np.arange(8)
    result["maximum"][1] = 8
    monkeypatch.setattr(tc, "_match", lambda *_: pytest.fail("Verifier called optimizer"))
    with pytest.raises(ValueError, match="vertex cover"):
        tc.verify_certificate(labels, result)


def test_capacity_checks_even_the_last_row(monkeypatch):
    labels = _empty(2)
    labels[1, _OPTIONS[0, :3]] = 0  # Only an off-center choice can reach this component.
    monkeypatch.setattr(tc, "_match", lambda row, centers, _: (centers.copy(), 0))
    with pytest.raises(ValueError, match="vertex cover"):
        tc.capacity(labels)


@pytest.mark.parametrize("bad", ["outside", "swap", "d2", "background", "nonminimal", "center"])
def test_invalid_witness_with_unchanged_counts(bad):
    labels = _empty()
    labels[0, _OPTIONS[0, 3:6]] = 0
    result = tc.capacity(labels)
    row = result["sites"][0]
    if bad == "outside":
        row[1] = 1369
    elif bad == "swap":
        row[:2] = row[1::-1]
    elif bad == "d2":
        row[1] = row[0] + 1
    elif bad == "background":
        row[1] -= 1
    elif bad == "nonminimal":
        row[0] += 2
    else:
        row[0] = _CENTERS[0]
    with pytest.raises(ValueError):
        tc.verify_certificate(labels, result)


@pytest.mark.parametrize("bad", ["targets", "maximum", "center_hits", "reachable",
                                 "extra", "missing", "width", "dtype"])
def test_bad_receipt(bad):
    labels = _competition()
    result = tc.capacity(labels)
    if bad == "extra":
        result["unrelated"] = result["maximum"]
    elif bad == "missing":
        del result["sites"]
    elif bad == "width":
        result["sites"] = result["sites"][:, :-1]
    elif bad == "dtype":
        result["maximum"] = result["maximum"].astype(np.uint64)
    else:
        result[bad][0] += 1
    with pytest.raises(ValueError):
        tc.verify_certificate(labels, result)


def test_component_size_and_identity_contract():
    labels = _empty()
    labels[0, :25] = 0
    assert tc.capacity(labels)["targets"].item() == 1
    for value, size in [(-2, 3), (0, 2), (0, 26), (1, 3), (456, 3)]:
        bad = _empty()
        bad[0, :size] = value
        with pytest.raises(ValueError):
            tc.capacity(bad)
    for bad in (labels.tolist(), labels[0], labels[:, :-1], _empty(0), labels.astype(np.int32)):
        with pytest.raises(ValueError):
            tc.capacity(bad)
