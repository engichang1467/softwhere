"""Synthetic locations only. Independent set and integer distance oracles."""

from itertools import permutations

import numpy as np
import pytest

from blind_rules import scores


def _panel(n):
    # Each stride is coprime to 37**2, including the diagonal stride 38.
    t = np.arange(72, dtype=np.int64)
    loc = np.arange(n, dtype=np.int64)[:, None, None]
    stride = np.array([1, 17, 38, 71, 122], dtype=np.int64)[None, :, None]
    sites = (stride*t + 41*loc + 3*stride) % 1369
    return sites, sites[np.arange(n), np.arange(n) % 5].copy()


def _oracle(row, reference):
    arms = [set(layout.tolist()) for layout in row]
    frozen = set(reference.tolist())
    retain = [len(s & frozen) for s in arms]
    medoid = [sum(len(a & b) for j, b in enumerate(arms) if j != i) for i, a in enumerate(arms)]
    spread = []
    for arm in arms:
        selected = [divmod(p, 37) for p in arm]
        total = sum(min((y-r)**2 + (x-c)**2 for r, c in selected)
                    for y in range(37) for x in range(37))
        spread.append(-total)
    return dict(retain=retain, medoid=medoid, spread=spread)


def _check_result(result, n):
    assert tuple(result) == ("retain", "medoid", "spread")
    for field in result.values():
        assert field.shape == (n, 5) and field.dtype == np.int64
    assert ((0 <= result["retain"]) & (result["retain"] <= 72)).all()
    assert ((0 <= result["medoid"]) & (result["medoid"] <= 288)).all()
    assert (result["spread"] < 0).all()


def test_full_size_and_boundary_rows_against_scalar_oracle():
    sites, ref = _panel(2019)
    sites, ref = sites[:, :, ::-1], ref[:, ::-1]
    sites.flags.writeable = ref.flags.writeable = False
    result = scores(sites, ref)
    _check_result(result, len(sites))
    np.testing.assert_array_equal(result["retain"].argmax(axis=1), np.arange(len(sites)) % 5)
    for i in (0, 7, 8, 2018):
        expected = _oracle(sites[i], ref[i])
        for key, values in expected.items():
            np.testing.assert_array_equal(result[key][i], values)


def test_same_locations_different_orders_other_arms_count_separately():
    a = np.arange(72, dtype=np.int64)
    b, c = a + 36, a + 72
    sites = np.stack((a, a[::-1], b, c, c[::-1]))[None]
    result = scores(sites, b[None])
    np.testing.assert_array_equal(result["retain"], [[36, 36, 72, 36, 36]])
    np.testing.assert_array_equal(result["medoid"], [[108, 108, 144, 108, 108]])
    assert result["spread"][0, 0] == result["spread"][0, 1]
    assert result["spread"][0, 3] == result["spread"][0, 4]
    other = scores(sites, (a+200)[None])
    np.testing.assert_array_equal(other["retain"], 0)
    for key in ("medoid", "spread"):
        np.testing.assert_array_equal(other[key], result[key])


def test_corner_rectangles_exact_large_distance_and_all_ties():
    # For an 8x9 top-left rectangle the two squared offsets separate.
    ids = np.arange(1369, dtype=np.int64).reshape(37, 37)
    blocks = [grid[:8, :9].ravel() for grid in
              (ids, ids[::-1], ids[:, ::-1], ids[::-1, ::-1], ids.T)]
    expected = -37*(sum(i*i for i in range(30)) + sum(i*i for i in range(29)))
    assert expected < -32768
    result = scores(np.stack(blocks)[None], blocks[0][None])
    np.testing.assert_array_equal(result["spread"], expected)
    same = np.broadcast_to(blocks[0], (1, 5, 72))
    tied = scores(same, blocks[0][None])
    np.testing.assert_array_equal(tied["retain"], 72)
    np.testing.assert_array_equal(tied["medoid"], 288)
    np.testing.assert_array_equal(tied["spread"], expected)
    assert all(field.argmax(axis=1).item() == 0 for field in tied.values())


def test_all_120_priorities_preserve_scores_and_tie_order():
    layouts, refs = _panel(1)
    layouts[0, 1] = layouts[0, 0, ::-1]
    layouts[0, 4] = layouts[0, 3]
    expected = _oracle(layouts[0], refs[0])
    orders = np.array(list(permutations(range(5))))
    result = scores(layouts[0, orders], np.repeat(refs, 120, axis=0))
    for name, values in expected.items():
        np.testing.assert_array_equal(result[name], np.array(values)[orders])
        taken = orders[np.arange(len(orders)), result[name].argmax(axis=1)]
        first = [next(j for j in order if values[j] == max(values)) for order in orders]
        np.testing.assert_array_equal(taken, first)


def test_image_permutation_slot_order_and_square_symmetries():
    sites, ref = _panel(17)
    baseline = scores(sites, ref)
    reverse = scores(sites[::-1, :, ::-1], np.roll(ref[::-1], 21, axis=1))
    for name in baseline:
        np.testing.assert_array_equal(baseline[name], reverse[name][::-1])
    board = np.arange(1369, dtype=np.int64).reshape(37, 37)
    for turn in range(4):
        for flip in (False, True):
            lookup = np.rot90(board.T if flip else board, turn).ravel()
            transformed = scores(lookup[sites], lookup[ref])
            for name in baseline:
                np.testing.assert_array_equal(transformed[name], baseline[name])


def test_disjoint_arms_no_self_overlap():
    sites = np.arange(5*72, dtype=np.int64).reshape(1, 5, 72)
    result = scores(sites, sites[:, 3])
    np.testing.assert_array_equal(result["medoid"], 0)
    np.testing.assert_array_equal(result["retain"], [[0, 0, 0, 72, 0]])


def test_empty_aligned_batch():
    _check_result(scores(*_panel(0)), 0)


@pytest.mark.parametrize("source", [0, 1])
@pytest.mark.parametrize("value", [-1, 1369, 2**32, np.iinfo(np.int64).max, np.iinfo(np.int64).min])
def test_reject_out_of_range_before_indexing_or_narrowing(source, value):
    args = _panel(10)
    args[source].flat[-1] = value
    with pytest.raises(ValueError, match="grid"):
        scores(*args)


@pytest.mark.parametrize("source", [0, 1])
def test_duplicate_in_last_partial_chunk(source):
    args = _panel(9)
    args[source].flat[-1] = args[source].flat[-2]
    with pytest.raises(ValueError, match="Repeated"):
        scores(*args)


@pytest.mark.parametrize("source", [0, 1])
def test_invalid_dtypes_shapes_and_masks(source):
    sites, ref = _panel(2)
    x = (sites, ref)[source]
    for bad in (x.tolist(), None, np.ma.array(x, mask=False), x.astype(float), x.astype(np.int32),
                x.astype(np.uint64), x.astype(bool), x.astype(object), x[:1],
                x[..., :71], x[..., None], x[0], x.swapaxes(-1, -2)):
        inputs = [sites, ref]
        inputs[source] = bad
        with pytest.raises(ValueError):
            scores(*inputs)
    with pytest.raises(ValueError):
        scores(sites[:, :4], ref)
