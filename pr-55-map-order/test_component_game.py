"""Synthetic, CPU-only component games with an independent per-pick oracle."""

import numpy as np
import pytest

from component_game import evaluate


# All candidate sites lie on an even lattice so every sample respects D2.
_LATTICE = np.array([37*y + x for y in range(0, 37, 2) for x in range(0, 37, 2)], dtype=np.int64)
_FREE = _LATTICE[_LATTICE >= 12*37]
_FIELDS = ("hits", "gained", "lost", "duplicates", "off")


def _panel():
    labels = np.full(1369, -1, dtype=np.int16)
    for j, size in enumerate((5, 3, 3, 3, 3, 25)):
        labels[74*j:74*j + size] = j
    sites = np.broadcast_to(_FREE[:72], (24, 16, 72)).copy()
    return labels, sites


def _native(sites):
    return (sites[0, 0].astype(np.int64), sites[0, 15].astype(np.int64))


def _values(result, i, j):
    return tuple(int(result[k][i, j]) for k in _FIELDS)


def test_delayed_repeats_balanced_swaps_and_order_specific_baseline():
    labels, sites = _panel()
    e, r = sites[0, 0], sites[0, 15]
    e[[0, 18, 36, 54, 71]] = [0, 2, 4, 74, 148]  # 0 three times, then 1 and 2.
    r[[0, 1, 53, 71]] = [224, 76, 2, 222]         # 3 twice, 1 and 0. Lose 2.
    sites[0, 1] = e[::-1]
    sites[0, 2, :3] = [222, 296, 370]             # Disjoint components, same hits.
    sites[0, 3, :6] = [0, 74, 148, 222, 296, 370]
    # The same two layouts in another order reverse the comparison.
    sites[1, 0] = r
    sites[1, 1] = e
    sites[1, 15] = r
    out = evaluate(labels, sites, *_native(sites))
    assert _values(out, 0, 0) == (3, 0, 0, 2, 67)
    assert _values(out, 0, 1) == (3, 0, 0, 2, 67)
    assert _values(out, 0, 2) == (3, 3, 3, 0, 69)
    assert _values(out, 0, 3) == (6, 3, 0, 0, 66)
    assert _values(out, 0, 4) == (0, 0, 3, 0, 72)
    assert _values(out, 0, 15) == (3, 1, 1, 1, 68)
    assert _values(out, 1, 1) == (3, 1, 1, 2, 67)
    assert _values(out, 1, 15) == (3, 0, 0, 1, 68)
    assert np.all(out["gained"][:, 0] == 0) and np.all(out["lost"][:, 0] == 0)


def test_disjoint_sites_same_coverage_and_background_never_repeats():
    labels, sites = _panel()
    sites[0, 0, 0] = 370
    sites[0, 15] = _FREE[72:144]
    sites[0, 15, -12:] = np.arange(372, 395, 2)
    assert set(sites[0, 0]).isdisjoint(sites[0, 15])
    sites[23, 15, 71] = 394
    out = evaluate(labels, sites, *_native(sites))
    assert _values(out, 0, 0) == (1, 0, 0, 0, 71)
    assert _values(out, 0, 15) == (1, 0, 0, 11, 60)
    assert _values(out, 23, 0) == (0, 0, 0, 0, 72)
    assert _values(out, 23, 15) == (1, 1, 0, 0, 71)


def _walk(labels, picks):
    seen = set()
    duplicates = off = 0
    for site in picks:
        c = int(labels[site])
        if c < 0:
            off += 1
        elif c in seen:
            duplicates += 1
        else:
            seen.add(c)
    return seen, duplicates, off


@pytest.mark.parametrize("dtype", [np.int16, np.int32, np.int64])
@pytest.mark.parametrize("dense", [False, True])
def test_all_layouts_match_independent_walk_with_immutable_inputs(dtype, dense):
    labels, _ = _panel()
    if dense:
        # Maximum possible 456 connected components. No background at all.
        rows = np.arange(1369, dtype=np.int16).reshape(37, 37)
        rows[1::2] = rows[1::2, ::-1].copy()
        labels = np.minimum(rows.ravel() // 3, 455).astype(np.int16)
    rng = np.random.default_rng(155)
    sites = np.empty((16, 24, 72), dtype=dtype).swapaxes(0, 1)
    for order in sites:
        for layout in order:
            layout[:] = rng.choice(_LATTICE, 72, replace=False)
    archived = _native(sites)
    for a in (labels, sites, *archived):
        a.flags.writeable = False
    out = evaluate(labels, sites, *archived)
    assert set(out) == set(_FIELDS)
    for a in out.values():
        assert a.shape == (24, 16) and a.dtype == np.int64
        assert np.all((0 <= a) & (a <= 72))
    for i, order in enumerate(sites):
        ref = _walk(labels, order[0])[0]
        for j, layout in enumerate(order):
            got, repeat, off = _walk(labels, layout)
            assert _values(out, i, j) == (len(got), len(got - ref), len(ref - got), repeat, off)
    assert np.all(out["hits"] + out["duplicates"] + out["off"] == 72)
    assert np.array_equal(out["hits"] - out["hits"][:, :1], out["gained"] - out["lost"])


@pytest.mark.parametrize("col", [0, 15])
def test_exact_order_at_both_native_endpoints_even_if_coverage_matches(col):
    labels, sites = _panel()
    sites[0, 0, 0] = 0
    sites[0, 15, 0] = 2
    e, r = _native(sites)
    sites[0, col, [17, 18]] = sites[0, col, [18, 17]]
    with pytest.raises(ValueError, match="Ordered native"):
        evaluate(labels, sites, e, r)
    for wrong in (e.astype(np.int32), e[None], e[:-1], e.tolist()):
        args = (wrong, r) if col == 0 else (e, wrong)
        with pytest.raises(ValueError, match="Ordered native"):
            evaluate(labels, sites, *args)


@pytest.mark.parametrize("damage", ["empty", "not_crowded", "small", "large", "gap", "negative", "high"])
def test_component_validation(damage):
    labels, sites = _panel()
    if damage == "empty":
        labels[:] = -1
    elif damage == "not_crowded":
        labels[labels == 5] = -1
    elif damage == "small":
        labels[74] = -1
    elif damage == "large":
        labels[395] = 5
    elif damage == "gap":
        labels[labels == 3] = -1
    elif damage == "negative":
        labels[-1] = -2
    else:
        labels[-1] = 32767
    with pytest.raises(ValueError):
        evaluate(labels, sites, *_native(sites))


def test_strict_layout_and_label_schema():
    labels, sites = _panel()
    archived = _native(sites)
    for bad in (labels.tolist(), labels.reshape(37, 37), labels.astype(np.int32), labels[:-1]):
        with pytest.raises(ValueError):
            evaluate(bad, sites, *archived)
    for bad in (sites.tolist(), sites.astype(float), sites.astype(np.uint16),
                sites.swapaxes(0, 1), sites[:23], sites[:, :15], sites[:, :, :71]):
        with pytest.raises(ValueError):
            evaluate(labels, bad, *archived)
    for bad_site in (-1, 1369, sites[23, 14, 0]):
        sites[23, 14, 71] = bad_site
        with pytest.raises(ValueError):
            evaluate(labels, sites, *archived)
