"""Independent schedule checks only. No prompts, checkpoints, or generation."""

from collections import Counter
from itertools import chain

import pytest

from textaware import refcoco_donor_sites as ds
from unpadded_batch import make_groups


NATIVE = ("matched", "swapped", "wrong_image", "wrong_swapped", "blank", "blank_swapped")
FRESH = NATIVE + tuple(name + "_raster" for name in NATIVE) + ("sham",)
# Only the three historical native generations can be omitted. Their raster
# counterparts and the independent identity sham are always fresh.
REMAINDER = FRESH[3:]

# Explicit expectations, independent of the implementation's partition loop.
SIZES = {
    1: ((1,) * 13, (1,) * 10),
    2: ((2, 2, 2, 2, 2, 2, 1), (2, 2, 2, 2, 1, 1)),
    4: ((4, 4, 4, 1), (4, 4, 1, 1)),
    8: ((8, 4, 1), (8, 1, 1)),
}


@pytest.mark.parametrize("width", SIZES)
@pytest.mark.parametrize(
    "reuse,anchor,expected,column",
    [
        (False, False, FRESH, 0),
        (True, False, REMAINDER, 1),
        (True, True, FRESH, 0),
    ],
    ids=["fresh", "reuse", "regenerate-anchor"],
)
def test_exact_unpadded_groups(width, reuse, anchor, expected, column):
    assert tuple(ds.CELLS) == FRESH
    groups = make_groups(width, reuse=reuse, anchor=anchor)
    assert type(groups) is tuple and all(type(g) is tuple for g in groups)
    assert tuple(map(len, groups)) == SIZES[width][column]
    assert tuple(chain.from_iterable(groups)) == expected
    assert groups[-1] == ("sham",)
    assert all("sham" not in g for g in groups[:-1])
    assert all(len(g) in SIZES and len(g) <= width for g in groups)
    assert len(set(chain.from_iterable(groups))) == len(expected)
    assert make_groups(width, reuse=reuse, anchor=anchor) == groups


@pytest.mark.parametrize("width", SIZES)
def test_defaults_anchor_reuse_and_repeat_calls_are_independent(width):
    native = make_groups(width)
    reduced = make_groups(width, reuse=True)
    assert native == make_groups(width, reuse=False, anchor=False)
    assert native == make_groups(width, reuse=True, anchor=True)
    assert reduced == make_groups(width, reuse=True, anchor=False)
    assert native != reduced
    assert make_groups(width) == native
    assert tuple(ds.CELLS) == FRESH


@pytest.mark.parametrize(
    "width,b_calls,d_calls,total_calls,by_size,smoke_calls",
    [
        (1, 131768, 101552, 466640, {1: 466640}, 416),
        (2, 70952, 60880, 263664, {2: 202976, 1: 60688}, 224),
        (4, 40544, 40544, 162176, {4: 101488, 1: 60688}, 128),
        (8, 30408, 30408, 121632, {8: 40544, 4: 20400, 1: 60688}, 96),
    ],
)
def test_analytic_call_census(width, b_calls, d_calls, total_calls, by_size, smoke_calls):
    """Count generate invocations, not generated rows, token steps or likelihood calls."""
    # Synthetic multiplicities from the frozen design. No real panel is loaded.
    recipients = 5068 * 2
    anchors = 4 * 8 * 2  # four ranks, eight anchored pairs each, two directions
    fresh = make_groups(width)
    reused = make_groups(width, reuse=True)
    anchored = make_groups(width, reuse=True, anchor=True)
    b = recipients * len(fresh)
    d = (recipients - anchors) * len(reused) + anchors * len(anchored)
    assert (b, d, 2 * (b + d)) == (b_calls, d_calls, total_calls)

    counts = Counter()
    for groups, per_fit in (
        (fresh, recipients),
        (reused, recipients - anchors),
        (anchored, anchors),
    ):
        for group in groups:
            counts[len(group)] += 2 * per_fit  # two seeds, no cross-recipient groups
    assert counts == by_size
    assert sum(counts.values()) == total_calls
    assert sum(size * calls for size, calls in counts.items()) == 466640
    assert 466640 + 2 * (recipients - anchors) * 3 == 527072
    # Smoke uses the first pair per rank. Every D smoke recipient is an anchor.
    assert 2 * 4 * 2 * (len(fresh) + len(anchored)) == smoke_calls


@pytest.mark.parametrize("width", [False, True, None, -1, 0, 3, 5, 6, 7, 9, 16, 1.0, 8.0, "4"])
def test_reject_noninteger_or_unsupported_width(width):
    with pytest.raises((TypeError, ValueError)):
        make_groups(width)


@pytest.mark.parametrize("width", SIZES)
def test_anchor_needs_reusable_reference(width):
    with pytest.raises((TypeError, ValueError)):
        make_groups(width, anchor=True)


@pytest.mark.parametrize("bad", [0, 1, None, 0.0, "False", "True", (), []])
@pytest.mark.parametrize("field", ["reuse", "anchor"])
def test_flags_require_literal_booleans(field, bad):
    # Keep the other flag valid so an unrelated anchor error cannot satisfy this test.
    flags = {"reuse": True, "anchor": False}
    flags[field] = bad
    with pytest.raises((TypeError, ValueError)):
        make_groups(4, **flags)
