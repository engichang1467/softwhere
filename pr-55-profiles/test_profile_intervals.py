"""Synthetic, integer-ns stress tests. No real profiles or devices."""

from copy import deepcopy
from itertools import groupby
import json
from random import Random

import numpy as np
import pytest

from profile_intervals import measure


def _oracle(window, ops, modules, sparse):
    # Enumerate individual ticks instead of sorting/merging intervals.
    ticks = range(*window)
    all_ticks = set(ticks)

    def occupied(spans):
        return {t for t in ticks if any(x <= t < y for x, y in spans)}

    o = occupied(ops)
    m = occupied(modules)
    s = occupied(sparse)
    u = m | s
    uncovered = all_ticks - o
    runs = [len(list(group)) for gap, group in groupby(ticks, key=uncovered.__contains__) if gap]
    head = runs[0] if ticks[0] in uncovered else 0
    tail = runs[-1] if o and ticks[-1] in uncovered else 0
    raw = [sum(x <= t < y for t in ticks) for x, y in ops]
    return dict(duration=len(ticks), ops=len(o), modules=len(m), sparse=len(s),
                modules_union=len(u), ops_in_modules=len(o & u), modules_no_ops=len(u - o),
                ops_only=len(o - u), neither=len(uncovered - u), op_gaps=len(runs),
                longest_gap=max(runs, default=0), head=head, tail=tail,
                inner=sum(runs)-head-tail, op_spans=sum(v > 0 for v in raw), sum_ops=sum(raw))


def test_partial_clips_nested_lanes_reversed_order_and_boundaries():
    window = (0, 20)
    ops = [(20, 24), (19, 25), (10, 12), (9, 10), (2, 5), (0, 5), (-4, 3), (-7, 0)]
    main = [(15, 17), (11, 14), (4, 11)]
    sparse = [(2, 6), (13, 16)]
    before = deepcopy((ops, main, sparse))
    result = measure(window, ops, main, sparse)
    assert result == dict(duration=20, ops=9, modules=12, sparse=7, modules_union=15,
                          ops_in_modules=6, modules_no_ops=9, ops_only=3, neither=2,
                          op_gaps=2, longest_gap=7, head=0, tail=0, inner=11,
                          op_spans=6, sum_ops=15)
    assert result == measure(window, ops[::-1], main[::-1], sparse[::-1])
    assert before == (ops, main, sparse)


def test_empty_ops_have_one_head_gap_even_with_modules():
    out = measure((-8, 2), [(-12, -8), (2, 4)], [(-9, -5)], [(-6, 0)])
    assert out == dict(duration=10, ops=0, modules=3, sparse=6, modules_union=8,
                       ops_in_modules=0, modules_no_ops=8, ops_only=0, neither=2,
                       op_gaps=1, longest_gap=10, head=10, tail=0, inner=0,
                       op_spans=0, sum_ops=0)
    assert measure((0, 1), [], [], []) == _oracle((0, 1), [], [], [])


def test_duplicates_simultaneous_lanes_and_touching_spans():
    spans = [(-5, 100), (-5, 100), (3, 4), (4, 5), (5, 7)]
    out = measure((3, 7), spans, spans, spans)
    assert out == dict(duration=4, ops=4, modules=4, sparse=4, modules_union=4,
                       ops_in_modules=4, modules_no_ops=0, ops_only=0, neither=0,
                       op_gaps=0, longest_gap=0, head=0, tail=0, inner=0,
                       op_spans=5, sum_ops=12)


def test_one_ns_jitter_and_separate_edges_above_float_precision():
    t = 2**60
    window = (t, t+16)
    ops = [(t+2, t+4), (t+4, t+6), (t+7, t+8), (t+11, t+12)]
    lanes = (ops, [(t+6, t+7)], [(t+5, t+8)])
    result = measure(window, *lanes)
    assert result == _oracle(window, *lanes)
    assert (result["head"], result["inner"], result["tail"]) == (2, 4, 4)
    assert result["op_gaps"] == 4 and result["longest_gap"] == 4


def test_large_integers_and_native_json_numbers():
    lo, hi = np.int64(-(2**63)), np.int64(2**63 - 1)
    out = measure([lo, hi], [(lo, hi)]*2, [], [(lo, np.int64(0))])
    assert out["duration"] == out["ops"] == 2**64 - 1
    assert out["sum_ops"] == 2*(2**64 - 1)
    assert out["ops_only"] == int(hi) and out["ops_in_modules"] == 2**63
    assert all(type(v) is int for v in out.values())
    assert json.loads(json.dumps(out, allow_nan=False)) == out


def test_same_capture_across_five_annotations_counts_only_positive_overlap():
    windows = [(10*i, 10*(i+1)) for i in range(5)]
    lanes = ([(-1, 10), (10, 11), (9, 31), (49, 52), (50, 100)],
             [(0, 35), (36, 40)], [(23, 45), (25, 35)])
    rows = [measure(w, *lanes) for w in windows]
    assert [row["op_spans"] for row in rows] == [2, 2, 1, 1, 1]
    whole = measure((0, 50), *lanes)
    for key in ("duration", "ops", "modules", "sparse", "modules_union", "ops_in_modules",
                "modules_no_ops", "ops_only", "neither", "sum_ops"):
        assert sum(r[key] for r in rows) == whole[key]
    for w, row in zip(windows, rows):
        assert row == _oracle(w, *lanes)


def test_randomized_independent_tick_oracle():
    rng = Random(55)
    for _ in range(240):
        left = rng.randint(-20, 0)
        window = (left, left + rng.randint(1, 41))
        lanes = []
        for _lane in range(3):
            spans = []
            for _event in range(rng.randrange(18)):
                x = rng.randint(-30, 50)
                spans.append((x, x + rng.randint(1, 12)))
                if rng.randrange(5) == 0:
                    spans.append(spans[-1])
            rng.shuffle(spans)
            lanes.append(spans)
        assert measure(window, *lanes) == _oracle(window, *lanes)


@pytest.mark.parametrize("bad", [None, (), (3,), (1, 2, 3), (7, 7), (7, 6), (1, 2.0),
                                  (1., 2), (True, 2), (0, False), (np.bool_(True), 3),
                                  (0, None), ("0", 1), (1, np.inf), (np.nan, 2), "12"])
def test_invalid_windows_and_events_even_when_outside(bad):
    with pytest.raises(ValueError):
        measure(bad, [], [], [])
    for i in range(3):
        lanes = [[(-3, 0)], [], [(0, 4)]]
        lanes[i].append(bad)
        with pytest.raises(ValueError):
            measure((90, 99), *lanes)


@pytest.mark.parametrize("bad", [None, {}, "", (0, 1), 2])
def test_invalid_lanes(bad):
    with pytest.raises(ValueError):
        measure((0, 1), [], bad, [])
