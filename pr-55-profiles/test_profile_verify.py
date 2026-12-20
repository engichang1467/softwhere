"""Synthetic independent checks. No trace files, XProf or primary sweep import."""

from copy import deepcopy
from itertools import groupby
import random

import numpy as np
import pytest

from profile_verify import verify


FIXTURE = (
    (100, 140),
    [(110, 114), (111, 113), (90, 104), (80, 100), (120, 127), (140, 156),
     (110, 114), (130, 135), (100, 103), (107, 108), (103, 107)],
    [(119, 122), (104, 112), (98, 105), (127, 131)],
    [(111, 121), (133, 145), (112, 113)],
)
EXPECTED = dict(duration=40, ops=24, modules=19, sparse=17, modules_union=33,
                ops_in_modules=17, modules_no_ops=16, ops_only=7, neither=0,
                op_gaps=4, longest_gap=6, head=0, tail=5, inner=11, op_spans=9, sum_ops=34)


def oracle(window, ops, modules, sparse):
    """Tiny-window brute force: enumerate each ns as an independent set member."""
    lo, hi = window
    ticks = set(range(lo, hi))

    def covered(lane):
        return {t for t in ticks if any(a <= t < b for a, b in lane)}

    op, module, aux = map(covered, (ops, modules, sparse))
    union = module | aux
    raw = [sum(a <= t < b for t in ticks) for a, b in ops]
    gaps = [len(list(g)) for uncovered, g in groupby(t not in op for t in range(lo, hi))
            if uncovered]
    head = min(op) - lo if op else len(ticks)
    tail = hi - 1 - max(op) if op else 0
    return dict(duration=len(ticks), ops=len(op), modules=len(module), sparse=len(aux),
                modules_union=len(union), ops_in_modules=len(op & union),
                modules_no_ops=len(union - op), ops_only=len(op - union),
                neither=len(ticks - union - op), op_gaps=len(gaps),
                longest_gap=max(gaps, default=0), head=head, tail=tail,
                inner=sum(gaps) - head - tail, op_spans=sum(x > 0 for x in raw), sum_ops=sum(raw))


def test_mixed_overlaps_clipping_touching_unsorted_and_no_mutation():
    inputs = deepcopy(FIXTURE)
    result = EXPECTED.copy()
    assert oracle(*inputs) == result
    assert verify(*inputs, result) is None
    assert inputs == FIXTURE and result == EXPECTED


@pytest.mark.parametrize("key", tuple(EXPECTED))
def test_detect_each_single_field_corruption(key):
    with pytest.raises(ValueError, match=key):
        verify(*FIXTURE, {**EXPECTED, key: EXPECTED[key] + 1})


def test_reject_consistently_rebalanced_partition_and_gap_forgery():
    # All coverage, overlap and duration identities remain valid.
    counterfeit = dict(EXPECTED, ops_in_modules=18, modules_no_ops=15, ops_only=6, neither=1)
    assert counterfeit["ops_in_modules"] + counterfeit["ops_only"] == counterfeit["ops"]
    assert counterfeit["modules_no_ops"] + counterfeit["ops_in_modules"] == counterfeit["modules_union"]
    with pytest.raises(ValueError):
        verify(*FIXTURE, counterfeit)
    with pytest.raises(ValueError):
        verify(*FIXTURE, dict(EXPECTED, inner=10, tail=6))


@pytest.mark.parametrize("ops,modules,sparse", [
    ([], [], []),
    ([], [(1, 2), (3, 7)], [(2, 8), (15, 17)]),
    ([(-10, 0), (20, 21)], [(0, 20)], [(3, 4)]),
    ([(-1, 2), (2, 8), (8, 30)], [], []),
    ([(0, 20)] * 100, [(0, 20)] * 3, [(0, 20)] * 2),
    ([(1, 19), (2, 7), (6, 15), (6, 15)], [(2, 8), (10, 14)], [(3, 8)]),
    ([(0, 2), (17, 20)], [(2, 5), (10, 12)], [(5, 10), (11, 14)]),
    ([(1, 3), (5, 8), (9, 10), (19, 20)], [], [(8, 9)]),
    ([(3, 4)], [(0, 3)], [(4, 20)]),
    ([(0, 1)], [(0, 4)], []),
    ([(19, 20)], [], [(1, 18)]),
])
def test_boundary_and_nested_cases(ops, modules, sparse):
    args = ((0, 20), ops, modules, sparse)
    assert verify(*args, oracle(*args)) is None


def test_empty_operation_lane_is_one_head_even_with_overlapping_modules():
    result = dict(duration=7, ops=0, modules=4, sparse=5, modules_union=6,
                  ops_in_modules=0, modules_no_ops=6, ops_only=0, neither=1,
                  op_gaps=1, longest_gap=7, head=7, tail=0, inner=0, op_spans=0, sum_ops=0)
    verify((-3, 4), [], [(-3, 1)], [(-2, 3)], result)
    with pytest.raises(ValueError):
        verify((-3, 4), [], [(-3, 1)], [(-2, 3)], dict(result, head=0, tail=7))


def test_five_half_open_windows_do_not_double_count_boundary_time():
    lane = [(-1, 0), (2, 6), (6, 10), (12, 13), (16, 20), (20, 21)]
    totals = []
    for lo in range(0, 20, 4):
        args = ((lo, lo + 4), lane, [(1, 18)], [(3, 12)])
        counts = oracle(*args)
        verify(*args, counts)
        totals.append(counts)
    whole = oracle((0, 20), lane, [(1, 18)], [(3, 12)])
    for key in ("duration", "ops", "sum_ops", "neither", "modules_union", "ops_in_modules"):
        assert sum(row[key] for row in totals) == whole[key]
    # A single raw span can intersect more than one window.
    assert sum(row["op_spans"] for row in totals) > whole["op_spans"]


def test_integer_precision_large_origin_and_multiplicity():
    for offset in (-10**30, 2**53 + 1, 10**30):
        shifted = [[(offset + a, offset + b) for a, b in lane] for lane in FIXTURE[1:]]
        verify([offset + 100, offset + 140], *shifted, EXPECTED)
    for width in (2**63 - 1, 2**66 + 1):
        result = dict(duration=width, ops=width - 2, modules=1, sparse=0,
                      modules_union=1, ops_in_modules=0, modules_no_ops=1, ops_only=width - 2,
                      neither=1, op_gaps=2, longest_gap=1, head=1, tail=1, inner=0,
                      op_spans=2, sum_ops=2 * (width - 2))
        verify((0, width), [(1, width - 1)] * 2, [(0, 1)], [], result)


def test_random_tiny_windows_against_tick_oracle():
    rng = random.Random(55)
    for _ in range(300):
        start = rng.randrange(-30, 30)
        stop = start + rng.randint(1, 35)
        lanes = []
        for _ in range(3):
            spans = []
            for _ in range(rng.randrange(12)):
                x = rng.randint(start - 9, stop + 9)
                spans.append((x, x + rng.randint(1, 11)))
            if spans:
                spans.append(rng.choice(spans))
            rng.shuffle(spans)
            lanes.append(spans)
        window = start, stop
        verify(window, *lanes, oracle(window, *lanes))


@pytest.mark.parametrize("bad", [
    (1, 1), (5, 4), (0., 1), (False, 2), (np.bool_(True), 3),
    (1, np.nan), (0, np.inf), (0, "1"), (), (0, 1, 2), "01", None,
])
def test_malformed_endpoints_fail_even_outside_window(bad):
    with pytest.raises(ValueError):
        verify(bad, *FIXTURE[1:], EXPECTED)
    for j in (1, 2, 3):
        args = deepcopy(FIXTURE)
        args[j].append(bad)
        with pytest.raises(ValueError):
            verify(*args, EXPECTED)


def test_single_tick_and_integer_types():
    inputs = ((np.int64(-1), np.int32(0)), [[-2, 0]], [], [])
    verify(*inputs, oracle((-1, 0), [[-2, 0]], [], []))
    with pytest.raises(ValueError):
        verify(FIXTURE[0], None, [], [], EXPECTED)


@pytest.mark.parametrize("value", [False, 0., np.int64(0), None, "0", [0]])
def test_result_requires_actual_json_integers(value):
    with pytest.raises(ValueError):
        verify(*FIXTURE, dict(EXPECTED, head=value))


def test_schema_and_error_messages_do_not_echo_untrusted_fields():
    incomplete = EXPECTED.copy()
    del incomplete["sparse"]
    for forged in (incomplete, None, [], dict(EXPECTED, SECRET_TRACE=1),
                   dict(EXPECTED, sum_ops="SECRET_TRACE")):
        with pytest.raises(ValueError) as exc:
            verify(*FIXTURE, forged)
        assert "SECRET_TRACE" not in str(exc.value)
    with pytest.raises(ValueError) as exc:
        verify((0, 1), [("SECRET_TRACE", 1)], [], [], EXPECTED)
    assert "SECRET_TRACE" not in str(exc.value)
