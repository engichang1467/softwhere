"""Synthetic regression tests for CPU-only PR 50 timing analysis."""

import hashlib
import json

import numpy as np
import pytest

from lookwhere.dense_gap_latency import (
    METHODS, SESSIONS, checked_bytes, comparison, read_sessions,
    trace_summary, union_duration,
)


DRAWS = np.random.default_rng(42).integers(32, size=(500, 32))


def constant(ns):
    return np.full((32, 32), ns, dtype=np.int64)


def test_pooled_boundary_is_inclusive():
    result = comparison(constant(95), constant(100), DRAWS)
    assert result["screen"]
    assert result["wins"] == 32
    assert result["joint_required_ns"] == 0
    assert result["pooled_median_ratio"] == pytest.approx(.95)


def test_strict_win_ties_require_one_more_nanosecond():
    a = constant(100)
    a[:24] = 80
    result = comparison(a, constant(100), DRAWS)
    assert result["wins"] == 24
    assert result["pooled_required_ns"] == 0
    assert result["strict_wins_required_ns"] == 1
    assert result["joint_required_ns"] == 1
    assert not result["screen"]
    assert comparison(a - 1, constant(100), DRAWS)["screen"]


def test_exactly_25_wins_pass():
    a = constant(110)
    a[:25] = 80
    result = comparison(a, constant(100), DRAWS)
    assert result["wins"] == 25
    assert result["screen"]


def test_half_nanosecond_block_median():
    a = constant(105)
    a[:24] = 80
    a[24, :16] = 100
    a[24, 16:] = 101
    result = comparison(a, constant(100), DRAWS)
    assert result["block25_break_even_ms"] == pytest.approx(.5e-6)
    assert result["strict_wins_required_ns"] == 1


def test_integer_ceiling_for_pooled_reduction():
    result = comparison(constant(100), constant(99), DRAWS)
    assert result["pooled_required_ns"] == 6
    assert result["joint_required_ns"] == 6
    assert not comparison(constant(95), constant(99), DRAWS)["screen"]
    assert comparison(constant(94), constant(99), DRAWS)["screen"]


def test_25th_block_can_dominate_pooled_target():
    a = constant(130)
    a[:24] = 80
    result = comparison(a, constant(100), DRAWS)
    assert result["pooled_required_ns"] == 0
    assert result["strict_wins_required_ns"] == 31
    assert result["joint_required_ns"] == 31


def test_duration_stall_is_not_trimmed():
    a = constant(100)
    a[0, :20] = 10000
    result = comparison(a, constant(110), DRAWS)
    assert result["wins"] == 31


@pytest.mark.parametrize("bad", [
    np.ones((31, 32), dtype=np.int64),
    np.zeros((32, 32), dtype=np.int64),
    np.ones((32, 32), dtype=np.float64),
])
def test_invalid_timing_matrices(bad):
    with pytest.raises(ValueError):
        comparison(bad, constant(100), DRAWS)


def synthetic_rows():
    for seed, role, _ in SESSIONS:
        for slot in range(32):
            for offset in range(32):
                order = list(range(12))
                if offset % 2:
                    order.reverse()
                yield dict(
                    seed=seed, session=role,
                    execution_slot=slot, rank=slot % 4,
                    block=(slot - int(role == "rotate")) % 32,
                    offset=offset, order=" ".join(map(str, order)),
                    **{m: 1000 + i for i, m in enumerate(METHODS)},
                )


def test_session_pairing_and_column_order():
    sessions = read_sessions(list(synthetic_rows()))
    assert len(sessions) == 4
    for matrix in sessions.values():
        assert matrix.shape == (32, 32, 12)
        assert np.array_equal(matrix[0, 1], np.arange(1000, 1012))


@pytest.mark.parametrize("failure", ["duplicate", "rotation", "order", "missing"])
def test_reject_corrupted_schedule(failure):
    records = list(synthetic_rows())
    if failure == "duplicate":
        records[-1] = records[0].copy()
    elif failure == "rotation":
        records[1024]["block"] = 0
    elif failure == "order":
        records[1024]["order"] = " ".join(map(str, reversed(range(12))))
    else:
        records.pop()
    with pytest.raises(ValueError):
        read_sessions(records)


def test_nested_event_union():
    assert union_duration([]) == 0
    assert union_duration([(1, 4), (2, 3), (3, 5), (7, 8)]) == 5


def fake_trace():
    events = []
    for step in range(3, 8):
        start = step * 2000
        events.append(dict(name=f"soft_rank8#{step}", ph="X",
                           pid=1, tid=2, ts=start, dur=1000))
        for name, offset, duration, thread in (
            ("aten::to", 100, 500, 2),
            ("aten::copy_", 150, 200, 2),
            ("aten::argmax", 700, 100, 2),
            ("aten::copy_", 0, 900, 3),
        ):
            events.append(dict(name=name, ph="X", cat="cpu_op", pid=1,
                               tid=thread, ts=start + offset, dur=duration))
    return events


def test_profile_overlap_and_thread_isolation():
    summary = trace_summary(fake_trace(), "soft_rank8")
    assert summary["steps"] == 5
    assert summary["profiled_span_p50_ms"] == 1
    assert summary["cpu_op"]["union_p50_ms"] == pytest.approx(.6)
    assert summary["copy_api"]["union_p50_ms"] == pytest.approx(.5)
    assert summary["argmax_api"]["union_p50_ms"] == pytest.approx(.1)
    assert summary["matrix_api"]["union_p50_ms"] is None
    assert "aten::" not in json.dumps(summary)


def test_missing_profile_label_is_rejected():
    with pytest.raises(ValueError):
        trace_summary(fake_trace()[1:], "soft_rank8")


def test_hash_validation(tmp_path):
    path = tmp_path / "synthetic.csv"
    path.write_bytes(b"synthetic")
    expected = hashlib.sha256(b"synthetic").hexdigest()
    assert checked_bytes(path, expected) == b"synthetic"
    path.write_bytes(b"changed")
    with pytest.raises(ValueError):
        checked_bytes(path, expected)
