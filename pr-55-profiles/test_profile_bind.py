"""Synthetic Kineto dictionaries only. Compare against the original activity reducer."""

from copy import deepcopy
import json

import pytest

from lookwhere.dense_credit_profile import _activity
from profile_bind import extract


LABEL = "live_exchange_r2"
CORE, SPARSE, EXTRA, HOST = 17, 23, 31, 42


def _plane(pid, name):
    return dict(ph="M", name="process_name", pid=pid, args={"name": name})


def _thread(pid, tid, name):
    return dict(ph="M", name="thread_name", pid=pid, tid=tid, args={"name": name})


def _x(pid, tid, ts, dur, name="private_event"):
    return dict(ph="X", pid=pid, tid=tid, ts=ts, dur=dur, name=name)


def _trace(origin=100, sparse=True, ordinal=7):
    title = f"/device:TPU:{ordinal}"
    events = [_plane(CORE, title), _plane(EXTRA, title + " Overlay"), _plane(HOST, "host"),
              _thread(CORE, 2, "XLA Modules"), _thread(CORE, 3, "XLA Ops"),
              _thread(CORE, 4, "XLA Ops (overlay)"), _thread(EXTRA, 3, "XLA Ops"),
              _thread(HOST, 3, "XLA Ops"), _thread(CORE, 3, "XLA Ops"), _plane(CORE, title)]
    if sparse:
        events += [_plane(SPARSE, title + " SparseCore 0"), _thread(SPARSE, 3, "Sparse Core Modules")]
    for i in range(5):
        start = origin + 20*i
        events += [_x(HOST, 8, start, 10, f"{LABEL}#{i+3}"),
                   _x(CORE, 2, start+1, 8), _x(CORE, 3, start+2, 4),
                   _x(CORE, 4, start+3, 2, "XLA Ops"), _x(EXTRA, 3, start+3, 2),
                   _x(HOST, 3, start+3, 2, "XLA Modules")]
        if sparse:
            events.append(_x(SPARSE, 3, start+4, 1))
    events += [_x(CORE, 3, origin-1, 1), _x(CORE, 3, origin+10, 10),
               _x(CORE, 3, origin+29, 12), _x(CORE, 3, origin+90, 1),
               _x(CORE, 4, origin+5, 0), dict(ph="i", pid=CORE, tid=3, ts=origin),
               dict(ph="E", pid=HOST, tid=3, ts=origin), {}]
    return events[::-1]  # Late metadata and reverse-ordered annotations.


def _proof(events):
    evidence = _activity(json.dumps(dict(traceEvents=events)), LABEL)
    return dict(rank=2, **evidence)


def _marker(events, index):
    return next(e for e in events if e.get("name") == f"{LABEL}#{index}")


def test_original_activity_all_planes_and_private_untrimmed_half_open_spans():
    events = _trace()
    proof = _proof(events)
    original = deepcopy((events, proof))
    windows, ops, modules, sparse, meta = extract(events, LABEL, proof)
    assert (events, proof) == original
    ticks = range(0, 100000, 20000)
    assert windows == [(i, i+10000) for i in ticks]
    assert modules == [(i+1000, i+9000) for i in ticks]
    assert sparse == [(i+4000, i+5000) for i in ticks]
    assert ops == sorted([(i+2000, i+6000) for i in ticks]
                         + [(-1000, 0), (10000, 20000), (29000, 41000), (90000, 91000)])
    assert meta == dict(events=len(events), active=5, tpu_events=29, min_step_events=5,
                        profiled_p50_ms=.01, ops_events=9, modules_events=5, sparse_events=5,
                        zero_tpu=1, zero_ops=0, zero_modules=0, zero_sparse=0,
                        host_process_aliases=0, host_thread_aliases=0, host_blank_thread_names=0)
    assert all(type(x) in (int, float) for x in meta.values())
    assert all(type(x) is int and type(y) is int and x < y
               for line in (windows, ops, modules, sparse) for x, y in line)
    encoded = json.dumps(meta, allow_nan=False)
    assert all(s not in encoded for s in (LABEL, "private_event", "XLA", "rank", "pid", "tid"))
    assert json.loads(encoded) == meta


@pytest.mark.parametrize("absent", ["plane", "thread", "spans"])
def test_optional_sparse_and_repeated_metadata(absent):
    events = _trace(ordinal=0, sparse=absent != "plane")
    if absent != "plane":
        kind = "M" if absent == "thread" else "X"
        events = [e for e in events if not (e.get("pid") == SPARSE and e.get("ph") == kind
                                            and e.get("name") != "process_name")]
    events += [_thread(CORE, 2, "XLA Modules"), _thread(HOST, 2, "unrelated")]
    windows, ops, modules, sparse, meta = extract(events, LABEL, _proof(events))
    assert len(windows) == len(modules) == 5 and len(ops) == 9
    assert sparse == [] and meta["sparse_events"] == 0
    assert meta["tpu_events"] == (29 if absent == "thread" else 24)


def test_large_epoch_keeps_duration_precision_but_matches_legacy_median():
    origin = 2**50
    events = _trace(origin)
    for j in range(3, 8):
        _marker(events, j)["dur"] = 10.1234
    events += [_x(CORE, 3, origin+.25, 1.002),
               _x(CORE, 3, f"{origin}.0019", "1.0006")]
    proof = _proof(events)
    windows, ops, _, _, meta = extract(events, LABEL, proof)
    assert proof["profiled_p50_ms"] == meta["profiled_p50_ms"] == .01
    assert windows == [(k, k+10123) for k in range(0, 100000, 20000)]
    assert (250, 1252) in ops and (2, 1003) in ops


def test_separate_rounding_and_touching_host_markers():
    events = _trace()
    _marker(events, 3)["dur"] = 20
    events += [_x(CORE, 3, "100.0025", "1.0025"), _x(CORE, 3, 100.0036, .0006)]
    windows, ops, *_ = extract(events, LABEL, _proof(events))
    assert windows[0][1] == windows[1][0]
    assert (2, 1004) in ops and (4, 5) in ops


def test_reject_overlap_caused_by_independent_ns_rounding():
    events = _trace()
    _marker(events, 4).update(ts=120.0006, dur=10.0006)
    _marker(events, 5).update(ts=130.0013)
    with pytest.raises(ValueError, match="Overlapping"):
        extract(events, LABEL, _proof(events))


@pytest.mark.parametrize("extra", [
    _plane(CORE, "/device:TPU:8"), _plane(101, "/device:TPU:7"),
    _plane(101, "/device:TPU:8"), _plane(101, "/device:TPU:7 SparseCore 0"),
    _thread(CORE, 3, "XLA Modules"), _thread(CORE, 4, "XLA Ops"),
    _thread(CORE, 77, "XLA Ops"), _thread(CORE, 77, "XLA Modules"),
    _thread(SPARSE, 77, "Sparse Core Modules"), _thread(SPARSE, 3, "wrong"),
    _thread(CORE, None, "XLA Ops"), _thread(CORE, False, "XLA Ops"),
    _thread(CORE, 8, None), _plane(None, "/device:TPU:8"),
    dict(name="thread_name", pid=CORE, tid=3), dict(name="process_name", args=None),
    _x(CORE, [], 100, 1), _x([], 3, 100, 1),
])
def test_malformed_and_conflicting_metadata(extra):
    events = _trace()
    proof = _proof(events)
    with pytest.raises(ValueError):
        extract(events + [extra], LABEL, dict(proof, events=len(events)+1))


@pytest.mark.parametrize("case", ["wrong_device", "no_ops", "no_modules", "wrong_case", "no_spans"])
def test_required_lanes_exact_process_and_thread_names(case):
    events = _trace()
    if case == "no_spans":
        events = [e for e in events if not (e.get("pid") == CORE and e.get("tid") == 3
                                            and e.get("ph") == "X")]
    for e in events:
        if case == "wrong_device" and e.get("name") == "process_name" and e["pid"] == SPARSE:
            e["args"]["name"] = "/device:TPU:4 SparseCore 0"
        if e.get("name") == "thread_name" and e["pid"] == CORE:
            if (e["tid"] == 3 and case == "no_ops") or (e["tid"] == 2 and case == "no_modules"):
                e["args"]["name"] += " "
            if e["tid"] == 3 and case == "wrong_case":
                e["args"]["name"] = "xla ops"
    with pytest.raises(ValueError):
        extract(events, LABEL, _proof(events))


@pytest.mark.parametrize("changes", [
    dict(rank=1), dict(rank=True), dict(method="replay_r2"), dict(events=0), dict(active=4),
    dict(min_step_events=6), dict(tpu_events=28), dict(profiled_p50_ms=.010001),
    dict(profiled_p50_ms=float("nan")), dict(active=5.0)
])
def test_receipt_mismatches(changes):
    events = _trace()
    with pytest.raises(ValueError):
        extract(events, LABEL, {**_proof(events), **changes})


@pytest.mark.parametrize("bad", ["missing", "extra", "overlap", "reorder", "duplicate", "phase",
                                 "device", "rank", "zero", "negative", "sub_ns", "missing_time"])
def test_malformed_host_steps(bad):
    events = _trace()
    proof = _proof(events)
    mark = _marker(events, 4)
    if bad == "missing":
        events.remove(mark)
    elif bad == "extra":
        events.append(dict(mark, name=LABEL+"#8", ts=210))
    elif bad == "overlap":
        mark["ts"] = 109
    elif bad == "reorder":
        mark["ts"] = 95
    elif bad == "duplicate":
        mark["name"] = LABEL+"#3"
    elif bad == "phase":
        mark["ph"] = "B"
    elif bad == "device":
        mark["pid"] = CORE
    elif bad == "rank":
        mark["name"] = "live_exchange_r1#4"
    elif bad == "missing_time":
        del mark["ts"]
    else:
        mark["dur"] = {"zero": 0, "negative": -1, "sub_ns": .0004}[bad]
    with pytest.raises(ValueError):
        extract(events, LABEL, dict(proof, events=len(events)))


@pytest.mark.parametrize("key,value", [
    ("ts", float("nan")), ("ts", -1), ("ts", True), ("ts", None), ("dur", "broken"),
    ("dur", "inf"), ("dur", "0"), ("dur", -.1), ("dur", .0004), ("ts", 1e305)
])
def test_bad_device_spans(key, value):
    events = _trace()
    proof = _proof(events)
    event = next(e for e in events if e.get("ph") == "X" and e.get("pid") == CORE and e.get("tid") == 3)
    event[key] = value
    with pytest.raises(ValueError):
        extract(events, LABEL, proof)


def test_touching_spans_do_not_count_as_activity():
    events = _trace()
    proof = _proof(events)
    # Move the events of the first step to end exactly at its left edge.
    # The two existing ops that touch opposite edges also contribute zero.
    for e in events:
        if e.get("ph") == "X" and e["pid"] != HOST and 100 <= e["ts"] < 110:
            e["ts"] = 100 - e["dur"]
    with pytest.raises(ValueError, match="Missing TPU activity"):
        extract(events, LABEL, dict(proof, min_step_events=0))


@pytest.mark.parametrize("reverse", [False, True])
def test_host_aliases_count_keys_and_exclude_only_zero_width_tpu_events(reverse):
    events = _trace()
    expected = extract(events, LABEL, _proof(events))
    events += [_plane(HOST, "other"), _plane(HOST, "third"), _plane(HOST, "other"),
               _thread(HOST, 3, "renamed"), _thread(HOST, 3, "again"),
               _thread(HOST, 8, "first"), _thread(HOST, 8, "second"), _thread(HOST, 8, "first"),
               _x(HOST, 8, 100, 0), _x(CORE, 2, 103, 0), _x(EXTRA, 3, 120, 0.0),
               dict(_x(SPARSE, 3, 104, 0), args={"device_duration_ps": 0}),
               dict(_x(CORE, 3, 108, .001), args={"device_duration_ps": "1000"})]
    events.extend(dict(_x(CORE, 3, 102, 0.), args={"device_duration_ps": "0"}) for _ in range(341))
    if reverse:
        events.reverse()
    proof = _proof(events)
    windows, ops, modules, sparse, meta = extract(events, LABEL, proof)
    assert windows == expected[0] and modules == expected[2] and sparse == expected[3]
    assert ops == sorted(expected[1] + [(8000, 8001)])
    assert meta["tpu_events"] == proof["tpu_events"] == 30
    assert meta["min_step_events"] == proof["min_step_events"] == 5
    assert meta["ops_events"] == 10
    assert meta["zero_tpu"] == 345  # Includes the preexisting zero-width overlay.
    assert meta["zero_ops"] == 341 and meta["zero_modules"] == meta["zero_sparse"] == 1
    assert meta["host_process_aliases"] == 1 and meta["host_thread_aliases"] == 2
    assert "renamed" not in json.dumps(meta, allow_nan=False)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("extra", [
    _plane(HOST, "/device:TPU:7"), _plane(CORE, "host"), _plane(SPARSE, "other"),
    _plane(EXTRA, "host"), _thread(EXTRA, 3, "renamed overlay"),
    _thread(CORE, 4, "renamed overlay"), _thread(SPARSE, 3, "renamed sparse"),
])
def test_any_tpu_identity_conflict_fails_even_with_late_plane(reverse, extra):
    events = _trace() + [extra]
    if reverse:
        events.reverse()
    with pytest.raises(ValueError, match="Conflicting TPU"):
        extract(events, LABEL, _proof(events))


@pytest.mark.parametrize("updates", [
    {"ts": -2}, {"ts": None}, {"ts": float("nan")}, {"tid": None},
    {"dur": None}, {"dur": False}, {"dur": ""}, {"dur": -1}, {"args": None},
    *({"args": {"device_duration_ps": bad}} for bad in (-1, 1, "12", "-1", False, "0.1", None, "")),
    {"dur": 1., "args": {"device_duration_ps": "0"}},
])
def test_zero_event_requires_explicit_consistent_width(updates):
    events = _trace()
    proof = _proof(events)
    extra = {**_x(CORE, 3, 100, 0.), **updates}
    with pytest.raises(ValueError):
        extract(events + [extra], LABEL, dict(proof, events=len(events)+1))


def test_missing_duration_is_not_zero_even_on_overlay():
    events = _trace()
    e = _x(EXTRA, 3, 102, 0)
    del e["dur"]
    events.append(e)
    with pytest.raises(ValueError, match="Missing TPU duration"):
        extract(events, LABEL, _proof(events))


def test_zero_only_sparse_does_not_imply_positive_coverage():
    events = _trace()
    for e in events:
        if e.get("pid") == SPARSE and e.get("ph") == "X":
            e["dur"] = 0.0
    _, _, _, sparse, meta = extract(events, LABEL, _proof(events))
    assert sparse == [] and meta["sparse_events"] == 0 and meta["zero_sparse"] == 5
    assert meta["zero_tpu"] == 6 and meta["tpu_events"] == 24


@pytest.mark.parametrize("reverse", [False, True])
def test_count_empty_host_thread_records_including_repeats(reverse):
    events = _trace()
    expected = extract(events, LABEL, _proof(events))
    events += [_thread(HOST, tid, "") for tid in (9, 9, 10, 11)]
    events += [_thread(HOST, 10, "later host name")]
    if reverse:
        events.reverse()
    out = extract(events, LABEL, _proof(events))
    assert out[:4] == expected[:4]
    assert out[4] == dict(expected[4], events=len(events), host_blank_thread_names=4,
                          host_thread_aliases=1)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("pid", [CORE, SPARSE, EXTRA])
def test_empty_device_thread_name_rejected_even_on_untracked_lane(reverse, pid):
    events = _trace() + [_thread(pid, 999, "")]
    if reverse:
        events.reverse()
    with pytest.raises(ValueError, match="Blank TPU"):
        extract(events, LABEL, _proof(events))


@pytest.mark.parametrize("extra", [
    _plane(HOST, ""), _thread(HOST, 99, "  "), _thread(HOST, 99, None), _thread(HOST, 99, 0),
    dict(ph="M", pid=HOST, tid=99, name="thread_name", args={}),
    dict(ph="M", pid=HOST, tid=99, name="thread_name"),
])
def test_only_explicit_empty_host_thread_string_is_allowed(extra):
    events = _trace() + [extra]
    with pytest.raises(ValueError, match="metadata"):
        extract(events, LABEL, _proof(events))
