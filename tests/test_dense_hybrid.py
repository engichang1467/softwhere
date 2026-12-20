"""Independent checks of the K=72 hybrid replay and timing contract."""

import numpy as np
import pytest
import torch

from lookwhere.dense_disruption import require_d2
from lookwhere.dense_hybrid import (METHODS, N, audit_panel, native, permutation,
                                   replace, vacancies)
from lookwhere.dense_hybrid_latency import (owner_turn, schedule, validate_schedule,
                                           static_grid, timed)
from lookwhere.dense_hybrid_run import panel
from lookwhere.dense_policies import _grid, select_per_map_nms_batched
from lookwhere.dense_readout import _neighbor_plan, dense_argmax


def oracle(anchor, slots, order):
    # Intentionally scalar and independent of the production distance table.
    original = anchor.tolist()
    result = original.copy()
    current = [q for j, q in enumerate(original) if j not in slots]
    for j in slots:
        def possible():
            for x in range(N) if order is None else order:
                if x in original:
                    continue
                diffs = [(abs(x//37-y//37), abs(x%37-y%37)) for y in current]
                if min(max(d) for d in diffs) >= 2:
                    yield min(a*a+b*b for a, b in diffs), -x

        choice = max(possible()) if order is None else next(possible())
        current.append(-choice[1])
        result[j] = current[-1]
    return result


@pytest.mark.parametrize("maps", [1, 4])
def test_exact_stable_nms(maps):
    rows = np.random.default_rng(17).integers(-4, 4, size=(4, maps, N)).astype("f4")
    rows[0] = 0
    expected = select_per_map_nms_batched(torch.from_numpy(rows), 72, 37, min_dist=2)
    np.testing.assert_array_equal([native(x) for x in rows], expected.numpy())
    rows[0, 0, 0] = -np.inf
    with pytest.raises(ValueError):
        native(rows[0])


@pytest.mark.parametrize("maps", [1, 4])
@pytest.mark.parametrize("count", [4, 8])
def test_slot_geometry_and_random_control(maps, count):
    corners = [y*37+x for y in (11, 25) for x in (10, 26)]
    box = [y*37+x for y in range(11, 26, 2) for x in range(10, 27, 2)]
    anchors = np.array(corners + [p for p in box if p not in corners])
    slots = (list(range(72-count, 72)) if maps == 1 else
             [i for i in range(72) if i % 18 >= 18-count//4])
    np.testing.assert_array_equal(vacancies(maps, count), slots)
    for kind in ("gap", "rand"):
        perm = permutation("id", 42).tolist() if kind == "rand" else None
        actual = replace(anchors, maps, f"{kind}{count}", "id", 42)
        np.testing.assert_array_equal(actual, oracle(anchors, slots, perm))
        require_d2(actual)
        np.testing.assert_array_equal(np.flatnonzero(actual != anchors), slots)
        assert not set(actual[slots]).intersection(anchors)
        if kind == "gap":
            assert actual[slots[:4]].tolist() == [0, 36, 1332, 1368]
    anchors[-1] = 0
    assert replace(anchors, maps, f"gap{count}", "id", 42)[slots[0]] == 36


def test_audit_rejects_changed_slots_and_bad_observations():
    maps = (np.zeros((2, 4, N), "f4"), np.zeros((2, 1, N), "f4"))
    keys = ["a", "b"]
    x = panel(maps, keys, 42)
    assert x.shape == (2, 12, 72)
    audit_panel(x, keys, 42)
    with pytest.raises(ValueError):
        audit_panel(x, keys, 43)
    for t in ("soft_gap8", "matched_rand4"):
        changed = x.copy()
        changed[0, METHODS.index(t), :2] = changed[0, METHODS.index(t), 1::-1]
        with pytest.raises(ValueError):
            audit_panel(changed, keys, 42)
    malformed = x.copy()
    malformed[:, :, 0] = malformed[:, :, 1]
    with pytest.raises(ValueError):
        audit_panel(malformed, keys, 42)


def test_static_grid_optimization_is_exact():
    gen = torch.Generator().manual_seed(4)
    probe = torch.nn.Linear(8, 3)
    sites = _grid(72)[None]
    plan = _neighbor_plan(sites.int(), torch.ones_like(sites, dtype=torch.bool), 37, torch.float32)
    for _ in range(2):
        feat = torch.randn(1, 72, 8, generator=gen)
        reference = dense_argmax(feat, sites, probe)
        assert torch.equal(static_grid(feat, probe, plan), reference)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            assert torch.equal(static_grid(feat, probe, plan), reference)


def test_latency_plan_balance_and_scene_disjointness():
    scenes = {f"i{i}": str(i % 2010) for i in range(2019)}
    a = schedule(list(scenes), scenes, 42, preflight=False)
    b = schedule(list(reversed(scenes)), scenes, 43, preflight=False)
    assert dict(a, seed=43) == b
    assert len(a["warm"]) == 28 and len(a["blocks"]) == 32
    ids = a["warm"] + [k for b in a["blocks"] for k in b["keys"]]
    assert len({scenes[k] for k in ids}) == 1052
    bins = np.zeros((4, 12, 12), dtype=int)
    for j, block in enumerate(a["blocks"]):
        assert block["rank"] == j % 4
        for i, seq in enumerate(block["orders"]):
            assert sorted(seq) == sorted(METHODS)
            if i % 2:
                assert seq[::-1] == block["orders"][i-1]
            for t, m in enumerate(seq):
                bins[j % 4, t, METHODS.index(m)] += 1
    assert np.logical_and(bins >= 21, bins <= 22).all()
    assert bins.sum(0).min() == 85 and bins.sum(0).max() == 86
    a["blocks"][0]["orders"][1].reverse()
    with pytest.raises(ValueError):
        validate_schedule(a, scenes, False)
    with pytest.raises(ValueError):
        schedule(ids[:1024], scenes, 42, preflight=False)


def test_block_receipt_failure_timeout_and_stale_data(tmp_path):
    with owner_turn(tmp_path, 0, 0, "test") as active:
        assert active
    with owner_turn(tmp_path, 0, 1, "test") as active:
        assert not active
    with pytest.raises(RuntimeError), owner_turn(tmp_path, 0, 1, "other"):
        pass
    with pytest.raises(ValueError), owner_turn(tmp_path, 0, 0, "test"):
        pass
    with pytest.raises(LookupError), owner_turn(tmp_path, 1, 1, "test"):
        raise LookupError()
    with pytest.raises(RuntimeError), owner_turn(tmp_path, 1, 3, "test"):
        pass
    with pytest.raises(TimeoutError), owner_turn(tmp_path, 2, 1, "test", timeout=0):
        pass


def test_timing_boundary_includes_materialized_host_mask(monkeypatch):
    from lookwhere import dense_hybrid_latency as clock
    calls = []

    class Stub:
        device = torch.device("cpu")

        def __call__(self, rgb, key, method):
            calls.append("inference")
            return None, torch.zeros((1, 518, 518), dtype=torch.uint8)

    monkeypatch.setattr(clock, "synchronize", lambda dev: calls.append("sync"))
    monkeypatch.setattr(clock.time, "perf_counter_ns", lambda: calls.append("clock") or len(calls))
    elapsed, _, _ = timed(Stub(), None, "k", "grid")
    assert elapsed == 3 and calls == ["sync", "clock", "inference", "sync", "clock"]
