"""Regression checks for the K=72, calibration-only spatial interventions."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lookwhere import dense_disruption as d
from lookwhere import dense_shift_run as run
from lookwhere.dense_audit import digest
from lookwhere.dense_shift_inputs import check_native, check_sources, fit_counts, recipient_plan


def fixture():
    rng = np.random.default_rng(321)
    return run._pick(rng.normal(size=(2, 4, 1369)).astype("f"))


@pytest.mark.parametrize("radius", (4, 8))
def test_matched_dose(radius):
    old = fixture()
    moved = d.paired_moves(old, "row", 42, radius)
    assert np.array_equal(moved, d.paired_moves(old, "row", 42, radius))
    assert np.array_equal(moved[::-1], d.paired_moves(old[::-1], "row", 42, radius))
    m, nearest = d.audit_moves(old, moved, radius)
    assert m == 24 and nearest.shape == (2, 2, 72, 2)
    assert (np.count_nonzero(nearest, axis=2) == m).all()
    assert nearest.min() == 0 and 2 <= nearest.max() <= radius
    if radius == 4:
        mild = d.mild_moves(old, moved, "row", 42)
        assert d.audit_moves(old, mild, 4)[0] == 8
        assert np.all((mild == old[:, None]) | (mild == moved))
    moved[0, 1] = old[0]
    with pytest.raises(ValueError, match="Unmatched"):
        d.audit_moves(old, moved, radius)


def test_joint_retry_and_zero(monkeypatch):
    old = fixture()
    saved, calls = d._attempt, []

    def forced(row, directions, orders, radius):
        calls.append(len(directions))
        if len(directions) == 24 and row == old[1].tolist() and len(calls) > 2:
            return None
        return saved(row, directions, orders, radius)

    monkeypatch.setattr(d, "_attempt", forced)
    shifted = d.paired_moves(old, "row", 42, 4)
    assert d.audit_moves(old, shifted, 4)[0] == 20
    assert calls.count(24) == 26
    monkeypatch.setattr(d, "_attempt", lambda *a: None)
    zero = d.paired_moves(old, "row", 42, 4)
    assert d.audit_moves(old, zero, 4)[0] == 0
    with pytest.raises(ValueError, match="Insufficient"):
        d.mild_moves(old, zero, "row", 42)


def test_boundary_and_independent_legality(monkeypatch):
    assert d._footprint(0) == (0, 1, 37, 38)
    assert 37 not in d._footprint(36) and 36 not in d._footprint(37)
    assert d._attempt([36], [(0, 1)], [[0]], 4) is None
    assert d._attempt([0, 5], [(0, 1)], [[0]], 4) is None
    assert d._attempt([0, 9], [(0, 1), (0, -1)], [[0], [1]], 4) is None
    old = fixture()
    for value in (-1, 1369, old[0, 0]):
        bad = old.copy()
        bad[0, 1] = value
        with pytest.raises(ValueError):
            d.require_d2(bad)
    old[0, :2] = [0, 38]
    monkeypatch.setattr(d, "_BLOCK", ((),) * 1369)
    with pytest.raises(ValueError, match="Independent"):
        d.audit_moves(old, np.repeat(old[:, None], 2, axis=1), 4)


def test_fit_only_validated_prior_and_shams():
    pair = fixture()
    keys = ["a", "b"]
    shard = dict(ids=np.asarray(keys), sites=np.stack([pair, pair]))
    counts = fit_counts([shard], keys[::-1])
    assert np.array_equal(counts.sum(1), [144, 144])
    with pytest.raises(ValueError, match="Repeated"):
        fit_counts([shard, shard], keys)
    with pytest.raises(ValueError, match="contaminated"):
        fit_counts([shard], ["a", "evaluation"])
    with pytest.raises(ValueError, match="Invalid fit"):
        d.position_penalty(counts, 3)
    p = d.position_penalty(counts, 2)
    assert np.isfinite(p).all()
    assert np.allclose(p, 0.5*np.log((1+counts)/(1+144/1369)))
    flat = np.ones((1, 4, 1369))
    scores = np.random.default_rng(0).integers(-21, 123, size=(2, 4, 1369))
    assert np.allclose(d.correct(flat, p[0], sham=True), -p[0, d.SHUFFLE])
    assert np.array_equal(np.sort(d.SHUFFLE), np.arange(1369))
    assert np.allclose(d.correct(scores, p[0]), d.correct(scores * 4 - 7, p[0]))
    rolled = np.roll(p[0].reshape(37, 37), (18, 18), axis=(0, 1)).ravel()
    assert np.array_equal(run._corrected(scores, p[0])[:, 2], run._pick(d.correct(scores, rolled)))
    with pytest.raises(ValueError):
        d.correct(flat * np.nan, p[0])
    with pytest.raises(ValueError):
        d.correct(flat, np.zeros((37, 37)))


def test_live_native_parity_with_padded_rank():
    scores = np.random.default_rng(6).normal(size=(1, 5, 1369)).astype("f")
    maps = scores[:, :4], scores[:, 4:]
    own = np.stack([run._pick(m) for m in maps], axis=1)
    source = dict(ids=["one"], sites=own)
    cache = recipient_plan(source, 43, 1, 3, 4)
    picks = run.scoring_layouts(maps, np.zeros((2, 1369)), ["one"], cache)
    assert picks.shape == (1, 20, 72) and len(set(d.NAMES)) == 20
    assert np.array_equal(picks[:, [0, 10]], own)
    assert np.array_equal(picks[:, [7, 17]], own)
    cache["one"][1, 0] = own[0, 1, ::-1]
    with pytest.raises(ValueError, match="native order"):
        run.scoring_layouts(maps, np.zeros((2, 1369)), ["one"], cache)


def test_identity_and_complete_tail():
    pin = dict(commit="old", seed=43, checkpoints={"probe": "a"})
    check_sources(pin, dict(pin, commit="new"))
    with pytest.raises(ValueError):
        check_sources(pin, dict(pin, checkpoints={"probe": "b"}))
    ids = [str(i) for i in range(259)]
    source = dict(ids=ids, sites=np.broadcast_to(fixture(), (259, 2, 72)),
                  counts=np.zeros((259, 2, 2, 2, 150), dtype=np.int64))
    check_native(source, ids, source["sites"], source["counts"])
    for order in (ids[::-1], ids[:-1], ids + ["pad"]):
        with pytest.raises(ValueError):
            check_native(source, order, source["sites"], source["counts"])
    with pytest.raises(ValueError):
        check_native(source, ids, source["sites"], source["counts"] + 1)


def test_rank_failures(monkeypatch):
    ctx = SimpleNamespace(device=torch.device("cpu"), enabled=True)
    monkeypatch.setattr(run.dist, "all_reduce", lambda x: x.add_(1))
    with pytest.raises(RuntimeError, match="Another rank"):
        with run.coordinated(ctx, "upload"):
            pass
    with pytest.raises(ValueError, match="local"):
        with run.coordinated(ctx, "upload"):
            raise ValueError("local")


def test_four_rank_merge(tmp_path):
    ids = [str(i) for i in range(259)]
    old, identity = fixture(), "unique"
    sites = np.broadcast_to(old, (259, 2, 72))
    reference = dict(ids=ids, sites=sites, counts=np.zeros((259, 2, 2, 2, 150), dtype=np.int64))

    def write(arm, rank, change=False):
        rows = np.arange(rank, 259, 4)
        names = np.asarray(ids)[rows]
        if change:
            names[0] = names[1]
        batch = dict(ids=names, methods=d.NAMES, sites=np.repeat(sites[rows], 10, axis=1),
                     counts=np.zeros((len(rows), 20, 2, 150), dtype=np.int64))
        run.save_rank(tmp_path / f"{arm}-rank{rank}.npz", [batch],
                      identity=digest([identity, arm]), rank=rank, k=72)

    for arm in run.READOUTS:
        for rank in range(4):
            write(arm, rank)
    panels = run.merge_outputs(tmp_path, identity, ids, reference)
    assert tuple(panels) == run.READOUTS
    assert panels["dense"]["ids"].tolist() == ids
    write("dense", 2, change=True)
    with pytest.raises(ValueError, match="Repeated"):
        run.merge_outputs(tmp_path, identity, ids, reference)
    with pytest.raises(ValueError, match="Incompatible"):
        run.merge_outputs(tmp_path, "changed", ids, reference)
