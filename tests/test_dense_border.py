"""Preserve the historical panels while auditing the independent K72 cap."""

from collections import Counter

import numpy as np
import pytest

from lookwhere import dense_border as b
from lookwhere import dense_border_stats as stats
from lookwhere.dense_hybrid import METHODS, native, replace, vacancies
from lookwhere.dense_hybrid_latency import validate_schedule
from lookwhere.dense_hybrid_stats import block_stats
from lookwhere.dense_ownership import session
from lookwhere.dense_ownership_run import bind_single
from lookwhere.dense_ownership_stats import align, paired


def layout(maps, allowance):
    # The first omitted patch is a corner when allowance is positive.
    slots = vacancies(maps, 8)
    sites = np.zeros(72, dtype=np.int64)
    sites[np.delete(np.arange(72), slots)] = [
        x + y*37 for x in range(3, 32, 4) for y in range(3, 32, 4)
    ]
    sites[slots] = [4*j + (0 if j < allowance else 34*37 + 1) for j in range(8)]
    return sites


def panel(allowance):
    data = []
    for maps in (4, 1):
        source = layout(maps, allowance)
        data.extend(replace(source, maps, arm, "abc", 42) for arm in ("native", "gap8", "cap8"))
    return np.stack(data + [data[0], data[3]])


@pytest.mark.parametrize("allowance", range(9))
def test_cap_preserves_anchors_and_respects_each_individual_allowance(allowance):
    row = panel(allowance)
    b.audit_panel(row[None], ["k"], 42)
    for j, maps in b.PAIRS:
        slots = vacancies(maps, 8)
        old, free, cap = row[j:j+3]
        assert (b.depth(old[slots]) == 0).sum() == allowance
        assert (b.depth(cap[slots]) == 0).sum() <= allowance
        assert np.array_equal(np.flatnonzero(old != cap), slots)
        assert not set(old).intersection(cap[slots])
        assert np.array_equal(free, cap) == ((b.depth(free[slots]) == 0).sum() <= allowance)
        if allowance == 0:
            assert not (b.depth(cap[slots]) == 0).any()
        if allowance == 8:
            assert np.array_equal(free, cap)


def test_layout_and_shape_checks_do_not_trust_the_fast_path():
    data = np.stack([panel(0), panel(1), panel(8)])
    b.audit_panel(data, list("abc"), 43)
    assert b.binding(data, 0, 4).tolist() == [True, True, False]
    with pytest.raises(ValueError):
        b.audit_panel(data[:, :-1], list("abc"), 43)
    wrong = data.copy()
    wrong[0, 2] = data[0, 1]
    with pytest.raises(ValueError):
        b.audit_panel(wrong, list("abc"), 43)
    for a, c in ((0, 34), (16, 17)):
        wrong = data.copy()
        wrong[1, 2, [a, c]] = data[1, 2, [c, a]]
        with pytest.raises(ValueError):
            b.audit_panel(wrong, list("abc"), 43)


def test_max_distance_ties_are_row_major():
    for maps in (1, 4):
        tied = native(np.zeros((maps, 37**2), dtype=np.float32))
        choice = replace(tied, maps, "cap8", "id", 42)
        keep = set(tied) - set(tied[vacancies(maps, 8)])
        remaining = sum(b.depth(tied[vacancies(maps, 8)]) == 0)
        grid = list(range(37**2))
        depths = b.depth(np.asarray(grid))
        original = set(tied)
        for slot in vacancies(maps, 8):
            distance = [min((x//37-y//37)**2 + (x%37-y%37)**2 for y in keep)
                        if x not in original and (remaining or depths[x]) else -1 for x in grid]
            cell = distance.index(max(distance))
            assert choice[slot] == cell and distance[cell] >= 4
            remaining -= int(depths[cell] == 0)
            keep.add(cell)


def test_pooled_scene_resampling_and_migration_accounting():
    rows = np.zeros((3, 8, 2, 1), dtype=int)
    rows[:, :, 1] = 10
    rows[:, 2, 0, 0] = [10, 10, 0]
    rows[:, 5, 0, 0] = [2, 2, 2]
    result = paired(rows, [0, 0, 1], cells=b.METHODS, differences=stats.contrasts, draws=200)
    assert result["delta_pp"]["interaction"] == pytest.approx([100*2/3-20, -20, 80])
    geo = stats.geometry(np.stack([panel(0), panel(1), panel(8)]))
    for x in geo["replacements"].values():
        assert x["binding"] == 2
        assert sum(x["displaced_rings"]) == sum(x["admitted_rings"]) == x["changed_sites"]
        assert sum(x["capped"]["rings"]) == 24
    assert all(0 < x["nearest"] < x["fifth"] for x in geo["all"].values())


def test_eight_arm_order_is_balanced_and_preserves_historical_scenes():
    keys = [str(j) for j in range(2019)]
    scenes = {k: f"s{k}" for k in keys}
    original = session(keys, scenes, 42, False, False)
    a, b_plan = (session(keys, scenes, 42, False, r, policies=b.METHODS) for r in (False, True))
    assert len(METHODS) == 12 and len(align(a, b_plan)) == 32
    assert a["warm"] == original["warm"]
    for block, previous in zip(a["blocks"], original["blocks"], strict=True):
        assert block["keys"] == previous["keys"]
        assert all(set(Counter(column).values()) == {4} for column in zip(*block["orders"]))
        pairs = Counter(pair for row in block["orders"] for pair in zip(row, row[1:]))
        assert len(pairs) == 56 and set(pairs.values()) == {4}
    a["blocks"][1]["orders"][0].reverse()
    with pytest.raises(ValueError):
        validate_schedule(a, scenes, False, b.METHODS)


def test_timing_screen_counts_strict_block_wins():
    times = np.full((32, 32, 8), 100, dtype=np.int64)
    times[:25, :, 2] = 95
    for i, success in [(25, True), (24, False)]:
        times[i:, :, 2] = 100
        values = block_stats(times, methods=b.METHODS, candidates=stats.CANDIDATES)
        assert values["soft_cap8-grid"]["wins"] == i
        assert bool(values["soft_cap8-grid"]["screen"]) is success


def test_different_b1_revision_is_rejected(monkeypatch, tmp_path):
    keys = [str(j) for j in range(2019)]
    source = dict(ids=keys, scenes={k: f"s{k}" for k in keys})
    monkeypatch.setattr("lookwhere.dense_ownership_run.settings", lambda *a, **kw: {"commit": "old"})
    monkeypatch.setattr("lookwhere.dense_ownership_run.confirmed", lambda p: ({"commit": "new"}, {}))
    with pytest.raises(ValueError, match="independent B1"):
        bind_single(tmp_path, source, {}, 42, "old", False)


def test_inactive_cap_cannot_change_full_mask():
    n = 259
    sites = np.repeat(panel(8)[None], n, axis=0)
    keys = [str(j) for j in range(n)]
    masks = np.full((n, 8), "a", dtype="U64")
    ref = dict(panel=sites, masks=np.full((n, 12), "a", dtype="U64"),
               counts=np.ones((n, 12, 2, 150), dtype=np.int64))
    data = {name: dict(ids=np.array(keys), sites=sites, counts=np.ones((n, 8, 2, 150), dtype=int))
            for name in ("shared", "dense")}
    b.verify_cells(data, masks, dict(ids=keys), ref, "single")
    masks[0, 2] = "b"
    with pytest.raises(ValueError, match="inactive"):
        b.verify_cells(data, masks, dict(ids=keys), ref, "single")


def test_small_native_dtype_does_not_wrap_new_sites():
    original = np.array([i*37+j for i in (0, 2, 4, 6) for j in range(0, 37, 2)][:72], dtype=np.uint8)
    for arm in ("cap8", "gap8"):
        expected = replace(original.astype(np.int64), 4, arm, "a", 42)
        assert int(expected.max()) > 255
        np.testing.assert_array_equal(replace(original, 4, arm, "a", 42), expected)


def test_shared_scene_draws_are_invariant_to_seed_order():
    rows = np.zeros((21, 8, 2, 1), dtype=np.int64)
    rows[:, :, 1] = 32
    rows[:, :, 0, 0] = np.arange(21)[:, None]
    ids = np.asarray([str(j//2) for j in range(len(rows))])
    order = np.random.default_rng(0).permutation(len(rows))

    def score(i):
        return paired(rows[i], ids[i], cells=b.METHODS, differences=stats.contrasts,
                      draws=37, canonical=True)

    a = score(order)
    assert a == score(np.arange(len(rows)))
    assert a["delta_pp"]["interaction"] == [0., 0., 0.]


def test_conjunction_needs_both_seeds_and_matched_scenes():
    results = {k: dict(scene_order="one", checks=dict(all_pass=True)) for k in ("42", "43")}
    assert stats.conclusion(results)
    results["42"]["checks"]["all_pass"] = False
    assert not stats.conclusion(results)
    results["43"]["scene_order"] = "two"
    with pytest.raises(ValueError):
        stats.conclusion(results)


@pytest.mark.parametrize("preflight", [True, False])
@pytest.mark.parametrize("field", ["preflight", "seed", "role", "commit"])
def test_mismatched_single_identity(monkeypatch, tmp_path, preflight, field):
    keys = [str(j) for j in range(2019)]
    source = dict(ids=keys, scenes={k: f"s{k}" for k in keys})
    expected = dict(preflight=preflight, seed=43, role="single", commit="1"*40)
    altered = dict(expected, **{field: dict(preflight=not preflight, seed=42, role="score", commit="2"*40)[field]})
    monkeypatch.setattr("lookwhere.dense_ownership_run.settings", lambda *a, **kw: expected)
    monkeypatch.setattr("lookwhere.dense_ownership_run.confirmed", lambda p: (altered, {}))
    with pytest.raises(ValueError, match="independent B1"):
        bind_single(tmp_path, source, {}, 43, expected["commit"], preflight)


def test_partial_chunk_and_nonbinding_calls_share_the_same_geometry():
    rows = np.stack([panel(j % 9) for j in range(65)])
    b.audit_panel(rows, list(range(65)), 42)
    rows[-1, 5, [65, 66]] = rows[-1, 5, [66, 65]]
    with pytest.raises(ValueError, match="order"):
        b.audit_panel(rows, list(range(65)), 42)


def test_duplicate_capture_labels_are_rejected(tmp_path):
    from lookwhere.dense_ownership_run import profile_receipt

    with pytest.raises(ValueError, match="distinct"):
        profile_receipt(tmp_path, ["soft_gap8"] * 4)


def test_inclusive_retention_and_strict_external_thresholds():
    quality = {f"soft_cap8-{key}": [1., .51, 1.2] for key in b.METHODS}
    quality["soft_cap8-soft_gap8"] = [0., -.50, .1]
    recall = {"soft_cap8-soft_gap8": [.2, .01, .4], "soft_cap8-soft_native": [-.2, -.5, .1]}
    study = dict(
        score=dict(shared=dict(delta_pp=quality),
                   components={k: dict(any_hit=dict(delta_pp=recall)) for k in ("eligible", "crowded")}),
        repeat={k: dict(sites=0, stamps=0, counts=0) for k in b.METHODS},
    )
    for role in ("same", "rotate"):
        study[role] = dict(exact=True, latency={f"soft_cap8-{m}": dict(screen=True) for m in stats.EXTERNAL})
    assert stats.decide(study)["all_pass"]
    quality["soft_cap8-grid"][1] = .50
    assert not stats.decide(study)["all_pass"]
    recall["soft_cap8-soft_gap8"][1] = 0
    assert not stats.decide(study)["crowded_recovery"]
    del study["repeat"]["random_d2"]
    assert not stats.decide(study)["b1_exact"]


@pytest.mark.parametrize("fault", [
    None, "reverse42", "reverse43", "overlap", "touching", "wrong_seed", "tamper", "missing",
])
def test_border_chronology_is_bound_to_measured_blocks(tmp_path, fault):
    from hashlib import sha256
    from types import SimpleNamespace

    order = ["same42", "rotate42", "rotate43", "same43"]
    windows = [(100 * i, 100 * i + 90) for i in range(4)]
    if fault == "reverse42":
        windows[:2] = windows[:2][::-1]
    if fault == "reverse43":
        windows[2:] = windows[2:][::-1]
    if fault == "overlap":
        windows[2] = (185, 290)
    if fault == "touching":
        windows[2] = (190, 290)
    if fault == "wrong_seed":
        windows = windows[2:] + windows[:2]
    args = SimpleNamespace()
    seeds = {"42": {}, "43": {}}
    for name, (begin, end) in zip(order, windows, strict=True):
        folder = tmp_path / name
        folder.mkdir()
        setattr(args, name, folder)
        hashes = [None] * 32
        for idx in (0, 31):
            path = folder / f"block-{idx}.npz"
            np.savez(path, begin_ns=begin, end_ns=end)
            hashes[idx] = sha256(path.read_bytes()).hexdigest()
        seeds[name[-2:]][name[:-2]] = {"blocks": hashes}
    if fault == "tamper":
        (args.same43 / "block-31.npz").write_bytes(b"modified")
    if fault == "missing":
        seeds["42"]["rotate"]["blocks"].pop()
    if fault is None:
        from copy import deepcopy
        before = deepcopy(seeds)
        stats.verify_chronology(args, seeds)
        assert seeds == before
    else:
        message = {"tamper": "block changed", "missing": "32 timing blocks"}.get(fault, "out-of-order")
        with pytest.raises(ValueError, match=message):
            stats.verify_chronology(args, seeds)
