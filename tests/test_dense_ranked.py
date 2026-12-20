"""Score-aware controls, evidence binding, matched populations and latency balance."""

from collections import Counter
from hashlib import blake2b, sha256
import json

import numpy as np
import pytest

from lookwhere import dense_border as border
from lookwhere import dense_rank_fill as rank
from lookwhere import dense_ranked as replay
from lookwhere import dense_ranked_stats as stats
from lookwhere.dense_audit import digest
from lookwhere.dense_hybrid import N, native, replace, vacancies
from lookwhere.dense_ownership import ROLES, session
from lookwhere.dense_ownership_stats import align, paired


def example(seed=42, *, tied=False):
    rng = np.random.default_rng(seed)
    raw = rng.normal(size=(5, N)).astype(np.float32)
    if tied:
        raw = np.round(raw, 0)
    known = []
    for values in (raw[:4], raw[4:]):
        original = native(values)
        known.extend(replace(original, len(values), m, "image", seed)
                     for m in ("native", "gap8", "cap8"))
    controls = np.stack(known + [known[0], known[3]])
    maps = raw[None, :4], raw[None, 4:]
    out = replay.panel(controls[None], maps, ["image"], seed, np.array([True]))
    return raw, out[0]


@pytest.mark.parametrize("maps", [1, 4])
@pytest.mark.parametrize("allowance", range(9))
def test_constant_score_matches_cap_on_each_allowance(maps, allowance):
    slots = vacancies(maps, 8)
    cells = np.empty(72, dtype=np.int64)
    cells[np.delete(np.arange(72), slots)] = [
        (3 + 4*x) + (3 + 4*y)*37 for x in range(8) for y in range(8)
    ]
    cells[slots] = [4*i + (0 if i < allowance else 34*37 + 1) for i in range(8)]
    expected = replace(cells, maps, "cap8", "a", 42)
    scores = np.ones((maps, N), dtype=np.float32)
    for arm in rank.ARMS:
        np.testing.assert_array_equal(rank.fill(cells, scores, arm, "a", 42), expected)


def test_rank_once_per_map_then_recompute_over_the_legal_subset():
    x = np.array([[2, 4, 2, 6, 4, 8], [7, 6, 5, 4, 3, 2]], np.float32)
    codes = rank._codes(x)
    assert rank._midrank2(codes[0]).tolist() == [1, 5, 1, 8, 5, 10]
    assert rank._midrank2(codes[0, [0, 3, 4, 1]]).tolist() == [0, 6, 3, 3]
    assert rank._midrank2(codes[1, :1]).tolist() == [0]
    assert rank._midrank2(codes[1]).tolist() == [10, 8, 6, 4, 2, 0]


@pytest.mark.parametrize("seed", (42, 43))
@pytest.mark.parametrize("tied", (True, False))
def test_rebuild_from_coordinates_and_direct_ranks(seed, tied):
    raw, layout = example(seed, tied=tied)
    replay.audit_panel(layout[None], ["image"], seed)
    ties = replay._audit_choices(layout, raw, "image", seed)
    assert ties.shape == (4, 8) and ties.max() <= 1
    for j, plane, first in replay.PAIRS:
        source = raw[plane].copy()
        transformed = source * np.arange(1, len(source)+1, dtype=np.float32)[:, None]
        slots = vacancies(len(source), 8)
        for offset, name in enumerate(rank.ARMS):
            chosen = rank.fill(layout[j], transformed, name, "image", seed)
            np.testing.assert_array_equal(chosen, layout[first+offset])
            assert (chosen[slots] != layout[j, slots]).all()
        if j == 0:
            source[1:] = 100
            # Changing maps 1-3 cannot change map 0's two choices.
            picked = rank.fill(layout[j], source, "rank8", "image", seed)
            np.testing.assert_array_equal(picked[slots[:2]], layout[first, slots[:2]])
    bad = layout.copy()
    bad[8, [16, 17]] = bad[8, [17, 16]]
    with pytest.raises(ValueError, match="ordering"):
        replay._audit_choices(bad, raw, "image", seed)
    with pytest.raises(ValueError):
        replay._audit_choices(layout, raw, "wrong", seed)


def test_joint_legal_ring_control_preserves_values_and_never_moves_exclusions():
    ids = np.arange(N)
    depth = border.depth(ids)
    values = np.stack([ids, ids * 2, ids[::-1], depth]).astype(np.float32)
    eligible = ids % 4 != 1
    key = blake2b(b"rank8-v1:42:q", digest_size=16).digest()
    expected = np.random.default_rng(int.from_bytes(key, "little")).permutation(N)
    priority = rank.priorities("q", 42)
    np.testing.assert_array_equal(priority, expected)
    assert not np.array_equal(priority, rank.priorities("q", 43))
    out = rank.ring_shuffle(values, eligible, priority)
    assert np.any(out != values)
    np.testing.assert_array_equal(out[:, ~eligible], values[:, ~eligible])
    np.testing.assert_array_equal(out[3], depth)
    for d in range(19):
        region = ids[(depth == d) & eligible]
        sources = sorted(region, key=lambda x: priority[x])
        np.testing.assert_array_equal(out[:, region], values[:, sources])
    assert np.array_equal(out[:, N//2], values[:, N//2])


@pytest.mark.parametrize("bad", [np.nan, -np.inf, np.inf])
def test_reject_nonfinite_or_implicit_precision(bad):
    scores, layout = example()
    with pytest.raises(ValueError):
        rank.fill(layout[0], scores[:4].astype(np.float16), "rank8", "x", 42)
    scores[0, 0] = bad
    with pytest.raises(ValueError):
        rank.fill(layout[0], scores[:4], "rank8", "x", 42)


@pytest.mark.parametrize("seed", (42, 43))
def test_profile_coverage_and_block_rotation(seed):
    names = replay.METHODS
    assert names[:8] == border.METHODS and len(names) == 12
    keys = [f"img-{x}" for x in range(1052)]
    scenes = dict(zip(keys, keys))
    sessions = [session(keys, scenes, seed, False, rotated, policies=names)
                for rotated in (False, True)]
    assert align(*sessions) == [(i+1) % 32 for i in range(32)]
    old = session(keys, scenes, seed, False, False, policies=border.METHODS)
    assert sessions[0]["warm"] == old["warm"]
    for a, b in zip(sessions[0]["blocks"], old["blocks"], strict=True):
        assert a["keys"] == b["keys"]
        for col in zip(*a["orders"], strict=True):
            assert set(Counter(col).values()) == {2, 3}
        transitions = Counter(pair for row in a["orders"] for pair in zip(row, row[1:]))
        assert len(transitions) == 132 and set(transitions.values()) == {2, 3}
    profiles = [replay.profiles(s, r) for s in (42, 43) for r in ROLES]
    for m in names:
        ranks = [p.index(m) for p in profiles if m in p]
        assert len(ranks) == len(set(ranks)) == (4 if m in profiles[0] else 2)


def test_padded_rows_do_not_request_or_store_invalid_maps():
    raw, layout = example()
    controls = np.stack([layout[:8]]*8)
    values = np.full((8, 5, N), np.nan, dtype=np.float32)
    values[:3] = raw
    keys = ["image"]*3 + [None]*5
    panel = replay.panel(controls, (values[:, :4], values[:, 4:]), keys, 42, np.arange(8) < 3)
    assert panel.shape == (8, 12, 72) and (panel[:3] == layout).all()
    rank.require_d2(panel)


def test_private_receipts_bind_true_shape_and_both_readouts(tmp_path):
    raw, layout = example()
    n = 259
    ids = [f"k{x}" for x in range(n)]
    ref = dict(panel=np.broadcast_to(layout[:8], (n, 8, 72)).copy(),
               masks=np.zeros((n, 8)), controls={k: np.zeros((n, 8, 2, 1)) for k in replay.READOUTS})
    stacks = np.repeat(raw[None], n, 0)
    panel = replay.panel(ref["panel"], (stacks[:, :4], stacks[:, 4:]), ids, 42, np.ones(n, bool))
    panels = {k: dict(ids=np.array(ids), sites=panel, counts=np.zeros((n, 12, 2, 1)))
              for k in replay.READOUTS}
    masks = np.zeros((n, 12))
    info = dict(selection_rule=rank.RULE, eval_count=n, seed=42)
    source = dict(ids=ids)
    for r in range(4):
        rows = np.arange(n) // 8 % 4 == r
        np.savez(tmp_path / f"maps-{r}.npz", ids=np.array(ids)[rows], rank=r, maps=stacks[rows],
                 identity=digest(info))

    def verify():
        return replay.verify_cells(tmp_path, panels, masks, source, ref, info)

    report = verify()
    assert json.loads(json.dumps(report)) == report
    assert len(report["map_shards"]) == 4 and set(report["ties_by_step"]) == set(replay.METHODS[-4:])
    masks[1, 0] = 1
    with pytest.raises(ValueError, match="historical"):
        verify()
    masks[1, 0] = 0
    panels["dense"]["counts"][2, 2, 0] = 1
    with pytest.raises(ValueError, match="historical"):
        verify()
    panels["dense"]["counts"][2, 2, 0] = 0
    info["seed"] = 43
    with pytest.raises(ValueError, match="receipt"):
        verify()
    info["seed"] = 42
    rows = np.arange(n) // 8 % 4 == 0
    for order, data, match in [(np.array(ids)[rows][::-1], stacks[rows], "receipt"),
                               (np.array(ids)[rows], stacks[rows, ::-1], "native")]:
        np.savez(tmp_path / "maps-0.npz", ids=order, rank=0, maps=data, identity=digest(info))
        with pytest.raises(ValueError, match=match):
            verify()


def test_recovery_identities_and_repeated_scene_intervals():
    # Native hits 0 and 1. Gap and cap sacrifice 1, adding 2.
    # The real intervention restores 1, adds 3 and loses 0.
    tracker = stats.Recovery(3)
    for i in (0, 1):
        a = np.zeros((12, 4), dtype=np.int64)
        a[[0, 3]] = [1, 1, 0, 0]
        a[[1, 2, 4, 5, 9, 11]] = [1, 0, 2, 0]
        a[[8, 10]] = [0, 1, 1, 1]
        tracker.record(i, a)
    result = tracker.summarize(np.array([True, True, False]), ["a", "b", "b"], draws=64)
    assert result["soft_rank8-soft_cap8"] == dict(
        restored=2, missed_native=2, other_gains=2, sacrificed=2, hits_before=4, hits_after=6,
        recovered_pct=[100.]*3, defined_draws=64)
    assert result["matched_sham8-matched_gap8"]["recovered_pct"] == [0.]*3


def test_ranked_statistics_and_interactions_share_draws():
    rows = np.ones((4, 12, 2, 1), dtype=np.int64) * 8
    rows[:, 8, 0, 0] = [8, 8, 6, 4]
    rows[:, 9, 0, 0] = [5, 4, 2, 1]
    rows[:, 10, 0, 0] = 6
    rows[:, 11, 0, 0] = 5
    groups = np.array(["b", "b", "a", "c"])

    def compare(ix):
        return paired(rows[ix], groups[ix], draws=512, cells=replay.METHODS, canonical=True,
                      differences=stats.contrasts, adjusted=stats.PRIMARY)

    report = compare(np.arange(4))
    assert report == compare([3, 1, 2, 0])
    assert set(report["adjusted_pp"]) == set(stats.PRIMARY)
    for key in stats.PRIMARY:
        est, lo, hi = report["delta_pp"][key]
        alt, low, high = report["adjusted_pp"][key]
        assert est == alt and low <= lo <= hi <= high
    assert report["delta_pp"]["interaction_sham8"][0] == pytest.approx(31.25)


def test_decision_checks_each_session_and_the_placement_control():
    delta = {k: [2., 1., 3.] for k in stats.contrasts(dict.fromkeys(replay.METHODS, 0))}
    m = dict(delta_pp=delta, adjusted_pp=delta)
    q = dict(shared=m, components={k: dict(any_hit=m) for k in ("eligible", "crowded")})

    def timing():
        return dict(exact=True, latency={k: dict(screen=True) for k in delta})

    study = dict(score=q, same=timing(), rotate=timing(),
                 repeat={k: dict(sites=0, stamps=0, counts=0) for k in replay.METHODS})
    assert stats.decide(study)["all_pass"]
    study["same"]["latency"]["soft_rank8-matched_rank8"]["screen"] = False
    assert not stats.decide(study)["all_pass"]
    study["same"] = timing()
    m["delta_pp"]["soft_rank8-soft_sham8"][1] = 0
    assert not stats.decide(study)["mechanism"] and not stats.decide(study)["all_pass"]


def test_ranked_metadata_lists_the_worker_but_never_user_paths(monkeypatch):
    from lookwhere.wandb_xprof import _launch_metadata

    monkeypatch.delenv("SOFTWHERE_MAKE_TARGET", raising=False)
    monkeypatch.setenv("SOFTWHERE_LAUNCHER", "tpu/run_dense_replay.sh")
    monkeypatch.setattr("sys.argv", ["dense_ownership_run.py", "--study", "ranked", "--role", "same",
                                     "--seed", "42", "--single-from", "private", "--preflight"])
    result = _launch_metadata()
    assert result["launch_command"] == "./tpu/run_dense_replay.sh ranked --preflight"
    assert "--study ranked --role same" in result["script_command"] and "private" not in str(result)


@pytest.mark.parametrize("seed,expected", [
    (42, "a0602abd63c99aa0487aba3c9fed17428fc3f1915f69cc6efc2bb93d5582c998"),
    (43, "5feaaedec76fd3b56b542d8fb3fed2c597784b17e8dc09038b7219306fca035b"),
])
def test_priority_encoding(seed, expected):
    assert sha256(rank.priorities("q", seed).astype("<i8").tobytes()).hexdigest() == expected
    raw = blake2b(f"rank8-v1:{seed}:α-北".encode("utf-8"), digest_size=16).digest()
    values = np.random.default_rng(int.from_bytes(raw, "little")).permutation(N)
    np.testing.assert_array_equal(rank.priorities("α-北", seed), values)


def test_recovery_ignores_only_draws_where_a_specific_denominator_is_missing():
    tracker = stats.Recovery(2)
    for i in range(2):
        hits = np.ones((12, 1), dtype=np.int64)
        hits[i+1] = 0
        tracker.record(i, hits)
    data = tracker.summarize(np.ones(2, dtype=bool), ["x", "y"], draws=128)
    for name in ("soft_rank8-soft_gap8", "soft_rank8-soft_cap8"):
        assert data[name]["recovered_pct"] == [100.]*3
        assert 0 < data[name]["defined_draws"] < 128
    assert data["matched_sham8-matched_cap8"]["recovered_pct"] is None


def test_anchor_and_native_exclusion_checks_are_independent_of_score_checks():
    _, original = example()
    for a, b in ((0, 1), (16, 17)):
        bad = original.copy()
        bad[8, [a, b]] = bad[0, [b, a]]
        with pytest.raises(ValueError):
            replay.audit_panel(bad[None], ["image"], 42)
