"""Synthetic score-only ranking and independent per-slot D2 walks."""

import json

import numpy as np
import pytest

from choice_rank import compute, summarize
from signal_action import evaluate


BASE = np.array([37*y+x for y in range(0, 37, 4) for x in range(0, 37, 4)][:72])


def _walk(scores, prefix=()):
    available = np.ones((37, 37), bool)
    picks = []
    for t in range(72):
        ids = np.flatnonzero(available)
        site = int(prefix[t]) if t < len(prefix) else ids[scores[t//18, ids].argmax()]
        y, x = divmod(site, 37)
        assert available[y, x]
        available[max(0, y-1):y+2, max(0, x-1):x+2] = False
        picks.append(site)
    return np.array(picks)


def _panel(steps):
    steps = np.asarray(steps, dtype=np.int64)
    orig = np.tile(BASE, (len(steps), 1))
    x = orig[np.arange(len(steps)), steps]
    d = dict(step=steps, orig=orig, alt=x + np.where(x%37 == 36, -1, 1),
             prefer=steps%2 == 0, crowd=steps%3 == 0)
    return d, np.zeros((len(steps), 4, 1369), np.float32)


def _mixed():
    d, s = _panel([1]*8)
    d["orig"][:, :2] = [4, 0]
    d["alt"][:] = 1
    d["prefer"][:] = [True, True, False, False, True, False, True, False]
    d["crowd"][:] = np.arange(8) < 4
    for v, order in zip(s, ([4, 1, 0], [4, 0, 1], [4, 8, 0, 1], [4, 8, 1, 0],
                            [1, 0, 4], [0, 1, 4], [2, 1, 0, 4], [37, 0, 1, 4]), strict=True):
        v[0, order] = np.arange(len(order), 0, -1)
    return d, s, np.stack([_walk(v) for v in s])


def _rank(scores, prefix, x, y):
    # Independent scalar reference. Keep all eligible cells, including sites
    # that would suppress each other if actually picked on future turns.
    def blocks(a, b):
        return abs(a//37 - b//37) <= 1 and abs(a%37 - b%37) <= 1

    forbidden = set()
    for p in prefix:
        r, c = divmod(int(p), 37)
        for i in range(max(0, r-1), min(37, r+2)):
            for j in range(max(0, c-1), min(37, c+2)):
                forbidden.add(37*i+j)
    ids = sorted(set(range(1369)) - forbidden, key=lambda j: (-float(scores[j]), j))
    ranks = [ids.index(v)+1 if v in ids else 0 for v in (x, y)]
    first = [next((j for j, p in enumerate(prefix) if blocks(p, v)), -1) for v in (x, y)]
    return ranks, first


def test_ranks_and_forces_at_quota_boundaries_against_independent_oracle():
    steps = [0, 1, 17, 18, 35, 36, 53, 54, 70, 71]
    d, s = _panel(steps*2)
    rng = np.random.default_rng(55)
    s[:] = rng.integers(-3, 4, s.shape)
    for i, t in enumerate(steps):
        # Guarantee access late in each quota on half the panel.
        s[i][:, BASE[:t]] = np.arange(100, 100-t, -1)
    a = np.stack([_walk(v) for v in s])
    for v in (*d.values(), a, s):
        v.flags.writeable = False
    out = compute(d, s, a)
    assert set(out) == {"rank", "oldrank", "first", "pref", "forced"}
    for name, x in out.items():
        shape = (2, 72) if name == "forced" else () if name == "pref" else (2,)
        assert x.dtype.kind == "i" and x.shape == (len(a), *shape)
    for i, t in enumerate(d["step"]):
        orig = d["orig"][i]
        x, y = orig[t], d["alt"][i]
        owner = s[i, t//18]
        old, _ = _rank(owner, orig[:t], x, y)
        rank, first = _rank(owner, a[i, :t], x, y)
        assert out["rank"][i].tolist() == rank
        assert out["oldrank"][i].tolist() == old
        assert out["first"][i].tolist() == first
        assert out["pref"][i] == int(owner[y] > owner[x]) - int(owner[y] < owner[x])
        if all(rank):
            for j, site in enumerate((x, y)):
                expected = _walk(s[i], [*a[i, :t], site])
                assert np.array_equal(out["forced"][i, j], expected)
        else:
            assert (out["forced"][i] == -1).all()
    assert (out["forced"][:len(steps)] >= 0).all()
    json.dumps(summarize(d, a, out), allow_nan=False)


def test_blocking_third_winners_membership_and_transition_accounting():
    d, s, a = _mixed()
    out = compute(d, s, a)
    assert out["rank"].tolist() == [[2, 1], [1, 2], [2, 3], [3, 2], [0, 0], [0, 0], [1, 0], [0, 0]]
    assert out["first"].tolist() == [[-1, -1]]*4 + [[0, 0], [0, 0], [-1, 0], [0, 0]]
    assert (out["forced"][4:] == -1).all()
    summary = summarize(d, a, out)
    assert json.loads(json.dumps(summary, allow_nan=False)) == summary
    assert set(summary) == {"all", "crowd"}
    full, crowd = summary["all"], summary["crowd"]
    assert full["n"] == 8 and crowd["n"] == 4
    assert full["old"]["eligible"]["both"] == 8
    assert full["trained"]["eligible"] == dict(both=4, preferred_only=0, rival_only=1, neither=3)
    assert full["membership"]["preferred"] == dict(earlier=2, at_step=1, later=1, anywhere=4, nowhere=4)
    assert (full["membership"]["pair_at_step"], full["membership"]["pair_anywhere"]) == (3, 7)
    assert full["blockers"]["y"] == dict(n=8, blocked=4, prior_self=1, prior_rival=1,
                                          prior_other=3, prior_third=2, earlier_owner=0, same_owner=4)
    assert full["blockers"]["y_when_higher"]["blocked"] == 2
    assert full["blockers"]["preferred"]["prior_self"] == 2
    for key, n, blocked, old_first in (("y_when_higher", 4, 2, 2), ("preferred_when_correct", 6, 4, 3)):
        assert full["old"][key]["rank_1"] == old_first
        assert full["trained"][key] == dict(blocked=blocked, rank_1=1, rank_2=1,
                                             rank_3_5=0, rank_6_18=0, rank_gt_18=0)
        assert sum(full["trained"][key].values()) == full["blockers"][key]["n"] == n
        assert full["trained"][key]["blocked"] == full["blockers"][key]["blocked"]
    for name in ("x", "y", "preferred", "rival"):
        table = np.asarray(full["transitions"][name])
        for prefix, axis in (("old", 1), ("trained", 0)):
            b = full[prefix][name]
            assert table.sum(axis).tolist() == [b["rank_1"], 8-b["rank_1"]-b["blocked"], b["blocked"]]
    both = full["trained"]["both"]
    assert both == crowd["trained"]["both"]
    for key in ("preferred_first", "lost_to_rival", "ahead_lost_to_third", "behind_lost_to_third"):
        assert both[key] == 1
    assert both["preferred_ahead"] == dict(n=4, q1=.75, median=1., q3=1.25, iqr=.5)
    assert both["preferred_third_ahead"] == dict(n=4, q1=0., median=.5, q3=1., iqr=1.)
    assert both["ahead_of_both"]["median"] == .5
    trans = full["transitions"]
    assert trans["preferred"] == [[1, 0, 2], [0, 3, 2], [0, 0, 0]]
    assert trans["both"]["preferred"] == [[1, 0, 0], [0, 3, 0], [0, 0, 0]]
    assert trans["both"]["winner"] == [[1, 0, 0], [0, 1, 0], [0, 0, 2]]
    assert [trans[k] for k in ("kept", "lost", "gained", "neither")] == [1, 2, 0, 5]



def test_compare_against_synthetic_signal_action_counts():
    d, s, a = _mixed()
    orig = d["orig"]
    exchanged = orig.copy()
    exchanged[:, 1] = d["alt"]
    replay = exchanged.copy()
    replay[:, 2] += 37
    gain = np.where(d["prefer"], 1., -1.)
    p = dict(ok=np.ones(8, bool), robust=np.ones(8, bool), gain=np.column_stack((-gain, gain)),
             step=d["step"], sites=np.stack((orig, exchanged, replay), axis=1))
    action = evaluate(p, s, a, d["crowd"])
    summary = summarize(d, a, compute(d, s, a))
    for cohort, key in (("all", "robust"), ("crowd", "robust_crowded")):
        r, ref = summary[cohort], action[key]
        assert r["n"] == ref["n"]
        assert r["score"]["strict_correct"] == ref["score"]["match"]
        assert r["score"]["tie"] == ref["score"]["tie"]
        for k in ("anywhere", "at_step"):
            assert r["membership"]["preferred"][k] == ref[k]["match"]
            assert r["membership"]["rival"][k] == ref[k]["mismatch"]
        both = r["trained"]["both"]
        assert both["n"] == ref["reachable"]["both"]
        for k, target in (("strict_correct", "score_match"), ("tie", "score_tie"),
                          ("pair_first", "pair"), ("preferred_first", "match"),
                          ("lost_to_rival", "mismatch"), ("strict_first", "strict_match"),
                          ("tie_first", "tie_match")):
            assert both[k] == ref["decision"][target]
        assert both["ahead_lost_to_third"] + both["behind_lost_to_third"] == ref["decision"]["other"]


def test_macro_and_paired_accuracy_signed_zero_fp32_neighbors_and_no_crowds():
    d, s = _panel([0]*4)
    d["prefer"][:] = [False, False, False, True]
    d["crowd"][:] = False
    hi = np.finfo(np.float32).max
    s[0, 0, :2] = [hi, -hi]
    s[1, 0, :2] = [np.nextafter(np.float32(1), np.float32(2)), 1]
    s[2, 0, 0] = -0.
    s[3, 0, 1] = 1.
    a = np.stack([_walk(v) for v in s])
    with np.errstate(over="raise"):
        out = compute(d, s, a)
    assert out["pref"].tolist() == [-1, -1, 0, 1]
    result = summarize(d, a, out)
    json.dumps(result, allow_nan=False)
    score = result["all"]["score"]
    assert score["prefer_x"]["n"] == 3 and score["prefer_y"]["n"] == 1
    assert score["strict_correct"] == score["always_x_correct"] == 3
    assert score["tie"] == score["prefer_x"]["tie"] == 1
    assert score["paired"] == dict(both_correct=2, score_only=1, always_x_only=1, neither_correct=0)
    assert score["strict_minus_always_x_pp"] == 0 and score["half_minus_always_x_pp"] == 12.5
    assert score["macro_half_tie_pct"] == pytest.approx(50*(2.5/3+1))
    assert score["macro_minus_always_x_pp"] == pytest.approx(50*2.5/3)
    empty = result["crowd"]
    assert empty["n"] == 0 and empty["score"]["strict_pct"] is None
    assert empty["score"]["macro_half_tie_pct"] is None
    assert empty["trained"]["both"]["preferred_ahead"]["iqr"] is None
    assert empty["transitions"]["both"]["winner"] == [[0]*3]*3


def test_tie_goes_to_lower_y_and_forced_pick_releases_next_site():
    d, s = _panel([0, 0])
    d["orig"][0, 0], d["alt"][0] = 1, 0
    s[1, 0, [1, 2, 0]] = [5, 4, 3]
    a = np.stack([_walk(v) for v in s])
    t = compute(d, s, a)
    assert t["pref"].tolist() == [0, 1]
    assert t["rank"].tolist() == [[2, 1], [3, 1]]
    assert 2 not in a[1] and t["forced"][1, 0, :2].tolist() == [0, 2]
    cohort = summarize(d, a, t)["all"]
    assert cohort["trained"]["both"]["tie_first"] == 1
    assert cohort["score"]["prefer_x"]["half_tie_pct"] is None
    assert cohort["score"]["macro_half_tie_pct"] is None


def test_all_bands_use_absolute_eligible_ranks_without_quota_cutoff():
    ranks = [1, 2, 3, 5, 6, 18, 19, 1368]
    d, s = _panel([0]*len(ranks))
    for i, r in enumerate(ranks):
        s[i, 0, 1] = 1.
        s[i, 0, 2:r+1] = 2.
    a = np.stack([_walk(v) for v in s])
    t = compute(d, s, a)
    assert t["rank"][:, 1].tolist() == ranks
    assert t["rank"][-1, 0] == 1369
    r = summarize(d, a, t)["all"]
    assert r["old"] == r["trained"]
    assert r["trained"]["preferred"] == dict(blocked=0, rank_1=1, rank_2=1,
                                             rank_3_5=2, rank_6_18=2, rank_gt_18=2)
    assert r["trained"]["both"]["strict_ahead_lost_to_third"] == 7


def test_first_blocker_across_owners_and_empty_both_support():
    d, s = _panel([18])
    d["orig"][0, [0, 18]] = d["orig"][0, [18, 0]]
    d["alt"][0] = 1
    s[0, 0, [2, 37]] = [4, 3]
    s[0, 1, [0, 1]] = [6, 4]
    a = _walk(s[0])[None]
    t = compute(d, s, a)
    assert t["first"].tolist() == [[1, 0]]
    assert t["pref"].tolist() == [-1]
    assert (t["forced"] == -1).all()
    r = summarize(d, a, t)["all"]
    assert r["blockers"]["x"]["earlier_owner"] == r["blockers"]["y"]["earlier_owner"] == 1
    assert r["trained"]["both"]["n"] == r["transitions"]["both"]["n"] == 0
    assert r["trained"]["both"]["ahead_of_both"]["median"] is None
    json.dumps(r, allow_nan=False)


def test_changing_prefix_can_promote_the_preferred_site_past_third_sites():
    d, s = _panel([1])
    d["orig"][0, :2] = [4, 0]
    d["alt"][:] = 1
    d["prefer"][:] = True
    s[0, 0, [9, 8, 1, 0]] = [4, 3, 2, 1]
    a = _walk(s[0])[None]
    t = compute(d, s, a)
    assert t["oldrank"].tolist() == [[4, 3]] and t["rank"].tolist() == [[2, 1]]
    r = summarize(d, a, t)["all"]
    assert r["transitions"]["both"]["gained"] == 1
    assert r["transitions"]["winner"][2][0] == 1
    assert r["old"]["both"]["ahead_of_both"]["median"] == 2


@pytest.mark.parametrize("error", ["step", "alt", "crowd", "prefer", "conflict", "duplicate", "range",
                                    "drift", "nan", "inf", "fp64", "shape", "masked"])
def test_reject_invalid_input_or_inconsistent_stored_suffix(error):
    d, s = _panel([0])
    a = _walk(s[0])[None]
    if error == "step":
        d["step"][0] = 72
    elif error == "alt":
        d["alt"][0] = 36
    elif error in ("crowd", "prefer"):
        d[error] = d[error].astype(int)
    elif error == "conflict":
        d["orig"][0, 1] = 2  # Valid original, invalid direct-exchange suffix.
    elif error == "duplicate":
        a[0, 1] = a[0, 0]
    elif error == "range":
        a[0, 0] = 1369
    elif error == "drift":
        a[0, -2:] = a[0, -2:][::-1]
    elif error in ("nan", "inf"):
        s[0, -1, -1] = float(error)
    elif error == "fp64":
        s = s.astype(np.float64)
    elif error == "shape":
        s = s[:, :3]
    elif error == "masked":
        s = np.ma.array(s)
    with pytest.raises(ValueError):
        compute(d, s, a)


@pytest.mark.parametrize("field, index, value", [
    ("rank", (0, 1), 2), ("first", (4, 1), -1), ("oldrank", (1, 0), 0),
    ("oldrank", (2, 1), 6), ("pref", (0,), -1), ("forced", (4, 1, 0), 0),
    ("forced", (0, 1, 2), -1), ("forced", (0, 0, 1), 1),
])
def test_reject_inconsistent_private_table(field, index, value):
    d, s, a = _mixed()
    t = compute(d, s, a)
    t[field][index] = value
    with pytest.raises(ValueError):
        summarize(d, a, t)
