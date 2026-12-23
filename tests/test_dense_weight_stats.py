"""Synthetic scene panels and decision boundaries for PR #56."""

import json
from math import inf, nextafter

import numpy as np
import pytest

from lookwhere import dense_weight_stats as stats
from lookwhere.dense_credit_stats import paired


TRAINED = ("control", "exchange1", "replay1", "uniform_exchange", "uniform_replay",
           "flip_exchange", "flip_replay")
REFS = ("frozen", "lookwhere", "grid")
METRICS = ("miou", "pixel_accuracy", "crowded_recall", "small_recall")
N = 2019
SCENES = [f"scene-{i % 2010}" for i in range(N)]
# One linked scene spans the crowded threshold. Many scenes have no targets.
SCENES[810], SCENES[2010] = SCENES[2010], SCENES[810]


@pytest.fixture(scope="module")
def arms():
    rng = np.random.default_rng(56)
    pixels = 488_668_796 // N + (np.arange(N) < 488_668_796 % N)
    targets = np.repeat([11, 10, 4, 3, 2, 1, 0], [389, 421, 488, 58, 1, 1, 661])
    result = {}
    for name in (*TRAINED, *REFS):
        errors = rng.integers(1, 100_000, size=N)
        correct = pixels - errors
        intersection = np.zeros((N, 150), dtype=np.int32)
        union = np.zeros_like(intersection)
        intersection[:, 0] = correct
        union[:, 0], union[:, 1] = pixels, errors
        # Class 1 is prediction-only. Class 2 is present in just one scene.
        for x in (intersection, union):
            x[0, 0] -= 9
            x[0, 2] = 9
        result[name] = dict(intersection=intersection, union=union, correct=correct, pixels=pixels,
                            targets=targets, hits=rng.integers(0, targets + 1))
    return result


def _direct(arm, rows):
    inter, union = (arm[k][rows, :3].sum(0) for k in ("intersection", "union"))
    keep = union != 0
    miou = (inter[keep] / union[keep]).mean()
    pixels = arm["correct"][rows].sum() / arm["pixels"][rows].sum()
    hits, targets = arm["hits"][rows], arm["targets"][rows]
    recall = [hits[targets >= k].sum() / targets[targets >= k].sum() for k in (6, 3)]
    return 100 * np.array([miou, pixels, *recall])


def test_all_pairs_and_interaction_against_explicit_scene_resampling(arms):
    draws = 137  # Span more than one matrix-product chunk.
    output = stats.compare(arms, SCENES, draws=draws)
    pairs = {f"{a}-{b}" for i, a in enumerate(TRAINED) for b in (*TRAINED[:i], *REFS)}
    assert len(pairs) == 42 and set(output) == {"interaction", *pairs}
    assert json.loads(json.dumps(output, allow_nan=False)) == output
    groups = {}
    for i, label in enumerate(SCENES):
        groups.setdefault(label, []).append(i)
    members = [groups[k] for k in sorted(groups)]
    rng = np.random.Generator(np.random.PCG64(42))
    rows = [np.arange(N)]
    for sample in rng.integers(2010, size=(draws, 2010)):
        rows.append(np.array([i for j in sample for i in members[j]]))
    scores = {name: np.stack([_direct(arm, ix) for ix in rows]) for name, arm in arms.items()}
    for name, table in output.items():
        if name == "interaction":
            a = scores["flip_replay"] - scores["flip_exchange"]
            b = scores["uniform_replay"] - scores["uniform_exchange"]
        else:
            a, b = (scores[k] for k in name.split("-"))
        diff = a - b
        intervals = np.quantile(diff[1:], [.025, .975, .00625, .99375], axis=0)
        assert set(table) == set(METRICS)
        for j, metric in enumerate(METRICS):
            lo, hi, adj_lo, adj_hi = intervals[:, j]
            expected = dict(a=a[0, j], b=b[0, j], delta=diff[0, j], low=lo, high=hi,
                            adj_low=adj_lo, adj_high=adj_hi)
            assert table[metric] == pytest.approx(expected, abs=1e-12)


def test_equal_pairs_cancel_and_pr54_full_weight_nominal_intervals_match(arms):
    same = dict(arms, flip_replay=arms["uniform_replay"], flip_exchange=arms["uniform_exchange"])
    output = stats.compare(same, SCENES, draws=23)
    old = paired(arms["replay1"], arms["exchange1"], SCENES, draws=23)
    for metric in METRICS:
        row = output["interaction"][metric]
        assert row["a"] == row["b"]
        assert all(row[k] == 0 for k in ("delta", "low", "high", "adj_low", "adj_high"))
        for k in ("a", "b", "delta", "low", "high"):
            assert output["replay1-exchange1"][metric][k] == old[metric][k]
    ix = np.random.default_rng(9).permutation(N)
    shuffled = {k: {f: v[ix] for f, v in a.items()} for k, a in reversed(same.items())}
    assert stats.compare(shuffled, np.array(SCENES)[ix], draws=23) == output


def test_pair_specific_gain_does_not_rescue_a_tie_with_uniform_replay(arms):
    ref = arms["control"]
    counts = ref["intersection"].copy()
    counts[:, 0] += ref["pixels"] - ref["correct"]
    perfect = dict(ref, intersection=counts, union=counts, correct=ref["pixels"], hits=ref["targets"])
    good = dict(arms, flip_replay=perfect, flip_exchange=ref, uniform_exchange=ref, uniform_replay=ref)
    tied = dict(good, uniform_replay=perfect, uniform_exchange=perfect)
    out = stats.decision({42: stats.compare(good, SCENES, draws=7),
                          43: stats.compare(tied, SCENES, draws=7)})
    assert out["by_seed"][42]["pass"] is True and out["pass"] is False
    assert {k for k, v in out["by_seed"][43].items() if not v} == {"pass", "miou_vs_uniform"}


def test_all_arms_must_share_the_registered_population(arms):
    for k in arms:
        displaced = {field: values[::-1] for field, values in arms[k].items()}
        with pytest.raises(ValueError, match="Unpaired"):
            stats.compare({**arms, k: displaced}, SCENES, draws=2)
    missing = dict(arms)
    del missing["replay1"]
    for invalid in (missing, dict(arms, live_replay=arms["flip_replay"])):
        with pytest.raises(ValueError, match="seven"):
            stats.compare(invalid, SCENES, draws=2)
    shifted = arms["frozen"]["targets"].copy()
    shifted[0] += 1
    with pytest.raises(ValueError, match="population"):
        stats.compare(dict(arms, frozen=dict(arms["frozen"], targets=shifted)), SCENES, draws=2)
    with pytest.raises(ValueError, match="scenes"):
        stats.compare(arms, SCENES[:-1] + ["extra"], draws=2)
    for draws in (True, 1.5, 0):
        with pytest.raises(ValueError, match="draws"):
            stats.compare(arms, SCENES, draws=draws)


def _boundary():
    tiny = nextafter(0., 1.)
    return {
        "interaction": dict(miou=dict(adj_low=tiny, low=.1)),
        "flip_replay-flip_exchange": dict(miou=dict(delta=.50, adj_low=tiny, low=.2),
                                          crowded_recall=dict(low=-.5, adj_low=-.8)),
        "flip_replay-control": dict(miou=dict(delta=tiny, low=-.3), crowded_recall=dict(low=-.5, adj_low=-.9)),
        "flip_replay-uniform_replay": dict(miou=dict(delta=tiny, adj_low=-1.)),
        "replay1-exchange1": dict(miou=dict(delta=-2., adj_low=-3.)),
    }


def test_inclusive_floors_and_strictly_positive_endpoints():
    result = stats.decision({42: _boundary(), 43: _boundary()})
    assert result["pass"] is True
    for flags in result["by_seed"].values():
        assert len(flags) == 8 and all(v is True for v in flags.values())


@pytest.mark.parametrize("seed,other", [(42, 43), (43, 42)])
@pytest.mark.parametrize("contrast,metric,field,value,flag", [
    ("interaction", "miou", "adj_low", 0., "interaction_adj_low"),
    ("flip_replay-flip_exchange", "miou", "adj_low", 0., "miou_adj_low"),
    ("flip_replay-flip_exchange", "miou", "delta", nextafter(.5, 0.), "miou_gain"),
    ("flip_replay-control", "miou", "delta", 0., "miou_vs_control"),
    ("flip_replay-uniform_replay", "miou", "delta", 0., "miou_vs_uniform"),
    ("flip_replay-flip_exchange", "crowded_recall", "low", nextafter(-.5, -inf), "crowded_vs_exchange"),
    ("flip_replay-control", "crowded_recall", "low", nextafter(-.5, -inf), "crowded_vs_control"),
])
def test_each_gate_is_necessary_per_seed(seed, other, contrast, metric, field, value, flag):
    panels = {42: _boundary(), 43: _boundary()}
    panels[seed][contrast][metric][field] = value
    result = stats.decision(panels)
    assert result["pass"] is False and result["by_seed"][other]["pass"] is True
    assert {k for k, v in result["by_seed"][seed].items() if not v} == {"pass", flag}


def test_reject_bad_endpoints_and_missing_seeds():
    for keys in ((43,), ("42", "43"), (42., 43), (42, 43, 44)):
        with pytest.raises(ValueError, match="seeds"):
            stats.decision({s: _boundary() for s in keys})
    panel = _boundary()
    for value in (True, inf, float("nan"), "1", 201):
        panel["interaction"]["miou"]["adj_low"] = value
        with pytest.raises(ValueError, match="adj_low"):
            stats.decision({42: panel, 43: _boundary()})
    panel = _boundary()
    del panel["flip_replay-uniform_replay"]
    with pytest.raises(ValueError, match="Missing"):
        stats.decision({42: _boundary(), 43: panel})


@pytest.mark.parametrize("seed,n", [(42, 147), (43, 157)])
def test_mechanism_uses_three_separate_pairs_and_a_single_fixed_panel(seed, n):
    signs = np.zeros(N, dtype=np.int8)
    positions = np.r_[:n-1, 2011]
    signs[positions] = np.where(np.arange(n) % 2, 1, -1)
    even = np.arange(0, 37, 2)
    grid = (37 * even[:, None] + even).ravel()
    scales = (0., .25, -.25, .125, .875, -.75, .25)
    arms = {k: dict(signs=signs.copy(), margins=signs * scale, sites=np.tile(grid[:72], (N, 1)))
            for k, scale in zip(TRAINED, scales, strict=True)}
    arms["flip_replay"]["sites"][[1, 2011, 900], 0] = grid[75]
    result = stats.mechanism(arms, SCENES, seed, draws=7)
    assert set(result["arms"]) == set(TRAINED)
    assert result["confirmed"] == n and result["confirmed_scenes"] == n-1
    assert result["arms"]["control"]["margin_ties"] == n
    expected = {"replay1_vs_exchange1": (-100., -.5),
                "uniform_replay_vs_uniform_exchange": (0., .75),
                "flip_replay_vs_flip_exchange": (100., 1.)}
    assert result["contrasts"].keys() == expected.keys()
    for name, (agreement, margin) in expected.items():
        pair = result["contrasts"][name]
        for metric, value in (("agreement_pp", agreement), ("signed_margin", margin)):
            assert pair[metric] == dict(delta=value, low=value, high=value)
        changed = name.startswith("flip_")
        assert pair["sites"]["changed_sets"] == (3 if changed else 0)
        assert pair["sites_confirmed"]["denominator"] == n
        assert pair["sites_confirmed"]["changed_sets"] == (2 if changed else 0)
    with_refs = dict(arms, grid={}, lookwhere={}, frozen={})
    assert stats.mechanism(with_refs, SCENES, seed, draws=7) == result
    with pytest.raises(ValueError, match="seven"):
        stats.mechanism(dict(arms, replay={}), SCENES, seed, draws=7)
    for k in ("exchange1", "uniform_replay", "flip_exchange"):
        bad = signs.copy()
        bad[:2] *= -1
        with pytest.raises(ValueError, match="Unpaired"):
            stats.mechanism({**arms, k: dict(arms[k], signs=bad)}, SCENES, seed, draws=7)
