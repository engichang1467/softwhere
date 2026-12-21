"""Synthetic paired calibration panels. No model weights or private inputs."""

import json
from math import inf, nextafter

import numpy as np
import pytest

from lookwhere import dense_live_stats as live
from lookwhere.dense_credit_stats import paired


TRAINED = ("control", "exchange", "replay", "live_exchange", "live_replay")
ARMS = (*TRAINED, "frozen", "lookwhere", "grid")
PAIRS = (
    "live_replay-live_exchange", "replay-exchange", "live_replay-control", "live_exchange-control",
    "replay-control", "exchange-control", "live_replay-replay", "live_exchange-exchange",
    "live_replay-frozen", "replay-frozen", "control-frozen",
    "live_replay-lookwhere", "live_replay-grid", "replay-lookwhere", "replay-grid",
)
METRICS = ("miou", "pixel_accuracy", "crowded_recall", "small_recall")
N = 2019
SCENES = [f"scene-{i % 2010}" for i in range(N)]
# A linked scene includes both a crowded and a non-crowded image.
SCENES[810], SCENES[2010] = SCENES[2010], SCENES[810]


@pytest.fixture(scope="module")
def arms():
    rng = np.random.default_rng(55)
    pixels = 488_668_796 // N + (np.arange(N) < 488_668_796 % N)
    targets = np.repeat([11, 10, 4, 3, 2, 1, 0], [389, 421, 488, 58, 1, 1, 661])
    result = {}
    for name in ARMS:
        errors = rng.integers(1, 90_000, size=N)
        correct = pixels - errors
        intersection = np.zeros((N, 150), dtype=np.int32)
        union = np.zeros_like(intersection)
        intersection[:, 0] = correct
        union[:, 0], union[:, 1] = pixels, errors
        # Class 1 is prediction-only. Class 2 disappears in some scene draws.
        for counts in (intersection, union):
            counts[0, 0] -= 10
            counts[0, 2] = 10
        result[name] = dict(intersection=intersection, union=union, correct=correct, pixels=pixels,
                            hits=rng.integers(0, targets + 1), targets=targets)
    return result


def _direct(arm, rows):
    intersection, union = (arm[key][rows, :3].sum(0) for key in ("intersection", "union"))
    present = union > 0
    miou = (intersection[present] / union[present]).mean()
    accuracy = arm["correct"][rows].sum() / arm["pixels"][rows].sum()
    hits, targets = arm["hits"][rows], arm["targets"][rows]
    recalls = [hits[targets >= k].sum() / targets[targets >= k].sum() for k in (6, 3)]
    return np.array([miou, accuracy, *recalls]) * 100


def test_all_contrasts_against_expanded_scene_draws(arms):
    draws = 137  # Cross a chunk boundary.
    result = live.compare(arms, SCENES, draws=draws)
    assert set(result) == {"interaction", *PAIRS}
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    groups = {}
    for i, scene in enumerate(SCENES):
        groups.setdefault(scene, []).append(i)
    members = [groups[s] for s in sorted(groups)]
    rng = np.random.Generator(np.random.PCG64(42))
    rows = [np.arange(N)]
    for draw in rng.integers(2010, size=(draws, 2010)):
        rows.append(np.array([i for j in draw for i in members[j]]))
    scores = {name: np.stack([_direct(arm, ix) for ix in rows]) for name, arm in arms.items()}
    for name, table in result.items():
        if name == "interaction":
            a = scores["live_replay"] - scores["live_exchange"]
            b = scores["replay"] - scores["exchange"]
        else:
            a, b = (scores[k] for k in name.split("-"))
        diff = a - b
        bounds = np.quantile(diff[1:], [.025, .975, .00625, .99375], axis=0)
        assert set(table) == set(METRICS)
        for j, metric in enumerate(METRICS):
            row = table[metric]
            assert row == pytest.approx(dict(a=a[0, j], b=b[0, j], delta=diff[0, j],
                                             low=bounds[0, j], high=bounds[1, j],
                                             adj_low=bounds[2, j], adj_high=bounds[3, j]), abs=1e-12)


def test_shared_draws_cancel_identical_pairs_and_preserve_pr54_nominal_bounds(arms):
    same = dict(arms, live_exchange=arms["exchange"], live_replay=arms["replay"])
    result = live.compare(same, SCENES, draws=23)
    old = paired(arms["replay"], arms["exchange"], SCENES, draws=23)
    for metric in METRICS:
        row = result["interaction"][metric]
        assert row["a"] == row["b"] == old[metric]["delta"]
        assert all(row[k] == 0 for k in ("delta", "low", "high", "adj_low", "adj_high"))
        for key in ("a", "b", "delta", "low", "high"):
            assert result["replay-exchange"][metric][key] == old[metric][key]
    order = np.random.default_rng(7).permutation(N)
    shuffled = {k: {field: v[order] for field, v in arm.items()} for k, arm in reversed(same.items())}
    assert live.compare(shuffled, np.array(SCENES)[order], draws=23) == result


def test_decision_on_paired_tables_requires_a_refresh_effect(arms):
    # A perfect live replay fit improves over control and live exchange.
    # Matching that gain with frozen labels cancels only the interaction.
    row = arms["live_replay"]
    perfect = row["intersection"].copy()
    perfect[:, 0] += row["pixels"] - row["correct"]
    best = dict(row, correct=row["pixels"], intersection=perfect, union=perfect, hits=row["targets"])
    gain = dict(arms, live_replay=best, replay=arms["exchange"])
    tied = dict(gain, replay=best, exchange=arms["live_exchange"])
    result = live.decision({42: live.compare(gain, SCENES, draws=13),
                            43: live.compare(tied, SCENES, draws=13)})
    assert result["by_seed"][42]["pass"] is True
    assert result["by_seed"][43]["miou_gain"] is True
    assert result["by_seed"][43]["interaction_adj_low"] is False
    assert result["pass"] is False


def test_invalid_panels(arms):
    shifted = {k: v[::-1] for k, v in arms["live_replay"].items()}
    reduced = dict(arms)
    del reduced["live_exchange"]
    wrong = dict(arms["frozen"], targets=arms["frozen"]["targets"].copy())
    wrong["targets"][0] += 1
    for panel in (reduced, dict(arms, exchange1=arms["exchange"]), dict(arms, frozen=wrong),
                  dict(arms, live_replay=shifted)):
        with pytest.raises(ValueError):
            live.compare(panel, SCENES, draws=2)
    with pytest.raises(ValueError, match="scenes"):
        live.compare(arms, SCENES[:-1] + ["extra"], draws=2)
    for draws in (0, True, 1.5):
        with pytest.raises(ValueError, match="draws"):
            live.compare(arms, SCENES, draws=draws)


def _boundary():
    tiny = nextafter(0., 1.)
    return {
        "interaction": dict(miou=dict(adj_low=tiny, low=.1)),
        "live_replay-live_exchange": dict(miou=dict(delta=.5, adj_low=tiny, low=.1),
                                          crowded_recall=dict(low=-.5, adj_low=-.9)),
        "live_replay-control": dict(miou=dict(delta=tiny, low=-1.), crowded_recall=dict(low=-.5, adj_low=-1.)),
        "replay-exchange": dict(miou=dict(delta=-2., adj_low=-3.)),
        "live_replay-replay": dict(miou=dict(delta=-.1)),
    }


def test_inclusive_floors_and_positive_bounds():
    out = live.decision({42: _boundary(), 43: _boundary()})
    assert out["pass"] is True
    for flags in out["by_seed"].values():
        assert len(flags) == 7 and all(v is True for v in flags.values())


@pytest.mark.parametrize("seed", [42, 43])
@pytest.mark.parametrize("contrast,metric,field,value,flag", [
    ("interaction", "miou", "adj_low", 0., "interaction_adj_low"),
    ("live_replay-live_exchange", "miou", "adj_low", 0., "miou_adj_low"),
    ("live_replay-live_exchange", "miou", "delta", nextafter(.5, 0.), "miou_gain"),
    ("live_replay-control", "miou", "delta", 0., "miou_vs_control"),
    ("live_replay-live_exchange", "crowded_recall", "low", nextafter(-.5, -inf), "crowded_vs_exchange"),
    ("live_replay-control", "crowded_recall", "low", nextafter(-.5, -inf), "crowded_vs_control"),
])
def test_each_gate_is_necessary_in_each_seed(seed, contrast, metric, field, value, flag):
    panels = {42: _boundary(), 43: _boundary()}
    panels[seed][contrast][metric][field] = value
    out = live.decision(panels)
    other = 43 if seed == 42 else 42
    assert out["pass"] is False and out["by_seed"][other]["pass"] is True
    assert {k for k, v in out["by_seed"][seed].items() if not v} == {"pass", flag}


def test_reject_missing_seeds_and_invalid_endpoints():
    for keys in ((42,), (42., 43), ("42", "43"), (42, 43, 44)):
        with pytest.raises(ValueError, match="seeds"):
            live.decision({s: _boundary() for s in keys})
    panel = _boundary()
    for value in (float("nan"), inf, True, 201, "1"):
        panel["interaction"]["miou"]["adj_low"] = value
        with pytest.raises(ValueError, match="adj_low"):
            live.decision({42: panel, 43: _boundary()})
    del panel["interaction"]
    with pytest.raises(ValueError, match="interaction"):
        live.decision({42: panel, 43: _boundary()})


@pytest.mark.parametrize("seed,n", [(42, 147), (43, 157)])
def test_mechanism_labels_both_sources_and_fixed_panels(seed, n):
    signs = np.zeros(N, dtype=np.int8)
    signs[:n] = np.where(np.arange(n) % 2, 1, -1)
    even = np.arange(0, 37, 2)
    grid = (37 * even[:, None] + even).ravel()
    scales = (0., .5, -.25, -.5, .75)
    arms = {k: dict(signs=signs.copy(), margins=signs * scale, sites=np.tile(grid[:72], (N, 1)))
            for k, scale in zip(TRAINED, scales, strict=True)}
    arms["live_replay"]["sites"][[0, 800], 0] = grid[75]
    result = live.mechanism(arms, SCENES, seed, draws=7)
    assert set(result["arms"]) == set(TRAINED)
    assert result["confirmed"] == n and result["arms"]["control"]["margin_ties"] == n
    pairs = result["contrasts"]
    assert set(pairs) == {"replay_vs_exchange", "live_replay_vs_live_exchange"}
    for key, agreement, margin in (("replay_vs_exchange", -100., -.75),
                                   ("live_replay_vs_live_exchange", 100., 1.25)):
        for metric, value in (("agreement_pp", agreement), ("signed_margin", margin)):
            assert pairs[key][metric] == dict(delta=value, low=value, high=value)
    current = pairs["live_replay_vs_live_exchange"]
    assert current["sites"]["changed_sets"] == 2
    assert current["sites_confirmed"]["denominator"] == n
    assert current["sites_confirmed"]["changed_sets"] == 1
    full = dict(arms, grid={}, lookwhere={}, frozen={})
    assert live.mechanism(full, SCENES, seed, draws=7) == result
    with pytest.raises(ValueError):
        live.mechanism(dict(arms, replay1={}), SCENES, seed, draws=7)
    arms["live_exchange"]["signs"][:2] *= -1
    with pytest.raises(ValueError, match="Unpaired"):
        live.mechanism(arms, SCENES, seed, draws=7)
