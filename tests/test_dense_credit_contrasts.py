"""Synthetic calibration panels and exact PR #54 development thresholds."""

import json
from math import inf, nextafter

import numpy as np
import pytest

from lookwhere import dense_credit_contrasts as cc
from lookwhere.dense_credit_stats import paired


ARMS = ("frozen", "grid", "lookwhere", "control", "exchange", "replay", "exchange1", "replay1")
CONTRASTS = (
    "replay-exchange", "replay-control", "exchange-control",
    "replay1-exchange1", "replay1-control", "exchange1-control",
    "replay1-replay", "exchange1-exchange", "replay-frozen", "control-frozen",
    "replay-lookwhere", "replay-grid", "replay1-lookwhere", "replay1-grid",
)
SCENES = [f"scene-{i % 2010}" for i in range(2019)]


@pytest.fixture(scope="module")
def arms():
    # One true class, with a varying number of errors into a prediction-only class.
    n = 2019
    pixels = 488_668_796 // n + (np.arange(n) < 488_668_796 % n)
    targets = np.repeat([11, 10, 4, 3, 2, 1, 0], [389, 421, 488, 58, 1, 1, 661])
    result = {}
    for i, name in enumerate(ARMS):
        errors = 100 * (i + 1) + np.arange(n) % (i + 2)
        correct = pixels - errors
        intersection = np.zeros((n, 150), dtype=np.int32)
        union = np.zeros_like(intersection)
        intersection[:, 0] = correct
        union[:, 0], union[:, 1] = pixels, errors
        result[name] = dict(intersection=intersection, union=union, pixels=pixels, correct=correct,
                            targets=targets, hits=np.minimum(targets, i + 1))
    return result


def test_all_pairs_have_correct_orientation_and_shared_draws(arms):
    result = cc.compare(arms, SCENES, draws=17)
    assert tuple(result) == CONTRASTS
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    for name, table in result.items():
        left, right = (arms[k] for k in name.split("-"))
        assert set(table) == {"miou", "pixel_accuracy", "small_recall", "crowded_recall"}
        assert table["pixel_accuracy"]["delta"] == pytest.approx(
            100 * (left["correct"].sum() - right["correct"].sum()) / 488_668_796)
        for metric, k, total in (("small_recall", 3, 10615), ("crowded_recall", 6, 8489)):
            mask = left["targets"] >= k
            assert table[metric]["delta"] == pytest.approx(
                100 * (left["hits"][mask] - right["hits"][mask]).sum() / total)
    for name in ("replay-exchange", "replay1-grid"):
        a, b = name.split("-")
        assert result[name] == paired(arms[a], arms[b], SCENES, draws=17, seed=42)


def test_decision_consumes_real_paired_tables_without_pooling(arms):
    # Keep both classes present, but move enough errors into the reference
    # predictions to give the first synthetic fit a clear primary gain.
    first = dict(arms)
    for name in ("exchange", "control"):
        arm = first[name]
        intersection, union = arm["intersection"].copy(), arm["union"].copy()
        intersection[:, 0] -= 4000
        union[:, 1] += 4000
        first[name] = dict(arm, correct=arm["correct"] - 4000, intersection=intersection, union=union)
    out = cc.decision({42: cc.compare(first, SCENES, draws=7), 43: cc.compare(arms, SCENES, draws=7)})
    assert out["by_seed"][42]["pass"] is True
    assert out["by_seed"][43]["pass"] is False
    assert out["pass"] is False


def test_defaults_reuse_the_same_scene_draw_design(arms, monkeypatch):
    def capture(a, b, ids, *, draws, seed):
        assert ids is SCENES
        return draws, seed

    monkeypatch.setattr(cc, "paired", capture)
    result = cc.compare(arms, SCENES)
    assert result == dict.fromkeys(CONTRASTS, (20_000, 42))


@pytest.mark.parametrize("case", ["missing", "extra", "pixels", "small", "crowded", "shifted_pixels",
                                  "shifted_targets", "counts"])
def test_fail_before_bootstrap_on_wrong_population_or_alignment(case, arms, monkeypatch):
    monkeypatch.setattr(cc, "paired", lambda *a, **kw: pytest.fail("Started bootstrap on invalid panel"))
    data = dict(arms)
    if case == "missing":
        del data["exchange1"]
    elif case == "extra":
        data["other"] = data["frozen"]
    elif case == "pixels":
        # Keep the per-image identities valid but drop one valid pixel.
        ref = {k: x.copy() for k, x in data["frozen"].items()}
        for key in ("pixels", "correct", "intersection", "union"):
            ref[key].flat[0] -= 1
        data["frozen"] = ref
    elif case in ("small", "crowded"):
        targets = data["frozen"]["targets"].copy()
        targets[810] -= 1
        if case == "crowded":
            targets[0] += 1  # Preserve the wider population exactly.
        data["frozen"] = dict(data["frozen"], targets=targets)
    elif case.startswith("shifted"):
        # Equal total pixels and component populations can hide a row shift.
        arm = "lookwhere" if case == "shifted_pixels" else "replay1"
        fields = ("pixels", "correct", "intersection", "union") if arm == "lookwhere" else ("targets", "hits")
        data[arm] = {k: v[::-1] if k in fields else v for k, v in data[arm].items()}
    else:
        data["exchange"] = dict(data["exchange"], correct=data["exchange"]["correct"] - 1)
    with pytest.raises(ValueError):
        cc.compare(data, SCENES, draws=3)


def test_scene_count_is_checked_by_paired(arms):
    with pytest.raises(ValueError, match="distinct calibration scenes"):
        cc.compare(arms, SCENES[:-1] + ["one-more"], draws=3)


def at_boundary():
    # Only the primary interval is adjusted. Use different nominal and
    # adjusted bounds so choosing the wrong interval changes the decision.
    return {
        "replay-exchange": dict(miou=dict(delta=.5, adj_low=nextafter(0., 1.), low=.1),
                                crowded_recall=dict(low=-.5, adj_low=-.8)),
        "replay-control": dict(miou=dict(delta=nextafter(0., 1.), low=-.4, adj_low=-.6),
                               crowded_recall=dict(low=-.5, adj_low=-.9)),
        "replay1-exchange1": dict(miou=dict(delta=-2., adj_low=-3.)),
        "replay-frozen": dict(miou=dict(delta=-3.)),
    }


def test_inclusive_floors_and_strictly_positive_gains():
    result = cc.decision({42: at_boundary(), 43: at_boundary()})
    assert result["pass"] is True
    assert set(result["by_seed"]) == {42, 43}
    for flags in result["by_seed"].values():
        assert len(flags) == 6 and all(flag is True for flag in flags.values())


@pytest.mark.parametrize("seed", [42, 43])
@pytest.mark.parametrize("contrast,metric,field,value,flag", [
    ("replay-exchange", "miou", "delta", nextafter(.5, 0.), "miou_gain"),
    ("replay-exchange", "miou", "adj_low", 0., "miou_adj_low"),
    ("replay-control", "miou", "delta", 0., "miou_vs_control"),
    ("replay-exchange", "crowded_recall", "low", nextafter(-.5, -inf), "crowded_vs_exchange"),
    ("replay-control", "crowded_recall", "low", nextafter(-.5, -inf), "crowded_vs_control"),
])
def test_no_other_seed_or_secondary_arm_can_rescue_a_failure(seed, contrast, metric, field, value, flag):
    panels = {42: at_boundary(), 43: at_boundary()}
    panels[seed][contrast][metric][field] = value
    panels[seed]["replay1-exchange1"]["miou"].update(delta=5., adj_low=4.)
    result = cc.decision(panels)
    assert result["pass"] is False
    other = 43 if seed == 42 else 42
    assert result["by_seed"][other]["pass"] is True
    assert {key for key, passed in result["by_seed"][seed].items() if not passed} == {flag, "pass"}


@pytest.mark.parametrize("keys", [(42,), ("42", "43"), (42., 43), (42, 43, 44)])
def test_require_both_integer_seeds(keys):
    with pytest.raises(ValueError, match="seeds"):
        cc.decision({k: at_boundary() for k in keys})


@pytest.mark.parametrize("bad", [float("nan"), inf, -inf, True, None, "1.0"])
def test_invalid_gate_evidence(bad):
    panel = at_boundary()
    panel["replay-exchange"]["miou"]["adj_low"] = bad
    with pytest.raises(ValueError, match="adj_low"):
        cc.decision({42: panel, 43: at_boundary()})
    del panel["replay-exchange"]["miou"]["adj_low"]
    with pytest.raises(ValueError, match="Missing"):
        cc.decision({42: panel, 43: at_boundary()})
