"""Synthetic fixed fits, grouped images and timing panels only."""

import json

import numpy as np
import pytest

from lookwhere import dense_decision as decision


EXTERNAL = ("lookwhere", "lookwhere_d2", "lookthere_native")
INTERNAL = ("softwhere_d2", "single_exchange")


def _counts(classes, errors):
    # Fifty target pixels per class in each image, with symmetric errors.
    data = np.zeros((4, 2, classes), dtype=np.int64)
    data[:, 0, :2] = 50 - errors
    data[:, 1, :2] = 50 + errors
    return data


def _inputs(classes=150):
    route = {150: "unseen_ade150", 171: "coco_stuff_transfer"}[classes]
    locked = dict(softwhere=72, lookwhere=128, lookwhere_d2=136, lookthere_native=219,
                  softwhere_d2=72, single_exchange=72)
    accuracy, latency, identities = {}, {}, {}
    timed_ids = np.arange(1024).reshape(32, 32)
    for seed in (42, 43):
        accuracy[seed], latency[seed], identities[seed] = {}, {}, {}
        for arm, k in locked.items():
            identity = identities[seed][arm] = f"frozen-{seed}-{arm}"
            counts = _counts(classes, 0 if arm == "softwhere" else 5)
            if arm == "lookthere_native":
                counts = np.stack([_counts(classes, e) for e in (0, 10, 20)], axis=1)
            accuracy[seed][arm] = dict(
                inference_id=identity, k=k, ids=["sample-a", "sample-b", "sample-c", "sample-d"],
                scene_ids=["linked", "linked", "other", "third"], counts=counts)
            if arm in INTERNAL:
                continue
            ms = np.full((32, 32), 1. if arm == "softwhere" else 2.)
            ms[:7] = 1.  # Each reference loses 25 blocks, with 7 ties.
            latency[seed][arm] = dict(inference_id=identity, k=k, ids=timed_ids.copy(),
                                      scene_ids=timed_ids.copy(), ms=ms)
    return dict(accuracy=accuracy, latency=latency, route=route, locked_k=locked, inference_ids=identities)


@pytest.mark.parametrize("classes", [150, 171])
def test_real_paired_statistics_and_all_sixteen_gates(classes):
    inputs = _inputs(classes)
    if classes == 150:
        # Give one reference 11 errors per class out of 4000 target pixels.
        # Its loss of ~0.5485 pp must trigger a real 100,000-draw check.
        for rows in inputs["accuracy"].values():
            for row in rows.values():
                row["counts"] *= 80
        inputs["accuracy"][42]["lookwhere"]["counts"][:, :, :2] = [[3989, 3989], [4011, 4011]]
    else:
        inputs["latency"][43]["lookthere_native"]["ms"][7] = 1.
    result = decision.decide_confirmation(**inputs)
    assert result["route"] == inputs["route"] and result["classes"] == classes
    assert result["passed"] is (classes == 150)
    assert result["family_size"] == 16 and result["tail"] == .003125
    for seed in (42, 43):
        assert set(result["accuracy"][seed]) == {*EXTERNAL, *INTERNAL}
        assert set(result["latency"][seed]) == set(EXTERNAL)
        for arm, test in result["accuracy"][seed].items():
            stats = test["primary"]
            assert test["passed"]
            assert stats["seed"] == 42 and stats["draws"] == 20_000 and stats["tail"] == .003125
            assert stats["unit"] == "scene" and stats["units"] == 3 and stats["images"] == 4
            assert stats["margin_pp"] == (.5 if arm in EXTERNAL else 0)
            # Average counts within each native image, before division or resampling.
            expected = 40 / 60 if arm == "lookthere_native" else 45 / 55
            if (classes, seed, arm) == (150, 42, "lookwhere"):
                expected = 3989 / 4011
                assert test["recheck"]["draws"] == 100_000 and test["recheck"]["passed"]
            else:
                assert test["recheck"] is None
            assert stats["reference_miou"] == pytest.approx(expected)
            assert stats["adjusted_low_pp"] == pytest.approx(100 * (1 - expected))
        for arm, timing in result["latency"][seed].items():
            failed = (classes, seed, arm) == (171, 43, "lookthere_native")
            assert timing["wins"] == (24 if failed else 25)
            assert timing["passed"] is not failed
    text = json.dumps(result, allow_nan=False)
    assert "sample-a" not in text and "linked" not in text


@pytest.mark.parametrize("arm,low,second,passed", [
    ("lookwhere", .55, .49, False),       # recheck vetoes a primary pass
    ("lookwhere", .45, .6, False),        # recheck cannot rescue the primary
    ("lookwhere", .5, .6, False),
    ("lookwhere", .550001, None, True),
    ("lookwhere", .449999, None, False),
    ("single_exchange", .05, .01, True),
    ("softwhere_d2", .01, 0, False),
    ("softwhere_d2", -.05, .01, False),
])
def test_one_accuracy_failure_vetoes_family_including_boundary_rechecks(monkeypatch, arm, low, second, passed):
    inputs = _inputs()
    target = inputs["accuracy"][43][arm]["counts"]
    calls = []

    def controlled(candidate, reference, *, groups, draws, seed, tail, margin_pp):
        assert groups == ("linked", "linked", "other", "third")
        assert seed == 42 and tail == .003125
        calls.append(draws)
        bound = 1.
        if reference is target:
            bound = low if draws == 20_000 else second
        return dict(adjusted_low_pp=bound, passed=bound > margin_pp)

    monkeypatch.setattr(decision, "paired_miou", controlled)
    result = decision.decide_confirmation(**inputs)
    assert calls.count(20_000) == 10 and calls.count(100_000) == int(second is not None)
    test = result["accuracy"][43][arm]
    assert (test["recheck"] is None) == (second is None)
    assert test["passed"] is result["passed"] is passed


@pytest.mark.parametrize("endpoint", ["accuracy", "latency", "inference_ids"])
def test_require_both_seeds_and_exact_policy_sets(endpoint):
    for key in ("seed", "arm", "extra"):
        inputs = _inputs()
        records = inputs[endpoint]
        if key == "seed":
            del records[42]
        elif key == "arm":
            del records[43]["lookwhere_d2"]
        else:
            records[42]["another_policy"] = records[42]["softwhere"]
        with pytest.raises(ValueError, match="registered policies"):
            decision.decide_confirmation(**inputs)


@pytest.mark.parametrize("endpoint", ["accuracy", "latency"])
@pytest.mark.parametrize("field", ["ids", "scene_ids", "inference_id", "k"])
def test_no_reordering_or_deployment_switch_across_seeds_or_policies(endpoint, field):
    inputs = _inputs()
    row = inputs[endpoint][43]["softwhere"]
    if field in ("ids", "scene_ids"):
        row[field] = row[field][::-1]
    else:
        row[field] = "swapped" if field == "inference_id" else 16
    with pytest.raises(ValueError):
        decision.decide_confirmation(**inputs)


def test_same_unregistered_deployment_in_both_endpoints_still_fails():
    inputs = _inputs()
    for endpoint in ("accuracy", "latency"):
        inputs[endpoint][42]["softwhere"]["inference_id"] = "post-hoc"
    with pytest.raises(ValueError, match="identity"):
        decision.decide_confirmation(**inputs)


@pytest.mark.parametrize("arm,k", [("softwhere_d2", 16), ("single_exchange", 219),
                                   ("lookthere_native", 136), ("lookwhere", 75)])
def test_invalid_lock_even_if_records_agree(arm, k):
    inputs = _inputs()
    inputs["locked_k"][arm] = k
    for seed in (42, 43):
        inputs["accuracy"][seed][arm]["k"] = k
        if arm in inputs["latency"][seed]:
            inputs["latency"][seed][arm]["k"] = k
    with pytest.raises(ValueError, match="budgets"):
        decision.decide_confirmation(**inputs)


@pytest.mark.parametrize("route", ["exploratory_only", "coco_stuff_transfer"])
def test_wrong_route_or_class_axis(route):
    inputs = _inputs()
    inputs["route"] = route
    with pytest.raises(ValueError):
        decision.decide_confirmation(**inputs)


def test_validate_all_native_draws_before_averaging():
    inputs = _inputs()
    native = inputs["accuracy"][43]["lookthere_native"]
    counts = native["counts"]
    for invalid in (counts[:, :2], counts[:, 0], counts.mean(axis=1), counts.transpose(1, 0, 2, 3)):
        native["counts"] = invalid
        with pytest.raises(ValueError, match="shape"):
            decision.decide_confirmation(**inputs)
    # Opposite validity errors cancel if the draws are averaged too early.
    native["counts"] = counts
    counts[0, 1, :, 0] -= 1
    counts[0, 2, :, 0] += 1
    with pytest.raises(ValueError, match="valid pixel"):
        decision.decide_confirmation(**inputs)


@pytest.mark.parametrize("shape", [(32, 31), (31, 32), (1024,), (16, 64)])
def test_timing_requires_32_by_32(shape):
    inputs = _inputs()
    inputs["latency"][43]["lookwhere"]["ms"] = np.ones(shape)
    with pytest.raises(ValueError, match="request times"):
        decision.decide_confirmation(**inputs)


def test_repeated_scenes_within_timing_and_repeated_accuracy_samples_fail():
    inputs = _inputs()
    inputs["latency"][42]["softwhere"]["scene_ids"][0, 0] = 70
    with pytest.raises(ValueError, match="Repeated"):
        decision.decide_confirmation(**inputs)
    inputs = _inputs()
    inputs["accuracy"][42]["softwhere"]["ids"][0] = "sample-b"
    with pytest.raises(ValueError, match="Repeated"):
        decision.decide_confirmation(**inputs)


def test_single_informative_scene_is_not_a_bootstrap_panel():
    inputs = _inputs()
    for rows in inputs["accuracy"].values():
        for row in rows.values():
            row["counts"][2:] = 0
    with pytest.raises(ValueError, match="two scenes"):
        decision.decide_confirmation(**inputs)


def test_sample_cannot_change_scene_between_timing_and_accuracy():
    inputs = _inputs()
    for rows in inputs["accuracy"].values():
        for row in rows.values():
            row["ids"][0] = 0  # timed sample 0 belongs to scene 0, not "linked"
    with pytest.raises(ValueError, match="across endpoints"):
        decision.decide_confirmation(**inputs)
