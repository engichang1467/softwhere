"""Issue #76 uses only fabricated responses. No tokenizer, reader, files or network."""

from dataclasses import replace
import json

import pytest

from textaware import refcoco_menu as menu
from textaware import synthetic_menu as sm
from textaware.synthetic_reader import additions
from tools import synthetic_menu as cli


@pytest.fixture(scope="module")
def positive():
    return sm.evaluate_synthetic(draws=128)


def test_all_winner_sets_match_brute_force_and_public_histogram(positive):
    for index in range(256):
        photo = sm.synthetic_photo("B42", index)
        a, b = divmod(index, 16)
        options = photo["payloads"]["H"]
        separate = (bool(a) + bool(b)) / 2
        shared = max(sum(r["correct"] for r in option["recipients"]) for option in options) / 2
        effects = sm._photo_effects(photo)
        assert effects["separate_minus_shared"] == separate - shared == (.5 if a and b and not a & b else 0)
        for name, bit in (("default", 1), ("random", 8)):
            assert effects["separate_minus_" + name] == separate - (bool(a & bit) + bool(b & bit)) / 2

    for reader in positive["readers"].values():
        h = reader["payloads"]["H"]
        assert h["winning_sets"] == [[1] * 16 for _ in range(16)]
        assert h["correct"] == [256] * 4
        assert h["disjoint_photos"] == 50
        assert h["separate_hits"] == 480 and h["shared_hits"] == 430
        assert reader["bounds"]["separate_minus_shared"]["mean"] == 25 / 256
        assert sum(map(sum, reader["h_winners_by_r4_retained"])) == 512
        assert reader["payloads"]["R4"]["reoptimized_descriptive_only"]
        assert reader["photos"] == 256 and reader["recipients"] == 512
        assert reader["workload_before_controls"] == {
            "sparse_encodes": 3072, "string_scores": 12288, "scalar_generations": 6144}
        assert reader["workload_breakdown"] == {
            "base_H_R": {"sparse_encodes": 2048, "string_scores": 8192, "scalar_generations": 4096},
            "diagnostic_R4": {"sparse_encodes": 1024, "string_scores": 4096, "scalar_generations": 2048}}
        assert len(reader["bounds"]) == 5
        for effect, result in reader["bounds"].items():
            donor = effect == "image_margin_nats"
            assert result["n"] == (128 if donor else 256)
            assert result["unit"] == ("reciprocal_block" if donor else "whole_photo")
            assert result["passed"]
        assert reader["synthetic_pass"]
    assert positive["synthetic_pass"]


def test_seeded_layout_and_controls(positive):
    photo = sm.synthetic_photo("B42", 0)
    layout = photo["menu"]
    menu.validate_menu(layout, sm.Frame(518, 518), image_key="synthetic-0", seed=42)
    assert layout == sm.synthetic_photo("B43", 0)["menu"]
    assert layout["options"][3] != sm.synthetic_photo("B42", 0, seed=43)["menu"]["options"][3]
    for reader in positive["readers"].values():
        d = reader["diagnostics"]
        assert (d["H_tied_successes"], d["H_all_failed"]) == (352, 32)
        assert d["H_invalid_boxes"] == 2048 - sum(reader["payloads"]["H"]["valid"]) > 0
        assert 0 < d["saturated"] < d["shortfalls"] < 512
        assert d["targeted_covered_sites"] > d["random_covered_sites"]
        assert d["H_to_R_gains"] and d["H_to_R_losses"] and d["H_R_best_margin_set_changes"]
        assert d["unequal_answer_lengths"] == 128
        assert 0 < d["H_tied_margins"] < 512 and d["H_R_success_set_changes"] > 0
        assert all(control["n"] == 512 for control in reader["controls"].values())
        assert reader["bounds"]["image_margin_nats"]["mean"] == (
            reader["payloads"]["H"]["mean_margin_nats"][0] - reader["controls"]["mismatched"]["mean_margin_nats"])
        assert reader["bounds"]["targeted_minus_random"]["mean"] == (
            reader["controls"]["targeted"]["correct"] - reader["controls"]["random"]["correct"]) / 512


def test_option_contrasts_include_nonreversals_and_zeros(positive):
    contrasts = positive["readers"]["B42"]["option_contrasts"]
    assert set(contrasts) == {"0-1", "0-2", "0-3", "1-2", "1-3", "2-3"}
    for result in contrasts.values():
        assert result["n"] == 256
        assert set(result["mean_g_nats"]) == {"H", "R", "R4"}
        full, half = result["H_minus_R"], result["H_minus_half_R"]
        assert 0 < half["reversals"] < full["reversals"] < 256
        assert full["zero_after"] > full["zero_before"]
        assert full["sign_changes"] > full["reversals"]
    # Independently hand-computed gH = ((1-2) - (2-3))/2 for the first photo.
    options = sm.synthetic_photo("B42", 0)["payloads"]["H"]
    assert sm._g(options, 0, 1) == 0
    assert sm._g(options, 0, 2) == -.5


@pytest.mark.parametrize("fixture,expected", [("no_headroom", [False, False]),
                                               ("one_reader_failure", [True, False])])
def test_no_rescue_by_other_reader_or_controls(fixture, expected):
    report = sm.evaluate_synthetic(fixture=fixture, draws=64)
    assert [report["readers"][r]["synthetic_pass"] for r in sm.READERS] == expected
    assert not report["synthetic_pass"] and not report["released"]
    failed = {name for name, stat in report["readers"]["B43"]["bounds"].items() if not stat["passed"]}
    assert failed == ({"separate_minus_shared"} if fixture == "one_reader_failure" else
                      {"separate_minus_default", "separate_minus_random", "separate_minus_shared"})


def test_equality_at_every_threshold_fails(monkeypatch):
    thresholds = iter(list(sm.LIMITS.values()) * 2)

    expected_sizes = iter([256, 256, 256, 128, 256] * 2)

    def at_boundary(values, *, seed, draws):
        assert seed == 42 and draws == 20_000 and len(values) == next(expected_sizes)
        return dict(n=len(values), mean=sum(values) / len(values), lower95=next(thresholds))

    monkeypatch.setattr(sm, "paired_summary", at_boundary)
    report = sm.evaluate_synthetic()
    for reader in report["readers"].values():
        assert [v["threshold"] for v in reader["bounds"].values()] == [.01, .01, 0, 0, 0]
        assert not any(v["passed"] for v in reader["bounds"].values())


@pytest.mark.parametrize("payload,changes", [
    ("H", {"correct": False}), ("R", {"iou": .499}), ("R4", {"correct": 1}),
    ("targeted", {"valid": False}), ("random", {"iou": 1.1}), ("mismatched", {"correct": True}),
    ("H", {"margin_nats": 99.}), ("R", {"true_logp": 1.}),
])
def test_resealed_inconsistent_outcomes_rejected(payload, changes):
    photo = sm.synthetic_photo("B42", 255)
    if payload in menu.PAYLOADS:
        row = photo["payloads"][payload][1]["recipients"][0]
        assert row["correct"] and row["iou"] == .5
    else:
        row = photo["controls"][payload][0]
    row.update(changes)
    with pytest.raises(ValueError, match="Inconsistent"):
        sm.validate_photo(photo, menu.fingerprint(photo))


def test_digest_and_missing_layout_rejected():
    photo = sm.synthetic_photo("B43", 11)
    digest = menu.fingerprint(photo)
    photo["payloads"]["H"].pop()
    with pytest.raises(ValueError, match="Changed"):
        sm.validate_photo(photo, digest)
    with pytest.raises(ValueError, match="Incomplete"):
        sm.validate_photo(photo, menu.fingerprint(photo))


def test_cli_synthetic_only_and_aggregate(monkeypatch, capsys):
    for args in ([], ["--synthetic", "--input", "anything"], ["--synthetic", "--release"]):
        with pytest.raises(SystemExit) as error:
            cli.main(args)
        assert error.value.code == 2
    monkeypatch.setattr(cli, "evaluate_synthetic", lambda **kw: sm.evaluate_synthetic(**kw, draws=16))
    cli.main(["--synthetic", "--seed", "42", "--fixture", "one_reader_failure", "--check"])
    raw = capsys.readouterr().out
    report = json.loads(raw)
    assert report["source"] == "synthetic" and report["synthetic"] and not report["synthetic_pass"]
    assert report["released"] is False and report["training_updates"] == report["real_photos"] == 0
    assert report["reader_calls"] == report["provider_calls"] == 0
    assert report["scientific_gate_decision"] is None and "No scientific gate decision" in report["interpretation"]
    assert "true_logp" not in raw and "image_key" not in raw and '"index"' not in raw


def test_control_failures_block_only_affected_reader_and_r4_is_diagnostic(monkeypatch):
    build = sm.synthetic_photo

    def altered(reader, index, **kwargs):
        photo = build(reader, index, **kwargs)
        if reader == "B42":
            controls = photo["controls"]
            for name, replacement in (("random", controls["targeted"]),
                                      ("mismatched", photo["payloads"]["H"][0]["recipients"])):
                for row, new in zip(controls[name], replacement, strict=True):
                    row.update(new, identity=row["identity"])
        else:
            for option in photo["payloads"]["R4"]:
                for row in option["recipients"]:
                    row.update(valid=False, correct=False, iou=0.)
        return photo

    monkeypatch.setattr(sm, "synthetic_photo", altered)
    report = sm.evaluate_synthetic(draws=64)
    first, second = (report["readers"][reader] for reader in sm.READERS)
    assert not report["synthetic_pass"] and not first["synthetic_pass"] and second["synthetic_pass"]
    assert {k for k, v in first["bounds"].items() if not v["passed"]} == {
        "image_margin_nats", "targeted_minus_random"}
    assert second["diagnostics"]["R4_invalid_boxes"] == 6144 // 3


@pytest.mark.parametrize("index,seed", [(0, 42), (1, 42), (2, 43), (3, 42), (255, 42)])
def test_coverage_uses_reader_controls_separate_from_menu(index, seed):
    photo = sm.synthetic_photo("B43", index, seed=seed)
    assert len(photo["menu"]["options"]) == 4
    assert photo["coverage"][0]["random_sites"] == photo["coverage"][1]["random_sites"]
    for c in photo["coverage"]:
        expected = additions(sm.Frame(518, 518), tuple(photo["menu"]["core"]),
                             c["reference"], photo=index, seed=seed)
        assert c["random_sites"] == expected.random
        assert c["targeted_sites"] == expected.targeted
        assert c["shortfall"] == expected.shortfall and c["saturated"] == expected.saturated
        assert c["targeted"] == 4 - c["shortfall"]
        assert expected.random != tuple(photo["menu"]["options"][3])
    restored = json.loads(json.dumps(photo))
    sm.validate_photo(restored, menu.fingerprint(photo), reader="B43", index=index, seed=seed)


@pytest.mark.parametrize("fault", [
    "layout", "draw", "core", "fallback", "targeted_sites", "random_sites", "reference", "coverage_order",
    "shortfall", "small", "saturated", "random", "targeted", "box_sites", "side", "control", "payload",
    "order", "reader", "seed", "boolean_index", "answer_lengths", "missing_menu", "impossible_counts",
    "wrong_random_option", "H_side", "R4_photo_20",
])
def test_resealed_inconsistent_geometry_or_identity_rejected(fault):
    photo = sm.synthetic_photo("B42", 0)
    c = photo["coverage"][0]
    if fault == "missing_menu":
        photo["menu"] = {"fallback": False}
    elif fault == "impossible_counts":
        c.update(targeted=8, random=-9, core=999)
    elif fault == "wrong_random_option":
        photo["menu"]["options"][3] = [500, 501, 502, 503]
        photo["menu"]["layouts"][3] = photo["menu"]["core"] + photo["menu"]["options"][3]
    elif fault == "H_side":
        photo["payloads"]["H"][1]["recipients"].reverse()
    elif fault == "R4_photo_20":
        photo = sm.synthetic_photo("B42", 20)
        photo["payloads"]["R4"][2]["recipients"].reverse()
    elif fault == "layout":
        photo["menu"]["layouts"][0].reverse()
    elif fault == "draw":
        photo["menu"] = sm.synthetic_photo("B42", 0, seed=43)["menu"]
    elif fault == "core":
        photo["menu"]["core"][0] = False
    elif fault == "fallback":
        photo["menu"]["fallback"] = True
    elif fault in ("targeted_sites", "random_sites", "reference"):
        c[fault] = (0, 0, 0, 0)
    elif fault == "coverage_order":
        photo["coverage"].reverse()
    elif fault in ("shortfall", "random", "targeted", "box_sites"):
        c[fault] += 1
    elif fault in ("small", "saturated"):
        c[fault] = int(c[fault])
    elif fault == "side":
        photo["payloads"]["R4"][2]["recipients"].reverse()
    elif fault == "control":
        photo["controls"]["random"] = photo["controls"]["targeted"]
    elif fault == "payload":
        photo["payloads"]["H"] = photo["payloads"]["R"]
    elif fault == "order":
        photo = sm.synthetic_photo("B42", 1)
    elif fault == "reader":
        photo = sm.synthetic_photo("B43", 0)
    elif fault == "seed":
        photo = sm.synthetic_photo("B42", 0, seed=43)
    elif fault == "boolean_index":
        photo["index"] = False
    else:
        photo["answer_lengths"][0] += 1
    expected_index = 20 if fault == "R4_photo_20" else 0
    with pytest.raises(ValueError):
        sm.validate_photo(photo, menu.fingerprint(photo), reader="B42", index=expected_index, seed=42)
    # Mutating a returned record must never poison the cached template.
    sm.validate_photo(sm.synthetic_photo("B42", 0), reader="B42", index=0, seed=42)


@pytest.mark.parametrize("reader,hits,invalid", [("B42", 480, 6), ("B43", 416, 19)])
def test_saturated_controls_match_default_including_invalid_boxes(positive, reader, hits, invalid):
    stats = positive["readers"][reader]
    assert stats["diagnostics"]["saturated_matches_default"] == 128
    assert stats["controls"]["targeted"]["correct"] == hits
    assert stats["controls"]["targeted"]["valid"] == 512 - invalid
    for index in range(256):
        photo = sm.synthetic_photo(reader, index)
        for side, c in enumerate(photo["coverage"]):
            if c["saturated"]:
                assert list(c["targeted_sites"]) == photo["menu"]["options"][0]
                default = photo["payloads"]["H"][0]["recipients"][side]
                assert photo["controls"]["targeted"][side] == default
                assert photo["controls"]["mismatched"][side]["identity"] != default["identity"]


@pytest.mark.parametrize("j", [0, 1, 2, 3, None])
def test_forced_control_collisions_on_and_off_menu(monkeypatch, j):
    # Force one uniform draw for both requests, without changing the cached template.
    base = sm.synthetic_photo("B42", 0)
    sites = base["coverage"][1]["targeted_sites"] if j is None else tuple(base["menu"]["options"][j])

    def force_draw(*args, **kwargs):
        return replace(additions(*args, **kwargs), random=sites)

    monkeypatch.setattr(sm, "additions", force_draw)
    monkeypatch.setattr(sm, "_geometry", sm._geometry.__wrapped__)
    photo = sm.synthetic_photo("B42", 0)
    controls = photo["controls"]
    if j is None:
        assert list(sites) not in photo["menu"]["options"]
        assert controls["random"][1] == controls["targeted"][1]
    else:
        assert controls["random"] == photo["payloads"]["H"][j]["recipients"]
        if j == 0:
            assert controls["random"][0] == controls["targeted"][0]
            assert not controls["random"][0]["valid"]
    sm.validate_photo(photo)
    # Change both summed scores, preserving the margin and all decoded metrics.
    row = controls["random"][1]
    row["true_logp"] -= 1
    row["foil_logp"] -= 1
    with pytest.raises(ValueError, match="identical inputs"):
        sm.validate_photo(photo, menu.fingerprint(photo))


@pytest.mark.parametrize("change", [
    dict(valid=True, iou=.5, correct=True), dict(valid=True),
    dict(true_logp=-10., margin_nats=2.),
])
def test_resealed_saturated_collision_rejects_internally_consistent_changes(change):
    photo = sm.synthetic_photo("B42", 0)
    row = photo["controls"]["targeted"][0]
    assert not row["valid"] and row["margin_nats"] == 1
    row.update(change)
    with pytest.raises(ValueError, match="identical inputs"):
        sm.validate_photo(photo, menu.fingerprint(photo))


@pytest.mark.parametrize("change", ["row", "photo", "relabeled", "control", "seed"])
def test_do_not_pool_outcomes_across_fixture_sessions(change):
    expected = "one_reader_failure"
    photo = sm.synthetic_photo("B43", 20, fixture=expected)
    other = sm.synthetic_photo("B43", 20, fixture="positive")
    if change == "photo":
        photo = other
    elif change == "relabeled":
        photo = dict(other, fixture=expected)
    elif change == "control":
        photo["controls"]["random"][0] = other["controls"]["random"][0]
    else:
        if change == "seed":
            other = sm.synthetic_photo("B43", 20, fixture=expected, seed=43)
        photo["payloads"]["H"][0]["recipients"][0] = other["payloads"]["H"][0]["recipients"][0]
    with pytest.raises(ValueError, match="fixture|identity"):
        sm.validate_photo(photo, menu.fingerprint(photo), reader="B43", index=20, fixture=expected)


def test_evaluator_checks_expected_fixture_instead_of_trusting_photo(monkeypatch):
    original = sm.synthetic_photo

    def swapped(reader, index, *, fixture, seed):
        injected = "positive" if index < 8 else fixture
        return original(reader, index, fixture=injected, seed=seed)

    monkeypatch.setattr(sm, "synthetic_photo", swapped)
    with pytest.raises(ValueError, match="fixture"):
        sm._reader("B43", "one_reader_failure", 42, 32)


def test_shared_donor_shock_is_resampled_as_one_unit(monkeypatch):
    # Equal and opposite effects for the two linked recipients. Splitting
    # the pair would spuriously give a nonzero spread around zero.
    original = sm._photo_effects
    def shock(photo):
        delta = 1.0 if photo["index"] % 2 == 0 else -1.0
        return dict(original(photo), image_margin_nats=delta)
    monkeypatch.setattr(sm, "_photo_effects", shock)
    stats = sm.evaluate_synthetic(draws=200)["readers"]["B42"]["bounds"]["image_margin_nats"]
    assert stats["mean"] == stats["lower95"] == 0
    assert stats["n"] == 128 and not stats["passed"]
