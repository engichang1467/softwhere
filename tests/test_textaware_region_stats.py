"""Synthetic checks for paired local-question replay. No model or panel files."""

import json

import numpy as np
import pytest

from textaware.region_stats import summarize_regions


def _rows(n=3):
    grid = [37*y + x for y in range(0, 37, 2) for x in range(0, 37, 2)]
    x, y = [0, *grid[2:73]], [2, *grid[2:73]]
    rows = []
    for j in range(n):
        for seed in (42, 43):
            for arm in ("A", "C", "LA", "LC", "LX"):
                questions = [dict(question=f"Private object {i}?", answer=a, target=[2*i])
                             for i, a in enumerate(("violet", "amber"))]
                pair = (x, x)
                if arm == "A":
                    pair = (y, y)
                elif arm == "LC":
                    pair = (x, y) if j == 0 else (x, x[::-1]) if j == 1 else (x, x)
                elif (arm == "C" and j == 1) or (arm == "LX" and j == 0):
                    pair = (y, x)
                results = []
                for i, q in enumerate(questions):
                    conditions = {"question_only": [], "dense": list(range(1369))}
                    if arm in ("A", "LA"):
                        conditions["image_only"] = pair[i]
                    else:
                        conditions.update(matched=pair[i], swapped=pair[1-i])
                    for condition, sites in conditions.items():
                        hit = 2*i in sites
                        pred = q["answer"] if hit else "unknown"
                        if hit and arm == "LC":
                            pred = " " + pred.upper() + "!"
                        if not sites:
                            pred = "..." if i else " "
                        results.append(dict(question=i, condition=condition, budget=len(sites),
                                            sites=list(sites), hit=hit, correct=hit, prediction=pred,
                                            reference_logp=-.25 if hit else -2.25, reference_tokens=i+1))
                rows.append(dict(seed=seed, arm=arm, index=j, sha256=f"private-id-{j:03d}",
                                 questions=questions, results=results, other="private metadata"))
    return rows


def _get(row, condition="matched", i=0):
    return next(r for r in row["results"] if r["condition"] == condition and r["question"] == i)


def test_factorial_aggregate_controls_and_privacy():
    rows = _rows()
    original = json.dumps(rows)
    report = summarize_regions(rows)
    assert json.dumps(rows) == original
    public = json.dumps(report, allow_nan=False)
    for s in ("private-id", "Private object", "violet", "AMBER", "unknown", "private metadata", "sha256"):
        assert s not in public
    assert report["status"] == "exploratory" and report["split"] == "development"
    assert report["full_schedule"] is False and report["image_count"] == 3
    assert report["budgets"] == [72] and report["dense"] is True
    assert report["family_size"] == 8 and report["draws"] == 20_000 and report["bootstrap_seed"] == 42
    assert len(report["conditions"]) == 36 and len(report["means"]) == 16
    assert len(report["selection"]) == 10 and len(report["comparisons"]) == 42
    contrasts = report["contrasts"]
    assert len(contrasts) == 74
    assert {k for k, v in contrasts.items() if v["primary"]} == {
        f"{s}/72/{pair}/{metric}" for s in (42, 43) for pair in ("LC-LA", "LC-swap")
        for metric in ("target_recall", "answer_accuracy")}
    for v in contrasts.values():
        assert ("bonferroni_95" in v) == v["primary"]
        assert v["nominal_95"][0] <= v["nominal_95"][1]
    for seed in (42, 43):
        prefix = f"{seed}/72/"
        comparisons = report["comparisons"]
        for arm in ("A", "C", "LA", "LC", "LX"):
            control = report["conditions"][f"{seed}/{arm}/0/question_only"]
            assert control["blank_rate"] == .5 and control["normalized_blank_rate"] == 1
            assert control["answer_accuracy"] == 0 and "target_recall" not in control
            assert report["conditions"][f"{seed}/{arm}/1369/dense"]["target_recall"] == 1
            assert prefix + arm + "-question_only/target_recall" not in contrasts
            assert "target_recall" not in comparisons[prefix + arm + "-question_only"]
            assert (prefix + arm + "-swap" in comparisons) == (arm in ("C", "LC", "LX"))
        assert report["means"][f"{seed}/LC/72/matched"]["answer_accuracy"] == pytest.approx(4/6)
        assert report["selection"][f"{seed}/LA/72"]["unchanged_order"] == 3
        sel = report["selection"][f"{seed}/LC/72"]
        assert (sel["images"], sel["unchanged_order"], sel["unchanged_set"], sel["order_only"]) == (3, 1, 2, 1)
        assert sel["own_only_hits"] == sel["own_more"] == 2 and sel["other_only_hits"] == 0
        assert sel["mean_jaccard"] == pytest.approx((71/73 + 2)/3)
        assert report["selection"][f"{seed}/LX/72"]["other_only_hits"] == 2
        expected = {"LC-LA": 1/6, "LC-swap": 1/3, "C-swap": -1/3, "LX-swap": -1/3,
                    "LC-C": 1/3, "LC-LX": 1/3, "LA-A": 0, "C-A": -1/6,
                    "LC-question_only": 4/6, "LC-dense": -2/6,
                    "LC-swap_minus_C-swap": 2/3, "LC-swap_minus_LX-swap": 2/3,
                    "LC-LA_minus_C-A": 1/3}
        for contrast, value in expected.items():
            assert contrasts[prefix + contrast + "/answer_accuracy"]["difference"] == pytest.approx(value)
        direct = comparisons[prefix + "LC-LA"]
        assert direct["prediction_changes"] == 1 and direct["raw_prediction_changes"] == 4
        assert direct["answer_accuracy"]["wins"] == 1 and direct["answer_accuracy"]["losses"] == 0
        assert comparisons[prefix + "LC-swap"]["reference_logp"]["difference"] == pytest.approx(2/3)
        assert comparisons[prefix + "LC-swap"]["reference_logp_per_token"]["difference"] == pytest.approx(.5)
        assert comparisons[prefix + "LC-swap_minus_C-swap"]["reference_logp"]["difference"] == pytest.approx(4/3)
        assert "bonferroni_95" not in comparisons[prefix + "LC-swap"]["reference_logp"]


def test_exact_shared_image_draws_and_differences_of_differences():
    rows = _rows(7)
    r = summarize_regions(rows)
    # LC beats its swap twice on image 0. C loses twice on image 1 and LX on image 0.
    idx = np.random.Generator(np.random.PCG64(42)).integers(7, size=(20_000, 7))
    zero, one = (idx == 0).mean(axis=1), (idx == 1).mean(axis=1)
    for seed in (42, 43):
        prefix = f"{seed}/72/"
        for name, draws in (("LC-swap", zero), ("LC-LA", zero/2),
                            ("LC-swap_minus_C-swap", zero+one), ("LC-swap_minus_LX-swap", 2*zero),
                            ("LC-LA_minus_C-A", (zero+one)/2)):
            bounds = np.quantile(draws, [.025, .975, .025/8, 1-.025/8])
            for endpoint in ("target_recall", "answer_accuracy"):
                entry = r["contrasts"][prefix + name + "/" + endpoint]
                np.testing.assert_allclose(entry["nominal_95"], bounds[:2])
                if entry["primary"]:
                    np.testing.assert_allclose(entry["bonferroni_95"], bounds[2:])
            logp = r["comparisons"][prefix + name]["reference_logp"]
            np.testing.assert_allclose(logp["nominal_95"], 2*bounds[:2])
    for row in rows:
        row["results"].reverse()
        del row["index"]
    assert summarize_regions(rows[::-1]) == r


def test_opposing_questions_cancel_per_image_and_seeds_are_separate():
    rows = _rows(1)
    lc = rows[3]
    _get(lc, i=1).update(prediction="wrong", correct=False)
    _get(lc, "swapped", 1).update(prediction="Amber!", correct=True)
    r = summarize_regions(rows)
    assert r["comparisons"]["42/72/LC-swap"]["answer_accuracy"] == dict(
        wins=1, losses=1, discordant=2, discordant_images=1, win_images=0, loss_images=0,
        tie_images=1, difference=0.)
    effect = r["contrasts"]["42/72/LC-swap/answer_accuracy"]
    assert effect["discordance"] == 1 and effect["bonferroni_95"] == [0., 0.]
    assert r["contrasts"]["42/72/LC-swap/target_recall"]["nominal_95"] == [1., 1.]
    assert r["contrasts"]["43/72/LC-swap/answer_accuracy"]["nominal_95"] == [1., 1.]


@pytest.mark.parametrize("bad", [-1e308, 10**400])
def test_reject_likelihood_overflow_even_when_differences_cancel(bad):
    rows = _rows(1)
    for row in rows:
        for r in row["results"]:
            r["reference_logp"] = bad
    with pytest.raises(ValueError, match="scoring range"):
        summarize_regions(rows)


@pytest.mark.parametrize("case", [
    "empty", "missing", "duplicate", "substitution", "alien_arm", "wrong_seed", "float_seed",
    "missing_id", "index_drift", "missing_index", "index_collision", "wrong_target", "wrong_prompt",
    "wrong_answer", "equal_answers", "leak", "overlap", "question_order", "duplicate_result",
    "missing_dense", "missing_text", "missing_swap", "invalid_arm_mode", "budget", "bad_index",
    "dense_order", "text_sites", "wrong_swap", "image_selection", "same_sites_logp", "same_sites_pred",
    "wrong_hit", "wrong_correct", "adjacent", "duplicate_site", "out_of_grid", "short", "logp_nan",
    "logp_pos", "logp_inf", "tokens", "zero_tokens", "overlong", "prediction_type",
])
def test_reject_corrupt_panel(case):
    rows = _rows(2)
    a, lc, lx = rows[2:5]
    entry = _get(lx)
    if case == "empty":
        rows.clear()
    elif case == "missing":
        rows.pop()
    elif case == "duplicate":
        rows.append(lx)
    elif case == "substitution":
        rows[-1]["sha256"] = "other"
    elif case == "alien_arm":
        a["arm"] = "B"
    elif case == "wrong_seed":
        lc["seed"] = 44
    elif case == "float_seed":
        a["seed"] = 42.
    elif case == "missing_id":
        del a["sha256"]
    elif case == "index_drift":
        a["index"] = 5
    elif case == "missing_index":
        del lx["index"]
    elif case == "index_collision":
        for r in rows:
            r["index"] = 0
    elif case == "wrong_target":
        lx["questions"][0]["target"] = [0, 1]
    elif case == "wrong_prompt":
        lc["questions"][1]["question"] = "Something different?"
    elif case == "wrong_answer":
        lc["questions"][0]["answer"] = "other"
    elif case == "equal_answers":
        rows[0]["questions"][1]["answer"] = "VIOLET!"
    elif case == "leak":
        rows[0]["questions"][0]["question"] = "Is it violet?"
    elif case == "overlap":
        a["questions"][0]["target"] = [2]
    elif case == "question_order":
        lx["questions"].reverse()
    elif case == "duplicate_result":
        lx["results"].append(entry)
    elif case in ("missing_dense", "missing_text", "missing_swap"):
        condition = {"missing_dense": "dense", "missing_text": "question_only", "missing_swap": "swapped"}[case]
        lx["results"] = [x for x in lx["results"] if x["condition"] != condition]
    elif case == "invalid_arm_mode":
        _get(a, "image_only")["condition"] = "matched"
    elif case == "budget":
        entry["budget"] = 16
    elif case == "bad_index":
        entry["question"] = False
    elif case == "dense_order":
        _get(lc, "dense")["sites"].reverse()
    elif case == "text_sites":
        _get(lc, "question_only")["sites"] = [0]
    elif case == "wrong_swap":
        _get(lx, "swapped")["sites"].reverse()
    elif case == "image_selection":
        _get(a, "image_only")["sites"].reverse()
    elif case == "same_sites_logp":
        _get(rows[1], "swapped")["reference_logp"] = -8.
    elif case == "same_sites_pred":
        _get(rows[1], "swapped")["prediction"] = "Violet!"
    elif case == "wrong_hit":
        entry["hit"] = not entry["hit"]
    elif case == "wrong_correct":
        entry["correct"] = not entry["correct"]
    elif case == "adjacent":
        entry["sites"][1] = 3
    elif case == "duplicate_site":
        entry["sites"][1] = 2
    elif case == "out_of_grid":
        entry["sites"][1] = 1369
    elif case == "short":
        entry["sites"].pop()
    elif case == "logp_nan":
        entry["reference_logp"] = np.nan
    elif case == "logp_pos":
        entry["reference_logp"] = 1.
    elif case == "logp_inf":
        entry["reference_logp"] = -np.inf
    elif case == "tokens":
        entry["reference_tokens"] = 3
    elif case == "zero_tokens":
        entry["reference_tokens"] = 0
    elif case == "overlong":
        _get(rows[0], "question_only")["reference_tokens"] = 17
    elif case == "prediction_type":
        entry["prediction"] = None
    else:
        raise AssertionError("Unknown failure")
    with pytest.raises(ValueError):
        summarize_regions(rows)
