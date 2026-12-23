"""Synthetic-only checks for the eight-checkpoint development report."""

import json

import numpy as np
import pytest

from textaware.offline_stats import summarize


def _rows(n=3, budgets=(72,), dense=False):
    grid = [37*y + x for y in range(0, 37, 2) for x in range(0, 37, 2)]
    rows = []
    for j in range(n):
        for seed in (42, 43):
            for arm in "ABCD":
                questions = [dict(question=f"Private prompt {i}?", answer=answer, target=[2*i])
                             for i, answer in enumerate(("violet", "amber"))]
                results = []
                for i, q in enumerate(questions):
                    plans = [(0, "question_only", [])]
                    if dense:
                        plans.append((1369, "dense", list(range(1369))))
                    for k in budgets:
                        x, y = [0, *grid[2:k+1]], [2, *grid[2:k+1]]
                        if arm in "AB":
                            plans.append((k, "image_only", list(x)))
                        else:
                            pair = (x, y) if j == 0 else (x, x[::-1] if j == 1 else x)
                            if arm == "D":
                                pair = pair[::-1]
                            plans.extend([(k, "matched", list(pair[i])), (k, "swapped", list(pair[1-i]))])
                    for k, condition, sites in plans:
                        hit = 2*i in sites
                        pred = q["answer"] if hit else "unknown"
                        if hit and arm == "C":
                            pred = " " + pred.upper() + "!"
                        if not k:
                            pred = "..." if i else "  "
                        results.append(dict(question=i, budget=k, condition=condition, sites=sites,
                                            prediction=pred, hit=hit, correct=hit,
                                            reference_tokens=i+1, reference_logp=-.5 if hit else -2.5))
                rows.append(dict(seed=seed, arm=arm, sha256=f"private-identity-{j}",
                                 questions=questions, results=results, extra="ignored-secret"))
    return rows


def _result(row, condition="matched", q=0):
    return next(r for r in row["results"] if r["condition"] == condition and r["question"] == q)


def test_scope_effects_and_no_private_output():
    rows = _rows()
    original = json.dumps(rows)
    report = summarize(rows)
    assert json.dumps(rows) == original
    public = json.dumps(report, allow_nan=False)
    for private in ("private-identity", "Private prompt", "ignored-secret", "violet", "AMBER", "unknown"):
        assert private not in public
    assert "images" not in report and report["image_count"] == 3
    assert report["split"] == "development" and report["status"] == "exploratory"
    assert report["full_schedule"] is False and report["dense"] is False
    assert report["minimum_gain"] == .05 and report["required_images"] >= 200
    assert report["primary"] == "mlp" and report["family_size"] == 8
    assert report["draws"] == 20_000 and report["bootstrap_seed"] == 42
    assert len(report["conditions"]) == 20
    contrasts = report["contrasts"]
    assert len(contrasts) == 20
    assert {k for k, v in contrasts.items() if v["primary"]} == {
        f"{seed}/72/{pair}/{metric}" for seed in (42, 43) for pair in ("C-A", "C-swap")
        for metric in ("target_recall", "answer_accuracy")}
    for k, v in contrasts.items():
        assert ("bonferroni_95" in v) == v["primary"]
    for seed in (42, 43):
        prefix = f"{seed}/72/"
        assert report["means"][f"{seed}/C/72/matched"]["target_recall"] == pytest.approx(4/6)
        assert report["means"][f"{seed}/C/72/swapped"]["answer_accuracy"] == pytest.approx(2/6)
        assert contrasts[prefix + "C-A/answer_accuracy"]["difference"] == pytest.approx(1/6)
        assert contrasts[prefix + "D-B/answer_accuracy"]["difference"] == pytest.approx(-1/6)
        assert contrasts[prefix + "interaction/target_recall"]["difference"] == pytest.approx(-2/6)
        control = report["conditions"][f"{seed}/B/0/question_only"]
        assert control["answer_accuracy"] == 0 and "target_recall" not in control
        assert control["blank_rate"] == .5 and control["normalized_blank_rate"] == 1
        select = report["selection"][f"{seed}/C/72"]
        assert (select["images"], select["questions"]) == (3, 6)
        assert (select["unchanged_order"], select["unchanged_set"], select["order_only"]) == (1, 2, 1)
        assert select["mean_jaccard"] == pytest.approx((71/73 + 2)/3)
        assert select["own_more"] == select["own_only_hits"] == 2
        assert select["other_more"] == select["other_only_hits"] == 0
        assert report["selection"][f"{seed}/A/72"]["unchanged_order"] == 3
        comp = report["comparisons"]
        assert comp[prefix + "C-A"]["prediction_changes"] == 1
        assert comp[prefix + "C-A"]["raw_prediction_changes"] == 4
        assert comp[prefix + "C-swap"]["target_recall"] == dict(
            wins=2, losses=0, discordant=2, discordant_images=1,
            win_images=1, loss_images=0, tie_images=2, difference=2/6)
        assert comp[prefix + "D-swap"]["answer_accuracy"]["losses"] == 2
        assert comp[prefix + "C-swap"]["reference_logp"]["difference"] == pytest.approx(2/3)
        assert comp[prefix + "C-swap"]["reference_logp_per_token"]["difference"] == pytest.approx(.5)
        assert comp[prefix + "interaction"]["reference_logp"]["difference"] == pytest.approx(-2/3)
        assert comp[prefix + "A-question_only"]["answer_accuracy"]["difference"] == .5


def test_opposite_answer_directions_cancel_inside_image():
    rows = _rows(1)
    c = rows[2]
    _result(c, q=1).update(prediction="incorrect", correct=False)
    _result(c, "swapped", 1).update(prediction="Amber!", correct=True)
    report = summarize(rows)
    comparison = report["comparisons"]["42/72/C-swap"]["answer_accuracy"]
    assert comparison == dict(wins=1, losses=1, discordant=2, discordant_images=1,
                              win_images=0, loss_images=0, tie_images=1, difference=0.)
    assert report["contrasts"]["42/72/C-swap/answer_accuracy"]["nominal_95"] == [0., 0.]
    assert report["contrasts"]["42/72/C-swap/target_recall"]["nominal_95"] == [1., 1.]
    assert report["contrasts"]["43/72/C-swap/answer_accuracy"]["nominal_95"] == [1., 1.]


def test_bootstrap_counts_whole_images_preserves_pairing_and_order():
    rows = _rows(5)
    result = summarize(rows)
    # Only the first image gains both questions, so its draw multiplicity is the statistic.
    idx = np.random.Generator(np.random.PCG64(42)).integers(5, size=(20_000, 5))
    draws = (idx == 0).mean(axis=1)
    nominal = np.quantile(draws, [.025, .975])
    adjusted = np.quantile(draws, [.025/8, 1-.025/8])
    for seed in (42, 43):
        c = result["contrasts"][f"{seed}/72/C-swap/answer_accuracy"]
        np.testing.assert_allclose(c["nominal_95"], nominal)
        np.testing.assert_allclose(c["bonferroni_95"], adjusted)
        nats = result["comparisons"][f"{seed}/72/C-swap"]["reference_logp"]
        np.testing.assert_allclose(nats["nominal_95"], 2*nominal)
    for row in rows:
        row["results"].reverse()
    assert summarize(rows[::-1]) == result


def test_optional_dense_and_secondary_budget():
    rows = _rows(1, budgets=(16, 72), dense=True)
    r = summarize(rows, budgets=[16, 72])
    assert r["dense"] and len(r["conditions"]) == 40
    assert r["conditions"]["42/B/1369/dense"]["target_recall"] == 1
    assert r["comparisons"]["43/16/A-dense"]["answer_accuracy"]["difference"] == -.5
    assert r["contrasts"]["42/16/C-A/answer_accuracy"]["primary"] is False
    assert r["contrasts"]["43/72/C-swap/target_recall"]["nominal_95"] == [1., 1.]
    _result(rows[0], "dense")["sites"].reverse()
    with pytest.raises(ValueError, match="raster"):
        summarize(rows, (16, 72))
    rows[0]["results"] = [x for x in rows[0]["results"] if x["budget"] != 1369]
    with pytest.raises(ValueError):
        summarize(rows, (16, 72))


@pytest.mark.parametrize("budgets", [(), (16,), (72, 72), (72.,), (72, 0), (72, 1369), None])
def test_budgets(budgets):
    with pytest.raises(ValueError, match="budgets"):
        summarize(_rows(1), budgets)


@pytest.mark.parametrize("case", [
    "empty", "partial", "duplicate", "substitute", "seed", "arm", "id", "missing_id",
    "questions", "wrong_answer", "overlap", "different_target", "leak", "different_prompt",
    "partial_result", "extra_result", "question_only_missing", "wrong_condition", "wrong_budget",
    "wrong_question", "wrong_index_type", "missing_results", "replayed_order", "image_order",
    "same_sites_prediction", "same_sites_logp", "wrong_hit", "hit_type", "wrong_exact_match",
    "missing_prediction", "positive_logp", "nan", "infinite", "tokens", "token_type", "changed_tokens",
    "site_count", "repeated_site", "negative_site", "high_site", "site_type", "adjacent", "text_has_sites",
])
def test_reject_bad_evidence(case):
    rows = _rows()
    a, c = rows[0], rows[2]
    entry = _result(c)
    if case == "empty":
        rows.clear()
    elif case == "partial":
        rows.pop()
    elif case == "duplicate":
        rows.append(a)
    elif case == "substitute":
        rows[-1]["sha256"] = "different"
    elif case == "seed":
        a["seed"] = 42.
    elif case == "arm":
        a["arm"] = "E"
    elif case == "id":
        a["sha256"] = ""
    elif case == "missing_id":
        del a["sha256"]
    elif case == "questions":
        a["questions"].pop()
    elif case == "wrong_answer":
        c["questions"][1]["answer"] = "other"
    elif case == "overlap":
        c["questions"][1]["target"] = [0]
    elif case == "different_target":
        c["questions"][1]["target"] = [99]
    elif case == "leak":
        c["questions"][0]["question"] = "Violet?"
    elif case == "different_prompt":
        c["questions"][0]["question"] = "A different question"
    elif case == "partial_result":
        c["results"].pop()
    elif case == "extra_result":
        c["results"].append(entry)
    elif case == "question_only_missing":
        c["results"] = [r for r in c["results"] if r["budget"]]
    elif case == "wrong_condition":
        entry["condition"] = "image_only"
    elif case == "wrong_budget":
        entry["budget"] = 16
    elif case == "wrong_question":
        entry["question"] = 2
    elif case == "wrong_index_type":
        entry["question"] = False
    elif case == "missing_results":
        del c["results"]
    elif case == "replayed_order":
        _result(c, "swapped")["sites"].reverse()
    elif case == "image_order":
        _result(a, "image_only")["sites"].reverse()
    elif case == "same_sites_prediction":
        _result(rows[18], "swapped")["prediction"] = "VIOLET!"
    elif case == "same_sites_logp":
        _result(rows[18], "swapped")["reference_logp"] = -5.
    elif case == "wrong_hit":
        _result(c, "swapped")["hit"] = True
    elif case == "hit_type":
        entry["hit"] = 1
    elif case == "wrong_exact_match":
        entry["correct"] = False
    elif case == "missing_prediction":
        del entry["prediction"]
    elif case == "positive_logp":
        entry["reference_logp"] = 1.0
    elif case == "nan":
        entry["reference_logp"] = float("nan")
    elif case == "infinite":
        entry["reference_logp"] = float("-inf")
    elif case == "tokens":
        entry["reference_tokens"] = 0
    elif case == "token_type":
        entry["reference_tokens"] = True
    elif case == "changed_tokens":
        entry["reference_tokens"] = 5
    elif case == "site_count":
        entry["sites"].pop()
    elif case == "repeated_site":
        entry["sites"][2] = 0
    elif case == "negative_site":
        entry["sites"][2] = -1
    elif case == "high_site":
        entry["sites"][2] = 1369
    elif case == "site_type":
        entry["sites"][0] = False
    elif case == "adjacent":
        entry["sites"][2] = 1
    elif case == "text_has_sites":
        _result(a, "question_only")["sites"] = [2]
    else:
        raise AssertionError("Missing failure case")
    with pytest.raises(ValueError):
        summarize(rows)
