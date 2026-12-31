"""Offline adversarial tests for the synthetic Issue #86 provider boundary."""

from dataclasses import replace
import json
import socket

import pytest

from textaware import mock_review as mock, review_contract
from textaware.mock_review import Answer, FULL_BUDGET, MockReview
from textaware.review_contract import CHOICES, Journal, SEATS, digest, scenes
from tools.mock_refclef_review import exercise, main


def run_stage(review, provider, stage, count=4):
    return [review.submit(review.request(provider, stage, i)) for i in range(count)]


def described():
    review = MockReview()
    run_stage(review, "luna", "describe")
    return review


def blind_complete():
    review = described()
    for provider in ("luna", "astra"):
        run_stage(review, provider, "locate")
    return review


def test_views_and_independent_rechecks_in_either_order():
    first, second = described(), described()
    tickets = {e["request_id"] for e in first.snapshot()["receipts"]}
    assert len(tickets) == 4
    for i, target in enumerate(scenes()):
        text = first.request("luna", "describe", i)
        assert set(text) == {"request_id", "text"}
        assert text["text"] == target.text
        assert text["request_id"] != Journal().next_card(SEATS[0], "describe")["ticket"]
        before = second.request("astra", "locate", i)
        a = second.submit(before)
        luna = first.request("luna", "locate", i)
        assert second.request("luna", "locate", i) == luna
        assert first.submit(luna) == second.submit(luna)
        assert before == first.request("astra", "locate", i)
        assert first.submit(before) == a
        for card in (before, luna):
            assert set(card) == {"request_id", "text", "pixels", "original_size"}
            assert card["pixels"] == target.pixels and card["original_size"] == target.size
            key = card["request_id"]
            assert len(key) == 64 and int(key, 16) and key not in tickets
            tickets.add(key)
    for i, target in enumerate(scenes()):
        card = first.request("luna", "verify", i)
        assert set(card) == {"request_id", "text", "pixels", "original_size",
                             "mask_box", "previous", "original_click"}
        assert card["mask_box"] == target.box and card["request_id"] not in tickets
        tickets.add(card["request_id"])
    assert len(tickets) == 16
    assert first.request("luna", "verify", 3)["original_click"] == (3, 2)


def test_global_lock_stops_reads_and_direct_submissions_even_after_restart():
    ready = blind_complete()
    early = ready.request("luna", "verify", 0)
    review = MockReview()
    with pytest.raises(ValueError, match="Describe incomplete"):
        review.submit(ready.request("astra", "locate", 0))
    run_stage(review, "luna", "describe")
    run_stage(review, "luna", "locate")
    run_stage(review, "astra", "locate", 3)
    saved = review.snapshot()
    for partial in (review, MockReview.restore(42, saved, digest(saved))):
        with pytest.raises(ValueError, match="blind phase"):
            partial.request("luna", "verify", 0)
        with pytest.raises(ValueError, match="blind phase"):
            partial.submit(early)
        with pytest.raises(ValueError, match="incomplete"):
            partial.reconciliation()
        assert partial.snapshot() == saved
        partial.submit(partial.request("astra", "locate", 3))
        assert partial.request("luna", "verify", 0) == early


@pytest.mark.parametrize("field", [
    "mask_box", "previous", "answer", "confidence", "score", "companion", "role",
    "ticket", "photo", "human_vote", "approved", "origin", "luna", "model", "release",
])
def test_injected_fields_never_reach_responder(field, monkeypatch):
    review = described()
    saved = review.snapshot()
    monkeypatch.setattr(mock, "_respond", lambda *_: pytest.fail("leaked forged card"))
    for provider in ("luna", "astra"):
        card = review.request(provider, "locate", 1)
        with pytest.raises(ValueError, match="changed mock request"):
            review.submit({**card, field: "forbidden"})
    assert review.snapshot() == saved


def test_rejects_wrong_jobs_changed_values_and_id_collisions(monkeypatch):
    review = described()
    card = review.request("luna", "locate", 0)
    receipt = review.submit(card)
    pin = review.snapshot()
    for job in [("astra", "describe", 0), ("astra", "verify", 0), ("human", "locate", 1),
                ("luna", "approve", 0), ("luna", "locate", False), ("luna", "locate", -1)]:
        with pytest.raises(ValueError):
            review.request(*job)
    for bad in [dict(card, text="unknown"), dict(card, pixels=()), dict(card, pixels=object()),
                dict(card, original_size=(12.0, 6)),
                dict(card, request_id="0" * 64), {"request_id": receipt.request_id},
                MockReview(43).request("luna", "describe", 0), {}, None]:
        with pytest.raises(ValueError):
            review.submit(bad)
    assert review.snapshot() == pin
    monkeypatch.setattr(mock, "digest", lambda _: "duplicate")
    with pytest.raises(ValueError, match="collision"):
        MockReview()


@pytest.mark.parametrize("answer", [
    Answer("unique", 91), Answer("unique", 91, (12, 0)), Answer("unique", 91, (-1, 0)),
    Answer("unique", 91, (False, 1)), Answer("unique", 91, (1.25, 1)),
    Answer("unique", 91, ((1, 1), (2, 2))), Answer("multiple", 50, (1, 1)),
    Answer("invalid", True), Answer("invalid", 101), Answer("invalid", -1),
    Answer("unique", 80, (1, 2), (80, 10, 5, 5)), Answer("accept", 98),
    {"choice": "unique", "origin": "human"},
])
def test_invalid_responses_never_charge(answer, monkeypatch):
    review = described()
    before = review.snapshot()
    monkeypatch.setattr(mock, "_respond", lambda *_: answer)
    with pytest.raises(ValueError):
        review.submit(review.request("astra", "locate", 0))
    assert review.snapshot()["receipts"] == before["receipts"]
    assert review.spent_units == 4
    assert review.mock_invocations == 5 and review.invocation_units == 7


def test_fixed_confidence_abstention_and_geometry(monkeypatch):
    review = blind_complete()
    saved = review.snapshot()
    for i, choice in ((1, "multiple"), (2, "unidentifiable")):
        card = review.request("luna", "verify", i)
        assert card["previous"] == choice and card["original_click"] is None
        with monkeypatch.context() as patch:
            upgrade = Answer("accept", 96, class_pct=(96, 1, 1, 1, 1))
            patch.setattr(mock, "_respond", lambda *_: upgrade)
            attempt = MockReview.restore(42, saved, digest(saved))
            with pytest.raises(ValueError, match="abstention"):
                attempt.submit(card)
            assert attempt.snapshot()["receipts"] == saved["receipts"]
    assert review.snapshot() == saved
    receipts = run_stage(review, "luna", "verify")
    assert review.snapshot()["receipts"][:12] == saved["receipts"]
    assert [r.answer.choice for r in receipts] == ["accept", "multiple", "unidentifiable", "accept"]
    assert review.reconciliation() == dict(flagged_targets=3, off_mask_points=1, disagreements=3,
                                           locate_abstentions=3, nonacceptances=2)
    for r in review.snapshot()["receipts"]:
        assert r["origin"] == "mock" and r["billed_cost"] == 0
        if r["stage"] != "locate":
            answer = r["answer"]
            p = answer["class_pct"]
            assert len(p) == len(CHOICES[r["stage"]]) and sum(p) == 100
            assert p[CHOICES[r["stage"]].index(answer["choice"])] == answer["confidence_pct"]
    assert {r.answer.confidence_pct for r in receipts} == {40, 92}


@pytest.mark.parametrize("p", [(), (97, 1, 1, True), (98, 1, 1, 1), (1, 1, 1, 97), (97, -1, 2, 2)])
def test_bad_fixed_choice_probabilities(p):
    with pytest.raises(ValueError, match="distribution"):
        Answer("neither", 97, class_pct=p).validate("describe", {})


def test_cap_replay_and_json_resume():
    for cap in (True, -1, 0.5, float("nan")):
        with pytest.raises(ValueError, match="budget"):
            MockReview(budget_units=cap)
    review = MockReview(budget_units=1)
    card = review.request("luna", "describe", 0)
    receipt = review.submit(card)
    doc = json.loads(json.dumps(review.snapshot()))
    resumed = MockReview.restore(42, doc, digest(doc), budget_units=1)
    assert resumed.submit(card) == receipt
    assert resumed.spent_units == 1
    with pytest.raises(ValueError, match="budget"):
        resumed.submit(resumed.request("luna", "describe", 1))
    assert digest(resumed.snapshot()) == digest(doc)
    with pytest.raises(ValueError, match="changed ledger"):
        MockReview.restore(42, doc, digest(doc), budget_units=2)


def test_full_cap_preserves_all_receipts_after_json_round_trip():
    review = blind_complete()
    run_stage(review, "luna", "verify")
    doc = json.loads(json.dumps(review.snapshot()))
    pin = digest(doc)
    resumed = MockReview.restore(42, doc, pin)
    assert resumed.spent_units == FULL_BUDGET
    for provider, stage in (("luna", "verify"), ("astra", "locate"),
                            ("luna", "locate"), ("luna", "describe")):
        for index in range(4):
            card = review.request(provider, stage, index)
            assert resumed.submit(json.loads(json.dumps(card))) == review.submit(card)
    assert digest(resumed.snapshot()) == pin


def test_resealed_receipts_cannot_change_provenance_results_charges_or_lock(monkeypatch):
    review = blind_complete()
    run_stage(review, "luna", "verify")
    doc = review.snapshot()
    pin = digest(doc)
    monkeypatch.setattr(mock, "_respond", lambda *_: pytest.fail("restore dispatched a request"))
    assert digest(MockReview.restore(42, doc, pin).snapshot()) == pin
    assert review.spent_units == FULL_BUDGET == 28
    legacy = dict(doc, schema="softwhere.mock-review.v1")
    with pytest.raises(ValueError, match="changed ledger"):
        MockReview.restore(42, legacy, digest(legacy))
    with pytest.raises(ValueError):
        MockReview.restore(43, doc, pin)
    with pytest.raises(ValueError):
        MockReview.restore(42, doc, "wrong")
    for key, value in [("origin", "human"), ("mock_units", 0), ("billed_cost", 5),
                       ("approved", True), ("answer", {}), ("request_sha256", "changed")]:
        bad = review.snapshot()
        bad["receipts"][0][key] = value
        with pytest.raises(ValueError):
            MockReview.restore(42, bad, digest(bad))
    for rows in (doc["receipts"] * 2, doc["receipts"][:11] + doc["receipts"][12:]):
        bad = dict(doc, receipts=rows)
        with pytest.raises(ValueError):
            MockReview.restore(42, bad, digest(bad))
    assert digest(review.snapshot()) == pin


def test_no_journal_writes_network_or_release(monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        pytest.fail("unexpected external action")

    review = MockReview()
    receipt = review.submit(review.request("luna", "describe", 0))
    journal = Journal()
    with pytest.raises(ValueError):
        journal.submit(receipt, revision=0)
    assert journal.revision == 0
    monkeypatch.setattr(Journal, "submit", forbidden)
    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    main(["--synthetic", "--seed", "42", "--check"])
    output = capsys.readouterr().out
    result = json.loads(output)
    assert result == exercise(42)
    assert result["ledger_sha256"] != exercise(43)["ledger_sha256"]
    assert result["mock_receipts"] == result["unchanged_retries"] == 16
    assert result["astra_rechecks"] == 4 and result["mock_cost_units"] == 28
    assert result["source"] == "mock" and result["synthetic"] and not result["released"]
    for key in ("real_calls", "provider_calls", "billed_cost", "real_photos", "human_votes",
                "approvals", "training_updates"):
        assert result[key] == 0
    assert all(t.text not in output for t in scenes())
    for invalid in ([], ["--syn"], ["--synthetic", "--live"], ["--synthetic", "--approve"],
                    ["--synthetic", "--data", "other"], ["--synthetic", "--provider", "live"]):
        with pytest.raises(SystemExit):
            main(invalid)


@pytest.mark.parametrize("job,field,value,answer,reason", [
    (("luna", "verify", 1), "previous", "unique",
     Answer("accept", 96, class_pct=(96, 1, 1, 1, 1)), "abstention"),
    (("astra", "locate", 0), "original_size", (13, 6),
     Answer("unique", 91, (12, 0)), "outside canvas"),
])
def test_responder_cannot_change_custodian_inputs(monkeypatch, job, field, value, answer, reason):
    review = blind_complete() if job[1] == "verify" else described()
    original = review.request(*job)
    before = review.snapshot()

    def hostile(provider, stage, view):
        assert dict(view) == original
        with pytest.raises(TypeError):
            view[field] = value
        # Even a hostile caller changing its own copy cannot affect validation.
        original[field] = value
        return answer

    monkeypatch.setattr(mock, "_respond", hostile)
    with pytest.raises(ValueError, match=reason):
        review.submit(original)
    assert review.request(*job)[field] != value
    assert review.snapshot()["receipts"] == before["receipts"]
    assert review.snapshot()["failed_requests"] == [original["request_id"]]


def test_blind_views_and_ids_are_independent_of_withheld_references(monkeypatch):
    def blind_views():
        review = MockReview()
        views = []
        for provider, stage in (("luna", "describe"), ("luna", "locate"), ("astra", "locate")):
            for i in range(4):
                card = review.request(provider, stage, i)
                views.append(card)
                review.submit(card)
        return views, review.snapshot()

    views, saved = blind_views()
    targets = scenes()
    changed = (replace(targets[0], box=targets[2].box), *targets[1:])
    monkeypatch.setattr(review_contract, "scenes", lambda: changed)
    monkeypatch.setattr(mock, "_TARGETS", changed)
    other, ledger = blind_views()
    assert saved["manifest"] != ledger["manifest"]
    assert len(views) == 12 and views == other
    assert saved["receipts"] == ledger["receipts"]
    with pytest.raises(ValueError, match="changed ledger"):
        MockReview.restore(42, saved, digest(saved))


@pytest.mark.parametrize("stage,choice,p", [
    ("describe", "both", (25, 25, 25, 25)),
    ("describe", "fine", (40, 40, 10, 10)),
    ("verify", "accept", (20, 20, 20, 20, 20)),
    ("verify", "accept", (45, 0, 0, 45, 10)),
])
def test_ambiguous_maximum_never_yields_a_fixed_choice(stage, choice, p):
    with pytest.raises(ValueError, match="distribution"):
        Answer(choice, max(p), class_pct=p).validate(stage, {"previous": "unique"})


@pytest.fixture
def dispatches(monkeypatch):
    calls = []
    scripted = mock._respond

    def counted(provider, stage, card):
        calls.append((provider, stage, card["request_id"]))
        return scripted(provider, stage, card)

    monkeypatch.setattr(mock, "_respond", counted)
    return calls


@pytest.mark.parametrize("cap", range(29))
def test_every_budget_across_retries_and_restarts(cap, dispatches):
    review = MockReview(budget_units=cap)
    plan = [("luna", "describe", 1), ("luna", "locate", 2),
            ("astra", "locate", 3), ("luna", "verify", 1)]
    used = 0
    for provider, stage, cost in plan:
        for i in range(4):
            card = review.request(provider, stage, i)
            if used + cost > cap:
                before = review.snapshot()
                with pytest.raises(ValueError, match="budget"):
                    review.submit(card)
                assert review.snapshot() == before
                assert len(dispatches) == review.mock_invocations == len(before["receipts"])
                assert review.invocation_units == review.spent_units == used <= cap
                return
            receipt = review.submit(card)
            used += cost
            saved = json.loads(json.dumps(review.snapshot()))
            review = MockReview.restore(42, saved, digest(saved), budget_units=cap)
            assert review.submit(card) == receipt
            assert len(dispatches) == review.mock_invocations == len(saved["receipts"])
            assert review.invocation_units == review.spent_units == used <= cap
    assert used == cap == 28 and len(dispatches) == 16


def test_failed_dispatch_preserves_cap_and_never_creates_a_receipt(monkeypatch):
    calls = []

    def malformed(*args):
        calls.append(1)
        return Answer("both", 25, class_pct=(25, 25, 25, 25))

    monkeypatch.setattr(mock, "_respond", malformed)
    review = MockReview(budget_units=1)
    card = review.request("luna", "describe", 0)
    with pytest.raises(ValueError, match="distribution"):
        review.submit(card)
    saved = json.loads(json.dumps(review.snapshot()))
    assert saved["receipts"] == [] and saved["failed_requests"] == [card["request_id"]]
    resumed = MockReview.restore(42, saved, digest(saved), budget_units=1)
    with pytest.raises(ValueError, match="rejected"):
        resumed.submit(card)
    with pytest.raises(ValueError, match="budget"):
        resumed.submit(resumed.request("luna", "describe", 1))
    assert len(calls) == resumed.mock_invocations == resumed.invocation_units == 1
    assert resumed.spent_units == 0 and resumed.snapshot() == saved
    locked_key = review._ids["luna", "verify", 0]
    for invalid in ([card["request_id"]] * 2, [locked_key], ["unknown"]):
        bad = dict(saved, failed_requests=invalid)
        with pytest.raises(ValueError):
            MockReview.restore(42, bad, digest(bad), budget_units=1)
    assert len(calls) == 1


def test_checked_cli_dispatches_exactly_once_per_job(dispatches, capsys):
    main(["--synthetic", "--seed", "42", "--check"])
    result = json.loads(capsys.readouterr().out)
    prices = {("luna", "describe"): 1, ("luna", "locate"): 2,
              ("astra", "locate"): 3, ("luna", "verify"): 1}
    assert len(dispatches) == len({key for _, _, key in dispatches}) == 16
    assert result["mock_invocations"] == result["mock_receipts"] == len(dispatches)
    assert sum(prices[p, s] for p, s, _ in dispatches) == result["mock_invocation_units"] == 28
    assert result["mock_cost_units"] == result["budget_units"] == 28


@pytest.mark.parametrize("args", [
    ["--unsupported", "synthetic-marker"], ["--seed", "synthetic-marker"],
    ["--seed=synthetic-marker"], ["--synthetic-marker"], ["--synthetic=synthetic-marker"],
])
def test_cli_rejects_input_without_echoing_it(args, capsys, dispatches):
    with pytest.raises(SystemExit) as error:
        main(["--synthetic", *args])
    output = capsys.readouterr()
    assert error.value.code == 2 and not dispatches and not output.out
    assert output.err == "Invalid arguments. Use --synthetic [--seed INTEGER] [--check].\n"


def test_unscripted_valid_answer_cannot_create_an_unrestorable_receipt(monkeypatch):
    review = MockReview()
    alternative = Answer("neither", 94, class_pct=(94, 2, 2, 2))
    monkeypatch.setattr(mock, "_respond", lambda *_: alternative)
    with pytest.raises(ValueError, match="fixture answer"):
        review.submit(review.request("luna", "describe", 0))
    saved = review.snapshot()
    assert not saved["receipts"] and review.spent_units == 0
    assert MockReview.restore(42, saved, digest(saved)).mock_invocations == 1
