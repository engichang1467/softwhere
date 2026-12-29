"""Synthetic blinding, retry, geometry and restart checks for Issue #86."""

from dataclasses import replace
from fractions import Fraction
import json
import socket
import subprocess
import sys

import pytest

from textaware.review_contract import (
    Journal, MockBilling, SEATS, STAGES, Vote, digest, original_pixel, scenes,
)
from tools.refclef_review_tutorial import exercise, main

A, B = SEATS


def vote(journal, seat, stage, choice, **kwargs):
    ticket = journal.next_card(seat, stage)["ticket"]
    return Vote(ticket, seat, stage, choice, **kwargs)


def accept(journal, event):
    assert journal.submit(event, revision=journal.revision)


def described():
    j = Journal()
    for seat in SEATS:
        for _ in scenes():
            accept(j, vote(j, seat, "describe", "fine"))
    return j


def test_every_card_is_allowlisted_and_in_order():
    j = Journal()
    for stage in STAGES:
        for seat in SEATS:
            for t in scenes():
                card = j.next_card(seat, stage)
                assert card["text"] == t.text
                assert len(card["ticket"]) == 24
                keys = {"ticket", "text"}
                if stage != "describe":
                    keys |= {"pixels", "original_size"}
                    assert card["pixels"] == t.pixels and card["original_size"] == (12, 6)
                if stage == "verify":
                    keys |= {"mask_box", "previous", "original_click"}
                    assert card["previous"] == "multiple" and card["original_click"] is None
                    assert card["mask_box"] == t.box
                assert set(card) == keys
                accept(j, vote(j, seat, stage, "fine" if stage == "describe" else "multiple"))
            with pytest.raises(ValueError):
                j.next_card(seat, stage)
    assert j.stage is None
    assert j.reconciliation()["flagged_targets"] == 4


def test_global_barrier_applies_to_reads_and_writes():
    j = described()
    ticket = j.next_card(A, "locate")["ticket"]
    for seat, count in [(A, 4), (B, 3)]:
        for _ in range(count):
            accept(j, vote(j, seat, "locate", "multiple"))
    before = j.snapshot()
    for seat in SEATS:
        with pytest.raises(ValueError, match="stage locked"):
            j.next_card(seat, "verify")
        with pytest.raises(ValueError, match="stage locked"):
            j.submit(Vote(ticket, seat, "verify", "multiple"), revision=15)
    with pytest.raises(ValueError, match="incomplete"):
        j.reconciliation()
    assert before == j.snapshot()
    accept(j, vote(j, B, "locate", "unique", point=(8, 2), display=(12, 6), clockwise=0))
    assert j.stage == "verify"


def test_retry_and_independent_seats():
    j = Journal()
    a = vote(j, A, "describe", "both")
    b = vote(j, B, "describe", "fine")
    accept(j, a)
    with pytest.raises(ValueError, match="stale"):
        j.submit(b, revision=0)
    accept(j, b)
    before = j.snapshot()
    assert not j.submit(a, revision=0)
    for other in (replace(a, choice="fine"), replace(a, schema="other"), replace(a, seat="C"),
                  replace(a, origin="machine"), replace(a, origin="human"),
                  replace(a, choice="unknown"), replace(a, ticket="unassigned")):
        with pytest.raises(ValueError):
            j.submit(other, revision=j.revision)
    with pytest.raises(ValueError):
        j.submit({"ticket": a.ticket, "score": 1}, revision=2)
    with pytest.raises(ValueError):
        j.submit(vote(j, A, "describe", "fine"), revision=True)
    assert j.snapshot() == before
    with pytest.raises(ValueError, match="out of order"):
        j.submit(Vote(_later_ticket(), B, "describe", "fine"), revision=2)


def _later_ticket():
    j = Journal()
    for _ in range(2):
        accept(j, vote(j, B, "describe", "fine"))
    return j.next_card(B, "describe")["ticket"]


@pytest.mark.parametrize("field", [
    "score", "mask_box", "companion", "prediction", "peer", "role", "release", "answer",
])
def test_forbidden_fields_even_after_resealing(field):
    doc = described().snapshot()
    doc["events"][0]["response"][field] = "not permitted"
    with pytest.raises(ValueError, match="extra"):
        Journal.restore(42, doc, digest(doc))


def test_reveal_never_upgrades_abstentions_or_changes_a_click():
    j = described()
    for seat in SEATS:
        for choice in ["multiple", "unidentifiable", "invalid"]:
            accept(j, vote(j, seat, "locate", choice))
        accept(j, vote(j, seat, "locate", "unique", point=(6, 6), display=(12, 24), clockwise=90))
    frozen = j.snapshot()
    for seat in SEATS:
        for choice in ["multiple", "unidentifiable", "invalid"]:
            with pytest.raises(ValueError, match="upgrade"):
                j.submit(vote(j, seat, "verify", "accept"), revision=j.revision)
            accept(j, vote(j, seat, "verify", choice))
        page = j.next_card(seat, "verify")
        assert page["original_click"] == (3, 2)
        assert page["mask_box"] == (7, 1, 10, 4)
        accept(j, vote(j, seat, "verify", "accept" if seat == A else "mismatch"))
    assert j.snapshot()["events"][:16] == frozen["events"]
    audit = j.reconciliation()
    assert audit["accepted_clicks_outside"] == 1
    assert audit["reasons"]["disagree_verify"] == 1
    assert audit["flagged_targets"] == 4 and audit["flagged_photos"] == 2


@pytest.mark.parametrize("rotation,display,point", [
    (0, (24, 12), (6, 4)), (90, (12, 24), (6, 6)), (180, (24, 12), (16, 6)),
    (270, (12, 24), (4, 16)), (0, (9, 4), (2, 1)),
])
def test_display_maps_to_stored_pixel(rotation, display, point):
    assert original_pixel(point, display, (12, 6), clockwise=rotation) == (3, 2)


@pytest.mark.parametrize("angle", [0, 90, 180, 270])
def test_normalized_center_inverse_before_flooring(angle):
    # Independent continuous-coordinate reference, including exact grid lines.
    for width, height in ((6, 3), (3, 6), (9, 4), (1, 1), (13, 7)):
        for x in range(width):
            for y in range(height):
                u = Fraction(2 * x + 1, 2 * width)
                v = Fraction(2 * y + 1, 2 * height)
                a, b = {0: (u, v), 90: (v, 1 - u), 180: (1 - u, 1 - v), 270: (1 - v, u)}[angle]
                expected = (int(a * 12), int(b * 6))
                assert original_pixel((x, y), (width, height), (12, 6), clockwise=angle) == expected


def test_boundary_click_stays_in_right_mask_after_restore():
    j = described()
    for seat in SEATS:
        for i in range(4):
            point = (4, 2) if i < 2 else (2, 1)
            accept(j, vote(j, seat, "locate", "unique", point=point, display=(6, 3), clockwise=180))
    saved = json.loads(json.dumps(j.snapshot()))
    j = Journal.restore(42, saved, digest(saved))
    for seat in SEATS:
        for i in range(4):
            card = j.next_card(seat, "verify")
            assert card["original_click"] == ((3, 1) if i < 2 else (7, 3))
            accept(j, vote(j, seat, "verify", "accept"))
    assert j.reconciliation()["accepted_clicks_outside"] == 0


@pytest.mark.parametrize("angle,corner", [(0, (0, 0)), (90, (0, 5)), (180, (11, 5)), (270, (11, 0))])
def test_corners_and_half_open_geometry(angle, corner):
    assert original_pixel((0, 0), (24, 24), (12, 6), clockwise=angle) == corner
    left, _, right, _ = scenes()
    assert left.contains((2, 1)) and not left.contains((5, 1))
    assert right.contains((9, 3)) and not right.contains((9, 4))
    assert not any(left.contains((x, y)) and right.contains((x, y))
                   for x in range(12) for y in range(6))


@pytest.mark.parametrize("xy", [(-1, 0), (24, 2), (8, 12), (False, 0), (0.25, 1), (1,), None, [0, 1]])
def test_invalid_point_not_clamped(xy):
    j = described()
    with pytest.raises(ValueError):
        accept(j, vote(j, A, "locate", "unique", point=xy, display=(24, 12), clockwise=0))
    assert j.revision == 8


def test_missing_or_extra_transform_rejected():
    j = described()
    for event in [
        vote(j, A, "locate", "unique", point=(1, 1), display=(12, 6)),
        vote(j, A, "locate", "unique", point=(1, 1), display=(12, 6), clockwise=45),
        vote(j, A, "locate", "unique", point=(1, 1), display=(0, 6), clockwise=0),
        vote(j, A, "locate", "multiple", point=(1, 1), display=(12, 6), clockwise=0),
    ]:
        with pytest.raises(ValueError):
            accept(j, event)
    initial = vote(j, A, "locate", "unique", point=(0, 2), display=(12, 6), clockwise=0)
    accept(j, initial)
    with pytest.raises(ValueError):
        j.submit(replace(initial, point=(False, 2)), revision=8)


def test_interrupted_journal_restores_only_expected_history():
    j = described()
    v = vote(j, A, "locate", "unique", point=(6, 6), display=(12, 24), clockwise=90)
    accept(j, v)
    state = json.loads(json.dumps(j.snapshot()))
    pin = digest(state)
    resumed = Journal.restore(42, state, pin)
    assert not resumed.submit(v, revision=8)
    assert digest(resumed.snapshot()) == pin
    assert resumed.next_card(A, "locate") == j.next_card(A, "locate")
    assert len({r["event_id"] for r in state["events"]}) == 9
    with pytest.raises(ValueError, match="manifest"):
        Journal.restore(43, state, pin)
    with pytest.raises(ValueError, match="digest"):
        Journal.restore(42, dict(state, events=state["events"][:-1]), pin)
    for bad in (dict(state, events={}), dict(state, events=state["events"] * 2)):
        with pytest.raises(ValueError):
            Journal.restore(42, bad, digest(bad))
    for field, value in [("event_id", "replaced"), ("original_size", [6, 12]), ("original_click", [9, 2])]:
        changed = json.loads(json.dumps(state))
        changed["events"][-1][field] = value
        with pytest.raises(ValueError, match="changed"):
            Journal.restore(42, changed, digest(changed))


def test_mock_billing_is_independent_of_votes():
    mock = MockBilling()
    assert mock.record("key", {"text": "a"})
    assert not mock.record("key", {"text": "a"})
    with pytest.raises(ValueError, match="changed"):
        mock.record("key", {"text": "b"})
    with pytest.raises(ValueError):
        mock.record("", {})
    assert mock.count == 1


def test_synthetic_controls_and_zero_network(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("unexpected network access")

    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    r = exercise(42)
    assert r == exercise(42)
    assert r["events"] == r["unchanged_retries"] == 24
    assert r["flagged_targets"] == 2 and r["flagged_photos"] == 1
    assert r["accepted_clicks_outside"] == 2
    assert len(set(r["rejected"])) == 6 and r["mock_receipts"] == 1
    assert not r["released"]
    assert r["provider_calls"] == r["human_votes"] == r["training_updates"] == 0
    assert r["manifest_sha256"] == "bef588b07b3f1f942896cad7e2a25dbca6bfcd241ab1830cbd9f23e8160ce6ca"
    assert r["journal_sha256"] == "1ee5428ae30f9466b92031d7367ec8541912b0a2a4d6d0e44eb0bf717d75bc2f"
    assert exercise(43)["manifest_sha256"] != r["manifest_sha256"]


def test_cli_two_clean_processes_and_no_real_data_mode():
    cmd = [sys.executable, "-m", "tools.refclef_review_tutorial", "--synthetic", "--seed", "42", "--check"]
    stdout = subprocess.check_output(cmd)
    assert stdout == subprocess.check_output(cmd)
    assert json.loads(stdout) == exercise(42)
    for argv in ([], ["--synthetic", "--data", "unapproved"], ["--synthetic", "--provider", "api"]):
        with pytest.raises(SystemExit):
            main(argv)
