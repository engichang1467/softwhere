"""Sole-authority offline transport replacement tests."""

import pytest

from textaware.review_provider import reservation_nano
from textaware.review_transport_loss import journal
from tools.audit_machine_review import exposure_only, verify_log


def reserve(book, name, req="fixed"):
    book.start(name, "luna", "locate", "/v1/responses", req, 20)
    return book.chain


def settle(book, name):
    answer = dict(choice="unique", x=2, y=0, confidence=None, probabilities=None)
    usage = dict(input_tokens=20, output_tokens=3, input_tokens_details={})
    book.finish(name, "fixed", "gpt-6-luna", None, usage, 4000, answer, "digest")


def test_amendment_irreversible_and_unchanged(tmp_path):
    folder = tmp_path / "private"
    file = folder / "machine.sqlite"
    amount = reservation_nano("luna", "locate")
    with journal(folder, "pin", create=True) as b:
        reserve(b, "first")
        settle(b, "first")
        head = reserve(b, "second")
    with pytest.raises(ValueError), journal(folder, "pin"):
        pass
    for invalid in ("wrong", None):
        with pytest.raises(ValueError), journal(folder, "pin", cause="ConnectionResetError",
                                               expected_head=invalid):
            pass
    with pytest.raises(ValueError), journal(folder, "pin", cause="bad_answer",
                                           expected_head=head):
        pass
    with journal(folder, "pin", cause="ConnectionResetError", expected_head=head) as b:
        assert b.held == amount and b.permanent == amount
        assert b.outstanding() == {"second"} and set(b.history) == {"first"}
        with pytest.raises(ValueError):
            b.barrier("blind")
    with pytest.raises(ValueError), journal(folder, "pin") as b:
        reserve(b, "second", "changed")
    with pytest.raises(ValueError), journal(folder, "pin") as b:
        reserve(b, "different")
    with journal(folder, "pin") as b:
        reserve(b, "second")
        assert b.held == 2*amount
        settle(b, "second")
        assert b.held == amount and b.prices == 8000 and not b.outstanding()
        assert b.health()["replacements"] == 1
        head = b.chain
    with journal(folder, "pin") as b:
        assert set(b.history) == {"first", "second"} and b.held == amount
        assert verify_log(file, head)["permanent_nano"] == amount
        with pytest.raises(ValueError):
            reserve(b, "second")
    status = exposure_only(file)
    assert status["reservations"] == 3 and status["maximum_nano"] == amount + 8000


def test_failed_replacement_cannot_be_reissued(tmp_path):
    folder = tmp_path / "journal"
    with journal(folder, "pilot", create=True) as b:
        head = reserve(b, "missing")
    with journal(folder, "pilot", cause="ConnectionResetError", expected_head=head) as b:
        second = reserve(b, "missing")
    with pytest.raises(ValueError), journal(folder, "pilot", cause="ConnectionResetError",
                                           expected_head=second):
        pass
    with pytest.raises(ValueError), journal(folder, "pilot"):
        pass
    assert exposure_only(folder/"machine.sqlite")["maximum_nano"] == 2*1536000


def test_ten_is_a_lifetime_limit(tmp_path):
    folder = tmp_path / "journal"
    with journal(folder, "pilot", create=True) as b:
        head = reserve(b, "0")
    for i in range(10):
        with journal(folder, "pilot", cause="TimeoutError", expected_head=head) as b:
            reserve(b, str(i))
            settle(b, str(i))
            head = reserve(b, str(i+1))
    with pytest.raises(ValueError), journal(folder, "pilot", cause="TimeoutError",
                                           expected_head=head):
        pass
    assert exposure_only(folder/"machine.sqlite")["permanent_nano"] == 10*1536000
