"""Offline synthetic checks for Issue #86. Never loads the operator environment."""

from io import BytesIO
import json
from concurrent.futures import ThreadPoolExecutor

from PIL import Image
import pytest

from textaware import review_journal as log
from textaware.machine_review import Review, identity
from textaware.review_contract import CHOICES
from textaware.review_panel import flags, outcome, routing
from textaware.review_provider import reservation_nano, usage_nano
from textaware.review_wire import build_request, parse_answer


class Tiny:
    pin = "offline-v1"
    ids = ("alpha", "beta", "gamma", "delta")

    def __init__(self):
        self.rows = [{"size": [100, 60], "expressions": [
            {"text": f"left {j}", "box": [0, 1, 4, 8]},
            {"text": f"right {j}", "box": [9, 0, 13, 6]}]} for j in range(2)]
        self.marks = []

    def image(self, i, *, marked=False):
        if marked:
            self.marks.append(i)
        buf = BytesIO()
        Image.new("RGB", (100, 60), (i, 0, int(marked))).save(buf, "PNG")
        return buf.getvalue()


class Fake:
    def __init__(self, crash=False):
        self.calls = []
        self.crash = crash

    def post(self, path, body):
        if path == "/v1/responses/input_tokens":
            return {"object": "response.input_tokens", "input_tokens": 17}
        self.calls.append((path, body))
        if self.crash:
            raise TimeoutError()
        raw = {"model": body["model"], "usage": dict(input_tokens=17, output_tokens=2)}
        decision = path == "/v1/decisions"
        stage = body["questions"][0]["name"] if decision else body["text"]["format"]["name"]
        choice = dict(describe="fine", locate="unique", verify="accept")[stage]
        if decision:
            probs = [dict(value=k, probability=float(choice == k)) for k in CHOICES[stage]]
            raw["answers"] = [dict(name=stage, type="choice", choice=choice, confidence=.6,
                                   probabilities=probs)]
        else:
            assert body["store"] is False and body["max_output_tokens"] == 2048
            data = {"choice": choice}
            if stage == "locate":
                data.update(x=1 if "luna" in body["model"] else 10, y=2)
            part = dict(type="output_text", text=json.dumps(data))
            raw.update(status="completed", output=[dict(type="message", role="assistant",
                                                        content=[part])])
        return raw


def silent(_):
    pass


def test_lock_restore_and_request_isolation(tmp_path):
    p, f, directory = Tiny(), Fake(), tmp_path / "run"
    with log.journal(directory, identity(p), create=True) as b:
        r = Review(p, b, f)
        jobs = [(i, "luna", s) for i in range(4) for s in ("describe", "locate")]
        r.batch(jobs[:7], 3, silent)
        with pytest.raises(ValueError):
            r.proof()
        with pytest.raises(ValueError):
            r.assignment(0, "luna", "verify")
        assert not p.marks
        before = r.assignment(0, "luna", "locate")
        p.rows[0]["expressions"][0]["box"] = [24, 0, 44, 14]
        assert before == r.assignment(0, "luna", "locate")
        assert "alpha" not in str(before) and "right 0" not in str(before)
    with log.journal(directory, identity(p)) as b:
        r = Review(p, b, f)
        with pytest.raises(ValueError):
            r.verify(1, silent)
        r.blind(4, silent, primary=True)
        assert len(f.calls) == 8 and not p.marks
        r.blind(4, silent)
        assert len(f.calls) == 16 and not p.marks
        assert r.routes == {0, 1, 2, 3} and b.seal and not b.held
        with pytest.raises(ValueError):
            b.barrier("tampered")
    with log.journal(directory, identity(p)) as b:
        r = Review(p, b, f)
        for role, x in (("luna", 1), ("astra", 10)):
            _, q, _ = r.assignment(0, role, "verify")
            parts = q["input"][0]["content"]
            assert len(parts) == 3
            assert json.loads(parts[-1]["text"].split(": ", 1)[1])["x"] == x
        r.verify(4, silent)
        r.verify(2, silent)
        assert len(f.calls) == 24 and b.done and b.prices <= b.peak <= log.LIMIT_NANO
    with log.journal(directory, identity(p)) as b:
        assert Review(p, b).readback()["receipts"] == 24
    with pytest.raises(ValueError), log.journal(directory, "other-study"):
        pass


def test_crash_preserves_hold(tmp_path):
    p, f = Tiny(), Fake(crash=True)
    with log.journal(tmp_path/"study", identity(p), create=True) as b:
        with pytest.raises(TimeoutError):
            Review(p, b, f).submit((0, "luna", "describe"))
        assert b.held == reservation_nano("luna", "describe") and b.stop.is_set()
    with pytest.raises(ValueError), log.journal(tmp_path/"study", identity(p)):
        pass
    assert len(f.calls) == 1


@pytest.mark.parametrize("same_slot", [True, False])
def test_atomic_holds(tmp_path, monkeypatch, same_slot):
    cap = reservation_nano("astra", "locate")
    monkeypatch.setattr(log, "LIMIT_NANO", cap * (2 if same_slot else 1))
    with log.journal(tmp_path/"study", "study", create=True) as b:
        def start(i):
            try:
                b.start(str(i), "astra", "locate", "/v1/responses", "pin", 30)
                return True
            except ValueError:
                return False
        with ThreadPoolExecutor(max_workers=2) as pool:
            assert sum(pool.map(start, [0, 0 if same_slot else 1])) == 1
        assert b.held == cap and len(b.pending) == 1


def test_real_mask_required_and_abstention_final(monkeypatch):
    import numpy as np
    pixels = np.zeros((4, 4), dtype="uint8")
    pixels[2, 2] = 1
    monkeypatch.setattr("textaware.review_panel.foreground",
                        lambda row, side: pixels if side == 0 else pixels.T * 0)
    def check(locate):
        return outcome({"size": [4, 4]}, 0, {"choice": "fine"}, locate, {"choice": "accept"})
    assert check(dict(choice="unique", x=2, y=2)) == ("own", True)
    assert check(dict(choice="unique", x=1, y=1)) == ("neither", False)
    assert check(dict(choice="multiple")) == ("no_point", False)
    with pytest.raises(ValueError):
        check(dict(choice="unique", x=-1, y=2))


def test_boundary_rules_and_usage():
    d = dict(probabilities={"a": .55, "b": .30, "c": .15}, confidence=.8)
    loc = dict(choice="unique", x=0, y=0)
    assert not any(flags(d, loc, False).values())
    assert flags(d, dict(choice="invalid"), False)["nonunique"]
    p = Tiny()
    for r in p.rows:
        r["size"] = [80, 60]
    history = {(i, "luna", s): (d if s == "describe" else dict(loc, x=x))
               for i, x in enumerate([0, 3, 0, 4]) for s in ("describe", "locate")}
    assert [i for i, f in routing(p, history).items() if any(f.values())] == [0, 1]
    bill = dict(input_tokens=30, output_tokens=10, output_tokens_details={"reasoning_tokens": 8},
                input_tokens_details={"cached_tokens": 5, "cache_write_tokens": 2})
    assert usage_nano("astra", "locate", bill) == 23*8000 + 5*400 + 2*10000 + 10*40000
    assert usage_nano("luna", "verify", bill) == 23*100 + 5*10 + 2*125
    with pytest.raises(ValueError):
        usage_nano("astra", "verify", {**bill, "output_tokens": 2049})


def test_malformed_point_and_probability_tie():
    p, f = Tiny(), Fake()
    args = dict(width=100, height=60)
    endpoint, body = build_request("luna", "locate", text="target", **args, image_png=p.image(0))
    reply = f.post(endpoint, body)
    part = reply["output"][0]["content"][0]
    for x in [False, -1, 100, None, 3.14]:
        part["text"] = json.dumps(dict(choice="unique", x=x, y=3))
        with pytest.raises(ValueError):
            parse_answer("luna", "locate", reply, **args)
    response = f.post(*build_request("luna", "describe", text="target", **args))
    for v in response["answers"][0]["probabilities"]:
        v["probability"] = .25
    assert parse_answer("luna", "describe", response, **args)["choice"] == "tie"
    response["answers"][0]["probabilities"][0]["probability"] = .65
    with pytest.raises(ValueError):
        parse_answer("luna", "describe", response, **args)


def test_cancel_token_count_before_retry(monkeypatch):
    import threading

    from tools.refclef_machine_review import GuardedTransport
    from textaware.review_provider import count_input, PilotHold

    stop = threading.Event()
    class Transient:
        attempts = 0

        def post(self, path, body):
            self.attempts += 1
            raise PilotHold("provider HTTP status 503")

    client = Transient()
    monkeypatch.setattr("textaware.review_provider.time.sleep", lambda _: stop.set())
    body = dict.fromkeys(["model", "instructions", "input", "reasoning", "text"])
    with pytest.raises(PilotHold, match="cancelled"):
        count_input(GuardedTransport(client, stop), body)
    assert client.attempts == 1


def test_independent_review_and_placement(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace
    import numpy as np
    from tools.audit_machine_review import audit, exposure_only

    p = Tiny()
    left = np.zeros((60, 100), dtype="uint8")
    left[1:8, 0:4] = 1
    left[2, 1] = 0
    right = np.zeros_like(left)
    right[1:6, 9:13] = 1
    for row in p.rows:
        row["masks"] = [left, right]
    monkeypatch.setitem(sys.modules, "pycocotools",
                        SimpleNamespace(mask=SimpleNamespace(decode=lambda mask: mask.copy())))
    monkeypatch.setattr("textaware.review_panel.foreground", lambda row, side: row["masks"][side])
    directory = tmp_path / "study"
    with log.journal(directory, identity(p), create=True) as book:
        r = Review(p, book, Fake())
        r.blind(2, silent)
        r.verify(2, silent)
        ledger = directory / "machine.sqlite"
        result = audit(p, r, ledger)
        assert result["finished"] == 24 and result["locked"] == 16
        assert result["stages"]["luna_placement"]["neither"] == 4
        assert result["stages"]["astra_placement"] == {"companion": 2, "own": 2}
        assert result["accepted"] == 0 and result["photo_passes"] == {"0": 2}
        assert exposure_only(ledger)["maximum_nano"] == book.prices
        left[2, 1] = 1
        for d, v in (("tie", "accept"), ("fine", "tie")):
            assert outcome(p.rows[0], 0, {"choice": d}, dict(choice="unique", x=1, y=2),
                           {"choice": v}) == ("own", False)


def test_pending_diagnostic_never_resumes(tmp_path):
    from tools.audit_machine_review import exposure_only
    with log.journal(tmp_path / "study", "s", create=True) as book:
        book.start("slot", "astra", "locate", "/v1/responses", "fingerprint", 30)
    report = exposure_only(tmp_path / "study" / "machine.sqlite")
    assert report["pending"] == 1
    assert report["maximum_nano"] == report["max_unsettled_nano"] == 122880000
    with pytest.raises(ValueError), log.journal(tmp_path / "study", "s"):
        pass


@pytest.mark.parametrize("choice", ["multiple", "accept"])
def test_reject_false_tie_resolution(choice):
    from tools.audit_machine_review import validate_normalized
    v = dict(choice="tie", x=None, y=None, confidence=.5,
             probabilities={"accept": .5, "multiple": .5, "unidentifiable": 0,
                            "mismatch": 0, "invalid": 0})
    validate_normalized("luna", "verify", v)
    with pytest.raises(ValueError):
        validate_normalized("luna", "verify", {**v, "choice": choice})


def test_verify_refusal_withhold_never_retry(tmp_path, monkeypatch):
    import numpy as np
    import sys
    from types import SimpleNamespace
    from tools.audit_machine_review import audit
    from textaware.machine_review import Review, identity
    from textaware.review_wire import RefusalError
    from textaware.review_transport_loss import journal

    from tools.refclef_machine_review import GuardedTransport, WitnessedReview, read_incident

    p, f = Tiny(), Fake()
    left = np.zeros((60, 100), dtype="uint8")
    left[1:8, 0:4] = 1
    right = np.zeros_like(left)
    right[1:6, 9:13] = 1
    for row in p.rows:
        row["masks"] = [left, right]
    monkeypatch.setitem(sys.modules, "pycocotools",
                        SimpleNamespace(mask=SimpleNamespace(decode=lambda m: m.copy())))
    monkeypatch.setattr("textaware.review_panel.foreground", lambda row, side: row["masks"][side])
    folder = tmp_path / "run"
    with journal(folder, identity(p), create=True) as b:
        r = WitnessedReview(p, b, GuardedTransport(f, b.stop))
        r.blind(1, silent)
        seal = b.seal
        orig = f.post

        def decline(endpoint, body):
            raw = orig(endpoint, body)
            raw["answers"] = [dict(type="refusal")]
            return raw

        f.post = decline
        with pytest.raises(RefusalError):
            r.submit((0, "luna", "verify"))
        head = b.chain
        pin = r.write_incident(folder)
        evidence = read_incident(folder, head, pin)
        f.post = orig
    with pytest.raises(ValueError), journal(folder, identity(p), cause="RefusalError",
                                           expected_head=head, expected_seal="invalid", evidence=evidence):
        pass
    with journal(folder, identity(p), cause="RefusalError",
                 expected_head=head, expected_seal=seal, evidence=evidence) as b:
        assert not b.outstanding() and len(b.refusals) == 1
        r = Review(p, b, f)
        r.verify(2, silent)
        assert len(f.calls) == 24 and b.permanent == reservation_nano("luna", "verify")
    with journal(folder, identity(p)) as b:
        r = Review(p, b)
        assert r.book.seal == seal
        result = audit(p, r, folder/"machine.sqlite")
        assert result["refusals"] == {"luna_verify": 1}
        assert result["stages"]["luna_verify"]["withheld_refusal"] == 1
        assert not list(r.decisions())[0]["luna"][-1]
        assert result["finished"] == 24


def test_blind_refusal_cannot_close_a_slot(tmp_path):
    from textaware.review_transport_loss import journal
    folder = tmp_path / "run"
    with journal(folder, "test", create=True) as b:
        b.start("x", "luna", "locate", "/v1/responses", "original", 42)
        head = b.chain
    with pytest.raises(ValueError), journal(folder, "test", cause="RefusalError", expected_head=head):
        pass


def test_witness_is_bound_to_paid_reservation(tmp_path):
    from textaware.review_transport_loss import journal
    from tools.refclef_machine_review import GuardedTransport, WitnessedReview, read_incident

    p, f, folder = Tiny(), Fake(crash=True), tmp_path / "stopped"
    with journal(folder, identity(p), create=True) as book:
        review = WitnessedReview(p, book, GuardedTransport(f, book.stop))
        with pytest.raises(TimeoutError):
            review.submit((0, "luna", "describe"))
        head = book.chain
        pin = review.write_incident(folder)
    with pytest.raises(ValueError):
        read_incident(folder, head, "stale")
    evidence = read_incident(folder, head, pin)
    for changed in [None, {"hold": "TimeoutError"}] + [
        dict(evidence, **{field: "different"}) for field in evidence
    ]:
        with pytest.raises(ValueError, match="evidence mismatch"), journal(
            folder, identity(p), cause="TimeoutError", expected_head=head, evidence=changed
        ):
            pass
    with journal(folder, identity(p), cause="TimeoutError", expected_head=head,
                 evidence=evidence) as book:
        assert book.outstanding() == {evidence["key"]}


def test_count_error_is_not_dispatch_evidence(tmp_path):
    from tools.refclef_machine_review import GuardedTransport, WitnessedReview

    class BrokenCounter:
        def post(self, endpoint, body):
            assert endpoint.endswith("input_tokens")
            raise TimeoutError()

    p = Tiny()
    folder = tmp_path / "counter"
    with log.journal(folder, identity(p), create=True) as book:
        review = WitnessedReview(p, book, GuardedTransport(BrokenCounter(), book.stop))
        with pytest.raises(TimeoutError):
            with pytest.MonkeyPatch.context() as mp:
                mp.setattr("textaware.review_provider.time.sleep", lambda _: None)
                review.submit((0, "luna", "locate"))
        assert not book.pending and review.write_incident(folder) is None
        assert not list(folder.glob("incident-*.json"))
