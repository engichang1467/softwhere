"""Explicit opt-in to the machine-only review. No TPU or voting-service dependency."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
import threading

from textaware.machine_review import Review, identity
from textaware.review_transport_loss import INCIDENTS, incident_record, journal
from textaware.review_wire import RefusalError
from textaware.review_panel import Panel
from textaware.review_provider import OpenAI, _digest, _require, PilotHold


def emit(data):
    print(json.dumps(data, sort_keys=True), flush=True)


class GuardedTransport:
    """Block new submissions and token-count retries once any worker stops."""

    def __init__(self, client, stop):
        self.client, self.stop = client, stop
        self.observation = threading.local()

    def post(self, endpoint, body):
        _require(not self.stop.is_set(), "dispatch cancelled")
        self.observation.paid = None
        try:
            response = self.client.post(endpoint, body)
        except Exception as exc:
            if endpoint in ("/v1/responses", "/v1/decisions") and type(exc).__name__ in INCIDENTS:
                self.observation.paid = (_digest([endpoint, body]), exc)
            raise
        if endpoint in ("/v1/responses", "/v1/decisions"):
            self.observation.paid = (_digest([endpoint, body]), None)
        return response


class WitnessedReview(Review):
    """Remember only the failed paid call, never a counter or local validation error."""

    def submit(self, task):
        observation = self.transport.observation
        observation.paid = None
        try:
            super().submit(task)
        except Exception as exc:
            if observation.paid is not None:
                fingerprint, failure = observation.paid
                refused = failure is None and isinstance(exc, RefusalError) and task[2] == "verify"
                if failure is exc or refused:
                    with self.book.mutex:
                        key = self.key(*task)
                        pending = self.book.pending.get(key)
                        if pending and pending["request"] == fingerprint:
                            self.failed = (key, type(exc).__name__)
            raise

    def write_incident(self, directory):
        # Called after the executor has joined, while holding the journal writer lock.
        if not hasattr(self, "failed"):
            return
        key, cause = self.failed
        book = self.book
        if set(book.pending) != {key} or key in getattr(book, "lost", {}):
            return
        record = incident_record(book.study, book.chain, book.pending[key], book.seal, cause)
        dest = directory / ("incident-" + book.chain + ".json")
        with dest.open("x") as stream:
            json.dump(record, stream, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
        pin = _digest(record)
        emit(dict(incident_sha256=pin, journal_head=book.chain))
        return pin


def read_incident(directory, expected_head, expected_pin):
    _require(isinstance(expected_head, str) and len(expected_head) == 64 and
             all(c in "0123456789abcdef" for c in expected_head), "invalid incident head")
    src = directory / ("incident-" + expected_head + ".json")
    _require(not src.is_symlink() and src.is_file() and src.stat().st_size <= 4096,
             "missing reservation-bound incident")
    record = json.loads(src.read_bytes())
    _require(isinstance(record, dict) and record.get("cause") in INCIDENTS + ("RefusalError",),
             "invalid incident")
    _require(_digest(record) == expected_pin, "incident pin mismatch")
    return record


def run():
    os.umask(0o077)
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("action", choices=["dry", "initialize", "canary", "primary", "blind",
                                        "verify", "readback", "report", "certify", "replace"])
    ap.add_argument("--source", required=True, type=Path)
    ap.add_argument("--journal", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--private-env", type=Path)
    ap.add_argument("--accept-api-cap-usd", type=int)
    ap.add_argument("--study")
    ap.add_argument("--blind-seal")
    ap.add_argument("--journal-head")
    ap.add_argument("--loss-cause", choices=INCIDENTS)
    ap.add_argument("--refusal-log", type=Path)
    ap.add_argument("--incident-sha256")
    ap.add_argument("--aggregate", type=Path)
    args = ap.parse_args()
    action = args.action
    _require(args.aggregate is None or action in {"readback", "report"}, "aggregates offline only")
    _require(not args.refusal_log, "generic refusal logs cannot certify a pending reservation")
    evidence = None
    if action == "certify":
        evidence = read_incident(args.journal, args.journal_head, args.incident_sha256)
        _require(not args.loss_cause or args.loss_cause == evidence["cause"], "cause mismatch")
        args.loss_cause = evidence["cause"]
        if args.loss_cause == "RefusalError":
            _require(args.blind_seal, "missing Verify seal")
    else:
        _require(not args.loss_cause and not args.incident_sha256, "wrong loss operation")
    live = action in {"canary", "primary", "blind", "verify", "replace"}
    _require(1 <= args.workers <= 32, "worker count")
    _require(args.journal.resolve() != args.source.resolve(), "separate journal required")
    if live:
        _require(args.private_env and args.accept_api_cap_usd == 200, "explicit spend required")
    else:
        _require(not args.private_env and args.accept_api_cap_usd is None, "offline command")
    panel = Panel(args.source)
    study = identity(panel)
    if action == "dry":
        _require(not args.journal.exists(), "choose the intended new journal")
        # Validate every blind request shape without constructing a single marked image.
        from textaware.review_wire import build_request

        def check(pair):
            row = panel.rows[pair]
            png = panel.image(2*pair)
            count = 0
            for side in (0, 1):
                for r in ("luna", "astra"):
                    for s in ("describe", "locate"):
                        _, q = build_request(r, s, text=row["expressions"][side]["text"],
                                             width=row["size"][0], height=row["size"][1],
                                             image_png=png if s == "locate" else None)
                        parts = q["input"][0]["content"]
                        _require(len(parts) == 1 + int(s == "locate"), "blind payload")
                        count += 1
            return count
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            checked = sum(pool.map(check, range(len(panel.rows))))
        emit(dict(study=study, checked=checked, expressions=len(panel.ids), live_calls=0))
        return
    _require(args.study == study, "wrong run pin")
    with journal(args.journal, study, create=action == "initialize",
                 cause=args.loss_cause, expected_head=args.journal_head,
                 expected_seal=args.blind_seal, evidence=evidence) as book:
        review = WitnessedReview(panel, book)
        if args.loss_cause == "RefusalError":
            _require(review.checked and book.seal == args.blind_seal, "check blind seal")
        if live:
            _require(args.journal_head == book.chain, "reconcile previous journal first")
            _require((action == "replace") == bool(book.outstanding()), "isolated recovery required")
            if action == "verify" or (action == "replace" and book.seal):
                _require(book.seal and args.blind_seal == book.seal, "wrong release pin")
            elif action not in ("canary", "replace"):
                _require(all((i, "luna", s) in review.answers
                             for i in range(16) for s in ("describe", "locate")), "canary first")
            # Verify all completed request digests offline before extending the journal.
            if book.history:
                review.readback(args.workers)
            review.transport = GuardedTransport(OpenAI(args.private_env), book.stop)
            try:
                if action == "replace":
                    key, = book.outstanding()
                    review.submit(review.keys[key])
                    _require(not book.outstanding(), "replacement hold")
                elif action == "verify":
                    review.verify(args.workers, emit)
                else:
                    review.blind(args.workers, emit, canary=action == "canary",
                                 primary=action == "primary")
            except Exception:
                review.write_incident(args.journal)
                raise
        elif action in {"readback", "report"}:
            review.readback(args.workers)
            from tools.audit_machine_review import audit
            verified = audit(panel, review, args.journal / "machine.sqlite")
            if args.aggregate is not None:
                with args.aggregate.open("x") as out:
                    json.dump(verified, out, sort_keys=True, indent=2)
        summary = review.health()
        if action != "initialize":
            summary.update(book.health())
            summary["slots"] = summary["receipts"]
            summary["receipts"] -= len(book.refusals)
        if action == "report":
            keep = [all(a[-1] for a in item.values()) for item in review.decisions()]
            summary.update(accepted=sum(keep), withheld=len(keep)-sum(keep),
                           photos=sum(a and b for a, b in zip(keep[::2], keep[1::2], strict=True)))
        # Operator-only pin. Never publish stdout verbatim.
        emit(dict(**summary, blind_seal=book.seal, journal_head=book.chain))


if __name__ == "__main__":
    try:
        run()
    except Exception as exc:
        status = str(exc) if isinstance(exc, PilotHold) else type(exc).__name__
        emit({"hold": status})
        sys.exit(2)
