"""Explicit opt-in to the machine-only review. No TPU or voting-service dependency."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys

from textaware.machine_review import Review, identity
from textaware.review_transport_loss import INCIDENTS, journal
from textaware.review_panel import Panel
from textaware.review_provider import OpenAI, _require, PilotHold


def emit(data):
    print(json.dumps(data, sort_keys=True), flush=True)


class GuardedTransport:
    """Block new submissions and token-count retries once any worker stops."""

    def __init__(self, client, stop):
        self.client, self.stop = client, stop

    def post(self, endpoint, body):
        _require(not self.stop.is_set(), "dispatch cancelled")
        return self.client.post(endpoint, body)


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
    ap.add_argument("--aggregate", type=Path)
    args = ap.parse_args()
    action = args.action
    _require(args.aggregate is None or action in {"readback", "report"}, "aggregates offline only")
    if args.refusal_log:
        _require(action == "certify" and not args.loss_cause and args.blind_seal,
                 "offline Verify refusal only")
        last = args.refusal_log.read_bytes().splitlines()[-1]
        _require(json.loads(last) == {"hold": "RefusalError"}, "missing refusal evidence")
        args.loss_cause = "RefusalError"
    _require((action == "certify") == bool(args.loss_cause), "wrong loss operation")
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
                 expected_seal=args.blind_seal) as book:
        review = Review(panel, book)
        if args.refusal_log:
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
            if action == "replace":
                key, = book.outstanding()
                review.submit(review.keys[key])
                _require(not book.outstanding(), "replacement hold")
            elif action == "verify":
                review.verify(args.workers, emit)
            else:
                review.blind(args.workers, emit, canary=action == "canary",
                             primary=action == "primary")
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
