"""Issue #86 machine review. No human service, model training or panel-release functions."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import time

from textaware.review_panel import outcome, routing
from textaware.review_provider import (
    _digest, _receipt, _require, count_input, LIMIT_NANO,
)
from textaware.review_wire import build_request, parse_answer, _validate_model


def code_digest():
    directory = Path(__file__).parent
    files = ("machine_review", "review_contract", "review_wire", "review_panel",
             "review_journal", "review_provider")
    return _digest([(f, sha256((directory / (f + ".py")).read_bytes()).hexdigest())
                    for f in files])


def identity(panel):
    return _digest(["refclef-machine-v1", panel.pin, code_digest(), LIMIT_NANO])


class Review:
    def __init__(self, panel, book, transport=None):
        self.panel, self.book, self.transport = panel, book, transport
        self.answers, self.routes = {}, None
        _require(book.study == identity(panel), "study mismatch")
        self.indices = range(len(panel.ids))
        self.keys = {_digest([ticket, role, stage]): (i, role, stage)
                     for i, ticket in enumerate(panel.ids)
                     for role in ("luna", "astra") for stage in ("describe", "locate", "verify")}
        _require(len(self.keys) == 6 * len(panel.ids), "duplicate assignment")
        for key, item in book.history.items():
            _require(key in self.keys, "unexpected slot")
            index, role, stage = self.keys[key]
            _require((role, stage) == (item["role"], item["stage"]), "misbound receipt")
            self.answers[index, role, stage] = item["answer"]
        self.checked = False
        self.reconcile()

    def key(self, i, role, stage):
        return _digest([self.panel.ids[i], role, stage])

    def required(self):
        return {(i, r, s) for i in self.indices for r in ("luna", "astra")
                if r == "luna" or (self.routes is not None and i in self.routes)
                for s in ("describe", "locate")}

    def proof(self):
        blind = self.required()
        _require(self.routes is not None and not self.book.pending and
                 blind == {a for a in self.answers if a[2] != "verify"}, "incomplete blind panel")
        return _digest([self.book.study, sorted(self.routes),
                        [self.book.history[self.key(*a)] for a in sorted(blind)]])

    def reconcile(self):
        """Reconstruct routes and the complete blind barrier before any Verify access."""
        lunar = {(i, "luna", s) for i in self.indices for s in ("describe", "locate")}
        if lunar <= self.answers.keys():
            self.routes = {i for i, f in routing(self.panel, self.answers).items() if any(f.values())}
        allowed = self.required()
        if self.book.seal is not None:
            _require(self.book.seal == self.proof(), "changed global lock")
            self.checked = True
            allowed |= {(i, role, "verify") for i, role, _ in list(allowed)}
        _require(self.answers.keys() <= allowed, "unassigned receipt")
        _require(not self.book.done or self.answers.keys() == allowed, "partial final journal")

    def assignment(self, i, role, stage):
        _require(i in self.indices and role in ("luna", "astra")
                 and stage in ("describe", "locate", "verify"), "unknown assignment")
        if role == "astra":
            _require(self.routes is not None and i in self.routes, "unrouted")
        prior = None
        if stage == "verify":
            _require(self.checked and self.book.seal is not None, "early reveal")
            prior = self.answers[i, role, "locate"]
        row = self.panel.rows[i // 2]
        w, h = row["size"]
        png = None if stage == "describe" else self.panel.image(i, marked=stage == "verify")
        path, body = build_request(role, stage, text=row["expressions"][i % 2]["text"],
                                   width=w, height=h, image_png=png, previous=prior)
        return path, body, dict(width=w, height=h, previous=prior)

    def submit(self, task):
        i, role, stage = task
        book = self.book
        if book.stop.is_set():
            return
        try:
            key = self.key(*task)
            path, body, context = self.assignment(*task)
            fingerprint = _digest([path, body])
            if key in book.history:
                _require(book.history[key]["request"] == fingerprint, "changed payload")
                return
            _require(self.transport is not None, "offline mode")
            count = count_input(self.transport, body) if path == "/v1/responses" else None
            book.start(key, role, stage, path, fingerprint, count)
            raw = self.transport.post(path, body)
            model = raw.get("model", body["model"])
            _validate_model(role, model)
            usage, nano = _receipt(role, stage, raw["usage"])
            answer = parse_answer(role, stage, raw, **context)
            provider_id = _digest(raw["id"]) if raw.get("id") else None
            book.finish(key, fingerprint, model, provider_id, usage, nano, dict(answer), _digest(raw))
            self.answers[task] = dict(answer)
        except BaseException:
            book.stop.set()
            raise

    def check_projection(self):
        # Conservative sensitivity. Before routing, assume every prompt will be rechecked.
        # Use the previous panel's whole-workflow average for any unobserved role.
        costs, counts = Counter(), Counter()
        for receipt in self.book.history.values():
            pair = receipt["role"], receipt["stage"]
            costs[pair] += receipt["nano"]
            counts[pair] += 1
        projected = 0
        for role, fallback in (("luna", 181_547), ("astra", 11_732_206)):
            n = len(self.indices) if role == "luna" or self.routes is None else len(self.routes)
            estimate = sum((costs[role, stage] + counts[role, stage] - 1) // counts[role, stage]
                           for stage in ("describe", "locate", "verify") if counts[role, stage])
            missing = sum(not counts[role, stage] for stage in ("describe", "locate", "verify"))
            projected += n * (estimate + (fallback * missing + 2) // 3)
        _require(projected <= LIMIT_NANO, "forecast exceeds cap")

    def batch(self, tasks, workers, report):
        _require(1 <= workers <= 32, "worker count")
        missing = [t for t in tasks if t not in self.answers]
        if not missing:
            return
        _require(self.transport is not None, "no transport")
        # Request order depends on opaque assignments, never on the reference or an outcome.
        missing.sort(key=lambda t: self.key(*t))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for pos in range(0, len(missing), 256):
                self.check_projection()
                list(pool.map(self.submit, missing[pos:pos+256]))
                report(self.health())
        _require(all(t in self.answers for t in tasks), "incomplete batch")

    def health(self):
        b = self.book
        counts = Counter(role + "_" + stage for _, role, stage in self.answers)
        return dict(counts=dict(counts), receipts=len(b.history), pending=len(b.pending),
                    settled_nano=b.prices, exposed_nano=b.prices + b.held, peak_nano=b.peak,
                    locked=b.seal is not None, complete=b.done, utc=int(time.time()))

    def blind(self, workers, report, *, canary=False, primary=False):
        if self.book.seal is not None:
            return
        for stage in ("describe", "locate"):
            ids = self.indices[:16] if canary else self.indices
            self.batch([(i, "luna", stage) for i in ids], workers, report)
        if canary:
            return
        self.reconcile()
        if primary:
            return
        for stage in ("describe", "locate"):
            self.batch([(i, "astra", stage) for i in self.routes], workers, report)
        self.book.barrier(self.proof())
        self.reconcile()

    def verify(self, workers, report):
        _require(self.book.seal is not None, "missing lock")
        self.reconcile()
        for role, ids in (("luna", self.indices), ("astra", self.routes)):
            self.batch([(i, role, "verify") for i in ids], workers, report)
        _require(len(self.answers) == 3 * (len(self.indices) + len(self.routes)), "shortfall")
        self.book.close_review()

    def decisions(self):
        _require(self.book.done, "no early scoring")
        self.reconcile()
        for i in self.indices:
            row = self.panel.rows[i // 2]
            out = {}
            for role in (("luna", "astra") if i in self.routes else ("luna",)):
                d, l, v = [self.answers[i, role, s] for s in ("describe", "locate", "verify")]
                where, ok = outcome(row, i % 2, d, l, v)
                out[role] = (d["choice"], l["choice"], v["choice"], where, ok)
            yield out

    def readback(self, workers=4):
        """Reconstruct every settled payload without dispatch or access to an API key."""
        _require(self.transport is None, "expected offline transport")
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(self.submit, list(self.answers)))
        _require(not self.book.pending and len(self.answers) == len(self.book.history),
                 "reconciliation failed")
        return self.health()
