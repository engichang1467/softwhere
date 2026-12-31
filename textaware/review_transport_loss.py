"""Issue #86 comment 8224683877. Account for one supervised transport replacement.

The original journal stays append-only. An offline loss certificate retains
the original maximum liability forever. A fresh dispatch has a distinct event
sequence and the identical payload. All normal opens still reject pending work.
"""

from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import sqlite3

from textaware.review_journal import Book, journal as original_journal
from textaware.review_provider import _require, _digest, _bytes, reservation_nano

AMENDMENT = 8224683877
INCIDENTS = ("ConnectionResetError", "RemoteDisconnected", "TimeoutError",
             "IncompleteRead", "SSLEOFError")


class TransportBook(Book):
    def __init__(self, db, study):
        self.lost = {}
        self.refusals = set()
        self.permanent = 0
        self.attempts = set()
        super().__init__(db, study, False)

    def outstanding(self):
        return self.lost.keys() - self.history.keys()

    def add(self, item):
        if item["event"] == "reserve" and item["key"] in self.lost:
            item = dict(item, replaces=self.lost[item["key"]]["reservation"])
        super().add(item)

    def apply(self, v):
        event, key = v["event"], v.get("key")
        if event == "verify_refusal":
            _require(self.seal is not None and not self.done and set(self.pending) == {key}
                     and key not in self.lost and key not in self.refusals
                     and key not in self.history and not self.outstanding(),
                     "ambiguous refusal or failed replacement")
            entry = self.pending[key]
            _require(entry["stage"] == "verify" and v["authorization"] == 8226154198
                     and v["cause"] == "RefusalError" and v["previous"] == self.chain
                     and v["reservation"] == _digest(entry), "invalid refusal certificate")
            # An operator exception, never a provider answer. Keep the original
            # full exposure. No token usage or response identity is inferred.
            amount = reservation_nano(entry["role"], entry["stage"])
            self.permanent += amount
            self.refusals.add(key)
            self.history[key] = {**entry, **v, "nano": amount,
                                 "answer": {"choice": "withheld_refusal"}}
            del self.pending[key]
            return
        if event == "transport_loss":
            _require(not self.done and set(self.pending) == {key} and key not in self.lost
                     and len(self.lost) < 10 and not self.outstanding(),
                     "ambiguous loss or replacement limit")
            entry = self.pending[key]
            _require(v["authorization"] == AMENDMENT and v["cause"] in INCIDENTS
                     and v["previous"] == self.chain and v["reservation"] == _digest(entry),
                     "invalid loss certificate")
            # It leaves pending, but its full maximum stays in Book.held.
            self.lost[key] = dict(v, original=entry)
            self.permanent += reservation_nano(entry["role"], entry["stage"])
            del self.pending[key]
            return
        if event == "reserve":
            if key in self.lost:
                record = self.lost[key]
                _require(self.outstanding() == {key} and key not in self.attempts
                         and not self.pending and v.get("replaces") == record["reservation"]
                         and all(v[k] == record["original"][k]
                                 for k in ("role", "stage", "request", "endpoint")),
                         "changed or repeated replacement")
                self.attempts.add(key)
            else:
                _require(not self.outstanding() and "replaces" not in v, "isolated replacement first")
        if event in ("blind", "done"):
            _require(not self.outstanding(), "missing replacement")
        super().apply(v)

    def health(self):
        return dict(uncertain_attempts=len(self.lost), permanent_nano=self.permanent,
                    terminal_refusals=len(self.refusals),
                    replacements=len(self.lost) - len(self.outstanding()))


def incident_record(study, head, reservation, seal, cause):
    """Bind a witnessed failure to one attempt. No payload or user text."""
    return dict(version=1, study=study, journal_head=head, seal=seal, cause=cause,
                key=reservation["key"], request=reservation["request"],
                reservation=_digest(reservation))


def certify(db, study, expected_head, cause, expected_seal=None, *, evidence):
    """Run offline on one checked, externally archived, quiescent journal only."""
    _require(cause in INCIDENTS + ("RefusalError",), "unsupported incident")
    pending = {}
    current_seal = tip = None
    for n, raw, tip in db.execute("SELECT n,data,chain FROM events ORDER BY n"):
        item = json.loads(raw)
        if item["event"] == "blind":
            current_seal = item["commitment"]
        if item["event"] == "reserve":
            pending[item["key"]] = item
        if item["event"] in ("receipt", "transport_loss", "verify_refusal"):
            del pending[item["key"]]
    _require(len(pending) == 1 and expected_head == tip, "missing external pin or ambiguous loss")
    key, previous = next(iter(pending.items()))
    expected = incident_record(study, tip, previous, current_seal, cause)
    _require(evidence is not None and _bytes(evidence) == _bytes(expected),
             "incident evidence mismatch")
    refusal = cause == "RefusalError"
    loss = dict(event="verify_refusal" if refusal else "transport_loss",
                authorization=8226154198 if refusal else AMENDMENT, cause=cause,
                key=key, previous=tip, reservation=_digest(previous))
    with db:
        db.execute("INSERT INTO events VALUES(?,?,?)",
                   (n+1, _bytes(loss), _digest([n+1, tip, loss])))
        # Any invalid state, including a second loss for one slot, rolls back the insert.
        verified = TransportBook(db, study)
        if refusal:
            _require(verified.seal == expected_seal, "wrong blind pin")
        return verified


@contextmanager
def journal(directory: Path, study, *, create=False, cause=None, expected_head=None, expected_seal=None,
            evidence=None):
    if create:
        _require(not cause, "cannot replace on creation")
        with original_journal(directory, study, create=True) as book:
            yield book
        return
    _require(not directory.is_symlink() and directory.is_dir()
             and directory.stat().st_uid == os.geteuid()
             and directory.stat().st_mode & 0o077 == 0, "unsafe journal")
    path = directory / "machine.sqlite"
    _require(path.is_file() and not path.is_symlink(), "unknown journal")
    with (directory / "writer.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        db = sqlite3.connect(path.resolve().as_uri() + "?mode=rw", uri=True,
                             check_same_thread=False)
        try:
            db.execute("PRAGMA synchronous=FULL")
            _require(db.execute("PRAGMA integrity_check").fetchall() == [("ok",)], "bad journal")
            if cause:
                yield certify(db, study, expected_head, cause, expected_seal, evidence=evidence)
            else:
                yield TransportBook(db, study)
        finally:
            db.close()
