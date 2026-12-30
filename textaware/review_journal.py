"""Durable request log. Single process, multiple workers, no paid replays."""

from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import sqlite3
import threading
import time

from textaware.review_provider import LIMIT_NANO, _bytes, _digest, _require, reservation_nano, usage_nano
from textaware.review_wire import _validate_model


@contextmanager
def journal(directory: Path, study: str, *, create=False):
    """Use a dedicated 0700 directory outside the repository. Never auto-reinitialize it."""
    if create:
        directory.mkdir(mode=0o700)
    _require(not directory.is_symlink() and directory.is_dir()
             and directory.stat().st_uid == os.geteuid()
             and directory.stat().st_mode & 0o077 == 0, "insecure journal")
    with (directory / "writer.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = directory / "machine.sqlite"
        _require(not path.is_symlink() and path.exists() != create, "check journal path")
        db = sqlite3.connect(path, check_same_thread=False)
        try:
            db.execute("PRAGMA synchronous=FULL")
            if create:
                with db:
                    db.execute("CREATE TABLE events(n INTEGER PRIMARY KEY, data BLOB, chain TEXT)")
            _require(db.execute("PRAGMA integrity_check").fetchall() == [("ok",)], "bad journal")
            yield Book(db, study, create)
        finally:
            db.close()


class Book:
    def __init__(self, db, study, create):
        self.db = db
        self.mutex = threading.RLock()
        self.stop = threading.Event()
        self.history = {}
        self.pending = {}
        self.prices = self.held = self.peak = self.seq = 0
        self.models = {}
        self.study = study
        self.chain = ""
        self.seal = None
        self.done = False
        self.provider_ids = set()
        if create:
            self.add(dict(event="init", study=study))
        else:
            for n, buf, chain in db.execute("SELECT * FROM events ORDER BY n"):
                item = json.loads(buf)
                _require(n == self.seq + 1 and buf == _bytes(item) and
                         chain == _digest([n, self.chain, item]), "changed history")
                self.apply(item)
                self.seq, self.chain = n, chain
            _require(self.seq and not self.pending, "missing or unsettled receipt, stop")

    def add(self, item):
        # Called while holding the mutex. Any failure terminates this invocation.
        n = self.seq + 1
        chain = _digest([n, self.chain, item])
        try:
            self.apply(item)
            with self.db:
                self.db.execute("INSERT INTO events VALUES (?,?,?)", (n, _bytes(item), chain))
            self.seq, self.chain = n, chain
        except BaseException:
            self.stop.set()
            raise

    def apply(self, v):
        event = v["event"]
        _require(not self.done, "finished journal")
        if event == "init":
            _require(self.seq == 0 and v["study"] == self.study, "wrong study or version")
            return
        _require(self.seq, "missing init")
        if event in {"blind", "done"}:
            _require(not self.pending and v["previous"] == self.chain and
                     (self.seal is None) == (event == "blind"), "invalid barrier")
            if event == "blind":
                self.seal = v["commitment"]
            else:
                self.done = True
            return
        key = v["key"]
        if event == "reserve":
            _require(key not in self.history and key not in self.pending, "repeat dispatch")
            _require((v["stage"] == "verify") == (self.seal is not None), "wrong stage")
            hold = reservation_nano(v["role"], v["stage"])
            total = self.prices + self.held + hold
            _require(total <= LIMIT_NANO, "insufficient budget")
            self.pending[key] = v
            self.held += hold
            self.peak = max(total, self.peak)
            return
        _require(event == "receipt" and key in self.pending, "unexpected settlement")
        earlier = self.pending[key]
        role, stage = earlier["role"], earlier["stage"]
        _require(v["request"] == earlier["request"], "changed request")
        hold = reservation_nano(role, stage)
        _validate_model(role, v["model"])
        series = (role, earlier["endpoint"])
        _require(self.models.setdefault(series, v["model"]) == v["model"], "model drift")
        cost = usage_nano(role, stage, v["usage"])
        _require(0 < cost == v["nano"] <= hold, "bad receipt")
        if v["provider_id"]:
            _require(v["provider_id"] not in self.provider_ids, "repeated provider identity")
            self.provider_ids.add(v["provider_id"])
        self.history[key] = {**earlier, **v}
        del self.pending[key]
        self.prices += cost
        self.held -= hold

    def start(self, key, role, stage, endpoint, request, count):
        with self.mutex:
            _require(not self.stop.is_set(), "study stopped")
            self.add(dict(event="reserve", key=key, role=role, stage=stage, endpoint=endpoint,
                          request=request, counted=count, dispatched_ns=time.time_ns()))

    def finish(self, key, request, model, provider_id, usage, nano, answer, raw_digest):
        with self.mutex:
            self.add(dict(event="receipt", key=key, request=request, model=model,
                          provider_id=provider_id, usage=usage, nano=nano, answer=answer,
                          response=raw_digest, received_ns=time.time_ns()))

    def barrier(self, commitment):
        with self.mutex:
            if self.seal is None:
                self.add(dict(event="blind", previous=self.chain, commitment=commitment))
            _require(self.seal == commitment, "changed blind records")

    def close_review(self):
        with self.mutex:
            if not self.done:
                self.add(dict(event="done", previous=self.chain))
