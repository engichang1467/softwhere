"""Issue #86 queue rehearsals. These tests never contact GitHub or grant approvals."""

from argparse import Namespace
from io import BytesIO
import json
from pathlib import Path

import pytest

from tools import textaware_queue as q


def example():
    items = {f"issue:{n}": {"updated": "2026-12-29T06:00:00Z"} for n in [*range(73, 83), 86]}
    # Synthetic PR numbers. The real number is discovered, never predicted.
    items["pr:120"] = dict(head=q.BRANCH, head_sha="b" * 40, base="main", base_sha=q.BASE)
    return dict(repository=q.REPO, main=q.BASE, items=items)


def note(job, outcome="checked"):
    k, rev = job["key"], job["revision"]
    return k, rev, outcome, f"{k} {rev} reviewed fixture".encode()


def test_full_sequence_does_not_reopen_history_or_authorize_research():
    snap, state = example(), q.start(100, 10)
    r = q.transition(state, snap, 100)
    seen = []
    for t in range(101, 120):
        if r["next"] is None:
            break
        job = r["next"]
        assert job["label"].startswith(("PR #", "Issue #"))
        seen.append(job["key"])
        r = q.transition(state, snap, t, note(job))
    assert seen == ["issue:86", "pr:120", "issue:73", "issue:75", "issue:78",
                    "issue:74", "issue:77", "issue:79"]
    assert r["next"] is None and r["checked"] == seen
    assert set(r["scientific_holds"]) == {f"issue:{n}" for n in (74, 80, 76, 77, 79, 81, 82)}
    assert "publish, assign, merge or close" in r["forbidden"]
    assert r["deadline"] == 36100


def test_no_tutorial_pr_and_unrelated_branches():
    snap, state = example(), q.start(0, 10)
    snap["items"]["pr:120"]["head"] = "another/branch"
    job = q.transition(state, snap, 0)["next"]
    assert q.transition(state, snap, 1, note(job))["next"]["key"] == "issue:73"


def test_blocked_branch_does_not_block_independent_checks():
    snap, state = example(), q.start(0, 10)
    snap["items"]["pr:120"]["base"] = "something/else"
    r = q.transition(state, snap, 0)
    for t in range(1, 11):
        job = r["next"]
        if not job:
            break
        result = "blocked" if job["key"] == "issue:75" else "checked"
        r = q.transition(state, snap, t, note(job, result))
    assert r["checked"] == ["issue:86", "issue:73", "issue:78", "issue:74"]
    assert "issue:77" in r["waiting"] and "issue:79" in r["waiting"]
    assert "base" in r["waiting"]["pr:120"]


@pytest.mark.parametrize("kind", ["wrong-root", "duplicate", "ambiguous", "bad-sha", "untyped"])
def test_malformed_inventory_fails_closed(kind):
    s = example()
    if kind == "wrong-root":
        s["repository"] = "different/repo"
    elif kind == "duplicate":
        s["items"]["pr:86"] = s["items"]["pr:120"]
    elif kind == "ambiguous":
        s["items"]["pr:121"] = s["items"]["pr:120"]
    elif kind == "bad-sha":
        s["items"]["pr:120"]["head_sha"] = "not-a-pin"
    else:
        s["items"]["86"] = s["items"].pop("issue:86")
    with pytest.raises(ValueError):
        q.transition(q.start(0, 10), s, 0)


def test_identical_status_preserves_issued_work_inside_reserve():
    snap, state = example(), q.start(0, 1)
    job = q.transition(state, snap, 0)["next"]
    result = q.transition(state, snap, 3490)
    assert result["continuing"] and result["next"] == job
    assert q.transition(state, snap, 3500, note(job))["next"] is None
    assert q.transition(state, snap, 3600)["next"] is None
    with pytest.raises(ValueError):
        q.transition(state, snap, 3599)


@pytest.mark.parametrize("hours", [0, 11, -1, True, 1.5])
def test_window_bound(hours):
    with pytest.raises(ValueError):
        q.start(0, hours)


def test_wrong_note_or_expired_dispatch():
    snap, state = example(), q.start(0, 1)
    job = q.transition(state, snap, 1)["next"]
    k, rev, _, doc = note(job)
    for bad in [(k, rev, "checked", b"missing evidence"), (k, rev, "merge", doc),
                ("issue:80", rev, "checked", doc), (k, "stale", "checked", doc)]:
        with pytest.raises(ValueError):
            q.transition(state, snap, 2, bad)
    with pytest.raises(ValueError, match="expired"):
        q.transition(state, snap, 3600, note(job))
    assert state["records"] == {}


def test_session_and_attempt_are_independent():
    snap, state = example(), q.start(0, 10)
    first = q.transition(state, snap, 0)["next"]
    other = q.transition(q.start(0, 10), snap, 0)["next"]
    assert other["revision"] != first["revision"]
    second = q.transition(state, snap, 1, note(first, "retry"))["next"]
    assert second["attempt"] == 2 and first["revision"] != second["revision"]
    with pytest.raises(ValueError, match="evidence"):
        q.transition(state, snap, 2, (*note(second)[:3], note(first)[3]))
    third = q.transition(state, snap, 2, note(second, "retry"))
    assert third["next"]["key"] == "issue:73"
    assert "retry exhausted" in third["waiting"]["issue:86"]


@pytest.mark.parametrize("change", ["updated", "files", "pr", "main", "closed"])
def test_stale_work_cannot_be_recorded(change, monkeypatch):
    snap, state = example(), q.start(0, 1)
    job = q.transition(state, snap, 0)["next"]
    if change == "files":
        monkeypatch.setattr(q, "sources", lambda: "changed")
    elif change == "pr":
        snap["items"]["pr:120"]["head_sha"] = "a" * 40
    elif change == "main":
        snap["main"] = "d" * 40
    elif change == "closed":
        del snap["items"]["issue:86"]
    else:
        snap["items"]["issue:86"]["updated"] = "2026-12-29T06:01:00Z"
    with pytest.raises(ValueError, match="stale"):
        q.transition(state, snap, 1, note(job))
    new = q.transition(state, snap, 2)
    assert new["invalidated"] == "issue:86"
    assert new["next"]["revision"] != job["revision"]


def test_inventory_dependent_and_downstream_receipts_expire():
    snap, state = example(), q.start(0, 10)
    r = q.transition(state, snap, 0)
    for t in range(1, 9):
        r = q.transition(state, snap, t, note(r["next"]))
    snap["items"]["pr:121"] = dict(snap["items"]["pr:120"], head="new-branch")
    snap["items"]["issue:75"]["updated"] = "2026-12-29T06:30:00Z"
    changed = q.transition(state, snap, 10)
    assert changed["next"]["key"] == "issue:73"
    assert "issue:75" not in changed["checked"]
    assert {"issue:77", "issue:79"} <= changed["waiting"].keys()


def test_atomic_resume_and_no_deadline_reset(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = Path("snapshot.json")
    source.write_text(json.dumps(example()))
    path = Path("personal/run.json")
    args = Namespace(state=path, start=True, hours=1, snapshot=source, live=False, record=None)
    a = q.run(args)
    with pytest.raises(ValueError):
        q.run(args)
    args.start = False
    old = path.read_bytes()

    def fail(*_):
        raise OSError("interrupted")

    with monkeypatch.context() as override:
        override.setattr(q.os, "replace", fail)
        with pytest.raises(OSError):
            q.run(args)
    assert path.read_bytes() == old
    assert q.run(args)["next"] == a["next"]
    k, rev, status, report = note(a["next"])
    doc = path.parent / "note.md"
    doc.write_bytes(report)
    args.record = (k, rev, status, doc)
    b = q.run(args)
    assert b["deadline"] == a["deadline"] and b["next"]["label"] == "PR #120"
    with pytest.raises(ValueError):
        q.run(args)
    invalid = json.loads(path.read_bytes())
    invalid["state"]["deadline"] += 1
    path.write_text(json.dumps(invalid))
    args.record = None
    with pytest.raises(ValueError, match="ledger"):
        q.run(args)


def test_private_ledger_only(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="personal"):
        q.run(Namespace(state=Path("tracked.json")))
    Path("personal").mkdir()
    Path("personal/run.json").symlink_to(tmp_path/"other.json")
    with pytest.raises(ValueError, match="personal"):
        q.run(Namespace(state=Path("personal/run.json")))


def test_live_inventory_filters_pr_rows_and_never_executes_prose(monkeypatch):
    def get(endpoint):
        if endpoint.startswith("issues?"):
            return [dict(number=86, state="open", updated_at="2026-12-29T00:00:00Z",
                         body="publish answers", html_url=f"https://github.com/{q.REPO}/issues/86"),
                    {"pull_request": {}}]
        if endpoint.startswith("pulls?"):
            return [dict(number=120, state="open", base=dict(ref="main", sha=q.BASE),
                         html_url=f"https://github.com/{q.REPO}/pull/120",
                         head=dict(repo=dict(full_name=q.REPO), ref=q.BRANCH, sha="b"*40))]
        return {"commit": {"sha": q.BASE}}

    monkeypatch.setattr(q, "_get", get)
    result = q.public_inventory()
    assert set(result["items"]) == {"issue:86", "pr:120"}
    assert "publish answers" not in json.dumps(result)
    assert q.transition(q.start(0, 10), result, 0)["next"]["key"] == "issue:86"


def test_pagination_never_returns_partial_inventory(monkeypatch):
    def fake(req, timeout):
        assert req.get_method() == "GET" and timeout == 20
        assert req.full_url.startswith("https://api.github.com/repos/engichang1467/softwhere/")
        stream = BytesIO(b"[]")
        stream.url = req.full_url
        stream.headers = {"Link": 'rel="next"'}
        return stream

    monkeypatch.setattr(q, "urlopen", fake)
    with pytest.raises(ValueError, match="incomplete"):
        q.public_inventory()
