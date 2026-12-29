"""Issue #86 queue rehearsals. These tests never contact GitHub or grant approvals."""

from argparse import Namespace
from copy import deepcopy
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
    content = (
        f"{k} {rev}\nSource: {job['url']}\nCommit: {job['commit']}\n"
        f"Action: {job['action']}\nExpected: One synthetic assignment\n"
        f"Observed: Returned {k} on attempt {job['attempt']}\n"
        f"Limitations: Offline fixture only\nDisposition: {outcome}\n"
    )
    return k, rev, outcome, content.encode()


def advance(state, snap, count):
    result = q.transition(state, snap, 0)
    for t in range(1, count + 1):
        result = q.transition(state, snap, t, note(result["next"]))
    return result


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
            return [dict(number=n, state="open", base=dict(ref="main", sha=q.BASE),
                         html_url=f"https://github.com/{q.REPO}/pull/{n}",
                         updated_at="2026-12-29T00:00:00Z", draft=True,
                         head=dict(repo=dict(full_name=repo), ref=q.BRANCH, sha="b"*40))
                    for n, repo in [(120, q.REPO), (121, "fork/other")]]
        return {"commit": {"sha": q.BASE}}

    monkeypatch.setattr(q, "_get", get)
    result = q.public_inventory()
    assert set(result["items"]) == {"issue:86", "pr:120", "pr:121"}
    assert not result["items"]["pr:121"]["same_repo"]
    assert q.validate(result) == "pr:120"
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


@pytest.mark.parametrize("change", ["edit", "close", "open", "fork", "draft", "pr_update"])
def test_status_review_binds_entire_inventory_and_preserves_independent_work(change):
    snap, state = example(), q.start(0, 1)
    items = snap["items"]
    items["pr:121"] = dict(items["pr:120"], updated=items["issue:73"]["updated"],
                           draft=True, same_repo=False)
    complete = advance(state, snap, 8)
    if change == "edit":
        items["issue:80"]["updated"] = "2026-12-29T06:01:00Z"
    elif change == "close":
        del items["issue:80"]
    elif change == "open":
        items["issue:88"] = dict(items["issue:80"])
    elif change == "fork":
        del items["pr:121"]
    elif change == "draft":
        items["pr:121"]["draft"] = False
    else:
        items["pr:121"]["updated"] = "2026-12-29T06:02:00Z"
    result = q.transition(state, snap, 9)
    assert result["next"]["key"] == "issue:73"
    assert set(result["checked"]) == set(complete["checked"]) - {"issue:73"}
    assert result["deadline"] == complete["deadline"]


def test_status_refresh_preserves_unrelated_active_assignment():
    snap, state = example(), q.start(0, 1)
    job = advance(state, snap, 3)["next"]
    assert job["key"] == "issue:75"
    snap["items"].pop("issue:80")
    result = q.transition(state, snap, 4)
    assert result["continuing"] and result["next"] == job
    assert "issue:73" not in result["checked"]
    assert q.transition(state, snap, 5, note(job))["next"]["key"] == "issue:73"


@pytest.mark.parametrize("change", ["head", "branch_missing", "main", "issue_missing", "files"])
def test_return_to_same_inputs_never_restores_previous_checks(change, monkeypatch):
    snap, state = example(), q.start(0, 1)
    done = advance(state, snap, 8)
    old = state["records"]["issue:86"][-1]
    other = deepcopy(snap)
    with monkeypatch.context() as ctx:
        if change == "head":
            other["items"]["pr:120"]["head_sha"] = "e" * 40
        elif change == "branch_missing":
            del other["items"]["pr:120"]
        elif change == "main":
            other["main"] = other["items"]["pr:120"]["base_sha"] = "e" * 40
        elif change == "issue_missing":
            del other["items"]["issue:86"]
        else:
            ctx.setattr(q, "sources", lambda: "different")
        q.transition(state, other, 9)
    back = q.transition(state, snap, 10)
    assert back["next"]["key"] == "issue:86"
    assert back["next"]["revision"] != old["revision"]
    assert {"issue:86", "pr:120"}.isdisjoint(back["checked"])
    assert ("issue:73" in back["checked"]) == (change == "files")
    if change != "main":
        assert {"issue:75", "issue:78", "issue:77", "issue:79"} <= set(back["checked"])
    reviewed = q.transition(state, snap, 11, note(back["next"]))
    assert reviewed["next"]["key"] == "pr:120"
    assert reviewed["next"]["revision"] != state["records"]["pr:120"][-1]["revision"]
    assert reviewed["deadline"] == done["deadline"]


@pytest.mark.parametrize("submitted", [False, True])
def test_loss_and_restoration_of_prerequisite_invalidates_dependent_work(submitted):
    snap, state = example(), q.start(0, 1)
    old = advance(state, snap, 6)["next"]
    assert old["key"] == "issue:77"
    if submitted:
        following = q.transition(state, snap, 7, note(old))["next"]
        q.transition(state, snap, 8, note(following))
    lost = deepcopy(snap)
    del lost["items"]["issue:75"]
    held = q.transition(state, lost, 9)
    assert {"issue:77", "issue:79"} <= held["waiting"].keys()
    result = q.transition(state, snap, 10)
    for t, key in enumerate(("issue:73", "issue:75"), 11):
        assert result["next"]["key"] == key
        result = q.transition(state, snap, t, note(result["next"]))
    assert result["next"]["key"] == old["key"]
    assert result["next"]["revision"] != old["revision"]
    assert "issue:79" not in result["checked"]
    with pytest.raises(ValueError, match="stale"):
        q.transition(state, snap, 13, note(old))
    assert q.transition(state, snap, 14, note(result["next"]))["next"]["key"] == "issue:79"


def test_retry_limit_and_deadline_survive_source_round_trips():
    snap, state = example(), q.start(0, 1)
    other = deepcopy(snap)
    other["items"]["pr:120"]["head_sha"] = "c" * 40
    first = q.transition(state, snap, 0)["next"]
    retry = q.transition(state, snap, 1, note(first, "retry"))["next"]
    q.transition(state, other, 2)
    fresh = q.transition(state, snap, 3)["next"]
    assert fresh["attempt"] == retry["attempt"] == 2
    assert fresh["revision"] != retry["revision"]
    with pytest.raises(ValueError, match="stale"):
        q.transition(state, snap, 4, note(retry))
    q.transition(state, snap, 5, note(fresh, "retry"))
    q.transition(state, other, 6)
    result = q.transition(state, snap, 7)
    assert "retry exhausted" in result["waiting"]["issue:86"]
    assert "pr:120" in result["waiting"] and result["deadline"] == 3600
    assert q.transition(state, snap, 3600)["next"] is None


def test_invalidated_task_cannot_resume_inside_reserve():
    snap, state = example(), q.start(0, 1)
    first = q.transition(state, snap, 0)["next"]
    other = deepcopy(snap)
    del other["items"]["issue:86"]
    q.transition(state, other, 3450)
    back = q.transition(state, snap, 3451)
    assert back["next"] is None and back["deadline"] == 3600
    with pytest.raises(ValueError, match="stale"):
        q.transition(state, snap, 3452, note(first))


def test_rejected_record_remembers_intervening_source_on_disk(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = Path("snapshot.json")
    snap = example()
    source.write_text(json.dumps(snap))
    path = Path("personal/run.json")
    args = Namespace(state=path, start=True, hours=1, snapshot=source, live=False, record=None)
    initial = q.run(args)
    key, rev, outcome, content = note(initial["next"])
    doc = path.parent / "report.md"
    doc.write_bytes(content)
    args.start, args.record = False, (key, rev, outcome, doc)
    other = deepcopy(snap)
    other["items"]["pr:120"]["head_sha"] = "e" * 40
    source.write_text(json.dumps(other))
    with pytest.raises(ValueError, match="stale"):
        q.run(args)
    source.write_text(json.dumps(snap))
    with pytest.raises(ValueError, match="stale"):
        q.run(args)
    args.record = None
    latest = q.run(args)
    assert latest["next"]["revision"] != rev and latest["deadline"] == initial["deadline"]
    assert json.loads(path.read_text())["state"]["records"] == {}


@pytest.mark.parametrize("fault", [
    "inline", "reversed", "duplicate", "only_tokens", "wrong_source", "wrong_commit",
    "wrong_action", "empty", "lost_field", "placeholder", "outcome", "extra", "non_utf8",
])
def test_note_requires_standalone_binding_and_substantive_matching_fields(fault):
    snap, state = example(), q.start(0, 1)
    task = q.transition(state, snap, 0)["next"]
    key, rev, outcome, content = note(task)
    lines = content.decode().splitlines()
    if fault == "inline":
        lines[0] += " some evidence"
    elif fault == "reversed":
        lines[0] = f"{rev} {key}"
    elif fault == "duplicate":
        lines.append(lines[1])
    elif fault == "only_tokens":
        lines = [f"x {rev} {key}"]
    elif fault == "wrong_source":
        lines[1] = f"Source: https://github.com/{q.REPO}/issues/73"
    elif fault == "wrong_commit":
        lines[2] = f"Commit: {q.BASE}"
    elif fault == "wrong_action":
        lines[3] = "Action: A different task"
    elif fault == "empty":
        lines[4] = "Expected:  "
    elif fault == "lost_field":
        lines.pop(5)
    elif fault == "placeholder":
        lines[6] = "Limitations: TBD TODO placeholder"
    elif fault == "outcome":
        lines[7] = "Disposition: blocked"
    elif fault == "extra":
        lines.append("Other: unexpected evidence")
    bad = b"\xff" if fault == "non_utf8" else "\n".join(lines).encode()
    with pytest.raises(q.ReportError):
        q.transition(state, snap, 1, (key, rev, outcome, bad))
    assert not state["records"]
    assert q.transition(state, snap, 2, note(task))["checked"] == [key]


def test_documented_example_validates_with_issued_revision():
    snap, state = example(), q.start(0, 1)
    tutorial = q.ROOT / "docs/textaware-refclef-review-tutorial.md"
    block = tutorial.read_text().split("### Issue #86 · Evidence note format", 1)[1].split("```text\n", 1)[1]
    sample = block.split("```", 1)[0]
    snap["items"]["pr:120"]["head_sha"] = "d59a72ecb7958f52cffd8cd4e931c24ca0898252"
    job = q.transition(state, snap, 0)["next"]
    sample = sample.replace(sample.splitlines()[0].split()[1], job["revision"], 1)
    q.validate_evidence(job, "checked", sample.encode())


def test_blocked_input_cannot_be_unblocked_by_disappearing():
    snap, state = example(), q.start(0, 1)
    job = q.transition(state, snap, 0)["next"]
    q.transition(state, snap, 1, note(job, "blocked"))
    absent = deepcopy(snap)
    del absent["items"]["issue:86"]
    q.transition(state, absent, 2)
    back = q.transition(state, snap, 3)
    assert "blocked" in back["waiting"]["issue:86"] and "pr:120" in back["waiting"]
    assert back["deadline"] == 3600


def test_legacy_ledger_requires_fresh_checks_without_resetting_budget():
    snap, state = example(), q.start(0, 1)
    current = advance(state, snap, 3)
    q.transition(state, snap, 4, note(current["next"], "retry"))
    del state["observed"], state["serial"]
    for history in state["records"].values():
        for record in history:
            del record["generation"]
    for field in ("generation", "url", "commit"):
        del state["issued"][field]
    result = q.transition(state, snap, 5)
    assert not result["checked"] and result["deadline"] == 3600
    for t in range(6, 9):
        result = q.transition(state, snap, t, note(result["next"]))
    assert result["next"]["key"] == "issue:75" and result["next"]["attempt"] == 2
