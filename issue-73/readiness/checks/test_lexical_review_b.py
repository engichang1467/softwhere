"""Independent artificial fixtures only. No project files or real tickets."""
import hashlib
import json
from pathlib import Path
import stat
from tempfile import TemporaryDirectory

import pytest

import lexical_review_b as b


@pytest.mark.parametrize("text,coarse,fine", [
    ("A red boat at upper left", True, True),
    ("the third vessel beside the jetty", True, False),
    ("a sailboat", False, False),
    ("person in a jacket", False, True),
    ("A BRIGHT pavilion", False, True),
    ("The child on the right in the striped shirt", True, True),
    ("a sign that says hello", False, True),
    ("The person wearing round glasses", False, True),
    ("The small dog", False, False),
    ("woman in blue", False, True),
    ("ＴＯＰ-right row, 2nd animal", True, False),
    ("the shadow in a meadow", False, False),
    ("the leftover tree", False, False),
    ("a grayish patterned scarf", False, True),
    ("the center chair next to the green table", True, True),
    ("Backpack", False, False),
    ("the person with a ponytail", False, True),
    ("the person by the shed", True, False),
    ("large flower", False, False),
    ("a boat in the foreground", True, False),
])
def test_cues(text, coarse, fine):
    flags = b.classify(text)
    assert flags["coarse_location"] is coarse and flags["fine_attribute"] is fine
    assert bool(flags["location_cues"]) == coarse
    assert bool(flags["attribute_cues"]) == fine
    assert flags == b.classify(text)


@pytest.mark.parametrize("text,level,reason", [
    ("Maybe a canoe", "priority", "uncertain_or_alternatives"),
    ("I don’t know", "priority", "nonanswer"),
    ("can’t see it", "priority", "nonanswer"),
    ("that one", "priority", "deictic_only"),
    ("123", "priority", "nonanswer"),
    (".......", "priority", "noisy_form"),
    ("Cat or dog?", "priority", "uncertain_or_alternatives"),
    ("the rider with", "priority", "unfinished_relation"),
    ("the one on the left", "review", "possible_missing_head"),
    ("the other helmet", "review", "reference_dependent"),
    ("both cyclists", "review", "possible_set"),
    ("smaller triangle", "review", "relative_size"),
    ("not the red bench", "review", "negative_reference"),
    ("a lion", "review", "single_content_word"),
    ("the red bench", "unflagged", None),
])
def test_priorities(text, level, reason):
    flags = b.classify(text)
    assert flags["ambiguity_triage"] == level
    if reason:
        assert reason in flags["ambiguity_reasons"]
    else:
        assert not flags["ambiguity_reasons"]


def _ticket(i):
    return dict(ticket=f"{i:064x}", expressions=[{"text": "red boat"}, {"text": "bottom jetty"}])


def _blob(rows):
    return b"".join(b.encode(r) for r in rows)


def _pin(monkeypatch, raw, n):
    monkeypatch.setattr(b, "QUEUE_SHA256", hashlib.sha256(raw).hexdigest())
    monkeypatch.setattr(b, "EXPECTED", n)


def test_projection_ignores_every_extra_field_and_sibling(monkeypatch):
    r1 = _ticket(1)
    raw = _blob([r1])
    _pin(monkeypatch, raw, 1)
    original = b.products(raw)[0]
    r1.update(extra="ignore me", box=[1, 2, 4, 8])
    r1["expressions"][0].update(shape={"words":"unread"}, box=[9,8,7,6])
    raw = _blob([r1])
    _pin(monkeypatch, raw, 1)
    assert b.products(raw)[0] == original
    r1["expressions"][1]["text"] = "not sure"
    raw = _blob([r1])
    _pin(monkeypatch, raw, 1)
    assert b.products(raw)[0].splitlines()[0] == original.splitlines()[0]


@pytest.mark.parametrize("rows", [
    [_ticket(1), _ticket(1)], [_ticket(2), _ticket(1)],
    [dict(_ticket(1), ticket="invalid")], [dict(_ticket(1), expressions=[])],
    [dict(_ticket(1), expressions=[{}, {}])],
    [dict(_ticket(1), expressions=[{"text":""}, {"text":"good"}])],
    [dict(_ticket(1), expressions=[{"text":True}, {"text":"good"}])],
])
def test_malformed_rows(monkeypatch, rows):
    raw = _blob(rows)
    _pin(monkeypatch, raw, len(rows))
    with pytest.raises(b.Invalid):
        b.products(raw)


def test_pin_first_and_duplicate_key(monkeypatch):
    with pytest.raises(b.Invalid, match="digest"):
        b.products(b"BAD JSON")
    raw = b'{"ticket":"bad","ticket":"invalid"}'
    _pin(monkeypatch, raw, 1)
    with pytest.raises(b.Invalid, match="Duplicate"):
        b.products(raw)
    raw = _blob([_ticket(1)])
    _pin(monkeypatch, raw, 2)
    with pytest.raises(b.Invalid, match="Incomplete"):
        b.products(raw)


def test_summary_and_no_private_fields(monkeypatch):
    x = _ticket(2)
    x["expressions"] = [{"text":"a red car on the left"}, {"text":"maybe a ship"}]
    records = [_ticket(1), x]
    raw = _blob(records)
    _pin(monkeypatch, raw, 2)
    private, summary = b.products(raw)
    result = json.loads(summary)
    assert result["combination"] == dict.fromkeys(b.BINS, 1)
    assert result["tickets"] == 2 and result["descriptions"] == 4
    assert result["coarse_location"] == result["fine_attribute"] == 2
    assert result["triage_tickets_highest"] == dict(unflagged=1, review=0, priority=1)
    assert result["flags_sha256"] == hashlib.sha256(private).hexdigest()
    assert all(result[k] is False for k in ("excludes_tickets", "human_review", "scoring_cleared", "training_cleared"))
    assert all(e["text"].encode() not in private + summary for r in records for e in r["expressions"])
    assert all(r["ticket"].encode() not in summary for r in records)
    flags = list(map(json.loads, private.splitlines()))
    assert [(r["ticket"],r["ordinal"]) for r in flags] == [(r["ticket"],i) for r in records for i in (0,1)]


def test_private_files_recreate_and_tamper(monkeypatch):
    with TemporaryDirectory(dir=Path.cwd()) as tmp:
        with monkeypatch.context() as m:
            m.chdir(tmp)
            raw = _blob([_ticket(1)])
            _pin(m, raw, 1)
            q = Path("input")
            q.write_bytes(raw)
            result = b.run(q)
            assert result == b.run(q, verify=True)
            assert all(stat.S_IMODE(Path(f).stat().st_mode) == 0o600 for f in (b.PRIVATE,b.SUMMARY))
            with pytest.raises(b.Invalid, match="exists"):
                b.run(q)
            Path(b.PRIVATE).write_bytes(b"changed")
            with pytest.raises(b.Invalid, match="readback"):
                b.run(q, verify=True)
            q.write_bytes(b"changed")
            with pytest.raises(b.Invalid, match="digest"):
                b.run(q, verify=True)


def test_sanitized_failures(monkeypatch, capsys):
    def fail(*args, **kwargs):
        raise KeyError("private-value")
    monkeypatch.setattr(b, "run", fail)
    with pytest.raises(SystemExit) as caught:
        b.main(["--queue","secret-fixture"])
    assert caught.value.code == 1
    output = capsys.readouterr()
    assert not output.out and "private-value" not in output.err and "secret-fixture" not in output.err
