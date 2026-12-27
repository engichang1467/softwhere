"""Synthetic-only regression fixtures. Never access study files in these tests."""
from hashlib import sha256
import json
from pathlib import Path

import pytest

import blind74_triage as audit


def record(name="synthetic", first="blue circle", second="circle"):
    return dict(ticket=name, expressions=[dict(text=first), dict(text=second)])


def encode(*samples):
    blob = b"".join(audit._json(row) for row in samples)
    return blob, sha256(blob).hexdigest()


@pytest.mark.parametrize("text,expected", [
    ("striped cylinder", "fine_only"), ("wooden triangle", "fine_only"),
    ("the diamond near a square", "coarse_only"), ("AZURE cube", "neither"),
    ("bright circle above diamond", "both"), ("THE RED-CIRCLE", "fine_only"),
    ("numbered block", "fine_only"), ("the square", "neither"),
    ("leftover rectangle", "neither"), ("blonde", "fine_only"),
])
def test_independent_cues(text, expected):
    value = audit.target(text)
    assert value["cue_class"] == expected
    assert value["fine_attribute"] is (expected in ("fine_only", "both"))
    assert value["coarse_location"] is (expected in ("coarse_only", "both"))
    assert audit.classify(text, "neutral")["targets"][0] == dict(value, ordinal=0)
    assert audit.classify("other token", text)["targets"][1] == dict(value, ordinal=1)


@pytest.mark.parametrize("a,b,flag,broad,focused", [
    ("the disk", "green disk", "strict_core_containment", True, True),
    ("top disk", "bottom disk", "one_token_edit_opposed", True, False),
    ("patterned disk", "wooden disk", "one_token_nonopposed", True, True),
    ("triangle of", "thin line", "text_end_prep", True, True),
    ("diamond", "the diamond", "eq_core", True, False),
    ("dIsK  ", "disk", "eq_fold_space", True, False),
    ("square", "squarely", "singleton", False, False),
    ("striped sphere", "sphere striped", "eq_bag_distinct_order", True, False),
    ("holder", "folder", "one_char_edit_min4", True, False),
    ("another rectangle", "horizontal", "context_any", True, False),
    ("a woman", "circle", "person_only", True, False),
    ("behind", "sphere", "location_only", True, False),
    ("blue", "diamond", "color_only", True, False),
    ("it", "diamond", "generic_placeholder", True, False),
    ("", "square", "empty_or_marker", True, False),
    ("---", "square", "no_lexical_tokens", True, False),
    ("<IMAGE>", "square", "empty_or_marker", True, False),
    ("ＤＩＳＫ", "disk", "eq_words", True, False),
])
def test_legacy_rules_and_symmetry(a, b, flag, broad, focused):
    row = audit.classify(a, b)
    rev = audit.classify(b, a)
    assert row["flags"] == rev["flags"] and flag in row["flags"]
    assert row["broad"] is broad and row["focused"] is focused
    assert not row["human_reviewed"]
    assert row["targets"][0] == dict(rev["targets"][1], ordinal=0)
    assert row["targets"][1] == dict(rev["targets"][0], ordinal=1)


def test_first_article_and_edit_boundaries():
    assert audit.core(audit.words("a the red-square")) == ("the", "red", "square")
    assert audit.edit1(["a"], ["a", "b"])
    assert audit.edit1("abcd", "acd") and not audit.edit1("a", "a")
    assert not audit.edit1("ab", "ba")
    assert not audit.contains(("a", "c"), ("a", "b", "c"))
    assert not audit.contains((), ("a",))
    v = audit.classify("red disk", "red flat disk")
    assert "one_token_edit_two_retained" in v["flags"] and "strict_core_containment" not in v["flags"]


def test_non_text_metadata_and_ticket_cannot_influence_flags(monkeypatch):
    original = record()
    altered = dict(original, ticket="different", unrelated="right")
    altered["expressions"] = [dict(e, ignored=["red", "above"]) for e in original["expressions"]]
    observed = []
    classify = audit.classify

    def spy(x, y):
        observed.append((x, y))
        assert type(x) is type(y) is str
        return classify(x, y)

    monkeypatch.setattr(audit, "classify", spy)
    a, sa = audit.reduce_queue(*encode(original))
    b, sb = audit.reduce_queue(*encode(altered))
    assert observed == [("blue circle", "circle")]*2
    x, y = json.loads(a), json.loads(b)
    assert x.pop("ticket") != y.pop("ticket") and x == y
    for key in ("target_classes", "pair_cue_union", "target_flags", "pair_flags"):
        assert sa[key] == sb[key]
    assert b"circle" not in a and b"unrelated" not in b
    assert not any(k in str(sa) for k in ("synthetic", "circle"))


def test_new_fine_vocabulary_is_separate_from_old_rules(monkeypatch):
    a = audit.classify("prism", "rectangle")
    monkeypatch.setattr(audit, "FINE", {"extra": {"prism"}})
    b = audit.classify("prism", "rectangle")
    assert a["broad"] == b["broad"] and a["focused"] == b["focused"]
    assert not a["targets"][0]["fine_attribute"] and b["targets"][0]["fine_attribute"]


def test_counts_ordinals_and_sort_independence():
    first = record("one", "striped triangle", "upper sphere")
    second = record("two", "striped triangle", "red circle below")
    data, s = audit.reduce_queue(*encode(first, second))
    assert s["targets"] == 4 and s["pairs"] == 2
    assert s["target_classes"] == dict(fine_only=2, coarse_only=1, both=1, neither=0)
    assert s["pair_cue_union"] == dict(fine_only=0, coarse_only=0, both=2, neither=0)
    assert s["targets_with_fine"] == 3 and s["targets_with_coarse"] == 2
    assert s["distinct_folded_wordings"] == 3 and s["occurrences_of_repeated_wordings"] == 2
    assert s["triage_sha256"] == sha256(data).hexdigest()
    reversed_data, rev = audit.reduce_queue(*encode(second, first))
    assert reversed_data != data
    assert s["pair_flags"] == rev["pair_flags"]
    assert data == audit.reduce_queue(*encode(first, second))[0]
    assert [r["ticket"] for r in map(json.loads, data.splitlines())] == ["one", "two"]
    for row in map(json.loads, data.splitlines()):
        assert [e["ordinal"] for e in row["targets"]] == [0, 1]
        assert "approved" not in row and "decision" not in row


@pytest.mark.parametrize("bad", [
    [], [record(), record()], [record("")], [record(True)], [record("   ")],
    [dict(ticket="one", expressions=[])], [dict(ticket="one", expressions=[{}])],
    [dict(ticket="one", expressions=[{}, {}])], [record("a", None)], [record("a", 1)],
    [record("a", {"nested": "text"})],
])
def test_reject_bad_queues(bad):
    with pytest.raises(audit.Invalid):
        audit.reduce_queue(*encode(*bad))


def test_duplicate_field_and_bad_pin():
    blob = b'{"ticket":"a","ticket":"b","expressions":[]}\n'
    with pytest.raises(audit.Invalid, match="Duplicate"):
        audit.reduce_queue(blob, sha256(blob).hexdigest())
    raw, pin = encode(record())
    with pytest.raises(audit.Invalid, match="seal"):
        audit.reduce_queue(raw+b" ", pin)
    with pytest.raises(audit.Invalid, match="counts"):
        audit.build(raw, pin)


def test_exclusive_private_output_and_drift_check(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    raw, pin = encode(record())
    Path("fixture.jsonl").write_bytes(raw)
    args = ["--queue", "fixture.jsonl", "--sha256", pin]
    monkeypatch.setattr(audit.os, "umask", lambda *_: None)

    def bundle(blob, digest):
        rows, summary = audit.reduce_queue(blob, digest)
        return {"triage.jsonl": rows, "summary.json": audit._json(summary)}

    monkeypatch.setattr(audit, "build", bundle)
    audit.main(args)
    for file in ("triage.jsonl", "summary.json"):
        Path(file).chmod(0o600)
    audit.main([*args, "--check"])
    with pytest.raises(SystemExit):
        audit.main(args)
    Path("triage.jsonl").write_bytes(b"changed")
    with pytest.raises(SystemExit):
        audit.main([*args, "--check"])
    assert Path("triage.jsonl").read_bytes() == b"changed"
    out, err = capsys.readouterr()
    assert "circle" not in out+err and "synthetic" not in out+err
