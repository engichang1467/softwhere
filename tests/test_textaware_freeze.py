"""Checks for immutable development assignment, with no real data."""
import json

import pytest

from tools import freeze_textaware_development as panels


def _review(path, decisions):
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"cc": decisions}))
    return path


def test_strict_consensus(monkeypatch, tmp_path):
    monkeypatch.setattr(panels, "LIMITS", {"cc": 3})
    a = _review(tmp_path / "one.json", {"accepted": [1, 2], "excluded": {"0": "ambiguous"}})
    b = _review(tmp_path / "two.json", {"accepted": [2], "excluded": {"0": "other", "1": "unclear"}})
    assert panels.accepted([a, b]) == ({"cc": [2]}, {"cc": {"0": 1, "1": 1, "2": 1}})
    for paths in ([a], [a, a], [a, b, b]):
        with pytest.raises(ValueError):
            panels.accepted(paths)
    with pytest.raises(ValueError):
        panels.accepted([a, _review(tmp_path / "extra" / a.name, json.loads(b.read_text())["cc"])])


@pytest.mark.parametrize("yes,no", [
    ([True], {"0": "ambiguous"}), ([0, 0], {}), ([1], {"1": "other"}), ([0, 1, 2], {}),
    ([], {"0": "", "1": "other"}), ([0], {"01": "other"}), ([], {"1": "other"}),
])
def test_malformed_review(monkeypatch, tmp_path, yes, no):
    monkeypatch.setattr(panels, "LIMITS", {"cc": 2})
    a = _review(tmp_path / "one.json", {"accepted": [0, 1], "excluded": {}})
    b = _review(tmp_path / "two.json", {"accepted": yes, "excluded": no})
    with pytest.raises(ValueError):
        panels.accepted([a, b])


def test_equal_shards_and_immutable_manifest(tmp_path):
    rows = [{"x": i} for i in range(11)]
    assert panels._block(rows, 64) == rows[:8]
    assert panels._block(rows, 5) == rows[:4]
    path = tmp_path / "panels.jsonl"
    assert panels._write(path, rows)["images"] == len(rows)
    with pytest.raises(FileExistsError):
        panels._write(path, [])
    assert panels._rows(path) == rows
