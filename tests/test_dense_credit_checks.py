import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from lookwhere import dense_credit_checks as checks


@pytest.fixture
def paths(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    parent = Path("personal/pr54-exchange143")
    parent.mkdir(parents=True)
    (parent / "confirmed.sha256").touch()
    status = parent / "credit-43.status"
    status.write_text("0")
    receipt = dict(seed=43, role="train", arm="exchange1", run_id="tested")
    monkeypatch.setattr(checks, "verify", lambda *args: receipt)
    monkeypatch.setattr(checks, "profile_figures", lambda rows, out: [{"seed": rows[0]["seed"]}])
    return SimpleNamespace(out=Path("checks"), receipt=receipt, status=status)


def test_check_preserves_separate_cadences(paths):
    assert len(checks.GROUPS) == 14
    assert checks.GROUPS["exchange43"] == ("exchange", 43)
    assert checks.collect("exchange143", paths.out) == "tested"
    output = paths.out / "exchange143"
    assert json.loads((output / "readback.json").read_bytes()) == paths.receipt
    assert json.loads((output / "capture.json").read_bytes()) == {"seed": 43}
    with pytest.raises(FileExistsError):
        checks.collect("exchange143", paths.out)


def test_no_partial_acceptance(paths):
    paths.status.write_text("1")
    with pytest.raises(ValueError, match="Unconfirmed"):
        checks.collect("exchange143", paths.out)
    paths.status.write_text("0")
    paths.receipt["arm"] = "exchange"
    with pytest.raises(ValueError, match="identity"):
        checks.collect("exchange143", paths.out)
    assert not list(paths.out.iterdir())
