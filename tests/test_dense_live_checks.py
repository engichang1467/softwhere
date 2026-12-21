"""Exercise the PR55 readback CLI with temporary groups and entirely fake verification."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from lookwhere import dense_credit_checks as checks
from lookwhere.dense_credit_public import LIVE_MEASURED


ARMS = ("smoke", "targets", "control", "exchange", "replay", "live_exchange", "live_replay")
LIVE = {f"{arm}{seed}": (arm, seed) for seed in (42, 43) for arm in ARMS}


@pytest.fixture
def cli(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(checks.os, "umask", lambda mask: 0o077)
    receipts = {}

    def group(tag, *, live=True, confirmed=True, status="0"):
        arm, seed = (LIVE if live else checks.GROUPS)[tag]
        series = "pr55" if live else "pr54"
        root = Path(f"personal/{series}-{tag}/credit-{seed}")
        root.mkdir(parents=True)
        if confirmed:
            (root.parent / "confirmed.sha256").touch()
        if status is not None:
            root.with_suffix(".status").write_text(status)
        role = arm if arm in ("smoke", "targets") else "train"
        data = dict(seed=seed, role=role, arm=arm, run_id=f"{series}-{tag}")
        if live:
            data.update(commit=LIVE_MEASURED, artifacts={"pr55-evidence": {}, "xprof-profile": {}})
        receipts[root] = data
        return data

    def capture(rows, out):
        row, = rows
        assert row["root"] in receipts
        return [{k: row[k] for k in ("seed", "arm", "role")}]

    def run(out, *args):
        monkeypatch.setattr(sys, "argv", ["dense_credit_checks", out, *args])
        checks.main()

    verify = Mock(side_effect=lambda root, destination: receipts[root])
    monkeypatch.setattr(checks, "verify", verify)
    monkeypatch.setattr(checks, "profile_figures", capture)
    return SimpleNamespace(group=group, run=run, verify=verify)


def test_live_study_default_collects_all_fourteen_groups(cli):
    assert checks.LIVE_GROUPS == LIVE
    expected = {tag: cli.group(tag) for tag in LIVE}
    cli.run("checks", "--live-study")
    assert cli.verify.call_count == 14
    assert {p.name for p in Path("checks").iterdir()} == set(LIVE)
    for tag, data in expected.items():
        folder = Path("checks") / tag
        assert json.loads((folder / "readback.json").read_bytes()) == data
        assert json.loads((folder / "capture.json").read_bytes()) == {
            k: data[k] for k in ("seed", "arm", "role")}


def test_repeatable_tags_and_shared_name_require_live_opt_in(cli):
    live = cli.group("control42")
    old = cli.group("control42", live=False)
    cli.group("exchange143", live=False)
    cli.group("live_replay43")
    cli.run("old", "--tag", "control42", "--tag", "exchange143")
    cli.run("new", "--live-study", "--tag", "live_replay43", "--tag", "control42")
    for name, expected, other in (("old", old, "exchange143"), ("new", live, "live_replay43")):
        assert {p.name for p in Path(name).iterdir()} == {"control42", other}
        assert json.loads((Path(name) / "control42/readback.json").read_bytes()) == expected
    assert cli.verify.call_count == 4


@pytest.mark.parametrize("args", [
    ("--tag", "live_exchange42"), ("--live-study", "--tag", "exchange143"),
    ("--live-study", "--tag", "replay142"), ("--live-study", "--tag", "live_replay44"),
])
def test_cli_rejects_wrong_study_or_unknown_tag_before_verification(cli, args):
    live = "--live-study" in args
    cli.group("control42", live=live)
    with pytest.raises(SystemExit) as error:
        cli.run("checks", "--tag", "control42", *args)
    assert error.value.code == 2
    with pytest.raises(ValueError):
        checks.collect(args[-1], Path("checks"), live=live)
    cli.verify.assert_not_called()
    assert not Path("checks").exists()


@pytest.mark.parametrize("tag,change", [
    ("live_exchange42", {"seed": 43}),
    ("live_exchange42", {"seed": 42.0}),
    ("live_replay43", {"arm": "replay"}),
    ("live_exchange43", {"role": "live_exchange"}),
    ("targets42", {"role": "train"}),
    ("smoke43", {"role": "targets"}),
    ("control42", {"commit": "0" * 40}),
    ("replay43", {"artifacts": {"pr54-evidence": {}, "xprof-profile": {}}}),
    ("exchange42", {"artifacts": {"xprof-profile": {}}}),
    ("exchange43", {"artifacts": {"pr55-evidence": {}}}),
    ("targets43", {"artifacts": {"pr55-evidence": None, "xprof-profile": {}}}),
    ("control43", {"artifacts": {"pr54-evidence": {}, "pr55-evidence": {}, "xprof-profile": {}}}),
])
def test_rejects_mismatched_live_receipt_without_publishing(cli, tag, change):
    cli.group(tag).update(change)
    out = Path("checks")
    with pytest.raises(ValueError):
        checks.collect(tag, out, live=True)
    cli.verify.assert_called_once()
    assert not out.exists() or not list(out.iterdir())


@pytest.mark.parametrize("fields", [{"confirmed": False}, {"status": None}, {"status": "1"}])
def test_unconfirmed_live_group_cannot_fall_back_to_confirmed_legacy_group(cli, fields):
    cli.group("replay42", live=False)
    cli.group("replay42", **fields)
    with pytest.raises(ValueError):
        checks.collect("replay42", Path("checks"), live=True)
    cli.verify.assert_not_called()
    assert not Path("checks/replay42").exists()


def test_duplicate_tags_rejected_before_any_download(cli):
    cli.group("control43")
    with pytest.raises(SystemExit) as exc:
        cli.run("checks", "--live-study", "--tag", "control43", "--tag", "control43")
    assert exc.value.code == 2
    cli.verify.assert_not_called()
    assert not Path("checks").exists()


def test_collect_returns_live_run_and_preserves_existing_receipts(cli):
    data = cli.group("live_replay42")
    out = Path("checks")
    assert checks.collect("live_replay42", out, live=True) == data["run_id"]
    with pytest.raises(FileExistsError):
        checks.collect("live_replay42", out, live=True)
    cli.verify.assert_called_once()
    assert json.loads((out / "live_replay42/readback.json").read_bytes()) == data
