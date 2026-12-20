"""Cross-session PR50 guards. No external data, W&B or hardware needed."""

import os
import sys
from hashlib import sha256

import numpy as np
import pytest

from lookwhere import dense_gap_report as report
from lookwhere import wandb_xprof


def sessions(monkeypatch):
    keys = [f"row-{i}" for i in range(1100)]
    scenes = {k: f"scene-{i}" for i, k in enumerate(keys)}
    rows = []
    for i, (seed, role) in enumerate(report.ORDER):
        chips = [dict(rank=r, pci=[str(r)], vfio_groups=[r]) for r in range(4)]
        audit = dict(seed=seed, role=role, run=str(i), receipt=str(i), lock="l", commit="h",
                     chips=chips, comparisons={m: dict(screen=True) for m in report.ARMS})
        intervals = [(10*j+1, 10*j+9) for j in range(32*i, 32*i+32)]
        plan = report.plan_for(keys, scenes, seed, role == "B")
        rows.append(dict(audit=audit, intervals=intervals, plan=plan, root=None))
    monkeypatch.setattr(report, "compare_sessions", lambda *a, methods: {
        m: dict(sites=0, counts=0, stamps=0) for m in methods
    })
    return rows


def test_all_sessions_required(monkeypatch):
    rows = sessions(monkeypatch)
    rows[2]["audit"]["comparisons"]["cached_plan"]["screen"] = False
    out = report.series(rows)
    assert out["order"] == ["42A", "42B", "43B", "43A"]
    assert out["all_sessions_pass"] == dict(soft_rank8=True, cached_sites=True, cached_plan=False)
    assert [s["rotated_blocks"] for s in out["cross_session"].values()] == [32, 32]


@pytest.mark.parametrize("change", [
    "reorder", "reuse", "missing", "overlap", "drift", "duplicate", "rank", "lock", "identity",
])
def test_invalid_series(monkeypatch, change):
    rows = sessions(monkeypatch)
    if change == "reorder":
        rows.reverse()
    elif change == "reuse":
        rows[1]["audit"]["run"] = "0"
    elif change == "missing":
        rows[1]["intervals"].pop()
    elif change == "overlap":
        rows[1]["intervals"][0] = rows[0]["intervals"][-1]
    elif change == "drift":
        rows[3]["plan"]["warm"].reverse()
    elif change == "duplicate":
        rows[2]["audit"]["chips"][0]["pci"] = ["1"]
    elif change == "rank":
        rows[2]["audit"]["chips"][0]["pci"] = ["4"]
    elif change == "lock":
        rows[1]["audit"]["lock"] = "new"
    else:
        for row in rows[1:3]:
            row["plan"]["blocks"].reverse()
    with pytest.raises(ValueError):
        report.series(rows)


def test_reject_disagreement(monkeypatch):
    rows = sessions(monkeypatch)
    monkeypatch.setattr(report, "compare_sessions", lambda *a, methods: {
        m: dict(sites=0, counts=1, stamps=0) for m in methods
    })
    with pytest.raises(ValueError, match="Output changed"):
        report.series(rows)


def test_signed_paired_effect_and_checksum(tmp_path):
    times = np.broadcast_to(np.array([9, 5, 7, 4], dtype=np.int64) * 1_000_000, (32, 32, 4))
    result = report.paired_deltas(times)
    assert result["soft_rank8_minus_cached_sites"] == dict(
        median_ms=2., ci_ms=[2., 2.], positive_blocks=32)
    assert result["cached_plan_minus_grid"]["ci_ms"] == [-1., -1.]
    with pytest.raises(ValueError, match="complete timing"):
        report.paired_deltas(times[1:])
    path = tmp_path / "block.npz"
    np.savez(path, begin_ns=1, end_ns=20_000_000_000, elapsed_ns=times[0])
    pin = sha256(path.read_bytes()).hexdigest()
    assert np.array_equal(report.block_values(path, pin)[2], times[0])
    with path.open("ab") as stream:
        stream.write(b"x")
    with pytest.raises(ValueError, match="SHA-256"):
        report.block_values(path, pin)


@pytest.mark.parametrize("flags,role", [([], "A"), (["--rotate"], "B"),
                                        (["--rotate", "--preflight"], "B --preflight")])
def test_sanitized_gap_command(monkeypatch, flags, role):
    monkeypatch.delenv("SOFTWHERE_MAKE_TARGET", raising=False)
    monkeypatch.setenv("SOFTWHERE_LAUNCHER", "tpu/run_gap_feasibility.sh")
    monkeypatch.setattr(sys, "argv", [
        "/private/lookwhere/dense_gap_run.py", "--seed", "43", *flags, "--output", "private",
        "--secret=token", "--", "--rotate", "--preflight",
    ])
    assert wandb_xprof._launch_metadata() == {
        "launch_command": "./tpu/run_gap_feasibility.sh 43 " + role,
        "script_command": " ".join(["python -m lookwhere.dense_gap_run --seed 43", *flags]),
    }


def test_gap_dotenv_cannot_restore_run_identity(monkeypatch, tmp_path):
    monkeypatch.setenv("SOFTWHERE_LAUNCHER", "tpu/run_gap_feasibility.sh")
    monkeypatch.setenv("WANDB_GROUP", "fresh-trial")
    keys = ("WANDB_RUN_ID", "WANDB_RESUME", "WANDB_NAME")
    for key in (*keys, "wandb_name"):
        monkeypatch.delenv(key, raising=False)
    path = tmp_path / ".env"
    path.write_text("export WANDB_RUN_ID=old\nWANDB_RESUME=allow\nwandb_name=old\nWANDB_GROUP=old\n")
    # Isolate the test from real host credentials.
    monkeypatch.setattr(wandb_xprof.Path, "is_file", lambda file: file == path)
    assert wandb_xprof.load_dotenv_files([path]) == [path]
    assert all(key not in os.environ for key in (*keys, "wandb_name"))
    assert os.environ["WANDB_GROUP"] == "fresh-trial"
