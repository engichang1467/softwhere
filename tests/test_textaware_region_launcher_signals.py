"""Exercise only a disposable copy of the shell launcher and fake CPU children."""
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import pytest


LAUNCHER = Path(__file__).resolve().parents[1] / "tpu/run_textaware_regions.sh"

_OBSERVER = """
from pathlib import Path
import os, signal, sys, time
case = os.environ["CASE"]
def stop(*args):
    Path("observer.stopped").touch()
    sys.exit(31 if case in ("monitor-error", "both-failed") else 0)
if case != "default-term":
    signal.signal(signal.SIGTERM, stop)
if case != "no-sensor":
    Path(sys.argv[1]).write_text("{}\\n")
Path("observer.ready").touch()
if case in ("early-zero", "early-error"):
    for _ in range(300):
        if Path("worker.ready").exists():
            Path("observer.stopped").touch()
            sys.exit(0 if case == "early-zero" else 29)
        time.sleep(.01)
    sys.exit(76)
time.sleep(10)
"""

_HELPERS = """
import hashlib, json
PANELS = {key: key + "-digest" for key in ("color", "smoke", "relation")}
def _rank_bindings(reg, shards):
    return [hashlib.sha256(json.dumps(dict(registration=reg, rank=i, receipt=r),
            sort_keys=True, separators=(",", ":")).encode()).hexdigest() for i,r in enumerate(shards)]
"""

_DRIVER = """#!/usr/bin/env python3
from pathlib import Path
import hashlib, json, os, signal, sys, time
from tools.replay_textaware_regions import PANELS, _rank_bindings

def arg(name):
    return sys.argv[sys.argv.index("--"+name)+1]

def stop(*args):
    Path("worker.stopped").touch()
    sys.exit(0)  # A cooperative child must not turn a signal into success.

signal.signal(signal.SIGTERM, stop)
for _ in range(300):
    if Path("observer.ready").exists():
        break
    time.sleep(.01)
else:
    sys.exit(75)
case = os.environ["CASE"]
if case in ("interrupt", "early-zero", "early-error"):
    Path("worker.ready").touch()
    time.sleep(8)
    sys.exit(88)
if case in ("failed", "both-failed"):
    sys.exit(37)
if "--panel" not in sys.argv:
    sys.exit(0)
panel, root = arg("panel"), Path(arg("result"))
root.mkdir(parents=True)
if case == "unsealed":
    sys.exit(0)
info = dict(world_size=4, seed=int(arg("seed")), checkpoint_sha256="a"*64)
if case == "wrong-seed":
    info["seed"] = 43
if panel == "profile":
    ranks = []
    for rank in range(4):
        folder = root / f"rank-{rank}"
        folder.mkdir()
        rec = dict(rank=rank)
        for name, suffix in [("trace","trace.json"), ("xplane","xplane.pb")]:
            data = (name + str(rank)).encode()
            if not (case == "missing-plane" and rank == 3 and name == "xplane"):
                (folder / ("test."+suffix)).write_bytes(data)
            rec[name+"_sha256"] = hashlib.sha256(data).hexdigest()
            if case == "bad-trace" and name == "trace" and rank == 1:
                rec["trace_sha256"] = "0"*64
        ranks.append(rec)
    end = dict(info, ranks=ranks, arm=arg("trial"), phase="localized_training_replay", updates_at_restore=128)
    path = root / "capture.json"
else:
    reg = dict(info, trial=arg("trial"), pilot_updates=int(arg("stop")), arm="C",
               mode="smoke" if panel == "smoke" else "score", manifest_sha256=PANELS[panel])
    if case == "wrong-panel":
        reg["manifest_sha256"] = PANELS["relation"]
    (root / "registration.json").write_text(json.dumps(reg))
    shards = []
    for rank in range(4):
        data = (str(rank)+"\\n").encode()
        shard = dict(sha256=hashlib.sha256(data).hexdigest(), decodes=8, wall_s=1.)
        shards.append(shard)
        (root / f"rank-{rank}.json").write_text(json.dumps(shard))
        if case != "missing-shard" or rank != 2:
            (root / f"rank-{rank}.jsonl").write_bytes(b"wrong" if case=="corrupt" else data)
    end = dict(reg, rank_bindings_sha256=_rank_bindings(reg, shards), decodes=32, max_shard_s=1.,
               elapsed_s=.5 if case=="short-clock" else 2.)
    path = root / "complete.json"
path.write_text("{" if case == "truncated" else json.dumps(end))
if case == "bad-teardown":
    sys.exit(47)
"""


def _run(home, action="color", case="ok", sig=None, stop=128):
    # No real paths, tmux panes, locks, model loaders or inherited tool configuration.
    root = home / "trial"
    for directory in ("tpu", "bin", "tools", "trial/receipts", "trial/preflight"):
        (home / directory).mkdir(parents=True)
    (root / "preflight/inputs.json").write_text("{}")
    if action != "fit" or stop == 128:
        prior = 1 if action == "fit" else stop
        (root / f"receipts/LC42-{prior}.json").write_text('{"checkpoint_sha256":"' + "a"*64 + '"}')
    shutil.copyfile(LAUNCHER, home / "tpu/launch.sh")
    (home / "tools/__init__.py").touch()
    (home / "tools/replay_textaware_regions.py").write_text(_HELPERS)
    (home / "tools/audit_textaware_regions.py").write_text(
        'import os, sys, pathlib\nif os.environ["CASE"] != "no-fit": pathlib.Path(sys.argv[-1]).write_text("{}")\n')
    (home / "tools/verify_textaware_region_fit.py").write_text(
        'import os, sys\nsys.exit(23 if os.environ["CASE"] == "failed-audit" else 0)\n')
    (home / "tpu/observe41.py").write_text(_OBSERVER)
    for name, body in (("tpu/run_tpu_dist.sh", _DRIVER), ("bin/df", "#!/bin/sh\necho header\necho x x x 9999999\n")):
        (home / name).write_text(body)
        (home / name).chmod(0o700)
    (home / "bin/python3").symlink_to(sys.executable)
    env = {k: str(home / k) for k in ("PILOT", "OFFLINE", "DATA", "CACHE", "TEACHER", "STUDY_LOCK")}
    env.update(TRIALS_ROOT=str(root), HOME=str(home), PATH=f"{home}/bin:/usr/bin:/bin",
               CPU=sys.executable, MONITOR_PANE="stub", CASE=case, PYTHONDONTWRITEBYTECODE="1")
    # Match an asynchronous launcher detached under nohup on the TPU host.
    prefix = ["env", "--ignore-signal=HUP,INT"] if sig is not None else []
    with subprocess.Popen([*prefix, "bash", "tpu/launch.sh", "LC42", action, str(stop)], cwd=home, env=env,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                          start_new_session=True) as child:
        if sig is not None:
            deadline = time.monotonic() + 5
            while not (home / "worker.ready").exists():
                assert child.poll() is None and time.monotonic() < deadline
                time.sleep(.01)
            child.send_signal(sig)  # Only the isolated launcher PID, never a process group.
        output, _ = child.communicate(timeout=6)
    activity, = (root / "captures").iterdir()
    assert (activity / "identity").read_text().strip() == f"LC42 {action} {stop}"
    assert (activity / "begin").stat().st_size
    if case != "default-term":
        assert (home / "observer.stopped").exists()
    assert int((activity / "exit").read_text()) == child.returncode, output
    assert ("Verified LC42 " in output) == (child.returncode == 0), output
    return child.returncode, activity, output


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGHUP, signal.SIGINT])
def test_signal_during_wait(tmp_path, sig):
    rc, activity, output = _run(tmp_path, case="interrupt", sig=sig)
    assert rc == 128 + sig, output
    assert (tmp_path / "worker.stopped").exists()
    assert not (activity / "end").exists()


@pytest.mark.parametrize(("case", "expected"), [("early-zero", 1), ("early-error", 29)])
def test_one_sample_does_not_excuse_early_monitor_exit(tmp_path, case, expected):
    rc, activity, output = _run(tmp_path, case=case)
    assert rc == expected, output
    assert (activity / "sensor.jsonl").read_text().splitlines() == ["{}"]
    assert (tmp_path / "worker.stopped").exists()
    assert not (activity / "end").exists()


@pytest.mark.parametrize(("case", "expected"), [("default-term", 0), ("monitor-error", 31), ("both-failed", 37)])
def test_monitor_shutdown_and_worker_status(tmp_path, case, expected):
    rc, activity, output = _run(tmp_path, case=case)
    assert rc == expected, output
    assert (activity / "end").exists() == (case != "both-failed")


@pytest.mark.parametrize(("action", "stop"), [("smoke", 1), ("fit", 1), ("fit", 128),
                                               ("color", 128), ("relation", 128), ("profile", 128)])
def test_success_requires_evidence(tmp_path, action, stop):
    rc, activity, output = _run(tmp_path, action, stop=stop)
    assert rc == 0, output
    assert float((activity / "end").read_text()) >= float((activity / "begin").read_text())


@pytest.mark.parametrize(("action", "case", "expected"), [
    ("color", "failed", 37), ("color", "bad-teardown", 47), ("fit", "failed-audit", 23),
    ("fit", "no-fit", None), ("color", "no-sensor", None), ("color", "unsealed", None),
    ("relation", "truncated", None), ("color", "missing-shard", None), ("smoke", "corrupt", None),
    ("color", "wrong-panel", None), ("profile", "wrong-seed", None), ("profile", "unsealed", None),
    ("profile", "missing-plane", None), ("profile", "bad-trace", None), ("color", "short-clock", None),
])
def test_reject_incomplete_or_failed_attempt(tmp_path, action, case, expected):
    rc, _, output = _run(tmp_path, action, case, stop=1 if action in ("fit", "smoke") else 128)
    assert rc > 0 and (expected is None or rc == expected), output
