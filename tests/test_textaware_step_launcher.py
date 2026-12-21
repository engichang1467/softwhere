"""Exercise only a temporary launcher copy with synthetic child processes."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess as sp
import sys
import tempfile
import time

import pytest


# Check the project lock both ways. Helpers cannot inherit it, and a second
# open must still conflict even in the shutdown subprocess.
_CHILD = """
import fcntl, json, os, sys, time
from pathlib import Path
lock = Path("study.lock")
for entry in Path("/proc/self/fd").iterdir():
    try:
        assert not entry.samefile(lock)
    except FileNotFoundError:
        pass
with lock.open("a") as f:
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        pass
    else:
        raise AssertionError("project lock released")

def arg(option):
    return sys.argv[sys.argv.index(option) + 1]
"""

_OBSERVER = _CHILD + """
assert arg("--pane") == "mock:0.3"
assert "PARENT_MARKER" not in os.environ
if Path("bad-pane").exists():
    sys.exit(9)
with Path(sys.argv[1]).open("x") as output:
    if not Path("no-samples").exists():
        print(json.dumps({"unix": time.time(), "hbm_pct": [0]*4,
                          "tensorcore_pct": [1]*4, "duty_pct": [2]*4}), file=output, flush=True)
    while True:
        time.sleep(0.02)
"""

_SERVICE = _CHILD + """
assert os.environ.get("SOFTWHERE_BACKEND") == "cpu"
assert os.environ.get("TPU_VISIBLE_CHIPS") == ""
assert "PARENT_MARKER" not in os.environ
sock = Path(arg("--sock-dir"))
assert sock.stat().st_mode & 0o777 == 0o700
ready, stop = sock / "ready", sock / "stop"
op = sys.argv[1]
if op == "serve":
    out = Path(arg("--scratch-dir"))
    assert arg("--data-dir") == "captions"
    assert arg("--cache-dir") == "cache"
    assert arg("--lookwhere-checkpoint") == "teacher"
    if Path("bad-service").exists():
        sys.exit(13)
    time.sleep(0.08)
    ready.touch(exist_ok=False)
    deadline = time.monotonic() + 15
    while not stop.exists():
        if Path("lost-service").exists() and (out / "entered").exists():
            ready.unlink()
            sys.exit(19)
        assert time.monotonic() < deadline
        time.sleep(0.01)
    time.sleep(0.05)
    stop.unlink()
    ready.unlink()
    (out / "stopped").touch()
    if Path("bad-shutdown").exists():
        sys.exit(17)
elif op == "ready":
    sys.exit(0 if ready.exists() else 1)
elif op == "shutdown":
    assert ready.exists()
    stop.touch(exist_ok=False)
else:
    raise AssertionError
"""

_DRIVER = _CHILD + """
assert os.environ["PARENT_MARKER"] == "kept"
out = Path(arg("--output"))
sock = Path(arg("--sock-dir"))
assert (sock / "ready").exists() and (out / "sensor.jsonl").is_file()
with (out / "invocation.json").open("x") as f:
    json.dump(sys.argv[1:], f)
if Path("block").exists():
    (out / "entered").touch()
    time.sleep(15)
if Path("bad-driver").exists():
    sys.exit(23)
"""


@pytest.fixture
def rig():
    source = Path(__file__).resolve().parents[1] / "tpu" / "run_textaware_steps.sh"
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
        root = Path(directory)
        (root / "tpu").mkdir()
        (root / "tools").mkdir()
        shutil.copyfile(source, root / "tpu/run_textaware_steps.sh")
        (root / "tools/__init__.py").touch()
        (root / "tools/textaware_ray_stream.py").write_text(_SERVICE)
        (root / "tpu/observe41.py").write_text(_OBSERVER)
        (root / "stub.py").write_text(_DRIVER)
        driver = root / "tpu/run_tpu_dist.sh"
        driver.write_text('#!/bin/bash\nexec "$CPU" -ISB stub.py "$@"\n')
        driver.chmod(0o700)
        env = dict(CPU=sys.executable, PATH=os.defpath, PILOT="pilot dir", DATA="captions",
                   CACHE="cache", TEACHER="teacher", MONITOR_PANE="mock:0.3", PARENT_MARKER="kept",
                   STEPS_ROOT=str(root / "attempts"), STUDY_LOCK=str(root / "study.lock"))
        yield root, env


def _invoke(rig, *args, background=False):
    root, env = rig
    command = ["bash", "tpu/run_textaware_steps.sh", *args]
    if background:
        return sp.Popen(command, cwd=root, env=env)
    return sp.run(command, cwd=root, env=env, timeout=12).returncode


def _receipt(root, status):
    out = root / "attempts/A42"
    assert (out / "exit").read_text() == f"{status}\n"
    timing = json.loads((out / "timing.json").read_text())
    assert timing["exit"] == status
    assert out.stat().st_mode & 0o777 == 0o700
    assert all(path.stat().st_mode & 0o077 == 0 for path in out.iterdir())
    with (root / "study.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return timing


@pytest.mark.parametrize(("failure", "status"), [(None, 0), ("bad-driver", 23), ("bad-shutdown", 1)])
def test_attempt(rig, failure, status):
    root, _ = rig
    if failure:
        (root / failure).touch()
    extra = ["--example", "two words", "$HOME; *", "--another=value"]
    assert _invoke(rig, "43", "pairs", "A42", *extra) == status
    timing = _receipt(root, status)
    out = root / "attempts/A42"
    assert (out / "stopped").exists()
    assert timing["ready"] and timing["shutdown_ack"] and timing["sensor_nonempty"]
    assert timing["driver_exit"] == (23 if failure == "bad-driver" else 0)
    assert timing["service_exit"] == (17 if failure == "bad-shutdown" else 0)
    assert timing["monitor_exit"] == -signal.SIGTERM
    assert timing["seed"] == 43 and timing["mode"] == "pairs"
    previous = 0
    for name in ("startup", "driver", "teardown"):
        start, end = timing[name + "_start_epoch_s"], timing[name + "_end_epoch_s"]
        assert 0 <= previous <= start < end
        assert timing[name + "_s"] == pytest.approx(end - start, abs=1e-6)
        previous = end
    assert timing["startup_s"] >= 0.08 and timing["teardown_s"] >= 0.05
    argv = json.loads((out / "invocation.json").read_text())
    sock = argv[argv.index("--sock-dir") + 1]
    assert not Path(sock).exists()
    assert argv == ["-m", "tools.measure_textaware_step", "--seed", "43", "--mode", "pairs",
                    "--pilot", "pilot dir", "--data-dir", "captions", "--cache-dir", "cache",
                    "--lookwhere-checkpoint", "teacher", "--output", str(out), "--sock-dir", sock, *extra]
    assert _invoke(rig, "42", "recovery", "A42") != 0
    assert _receipt(root, status) == timing


@pytest.mark.parametrize("failure", ["bad-pane", "bad-service"])
def test_startup_failure_skips_driver(rig, failure):
    root, _ = rig
    (root / failure).touch()
    assert _invoke(rig, "42", "profile", "A42") == 1
    timing = _receipt(root, 1)
    assert timing["driver_exit"] is None
    assert not (root / "attempts/A42/invocation.json").exists()


def test_interruption_and_competing_study(rig):
    root, _ = rig
    (root / "block").touch()
    proc = _invoke(rig, "42", "smoke", "A42", background=True)
    try:
        out = root / "attempts/A42"
        deadline = time.monotonic() + 8
        while not (out / "entered").exists():
            assert proc.poll() is None and time.monotonic() < deadline
            time.sleep(0.02)
        assert _invoke(rig, "43", "components", "B43") != 0
        assert not (root / "attempts/B43").exists()
        proc.terminate()
        assert proc.wait(timeout=6) == 143
        timing = _receipt(root, 143)
        assert timing["driver_exit"] == -signal.SIGTERM and timing["shutdown_ack"]
        assert timing["service_exit"] == 0 and (out / "stopped").exists()
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=8)


@pytest.mark.parametrize("args", [(), ("44", "smoke", "A"), ("43", "invalid", "A"),
                                  ("42", "screen", "../A"), ("42", "components", ""),
                                  ("42", "smoke", "A", "--output=bad"),
                                  ("42", "smoke", "A", "--sock-dir", "bad")])
def test_reject_before_creating_output(rig, args):
    assert _invoke(rig, *args) != 0
    assert not (rig[0] / "attempts").exists()


@pytest.mark.parametrize(("key", "value"), [("CPU", "python"), ("DATA", ""), ("STEPS_ROOT", "")])
def test_missing_environment(rig, key, value):
    rig[1][key] = value
    assert _invoke(rig, "42", "screen", "A42") != 0
    assert not (rig[0] / "attempts").exists()


def test_lost_service_aborts_only_this_driver(rig):
    root, _ = rig
    (root / "lost-service").touch()
    (root / "block").touch()
    assert _invoke(rig, "43", "recovery", "A42") == 1
    timing = _receipt(root, 1)
    assert timing["service_exit"] == 19 and not timing["shutdown_ack"]
    assert timing["driver_exit"] == -signal.SIGTERM
    assert timing["driver_start_epoch_s"] <= timing["driver_end_epoch_s"]


def test_no_samples_is_explicit(rig):
    root, _ = rig
    (root / "no-samples").touch()
    assert _invoke(rig, "42", "screen", "A42") == 0
    assert not _receipt(root, 0)["sensor_nonempty"]
    assert (root / "attempts/A42/sensor.jsonl").read_bytes() == b""
