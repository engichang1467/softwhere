"""Run the actual launcher in a disposable tree with only bounded CPU stubs."""

from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

import pytest


STUB = r"""#!/usr/bin/env python3
import os, signal, sys, time
from pathlib import Path

case = os.environ["CASE"]
name = "observer" if sys.argv[0].endswith("observe41.py") else "worker"

def stop(signum, frame):
    Path(name + ".stopped").touch()
    sys.exit(0)

signal.signal(signal.SIGTERM, stop)
signal.alarm(8)
if name == "observer":
    if case == "default_term":
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
    if case != "empty_sensor":
        Path(sys.argv[1]).write_text('{"unix": %s}\n' % time.time())
    Path("observing").touch()
    if case == "observer_exit":
        sys.exit(0)
    signal.pause()
else:
    def arg(flag):
        return sys.argv[sys.argv.index(flag)+1]
    assert sys.argv[1:3] == ["-m", "tools.replay_textaware_support"]
    assert (arg("--trial"), arg("--seed"), arg("--stop")) == ("LC", "42", "128")
    out = Path(arg("--result"))
    assert out == Path("support") / arg("--mode") / "LC42"
    out.mkdir(parents=True)
    while not Path("observing").exists():
        time.sleep(.005)
    if case != "missing":
        profile = arg("--mode") == "profile"
        file = out / ("capture.json" if profile != (case == "wrong") else "complete.json")
        file.write_text("" if case == "empty" else '{"world_size": 4}')
    Path("running").touch()
    if case in ("interrupt", "observer_exit"):
        signal.pause()
    sys.exit(23 if case == "worker_error" else 0)
"""


def _run(mode, case, interrupt=None):
    tests = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory(prefix=".support-stub-", dir=tests) as temp:
        root = Path(temp)
        tpu = root / "tpu"
        tpu.mkdir()
        launcher = tpu / "run_textaware_support.sh"
        launcher.write_bytes((tests.parent / "tpu" / launcher.name).read_bytes())
        for name in ("observe41.py", "run_tpu_dist.sh"):
            (tpu / name).write_text(STUB)
            (tpu / name).chmod(0o700)
        (tpu / "python3").symlink_to(sys.executable)
        (tpu / "df").write_text("#!/bin/sh\necho header\necho a b c 9900000\n")
        (tpu / "df").chmod(0o700)
        if case == "empty_end":
            (tpu / "date").write_text("#!/bin/sh\nif ! test -e dated; then touch dated; echo 1; fi\n")
            (tpu / "date").chmod(0o700)
        for name in ("localized/receipts/LC42-128.json", "localized/main1/LC42/complete.json",
                     "support/score/LC42/complete.json"):
            if mode != "profile" and name.startswith("support/"):
                continue
            path = root / name
            path.parent.mkdir(parents=True)
            path.write_text("{}")
        env = dict(PATH=f"{tpu}:/usr/bin:/bin", CASE=case, PYTHONDONTWRITEBYTECODE="1",
                   LOCALIZED="localized", SUPPORT="support", STUDY_LOCK="private.lock",
                   MONITOR_PANE="stub", PILOT="pilot", DATA="data", CACHE="cache",
                   TEACHER="teacher", OFFLINE="offline")
        # Only signal this child. Its two stubs self-expire even if cleanup breaks.
        prefix = ["env", "--ignore-signal=HUP,INT"] if interrupt is not None else []
        proc = subprocess.Popen([*prefix, "/bin/bash", str(launcher), "LC42", mode], cwd=root, env=env,
                                start_new_session=True, stdin=subprocess.DEVNULL)
        try:
            if interrupt is not None:
                deadline = time.monotonic() + 4
                while not (root / "running").exists():
                    assert proc.poll() is None and time.monotonic() < deadline
                    time.sleep(.01)
                proc.send_signal(interrupt)
            code = proc.wait(timeout=4)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        job, = (root / "support/captures").iterdir()
        assert (job / "exit").read_text() == f"{code}\n"
        assert (job / "begin").stat().st_size > 0
        if case != "observer_exit":
            assert (root / "running").is_file()
        if interrupt is not None:
            assert (root / "worker.stopped").exists() and (root / "observer.stopped").exists()
            assert not (job / "end").exists()
        if code == 0:
            assert float((job / "end").read_text()) >= float((job / "begin").read_text())
            assert (job / "sensor.jsonl").stat().st_size
            assert (root / "observer.stopped").exists() == (case != "default_term")
        return code


@pytest.mark.parametrize("mode", ["score", "profile"])
@pytest.mark.parametrize("case", ["ok", "default_term"])
def test_complete_worker_and_observer(mode, case):
    assert _run(mode, case) == 0


@pytest.mark.parametrize("mode", ["score", "profile"])
@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGHUP, signal.SIGINT])
def test_interruption_despite_terminal_file(mode, sig):
    assert _run(mode, "interrupt", sig) == 128 + sig


@pytest.mark.parametrize("mode", ["score", "profile"])
@pytest.mark.parametrize("fault", [
    "missing", "empty", "wrong", "empty_sensor", "empty_end", "observer_exit", "worker_error",
])
def test_missing_evidence_or_unsuccessful_process(mode, fault):
    code = _run(mode, fault)
    assert code == (23 if fault == "worker_error" else 1)
