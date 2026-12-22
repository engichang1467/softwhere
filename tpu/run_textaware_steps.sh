#!/usr/bin/env bash
# One private TextAware systems attempt. CPU is the absolute Ray-venv python.
# The distributed wrapper retains the caller's separate TPU environment.
set -euo pipefail
umask 077
cd -- "$(dirname -- "$0")/.."
[[ "${CPU:-}" == /* && -f "$CPU" && -x "$CPU" ]] || {
    echo "Set CPU to the absolute CPU Python executable" >&2
    exit 2
}
# A single supervisor owns the lock. No descriptor or shell trap is delegated
# to torchrun, the observer, the service, or any of their descendants.
exec "$CPU" -ISB - "$@" <<'PY'
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import stat
import subprocess as sp
import sys
import tempfile
import time


env = os.environ
required = ("STEPS_ROOT", "PILOT", "DATA", "CACHE", "TEACHER", "STUDY_LOCK", "MONITOR_PANE")
modes = ("smoke", "bridge", "screen", "pairs", "profile", "components", "recovery")
fixed = ("--seed", "--mode", "--pilot", "--data-dir", "--cache-dir",
         "--lookwhere-checkpoint", "--output", "--sock-dir")
if len(sys.argv) < 4 or any(not env.get(k, "").strip() for k in required):
    sys.exit("Expected SEED MODE TAG [EXTRA] and the required launcher environment")
seed, mode, tag, *extra = sys.argv[1:]
if (seed not in ("42", "43") or mode not in modes or not re.fullmatch("[a-zA-Z0-9]+", tag)
        or any(arg.partition("=")[0] in fixed for arg in extra)):
    sys.exit("Invalid seed, mode, tag, or repeated launcher option")

cancelled = 0


def cancel(number, frame):
    global cancelled
    cancelled = 128 + number


for sig in (signal.SIGINT, signal.SIGHUP, signal.SIGTERM):
    signal.signal(sig, cancel)

lock = os.open(env["STUDY_LOCK"], os.O_WRONLY | os.O_CREAT | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
if not stat.S_ISREG(os.fstat(lock).st_mode):
    sys.exit("Invalid study lock")
try:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    sys.exit("Another study owns this lock")

root = Path(env["STEPS_ROOT"]).absolute()
root.mkdir(mode=0o700, parents=True, exist_ok=True)
if root.is_symlink():
    sys.exit("Invalid steps root")
attempt = root.resolve() / tag
try:
    attempt.mkdir(mode=0o700)
except FileExistsError:
    sys.exit("Attempt already exists")

cpu = env["CPU"]
service_env = dict(HOME=str(attempt), PATH=str(Path(cpu).parent) + os.pathsep + os.defpath,
                   PYTHONPATH=os.pathsep.join((str(Path.cwd()), str(Path.cwd() / "lookwhere"))),
                   SOFTWHERE_BACKEND="cpu", TORCH_DEVICE_BACKEND_AUTOLOAD="0",
                   TPU_VISIBLE_CHIPS="", CUDA_VISIBLE_DEVICES="", WANDB_MODE="disabled",
                   HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", PYTHONNOUSERSITE="1",
                   OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
inputs = ["--data-dir", env["DATA"], "--cache-dir", env["CACHE"],
          "--lookwhere-checkpoint", env["TEACHER"]]
service = [cpu, "-Bs", "-m", "tools.textaware_ray_stream"]
sensor = attempt / "sensor.jsonl"
timing = dict(seed=int(seed), mode=mode, ready=False, shutdown_ack=False)
driver = ray = monitor = sock = None


def start(name):
    stamp = time.time_ns()
    timing[name + "_start_epoch_s"] = stamp / 1e9
    return stamp


def finish(name, stamp):
    end = time.time_ns()
    timing[name + "_end_epoch_s"] = end / 1e9
    timing[name + "_s"] = (end - stamp) / 1e9


def launch(log, command, child_env=None):
    with (attempt / log).open("xb") as out:
        return sp.Popen(command, stdin=sp.DEVNULL, stdout=out, stderr=sp.STDOUT,
                        env=child_env, close_fds=True, start_new_session=True)


def control(action):
    return sp.run([*service, action, "--sock-dir", sock], env=service_env,
                  stdin=sp.DEVNULL, stdout=sp.DEVNULL, stderr=sp.DEVNULL,
                  close_fds=True, start_new_session=True, timeout=10).returncode == 0


def check():
    if cancelled or monitor.poll() is not None or ray.poll() is not None:
        raise RuntimeError("Attempt interrupted or helper exited")


def unique_fields(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate monitor field")
    return obj


def monitor_ready(since):
    # observe41.py appends a JSON object and newline, then flushes. A read
    # may race either write. Only consume the prefix ending in a newline.
    if sensor.is_symlink():
        raise ValueError("Unexpected monitor link")
    if not sensor.is_file():
        return False
    with sensor.open("rb") as stream:
        data = stream.read(1 << 20)  # At most ~710 normal polls during startup.
    if len(data) == 1 << 20:
        raise ValueError("Unexpected monitor volume")
    now = time.time()
    fields = ("hbm_pct", "tensorcore_pct", "duty_pct")
    latest = None
    for line in data.split(b"\n")[:-1]:
        row = json.loads(line, object_pairs_hook=unique_fields)
        if not (type(row) is dict and row.keys() == {"unix", *fields}
                and type(row["unix"]) in (int, float) and since <= row["unix"] <= now
                and all(type(row[k]) is list and len(row[k]) == 4
                        and all(type(v) in (int, float) and 0 <= v <= 100 for v in row[k])
                        for k in fields)):
            raise ValueError("Invalid four-slot monitor sample")
        latest = row["unix"]
    return latest is not None and now - latest <= 8


def stop(child):
    # Every child leads its own session. While the leader is unreaped its
    # process group ID cannot be reused. Never target a name or a shared PGID.
    for sig in (signal.SIGTERM, signal.SIGKILL):
        if child.poll() is not None:
            return
        try:
            os.killpg(child.pid, sig)
        except ProcessLookupError:
            pass
        try:
            child.wait(timeout=30)
            return
        except sp.TimeoutExpired:
            continue
    raise TimeoutError("Child did not stop")


def close_service():
    if ray is None or ray.poll() is not None:
        return False
    try:
        timing["shutdown_ack"] = control("shutdown")
        return timing["shutdown_ack"] and ray.wait(timeout=180) == 0
    finally:
        stop(ray)


status = 1
phase = "startup"
try:
    sock = Path(tempfile.mkdtemp(prefix="sw62-", dir="/dev/shm"))
    monitor_env = {k: env[k] for k in ("PATH", "TMUX", "TMUX_TMPDIR", "LANG", "LC_ALL") if k in env}
    monitor_started = time.time()
    monitor = launch("monitor.log", [cpu, "-ISB", "tpu/observe41.py", sensor,
                                     "--pane", env["MONITOR_PANE"]], monitor_env)
    begin = start("startup")
    try:
        ray = launch("ray.log", [*service, "serve", "--sock-dir", sock,
                                "--scratch-dir", attempt, *inputs], service_env)
        deadline = time.monotonic() + 360
        while True:
            check()
            if time.monotonic() >= deadline:
                raise TimeoutError("Readiness timeout")
            if control("ready"):
                break
            time.sleep(0.5)
        # Keep the existing startup clock and deadline. Give a slow pane
        # at most eight additional seconds after the four actors are ready.
        phase = "monitor"
        deadline = min(deadline, time.monotonic() + 8)
        while True:
            check()
            if time.monotonic() >= deadline:
                raise TimeoutError("Missing recent four-slot monitor sample")
            if monitor_ready(monitor_started):
                check()
                timing["ready"] = True
                break
            time.sleep(0.1)
    finally:
        finish("startup", begin)

    phase = "driver"
    begin = start("driver")
    try:
        driver = launch("driver.log", ["./tpu/run_tpu_dist.sh", "-m", "tools.measure_textaware_step",
                                      "--seed", seed, "--mode", mode, "--pilot", env["PILOT"],
                                      *inputs, "--output", attempt, "--sock-dir", sock, *extra])
        while driver.poll() is None:
            check()
            try:
                driver.wait(timeout=0.2)
            except sp.TimeoutExpired:
                pass
        status = driver.returncode if driver.returncode >= 0 else 128 - driver.returncode
    finally:
        if driver is not None:
            stop(driver)
        finish("driver", begin)
except Exception as exc:
    timing["error"] = phase + ":" + type(exc).__name__
    status = status or 1
finally:
    begin = start("teardown")
    try:
        if not close_service():
            status = status or 1
    except Exception as exc:
        timing["teardown_error"] = type(exc).__name__
        status = status or 1
    finally:
        finish("teardown", begin)
    try:
        if monitor is not None:
            if monitor.poll() is not None:
                status = status or 1
            stop(monitor)
            if monitor.returncode not in (0, -signal.SIGTERM):
                status = status or 1
        # The reporter separately checks coverage inside each measured window.
        timing["sensor_nonempty"] = sensor.is_file() and sensor.stat().st_size > 0
    except Exception as exc:
        timing["monitor_error"] = type(exc).__name__
        status = status or 1
    if sock is not None:
        try:
            sock.rmdir()  # Only our fresh directory, and only if empty.
        except OSError:
            timing["socket_cleanup_failed"] = True
            status = status or 1
    for name, child in (("driver", driver), ("service", ray), ("monitor", monitor)):
        timing[name + "_exit"] = child.returncode if child is not None else None
    status = cancelled or status
    timing["exit"] = status
    with (attempt / "timing.json").open("x") as out:
        print(json.dumps(timing, sort_keys=True), file=out)
    with (attempt / "exit").open("x") as out:
        print(status, file=out)
sys.exit(status)
PY
