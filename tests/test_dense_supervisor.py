"""Exercise the real launcher's handoff without starting Ray or claiming devices."""
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


@pytest.mark.parametrize("status", [0, 7])
def test_supervisor_exit_required_to_confirm(tmp_path, status):
    tpu = tmp_path / "tpu"
    tpu.mkdir()
    launch = tpu / "run_dense_replay.sh"
    shutil.copyfile(Path(__file__).resolve().parents[1] / "tpu" / launch.name, launch)
    (tpu / "study.sh").write_text("""
start_study() {
  out=$PWD/group
  mkdir "$out"
  echo revision > "$out/commit"
  sha256sum "$out/commit" > "$out/lock.sha256"
}
trial() {
  mkdir "$out/$1"
  echo '{}' > "$out/$1/complete.json"
}
git() { if [[ $1 == rev-parse ]]; then echo revision; fi; }
""")
    # Fail after unlinking the address, as a context manager can during exit.
    (tpu / "dense_ray_head.py").write_text("""
from pathlib import Path
import os, signal, sys, threading
stop = threading.Event()
signal.signal(signal.SIGTERM, lambda *_: stop.set())
address = Path(sys.argv[1])
address.write_text("local")
if not stop.wait(8):
    raise TimeoutError
address.unlink()
sys.exit(int(os.environ["SUPERVISOR_STATUS"]))
""")
    env = dict(PATH=os.environ["PATH"], DENSE_CPU_PY=sys.executable, DENSE_LOADER="ray-core",
               SUPERVISOR_STATUS=str(status))
    result = subprocess.run(["bash", str(launch), "pilot"], env=env, capture_output=True,
                            text=True, timeout=15)
    assert not (tmp_path / "group/ray.address").exists()
    assert (tmp_path / "group/confirmed.sha256").exists() == (status == 0)
    if status:
        assert result.returncode != 0 and "Ray supervisor failed" in result.stderr
    else:
        assert result.returncode == 0, result.stderr
