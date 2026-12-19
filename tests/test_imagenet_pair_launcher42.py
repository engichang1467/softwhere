"""Exercise the two shell launchers with synthetic topology and no TPU runtime."""
import fcntl
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = "tpu/run_imagenet_pairs42.sh"
FIT_COMMIT = "7c36289f318ac551893e6abca7d050617b5aa265"

WORKER = r"""
import fcntl
import os
from pathlib import Path
import sys

env = os.environ
group, output = Path(env["GROUP"]), Path(env["OUTPUT"])
assert sys.argv[1:] == [
    "--nproc_per_node=" + env.get("CHIPS", "4"), "tools/imagenet_replay42.py",
    "--data", env["IMAGENET_PACK"], "--weights", env["DINO_WEIGHTS"],
    "--group", str(group), "--output", str(output),
]
assert env["SOFTWHERE_BACKEND"] == env["SOFTWHERE_DEVICE"] == "tpu"
assert env["SOFTWHERE_AMP_DTYPE"] == "bfloat16"
assert env["HF_DATASETS_OFFLINE"] == env["HF_HUB_OFFLINE"] == "1"
assert env["SOFTWHERE_XPROF"] == "0"
assert {k: v for k, v in env.items() if k.startswith("WANDB_")} == {"WANDB_MODE": "disabled"}
with (group.parent / "tpu-study.lock").open() as lock:
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        pass
    else:
        raise AssertionError("training lock not held")
fault = env.get("FAULT")
pairs = output / "pairs.json"
if fault == "linked":
    pairs.symlink_to(group / "train.ok")
elif fault != "missing":
    with pairs.open("x") as f:
        f.write("{" if fault == "partial" else '{\n  "fixture": true\n}\n')
for rank in env.get("RANKS", "3 0 2 1").split():
    print(f"Completed ImageNet paired rank={rank}", end="")
if fault == "fatal":
    print("SIGSEGV")
if fault == "exit":
    sys.exit(7)
"""


@pytest.fixture
def launch(tmp_path):
    # The reporting checkout has no local study lock. The inputs belong to training.
    repo = tmp_path / "report"
    group = tmp_path / "fit/personal/h5 group"
    output = tmp_path / "fresh pairs"
    (repo / "tpu").mkdir(parents=True)
    (repo / "tools").mkdir()
    (repo / "tools/imagenet_replay42.py").write_text("# fixture\n")
    for name in (SCRIPT, "tpu/study.sh", "tpu/run_tpu_dist.sh"):
        shutil.copy(ROOT / name, repo / name)
    (group / "train/recovery").mkdir(parents=True)
    (group.parent / "tpu-study.lock").touch()
    (group / "commit").write_text(FIT_COMMIT + "\n")
    (group / "train.ok").write_text("finished")
    for name in ("warmup", "final"):
        (group / f"train/recovery/{name}.pt").write_text(name)
    pack = tmp_path / "image pack"
    pack.mkdir()
    (pack / "manifest.json").write_text("{}")
    weights = tmp_path / "dino weights"
    weights.write_text("base")

    def executable(name, text):
        path = tmp_path / name
        path.write_text(text)
        path.chmod(0o755)
        return str(path)

    executable("findmnt", '#!/bin/bash\necho "${MOUNT:-/mnt/data}"\n')
    executable("pgrep", '#!/bin/bash\nexit "${IDLE_RC:-1}"\n')
    env = dict(PATH=f"{tmp_path}:/usr/bin:/bin", GROUP=str(group),
               IMAGENET_PACK=str(pack), DINO_WEIGHTS=str(weights), WANDB_MODE="online",
               WANDB_RUN_ID="unrelated", SOFTWHERE_XPROF="1",
               PY=executable("topology", '#!/bin/bash\necho "WORLD_SIZE=${CHIPS:-4}"\n'),
               TORCHRUN=executable("worker", f"#!{sys.executable} -ISB\n" + WORKER))

    def run(destination=output.name, *, study=group.relative_to(tmp_path), **options):
        options["OUTPUT"] = str((tmp_path / destination).resolve())
        return subprocess.run(["bash", str(repo / SCRIPT), str(study), str(destination)],
                              cwd=tmp_path, env=env | options, text=True, capture_output=True, timeout=10)

    return run, group, output


def assert_sealed(output):
    digest = sha256((output / "pairs.json").read_bytes()).hexdigest()
    assert (output / "pairs.ok").read_bytes() == (digest + "\n").encode("ascii")


def test_one_private_replay_and_no_overwrite(launch):
    run, group, output = launch
    result = run()
    assert result.returncode == 0, result.stderr
    assert_sealed(output)
    assert output.stat().st_mode & 0o777 == 0o700
    before = {p: p.read_bytes() for p in output.iterdir()}
    assert run().returncode != 0
    assert {p: p.read_bytes() for p in output.iterdir()} == before
    assert (group / "train.ok").read_text() == "finished"
    assert not (output.parent / "report/personal/tpu-study.lock").exists()


@pytest.mark.parametrize("fault", ["missing-driver", "training-checkout"])
def test_require_separate_reporting_checkout(launch, tmp_path, fault):
    run, group, output = launch
    if fault == "missing-driver":
        (tmp_path / "report/tools/imagenet_replay42.py").unlink()
    else:
        (tmp_path / "fit/personal").rename(tmp_path / "report/personal")
        # Resolve the original path through its alias to the reporting checkout.
        (tmp_path / "fit/personal").symlink_to(tmp_path / "report/personal")
    result = run()
    assert result.returncode != 0
    assert ("imagenet_replay42.py" if fault == "missing-driver" else "separate reporting checkout") in result.stderr
    assert not output.exists()


@pytest.mark.parametrize("fault", ["missing", "empty", "linked", "short", "invalid", "other-fit", "extra"])
def test_require_original_commit_before_launch(launch, fault):
    run, group, output = launch
    receipt = group / "commit"
    if fault == "missing":
        receipt.unlink()
    elif fault == "linked":
        receipt.symlink_to(receipt.rename(group / "other"))
    else:
        receipt.write_text({"empty": "", "short": "a" * 8, "invalid": "g" * 40,
                            "other-fit": "a" * 40, "extra": FIT_COMMIT + "\n" + "b" * 40}[fault])
    result = run()
    assert result.returncode != 0 and "commit" in result.stderr
    assert not output.exists()


@pytest.mark.parametrize("area", ["checkout", "group", "recovery", "pack", "shard"])
@pytest.mark.parametrize("via_alias", [False, True])
def test_reject_protected_output_before_mkdir(launch, tmp_path, area, via_alias):
    run, group, _ = launch
    pack = tmp_path / "image pack"
    (pack / "val-00000").mkdir()
    parent = {"checkout": group.parent.parent, "group": group, "recovery": group / "train/recovery",
              "pack": pack, "shard": pack / "val-00000"}[area]
    dest = parent / "fresh"
    if via_alias:
        # The OS resolves the symlink before "..". Lexical normalization would escape to tmp_path.
        (parent / "nested").mkdir()
        (tmp_path / "alias").symlink_to(parent / "nested")
        dest = Path("alias/../fresh")
    (tmp_path / "study-link").symlink_to(group)
    (tmp_path / "pack-link").symlink_to(pack)
    result = run(dest, study="study-link", IMAGENET_PACK="pack-link")
    assert result.returncode != 0 and "outside" in result.stderr
    assert not (parent / "fresh").exists()
    assert not (tmp_path / "fresh").exists()


@pytest.mark.parametrize("name", ["fit-results", "image pack-results"])
def test_allow_similarly_named_sibling(launch, tmp_path, name):
    run, _, _ = launch
    reports = tmp_path / name
    reports.mkdir()
    result = run(reports / "pairs")
    assert result.returncode == 0, result.stderr
    assert_sealed(reports / "pairs")


def test_training_lock_excludes_replay(launch):
    run, group, output = launch
    with (group.parent / "tpu-study.lock").open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert run().returncode != 0
    assert not output.exists()


@pytest.mark.parametrize("file", ["train.ok", "train/recovery/warmup.pt", "train/recovery/final.pt",
                                  "image pack/manifest.json", "dino weights"])
def test_empty_inputs_cannot_launch(launch, tmp_path, file):
    run, group, output = launch
    path = group / file if file.startswith("train") else tmp_path / file
    path.write_bytes(b"")
    assert run().returncode != 0
    assert not output.exists()


@pytest.mark.parametrize("fault", ["missing-lock", "linked-lock", "linked-weight", "linked-output", "existing"])
def test_unsafe_paths(launch, fault):
    run, group, output = launch
    lock = group.parent / "tpu-study.lock"
    if fault.endswith("-lock"):
        lock.unlink()
        if fault == "linked-lock":
            lock.symlink_to(group / "train.ok")
    elif fault == "linked-weight":
        path = group / "train/recovery/final.pt"
        path.unlink()
        path.symlink_to(path.with_name("warmup.pt"))
    elif fault == "linked-output":
        output.symlink_to(output.parent / "absent")
    else:
        output.mkdir()
    assert run().returncode != 0
    assert not (output / "replay.log").exists()
    if fault == "missing-lock":
        assert not lock.exists()


@pytest.mark.parametrize("change", [dict(MOUNT="/"), dict(IDLE_RC="0"), dict(IDLE_RC="2"),
                                    dict(IMAGENET_PACK=""), dict(DINO_WEIGHTS="")])
def test_preflight_fails_closed(launch, change):
    run, _, output = launch
    assert run(**change).returncode != 0
    assert not output.exists()


@pytest.mark.parametrize("change", [dict(CHIPS="1"), dict(RANKS="0 1 2"), dict(RANKS="0 1 2 3 3"),
                                    dict(RANKS="0 10 2 3"), dict(FAULT="fatal"), dict(FAULT="exit"),
                                    dict(FAULT="missing"), dict(FAULT="linked"), dict(FAULT="partial")])
def test_no_success_receipt_on_failure(launch, change):
    run, _, output = launch
    result = run(**change)
    assert result.returncode != 0
    if change.get("FAULT") == "exit":
        assert result.returncode == 7
    assert (output / "replay.log").is_file()
    assert not (output / "pairs.ok").exists()
