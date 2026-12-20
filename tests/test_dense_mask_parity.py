import os
import sys

import numpy as np
import pytest
import torch

from lookwhere import wandb_xprof
from lookwhere.dense_mask_parity import actual, expected
from lookwhere.dense_physical import BUDGETS
from lookwhere.dense_stats import image_counts


def test_even_void_pixels_and_feature_changes_invalidate_parity():
    from hashlib import sha256
    ids = np.arange(72)
    predictions = [(ids[:k], torch.zeros(1, 518, 518, dtype=torch.uint8), "a"*64)
                   for k in BUDGETS.values()]
    target = torch.zeros(1, 518, 518, dtype=torch.uint8)
    target[0, 0, 0] = 255
    mask = predictions[0][1]
    ref = dict(sites=np.tile(ids, (1, 8, 1)), masks=np.full((1, 8), sha256(mask.numpy()).hexdigest()),
               features=np.full((1, 8), "a"*64), counts=np.tile(image_counts(mask, target, 150), (1, 8, 1, 1)))
    assert actual(predictions, target, features=True) == expected(ref, 0, features=True)
    ref["features"][0, 1] = "b"*64
    assert actual(predictions, target, features=True) != expected(ref, 0, features=True)
    assert actual(predictions, target, features=False) == expected(ref, 0, features=False)
    mask[0, 0, 0] = 1
    assert actual(predictions, target, features=False) != expected(ref, 0, features=False)


@pytest.mark.parametrize("worker,flags,label", [
    *[("screen", ["--" + flag], label) for flag, label in [
        ("compile", "screen"), ("projection", "projection"),
        ("order", "order"), ("signature", "signature"),
    ]],
    ("pack", ["--seed", "42", "--compile"], "42 pack"),
    *[("run", ["--seed", "43", "--role", role], f"43 {role}")
      for role in ["smoke", "parity", "diagnose", "raw", "stages", "A", "B",
                   *(f"P{i}" for i in range(8)), "LP", "LA", "LB", "L0", "L1", "L2", "L3"]],
])
def test_mask_launch_labels(monkeypatch, tmp_path, worker, flags, label):
    launcher = "tpu/run_mask_projection.sh"
    module = f"dense_mask_{worker}"
    path = tmp_path / "lookwhere" / f"{module}.py"
    path.parent.mkdir()
    path.touch()
    monkeypatch.setattr(wandb_xprof, "_REPO_ROOT", tmp_path)
    monkeypatch.setattr(os, "environ", {
        "SOFTWHERE_LAUNCHER": launcher,
        "SOFTWHERE_DISTRIBUTED_LAUNCH": "1",
    })
    monkeypatch.setattr(sys, "argv", [
        str(path), *flags, "--passes", "private-first", "private-second", "--output", "/synthetic/result",
        "--api-key=dummy", "--", "--seed", "999",
    ])
    assert wandb_xprof._launch_metadata() == {
        "script_command": f"python -m lookwhere.{module} " + " ".join(flags),
        "launch_command": f"./{launcher} {label}",
    }


def test_mask_dotenv_identity(monkeypatch, tmp_path):
    launcher = "tpu/run_mask_projection.sh"
    monkeypatch.setattr(os, "environ", {"SOFTWHERE_LAUNCHER": launcher})
    monkeypatch.setattr(wandb_xprof, "_REPO_ROOT", tmp_path)
    monkeypatch.setattr(wandb_xprof, "Path", lambda _: tmp_path / "absent")
    sample = tmp_path / ".env"
    sample.write_text(
        "wandb_run_id=old\nWANDB_RESUME=allow\nWANDB_NAME=old\n"
        "wandb_tags=old\nWANDB_NOTES=old\nSOFTWHERE_MAKE_TARGET=exp1\n"
        "wandb_api_key=synthetic\n", encoding="utf-8")
    assert wandb_xprof.load_dotenv_files() == [sample]
    assert os.environ == {
        "SOFTWHERE_LAUNCHER": launcher,
        "wandb_api_key": "synthetic",
        "WANDB_API_KEY": "synthetic",
    }
