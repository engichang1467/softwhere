"""Small, fully synthetic reader recovery failures. No model downloads."""

import argparse
import json

import pytest
import torch
from torch import nn

from textaware.precision import _leaves
from tools import audit_b_readers as audit


def _tiny_pair():
    model = nn.Module()
    model.resampler = nn.Linear(2, 1)
    model.xattn_blocks = nn.Linear(1, 1)
    model.media_marker_delta = nn.Parameter(torch.ones(1))
    model.eval()
    params = _leaves(model)
    moments = {
        i: {"exp_avg": torch.zeros_like(p), "exp_avg_sq": torch.ones_like(p),
            "step": torch.tensor(128.0)}
        for i, p in enumerate(params.values())
    }
    saved = {
        "resampler": {k: v.clone() for k, v in model.resampler.state_dict().items()},
        "xattn_blocks": {k: v.clone() for k, v in model.xattn_blocks.state_dict().items()},
        "media_marker_delta": model.media_marker_delta.detach().clone(),
        "step": 512, "grad_acc_steps": 4,
        "trainable_precision": dict(version=1, master="fp32", origin="fresh", names=list(params)),
        "lr_scheduler": {"last_epoch": 128, "_last_lr": [1e-4]},
        "optimizer": {"state": moments, "param_groups": [{"params": list(moments), "lr": 1e-4}]},
    }
    return model, saved


def test_tiny_install_rechecks_marker_and_moments():
    model, state = _tiny_pair()
    assert audit._parameters(model, state, torch.device("cpu")) == (5, 6)
    assert all(p.grad is None for p in model.parameters())


@pytest.mark.parametrize("mutate", [
    lambda m, s: m.train(),
    lambda m, s: s.update(step=256),
    lambda m, s: s.update(grad_acc_steps=1),
    lambda m, s: s["trainable_precision"].update(master="bf16"),
    lambda m, s: s["trainable_precision"]["names"].reverse(),
    lambda m, s: s["media_marker_delta"].add_(0.25),
    lambda m, s: s["lr_scheduler"].update(last_epoch=127),
    lambda m, s: s["optimizer"]["param_groups"][0]["params"].reverse(),
    lambda m, s: s["optimizer"]["state"].pop(0),
    lambda m, s: s["optimizer"]["state"][0]["step"].fill_(127),
    lambda m, s: s["optimizer"]["state"][0]["exp_avg_sq"].fill_(-1),
    lambda m, s: s["optimizer"]["state"][0]["exp_avg"].fill_(float("nan")),
    lambda m, s: s["optimizer"]["state"][0].update(exp_avg=torch.zeros(1, dtype=torch.bfloat16)),
])
def test_corrupt_state_rejected(mutate):
    model, state = _tiny_pair()
    mutate(model, state)
    with pytest.raises(ValueError):
        audit._parameters(model, state, torch.device("cpu"))


def test_journal_read_only(tmp_path):
    path = tmp_path / "journal"
    good = "".join(json.dumps({"train/step": i}) + "\n" for i in range(1, 129))
    path.write_text(good)
    assert audit._history(path) == audit._sha(path)
    for bad in [good[:-1], good + "{}\n", good.replace("128", "127"),
                good.replace("128", '128, "train/step": 128'), good.replace("128", '128, "loss": NaN')]:
        path.write_text(bad)
        with pytest.raises(ValueError):
            audit._history(path)
        assert path.read_text() == bad


def test_wrong_snapshot_fails_before_deserialization(tmp_path, monkeypatch):
    target = tmp_path / "seed-42/seed-42-B/checkpoint_512.pt"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"untrusted")
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("unexpected load"))
    with pytest.raises(ValueError, match="hash mismatch"):
        audit.audit(argparse.Namespace(pilot=tmp_path), 42, torch.device("cpu"))
