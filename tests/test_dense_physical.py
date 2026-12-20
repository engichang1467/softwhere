"""Independent checks for physical width, live routing and the two sampling units."""

import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from lookwhere import dense_physical as p
from lookwhere import dense_ranked, wandb_xprof
from lookwhere.dense_hybrid import native
from lookwhere.dense_hybrid_latency import static_grid
from lookwhere.dense_physical_reference import validate
from lookwhere.dense_physical_run import design
from lookwhere.dense_physical_stats import component_hits, pooled, quality, recall_draws, timing_stats
from lookwhere.dense_policies import _grid
from lookwhere.dense_readout import _neighbor_plan, dense_argmax


def row():
    soft = np.zeros((4, 1369), np.float32)
    single = soft[:1]
    return [p.layout(soft if m.startswith("soft") else single, "a", 42, m)
            for m in p.METHODS[:6]] + [p.grid64(), _grid(72).numpy()]


def test_anchors_preserve_suppression_history_and_skip_does_no_fill(monkeypatch):
    scores = np.zeros((4, 1369), np.float32)
    ranked, full, skip, original, matched, one, square, _ = row()
    expected = np.delete(original, [16, 17, 34, 35, 52, 53, 70, 71])
    assert not np.array_equal(expected, original[:64])
    assert np.array_equal(full, expected) and np.array_equal(skip, expected)
    assert np.array_equal(matched, one[:64])
    assert np.array_equal(matched[:3], [0, 2, 4])
    assert np.array_equal(square[:8], [76, 80, 85, 90, 94, 99, 104, 108])
    assert np.count_nonzero(ranked != original) == 8
    spy = Mock(wraps=p.fill)
    monkeypatch.setattr(p, "fill", spy)
    p.layout(scores, "a", 42, "soft_skip64")
    spy.assert_not_called()
    p.layout(scores, "a", 42, "soft_full64")
    spy.assert_called_once()
    with pytest.raises(ValueError):
        native(scores, k=64)
    with pytest.raises(ValueError):
        p.layout(scores, "a", 42, "matched64")


@pytest.mark.parametrize("k", (64, 72))
@pytest.mark.parametrize("bias", (True, False))
def test_two_optimized_grids_match_live_projection(k, bias):
    head = torch.nn.Linear(4, 3, bias=bias)
    ids = torch.from_numpy(p.grid64())[None] if k == 64 else _grid(72)[None]
    features = torch.randn(1, k, 4, generator=torch.Generator().manual_seed(42))
    plan = _neighbor_plan(ids.int(), torch.ones_like(ids, dtype=torch.bool), 37, torch.float32)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert torch.equal(static_grid(features, head, plan), dense_argmax(features, ids, head))


def test_width_hooks_observe_padding_and_are_removed_even_on_failure():
    class Extractor(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = SimpleNamespace(blocks=torch.nn.Identity())
            self.pad = False

        def forward(self, img, prefix, ids):
            n = 72 if self.pad else ids.size(1)
            self.model.blocks(torch.zeros(1, n + prefix.size(1), 8))
            return torch.ones(1, ids.size(1), 8)

    ext = Extractor()
    choices = dict(zip(p.METHODS, row(), strict=True))

    def predict(rgb, key, method):
        pick = choices[method]
        y = ext(None, torch.zeros(1, 5, 8), torch.tensor(pick[None]))
        return pick, torch.zeros(1, 518, 518, dtype=torch.uint8), y

    model = SimpleNamespace(transfer=SimpleNamespace(model=SimpleNamespace(extractor=ext)))
    req = SimpleNamespace(model=model, grids={}, predict=predict)
    assert p.inspect_widths(req, None, "key")["soft_skip64"]["sequence"] == [1, 69, 8]
    ext.pad = True
    with pytest.raises(ValueError, match="sequence"):
        p.inspect_widths(req, None, "key")
    assert not ext._forward_pre_hooks and not ext.model.blocks._forward_pre_hooks


@pytest.mark.parametrize("field", ("sites", "masks", "counts", "features", "suffix", "order"))
def test_physical_receipts_require_exact_outputs(field):
    panel = dict(sites=p.encode_sites([row()]), features=np.full((1, 8), "a"*64),
                 masks=np.full((1, 8), "b"*64), counts=np.ones((1, 8, 2, 150), np.int64))
    prev = {}
    for k in ("sites", "masks", "counts"):
        x = panel[k]
        prev[k] = np.empty((1, len(dense_ranked.METHODS), *x.shape[2:]), dtype=x.dtype)
        for live, saved in p.ARCHIVE.items():
            prev[k][:, dense_ranked.METHODS.index(saved)] = x[:, p.METHODS.index(live)]
    validate(panel, ["x"], 43, prev)
    if field in ("masks", "features"):
        panel[field][0, 1] = "0"*64
    elif field == "suffix":
        panel["sites"][0, 1, 64] = 0
    elif field == "order":
        panel["sites"][0, 1, :2] = panel["sites"][0, 1, 1::-1]
    else:
        panel[field][0, 2, 0] = -1 if field == "sites" else 0
    with pytest.raises(ValueError):
        validate(panel, ["x"], 43, prev)


def test_sampling_units_and_full_statistics():
    s = p.encode_sites([row()])
    labels = np.full((1, 1369), -1, dtype=np.int16)
    labels[0, s[0, 1, :3]] = [0, 0, 1]
    sizes, hits = component_hits(labels, s)
    assert sizes.tolist() == [2] and hits[0, 1].tolist() == [2, 1]
    assert np.array_equal(pooled(np.array([2, 3, 5]), np.array([0, 1, 0])), [7, 3])
    a = recall_draws(np.array([[0], [3], [4]]), np.array([1, 3, 4]), np.array([0, 1, 0]), 50)
    assert set(a.flatten()) == {80., 87.5, 100.}
    # Exactly 810 crowded and 546 additional images above the eligibility threshold.
    sizes = [11]*389 + [10]*421 + [4]*488 + [3]*58 + [0]*663
    assert sum(sizes[:810]) == 8489 and sum(sizes) == 10615
    labs = np.full((2019, 1369), -1, dtype=np.int16)
    for i, n in enumerate(sizes):
        labs[i, :n] = np.arange(n)
    scene = np.arange(2019) % 2010
    panel = dict(sites=np.repeat(s, 2019, axis=0), counts=np.ones((2019, 8, 2, 150), np.int64))
    summary, draws = quality(labs, scene, panel, draws=16)
    assert summary["tables"]["miou"]["percent"] == [100.] * 8
    assert draws["crowded"].shape == (16, 8)
    assert np.array_equal(draws["crowded"][:, 1], draws["crowded"][:, 2])


def test_panel_timing_and_profile_balance():
    ids = [str(i) for i in range(2019)]
    cfg = dict(ids=ids, scenes={x: str(i % 2010) for i, x in enumerate(ids)},
               config=dict(checkpoints={}), provenance=dict(shared=dict(receipt=dict(readout_sha256="p"))))
    a, ca = design(cfg, 42, "A", "revision", ref_sha="hash")
    b, cb = design(cfg, 42, "B", "revision", ref_sha="hash")
    assert ca["profile_by_rank"] + cb["profile_by_rank"] == list(p.METHODS)
    assert b["blocks"][0] == dict(a["blocks"][-1], rank=0)
    for block in a["blocks"]:
        for col in zip(*block["orders"], strict=True):
            assert all(col.count(m) == 4 for m in p.METHODS)
    with pytest.raises(ValueError):
        design(cfg, 42, "B", "revision", preflight=True)
    ns = np.full((32, 32, 8), 100, dtype=np.int64)
    ns[:25, :, 1] = 95
    ns[:24, :, 2] = 95
    stats = timing_stats(ns)
    assert stats["soft_full64_vs_grid64"]["screen"]
    assert not stats["soft_skip64_vs_grid64"]["screen"]
    assert stats["soft_skip64_vs_grid64"]["wins"] == 24


def test_private_trial_id_and_sanitized_commands(monkeypatch, tmp_path):
    sample = tmp_path / "credentials"
    sample.write_text("wandb_run_id=other\nWANDB_NAME=prior\nWANDB_RESUME=allow\n")
    monkeypatch.setenv("SOFTWHERE_LAUNCHER", "tpu/run_physical_replay.sh")
    monkeypatch.setenv("SOFTWHERE_MAKE_TARGET", "")
    monkeypatch.setattr(os, "environ", {"SOFTWHERE_LAUNCHER": "tpu/run_physical_replay.sh"})
    monkeypatch.setattr(Path, "is_file", lambda self: self == sample or self.name == "dense_physical_run.py")
    wandb_xprof.load_dotenv_files([sample])
    assert not any(k.lower().startswith("wandb_") for k in os.environ)
    for flags, role in ((["--reference"], "reference"), (["--rotate"], "B"), (["--preflight"], "A --preflight")):
        monkeypatch.setattr(sys, "argv", ["dense_physical_run.py", "--seed", "43", *flags, "--source", "private"])
        result = wandb_xprof._launch_metadata()
        assert result["launch_command"] == "./tpu/run_physical_replay.sh 43 " + role
        assert "private" not in result["script_command"]
