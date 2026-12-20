"""B1 cost diagnostic. Only synthetic data, no model downloads."""

from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from lookwhere import dense_gap_timing as cost
from lookwhere import dense_gap_run as experiment
from lookwhere.dense_audit import digest, write_json
from lookwhere.dense_hybrid import native
from lookwhere.dense_rank_fill import fill


def setup_plan(rotate=False, preflight=False):
    keys = [f"r{i}" for i in range(1100)]
    return cost.plan_for(keys, {k: f"s{i}" for i, k in enumerate(keys)}, 42, rotate, preflight)


@pytest.mark.parametrize("preflight", [False, True])
def test_four_path_motion_and_balance(preflight):
    a, b = setup_plan(preflight=preflight), setup_plan(True, preflight)
    assert a["warm"] == b["warm"]
    assert len(a["blocks"]) == (4 if preflight else 32)
    for i, block in enumerate(a["blocks"]):
        assert b["blocks"][(i+1) % len(a["blocks"])] == dict(block, rank=(i+1) % 4)
        transitions = np.zeros((4, 4))
        positions = np.zeros_like(transitions)
        for order in block["orders"]:
            row = [cost.METHODS.index(m) for m in order]
            positions[np.arange(4), row] += 1
            transitions[row[:-1], row[1:]] += 1
        repeats = len(block["keys"]) // 4
        assert np.all(positions == repeats)
        np.testing.assert_array_equal(transitions, repeats * (1-np.eye(4)))


def test_cached_ids_and_masks_match_the_live_path(monkeypatch):
    scores = np.random.default_rng(8).random((4, 1369), dtype=np.float32)
    chosen = fill(native(scores), scores, "rank8", "a", 42)
    calls = []

    def prefix(x):
        calls.append("prefix")
        return x[:, :1, 0, 0]

    def select(x, name):
        calls.append(name)
        return prefix(x), torch.from_numpy(scores[None])

    def extract(images, features, sites):
        calls.append("extract")
        return torch.stack((sites.float(), features.expand(-1, sites.size(1))), 2)

    device = torch.device("cpu")
    model = SimpleNamespace(_scores=select, extract=extract)
    torch.manual_seed(12)
    req = cost.CostRequest(model, torch.nn.Linear(2, 3), 42, device)
    monkeypatch.setattr(req, "_prefix", prefix)
    req.prime(dict(warm=["a"], blocks=[]), 0, ["a"], chosen[None])
    rgb = Image.new("RGB", (537, 519))
    outputs = [req(rgb, "a", m) for m in cost.METHODS]
    assert calls.count("extract") == calls.count("prefix") == 4
    assert calls.count("t242_d2") == 1
    for picked, mask in outputs[2:]:
        assert np.array_equal(picked, outputs[0][0])
        assert torch.equal(mask, outputs[0][1])
    for j, method in enumerate(cost.METHODS[:2]):
        stamps, ids, labels = cost.fenced(req, rgb, "a", method)
        assert np.array_equal(ids, outputs[j][0])
        assert torch.equal(labels, outputs[j][1])
        assert len(stamps) == len(cost.STAGES) and sum(stamps) > 0
        assert (stamps[3:7] == [0]*4) == bool(j)
    req.prime(dict(warm=["g"], blocks=[]), 0, ["g"], req.grid[None])
    grid_ids, grid_mask = req(rgb, "g", "grid")
    for m in ("cached_sites", "cached_plan"):
        ids, mask = req(rgb, "g", m)
        np.testing.assert_array_equal(ids, grid_ids)
        assert torch.equal(mask, grid_mask)
    with pytest.raises(ValueError):
        cost.fenced(req, rgb, "a", "cached_sites")
    with pytest.raises(ValueError):
        req(rgb, "a", "unknown")


def test_cache_layout_parity():
    sites = np.tile(np.arange(0, 37, 3)[:12], (6, 1)) + np.arange(6)[:, None]*74
    panel = np.tile(sites.reshape(1, 1, -1), (2, 4, 1))
    cost.audit_layouts(panel, ["a", "b"], 42)
    panel[:, 2] = panel[:, 2, ::-1]
    with pytest.raises(ValueError, match="cached paths"):
        cost.audit_layouts(panel, ["a", "b"], 42)


def test_fenced_receipts_detect_invalid_spans(tmp_path):
    plan = setup_plan(preflight=True)
    spans = np.full((4, 2, len(cost.STAGES)), 19)
    spans[:, 1, 3:7] = 0
    p = tmp_path / "stages"
    p.mkdir()
    for i, block in enumerate(plan["blocks"]):
        item = dict(plan=digest(plan), rank=i, block=i)
        write_json(p / f"block-{i}.done", dict(**item, ok=True))
        write_json(p / f"block-{i}.json", dict(**item, keys_sha256=digest(block["keys"][:4]),
                                               components=list(cost.STAGES), ns=spans.tolist()))
    rows, hashes = experiment.read_stages(tmp_path, plan)
    assert rows.shape == (4, 4, 2, len(cost.STAGES))
    assert len(set(hashes)) == 4
    spans[0, 1, 3] = 1
    write_json(p / "block-3.json", dict(**item, keys_sha256=digest(block["keys"][:4]),
                                       components=list(cost.STAGES), ns=spans.tolist()))
    with pytest.raises(ValueError, match="stage"):
        experiment.read_stages(tmp_path, plan)


def test_mismatched_batch_one_receipt_rejected(tmp_path):
    folder = tmp_path / "pr49-k72-u43" / "ranked-43"
    folder.mkdir(parents=True)
    write_json(folder / "complete.json", {})
    with pytest.raises(ValueError, match="batch-one"):
        experiment.baseline(tmp_path, {}, 43)
