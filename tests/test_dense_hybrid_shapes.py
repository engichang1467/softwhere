"""Disagreement and batch-shape attribution never change the registered outcome."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lookwhere import dense_hybrid_shapes as shape


def test_void_pixels_and_exact_masks_are_distinct():
    a = np.zeros((2, 2, 2), dtype=np.uint8)
    b = a.copy()
    b[:, 0, 0] = 1
    target = a.copy()
    target[0, 0, 0] = 255
    diff = shape.disagreements(a, b, target)
    assert diff.tolist() == [[3, 1, 0], [4, 1, 1]]
    metric = shape.stats(shape.image_counts(b, target, 150), diff, shape.image_counts(a, target, 150),
                         {"b1_masks": np.array([True, False])}, np.array([]))
    assert metric["b1_masks"] == 1
    assert metric["mask_changes"] == 2
    assert metric["valid_delta_pct"] == pytest.approx(100/7)
    assert metric["median_changed_pct"] == pytest.approx(12.5)
    with pytest.raises(ValueError):
        shape.disagreements(a, b[:1], target)
    b[0, 0, 0] = 150
    with pytest.raises(ValueError):
        shape.disagreements(a, b, target)


@pytest.mark.parametrize("real_count", [0, 3, 8])
def test_replay_localizes_shape_changes_without_padding(monkeypatch, real_count):
    # A shape-sensitive readout. Identical inputs and features.
    batch = (torch.zeros(8, 1), torch.zeros(8, 2, 2, dtype=torch.long),
             [str(i) for i in range(8)], None, torch.arange(8) < real_count, None)
    monkeypatch.setattr(shape, "_inputs", lambda b, *_: b)
    monkeypatch.setattr(shape, "_maps", lambda model, x, seed: (x, None))
    monkeypatch.setattr(shape, "panel", lambda maps, keys, seed: np.zeros((len(keys), 12, 72), dtype=int))
    monkeypatch.setattr(shape, "_features", lambda model, x, p, s: x)
    monkeypatch.setattr(shape, "host", lambda z, *_: np.full((len(z), 2, 2), len(z), dtype=np.uint8))
    result = shape.compare_batch(None, None, batch, SimpleNamespace(device="cpu"), 42)
    if real_count == 0:
        assert result is None
        return
    assert result["changes"].shape == (real_count, 12, 3)
    assert (result["changes"] == 4).all()
    assert result["counts"].shape == (real_count, 12, 2, 150)
    assert result["focal"].shape == (1, 4, 8)
    assert (result["focal"][0, :, :2] == 4).all()
    assert (result["focal"][0, :, 2:] == 0).all()
    assert (result["stamp8"] != result["stamp1"]).all()


def test_diagnostic_requires_both_original_receipts(monkeypatch):
    with pytest.raises(ValueError, match="both"):
        shape.settings({}, None, None)
    monkeypatch.setattr(shape, "confirmed", lambda p: ({"commit": "changed"}, {}))
    with pytest.raises(ValueError, match="source"):
        shape.settings({"commit": shape.REFERENCE}, "score", "time")


def test_endpoint_audit_fails_on_one_bad_archived_stamp(tmp_path, monkeypatch):
    keys = [str(n) for n in range(32)]
    sites = np.zeros((32, 12, 72), dtype=np.int64)
    stamps = np.full((32, 12), "ok")
    counts = np.zeros((32, 12, 2, 150), dtype=np.int64)
    counts[:, :, :, 0] = 4
    changes = np.zeros((32, 12, 3), dtype=np.int64)
    changes[:, :, 0] = 4
    focal = np.zeros((1, 4, 8))
    focal[:, :, 0] = 4
    for rank in range(4):
        sl = slice(8*rank, 8*(rank+1))
        np.savez(tmp_path / f"shape-{rank}.npz", ids=keys[sl], stamp1=stamps[sl], stamp8=stamps[sl],
                 sites1=sites[sl], sites8=sites[sl], counts=counts[sl], counts8=counts[sl],
                 changes=changes[sl], focal=focal)
    timed = dict(sites=sites, stamps=stamps, counts=counts)
    monkeypatch.setattr(shape, "timed_indices", lambda *_: (list(range(32)), timed))
    reference = dict(sites=sites, counts=counts)
    original = stamps.copy()

    def check():
        return shape.summarize(tmp_path, keys, None, None, reference, original)["metrics"]

    assert check()["audit/endpoints_exact"] == 1
    original[0, 0] = "no"
    assert check()["audit/endpoints_exact"] == 0
    assert check()[shape.METHODS[0]+"/b8_masks"] == 1
    original[0, 0] = "ok"
    timed["stamps"][1, 1] = "no"
    assert check()["audit/endpoints_exact"] == 0
    assert check()[shape.METHODS[1]+"/b1_masks"] == 1
