"""Synthetic K72 checks. No dataset, checkpoints or accelerator required."""

from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from lookwhere import dense_tile_policy as tile
from lookwhere.dense_budget import BudgetRequest, grid, require_layout


def test_registered_geometry_and_minimum_spacing():
    cells = tile.candidates()
    assert cells.shape == (72, 9) and cells.dtype == np.int64
    assert np.unique(cells).size == 648
    assert (np.diff(cells, axis=1) > 0).all()
    np.testing.assert_array_equal(cells[:, 4], grid(72))
    rows, cols = np.divmod(cells, 37)
    np.testing.assert_array_equal(rows[::9, 4], [2, 6, 11, 16, 20, 25, 30, 34])
    np.testing.assert_array_equal(cols[:9, 4], np.arange(2, 35, 4))
    # Opposed choices across every pair of cells must still obey D2.
    for coord in (rows, cols):
        assert (np.abs(coord - coord[:, 4:5]) <= 1).all()
    gaps = [np.abs(coord[:, None, 4] - coord[None, :, 4]) for coord in (rows, cols)]
    assert (np.maximum(*gaps)[~np.eye(72, dtype=bool)] >= 4).all()


@pytest.mark.parametrize("heads", [1, 4])
def test_raw_negative_scores_ties_one_ulp_and_stationary_shift(heads):
    cells = torch.from_numpy(tile.candidates())
    maps = torch.full((1, heads, 1369), -7.)
    maps[:, :, 0] = 1e6  # Outside all cells.
    maps[0, 0, cells[:, 8]] = -1.
    maps[0, -1, cells[:, 1]] = -1.  # Smaller ID wins, even on the last map.
    maps[0, 0, cells[0, 8]] = torch.nextafter(torch.tensor(-1.), torch.tensor(0.))
    expected = cells[:, 1].clone()
    expected[0] = cells[0, 8]
    assert torch.equal(tile._choose(maps, cells, False), expected[None])
    maps.fill_(-7.)
    for shift in (False, True):
        assert torch.equal(tile._choose(maps, cells, shift), cells[None, :, 0])


@pytest.mark.parametrize("heads", [1, 4])
def test_shift_permutes_offsets_only(heads):
    cells = torch.from_numpy(tile.candidates())
    maps = torch.zeros(1, heads, 1369)
    i = torch.arange(72)
    offsets = (i + i // 36) % 9
    maps[0, i % heads, cells[i, offsets]] = 1.
    direct, shifted = [tile._choose(maps, cells, s)[0] for s in (False, True)]
    assert torch.equal(direct, cells[i, offsets])
    assert torch.equal(shifted, cells[i, offsets[(i + 36) % 72]])
    assert (shifted != direct).all()
    assert torch.equal((direct - cells[:, 4]).sort().values, (shifted - cells[:, 4]).sort().values)
    require_layout(shifted.numpy(), 72)


class _Model:
    def __init__(self):
        backbone = SimpleNamespace(num_prefix_tokens=5, forward_features=self.prefix)
        selector = SimpleNamespace(img_size=154, model=backbone)
        self.transfer = SimpleNamespace(model=SimpleNamespace(selector=selector))
        gen = torch.Generator().manual_seed(123)
        self.soft = torch.randn(1, 4, 1369, generator=gen)
        self.teacher = torch.randn(1, 1, 1369, generator=gen)
        self.calls = []

    def prefix(self, images):
        if images.size(-1) != 154:
            images = torch.nn.functional.interpolate(images, size=154, mode="bilinear", align_corners=False)
        return images[:, :1, :1, 0].expand(1, 5, 768)

    def _scores(self, images, head):
        assert not torch.is_grad_enabled() and not torch.is_autocast_enabled("cpu")
        assert torch.get_float32_matmul_precision() == "highest"
        self.calls.append(head)
        return self.prefix(images), self.teacher if head == "lookwhere_nms" else self.soft

    def extract(self, images, prefix, sites):
        assert not torch.is_grad_enabled()
        assert images.shape == (1, 3, 518, 518) and torch.equal(prefix, self.prefix(images))
        assert sites.shape == (1, 72) and sites.dtype == torch.long
        return torch.nn.functional.one_hot(sites % 150, 768).to(torch.bfloat16)


def _request(seed=42):
    head = torch.nn.Linear(768, 150, bias=False)
    with torch.no_grad():
        head.weight.copy_(torch.eye(150, 768))
    return tile.TileRequest(_Model(), head, seed, torch.device("cpu"))


def test_every_arm_fresh_oracle_and_original_control_paths(monkeypatch):
    assert tile.ARMS == ("grid", "native", "matched", "soft", "soft_shift", "teacher", "teacher_shift")
    request = _request(43)
    rgb = Image.new("RGB", (18, 13), (10, 20, 30))
    predictions, audits = [], []
    predict, audit = BudgetRequest.predict, tile.audit_prediction

    def observed_predict(self, rgb, key, method):
        predictions.append(method)
        return predict(self, rgb, key, method)

    def observed_audit(self, rgb, method, *args):
        audits.append(method)
        return audit(self, rgb, method, *args)

    monkeypatch.setattr(BudgetRequest, "predict", observed_predict)
    monkeypatch.setattr(tile, "audit_prediction", observed_audit)
    monkeypatch.setattr(tile, "candidates", lambda: pytest.fail("Rebuilt tile geometry"))
    for arm in reversed(tile.ARMS):
        request.model.calls.clear()
        result = request.predict(rgb, "recipient", arm)
        picked, mask, features = result
        assert picked.dtype == np.int64 and picked.shape == (72,)
        assert mask.shape == (1, 518, 518) and mask.dtype == torch.uint8 and mask.max() < 150
        assert features.shape == (1, 72, 768) and not features.requires_grad
        assert torch.equal(features.argmax(-1)[0], torch.from_numpy(picked % 150))
        request.verify(rgb, "recipient", arm, *result)
        head = "lookwhere_nms" if arm in ("teacher", "teacher_shift", "matched") else "t243_d2"
        assert request.model.calls == ([] if arm == "grid" else [head, head])
    assert predictions == audits == ["matched72", "soft72", "grid72"]


def test_host_transfer_order_and_independent_failures(monkeypatch):
    request = _request()
    rgb = Image.new("RGB", (12, 12))
    cpu, copies = torch.Tensor.cpu, []

    def record_cpu(self, *args, **kwargs):
        copies.append(tuple(self.shape))
        return cpu(self, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "cpu", record_cpu)
        with torch.autocast("cpu"):
            ids, mask, x = request.predict(rgb, "key", "soft")
    assert copies == [(1, 518, 518), (72,)]
    assert request.model.calls == ["t242_d2"]
    with pytest.raises(ValueError, match="ranking"):
        request.verify(rgb, "key", "soft_shift", ids, mask, x)
    corrupt = mask.clone()
    corrupt[0, -1, -1] = (int(mask[0, -1, -1]) + 1) % 150
    with pytest.raises(ValueError, match="full-logit"):
        request.verify(rgb, "key", "soft", ids, corrupt, x)
    request.model.soft.zero_()
    with pytest.raises(ValueError, match="ranking"):
        request.verify(rgb, "key", "soft", ids, mask, x)
    with pytest.raises(ValueError, match="D2"):
        request.verify(rgb, "key", "soft", np.repeat(ids[0], 72), mask, x)
    request.endpoint.replays = 1
    with pytest.raises(ValueError, match="replay"):
        request.verify(rgb, "key", "grid", ids, mask, x)


def test_bad_method_precision_nonfinite_and_replay(monkeypatch):
    request = _request()
    rgb = Image.new("RGB", (9, 9))
    with pytest.raises(ValueError, match="Unknown"):
        request.predict(rgb, "key", "teacher72")
    request.model.teacher = request.model.teacher.half()
    with pytest.raises(ValueError, match="FP32"):
        request.predict(rgb, "key", "teacher")
    monkeypatch.setattr(request.endpoint, "kernel", lambda x: torch.zeros(1, 518, 518, dtype=torch.uint8))
    request.model.soft[0, 1, 0] = torch.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        request.predict(rgb, "key", "soft")
    request.endpoint.replays = 1
    with pytest.raises(ValueError, match="replay"):
        request.predict(rgb, "key", "grid")
