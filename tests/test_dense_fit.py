"""The dense fitting distribution changes, sparse evaluation remains unchanged."""

import pytest
import torch
from torch.nn import functional as F

from lookwhere.dense_engine import create_probe, train_step
from lookwhere.dense_readout import dense_probe_loss
from lookwhere.dense_replay import main


class Raster:
    def recipient_prefix(self, images):
        return images.mean((-2, -1))[:, None, :]

    def extract(self, images, prefix, sites):
        assert not torch.is_grad_enabled()
        assert torch.equal(sites, torch.arange(37**2).expand(len(images), -1))
        return prefix + sites[:, :, None].float() / 1369

    def select(self, *args, **kwargs):
        raise AssertionError("Sparse assignment used during fitting")


@pytest.mark.parametrize("retain", [False, True])
def test_raster_gradient_and_masked_update(retain):
    images = torch.arange(24).reshape(2, 3, 2, 2).float() / 24
    labels = torch.tensor([[[0, 1, 255], [0, 1, 1]], [[255]*3]*2])
    batch = images, labels, ["a", "a"], images.flip(0), torch.tensor([True, False])
    probe, opt = create_probe(42, "cpu", channels=3, classes=2)
    ref, refopt = create_probe(42, "cpu", channels=3, classes=2)
    result = train_step(Raster(), probe, opt, batch, {"a": "dense"}, "cpu",
                        dense_fit=True, retain_pixels=retain)
    x = images.mean((-2, -1))[:, None, None, :] + torch.arange(1369).reshape(37, 37, 1) / 1369
    logits = F.interpolate(ref(x).permute(0, 3, 1, 2), (2, 3), mode="bilinear", align_corners=False)
    loss = F.cross_entropy(logits, labels, ignore_index=255)
    loss.backward()
    refopt.step()
    assert result["ce"] == pytest.approx(loss.item(), rel=1e-6)
    assert result["rows"] == 1 and result["valid_pixels"] == 5
    for p, q in zip(probe.parameters(), ref.parameters(), strict=True):
        torch.testing.assert_close(p.grad, q.grad)
        torch.testing.assert_close(p, q)
    labels.fill_(255)
    empty = train_step(Raster(), probe, opt, batch, {"a": "dense"}, "cpu", dense_fit=True)
    assert empty["valid_pixels"] == empty["grad_norm"] == 0
    assert opt.state[probe.weight]["step"] == 1
    with pytest.raises(ValueError, match="assignments"):
        train_step(Raster(), probe, opt, batch, {"a": "grid"}, "cpu", dense_fit=True)


def test_raster_is_complete_and_unpadded():
    x = torch.randn(2, 9, 3)
    probe = torch.nn.Linear(3, 2)
    y = torch.randint(0, 2, (2, 5, 6))
    direct = dense_probe_loss(x, None, probe, y, grid=3)
    full = dense_probe_loss(x, torch.arange(9).expand(2, -1), probe, y, grid=3)
    torch.testing.assert_close(direct, full)
    for bad in (x[:, :-1], x[:, :1], x.long()):
        with pytest.raises(ValueError, match="raster"):
            dense_probe_loss(bad, None, probe, y, grid=3)
    with pytest.raises(ValueError, match="raster"):
        dense_probe_loss(x, None, probe, y, grid=3, valid=torch.ones(2, 9, dtype=torch.bool))


@pytest.mark.parametrize("argv", ["study-a --common", "pilot", "pilot --common --budgets 16",
                                  "pilot --common --policy-batch 2", "pilot --common --score-from dir"])
def test_reject_drift_before_distributed_start(argv, capsys):
    with pytest.raises(SystemExit):
        main(argv.split() + ["--output", "unused", "--fit-policy", "dense"])
    assert "Dense fitting requires" in capsys.readouterr().err


def test_dense_projection_gradient_under_bf16_autocast():
    x = torch.randn(2, 16, 3, requires_grad=True)
    probe = torch.nn.Linear(3, 2)
    y = torch.randint(0, 2, (2, 5, 6))
    y[1, 1] = 255
    params = (x, probe.weight, probe.bias)
    gold = F.interpolate(probe(x).transpose(1, 2).reshape(2, 2, 4, 4), (5, 6),
                         mode="bilinear", align_corners=False)
    ref = F.cross_entropy(gold, y, ignore_index=255)
    expected = torch.autograd.grad(ref, params)
    for retain in (True, False):
        with torch.autocast("cpu", dtype=torch.bfloat16):
            loss = dense_probe_loss(x, None, probe, y, grid=4, ignore_index=255, retain_pixels=retain)
        torch.testing.assert_close(loss, ref)
        for p, q in zip(torch.autograd.grad(loss, params), expected, strict=True):
            torch.testing.assert_close(p, q)


def test_recovery_cannot_cross_fit_policy_or_projection(tmp_path):
    from lookwhere.dense_audit import digest
    from lookwhere.dense_engine import save_progress, restore_progress

    source = dict(seed=42, train_k=72)
    arm = dict(source, fit_policy="dense", train_k=1369, projection="direct_raster")
    model, opt = create_probe(42, "cpu", channels=3, classes=2)
    path = tmp_path / "readout.pt"
    save_progress(path, digest(arm), model, opt, 0)
    assert restore_progress(path, digest(arm), model, opt, 568) == 0
    for config in (source, dict(arm, projection="interpolated")):
        with pytest.raises(ValueError, match="Incompatible"):
            restore_progress(path, digest(config), model, opt, 568)
