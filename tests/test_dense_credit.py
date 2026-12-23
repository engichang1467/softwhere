from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lookwhere.dense_credit import (cadence, fingerprint, optimizer_for, paired_term, per_image,
                                     task_sum)
from lookwhere.dense_credit_cache import _load, join, save_labels, subset
from lookwhere.dense_credit_fit import recovery
from lookwhere.dense_credit_labels import pack
from lookwhere.dense_credit_probes import interventions
from lookwhere.dense_intervention import Preference, add_probe_loss
from lookwhere.dense_readout import dense_logits, valid_pixel_ce


@pytest.mark.parametrize("arm", ["exchange", "replay", "exchange1", "replay1"])
@pytest.mark.parametrize("update", [0, 1, 8])
def test_device_gradient_matches_scalar_oracle(arm, update):
    x = torch.randn(3, 4, 1369, requires_grad=True)
    labels = [Preference(2, 910, 911, .02, -.1), None, Preference(3, 1309, 1346, -.2, -.2)]
    data = {name: np.array(col, dtype=dtype) for name, col, dtype in [
        ("owner", [2, 0, 3], np.int8), ("original", [910, 92, 1309], np.int16),
        ("alternative", [911, 92, 1346], np.int16), ("exchange", [1, 0, -1], np.int8),
        ("replay", [-1, 0, -1], np.int8)]}
    total, n = paired_term(x, data, arm, update)
    enabled = arm.endswith("1") or update % 8 == 0
    assert n == 2 * int(enabled)
    # Include an additional positive count from the other ranks.
    ref = add_probe_loss(torch.zeros(()), x, labels if enabled else [None]*3,
                         arm=arm.removesuffix("1"), global_valid_count=5)
    torch.testing.assert_close(total / 5, ref)
    torch.testing.assert_close(torch.autograd.grad(total / 5, x)[0], torch.autograd.grad(ref, x)[0])


def test_no_credit_still_backpropagates():
    x = torch.randn(3, 4, 1369, requires_grad=True)
    data = {k: np.zeros(3, dtype=np.int8) for k in ("owner", "original", "alternative", "replay")}
    for arm in ("control", "replay"):
        aux, n = paired_term(x, data, arm, 0)
        assert aux.item() == n == 0 and not torch.autograd.grad(aux, x)[0].count_nonzero()
    with pytest.raises(ValueError):
        cadence("unknown")


def test_readout_ce_is_per_image_including_void():
    torch.manual_seed(17)
    linear = torch.nn.Linear(7, 3)
    features = torch.randn(3, 72, 7)
    sites = torch.arange(72)[None].expand(3, -1)
    mask = torch.randint(0, 3, (3, 8, 8))
    mask[0] = 255
    mask[1, 1:] = 255
    actual = per_image(features, sites, linear, mask)
    scores = dense_logits(features, sites, linear, size=8)
    ref = torch.stack([valid_pixel_ce(x, y, ignore_index=255)
                       for x, y in zip(scores.split(1), mask.split(1))])
    torch.testing.assert_close(actual, ref)
    assert actual[0].item() == 0


def test_task_path_transmits_a_gradient_without_forward_change():
    class Extractor(torch.nn.Module):
        def forward(self, images, prefix, sites, *, keep_gate, return_sparse):
            assert return_sparse and torch.equal(keep_gate, torch.ones_like(keep_gate))
            return images * keep_gate

    torch.manual_seed(14)
    probe = torch.nn.Linear(7, 3).requires_grad_(False)
    model = SimpleNamespace(transfer=SimpleNamespace(model=SimpleNamespace(extractor=Extractor())))
    maps = torch.rand(2, 4, 1369, requires_grad=True)
    ids = torch.arange(72)[None].expand(2, -1)
    images = torch.randn(2, 72, 7)
    mask = torch.randint(0, 3, (2, 13, 13))
    ce = task_sum(model, images, None, maps, ids, probe, mask)
    reference = valid_pixel_ce(dense_logits(images, ids, probe, size=13), mask, reduction="sum")
    torch.testing.assert_close(ce, reference)
    ce.backward()
    assert maps.grad.norm().isfinite() and maps.grad.norm() > 0
    assert not maps.grad[:, :, 72:].count_nonzero() and probe.weight.grad is None


def test_private_cache_rejects_swaps_and_seed_changes(tmp_path):
    keys = ["row-a", "row-b"]
    cfg = dict(seed=42, arm="targets")
    scores = np.random.default_rng(17).random((2, 4, 1369), dtype=np.float32)
    probes = interventions(scores, keys, 42, 0)
    block = pack(probes, np.ones((2, 3), np.float32), np.ones(2, int))
    save_labels(tmp_path, 2, keys, cfg, [block])
    path = tmp_path / "decisions-2.npz"
    data = _load(path, 2, keys, cfg)
    again = join([subset(data, slice(i, i+1)) for i in range(2)])
    assert all(np.array_equal(v, again[k]) for k, v in block.items())
    for rank, ids, info in [(3, keys, cfg), (2, keys[::-1], cfg), (2, keys, dict(cfg, seed=43))]:
        with pytest.raises(ValueError):
            _load(path, rank, ids, info)


def test_portable_checkpoint_next_step_equivalence(tmp_path):
    ctx = SimpleNamespace(enabled=False, is_main=True)
    head = torch.nn.Linear(3, 4)
    opt = optimizer_for(head)
    cfg = dict(initial_sha256=fingerprint(head), steps=2)

    def advance(net, optimizer):
        optimizer.zero_grad()
        net(torch.ones(7, 3)).square().sum().backward()
        optimizer.step()

    advance(head, opt)
    clone = torch.nn.Linear(3, 4)
    clone.load_state_dict(head.state_dict())
    loaded = recovery(tmp_path, cfg, ctx, clone, opt, 1)
    advance(head, opt)
    advance(clone, loaded)
    assert fingerprint(clone) == fingerprint(head) != cfg["initial_sha256"]
    recovery(tmp_path, cfg, ctx, clone, loaded, 2)
    assert (tmp_path / "selector.pt").is_file()
