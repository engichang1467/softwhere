"""CPU fixtures for sparse-to-pixel readout and balanced probe fitting."""

from collections import Counter

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from lookwhere.dense_readout import (
    balanced_policy_assignment, dense_argmax, dense_logits, dense_probe_loss, valid_pixel_ce,
)
from lookwhere.utils import upsample_grid_nn


def _head(bias=True):
    head = nn.Linear(3, 2, bias=bias)
    with torch.no_grad():
        head.weight.copy_(torch.tensor([[0.8, -1.2, 0.5], [-0.7, 0.9, 1.2]]))
        if bias:
            head.bias.copy_(torch.tensor([0.3, -0.2]))
    return head


def _padded():
    # One, four, five and six real patches, with arbitrary holes and invalid IDs.
    indices = torch.tensor([[99, 4, -1, -1, 4, 10], [4, 1, -1, 0, 7, 7],
                            [3, 8, 2, 0, 4, -1], [6, 7, 0, 8, 5, 3]], dtype=torch.int32)
    valid = torch.tensor([[0, 1, 0, 0, 0, 0], [1, 1, 0, 1, 1, 0],
                          [1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1]], dtype=torch.bool)
    x = torch.randn(4, 6, 3, generator=torch.Generator().manual_seed(123))
    return x.masked_fill(~valid[..., None], torch.nan).requires_grad_(), indices, valid


@pytest.mark.parametrize("bias", [False, True])
def test_reference_and_early_projection_match_repo_including_gradients(bias):
    x, ids, valid = _padded()
    head = _head(bias)
    # Remove invalid entries independently, then use the existing full feature interpolator.
    rows = []
    for features, sites, mask in zip(x, ids, valid):
        rows.append(upsample_grid_nn(sites[mask][None], features[mask][None], 3,
                                     K=min(5, int(mask.sum())), canonical_ties=True))
    expected = F.interpolate(head(torch.cat(rows)).permute(0, 3, 1, 2), (7, 11),
                             mode="bilinear", align_corners=False)
    direction = torch.randn(expected.shape, generator=torch.Generator().manual_seed(62))
    params = (x, *head.parameters())
    expected_grads = torch.autograd.grad(expected, params, direction)
    for first in (False, True):
        with torch.autocast("cpu", dtype=torch.bfloat16):
            got = dense_logits(x, ids, head, grid=3, size=(7, 11), valid=valid, project_first=first)
        assert got.dtype == torch.float32
        torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-6)
        grads = torch.autograd.grad(got, params, direction)
        for grad, ref in zip(grads, expected_grads):
            torch.testing.assert_close(grad, ref, rtol=1e-5, atol=5e-6)
        assert not grads[0][~valid].count_nonzero()
        flipped = dense_logits(x.flip(1), ids.flip(1), head, valid=valid.flip(1),
                               grid=3, size=(7, 11), project_first=first)
        assert torch.equal(flipped, got)


def test_fifth_neighbor_tie_uses_lowest_flat_id():
    # Center 12 has four immediate neighbors and four equally distant diagonals.
    ids = torch.tensor([[18, 17, 16, 13, 11, 8, 7, 6]])
    x = (ids == 6).float().unsqueeze(-1)
    head = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        head.weight.fill_(1)
    result = dense_logits(x, ids, head, grid=5, size=5)
    assert result[0, 0, 2, 2].item() == pytest.approx(1 / (4 * 2**0.5 + 1))
    assert torch.equal(result, dense_logits(x.flip(1), ids.flip(1), head, grid=5, size=5))


@pytest.mark.parametrize("k", [1, 4, 5, 72, 219])
def test_default_geometry_matches_existing_convention(k):
    rng = torch.Generator().manual_seed(43)
    ids = torch.randperm(1369, generator=rng)[:k][None]
    x = torch.randn(1, k, 3, generator=rng).bfloat16()
    head = _head()
    with torch.no_grad():
        reference = upsample_grid_nn(ids, x.float(), 37, K=min(5, k), canonical_ties=True)
        expected = F.interpolate(head(reference).permute(0, 3, 1, 2), 518,
                                 mode="bilinear", align_corners=False)
        got = dense_logits(x, ids, head)
        assert got.shape == (1, 2, 518, 518)
        torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-6)


def test_invalid_sites_and_leaked_prefix_rejected():
    x = torch.ones(1, 2, 3)
    ids = torch.tensor([[0, 1]])
    head = _head()
    for bad in (ids.float(), ids - 1, ids + 3, ids * 0):
        with pytest.raises(ValueError):
            dense_logits(x, bad, head, grid=2)
    with pytest.raises(ValueError, match="prefix"):
        dense_logits(torch.ones(1, 7, 3), ids, head)
    with pytest.raises(ValueError, match="Nonfinite"):
        dense_logits(x * torch.inf, ids, head)
    for mask in (torch.zeros_like(ids, dtype=torch.bool), ids, ids[:, :1].bool()):
        with pytest.raises(ValueError):
            dense_logits(x, ids, head, valid=mask)
    for options in (dict(size=0), dict(size=(2, 0)), dict(grid=-1)):
        with pytest.raises(ValueError):
            dense_logits(x, ids, head, **options)


@pytest.mark.parametrize("void", [-1, 255])
def test_valid_pixel_ce_matches_pooled_mean_and_handles_empty(void):
    logits = torch.randn(2, 3, 2, 2, generator=torch.Generator().manual_seed(7), requires_grad=True)
    y = torch.tensor([[[void, 2], [0, 1]], [[void, void], [1, void]]])
    expected = F.cross_entropy(logits, y, ignore_index=void)
    target = y.to(torch.uint8 if void == 255 else torch.int32)
    loss = valid_pixel_ce(logits, target, ignore_index=void)
    torch.testing.assert_close(loss, expected)
    grad, = torch.autograd.grad(loss, logits)
    assert not grad.movedim(1, -1)[y == void].count_nonzero()
    empty = valid_pixel_ce(logits, torch.full_like(target, void), ignore_index=void)
    assert empty.item() == 0
    empty.backward()
    assert not logits.grad.count_nonzero()


@pytest.mark.parametrize("bad", [torch.nan, torch.inf, -torch.inf])
def test_dense_argmax_rejects_nonfinite_class_logits(bad):
    head = _head()
    with torch.no_grad():
        head.bias[1] = bad
    with pytest.raises(FloatingPointError, match="Nonfinite class logits"):
        dense_argmax(torch.ones(1, 1, 3), torch.zeros(1, 1, dtype=torch.long), head, grid=1, size=3)


def test_dense_argmax_rejects_overflow_in_last_chunk():
    x = torch.tensor([[[1.]], [[2.]], [[torch.finfo(torch.float32).max]]])
    head = nn.Linear(1, 2, bias=False)
    with torch.no_grad():
        head.weight.copy_(torch.tensor([[1.], [-2.]]))
    with pytest.raises(FloatingPointError, match="Nonfinite class logits"):
        dense_argmax(x, torch.zeros(3, 1, dtype=torch.long), head, grid=1, size=1, chunk_size=2)


@pytest.mark.parametrize("chunk", [1, 3, 8])
def test_chunked_fitting_and_prediction_preserve_values_and_gradients(chunk):
    x, ids, valid = _padded()
    head = _head()
    y = torch.randint(2, (4, 7, 11), generator=torch.Generator().manual_seed(42))
    y[0] = -1
    y[1:, :3] = -1
    y[3, 3:] = -1
    logits = dense_logits(x, ids, head, grid=3, size=y.shape[-2:], valid=valid)
    params = (x, *head.parameters())
    opts = dict(grid=3, valid=valid, chunk_size=chunk)
    labels = dense_argmax(x, ids, head, size=(7, 11), **opts)
    assert torch.equal(labels, logits.argmax(1))
    for mode in ("sum", "none", "mean"):
        actual = dense_probe_loss(x, ids, head, y, reduction=mode, **opts)
        expected = F.cross_entropy(logits, y, ignore_index=-1, reduction=mode)
        torch.testing.assert_close(actual, expected)
    expected_grads = torch.autograd.grad(expected, params)
    for grad, ref in zip(torch.autograd.grad(actual, params), expected_grads):
        torch.testing.assert_close(grad, ref)
    with torch.no_grad():
        assert dense_probe_loss(x, ids, head, y.fill_(-1), **opts).item() == 0


def test_frozen_probe_keeps_head_gradients_without_storing_pixel_logits_for_backward():
    x, ids, valid = _padded()
    head = _head()
    y = torch.randint(2, (4, 7, 11), generator=torch.Generator().manual_seed(13))
    reference = dense_logits(x.detach(), ids, head, valid=valid, grid=3, size=(7, 11), project_first=False)
    expected = torch.autograd.grad(F.cross_entropy(reference, y), tuple(head.parameters()))
    saved = []

    def record(tensor):
        saved.append(tuple(tensor.shape))
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(record, lambda tensor: tensor):
        loss = dense_probe_loss(x.detach(), ids, head, y, grid=3, valid=valid)
    assert saved and not any(len(shape) == 4 and shape[-2:] == (7, 11) for shape in saved)
    loss.backward()
    assert x.grad is None
    for param, ref in zip(head.parameters(), expected):
        torch.testing.assert_close(param.grad, ref)


def test_entirely_void_probe_chunk_still_participates_in_backward():
    x, ids, valid = _padded()
    head = _head()
    y = torch.full((4, 7, 11), 255, dtype=torch.uint8)
    loss = dense_probe_loss(x, ids, head, y, grid=3, valid=valid, ignore_index=255)
    assert loss.item() == 0
    loss.backward()
    for tensor in (x, *head.parameters()):
        assert torch.equal(tensor.grad, torch.zeros_like(tensor))


def test_valid_pixel_ce_and_chunk_reject_invalid_inputs():
    x, ids, valid = _padded()
    y = torch.zeros(4, 7, 11, dtype=torch.long)
    logits = torch.zeros(4, 2, 7, 11)
    with pytest.raises(ValueError):
        valid_pixel_ce(logits, y.float())
    with pytest.raises(ValueError):
        valid_pixel_ce(logits, y[:, :2])
    with pytest.raises(ValueError):
        valid_pixel_ce(logits, y, reduction="batchmean")
    with pytest.raises(ValueError):
        dense_probe_loss(x, ids, _head(), y, grid=3, valid=valid, chunk_size=0)
    with pytest.raises(ValueError):
        dense_argmax(x, ids, _head(), grid=3, valid=valid, chunk_size=-1)


def test_policy_assignment_balances_manifest_once_independent_of_iteration_order():
    ids = [f"train/{i}.jpg" for i in range(101)]
    policies = ["grid", "d2", "original", "random", "softwhere", "lookthere"]
    expected = balanced_policy_assignment(ids, policies, 42)
    assert set(expected) == set(ids)
    assert sorted(Counter(expected.values()).values()) == [16, 17, 17, 17, 17, 17]
    assert expected == balanced_policy_assignment(reversed(ids), reversed(policies), 42)
    assert expected != balanced_policy_assignment(ids, policies, 43)
    assert balanced_policy_assignment(range(2), ["only"], 1) == {0: "only", 1: "only"}
    assert len(set(balanced_policy_assignment(range(2), policies, 1).values())) == 2
    for rows, methods in (([1, 1], policies), (ids, ["d2", "d2"]), (ids, [])):
        with pytest.raises(ValueError):
            balanced_policy_assignment(rows, methods, 42)
