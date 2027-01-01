"""Offline tests only. No optimizer, unblinding or calls to a frozen reader."""

import json
from dataclasses import replace

import pytest
import torch

from textaware.menu_objectives import (
    OBJECTIVES, SiteScorer, Targets, choose, differences, fixture_targets, objective, random_signs,
)
from textaware.refcoco_menu import fingerprint
from textaware.synthetic_menu import synthetic_photo
from tools.synthetic_selector import exercise


def labels(h, r):
    return Targets(h, r, h - 5, torch.zeros_like(h))


def test_quadratic_contrast_and_shift_change_decisions():
    h = torch.tensor([[[.08, .02, 0., -.04], [.07, .02, .01, 0.]]])
    r = torch.tensor([[[.30, 0., 0., 0.], [.26, 0., 0., 0.]]])
    half = h - r / 2
    paired = half + r.sum(1, keepdim=True) / 4
    assert choose(paired)[0].tolist() == [[0, 0]]
    assert choose(half)[0].tolist() == [[1, 1]]
    torch.testing.assert_close(paired.diff(dim=1), half.diff(dim=1))
    for mode, optimum in (("half", half), ("paired", paired)):
        x = optimum.detach().requires_grad_()
        loss, clipped = objective(x, labels(h, r), mode)
        assert clipped == 0
        grad, = torch.autograd.grad(loss, x)
        torch.testing.assert_close(grad, torch.zeros_like(x), atol=1e-7, rtol=0)
        other = half if mode == "paired" else paired
        assert loss < objective(other, labels(h, r), mode)[0]


@pytest.mark.parametrize("mode", OBJECTIVES)
def test_two_symmetries_and_all_tied(mode):
    g = torch.Generator().manual_seed(12)
    x, h, r = torch.randn(3, 1, 2, 4, generator=g)
    signs = random_signs([5], 42)
    def loss(x, h, r):
        return objective(x, labels(h, r), mode, signs=signs)[0]
    for axis in (1, 2):
        torch.testing.assert_close(loss(x, h, r), loss(x.flip(axis), h.flip(axis), r.flip(axis)))
    if mode not in ("answer", "reward"):
        torch.testing.assert_close(loss(x, h, r), loss(-x, -h, -r))
    flat = torch.zeros_like(x).requires_grad_()
    grad, = torch.autograd.grad(loss(flat, flat.detach(), flat.detach()), flat)
    assert not grad.any()
    index, ties = choose(flat)
    assert not index.any() and (ties == 4).all()


def test_loss_weights_pair_order_clipping_and_fixed_signs():
    x = torch.tensor([[[2., 0., 0., 0.], [0., 0., 0., 0.]]])
    y = torch.zeros_like(x)
    assert differences(x)[0, 0].tolist() == [2, 2, 2, 0, 0, 0]
    # Three base errors of 2 out of 12. Three auxiliary errors exactly at 1.
    loss, clipped = objective(x, labels(y, y), "paired")
    assert loss == pytest.approx((1.5 * 3 / 12 + .5 * 3 / 6) / 2)
    assert clipped == .125
    assert torch.equal(random_signs([12, 5], 43), random_signs([5, 12], 43).flip(0))
    with pytest.raises(ValueError):
        objective(x, labels(y, y), "random_sign", signs=y)


def test_reference_is_not_margin():
    # True log likelihood is constant while the foil varies by option.
    x = torch.zeros(1, 2, 4, requires_grad=True)
    t = replace(labels(torch.arange(8.).reshape_as(x) / 8, x.detach()),
                logp=torch.full_like(x, -2.))
    loss, clipped = objective(x, t, "answer")
    assert loss == 2 and clipped is None and objective(x, t, "ordinary")[0] > 0
    with pytest.raises(ValueError):
        objective(x, replace(t, logp=x), "answer")
    with pytest.raises(ValueError):
        objective(x, replace(t, h=t.h * torch.nan), "paired")


def test_cache_seal_split_and_invalid_decodes():
    photo = synthetic_photo("B42", 1)
    digest = fingerprint(photo)
    def targets(row, excluded=(3,)):
        return fixture_targets([row], [digest], [1], reader="B42", excluded=excluded)
    t = targets(photo)
    assert torch.equal(t.success, targets(json.loads(json.dumps(photo))).success)
    for j, option in enumerate(photo["payloads"]["H"]):
        for side, row in enumerate(option["recipients"]):
            assert t.success[0, side, j] == int(row["valid"] and row["iou"] >= .5)
    assert t.success.sum() == 1
    assert objective(torch.zeros_like(t.h), t, "reward")[0] == -.125
    with pytest.raises(ValueError):
        targets(photo, (1,))
    with pytest.raises(ValueError):
        fixture_targets([photo], [digest], [1], reader="B43", excluded=())
    photo["payloads"]["H"].reverse()
    with pytest.raises(ValueError):
        targets(photo)


def test_inference_is_single_request_and_permutation_equivariant():
    model = SiteScorer(4, 5)
    features = torch.randn(2, 4, 11, 11, requires_grad=True)
    queries = torch.randn(2, 5, requires_grad=True)
    sites = torch.arange(32).reshape(2, 4, 4)
    scores = model(features, queries, sites)
    torch.testing.assert_close(scores[:1], model(features[:1], queries[:1], sites[:1]))
    torch.testing.assert_close(scores.flip(1), model(features, queries, sites.flip([1, 2])))
    torch.testing.assert_close(model(features, queries, sites, image_only=True),
                               model(features, -queries, sites, image_only=True))
    scores.sum().backward()
    assert features.grad is queries.grad is None
    assert all(p.dtype == torch.float32 and torch.isfinite(p.grad).all() for p in model.parameters())
    with pytest.raises(ValueError):
        model(features, queries, sites * 0)
    with pytest.raises(ValueError):
        model(features, queries, sites + 37**2)
    for size in (37, 518):
        with pytest.raises(ValueError):
            model(torch.zeros(2, 4, size, size), queries, sites)
    with pytest.raises(ValueError):
        model.bfloat16()(features, queries, sites)


def test_smoke_repeats_without_fitting():
    report = exercise("B43", 42)
    assert report == exercise("B43", 42)
    assert report["roundtrip"] and report["requests"] == 36 and report["disjoint_success_pairs"] == 1
    assert set(report["objectives"]) == set(OBJECTIVES)


@pytest.mark.parametrize("reader,index", [("B42", 18), ("B43", 237)])
def test_reward_gradients_prefer_opposite_groups(reader, index):
    record = synthetic_photo(reader, index)
    target = fixture_targets([record], [fingerprint(record)], [index], reader=reader, excluded=())
    scores = torch.zeros_like(target.h, requires_grad=True)
    grad, = torch.autograd.grad(objective(scores, target, "reward")[0], scores)
    assert torch.equal(grad < 0, target.success.bool())
    assert choose(-grad)[0].tolist() == [[0, 1]]
