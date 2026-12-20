"""Synthetic CPU preflight for training-only suppression replay."""

from dataclasses import replace
from hashlib import blake2b

import pytest
import torch
import torch.nn.functional as F

from lookwhere import dense_intervention as di
from lookwhere.patch_selection import select_per_map_nms_batched


def _at(scores, k, step=0):
    # Choose a synthetic ID hashing to a specified decision in these fully spaced fixtures.
    image = next(i for i in range(100) if int.from_bytes(
        blake2b(f"42:8:{i}".encode(), digest_size=16).digest(), "big") % k == step)
    probe = di.make_probe(scores, k, seed=42, sparse_update=8, image_id=image)
    assert probe.step == step
    return probe


def _pair():
    scores = torch.zeros(2, 16)
    scores[0, :4] = torch.tensor([9, 10, 8, 7])
    scores[1, :4] = torch.tensor([0, 0, 20, 15])
    return _at(scores.requires_grad_(), 2)


@pytest.mark.parametrize("side,maps,k", [(3, 2, 9), (5, 4, 7), (37, 4, 72), (37, 4, 219)])
def test_trace_matches_production_and_forced_original_including_ties(side, maps, k):
    rng = torch.Generator().manual_seed(7)
    scores = torch.randint(-2, 3, (maps, side**2), generator=rng).float()
    path = di.trace_d2(scores, k)
    expected = select_per_map_nms_batched(scores[None], k, side, min_dist=2)
    assert [p.site for p in path] == expected[0].tolist()
    assert len({p.site for p in path}) == k
    for t, p in enumerate(path):
        assert p.step == t and p.site in p.eligible
        assert p.owner == (-1 if p.fallback else t // ((k + maps - 1) // maps))
    for t in (0, k // 2, k - 1):
        assert di.trace_d2(scores, k, force=(t, path[t].site)) == path
    if k == 219:
        assert [sum(p.owner == m for p in path) for m in range(maps)] == [55, 55, 55, 54]


def test_trace_eligibility_no_row_wrap_and_invalid_forcing():
    scores = torch.zeros(1, 9)
    path = di.trace_d2(scores, 4)
    assert [p.site for p in path] == [0, 2, 6, 8]
    assert path[1].eligible == (2, 5, 6, 7, 8)
    assert path[2].eligible == (6, 7, 8)
    for force in ((1, 0), (1, 4), (0, -1), (0, 9), (4, 2)):
        with pytest.raises(ValueError):
            di.trace_d2(scores, 4, force=force)
    for bad in (scores.long(), scores * torch.nan, scores[:, :8], scores[None]):
        with pytest.raises(ValueError):
            di.trace_d2(bad, 2)


def test_probe_schedule_and_deterministic_identity():
    snapshots = [di.snapshot_for(i) for i in range(30_000)]
    assert [snapshots.count(s) for s in (0, 10_000, 20_000)] == [1250] * 3
    assert snapshots[0] == 0 and snapshots[10_000] == 10_000 and snapshots[20_000] == 20_000
    assert snapshots[29_992] == 20_000 and snapshots[29_999] is None
    for update in (-1, 30_000):
        with pytest.raises(ValueError):
            di.snapshot_for(update)
    scores = torch.zeros(2, 25)
    assert di.make_probe(scores, 4, seed=42, sparse_update=7, image_id="image") is None

    def probe(i, seed=42, update=10_000):
        return di.make_probe(scores, 4, seed=seed, sparse_update=update, image_id=f"image-{i}")

    probes = [probe(i) for i in range(12)]
    assert probes == [probe(i) for i in reversed(range(12))][::-1]
    assert all(p.snapshot == 10_000 for p in probes)
    assert len({p.step for p in probes}) > 1
    assert any(p.step != probe(i, seed=43).step for i, p in enumerate(probes))
    assert any(p.step != probe(i, update=10_008).step for i, p in enumerate(probes))


def test_prefix_preserved_blocked_neighbor_excluded_and_ties_use_owner_then_site():
    scores = torch.zeros(2, 25)
    scores[0, :5] = torch.tensor([12, 11, 10, 9, 8])
    scores[0, 7] = 9
    scores[1, 7], scores[1, 24] = 12, 13
    p = _at(scores, 3, step=1)
    # 1 is suppressed by 0. Map 0 ties 3 and 7 even though map 1 favors 7.
    assert p.skip is None and p.owner == 0 and not p.later_changed
    assert p.original == (0, 2, 24)
    assert p.exchange == p.replay == (0, 3, 24)


def test_replay_can_release_a_better_later_site_and_reverse_preference():
    p = _pair()
    assert p.skip is None and p.later_changed
    assert p.original == (1, 3) and p.exchange == (0, 3) and p.replay == (0, 2)
    label = di.label_probe(p, 2, 1, 3, valid_pixels=10)
    assert label.reversed and (label.exchange_delta, label.replay_delta) == (1., -1.)


def test_close_decisions_require_fp32_before_ranking_and_preference():
    scores = torch.tensor([[1., 1.001, 0., 0.]])
    rounded = scores.bfloat16()
    assert rounded.argmax().item() == 0  # Rounding turns the winner into a tie.
    probe = _at(scores, 1)
    assert probe.original == (1,) and probe.exchange == (0,)
    with pytest.raises(ValueError, match="FP32"):
        _at(rounded, 1)
    losses = torch.tensor([1.001, 1., 1.002])
    assert losses.bfloat16().unique().numel() == 1
    label = di.label_probe(probe, *losses, valid_pixels=1)
    assert label.exchange_delta > 0 > label.replay_delta
    for i in range(3):
        mixed = list(losses)
        mixed[i] = mixed[i].bfloat16()
        with pytest.raises(ValueError, match="FP32"):
            di.label_probe(probe, *mixed, valid_pixels=1)
    with pytest.raises(ValueError, match="FP32"):
        di.add_probe_loss(torch.tensor(0.), rounded[None], [label], arm="exchange")


def test_illegal_exchange_skips_both_even_when_replay_legal():
    scores = torch.zeros(1, 16)
    scores[0, :4] = torch.tensor([10, 9, 8, 7])
    p = _at(scores, 2)
    assert p.exchange == (1, 2) and p.replay == (1, 3)
    assert p.skip == "exchange: illegal" and not p.later_changed
    assert di.label_probe(p, 2, 1, 3, valid_pixels=4) is None


def test_fallback_in_original_or_only_in_replay_excludes_both_arms():
    scores = torch.zeros(2, 9)
    scores[0, 4], scores[0, 7], scores[1, 8] = 10, 9, 8
    first, second = di.trace_d2(scores, 2)
    assert first.site == 4 and second.fallback and second.owner == -1
    assert second.site == 7 and 4 not in second.eligible
    p = di.make_probe(scores, 2, seed=43, sparse_update=0, image_id=11)
    assert p.step == 0 and p.skip == "original: fallback"

    scores = torch.zeros(1, 25)
    scores[0, [7, 8, 6, 0, 10, 21, 23]] = torch.arange(10., 3., -1)
    p = _at(scores, 5)
    assert p.exchange == (8, 0, 10, 21, 23)
    assert p.replay[:4] == (8, 6, 21, 23) and p.skip == "replay: fallback"
    assert not p.later_changed
    assert di.label_probe(p, 2, 1, 3, valid_pixels=4) is None
    assert _at(torch.ones(1, 1), 1).skip == "no eligible neighbor"


def test_misallocated_replay_is_excluded(monkeypatch):
    trace = di.trace_d2

    def wrong_owner(*args, force=None):
        path = trace(*args, force=force)
        return path if force is None else (path[0], replace(path[1], owner=0))

    monkeypatch.setattr(di, "trace_d2", wrong_owner)
    p = _pair()
    assert p.skip == "replay: allocation" and not p.later_changed


@pytest.mark.parametrize("exchange,replay,count", [
    (0., 1., 1), (1., 1e-6, 10), (-1e-6, 1., 10), (1., 2., 0), (torch.nan, 1., 1), (1., torch.inf, 1),
])
def test_shared_label_skips_void_nonfinite_and_either_tie(exchange, replay, count):
    assert di.label_probe(_pair(), 0., exchange, replay, valid_pixels=count) is None


@pytest.mark.parametrize("arm,sign", [("exchange", 1), ("replay", -1)])
def test_pairwise_fp32_routes_only_to_owner_and_detaches_target(arm, sign):
    losses = torch.tensor([2., 1., 3.], requires_grad=True)
    label = di.label_probe(_pair(), *losses.unbind(), valid_pixels=4)
    student = torch.zeros(2, 2, 16, dtype=torch.float32)
    student[0, 0, 1] = 2
    student[0, 1] = 20  # The pooled-score winner must not get auxiliary gradients.
    student.requires_grad_()
    base = torch.tensor(3., requires_grad=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss = di.add_probe_loss(base, student, [label, None], arm=arm)
    assert loss.dtype == torch.float32
    torch.testing.assert_close(loss, 3 + F.softplus(torch.tensor(2. * sign)))
    loss.backward()
    expected = torch.zeros_like(student)
    expected[0, 0, 1] = sign * torch.sigmoid(torch.tensor(2. * sign))
    expected[0, 0, 0] = -expected[0, 0, 1]
    # FP32 softplus backward and sigmoid round separately. Off-owner zeros must be exact.
    torch.testing.assert_close(student.grad, expected, atol=0, rtol=torch.finfo(torch.float32).eps)
    assert losses.grad is None and base.grad.item() == 1


def test_sum_of_uneven_rank_contributions_equals_single_pooled_batch():
    label = di.label_probe(_pair(), 1., 2., 3., valid_pixels=1)
    labels = [label, None, label, label, None]
    scores = torch.randn(5, 2, 16, generator=torch.Generator().manual_seed(1), requires_grad=True)
    base = torch.tensor(0.)
    opts = dict(arm="replay", coefficient=0.75)
    pooled = di.add_probe_loss(base, scores, labels, **opts)
    pieces = [di.add_probe_loss(base, scores[s], labels[s], global_valid_count=3, **opts)
              for s in (slice(0, 2), slice(2, 4), slice(4, 5), slice(5, 5))]
    for empty in pieces[-2:]:
        assert empty.requires_grad and empty.item() == 0
    total = sum(pieces)
    torch.testing.assert_close(total, pooled)
    torch.testing.assert_close(torch.autograd.grad(total, scores)[0], torch.autograd.grad(pooled, scores)[0])
    with pytest.raises(ValueError):
        di.add_probe_loss(base, scores, labels, global_valid_count=2, **opts)


def test_no_valid_probes_and_zero_coefficient_preserve_supervision():
    student = torch.full((1, 2, 16), torch.nan, requires_grad=True)
    base = torch.tensor(2., requires_grad=True)
    loss = di.add_probe_loss(base, student, [None], arm="exchange", global_valid_count=0)
    assert loss.item() == base.item()
    loss.backward()
    assert base.grad == 1 and torch.equal(student.grad, torch.zeros_like(student))
    label = di.label_probe(_pair(), 1., 2., 3., valid_pixels=1)
    bypass = di.add_probe_loss(base, student, [label], arm="replay", coefficient=0)
    assert bypass is base
    assert torch.autograd.grad(bypass, student, allow_unused=True) == (None,)
