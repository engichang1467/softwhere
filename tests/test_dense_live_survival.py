"""Synthetic CPU checks for live K72 survival, fixed shapes and forced labels."""

from hashlib import blake2b
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lookwhere import dense_live_survival as survival
from lookwhere.dense_credit_labels import pack
from lookwhere.dense_credit_probes import interventions
from lookwhere.dense_intervention import trace_d2


def _probes(scores, step=0):
    for i in range(4096):
        key = f"fixture-{i}"
        digest = blake2b(f"42:0:{key!r}".encode(), digest_size=16).digest()
        if int.from_bytes(digest, "big") % 72 == step:
            return interventions(scores, [key] * len(scores), 42, 0)
    raise AssertionError("Missing slot")


def _spaced():
    scores = np.zeros((8, 4, 1369), dtype=np.float32)
    scores[:, :, [37 * y + x for y in range(0, 37, 4) for x in range(0, 37, 4)]] = 2
    scores[:, 0, :2] = [5, 4]  # Original 0, alternative 1.
    return scores


def _labels(probes, values=(1, .5, .5), valid=None):
    costs = np.broadcast_to(np.asarray(values, np.float32), (8, 3)).copy()
    for i, p in enumerate(probes):
        if p.skip:
            costs[i, :] = costs[i, 0]
    return pack(probes, costs, np.ones(8, np.int64) if valid is None else valid)


def _run(monkeypatch, scores, probes, frozen, fresh, prices, valid=None):
    calls = []
    maps = torch.from_numpy(scores).requires_grad_()
    counts = np.ones(8, np.int64) if valid is None else valid
    prepared = (None, None, maps, None, counts)

    def features(model, images, prefix, sites):
        assert not torch.is_grad_enabled()
        assert sites.shape == (8, 72) and sites.dtype == torch.long
        calls.append(sites.tolist())
        return sites

    def per_image(features, sites, readout, labels):
        assert not torch.is_grad_enabled() and sites is features
        return torch.tensor(prices[:, len(calls) - 1], dtype=torch.float32)

    monkeypatch.setattr(survival, "_features", features)
    monkeypatch.setattr(survival.credit, "per_image", per_image)
    out = survival.audit(SimpleNamespace(device="cpu"), None, None, prepared, probes, frozen, fresh)
    assert len(calls) == 3 and maps.grad is None
    assert tuple(out) == survival.COUNTERS and all(type(v) is int for v in out.values())
    return out, calls


def test_distinguish_membership_fresh_pairs_and_forced_suffix(monkeypatch):
    scores = _spaced()
    frozen = _labels(_probes(scores))
    scores[2, 0, 2] = 3  # Same pre-rejection proposal, fixed suffix now conflicts.
    scores[3, :, 0] = -1
    scores[3, 0, 2] = 6  # Forcing 0 restores site 2 in the suffix, vetoing 1.
    scores[4, 0, 1] = 6  # Reversed proposal is not the same ordered pair.
    scores[5, 0, 4] = 6  # Original now later within map 0.
    scores[6:, 0, :2] = -1
    scores[6, 1, 0] = scores[7, 1, 1] = 5  # Membership on a different map.
    probes = _probes(scores)
    prices = np.tile([1., 1.5, 1.5], (8, 1))
    prices[1, 1:] = 1 + 5e-7
    valid = np.ones(8, np.int64)
    valid[7] = 0
    fresh = _labels(probes, prices, valid)
    out, calls = _run(monkeypatch, scores, probes, frozen, fresh, prices, valid)
    assert out == dict(
        frozen_accepted=8, fresh_accepted=5,
        original_eligible=8, alternative_eligible=8, both_eligible=8,
        original_same_slot=3, alternative_same_slot=1,
        original_same_map=4, alternative_same_map=1,
        original_anywhere=5, alternative_anywhere=2,
        same_pair=3, same_pair_accepted=1, exchange_flips=1, replay_flips=1,
        repriced_conflict=2, repriced_legal=6, repriced_void=1, repriced_tie=1,
        repriced_accepted=4, repriced_exchange_flips=4, repriced_replay_flips=4,
    )
    for i in (2, 3):
        assert all(tuple(rows[i]) == probes[i].original for rows in calls)


def test_forced_branches_follow_independent_greedy_oracle(monkeypatch):
    scores = np.zeros((8, 4, 1369), np.float32)
    scores[:, 0, :4] = [9, 10, 8, 7]
    frozen = _labels(_probes(scores))  # 1 -> 0 releases 2 in replay.
    scores.fill(0)  # Stable ties. Live 0 -> 1 conflicts, frozen 1 -> 0 is legal.
    probes = _probes(scores)
    prices = np.tile([1., .5, 1.25], (8, 1))
    out, calls = _run(monkeypatch, scores, probes, frozen, _labels(probes), prices)
    assert out["fresh_accepted"] == out["same_pair"] == out["replay_flips"] == 0
    assert out["repriced_accepted"] == out["repriced_replay_flips"] == 8
    assert out["repriced_exchange_flips"] == 0
    row = torch.from_numpy(scores[0])
    baseline = [p.site for p in trace_d2(row, 72, force=(0, 1))]
    replay = [p.site for p in trace_d2(row, 72, force=(0, 0))]
    assert replay != [0] + baseline[1:]
    assert calls == [[baseline] * 8, [[0] + baseline[1:]] * 8, [replay] * 8]


@pytest.mark.parametrize("accepted", [False, True])
def test_empty_legal_batch_keeps_fixed_shape_and_excludes_blocked(monkeypatch, accepted):
    scores = _spaced()
    scores[:, 0, 12] = 6
    scores[4:, 0, :2] = [4, 5]
    frozen = _labels(_probes(scores, 1), (1, .5, .5) if accepted else (1, 1, 1))
    scores[:, 0, 2] = 7  # Prefix excludes 1 but leaves 0 eligible.
    probes = _probes(scores, 1)
    out, calls = _run(monkeypatch, scores, probes, frozen, _labels(probes), np.ones((8, 3)))
    assert calls == [[list(p.original) for p in probes]] * 3
    if accepted:
        assert out["frozen_accepted"] == 8
        assert out["original_eligible"] == out["alternative_eligible"] == 4
        assert out["both_eligible"] == out["repriced_conflict"] == 0
        assert out["repriced_legal"] == out["repriced_accepted"] == 0
    else:
        assert not any(out.values())


@pytest.mark.parametrize("slot", [17, 18, 35, 54, 71])
def test_quota_boundaries_and_final_slot(slot):
    scores = _spaced()
    p = _probes(scores, slot)[0]
    assert p.skip is None
    assert survival._force(scores[0], p, p.original[slot], p.exchange[slot]) == p


def test_wrong_frozen_slot_rejected_before_pricing(monkeypatch):
    scores = _spaced()
    probes = _probes(scores)
    with pytest.raises(ValueError, match="misaligned"):
        _run(monkeypatch, scores, probes, _labels(_probes(scores, 1)), _labels(probes), None)


def test_real_per_image_readout_is_detached_and_keeps_each_label():
    scores = _spaced()
    probes = _probes(scores)
    frozen = _labels(probes)
    # A selected first site of 1 increases the class-1 logit everywhere.
    # The actual per-image CE should flip only the four class-0 examples.
    labels = torch.arange(8, dtype=torch.uint8).remainder(2)[:, None, None].expand(8, 3, 3)
    fresh = _labels(probes, [[1, 2, 2], [1, .5, .5]] * 4)
    maps = torch.from_numpy(scores).requires_grad_()
    prefix = torch.zeros(8, 1, 1, requires_grad=True)
    prepared = (torch.zeros(8, 3, 3, 3), prefix, maps, labels, np.full(8, 9))
    head = torch.nn.Linear(1, 2, bias=False)
    with torch.no_grad():
        head.weight.copy_(torch.tensor([[0.], [1.]]))

    def extract(images, prefix, sites):
        assert not torch.is_grad_enabled()
        return prefix + sites[:, :1, None].float().expand(-1, 72, -1)

    out = survival.audit(SimpleNamespace(device="cpu"), SimpleNamespace(extract=extract),
                         head, prepared, probes, frozen, fresh)
    assert out["repriced_accepted"] == out["same_pair_accepted"] == 8
    for branch in ("exchange", "replay"):
        assert out[f"repriced_{branch}_flips"] == out[f"{branch}_flips"] == 4
    assert maps.grad is prefix.grad is head.weight.grad is None
