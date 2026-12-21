"""Synthetic K72 checks for private labels and public cohort accounting."""

from dataclasses import replace
from hashlib import blake2b
import json

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from lookwhere.dense_credit_labels import pack, summarize
from lookwhere.dense_credit_probes import interventions
from lookwhere.dense_intervention import add_probe_loss, label_probe


def _key(step):
    for i in range(4096):
        key = str(i)
        draw = blake2b(f"42:0:{key!r}".encode(), digest_size=16).digest()
        if int.from_bytes(draw, "big") % 72 == step:
            return key
    raise AssertionError("No synthetic key for requested step")


@pytest.fixture(scope="module")
def probes():
    scores = np.zeros((4, 4, 1369), dtype=np.float32)
    scores[:2, 0, :4] = [9, 10, 8, 7]
    scores[1, 0, 0] = 6
    scores[2, 0, [2, 74, 0]] = [3, 2, 1]
    moving, conflict, missing, last = interventions(scores, [_key(t) for t in (0, 0, 2, 71)], 42, 0)
    assert moving.later_changed and set(moving.exchange) != set(moving.replay)
    assert conflict.skip == "exchange: illegal" and missing.skip == "no eligible neighbor"
    assert last.step == 71 and not last.skip and last.exchange == last.replay
    return moving, conflict, missing, last


@pytest.fixture
def batch(probes):
    m, c, n, last = probes
    rows = [m, m, m, last, n, c, m, m]
    losses = np.array([[2, 1, 3], [2, 2.5, 1], [1, 1, 2], [3, 2, 2],
                       [1, 1, 1], [1, 1, 1], [0, 0, 0], [3, 2, 1]], np.float32)
    return rows, losses, np.array([10, 30, 100, 2, 0, 1, 0, 3], np.int32)


def test_labels_and_public_summary(batch):
    rows, losses, valid = batch
    data = pack(rows, losses, valid)
    assert set(data) == {"owner", "original", "alternative", "exchange", "replay", "step",
                         "slots", "changed", "status", "robust", "delta_ex", "delta_rp"}
    assert all(a.shape == (8,) and a.dtype.kind in "ibf" and not np.shares_memory(a, losses)
               for a in data.values())
    assert data["exchange"].tolist() == [1, -1, 0, 1, 0, 0, 0, 1]
    assert data["replay"].tolist() == [-1, 1, 0, 1, 0, 0, 0, 1]
    assert data["status"].tolist() == [0, 0, 4, 0, 1, 2, 3, 0]
    assert data["owner"][3] == 3 and data["step"][3] == 71
    assert data["delta_ex"].dtype == data["delta_rp"].dtype == np.float32
    for i, p in enumerate(rows):
        assert data["original"][i] == p.original[p.step]
        assert data["alternative"][i] == (p.original if p.skip else p.exchange)[p.step]
        assert data["slots"][i] == (0 if p.skip else sum(x != y for x, y in zip(p.exchange, p.replay)))
        assert data["changed"][i] == (0 if p.skip else len(set(p.replay)-set(p.exchange)))
    parts = [pack(rows[s], losses[s], valid[s]) for s in (slice(0, 3), slice(3, 8))]
    summary = summarize({k: np.concatenate([a[k] for a in parts]) for k in data})
    assert summary == summarize(data)
    assert json.loads(json.dumps(summary, allow_nan=False)) == summary
    assert (summary["attempts"], summary["legal"], summary["scored"]) == (8, 6, 5)
    assert (summary["accepted"], summary["excluded"], summary["changed"]) == (4, 4, 5)
    assert all(summary[k] == 1 for k in ("tie", "void", "no_neighbor", "conflict",
                                         "exchange_only", "replay_only"))
    assert summary["robust"] == summary["reversed"] == 2
    assert summary["mean_delta_ex"] == .5 and summary["mean_delta_rp"] == .4
    assert summary["mean_delta_ex_accepted"] == .625 and summary["mean_delta_rp_accepted"] == .75
    assert summary["mean_abs_delta_ex_reversed"] == .75 and summary["mean_abs_delta_rp_reversed"] == 1


@pytest.mark.parametrize("arm", ["exchange", "replay"])
def test_cached_labels_reproduce_oracle_loss_and_gradients(batch, arm):
    probes, losses, valid = batch
    data = pack(probes, losses, valid)
    refs = [label_probe(p, *row, valid_pixels=n) for p, row, n in zip(probes, losses, valid, strict=True)]
    scores = torch.randn(8, 4, 1369, generator=torch.Generator().manual_seed(54), requires_grad=True)
    expected = add_probe_loss(torch.tensor(0.), scores, refs, arm=arm)
    owner, x, y = (torch.from_numpy(data[k]).long() for k in ("owner", "original", "alternative"))
    sign = torch.from_numpy(data[arm]).float()
    margin = scores[torch.arange(8), owner, y] - scores[torch.arange(8), owner, x]
    cached = F.softplus(-sign * margin)[sign != 0].mean()
    torch.testing.assert_close(cached, expected)
    torch.testing.assert_close(torch.autograd.grad(cached, scores), torch.autograd.grad(expected, scores))


def test_strict_fp32_thresholds_and_set_requirement(probes):
    m = probes[0]
    tie, robust = np.float32(1e-6), np.float32(1e-4)
    margins = [tie, np.nextafter(tie, np.float32(1)), robust, np.nextafter(robust, np.float32(1))]
    losses = np.array([[v, 0, 2*v] for v in margins] + [[1e-6, 4e-6, 0], [1, 0, 2]], np.float32)
    y = m.exchange
    permuted = replace(m, replay=y[:1] + (y[2], y[1]) + y[3:])
    rows = [m]*5 + [permuted]
    data = pack(rows, losses, np.ones(6, dtype=int))
    assert data["exchange"].tolist() == [0, 1, 1, 1, 0, 1]
    assert data["replay"].tolist() == [0, -1, -1, -1, 0, -1]
    assert data["robust"].tolist() == [False, False, False, True, False, False]
    assert data["changed"][-1] == 0 and data["slots"][-1] == 2
    assert summarize(data)["reversed"] == 4


def test_reject_invalid_geometry_or_inconsistent_losses(probes):
    m, c, n, last = probes
    for p in (c, n, last, replace(last, replay=last.original), replace(m, owner=1),
              replace(m, replay=m.original), replace(m, exchange=m.original)):
        with pytest.raises(ValueError):
            pack([p], np.array([[2, 1, 3]], np.float32), np.array([1]))


def test_invalid_inputs_and_empty_cohort(batch):
    rows, losses, valid = batch
    for bad in (losses.astype(float), losses[:, :2], losses[:-1]):
        with pytest.raises(ValueError):
            pack(rows, bad, valid)
    for bad in (valid.astype(float), valid[:, None], valid[:-1], -valid, valid+518**2):
        with pytest.raises(ValueError):
            pack(rows, losses, bad)
    for bad in (np.nan, np.inf, -np.inf):
        invalid = losses.copy()
        invalid[4] = bad
        with pytest.raises(ValueError):
            pack(rows, invalid, valid)
    skipped = summarize(pack(rows[4:7], losses[4:7], valid[4:7]))
    assert skipped["accepted"] == skipped["scored"] == skipped["robust"] == 0
    assert skipped["excluded"] == 3
    assert skipped["mean_delta_ex"] == skipped["mean_delta_rp"] == 0
    assert skipped["mean_delta_ex_accepted"] == skipped["mean_delta_rp_accepted"] == 0
    json.dumps(skipped, allow_nan=False)


def test_reject_corrupt_cached_decisions(batch):
    data = pack(*batch)
    for field, value in (("status", 4), ("owner", 3), ("step", 71), ("robust", False),
                         ("alternative", 1369), ("alternative", 1368), ("slots", 0),
                         ("exchange", 0), ("replay", 1), ("delta_rp", np.nan)):
        bad = data[field].copy()
        bad[0] = value
        with pytest.raises(ValueError):
            summarize({**data, field: bad})
