"""Small synthetic CPU checks against the frozen training intervention oracle."""

from hashlib import blake2b

import numpy as np
import pytest
import torch

from lookwhere.dense_credit_probes import _complete, interventions
from lookwhere.dense_disruption import require_d2
from lookwhere.dense_intervention import Probe, make_probe


def _key(step):
    for i in range(4096):
        key = f"synthetic-{i}"
        h = blake2b(f"42:0:{key!r}".encode(), digest_size=16)
        if int.from_bytes(h.digest(), "big") % 72 == step:
            return key
    raise AssertionError("Missing synthetic slot")


def _check(scores, keys, seed=42, update=0):
    actual = interventions(scores, keys, seed, update)
    expected = [make_probe(torch.from_numpy(row.copy()), 72, seed=seed,
                           sparse_update=8 * update, image_id=key)
                for row, key in zip(scores, keys, strict=True)]
    assert actual == expected  # Includes skipped branches, snapshot and ordered suffixes.
    for p in actual:
        assert isinstance(p, Probe) and p.owner == p.step // 18
        require_d2(p.original)
        if p.exchange:
            t = p.step
            assert p.replay[:t+1] == p.exchange[:t+1]
            assert p.original[:t] == p.exchange[:t] and p.original[t+1:] == p.exchange[t+1:]
            assert p.original[t] not in p.replay
            require_d2(p.replay)
            if p.skip is None:
                require_d2(p.exchange)
    return actual


@pytest.mark.parametrize("seed,update", [(42, 0), (43, 1), (42, 1249), (43, 1250),
                                         (42, 2499), (43, 2500), (42, 3749)])
def test_random_tied_and_reordered_batches(seed, update):
    rng = np.random.default_rng(seed + update)
    scores = rng.standard_normal((4, 4, 1369), dtype=np.float32)
    scores[2:] = rng.integers(-2, 3, size=scores[2:].shape)
    scores.flags.writeable = False
    keys = ["a/b", "image'3", "α", "001"]
    probes = _check(scores, keys, seed, update)
    assert interventions(scores[::-1], keys[::-1], seed, update) == probes[::-1]
    assert all(p.snapshot == (8 * update // 10_000) * 10_000 for p in probes)


def test_every_slot_ties_forced_identity_and_last_pick():
    scores = np.zeros((4, 1369), dtype=np.float32)
    order = np.argsort(-scores, axis=1, kind="stable").tolist()
    probes = _check(np.broadcast_to(scores, (72, 4, 1369)), [_key(t) for t in range(72)])
    for t, p in enumerate(probes):
        assert p.step == t and p.original == probes[0].original
        assert _complete(order, p.original[:t+1]) == p.original
    assert probes[0].original[:3] == (0, 2, 4)
    assert probes[-1].skip is None and probes[-1].exchange == probes[-1].replay


def test_release_a_site_and_reject_conflict_without_redrawing():
    scores = np.zeros((2, 4, 1369), dtype=np.float32)
    scores[:, 0, :4] = [9, 10, 8, 7]
    scores[1, 0, 0] = 6
    valid, conflict = _check(scores, [_key(0)] * 2)
    assert valid.original[:2] == (1, 3) and valid.exchange[:2] == (0, 3)
    assert valid.skip is None and valid.replay[:2] == (0, 2)
    assert conflict.exchange[:2] == (2, 3) and conflict.skip == "exchange: illegal"
    with pytest.raises(ValueError):
        require_d2(conflict.exchange)


def test_prefix_blocks_neighbors_and_edges_do_not_wrap():
    scores = np.zeros((3, 4, 1369), dtype=np.float32)
    scores[0, 0, [2, 74, 0]] = [3, 2, 1]  # All three neighbors of 0 already blocked.
    scores[1, 0, [0, 2, 1, 3, 39]] = [12, 11, 10, 9, 9]
    scores[1, 1, 39] = 100  # Another map cannot break the owner's tie.
    scores[2, 0, [36, 37, 35]] = [3, 2, 1]
    empty, tied, edge = _check(scores, [_key(2), _key(1), _key(0)])
    assert empty.skip == "no eligible neighbor" and empty.exchange == empty.replay == ()
    assert tied.original[:2] == (0, 2) and tied.exchange[:2] == (0, 3)
    assert edge.original[0] == 36 and edge.exchange[0] == 35


def test_invalid_batch_and_schedule():
    scores = np.zeros((1, 4, 1369), dtype=np.float32)
    for bad in (scores[0], scores[:, :1], scores[:, :, :-1], scores.astype(float),
                scores + np.float32(np.nan), scores + np.float32(np.inf)):
        with pytest.raises(ValueError):
            interventions(bad, ["a"], 42, 0)
    for keys in ([], ["a", "b"], [""], [1], "a"):
        with pytest.raises(ValueError):
            interventions(scores, keys, 42, 0)
    for update in (-1, 3750, True, 1.0, np.int64(1)):
        with pytest.raises(ValueError):
            interventions(scores, ["a"], 42, update)
