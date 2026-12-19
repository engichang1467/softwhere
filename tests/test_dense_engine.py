"""CPU integration with the real probe, optimizer, distributed tail and output shards."""

import itertools
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.distributed as dist
from PIL import Image

from lookwhere.dense_batches import ReplayRows, donor_indices, rank_batches, replay_loader
from lookwhere.dense_data import DensePair
from lookwhere.dense_engine import (create_probe, merge_ranks, restore_progress, save_progress,
                                    save_rank, score_step, train_step)
from lookwhere.dense_readout import balanced_policy_assignment


class _Tiny:
    names = ("one", "two")

    def select(self, images, ids, k, *, reassigned):
        assert images.shape == reassigned.shape
        sites = torch.arange(k).expand(len(images), k)
        return images.mean((-2, -1)), {"one": sites, "two": sites + 100}

    def extract(self, images, prefix, indices):
        return prefix[:, None] + indices.float()[:, :, None] / 1369


def _inputs(tmp_path, count=5):
    rows = []
    for i in range(count):
        image, mask = tmp_path / f"{i}.jpg", tmp_path / f"{i}.png"
        Image.new("RGB", (7, 5), (i * 40, 13, 20)).save(image)
        Image.new("L", (7, 5), i % 2 + 1).save(mask)
        rows.append(DensePair(str(i), image, mask))
    return rows, {record.id: record.id for record in rows}


def _ctx(rank=0, world=1):
    return SimpleNamespace(device=torch.device("cpu"), rank=rank, world_size=world)


def _fresh():
    return create_probe(42, "cpu", channels=3, classes=2)


def test_donors_are_a_permutation_without_content_aliases():
    for n in range(2, 13):
        for seed in range(4):
            hashes = [i % 3 for i in range(n)]
            order = donor_indices(hashes, seed)
            assert sorted(order) == list(range(n))
            assert all(hashes[i] != hashes[j] for i, j in enumerate(order))
            assert order == donor_indices(hashes, seed)
    with pytest.raises(ValueError):
        donor_indices(["same"] * 3, 42)


def test_padding_preserves_order_and_handles_empty_local_tail():
    for count in (1, 7, 8, 9, 15, 16, 17, 20210):
        parts = [list(rank_batches(count, 8, rank, 4)) for rank in range(4)]
        batches = [list(itertools.chain.from_iterable(step)) for step in zip(*parts, strict=True)]
        assert all(len(x) == 8 for x in batches)
        assert sum(v == -1 for v in batches[-1]) == -count % 8
        assert [v for step in batches for v in step if v >= 0] == list(range(count))
        assert list(rank_batches(count, 8, 1, 4, 1)) == parts[1][1:]
    with pytest.raises(ValueError):
        list(rank_batches(3, 3, 0, 2))


def test_donor_does_not_access_labels_or_cross_exclusion_groups(tmp_path):
    records, _ = _inputs(tmp_path, count=6)
    groups = {row.id: (i // 3, row.id) for i, row in enumerate(records)}
    rows = ReplayRows(records, groups, 42, size=7)
    assert all(i != j and i // 3 == j // 3 for i, j in enumerate(rows.partners))
    donor = rows.partners[0]
    expected = rows.data[donor][0]
    records[donor].mask.unlink()
    assert torch.equal(rows[0][3], expected)


def test_real_loader_assignment_scoring_and_strict_merge(tmp_path):
    records, hashes = _inputs(tmp_path)
    probe, optimizer = _fresh()
    assignment = balanced_policy_assignment(hashes, _Tiny.names, 42)
    rows = next(iter(replay_loader(records, hashes, 42, _ctx(), 4, 0, size=5)))
    result = train_step(_Tiny(), probe, optimizer, rows, assignment, _ctx().device)
    assert result["rows"] == 4 and result["valid_pixels"] == 100 and result["grad_norm"] > 0
    paths = []
    for rank in (0, 1):
        loader = replay_loader(records, hashes, 42, _ctx(rank, 2), 4, 0, size=5)
        scores = [score_step(_Tiny(), probe, batch, _ctx().device) for batch in loader]
        paths.append(tmp_path / f"{rank}.npz")
        save_rank(paths[-1], scores, identity="a", rank=rank, k=72)
    merged = merge_ranks(paths[::-1], list(hashes), identity="a", k=72)
    assert list(merged["ids"]) == list(hashes)
    assert merged["sites"].shape == (5, 2, 72)
    np.testing.assert_array_equal(merged["counts"].sum(axis=(2, 3)), np.full((5, 2), 50))
    with pytest.raises(ValueError, match="rank"):
        merge_ranks([paths[0], paths[0]], list(hashes), identity="a", k=72)
    with pytest.raises(ValueError, match="missing"):
        merge_ranks(paths[:1], list(hashes), identity="a", k=72)
    for identity, k in (("wrong", 72), ("a", 219)):
        with pytest.raises(ValueError, match="identity"):
            merge_ranks(paths, list(hashes), identity=identity, k=k)
    paths[0].write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="Corrupt"):
        merge_ranks(paths, list(hashes), identity="a", k=72)


def test_recovery_next_update_and_no_decay_on_void(tmp_path):
    records, hashes = _inputs(tmp_path)
    args = records, hashes, 42, _ctx(), 4, 0
    assignment = balanced_policy_assignment(hashes, _Tiny.names, 42)
    a, b = _fresh(), _fresh()
    loader = iter(replay_loader(*args, size=5))
    train_step(_Tiny(), *a, next(loader), assignment, _ctx().device)
    path = tmp_path / "readout.pt"
    save_progress(path, "A", *a, 1)
    with pytest.raises(ValueError):
        restore_progress(path, "wrong", *b, 2)
    with pytest.raises(ValueError):
        restore_progress(path, "A", *b, 0)
    cursor = restore_progress(path, "A", *b, 2)
    assert cursor == 1
    tail = next(iter(replay_loader(*args, size=5, start=cursor)))
    assert train_step(_Tiny(), *a, next(loader), assignment, _ctx().device)["rows"] == 1
    train_step(_Tiny(), *b, tail, assignment, _ctx().device)
    torch.testing.assert_close(a[0].state_dict(), b[0].state_dict(), atol=0, rtol=0)
    torch.testing.assert_close(a[1].state_dict(), b[1].state_dict(), atol=0, rtol=0)
    tail[1].fill_(255)
    empty = train_step(_Tiny(), *b, tail, assignment, _ctx().device)
    assert empty["ce"] == empty["valid_pixels"] == empty["grad_norm"] == 0
    torch.testing.assert_close(a[0].state_dict(), b[0].state_dict(), atol=0, rtol=0)
    torch.testing.assert_close(a[1].state_dict(), b[1].state_dict(), atol=0, rtol=0)


def _worker(rank, init_method, records, hashes, expected):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=init_method)
    try:
        ctx = _ctx(rank, 2)
        assignment = balanced_policy_assignment(hashes, _Tiny.names, 42)
        probe, optimizer = _fresh()
        observed = []
        for rows in replay_loader(records, hashes, 42, ctx, 4, 0, size=5):
            stats = train_step(_Tiny(), probe, optimizer, rows, assignment, ctx.device)
            observed.append((stats["rows"], stats["valid_pixels"]))
        assert observed == [(4, 100), (1, 25)]
        torch.testing.assert_close(probe.state_dict(), expected, atol=1e-6, rtol=1e-6)
    finally:
        dist.destroy_process_group()


def test_gloo_empty_tail_rank_matches_single_process(tmp_path):
    records, hashes = _inputs(tmp_path)
    assignment = balanced_policy_assignment(hashes, _Tiny.names, 42)
    probe, optimizer = _fresh()
    for rows in replay_loader(records, hashes, 42, _ctx(), 4, 0, size=5):
        train_step(_Tiny(), probe, optimizer, rows, assignment, _ctx().device)
    torch.multiprocessing.spawn(_worker, nprocs=2, args=(
        (tmp_path / "rendezvous").as_uri(), records, hashes, probe.state_dict()))


def _eight():
    images = torch.arange(8).float()[:, None, None, None].expand(8, 3, 3, 3)
    ids = tuple(map(str, range(8)))
    n = torch.arange(1, 9)[:, None]
    labels = torch.where(torch.arange(9) < n, n % 2, 255).view(8, 3, 3)
    return images, labels, ids, images.clone(), torch.ones(8, dtype=torch.bool)


def test_eight_uneven_valid_pixel_gradients():
    from lookwhere.dense_readout import dense_logits

    batch = _eight()
    images, target, ids, donors, _ = batch
    policies = _Tiny()
    assignment = {key: policies.names[i % 2] for i, key in enumerate(ids)}
    probe, optimizer = _fresh()
    reference, _ = _fresh()

    prefix, picks = policies.select(images, ids, 72, reassigned=donors)
    sites = torch.stack([picks[assignment[key]][i] for i, key in enumerate(ids)])
    features = policies.extract(images, prefix, sites)
    logits = dense_logits(features, sites, reference, size=3)
    expected = torch.nn.functional.cross_entropy(logits, target, ignore_index=255)
    expected.backward()

    stats = train_step(policies, probe, optimizer, batch, assignment,
                       _ctx().device, chunk=1)
    assert stats["valid_pixels"] == 36
    assert stats["ce"] == pytest.approx(expected.item(), rel=1e-5)
    for actual, ref in zip(probe.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(actual.grad, ref.grad, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("bad", [-256, 256])
def test_invalid_prediction_before_byte_conversion(monkeypatch, bad):
    from lookwhere import dense_engine

    def invalid(features, sites, head, *, size, chunk_size, finite_out=None):
        return torch.full((len(features), *size), bad, dtype=torch.long)

    monkeypatch.setattr(dense_engine, "dense_argmax", invalid)
    with pytest.raises(ValueError, match="prediction"):
        score_step(_Tiny(), _fresh()[0], _eight(), _ctx().device)


@pytest.mark.parametrize("tile,window", [(1, 1), (2, 1), (4, 1), (1, 2), (1, 4), (1, 8)])
@pytest.mark.parametrize("workers", [0, 2])
def test_packed_policy_counts_and_prediction_hash(tile, window, workers):
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import nullcontext

    class Three(_Tiny):
        names = ("one", "two", "three")

        def select(self, images, ids, k, *, reassigned):
            prefix, choices = super().select(images, ids, k, reassigned=reassigned)
            choices["three"] = choices["one"] + 200
            return prefix, choices

    evaluator = Three()
    probe = _fresh()[0]
    images, target, ids, donors, real = _eight()
    real[-1] = False
    target[-1].fill_(255)
    batch = (images, target, ids, donors, real)
    ref = score_step(evaluator, probe, batch, _ctx().device)
    with (ThreadPoolExecutor(workers) if workers else nullcontext()) as pool:
        trial = score_step(evaluator, probe, batch, _ctx().device, chunk=8, policy_batch=tile,
                           counts_pool=pool, transfer_window=window)
    for key in ("methods", "predictions_sha256"):
        assert trial[key] == ref[key]
    for key in ("ids", "sites", "counts"):
        np.testing.assert_array_equal(trial[key], ref[key])


def test_reject_unknown_policy_batch():
    with pytest.raises(ValueError, match="policy_batch"):
        score_step(_Tiny(), _fresh()[0], _eight(), _ctx().device, policy_batch=3)


@pytest.mark.parametrize("chunk", [1, 2, 3, 8])
def test_retain_pixels_exact_loss_optimizer_and_gradient(chunk):
    reference, retained = _fresh(), _fresh()
    policies = _Tiny()
    batch = _eight()
    assignment = {key: policies.names[i % 2] for i, key in enumerate(batch[2])}
    for _ in range(2):
        a = train_step(policies, *reference, batch, assignment, _ctx().device, chunk=chunk)
        b = train_step(policies, *retained, batch, assignment, _ctx().device, chunk=chunk, retain_pixels=True)
        assert a == b
        for x, y in zip(reference[0].parameters(), retained[0].parameters(), strict=True):
            assert torch.equal(x, y) and torch.equal(x.grad, y.grad)
            for key, val in reference[1].state[x].items():
                assert torch.equal(val, retained[1].state[y][key])


def test_transfer_rejects_dual_batching_and_deferred_nonfinite(monkeypatch):
    from lookwhere import dense_engine

    with pytest.raises(ValueError, match="single policy"):
        score_step(_Tiny(), _fresh()[0], _eight(), _ctx().device, policy_batch=2, transfer_window=2)

    def bad(features, sites, head, *, size, chunk_size, finite_out):
        finite_out.append(torch.tensor(False))
        return torch.zeros((len(features), *size), dtype=torch.long)

    monkeypatch.setattr(dense_engine, "dense_argmax", bad)
    with pytest.raises(FloatingPointError, match="logits"):
        score_step(_Tiny(), _fresh()[0], _eight(), _ctx().device, transfer_window=2)
