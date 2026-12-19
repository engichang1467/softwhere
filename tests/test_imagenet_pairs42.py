"""CPU checks for paired dense/native validation with static padded batches."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from lookwhere import imagenet_eval as evaluation
from lookwhere.imagenet_pairs42 import score


CPU = SimpleNamespace(rank=0, world_size=1, device=torch.device("cpu"))


class _Model(nn.Module):
    temperature = 1.0

    def __init__(self):
        super().__init__()
        self.extractor = nn.Module()
        self.extractor.head = nn.Identity()

    def refresh_betas(self):
        self.betas = (0.25, 0.25)

    def select(self, images):
        return images.bfloat16(), torch.zeros(len(images), 1369)

    def dense_cls(self, images, prefix):
        return prefix

    def classify(self, images, prefix, ids, mask):
        return self.extractor.head(prefix).float()


def _batch(start, n):
    # Reverse row order and tie all logits, including at the top-5 boundary.
    rows = n - 1 - torch.arange(start, start + 8)
    valid = rows >= 0
    labels = torch.tensor([0, 4, 5])[rows % 3].masked_fill(~valid, -1)
    images = torch.zeros(8, 1000)
    images[~valid] = torch.nan
    return images, labels, rows, valid


@pytest.mark.parametrize("dense", [True, False])
def test_one_host_copy_and_replay_parity_with_reordered_rows(monkeypatch, dense):
    monkeypatch.setattr(evaluation, "_IMAGES", 13)
    copies = []

    class DeviceScores(torch.Tensor):
        def cpu(self):
            # Only the first transfer returns a plain host tensor.
            copies.append(self.dtype)
            return self.as_subclass(torch.Tensor)

    class SampledModel(_Model):
        def classify(self, images, prefix, ids, mask):
            # Make row-seeded native selections affect the predictions.
            logits = prefix.clone()
            logits[:, 0] = (ids[:, 0] == 0).long() * 2 - 1
            return self.extractor.head(logits).float()

    model = SampledModel()
    data = [_batch(start, 13) for start in (0, 8)]
    overlap = torch.arange(13) < 3
    expected = evaluation.evaluate(model, data, CPU, dense=dense, seed=42, overlap=overlap)
    with model.extractor.head.register_forward_hook(lambda m, args, out: out.as_subclass(DeviceScores)):
        actual, hits = score(model, data, CPU, dense=dense, overlap=overlap)
    assert copies == [torch.float32] * len(data)
    for key in expected.keys() - {"seconds", "images_per_second"}:
        assert actual[key] == expected[key]
    reordered = (tuple(col.flip(0) for col in batch) for batch in data)
    _, again = score(model, reordered, CPU, dense=dense, overlap=overlap)
    assert torch.equal(hits, again)


@pytest.fixture
def four_ranks(monkeypatch):
    monkeypatch.setattr(evaluation, "_IMAGES", 48)
    barrier, parts = Barrier(4, timeout=10), []

    def reduce_sum(value):
        parts.append(value)
        barrier.wait()
        total = torch.stack(parts).sum(0)
        if barrier.wait() == 0:
            parts.clear()
        barrier.wait()
        return total

    monkeypatch.setattr(evaluation, "all_reduce_sum", reduce_sum)


@pytest.mark.parametrize("dense", [True, False])
def test_four_rank_hits_with_two_empty_tail_ranks(four_ranks, dense):
    overlap = torch.zeros(48, dtype=torch.bool)
    overlap[[0, 1, 12]] = True

    def run(rank):
        model = _Model()
        ctx = SimpleNamespace(rank=rank, world_size=4, device=CPU.device)
        loader = (_batch(start + 8 * rank, 48) for start in (0, 32))
        result = score(model, loader, ctx, dense=dense, overlap=overlap)
        assert model.training and not model.extractor.head._forward_hooks
        return result

    rows = torch.arange(48) % 3
    expected = torch.stack((rows == 0, rows < 2), dim=1)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for metrics, hits in pool.map(run, range(4)):
            assert hits.device.type == "cpu" and hits.dtype == torch.bool
            assert torch.equal(hits, expected)
            assert (metrics["correct"], metrics["correct5"]) == (16, 32)
            assert metrics["disjoint_top1_pct"] == 100 * 14 / 45
            assert metrics["disjoint_top5_pct"] == 100 * 29 / 45


def test_one_missing_head_call_on_empty_tail_fails_all_ranks(four_ranks):
    class SkipEmpty(_Model):
        def classify(self, images, prefix, ids, mask):
            if prefix.isnan().all():
                return prefix.float()
            return super().classify(images, prefix, ids, mask)

    def run(rank):
        model = SkipEmpty() if rank == 3 else _Model()
        ctx = SimpleNamespace(rank=rank, world_size=4, device=CPU.device)
        loader = (_batch(start + 8 * rank, 48) for start in (0, 32))
        error = "Missing or duplicate paired" if rank == 3 else "uneven validation batch"
        with pytest.raises(ValueError, match=error):
            score(model, loader, ctx, dense=False, overlap=None)
        assert not model.extractor.head._forward_hooks

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(run, range(4)))


@pytest.mark.parametrize("calls", [0, 2])
def test_missing_or_duplicate_head_calls_with_unchanged_aggregate(monkeypatch, calls):
    monkeypatch.setattr(evaluation, "_IMAGES", 8)
    model = _Model()

    def classify(images, prefix, ids, mask):
        for _ in range(calls):
            model.extractor.head(prefix)
        return prefix.float()

    monkeypatch.setattr(model, "classify", classify)
    with pytest.raises(ValueError, match="Missing or duplicate paired"):
        score(model, [_batch(0, 8)], CPU, dense=False, overlap=None)
    assert not model.extractor.head._forward_hooks


@pytest.mark.parametrize("key", ["images", "correct", "correct5", "top1_pct", "top5_pct",
                                 "disjoint_images", "disjoint_top1_pct", "disjoint_top5_pct"])
def test_rejects_inconsistent_metrics(monkeypatch, key):
    monkeypatch.setattr(evaluation, "_IMAGES", 8)
    original = evaluation.evaluate

    def altered(*args, **kwargs):
        assert kwargs["seed"] == 42
        metrics = original(*args, **kwargs)
        metrics[key] += 1
        return metrics

    monkeypatch.setattr(evaluation, "evaluate", altered)
    with pytest.raises(ValueError, match="disagree"):
        score(_Model(), [_batch(0, 8)], CPU, dense=True, overlap=torch.arange(8) < 2)


def test_duplicate_ids_raise_inside_evaluator_and_hook_is_removed(monkeypatch):
    monkeypatch.setattr(evaluation, "_IMAGES", 8)
    model = _Model()
    batch = _batch(0, 8)
    batch[2][0] = batch[2][1]
    with pytest.raises(ValueError, match="Missing or duplicate ImageNet"):
        score(model, [batch], CPU, dense=True, overlap=None)
    assert not model.extractor.head._forward_hooks
