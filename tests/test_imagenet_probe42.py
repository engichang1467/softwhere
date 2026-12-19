"""Synthetic CPU tests of transport pairing, clean row selection and rank agreement."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from threading import Barrier
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn
import torch.nn.functional as F

from lookwhere import imagenet_probe42 as probe42


def test_pinned_indices_and_next_five_per_class(tmp_path, monkeypatch):
    part = probe42.partitions
    monkeypatch.setattr(part.packed, "COUNTS", {"train": 64, "val": 2})
    monkeypatch.setattr(part.packed, "CLASSES", 2)
    monkeypatch.setattr(part, "_PR40_PREFIX", 12)
    order = torch.randperm(64, generator=torch.Generator().manual_seed(42)).tolist()
    train = [None] * 64
    for i, row in enumerate(order):
        train[row] = (i % 2, i)
    train[order[13]] = train[order[1]]  # Duplicate of an early exposure.
    train[order[20]] = train[order[18]]  # Both copies must be excluded.
    splits = {}
    for split, rows in (("train", train), ("val", [(1, 17), (0, 200)])):
        raw = b"".join(part.packed.RECORD.pack(0, i, 1, label, sha256(bytes([value])).digest())
                       for i, (label, value) in enumerate(rows))
        (tmp_path / f"{split}.idx").write_bytes(raw)
        splits[split] = dict(images=len(rows), classes=2, sha256=sha256(raw).hexdigest())
    (tmp_path / "manifest.json").write_text(json.dumps({"splits": splits}))
    monkeypatch.setattr(part, "_PINS", {s: entry["sha256"] for s, entry in splits.items()})

    expected = []
    for label in (0, 1):
        eligible = [order[i] for i in range(12, 64) if i % 2 == label and i not in (13, 17, 18, 20)]
        expected.extend((row, label) for row in eligible[10:15])
    state = torch.random.get_rng_state()
    assert probe42._rows(tmp_path).tolist() == [list(pair) for pair in sorted(expected)]
    assert torch.equal(state, torch.random.get_rng_state())
    monkeypatch.setattr(part, "_PR40_PREFIX", 40)
    with pytest.raises(ValueError, match="Insufficient unseen"):
        probe42._rows(tmp_path)
    (tmp_path / "val.idx").write_bytes(bytes(len(raw)))
    with pytest.raises(ValueError, match="index hash"):
        probe42._rows(tmp_path)


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.selector = nn.Identity().eval()
        self.extractor = nn.Module()
        self.extractor.head = nn.Identity()
        self.calls = 0

    def selector_prefix(self, inputs):
        assert not self.training and not torch.is_grad_enabled()
        assert inputs.shape == (8, 2) and inputs.dtype == torch.float32
        self.calls += 1
        return inputs

    def dense_cls(self, inputs, prefix):
        assert torch.equal(inputs, prefix)
        return F.pad(inputs, (0, 998), value=-8.)


@pytest.mark.parametrize("broken", [None, "loader", "duplicate"])
def test_same_checkpoint_across_four_ranks_and_empty_tail(monkeypatch, tmp_path, broken):
    barrier, parts, reads = Barrier(4, timeout=20), [], []

    def reduce_sum(value):
        parts.append(value)
        barrier.wait()
        total = torch.stack(parts).sum(0)
        if barrier.wait() == 0:
            parts.clear()
        barrier.wait()
        return total

    class Source:
        digest = probe42.partitions._PINS["train"]

        def __init__(self, root, split, seed):
            assert root == tmp_path and split == "train" and seed == 42

        def __getitem__(self, row):
            assert self.transform == "val"
            if broken == "loader" and row == 8:
                raise OSError("private payload detail")
            reads.append(row)
            # Every fifth sample rounds to a tie in BF16. Class zero wins ties.
            return torch.tensor([1., 1.001 if row % 5 == 0 else 1.5]), 1, row

    rows = torch.stack((torch.arange(5000), torch.ones(5000)), dim=1)
    if broken == "duplicate":
        rows[1] = rows[0]
    monkeypatch.setattr(probe42, "_rows", lambda root: rows)
    monkeypatch.setattr(probe42, "_SHAPE", (2,))
    monkeypatch.setattr(probe42, "ImageNetDataset", Source)
    monkeypatch.setattr(probe42, "_transform", lambda s: s)
    monkeypatch.setattr(probe42, "all_reduce_sum", reduce_sum)
    models = [_Model() for _ in range(4)]

    def run(rank):
        ctx = SimpleNamespace(rank=rank, world_size=4, device=torch.device("cpu"))
        if broken == "duplicate":
            with pytest.raises(ValueError, match="duplicate global probe IDs"):
                probe42.probe(models[rank], tmp_path, ctx)
            return
        if broken == "loader":
            with pytest.raises(RuntimeError, match="probe .* failed") as err:
                probe42.probe(models[rank], tmp_path, ctx)
            assert "private" not in str(err.value)
            return
        return probe42.probe(models[rank], tmp_path, ctx)

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(run, range(4)))
    assert all(m.training and not m.selector.training and m.extractor.training for m in models)
    if broken:
        return
    assert all(m.calls == 2 * 157 for m in models)
    assert sorted(reads) == list(range(5000))
    assert all(r == results[0] for r in results)
    result = results[0]
    assert all(type(v) is float for v in result.values())
    assert result["images"] == 5000 and result["fp32_top1_pct"] == 100 and result["bf16_top1_pct"] == 80
    assert result["top1_low_pp"] < -20 < result["top1_high_pp"]
    for key, rounded in (("fp32_ce", 1.001), ("bf16_ce", 1.)):
        logits = torch.full((2, 1000), -8.)
        logits[:, :2] = torch.tensor([[1., rounded], [1., 1.5]])
        ce = F.cross_entropy(logits, torch.ones(2, dtype=torch.long), reduction="none")
        assert result[key] == pytest.approx(float(.2 * ce[0] + .8 * ce[1]))


def test_paired_interval_and_rejection_of_incomplete_or_nonfinite_scores():
    fp = [1, 0, 0, 1, 1, 1, 0]
    bf = [0, 1, 0, 1, 0, 0, 0]
    records = torch.tensor([[1., x, .4, y, .6] for x, y in zip(fp, bf, strict=True)])
    metrics = probe42._summary(records)
    ids = np.random.default_rng(42).choice(len(fp), size=(20_000, len(fp)))
    paired = 100 * (np.asarray(bf)[ids] - np.asarray(fp)[ids]).mean(axis=1)
    expected = np.percentile(paired, [2.5, 97.5])
    assert [metrics["top1_low_pp"], metrics["top1_high_pp"]] == pytest.approx(expected)
    for col, value in ((0, 0), (0, 2), (4, torch.nan)):
        bad = records.clone()
        bad[0, col] = value
        with pytest.raises(ValueError, match="probe observations"):
            probe42._summary(bad)
