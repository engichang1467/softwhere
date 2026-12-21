"""Synthetic CPU records only. No service, assets, model or datasets on disk."""
from hashlib import sha256
from itertools import repeat

import pytest
import torch

from textaware import step_input as step


_NAMES = ("input_ids", "attention_mask", "pixel_values", "labels", "question_mask")
_PAD, _IMAGE = 10, 9


class Captions:
    max_seq_len = 129

    def __init__(self):
        self.seen = []
        self.pixels = torch.zeros(3, 518, 518)

    def __len__(self):
        return 33_137

    def __getitem__(self, index):
        self.seen.append(index)
        ids = torch.tensor([_IMAGE, 2, index + 20, 3, 4], dtype=torch.int64)
        return dict(input_ids=ids, attention_mask=torch.ones_like(ids), pixel_values=self.pixels,
                    labels=torch.tensor([-100, -100, -100, 3, 4]),
                    question_mask=torch.tensor([False, True, True, False, False]))


def _single(index=0, pixels=None):
    # Deliberately use a different key order to mimic an independent producer.
    if pixels is None:
        pixels = torch.zeros(1, 3, 518, 518)
    return dict(labels=torch.tensor([[-100, -100, -100, 3, 4] + [-100] * 123]),
                pixel_values=pixels, question_mask=torch.tensor([[False, True, True] + [False]*125]),
                attention_mask=torch.tensor([[1]*5 + [0]*123]),
                input_ids=torch.tensor([[_IMAGE, 2, index + 20, 3, 4] + [_PAD]*123]))


def test_lazy_native_b1_no_model_rng_change():
    pytest.importorskip("transformers")
    from textaware.train import _fixed_collate
    ds = Captions()
    order = tuple(reversed(range(64)))
    rng = torch.random.get_rng_state()
    stream = step.native_batches(ds, order, _PAD)
    assert not ds.seen
    batch = next(stream)
    assert ds.seen == [63]
    expected = _fixed_collate([Captions()[63]], pad_token_id=_PAD, length=128)
    assert tuple(batch) == tuple(expected) == _NAMES
    for name in _NAMES:
        torch.testing.assert_close(batch[name], expected[name], rtol=0, atol=0)
    assert [int(x["input_ids"][0, 2])-20 for x in stream] == list(order[1:])
    assert ds.seen == list(order) and torch.equal(rng, torch.random.get_rng_state())


@pytest.mark.parametrize("seed", [42, 43])
def test_global_microsteps_after_128(seed):
    pytest.importorskip("transformers")
    from textaware.train import epoch_indices
    n, offset = len(Captions()), 128 * 64
    global_order = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    expected = global_order[4*offset:4*(offset+64)].reshape(64, 4)
    schedules = [tuple(epoch_indices(n, 0, r, 4, seed)[offset:offset+64]) for r in range(4)]
    for width in (1, 2, 4, 8):
        by_rank = []
        for indices in schedules:
            singles = step.native_batches(Captions(), indices, _PAD)
            values = [b["input_ids"][:, 2].clone()-20 for b in step.group_batches(singles, width)]
            assert len(values) == 64 // width
            by_rank.append(torch.stack(values))
        observed = torch.stack(by_rank, dim=-1)
        assert torch.equal(observed, expected.reshape(-1, width, 4))


@pytest.mark.parametrize("width", [1, 2, 4, 8])
def test_grouping_is_bounded_and_closes_source(width, monkeypatch):
    # Neither grouping nor native input preparation needs the offline hash.
    monkeypatch.setattr(step, "sha256", lambda: pytest.fail("hashed the timed path"))
    calls, closed = [], []
    def source():
        try:
            for i in range(64):
                calls.append(i)
                row = _single(i)
                row["pixel_values"][0, 0, 0, 0] = i
                yield row
        finally:
            closed.append(True)
    stream = step.group_batches(source(), width)
    assert calls == []
    data = next(stream)
    assert calls == list(range(width)) and tuple(data) == _NAMES
    assert data["pixel_values"][:, 0, 0, 0].tolist() == calls
    assert data["input_ids"][:, 2].tolist() == [i+20 for i in calls]
    assert data["labels"].shape == data["attention_mask"].shape == data["question_mask"].shape == (width, 128)
    stream.close()
    assert closed == [True] and len(calls) == width


def test_grouping_owns_concatenations():
    row = _single()
    grouped = next(step.group_batches(repeat(row, 64), 4))
    assert all(grouped[k].data_ptr() != row[k].data_ptr() for k in _NAMES)
    singleton = next(step.group_batches(repeat(row, 64), 1))
    assert all(singleton[k].data_ptr() == row[k].data_ptr() for k in _NAMES)


@pytest.mark.parametrize("n", [0, 63, 65])
def test_wrong_count_even_when_caller_never_requests_eof(n):
    row = _single()
    grouped = step.group_batches(repeat(row, n), 8)
    with pytest.raises(ValueError):
        for _ in range(8):
            next(grouped)
    with pytest.raises(ValueError):
        step.input_sha256(repeat(row, n))


def test_invalid_width_and_nonsingle():
    row = _single()
    for width in (0, True, 2.0, 3, 16, -1):
        with pytest.raises(ValueError):
            next(step.group_batches([row], width))
    pair = {k: torch.cat([v, v]) for k, v in row.items()}
    with pytest.raises(ValueError):
        next(step.group_batches(repeat(pair, 64), 1))


def test_invalid_indices_and_width_guard():
    pytest.importorskip("transformers")
    ds = Captions()
    valid = tuple(range(64))
    for bad in ((), valid[:-1], (*valid, 64), (1,)*64, (True, *valid[1:]),
                (-1, *valid[1:]), (len(ds), *valid[1:])):
        with pytest.raises(ValueError):
            next(step.native_batches(ds, bad, _PAD))
    assert not ds.seen
    ds.max_seq_len = 128
    with pytest.raises(ValueError):
        next(step.native_batches(ds, valid, _PAD))


def test_identity_across_native_reordered_dicts_and_all_groupings():
    pytest.importorskip("transformers")
    ds = Captions()
    rows = [_single(i, ds.pixels.unsqueeze(0)) for i in range(64)]
    expected = sha256()
    for row in rows:
        for field in _NAMES:
            expected.update(row[field].numpy().tobytes())
    digest = expected.hexdigest()
    assert step.input_sha256(step.native_batches(ds, tuple(range(64)), _PAD)) == digest
    for width in (1, 2, 4, 8):
        assert step.input_sha256(step.group_batches(iter(rows), width), pad_token_id=_PAD,
                                 image_token_id=_IMAGE) == digest
    assert step.input_sha256(reversed(rows)) != digest
    rows[-1]["pixel_values"] = rows[-1]["pixel_values"].clone()
    rows[-1]["pixel_values"][0, 0, 0, 0] = -0.0
    assert step.input_sha256(rows) != digest  # Preserve the sign of zero.


@pytest.mark.parametrize("field", _NAMES)
def test_missing_misaligned_wrong_dtype(field):
    base = _single()
    t = base[field]
    for bad in ({k: v for k, v in base.items() if k != field},
                dict(base, **{field: t[..., :-1]}), dict(base, **{field: t.double()})):
        with pytest.raises(ValueError):
            step.input_sha256([bad])
        with pytest.raises(ValueError):
            next(step.group_batches([bad], 1))


@pytest.mark.parametrize("field,pos,value", [
    ("attention_mask", 0, 0), ("attention_mask", 6, 1), ("attention_mask", 127, 2),
    ("input_ids", 0, 5), ("input_ids", 2, 9), ("input_ids", 6, 3),
    ("labels", 3, 7), ("labels", 1, 2), ("labels", 4, -100),
    ("question_mask", 0, True), ("question_mask", 4, True),
    ("pixel_values", 0, float("nan")), ("pixel_values", 0, float("inf")),
])
def test_offline_content_validation(field, pos, value):
    row = _single()
    row[field].view(-1)[pos] = value
    with pytest.raises(ValueError):
        step.input_sha256(repeat(row, 64), pad_token_id=_PAD, image_token_id=_IMAGE)
