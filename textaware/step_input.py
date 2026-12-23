"""Caption-only CPU inputs for one matched optimizer update.

For each rank take epoch_indices(len(dataset), 0, rank, 4, seed)[8192:8256].
Group *after* sharding. Local row j of group g belongs to baseline global
microstep g * batch_size + j, so each group covers exactly the corresponding
consecutive global microsteps. Use 64 // batch_size accumulation steps.
Call input_sha256 only on an untimed pass or on retained CPU batches.
"""
from __future__ import annotations

from collections.abc import Iterable, Iterator
from functools import partial
from hashlib import sha256
from itertools import islice
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch.utils.data import DataLoader

if TYPE_CHECKING:
    from .data import AlignmentDataset


Batch = dict[str, torch.Tensor]
_ROWS = 64
_WIDTHS = (1, 2, 4, 8)
_LENGTH = 128
# Use the native dictionary order for transfers regardless of the source.
_FIELDS = {
    "input_ids": (torch.int64, (_LENGTH,)),
    "attention_mask": (torch.int64, (_LENGTH,)),
    "pixel_values": (torch.float32, (3, 518, 518)),
    "labels": (torch.int64, (_LENGTH,)),
    "question_mask": (torch.bool, (_LENGTH,)),
}


def _require(valid, message):
    if not valid:
        raise ValueError(message)


def _token(value):
    return type(value) is int and 0 <= value < 2**63


def _shape(batch: Batch) -> int:
    """Metadata only. Never read tensor values on the timed path."""
    _require(isinstance(batch, dict) and batch.keys() == _FIELDS.keys(), "Unexpected caption fields")
    ids = batch["input_ids"]
    _require(isinstance(ids, torch.Tensor) and ids.ndim == 2 and ids.size(0) in _WIDTHS,
             "Unexpected CPU batch width")
    n = ids.size(0)
    for name, (dtype, shape) in _FIELDS.items():
        t = batch[name]
        _require(isinstance(t, torch.Tensor) and t.device.type == "cpu" and t.dtype == dtype
                 and t.layout == torch.strided and t.shape == (n, *shape) and not t.requires_grad,
                 "Invalid caption tensor")
    return n


def native_batches(dataset: AlignmentDataset, indices: tuple[int, ...],
                   pad_token_id: int) -> Iterator[Batch]:
    """Lazily read one rank's 64 native B1 records in the supplied order."""
    from .train import _fixed_collate

    _require(isinstance(indices, (tuple, list)) and len(indices) == _ROWS
             and all(type(i) is int and 0 <= i < len(dataset) for i in indices)
             and len(set(indices)) == _ROWS, "Expected 64 distinct in-range caption positions")
    _require(_token(pad_token_id) and dataset.max_seq_len == _LENGTH + 1,
             "Require a pad token and a one-token overflow guard")
    # Even with zero workers, iter(DataLoader) draws a base seed. Keep the
    # model RNG independent of the choice of native, resident or Ray inputs.
    loader = DataLoader(dataset, sampler=tuple(indices), batch_size=1, num_workers=0,
                        pin_memory=False, generator=torch.Generator(device="cpu").manual_seed(0),
                        collate_fn=partial(_fixed_collate, pad_token_id=pad_token_id, length=_LENGTH))
    for batch in loader:
        _require(_shape(batch) == 1, "Expected a single native caption")
        yield batch


def group_batches(singles: Iterable[Batch], batch_size: int) -> Iterator[Batch]:
    """Concatenate bounded runs of fixed singles, rejecting short and long streams.

    Pass size one for identical transfer field order without tensor copies.
    A closable source such as a Ray stream is closed on early termination.
    """
    _require(type(batch_size) is int and batch_size in _WIDTHS, "Expected B1, B2, B4 or B8")
    source = iter(singles)
    try:
        for start in range(0, _ROWS, batch_size):
            chunk = list(islice(source, batch_size))
            _require(len(chunk) == batch_size and all(_shape(b) == 1 for b in chunk),
                     "Incomplete update or non-single input")
            if start + batch_size == _ROWS:
                # Check before yielding, even when the trainer calls next()
                # exactly 64 // batch_size times and never requests EOF.
                sentinel = object()
                _require(next(source, sentinel) is sentinel, "Excess caption batches")
            if batch_size == 1:
                batch = {k: chunk[0][k] for k in _FIELDS}
            else:
                batch = {k: torch.cat([b[k] for b in chunk], dim=0) for k in _FIELDS}
            del chunk
            yield batch
    finally:
        close = getattr(source, "close", None)
        if close is not None:
            close()


def _validate(arrays, pad, marker):
    ids, attention, pixels, labels, question = arrays
    used = attention == 1
    answer = labels != -100
    _require((ids >= 0).all() and (used | (attention == 0)).all() and used[:, 0].all()
             and not (used[:, 1:] & ~used[:, :-1]).any(), "Invalid text or attention")
    _require(answer.any(axis=1).all() and not (answer & ~used).any()
             and not (answer[:, :-1] & used[:, 1:] & ~answer[:, 1:]).any()
             and (labels[answer] == ids[answer]).all(), "Invalid answer span")
    _require((question.view(np.uint8) <= 1).all() and question.any(axis=1).all()
             and not (question & (~used | answer)).any(), "Invalid question span")
    if not used.all():
        padding = ids[~used]
        if pad is None:
            pad = int(padding[0])
        _require((padding == pad).all(), "Incorrect token padding")
    if marker is not None:
        media = ids == marker
        _require(marker != pad and (media.sum(axis=1) == 1).all()
                 and not (media & (answer | question | ~used)).any(), "Invalid image marker")
    _require(np.isfinite(pixels).all(), "Nonfinite input pixels")
    return pad


def input_sha256(batches: Iterable[Batch], *, pad_token_id: int | None = None,
                 image_token_id: int | None = None) -> str:
    """Validate and hash exactly 64 CPU rows in order, independent of grouping.

    Hash the unmodified bytes of each row in _FIELDS order, C-contiguous
    little-endian. The shape/dtype contract fixes field boundaries. Only the
    resulting hexadecimal digest escapes. Provide the tokenizer's two IDs to
    additionally authenticate the expected pad value and visual marker.
    """
    _require((pad_token_id is None or _token(pad_token_id))
             and (image_token_id is None or _token(image_token_id)), "Invalid token identifier")
    digest = sha256()
    total = 0
    for batch in batches:
        n = _shape(batch)
        total += n
        _require(total <= _ROWS, "Excess caption rows")
        arrays = [batch[k].contiguous().numpy() for k in _FIELDS]
        pad_token_id = _validate(arrays, pad_token_id, image_token_id)
        if not np.little_endian:
            arrays = [a.byteswap() for a in arrays]
        for i in range(n):
            for a in arrays:
                # Feed buffers directly. Avoid Python pixel iteration, clones
                # and per-batch serialization or a second 64-row allocation.
                digest.update(a[i])
    _require(total == _ROWS, "Incomplete caption update")
    return digest.hexdigest()
