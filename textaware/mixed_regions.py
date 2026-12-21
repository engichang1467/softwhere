"""Conditional Stage 2 input stream. No targets or geometry reach the model.

Use one item per rank and MixedRegions.indices(0) as the DataLoader sampler.
Each fourth global microbatch contains both questions for each of two shuffled
fit images. Rebuild the same stream and skip completed microsteps on resume.
All arms validate question spans. LA drops the selector fields in the trainer.
For a swapped selector, pool its three fields together with labels=None.
Recipient labels are indexed in a different prompt and must never mask it.
"""
from __future__ import annotations

from copy import copy
import hashlib
import json
from pathlib import Path
import random
import re

from PIL import Image
import torch

from .caption_overlap import CAPTION_SHA256, VALID
from .data import AlignmentDataset
from .localized import fingerprint, validate_pair
from .region_pairs import _source, _STEM


_WIDTH = 128
_WORLD = 4
# In freezer order, using tools/freeze_textaware_development.py::_write.
# origin=fit alone is insufficient because development can take fit-origin rows.
_FIT = (
    (117, "7a37ec945b5cf779355ec4868cc6a1dd0ba15b58eabc2e6e6a277aa71c380b71"),
    (115, "4585350e543bdc35c11a804410d2ccc335beda23e3f736a07910ff2a34a0d11b"),
)
_TEXT = ("input_ids", "attention_mask", "question_mask")
_EXTRA = {"selector_" + k for k in _TEXT}


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _root(path):
    _check(isinstance(path, (str, Path)) and str(path).strip(), "Missing data directory")
    path = Path(path)
    _check(path.is_dir() and not path.is_symlink(), "Unsafe data directory")
    return path


def _pairs(rows, root):
    _check(rows and _FIT and len(rows) == sum(n for n, _ in _FIT), "Expected all frozen fit pairs")
    start = 0
    for n, expected in _FIT:
        digest = hashlib.sha256()
        for row in rows[start:start+n]:
            digest.update((json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n").encode())
        _check(digest.hexdigest() == expected, "Changed fit panel or order")
        start += n

    seen, photos = set(), set()
    conversations = []
    for row in rows:
        name = row["id"]
        _check(row["origin"] == "fit" and row["visual_checks"] == 2
               and row["reviewed"] is False and row["fresh"] is False
               and _STEM.fullmatch(name) and row["image"] == f"images/training/{name}.jpg"
               and name not in seen and row["sha256"] not in photos, "Invalid or repeated fit row")
        seen.add(name)
        photos.add(row["sha256"])
        pair = row["questions"]
        validate_pair(pair)
        _check(pair[0]["answer"] != pair[1]["answer"], "Same answer for both questions")
        path = _source(root, "images", "training", name + ".jpg")
        with Image.open(path) as photo:
            _check(fingerprint(photo) == row["sha256"], "Fit image changed")
        for q in pair:
            conversations.append(dict(image=row["image"], conversations=[
                dict(value="<image>\n" + q["question"]), dict(value=q["answer"]),
            ]))
    return conversations


def _batches(n, seed):
    """Shuffle full passes. An odd leftover must not repeat at the next boundary."""
    rng = random.Random(seed)
    pending = None
    while True:
        order = list(range(n))
        rng.shuffle(order)
        if n > 1 and pending == order[0]:
            j = rng.randrange(1, n)
            order[0], order[j] = order[j], order[0]
        for i in order:
            if pending is None:
                pending = i
                continue
            batch = [(pending, 0), (pending, 1), (i, 0), (i, 1)]
            rng.shuffle(batch)
            yield batch
            pending = None


def _check_prompt(prompt, marker):
    ids, attention, question = (prompt[k] for k in _TEXT)
    _check(ids.ndim == 1 and 0 < len(ids) <= _WIDTH and attention.shape == ids.shape == question.shape
           and attention.eq(1).all() and question.dtype == torch.bool and question.any()
           and ids.eq(marker).sum() == 1 and not ids[question].eq(marker).any(),
           "Invalid selector prompt")


class MixedRegions(torch.utils.data.Dataset):
    """Keep native caption indices. Local keys are (fit row number, question number)."""

    def __init__(self, captions: AlignmentDataset, rows, root, *, seed, rank, world_size, swap=False):
        from .evaluate import prompt_inputs

        _check(type(world_size) is int and world_size == _WORLD and type(rank) is int
               and 0 <= rank < _WORLD and type(seed) is int and 0 <= seed < 2**63
               and type(swap) is bool, "Invalid four-rank plan")
        _check(isinstance(captions, AlignmentDataset) and len(captions) == VALID
               and captions.max_seq_len == _WIDTH + 1, "Expected complete fixed-width caption set")
        self._caption_root = _root(captions.data_dir)
        with _source(self._caption_root, "blip_laion_cc_sbu_558k.json").open("rb") as f:
            _check(hashlib.file_digest(f, "sha256").hexdigest() == CAPTION_SHA256,
                   "Caption manifest changed")
        processor = captions.processor
        tok = processor.tokenizer
        self.marker = tok.convert_tokens_to_ids("<image>")
        _check(processor.question_aware is True, "All arms require question-aware preprocessing")
        _check(processor.lookwhere_transform is not None and processor.chat_options == {"enable_thinking": False}
               and tok.is_fast and tok.chat_template and tok.pad_token_id is not None
               and self.marker in tok.all_special_ids and self.marker not in (tok.pad_token_id, tok.unk_token_id),
               "Expected registered visual marker, Qwen chat and LookWhere transform")
        self.seed, self.rank, self.swap = seed, rank, swap
        self.captions = captions
        # Reuse the native chat, crop, answer span and offsets. Only the record
        # source changes. The original AlignmentDataset is never modified.
        self._regions = copy(captions)
        self._regions.data_dir = _root(root)
        self._regions.dataset = _pairs(list(rows), self._regions.data_dir)
        prompts = []
        for record in self._regions.dataset:
            question = record["conversations"][0]["value"].removeprefix("<image>\n")
            prompt = prompt_inputs(tok, processor.chat_options, question, "cpu")
            prompt = {k: prompt[k][0] for k in _TEXT}
            _check_prompt(prompt, self.marker)
            prompts.append(prompt)
        # A spawned worker otherwise needs a separate shared storage handle
        # for every field of every prompt (1,392 handles per worker).
        sizes = [len(p["input_ids"]) for p in prompts]
        self._prompts = {k: torch.cat([p[k] for p in prompts]).split(sizes) for k in _TEXT}

    def __len__(self):
        return len(self.captions)

    def indices(self, epoch: int) -> list[int | tuple[int, int]]:
        from .train import epoch_indices

        _check(type(epoch) is int and epoch == 0, "Only epoch zero is registered")
        # Match the pilot's drop of the final incomplete global microbatch.
        plan = epoch_indices(len(self), epoch, self.rank, _WORLD, self.seed)[:len(self) // _WORLD]
        batches = _batches(len(self._regions) // 2, self.seed)
        for i in range(3, len(plan), 4):
            plan[i] = next(batches)[self.rank]
        return plan

    def __getitem__(self, key):
        pair = isinstance(key, tuple)
        if pair:
            _check(len(key) == 2 and all(type(x) is int for x in key)
                   and 0 <= key[0] < len(self._regions) // 2 and key[1] in (0, 1), "Invalid pair key")
            index = 2 * key[0] + key[1]
            _source(self._regions.data_dir, *self._regions.dataset[index]["image"].split("/"))
            item = self._regions[index]
        else:
            _check(type(key) is int and 0 <= key < len(self), "Invalid caption key")
            name = self.captions.dataset[key]["image"]
            _check(isinstance(name, str) and re.fullmatch(r"[0-9]+/[0-9]+\.jpg", name),
                   "Unsafe caption image path")
            _source(self._caption_root, *name.split("/"))
            item = self.captions[key]

        ids, labels, attention = (item[k] for k in ("input_ids", "labels", "attention_mask"))
        _check(ids.ndim == 1 and 1 < len(ids) <= _WIDTH and labels.shape == ids.shape == attention.shape
               and attention.eq(1).all() and ids.eq(self.marker).sum() == 1
               and item["pixel_values"].shape == (3, 518, 518), "Invalid or overlong alignment item")
        n = int(labels.eq(-100).sum())
        _check(0 < n < len(ids) and labels[:n].eq(-100).all() and torch.equal(labels[n:], ids[n:])
               and ids[:n].eq(self.marker).any(), "Invalid answer span")
        _check(item["question_mask"].shape == ids.shape and not item["question_mask"][n:].any(),
               "Answer in question mask")
        prompt = {k: item[k][:n] for k in _TEXT}
        _check_prompt(prompt, self.marker)
        if pair:
            _check(all(torch.equal(prompt[k], self._prompts[k][index]) for k in _TEXT),
                   "Training and offline prompts disagree")
            if self.swap:
                prompt = {k: self._prompts[k][index ^ 1] for k in _TEXT}
        # Slice off the entire answer (including its length) before collation.
        item.update({"selector_" + k: v.clone() for k, v in prompt.items()})
        return item


def collate_mixed(items, *, pad_token_id, length):
    """Right-pad recipient and prompt-only selector sequences independently."""
    from .train import _fixed_collate

    _check(items and type(length) is int and 0 < length <= _WIDTH, "Invalid fixed width or empty batch")
    for item in items:
        extras = {k for k in item if k.startswith("selector_")}
        _check("question_mask" in item and extras == _EXTRA, "Inconsistent selector fields")
    batch = _fixed_collate(items, pad_token_id=pad_token_id, length=length)
    for item in items:
        ids, mask, question = (item["selector_" + k] for k in _TEXT)
        _check(ids.ndim == 1 and 0 < len(ids) <= length and mask.shape == ids.shape == question.shape
               and mask.eq(1).all() and question.dtype == torch.bool and question.any(),
               "Misaligned or overlong selector prompt")
    for key in sorted(_EXTRA):
        fill = pad_token_id if key == "selector_input_ids" else 0
        batch[key] = torch.stack([torch.nn.functional.pad(item[key], (0, length - len(item[key])),
                                                          value=fill) for item in items])
    return batch
