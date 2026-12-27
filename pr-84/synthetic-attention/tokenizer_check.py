"""Check real tokenizer behavior on artificial boxes only. No checkpoints or sample data."""

import hashlib
import json
from pathlib import Path

import torch
from textaware.refcoco import Frame
from transformers import AutoTokenizer

from deferred import _reference

root = Path.home() / "softwhere/personal/hf/models--Qwen--Qwen3-1.7B/snapshots"
paths = sorted(p for p in root.iterdir() if (p / "tokenizer.json").is_file())
assert len(paths) == 1
tok = AutoTokenizer.from_pretrained(
    str(paths[0]), local_files_only=True, trust_remote_code=False
)
vocab = len(tok)
boxes = []
for size in [(80, 40), (199, 271), (480, 480), (450, 150)]:
    w, h = size
    frame = Frame(w, h)
    for row in range(4):
        for col in range(4):
            x1, y1 = (w * col) // 4, (h * row) // 4
            x2, y2 = (w * (col + 1)) // 4, (h * (row + 1)) // 4
            boxes.append(frame.encode([x1, y1, x2, y2]))
items = set()
lengths = []
for val in boxes:
    target = tok(val, add_special_tokens=False, return_tensors="pt")["input_ids"]
    assert torch.equal(_reference(tok, val, torch.device("cpu"), vocab), target)
    assert tok.decode(target[0].tolist(), skip_special_tokens=True) == val
    items.add(tuple(target[0].tolist()))
    lengths.append(target.size(1))
assert len(items) == len(set(boxes))
print(
    json.dumps(
        dict(
            synthetic_boxes=len(boxes),
            distinct_text=len(set(boxes)),
            distinct_sequences=len(items),
            minimum_tokens=min(lengths),
            maximum_tokens=max(lengths),
            round_trip=True,
            tokenizer_sha256=hashlib.sha256(
                (paths[0] / "tokenizer.json").read_bytes()
            ).hexdigest(),
        )
    )
)
