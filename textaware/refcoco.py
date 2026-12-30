"""Shared RefCOCO geometry, data identity and model inputs."""

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset

SIZE = 518
INSTRUCTION = "Locate the object. Return [x1,y1,x2,y2] from 000 to 999.\n"
FORMAT = dict(task="refcoco-unc-v1", codec="xyxy-999-v1", transform="letterbox518-v1",
              instruction=INSTRUCTION, sampler="image-pairs-v1")
SPLITS = ("fit", "engineering", "development", "val", "testA", "testB")


def digest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def iou(a, b):
    if a is None:
        return 0.
    def area(box):
        x, y, r, s = box
        return max(0, r-x) * max(0, s-y)
    overlap = area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))
    return overlap / (area(a) + area(b) - overlap)


@dataclass(frozen=True)
class Frame:
    width: int
    height: int

    @property
    def layout(self):
        scale = SIZE / max(self.width, self.height)
        w, h = max(1, round(self.width * scale)), max(1, round(self.height * scale))
        return w, h, (SIZE-w)//2, (SIZE-h)//2

    def project(self, box):
        w, h, dx, dy = self.layout
        x, y, r, b = box
        return (dx+x*w/self.width, dy+y*h/self.height, dx+r*w/self.width, dy+b*h/self.height)

    def encode(self, box):
        x, y, r, b = [round(v * 999/SIZE) for v in self.project(box)]
        x, y = min(x, 998), min(y, 998)
        return f"[{x:03},{y:03},{max(x+1, r):03},{max(y+1, b):03}]"

    def decode(self, text):
        return self.parse(text)[0]

    def parse(self, text):
        """Separate syntax errors from invalid geometry without relaxing the metric."""
        match = re.fullmatch(r"\[([0-9]{3}),([0-9]{3}),([0-9]{3}),([0-9]{3})\]", text.strip())
        if not match:
            return None, "syntax"
        left, top, right, bottom = map(int, match.groups())
        if left >= right or top >= bottom:
            return None, "nonpositive_extent"
        w, h, dx, dy = self.layout
        coords = [int(v)*SIZE/999 for v in match.groups()]
        box = [min(dim, max(0., (v-pad)*dim/side))
               for v, pad, dim, side in zip(coords, (dx, dy)*2, (self.width, self.height)*2, (w, h)*2)]
        if box[0] >= box[2] or box[1] >= box[3]:
            return None, "outside_image"
        return box, None

    def pixels(self, image):
        from torchvision.transforms.functional import normalize, to_tensor

        if image.size != (self.width, self.height):
            raise ValueError("Image dimensions changed")
        w, h, dx, dy = self.layout
        canvas = Image.new("RGB", (SIZE, SIZE), (124, 116, 104))
        canvas.paste(image.convert("RGB").resize((w, h), Image.Resampling.BICUBIC), (dx, dy))
        return normalize(to_tensor(canvas), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


def load_manifest(root, split):
    root = Path(root)
    audit = json.loads((root / "audit.json").read_text())
    if split not in SPLITS or split not in audit["splits"] or audit["format"] != FORMAT:
        raise ValueError("Incompatible RefCOCO split or format")
    path = root / f"{split}.jsonl"
    if digest(path) != audit["splits"][split]["sha256"]:
        raise ValueError("RefCOCO manifest changed")
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def pixels(root, row):
    path = Path(root) / row["image"]
    if digest(path) != row["sha256"]:
        raise ValueError("RefCOCO image changed")
    with Image.open(path) as image:
        return Frame(*row["size"]).pixels(image)


class Images(Dataset):
    """One row per photo, with all expressions and pair indices grouped underneath."""
    def __init__(self, root, split="fit"):
        self.root = Path(root)
        self.rows = load_manifest(root, split)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return pixels(self.root, self.rows[index])


def prompt(processor, expression, *, visual=True, answer=None):
    """Use the exact same recipient prompt in training, generation and replay."""
    tok = processor.tokenizer
    content = ("<image>\n" if visual else "") + INSTRUCTION + expression
    messages = [{"role": "user", "content": content}]
    prefix = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **processor.chat_options)
    if prefix.count(content) != 1 or not expression.strip():
        raise ValueError("Ambiguous expression span")
    start = prefix.index(content) + len(content) - len(expression)
    encoded = tok(prefix, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoded["input_ids"]
    mask = [start <= a < b <= start+len(expression) and bool(prefix[a:b].strip())
            for a, b in encoded["offset_mapping"]]
    if (not any(mask) or ids.count(tok.convert_tokens_to_ids("<image>")) != int(visual)
            or any(t in tok.all_special_ids for t, used in zip(ids, mask) if used)):
        raise ValueError("Invalid RefCOCO expression tokens")
    result = {}
    if answer is not None:
        messages.append({"role": "assistant", "content": answer})
        full = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=False, **processor.chat_options)
        full_ids = tok(full, add_special_tokens=False)["input_ids"]
        target = tok(answer, add_special_tokens=False)["input_ids"]
        if not target or full_ids[:len(ids)+len(target)] != ids + target:
            raise ValueError("Inconsistent answer boundary")
        if len(full_ids) - len(ids) > 24:
            raise ValueError("RefCOCO answer exceeds the 24-token generation budget")
        result["labels"] = torch.tensor([-100]*len(ids) + full_ids[len(ids):])
        mask += [False]*(len(full_ids)-len(ids))
        ids = full_ids
    return dict(input_ids=torch.tensor(ids), attention_mask=torch.ones(len(ids), dtype=torch.long),
                question_mask=torch.tensor(mask), **result)


class Alignment(Dataset):
    def __init__(self, processor, root, length, arm=None, split="fit"):
        self.images = Images(root, split)
        self.processor, self.length, self.arm = processor, length, arm
        self.indices = []
        for i, row in enumerate(self.images.rows):
            if arm:
                for a, b in row["pairs"]:
                    self.indices.extend(((i, a, b), (i, b, a)))
            else:
                self.indices.extend((i, j, None) for j in range(len(row["expressions"])))
        if not self.indices:
            raise ValueError("No eligible RefCOCO examples")

    def __len__(self):
        return len(self.indices)

    def tokens(self, index):
        i, recipient, donor = self.indices[index]
        row = self.images.rows[i]
        ref = row["expressions"][recipient]
        item = prompt(self.processor, ref["text"], answer=Frame(*row["size"]).encode(ref["box"]))
        if self.arm == "X":
            other = prompt(self.processor, row["expressions"][donor]["text"])
            item.update({"selector_"+k: v for k, v in other.items()})
        if any(len(value) > self.length for value in item.values()):
            raise ValueError("RefCOCO prompt or answer exceeds --max-seq-len")
        return item

    def __getitem__(self, index):
        return dict(**self.tokens(index), pixel_values=self.images[self.indices[index][0]])
