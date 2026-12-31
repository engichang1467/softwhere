"""Private RefCLEF input. Read native pixels without applying EXIF transposes."""

from __future__ import annotations

import gzip
from hashlib import sha256
from io import BytesIO
import json
from decimal import Decimal
from pathlib import Path
import re

from textaware.review_provider import _digest, _require, _unique


def foreground(row, side):
    from pycocotools import mask as coco

    item = row["masks"][side]
    w, h = row["size"]
    _require(set(item) == {"size", "counts"} and item["size"] == [h, w]
             and re.fullmatch("[0-o]+", item["counts"]), "invalid RLE")
    return coco.decode({"size": [h, w], "counts": item["counts"].encode("ascii")})


def decoded(row, bank):
    from PIL import Image

    off = row["offset"]
    buf = bank[off:off + row["length"]]
    _require(sha256(buf).hexdigest() == row["sha256"], "JPEG changed")
    with Image.open(BytesIO(buf), formats=["JPEG"]) as image:
        _require(list(image.size) == row["size"], "image geometry changed")
        pixels = image.convert("RGB").tobytes()
        _require(sha256(pixels).hexdigest() == row["rgb_sha256"], "stored pixels changed")
        return Image.frombytes("RGB", image.size, pixels)


def check_panel(rows, bank, count):
    import numpy as np

    _require(len(rows) == count, "panel size")
    off = 0
    for k in ("ticket", "sha256", "rgb_sha256"):
        _require(len({r[k] for r in rows}) == count, "duplicate identity")
    for row in rows:
        _require(set(row) == {"ticket", "sha256", "rgb_sha256", "offset", "length",
                              "masks", "expressions", "size"}, "unexpected metadata")
        w, h = row["size"]
        _require(type(w) is type(h) is int and 0 < min(w, h) <= max(w, h) <= 768
                 and type(row["offset"]) is type(row["length"]) is int
                 and off == row["offset"] and 0 < row["length"] <= 8 << 20
                 and re.fullmatch("[0-9a-f]{64}", row["ticket"]), "bad entry")
        decoded(row, bank)
        off += row["length"]
        _require(len(row["masks"]) == len(row["expressions"]) == 2, "incomplete pair")
        for side, item in enumerate(row["expressions"]):
            _require(set(item) == {"text", "box"} and type(item["text"]) is str
                     and item["text"].strip() and len(item["text"].encode()) <= 512
                     and all(type(v) is int for v in item["box"]), "invalid wording or geometry")
            mask = foreground(row, side)
            y, x = np.nonzero(mask)
            _require(mask.shape == (h, w) and x.size and mask.max() == 1 and
                     [x.min(), y.min(), x.max()+1, y.max()+1] == item["box"], "mask mismatch")
        a, b = (e["box"] for e in row["expressions"])
        _require(a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1],
                 "overlapping references")
    _require(off == len(bank), "bank length")


class Panel:
    def __init__(self, folder: Path):
        buf = (folder / "panel.json.gz").read_bytes()
        self.pin = sha256(buf).hexdigest()
        _require(self.pin == (folder / "expected.sha").read_text().strip(), "wrong catalog")
        data = json.loads(gzip.decompress(buf), object_pairs_hook=_unique)
        _require(set(data) == {"queue", "masks", "schema", "rows"}
                 and data["schema"] == "blind-review-web-v1", "wrong panel format")
        self.rows = data["rows"]
        self.bank = (folder / "photos.bin").read_bytes()
        check_panel(self.rows, self.bank, 3888)
        self.ids = tuple(_digest([r["ticket"], j]) for r in self.rows for j in range(2))
        _require(len(set(self.ids)) == len(self.ids), "duplicate slots")

    def image(self, i, *, marked=False):
        from PIL import ImageDraw

        row = self.rows[i // 2]
        image = decoded(row, self.bank)
        if marked:
            x, y, right, bottom = row["expressions"][i % 2]["box"]
            ImageDraw.Draw(image).rectangle((x, y, right-1, bottom-1),
                                             outline=(255, 0, 255), width=2)
        out = BytesIO()
        image.save(out, "PNG", compress_level=2)
        return out.getvalue()


def flags(description, location, near):
    probs = sorted(description["probabilities"].values(), reverse=True)
    return {"nonunique": location["choice"] != "unique",
            "low_confidence": description["confidence"] < 0.80,
            "low_margin": Decimal(str(probs[0])) - Decimal(str(probs[1])) < Decimal("0.25"), "close_pair": near}


def routing(panel, answers):
    result = {}
    for j, row in enumerate(panel.rows):
        i = j * 2
        a, b = (answers[k, "luna", "locate"] for k in (i, i + 1))
        near = (a["choice"] == b["choice"] == "unique" and
                10_000 * ((a["x"] - b["x"])**2 + (a["y"] - b["y"])**2) <=
                9 * sum(t*t for t in row["size"]))
        for k, loc in ((i, a), (i+1, b)):
            result[k] = flags(answers[k, "luna", "describe"], loc, near)
    return result


def outcome(row, side, description, location, verified):
    placement = "no_point"
    if location["choice"] == "unique":
        x, y = location["x"], location["y"]
        w, h = row["size"]
        _require(type(x) is type(y) is int and 0 <= x < w and 0 <= y < h, "invalid point")
        placement = ("own" if foreground(row, side)[y, x] else
                     "companion" if foreground(row, 1-side)[y, x] else "neither")
    return placement, (placement == "own" and verified["choice"] == "accept"
                       and description["choice"] != "tie")
