"""Deterministic training-only development drafts in the native 518-pixel crop.

The target is the complete 4-connected patch-mode component. Pixel tests
screen the visibility and color of that component, never change its sites.
A connected semantic region can still contain multiple instances. These
machine-generated pairs have no human review or freshness attestation.

For color, vote only inside the dominant mask in >=75% pure target
patches, after two pixels of erosion. Unclassified pixels count against
the 60% agreement required with the median RGB label. For relations,
use two directions from a common third anchor. All foreground votes
within nine cells of the anchor boundary must agree in each direction.
Only the selected pair is written. Equal-size ties use category order.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path
import re

import numpy as np
from PIL import Image
from scipy import ndimage
from torchvision.transforms import InterpolationMode, functional as TV

from softwhere_experiment_utils import DEFAULT_HIGH_RES as SIZE, PATCH_SIZE as PATCH
from transfer_data import _patch_modes
from .localized import fingerprint, validate_pair

GRID = SIZE // PATCH
_STEM = re.compile(r"ADE_train_[0-9]{8}")
# Positive vocabulary only. Never interpolate arbitrary annotation text.
_NOUNS = frozenset("""
tree bed cabinet door table plant curtain chair car painting sofa shelf house mirror rug
armchair fence desk wardrobe lamp bathtub railing cushion column signboard sink skyscraper
fireplace refrigerator bridge bookcase toilet flower book bench countertop stove palm
computer boat bus towel truck tower chandelier awning streetlight television airplane
ottoman bottle poster van ship fountain washer stool barrel basket tent bag cradle oven
ball microwave bicycle dishwasher blanket sculpture sconce vase fan pier plate monitor
radiator clock flag window pillow
""".split()) | {"chest of drawers", "pool table", "coffee table", "kitchen island",
                 "swivel chair", "arcade machine", "swimming pool", "traffic light", "bulletin board", "trash can"}
_ALIASES = {"windowpane": "window", "television receiver": "television", "ashcan": "trash can"}
_BACKDROP = {"wall", "floor", "ceiling", "sky", "road", "grass", "earth", "ground",
             "field", "water", "sand", "sea", "sidewalk"}
_COLORS = ("", "black", "gray", "white", "red", "orange", "yellow", "green", "blue", "purple")


@dataclass(frozen=True)
class _Region:
    cls: int
    noun: str
    sites: list[int]
    interior: np.ndarray  # Flat pixel indices, kept in memory only.


def _crop(im, interpolation):
    return np.asarray(TV.center_crop(TV.resize(im, SIZE, interpolation=interpolation), SIZE))


def _regions(raw, modes, names):
    """Retain a single dominant visible object per unambiguous category."""
    boxes = ndimage.find_objects(raw, max_label=150)
    visible = {i: _ALIASES.get(names.get(i), names.get(i))
               for i, box in enumerate(boxes, 1) if box is not None and i in names}
    for cls, noun in visible.items():
        if noun not in _NOUNS or any(cls != j and noun in other for j, other in visible.items()):
            continue
        selected = modes == cls
        sites = np.flatnonzero(selected)
        if not 3 <= sites.size <= 144 or ndimage.label(selected)[1] != 1:
            continue
        box = boxes[cls - 1]
        parts, _ = ndimage.label(raw[box] == cls, structure=np.ones((3, 3), dtype=bool))
        areas = np.bincount(parts.ravel())[1:]
        largest = int(areas.argmax())
        if 10 * areas[largest] < 9 * areas.sum() or 2 * (areas.sum() - areas[largest]) >= PATCH**2:
            continue
        solid = parts == largest + 1
        y0, x0 = (axis.start for axis in box)
        y, x = np.nonzero(solid)
        counts = np.bincount(((y + y0) // PATCH) * GRID + (x + x0) // PATCH, minlength=GRID**2)
        pure = selected.ravel() & (4 * counts >= 3 * PATCH**2)
        if pure.sum() < 2 or not counts[sites].all():
            continue
        # A two-pixel boundary is unreliable under RGB bicubic interpolation.
        inside = ndimage.minimum_filter(solid, size=5, mode="constant", cval=0)
        y, x = np.nonzero(inside)
        y, x = y + y0, x + x0
        pixels = (y * SIZE + x)[pure[(y // PATCH) * GRID + x // PATCH]]
        if pixels.size >= PATCH**2:
            yield _Region(cls, noun, sites.tolist(), pixels)


def _palette(rgb):
    """RGB in [0,255]. Abstain between neutral lightness and hue bands."""
    rgb = rgb.astype(np.float32, copy=False)
    r, g, b = rgb.T
    hi, lo = rgb.max(axis=1), rgb.min(axis=1)
    delta = hi - lo
    sat = delta / np.maximum(hi, 1)
    light = (hi + lo) / 2
    d = np.maximum(delta, 1)
    hue = 60 * np.where(hi == r, (g - b) / d, np.where(hi == g, 2 + (b - r) / d, 4 + (r - g) / d)) % 360
    chromatic = (hi >= 85) & (delta >= 38) & (sat >= .36)
    return np.select([
        (hi <= 58) & (delta <= 18),
        (delta <= 24) & (sat <= .23) & (light >= 68) & (light <= 180),
        (delta <= 25) & (light >= 195),
        chromatic & ((hue <= 11) | (hue >= 350)),
        chromatic & (hue >= 18) & (hue <= 35) & (hi >= 155),
        chromatic & (hue >= 44) & (hue <= 64) & (hi >= 150),
        chromatic & (hue >= 78) & (hue <= 155),
        chromatic & (hue >= 200) & (hue <= 250),
        chromatic & (hue >= 265) & (hue <= 285),
    ], np.arange(1, len(_COLORS), dtype=np.uint8), default=0)


def _color(rgb):
    median = _palette(np.median(rgb, axis=0, keepdims=True))[0]
    if median and 5 * np.count_nonzero(_palette(rgb) == median) >= 3 * len(rgb):
        return _COLORS[median]
    return None


def _color_groups(image, regions):
    rgb = _crop(image.convert("RGB"), InterpolationMode.BICUBIC).reshape(-1, 3)
    group = []
    for r in regions:
        answer = _color(rgb[r.interior])
        if answer:
            group.append((r, f"What is the main color of the {r.noun}? Reply in one color word.", answer))
    yield group


def _neighbor(lines, anchor, objects):
    """Scan right from the last anchor cell on each line, skipping only backdrop."""
    rows, cols = np.nonzero(lines == anchor)
    edge = np.full(GRID, -1)
    np.maximum.at(edge, rows, cols)
    votes = []
    # See up to eight intervening background cells. No votes from empty rays.
    for y in np.flatnonzero(edge >= 0):
        ray = lines[y, edge[y] + 1:edge[y] + 10]
        occupied = np.flatnonzero(ray)
        if occupied.size:
            votes.append(int(ray[occupied[0]]))
    if len(votes) < 2 or len(set(votes)) != 1 or votes[0] not in objects:
        return None
    y, x = np.nonzero(lines == votes[0])
    if (x.min() <= cols.max() or 2 * len(votes) < min(np.unique(y).size, np.unique(rows).size)
            or x.mean() - cols.mean() < max(3, 1.5 * abs(y.mean() - rows.mean()))):
        return None
    return objects[votes[0]]


def _relation_groups(modes, regions, names):
    # Unknown, small or ambiguous foreground objects still obstruct a ray.
    grid = modes.copy()
    grid[np.isin(grid, [i for i, noun in names.items() if noun in _BACKDROP])] = 0
    objects = {r.cls: r for r in regions}
    views = (("to the left of", grid[:, ::-1]), ("to the right of", grid),
             ("above", grid.T[:, ::-1]), ("below", grid.T))
    for anchor in regions:
        group = []
        for phrase, lines in views:
            target = _neighbor(lines, anchor.cls, objects)
            if target is not None and target.noun not in anchor.noun:
                question = f"Which object is directly {phrase} the {anchor.noun}? Reply with its name."
                group.append((target, question, target.noun))
        yield group


def draft_pair(image, mask, names, task):
    """Return one deterministic pair, or None. No model scores enter selection."""
    if task not in ("color", "relation") or image.size != mask.size or mask.mode not in ("L", "P"):
        raise ValueError("Expected a supported task and aligned indexed ADE mask")
    modes = _patch_modes(mask)
    raw = _crop(mask, InterpolationMode.NEAREST)
    regions = list(_regions(raw, modes, names))
    if len(regions) < (2 if task == "color" else 3):
        return None
    groups = (_color_groups(image, regions) if task == "color"
              else _relation_groups(modes, regions, names))
    pairs = []
    for group in groups:
        for a, b in combinations(group, 2):
            if a[0].cls == b[0].cls or a[2] == b[2]:
                continue
            if any(q[2] in p[1].casefold() for p in (a, b) for q in (a, b)):
                continue
            sizes = [len(q[0].sites) for q in (a, b)]
            key = (sum(s > 25 for s in sizes), sum(sizes), max(sizes), a[0].cls, b[0].cls)
            pairs.append((key, [dict(question=q, answer=ans, target=r.sites)
                                for r, q, ans in (a, b)]))
    if not pairs:
        return None
    result = min(pairs, key=lambda pair: pair[0])[1]
    validate_pair(result)
    return result


def _nonempty(value):
    if not value.strip():
        raise argparse.ArgumentTypeError("Expected a nonempty path")
    return Path(value)


def _source(root, *parts):
    path = root
    for part in parts:
        path = path / part
        if path.is_symlink():
            raise ValueError("Symlink in dataset source")
    if not path.is_file():
        raise ValueError("Missing training source")
    return path


def _names(path):
    table = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.split("\t")
        if fields[0].strip().isdigit():
            cls = int(fields[0])
            if cls in table or not 1 <= cls <= 150 or len(fields) < 2:
                raise ValueError("Invalid ADE class table")
            table[cls] = fields[-1].split(",")[0].strip().casefold()
    if not table:
        raise ValueError("Missing ADE class names")
    return table


def build(root: Path, output: Path, allowlist: Path, task: str):
    """Validate every requested source before publishing one private draft file."""
    if task not in ("color", "relation"):
        raise ValueError("Unknown question task")
    if output.exists() or output.is_symlink():
        raise FileExistsError("Choose a new output file")
    if not allowlist.is_file() or allowlist.is_symlink():
        raise ValueError("Expected a regular training allowlist")
    stems = allowlist.read_text(encoding="utf-8").splitlines()
    if (not stems or len(stems) != len(set(stems))
            or any(not _STEM.fullmatch(stem) for stem in stems)):
        raise ValueError("Expected unique ADE training stems, one per line")
    names = _names(_source(root, "objectInfo150.txt"))
    seen, crops = set(), set()
    rows = []
    counts = Counter(requested=len(stems), duplicates=0, ineligible=0, pairs=0, small_targets=0)
    for stem in stems:
        photo = _source(root, "images", "training", stem + ".jpg")
        annotation = _source(root, "annotations", "training", stem + ".png")
        with Image.open(photo) as image, Image.open(annotation) as mask:
            questions = draft_pair(image, mask, names, task)
            if questions is None:
                counts["ineligible"] += 1
                continue
            digest = fingerprint(image)
            crop = hashlib.sha256(_crop(image.convert("RGB"), InterpolationMode.BICUBIC).tobytes()).digest()
        if digest in seen or crop in crops:
            counts["duplicates"] += 1
            continue
        seen.add(digest)
        crops.add(crop)
        counts["pairs"] += 1
        counts["small_targets"] += sum(len(q["target"]) <= 25 for q in questions)
        rows.append(json.dumps(dict(id=stem, image=photo.relative_to(root).as_posix(),
                                    sha256=digest, reviewed=False, fresh=False, questions=questions)))
    if not rows:
        raise ValueError("No eligible training pairs")
    with open(output, "x", encoding="utf-8", opener=lambda p, flags: os.open(p, flags, 0o600)) as out:
        for row in rows:
            out.write(row + "\n")
    return dict(counts)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("root", "output", "allowlist"):
        parser.add_argument("--" + name, type=_nonempty, required=True)
    parser.add_argument("--task", choices=("color", "relation"), required=True)
    args = parser.parse_args(argv)
    try:
        counts = build(args.root, args.output, args.allowlist, args.task)
    except (OSError, ValueError) as exc:
        parser.error(str(exc) if type(exc) is ValueError else "Check training inputs and fresh output")
    print(json.dumps(dict(task=args.task, **counts), sort_keys=True))


if __name__ == "__main__":
    main()
