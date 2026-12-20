"""Paired ADEChallengeData2016 and COCO-Stuff 2017 inputs for dense replay.

Discovery only inspects filenames. Audit reads both splits and should only be
run on authorized data. Keep the per-example manifest private.
"""

import hashlib
import json
import re
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import tv_tensors
from torchvision.transforms import v2
from torchvision.transforms.v2 import functional as F

if __package__:
    from .softwhere_experiment_utils import DEFAULT_HIGH_RES
else:
    from softwhere_experiment_utils import DEFAULT_HIGH_RES


IGNORE_INDEX = 255
NUM_CLASSES = {"ade": 150, "coco": 171}
# Combined PNG index = labels.txt ID - 1. Eleven thing IDs have no masks.
# https://github.com/nightrome/cocostuff#downloads
_COCO_GAPS = (11, 25, 28, 29, 44, 65, 67, 68, 70, 82, 90)
_COCO_IDS = [i for i in range(182) if i not in _COCO_GAPS]


def _label_table(dataset):
    """Negative entries denote malformed input, distinct from ignored pixels."""
    table = np.full(256, -1, dtype=np.int16)
    if dataset == "ade":
        table[0] = IGNORE_INDEX
        table[1:151] = np.arange(150)
    elif dataset == "coco":
        table[255] = IGNORE_INDEX
        table[_COCO_IDS] = np.arange(171)
    else:
        raise ValueError("dataset must be 'ade' or 'coco'")
    return table


@dataclass(frozen=True)
class DensePair:
    id: str
    image: Path
    mask: Path


def _canonical_id(path, dataset, split):
    stem = path.stem
    if dataset == "coco":
        match = re.fullmatch(r"(?:COCO_(train|val)(2014|2017)_)?([0-9]{1,12})", stem, re.I)
        if match:
            part, year, number = match.groups()
            # The 2014 split boundaries differed. Use the 2017 directory.
            if year == "2017" and part.lower() != split:
                raise ValueError(f"COCO filename contradicts {split} split")
            return number.zfill(12)
    else:
        match = re.fullmatch(r"ADE_(train|val)_([0-9]+)", stem, re.I)
        if match:
            if match[1].lower() != split:
                raise ValueError(f"ADE filename contradicts {split} split")
            return f"ADE_{split}_{match[2].zfill(8)}"
    return stem


def _index(dirs, dataset, split, kind, *, flat=()):
    candidates = [p for p in (*dirs, *flat) if p.is_dir()]
    if not candidates:
        raise FileNotFoundError(f"Missing {dataset} {split} {kind} directory")
    if len(candidates) > 1:
        raise ValueError(f"Ambiguous {dataset} {split} {kind} directories")
    extensions = {".jpg", ".jpeg", ".png"} if kind == "image" else {".png"}
    result = {}
    folder = candidates[0]
    # A bare train2017/ may contain a masks/ subtree. Its PNGs are not RGB inputs.
    files = folder.iterdir() if folder in flat else folder.rglob("*")
    for path in files:
        if path.name.startswith(".") or path.suffix.lower() not in extensions or not path.is_file():
            continue
        key = _canonical_id(path, dataset, split)
        if key in result:
            raise ValueError(f"Duplicate {dataset} {split} {kind} ID {key}")
        result[key] = path
    if not result:
        raise FileNotFoundError(f"Empty {dataset} {split} {kind} directory")
    return result


def discover_pairs(root, dataset, split) -> list[DensePair]:
    """Join actual files by stem, normalizing standard ADE and numeric COCO IDs.

    Accept extracted release roots or their parents, including flat COCO
    train2017/val2017 image directories. Never enumerate another split.
    """
    if dataset not in NUM_CLASSES or split not in ("train", "val"):
        raise ValueError("Expected dataset 'ade' or 'coco' and split 'train' or 'val'")
    root = Path(root)
    if dataset == "ade":
        wrapper = "ADEChallengeData2016"
        name = "training" if split == "train" else "validation"
    else:
        wrapper, name = "dataset", split + "2017"
    images, masks, flat = [], [], []
    for base in (root, root / wrapper):
        for part in (name, split):
            images.extend([base / "images" / part, base / part / "images"])
            masks.extend([base / "annotations" / part, base / "masks" / part,
                          base / part / "annotations", base / part / "masks"])
            if dataset == "coco":
                if not (base / part / "images").is_dir():
                    flat.append(base / part)
                for parent in (base, base / "annotations"):
                    masks.append(parent / "stuffthingmaps_trainval2017" / part)
    rgb = _index(images, dataset, split, "image", flat=flat)
    labels = _index(masks, dataset, split, "mask")
    if rgb.keys() != labels.keys():
        raise ValueError(f"Unpaired {dataset} {split}: {len(rgb.keys() - labels.keys())} missing masks, "
                         f"{len(labels.keys() - rgb.keys())} missing images")
    return [DensePair(key, rgb[key], labels[key]) for key in sorted(rgb)]


def _decode(pair, image_bytes, mask_bytes, table):
    """Check the complete original mask, including pixels outside the crop."""
    try:
        with Image.open(BytesIO(image_bytes)) as source:
            image = source.convert("RGB")
        with Image.open(BytesIO(mask_bytes)) as mask:
            if mask.format != "PNG" or mask.mode not in ("L", "P") or mask.n_frames != 1:
                raise ValueError(f"Expected single-channel L or P PNG mask for {pair.id}")
            if image.size != mask.size:
                raise ValueError(f"Image and mask sizes differ for {pair.id}")
            mask.verify()  # Check PNG chunk CRCs before reopening to decode.
        with Image.open(BytesIO(mask_bytes)) as mask:
            # PIL counts the indices for P mode. Do not convert the palette to grayscale.
            counts = np.asarray(mask.histogram(), dtype=np.int64)
            raw = mask.copy()
    except (OSError, SyntaxError) as exc:
        raise ValueError(f"Invalid image or PNG mask for {pair.id}") from exc
    invalid = np.flatnonzero((counts > 0) & (table < 0))
    if invalid.size:
        raise ValueError(f"Invalid raw label {invalid[0]} for {pair.id}")
    return image, raw, counts


class DenseDataset(Dataset):
    """Return normalized float32 CHW, long HW (ignore 255), canonical ID."""

    def __init__(self, records, dataset, size=DEFAULT_HIGH_RES):
        if type(size) is not int or size <= 0:
            raise ValueError("size must be a positive integer")
        self.records = list(records)
        self.table = _label_table(dataset)
        self.size = size
        self.crop = v2.CenterCrop(size)
        self.normalize = v2.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

    def __len__(self):
        return len(self.records)

    def _pixels(self, image):
        return self.normalize(F.pil_to_tensor(image).float().div_(255))

    def image_only(self, index):
        """Decode only the donor RGB. Its annotations must never influence replay."""
        with Image.open(BytesIO(self.records[index].image.read_bytes())) as source:
            image = F.resize(source.convert("RGB"), [self.size], interpolation=v2.InterpolationMode.BICUBIC)
        return self._pixels(self.crop(image))

    def __getitem__(self, index):
        pair = self.records[index]
        image, mask, _ = _decode(pair, pair.image.read_bytes(), pair.mask.read_bytes(), self.table)
        # Use PIL's pixel centers for both resize kernels. Tensor NEAREST
        # otherwise shifts some label edges relative to the legacy PIL crop.
        image = F.resize(image, [self.size], interpolation=v2.InterpolationMode.BICUBIC)
        mask = F.resize(mask, F.get_size(image), interpolation=v2.InterpolationMode.NEAREST)
        image, mask = self.crop(image, tv_tensors.Mask(F.pil_to_tensor(mask).squeeze(0)))
        target = torch.from_numpy(self.table[mask.numpy()]).long()
        return self._pixels(image), target, pair.id


@dataclass
class DenseAudit:
    """Only summary is public. Records and manifest identify individual samples."""

    summary: dict
    manifest: dict
    train: list[DensePair]
    val: list[DensePair]
    clean_val: list[DensePair]


class _Support:
    """Stream class totals so memory stays independent of the training set size."""

    def __init__(self, dataset):
        self.pixels = np.zeros(NUM_CLASSES[dataset], dtype=np.int64)
        self.images = np.zeros_like(self.pixels)
        self.empty = 0

    def add(self, counts):
        self.pixels += counts
        self.images += counts > 0
        self.empty += int(not counts.any())

    def summary(self, split):
        return {
            f"{split}_class_image_counts": self.images.tolist(),
            f"{split}_class_pixel_counts": self.pixels.tolist(),
            f"{split}_valid_pixels": int(self.pixels.sum()),
            f"{split}_empty_count": self.empty,
        }


def _inventory(records, table, exclusions, support, per_id=None):
    records = sorted(records, key=lambda pair: pair.id)
    if not records:
        raise ValueError("Cannot audit an empty split")
    ids = {pair.id for pair in records}
    if len(ids) != len(records):
        raise ValueError("Duplicate ID within split")
    exclusions = {exclusions} if isinstance(exclusions, str) else set(exclusions)
    if exclusions - ids:
        raise ValueError("Unknown exclusion ID")
    rows, first, blocked = [], {}, set()
    # Both mappings enumerate valid raw IDs in ascending contiguous target order.
    valid = (table >= 0) & (table != IGNORE_INDEX)
    for pair in records:
        image_bytes, mask_bytes = pair.image.read_bytes(), pair.mask.read_bytes()
        image, _, histogram = _decode(pair, image_bytes, mask_bytes, table)
        counts = histogram[valid]
        support.add(counts)
        if per_id is not None:
            per_id[pair.id] = counts
        digest = hashlib.sha256(image_bytes).hexdigest()
        rows.append(dict(id=pair.id, image_sha256=digest, mask_sha256=hashlib.sha256(mask_bytes).hexdigest(),
                         width=image.width, height=image.height, duplicate_of=first.get(digest)))
        first.setdefault(digest, pair.id)
        if pair.id in exclusions:
            blocked.add(digest)
    retained = []
    for pair, row in zip(records, rows, strict=True):
        if row["image_sha256"] in blocked:
            row["exclusion"] = "explicit" if pair.id in exclusions else "excluded_image_alias"
        else:
            retained.append(pair)
    return rows, retained, set(first)


def audit_pairs(train, val, dataset, *, exclude_train_ids=(), exclude_val_ids=()) -> DenseAudit:
    """Validate full splits and record byte-exact overlap without changing the standard split.

    Explicit exclusions remove every alias in that split. clean_val also
    drops every image found in the original training inventory, even if
    excluded later. Duplicate counts are extra rows beyond the first copy.
    Class counts use uncropped source pixels in zero-based target order.
    Train and val counts cover the original inventory. clean_val counts
    reflect explicit exclusions and overlap removal. Empty means all void.
    No perceptual deduplication or inference about past model exposure.
    """
    table = _label_table(dataset)
    train_support, val_support, clean_support = _Support(dataset), _Support(dataset), _Support(dataset)
    train_rows, train, train_hashes = _inventory(train, table, exclude_train_ids, train_support)
    val_counts = {}
    val_rows, val, val_hashes = _inventory(val, table, exclude_val_ids, val_support, val_counts)
    if dataset == "coco":
        # A COCO image ID is global. Re-encoding a file must not bypass the split check.
        val_by_id = {row["id"]: row["image_sha256"] for row in val_rows}
        for row in train_rows:
            if row["id"] in val_by_id and row["image_sha256"] != val_by_id[row["id"]]:
                raise ValueError("Conflicting images for the same COCO ID across splits")
    overlaps = set()
    for row in val_rows:
        if row["image_sha256"] in train_hashes:
            row["clean_exclusion"] = "train_image_sha256"
            overlaps.add(row["id"])
    clean_val = [pair for pair in val if pair.id not in overlaps]
    for pair in clean_val:
        clean_support.add(val_counts[pair.id])
    manifest = dict(dataset=dataset, train=train_rows, val=val_rows)
    data = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    summary = dict(
        dataset=dataset, manifest_sha256=hashlib.sha256(data).hexdigest(),
        train_count=len(train_rows), val_count=len(val_rows),
        train_duplicates=len(train_rows) - len(train_hashes),
        val_duplicates=len(val_rows) - len(val_hashes),
        excluded_train_count=len(train_rows) - len(train), excluded_val_count=len(val_rows) - len(val),
        overlap_count=len(overlaps), overlap_unique_count=len(train_hashes & val_hashes),
        clean_val_count=len(clean_val),
        **train_support.summary("train"), **val_support.summary("val"), **clean_support.summary("clean_val"),
    )
    return DenseAudit(summary, manifest, train, val, clean_val)
