"""Synthetic inputs only. No downloaded ADE or COCO files are needed."""

import hashlib
import json
import shutil

import numpy as np
import pytest
import torch
from PIL import Image
from torchvision import transforms

from lookwhere.dense_data import DenseDataset, DensePair, audit_pairs, discover_pairs
from lookwhere.softwhere_experiment_utils import image_transform


def _pair(root, part, key, raw, *, color=31, palette=False):
    image = root / "images" / part / f"{key}.jpg"
    mask = root / "annotations" / part / f"{key}.png"
    image.parent.mkdir(exist_ok=True, parents=True)
    mask.parent.mkdir(exist_ok=True, parents=True)
    Image.new("RGB", raw.shape[::-1], (color, 63, 127)).save(image)
    labels = Image.fromarray(raw)
    if palette:
        labels.putpalette([255, 0, 0] * 256)  # Distinct IDs, identical visible color.
    labels.save(mask)
    return DensePair(key, image, mask)


@pytest.mark.parametrize("shape", [(321, 604), (810, 517), (518, 518)])
def test_ade_geometry_matches_historical_pil_pipeline(tmp_path, shape):
    rng = np.random.default_rng(7)
    raw = rng.integers(0, 151, shape, dtype=np.uint8)
    pair = _pair(tmp_path / "ADEChallengeData2016", "validation", "ADE_val_00000002", raw)
    Image.fromarray(rng.integers(0, 256, (*shape, 3), dtype=np.uint8)).save(pair.image)
    pairs = discover_pairs(tmp_path, "ade", "val")
    assert pairs == [pair]
    data = DenseDataset(pairs, "ade")
    pixels, target, key = data[0]
    assert key == pair.id
    assert pixels.shape == (3, 518, 518) and pixels.dtype == torch.float32
    assert target.shape == (518, 518) and target.dtype == torch.long
    with Image.open(pair.image) as image:
        assert torch.equal(pixels, image_transform()(image.convert("RGB")))
    ref = transforms.Compose([
        transforms.Resize(518, interpolation=transforms.InterpolationMode.NEAREST),
        transforms.CenterCrop(518),
    ])(Image.fromarray(raw))
    labels = np.asarray(ref, dtype=np.int64)
    np.testing.assert_array_equal(target, np.where(labels == 0, 255, labels - 1))
    torch.testing.assert_close(data[0][:2], (pixels, target), atol=0, rtol=0)


def test_palette_one_pixel_and_all_void_ade(tmp_path):
    raw = np.zeros((5, 7), dtype=np.uint8)
    _pair(tmp_path, "training", "z", raw, palette=True)
    raw[0, 1], raw[-1, -2] = 1, 150
    _pair(tmp_path, "training", "a", raw, palette=True)
    data = DenseDataset(discover_pairs(tmp_path, "ade", "train"), "ade", size=5)
    expected = torch.full((5, 5), 255, dtype=torch.long)
    expected[0, 0], expected[-1, -1] = 0, 149
    assert len(data) == 2 and data[0][2] == "a" and data[1][2] == "z"
    assert torch.equal(data[0][1], expected)
    assert (data[1][1] == 255).all()


@pytest.mark.parametrize("palette", [False, True])
def test_combined_coco_png_indices_and_actual_paths(tmp_path, palette):
    raw = np.full((16, 16), 255, dtype=np.uint8)
    # labels.txt uses 1-based class IDs. The official combined maps subtract one.
    unused = {12, 26, 29, 30, 45, 66, 68, 69, 71, 83, 91}
    raw.flat[:171] = [i - 1 for i in range(1, 183) if i not in unused]
    pair = _pair(tmp_path / "dataset", "train2017", "000000000042", raw, palette=palette)
    image = pair.image.rename(pair.image.with_name("COCO_val2014_000000000042.JPEG"))
    mask = pair.mask.rename(pair.mask.with_name("42.PNG"))
    pairs = discover_pairs(tmp_path, "coco", "train")
    assert pairs == [DensePair("000000000042", image, mask)]
    _, labels, key = DenseDataset(pairs, "coco", size=16)[0]
    assert key == "000000000042"
    assert labels.flatten().tolist() == list(range(171)) + [255] * 85
    val = _pair(tmp_path, "val2017", "000000000012", np.full_like(raw, 255), color=99)
    summary = audit_pairs(pairs, [val], "coco").summary
    assert summary["train_class_image_counts"] == summary["train_class_pixel_counts"] == [1] * 171
    assert summary["train_valid_pixels"] == 171 and summary["train_empty_count"] == 0
    assert summary["val_empty_count"] == 1 and summary["val_valid_pixels"] == 0
    assert summary["clean_val_empty_count"] == 1


def test_flat_coco_archive_and_ambiguous_directories(tmp_path):
    pair = _pair(tmp_path, "val2017", "42", np.zeros((3, 5), dtype=np.uint8))
    (tmp_path / "images/val2017").rename(tmp_path / "val2017")
    (tmp_path / "annotations").rename(tmp_path / "stuffthingmaps_trainval2017")
    assert discover_pairs(tmp_path, "coco", "val") == [
        DensePair("000000000042", tmp_path / "val2017" / pair.image.name,
                  tmp_path / "stuffthingmaps_trainval2017/val2017" / pair.mask.name)
    ]
    (tmp_path / "images/val2017").mkdir()
    with pytest.raises(ValueError, match="Ambiguous"):
        discover_pairs(tmp_path, "coco", "val")


def test_flat_coco_masks_cannot_pair_with_themselves(tmp_path):
    masks = tmp_path / "train2017/masks"
    masks.mkdir(parents=True)
    Image.new("L", (2, 2)).save(masks / "1.png")
    with pytest.raises(FileNotFoundError, match="image"):
        discover_pairs(tmp_path, "coco", "train")
    Image.new("RGB", (2, 2)).save(tmp_path / "train2017/1.jpg")
    assert discover_pairs(tmp_path, "coco", "train")[0].image == tmp_path / "train2017/1.jpg"


def test_conflicting_coco_id_across_splits(tmp_path):
    raw = np.zeros((3, 5), dtype=np.uint8)
    _pair(tmp_path, "train2017", "1", raw)
    _pair(tmp_path, "val2017", "000000000001", raw, color=111)
    with pytest.raises(ValueError, match="COCO ID across splits"):
        audit_pairs(discover_pairs(tmp_path, "coco", "train"), discover_pairs(tmp_path, "coco", "val"), "coco")


def test_discovery_rejects_duplicate_or_unpaired_files(tmp_path):
    raw = np.zeros((3, 5), dtype=np.uint8)
    first = _pair(tmp_path, "train2017", "1", raw)
    second = _pair(tmp_path, "train2017", "000000000001", raw)
    with pytest.raises(ValueError, match="Duplicate.*image ID"):
        discover_pairs(tmp_path, "coco", "train")
    second.image.rename(second.image.with_name("2.jpg"))
    with pytest.raises(ValueError, match="Duplicate.*mask ID"):
        discover_pairs(tmp_path, "coco", "train")
    second.mask.rename(second.mask.with_name("3.png"))
    with pytest.raises(ValueError, match="1 missing masks, 1 missing images"):
        discover_pairs(tmp_path, "coco", "train")
    first.image.rename(first.image.with_name("COCO_val2017_000000000001.jpg"))
    with pytest.raises(ValueError, match="contradicts"):
        discover_pairs(tmp_path, "coco", "train")
    with pytest.raises(FileNotFoundError):
        discover_pairs(tmp_path, "coco", "val")
    with pytest.raises(ValueError, match="split"):
        discover_pairs(tmp_path, "ade", "test")
    with pytest.raises(ValueError, match="dataset"):
        discover_pairs(tmp_path, "other", "train")


@pytest.mark.parametrize("dataset,bad", [
    ("ade", 151), ("ade", 255),
    *(("coco", gap) for gap in (11, 25, 28, 29, 44, 65, 67, 68, 70, 82, 90, 182, 254)),
])
def test_invalid_values_outside_crop_fail_in_audit_and_loader(tmp_path, dataset, bad):
    raw = np.zeros((3, 9), dtype=np.uint8)
    raw[0, 0] = bad
    pair = _pair(tmp_path, "train", "bad", raw, palette=True)
    with pytest.raises(ValueError, match=f"Invalid raw label {bad}"):
        DenseDataset([pair], dataset, size=3)[0]
    with pytest.raises(ValueError, match=f"Invalid raw label {bad}"):
        audit_pairs([pair], [pair], dataset)


@pytest.mark.parametrize("kind", ["jpeg", "rgb", "mismatch", "crc", "truncated"])
def test_malformed_masks(tmp_path, kind):
    pair = _pair(tmp_path, "training", "a", np.zeros((3, 5), dtype=np.uint8), palette=True)
    if kind == "jpeg":
        Image.new("L", (5, 3)).save(pair.mask, format="JPEG")
    elif kind == "rgb":
        Image.new("RGB", (5, 3)).save(pair.mask)
    elif kind == "mismatch":
        Image.new("L", (3, 5)).save(pair.mask)
    elif kind == "crc":
        content = bytearray(pair.mask.read_bytes())
        content[content.index(b"IEND") - 5] ^= 1  # IDAT CRC, leaving pixel data intact.
        pair.mask.write_bytes(content)
    else:
        pair.mask.write_bytes(pair.mask.read_bytes()[:30])
    with pytest.raises(ValueError, match="PNG|sizes differ"):
        DenseDataset([pair], "ade")[0]


def test_stable_private_manifest_and_overlap_exclusions(tmp_path):
    raw = np.ones((5, 7), dtype=np.uint8)
    train = [_pair(tmp_path, "training", key, raw, color=c)
             for key, c in [("private_b", 0), ("private_a", 0), ("private_c", 95)]]
    val = [_pair(tmp_path, "validation", key, raw + 10, color=c)
           for key, c in [("private_y", 0), ("private_x", 0), ("private_z", 220)]]
    original = audit_pairs(train, val, "ade")
    assert len(original.train) == len(original.val) == 3
    assert original.clean_val == [val[2]]
    assert original.manifest["train"][1]["duplicate_of"] == "private_a"
    assert original.manifest["train"][0]["image_sha256"] == hashlib.sha256(train[1].image.read_bytes()).hexdigest()
    assert original.manifest["val"][0]["clean_exclusion"] == "train_image_sha256"
    encoded = json.dumps(original.manifest, sort_keys=True, separators=(",", ":")).encode()
    expected = dict(
        dataset="ade", manifest_sha256=hashlib.sha256(encoded).hexdigest(),
        train_count=3, val_count=3, train_duplicates=1, val_duplicates=1,
        excluded_train_count=0, excluded_val_count=0, overlap_count=2, overlap_unique_count=1,
        clean_val_count=1,
    )
    assert {k: original.summary[k] for k in expected} == expected
    for prefix, count, label in [("train", 3, 0), ("val", 3, 10), ("clean_val", 1, 10)]:
        support = [0] * 150
        support[label] = count
        assert original.summary[f"{prefix}_class_image_counts"] == support
        assert original.summary[f"{prefix}_class_pixel_counts"] == [35 * n for n in support]
        assert original.summary[f"{prefix}_valid_pixels"] == 35 * count
        assert original.summary[f"{prefix}_empty_count"] == 0
    json.dumps(original.summary)
    assert "private_" not in json.dumps(original.summary)
    assert str(tmp_path) not in encoded.decode()
    moved = tmp_path / "relocated"
    for name in ("images", "annotations"):
        shutil.copytree(tmp_path / name, moved / name)
    relocated = audit_pairs(discover_pairs(moved, "ade", "train"), discover_pairs(moved, "ade", "val"), "ade")
    assert original.manifest == relocated.manifest and original.summary == relocated.summary
    filtered = audit_pairs(train, val, "ade", exclude_train_ids=["private_b"], exclude_val_ids=["private_z"])
    assert filtered.train == [train[2]] and filtered.val == [val[1], val[0]]
    assert filtered.clean_val == []
    assert filtered.summary["clean_val_valid_pixels"] == 0
    assert filtered.summary["clean_val_class_image_counts"] == [0] * 150
    assert filtered.summary["val_valid_pixels"] == 105
    assert filtered.summary["excluded_train_count"] == 2 and filtered.summary["excluded_val_count"] == 1
    assert filtered.manifest["train"][0]["exclusion"] == "excluded_image_alias"
    assert filtered.manifest["train"][1]["exclusion"] == "explicit"
    assert filtered.summary["manifest_sha256"] != original.summary["manifest_sha256"]
    Image.new("L", (7, 5), 3).save(val[0].mask)
    assert audit_pairs(train, val, "ade").summary["manifest_sha256"] != original.summary["manifest_sha256"]
    with pytest.raises(ValueError, match="Unknown exclusion"):
        audit_pairs(train, val, "ade", exclude_val_ids=["unknown"])
    with pytest.raises(ValueError, match="Duplicate ID"):
        audit_pairs(train + train, val, "ade")


def test_audit_support_counts_before_crop(tmp_path):
    raw = np.array([[150, 0, 0, 1, 1], [150, 0, 0, 1, 1]], dtype=np.uint8)
    train = [_pair(tmp_path, "training", "a", raw), _pair(tmp_path, "training", "b", raw * 0)]
    val = [_pair(tmp_path, "validation", "c", raw, color=119, palette=True)]
    report = audit_pairs(train, val, "ade")
    assert report.summary["train_class_image_counts"] == [1] + [0] * 148 + [1]
    assert report.summary["train_class_pixel_counts"] == [4] + [0] * 148 + [2]
    assert report.summary["train_valid_pixels"] == 6
    assert report.summary["train_empty_count"] == 1
    assert report.summary["clean_val_class_pixel_counts"] == report.summary["train_class_pixel_counts"]
    assert report.summary["clean_val_empty_count"] == 0
