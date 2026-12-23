"""Synthetic training crops only. No data, checkpoints or model calls."""
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import pytest

from textaware import region_pairs as rp
from textaware.localized import read_pairs, validate_pair
from transfer_data import _patch_modes

NAMES = {1: "chair", 2: "lamp", 3: "bed", 4: "wall"}
COLORS = np.array([[128, 128, 128], [230, 20, 20], [20, 20, 230], [35, 35, 35],
                   [250, 250, 250]], dtype=np.uint8)


def grid():
    labels = np.full((37, 37), 4, dtype=np.uint8)
    labels[13:16, 7:10] = 1
    labels[13:16, 21:24] = 2
    return labels


def render(labels, colors=COLORS):
    mask = np.repeat(np.repeat(labels, 14, 0), 14, 1)
    return Image.fromarray(colors[mask]), Image.fromarray(mask)


def pair(labels, task="color", names=NAMES, colors=COLORS):
    return rp.draft_pair(*render(labels, colors), names, task)


def check(questions):
    validate_pair(questions)
    assert len({q["answer"] for q in questions}) == 2
    for q in questions:
        assert not re.search(r"[0-9%]", q["question"])
        assert not any(other["answer"] in q["question"].lower() for other in questions)
        assert q["target"] == sorted(q["target"])


@pytest.mark.parametrize("rgb,answer", [
    ((0, 0, 0), "black"), ((125, 120, 116), "gray"), ((231, 230, 226), "white"),
    ((255, 0, 10), "red"), ((240, 120, 0), "orange"), ((225, 225, 0), "yellow"),
    ((20, 175, 20), "green"), ((30, 30, 175), "blue"), ((135, 15, 235), "purple"),
    ((50, 10, 20), None), ((115, 70, 30), None), ((230, 205, 191), None),
    ((190, 190, 190), None), ((0, 230, 230), None), ((230, 0, 200), None),
])
def test_color_abstention(rgb, answer):
    assert rp._color(np.tile(np.array(rgb, dtype=np.uint8), (30, 1))) == answer


def test_purity_includes_ambiguous_votes():
    red = [255, 0, 0]
    unknown = [0, 255, 255]
    assert rp._color(np.array([red] * 60 + [unknown] * 40)) == "red"
    assert rp._color(np.array([red] * 59 + [unknown] * 41)) is None
    assert rp._color(np.array([red] * 50 + [[0, 0, 255]] * 50)) is None


def test_targets_are_exact_modes_of_center_crop():
    labels = grid()
    # Non-square crop with two off-crop objects of the same class.
    wide = np.pad(labels, ((0, 0), (8, 8)), constant_values=1)
    original, mask = render(wide)
    image = original.resize((original.width * 2, original.height * 2))
    mask = mask.resize(image.size, resample=Image.Resampling.NEAREST)
    questions = rp.draft_pair(image, mask, NAMES, "color")
    check(questions)
    assert [q["answer"] for q in questions] == ["red", "blue"]
    assert [q["target"] for q in questions] == [np.flatnonzero(labels == i).tolist() for i in (1, 2)]
    assert np.array_equal(_patch_modes(mask), labels)


def test_eroded_edges_and_mixed_interior():
    image, mask = render(grid())
    rgb = np.array(image)
    y, x = 13 * 14, 7 * 14
    rgb[y:y+42, x:x+42] = (0, 250, 0)
    rgb[y+2:y+40, x+2:x+40] = (235, 15, 15)
    assert rp.draft_pair(Image.fromarray(rgb), mask, NAMES, "color")[0]["answer"] == "red"
    rgb[y:y+21, x:x+42] = (0, 250, 0)
    assert rp.draft_pair(Image.fromarray(rgb), mask, NAMES, "color") is None


def test_size_preference_and_bounds():
    labels = grid()
    labels[18:27, 12:23] = 3
    assert [q["answer"] for q in pair(labels)] == ["red", "blue"]
    labels[labels == 1] = 4
    assert [q["answer"] for q in pair(labels)] == ["blue", "black"]
    labels[18:32, 12:23] = 3
    assert pair(labels) is None
    labels = grid()
    labels[14:16, 7:10] = 4
    assert len(pair(labels)[0]["target"]) == 3
    labels[13, 7] = 4
    assert pair(labels) is None


def test_no_second_instance_even_below_patch_threshold():
    labels = grid()
    labels[28, 18] = 1
    assert pair(labels) is None
    image, mask = render(grid())
    raw = np.array(mask)
    raw[299:311, 299:311] = 2
    raw[315:327, 315:327] = 2
    assert np.array_equal(_patch_modes(Image.fromarray(raw)), grid())
    assert rp.draft_pair(image, Image.fromarray(raw), NAMES, "color") is None


def test_low_purity_despite_dominant_modes():
    image, mask = render(grid())
    raw = np.array(mask)
    for y in range(13, 16):
        for x in range(7, 10):
            raw[14*y+3:14*y+11, 14*x+3:14*x+11] = 4
    assert np.array_equal(_patch_modes(Image.fromarray(raw)), grid())
    assert rp.draft_pair(image, Image.fromarray(raw), NAMES, "color") is None


@pytest.mark.parametrize("bad", ["red", "red chair", "person", "case", "chair2", "lamp", "<image>"])
def test_no_leaking_ambiguous_or_duplicate_nouns(bad):
    assert pair(grid(), names={**NAMES, 1: bad}) is None


def test_duplicate_answer_and_subtype_ambiguity():
    colors = COLORS.copy()
    colors[2] = COLORS[1]
    assert pair(grid(), colors=colors) is None
    labels = grid()
    labels[8, 4] = 3
    assert pair(labels, names={**NAMES, 3: "armchair"}) is None


@pytest.mark.parametrize("vertical", [False, True])
def test_two_directions_share_third_anchor(vertical):
    labels = grid()
    labels[13:16, 14:17] = 3
    if vertical:
        labels = labels.T
    result = pair(labels, "relation")
    check(result)
    assert [q["answer"] for q in result] == ["chair", "lamp"]
    for cls, q, direction in zip((1, 2), result, ("above", "below") if vertical else ("left", "right")):
        assert direction in q["question"] and "bed" in q["question"]
        assert q["target"] == np.flatnonzero(labels == cls).tolist()


def test_obstruction_and_missing_anchor():
    labels = grid()
    assert pair(labels, "relation") is None
    labels[13:16, 14:17] = 3
    labels[14, 19] = 0  # void does not vote
    assert pair(labels, "relation")
    labels[14, 19] = 1  # disconnected class and competing ray
    assert pair(labels, "relation") is None
    labels[14, 19] = 5  # unrecognized foreground must still occlude
    colors = np.vstack([COLORS, COLORS[1]])
    assert pair(labels, "relation", colors=colors) is None


def test_alignment_checks():
    image, mask = render(grid())
    with pytest.raises(ValueError):
        rp.draft_pair(image, mask.resize((259, 259)), NAMES, "color")
    with pytest.raises(ValueError):
        rp.draft_pair(image, image, NAMES, "color")
    with pytest.raises(ValueError):
        rp.draft_pair(image, mask, NAMES, "invalid")


@pytest.fixture
def toy():
    with TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as d:
        root = Path(d)
        (root / "objectInfo150.txt").write_text("Idx\tName\n1\tchair, seat\n2\tlamp\n3\tbed\n4\twall\n")
        for name in ("images", "annotations"):
            (root / name / "training").mkdir(parents=True)
        labels = grid()
        labels[13:16, 14:17] = 3
        image, mask = render(labels)
        stems = [f"ADE_train_{i:08d}" for i in (7, 2)]
        for stem in stems:
            image.save(root / "images" / "training" / (stem + ".jpg"), quality=95)
            mask.save(root / "annotations" / "training" / (stem + ".png"))
        allow = root / "stems.txt"
        allow.write_text("\n".join(stems) + "\n")
        yield root, root / "candidates.jsonl", allow


@pytest.mark.parametrize("task", ["color", "relation"])
def test_private_cli_and_reader(toy, task, capsys):
    root, out, allow = toy
    args = ["--root", str(root), "--output", str(out), "--allowlist", str(allow), "--task", task]
    rp.main(args)
    message = capsys.readouterr().out
    assert str(root) not in message and "ADE_train_" not in message
    assert json.loads(message) == dict(task=task, requested=2, duplicates=1, pairs=1,
                                       ineligible=0, small_targets=2)
    assert out.stat().st_mode & 0o077 == 0
    row, = read_pairs(out, root)
    assert row["id"] == "ADE_train_00000007"
    assert row["image"] == "images/training/ADE_train_00000007.jpg"
    assert row["reviewed"] is False and row["fresh"] is False
    check(row["questions"])
    original = out.read_bytes()
    with pytest.raises(SystemExit):
        rp.main(args)
    assert out.read_bytes() == original


@pytest.mark.parametrize("stems", ["", "ADE_val_00000007", "ADE_train_00000007.jpg", "../ADE_train_00000007",
                                  "ADE_train_00000007\nADE_train_00000007", "ADE_train_7", "ADE_train_0000000７"])
def test_training_allowlist_only(toy, stems):
    root, out, allow = toy
    allow.write_text(stems)
    with pytest.raises(ValueError, match="training stems"):
        rp.build(root, out, allow, "color")
    assert not out.exists()


def test_reject_late_missing_source_and_symlinks(toy):
    root, out, allow = toy
    file = root / "images/training/ADE_train_00000002.jpg"
    copy = file.with_suffix(".other")
    file.rename(copy)
    with pytest.raises(ValueError, match="Missing training"):
        rp.build(root, out, allow, "color")
    assert not out.exists()
    file.symlink_to(copy.name)
    with pytest.raises(ValueError, match="Symlink"):
        rp.build(root, out, allow, "color")
    assert not out.exists()


def test_noise_is_not_a_second_visible_instance():
    image, mask = render(grid())
    raw = np.array(mask)
    raw[298:305, 298:305] = 1
    assert rp.draft_pair(image, Image.fromarray(raw), NAMES, "color")
    # A separate 10x10 object crosses four patches without winning a mode.
    raw[289:299, 289:299] = 1
    assert np.array_equal(_patch_modes(Image.fromarray(raw)), grid())
    assert rp.draft_pair(image, Image.fromarray(raw), NAMES, "color") is None


def test_no_relations_across_long_empty_gap_or_diagonal():
    labels = grid()
    labels[13:16, 14:17] = 3
    labels[labels == 2] = 4
    labels[13:16, 26:29] = 2
    assert pair(labels, "relation") is None
    labels[labels == 2] = 4
    labels[15:18, 21:24] = 2
    assert pair(labels, "relation") is None


def test_cli_needs_explicit_scope(toy):
    root, out, allow = toy
    args = ["--root", str(root), "--output", str(out), "--task", "color"]
    with pytest.raises(SystemExit):
        rp.main(args)
    with pytest.raises(SystemExit):
        rp.main(args + ["--allowlist", ""])
    assert not out.exists()


def test_distinct_originals_with_identical_center_are_duplicates(toy):
    root, out, allow = toy
    for i, stem in enumerate(allow.read_text().splitlines()):
        labels = grid()
        labels[13:16, 14:17] = 3
        image, mask = render(np.pad(labels, ((0, 0), (8, 8)), constant_values=4))
        arr = np.array(image)
        arr[:, :14] = i * 255
        Image.fromarray(arr).save(root / "images/training" / (stem + ".jpg"), quality=95)
        mask.save(root / "annotations/training" / (stem + ".png"))
    counts = rp.build(root, out, allow, "color")
    assert counts["duplicates"] == 1 and counts["pairs"] == 1
