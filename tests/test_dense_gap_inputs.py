"""Synthetic-only tests for archived K72 input authentication."""

import hashlib
import io

import numpy as np
import pytest
from PIL import Image

from lookwhere import dense_gap_inputs as inputs
from lookwhere.dense_hybrid import N, vacancies
from lookwhere.dense_ranked import METHODS, _audit_choices, audit_panel


def test_components_are_zero_based_four_connected_and_size_filtered():
    modes = np.zeros((37, 37), dtype=np.uint8)
    modes[0, :3] = 1
    modes[1, 3:6] = 1       # Diagonal contact only.
    modes[3, :2] = 2         # Too small.
    modes[5, :25] = 3
    modes[7, :26] = 4        # Too large.
    field = inputs._labels(modes).reshape(37, 37)
    assert field.dtype == np.int16
    assert np.all(field[0, :3] == 0)
    assert np.all(field[1, 3:6] == 1)
    assert np.all(field[5, :25] == 2)
    assert np.all(field[3] == -1) and np.all(field[7] == -1)
    assert np.count_nonzero(field >= 0) == 31
    assert np.all(inputs._labels(np.zeros_like(modes)) == -1)


def test_mask_bytes_and_patch_mode_void_tie(tmp_path):
    raster = np.zeros((518, 518), dtype=np.uint8)
    raster[:14, :42] = 1
    raster[:7, 42:56] = 1   # 98 void and 98 class-1 votes.
    path = tmp_path / "synthetic.png"
    Image.fromarray(raster).save(path)
    pin = hashlib.sha256(path.read_bytes()).hexdigest()
    field = inputs._mask_labels(path, pin)
    assert field[:4].tolist() == [0, 0, 0, -1]
    with pytest.raises(ValueError, match="mask"):
        inputs._mask_labels(path, "0" * 64)


def test_canonical_scene_ids_preserve_rows_and_aliases():
    assert inputs._scenes(["z", "a", "z", "d"]).tolist() == [2, 0, 2, 1]


@pytest.mark.parametrize("seed", [42, 43])
def test_replay_matches_independent_oracle_and_preserves_slots(seed):
    scores = np.random.default_rng(seed).normal(size=(5, N)).astype(np.float32)
    scores = np.round(scores, 1)
    original = scores.copy()
    row = inputs._replay(scores, "synthetic", seed)
    assert row.shape == (12, 72)
    np.testing.assert_array_equal(scores, original)
    audit_panel(row[None], ["synthetic"], seed)
    _audit_choices(row, scores, "synthetic", seed)
    for name, maps in (("soft", 4), ("matched", 1)):
        native = row[METHODS.index(name + "_native")]
        slots = vacancies(maps, 8)
        for arm in ("cap8", "rank8"):
            selected = row[METHODS.index(f"{name}_{arm}")]
            np.testing.assert_array_equal(np.flatnonzero(native != selected), slots)
            assert not np.isin(selected[slots], native).any()

    # A reordered fill can preserve the site set and still violate the study.
    bad = row.copy()
    bad[8, [16, 17]] = bad[8, [17, 16]]
    with pytest.raises(ValueError, match="ordering"):
        _audit_choices(bad, scores, "synthetic", seed)


def test_shard_authentication_and_physical_order():
    raw_scores = np.zeros((2, 5, N), dtype=np.float32)

    def pack(scores):
        stream = io.BytesIO()
        np.savez(stream, maps=scores, ids=["x", "y"], identity="cfg", rank=2)
        raw = stream.getvalue()
        return raw, hashlib.sha256(raw).hexdigest()

    raw, sha = pack(raw_scores)
    out = inputs._score_shard(raw, sha, "cfg", 2, ["x", "y"])
    np.testing.assert_array_equal(out, raw_scores)
    for identity, rank, ids in [
        ("bad", 2, ["x", "y"]), ("cfg", 3, ["x", "y"]),
        ("cfg", 2, ["y", "x"]),
    ]:
        with pytest.raises(ValueError):
            inputs._score_shard(raw, sha, identity, rank, ids)
    with pytest.raises(ValueError, match="Changed"):
        inputs._score_shard(raw, "0" * 64, "cfg", 2, ["x", "y"])
    for scores in (raw_scores.astype(np.float16), raw_scores[:, :4],
                   np.full_like(raw_scores, np.nan)):
        payload, pin = pack(scores)
        with pytest.raises(ValueError):
            inputs._score_shard(payload, pin, "cfg", 2, ["x", "y"])


def test_hit_totals_count_each_component_once_and_keep_empty_images():
    labels = np.full((4, N), -1, dtype=np.int16)
    for i, count in enumerate((0, 2, 3, 6)):
        labels[i, :3 * count] = np.repeat(np.arange(count), 3)
    sites = np.array([[0, 1, 3, 4, 6, 9, 20]] * 4)
    # Eligible rows hit three and four components. Only the last is crowded.
    assert inputs._hit_totals(labels, sites) == (7, 4)


@pytest.mark.parametrize("seed", [41, 44, True, "42"])
def test_reject_invalid_seed_before_archive_access(tmp_path, seed):
    with pytest.raises(ValueError, match="seed"):
        inputs.load_inputs(tmp_path, seed)
