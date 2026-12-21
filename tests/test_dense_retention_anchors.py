"""Synthetic fit crops only. No external inputs, cache files or accelerator use."""

from hashlib import sha256
import json

import numpy as np
from PIL import Image
import pytest
import torch

from lookwhere.dense_gap_inputs import _labels
from lookwhere.dense_hybrid import native
from lookwhere.dense_retention_anchors import (
    _component_labels, anchors, summarize_anchors, validate_anchors,
)
from lookwhere.transfer_data import _patch_modes


def _raw(cells):
    return cells.repeat(14, axis=-2).repeat(14, axis=-1)


def _training(raw):
    return np.where(raw == 0, 255, raw.astype(np.int16) - 1).astype(np.uint8)


def test_equivalent_to_official_labels_with_void_and_class_ties():
    cells = np.zeros((37, 37), np.uint8)
    cells[0, :3] = 1
    cells[2, :3] = 1
    cells[4, :25] = 150
    cells[6, :26] = 150
    cells[8, :3] = cells[9, 3:6] = 3  # Diagonal contact is not four-connectivity.
    raw = _raw(cells)
    raw[:7, :14] = 0  # Void wins 98:98. The remaining two cells do not qualify.
    raw[28:35, :14] = 150  # Raw 1 wins 98:98, preserving a three-cell component.
    expected = _labels(_patch_modes(Image.fromarray(raw)))
    actual = _component_labels(_training(raw))
    np.testing.assert_array_equal(actual, expected)
    grid = actual.reshape(37, 37)
    assert (grid[0] == -1).all() and (grid[2, :3] == 0).all()
    assert (grid[4, :25] >= 0).all() and (grid[6] == -1).all()
    assert grid[8, 0] != grid[9, 3] and grid[8, 0] >= 0 and grid[9, 3] >= 0


def _batch():
    cells = np.zeros((8, 37, 37), np.uint8)
    cells[0, 0, :3] = 150
    cells[0, 0, 32:] = 1  # Hits ranked 16, 17 and 18, spanning two owners.
    cells[0, 2, 9:12] = 2
    cells[0, 10:15:2, :3] = 3
    cells[1] = cells[0]
    cells[1, 14] = 0  # Five eligible components.
    cells[2, 10:21:2, :3] = 1  # Crowded, with no hits.
    cells[3, 0, :11] = 1  # Six equal weights, unchanged by any shuffle.
    cells[3, 10:19:2, :3] = 3
    target = torch.from_numpy(_training(_raw(cells)))
    maps = -torch.arange(1, 5)[:, None] * torch.arange(1369)[None, :] * 1e-4
    maps = maps.repeat(8, 1, 1).requires_grad_()
    sites = np.stack([native(row) for row in maps.detach().numpy()])
    keys = [f"synthetic/α-{i}" for i in range(8)]
    return maps, sites, target, keys


def _expected_shuffle(expected, keys, seed):
    shuffled = np.zeros_like(expected)
    for i, key in enumerate(keys):
        for start in range(0, 72, 6):
            payload = f'["{key}",{seed},{start // 18},{start % 18 // 6}]'.encode()
            rng = np.random.Generator(np.random.PCG64(int(sha256(payload).hexdigest(), 16)))
            shuffled[i, start:start+6] = expected[i, start + rng.permutation(6)]
    return shuffled


@pytest.mark.parametrize("seed", [42, 43])
def test_anchors_owner_logp_crowded_mass_and_shuffle(seed):
    maps, sites, target, keys = _batch()
    data = anchors(maps, sites, target, keys, seed)
    assert validate_anchors(data, keys, seed) is None
    assert maps.grad is None
    assert set(data) == {"anchor_sites", "anchor_logp", "anchor_mass", "shuffled_mass", "anchor_count"}
    np.testing.assert_array_equal(data["anchor_count"], [3, 0, 0, 1, 0, 0, 0, 0])
    expected = np.zeros_like(sites, dtype=np.float32)
    expected[0, :2] = .5
    expected[0, 16:19] = 1/3
    expected[0, 24] = 1
    expected[3, :6] = 1/6
    np.testing.assert_array_equal(data["anchor_mass"], expected)
    assert not np.shares_memory(sites, data["anchor_sites"])
    owner = torch.arange(72) // 18
    full = torch.log_softmax(maps.detach() / .25, dim=-1)
    wanted = full[torch.arange(8)[:, None], owner, torch.from_numpy(sites)]
    np.testing.assert_array_equal(data["anchor_logp"], wanted.numpy())
    shuffled = _expected_shuffle(expected, keys, seed)
    np.testing.assert_array_equal(data["shuffled_mass"], shuffled)
    result = summarize_anchors(data)
    assert "synthetic" not in json.dumps(result, allow_nan=False)
    assert (result["images"], result["positive_images"], result["components"], result["hits"]) == (8, 2, 4, 12)
    assert result["mass"] == pytest.approx(4)
    assert result["mass"] == result["shuffled_mass"]
    assert result["overlap_mass"] + result["moved_mass"] == pytest.approx(result["mass"])
    assert result["overlap_hits"] == np.count_nonzero(expected * shuffled)
    assert result["unchanged_hits"] == np.count_nonzero((expected > 0) & (expected == shuffled))
    assert result["unchanged_positive_images"] == 1
    assert result["bands"] == 96 and result["unchanged_positive_bands"] >= 1


def test_all_owner_bands_against_official_components():
    maps, sites, _, keys = _batch()
    cells = np.zeros((37, 37), np.uint8)
    for site in sites[0, ::6]:
        y, x = divmod(int(site), 37)
        left = max(0, min(34, x - 1))
        cells[y, left:left + 3] = 1
    raw = _raw(cells)
    labels = _labels(_patch_modes(Image.fromarray(raw)))
    target = torch.from_numpy(_training(raw)).expand(8, -1, -1)
    data = anchors(maps, sites, target, keys, 43)
    validate_anchors(data, keys, 43)
    expected = np.zeros_like(sites, dtype=np.float32)
    for label in range(12):
        hit = labels[sites[0]] == label
        assert hit.any()
        expected[:, hit] = 1 / hit.sum()
    np.testing.assert_array_equal(data["anchor_mass"], expected)
    np.testing.assert_array_equal(data["shuffled_mass"], _expected_shuffle(expected, keys, 43))
    summary = summarize_anchors(data)
    assert summary["components"] == summary["positive_bands"] == 8 * 12
    assert summary["unchanged_bands"] == summary["unchanged_positive_bands"]


def test_zero_mass_and_frozen_score_ties():
    maps, sites, target, keys = _batch()
    maps = torch.zeros_like(maps)
    data = anchors(maps, sites, target.fill_(255), keys, 42)
    validate_anchors(data, keys, 42)
    assert summarize_anchors(data)["moved_mass"] == 0
    assert not data["anchor_count"].any()
    sites[0, :2] = sites[0, 1::-1]
    with pytest.raises(ValueError, match="ordered"):
        anchors(maps, sites, target, keys, 42)


def test_legal_row_reordering_keeps_keyed_permutations():
    maps, sites, target, keys = _batch()
    data = anchors(maps, sites, target.long(), keys, 43)
    reordered = {k: v[::-1] for k, v in data.items()}
    validate_anchors(reordered, keys[::-1], 43)
    with pytest.raises(ValueError, match="placement"):
        validate_anchors(reordered, keys, 43)
    with pytest.raises(ValueError, match="placement"):
        validate_anchors(data, keys, 42)


@pytest.mark.parametrize("fault", ["nonfinite", "sites", "log_order", "count", "ratio", "split",
                                  "wrong_band", "location", "dtype", "extra", "keys"])
def test_reject_corrupt_shard(fault):
    maps, sites, target, keys = _batch()
    data = anchors(maps, sites, target, keys, 42)
    mass, shuffled = data["anchor_mass"], data["shuffled_mass"]
    if fault == "nonfinite":
        data["anchor_logp"][0, 0] = np.nan
    elif fault == "sites":
        data["anchor_sites"][0, 1] = 0
    elif fault == "log_order":
        data["anchor_logp"][0, :2] = data["anchor_logp"][0, 1::-1]
    elif fault == "count":
        data["anchor_count"][0] += 1
    elif fault == "ratio":
        mass[0, :2] = [.3, .7]
    elif fault == "split":
        mass[0, 0] = .25
    elif fault == "wrong_band":
        shuffled[0, :12] = np.roll(shuffled[0, :12], 6)
    elif fault == "location":
        shuffled[0, :6] = np.roll(shuffled[0, :6], 1)
    elif fault == "dtype":
        data["anchor_sites"] = sites.astype(np.int32)
    elif fault == "extra":
        data["unknown"] = mass
    else:
        keys[0] = keys[1]
    with pytest.raises(ValueError):
        validate_anchors(data, keys, 42)


def test_reject_invalid_training_masks():
    maps, sites, target, keys = _batch()
    for bad in (target.float(), target[:, :-1], target.fill_(150), target.long().fill_(-1)):
        with pytest.raises(ValueError):
            anchors(maps, sites, bad, keys, 42)
