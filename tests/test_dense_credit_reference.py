"""Synthetic receipts and count tables only. No historical archives required."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pytest

from lookwhere import dense_credit_reference as ref
from lookwhere.dense_audit import digest


def _population():
    return [f"image{i}" for i in range(2019)], [f"scene{i % 2010}" for i in range(2019)]


@pytest.mark.parametrize("seed", [42, 43])
def test_controls_preserve_all_rows_and_deduplicate_components(monkeypatch, seed):
    keys, scenes = _population()
    # 810 crowded and 546 additional eligible images. Retain low-support rows.
    size = np.repeat([11, 10, 4, 3, 1, 0], [389, 421, 488, 58, 1, 662])
    labels = np.full((2019, 1369), -1, dtype=np.int16)
    for c in range(11):
        labels[size > c, 3*c:3*c+3] = c
    sites = np.broadcast_to(np.arange(72) * 2 + 100, (2019, 3, 72)).copy()
    # Multiple visits to component zero must never count as two hits.
    sites[:, :, :2] = [0, 2]
    small = (6555, 7171, 4122) if seed == 42 else (6542, 7171, 4122)
    crowded = (5136, 5559, 3304) if seed == 42 else (5123, 5559, 3304)
    for j, (all_hits, hits) in enumerate(zip(small, crowded, strict=True)):
        for offset, n, total in ((0, 810, hits), (810, 546, all_hits - hits)):
            quota = total // n + (np.arange(n) < total % n)
            for c in range(1, 7):
                sites[offset + np.flatnonzero(quota > c), j, c+1] = 3*c
    counts = np.zeros((2019, 3, 2, 150), dtype=np.int64)
    pixels = 488_668_796 // 2019 + (np.arange(2019) < 488_668_796 % 2019)
    for j in range(3):
        counts[:, j, :, j] = pixels[:, None]

    def score(root, ids, s):
        assert root == Path(f"archive/pr53-score{seed}/budget-{seed}")
        assert ids == keys and s == seed
        return sites, counts

    monkeypatch.setattr(ref, "_score", score)
    monkeypatch.setattr(ref, "_components", lambda path, k, g, s: labels)
    arms = ref.references(Path("archive"), keys, scenes, seed)
    assert tuple(arms) == ("frozen", "lookwhere", "grid")
    for j, a in enumerate(arms.values()):
        assert set(a) == {"intersection", "union", "correct", "pixels", "targets", "hits", "sites"}
        assert all(x.dtype.kind == "i" for x in a.values())
        np.testing.assert_array_equal(a["sites"], sites[:, j])
        np.testing.assert_array_equal(a["targets"], size)
        np.testing.assert_array_equal(a["correct"], pixels)
        np.testing.assert_array_equal(a["intersection"], counts[:, j, 0])
        assert a["hits"][1356:1358].tolist() == [1, 0]
        assert a["hits"][size >= 6].sum() == crowded[j]
    counts[0, 1, 1, 1] -= 1
    with pytest.raises(ValueError, match="Inconsistent"):
        ref.references(Path("archive"), keys, scenes, seed)
    counts[0, 1, 1, 1] += 1
    labels[0] = -1
    with pytest.raises(ValueError, match="population"):
        ref.references(Path("archive"), keys, scenes, seed)


@pytest.mark.parametrize("case", ["seed", "short", "duplicate", "group", "missing"])
def test_reject_wrong_population_before_loading(case):
    keys, scenes = _population()
    if case == "short":
        keys.pop()
    if case == "duplicate":
        keys[-1] = keys[0]
    if case == "group":
        scenes[-1] = "extra"
    if case == "missing":
        scenes[0] = ""
    with pytest.raises(ValueError, match="2019"):
        ref.references(Path("absent"), keys, scenes, 42.0 if case == "seed" else 42)


def test_component_cache_binds_names_even_if_group_numbers_match(monkeypatch):
    keys, scenes = ["b", "a", "c"], ["x", "y", "x"]
    labels = np.full((3, 1369), -1, dtype=np.int16)
    labels[1, :3] = 0
    data = BytesIO()
    np.savez(data, labels=labels, scene=np.array([0, 1, 0]))
    raw = data.getvalue()
    monkeypatch.setattr(Path, "read_bytes", lambda _: raw)
    monkeypatch.setitem(ref._CACHE, 42, sha256(raw).hexdigest())
    canonical = b"".join(digest([keys[i], scenes[i]]).encode() + labels[i].tobytes() for i in (1, 0, 2))
    monkeypatch.setattr(ref, "_CANONICAL", sha256(canonical).hexdigest())
    np.testing.assert_array_equal(ref._components(Path(), keys, scenes, 42), labels)
    with pytest.raises(ValueError, match="identity"):
        ref._components(Path(), keys, ["x", "z", "x"], 42)
    with pytest.raises(ValueError, match="alignment"):
        ref._components(Path(), keys, ["x", "x", "y"], 42)
    with pytest.raises(ValueError, match="cache"):
        ref._components(Path(), keys, scenes, 43)


@pytest.fixture
def score(monkeypatch):
    keys, _ = _population()
    keys = keys[:5]  # Only a few shard rows needed to check method indexing.
    info = dict(mode="budget-replay", role="score", commit=ref._COMMIT, seed=42, world_size=4,
                updates=0, inference_batch=1, distance=2, projection="dense", mask="eager_bounded",
                methods=list(ref.METHODS), budgets=ref.BUDGETS, profile_by_rank=[], calibrated=2019,
                calibration_order=digest(keys), reference_sha256=ref.PHYSICAL[42],
                probe_sha256=ref._READOUT[42], checkpoints=json.loads(ref.CHECKPOINTS.read_bytes()))
    n, m = len(keys), len(ref.METHODS)
    counts = np.zeros((n, m, 2, 150), dtype=np.int64)
    sites = np.tile(ref.grid(72), (n, m, 1))
    stamps = np.full((n, m), "a" * 64)
    panel = dict(sites=sites, counts=counts, masks=stamps, features=stamps)
    metrics = {"audit/exact": 1, "audit/verified": n*m}
    for j, name in enumerate(ref.METHODS):
        counts[:, j, :, j] = 8
        metrics[f"{name}/miou_pct"] = metrics[f"{name}/pixel_accuracy_pct"] = 100.0
    report = dict(metrics=metrics, panels=["a", "b", "c", "d"])
    monkeypatch.setattr(ref, "_checksum", lambda _: ref._SCORE[42])
    monkeypatch.setattr(ref, "confirmed", lambda root, device_check: (info, report))
    monkeypatch.setattr(ref, "read_shards", lambda *a: (panel, ["a", "b", "c", "d"]))
    return keys, info, report, panel


def test_fresh_k72_columns_instead_of_prefix_or_shortcut(score):
    keys, _, _, _ = score
    sites, counts = ref._score(Path(), keys, 42)
    assert sites.shape == (len(keys), 3, 72)
    assert counts[0, :, 0].argmax(1).tolist() == [4, 9, 14]


@pytest.mark.parametrize("case", ["pin", "identity", "batch", "readout", "role", "mask", "rank",
                                  "counts", "metric", "site", "grid"])
def test_wrong_receipts_and_predictions_fail_closed(score, case):
    keys, info, report, panel = score
    if case == "identity":
        keys.reverse()
    elif case == "batch":
        info["inference_batch"] = 8
    elif case == "readout":
        info["probe_sha256"] = ref._READOUT[43]
    elif case == "role":
        info["role"] = "smoke"
    elif case == "mask":
        info["mask"] = "checked"
    elif case == "rank":
        report["panels"].reverse()
    elif case == "counts":
        panel["counts"][0, 4, 1, 4] += 1
    elif case == "metric":
        report["metrics"]["soft72/miou_pct"] = 99
    elif case == "site":
        panel["sites"][0, 9, 0] = panel["sites"][0, 9, 1]
    elif case == "grid":
        panel["sites"][0, 14] = np.roll(ref.grid(72), 1)
    with pytest.raises(ValueError):
        ref._score(Path(), keys, 43 if case == "pin" else 42)
