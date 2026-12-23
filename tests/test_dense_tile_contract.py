"""End-to-end binding checks for the preflight, score and evidence interfaces."""

import copy
import gzip
from hashlib import sha256
import json

import numpy as np
import pytest

from lookwhere.dense_tile_contract import (
    PINS, REPORT, TILE, config, order, score_row, verify_scope,
)
from lookwhere.dense_tile_run import check_panel
from lookwhere.dense_tile_screen import certificate, previous, require_screen


def sample(seed=42, arm="smoke"):
    jobs = order(seed, arm)
    cfg = config(seed, arm, {k: "7" * (40 if k == "commit" else 64) for k in PINS})
    scores = {"eval/" + k: 33. for k in REPORT}
    m = {} if arm == "smoke" else scores.copy()
    scores["eval/images"] = 8 if arm == "smoke" else 2019
    rows = [score_row(i, name, scores, 4.) for i, name in enumerate(jobs)]
    count = scores["eval/images"] * len(rows)
    m.update({"eval/images": count, "eval/images_s": scores["eval/images"] / 4.,
              "eval/wall_s": 4. * len(rows), "audit/exact": 1, "audit/requests": count})
    return cfg, m, {"score": rows}


@pytest.mark.parametrize("seed", (42, 43))
@pytest.mark.parametrize("arm", TILE.cells)
def test_score_job(seed, arm):
    cfg, metrics, hist = sample(seed, arm)
    verify_scope(cfg, metrics, hist)
    expected = list(range(7))[::1 if seed == 42 else -1] if arm == "smoke" else [TILE.arms.index(arm)]
    assert [r["policy"] for r in hist["score"]] == expected
    assert cfg["updates"] == 0
    assert cfg["profile_method"] == ("soft" if arm == "smoke" else arm)


@pytest.mark.parametrize("seed,arm", [(42., "smoke"), (44, "native"), (43, "targets"), (43, "soft72")])
def test_no_train_alias(seed, arm):
    with pytest.raises(ValueError):
        sample(seed, arm)


@pytest.mark.parametrize("field,value", [
    ("world_size", 1), ("inference_batch", True), ("study", "pr57"), ("input_dtype", "bfloat16"),
    ("commit", "1234"), ("profile_method", "grid"), ("capacity_sha256", ""), ("name", "secret"),
])
def test_sealed_config(field, value):
    cfg, metrics, hist = sample()
    cfg[field] = value
    with pytest.raises(ValueError):
        verify_scope(cfg, metrics, hist)


@pytest.mark.parametrize("field,value", [
    ("eval/images", 2018), ("eval/images_s", 0.), ("eval/wall_s", float("nan")),
    ("audit/requests", 0), ("eval/miou_pct", 47.), ("eval/crowded_recall_pct", float("inf")),
    ("audit/exact", True), ("example_ids", 1),
])
def test_sealed_metrics(field, value):
    cfg, metrics, hist = sample(43, "soft")
    metrics[field] = value
    with pytest.raises(ValueError):
        verify_scope(cfg, metrics, hist)


def test_no_swap_or_per_image_metadata():
    cfg, metrics, hist = sample()
    bad = copy.deepcopy(hist)
    bad["score"][0]["policy"] = 1
    with pytest.raises(ValueError):
        verify_scope(cfg, metrics, bad)
    hist["score"][1]["path"] = 0
    with pytest.raises(ValueError):
        verify_scope(cfg, metrics, hist)


@pytest.mark.parametrize("field", ["sites", "features", "masks", "counts"])
def test_all_four_physical_witnesses(field):
    ref = {"sites": np.zeros((2019, 72)), "features": np.zeros(2019),
           "masks": np.zeros(2019), "counts": np.zeros((2019, 2, 1))}
    got = {k: v[:8].copy() for k, v in ref.items() if k != "counts"}
    got["intersection"], got["union"] = np.zeros((8, 1)), np.zeros((8, 1))
    check_panel(got, ref)
    ref[field][7] = 1
    with pytest.raises(ValueError, match=field):
        check_panel(got, ref)


def test_geometry_and_previous(tmp_path):
    fields = dict(targets=np.array([2]), center_hits=np.array([1]), reachable=np.array([2]), maximum=np.array([2]))
    references = {"grid": dict(hits=np.array([1]), targets=np.array([2]))}
    assert certificate(fields, references).tolist() == [[2, 1, 2, 2]]
    with pytest.raises(ValueError):
        certificate(dict(fields, maximum=np.array([3])), references)
    path = tmp_path / "wrong.gz"
    path.write_bytes(gzip.compress(json.dumps(dict(commit="old")).encode()))
    with pytest.raises(ValueError, match="receipt"):
        previous(path, "7" * 64)
    with pytest.raises(ValueError, match="Incompatible"):
        previous(path, sha256(path.read_bytes()).hexdigest())


def test_preflight_guard():
    good = {"pass": True, "low": .01, "delta": .5}
    result = {"pass": True, "by_seed": {"42": good.copy(), "43": good.copy()}}
    screen = dict(commit="1" * 40, draws=20_000, bootstrap_seed=42,
                  predecessor_sha256="2" * 64, geometry=result)
    require_screen(screen, "1" * 40)
    with pytest.raises(ValueError):
        require_screen(screen, "3" * 40)
    result["by_seed"]["43"]["low"] = 0.
    with pytest.raises(ValueError):
        require_screen(screen, "1" * 40)


def test_score_clock(tmp_path):
    from lookwhere.dense_tile_windows import windows

    cfg, metrics, history = sample(42, "native")

    def put(name, obj):
        blob = json.dumps(obj).encode()
        (tmp_path / name).write_bytes(blob)
        return sha256(blob).hexdigest()

    done = dict(config=cfg, metrics=metrics, history_sha256=put("history.json", history),
                windows_sha256=put("score-windows.json", [[100., 104.]]))
    put("complete.json", done)
    readings = [dict(unix=float(i), duty_pct=[i % 10] * 4, tensorcore_pct=[2] * 4, hbm_pct=[3] * 4)
                for i in range(98, 111)]
    path = tmp_path / "monitor.jsonl"
    path.write_text("".join(json.dumps(v) + "\n" for v in readings))
    assert windows(tmp_path)[1]["samples"] == 4
    path.write_text(json.dumps(readings[0]) + "\n")
    with pytest.raises(ValueError, match="Incomplete"):
        windows(tmp_path)
    put("score-windows.json", [[120., 124.]])
    with pytest.raises(ValueError, match="changed"):
        windows(tmp_path)


def test_scene_swapped_reference_fails(monkeypatch):
    from lookwhere import dense_tile_capacity as cap
    from lookwhere import dense_tile_screen as sc
    from lookwhere import dense_tile_stats as stats
    from pathlib import Path

    same = dict(targets=np.array([2, 2]), center_hits=np.array([1, 1]),
                reachable=np.array([2, 2]), maximum=np.array([2, 2]))
    monkeypatch.setattr(sc, "load_overlap", lambda *a, **k: {})
    monkeypatch.setattr(sc, "_common", lambda *a: ([], ["a", "b"], ["x", "y"], {}))
    monkeypatch.setattr(sc, "component_grid", lambda *a: None)
    monkeypatch.setattr(cap, "capacity", lambda *_: same)
    monkeypatch.setattr(stats, "geometry", lambda *a, **k: {"pass": True})
    monkeypatch.setattr(sc, "references", lambda base, keys, scenes, seed: {
        "lookwhere": dict(hits=np.array([2, 1] if seed == 42 else [1, 2])),
        "grid": dict(hits=same["center_hits"], targets=same["targets"])})
    with pytest.raises(ValueError, match="geometry"):
        sc.measure(Path("."))
