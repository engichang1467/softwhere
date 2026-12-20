"""Post-study pixel audit. Batch-size drift is distinct from repeated-run stability."""

from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest

from lookwhere import dense_budget_drift as drift
from lookwhere.dense_stats import image_counts


def examples():
    a = np.array([[0, 1], [1, 0]], dtype=np.uint8)
    b = np.array([[0, 1], [0, 1]], dtype=np.uint8)
    target = np.array([[0, 1], [1, 255]], dtype=np.int64)
    ids = np.arange(16, dtype=np.int32)
    before = image_counts(a[None], target[None], 150)[0]
    checks = [sha256(ids.astype("<i8")).hexdigest(), sha256(b).hexdigest()]
    return [ids, (a, b), checks, ids.copy(), target, sha256(a).hexdigest(), before]


def test_drift_counts_valid_pixels_separately():
    data = examples()
    row, *delta = drift._compare(*data)
    assert delta == [2, 1, 0]
    out = drift.summarize(data[-1][None], row[None], np.array([delta]), area=4)
    assert out["all_pct"] == 50
    assert out["valid_pct"] == pytest.approx(100/3)
    assert out["b1_pixel"] == 100
    assert out["pixel_delta_pp"] == pytest.approx(-100/3)
    assert out["miou_delta_pp"] == -50
    assert out["masks_changed"] == 1 and out["sites_changed"] == 0
    data[3][0] = 20
    assert drift._compare(*data)[-1] == 1


@pytest.mark.parametrize("bad", ["sites", "b1", "b8", "label", "counts"])
def test_drift_requires_own_branch_identity(bad):
    data = examples()
    if bad == "sites":
        data[0][0] = 60
    elif bad == "b1":
        data[1][0][1, 1] = 1  # even a void pixel fails the complete-mask check
    elif bad == "b8":
        data[1][1][1, 1] = 0
    elif bad == "label":
        data[4][0, 0] = 255
    else:
        data[-1][0, 0] = 0
    with pytest.raises(ValueError):
        drift._compare(*data)


def test_drift_all_void_subgroup():
    a = np.zeros((2, 2, 150), dtype=np.int64)
    row = drift.summarize(a, a, np.array([[0, 0, 1], [3, 0, 0]]), area=4)
    assert row["valid_pct"] is None and "miou_delta_pp" not in row
    assert row["all_pct"] == 37.5 and row["p50"] == 1.5
    assert row["p95"] == pytest.approx(2.85) and row["maximum"] == 3


@pytest.mark.parametrize("delta", [[0, 0, 0], [2, 0, 0], [1, 2, 1], [3, 1, 0],
                                   [5, 5, 0], [2, 1, 2], [1, 1, -1], [1.5, 1, 0]])
def test_drift_rejects_impossible_counts(delta):
    data = examples()
    after = drift._compare(*data)[0]
    with pytest.raises(ValueError):
        drift.summarize(data[-1][None], after[None], np.array([delta]), area=4)


def test_drift_rejects_missing_passes():
    with pytest.raises(ValueError, match="Both scoring"):
        drift.prepare_drift(None, None, None, [], [], "new")


def test_source_revision_and_burst_binding(monkeypatch, tmp_path):
    args = SimpleNamespace(archives=tmp_path, seed=42, burst_group="source")
    info = {"role": "burst", "commit": "original", "inference_batch": 8}
    plan, proof = {"seed": 42}, {"receipts": ["proof"]}
    monkeypatch.setattr(drift, "confirmed", lambda *_a, **_k: (info, proof))
    monkeypatch.setattr(drift, "design", lambda *_a: (plan, info))
    monkeypatch.setattr(drift, "_read", lambda p: plan)
    monkeypatch.setattr(drift, "reference", lambda *_a: {})
    monkeypatch.setattr(drift, "check_passes", lambda roots, seed, source, rev, prev: rev)
    monkeypatch.setattr(drift, "collect_bursts", lambda *_a: {"receipts": ["proof"]})
    monkeypatch.setattr(drift, "_checksum", lambda p: "fingerprint")
    params = (args, {"ids": []}, None, [1, 2], ["a", "b"], "followup")
    _, _, cfg, revision, roots = drift.prepare_drift(*params)
    assert cfg["role"] == "drift" and cfg["inference_batch"] == [1, 8]
    assert revision == cfg["source_commit"] == "original"
    assert cfg["commit"] == "followup" and info["commit"] == "original"
    assert cfg["burst_sha256"] == "fingerprint"
    assert roots[-1] == tmp_path / "source" / "budget-42"
    proof["receipts"] = ["edited"]
    with pytest.raises(ValueError, match="receipts"):
        drift.prepare_drift(*params)
