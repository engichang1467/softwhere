"""Synthetic K72 panels with linked scenes, void pixels and rare classes."""

import json

import numpy as np
import pytest

from lookwhere.dense_credit_stats import paired
from lookwhere.dense_stats import image_counts


N = 2019
METRICS = ("miou", "pixel_accuracy", "crowded_recall", "small_recall")
BOUNDS = ("low", "high", "adj_low", "adj_high")


def panel(fit_seed):
    rng = np.random.default_rng(fit_seed)
    ids = [f"scene-{i}" for i in range(2010)]
    ids.extend(ids[:3] + ids[820:826])
    # Match #53's crowded and eligible populations, plus images with 1–2
    # targets. Linked pairs include 11 + 1 and 4 + 2 targets.
    targets = np.zeros(N, dtype=np.int16)
    targets[:1356] = [11]*389 + [10]*421 + [4]*488 + [3]*58
    targets[-9:] = [1, 2, 0, 2, 2, 0, 1, 0, 0]
    truth = rng.integers(2, size=(N, 1, 16))
    truth[::3, :, 8:] = 255
    truth[1500] = 255

    def arm(error, rare):
        pred = truth ^ (rng.random(truth.shape) < error)
        if rare:
            pred[0, 0, 0] = 2  # Prediction-only union absent in some resamples.
        counts = image_counts(pred, truth, 150)
        return dict(intersection=counts[:, 0], union=counts[:, 1], correct=counts[:, 0].sum(1),
                    pixels=(truth != 255).sum((1, 2)), hits=rng.integers(targets + 1), targets=targets.copy())

    return arm(.2, True), arm(.3, False), ids


@pytest.fixture(scope="module")
def sample():
    return panel(42)


def direct(arm, rows):
    # Only classes 0–2 occur in the fixture. Explicitly gather every image
    # each time its parent scene is selected, including duplicate scenes.
    inter = arm["intersection"][rows, :3].sum(0)
    union = arm["union"][rows, :3].sum(0)
    keep = union > 0
    hits, targets = arm["hits"][rows], arm["targets"][rows]
    crowded, small = targets >= 6, targets >= 3
    return 100 * np.array([(inter[keep] / union[keep]).mean(),
                           arm["correct"][rows].sum() / arm["pixels"][rows].sum(),
                           hits[crowded].sum() / targets[crowded].sum(),
                           hits[small].sum() / targets[small].sum()])


@pytest.mark.parametrize("fit_seed", [42, 43])
def test_whole_scene_intervals_match_explicit_resampling(fit_seed):
    a, b, ids = panel(fit_seed)
    members = {}
    for i, key in enumerate(ids):
        members.setdefault(key, []).append(i)
    groups = [members[key] for key in sorted(members)]
    rng = np.random.Generator(np.random.PCG64(42))
    diffs = []
    for draw in rng.integers(2010, size=(137, 2010)):  # Includes a partial final chunk.
        rows = np.array([i for j in draw for i in groups[j]])
        diffs.append(direct(a, rows) - direct(b, rows))
    bounds = np.quantile(diffs, [.025, .975, .025 / 2, 1 - .025 / 2], axis=0)
    left, right = direct(a, np.arange(N)), direct(b, np.arange(N))
    result = paired(a, b, ids, draws=len(diffs))
    assert set(result) == set(METRICS)
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    for j, key in enumerate(METRICS):
        row = result[key]
        assert set(row) == {"a", "b", "delta", *BOUNDS}
        assert all(type(v) is float for v in row.values())
        assert [row["a"], row["b"], row["delta"]] == pytest.approx(
            [left[j], right[j], left[j] - right[j]], abs=1e-12)
        assert [row[k] for k in BOUNDS] == pytest.approx(bounds[:, j], abs=1e-12)


def test_canonical_pairing_and_direction(sample):
    a, b, ids = sample
    result = paired(a, b, ids, draws=33, seed=43)
    order = np.random.default_rng(89).permutation(N)
    shuffled = [{k: x[order] for k, x in arm.items()} for arm in (a, b)]
    assert paired(*shuffled, [ids[i] for i in order], draws=33, seed=43) == result
    assert paired(a, b, ids, draws=33) != result
    reverse = paired(b, a, ids, draws=33, seed=43)
    same = paired(a, a, ids, draws=33, seed=43)
    for key, row in result.items():
        assert [same[key][k] for k in ("delta", *BOUNDS)] == [0.] * 5
        assert [reverse[key][k] for k in ("delta", *BOUNDS)] == pytest.approx(
            [-row[k] for k in ("delta", "high", "low", "adj_high", "adj_low")], abs=1e-12)


def test_shared_endpoints_match_pr53(sample):
    from lookwhere.dense_physical_stats import pooled, recall_draws
    from lookwhere.dense_stats import _bootstrap_scores

    a, b, ids = sample
    targets = a["targets"]
    for k, n, total in ((6, 810, 8489), (3, 1356, 10615)):
        assert ((targets >= k).sum(), targets[targets >= k].sum()) == (n, total)

    result = paired(a, b, ids, draws=41)
    _, scene = np.unique(ids, return_inverse=True)
    hits = np.column_stack((a["hits"], b["hits"]))
    counts = np.stack([np.stack([arm["intersection"], arm["union"]], axis=1) for arm in (a, b)], axis=1)
    draws = {
        "miou": 100 * _bootstrap_scores(pooled(counts, scene).astype(float), 41, 42, 128),
        "pixel_accuracy": recall_draws(np.column_stack((a["correct"], b["correct"])), a["pixels"], scene, 41),
    }
    for name, threshold in (("crowded_recall", 6), ("small_recall", 3)):
        eligible = targets >= threshold
        draws[name] = recall_draws(hits * eligible[:, None], targets * eligible, scene, 41)
    for metric, values in draws.items():
        ci = np.quantile(values[:, 0] - values[:, 1], [.025, .975])
        assert [result[metric]["low"], result[metric]["high"]] == pytest.approx(ci, abs=1e-12)


@pytest.mark.parametrize("option", [{"draws": 0}, {"draws": 1.5}, {"draws": True},
                                    {"seed": -1}, {"seed": False}])
def test_invalid_draw_settings(sample, option):
    with pytest.raises(ValueError):
        paired(*sample, **option)


def test_invalid_scene_panel(sample):
    a, b, ids = sample
    for bad in (ids[:-1], ids[:-1] + ["new"], ids[:-1] + [0], ids[:-1] + [""], ids[:-1] + ["  "]):
        with pytest.raises(ValueError, match="scene"):
            paired(a, b, bad, draws=2)


@pytest.mark.parametrize("field,change", [
    ("intersection", lambda x: x[:, :-1]),
    ("union", lambda x: x.astype(float)),
    ("correct", lambda x: x[:, None]),
    ("pixels", lambda x: x[:-1]),
    ("hits", lambda x: x.astype(bool)),
    ("targets", lambda x: -x),
    ("pixels", lambda x: np.full_like(x, 2**64 - 1, dtype=np.uint64)),
    ("hits", lambda x: x + 1),
    ("intersection", lambda x: x + 1),
    ("union", lambda x: x + 1),
    ("correct", lambda x: x + 1),
])
def test_invalid_counts(sample, field, change):
    a, b, ids = sample
    with pytest.raises(ValueError):
        paired(a, {**b, field: change(b[field])}, ids, draws=2)


def test_unpaired_or_empty_counts(sample):
    a, b, ids = sample
    with pytest.raises(ValueError, match="union"):
        paired({k: x for k, x in a.items() if k != "union"}, b, ids, draws=2)
    # Matching grand totals cannot excuse different denominators per image.
    for field, columns in (("pixels", ("intersection", "union", "correct", "pixels")),
                           ("targets", ("targets", "hits"))):
        changed = {k: x[::-1] if k in columns else x for k, x in b.items()}
        with pytest.raises(ValueError, match=f"Unpaired per-image {field}"):
            paired(a, changed, ids, draws=2)
    no_crowd = dict(a, targets=np.full(N, 5), hits=np.ones(N, dtype=int))
    with pytest.raises(ValueError, match="denominator"):
        paired(no_crowd, no_crowd, ids, draws=2)
    for columns in (("intersection", "union", "correct", "pixels"), ("targets", "hits")):
        empty = {k: np.zeros_like(x) if k in columns else x for k, x in a.items()}
        with pytest.raises(ValueError, match="denominator"):
            paired(empty, empty, ids, draws=2)
