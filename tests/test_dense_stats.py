"""Small CPU fixtures for pooled pixel counts and paired confirmation tests."""

import json

import numpy as np
import pytest
import torch

from dense_stats import TAIL, image_counts, miou, paired_latency, paired_miou, paired_miou_interactions


def test_streamed_counts_void_prediction_only_and_absent_classes():
    target = np.array([[[0, 1, 1], [2, 255, 255]], [[255] * 3] * 2, [[2] * 3] * 2], np.uint8)
    pred = np.array([[[0, 0, 1], [3, 255, -1]], [[1] * 3] * 2, [[2] * 3] * 2])
    rows = image_counts(pred, target, 5)
    assert rows.dtype == np.int64
    np.testing.assert_array_equal(rows, [
        [[1, 1, 0, 0, 0], [2, 2, 1, 1, 0]],
        [[0] * 5, [0] * 5],
        [[0, 0, 6, 0, 0], [0, 0, 6, 0, 0]],
    ])
    batches = [image_counts(torch.from_numpy(p), torch.from_numpy(t), 5)
               for p, t in zip(np.split(pred, 3), np.split(target, 3), strict=True)]
    np.testing.assert_array_equal(np.concatenate(batches), rows)
    assert miou(rows) == pytest.approx((.5 + .5 + 6 / 7 + 0) / 4)
    with pytest.raises(ValueError, match="void"):
        miou(rows[1:2])
    same = paired_miou(rows, rows, margin_pp=0)
    assert same["draws"] == 20_000 and same["tail"] == .003125
    assert same["candidate_absent_classes"] == same["reference_absent_classes"] == [4]
    assert same["adjusted_low_pp"] == same["gain_pp"] == 0
    assert same["passed"] is False
    json.dumps(same, allow_nan=False)


@pytest.mark.parametrize("pred,target,classes", [
    ([[[0]]], [[[1]]], 1), ([[[-1]]], [[[1]]], 2), ([[[255]]], [[[0]]], 2),
    ([[[0]]], [[[-1]]], 2), ([[[0.]]], [[[1]]], 2), ([[[0]]], [[[1.]]], 2),
    ([[0]], [[1]], 2), ([[[0]]], [[[0, 1]]], 2), ([], [], 2),
    ([[[1]]], [[[1]]], 0), ([[[1]]], [[[1]]], True), ([[[1]]], [[[1]]], 256),
])
def test_invalid_labels(pred, target, classes):
    with pytest.raises(ValueError):
        image_counts(pred, target, classes)


def _dense_iou(predictions, truth, ids):
    # Independent reference: accumulate pixel-level confusion across all masks.
    cm = np.zeros((4, 4), dtype=int)
    valid = truth[ids] != 255
    for pred in predictions:
        np.add.at(cm, (truth[ids][valid], pred[ids][valid]), 1)
    hits = cm.diagonal()
    union = cm.sum(0) + cm.sum(1) - hits
    return np.mean(hits[union > 0] / union[union > 0])


@pytest.mark.parametrize("groups", [None, ["z", "a", "z", "void"]])
def test_bootstrap_matches_dense_recomputation_for_native_draws_and_scenes(groups):
    truth = np.array([[[1, 0, 1]], [[2, 2, 1]], [[0, 255, 255]], [[255, 255, 255]]])
    candidate = np.array([[[1, 2, 1]], [[2, 2, 1]], [[1, 1, 1]], [[2, 1, 0]]])
    native = [np.zeros_like(truth), np.ones_like(truth), truth.copy()]
    a = image_counts(candidate, truth, 4)
    b = np.mean([image_counts(p, truth, 4) for p in native], axis=0)
    units = [[0], [1], [2], [3]] if groups is None else [[0, 2], [1], [3]]
    rng = np.random.default_rng(17)
    gains = []
    while len(gains) < 301:
        sample = rng.integers(len(units), size=len(units))
        ids = [i for j in sample for i in units[j]]
        if (truth[ids] != 255).any():
            gains.append(100 * (_dense_iou([candidate], truth, ids) - _dense_iou(native, truth, ids)))
    opts = dict(draws=301, seed=17, groups=groups)
    result = paired_miou(a, b, chunk_size=1, **opts)
    assert result == paired_miou(a, b, chunk_size=47, **opts)
    assert result["units"] == len(units)
    assert result["candidate_miou"] == pytest.approx(_dense_iou([candidate], truth, np.arange(4)))
    assert result["reference_miou"] == pytest.approx(_dense_iou(native, truth, np.arange(4)))
    assert result["gain_pp"] == pytest.approx(100 * (miou(a) - miou(b)))
    assert [result[k] for k in ("ci_low_pp", "ci_high_pp", "adjusted_low_pp")] == pytest.approx(
        np.quantile(gains, [.025, .975, .003125]))
    nominal = paired_miou(a, b, tail=0, **opts)
    assert nominal["adjusted_low_pp"] is nominal["passed"] is None
    assert nominal["ci_low_pp"] == result["ci_low_pp"]
    assert nominal["ci_high_pp"] == result["ci_high_pp"]


def test_clustered_interaction_matches_whole_cycle_pixel_recomputation():
    truth = np.array([[[0, 0, 1]], [[1, 1, 255]], [[0, 2, 2]], [[2, 1, 1]], [[255] * 3],
                      [[0, 1, 2]], [[2, 2, 255]], [[0, 0, 255]], [[255] * 3]])
    groups = [3, 1, 8, 1, 4, 3, 1, 8, 4]
    cycles = [[0, 5], [1, 3, 6], [2, 7], [4, 8]]  # last pair entirely void
    zero, one = np.zeros_like(truth), np.ones_like(truth)
    predictions = [truth, zero, one, np.full_like(truth, 2)]
    # The second source has variable but identical D1/D2 effects on every draw.
    tables = [image_counts(p, truth, 4) for p in predictions + [truth, zero] * 2]
    data = np.stack(tables, axis=1)
    results = paired_miou_interactions(data, groups=groups, draws=317, chunk_size=1)
    assert results == paired_miou_interactions(data, groups=groups, draws=317, chunk_size=53)
    assert results[1]["d1"]["ci_low_pp"] < results[1]["d1"]["ci_high_pp"]
    assert results[1]["interaction"] == dict(gain_pp=0., ci_low_pp=0., ci_high_pp=0.)

    def reference(indices):
        a, b, c, d = [_dense_iou([p], truth, indices) for p in predictions]
        return 100 * np.array([a - b, c - d, (c - d) - (a - b)])

    rng = np.random.default_rng(42)
    samples = []
    while len(samples) < 317:
        selected = rng.integers(4, size=4)
        indices = [i for cycle in selected for i in cycles[cycle]]
        if (truth[indices] != 255).any():
            samples.append(reference(indices))
    expected = np.vstack((reference(np.arange(len(truth))), np.quantile(samples, [.025, .975], axis=0)))
    for j, key in enumerate(("d1", "d2", "interaction")):
        row = results[0][key]
        assert [row["gain_pp"], row["ci_low_pp"], row["ci_high_pp"]] == pytest.approx(expected[:, j])


def test_clustered_interaction_requires_all_four_policies_on_identical_pixels():
    rows = np.ones((4, 4, 2, 1), dtype=int)
    for data, groups in ((rows, None), (rows, [1, 1]), (rows[:, :-1], [1, 1, 2, 2])):
        with pytest.raises(ValueError):
            paired_miou_interactions(data, groups=groups, draws=3)
    rows[0, -1] *= 2
    with pytest.raises(ValueError, match="valid pixel"):
        paired_miou_interactions(rows, groups=[1, 1, 2, 2], draws=3)


def test_strict_external_margin():
    # Reference has one error. 1 - 199/200 is exactly half a percentage point.
    perfect = np.array([[[200, 199], [200, 199]]])
    ref = np.array([[[199, 199], [200, 200]]])
    result = paired_miou(perfect, ref, draws=50, margin_pp=.5)
    assert result["gain_pp"] == result["adjusted_low_pp"] == .5
    assert result["passed"] is False
    assert paired_miou(perfect, ref, draws=50, margin_pp=0)["passed"] is True


def test_nominal_improvement_does_not_pass_adjusted_gate():
    # A draw misses all three reference failures with probability 1/64,
    # between the adjusted and nominal lower tails.
    truth = np.zeros((6, 1, 1), dtype=int)
    ref = truth.copy()
    ref[:3] = 1
    result = paired_miou(image_counts(truth, truth, 2), image_counts(ref, truth, 2),
                         margin_pp=np.float64(0))
    assert result["candidate_absent_classes"] == [1]
    assert result["reference_absent_classes"] == []
    assert result["ci_low_pp"] > 0 and result["adjusted_low_pp"] == 0
    assert result["passed"] is False
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("bad", [
    [], [[1], [1]], np.zeros((1, 2, 1)), np.zeros((2, 3, 4)),
    [[[-1], [1]]], [[[1], [0]]], [[[np.nan], [1]]], [[[1], [np.inf]]],
])
def test_invalid_counts(bad):
    with pytest.raises(ValueError):
        miou(bad)
    with pytest.raises(ValueError):
        paired_miou(bad, bad, draws=1)


def test_pair_validation():
    rows = np.array([[[1], [1]], [[2], [2]]])
    with pytest.raises(ValueError, match="valid pixel"):
        paired_miou(rows, rows[::-1])
    with pytest.raises(ValueError, match="shape"):
        paired_miou(rows, rows[:1])
    for options in (dict(groups=[0]), dict(groups=["a", None]), dict(groups=[1, np.nan]),
                    dict(draws=0), dict(chunk_size=False), dict(seed=-1), dict(tail=np.nan),
                    dict(tail=-.01), dict(tail=0, margin_pp=0), dict(margin_pp=np.inf)):
        with pytest.raises(ValueError):
            paired_miou(rows, rows, **options)


@pytest.mark.parametrize("wins,passes", [(24, False), (25, True)])
def test_latency_exact_order_bound_counts_ties_as_losses(wins, passes):
    ref = np.tile([1., 8., 10.], (32, 1))
    candidate = ref.copy()
    candidate[:wins] = [2., 4., 9.]
    result = paired_latency(candidate, ref)
    assert result["wins"] == wins
    assert result["adjusted_upper_ratio"] == (.5 if passes else 1.)
    assert result["passed"] is passes
    assert (result["p_value"] < TAIL) is passes
    json.dumps(result, allow_nan=False)


def test_latency_preserves_midpoint_between_adjacent_float32_times():
    candidate = np.ones((32, 2), dtype=np.float32)
    ref = candidate.copy()
    ref[:, 1] += np.finfo(np.float32).eps
    result = paired_latency(candidate, ref)
    assert result["wins"] == 32 and result["passed"]


def test_latency_also_requires_faster_pooled_median():
    candidate = np.repeat([1., 100., 200.], [12, 13, 7])[:, None]
    ref = np.repeat([2., 101., .1], [12, 13, 7])[:, None]
    result = paired_latency(candidate, ref)
    assert result["wins"] == 25 and result["adjusted_upper_ratio"] < 1
    assert result["pooled_median_ratio"] > 1 and not result["passed"]
    for bad in (candidate[:-1], candidate.ravel(), candidate[:, :0], -candidate, candidate * 0,
                candidate * np.inf, candidate * np.nan):
        with pytest.raises(ValueError):
            paired_latency(bad, bad)
    with pytest.raises(ValueError):
        paired_latency(candidate, np.ones((32, 2)))
