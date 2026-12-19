"""Synthetic ADE label grids only. No dataset or model access."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from lookwhere import dense_coverage as coverage
from lookwhere.dense_data import DensePair
from lookwhere.transfer_stats import paired_gain


def _records(monkeypatch, masks):
    # Exercise the actual PIL patch transform with in-memory 37x37 label images.
    monkeypatch.setattr(coverage, "Image", SimpleNamespace(open=lambda path: Image.fromarray(masks[path.stem])))
    return [DensePair(key, Path(key + ".jpg"), Path(key + ".png")) for key in reversed(masks)]


@pytest.fixture
def sample(monkeypatch):
    masks = {}
    for name, n in zip("abcd", (6, 8, 3, 2)):
        mask = np.zeros((37, 37), dtype=np.uint8)
        mask[:2*n:2, :3] = 1
        masks[name] = mask

    def sites(one, two=0):
        picks = [74 * i for i in range(one)] + [74 * i + 2 for i in range(two)]
        return picks + list(range(1200, 1200 + 72 - len(picks)))

    methods = ("random", "lookwhere", "t243_d2", "lookwhere_nms", "t242_d2")
    rows = [[sites(0), sites(1, 1), sites(0), sites(6, 2), sites(5)],
            [sites(0), sites(4, 3), sites(0), sites(7, 2), sites(2, 1)],
            [sites(1), sites(3), sites(0), sites(2), sites(3, 2)],
            [sites(2)] * len(methods)]
    merged = dict(methods=methods, ids=np.array(list(masks)), sites=np.asarray(rows, dtype=np.int16))
    return merged, _records(monkeypatch, masks)


def test_pooled_scope_controls_and_historical_paired_intervals(sample):
    merged, records = sample
    report = coverage.analyze_coverage(merged, records, 42)
    json.dumps(report, allow_nan=False)
    assert (report["eligible_images"], report["components"]) == (3, 17)
    assert (report["crowded_images"], report["crowded_components"]) == (2, 14)
    assert report["historical_scope_matches"] is None
    assert tuple(report["methods"]) == merged["methods"]
    assert report["methods"]["random"]["hits"] == 1
    head = report["methods"]["t242_d2"]
    assert (head["hits"], head["two_site_hits"]) == (10, 3)
    assert head["crowded_recall_pct"] == 50
    assert head["crowded_two_site_recall_pct"] == pytest.approx(100 / 14)
    order = report["ordering"]
    assert order["any_hit"]["observed"] and not order["two_site"]["observed"]
    first, second = order["any_hit"]["contrasts"]
    assert first["gain_pp"] == pytest.approx(600 / 14)
    assert first["positive_frequency"] == 1
    assert second["higher"] == first["lower"] == "t242_d2"
    # Historical reference pools all images including the two zero denominators.
    totals = torch.tensor([6, 8, 0, 0])
    expected = paired_gain(dict(queries=totals, correct=torch.tensor([1, 4, 0, 0])),
                           dict(queries=totals, correct=torch.tensor([5, 2, 0, 0])), draws=20_000)
    assert second["gain_pp"] == expected["gain_pp"]
    assert second["ci95_pp"] == [expected["ci_low_pp"], expected["ci_high_pp"]]
    assert second["lower98_75_pp"] == second["lower95_pp"] == -25
    assert 0 < second["tie_frequency"] < second["positive_frequency"] < 1
    assert order["any_hit"]["ordering_frequency"] == second["positive_frequency"]
    assert order["two_site"]["ordering_frequency"] == 0


def test_seed_specific_head_and_same_paired_draws_for_custom_count(sample):
    merged, records = sample
    result = coverage.analyze_coverage(merged, records, 43, draws=53)
    assert result == coverage.analyze_coverage(merged, records[::-1], 43, draws=53)
    order = result["ordering"]
    assert order["draws"] == 53 and order["bootstrap_seed"] == 42
    assert order["any_hit"]["contrasts"][1]["higher"] == "t243_d2"
    assert not order["any_hit"]["observed"]
    assert order["any_hit"]["ordering_frequency"] == 0
    other = coverage.analyze_coverage(dict(merged, sites=merged["sites"][:, :, :16]), records, 42)
    assert other["k"] == 16 and other["ordering"] is None


def test_adjustment_uses_one_sided_four_contrast_tail_excluding_point_estimate():
    # Bootstrap gains of 0..100 pp give distinct exact quantiles at each tail.
    totals = np.zeros((102, 4), dtype=int)
    totals[:, 0] = 100
    totals[0, 1] = 75
    totals[1:, 1] = np.arange(101)
    gain = coverage._ordering(totals, ("d2", "head", "lw"))["contrasts"][0]
    assert gain["gain_pp"] == 75 and gain["lower98_75_pp"] == 1.25
    assert gain["ci95_pp"] == [2.5, 97.5] and gain["lower95_pp"] == 5


def test_nonvoid_four_connected_inclusive_component_limits(monkeypatch):
    mask = np.zeros((37, 37), dtype=np.uint8)
    mask[0, :3] = mask[1, 3:6] = 1  # diagonal contact only
    mask[3, :25] = 150
    mask[5, :26] = mask[7, :2] = 2  # too large and too small
    records = _records(monkeypatch, {"x": mask})
    merged = dict(ids=["x"], methods=["grid"], sites=np.array([[[0, 1, 40, 42, 111]]]))
    result = coverage.analyze_coverage(merged, records, 42)
    assert result["components"] == 3 and result["crowded_components"] == 0
    assert result["methods"]["grid"]["two_site_hits"] == 2
    assert result["methods"]["grid"]["crowded_recall_pct"] is None
    mask.fill(0)
    empty = coverage.analyze_coverage(merged, records, 42)
    assert empty["methods"]["grid"]["recall_pct"] is None
    json.dumps(empty, allow_nan=False)


def test_bad_pairing_and_invalid_selections_fail(sample):
    merged, records = sample
    for ids, pairs in [(list("aabc"), records), (list("abcx"), records),
                       (merged["ids"], records[:-1]), (merged["ids"], records + records[:1])]:
        with pytest.raises(ValueError, match="IDs"):
            coverage.analyze_coverage(dict(merged, ids=ids), pairs, 42)
    for value in (-1, 1369, merged["sites"][0, 0, 1]):
        sites = merged["sites"].copy()
        sites[0, 0, 0] = value
        with pytest.raises(ValueError, match="sites"):
            coverage.analyze_coverage(dict(merged, sites=sites), records, 42)
    for seed, draws in ((41, 1), (42, 0)):
        with pytest.raises(ValueError):
            coverage.analyze_coverage(merged, records, seed, draws=draws)
