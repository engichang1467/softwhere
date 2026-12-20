"""Regression checks for cached K=72 image/layout assignment effects."""

import hashlib

import numpy as np
import pytest

from lookwhere.dense_conditioning import (
    _clusters, _combine, _layouts, _paired, _policies, analyze, decision,
)


def test_three_cycle_and_aliases_form_linked_units():
    ids = list("abcdefghi")
    donors = dict(zip(ids, "bcaedgfih", strict=True))
    scenes = dict(zip(ids, "123344567", strict=True))
    units, stats = _clusters(ids, donors, scenes)
    assert stats == dict(units=2, largest=7, scenes=7, pairs=3, triples=1, component_sizes={"2": 1, "7": 1})
    assert len(set(units[:7])) == 1 and units[7] == units[8] != units[0]
    with pytest.raises(ValueError, match="same-scene"):
        _clusters(ids, donors, dict(scenes, b="1"))
    with pytest.raises(ValueError, match="permutation"):
        _clusters(ids, dict(donors, a="c"), scenes)
    with pytest.raises(ValueError, match="self-free"):
        _clusters(ids, dict(donors, a="a", c="b"), scenes)


def test_verify_oriented_order_and_fixed_grid():
    # Three disjoint D2 layouts. Reversing this cycle is a valid permutation
    # but assigns every image to the wrong donor.
    base = (np.arange(72) // 12 * 74 + np.arange(72) % 12 * 2).astype("<i2")
    sites = np.stack([base, base + 1, base + 37])
    names = ["grid"]
    panels = [np.tile(base, (3, 1))]
    for sources in _policies(43).values():
        for source in sources:
            names.extend([source, source + "_reassigned"])
            panels.extend([sites, sites[[1, 2, 0]]])
    stack = np.stack(panels, axis=1)
    result = _layouts(names, stack, [1, 2, 0], 43)
    assert len(result) == 6 and result["t243_d2"]["mean_shared_sites"] == 0
    with pytest.raises(ValueError, match="Incorrect ordered"):
        _layouts(names, stack, [2, 0, 1], 43)
    stack[2, 2] = stack[2, 2, ::-1]
    with pytest.raises(ValueError, match="Incorrect ordered"):
        _layouts(names, stack, [1, 2, 0], 43)
    stack[2, 0] = stack[2, 0, ::-1]
    with pytest.raises(ValueError, match="Grid"):
        _layouts(names, stack, [1, 2, 0], 43)


def test_pooled_class_support_reversal_and_alignment_without_superiority():
    # Two ordinary classes and one absent class. Matched and SoftWhere tie
    # on own images. The positive interaction is entirely a donor deficit.
    correct = np.array([[3, 1, 3, 2], [4, 1, 4, 3], [2, 1, 2, 1], [3, 2, 3, 2]])
    row = np.zeros((4, 4, 2, 3), dtype=int)
    row[:, :, 0, :2] = correct[..., None]
    row[:, :, 1, :2] = 8 - correct[..., None]
    reverse, equal = row[:, [1, 0, 3, 2]], row[:, [0, 0, 2, 2]]
    panels = np.stack([row, reverse, equal, row], axis=1)
    a, b, zero, repeated = _paired(panels, ["x", "x", "y", "y"], 300)
    assert repeated == a
    assert a["miou_pct"]["soft_own"] == pytest.approx(100 * 12 / 20)
    effects = a["contrasts_pp"]
    assert effects["own_gap"]["gain_pp"] == 0
    assert effects["interaction"]["gain_pp"] == pytest.approx(100 * (8 / 24 - 5 / 27))
    for key in ("soft_gain", "matched_gain", "interaction"):
        assert all(value == 0 for value in zero["contrasts_pp"][key].values())
        assert effects[key]["gain_pp"] == -b["contrasts_pp"][key]["gain_pp"]
        assert effects[key]["ci_low_pp"] == -b["contrasts_pp"][key]["ci_high_pp"]
    # Each possible cluster occurs twice in at least 2.5% of these draws.
    # Splitting the groups changes the endpoints.
    assert effects["soft_gain"]["ci_high_pp"] == pytest.approx(100 * (7 / 9 - 2 / 14))
    assert effects["soft_gain"]["ci_low_pp"] == pytest.approx(100 * (5 / 11 - 3 / 13))


def test_eight_bound_conjunction_requires_both_seeds_and_readouts():
    def panel():
        return {"native": {"contrasts_pp": {k: {"ci_low_pp": 0.001} for k in ("soft_gain", "interaction")}}}

    seeds = {s: dict(seed=s, results={"shared": panel(), "dense": panel()}) for s in (42, 43)}
    assert decision(seeds) == dict(advance=True, positive=8, required=8)
    row = seeds[43]["results"]["dense"]["native"]["contrasts_pp"]["interaction"]
    row["ci_low_pp"] = 0
    assert decision(seeds) == dict(advance=False, positive=7, required=8)
    row["ci_low_pp"] = np.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        decision(seeds)
    del seeds[43]["results"]["dense"]
    with pytest.raises(ValueError, match="both"):
        decision(seeds)


def test_reject_wrong_manifest_before_loading_inputs(tmp_path):
    path = tmp_path / "quality.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="manifest"):
        analyze([], [], {}, path)


def test_validate_pixel_counts_site_order_and_archived_scores():
    methods = ("lookwhere", "t242_d2", "lookwhere_nms", "grid", "lookthere_fixed")
    sites = np.tile(np.arange(72, dtype="<i2"), (3, len(methods), 1))
    counts = np.ones((3, len(methods), 2, 2), dtype=int)
    sha = hashlib.sha256(sites.tobytes()).hexdigest()
    base = dict(ids=["x", "y", "z"], methods=methods, sites=sites, counts=counts, selection_sha256=sha)
    scores = {m: dict(shared=100, dense=100) for m in methods}
    pin = dict(candidate="t242_d2", valid_pixels=6, miou_pct=scores, selection_sha256=sha)
    _combine(base, base, pin)
    with pytest.raises(ValueError, match="Mismatched"):
        _combine(base, dict(base, counts=counts * 2), pin)
    with pytest.raises(ValueError, match="Mismatched"):
        _combine(base, dict(base, ids=["x", "z", "y"]), pin)
    reversed_sites = sites[..., ::-1]
    changed = dict(base, sites=reversed_sites, selection_sha256=hashlib.sha256(reversed_sites.tobytes()).hexdigest())
    with pytest.raises(ValueError, match="Mismatched"):
        _combine(base, changed, pin)
    scores["grid"]["dense"] -= 1
    with pytest.raises(ValueError, match="mIoU"):
        _combine(base, base, pin)
    scores["grid"]["dense"] = np.nan
    with pytest.raises(ValueError, match="mIoU"):
        _combine(base, base, pin)
