"""Synthetic checks only. No model, files or experimental outcomes."""

import json

import numpy as np
import pytest

from tools import refcoco_decoder_stats as stats


def _blank():
    return {key: np.zeros((1538, 4)) for key in ("42-C", "43-C", "42-D", "43-D")}


@pytest.fixture(scope="module")
def paired():
    cells = _blank()
    # A single binary photo split controls all four columns of this experiment.
    # Reverse decoders in the second fit so every draw must negate its interaction.
    x = cells["42-C"]
    x[:] = [.375, .25, 0, .375]
    x[:769, 2] = .5
    cells["43-C"] = x[:, [2, 3, 0, 1]]
    # Both conditions have large, exactly cancelling drift on each photograph.
    cells["42-D"][:769] = [1, 1, 0, 0]
    cells["42-D"][769:] = [0, 0, 1, 1]
    original = {tag: v.copy() for tag, v in cells.items()}
    report = stats.analyze(dict(reversed(list(cells.items()))))
    for key in cells:
        np.testing.assert_array_equal(original[key], cells[key])
    return report


def test_effects_signs_and_absolute_drift(paired):
    assert json.loads(json.dumps(paired, allow_nan=False)) == paired
    assert paired["photos"] == 1538 and paired["family_size"] == 4
    assert paired["draws"] == 20000 and paired["bootstrap_seed"] == 42
    assert set(paired["cells"]) == set(_blank())
    c = paired["cells"]["42-C"]
    assert c["accuracy_pct"] == dict(scalar_matched=37.5, scalar_swapped=25,
                                     fixed_matched=25, fixed_swapped=37.5)
    assert c["scalar_ms"]["estimate"] == 12.5
    assert c["fixed_ms"]["estimate"] == -12.5
    assert c["interaction"]["estimate"] == -25
    assert c["matched_drift"]["estimate"] == -12.5
    assert c["matched_drift"]["abs_estimate"] == 12.5
    assert c["matched_abs_photo_drift"]["estimate"] == 25
    assert c["swapped_drift"]["estimate"] == c["swapped_abs_photo_drift"]["estimate"] == 12.5
    assert c["sign_reversal"] and c["interaction"]["sign"] == -1
    assert "adj_lo" not in c["scalar_ms"] and "adj_hi" not in c["fixed_ms"]
    assert paired["primary"]["status"] == paired["sensitivity"]["status"] == "resolved_outside"
    assert not paired["primary"]["passed"]


def test_direct_photo_resampling_matches_intervals(paired):
    # Independent count oracle, different chunking, no frequency matrix.
    rng = np.random.default_rng(42)
    leading = np.concatenate([(rng.integers(0, 1538, size=(100, 1538)) < 769).sum(1)
                              for _ in range(200)])
    samples = 50 * (leading / 1538 - 1)
    expected = np.percentile(samples, [2.5, 97.5, .625, 99.375], method="linear")
    forward = paired["cells"]["42-C"]["interaction"]
    reverse = paired["cells"]["43-C"]["interaction"]
    fields = ("lo95", "hi95", "adj_lo", "adj_hi")
    np.testing.assert_allclose([forward[f] for f in fields], expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose([reverse[f] for f in fields], -expected[[1, 0, 3, 2]], rtol=0, atol=1e-12)
    assert paired["max_simultaneous_bound_pp"] == pytest.approx(-expected[2])
    assert forward["bound_pp"] == pytest.approx(-expected[2])


def test_zero_interaction_can_hide_large_drift(paired):
    d = paired["cells"]["42-D"]
    assert d["matched_abs_photo_drift"]["estimate"] == d["swapped_abs_photo_drift"]["estimate"] == 100
    assert d["matched_drift"]["abs_estimate"] == 0
    assert not d["sign_reversal"]
    assert d["interaction"]["sign"] == 0
    assert d["interaction"]["adj_lo"] == d["interaction"]["adj_hi"] == 0
    assert paired["primary"]["by_fit"]["42-D"] == "resolved_within"
    assert paired["cells"]["43-D"]["interaction"]["bound_pp"] == 0


def test_touching_primary_boundary_and_distinct_sensitivity():
    cells = _blank()
    cells["42-C"][:, 2] = .0025
    cells["43-D"][:, 3] = .0025
    report = stats.analyze(cells)
    assert report["max_simultaneous_bound_pp"] == .25
    assert report["primary"]["margin_pp"] == .25 and not report["primary"]["passed"]
    assert report["primary"]["status"] == "inconclusive"
    assert report["sensitivity"]["margin_pp"] == .50 and report["sensitivity"]["passed"]
    assert report["cells"]["42-C"]["scalar_ms"]["sign"] == 0
    assert not report["cells"]["42-C"]["sign_reversal"]


@pytest.mark.parametrize("lo,hi,expected", [
    (-.5, .1, "inconclusive"), (-.4, .5, "inconclusive"),
    (.5, .6, "inconclusive"), (-.8, -.5, "inconclusive"),
    (-.51, .62, "inconclusive"), (-.49, .49, "resolved_within"),
    (-.8, -.51, "resolved_outside"), (.51, .7, "resolved_outside"),
])
def test_simultaneous_classification(lo, hi, expected):
    assert stats._decision(np.array([0, 0, lo, 0]), np.array([0, 0, hi, 0]), .50) == expected


def test_unsigned_inputs_have_signed_differences():
    arr = np.tile(np.array([1, 0, 0, 1], dtype=np.uint8), (1538, 1))
    np.testing.assert_array_equal(stats._effects(arr)[0], [100, -100, -200, -100, 100, 100, 100])


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf, -.00001, 1.00001])
def test_reject_bad_proportions(value):
    cells = _blank()
    cells["43-D"][-1, -1] = value
    with pytest.raises(ValueError, match="proportions"):
        stats.analyze(cells)


@pytest.mark.parametrize("bad", [
    np.zeros((1537, 4)), np.zeros((1539, 4)), np.zeros((4, 1538)), np.zeros((1538, 3)),
    np.zeros((1538, 4, 1)), np.zeros((1538, 4), dtype=object), np.zeros((1538, 4), dtype=complex),
    np.ma.masked_all((1538, 4)), None, [],
])
def test_reject_wrong_panel_or_dtype(bad):
    cells = _blank()
    cells["42-C"] = bad
    with pytest.raises(ValueError, match="proportions"):
        stats.analyze(cells)


def test_reject_missing_extra_or_misnamed_fit():
    inputs = _blank()
    removed = inputs.pop("43-D")
    for bad in [inputs, {**inputs, "43-A": removed}, {**_blank(), "42-X": removed}, None]:
        with pytest.raises(ValueError, match="four"):
            stats.analyze(bad)
