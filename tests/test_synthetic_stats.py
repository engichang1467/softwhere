"""The synthetic reader and menu must resample the registered paired units."""

import json

import numpy as np
import pytest

from textaware.synthetic_stats import paired_summary


def test_paired_summary_matches_direct_bootstrap_across_chunk_boundary():
    x = np.array([0.5, 0.5, -0.5, 0.25, 0.25, -1.0, 1.0])
    rng = np.random.default_rng(92)
    scores = rng.choice(x, size=(257, x.size)).mean(axis=1)
    summary = paired_summary(x, draws=257, seed=92)
    assert json.loads(json.dumps(summary, allow_nan=False)) == {
        "n": 7, "mean": x.mean(), "lower95": np.quantile(scores, 0.05, method="linear")
    }
    assert summary["lower95"] != np.quantile(scores, 0.025)


def test_paired_summary_keeps_units_and_includes_zero_effects():
    assert paired_summary([0.5] * 4) == {"n": 4, "mean": 0.5, "lower95": 0.5}
    assert paired_summary([0] * 2) == {"n": 2, "mean": 0.0, "lower95": 0.0}
    assert paired_summary([0.5, 0, 0, -0.5]) == paired_summary(
        [0.5, 0, 0, -0.5], draws=20_000, seed=42
    )


@pytest.mark.parametrize("values", [[], 0, [[1, 2]], [np.nan], [np.inf], [True], ["1"], [1j]])
def test_rejects_malformed_or_unpaired_differences(values):
    with pytest.raises(ValueError):
        paired_summary(values)


@pytest.mark.parametrize("kw", [
    {"draws": 0}, {"draws": 1.0}, {"draws": True},
    {"seed": -1}, {"seed": False}, {"seed": 2.0},
])
def test_rejects_invalid_bootstrap_configuration(kw):
    with pytest.raises(ValueError):
        paired_summary([0.0], **kw)
