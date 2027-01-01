"""Synthetic whole-block populations only. No roster or audit inputs."""

import json
from math import comb

import numpy as np
import pytest
from scipy.stats import hypergeom

from tools import supply_operating_curve as curve


def test_perfect_pilot_boundary():
    # At X=200 the least favorable insufficient population has K=1927.
    tail = 20 * comb(1927, 200)
    assert comb(1954, 200) < tail <= comb(1955, 200)
    assert curve.minimum_population() == 1955
    assert curve.cutoff(1954).minimum_successes is None
    assert curve.cutoff(1955).minimum_successes == 200
    assert curve.probabilities(curve.cutoff(1955), 1955)["useful_pass"] == 1


@pytest.mark.parametrize("n", [0, 199, 200, 1927, 1928, 1954])
def test_distinguish_impossible_sample_shortfall_and_unattainable_pass(n):
    design = curve.cutoff(n)
    row, = curve.report([design])["populations"]
    assert not row["pass_attainable"]
    assert row["structurally_possible"] == (n >= 1928)
    if n < 200:
        assert row["remaining"] is None and row["scenarios"] == []
        with pytest.raises(ValueError):
            curve.probabilities(design, n)
        return
    perfect = row["scenarios"][-1]
    assert perfect["enough_remaining"] == (n >= 1928)
    assert perfect["inconclusive"] == (n >= 1928)
    assert perfect["stop"] == (n < 1928)
    assert perfect["false_given_pass"] is None
    assert all(s["pass"] == 0 for s in row["scenarios"])


@pytest.mark.parametrize("n", [1928, 1954, 1955, 2111, 3456, 8000, 200000])
def test_all_201_outcomes_against_independent_hypergeometric_inversions(n):
    d = curve.cutoff(n)
    x = np.arange(201)
    passes = hypergeom.sf(x - 1, n, x + 1727, 200) <= .05
    stops = hypergeom.cdf(x, n, x + 1728, 200) <= .05
    np.testing.assert_array_equal(x >= (d.minimum_successes or 201), passes)
    np.testing.assert_array_equal(x <= d.maximum_for_stop, stops)
    assert not np.any(passes & stops)


def test_retiring_successes_splits_the_passing_tail():
    d = curve.cutoff(2345)
    c = d.minimum_successes
    k = 1728 + c
    before = curve.probabilities(d, k - 1)
    assert 0 < before["pass"] == before["false_pass"] <= .05
    assert before["false_given_pass"] == 1 and before["useful_pass"] == 0
    at = curve.probabilities(d, k)
    assert at["useful_pass"] == pytest.approx(hypergeom.pmf(c, d.total, k, 200))
    assert at["false_pass"] == pytest.approx(hypergeom.sf(c, d.total, k, 200))
    assert at["false_given_pass"] == pytest.approx(at["false_pass"] / at["pass"])
    assert at["false_given_pass"] > .05
    enough = curve.probabilities(d, 1928)
    assert enough["pass"] == enough["useful_pass"] > 0
    assert enough["false_pass"] == enough["false_given_pass"] == 0


@pytest.mark.parametrize("n", [1927, 1955, 2345, 4000])
def test_all_mass_partitions(n):
    d = curve.cutoff(n)
    x = np.arange(201)
    passed = x >= (d.minimum_successes or 201)
    stopped = x <= d.maximum_for_stop
    counts = {0, 1727, 1728, min(n, 1728 + d.maximum_for_stop)}
    counts.update(n * p // 100 for p in curve.RATES)
    for k in sorted(counts):
        mass = hypergeom.pmf(x, n, k, 200)
        enough = k - x >= 1728
        result = curve.probabilities(d, k)
        for key, mask in {
            "stop": stopped, "inconclusive": ~(passed | stopped), "pass": passed,
            "useful_pass": passed & enough, "false_pass": passed & ~enough,
            "false_stop": stopped & enough, "enough_remaining": enough,
        }.items():
            assert result[key] == pytest.approx(mass[mask].sum(), rel=1e-10, abs=0)
        assert result["pass"] + result["stop"] + result["inconclusive"] == pytest.approx(1)
        assert max(result["false_pass"], result["false_stop"]) <= .05


@pytest.mark.parametrize("bad", [-1, 200.0, True, None])
def test_invalid_counts(bad):
    with pytest.raises(ValueError):
        curve.cutoff(bad)
    with pytest.raises(ValueError):
        curve.probabilities(curve.cutoff(2000), bad)
    with pytest.raises(ValueError):
        curve.probabilities(curve.cutoff(2000), 2001)


@pytest.mark.parametrize("value", ["", "2000,", "1.1", "-1", "2000,02000", "2000,,3000"])
def test_invalid_cli(value):
    with pytest.raises(SystemExit) as error:
        curve.main(["--populations", value])
    assert error.value.code == 2


def test_synthetic_json_and_png(tmp_path, capsys):
    from PIL import Image

    args = ["--populations", "2345, 1954, 2800"]
    curve.main(args)
    stdout = capsys.readouterr().out
    assert len(stdout.splitlines()) == 1
    data = json.loads(stdout)
    assert [r["total"] for r in data["populations"]] == [2345, 1954, 2800]
    assert data["minimum_pass_population"] == 1955
    assert data["minimum_structural_population"] == 1928
    assert data["required_after_retirement"] == 1728 and data["pilot_retired"] == 200
    first = data["populations"][0]["scenarios"]
    assert [s["assumed_pct"] for s in first] == [60, 70, 80, 90, 95, 100]
    assert first[1]["eligible"] == 1641  # 70% of 2345 is 1641.5.
    path, png = tmp_path / "result.json", tmp_path / "scenario.png"
    curve.main([*args, "--json", str(path), "--png", str(png)])
    assert path.read_text() == stdout and not capsys.readouterr().out
    with Image.open(png) as im:
        assert im.format == "PNG" and im.width >= 1600 and im.height >= 900
        im.verify()
    with pytest.raises(SystemExit):
        curve.main([*args, "--json", str(path), "--png", str(path)])
    assert path.read_text() == stdout


def test_extended_plot_matches_json_and_has_no_overlapping_labels():
    from itertools import combinations

    designs = [curve.cutoff(n) for n in (199, 1927, 1954, 1955, 2222, 3210)]
    fig = curve.figure(designs)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    labels = [t.get_window_extent(renderer) for t in fig.texts]
    assert all(fig.bbox.contains(*point) for box in labels for point in box.get_points())
    assert not any(a.overlaps(b) for a, b in combinations(labels, 2))
    assert any("HYPOTHETICAL" in t.get_text() for t in fig.texts)
    # The sub-pilot population cannot be sampled. Its entry has no plotted line.
    curves = [line for line in fig.axes[0].lines if len(line.get_xdata()) > 2]
    rows = curve.report(designs)["populations"]
    for line, row in zip(curves, rows[1:], strict=True):
        plotted = dict(zip(line.get_xdata(), line.get_ydata(), strict=True))
        for s in row["scenarios"]:
            assert plotted[s["assumed_pct"]] == 100 * s["useful_pass"]
