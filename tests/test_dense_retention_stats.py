"""Synthetic PR #57 panels. No images, receipts or trained parameters."""

import json
from math import inf, nextafter

import numpy as np
import pytest

from lookwhere import dense_retention_stats as stats
from lookwhere.dense_credit_stats import paired


TRAINED = ("control", "metric", "protect", "combined", "shuffled")
REFS = ("frozen", "lookwhere", "grid")
METRICS = ("miou", "pixel_accuracy", "crowded_recall", "small_recall", "retention")
N = 2019
SCENES = [f"scene-{i % 2010}" for i in range(N)]
# One linked scene crosses the crowded threshold. Others include empty images.
SCENES[810], SCENES[2010] = SCENES[2010], SCENES[810]


@pytest.fixture(scope="module")
def panel():
    rng = np.random.default_rng(57)
    pixels = 488_668_796 // N + (np.arange(N) < 488_668_796 % N)
    targets = np.repeat([11, 10, 4, 3, 2, 1, 0], [389, 421, 488, 58, 1, 1, 661])
    labels = np.full((N, 1369), -1, dtype=np.int16)
    # Horizontal three-cell components on alternating rows. D2 can hit both ends.
    starts = 74 * np.arange(11)
    for j, start in enumerate(starts):
        labels[targets > j, start:start + 3] = j
    filler = (37 * np.arange(0, 37, 2)[:, None] + np.arange(4, 37, 2)).ravel()[:72]
    valid = np.arange(11) < targets[:, None]
    initial = (rng.random(valid.shape) < .6) & valid
    initial[:, :2] = valid[:, :2]
    initial[:, 2] = False
    arms, visited = {}, {}
    for name in (*TRAINED, *REFS):
        hit = (rng.random(valid.shape) < .55) & valid
        if name in ("frozen", "combined", "shuffled"):
            hit = initial.copy()
        if name == "shuffled":
            # Same number of components but one lost and one acquired.
            hit[targets >= 3, 1:3] = [False, True]
        sites = np.tile(filler, (N, 1))
        sites[:, :11] = np.where(hit, starts, sites[:, :11])
        sites[hit[:, 0], 11] = 2
        if name == "combined":
            sites[:, 0] = filler[0]  # Retain component zero via its other end.
        errors = rng.integers(1, 100_000, size=N)
        correct = pixels - errors
        intersection = np.zeros((N, 150), dtype=np.int32)
        union = np.zeros_like(intersection)
        intersection[:, 0], union[:, 0], union[:, 1] = correct, pixels, errors
        # Prediction-only class 1 and a class absent in some bootstrap draws.
        for x in (intersection, union):
            x[0, 0] -= 9
            x[0, 2] = 9
        arms[name] = dict(intersection=intersection, union=union, pixels=pixels, correct=correct,
                          targets=targets, hits=hit.sum(axis=1), sites=sites)
        visited[name] = hit
    return arms, labels, visited


def test_transitions_count_unique_components_and_only_crowded_images(panel):
    arms, labels, visited = panel
    results = stats.transitions(arms, labels)
    assert set(results) == set(arms) and json.loads(json.dumps(results, allow_nan=False)) == results
    initial = int(visited["frozen"][:810].sum())
    expected = dict(initially_covered=initial, covered=initial, retained=initial, retention=100.,
                    lost=0, newly_acquired=0)
    assert results["combined"] == results["frozen"] == expected
    assert results["shuffled"] == dict(expected, retained=initial-810, lost=810, newly_acquired=810,
                                      retention=100 * (initial-810) / initial)
    for name, row in results.items():
        assert row["covered"] == int(visited[name][:810].sum())
        assert row["retained"] + row["lost"] == initial
        assert row["retained"] + row["newly_acquired"] == row["covered"]


def _direct(arm, visited, initial, rows):
    inter, union = (arm[k][:, :3][rows].sum(0) for k in ("intersection", "union"))
    present = union > 0
    miou = (inter[present] / union[present]).mean()
    pixel_acc = arm["correct"][rows].sum() / arm["pixels"][rows].sum()
    crowded = rows[arm["targets"][rows] >= 6]
    small = rows[arm["targets"][rows] >= 3]
    recall = [visited[ix].sum() / arm["targets"][ix].sum() for ix in (crowded, small)]
    retention = (initial[crowded] & visited[crowded]).sum() / initial[crowded].sum()
    return 100 * np.asarray([miou, pixel_acc, *recall, retention])


def test_all_25_contrasts_against_expanded_scene_draws(panel):
    arms, labels, visited = panel
    draws = 137  # Cross a bootstrap chunk boundary.
    out = stats.compare(arms, SCENES, labels, draws=draws)
    order = ("control", "metric", "protect", "shuffled", "combined")
    pairs = {f"{a}-{b}" for i, a in enumerate(order) for b in (*order[:i], *REFS)}
    assert len(pairs) == 25 and set(out) == pairs
    assert json.loads(json.dumps(out, allow_nan=False)) == out
    groups = {}
    for i, label in enumerate(SCENES):
        groups.setdefault(label, []).append(i)
    members = [groups[k] for k in sorted(groups)]
    rng = np.random.Generator(np.random.PCG64(42))
    rows = [np.arange(N)]
    for sample in rng.integers(2010, size=(draws, 2010)):
        rows.append(np.array([i for j in sample for i in members[j]]))
    scores = {name: np.stack([_direct(arm, visited[name], visited["frozen"], ix) for ix in rows])
              for name, arm in arms.items()}
    for pair, table in out.items():
        a, b = (scores[name] for name in pair.split("-"))
        delta = a - b
        bounds = np.quantile(delta[1:], [.025, .975, .00625, .99375], axis=0)
        assert set(table) == set(METRICS)
        for j, metric in enumerate(METRICS):
            low, high, adj_low, adj_high = bounds[:, j]
            expected = dict(a=a[0, j], b=b[0, j], delta=delta[0, j], low=low, high=high,
                            adj_low=adj_low, adj_high=adj_high)
            assert table[metric] == pytest.approx(expected, rel=0, abs=1e-12)
    assert out["combined-shuffled"]["crowded_recall"]["delta"] == 0
    assert out["combined-shuffled"]["retention"]["adj_low"] > 0


def test_canonical_order_and_previous_hard_metrics(panel):
    arms, labels, _ = panel
    output = stats.compare(arms, SCENES, labels, draws=15)
    old = paired(arms["combined"], arms["frozen"], SCENES, draws=15)
    for name, row in old.items():
        for field in ("a", "b", "delta", "low", "high"):
            assert output["combined-frozen"][name][field] == row[field]
    ix = np.random.default_rng(9).permutation(N)
    shuffled = {k: {f: v[ix] for f, v in a.items()} for k, a in reversed(arms.items())}
    assert stats.compare(shuffled, np.array(SCENES)[ix], labels[ix], draws=15) == output


def test_invalid_labels_layouts_and_per_image_counts(panel):
    arms, labels, _ = panel
    frozen = arms["frozen"]
    for invalid in (labels[:, :-1], labels.astype(np.int32), labels[::-1]):
        with pytest.raises(ValueError, match="labels|Labels"):
            stats.transitions(arms, invalid)
    for replacement in (-2, -1, 1, 456):
        bad = labels.copy()
        bad[0, 1] = replacement
        with pytest.raises(ValueError, match="component"):
            stats.transitions(arms, bad)
    for bad_id in (-1, 1369, 0, 1):
        sites = frozen["sites"].copy()
        sites[0, 11] = bad_id  # 0 duplicates the first site, 1 violates D2.
        with pytest.raises(ValueError, match="D2|site"):
            stats.transitions(dict(arms, frozen=dict(frozen, sites=sites)), labels)
    for sites in (None, frozen["sites"][:, :-1], frozen["sites"].astype(float)):
        with pytest.raises(ValueError, match="K72|site"):
            stats.transitions(dict(arms, frozen=dict(frozen, sites=sites)), labels)
    # Preserve the hit total but displace one hit between two noncrowded images.
    hits = frozen["hits"].copy()
    hits[810] -= 1
    hits[811] += 1
    with pytest.raises(ValueError, match="hit counts"):
        stats.compare(dict(arms, frozen=dict(frozen, hits=hits)), SCENES, labels, draws=2)
    targets = arms["control"]["targets"].copy()
    targets[0] += 1
    with pytest.raises(ValueError, match="Unpaired"):
        stats.transitions(dict(arms, control=dict(arms["control"], targets=targets)), labels)


def test_missing_denominator_population_or_draws(panel):
    arms, labels, _ = panel
    filler = (37 * np.arange(0, 37, 2)[:, None] + np.arange(4, 37, 2)).ravel()[:72]
    empty = dict(arms["frozen"], sites=np.tile(filler, (N, 1)), hits=np.zeros(N, dtype=int))
    with pytest.raises(ValueError, match="initially covered"):
        stats.transitions(dict(arms, frozen=empty), labels)
    with pytest.raises(ValueError, match="five"):
        stats.transitions({k: arms[k] for k in TRAINED}, labels)
    with pytest.raises(ValueError, match="scenes"):
        stats.compare(arms, SCENES[:-1] + ["extra"], labels, draws=2)
    for count in (True, 0, 1.5):
        with pytest.raises(ValueError, match="draws"):
            stats.compare(arms, SCENES, labels, draws=count)


def _boundary():
    tiny = nextafter(0., 1.)
    return {
        "combined-frozen": dict(miou=dict(delta=.50, adj_low=tiny, low=.2),
                                crowded_recall=dict(low=-.50, adj_low=-.8)),
        "combined-shuffled": dict(retention=dict(adj_low=tiny, low=.1)),
        "combined-protect": dict(miou=dict(delta=tiny, adj_low=-.5)),
    }


def test_inclusive_floors_and_positive_adjusted_limits():
    result = stats.decision({42: _boundary(), 43: _boundary()})
    assert result["pass"] is True
    assert all(len(r) == 6 and all(r.values()) for r in result["by_seed"].values())


@pytest.mark.parametrize("seed,other", [(42, 43), (43, 42)])
@pytest.mark.parametrize("contrast,metric,field,value,flag", [
    ("combined-frozen", "miou", "delta", nextafter(.5, 0.), "miou_gain"),
    ("combined-frozen", "miou", "adj_low", 0., "miou_adj_low"),
    ("combined-shuffled", "retention", "adj_low", 0., "retention_adj_low"),
    ("combined-protect", "miou", "delta", 0., "miou_vs_protect"),
    ("combined-frozen", "crowded_recall", "low", nextafter(-.5, -inf), "crowded_vs_frozen"),
])
def test_each_failure_vetoes_both_seed_decision(seed, other, contrast, metric, field, value, flag):
    panels = {42: _boundary(), 43: _boundary()}
    panels[seed][contrast][metric][field] = value
    result = stats.decision(panels)
    assert result["pass"] is False and result["by_seed"][other]["pass"] is True
    assert {k for k, v in result["by_seed"][seed].items() if not v} == {"pass", flag}


def test_invalid_or_incomplete_gates():
    for seeds in ((42,), ("42", "43"), (42, 43, 44), (42., 43)):
        with pytest.raises(ValueError, match="seeds"):
            stats.decision({k: _boundary() for k in seeds})
    panel = _boundary()
    for value in (True, inf, float("nan"), 101, "1"):
        panel["combined-shuffled"]["retention"]["adj_low"] = value
        with pytest.raises(ValueError, match="Invalid"):
            stats.decision({42: _boundary(), 43: panel})
    del panel["combined-shuffled"]["retention"]
    with pytest.raises(ValueError, match="Missing"):
        stats.decision({42: panel, 43: _boundary()})


def test_measured_endpoints_feed_gate_and_shuffled_tie_vetoes(panel):
    arms, labels, _ = panel
    combined = arms["combined"]
    counts = combined["intersection"].copy()
    counts[:, 0] += combined["pixels"] - combined["correct"]
    perfect = dict(combined, intersection=counts, union=counts, correct=combined["pixels"])
    candidate = dict(arms, combined=perfect)
    good = stats.compare(candidate, SCENES, labels, draws=9)
    tied = stats.compare(dict(candidate, shuffled=perfect), SCENES, labels, draws=9)
    result = stats.decision({42: good, 43: tied})
    assert result["by_seed"][42]["pass"] and not result["pass"]
    assert {k for k, v in result["by_seed"][43].items() if not v} == {"retention_adj_low", "pass"}


def test_acquisitions_on_uncovered_crowded_rows_cannot_inflate_retention(panel):
    arms, labels, _ = panel
    initial = arms["frozen"]
    sites, hits = initial["sites"].copy(), initial["hits"].copy()
    sites[0], hits[0] = sites[-1], 0  # Remove every initial hit on one crowded row.
    data = dict(arms, frozen=dict(initial, sites=sites, hits=hits))
    summary = stats.transitions(data, labels)["combined"]
    assert summary["newly_acquired"] == initial["hits"][0] > 0
    assert summary["lost"] == 0 and summary["retention"] == 100.
    scores = stats.compare(data, SCENES, labels, draws=7)["combined-frozen"]
    assert scores["crowded_recall"]["delta"] > 0
    assert scores["retention"]["delta"] == scores["retention"]["adj_high"] == 0
