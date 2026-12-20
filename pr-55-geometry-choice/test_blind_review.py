"""Synthetic checks only, using exhaustive pair distances as the oracle."""

import numpy as np
import pytest

from blind_review import verify


RULES = ("retain", "medoid", "spread")


def _oracle(sites, ref):
    scores = {rule: np.empty(sites.shape[:2], dtype=np.int64) for rule in RULES}
    cells = np.arange(1369, dtype=np.int64)[:, None]
    for i, row in enumerate(sites):
        for j, layout in enumerate(row):
            scores["retain"][i, j] = np.isin(layout, ref[i]).sum()
            scores["medoid"][i, j] = np.isin(row, layout).sum() - 72
            y = cells // 37 - layout // 37
            x = cells % 37 - layout % 37
            scores["spread"][i, j] = -(x*x + y*y).min(axis=1).sum()
    return scores, {k: v.argmax(axis=1).astype(np.int64) for k, v in scores.items()}


@pytest.fixture
def panel():
    top = np.arange(72, dtype=np.int64)
    bottom = 1368 - top
    tiled = (37 * np.arange(0, 36, 5)[:, None] + np.arange(0, 36, 4)).ravel()
    sites = np.array([
        [top, bottom, bottom[::-1], bottom, top[::-1]],
        [top, top[::-1], top, top, top],
        [top, bottom, tiled, bottom, top],
    ], dtype=np.int64)
    ref = np.stack([bottom, top, top])
    return sites, ref, *_oracle(sites, ref)


def test_overlaps_ties_and_opposite_corners(panel):
    sites, ref, scores, routes = panel
    assert scores["retain"][0].tolist() == [0, 72, 72, 72, 0]
    assert scores["medoid"][0].tolist() == [72, 144, 144, 144, 72]
    assert scores["medoid"][1].tolist() == [288] * 5
    assert routes["retain"].tolist() == [1, 0, 0]
    assert routes["medoid"].tolist() == [1, 0, 0]
    assert routes["spread"].tolist() == [0, 0, 2]
    for array in (sites, ref, *scores.values(), *routes.values()):
        array.flags.writeable = False
    assert verify(*panel) is None


def test_partial_overlap_and_noncontiguous_inputs():
    rng = np.random.default_rng(55)
    rows = np.stack([rng.choice(1369, 72, replace=False) for _ in range(6 * 7)])
    layouts = rows.reshape(7, 6, 72).astype(np.int64)
    sites, ref = layouts[:, :5, ::-1], layouts[:, 5, :]
    scores, routes = _oracle(sites, ref)
    assert verify(sites, ref, scores, routes) is None


@pytest.mark.parametrize("rule", RULES)
def test_even_losing_scores_must_match(panel, rule):
    _, _, scores, routes = panel
    j = (routes[rule][-1] + 1) % 5
    scores[rule][-1, j] -= 1
    assert scores[rule][-1].argmax() == routes[rule][-1]
    with pytest.raises(ValueError):
        verify(*panel)


@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize("wrong", [-1, 1, 5])
def test_tied_later_arm_or_out_of_range(panel, rule, wrong):
    panel[3][rule][1] = wrong
    with pytest.raises(ValueError):
        verify(*panel)


def test_nonwinning_lower_id(panel):
    panel[3]["spread"][-1] = 0
    with pytest.raises(ValueError):
        verify(*panel)


@pytest.mark.parametrize("field", [0, 1])
@pytest.mark.parametrize("defect", ["negative", "high", "duplicate"])
def test_bad_layout(panel, field, defect):
    layouts = panel[field].reshape(-1, 72)
    layouts[-1, -1] = {"negative": -1, "high": 1369, "duplicate": layouts[-1, 0]}[defect]
    with pytest.raises(ValueError):
        verify(*panel)


@pytest.mark.parametrize("field", range(4))
@pytest.mark.parametrize("defect", ["float64", "uint64", "int32", "shape", "list"])
def test_array_contract(panel, field, defect):
    args = list(panel)
    container, key = (args, field) if field < 2 else (args[field], "retain")
    array = container[key]
    if defect == "shape":
        container[key] = array[..., None]
    elif defect == "list":
        container[key] = array.tolist()
    else:
        container[key] = array.astype(defect)
    with pytest.raises(ValueError):
        verify(*args)


@pytest.mark.parametrize("field", [2, 3])
@pytest.mark.parametrize("defect", ["missing", "extra"])
def test_exact_mapping_keys(panel, field, defect):
    if defect == "missing":
        del panel[field]["spread"]
    else:
        panel[field]["other"] = panel[field]["retain"]
    with pytest.raises(ValueError):
        verify(*panel)


def test_empty_certificate(panel):
    sites, ref, scores, routes = panel
    with pytest.raises(ValueError):
        verify(sites[:0], ref[:0], {k: v[:0] for k, v in scores.items()},
               {k: v[:0] for k, v in routes.items()})
