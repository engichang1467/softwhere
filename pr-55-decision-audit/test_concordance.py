"""Regression and counterexamples for post-hoc pairing."""

import itertools

import numpy as np
import pytest

from concordance import components, covered, interval, linked_changes, summarize, weights
from panel import Panel, align, receipt


def test_hit_identity_and_ambiguous_rows():
    labels = np.full((3, 1369), -1, dtype=np.int16)
    labels[1, :3] = 0
    labels[1, 130:139] = 1
    labels[2, 3:7] = 0
    address, areas, images = components(labels, np.array([0, 2, 1]))
    assert areas.tolist() == [3, 9, 4] and images.tolist() == [1, 1, 2]
    sites = np.tile(np.arange(72), (3, 1))
    got = covered(address, images, sites, np.array([0, 1, 1]))
    assert got.tolist() == [True, False, True]
    with pytest.raises(ValueError):
        covered(address, images, sites, np.array([0, 2, 1]))
    sites[:, 3] = 0
    with pytest.raises(ValueError):
        covered(address, images, sites, np.array([0, 1, 1]))
    labels[2, 3:7] = 1
    with pytest.raises(ValueError):
        components(labels, np.array([0, 2, 2]))


def test_overlap_and_opposite_swaps():
    ref = np.array([[0, 0]]*4 + [[1, 1]]*4 + [[1, 0], [0, 1]], dtype=bool)
    gains = np.array([[1, 1], [1, 0], [0, 0], [0, 0]], dtype=bool)
    moved = np.concatenate((gains, ~gains, ~ref[-2:]))
    report, terms = linked_changes(moved, ref, np.zeros(10, int), np.zeros(10, int))
    assert report["table"] == [[1, 1, 1], [0, 4, 0], [1, 1, 1]]
    brute = [sum(a and b for a, b in zip(gains[:, 0], p))
             for p in itertools.permutations(gains[:, 1])]
    for i, sign in enumerate(("gain", "loss")):
        v = report[sign]
        assert (v["seed42"], v["seed43"], v["common"], v["union"]) == (3, 2, 1, 4)
        assert v["conditional_expected"] == np.mean(brute) == .5
        assert v["variable_components"] == 4 and v["variable_groups"] == 1
        assert terms[:, 2+i].sum() == .5
    assert terms[:, :2].sum(axis=0).tolist() == [0, 0]


def test_forced_joint_hits_and_nonunique_marginals():
    ref = np.zeros((4, 2), bool)
    new = np.array([[1, 1], [1, 1], [1, 0], [0, 1]], bool)
    zero = np.zeros(4, dtype=int)
    out, terms = linked_changes(new, ref, zero, zero)
    assert out["gain"]["common_in_variable_groups"] == 2
    assert out["gain"]["minimum_common"] == 2
    assert out["gain"]["maximum_common"] == 3
    assert out["gain"]["conditional_expected"] == 2.25
    assert terms[:, 2].sum() == -.25


def test_identical_hit_counts_can_hide_reversed_identities():
    labels = np.full((2, 1369), -1, dtype=np.int16)
    labels[:, :3], labels[:, 100:104] = 0, 1
    address, _, images = components(labels, np.array([2, 2]))
    a = np.tile(np.arange(72), (2, 1))
    a[1] += 100
    b = a[::-1]
    counts = np.ones(2, int)
    x = covered(address, images, a, counts)
    y = covered(address, images, b, counts)
    assert not np.array_equal(x, y)
    assert np.array_equal(x, covered(address, images, b[[1, 0]], counts))


def test_no_cross_image_or_cross_area_swaps():
    a = np.array([[1, 1], [0, 0], [0, 0]], bool)
    out, m = linked_changes(a, np.zeros_like(a), np.array([0, 1, 0]), np.array([0, 0, 1]))
    assert out["gain"]["conditional_expected"] == 1
    assert out["gain"]["variable_groups"] == 0 and np.all(m[:, 2:] == 0)


def test_linked_ratios_and_draws():
    group = np.repeat([0, 1, 2], [3, 6, 9])
    size = np.arange(18) % 3
    values = np.column_stack((np.where(group == 1, 1, -1), np.zeros((18, 3))))
    out, = summarize((3, group), size, values, draws=301)
    rng = np.random.Generator(np.random.PCG64(42))
    samples = rng.integers(3, size=(301, 3))
    target = 100 * np.array([-3, 6, -9])[samples].sum(1) / np.array([3, 6, 9])[samples].sum(1)
    assert out["all"]["components"] == 18
    assert out["3-5"]["components"] == 6
    for field in out.values():
        assert field["seed42_pp"] == interval(-100/3, target)
        assert field["seed43_pp"]["high"] == 0
    assert len(list(weights(3, 301))) == 3


def test_wrong_release_fails(tmp_path):
    path = tmp_path / "dummy"
    path.write_bytes(b"forged")
    with pytest.raises(ValueError):
        receipt(path)


def test_alignment_rejects_scene_or_label_substitution():
    def panel(seed, keys, scenes, labels):
        return Panel(seed, {"frozen": {"pixels": np.array([5, 5])}},
                     np.array(labels), keys, scenes, {}, [], 0., {}, {})
    a = panel(42, ["A", "B"], ["X", "Y"], [[1], [2]])
    b = panel(43, ["B", "A"], ["Y", "X"], [[2], [1]])
    assert align(a, b).tolist() == [1, 0]
    b.scenes.reverse()
    with pytest.raises(ValueError):
        align(a, b)
    b.scenes.reverse()
    b.labels[1, 0] = 2
    with pytest.raises(ValueError):
        align(a, b)
