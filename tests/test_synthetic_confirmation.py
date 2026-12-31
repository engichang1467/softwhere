"""Decision fixtures never read data or estimate power."""
from dataclasses import replace

import numpy as np
import pytest

from textaware.synthetic_confirmation import (
    ARMS, CELLS, DRAWS, Observation, READERS, SEEDS, assess, holm, photo_vectors,
)
from tools.synthetic_confirmation import examples


def test_primary_cannot_be_rescued():
    results = assess(examples("primary_failure"))
    assert results["B43"]["six"] and results["B43"]["eight"]
    primary = results["B42"]
    assert not primary["six"] and not primary["eight"]
    assert primary["effects"]["T"]["estimate"] == pytest.approx(0)
    assert list(primary["accuracy"]["paired"].values())[:4] == pytest.approx([.60, .55, .58, .53])
    assert primary["effects"]["D_H"]["estimate"] == pytest.approx(.05)


def test_r4_is_distinct_from_the_six():
    result = assess(examples("no_four_detail"))["B42"]
    assert result["six"] and not result["eight"]
    assert result["effects"]["H_minus_R4"]["constant"]
    assert result["effects"]["D_H_minus_D_R4"]["lower95"] == 0
    assert all(c["supported"] for c in result["matched"].values())
    assert result["ordinary_R4"]["matched"] == pytest.approx(.02)


def test_worse_swaps_do_not_count_as_better_matches():
    result = assess(examples("swap_damage"))["B42"]
    assert not result["six"] and not result["eight"]
    assert result["effects"]["D_H"]["passed"]
    assert result["effects"]["T_minus_ordinary"]["passed"]
    assert result["changes"]["ordinary"]["H_own"]["repairs"] == 0
    assert result["changes"]["ordinary"]["H_swap"]["harms"] == pytest.approx(.35)
    assert not result["effects"]["H_minus_ordinary"]["passed"]


def test_unequal_pair_counts_and_alignment():
    rows = []
    for reader in READERS:
        for photo, count in enumerate((1, 3)):
            for pair in range(count):
                for seed in SEEDS:
                    for direction in (0, 1):
                        iou = np.zeros((len(ARMS), len(CELLS)))
                        if photo == 0 and seed == 42 and direction == 1:
                            iou[0, 0] = .5
                        rows.append(Observation(reader, photo, pair, seed, direction,
                                                np.ones_like(iou, dtype=bool), iou))
    expected = {(0, 0), (1, 0), (1, 1), (1, 2)}
    vectors = photo_vectors(rows, expected_pairs=expected)
    assert vectors[:, :, 0].mean() == pytest.approx(1/12)
    np.testing.assert_array_equal(vectors, photo_vectors(reversed(rows), expected_pairs=expected))
    for corrupted in ([r for r in rows if r.pair != 2], rows[:-1], rows + [rows[0]], [replace(rows[0], seed=45)] + rows[1:],
                      [replace(rows[0], pair=8)] + rows[1:],
                      [replace(rows[0], iou=rows[0].iou * np.nan)] + rows[1:]):
        with pytest.raises(ValueError):
            photo_vectors(corrupted, expected_pairs=expected)


def test_invalid_outputs_and_identical_layouts():
    rows = list(examples("positive"))
    for row in rows:
        row.iou[:, 1::2] = row.iou[:, ::2]
        row.valid[0, :2] = False
    result = assess(rows)["B42"]
    assert result["accuracy"]["paired"]["H_own"] == 0
    assert result["effects"]["D_H"]["constant"] and result["effects"]["T"]["constant"]
    assert not result["six"] and not result["eight"]


def test_sparse_discordance_and_degeneracy():
    rows = list(examples("positive"))
    for row in rows:
        row.iou[:] = 0
    rows[0].iou[0, 0] = .8
    result = assess(rows)
    assert result["B42"]["effects"]["H_minus_ordinary"]["discordant_photos"] == 1
    assert result["B42"]["effects"]["H_minus_ordinary"]["lower95"] == 0
    assert not result["B42"]["six"]
    assert all(r["holm_p"] == 1 for r in result["B43"]["matched"].values())


def test_holm_and_paired_draws():
    adjusted = holm([.01, .001, .008, .1, .2, .3, .4, .5])
    np.testing.assert_allclose(adjusted, [.06, .008, .056, .5, .8, .9, .9, .9])
    with pytest.raises(ValueError):
        holm([.002] * 7)
    assert DRAWS == 10_000
    result = assess(examples("positive"))
    assert result["B42"] == result["B43"]
    assert all(r["raw_p"] > 0 for r in result["B42"]["matched"].values())


def test_whole_missing_photo_is_not_inferred_from_survivors():
    with pytest.raises(ValueError, match="roster"):
        assess(row for row in examples("positive") if row.photo != 13)


def test_roundoff_cannot_turn_constant_effect_into_support():
    from textaware.synthetic_confirmation import _draws, _report
    rows = []
    for reader in READERS:
        for photo, hits in enumerate(((1, 1, 3), (0, 0, 5))):
            for seed, count in zip(SEEDS, hits):
                for i in range(6):
                    iou = np.zeros((len(ARMS), len(CELLS)))
                    if i < count:
                        iou[0, 0] = .5
                    rows.append(Observation(reader, photo, i // 2, seed, i % 2,
                                            np.ones_like(iou, dtype=bool), iou))
    expected = {(p, i) for p in range(2) for i in range(3)}
    vectors = photo_vectors(rows, expected_pairs=expected)
    result = _report(vectors[0], _draws(vectors)[:, 0])
    effect = result["effects"]["H_minus_ordinary"]
    assert effect["estimate"] == pytest.approx(5/18)
    assert effect["constant"] and not effect["passed"]
    assert all(r["holm_p"] == 1 for r in result["matched"].values())
