"""Coverage conservation and independently certified optimization."""
import numpy as np
import pytest

from lookwhere.dense_gap_curve import certify, replay, samples, summarize
from lookwhere.dense_hybrid import replace, vacancies


def fixture():
    native = np.array([37*y + x for y in range(2, 18, 2) for x in range(2, 20, 2)])
    x = replace(native, 4, "cap8", "image", 42)
    field = np.full(1369, -1)
    slots = vacancies(4, 8)
    field[native] = np.arange(72)
    field[x[slots]] = [16, 17, 72, 73, 2, 2, 16, -1]
    return field, dict(native=native, cap8=x, rank8=x.copy())


def test_prefix_turnover_and_identity():
    field, layouts = fixture()
    rows = replay(field, layouts, 4)
    assert np.array_equal(rows["identity"], np.arange(64, 73))
    assert rows["restored"][0, -1] == 2 and rows["novel"][0, -1] == 2
    assert np.array_equal(rows["witness"][1, -1], layouts["rank8"])
    assert (np.diff(rows["optimal"], axis=1) <= 0).all()
    assert np.array_equal(rows["optimal"][:, -1], rows["realized"][:, -1])
    scores = {k: np.stack([v, v]) for k, v in rows.items()}
    out = summarize(scores, np.array([74, 74]), np.array([0, 1]), 6)
    assert out["anchors"] == 128 and out["lost_on_removal"] == 16
    assert out["rank8"][-1]["missed"] == 12
    assert sum(d["forfeited"] for d in out["cap8"]) == 2*(rows["optimal"][0, 0] - 68)


def test_independent_conflict_certificate_and_nonoptimal_witness():
    labels, layouts = fixture()
    labels[:] = -1
    native = layouts["native"]
    fixed = np.delete(native, vacancies(4, 8))
    labels[37*25+17:37*25+19] = [0, 1]
    tail = 37*32 + np.arange(2, 18, 2)
    with pytest.raises(ValueError, match="upper bound"):
        certify(labels, native, fixed, tail, 0)
    tail[0] = 37*25+17
    assert certify(labels, native, fixed, tail, 0) == 1
    tail[1] = 1
    with pytest.raises(ValueError, match="border"):
        certify(labels, native, fixed, tail, 0)


def test_changes_to_anchor_slots_rejected():
    labels, layouts = fixture()
    layouts["rank8"][[1, 2]] = layouts["rank8"][[2, 1]]
    with pytest.raises(ValueError, match="realized"):
        replay(labels, layouts, 4)


def test_shared_scene_draws_repool_ratios():
    x = np.array([[1, 0], [1, 2], [-3, 1]])
    sizes = np.array([2, 3, 8])
    scene = np.array([1, 1, 0])
    draws = np.random.default_rng(42).integers(2, size=(300, 2))
    pooled = np.array([[-3, 1, 8], [2, 2, 5]])[draws].sum(1)
    check = 100*pooled[:, :2]/pooled[:, 2:]
    expected = np.quantile(check, [.025, .975, .0125, .9875], axis=0).T
    np.testing.assert_allclose(samples(x, sizes, scene, 300), expected)
    np.testing.assert_allclose(samples(x[::-1], sizes[::-1], scene[::-1], 300), expected)
    with pytest.raises(ValueError, match="canonical"):
        samples(x, sizes, scene+1, 300)


def test_native_only_does_not_reward_substitutions():
    from lookwhere.dense_gap_curve import native_only
    labels, layouts = fixture()
    original = layouts["native"]
    restricted = native_only(labels, original)
    np.testing.assert_array_equal(restricted[original], labels[original])
    assert np.all(restricted[labels >= 72] == -1)
    rows = replay(restricted, layouts, 4)
    assert not rows["novel"].any()
    assert rows["realized"][0, -1] == 66


def test_coverage_gate_is_conjunctive_and_source_bound():
    from lookwhere.dense_gap_curve import decision
    data = {s: dict(inputs=dict(seed=s, canonical_labels_sha256="same", scene_order_sha256="same",
                                 matched_layouts_sha256="same"),
                    matched=dict(crowded={}),
                    soft=dict(crowded=dict(cap8=[dict(ceiling_pp=[1, -.5, 2])]))) for s in (42, 43)}
    assert decision(data)
    data[43]["soft"]["crowded"]["cap8"][0]["ceiling_pp"][1] = -.500001
    assert not decision(data)
    data[42]["inputs"]["canonical_labels_sha256"] = "changed"
    with pytest.raises(ValueError, match="calibration"):
        decision(data)
    with pytest.raises(ValueError, match="both"):
        decision({42: data[42]})
