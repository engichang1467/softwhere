"""Study A analysis of synthetic rank outputs, without model or dataset access."""

import hashlib
import json

import numpy as np
import pytest

from lookwhere.dense_analysis import analyze_replay
from lookwhere.dense_stats import image_counts, paired_miou


def _seal(data):
    data["selection_sha256"] = hashlib.sha256(data["sites"].astype("<i2").tobytes()).hexdigest()
    return data


def _merged(k=16):
    ids = np.array(["private_c", "private_a", "private_d", "private_b"])
    methods = tuple(np.array([
        "common_t242_d1", "lookthere_fixed", "t243_d2", "lookwhere_nms", "lookwhere",
        "t242_d2", "common_t242_d2", "lookwhere_nms_reassigned", "t242_d2_reassigned",
        "common_t243_d2_reassigned", "random_d2", "boundary_d2",
    ]))
    truth = np.array([[[0, 0, 1, 0]], [[1, 1, 255, 255]], [[2, 1, 2, 255]], [[1, 255, 255, 255]]])
    first = truth.copy()
    first[0, 0, 1] = 3  # prediction-only class
    masks = {"t242_d2": first, "t243_d2": np.full_like(truth, 2), "lookwhere": np.ones_like(truth),
             "lookthere_fixed": np.zeros_like(truth)}
    counts = np.stack([image_counts(masks.get(m, truth), truth, 5) for m in methods], axis=1)
    axis = np.arange(0, 37, 2)
    spaced = (axis[:, None] * 37 + axis).ravel()[:k]
    sites = np.tile(spaced.astype(np.int16), (len(ids), len(methods), 1))
    for name in ("lookwhere", "lookthere_fixed", "common_t242_d1"):
        sites[:, methods.index(name)] = np.arange(k)
    return _seal(dict(ids=ids, methods=methods, counts=counts, sites=sites))


@pytest.mark.parametrize("seed,head", [(42, "t242_d2"), (43, "t243_d2")])
def test_nominal_image_pairing_and_private_id_exclusions(seed, head):
    data = _merged(72)
    report = analyze_replay(data, seed, exclude_exact=["private_c"],
                            exclude_near={"private_c", "private_d"}, draws=37)
    assert report["candidate"] == head and report["seed"] == seed and report["k"] == 72
    assert report["bootstrap"] == dict(unit="image", draws=37, seed=42, nominal_ci=.95)
    assert report["selection_sha256"] == data["selection_sha256"]
    public = json.dumps(report, allow_nan=False)
    for private in ("private_", '"ids"', '"sites"', '"counts"', '"passed"', '"adjusted_low_pp"'):
        assert private not in public
    splits = report["splits"]
    assert set(splits) == {"all", "minus_exact", "minus_exact_near"}
    for name, indices, pixels in (("all", [1, 3, 0, 2], 10), ("minus_exact", [1, 3, 2], 6),
                                  ("minus_exact_near", [1, 3], 3)):
        split = splits[name]
        assert (split["images"], split["excluded"], split["valid_pixels"]) == (
            len(indices), 4 - len(indices), pixels)
        assert set(split["methods"]) == set(data["methods"])
        assert set(split["comparisons"]) == {"lookwhere", "lookwhere_nms", "lookthere_fixed"}
        for ref, result in split["comparisons"].items():
            selected, reference = [data["counts"][indices, data["methods"].index(m)] for m in (head, ref)]
            expected = paired_miou(selected, reference, draws=37, seed=42, tail=0)
            assert result == {key: expected[key] for key in ("gain_pp", "ci_low_pp", "ci_high_pp")}
    summary = splits["all"]["methods"]["t242_d2"]
    assert summary["miou_pct"] == pytest.approx(100 * (2 / 3 + 1 + 1 + 0) / 4)
    assert summary["support"] == 4 and summary["absent_classes"] == [4]
    assert summary["union_pixels"] == [3, 5, 2, 1, 0]
    assert splits["minus_exact"]["methods"]["t242_d2"]["support"] == 2
    assert splits["minus_exact_near"]["methods"]["t242_d2"]["miou_pct"] == 100
    assert splits["all"]["comparisons"]["lookwhere"]["gain_pp"] == pytest.approx(50 if seed == 42 else -10)


def test_rank_and_method_order_do_not_change_statistics():
    data = _merged()
    perm = [2, 0, 3, 1]
    changed = _seal(dict(ids=data["ids"][perm], methods=data["methods"][::-1],
                         counts=data["counts"][perm, ::-1], sites=data["sites"][perm, ::-1]))
    opts = dict(exclude_near=["private_a"], draws=13)
    original = analyze_replay(data, 43, **opts)
    shuffled = analyze_replay(changed, 43, **opts)
    assert original.pop("selection_sha256") != shuffled.pop("selection_sha256")
    assert original == shuffled


def test_only_matching_head_and_references_required_with_void_rows():
    data = _merged(136)
    names = ("lookwhere_nms", "t243_d2", "lookthere_fixed", "lookwhere")
    cols = [data["methods"].index(name) for name in names]
    counts = data["counts"][:, cols]
    counts[0] = 0
    minimal = _seal(dict(ids=data["ids"], methods=names, counts=counts, sites=data["sites"][:, cols]))
    split = analyze_replay(minimal, 43, draws=23)["splits"]["all"]
    assert split["images"] == 4 and split["valid_pixels"] == 6
    assert split["methods"]["t243_d2"]["d2"]["quota_per_image"] == [34] * 4
    assert split["methods"]["t243_d2"]["miou_pct"] == pytest.approx(100 / 6)
    with pytest.raises(ValueError, match="methods"):
        analyze_replay(minimal, 42, draws=3)


def test_relaxed_slots_after_full_grid_exhaustion_are_separate_from_map_quotas():
    data = _merged(219)
    # A spaced 13x13 lattice covers even the outermost row and column.
    axis = np.array([*range(1, 37, 3), 36])
    anchors = (axis[:, None] * 37 + axis).ravel()
    picks = np.r_[anchors, np.setdiff1d(np.arange(37**2), anchors)[:50]]
    for name in ("t242_d2", "t242_d2_reassigned", "common_t242_d2", "lookwhere_nms"):
        data["sites"][0, data["methods"].index(name)] = picks
    splits = analyze_replay(_seal(data), 42, exclude_exact=["private_c"], draws=11)["splits"]
    summaries = splits["all"]["methods"]
    assert summaries["t242_d2"]["d2"] == summaries["t242_d2_reassigned"]["d2"] == dict(
        quota_per_image=[55, 55, 55, 54], spaced_by_map=[220, 220, 220, 166],
        fallback_picks=50, fallback_images=1)
    assert summaries["common_t242_d2"]["d2"] == summaries["lookwhere_nms"]["d2"] == dict(
        quota_per_image=[219], spaced_by_map=[826], fallback_picks=50, fallback_images=1)
    assert "d2" not in summaries["common_t242_d1"]
    assert splits["minus_exact"]["methods"]["t242_d2"]["d2"] == dict(
        quota_per_image=[55, 55, 55, 54], spaced_by_map=[165, 165, 165, 162],
        fallback_picks=0, fallback_images=0)


@pytest.mark.parametrize("k,name", [(16, "lookwhere_nms"), (72, "boundary_d2"), (128, "random_d2"),
                                     (136, "lookwhere_nms_reassigned"), (219, "t242_d2"),
                                     (219, "common_t243_d2_reassigned")])
def test_premature_diagonal_relaxation_is_illegal_even_for_excluded_rows(k, name):
    data = _merged(k)
    data["sites"][0, data["methods"].index(name), -1] = 38  # diagonal to site 0
    with pytest.raises(ValueError, match="D2 spacing"):
        analyze_replay(_seal(data), 42, exclude_exact=["private_c"], draws=3)


@pytest.mark.parametrize("issue", ["budget", "negative", "high", "duplicate", "dtype", "digest"])
def test_invalid_selections_including_non_d2(issue):
    data = _merged(17 if issue == "budget" else 16)
    if issue in {"negative", "high", "duplicate"}:
        data["sites"][0, 0, 0] = {"negative": -1, "high": 1369, "duplicate": 1}[issue]
    if issue == "dtype":
        data["sites"] = data["sites"].astype(float)
    _seal(data)
    if issue == "digest":
        data["sites"][0, 0, :2] = [1, 0]
    with pytest.raises(ValueError):
        analyze_replay(data, 42, draws=3)


def test_reject_bad_pairing_exclusions_and_undefined_scores():
    data = _merged()
    for opts in (dict(seed=41), dict(seed=42, exclude_exact=["unknown"]),
                 dict(seed=42, exclude_near=data["ids"]), dict(seed=42, exclude_near="private_c")):
        with pytest.raises(ValueError):
            analyze_replay(data, draws=3, **opts)
    for name in ("grid", "lookwhere"):
        methods = tuple(name if m == "lookthere_fixed" else m for m in data["methods"])
        with pytest.raises(ValueError, match="methods"):
            analyze_replay(dict(data, methods=methods), 42, draws=3)
    for changed in (dict(ids=["same"] * 4), dict(counts=data["counts"].astype(float)),
                    dict(counts=data["counts"][:-1]),
                    dict(counts=np.zeros_like(data["counts"]))):
        with pytest.raises(ValueError):
            analyze_replay(dict(data, **changed), 42, draws=3)
    data["counts"][0, 0] *= 2
    with pytest.raises(ValueError, match="valid pixel"):
        analyze_replay(data, 42, draws=3)


def _donor_replay(families=("common", "raw")):
    ids = np.array([f"private_{i}" for i in range(10)])
    donors = dict(zip(ids, ids[[1, 0, 3, 4, 2, 6, 5, 8, 9, 7]], strict=True))
    names = ("lookwhere", "lookwhere_nms", "lookthere_fixed", "t242_d2", "t243_d2")
    names += tuple(f"{family}_{source}_{distance}{suffix}" for family in families
                   for suffix in ("_reassigned", "") for distance in ("d2", "d1")
                   for source in ("t243", "t242", "lookwhere"))
    rng = np.random.default_rng(85)
    truth = rng.integers(3, size=(len(ids), 2, 5))
    truth[:4, :, 3:] = 255
    counts = np.stack([image_counts(rng.integers(4, size=truth.shape), truth, 5) for _ in names], axis=1)
    lattice = np.arange(37**2).reshape(37, 37)[::2, ::2].ravel()[:72]
    sites = np.tile(lattice, (len(ids), len(names), 1))
    return _seal(dict(ids=ids, methods=names, counts=counts, sites=sites)), donors


def test_common_and_raw_effects_use_intact_cycles_for_every_filter_and_keep_main_comparisons():
    data, donors = _donor_replay()
    opts = dict(exclude_exact=data["ids"][:2], exclude_near=data["ids"][1:5], draws=59)
    report = analyze_replay(data, 43, donor_ids=donors, **opts)
    main = _seal(dict(ids=data["ids"], methods=data["methods"][:5],
                      counts=data["counts"][:, :5], sites=data["sites"][:, :5]))
    baseline = analyze_replay(main, 43, **opts)
    groups = [0, 0, 1, 1, 1, 2, 2, 3, 3, 3]
    for name, start, pairs, triples in (("all", 0, 2, 2), ("minus_exact", 2, 1, 2),
                                       ("minus_exact_near", 5, 1, 1)):
        split = report["splits"][name]
        assert split["comparisons"] == baseline["splits"][name]["comparisons"]
        assert "diagnostics" not in baseline["splits"][name]
        diagnostics = split["diagnostics"]
        assert diagnostics["bootstrap"] == dict(unit="donor_cycle", units=pairs + triples, pairs=pairs,
                                                triples=triples, draws=59, seed=42, nominal_ci=.95)
        for family in ("common", "raw"):
            for source in ("lookwhere", "t242", "t243"):
                effects = diagnostics[family][source]
                for distance in ("d1", "d2"):
                    key = f"{family}_{source}_{distance}"
                    own, swapped = [data["counts"][start:, data["methods"].index(key + suffix)]
                                    for suffix in ("", "_reassigned")]
                    ref = paired_miou(own, swapped, groups=groups[start:], draws=59, seed=42, tail=0)
                    assert effects[distance] == {k: ref[k] for k in ("gain_pp", "ci_low_pp", "ci_high_pp")}
                assert effects["interaction"]["gain_pp"] == pytest.approx(
                    effects["d2"]["gain_pp"] - effects["d1"]["gain_pp"], abs=2e-12)
    public = json.dumps(report, allow_nan=False)
    assert "private_" not in public and "donor_ids" not in public and '"passed"' not in public


@pytest.mark.parametrize("family", ["common", "raw"])
def test_single_diagnostic_family_is_order_invariant_and_needs_donors(family):
    data, donors = _donor_replay((family,))
    with pytest.raises(ValueError, match="donor_ids"):
        analyze_replay(data, 42)
    changed = _seal(dict(ids=data["ids"][::-1], methods=data["methods"][::-1],
                         counts=data["counts"][::-1, ::-1], sites=data["sites"][::-1, ::-1]))
    result = analyze_replay(data, 42, donor_ids=donors)["splits"]["all"]["diagnostics"]
    assert set(result) == {"bootstrap", family} and result["bootstrap"]["draws"] == 20_000
    assert analyze_replay(changed, 42, donor_ids=donors)["splits"]["all"]["diagnostics"] == result


@pytest.mark.parametrize("exact,near", [([0], []), ([], [5]), ([], [7, 8]), ([2], [3, 4])])
def test_filters_cannot_split_donor_pairs_or_triples(exact, near):
    data, donors = _donor_replay()
    with pytest.raises(ValueError, match="splits a donor cycle"):
        analyze_replay(data, 42, donor_ids=donors, exclude_exact=data["ids"][exact],
                       exclude_near=data["ids"][near], draws=3)


def test_donor_permutation_requires_exact_id_coverage_and_cycles_of_two_or_three():
    data, donors = _donor_replay()
    ids = data["ids"]
    bad_maps = [dict(list(donors.items())[1:]), dict(donors, extra="extra"),
                {**donors, ids[0]: ids[3]},  # duplicate donor
                {**donors, ids[0]: ids[0], ids[1]: ids[1]},  # self loops
                {**donors, ids[1]: ids[5], ids[6]: ids[0]}]  # four-cycle
    for bad in bad_maps:
        with pytest.raises(ValueError, match="[Dd]onor"):
            analyze_replay(data, 42, donor_ids=bad, draws=3)


def test_no_diagnostic_preserves_output_but_checks_any_supplied_donors():
    main, donors = _donor_replay(())
    assert analyze_replay(main, 42, draws=5) == analyze_replay(main, 42, donor_ids=donors, draws=5)
    with pytest.raises(ValueError, match="permutation"):
        analyze_replay(main, 42, donor_ids={}, draws=5)
    partial = _merged()
    assert "diagnostics" not in analyze_replay(partial, 42, draws=5)["splits"]["all"]
    with pytest.raises(ValueError, match="Incomplete common"):
        analyze_replay(partial, 42, donor_ids=dict(zip(partial["ids"], partial["ids"][::-1], strict=True)),
                       draws=5)


@pytest.mark.parametrize("correct", [False, True])
def test_256_image_calibration_with_rare_or_zero_hits_and_void_resamples(correct):
    small, _ = _donor_replay()
    methods = (*small["methods"], "grid", "random", "random_d2", "boundary_d2",
               "lookwhere_reassigned", "lookwhere_nms_reassigned", "t242_d2_reassigned", "t243_d2_reassigned")
    assert len(methods) == 37
    ids = np.array([f"synthetic-{i:03d}" for i in range(256)])
    donors = dict(zip(ids, ids[np.arange(len(ids)) ^ 1], strict=True))
    sites = np.broadcast_to(small["sites"][0, 0], (256, 37, 72))
    counts = np.zeros((256, 37, 2, 150), dtype=np.int64)
    # Only one image has labels. Roughly 37% of initial draws are all void.
    # Zero intersections with nonzero unions are legitimate zero scores.
    counts[0, :, 1, 149] = 518**2
    if correct:
        counts[0, :, 0, 149] = 518**2
    else:
        counts[0, :, 1, 0] = 518**2  # prediction-only class
    data = _seal(dict(ids=ids, sites=sites, counts=counts, methods=methods))
    with np.errstate(all="raise"):
        report = analyze_replay(data, 42, donor_ids=donors, draws=257)
    split = report["splits"]["all"]
    assert split["images"] == 256 and split["valid_pixels"] == 518**2
    for method in split["methods"].values():
        assert method["miou_pct"] == (100 if correct else 0)
        assert method["support"] == (1 if correct else 2)
        assert len(method["union_pixels"]) == 150 and method["union_pixels"][149] == 518**2
    zero = dict(gain_pp=0., ci_low_pp=0., ci_high_pp=0.)
    assert all(result == zero for result in split["comparisons"].values())
    assert split["diagnostics"]["common"]["t242"]["interaction"] == zero
    assert split["diagnostics"]["raw"]["t243"]["d2"] == zero
    json.dumps(report, allow_nan=False)


def test_reject_invalid_draw_count_and_unsafe_integer_reductions():
    data = _merged()
    for draws in (0, True, 1.5, -1):
        with pytest.raises(ValueError, match="draw count"):
            analyze_replay(data, 42, draws=draws)
    counts = np.full_like(data["counts"], np.iinfo(np.uint64).max, dtype=np.uint64)
    with pytest.raises(ValueError, match="integer range"):
        analyze_replay(dict(data, counts=counts), 42, draws=1)


def test_scene_sensitivity_links_donor_cycles_and_preserves_image_estimand():
    data, donors = _donor_replay()
    scenes = {key: key for key in donors}
    scenes["private_0"] = scenes["private_2"]
    reference = analyze_replay(data, 42, donor_ids=donors, draws=37)["splits"]["all"]
    grouped = analyze_replay(data, 42, donor_ids=donors, scene_ids=scenes, draws=37)["splits"]["all"]
    assert grouped["comparisons"] == reference["comparisons"]
    assert grouped["scene_sensitivity"]["units"] == 9
    groups = grouped["diagnostics"]["bootstrap"]
    assert groups["unit"] == "linked_scenes_and_donors"
    assert (groups["units"], groups["maximum_group"]) == (3, 5)
    del scenes["private_1"]
    with pytest.raises(ValueError, match="scene assignment"):
        analyze_replay(data, 42, donor_ids=donors, scene_ids=scenes, draws=10)
