"""Synthetic paired questions only. No checkpoints, data, Torch or decoder."""

import json

import numpy as np
import pytest

from textaware.support_stats import summarize


TAGS = ("LA42", "LC42", "LX42", "LX43", "LC43", "LA43")
CONDITIONS = ("MN", "SN", "MR", "SR", "T")
PRIMARY = {"LC42/S", "LC43/S", "LC-LX42/S", "LC-LX43/S"}
BASE = [37*y+x for y in range(4, 12, 2) for x in range(0, 36, 2)][::-1]
OTHER = [1368, *BASE[1:]]


def _score(margin):
    return [-4. + min(0, margin), -4. - max(0, margin)]


def _panels():
    support = dict(LA42=0, LC42=2, LX42=1, LX43=2, LC43=4, LA43=0)
    panels = {tag: [] for tag in TAGS}
    for tag in TAGS:
        aware = not tag.startswith("LA")
        for i in range(64):
            pair = []
            for q in (0, 1):
                scores = {"MN": _score(1-2*q+int(aware)), "SN": _score(1-2*q),
                          "MR": _score(q-1+support[tag]), "SR": _score(q-1), "T": _score(q-i/128)}
                pair.append(dict(sites=list(OTHER if q and aware else BASE), tokens=[1+q, 2-q], scores=scores))
            panels[tag].append(pair)
    return panels


def _support(panel, values):
    for pair, value in zip(panel, values, strict=True):
        for row in pair:
            row["scores"]["SR"] = _score(0)
            row["scores"]["MR"] = _score(float(value))


def test_exact_schema_units_and_counts():
    panels = _panels()
    before = json.dumps(panels)
    result = summarize(panels)
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert before == json.dumps(panels)
    assert {k: v for k, v in result.items() if k not in ("arms", "effects")} == dict(
        images=64, seeds=[42, 43], bootstrap_seed=42, draws=20_000, family_size=4, passed=True)
    assert set(result["arms"]) == set(TAGS)
    for tag, row in result["arms"].items():
        assert set(row) == {"margins", "wins", "ties", "order_changed", "set_changed", "jaccard"}
        for field in ("margins", "wins", "ties"):
            assert set(row[field]) == set(CONDITIONS)
            if field != "margins":
                assert all(type(n) is int and 0 <= n <= 128 for n in row[field].values())
        assert type(row["order_changed"]) is type(row["set_changed"]) is int
        if tag.startswith("LA"):
            assert row["order_changed"] == row["set_changed"] == 0 and row["jaccard"] == 1.
            for term in ("S", "O", "N"):
                assert result["effects"][tag+"/"+term]["mean"] == 0
    arm = result["arms"]["LC42"]
    text = .5 - 31.5/128
    assert arm["margins"] == dict(MN=1., SN=0., MR=1.5, SR=-.5, T=text)
    assert arm["wins"] == dict(MN=64, SN=64, MR=128, SR=0, T=64)
    assert arm["ties"] == dict(MN=64, SN=0, MR=0, SR=64, T=1)
    assert arm["order_changed"] == arm["set_changed"] == 64
    assert arm["jaccard"] == pytest.approx(71/73)
    effects = result["effects"]
    assert set(effects) == {f"{t}/{k}" for t in TAGS for k in "SONV"} | {"LC-LX42/S", "LC-LX43/S"}
    for k, row in effects.items():
        assert set(row) == {"mean", "lo", "hi", "adj_lo", "adj_hi"}
        assert row["lo"] <= row["hi"]
        if k in PRIMARY:
            assert row["adj_lo"] > 0 and row["adj_hi"] >= row["hi"]
        else:
            assert row["adj_lo"] is None and row["adj_hi"] is None
    assert [effects[f"LC42/{k}"]["mean"] for k in "SONV"] == [2., -1., 1., 1.5-text]
    assert effects["LC-LX42/S"]["mean"] == 1. and effects["LC-LX43/S"]["mean"] == 2.


def test_joint_64_image_draws_match_direct_reference():
    panels = _panels()
    x = np.arange(64)
    lc = (x % 7 - 2)/4
    lx = (x % 5 - 2)/8
    _support(panels["LC42"], lc)
    _support(panels["LX42"], lx)
    _support(panels["LC43"], 2 + lx)
    _support(panels["LX43"], 1 + lx)
    for pair, value in zip(panels["LC42"], lc, strict=True):
        # Large opposite effects must cancel within each image before the draw.
        for q, row in enumerate(pair):
            row["scores"]["MR"] = _score(float(value + (10 if q else -10)))
    results = summarize(panels)
    assert summarize(dict(reversed(panels.items()))) == results
    ids = np.random.Generator(np.random.PCG64(42)).integers(64, size=(20_000, 64))
    for name, image_effect in {"LC42/S": lc, "LX42/S": lx, "LC42/O": 1-lc,
                               "LC42/V": lc-(.5-x/128), "LC-LX42/S": lc-lx,
                               "LC43/S": 2+lx, "LC-LX43/S": np.ones(64)}.items():
        row = results["effects"][name]
        assert row["mean"] == pytest.approx(image_effect.mean(), abs=1e-14)
        draws = image_effect[ids].mean(axis=1)
        bounds = np.quantile(draws, [.025, .975, .00625, .99375])
        np.testing.assert_allclose([row["lo"], row["hi"]], bounds[:2], atol=1e-14, rtol=0)
        if name in PRIMARY:
            np.testing.assert_allclose([row["adj_lo"], row["adj_hi"]], bounds[2:], atol=1e-14, rtol=0)
    assert results["effects"]["LC-LX43/S"]["adj_lo"] == 1.


@pytest.mark.parametrize("key", sorted(PRIMARY))
def test_each_primary_zero_alone_blocks(key):
    panels = _panels()
    seed = key.split("/")[0][-2:]
    _support(panels["LC"+seed], [1 if "-" in key else 0]*64)
    _support(panels["LX"+seed], [1 if "-" in key else -1]*64)
    result = summarize(panels)
    assert result["effects"][key]["adj_lo"] == 0
    assert all(result["effects"][k]["adj_lo"] > 0 for k in PRIMARY - {key})
    assert result["passed"] is False


def test_nominal_pass_and_positive_means_do_not_rescue_adjusted_failure():
    panels = _panels()
    s = np.repeat([-1., 1.], 32) + .28125
    _support(panels["LC42"], s)
    _support(panels["LX42"], s-1)
    result = summarize(panels)
    row = result["effects"]["LC42/S"]
    assert row["adj_lo"] < 0 < row["lo"] < row["mean"]
    assert all(result["effects"][k]["lo"] > 0 for k in PRIMARY)
    assert result["passed"] is False


def test_count_identical_order_only_and_membership_changes_without_filtering():
    panels = _panels()
    for i, pair in enumerate(panels["LC42"][:32]):
        pair[1]["sites"] = list(reversed(BASE)) if i else list(BASE)
        if i == 0:
            for row in pair:
                scores = row["scores"]
                scores["SN"] = scores["MN"].copy()
                scores["SR"] = scores["MR"].copy()
    # Equal reference lengths do not imply equal colors. Sites 36 and 37
    # touch in flat address order but are at opposite edges of the grid.
    for panel in panels.values():
        for row in panel[0]:
            row["tokens"] = [1, 1]
    for row in panels["LA43"][0]:
        row["sites"] = [36, 37] + BASE[2:]
    result = summarize(panels)
    info = result["arms"]["LC42"]
    assert (info["order_changed"], info["set_changed"]) == (63, 32)
    assert info["jaccard"] == pytest.approx((1+71/73)/2)
    assert result["effects"]["LC42/S"]["mean"] == 2 * 63/64


@pytest.mark.parametrize("case", [
    "root", "missing_tag", "unknown_tag", "tuple_panel", "short", "long", "empty_pair", "third",
    "tuple_pair", "record", "missing_row_field", "extra_row_field", "missing_condition",
    "extra_condition", "scores_type", "one_score", "three_scores", "score_tuple", "nan", "inf",
    "minus_inf", "positive", "string", "bool_score", "overflow", "missing_length", "third_length",
    "bool_length", "zero_length", "long_length", "float_length", "tokens_tuple", "nonreciprocal",
    "other_lengths", "other_text", "other_image", "wrong_recipient", "short_sites", "long_sites",
    "sites_tuple", "out_of_range", "negative", "float_site", "bool_site", "duplicate", "horizontal",
    "vertical", "diagonal", "other_diagonal", "la_sites", "la_native", "la_raster", "identical_order",
])
def test_reject_corrupt_panel(case):
    panels = _panels()
    tag = "LA42" if case.startswith("la_") else "LC42"
    panel = panels[tag]
    pair = panel[0]
    row = pair[0]
    scores, tokens, sites = row["scores"], row["tokens"], row["sites"]
    if case == "root":
        panels = list(panels)
    elif case == "missing_tag":
        del panels["LX43"]
    elif case == "unknown_tag":
        panels["C43"] = panels.pop("LC43")
    elif case == "tuple_panel":
        panels[tag] = tuple(panel)
    elif case == "short":
        panel.pop()
    elif case == "long":
        panel.append(pair)
    elif case == "empty_pair":
        pair.clear()
    elif case == "third":
        pair.append(row)
    elif case == "tuple_pair":
        panel[0] = tuple(pair)
    elif case == "record":
        pair[0] = None
    elif case == "missing_row_field":
        del row["sites"]
    elif case == "extra_row_field":
        row["extra"] = 1
    elif case == "missing_condition":
        del scores["SR"]
    elif case == "extra_condition":
        scores["extra"] = [-2., -3.]
    elif case == "scores_type":
        row["scores"] = list(scores)
    elif case == "one_score":
        scores["SN"].pop()
    elif case == "three_scores":
        scores["SN"].append(-1.)
    elif case == "score_tuple":
        scores["SN"] = tuple(scores["SN"])
    elif case in ("nan", "inf", "minus_inf", "positive", "string", "bool_score", "overflow"):
        scores["SR"][1] = dict(nan=float("nan"), inf=float("inf"), minus_inf=-float("inf"),
                               positive=1e-12, string="-1", bool_score=False, overflow=-(10**500))[case]
    elif case == "missing_length":
        tokens.pop()
    elif case == "third_length":
        tokens.append(1)
    elif case in ("bool_length", "zero_length", "long_length", "float_length"):
        tokens[0] = dict(bool_length=True, zero_length=0, long_length=17, float_length=2.)[case]
    elif case == "tokens_tuple":
        row["tokens"] = tuple(tokens)
    elif case == "nonreciprocal":
        tokens.reverse()
    elif case == "other_lengths":
        tokens.reverse()
        pair[1]["tokens"].reverse()
    elif case == "other_text":
        scores["T"] = [v-1 for v in scores["T"]]
    elif case == "other_image":
        panel[0], panel[1] = panel[1], panel[0]
    elif case == "wrong_recipient":
        pair.reverse()
    elif case == "short_sites":
        sites.pop()
    elif case == "long_sites":
        sites.append(1367)
    elif case == "sites_tuple":
        row["sites"] = tuple(sites)
    elif case in ("out_of_range", "negative", "float_site", "bool_site", "duplicate"):
        sites[0] = dict(out_of_range=1369, negative=-1, float_site=312., bool_site=True, duplicate=sites[1])[case]
    elif case in ("horizontal", "vertical", "diagonal", "other_diagonal"):
        sites[0] = sites[1] + dict(horizontal=1, vertical=37, diagonal=38, other_diagonal=36)[case]
    elif case == "la_sites":
        row["sites"] = list(OTHER)
    elif case in ("la_native", "la_raster"):
        key = "SN" if case == "la_native" else "SR"
        scores[key] = [v-1 for v in scores[key]]  # Same margin, corrupted log probabilities.
    elif case == "identical_order":
        pair[1]["sites"] = list(sites)
    else:
        pytest.fail("unimplemented test case")
    with pytest.raises(ValueError):
        summarize(panels)


def test_unrepresentable_scores_cannot_cancel_before_validation():
    panels = _panels()
    panels["LC42"][0][0]["scores"]["MR"] = [-(10**500), -(10**500)]
    with pytest.raises(ValueError):
        summarize(panels)


def test_complete_ties_preserve_denominators_and_block_follow_up():
    panels = _panels()
    for panel in panels.values():
        for pair in panel:
            for row in pair:
                row["scores"] = {key: [-2., -2.] for key in CONDITIONS}
    result = summarize(panels)
    assert result["passed"] is False
    for arm in result["arms"].values():
        assert all(n == 128 for n in arm["ties"].values())
        assert all(n == 0 for n in arm["wins"].values())
    for effect in result["effects"].values():
        assert effect["mean"] == effect["lo"] == effect["hi"] == 0.
