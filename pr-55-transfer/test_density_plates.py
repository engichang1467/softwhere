"""Synthetic class counts and in-memory galleries for the PR55 density adapter."""

from copy import deepcopy
import io
import json
import math
import re
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image
import pytest

with TemporaryDirectory() as _cache, patch.dict("os.environ", MPLCONFIGDIR=_cache):
    import density_plates as art
    import plates


FILES = ("d01-attribution", "d02-controls", "d03-games", "d04-sensitivity", "d05-turnover")
SIZES = (663, 546, 810)
TARGETS = (782, 2112, 8489)


def _arm(kind, j, case, classes=7):
    # Each column supplies two equally frequent classes with symmetric
    # confusions. Some pairs are absent in each group. Extra columns have
    # zero union everywhere. These are invented counts, never panel inputs.
    count = np.array([[46_000_000, 36_000_000, 0], [22_000_000, 0, 41_000_000],
                      [0, 36_000_000, 63_334_398]], dtype=np.int64)
    base = count * np.array([[700, 440, 500], [610, 500, 800], [500, 670, 470]])//1000
    delta = np.array([[40, -45, 0], [9, 0, -20], [0, -51, 49]]) * (1 if j == 0 else -1)
    if case == "wide":
        correct = count if kind in (1, 4) else np.zeros_like(count)
    elif case == "identical":
        correct = base
    elif case == "tiny":
        correct = base + np.sign(delta)*kind
    else:
        correct = base + (count*delta//2000)*kind
    counts = np.stack((correct, 2*count-correct), axis=1)
    return np.pad(np.repeat(counts, 2, axis=2), ((0, 0), (0, 0), (0, classes-6)))


def _score(t):
    i, u = t
    return 100*float(np.mean(i[u > 0]/u[u > 0]))


def _estimate(values, case):
    def ci(x):
        w = {"wide": 100., "tiny": 4e-6, "identical": 0., "mixed": .398}[case]
        return dict(estimate=x, low=x-w, high=x+.8*w)

    # Direct subset weights, independent of the gallery's path enumeration.
    result = []
    for bit in (1, 2, 4):
        result.append(ci(sum((values[m | bit]-values[m])*(2, 1, 2)[m.bit_count()]
                             for m in range(8) if not m & bit)/6))
    return dict(gap=ci(values[7]-values[0]), effects=result, values=values)


def _pair(a, b, case):
    values = [_score(sum(a[i] if m & (1 << i) else b[i] for i in range(3))) for m in range(8)]
    out = _estimate(values, case)
    ia, ua = a.sum(0).astype(float)
    ib, ub = b.sum(0).astype(float)
    active = (ua > 0) & (ub > 0)
    bins = []
    for i, (aa, bb) in enumerate(zip(a, b, strict=True)):
        di, du = (aa-bb)[:, active]
        changes = ((di*(ua[active]+ub[active])-du*(ia[active]+ib[active]))
                   / (2*ua[active]*ub[active]))
        bins.append(dict(n=SIZES[i], targets=TARGETS[i], pixels=int(aa.sum())//2,
                         candidate=_score(aa), base=_score(bb), ratio=100*float(changes.mean())))
    out["bins"] = bins
    rows = {}
    px = bins[2]["pixels"]
    change = int((a[2, 0]-b[2, 0]).sum())
    unchanged = case == "identical"
    sizes = (0, 0, 0, 810) if unchanged else (156, 189, 140, 325)
    for i, (k, n) in enumerate(zip(("more", "less", "swapped", "unchanged"), sizes)):
        def split(v):
            total = abs(v)
            part = total*n//810 if i != 3 else total-sum(total*size//810 for size in sizes[:3])
            return -part if v < 0 else part
        if case == "wide" or unchanged:
            up, down = n*int(change > 0), n*int(change < 0)
        else:
            up, down = n//(2+i), n//3
        rows[k] = dict(n=n, gained=n*(2, 1, 1, 0)[i], lost=n*(1, 2, 1, 0)[i],
                       up=up, down=down, flat=n-up-down, net_pixels=split(change), pixels=split(px),
                       ratio=bins[2]["ratio"]*n/810)
    out["turnover"] = rows
    return out


def _data(case="mixed", classes=7):
    result = {}
    for j, seed in enumerate(("42", "43")):
        a = [_arm(i, j, case, classes) for i in range(7)]
        cell = {"live": _pair(a[1], a[0], case), "frozen": _pair(a[2], a[4], case)}
        for i, k in enumerate(("initial", "task", "grid", "d2"), 3):
            cell[k] = _pair(a[1], a[i], case)
        mixed = [x-y for x, y in zip(cell["live"]["values"], cell["frozen"]["values"], strict=True)]
        cell["interaction"] = _estimate(mixed, case)
        result[seed] = cell
    return json.loads(json.dumps(result, allow_nan=False))


class _Memory(dict):
    def mkdir(self, parents, exist_ok):
        assert parents and not exist_ok and not self

    def __truediv__(self, key):
        assert key not in self
        self[key] = io.BytesIO()
        return self[key]


def _render(data, monkeypatch):
    folder = _Memory()
    check, pages = plates.check, []
    charts = plates.plt.get_fignums()
    with monkeypatch.context() as patcher:
        def checked(f):
            check(f)
            pages.append([t.get_text() for t in f.texts])
        patcher.setattr(plates, "Path", lambda x: x)
        patcher.setattr(plates, "check", checked)
        art.render(data, folder)
    assert charts == plates.plt.get_fignums()
    assert list(folder) == ["density-transfer.pdf", *(name+".png" for name in FILES)]
    results = {k: stream.getvalue() for k, stream in folder.items()}
    assert len(re.findall(rb"/Type /Page\b", results["density-transfer.pdf"])) == len(pages) == 5
    for filename in FILES:
        with Image.open(io.BytesIO(results[filename+".png"])) as im:
            assert im.size == (round(plates.WIDTH*plates.DPI), round(plates.HEIGHT*plates.DPI))
            im.verify()
    return results, pages


def test_deterministic_no_leakage_and_full_coverage(monkeypatch):
    data = _data()
    before = deepcopy(data)
    files, pages = _render(data, monkeypatch)
    assert before == data
    data["42"]["live"]["bins"][1]["other"] = "PRIVATE_SENTINEL"
    data["43"]["interaction"]["gap"]["other"] = "PRIVATE_SENTINEL"
    data["43"]["task"]["turnover"]["less"]["extra"] = "PRIVATE_SENTINEL"
    replay, _ = _render(data, monkeypatch)
    assert files == replay
    assert all(b"PRIVATE_SENTINEL" not in content for content in files.values())
    for k in ("EEE", "REE", "ERE", "EER", "RRE", "RER", "ERR", "RRR"):
        assert pages[2].count(k) == 2
    for cell in before.values():
        for k in ("live", "frozen", "interaction"):
            for effect in [cell[k]["gap"], *cell[k]["effects"]]:
                assert art._ci(effect) in pages[0]
        for k in ("initial", "task", "grid", "d2"):
            assert art._ci(cell[k]["gap"]) in pages[1]
        for k in ("live", "frozen"):
            for x in cell[k]["values"]:
                assert art._fmt(x, 4, signed=False) in pages[2]
            for b in cell[k]["bins"]:
                assert art._fmt(b["ratio"], 4) in pages[3]
                assert art._fmt(b["candidate"]-b["base"]) in pages[3]
        for k in ("live", "initial"):
            for b in cell[k]["turnover"].values():
                assert art._fmt(b["net_pixels"], 0) in pages[4]
                assert art._fmt(b["ratio"], 4) in pages[4]


@pytest.mark.parametrize("case", ["wide", "identical", "tiny"])
def test_extreme_extents_and_degenerate_comparisons(case, monkeypatch):
    _, pages = _render(_data(case), monkeypatch)
    if case == "wide":
        assert "+200.000" in pages[0]
    if case == "tiny":
        assert any("e−" in text for text in pages[1])
    if case == "identical":
        assert "[0, 0]" in pages[0] and "0" in pages[4]


def test_subgroup_averaging_is_wrong_and_missing_union_is_skipped():
    a, b = _arm(1, 0, "mixed"), _arm(0, 0, "mixed")
    assert a.shape == (3, 2, 7) and not a[:, 1, -1].any()
    assert not a[0, 1, 4] and a[2, 1, 4]
    pair = _pair(a, b, "mixed")
    full = _score(a.sum(0))
    assert math.isclose(pair["values"][7], full)
    assert not math.isclose(sum(w*v["candidate"] for w, v in zip(SIZES, pair["bins"]))/2019, full)
    assert not math.isclose(pair["effects"][0]["estimate"], pair["bins"][0]["ratio"])
    assert _score(np.array([[3, 0, 0], [4, 0, 7]])) == 37.5  # prediction-only counts, absent excluded
    for cols in (6, 7, 13, 150):
        data = _data(classes=cols)
        art._validate(data)
        assert math.isclose(data["42"]["live"]["values"][7], full)


def test_candidate_reference_reversal_complements_masks_and_negates_terms():
    a, b = _arm(1, 0, "mixed"), _arm(0, 0, "mixed")
    ab, ba = (_pair(x, y, "mixed") for x, y in ((a, b), (b, a)))
    for record in (ab, ba):
        art._game(record, False)
        art._turnover(record)
    assert ab["values"] == ba["values"][::-1]
    for i in range(3):
        assert ab["effects"][i]["estimate"] == pytest.approx(-ba["effects"][i]["estimate"])
        assert ab["bins"][i]["ratio"] == pytest.approx(-ba["bins"][i]["ratio"])
        assert ab["bins"][i]["base"] == ba["bins"][i]["candidate"]


def _perturb_shared_game(cell):
    # Attacks that conserve the endpoints and the sum must still fail.
    c = cell["live"]
    c["effects"][0]["estimate"] += .1
    c["effects"][1]["estimate"] -= .1


def _fake_interaction(cell):
    # A self-consistent but backwards interaction.
    cell["interaction"] = _estimate([-v for v in cell["interaction"]["values"]], "mixed")


@pytest.mark.parametrize("change", [
    _perturb_shared_game,
    _fake_interaction,
    lambda c: c.pop("grid"),
    lambda c: c["live"]["values"].pop(),
    lambda c: c["live"]["values"].__setitem__(2, 42.),
    lambda c: c["interaction"]["values"].__setitem__(3, math.nan),
    lambda c: c["task"]["effects"].append(c["task"]["gap"]),
    lambda c: c["task"]["effects"][0].update(low=1., high=-1.),
    lambda c: c["initial"]["gap"].update(high=math.inf),
    lambda c: c["grid"]["bins"].reverse(),
    lambda c: c["grid"]["bins"][0].update(candidate=41.),
    lambda c: c["initial"]["bins"][1].update(pixels=1),
    lambda c: c["frozen"]["bins"][0].update(targets=2000),
    lambda c: c["frozen"]["bins"][1].update(ratio=21.),
    lambda c: c["d2"]["bins"][2].update(base=-1.),
    lambda c: c["task"]["turnover"]["more"].update(n=True),
    lambda c: c["frozen"]["turnover"]["less"].update(lost=0),
    lambda c: c["live"]["turnover"]["swapped"].update(gained=120),
    lambda c: c["live"]["turnover"]["unchanged"].update(gained=1),
    lambda c: c["initial"]["turnover"]["more"].update(net_pixels=5_000_000_000),
    lambda c: c["initial"]["turnover"]["swapped"].update(flat=999),
    lambda c: c["initial"]["turnover"]["less"].update(ratio=42.),
    lambda c: c["grid"]["turnover"]["less"].update(pixels=9),
])
def test_bad_aggregate_never_creates_gallery(change, monkeypatch):
    data = _data()
    change(data["43"])
    monkeypatch.setattr(plates, "document", lambda *a: pytest.fail("opened output"))
    with pytest.raises(ValueError):
        art.render(data, None)


def test_missing_seed_and_empty_row():
    data = _data("identical")
    data["42"]["grid"]["turnover"]["less"]["net_pixels"] = 1
    with pytest.raises(ValueError):
        art._validate(data)
    del data["42"]
    with pytest.raises(ValueError, match="seeds"):
        art._validate(data)


def test_sensitivity_plot_uses_signed_allocation_residual():
    data = _data()
    expected = [b["ratio"]-c["estimate"] for key in ("live", "frozen") for seed in ("42", "43")
                for b, c in zip(data[seed][key]["bins"], data[seed][key]["effects"], strict=True)]
    assert min(expected) < 0 < max(expected)
    with plates.mpl.rc_context():
        plates.style()
        f = art._sensitivity(data)
        try:
            plates.check(f)
            points = [coll.get_offsets()[0, 0] for coll in f.axes[0].collections
                      if isinstance(coll, plates.mpl.collections.PathCollection)]
            np.testing.assert_allclose(points, expected, atol=1e-14, rtol=0)
        finally:
            plates.plt.close(f)


def test_game_codes_in_order_of_density_not_reverse_bit_order():
    data = _data()
    f = art._games(data)
    try:
        labels = [text.get_text() for text in f.texts]
        for mask, code in enumerate(("EEE", "REE", "ERE", "RRE", "EER", "RER", "ERR", "RRR")):
            heads = [i for i, name in enumerate(labels) if name == code]
            for i, seed in zip(heads, ("42", "43"), strict=True):
                expected = [art._fmt(data[seed][name]["values"][mask], 4, signed=False)
                            for name in ("live", "frozen")]
                assert labels[i+1:i+3] == expected
    finally:
        plates.plt.close(f)
