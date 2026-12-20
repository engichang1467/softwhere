"""Synthetic routes and anonymous counts only. Keep all image and PDF output in memory."""

from copy import deepcopy
from fractions import Fraction
import io
from itertools import product
import re
import math
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image
import pytest

with TemporaryDirectory() as _cache, patch.dict("os.environ", MPLCONFIGDIR=_cache):
    import cap_plates as art
    import plates


FILES = ("r08-simultaneous",)


def _panel(pairs, pad=0, grids=(37, 38), counts=None):
    """Every pair gives the two seed gains in pp for one toy feasible choice."""
    vals = [(Fraction(str(a)), Fraction(str(b))) for a, b in pairs]
    pad = Fraction(str(pad))
    rows, lows, highs = [], [], []
    for w in range(9):
        weighted = [(w*a+(8-w)*b)/8 for a, b in vals]
        j = weighted.index(max(weighted))
        a, b = vals[j]
        h0, h1 = (5094+j, 5100-j) if counts is None else counts[j]
        lows.append(min(a, b))
        highs.append(weighted[j]+pad)
        rows.append(dict(w=w, miou0=float(grids[0]+a), miou1=float(grids[1]+b),
                         hits0=h0, hits1=h1, attained=math.floor(min(a, b)*10**8)/10**8,
                         ceiling=math.ceil((weighted[j]+pad)*10**8)/10**8))
    return dict(rows=rows, floor0=5094, floor1=5081, grid0=grids[0], grid1=grids[1],
                strict=1 if max(lows) > 0 else (-1 if min(highs) <= 0 else 0),
                best=lows.index(max(lows)), tight=highs.index(min(highs)))


def _data():
    vals = [(-1.25, .99), (-.21, .57), (-.04, .26), (.4, -.35), (.9, -1.33)]
    return {"scene": _panel(vals, .015), "image": _panel(vals+[(.14, .32)], .001)}


class _Folder(dict):
    def mkdir(self, *, parents, exist_ok):
        assert parents and not exist_ok and not self

    def __truediv__(self, key):
        assert key not in self
        self[key] = io.BytesIO()
        return self[key]


def _render(data, monkeypatch):
    folder, texts = _Folder(), []
    original, before = plates.check, plates.plt.get_fignums()

    def checked(f):
        original(f)
        texts.append([x.get_text() for x in f.texts])

    with monkeypatch.context() as m:
        m.setattr(plates, "Path", lambda path: path)
        m.setattr(plates, "check", checked)
        art.render(data, folder)
    assert before == plates.plt.get_fignums()
    assert list(folder) == ["cap.pdf", *(name+".png" for name in FILES)]
    files = {name: buf.getvalue() for name, buf in folder.items()}
    assert len(re.findall(rb"/Type /Page\b", files["cap.pdf"])) == len(texts) == 1
    for name in FILES:
        with Image.open(io.BytesIO(files[name+".png"])) as im:
            assert im.size == (round(plates.WIDTH*plates.DPI), round(plates.HEIGHT*plates.DPI))
            im.verify()
    return files, texts



def test_nine_scene_weights_and_compact_image_sensitivity(monkeypatch):
    data = _data()
    original = deepcopy(data)
    files, [labels] = _render(data, monkeypatch)
    assert data == original
    assert "Unresolved" in labels and "Feasible with labels" in labels
    assert all(labels.count(f"{w}/8") == 1 for w in range(9))
    assert "Lower   −0.21000000 pp   (3/8)" in labels
    assert "Upper   +0.13375000 pp   (5/8)" in labels
    assert "Lower   +0.14000000 pp   (4/8)" in labels
    assert any("5,094 hits" in text and "37.00000000%" in text for text in labels)
    assert any("5,081 hits" in text and "38.00000000%" in text for text in labels)
    data["scene"]["rows"][0]["metadata"] = "ANONYMOUS_SYNTHETIC_MARKER"
    assert _render(data, monkeypatch) == (files, [labels])


@pytest.mark.parametrize("gain,pad,expected", [
    ("-0.00000001", 0, "Ruled out"),
    ("0.00000001", 0, "Feasible with labels"),
    ("-0.000000001", 0, "Ruled out"),
    ("0.000000001", 0, "Feasible with labels"),
    (0, 0, "Ruled out"),
    (0, "0.000000001", "Unresolved"),
    ("-0.125", "0.125", "Ruled out"),
])
def test_zero_endpoints_and_tie_breaks(gain, pad, expected):
    row = _panel([(gain, gain)], pad)
    panel = art._panel(row)
    assert art._status(panel)[0] == expected
    assert panel["best"]["w"] == panel["tight"]["w"] == 0
    with pytest.raises(ValueError):
        art._panel(dict(row, strict=True))


def test_printed_tie_preserves_exact_extremum():
    row = _panel([(".100000001", ".100000003"), (".100000004", ".100000002")])
    panel = art._panel(row)
    assert panel["best"]["w"] != 0
    assert panel["tight"]["w"] != 0
    with pytest.raises(ValueError):
        art._panel(dict(row, strict=0))


@pytest.mark.parametrize("grid,gain", [(100, -100), (0, 100), (0, 0)])
def test_extreme_signs_and_collapsed_intervals(grid, gain, monkeypatch):
    row = _panel([(gain, gain)], grids=(grid, grid))
    _, [labels] = _render({"scene": row, "image": row}, monkeypatch)
    assert labels.count(art._endpoint(gain, "down")) == (36 if grid == gain == 0 else 18)


def test_upper_requires_all_witnesses_at_all_weights():
    data = _data()
    # Still above its row minimum and above the aggregate lower. Invalid for
    # the weighted gain of another observed route at this same weight.
    data["scene"]["rows"][4].update(miou0=35.75, miou1=38.99, attained=-1.25,
                                      hits0=5094, hits1=5100, ceiling=.17)
    with pytest.raises(ValueError, match="Weighted ceiling"):
        art._validate(data)
    # A scene route remains feasible even if absent from the image witnesses.
    data["image"] = _panel([(.05, .05)], pad=.1)
    with pytest.raises(ValueError, match="Weighted ceiling"):
        art._validate(data)


def test_image_witness_can_fall_even_when_true_maximum_cannot():
    d = _data()
    d["image"] = _panel([(-.4, -.4)], pad=2)
    scene, image = art._validate(d)
    assert image["best"]["lower"] < scene["best"]["lower"]



@pytest.mark.parametrize("arms", [2, 5])
def test_bounds_against_all_constrained_assignments(arms):
    """Use a small constant-union example so weighted cost and weighted gain agree exactly."""
    import numpy as np

    n = 3
    d0 = np.array([[a for a in range(arms)] for _ in range(n)], dtype=np.int64)
    d1 = arms-1-d0
    budget = (n*(arms-1)+1)//2
    outcomes, counts = [], []
    for route in product(range(arms), repeat=n):
        idx = np.arange(n), route
        x, y = int(d0[idx].sum()), int(d1[idx].sum())
        if x > budget or y > budget:
            continue
        a = Fraction(sum((j+1)*arm for j, arm in enumerate(route)), 13)-1
        b = Fraction(sum((j+1)*(arms-arm-1) for j, arm in enumerate(route)), 11)-1
        outcomes.append((a, b))
        counts.append((5094+budget-x, 5081+budget-y))
    assert 0 < len(outcomes) < arms**n
    exact = max(min(pair) for pair in outcomes)
    raw = _panel(outcomes, counts=counts)
    scene, _ = art._validate(dict(scene=raw, image=raw))
    assert scene["best"]["lower"] <= exact <= scene["tight"]["upper"]
    for r in scene["rows"]:
        assert r["lower"] <= exact <= r["upper"]
        w = r["w"]
        optimum = max((w*a+(8-w)*b)/8 for a, b in outcomes)
        assert 0 <= r["upper"]-optimum < Fraction(1, 10**8)


@pytest.mark.parametrize("bad", [
    lambda p: p["rows"].pop(),
    lambda p: p["rows"].reverse(),
    lambda p: p.update(floor0=5093),
    lambda p: p.update(floor1=5082),
    lambda p: p.update(best=True),
    lambda p: p.update(best=2),
    lambda p: p.update(strict=2),
    lambda p: p.update(tight=0),
    lambda p: p.update(grid1=float("inf")),
    lambda p: p["rows"][0].update(w=False),
    lambda p: p["rows"][4].update(hits0=5093),
    lambda p: p["rows"][0].update(hits1=5080),
    lambda p: p["rows"][3].update(hits1=8490),
    lambda p: p["rows"][8].update(hits0=5094.5),
    lambda p: p["rows"][0].update(ceiling=float("nan")),
    lambda p: p["rows"][2].update(miou0=100.1),
    lambda p: p["rows"][3].update(attained=-.20999999),
    lambda p: p["rows"][3].update(ceiling=.222222222),
    lambda p: p["rows"][5].pop("attained"),
])
def test_malformed_summaries_fail_before_render(bad):
    data, out = _data(), _Folder()
    bad(data["scene"])
    with pytest.raises(ValueError):
        art.render(data, out)
    assert not out
