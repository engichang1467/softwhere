"""Synthetic routes and anonymous counts only. Keep all image and PDF output in memory."""

from copy import deepcopy
from fractions import Fraction
import io
from itertools import product
import re
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image
import pytest

with TemporaryDirectory() as _cache, patch.dict("os.environ", MPLCONFIGDIR=_cache):
    import routing_plates as art
    import plates


FILES = ("r01-bound", "r02-recall", "r03-trade", "r04-scenes", "r05-proof")


def _data(mode="mixed"):
    out = {}
    for j, seed in enumerate(("42", "43")):
        start = 37.3+j
        scores = (start, start+.09, start+.22, start+.54, start+.65)
        counts = (5010, 5020, 5300, 5550, 4200)
        if mode == "equal":
            scores, counts = (100,)*5, (8489,)*5
        if mode == "wide":
            scores, counts = (0, 0, 100, 0, 100), (0, 0, 8489, 0, 8489)
        d = out[seed] = {"refs": {}}
        names = ("live_exchange", "live_replay", "frozen", "lookwhere", "grid")
        for name, score, hits in zip(names, scores, counts, strict=True):
            d["refs"][name] = dict(miou=score, covered=hits, crowded=100*hits/8489)
        for i, scale in enumerate(("scene", "image")):
            d[scale] = {}
            for k, pool in enumerate(("live", "five")):
                fixed = max(scores[:2])
                maximum = 5270+180*k+20*i
                constant = 5020+20*k
                best = fixed+.06*k
                w = round(start+.32+.42*k+.02*i, 8)
                u, ind = round(w+(.00000001 if not j else .06), 8), start+1.25+.20*k+.1*i
                if mode == "equal":
                    best = w = u = ind = 100
                    maximum = constant = 8489
                if mode == "wide":
                    best = w = constant = 0
                    u = ind = 100
                    maximum = 0
                floors = dict(live=counts[0], initial=counts[2], within=counts[2]-42, maximum=maximum)
                t = {key: dict(minimum=m, witness=w if m <= maximum else None, upper=u if m <= maximum else None)
                     for key, m in floors.items()}
                d[scale][pool] = dict(units=2010+9*i, components=8489, best=best, witness=w,
                                      upper=u, independent=ind, constant_hits=constant,
                                      max_hits=maximum, constraints=t)
    return out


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
    assert list(folder) == ["routing.pdf", *(name+".png" for name in FILES)]
    files = {name: buf.getvalue() for name, buf in folder.items()}
    assert len(re.findall(rb"/Type /Page\b", files["routing.pdf"])) == len(texts) == 5
    for name in FILES:
        with Image.open(io.BytesIO(files[name+".png"])) as im:
            assert im.size == (round(plates.WIDTH*plates.DPI), round(plates.HEIGHT*plates.DPI))
            im.verify()
    return files, texts



def test_reproducible_gallery_and_display_precision(monkeypatch):
    data = _data()
    pristine = deepcopy(data)
    files, labels = _render(data, monkeypatch)
    assert data == pristine
    assert "37.62000000" in labels[0] and "37.62000001" in labels[0]
    assert any("37.80000000%" in t for t in labels[0])
    assert "−290" in labels[1] and "+150" in labels[1]
    assert labels[2].count("Infeasible") == 2
    assert "≥ 5,258 hits" in labels[2] and "≥ 5,300 hits" in labels[2]
    assert "0.01999999  to  0.02000001" in labels[3]
    assert "Require enough hits" in labels[4]
    # Presentation only consumes explicit numeric fields, even if metadata leaks into the adapter.
    data["43"]["scene"]["live"]["unpublished"] = "SYNTHETIC_PRIVATE_MARKER"
    data["42"]["refs"]["lookwhere"]["debug"] = ["extra", "strings"]
    assert _render(data, monkeypatch) == (files, labels)


@pytest.mark.parametrize("mode", ["equal", "wide"])
def test_extreme_ranges_and_zero_ceiling(mode, monkeypatch):
    _, texts = _render(_data(mode), monkeypatch)
    if mode == "equal":
        assert "100.00000000" in texts[0] and "Infeasible" not in texts[2]
        assert texts[3].count("0.00000000  to  0.00000000") == 4
    else:
        assert texts[2].count("Infeasible") == 8
        assert texts[3].count("0.00000000  to  100.00000000") == 4


@pytest.mark.parametrize("change", [
    lambda d: d.pop("image"),
    lambda d: d["refs"]["frozen"].update(crowded=33),
    lambda d: d["scene"]["live"].update(units=2019),
    lambda d: d["scene"]["live"].update(components=8488),
    lambda d: d["scene"]["live"].update(witness=float("nan")),
    lambda d: d["scene"]["live"].update(witness=True),
    lambda d: d["scene"]["live"].update(independent=35),
    lambda d: d["scene"]["live"].update(best=32),
    lambda d: d["scene"]["live"].update(constant_hits=5019),
    lambda d: d["scene"]["five"].update(max_hits=8490),
    lambda d: d["scene"]["live"]["constraints"]["within"].update(minimum=5257),
    lambda d: d["scene"]["live"]["constraints"]["initial"].update(witness=0, upper=0),
    lambda d: d["scene"]["live"]["constraints"]["live"].update(witness=None),
    lambda d: d["scene"]["live"]["constraints"]["maximum"].update(upper=90),
    lambda d: d["scene"]["live"]["constraints"]["live"].update(witness=30, upper=31),
    lambda d: d["image"]["five"].update(independent=38.6),
])
def test_refuse_contradictions_before_publishing(change):
    data, out = _data(), _Folder()
    change(data["42"])
    with pytest.raises(ValueError):
        art.render(data, out)
    assert not out


def test_round_outward_and_handle_lower_image_witness():
    eps = Fraction(1, 10**12)
    assert art._fmt(37-eps, "down") == "36.99999999"
    assert art._fmt(37+eps, "up") == "37.00000001"
    assert art._fmt(Fraction("37.62000001"), "up") == "37.62000001"
    scene = dict(best=39, witness=41, upper=42)
    image = dict(best=39, witness=40, upper=43)
    assert art._increase(scene, image) == (0, 2)
    assert art._increase(scene, dict(image, upper=41)) == (0, 0)
    with pytest.raises(ValueError):
        art._increase(scene, dict(image, upper=40))



@pytest.mark.parametrize("arms", [2, 5])
def test_arithmetic_guide_and_gain_against_exhaustive_routes(arms):
    """Three synthetic images. The first pair is linked only in the scene calculation."""
    ones = ((0,), (1,), (2,))
    choices = range(arms)

    def check(groups):
        units = range(len(groups))
        routes = list(product(choices, repeat=len(groups)))
        penalties = [[0]*arms for _ in units]
        scores = {z: Fraction() for z in routes}
        maxima = Fraction()
        scale = 10**12
        for c in range(2):
            inter = [[sum((2*i+3*a+c)%6 for i in g) for a in choices] for g in groups]
            union = [[sum(6+(3*i+a+2*c)%4 for i in g) for a in choices] for g in groups]
            highest = sum(map(max, union))
            ratios = {z: Fraction(sum(inter[i][a] for i, a in enumerate(z)),
                                  sum(union[i][a] for i, a in enumerate(z))) for z in routes}
            optimum = max(ratios.values())
            maxima += optimum
            A, B = optimum.as_integer_ratio()
            residuals = [[B*inter[i][a]-A*union[i][a] for a in choices] for i in units]
            assert sum(map(max, residuals)) == 0
            for i in units:
                for a in choices:
                    d = max(residuals[i])-residuals[i][a]
                    penalties[i][a] += scale*d//(B*highest)
            for z in routes:
                scores[z] += 50*ratios[z]
        best = max(scores[(a,)*len(groups)] for a in choices)
        upper = 50*(maxima-Fraction(sum(map(min, penalties)), scale))
        assert best <= max(scores.values()) <= upper <= 50*maxima
        hits = [[sum((a+i)%3 for i in g) for a in choices] for g in groups]
        counts = {z: sum(hits[i][a] for i, a in enumerate(z)) for z in routes}
        assert max(counts.values()) == sum(map(max, hits))
        for floor in range(max(counts.values())+1):
            feasible = max(scores[z] for z in routes if counts[z] >= floor)
            for price in (0, Fraction(scale, 71), 2*scale):
                penalty = price*floor+sum(min(p-h*price for p, h in zip(row, hit, strict=True))
                                          for row, hit in zip(penalties, hits, strict=True))
                assert feasible <= 50*(maxima-penalty/scale)
        return dict(best=best, witness=best, upper=upper), max(scores.values())

    scene, s = check(((0, 1), (2,)))
    image, im = check(ones)
    lo, hi = art._increase(scene, image)
    assert lo <= im-s <= hi
    scene.update(witness=s, upper=s)
    image.update(witness=im, upper=im)
    assert art._increase(scene, image) == (im-s, im-s)
