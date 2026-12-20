"""Synthetic routes and anonymous counts only. Keep all image and PDF output in memory."""

from copy import deepcopy
import io
from itertools import product
import re
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image
import pytest

with TemporaryDirectory() as _cache, patch.dict("os.environ", MPLCONFIGDIR=_cache):
    import joint_plates as art
    import plates


FILES = ("r06-shared", "r07-transfer")


def _enumerate(arms, linked):
    """Exhaust both method pools. Only the first linked pair varies with the assignment."""
    h0 = np.zeros((2019, arms), dtype=np.int64)
    h1 = np.zeros_like(h0)
    h0[0] = [21, 9, 0, 12, 14][:arms]
    h1[1] = [4, 13, 28, 13, 10][:arms]
    for h, base in ((h0, 5082), (h1, 5069)):
        h[2:810] = base//808
        h[2:2+base%808] += 1
    if linked:
        # Combine nine pairs and leave the other images singleton.
        def group(h):
            return np.concatenate((h[:18].reshape(9, 2, arms).sum(1), h[18:]))
        h0, h1 = group(h0), group(h1)
    assert h0.shape == h1.shape == (2010 if linked else 2019, arms)
    assert max(h0.max(), h1.max()) <= 144
    count = 1 if linked else 2
    points = set()
    for route in product(range(arms), repeat=count):
        p = tuple(int(h[:count][range(count), route].sum()+h[count:, 0].sum()) for h in (h0, h1))
        points.add(p)
    return points


def _summary(points):
    x, y = max(points, key=lambda p: (min(p[0]-5094, p[1]-5081), sum(p), p[0]))
    a, b = max(points), max(points, key=lambda p: p[1])
    frontier = [p for p in points if not any(q != p and q[0] >= p[0] and q[1] >= p[1] for q in points)]

    def value(hits, s, t):
        return dict(miou0=s, miou1=t, hits0=hits[0], hits1=hits[1], avg=(s+t)/2)

    return dict(max0=a[0], max1=b[1], maxsum=max(map(sum, points)), floor0=5094, floor1=5081,
                margin=min(x-5094, y-5081), best0=x, best1=y, frontier_size=len(frontier),
                witness=37.125, upper=37.12500001,
                evaluations=dict(first=value(a, 37.45, 36.8), second=value(b, 36.95, 37.17),
                                 joint=value((x, y), 37.20, 37.01)))


def _data():
    return {scale: {pool: _summary(_enumerate(n, scale == "scene"))
                    for pool, n in (("live", 2), ("five", 5))}
            for scale in ("scene", "image")}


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
    assert list(folder) == ["joint.pdf", *(name+".png" for name in FILES)]
    files = {name: buf.getvalue() for name, buf in folder.items()}
    assert len(re.findall(rb"/Type /Page\b", files["joint.pdf"])) == len(texts) == 2
    for name in FILES:
        with Image.open(io.BytesIO(files[name+".png"])) as im:
            assert im.size == (round(plates.WIDTH*plates.DPI), round(plates.HEIGHT*plates.DPI))
            im.verify()
    return files, texts



def test_exact_feasibility_and_objective_ordering():
    data = art._validate(_data())
    for unit, group in data.items():
        for key, summary in group.items():
            possible = _enumerate(2 if key == "live" else 5, unit == "scene")
            assert (summary["margin"] >= 0) == any(x >= 5094 and y >= 5081 for x, y in possible)
            assert (summary["best0"], summary["best1"]) in possible
            assert summary["maxsum"] == max(map(sum, possible))
            for a, b in possible:
                assert min(a-5094, b-5081) <= summary["margin"]
    # Separate feasibility and even a sufficiently high combined count do not suffice.
    pair = data["scene"]["live"]
    assert pair["max0"] >= 5094 and pair["max1"] >= 5081 and pair["maxsum"] > 5094+5081
    assert pair["margin"] == -3 and pair["best0"]+pair["best1"] < pair["maxsum"]
    assert data["scene"]["five"]["margin"] == 0
    assert data["image"]["live"]["margin"] == 1
    # Tied common margins resolve by combined total, then seed 42.
    assert art._objective(5094, 5083) > art._objective(5095, 5081)
    assert art._objective(5096, 5081) > art._objective(5094, 5083)


def test_deterministic_transfer_and_exact_margin_pages(monkeypatch):
    data = _data()
    pristine = deepcopy(data)
    files, (shared, transfer) = _render(data, monkeypatch)
    assert data == pristine
    assert "No shared choice meets both" in shared and "Both floors feasible" in shared
    assert "Common margin   −3 hits" in shared and "Common margin   0 hits" in shared
    assert "10,176" in shared and "10,173" in shared
    assert "Attained mean   37.12500000%" in transfer
    assert "Mean ceiling   37.12500001%" in transfer
    assert transfer.index("37.45000000") < transfer.index("36.80000000")
    assert transfer.index("36.95000000") < transfer.index("37.17000000")
    assert "37.10500000" in transfer
    data["image"]["five"]["best_key"] = "INTERNAL_KEY"
    data["scene"]["live"]["evaluations"]["constant_0"] = {"metadata": "INTERNAL_KEY"}
    assert _render(data, monkeypatch) == (files, [shared, transfer])


@pytest.mark.parametrize("hits,score", [(0, 0), (8489, 100)])
def test_extreme_counts_and_collapsed_mean_bounds(hits, score, monkeypatch):
    c = _summary({(hits, hits)})
    c.update(upper=score, witness=score)
    for r in c["evaluations"].values():
        r.update(miou0=score, miou1=score, avg=score)
    data = {s: {k: c for k in ("live", "five")} for s in ("scene", "image")}
    _, texts = _render(data, monkeypatch)
    assert f"{score}.00000000" in texts[1]
    assert texts[0].count("Both floors feasible") == (2 if hits else 0)


def test_nested_sets_need_not_have_ordered_estimates():
    data = _data()
    a, b = data["scene"]["live"], data["scene"]["five"]
    a.update(witness=37.15, upper=38)
    b.update(witness=37.125, upper=37.9)
    data["image"]["live"].update(upper=38)
    data["image"]["five"].update(upper=38.1)
    assert art._validate(data)["scene"]["five"]["upper"] < 38



@pytest.mark.parametrize("change", [
    lambda c: c.update(max0=-1),
    lambda c: c.update(floor0=5093),
    lambda c: c.update(floor1=5082),
    lambda c: c.update(margin=True),
    lambda c: c.update(margin=np.uint64(2**64-1)),
    lambda c: c.update(margin=1),
    lambda c: c.update(frontier_size=0),
    lambda c: c.update(maxsum=10172),
    lambda c: c.update(maxsum=10186),
    lambda c: c.update(maxsum=10185),
    lambda c: c.update(best0=5104),
    lambda c: c.update(witness=float("nan")),
    lambda c: c.update(upper=float("inf")),
    lambda c: c.update(upper=36),
    lambda c: c.update(witness=35),
    lambda c: c["evaluations"].pop("second"),
    lambda c: c["evaluations"]["first"].update(avg=36.4),
    lambda c: c["evaluations"]["second"].update(hits0=5094, hits1=5081),
    lambda c: c["evaluations"]["joint"].update(hits0=5095, hits1=5082),
    lambda c: c["evaluations"]["first"].update(miou1=-1),
])
def test_malformed_summary_emits_nothing(change):
    data = _data()
    change(data["scene"]["live"])
    out = _Folder()
    with pytest.raises(ValueError):
        art.render(data, out)
    assert not out


def test_reject_lost_opportunities_and_missing_scale():
    d = _data()
    d["image"]["live"], d["scene"]["live"] = d["scene"]["live"], d["image"]["live"]
    with pytest.raises(ValueError, match="exact optimum"):
        art._validate(d)
    with pytest.raises(ValueError, match="Missing"):
        art._validate({"scene": d["scene"]})
