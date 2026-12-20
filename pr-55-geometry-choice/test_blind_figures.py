"""Fabricated aggregate panels for the location-rule gallery. All rendered bytes stay in memory."""

from copy import deepcopy
import io
from os import environ
import re
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image
import pytest

with TemporaryDirectory() as _cache, patch.dict(environ, MPLCONFIGDIR=_cache):
    import blind_figures as art
    import plates


FILES = ("b01-outcomes", "b02-mix", "b03-allocation", "b04-ties")
ARMS = ("control", "exchange", "replay", "live_exchange", "live_replay")
RULES = ("retain", "medoid", "spread")


def _score(m, h):
    return dict(miou=m, covered=h, crowded=100*h/8489)


def _data():
    result = {}
    for i, seed in enumerate(("42", "43")):
        refs = dict(frozen=_score(40+i, 5230), grid=_score(42+i, 4735), lookwhere=_score(39.8+i, 5371))
        hits = np.array([5099, 4908, 4981, 4732, 4904], dtype=np.int64)+31*i
        for j, k in enumerate(ARMS):
            refs[k] = _score(40+i+.31*j, int(hits[j]))
        rules = {}
        for j, key in enumerate(RULES):
            counts = [[730, 412, 189, 261, 427], [1081, 215, 401, 105, 217],
                      [156, 701, 393, 461, 308]][j]
            if i:
                counts = counts[::-1]
            sign = 1 if (i+j)%2 else -1
            neutral = 40.41+i+j*.12
            r = _score(neutral+sign*(.09+j*.07), (5290, 4855, 5012)[j]-i*115)
            r.update(counts=counts, ties=(215, 948, 0)[j]+i*37, neutral_miou=neutral,
                     neutral_crowded=100*float(np.dot(hits, counts))/(2019*8489))
            for m, band in (("miou", .12), ("crowded", 1.25)):
                d = r["delta_"+m] = r[m]-r["neutral_"+m]
                r["ci_"+m] = [d-band, d+band*.94]
                r["adj_"+m] = [d-1.48*band, d+1.38*band]
                span = (j+1)*band if r["ties"] else 0
                r["range_"+m] = [d-span, d+span*.41]
            rules[key] = r
        result[seed] = dict(refs=refs, rules=rules)
    return dict(study=result)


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
        # Include repeated equal labels, which the generic tick check skips.
        renderer = f.canvas.get_renderer()
        boxes = [(x.get_window_extent(renderer), x.get_text()) for x in f.texts]
        for i, (a, label) in enumerate(boxes):
            for b, other in boxes[i+1:]:
                assert not a.overlaps(b), (label, other)
        texts.append([x.get_text() for x in f.texts])

    with monkeypatch.context() as m:
        m.setattr(plates, "Path", lambda path: path)
        m.setattr(plates, "check", checked)
        art.render(data, folder)
    assert before == plates.plt.get_fignums()
    assert list(folder) == ["choice.pdf", *(name+".png" for name in FILES)]
    files = {name: buf.getvalue() for name, buf in folder.items()}
    assert len(re.findall(rb"/Type /Page\b", files["choice.pdf"])) == len(texts) == 4
    for name in FILES:
        with Image.open(io.BytesIO(files[name+".png"])) as im:
            assert im.size == (round(plates.WIDTH*plates.DPI), round(plates.HEIGHT*plates.DPI))
            im.verify()
    return files, texts


def test_labels_bytes_and_order_are_stable(monkeypatch):
    data = _data()
    original = deepcopy(data)
    files, (scores, mix, shares, ties) = _render(data, monkeypatch)
    assert original == data
    # Only fixed labels and the quantitative fields belong in a public panel.
    data["study"] = dict(reversed(data["study"].items()))
    for d in data["study"].values():
        d["rules"] = dict(reversed(d["rules"].items()))
        d["rules"]["retain"]["comment"] = "DO_NOT_EMIT"
        d["refs"]["grid"]["comment"] = "DO_NOT_EMIT"
    rerun, labels = _render(data, monkeypatch)
    assert labels == [scores, mix, shares, ties] and files == rerun
    assert {"40.320", "+0.320", "−1.680", "5,290", "+0.707", "+6.538"} <= set(scores)
    assert {"−0.090", "+0.090", "[−0.210, +0.023]", "[−0.268, +0.076]", "+3.884"} <= set(mix)
    assert {"36.16%", "10.65%", "215", "0.00%", "730"} <= set(shares)
    assert {"−0.210", "−0.090", "−0.041"} <= set(ties)
    assert "Bonferroni" in " ".join(mix) and "120" in " ".join(ties)
    assert "Δ grid" in scores and "Δ untouched" in scores
    assert "DO_NOT_EMIT" not in repr(labels)


def _edge(kind):
    data = _data()
    for d in data["study"].values():
        if kind == "wide":
            d["refs"] = {k: _score(100, 8489) if k in ("frozen", "control") else _score(0, 0)
                         for k in d["refs"]}
        else:
            d["refs"] = {k: _score(0, 0) if kind == "zero" else _score(50, 4100) for k in d["refs"]}
        for i, r in enumerate(d["rules"].values()):
            if kind == "zero":
                r.update(_score(0, 0), counts=[2019, 0, 0, 0, 0], ties=2019, neutral_miou=0.)
                width = 0.
            elif kind == "narrow":
                r.update(_score(50-4e-8, 4100), neutral_miou=50., ties=1)
                width = 1e-7
            else:
                r.update(_score(100, 8489) if i else _score(0, 0), counts=[1009, 1010, 0, 0, 0],
                         ties=1009, neutral_miou=100*1009/2019)
                width = 100.
            hits = np.array([d["refs"][a]["covered"] for a in ARMS], dtype=np.int64)
            r["neutral_crowded"] = 100*int(hits @ r["counts"])/(8489*2019)
            for m in ("miou", "crowded"):
                r["delta_"+m] = r[m]-r["neutral_"+m]
                for name in ("ci_", "adj_", "range_"):
                    r[name+m] = [-width, width]
    return data


@pytest.mark.parametrize("kind, label", [
    ("zero", "[0, 0]"), ("narrow", "[−1.0e−7, +1.0e−7]"), ("wide", "[−100.000, +100.000]")
])
def test_full_gallery_scale_and_text_extremes(kind, label, monkeypatch):
    _, (outcomes, mix, shares, ties) = _render(_edge(kind), monkeypatch)
    assert label in mix
    if kind == "zero":
        assert shares.count("100.00%") == 12
        assert ties.count("0") == 36
    elif kind == "narrow":
        assert "−4.0e−8" in mix and "−4.0e−8" in ties
    else:
        assert {"−100.000", "+100.000"} <= set(outcomes)


def test_expected_counts_are_not_an_average_of_arm_scores():
    data = _edge("wide")
    row = data["study"]["42"]["rules"]["retain"]
    # Synthetic class with 1/1 and 0/3 in the two active arms.
    w = np.array(row["counts"][:2])
    ratio = float(100*(w @ [1, 0])/(w @ [1, 3]))
    assert ratio != pytest.approx(row["neutral_miou"])
    row.update(neutral_miou=ratio, delta_miou=row["miou"]-ratio)
    # A percentile interval need not enclose its observed point.
    row["ci_miou"] = [-1., 1.]
    out = art._validate(data)["42"]["rules"]["retain"]
    assert out["neutral_miou"] == ratio and out["delta_miou"] == -ratio


@pytest.mark.parametrize("key, value", [
    ("counts", [2019, 0, 0, 0]), ("counts", [2018, 0, 0, 0, 0]),
    ("counts", [2019, -1, 1, 0, 0]), ("ties", 2020), ("ties", True),
    ("ties", 1.0), ("ties", 0), ("covered", 5289), ("miou", float("nan")),
    ("neutral_crowded", float("inf")), ("neutral_miou", 105.),
    ("delta_miou", .09), ("delta_crowded", 0.), ("ci_miou", [1., -1.]),
    ("adj_miou", [-.11, .11]), ("range_miou", [.1, .3]), ("range_crowded", [1.]),
])
def test_inconsistent_inputs_fail_before_creating_output(key, value, monkeypatch):
    data = _data()
    data["study"]["42"]["rules"]["retain"][key] = value
    monkeypatch.setattr(plates, "document", lambda *_: pytest.fail("Output opened before validation"))
    with pytest.raises(ValueError):
        art.render(data, None)


def test_arm_frequencies_anchored_to_hits():
    data = _data()
    r = data["study"]["43"]["rules"]["spread"]
    r["counts"] = r["counts"][::-1]
    with pytest.raises(ValueError, match="frequency-matched"):
        art._validate(data)


def test_shared_report_contract():
    data = dict(**_data(), images=2019, components=8489, scenes=2010, crowded_images=810, budget=72,
                family=12, bootstrap_seed=42, draws=20000, arms=list(ARMS))
    assert art._validate(data) == art._validate(_data())
    for key, value in (("arms", ARMS[::-1]), ("draws", 2000), ("family", 6), ("components", 8488),
                       ("scenes", 2019), ("budget", 64), ("images", 2010)):
        with pytest.raises(ValueError):
            art._validate({**data, key: value})
    del data["study"]["43"]["refs"]["frozen"]
    with pytest.raises(ValueError):
        art._validate(data)
    del data["study"]["43"]
    with pytest.raises(ValueError):
        art._validate(data)
