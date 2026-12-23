"""Synthetic public training-step aggregates. No model, runtime or study records."""

from fractions import Fraction
import json
import math
import re

import matplotlib as mpl
from PIL import Image
import pytest

from tools import plot_textaware_steps as plots


def _measurement(elapsed, k=0, *, drift=False, tokens=3952):
    return dict(rate=256/elapsed, wait_ms=4+k*18, tail_ms=340+k*60,
                grad=1.47+(.2*k if drift else 0), clip=.999998, delta=.002114,
                rel=2.15e-6*k if drift else 0, exact=not drift, train_sites=k if drift else 0,
                tokens=tokens, greedy=k*2 if drift else 0, elapsed_s=elapsed,
                hbm=[50+2*k+j for j in range(4)], duty=[87.5, 87.1, 83, 80.9],
                tc=[.31, 1.4, 0, 2.1])


def _fixture():
    seeds = {}
    for j, seed in enumerate(("42", "43")):
        screen = {name: _measurement(21+j+.3*i, i, drift=i>5) for i, name in enumerate(plots.NAMES)}
        screen["repeat"]["duty"] = None
        screen["resident"]["wait_ms"] = .00005
        screen["b8"]["hbm"] = None
        pairs = []
        for i, dt in enumerate((19, 19.7, 19.99999999, 20, 20.00000001, 22)):
            t = 3127+151*i
            pairs.append(dict(native=_measurement(21, tokens=t),
                              candidate=_measurement(dt-j, i, drift=i in (1, 3), tokens=t)))
        pairs[-1]["native"]["tc"] = None
        seeds[seed] = dict(screen=screen, pairs=pairs, startup_s=15.2+j, teardown_s=1.2,
                           components=dict(native=[.341, 1.1, 18.7, 26.2],
                                           local=[.39, 1.3, 18.7-j, 15.1+j]))
    return dict(seeds=seeds, candidate="fixed")


def _labels(fig):
    plots._check_labels(fig)
    labels = [t.get_text() for t in fig.axes[0].texts]
    fig.clear()
    return labels


def test_gallery(tmp_path):
    path = tmp_path/"synthetic.json"
    data = _fixture()
    path.write_text(json.dumps(data))
    out = tmp_path/"charts"
    with mpl.rc_context({"font.size": 30, "axes.facecolor": "red", "text.usetex": True}):
        plots.main([str(path), "--output", str(out)])
    assert {p.name for p in out.iterdir()} == {*(name for name, _ in plots.PAGES), "steps.pdf"}
    for name, _ in plots.PAGES:
        with Image.open(out/name) as im:
            assert im.size == (1440, 912)
            assert im.info["Software"] == "TextAware"
            im.verify()
    pdf = (out/"steps.pdf").read_bytes()
    assert pdf.startswith(b"%PDF") and len(re.findall(rb"/Type /Page\b", pdf)) == 7
    assert b"/CreationDate" not in pdf and b"/ModDate" not in pdf and str(tmp_path).encode() not in pdf
    with pytest.raises(FileExistsError):
        plots.render(data, out)


def test_strict_throughput_threshold_and_separate_exactness():
    data = _fixture()
    pairs = data["seeds"]["42"]["pairs"]
    assert [plots._gain(p)[1] for p in pairs] == [True, True, True, False, False, False]
    assert plots._gain(pairs[3])[0] == 5
    labels = _labels(plots._timing(data))
    assert all(x in labels for x in ("3 / 6", "5 / 6", "+5.00", ">5.00", "<5.00", "Missed"))
    assert "Met" not in labels
    assert "Examples per second" in labels and "Median gain" in labels
    assert not any("saved" in t.lower() for t in labels)
    # A timing success must not erase a drift finding in another column.
    for p in pairs:
        p["candidate"].update(elapsed_s=18, rate=256/18)
    assert "Met" in _labels(plots._timing(data))
    labels = _labels(plots._parity(data))
    assert labels.count("4 / 6") == 2 and labels.count("4 / 110,592") == 2
    assert labels.count(f'8 / {sum(p["candidate"]["tokens"] for p in pairs):,}') == 2


def test_sparse_screen_zero_ranges_and_missing_displays():
    data = _fixture()
    data["candidate"] = "resident"
    for seed, r in data["seeds"].items():
        for k in plots.WIDTHS - ({"b2"} if seed=="42" else set()):
            del r["screen"][k]
        r["components"] = dict(native=[0.0]*4, local=[0.0]*4)
        for p in r["pairs"]:
            p["candidate"] = p["native"].copy()
        for m in [*r["screen"].values(), *(m for p in r["pairs"] for m in p.values())]:
            m.update(hbm=None, tc=[0.0]*4, duty=[100]*4, grad=0, clip=0, rel=0, delta=1e-10)
    plots._validate(data)
    for name, draw in plots.PAGES:
        labels = _labels(draw(data))
        if name == "05-paired-chips.png":
            assert labels.count("—") == 24*4
            assert labels.count("100") == 24*4
        if name == "02-screen.png":
            assert "B2" in labels and "B8" not in labels and "—" in labels
        if name == "03-components.png":
            assert any("no_sync" in t for t in labels)


@pytest.mark.parametrize("name", sorted(plots.CANDIDATES))
def test_candidate_titles(name):
    data = _fixture()
    data["candidate"] = name
    plots._validate(data)
    for draw in (plots._timing, plots._parity):
        assert any(plots.NAMES[name] in t for t in _labels(draw(data)))


@pytest.mark.parametrize("key,bad", [
    ("rate", 0), ("rate", 51), ("rate", math.inf), ("elapsed_s", False), ("elapsed_s", 1e100),
    ("wait_ms", -1), ("tail_ms", 1e6), ("grad", float("nan")), ("clip", "1"), ("rel", -.1),
    ("delta", None), ("exact", 1), ("train_sites", 18433), ("tokens", 99999), ("tokens", 2.0),
    ("greedy", 1), ("hbm", [0]*5), ("duty", [0, 0, False, None]), ("tc", [120]*4),
    ("hbm", [float("nan")]*4), ("name", "injected"), ("tc", "unknown"),
])
def test_invalid_measurement(tmp_path, key, bad):
    data = _fixture()
    data["seeds"]["43"]["pairs"][0]["candidate"][key] = bad
    out = tmp_path/"invalid"
    with pytest.raises(ValueError):
        plots.render(data, out)
    assert not out.exists()


@pytest.mark.parametrize("case", ["seed", "count", "width", "extra", "missing", "component", "tokens",
                                  "candidate", "phase", "exposure", "token_overflow", "not_exact"])
def test_invalid_shape(case):
    data = _fixture()
    r = data["seeds"]["42"]
    if case == "seed":
        data["seeds"]["44"] = r
    elif case == "count":
        r["pairs"].pop()
    elif case == "width":
        r["screen"]["b16"] = r["screen"]["b2"]
    elif case == "extra":
        r["pairs"][1]["path"] = "injected"
    elif case == "missing":
        del r["screen"]["host"]
    elif case == "component":
        r["components"]["local"] = [0]*5
    elif case == "tokens":
        r["pairs"][3]["candidate"]["tokens"] += 1
    elif case == "candidate":
        data["candidate"] = "unsafe"
    elif case == "phase":
        r["teardown_s"] = math.nan
    elif case == "exposure":
        r["screen"]["ray"]["tokens"] += 1
    elif case == "token_overflow":
        r["screen"]["b8"]["greedy"] = 5000
    else:
        r["screen"]["b8"]["exact"] = True
    with pytest.raises(ValueError):
        plots._validate(data)


def test_duplicate_keys_and_missing_paths(tmp_path):
    src = tmp_path/"test.json"
    src.write_text('{"candidate":"fixed","candidate":"ray"}')
    with pytest.raises(ValueError):
        plots.main([str(src), "--output", str(tmp_path/"new")])
    with pytest.raises(SystemExit):
        plots.main([str(src), "--output", ""])
    with pytest.raises(ValueError):
        plots.render(_fixture(), "")


def test_extreme_counts_and_small_displacements():
    data = _fixture()
    for r in data["seeds"].values():
        m = r["screen"]["fixed"]
        m.update(grad=.00001267, clip=.00001265, rel=2.157e-12, delta=1.199e-10,
                 train_sites=18432, exact=False, greedy=m["tokens"])
        for p in r["pairs"]:
            p["candidate"].update(m, tokens=32768, greedy=32768)
            p["native"].update(tokens=32768, grad=.00001269, clip=.00001269, delta=1.199e-10)
    plots._validate(data)
    labels = _labels(plots._parity(data))
    assert labels.count("110,592 / 110,592") == 2 and labels.count("196,608 / 196,608") == 2
    _labels(plots._gradients(data))


@pytest.mark.parametrize("native,trial,expected,passes", [
    (21, 20, Fraction(5), False),
    (20, 19, Fraction(100, 19), True),
    (2.1, 2, Fraction(5), False),
    (19, 20, Fraction(-5), False),
])
def test_exact_throughput_rule(native, trial, expected, passes):
    pair = dict(native=_measurement(native), candidate=_measurement(trial))
    # Display precision cannot change the result.
    for m in pair.values():
        m["rate"] = round(m["rate"], 4)
    assert plots._gain(pair) == (expected, passes)
    a, b = plots._pair_rates(pair)
    assert b - a == Fraction(256, trial) - Fraction(256) / Fraction(str(native))


def test_compact_rates(tmp_path):
    data = _fixture()
    data["candidate"] = "resident"
    for seed in data["seeds"].values():
        for k, m in enumerate([*seed["screen"].values(), *(v for p in seed["pairs"] for v in p.values())]):
            rate = 123.45 if k % 2 == 0 else 987.65
            m.update(hbm=None, duty=None, tc=None, rate=rate, elapsed_s=256/rate, wait_ms=2., tail_ms=100.)
            if not m["exact"]:
                m.update(rel=1.234e6, delta=2608.68)
    plots.render(data, tmp_path/"compact")
    labels = _labels(plots._timing(data))
    assert labels.count("123.45") == labels.count("987.65") == 12
    assert "+864.2" in labels and labels.count("Met") == 2
    assert "1.23e+08" in _labels(plots._gradients(data))
    assert "1.23e+08" in _labels(plots._parity(data))
    for paired, n in ((True, 24), (False, 20)):
        assert _labels(plots._sensors(data, paired)).count("—") == n*4*3
