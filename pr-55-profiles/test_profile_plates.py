"""Synthetic timing aggregates. All rendered files remain in memory."""

from copy import deepcopy
import io
import math
import re
from statistics import median
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image
import pytest

with TemporaryDirectory() as _cache, patch.dict("os.environ", MPLCONFIGDIR=_cache):
    import plates
    import profile_plates as art


JOBS = ("smoke", "targets", "control", "exchange", "replay", "live_exchange", "live_replay")
FILES = ("x01-windows", "x02-coverage", "x03-contrast", "x04-gaps", "x05-training", "x06-inventory")


def _step(shared, outside, alone, neither, longest, spans):
    return dict(duration=shared+outside+alone+neither, ops=shared+outside,
                modules_union=shared+alone, ops_in_modules=shared, ops_only=outside,
                modules_no_ops=alone, neither=neither, longest_gap=longest, op_spans=spans)


def _data(case="typical"):
    def block(a, rank, seed, k):
        j = a+rank+seed
        if case == "constant":
            return _step(60., 0., 0., 0., 0., 3)
        if case == "extreme":
            if (rank+k) % 2:
                return _step(0., 0., 8000., 3200., 11200., 0)
            return _step(0., .000001, 0., 0., 0., 1)
        if case == "tiny":
            return _step(.000001, .000002, 0., .000003, .000002, 3)
        increase = (a-3)*5 if k == 4 else 0
        shared = 39.25+rank+j/8+k/4+increase
        alone = 7+rank/3+k/8
        neither = 15+j/2+(k == 4)*(a-2)**2
        longest = neither*(.8-rank/10)
        return _step(shared, 1+rank*.5, alone, neither, longest, 1478+j*10+k)

    def job(a, seed):
        ranks = [dict(steps=[block(a, r, seed, k) for k in range(5)],
                      events=51_000+a*1500+r*170+seed,
                      duty=60.+r, roofline=25.+a, peak=6.+r/8, capacity=16., hbm_bw=32.)
                 for r in range(4)]
        warm = None
        if a >= 2:
            t = 58+a+seed/4
            if case == "constant":
                warm = dict(count=64, regular=60., scheduled=60., delta=0.)
            elif case == "extreme":
                warm = dict(count=64, regular=11_000., scheduled=1000., delta=-10_000.)
            elif case == "tiny":
                warm = dict(count=64, regular=.000003, scheduled=.000004, delta=.000001)
            else:
                # The median paired difference is deliberately distinct from
                # the difference between the two marginal medians.
                warm = dict(count=64, regular=t, scheduled=t+7*(a-3), delta=8*(a-3)-.8)
        return dict(ranks=ranks, unprofiled=warm)

    return {str(42+j): {key: job(a, j) for a, key in enumerate(JOBS)} for j in (0, 1)}


class _Memory(dict):
    def mkdir(self, *, parents, exist_ok):
        assert parents and not exist_ok and not self

    def __truediv__(self, name):
        assert name not in self
        self[name] = io.BytesIO()
        return self[name]


def _render(data, monkeypatch):
    out = _Memory()
    figures, before = [], plates.plt.get_fignums()
    original = plates.check

    def check(f):
        original(f)
        figures.append([text.get_text() for text in f.texts])

    with monkeypatch.context() as m:
        m.setattr(plates, "Path", lambda folder: folder)
        m.setattr(plates, "check", check)
        art.render(data, out)
    assert plates.plt.get_fignums() == before
    assert list(out) == ["profile-timing.pdf", *(name+".png" for name in FILES)]
    files = {name: buf.getvalue() for name, buf in out.items()}
    assert len(re.findall(rb"/Type /Page\b", files["profile-timing.pdf"])) == len(figures) == 6
    for stem in FILES:
        with Image.open(io.BytesIO(files[stem+".png"])) as image:
            assert image.size == (round(plates.WIDTH*plates.DPI), round(plates.HEIGHT*plates.DPI))
            image.verify()
    return files, figures


def test_deterministic_and_private_extras(monkeypatch):
    data = _data()
    data["42"]["targets"]["ranks"][2]["events"] = 1_000_000
    data["43"]["live_exchange"]["ranks"][1]["events"] = 1_000_001
    data["43"]["control"]["ranks"][3]["events"] = 999_999
    tagged = deepcopy(data)
    rank = tagged["43"]["live_exchange"]["ranks"][0]
    rank["unknown"] = "PRIVATE_SENTINEL"
    rank["steps"][0]["unexpected"] = "PRIVATE_SENTINEL"
    tagged["42"]["control"]["unprofiled"]["unused"] = "PRIVATE_SENTINEL"
    before = deepcopy(tagged)
    files, pages = _render(tagged, monkeypatch)
    assert before == tagged
    clean, _ = _render(data, monkeypatch)
    assert files == clean
    assert all(b"PRIVATE_SENTINEL" not in b for b in files.values())
    assert all("PRIVATE_SENTINEL" not in t for page in pages for t in page)
    assert "2 of 56 traces at or above 1,000,000 entries" in pages[5]
    assert "1,000,000" in pages[5] and "999,999" in pages[5]
    for i in range(5):
        assert f"Marker #{3+i}" in pages[0] and f"Input index {4+i}" in pages[0]
    for by_arm in data.values():
        for arm, job in by_arm.items():
            for r in job["ranks"]:
                assert f"{r['events']:,}" in pages[5]
            if arm in ("targets", "smoke"):
                continue
            for k in range(5):
                durations = [r["steps"][k]["duration"] for r in job["ranks"]]
                assert art._fmt(median(durations)) in pages[0]
                assert art._bounds(durations) in pages[0]
            assert art._fmt(job["unprofiled"]["delta"], True) in pages[4]
    assert "Smoke" not in pages[0]+pages[4] and "Targets" not in pages[0]+pages[4]


@pytest.mark.parametrize("case", ("constant", "tiny", "extreme"))
def test_layout_scale_and_boundaries(case, monkeypatch):
    _, pages = _render(_data(case), monkeypatch)
    if case == "constant":
        assert pages[1].count("100.0") == 60
        assert "[0, 0]" in pages[2] and "[0, 0]" in pages[3]
    if case == "tiny":
        assert any("e−" in t for t in pages[0])
    if case == "extreme":
        assert "−10000.0" in pages[4]


def test_clipped_partition_equal_window_weight_and_empty_coverage():
    short = _step(1., 0., 0., 0., 0., 2)
    long = _step(0., 0., 300., 700., 1000., 0)
    overlap = _step(3., 2., 1., 4., 4., 5)
    job = dict(ranks=[dict(steps=[short, long, short, long, overlap]) for _ in range(4)])
    assert art._shares(job, False) == pytest.approx((50., 0., 15., 35.))
    result = art._shares(job, True)
    assert result == pytest.approx((30., 20., 10., 40.))
    assert sum(result) == pytest.approx(100.)
    assert sum(result[:2]) == 50.
    assert result[0]+result[2] == 40.


def test_rank_pairing_precedes_aggregation():
    def slot(t):
        return _step(t/2, t/4, t/8, t/8, t/8, 5)
    job = dict(ranks=[dict(steps=[slot(x) for x in (a, 3*a, 5*a, 7*a, b)])
                      for a, b in ((1, 104), (11, 42), (2, 10), (5, 22))])
    changes = art._deltas(job, "duration")
    assert changes == [100., -2., 2., 2.]
    assert median(changes) == 2.
    assert median(changes) != median([104, 42, 10, 22])-median([4, 44, 8, 20])
    assert art._deltas(job, "outside") == [25., -.5, .5, .5]
    assert art._deltas(job, "ops") == [75., -1.5, 1.5, 1.5]
    assert art._gap_stats(job) == (14/8, 32/8, 10/8, 104/8, 32/4, 5.)
    job["ranks"].reverse()
    assert art._deltas(job, "duration") == changes[::-1]


def test_training_chart_uses_supplied_paired_difference():
    data = _data()
    warm = data["42"]["control"]["unprofiled"]
    warm.update(regular=11., scheduled=12., delta=-4.5)
    f = art._training(data)
    try:
        assert f.axes[1].patches[0].get_width() == -4.5
        assert "−4.50" in [t.get_text() for t in f.texts]
    finally:
        plates.plt.close(f)


@pytest.mark.parametrize("change", [
    lambda c: c.update(duration=0),
    lambda c: c.update(duration=math.inf),
    lambda c: c.update(ops=math.nan),
    lambda c: c.update(ops=c["ops"]+1),
    lambda c: c.update(modules_union=c["modules_union"]+1),
    lambda c: c.update(duration=c["duration"]+c["ops_in_modules"]),
    lambda c: c.update(neither=-1),
    lambda c: c.update(ops_only=True),
    lambda c: c.update(longest_gap=c["duration"]),
    lambda c: c.update(longest_gap=.000001),
    lambda c: c.update(op_spans=0),
    lambda c: c.update(op_spans=1.1),
    lambda c: c.update(op_spans=999999999),
    lambda c: c.pop("modules_no_ops"),
])
def test_bad_step_rejected_even_in_auxiliary_job(change, monkeypatch):
    data = _data()
    change(data["43"]["targets"]["ranks"][3]["steps"][4])
    monkeypatch.setattr(plates, "document", lambda *a: pytest.fail("created output"))
    with pytest.raises(ValueError):
        art.render(data, None)


@pytest.mark.parametrize("change", [
    lambda p: p.pop("42"),
    lambda p: p["43"]["control"]["unprofiled"].update(count=63),
    lambda p: p["43"].pop("smoke"),
    lambda p: p["42"]["replay"]["ranks"].pop(),
    lambda p: p["43"]["live_exchange"]["ranks"][2]["steps"].pop(),
    lambda p: p["43"]["control"]["ranks"][3].update(events=3),
    lambda p: p["42"]["control"]["ranks"][3].update(duty=100.1),
    lambda p: p["42"]["control"]["ranks"][3].update(peak=16.1),
    lambda p: p["42"]["smoke"]["ranks"][0].update(roofline=math.nan),
    lambda p: p["43"]["targets"].update(unprofiled={}),
    lambda p: p["42"]["exchange"].update(unprofiled=None),
    lambda p: p["42"]["live_replay"]["unprofiled"].update(regular=0.),
    lambda p: p["42"]["control"]["unprofiled"].update(count=0),
    lambda p: p["42"]["replay"]["unprofiled"].update(delta=math.inf),
])
def test_incomplete_or_mixed_records(change):
    data = _data()
    change(data)
    with pytest.raises(ValueError):
        art._validate(data)
