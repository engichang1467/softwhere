"""Public synthetic tests. No benchmark records or accelerator are needed."""

import itertools
import math

import numpy as np
import pytest
from scipy.stats import binom

from textaware.refcoco_menu import valid_sites
from tools import grounding_source_screen as g
from tools import paired_calibration as c


def counts(keys):
    return np.bincount(np.array(keys, dtype=int) + 4, minlength=9).tolist()


def oracle(ticks):
    return sum(math.prod(32 + b * x for x in ticks) for b in (1, 2, 4, 7)) > 80 * 32 ** len(ticks)


@pytest.mark.parametrize("n", [1600, 5391, 24000])
def test_terminal_bets(n):
    raw = [[v] * n for v in (4, -4, 0)] + [[4, -4] * (n // 2) + [0] * (n % 2)]
    result = c.decisions(np.array([counts(x) for x in raw]), n)
    assert result["bet"].tolist() == [not (x[0] != 4 or len(set(x)) > 1) for x in raw]
    assert result["bet"].tolist() == [c.exact_bet(counts(x)) for x in raw]


def test_threshold_and_negative_reversal(monkeypatch):
    choices = [[4] * 6 + [0] * 2, [4] * 7 + [0], [4] * 7 + [-4]]
    exact = [oracle(x) for x in choices]
    assert exact == [False, True, False]
    monkeypatch.setattr(c, "logsumexp", lambda x, axis: np.full(len(x), math.log(80.0)))
    assert c.decisions(np.array([counts(x) for x in choices]), 8)["bet"].tolist() == exact


def test_enumerate_skew_null():
    # P(+1/4)=4 P(-1), hence the mean is zero.
    probability = 0.0
    for k in itertools.product((1, 0, -4), repeat=7):
        p = math.prod({1: 0.4, 0: 0.5, -4: 0.1}[v] for v in k)
        assert c.exact_bet(counts(k)) == oracle(k)
        if oracle(k):
            probability += p
    assert probability <= 0.05
    assert c.exact_bet(counts([4] * 7 + [0] * 43))


@pytest.mark.parametrize("bad", [[0] * 9, [True] + [0] * 8, [0.5] * 9, [1] * 8, [-1] + [2] * 8])
def test_invalid_histograms(bad):
    with pytest.raises(ValueError):
        c.exact_bet(bad)


@pytest.mark.parametrize("fam", c.FAMILIES)
@pytest.mark.parametrize("rho", c.REGIMES)
def test_moments(fam, rho):
    for d in (-0.5, 0, 1, 4):
        for a in (True, False):
            p = c.block_pmf(fam, rho, a, d)
            assert p.sum() == pytest.approx(1)
            assert p @ (c.POINTS * 25) == pytest.approx(d)
            assert p @ (c.POINTS * 25 - d) ** 2 == pytest.approx(
                24**2 * (1 + rho) / 2 if a else 400.0
            )


@pytest.mark.parametrize("mode", c.COUPLINGS)
def test_dependence(mode):
    law = c.block_pmf("compact", 0.0, False, 0)
    h = c.sample(np.random.default_rng(77), 80, np.tile(law, (4, 1)), mode, 4096)
    assert all((x.sum(axis=1) == 80).all() for x in h)
    sums = np.array([x @ c.POINTS for x in h])
    cov = np.corrcoef(sums)
    assert cov[0, 2] == pytest.approx(
        {"independent": 0.0, "half_shared": 0.5, "shared": 1.0, "reversed": -1.0}[mode], abs=0.055
    )
    assert cov[0, 1] == pytest.approx(
        {"independent": 0.0, "half_shared": 0.5, "shared": 1.0, "reversed": 1.0}[mode], abs=0.055
    )


def test_grid_and_null_counts():
    rows = c.design()
    assert len(rows) == len(set(rows)) == 838
    by_seed = [x for x in rows if x[0] == 42]
    assert len(by_seed) == 730
    assert sum(min(x[-1]) <= 0 for x in by_seed) == 634
    assert sum(d <= 0 for x in by_seed for d in x[-1]) == 1272
    assert sum(x[0] == 43 for x in rows) == 108
    assert all(0 not in x[-1] for x in rows if x[0] == 43)
    with pytest.raises(ValueError):
        c.summarize([])


@pytest.mark.parametrize("k", [0, 68, 1000, 17900, 20000])
def test_exact_limits(k):
    alpha = 0.05 / 1906
    low, high = c.interval(k, alpha)
    if k:
        assert binom.sf(k - 1, 20000, low) == pytest.approx(alpha)
    else:
        assert low == 0.0
    if k < 20000:
        assert binom.cdf(k, 20000, high) == pytest.approx(alpha)
    else:
        assert high == 1.0


def test_small_tie_control():
    h = np.zeros((8, 9), dtype=int)
    h[:, 4] = 10
    assert all(not x.any() for x in c.decisions(h, 10).values())
    with pytest.raises(ValueError):
        c.decisions(h, 11)
    with pytest.raises(ValueError):
        c.decisions(h.astype(float), 10)


def test_boxes():
    assert g.voc((1, 1, 10, 10)) == (0, 0, 10, 10)
    assert g.voc((1, 1, 1, 1)) == (0, 0, 1, 1)
    assert g.valid(g.voc((8, 4, 10, 9)), 10, 9)
    assert not g.valid(g.xywh(4, 5, 7, 4), 10, 10)
    rng = np.random.default_rng(42)
    for _ in range(50):
        boxes = [g.xywh(*map(int, b)) for b in rng.integers(1, 50, (4, 4))]
        assert g.disjoint_pair(boxes) == any(
            a[2] <= b[0] or a[3] <= b[1] for a, b in itertools.permutations(boxes, 2)
        )


def test_alias_and_ambiguity():
    boxes = {"a": [(0, 0, 4, 4)], "b": [(4, 1, 6, 5)]}
    labels = [("a", "the man"), ("b", "the dog")]

    def check(b=boxes, l=labels, skip=()):
        return g.screen((10, 10), b, l, set(skip))

    assert check() == (True, True)
    assert check(skip=["a"]) == (True, False)
    assert check({**boxes, "alias": boxes["a"]}, skip=["alias"]) == (True, False)
    assert check(l=labels + [("c", " THE   MAN ")]) == (True, False)
    assert check({**boxes, "b": boxes["b"] * 2}) == (True, False)


def test_release_projection():
    # The excluded payload is intentionally not valid JSON.
    unread = b'{"regions":[BAD],"id":17}'
    allowed = b'{"regions":[{"image_id":1}],"id":1}'
    assert list(g.region_projection(b"[" + unread + b"," + allowed + b"]", {"1"})) == [
        ("1", [{"image_id": 1}])
    ]
    with pytest.raises(ValueError):
        list(g.region_projection(b"[" + allowed + b"," + allowed + b"]", {"1"}))
    with pytest.raises(ValueError):
        list(g.region_projection(b"[" + allowed + b"]extra", {"1"}))


def test_screen_fails_on_incomplete_metadata():
    train = {str(i): {"width": 10, "height": 9} for i in range(6)}
    meta = {
        i: dict(d, flickr_id=x, coco_id=9 if i == "0" else None)
        for (i, d), x in zip(train.items(), (1, 2, 2, None, 4, 5), strict=True)
    }
    reason, active = g.usable_identity(train, meta, {"4"})
    assert set(active) == {"5"} and reason["repeated_identity"] == 2
    assert reason["missing_identity"] == reason["flickr_overlap"] == reason["coco_link"] == 1
    with pytest.raises(ValueError):
        g.usable_identity(train, {}, set())


@pytest.mark.parametrize("size", [(300, 400), (16, 11), (537, 840), (640, 480), (31, 31)])
def test_match_support(size):
    f = g.Frame(*size)
    assert g.support(f.layout) == len(valid_sites(f))


def test_fractional_order_and_odd_tail():
    d = g.totals({}, [g.Photo(str(i), 300, 400) for i in range(9)])
    assert d["geometry_blocks"] == 4 and d["odd_photos"] == 1
    assert d["after_menu_blocks"] == 0 and d["accredited"] == 0


def test_tamper_and_split_leak(tmp_path):
    with pytest.raises(ValueError):
        g.check_files(tmp_path)
    for name in ("train", "test", "val"):
        (tmp_path / (name + ".txt")).write_text("1")
    with pytest.raises(ValueError):
        g.split_ids(tmp_path)


def test_balanced_scan_quoted_braces_and_keys():
    raw = b'[{"regions":[{"phrase":"test }{ [ ] \\"id\\"","image_id":4}],"id":4}]'
    assert len(list(g.region_projection(raw, {"4"}))) == 1
    assert list(g.region_projection(raw, set())) == []
    with pytest.raises(ValueError):
        list(g.parent_spans(b"[{"))


def test_flickr_rejects_changed_caption_or_filename():
    xml = b"<annotation><filename>98.jpg</filename><size><width>8</width><height>8</height></size></annotation>"
    with pytest.raises(ValueError, match="identity"):
        g.entity_record(xml, "", "97")
    with pytest.raises(ValueError, match="phrase"):
        g.entity_record(xml, "[/EN#1/other dog]", "98")


def test_enforce_null_and_conjunction_binding():
    n = 1600
    r = c.run_cell((2, (42, n, "ties", 1.0, "shared", (0, 0, 0, 0))))
    assert all(not any(x) for x in r["approvals"].values())
    for bad in ([0, 0, 0, 0, 1], [c.DRAWS] * 4 + [0]):
        stub = []
        for i, (seed, n, f, rho, mode, truth) in enumerate(c.design()):
            a = dict.fromkeys(("bet", "normal", "hoeffding"), [0] * 5)
            stub.append(
                {
                    "index": i,
                    "seed": seed,
                    "blocks": n,
                    "family": f,
                    "rho": rho,
                    "coupling": mode,
                    "delta_pp": truth,
                    "approvals": a,
                }
            )
        stub[0]["approvals"]["bet"] = bad
        with pytest.raises(ValueError, match="conjunction"):
            c.summarize(stub)
