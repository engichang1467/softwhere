"""Fabricated integer choice counts only. All gallery output stays in memory."""

from copy import deepcopy
import io
import re
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image
import pytest

with TemporaryDirectory() as _cache, patch.dict("os.environ", MPLCONFIGDIR=_cache):
    import choice_plates as art
    import plates


FILES = ("q01-direction", "q02-ranks", "q03-choice", "q04-effect", "q05-turnover", "q06-crowd")
ARMS = ("control", "exchange", "replay", "live_exchange", "live_replay")


def _hist(n, first, blocked):
    rest = n-first-blocked
    return [first, rest//10, rest//5, rest//4, rest-rest//10-rest//5-rest//4, blocked]


def _cohort(n, j, case):
    x = n*3//5
    y = n-x
    sx, sy = x*(5+j)//10, y*(5-j)//10
    tx, ty = int(x > 0 and j == 1), int(y > 0 and j in (2, 4))
    both = n*(45+j*8)//100
    blocked = (n-both)//2
    win, rival = both//7, both//9
    old_first = n//6
    original = j-2
    g, loss = both//4+j, both//3
    changed = (g+loss)//2
    natural = 4-j*2
    if case == "empty":
        x, y, sx, sy, tx, ty = n, 0, n, 0, 0, 0
        both, blocked, old_first, win, rival = 0, n, n, 0, 0
        g = loss = original = natural = changed = 0
    if case == "ties":
        sx, sy, tx, ty = 0, 0, x, y
        g = loss = both//3
        changed = original = natural = 0
    if case == "wide":
        g, loss, original = 72*both, 0, -72*both
        changed, natural = both, 72*(both-win)
    first = win+(n-blocked-both)//2
    return dict(n=n, x=x, y=y, strict_x=sx, strict_y=sy, ties_x=tx, ties_y=ty,
                both=both, old_rank=_hist(n, old_first, 0), rank=_hist(n, first, blocked),
                winner=win, rival=rival, third=both-win-rival,
                preferred_any=n if case == "empty" else first+(n-rival-first)//3,
                original_effect=original, forced_effect=g-loss, vs_natural=natural,
                forced_gain=g, forced_loss=loss, change_count=changed)


def _data(case="mixed"):
    data = {}
    for seed, n, crowd in (("42", 147, 66), ("43", 157, 56)):
        if case == "empty":
            crowd = 0
        data[seed] = {}
        for j, name in enumerate(ARMS):
            inner = _cohort(crowd, j, case)
            other = _cohort(n-crowd, j, case)
            full = {k: [a+b for a, b in zip(v, other[k])] if isinstance(v, list) else v+other[k]
                    for k, v in inner.items()}
            data[seed][name] = dict(all=full, crowd=inner)
    return data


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
    assert list(folder) == ["choice.pdf", *(name+".png" for name in FILES)]
    files = {name: buf.getvalue() for name, buf in folder.items()}
    assert len(re.findall(rb"/Type /Page\b", files["choice.pdf"])) == len(texts) == 6
    for name in FILES:
        with Image.open(io.BytesIO(files[name+".png"])) as im:
            assert im.size == (round(plates.WIDTH*plates.DPI), round(plates.HEIGHT*plates.DPI))
            im.verify()
    return files, texts


def test_render_repeatability_labels_and_privacy(monkeypatch):
    data = _data()
    tagged = deepcopy(data)
    tagged["42"]["live_replay"]["crowd"]["ignored"] = "PRIVATE_SENTINEL"
    tagged["43"]["exchange"]["all"]["unexpected"] = ["PRIVATE_SENTINEL"]
    before = deepcopy(tagged)
    first, pages = _render(tagged, monkeypatch)
    assert tagged == before
    second, _ = _render(data, monkeypatch)
    assert first == second
    assert all(b"PRIVATE_SENTINEL" not in buf for buf in first.values())
    assert all("PRIVATE_SENTINEL" not in t for page in pages for t in page)
    for name in ("Task only", "Frozen exchange", "Frozen replay", "Live exchange", "Live replay"):
        assert all(name in page for page in pages)
    for arms in data.values():
        for both_scopes in arms.values():
            c, d = both_scopes["all"], both_scopes["crowd"]
            for k in ("x", "y"):
                assert f"{c['strict_'+k]} / {c[k]}" in pages[0]
            for field in ("rank", "old_rank"):
                for num in c[field]:
                    assert str(num) in pages[1]
            assert str(c["preferred_any"]) in pages[2]
            assert f"{c['both']} / {c['n']}" in pages[3]
            for field in ("forced_effect", "original_effect", "vs_natural"):
                assert art._signed(c[field]) in pages[3]
                assert art._signed(d[field]) in pages[5]
            assert f"{c['change_count']} / {c['both']}" in pages[4]
            assert f"{d['x']}/{d['y']}" in pages[5]


@pytest.mark.parametrize("case", ("empty", "ties", "wide"))
def test_edge_cases(case, monkeypatch):
    _, pages = _render(_data(case), monkeypatch)
    if case == "empty":
        assert pages[0].count("—") == 10
        assert pages[3].count("—") == 30
        assert pages[4].count("—") == 40
        assert pages[5].count("—") == 40
    if case == "ties":
        assert pages[0].count("50.0%") == 10
        assert pages[4].count("0.0%") == 10
    if case == "wide":
        assert pages[4].count("100.0%") == 10


def test_unequal_direction_sizes_and_exact_ties():
    # X leads on 6 cases favoring X and 1 favoring Y. Pooled strict
    # agreement is 6/11, a different quantity from the balanced score.
    c = dict(x=9, y=2, strict_x=6, strict_y=0, ties_x=2, ties_y=1)
    x, y, bal, lead = art._directions(c)
    assert lead == 7 and x == pytest.approx(6/9) and y == 0.
    assert bal == pytest.approx((7/9+.5/2)/2)
    assert bal != pytest.approx(6/11)
    swap = {k[:-1]+("y" if k[-1] == "x" else "x"): v for k, v in c.items()}
    rx, ry, reverse, other = art._directions(swap)
    assert (rx, ry, reverse, other) == (y, x, bal, 1)


def test_always_original_reference_and_missing_strata():
    row = dict(x=98, y=2, strict_x=98, strict_y=0, ties_x=0, ties_y=0)
    assert art._directions(row) == (1., 0., .5, 100)
    row.update(y=0)
    assert art._directions(row) == (1., None, None, 98)
    row.update(x=0, strict_x=0)
    assert art._directions(row) == (None, None, None, 0)


def test_preferred_wins_with_rival_blocked_and_earlier_membership():
    c = _cohort(20, 0, "mixed")
    c.update(both=10, winner=3, rival=2, third=5, preferred_any=11, rank=[6, 2, 1, 3, 4, 4])
    art._check(c)
    assert art._partition(c) == (4, 6, 5, 2, 3)
    assert c["rank"][0] > c["winner"]
    earlier = _cohort(20, 0, "empty")
    art._check(earlier)
    assert earlier["rank"][-1] == earlier["preferred_any"] == 20
    assert earlier["both"] == earlier["winner"] == 0


def test_negative_signed_subset_need_not_be_smaller_than_full():
    data = _data()
    c = data["42"]["control"]
    c["all"]["original_effect"] = -2
    c["crowd"]["original_effect"] = 4
    art._validated(data)


def test_preserving_rank_sum_does_not_imply_valid_nested_cohort():
    data = _data()
    c = data["43"]["control"]
    old = c["crowd"]["old_rank"]
    old[1] += old[4]
    old[4] = 0
    assert old[1] > c["all"]["old_rank"][1]
    art._check(c["crowd"])
    with pytest.raises(ValueError, match="histogram"):
        art._validated(data)


def _move_direction(c):
    c.update(x=c["x"]-1, y=c["y"]+1)


def _blocked_before_training(c):
    c["old_rank"][-1] += 1
    c["old_rank"][4] -= 1


def _hide_invalid_rank(c):
    c["rank"][4] += c["rank"][0]
    c["rank"][0] = 0


@pytest.mark.parametrize("mutate", [
    _move_direction,
    _blocked_before_training,
    _hide_invalid_rank,
    lambda c: c.update(ties_y=99),
    lambda c: c.update(strict_y=-1),
    lambda c: c.update(x=False),
    lambda c: c.update(strict_x=.9),
    lambda c: c["rank"].reverse(),
    lambda c: c["old_rank"].pop(),
    lambda c: c["rank"].append(0),
    lambda c: c["rank"].__setitem__(3, 0),
    lambda c: c.update(both=c["both"]+1),
    lambda c: c.update(rival=0),
    lambda c: c.update(third=-1),
    lambda c: c.update(preferred_any=0),
    lambda c: c.update(preferred_any=c["n"]),
    lambda c: c.update(forced_effect=-c["forced_effect"]),
    lambda c: c.update(change_count=0),
    lambda c: c.update(change_count=c["both"]+1),
    lambda c: c.update(original_effect=72*c["both"]+1),
    lambda c: c.update(vs_natural=72*(c["both"]-c["winner"])+1),
    lambda c: c.pop("forced_gain"),
])
def test_invalid_aggregates_fail_before_output(monkeypatch, mutate):
    data = _data()
    mutate(data["42"]["control"]["all"])
    monkeypatch.setattr(plates, "document", lambda *a: pytest.fail("premature output"))
    with pytest.raises(ValueError):
        art.render(data, None)


@pytest.mark.parametrize("mutate", [
    lambda d: d.pop("42"),
    lambda d: d["43"].pop("live_exchange"),
    lambda d: d["42"]["replay"].pop("crowd"),
    lambda d: d.update({"42": d["43"]}),
])
def test_missing_or_swapped_support(mutate):
    data = _data()
    mutate(data)
    with pytest.raises(ValueError):
        art._validated(data)
