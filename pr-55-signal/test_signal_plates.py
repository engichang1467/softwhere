"""Synthetic aggregate fixtures for the saved-probe gallery. All graphics stay in RAM."""

from copy import deepcopy
import io
import math
import re
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image
import pytest

with TemporaryDirectory() as _cache, patch.dict("os.environ", MPLCONFIGDIR=_cache):
    import plates
    import signal_plates as gallery


FILES = ("s01-support", "s02-geometry", "s03-agreement",
         "s04-proposals", "s05-contrasts", "s06-expression")
ARMS = ("control", "exchange", "replay", "live_exchange", "live_replay")


def _cohort(patterns, case):
    # Each synthetic bin gives multiplicity, (added, lost) for E and R,
    # then CE preference signs. Same-direction hit changes are nested here.
    geometry = {k: dict(n=0, added=0, lost=0, different=0, positive=0, negative=0, newsites=0)
                for k in ("E", "R", "cascade")}
    votes = {k: dict(aligned=0, opposed=0, flat=0, ties=0) for k in ("EE", "RR", "ER")}
    count = {a+b: 0 for a in "ERAB" for b in "ER"}
    for w, (ea, el), (ra, rl), es, rs in patterns:
        ca = max(0, ra-ea) + max(0, el-rl)
        cl = max(0, ea-ra) + max(0, rl-el)
        for name, a, b in (("E", ea, el), ("R", ra, rl), ("cascade", ca, cl)):
            g = geometry[name]
            g["n"] += w
            g["added"] += w*a
            g["lost"] += w*b
            g["positive"] += w*(a > b)
            g["negative"] += w*(b > a)
            g["different"] += w*(a+b > 0)
            g["newsites"] += w*(name != "cascade" or es != rs or ca+cl > 0)
        for code in count:
            delta = ea-el if code[1] == "E" else ra-rl
            sign = {"E": es, "R": rs, "A": 1, "B": delta}[code[0]]
            if code in votes:
                category = ("flat" if delta == 0 else "ties" if sign == 0 else
                            "aligned" if delta*sign > 0 else "opposed")
                votes[code][category] += w
            if sign > 0:
                count[code] += w*delta
    count.update(switchE=count["RE"]-count["EE"], switchR=count["RR"]-count["ER"],
                 joint=count["RR"]-count["EE"], room=count["BR"]-count["RR"])

    def estimate(k, n):
        x = 100*n/8489
        lower = 0. if k in ("BR", "BE", "room") else -100.
        if case == "wide":
            return dict(net=n, estimate=x, low=lower, high=100.)
        spread = {"empty": 0., "tiny": .000043, "mixed": .482}[case]
        return dict(net=n, estimate=x, low=max(lower, x-spread), high=x+spread*.9)

    return dict(geometry=geometry, agreement=votes, effects={k: estimate(k, n) for k, n in count.items()})


def _arms(n, j):
    def one(i):
        both = n*(i+3)//8
        pick = both*2//3
        match = pick*(i+1)//6
        return dict(n=n, preferred=n*(i+1)//6, ties=n//16, available=both,
                    chosen=pick, match=match, any_preferred=match+(n-pick)//4,
                    any_other=pick-match+(n-pick)//3)
    return {arm: one((i+j) % 5) for i, arm in enumerate(ARMS)}


def _cell(case, j):
    confirmed = [(13+j, (0, 1), (2, 1), -1, 1), (8, (1, 0), (1, 2), 1, -1),
                 (2, (1, 1), (1, 1), 1, -1), (7, (1, 0), (3, 0), -1, 1)]
    rest = [(10, (1, 0), (1, 0), 0, 0), (5, (0, 1), (0, 3), 1, 1),
            (18, (1, 1), (1, 1), 0, 0), (23, (0, 0), (0, 0), -1, -1),
            (3, (1, 0), (0, 2), -1, -1)]
    extra = 67+j
    if case == "empty":
        confirmed, rest, extra = [], [], 0
    elif case == "tiny":
        confirmed = [(1, (0, 0), (0, 0), 1, -1)]
        rest = [(1, (1, 0), (1, 0), 0, 0)]
    elif case == "wide":
        confirmed = [(810, (0, 1), (9, 0), -1, 1)]
        rest, extra = [], 1209
    n, m = sum(t[0] for t in confirmed), sum(t[0] for t in confirmed+rest)
    support = dict(total=2019, crowded=810, components=8489, eligible=m+extra, robust=n+extra,
                   eligible_crowded=m, robust_crowded=n)
    tiny = _arms(n, j)
    more = _arms(extra, j)
    all_arms = {a: {k: tiny[a][k]+more[a][k] for k in tiny[a]} for a in ARMS}
    return dict(support=support, ok=_cohort(confirmed+rest, case), robust=_cohort(confirmed, case),
                actions=dict(all=all_arms, crowded=tiny))


def _data(case="mixed"):
    return {"42": _cell(case, 0), "43": _cell(case, 1)}


class _MemoryFolder(dict):
    def mkdir(self, parents, exist_ok):
        assert parents and not exist_ok and not self

    def __truediv__(self, key):
        assert key not in self
        self[key] = io.BytesIO()
        return self[key]


def _render(data, monkeypatch):
    folder = _MemoryFolder()
    texts, check = [], plates.check
    previous = set(plates.plt.get_fignums())

    def checked(f):
        check(f)
        texts.append([t.get_text() for t in f.texts])

    with monkeypatch.context() as m:
        m.setattr(plates, "Path", lambda out: out)
        m.setattr(plates, "check", checked)
        gallery.render(data, folder)
    assert previous == set(plates.plt.get_fignums())
    assert list(folder) == ["credit-signal.pdf", *(name+".png" for name in FILES)]
    files = {name: stream.getvalue() for name, stream in folder.items()}
    assert len(re.findall(rb"/Type /Page\b", files["credit-signal.pdf"])) == len(texts) == 6
    for name in FILES:
        with Image.open(io.BytesIO(files[name+".png"])) as im:
            assert im.size == (round(plates.DPI*plates.WIDTH), round(plates.DPI*plates.HEIGHT))
            im.verify()
    return files, texts


def test_render_deterministic_private_fields_and_content(monkeypatch):
    original = _data()
    tagged = deepcopy(original)
    tagged["42"]["support"]["unrecognized"] = "SENSITIVE_SENTINEL"
    tagged["43"]["robust"]["effects"]["room"]["ignored"] = "SENSITIVE_SENTINEL"
    tagged["42"]["actions"]["all"]["control"]["ignored"] = "SENSITIVE_SENTINEL"
    before = deepcopy(tagged)
    files, pages = _render(tagged, monkeypatch)
    assert tagged == before
    plain, _ = _render(original, monkeypatch)
    assert files == plain
    assert all("SENSITIVE_SENTINEL" not in text for page in pages for text in page)
    assert all(b"SENSITIVE_SENTINEL" not in b for b in files.values())
    for title in ("Task only", "Frozen E", "Frozen R", "Live E", "Live R"):
        assert pages[5].count(title) == 4
    for seed, cell in original.items():
        assert "Seed "+seed in pages[0]
        for group in ("ok", "robust"):
            scope = cell[group]
            for code, effect in scope["effects"].items():
                page = pages[3] if len(code) == 2 else pages[4]
                assert gallery._bounds(effect) in page
                if len(code) == 2:
                    assert code in page and gallery._pp(effect["net"], 0) in page
                else:
                    suffix = gallery._pp(effect["estimate"])+" pp"
                    prefix = gallery._pp(effect["net"], 0)+" hit"
                    assert any(v.startswith(prefix) and v.endswith(suffix) for v in page)
            for agreement in scope["agreement"].values():
                den = agreement["aligned"] + agreement["opposed"]
                assert f"{100*agreement['aligned']/den:.1f}%" in pages[2]
            for row in scope["geometry"].values():
                assert gallery._pp(row["added"]-row["lost"], 0) in pages[1]
        for cohort in cell["actions"].values():
            assert f"Seed {seed}    /    n = {cohort['control']['n']:,}" in pages[5]


@pytest.mark.parametrize("case", ["empty", "tiny", "wide"])
def test_checked_extents_flat_tie_and_sparse_support(monkeypatch, case):
    _, pages = _render(_data(case), monkeypatch)
    if case == "wide":
        assert "[−100.000, +100.000]" in pages[3]
        assert "Seed 42    /    n = 2,019" in pages[5]
    else:
        assert pages[2].count("—") == 12
        if case == "tiny":
            assert any("e−" in text for text in pages[3])
        else:
            assert pages[5].count("Seed 43    /    n = 0") == 2


def _reverse(rec):
    n = -rec["net"]
    rec.update(net=n, estimate=100*n/8489)


@pytest.mark.parametrize("alter", [
    lambda c: c["support"].update(total=2020),
    lambda c: c["support"].update(components=810),
    lambda c: c["support"].update(eligible_crowded=1200),
    lambda c: c["support"].update(robust_crowded=-1),
    lambda c: c["support"].update(eligible=False),
    lambda c: c["ok"]["geometry"]["cascade"].update(lost=120),
    lambda c: c["ok"]["geometry"]["E"].update(newsites=0),
    lambda c: c["robust"]["geometry"]["R"].update(n=0),
    lambda c: c["robust"]["geometry"]["cascade"].update(newsites=29),
    lambda c: c["robust"]["agreement"]["ER"].update(aligned=1, opposed=27),
    lambda c: c["actions"]["all"]["replay"].update(preferred=0, ties=0),
    lambda c: c["robust"]["agreement"]["EE"].update(ties=1),
    lambda c: c["ok"]["agreement"]["ER"].update(flat=0),
    lambda c: c["ok"]["effects"]["EE"].update(net=0),
    lambda c: c["ok"]["effects"]["AE"].update(high=math.nan),
    lambda c: c["robust"]["effects"]["EE"].update(low=42., high=-42.),
    lambda c: c["robust"]["effects"]["RR"].update(estimate=1e-8),
    lambda c: c["ok"]["effects"]["BR"].update(net=0, estimate=0.0),
    lambda c: c["ok"]["effects"].pop("AR"),
    lambda c: c["actions"]["crowded"].pop("exchange"),
    lambda c: c["actions"]["crowded"]["replay"].update(available=0),
    lambda c: c["actions"]["all"]["live_exchange"].update(chosen=0),
    lambda c: c["actions"]["all"]["control"].update(preferred=97, ties=1),
    lambda c: c["actions"]["all"]["live_replay"].update(any_preferred=0),
    lambda c: c["actions"]["all"]["control"].update(any_other=97),
    lambda c: c["actions"]["crowded"]["live_exchange"].update(n=0),
    lambda c: c["actions"]["all"]["replay"].update(ties=0),
])
def test_refuse_bad_aggregates_before_document_open(alter, monkeypatch):
    data = _data()
    alter(data["42"])
    monkeypatch.setattr(plates, "document", lambda *a: pytest.fail("premature output"))
    with pytest.raises(ValueError):
        gallery.render(data, None)


@pytest.mark.parametrize("name", ["switchE", "switchR", "joint", "room"])
def test_reversed_paired_direction_rejected(name):
    data = _data()
    effects = data["43"]["ok"]["effects"]
    assert effects[name]["net"] != 0
    _reverse(effects[name])
    with pytest.raises(ValueError, match="direction"):
        gallery._validate(data)


def test_reject_missing_seed_even_when_other_panel_valid():
    d = _data()
    del d["42"]
    with pytest.raises(ValueError, match="seeds"):
        gallery._validate(d)
