"""Synthetic order summaries and in-memory publications for the PR55 gallery."""

from copy import deepcopy
import io
from itertools import permutations
import math
import re
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image
import pytest

# Isolate Matplotlib's temporary font cache in the test scratch directory.
with TemporaryDirectory() as _cache, patch.dict("os.environ", MPLCONFIGDIR=_cache):
    import order_figures as art
    import plates


N = 8489
ORDERS = ["".join(chars) for chars in permutations("1234")]
FILES = ("m01-gaps", "m02-orders", "m03-maps", "m04-positions", "m05-turnover")


def _synthetic(scenario="mixed"):
    def interval(x):
        span = {"mixed": .23, "wide": 200., "tiny": .000043, "zero": 0.}[scenario]
        return dict(estimate=x, low=max(-100., x-span), high=min(100., x+span))

    def seed_rows(j):
        rows = []
        for i, order in enumerate(ORDERS):
            e = 4091 + 19*i + 11*j
            g, l = 725 + 20*((i+j) % 5), 725 + 25*(i % 4)
            if scenario == "wide":
                e = N*((i+j) % 2)
                g, l = N-e, e
            elif scenario == "tiny":
                g, l = int(i == 0 and not j), int(i == 23 and j)
            elif scenario == "zero":
                g = l = 0
            rows.append(dict(order=order, e=e, r=e+g-l, gained=g, lost=l))

        def mean(subset, k):
            return 100*sum(r[k] for r in subset)/(N*len(subset))

        native = mean(rows[:1], "gained") - mean(rows[:1], "lost")
        avg = mean(rows, "gained") - mean(rows, "lost")
        gap = dict(native=interval(native), average=interval(avg), difference=interval(native-avg))

        def entry(indices, m):
            # Signed map allocations, with possibility of reducing losses.
            a, b = (.6, -.1, .3, .2), (.2, .3, -.1, .6)
            if scenario == "wide":
                a = b = (1., 0., 0., 0.)
            g, l = mean(indices, "gained")*a[m], mean(indices, "lost")*b[m]
            return dict(gain=g, loss=l, net=interval(g-l))

        maps = []
        for m in range(4):
            positions = [entry([r for r in rows if r["order"][k] == str(m+1)], m) for k in range(4)]
            maps.append(dict(native=entry(rows[:1], m), average=entry(rows, m), positions=positions))
        return dict(images=810, components=N, orders=rows, gap=gap, maps=maps)

    return dict(draws=20_000, seeds={str(42+j): seed_rows(j) for j in range(2)})


class _Folder(dict):
    """Keep real PNG and PDF bytes in RAM. Replace only the destination path."""

    def mkdir(self, *, parents, exist_ok):
        assert parents and not exist_ok
        if self:
            raise FileExistsError

    def __truediv__(self, key):
        assert key not in self
        self[key] = io.BytesIO()
        return self[key]


def _gallery(monkeypatch, data):
    out, seen = _Folder(), []
    original = plates.check

    def check(fig):
        original(fig)
        seen.append([x.get_text() for x in fig.findobj(plates.mpl.text.Text)
                     if x.get_visible() and x.get_text()])

    with monkeypatch.context() as patch:
        patch.setattr(plates, "Path", lambda path: path)
        patch.setattr(plates, "check", check)
        art.render(data, out)
    files = {k: buf.getvalue() for k, buf in out.items()}
    assert list(files) == ["map-order.pdf", *(name+".png" for name in FILES)]
    assert len(re.findall(rb"/Type /Page\b", files["map-order.pdf"])) == len(seen) == 5
    for name in FILES:
        with Image.open(io.BytesIO(files[name+".png"])) as im:
            assert im.size == (round(plates.WIDTH*plates.DPI), round(plates.HEIGHT*plates.DPI))
            im.verify()
    return files, seen


def test_deterministic_gallery_privacy_and_counts(monkeypatch):
    data = _synthetic()
    d = data["seeds"]["42"]
    d["orders"][0]["ignored"] = "PRIVATE_SENTINEL"
    d["maps"][0]["native"]["ignored"] = "PRIVATE_SENTINEL"
    before = deepcopy(data)
    old = set(plates.plt.get_fignums())
    files, seen = _gallery(monkeypatch, data)
    assert data == before
    del d["orders"][0]["ignored"]
    del d["maps"][0]["native"]["ignored"]
    clean, _ = _gallery(monkeypatch, data)
    assert files == clean and set(plates.plt.get_fignums()) == old
    assert all("PRIVATE_SENTINEL" not in t for page in seen for t in page)
    assert all(b"PRIVATE_SENTINEL" not in b for b in files.values())
    assert all(seen[1].count(order) == 1 for order in ORDERS)
    for s in data["seeds"].values():
        gaps = [r["r"]-r["e"] for r in s["orders"]]
        for n, label in zip((sum(v > 0 for v in gaps), gaps.count(0), sum(v < 0 for v in gaps)),
                            ("positive", "zero", "negative")):
            assert f"{n} {label}" in seen[1]
        for key in ("e", "r"):
            counts = [row[key] for row in s["orders"]]
            shift = (24*counts[0] - sum(counts)) * 100 / (24*N)
            assert art._pp(shift) in seen[0]
        for ci in s["gap"].values():
            assert art._interval(ci) in seen[0]
        for m in s["maps"]:
            for key in ("native", "average"):
                assert art._interval(m[key]["net"]) in seen[2]
                assert art._pp(m[key]["loss"]) in seen[4]
            for pos in m["positions"]:
                assert art._interval(pos["net"], 2) in seen[3]


@pytest.mark.parametrize("scenario", ["zero", "tiny", "wide"])
def test_extreme_panels(monkeypatch, scenario):
    files, seen = _gallery(monkeypatch, _synthetic(scenario))
    if scenario == "zero":
        assert seen[1].count("24 zero") == 2
    if scenario == "tiny":
        assert any("e" in t and t.startswith(("−", "+")) for t in seen[3])
    if scenario == "wide":
        assert "+100.000" in seen[1] and "−100.000" in seen[1]


@pytest.mark.parametrize("change", [
    lambda s: s.update(components=8490),
    lambda s: s.update(images=809),
    lambda s: s["orders"].reverse(),
    lambda s: s["orders"].pop(),
    lambda s: s["orders"][0].update(order="PRIVATE_SENTINEL"),
    lambda s: s["orders"][4].update(e=True),
    lambda s: s["orders"][2].update(r=12),
    lambda s: s["orders"][0].update(gained=8400, lost=8400),
    lambda s: s["gap"]["average"].update(estimate=0.),
    lambda s: s["gap"]["difference"].update(estimate=-s["gap"]["difference"]["estimate"]),
    lambda s: s["maps"][1]["native"]["net"].update(low=8., high=5.),
    lambda s: s["maps"][2]["positions"][0]["net"].update(high=math.inf),
    lambda s: s["maps"][3]["average"].update(loss=math.nan),
    lambda s: s["maps"].pop(),
    lambda s: s["maps"][0]["positions"].pop(),
    lambda s: s["maps"][2]["average"]["net"].update(estimate=0.),
])
def test_reject_invalid_aggregates_before_opening_output(change, monkeypatch):
    data = _synthetic()
    change(data["seeds"]["43"])
    monkeypatch.setattr(plates, "document", lambda *a: pytest.fail("premature publication"))
    with pytest.raises(ValueError):
        art.render(data, None)


@pytest.mark.parametrize("scope", ["native", "position"])
def test_conservation_includes_both_terms_even_if_net_is_unchanged(scope):
    data = _synthetic()
    m = data["seeds"]["42"]["maps"][2]
    r = m["native"] if scope == "native" else m["positions"][3]
    r["gain"] += .1
    r["loss"] += .1
    with pytest.raises(ValueError, match="decomposition"):
        art._validated(data)


def test_bootstrap_population_and_missing_seed():
    for key in ("draws", "seeds"):
        data = _synthetic()
        if key == "draws":
            data["draws"] = 100
        else:
            del data["seeds"]["43"]
        with pytest.raises(ValueError):
            art._validated(data)


def test_turnover_keeps_exact_cancellation_and_signed_map_values():
    data = _synthetic()
    # Two equal totals can acquire unequal last bits when summing map terms.
    row = data["seeds"]["42"]["maps"][0]["native"]
    row["gain"] = math.nextafter(row["gain"], math.inf)
    fig = art._turnover(art._validated(data))
    try:
        labels = [t.get_text() for t in fig.texts]
        assert "0" in labels
        assert not any("e−" in text for text in labels)
        assert art._pp(row["net"]["estimate"]) in labels
        assert art._pp(data["seeds"]["42"]["maps"][2]["native"]["loss"]) in labels
    finally:
        plates.plt.close(fig)


def test_pure_endpoint_shift_uses_counts_prior_to_rounding():
    orders = [{"e": 4210 + (i == 23), "r": 4205 + (i == 0)} for i in range(24)]
    assert art._endpoints(orders, "e")[2] == -100/(24*N)
    assert art._endpoints(orders, "r")[2] == 2300/(24*N)
