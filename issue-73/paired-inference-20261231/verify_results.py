"""Check released aggregate inputs and counts without loading models or source records."""

import json
from pathlib import Path
import math
from scipy.stats import binom

root = Path(__file__).resolve().parent


def data(name):
    return json.loads((root / (name + ".json")).read_bytes())


rows, power, head, sources, boot = map(
    data, ["simulation", "validation", "inference", "sources", "bootstrap"]
)
assert len(rows) == 838 and len(power) == 324 and head["training"] is False
assert [r["index"] for r in rows] == list(range(838))
assert (
    len(
        {
            (r["blocks"], r["coupling"], r["family"], r["rho"], r["seed"], tuple(r["delta_pp"]))
            for r in rows
        }
    )
    == 838
)
N = head["draws"]
assert N == 20000


def check_tail(k, bound, m, high=False):
    if high:
        if k == N:
            assert bound == 1.0
        else:
            assert abs(binom.cdf(k, N, bound) - 0.05 / m) < 1e-10
    elif k == 0:
        assert bound == 0
    else:
        assert abs(binom.sf(k - 1, N, bound) - 0.05 / m) < 1e-10


for method in ("bet", "normal", "hoeffding"):
    checks = []
    for r in rows:
        t = r["approvals"][method]
        assert 0 <= t[4] <= min(t[:4]) <= max(t[:4]) <= N and sum(t[:4]) - 3 * N <= t[4]
        if r["family"] == "ties":
            assert sum(t) == 0
        z = [p for p, d in enumerate(r["delta_pp"]) if d <= 0]
        if z:
            checks.extend(t[k] for k in z + [4])
    m = len(checks)
    assert m == 1906
    cal = head["calibration"][method]
    # Invert at the error boundary using binomial tail events, not beta quantiles.
    assert sum(binom.cdf(checks, N, 0.05) <= 0.05 / m) == cal["pass_count"]
    assert sum(binom.sf([x - 1 for x in checks], N, 0.05) < 0.05 / m) == cal["above"]
    check_tail(max(checks), cal["worst"]["upper"], m, high=True)
    check_tail(max(checks), cal["worst"]["lower"], m)
    for line in head["floors"]:
        selected = [x for x in power if x["method"] == method and x["blocks"] == line["blocks"]]
        assert len(selected) == 12
        floors = []
        for cell in selected:
            r = rows[cell["index"]]
            assert r["seed"] == 43 and r["coupling"] == "independent" and r["delta_pp"] == [1] * 4
            k = r["approvals"][method]
            for j in range(4):
                check_tail(k[j], cell["lower"][j], 432)
                check_tail(k[j], cell["upper"][j], 432, True)
            floor = max(0, 1 - sum(1 - x for x in cell["lower"]))
            assert abs(floor - cell["floor"]) < 1e-12
            assert abs(k[4] / N - cell["joint"]) < 1e-12
            floors.append(floor)
        assert abs(line[method]["floor"] - min(floors)) < 1e-12
assert [x["blocks"] for x in head["floors"] if x["bet"]["floor"] >= 0.8] == [12000, 16000, 24000]
assert head["first_tested"] == 12000
ex = sources["exclusions"]
assert ex["train"] == ex["identity_candidates"] + sum(
    ex.get(k, 0)
    for k in (
        "coco_link",
        "missing_identity",
        "repeated_identity",
        "resolution_mismatch",
        "flickr_overlap",
    )
)
assert "both_proxies" not in ex
assert sources["authorized"] == {"enrollment": False, "training": False, "scoring": False}
prior = sources["recheck"]
assert prior["clef"]["protected"] == 12668 - 3888 and prior["plus"]["fresh"] == 0
assert prior["roles"]["80"]["primary"]["exact"] == 734 - 200
assert prior["roles"]["80"]["ceiling"]["exact"] == 824 - 200
assert prior["roles"]["80"]["ceiling"]["arithmetic"] + (8780 - 2 * (128 - 69)) // 2 == 4957
for k in ("flickr_entities", "vg_phrases", "gqa_names"):
    a = sources[k]
    assert 2 * a["geometry_blocks"] + a["odd_photos"] == a["usable_metadata"]
    assert a["geometry_blocks"] <= a["arithmetic_blocks"] and a["accredited"] == 0
    assert a["after_menu_retain75"] == math.floor(0.75 * a["geometry_blocks"]) - 128
for row in boot:
    for typ in ("block", "photo_naive"):
        if typ in row:
            z = row[typ]
            assert 0 <= z["finite_lower"] <= z["finite_upper"] <= 1
print("Verified registered tails, four-way intersections, power floors and source totals")
