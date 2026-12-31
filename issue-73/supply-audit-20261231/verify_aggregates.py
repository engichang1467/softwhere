"""Recheck published arithmetic and exact binomial minima without access to identities."""

import csv, json
from math import ceil
from pathlib import Path
from scipy.stats import binom, nbinom

base = Path(__file__).resolve().parent
d = json.loads((base / "supply.json").read_text())
oi = d["openimages"]
f = oi["frozen"]
a = oi["all"]
assert oi["photos"] == 944037 and oi["rows"] == 2686666
# An independent direct-ID and author exclusion count on the training metadata.
for key, counts in zip(
    (
        "geometry",
        "attributed",
        "never_listed",
        "unused_identity",
        "unused_owner",
        "maximum",
        "after_supplement",
    ),
    [(59252, 28069), (50967, 24192), (50841, 24092), (41787, 15038), (9825, 0), (5700, 0), (3264, 0)],
    strict=True,
):
    assert (a[key], f[key]) == counts
for s in [a, f]:
    assert s["geometry"] == s["attributed"] + s["missing"] + s["invalid"]
    assert s["never_listed"] - s["unused_identity"] == oi["retired"] == 3314 + 5740
    assert s["after_supplement"] <= s["maximum"] == s["authors"] <= s["components"] == s["consistent"]
assert 15115 - a["maximum"] == 9415
assert 15115 - a["after_supplement"] == 11851
h = d["history"]
assert h["union"] == h["prior"] + h["coco"] - h["both"] == 203315
for k, l in (("frozen", 14876), ("technical", 26426)):
    u = d["overlap"][k]
    assert d["coco"][k] + d["lvis"][k] - u["intersection"] == l == u["canonical"] == u["listed"]
p = d["paco"]
assert p["rows"] - p["objects"] == 395071 and sum(p["pair_color_counts"]) == p["pairs"] == 14407
assert p["pair_color_counts"][-1] == p["different"] == p["both_known"] == 0
c = d["comparison"]
assert (
    c["registry"] - c["image_only"]
    == c["official"]["photos"]
    == d["nutb"]["photos"] - c["annotation_only"]
)
assert d["registry"]["total"] == d["coco"]["photos"] + d["registry"]["unlabeled"] == 241690
for s in (d["nutb"], d["nutb_upper"], c["official"]):
    assert s["photos"] == s["images"] + s["mismatch"] + s["missing_parent"] + s["license_conflict"]
    assert s["proxy"] >= s["area"] == s["technical"]
    assert s["area_summary"]["listed"] + s["area_summary"]["unlisted"] == s["area"]
assert d["nutb"]["area_summary"]["unlisted_attribution"] == 0
assert d["nutb_upper"]["area_summary"]["unlisted_attribution"] == 53
l = d["nut365"]
assert l["image_rows"] == l["missing_ids"] + l["images"] == 103010
assert l["things"] == l["missing_crowd"] and l["area"] == 6262 and l["technical"] == 0
for r in d["planning"]:
    p = r["rate"]
    assert r["expectation"] == ceil(15115 / p)
    for part, k in [("calibration", 4615), ("validation", 10500)]:
        n = r[part]
        assert nbinom.ppf(0.975, k, p) + k == n
        assert binom.sf(k - 1, n - 1, p) < 0.975 <= binom.sf(k - 1, n, p)
assert 15115 * 6 + 96 == 90786 and round(2 * 15115 * 352**2 * 4 / 2**30, 2) == 13.95
with (base / "sources.csv").open() as f:
    hashes = [r["sha256"] for r in csv.DictReader(f)]
    assert len(set(hashes)) == len(hashes) == 18 and all(len(x) == 64 and int(x, 16) for x in hashes)
print("Aggregate gates, panel sizes, source inventory and historical cross-checks pass.")
