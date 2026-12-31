"""Public checks for PR 109. Uses published counts and safe summaries, no images.
Run with python verify_aggregates.py in the folder holding study.json.
"""

import json
from pathlib import Path

here = Path(__file__).resolve().parent
r = json.loads((here / "study.json").read_bytes())
assert __debug__
assert set(r) == {
    "primary",
    "secondary",
    "strata",
    "evaluations",
    "routing_bin_low",
    "repacking_bound",
}
assert set(r["primary"]) == {"dino_D", "dino_G", "owl_D", "owl_G"}
expected = {"dino": (1592, 565, 15, 1219), "owl": (1588, 530, 12, 1233)}
for name, (n, h, f, p) in expected.items():
    s = r["secondary"][name]
    # Separate rounding of the component rates and reported contrasts.
    assert abs(s["preference"] - p / 16) <= 0.05001
    assert abs(s["center"] - s["foil_center"] - (h - f) / 16 - r["primary"][name + "_G"][0]) <= 0.15001
    assert abs(s["incompatible"] + s["translatable"] - 100) <= 0.101
    assert (
        abs(sum(s[k] for k in ("area_below_half", "area_middle", "area_above_double")) - 100)
        <= 0.15001
    )
    assert s["zero_tie"] is None
    part = [s[k] for k in ("win", "loss", "tie")]
    if any(t is None for t in part):
        assert all(t is None for t in part)
    else:
        assert abs(s["win"] - s["loss"] - r["primary"][name + "_D"][0]) <= 0.15001
    assert s["dual_preference"] <= s["preference"]
    for tag in ("D", "G"):
        mean, low, high, lo, hi, obs, l, h, deg = r["primary"][name + "_" + tag]
        assert lo <= low <= mean <= high <= hi and l <= mean <= h and not deg
        assert abs(l + h - 2 * mean) <= 0.201
        if tag == "G":
            assert abs(obs * n / 1600 - mean) <= 0.101
            assert abs((h - l) - 400 * (1600 - n) / 1600) <= 0.101
for k, size in {"deictic": 8, "native": 8, "relative": 12}.items():
    x = r["strata"][k]
    if x is not None:
        assert len(x) == size and all(type(v) is int and 0 <= v <= 100 and v % 5 == 0 for v in x)
full, a, b = r["evaluations"]
assert full == 1592 + 1588 and 0 < a < full and 0 < b < full
print("Detector evaluations avoided", full - a, full - b)
union = 565 + 530 - 344
assert union == 751
best = (union + 1600 - 1588) // 4
assert best == r["repacking_bound"] == 190 and best < 299
assert 10 + 8 - 3 <= r["routing_bin_low"] <= best
print("Aggregate contrasts, rounding, geometry, strata and arithmetic ceilings checked.")
