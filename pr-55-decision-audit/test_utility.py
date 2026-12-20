"""Synthetic paired decisions and independent CE reference. No files or model."""

import json

import numpy as np
import pytest

from utility import analyze


N = 568 * 32
PRIMARY = 71 * 32


def empty_cache():
    """All missing neighbors, with original-loss placeholders."""
    d = {k: np.zeros(N, np.int8)
         for k in ("owner", "step", "exchange", "replay", "slots", "changed", "status")}
    d["status"][:] = 1
    d.update(original=np.full(N, 38, np.int16), alternative=np.full(N, 38, np.int16),
             robust=np.zeros(N, bool), delta_ex=np.zeros(N, np.float32), delta_rp=np.zeros(N, np.float32))
    return d


def add(d, i, x, r, owner=0, *, status=0, changed=1, slots=1):
    d["step"][i] = 18 * owner
    d["owner"][i] = owner
    d["status"][i] = status
    d["alternative"][i] = 39
    d["slots"][i], d["changed"][i] = slots, changed
    d["delta_ex"][i], d["delta_rp"][i] = x, r
    if status == 0:
        d["exchange"][i], d["replay"][i] = np.sign(x), np.sign(r)
        d["robust"][i] = changed and x * r < 0 and min(abs(float(x)), abs(float(r))) > 1e-4


def test_paired_values_common_support_and_tie_sensitivity():
    d = empty_cache()
    for i, (x, r) in enumerate(((4, -1), (-2, 3), (2, 5), (-4, -1))):
        add(d, i, x, r, owner=i)
    add(d, 4, 0, 8, status=4)  # Exchange ties, so even replay must abstain.
    add(d, 5, 0, 0, status=3)
    d["status"][6:8] = [2, 5]
    for v in d.values():
        v.flags.writeable = False
    result = analyze(d)
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert set(result) == {"full", "primary"}
    for scope, size in (("primary", PRIMARY), ("full", N)):
        s = result[scope]
        assert s["updates"] * 32 == size
        assert s["counts"] == dict(attempts=size, accepted=4, excluded=size-4, no_neighbor=size-8,
                                    conflict=1, void=1, tie=1, fallback=1, legal=6, scored=5,
                                    changed=6, changed_order=6, agreement=2, reversed=2,
                                    robust=2, exchange_only=1, replay_only=1)
        g = s["cohorts"]
        assert g["accepted"]["alternatives"] == dict(never=0, always=4, exchange=2, replay=2)
        assert g["agreement"]["n"] == g["reversed"]["n"] == 2
        assert g["robust"] == g["reversed"]
        assert g["exchange_only"]["replay"]["replay_minus_exchange"] == 1
        assert g["replay_only"]["replay"]["replay_minus_exchange"] == 3
        ex, rp = g["accepted"]["exchange"], g["accepted"]["replay"]
        for row, best, values in ((ex, 1.5, (0, 0, 1.5, 0)), (rp, 2, (0, 1.5, 1, 2))):
            assert row["best_gain"] == best
            for name, gain in zip(("never", "always", "exchange", "replay"), values, strict=True):
                rule = row["rules"][name]
                assert rule["gain"] == gain and rule["regret"] == best - gain
                assert rule["gain_per_attempt"] == 4 * gain / size
                assert rule["regret_per_attempt"] == 4 * (best - gain) / size
        assert ex["rules"]["replay"]["regret_pct_abs"] == 50
        assert rp["rules"]["exchange"]["regret_pct_best"] == 50
        assert rp["rules"]["exchange"]["regret_pct_abs"] == 40
        assert rp["replay_minus_exchange"] == 1 and ex["replay_minus_exchange"] == -1.5
        assert rp["replay_minus_exchange_per_attempt"] == 4 / size
        assert rp["replay_minus_exchange_per_fit"] == 4 / N
        assert g["scored"]["n"] == 5
        assert g["scored"]["replay"]["rules"]["always"]["gain"] == 14 / 5
        assert g["scored"]["replay"]["rules"]["replay"]["regret"] == 8 / 5
        assert sum(m["counts"]["attempts"] for m in s["by_owner"].values()) == size
        assert s["by_owner"]["1"]["cohorts"]["accepted"]["replay"]["replay_minus_exchange"] == 3


def test_primary_uses_global_updates_including_all_ranks_and_last_scheduled_batch():
    d = empty_cache()
    for i in (0, 7, 8, 16, 31, 32, 255, 256, 560 * 32 + 31, 561 * 32, N - 1):
        add(d, i, -1, i + 1)
    result = analyze(d)
    full, primary = result["full"], result["primary"]
    assert (full["counts"]["accepted"], primary["counts"]["accepted"]) == (11, 7)
    value = primary["cohorts"]["accepted"]["replay"]
    assert value["replay_minus_exchange_per_attempt"] == (1 + 8 + 9 + 17 + 32 + 257 + 561 * 32) / PRIMARY
    assert value["replay_minus_exchange"] == value["best_gain"]


def test_strict_fp32_boundaries_order_only_and_final_slot():
    d = empty_cache()
    small, strong = np.float32(1e-6), np.float32(1e-4)
    add(d, 0, -small, 1, status=4)
    add(d, 1, -np.nextafter(small, np.float32(1)), 1)
    add(d, 2, -strong, 1)
    add(d, 3, -np.nextafter(strong, np.float32(1)), 1)
    add(d, 4, 1, -1, changed=0, slots=2)
    add(d, 5, 1, 1, owner=3, changed=0, slots=0)
    d["step"][5] = 71
    c = analyze(d)["primary"]["cohorts"]
    assert c["accepted"]["n"] == 5 and c["scored"]["n"] == 6
    assert c["reversed"]["n"] == 4 and c["robust"]["n"] == 1
    assert c["other_reversed"]["n"] == 3
    assert c["agreement"]["exchange"]["replay_minus_exchange"] == 0


def test_empty_denominators_negative_gain_and_zero_scale():
    d = empty_cache()
    add(d, 0, 0, 0, status=4, changed=0, slots=0)
    add(d, 32, -1, -1, changed=0, slots=0)
    result = analyze(d)
    json.dumps(result, allow_nan=False)
    primary = result["primary"]["cohorts"]
    assert primary["accepted"]["n"] == 0
    x = primary["accepted"]["exchange"]["rules"]["always"]
    assert x["gain"] is None and x["regret"] is None
    assert x["gain_per_attempt"] == x["regret_per_attempt"] == 0
    assert primary["scored"]["exchange"]["rules"]["always"]["regret_pct_abs"] is None
    assert primary["scored"]["replay"]["best_gain"] == 0
    x = result["full"]["cohorts"]["accepted"]["exchange"]["rules"]["always"]
    assert (x["gain"], x["regret"], x["regret_pct_abs"], x["regret_pct_best"]) == (-1, 1, 100, None)
    assert result["full"]["by_owner"]["3"]["counts"]["attempts"] == 0


def test_independent_absolute_ce_reference_and_additive_decompositions():
    rng = np.random.default_rng(2055)
    d = empty_cache()
    original = 12 + rng.integers(0, 80, N) / 16
    costs = {b: original + rng.choice([-1, 1], N) * rng.integers(1, 17, N) / 16
             for b in ("exchange", "replay")}
    use = rng.random(N) < 0.7
    d["step"][:] = rng.integers(0, 71, N)
    d["owner"][:] = d["step"] // 18
    d["status"][use] = 0
    d["alternative"][use] = 39
    d["slots"][use] = d["changed"][use] = 1
    for b, name in (("exchange", "delta_ex"), ("replay", "delta_rp")):
        d[name][use] = original[use] - costs[b][use]
        d[b][use] = np.where(costs[b][use] < original[use], 1, -1)
    d["robust"][:] = use & ((costs["exchange"] < original) != (costs["replay"] < original))
    result = analyze(d)
    rules = {"never": np.zeros(N, bool), "always": np.ones(N, bool),
             **{b: c < original for b, c in costs.items()}}
    for name, stride in (("full", 1), ("primary", 8)):
        scope = result[name]
        indices = np.arange(N).reshape(568, 4, 8)[::stride].ravel()
        rows = indices[use[indices]]
        a = scope["cohorts"]["accepted"]
        owners = list(scope["by_owner"].values())
        assert a["n"] == len(rows)
        for b, alt in costs.items():
            best = np.minimum(original, alt)
            val = a[b]
            assert val["mean_abs_delta"] == abs(original - alt)[rows].mean()
            assert val["best_gain"] == (original - best)[rows].mean()
            for rule, choice in rules.items():
                actual = np.where(choice, alt, original)
                assert a["alternatives"][rule] == choice[rows].sum()
                for key, delta in (("gain", original - actual), ("regret", actual - best)):
                    stats = val["rules"][rule]
                    assert stats[key] == delta[rows].mean()
                    per = key + "_per_attempt"
                    assert stats[per] == delta[rows].sum() / len(indices)
                    parts = [o["cohorts"]["accepted"][b]["rules"][rule][per] for o in owners]
                    assert sum(parts) == pytest.approx(stats[per])
                    for owner, contribution in enumerate(parts):
                        subset = rows[d["owner"][rows] == owner]
                        assert owners[owner]["counts"]["accepted"] == len(subset)
                        assert contribution == delta[subset].sum() / len(indices)
            expected = (np.where(rules["exchange"], alt, original)
                        - np.where(rules["replay"], alt, original))[rows]
            assert val["replay_minus_exchange"] == expected.mean()
            key = "replay_minus_exchange_per_attempt"
            assert val[key] == expected.sum() / len(indices)
            assert scope["cohorts"]["agreement"][b][key] == 0
            assert scope["cohorts"]["reversed"][b][key] == val[key]
            for pair in (("robust", "other_reversed"), ("exchange_only", "replay_only")):
                assert sum(scope["cohorts"][k][b][key] for k in pair) == pytest.approx(val[key])


def test_direct_sum_retains_tiny_regret_and_large_relative_harm():
    d = empty_cache()
    add(d, 0, 1e30, 1e30, changed=0, slots=0)
    add(d, 1, -1e-5, 1e-5)
    outcome = analyze(d)["full"]["cohorts"]["accepted"]["replay"]
    tiny = float(np.float32(1e-5)) / 2
    assert outcome["replay_minus_exchange"] == outcome["rules"]["exchange"]["regret"] == tiny
    d = empty_cache()
    add(d, 0, 1, -2)
    add(d, 1, -1, 1)
    wrong = analyze(d)["full"]["cohorts"]["accepted"]["replay"]["rules"]["exchange"]
    assert (wrong["regret_pct_abs"], wrong["regret_pct_best"]) == (100, 300)


@pytest.mark.parametrize("key,value", [
    ("status", -1), ("status", 6), ("status", 4), ("status", 3), ("status", 1),
    ("owner", 1), ("step", -1), ("step", 72), ("original", -1), ("alternative", 1369),
    ("alternative", 38), ("alternative", 41), ("slots", 72), ("changed", 0), ("changed", 2),
    ("slots", 0), ("changed", -1), ("delta_ex", np.inf), ("delta_rp", np.nan),
    ("delta_ex", 1e-6), ("delta_rp", 0), ("exchange", -1), ("replay", 0), ("robust", False)
])
def test_reject_inconsistent_cache(key, value):
    d = empty_cache()
    add(d, 0, 1, -1)
    d[key][0] = value
    with pytest.raises(ValueError):
        analyze(d)


def test_reject_void_loss_and_misaligned_schema():
    d = empty_cache()
    add(d, 0, 0, 1, status=3)
    with pytest.raises(ValueError):
        analyze(d)
    d = empty_cache()
    for bad in (dict(d, unknown=d["step"]), dict(d, delta_rp=d["delta_rp"].astype(np.float64)),
                dict(d, exchange=d["exchange"][:-1]), dict(d, step=d["step"].reshape(568, 32)),
                {k: v[:PRIMARY] for k, v in d.items()}, {k: v for k, v in d.items() if k != "owner"}):
        with pytest.raises(ValueError):
            analyze(bad)
