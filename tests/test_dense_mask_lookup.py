from collections import Counter
from itertools import pairwise, permutations

import numpy as np
import pytest

from lookwhere.dense_mask_latency import ARMS, labels, schedule
from lookwhere.dense_mask_lookup import lookup_profiles, lookup_schedule, lookup_summary
from lookwhere.dense_physical import METHODS


@pytest.mark.parametrize("seed", [42, 43])
def test_lookup_uses_unseen_timing_scenes_and_balanced_orders(seed):
    scenes = {str(i): f"scene-{i%2010}" for i in range(2019)}
    keys = list(scenes)
    orig = schedule(keys, scenes, seed, "A")
    old = set(scenes[k] for b in orig["blocks"] for k in b["keys"]) | {scenes[k] for k in orig["warm"]}
    a = lookup_schedule(keys, scenes, seed, "LA")
    b = lookup_schedule(keys, scenes, seed, "LB")
    selected = {scenes[k] for block in a["blocks"] for k in block["keys"]}
    assert len(selected) == 256 and not (old & selected)
    assert b["warm"] == a["warm"] == orig["warm"][:8]
    assert a["blocks"] == lookup_schedule(keys[::-1], scenes, 85-seed, "LA")["blocks"]
    for i, row in enumerate(a["blocks"]):
        assert b["blocks"][(i+1)%16] == dict(row, rank=(i+1)%4)
        assert row["rank"] == i%4 and len(row["orders"]) == 16
        transitions = Counter(t for o in row["orders"] for t in pairwise(o))
        assert transitions == Counter(permutations(ARMS, 2))
        assert all(set(col) == set(ARMS) for col in zip(*row["orders"], strict=True))
    with pytest.raises(ValueError, match="timing population"):
        lookup_schedule(keys[10:], scenes, seed, "LA")


@pytest.mark.parametrize("seed", [42, 43])
def test_lookup_same_chip_profiles_and_fixed_mask(seed):
    expected = [f"{v}__{m}" for v in ("mask", "both") for m in METHODS]
    assert labels("lookup") == expected
    assignments = {arm: rank for r in range(4)
                   for rank, arm in enumerate(lookup_profiles(seed, f"L{r}"))}
    assert sorted(assignments) == sorted(expected)
    for m in METHODS:
        assert assignments["mask__"+m] == assignments["both__"+m]


def test_lookup_summary_rejects_partial_passes_and_uses_strict_wins():
    ns = np.full((1,16,16,16), 1000000, dtype=np.int64)
    ns[...,8:] = 950000
    ns[:, :3, :, 8] = 1000000
    ns[:, :4, :, 9] = 1000000
    ns[...,10] = 950001
    first = np.tile(np.arange(16), (1,16,1))
    d = lookup_summary(ns, first)["metrics"]
    assert [d[f"{m}/met"] for m in METHODS] == [1,0,0,1,1,1,1,1]
    assert d[METHODS[0]+"/wins"] == d[METHODS[0]+"/sensitivity_wins"] == 13
    assert d[METHODS[1]+"/lookup_p95_ms"] == 1
    assert d[METHODS[4]+"/lower_ms"] == d[METHODS[4]+"/upper_ms"] == .05
    first[0,1,1] = 3
    with pytest.raises(ValueError, match="Incomplete"):
        lookup_summary(ns, first)
