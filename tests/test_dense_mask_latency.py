"""Audits of paired layout, physical owner rotation, receipts and analysis."""

from collections import Counter
from itertools import permutations

import numpy as np
import pytest

from lookwhere.dense_hybrid_latency import schedule as legacy
from lookwhere.dense_mask_latency import (ARMS, clock_checks, labels, schedule, verify_panel)
from lookwhere.dense_mask_request import CHANGES, LABELS, expected_shapes
from lookwhere.dense_mask_stats import timing
from lookwhere.dense_mask_xprof import targets
from lookwhere.dense_physical import BUDGETS, METHODS


@pytest.mark.parametrize("seed", [42, 43])
def test_profile_bindings(seed):
    def owners(s):
        assignments = {}
        for i in range(8):
            for rank, tag in enumerate(targets(s, f"P{i}")):
                assert tag not in assignments
                assignments[tag] = rank
        return assignments
    first, second = owners(seed), owners(85 - seed)
    assert set(first) == set(second) == set(LABELS)
    for label, rank in first.items():
        name = label.split("__")[-1]
        assert first["base__" + name] == rank != second[label]
        s = expected_shapes()[label]
        assert s["sequence"] == [1, 5 + BUDGETS[name], 768]
        assert s["projected"] == (1369 if label.startswith(("base", "mask")) else BUDGETS[name])
    with pytest.raises(ValueError):
        targets(seed, "P8")


@pytest.mark.parametrize("panel", CHANGES)
def test_order_inversion_and_integrity(panel):
    names = labels(panel)
    orders = [ARMS[::-1], ARMS]
    block = dict(rank=2, orders=orders, keys=["a", "b"])
    spans = np.column_stack((np.arange(1, 129, 4), np.arange(3, 131, 4))).reshape(2, 16, 2)
    spans[0, -1, 1] -= 1
    z = dict(rank=2, ids=np.array(block["keys"]), orders=np.array([names[::-1], names]),
             intervals=spans, observed="stamp")
    ns, first, stop = verify_panel(z, block, panel, "stamp", 0)
    assert first.tolist() == [15, 0]
    assert ns[0, 0] == 1 and np.sum(ns == 2) == 31 and stop == 127
    for patch in (dict(rank=3), dict(ids=z["ids"][::-1]), dict(orders=z["orders"][::-1]),
                  dict(observed="other"), dict(intervals=spans[::-1])):
        with pytest.raises(ValueError):
            verify_panel({**z, **patch}, block, panel, "stamp", 0)
    with pytest.raises(ValueError):
        clock_checks(spans, (2, 16), 1)


def test_direct_crossover_and_nonadditivity(monkeypatch):
    import lookwhere.dense_mask_stats as stats
    monkeypatch.setattr(stats, "DRAWS", 128)
    ns = np.full((3, 32, 32, 16), 100_000_000, dtype=np.int64)
    for p, percent in enumerate((5, 2, 8)):
        ns[p, ..., 8:] -= percent * 1_000_000
    first = np.tile(np.repeat(np.arange(16), 2), (3, 32, 1))
    res = timing(ns, first)
    for m in METHODS:
        assert res["primary"]["mask"][m]["screen"]
        assert res["primary"]["mask"][m]["sensitivity"]["n"] == 896
        assert not res["primary"]["project"][m]["screen"]
        assert res["interactions"][m] == {"extra_savings_ms": 1., "ci_ms": [1., 1.]}
        assert res["primary"]["both"][m]["difference_ci_ms"] == [-8., -8.]
    assert sum(map(len, res["fair"].values())) == 48
    ns[:, :8, :, 8:] = 100_000_000
    assert not timing(ns, first)["primary"]["both"][METHODS[0]]["screen"]
    with pytest.raises(ValueError):
        timing(ns, np.zeros_like(first))


def test_mask_schedule_counterbalance():
    keys = [str(i) for i in range(2019)]
    scenes = {k: str(i % 2010) for i, k in enumerate(keys)}
    arms = {f"{v}__{m}" for v in ("base", "test") for m in METHODS}
    transitions = Counter({p: 2 for p in permutations(arms, 2)})
    slots = {}

    for seed in (42, 43):
        a = schedule(keys, scenes, seed, "A")
        b = schedule(keys, scenes, seed, "B")
        old = legacy(keys, scenes, seed, preflight=False,
                     policies=METHODS)

        assert a["warm"] == b["warm"] == old["warm"]
        assert len(a["blocks"]) == len(b["blocks"]) == 32
        seen = list(a["warm"])
        counts = Counter()

        for j, block in enumerate(a["blocks"]):
            assert block["rank"] == j % 4
            assert block["keys"] == old["blocks"][j]["keys"]
            assert len(block["keys"]) == 32
            seen.extend(block["keys"])

            rotated = b["blocks"][(j + 1) % 32]
            assert rotated == dict(block, rank=(j + 1) % 4)

            slot = (j // 4 + 2 * (j % 4)
                    + 3 * (seed - 42)) % 6
            panel = tuple(block["panels"])
            assert len(set(panel)) == len(panel) == 3
            assert slots.setdefault(slot, panel) == panel
            counts[slot] += 1

            rows = block["orders"]
            assert len(rows) == 32
            for i, row in enumerate(rows):
                assert len(row) == 16 and set(row) == arms
                if i % 2:
                    assert row == rows[i - 1][::-1]

            for col in zip(*rows, strict=True):
                assert Counter(col) == Counter(dict.fromkeys(arms, 2))

            edges = Counter((x, y) for row in rows
                            for x, y in zip(row, row[1:]))
            assert edges == transitions

        assert len({scenes[k] for k in seen}) == len(seen) == 1052
        assert sorted(counts.values()) == [5]*4 + [6]*2

    assert set(slots.values()) == set(permutations(slots[0]))


def test_bootstrap_keeps_same_indices_across_panels(monkeypatch):
    import lookwhere.dense_mask_stats as stats
    monkeypatch.setattr(stats, "DRAWS", 128)
    ns = np.full((3, 32, 32, 16), 100_000_000, dtype=np.int64)
    for p in range(3):
        saving = (p + 1) * np.arange(1, 33) + int(p == 2)
        ns[p, ..., 8:] -= saving[:, None, None] * 1_000_000
    first = np.tile(np.repeat(np.arange(16), 2), (3, 32, 1))
    table = timing(ns, first)
    for m in METHODS:
        assert table["interactions"][m] == {"extra_savings_ms": 1., "ci_ms": [1., 1.]}
