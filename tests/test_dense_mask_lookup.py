from collections import Counter
from copy import deepcopy
from itertools import pairwise, permutations
import sys

import numpy as np
import pytest

from lookwhere.dense_mask_latency import ARMS, labels, schedule
from lookwhere.dense_mask_lookup import lookup_profiles, lookup_schedule, lookup_summary
from lookwhere.dense_mask_report import LOOKUP, cohort, lookup_log, main, rotations, verify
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


@pytest.fixture(scope="module")
def lookup_jobs():
    scenes = {str(i): f"scene-{i%2010}" for i in range(2019)}
    rows = []
    for index, (seed, role) in enumerate(LOOKUP):
        chips = [dict(rank=r, vfio_groups=[r], pci=[str(r)]) for r in range(4)]
        row = dict(config=dict(seed=seed, role=role, commit="c", probe_sha256=str(seed)),
                   run=index, receipt=index, url=index, lock="same", packages="fixed", wall=2,
                   report=dict(host="a"*64, span=[index*4+1, index*4+3], device={"chips": chips}))
        if index >= 6:
            row["profiles"] = [dict(method=m, rank=r) for r, m in enumerate(lookup_profiles(seed, role))]
        else:
            row["plan"] = lookup_schedule(list(scenes), scenes, seed, role)
        rows.append(row)
    return rows


def test_lookup_verify_pass_and_fail_closed(lookup_jobs, tmp_path):
    for size in (2, 6, 14):
        cohort(lookup_jobs[:size], lookup=True)
        if size > 2:
            rotations(lookup_jobs[:size], lookup=True)
        with pytest.raises(ValueError):
            cohort(lookup_jobs[:size])
    with pytest.raises(ValueError, match="Invalid series"):
        verify(tmp_path, ["same"] * 14, "f"*40, lookup=True)
    with pytest.raises(ValueError, match="Invalid series"):
        verify(tmp_path, [str(i) for i in range(22)], "f"*40, lookup=True)


@pytest.mark.parametrize("what", ["swap", "chip", "order", "time", "receiver", "rank", "partial", "boot"])
def test_lookup_verification_rejects_drift(lookup_jobs, what):
    rows = deepcopy(lookup_jobs)
    if what == "swap":
        rows[0], rows[1] = rows[1], rows[0]
    elif what == "chip":
        rows[3]["report"]["device"]["chips"][1]["pci"] = ["7"]
    elif what == "order":
        rows[3]["plan"]["blocks"][2]["orders"][0].reverse()
    elif what == "time":
        rows[-1]["report"]["span"][0] = rows[-2]["report"]["span"][1]
    elif what == "receiver":
        rows[2]["plan"]["blocks"][0]["keys"][4] = "other"
    elif what == "rank":
        rows[6]["profiles"][0]["rank"] = 3
    elif what == "partial":
        rows.pop()
    else:
        rows[5]["report"]["host"] = "f"*64
    with pytest.raises(ValueError):
        cohort(rows, lookup=True)
        rotations(rows, lookup=True)


@pytest.mark.parametrize("flags,reason", [
    (["--output", "tables"], "Primary tables"),
    (["--verify-all"], "Supply every profile group"),
    (["--verify-all", "--profiles", "one"], "Supply every profile group"),
])
def test_lookup_rejects_mixed_or_incomplete_export(monkeypatch, capsys, flags, reason):
    monkeypatch.setattr(sys, "argv", ["verify", "--lookup", "--commit", "a" * 40, *flags])
    with pytest.raises(SystemExit) as stopped:
        main()
    assert stopped.value.code == 2
    assert reason in capsys.readouterr().err


def test_lookup_checks_the_guard_on_each_chip():
    log = "\n".join(f"[rank{r}] [__recompiles] {msg}" for r in range(4) for msg in (
        "Recompiling function pack in dense_mask_pack.py", "triggered by the following guard failure(s):",
        "tensor 'sites' size mismatch at index 1. expected 72, actual 64",
    ))
    lookup_log(log)
    invalid = [log.replace("64", "48", 1), log.replace("[rank0]", "[rank3]", 1),
               log.replace("function pack", "function other", 1), log + "\n" + log]
    invalid.extend(log + "\n" + x for x in ("[__graph_breaks]", "CPU fallback", "SLICE_FAILURE"))
    for text in invalid:
        with pytest.raises(ValueError):
            lookup_log(text)
