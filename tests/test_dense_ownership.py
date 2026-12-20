"""Layout transfer, source integrity, physical tail and block rotation tests."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lookwhere.dense_hybrid import METHODS, native, replace
from lookwhere.dense_ownership import (CELLS, COLUMNS, _pinned, check_gaps, donor_indices,
                                       factorial, session, verify_cells)
from lookwhere.dense_ownership_run import unpack


def sample(n):
    rng = np.random.default_rng(72)
    result = []
    for i in range(n):
        row = []
        for maps in (4, 1):
            original = native(rng.normal(size=(maps, 37**2)).astype("f"))
            row.extend([original, replace(original, maps, "gap8", str(i), 42)])
        result.append(row)
    return np.asarray(result)


def test_directed_transfer_with_an_odd_cycle_and_unsorted_ids():
    keys = ["d", "z", "a", "e", "b"]
    donors = dict(zip(keys, ["e", "a", "b", "d", "z"], strict=True))
    own = sample(len(keys))
    original = own.copy()
    panel = factorial(own, keys, donors)
    np.testing.assert_array_equal(own, original)
    np.testing.assert_array_equal(panel[:, ::2], own)
    np.testing.assert_array_equal(panel[:, 1::2], own[[3, 2, 4, 0, 1]])
    assert CELLS[3] == "soft_gap8_donor" and CELLS[6] == "matched_gap8_own"
    # A reversal preserves the multiset, but changes whose layout a recipient receives.
    assert not np.array_equal(panel, factorial(own, keys, {v: k for k, v in donors.items()}))
    with pytest.raises(ValueError):
        factorial(own[:2], keys[:2], donors)


@pytest.mark.parametrize("donors", [dict(a="a", b="b"), dict(a="b"), dict(a="b", b="b"), dict(a="b", b="c")])
def test_donor_missing_duplicated_or_self(donors):
    with pytest.raises(ValueError):
        donor_indices(["a", "b"], donors)


@pytest.mark.parametrize("column,i,j", [(1, 1, 2), (1, 16, 35), (3, 62, 65), (3, 65, 66)])
def test_independent_gap_audit_rejects_site_order_and_anchor_changes(column, i, j):
    own = sample(2)
    check_gaps(own)
    own[1, column, [i, j]] = own[1, column, [j, i]]
    with pytest.raises(ValueError):
        check_gaps(own)


def test_changed_source_receipt_fails_before_shard_access(tmp_path):
    root = tmp_path / "pr45-k72-s42b/hybrid-42"
    root.mkdir(parents=True)
    (root / "complete.json").write_text("{}")
    with pytest.raises(ValueError, match="Unregistered"):
        _pinned(tmp_path, "s42b", 42, "scoring", {})


@pytest.mark.parametrize("n,width,expected", [(0, 8, []), (3, 8, [8]), (3, 1, [1, 1, 1]), (8, 1, [1]*8)])
def test_real_recipient_prefix_and_tail(n, width, expected):
    x = torch.ones(8, 3, 2, 2)
    target = torch.zeros(8, 2, 2, dtype=torch.long)
    target[n:] = 255
    batch = (x, target, list(range(8)), x.clone(), torch.arange(8) < n)
    ctx, probe = SimpleNamespace(device=torch.device("cpu")), torch.nn.Linear(1, 150)
    parts = list(unpack(batch, ctx, probe, width))
    assert [len(p[0]) for p in parts] == expected
    assert [i for _, _, ids, real in parts for i, valid in zip(ids, real, strict=True) if valid] == list(range(n))
    if n == 3:
        batch[-1][[1, 4]] = torch.tensor([False, True])
        with pytest.raises(ValueError):
            list(unpack(batch, ctx, probe, width))


@pytest.mark.parametrize("preflight", [True, False])
def test_rotate_only_the_owner_and_whole_block_order(preflight):
    keys = [f"k{i}" for i in range(2019)]
    scenes = {k: f"s{i}" for i, k in enumerate(keys)}
    a, b = (session(keys, scenes, 43, preflight, rotate) for rotate in (False, True))
    assert a["warm"] == b["warm"]
    for j, original in enumerate(a["blocks"]):
        other = b["blocks"][(j + 1) % len(b["blocks"])]
        assert dict(original, rank=(original["rank"] + 1) % 4) == other


def test_verify_every_ordered_cell_and_balanced_mask():
    n = 259
    keys = [str(i) for i in range(n)]
    ref = dict(masks=np.full((n, len(METHODS)), "a", "U64"),
               panel=np.broadcast_to(np.arange(72), (n, 8, 72)),
               counts=np.ones((n, len(METHODS), 2, 150), dtype=int))
    ref["dense"] = ref["counts"].copy()
    source = dict(ids=keys, donor_counts=np.ones((n, 2, 2, 2, 150), dtype=int))
    stamps = np.full((n, 8), "a", "U64")
    panels = {arm: dict(ids=np.array(keys), sites=ref["panel"].copy(),
                        counts=np.ones((n, 8, 2, 150), dtype=int)) for arm in ("shared", "dense")}
    verify_cells(panels, stamps, source, ref, "score")
    ref["masks"][1, COLUMNS[3]] = "b"
    with pytest.raises(ValueError, match="own-image"):
        verify_cells(panels, stamps, source, ref, "single")
    ref["masks"][:] = "a"
    panels["shared"]["sites"][0, 7, :2] = [1, 0]
    with pytest.raises(ValueError, match="ordered"):
        verify_cells(panels, stamps, source, ref, "score")
    panels["shared"]["sites"][0, 7, :2] = [0, 1]
    source["donor_counts"][2, 1, 0, 0, 1] = 0
    with pytest.raises(ValueError, match="donor"):
        verify_cells(panels, stamps, source, ref, "score")
