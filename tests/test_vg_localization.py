"""No VG records, model weights or hardware are needed for these fixtures."""

import copy
from pathlib import Path

import numpy as np
import pytest

from tools import vg_localization_audit as audit
from tools.vg_localization import (
    NAMES,
    contrast_checks,
    decision_costs,
    intervals,
    score,
)
from tools.vg_retired_draw import write

LEFT = [0, 0, 4, 4]
RIGHT = [8, 0, 12, 4]


def fixture(pair, refs=None, seen=(True, True), n=1):
    return (
        np.tile(np.array(pair, float), (n, 2, 1, 1)),
        np.tile(np.array(refs or [LEFT, RIGHT], float), (n, 2, 1, 1)),
        np.tile([12, 8], (n, 2, 1)),
        np.tile(seen, (n, 2, 1)),
    )


@pytest.mark.parametrize(
    "pair,d,g",
    [
        ([LEFT, RIGHT], 1, [0, 0]),
        ([RIGHT, LEFT], -1, [0, 0]),
        ([LEFT, LEFT], 0, [0, 0]),
        ([[4, 0, 8, 4], [4, 0, 8, 4]], 0, [0, 0]),
        ([[0, 0, 7, 7], [5, 0, 12, 7]], 1, [1, 1]),
        ([[-2, -2, 4, 4], [8, 0, 24, 4]], 1, [0, 0]),
        ([[2, 2, 2, 2], RIGHT], 1, [0, 0]),
    ],
)
def test_assignment(pair, d, g):
    args = fixture(pair)
    s = score(*args)
    assert (s.assignment == d).all()
    assert (s.gap == g).all()
    contrast_checks(*args, s)


@pytest.mark.parametrize("width,hit", [(1.999, False), (2, True), (2.001, True)])
def test_half_boundary(width, hit):
    s = score(*fixture([[0, 0, width, 4], RIGHT]))
    assert bool(s.hit[0, 0, 0]) == hit


def test_center_on_right_edge_and_threshold_tie():
    p = [[0, 0, 2, 1], RIGHT]
    s = score(*fixture(p, [[0, 0, 1, 1], [1, 0, 3, 1]]))
    assert s.gap[0, 0, 0] == -2
    t = score(*fixture(p, [[0, 0, 1, 1], [1, 0, 2, 1]]))
    assert t.own[0, 0, 0] == t.other[0, 0, 0] == 0.5
    assert not t.hit[0, 0, 0] and t.foil_center[0, 0, 0]


def test_location_and_size_limits():
    # Equal IoU, but one unrecoverable extent and one pure translation.
    s = score(*fixture([[0, 0, 8, 8], [5.6, 0, 9.6, 4]]))
    np.testing.assert_allclose(s.own[0, 0], [0.25, 0.25])
    np.testing.assert_allclose(s.ceiling[0, 0], [0.25, 1])
    missing = score(*fixture([[0, 0, 7, 7], RIGHT], seen=[True, False]))
    assert not missing.assignment.any() and not missing.complete.any()
    assert (missing.gap == [1, 0]).all()


@pytest.mark.parametrize("invalid", [[0, 0, np.nan, 1], [3, 2, 1, 2], [0, 0, np.inf, 1]])
def test_reject_nonfinite_or_inverted(invalid):
    with pytest.raises(ValueError):
        score(*fixture([invalid, RIGHT]))


def test_disjoint():
    with pytest.raises(ValueError):
        score(*fixture([LEFT, RIGHT], [LEFT, LEFT]))


def test_intervals_keep_the_block_and_family_together():
    a = np.array([[-1, -1, 1, 1], [1, 1, -1, -1]], dtype=float)
    q = intervals(a, 1000)
    np.testing.assert_array_equal(q, [[-1, 1, -1, 1]] * 4)
    np.testing.assert_array_equal(intervals(np.zeros((23, 4)), 31), np.zeros((4, 4)))
    with pytest.raises(ValueError):
        intervals(a.T, 31)


def test_stop_on_observed_failure_only():
    hits = np.ones((5, 2, 4), bool)
    seen = hits.copy()
    seen[1, 0, 0] = seen[2, 1, 0] = False
    hits[1, 1, 0] = hits[3, 0, 1] = False
    result, work = decision_costs(hits & seen, seen, np.arange(5) == 4)
    assert result.tolist() == [1, -1, 0, -1, -1]
    assert work == [38, 8 + 4 + 7 + 2, 8 + 1 + 7 + 6]
    with pytest.raises(ValueError):
        decision_costs(hits, seen, np.arange(5) == 4)


def test_suppress_entire_small_partition_and_complement():
    s = score(*fixture([LEFT, LEFT], n=65))
    scores = dict.fromkeys(NAMES, s)
    groups = np.broadcast_to((np.arange(65) < 30)[:, None, None], s.hit.shape)
    assert audit.strata(scores, groups, 2) == [50] * 8
    assert audit.strata(scores, groups, 3) is None
    unbalanced = score(*fixture([LEFT, RIGHT], n=65))
    assert audit.strata(dict.fromkeys(NAMES, unbalanced), groups, 2) is None
    assert audit.strata(scores, np.zeros_like(groups), 2) is None


def clean():
    return {
        "primary": {f"{n}_{m}": [0.0] * 8 + [False] for n in NAMES for m in "DG"},
        "secondary": {n: dict.fromkeys(audit.FIELDS) for n in NAMES},
        "strata": dict.fromkeys(audit.BINS),
        "evaluations": [3180, 500, 490],
        "routing_bin_low": 15,
        "repacking_bound": 190,
    }


def test_fail_closed_export():
    audit.validate(clean())
    for path, key, value in [
        ((), "id", "canary"),
        (("secondary", "dino"), "center", "x"),
        (("secondary", "owl"), "box", 9),
        (("strata",), "native", [19] * 8),
        (("primary",), "owl_D", [float("nan")] * 8 + [False]),
        ((), "evaluations", [3180, 0, 1]),
    ]:
        item = clean()
        sub = item
        for k in path:
            sub = sub[k]
        sub[key] = value
        with pytest.raises(ValueError):
            audit.validate(item)


def test_frozen_input_order_and_immutable_writes(tmp_path: Path):
    # Detector queue order never defines which photo an answer belongs to.
    rows = [{"targets": [{"ticket": str(t)}, {"ticket": str(t + 1)}]} for t in [0, 2]]
    ans = {str(t): {"state": "located", "box": box} for t, box in enumerate([LEFT, RIGHT] * 2)}
    _, ref, size, _ = fixture([LEFT, RIGHT])
    a = audit.detector(rows, ans, ref, size)
    b = audit.detector(rows, dict(reversed(list(ans.items()))), ref, size)
    np.testing.assert_array_equal(a.own, b.own)
    sample = tmp_path / "answers.json"
    write(sample, ans)
    bad = copy.deepcopy(ans)
    bad["0"]["box"] = RIGHT
    with pytest.raises(ValueError):
        write(sample, bad)


@pytest.mark.parametrize("defect", ["lock", "duplicate", "association", "detector", "roster"])
def test_private_binding_fails_closed(tmp_path, monkeypatch, defect):
    from hashlib import sha256

    from tools.vg_retired_draw import canonical

    parent = audit.pilot
    row = {
        "key": "fixture",
        "original": "original",
        "unique_source": True,
        "targets": [{"text": "one", "ticket": "p"}, {"text": "two", "ticket": "q"}],
    }
    tasks = [
        {
            "text": r["text"],
            "ticket": r["ticket"],
            "state": "ready",
            "image": "p.jpg",
            "sha": "fixture",
        }
        for r in row["targets"]
    ]
    retirement = {"deny": ["training", "confirmation", "80", "76", "transfer"]}
    many = [
        dict(
            row,
            key=str(i),
            original=str(i),
            targets=[dict(t, ticket=t["ticket"] + str(i)) for t in row["targets"]],
        )
        for i in range(800)
    ]
    panel = [
        dict(t, ticket=t["ticket"] + str(i), image=f"p{i}.jpg") for i in range(800) for t in tasks
    ]
    for kind in ("vg", "flickr"):
        retirement[kind] = sorted(
            sha256(canonical(["vg108-exclude", kind, str(i)])).hexdigest() for i in range(800)
        )
    records = {
        "lock.json": {"expected": True},
        "qualification.json": {
            "detectors": {n: list(parent.REVISIONS[n]) for n in NAMES},
            "weights": dict(parent.TENSORS),
        },
        "retire.json": retirement,
        "tasks.json": panel,
    }
    if defect == "lock":
        records["lock.json"] = {}
    elif defect == "duplicate":
        many[0]["targets"][1]["ticket"] = "p0"
    elif defect == "association":
        panel[1]["image"] = "p9.jpg"
    elif defect == "detector":
        records["qualification.json"]["weights"]["owl"] = "other"
    elif defect == "roster":
        many[1]["key"] = "0"
    monkeypatch.setattr(parent, "inputs", lambda path: (many, [("ready", "fixture")] * 800))
    monkeypatch.setattr(parent, "readback", lambda path: ({}, {"expected": True}))
    monkeypatch.setattr(parent, "read", lambda path: records[path.name])
    with pytest.raises(ValueError):
        audit.bind(tmp_path)


def test_no_reconstruction_by_complement():
    p, ref, size, seen = fixture([LEFT, RIGHT], n=41)
    p[0, 0] = [LEFT, LEFT]
    p[1:11] = p[1:11, :, ::-1].copy()
    public = audit.breakdown(score(p, ref, size, seen))
    assert [public[key] for key in ("win", "loss", "tie")] == [None] * 3
    for key in ("win", "area_middle"):
        r = clean()
        r["secondary"]["owl"][key] = 20.0
        with pytest.raises(ValueError, match="partial disclosure"):
            audit.validate(r)


def test_nested_ties_remain_private():
    r = clean()
    r["secondary"]["owl"]["zero_tie"] = 10.0
    with pytest.raises(ValueError, match="nested tie disclosure"):
        audit.validate(r)
