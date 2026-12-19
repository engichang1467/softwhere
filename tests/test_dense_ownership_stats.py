"""Exact examples for paired estimation and the ownership negative control."""

from copy import deepcopy
import json

import numpy as np
import pytest

from lookwhere.dense_ownership import factorial, session
from lookwhere.dense_ownership_run import device_ids, profile_receipt
from lookwhere.dense_ownership_stats import align, decide, disruption, negative_control, paired, verify_rotation


def test_ratio_of_pooled_counts_and_paired_interactions():
    # Two scene-linked pairs plus one triple. The two method interactions
    # move together in AA, AB, BA and BB. Their difference is always 50 pp.
    hits = np.array([[1, 2, 3, 2, 2, 0, 3, 1]] * 4 + [[1, 2, 0, 2, 2, 0, 0, 1]] * 3)
    rows = np.repeat(np.stack([hits, 6-hits], axis=-1)[..., None], 2, axis=-1)
    groups = np.array([1]*4 + [2]*3)
    r = paired(rows, groups, draws=1000)
    assert r["percent"]["soft_gap8_own"][0] == pytest.approx(40)
    assert r["delta_pp"]["soft_interaction"] == pytest.approx([20, -20, 80])
    assert r["delta_pp"]["matched_interaction"] == pytest.approx([-30, -70, 30])
    assert r["delta_pp"]["differential"] == pytest.approx([50]*3)
    assert paired(rows[::-1], groups[::-1], draws=1000) == r
    with pytest.raises(ValueError):
        paired(rows[:, :-1], groups, draws=100)


def test_component_cancellation_distinguishes_global_permutation():
    keys = ["a", "b", "c", "d"]
    base = np.arange(72) * 2
    sites = np.tile((base // 36 * 2 * 37 + base % 36), (4, 4, 1))
    sites += np.arange(4)[:, None, None] * 2 * 37
    panel = factorial(sites, keys, dict(a="b", b="a", c="d", d="c"))
    assert negative_control(panel, [0, 0, 1, 1]) == 2
    # Three of four rows overlap. The remaining row moves by two grid cells.
    d = disruption(panel)
    assert d["soft_native"]["shared"] == 54
    assert d["soft_gap8"]["distance"] == pytest.approx(.5)
    panel[[0, 2], 5] = panel[[2, 0], 5]
    with pytest.raises(ValueError, match="multiset"):
        negative_control(panel, [0, 0, 1, 1])


def test_change_of_physical_owner_preserves_requests_and_pairing():
    scenes = {str(i): f"s{i}" for i in range(2019)}
    a, b = (session(list(scenes), scenes, 42, False, rotate) for rotate in (False, True))
    assert align(a, b) == [*range(1, 32), 0]
    for bad in (a, deepcopy(b)):
        if bad is not a:
            bad["blocks"][1]["orders"][0].reverse()
        with pytest.raises(ValueError):
            align(a, bad)


def test_secondary_probe_and_b1_cannot_rescue_the_primary():
    def effects(lower):
        return dict(delta_pp={k: [1, lower, 2] for k in ("soft_interaction", "differential", "soft_own_gain")})
    score = dict(shared=effects(0), dense=effects(1),
                 components={k: dict(any_hit=effects(13 / 200 * 100 - 14 / 200 * 100)) for k in ("eligible", "crowded")})
    study = dict(score=score, single={"shared": effects(1)}, same={"exact": True}, rotate={"exact": True},
                 repeat={"soft_gap8": dict(sites=0, stamps=1, counts=0)})
    assert decide(study) == dict(own_specific=False, differential=False, eligible=True,
                                 crowded=True, b1_exact=False)


def test_device_binding_requires_physical_rotation():
    scenes = {str(i): f"s{i}" for i in range(259)}
    plans = [session(list(scenes), scenes, 42, True, rotate) for rotate in (False, True)]
    chips = [dict(rank=i, pci=[f"0000:00:0{i}.0"], vfio_groups=[i]) for i in range(4)]
    runs = dict(same=dict(chips=chips), rotate=dict(chips=deepcopy(chips)))
    assert verify_rotation(plans, runs) == 4
    # Rotation of logical ranks would put every request back on its original chip.
    runs["rotate"]["chips"] = [dict(chips[i-1], rank=i) for i in range(4)]
    with pytest.raises(ValueError, match="Physical chip"):
        verify_rotation(plans, runs)
    for pci in ([], ["a", "b"], chips[1]["pci"]):
        with pytest.raises(ValueError):
            device_ids([dict(chips[0], pci=pci), *chips[1:]])


def test_profile_receipt_rejects_duplicates_or_zero_duration(tmp_path):
    labels = ["soft_native", "soft_gap8", "matched_native", "matched_gap8"]
    for i, label in enumerate(labels):
        folder = tmp_path / "xprof" / f"rank-{i}"
        folder.mkdir(parents=True)
        (folder / "x.xplane.pb").write_bytes(b"trace")
        events = [dict(name=f"{label}#{s}", dur=10) for s in range(8)]
        path = folder / "x.trace.json"
        path.write_text(json.dumps(dict(traceEvents=events)))
    proof = profile_receipt(tmp_path, labels)
    assert len(proof) == 4 and all(p["active"] == 5 for p in proof)
    for invalid in [events[:-1] + events[-2:-1], events[:-1] + [dict(events[-1], dur=0)]]:
        path.write_text(json.dumps(dict(traceEvents=invalid)))
        with pytest.raises(ValueError, match="Incomplete"):
            profile_receipt(tmp_path, labels)
