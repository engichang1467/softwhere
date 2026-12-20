"""Guard the public inference table, cross-seed pairing and isolated timing units."""

from copy import deepcopy

import numpy as np
import pytest

from lookwhere import dense_physical_report as report
from lookwhere.dense_physical import BUDGETS, METHODS
from lookwhere.dense_physical_stats import CANDIDATES, CONTROLS


def test_scene_totals_count_a_component_once_keep_excluded_and_pool_linked_images():
    labels = np.full((4, 1369), -1, dtype=np.int32)
    labels[:2, :12] = np.repeat(np.arange(6), 2)
    labels[2, :5] = np.arange(5)  # Too few components.
    sites = np.full((4, 8, 72), -1, dtype=np.int64)
    for j, width in enumerate(BUDGETS.values()):
        sites[:, j, :width] = np.arange(width)
        # Only K72 covers the first four in this synthetic example.
        if width == 64:
            sites[0, j, :width] += 8
    actual = report.scene_totals(labels, np.array([2, 2, 0, 1]), sites)
    assert actual.shape == (3, 9)
    assert not actual[:2].any()
    assert actual[2].tolist() == [12, *(8 if k == 64 else 12 for k in BUDGETS.values())]


def test_speed_screen_needs_every_grid_and_matched_control_and_rotation():
    rows = [dict(seed=seed, role=role, comparisons={
        f"{m}_vs_{c}": {"screen": True} for m in CANDIDATES for c in CONTROLS
    }) for seed, role in report.ORDER]
    assert all(report.speed_screen(rows).values())
    for row in rows:
        for key in CONTROLS:
            case = row["comparisons"][f"soft_skip64_vs_{key}"]
            case["screen"] = False
            assert report.speed_screen(rows) == {"soft_full64": True, "soft_skip64": False}
            case["screen"] = True
    with pytest.raises(ValueError, match="order"):
        report.speed_screen(rows[::-1])
    with pytest.raises(ValueError, match="order"):
        report.speed_screen(rows[:3])


def controls():
    pins = dict(canonical_labels_sha256="lab", manifest_sha256="manifest", groups_sha256="groups",
                backbone_sha256="weights", head_sha256="h42")
    keys = ["one", "two"]
    panel = np.arange(2 * 8 * 72).reshape(2, 8, 72)
    a = dict(keys=keys, panel={"sites": panel}, audit={"inputs": pins})
    b = deepcopy(a)
    b["keys"].reverse()
    b["panel"]["sites"] = b["panel"]["sites"][::-1].copy()
    b["panel"]["sites"][:, :4] += 11
    b["audit"]["inputs"]["head_sha256"] = "h43"
    return a, b


def test_controls_align_recipient_ids_and_disallow_duplicate_heads():
    a, b = controls()
    report.verify_controls(a, b)
    with pytest.raises(ValueError, match="distinct"):
        report.verify_controls(a, a)
    b["keys"][1] = b["keys"][0]
    with pytest.raises(ValueError, match="membership"):
        report.verify_controls(a, b)


@pytest.mark.parametrize("policy", CONTROLS)
def test_controls_require_identical_geometry_for_every_width(policy):
    a, b = controls()
    b["panel"]["sites"][1, METHODS.index(policy), 10] += 1
    with pytest.raises(ValueError, match="drift"):
        report.verify_controls(a, b)


def test_intervals_and_public_receipts_never_include_machine_addresses(monkeypatch):
    monkeypatch.setattr(report, "verify_controls", lambda *args: None)
    chips = [dict(rank=r, pci=[str(r)], vfio_groups=[str(r)]) for r in range(4)]

    def row(i, seed, role):
        return dict(audit=dict(seed=seed, role=role, receipt=i, run=i, commit="rev", lock="lock",
                               widths=BUDGETS, chips=chips, comparisons={
                                   f"{m}_vs_{c}": {"screen": True} for m in CANDIDATES for c in CONTROLS}),
                    intervals=[(i * 100 + 2*j + 1, i * 100 + 2*j + 2) for j in range(32)])

    refs = [row(4, 42, "reference"), row(5, 43, "reference")]
    timings = [row(i, *x) for i, x in enumerate(report.ORDER)]
    assert "chips" not in report.public_record(timings[0]["audit"])
    assert "chips" in timings[0]["audit"]
    with pytest.raises(ValueError, match="Repeated"):
        report.series(refs, [timings[0], {**timings[1], "audit": dict(timings[1]["audit"], run=0)},
                             *timings[2:]])
    timings[2]["intervals"][0] = timings[1]["intervals"][-1]
    with pytest.raises(ValueError, match="overlapping"):
        report.series(refs, timings)


def test_joint_screen_does_not_trade_off_seeds_or_two_different_programs():
    refs = [dict(seed=s, quality=dict(crowded_screen=True)) for s in (42, 43)]
    speed = dict(soft_full64=False, soft_skip64=True)
    with pytest.raises(ValueError, match="Missing"):
        report.joint_screen(refs[:1], speed)
    with pytest.raises(ValueError, match="Missing"):
        report.joint_screen(refs, {"soft_skip64": True})
    assert report.joint_screen(refs, speed)["joint_pass"] == speed
    refs[1]["quality"]["crowded_screen"] = False
    assert not any(report.joint_screen(refs, speed)["joint_pass"].values())
