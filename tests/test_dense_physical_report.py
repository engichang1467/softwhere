"""Guard the public inference table, cross-seed pairing and isolated timing units."""

from copy import deepcopy
import csv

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


def test_extra_jobs_must_follow_actual_block_and_profile_order():
    extra = []
    for i, (seed, role) in enumerate(report.AUDIT_ORDER):
        start = 50 + 20 * i
        extra.append(dict(seed=seed, role=role, grid_windows_ns=[[start, start + 6]] * 4,
                          capture_windows_ns=[[start + j, start + j + 1] for j in (7, 9, 11, 13)]))
    report.audit_chronology(49, extra)
    with pytest.raises(ValueError, match="Grid precedes"):
        report.audit_chronology(50, extra)
    altered = deepcopy(extra)
    altered[1]["grid_windows_ns"] = extra[0]["grid_windows_ns"]
    with pytest.raises(ValueError, match="Grid precedes"):
        report.audit_chronology(49, altered)
    altered = deepcopy(extra)
    altered[-1]["capture_windows_ns"][2] = altered[-1]["capture_windows_ns"][1]
    with pytest.raises(ValueError, match="Overlapping"):
        report.audit_chronology(49, altered)
    with pytest.raises(ValueError, match="order"):
        report.audit_chronology(49, extra[::-1])


def test_export_never_exposes_a_partial_result_and_rejects_existing_output(tmp_path, monkeypatch):
    out = tmp_path / "output"

    def save(_base, _refs, _rows, output, fail):
        (output / "timing.json").write_text("{}")
        assert not out.exists()
        if fail:
            raise ValueError("failed final check")

    monkeypatch.setattr(report, "_write", save)
    with pytest.raises(ValueError, match="final check"):
        report.export(tmp_path, [], [], out, True)
    assert not out.exists() and not list(tmp_path.iterdir())
    report.export(tmp_path, [], [], out)
    with pytest.raises(FileExistsError):
        report.export(tmp_path, [], [], out)
    assert (out / "timing.json").read_text() == "{}"


def test_physical_summary_does_not_publish_individual_requests():
    fields = ("p50_ms", "p90_ms", "p95_ms", "rank_p50_ms", "b1_miou_pct",
              "replay_miou_pct", "count_changes", "mask_changes", "site_changes")
    metrics = dict.fromkeys(fields, 1)
    raw = dict(metrics, first_ms=[31, 32, 33, 35], per_image=[123])
    record = {"summary": {"grid64": raw}}
    assert report.public_record(record)["summary"]["grid64"] == metrics
    assert raw["per_image"] == [123]  # unchanged for private verification


def test_public_tables_only_export_pooled_endpoints_and_complete_blocks(tmp_path):
    times = np.arange(1, 32 * 32 * 8 + 1).reshape(32, 32, 8)
    blocks = [{"rank": i % 4, "keys": ["private"]} for i in range(32)]
    row = {"times_ns": times, "plan": {"blocks": blocks}}
    totals = dict(images=810, targets=8489, hits=list(range(8)), percent=[0.1] * 8)
    tables = dict.fromkeys(("crowded", "crowded_two", "eligible", "eligible_two"), totals)
    ref = {"audit": {"seed": 42, "quality": {"tables": tables}}, "keys": ["private"]}
    report._aggregate_tables(tmp_path, [ref], [row], {"order": ["42A"]})
    assert {p.name for p in tmp_path.iterdir()} == {"latency.csv", "recall.csv", "block-medians.csv"}
    for name, n in (("recall", 32), ("latency", 8), ("block-medians", 256)):
        raw = (tmp_path / f"{name}.csv").read_text()
        assert "private" not in raw
        rows = list(csv.DictReader(raw.splitlines()))
        assert len(rows) == n
        assert not {"row", "elapsed_ns", "position", "scene", "image"} & rows[0].keys()
        if name == "latency":
            assert all(r["count"] == "1024" for r in rows)
            assert float(rows[0]["p50_ms"]) == pytest.approx(np.median(times[:, :, 0]) / 1e6)
        if name == "block-medians":
            assert all(r["count"] == "32" for r in rows)
            assert float(rows[8]["median_ns"]) == np.median(times[1, :, 0])


def test_public_export_rejects_a_single_request_block(tmp_path):
    row = {"times_ns": np.ones((32, 1, 8), dtype=int)}
    with pytest.raises(ValueError, match="Incomplete timing"):
        report._aggregate_tables(tmp_path, [], [row], {"order": ["42A"]})


def test_review_tables_separate_receipts_and_reject_old_exports(tmp_path):
    # Private working files must never enter the review directory.
    (tmp_path / "coverage-42.json").write_text("private")
    (tmp_path / "ordinary.csv").write_text("private")
    key = "soft_skip64_vs_soft_native72"
    contrast = dict(pp=-1, ci95=[-2, 0], ci9875=[-3, 1], gained=1, lost=10, secret="private")
    totals = dict(images=810, targets=8489, hits=list(range(8)), percent=[0.1] * 8,
                  contrasts={key: contrast}, per_scene=["private"])
    tables = dict.fromkeys(("crowded", "crowded_two", "eligible", "eligible_two", "miou"), totals)
    audit = dict(seed=42, quality={"tables": tables}, inputs="private")
    blocks = [dict(rank=i % 4, keys=["private"]) for i in range(32)]
    row = dict(times_ns=np.ones((32, 32, 8), dtype=int), plan={"blocks": blocks})
    c = dict(wins=0, screen=False, pooled_median_ratio=1, median_block_ratio=1,
             block_ci=[1, 1], paired_block_delta_median_ms=0, difference_ci_ms=[0, 0],
             joint_required_ms=2, per_request="private")
    timing = dict(order=["42A"], sessions=[{"comparisons": {key: c}, "receipt": "private"}])
    folder = tmp_path / "tables"
    args = (folder, [{"audit": audit}], [row], timing)
    report._review_tables(*args)
    assert {p.name for p in folder.iterdir()} == {
        "latency.csv", "block-medians.csv", "recall.csv", "effects.csv", "paired.csv", "quality.csv"}
    assert all("private" not in p.read_text() for p in folder.iterdir())
    rows = list(csv.DictReader((folder / "effects.csv").read_text().splitlines()))
    assert len(rows) == 5 and rows[0]["lo95"] == "-2" and rows[-1]["lost"] == ""
    (folder / "crowded-42.csv").write_text("private")
    with pytest.raises(FileExistsError):
        report._review_tables(*args)
    timing["sessions"][0]["comparisons"] = {"private_vs_grid64": c}
    with pytest.raises(ValueError, match="Unknown timing contrast"):
        report._review_tables(tmp_path / "bad", *args[1:])
