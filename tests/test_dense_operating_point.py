"""Synthetic development pilots only. No benchmark or checkpoint access."""

import hashlib
import json
from pathlib import Path

import pytest

from dense_operating_point import lock_operating_point, main, select_operating_point


@pytest.fixture
def rows():
    defaults = {"lookwhere": (40, 8), "lookwhere_d2": (41, 9),
                "lookthere_native": (42, 10), "softwhere": (43, 7)}
    return [
        dict(split="train_development", arm=arm, seed=seed, k=k, miou_pct=score, median_ms=ms)
        for arm, (score, ms) in defaults.items()
        for seed in (42, 43)
        for k in ((219,) if arm == "lookthere_native" else (16, 72, 128, 136, 219))
    ]


def _set(rows, arm, k, scores, times):
    for row in rows:
        if row["arm"] == arm and row["k"] == k:
            i = row["seed"] - 42
            row.update(miou_pct=scores[i], median_ms=times[i])


def test_reference_locks_use_common_anchor_ceiling_and_one_k_for_both_seeds(rows):
    _set(rows, "lookthere_native", 219, [42, 42], [10, 12])
    _set(rows, "lookwhere", 16, [99, 99], [1, 13])  # mean latency fits, worst fails
    _set(rows, "lookwhere", 72, [40, 50], [5, 10])
    _set(rows, "lookwhere", 128, [55, 35], [8, 9])
    _set(rows, "lookwhere", 136, [45, 45], [9, 9])
    _set(rows, "lookwhere_d2", 136, [45, 45], [12, 12])  # exactly at ceiling
    _set(rows, "softwhere", 219, [100, 100], [20, 20])  # cannot raise ceiling
    _set(rows, "softwhere", 72, [56, 46], [7, 7])
    result = select_operating_point(rows)
    assert result == dict(
        ceiling_ms=12, selection="qualified", pilot_shortfall=False,
        locked_k=dict(lookwhere=128, lookwhere_d2=136, lookthere_native=219,
                      softwhere=72, softwhere_d2=72, single_exchange=72))
    assert select_operating_point(rows[::-1]) == result


@pytest.mark.parametrize("arm", ["lookwhere", "lookwhere_d2", "lookthere_native"])
@pytest.mark.parametrize("seed", [42, 43])
def test_slowest_of_six_external_anchors_alone_sets_ceiling(rows, arm, seed):
    _set(rows, arm, 219, [45, 45], [14.4 if s == seed else 9 for s in (42, 43)])
    _set(rows, "lookwhere", 72, [50, 50], [14.4, 14.4])
    _set(rows, "lookwhere", 128, [60, 60], [1, 15])
    result = select_operating_point(rows)
    assert result["ceiling_ms"] == 14.4
    assert result["locked_k"]["lookwhere"] == 72


@pytest.mark.parametrize("arm", ["lookwhere", "lookwhere_d2", "lookthere_native"])
@pytest.mark.parametrize("seed", [42, 43])
@pytest.mark.parametrize("tie", ["accuracy", "speed"])
def test_one_tie_against_any_reference_on_either_seed_disqualifies(rows, arm, seed, tie):
    for row in rows:
        if row["arm"] == arm and row["seed"] == seed:
            if tie == "accuracy":
                row["miou_pct"] = 63.9
            else:
                row["median_ms"] = 5
    _set(rows, "softwhere", 128, [65, 65], [4, 4])
    # Better on average. An exact +0.50 pp or speed tie on one seed still fails.
    _set(rows, "softwhere", 136, [64.4 if s == seed else 85 for s in (42, 43)],
         [5 if s == seed else 3 for s in (42, 43)])
    result = select_operating_point(rows)
    assert result["selection"] == "qualified" and not result["pilot_shortfall"]
    assert result["locked_k"]["softwhere"] == 128


def test_rank_qualified_by_mean_then_worst_latency_then_k(rows):
    _set(rows, "softwhere", 16, [44, 44], [1, 1])
    _set(rows, "softwhere", 72, [43, 47], [1, 7])
    _set(rows, "softwhere", 128, [44, 46], [6, 6])
    _set(rows, "softwhere", 136, [45, 45], [6, 5])
    assert select_operating_point(rows)["locked_k"]["softwhere"] == 128


def test_faster_only_locks_highest_mean_despite_shortfall(rows):
    _set(rows, "lookthere_native", 219, [50, 50], [10, 10])
    _set(rows, "softwhere", 16, [44, 44], [1, 1])
    _set(rows, "softwhere", 72, [55, 40], [6, 7])
    _set(rows, "softwhere", 128, [60, 60], [8, 1])
    result = select_operating_point(rows)
    assert result["selection"] == "faster_only" and result["pilot_shortfall"]
    assert result["locked_k"]["softwhere"] == 72


def test_no_faster_point_uses_worst_latency_then_accuracy_then_k(rows):
    for row in rows:
        if row["arm"] == "softwhere":
            row.update(miou_pct=100, median_ms=12)
    _set(rows, "softwhere", 16, [70, 60], [1, 9])
    _set(rows, "softwhere", 72, [40, 40], [8, 8])
    _set(rows, "softwhere", 128, [41, 41], [8, 8])
    _set(rows, "softwhere", 136, [41, 41], [8, 8])
    result = select_operating_point(rows)
    assert result["selection"] == "fastest" and result["pilot_shortfall"]
    assert result["locked_k"]["softwhere"] == 128


@pytest.mark.parametrize("change", [
    {"split": "validation"}, {"split": "train"}, {"split": "development"},
    {"validation_miou_pct": 90}, {"arm": "lookwhere_nms"}, {"arm": "lookthere_native"},
    {"k": 32}, {"k": 16.0}, {"seed": 42.0}, {"seed": 44}, {"seed": True},
    {"miou_pct": True}, {"miou_pct": "42"}, {"miou_pct": -1}, {"miou_pct": 101},
    {"miou_pct": float("nan")}, {"miou_pct": float("inf")}, {"median_ms": float("nan")},
    {"median_ms": float("inf")}, {"median_ms": 0}, {"median_ms": -1}, {"median_ms": None},
])
def test_reject_invalid_or_non_development_row_even_if_not_selected(rows, change):
    rows[0].update(change)
    with pytest.raises(ValueError):
        select_operating_point(rows)


def test_require_complete_unique_cells_and_both_metrics(rows):
    with pytest.raises(ValueError, match="array"):
        select_operating_point({"rows": rows})
    for i in range(len(rows)):
        with pytest.raises(ValueError, match="Missing"):
            select_operating_point(rows[:i] + rows[i + 1:])
    with pytest.raises(ValueError, match="Duplicate"):
        select_operating_point(rows + [dict(rows[0], miou_pct=99)])
    del rows[-1]["median_ms"]
    with pytest.raises(ValueError, match="median_ms"):
        select_operating_point(rows)


def test_cli_hashes_input_bytes_and_prints_deterministic_json(rows, monkeypatch, capsys):
    _set(rows, "lookthere_native", 219, [63.9, 63.9], [10.3, 10])
    _set(rows, "softwhere", 16, [64.4, 65], [7, 7])
    _set(rows, "softwhere", 72, [64.4000001, 64.4000001], [7, 7])
    data = json.dumps(rows, indent=2).encode() + b"\n"
    monkeypatch.setattr(Path, "read_bytes", lambda path: data)
    expected = dict(select_operating_point(rows), input_sha256=hashlib.sha256(data).hexdigest())
    assert expected["locked_k"]["softwhere"] == 72 and expected["selection"] == "qualified"
    assert lock_operating_point("pilot.json") == expected
    for _ in range(2):
        main(["--input", "pilot.json"])
        assert capsys.readouterr().out == json.dumps(expected, sort_keys=True) + "\n"


def test_cli_rejects_repeated_field_before_json_can_overwrite_it(rows, monkeypatch, capsys):
    data = json.dumps(rows).replace('{"split":', '{"split":"validation","split":', 1).encode()
    monkeypatch.setattr(Path, "read_bytes", lambda path: data)
    with pytest.raises(SystemExit) as error:
        main(["--input", "pilot.json"])
    captured = capsys.readouterr()
    assert error.value.code == 2 and not captured.out
    assert "Duplicate JSON field" in captured.err
