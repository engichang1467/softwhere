"""Synthetic numeric_top and update histories only. No device readers."""
import csv
import hashlib
import json
from datetime import datetime, timedelta, timezone

import pytest

pytest.importorskip("matplotlib")
from tools import report_refcoco_telemetry as telemetry


def poll(i, step=1, *, scope="pilot", seed=42, arm="C", base=0):
    stamp = datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=1.6*i)
    return dict(time_utc=stamp.isoformat(), tag=[scope, f"seed-{seed}-{arm}", step],
                hbm_mxu_duty_pct={str(k): [base+k, base+k+0.5, base+k] for k in (3, 0, 2, 1)})


def write(tmp_path, *records):
    path = tmp_path/"snapshots.jsonl"
    path.write_text("".join(json.dumps(r)+"\n" for r in records))
    return path


def tracker(tmp_path, rows):
    path = tmp_path/"updates.csv"
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["stage", "update", "perf/step_ms", "perf/imgs_per_sec", "train/grad_norm"])
        writer.writerows([*row, ""] for row in rows)
    return path


def test_journal_tags_are_not_step_windows_or_lane_interpolation(tmp_path):
    path = write(tmp_path, poll(0, base=0), poll(1, base=12), poll(2, 7, base=10),
                 {**poll(3), "tag": None}, poll(4, arm="S"), poll(5, seed=43, arm="D", base=33),
                 poll(6, 0), poll(7, True), poll(8, 129), poll(9, 2, scope="eng"),
                 poll(10, arm="private"), poll(11, seed=43, scope="small"), poll(12, 1.0))
    rates = tracker(tmp_path, [("pilot/42/C", i+1, ms, 256000/ms)
                               for i, ms in enumerate([10]*5+[2000, 6000])])
    data, panes, _ = telemetry.collect(path, updates=rates, rank_by_slot=[2, 1, 3, 0])
    assert data["polls"] == dict(total=13, untagged=1, invalid_tag=7, other_scope=1, included=4)
    assert len(data["lanes"]) == 10 and len(panes["pilot/42/C"]) == 3
    lane = data["lanes"]["pilot/42/C"]
    assert [lane[k] for k in ("polls", "tagged_updates", "first_tag", "last_tag")] == [3, 2, 1, 7]
    assert lane["global_tracker_examples_s"] == 64 and lane["timed_updates"] == 2
    assert lane["slots"][0] == dict(slot=0, rank=2, positive_duty_polls=2,
                                    peak_hbm_pct=12, median_tensorcore_pct=10.5, median_duty_pct=10)
    assert lane["slots"][3]["median_duty_pct"] == 13
    assert data["lanes"]["pilot/43/D"]["global_tracker_examples_s"] is None
    assert data["lanes"]["pilot/43/D"]["slots"][2]["peak_hbm_pct"] == 35
    missing = data["lanes"]["pilot/42/A"]
    assert missing["polls"] == 0 and missing["slots"][0]["peak_hbm_pct"] is None
    public = json.dumps(data, allow_nan=False)
    assert "private" not in public and "2026-" not in public and "seed-42-C" not in public


@pytest.mark.parametrize("scope,batch", [("small", 4), ("eng", 8)])
def test_scopes_do_not_mix_or_impute_rates(tmp_path, scope, batch):
    path = write(tmp_path, poll(0), poll(1, scope=scope, base=8))
    rates = tracker(tmp_path, [(scope+"/42/C", 1, 100, batch*10)])
    data, _, _ = telemetry.collect(path, updates=rates, scope=scope)
    assert list(data["lanes"]) == [scope+"/42/C"]
    lane = data["lanes"][scope+"/42/C"]
    assert lane["slots"][0]["peak_hbm_pct"] == 8 and lane["slots"][0]["rank"] is None
    assert lane["tracker_updates"] == 1 and lane["global_tracker_examples_s"] is None


@pytest.mark.parametrize("bad", ["negative", "infinite", "high", "bool", "missing", "short",
                                 "unknown", "timestamp", "naive", "order", "repeat", "rollback",
                                 "no_tags", "duplicate", "non_numeric", "rank"])
def test_invalid_telemetry_fails_closed(tmp_path, bad):
    row = poll(1, 3)
    values = row["hbm_mxu_duty_pct"]
    malformed = {"negative": -1, "high": 100.1, "infinite": float("inf"),
                 "bool": False, "non_numeric": "1.0"}
    if bad in malformed:
        values["0"][1] = malformed[bad]
    elif bad == "missing":
        del values["0"]
    elif bad == "short":
        values["2"].pop()
    elif bad == "unknown":
        row["other"] = True
    elif bad == "naive":
        row["time_utc"] = "2026-01-01T12:00:00"
    elif bad == "timestamp":
        row["time_utc"] = ""
    elif bad == "order":
        row["time_utc"] = poll(-1)["time_utc"]
    elif bad == "repeat":
        row["time_utc"] = poll(0)["time_utc"]
    elif bad == "rollback":
        row["tag"][2] = 1
    path = write(tmp_path, poll(0, 2), row)
    if bad == "no_tags":
        path = write(tmp_path, {**row, "tag": None}, poll(2, arm="Z"))
    if bad == "duplicate":
        path.write_text(path.read_text().replace('"tag":', '"tag":null,"tag":'))
    with pytest.raises(ValueError):
        telemetry.collect(path, rank_by_slot=[0, 0, 2, 3] if bad == "rank" else None)


@pytest.mark.parametrize("rows", [
    [("pilot/42/C", 1, 100, 2560)],  # Shorter than the tag.
    [("pilot/42/C", 2, 100, 2560)],
    [("unregistered", 1, 100, 2560)],
    [("pilot/42/C", 1, 100, 2560)]*2,
    [("pilot/42/C", 1, 100, 2559), ("pilot/42/C", 2, 100, 2560)],
    [("pilot/42/C", 1, "nan", 1), ("pilot/42/C", 2, 100, 2560)],
])
def test_bad_tracker_join(tmp_path, rows):
    with pytest.raises(ValueError):
        telemetry.collect(write(tmp_path, poll(1, 2)), updates=tracker(tmp_path, rows))


def test_display_extrema_full_sample_denominators_and_no_interpolation(tmp_path):
    rows = [poll(i, 1 if i < 20 else 100, base=95 if i == 8 else 3) for i in range(50)]
    rows[14]["hbm_mxu_duty_pct"]["1"][0] = 0
    data, panes, times = telemetry.collect(write(tmp_path, *rows))
    slot = data["lanes"]["pilot/42/C"]["slots"][1]
    assert slot["peak_hbm_pct"] == 96 and slot["median_tensorcore_pct"] == 4.5
    fig = telemetry._traces(data, panes, times, "42", 4)
    ax = fig.axes[4]
    assert not ax.lines and len(ax.collections) == 4
    points = ax.collections[1].get_offsets()
    assert len(points) == 4 and set(points[:, 0]) == {1, 100}
    assert set(points[:, 1]) == {0, 4, 96}
    assert data["lanes"]["pilot/42/C"]["polls"] == 50
    assert not fig.axes[0].collections and not fig.axes[7].collections
    assert telemetry._display([(1, 2)], 4) == [(1, 2)]
    with pytest.raises(ValueError):
        telemetry._display([(1, 2)], 3)


def test_figure_labels_fit_and_missing_cells_are_visible(tmp_path):
    samples = write(tmp_path, poll(1, base=88), poll(2, seed=43, arm="D"))
    data, panes, times = telemetry.collect(samples, rank_by_slot=[3, 0, 1, 2])
    for fig in (telemetry._overview(data), telemetry._traces(data, panes, times, "43", 10)):
        fig.canvas.draw()
        boxes = []
        for text in fig.texts:
            b = text.get_window_extent(fig.canvas.get_renderer())
            assert b.x0 >= 0 and b.y0 >= 0 and b.x1 <= fig.bbox.width and b.y1 <= fig.bbox.height
            assert all(not b.overlaps(q) for q in boxes), text.get_text()
            boxes.append(b)
        assert any(t.get_text() == "Rank 3" for t in fig.texts)
        assert not any("2026-" in t.get_text() for t in fig.texts)


def test_cli_bundle_is_aggregate_only_and_rejects_overwrite(tmp_path, capsys):
    samples = write(tmp_path, poll(0), poll(1, seed=43, arm="X"), poll(2, arm="private"))
    rates = tracker(tmp_path, [("pilot/42/A", j, 1000, 256) for j in range(1, 9)])
    out = tmp_path/"output"
    args = ["--samples", str(samples), "--updates", str(rates), "--output", str(out), "--max-points", "4"]
    telemetry.main(args)
    assert json.loads(capsys.readouterr().out)["included"] == 2
    assert {p.name for p in out.iterdir()} == {"telemetry.csv", "telemetry.json", "telemetry.pdf",
                                               "overview.png", "seed-42.png", "seed-43.png", "SHA256SUMS"}
    for line in (out/"SHA256SUMS").read_text().splitlines():
        sha, name = line.split("  ")
        blob = (out/name).read_bytes()
        assert hashlib.sha256(blob).hexdigest() == sha
        assert b"private" not in blob and b"2026-01-01" not in blob
        if name.endswith("png"):
            assert blob.startswith(b"\x89PNG")
    assert (out/"telemetry.pdf").read_bytes().startswith(b"%PDF-")
    with (out/"telemetry.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 40 and rows[0]["peak_hbm_pct"] == ""
    assert rows[0]["global_tracker_examples_s"] == "256.0" and rows[0]["rank"] == ""
    with pytest.raises(FileExistsError):
        telemetry.main(args)


def test_all_lanes_full_panels_do_not_consume_unobserved_steps(tmp_path):
    tags = [(seed, arm) for seed in (42, 43) for arm in "ACXBD"]
    samples = write(tmp_path, *(poll(i, 128, seed=seed, arm=arm, base=89)
                                for i, (seed, arm) in enumerate(tags)))
    rates = tracker(tmp_path, [(f"pilot/{seed}/{arm}", j, 2000, 128)
                               for seed, arm in tags for j in range(1, 129)])
    data, panes, times = telemetry.collect(samples, updates=rates)
    assert data["method"]["time_coverage_inferred"] is False
    assert all(d["polls"] == d["tagged_updates"] == 1 and d["timed_updates"] == 123
               and d["global_tracker_examples_s"] == 128 for d in data["lanes"].values())
    for seed in ("42", "43"):
        fig = telemetry._traces(data, panes, times, seed, 160)
        for index, ax in enumerate(fig.axes):
            expected = [128] if index % 4 == 3 else [1, 1, 1, 1]
            assert [len(c.get_offsets()) for c in ax.collections] == expected
