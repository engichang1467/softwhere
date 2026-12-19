import json

import numpy as np
import pytest

from tools import imagenet_report42 as report


def _row(ts, n):
    return json.dumps(dict(unix=ts, hbm_pct=[n]*4, duty_pct=[n+1]*4, tensorcore_pct=[n+2]*4)) + "\n"


def test_ordered_observations_keep_chips_and_timestamps_together(tmp_path):
    p = tmp_path / "data.ndjson"
    p.write_text(_row(4, 41) + _row(1, 10) + _row(2, 12) + _row(4, 41) + _row(12, 27) + "{")
    hours, channels, info = report.samples([p])
    assert info["samples"] == 4 and info["gap_count"] == 1
    assert np.all(np.diff(hours) > 0)
    assert channels[:, 0, 2].tolist()[:3] == [10, 12, 41]
    assert np.isnan(channels[-2]).all()
    assert channels[-1, 1, 1] == 29
    assert channels[-1, 2, 0] == 28


def test_invalid_observations_fail_closed(tmp_path):
    p = tmp_path / "data.ndjson"
    for contents in (_row(0, 1), _row(0, 1)+_row(0, 2), _row(1, 12)+_row(2, 99)):
        p.write_text(contents)
        with pytest.raises(ValueError):
            report.samples([p])


def test_trace_warning_is_scoped_to_one_phase(tmp_path):
    lines = []
    for phase in report.PHASES:
        lines.append("Disposable XProf " + phase)
        if phase == "grpo18":
            lines.append("Hit maximum event limit of 1000000, truncating trace")
        folder = tmp_path/"profile"/"profiles"/(phase+"-abc")
        folder.mkdir(parents=True)
        metrics = {k:1.0 for k in ("xprof/duty_cycle_pct", "xprof/peak_hbm_gib", "xprof/hbm_bw_gibs",
                                  "xprof/roofline_efficiency_pct", "perf/mean_step_ms")}
        receipt = dict(phase=phase, run_id="abc", rank=0, disposable=True, xprof=True, warmup_steps=3,
                       active_steps=5, pngs=report.CHARTS, artifact_id="art", metrics=metrics)
        (folder/"receipt.json").write_text(json.dumps(receipt))
    (tmp_path/"profile-check.log").write_text("\n".join(lines))
    assert [item["warnings"] for _, item in report.profile_rows(tmp_path)] == [0, 0, 1, 0]
    (tmp_path/"profile-warnings.json").write_text(json.dumps({"grpo18-abc": {"count": 0}}))
    with pytest.raises(ValueError, match="inventory"):
        list(report.profile_rows(tmp_path))


def test_validation_legends_clear_curves_and_headings():
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    rows = [
        dict(epoch=i, policy="dense" if i <= 15 else "native", top1_pct=80.0, top5_pct=95.0,
             disjoint_top1_pct=81.0, disjoint_top5_pct=95.1, ce=0.7, mean_k=200, sparsity_pct=85)
        for i in range(36)
    ]
    page = report.validation({"validation": rows, "probe": None})
    canvas = FigureCanvasAgg(page.fig)
    canvas.draw()
    renderer = canvas.get_renderer()
    for ax in page.fig.axes:
        legend = ax.get_legend().get_window_extent(renderer)
        assert legend.y0 > ax.get_window_extent(renderer).y1
        assert page.fig.bbox.contains(legend.x1, legend.y1)
        assert all(not legend.overlaps(t.get_window_extent(renderer)) for t in page.fig.texts)
