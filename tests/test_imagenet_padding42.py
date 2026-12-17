import json
from io import BytesIO

from matplotlib.backends.backend_agg import FigureCanvasAgg
import pytest

from tools.imagenet_padding42 import padding_page
from tools.imagenet_summary42 import _STAGES


def _window(k, capacity, seconds, grid=6, images=12_800):
    return {"train/phase": f"grpo{grid}", "train/grid": grid, "train/keep": k,
            "train/capacity": capacity, "train/window_images": images, "timing/window_seconds": seconds}


def _stage(grid, values):
    start = _STAGES[f"grpo{grid}"][0]
    journal = {start: {}}
    for i, (k, capacity, seconds) in enumerate(values, 1):
        journal[start + 100 * i] = _window(k, capacity, seconds, grid)
    return journal


def test_needs_two_complete_windows_in_one_stage():
    assert padding_page({}) == (None, {})
    one = [(100, 512, 80)]
    assert padding_page(_stage(6, one) | _stage(18, one)) == (None, {})


def test_only_adjacent_full_windows_with_one_grid_and_no_masked_tail():
    journal = {
        150000: {}, 150100: {"train/phase": "dense", "train/window_images": 12_800},
        150200: _window(100, 512, 100),  # Spans the dense boundary at 150150.
        150250: _window(100, 512, 100),  # Short despite the reported count.
        150350: _window(101, 512, 95),
        150450: _window(102, 512, 100, images=12_799),
        150550: _window(103, 768, 110),
        150750: _window(104, 768, 120),  # Missing preceding window.
        160100: {}, 160200: _window(105, 768, 120),  # Crosses the masked end of epoch 16.
        216800: {}, 216900: _window(106, 768, 120, 18),  # Crosses the grid change.
        217000: _window(107, 768, 125, 18) | {"train/grid": 6},
    }
    page, summary = padding_page(dict(reversed(journal.items())))
    assert list(summary) == ["grpo6"]
    assert summary["grpo6"]["windows"] == 2
    left, right = page.fig.axes
    assert left.collections[0].get_offsets().tolist() == [[101, 950], [103, 1100]]
    assert right.collections[0].get_offsets().tolist() == [[512, 950], [768, 1100]]
    assert left.get_ylim() == right.get_ylim()


def test_spearman_uses_average_ranks_for_ties_and_separate_stages():
    stage6 = _stage(6, [(10, 512, 90), (20, 500, 100), (20, 400, 110), (30, 300, 140)])
    stage18 = _stage(18, [(30, 500, 70), (20, 600, 90), (10, 650, 130)])
    stage37 = _stage(37, [(20, 512, 110)])
    page, summary = padding_page(stage37 | stage18 | stage6)
    assert list(summary) == ["grpo6", "grpo18", "grpo37"]
    assert summary["grpo6"] == pytest.approx(dict(windows=4, median_k=20, median_capacity=450,
                                                  median_ms=1050, rho_selected=.948683298, rho_padded=-1))
    assert summary["grpo18"]["rho_selected"] == pytest.approx(-1)
    assert summary["grpo18"]["rho_padded"] == pytest.approx(1)
    assert summary["grpo37"]["rho_selected"] is None
    assert [len(ax.collections) for ax in page.fig.axes] == [3, 3]


def test_constant_counts_or_time_produce_json_nulls_and_printable_dashes():
    stage6 = _stage(6, [(100, 512, 90), (100, 512, 110)])
    stage18 = _stage(18, [(110, 512, 100), (130, 700, 100)])
    page, summary = padding_page(stage6 | stage18)
    assert json.dumps(summary, allow_nan=False).count("null") == 4
    assert [t.get_text() for t in page.fig.texts].count("—") == 4


@pytest.mark.parametrize("grids", [(6,), (6, 18), (6, 18, 37)])
def test_partial_and_complete_pages_fit_with_report_footer(grids):
    journal = {}
    for grid in grids:
        journal.update(_stage(grid, [(138, 256, 60), (310, 1350, 133), (1304, 1369, 139)]))
    page, summary = padding_page(journal)
    assert list(summary) == [f"grpo{g}" for g in grids]
    complete = len(grids) == 3
    status, n = ("COMPLETE", 6) if complete else ("PARTIAL", 5)
    page.footer(5, n, f"ImageNet-1K   /   {status}   /   Synthetic layout check   /   Experiment 2")
    canvas = FigureCanvasAgg(page.fig)
    canvas.draw()
    renderer = canvas.get_renderer()
    items = [*page.fig.legends, *page.fig.texts]
    boxes = [item.get_window_extent(renderer) for item in items]
    boxes.extend(ax.get_tightbbox(renderer) for ax in page.fig.axes)
    for i, box in enumerate(boxes):
        assert 0 <= box.x0 < box.x1 <= page.fig.bbox.width
        assert 0 <= box.y0 < box.y1 <= page.fig.bbox.height
        assert not any(box.overlaps(other) for other in boxes[:i])


def test_wide_selected_range_renders_with_distinct_ticks_and_no_footer():
    page, _ = padding_page(_stage(6, [(228, 600, 69), (330, 1350, 133), (1304, 1369, 139)]))
    canvas = FigureCanvasAgg(page.fig)
    canvas.draw()
    ax = page.fig.axes[0]
    assert ax.get_xscale() == "log" and "log scale" in ax.get_xlabel()
    low, high = ax.get_xlim()
    boxes = [t.get_window_extent(canvas.get_renderer()) for t in ax.get_xticklabels()
             if low <= t.get_position()[0] <= high]
    assert len(boxes) >= 3
    assert all(a.x1 < b.x0 for a, b in zip(boxes, boxes[1:]))
    assert all(t.get_position()[1] > .06 for t in page.fig.texts)
    buf = BytesIO()
    page.fig.savefig(buf, format="pdf")
    assert buf.getvalue().startswith(b"%PDF")
