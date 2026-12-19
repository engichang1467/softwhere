from copy import deepcopy
from io import BytesIO

from matplotlib.backends.backend_agg import FigureCanvasAgg
import numpy as np
import pytest

from tools.imagenet_pair_plot42 import pair_page
from tools.imagenet_pair_stats42 import paired


@pytest.fixture
def comparisons():
    # Different signs for top-1 and top-5, with some dense-only hits on training duplicates.
    cases = np.array([[1, 1, 1, 1], [0, 1, 1, 1], [1, 1, 0, 1], [0, 1, 0, 1],
                      [0, 0, 0, 1], [0, 1, 0, 0], [0, 0, 0, 0]], dtype=bool)
    hits = np.repeat(cases, [34_000, 4000, 3580, 2420, 1650, 1680, 2670], axis=0)
    overlap = np.zeros(50_000, dtype=bool)
    overlap[:649] = True
    overlap[45_800:45_950] = True
    return paired(hits[:, :2], hits[:, 2:], overlap)


def test_plots_supplied_paired_estimates_and_both_interval_families(comparisons):
    original = deepcopy(comparisons)
    page = pair_page(comparisons)
    assert comparisons == original
    ax, = page.fig.axes
    assert ax.get_xlim()[0] < 0 < ax.get_xlim()[1]
    assert ax.yaxis_inverted()
    rows = [comparisons[s][m] for m in ("top1", "top5") for s in ("official", "disjoint")]
    for i, row in enumerate(rows):
        intervals = [line for line in ax.lines if np.all(line.get_ydata() == i)]
        assert [list(line.get_xdata()) for line in intervals] == [
            [row["adj_low_pp"], row["adj_high_pp"]], [row["low_pp"], row["high_pp"]], [row["delta_pp"]]]
    labels = [t.get_text() for t in page.fig.texts]
    for text in ("+0.840", "−0.060", "50,000", "49,201", "75.160", "76.000",
                 "4,000", "3,580", "34,000", "8,420", "1,530"):
        assert text in labels
    assert all(term in " ".join(labels) for term in
               ("799", "20,000", "2.5 and 97.5", "Bonferroni", "0.625 and 99.375", "GRPO alone"))


def test_interpolated_bounds_keep_sign_and_distinguish_touching_zero(comparisons):
    # With 20,000 resamples the two lower percentiles interpolate different
    # fractions of a 0.002 pp image, both below three displayed decimals.
    comparisons["official"]["top1"].update(low_pp=.00005, adj_low_pp=0.)
    comparisons["official"]["top5"].update(high_pp=0., adj_high_pp=.0000125)
    comparisons["disjoint"]["top1"].update(low_pp=.00005, adj_low_pp=-.0000125)
    comparisons["disjoint"]["top5"].update(low_pp=-.00005)
    page = pair_page(comparisons)
    labels = [t.get_text() for t in page.fig.texts]
    intervals = [text for text in labels if text.startswith("[")]
    assert intervals[0].startswith("[+5e−05, ") and intervals[1].startswith("[0.000, ")
    assert intervals[3].startswith("[−1.25e−05, ")
    assert intervals[4].endswith(", 0.000]") and intervals[5].endswith(", +1.25e−05]")
    assert intervals[6].startswith("[−5e−05, ")
    assert not any("−0.000" in text or "+0.000" in text for text in intervals)
    assert any("touches or crosses" in text for text in labels)


@pytest.mark.parametrize("difference", [0, -1, 1])
def test_zero_width_intervals_stay_legible_and_leave_footer_clear(difference):
    dense = np.full((50_000, 2), difference <= 0, dtype=bool)
    final = np.full_like(dense, difference >= 0)
    page = pair_page(paired(dense, final, np.arange(len(dense)) < 799))
    left, right = page.fig.axes[0].get_xlim()
    assert left < 0 < right and left < difference * 100 < right
    assert all(t.get_position()[1] > .06 for t in page.fig.texts)
    page.footer(6, 6, "ImageNet-1K   /   COMPLETE   /   Synthetic layout check   /   Experiment 2")
    canvas = FigureCanvasAgg(page.fig)
    canvas.draw()
    boxes = [t.get_window_extent(canvas.get_renderer()) for t in page.fig.texts]
    for i, box in enumerate(boxes):
        assert box.y0 > 0
        assert 0 <= box.x0 < box.x1 <= page.fig.bbox.width
        assert not any(box.overlaps(other) for other in boxes[:i])
    output = BytesIO()
    page.fig.savefig(output, format="pdf")
    assert output.getvalue().startswith(b"%PDF")


@pytest.mark.parametrize("field,value", [("gained", 0), ("gained", 4000.), ("n", 50_000), ("delta_pp", 0),
                                         ("adj_low_pp", 10), ("high_pp", float("nan"))])
def test_reject_inconsistent_published_aggregates(comparisons, field, value):
    comparisons["disjoint"]["top1"][field] = value
    with pytest.raises(ValueError, match="paired"):
        pair_page(comparisons)
