"""Synthetic layout and guard tests. No model, dataset or tracking service."""
import numpy as np
import pytest

from tools import plot_refcoco_decoder as p

pytest.importorskip("matplotlib").use("Agg")
from matplotlib import pyplot as plt


def scores():
    cells = {}
    for i, key in enumerate(p.TAGS):
        cell = dict(recipient_counts={}, conditions={}, accuracy_pct={})
        for k in p.CONDITIONS:
            hist = list(range(24))
            cell["conditions"][k] = dict(first_differing_token=hist, balanced_changes_within_photo=1)
            cell["recipient_counts"][k] = dict(recipients=10136, tokens_changed=sum(hist), correct_changed=5,
                                                box_changed=20, invalid_changed=1, iou_changed=7, gained=3, lost=2,
                                                eos_changed=4, at_limit_changed=1)
            for d in ("scalar","fixed"):
                cell["accuracy_pct"][d+"_"+k] = i+1
        for name in ("scalar_ms", "fixed_ms", "interaction"):
            cell[name] = dict(estimate=0,lo95=-1,hi95=1,adj_lo=-1.5,adj_hi=1.5)
        cells[key] = cell
    return dict(cells=cells, photos=1538, draws=20000, verification={"paired_judgments":81088},
                primary=dict(by_fit={t:"inconclusive" for t in p.TAGS}),
                sensitivity=dict(status="inconclusive"), max_simultaneous_bound_pp=1.5)


def test_score_figures_and_partial_run():
    report = scores()
    assert [name for name, _ in p._scores(report)] == [
        "04-selection", "05-equivalence", "06-disagreement", "07-first-position"]
    plt.close("all")
    report["cells"]["43-D"]["recipient_counts"]["swapped"]["tokens_changed"] += 1
    with pytest.raises(ValueError, match="census"):
        list(p._scores(report))


def profiles():
    data = dict(captures=8,ranks=32,warmup=3,active=5,profiles={})
    for t in p.TAGS:
        data["profiles"][t] = {}
        for d, n in (("scalar",1), ("fixed",128)):
            ranks = [dict(rank=i, memory=None, roofline=None, mxu_utilization_pct=None, duty_cycle_pct=None,
                          roofline_efficiency_pct=None) for i in range(4)]
            data["profiles"][t][d] = dict(fit=t,decoder=d,recipients_per_step=n,ranks=ranks,
                                           marker_range_ms=None,median_marker_ms=None)
    return data


def test_missing_counters_no_fake_zeros():
    figs = list(p._profiles(profiles()))
    assert len(figs)==3
    assert not any(ax.lines for ax in figs[1][1].axes)
    assert all("unavailable" in ax.texts[0].get_text() for ax in figs[1][1].axes)
    plt.close("all")


def telemetry(full):
    tags = p.TAGS if full else p.TAGS[2:]
    points = [[i,[[16+j,1,80] for j in range(4)]] for i in range(500)]
    ranks = [dict(rank=i,max_hbm_pct=16+i,median_duty_pct=80,median_mxu_pct=1) for i in range(4)]
    return dict(seconds=500,paired_judgments=81088 if full else 20272, paired_per_s=2.,
                fits={t:dict(start_s=i*500/len(tags),end_s=(i+1)*500/len(tags)) for i,t in enumerate(tags)},
                overall=dict(longest_gap_s=1,polls=500,ranks=ranks), samples=points)


@pytest.mark.parametrize("full", (True,False))
def test_telemetry_clock(full):
    sample = telemetry(full)
    name, fig = next(p._telemetry(sample))
    assert name == ("12-full-polls" if full else "13-donor-polls")
    assert np.all(np.diff(fig.axes[0].lines[0].get_xdata()) > 0)
    plt.close("all")
    sample["samples"].reverse()
    with pytest.raises(ValueError, match="timeline"):
        list(p._telemetry(sample))


def test_mixed_parents():
    items = dict(scores={"verification":{"seal_sha256":"a","registration_sha256":"r"}},
                 frontier={"replay_sha256":"a"}, visual={"replay_sha256":"a","registration_sha256":"d"},
                 profiles={"replay_sha256":"a"}, history={"primary_seal":"a"},
                 systems={"registration":"r"})
    items["donor-systems"] = {"registration":"d"}
    p._sources(items)
    for key,field in (("systems","registration"),("donor-systems","registration"),
                      ("history","primary_seal"),("visual","replay_sha256"),
                      ("profiles","replay_sha256"),("frontier","replay_sha256")):
        with pytest.raises(ValueError):
            p._sources({**items, key:{**items[key],field:"other"}})


def test_geometry_witness_groups_and_masked_denominator():
    def group(n):
        tests = {key: dict(checked=n, nonzero=n, flips=0) for key in
                 ("repeat", "pad_content", "unpadded_width", "padded_width", "companions", "row_rotation")}
        tests["pad_content"] = dict(checked=0, nonzero=0, flips=0)
        return {"diverged": n, "geometry": tests}

    data = {k: {"registered": group(3), "exploratory": group(1)} for k in p.TAGS}
    rows = p._geometry_rows(data)
    assert rows[0][1:] == [12, 12, 0, 4, 4, 0]
    assert rows[1][1:] == [0]*6
    data[p.TAGS[0]]["exploratory"]["geometry"]["repeat"]["flips"] = 2
    with pytest.raises(ValueError, match="Inconsistent geometry counts"):
        p._geometry_rows(data)


def test_launch_display_fallback_cannot_be_mistaken_for_allocator():
    data = profiles()
    for cell in data["profiles"].values():
        for obs in cell.values():
            obs["monitor"] = dict(polls=2, seconds=4, hbm_pct=[[1, 4, 6, 9, 8], [3, 11, 12, 13, 14]])
    figs = list(p._profiles(data))
    name, fig = figs[1]
    assert name == "15-occupancy" and len(fig.axes) == 8
    assert all(len(ax.lines) == 4 for ax in fig.axes)
    assert "14.0%" in fig.axes[0].texts[0].get_text()
    assert "unavailable" in fig.texts[4].get_text()
    plt.close("all")
    data["profiles"]["42-C"]["scalar"]["monitor"]["hbm_pct"][1][0] = 0
    with pytest.raises(ValueError, match="Invalid chart samples"):
        list(p._profiles(data))
    plt.close("all")
