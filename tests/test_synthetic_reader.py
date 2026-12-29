"""Small CPU-only Issue #80 controls. No panel, model, file or network inputs."""

from dataclasses import fields, replace
import json

import pytest

from textaware import synthetic_reader as sr
from textaware.refcoco import Frame
from textaware.refcoco_menu import valid_sites
from tools import synthetic_reader as cli


@pytest.fixture(scope="module")
def panel():
    return sr._panel(42)


@pytest.fixture(scope="module")
def report():
    return sr.exercise(draws=256)


def test_decisions_are_four_strict_bounds_and_never_release(report):
    cli._check(report)
    controls = report["controls"]
    assert [controls[c]["positive_bounds"] for c in sr.CONTROLS] == [4, 0, 3]
    assert report["released"] is False and report["attribution_withheld"] is True
    assert not report["leakage_cleared"] and report["r4_is_diagnostic"]
    for reader in sr.READERS:
        null = controls["prefix_only"]["readers"][reader]
        assert null["cells"]["RR"]["accuracy"] > null["cells"]["DD"]["accuracy"]
        assert null["primary"]["patch_recipient_prefix"]["lower95"] == 0
        assert null["donor_diagnostics"]["interaction"]["mean"] == 0
    b43 = controls["positive"]["readers"]["B43"]
    assert b43["r4_diagnostic"]["attenuation"]["lower95"] == 0
    assert b43["r4_diagnostic"]["inconclusive"]
    failure = controls["one_failure"]["readers"]["B43"]["primary"]["targeted_minus_random"]
    assert failure["mean"] > 0 and failure["lower95"] == 0 and failure["positive"] is False


def test_statistics_use_complete_units_and_correct_factorial_sign(report):
    assert sr._units([1, 0, -1, 1]*4, donor=False) == [.5, 0]*4
    assert sr._units([1, 0, -1, 1]*4, donor=True) == [.25]*4
    b = report["controls"]["positive"]["readers"]["B42"]
    assert b["primary"]["patch_recipient_prefix"]["n"] == 4
    assert b["primary"]["targeted_minus_random"]["n"] == 8
    assert b["donor_diagnostics"]["equal_letterbox"]["n"] == 3
    assert b["donor_diagnostics"]["interaction"]["mean"] == (12-3-6+0)/16
    assert b["primary"]["patch_recipient_prefix"]["mean"] == 9/16
    assert b["primary"]["targeted_minus_random"]["mean"] == 8/16
    assert b["cells"]["RR"]["margin_nats"] == (12-4*2)/16
    assert b["cells"]["targeted"]["coverage"] > b["cells"]["random"]["coverage"]
    assert all(c["n"] == 16 for c in b["cells"].values())
    assert b["cells"]["DD"]["invalid"] == 4 and b["cells"]["DD"]["accuracy"] == 0


def test_geometry_shortfalls_and_storage_orientation(panel, report):
    g = report["geometry"]
    assert (g["saturated"], g["no_eligible_overlap"], g["shortfall_cases"]) == (1, 1, 3)
    assert g["exclusions"] == 0 and g["zero_gain_fillers"] == 11
    assert panel[0].extra.saturated and panel[2].extra.shortfall == 3
    assert panel[14].extra.no_overlap and not panel[14].extra.saturated
    assert g["stored_axis_swaps"] == 3
    assert panel[4].frame.layout == (518, 378, 0, 70)
    assert panel[8].frame.layout == (378, 518, 70, 0)
    assert panel[14].frame.layout == (518, 380, 0, 69)


def test_scaled_equal_overlap_uses_raster_tie():
    frame = Frame(740, 740)
    box = (9, 200, 91, 220)
    areas, total = sr._overlaps(frame, box)
    assert areas[370] == areas[374] and sum(areas.values()) == total
    chosen = sr.additions(frame, tuple(range(68)), box, photo=0, seed=42)
    assert chosen.targeted == (370, 371, 372, 373)
    # A genuine subpixel advantage must still win.
    wider = sr.additions(frame, tuple(range(68)), (9, 200, 91.0000001, 220), photo=0, seed=42)
    assert wider.targeted == (371, 372, 373, 374)


def test_raster_ties_overlap_area_and_uniform_pool():
    frame = Frame(518, 518)
    core = tuple(range(68))
    def layout(box, seed=42):
        return sr.additions(frame, core, box, photo=0, seed=seed)
    a = layout((0, 28, 84, 42))
    assert a.targeted == (74, 75, 76, 77)
    # ID 74 only overlaps by one column. Raster order resolves the remaining tie.
    assert layout((13, 28, 84, 42)).targeted == (75, 76, 77, 78)
    assert layout((0, 0, 14, 14)).targeted == (68, 69, 70, 71)
    assert layout((0, 0, 14, 14)).random == a.random
    assert layout((0, 28, 84, 42), 43).random != a.random
    # A randomly drawn site remains eligible even if also targeted.
    y, x = divmod(a.random[0], 37)
    assert a.random[0] in layout((14*x, 14*y, 14*x+14, 14*y+14)).targeted


def test_donor_eligibility_is_observed_without_filtering(panel, report):
    counts = [len(set(q.fixed).intersection(valid_sites(panel[2*(q.photo ^ 1)].frame)))
              for q in panel[::2]]
    assert counts == [72, 72, 72, 72, 72, 72, 59, 72]
    assert report["geometry"]["donor_eligible_sites_by_direction"] == counts
    assert report["geometry"]["zero_eligible_directions"] == 0
    for control in report["controls"].values():
        for reader in control["readers"].values():
            assert reader["primary"]["patch_recipient_prefix"]["n"] == 4
            assert reader["donor_diagnostics"]["equal_letterbox"]["n"] == 3


def test_prompts_are_unique_and_bound_across_conditions(panel):
    assert len({q.expression.casefold().strip() for q in panel}) == 16
    for q in panel:
        assert all(v.expression == q.expression for v in sr._inputs(q).values())
        assert not any(c.isdigit() for c in q.expression)
    wrong = replace(panel[0], expression=panel[1].expression)
    with pytest.raises(ValueError, match="prompt"):
        sr._score(wrong, sr._script(wrong, "B42", "positive"))


def test_same_inputs_reuse_output_and_reject_conflicts(panel, monkeypatch):
    # Force the random draw to coincide with fixed K72, a legal collision.
    q = panel[0]
    same = sorted(set(q.fixed) - set(q.core))
    monkeypatch.setattr(sr, "_draw", lambda *args: same)
    q = replace(q, extra=replace(q.extra, random=tuple(same)))
    for reader in sr.READERS:
        for control in sr.CONTROLS:
            seen = {}
            for request in (q, *panel[1:]):
                for row in sr._script(request, reader, control).values():
                    assert seen.setdefault(row.inputs, row) == row
            rows = sr._script(q, reader, control)
            assert rows["random"] == rows["RR"]
            sr._score(q, rows)
            rows["random"] = replace(rows["random"], foil_logp=-8.)
            with pytest.raises(ValueError, match="Conflicting outputs"):
                sr._score(q, rows)


def test_recipient_sources_and_r4_are_locked(panel):
    assert {f.name for f in fields(sr.Inputs)} == {
        "expression", "marker", "prefix", "patches", "sites", "preview_sites"}
    for q in panel:
        cells = sr._inputs(q)
        assert [(cells[k].patches, cells[k].prefix) for k in sr.FACTORIAL] == [
            (q.photo, q.photo), (q.photo, q.photo ^ 1),
            (q.photo ^ 1, q.photo), (q.photo ^ 1, q.photo ^ 1)]
        assert {cells[k].sites for k in sr.FACTORIAL} == {q.fixed}
        assert len({(v.marker, v.expression) for v in cells.values()}) == 1
        for name in sr.ADDITIONS:
            h, r4 = cells[name], cells[name+"_R4"]
            assert replace(r4, preview_sites=()) == h and h.prefix == h.patches == q.photo
            assert len(set(h.sites)) == 72 and tuple(sorted(h.sites)) == h.sites
            assert set(h.sites) <= set(valid_sites(q.frame))
            assert set(r4.preview_sites) == set(h.sites) - set(q.core)
            assert len(r4.preview_sites) == 4


@pytest.mark.parametrize("fault", ["duplicate", "padding", "reversed", "boolean", "empty"])
def test_reject_invalid_cores(fault):
    f = Frame(518, 378)
    core = valid_sites(f)[:68]
    broken = {"duplicate": core[:-1]+core[-2:-1], "padding": (0,)+core[1:],
              "reversed": core[::-1], "boolean": (False,)+core[1:], "empty": ()}
    with pytest.raises(ValueError, match="ordered core"):
        sr.additions(f, broken[fault], (1, 2, 3, 4), photo=0, seed=42)


@pytest.mark.parametrize("fault", ["prefix", "patches", "sites", "expression", "marker", "preview_sites"])
def test_reject_changed_input(panel, fault):
    q = panel[0]
    rows = sr._script(q, "B42", "positive")
    r = rows["targeted_R4"]
    bad = dict(prefix=1, patches=1, sites=r.inputs.sites[::-1], expression="label",
               marker="", preview_sites=q.core[:4])
    rows["targeted_R4"] = replace(r, inputs=replace(r.inputs, **{fault: bad[fault]}))
    with pytest.raises(ValueError, match="Changed prompt"):
        sr._score(q, rows)


@pytest.mark.parametrize("box", [(0, 0, 0, 1), (False, 0, 1, 1), (1, 1, 999, 2), (0, 0, 1, float("nan"))])
def test_invalid_reference_is_a_protocol_error(box):
    with pytest.raises(ValueError, match="Invalid reference"):
        sr.additions(Frame(518, 518), tuple(range(68)), box, photo=0, seed=42)


def test_reject_incomplete_cells_corruption_and_order(panel):
    q = panel[0]
    rows = sr._script(q, "B42", "positive")
    rows["DR"] = replace(rows["DR"], foil_logp=float("nan"))
    with pytest.raises(ValueError, match="probability"):
        sr._score(q, rows)
    del rows["RR"]
    with pytest.raises(ValueError, match="cells"):
        sr._score(q, rows)
    for bad in (panel[::-1], panel[:-1], (panel[0],)+panel[:-1]):
        with pytest.raises(ValueError, match="panel order"):
            sr._reader(bad, "B42", "positive", draws=5, seed=42)
    changed = replace(panel[0], fixed=panel[0].fixed[::-1])
    with pytest.raises(ValueError, match="Image-only"):
        sr._reader((changed,)+panel[1:], "B42", "positive", draws=5, seed=42)


@pytest.mark.parametrize("fault", [
    "fixed", "core", "additions", "reversed", "exchanged", "other_seed", "shortfall",
    "frame", "swapped_labels", "overlap", "out_of_frame", "boolean",
])
def test_reject_recomputed_invalid_geometry_before_scoring(panel, fault):
    a, b = panel[:2]
    if fault == "fixed":
        a, b = (replace(q, fixed=(0,)*72) for q in (a, b))
    elif fault == "core":
        a, b = (replace(q, core=(0,)*68) for q in (a, b))
    elif fault == "frame":
        a = replace(a, frame=Frame(518, 378))
    elif fault == "swapped_labels":
        a, b = (replace(q, reference=q.foil, foil=q.reference) for q in (a, b))
    elif fault == "overlap":
        a, b = replace(a, foil=a.reference), replace(b, reference=a.reference)
    elif fault == "out_of_frame":
        a = replace(a, reference=(-1, 0, 14, 14))
    elif fault == "boolean":
        a = replace(a, core=(False,)+a.core[1:])
    else:
        extra = {"additions": replace(a.extra, targeted=(1,)*4),
                 "reversed": replace(a.extra, targeted=a.extra.targeted[::-1]),
                 "exchanged": b.extra, "other_seed": sr._panel(43)[0].extra,
                 "shortfall": replace(a.extra, shortfall=0)}[fault]
        a = replace(a, extra=extra)
    rows = sr._script(a, "B42", "positive")
    with pytest.raises(ValueError):
        sr._score(a, rows)
    with pytest.raises(ValueError):
        sr._reader((a, b, *panel[2:]), "B42", "positive", draws=5, seed=42)


@pytest.mark.parametrize("text", ["invalid", "[010,020,010,030]", "[000,000,020,020]"])
def test_invalid_box_counts_as_a_miss_with_margin(panel, text):
    q = panel[4]  # Landscape, so the last box lies entirely in padding.
    rows = sr._script(q, "B42", "positive")
    rows["RR"] = replace(rows["RR"], box_text=text)
    s = sr._score(q, rows)["RR"]
    assert not s.valid and not s.correct and s.overlap == 0 and s.margin_nats == 1


def test_iou_half_counts_and_margin_does_not_decide(panel):
    row = sr._script(panel[0], "B42", "positive")["RR"]
    half = replace(row, box_text="[000,000,010,020]")
    score = sr._decoded(Frame(999, 999), (0, 0, 20, 20), half, 0.)
    assert score.overlap == .5 and score.correct and score.margin_nats < 0


def test_cli_no_external_inputs(monkeypatch, capsys):
    for flags in ([], ["--synth"], ["--synthetic", "--panel", "none"],
                  ["--synthetic", "--release"], ["--synthetic", "--seed", "-1"]):
        with pytest.raises(SystemExit) as exc:
            cli.main(flags)
        assert exc.value.code == 2
    monkeypatch.setattr(cli, "exercise", lambda seed: sr.exercise(seed, draws=64))
    cli.main(["--synthetic", "--seed", "42", "--check"])
    output = json.loads(capsys.readouterr().out)
    assert output["source"] == "synthetic" and output["released"] is False
    assert all(output[k] == 0 for k in ("real_photos", "training_updates", "reader_calls", "provider_calls"))
    assert "box_text" not in json.dumps(output)
