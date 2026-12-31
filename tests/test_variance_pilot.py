"""Synthetic and recovery checks for the variance-only pilot. No private inputs."""

import math

import pytest
import torch

from textaware.refcoco import Frame
from textaware.refcoco_menu import valid_sites
from textaware.variance_cells import axes, check_tokens, extras, site_plan
from tools.donor_feasibility import Photo
from tools.refclef_variance_cohort import draw, disjoint, eligible_singles, validate_geometry
from tools.refclef_variance_stats import (
    READERS, band, coverage, pack_block, release_scale, summarize, upper_sd,
)
from tools.run_refclef_variance import (
    assemble, commit, commit_once, restore_summary, source_guard,
)


def test_stable_draw_and_nonreuse():
    photos = [Photo(f"g{i}", 480, 360) for i in range(12)]
    chosen = draw(photos, 4, 6)
    assert chosen == draw(photos[::-1], 4, 6)
    ids = [r.group for r in photos]
    disjoint(chosen, ids, set())
    with pytest.raises(ValueError):
        disjoint(chosen, ids, {chosen[0][0]})
    with pytest.raises(ValueError):
        disjoint(chosen + [chosen[0]], ids, set())
    with pytest.raises(ValueError):
        draw(photos, 4, 5)
    with pytest.raises(ValueError):
        draw(photos, 7, 6)


def test_intact_blocks_never_enter_candidate_set():
    photos = [dict(group_id=f"g{i}", size=[480, 360]) for i in range(6)]
    items, n = eligible_singles(photos, [1, 0, 3, 2, 5, 4], [2, 2, 2, 0, 1, 2])
    assert n == 1 and [p.group for p in items] == ["g2", "g5"]


def row(i):
    return dict(size=[480, 360], group_id=i, image_id=i, sha256=i, rgb_sha256=i,
                expressions=[dict(ann_id=j, sent_id=j, text=f"ref {j}", box=[j*5, 0, j*5+3, 5])
                             for j in range(2)])


@pytest.mark.parametrize("attr", ["group_id", "image_id", "sha256", "rgb_sha256"])
def test_identity_and_geometry_checks(attr):
    a, b = row(1), row(2)
    validate_geometry(a, b)
    with pytest.raises(ValueError):
        validate_geometry(a, {**b, attr: 1})
    with pytest.raises(ValueError):
        validate_geometry(a, {**b, "size": [480, 200]})


def test_ties_exact_overlap_saturation_and_control_identity():
    frame = Frame(518, 518)
    core, tail = site_plan(torch.zeros(1369), frame, "refclef:42")
    assert core == list(range(68)) and tail == list(range(68, 72))
    saturated, same = extras(frame, core, [0, 0, 14, 14], "refclef:42")
    point, control = extras(frame, core, [0, 28, 13, 42], "refclef:42")
    assert saturated == tail and 74 in point and control == same
    assert len(set(core + control)) == 72
    with pytest.raises(ValueError):
        extras(frame, core[:-1] + [0], [0, 28, 13, 42], "refclef:42")


def test_raster_boundary_and_padding():
    assert axes(0, 14, 518, 518, 0)[:2] == [14*518, 0]
    frame = Frame(480, 360)
    eligible = set(valid_sites(frame))
    core, tail = site_plan(torch.arange(1369, dtype=torch.float32), frame, 17)
    ref, rnd = extras(frame, core, [0, 0, 480, 360], 17)
    assert set(core + tail + ref + rnd) <= eligible
    assert max(eligible) in tail + core
    with pytest.raises(ValueError):
        axes(0, 481, 480, 518, 0)


def test_prefix_and_core_fail_closed():
    rr = dict(prefix_sha256="r", core_sha256="x", additions_sha256="q", media_sha256="m")
    dr = dict(rr, core_sha256="z", media_sha256="n")
    check_tokens(rr, dr, rr, rr, "r")
    for wrong in [rr, dict(dr, prefix_sha256="d"), dict(dr, media_sha256="m")]:
        with pytest.raises(ValueError):
            check_tokens(rr, wrong, rr, rr, "r")
    with pytest.raises(ValueError):
        check_tokens(rr, dr, dr, rr, "r")


def test_four_recipients_and_photo_units():
    data = [[True, False, True, False], [False]*4, [False, True, True, False],
            [True, False, False, True]]
    assert pack_block(data) == [1, 1, 0]
    with pytest.raises(ValueError):
        pack_block(data[:-1])
    with pytest.raises(ValueError):
        pack_block([[0]*4]*4)


def test_release_is_direction_invariant():
    data = {t: [[(i%5)-2, i%3-1, (i+1)%3-1] for i in range(200)] for t in READERS}
    flipped = {t: [[-c for c in r] for r in rows] for t, rows in data.items()}
    assert summarize(data) == summarize(flipped)
    assert not summarize(data)["design_floor_reached"]
    assert set(summarize(data)["scales"]["42-B"]["content"]) == {
        "sd_band_pp", "upper_pp", "planning_power"}
    with pytest.raises(ValueError):
        summarize({"42-B": data["42-B"]})


def test_no_unique_magnitude_or_sparse_release():
    assert release_scale([0]*400, 50) == dict(sd_band_pp=None, upper_pp=100)
    assert release_scale([1]*9 + [0]*191, 25)["sd_band_pp"] is None
    assert release_scale([2]*400, 50)["sd_band_pp"] is None
    assert band(200, 0, 0, 25) == (0, 2)
    with pytest.raises(ValueError):
        release_scale([5]*200, 25)


def test_bound_and_coverage():
    assert math.isclose(upper_sd(0), 100*math.sqrt(1-.0125**(1/200)))
    assert upper_sd(1.) == 100.
    limits = [upper_sd(k/100) for k in range(101)]
    assert sorted(limits) == limits
    outcomes = coverage()["synthetic"]
    assert len(outcomes) == 48
    assert min(z["bounded"] for z in outcomes) >= .9875
    assert min(z["gaussian"] for z in outcomes) < .7


@pytest.mark.parametrize("lo,hi", [(0., 14.), (17., 110), (0, 480.), (479., 480.)])
def test_integral_native_float_is_lossless(lo, hi):
    assert axes(lo, hi, 480, 518, 0) == axes(int(lo), int(hi), 480, 518, 0)


@pytest.mark.parametrize("bad", [False, -.5, .25, float("inf"), float("nan"), "4"])
def test_reject_unusable_extents(bad):
    with pytest.raises(ValueError):
        axes(bad, 14., 480, 518, 0)


def test_assembly_requires_all_reciprocal_blocks_on_correct_rank():
    blocks = {r: {i: [i, 0, 0] for i in range(r, 200, 4)} for r in range(4)}
    assert [x[0] for x in assemble(blocks)] == list(range(200))
    broken = dict(blocks)
    broken.pop(2)
    with pytest.raises(ValueError):
        assemble(broken)
    blocks[0][1] = blocks[1][1]
    with pytest.raises(ValueError):
        assemble(blocks)


def test_reject_uncommitted_or_conflicting_reader(tmp_path):
    path = tmp_path/"reader.json"
    with pytest.raises(FileNotFoundError):
        restore_summary(path, "a")
    s = {"content": dict(upper_pp=20, sd_band_pp=[8, 10]),
         "additions": dict(upper_pp=24, sd_band_pp=[12, 14])}
    data = dict(registration="a", scales=s, layouts="l", integrity=commit(["a", s, "l"]))
    commit_once(path, data)
    commit_once(path, data)
    assert restore_summary(path, "a") == data
    with pytest.raises(ValueError):
        restore_summary(path, "b")
    with pytest.raises(ValueError):
        commit_once(path, {**data, "scales": True})
    with pytest.raises(ValueError):
        source_guard("-"*40)


def test_physical_pixels_prefix_and_order():
    from textaware.variance_cells import verify_physical
    src = torch.arange(1369*6).reshape(1,1369,6)
    ids = list(range(72))
    p = torch.ones((1, 5, 6), dtype=src.dtype)
    tok = torch.cat((p, src[:, :72]), dim=1)
    verify_physical(tok, p, src, ids)
    for prefix, dense, sites in ((p+1, src, ids), (p, src+2, ids), (p, src, ids[::-1])):
        with pytest.raises(ValueError):
            verify_physical(tok, prefix, dense, sites)


def test_smallest_disclosable_inputs_are_conservative():
    assert release_scale([1]*10+[0]*190, 25)["upper_pp"] == 18
    assert release_scale([1]*10+[0]*390, 50)["upper_pp"] == 20


def test_readback_with_unsuppressed_tuple_bands(tmp_path):
    from tools.refclef_variance_stats import reader_scales, combine
    from tools.refclef_variance_cohort import canonical
    raw = reader_scales([[(-1)**i, 1, -1] for i in range(200)])
    assert all(isinstance(x["sd_band_pp"], tuple) for x in raw.values())
    before = dict(registration="r", scales=raw, layouts="s", integrity=commit(["r", raw, "s"]))
    path = tmp_path/"validated.json"
    commit_once(path, before)
    after = restore_summary(path, "r")
    assert canonical(before) == canonical(after)
    assert combine({t: raw for t in READERS}) == combine({t: after["scales"] for t in READERS})


@pytest.mark.parametrize("change", [{"mean": 0}, {"upper_pp": 17}, {"upper_pp": True},
                                   {"sd_band_pp": [0, 4]}, {"sd_band_pp": [20, 23]}])
def test_reject_unknown_or_overprecise_fields(change):
    from tools.refclef_variance_stats import checked_scales
    safe = {"sd_band_pp": [12, 14], "upper_pp": 20}
    with pytest.raises(ValueError):
        checked_scales({"content": safe, "additions": {**safe, **change}})


def test_technical_readback_cannot_inject_outputs(tmp_path):
    from tools.refclef_variance_stats import reader_scales
    raw = reader_scales([[(-1)**i, 1, -1] for i in range(200)])
    raw["content"]["effect"] = 0
    record = dict(registration="r", scales=raw, layouts="s", integrity=commit(["r",raw,"s"]))
    path = tmp_path/"invalid.json"
    commit_once(path, record)
    with pytest.raises(ValueError):
        restore_summary(path, "r")


def test_separate_aggregate_readback(tmp_path):
    import json
    from tools.audit_variance_output import verified_summaries, technical_check
    from tools.refclef_variance_stats import reader_scales
    pin = {tag: commit(tag) for tag in READERS}
    marker = commit("both")
    for tag in READERS:
        s = reader_scales([[(-1)**i, 1, -1] for i in range(200)])
        p = tmp_path/(tag+"-validated.json")
        commit_once(p, dict(registration=pin[tag], scales=s, layouts=marker,
                            integrity=commit([pin[tag], s, marker])))
    assert not verified_summaries(tmp_path, pin)["training"]
    with pytest.raises(ValueError):
        verified_summaries(tmp_path, {tag: commit("wrong") for tag in READERS})
    lines = [json.dumps(dict(rank=r, reader=t, blocks=k, elapsed=10.1))
             for r in range(4) for t in READERS for k in range(1,51)]
    assert technical_check("".join(lines)) == 400
    with pytest.raises(ValueError):
        technical_check("".join(lines[:-1]+lines[:1]))


def test_coordinated_resume_fails_closed(tmp_path):
    from contextlib import contextmanager
    from types import SimpleNamespace

    from tools.refclef_variance_stats import reader_scales
    from tools.run_refclef_variance import coordinated_restore

    calls = []

    @contextmanager
    def together(device, stage):
        calls.append(("begin", stage))
        try:
            yield
        except Exception:
            calls.append(("failure", stage))
            raise

    ctx = SimpleNamespace(device="cpu")
    driver = SimpleNamespace(_together=together, _consensus=lambda value, _: calls.append(value))
    path = tmp_path / "summary.json"
    assert coordinated_restore(path, "r", False, ctx, driver) is None
    assert calls[-1] == [False, False]
    path.write_text("truncated")
    with pytest.raises(ValueError):
        coordinated_restore(path, "r", True, ctx, driver)
    assert calls[-1] == ("failure", "summary restore")
    path.unlink()
    raw = reader_scales([[(-1)**i, 1, -1] for i in range(200)])
    record = dict(registration="r", scales=raw, layouts="s", integrity=commit(["r", raw, "s"]))
    commit_once(path, record)
    with pytest.raises(ValueError, match="explicit resume"):
        coordinated_restore(path, "r", False, ctx, driver)
    result = coordinated_restore(path, "r", True, ctx, driver)
    assert calls[-1] == commit(result)
    assert result == restore_summary(path, "r")
