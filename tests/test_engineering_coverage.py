"""Check projected area with an independent floating-point reference."""
from math import isclose

import pytest

from tools.audit_engineering_coverage import Frame, distinct, probe, summary, valid_sites


def test_duplicate_referents():
    ref = {"ann_id": 1, "box": [1.25, 1.5, 3, 3]}
    assert distinct({"expressions":[ref,ref]}) == {1:ref["box"]}
    with pytest.raises(ValueError):
        distinct({"expressions":[ref,dict(ref, box=[1,1,3,3])]})


def test_fractional_overlap_and_letterbox():
    frame = Frame(640, 480)
    left, top, right, bottom = box = (15.7, 0.25, 184.6, 203.35)
    w, h, dx, dy = frame.layout
    eligible = sorted(valid_sites(frame))
    core = eligible[::10][:68]
    remaining = sorted(set(eligible)-set(core))
    row, choice = probe(frame, box, core, remaining[:4], remaining[4:8])

    def overlap(i):
        y,x = divmod(i,37)
        a,b = (14*x-dx)*640/w, (14*y-dy)*480/h
        width = max(0,min(right,a+14*640/w)-max(left,a))
        height = max(0,min(bottom,b+14*480/h)-max(top,b))
        return width*height/((right-left)*(bottom-top))

    assert isclose(row["core"], sum(map(overlap,core)))
    assert isclose(row["oracle_gain"], sum(sorted(map(overlap,remaining))[-4:]))
    assert len(set(choice))==4 and set(choice).issubset(remaining)
    assert row["unreachable"] > 0
    with pytest.raises(ValueError):
        probe(frame, box, core, [remaining[0]]*4, remaining[4:8])


def test_shortfall_and_equal_photo():
    frame = Frame(518,518)
    args = (range(68),range(68,72),range(72,76))
    inside, _ = probe(frame, [1,1,2,2], *args)
    outside, _ = probe(frame, [420,420,518,518], *args)
    stats = summary([[inside, inside], [outside]])
    assert inside["saturated"] and inside["shortfall"] and not outside["shortfall"]
    assert stats["object_mean"]["shortfall"] == 2/3
    assert stats["photo_mean"]["shortfall"] == .5


def test_only_total_metrics_disclosed():
    from tools.audit_engineering_coverage import public_summary
    example,_ = probe(Frame(518,518),[1,1,3,4],range(68),range(68,72),range(72,76))
    cells = public_summary({"all":[[example],[example]], "small_projected":[[example]],
                            "larger_projected":[[example]]})
    for k in ("small","larger","small_projected","larger_projected"):
        assert cells[k].keys()=={"photos","targets"}
    assert cells["all"]["targets"] == 2 and cells["small_projected"]["targets"] == 1


def test_padding_only_and_raster_ties():
    f = Frame(518,401)
    sites = sorted(valid_sites(f))
    unsupported, _ = probe(f,[0,0,4,1],sites[:68],sites[68:72],sites[72:76])
    assert unsupported["no_overlap"] and not unsupported["saturated"] and unsupported["shortfall"]
    f = Frame(518,518)
    sites = sorted(valid_sites(f))
    _, choice = probe(f,[.125,.125,84.25,84.25],sites[-68:],sites[:4],sites[4:8])
    assert choice==(38,39,40,41)


def test_support_boundary_saturation():
    frame=Frame(518,518)
    # 71 is prime and cannot form a rectangular site grid bounded by 37 per axis.
    for cols,rows in ((10,7),(9,8)):
        sites=sorted(y*37+x for y in range(rows) for x in range(cols))
        core=sites[:68]
        extra=sorted(set(valid_sites(frame))-set(core))
        row,_=probe(frame,[0,0,14*cols,14*rows],core,extra[:4],extra[4:8])
        assert row["available"]==rows*cols-68
        assert row["independent_support"]==(rows*cols>=72)
        assert row["shortfall"]==(rows*cols<72)


def test_enumerated_control_mean():
    from itertools import combinations
    from statistics import fmean
    frame=Frame(518,41)
    sites=sorted(valid_sites(frame))
    assert len(sites)==74
    results=[probe(frame,[480,16,518,33],sites[:68],sites[-4:],choice)[0]
             for choice in combinations(sites[68:],4)]
    assert len(results)==15
    assert fmean(r["random_gain"] for r in results)==pytest.approx(results[0]["expected_random"])
