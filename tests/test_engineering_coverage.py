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
