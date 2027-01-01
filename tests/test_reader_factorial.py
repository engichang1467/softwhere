from copy import deepcopy

import pytest

from textaware.reader_factorial import check_cross, contrasts, coverage
from textaware.refcoco import Frame
from textaware.variance_cells import extras
from tools.probe_reader_factorial import patterns


def witnesses():
    return {xy:dict(prefix_sha256=xy[1],core_sha256=xy[0],additions_sha256=xy[0])
            for xy in ("RR","RD","DR","DD")}


@pytest.mark.parametrize("field", ["prefix_sha256","core_sha256","additions_sha256"])
@pytest.mark.parametrize("key", ["RR","DR","RD","DD"])
def test_four_cells_bind_source_and_prefix(key, field):
    table = witnesses()
    check_cross(table, "R", "D")
    table[key][field] = "other"
    with pytest.raises(ValueError):
        check_cross(table,"R","D")


def test_collisions_do_not_identify_a_factor():
    table = witnesses()
    with pytest.raises(ValueError):
        check_cross(table,"R","R")
    for name in ("DR","DD"):
        table[name] = deepcopy(table["R"+name[-1]])
    with pytest.raises(ValueError):
        check_cross(table,"R","D")


def test_fixed_prefix_estimand_and_interaction():
    out = contrasts(dict(RR=.75,DR=.25,RD=.625,DD=.5))
    assert out == dict(patches=.5,prefix=.125,interaction=.375)
    assert contrasts(dict(RR=1.,DR=1.,RD=0.,DD=0.))["patches"] == 0.
    with pytest.raises(ValueError):
        contrasts(dict(RR=1,DR=1,RD=0))


@pytest.mark.parametrize("frame",[Frame(518,518),Frame(350,518),Frame(518,350)])
def test_repeatable_patterns_and_padding(frame):
    import torch
    a, b = patterns(frame)
    assert not torch.equal(a,b)
    assert torch.equal(a,patterns(frame)[0])
    w,h,left,top = frame.layout
    a = a.clone()
    a[:, :, top:top+h, left:left+w] = 0
    assert a.count_nonzero() == 0


def test_keep_saturation_and_shortfall():
    frame = Frame(518,518)
    core = list(range(68))
    for box, saturated, useful in [([0,0,2,2], True,0), ([140,140,142,142],False,1)]:
        chosen, _ = extras(frame,core,box,"fixture")
        assert coverage(frame,box,core,chosen) == dict(no_valid_overlap=False,saturated=saturated,
                                                        useful=useful,shortage=True)
        with pytest.raises(ValueError):
            coverage(frame,box,core,[0]+chosen[1:])
        with pytest.raises(ValueError):
            coverage(frame,box,core,[1365,1366,1367,1368])
