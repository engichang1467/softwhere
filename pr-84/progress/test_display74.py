import pytest
from display74 import bins


def observation(x):
    return [[12,1,x+i] for i in range(4)]


def test_gap_and_boundaries():
    w,rows=bins([(-1,observation(0)),(1,observation(60)),(60,observation(80)),
                 (187,observation(20)),(195,observation(0))],1000,187)
    assert w==60 and len(rows)==4
    assert [r["samples"] for r in rows]==[1,1,0,1]
    assert rows[0]["duty_pct"]==61.5 and rows[1]["duty_pct"]==81.5
    assert rows[-1]["t1"]==187 and rows[-1]["high_duty_pct"]==23
    assert "hbm_pct" not in rows[2]


def test_capped_bins():
    w,rows=bins([(0,observation(1)),(86400,observation(4))],86400,86400)
    assert len(rows)<=84 and w%60==0
    assert rows[0]["samples"]==rows[-1]["samples"]==1


@pytest.mark.parametrize("invalid",[(2,observation(3)),(1,observation(4)),
    (6,[[2,3,4]]*3),(6,observation(100)),(7,observation(float("nan")))])
def test_bad_records(invalid):
    with pytest.raises(ValueError):
        bins([(2,observation(5)),invalid],200,200)
