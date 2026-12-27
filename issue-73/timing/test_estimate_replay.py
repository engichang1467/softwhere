"""No training, pictures or logged predictions are used by these tests."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from estimate_replay import SOURCE, TIMING_CODE, TAGS, forecast, weighted


def make():
    schedule=json.loads(Path(__file__).with_name("schedule.json").read_bytes())
    fake=dict(protocol="frozen-timing-only-v1",commit=SOURCE,source_sha256=TIMING_CODE,
              training_updates=0,fresh_panel_scored=False,full_replay_launched=False,
              calibrated_on_historical_data_only=True,fits={},elapsed_s=990,
              longest_process_s=980,setup_s=40,recheck_s=20,inspection_s=1,cpu_rebind_s=10)
    for tag in TAGS:
        wall=[30.,20.,20.,20.,20.,20.,20.,20.,10.]
        rs=[dict(n=n,active=k,pairs=p,wall_s=v,max_score_s=v-.2,max_commit_s=v-.1,disk_bytes=2000)
            for n,k,p,v in zip(schedule["sample"],[4]*7+[3,1],[16]*7+[12,2],wall,strict=True)]
        fake["fits"][tag]=dict(rounds=rs,restore_s=12,release_s=1)
    return schedule,fake


def test_exact_synthetic_exposure():
    s, data=make()
    result=forecast(s,data)
    assert result["observed_rounds_s"]==4*180
    assert result["fits"]["42-D"]["tail_s"]==210.
    assert result["fixed_s"]==269
    assert result["fixed_residual_s"]==157
    assert result["projected_rounds_s"]==4*(30+311*20+210)
    total=269+40544/1008+28.49+4*(30+311*20+210)
    assert result["end_to_end_s"]==pytest.approx(total)
    assert result["planning_window_s"]==pytest.approx(1.15*(total+3600)+3600)
    assert result["fastest_interior_s"]==result["slowest_interior_s"]
    assert result["alternate_tail_s"]==result["end_to_end_s"]


@pytest.mark.parametrize(("index","delta"),[(0,1),(1,51),(2,52),(6,52),(7,5),(8,11)])
def test_round_weight_no_double_counting(index,delta):
    s,data=make()
    expected=forecast(s,data)
    data["fits"]["42-B"]["rounds"][index]["wall_s"]+=1
    data["elapsed_s"]+=1
    actual=forecast(s,data)
    assert actual["end_to_end_s"]-expected["end_to_end_s"]==pytest.approx(delta)
    assert actual["fixed_s"]==expected["fixed_s"]


@pytest.mark.parametrize(("k","v"),[("pairs",0),("n",52),("active",2),("wall_s",0),
                                     ("max_commit_s",100),("max_score_s",float("nan"))])
def test_require_valid_exposure(k,v):
    s,data=make()
    data["fits"]["43-D"]["rounds"][1][k]=v
    with pytest.raises(ValueError):
        forecast(s,data)


@pytest.mark.parametrize(("k","v"),[("fresh_panel_scored",True),("full_replay_launched",True),
                                     ("training_updates",1),("elapsed_s",1),("commit","?"),
                                     ("inspection_s",float("inf"))])
def test_require_scope(k,v):
    s,data=make()
    data[k]=v
    with pytest.raises(ValueError):
        forecast(s,data)


def test_missing_fit():
    s,data=make()
    del data['fits']['43-B']
    with pytest.raises(ValueError):
        forecast(s,data)


def test_no_truncation():
    with pytest.raises(ValueError):
        weighted([8],[1,2])


def test_clock_and_sampling_errors():
    s,data=make()
    data['elapsed_s']=data["longest_process_s"]=722
    with pytest.raises(ValueError):
        forecast(s,data)
    s,data=make()
    s["weights"][-1]=6
    with pytest.raises(ValueError):
        forecast(s,data)


def test_chargeable_window():
    s,data=make()
    result=forecast(s,data)
    assert result["baseline_vm_chip_hours"]==pytest.approx(result["end_to_end_s"]/900)
    assert result["planning_window_chip_hours"]==pytest.approx(result["planning_window_s"]/900)
    assert result["scoring_round_chip_hours"]<result["baseline_vm_chip_hours"]<result["planning_window_chip_hours"]
