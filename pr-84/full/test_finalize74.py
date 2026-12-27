"""Rehearse the #74 private release gates with synthetic data only."""
import csv
import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace as NS

from PIL import Image
import pytest
from tools import refcoco_decoder_dependence as dep
import test_report_refcoco_donor_sites as fixtures
import finalize74 as pub
import progress74 as mon


@pytest.fixture(scope="module")
def fixture(tmp_path_factory):
    root=tmp_path_factory.mktemp("sim")/"frozen"
    old=dep.PHOTOS
    dep.PHOTOS=32
    try:
        panel=fixtures.make_panel()
        reg,seal=fixtures.make_archive(root,panel,smoke=False,witness="a"*64)
        result=fixtures.r.analyze(root,panel,fixtures._fp(reg))
    finally:
        dep.PHOTOS=old
    # Simulate expected census while retaining the tested aggregate format.
    for tag,fit in result["fits"].items():
        fit.update(photos=1538,recipients=10136)
        fit["same_category"].update(original_same_category_pairs=4889,original_same_category_photos=1520)
        for val in fit["contrasts"].values():
            val["clusters"]=1538 if val["unit"]=="photo" else 769
        seal["cells"][tag]["recipients"]=10136
    result["seal_sha256"]=pub.fp(seal)
    return result,seal


def exercise(monkeypatch,r,s):
    monkeypatch.setattr(pub,"INPUT",pub.fp(r["fingerprints"]))
    monkeypatch.setattr(pub,"PIN",s["registration"])
    pub.verify_evidence(r,s)


def test_report_renders_without_scoring_or_upload(fixture,monkeypatch,tmp_path):
    result,seal=deepcopy(fixture)
    exercise(monkeypatch,result,seal)
    metrics=pub.panels(tmp_path,result,dict(total_elapsed_to_cpu_verification_s=5))
    assert metrics["final/receipts"]==5072
    assert len(list(csv.DictReader((tmp_path/"cells.csv").open())))==52
    assert len(list(csv.DictReader((tmp_path/"contrasts.csv").open())))==4*16*4
    assert len(list(tmp_path.glob("*.png")))==3
    for png in tmp_path.glob("*.png"):
        with Image.open(png) as image:
            assert image.width>1200 and image.height>640
            image.verify()
    assert (tmp_path/"frozen-donor-report.pdf").read_bytes().startswith(b"%PDF")


@pytest.mark.parametrize("failure",["private","missing","partial","interval","pin","drift","unchanged",
                                    "clusters","shape","scalar","wrong_seed","category","main","interaction"])
def test_fail_closed(fixture,monkeypatch,failure):
    r,s=deepcopy(fixture)
    b=r["fits"]["42-B"]
    if failure=="private":r["rows"]=[{}]
    if failure=="missing":del r["fits"]["43-D"]
    if failure=="partial":r["status"]="smoke"
    if failure=="interval":r["adjusted_level"]=.95
    if failure=="pin":r["registration_sha256"]="f"*64
    if failure=="drift":b["cells"]["swapped"]["correct"]+=1
    if failure=="unchanged":r["historical_D_two_seed_gate_passed"]=True
    if failure=="clusters":b["contrasts"]["image_own"]["clusters"]=1538
    if failure=="shape":b["photos"]=256
    if failure=="scalar":r["decoder"]="fixed"
    if failure=="wrong_seed":r["bootstrap_seed"]=43
    if failure=="category":b["same_category"]["original_same_category_pairs"]-=1
    if failure=="main":b["contrasts"]["image_own"]["accuracy_pct"]["estimate"]+=.1
    if failure=="interaction":r["fits"]["43-D"]["contrasts"]["interaction"]["accuracy_pct"]["estimate"]+=.7
    with pytest.raises(ValueError):exercise(monkeypatch,r,s)


def test_counts(tmp_path):
    assert mon.snapshot(tmp_path,5,0,[])["progress/committed_requests"]==0
    for tag in pub.TAGS:
        for i,b in enumerate(mon.SIZES):
            folder=tmp_path/tag/f"rank-{i}"
            folder.mkdir(parents=True)
            for n in range(b):
                (folder/f"batch-{n:06d}.json").write_text("fixture")
    data=mon.snapshot(tmp_path,9,0,[[[1,2,3]]*4])
    assert data["progress/committed_outcomes"]==527072
    assert data["progress/committed_requests"]==40544
    assert data["progress/percent"]==100
    (tmp_path/"43-B/rank-3/conflict-batch-000000.json").touch()
    with pytest.raises(ValueError):mon.progress(tmp_path)


def test_uncommitted_gap(tmp_path):
    folder=tmp_path/"42-B"/"rank-0"
    folder.mkdir(parents=True)
    (folder/"batch-000001.json").write_text("fixture")
    with pytest.raises(ValueError):mon.progress(tmp_path)

def test_float_rounding_preserves_integer_exactness():
    from export74 import equal_metric
    assert equal_metric(0.12345679,0.123456789)
    assert equal_metric(1,1)
    assert equal_metric(1.0,1)
    assert not equal_metric(4999999,5000000)
    assert not equal_metric(2.01,2)
    assert not equal_metric(None,1.0)
    assert not equal_metric(1.00001,1.)
    assert not equal_metric(float("nan"),2.)
    assert not equal_metric(True,1)
