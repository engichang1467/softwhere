from contextlib import nullcontext
from types import SimpleNamespace as NS
import json

import numpy as np
import pytest

from tools import refcoco_decoder_dependence as stats
from tools import run_refcoco_decoder_dependence as replay


def example():
    n = stats.PHOTOS
    g = np.arange(n)//2
    d = np.arange(n)^1
    cells = {t: np.zeros((n,4)) for t in stats.TAGS}
    return cells, g, d


@pytest.mark.parametrize("failure", ["shuffle", "singleton", "duplicate", "self", "shape", "float", "triple"])
def test_reject_bad_donors(failure):
    _, groups, donors = example()
    if failure == "shuffle":
        groups[[1, 2]] = groups[[2, 1]]
    elif failure == "singleton":
        groups[0] = len(groups)
    elif failure == "duplicate":
        donors[1] = donors[3]
    elif failure == "self":
        donors[:2] = [0, 1]
    elif failure == "shape":
        groups = groups[:, None]
    elif failure == "float":
        groups = groups.astype(float)
    else:
        donors[:4] = [1, 2, 3, 0]
    with pytest.raises(ValueError, match="donor groups"):
        stats.check_groups(groups, donors)


def test_clustered_bootstrap_matches_explicit_group_draws(monkeypatch):
    monkeypatch.setattr(stats, "DRAWS", 257)
    cells, g, d = example()
    cells["42-D"][::8, 0] = .5
    cells["42-D"][::8, 2] = 1.
    cells["43-D"] = cells["42-D"][:,[1,0,3,2]]
    out = stats.analyze(cells, g, d)
    a, b = out["cells"].values()
    assert a["scalar_mw"]["active_groups"] == len(cells["42-D"][::8])
    sampled = np.random.default_rng(42).integers(len(d)//2, size=(257, len(d)//2))
    draws = np.where(sampled % 4 == 0, 25., 0.).mean(axis=1)
    assert np.isclose(np.quantile(draws, .0125), a["scalar_mw"]["adj_lo"])
    assert np.isclose(a["scalar_mw"]["adj_lo"], -b["scalar_mw"]["adj_hi"])
    assert np.isclose(a["fixed_mw"], 2*a["scalar_mw"]["estimate"])
    assert np.isclose(a["interaction"], a["scalar_mw"]["estimate"])
    assert not out["positive_both"]
    assert json.dumps(out, allow_nan=False)


def test_no_confidence_for_single_group(monkeypatch):
    monkeypatch.setattr(stats, "DRAWS", 13)
    cells, groups, donors = example()
    cells["42-D"][:2,0] = 1
    out = stats.analyze(cells, groups, donors)
    assert out["cells"]["42-D"]["scalar_mw"]["support"] == "single"
    assert out["cells"]["43-D"]["scalar_mw"]["support"] == "constant"
    assert all(c["scalar_mw"]["adj_lo"] is None for c in out["cells"].values())
    assert not out["positive_both"]


@pytest.mark.parametrize("bad", ["missing", "nan", "beyond", "truncated", "masked"])
def test_corrupt_panels(bad):
    cells, g, d = example()
    a = cells["42-D"]
    if bad == "missing":
        del cells["42-D"]
    elif bad == "nan":
        a[0,0] = np.nan
    elif bad == "beyond":
        a[0,1] = -.01
    elif bad == "truncated":
        cells["42-D"] = a[:-1]
    else:
        cells["42-D"] = np.ma.array(a)
    with pytest.raises(ValueError):
        stats.analyze(cells, g, d)


def test_verified_recipients_skip_other_pairs():
    data = [None, list(range(stats.PHOTOS))]
    all_ids = [replay.anchors_for(data, r) for r in range(4)]
    assert all(len(group) == 8 for group in all_ids)
    assert set.union(*map(set, all_ids)) == set(range(32))
    previous = [dict(matched={k: dict(tokens=[i], eos=[1,i]) for k in ("scalar","fixed")})
                for i in range(12)]
    driver = NS(fingerprint=lambda p: json.dumps(p, sort_keys=True))
    obs = [[dict(tokens=[i], eos=(1,i)) for _ in range(2)] for i in (2,3,10,11)]
    replay.validate_anchors(driver, previous, [1,5], obs)
    obs[-1][1]["tokens"][0] = 15
    with pytest.raises(ValueError, match="anchor changed"):
        replay.validate_anchors(driver, previous, [1,5], obs)
    with pytest.raises(ValueError, match="Incomplete"):
        replay.validate_anchors(driver, previous, [1,5], obs[:-1])


@pytest.mark.parametrize("idx", [0,1,2,3])
def test_paired_donor_metrics(idx):
    def prediction(yes):
        return dict(fixed=dict(correct=yes, invalid=not yes, iou=.75 if yes else 0., at_limit=False))
    matched = [prediction(True), prediction(False)]
    wrong = [prediction(False)]*2
    expected = np.array([[[0.,0.,0.,0.],[.5,.5,.375,0.]]])
    names = ["wrong_image","matched"]
    replay.compare_pair_means(matched, wrong, expected, names)
    expected[0,0,idx] += 1e-10
    with pytest.raises(ValueError, match="pair mean"):
        replay.compare_pair_means(matched, wrong, expected, names)


def test_decode_only_the_registered_path(monkeypatch):
    pytest.importorskip("transformers")
    def controls(names, same):
        if same:
            yield "matched", "swapped"
    paths = NS(CONDITIONS=dict(matched=("own",True,True), wrong_image=("wrong",True,True)),
               pathway_switch=lambda *a, **kw: nullcontext(), invariants=controls)
    def check(model, processor, entries, window, options, *, pathways, **kwargs):
        assert tuple(options) == ("wrong_image",) and options is pathways.CONDITIONS
        assert list(pathways.invariants(options, True)) == []
        assert window.offsets == (0,1)
        assert kwargs["prompt_width"] == 128 and kwargs["batch_size"] == 64
        return {"wrong_image": [1,2,3,4]}
    monkeypatch.setattr(replay.panel, "_compare_batch", check)
    driver = NS(pathways=paths)
    assert replay._decode(driver, None, None, [], [(2,0),(2,1)], 4, "wrong_image", [0,1]) == [1,2,3,4]
    paths.CONDITIONS["wrong_image"] = ("wrong", False, True)
    with pytest.raises(ValueError):
        replay._decode(driver, None, None, [], [(2,0)], 0, "wrong_image", [0])


def test_reuse_precheck():
    p = dict(fixed=dict(correct=True, invalid=False, iou=.9, at_limit=False))
    expected = np.array([[[1.,1.,.9,0.],[0.,0.,0.,0.]]])
    replay.compare_pair_means([p, p], None, expected, ["matched", "wrong_image"])
    with pytest.raises(ValueError):
        replay.compare_pair_means([p, p], None, expected, ["wrong_image", "matched"])


def test_anchor_digest_in_resume(tmp_path, monkeypatch):
    driver = NS(fingerprint=lambda p: json.dumps(p, sort_keys=True))
    path = tmp_path/"batch.json"
    prior = [dict(matched=dict(scalar=[i], fixed=[2])) for i in range(4)]
    rec = dict(verified_anchors=2, predictions=[], anchor_sha256=driver.fingerprint(
        [prior[2]["matched"], prior[3]["matched"]]))
    path.write_text(json.dumps(dict(binding="b", record=rec, sha256=driver.fingerprint(["b", rec]))))
    path.chmod(0o600)
    monkeypatch.setattr(replay, "reconcile", lambda *a,**kw: "valid")
    args = (None, None, None, "42-D", 0, 0, [(0,0), (2,0)], prior)
    assert replay.load_batch(driver, path, "b", [1], *args) == "valid"
    with pytest.raises(ValueError, match="Invalid matched"):
        replay.load_batch(driver, path, "b", [0], *args)


def test_masked_donors():
    _, g, d = example()
    with pytest.raises(ValueError):
        stats.check_groups(g, np.ma.array(d, mask=True))

@pytest.mark.parametrize("kind", ("anchor", "comparison"))
def test_donor_conflict_remains_fatal_on_retry(tmp_path, kind):
    replay.reject_conflicts(tmp_path)
    where = tmp_path/"42-D"/"rank-3"
    where.mkdir(parents=True)
    (where/f"batch-000003.{kind}-conflict-17").touch()
    with pytest.raises(ValueError, match="conflict"):
        replay.reject_conflicts(tmp_path)
    (where/"batch-000003.json").touch()
    with pytest.raises(ValueError, match="conflict"):
        replay.seal(None, NS(output=tmp_path), None, None, None, None, None)
