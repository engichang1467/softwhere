"""Synthetic reduction and reporting checks. No media, checkpoints or device."""
import hashlib
import json

import pytest

from tools import report_refcoco_decoder as report


def pred(correct):
    return dict(tokens=[1, 9] if correct else [1, 2, 9], at_limit=False,
                eos=[2 if correct else 3, 9], iou=float(correct), invalid=False,
                correct=correct)


def row(i, j, side, values):
    return dict(photo=i, pair=j, side=side,
                matched=dict(scalar=pred(values[0]), fixed=pred(values[2])),
                swapped=dict(scalar=pred(values[1]), fixed=pred(values[3])))


@pytest.mark.parametrize("a,b,expected", [
    ([5, 1], [5, 1], 0),
    ([5, 1], [5, 4], 2),
    ([5, 1], [5], 2),
    ([8], [3, 2], 1),
    ([7]*24, [7]*23 + [3], 24),
])
def test_token(a, b, expected):
    assert report.first_difference(a, b) == report.first_difference(b, a) == expected


def test_reduction():
    rows = [row(0, 0, j, [j == 0, True, j == 1, True]) for j in range(2)]
    rows += [row(1, i, j, [True, False, False, True]) for i in range(3) for j in range(2)]
    rates, extra = report.summarize(reversed(rows), 2)
    assert rates.tolist() == [[.5, 1, .5, 1], [1, 0, 0, 1]]
    m = extra["conditions"]["matched"]
    assert m["first_differing_token"][1] == 8
    assert m["scalar_correct"] == 7 and m["fixed_correct"] == 1
    assert m["balanced_changes_within_photo"] == 1
    assert m["negative_photos"] == 1 and m["photo_weighted_disagreement_pct"] == 100
    assert extra["effect_reversals_within_photo"] == 1
    assert extra["effect_changed_within_photo"] == 1
    assert extra["outcomes"]["scalar_matched"]["mean_tokens"] == 2.25
    assert extra["outcomes"]["fixed_swapped"]["stop_pct"] == 100
    assert json.dumps(extra, allow_nan=False)


def test_cap_and_invalid():
    rows = [row(0, 0, j, [False]*4) for j in range(2)]
    for idx, key in enumerate(("scalar", "fixed")):
        rows[0]["matched"][key].update(tokens=[1]*23+[9-idx], at_limit=True,
                                       eos=None if idx else [24, 9], invalid=True)
    _, extra = report.summarize(rows, 1)
    m = extra["conditions"]["matched"]
    assert m["stop_at_cap_scalar"] == 1 and m["stop_at_cap_fixed"] == 0
    assert m["first_differing_token"][-1] == 1 and m["fixed_invalid"] == 1
    assert extra["outcomes"]["fixed_matched"]["invalid_pct"] == 50


@pytest.mark.parametrize("observations,n", [
    ([], 0), ([(0, 0, 0)], 1), ([(0, 0, 0), (0, 0, 0)], 1),
    ([(0, 0, 0), (0, 0, 1)], 2), ([(0, 0, 0), (0, 1, 1)], 1),
    ([(0, 0, 0), (1, 0, 1)], 1), ([(0, 0, 0), (0, 0, True)], 1)
])
def test_unbound_observations(observations, n):
    with pytest.raises(ValueError):
        report.summarize([row(*o, [False]*4) for o in observations], n)


def test_tamper_after_verification(tmp_path):
    fit = tmp_path / "42-C" / "rank-0"
    fit.mkdir(parents=True)
    path = fit / "batch-000000.json"
    path.write_text('{"rows": [1]}')
    checksum = hashlib.sha256(path.read_bytes()).hexdigest()
    args = tmp_path, "42-C", dict(batch_counts=[1]), dict(cells={"42-C": dict(sha256=report.verifier._fp([checksum]))})
    assert list(report._rows(*args)) == [1]
    path.write_text('{"rows": [2]}')
    with pytest.raises(ValueError, match="Replay changed"):
        list(report._rows(*args))


def test_fail_closed(monkeypatch, tmp_path):
    def analyze(*args, registration_sha256=None):
        assert registration_sha256 == "a"*64
        return dict(verification=dict(paired_judgments=10, fixed_metrics_reproduced=False))
    monkeypatch.setattr(report, "analyze", analyze)
    target = tmp_path/"stats.json"
    args = ["--root", "x", "--original", "y", "--data-dir", "z", "--output", str(target),
            "--registration-sha256", "a"*64]
    assert report.main(args) == 1
    assert json.loads(target.read_bytes())["verification"]["paired_judgments"] == 10
    with pytest.raises(FileExistsError):
        report.main(args)


def test_signed_cancellation():
    fit = {"scalar_ms": dict(estimate=-1e-15), "fixed_ms": dict(estimate=1.)}
    report._exact_effects(fit, dict(scalar_ms=0., fixed_ms=1.))
    assert fit["effect_to_or_from_zero"] and not fit["sign_reversal"]
    with pytest.raises(ValueError, match="Photo average"):
        report._exact_effects(fit, dict(scalar_ms=-1., fixed_ms=1.))


def test_overall_and_within_photo_change_have_separate_keys():
    rows = [row(0, 0, j, [True, True, False, True]) for j in range(2)]
    _, extra = report.summarize(rows, 1)
    fit = {"scalar_ms": dict(estimate=0.), "fixed_ms": dict(estimate=-100.)}
    report._exact_effects(fit, dict(scalar_ms=0., fixed_ms=-100.))
    fit.update(extra)
    assert fit["effect_to_or_from_zero"] is True
    assert type(fit["effect_to_or_from_zero_within_photo"]) is int
    assert fit["effect_to_or_from_zero_within_photo"] == 1
