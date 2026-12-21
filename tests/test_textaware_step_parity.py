"""Tiny, synthetic AdamW boundary checks. No model, checkpoint or input files."""

from copy import deepcopy
from io import BytesIO
import json
import math

import pytest

torch = pytest.importorskip("torch")

from textaware.step_parity import capture_step, compare_steps, paired_times


def _fixture(dtype=torch.float32, *, reverse=False):
    net = torch.nn.Module()
    items = [("private_vector", [3., 4.]), ("private_scalar", 0.)]
    for key, value in items[::-1] if reverse else items:
        net.register_parameter(key, torch.nn.Parameter(torch.tensor(value, dtype=dtype)))
    net.register_parameter("ignored", torch.nn.Parameter(torch.tensor(2.), requires_grad=False))
    net.pilot = dict(arm="C", seed=42, selector_sha256="internal-marker")
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=.01, weight_decay=0.)
    for p in opt.param_groups[0]["params"]:
        opt.state[p] = dict(step=torch.tensor(128.), exp_avg=torch.zeros_like(p), exp_avg_sq=torch.zeros_like(p))
    return net, opt


def _take_step(net, opt, *, grad=(6., 8.), clear=False):
    before = capture_step(net, opt)
    net.private_vector.grad = torch.tensor(grad, dtype=net.private_vector.dtype)
    net.private_scalar.grad = torch.zeros_like(net.private_scalar)
    length = torch.nn.utils.clip_grad_norm_(opt.param_groups[0]["params"], 1.)
    assert float(length) == pytest.approx(math.hypot(*grad), rel=.01)
    opt.step()
    opt.param_groups[0]["lr"] = .009  # scheduler advances after optimizer
    if clear:
        opt.zero_grad(set_to_none=True)
    return capture_step(net, opt, before=before)


def _round_trip(snap):
    storage = BytesIO()
    torch.save(snap, storage)
    storage.seek(0)
    return torch.load(storage, map_location="cpu", weights_only=True)


def test_fresh_restores_clipped_gradient_and_actual_adamw_update():
    n1, o1 = _fixture()
    n2, o2 = _fixture(reverse=True)
    a, b = _take_step(n1, o1), _take_step(n2, o2)
    # Model registration, optimizer state and serialized tensor order may differ.
    for key in ("params", "exp_avg", "exp_avg_sq", "grads"):
        b[key] = dict(reversed(list(b[key].items())))
    got = compare_steps(a, _round_trip(b))
    assert got["exact"] and (got["before_step"], got["step"]) == (128, 129)
    assert got["grads"]["reference_l2"] == pytest.approx(1., abs=2e-6)
    # The restored counter is 128 even though this toy starts with zero moments.
    def adam_delta(g):
        m = .1 * g / (1 - .9**129)
        v = .001 * g**2 / (1 - .999**129)
        return .01 * m / (math.sqrt(v) + 1e-8)
    expected = math.hypot(adam_delta(.6), adam_delta(.8))
    assert got["update"]["reference_l2"] == pytest.approx(expected, rel=2e-5)
    assert got["update"]["reference_l2"] != pytest.approx(abs(got["params"]["reference_l2"] - 5))
    for key in ("params", "update", "grads", "exp_avg", "exp_avg_sq"):
        assert got[key]["elements"] == 3
        assert got[key]["changed"] == got[key]["max_abs"] == got[key]["relative_l2"] == 0
    public = json.dumps(got, allow_nan=False)
    assert "private_" not in public and "internal-marker" not in public


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.float64])
def test_detached_copies_zeros_and_global_relative_l2(dtype):
    net, opt = _fixture(dtype)
    a = capture_step(net, opt)
    with torch.no_grad():
        net.private_vector.add_(torch.tensor([0., 3.], dtype=dtype))
        net.private_scalar.add_(4)
        net.ignored.fill_(float("nan"))
        opt.state[net.private_scalar]["exp_avg"].fill_(2)
    b = capture_step(net, opt)
    assert a["params"]["private_vector"].tolist() == [3., 4.]
    for key in ("params", "exp_avg", "exp_avg_sq"):
        assert all(not t.requires_grad and t.device.type == "cpu" and t.dtype == dtype for t in a[key].values())
    result = compare_steps(a, b)
    assert not result["exact"] and result["grads"] is result["update"] is None
    x = result["params"]
    assert x["changed"] == 2 and x["max_abs"] == 4 and x["difference_l2"] == 5
    assert x["reference_l2"] == 5 and x["candidate_l2"] == pytest.approx(math.sqrt(74))
    assert x["relative_l2"] == 1
    assert result["exp_avg"]["relative_l2"] is None
    assert result["exp_avg_sq"]["relative_l2"] == 0
    assert compare_steps(b, a)["exp_avg"]["relative_l2"] == 1
    json.dumps(result, allow_nan=False)


def test_widen_before_subtraction_and_distinguish_zero_update_from_drift():
    a = _take_step(*_fixture(torch.bfloat16), clear=True)
    b = deepcopy(a)
    # Widened BF16 differences retain the small starting value at a large jump.
    a["params"]["private_vector"][1] = b["params"]["private_vector"][1] = 4.
    a["params"]["private_vector"][0] = 1024
    b["params"]["private_vector"][0] = 1032
    x = compare_steps(a, b)
    assert x["grads"] is None and x["update"]["max_abs"] == 8
    assert x["update"]["reference_l2"] == 1021
    assert x["update"]["relative_l2"] == pytest.approx(8 / 1021)
    assert x["params"]["relative_l2"] != x["update"]["relative_l2"]
    a["params"] = deepcopy(a["before"]["params"])
    assert compare_steps(a, b)["update"]["relative_l2"] is None
    assert compare_steps(a, a)["update"]["relative_l2"] == 0


def test_signed_zero_and_isolated_moment_drift():
    a = _take_step(*_fixture())
    b = deepcopy(a)
    b["exp_avg"]["private_scalar"].fill_(-0.)
    r = compare_steps(a, b)
    assert not r["exact"] and r["exp_avg"]["changed"] == 1 and r["exp_avg"]["max_abs"] == 0
    b = deepcopy(a)
    b["exp_avg_sq"]["private_scalar"].fill_(.25)
    r = compare_steps(a, b)
    assert not r["exact"] and r["exp_avg_sq"]["max_abs"] == .25
    assert r["params"]["exact"] and r["update"]["exact"]


def test_mutation_after_capture_including_gradient_and_metadata():
    model, opt = _fixture()
    original = _take_step(model, opt)
    copy = deepcopy(original)
    model.private_vector.grad.zero_()
    opt.state[model.private_vector]["exp_avg_sq"].fill_(44.)
    opt.param_groups[0]["lr"] = 1
    model.pilot["seed"] = 43
    assert compare_steps(copy, original)["exact"]
    copy["grads"]["private_scalar"].fill_(1.)
    drift = compare_steps(copy, original)
    assert not drift["exact"] and drift["grads"]["difference_l2"] == 1.


@pytest.mark.parametrize("case", [
    "missing_state", "extra_state", "extra_moment", "missing_moment", "negative", "not_finite",
    "wrong_shape", "different_dtype", "different_step", "step_shape", "fraction", "partial_grad",
    "extra_param", "missing_param", "duplicate_param", "frozen_only", "nonfinite_lr", "no_adamw",
])
def test_invalid_capture(case):
    net, opt = _fixture()
    p = net.private_vector
    state = opt.state[p]
    group = opt.param_groups[0]
    if case == "missing_state":
        del opt.state[p]
    elif case == "extra_state":
        opt.state[net.ignored] = {}
    elif case == "extra_moment":
        state["other"] = torch.zeros_like(p)
    elif case == "missing_moment":
        del state["exp_avg"]
    elif case == "negative":
        state["exp_avg_sq"][0] = -1.
    elif case == "not_finite":
        state["exp_avg"][1] = float("nan")
    elif case == "wrong_shape":
        state["exp_avg"] = torch.zeros(1, 2)
    elif case == "different_dtype":
        state["exp_avg"] = state["exp_avg"].double()
    elif case == "different_step":
        state["step"].add_(1.)
    elif case == "step_shape":
        state["step"] = torch.tensor([128.])
    elif case == "fraction":
        state["step"].fill_(128.5)
    elif case == "partial_grad":
        p.grad = torch.zeros_like(p)
    elif case == "extra_param":
        group["params"].append(net.ignored)
    elif case == "missing_param":
        group["params"].pop()
    elif case == "duplicate_param":
        group["params"].append(p)
    elif case == "frozen_only":
        net.requires_grad_(False)
    elif case == "nonfinite_lr":
        group["lr"] = math.inf
    elif case == "no_adamw":
        opt = torch.optim.Adam([p])
    with pytest.raises(ValueError):
        capture_step(net, opt)


@pytest.mark.parametrize("case", [
    "different_start", "moment_start", "both_moments", "seed", "lr", "weights", "step", "no_before",
    "mismatch_grad", "dtype", "missing", "extra", "shape", "changed_group", "skip", "stale",
])
def test_incomparable_or_broken_snapshots(case):
    a = _take_step(*_fixture())
    model, opt = _fixture()
    if case == "different_start":
        with torch.no_grad():
            model.private_vector[0] += 1
    elif case == "moment_start":
        opt.state[model.private_vector]["exp_avg_sq"].fill_(.2)
    elif case == "seed":
        model.pilot["seed"] = 43
    elif case == "lr":
        opt.param_groups[0]["lr"] = .02
    elif case == "weights":
        opt.param_groups[0]["weight_decay"] = .02
    elif case == "dtype":
        model, opt = _fixture(torch.bfloat16)
    if case in ("skip", "stale", "changed_group"):
        before = capture_step(model, opt)
        if case != "stale":
            for state in opt.state.values():
                state["step"].add_(2 if case == "skip" else 1)
        if case == "changed_group":
            opt.param_groups[0]["betas"] = (.8, .999)
        with pytest.raises(ValueError):
            capture_step(model, opt, before=before)
        return
    b = _take_step(model, opt, clear=case == "mismatch_grad")
    if case == "step":
        b["step"] = 130
    elif case == "no_before":
        b["before"] = None
    elif case == "missing":
        del b["params"]["private_scalar"]
    elif case == "extra":
        b["params"]["unexpected"] = torch.zeros(1)
    elif case == "shape":
        b["exp_avg"]["private_vector"] = torch.zeros(1, 2)
    elif case == "both_moments":
        b["before"]["exp_avg"]["private_scalar"].fill_(.5)
    with pytest.raises(ValueError):
        compare_steps(a, b)


def test_serialized_coverage_is_checked_against_optimizer_membership():
    snap = _round_trip(_take_step(*_fixture()))
    for field in ("params", "exp_avg", "exp_avg_sq", "grads"):
        del snap[field]["private_scalar"]
    with pytest.raises(ValueError, match="coverage"):
        compare_steps(snap, snap)


def test_six_paired_warm_trials_use_rank_maxima_and_separate_phases():
    reference = [[1, 1, 1, 10], [2, 20, 2, 2]] * 3
    candidate = [[9, 1, 1, 1], [1, 2, 16, 1]] * 3
    result = paired_times(reference, candidate, input_s=([1.]*6, [2.]*6),
                          warmup_s=([12]*6, [4]*6), restore_s=([0]*6, [8]*6))
    assert result["trials"] == 6 and result["ranks_per_trial"] == 4
    assert result["ratio"] == dict(min=.8, median=.85, max=.9)
    assert result["delta_s"] == dict(min=-4., median=-2.5, max=-1.)
    assert result["savings_pct"] == dict(min=10., median=15., max=20.)
    assert result["all_over_5pct"] and result["wins_over_5pct"] == 6
    assert result["input_s"]["reference"]["median"] == 1
    assert result["restore_s"]["reference"]["min"] == 0
    assert result["warmup_s"]["candidate"]["max"] == 4
    json.dumps(result, allow_nan=False)


def test_strict_five_percent_and_ratio_order():
    r = paired_times([.2]*6, [.18]*5 + [.19])
    assert r["all_over_5pct"] and r["wins_over_5pct"] == 6
    assert r["throughput_gain_pct"]["min"] > 5  # 5% less time is 5.26% more throughput.
    tied = paired_times([21.]*6, [19.]*5 + [20.])
    assert not tied["all_over_5pct"] and tied["wins_over_5pct"] == 5
    assert tied["throughput_gain_pct"]["min"] == 5.
    assert r["ratio"]["max"] == .95 and r["ranks_per_trial"] is None
    assert r["savings_pct"]["min"] == 5
    worse = paired_times([2]*6, [3]*6)
    assert worse["ratio"]["median"] == 1.5 and worse["delta_s"]["max"] == 1
    assert worse["savings_pct"]["min"] == -50


@pytest.mark.parametrize("bad", [[1]*5, [1]*7, [0]*6, [-1]*6, [math.nan]*6, [math.inf]*6,
                                 [True]*6, [1]*5+[True], ["1"]*6, [[2]*3]*6, [[2]*4]*6])
def test_reject_unpaired_or_invalid_times(bad):
    with pytest.raises(ValueError):
        paired_times([1]*6, bad)


def test_reject_invalid_phase():
    with pytest.raises(ValueError):
        paired_times([1]*6, [1]*6, input_s=([-1]*6, [1]*6))
    with pytest.raises(ValueError):
        paired_times([1]*6, [1]*6, warmup_s=([1]*6,))
