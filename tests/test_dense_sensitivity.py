"""Paired full-grid fitting minus shared sparse fitting."""

import hashlib

import numpy as np
import pytest

from lookwhere.dense_sensitivity import _effects, _match
from lookwhere.dense_audit import digest
from lookwhere.dense_protocol import ADE_GROUPS_SHA256, ADE_SHA256


def _panel(extra=0):
    ids = ["y", "x", "z"]
    names = ["lookwhere", "t242_d2", "lookwhere_nms", "grid", "lookthere_fixed"]
    sites = np.broadcast_to(np.arange(72, dtype="<i2"), (3, 5, 72)).copy()
    counts = np.zeros((3, 5, 2, 3), dtype=np.int32)
    correct = np.full((3, 5), 2)
    correct[:, 1] += np.array([1, 2, 1]) * extra
    # Eight pixels per row. Symmetric two-class errors and one absent class.
    counts[:, :, 0, :2] = correct[:, :, None]
    counts[:, :, 1, :2] = 8 - correct[:, :, None]
    return dict(ids=ids, methods=names, counts=counts, sites=sites,
                selection_sha256=hashlib.sha256(sites.tobytes()).hexdigest())


def _run(a, b):
    return _effects(a, b, "t242_d2", {"x": "1", "y": "1", "z": "2"}, draws=200)


def test_shared_draws_reversed_arms_and_zero_union():
    same = _run(_panel(1), _panel(1))
    a, b = _run(_panel(), _panel(1)), _run(_panel(1), _panel())
    assert a["positive_bounds"] and not b["positive_bounds"] and not same["positive_bounds"]
    assert a["scenes"] == 2 and a["images"] == 3
    assert a["miou_pct"]["t242_d2"]["dense"] == pytest.approx(100 * 10 / 14)
    for unit in ("image", "scene"):
        ref = "lookwhere_nms"
        assert all(v == 0 for v in same["contrasts_pp"][unit][ref]["interaction"].values())
        left, right = [r["contrasts_pp"][unit][ref]["interaction"] for r in (a, b)]
        assert left["gain_pp"] == pytest.approx(100 * (10 / 14 - 1 / 3))
        assert left["gain_pp"] == -right["gain_pp"]
        assert left["ci_low_pp"] == -right["ci_high_pp"]


def test_fail_closed_on_valid_pixel_or_site_changes():
    b = _panel()
    b["sites"][0, 2] = b["sites"][0, 2, ::-1]
    b["selection_sha256"] = hashlib.sha256(b["sites"].tobytes()).hexdigest()
    with pytest.raises(ValueError, match="Mismatched"):
        _run(_panel(), b)
    b = _panel()
    b["counts"][1] *= 2
    with pytest.raises(ValueError, match="Mismatched"):
        _run(_panel(), b)


def test_require_same_order_and_frozen_inputs():
    a = dict(mode="pilot", evaluation_split="train_calibration", world_size=4, common_allocation=True,
             registration_sha256=None, batch=32, seed=42, train_count=18176, eval_count=2019,
             train_k=72, eval_k=[16, 72, 128, 136, 219], ade_sha256=ADE_SHA256,
             groups_sha256=ADE_GROUPS_SHA256, epochs=1, training_order_sha256="fit", checkpoints={})
    members = {str(i): ("fit", i) for i in range(18176)}
    commit = "a" * 40
    b = dict(a, train_k=1369, eval_k=[72], commit=commit, fit_policy="dense",
             projection="direct_raster", profile_fit=True, profile_policy=None,
             assignment_sha256=digest(dict.fromkeys(members, "dense")), assignment_counts={"dense": 18176})
    _match(a, b, commit, members)
    for key in ("seed", "train_k", "projection", "training_order_sha256", "checkpoints",
                "assignment_sha256", "commit", "evaluation_split"):
        with pytest.raises(ValueError):
            _match(a, dict(b, **{key: "changed"}), commit, members)


def test_joint_gate_fails_when_one_positive_gap_shrinks_or_a_scene_bound_is_zero():
    from lookwhere.dense_sensitivity import joint_decision

    def run(seed):
        item = _run(_panel(), _panel(1))
        item.update(seed=seed, provenance={a: dict(commit="a" * 40, run=f"{a}{seed}")
                                          for a in ("shared", "dense")})
        return item

    x, y = run(42), run(43)
    assert joint_decision(y, x) == dict(positive=8, required=8, advance=True)
    with pytest.raises(ValueError):
        joint_decision(x, x)
    y["contrasts_pp"]["scene"]["lookwhere_nms"]["interaction"]["ci_low_pp"] = 0
    assert joint_decision(x, y) == dict(positive=7, required=8, advance=False)
    y["provenance"]["dense"]["commit"] = "b" * 40
    with pytest.raises(ValueError):
        joint_decision(x, y)
    improved = _panel(1)
    improved["counts"][:, 1, 0, :2] = 4
    improved["counts"][:, 1, 1, :2] = 4
    smaller = _run(improved, _panel(1))
    assert smaller["contrasts_pp"]["image"]["lookwhere_nms"]["dense"]["ci_low_pp"] > 0
    assert not smaller["positive_bounds"]


def test_distinguish_reference_columns():
    new = _panel(1)
    new["counts"][:, 0] = new["counts"][:, 1]
    contrasts = _run(_panel(), new)["contrasts_pp"]["image"]
    assert contrasts["lookwhere"]["interaction"]["gain_pp"] == 0
    assert contrasts["lookwhere_nms"]["interaction"]["gain_pp"] > 0
