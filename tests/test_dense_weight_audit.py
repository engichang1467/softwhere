"""Synthetic PR56 histories. No training jobs or data files are needed."""

from copy import deepcopy
import json
import math

import pytest

from lookwhere.dense_weight_audit import ARMS, STEPS, diagnostics


@pytest.fixture
def study():
    # Unequal denominators, no acceptances, no flips, then all flips.
    active = [4, 0, 5, 7] * 142
    flips = [1, 0, 0, 7] * 142
    assert len(active) == STEPS == 568
    history = {}
    for arm in ARMS:
        control = arm == "control"
        uniform, flip = arm.startswith("uniform_"), arm.startswith("flip_")
        opposite = math.log(4) if "exchange" in arm else math.log(4/3)
        rows = []
        for i, (n, d) in enumerate(zip(active, flips, strict=True)):
            count = 0 if control else n
            raw = ((n-d)*math.log(2) + d*opposite) / max(n, 1) if not control else 0.
            loss = (d*opposite / max(n, 1) if flip else
                    raw*d / max(n, 1) if uniform else raw)
            rows.append(dict(index=i, active=count, weight_flips=d, weight_accepted=n,
                             weight_mass=d if uniform or flip else count,
                             weight_raw=raw, pair_loss=loss, grad_norm=(.5, 0., 1., 2.)[i % 4],
                             weight_displacement=(i % 4 + 1) / 100, unix=1_700_000_000+i))
        history[arm] = rows
    return history, active, flips


def test_separate_mass_dose_and_support(study):
    history, active, flips = study
    history["control"][0]["private"] = "/private/path"
    original = deepcopy(history)
    result = diagnostics(history, active, flips)
    assert history == original
    assert list(result) == ["control", "exchange1", "replay1", "uniform_exchange",
                            "uniform_replay", "flip_exchange", "flip_replay"]
    assert all(type(v) in (int, float) for arm in result.values() for v in arm.values())
    assert "private" not in json.dumps(result, allow_nan=False)
    assert "unix" not in json.dumps(result)
    control = result["control"]
    assert control["accepted"] == 16*142 and control["flips"] == 8*142
    assert control["positive_weight_pairs"] == control["mass"] == control["active"] == 0
    assert control["dose_sum"] == control["pair_loss_per_accepted"] == 0
    for branch in ("exchange", "replay"):
        full, uniform, flip = (result[k] for k in (branch+"1", "uniform_"+branch, "flip_"+branch))
        assert full["mass"] == full["active"] == uniform["active"] == flip["active"] == 16*142
        assert full["dose_sum"] == full["positive_weight_steps"] == 3*142
        assert uniform["mass"] == flip["mass"] == flip["positive_weight_pairs"] == 8*142
        assert uniform["positive_weight_pairs"] == 11*142
        assert uniform["positive_weight_steps"] == flip["positive_weight_steps"] == 2*142
        assert uniform["dose_sum"] == flip["dose_sum"] == 1.25*142
        assert uniform["dose_mean"] == flip["dose_mean"] == 1.25/4
        assert uniform["flip_dose_sum"] == (1 + .25**2)*142
        assert full["flip_dose_sum"] == flip["flip_dose_sum"] == flip["dose_sum"]
        assert flip["zero_flip_steps"] == 2*142 and flip["zero_accepted_steps"] == 142
        assert flip["pair_loss_mean"] != pytest.approx(flip["pair_loss_per_accepted"])
        assert full["raw_mean"] == pytest.approx(full["pair_loss_mean"])
    # At norm == 1 the actual factor is 1/(1+1e-6), strictly below one.
    assert control["clipped_steps"] == 284 and control["clipped_pct"] == 50.
    assert control["grad_mean"] == .875 and control["grad_max"] == 2
    assert control["displacement_mean"] == pytest.approx(.025)
    assert control["displacement_sum"] == pytest.approx(14.2)


@pytest.mark.parametrize("arm,index,key,bad", [
    ("control", 0, "active", 4),
    ("control", 0, "weight_raw", .1),
    ("control", 10, "pair_loss", .2),
    ("control", 19, "weight_flips", 6),
    ("exchange1", 567, "weight_accepted", 5),
    ("exchange1", 2, "weight_mass", 0),
    ("replay1", 4, "pair_loss", .2),
    ("replay1", 2, "grad_norm", float("nan")),
    ("uniform_replay", 10, "active", 0),
    ("uniform_exchange", 2, "pair_loss", 1e-15),
    ("uniform_replay", 4, "pair_loss", .5),
    ("uniform_exchange", 4, "weight_mass", 4),
    ("flip_replay", 1, "weight_raw", .01),
    ("flip_replay", 2, "weight_displacement", -1.),
    ("flip_exchange", 12, "weight_displacement", float("inf")),
    ("flip_exchange", 3, "index", 4),
    ("flip_exchange", 4, "pair_loss", 10.),
    ("flip_replay", 7, "pair_loss", .01),
    ("flip_replay", 10, "weight_flips", False),
    ("flip_exchange", 2, "weight_extra", 1),
])
def test_reject_bad_step(study, arm, index, key, bad):
    study[0][arm][index][key] = bad
    with pytest.raises(ValueError):
        diagnostics(*study)


def test_require_same_initial_losses_only_before_divergence(study):
    rows = study[0]["flip_replay"]
    rows[4]["weight_raw"] += .1
    rows[4]["pair_loss"] *= .5
    diagnostics(*study)
    rows[0]["pair_loss"] *= .5
    with pytest.raises(ValueError, match="agreement"):
        diagnostics(*study)
    rows[0]["weight_raw"] += .1
    with pytest.raises(ValueError, match="unweighted"):
        diagnostics(*study)


def test_validate_matrix_and_frozen_counts(study):
    history, active, flips = study
    for a, d in ((active[:-1], flips), (active, flips[1:]), ([33]+active[1:], flips),
                 (active, [5]+flips[1:]), (active, [-1]+flips[1:]), (active, [True]+flips[1:])):
        with pytest.raises(ValueError):
            diagnostics(history, a, d)
    for arm in ARMS:
        with pytest.raises(ValueError):
            diagnostics({k: v for k, v in history.items() if k != arm}, active, flips)
    with pytest.raises(ValueError):
        diagnostics(dict(history, smoke=[]), active, flips)
    history["control"].pop()
    with pytest.raises(ValueError):
        diagnostics(*study)


def test_accept_actual_fp32_weighted_sums_on_unequal_rank_counts(study):
    import numpy as np
    import torch

    from lookwhere.dense_weight import ARMS as training_arms, pair_counts, weighted_sums

    assert training_arms == ARMS
    history, active, flips = study
    shards = []
    for rank, (n, d) in enumerate(((0, 0), (8, 1), (5, 2), (6, 0))):
        signs = np.array([1] * n + [0] * (8 - n), dtype=np.int8)
        replay = signs.copy()
        replay[:d] *= -1
        labels = dict(exchange=signs, replay=replay, owner=np.full(8, rank),
                      original=np.zeros(8, dtype=int), alternative=np.ones(8, dtype=int))
        maps = torch.zeros(8, 4, 37**2)
        maps[:, rank, 0] = torch.linspace(.1, 4., 8)
        shards.append((maps, labels))
    counts = torch.tensor([pair_counts(labels) for _, labels in shards], dtype=torch.float32).sum(0)
    n, d = map(int, counts.tolist())
    assert (n, d) == (19, 3)
    active[0], flips[0] = n, d
    for arm, rows in history.items():
        local = [torch.stack(weighted_sums(maps, labels, arm, counts)) for maps, labels in shards]
        loss, raw = torch.stack(local).sum(0).tolist()
        rows[0].update(active=0 if arm == "control" else n, weight_flips=d, weight_accepted=n,
                       weight_mass=0 if arm == "control" else n if arm.endswith("1") else d,
                       pair_loss=loss / n, weight_raw=raw / n)
    summary = diagnostics(history, active, flips)
    assert summary["flip_replay"]["dose_sum"] == pytest.approx(1.25*142 - .25 + 3/19)
    assert summary["uniform_replay"]["dose_sum"] == summary["flip_replay"]["dose_sum"]
