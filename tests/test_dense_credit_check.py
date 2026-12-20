"""Small synthetic target runs spanning the first cadence boundary."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from lookwhere import dense_credit_check as audit
from lookwhere.dense_batches import rank_batches, train_order
from lookwhere.dense_credit_labels import pack
from lookwhere.dense_credit_probes import interventions


STEPS = 10


def _run(seed, *, draw_seed=None, clock=lambda i: i // 8):
    train = train_order([SimpleNamespace(id=f"scene-'α/{i}") for i in range(32 * STEPS)], seed)
    rng = np.random.default_rng(seed)
    blocks, history = [], []
    for rank in range(4):
        batches = []
        for i, indices in enumerate(rank_batches(len(train), 32, rank, 4)):
            scores = rng.standard_normal((8, 4, 1369), dtype=np.float32)
            probes = interventions(scores, [train[j].id for j in indices], draw_seed or seed, clock(i))
            losses = np.array([[2, 2, 2] if p.skip else [2, 1, 3 if p.later_changed else 1]
                               for p in probes], dtype=np.float32)
            valid = np.ones(8, np.int32)
            if i == 1 and rank == 0:
                valid.fill(0)
            labels = pack(probes, losses, valid)
            batches.append(labels)
            if rank == 0:
                ex, rp = labels["exchange"], labels["replay"]
                history.append(dict(index=i, local_active=int(np.count_nonzero(ex)),
                                    local_flips=int(np.count_nonzero(ex != rp)), seconds=1.0))
        blocks.append({k: np.concatenate([b[k] for b in batches]) for k in batches[0]})
    return train, blocks, history


@pytest.fixture(scope="module")
def runs():
    return {seed: _run(seed) for seed in (42, 43)}


@pytest.fixture
def panel(monkeypatch, runs):
    monkeypatch.setattr(audit, "STEPS", STEPS)
    return deepcopy(runs[42])


def test_both_seeds_match_measured_draws_and_reject_partial_runs(monkeypatch, runs):
    with pytest.raises(ValueError):
        audit.check_labels(*runs[42])
    monkeypatch.setattr(audit, "STEPS", STEPS)
    for seed, args in runs.items():
        assert audit.check_labels(*args) == seed
        assert sum(x["local_flips"] for x in args[2]) > 0


def test_wrong_clock_and_consistent_wrong_seed(panel):
    for bad in (_run(42, clock=lambda i: i), _run(43, clock=lambda i: 0), _run(42, draw_seed=43)):
        with pytest.raises(ValueError, match="slot"):
            audit.check_labels(*bad)


def test_rank_order_owner_and_rejected_slots(panel):
    train, blocks, history = panel
    with pytest.raises(ValueError, match="slot"):
        audit.check_labels(train, blocks[::-1], history)
    bad = blocks[3]["owner"].copy()
    bad[-1] = (bad[-1] + 1) % 4
    with pytest.raises(ValueError, match="owner"):
        audit.check_labels(train, [*blocks[:3], dict(blocks[3], owner=bad)], history)
    assert history[1]["local_active"] == 0
    step = blocks[0]["step"]
    step[8] = (step[8] + 1) % 72
    blocks[0]["owner"][8] = step[8] // 18
    with pytest.raises(ValueError, match="slot"):
        audit.check_labels(train, blocks, history)


@pytest.mark.parametrize("field", ["local_active", "local_flips"])
def test_matching_totals_cannot_hide_wrong_batch_counts(panel, field):
    train, blocks, history = panel
    i = next(i for i, row in enumerate(history) if row[field] > 0)
    history[i][field], history[1][field] = 0, history[i][field]
    with pytest.raises(ValueError, match="history"):
        audit.check_labels(train, blocks, history)


def test_reject_missing_shards_rows_and_wrong_order(panel):
    train, blocks, history = panel
    for args in ((train, blocks[:-1], history), (train, blocks, history[:-1]),
                 (train[::-1], blocks, history), ([train[1], *train[1:]], blocks, history),
                 (train, blocks, history[::-1])):
        with pytest.raises(ValueError):
            audit.check_labels(*args)
    for field, value in (("step", blocks[1]["step"][:-1]), ("owner", None),
                         ("exchange", blocks[1]["exchange"].astype(float))):
        with pytest.raises(ValueError, match="columns"):
            audit.check_labels(train, [blocks[0], {**blocks[1], field: value}, *blocks[2:]], history)
    blocks[2]["replay"][0] = 0 if blocks[2]["exchange"][0] else 1
    with pytest.raises(ValueError, match="signs"):
        audit.check_labels(train, blocks, history)


def test_history_requires_json_integers(panel):
    train, blocks, history = panel
    for field in ("index", "local_active", "local_flips"):
        for value in (False, float(history[0][field]), None):
            with pytest.raises(ValueError, match="history"):
                audit.check_labels(train, blocks, [{**history[0], field: value}, *history[1:]])
