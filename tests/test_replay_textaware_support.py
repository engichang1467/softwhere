"""Disjoint, synthetic rank checks without network, model weights or accelerator access."""
from contextlib import nullcontext
import json
from types import SimpleNamespace

import pytest
import torch

from tools import replay_textaware_support as replay
from tools import report_textaware_support as audit


def _example(i, seed=42, tag="LC"):
    questions = [{"question": f"secret prompt {i}/{q}", "answer": f"answer{q}"} for q in (0, 1)]
    pair = [dict(scores={k: [-1.-i-q, -2.] for k in ("MN", "SN", "MR", "SR", "T")},
                 sites=[74*(j//18)+2*(j % 18)+q for j in range(72)], tokens=[1, 1]) for q in range(2)]
    prior = [dict(question=q, condition=c, budget=0 if c == "question_only" else 72, sites=pair[j]["sites"] if c != "question_only" else [],
                  reference_tokens=1, reference_logp=pair[q]["scores"]["MN"][0])
             for q in (0, 1) for c, j in (("matched", q), ("swapped", 1-q), ("question_only", q))]
    return (dict(questions=questions, sha256=f"{i:064x}"),
            dict(questions=questions, sha256=f"{i:064x}", index=i, seed=seed, arm=tag, results=prior), pair)


def test_private_rank_roundtrip(tmp_path, monkeypatch):
    examples, previous, expected = zip(*(_example(i) for i in range(64)))
    reg = audit.registration("LC", 42, "a"*64, "b"*64)
    opts = SimpleNamespace(result=tmp_path, root=tmp_path)
    monkeypatch.setattr(replay, "_crop", lambda x, root, dev: int(x["sha256"], 16))
    monkeypatch.setattr(replay, "evaluate_pair", lambda m, p, image, q: expected[image])
    monkeypatch.setattr(replay, "amp_autocast", lambda _: nullcontext())
    monkeypatch.setattr(replay, "synchronize", lambda _: None)
    monkeypatch.setattr(replay.dist, "barrier", lambda: None)
    # Rank zero commits last. Simulate its outer launcher wall timing separately.
    real_complete = replay.complete
    monkeypatch.setattr(replay, "complete", lambda *a, **kw: real_complete(*a, start=kw["start"] - 1.))
    for rank in (3, 1, 2, 0):
        ctx = SimpleNamespace(rank=rank, device=torch.device("cpu"), is_main=rank == 0)
        replay.score(opts, None, None, reg, examples, previous, ctx)
        path = tmp_path / f"rank-{rank}.jsonl"
        assert "secret prompt" not in path.read_text() and "answer0" not in path.read_text()
        assert [json.loads(row)["index"] for row in path.read_text().splitlines()] == list(range(rank, 64, 4))
    assert audit.complete(tmp_path, reg, previous) == list(expected)
    record = json.loads((tmp_path/"complete.json").read_text())
    assert record["sequence_scores"] == 1280 and record["questions"] == 128
    with pytest.raises(FileExistsError):
        replay.score(opts, None, None, reg, examples, previous, ctx)


@pytest.mark.parametrize("key", ["MN", "SN", "T"])
def test_disagree_with_previous_true_score(key):
    _, prior, pair = _example(0)
    pair[0]["scores"][key][0] -= 1e-6
    with pytest.raises(ValueError):
        replay.check_scores(pair, prior)


@pytest.mark.parametrize("change", ["k", "duplicate", "index"])
def test_previous_scores_require_unique_slots_at_correct_budget(change):
    _, prior, pair = _example(0)
    if change == "k":
        prior["results"][0]["budget"] = 136
    elif change == "index":
        prior["results"][0]["question"] = False
    else:
        prior["results"].append(prior["results"][0])
    with pytest.raises(ValueError):
        replay.check_scores(pair, prior)


@pytest.mark.parametrize("key", ["MR", "SR", "SN"])
@pytest.mark.parametrize("missing", ["answer", "foil"])
def test_no_incomplete_scores(key, missing):
    _, prior, pair = _example(0)
    if missing == "answer":
        del pair[0]["scores"][key]
    else:
        pair[0]["scores"][key].pop()
    with pytest.raises(ValueError):
        replay.check_scores(pair, prior)
