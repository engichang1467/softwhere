"""Keep the two bounded RefCOCO decoder paths out of larger evaluations."""

from types import SimpleNamespace

import pytest

from textaware import distributed_refcoco, evaluate_pathways
from textaware.config import DEFAULT_LLM, LLM_NAMES, NEMOTRON, QWEN4B
from textaware.evaluate import require_full_evaluation_reader


def test_reference_protocol_remains_eligible():
    require_full_evaluation_reader({})
    require_full_evaluation_reader({"llm_model_name": LLM_NAMES[DEFAULT_LLM]})


@pytest.mark.parametrize("alias", [QWEN4B, NEMOTRON])
@pytest.mark.parametrize("runner", [evaluate_pathways, distributed_refcoco])
def test_alternate_runners_reject_smoke_decoder_before_restore(
    monkeypatch, tmp_path, alias, runner
):
    protocol = {
        "dataset": "refcoco",
        "engineering": True,
        "manifest": "audit",
        "llm_model_name": LLM_NAMES[alias],
    }
    monkeypatch.setattr(runner, "digest", lambda _: "audit")
    monkeypatch.setattr(runner, "checkpoint_spec", lambda *a, **kw: (None, None, {}, 2, protocol))
    monkeypatch.setattr(runner, "restore", lambda *a, **kw: pytest.fail("unexpected restore"))
    if runner is distributed_refcoco:
        args = SimpleNamespace(
            data_dir=tmp_path, lookwhere_checkpoint=tmp_path / "unused",
            seeds=[42], arms=["B"], split="engineering", update=2,
        )
        with pytest.raises(ValueError, match="one-image"):
            runner._register(args, None, None)
    else:
        monkeypatch.setattr(runner, "load_manifest", lambda *a: [])
        monkeypatch.setattr(runner, "donor_plan", lambda rows: ([], []))
        with pytest.raises(ValueError, match="one-image"):
            runner.main([
                "--pilot", str(tmp_path), "--data-dir", str(tmp_path),
                "--output", str(tmp_path / "results"), "--lookwhere-checkpoint", "unused",
                "--seeds", "42", "--arms", "B", "--split", "engineering", "--update", "2",
            ])
    assert not (tmp_path / "results").exists()
