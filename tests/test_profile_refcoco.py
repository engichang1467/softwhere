import pytest

pytest.importorskip("torch")

from tools.profile_refcoco import check_protocol, options


def test_pinned_inputs_and_fresh_folder(tmp_path):
    a = ["--pilot", str(tmp_path / "run"), "--data-dir", str(tmp_path / "data"),
         "--lookwhere-checkpoint", "teacher", "--seed", "42", "--arm", "C",
         "--update", "128", "--checkpoint-sha256", "d" * 64, "--output"]
    assert options(a + [str(tmp_path / "trace")]).update == 128
    assert options(["X" if arg == "C" else arg for arg in a] + [str(tmp_path / "trace")]).arm == "X"
    for suffix in ("data/c", "run/a", "."):
        with pytest.raises(SystemExit):
            options(a + [str(tmp_path / suffix)])
    a[-2] = "invalid"
    with pytest.raises(SystemExit):
        options(a + [str(tmp_path / "trace")])


def test_profile_requires_original_audit_and_batch():
    p = dict(dataset="refcoco", manifest="x", device_type="tpu", world_size=4, engineering=False,
             batch_size=64, grad_acc_steps=4, effective_batch=256, distill_steps=600, max_steps=2000)
    assert check_protocol(p, False, "x") == 16
    for k, v in dict(dataset="other", manifest="z", device_type="cuda", world_size=1, engineering=True,
                     batch_size=60, grad_acc_steps=3, effective_batch=64, distill_steps=2, max_steps=128).items():
        with pytest.raises(ValueError):
            check_protocol(dict(p, **{k: v}), False, "x")


@pytest.mark.parametrize("arm", ["C", "X"])
def test_profile_routes_donor_only_during_x_training(tmp_path, monkeypatch, arm):
    """Exercise prepare, restore, fixed collation and RegionModel.forward without weights."""
    from types import SimpleNamespace
    import torch
    pytest.importorskip("transformers")
    pytest.importorskip("datasets")
    from textaware import evaluate, refcoco
    from textaware.config import LLM_NAMES, QWEN3_REVISION
    from textaware.model import TextAwareForConditionalGeneration as Base
    from textaware.region_model import RegionModel
    from tools.profile_refcoco import prepare

    p = dict(dataset="refcoco", manifest="x", teacher="x", engineering=True, world_size=4,
             device_type="tpu", max_seq_len=8, batch_size=4, grad_acc_steps=1,
             effective_batch=4, llm_revision=QWEN3_REVISION)
    identity = dict(arm=arm, selector_sha256="head")
    schedule = dict(dataset="refcoco", audit="x", teacher="x", engineering=True,
                    arm=arm, head="head", grad_acc_steps=1)
    spec = (SimpleNamespace(selection_mode="question_aware", connector_type="mlp",
                            llm_model_name=LLM_NAMES["qwen3"], llm_revision=QWEN3_REVISION),
            tmp_path/"model", identity, 1, p)
    args = SimpleNamespace(seed=42, arm=arm, lookwhere_checkpoint=tmp_path/"teacher",
                           update=1, data_dir=tmp_path, engineering=True, checkpoint_sha256="x")
    ctx = SimpleNamespace(device=torch.device("cpu"), rank=0, world_size=4)
    tok = SimpleNamespace(pad_token_id=0)
    monkeypatch.setattr(evaluate, "checkpoint_spec", lambda *a, **kw: spec)
    monkeypatch.setattr(evaluate, "load_state_dict_cpu", lambda _: dict(step=1, schedule=schedule))
    monkeypatch.setattr(evaluate, "load_trainable", lambda *a, **kw: None)
    monkeypatch.setattr(evaluate, "FlamingoProcessor", lambda _: SimpleNamespace(tokenizer=tok))
    monkeypatch.setattr(refcoco, "digest", lambda _: "x")

    def init(self, config):
        torch.nn.Module.__init__(self)
        self.config = config
        self._image_token_id = 1
        self.language_model = SimpleNamespace(activation_checkpointing_enable=lambda **kw: None)

    monkeypatch.setattr(Base, "__init__", init)
    monkeypatch.setattr(Base, "setup_tokenizer", lambda *a: None)
    monkeypatch.setattr(Base, "configure_trainable_parameters", lambda _: [torch.ones(1)])
    monkeypatch.setattr(Base, "forward", lambda self, **kwargs: kwargs)
    row = dict(input_ids=torch.tensor([1, 2, 3]), attention_mask=torch.ones(3, dtype=torch.long),
               question_mask=torch.tensor([False, True, False]), labels=torch.tensor([-100, -100, 3]),
               pixel_values=torch.ones(3, 4, 4))
    if arm == "X":
        row.update(selector_input_ids=torch.tensor([1, 9]), selector_attention_mask=torch.ones(2, dtype=torch.long),
                   selector_question_mask=torch.tensor([False, True]))
    monkeypatch.setattr(refcoco, "Alignment", lambda *a: [row] * 32)
    model, batches, _ = prepare(args, ctx)
    assert len(batches) == 8 and model.training
    assert type(model) is (RegionModel if arm == "X" else Base)
    captured = model(**batches[0])
    assert captured["input_ids"][0, 1] == 2
    assert not any(k.startswith("selector_") for k in captured)
    if arm == "X":
        assert captured["question_mask"].ids[0, 1] == 9
        row.pop("selector_input_ids")
        with pytest.raises(ValueError, match="Missing donor prompt"):
            prepare(args, ctx)
    else:
        assert torch.equal(captured["question_mask"], batches[0]["question_mask"])
        with pytest.raises(ValueError, match="arm X"):
            evaluate.restore(spec, ctx.device, donor_prompt=True)
    assert type(evaluate.restore(spec, ctx.device)[0]) is Base
