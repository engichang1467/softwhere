"""D3 denial and synthetic dispatch tests. Never run a fit or restore a real model."""
import json
from types import SimpleNamespace

import pytest
import torch

from tools import d3_reader as d
from textaware import pilot, train


@pytest.fixture
def proposed(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setattr(train, "get_amp_dtype", lambda device: torch.bfloat16)
    monkeypatch.setattr(d, "APPROVED_PLAN", d.commitment())
    root = tmp_path.resolve()
    args = d.options(root, root/"lookwhere_dinov2.pt", root/"cache", root/"out", 42, d.commitment(), "a"*64)
    ctx = SimpleNamespace(rank=0, local_rank=0, world_size=4, enabled=True,
                          device=SimpleNamespace(type="tpu"))
    return args, ctx


def test_plan_only(capsys, monkeypatch):
    monkeypatch.setattr(train, "init_distributed", lambda *a: pytest.fail("initialized"))
    monkeypatch.setenv("D3_APPROVAL", d.commitment())
    d.main([])
    record = json.loads(capsys.readouterr().out)
    assert not record["enabled"] and not record["scientific_release"]
    for cmd in (["prepare","--seed","42"], ["verify"]):
        with pytest.raises(ValueError, match="disabled"):
            d.main(cmd)


def test_public_smoke_stays_bounded():
    with pytest.raises(SystemExit):
        train.parse_args(["--data-dir","unused","--llm",d.QWEN4B,
                          "--lookwhere-checkpoint","unused","--arms","B","--max-steps","128"])


@pytest.mark.parametrize(("key","value"), [
    ("seed",44), ("seed",42.0), ("engineering",True), ("max_steps",129),
    ("arms",["D"]), ("llm","qwen3-1.7b"), ("connector_type","mlp"),
    ("trainable_precision","bf16"), ("d3_approval","b"*64), ("grad_acc_steps",4),
    ("topk_patches",71), ("selection_mode","question_aware"), ("resume","old"),
    ("distill_only",True), ("check_answer_every",None),
])
def test_refuse_before_dataset(proposed, key, value, monkeypatch):
    args, ctx = proposed
    setattr(args,key,value)
    monkeypatch.setattr(d,"inputs",lambda *a: pytest.fail("read inputs"))
    with pytest.raises(ValueError):
        pilot.run_pilot(args,ctx)


def test_proposed_runtime(proposed,monkeypatch):
    args,ctx = proposed
    monkeypatch.setattr(d,"inputs",lambda *a: "a"*64)
    for seed in (42,43):
        args.seed=seed
        d.validate_preparation(args,ctx)
        d.verify_fit_digest(args)
        assert args.batch_size*args.grad_acc_steps==256
        assert args.grad_acc_steps*args.max_steps==8192
        assert train.build_model_config(args).llm_revision == d.QWEN4B_REVISION
    monkeypatch.setattr(d,"inputs",lambda *a: "b"*64)
    with pytest.raises(ValueError, match="wrong fit"):
        d.verify_fit_digest(args)


@pytest.mark.parametrize(("key","value"),[("world_size",1),("enabled",False),("local_rank",1)])
def test_topology(proposed,key,value):
    args,ctx=proposed
    setattr(ctx,key,value)
    with pytest.raises(ValueError, match="four local"):
        d.validate_preparation(args,ctx)


def test_changed_plan(proposed,monkeypatch):
    args,ctx=proposed
    monkeypatch.setitem(d.OPTIONS,"batch_size",16)
    with pytest.raises(ValueError, match="disabled"):
        d.validate_preparation(args,ctx)


def test_wrong_seed_directory(proposed,tmp_path):
    args,ctx=proposed
    folder=tmp_path/"out"/"seed-42"
    folder.mkdir(parents=True)
    (folder/"protocol.json").write_text("{}")
    with pytest.raises(ValueError, match="unrelated"):
        d.validate_preparation(args,ctx)


def test_installed_comparison():
    tensor=torch.ones(2)
    model=SimpleNamespace(resampler=torch.nn.Module(),xattn_blocks=torch.nn.Module(),
                          media_marker_delta=torch.nn.Parameter(tensor.clone()))
    state={"trainable_precision":{"names":["media_marker_delta"]},"media_marker_delta":tensor}
    d.installed(model,state)
    for corrupt in (tensor+1,tensor.bfloat16()):
        with pytest.raises(ValueError, match="mismatch"):
            d.installed(model,dict(state,media_marker_delta=corrupt))


def test_no_legacy_implicit_recovery(proposed,tmp_path):
    args,ctx=proposed
    folder=tmp_path/"out"/"seed-42"
    folder.mkdir(parents=True)
    (folder/"selector.pt").write_bytes(b"legacy")
    with pytest.raises(ValueError,match="incomplete"):
        d.validate_preparation(args,ctx)


def test_half_pair_rejected():
    from tools import audit_d3_candidates
    with pytest.raises(ValueError,match="exactly two readers"):
        audit_d3_candidates.verify_pair({"42":{}})


def test_source_receipt_replaced(tmp_path):
    source = tmp_path/"lookwhere_dinov2.pt"
    source.write_text("fixture")
    with pytest.raises(ValueError,match="file identity"):
        d.inputs(tmp_path,source,tmp_path)


def test_complete_fit_tokens_once_without_images(monkeypatch):
    indices=[]
    class Fixture:
        def __len__(self):
            return 10
        def tokens(self,i):
            indices.append(i)

    monkeypatch.setattr(d,"recipe",lambda: {"fit_pairs":5})
    for rank in range(4):
        d.check_fit_partition(Fixture(),rank,4)
    assert sorted(indices)==list(range(10))
    monkeypatch.setattr(d,"recipe",lambda: {"fit_pairs":6})
    with pytest.raises(ValueError, match="pair count"):
        d.check_fit_partition(Fixture(),0,4)


def test_collective_denial(monkeypatch):
    monkeypatch.setattr(d, "verify_fit_digest",lambda *a: (_ for _ in ()).throw(ValueError()))
    votes=[]
    def vote(value):
        votes.append(value.item())
        return torch.tensor(3)
    monkeypatch.setattr(train,"all_reduce_sum",vote)
    with pytest.raises(ValueError,match="preflight failed"):
        d.preflight(None,SimpleNamespace(device="cpu",world_size=4))
    assert votes==[0]
