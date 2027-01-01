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
    model=SimpleNamespace(training=False,resampler=torch.nn.Module(),xattn_blocks=torch.nn.Module(),
                          media_marker_delta=torch.nn.Parameter(tensor.clone()))
    state={"trainable_precision":{"names":["media_marker_delta"]},"media_marker_delta":tensor}
    d.installed(model,state,torch.device("cpu"))
    for corrupt in (tensor+1,tensor.bfloat16()):
        with pytest.raises(ValueError, match="mismatch"):
            d.installed(model,dict(state,media_marker_delta=corrupt),torch.device("cpu"))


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


@pytest.mark.parametrize("stamp", [None, "c"*64])
@pytest.mark.parametrize("fn", ["distill","align","cold"])
def test_direct_dispatch_without_approval(stamp,fn):
    args=SimpleNamespace(seed=42, llm=d.QWEN4B, engineering=False)
    if stamp:
        args.d3_approval=stamp
    with pytest.raises(ValueError,match="disabled"):
        if fn=="distill":
            pilot.distill(args,None,None,None,None,None)
        elif fn=="align":
            train.run_alignment(args,None)
        else:
            d.cold(None,42,{},None,None)


def test_copied_plan_is_not_a_preparation_context(proposed):
    args,ctx=proposed
    with pytest.raises(ValueError,match="context"):
        train.run_alignment(args,ctx)
    with pytest.raises(ValueError,match="context"):
        d.cold(None,42,{},None,ctx)


def test_rank_digest_and_vote(monkeypatch):
    ctx=SimpleNamespace(device="cpu",world_size=4)
    monkeypatch.setattr(train,"all_reduce_sum",lambda x:4*x)
    d.consensus(ctx,{"seed":42})
    monkeypatch.setattr(train,"all_reduce_sum",lambda x:4*x-1 if x.ndim==0 else 4*x)
    with pytest.raises(ValueError, match="rank commitment"):
        d.consensus(ctx,{"seed":42})
    monkeypatch.setattr(train,"all_reduce_sum",lambda x:4*x+1 if x.ndim==1 else 4*x)
    with pytest.raises(ValueError, match="rank commitment"):
        d.consensus(ctx,{"seed":43})


def _fixture(step, alignment):
    # Advance only the scalar scheduler, with no fitted model or gradient data.
    import warnings
    value=torch.nn.Parameter(torch.ones(2))
    opt=torch.optim.AdamW([value],lr=1e-4,weight_decay=0.)
    sched=train.build_lr_scheduler(opt,128 if alignment else 600,.03,1e-4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",UserWarning)
        for _ in range(step):
            sched.step()
    optimized=opt.state_dict()
    optimized["state"][0]=dict(step=torch.tensor(float(step)),exp_avg=torch.zeros(2),
                               exp_avg_sq=torch.ones(2))
    if not alignment:
        return dict(step=step,optimizer=optimized,scheduler=sched.state_dict(),head={"a":value.detach()},head_order=["a"])
    return dict(step=64*step,optimizer=optimized,lr_scheduler=sched.state_dict(),
                trainable_precision=dict(version=1,master="fp32",origin="fresh",names=["media_marker_delta"]),
                media_marker_delta=value.detach())


@pytest.mark.parametrize(("alignment","step"),[(False,1),(False,18),(False,32),(False,600),
                                              (True,1),(True,3),(True,32),(True,128)])
def test_restart_validates_actual_schedules_and_moments(alignment,step):
    from copy import deepcopy
    valid=_fixture(step,alignment)
    d.validate_restart(valid,alignment=alignment)
    for fault in ("betas","decay","horizon","moment","clock"):
        evil=deepcopy(valid)
        group=evil["optimizer"]["param_groups"][0]
        scheduler=evil["lr_scheduler" if alignment else "scheduler"]
        if fault=="betas":
            group["betas"]=(.8,.99)
        if fault=="decay":
            group["weight_decay"]=.1
        if fault=="horizon":
            scheduler["_schedulers"][1]["T_max"]+=1
        if fault=="moment":
            evil["optimizer"]["state"][0]["exp_avg_sq"][0]=-1
        if fault=="clock":
            scheduler["_schedulers"][0]["last_epoch"]+=1
        with pytest.raises(ValueError):
            d.validate_restart(evil,alignment=alignment)
    if alignment:
        valid["trainable_precision"]["origin"]="promoted"
        with pytest.raises(ValueError,match="fresh FP32"):
            d.validate_restart(valid,alignment=True)
        del valid["trainable_precision"]
        with pytest.raises(ValueError,match="fresh FP32"):
            d.validate_restart(valid,alignment=True)


def test_paired_cold_readback_and_cleanup(proposed,monkeypatch,tmp_path):
    import textaware.evaluate as ev
    _,ctx=proposed
    ctx.device=torch.device("cpu")
    ctx.is_main=True
    monkeypatch.setattr(d,"topology",lambda context:None)
    monkeypatch.setattr(train,"init_distributed",lambda dev:ctx)
    monkeypatch.setattr(train,"all_reduce_sum",lambda x:x*4)
    monkeypatch.setattr(train,"cleanup_distributed",lambda:None)
    monkeypatch.setattr(pilot,"barrier",lambda *a:None)
    monkeypatch.setenv("WORLD_SIZE","4")
    monkeypatch.setenv("LOCAL_WORLD_SIZE","4")
    got=[]
    pins={}
    for seed in (42,43):
        state=_fixture(128,True)
        state["schedule"]={"d3_approval":d.APPROVED_PLAN,"fit_digest":"a"*64}
        file=tmp_path/f"{seed}.pt"
        torch.save(state,file)
        pins[str(seed)]={"teacher":d.TEACHER,"manifest":d.AUDIT,"checkpoint":d.digest(file),
                         **{k:d.hashlib.sha256(f"{seed}-{k}".encode()).hexdigest()
                            for k in ("protocol","config","history","selector")}}
    pin_file=tmp_path/"pins.json"
    pin_file.write_text(json.dumps(pins))
    ns=SimpleNamespace(pins=pin_file,pins_sha256=d.digest(pin_file),output=tmp_path,teacher=None,
                       cache=tmp_path,data=tmp_path)
    monkeypatch.setattr(d,"candidate",lambda *a: "same_signature")
    monkeypatch.setattr(d,"inputs",lambda *a: "a"*64)

    def spec(args,seed,arm,teacher,*,update):
        assert arm=="B" and teacher==d.TEACHER and update==128
        return (SimpleNamespace(text_config=None),tmp_path/f"{seed}.pt",
                {"selector_sha256":pins[str(seed)]["selector"]},8192,{"grad_acc_steps":64})

    def restore(record,device,*,precision):
        assert precision=="fp32"
        got.append(record[1].name)
        m=torch.nn.Module()
        m.resampler=torch.nn.Module()
        m.xattn_blocks=torch.nn.Module()
        m.media_marker_delta=torch.nn.Parameter(torch.ones(2))
        return m.eval(),None

    monkeypatch.setattr(ev,"checkpoint_spec",spec)
    monkeypatch.setattr(ev,"restore",restore)
    d.verify(ns)
    assert got==["42.pt","43.pt"] and d._ACTIVE.get() is None
    ns.pins_sha256="0"*64
    with pytest.raises(ValueError):
        d.verify(ns)


@pytest.mark.parametrize("mode",["pilot","distill","align"])
def test_internal_false_smoke_rejected(proposed,monkeypatch,mode):
    args,ctx=proposed
    del args.d3_approval
    args.engineering=True
    ctx.world_size=1
    monkeypatch.setenv("WORLD_SIZE","1")
    with pytest.raises(ValueError,match="smoke schedule"):
        if mode=="distill":
            pilot.distill(args,ctx,None,None,None,None)
        elif mode=="align":
            train.run_alignment(args,ctx)
        else:
            pilot.run_pilot(args,ctx)


def test_genuine_legacy_smoke_stays_available(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE","1")
    args=train.parse_args(["--data-dir","unused","--llm",d.QWEN4B,
                           "--lookwhere-checkpoint","lookwhere_dinov2.pt","--arms","A","B","C","D","X",
                           "--distill-steps","2","--max-steps","2","--engineering","--batch-size","1",
                           "--grad-acc-steps","1","--stop-after-updates","1"])
    assert not train._d3(args,SimpleNamespace(world_size=1))
    with pytest.raises(ValueError,match="smoke"):
        train._d3(args,SimpleNamespace(world_size=4))


def test_wrong_device_and_training_mode():
    m=torch.nn.Module()
    m.resampler=torch.nn.Module()
    m.xattn_blocks=torch.nn.Module()
    m.media_marker_delta=torch.nn.Parameter(torch.ones(2))
    row=_fixture(128,True)
    with pytest.raises(ValueError,match="evaluation"):
        d.installed(m,row,torch.device("cpu"))
    d.installed(m.eval(),row,torch.device("cpu:0"))
    with pytest.raises(ValueError,match="mismatch"):
        d.installed(m,row,torch.device("meta"))


def test_reordered_head_moments_and_integral_counter():
    import copy
    state=_fixture(32,False)
    model=torch.nn.Module()
    model.a=torch.nn.Parameter(torch.ones(2))
    model.b=torch.nn.Parameter(torch.zeros(2))
    state["head"]["b"]=torch.zeros(2)
    state["head_order"].append("b")
    opt=state["optimizer"]
    opt["param_groups"][0]["params"].append(1)
    opt["state"][1]=copy.deepcopy(opt["state"][0])
    opt["state"][1]["exp_avg"].fill_(1.)
    d.validate_restart(state,alignment=False,live_head=model)
    state["head"]=dict(reversed(state["head"].items()))
    state["head_order"].reverse()
    opt["state"][0], opt["state"][1] = opt["state"][1], opt["state"][0]
    with pytest.raises(ValueError,match="live distillation"):
        d.validate_restart(state,alignment=False,live_head=model)
    for change in ("id","key","step"):
        s=_fixture(32,False)
        opt=s["optimizer"]
        if change=="id":
            opt["param_groups"][0]["params"]=[False]
        if change=="key":
            opt["state"]={0.:opt["state"][0]}
        if change=="step":
            opt["state"][0]["step"]=torch.tensor(32)
        with pytest.raises(ValueError):
            d.validate_restart(s,alignment=False)
