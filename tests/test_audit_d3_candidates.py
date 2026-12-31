"""No training. Use a synthetic file boundary to exercise a future D3 verifier."""
from hashlib import sha256
import json

import pytest
import torch

pytest.importorskip("transformers")

from tools import audit_d3_candidates as d


def fixture(seed=42, accumulation=4):
    def digest(name):
        return sha256((name if name in ("teacher", "manifest") else str(seed)+name).encode()).hexdigest()
    pins = {key: digest(key) for key in ("protocol","config","checkpoint","teacher","manifest","selector","history")}
    common = dict(seed=seed, dataset="refcoco", batch_size=64, grad_acc_steps=accumulation,
                  distill_steps=600, max_steps=128, max_seq_len=128, cross_attn_every_n_layers=4,
                  xattn_heads=8, xattn_head_dim=64, lr=1e-4, weight_decay=.01, warmup_ratio=.1,
                  max_grad_norm=1., engineering=False)
    settings = dict(**common, llm=d.QWEN4B, arm="B", selection_mode="image_only",
                    connector_type="gated", trainable_precision="fp32", fixed_padding=True,
                    head_digest=pins["selector"])
    p = dict(**common, **d.PINNED, llm_revision=d.QWEN4B_REVISION,
             teacher=pins["teacher"], manifest=pins["manifest"], device_type="tpu",
             world_size=4, sites=72, maps=4, distance=2, variant="v10", aggregation="max",
             effective_batch=64*accumulation)
    gates = {f"{i}.{key}_gate": torch.ones(1) for i in range(9) for key in ("attn","ff")}
    names = ["resampler.head"]+[f"xattn_blocks.{k}" for k in gates]+["media_marker_delta"]
    opts = dict(param_groups=[dict(lr=1e-4, params=list(range(len(names))))],
                state={i:dict(step=128, exp_avg=torch.zeros(1), exp_avg_sq=torch.ones(1))
                       for i in range(len(names))})
    state = dict(llm_model_name=d.NAME, llm_revision=d.QWEN4B_REVISION,
                 pilot=dict(seed=seed, arm="B", selector_sha256=pins["selector"]),
                 step=128*accumulation, grad_acc_steps=accumulation,
                 schedule=dict(p, dtype="torch.bfloat16", arm="B", selection="image_only",
                               audit=p["manifest"], head=pins["selector"], updates=128, fixed_padding=True),
                 trainable_precision=dict(master="fp32", origin="fresh", version=1, names=names),
                 optimizer=opts, lr_scheduler=dict(last_epoch=128, _last_lr=[1e-4]),
                 xattn_blocks=gates, resampler={"head":torch.ones(1)}, media_marker_delta=torch.zeros(1))
    return pins, p, settings, state


def test_external_manifest_and_pair():
    pins = {str(i):fixture(i)[0] for i in (42,43)}
    d.verify_pair(pins)
    for k in pins["42"]:
        bad = dict(pins["43"])
        bad[k] = "e"*64 if k in ("teacher","manifest") else pins["42"][k]
        with pytest.raises(ValueError):
            d.verify_pair({"42":pins["42"],"43":bad})
    with pytest.raises(ValueError):
        d.verify_pair({"42":pins["42"]})


@pytest.mark.parametrize("accumulation", [1, 4, 8])
def test_microsteps_derived(accumulation):
    pins, p, conf, state = fixture(accumulation=accumulation)
    assert d.plan(p, conf, 42, pins) == 128*accumulation
    assert d.verify_state(state, p, 42, pins) == 20


@pytest.mark.parametrize("bad", [dict(engineering=True),dict(max_steps=2),dict(max_steps=2000),
                                  dict(seed=43),dict(effective_batch=64),dict(world_size=1),
                                  dict(llm_model_name="Qwen/Qwen3-1.7B"),dict(llm_revision="legacy"),
                                  dict(sites=128),dict(maps=8),dict(distance=1)])
def test_no_inherited_gate(bad):
    pins, p, settings, _ = fixture()
    with pytest.raises(ValueError):
        d.plan(dict(p,**bad),settings,42,pins)


@pytest.mark.parametrize("bad", ["promoted","missing","negative","dtype","nonfinite","step","seed","gates","schedule","order"])
def test_tampering(bad):
    pins, p, settings, s = fixture()
    opt = s["optimizer"]["state"][0]
    if bad == "promoted": s["trainable_precision"]["origin"] = "converted"
    if bad == "missing": opt.pop("exp_avg")
    if bad == "negative": opt["exp_avg_sq"].fill_(-1)
    if bad == "dtype": s["media_marker_delta"] = torch.zeros(1,dtype=torch.bfloat16)
    if bad == "nonfinite": opt["exp_avg"].fill_(float("nan"))
    if bad == "step": s["step"] -= 1
    if bad == "seed": s["pilot"]["seed"] = 43
    if bad == "gates": s["trainable_precision"]["names"].pop(2)
    if bad == "schedule": s["schedule"]["dtype"] = "torch.float32"
    if bad == "order": s["optimizer"]["param_groups"][0]["params"].reverse()
    with pytest.raises(ValueError):
        d.verify_state(s,p,42,pins)


def test_evidence_roundtrip_and_extra_checkpoint(tmp_path):
    p, protocol, conf, state = fixture()
    seed = tmp_path/"seed-42"
    arm = seed/"seed-42-B"
    arm.mkdir(parents=True)
    (seed/"selector.pt").write_bytes(b"42selector")
    files = dict(config=arm/"config.json", protocol=seed/"protocol.json",
                 history=arm/"metrics.jsonl", checkpoint=arm/"checkpoint_512.pt")
    files["config"].write_text(json.dumps(dict(args=conf)))
    files["protocol"].write_text(json.dumps(protocol))
    files["history"].write_text("".join(json.dumps({"train/step":i})+"\n" for i in range(1,129)))
    torch.save(state,files["checkpoint"])
    p.update({k:d._sha(path) for k,path in files.items()})
    assert d.audit_one(tmp_path,42,p)[1] == 20
    (arm/"checkpoint_513.pt").touch()
    with pytest.raises(ValueError,match="after cap"):
        d.audit_one(tmp_path,42,p)
    files["history"].write_text("{}\n")
    with pytest.raises(ValueError,match="identity"):
        d.audit_one(tmp_path,42,p)
