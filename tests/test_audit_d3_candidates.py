"""No training. Use a synthetic file boundary to exercise a future D3 verifier."""
from hashlib import sha256
import json

import pytest
import torch

pytest.importorskip("transformers")

from tools import audit_d3_candidates as d


def fixture(seed=42, accumulation=4, warmup=.1):
    def digest(name):
        return sha256((name if name in ("teacher", "manifest") else str(seed)+name).encode()).hexdigest()
    pins = {key: digest(key) for key in ("protocol","config","checkpoint","teacher","manifest","selector","history")}
    common = dict(seed=seed, dataset="refcoco", batch_size=64, grad_acc_steps=accumulation,
                  distill_steps=600, max_steps=128, max_seq_len=128, cross_attn_every_n_layers=4,
                  xattn_heads=8, xattn_head_dim=64, lr=1e-4, weight_decay=.01, warmup_ratio=warmup,
                  max_grad_norm=1., engineering=False)
    settings = dict(**common, llm=d.QWEN4B, arm="B", selection_mode="image_only",
                    connector_type="gated", trainable_precision="fp32", fixed_padding=True,
                    diversity_loss_weight=0., head_digest=pins["selector"], nms_min_dist=2, softwhere_variant="v10",
                    softwhere_agg="max", check_answer_every=8)
    p = dict(**common, **d.PINNED, llm_revision=d.QWEN4B_REVISION,
             teacher=pins["teacher"], manifest=pins["manifest"], device_type="tpu",
             world_size=4, sites=72, maps=4, distance=2, variant="v10", aggregation="max",
             effective_batch=64*accumulation)
    gates = {f"{i}.{key}_gate": torch.ones(1) for i in range(9) for key in ("attn","ff")}
    names = ["resampler.head"]+[f"xattn_blocks.{k}" for k in gates]+["media_marker_delta"]
    end = common["lr"]*.01
    steps = int(128*warmup)
    cosine = dict(T_max=128-steps, last_epoch=128-steps, base_lrs=[1e-4], eta_min=end, _last_lr=[end])
    scheduler = (dict(last_epoch=128, _last_lr=[end], _milestones=[steps],
                      _schedulers=[dict(total_iters=steps, start_factor=1e-8/1e-4,
                                        end_factor=1., base_lrs=[1e-4]), cosine])
                 if steps else cosine)
    opts = dict(param_groups=[dict(lr=end, initial_lr=1e-4, weight_decay=.01,
                                   eps=1e-8, betas=(.9,.999), amsgrad=False, maximize=False, params=list(range(len(names))))],
                state={i:dict(step=torch.tensor(128.), exp_avg=torch.zeros(1), exp_avg_sq=torch.ones(1))
                       for i in range(len(names))})
    state = dict(llm_model_name=d.NAME, llm_revision=d.QWEN4B_REVISION,
                 pilot=dict(seed=seed, arm="B", selector_sha256=pins["selector"]),
                 step=128*accumulation, grad_acc_steps=accumulation,
                 schedule=dict(p, diversity_loss_weight=0., dtype="torch.bfloat16", arm="B", selection="image_only",
                               audit=p["manifest"], head=pins["selector"], updates=128, fixed_padding=True),
                 trainable_precision=dict(master="fp32", origin="fresh", version=1, names=names),
                 optimizer=opts, lr_scheduler=scheduler,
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
    assert len(d.verify_state(state, p, 42, pins)) == 20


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
    resolved = dict(llm_model_name=d.NAME, llm_revision=d.QWEN4B_REVISION, num_foveal_tokens=4,
                    softwhere_topk_patches=72, softwhere_nms_min_dist=2, softwhere_variant="v10",
                    softwhere_agg="max", selection_mode="image_only", connector_type="gated",
                    trainable_precision="fp32", cross_attn_every_n_layers=4, xattn_num_heads=8,
                    xattn_head_dim=64)
    files["config"].write_text(json.dumps(dict(args=conf, model_config=resolved)))
    files["protocol"].write_text(json.dumps(protocol))
    logs = []
    for i in range(1,129):
        entry = {"train/step":i, "train/loss":1., "train/grad_norm":2., "train/lr":d.logged_rate(i,protocol),
                 "train/visual_length":72, "train/trainable_parameters":20}
        if i in (1,128):
            entry["train/parameter_delta_l2"] = .1
        if i == 1 or i % 8 == 0:
            entry.update({"probe/attention_gate":1., "probe/answer_head_grad":1.})
        logs.append(json.dumps(entry)+"\n")
    files["history"].write_text("".join(logs))
    torch.save(state,files["checkpoint"])
    p.update({k:d._sha(path) for k,path in files.items()})
    assert len(d.audit_one(tmp_path,42,p)[1]) == 20
    for j, update in ((34, {"train/lr":.01*1e-4}), (0, {"probe/attention_gate":0}),
                      (127, {"train/parameter_delta_l2":0})):
        invalid = logs.copy()
        invalid[j] = json.dumps({**json.loads(invalid[j]), **update})+"\n"
        files["history"].write_text("".join(invalid))
        altered = dict(p,history=d._sha(files["history"]))
        with pytest.raises(ValueError):
            d.audit_one(tmp_path,42,altered)
    files["history"].write_text("".join(logs))
    (arm/"checkpoint_513.pt").touch()
    with pytest.raises(ValueError,match="after cap"):
        d.audit_one(tmp_path,42,p)
    files["history"].write_text("{}\n")
    with pytest.raises(ValueError,match="identity"):
        d.audit_one(tmp_path,42,p)


@pytest.mark.parametrize("warm", [0., .1])
@pytest.mark.parametrize("failure", ["integer", "vector", "extra", "decay", "unlisted", "long_cosine"])
def test_reject_disguised_schedule(warm, failure):
    pins, protocol, _, state = fixture(warmup=warm)
    d.verify_state(state, protocol, 42, pins)
    opt = state["optimizer"]
    if failure == "integer": opt["state"][0]["step"] = 128
    if failure == "vector": opt["state"][0]["step"] = torch.tensor([128.])
    if failure == "extra": opt["state"][0]["orphan"] = torch.zeros(1)
    if failure == "decay": opt["param_groups"][0]["weight_decay"] = .2
    if failure == "unlisted": state["resampler"]["extra"] = torch.tensor(float("nan"))
    if failure == "long_cosine":
        scheduler = state["lr_scheduler"]
        (scheduler["_schedulers"][1] if warm else scheduler)["T_max"] = 2000
    with pytest.raises(ValueError):
        d.verify_state(state, protocol, 42, pins)


def test_core_metrics_and_shape():
    pins, protocol, _, state = fixture()
    before = d.verify_state(state,protocol,42,pins)
    state["media_marker_delta"] = torch.ones(2)
    opt = state["optimizer"]["state"][19]
    opt.update(exp_avg=torch.zeros(2), exp_avg_sq=torch.ones(2))
    assert d.verify_state(state,protocol,42,pins) != before
    with pytest.raises(ValueError):
        d.check_config({},protocol)


@pytest.mark.parametrize("bad", ["microstep", "version", "diversity", "missing"])
def test_reject_contradictory_provenance(bad):
    pins, protocol, conf, s = fixture()
    if bad == "microstep": s["step"] = float(s["step"])
    if bad == "version": s["trainable_precision"]["version"] = True
    if bad == "diversity": s["schedule"]["diversity_loss_weight"] = 1.
    if bad == "missing": s["schedule"].pop("diversity_loss_weight")
    with pytest.raises(ValueError):
        d.verify_state(s,protocol,42,pins)
    with pytest.raises(ValueError):
        d.plan(protocol,dict(conf,diversity_loss_weight=1.),42,pins)


def test_expected_rates_at_schedule_boundaries():
    _, protocol, _, _ = fixture()
    assert d.logged_rate(12,protocol) == pytest.approx(.0001)
    assert d.logged_rate(70,protocol) == pytest.approx(.0000505)
    assert d.logged_rate(128,protocol) == pytest.approx(.000001)
