"""Tiny CPU-only checkpoint pairs. No model construction, examples or training."""
import json
import math
import shutil
import warnings

import pytest
import torch

pytest.importorskip("transformers")

from tools import report_refcoco_fit_repeat as m


def _write(path, rows):
    path.write_text("".join(json.dumps(row)+"\n" for row in rows))


def _state(params, total, step):
    # Replay only scheduler arithmetic, populate synthetic moments directly.
    opt = torch.optim.AdamW(list(params), lr=1e-4, weight_decay=0.)
    scheduler = m.rec.build_lr_scheduler(opt, total, .03, 1e-4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        for _ in range(step):
            scheduler.step()
    for t in opt.param_groups[0]["params"]:
        opt.state[t] = dict(step=torch.tensor(float(step)), exp_avg=torch.ones_like(t),
                            exp_avg_sq=torch.ones_like(t))
    return opt.state_dict(), scheduler.state_dict()


def _fit(root, index):
    folder = root/"seed-42"
    run = folder/"seed-42-A"
    run.mkdir(parents=True)
    study = str(index)*32
    p = dict(m.FIXED, manifest="c"*64, teacher="b"*64, llm_revision=m.rec.QWEN3_REVISION,
             examples=128, cross_attn_every_n_layers=4, xattn_heads=8, xattn_head_dim=64)
    (folder/"protocol.json").write_text(json.dumps(dict(p, study_id=study)))
    head = dict(weight=torch.tensor([1., 1.0001 if index == 2 else 1.]))
    torch.save(head, folder/"selector.pt")
    selector = m.rec._file(folder/"selector.pt")
    opt, scheduler = _state(head.values(), 600, 600)
    torch.save(dict(step=600, head=head, protocol=p, optimizer=opt, scheduler=scheduler), folder/"distill.pt")
    rows = [{"train/step":i, "train/spatial_kl":.15+1e-8*(index == 2 and i == 33),
             "perf/step_ms":1000, "perf/imgs_per_sec":256} for i in range(1, 601)]
    _write(folder/"distill.jsonl", rows)
    common = dict(selection_mode="image_only", connector_type="mlp", trainable_precision="fp32",
                  softwhere_variant="v10", softwhere_agg="max", cross_attn_every_n_layers=4)
    args = dict(p, **common, llm="qwen3", arm="A", fixed_padding=True, device="tpu", resampler="softwhere",
                nms_min_dist=2, diversity_loss_weight=0., wandb_id=study+"-A", head_digest=selector,
                check_answer_every=32, save_steps=32, stop_after_updates=128, private="PRIVATE_SENTINEL")
    model = dict(common, dtype="bfloat16", image_size=518, vision_grid_size=37, llm_hidden_size=3,
                 vision_hidden_size=2, num_foveal_tokens=4, resampler_type="softwhere", softwhere_topk_patches=72,
                 softwhere_nms_min_dist=2, train_media_token_embedding=False, llm_revision=p["llm_revision"],
                 llm_model_name=m.audit.LLM_NAMES["qwen3"], vision_model_name="vit_base_patch14_reg4_dinov2.lvd142m",
                 xattn_num_heads=8, xattn_head_dim=64, xattn_ff_mult=4)
    (run/"config.json").write_text(json.dumps(dict(args=args, model_config=model)))
    schedule = m.audit._settings(run, p, study, "A", selector)[0]
    layout = m.audit._layout(p, "A", head)
    rows = []
    first_lr = _state(head.values(), 2000, 1)[1]["_last_lr"][0]
    for i in range(1, 129):
        ce = 1.+.01*(index == 2 and i == 4)
        row = {"train/step":i, "train/spatial_kl":.25, "train/ce_loss":ce, "train/loss":ce+.25,
               "train/grad_norm":.3, "train/diversity_loss":.03, "train/text_length":32,
               "train/visual_length":72, "train/decoder_length":199, "train/lr":first_lr if i == 1 else m.fit._lr(i, 2000),
               "train/trainable_parameters":sum(math.prod(s) for s in layout.values()),
               "perf/step_ms":1000*index, "perf/imgs_per_sec":256/index}
        if i in (1,128):
            row["train/parameter_delta_l2"] = .01
        if i == 1 or i % 32 == 0:
            row["probe/answer_head_grad"] = .1
        if i % 32 == 0 or i == index == 1:
            weights = {k.removeprefix("resampler."):torch.ones(s) for k,s in layout.items()}
            weights["head.weight"] = head["weight"].clone()
            if index == 3 and i >= 64:
                weights["project.linear_1.bias"][0] += .1
            opt, lr = _state(weights.values(), 2000, i)
            if index == 2:
                opt["state"][0]["exp_avg"][0] += .125
            row["train/lr"] = lr["_last_lr"][0]
            state = dict(step=4*i, grad_acc_steps=4, schedule=schedule, optimizer=opt, lr_scheduler=lr,
                         scaler={}, resampler=weights, xattn_blocks={}, media_marker_delta=None,
                         llm_model_name=model["llm_model_name"], llm_revision=p["llm_revision"],
                         pilot=dict(arm="A", seed=42, selector_sha256=selector),
                         trainable_precision=dict(version=1, origin="fresh", master="fp32", names=list(layout)))
            torch.save(state, run/f"checkpoint_{4*i}.pt")
        rows.append(row)
    _write(run/"metrics.jsonl",rows)


@pytest.fixture
def roots(tmp_path, monkeypatch):
    monkeypatch.setattr(m.audit, "_head", lambda _:dict(weight=torch.empty(2)))
    monkeypatch.setattr(m.audit, "_VISION", 2)
    monkeypatch.setattr(m.audit, "_HIDDEN", 3)
    dirs = [tmp_path/tag for tag in m.NAMES]
    for i,path in enumerate(dirs, 1):
        _fit(path,i)
    for f in ("distill.pt", "selector.pt", "distill.jsonl"):
        shutil.copyfile(dirs[0]/"seed-42"/f,dirs[2]/"seed-42"/f)
    return dirs


def test_three_fits_and_public_report(roots, tmp_path):
    d = m.collect(*roots)
    assert d["complete"] and len(d["comparisons"]) == 3
    a = d["comparisons"]["pilot_unbroken"]
    assert a["S"]["first"] == 33 and a["A"]["first"] == 4
    assert a["A"]["first_fields"] == ["train/ce_loss","train/loss"]
    assert a["A"]["fields"]["train/ce_loss"]["first_delta"] == pytest.approx(.01)
    assert a["S"]["fields"]["train/spatial_kl"]["window_max_abs"][3] == pytest.approx([40,1.e-8])
    assert a["A"]["fields"]["train/ce_loss"]["window_max_abs"][0] == pytest.approx([4,.01])
    assert a["A"]["fields"]["train/ce_loss"]["first_right"] == 1.01
    assert a["S_state"]["weights"]["changed"] == 1
    assert a["first_saved_difference"] == 32 and "1" not in a["states"]
    assert set(d["runs"]["pilot"]["checkpoints"]) == {"1","32","64","96","128"}
    last = a["states"]["128"]
    assert last["weights"]["changed"] == last["selector"]["changed"] == 1
    assert last["weights"]["bf16_changed"] == 0 and last["projection"]["changed"] == 0
    assert last["exp_avg"]["changed"] == 1 and last["exp_avg_sq"]["changed"] == 0
    assert last["exact"] == dict(tensors=False, optimizer=False, scheduler=True)
    b = d["comparisons"]["pilot_shared"]
    assert b["S"] is None and b["S_state"] is None
    assert b["A"]["first"] is None and b["first_saved_difference"] == 64
    assert b["states"]["64"]["projection"]["bf16_changed"] == 1
    out = tmp_path/"figures"
    m.render(d,out)
    assert len(list(out.glob("*.png"))) == 5
    assert (out/"fit-repeat.pdf").read_bytes().startswith(b"%PDF")
    summary = json.loads((out/"summary.json").read_text())
    assert all(m.rec._file(out/f) == sha for f,sha in summary["sha256"].items())
    assert "PRIVATE_SENTINEL" not in str(summary) and str(tmp_path) not in str(summary)
    with pytest.raises(FileExistsError):
        m.render(d,out)


def test_partial_counts_no_invented_comparisons(roots):
    folder = roots[1]/"seed-42"
    shutil.rmtree(folder/"seed-42-A")
    (folder/"selector.pt").unlink()
    journal = folder/"distill.jsonl"
    journal.write_bytes(b"".join(journal.read_bytes().splitlines(keepends=True)[:30]))
    d = m.collect(*roots[:2],partial=True)
    c = d["comparisons"]["pilot_unbroken"]
    assert not d["complete"] and c["S"]["compared"] == 30 and c["S"]["first"] is None
    assert c["S_state"] is c["A"] is None and c["states"] == {}
    with pytest.raises(ValueError):
        m.collect(*roots[:2])


@pytest.mark.parametrize("issue", ["arm","seed","protocol","selector","clone","step","origin","scheduler",
                                    "torn","missing","duplicate","alias","oversize","nan"])
def test_inconsistent_trials_fail_closed(roots,issue):
    folder = roots[1]/"seed-42"
    run = folder/"seed-42-A"
    checkpoint = run/"checkpoint_128.pt"
    journal = run/"metrics.jsonl"
    if issue in ("arm","step","origin","scheduler","nan"):
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if issue=="arm":
            state["pilot"]["arm"]="C"
        elif issue=="step":
            state["step"]=32
        elif issue=="origin":
            state["trainable_precision"]["origin"]="promoted"
        elif issue=="scheduler":
            state["lr_scheduler"]["last_epoch"]=33
        else:
            state["optimizer"]["state"][0]["exp_avg"][0]=float("nan")
        torch.save(state,checkpoint)
    elif issue in ("seed","protocol"):
        path = folder/"protocol.json"
        p = json.loads(path.read_text())
        p.update(seed=43) if issue=="seed" else p.update(manifest="d"*64)
        path.write_text(json.dumps(p))
    elif issue=="selector":
        shutil.copyfile(roots[0]/"seed-42"/"selector.pt",folder/"selector.pt")
    elif issue=="clone":
        shutil.copyfile(folder/"distill.jsonl", roots[2]/"seed-42"/"distill.jsonl")
    elif issue=="torn":
        journal.write_bytes(journal.read_bytes()[:-1])
    elif issue=="missing":
        checkpoint.unlink()
    elif issue=="duplicate":
        journal.write_bytes(journal.read_bytes()+journal.read_bytes().splitlines(keepends=True)[0])
    elif issue=="alias":
        journal.unlink()
        journal.hardlink_to(roots[0]/"seed-42"/"seed-42-A"/"metrics.jsonl")
    else:
        with checkpoint.open("wb") as stream:
            stream.truncate((96<<20)+1)
    with pytest.raises(ValueError):
        m.collect(*roots)

def test_optimizer_only_drift_without_weight_differences(roots):
    path = roots[2]/"seed-42"/"seed-42-A"/"checkpoint_128.pt"
    state = torch.load(path, map_location="cpu", weights_only=True)
    state["optimizer"]["state"][0]["exp_avg_sq"][0] += .125
    torch.save(state, path)
    d = m.collect(*roots)
    c = d["comparisons"]["pilot_shared"]
    assert c["first_saved_difference"] == 32 and c["A"]["first"] is None
    assert c["states"]["32"]["exact"] == dict(tensors=True, optimizer=False, scheduler=True)
    assert c["states"]["32"]["exp_avg_sq"]["changed"] == 1


def test_partial_only_allows_appends_to_exact_prefix(tmp_path):
    feed = tmp_path/"distill.jsonl"
    row = {"train/step":1, "train/spatial_kl":.25, "perf/step_ms":1000, "perf/imgs_per_sec":256}
    _write(feed,[row])
    _,receipt = m._journal(feed,"S")
    _write(feed,[row, {**row,"train/step":2}])
    m._verify_prefix(feed, receipt, True)
    with pytest.raises(ValueError):
        m._verify_prefix(feed, receipt, False)
    feed.write_bytes(feed.read_bytes().replace(b"0.25",b"0.35"))
    with pytest.raises(ValueError):
        m._verify_prefix(feed, receipt, True)
