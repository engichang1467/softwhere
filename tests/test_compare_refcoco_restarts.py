"""CPU-only synthetic four-rank receipts. No training, network or accelerators."""
import json
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("transformers")

from test_check_refcoco_precision import _get, _write, build  # noqa: F401
from tools import compare_refcoco_restarts as compare
from tools import textaware_recovery_audit as rec


@pytest.fixture
def pair(build, tmp_path):
    def fixture(arm="C"):
        data = tmp_path
        split = data / "fit.jsonl"
        split.write_text("".join(json.dumps(dict(expressions=[{}, {}], pairs=[[0, 1]] if i < 5 else [])) + "\n"
                                 for i in range(13)))
        roots, runs = [], []
        for name in ("full", "restart"):
            root, final, manifest = build(arm=arm, root=name)
            meta = rec._json(manifest)
            meta["splits"]["fit"]["sha256"] = rec._file(split)
            _write(manifest, meta)
            run, folder = final.parent, final.parent.parent
            roots.append(root)
            runs.append(run)
            protocol = rec._json(folder / "protocol.json")
            protocol.update(device_type="tpu", manifest=rec._file(manifest))
            _write(folder / "protocol.json", protocol)
            stage = _get(folder / "distill.pt")
            stage["protocol"].update(device_type="tpu", manifest=protocol["manifest"])
            torch.save(stage, folder / "distill.pt")
            for ck in run.glob("checkpoint_*.pt"):
                obj = _get(ck)
                obj["schedule"]["audit"] = protocol["manifest"]
                torch.save(obj, ck)
            cfg = rec._json(run / "config.json")
            cfg["args"].update(stop_after_updates=2, save_steps=1)
            _write(run / "config.json", cfg)
            path = run / "metrics.jsonl"
            rows = [json.loads(s) for s in path.read_text().splitlines()]
            for row in rows:
                row.update({"train/diversity_loss": .1, "train/text_length": 66., "perf/time": len(roots)})
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        logs, exits = [], []
        for i, (lo, hi) in enumerate(((1, 2), (1, 1), (2, 2))):
            log, status = tmp_path / f"job{i}.log", tmp_path / f"job{i}.exit"
            run = runs[int(i > 0)]
            text = f"run {run.name} on tpu x4, per-rank batch 1\n"
            if lo == 2:
                text += f"resumed {run}/checkpoint_2.pt at micro-step 2, master origin fresh\n"
            for u in range(lo, hi + 1):
                text += f"epoch {u - 1} step {u} loss 1.2500\n"
            log.write_text(text + f"saved {run}/checkpoint_{2 * hi}.pt\n")
            status.write_text("0\n")
            logs.append(log)
            exits.append(status)
        opts = dict(uninterrupted=roots[0], resumed=roots[1], seed=42, arm=arm, pause=1, update=2,
                    data_dir=data, logs=logs, exit_files=exits)
        return opts, runs
    return fixture


@pytest.mark.parametrize("arm", list("ACXBD"))
def test_exact_with_separate_prefix_and_continuation(pair, arm):
    opts, runs = pair(arm)
    out = compare.compare(**opts)
    assert out["passed"] and out["pause_verified"] and out["state_exact"]
    assert out["inference"] is None and out["history_differences"] == 0
    assert out["effective_samples"] == 16 and out["per_rank_samples"] == 4
    assert out["samples_before_pause"] == out["samples_after_pause"] == 8
    assert out["microbatches"] == 4 and out["pause_microbatches"] == 2 and out["horizon"] == 4
    for i, point in enumerate(out["checkpoints"], 1):
        assert point["exact"] and point["uninterrupted"]["optimizer_step_counts"] == {i: point["leaves"]}
    for index, row in out["sampler_reconstructed"].items():
        ids = torch.randperm(10, generator=torch.Generator().manual_seed(41 + int(index)))[:8].tolist()
        assert row["first_microbatch_sha256"] == rec._sha(ids[:4])
        ordered = [(i//2, i % 2, 1 - i % 2) for i in ids]
        assert row["first_pairs_sha256"] == rec._sha([out["manifest_sha256"], ordered[:4]])
        assert row["last_pairs_sha256"] == rec._sha([out["manifest_sha256"], ordered[4:]])
        assert row["last_microbatch_sha256"] == rec._sha(ids[4:])
        assert row["rank_sha256"] == [rec._sha(ids[r::4]) for r in range(4)]
    public = json.dumps(out, allow_nan=False)
    assert str(runs[0].parent.parent.parent) not in public and "PRIVATE_SENTINEL" not in public


def test_cross_epoch_and_middle_of_epoch():
    p = dict(grad_acc_steps=2, batch_size=8, world_size=4, effective_batch=16, seed=43, max_steps=3, manifest="a"*64)
    result = compare._batches(p, list(range(27)), 1, 3)
    assert set(result) == {"1", "2", "3"}
    assert result["2"]["epoch"] == 0 and result["2"]["microbatch_in_epoch"] == 2
    expected = [torch.randperm(27, generator=torch.Generator().manual_seed(epoch))[:24].tolist() for epoch in (43, 44)]
    assert result["2"]["global_sha256"] == rec._sha(expected[0][-8:] + expected[1][:8])


@pytest.mark.parametrize("part", ("weights", "exp_avg", "exp_avg_sq"))
@pytest.mark.parametrize("micro", (2, 4))
def test_bit_drift_even_when_all_other_states_match(pair, part, micro):
    opts, runs = pair()
    path = runs[1] / f"checkpoint_{micro}.pt"
    ck = _get(path)
    value = (next(iter(ck["resampler"].values())) if part == "weights" else ck["optimizer"]["state"][0][part])
    value.view(-1)[0] += .125
    torch.save(ck, path)
    out = compare.compare(**opts)
    assert out["pause_verified"] and not out["passed"] and not out["state_exact"]
    point = out["checkpoints"][micro // 2 - 1]
    assert point["weights_exact"] == (part != "weights")
    assert point["optimizer_exact"] == (part == "weights")
    assert point["drift"][part]["changed"] == 1


@pytest.mark.parametrize("problem", ("step", "clock", "missing", "v0", "nonfinite", "extra", "stale", "manifest",
                                     "tail", "alias", "horizon", "missing_pause", "cloned", "extra_file"))
def test_reject_unverifiable_state(pair, problem):
    opts, (a, b) = pair()
    path = b / "checkpoint_4.pt"
    ck = _get(path)
    if problem == "step":
        ck["optimizer"]["state"][0]["step"].fill_(1)
    elif problem == "clock":
        ck["lr_scheduler"]["last_epoch"] = 1
    elif problem == "missing":
        del ck["optimizer"]["state"][0]["exp_avg"]
    elif problem == "v0":
        del ck["trainable_precision"]
    elif problem == "nonfinite":
        ck["optimizer"]["state"][0]["exp_avg"].fill_(float("nan"))
    elif problem == "extra":
        ck["ignored"] = {}
    elif problem == "stale":
        ck["pilot"]["seed"] = 43
    elif problem == "manifest":
        (opts["data_dir"] / "fit.jsonl").write_text("{}\n")
    elif problem == "tail":
        with (b / "metrics.jsonl").open("a") as stream:
            stream.write("{")
    elif problem == "alias":
        opts["resumed"] = opts["uninterrupted"]
    elif problem == "horizon":
        ck["schedule"]["updates"] = 3
    elif problem == "missing_pause":
        (b / "checkpoint_2.pt").unlink()
    elif problem == "cloned":
        (b / "checkpoint_2.pt").unlink()
        (b / "checkpoint_2.pt").hardlink_to(a / "checkpoint_2.pt")
    else:
        torch.save(ck, b / "checkpoint_6.pt")
    torch.save(ck, path)
    with pytest.raises(ValueError):
        compare.compare(**opts)


@pytest.mark.parametrize("old,new", [("micro-step 2", "micro-step 1"), ("resumed ", "skipped "),
                                      ("step 2 loss", "step 1 loss"), ("epoch 1", "epoch 0"),
                                      ("saved ", "failed "), ("x4,", "x1,"), ("1.2500", "2.5000"),
                                      ("master origin fresh", "master origin promoted"),
                                      ("run ", "SLICE_FAILURE\nrun ")])
def test_bad_continuation(pair, old, new):
    opts, _ = pair()
    log = opts["logs"][-1]
    log.write_text(log.read_text().replace(old, new))
    with pytest.raises(rec.Invalid):
        compare.compare(**opts)


def test_no_silent_success_without_launch_proof(pair):
    opts, _ = pair()
    opts["exit_files"][1].write_text("1")
    with pytest.raises(rec.Invalid, match="launch_exit"):
        compare.compare(**opts)
    opts.pop("exit_files")
    for _ in range(2):
        out = compare.compare(**opts)
        assert out["state_exact"] and not out["passed"] and not out["pause_verified"]
        opts.pop("logs", None)


def test_history_drift_and_cli_error_privacy(pair, capsys):
    opts, (_, run) = pair()
    path = run / "metrics.jsonl"
    path.write_text(path.read_text().replace('"train/grad_norm": 0.6', '"train/grad_norm": 0.65'))
    out = compare.compare(**opts)
    assert not out["passed"] and out["first_history_difference"] == 1 and out["history_differences"] == 1
    assert compare.main(["--arm", "PRIVATE_SENTINEL"]) == 1
    assert json.loads(capsys.readouterr().out) == dict(passed=False, error="arguments")


def test_launch_log_must_belong_to_run(pair):
    opts, (a, b) = pair()
    log = opts["logs"][0]
    log.write_text(log.read_text().replace(str(a), str(b)))
    with pytest.raises(rec.Invalid, match="launch_boundary"):
        compare.compare(**opts)


def test_no_default_cadence_has_an_extra_probe_only_after_resume(pair):
    opts, runs = pair()
    for i, run in enumerate(runs):
        cfg = rec._json(run / "config.json")
        cfg["args"]["check_answer_every"] = None
        _write(run / "config.json", cfg)
        if i == 0:
            path = run / "metrics.jsonl"
            rows = [json.loads(s) for s in path.read_text().splitlines()]
            rows[-1] = {k: v for k, v in rows[-1].items() if not k.startswith("probe/")}
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert compare.compare(**opts)["passed"]


def test_cli_and_aggregate_only(pair, capsys):
    opts, _ = pair("D")
    argv = []
    for key, val in opts.items():
        argv.append("--" + key.replace("_", "-"))
        argv.extend(str(v) for v in (val if isinstance(val, list) else [val]))
    assert compare.main(argv) == 0
    raw = capsys.readouterr().out
    assert json.loads(raw)["passed"] and str(opts["data_dir"]) not in raw
    assert "attn_gate" not in raw and "PRIVATE_SENTINEL" not in raw


def _sites():
    return torch.tensor([[r*37+c for r in range(0, 16, 2) for c in range(0, 18, 2)]])


@pytest.mark.parametrize("site", [-1, 1369, 0, 1, 37, 38])
def test_site_range_uniqueness_and_d2(site):
    sites = _sites()
    compare._check_sites(sites)
    sites[0, -1] = site
    with pytest.raises(rec.Invalid):
        compare._check_sites(sites)


def test_token_eos_and_cap():
    prompt = torch.tensor([[1, 2]])
    assert compare._tokens(torch.tensor([[1, 2, 8, 9]]), prompt, [9, 10], 11) == ([8, 9], True)
    assert compare._tokens(torch.tensor([[1, 2] + [7]*24]), prompt, 9, 11) == ([7]*24, False)
    for x in ([2, 2, 9], [1, 2], [1, 2, 9, 9], [1, 2, 8], [1, 2, -1, 9], [1, 2] + [7]*25):
        with pytest.raises(rec.Invalid):
            compare._tokens(torch.tensor([x]), prompt, [9, 10], 11)


def test_separate_cold_load_checks_installed_fp32_and_native_inputs(monkeypatch):
    from textaware import evaluate

    layer = torch.nn.Linear(2, 2)
    digest = rec._sha({"resampler." + k: rec._tensor(t) for k, t in layer.state_dict().items()})
    calls = []

    class Fake:
        resampler = layer
        xattn_blocks = torch.nn.ModuleList()
        media_marker_delta = None
        restored_precision = {"resampler": "torch.float32"}
        generation_config = SimpleNamespace(eos_token_id=[5, 6])
        image_token_id = 1

        def __call__(self, *, pixel_values, use_cache, **inputs):
            assert not use_cache and not torch.is_grad_enabled()
            assert set(inputs) == {"input_ids", "attention_mask", "question_mask"}
            assert pixel_values.shape == (1, 3, 2, 2)
            return SimpleNamespace(logits=torch.arange(14).view(1, 2, 7).float(), patch_indices=_sites(),
                                   image_hidden_states=torch.ones(1, 72, 2))

        def generate(self, *, visual_tokens, max_new_tokens, do_sample, use_cache, **inputs):
            assert not use_cache and not do_sample and max_new_tokens == 24
            assert visual_tokens.shape == (1, 72, 2)
            return torch.tensor([[1, 2, 4, 6]])

    def restore(spec, device, *, precision):
        assert precision == "auto" and device.type == "cpu"
        calls.append(spec)
        return Fake(), None

    def prompt(processor, text):
        assert text == "synthetic"
        return dict(input_ids=torch.tensor([1, 2]), attention_mask=torch.ones(2),
                    question_mask=torch.tensor([False, True]))

    monkeypatch.setattr(evaluate, "restore", restore)
    monkeypatch.setattr(compare.refcoco, "prompt", prompt)
    row = dict(pairs=[[0, 1]], expressions=[dict(text="synthetic"), dict(text="unseen")])
    args = torch.device("cpu"), 42, digest, row, torch.ones(3, 2, 2)
    a, b = [compare._cold(i, *args) for i in range(2)]
    assert calls == [0, 1] and a["logits"].tolist() == [[7., 8., 9., 10., 11., 12., 13.]]
    assert compare._parity(a, b)["exact"]
    b["sites"] = b["sites"].flip(-1)
    b["logits"] = b["logits"].clone()
    b["logits"][0, 2] += .125
    b["tokens"] = [3, 4, 6]
    result = compare._parity(a, b)
    assert not any(result[k] for k in ("exact", "ordered_sites_exact", "first_logits_exact",
                                        "generated_tokens_exact", "eos_exact"))
    assert result["first_logits_max_abs"] == .125
    assert "synthetic" not in json.dumps(result)
    with torch.no_grad():
        layer.bias.add_(.25)
    with pytest.raises(rec.Invalid, match="installed_masters"):
        compare._cold(2, *args)


def test_stage_one_moment_drift_with_identical_selector(pair):
    opts, (_, b) = pair()
    path = b.parent / "distill.pt"
    ck = _get(path)
    ck["optimizer"]["state"][0]["exp_avg"].fill_(.25)
    torch.save(ck, path)
    with pytest.raises(rec.Invalid, match="different_stage_one"):
        compare.compare(**opts)


def test_opt_in_probe_requires_evidence_and_controls_result(pair, monkeypatch):
    opts, _ = pair()
    calls = []

    def stub(*args):
        calls.append(args[4]["updates"])
        return dict(exact=False)

    monkeypatch.setattr(compare, "_accelerator", stub)
    assert compare.compare(**opts)["passed"] and not calls
    with pytest.raises(rec.Invalid, match="verify_restart_before_inference"):
        compare.compare(**dict(opts, exit_files=None, accelerator="tpu"))
    assert not calls
    out = compare.compare(**opts, accelerator="tpu")
    assert out["state_exact"] and not out["passed"] and calls == [2]
