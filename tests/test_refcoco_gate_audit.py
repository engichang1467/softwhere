"""Synthetic CPU checks. No real runs, checkpoint imports or downloads."""
import csv
from hashlib import sha256
import io
import json
import math
from pathlib import Path

import pytest

from tools import refcoco_gate_audit as gates


def _dump(obj):
    return json.dumps(obj, sort_keys=True).encode()


def _fixture(monkeypatch):
    """In-memory sealed reruns and independent synthetic controls."""
    inputs, summary, controls = {}, [], []
    trajectory = io.StringIO()
    writer = csv.writer(trajectory)
    writer.writerow(("seed", "arm", "update", "replay_preclip", "replay_loss", "replay_attention"))
    for seed, arm in gates.FITS:
        base = Path("pilot")/f"seed-{seed}"
        run = base/f"seed-{seed}-{arm}"
        protocol = dict(gates.SCHEDULE, seed=seed, device_type="tpu", world_size=4, effective_batch=256,
                        sites=72, maps=4, distance=2, llm_revision="7"*40)
        inputs[base/"protocol.json"] = _dump(protocol)
        model = dict(trainable_precision="fp32", connector_type="gated", cross_attn_every_n_layers=4,
                     selection_mode="question_aware" if arm == "D" else "image_only",
                     softwhere_topk_patches=72, softwhere_nms_min_dist=2, num_foveal_tokens=4, llm_revision="7"*40)
        args = dict(gates.SCHEDULE, **model, seed=seed, arm=arm, device="tpu", fixed_padding=True,
                    check_answer_every=32, stop_after_updates=128, diversity_loss_weight=0.,
                    head_digest="a"*64, data_dir="SECRET")
        inputs[run/"config.json"] = _dump(dict(args=args, model_config=model))
        rows = []
        for j in range(1, 129):
            norm = (1001., 100., 10., 1.)[(j-1)//32]
            row = {"train/step": j, "train/grad_norm": norm, "train/loss": 1.25,
                   "train/ce_loss": 1., "train/spatial_kl": .25, "train/visual_length": 72,
                   "train/decoder_length": 128, "omit": "SECRET"}
            for kind in ("attn", "ff"):
                for idx in range(0, 28, 4):
                    row[f"train/gates/{kind}_layer_{idx}"] = .125
            if j in (1, 128):
                row["train/parameter_delta_l2"] = j*.0001
            if j in gates.PROBES:
                row["probe/attention_gate"] = math.atanh(.125)
                row["probe/answer_head_grad"] = .0002
                if arm == "D":
                    row["probe/answer_question_grad"] = .0001
            rows.append(_dump(row)+b"\n")
            writer.writerow((seed, arm, j, norm, 1.25, .125))
        inputs[run/"metrics.jsonl"] = b"".join(rows)
        summary.append(dict(seed=seed, arm=arm, replay_end=1.25, replay_clipped=96, replay_peak_attention=.125))
        levels = dict(matched=10., wrong_image=8. if arm == "B" else 9., swapped=10. if arm == "B" else 9.5,
                      sham=10., feedforward_only=7., attention_only=.05, identity=0.)
        levels.update(wrong_image_attention_only=.02, wrong_image_feedforward_only=7., wrong_image_identity=0.)
        for name, val in levels.items():
            controls.append(dict(arm=arm, term=name, estimate=val, seed=seed, photos=1538, unit="percent",
                                 metric="accuracy"))
        for name in gates.DIFFERENCES:
            left, right = name.split("-")
            gap = levels[left]-levels[right]
            controls.append(dict(arm=arm, term=name, estimate=gap, seed=seed, photos=1538, unit="pp",
                                 support="supported" if gap else "constant", metric="accuracy",
                                 sim_low=gap-1.5 if gap else None, sim_high=gap+1.5 if gap else None))
        contrast = levels["matched"] - levels["wrong_image"] - .03
        controls.append(dict(arm=arm, term="wrong_ff_interaction", estimate=contrast, seed=seed, photos=1538,
                             unit="pp", support="supported", metric="accuracy",
                             sim_low=contrast-1.5, sim_high=contrast+1.5))
        if arm == "D":
            controls.append(dict(arm="D-B", term="matched-wrong_image", estimate=-1., seed=seed, photos=1538,
                                 unit="pp", support="supported", metric="accuracy", sim_low=-3., sim_high=1.))
    inputs[Path("safe/replayfit/trajectory.csv")] = trajectory.getvalue().encode()
    inputs[Path("safe/replayfit/summary.json")] = _dump(dict(updates=128, runs=summary))
    inputs[Path("safe/pathway/report.json")] = _dump(dict(
        study="pathways", split="development", partial=False, restricted=False, limit=None, update=128,
        budget=72, images=1538, pairs=5068, recipients=10136, groups=769, missing=[],
        available=["42-B", "42-D", "43-B", "43-D"], rows=controls,
        method=dict(primary="free_accuracy_iou_0.5", unit="whole_donor_group", draws=20000, seed=42,
                    weighting="equal_photo_after_pair_and_recipient_means",
                    simultaneous="max_abs_standardized_deviation_95", sampler="PCG64", supported=830,
                    family="all supported levels, contrasts, metrics and seeds at this update",
                    inference="diagnostic"),
        execution=dict(parallel_score=True, scalar_shadow=True, reuse_vision=True)))
    pins = {key: sha256(inputs[Path("safe")/key]).hexdigest() for key in gates.PINS}
    monkeypatch.setattr(gates, "PINS", pins)
    monkeypatch.setattr(Path, "is_file", lambda self: self in inputs)
    monkeypatch.setattr(Path, "is_symlink", lambda self: False)

    def open_file(self, mode):
        assert mode == "rb"
        return io.BytesIO(inputs[self])

    monkeypatch.setattr(Path, "open", open_file)
    return inputs


def test_aggregate_and_units(monkeypatch):
    _fixture(monkeypatch)
    data = gates.audit("pilot", "safe")
    assert "SECRET" not in json.dumps(data, allow_nan=False)
    assert set(data["training"]) == {"42-B", "42-D", "43-B", "43-D"}
    fit = data["training"]["42-D"]
    assert fit["overall"]["above_limit"] == 96
    assert fit["strict_exceedances"] == {"1": 96, "10": 64, "100": 32, "1000": 32}
    assert [v["norm_median"] for v in fit["windows_32"]] == [1001., 100., 10., 1.]
    # Median of contraction factors differs from the factor at the median norm.
    assert fit["overall"]["median_scale_estimate"] == pytest.approx((1/(100+1e-6)+1/(10+1e-6))/2)
    assert fit["norm_l2_by_update"] == [x for x in (1001, 100, 10, 1) for _ in range(32)]
    assert len(fit["scale_estimate_by_update"]) == 128
    assert data["training"]["43-B"]["probes"][0]["answer_question_last_parameter_l2"] is None
    assert fit["probes"][-1]["answer_question_last_parameter_l2"] == .0001
    assert fit["parameter_delta_l2"] == {"1": .0001, "128": .0128}
    paired = data["reader"]["fits"]["42-B"]["contrasts"]
    assert paired["matched-swapped"]["simultaneous_95_pp"] is None
    assert paired["matched-wrong_image"] == {"estimate_pp": 2., "simultaneous_95_pp": [.5, 3.5]}
    assert paired["wrong_ff_interaction"]["estimate_pp"] == pytest.approx(1.97)
    assert paired["attention_only-wrong_image_attention_only"]["estimate_pp"] == pytest.approx(.03)
    assert data["reader"]["wrong_image_gap_D_minus_B"]["43"]["estimate_pp"] == -1.


@pytest.mark.parametrize("norm", [0., .5, 1., 1.01, 2000.])
def test_pytorch_coefficient(norm):
    assert gates._scale(norm) == min(1., 1./(norm+1e-6))


@pytest.mark.parametrize("failure", [
    "wrong_seed", "threshold", "cadence", "selector", "no_probe", "bad_gate", "incomplete",
    "missing", "changed", "negative", "nan", "duplicate", "wrong_loss", "delta",
    "trajectory", "pathway", "schedule", "wrong_arm", "nonfinite_probe", "substitute_source",
])
def test_fail_closed(monkeypatch, failure):
    files = _fixture(monkeypatch)
    base = Path("pilot/seed-43/seed-43-D")
    metrics, config = base/"metrics.jsonl", base/"config.json"
    args = json.loads(files[config])
    if failure in ("trajectory", "pathway"):
        name = "replayfit/trajectory.csv" if failure == "trajectory" else "pathway/report.json"
        files[Path("safe")/name] += b" "
    elif failure in ("wrong_seed", "threshold", "cadence", "selector", "schedule", "wrong_arm"):
        key, value = {"wrong_seed": ("seed", 42), "threshold": ("max_grad_norm", .5),
                      "cadence": ("check_answer_every", 0), "selector": ("head_digest", "f"*64),
                      "schedule": ("max_steps", 128), "wrong_arm": ("arm", "B")}[failure]
        args["args"][key] = value
        files[config] = _dump(args)
    elif failure == "substitute_source":
        files[metrics] = files[Path("pilot/seed-43/seed-43-B/metrics.jsonl")]
    else:
        lines = files[metrics].splitlines(keepends=True)
        row = json.loads(lines[0])
        if failure == "missing":
            lines.pop()
        elif failure == "duplicate":
            lines[-1] = lines[1]
        elif failure == "incomplete":
            lines[-1] = lines[-1].rstrip()
        elif failure == "no_probe":
            del row["probe/answer_question_grad"]
        else:
            key, val = {"bad_gate": ("train/gates/attn_layer_0", 1.05),
                        "changed": ("train/grad_norm", 1001.001), "negative": ("train/grad_norm", -1),
                        "nan": ("train/grad_norm", math.nan), "wrong_loss": ("train/ce_loss", 10),
                        "delta": ("train/parameter_delta_l2", 0),
                        "nonfinite_probe": ("probe/answer_head_grad", math.inf)}[failure]
            row[key] = val
        lines[0] = _dump(row)+b"\n"
        files[metrics] = b"".join(lines)
    with pytest.raises(ValueError):
        gates.audit("pilot", "safe")


@pytest.mark.parametrize("failure", [
    "partial", "pair_weight", "wrong_unit", "mismatch", "reversed", "duplicate", "reader", "family",
])
def test_paired_controls(monkeypatch, failure):
    controls = json.loads(_fixture(monkeypatch)[Path("safe/pathway/report.json")])
    r = next(x for x in controls["rows"] if x["term"] == "matched-wrong_image")
    if failure == "reader":
        next(x for x in controls["rows"] if x["term"] == "wrong_ff_interaction")["estimate"] += 1.
    elif failure == "family":
        controls["method"]["supported"] -= 1
    elif failure == "partial":
        controls["partial"] = True
    elif failure == "pair_weight":
        controls["method"]["unit"] = "pair"
    elif failure == "wrong_unit":
        r["unit"] = "fraction"
    elif failure == "mismatch":
        r["estimate"] *= -1
    elif failure == "reversed":
        r["sim_low"] = 5
    else:
        controls["rows"].append(r)
    with pytest.raises(ValueError):
        gates._visual(controls)


def test_unsafe_output(monkeypatch):
    monkeypatch.setattr(Path, "is_symlink", lambda path: path.name == "link")
    for name in ("", "../result.json", "link/result.json"):
        with pytest.raises(ValueError, match="Unsafe output"):
            gates.write_summary({}, name)
    with pytest.raises(ValueError):
        gates.write_summary({"value": math.nan}, "result.json")


def test_repeated_json_field():
    with pytest.raises(ValueError, match="Duplicate"):
        gates._json(b'{"x":1,"x":2}')
