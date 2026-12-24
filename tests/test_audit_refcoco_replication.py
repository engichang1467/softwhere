"""Synthetic, offline producer/auditor integration. No model, images or devices."""
import hashlib
import inspect
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

pytest.importorskip("transformers")
from textaware import distributed_refcoco as driver
from textaware import refcoco_details as details
from textaware.refcoco import Frame
from tools import audit_refcoco_eval as cuda
from tools import audit_refcoco_replication as rep


def _write(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(value, allow_nan=False))


def _change(path, **kwargs):
    _write(path, dict(rep._read(path), **kwargs))


def _photos(n):
    rows = []
    for i in range(n):
        count = 3 if i == 0 else 1
        refs = [dict(sent_id=10*i+j, ann_id=j, text="PRIVATE-"+str(j),
                     box=[0, 0, 38, 61] if j % 2 == 0 else [53, 35, 89, 100]) for j in range(2*count)]
        rows.append(dict(image_id=i, sha256=f"{i+1:064x}", split="development", size=[93+i, 117],
                         expressions=refs, pairs=[[2*j, 2*j+1] for j in range(count)]))
    return rows


def _jobs(data, pilot, seed, teacher, hashes):
    folder = pilot/f"seed-{seed}"
    folder.mkdir(parents=True)
    selector = folder/"selector.pt"
    selector.write_bytes(str(seed).encode())
    protocol = dict(manifest=rep._sha(data/"audit.json"), teacher=rep._sha(teacher), examples=15262,
                    device_type="tpu", world_size=4, dataset="refcoco", engineering=False, llm_revision=rep.QWEN,
                    sites=72, maps=4, distance=2, variant="v10", aggregation="max", seed=seed,
                    study_id=f"{seed:032x}", batch_size=4, grad_acc_steps=64, effective_batch=256,
                    max_steps=2000, distill_steps=600, max_seq_len=128, cross_attn_every_n_layers=4,
                    xattn_heads=8, xattn_head_dim=64, lr=1e-4, warmup_ratio=.03, max_grad_norm=1., weight_decay=0.)
    _write(folder/"protocol.json", protocol)
    for arm in "ACXBD":
        tag = f"{seed}-{arm}"
        folder_arm = folder/f"seed-{tag}"
        args = dict(arm=arm, seed=seed, head_digest=rep._sha(selector), llm="qwen3", trainable_precision="fp32",
                    dataset="refcoco", engineering=False, fixed_padding=True, max_steps=2000, batch_size=4,
                    grad_acc_steps=64, max_seq_len=128, diversity_loss_weight=0.,
                    connector_type="gated" if arm in "BD" else "mlp",
                    selection_mode="image_only" if arm in "AB" else "question_aware")
        _write(folder_arm/"config.json", dict(args=args))
        path = folder_arm/"checkpoint_8192.pt"
        path.write_bytes(tag.encode())
        hashes[tag] = rep._sha(path)


def _spec(args, seed, arm, teacher, *, update):
    folder = args.pilot/f"seed-{seed}"
    identity = dict(arm=arm, seed=seed, selector_sha256=rep._sha(folder/"selector.pt"))
    ck = folder/f"seed-{seed}-{arm}"/f"checkpoint_{update*64}.pt"
    return None, ck, identity, update*64, rep._read(folder/"protocol.json")


def _outcome(good):
    return dict(correct=good, valid=True, iou=.5 if good else .125, at_limit=False, bad_syntax=False,
                bad_extent=False, outside_image=False, margin_nats=1.5 if good else -.25)


def _pair(row, j, tag):
    refs = [row["expressions"][i] for i in row["pairs"][j]]
    sites = [r*37+c for r in range(0, 16, 2) for c in range(0, 18, 2)]
    arm = tag[-1]
    entries = [dict(ref=ref, frame=Frame(*row["size"]), sites=[s+side*int(arm not in "AB") for s in sites])
               for side, ref in enumerate(refs)]
    payload, records = [], []
    for side, e in enumerate(entries):
        right = row["image_id"] > 0 or (j == 0 and side == 0)
        metrics = {}
        for name in driver.NATIVE:
            hit = (arm in "CD" and name == "matched" and right) or (arm == "B" and name != "text_only")
            metrics[name] = _outcome(hit)
            records.append((e["ref"], name, metrics[name]))
        payload.append(details.detail(e, entries[1-side], metrics, 72))
    return records, dict(refs=refs), payload


def _produce(root, data, pilot, teacher, rows, limit, arms, wrapper_only=False, *, flags=(), seeds=(42, 43), width=2):
    argv = ["--output", str(root), "--pilot", str(pilot), "--lookwhere-checkpoint", str(teacher),
            "--data-dir", str(data), "--study", "refcoco", "--arms", *arms, "--update", "128",
            "--decoder", "batched", "--batch-size", str(width), "--record-geometry",
            "--seeds", *map(str, seeds), *flags]
    if limit is not None:
        argv += ["--limit", str(limit)]
    args = driver.parse(argv)
    panel = driver.panel(rows, "development", limit)
    if wrapper_only:
        # The obsolete resolver hashed decorators. Only use it in the rejection test.
        resolver = SimpleNamespace(getfile=inspect.getfile, signature=inspect.signature, unwrap=lambda f: f)
        with patch.object(driver, "inspect", resolver):
            reg, _ = driver._register(args, panel, driver._adapter(args))
    else:
        reg, _ = driver._register(args, panel, driver._adapter(args))
    _write(root/"registration.json", reg)
    (root/"turn-000000").mkdir()
    for number in range(0 if args.parallel_score else 4*len(reg["tags"])):
        _write(root/"turn-000000"/f"block-{number}.done",
               dict(plan=driver.fingerprint(reg), rank=number % 4, block=number, ok=True))
    for tag in reg["tags"]:
        for rank in range(4):
            for path, binding, tasks in driver._parts(root, reg, tag, rank, panel):
                path.parent.mkdir(exist_ok=True, parents=True)
                records, cases, payload = zip(*(_pair(rows[i], j, tag) for i, j in tasks), strict=True)
                values = driver._outcomes(records, cases, driver.NATIVE, tag[-1])
                driver._details(path, binding, values, reg, payload)
                if args.scalar_shadow and path.stem == "batch-000000":
                    shadow = {}
                    for condition in ("matched", "swapped"):
                        shadow[condition] = [
                            dict(tokens=True, box=True, correct=True,
                                 abs_iou=abs(.5-payload[0][k]["metrics"][condition]["iou"])
                                 if not payload[0][k]["metrics"][condition]["correct"] else .5)
                            for k in range(2)]
                    driver._shadow(path, binding, shadow)
                digest = driver.fingerprint([binding, values, False])
                driver._write(path, dict(values=values, reuse=False, sha256=digest))
    driver._write(root/"report.json", driver._merge(root, panel, reg))


@pytest.fixture
def make(tmp_path, monkeypatch):
    def fixture(limit=None, groups=("ACXBD",), wrapper_only=False, settings=None):
        data, pilot, pins = tmp_path/"data", tmp_path/"pilot", tmp_path/"pins.json"
        data.mkdir()
        rows = _photos(7)
        path = data/"development.jsonl"
        path.write_text("".join(json.dumps(r)+"\n" for r in rows))
        _write(data/"audit.json", dict(splits=dict(development=dict(
            sha256=rep._sha(path), pairs=9, images=7, expressions=18, unpaired_images=0))))
        teacher = tmp_path/"teacher"
        teacher.write_bytes(b"fixture")
        monkeypatch.setattr(rep, "TEACHER", rep._sha(teacher))
        monkeypatch.setattr(cuda, "AUDIT", rep._sha(data/"audit.json"))
        monkeypatch.setattr(cuda, "PANEL", (7, 9))
        monkeypatch.setattr(rep, "FULL_OUTCOMES", 900)
        monkeypatch.setattr(driver, "checkpoint_spec", _spec)
        hashes = {}
        for seed in (42, 43):
            _jobs(data, pilot, seed, teacher, hashes)
        _write(pins, dict(update=128, audit=cuda.AUDIT, checkpoints=hashes))
        roots = [tmp_path/f"score-{j}" for j in range(len(groups))]
        for j, (root, arms) in enumerate(zip(roots, groups, strict=True)):
            _produce(root, data, pilot, teacher, rows, limit, arms, wrapper_only,
                     **(settings[j] if settings else {}))
        return dict(input_dir=roots, data_dir=data, pilot=pilot, pins=pins, limit=limit,
                    code_root=Path(driver.__file__).resolve().parents[1])
    return fixture


def test_constants():
    assert rep.FULL_OUTCOMES == 2*5068*10*5
    assert driver.NATIVE == rep.CONDITIONS and driver.METRICS == rep.METRICS


def test_full_four_ranks_both_seeds_unequal_pairs(make, tmp_path):
    opts = make()
    out = rep.audit(**opts)
    assert out["status"] == "verified_full" and out["official_cuda_rows"] is False
    assert (out["images"], out["pairs"], out["recipients"], out["rows"]) == (7, 9, 18, 900)
    assert len(out["contrasts"]) == len(out["gated_contrasts"]) == 4
    assert out["bootstrap"] == dict(draws=20000, seed=42, family=4, unit="image", adjustment="per connector")
    assert out["means"]["42-C"]["matched"]["correct"] == pytest.approx((6+1/6)/7)
    assert out["means"]["42-C"]["matched"]["correct"] != pytest.approx(13/18)
    assert out["primary_positive"] is True
    for seed in (42, 43):
        for name in ("C-A", "C-swap", "D-B", "D-swap"):
            result = out["gated_contrasts" if name.startswith("D") else "contrasts"][f"{seed}/{name}"]
            scores = np.array([1/6]+[1.]*6) - int(name == "D-B")
            rng = np.random.default_rng(42)
            ci = np.quantile(scores[rng.integers(7, size=(20000, 7))].mean(1), [.025, .975, .00625, .99375])
            np.testing.assert_allclose(result["ci95_pp"] + result["adjusted_pp"], ci*100, atol=1e-10)
            assert result["delta_pp"] == pytest.approx(scores.mean()*100)
    public = json.dumps(out, allow_nan=False)
    assert str(tmp_path) not in public and "PRIVATE" not in public and '"sites"' not in public
    with pytest.raises(cuda.Invalid):
        cuda._pins(128, opts["pins"])


def test_restricted_hash_panel_and_two_disjoint_jobs(make):
    opts = make(limit=4, groups=("ACX", "DB"))
    out = rep.audit(**opts)
    assert out["images"] == 4 and out["rows"] == 100*out["pairs"] and out["primary_positive"] is None
    assert out["status"] == "restricted_diagnostic" and len(out["registration_sha256"]) == 2
    for limit in (None, 3, 5, 7):
        with pytest.raises(rep.Invalid):
            rep.audit(**dict(opts, limit=limit))
    with pytest.raises(rep.Invalid):
        rep.audit(**dict(opts, input_dir=[*opts["input_dir"], opts["input_dir"][0]]))


def _bad_detail(opts, mutate, tag="42-C"):
    path = opts["input_dir"][0]/tag/"rank-0"/"batch-000000.details"
    record = rep._read(path)
    mutate(record["payload"])
    record["sha256"] = driver.fingerprint([record["binding"], record["payload"]])
    _write(path, record)


@pytest.mark.parametrize("bad", ["direction", "recipient", "average", "flag", "overlap", "geometry", "count",
                                 "tie", "sites", "spacing", "extra", "tamper", "control", "raw_type"])
def test_bad_recipients_even_with_resealed_details(make, bad):
    opts = make()
    tag = "42-A" if bad == "control" else "42-C"

    def mutate(payload):
        first, second = payload[0]
        metrics = first["metrics"]
        if bad == "direction":
            payload[0].reverse()
        elif bad == "recipient":
            payload[0].pop()
        elif bad == "average":
            # Both conditions still have the recorded average, but are impossible individually.
            metrics["matched"]["correct"] = .5
            second["metrics"]["matched"]["correct"] = .5
        elif bad == "flag":
            metrics["matched"]["bad_syntax"] = True
        elif bad == "overlap":
            metrics["matched"]["iou"] = .499999
        elif bad == "geometry":
            first["geometry"]["matched"]["hit"] = not first["geometry"]["matched"]["hit"]
        elif bad == "count":
            first["geometry"]["matched"]["valid_grid_count"] -= 1
        elif bad == "tie":
            metrics["matched"]["margin_nats"] = 0.
        elif bad == "sites":
            first["sites"][0] = 1369
        elif bad == "spacing":
            first["sites"][0] = 1
        elif bad == "extra":
            metrics["unregistered"] = metrics["matched"]
        elif bad == "tamper":
            first["area_px"] += 1
        elif bad == "control":
            metrics["swapped"]["margin_nats"] = 2.
        else:
            metrics["matched"]["iou"] = True

    _bad_detail(opts, mutate, tag)
    with pytest.raises(rep.Invalid):
        rep.audit(**opts)


@pytest.mark.parametrize("bad", ["cuda", "teacher", "selector", "study", "clock", "pins", "order", "repeat",
                                 "non_tpu", "step", "fp16", "cpu_bytes", "linked_pins", "unpaired"])
def test_reject_legacy_or_stale_training_evidence(make, bad):
    opts = make()
    folder = opts["pilot"]/"seed-42"
    record = folder/"protocol.json"
    pins = rep._read(opts["pins"])
    hashes = pins["checkpoints"]
    if bad == "cuda":
        hashes["42-A"] = cuda.CHECKPOINTS_128["43-B"]
    elif bad == "teacher":
        _change(record, teacher="0"*64)
    elif bad == "selector":
        (folder/"selector.pt").write_bytes(b"wrong")
    elif bad == "study":
        _change(record, study_id=cuda.STUDIES[43])
    elif bad == "clock":
        _change(record, max_steps=128)
    elif bad == "pins":
        pins["audit"] = "f"*64
    elif bad == "order":
        hashes["42-A"], hashes["42-C"] = hashes["42-C"], hashes["42-A"]
    elif bad == "repeat":
        hashes["43-X"] = hashes["43-D"]
    elif bad == "non_tpu":
        _change(record, world_size=2, device_type="cuda")
    elif bad == "step":
        pins["update"] = 2000
    elif bad == "fp16":
        path = folder/"seed-42-C"/"config.json"
        _change(path, args=dict(rep._read(path)["args"], trainable_precision=None))
    elif bad == "cpu_bytes":
        (folder/"seed-42-C"/"checkpoint_8192.pt").write_bytes(b"OTHER")
    elif bad == "linked_pins":
        opts["pins"] = opts["input_dir"][0]/"own.json"
    else:
        hashes.pop("43-X")
    _write(opts["pins"], pins)
    with pytest.raises(rep.Invalid):
        rep.audit(**opts)


@pytest.mark.parametrize("bad", ["rank", "missing", "extra", "duplicate", "details", "reduced", "reuse", "turn",
                                 "pending", "identity", "condition", "width", "panel", "profile", "device",
                                 "code", "manifest", "tail", "partial", "count", "raw_margin", "tag_order"])
def test_reject_broken_bindings_and_inventories(make, bad):
    opts = make()
    root = opts["input_dir"][0]
    reg = root/"registration.json"
    folder = root/"42-A"/"rank-0"
    side, score = folder/"batch-000000.details", folder/"batch-000000.json"
    if bad == "rank":
        folder.rename(folder.with_name("rank-4"))
    elif bad == "missing":
        side.unlink()
    elif bad == "extra":
        (folder/"batch-000007.details").write_bytes(side.read_bytes())
    elif bad == "duplicate":
        score.write_bytes((folder/"batch-000001.json").read_bytes())
    elif bad == "details":
        _change(side, binding="a"*64)
    elif bad == "reduced":
        data = rep._read(score)
        data["values"][0][0][0] += .5
        _write(score, data)
    elif bad == "reuse":
        _change(score, reuse=True)
    elif bad == "turn":
        _change(root/"turn-000000"/"block-39.done", ok=1)
    elif bad == "pending":
        (root/"turn-000001").mkdir()
    elif bad == "identity":
        _change(reg, specs=rep._read(reg)["checkpoints"])
    elif bad == "condition":
        _change(reg, study="pathways")
    elif bad == "width":
        _change(reg, budget=32)
    elif bad == "panel":
        _change(reg, panel="f"*64)
    elif bad == "profile":
        _change(reg, mode="profile")
    elif bad == "device":
        _change(reg, world_size=1)
    elif bad == "code":
        _change(reg, code="a"*64)
    elif bad == "manifest":
        (opts["data_dir"]/"development.jsonl").write_text("")
    elif bad == "tail":
        side.write_text(side.read_text()[:-9])
    elif bad == "partial":
        _change(reg, record_geometry=False)
    elif bad == "count":
        _change(reg, pairs=10)
    elif bad == "raw_margin":
        side.write_text(side.read_text().replace("-0.25", "NaN"))
    else:
        _change(reg, tags=list(reversed(rep._read(reg)["tags"])))
    with pytest.raises(ValueError):
        rep.audit(**opts)


@pytest.mark.parametrize("bad", ["delta", "adjusted", "means", "unit", "outcomes", "reused", "extra"])
def test_rebuilds_report(make, bad):
    opts = make(limit=5)
    path = opts["input_dir"][0]/"report.json"
    report = rep._read(path)
    if bad == "delta":
        report["contrasts"]["gated"]["43/D-B"]["delta_pp"] += .001
    elif bad == "adjusted":
        report["contrasts"]["mlp"]["42/C-swap"]["adjusted_pp"][0] -= .01
    elif bad == "means":
        report["means"]["43-X"]["text_only"]["correct"] = .01
    elif bad == "unit":
        report["bootstrap"]["unit"] = "recipient"
    elif bad == "outcomes":
        report["outcomes"] = 506800
    elif bad == "reused":
        report["invariant_copies"] = 1
    else:
        report["private_text"] = "PRIVATE-SENTINEL"
    _write(path, report)
    with pytest.raises(rep.Invalid, match="distributed report"):
        rep.audit(**opts)


def test_public_cli_independent_row_pins_and_no_path_disclosure(make, tmp_path, capsys):
    opts = make()
    root, = opts["input_dir"]
    hashes = {tag: hashlib.sha256(b"".join(p.read_bytes() for p in sorted((root/tag).glob("rank-*/*.details"))))
              .hexdigest() for tag in cuda.KEYS}
    row_pins = tmp_path/"independent.json"
    _write(row_pins, hashes)
    argv = ["--input-dir", str(root), "--data-dir", str(opts["data_dir"]), "--pilot", str(opts["pilot"]),
            "--pins", str(opts["pins"]), "--code-root", str(opts["code_root"]), "--row-pins", str(row_pins)]
    assert rep.main(argv) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["row_sha256"] == hashes and result["independent_row_pins"]
    side = root/"42-C"/"rank-0"/"batch-000000.details"
    side.write_bytes(side.read_bytes() + b"\n")
    assert rep.main(argv) == 1 and "wrong raw score digest" in capsys.readouterr().out
    row_pins.unlink()
    assert rep.main(argv) == 2
    assert str(tmp_path) not in capsys.readouterr().out
    assert rep.main(["--bad-option", "PRIVATE-SENTINEL"]) == 1
    assert "PRIVATE-SENTINEL" not in capsys.readouterr().out


def test_wrapper_only_fingerprint_cannot_prove_code_identity(make):
    opts = make(wrapper_only=True)
    with pytest.raises(rep.Invalid, match="scoring sources"):
        rep.audit(**opts)


FLAGS = ("--parallel-score", "--reuse-vision", "--scalar-shadow")


def test_disjoint_parallel_arms_and_seeds_with_optional_reuse(make):
    settings = [dict(flags=FLAGS, width=3, seeds=[42]), dict(flags=FLAGS, width=3, seeds=[43]),
                dict(flags=("--parallel-score",), width=1), dict(flags=("--parallel-score",), width=1)]
    opts = make(groups=("ACX", "XCA", "B", "D"), settings=settings)
    report = rep.audit(**opts)
    assert report["code"] is None and len(report["registration_sha256"]) == 4 and report["tags"] == 10
    assert report["protocols"]["mlp"]["reuse_vision"] and report["protocols"]["mlp"]["batch_size"] == 3
    assert not report["protocols"]["gated"]["reuse_vision"] and report["protocols"]["gated"]["batch_size"] == 1
    assert report["protocols"]["mlp"]["code"] != report["protocols"]["gated"]["code"]
    assert len(report["scalar_shadow"]) == 6
    assert report["scalar_shadow"]["42-A"]["matched"] == dict(
        recipients=8, tokens=8, box=8, correct=8, abs_iou=3.)
    assert set(report["gated_contrasts"]) == {"42/D-B", "42/D-swap", "43/D-B", "43/D-swap"}
    assert rep.audit(**dict(opts, input_dir=opts["input_dir"][::-1]))["controls"] == report["controls"]


@pytest.mark.parametrize("flags", [("--scalar-shadow",), ("--parallel-score",), ("--reuse-vision",), FLAGS])
def test_flags_all_modes(make, flags):
    opts = make(limit=4, settings=[dict(flags=flags)])
    out = rep.audit(**opts)
    for settings in out["protocols"].values():
        for flag in rep.FLAGS:
            assert settings[flag] == ("--"+flag.replace("_", "-") in flags)
    assert bool(out["scalar_shadow"]) == ("--scalar-shadow" in flags)
    assert out["primary_positive"] is None


@pytest.mark.parametrize("kind", ["width", "flag", "overlap", "missing"])
def test_disjoint_must_be_matched_and_complete(make, kind):
    groups = ("B", "D", "ACX")
    settings = [{}, {}, {}]
    if kind == "width":
        settings[0]["width"] = 4
    elif kind == "flag":
        settings[0]["flags"] = FLAGS
    elif kind == "overlap":
        groups = ("B", "BD", "ACX")
    else:
        settings[0]["seeds"] = [42]
    with pytest.raises(rep.Invalid):
        rep.audit(**make(groups=groups, settings=settings))


@pytest.mark.parametrize("fault", ["missing", "extra", "wrong_flag", "parallel_turn", "binding", "recipient",
                                   "bad_flip", "wrong_type", "condition", "aggregate", "unknown_payload"])
def test_shadow_coverage_and_discrepancies(make, fault):
    opts = make(settings=[dict(flags=FLAGS)])
    root, = opts["input_dir"]
    folder = root/"42-A"/"rank-0"
    path = folder/"batch-000000.shadow"
    if fault == "missing":
        path.unlink()
    elif fault == "extra":
        (folder/"batch-000001.shadow").write_bytes(path.read_bytes())
    elif fault == "wrong_flag":
        _change(root/"registration.json", scalar_shadow=1)
    elif fault == "parallel_turn":
        _write(root/"turn-000000"/"block-0.done", {})
    elif fault == "binding":
        _change(path, sha256="0"*64)
    elif fault == "aggregate":
        report = rep._read(root/"report.json")
        report["scalar_shadow"]["42-D"]["swapped"]["correct"] -= 1
        _write(root/"report.json", report)
    else:
        binding = rep._read(path.with_suffix(".details"))["binding"]
        rows = rep._read(path)["pairs"]
        if fault == "recipient":
            rows["matched"].pop()
        elif fault == "condition":
            del rows["swapped"]
        elif fault == "bad_flip":
            rows["matched"][0]["abs_iou"] = 0.
        elif fault == "wrong_type":
            rows["matched"][0]["box"] = 1
        else:
            rows["matched"][0]["content"] = "PRIVATE"
        _write(path, dict(pairs=rows, sha256=driver.fingerprint([binding, rows])))
    with pytest.raises(rep.Invalid):
        rep.audit(**opts)


def test_shadow_files_rejected_in_strict_mode(make):
    opts = make()
    _write(opts["input_dir"][0]/"42-D"/"rank-2"/"batch-000000.shadow", {})
    with pytest.raises(rep.Invalid, match="additional batch"):
        rep.audit(**opts)


def test_shadow_delta_cannot_preserve_an_impossible_hit(tmp_path):
    path = tmp_path/"one.shadow"
    row = dict(tokens=True, box=True, correct=False, abs_iou=.7)
    payload = dict(matched=[row, row], swapped=[row, row])
    _write(path, dict(pairs=payload, sha256=driver.fingerprint(["x", payload])))
    item = dict(metrics=dict(matched=_outcome(False), swapped=_outcome(False)))
    # The only nonnegative scalar IoU is .125 + .7, which must flip correctness.
    with pytest.raises(rep.Invalid, match="impossible scalar"):
        rep._shadow(path, "x", [item, item])
