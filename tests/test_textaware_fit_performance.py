"""Synthetic journals and tiny opaque checkpoint bytes, with the real prefix verifier."""

from hashlib import sha256
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from tools import textaware_fit_performance as fit
from tools import verify_textaware_region_fit as verification


def _write(path, value):
    path.write_text(json.dumps(value) + "\n")


def _pins(root, pre, monkeypatch):
    path = root / "preflight" / "inputs.json"
    _write(path, pre)
    monkeypatch.setattr(fit, "INPUTS_SHA256", sha256(path.read_bytes()).hexdigest())


def _inputs():
    seeds = {}
    for seed in ("42", "43"):
        order = [fit._digest((seed, i)) for i in range(4)]
        prepared = {a: [fit._digest((seed, a, i)) for i in range(4)] for a in fit.TRIALS}
        seeds[seed] = dict(
            rank_order_sha256=order, rank_input_sha256=prepared, inputs_sha256=fit._digest(prepared),
            order_sha256=sha256(b"".join(bytes.fromhex(x) for x in order)).hexdigest(),
            supervised_by_update=dict(caption=[768]*128, region=[192]*128))
    return dict(seeds=seeds, trials=list(fit.TRIALS), steps_per_rank=8192, updates=128,
                fit_sha256=fit._digest("fit"), inputs_sha256=fit._digest({s: b["inputs_sha256"]
                                                                        for s, b in seeds.items()}))


def _capture(root, tag, stop):
    folder = root / "captures" / f"{tag}-fit-{stop}.abcdef"
    folder.mkdir()
    start, end = (1000, 1010) if stop == 1 else (1100, 1300)
    for k, v in (("identity", f"{tag} fit {stop}"), ("exit", 0), ("begin", start), ("end", end)):
        (folder / k).write_text(f"{v}\n")
    with (folder / "sensor.jsonl").open("x") as stream:
        # Out-of-window observations must not affect the maxima.
        for stamp in [start-1, *range(start, end), end]:
            base = 20 if start <= stamp < end else 90
            row = dict(unix=stamp, hbm_pct=[base+x for x in (0, 2, 4, 6)],
                       tensorcore_pct=[1, 2, 3, 4], duty_pct=[10, 20, 30, 40])
            stream.write(json.dumps(row) + "\n")
    return folder


def _record(step, arm):
    ms = {1: 6000., 2: 5000.}.get(step, 1000.)
    row = {"train/step": step, "train/grad_norm": (2. if step % 4 == 0 else 1.),
           "train/lr": fit.pilot._lr(step), "train/trainable_parameters": 20,
           "train/visual_length": 72, "train/text_length": 29., "train/decoder_length": 199.,
           "train/caption_ce": step/10, "train/region_ce": 1., "train/ce_loss": .075*step+.25,
           "train/caption_kl": .3, "train/region_kl": .1, "train/spatial_kl": .25,
           "train/loss": .075*step+.5, "train/diversity_loss": .4,
           "train/caption_answer_tokens": 768., "train/region_answer_tokens": 192.,
           "perf/step_ms": ms, "perf/imgs_per_sec": 256000/ms}
    if step in fit.STOPS:
        row["probe/answer_head_grad"] = .01*step
        if arm == "C":
            row["probe/answer_question_grad"] = .003
    return row


def _build(root, pre, tag):
    trial, seed = tag[:2], tag[2:]
    arm = fit.TRIALS[trial]
    pilot = dict(arm=arm, trial=trial, seed=int(seed), recipe="region-1in4-v1",
                 order_sha256=pre["seeds"][seed]["order_sha256"], fit_sha256=pre["fit_sha256"],
                 selector_sha256=fit._digest(seed), init_sha256=fit._digest((seed, arm)))
    folder = root / "fits" / tag
    folder.mkdir()
    lines = [(json.dumps(_record(i, arm))+"\n").encode() for i in range(1, 129)]
    (folder / "metrics.jsonl").write_bytes(b"".join(lines))
    for j, stop in enumerate(fit.STOPS, 1):
        opaque = f"{tag}-{stop}".encode()
        (folder / f"checkpoint_{stop*64}.pt").write_bytes(opaque)
        result = dict(pilot=pilot, updates=stop, microbatches=stop*64, probes=j, elements=20, horizon=2000,
                      next_lr=fit.pilot._lr(stop), checkpoint_sha256=sha256(opaque).hexdigest(),
                      metrics_sha256=sha256(b"".join(lines[:stop])).hexdigest(),
                      tokens_sha256=fit._digest([[768, 192, 29*256]]*stop),
                      caption_answer_tokens=768*stop, region_answer_tokens=192*stop)
        _write(root / "receipts" / f"{tag}-{stop}.json", result)
    for stop in (1, 128):
        _capture(root, tag, stop)


@pytest.fixture
def bundle(monkeypatch):
    with TemporaryDirectory(dir=Path(__file__).parent) as folder:
        root = Path(folder)
        for d in ("preflight", "captures", "receipts", "fits"):
            (root / d).mkdir()
        pre = _inputs()
        _pins(root, pre, monkeypatch)
        original = verification.read

        def read(path):
            # Substitute only the private digest literal inside the existing verifier.
            obj = original(path)
            if path == root / "preflight" / "inputs.json":
                obj["inputs_sha256"] = "afed0c9de2f5d24429a8396624c7363ed3c15a2dedafd3787eabab3cd04fd6f5"
            return obj

        monkeypatch.setattr(verification, "read", read)
        _build(root, pre, "LA42")
        yield root, pre


def _numeric_only(tree):
    if isinstance(tree, dict):
        for v in tree.values():
            _numeric_only(v)
    elif isinstance(tree, list):
        for v in tree:
            _numeric_only(v)
    else:
        assert isinstance(tree, (int, float)) and math.isfinite(tree)


def test_one_tag_wall_probe_and_sources(bundle, capsys):
    root, _ = bundle
    failed = root / "captures" / "LA42-fit-128.failed"
    failed.mkdir()
    (failed / "exit").write_text("1\n")
    row = fit.report_tag(root, "LA42")
    assert capsys.readouterr().out == ""
    _numeric_only(row)
    assert row["wall_s"] == dict(update1=10, resumed=200, total=210)
    assert row["step_s"] == dict(update1=6, update2=5, sum=137, warm_count=126, warm_median=1)
    assert (row["clipped_count"], row["clipped_fraction"]) == (32, .25)
    assert row["preclip_norm"]["mean"] == 1.25
    assert row["answer_grad"]["head"]["median"] == .64
    assert "question" not in row["answer_grad"]
    assert row["sources"]["caption"]["early"]["ce_nats"] == pytest.approx(1.65)
    assert row["sources"]["caption"]["late"]["ce_nats"] == pytest.approx(11.25)
    assert row["sources"]["region"]["late"]["answer_tokens"] == 192*32
    sensors = row["sensors"]["resumed"]
    assert sensors["sample_count"] == 200 and sensors["span_fraction"] == pytest.approx(199/200)
    assert sensors["metrics"]["hbm_pct"]["pooled"] == dict(min=20, median=23, max=26)
    assert sensors["metrics"]["duty_pct"]["imbalance_pp"]["median"] == 30
    assert sensors["metrics"]["tensorcore_pct"]["pooled"]["median"] == 2.5


def test_cli_and_all_five_boundaries(bundle, capsys, monkeypatch):
    root, pre = bundle
    for tag in fit.TAGS[1:]:
        _build(root, pre, tag)
    calls = []

    def spy(path, tag, stop):
        calls.append((tag, stop))
        verification.verify(path, tag, stop)

    monkeypatch.setattr(fit, "verify", spy)
    args = ["--directory", str(root)]
    assert fit.main(args) == 0
    assert calls == [(tag, stop) for tag in fit.TAGS for stop in fit.STOPS]
    payload = json.loads(capsys.readouterr().out)
    assert tuple(payload) == fit.TAGS
    _numeric_only(payload)
    assert payload["LX43"]["answer_grad"]["question"]["count"] == 5
    output = root / "result.json"
    single = args + ["--tag", "LX43", "--output", str(output)]
    assert fit.main(single) == 0
    assert json.loads(output.read_bytes()) == {"LX43": payload["LX43"]}
    with pytest.raises(SystemExit):
        fit.main(single)
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("fault", ["pin", "rank", "order", "checkpoint", "receipt", "tokens",
                                    "extra", "nan", "inconsistent", "probe", "identity"])
def test_reject_bad_evidence(bundle, fault, monkeypatch):
    root, pre = bundle
    run = root / "fits" / "LA42"
    if fault == "pin":
        with (root / "preflight" / "inputs.json").open("ab") as stream:
            stream.write(b" ")
    elif fault in ("rank", "order"):
        rec = pre["seeds"]["42"]
        if fault == "rank":
            rec["rank_input_sha256"]["LC"].pop()
        else:
            rec["rank_order_sha256"].reverse()
        _pins(root, pre, monkeypatch)
    elif fault == "checkpoint":
        (run / "checkpoint_4096.pt").write_bytes(b"interrupted")
    elif fault in ("receipt", "tokens", "identity"):
        path = root / "receipts" / "LA42-96.json"
        obj = json.loads(path.read_bytes())
        if fault == "receipt":
            obj["next_lr"] = math.inf
        elif fault == "identity":
            obj["pilot"]["init_sha256"] = fit._digest("other")
        else:
            obj["tokens_sha256"] = fit._digest("other")
        _write(path, obj)
    else:
        path = run / "metrics.jsonl"
        rows = path.read_text().splitlines()
        if fault == "extra":
            rows.append(rows[-1])
        else:
            row = json.loads(rows[0])
            if fault == "probe":
                del row["probe/answer_head_grad"]
            else:
                row["train/caption_ce"] = math.nan if fault == "nan" else 8.
            rows[0] = json.dumps(row)
        path.write_text("\n".join(rows)+"\n")
    with pytest.raises(ValueError):
        fit.report_tag(root, "LA42")


@pytest.mark.parametrize("fault", ["duplicate", "exit", "stage", "missing", "empty", "partial", "nan",
                                    "bad_time", "overlap", "short", "duplicate_poll"])
def test_reject_bad_capture(bundle, fault):
    root, _ = bundle
    window = root / "captures" / "LA42-fit-128.abcdef"
    sensor = window / "sensor.jsonl"
    if fault == "duplicate":
        another = root / "captures" / "LA42-fit-128.xyz123"
        another.mkdir()
        (another / "exit").write_text("0")
    elif fault == "exit":
        (window / "exit").write_text("1")
    elif fault == "stage":
        (window / "identity").write_text("LA42 smoke 128")
    elif fault == "missing":
        (window / "end").unlink()
    elif fault == "empty":
        sensor.write_text("")
    elif fault == "bad_time":
        (window / "begin").write_text("NaN")
    elif fault == "overlap":
        (window / "begin").write_text("1001")
    elif fault == "short":
        (window / "end").write_text("1101")
    elif fault == "duplicate_poll":
        with sensor.open("a") as stream:
            stream.write(sensor.read_text().splitlines()[1] + "\n")
    else:
        rows = sensor.read_text().splitlines()
        record = json.loads(rows[1])
        record["hbm_pct"] = [1, 2, 3, None if fault == "partial" else math.nan]
        rows[1] = json.dumps(record)
        sensor.write_text("\n".join(rows) + "\n")
    with pytest.raises(ValueError):
        fit.report_tag(root, "LA42")
