"""#75 private manifest, runner, recovery and integrity. Fabricated training photos only."""
from argparse import Namespace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from textaware.refcoco import digest
from tools import run_refcoco_menu as run
import test_refcoco_menu as menu_tests

synthetic = menu_tests.synthetic  # Expose the shared pytest fixture in this module.


@pytest.fixture
def tmp_path():
    with TemporaryDirectory(dir=".") as temp:
        yield Path(temp)


def dump(path, obj):
    path.write_text(json.dumps(obj))
    path.chmod(0o600)
    return digest(path)


def document(n=1):
    photos = []
    for i in range(n):
        photos.append(dict(image_id=f"sample-{i}", group_id=i, image=f"private-{i}.png",
                           sha256=f"{i:064x}", size=[80, 40], expressions=[
                               dict(ann_id=1, sent_id=41, text="red bus", box=[0, 0, 30, 40]),
                               dict(ann_id=2, sent_id=42, text="blue car", box=[50, 0, 80, 40])]))
    return dict(schema="k72-menu-v1", dataset="refcocos", role="stress", split="train", purpose="menu",
                eligibility_sha256="b"*64, photos=photos)


def fixture_args(root, n=1):
    doc = document(n)
    images = root/"images"
    images.mkdir()
    for i, row in enumerate(doc["photos"]):
        path = images/row["image"]
        Image.new("RGB", (80, 40), (18+i, 200, 80)).save(path)
        row["sha256"] = digest(path)
    # Synthetic release with a short stress panel. No actual dataset or eligibility certificate.
    release = dict(schema="k72-eligibility-v1", dataset=doc["dataset"], role=doc["role"],
                   purpose="menu", split="train", approved=True, expected_count=n,
                   photos_sha256=run.fingerprint(doc["photos"]), exposure_sha256="c"*64)
    doc["eligibility_sha256"] = dump(root/"release.json", release)
    manifest = root/"panel.json"
    return ["--manifest", str(manifest), "--manifest-sha256", dump(manifest, doc),
            "--eligibility", str(root/"release.json"), "--eligibility-sha256", doc["eligibility_sha256"],
            "--expected-count", str(n), "--images", str(images), "--pilot", str(root/"pilot"),
            "--cache-dir", str(root/"cache"),
            "--lookwhere-checkpoint", str(root/"teacher"), "--reader", "42-B",
            "--output", str(root/"new"), "--device", "cpu"]


def fixed_reader(monkeypatch, synthetic):
    model, processor, *_ = synthetic
    monkeypatch.setattr(run, "_restore", lambda args, device: (model, processor, {"synthetic": True}))


def test_synthetic_smoke_and_completed_resume(tmp_path, monkeypatch, synthetic, capsys):
    """Runnable smoke. Real frozen tiny Qwen, letterbox, menus, scoring and private files."""
    args = fixture_args(tmp_path)
    fixed_reader(monkeypatch, synthetic)
    from textaware import evaluate_refcoco as scalar
    counts = {"scores": 0, "generations": 0}
    score, decode = scalar.score, scalar.decode

    def counted_score(*a, **kw):
        counts["scores"] += 1
        return score(*a, **kw)

    def counted_decode(*a, **kw):
        counts["generations"] += 1
        return decode(*a, **kw)

    monkeypatch.setattr(scalar, "score", counted_score)
    monkeypatch.setattr(scalar, "decode", counted_decode)
    run.main(args)
    out = tmp_path/"new"
    public = capsys.readouterr().out
    assert counts == {"scores": 48, "generations": 24}
    assert json.loads(public)["photos"] == 1
    assert all(x not in public for x in ("red bus", "private-", "sample-", "tokens", "box", "sha256"))
    files = {p.name: digest(p) for p in out.iterdir()}
    assert set(files) == {"registration.json", "photo-000000.json", "complete.json"}
    assert not out.stat().st_mode & 0o077 and all(not p.stat().st_mode & 0o077 for p in out.iterdir())
    seal = run._read(out/"complete.json")
    assert seal["summary"] == json.loads(public)
    monkeypatch.setattr(run.menu, "evaluate_pair", lambda *a, **kw: pytest.fail("Repeated a sealed photo"))
    run.main(args + ["--resume"])
    assert files == {p.name: digest(p) for p in out.iterdir()}
    assert capsys.readouterr().out == public
    for changed in (["--menu-seed", "43"], ["--interpolation", "bicubic"], ["--reader", "43-B"]):
        with pytest.raises(ValueError, match="Stale menu registration"):
            run.main(args + ["--resume"] + changed)
    with pytest.raises(ValueError, match="fresh"):
        run.main(args)
    seal["summary"]["photos"] += 1
    dump(out/"complete.json", seal)
    with pytest.raises(ValueError, match="completion seal"):
        run.main(args + ["--resume"])


def test_interrupt_resume_and_reject_tampering(tmp_path, monkeypatch, synthetic):
    args = fixture_args(tmp_path, 2)
    fixed_reader(monkeypatch, synthetic)
    real = run.menu.evaluate_pair
    attempts = []

    def interrupted(*a, **kw):
        attempts.append(kw["image_key"])
        if len(attempts) == 2:
            raise RuntimeError("interrupted")
        return real(*a, **kw)

    monkeypatch.setattr(run.menu, "evaluate_pair", interrupted)
    with pytest.raises(RuntimeError, match="interrupted"):
        run.main(args)
    out = tmp_path/"new"
    cached = out/"photo-000000.json"
    original = digest(cached)
    assert not (out/"complete.json").exists() and not (out/"photo-000001.json").exists()
    # Rehash a structurally valid but wrongly ranked menu before resuming.
    saved = run._read(cached)
    altered = run._read(cached)
    for field in ("options", "layouts"):
        choices = altered["result"]["menu"][field]
        choices[0], choices[1] = choices[1], choices[0]
    altered["sha256"] = run.fingerprint([altered["binding"], altered["result"]])
    dump(cached, altered)
    with pytest.raises(ValueError, match="teacher ranking"):
        run.main(args + ["--resume"])
    assert len(attempts) == 2
    cached.write_text(json.dumps(saved, sort_keys=True, separators=(",", ":")))
    dump(out/".pending-failed", {"uncommitted": True})
    run.main(args + ["--resume"])
    assert attempts == ["refcocos:sample-0", "refcocos:sample-1", "refcocos:sample-1"]
    assert digest(cached) == original and run._read(out/"complete.json")["summary"]["photos"] == 2
    first, second = run._read(cached), run._read(out/"photo-000001.json")
    dump(cached, second)
    with pytest.raises(ValueError, match="stale"):
        run.main(args + ["--resume"])
    first["result"]["payloads"]["R"][0]["recipients"][1]["iou"] = -1
    dump(cached, first)
    with pytest.raises(ValueError, match="stale"):
        run.main(args + ["--resume"])
    first["sha256"] = run.fingerprint([first["binding"], first["result"]])
    dump(cached, first)
    with pytest.raises(ValueError, match="box or score"):
        run.main(args + ["--resume"])


@pytest.mark.parametrize("field,value", [
    ("split","val"), ("split","testA"), ("purpose","fit"), ("purpose","confirmation"), ("role","primary"),
    ("dataset","refcocog"), ("dataset","refcoco"), ("schema","v0"), ("eligibility_sha256",""),
])
def test_split_boundary_before_restore(tmp_path, monkeypatch, field, value):
    args = fixture_args(tmp_path)
    doc = run._read(tmp_path/"panel.json")
    doc[field] = value
    args[3] = dump(tmp_path/"panel.json", doc)
    monkeypatch.setattr(run, "_restore", lambda *a: pytest.fail("Touched a reader"))
    with pytest.raises(ValueError, match="Unapproved"):
        run.main(args)
    assert not (tmp_path/"new").exists()


@pytest.mark.parametrize("dataset", run.DATASETS)
def test_registered_corpora(tmp_path, dataset):
    panel = dict(document(), dataset=dataset, role=run.ROLES[dataset])
    path = tmp_path/"a.json"
    assert run.load_panel(path, dump(path, panel)) == panel


@pytest.mark.parametrize("fault", ["group_id", "image_id", "image", "sha256", "absolute", "traversal", "val",
                                   "id", "duplicate", "touch", "outside", "nonfinite", "thin", "extra", "prompt"])
def test_manifest_rejects_malformed_pairs(tmp_path, fault):
    panel = document(2)
    a, b = panel["photos"]
    x, y = b["expressions"]
    if fault in ("image_id", "group_id", "sha256", "image"):
        b[fault] = a[fault]
    elif fault == "absolute":
        b["image"] = "/private.png"
    elif fault == "traversal":
        b["image"] = "images/../held.png"
    elif fault == "val":
        b["image"] = "val2014/file.png"
    elif fault == "id":
        x["sent_id"] = True
    elif fault == "duplicate":
        y["ann_id"] = str(x["ann_id"])
    elif fault == "touch":
        x["box"][2] = 51  # Small positive overlap would pass #72's historical eligibility.
    elif fault == "outside":
        x["box"][0] = -1
    elif fault == "nonfinite":
        y["box"][0] = float("nan")
    elif fault == "thin":
        b["size"] = [4000, 40]
    elif fault == "extra":
        b["answer"] = "not allowed"
    elif fault == "prompt":
        y["text"] = "<image> blue car"
    path = tmp_path/"manifest.json"
    with pytest.raises(ValueError):
        run.load_panel(path, dump(path, panel))


def test_permissions_duplicates_and_links(tmp_path, monkeypatch):
    args = fixture_args(tmp_path)
    path, images = tmp_path/"panel.json", tmp_path/"images"
    monkeypatch.setattr(run, "_restore", lambda *a: pytest.fail("Touched a reader"))
    with pytest.raises(ValueError, match="manifest bytes"):
        run.load_panel(path, "0"*64)
    path.chmod(0o644)
    with pytest.raises(ValueError, match="Nonprivate"):
        run.main(args)
    path.chmod(0o600)
    src = images/"private-0.png"
    src.rename(tmp_path/"original.png")
    src.symlink_to((tmp_path/"original.png").resolve())
    with pytest.raises(ValueError, match="linked"):
        run.main(args)
    path.write_text('{"split":"train","split":"val"}')
    with pytest.raises(ValueError, match="Duplicate JSON"):
        run.load_panel(path, digest(path))
    with pytest.raises(SystemExit):
        run.parse(args + ["--output",""])


def test_inventory_and_root_separation(tmp_path):
    args = run.parse(fixture_args(tmp_path))
    args.output = args.images/"new"
    with pytest.raises(ValueError, match="overlap"):
        run._paths(args)
    root = tmp_path/"results"
    root.mkdir(mode=0o700)
    run._atomic(root/"complete.json", {})
    with pytest.raises(ValueError, match="missing sealed"):
        run._inventory(root, 1)
    with pytest.raises(ValueError, match="replace"):
        run._atomic(root/"complete.json", {"x": 1})
    run._atomic(root/"extra.json", {})
    with pytest.raises(ValueError, match="Unexpected"):
        run._inventory(root, 0)


def test_bad_checkpoint_fails_before_restore(tmp_path, monkeypatch):
    from textaware import evaluate
    from textaware.config import QWEN3_REVISION

    fake = tmp_path/"weights"
    fake.write_bytes(b"synthetic")
    spec = (SimpleNamespace(llm_revision=QWEN3_REVISION), fake, dict(seed=42, arm="B"),
            512, dict(dataset="refcoco", manifest=run.TRAIN_AUDIT, engineering=False, grad_acc_steps=4))
    monkeypatch.setattr(evaluate, "checkpoint_spec", lambda *a, **kw: spec)
    monkeypatch.setattr(evaluate, "restore", lambda *a, **kw: pytest.fail("Loaded unverified weights"))
    with pytest.raises(ValueError, match="Wrong B reader"):
        run._restore(Namespace(lookwhere_checkpoint=fake, reader="42-B"), torch.device("cpu"))


@pytest.mark.parametrize("fault", ["approval", "source", "role", "split", "purpose", "size",
                                   "pin", "count", "roster", "short_primary", "short_fallback", "missing"])
def test_unreleased_before_image_access(tmp_path, fault, monkeypatch):
    args = fixture_args(tmp_path, 2)
    release = run._read(tmp_path/"release.json")
    panel = run._read(tmp_path/"panel.json")
    if fault == "approval":
        release["approved"] = False
    elif fault == "source":
        release["dataset"] = "refcoco+"
    elif fault == "role":
        release["role"] = "fallback"
    elif fault == "split":
        release["split"] = "testB"
    elif fault == "purpose":
        release["purpose"] = "confirmation"
    elif fault == "size":
        release["expected_count"] = 3
    elif fault == "count":
        args[args.index("--expected-count")+1] = "1"
    elif fault == "roster":
        panel["photos"].reverse()
    elif fault in ("short_primary", "short_fallback"):
        dataset = "refcoco+" if fault == "short_primary" else "refclef"
        for record in (panel, release):
            record.update(dataset=dataset, role=run.ROLES[dataset])
    pin = dump(tmp_path/"release.json", release)
    panel["eligibility_sha256"] = pin
    args[3] = dump(tmp_path/"panel.json", panel)
    args[args.index("--eligibility-sha256")+1] = pin if fault != "pin" else "0"*64
    if fault == "missing":
        (tmp_path/"release.json").rename(tmp_path/"absent")
    monkeypatch.setattr(run, "_image_path", lambda *a: pytest.fail("Accessed an unapproved photo"))
    with pytest.raises(ValueError):
        run.main(args)
    assert not (tmp_path/"new").exists()


def test_stale_teacher_map_and_block_optimum(monkeypatch):
    scores = torch.arange(1369, dtype=torch.float32)
    frame = run.Frame(1, 1)
    model, image = object(), torch.zeros((1, 3, 518, 518))
    preview, prefix = torch.zeros((1, 3, 154, 154)), torch.zeros((1, 5, 8))
    monkeypatch.setattr(run.menu, "preview_and_teacher", lambda *a: (preview, prefix, scores))
    result = {name+"_sha256": run.menu.tensor_sha(x) for name, x in
              (("image", image), ("preview", preview), ("prefix", prefix), ("map", scores))}
    m = run.menu.build_menu(scores, frame, image_key=1, seed=42)
    result["menu"] = m
    run._rebuild_menu(result, model, image, frame, 1, 42)
    scores[0] = 1.
    with pytest.raises(ValueError, match="teacher scores"):
        run._rebuild_menu(result, model, image, frame, 1, 42)
    scores[0] = 0.
    altered = scores.clone()
    altered[[0,1,37,38]] = 1292.5  # Just below rank 76, changing the best block only.
    result["menu"] = run.menu.build_menu(altered, frame, image_key=1, seed=42)
    assert result["menu"]["options"][:2] == m["options"][:2]
    assert result["menu"]["options"][2] != m["options"][2]
    run.menu.validate_menu(result["menu"], frame, image_key=1, seed=42)
    with pytest.raises(ValueError, match="teacher ranking"):
        run._rebuild_menu(result, model, image, frame, 1, 42)


# Pair verification consumes fabricated sealed JSON only, with no reader or image calls.
def _paired_fixture(root):
    flags = fixture_args(root)
    common = flags[:flags.index("--images")]
    args = run.parse(flags)
    panel = run.load_panel(args.manifest, args.manifest_sha256)
    row = panel["photos"][0]
    folders = []
    for reader, mode in (("43-B", "bicubic"), ("42-B", "bilinear"),
                         ("42-B", "bicubic"), ("43-B", "bilinear")):
        folder = root/f"{reader}-{mode}"
        folder.mkdir(mode=0o700)
        folders.append(str(folder))
        rt = dict(source="f"*64, tokenizer="1"*64, generation="2"*64, precision="3"*64,
                  versions=dict.fromkeys(run._packages("tpu"), "1.0"), device="tpu", amp="torch.bfloat16")
        weights = dict(teacher="4"*64, selector=run.fingerprint([reader, "selector"]),
                       protocol=run.fingerprint([reader, "protocol"]), revision="a"*40,
                       update=128, checkpoint=run.CHECKPOINTS[reader])
        reg = dict(schema="k72-menu-run-v1", dataset=panel["dataset"], role=panel["role"], photos=1,
                   exposure_sha256="c"*64, eligibility_sha256=panel["eligibility_sha256"],
                   manifest_sha256=args.manifest_sha256, reader=reader, weights=weights, runtime=rt,
                   menu_seed=42, interpolation=mode, payloads=list(run.menu.PAYLOADS),
                   options=list(run.menu.OPTIONS), world_size=4)
        menu = run.menu.build_menu(torch.zeros(1369), run.Frame(*row["size"]),
                                   image_key=run._key(panel, row), seed=42)
        result = dict(menu=menu, interpolation=mode, answer_lengths=[18, 18],
                      image_sha256="5"*64, prefix_sha256="6"*64, preview_sha256="7"*64,
                      map_sha256="8"*64, payloads={})
        for p in run.menu.PAYLOADS:
            # H varies across readers, R and R4 may also vary across kernels.
            options = []
            for j in range(4):
                donors = []
                for i in (0, 1):
                    hit = j == (i + int(reader == "43-B") + int(p != "H" and mode == "bicubic"))
                    donors.append(dict(valid=True, correct=hit, iou=float(hit), margin_nats=0.,
                                       true_logp=-1., foil_logp=-1., tokens=[6 + int(hit), 2],
                                       eos=True, at_limit=False, error=None, box=row["expressions"][i if hit else 1-i]["box"]))
                options.append(dict(option=j, recipients=donors, prefix_sha256="6"*64,
                                    core_sha256="a"*64 if p != "R" else "b"*64,
                                    additions_sha256="c"*64 if p == "H" else "d"*64,
                                    media_sha256=run.fingerprint([p, j, reader, mode if p != "H" else None])))
            result["payloads"][p] = options
        _reseal(folder, reg, row, result)
    return common + ["--verify-paired", *folders]


def _reseal(folder, reg, row, result):
    result["fixed_h"] = run.menu.fixed_h_choices(result["payloads"])
    digest = run.fingerprint(reg)
    binding = run._binding(digest, 0, row)
    record = dict(result=result, binding=binding, sha256=run.fingerprint([binding, result]))
    dump(folder/"registration.json", reg)
    dump(folder/"photo-000000.json", record)
    dump(folder/"complete.json", dict(registration_sha256=digest, records_sha256=run.fingerprint([record["sha256"]]),
                                      summary=run.menu.public_summary([result])))


def test_paired_readback_no_scoring(tmp_path, monkeypatch, capsys):
    argv = _paired_fixture(tmp_path)
    def forbidden(*a, **kw):
        pytest.fail("No scoring or image reads during paired verification")
    monkeypatch.setattr(run, "_restore", forbidden)
    monkeypatch.setattr(run, "pixels", forbidden)
    monkeypatch.setattr(run.menu, "evaluate_pair", forbidden)
    run.main(argv)
    output = capsys.readouterr().out
    assert not any(x in output for x in ("sample-", "sha256", "private-", "tokens", "box"))
    verified = json.loads(output)
    assert verified["status"] == "verified_pairs"
    a, b = [verified["cells"][r] for r in ("42-B", "43-B")]
    assert a["bilinear"]["payloads"]["H"] != b["bilinear"]["payloads"]["H"]
    assert a["bilinear"]["payloads"]["R4"] != a["bicubic"]["payloads"]["R4"]
    assert a["bilinear"]["payloads"]["H"] == a["bicubic"]["payloads"]["H"]
    with pytest.raises(SystemExit):
        run.parse(argv + ["--resume"])
    with pytest.raises(SystemExit):
        run.parse(argv[:-1])


@pytest.mark.parametrize("change", ["manifest", "eligibility", "role", "count", "seed", "selector",
                                    "teacher", "checkpoint", "torch-tpu", "libtpu", "versions",
                                    "image", "map", "prefix", "preview", "layout", "h_token",
                                    "h_score", "h_media", "duplicate", "missing", "row", "seal"])
def test_reject_paired_mismatch_even_if_resealed(tmp_path, change):
    args = run.parse(_paired_fixture(tmp_path))
    folder = args.verify_paired[0]
    reg = run._read(folder/"registration.json")
    record = run._read(folder/"photo-000000.json")
    data = record["result"]
    row = run._read(args.manifest)["photos"][0]
    if change in ("manifest", "eligibility"):
        reg[change+"_sha256"] = "0"*64
    elif change == "role":
        reg["role"] = "primary"
    elif change == "count":
        reg["photos"] = 2
    elif change == "seed":
        reg["menu_seed"] = 43
    elif change in ("selector", "teacher", "checkpoint"):
        reg["weights"][change] = "0"*64
    elif change in ("torch-tpu", "libtpu"):
        reg["runtime"]["versions"][change] = "1.1"
    elif change == "versions":
        del reg["runtime"]["versions"]["torch-tpu"]
    elif change in ("image", "map", "prefix", "preview"):
        data[change+"_sha256"] = "0"*64
    elif change == "layout":
        for field in ("options", "layouts"):
            opts = data["menu"][field]
            opts[0], opts[1] = opts[1], opts[0]
    elif change == "h_token":
        data["payloads"]["H"][1]["recipients"][0]["tokens"][0] += 1
    elif change == "h_score":
        data["payloads"]["H"][1]["recipients"][0].update(true_logp=-2., margin_nats=-1.)
    elif change == "h_media":
        data["payloads"]["H"][0]["media_sha256"] = "0"*64
    elif change == "duplicate":
        args.verify_paired[1] = folder
    _reseal(folder, reg, row, data)
    if change == "missing":
        (folder/"complete.json").rename(folder/"old.json")
    if change == "row":
        record["sha256"] = "0"*64
        dump(folder/"photo-000000.json", record)
    if change == "seal":
        seal = run._read(folder/"complete.json")
        seal["summary"]["photos"] = 2
        dump(folder/"complete.json", seal)
    with pytest.raises(ValueError):
        run.verify_paired(args)


def test_tpu_version_pins_and_resume(tmp_path, monkeypatch):
    from contextlib import nullcontext
    pins = {"torch-tpu": "0.3.0", "libtpu": "0.0.54"}
    monkeypatch.setattr(run.importlib.metadata, "version", lambda p: pins.get(p, "v1"))
    assert set(run._versions("cpu")).isdisjoint(pins)
    reg = {"runtime": run._versions("tpu")}
    assert pins.items() <= reg["runtime"].items()
    args = Namespace(output=tmp_path/"versions", resume=False)
    ctx = SimpleNamespace(device=None, is_main=True)
    driver = SimpleNamespace(_together=lambda *a: nullcontext())
    with run._workspace(args, ctx, reg, driver):
        pass
    args.resume = True
    for name in pins:
        previous = pins[name]
        pins[name] = previous + ".1"
        with pytest.raises(ValueError, match="Stale menu registration"):
            with run._workspace(args, ctx, {"runtime": run._versions("tpu")}, driver):
                pytest.fail("Resumed on a changed TPU stack")
        pins[name] = previous


@pytest.mark.parametrize("explicit", [None, "cpu", "tpu", "cuda:1"])
def test_device_selection_reaches_shared_resolver(tmp_path, monkeypatch, explicit):
    import device_utils

    argv = fixture_args(tmp_path)
    assert argv[-2:] == ["--device", "cpu"]
    argv = argv[:-2] + (["--device", explicit] if explicit else [])
    monkeypatch.setenv("SOFTWHERE_BACKEND", "tpu")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setenv("WANDB_MODE", "disabled")
    calls = []

    def init(device):
        calls.append(device)
        return SimpleNamespace(is_main=False)

    monkeypatch.setattr(device_utils, "init_distributed", init)
    monkeypatch.setattr(device_utils, "cleanup_distributed", lambda: calls.append("cleanup"))
    monkeypatch.setattr(run, "run", lambda args, ctx: calls.append(args.device))
    run.main(argv)
    assert calls == [explicit, explicit, "cleanup"]
