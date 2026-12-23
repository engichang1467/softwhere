"""End-to-end synthetic enrollment checks. No production manifests or model outputs."""
import json
from hashlib import sha256

from PIL import Image
import pytest

from tools import audit_textaware_panels as audit
from tools import freeze_textaware_development as freeze


def _write(path, data):
    path.write_text(json.dumps(data))


def _lines(path, data):
    path.write_text("".join(json.dumps(row) + "\n" for row in data))


@pytest.fixture
def panel(tmp_path, monkeypatch):
    # Use the actual freezer as an independent oracle. Fill the 64-pair cap,
    # leave fit-origin rows over, and exercise a truncated relation block.
    photos = tmp_path / "ade" / "images" / "training"
    photos.mkdir(parents=True)
    for folder in ("review", "more-review"):
        (tmp_path / folder).mkdir()
    inventory = []
    limits = {"cc": 4, "cr": 5, "fc": 64, "fr": 5}
    pins = {}
    monkeypatch.setattr(audit, "LIMITS", limits)
    monkeypatch.setattr(freeze, "LIMITS", limits)
    monkeypatch.setattr(audit, "_PREFIX", 64)
    monkeypatch.setattr(audit, "_PINS", pins)

    def item(origin="fit"):
        j = len(inventory)
        name = f"ADE_train_{j:08d}"
        path = photos / (name + ".jpg")
        Image.new("RGB", (12, 10), (j*3, j*3, j*3)).save(path)
        inventory.append(dict(id=name, group_id=f"hidden-group-{j}", flags=[], partition=origin,
                              image_sha256=sha256(path.read_bytes()).hexdigest()))
        with Image.open(path) as im:
            return dict(id=name, image=f"images/training/{name}.jpg", sha256=audit.fingerprint(im),
                        reviewed=False, fresh=False,
                        questions=[dict(question="Secret object one?", answer="blue", target=[2]),
                                   dict(question="Secret object two?", answer="white", target=[9])])

    for task, n in limits.items():
        rows = sorted([item("calibration" if task[0] == "c" else "fit") for _ in range(n)],
                      key=freeze._ordering)
        folder = "review" if task[0] == "c" else "more-review"
        _lines(tmp_path / folder / (task + ".jsonl"), rows)
        pins[task] = audit.digest(rows)
        if task == "fc":
            _lines(tmp_path / "review/fc.jsonl", rows)
            pins["fc_prefix"] = pins["fc"]

    # Reserve one smoke image and three private caption matches.
    smoke = [item()]
    _lines(tmp_path / "smoke.jsonl", smoke)
    pins["smoke"] = audit.digest(smoke)
    for _ in range(3):
        item()
    split = dict(train=inventory)
    pins["split"] = audit.digest(split)
    monkeypatch.setattr(freeze, "ADE_GROUPS_SHA256", pins["split"])
    _write(tmp_path / "ade-neighbors.json", split)
    screen = dict(ade_groups_sha256=pins["split"], scanned=audit.VALID, ade_train=len(inventory),
                  excluded_groups=[x["group_id"] for x in inventory[-3:]], excluded_ade=3,
                  exact_groups=0, near_groups=3, method=audit._METHOD,
                  caption_sha256=audit.CAPTION_SHA256, index_sha256=audit.INDEX_SHA256)
    _write(tmp_path / "caption-excluded.json", screen)
    pins["overlap"] = audit.digest(screen)
    bundles = []
    for j in range(2):
        votes = {task: dict(accepted=list(range(n)), excluded={}) for task, n in limits.items()}
        if j:
            votes["fr"] = dict(accepted=list(range(4)), excluded={"4": "private comment"})
        bundle = {"0": {k: votes[k] for k in ("cc", "cr", "fc")}, "1": {"fr": votes["fr"]}}
        for i, name in enumerate(("review", "more-review")):
            _write(tmp_path / name / f"private-reviewer{j}.json", bundle[str(i)])
        bundles.append(audit.digest(bundle))
    pins["votes"] = audit.digest(sorted(bundles))
    locked = tmp_path / "locked"
    pins["summary"] = audit.digest(freeze.freeze(tmp_path, locked))
    for name in audit._PANELS:
        pins[name] = audit.digest(freeze._rows(locked / (name + ".jsonl")))
    return tmp_path


def test_reproduces_freeze_and_redacts(panel, capsys):
    audit.main(["--folder", str(panel)])
    raw = capsys.readouterr().out
    result = json.loads(raw)
    report = result["audit"]
    assert result["sha256"] == audit.digest(report)
    assert report["canonical_sha256"] == audit._PINS
    assert report["timing"] == "after scoring launched"
    assert not any(report[k] for k in ("confirmation_eligible", "preregistered", "fresh", "human_reviewed"))
    assert report["panels"]["color"]["origin"] == {"calibration": 4, "fit": 60}
    assert report["panels"]["fit-color"]["images"] == 4
    assert report["enrollment"]["fr"]["review_excluded"] == 1
    assert report["enrollment"]["cr"]["unanimous_not_enrolled"] == 1
    assert report["distinct_enrolled_crops"] == report["distinct_enrolled_groups"] == 76
    assert report["collisions"] == dict(repeated_groups=0, repeated_images=0, repeated_crops=0,
                                        smoke_groups=0, screened_caption_groups=0, reserved_images=0,
                                        reserved_crops=0)
    forbidden = (str(panel), "ADE_train", "private-reviewer", "private comment", "Secret object",
                 "hidden-group", freeze._rows(panel / "review/cc.jsonl")[0]["sha256"])
    assert all(value not in raw for value in forbidden)
    for folder in ("review", "more-review"):
        file = panel / folder / "private-reviewer0.json"
        file.rename(file.with_name("anonymous.json"))
    assert audit.audit(panel) == result


@pytest.mark.parametrize("case", ["overlap", "vote", "candidate", "smoke", "summary", "locked",
                                  "split", "image", "duplicate_key", "unknown_round", "link"])
def test_rejects_tampering(panel, case):
    if case == "overlap":
        path = panel / "caption-excluded.json"
        obj = freeze._read(path)
        obj["excluded_groups"][0] = "hidden-group-0"  # preserve exclusion count
        _write(path, obj)
    elif case == "vote":
        path = panel / "more-review/private-reviewer1.json"
        _write(path, {"fr": dict(accepted=[0, 1, 2, 4], excluded={"3": "private comment"})})
    elif case == "unknown_round":
        path = panel / "more-review/private-reviewer1.json"
        _write(path, {"fc": dict(accepted=[0], excluded={})})
    elif case in ("smoke", "candidate"):
        path = panel / ("smoke.jsonl" if case == "smoke" else "review/cr.jsonl")
        rows = freeze._rows(path)
        rows[-1]["questions"][0]["target"] = [23]
        _lines(path, rows)
    elif case == "summary":
        path = panel / "locked/summary.json"
        obj = freeze._read(path)
        obj["confirmation_eligible"] = True
        _write(path, obj)
    elif case == "locked":
        path = panel / "locked/fit-relation.jsonl"
        path.write_bytes(path.read_bytes().rstrip())
    elif case == "split":
        path = panel / "ade-neighbors.json"
        obj = freeze._read(path)
        obj["train"][0]["partition"] = "fit"
        _write(path, obj)
    elif case == "image":
        (panel / "ade/images/training/ADE_train_00000000.jpg").write_bytes(b"changed")
    elif case == "duplicate_key":
        path = panel / "review/private-reviewer0.json"
        path.write_text('{"cc":{},' + path.read_text()[1:])
    elif case == "link":
        path = panel / "review/fc.jsonl"
        path.unlink()
        path.symlink_to(panel / "more-review/fc.jsonl")
    with pytest.raises(ValueError):
        audit.audit(panel)


@pytest.mark.parametrize("case", ["group", "smoke", "crop", "caption"])
def test_reject_even_if_source_resealed(panel, case, monkeypatch):
    if case == "crop":
        orig = audit._image
        monkeypatch.setattr(audit, "_image", lambda *a: (orig(*a)[0], b"identical"))
    else:
        path = panel / "ade-neighbors.json"
        data = freeze._read(path)
        rows = data["train"]
        i = {"group": 1, "smoke": -4, "caption": -1}[case]
        rows[0]["group_id"] = rows[i]["group_id"]
        _write(path, data)
        audit._PINS["split"] = audit.digest(data)
        for target, pin, key in (("caption-excluded.json", "overlap", "ade_groups_sha256"),
                                 ("locked/summary.json", "summary", "original_ade_groups_sha256")):
            path = panel / target
            obj = freeze._read(path)
            obj[key] = audit._PINS["split"]
            _write(path, obj)
            audit._PINS[pin] = audit.digest(obj)
    with pytest.raises(ValueError):
        audit.audit(panel)


def test_cli_does_not_echo_private_errors(panel, capsys):
    (panel / "more-review/private-reviewer1.json").write_text("secret error")
    with pytest.raises(SystemExit):
        audit.main(["--folder", str(panel)])
    captured = capsys.readouterr()
    assert not captured.out and "Private enrollment audit failed" in captured.err
    assert str(panel) not in captured.err and "secret" not in captured.err and "reviewer" not in captured.err
