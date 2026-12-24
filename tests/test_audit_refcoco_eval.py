"""Synthetic development shards only. Nothing here loads images or a model."""

import hashlib
import json
from collections import defaultdict

import numpy as np
import pytest

from tools import audit_refcoco_eval as check
from tools.merge_refcoco_eval import merge_reports


def _write(path, value):
    path.write_text(json.dumps(value))


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _lines(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def _image(i, pairs):
    refs = []
    for j in range(2 * pairs):
        refs.append(dict(sent_id=i*100+j, box=[0, 0, 28, 28] if j % 2 else [50, 50, 150, 150]))
    return dict(image_id=i, size=[200, 200], split="development", expressions=refs,
                pairs=[[2*j, 2*j+1] for j in range(pairs)])


def _make(root, monkeypatch, update=128):
    images = [_image(10, 2), _image(11, 1), _image(12, 0)]
    manifest = root / "development.jsonl"
    _lines(manifest, images)
    meta = dict(images=3, expressions=6, unpaired_images=1, pairs=3, sha256=_digest(manifest))
    _write(root / "audit.json", dict(splits=dict(development=meta)))
    monkeypatch.setattr(check, "AUDIT", _digest(root / "audit.json"))
    monkeypatch.setattr(check, "PANEL", (2, 3))
    pins = {}
    for key in check.KEYS:
        folder = root / key
        folder.mkdir()
        seed, arm = key.split("-")
        pins[key] = hashlib.sha256(f"{key}/{update}".encode()).hexdigest()
        records, totals, sizes = [], defaultdict(list), defaultdict(list)
        for image in images[:2]:
            per_image = defaultdict(list)
            for pair in image["pairs"]:
                for j in pair:
                    ref = image["expressions"][j]
                    for name in check.CONDITIONS:
                        swapped = name.startswith("swapped")
                        hit = image["image_id"] == 10
                        if arm in "BD":
                            hit = (j == 0) if seed == "42" else not hit
                        if arm == "A" or (swapped and arm in "CD"):
                            hit = False
                        if arm == "X":
                            hit = j == int(swapped)
                        valid = name != "text_only"
                        row = dict(valid=valid, iou=.5 if hit and valid else 0., correct=hit and valid,
                                   at_limit=False, bad_syntax=not valid, bad_extent=False,
                                   outside_image=False, margin_nats=-.375 - check.KEYS.index(key))
                        if valid:
                            count = 1 if j % 2 else 8
                            row.update(hit=True, target_fraction=count/72, donor_fraction=(9-count)/72,
                                       padding_fraction=0., jaccard=1. if arm in "AB" else .6)
                        if name == "matched":
                            row["center_correct"] = j % 2 == 0
                            sizes["small" if j % 2 else "large"].append(row["correct"])
                        for k, v in row.items():
                            per_image[f"{name}/{k}"].append(v)
                        records.append(dict(image_id=image["image_id"], sent_id=ref["sent_id"],
                                            indices=pair, condition=name, **row))
            for k, values in per_image.items():
                totals[k].append(np.mean(values))
        _lines(folder / f"{key}.jsonl", records)
        means = {k: float(np.mean(v)) for k, v in totals.items()}
        by_size = {k: dict(expressions=len(v), accuracy=float(np.mean(v))) for k, v in sizes.items()}
        _write(folder / "report.json", dict(split="development", images=2, audit=check.AUDIT,
               update=update, full=False, checkpoints={key: pins[key]}, means={key: means},
               matched_by_size={key: by_size}, status="diagnostic"))
    if update == 128:
        monkeypatch.setattr(check, "CHECKPOINTS_128", pins)
    _write(root / "pins.json", dict(update=update, audit=check.AUDIT, checkpoints=pins))
    merged = merge_reports(root, update, arms=tuple("ABCDX"))
    _write(root / "merged.json", merged)
    if update == 128:
        # Stand in for the public table on this small private fixture.
        synthetic = {k: (v["delta_pp"], *v["ci95_pp"], *v["adjusted_pp"], v["planned_images_5pp"])
                     for k, v in (merged["contrasts"] | merged["gated_contrasts"]).items()}
        monkeypatch.setattr(check, "PUBLISHED_128", synthetic)
    return root


@pytest.fixture
def panel(tmp_path, monkeypatch):
    return _make(tmp_path, monkeypatch)


def _audit(root, update=128, **kwargs):
    return check.audit(root, root, update, merged=root / "merged.json", **kwargs)


def _args(root):
    return ["--data-dir", str(root), "--input-dir", str(root), "--update", "128",
            "--merged", str(root / "merged.json")]


def test_public_pins():
    assert len(check.CHECKPOINTS_128) == len(set(check.CHECKPOINTS_128.values())) == 10
    assert set(check.CHECKPOINTS_128) == set(check.KEYS)
    for h in [check.AUDIT, *check.CHECKPOINTS_128.values(), *check.SELECTORS.values()]:
        assert len(h) == 64 and bytes.fromhex(h).hex() == h


def test_valid_matches_merger_and_weights_images(panel, capsys):
    assert check.main(_args(panel)) == 0
    result = json.loads(capsys.readouterr().out)
    assert (result["images"], result["recipients"], result["rows"]) == (2, 6, 300)
    assert result["status"] == "hold" and result["raw_rows"] == "verified"
    assert not result["checkpoint_bytes_verified"] and not result["independent_row_pins"]
    # Both images have mass 1/2, even though the first has four of six recipients.
    assert result["contrasts"]["42/C-A"]["delta_pp"] == 50
    assert len(result["gated_contrasts"]) == 4 and len(result["controls"]) == 2
    _write(panel / "rows.json", result["row_sha256"])
    assert _audit(panel, row_pins=panel / "rows.json")["independent_row_pins"]
    with (panel / "42-A/42-A.jsonl").open("a") as stream:
        stream.write(" ")
    with pytest.raises(check.Invalid):
        _audit(panel, row_pins=panel / "rows.json")


def test_independent_row_hash_detects_semantically_identical_reserialization(panel):
    hashes = _audit(panel)["row_sha256"]
    _write(panel / "archive.json", hashes)
    path = panel / "42-B/42-B.jsonl"
    path.write_text(path.read_text().replace('": ', '":'))
    with pytest.raises(check.Invalid, match="digest"):
        _audit(panel, row_pins=panel / "archive.json")


@pytest.mark.parametrize("broken", [
    "duplicate", "omit", "extra", "reorder", "no_text", "invalid_json", "duplicate_field",
    "invalid_id", "wrong_pair", "wrong_recipient", "unknown_condition", "nonboolean", "bad_iou",
    "false_positive", "overlap_invalid", "flags", "nan", "infinite", "bad_padding", "off_grid",
    "hit", "jaccard", "raster", "donor", "center", "extra_field", "negative_control",
])
def test_reject_corrupted_rows(panel, broken):
    path = panel / "42-A/42-A.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if broken == "duplicate":
        rows[5] = rows[0]
    elif broken == "omit":
        del rows[0]
    elif broken == "extra":
        rows.append(rows[-1])
    elif broken == "reorder":
        rows[0], rows[5] = rows[5], rows[0]
    elif broken == "no_text":
        rows = [r for r in rows if r["condition"] != "text_only"]
    elif broken == "negative_control":
        rows[1].update(correct=True, iou=.5)
    elif broken == "raster":
        rows[2]["padding_fraction"] = 1/72
    elif broken == "donor":
        rows[0]["donor_fraction"] = rows[2]["donor_fraction"] = 2/72
    elif broken not in {"duplicate_field", "invalid_json"}:
        fields = {
            "invalid_id": dict(image_id=10.0), "wrong_pair": dict(indices=[1, 0]),
            "wrong_recipient": dict(sent_id=123), "unknown_condition": dict(condition="other"),
            "nonboolean": dict(correct=0), "bad_iou": dict(iou=-.1), "false_positive": dict(iou=.5),
            "overlap_invalid": dict(valid=False, bad_extent=True, iou=.1), "flags": dict(bad_syntax=True),
            "nan": dict(iou=float("nan")), "infinite": dict(margin_nats=float("inf")),
            "bad_padding": dict(padding_fraction=-1), "off_grid": dict(target_fraction=.2),
            "hit": dict(hit=False), "jaccard": dict(jaccard=.51), "center": dict(center_correct=False),
            "extra_field": dict(extraneous=True),
        }
        rows[0].update(fields[broken])
    _lines(path, rows)
    if broken == "duplicate_field":
        path.write_text('{"valid":true,' + path.read_text()[1:])
    if broken == "invalid_json":
        path.write_text("invalid")
    with pytest.raises(ValueError):
        _audit(panel)


@pytest.mark.parametrize("field", ["audit", "update", "full", "split", "images", "means",
                                    "matched_by_size", "checkpoints", "wrong_arm", "additional_arm"])
def test_shard_identity_and_aggregates(panel, field):
    path = panel / "42-A/report.json"
    data = json.loads(path.read_text())
    if field == "means":
        data[field]["42-A"]["swapped/margin_nats"] = 0.
    elif field == "matched_by_size":
        data[field]["42-A"]["small"]["expressions"] += 1
    elif field == "checkpoints":
        data[field]["42-A"] = check.CHECKPOINTS_128["43-A"]
    elif field in ("wrong_arm", "additional_arm"):
        data["checkpoints"]["43-A"] = data["checkpoints"]["42-A"]
        if field == "wrong_arm":
            del data["checkpoints"]["42-A"]
    else:
        data[field] = {"audit": "b"*64, "full": 0, "split": "fit", "images": 3, "update": 2000}[field]
    _write(path, data)
    with pytest.raises(check.Invalid, match="shard"):
        _audit(panel)


@pytest.mark.parametrize("field", ["contrasts", "gated_contrasts", "bootstrap", "status", "controls"])
def test_tampered_merged_result(panel, field):
    path = panel / "merged.json"
    report = json.loads(path.read_text())
    if field == "status":
        report[field] = "review controls before validation"
    elif field == "bootstrap":
        report[field]["family"] = 8
    elif field == "controls":
        report[field]["43"]["donor_swap_pp"] += .05
    else:
        next(iter(report[field].values()))["adjusted_pp"][0] += .01
    _write(path, report)
    with pytest.raises(check.Invalid, match="merged"):
        _audit(panel)


def test_missing_input_and_partial_shards(panel, capsys):
    assert check.main(_args(panel / "unavailable")) == 2
    assert json.loads(capsys.readouterr().out)["raw_rows"] == "unavailable"
    assert check.main(_args(panel) + ["--pilot", str(panel / "absent")]) == 2
    assert json.loads(capsys.readouterr().out)["raw_rows"] == "unverified"
    (panel / "43-X/43-X.jsonl").unlink()
    assert check.main(_args(panel)) == 1
    result = capsys.readouterr().out
    assert str(panel) not in result and json.loads(result)["status"] == "rejected"


@pytest.mark.parametrize("name", ["audit.json", "development.jsonl"])
def test_manifest_tampering(panel, name):
    with (panel / name).open("a") as stream:
        stream.write(" ")
    with pytest.raises(check.Invalid):
        _audit(panel)


def test_update2000_requires_new_pins(tmp_path, monkeypatch):
    root = _make(tmp_path, monkeypatch, 2000)
    with pytest.raises(FileNotFoundError):
        _audit(root, 2000)
    path = root / "pins.json"
    assert _audit(root, 2000, pins=path)["raw_rows"] == "verified"
    record = json.loads(path.read_text())
    record["checkpoints"]["42-A"] = check.CHECKPOINTS_128["42-A"]
    _write(path, record)
    with pytest.raises(check.Invalid, match="stale"):
        _audit(root, 2000, pins=path)


def test_optional_pilot_checks_bytes_without_loading_weights(panel, monkeypatch):
    selectors = {}
    for seed in (42, 43):
        folder = panel / f"seed-{seed}"
        folder.mkdir()
        _write(folder / "protocol.json", dict(
            study_id=check.STUDIES[seed], seed=seed, manifest=check.AUDIT, dataset="refcoco", engineering=False,
            sites=72, maps=4, grad_acc_steps=32, batch_size=8, world_size=2, effective_batch=256,
            max_steps=2000, distill_steps=600, distance=2, max_seq_len=128,
            llm_revision="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
            teacher="14c6bc607aca099e54ae717c4707f76b89b5552259e2bb586c87c53f0442aea1"))
        (folder / "selector.pt").write_text(str(seed))
        selectors[seed] = _digest(folder / "selector.pt")
        for arm in "ABCDX":
            checkpoint = folder / f"seed-{seed}-{arm}/checkpoint_4096.pt"
            checkpoint.parent.mkdir()
            checkpoint.write_text(f"{seed}-{arm}/128")
    monkeypatch.setattr(check, "SELECTORS", selectors)
    assert _audit(panel, pilot=panel)["checkpoint_bytes_verified"]
    checkpoint.write_text("corrupt")
    with pytest.raises(check.Invalid, match="checkpoint bytes"):
        _audit(panel, pilot=panel)


def test_duplicate_score_file_with_consistently_relabelled_report(panel):
    src, dst = panel / "42-A", panel / "43-A"
    (dst / "43-A.jsonl").write_bytes((src / "42-A.jsonl").read_bytes())
    original = json.loads((src / "report.json").read_text())
    copied = json.loads((dst / "report.json").read_text())
    for k in ("means", "matched_by_size"):
        copied[k]["43-A"] = original[k]["42-A"]
    _write(dst / "report.json", copied)
    with pytest.raises(check.Invalid, match="identical raw"):
        _audit(panel)


def test_public_rounding_tolerance_and_contradiction(panel, monkeypatch):
    key = "42/C-A"
    delta, *rest = check.PUBLISHED_128[key]
    monkeypatch.setitem(check.PUBLISHED_128, key, (delta + .0049, *rest))
    assert _audit(panel)["published_contrasts_verified"]
    monkeypatch.setitem(check.PUBLISHED_128, key, (delta + .0051, *rest))
    with pytest.raises(check.Invalid, match="published"):
        _audit(panel)


def test_bootstrap_with_unequal_fractional_image_scores():
    from tools.merge_refcoco_eval import compute_contrasts

    rng = np.random.default_rng(12)
    scores = {key: {c: rng.integers(0, 7, 37)/6 for c in check.CONDITIONS} for key in check.KEYS}
    flat = {(int(key[:2]), key[-1], c): vec for key, record in scores.items() for c, vec in record.items()}
    result = check._statistics(scores)
    for k, connector in (("contrasts", "mlp"), ("gated_contrasts", "gated")):
        check._same(result[k], compute_contrasts(flat, connector), "wrong paired interval")
