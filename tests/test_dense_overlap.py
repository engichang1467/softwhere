"""Offline synthetic checks for image-only leakage candidate generation."""

import hashlib
import itertools
import json
import sys
from io import BytesIO

import numpy as np
import pytest
from PIL import Image, PngImagePlugin
from scipy.cluster.hierarchy import DisjointSet

from lookwhere import dense_overlap as overlap
from lookwhere.dense_audit import digest, write_json
from lookwhere.dense_data import discover_pairs


def _source(root):
    # Deliberately invalid mask content. Discovery may list files, but the
    # image-only audit must never decode or hash masks.
    rng = np.random.default_rng(85)
    source = dict(dataset="ade", train=[], val=[])
    images = [rng.integers(0, 256, (56, 61, 3), dtype=np.uint8) for _ in range(26)]
    for split, folder, numbers in (("train", "training", list(range(22)) + [2]),
                                   ("val", "validation", [0, 1, 25])):
        for part in ("images", "annotations"):
            (root / part / folder).mkdir(parents=True)
        for i, number in enumerate(numbers):
            key = f"private_{split}_{i:02d}"
            path = root / "images" / folder / f"{key}.png"
            meta = PngImagePlugin.PngInfo()
            if (split, i) == ("val", 1):
                meta.add_text("changed", "same visual content, different encoding")
            Image.fromarray(images[number]).save(path, pnginfo=meta)
            (root / "annotations" / folder / f"{key}.png").write_bytes(b"never read")
            source[split].append(dict(id=key, width=61, height=56,
                                      image_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    return (discover_pairs(root, "ade", "train"), discover_pairs(root, "ade", "val"), source)


def _save_audit(audit, source):
    audit.mkdir()
    write_json(audit / "manifest.json", source)
    write_json(audit / "summary.json", dict(dataset="ade", manifest_sha256=digest(source),
                                             train_count=len(source["train"]), val_count=len(source["val"])))


def _descriptor(number, code, color=20):
    return dict(id=str(number), phash=f"{code:016x}", rgb4=bytes([color] * 48).hex(),
                image_sha256=hashlib.sha256(str(number).encode()).hexdigest())


def test_recompressed_and_resized_can_match_without_identical_pixels():
    rng = np.random.default_rng(13)
    image = Image.fromarray(rng.integers(0, 256, (28, 41, 3), dtype=np.uint8)).resize((271, 197))
    encoded = BytesIO()
    image.resize((177, 123)).save(encoded, format="JPEG", quality=80)
    rows = {}
    with Image.open(encoded) as resized:
        for i, example in enumerate([image, resized]):
            phash, colors = overlap._fingerprint(example)
            rows[("ade", "train", str(i))] = dict(phash=phash, rgb4=colors, image_sha256=str(i))
    groups, links = overlap._neighbors(rows.items())
    assert len(groups.subsets()) == 1
    assert links[0]["reason"] == "phash_rgb" and links[0]["rgb_abs_sum"] > 0


def test_index_matches_exhaustive_search_with_cross_band_flips_and_color_guard():
    rng = np.random.default_rng(21)
    rows = {}
    # All bands differ. A search using only identical bands would miss this pair.
    for i, (code, color) in enumerate([(0, 0), (0x0001000100030003, 16), (0, 80)]):
        rows[("ade", "train", str(i))] = _descriptor(i, code, color)
    for _ in range(14):
        base = int.from_bytes(rng.bytes(8))
        for bits in range(11):
            code = base ^ sum(1 << int(b) for b in rng.choice(64, size=bits, replace=False))
            i = len(rows)
            rows[("ade", "train", str(i))] = _descriptor(i, code, int(rng.integers(0, 50)))
    expected = DisjointSet(rows)
    for a, b in itertools.combinations(rows, 2):
        diff = (int(rows[a]["phash"], 16) ^ int(rows[b]["phash"], 16)).bit_count()
        color = abs(int(rows[a]["rgb4"][:2], 16) - int(rows[b]["rgb4"][:2], 16))
        if diff <= 6 and color <= 16:
            expected.merge(a, b)
    groups, links = overlap._neighbors(rows.items())
    assert {frozenset(c) for c in groups.subsets()} == {frozenset(c) for c in expected.subsets()}
    assert groups.connected(("ade", "train", "0"), ("ade", "train", "1"))
    assert not groups.connected(("ade", "train", "0"), ("ade", "train", "2"))
    assert len(links) == len(rows) - len(groups.subsets())


def test_id_and_group_split_stability_and_sensitivity(tmp_path):
    train, val, source = _source(tmp_path)
    manifest, summary = overlap.build_overlap(train, val, source)
    assert overlap.build_overlap(train[::-1], val[::-1], source) == (manifest, summary)
    assert summary["manifest_sha256"] == digest(manifest)
    assert summary["exact_val_count"] == summary["near_val_count"] == 1
    assert summary["flagged_val_count"] == summary["flagged_train_count"] == 2
    assert summary["train_val_groups"] == 2
    assert summary["clean_val_count"] == 1
    assert summary["excluded_train_count"] == 2
    assert summary["fit_count"] + summary["calibration_count"] == 21
    assert summary["calibration_count"] in (2, 3)
    assert summary["fit_groups"] + summary["calibration_groups"] == 20
    assert manifest["train"][0]["flags"] == ["train_val_sha256"]
    assert manifest["train"][1]["flags"] == ["train_val_near_group"]
    assert manifest["train"][2]["group_id"] == manifest["train"][-1]["group_id"]
    assert all(r["partition"] == "val" for r in manifest["val"])
    groups = {name: {r["group_id"] for r in manifest["train"] if r["partition"] == name}
              for name in ("fit", "calibration")}
    assert groups["fit"].isdisjoint(groups["calibration"])
    assert (groups["fit"] | groups["calibration"]).isdisjoint(r["group_id"] for r in manifest["val"])
    changed, _ = overlap.build_overlap(train, val, source, seed=11)
    assert [r["group_id"] for r in changed["train"]] == [r["group_id"] for r in manifest["train"]]
    assert [r["partition"] for r in changed["train"]] != [r["partition"] for r in manifest["train"]]
    source["train"][2]["exclusion"] = "prior_exposure"
    filtered, _ = overlap.build_overlap(train, val, source)
    for i in (2, -1):
        assert filtered["train"][i]["flags"] == ["audit_exclusion_group"]
        assert filtered["train"][i]["partition"] == "excluded"


def test_transitive_scene_exclusion(tmp_path, monkeypatch):
    train, val, source = _source(tmp_path)
    # A -> B -> C. The endpoints differ by twelve bits and cannot match directly.
    codes = iter([0, 0x3f, 0xfff])
    monkeypatch.setattr(overlap, "_fingerprint", lambda image: (f"{next(codes):016x}", "10" * 48))
    source["train"] = source["train"][3:5]
    source["val"] = source["val"][2:]
    manifest, summary = overlap.build_overlap(train[3:5], val[2:], source)
    assert summary["excluded_train_count"] == 2 and summary["clean_val_count"] == 0
    assert summary["group_count"] == 1 and summary["calibration_count"] == 0
    assert len(manifest["links"]) == 2
    assert all(r["partition"] == "excluded" for r in manifest["train"])


def test_cli_privacy_permissions_and_audit_checks(tmp_path, monkeypatch, capsys):
    train, _, source = _source(tmp_path)
    audit, output = tmp_path / "audit", tmp_path / "out"
    _save_audit(audit, source)
    monkeypatch.setattr(sys, "argv", ["dense_overlap", "--root", str(tmp_path), "--audit", str(audit),
                                     "--output", str(output)])
    overlap.main()
    log = json.loads(capsys.readouterr().out)
    assert all(type(n) is int for n in log.values())
    assert log["excluded_train_count"] == 2
    assert "private_" not in json.dumps(log)
    assert output.stat().st_mode & 0o077 == 0
    assert all(p.stat().st_mode & 0o077 == 0 for p in output.iterdir())
    private = overlap.load_overlap(output, audit=audit)
    assert str(tmp_path) not in json.dumps(private)
    assert private["source_manifest_sha256"] == digest(source)
    with pytest.raises(FileExistsError):
        overlap.run_overlap(tmp_path, "ade", audit, output)
    new_output = tmp_path / "second"
    train[0].image.write_bytes(b"changed after source audit")
    with pytest.raises(ValueError, match="SHA-256"):
        overlap.run_overlap(tmp_path, "ade", audit, new_output)
    source["train"][0]["id"] = "wrong"
    write_json(audit / "manifest.json", source)
    with pytest.raises(ValueError, match="disagree"):
        overlap.run_overlap(tmp_path, "ade", audit, new_output)
    assert not new_output.exists()
    changed = tmp_path / "changed"
    _save_audit(changed, source)
    with pytest.raises(ValueError, match="different source audit"):
        overlap.load_overlap(output, audit=changed)
    with pytest.raises(ValueError, match="fingerprint"):
        overlap.load_overlap(changed)


def test_previous_private_index_quarantines_cross_dataset_matches(tmp_path):
    train, val, source = _source(tmp_path)
    prior, _ = overlap.build_overlap(train, val, source)
    prior["dataset"] = "previous"
    prior["train"], prior["val"] = prior["train"][3:4], prior["val"][2:]
    manifest, summary = overlap.build_overlap(train, val, source, reference=prior)
    assert summary["reference_train_count"] == summary["reference_val_count"] == 1
    assert summary["clean_val_count"] == 0
    assert manifest["train"][3]["partition"] == "excluded"
    assert manifest["train"][3]["flags"] == ["reference_group"]
    assert manifest["reference_manifest_sha256"] == digest(prior)
    prior["method"] = {}
    with pytest.raises(ValueError, match="fingerprint"):
        overlap.build_overlap(train, val, source, reference=prior)


def test_invalid_split_or_stale_audit(tmp_path):
    train, val, source = _source(tmp_path)
    with pytest.raises(ValueError, match="fraction"):
        overlap.build_overlap(train, val, source, calibration_fraction=1)
    with pytest.raises(ValueError, match="Missing"):
        overlap.build_overlap(train[1:], val, source)
    source["train"][0]["id"] = "old"
    with pytest.raises(ValueError, match="IDs differ"):
        overlap.build_overlap(train, val, source)
