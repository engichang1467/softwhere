"""Signed gate updates and deterministic four-image smoke inputs, CPU controls only."""
import hashlib
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from textaware.refcoco import FORMAT, load_manifest
from tools.probe_gate_precision import crossed_reference, inputs, probe
from tools.refcoco_smoke_subset import prepare


@pytest.mark.parametrize("lr", [1e-4, 1e-5])
def test_real_adamw_and_reference(lr):
    rows = probe(torch.device("cpu"), lr)
    assert len(rows) == 2 * 4 * 3 * 8
    assert all(row["delta"] == 0 and row["tanh_delta"] == 0 for row in rows if row["grad"] == 0)
    fp = [row for row in rows if row["grad"] and row["dtype"] == "torch.float32"]
    bf = [row for row in rows if row["grad"] and row["dtype"] == "torch.bfloat16"]
    assert len(fp) == len(bf) == 64
    assert all(row["delta"] for row in fp)
    assert all(row["bf16_down"] < row["before"] < row["bf16_up"] for row in bf)
    assert all(row["delta"] == 0 for row in bf if row["initial"] == 1.0)
    if lr == 1e-5:
        assert all(row["delta"] == 0 for row in bf)


def test_independent_moment_rounding_and_master_rounding():
    x, gradients = inputs()
    fp = crossed_reference(x, gradients, torch.float32, torch.float32, 1e-4)
    mixed = crossed_reference(x, gradients, torch.float32, torch.bfloat16, 1e-4)
    bf = crossed_reference(x, gradients, torch.bfloat16, torch.float32, 1e-4)
    assert len(fp) == len(mixed) == len(bf) == 8
    for (p, _), (q, _) in zip(fp, bf, strict=True):
        torch.testing.assert_close(p, q, atol=0, rtol=0)
    assert any(not torch.equal(r[0], s[0]) for r, s in zip(fp, mixed, strict=True))
    assert not any(r[1][-3:].count_nonzero() for r in bf)


def _panel(root: Path):
    rows = []
    for i in range(5):
        image = root / f"{i}.jpg"
        image.write_bytes(bytes([i]))
        rows.append(dict(image=image.name, image_id=i, sha256=hashlib.sha256(bytes([i])).hexdigest(),
                         expressions=[dict(sent_id=j) for j in (10, 11, 12)],
                         pairs=[[1, 2], [0, 2]] if i else []))
    txt = "".join(json.dumps(row) + "\n" for row in rows)
    (root / "engineering.jsonl").write_text(txt)
    (root / "audit.json").write_text(json.dumps(dict(
        format=FORMAT, splits=dict(engineering=dict(sha256=hashlib.sha256(txt.encode()).hexdigest())))))


def test_four_photos_and_no_other_splits(tmp_path):
    _panel(tmp_path)
    output = tmp_path / "tiny"
    assert prepare(tmp_path, output)["engineering_only"]
    rows = load_manifest(output, "engineering")
    assert [r["image_id"] for r in rows] == [1, 2, 3, 4]
    assert all(r["pairs"] == [[0, 1]] and r["expressions"][0]["sent_id"] == 11 for r in rows)
    with pytest.raises(ValueError):
        load_manifest(output, "fit")
    with pytest.raises(FileExistsError):
        prepare(tmp_path, output)


def test_subset_fails_closed(tmp_path):
    _panel(tmp_path)
    with pytest.raises(ValueError, match="Insufficient"):
        prepare(tmp_path, tmp_path / "too-many", photos=5)
    (tmp_path / "1.jpg").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        prepare(tmp_path, tmp_path / "bad")
