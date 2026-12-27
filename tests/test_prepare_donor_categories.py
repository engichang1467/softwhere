"""Tiny category lookup, with no benchmark records or photograph files."""
import hashlib
import json

import pytest

from tools import prepare_donor_categories as sidecar


def fixture(tmp_path, monkeypatch, *, changed=False):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    root = tmp_path / "private"
    root.mkdir(mode=0o700)
    (root / "audit.json").write_text("{}")
    records = [dict(id=i, image_id=1, bbox=[i*10, 0, 3, 3], category_id=7) for i in (1, 2)]
    annotations = [dict(raw_anns=json.dumps(a), split="train", image_id=a["image_id"],
                        ann_id=a["id"], category_id=a["category_id"]) for a in records]
    training = root / "tiny.parquet"
    pq.write_table(pa.Table.from_pylist(annotations), training)
    refs = [dict(ann_id=1, box=[10, 0, 14 if changed else 13, 3]),
            dict(ann_id=2, box=[20, 0, 23, 3])]
    row = dict(image_id=1, expressions=refs, pairs=[[0, 1]])
    panel = root / "development.jsonl"
    panel.write_text(json.dumps(row) + "\n")
    for attr, file in [("SOURCE", training), ("MANIFEST", panel), ("AUDIT", root/"audit.json")]:
        monkeypatch.setattr(sidecar, attr, hashlib.sha256(file.read_bytes()).hexdigest())
    return training, root, root / "categories.json"


def test_refuse_nonhistorical_population(tmp_path, monkeypatch):
    args = fixture(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="Unexpected historical support"):
        sidecar.prepare(*args)
    assert not args[-1].exists()


def test_reject_mismatched_geometry(tmp_path, monkeypatch):
    args = fixture(tmp_path, monkeypatch, changed=True)
    with pytest.raises(ValueError, match="geometry mismatch"):
        sidecar.prepare(*args)
    assert not args[-1].exists()


def test_changed_file_pin(tmp_path, monkeypatch):
    args = fixture(tmp_path, monkeypatch)
    args[0].write_bytes(b"changed")
    with pytest.raises(ValueError, match="Changed input"):
        sidecar.prepare(*args)
