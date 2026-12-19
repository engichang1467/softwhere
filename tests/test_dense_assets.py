"""Synthetic checkpoint preflight tests. No model loader or dataset required."""

import hashlib
import json
import os

import pytest

from lookwhere.dense_assets import verify_checkpoint_manifest


def _pin(data):
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


@pytest.fixture
def assets(tmp_path):
    files = {"t242": tmp_path / "private-head.pt", "t243": tmp_path / "other.pt"}
    # Equal sizes make a role swap detectable only by the per-role hash.
    files["t242"].write_bytes(b"head-42")
    files["t243"].write_bytes(b"head-43")
    pins = {role: _pin(path.read_bytes()) for role, path in files.items()}
    manifest = tmp_path / "trusted.json"
    manifest.write_text(json.dumps(pins))
    return manifest, files, pins


def test_verifies_opaque_bytes_and_returns_only_pins(assets, capsys):
    manifest, files, pins = assets
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in (*files.values(), manifest)}
    required = {"t243": str(files["t243"]), "t242": files["t242"]}
    assert verify_checkpoint_manifest(str(manifest), required) == pins
    assert before == {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in before}
    assert set(manifest.parent.iterdir()) == before.keys()
    assert capsys.readouterr() == ("", "")


def test_swapped_and_tampered_files_fail(assets):
    manifest, files, _ = assets
    with pytest.raises(ValueError, match="t242 SHA-256 mismatch"):
        verify_checkpoint_manifest(manifest, {"t242": files["t243"], "t243": files["t242"]})
    files["t243"].write_bytes(b"head-44")
    with pytest.raises(ValueError, match="t243 SHA-256 mismatch"):
        verify_checkpoint_manifest(manifest, files)


def test_fails_before_hashing_for_bad_pins_or_wrong_size(assets, monkeypatch):
    manifest, files, pins = assets
    monkeypatch.setattr(hashlib, "file_digest", lambda *_: pytest.fail("unexpected checkpoint read"))
    files["t242"].write_bytes(b"")
    with pytest.raises(ValueError, match="t242 size mismatch"):
        verify_checkpoint_manifest(manifest, files)
    pins["t243"]["bytes"] = False
    manifest.write_text(json.dumps(pins))
    with pytest.raises(ValueError, match="t243.*byte count"):
        verify_checkpoint_manifest(manifest, files)


@pytest.mark.parametrize("raw", [b"", b"\xff", b"{", b"null", b"[]", b"{}"])
def test_rejects_malformed_manifest(assets, raw):
    manifest, files, _ = assets
    manifest.write_bytes(raw)
    with pytest.raises(ValueError, match="manifest"):
        verify_checkpoint_manifest(manifest, files)


@pytest.mark.parametrize("field", ["t242", "bytes", "sha256"])
def test_duplicate_json_keys_cannot_hide_an_invalid_pin(assets, field):
    manifest, files, _ = assets
    key = f'"{field}":'
    # A parser using the last occurrence would silently accept this manifest.
    manifest.write_text(manifest.read_text().replace(key, f"{key} null, {key}", 1))
    with pytest.raises(ValueError, match="duplicate"):
        verify_checkpoint_manifest(manifest, files)


def test_rejects_oversized_manifest(assets):
    manifest, files, _ = assets
    with manifest.open("ab") as stream:
        stream.truncate(1024 * 1024 + 1)
    with pytest.raises(ValueError, match="exceeds"):
        verify_checkpoint_manifest(manifest, files)


@pytest.mark.parametrize("required", [{}, [], {"": "x"}, {"../t242": "x"}, {"t242": "x"},
                                      {"t242": "x", "backbone": "y"}])
def test_requires_exact_nonempty_role_set(assets, required):
    with pytest.raises(ValueError, match="role"):
        verify_checkpoint_manifest(assets[0], required)


@pytest.mark.parametrize("bad_pin", [
    None, [], {}, {"bytes": 7}, {"sha256": "a" * 64}, {**_pin(b"head-43"), "path": "other.pt"},
    *[{"bytes": n, "sha256": "a" * 64} for n in (0, -1, True, "7", 7.0, None)],
    *[{"bytes": 7, "sha256": s} for s in (None, 123, "a" * 63, "G" * 64, "A" * 64, "a" * 64 + "\n")],
])
def test_rejects_invalid_pin(assets, bad_pin):
    manifest, files, pins = assets
    pins["t243"] = bad_pin
    manifest.write_text(json.dumps(pins))
    with pytest.raises(ValueError, match="t243 requires"):
        verify_checkpoint_manifest(manifest, files)


@pytest.mark.parametrize("kind", ["absent", "directory", "symlink", "fifo"])
def test_nonregular_paths_fail_privately(assets, kind):
    manifest, files, _ = assets
    path = manifest.parent / "private-path"
    if kind == "directory":
        path.mkdir()
    elif kind == "symlink":
        path.symlink_to(files["t242"])
    elif kind == "fifo":
        os.mkfifo(path)
    with pytest.raises(ValueError, match="regular file") as exc:
        verify_checkpoint_manifest(manifest, {**files, "t242": path})
    assert "private-path" not in str(exc.value)
    with pytest.raises(ValueError, match="regular file"):
        verify_checkpoint_manifest(path, files)


def test_detects_replacement_during_read(assets, monkeypatch):
    manifest, files, _ = assets
    digest = hashlib.file_digest

    def replace(stream, algorithm):
        result = digest(stream, algorithm)
        files["t243"].replace(files["t242"])
        return result

    monkeypatch.setattr(hashlib, "file_digest", replace)
    with pytest.raises(ValueError, match="t242 changed during verification"):
        verify_checkpoint_manifest(manifest, files)
