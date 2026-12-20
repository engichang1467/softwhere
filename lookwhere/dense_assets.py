"""Read-only integrity checks for local checkpoints, before any deserialization."""

from collections.abc import Mapping
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import stat


def _unique_fields(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate role or field in checkpoint manifest")
    return obj


@contextmanager
def _regular_file(path, label):
    def opener(name, flags):
        return os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK)

    try:
        path = Path(path)
        with open(path, "rb", opener=opener) as stream:
            before = os.fstat(stream.fileno())
            if not stat.S_ISREG(before.st_mode):
                raise ValueError(f"{label} must be a regular file")
            yield stream, before.st_size
            after = path.stat(follow_symlinks=False)
            if (not os.path.samestat(before, after) or before.st_size != after.st_size
                    or before.st_ctime_ns != after.st_ctime_ns or before.st_mtime_ns != after.st_mtime_ns):
                raise ValueError(f"{label} changed during verification")
    except (OSError, TypeError):
        raise ValueError(f"cannot read {label} as a local regular file") from None


def verify_checkpoint_manifest(
    manifest_path: str | Path, required: Mapping[str, str | Path],
) -> dict[str, dict[str, int | str]]:
    """Check exactly the requested role -> local path pairs against trusted JSON.

    Supply trusted UTF-8 JSON (up to 1 MiB) mapping each role to
    {"bytes": positive integer, "sha256": lowercase hex}. Pass regular files
    such as cache blobs directly. Return verified role metadata without paths.
    Raise ValueError on any failure. A later loader must still guard against
    replacement between this preflight and loading.
    """
    if not isinstance(required, Mapping) or not required:
        raise ValueError("expected a nonempty mapping of checkpoint roles to paths")
    for role in required:
        if not isinstance(role, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", role):
            raise ValueError("invalid checkpoint role")

    with _regular_file(manifest_path, "checkpoint manifest") as (stream, size):
        if size > 1024 * 1024:
            raise ValueError("checkpoint manifest exceeds 1 MiB")
        try:
            pins = json.loads(stream.read(size).decode("utf-8"), object_pairs_hook=_unique_fields)
        except (json.JSONDecodeError, UnicodeError, RecursionError):
            raise ValueError("invalid checkpoint manifest JSON") from None
    if not isinstance(pins, dict) or pins.keys() != required.keys():
        raise ValueError("checkpoint manifest must match the required roles exactly")

    # Validate all pins before hashing any potentially large files.
    for role, pin in pins.items():
        if not isinstance(pin, dict) or pin.keys() != {"bytes", "sha256"}:
            raise ValueError(f"{role} requires exactly bytes and sha256")
        if type(pin["bytes"]) is not int or pin["bytes"] <= 0:
            raise ValueError(f"{role} requires a positive integer byte count")
        if not isinstance(pin["sha256"], str) or not re.fullmatch("[0-9a-f]{64}", pin["sha256"]):
            raise ValueError(f"{role} requires a lowercase SHA-256 digest")

    for role, path in required.items():
        with _regular_file(path, role) as (stream, size):
            if size != pins[role]["bytes"]:
                raise ValueError(f"{role} size mismatch")
            if hashlib.file_digest(stream, "sha256").hexdigest() != pins[role]["sha256"]:
                raise ValueError(f"{role} SHA-256 mismatch")
    return pins
