"""One ordered CPU caption stream per rank, without a Ray client or pickle.

Start the input clock before next(iter_batches(...)). Startup and the first
bounded dispatch occur on the first next(). Consume the iterator or close it
on early exit. A fresh connection and request ID are used for every replay.
The service and its clients must run as the same user on one Linux host.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
import os
from pathlib import Path
import socket
import stat
import struct
from typing import Iterator, TYPE_CHECKING
import zlib

if TYPE_CHECKING:
    import torch


# Network byte order for headers, fixed little-endian tensor payloads.
_MAGIC = b"SWC62v01"
_HELLO = struct.Struct("!8scBBI16s")
_JOB = struct.Struct("!II")
_FRAME = struct.Struct("!16sBIIII")
_VOCAB = struct.Struct("!III")
_DONE = b"DONE"
_SIZE = 558_115
_MAX = (_SIZE + 3) // 4
_DEPTH = 8
_LAYOUT = (
    ("input_ids", "<i8", (1, 128)),
    ("attention_mask", "<i8", (1, 128)),
    ("labels", "<i8", (1, 128)),
    ("question_mask", "|b1", (1, 128)),
    ("pixel_values", "<f4", (1, 3, 518, 518)),
)
_BYTES = 128 * (3 * 8 + 1) + 3 * 518 * 518 * 4


def _require(ok):
    if not ok:
        raise ValueError("Invalid TextAware CPU stream")


def _address(folder: Path) -> Path:
    _require(isinstance(folder, Path) and folder != Path("."))
    info = folder.lstat()
    _require(stat.S_ISDIR(info.st_mode) and info.st_uid == os.geteuid()
             and stat.S_IMODE(info.st_mode) == 0o700 and folder.resolve() == folder.absolute())
    path = folder.absolute() / "caption.sock"
    _require(len(os.fsencode(path)) < 108)
    return path


def _peer(conn):
    pid, uid, _ = struct.unpack("3i", conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
    _require(pid > 0 and uid == os.geteuid())


def _read(conn, size):
    buf = bytearray(size)
    view = memoryview(buf)
    while view:
        n = conn.recv_into(view)
        if not n:
            raise ConnectionError("Incomplete TextAware CPU stream")
        view = view[n:]
    return buf


def _connect(folder, message):
    path = _address(folder)
    info = path.lstat()
    _require(stat.S_ISSOCK(info.st_mode) and info.st_uid == os.geteuid()
             and stat.S_IMODE(info.st_mode) == 0o600)
    conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        conn.settimeout(180)
        conn.connect(str(path))
        _peer(conn)
        conn.sendall(message)
        _require(_read(conn, len(message)) == message)
        return conn
    except BaseException:
        conn.close()
        raise


def _control(folder, action):
    message = _HELLO.pack(_MAGIC, action, 0, 0, 0, os.urandom(16))
    with _connect(folder, message) as conn:
        _require(_read(conn, len(_DONE)) == _DONE)


def ready(sock_dir: Path) -> bool:
    """True only after the local service has validated all four actors."""
    try:
        _control(sock_dir, b"P")
    except (FileNotFoundError, ConnectionRefusedError):
        return False
    return True


def shutdown(sock_dir: Path) -> None:
    """Request a clean stop after the last iterator. Also wait for CLI exit."""
    _control(sock_dir, b"S")


def _decode(payload, vocab):
    import numpy as np
    import torch

    _require(len(payload) == _BYTES)
    pad, marker, size = vocab
    _require(0 <= pad < size <= 1_000_000 and 0 <= marker < size and marker != pad)
    fields = {}
    offset = 0
    for name, dtype, shape in _LAYOUT:
        arr = np.ndarray(shape, dtype=dtype, buffer=payload, offset=offset)
        fields[name] = arr
        offset += arr.nbytes
    _require(offset == len(payload))
    ids, attn, labels, q, pixels = fields.values()
    used = int((attn == 1).sum())
    first = int((labels[0] != -100).argmax())
    _require(0 < first < used and (attn[0, :used] == 1).all() and (attn[0, used:] == 0).all()
             and (ids >= 0).all() and (ids < size).all() and (ids[0, used:] == pad).all()
             and (ids == marker).sum() == 1 and (ids[0, :first] == marker).any()
             and (labels[0, :first] == -100).all() and (labels[0, used:] == -100).all()
             and np.array_equal(labels[0, first:used], ids[0, first:used])
             and (q.view("u1") <= 1).all() and q.any() and not q[0, first:].any()
             and not (ids[q] == marker).any() and np.isfinite(pixels).all())
    return {name: torch.from_numpy(arr) for name, arr in fields.items()}


def _receive(conn, nonce, rank, pos, index, vocab):
    header = _FRAME.unpack(_read(conn, _FRAME.size))
    _require(header[:-1] == (nonce, rank, pos, index, _BYTES))
    payload = _read(conn, _BYTES)
    _require(zlib.crc32(payload) == header[-1])
    return _decode(payload, vocab)


def iter_batches(sock_dir: Path, rank: int, indices: list[int],
                 prefetch: int = 4) -> Iterator[dict[str, torch.Tensor]]:
    """One input per yield. A returned batch releases exactly one dispatch credit."""
    _require(type(rank) is int and 0 <= rank < 4 and type(prefetch) is int and 1 <= prefetch <= _DEPTH)
    _require(isinstance(indices, list) and 0 < len(indices) <= _MAX
             and all(type(i) is int and 0 <= i < _SIZE for i in indices))
    keys = tuple(indices)
    depth = min(prefetch, len(keys))
    nonce = os.urandom(16)
    message = _HELLO.pack(_MAGIC, b"B", rank, depth, len(keys), nonce)
    with _connect(sock_dir, message) as conn:
        vocab = _VOCAB.unpack(_read(conn, _VOCAB.size))
        conn.sendall(b"".join(_JOB.pack(i, keys[i]) for i in range(depth)))
        # Only one completed frame can sit in the client. Other credits stay
        # in the actor queue and object store, with no unbounded producer.
        with ThreadPoolExecutor(max_workers=1) as reader:
            try:
                future = reader.submit(_receive, conn, nonce, rank, 0, keys[0], vocab)
                for i in range(len(keys)):
                    batch = future.result()
                    if i + depth < len(keys):
                        conn.sendall(_JOB.pack(i + depth, keys[i + depth]))
                    if i + 1 < len(keys):
                        future = reader.submit(_receive, conn, nonce, rank, i + 1, keys[i + 1], vocab)
                    else:
                        _require(_read(conn, len(_DONE)) == _DONE)
                    yield batch
            finally:
                # Wake a pending receive before waiting for its thread on early close.
                with suppress(OSError):
                    conn.shutdown(socket.SHUT_RDWR)
