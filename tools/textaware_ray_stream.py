"""Private single-host CPU input service for the frozen caption-only C arm.

Use serve, ready and shutdown with the same --sock-dir (owned, mode 0700).
The listener appears only after the four actors agree. Wait for the service
process to exit after shutdown. Native controls use the same 128-token limit.
The CPU service imports no trainer model instance and never loads weights.
"""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from importlib.util import find_spec
import ipaddress
import json
import os
from pathlib import Path
import re
import signal
import socket
import sys
from tempfile import TemporaryDirectory
from threading import Event, Lock
from time import perf_counter
import zlib

from textaware import ray_stream as wire
from tools import textaware_ray_parity as parity


def _env(root):
    return dict(parity._environment(root), HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
                TPU_VISIBLE_DEVICES="", RAY_EXPERIMENTAL_NOSET_TPU_VISIBLE_CHIPS="1",
                PYTHONUNBUFFERED="1", XDG_CACHE_HOME=str(root / "cache"))


def _cpu():
    wire._require(find_spec("torch_tpu") is None and os.environ.get("SOFTWHERE_BACKEND") == "cpu"
                  and os.environ.get("TORCH_DEVICE_BACKEND_AUTOLOAD") == "0"
                  and os.environ.get("TPU_VISIBLE_CHIPS") == ""
                  and not os.environ.get("CUDA_VISIBLE_DEVICES")
                  and os.environ.get("HF_HUB_OFFLINE") == os.environ.get("HF_DATASETS_OFFLINE") == "1")


def _check_row(data, index):
    # Only the verified PR59 manifest has authority to name a caption JPEG.
    # Reject even in-tree symlinks, including a swapped numeric subdirectory.
    wire._require(type(index) is int and 0 <= index < len(data))
    name = data.dataset[index]["image"]
    wire._require(isinstance(name, str) and re.fullmatch(r"[0-9]+/[0-9]+\.jpg", name))
    folder, photo = name.split("/")
    parent = data.data_dir / folder
    wire._require(not parent.is_symlink() and not (parent / photo).is_symlink())
    parity._check_rows(data, [(index,)])


class _Actor:
    def __init__(self, data_dir, cache_dir, checkpoint):
        _cpu()
        import ray
        from textaware.train import _fixed_collate

        wire._require(ipaddress.ip_address(ray.util.get_node_ip_address()).is_loopback)
        self.data, self.pad, self.marker = parity._dataset(data_dir, cache_dir, checkpoint, 128)
        self.collate = _fixed_collate

    def ready(self):
        return len(self.data), self.pad, self.marker, len(self.data.processor.tokenizer)

    def fetch(self, nonce, pos, index):
        _check_row(self.data, index)
        batch = self.collate([self.data[index]], pad_token_id=self.pad, length=128)
        # No second resize. The model makes the low-resolution view in all arms.
        return nonce, pos, index, {k: t.contiguous().numpy() for k, t in batch.items()}


def _send(conn, nonce, rank, pos, index, result):
    import numpy as np

    ident, offset, key, arrays = result
    wire._require((ident, offset, key) == (nonce, pos, index) and set(arrays) == set(parity._FIELDS))
    buffers = []
    checksum = 0
    for name, dtype, shape in wire._LAYOUT:
        arr = arrays[name]
        wire._require(isinstance(arr, np.ndarray) and arr.shape == shape and arr.dtype == np.dtype(dtype)
                      and arr.flags.c_contiguous)
        buf = memoryview(arr).cast("B")
        checksum = zlib.crc32(buf, checksum)
        buffers.append(buf)
    wire._require(sum(map(len, buffers)) == wire._BYTES)
    conn.sendall(wire._FRAME.pack(nonce, rank, pos, index, wire._BYTES, checksum))
    for buf in buffers:
        conn.sendall(buf)


def _stream(conn, fields, vocab, submit, resolve):
    _, _, rank, depth, count, nonce = fields
    wire._require(rank < 4 and 1 <= depth <= min(count, wire._DEPTH) and count <= wire._MAX)
    conn.sendall(wire._HELLO.pack(*fields) + wire._VOCAB.pack(*vocab))
    pending = deque()

    def dispatch(pos):
        seq, key = wire._JOB.unpack(wire._read(conn, wire._JOB.size))
        wire._require(seq == pos and key < wire._SIZE)
        pending.append((key, submit(nonce, pos, key)))

    try:
        for pos in range(depth):
            dispatch(pos)
        for pos in range(count):
            key, ref = pending.popleft()
            _send(conn, nonce, rank, pos, key, resolve(ref))
            del ref
            if pos + depth < count:
                dispatch(pos + depth)
    finally:
        # On disconnect, drain only this rank's bounded outstanding work. No
        # request survives into the next session, even after early close.
        while pending:
            with suppress(Exception):
                resolve(pending.popleft()[1])


def _listen(folder, vocab, submit, resolve, stopping, on_ready):
    """One independently paced writer per rank. No state shared across runs."""
    path = wire._address(folder)
    active = {}
    guard = Lock()
    fault = Event()

    def serve(conn, fields):
        rank = fields[2]
        with conn:
            try:
                try:
                    _stream(conn, fields, vocab, submit[rank], resolve)
                finally:
                    with guard:
                        del active[rank]
                # Release before acknowledging so immediate repeat is safe.
                conn.sendall(wire._DONE)
            except (ConnectionError, TimeoutError):
                pass
            except Exception:
                fault.set()
                stopping.set()

    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        listener.bind(str(path))  # never unlink or replace a preexisting socket
        identity = path.lstat()
        try:
            path.chmod(0o600)
            listener.listen(8)
            listener.settimeout(0.25)
            on_ready()
            with ThreadPoolExecutor(max_workers=4) as pool:
                try:
                    while not stopping.is_set():
                        try:
                            conn, _ = listener.accept()
                        except TimeoutError:
                            continue
                        try:
                            wire._peer(conn)
                            conn.settimeout(5)
                            msg = wire._read(conn, wire._HELLO.size)
                            fields = wire._HELLO.unpack(msg)
                            magic, op, rank, depth, count, _ = fields
                            wire._require(magic == wire._MAGIC)
                            if op == b"B":
                                wire._require(rank < 4 and 1 <= depth <= min(count, wire._DEPTH)
                                              and count <= wire._MAX)
                                conn.settimeout(180)
                                with guard:
                                    wire._require(rank not in active)
                                    active[rank] = conn
                                    pool.submit(serve, conn, fields)
                                conn = None
                            else:
                                wire._require(op in (b"P", b"S") and rank == depth == count == 0)
                                if op == b"S":
                                    stopping.set()
                                conn.sendall(msg + wire._DONE)
                        except (ValueError, OSError):
                            pass
                        finally:
                            if conn is not None:
                                conn.close()
                finally:
                    listener.close()
                    with guard:
                        for c in active.values():
                            with suppress(OSError):
                                c.shutdown(socket.SHUT_RDWR)
            wire._require(not fault.is_set())
        finally:
            if path.exists() and os.path.samestat(identity, path.lstat()):
                path.unlink()


def _check_network():
    """Check this service's own Ray process tree only, before advertising readiness."""
    import psutil  # bundled with Ray

    root = psutil.Process()
    seen = 0
    for proc in [root, *root.children(recursive=True)]:
        with suppress(psutil.NoSuchProcess):
            for c in proc.net_connections(kind="inet"):
                if c.status == psutil.CONN_LISTEN or c.raddr:
                    for addr in (c.laddr, c.raddr):
                        if addr:
                            ip = ipaddress.ip_address(addr.ip)
                            if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
                                ip = ip.ipv4_mapped
                            wire._require(ip.is_loopback)
                    seen += 1
    wire._require(seen > 0)


def _serve(args, scratch, started):
    _cpu()
    import ray
    from ray._private.services import resolve_ip_for_localhost
    from textaware.caption_overlap import CAPTION_SHA256, VALID

    manifest = args.data_dir / parity._MANIFEST
    wire._require(manifest.is_file() and not manifest.is_symlink()
                  and args.lookwhere_checkpoint.is_file() and args.cache_dir.is_dir()
                  and parity._sha(manifest) == CAPTION_SHA256 and VALID == wire._SIZE)
    wire._require(not ray.is_initialized() and ipaddress.ip_address(
        resolve_ip_for_localhost("127.0.0.1")).is_loopback)
    alias = Path("/proc") / str(os.getpid()) / "cwd"
    temp = alias if alias.exists() and alias.samefile(scratch) else scratch
    stopping = Event()
    with ray.init(address="local", num_cpus=4, num_gpus=0, resources={"TPU": 0},
                  include_dashboard=False, log_to_driver=False, configure_logging=False,
                  object_store_memory=256 * 1024**2, _node_ip_address="127.0.0.1",
                  _temp_dir=str(temp / "ray")) as context:
        wire._require(ipaddress.ip_address(context.address_info["node_ip_address"]).is_loopback)
        wire._require(not any(ray.cluster_resources().get(k) for k in ("GPU", "TPU")))
        actor = ray.remote(num_cpus=1, num_gpus=0, max_restarts=0, max_task_retries=0)(_Actor)
        workers = [actor.remote(args.data_dir, args.cache_dir, args.lookwhere_checkpoint) for _ in range(4)]
        ready = ray.get([w.ready.remote() for w in workers], timeout=240)
        n, pad, marker, size = ready[0]
        wire._require(len(set(ready)) == 1 and n == VALID and 0 <= pad < size and 0 <= marker < size
                      and pad != marker and parity._sha(manifest) == CAPTION_SHA256)

        _check_network()

        def announce():
            print(json.dumps(dict(ready=True, actors=4, length=128, manifest_sha256=CAPTION_SHA256,
                                  startup_s=perf_counter() - started)), flush=True)

        def resolve(ref):
            return ray.get(ref, timeout=120)

        previous = signal.signal(signal.SIGTERM, lambda *_: stopping.set())
        try:
            _listen(args.sock_dir, (pad, marker, size), [w.fetch.remote for w in workers],
                    resolve, stopping, announce)
        finally:
            signal.signal(signal.SIGTERM, previous)
        _check_network()
        end = perf_counter()
    wire._require(parity._sha(manifest) == CAPTION_SHA256)
    print(json.dumps(dict(stopped=True, shutdown_s=perf_counter() - end)), flush=True)


def _path(value):
    if not value.strip() or Path(value) == Path("."):
        raise argparse.ArgumentTypeError("Expected a nonempty directory or file")
    return Path(value).absolute()


def main(argv=None):
    started = perf_counter()
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = p.add_subparsers(dest="command", required=True)
    for action in ("serve", "ready", "shutdown"):
        sub = commands.add_parser(action, allow_abbrev=False)
        sub.add_argument("--sock-dir", required=True, type=_path)
        if action == "serve":
            for name in ("data-dir", "cache-dir", "lookwhere-checkpoint", "scratch-dir"):
                sub.add_argument("--" + name, required=True, type=_path)
    args = p.parse_args(argv)
    if args.command == "ready":
        return 0 if wire.ready(args.sock_dir) else 1
    if args.command == "shutdown":
        wire.shutdown(args.sock_dir)
        return 0
    os.umask(0o077)
    address = wire._address(args.sock_dir)
    wire._require(not address.exists() and not address.is_symlink())
    scratch_root = args.scratch_dir
    wire._require(scratch_root.is_dir() and not scratch_root.is_symlink()
                  and scratch_root.stat().st_uid == os.geteuid() and not scratch_root.stat().st_mode & 0o077)
    for source in (args.data_dir, args.cache_dir, args.lookwhere_checkpoint):
        wire._require(not source.is_symlink() and source.resolve(strict=True) == source)
        for dest in (args.sock_dir, scratch_root):
            wire._require(not dest.is_relative_to(source) and not source.is_relative_to(dest))
    with TemporaryDirectory(dir=scratch_root) as folder:
        scratch = Path(folder)
        # CLI process only. No inherited cloud/HF credentials or accelerator env.
        os.environ.clear()
        os.environ.update(_env(scratch))
        original = Path.cwd()
        try:
            os.chdir(scratch)
            _serve(args, scratch, started)
        finally:
            os.chdir(original)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:
        raise SystemExit(f"TextAware CPU stream failed ({type(error).__name__})") from None
