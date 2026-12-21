"""Only synthetic caption bytes and in-process Unix endpoints."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
from importlib.util import find_spec
from io import BytesIO
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from textaware import ray_stream as client
from tools import textaware_ray_stream as service


@pytest.fixture
def root():
    with TemporaryDirectory(dir=Path(__file__).parent) as folder:
        yield Path(folder)


def _arrays(key):
    data = {name: np.zeros(shape, dtype=dtype) for name, dtype, shape in client._LAYOUT}
    data["input_ids"].fill(3)
    data["input_ids"][0, :4] = [9, 1, 7, 8]
    data["attention_mask"][0, :4] = 1
    data["labels"].fill(-100)
    data["labels"][0, 2:4] = [7, 8]
    data["question_mask"][0, 1] = True
    data["pixel_values"][0, 0, 0, 0] = key
    return data


def _submit(nonce, seq, key):
    return nonce, seq, key, _arrays(key)


@contextmanager
def _running(folder, submit=_submit):
    stopping, started = Event(), Event()
    assert not client.ready(folder)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(service._listen, folder, (3, 9, 20), [submit]*4,
                             lambda ref: ref, stopping, started.set)
        try:
            assert started.wait(4) and client.ready(folder)
            assert client._address(folder).stat().st_mode & 0o777 == 0o600
            yield
        finally:
            if not stopping.is_set() and started.is_set():
                client.shutdown(folder)
            stopping.set()
            future.result(timeout=5)
    assert not client._address(folder).exists()


def _consume(root, rank, indices, depth=4):
    seq = []
    for batch in client.iter_batches(root, rank, indices, depth):
        assert set(batch) == set(service.parity._FIELDS)
        seq.append(int(batch["pixel_values"][0, 0, 0, 0]))
        for k, v in _arrays(seq[-1]).items():
            actual = batch[k]
            assert actual.device.type == "cpu" and actual.is_contiguous()
            assert actual.numpy().dtype == v.dtype and actual.shape == v.shape
            assert actual.numpy().tobytes() == v.tobytes()
        batch["pixel_values"].zero_()
    return seq


def test_stalled_rank_credits_independent_restart(root):
    calls = []
    fifth = Event()
    def submit(nonce, seq, key):
        calls.append((nonce, seq, key))
        if seq == 4:
            fifth.set()
        return _submit(nonce, seq, key)

    with _running(root, submit):
        schedule = [9, 2, 4, 2, 5, 0, 1, 2, 3]
        it = client.iter_batches(root, 0, schedule)
        assert not calls
        assert next(it)["pixel_values"][0, 0, 0, 0] == 9
        assert fifth.wait(3)
        with pytest.raises(ConnectionError):
            next(client.iter_batches(root, 0, [1]))
        with ThreadPoolExecutor(max_workers=3) as pool:
            tasks = [pool.submit(_consume, root, rank, schedule, depth)
                     for rank, depth in ((1, 1), (2, 2), (3, 8))]
            assert all(task.result(timeout=15) == schedule for task in tasks)
        assert sum(token == calls[0][0] for token, _, _ in calls) == 5
        assert [int(x["pixel_values"][0, 0, 0, 0]) for x in it] == schedule[1:]
        for _ in range(2):
            assert _consume(root, 0, schedule) == schedule
        assert len(calls) == 6*len(schedule) and len({x[0] for x in calls}) == 6


def test_early_close(root):
    with _running(root):
        stream = client.iter_batches(root, 1, list(range(40)))
        next(stream)
        stream.close()
        assert _consume(root, 2, [3, 2]) == [3, 2]


@pytest.mark.parametrize("rank,indices,depth", [
    (-1, [0], 1), (True, [0], 4), (4, [0], 2), (0, [], 1), (0, [False], 1),
    (1, [-1], 1), (1, [client._SIZE], 1), (1, [1.0], 1), (1, [1], 0), (1, [1], 9),
])
def test_reject_requests_before_connect(root, rank, indices, depth):
    with pytest.raises(ValueError):
        next(client.iter_batches(root, rank, indices, depth))


def test_private_address_and_no_replacement(root):
    folder = root / "owner"
    folder.mkdir(mode=0o700)
    link = root / "alias"
    link.symlink_to(folder, target_is_directory=True)
    with pytest.raises(ValueError):
        client.ready(link)
    folder.chmod(0o755)
    with pytest.raises(ValueError):
        client.ready(folder)
    folder.chmod(0o700)
    stale = client._address(folder)
    stale.write_bytes(b"other")
    with pytest.raises(ValueError):
        client.ready(folder)
    with pytest.raises(OSError):
        service._listen(folder, (), [], None, Event(), lambda: None)
    assert stale.read_bytes() == b"other"


def test_bad_headers_crc_and_short_read():
    class Buffer(BytesIO):
        recv_into = BytesIO.readinto
    header = [b"x"*16, 2, 5, 7, client._BYTES, 1]
    for i in range(5):
        bad = header.copy()
        bad[i] = b"y"*16 if not i else bad[i]+1
        with pytest.raises(ValueError):
            client._receive(Buffer(client._FRAME.pack(*bad)), *header[:4], (3, 9, 20))
    with pytest.raises(ConnectionError):
        client._receive(Buffer(client._FRAME.pack(*header) + b"short"), *header[:4], (3, 9, 20))
    with pytest.raises(ValueError):
        client._receive(Buffer(client._FRAME.pack(*header) + bytes(client._BYTES)), *header[:4], (3, 9, 20))


@pytest.mark.parametrize("key", ["input_ids", "labels", "attention_mask", "question_mask", "pixel_values"])
def test_invalid_payloads(key):
    arrays = _arrays(1)
    arrays[key].fill(np.nan if key == "pixel_values" else 0)
    blob = bytearray(b"".join(arr.tobytes() for arr in arrays.values()))
    with pytest.raises(ValueError):
        client._decode(blob, (3, 9, 20))
    arrays[key] = np.zeros((1, 1))
    with pytest.raises(ValueError):
        service._send(None, b"a", 2, 1, 4, (b"a", 1, 4, arrays))
    with pytest.raises(ValueError):
        service._send(None, b"a", 2, 1, 4, (b"a", 1, 5, _arrays(5)))


def test_environment_paths_and_peers(root, monkeypatch):
    monkeypatch.setenv("SYNTHETIC_SECRET", "do-not-send")
    env = service._env(root)
    assert "SYNTHETIC_SECRET" not in env and "RAY_ADDRESS" not in env
    assert env["HF_HUB_OFFLINE"] == env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] == "1"
    assert env["RAY_USAGE_STATS_ENABLED"] == env["TORCH_DEVICE_BACKEND_AUTOLOAD"] == "0"
    assert env["CUDA_VISIBLE_DEVICES"] == env["TPU_VISIBLE_CHIPS"] == env["TPU_VISIBLE_DEVICES"] == ""
    sock, peer = socket.socketpair()
    with sock, peer, monkeypatch.context() as m:
        m.setattr(client.os, "geteuid", lambda: -1)
        with pytest.raises(ValueError):
            client._peer(sock)
    data = SimpleNamespace(data_dir=root, dataset=[])
    class Rows:
        data_dir = root
        dataset = data.dataset
        def __len__(self):
            return len(self.dataset)
    (root / "0").mkdir()
    (root / "0/1.jpg").write_bytes(b"test")
    (root / "0/2.jpg").symlink_to(root / "0/1.jpg")
    row = dict(image="0/1.jpg", conversations=[dict(value="<image> test"), dict(value="yes")])
    data.dataset.append(row)
    service._check_row(Rows(), 0)
    for bad in ("../unsafe.jpg", "/0/1.jpg", "0/2.jpg", "0/../0/1.jpg", "0/non_numeric.jpg"):
        row["image"] = bad
        with pytest.raises(ValueError):
            service._check_row(Rows(), 0)


@pytest.mark.skipif(find_spec("ray") is None or find_spec("torch_tpu") is not None,
                    reason="Only the isolated CPU Ray extra can start a service")
def test_synthetic_ray_service(root):
    pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    from textaware.config import QWEN3_REVISION

    work, channel, data, cache = (root / x for x in ("scratch", "socket", "data", "cache"))
    for d in (work, channel, data, cache):
        d.mkdir(mode=0o700)
    checkpoint = root / "lookwhere_dinov2.pt"
    checkpoint.write_bytes(b"never load")
    words = ["[UNK]", "[PAD]", "user", "assistant", "test", "question", "yes", "no"]
    backend = Tokenizer(models.WordLevel(dict(zip(words, range(len(words)))), unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]")
    tok.chat_template = ("user {{ messages[0]['content'] }} assistant "
                         "{% if messages|length > 1 %}{{ messages[1]['content'] }}{% endif %}")
    snapshot = cache / "models--Qwen--Qwen3-1.7B" / "snapshots" / QWEN3_REVISION
    tok.save_pretrained(snapshot)
    (snapshot / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
    (data / "0").mkdir()
    rows = []
    for i in range(8):
        name = f"0/{i}.jpg"
        Image.new("RGB", (45, 20), (30*i, 0, 0)).save(data / name)
        rows.append(dict(image=name, conversations=[
            {"from": "human", "value": "<image>\ntest question"},
            {"from": "gpt", "value": "yes" if i % 2 else "no"}]))
    raw = json.dumps(rows).encode()
    (data / service.parity._MANIFEST).write_bytes(raw)

    # Only this test child substitutes the synthetic manifest; the public CLI
    # never accepts a user-supplied digest or an alternate dataset size.
    script = (
        "from tools import textaware_ray_stream as s\n"
        "from textaware import caption_overlap as c\n"
        f"c.CAPTION_SHA256 = '{sha256(raw).hexdigest()}'\n"
        "c.VALID = s.wire._SIZE = 8\n"
        "s.main()\n"
    )
    cmd = [sys.executable, "-B", "-c", script, "serve", "--sock-dir", str(channel),
           "--scratch-dir", str(work), "--cache-dir", str(cache), "--data-dir", str(data),
           "--lookwhere-checkpoint", str(checkpoint)]
    proc = subprocess.Popen(cmd, env=service._env(root), stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)
    try:
        deadline = monotonic() + 180
        while proc.poll() is None and not client.ready(channel) and monotonic() < deadline:
            sleep(0.1)
        if proc.poll() is not None:
            pytest.fail(proc.communicate()[0][-2000:])
        assert client.ready(channel)
        for _ in range(2):
            for rank in range(4):
                a, b = client.iter_batches(channel, rank, [rank, rank+4])
                assert set(a) == set(service.parity._FIELDS)
                assert a["pixel_values"].shape == (1, 3, 518, 518)
                assert a["pixel_values"][0, 0].mean() < b["pixel_values"][0, 0].mean()
                assert a["question_mask"].sum() == 2
                assert a["labels"].ne(-100).sum() == 1
        client.shutdown(channel)
        logs, _ = proc.communicate(timeout=60)
        assert proc.returncode == 0 and '"stopped": true' in logs, logs[-1000:]
        assert not client.ready(channel) and not list(work.iterdir())
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=40)
