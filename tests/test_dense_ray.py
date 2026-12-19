"""Exercise replay with in-memory PNGs. Ray itself requires explicit opt-in."""

from functools import partial
from io import BytesIO
import os
import sys
from types import SimpleNamespace

from PIL import Image
import pytest
import torch

from lookwhere import dense_ray
from lookwhere.dense_batches import replay_loader
from lookwhere.dense_data import DensePair, IGNORE_INDEX


LOADERS = (dense_ray.ray_core_loader, dense_ray.ray_array_loader, dense_ray.ray_data_loader)


def _png(mode, value):
    stream = BytesIO()
    Image.new(mode, (9, 7), value).save(stream, format="PNG")
    return SimpleNamespace(read_bytes=partial(bytes, stream.getvalue()))


def _inputs(rank):
    rows = [DensePair(f"train/{i}", _png("RGB", (i, 64, 32)), _png("L", i + 1)) for i in range(13)]
    ctx = SimpleNamespace(rank=rank, world_size=2, device=torch.device("cpu"))
    return rows, {record.id: f"hash{i}" for i, record in enumerate(rows)}, 42, ctx, 4


class _FakeRay:
    def __init__(self):
        self.data = self
        self.pending = {}
        self.cancelled = []
        self.submitted = self.peak = 0
        self.corrupt = None

    def put(self, rows):
        self.rows = rows
        return "dataset"

    def remote(self, **resources):
        assert resources == dict(num_cpus=1, num_gpus=0, max_retries=0)

        def wrap(decode):
            def submit(ref, indices):
                assert ref == "dataset"
                self.submitted += 1
                self.pending[self.submitted] = (decode, indices)
                self.peak = max(self.peak, len(self.pending))
                return self.submitted
            return SimpleNamespace(remote=submit)
        return wrap

    def get(self, ref, *, timeout=None):
        if ref == "dataset":
            return self.rows
        decode, indices = self.pending.pop(ref)
        return decode(self.rows, indices)

    def cancel(self, ref):
        self.cancelled.append(ref)
        self.pending.pop(ref, None)  # Ray cancellation is idempotent after failure.

    def from_items(self, jobs, *, override_num_blocks):
        assert override_num_blocks == len(jobs)
        self.submitted += len(jobs)
        self.peak = max(self.peak, len(jobs))

        def map_rows(decode, **resources):
            assert resources.pop("ray_remote_args_fn")() == {"max_retries": 0}
            assert resources == dict(num_cpus=1, num_gpus=0)
            output = [decode(job) for job in reversed(jobs)]
            if self.corrupt == "drop":
                output.pop()
            elif self.corrupt == "duplicate":
                output[0] = output[1]
            return SimpleNamespace(take_all=lambda: output)
        return SimpleNamespace(map=map_rows)


@pytest.fixture
def fake(monkeypatch):
    ray = _FakeRay()
    monkeypatch.setattr(dense_ray, "_runtime", lambda *, data: ray)
    return ray


def _parity(loader, rank):
    args = _inputs(rank)
    expected = replay_loader(*args, workers=0, start=1, size=5)
    actual = loader(*args, workers=3, start=1, size=5, prefetch=2)
    assert len(actual) == len(expected) == 3
    for batch, reference in zip(actual, expected, strict=True):
        assert batch[2] == reference[2]
        for i in (0, 1, 3, 4):
            assert batch[i].device.type == "cpu" and batch[i].dtype == reference[i].dtype
            assert torch.equal(batch[i], reference[i])
    assert batch[4].tolist() == [rank == 0, False]
    assert (batch[1][~batch[4]] == IGNORE_INDEX).all()


@pytest.mark.parametrize("loader", LOADERS)
@pytest.mark.parametrize("rank", [0, 1])
def test_matches_native_after_restart_including_empty_tail(loader, rank, fake):
    _parity(loader, rank)
    assert (fake.peak, fake.submitted) == (2, 3)
    assert not fake.pending


@pytest.mark.parametrize("loader", LOADERS)
def test_reiteration_for_multiple_budgets(loader, fake):
    batches = loader(*_inputs(0), 2, size=5)
    for _ in range(2):
        ids = [key for _, _, keys, _, real in batches for key, valid in zip(keys, real) if valid]
        assert ids == [f"train/{i}" for i in (0, 1, 4, 5, 8, 9, 12)]
    assert fake.submitted == 2 * len(batches)


@pytest.mark.parametrize("loader", LOADERS)
def test_never_starts_a_runtime(loader, monkeypatch):
    monkeypatch.setitem(sys.modules, "ray", SimpleNamespace(is_initialized=lambda: False))
    with pytest.raises(RuntimeError, match="Initialize or connect"):
        next(iter(loader(*_inputs(0), 1, size=5)))


@pytest.mark.parametrize("loader", LOADERS)
@pytest.mark.parametrize("workers,prefetch,limit", [(0, 2, 1), (2, 4, 2), (4, 3, 3)])
def test_bounded_on_early_close(loader, workers, prefetch, limit, fake):
    stream = iter(loader(*_inputs(0), workers, size=5, prefetch=prefetch))
    assert fake.submitted == 0
    next(stream)
    assert fake.peak == fake.submitted == limit
    stream.close()
    assert not fake.pending
    if loader is not dense_ray.ray_data_loader:
        assert len(fake.cancelled) == limit - 1


@pytest.mark.parametrize("loader", LOADERS)
def test_decode_failure_stops_submission_and_releases_pending(loader, fake, monkeypatch):
    def broken(rows, indices):
        raise OSError("worker failed")

    monkeypatch.setattr(dense_ray, "_decode", broken)
    with pytest.raises(OSError, match="worker failed"):
        list(loader(*_inputs(0), 2, size=5))
    assert fake.submitted == 2 and not fake.pending


@pytest.mark.parametrize("fault", ["drop", "duplicate"])
def test_data_checks_entire_window_before_delivery(fake, fault):
    fake.corrupt = fault
    with pytest.raises(RuntimeError, match="Ray Data batch"):
        next(iter(dense_ray.ray_data_loader(*_inputs(0), 2, size=5)))


@pytest.mark.parametrize("loader", LOADERS)
def test_complete_cursor_and_invalid_limits_need_no_ray(loader):
    args = _inputs(0)
    assert list(loader(*args, 0, start=4)) == []
    for kwargs in (dict(workers=-1), dict(workers=1, prefetch=0), dict(workers=1, start=5)):
        with pytest.raises(ValueError):
            loader(*args, **kwargs)


@pytest.mark.skipif(os.environ.get("SOFTWHERE_TEST_DENSE_RAY") != "1",
                    reason="Opt in explicitly in an isolated CPU environment with ray[data]")
def test_local_ray_parity(tmp_path):
    ray = pytest.importorskip("ray")
    pytest.importorskip("ray.data")
    if ray.is_initialized():
        pytest.skip("This smoke test needs an isolated local runtime")
    with ray.init(address="local", num_cpus=2, num_gpus=0, include_dashboard=False):
        # A failed CPU decode must abort the iterator without silently
        # skipping the sample. A fresh index must then be usable.
        records, hashes, seed, ctx, batch = _inputs(0)
        records[0] = DensePair(records[0].id, tmp_path / "missing.jpg", records[0].mask)
        failed = dense_ray.ray_cached_loader(records, hashes, seed, ctx, batch, workers=2, size=5)
        with pytest.raises(ray.exceptions.RayTaskError, match="missing.jpg"):
            next(iter(failed))

        for loader in (*LOADERS, dense_ray.ray_cached_loader):
            for rank in (0, 1):
                _parity(loader, rank)


def test_decode_timeout_cancels_entire_pending_window(fake, monkeypatch):
    def timeout(ref, *, timeout):
        assert timeout == 120
        raise TimeoutError("slow decode")

    monkeypatch.setattr(fake, "get", timeout)
    with pytest.raises(TimeoutError, match="slow decode"):
        next(iter(dense_ray.ray_core_loader(*_inputs(0), 2, size=5)))
    assert fake.cancelled == [1, 2] and not fake.pending


def test_array_transport_owns_mutable_memory():
    import numpy as np

    values = np.arange(4, dtype=np.float32)
    values.flags.writeable = False
    x, name = dense_ray._owned_batch((values, "input"))
    x.add_(10)
    assert name == "input"
    np.testing.assert_array_equal(values, np.arange(4))
    assert x.is_contiguous() and x.dtype == torch.float32

@pytest.mark.parametrize("failing", [False, True])
def test_xprof_releases_pending_ray_work_before_shutdown(tmp_path, monkeypatch, fake, failing):
    from contextlib import nullcontext

    from lookwhere import dense_engine, dense_loader, dense_readout, dense_replay, wandb_xprof

    rows, hashes, seed, ctx, _ = _inputs(0)
    ctx.world_size, ctx.is_main = 1, False
    source = dense_ray.ray_core_loader(rows, hashes, seed, ctx, 1, 2, size=14)
    retained = []

    def hold(cls):
        original = cls.__iter__

        def captured(self):
            iterator = original(self)
            retained.append(iterator)
            return iterator

        monkeypatch.setattr(cls, "__iter__", captured)

    hold(type(source))
    hold(dense_loader.MeasuredLoader)
    args = SimpleNamespace(output=tmp_path, seed=42, policy_batch=1, score_chunk=1)
    folder = tmp_path / "xprof/rank-0"
    folder.mkdir(parents=True)
    (folder / "profile.xplane.pb").touch()
    trace = SimpleNamespace(step_context=lambda *a, **kw: nullcontext())
    monkeypatch.setattr(wandb_xprof, "XProfCapture", lambda *a, **kw: nullcontext(trace))
    monkeypatch.setattr(dense_replay, "_barrier", lambda ctx: None)
    monkeypatch.setattr(dense_replay, "synchronize", lambda device: None)
    monkeypatch.setattr(dense_engine, "_features", lambda *a: None)
    monkeypatch.setattr(dense_readout, "dense_argmax", lambda *a, **kw: torch.zeros(1))

    def select(*args):
        if failing:
            raise ValueError("injected failure")
        return None, None

    expectation = pytest.raises(ValueError, match="injected failure") if failing else nullcontext()
    with expectation:
        dense_replay._profile(args, ctx, SimpleNamespace(select_one=select), None,
                              dense_loader.MeasuredLoader(source), None)
    assert len(retained) == 2
    assert fake.submitted == (2 if failing else 9)
    assert fake.cancelled == [fake.submitted]
    assert not fake.pending
