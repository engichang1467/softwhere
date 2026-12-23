"""Exercise exact Ray dispatch without starting a runtime or reading images."""

from contextlib import closing
from types import SimpleNamespace

import pytest

from lookwhere import dense_ray
from lookwhere.dense_loader import MeasuredLoader, loader_for


class _Ray:
    def __init__(self):
        self.puts = []
        self.sent = []
        self.pending = set()
        self.cancelled = []
        self.timeout_at = None

    def put(self, rows):
        self.puts.append(rows)
        return "rows"

    def remote(self, **resources):
        def wrap(decode):
            assert decode is dense_ray._cached_arrays
            return SimpleNamespace(remote=self.submit)
        return wrap

    def submit(self, token, indices):
        assert token == ("rows",)
        ref = len(self.sent)
        self.sent.append(tuple(indices))
        self.pending.add(ref)
        return ref

    def get(self, ref, *, timeout):
        if ref == self.timeout_at:
            raise TimeoutError("decoder timed out")
        self.pending.remove(ref)
        return self.sent[ref]

    def cancel(self, ref):
        self.pending.remove(ref)
        self.cancelled.append(ref)


@pytest.fixture
def ray(monkeypatch):
    fake = _Ray()
    monkeypatch.setattr(dense_ray, "_runtime", lambda *, data: fake)
    monkeypatch.setattr(dense_ray, "ReplayRows", lambda rows, *_: rows)
    return fake


def _loader(rank=0, count=18176, start=0, workers=2):
    ctx = SimpleNamespace(rank=rank, world_size=4)
    return loader_for("ray-cached", range(count), {}, 42, ctx, 32, workers, start=start)


@pytest.mark.parametrize("rank", range(4))
@pytest.mark.parametrize("steps", [9, 10, 568])
def test_profile_smoke_and_fit_dispatch_exactly(ray, rank, steps):
    source = _loader(rank)
    loader = dense_ray.bounded(source, steps)
    assert len(loader) == steps and len(source) == 568
    assert loader.loader.rows is source.loader.rows
    assert not ray.sent and not ray.puts
    expected = [tuple(range(i, i + 8)) for i in range(rank * 8, steps * 32, 32)]
    # The trainer closes immediately after its last next(), without probing EOF.
    with closing(iter(loader)) as reader:
        assert [next(reader) for _ in range(steps)] == expected
        assert not ray.pending
    assert ray.sent == expected and not ray.cancelled
    assert len(loader.wait) == steps and source.wait == []


@pytest.mark.parametrize("rank", [0, 3])
def test_preserves_cursor_padding_and_reiteration(ray, rank):
    source = _loader(rank, count=65, start=1)
    loader = dense_ray.bounded(source, 2)
    first = 32 + rank * 8
    expected = [tuple(range(first, first + 8)), (64 if rank == 0 else -1,) + (-1,) * 7]
    for _ in range(2):
        assert list(loader) == expected
        assert len(loader.wait) == 2
    assert ray.sent == expected * 2 and not ray.cancelled


def test_original_loader_still_prefetches_and_cancels_on_short_read(ray):
    source = _loader()
    limited = dense_ray.bounded(source, 1)
    assert len(list(limited)) == 1 and not ray.cancelled
    with closing(iter(source)) as reader:
        next(reader)
    assert ray.sent[0] == ray.sent[1] and ray.sent[2] == tuple(range(32, 40))
    assert ray.cancelled == [2] and not ray.pending


def test_timeout_cancels_failed_and_pending_tasks(ray):
    ray.timeout_at = 1
    loader = dense_ray.bounded(_loader(workers=3), 9)
    with pytest.raises(TimeoutError, match="decoder"), closing(iter(loader)) as reader:
        next(reader)
        next(reader)
    assert len(ray.sent) == 4 and ray.cancelled == [1, 2, 3] and not ray.pending


def test_consumer_error_releases_prefetch(ray):
    loader = dense_ray.bounded(_loader(workers=3), 9)
    with pytest.raises(RuntimeError, match="consumer"), closing(iter(loader)) as reader:
        next(reader)
        raise RuntimeError("consumer failed")
    assert len(ray.sent) == 3 and ray.cancelled == [1, 2] and not ray.pending


def test_bounds_checked_before_dispatch(ray):
    source = _loader(start=567)
    assert list(dense_ray.bounded(source, 0)) == []
    for steps in (-1, 2, True, 1.0):
        with pytest.raises(ValueError, match="step count"):
            dense_ray.bounded(source, steps)
    with pytest.raises(TypeError, match="Ray replay"):
        dense_ray.bounded(MeasuredLoader([1]), 1)
    assert not ray.sent and not ray.puts
