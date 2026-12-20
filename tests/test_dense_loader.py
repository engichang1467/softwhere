"""Rank-side input selection. Mock only runtime discovery in unit tests."""
import os
import sys
from types import SimpleNamespace

import pytest

from lookwhere.dense_loader import MeasuredLoader, ray_client


def test_native_iterator_starts_without_device_autoload(monkeypatch):
    class Rows:
        def __len__(self):
            return 2

        def __iter__(self):
            assert os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] == "0"
            return iter([3, 4])

    monkeypatch.setenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "1")
    measured = MeasuredLoader(Rows())
    for _ in range(2):
        assert list(measured) == [3, 4]
        assert len(measured.wait) == 2 and min(measured.wait) >= 0
        assert os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] == "1"


@pytest.mark.parametrize("address", ["", "auto", "remote.invalid:12", "127.0.0.1:99999"])
def test_ray_cannot_discover_an_unrelated_cluster(monkeypatch, address):
    monkeypatch.setenv("DENSE_RAY_ADDRESS", address)
    with pytest.raises(RuntimeError, match="same-host"), ray_client("ray-core"):
        pytest.fail("connected")


def test_disconnect_when_runtime_has_accelerators(monkeypatch):
    closed = []
    ray = SimpleNamespace(init=lambda **kwargs: None, cluster_resources=lambda: {"CPU": 4, "TPU": 1},
                          shutdown=lambda: closed.append(True))
    monkeypatch.setitem(sys.modules, "ray", ray)
    monkeypatch.setenv("DENSE_RAY_ADDRESS", "127.0.0.1:7020")
    with pytest.raises(RuntimeError, match="CPU resources"), ray_client("ray-data"):
        pytest.fail("connected")
    assert closed == [True]


def test_measured_loader_closes_retained_prefetch():
    from lookwhere.dense_loader import MeasuredLoader

    class Source:
        closed = False

        def __len__(self):
            return 3

        def __iter__(self):
            def pending():
                try:
                    yield from range(3)
                finally:
                    self.closed = True

            self.reader = pending()  # Simulate the profiler retaining a reference.
            return self.reader

    source = Source()
    reader = iter(MeasuredLoader(source))
    assert next(reader) == 0
    reader.close()
    assert source.closed
