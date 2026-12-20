"""Keep Ray on ingestion CPUs. TorchTPU processes are the only accelerator clients."""
from contextlib import contextmanager
import os
import socket
import time

from .dense_batches import replay_loader


@contextmanager
def ray_client(backend):
    if backend == "native":
        yield
        return
    address = os.environ.get("DENSE_RAY_ADDRESS")
    # Ray may resolve a loopback bind to the host's primary address.
    local = {"127.0.0.1", *socket.gethostbyname_ex(socket.gethostname())[2]}
    host, _, port = (address or "").partition(":")
    if host not in local or not port.isdecimal() or not 1 <= int(port) <= 65535:
        raise RuntimeError("Use the study's same-host CPU Ray runtime")
    import ray

    ray.init(address=address, log_to_driver=False)
    try:
        if any(ray.cluster_resources().get(k, 0) for k in ("GPU", "TPU")):
            raise RuntimeError("Ingestion must have CPU resources only")
        yield
    finally:
        ray.shutdown()


@contextmanager
def _cpu_spawn():
    # DataLoader workers inherit the trainer environment on spawn. Never
    # initialize another PJRT client in an image decoder.
    old = os.environ.get("TORCH_DEVICE_BACKEND_AUTOLOAD")
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("TORCH_DEVICE_BACKEND_AUTOLOAD", None)
        else:
            os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = old


class MeasuredLoader:
    """Measure wait at the iterator boundary, including initialization and the first batch."""

    def __init__(self, loader):
        self.loader = loader
        self.wait = []

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        self.wait = []
        start = time.perf_counter()
        with _cpu_spawn():
            iterator = iter(self.loader)
        try:
            for _ in range(len(self)):
                rows = next(iterator)
                self.wait.append(time.perf_counter() - start)
                yield rows
                start = time.perf_counter()
        finally:
            # A short XProf window leaves Ray prefetch tasks outstanding.
            # Cancel while the runtime is still alive, even if a traceback
            # or a profiler retains a reference to the iterator.
            close = getattr(iterator, "close", None)
            if close is not None:
                close()


def loader_for(backend, *args, **kwargs):
    if backend == "native":
        return MeasuredLoader(replay_loader(*args, **kwargs))
    from .dense_ray import ray_array_loader, ray_cached_loader, ray_core_loader, ray_data_loader

    fn = {"ray-core": ray_core_loader, "ray-array": ray_array_loader,
          "ray-cached": ray_cached_loader, "ray-data": ray_data_loader}[backend]
    return MeasuredLoader(fn(*args, **kwargs))
