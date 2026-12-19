"""Private CPU-only Ray session, tied to the lifetime of a single study."""
import argparse
import os
from pathlib import Path
import signal
import threading


def _worker_check():
    # Run inside a real worker. Resource labels alone cannot attest to the
    # interpreter or whether PyTorch will autoload a TPU backend.
    import importlib.util
    import sys
    import ray

    return (str(Path(sys.prefix).resolve()), ray.__version__,
            importlib.util.find_spec("torch_tpu") is None,
            os.getenv("TPU_VISIBLE_CHIPS") == "",
            os.getenv("TORCH_DEVICE_BACKEND_AUTOLOAD") == "0")


def serve(address_file: Path, workers: int) -> None:
    if workers < 1 or address_file.exists():
        raise ValueError("Use a positive CPU count and a fresh address file")
    if "TPU_VISIBLE_CHIPS" not in os.environ or os.environ["TPU_VISIBLE_CHIPS"]:
        raise RuntimeError("The Ray supervisor must not own accelerators")
    import ray

    done = threading.Event()
    owner = os.getppid()

    def stop(*_):
        done.set()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    with ray.init(address="local", num_cpus=workers, num_gpus=0, resources={"TPU": 0},
                  object_store_memory=4 * 1024**3, include_dashboard=False, log_to_driver=False,
                  _node_ip_address="127.0.0.1") as context:
        # ray.init replaces the driver's SIGTERM handler with sys.exit(15).
        # Re-arm it so normal shutdown closes Ray and removes the address.
        signal.signal(signal.SIGTERM, stop)
        if any(ray.cluster_resources().get(device, 0) for device in ("GPU", "TPU")):
            raise RuntimeError("Unexpected accelerator resources in the CPU-only Ray session")
        import sys

        check = ray.remote(num_cpus=1, num_gpus=0, max_retries=0)(_worker_check)
        if ray.get(check.remote(), timeout=45) != (str(Path(sys.prefix).resolve()), ray.__version__, True, True, True):
            raise RuntimeError("Ray decoder isolation check failed")
        print(f"Verified CPU-only Ray {ray.__version__} decoder before granting access", flush=True)
        partial = address_file.with_suffix(".tmp")
        partial.write_text(context.address_info["address"] + "\n")
        partial.replace(address_file)
        try:
            while not done.wait(1):
                if os.getppid() != owner:
                    break
        finally:
            address_file.unlink(missing_ok=True)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("workers", type=int)
    args = parser.parse_args()
    serve(args.path, args.workers)
