"""Central hardware accelerator configuration for SoftWhere.

Flip ``ACCELERATOR_BACKEND`` between ``"tpu"`` and ``"cuda"`` to switch the
entire repository cleanly between Google Cloud TPUs (TorchTPU) and NVIDIA GPUs:

- ``uv`` environment setup (``experiment_env.sh`` / ``Makefile``) reads this
  constant to choose ``uv sync --extra <backend>``.
- ``lookwhere/device_utils.py`` and ``Open-TokenLearner/tokenlearner/device.py``
  read this constant to select device placement, AMP dtype, GradScaler, RNG
  seeding, DataLoader ``pin_memory``, and distributed backend (``tpu_dist`` vs
  ``nccl``).

For one-off runs without editing this file, override with environment variables:
  ``SOFTWHERE_BACKEND=cuda make exp1``
  ``BACKEND=cuda make prepare``
"""

from __future__ import annotations

import os
from typing import Final

VALID_BACKENDS: Final[tuple[str, ...]] = ("tpu", "cuda", "cpu", "auto")

# =============================================================================
# Single-constant hardware switch: "tpu" | "cuda" | "cpu" | "auto"
# =============================================================================
ACCELERATOR_BACKEND: str = "tpu"

# Default mixed-precision dtype per concrete accelerator backend.
# - "bfloat16" is native on TPU v6e (Trillium) and Ampere+ CUDA GPUs and does
#   not require GradScaler.
# - Change "cuda" to "float16" if running on older Turing/Volta GPUs (e.g.
#   RTX 2070) where fp16 + GradScaler is preferred over bf16.
AMP_DTYPE_BY_BACKEND: Final[dict[str, str]] = {
    "tpu": "bfloat16",
    "cuda": "bfloat16",
    "cpu": "float32",
}


def get_configured_backend(override: str | None = None) -> str:
    """Return the active backend name from override -> env -> config constant."""
    raw = (
        override
        or os.environ.get("SOFTWHERE_BACKEND")
        or os.environ.get("BACKEND")
        or ACCELERATOR_BACKEND
    )
    backend = raw.strip().lower()
    if backend not in VALID_BACKENDS:
        valid = ", ".join(VALID_BACKENDS)
        raise ValueError(
            f"Unsupported accelerator backend {raw!r}. Expected one of: {valid}. "
            "Update ACCELERATOR_BACKEND in softwhere_config.py or set SOFTWHERE_BACKEND."
        )
    return backend


def get_amp_dtype_name(backend: str) -> str:
    """Return the configured AMP dtype name for a concrete backend."""
    env_dtype = os.environ.get("SOFTWHERE_AMP_DTYPE")
    if env_dtype:
        return env_dtype.strip().lower()
    return AMP_DTYPE_BY_BACKEND.get(backend, "float32")
