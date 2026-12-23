"""Optional rank-local PyTorch allocator diagnostics for a serialized TPU step.

Call begin_memory after synchronizing prior work, before starting the timer.
Call end_memory after synchronizing the step and stopping the timer. No device
initialization, synchronization, cache clearing or across-rank aggregation here.
Only this probe should reset the rank's peak counters during the measurement.
"""

from dataclasses import dataclass
import sys


_UNSUPPORTED = (AttributeError, NotImplementedError, RuntimeError, TypeError,
                ValueError, OverflowError, OSError)


@dataclass(frozen=True)
class _Window:
    index: int
    capacity: int | None
    source: str | None
    baseline: int | None
    scope: str


# One outstanding window per process-local device. A second begin invalidates
# the previous token, since it may have reset the same allocator.
_active: dict[int, _Window] = {}


def _target(device):
    """Resolve the already initialized rank's TPU without importing torch_tpu."""
    if isinstance(device, str):
        kind, sep, suffix = device.partition(":")
        if sep and (not suffix.isascii() or not suffix.isdecimal() or len(suffix) > 3):
            return None
        requested = int(suffix) if sep else None
    else:
        kind, requested = getattr(device, "type", None), getattr(device, "index", None)
    if kind != "tpu":
        return None
    torch = sys.modules.get("torch")
    try:
        if torch is None or torch.accelerator.current_accelerator().type != "tpu":
            return None
        tpu = vars(torch).get("tpu")
        if tpu is None or tpu.is_initialized() is not True:
            return None
        index = torch.accelerator.current_device_index()
        if type(index) is not int or index < 0:
            return None
        if requested is not None and (type(requested) is not int or requested != index):
            return None
        return index, getattr(torch.accelerator, "memory", None), tpu
    except _UNSUPPORTED:
        return None


def _bytes(value):
    return type(value) is int and 0 <= value < 2**63


def _capacity(index, memory, tpu):
    try:
        free, total = memory.get_memory_info(index)
        if _bytes(free) and _bytes(total) and 0 <= free <= total and total > 0:
            return total, "get_memory_info"
    except _UNSUPPORTED:
        pass
    try:
        # TorchTPU 0.3 exposes physical bytes per device. This can exceed the
        # allocator budget and must not be used to infer allocatable headroom.
        total = tpu.get_device_properties(index).hbm_bytes_per_device
        if _bytes(total) and total > 0:
            return total, "hbm_bytes_per_device"
    except _UNSUPPORTED:
        pass
    return None, None


def _read(index, memory, capacity):
    # The scalar helpers return zero when a key is missing. Require actual
    # allocated-byte fields from the same read, never reserved or free bytes.
    try:
        stats = memory.memory_stats(index)
        current = stats.get("allocated_bytes.all.current")
        peak = stats.get("allocated_bytes.all.peak")
    except _UNSUPPORTED:
        return None
    if not (_bytes(current) and _bytes(peak) and peak > 0 and current <= peak):
        return None
    if capacity is not None and peak > capacity:
        return None
    return current, peak


def begin_memory(device):
    """Open an optional probe on the current TPU only. Return an opaque token."""
    target = _target(device)
    if target is None:
        return None
    index, memory, tpu = target
    _active.pop(index, None)
    capacity, source = _capacity(index, memory, tpu)
    before = _read(index, memory, capacity)
    baseline, scope = None, "unavailable"
    if before is not None:
        current, baseline = before
        scope = "allocator_lifetime"
        if current > 0 and callable(getattr(memory, "reset_peak_memory_stats", None)):
            # Only the indexed public API. A missing or failing implementation
            # must never trigger a global/no-argument retry.
            try:
                reset = memory.reset_peak_memory_stats(index) is None
            except _UNSUPPORTED:
                reset = False
            after = _read(index, memory, capacity)
            if reset and after == (current, current):
                baseline, scope = current, "allocator_since_reset"
            elif after != before:
                # A partial reset or concurrent allocation leaves an ambiguous origin.
                baseline, scope = None, "unavailable"
    token = _Window(index, capacity, source, baseline, scope)
    _active[index] = token
    return token


def end_memory(device, token):
    """Return a public, JSON-safe rank-local receipt. Tokens are single use.

    available means a coherent process allocator high-water mark is present.
    allocator_since_reset includes live tensors at entry and the measured step.
    allocator_lifetime is the allocator's existing peak since initialization
    or its last reset, without a verified step boundary. Only the former can
    describe one step. Neither scope measures total physical device HBM use.
    """
    result = dict(available=False, scope="unavailable", capacity_bytes=None,
                  capacity_source=None, peak_bytes=None, end_bytes=None)
    if not isinstance(token, _Window) or _active.get(token.index) is not token:
        return result
    del _active[token.index]
    target = _target(device)
    if target is None or target[0] != token.index:
        return result
    result.update(capacity_bytes=token.capacity, capacity_source=token.source)
    final = _read(token.index, target[1], token.capacity)
    if final is None:
        return result
    current, peak = final
    result["end_bytes"] = current
    if token.baseline is not None and peak >= token.baseline:
        result.update(available=True, scope=token.scope, peak_bytes=peak)
    return result
