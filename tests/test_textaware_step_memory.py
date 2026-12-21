"""No accelerators, model calls or real torch imports. All counters are synthetic."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from textaware import step_memory as mem


def _stats(current, peak):
    return {"allocated_bytes.all.current": current, "allocated_bytes.all.peak": peak,
            "reserved_bytes.all.peak": 900}


def _none(**kwargs):
    return dict(dict(available=False, scope="unavailable", capacity_bytes=None,
                     capacity_source=None, peak_bytes=None, end_bytes=None), **kwargs)


@pytest.fixture
def runtime(monkeypatch):
    def forbidden(*args):
        raise AssertionError("Must not change devices, clear caches or use default counters")

    memory = SimpleNamespace(
        memory_stats=Mock(side_effect=[_stats(50, 190), _stats(50, 50), _stats(70, 121)]),
        get_memory_info=Mock(return_value=(740, 1000)),
        reset_peak_memory_stats=Mock(return_value=None),
        empty_cache=forbidden, max_memory_allocated=forbidden, memory_allocated=forbidden,
    )
    acc = SimpleNamespace(memory=memory, current_accelerator=Mock(return_value=SimpleNamespace(type="tpu")),
                          current_device_index=Mock(return_value=2), set_device_index=forbidden,
                          synchronize=forbidden)
    tpu = SimpleNamespace(is_initialized=Mock(return_value=True), empty_cache=forbidden,
                          get_device_properties=Mock(return_value=SimpleNamespace(hbm_bytes_per_device=1100)))
    stub = SimpleNamespace(accelerator=acc, tpu=tpu)
    monkeypatch.setitem(sys.modules, "torch", stub)
    monkeypatch.setattr(mem, "_active", {})
    return stub


def _probe(device="tpu"):
    result = mem.end_memory(device, mem.begin_memory(device))
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    return result


@pytest.mark.parametrize("device", ["cpu", "cuda:2", 2, "", None, "tpu:-1", "tpu:", "tpu:2:0",
                                     SimpleNamespace(type="cpu", index=None)])
def test_no_accelerator_probe_for_other_devices(runtime, device):
    assert mem.begin_memory(device) is None
    assert mem.end_memory(device, None) == _none()
    runtime.accelerator.current_accelerator.assert_not_called()


def test_no_implicit_import(monkeypatch):
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.delitem(sys.modules, "torch_tpu", raising=False)
    assert _probe() == _none()
    assert "torch" not in sys.modules and "torch_tpu" not in sys.modules


@pytest.mark.parametrize("case", ["not_tpu", "uninitialized", "wrong_index", "missing_index", "bad_index"])
def test_target_guard(runtime, case):
    acc = runtime.accelerator
    if case == "not_tpu":
        acc.current_accelerator.return_value.type = "cuda"
    elif case == "uninitialized":
        runtime.tpu.is_initialized.return_value = False
    elif case == "wrong_index":
        acc.current_device_index.return_value = 1
    elif case == "missing_index":
        acc.current_device_index.side_effect = RuntimeError("unavailable")
    else:
        acc.current_device_index.return_value = False
    assert _probe("tpu:2") == _none()
    acc.memory.memory_stats.assert_not_called()
    acc.memory.reset_peak_memory_stats.assert_not_called()
    acc.memory.get_memory_info.assert_not_called()


@pytest.mark.parametrize("device", ["tpu", "tpu:2", SimpleNamespace(type="tpu", index=None),
                                     SimpleNamespace(type="tpu", index=2)])
def test_step_peak_is_indexed_and_rechecked(runtime, device):
    m = runtime.accelerator.memory
    result = _probe(device)
    assert result == dict(available=True, scope="allocator_since_reset", capacity_bytes=1000,
                          capacity_source="get_memory_info", peak_bytes=121, end_bytes=70)
    assert m.memory_stats.call_args_list == [call(2)]*3
    m.get_memory_info.assert_called_once_with(2)
    m.reset_peak_memory_stats.assert_called_once_with(2)
    runtime.tpu.get_device_properties.assert_not_called()


@pytest.mark.parametrize("kind", ["absent", "failed", "silent", "no_argument"])
def test_unverified_reset_reports_existing_peak_only(runtime, kind):
    m = runtime.accelerator.memory
    reads = [_stats(50, 190), _stats(50, 190), _stats(0, 205)]
    if kind == "absent":
        del m.reset_peak_memory_stats
        del reads[1]
    elif kind == "failed":
        m.reset_peak_memory_stats.side_effect = NotImplementedError("no peak reset")
    elif kind == "no_argument":
        def unsafe_reset():
            pytest.fail("No global reset fallback")
        m.reset_peak_memory_stats = unsafe_reset
    m.memory_stats.side_effect = reads
    assert _probe() == dict(available=True, scope="allocator_lifetime", capacity_bytes=1000,
                            capacity_source="get_memory_info", peak_bytes=205, end_bytes=0)


@pytest.mark.parametrize("bad", [
    {}, None, {"allocated_bytes.all.current": 9}, {"allocated_bytes.all.peak": 200},
    {"reserved_bytes.all.current": 100, "reserved_bytes.all.peak": 200},
    _stats(0, 0), _stats(10, 9), _stats(-1, 10), _stats(0, -1), _stats(1, 1001),
    _stats(False, 10), _stats(1, 2.0), _stats(1, float("nan")), _stats("1", 10),
    _stats(1, 2**64-1), RuntimeError("unsupported"), AttributeError(), OSError(),
])
def test_bad_readings_never_become_peaks(runtime, bad):
    m = runtime.accelerator.memory
    m.memory_stats.side_effect = [bad, bad]
    assert _probe() == _none(capacity_bytes=1000, capacity_source="get_memory_info")
    m.reset_peak_memory_stats.assert_not_called()


@pytest.mark.parametrize("reset_read", [_stats(50, 120), _stats(51, 51), {}, RuntimeError()])
def test_ambiguous_reset_with_live_end_counter(runtime, reset_read):
    runtime.accelerator.memory.memory_stats.side_effect = [_stats(50, 190), reset_read, _stats(72, 90)]
    assert _probe() == _none(capacity_bytes=1000, capacity_source="get_memory_info", end_bytes=72)


def test_peak_may_not_fall_below_verified_start_or_prior_high_water(runtime):
    m = runtime.accelerator.memory
    m.memory_stats.side_effect = [_stats(50, 190), _stats(50, 50), _stats(40, 45)]
    assert _probe() == _none(capacity_bytes=1000, capacity_source="get_memory_info", end_bytes=40)
    del m.reset_peak_memory_stats
    m.memory_stats.side_effect = [_stats(50, 190), _stats(50, 80)]
    assert _probe() == _none(capacity_bytes=1000, capacity_source="get_memory_info", end_bytes=50)


@pytest.mark.parametrize("last", [RuntimeError(), {}, _stats(100, 80), _stats(20, 1500)])
def test_lost_or_invalid_final_counters(runtime, last):
    runtime.accelerator.memory.memory_stats.side_effect = [_stats(50, 190), _stats(50, 50), last]
    assert _probe() == _none(capacity_bytes=1000, capacity_source="get_memory_info")


@pytest.mark.parametrize("info", [(5, 0), (True, 10), (-1, 20), (30, 20), (0, 2**64-1), NotImplementedError()])
def test_capacity_is_per_device_and_labeled(runtime, info):
    runtime.accelerator.memory.get_memory_info.side_effect = [info]
    result = _probe()
    assert result["capacity_bytes"] == 1100 and result["capacity_source"] == "hbm_bytes_per_device"
    runtime.tpu.get_device_properties.assert_called_once_with(2)


def test_unknown_capacity_never_inferred_from_usage(runtime):
    m = runtime.accelerator.memory
    m.get_memory_info.side_effect = RuntimeError("unsupported")
    runtime.tpu.get_device_properties.return_value = SimpleNamespace(hbm_bytes_per_chip=16000)
    assert _probe() == dict(available=True, scope="allocator_since_reset", capacity_bytes=None,
                            capacity_source=None, peak_bytes=121, end_bytes=70)


def test_no_memory_api_can_report_static_capacity_only(runtime):
    del runtime.accelerator.memory
    assert _probe() == _none(capacity_bytes=1100, capacity_source="hbm_bytes_per_device")


def test_no_counter_across_rebinding_or_reuse(runtime):
    acc = runtime.accelerator
    token = mem.begin_memory("tpu")
    acc.current_device_index.return_value = 3
    assert mem.end_memory("tpu", token) == _none()
    acc.current_device_index.return_value = 2
    assert mem.end_memory("tpu", token) == _none()
    assert acc.memory.memory_stats.call_count == 2


def test_superseded_window_cannot_claim_step_peak(runtime):
    m = runtime.accelerator.memory
    m.memory_stats.side_effect = [_stats(30, 80), _stats(30, 30), _stats(10, 60), _stats(10, 10), _stats(9, 11)]
    first, second = mem.begin_memory("tpu"), mem.begin_memory("tpu")
    assert mem.end_memory("tpu", first) == _none()
    assert mem.end_memory("tpu", second)["peak_bytes"] == 11
    assert mem.end_memory("tpu", second) == _none()
