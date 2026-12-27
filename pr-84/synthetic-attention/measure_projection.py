"""Isolated one-layer workload. No data, checkpoint, TPU, training or model scores."""

import hashlib
import itertools
import json
import statistics as stats
import sys
from pathlib import Path
from time import perf_counter_ns

import torch
from textaware.flamingo import MaskedCrossAttention

from projections import projected_media

ORDERS = tuple(itertools.permutations("ABC"))
REPEATS = 30
WARMUP = 5


def guard(v):
    if not v:
        raise ValueError("Shadow control failure")


def trials(layer, media, inputs, valid):
    def native():
        return [layer(x, media, t, valid) for x, t in inputs]

    def reuse():
        with projected_media(layer, media) as project:
            return [project(x, t, valid) for x, t in inputs]

    def fresh():
        result = []
        for x, t in inputs:
            with projected_media(layer, media) as project:
                result.append(project(x, t, valid))
        return result

    return {"A": native, "B": reuse, "C": fresh}


def exact(reference, other):
    for x, y in zip(reference, other, strict=True):
        guard(
            x.dtype == y.dtype
            and x.shape == y.shape
            and torch.isfinite(x).all().item()
            and torch.equal(
                x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8)
            )
        )


def one(seed, prompt, length):
    torch.manual_seed(seed * 100000 + prompt * 100 + length)
    layer = (
        MaskedCrossAttention(2048, 2048, heads=8, dim_head=64)
        .eval()
        .requires_grad_(False)
    )
    with torch.inference_mode():
        media = torch.randn(1, 1, 72, 2048)
        valid = torch.ones(1, 1, dtype=torch.bool)
        # Distinct synthetic text states. Each forward covers the full prefix.
        inputs = [
            (
                torch.randn(1, prompt + i, 2048),
                (torch.arange(prompt + i)[None, :] >= 3).long(),
            )
            for i in range(length)
        ]
        work = trials(layer, media, inputs, valid)
        calls = []
        handle = layer.to_kv.register_forward_hook(lambda *args: calls.append(1))
        try:
            ref = work["A"]()
            guard(len(calls) == length)
            calls.clear()
            exact(ref, work["B"]())
            guard(len(calls) == 1)
            calls.clear()
            exact(ref, work["C"]())
            guard(len(calls) == length)
        finally:
            handle.remove()
        windows = []
        for i in range(-WARMUP, REPEATS):
            order = ORDERS[i % len(ORDERS)]
            times = {}
            output = {}
            for code in order:
                start = perf_counter_ns()
                value = work[code]()
                times[code] = perf_counter_ns() - start
                output[code] = value
                del value
            for value in output.values():
                exact(ref, value)
            del value, output
            if i >= 0:
                windows.append(dict(order="".join(order), ns=times))
        guard(len(windows) == REPEATS)

        def sample(k):
            return [r["ns"][k] for r in windows]

        def relative(a, b):
            return [r["ns"][a] / r["ns"][b] for r in windows]

        ratio = relative("A", "B")
        return dict(
            seed=seed,
            prompt=prompt,
            steps=length,
            baseline_projections=length,
            scoped_projections=1,
            all_steps_bitwise_equal=True,
            median_ms={k: stats.median(sample(k)) / 1e6 for k in "ABC"},
            median_paired_a_over_b=stats.median(ratio),
            wins=sum(v > 1 for v in ratio),
            median_paired_c_over_b=stats.median(relative("C", "B")),
            measured=windows,
        )


def main():
    guard(len(sys.argv) == 2 and torch.__version__.endswith("+cpu"))
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    guard(torch.get_num_threads() == torch.get_num_interop_threads() == 1)
    groups = []
    for seed in (42, 43):
        for length in (1, 8, 16, 24):
            for p in (32, 64, 128):
                groups.append(one(seed, p, length))
    result = dict(
        schema="frozen-visual-projection-isolated-v1",
        backend="cpu",
        torch=torch.__version__,
        hidden=2048,
        heads=8,
        dim_head=64,
        patches=72,
        precision="FP32",
        layers=1,
        warmup=WARMUP,
        repeated=REPEATS,
        training=False,
        model_predictions=False,
        tpu_measurement=False,
        timings=groups,
    )
    data = (json.dumps(result, allow_nan=False, sort_keys=True) + "\n").encode()
    with Path(sys.argv[1]).open("xb") as f:
        f.write(data)
    print(
        json.dumps(
            dict(
                sha256=hashlib.sha256(data).hexdigest(),
                groups=len(groups),
                order_balanced_windows=len(groups) * REPEATS,
                summary=[
                    dict(
                        forwards=l,
                        ratio_by_shape=[
                            round(g["median_paired_a_over_b"], 3)
                            for g in groups
                            if g["steps"] == l
                        ],
                        wins=sum(g["wins"] for g in groups if g["steps"] == l),
                    )
                    for l in (1, 8, 16, 24)
                ],
            )
        )
    )


if __name__ == "__main__":
    main()
