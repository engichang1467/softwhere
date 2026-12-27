"""CPU-only differential check. Toy language model outcomes have no scientific value."""

import json
from collections import Counter
from pathlib import Path

import torch
from test_ablation_features import weights  # noqa: F401
from textaware import refcoco_donor_sites as ds

from test_deferred import EXTRA, _make
from unpadded_batch import candidate, make_groups, through_stop, wire


def test_first_stop_trimming():
    assert through_stop([9, 4, 0, 0], {4, 8}, 0) == [9, 4]
    assert through_stop([4, 4, 4], {4}, 4) == [4]
    assert through_stop([8], {4, 8}, 0) == [8]
    assert through_stop([9] * 23 + [4], {4, 8}, 0) == [9] * 23 + [4]
    assert through_stop([9] * 24, {4, 8}, 0) == [9] * 24
    for invalid in ([9, 4, 3], [9], [9] * 25, []):
        try:
            through_stop(invalid, {4, 8}, 0)
        except ValueError:
            continue
        raise AssertionError("Expected a stop or protocol rejection")


def test_same_prompt_counterfactuals(weights):  # noqa: F811
    torch.set_num_threads(1)
    evidence = []
    for mode in ("image_only", "question_aware"):
        for seed in (42, 43):
            for bf16 in (False, True):
                torch.manual_seed(seed)
                with (
                    torch.inference_mode(),
                    torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16),
                ):
                    model, proc, entries = _make(weights, mode)
                    model.eval().requires_grad_(False)
                    assert model.get_input_embeddings().weight.device.type == "cpu"
                    for side, e in enumerate(entries):
                        extra = EXTRA if side else None
                        control = ds.measure(model, proc, e, category_box=extra)
                        assert (
                            len(control) == 13 and control["matched"] == control["sham"]
                        )
                        assert model._media_state is None
                        for width in (1, 2, 4, 8):
                            query = []

                            def observe(_, args, kwargs):
                                x = kwargs.get("input_ids")
                                if x is not None:
                                    query.append(tuple(x.shape))

                            with model.register_forward_pre_hook(
                                observe, with_kwargs=True
                            ):
                                trial = candidate(
                                    model, proc, e, width, category_box=extra
                                )
                            assert model._media_state is None and tuple(trial) == tuple(
                                ds.CELLS
                            )
                            assert query and max(n for n, _ in query) == width
                            checks = Counter()
                            for k in ds.CELLS:
                                a, b = control[k], trial[k]
                                p, q = a["prediction"], b["prediction"]
                                checks["cells"] += 1
                                checks["through_stop_differences"] += int(
                                    p["tokens"] != q["tokens"]
                                )
                                checks["stop_differences"] += int(
                                    (p["eos"], p["at_limit"])
                                    != (q["eos"], q["at_limit"])
                                )
                                checks["box_differences"] += int(p["box"] != q["box"])
                                checks["decision_differences"] += int(
                                    p["correct"] != q["correct"]
                                )
                                checks["scalar_valid"] += int(not p["invalid"])
                                checks["batch_valid"] += int(not q["invalid"])
                                checks["likelihood_differences"] += int(
                                    any(
                                        wire(a[v]) != wire(b[v])
                                        for v in ("true", "foil", "same_foil")
                                    )
                                )
                                checks["record_differences"] += int(wire(a) != wire(b))
                            controls = [("matched", "sham")]
                            if e["same"]:
                                for s in ("", "_raster"):
                                    controls.extend(
                                        (a + s, b + s)
                                        for a, b in (
                                            ("matched", "swapped"),
                                            ("wrong_image", "wrong_swapped"),
                                            ("blank", "blank_swapped"),
                                        )
                                    )
                            checks["control_failures"] = sum(
                                wire(trial[k]) != wire(trial[t]) for k, t in controls
                            )
                            checks["calls"] = len(make_groups(width))
                            checks["rows_forwarded"] = sum(n for n, _ in query)
                            if width == 1:
                                assert (
                                    checks["record_differences"] == 0
                                    and checks["control_failures"] == 0
                                )
                            evidence.append(
                                dict(
                                    width=width,
                                    mode=mode,
                                    seed=seed,
                                    side=side,
                                    bf16=bf16,
                                    **dict(checks),
                                )
                            )
    assert len(evidence) == 64
    assert sum(r["cells"] for r in evidence) == 832
    report = dict(
        kind="tiny-cpu-generation-diagnostic",
        real_images=False,
        pretrained=False,
        accelerator=False,
        training=False,
        weights="random",
        budget=72,
        input_padding=False,
        language_cache=False,
        sequences=evidence,
    )
    with Path("toy-batch-results.json").open("x") as f:
        json.dump(report, f, allow_nan=False, sort_keys=True)
        f.write("\n")
