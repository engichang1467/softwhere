"""Public fields for the K72 placement study. No training or alternate data sources."""
from math import isclose, isfinite
import re

from .dense_credit_protocol import Protocol


class _Inference(Protocol):
    @property
    def cells(self):
        return ("smoke", *self.arms)


TILE = _Inference("pr58", "tile-placement", "",
                  ("grid", "native", "matched", "soft", "soft_shift", "teacher", "teacher_shift"))
FIXED = dict(study=TILE.series, world_size=4, backend="tpu", grid=37, patch_budget=72,
             distance=2, inference_batch=1, updates=0, resolution=518, selector_resolution=154,
             input_dtype="float32", extractor_amp="bfloat16", projection="dense", mask="eager_bounded",
             offset_radius=1, rotation_cells=36)
PINS = {"initial_sha256", "inputs_sha256", "readout_sha256", "probe_sha256", "calibration_order",
        "registration_sha256", "commit", "lock_sha256", "capacity_sha256", "reference_sha256"}
REPORT = ("miou_pct", "pixel_accuracy_pct", "small_recall_pct", "crowded_recall_pct")
FIELDS = {"index", "policy", "images", "seconds", "miou_pct", "pixel_accuracy_pct"}


def order(seed, arm):
    if type(seed) is not int or seed not in (42, 43) or arm not in TILE.cells:
        raise ValueError("Unregistered tile job")
    return (TILE.arms if seed == 42 else TILE.arms[::-1]) if arm == "smoke" else (arm,)


def config(seed, arm, pins):
    methods = order(seed, arm)
    if set(pins) != PINS or any(not isinstance(v, str) or not re.fullmatch(
            r"[0-9a-f]{40}" if k == "commit" else r"[0-9a-f]{64}", v) for k, v in pins.items()):
        raise ValueError("Invalid input hashes")
    return dict(FIXED, **pins, seed=seed, arm=arm, steps=len(methods),
                role="smoke" if arm == "smoke" else "score",
                profile_method="soft" if arm == "smoke" else arm)


def check_config(cfg):
    expected = config(cfg["seed"], cfg["arm"], {k: cfg.get(k) for k in PINS})
    if cfg != expected or any(type(cfg[k]) is not type(v) for k, v in expected.items()):
        raise ValueError("Changed tile configuration")


def score_row(i, arm, scores, elapsed):
    return dict(index=i, policy=TILE.arms.index(arm), images=scores["eval/images"],
                seconds=elapsed, miou_pct=scores["eval/miou_pct"],
                pixel_accuracy_pct=scores["eval/pixel_accuracy_pct"])


def verify_scope(cfg, metrics, history):
    check_config(cfg)
    methods = order(cfg["seed"], cfg["arm"])
    if (set(history) != {"score"} or not isinstance(history["score"], list)
            or len(history["score"]) != len(methods)):
        raise ValueError("Unmatched tile job history")
    smoke = cfg["role"] == "smoke"
    n = 8 if smoke else 2019
    wall = 0.
    for i, (arm, row) in enumerate(zip(methods, history["score"], strict=True)):
        if (set(row) != FIELDS or row["index"] != i or row["policy"] != TILE.arms.index(arm)
                or row["images"] != n or any(type(row[k]) != int for k in ("index", "images", "policy"))
                or any(type(v) not in (float, int) or not isfinite(v) for v in row.values())
                or row["seconds"] <= 0 or not 0 <= row["miou_pct"] <= 100
                or not 0 <= row["pixel_accuracy_pct"] <= 100):
            raise ValueError("Wrong tile history or policy order")
        wall += row["seconds"]
    keys = {"eval/images", "eval/wall_s", "eval/images_s", "audit/exact", "audit/requests"}
    if not smoke:
        keys.update("eval/" + k for k in REPORT)
        for k in REPORT:
            value = metrics.get("eval/" + k)
            if (type(value) not in (float, int) or not 0 <= value <= 100
                    or (k in FIELDS and value != history["score"][0][k])):
                raise ValueError("Different or invalid quality summary")
    requests = n * len(methods)
    if (set(metrics) != keys or metrics["audit/exact"] != 1
            or metrics["eval/images"] != requests or metrics["audit/requests"] != requests
            or any(type(metrics[k]) is not int for k in ("eval/images", "audit/exact", "audit/requests"))
            or any(type(metrics[k]) is not float or not isfinite(metrics[k])
                   for k in ("eval/wall_s", "eval/images_s"))
            or metrics["eval/wall_s"] != wall
            or not isclose(metrics["eval/images_s"], requests / wall, rel_tol=1e-12)):
        raise ValueError("Wrong request accounting")
