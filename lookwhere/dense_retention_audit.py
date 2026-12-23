"""Verify the four added histories against the registered global objectives."""

from math import isclose, isfinite

from .dense_credit_protocol import RETENTION


FIELDS = {"protected", "anchor_cost", "soft_loss", "task_total"}
PROTECT = ("protect", "combined", "shuffled")
METRIC = ("metric", "combined", "shuffled")
CONFIG = dict(iou_coefficient=1., retention_coefficient=.1, retention_temperature=.25,
              retention_band=6, retention_threshold=6)


def _require(ok, why):
    if not ok:
        raise ValueError(why)


def check_rows(arm, rows, counts):
    """During fitting, counts come from four sealed shards in global batch order."""
    _require(arm in RETENTION.arms and len(rows) == len(counts) > 0, "Wrong retention fit")
    for row, n in zip(rows, counts, strict=True):
        _require(type(n) is int and 0 <= n <= 32 * 72 and type(row["protected"]) is int
                 and row["protected"] == n, "Changed anchor cohort")
        active = n if arm in PROTECT else 0
        _require(type(row["active"]) is int and row["active"] == active, "Incorrect protected count")
        cost, soft, ce = (row[k] for k in ("anchor_cost", "soft_loss", "task_ce"))
        _require(all(isfinite(v) and v >= 0 for v in (cost, soft, ce, row["grad_norm"]))
                 and soft <= 1 and (arm in METRIC or soft == 0) and cost == row["pair_loss"]
                 and (active or cost == 0), "Inconsistent loss components")
        _require(isclose(row["task_total"], ce + soft + .1*cost, rel_tol=1e-6, abs_tol=1e-8),
                 "Wrong global task total")


def verify_scope(cfg, metrics, history):
    role, arm = cfg["role"], cfg["arm"]
    steps = 10 if role == "smoke" else 568
    scope = dict(CONFIG, world_size=4, steps=steps, cadence=RETENTION.period(arm), batch=32,
                 backend="tpu", loader="ray-cached", patch_budget=72, maps=4, distance=2,
                 grid=37, resolution=518, inference_batch=1, study="pr57")
    _require(all(type(cfg.get(k)) is type(v) and cfg[k] == v for k, v in scope.items()),
             "Invalid retention scope")
    stages = {"targets", "train"} if role == "smoke" else {role}
    _require(isinstance(history, dict) and set(history) == stages, "Wrong retention history stages")
    fields = {
        "targets": {"local_active", "local_flips"},
        "train": {"task_ce", "pair_loss", "active", "pixels", "step_matches", "grad_norm"} | FIELDS,
    }
    for stage, rows in history.items():
        keys = fields[stage] | {"index", "unix", "seconds", "wait"}
        _require(isinstance(rows, list) and len(rows) == steps and all(
            isinstance(row, dict) and set(row) == keys and type(row["index"]) is int and row["index"] == i
            and all(type(v) in (int, float) and isfinite(v) for v in row.values())
            for i, row in enumerate(rows)), "Invalid retention history")
    counts = {}
    if "targets" in stages:
        counts.update({"full/attempts": 32 * steps, "primary/attempts": 32 * ((steps + 7) // 8)})
        _require(all(type(r["local_flips"]) is type(r["local_active"]) is int
                     and 0 <= r["local_flips"] <= r["local_active"] <= 8 for r in history["targets"]),
                 "Invalid retention local target counts")
    if "train" in stages:
        check_rows("combined" if role == "smoke" else arm, history["train"],
                   [row["protected"] for row in history["train"]])
        counts.update({"train/updates": steps, "train/exposures": 32 * steps,
                       "train/active": sum(r["active"] for r in history["train"]),
                       "eval/images": 8 if role == "smoke" else 2019})
    if role == "train":
        counts.update({"eval/scenes": 2010, "eval/crowded_images": 810, "eval/crowded_targets": 8489,
                       "eval/small_images": 1356, "eval/small_targets": 10615})
    _require(all(type(metrics.get(k)) is int and metrics[k] == v for k, v in counts.items()),
             "Wrong retention exposure")
