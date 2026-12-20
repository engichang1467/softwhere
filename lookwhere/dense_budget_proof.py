"""Require both full scoring receipts from this revision before timing or probes."""

from .dense_audit import digest
from .dense_budget import BUDGETS, METHODS, expected_shapes
from .dense_budget_latency import schedule, targets
from .dense_budget_probes import PROBES, ROBUST, TIE
from .dense_budget_score import score_report
from .dense_engine import _checksum
from .dense_mask_parity import PINS
from .dense_mask_run import confirmed
from .dense_ownership_run import bindings, device_ids
from .dense_parity import _read


ROLES = ("smoke", "score", "probe", "burst", "A", "B", "P0", "P1", "P2", "P3")


def hardware(root):
    shapes = expected_shapes()
    if any(_read(root / f"shape-{r}.json") != shapes for r in range(4)):
        raise ValueError("Unexpected transformer inputs")
    return dict(shapes=shapes, chips=bindings(root))


def design(source, seed, role, commit, pins):
    if role not in ROLES or seed not in (42, 43):
        raise ValueError("Unknown role or seed")
    keys, scenes = source["ids"], source["scenes"]
    if len(keys) != 2019 or len({scenes[k] for k in keys}) != 2010:
        raise ValueError("Unexpected development population")
    proof = source["provenance"]["shared"]["receipt"]
    plan = schedule(keys, scenes, seed, role)
    info = dict(mode="budget-replay", commit=commit, seed=seed, role=role, world_size=4,
                inference_batch=8 if role == "burst" else 1, mask="eager_bounded", projection="dense",
                methods=list(METHODS), budgets=BUDGETS, distance=2, calibrated=len(keys),
                reference_sha256=PINS[seed], calibration_order=digest(keys), updates=0,
                checkpoints=source["config"]["checkpoints"], probe_sha256=proof["readout_sha256"],
                plan_sha256=digest(plan), profile_by_rank=targets(seed, role) if role.startswith("P") else [])
    if role in ("smoke", "probe"):
        info.update(interventions=PROBES, tie=TIE, robust=ROBUST, sparse_update=0, ignore_index=255)
    if role not in ("smoke", "score"):
        if len(pins) != 2 or pins[0] == pins[1]:
            raise ValueError("Require two independent score receipts")
        info["score_sha256"] = pins
    elif pins:
        raise ValueError("Do not reuse a prior score or smoke")
    return plan, info


def validated_score(root, source, seed, commit, previous):
    info, report = confirmed(root, device_check=hardware)
    plan, cfg = design(source, seed, "score", commit, [])
    if info != cfg or _read(root / "schedule.json") != plan:
        raise ValueError("Incompatible score configuration")
    result, proof = score_report(root, info, source["ids"], previous)
    if any(v != report[k] for k, v in proof.items()):
        raise ValueError("Full reference changed")
    return result


def check_passes(roots, seed, source, commit, previous):
    """Validate the selected seed from scratch and the peer's four shard hashes."""
    result = None
    for s, root in zip((42, 43), roots, strict=True):
        if seed == s:
            result = validated_score(root, source, s, commit, previous)
        else:
            cfg, peer = confirmed(root, device_check=hardware)
            if (cfg["role"] != "score" or cfg["seed"] != s or cfg["commit"] != commit
                    or cfg["mode"] != "budget-replay" or cfg["reference_sha256"] != PINS[s]
                    or cfg["budgets"] != BUDGETS or peer["metrics"]["audit/verified"] != 2019*16
                    or peer["metrics"]["audit/exact"] != 1
                    or [_checksum(root / f"panel-{i}.npz") for i in range(4)] != peer["panels"]):
                raise ValueError("Invalid companion score receipt")
    return result


def bind_passes(roots, root, device, boot, start, current_id):
    """All jobs must use the same host, lock, packages and physical assignment."""
    ids = {current_id}
    last = 0
    for path in roots:
        report = _read(path / "scoring.json")
        run = _read(path / "complete.json")["wandb_id"]
        a, b = report["span"]
        if (not 0 <= last < a < b < start or run in ids or report["host"] != boot
                or device_ids(report["device"]["chips"]) != device_ids(device["chips"])
                or any(_checksum(path.parent / k) != _checksum(root.parent / k)
                       for k in ("lock.sha256", "packages.txt"))):
            raise ValueError("Incompatible score environment, execution order or identity")
        ids.add(run)
        last = b
