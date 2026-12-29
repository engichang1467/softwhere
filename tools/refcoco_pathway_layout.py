"""Build a private #70 numeric layout against the frozen score registrations.

No pixel reads or checkpoint loads. Uses the driver panel before sharding,
including the original hash restriction and donor rotation. The private file
carries positional indices, counts, cluster numbers and one aggregate binding.
No image IDs, individual digests, questions, answers or filenames are exported.
Run after registration, with exactly the score roots intended for the report.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

from textaware import distributed_refcoco as driver


FLAGS = ("parallel_score", "scalar_shadow", "reuse_vision")
COMMON = ("split", "limit", "images", "pairs", "panel", "audit", "teacher", "update",
          "budget", "batch_size", "decoder", "prompt_width", "code")


def _sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_commitment(source_root, *, reuse_vision, batched=True):
    """Independently reconstruct the ordered _register file list for K72 pathways.

    The batched adapter is a closure in the driver. Both it and main contribute
    a file digest. Decorated functions refer to the original defining module.
    """
    ta = Path(source_root)/"textaware"
    lw = Path(source_root)/"lookwhere"
    files = [ta/(name+".py") for name in (
        "distributed_refcoco", "distributed_refcoco", "evaluate_pathways", "evaluate_refcoco",
        "evaluate", "refcoco", "flamingo")]
    if batched:
        files.append(ta/"batched_refcoco.py")
    files += [ta/(name+".py") for name in (
        "model", "config", "vision", "train", "pilot", "data", "offline", "paired_stats")]
    files += [lw/(name+".py") for name in ("patch_selection", "modeling", "stage2_model", "device_utils")]
    files.append(ta/"precision.py")
    if reuse_vision:
        files.append(ta/"refcoco_reuse.py")
    return _sha([_file(path) for path in files])


def design(reg):
    """Reject ambiguous combinations while retaining the older flag-free protocol."""
    flags = {name: reg[name] for name in FLAGS if name in reg}
    if flags and (len(flags) != len(FLAGS) or any(type(v) is not bool for v in flags.values())):
        raise ValueError("Missing or non-boolean execution flag")
    if (reg["study"] != "pathways" or reg["mode"] != "score" or reg.get("phase") is not None
            or reg.get("record_geometry", False) is not False or reg["world_size"] != 4
            or reg["budget"] != 72 or reg["split"] not in ("development", "engineering")
            or ((flags.get("scalar_shadow") or flags.get("reuse_vision")) and reg["decoder"] != "batched")):
        raise ValueError("Expected a four-rank K72 pathway score registration")
    return {**{k: reg[k] for k in COMMON}, **flags}


def binding(numeric, registrations):
    """Bind group membership, not just the group count. Root order is immaterial."""
    return _sha(["pathways-layout-v1", numeric, sorted(_sha(reg) for reg in registrations)])


def build(data_dir, runs, *, source_root=None, require_complete=False, **expected):
    from tools.report_refcoco_pathways import TAGS, layout_from_panel

    if not runs or set(expected) - set(FLAGS):
        raise ValueError("Supply score registrations and known execution flags")
    regs = [driver._read(Path(root)/"registration.json") for root in runs]
    common = design(regs[0])
    if any(design(reg) != common for reg in regs):
        raise ValueError("Incompatible registrations")
    if any(v is not None and common.get(k) is not v for k, v in expected.items()):
        raise ValueError("Unexpected execution flag")
    tags = [tag for reg in regs for tag in reg["tags"]]
    if (not tags or len(tags) != len(set(tags)) or not set(tags) <= set(TAGS)
            or (require_complete and set(tags) != set(TAGS))
            or any(not r["tags"] or set(r["tags"]) != set(r["specs"]) or
                   set(r["tags"]) != set(r["checkpoints"]) for r in regs)):
        raise ValueError("Missing or duplicate checkpoint tags")
    if common["decoder"] not in ("batched", "decode_batch"):
        raise ValueError("Unknown decoder source")
    root = source_root if source_root is not None else Path(driver.__file__).resolve().parents[1]
    if source_commitment(root, reuse_vision=common.get("reuse_vision", False),
                         batched=common["decoder"] == "batched") != common["code"]:
        raise ValueError("Score source commitment differs from the measured checkout")
    data_dir = Path(data_dir)
    if _file(data_dir/"audit.json") != common["audit"]:
        raise ValueError("Manifest audit mismatch")
    split = common["split"]
    data = driver.panel(driver.load_manifest(data_dir, split), split, common["limit"])
    rows, indices, donors, _ = data
    numeric = layout_from_panel(data)
    panel = _sha([[i, rows[i]["sha256"], donors[i], rows[i]["pairs"]] for i in indices])
    if (panel != common["panel"] or len(indices) != common["images"] or sum(numeric["pairs"]) != common["pairs"]
            or _file(data_dir/"audit.json") != common["audit"]):
        raise ValueError("Source panel, audit or pair count changed")
    return dict(**numeric, commitment=binding(numeric, regs))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, help="Measured checkout for an offline source digest check")
    parser.add_argument("--output", type=Path, required=True, help="Fresh private JSON outside data and score roots")
    parser.add_argument("--require-complete", action="store_true", help="Require B and D at both seeds")
    for name in FLAGS:
        parser.add_argument("--"+name.replace("_", "-"), action=argparse.BooleanOptionalAction,
                            help="Optional assertion about the measured execution mode")
    args = parser.parse_args(argv)
    path = args.output
    if (not path.name or path.is_symlink() or path.exists()
            or any(path.resolve().is_relative_to(d.resolve()) for d in [args.data_dir, *args.runs])):
        parser.error("Use a new private layout file outside all input directories")
    layout = build(args.data_dir, args.runs, source_root=args.source_root, require_complete=args.require_complete,
                   **{k: getattr(args, k) for k in FLAGS})
    payload = json.dumps(layout, allow_nan=False, separators=(",", ":"))+"\n"
    with open(path, "x", encoding="utf-8", opener=lambda p, flags: os.open(p, flags, 0o600)) as stream:
        stream.write(payload)
    print(json.dumps(dict(images=len(layout["indices"]), pairs=sum(layout["pairs"]),
                          groups=len(set(layout["groups"])))))


if __name__ == "__main__":
    main()
