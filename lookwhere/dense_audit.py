"""Local preflight for the controlled segmentation replay. No inference or service calls."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from .dense_assets import verify_checkpoint_manifest
from .dense_data import audit_pairs, discover_pairs

PINS = Path(__file__).resolve().parents[1] / "docs/dense-checkpoints.json"
RELEASE_SIZES = {"ade": (20_210, 2_000), "coco": (118_287, 5_000)}
HEADS = ("t242", "t243")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def write_json(path, payload):
    """Publish only a complete JSON document, with owner-only file permissions."""
    data = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    scratch = path.with_name(path.name + ".tmp")
    with open(scratch, "x", encoding="utf-8", opener=lambda p, f: os.open(p, f, 0o600)) as stream:
        stream.write(data)
    scratch.replace(path)


def verify_inputs(root):
    roles = {name: root / name for name in ("lookwhere_dinov2.pt", "lookthere90.pt")}
    roles.update({f"{head}.{file}": root / head / file
                  for head in HEADS for file in ("weights.pt", "metrics.json")})
    return verify_checkpoint_manifest(PINS, roles)


def run_audit(root, dataset, output, *, assets=None):
    train, val = (discover_pairs(root, dataset, split) for split in ("train", "val"))
    if (len(train), len(val)) != RELEASE_SIZES[dataset]:
        raise ValueError(f"Expected the complete {dataset} release. Found {len(train)} train, {len(val)} val")
    pins = verify_inputs(assets) if assets is not None else None
    audit = audit_pairs(train, val, dataset)
    summary = dict(audit.summary, checkpoints=pins, scope="source audit only")
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    write_json(output / "manifest.json", audit.manifest)
    write_json(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--dataset", choices=RELEASE_SIZES, default="ade")
    parser.add_argument("--assets", type=Path, help="Check the six Study A inputs against the registered hashes")
    parser.add_argument("--output", type=Path, required=True, help="New private directory")
    args = parser.parse_args()
    summary = run_audit(args.root, args.dataset, args.output, assets=args.assets)
    print(json.dumps({k: v for k, v in summary.items() if isinstance(v, (int, str))}, sort_keys=True))


if __name__ == "__main__":
    main()
