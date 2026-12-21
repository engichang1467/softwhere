"""Read a finished PR #54 group back from W&B and regenerate profile summaries.

The command is separate from training so indexing retries never spend TPU time.
Use a private output directory. Verification never submits new runs or artifacts.
"""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from .dense_audit import write_json
from .dense_credit import ARMS
from .dense_credit_profile import profile_figures
from .dense_credit_readback import verify


GROUPS = {f"{arm}{seed}": (arm, seed) for seed in (42, 43) for arm in ("smoke", "targets", *ARMS)}


def collect(tag, checks):
    """Atomically accept one group. Existing receipts are never overwritten."""
    arm, seed = GROUPS[tag]
    root = Path(f"personal/pr54-{tag}/credit-{seed}")
    if (not (root.parent / "confirmed.sha256").is_file()
            or root.with_suffix(".status").read_text().strip() != "0"):
        raise ValueError("Unconfirmed job")
    target = checks / tag
    if target.exists() or target.is_symlink():
        raise FileExistsError("Use a fresh receipt directory for a repeat audit")
    checks.mkdir(parents=True, exist_ok=True, mode=0o700)
    with TemporaryDirectory(prefix="verify-", dir=checks) as scratch:
        stage = Path(scratch) / "verified"
        stage.mkdir(mode=0o700)
        data = verify(root, Path(scratch) / "download")
        role = "train" if arm in ARMS else arm
        if (data["seed"], data["arm"], data["role"]) != (seed, arm, role):
            raise ValueError("Unexpected W&B group identity")
        record, = profile_figures([dict(root=root, seed=seed, arm=arm, role=role)], stage / "plots")
        write_json(stage / "readback.json", data)
        write_json(stage / "capture.json", record)
        stage.rename(target)
    return data["run_id"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checks", type=Path)
    parser.add_argument("--tag", action="append", choices=tuple(GROUPS))
    args = parser.parse_args()
    os.umask(0o077)
    for tag in args.tag or GROUPS:
        print("Verified", tag, collect(tag, args.checks), flush=True)


if __name__ == "__main__":
    main()
