"""Read a finished PR #54 or PR #55 group back from W&B and regenerate profile summaries.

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
from .dense_credit_public import LIVE_MEASURED
from .dense_credit_readback import verify
from .dense_live import ARMS as LIVE_ARMS


def _groups(arms):
    return {f"{arm}{seed}": (arm, seed) for seed in (42, 43) for arm in ("smoke", "targets", *arms)}


GROUPS = _groups(ARMS)
LIVE_GROUPS = _groups(LIVE_ARMS)


def collect(tag, checks, *, live=False):
    """Atomically accept one group. Existing receipts are never overwritten."""
    groups = LIVE_GROUPS if live else GROUPS
    if not isinstance(tag, str) or tag not in groups:
        raise ValueError("Unknown tag for the selected study")
    arm, seed = groups[tag]
    role = arm if arm in ("smoke", "targets") else "train"
    series = "pr55" if live else "pr54"
    root = Path(f"personal/{series}-{tag}/credit-{seed}")
    seal, status = root.parent / "confirmed.sha256", root.with_suffix(".status")
    if (not seal.is_file() or seal.is_symlink() or not status.is_file() or status.is_symlink()
            or status.read_text().strip() != "0"):
        raise ValueError("Unconfirmed job")
    target = checks / tag
    if target.exists() or target.is_symlink():
        raise FileExistsError("Use a fresh receipt directory for a repeat audit")
    checks.mkdir(parents=True, exist_ok=True, mode=0o700)
    with TemporaryDirectory(prefix="verify-", dir=checks) as scratch:
        stage = Path(scratch) / "verified"
        stage.mkdir(mode=0o700)
        data = verify(root, Path(scratch) / "download")
        if (type(data.get("seed")) is not int
                or (data["seed"], data.get("arm"), data.get("role")) != (seed, arm, role)):
            raise ValueError("Unexpected W&B group identity")
        if live:
            artifacts = data.get("artifacts")
            if (data.get("commit") != LIVE_MEASURED or not isinstance(artifacts, dict)
                    or set(artifacts) != {"pr55-evidence", "xprof-profile"}
                    or not all(isinstance(item, dict) for item in artifacts.values())):
                raise ValueError("Unexpected PR #55 commit or evidence artifact")
        record, = profile_figures([dict(root=root, seed=seed, arm=arm, role=role)], stage / "plots")
        write_json(stage / "readback.json", data)
        write_json(stage / "capture.json", record)
        stage.rename(target)
    return data["run_id"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checks", type=Path)
    parser.add_argument("--live-study", action="store_true", help="Read the sealed PR #55 groups.")
    parser.add_argument("--tag", action="append", choices=sorted(GROUPS.keys() | LIVE_GROUPS.keys()))
    args = parser.parse_args()
    groups = LIVE_GROUPS if args.live_study else GROUPS
    tags = args.tag or groups
    if any(tag not in groups for tag in tags):
        parser.error("Tag incompatible with the selected study")
    if len(set(tags)) != len(tags):
        parser.error("Duplicate study tag")
    os.umask(0o077)
    for tag in tags:
        print("Verified", tag, collect(tag, args.checks, live=args.live_study), flush=True)


if __name__ == "__main__":
    main()
