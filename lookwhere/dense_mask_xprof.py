"""Assign all 64 serial profiles, rotating hardware between seeds."""

from .dense_engine import _checksum
from .dense_mask_request import VARIANTS
from .dense_physical import METHODS


def targets(seed, role):
    if seed not in (42, 43) or role not in {f"P{n}" for n in range(8)}:
        raise ValueError("Invalid mask profiling group")
    half, rotation = divmod(int(role[1]), 4)
    return [f"{VARIANTS[(rank + rotation) % 4]}__{METHODS[4*half + (rank + seed - 42) % 4]}"
            for rank in range(4)]


def xplanes(root, proof):
    """Allowlist only the four hash-checked XPlanes for the remote profile artifact."""
    files = {}
    for rank, item in enumerate(proof):
        plane, = (root / "xprof" / f"rank-{rank}").rglob("*.xplane.pb")
        if (rank != item["rank"] or plane.is_symlink() or _checksum(plane) != item["xplane_sha256"]
                or not plane.resolve().is_relative_to(root.resolve())):
            raise ValueError("Unverified trace")
        name = f"{item['method']}/plugins/profile/capture/rank-{rank}.xplane.pb"
        files[name] = plane
    if len(files) != 4:
        raise ValueError("Missing XPlanes")
    return files
