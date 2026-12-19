"""Compare the actual per-rank archive and sealed aggregate, including a short tail."""

import hashlib

import numpy as np
import pytest
import torch

from lookwhere.dense_audit import digest, write_json
from lookwhere.dense_engine import create_probe, save_progress, save_rank
from lookwhere.dense_parity import compare


def _fixture(root, *, changed=None, loader="native"):
    root.mkdir()
    ids = ["a", "b", "c"]
    run = dict(mode="pilot", world_size=2, batch=2, eval_k=[2], train_count=3, eval_count=3,
               evaluation_order_sha256=digest(ids), seed=42, loader=loader)
    probe, opt = create_probe(91 if changed == "weights" else 90, "cpu", channels=2, classes=2)
    save_progress(root / "readout.pt", digest(run), probe, opt, 2)
    sha = hashlib.sha256((root / "readout.pt").read_bytes()).hexdigest()
    sites = np.tile([1, 2], (3, 2, 1)).astype(np.int16)
    counts = np.ones((3, 2, 2, 2), dtype=np.int64)
    times = [{"predictions_sha256": digest([i, changed == "mask"])} for i in (0, 1)]
    if changed == "sites":
        sites[-1, 0] = [1, 3]
    if changed == "counts":
        counts[1, 0, 0, 0] = 0
    hashes = []
    for rank in range(2):
        path = root / f"k2-rank{rank}.npz"
        result = dict(methods=("a", "b"), sites=sites[rank::2], counts=counts[rank::2],
                      ids=np.asarray(ids)[rank::2])
        save_rank(path, [result], identity=digest([run, sha]), rank=rank, k=2)
        hashes.append(path.with_suffix(".sha256").read_text().strip())
    report = {"2": dict(timing=times, predictions_sha256=digest([t["predictions_sha256"] for t in times]),
                        shard_sha256=hashes, selection_sha256=hashlib.sha256(sites.tobytes()).hexdigest(),
                        multi_policy_seconds=15.6)}
    write_json(root / "run.json", run)
    write_json(root / "scoring.json", report)
    write_json(root / "complete.json", dict(mode="pilot", readout_sha256=sha,
                                           identity=digest(run), scoring_sha256=digest(report)))
    return root


def test_native_and_ray_per_image_masks_and_sites(tmp_path):
    original = _fixture(tmp_path / "a")
    trial = _fixture(tmp_path / "b", loader="ray-core")
    result = compare(original, trial)
    assert result[2]["images"] == 3 and result[2]["policies"] == 2
    (trial / "scoring.json").write_text("{}")
    with pytest.raises(ValueError, match="corrupt"):
        compare(original, trial)


@pytest.mark.parametrize("changed", ("weights", "mask", "counts", "sites"))
def test_reject_drift_even_with_trusted_checksums(tmp_path, changed):
    with pytest.raises(ValueError, match="weights|parity|sites"):
        compare(_fixture(tmp_path / "a"), _fixture(tmp_path / "b", changed=changed))
