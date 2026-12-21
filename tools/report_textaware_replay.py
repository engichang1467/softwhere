"""Re-read private pairs and rank receipts. Write aggregate-only JSON for PR 60.

Run on the four-chip host's CPU side after scoring, offline, without API keys.
Keep the outputs in a fresh directory. The eight tests here are exploratory.
"""
import argparse
import json
import math
from pathlib import Path

from textaware.offline_stats import summarize
from textaware.pilot import digest
from textaware.pilot_restore import _receipt
from tools.replay_textaware import _write, verify


def require(condition, error):
    if not condition:
        raise ValueError(error)


def read(path):
    return json.loads(path.read_bytes())


def aggregate(root, manifest, identity, pilot, *, budgets, dense, mode="score"):
    require(digest(manifest) == identity, "Panel digest")
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    n = len(rows)
    require(n and n % 4 == 0 and len({r["sha256"] for r in rows}) == n, "Panel size or duplicate")
    require(all(r["fresh"] is False and r["reviewed"] is False for r in rows), "Development only")
    if mode == "score":
        require(all(r["visual_checks"] == 2 for r in rows), "No dual review")
    records, timings = [], {}
    for seed in [42, 43]:
        for arm in "ABCD":
            tag = arm + str(seed)
            folder = root / tag
            receipt = _receipt(pilot, seed, arm)
            info = read(folder / "registration.json")
            config = read(pilot / f"seed-{seed}" / "protocol.json")
            expected = dict(arm=arm, seed=seed, checkpoint_sha256=receipt["checkpoint_sha256"],
                            teacher_sha256=config["teacher"], pilot_updates=128, horizon=2000,
                            development_only=True, image_count=n, manifest_sha256=identity,
                            budgets=list(budgets), mode=mode, dense=dense, world_size=4)
            require(info == expected, "Wrong registration " + tag)
            shards, decoded = verify(folder, expected, rows)
            final = read(folder / "complete.json")
            elapsed = final["elapsed_s"]
            wall = max(s["wall_s"] for s in shards)
            total = sum(s["decodes"] for s in shards)
            require(final == dict(expected, decodes=total, max_shard_s=wall, elapsed_s=elapsed)
                    and 0 < wall <= elapsed and math.isfinite(elapsed), "Timing or count mismatch")
            timings[tag] = dict(checkpoint_sha256=expected["checkpoint_sha256"], decodes=total,
                                max_shard_s=wall, elapsed_s=elapsed, rank_seconds=[s["wall_s"] for s in shards])
            records.extend(decoded)
    require(digest(manifest) == identity, "Panel changed")
    stats = summarize(records, budgets=budgets)
    require(stats["image_count"] == n and stats["dense"] is dense and stats["status"] == "exploratory",
            "Wrong scope")
    stats["timings"] = timings
    stats["manifest_sha256"] = identity
    stats["decodes"] = sum(t["decodes"] for t in timings.values())
    stats["adjusted_positive"] = sum(x["bonferroni_95"][0] > 0
                                     for x in stats["contrasts"].values() if x["primary"])
    return stats, {r["sha256"] for r in rows}


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--pilot", type=Path, required=True)
    args.add_argument("--panels", type=Path, required=True)
    args.add_argument("--color", type=Path, required=True)
    args.add_argument("--relation", type=Path)
    args.add_argument("--output", type=Path, required=True)
    args.add_argument("--color-sha256", required=True)
    args.add_argument("--relation-sha256")
    options = args.parse_args()
    require(not options.output.exists(), "Output must be new")
    require(bool(options.relation) == bool(options.relation_sha256), "Missing relation pin or folder")
    output, used = {}, set()
    for label, path, pin, budgets in [
        ("color", options.color, options.color_sha256, (72, 16, 128, 136)),
        ("relation", options.relation, options.relation_sha256, (72,)),
    ]:
        if path:
            stats, images = aggregate(path, options.panels / (label + ".jsonl"), pin,
                                      options.pilot, budgets=budgets, dense=True)
            require(used.isdisjoint(images), "Shared development scene")
            used.update(images)
            output[label] = stats
            print(label, stats["image_count"], "pairs,", stats["decodes"], "answers,",
                  stats["adjusted_positive"], "/ 8 adjusted lower limits above zero")
    options.output.mkdir(mode=0o700, parents=True)
    for label, stats in output.items():
        _write(options.output / (label + ".json"), stats)


if __name__ == "__main__":
    main()
