"""Authenticate six private replays against the completed localized replay before statistical inference."""
import argparse
import time
from pathlib import Path

from textaware.pilot import digest
from textaware.region_protocol import require, TRIALS
from textaware.region_stats import _results
from textaware.offline_stats import _questions
from textaware.support_stats import _row, summarize
from tools.replay_textaware import _write
from tools.replay_textaware_regions import PANELS, _rank_bindings
from tools.report_textaware_regions import _decode, _identities, _job, _positive, _read
from tools.textaware_recovery_audit import _bytes, _sha

N = 64


def registration(trial, seed, checkpoint, teacher):
    require(trial in TRIALS and type(seed) is int and seed in (42, 43), "Only the six locked localized controls")
    return dict(trial=trial, arm=TRIALS[trial], seed=seed, checkpoint_sha256=checkpoint,
                teacher_sha256=teacher, manifest_sha256=PANELS["color"], pilot_updates=128,
                horizon=2000, development_only=True, image_count=N, budgets=[72], world_size=4,
                score="color-foil-logp-v1")


def earlier(root, registration, panel):
    """Require the exact PR #61 scores, metadata and protected shard checksums."""
    tag = registration["trial"] + str(registration["seed"])
    legacy = dict(registration, mode="score", dense=True)
    legacy.pop("score")
    rows, _ = _job(root/tag, legacy, panel, registration["trial"])
    for row in rows:
        _results(row["results"], _questions(row["questions"]), row["arm"], {})
    return sorted(rows, key=lambda r: r["index"])


def check_scores(pair, previous):
    """Match the archived prompt-specific true score, site list and reference length."""
    require(type(pair) is list and len(pair) == 2, "Missing support question")
    for row in pair:
        _row(row)
    require(pair[0]["tokens"] == pair[1]["tokens"][::-1], "Inconsistent foil lengths")
    if pair[0]["sites"] == pair[1]["sites"]:
        for row in pair:
            scores = row["scores"]
            require(scores["MN"] == scores["SN"] and scores["MR"] == scores["SR"],
                    "Identical layouts changed scores")
    aware = previous["arm"] != "LA"
    keep = ("matched", "swapped", "question_only") if aware else ("image_only", "question_only")
    records = [r for r in previous["results"] if r["condition"] in keep]
    slots = {(r["condition"], r["question"]): r for r in records}
    require(len(records) == len(keep) * 2 and set(slots) == {(k, i) for k in keep for i in (0, 1)}
            and all(type(r["question"]) is int and type(r["budget"]) is int
                    and r["budget"] == (0 if r["condition"] == "question_only" else 72)
                    for r in records), "Missing or misidentified previous condition")
    for q, row in enumerate(pair):
        own = slots[keep[0], q]
        require(row["sites"] == own["sites"] and
                row["tokens"] == [own["reference_tokens"], slots[keep[0], 1-q]["reference_tokens"]],
                "Native selection or reference length changed")
        for key, condition in (("MN", keep[0]), ("SN", keep[int(aware)]), ("T", "question_only")):
            ref = slots[condition, q]
            sites = [] if key == "T" else pair[1-q if key == "SN" else q]["sites"]
            require(sites == ref["sites"] and ref["reference_tokens"] == row["tokens"][0]
                    and row["scores"][key][0] == ref["reference_logp"],
                    "True reference score changed from localized replay")


def verify(folder, reg, previous):
    """Round-robin coverage, identity, scores and timing checks. No row leaves the private panel."""
    require(_bytes(_read(folder/"registration.json")) == _bytes(reg) and len(previous) == N,
            "Wrong alignment job")
    pairs = [None] * N
    receipts = []
    for rank in range(4):
        path = folder / f"rank-{rank}.jsonl"
        rec = _read(folder / f"rank-{rank}.json")
        lines = path.read_text(encoding="utf-8").splitlines()
        require(len(lines) == N//4 and _positive(rec["elapsed_s"]) and not path.is_symlink()
                and _bytes(rec) == _bytes(dict(rank=rank, rows=N//4, elapsed_s=rec["elapsed_s"],
                                              sha256=digest(path), study_sha256=_sha(reg))),
                "Wrong support shard or counter")
        for i, line in zip(range(rank, N, 4), lines, strict=True):
            record = _decode(line)
            ref = previous[i]
            require(type(record["index"]) is int and record["index"] == ref["index"] == i
                    and record["image_digest"] == ref["sha256"]
                    and record["pair_digest"] == _sha(ref["questions"])
                    and ref["arm"] == reg["trial"] and ref["seed"] == reg["seed"], "Wrong recipient")
            check_scores(record["pair"], ref)
            pairs[i] = record["pair"]
        receipts.append(rec)
    return pairs, receipts


def complete(folder, reg, previous, start=None):
    pairs, receipts = verify(folder, reg, previous)
    info = dict(**reg, rank_bindings_sha256=_rank_bindings(reg, receipts),
                max_rank_s=max(r["elapsed_s"] for r in receipts), questions=N*2, sequence_scores=N*2*5*2)
    path = folder / "complete.json"
    if start is not None:
        _write(path, dict(info, elapsed_s=time.perf_counter() - start))
    end = _read(path)
    require(_positive(end["elapsed_s"]) and end["elapsed_s"] >= info["max_rank_s"]
            and _bytes(end) == _bytes(dict(info, elapsed_s=end["elapsed_s"])), "Wrong support completion")
    return pairs


def aggregate(args):
    manifest = args.manifest
    require(digest(manifest) == PANELS["color"], "Wrong panel")
    rows = [_decode(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    require(len(rows) == len({r["sha256"] for r in rows}) == N and
            all(r["fresh"] is False and r["reviewed"] is False and r["visual_checks"] == 2
                and r["id"].startswith("ADE_train_") for r in rows), "Wrong split")
    panels, identities = {}, set()
    for seed in (42, 43):
        teacher, checkpoints = _identities(args.pilot, args.receipts, seed)
        for trial in TRIALS:
            reg = registration(trial, seed, checkpoints[trial], teacher)
            tag = trial + str(seed)
            panels[tag] = complete(args.jobs/tag, reg, earlier(args.earlier, reg, rows))
            identities.add(reg["checkpoint_sha256"])
    require(len(identities) == 6 and digest(manifest) == PANELS["color"], "Shared weights or changed data")
    return summarize(panels)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for k in ("jobs", "earlier", "receipts", "manifest", "pilot", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    args = parser.parse_args()
    _write(args.output, aggregate(args))


if __name__ == "__main__":
    main()
