"""Post-hoc color response form, using only the registered development replays.

Supply --pilot, --captions, --manifest (the frozen color JSONL) and --output.
Add both --regions and --receipts for the PR61 comparison with A/C controls.
Run offline on CPU. The output contains no examples or individual fingerprints.
"""
import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path

from textaware.localized import normalize
from textaware.pilot import digest
from tools import report_textaware_regions as local
from tools import report_textaware_replay as caption
from tools.report_textaware_replay import require
from tools.textaware_pilot_report import _decode


def _form(prediction, answer, rival):
    words = normalize(prediction).split()
    n = len(words)
    return Counter(n=1, exact=int(words == [answer]), normalized_empty=int(n == 0),
                   single_word=int(n == 1), two_to_five_words=int(2 <= n <= 5), six_plus_words=int(n >= 6),
                   correct_first=int(words[:1] == [answer]), correct_anywhere=int(answer in words),
                   rival_anywhere=int(rival in words))


def _rates(groups):
    return {key: dict(c, single_word_rate=c["single_word"]/c["n"], exact_rate=c["exact"]/c["n"])
            for key, c in groups.items()}


def _plain(path):
    p = path.absolute()
    require(not any(q.is_symlink() for q in (p, *p.parents)), "Symlinks are not allowed")


def _snapshot(files):
    """Ensure the diagnostic reads the same inputs that passed the original reporter."""
    for path in files:
        _plain(path)
        require(path.is_file(), "Missing private input")
    return [digest(path) for path in files]


def _counts(folder, seed, arm, verified):
    counts = defaultdict(Counter)
    for rank in range(4):
        receipt = local._read(folder / f"rank-{rank}.json")
        require(receipt["questions"] == 2 * receipt["images"] and receipt["parity"] == 0
                and local._positive(receipt["wall_s"]), "Invalid rank counters")
        for line in (folder / f"rank-{rank}.jsonl").read_text(encoding="utf-8").splitlines():
            row = _decode(line)
            labels = [normalize(q["answer"]) for q in row["questions"]]
            require(len(set(labels)) == 2 and all(len(x.split()) == 1 for x in labels),
                    "Expected different one-word references")
            for r in row["results"]:
                k, condition, i = r["budget"], r["condition"], r["question"]
                if k not in (0, 72, 1369):
                    continue
                cell = _form(r["prediction"], labels[i], labels[1-i])
                require(r["correct"] is bool(cell["exact"]), "Exact-match mismatch")
                counts[k, condition].update(cell)
    result = {}
    for (k, condition), c in counts.items():
        ref = verified["conditions"][f"{seed}/{arm}/{k}/{condition}"]
        require(c["n"] == ref["questions"] == 2 * verified["image_count"]
                and c["exact"]/c["n"] == ref["answer_accuracy"]
                and c["normalized_empty"]/c["n"] == ref["normalized_blank_rate"],
                "Answer form disagrees with registered reporter")
        key = ("K72_swapped" if condition == "swapped" else "K72") if k == 72 else condition
        result[key] = c
    return result


def aggregate(pilot, captions, manifest, *, regions=None, receipts=None):
    require((regions is None) == (receipts is None), "Supply regions and receipts together")
    localized = regions is not None
    arms = ("A", "C", "LA", "LC", "LX") if localized else tuple("ABCD")
    files, jobs = [manifest], []
    for seed in (42, 43):
        if not localized:
            files.append(pilot / f"seed-{seed}" / "protocol.json")
        for arm in arms:
            tag = f"{arm}{seed}"
            is_region = arm in local.TRIALS
            folder = (regions if is_region else captions) / tag
            jobs.append((seed, arm, folder, "localized" if is_region else "caption"))
            if is_region:
                files.append(receipts / f"{tag}-128.json")
            else:
                files.extend(pilot / sub / f"{tag}-128.json" for sub in ("receipts", "rechecks"))
            files.extend((folder / "registration.json", folder / "complete.json"))
            files.extend(folder / f"rank-{r}.{ext}" for r in range(4) for ext in ("json", "jsonl"))
    before = _snapshot(files)
    pin = local.PANELS["color"]
    if localized:
        # Includes ordered LC/LX bindings and the per-seed training token checks.
        verified = local.aggregate(captions, regions, manifest, pin, pilot, receipts)
    else:
        verified, _ = caption.aggregate(captions, manifest, pin, pilot, budgets=(72, 16, 128, 136), dense=True)

    tags, pooled = {}, defaultdict(lambda: defaultdict(Counter))
    for seed, arm, folder, group in jobs:
        counts = _counts(folder, seed, arm, verified)
        tags[f"{arm}{seed}"] = _rates(counts)
        for key, c in counts.items():
            pooled[group][key].update(c)
    require(before == _snapshot(files), "Inputs changed during audit")
    return dict(study="PR61" if localized else "PR60", panel="color", status="post_hoc_development",
                images=verified["image_count"], source_decodes=verified.get("source_decodes", verified["decodes"]),
                diagnostic_decodes=sum(c["n"] for tag in tags.values() for c in tag.values()),
                by_tag=tags, pooled={group: _rates(v) for group, v in pooled.items()},
                notes=[
                    "Post hoc only. Registered normalized exact match and all original decisions are unchanged.",
                    "K72 uses each model's own sites. K72_swapped uses donor sites. Dense is the 1369-site raster.",
                    "Count whole normalized words once per response. Rival means the other question's reference.",
                    "First and anywhere mentions are uncontrolled, may overlap and do not establish grounding.",
                    "The 16-new-token cap is known. Truncation is unidentifiable without generated IDs or stop reasons.",
                    "Rates are fractions of all responses including blanks. Pools reuse the same images across fits.",
                ])


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for key in ("pilot", "captions", "manifest", "regions", "receipts", "output"):
        cli.add_argument("--" + key, type=local._path, required=key not in ("regions", "receipts"))
    args = vars(cli.parse_args(argv))
    out = args.pop("output")
    _plain(out)
    require(out.suffix == ".json" and out.parent.is_dir() and not out.exists(), "Choose a new JSON file")
    result = aggregate(**args)
    payload = json.dumps(result, allow_nan=False, sort_keys=True, indent=2) + "\n"
    with open(out, "x", encoding="utf-8", opener=lambda p, f: os.open(p, f | os.O_NOFOLLOW, 0o600)) as stream:
        stream.write(payload)
    print(result["study"], result["images"], "pairs,", len(result["by_tag"]), "verified checkpoints")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        raise SystemExit("Answer-form audit failed. Check inputs and output destination privately.") from None
