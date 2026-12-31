"""Machine-only VG eligibility study. Global blind barrier before any reference comparison."""

import itertools
import json
import math
import os
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path

from scipy.stats import hypergeom

from tools.vg_blind_locate import FIELDS, REVISIONS, TENSORS, checked_scope, digest, unwrap
from tools.vg_retired_draw import (
    COMMITMENT,
    SAMPLE,
    N,
    canonical,
    order,
    require,
    write,
)


def read(p):
    return json.loads(p.read_bytes())


def inputs(root):
    prv = root / "private"
    require(digest(prv / "sealed.json") == (prv / "committed.hash").read_text(), "pilot drift")
    data = read(prv / "sealed.json")
    queue = read(prv / "availability.json")
    require(
        data["purpose"] == "retired_automated_pilot"
        and not data["release"]
        and not data["training"]
        and len(data["blocks"]) == 400
        and all(len(p) == 2 for p in data["blocks"])
        and len(queue) == 800
        and all(len(r["targets"]) == 2 for p in data["blocks"] for r in p),
        "invalid enrollment",
    )
    return [r for p in data["blocks"] for r in p], queue


def scope(root):
    """Commit the complete decision inputs before any new answer is produced."""
    prv = root / "private"
    names = ("sealed", "availability", "identity", "components", "retire", "describe")
    paths = [prv / (name + ".json") for name in names]
    require(all(p.is_file() and not p.is_symlink() for p in paths), "missing decision input")
    return {
        "version": 2,
        "inputs": sha256(canonical([digest(p) for p in paths])).hexdigest(),
        "models": digest(root / "models" / "pins.json"),
        "queues": {n: digest(root / "blind" / n / "tasks.json") for n in REVISIONS},
    }


def check_scope(root, expected):
    require(checked_scope(root, expected) == scope(root), "changed decision inputs")


def prepare(root):
    rows, queue = inputs(root)
    key = (root / "private" / "draw.key").read_bytes()
    require(
        sha256(key).hexdigest() == COMMITMENT and not (root / "blind" / "lock.json").exists(),
        "wrong stage",
    )
    for name in REVISIONS:
        jobs = []
        for row, (state, pin) in zip(rows, queue, strict=True):
            photo = row["targets"][0]["ticket"] + ".jpg"
            if state == "ready":
                require(
                    row["unique_source"] and digest(root / "private" / "images" / photo) == pin,
                    "unexpected photo",
                )
            for ref in row["targets"]:
                jobs.append(
                    {
                        "ticket": ref["ticket"],
                        "image": photo,
                        "text": ref["text"],
                        "sha": pin,
                        "state": state,
                    }
                )
        jobs.sort(key=lambda x: order(key, "blind-" + name, x["ticket"]))
        require(len(jobs) == len({r["ticket"] for r in jobs}) == 1600, "incomplete panel")
        inp = root / "blind" / name
        (inp / "answers").mkdir(exist_ok=True, parents=True)
        write(inp / "tasks.json", jobs)
        pin = digest(inp / "tasks.json")
        if (inp / "tasks.sha").exists():
            require((inp / "tasks.sha").read_text() == pin, "changed tasks")
        else:
            (inp / "tasks.sha").write_text(pin)
    path = root / "blind" / "scope.json"
    if not path.exists():
        require(not any((root / "blind").glob("*/answers/*.json")), "unsealed old answers")
    write(path, scope(root))
    print("Prepared two isolated 1600-expression queues. Private input pin", digest(path))


def readback(root, input_pin=None):
    """Accept one immutable receipt per scheduled ticket per detector, including abstentions."""
    # Legacy v1 is read-only, for the archived PR #109 audit. Never create or
    # extend a v1 lock. The audit independently checks the historical exclusions.
    lock_path = root / "blind" / "lock.json"
    legacy = input_pin is None
    if legacy:
        require(lock_path.is_file() and not lock_path.is_symlink()
                and not (root / "blind" / "scope.json").exists(), "sealed legacy archive required")
    else:
        check_scope(root, input_pin)
    result = {}
    seals = {}
    for name in REVISIONS:
        p = root / "blind" / name
        expected = read(p / "tasks.json")
        require(
            digest(p / "tasks.json") == (p / "tasks.sha").read_text()
            and len(expected) == 1600
            and all(set(x) == FIELDS for x in expected),
            "task drift",
        )
        files = {t.stem for t in (p / "answers").glob("*.json")}
        require(files == {x["ticket"] for x in expected} and len(files) == 1600, "missing receipts")
        records = {}
        envelopes = {}
        require(not (p / "answers").is_symlink(), "unsafe answers")
        for job in expected:
            k = job["ticket"]
            path = p / "answers" / (k + ".json")
            require(not path.is_symlink(), "unsafe receipt")
            record = read(path)
            if not legacy:
                envelopes[k] = sha256(canonical(record)).hexdigest()
            r = record if legacy else unwrap(name, job, input_pin, record)
            require(r.get("ticket") == k, "bad ticket")
            if job["state"] != "ready":
                require(r == {"ticket": k, "state": job["state"]}, "unavailable record")
            elif r["state"] == "overlength":
                require(set(r) == {"ticket", "state"}, "unknown field")
            else:
                require(
                    set(r) == {"ticket", "state", "box"}
                    and r["state"] == "located"
                    and len(r["box"]) == 4
                    and all(math.isfinite(x) for x in r["box"]),
                    "bad prediction",
                )
            records[k] = r
        seals[name] = {
            "task_digest": digest(p / "tasks.json"),
            "weights": TENSORS[name],
            "model": REVISIONS[name],
            "outcomes": sha256(canonical(records)).hexdigest(),
        }
        if not legacy:
            seals[name].update(version=2, input_pin=input_pin,
                               receipts=sha256(canonical(envelopes)).hexdigest())
        result[name] = records
    require(set(result["owl"]) == set(result["dino"]), "cross-panel mismatch")
    if legacy:
        require(read(lock_path) == seals, "legacy lock drift")
    return result, seals


def lock(root, input_pin):
    require(input_pin, "missing input pin")
    _, seals = readback(root, input_pin)
    check_scope(root, input_pin)
    write(root / "blind" / "lock.json", seals)
    print("Sealed both complete panels before reference verification")


def lower(x, n=SAMPLE, pop=N):
    """Invert P(X >= x) > .05. Subtract observed passes from the qualifying total."""
    require(type(x) is int and 0 <= x <= n <= pop and n > 0, "invalid count")
    if x == 0:
        return 0
    low, high = x - 1, pop - n + x

    def exceeds(k):
        return hypergeom.sf(x - 1, pop, k, n) > 0.05

    while high - low > 1:
        mid = (low + high) // 2
        if exceeds(mid):
            high = mid
        else:
            low = mid
    require(exceeds(high) and not exceeds(low), "inversion error")
    return high - x


def bounds(x, u):
    require(type(u) is int and 0 <= u <= SAMPLE - x, "bad unresolved")
    return {
        "confirmed": x,
        "unresolved": u,
        "failed": SAMPLE - x - u,
        "conservative_lower": lower(x),
        "optimistic_lower": lower(x + u),
        "optimistic_upper": N - SAMPLE - lower(SAMPLE - x - u),
    }


def thresholds():
    curve = [lower(x) for x in range(SAMPLE + 1)]
    require(all(a <= b for a, b in itertools.pairwise(curve)), "nonmonotone")
    table = []
    for n in range(8000, 12001, 500):
        for q in (0, 500, 1000, 2000):
            first = next((x for x, b in enumerate(curve) if b >= n + 128 + q), None)
            table.append({"blocks": n, "deductions": q, "required": n + 128 + q, "minimum": first})
    return {
        "population": N,
        "drawn": SAMPLE,
        "residual": N - SAMPLE,
        "lower": curve,
        "table": table,
    }


def overlap(a, b):
    x = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    y = max(0, min(a[3], b[3]) - max(a[1], b[1]))

    def area(r):
        return max(0, r[2] - r[0]) * max(0, r[3] - r[1])

    union = area(a) + area(b) - x * y
    return x * y / union if union > 0 else 0.0


def clipped(box, w, h):
    return [max(0, min(v, b)) for v, b in zip(box, [w, h, w, h], strict=True)]


def adjudicate(rows, queue, results, exclusions):
    """Fixed machine proxy. No caller may use this to release a scientific panel."""
    require(len(rows) == len(queue) == 800 and set(results) == set(REVISIONS), "wrong cohort")
    counts = {name: Counter() for name in REVISIONS}
    block_counts = Counter()
    for b in range(400):
        flags = []
        for i in (2 * b, 2 * b + 1):
            r = rows[i]
            w, h = r["width"], r["height"]
            state = queue[i][0]
            known_failure = i in exclusions or not r["unique_source"]
            require(
                (state == "identity_quarantine") == (not r["unique_source"]), "identity flag drift"
            )
            directions = []
            for j, ref in enumerate(r["targets"]):
                own = ref["box"]
                foil = r["targets"][1 - j]["box"]
                item = {}
                for name in REVISIONS:
                    sample = results[name][ref["ticket"]]
                    require(sample["ticket"] == ref["ticket"], "ticket mismatch")
                    stats = counts[name]
                    stats["attempts"] += 1
                    if sample["state"] != "located":
                        stats["abstain" if sample["state"] == "overlength" else "unavailable"] += 1
                        item[name] = None
                        continue
                    require(state == "ready", "unexpected prediction")
                    stats["located"] += 1
                    box = clipped(sample["box"], w, h)
                    a, z = overlap(box, own), overlap(box, foil)
                    stats["correct"] += int(a >= 0.5 and a > z)
                    stats["wrong_target"] += int(z >= 0.5 and z > a)
                    stats["prefers_correct"] += int(a > z)
                    item[name] = a >= 0.5 and a > z
                directions.append(item)
                block_counts["both_hit"] += int(all(item.values()))
                if None not in item.values():
                    block_counts["both_located"] += 1
                    block_counts["same_hit_status"] += int(len(set(item.values())) == 1)
            flags.append((known_failure, directions))
        complete = [r for _, directions in flags for r in directions]
        blocked = any(invalid for invalid, _ in flags)
        for name in REVISIONS:
            counts[name]["all_four"] += int(all(row[name] for row in complete))
        ok = all(all(r.values()) for r in complete)
        if not blocked and ok:
            block_counts["accepted"] += 1
        elif blocked or any(False in item.values() for item in complete):
            block_counts["failed"] += 1
        else:
            block_counts["unresolved"] += 1
        block_counts["both_models_four"] += int(ok)
        block_counts["fully_observed"] += int(all(None not in item.values() for item in complete))
    require(
        sum(block_counts[k] for k in ("accepted", "failed", "unresolved")) == 400, "block count"
    )
    require(
        all(
            s["attempts"] == 1600 and s["located"] + s["unavailable"] + s["abstain"] == 1600
            for s in counts.values()
        ),
        "denominator",
    )
    fields = (
        "attempts",
        "located",
        "unavailable",
        "abstain",
        "correct",
        "wrong_target",
        "prefers_correct",
        "all_four",
    )
    return {
        "models": {k: {f: v[f] for f in fields} for k, v in counts.items()},
        "agreement": {
            k: block_counts[k]
            for k in (
                "both_hit",
                "both_located",
                "same_hit_status",
                "both_models_four",
                "fully_observed",
            )
        },
        "supply": bounds(block_counts["accepted"], block_counts["unresolved"]),
    }


def verify(root, output, input_pin=None):
    sealed = read(root / "blind" / "lock.json")
    require(input_pin, "verification requires a v2 input pin")
    answers, pins = readback(root, input_pin)
    require(sealed == pins, "inconsistent blind lock")
    rows, queue = inputs(root)
    for name in REVISIONS:
        jobs = read(root / "blind" / name / "tasks.json")
        by_id = {item["ticket"]: item for item in jobs}
        for r, (state, pin) in zip(rows, queue, strict=True):
            for t in r["targets"]:
                require(
                    by_id[t["ticket"]]
                    == {
                        "ticket": t["ticket"],
                        "image": r["targets"][0]["ticket"] + ".jpg",
                        "text": t["text"],
                        "sha": pin,
                        "state": state,
                    },
                    "sealed reference and blind queue differ",
                )
    meta = read(root / "private" / "describe.json")
    links = read(root / "private" / "identity.json")
    check_scope(root, input_pin)
    require(not links["duplicates"], "sample-dependent duplicate exclusions invalidate supply inference")
    banned = set(links["duplicates"]) | set(links["historical_matches"])
    require(
        links["checked"] == sum(k == "ready" for k, _ in queue) and links["history_size"] == 3888,
        "missing history",
    )
    report = adjudicate(rows, queue, answers, banned)
    curve = thresholds()
    pilot = report["supply"]
    for record in curve["table"]:
        goal = record["required"]
        record.update(
            confirmed_covers=pilot["conservative_lower"] >= goal,
            optimistic_covers=pilot["optimistic_lower"] >= goal,
        )
    report["description"] = {
        k: meta[k] for k in ("blocks", "photos", "expressions", "small", "deictic")
    }
    report["pixels"] = {
        "retrieved": links["checked"],
        "reference_archive": links["history_size"],
        "exposure_flags": len(banned),
        "full_history": False,
    }
    report["method"] = "automated_proxy_only"
    report["training"] = report["scientific_release"] = report["enrollment"] = False
    report["detectors"] = REVISIONS
    report["weights"] = TENSORS
    report["external_model_calls"] = 0
    output.mkdir(exist_ok=False)
    write(output / "qualification.json", report)
    write(output / "residual.json", curve)
    print("Global lock and aggregate qualification verified.")


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "lock", "verify"))
    p.add_argument("root", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--input-pin")
    a = p.parse_args()
    os.umask(0o077)
    if a.action == "prepare":
        prepare(a.root)
    elif a.action == "lock":
        lock(a.root, a.input_pin)
    else:
        require(a.output is not None, "missing output")
        verify(a.root, a.output, a.input_pin)


if __name__ == "__main__":
    main()
