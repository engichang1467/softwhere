"""Masked agreement audit of two fixed lexical outputs. Never adjudicates.

Run with --a and --b supplying the two private training-only label files in
digest order. This pre-rating step writes one aggregate only. No ticket-level
disagreement list is constructed or written.
No photo, reference text, roster, donor or prediction inputs are required.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
import sys


PINS = ("8bab99f8744238eef1b04ef0d8611b899cd509404f38b2000ba670c71a56dcfb",
        "8d6d5e3984e1d8a3c805d5ab6ea6937714155d3ea861684270ca1ce6dad40ea6")
N_TICKETS = 3888
MAX_BYTES = 4 * 1024 * 1024
CLASSES = ("neither", "fine_only", "coarse_only", "both")
CUES = ("fine_attribute", "coarse_location")
NOMINAL = "four_classes"
SUMMARY = "agreement.json"


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def _object(fields):
    record = dict(fields)
    require(len(fields) == len(record), "Duplicate JSON field")
    return record


def _number(_):
    raise ValueError("Nonfinite label metadata")


def _parse(blob, nested, n):
    """Validate ordinals rather than trusting the ordering in either export."""
    lines = blob.splitlines()
    require(len(lines) == n * (1 if nested else 2), "Wrong row count")
    labels = {}
    for line in lines:
        row = json.loads(line.decode("utf8"), object_pairs_hook=_object, parse_constant=_number)
        require(isinstance(row, dict), "Expected record")
        ticket = row.get("ticket")
        require(type(ticket) is str and re.fullmatch(r"[0-9a-f]{64}", ticket), "Bad opaque ticket")
        if nested:
            require(row.get("human_reviewed") is False, "Unexpected review state")
            targets = row.get("targets")
            require(type(targets) is list and len(targets) == 2, "Expected two targets")
        else:
            targets = (row,)
        for target in targets:
            require(isinstance(target, dict), "Invalid target")
            ordinal = target.get("ordinal")
            require(type(ordinal) is int and ordinal in (0, 1), "Invalid ordinal")
            key = (ticket, ordinal)
            require(key not in labels, "Duplicate target")
            fine, coarse = (target.get(name) for name in CUES)
            require(type(fine) is bool and type(coarse) is bool, "Non-boolean cue")
            label = int(fine) + 2 * int(coarse)
            if nested or "cue_class" in target:
                require(target.get("cue_class") == CLASSES[label], "Inconsistent lexical class")
            labels[key] = label
    counts = Counter(ticket for ticket, _ in labels)
    require(len(counts) == n and all(v == 2 for v in counts.values()), "Incomplete pair coverage")
    return labels


def agreement(table, levels):
    """Unweighted Cohen kappa. Compute numerator and denominator as integer counts."""
    n = sum(map(sum, table))
    require(n > 0, "Empty comparison")
    a = list(map(sum, table))
    b = list(map(sum, zip(*table, strict=True)))
    same = sum(table[i][i] for i in range(len(table)))
    cross = sum(x*y for x, y in zip(a, b, strict=True))
    denom = n*n - cross
    return dict(levels=list(levels), table=table, rows_a=a, columns_b=b, targets=n,
                agree=same, disagree=n-same, observed_agreement=same/n, chance_agreement=cross/(n*n),
                cohen_kappa=(same*n-cross)/denom if denom else None)


def compare(a, b, n=N_TICKETS):
    """Read lexical JSONL bytes and return aggregate counts only."""
    require(type(n) is int and n > 0, "Invalid expected count")
    left = _parse(a, True, n)
    right = _parse(b, False, n)
    require(left.keys() == right.keys(), "Ticket or ordinal mismatch")
    tables = {NOMINAL: [[0]*4 for _ in range(4)]}
    tables.update({cue: [[0]*2 for _ in range(2)] for cue in CUES})
    histograms = {name: [0, 0, 0] for name in tables}
    tickets = sorted({key[0] for key in left})
    for ticket in tickets:
        different = Counter()
        for ordinal in (0, 1):
            x, y = left[ticket, ordinal], right[ticket, ordinal]
            tables[NOMINAL][x][y] += 1
            for bit, cue in enumerate(CUES):
                i, j = (x >> bit) & 1, (y >> bit) & 1
                tables[cue][i][j] += 1
                if i != j:
                    different[cue] += 1
            if x != y:
                different[NOMINAL] += 1
        for key in tables:
            histograms[key][different[key]] += 1

    results = {}
    for name, table in tables.items():
        metrics = agreement(table, CLASSES if name == NOMINAL else ("absent", "present"))
        zero, one, two = histograms[name]
        require(zero+one+two == n and one+2*two == metrics["disagree"]
                and metrics["targets"] == 2*n, "Inconsistent pair totals")
        metrics["pairs_by_disagreeing_targets"] = {"zero": zero, "one": one, "two": two}
        results[name] = metrics
    summary = dict(schema="lexical-agreement-v1", pairs=n, targets=2*n, aligned=True, metrics=results,
                   scope="Descriptive comparison of automated lexical cues only. No human verdict.",
                   unit="One equally weighted target. Two targets within each ticket can be dependent.",
                   direction="Rows A, columns B in digest order. Neither is a reference standard.",
                   statistic="Unweighted Cohen kappa for each cue and the nominal four-way class. "
                             "Null when the expected agreement equals one.",
                   access="Pre-rating aggregates only. No ticket-level output.")
    return summary


def pinned(path, expected):
    require(not path.parent.is_symlink() and not path.is_symlink(), "Linked label input")
    s = path.stat()
    require(stat.S_ISREG(s.st_mode) and s.st_uid == os.geteuid() and not s.st_mode & 0o077
            and 0 < s.st_size <= MAX_BYTES, "Expected private bounded input")
    with path.open("rb") as stream:
        blob = stream.read(MAX_BYTES+1)
    require(sha256(blob).hexdigest() == expected, "Label digest mismatch")
    return blob


def encode(obj):
    return (json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":"))+"\n").encode()


def run(a, b):
    root = Path(__file__).resolve().parent
    require(root == Path.cwd() and root.stat().st_uid == os.geteuid() and not root.stat().st_mode & 0o077,
            "Run inside the private comparison directory")
    path = root / SUMMARY
    require(not path.is_symlink() and not path.exists(), "Fresh output required")
    # Verify both inputs before parsing either. Never include a file path in the receipt.
    blobs = [pinned(path, h) for path, h in zip((a, b), PINS, strict=True)]
    summary = compare(*blobs)
    summary["input_sha256"] = dict(zip(("A", "B"), PINS, strict=True))
    aggregate = encode(summary)
    with path.open("xb") as stream:
        stream.write(aggregate)
        stream.flush()
        os.fsync(stream.fileno())
    require(stat.S_IMODE(path.stat().st_mode) == 0o600 and path.read_bytes() == aggregate, "Readback failed")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--a", required=True, type=Path)
    parser.add_argument("--b", required=True, type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    try:
        result = run(args.a, args.b)
    except (ValueError, TypeError, KeyError, OSError, OverflowError, RecursionError):
        sys.exit("Comparison stopped. Invalid pins, labels, coverage, permissions or output.")
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
