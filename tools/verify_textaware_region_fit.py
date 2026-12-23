"""Compare every committed label count with the independent CPU preflight."""
import argparse
import hashlib
import json
from pathlib import Path
import re


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    check(not path.is_symlink() and path.is_file(), "Unsafe receipt")
    return json.loads(path.read_bytes())


def verify(root, tag, stop):
    check(re.fullmatch(r"L[ACX]4[23]", tag) and stop in (1, 32, 64, 96, 128), "Unknown arm or step")
    pre = read(root / "preflight" / "inputs.json")
    check(pre["inputs_sha256"] == "afed0c9de2f5d24429a8396624c7363ed3c15a2dedafd3787eabab3cd04fd6f5",
          "Input receipt changed")
    seed = tag[-2:]
    branch = pre["seeds"][seed]
    expected = branch["supervised_by_update"]
    receipts = root / "receipts"
    result = read(receipts / f"{tag}-{stop}.json")
    pilot = result["pilot"]
    check(pilot["seed"] == int(seed) and pilot["trial"] == tag[:2]
          and pilot["order_sha256"] == branch["order_sha256"]
          and result["updates"] == stop and result["microbatches"] == stop*64, "Initialization or input error")
    fit = root / "fits" / tag
    checkpoint = fit / f"checkpoint_{stop*64}.pt"
    check(not checkpoint.is_symlink() and checkpoint.is_file(), "Unsafe training file")
    with checkpoint.open("rb") as stream:
        check(hashlib.file_digest(stream, "sha256").hexdigest() == result["checkpoint_sha256"],
              "Interrupted checkpoint changed")
    journal = fit / "metrics.jsonl"
    check(not journal.is_symlink() and journal.is_file(), "Unsafe journal")
    rows = journal.read_bytes().splitlines(keepends=True)[:stop]
    check(len(rows) == stop and hashlib.sha256(b"".join(rows)).hexdigest() == result["metrics_sha256"],
          "Altered training history")
    for source in ("caption", "region"):
        key = source + "_answer_tokens"
        match = expected[source][:stop]
        check(len(match) == stop and all(type(v) is int and v > 0 for v in match)
              and sum(match) == result[key] and [json.loads(r)["train/" + key] for r in rows] == match,
              "Wrong label exposure")
    for other in ("LA", "LC", "LX"):
        path = receipts / f"{other}{seed}-{stop}.json"
        if path.exists():
            alt = read(path)
            check(alt["tokens_sha256"] == result["tokens_sha256"]
                  and alt["pilot"]["order_sha256"] == pilot["order_sha256"], "Data drift between trials")
            if other != "LA" and tag[:2] != "LA":
                check(alt["pilot"]["init_sha256"] == pilot["init_sha256"], "Different initializations")
    print(f"Verified {tag} at {stop} updates", result["checkpoint_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--stop", type=int, required=True)
    args = parser.parse_args()
    verify(args.directory, args.tag, args.stop)
