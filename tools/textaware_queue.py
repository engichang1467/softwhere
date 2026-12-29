"""One bounded, typed work queue for an active Codex session. No shell executor."""

import argparse
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import secrets
import tempfile
import time
from urllib.request import Request, urlopen

REPO = "engichang1467/softwhere"
BRANCH = "codex/textaware-review-contract"
BASE = "f7d60e9ab2071e934c50e1a998d3ace7d34b1ac2"
ROOT = Path(__file__).resolve().parents[1]
RESERVE = 20 * 60
FILES = (
    "textaware/review_contract.py", "tools/refclef_review_tutorial.py",
    "tests/test_refclef_review_tutorial.py", "tools/textaware_queue.py",
    "tests/test_textaware_queue.py", "docs/textaware-refclef-review-tutorial.md",
)

# Order is a review priority. The history at BASE is evidence, never a pending merge.
TASKS = (
    (86, "I01", 20, (), "Run the synthetic CLI twice and the two focused test files. Compare receipts."),
    (73, "I02", 20, (), "Reconcile D1–D4 and public PR status. List missing sign-offs. Never sign for the team."),
    (75, "I03", 30, (), "Check PR #83's 256 synthetic outcomes, option ties and H/R/R4 provenance."),
    (78, "I04", 25, (), "Audit PR #85's 216 synthetic twins and six injected faults. No real photos."),
    (74, "I05", 15, (), "Read PR #84's public results only. Distinguish the 396 receipts from qualification."),
    (77, "I08", 25, (75, 78), "Paper exercise only. Check paired versus half-replay sign symmetry and ties."),
    (79, "I09", 25, (75,), "Toy 60/55 versus 58/53 interaction. Check whole-photo weights and multiplicity."),
)
HOLDS = {
    "issue:74": "Historical replay is paused.",
    "issue:80": "Independent release and four reader bounds outstanding.",
    "issue:76": "Needs Issue #80, disjoint release and shared-layout evidence in both readers.",
    "issue:77": "Fitting needs both gates and separate pilot authorization.",
    "issue:79": "No confirmation without protected data, power and approval.",
    "issue:81": "Requires completed and approved confirmation.",
    "issue:82": "Requires transfer review and a separate scale decision.",
}
FORBIDDEN = ("publish, assign, merge or close", "approve decisions or release data",
             "call a provider, provision, train, resume replay or score a panel")


def require(test, message):
    if not test:
        raise ValueError(message)


def digest(data):
    return sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def sources():
    return digest({name: sha256((ROOT / name).read_bytes()).hexdigest() for name in FILES})


def _get(endpoint):
    url = f"https://api.github.com/repos/{REPO}/{endpoint}"
    with urlopen(Request(url, headers={"User-Agent": "SoftWhere-review"}), timeout=20) as response:
        require(response.url == url and 'rel="next"' not in response.headers.get("Link", ""),
                "redirect or incomplete inventory")
        return json.load(response)


def public_inventory():
    """Only public reads. Do not accept a URL or executable task from GitHub text."""
    items = {}
    for row in _get("issues?state=open&per_page=100"):
        if "pull_request" in row:
            continue
        n = row["number"]
        require(row["state"] == "open" and row["html_url"] == f"https://github.com/{REPO}/issues/{n}",
                "wrong issue source")
        items[f"issue:{n}"] = {"updated": row["updated_at"]}
    for row in _get("pulls?state=open&per_page=100"):
        n = row["number"]
        require(row["state"] == "open" and row["html_url"] == f"https://github.com/{REPO}/pull/{n}",
                "wrong PR source")
        if (row["head"]["repo"] or {}).get("full_name") == REPO:
            items[f"pr:{n}"] = {p + suffix: row[p][field] for p in ("head", "base")
                                for suffix, field in (("", "ref"), ("_sha", "sha"))}
    return dict(repository=REPO, main=_get("branches/main")["commit"]["sha"], items=items)


def validate(snapshot):
    require(snapshot["repository"] == REPO and type(snapshot["items"]) is dict, "wrong project")
    require(re.fullmatch("[0-9a-f]{40}", snapshot["main"]), "invalid main commit")
    seen, matches = set(), []
    for key, meta in snapshot["items"].items():
        match = re.fullmatch(r"(issue|pr):([1-9][0-9]*)", key)
        require(match and match[2] not in seen, "ambiguous ID")
        seen.add(match[2])
        if match[1] == "issue":
            require(set(meta) == {"updated"} and re.fullmatch(
                r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", meta["updated"]), "bad issue timestamp")
        else:
            require(set(meta) == {"head", "base", "head_sha", "base_sha"}, "bad PR metadata")
            for side in ("head", "base"):
                require(isinstance(meta[side], str) and meta[side]
                        and re.fullmatch("[0-9a-f]{40}", meta[side + "_sha"]), "bad branch")
            if meta["head"] == BRANCH:
                matches.append(key)
    require(len(matches) <= 1, "ambiguous tutorial PR")
    return matches[0] if matches else None


def start(now, hours):
    require(type(hours) is int and 1 <= hours <= 10, "choose 1–10 hours")
    return dict(session=secrets.token_hex(16), repository=REPO, start=now, last=now,
                deadline=now + 3600 * hours, records={}, issued=None)


def queue(state, snapshot, now):
    require(state["repository"] == REPO and state["start"] <= state["last"] <= now
            and 0 < state["deadline"] - state["start"] <= 36000, "invalid clock or state")
    tutorial = validate(snapshot)
    items = snapshot["items"]
    prs = {k: v for k, v in items.items() if k.startswith("pr:")}
    work = [(f"issue:{n}", code, minutes, tuple(f"issue:{d}" for d in deps), action)
            for n, code, minutes, deps, action in TASKS]
    if tutorial:
        work.insert(1, (tutorial, "P00", 20, ("issue:86",),
                        "Check the tutorial PR against main, diff, CI and public review. No merge."))
    checked, waiting, candidates = {}, {}, []
    remaining = max(0, state["deadline"] - now)
    previous, active = state["issued"], None
    for key, code, minutes, needs, action in work:
        if key not in items:
            waiting[key] = "missing or closed"
            continue
        meta = items[key]
        if key == tutorial and (meta["base"] != "main" or meta["base_sha"] != snapshot["main"]):
            waiting[key] = "PR base changed"
            continue
        if not all(d in checked for d in needs):
            waiting[key] = "needs " + ", ".join(needs)
            continue
        extra = prs if key == "issue:73" else None
        if key == "issue:86":
            extra = [sources(), items.get(tutorial)]
        version = digest([BASE, snapshot["main"], key, meta, action, extra, [checked[d] for d in needs]])
        records = [r for r in state["records"].get(key, []) if r["version"] == version]
        if records and records[-1]["outcome"] == "checked":
            checked[key] = version
            continue
        if records and (records[-1]["outcome"] == "blocked" or len(records) >= 2):
            waiting[key] = "blocked or retry exhausted"
            continue
        attempt = len(records) + 1
        revision = digest([state["session"], version, attempt])
        kind, number = key.split(":")
        label = ("Issue" if kind == "issue" else "PR") + " #" + number
        task = dict(key=key, label=label, order=code, action=action, minutes=minutes,
                    version=version, revision=revision, attempt=attempt, source=meta)
        if previous and previous["revision"] == revision and remaining:
            active = task
        elif remaining >= minutes * 60 + RESERVE:
            candidates.append(task)
        else:
            waiting[key] = "insufficient time for work and handoff"
    if active:
        candidates.insert(0, active)
    return dict(next=candidates[0] if candidates else None, continuing=bool(active),
                invalidated=previous["key"] if previous and not active else None,
                checked=list(checked), waiting=waiting, deadline=state["deadline"],
                remaining_seconds=remaining, main=snapshot["main"], evidence_base=BASE,
                scientific_holds=HOLDS, forbidden=FORBIDDEN)


def transition(state, snapshot, now, report=None):
    """Return the existing assignment until recorded, stale or expired."""
    result = queue(state, snapshot, now)
    if report is not None:
        key, revision, outcome, content = report
        job = result["next"]
        require(now < state["deadline"] and result["continuing"] and job["key"] == key
                and job["revision"] == revision, "expired or stale assignment")
        require(outcome in {"checked", "blocked", "retry"}, "invalid outcome")
        parts = content.split()
        require(key.encode() in parts and revision.encode() in parts and len(parts) > 2,
                "bind evidence to key and attempt")
        state["records"].setdefault(key, []).append(dict(
            version=job["version"], revision=revision, outcome=outcome, timestamp=now,
            evidence=sha256(content).hexdigest()))
        state["issued"] = None
        result = queue(state, snapshot, now)
    state["last"] = now
    state["issued"] = result["next"]
    return result


def run(args):
    root = Path.cwd() / "personal"
    path = args.state
    require(not root.is_symlink() and path.resolve().parent == root
            and path.suffix == ".json" and not path.is_symlink(), "use personal/<run>.json")
    root.mkdir(mode=0o700, exist_ok=True)
    lock = path.with_suffix(".lock")
    require(not lock.is_symlink(), "invalid lock")
    with lock.open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        snapshot = public_inventory() if args.live else json.loads(args.snapshot.read_text())
        now = int(time.time())
        if args.start:
            require(not path.exists() and not args.record, "cannot overwrite or preload a session")
            state = start(now, args.hours)
            state["live"] = args.live
        else:
            doc = json.loads(path.read_text())
            state = doc["state"]
            require(digest(state) == doc["digest"] and state["live"] == args.live,
                    "ledger changed or wrong mode")
        report = None
        if args.record:
            key, revision, outcome, name = args.record
            note = Path(name)
            require(note.resolve().parent == root and not note.is_symlink() and note.suffix == ".md",
                    "keep evidence inside personal/")
            report = (key, revision, outcome, note.read_bytes())
        result = transition(state, snapshot, now, report)
        with tempfile.NamedTemporaryFile("w", dir=root, delete=False) as tmp:
            pending = Path(tmp.name)
            try:
                json.dump(dict(state=state, digest=digest(state)), tmp, sort_keys=True)
                tmp.flush()
                os.fsync(tmp.fileno())
                os.replace(pending, path)
            finally:
                pending.unlink(missing_ok=True)
        return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--live", action="store_true", help="GET public GitHub metadata only")
    mode.add_argument("--snapshot", type=Path, help="offline metadata for a rehearsal")
    p.add_argument("--start", action="store_true")
    p.add_argument("--hours", type=int, default=10)
    p.add_argument("--state", type=Path, default=Path("personal/textaware-run.json"))
    p.add_argument("--record", nargs=4, metavar=("KEY", "REVISION", "OUTCOME", "NOTE"))
    args = p.parse_args(argv)
    try:
        print(json.dumps(run(args), sort_keys=True, indent=2))
    except (ValueError, OSError, KeyError, TypeError) as exc:
        p.error("held without dispatch: " + str(exc))


if __name__ == "__main__":
    main()
