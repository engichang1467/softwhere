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
PR_CODE = ("head", "base", "head_sha", "base_sha")
PR_STATUS = ("updated", "draft", "same_repo")
TIMESTAMP = r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ"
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


def public_inventory() -> dict:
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
        # Include forks in the status review, never as the tutorial branch.
        items[f"pr:{n}"] = dict(
            head=row["head"]["ref"], head_sha=row["head"]["sha"],
            base=row["base"]["ref"], base_sha=row["base"]["sha"],
            updated=row["updated_at"], draft=row["draft"],
            same_repo=(row["head"]["repo"] or {}).get("full_name") == REPO,
        )
    return dict(repository=REPO, main=_get("branches/main")["commit"]["sha"], items=items)


def validate(snapshot: dict) -> str | None:
    require(snapshot["repository"] == REPO and type(snapshot["items"]) is dict, "wrong project")
    require(re.fullmatch("[0-9a-f]{40}", snapshot["main"]), "invalid main commit")
    seen, matches = set(), []
    for key, meta in snapshot["items"].items():
        match = re.fullmatch(r"(issue|pr):([1-9][0-9]*)", key)
        require(match and match[2] not in seen, "ambiguous ID")
        seen.add(match[2])
        if match[1] == "issue":
            require(set(meta) == {"updated"} and re.fullmatch(TIMESTAMP, meta["updated"]),
                    "bad issue timestamp")
        else:
            # Original offline snapshots carry just the four branch fields.
            if set(meta) != set(PR_CODE):
                require(set(meta) == set(PR_CODE + PR_STATUS)
                        and re.fullmatch(TIMESTAMP, meta["updated"])
                        and type(meta["draft"]) is bool and type(meta["same_repo"]) is bool,
                        "bad PR metadata")
            for side in ("head", "base"):
                require(isinstance(meta[side], str) and meta[side]
                        and re.fullmatch("[0-9a-f]{40}", meta[side + "_sha"]), "bad branch")
            if meta["head"] == BRANCH and meta.get("same_repo", True):
                matches.append(key)
    require(len(matches) <= 1, "ambiguous tutorial PR")
    return matches[0] if matches else None


def start(now: int, hours: int) -> dict:
    require(type(hours) is int and 1 <= hours <= 10, "choose 1–10 hours")
    return dict(session=secrets.token_hex(16), repository=REPO, start=now, last=now,
                deadline=now + 3600 * hours, records={}, issued=None)


def queue(state: dict, snapshot: dict, now: int) -> dict:
    """Observe current eligibility and compute the next bounded assignment."""
    require(state["repository"] == REPO and state["start"] <= state["last"] <= now
            and 0 < state["deadline"] - state["start"] <= 36000, "invalid clock or state")
    tutorial = validate(snapshot)
    items = snapshot["items"]
    # A version identifies inputs for the retry budget. A generation identifies
    # one uninterrupted period with these inputs and all prerequisites met.
    # Legacy ledgers keep their deadline and records. Without an observed
    # generation a historical check cannot establish uninterrupted validity.
    prior = state.get("observed", {})
    serial = state.get("serial", 0)
    observed = {}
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
        extra = items if key == "issue:73" else None
        if key == "issue:86":
            code_refs = {k: items[tutorial][k] for k in PR_CODE} if tutorial else None
            extra = [sources(), tutorial, code_refs]
        version = digest([BASE, snapshot["main"], key, meta, action, extra, [checked[d] for d in needs]])
        if key in prior and prior[key]["version"] == version:
            generation = prior[key]["generation"]
        else:
            serial += 1
            generation = serial
        observed[key] = dict(version=version, generation=generation)
        records = [r for r in state["records"].get(key, []) if r["version"] == version]
        if (records and records[-1].get("generation") == generation
                and records[-1]["outcome"] == "checked"):
            checked[key] = version
            continue
        retries = sum(r["outcome"] == "retry" for r in records)
        if retries >= 2 or any(r["outcome"] == "blocked" for r in records):
            waiting[key] = "blocked or retry exhausted"
            continue
        attempt = retries + 1
        revision = digest([state["session"], version, generation, attempt])
        kind, number = key.split(":")
        label = ("Issue" if kind == "issue" else "PR") + " #" + number
        route = "issues" if kind == "issue" else "pull"
        commit = (items[tutorial]["head_sha"] if tutorial and key in ("issue:86", tutorial)
                  else snapshot["main"])
        task = dict(key=key, label=label, order=code, action=action, minutes=minutes,
                    version=version, generation=generation, revision=revision, attempt=attempt,
                    source=meta, url=f"https://github.com/{REPO}/{route}/{number}", commit=commit)
        if (previous and previous.get("generation") == generation
                and previous["revision"] == revision and remaining):
            active = task
        elif remaining >= minutes * 60 + RESERVE:
            candidates.append(task)
        else:
            waiting[key] = "insufficient time for work and handoff"
    # Missing tasks and tasks that lost a dependency drop out here. On
    # restoration they receive a new generation even if the bytes match.
    state.update(observed=observed, serial=serial)
    if active:
        candidates.insert(0, active)
    return dict(next=candidates[0] if candidates else None, continuing=bool(active),
                invalidated=previous["key"] if previous and not active else None,
                checked=list(checked), waiting=waiting, deadline=state["deadline"],
                remaining_seconds=remaining, main=snapshot["main"], evidence_base=BASE,
                scientific_holds=HOLDS, forbidden=FORBIDDEN)


class ReportError(ValueError):
    """The inventory was valid, but no evidence could be recorded."""


def validate_evidence(job: dict, outcome: str, content: bytes) -> None:
    lines = [line for line in content.decode("utf-8").splitlines() if line.strip()]
    require(lines and lines[0] == f"{job['key']} {job['revision']}",
            "bind evidence to key and attempt on its own line")
    fields = {}
    for line in lines[1:]:
        name, sep, value = line.partition(": ")
        require(sep and name not in fields and value.strip(), "missing or duplicate evidence field")
        fields[name] = value.strip()
    required = {"Source", "Commit", "Action", "Expected", "Observed", "Limitations", "Disposition"}
    require(set(fields) == required, "incomplete or unknown evidence fields")
    require(fields["Source"] == job["url"] and fields["Commit"] == job["commit"]
            and fields["Action"] == job["action"] and fields["Disposition"] == outcome,
            "evidence does not match source, commit, action or disposition")
    for name in ("Expected", "Observed", "Limitations"):
        words = re.findall(r"[^\W_]{2,}", fields[name].casefold())
        require(len(set(words) - {"todo", "tbd", "placeholder"}) >= 2,
                f"describe {name} in the evidence note")


def transition(state: dict, snapshot: dict, now: int,
               report: tuple[str, str, str, bytes] | None = None) -> dict:
    """Return the existing assignment until recorded, stale or expired."""
    result = queue(state, snapshot, now)
    state["last"] = now
    if report is not None:
        key, revision, outcome, content = report
        job = result["next"]
        try:
            require(now < state["deadline"] and result["continuing"] and job["key"] == key
                    and job["revision"] == revision, "expired or stale assignment")
            require(outcome in {"checked", "blocked", "retry"}, "invalid outcome")
            validate_evidence(job, outcome, content)
        except ValueError as exc:
            raise ReportError(str(exc)) from exc
        state["records"].setdefault(key, []).append(dict(
            version=job["version"], generation=job["generation"], revision=revision,
            outcome=outcome, timestamp=now, evidence=sha256(content).hexdigest()))
        state["issued"] = None
        result = queue(state, snapshot, now)
    state["issued"] = result["next"]
    return result


def run(args: argparse.Namespace) -> dict:
    root = Path.cwd() / "personal"
    path = args.state
    require(not root.is_symlink() and path.resolve().parent == root
            and path.suffix == ".json" and not path.is_symlink(), "use personal/<run>.json")
    root.mkdir(mode=0o700, exist_ok=True)
    lock = path.with_suffix(".lock")
    require(not lock.is_symlink(), "invalid lock")
    with lock.open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.start:
            require(not path.exists() and not args.record, "cannot overwrite or preload a session")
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
        snapshot = public_inventory() if args.live else json.loads(args.snapshot.read_text())
        now = int(time.time())
        if args.start:
            state = start(now, args.hours)
            state["live"] = args.live
        # A rejected --record can be the only observation of an intervening
        # source change. Persist it without accepting a note or issuing work.
        error = None
        try:
            result = transition(state, snapshot, now, report)
        except ReportError as exc:
            error = exc
        with tempfile.NamedTemporaryFile("w", dir=root, delete=False) as tmp:
            pending = Path(tmp.name)
            try:
                json.dump(dict(state=state, digest=digest(state)), tmp, sort_keys=True)
                tmp.flush()
                os.fsync(tmp.fileno())
                os.replace(pending, path)
            finally:
                pending.unlink(missing_ok=True)
        if error:
            raise error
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
