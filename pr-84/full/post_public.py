"""Upload and verify a final public numeric or figure package for one diagnostic."""
import sys
import json
from pathlib import Path
import os
from export74 import BASE, PIN, TAGS, digest, guard, checked_json, readback, artifact, session, start


def publish(key, rid, title, job, folder, names, slug, kind, metrics, scope, note, config):
    guard(key.isalnum())
    receipt=BASE/("upload-"+key+".json")
    if receipt.exists():
        saved=checked_json(receipt)
        guard(saved["run_id"]==rid and saved["metrics"]==metrics)
        guard(set(saved["files"])==set(names) and all(saved["files"][k]==digest(folder/k) for k in names))
    else:
        with session(),start(rid,title,job,scope=scope,config=config) as run:
            saved=artifact(run,folder,names,slug,kind,metrics,note)
        with receipt.open("x") as f:
            json.dump(saved,f,allow_nan=False,sort_keys=True)
    match=readback(saved,tries=12)
    p=BASE/("readback-"+key+".json")
    if p.exists():
        guard(match==checked_json(p))
    else:
        with p.open("x") as f:
            json.dump(match,f,allow_nan=False,sort_keys=True)
    print("READBACK_OK",match["run"],match["artifact"],match["metrics"],len(match["files"]),flush=True)


def blind():
    folder=BASE/"public"/"readiness"
    counts=checked_json(folder/"counts.json")
    guard(digest(folder/"counts.json")=="2a147439c846c2412ad275a1ccaaed6c1200c33a060291df4d495b2178fc9336")
    guard(not any(counts[k] for k in ("human_complete","training_authorized","any_scoring_authorized")))
    plan=checked_json(folder/"scenarios.json")
    guard(not plan["design_approved"] and plan["observations"]==0)
    metrics={"checks/tickets":counts["mixed_tickets"],"checks/masks":counts["descriptions"],
             "wording/distinct_classifications":counts["exact"]["different"],
             "wording/agreements":counts["exact"]["same"],
             "wording/affected_pairs":counts["pairs_with_disagreement"],
             "wording/fine_agreement_count":counts["fine"]["same"],
             "wording/location_agreement_count":counts["coarse"]["same"],
             "wording/priority_pairs_rule_a":counts["triage_rule_a"]["priority_pairs"],
             "wording/broad_pairs_rule_a":counts["triage_rule_a"]["broad_pairs"],
             "checks/clearance":0,"checks/optimizer_updates":0,
             "proposed_only/photos_at_1pct":plan["scenarios"][1]["total_audited_photos"]}
    return publish("blind","sw74blind8d4cbb18","RefCLEF · blind instrument and lexical checks",
       "blind-review",folder,["counts.json","scenarios.json"],"textaware-74-blinded-review-checks",
       "reported-aggregates",metrics,"blinded quality checks",
       "Mechanical and lexical checks only. Human judgments and any sampling amendment outstanding.",
       dict(reviewer="automatic_lexical_only",training_cleared=False,scoring_cleared=False))


if __name__=="__main__":
    os.umask(0o077)
    guard(sys.argv[1:]==["blind"])
    blind()
