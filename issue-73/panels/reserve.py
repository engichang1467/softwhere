"""Reserve blind, group-disjoint #80 and #76 panels from exclusive training records.

Produces private, non-scoring reservations, never an eligibility receipt. No
reader, selector, model predictions or external images are loaded here.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
import re
import unicodedata
from tools.audit_refclef_training import mask_box

CANONICAL = "dcdc64c273774fd0157442cad4945cb3b6e965a51df064e350e06ae590128828"
EXCLUSIVE = "b3f9e073b6230bbab8312189cb522ad40aa62baaf3cbdf9f3efb7376d2d1da92"
SALT = "softwhere/refclef/73/v1/42"
N80, N76, ALT80, ALT76 = 3200, 256, 400, 32
DOMAIN = "refclef-reservations-v1"
BAD = {"", "none", "nothing", "idk", "idontknow", "nil", "null", "na", "n a",
       "unknown", "no idea", "no clue", "cant see", "i dont know", "skip", "test",
       "it", "that", "this", "them", "these", "those", "the", "one", "here", "there",
       "that one", "this one", "this thing", "that thing", "thing", "object", "everything",
       "he", "she", "him", "her", "they", "you", "what", "where", "yes", "no", "something"}
THIN = {"a", "the", "an", "please"}
SHORT = {"dont": "do not", "cant": "can not", "cannot": "can not", "isnt": "is not",
         "arent": "are not", "wont": "will not", "doesnt": "does not"}


def require(v, msg):
    if not v:
        raise ValueError(msg)


def raw(x):
    return (json.dumps(x, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))+"\n").encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def key(domain, *parts):
    return sha("|".join((SALT,domain,*map(str,parts))).encode())


def normalized(s):
    t = unicodedata.normalize("NFKC",s).casefold().replace("’","").replace("'","")
    words = re.findall(r"[^\W_]+", t, re.UNICODE)
    return " ".join(SHORT.get(w,w) for w in words if w not in THIN)


def valid_sites(w,h):
    # Full 14-pixel patch containment on the actual rounded 518 canvas.
    def axis(value):
        n = max(1, round(value * (518 / max(w,h))))
        delta = (518 - n) // 2
        return sum(delta <= p and p+14 <= delta+n for p in range(0,518,14))
    return axis(w)*axis(h)


def separate(a,b):
    return (a[2]<=b[0] or b[2]<=a[0] or a[3]<=b[1] or b[3]<=a[1])


def pairs(rows, gid, mask=mask_box):
    used = defaultdict(set)
    for r in rows:
        for s in r["sentences"]:
            used[normalized(s)].add(r["ann_id"])
    candidates=[]
    for r in rows:
        w,h = r["width"],r["height"]
        x,y,a,b = r["bbox"]
        rect=(x,y,x+a,y+b)
        if min(a,b)<=0 or min(x,y)<0 or x+a>w or y+b>h or tuple(r["bbox"])!=mask(r):
            continue
        expressions=[]
        for sid,source in zip(r["sent_ids"],r["sentences"],strict=True):
            text=source.strip()
            t=normalized(text)
            if (t in BAD or len(used[t])!=1 or not any(ch.isalpha() for ch in t)
                    or "<image>" in text.casefold() or any(ord(c)<32 for c in text)):
                continue
            expressions.append(dict(ann_id=r["ann_id"],sent_id=sid,text=text,box=list(rect)))
        if expressions:
            best=min(expressions,key=lambda v:key("expression",gid,r["ann_id"],v["sent_id"]))
            candidates.append(best)
    candidates.sort(key=lambda v:key("target",gid,v["ann_id"]))
    for a,b in itertools.combinations(candidates,2):
        if (separate(a["box"],b["box"]) and a["sent_id"]!=b["sent_id"]
                and a["ann_id"]!=b["ann_id"] and normalized(a["text"])!=normalized(b["text"])):
            return [a,b]
    return None


def donors(photos):
    require(len(photos)%2==0, "Need complete donor pairs")
    order=sorted(range(len(photos)),key=lambda j:(
            Fraction(*photos[j]["size"]),key("donor",photos[j]["group_id"])))
    result=[None]*len(photos)
    for a,b in zip(order[::2],order[1::2],strict=True):
        require(photos[a]["group_id"]!=photos[b]["group_id"],"Same donor group")
        result[a],result[b]=b,a
    require(all(i!=j and result[j]==i for i,j in enumerate(result)),"Donors not reciprocal")
    return result


def allocate(pool, n80=N80, n76=N76, a80=ALT80, a76=ALT76):
    require(n80>0 and n76>0 and n80%2==0 and a80%2==0 and min(a80,a76)>=0,"Invalid sizes")
    require(len(pool)>=n80+n76,"Insufficient primary panels")
    for k in ("image_id","group_id","sha256"):
        require(len({r[k] for r in pool})==len(pool),"Repeated ID, component or image")
    ordered=sorted(pool,key=lambda p:(key("allocation",p["group_id"]),p["group_id"]))
    k=n80+n76
    panels={"80":ordered[:n80], "76":ordered[n80:k]}
    if len(ordered)>=k+a80+a76:
        panels.update({"80-alternates":ordered[k:k+a80], "76-alternates":ordered[k+a80:k+a80+a76]})
        k+=a80+a76
    return panels,ordered[k:]


def quality(records):
    n_small=n_both=0
    for r in records:
        small=sum((x["box"][2]-x["box"][0])*(x["box"][3]-x["box"][1])<9216 for x in r["expressions"])
        n_small+=small
        n_both+=int(small==2)
    return {"photos":len(records),"directions":2*len(records),"targets_under_9216":n_small,
            "pairs_both_under_9216":n_both}


def pinned(path,h):
    require(not path.is_symlink() and path.is_file(),"Missing or linked input")
    data=path.read_bytes()
    require(sha(data)==h,"Input digest mismatch")
    return data


def ordered_keys(ids):
    return sha(b"".join(raw([i]) for i in sorted(ids)))


def candidate_pool(args):
    source=pinned(args.canonical,CANONICAL)
    catalog=defaultdict(list)
    for line in source.splitlines():
        r=json.loads(line)
        require(r["split"]=="train","Unapproved split")
        catalog[r["image_id"]].append(r)
    require(ordered_keys(catalog)==EXCLUSIVE and len(catalog)==16783,"Wrong membership")
    guard=json.loads(pinned(args.screen/"summary.json",args.screen_sha256))
    require(guard["schema"]=="refclef-exclusion-v1" and guard["status"]=="screen_only"
            and guard["assigned_bytes_pinned"] and guard["assignment_sha256"]==args.ids_sha256,
            "Unverified duplicate groups")
    assignment=json.loads(pinned(args.ids,args.ids_sha256))
    signatures={a["image_id"]:a["sha256"] for a in assignment}
    require(set(signatures)==set(catalog) and len(signatures)==len(assignment),"Missing training photos")
    graph=json.loads(pinned(args.screen/"groups.json",guard["graph_sha256"]))
    blocked=json.loads(pinned(args.directory_exclusions,args.directory_sha256))
    require(set(blocked)<=catalog.keys() and len(set(blocked))==len(blocked),"Bad archive exclusions")
    blocked=set(blocked)
    tainted={r["group_id"] for r in graph["decisions"] if r["image_id"] in blocked}
    seen=set()
    summary=Counter(directory_conflicts=len(blocked),conflicting_groups=len(tainted))
    pool=[]
    for row in graph["decisions"]:
        i=row["image_id"]
        require(i not in seen and row["sha256"]==signatures[i],"Bad identity")
        seen.add(i)
        label=row["decision"]
        require(label in ("representative","prior_exposure","alias"),"Unknown disposition")
        summary[label]+=1
        if label!="representative": continue
        gid=row["group_id"]
        if gid in tainted:
            summary["groups_screened_out"]+=1
            continue
        records=catalog[i]
        shape=[records[0]["width"],records[0]["height"]]
        require(all([r["width"],r["height"]]==shape for r in records),"Geometry mismatch")
        if valid_sites(*shape)<84:
            summary["insufficient_support"]+=1
            continue
        pair=pairs(records,gid)
        if not pair:
            summary["no_screened_pair"]+=1
            continue
        pool.append(dict(image_id=i,group_id=gid,sha256=signatures[i],size=shape,
                         image=f"{i}.jpg",expressions=pair))
    require(seen==set(signatures),"Incomplete graph")
    return pool,summary


def make(args):
    pool,stats=candidate_pool(args)
    panels,remainder=allocate(pool)
    files={}
    public={"version":DOMAIN,"salt":SALT,"assignment":args.ids_sha256,
            "screen_sha256":args.screen_sha256,"canonical":CANONICAL,"allocation":{},
            "eligible_technical":len(pool),"reserved_remainder":len(remainder),
            "directory_sha256":args.directory_sha256,"filter_counts":dict(stats),"scoring_cleared":False,"training_cleared":False}
    review=[]
    for name,rows in panels.items():
        doc=dict(schema=DOMAIN,study=name,status="reserved_pending_blind_review",
                 readers=["42-B","43-B"],dataset="refclef",source_split="unc/train",photos=rows,
                 assignment_sha256=args.ids_sha256,screen_sha256=args.screen_sha256,scoring_cleared=False)
        if name.startswith("80"):
            doc["donors"]=donors(rows)
        files[name+".json"]=raw(doc)
        public["allocation"][name]=dict(quality(rows),sha256=sha(files[name+".json"]),
            donor_groups=len(rows)//2 if name.startswith("80") else 0,
            membership_sha256=ordered_keys({r["image_id"] for r in rows}))
        for row in rows:
            ticket=key("ticket",row["group_id"])
            review.append((ticket,raw(dict(ticket=ticket,image=row["image"],size=row["size"],
                           sha256=row["sha256"],expressions=[dict(text=x["text"],box=x["box"]) for x in row["expressions"]]))))
    files["blind-review.jsonl"]=b"".join(v for _,v in sorted(review))
    files["remainder.json"]=raw([dict(image_id=r["image_id"],group_id=r["group_id"],sha256=r["sha256"]) for r in remainder])
    public["blind_review_sha256"]=sha(files["blind-review.jsonl"])
    public["remainder_sha256"]=sha(files["remainder.json"])
    files["aggregate.json"]=raw(public)
    return files,public


def main():
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    for k in ("canonical","ids","screen","output","directory-exclusions"):
        p.add_argument("--"+k,type=Path,required=True)
    for k in ("ids-sha256","screen-sha256","directory-sha256"):
        p.add_argument("--"+k,required=True)
    p.add_argument("--verify",action="store_true")
    args=p.parse_args()
    files,report=make(args)
    folder=args.output
    require(not folder.is_symlink() and not any(x.is_symlink() for x in folder.parents),"Unsafe output")
    if args.verify:
        require(set(f.name for f in folder.iterdir())==set(files),"Changed inventory")
        for name,raw_bytes in files.items():
            dest=folder/name
            require(not dest.stat().st_mode & 0o077 and pinned(dest,sha(raw_bytes))==raw_bytes,"Changed file")
    else:
        folder.mkdir(mode=0o700,parents=False,exist_ok=False)
        for name,data in files.items():
            with (folder/name).open("xb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
    print(json.dumps(report,sort_keys=True))
    print("RESERVATION_RECEIPT",sha(files["aggregate.json"]))


if __name__=="__main__":
    main()
