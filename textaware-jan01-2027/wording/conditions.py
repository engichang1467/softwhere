"""Reproduce the follow-up from the root of PR #137. Aggregate-only training annotations."""
import argparse
from collections import defaultdict
from itertools import combinations
import json
from hashlib import sha256
import math
from pathlib import Path
import re
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from tools import flickr_qualification as q
from tools import flickr_supply as f
from tools import grounding_source_screen as prior
from textaware.refcoco import Frame

LABELS = ("fixed", "same_entities", "any_pair")


def options(xml, captions, frame, chosen):
    """Find lexical variants only after tracking every alias, owner and scene flag."""
    boxes, owners, aliases = defaultdict(list), defaultdict(set), defaultdict(set)
    forbidden = {"0"}
    for obj in ET.fromstring(xml).findall("object"):
        for field in obj.findall("name"):
            key = field.text
            if not obj.findall("bndbox") or any(obj.findtext(k, "0") == "1" for k in ("scene", "nobndbox")):
                forbidden.add(key)
            for rect in obj.findall("bndbox"):
                box = prior.voc(tuple(int(rect.findtext(k)) for k in ("xmin","ymin","xmax","ymax")))
                boxes[key].append(box)
                owners[box].add(key)
    for k, text in re.findall(r"\[/EN#(\d+)/[^\s\]]+\s+([^\]]+)\]", captions):
        aliases[prior.normalized(text)].add(k)
    slots = {}
    for label, keys in aliases.items():
        if len(keys) != 1 or sum(x not in f.OMIT for x in re.findall(r"[^\W\d_]+",label)) < 2:
            continue
        key = next(iter(keys))
        if key not in forbidden and len(boxes[key]) == 1:
            b = boxes[key][0]
            if len(owners[b]) == 1 and prior.valid(b,frame.width,frame.height):
                slots[key] = (b, f.sites(b,frame))
    exact = frozenset(a[0] for a in chosen.pair)
    result = []
    for minimum in (0,4):
        eligible = {frozenset((i,j)) for i,j in combinations(slots,2)
                    if min(slots[i][1],slots[j][1]) >= minimum
                    and prior.disjoint_pair([slots[i][0],slots[j][0]])}
        flags = (chosen.lexical and (not minimum or chosen.supported), exact in eligible, bool(eligible))
        prior.require(list(flags)==sorted(flags),"non-nested classification")
        result.append(flags)
    prior.require(all(a>=b for a,b in zip(*result,strict=True)),"non-nested site conditions")
    return result


def exact_cut(n):
    if n <= 200:
        return dict(total=n,structurally_possible=False,minimum_successes=None,maximum_for_stop=None)
    s=f.cutoff(n)
    if s["structurally_possible"]:
        for x in range(201):
            # Independent integer upper and lower tails at the corresponding null boundaries.
            for k, tail, expect in (
                (1727+x,range(x,201),s["minimum_successes"] is not None and x>=s["minimum_successes"]),
                (1728+x,range(x+1),x<=s["maximum_for_stop"])):
                ways=sum(math.comb(k,j)*math.comb(n-k,200-j) for j in tail)
                prior.require((20*ways<=math.comb(n,200))==expect,"tail mismatch")
    return s


def run(root, history, original):
    reference = json.loads(original.read_text())
    prior.require(sha256(original.read_bytes()).hexdigest()==
                  "79f1a8d01698e67fb6221aff0a0adf65cbce6d3e2c88c033e3d90d2e4df3495f","wrong baseline")
    for name in ("annotations.zip","train.txt","val.txt","test.txt","UNRELATED_CAPTIONS"):
        f.pinned(root/name)
    split=prior.split_ids(root)
    edges=q.split_edges(split)
    blocked={q.original(x.split()[0]) for x in (root/"UNRELATED_CAPTIONS").read_text().splitlines()
             if x.strip() and not x.startswith("#")}
    blocked.update(set.union(*f.prior_ids(root,history)[0].values()))
    signatures,excluded,photos,criteria={},set(),{},{}
    with ZipFile(root/"annotations.zip") as z:
        for key in sorted(split["train"]):
            text=z.read(f"Sentences/{key}.txt").decode()
            signatures[key],_,integrity=q.bundle(text)
            if not integrity or q.original(key) in blocked:
                excluded.add(key)
                continue
            xml=z.read(f"Annotations/{key}.xml")
            w,h,pair=prior.entity_record(xml,text,key)
            frame=Frame(w,h)
            if not pair or not pair[1] or prior.support(frame.layout)<84:
                continue
            photo=q.Photo(key,frame.layout,signatures[key],*q.phrases(xml,text,(w,h),key))
            photos[key]=photo
            criteria[key]=options(xml,text,frame,photo)
    keep,_=q.unique_components(signatures,excluded,edges,candidates=set(photos))
    ordered=sorted((photos[k] for k in keep),key=lambda p:q.stamp("reserve",p.key))
    audit={}
    for rate in (0,10,20):
        original_plan=q.scenario(ordered,rate)
        prior.require(original_plan==reference["planning"][str(rate)],"role commitment drift")
        pool=ordered[original_plan["reserved"]:]
        for i,group in enumerate(("lexical","four_sites")):
            counts={}
            for j,label in enumerate(LABELS):
                picked=[p for p in pool if criteria[p.key][i][j]]
                matches, odd=q.blocks(picked)
                counts[label]=dict(photos=len(picked),odd=odd,blocks=len(matches),test=exact_cut(len(matches)))
            audit[f"{group}_{rate}"]=counts
    for key,expected in (("lexical_0",(1966,4811)),("four_sites_0",(1962,4807))):
        prior.require(tuple(audit[key][name]["blocks"] for name in ("fixed","any_pair"))==expected,
                      "historical check failed")
    return dict(rows=audit,registration="8277060288",released=0,photos_opened=0,role_assignments=0)


if __name__=="__main__":
    parser=argparse.ArgumentParser(allow_abbrev=False)
    for n in ("metadata","history","baseline"):
        parser.add_argument("--"+n,type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(run(args.metadata,args.history,args.baseline),sort_keys=True,allow_nan=False))
