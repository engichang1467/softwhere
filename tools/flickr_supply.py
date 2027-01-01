"""Issue #129. Offline training metadata and supply planning only. Never enroll."""
from collections import Counter, defaultdict
from hashlib import file_digest
from pathlib import Path
from zipfile import ZipFile
from xml.etree import ElementTree as ET
import argparse
import json
import re

from scipy.stats import hypergeom

from textaware.refcoco import Frame
from tools import grounding_source_screen as old
from tools import supply_provenance as identity
from tools.donor_feasibility import Photo, pair_count

REQUIRED = 1600 + 128
RETIRED_PILOT = 200
OMIT = {"a","an","the","this","that","some","these","those","his","her","their","its"}


def cutoff(total, sample=RETIRED_PILOT, demand=REQUIRED, alpha=.05):
    """Invert separate one-sided hypergeometric tails after retiring the sample.

    The unknown total successful count under the residual null is x + demand.
    A lower bound of demand rejects the adjacent null x + demand - 1.
    """
    old.require(all(type(i) is int for i in (total,sample,demand))
                and 1 <= sample < total and 0 < demand and 0 < alpha < .5, "bad design")
    output = dict(total=total,sample=sample,required=demand,remaining=total-sample)
    if total-sample < demand:
        return dict(output,structurally_possible=False,minimum_successes=None,
                    maximum_for_stop=sample)
    lower = next((x for x in range(sample+1)
                  if hypergeom.sf(x-1,total,x+demand-1,sample) <= alpha), None)
    upper = max((x for x in range(sample+1)
                 if hypergeom.cdf(x,total,x+demand,sample) <= alpha),default=-1)
    return dict(output,structurally_possible=True,minimum_successes=lower,
                maximum_for_stop=upper, alpha=alpha)


def sites(box, frame):
    """Count fully unpadded patches with positive overlap, using integer half-open geometry."""
    w,h,dx,dy = frame.layout

    def count(a,b,side,span,offset):
        return sum(offset <= p and p+14 <= offset+span and
                   (p+14-offset)*side > a*span and (p-offset)*side < b*span
                   for p in range(0,518,14))

    x1,y1,x2,y2 = box
    return count(x1,x2,frame.width,w,dx)*count(y1,y2,frame.height,h,dy)


def language_filter(xml, caption, shape, *, thresholds=(0,4,72)):
    """Sensitivity only. At least two lexical words and a single physical box."""
    spans = re.findall(r"\[/EN#(\d+)/[^\s\]]+\s+([^\]]+)\]", caption)
    words = defaultdict(set)
    for key, span in spans:
        words[old.normalized(span)].add(key)
    acceptable = set()
    for label, ids in words.items():
        terms = re.findall(r"[^\W\d_]+",label)
        if len(ids)==1 and len([w for w in terms if w not in OMIT]) >= 2:
            acceptable.update(ids)
    node = ET.fromstring(xml)  # previously checked by entity_record
    boxes,owners,blocked = defaultdict(list),defaultdict(set),{"0"}
    for obj in node.findall("object"):
        for key in obj.findall("name"):
            if (not obj.findall("bndbox")
                    or any(obj.findtext(k,"0")=="1" for k in ("scene","nobndbox"))):
                blocked.add(key.text)
            for b in obj.findall("bndbox"):
                box=old.voc(tuple(int(b.findtext(k)) for k in ("xmin","ymin","xmax","ymax")))
                owners[box].add(key.text)
                boxes[key.text].append(box)
    good = [items[0] for k,items in boxes.items() if k in acceptable and k not in blocked
            and len(items)==1 and len(owners[items[0]])==1 and old.valid(items[0],*shape)]
    counts = [(box,sites(box,Frame(*shape))) for box in good]
    return tuple(old.disjoint_pair([b for b,n in counts if n>=k]) for k in thresholds)


def pinned(path):
    old.require(path.is_file() and not path.is_symlink(), "missing metadata")
    with path.open("rb") as f:
        old.require(file_digest(f,"sha256").hexdigest()==old.PINS[path.name],"changed metadata")


def identities(values, *, url=False):
    # Account for missing provenance independently of raw intersection sizes.
    parsed, missing, invalid = [], 0, 0
    for value in values:
        if value is None or (isinstance(value,str) and not value.strip()):
            missing += 1
            continue
        key = ""
        if url and isinstance(value,str):
            try:
                key = identity.original(value)
            except ValueError:
                pass
        elif not url and str(value).isdigit():
            key = str(int(value))
        if key and int(key)>0:
            parsed.append(key)
        else:
            invalid += 1
    ids = set(parsed)
    return ids, dict(rows=missing+invalid+len(parsed), missing=missing, unresolved=invalid,
                     valid=len(parsed), unique=len(ids), duplicate_rows=len(parsed)-len(ids))


def prior_ids(root, history):
    # The earlier Open Images exclusion index includes every Flickr30k identity.
    # Keep the underlying prior sources separate to avoid excluding this whole source.
    pinned(root/"image_data.json")
    vg = json.loads(old.member(root,"image_data.json","image_data.json"))
    ids, totals = {}, {}
    ids["visual_genome"], totals["visual_genome"] = identities(x.get("flickr_id") for x in vg)
    for name in ("coco","unlabeled"):
        photos = identity.archive(history, name)["images"]
        ids[name], totals[name] = identities((x.get("flickr_url") for x in photos), url=True)
    old.require(all(ids.values()), "no prior IDs")
    return ids, totals


def supply_status(planning, success, unresolved):
    """Sensitivity only. A missing check cannot authorize use or imply ineligibility."""
    old.require(all(type(x) is int and x >= 0 for x in (success, unresolved))
                and success+unresolved<=planning["sample"], "bad counts")
    need = planning["minimum_successes"]
    if need is not None and success >= need:
        return "sufficient_operational_supply"
    if success+unresolved <= planning["maximum_for_stop"]:
        return "insufficient_even_if_resolved"
    return "inconclusive"


def counts(photos):
    groups=Counter(Frame(p.width,p.height).layout for p in photos)
    matched=pair_count(photos, "layout")
    odd=sum(n%2 for n in groups.values())
    old.require(len(photos)==2*matched+odd,"odd remainder mismatch")
    return dict(photos=len(photos),odd=odd,blocks=matched,classes=len(groups))


def audit(root,history):
    for name in ("annotations.zip","train.txt","val.txt","test.txt","UNRELATED_CAPTIONS"):
        pinned(root/name)
    split = old.split_ids(root)
    expected = old.flickr(root,split)
    old.require((expected["train"],expected["caption_excluded"],expected["screened"],
                 expected["usable_metadata"],expected["geometry_blocks"],expected["odd_photos"])
                == (29783,21,29762,16682,8186,310), "baseline drift")
    reject = {s.split()[0] for s in (root/"UNRELATED_CAPTIONS").read_text().splitlines()
              if s.strip() and not s.startswith("#")}
    blocked, totals = prior_ids(root, history)
    both = Counter()
    four, robust = [], []
    usable, residual, stricter = [], [], []
    with ZipFile(root/"annotations.zip") as z:
        for key in sorted(split["train"] - reject):
            xml = z.read(f"Annotations/{key}.xml")
            caption = z.read(f"Sentences/{key}.txt").decode()
            w,h,good = old.entity_record(xml, caption, key)
            if not good or not good[1] or old.support(Frame(w,h).layout)<84:
                continue
            p=Photo(key,w,h)
            usable.append(p)
            reasons={k for k,ids in blocked.items() if str(int(key)) in ids}
            both.update(reasons)
            if reasons:
                continue
            residual.append(p)
            flags = language_filter(xml, caption, (w,h))
            for bucket, flag in zip((stricter, four, robust), flags, strict=True):
                if flag:
                    bucket.append(p)
    result=counts(usable)
    old.require(result["photos"]==16682 and result["blocks"]==8186, "recount mismatch")
    frames=dict(original=result,after_original_ids=counts(residual),lexical_sensitivity=counts(stricter),
                four_sites=counts(four), core_independent=counts(robust))
    return dict(scope="training annotation metadata only",revision=old.FLICKR_REV,
                training_ids=expected["train"],caption_exclusions=expected["caption_excluded"],
                screened=expected["screened"],geometry=expected["disjoint_geometry"],
                identity_counts=totals, id_overlap={k:both[k] for k in blocked},union_excluded=len(usable)-len(residual),
                stages=frames, planning={key:cutoff(v["blocks"]) for key,v in frames.items()},
                images_opened=0,eligible_blocks=0,pilot_drawn=False,training=False,
                masks_verified=False,near_duplicates_checked=False,release=False)


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--metadata",type=Path,required=True)
    p.add_argument("--history",type=Path,required=True)
    args=p.parse_args()
    print(json.dumps(audit(args.metadata,args.history),sort_keys=True, allow_nan=False))


if __name__=="__main__":
    main()
