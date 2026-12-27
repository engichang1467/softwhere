"""Validate and inspect only UNC training membership. The archive stays in RAM."""
import hashlib,io,requests,zipfile
from pathlib import Path
URL='https://web.archive.org/web/20220413011631id_/https://bvisionweb1.cs.unc.edu/licheng/referit/data/refclef.zip'
MIRROR='https://huggingface.co/datasets/JPShi/Refclef/resolve/abd1f982987af77766cb08319f64ba51186ce391/refclef.zip'
PIN='84dcead92d891e84f048801f61aa674e5f55c31c31961ea6e2013e5afcdd8fe7'
CDX='9458f8976713d53b4b50fe5e69a05f53da07326d'
N=38826957
def archive(url=MIRROR):
    with requests.get(url,stream=True,timeout=(20,60)) as r:
        if r.status_code!=200: raise ValueError(str(r.status_code))
        f=io.BytesIO()
        for chunk in r.iter_content(1024**2):
            if f.tell()+len(chunk)>N: raise ValueError('size exceeds release')
            f.write(chunk)
        if f.tell()!=N or hashlib.sha256(f.getbuffer()).hexdigest()!=PIN:
            raise ValueError('Archive identity mismatch')
        if hashlib.sha1(f.getbuffer()).hexdigest()!=CDX:
            raise ValueError('Archive CDX identity mismatch')
    return zipfile.ZipFile(f)
def approved(z, suffix):
    ans=[v for v in z.infolist() if v.filename=='refclef/'+suffix]
    if suffix not in ('refs(unc).p','instances.json') or len(ans)!=1 or ans[0].file_size>480000000:
        raise ValueError('Incorrect archive structure')
    return z.read(ans[0])

import codecs, json, os, re

MEMBERS = {
    "refs(unc).p": "15963b95f8c66b4049c7910fc5021401c32fc8c5046f33eaa788fcfa89bbacdf",
    "instances.json": "bb76179809cfc0f4d4ca21382aea7fd5000b939ec679770b5d080880c54ef0e3",
}
FIELDS = {s.encode():s for s in ("split","image_id","ann_id","sentences","sent","raw","ref_id","sent_id","category_id","tokens")}


def check(test, msg):
    if not test:
        raise ValueError(msg)


def training_refs(raw, *, exclusion=None):
    """Index primitive protocol-0 containers without unpickling or decoding held-out values.

    String/integer payloads are byte offsets until an enclosing reference has a
    literal training tag. No code execution, external globals or arbitrary reduce.
    """
    def literal(value, word):
        op, a, b = value
        if op==b"V":
            return b-a==len(word) and raw.startswith(word,a)
        return (op==b"S" and b-a==len(word)+2 and raw[a:a+1] in (b"'",b'"')
                and raw[b-1:b]==raw[a:a+1] and raw.startswith(word,a+1))

    def field(value):
        check(type(value) is tuple, "Invalid field name")
        for w, name in FIELDS.items():
            if literal(value, w):
                return name
        return None

    def train_value(offset):
        op,a,b=offset
        data=raw[a:b]
        if op in (b"I", b"L"):
            return int(data.removesuffix(b"L"))
        if op==b"V":
            return data.decode("raw-unicode-escape")
        check(op==b"S" and data[0:1]==data[-1:] and data[0:1] in (b"'",b'"'),"Unsupported training field")
        payload=codecs.escape_decode(data[1:-1])[0]
        try:
            return payload.decode("utf8")
        except UnicodeDecodeError:
            return payload.decode("latin1")

    # Compare opaque split indexes only. Neither the excluded identifiers nor
    # any held-out label is rendered, decoded, or retained outside this scope.
    training=set()
    decoded_training_keys={}
    other=set()
    marker=object()
    memo={}
    stack=[]
    i=0
    while i < len(raw):
        op=raw[i:i+1]
        i+=1
        if op in (b"S",b"V",b"I",b"L",b"F"):
            j=raw.index(b"\n",i)
            stack.append((op,i,j))
            i=j+1
        elif op==b"N":
            stack.append(None)
        elif op in (b"p",b"g"):
            j=raw.index(b"\n",i)
            key=int(raw[i:j])
            if op==b"p":
                memo[key]=stack[-1]
            else:
                stack.append(memo[key])
            i=j+1
        elif op==b"(":
            stack.append(marker)
        elif op in (b"d",b"l"):
            check(stack.pop() is marker,"Nonempty container construction")
            stack.append({} if op==b"d" else [])
        elif op==b"s":
            value=stack.pop()
            key=field(stack.pop())
            if key is not None:
                check(key not in stack[-1],"Duplicate structural field")
                stack[-1][key]=value
        elif op==b"a":
            value=stack.pop()
            if len(stack)!=1:
                stack[-1].append(value)
                continue
            check(isinstance(value,dict) and value.get("split") is not None,"Missing source split")
            code, a, b=value["image_id"]
            check(code in (b"I",b"L"),"Non-numeric image key")
            key=hashlib.sha256(raw[a:b].removesuffix(b"L")).digest()
            if not literal(value["split"], b"train"):
                other.add(key)
                value.clear()
                continue
            training.add(key)
            row={k:train_value(value[k]) for k in ("image_id","ann_id","ref_id")}
            check(all(type(row[k]) is int and row[k]>=0 for k in ("image_id", "ref_id")),
                  "Invalid train photo or reference")
            check((type(row["ann_id"]) is int and row["ann_id"]>=0) or
                  (isinstance(row["ann_id"], str) and re.fullmatch(r"[0-9]+_[0-9]+",row["ann_id"])),
                  "Invalid train annotation")
            row["sentences"]=[{k:train_value(s[k]) for k in ("sent_id","sent","raw") if k in s}
                              for s in value["sentences"]]
            check(row["sentences"] and all("sent" in s for s in row["sentences"]), "Empty training target")
            check(key not in decoded_training_keys or decoded_training_keys[key]==row["image_id"],"Train ID mismatch")
            decoded_training_keys[key]=row["image_id"]
            yield row
            value.clear()
        elif op==b".":
            if exclusion is None:
                check(training.isdisjoint(other),"Image key crosses split boundary")
            else:
                exclusion.update(decoded_training_keys[k] for k in training & other)
            check(len(stack)==1 and stack[0]==[] and i==len(raw),"Unverified reference boundary")
            return
        else:
            raise ValueError("Unsupported pickle opcode "+op.hex())
    raise ValueError("Missing end marker")


TOKEN = re.compile(rb'"(?:\\.|[^"\\])*"|[{}\[\]]')
ID = re.compile(rb'(?<!\\)"id"\s*:\s*(?:(\d+)|"([0-9]+_[0-9]+)")')


def training_items(raw, section, wanted):
    """Only parse the JSON bodies of whitelisted training IDs."""
    start=raw.index(b"[",raw.index(b'"'+section.encode()+b'"'))
    s=None
    depth=0
    selected={}
    for m in TOKEN.finditer(raw,start):
        op=raw[m.start():m.start()+1]
        if op==b'"':
            continue
        if op in (b"{",b"["):
            if depth==1:
                check(op==b"{","Expected section row")
                s=m.start()
            depth+=1
        else:
            depth-=1
            if depth==1:
                check(op==b"}" and s is not None,"Unexpected JSON section")
                k=ID.search(raw,s,m.end())
                check(k is not None, "Missing numeric key")
                key=int(k[1]) if k[1] is not None else k[2].decode("ascii")
                if key in wanted:
                    check(key not in selected,"Duplicate matching ID")
                    selected[key]=json.loads(raw[s:m.end()])
                    check(selected[key]["id"]==key,"Inconsistent source ID")
                s=None
            if depth==0:
                break
    check(set(selected)==wanted,"Training membership missing records")
    return selected


def project(z, *, exclusion=None):
    refs=approved(z,"refs(unc).p")
    check(hashlib.sha256(refs).hexdigest()==MEMBERS["refs(unc).p"],"Wrong UNC member")
    rr=list(training_refs(refs,exclusion=exclusion))
    del refs
    check(len({r["ref_id"] for r in rr})==len(rr),"Duplicate reference")
    check(len({s["sent_id"] for r in rr for s in r["sentences"]})==
          sum(len(r["sentences"]) for r in rr),"Repeated training sentence key")
    raw=approved(z,"instances.json")
    check(hashlib.sha256(raw).hexdigest()==MEMBERS["instances.json"],"Wrong instance source")
    images=training_items(raw,"images",{r["image_id"] for r in rr})
    anns=training_items(raw,"annotations",{r["ann_id"] for r in rr})
    del raw
    rows=[]
    for r in rr:
        im=images[r["image_id"]]
        ann=anns[r["ann_id"]]
        check(ann["image_id"]==r["image_id"],"Wrong training owner")
        path=im["file_name"]
        check(Path(path).stem.isdigit() and int(Path(path).stem)==im["id"],"Wrong photo filename")
        rows.append(dict(image_id=im["id"], image_path=path, ref_id=r["ref_id"],ann_id=r["ann_id"],
                         width=im["width"],height=im["height"],split="train",bbox=ann["bbox"],
                         category_id=ann["category_id"],segmentation=ann["segmentation"],
                         sentences=[s["sent"] for s in r["sentences"]],
                         raw_sentences=[s.get("raw") for s in r["sentences"]],
                         sent_ids=[s["sent_id"] for s in r["sentences"]]))
    return rows


def main():
    import argparse
    from tools.commit_refclef_training import commitment, FILE_PIN
    a=argparse.ArgumentParser()
    a.add_argument("--output",type=Path,required=True)
    a.add_argument("--candidate",type=Path,required=True)
    a.add_argument("--expected",type=Path,required=True)
    a.add_argument("--publisher",action="store_true")
    args=a.parse_args()
    os.umask(0o077)
    data=args.candidate.read_bytes()
    check(hashlib.sha256(data).hexdigest()==FILE_PIN,"Incorrect training projection")
    registered=args.expected.read_bytes()
    check(hashlib.sha256(registered).hexdigest()=="55fe345fd53cd65397ef6a80a7e9019af60188e95ff39d351d8eaeea120b78ae","Incorrect prior commitment")
    candidate=json.loads(data)
    pin=commitment(candidate)
    check(pin==json.loads(registered),"Candidate drift")
    exclusion=set()
    with archive(URL if args.publisher else MIRROR) as z:
        rows=project(z,exclusion=exclusion)
    got=commitment(rows)
    print("Canonical training digests",json.dumps(got,sort_keys=True))
    print("canonical segmentation types",sorted(set(type(r["segmentation"]).__name__ for r in rows)))
    matched={k:pin[k]==got[k] for k in ("images","boxes","expressions")}
    print("Match by release field",matched)
    if all(all(s is not None for s in r["raw_sentences"]) for r in rows):
        raw=commitment([dict(r,sentences=r["raw_sentences"]) for r in rows])
        print("Raw-wording sensitivity only",raw["expressions"]==pin["expressions"])
    check(all(matched.values()), "Membership disagreement; no training projection written")
    clean=[r for r in rows if r["image_id"] not in exclusion]
    check(clean and not any(r["image_id"] in exclusion for r in clean), "Unsafe train ID")
    cleaned=commitment(clean)
    print("Conflicting training keys quarantined",len(exclusion),"retained training only",json.dumps(cleaned,sort_keys=True))
    output=args.output
    output.mkdir(mode=0o700,parents=False,exist_ok=False)
    with (output/"unc-training.jsonl").open("x") as f:
        for row in sorted(clean,key=lambda r:(r["image_id"],r["ref_id"])):
            print(json.dumps(row,ensure_ascii=False,sort_keys=True,separators=(",",":")),file=f)
    r=dict(release_sha256=PIN,publisher_cdx_sha1=CDX,canonical=got,candidate=pin,matches=matched,
           training_only=True,train_keys_quarantined=len(exclusion),exclusive_training=cleaned,scoring_cleared=False)
    (output/"receipt.json").write_text(json.dumps(r,sort_keys=True,indent=2)+"\n")



if __name__=="__main__":
    main()
