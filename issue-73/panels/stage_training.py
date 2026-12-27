"""Stage only authenticated UNC training JPEGs. Do not use a full-archive extraction."""
import argparse, concurrent.futures, hashlib, os, time, io, json, zipfile, zlib, struct, threading
from pathlib import Path
from PIL import Image
import requests
from index_train_photos import entries, guard, roster, IMAGE, SIZE, block

DIRSHA="9c7b8c3a1be40d0b47e898192743f535e1bc4c58f2bfd9e9f42052a5c7a9e1a1"
SOURCE="dcdc64c273774fd0157442cad4945cb3b6e965a51df064e350e06ae590128828"
rate=threading.Lock()
wait_to=[0.0]
local=threading.local()


def permit(allowed, m):
    p=Path(m.filename)
    if not (p.suffix==".jpg" and p.stem.isdecimal() and int(p.stem) in allowed):
        return False
    suffix=allowed[int(p.stem)][0]
    return (m.filename.endswith("/"+suffix) or m.filename==suffix)


def requests_for(objects,allowed):
    rows=[]; ids=set()
    for m in objects:
        if not permit(allowed,m):
            continue
        i=int(Path(m.filename).stem)
        guard(i not in ids and 0<m.file_size<16*1024**2 and m.flag_bits==0
              and m.compress_type==8, "Invalid training image entry")
        ids.add(i)
        if (not rows or m.header_offset!=rows[-1][-1].next_offset or
                m.next_offset-rows[-1][0].header_offset>8*1024**2):
            rows.append([])
        rows[-1].append(m)
    guard(ids==set(allowed),"Incomplete training coverage")
    return rows


def unpack(m,compressed):
    bits=struct.unpack_from("<4s5H3I2H",compressed,0)
    guard(bits[0]==b"PK\x03\x04" and bits[2:4]==(0,8) and
          bits[6:9]==(m.CRC,m.compress_size,m.file_size),"Untrusted local header")
    n,e=bits[9:]
    guard(compressed[30:30+n].decode("ascii")==m.filename and
          len(compressed)==30+n+e+m.compress_size,"Distinct archive entry or trailing content")
    stream=zlib.decompressobj(-15)
    buf=stream.decompress(compressed[30+n+e:],m.file_size+1)
    guard(stream.eof and not stream.unused_data and len(buf)==m.file_size and
          zlib.crc32(buf)==m.CRC,"Bad CRC")
    return buf


def get_part(lo,hi):
    if not hasattr(local,"client"):
        local.client=requests.Session()
    for attempt in range(6):
        with rate:
            sleep_for=max(wait_to[0]-time.monotonic(),0)
            if sleep_for:time.sleep(sleep_for)
            wait_to[0]=time.monotonic()+0.15
        try:
            return block(local.client,IMAGE,lo,hi)
        except Exception as e:
            if attempt==5: raise RuntimeError("Exhausted range retries") from None
            if "429" in str(e):
                with rate: wait_to[0]=time.monotonic()+310
            else: time.sleep(2**attempt)


def stage(group, dest, allowed):
    requested=sum((m.next_offset-m.header_offset) for m in group)
    lo=group[0].header_offset; hi=group[-1].next_offset
    guard(hi-lo==requested and all(permit(allowed,m) for m in group),"Nontraining byte gap")
    data=None
    out=[]
    for m in group:
        i=int(Path(m.filename).stem)
        file=dest/f"{i}.jpg"
        guard(not file.is_symlink(),"Unexpected symlink")
        if file.exists():
            buf=file.read_bytes()
            guard(len(buf)==m.file_size and zlib.crc32(buf)==m.CRC,"Corrupt staged JPEG")
        else:
            if data is None: data=get_part(lo,hi)
            buf=unpack(m,data[m.header_offset-lo:m.next_offset-lo])
        with Image.open(io.BytesIO(buf)) as im:
            guard(im.format=="JPEG" and im.size==tuple(allowed[i][1:]),"Image dimensions differ")
            im.load()
        if not file.exists():
            pending=file.with_suffix(".pending")
            pending.write_bytes(buf)
            pending.replace(file)
        out.append(dict(image_id=i,sha256=hashlib.sha256(buf).hexdigest()))
    return out


def main():
    os.umask(0o077)
    a=argparse.ArgumentParser()
    a.add_argument("--canonical",type=Path,required=True)
    a.add_argument("--index",type=Path,required=True)
    a.add_argument("--output",type=Path,required=True)
    a.add_argument("--workers",type=int,default=5,choices=range(1,9))
    args=a.parse_args()
    guard(hashlib.sha256(args.canonical.read_bytes()).hexdigest()==SOURCE,"Wrong training projection")
    allow=roster(args.canonical)
    idx=args.index.read_bytes()
    guard(hashlib.sha256(idx).hexdigest()==DIRSHA,"Source index mismatch")
    groups=requests_for(entries(idx),allow)
    dest=args.output/"jpeg"
    dest.mkdir(mode=0o700,parents=True,exist_ok=True)
    guard(not dest.is_symlink() and not any(p.is_symlink() for p in dest.parents)
          and not dest.stat().st_mode&0o077 and not args.output.stat().st_mode&0o077, "Untrusted folder")
    print("ALLOWLIST",len(allow),"TRAIN_ONLY_RANGES",len(groups),flush=True)
    rows=[];errors=[]
    with concurrent.futures.ThreadPoolExecutor(args.workers) as ex:
        jobs=[ex.submit(stage,g,dest,allow) for g in groups]
        for n,job in enumerate(concurrent.futures.as_completed(jobs),1):
            try: rows.extend(job.result())
            except Exception as e:
                why=type(e).__name__
                if type(e).__name__ in ("Fail","RuntimeError"):why+=" "+str(e)
                errors.append(why)
                if len(errors)<8:print("GROUP_ERROR",why,flush=True)
            if n%100==0 or n==len(groups):print("PROGRESS",n,len(rows),len(errors),flush=True)
    guard(not errors and len(rows)==len(allow),"Incomplete staging")
    payload=(json.dumps(sorted(rows,key=lambda x:x["image_id"]),sort_keys=True,separators=(",",":"))+"\n").encode()
    file=args.output/"assignment.json"
    guard(not file.exists() or file.read_bytes()==payload, "Assignment drift")
    if not file.exists():file.write_bytes(payload)
    print("VERIFIED",len(rows),"JPEG hashes",len(set(r["sha256"] for r in rows)),
          "assignment",hashlib.sha256(payload).hexdigest(),flush=True)

if __name__=="__main__":
    main()
