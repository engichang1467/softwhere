"""Training-only archive reads with explicit ranges. No extraction of other members."""
import os, io, sys, struct, hashlib, json, time, binascii, zipfile, pathlib, threading
from pathlib import Path
from collections import Counter
import requests
IMAGE='https://huggingface.co/datasets/JPShi/Refclef/resolve/abd1f982987af77766cb08319f64ba51186ce391/saiapr_tc-12.zip'
ALT='https://huggingface.co/datasets/cxz0416/saiapr_tc/resolve/6b5cf93f3fb371d6f5ff44b53940a84a8b6bd4bb/saiapr_tc-12.zip'
PUBLISHER='https://web.archive.org/web/20220413012842id_/http://bvisionweb1.cs.unc.edu/licheng/referit/data/images/saiapr_tc-12.zip'
SIZE=2751748544
EXPECTED_ID="b3f9e073b6230bbab8312189cb522ad40aa62baaf3cbdf9f3efb7376d2d1da92"
class Fail(Exception): pass
def guard(ok,reason):
    if not ok: raise Fail(reason)

def block(session,src,lo,hi):
    guard(0<=lo<hi<=SIZE and hi-lo<24*2**20,'unsafe range')
    with session.get(src,headers={'Range':f'bytes={lo}-{hi-1}','Accept-Encoding':'identity'},
                     stream=True,timeout=(12,60)) as res:
        guard(res.status_code==206, 'HTTP '+str(res.status_code))
        guard(res.headers['Content-Range']==f'bytes {lo}-{hi-1}/{SIZE}', 'different range')
        b=res.content
        guard(len(b)==hi-lo,'truncated range')
        return b

def central(session,src):
    end=block(session,src,SIZE-22,SIZE)
    sig, _, _, n, total, length, offset, comment=struct.unpack('<4s4H2IH',end)
    guard(sig==b"PK\x05\x06" and n==total and not comment and offset+length==SIZE-98 and total==65535,'zip layout')
    trailer=block(session,src,SIZE-98,SIZE-22)
    guard(trailer.startswith(b"PK\x06\x06") and trailer[56:60]==b"PK\x06\x07","ZIP64 expected")
    guard(struct.unpack_from("<QQ",trailer,40)==(length,offset),"central directory offsets")
    chunk=block(session,src,offset,offset+length)
    return chunk+trailer+end

def entries(data):
    from types import SimpleNamespace
    i=0; members=[]; precede=SIZE-len(data)
    count=struct.unpack_from('<Q',data,len(data)-98+32)[0]
    while i<len(data)-98:
        rec=struct.unpack_from('<4s6H3I5H2I',data,i)
        guard(rec[0]==b'PK\x01\x02','central header')
        namesize,extra,comment=rec[10:13]
        name=data[i+46:i+46+namesize].decode('utf-8' if rec[3]&2048 else 'cp437')
        guard(rec[-1]<precede and max(rec[8:10])<2**32-1,'unexpected capacity')
        members.append(SimpleNamespace(filename=name,header_offset=rec[-1],flag_bits=rec[3],
                                      compress_type=rec[4],CRC=rec[7],compress_size=rec[8],file_size=rec[9]))
        i+=46+namesize+extra+comment
    guard(len(members)==count and i==len(data)-98,'bad central length')
    members.sort(key=lambda e:e.header_offset)
    for i,m in enumerate(members):
        m.next_offset=members[i+1].header_offset if i+1<len(members) else precede
        guard(m.next_offset>=m.header_offset+30+m.compress_size,'overlapping entries')
    return members

def roster(path):
    allow={}
    for l in path.open():
        r=json.loads(l)
        guard(r['split']=='train' and Path(r['image_path']).stem.isdigit() and int(Path(r['image_path']).stem)==r['image_id'],'training-only membership')
        info=(r['image_path'],r['width'],r['height'])
        guard(allow.setdefault(r['image_id'],info)==info,'image alias')
    d=hashlib.sha256(''.join(f'[{i}]\n' for i in sorted(allow)).encode()).hexdigest()
    guard(d==EXPECTED_ID,'unknown roster')
    return allow

def make_index(source,target):
    allow=roster(source)
    src={'primary':IMAGE, 'mirror':ALT, 'publisher':PUBLISHER}
    answers={}
    for key,url in src.items():
        try:
            with requests.Session() as s:
                data=central(s,url)
            sha=hashlib.sha256(data).hexdigest()
            guard(sha=='9c7b8c3a1be40d0b47e898192743f535e1bc4c58f2bfd9e9f42052a5c7a9e1a1','Changed public header')
            members=entries(data)
            covered=[m for m in members if Path(m.filename).stem.isdecimal()
                     and int(Path(m.filename).stem) in allow and m.filename.lower().endswith('.jpg')
                     and m.filename.endswith('/'+allow[int(Path(m.filename).stem)][0])]
            guard(len(covered)==len(allow),'Training image coverage changed')
            print(key,'index digest',sha,'training_matches',len(covered),'type',Counter(m.compress_type for m in covered),'flags',Counter(m.flag_bits for m in covered),flush=True)
            print('relative match',sum(m.filename.endswith('/'+allow[int(Path(m.filename).stem)][0]) or m.filename==allow[int(Path(m.filename).stem)][0] for m in covered), flush=True)
            if not target.exists(): target.write_bytes(data)
            else: guard(target.read_bytes()==data,'local index mismatch')
            answers[key]=sha
        except Exception as exc:
            print(key,'error',type(exc).__name__,str(exc) if type(exc)==Fail else '',flush=True)
    guard('publisher' in answers and len(answers)>=2 and len(set(answers.values()))==1, 'Require a matching publisher index and mirror')
    (target.with_suffix('.indices.json')).write_text(json.dumps(answers))

if __name__=='__main__':
    make_index(Path(sys.argv[1]),Path(sys.argv[2]))
