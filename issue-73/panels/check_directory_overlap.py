"""Screen possible shared file bytes using the public ZIP directory only.

No non-roster image payload is requested. Treat a compressed-file inventory
collision on original byte length and CRC32 as a reason for exclusion.
"""
import hashlib, json, os, sys
from pathlib import Path
from index_train_photos import entries, roster
from stage_training import DIRSHA, SOURCE, permit, guard


def screen(allow, directory):
    keys = set()
    by_id = {}
    for m in directory:
        if m.filename.endswith("/") or m.file_size == 0:
            continue
        fingerprint = (m.file_size, m.CRC)
        if permit(allow, m):
            number = int(Path(m.filename).stem)
            guard(number not in by_id, "Repeated image path")
            by_id[number] = fingerprint
        else:
            keys.add(fingerprint)
    guard(set(by_id) == set(allow), "Roster incomplete")
    return sorted(i for i,k in by_id.items() if k in keys)


def main():
    os.umask(0o077)
    path, directory, out = map(Path,sys.argv[1:])
    guard(hashlib.sha256(path.read_bytes()).hexdigest()==SOURCE,"Wrong roster")
    allow=roster(path)
    raw=directory.read_bytes()
    guard(hashlib.sha256(raw).hexdigest()==DIRSHA,"Wrong archive directory")
    ids=screen(allow,entries(raw))
    data=(json.dumps(ids,separators=(",",":"))+"\n").encode()
    with out.open("xb") as f: f.write(data)
    print("Training IDs matched to other directory entries",len(ids),"receipt",hashlib.sha256(data).hexdigest())


if __name__=="__main__":
    main()
