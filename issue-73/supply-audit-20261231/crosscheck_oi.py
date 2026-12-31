"""Independent direct-key check for the Open Images capacity ceiling. Private training metadata only."""

import json, sys
from pathlib import Path
import duckdb
from tools.supply_provenance import WORDS

src, retired, sup = map(Path, sys.argv[1:])
db = duckdb.connect()
q = db.execute
q("set threads=5")
q("create table vocab(noun varchar)")
db.executemany("insert into vocab values(?)", [(n,) for n in WORDS])
import csv

q("create table lab(lab varchar,frozen boolean)")
with open(src / "names.csv") as g:
    db.executemany("insert into lab values(?,?)", [(k, v.lower() in WORDS) for k, v in csv.reader(g)])
q(
    """create table good as
select ImageID as k, bool_or(frozen) as frozen from (
  select ImageID, LabelName, bool_or(frozen) as frozen
  from read_csv(?,header=true,all_varchar=true,delim=',',strict_mode=false) join lab on LabelName=lab
  group by ImageID, LabelName
  having count(*)=2 and count(distinct MaskPath)=2
   and count(*) filter(where predictedIoU::double between .8 and 1 and length(trim(Clicks))>0
    and boxxmin::double>=0 and boxymin::double>=0 and boxxmax::double<=1 and boxymax::double<=1
    and boxxmax::double-boxxmin::double>=.10 and boxymax::double-boxymin::double>=.10)=2)
group by ImageID""",
    [str(src / "train-labels.csv")],
)
q(
    r"""create table identity as select k,frozen, OriginalMD5 as md,
 regexp_extract(OriginalLandingURL,'flickr\.com/photos/[^/]+/(\d+)',1) as fid,
 lower(regexp_extract(url_decode(AuthorProfileURL),'flickr\.com/[^/]+/([^/]+)',1)) as profile
 from read_csv(?,header=true,all_varchar=true,escape='"',quote='"',delim=',',strict_mode=false,parallel=false) join good on k=ImageID
 where Rotation in ('0','0.0') and License='https://creativecommons.org/licenses/by/2.0/' and Subset='train'
 and OriginalMD5 is not null and AuthorProfileURL is not null and Author is not null""",
    [str(src / "train-meta.csv")],
)
q("create table blocked(fid varchar)")
q("insert into blocked select * from read_json_auto(?)", [str(src / "exclude.json")])
q("create table retired(k varchar, fid varchar, md varchar, profile varchar)")


def account(s):
    from urllib.parse import unquote, urlsplit

    return unquote(urlsplit(s).path).strip("/").split("/")[-1].lower()


db.executemany(
    "insert into retired values (?,?,?,?)",
    [
        (z["key"], z["id"], z["md"], account(z["author"]))
        for part in (src, retired)
        for z in json.loads((part / "frame.json").read_text())["rows"]
    ],
)
q(
    r"""create table other as select OriginalMD5 md,
 regexp_extract(OriginalLandingURL,'flickr\.com/photos/[^/]+/(\d+)',1) as fid,
 lower(regexp_extract(url_decode(AuthorProfileURL),'flickr\.com/[^/]+/([^/]+)',1)) as profile
 from read_json_auto(?)""",
    [str(sup)],
)


def count(tab):
    return q("select count(*),count(*) filter (where frozen) from " + tab).fetchone()


print("technical", count("good"))
print("credits", count("(select * from identity where fid!='' and profile!='')"))
q(
    """create view novel as select * from identity where fid!='' and profile!='' and fid not in (select fid from blocked)"""
)
print("novel", count("novel"))
q(
    """create view unwitnessed as select * from novel where k not in (select k from retired) and md not in (select md from retired) and fid not in (select fid from retired)"""
)
print("distinct", count("unwitnessed"))
q("create view clean as select * from unwitnessed where profile not in (select profile from retired)")
print("owner", count("clean"))
print("ceiling", count("(select profile,bool_or(frozen) frozen from clean group by profile)"))
print(
    "sensitivity",
    count("""(select profile,bool_or(frozen) frozen from clean where profile not in (select profile from other)
   and fid not in (select fid from other) and md not in (select md from other) group by profile)"""),
)
