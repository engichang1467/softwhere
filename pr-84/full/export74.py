"""Write only registered, private-source-free aggregates to the W&B project."""
from pathlib import Path
import hashlib
import json
import logging
import math
import os
import time

BASE=Path(__file__).resolve().parent
REV="23ac2fe92668f21489fb3c3ca9dbc2d50d37d2fd"
PIN="a36abf4ec26b42b312fbf081100994a1fb4f16cb6ea871d30c183802cade001c"
INPUT="6146865125ce91e3a308b6d386e5d6fd1065bc35654a7c4d19f5ea38b93eeaa5"
SMOKE="6c3eed4248060c10dd4859820eb8d4d7c6eaf8819003561fbc3642cd27122643"
TAGS=("42-B","42-D","43-D","43-B")
PROGRESS_ID="sw74livea36abf4e"
RESULT_ID="sw74fulla36abf4e"
NAMESPACE="cataluna84/softwhere"


def guard(value,reason="Unverified input"):
    if not value:
        raise ValueError(reason)


def digest(p):
    guard(not p.is_symlink() and p.is_file())
    with p.open("rb") as inp:
        return hashlib.file_digest(inp,"sha256").hexdigest()


def fp(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def checked_json(p):
    guard(p.is_file() and not p.is_symlink() and p.resolve()==p.absolute())
    return json.loads(p.read_bytes())


def metadata(root):
    reg=checked_json(root/"registration.json")
    guard(fp(reg)==PIN and fp(reg["sources"])==INPUT and reg["smoke_sha256"]==SMOKE and
          reg["fits"]==list(TAGS) and reg["batches"]==[317,323,316,312] and
          len(reg["cells"])==13 and reg["smoke"] is False,"Different frozen protocol")
    return reg


def session():
    from wandb_xprof import private_wandb_session,load_dotenv_files
    load_dotenv_files([Path.home()/"softwhere"/".env"])
    guard(os.getenv("WANDB_API_KEY") and os.getenv("WANDB_PROJECT","softwhere")=="softwhere")
    guard(os.getenv("WANDB_ENTITY") in ("","cataluna84",None))
    for k in ("WANDB_NAME","WANDB_RUN_ID","WANDB_RESUME","WANDB_GROUP","WANDB_TAGS","WANDB_SWEEP_ID"):
        os.environ.pop(k,None)
    for name,suffix in (("WANDB_DIR","records"),("WANDB_CACHE_DIR","cache"),("WANDB_ARTIFACT_DIR","artifacts")):
        folder=BASE/"tracking"/suffix
        folder.mkdir(mode=0o700,exist_ok=True,parents=True)
        os.environ[name]=str(folder)
    os.environ.update(WANDB_SILENT="true",WANDB_MODE="online",WANDB_CONSOLE="off",
                      WANDB__DISABLE_STATS="true",WANDB_DISABLE_GIT="true",WANDB_SAVE_CODE="false",
                      WANDB_DISABLE_CODE="true",WANDB_STATS_INTERVAL="0")
    logging.disable(logging.WARNING)
    return private_wandb_session()


def start(rid,title,kind,resume="never",scope="historical-unc",config=None):
    from wandb_xprof import init_wandb_run
    return init_wandb_run(entity="cataluna84",project="softwhere",device="cpu",job_type=kind,
        run_id=rid,name=title,group="textaware-k72-follow-up",tags=["textaware","frozen","training-paused"],
        mode="online",resume=resume,config=dict(hostname="cloud-metrics",git_branch="audit",
            tested_commit=REV,scope=scope,accelerator="four TPU v6e chips" if scope=="historical-unc" else "none",
            training=False,**(config or {})))


def artifact(run,folder,names,slug,kind,metrics,notes):
    import wandb
    guard(len(names)==len(set(names)) and set(p.name for p in folder.iterdir())==set(names))
    guard(all(Path(n).name==n and not n.startswith(".") and n.endswith((".json",".png",".pdf",".md",".csv"))
              and not (folder/n).is_symlink() and (folder/n).resolve().is_relative_to(BASE/"public")
              for n in names),"Unexpected public filename")
    guard(all(type(v) in (float,int) and math.isfinite(v) for v in metrics.values()))
    checks={n:digest(folder/n) for n in names}
    run.log(metrics)
    run.summary.update(metrics)
    exported=wandb.Artifact(slug,type=kind,metadata={"revision":REV,"scope":notes})
    for n in sorted(names):
        exported.add_file(str(folder/n),name=n)
        if n.endswith(".png"):
            run.log({"figure/"+Path(n).stem:wandb.Image(str(folder/n))})
    obj=run.log_artifact(exported)
    obj.wait()
    return dict(run_id=run.id,artifact=obj.name,files=checks,metrics=metrics)


def equal_metric(actual,expected):
    if type(expected) is int:
        return type(actual) in (int,float) and actual==expected
    return (type(expected) is float and type(actual) in (float,int)
            and math.isfinite(actual) and math.isfinite(expected)
            and math.isclose(actual,expected,rel_tol=1e-7,abs_tol=1e-9))


def readback(receipt,tries=8):
    import wandb
    for i in range(tries):
        try:
            with session():
                api=wandb.Api(timeout=60)
                run=api.run(NAMESPACE+"/"+receipt["run_id"])
                summary=dict(run.summary)
                guard(run.state=="finished" and all(equal_metric(summary.get(k),v) for k,v in receipt["metrics"].items()))
                arts=[a for a in run.logged_artifacts() if a.name==receipt["artifact"]]
                guard(len(arts)==1)
                a=arts[0]
                guard(set(a.manifest.entries)==set(receipt["files"]))
                cache=BASE/"tracking"/("verify-"+run.id)
                p=Path(a.download(root=str(cache),skip_cache=True))
                guard(receipt["files"]=={n:digest(p/n) for n in receipt["files"]})
                return dict(verified=True,run=run.url,artifact=a.url,metrics=len(receipt["metrics"]),
                            files=receipt["files"])
        except Exception as exc:
            print("readback",i+1,type(exc).__name__,flush=True)
            if i+1<tries:
                time.sleep(18)
    raise RuntimeError("Check authenticated readback")
