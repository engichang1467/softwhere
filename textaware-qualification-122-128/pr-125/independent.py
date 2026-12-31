"""Independent area and source tests. Run from the Issue #80 physical probe checkout."""
import json
from pathlib import Path
import sys
import torch
from textaware.reader_factorial import coverage, cross
from textaware.refcoco import Frame
from textaware.refcoco_menu import preview_and_teacher, tensor_sha
from textaware.variance_cells import site_plan, extras, physical
from tools.probe_reader_factorial import patterns, fixture_model

def demand(value):
    if not value:
        raise ValueError("physical control failed")


def raster(frame, box):
    w,h,left,top = frame.layout
    demand((w,h) == (frame.width,frame.height))
    canvas = torch.zeros((518,518),dtype=torch.bool)
    canvas[top+box[1]:top+box[3],left+box[0]:left+box[2]] = True
    good = torch.zeros_like(canvas)
    good[top:top+h,left:left+w] = True
    blocks = lambda a: a.view(37,14,37,14).permute(0,2,1,3).reshape(1369,196)
    return blocks(canvas).sum(-1)*blocks(good).all(-1)


def verify_inputs(audit, expected):
    for key,record in audit.items():
        for part in ("core_sha256","additions_sha256"):
            demand(record[part] == expected[key[0]][part])
        demand(record["prefix_sha256"] == expected[key[1]]["prefix_sha256"])


@torch.inference_mode()
def run(model):
    results = dict(half_patch_excluded=0,partial_target_has_support=0,
                   distinct_positive_media=0,original_versus_random_equal=0,
                   source_checks=0,rejected_hybrids=0)
    for frame in (Frame(518,518),Frame(518,350),Frame(350,518),Frame(518,351)):
        imgs = patterns(frame)
        for i in range(2):
            key = f"artificial-{frame.width}-{frame.height}-{i}"
            a,b = imgs[i],imgs[1-i]
            _,prefix,scores = preview_and_teacher(model,a)
            core,tail = site_plan(scores,frame,key)
            ordered = sorted(core+tail)
            originals = {}
            for name,pixels in (("R",a),("D",b)):
                _,pr,_ = preview_and_teacher(model,pixels)
                net = model.vision_encoder.extractor.model
                dense = net.patch_embed(pixels) + net.pos_embed
                originals[name] = dict(prefix_sha256=tensor_sha(pr),
                    core_sha256=tensor_sha(dense[:,core]),additions_sha256=tensor_sha(dense[:,tail]))
            sites,_,audit = cross(model,a,b,frame,frame,key)
            demand(sites == tuple(ordered))
            verify_inputs(audit,originals)
            results["source_checks"] += len(audit)
            damaged = {k:dict(v) for k,v in audit.items()}
            for k in ("DR","DD"):
                damaged[k]["additions_sha256"] = originals["R"]["additions_sha256"]
            try: verify_inputs(damaged,originals)
            except ValueError: results["rejected_hybrids"]+=1
            else: raise ValueError("mix missed")
            if frame.height == 351:
                for box in ([0,0,19,1],[0,0,19,2]):
                    chosen,_=extras(frame,core,box,key)
                    check=coverage(frame,box,core,chosen)
                    gains=raster(frame,box)
                    demand(check["no_valid_overlap"] == (gains.sum()==0).item())
                    demand(check["useful"] == int((gains[chosen]>0).sum()))
                    if box[3]==1:
                        demand(check["no_valid_overlap"])
                        results["half_patch_excluded"]+=1
                    else:
                        demand(not check["no_valid_overlap"])
                        results["partial_target_has_support"]+=1
                continue
            for box in ([0,0,19,19],[frame.width-19,frame.height-19,frame.width,frame.height]):
                chosen,random = extras(frame,core,box,key)
                results["original_versus_random_equal"]+=int(chosen==random)
                demand(coverage(frame,box,core,chosen)["useful"]==int((raster(frame,box)[chosen]>0).sum()))
            from textaware.refcoco_menu import valid_sites
            pool=sorted(set(valid_sites(frame))-set(core))
            media=[]
            for sid in (pool[len(pool)//4],pool[3*len(pool)//4]):
                y,x=divmod(sid,37)
                dx,dy=frame.layout[2:]
                u=x*14+7-dx
                v=y*14+7-dy
                chosen,_=extras(frame,core,[u-1,v-1,u+1,v+1],key)
                _,receipt=physical(model,a,prefix,sorted(core+chosen),chosen)
                demand(receipt["prefix_sha256"]==originals["R"]["prefix_sha256"])
                demand(receipt["core_sha256"]==originals["R"]["core_sha256"])
                media.append((receipt["additions_sha256"],receipt["media_sha256"]))
            demand(all(x!=y for x,y in zip(*media)))
            results["distinct_positive_media"]+=1
    return results


if __name__ == "__main__":
    print(json.dumps(run(fixture_model(Path(sys.argv[1]))), sort_keys=True))
