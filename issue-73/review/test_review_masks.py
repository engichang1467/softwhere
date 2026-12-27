"""Tiny artificial masks only. No reader, roster, or image files."""
import json

import numpy as np
from pycocotools import mask
import pytest

from review_masks import bind


def make():
    refs=[]
    rows=[]
    for i in range(2):
        start=i*3
        image=np.zeros((3,5),dtype=np.uint8,order="F")
        image[0:2,start:start+2]=1
        enc=mask.encode(image)
        enc["counts"]=enc["counts"].decode()
        text=f"target {i}"
        refs.append(dict(text=text,box=[start,0,start+2,2]))
        rows.append(dict(image_id=56,ann_id=i,width=5,height=3,split="train",
                         sentences=[text,text],bbox=[start,0,2,2],segmentation=[enc]))
    t=dict(ticket="1"*64,image="56.jpg",sha256="a"*64,size=[5,3],expressions=refs)
    return t,rows


def test_no_ids_or_roles():
    ticket,rows=make()
    got=bind(ticket,rows[::-1])
    assert set(got)=={"ticket","masks"}
    assert got["ticket"]==ticket["ticket"]
    assert got["masks"]==[r["segmentation"][0] for r in rows]
    assert not any(k in json.dumps(got) for k in ("ann_id","split","image_id","target","study"))
    ticket["expressions"].reverse()
    assert bind(ticket,rows)["masks"]==got["masks"][::-1]


@pytest.mark.parametrize("change",["wrong_tag","wrong_owner","wrong_box","swap","wrong_rle_size",
                                   "wrong_text","duplicate_target","same_id","role","same_box"])
def test_reject(change):
    ticket,rows=make()
    if change=="wrong_tag":
        rows[0]["split"]="other"
    elif change=="wrong_owner":
        rows[1]["image_id"]=50
    elif change=="wrong_box":
        rows[0]["bbox"][2]=1
    elif change=="swap":
        rows[0]["segmentation"]=rows[1]["segmentation"]
    elif change=="wrong_rle_size":
        rows[0]["segmentation"][0]["size"]=[5,3]
    elif change=="wrong_text":
        ticket["expressions"][0]["text"]="unknown"
    elif change=="duplicate_target":
        rows.append(dict(rows[0],ann_id=48))
    elif change=="same_id":
        rows[1]["ann_id"]=0
    elif change=="role":
        ticket["study"]="pilot"
    elif change=="same_box":
        ticket["expressions"][1]["box"]=ticket["expressions"][0]["box"]
    with pytest.raises(ValueError):
        bind(ticket,rows)
