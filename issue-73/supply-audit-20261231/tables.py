"""Rebuild tables from aggregate counts only."""

import csv, json
from pathlib import Path

base = Path(__file__).resolve().parent
h = json.loads((base / "supply.json").read_text())


def write(name, field, rows):
    with (base / name).open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(field)
        w.writerows(rows)


def walk(keys, obj):
    if isinstance(obj, dict):
        for name, value in obj.items():
            yield from walk([*keys, name], value)
    elif isinstance(obj, list):
        for idx, value in enumerate(obj):
            yield from walk([*keys, str(idx)], value)
    else:
        assert type(obj) is int and obj >= 0
        yield keys[0], ".".join(keys[1:]), obj


write(
    "supply.csv",
    ["audit", "metric", "count"],
    walk([], {k: v for k, v in h.items() if k != "planning"}),
)
write(
    "recruitment.csv",
    ["yield_fraction", "mean_target_ceiling", "calibration_975", "validation_975", "panel_sum"],
    [
        [
            t["rate"],
            t["expectation"],
            t["calibration"],
            t["validation"],
            t["calibration"] + t["validation"],
        ]
        for t in h["planning"]
    ],
)
sources = [
    [
        "Open Images masks (CSV)",
        "Open Images V7 training labels",
        "https://storage.googleapis.com/openimages/web/download_v7.html",
        "d0c3c35d7209ad792d1d5acaafd490f234778010c7ecbad829d3455fceb4ae34",
    ],
    [
        "Open Images training credits",
        "training metadata",
        "https://storage.googleapis.com/openimages/web/download_v7.html",
        "05f3d68dbbb03728d1a37e51479f4f35c062b871e1a6cae8c4cefbe0e0c80ed0",
    ],
    [
        "Open Images class names",
        "training vocabulary",
        "https://storage.googleapis.com/openimages/web/download_v7.html",
        "2fa47fb1b87e71c90b9fbee2dc1184eb8c59601bb811ea4424b200653cedff8e",
    ],
    [
        "Visual Genome",
        "image_data.json as served (zipped metadata)",
        "https://visualgenome.org/api/v0/api_home.html",
        "b87a94918cb2ff4d952cf1dfeca0b9cf6cd6fd204c2f8704645653be1163681a",
    ],
    [
        "Flickr30k Entities",
        "annotations.zip, filenames only",
        "https://github.com/BryanPlummer/flickr30k_entities",
        "1bdde439e41fa936e31e6d72898f1886d49bb4298f2abcdb50771de4f516b026",
    ],
    [
        "COCO training",
        "annotations/instances_train2017.json",
        "https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip",
        "610fce4944abdeb15354cc765333805529359d12d88f2f711393ca586901d01d",
    ],
    [
        "COCO unlabeled registry",
        "annotations/image_info_unlabeled2017.json",
        "https://s3.amazonaws.com/images.cocodataset.org/annotations/image_info_unlabeled2017.zip",
        "659476821f469b90e8e47f44e95aee7afe7d59961bdb8d61418556a31ac5a11d",
    ],
    [
        "LVIS v1 training",
        "lvis_v1_train.json",
        "https://dl.fbaipublicfiles.com/LVIS/lvis_v1_train.json.zip",
        "3741bead824ff960d4f3780a33988588289a58fa3505ee8a6fb7d6a7b1629487",
    ],
    [
        "PACO-LVIS training",
        "paco_lvis_v1_train.json",
        "https://dl.fbaipublicfiles.com/paco/annotations/paco_lvis_v1.zip",
        "99d5bb11554393f56f50622e0d7b91448763931fbde87e2c7efa06fe7923fd12",
    ],
    [
        "COCONut-B",
        "training metadata projection, SHA-256 of canonical records",
        "https://huggingface.co/datasets/xdeng77/coconut_b/tree/f9180881fc6cb441a5d7deeba59a3e929387ee41",
        "6881d304dfc9793b6363dcd5a9818072f553101b42a62b6cfe12b62a345b284c",
    ],
    [
        "COCONut-B crosscheck",
        "coconut_b_panoptic.json",
        "https://www.kaggle.com/datasets/xueqingdeng/coconut",
        "e7efaf664cc5b091ff8d2a8c68262d605965e39b1beb49c6db8d5a0c24442792",
    ],
    [
        "COCONut-L training extension",
        "panseg_object365_train_v2.json",
        "https://huggingface.co/datasets/xdeng77/coconut_large/tree/ce8605783330498d380d2ef2e52fcbe5194419b3",
        "a1fa2f5791a02ae49c76eb854c5cbc32e8397278f8d37031ad11e6a1a832ed90",
    ],
    [
        "Grounding DINO Tiny",
        "README.md",
        "https://huggingface.co/IDEA-Research/grounding-dino-tiny/tree/a2bb814dd30d776dcf7e30523b00659f4f141c71",
        "cf46f74c7b6850f1d5cbe406028324d8798148726016d46a69a365b4a2d3e89f",
    ],
    [
        "Grounding DINO Tiny",
        "config.json",
        "https://huggingface.co/IDEA-Research/grounding-dino-tiny/tree/a2bb814dd30d776dcf7e30523b00659f4f141c71",
        "eec82c5ab66e16df12a9a212e68ac011779927c2536cf9078658e35d85f0c67a",
    ],
    [
        "OWLv2 B16 ensemble",
        "README.md",
        "https://huggingface.co/google/owlv2-base-patch16-ensemble/tree/cfd3195ba4ea9592eec887ded089f4c08eff231d",
        "7c7426bc5ec939a42d1f96fb093031b6263400cceac4129ebb941a0c8c11b9b9",
    ],
    [
        "OWLv2 B16 ensemble",
        "config.json",
        "https://huggingface.co/google/owlv2-base-patch16-ensemble/tree/cfd3195ba4ea9592eec887ded089f4c08eff231d",
        "ba9df8c25a4b8461887dd0a93d9252c9cd84697fe8d49a9d8794ce409af9acb2",
    ],
    [
        "CLIPSeg refined",
        "README.md",
        "https://huggingface.co/CIDAS/clipseg-rd64-refined/tree/999e0328d9e10b484360c477313983f9afdd7050",
        "c1e26ac022542015a04d804460bdc1159d753c4349b628e086f127475d2fcf25",
    ],
    [
        "CLIPSeg refined",
        "config.json",
        "https://huggingface.co/CIDAS/clipseg-rd64-refined/tree/999e0328d9e10b484360c477313983f9afdd7050",
        "c023375966d31b3b1392764f7bd91df47098ce19f62f11b0263d8eedcf708bcd",
    ],
]
write("sources.csv", ["source", "member_or_scope", "publisher", "sha256"], sources)
