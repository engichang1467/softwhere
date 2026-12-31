"""Artificial four-option H, R and R4 check on the frozen LookWhere extractor."""
import argparse
import json
from pathlib import Path

from textaware.refcoco import Frame
from textaware.replay_raster import inspect
from tools.probe_reader_factorial import TEACHER, fixture_model, patterns


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--synthetic", required=True, action="store_true")
    parser.add_argument("--teacher", type=Path, required=True)
    args = parser.parse_args()
    model = fixture_model(args.teacher)
    rows = []
    for frame in (Frame(518, 518), Frame(518, 350), Frame(350, 518)):
        for i, image in enumerate(patterns(frame)):
            rows.extend(inspect(model,image,frame,f"artificial-{frame.width}-{frame.height}-{i}"))
    counts = {}
    for mode in ("bilinear","bicubic"):
        group = [r for r in rows if r["interpolation"] == mode]
        if len(group) != 24 or not any(r["interleaved"] for r in group):
            raise ValueError("incomplete or uninformative layout coverage")
        counts[mode] = dict(layouts=len(group), interleaved=sum(r["interleaved"] for r in group),
                            min_changed=min(r["changes"] for r in group),
                            max_changed=max(r["changes"] for r in group))
    print(json.dumps(dict(source="artificial_patterns", teacher=TEACHER, modes=counts,
                          renders=3*len(rows), placements=len(rows), pixels_per_mask=784,
                          real_photos=0, reader_calls=0, training_updates=0, gate_decision=None),
                     sort_keys=True))


if __name__ == "__main__":
    main()
