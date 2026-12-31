"""Derive supply sensitivities. This file never reads task examples."""

import json
from pathlib import Path

root = Path(__file__).resolve().parent
sources = json.loads((root / "sources.json").read_bytes())
inference = json.loads((root / "inference.json").read_bytes())
studies = {}
for name, blocks in [("normal_106", 5391), ("bet_107", inference["first_tested"])]:
    target = blocks + 128
    records = {}
    for family in ("flickr_entities", "vg_phrases", "gqa_names"):
        r = sources[family]
        records[family] = dict(
            blocks_before_eligibility=r["geometry_blocks"],
            raw_surplus=r["geometry_blocks"] - target,
            surplus_after_block_loss=r["retain75_blocks"] - target,
            required_retention=target / r["geometry_blocks"],
            historical_intact_expected_surplus=r["intact_yield_expected_blocks"] - target,
            historical_photo_expected_surplus=r["ideal_photo_yield_expected_blocks"] - target,
            cleared=0,
        )
    studies[name] = dict(
        reader=blocks,
        menu=128,
        required_blocks=target,
        required_photos=2 * target,
        capacity=records,
    )
(root / "capacity.json").write_text(json.dumps(studies, indent=2, sort_keys=True) + "\n")
