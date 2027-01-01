"""D3 structural preflight. This module cannot open panels, load weights or authorize a run."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from textaware.config import LLM_NAMES, QWEN4B, QWEN4B_REVISION, QWEN4B_TEMPLATE_SHA256

READER_SEEDS = (42, 43)
PRIMARY = LLM_NAMES[QWEN4B]
# Explicitly retired for this role only. These remain valid historical 1.7B checkpoints.
LEGACY = frozenset(
    {
        "8b24f0e5117fc93ff426f649f10ea8352312c699de26962da65b580fb3f90f09",
        "cbfb0599002c71ab854eb08d503e29b5d50816ce8269d00413ac6b72871d9a23",
    }
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


@dataclass(frozen=True)
class ReaderPin:
    seed: int
    model: str
    revision: str
    template: str
    checkpoint: str
    selector: str
    teacher: str
    protocol: str
    arm: str
    update: int
    engineering: bool

    def check(self):
        require(type(self.seed) is int and self.seed in READER_SEEDS, "unknown B reader")
        require(
            (self.model, self.revision, self.template)
            == (PRIMARY, QWEN4B_REVISION, QWEN4B_TEMPLATE_SHA256),
            "wrong D3 backbone",
        )
        require(
            self.arm == "B"
            and type(self.update) is int
            and self.update == 128
            and self.engineering is False,
            "expected a new update-128 B fit",
        )
        fields = (self.checkpoint, self.selector, self.teacher, self.protocol)
        require(
            all(isinstance(x, str) and re.fullmatch("[0-9a-f]{64}", x) for x in fields)
            and len(set(fields)) == len(fields),
            "missing or ambiguous commitment",
        )
        require(self.checkpoint not in LEGACY, "legacy reader cannot be renamed")


def check_reader_identity(reader_gate, menu_gate):
    """Check identity equality only. Actual recovery and release must be verified separately."""
    for pair in (reader_gate, menu_gate):
        require(len(pair) == 2 and all(isinstance(r, ReaderPin) for r in pair), "incomplete pair")
        for reader in pair:
            reader.check()
        require(tuple(r.seed for r in pair) == READER_SEEDS, "seed order")
        require(pair[0].teacher == pair[1].teacher, "different teacher")
        require(pair[0].protocol != pair[1].protocol, "duplicated seed-specific protocol")
        require(pair[0].checkpoint != pair[1].checkpoint, "duplicated reader")
    require(tuple(reader_gate) == tuple(menu_gate), "D3 reader changed across gates")


def check_panel_partition(reader_blocks, menu_blocks, *, excluded):
    """Use canonical source components. Keep both halves of reciprocal blocks intact.

    The caller supplies immutable, already reconciled identities. A cardinality
    check is not a substitute for identity reconciliation or scientific approval.
    """
    seen = set(excluded)
    for blocks, expected in ((reader_blocks, 1600), (menu_blocks, 128)):
        require(len(blocks) == expected, "wrong number of donor blocks")
        for pair in blocks:
            require(isinstance(pair, (list, tuple)) and len(pair) == 2, "incomplete donor pair")
            for key in pair:
                require(
                    isinstance(key, str) and key and key == key.strip() and key not in seen,
                    "missing, repeated or excluded component",
                )
                seen.add(key)


def synthetic_decisions(reader, menu):
    """Recompute thresholds on the existing artificial fixtures. Never issue clearance."""
    for report, issue in ((reader, 80), (menu, 76)):
        require(
            report["issue"] == issue
            and report["source"] == "synthetic"
            and report["released"] is False
            and report.get("scientific_gate_decision") is None
            and report["draws"] == 20_000
            and report["seed"] == 42
            and all(
                report[k] == 0
                for k in ("real_photos", "reader_calls", "training_updates", "provider_calls")
            ),
            "synthetic diagnostics only",
        )
    from textaware.synthetic_menu import LIMITS, PHOTOS, READERS

    from textaware.synthetic_reader import SCENES

    expected = dict(synthetic_photos=len(SCENES), donor_blocks=len(SCENES)//2)
    require(all(reader["geometry"][k] == value for k, value in expected.items())
            and reader["units"]["patch"] == "reciprocal pair"
            and reader["units"]["additions"] == "whole photo", "unexpected reader units")

    def passed(stat, threshold, n):
        lo = stat["lower95"]
        require(
            type(lo) in (int, float) and math.isfinite(lo) and stat["n"] == n,
            "invalid bound or unit count",
        )
        return lo > threshold

    def gate80(case):
        require(set(case["readers"]) == set(READERS), "incomplete readers")
        return sum(
            passed(case["readers"][r]["primary"][k], 0, expected[unit])
            for r in READERS
            for k, unit in (
                ("patch_recipient_prefix", "donor_blocks"),
                ("targeted_minus_random", "synthetic_photos"),
            )
        )

    require(set(menu["readers"]) == set(READERS), "incomplete menu readers")
    wins = 0
    for name in READERS:
        bounds = menu["readers"][name]["bounds"]
        require(set(bounds) == set(LIMITS), "incomplete menu comparisons")
        for key, threshold in LIMITS.items():
            donor = key == "image_margin_nats"
            require(
                bounds[key]["unit"] == ("reciprocal_block" if donor else "whole_photo"),
                "wrong resampling unit",
            )
            wins += passed(bounds[key], threshold, PHOTOS // 2 if donor else PHOTOS)
    counts = {name: gate80(case) for name, case in reader["controls"].items()}
    return dict(
        reader_checks=counts,
        menu_checks=wins,
        joint_fixture={name: n == 4 and wins == 10 for name, n in counts.items()},
        scientific_gate_decision=None,
        training_authorized=False,
    )
