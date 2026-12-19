"""Bind replay to the audited release. Validate the independent decision before scoring."""

import hashlib
import json
from pathlib import Path
import re
import subprocess

from .dense_audit import PINS, RELEASE_SIZES, digest
from .dense_batches import train_order
from .dense_data import discover_pairs
from .dense_operating_point import lock_operating_point

ADE_SHA256 = "42e1fd9894a2c89c822e6091da4a556911fc8b57b1a11dd32d58588194a9f42c"
ADE_GROUPS_SHA256 = "9588577c9bf3c2a29b485c22340b160675deb1e5dcd54e57ab54690997fb2a6f"
ROOT = Path(__file__).resolve().parents[1]


def verify_registration(path, expected_sha, commit, groups):
    """Check a previously published digest, not a fresh seal made from test outcomes.

    Paths in this directory are private. Independent review of provenance,
    rights, power and the absence of score access remains a human decision.
    """
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha:
        raise ValueError("Registration does not match its published SHA-256")
    seal = json.loads(raw)
    if (seal["commit"] != commit or not re.fullmatch("[0-9a-f]{40}", commit)
            or seal["ade_sha256"] != ADE_SHA256 or seal["seeds"] != [42, 43]
            or seal["native_draws"] != 3 or seal["study_a_k"] != 72
            or seal["precision"] != "fp32-selector-bf16-extractor-fp32-readout"):
        raise ValueError("Registration differs from the reviewed replay protocol")
    if seal["groups_sha256"] != digest(groups):
        raise ValueError("Split groups differ from registration")
    if seal["route"] not in {"unseen_ade150", "coco_stuff_transfer", "exploratory_only"}:
        raise ValueError("Missing confirmation decision")
    if seal["point"] != lock_operating_point(path.parent / "pilot.json"):
        raise ValueError("Operating point differs from training-only pilot")
    evidence_files = {}
    for evidence in ("scene_manifest", "eligibility", "timing", "offsets", "checkpoint_rule"):
        data = (path.parent / f"{evidence}.json").read_bytes()
        parsed = json.loads(data)
        if (not isinstance(parsed, dict) or not parsed
                or hashlib.sha256(data).hexdigest() != seal["evidence"][evidence]):
            raise ValueError(f"Missing or altered evidence for {evidence}")
        evidence_files[evidence] = parsed
    scenes = evidence_files["scene_manifest"]
    for split in ("fit", "calibration"):
        ids = sorted(r["id"] for r in groups["train"] if r["partition"] == split)
        if not ids or scenes[split] != ids:
            raise ValueError("Pilot did not use the audited split")
    if scenes["pilot_sha256"] != seal["point"]["input_sha256"]:
        raise ValueError("Pilot provenance differs from registration")
    eligibility = evidence_files["eligibility"]
    if eligibility["route"] != seal["route"] or not eligibility["reviewer"] or not eligibility["decision_date"]:
        raise ValueError("Missing independent eligibility review")
    if seal["route"] != "exploratory_only" and (
        eligibility["rights_verified"] is not True or eligibility["independence_verified"] is not True
        or not re.fullmatch("[0-9a-f]{64}", eligibility["sealed_manifest_sha256"])
        or type(eligibility["joint_power"]) not in (int, float) or not 0.80 <= eligibility["joint_power"] <= 1
    ):
        raise ValueError("Confirmation eligibility or power requirement failed")
    timing = evidence_files["timing"]
    if (timing.get("blocks"), timing.get("requests_per_block"), timing.get("batch")) != (32, 32, 1):
        raise ValueError("Unexpected timing design")
    if evidence_files["offsets"].get("primary") != "native":
        raise ValueError("Primary LookThere masks must retain the native offset")
    if evidence_files["checkpoint_rule"].get("selection") != "final":
        raise ValueError("Require final checkpoints without validation selection")
    return seal


def group_splits(train, evaluation, groups):
    """After calibration, refit on all eligible ADE scenes and keep the standard validation split."""
    for split, items in (("train", train), ("val", evaluation)):
        if [r["id"] for r in groups[split]] != [r.id for r in items]:
            raise ValueError("Missing, repeated or reordered split membership")
    donors, eligible = {}, []
    scenes = {row["group_id"] for row in groups["val"]}
    for record, row in zip(train, groups["train"], strict=True):
        if row["partition"] == "excluded":
            continue
        if row["partition"] not in {"fit", "calibration"} or row["group_id"] in scenes or row["flags"]:
            raise ValueError("Potential leakage into readout training")
        eligible.append(record)
        donors[record.id] = ("eligible", row["group_id"])
    for row in groups["val"]:
        donors[row["id"]] = (tuple(sorted(row["flags"])), row["group_id"])
    return eligible, donors


def git_revision(*, require_clean):
    if require_clean and subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT):
        raise ValueError("Use a clean, reviewed checkout to score Study A")
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def load_splits(root, audit, *, smoke, train_only=False):
    """Smoke and pilot never need the official validation files, even on disk."""
    info = json.loads((audit / "summary.json").read_bytes())
    manifest = json.loads((audit / "manifest.json").read_bytes())
    if (digest(manifest) != ADE_SHA256 or info["manifest_sha256"] != ADE_SHA256
            or info["checkpoints"] != json.loads(PINS.read_bytes())):
        raise ValueError("Repeat the full ADE and checkpoint audit")
    records = {}
    for name in (("train",) if smoke or train_only else ("train", "val")):
        records[name] = discover_pairs(root, "ade", name)
        if [row.id for row in records[name]] != [row["id"] for row in manifest[name]]:
            raise ValueError(f"Input IDs changed for {name}")
    hashes = {row["id"]: row["image_sha256"] for split in ("train", "val") for row in manifest[split]}
    if len(hashes) != sum(RELEASE_SIZES["ade"]):
        raise ValueError("Ambiguous ADE image IDs")
    if smoke:
        seen = {row["image_sha256"] for row in manifest["val"]}
        subset = []
        for row in train_order(records["train"], 42):
            if hashes[row.id] not in seen:
                subset.append(row)
                seen.add(hashes[row.id])
            if len(subset) == 4:
                break
        return subset[:2], subset[2:], hashes
    return records["train"], records.get("val", []), hashes


def verify_local_files(rows, manifest, rank, world):
    """Recheck the audited bytes once across ranks before the input pipeline starts."""
    expected = {r["id"]: r for split in ("train", "val") for r in manifest[split]}
    for record in rows[rank::world]:
        for kind in ("image", "mask"):
            with getattr(record, kind).open("rb") as f:
                actual = hashlib.file_digest(f, "sha256").hexdigest()
            if actual != expected[record.id][f"{kind}_sha256"]:
                raise ValueError(f"{kind} bytes changed after audit for {record.id}")
