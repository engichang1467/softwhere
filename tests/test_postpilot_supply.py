"""No photographs, provider clients, scoring or release data."""
from dataclasses import replace
from pathlib import Path
import json

import pytest

from tools.audit_postpilot_supply import Photo, certificate, role_counts, run


def sample():
    return [Photo(f"fixture-{i}", 518, 518) for i in range(8)], [1, 0, 3, 2, 5, 4, 7, 6], [2, 2, 2, 0, 2, 1, 2, 0]


def test_retire_once_and_preserve_original_edges():
    x, donors, hits = sample()
    before = role_counts(x, donors, hits, set())
    assert before == dict(photos=5, intact=1, exact=2, arithmetic=2, unmatched=1,
                          fixed_links_perfect_screen=4)
    after = role_counts(x, donors, hits, {x[2].group, x[4].group})
    assert after == dict(photos=3, intact=1, exact=1, arithmetic=1, unmatched=1,
                         fixed_links_perfect_screen=2)
    assert hits == sample()[2] and donors == sample()[1]


def test_rematching_never_crosses_geometry():
    x, donors, hits = sample()
    x[2] = replace(x[2], width=275)
    odd = role_counts(x, donors, hits, {x[6].group})
    assert odd["intact"] == odd["exact"] == 1 and odd["arithmetic"] == 2
    assert odd["unmatched"] == 2


@pytest.mark.parametrize("index", [0, 1, 3, 5, 7, 90])
def test_reject_retiring_intact_failed_or_unassigned(index):
    with pytest.raises(ValueError):
        role_counts(*sample(), {f"fixture-{index}"})


@pytest.mark.parametrize("fault", ["loop", "duplicate", "unpaired", "missing", "hits"])
def test_metadata_integrity(fault):
    x, donors, hits = sample()
    if fault == "loop":
        donors[1] = 1
    if fault == "duplicate":
        x[1] = x[0]
    if fault == "unpaired":
        donors[0] = 2
    if fault == "missing":
        hits.pop()
    if fault == "hits":
        hits[0] = 3
    with pytest.raises(ValueError):
        role_counts(x, donors, hits, set())


def test_odd_populations_cannot_be_pooled():
    counts = role_counts(*sample(), set())
    roles = {role: counts for role in ("80", "76", "80-alternates", "76-alternates")}
    result = certificate(roles, 0)
    assert result["screened_remaining"] == 20
    assert result["within_role_block_gap"] == 1728 - 8
    assert result["minimum_photo_deficit"] == 3456 - 20
    assert not any(result[k] for k in ("scoring", "training", "independent_release", "enrolled"))
    assert "fixture-" not in json.dumps(result)
    with pytest.raises(ValueError):
        certificate({"80": counts}, 0)
    with pytest.raises(ValueError):
        certificate(dict(roles, **{"76":dict(counts, exact=9)}), 0)


def test_source_drift_precedes_private_reads(tmp_path):
    with pytest.raises(ValueError, match="missing aggregate"):
        run(tmp_path, Path("absent"), Path("absent"), Path("absent"), Path("absent"), "0"*64)


@pytest.mark.parametrize("bad", ["cohort", "exclusions", "checks", "evidence"])
def test_reject_resealed_private_files(tmp_path, bad):
    from hashlib import sha256
    from tools.audit_postpilot_supply import pilot_evidence

    def dump(key, value):
        raw = json.dumps(value).encode()
        (tmp_path/(key+".json")).write_bytes(raw)
        return sha256(raw).hexdigest()

    pins = {"exclusions":dump("exclusions", {"groups":["synthetic"]}),
            "checks":dump("checks", {"confirmation_exclusions":400, "blocks":200})}
    original = dict(exclusions=pins["exclusions"], review_head="first")
    pins["cohort"] = dump("cohort", original)
    digest = dump("evidence", pins)
    path = tmp_path/"evidence.json"
    assert pilot_evidence(tmp_path, path, digest)[0] == original
    dump(bad, dict(original, review_head="different"))
    with pytest.raises(ValueError, match="pinned input changed"):
        pilot_evidence(tmp_path, path, digest)
