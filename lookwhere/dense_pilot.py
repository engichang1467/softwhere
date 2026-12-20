"""Training-only ADE pilot inputs. Official validation is metadata only."""

from collections import Counter

from .dense_batches import train_order


def _membership(groups):
    """Validate the entire inventory before taking any quick-check subset."""
    if groups.get("dataset") != "ade" or not groups.get("train") or not groups.get("val"):
        raise ValueError("Expected complete ADE training and validation group metadata")

    ids, scenes, contents = set(), {}, {}
    membership = {}
    for split in ("train", "val"):
        for row in groups[split]:
            key, scene, sha = (row.get(field) for field in ("id", "group_id", "image_sha256"))
            if not all(isinstance(value, str) and value for value in (key, scene, sha)):
                raise ValueError("Missing image ID, scene group or content hash")
            if key in ids:
                raise ValueError("Duplicate image ID in group metadata")
            ids.add(key)
            if contents.setdefault(sha, scene) != scene:
                raise ValueError("Identical image content assigned to different scene groups")

            part = row.get("partition")
            if split == "val":
                if part != "val":
                    raise ValueError("Official validation cannot be a pilot partition")
            elif part not in ("fit", "calibration", "excluded"):
                raise ValueError("Unknown pilot partition")
            else:
                membership[key] = (part, scene)

            if part in ("fit", "calibration"):
                if row.get("flags") != [] or "audit_exclusion" in row:
                    raise ValueError("Flagged image in eligible pilot partition")
            else:
                # A linked validation image and its excluded training alias
                # legitimately share a scene, but neither can enter a pilot.
                part = "blocked"
            if scenes.setdefault(scene, part) != part:
                raise ValueError("Scene leakage between pilot partitions or excluded data")
    return membership


def _subset(records, membership, seed, limit):
    if limit is None:
        limit = len(records)
    if type(limit) is not int or not 2 <= limit <= len(records):
        raise ValueError("Pilot limit must select at least two available rows per partition")
    # Keep the seeded prefix whenever possible. More than half of one scene
    # makes a different-scene donor permutation impossible, even for odd sizes.
    counts, selected = Counter(), []
    for record in train_order(records, seed):
        scene = membership[record.id][1]
        if counts[scene] < limit // 2:
            selected.append(record)
            counts[scene] += 1
            if len(selected) == limit:
                return selected
    raise ValueError("Insufficient distinct scenes to pair donors at the requested pilot size")


def pilot_splits(train, groups, seed, *, limit_fit=None, limit_eval=None):
    """Return fit rows, calibration rows and pair_donors strata for just those rows.

    Supply the complete discovered training split and load_overlap result.
    Membership is fixed by the audited groups. The run seed affects ordering
    and bounded subsets only. Limits are exact image counts for smoke checks.
    No pixels are read here.
    """
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Expected a nonnegative 32-bit seed")
    membership = _membership(groups)
    by_id = {}
    for record in train:
        if record.id in by_id:
            raise ValueError("Duplicate training ID")
        by_id[record.id] = record
    if by_id.keys() != membership.keys():
        raise ValueError("Training IDs differ from the overlap inventory")

    def select(part, limit):
        rows = [by_id[key] for key, (name, _) in membership.items() if name == part]
        return _subset(rows, membership, seed, limit)

    fit, calibration = select("fit", limit_fit), select("calibration", limit_eval)
    donors = {row.id: membership[row.id] for row in fit + calibration}
    return fit, calibration, donors
