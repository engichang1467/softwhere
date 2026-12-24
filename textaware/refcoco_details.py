"""Private recipient-level geometry receipts for the frozen physical-budget study."""
import math

from lookwhere.dense_audit import digest as fingerprint
from textaware.refcoco_budget import BUDGETS, geometry


def _sites(values, k):
    if (k not in BUDGETS or len(values) != k or len(set(values)) != k
            or not all(type(i) is int and 0 <= i < 1369 for i in values)):
        raise ValueError("Invalid physical patch selection")


def detail(entry, donor, metrics, k):
    own, other = entry["sites"], donor["sites"]
    _sites(own, k)
    _sites(other, k)
    frame = entry["frame"]
    target, foil = entry["ref"]["box"], donor["ref"]["box"]
    x, y, right, bottom = target
    return dict(sites=own, area_px=(right-x)*(bottom-y),
                metrics=metrics,
                geometry={name: geometry(frame, target, foil, sites, own, other)
                          for name, sites in (("matched", own), ("swapped", other))})


def validate(record, binding, values, names, metric_names, k):
    """Check the private receipt against the committed per-pair averages."""
    payload = record["payload"]
    if (record.get("binding") != binding or record.get("sha256") != fingerprint([binding, payload])
            or len(payload) != len(values)):
        raise ValueError("Geometry binding or batch changed")
    for pair, avg in zip(payload, values, strict=True):
        if len(pair) != 2:
            raise ValueError("Need two recipients")
        for item in pair:
            _sites(item["sites"], k)
            if set(item["metrics"]) != set(names) or set(item["geometry"]) != {"matched", "swapped"}:
                raise ValueError("Unexpected condition or missing geometry")
            if not math.isfinite(item["area_px"]) or item["area_px"] <= 0:
                raise ValueError("Invalid box area")
            for stats in item["geometry"].values():
                if (stats["valid_count"] + stats["padding_count"] != k
                        or not 0 <= stats["padding_count"] <= k
                        or not 0 <= stats["target_count"] <= stats["valid_count"]
                        or not 0 <= stats["donor_count"] <= stats["valid_count"]):
                    raise ValueError("Invalid geometry")
        for name, row in zip(names, avg, strict=True):
            for key, expected in zip(metric_names, row, strict=True):
                observed = (pair[0]["metrics"][name][key] + pair[1]["metrics"][name][key]) / 2
                if observed != expected or not math.isfinite(observed):
                    raise ValueError("Recipient outcomes differ from the reduced batch")
    return payload
