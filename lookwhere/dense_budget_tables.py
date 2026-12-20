"""Public aggregates only. Export no scene keys, masks, logits, images or paths."""

import re

import numpy as np

from .dense_audit import digest
from .dense_budget import BUDGETS, METHODS
from .dense_budget_latency import PAIRS
from .dense_budget_probes import PROBES
from .dense_budget_stats import probe_tables, quality, screens, specificity
from .dense_gap_inputs import load_archive_inputs
from .dense_gap_report import require
from .dense_mask_tables import capture_events, host_regions, outer_aten, trace_activity, write
from .dense_physical_stats import DRAWS


def save(folder, name, rows, expected):
    columns = list(dict.fromkeys(k for row in rows for k in row))
    require(columns and len(rows) == expected, f"Incomplete {name}")
    values = [[r.get(k) for k in columns] for r in rows]
    require(all(v is None or isinstance(v, (str, int, float, np.number, np.bool_))
                for row in values for v in row), f"Nested value in {name}")
    write(folder, name, " ".join(columns), values, expected)


def performance(folder, jobs):
    latency, contrasts, blocks, summaries = [], [], [], {}
    for job in jobs:
        config, report, ns = job["config"], job["report"], job["ns"]
        seed, session = config["seed"], config["role"]
        index = dict(seed=seed, session=session)
        summaries[seed, session] = report["comparisons"]
        for j, m in enumerate(METHODS):
            sample = ns[:, :, j]
            latency.append(dict(**index, method=m, k=BUDGETS[m], images=int(sample.size),
                                **report["summary"][m]))
            for i, values in enumerate(sample):
                blocks.append(dict(**index, method=m, block=i, rank=job["plan"]["blocks"][i]["rank"],
                                   images=int(values.size), p50_ms=np.median(values)/1e6,
                                   p95_ms=np.percentile(values, 95)/1e6))
        for a, b in PAIRS:
            c = dict(report["comparisons"][f"{a}_vs_{b}"])
            sensitivity = dict(c.pop("sensitivity"))
            cols = dict(**index, candidate=a, reference=b, draws=DRAWS)
            for prefix, values in (("", c), ("drop_first_", sensitivity)):
                for key in ("block_ci", "difference_ci_ms"):
                    cols[prefix+key+"_lo"], cols[prefix+key+"_hi"] = values.pop(key)
                cols.update({prefix+k: v for k, v in values.items()})
            contrasts.append(cols)
    save(folder, "latency", latency, 4*16)
    save(folder, "block-medians", blocks, 4*16*32)
    save(folder, "timing-contrasts", contrasts, 4*len(PAIRS))
    return summaries


def bursts(folder, jobs):
    results, windows = [], []
    for j in jobs:
        seed, report = j["config"]["seed"], j["report"]
        for m, k in BUDGETS.items():
            stats = report["metrics"]
            rows = report["bursts"][m]
            duration = np.asarray([r["span_ns"] for r in rows])
            latency = np.asarray([r["launch_skew_ns"] for r in rows])
            speed = 64e9 / duration
            results.append(dict(seed=seed, method=m, k=k, images=1024,
                                images_per_s=stats[f"{m}/images_per_s"],
                                median_window_images_per_s=np.median(speed),
                                min_window_images_per_s=speed.min(), max_window_images_per_s=speed.max(),
                                median_skew_ms=np.median(latency)/1e6,
                                b1_changed_sites=stats[f"{m}/b1_b8_changed_sites"],
                                b1_changed_masks=stats[f"{m}/b1_b8_changed_masks"]))
            windows.extend(dict(seed=seed, method=m, **row) for row in rows)
    save(folder, "burst", results, 32)
    save(folder, "burst-windows", windows, 32*16)


def host_windows(events, method):
    """Descriptive host spans. They include waits and can overlap accelerator work."""
    labels = {f"{method}#{step}" for step in range(3, 8)}
    host = [e for e in events if e.get("name") in labels]
    require(len(host) == 5 and all(e.get("ph") == "X" for e in host), "Incomplete host markers")
    # All widths use PR52's bounded mask and dense patch embedding.
    values = [host_regions(outer_aten(events, step), step["ts"] + step["dur"], "mask") for step in host]
    return np.median(np.asarray(values)[:, [0, 6]], axis=0)


def provenance(folder, jobs):
    runs, traces = [], []
    for j in jobs:
        cfg = j["config"]
        seed, role, url = cfg["seed"], cfg["role"], j["url"]
        require(re.fullmatch(r"https://[a-zA-Z0-9.-]+/(?:wandb/)?[\w.-]+/[\w.-]+/runs/[\w-]+", url),
                "Unexpected W&B run URL")
        runs.append(dict(seed=seed, role=role, commit=cfg["commit"], lock_sha256=j["lock"],
                         packages_sha256=j["packages"], receipt_sha256=j["receipt"],
                         reference_sha256=cfg["reference_sha256"], readout_sha256=cfg["probe_sha256"],
                         plan_sha256=cfg["plan_sha256"], scoring_sha256=digest(j["report"]),
                         wall_s=j["wall"], wandb_url=url))
        for proof in j.get("profiles", []):
            rank, m = proof["rank"], proof["method"]
            trace, = (j["root"] / "xprof" / f"rank-{rank}").rglob("*.trace.json")
            events = capture_events(trace, proof["trace_sha256"])
            n, work, minimum, med = trace_activity(events, m)
            embedding, tail = host_windows(events, m)
            traces.append(dict(seed=seed, role=role, k=BUDGETS[m], **proof, events=n, tpu_events=work,
                               min_step_events=minimum, profiled_p50_ms=med, host_embedding_us=embedding,
                               host_mask_tail_us=tail))
    save(folder, "runs", runs, 18)
    save(folder, "captures", traces, 32)


def panel_stats(folder, data, labels, *, quality_only=False):
    scores, comparisons, outcomes, effects, ownership, controls = [], [], [], [], [], []
    for seed in (42, 43):
        entry = data[seed]
        grid, scenes = labels[seed]
        absolute, relative = quality(seed, grid, scenes, entry["panel"])
        scores.extend(absolute)
        comparisons.extend(relative)
        if quality_only:
            continue
        require("probes" in entry, "Missing intervention evidence")
        probe = entry["probes"]
        for m in PROBES:
            counts, estimates, by_map = probe_tables(seed, m, probe, scenes)
            outcomes.append(counts)
            effects.extend(estimates)
            ownership.extend(by_map)
        controls.extend(specificity(seed, probe, scenes))
    save(folder, "quality", scores, 2*len(METHODS)*6)
    save(folder, "quality-contrasts", comparisons, 2*len(PAIRS)*6)
    if not quality_only:
        save(folder, "decisions", outcomes, 2*len(PROBES))
        save(folder, "effects", effects, 2*len(PROBES)*len({r["metric"] for r in effects}))
        save(folder, "owners", ownership, 2*(6*4+1))
        save(folder, "specificity", controls, 2*4)
    return comparisons


def check_scene_binding(labels, keys_by_seed):
    """Seeds can enumerate recipients differently but must agree on every scene."""
    def membership(seed):
        ids = keys_by_seed[seed]
        scenes = labels[seed][1]
        return dict(zip(ids, scenes.tolist(), strict=True))

    first = membership(42)
    require(len(first) == len(keys_by_seed[42]) == len(keys_by_seed[43]) and first == membership(43),
            "Inconsistent image-to-scene mapping")


def calibration(base, folder, data):
    rows, labels = [], {}
    for seed in (42, 43):
        grid, scene, _, pins = load_archive_inputs(base, seed)
        source = data[seed]["source"]
        require(len(source["ids"]) == len(scene) == 2019
                and pins["calibration_order_sha256"] == digest(source["ids"]), "Label order mismatch")
        labels[seed] = grid, scene
        rows.append({k: pins[k] for k in ("seed", "images", "scenes", "eligible_images", "eligible_components",
                       "crowded_images", "crowded_components", "backbone_sha256", "head_sha256",
                       "manifest_sha256", "groups_sha256", "canonical_labels_sha256",
                       "calibration_order_sha256", "scene_order_sha256", "labels_sha256")})
    for key in ("backbone_sha256", "canonical_labels_sha256", "scene_order_sha256", "manifest_sha256"):
        require(rows[0][key] == rows[1][key], "Changed calibration or backbone")
    check_scene_binding(labels, {s: d["source"]["ids"] for s, d in data.items()})
    require(rows[0]["head_sha256"] != rows[1]["head_sha256"], "Reused selector")
    save(folder, "calibration", rows, 2)
    return labels


def tables(base, folder, jobs, data):
    provenance(folder, jobs)
    latency = performance(folder, jobs[2:6])
    bursts(folder, jobs[8:10])
    labels = calibration(base, folder, data)
    quality_rows = panel_stats(folder, data, labels)
    result = screens(quality_rows, latency)
    details = [dict(k=r["k"], method=r["method"], control=control, **v) for r in result
               for control, v in r.pop("comparisons").items()]
    save(folder, "gates", result, 5)
    save(folder, "controls", details, 18)
