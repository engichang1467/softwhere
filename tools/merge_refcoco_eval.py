"""Merge sharded per-seed/per-arm evaluate_refcoco outputs into one report.json."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from textaware.paired_stats import CONNECTORS, paired_intervals, plan_size

CONDITIONS = ("matched", "swapped", "matched_raster", "swapped_raster", "text_only")


def compute_contrasts(scores: dict[tuple[int, str, str], np.ndarray], connector: str = "mlp") -> dict:
    """Compute paired two-seed contrasts matching `textaware.evaluate_refcoco.contrasts`."""
    baseline, aware = CONNECTORS[connector]
    effects = {}
    for seed in sorted({k[0] for k in scores}):
        own = scores[seed, aware, "matched"]
        effects[f"{seed}/{aware}-{baseline}"] = own - scores[seed, baseline, "matched"]
        effects[f"{seed}/{aware}-swap"] = own - scores[seed, aware, "swapped"]
    matrix = np.column_stack(list(effects.values()))
    intervals = paired_intervals(matrix, family=4)
    results = {}
    for (key, values), ci in zip(effects.items(), intervals, strict=True):
        results[key] = dict(
            delta_pp=100 * float(values.mean()),
            ci95_pp=(100 * ci[:2]).tolist(),
            adjusted_pp=(100 * ci[2:]).tolist(),
            planned_images_5pp=plan_size(np.abs(values), 0.05, family=4),
        )
    return results


def merge_reports(
    input_dir: Path,
    update: int,
    *,
    seeds: tuple[int, ...] = (42, 43),
    arms: tuple[str, ...] | None = None,
) -> dict:
    """Combine `<seed>-<arm>` sub-reports written by `textaware.evaluate_refcoco`.

    Verifies that every shard agrees on split, image count, audit digest,
    update step, full-vs-paired mode, and image ordering before recomputing
    exact two-seed paired contrasts and controls.
    """
    if arms is None:
        present_arms = [
            arm
            for arm in ("A", "B", "C", "D", "X")
            if all((input_dir / f"{seed}-{arm}" / "report.json").exists() for seed in seeds)
        ]
    else:
        present_arms = list(arms)
    if not present_arms:
        raise ValueError(f"No complete arm outputs found for seeds {seeds} in {input_dir}")

    combined: dict | None = None
    expected_images: list[int] | None = None
    scores: dict[tuple[int, str, str], np.ndarray] = {}

    for seed in seeds:
        for arm in present_arms:
            key = f"{seed}-{arm}"
            shard = input_dir / key
            report_path = shard / "report.json"
            rows_path = shard / f"{key}.jsonl"
            if not report_path.exists() or not rows_path.exists():
                raise FileNotFoundError(f"Missing shard outputs for {key} in {shard}")

            rep = json.loads(report_path.read_text())
            if rep.get("update") != update:
                raise ValueError(
                    f"Shard {key} update {rep.get('update')} does not match requested {update}"
                )
            if key not in rep.get("checkpoints", {}) or key not in rep.get("means", {}):
                raise ValueError(f"Shard {key} report is missing checkpoint or mean entry for {key}")

            if combined is None:
                combined = dict(
                    split=rep["split"],
                    images=rep["images"],
                    audit=rep["audit"],
                    update=update,
                    full=bool(rep["full"]),
                    checkpoints={},
                    means={},
                    matched_by_size={},
                    status="diagnostic",
                )
            else:
                for field in ("split", "images", "audit", "full"):
                    if rep[field] != combined[field]:
                        raise ValueError(
                            f"Shard {key} mismatch on {field}: {rep[field]!r} != {combined[field]!r}"
                        )

            combined["checkpoints"][key] = rep["checkpoints"][key]
            combined["means"][key] = rep["means"][key]
            if key in rep.get("matched_by_size", {}):
                combined["matched_by_size"][key] = rep["matched_by_size"][key]

            if combined["full"]:
                continue

            by_image: dict[int, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
            image_order: list[int] = []
            seen_images: set[int] = set()
            for line in rows_path.read_text().splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                image_id = row["image_id"]
                if image_id not in seen_images:
                    seen_images.add(image_id)
                    image_order.append(image_id)
                by_image[image_id][row["condition"]].append(float(row["correct"]))

            if len(image_order) != combined["images"]:
                raise ValueError(
                    f"Shard {key} has {len(image_order)} images in JSONL, expected {combined['images']}"
                )
            if expected_images is None:
                expected_images = image_order
            elif image_order != expected_images:
                raise ValueError(f"Shard {key} image order differs from earlier shards")

            for condition in CONDITIONS:
                vals = [
                    float(np.mean(by_image[iid][condition]))
                    for iid in image_order
                    if condition in by_image[iid]
                ]
                if vals:
                    if len(vals) != len(image_order):
                        raise ValueError(
                            f"Shard {key} condition {condition} missing on some images"
                        )
                    scores[seed, arm, condition] = np.array(vals, dtype=float)

    assert combined is not None
    if not combined["full"] and combined["split"] != "engineering":
        for connector, pair in CONNECTORS.items():
            if set(pair) <= set(present_arms):
                report_key = "contrasts" if connector == "mlp" else "gated_contrasts"
                combined[report_key] = compute_contrasts(scores, connector)
                combined["bootstrap"] = dict(
                    draws=20000,
                    seed=42,
                    family=4,
                    unit="image",
                    adjustment="per connector",
                )

    if "contrasts" in combined and "X" in present_arms:
        combined["controls"] = {}
        for seed in seeds:
            donor = scores[seed, "X", "matched"] - scores[seed, "X", "swapped"]
            matched = scores[seed, "C", "matched"] - scores[seed, "C", "swapped"]
            sorted_effect = (
                scores[seed, "C", "matched_raster"] - scores[seed, "C", "swapped_raster"]
            )
            combined["controls"][str(seed)] = dict(
                donor_swap_pp=100 * float(donor.mean()),
                C_minus_X_swap_pp=100 * float((matched - donor).mean()),
                C_raster_swap_pp=100 * float(sorted_effect.mean()),
            )
        if set(seeds) == {42, 43} and combined["split"] == "development":
            passed = all(c["adjusted_pp"][0] > 0 for c in combined["contrasts"].values())
            combined["status"] = "review controls before validation" if passed else "hold"

    return combined


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path, help="Directory containing <seed>-<arm> subdirs")
    parser.add_argument("--update", required=True, type=int, help="Expected checkpoint update step")
    parser.add_argument("--output", required=True, type=Path, help="Destination report.json path")
    parser.add_argument("--seeds", type=int, nargs="+", choices=[42, 43], default=[42, 43])
    parser.add_argument("--arms", nargs="+", choices=list("ABCDX"), default=None)
    args = parser.parse_args(argv)

    merged = merge_reports(
        args.input_dir,
        args.update,
        seeds=tuple(args.seeds),
        arms=tuple(args.arms) if args.arms is not None else None,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(merged, indent=2) + "\n")
    print(json.dumps({k: merged.get(k) for k in ("status", "contrasts", "gated_contrasts", "controls")}, indent=2))


if __name__ == "__main__":
    main()
