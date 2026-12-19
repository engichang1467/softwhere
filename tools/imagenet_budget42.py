"""Project H5 completion from a public PR 42 summary and the paired PR 41 pilot."""
import argparse
from datetime import datetime, timedelta
import json
from math import isfinite
from pathlib import Path
from statistics import mean

from tools.imagenet_summary42 import _END, _EPOCH, _SAVES, _STAGES, _exposure


def _positive(x):
    if type(x) not in (int, float) or not isfinite(x) or x <= 0:
        raise ValueError("Expected a finite positive measurement")
    return x


def forecast(summary, comparisons, as_of, expires, *, reserve=.15, extra_hours=1.):
    """Use valid images, never rollout count, as the throughput denominator."""
    if as_of.utcoffset() is None or expires.utcoffset() is None:
        raise ValueError("Use timestamps with UTC offsets")
    if not 0 <= reserve < 1 or not isfinite(extra_hours) or extra_hours < 0:
        raise ValueError("Invalid time allowance")
    p = summary["progress"]
    step = p["updates"]
    if (summary["recipe"] != "h5-b128" or not summary["checks"]["journal_intact"]
            or not summary["checks"]["memory"] or not summary["checks"]["probe"]
            or not _EPOCH <= step < _END or p["planned_updates"] != _END
            or p["committed_updates"] != max(x for x in _SAVES if x <= step)):
        raise ValueError("Require a live, healthy H5 snapshot after at least one epoch")
    pilots, remaining = {}, {}
    phases = summary["phases"]
    for name, (start, stop, _) in _STAGES.items():
        # PR 41 emits B only when both arms were safe and all six windows won.
        comparison = comparisons[name]
        if (comparison["batch"] != 32 or comparison["decision"] != "B" or not comparison["a_safe"]
                or set(comparison["features"]) != ({"bf16", "defer"} | ({"pack"} if start else set()))):
            raise ValueError("Expected a matched, safe PR 41 batch-128 comparison")
        pilots[name] = _positive(comparison["b_ips"])
        done = min(stop, max(start, step))
        if (phases[name]["images"] != _exposure(done) - _exposure(start)
                or phases[name]["updates"] != done - start):
            raise ValueError("Inconsistent phase exposure")
        remaining[name] = _exposure(stop) - _exposure(done)

    # Exclude a new grid as an anchor until several full windows have
    # diluted the transition, initial partial window and compilation costs.
    epoch = min(step, _STAGES["dense"][1]) // _EPOCH
    dense = summary["epochs"][epoch-1]
    if (dense["updates"] != _EPOCH or dense["epoch"] != epoch
            or dense["images"] != _exposure(_EPOCH)):
        raise ValueError("Expected a complete dense epoch")
    dense_ips = _positive(dense["images"]) / _positive(dense["seconds"])
    anchor, rate = "dense", dense_ips
    for name in _STAGES:
        row = phases[name]
        if name != "dense" and row["updates"] >= 600:
            anchor, rate = name, row["images"] / _positive(row["seconds"])
    ratio = rate / pilots[anchor]

    validations = summary["validation"]
    if (not validations or validations[0]["epoch"] != 0 or len(validations) != p["validations"]
            or len(validations) != step // _EPOCH + 1
            or p["checkpoints"] != sum(s <= step for s in _SAVES)):
        raise ValueError("Wait for a complete validation and checkpoint journal")
    dense_vals = [v for v in validations if 0 < v["epoch"] <= _STAGES["dense"][1] // _EPOCH]
    sparse_vals = [v for v in validations if v["epoch"] > _STAGES["dense"][1] // _EPOCH]
    val_seconds = mean(_positive(v["seconds"]) for v in sparse_vals or dense_vals)
    timed = p["checkpoints"] - len(p.get("untimed_checkpoint_steps", []))
    if timed <= 0:
        raise ValueError("No measured checkpoint durations")
    save_seconds = _positive(summary["cost"]["checkpoint_seconds"]) / timed
    saves_left = len(_SAVES) - p["checkpoints"]
    vals_left = _END // _EPOCH + 1 - len(validations)
    overhead = (val_seconds * vals_left + save_seconds * saves_left) / 3600 + extra_hours
    dense_hours = remaining["dense"] / dense_ips / 3600
    rl_images = sum(remaining.values()) - remaining["dense"]
    available = (expires - as_of).total_seconds() / 3600

    def required(factor):
        hours = available / factor - overhead - dense_hours
        return rl_images / (3600 * hours) if hours > 0 else None

    def scenario(scale):
        speeds = {name: (dense_ips if name == "dense" else pilots[name] * scale)
                  for name in remaining if remaining[name]}
        times = {name: remaining[name] / s / 3600 for name, s in speeds.items()}
        hours = sum(times.values()) + overhead
        padded = hours * (1 + reserve)
        return dict(rates=speeds, phase_hours=times, hours=hours, slack_hours=available-hours,
                    finish=(as_of + timedelta(hours=hours)).isoformat(),
                    reserved_finish=(as_of + timedelta(hours=padded)).isoformat(),
                    reserved_slack_hours=available-padded)

    return dict(as_of=as_of.isoformat(), expires=expires.isoformat(), step=step, hours_available=available,
                remaining_images=remaining, anchor=anchor, anchor_ips=rate, anchor_ratio=ratio,
                dense_epoch=epoch, dense_ips=dense_ips, pilot_ips=pilots,
                validations_left=vals_left, validation_seconds=val_seconds, sparse_validation=bool(sparse_vals),
                saves_left=saves_left, save_seconds=save_seconds, extra_hours=extra_hours,
                overhead_hours=overhead, reserve_fraction=reserve, required_grpo_ips=required(1),
                reserved_grpo_ips=required(1+reserve), adjusted=scenario(ratio),
                pilot=scenario(1.), slower=scenario(.7))


def chart(data, output):
    from tools.imagenet_report41 import BLUE, INK, MUTED, RUST, TEAL, Page

    page = Page("Can H5 finish before the VM expires?",
                "Remaining wall time on four chips. Validation, saves and the stated allowance are included. The dashed line marks the VM limit.",
                pr=42)
    def stamp(dt):
        return datetime.fromisoformat(dt).strftime("%d %b, %H:%M %z")

    def rate(k):
        return f"{data[k]:.2f}" if data[k] is not None else "No time left"

    page.section(145, f'Update {data["step"]:,}', f'Snapshot {stamp(data["as_of"])}   /   Estimated cutoff {stamp(data["expires"])}')
    labels = ["Pilot GRPO rates", "Adjusted GRPO rates", "30% below pilot"]
    ax = page.axes(209, 178, 874, 174)
    for y, key in enumerate(["pilot", "adjusted", "slower"]):
        s = data[key]
        x = 0
        for label, hours, color in (("Dense", s["phase_hours"].get("dense", 0), BLUE),
                                    ("GRPO", sum(t for n, t in s["phase_hours"].items() if n != "dense"), TEAL),
                                    ("Overhead", data["overhead_hours"], RUST),
                                    ("Reserve", s["hours"]*data["reserve_fraction"], "#C7CFD6")):
            ax.barh(y, hours, left=x, height=.53, color=color, label=label if not y else None)
            x += hours
    ax.axvline(max(0, data["hours_available"]), color=INK, linestyle="--", lw=1.5)
    ax.set_yticks(range(3), labels)
    ax.invert_yaxis()
    ax.grid(False)
    ax.set_xlabel("Hours remaining in each scenario")
    ax.legend(loc="upper center", bbox_to_anchor=(.47, -.29), ncol=4, frameon=False)
    page.section(457, "Finish estimates", f'Available {data["hours_available"]:.2f} h   /   Reserve {data["reserve_fraction"]:.0%} of projected duration')
    rows = []
    for label, key in zip(labels, ("pilot", "adjusted", "slower")):
        s = data[key]
        rows.append([label, f'{s["hours"]:.2f}', stamp(s["finish"]), f'{s["slack_hours"]:+.2f}',
                     stamp(s["reserved_finish"]), f'{s["reserved_slack_hours"]:+.2f}'])
    page.table(495, [43, 302, 524, 645, 881, 1106],
               ["Scenario", "Hours", "Finish", "Slack (h)", "With reserve", "Reserved slack (h)"], rows, spacing=31)
    page.text(36, 639, f'Minimum GRPO throughput   /   {rate("required_grpo_ips")} valid images/s   ·   {rate("reserved_grpo_ips")} with reserve', 15, TEAL, True)
    page.text(36, 675, f'Adjusted rates use {data["anchor"]} throughput of {data["anchor_ips"]:.2f} images/s, {data["anchor_ratio"]:.1%} of the matched pilot. Grid cost can change with padding.', 12, INK)
    page.text(36, 707, f'{data["validations_left"]} evaluations and {data["saves_left"]} saves remain. Extra allowance {data["extra_hours"]:.2f} h. Scenarios are planning estimates.', 12, MUTED)
    page.footer(1, 1, "ImageNet-1K   /   PROJECTION   /   Four-rank training windows only")
    page.fig.savefig(output, dpi=144)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("summary", type=Path, help="PR 42 public metrics or imagenet_summary42 JSON")
    cli.add_argument("pilot", type=Path, help="PR 41 public metrics JSON")
    cli.add_argument("--as-of", type=datetime.fromisoformat, required=True, help="Time of last journal entry")
    cli.add_argument("--expires", type=datetime.fromisoformat, required=True)
    cli.add_argument("--figure", type=Path)
    args = cli.parse_args()
    data = forecast(json.loads(args.summary.read_bytes()), json.loads(args.pilot.read_bytes())["report"]["comparisons"],
                    args.as_of, args.expires)
    if args.figure:
        chart(data, args.figure)
    print(json.dumps(data, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
