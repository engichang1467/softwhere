"""Recreate the public geometry-only comparison from its aggregate evidence."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import blind_figures
from blind_public import restore_display


DIGEST = "99c31c810a8518d5437cd8eccc8a4323cfc33bcccd6b01e392b87ce31686b0bd"


def export(data, folder):
    base, choices, paired = [], [], []
    for seed, result in sorted(data["study"].items()):
        for name in tuple(data["arms"]) + ("frozen", "lookwhere", "grid"):
            a = result["refs"][name]
            base.append(dict(seed=seed, arm=name, dense_miou_pct=a["miou"],
                             crowded_hits=a["covered"], crowded_recall_pct=a["crowded"]))
        for rule in ("retain", "medoid", "spread"):
            a = result["rules"][rule]
            choices.append(dict(seed=seed, rule=rule, total=data["images"], ties=a["ties"],
                                same_across_seeds=data["agreement"][rule],
                                **dict(zip(data["arms"], a["counts"], strict=True)),
                                vs_initial_hits=a["vs_initial_hits"], above_grid=a["grid_pass"],
                                within_initial_recall_tolerance=a["floor_pass"]))
            for key in ("miou","crowded"):
                ci, adj, extent = [a[k+"_"+key] for k in ("ci","adj","range")]
                control = "grid" if key=="miou" else "frozen"
                ref = result["refs"][control][key]
                paired.append(dict(seed=seed, rule=rule, metric=key,
                                   chosen_pct=a[key], neutral_pct=a["neutral_"+key],
                                   change_pp=a["delta_"+key], nominal_lo_pp=ci[0],
                                   nominal_hi_pp=ci[1], adjusted_lo_pp=adj[0],
                                   adjusted_hi_pp=adj[1], tie_min_pp=extent[0],
                                   tie_max_pp=extent[1], reference=control, reference_pct=ref,
                                   vs_reference_pp=a[key]-ref, resamples=data["draws"],
                                   draws_missing_classes=a["incomplete_support_draws"]
                                   if key=="miou" else ""))
    for file, rows in (("references",base), ("choices",choices), ("contrasts",paired)):
        with (folder/(file+".csv")).open("x", newline="") as f:
            writer = csv.DictWriter(f, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    raw = args.source.read_bytes()
    if sha256(raw).hexdigest() != DIGEST or args.output.exists() or args.output.is_symlink():
        raise ValueError("Original aggregate and fresh output directory required")
    data = restore_display(json.loads(raw))
    with TemporaryDirectory(dir=args.output.parent) as root:
        folder = Path(root)/"render"
        blind_figures.render(data, folder)
        (folder/"choice.pdf").rename(folder/"geometry.pdf")
        export(data, folder)
        folder.rename(args.output)


if __name__ == "__main__":
    main()
