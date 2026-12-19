# SoftWhere PR 47 · Border-constrained gap-8 at 72 patches

[Results and discussion](https://github.com/engichang1467/softwhere/pull/47) · [16-page report](softwhere-pr47.pdf) · [Registered protocol](https://github.com/engichang1467/softwhere/pull/47#issuecomment-7872721374) · [Tested source](https://github.com/engichang1467/softwhere/tree/c337986e6571f2624148ec53d4bdaf72ad0fcc43) · [Integrity manifest](SHA256SUMS)

**Retain the existing default.** On the reused development partition, limiting new admissions on the outermost ring slightly raised pooled pixel mIoU over unrestricted gap-8 in both seeds. It recovered none of the 308 and 315 crowded native hits previously missed by gap-8. The grid comparison changed sign between seeds. Both coverage and external superiority are required for adoption.

The [chronology check](https://github.com/engichang1467/softwhere/commit/e0ca69ac79a90c6fe0ade12669c796c2d14b451b) was added after measurement. Both the original and stricter analysis produced the same [quality file](quality.json) with SHA-256 `15df448413986de40f1e1e4c6248906a4a6e5dde85bb69ebda5602270b40408f`. The measured code and decision rules stayed fixed. Timing windows use a common monotonic clock on a single host boot. Warmups and profiling lie outside those windows.

## Recompute and audit

Run the standard-library check from a clean copy of this directory using Python 3.12 or newer. It recomputes decision thresholds, verifies aggregate identities across JSON and CSV files, checks paired block medians against the latency summaries and verifies every hash in the manifest. Keep assertions enabled. A valid report can document a failed research criterion.

```bash
python3 verify_release.py
```

The PDF and 16 numbered figures derive from these aggregate files. To regenerate them in a separate, writable directory, copy the public bundle there and use the following command. The originals are pinned by checksum. Fonts, renderer versions and creation metadata can change the output bytes.

```bash
uv run --no-project --with numpy --with matplotlib --with reportlab --with pymupdf python render.py
```

[The experiment protocol and commands](https://github.com/engichang1467/softwhere/blob/c337986e6571f2624148ec53d4bdaf72ad0fcc43/docs/dense-border.md) describe full reproduction on a prepared four-chip host. The score and latency runs used the locked TorchTPU environment. The analysis and audit ran on the same cloud host using a separate CPU environment. See [runs.csv](runs.csv) for exact code revisions, launcher wall time, lockfile digests, completion receipts, W&B runs and XProf downloads. [groups.json](groups.json) maps roles to this study's suffixes. Reusing the original run names for a fresh replication would collide with archived groups.

The public summaries contain only aggregate observations and hashes. Repeating the bootstrap and the per-image checks requires authorized access to the original masks, layouts, grouped data manifest, profile receipts and private shards. The study used a fixed split of ADE20K training images with 15 exclusions, 18,176 prior probe-fit examples and 2,019 calibration examples in 2,010 scenes. The two selectors, readouts and eight policies were evaluated without training. The official validation split and COCO-Stuff were kept outside this study.

## Where to find each result

| Evidence | Files and interpretation |
|---|---|
| Primary analysis | [quality.json](quality.json) contains the decision, authenticated inputs, frozen head and probe hashes, scene digest, two seeds, both physical batch sizes, timing, rotation and repeat checks. [checks.csv](checks.csv) lists each required comparison. |
| Estimates | [intervals.csv](intervals.csv) contains 600 estimates and nominal 95% paired intervals. Each seed and shape has two mask readouts and four component measures. Each measure has eight levels in percent and 17 contrasts in percentage points. The interaction is the cap gain for SoftWhere minus the cap gain for matched LookWhere. |
| Absolute outcomes | [layouts.csv](layouts.csv) gives the geometry, one- and two-hit recall, pooled pixel mIoU and B8/B1 differences. [turnover.csv](turnover.csv) gives the gains and losses against unrestricted gap-8. |
| Layout changes | [migration.csv](migration.csv) gives counts at each ring, and selection frequency per available cell. Binding, changed slots and changed sites are totals repeated across rings. Do not sum those columns across depths. A site is new if it appears in the capped set only. This does not pair each new site with a particular removal. |
| Post hoc diagnostics | [spatial.json](spatial.json) and [feasibility.json](feasibility.json) report aggregate B8 frequency maps, exact three-way intersections and individual reachability of missed components. [spatial.py](spatial.py) and [feasibility.py](feasibility.py) use the private archive. |
| Live inference | [requests.csv](requests.csv) has request percentiles per policy and session, first warmup timings, medians by rank, B1 mIoU on the timed subset and parity checks. [blocks.csv](blocks.csv) preserves the original block index and actual execution slot, rank, all block medians and tails. Monotonic start and end offsets are relative to the very first block and appear with its raw shard digest. The public check runs through all 128 windows in registered order and rejects overlap. Indices start at zero. |
| Speed rule | [ratios.csv](ratios.csv) distinguishes the ratio of pooled medians used in the decision from the median of paired block ratios. The interval is for the latter. A strict win means the candidate had a lower median in that block. Every external comparator must meet the speed criterion independently. |
| Monitoring | [measurements.json](measurements.json) includes the run configuration, metrics, W&B verification counts, hashes, XProf summaries and monitoring windows. [profiles.csv](profiles.csv) has all 48 XPlane summaries. [telemetry.json](telemetry.json) contains sorted per-job tpu-top samples. |
| Independent audit | [independent.py](independent.py) reconstructs components, bootstrap statistics, timing and chip rotation from private measurements. [independent.json](independent.json) contains audit errors, interval counts and cross-session checks. |

## What the numbers measure

- `score` uses B8 per chip. `single` scores the full set at B1. The balanced sparse readout at B8 is primary. The dense-trained readout and the B1 scores are sensitivity checks. One different pixel anywhere changes a full-mask digest. Pixel mIoU excludes void pixels and classes with zero pooled union.
- The paired whole-scene bootstrap resamples the same 2,010 scene groups 20,000 times with RNG seed 42. It pools numerator and denominator counts for each draw. Scenes with no eligible components remain in the sampling frame. Report each seed separately. The intervals are nominal and the two heads share images.
- The crowded set has 8,489 four-connected components in 810 images. The eligible set includes it and totals 10,615 in 1,356 images. Components span 3–25 patch cells. The 64 anchors are identical across native, unrestricted and capped variants of the same selector. The eight replacements exclude all original 72 sites. Ring zero refers to the transformed 37 × 37 crop.
- In `spatial.json`, a component's depth is its minimum cell depth. The 3+ bin includes all deeper components. Extra hits count only components missed by the anchors. In `feasibility.json`, `three_way` uses the index 1 × native hit + 2 × unrestricted hit + 4 × capped hit. The missed native population consists of bins 1 and 5. Only bin 5 is restored. For that population we test alternatives in order, excluding the original sites, then cells within Chebyshev distance one of any anchor, then ring zero when the allowance is zero. A remaining cell is individually legal before greedy filling. Feasibility does not imply that multiple components can be jointly reached, or that a cell maximizes the greedy score. The steps table tracks legality through all eight observed capped choices. Its histogram counts legal opportunities up to selection or exhaustion. A missed component counted as open_last retains a legal option at decision eight. A tie means that a missed component had a legal cell whose nearest-site distance equaled the winning distance at least once. These are properties of the observed ordering. Changing an earlier pick could change all later ranks. Labels enter only this post hoc evaluation.
- A is the original assignment (`same`). B is the rotated assignment (`rotate`). Execution order was 42 A, 42 B, 43 B, 43 A. Each session uses 32 blocks of 32 recipients for eight policies. Across sessions 32,768 timed requests reuse 1,024 distinct scenes. Each policy has 28 warmups per rank in each session. The request boundary starts with decoded host RGB and ends after synchronization with the 518 × 518 mask back on the host. Decode and network costs are outside the measurement. All stalls are retained.
- Four ranks score in parallel via Ray-cached input. Live timing activates only one chip per block. Four ranks profile concurrently in a separate B1 capture with three warmups and five active steps per rank. The 24 unnumbered PNGs are the dashboard and roofline exported from rank zero for every execution job, including four preflights. Use the W&B summary artifact linked in the PR to download all four ranks. Replay throughput counts recipients processed through all eight policies, separately from request latency.
- `tpu-top` rows follow display order. The measurement bitmask denotes the active ranks in the job log. Do not infer a mapping from display row to PCI device. Occupied HBM is distinct from HBM bandwidth demand. XProf and the slower external sampler observe different time windows. No causal performance claim follows from the profile windows.
- Two preflight replays used 259 recipients each. Two preflight timing sessions used 16 recipients each. These four jobs are excluded from performance and quality decisions. The numbered figures, deployment checks and paired inference estimates use the eight full jobs only.

## Rechecking the private archive

With this directory under `personal/border47/release` inside the prepared checkout, run the command below under the CPU environment with the repository and `lookwhere` imports on the Python path. The final argument must be a new private output path. The command reads the existing archives and does not launch a TPU experiment.

```bash
d=personal/border47/release
PYTHONPATH="$PWD:$PWD/lookwhere" SOFTWHERE_BACKEND=cpu UV_PROJECT_ENVIRONMENT="$PWD/personal/cpu" \
  uv run --no-sync python "$d/independent.py" "$d/quality.json" "$d/groups.json" personal/border47/reaudit.json
```
