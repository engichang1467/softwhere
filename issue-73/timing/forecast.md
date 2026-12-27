# A full frozen #74 replay should fit on the existing TPU

**Projected elapsed time is 61 hours 49 minutes. Allow 73 hours 14 minutes including contingency.** At 06:28:28 UTC on 27 December 2026 the four-chip v6e host had at most 139.13 hours left. That leaves 65.89 hours beyond the planning window. This estimate assumes the same host, unchanged frozen inputs, exclusive accelerator access and a recoverable workspace.

[Timing protocol](README.md) · [Exposure counts](schedule.json) · [Observed timings](measurement.json) · [Time accounting](estimate.json) · [VM lifetime check](replay-window.json) · [Research tracker](https://github.com/engichang1467/softwhere/issues/73)

![Projected scoring time for four frozen checkpoints, with separate baseline, contingency and lifetime totals](forecast.svg)

## What actually ran

The bounded probe ran from 04:47:06 to 06:27:16 UTC on 27 December. Total shell time was **6,010 seconds**. The four rank processes used the same pinned inputs as [the verified smoke](https://github.com/engichang1467/softwhere/pull/84#issuecomment-8112065513) at [23ac2fe](https://github.com/engichang1467/softwhere/commit/23ac2fe92668f21489fb3c3ca9dbc2d50d37d2fd). The frozen protocol used four v6e chips on one host, K72, unpadded scalar decoding, four pairs per rank receipt and update-128 B and D checkpoints for seeds 42 and 43. Runtime packages were PyTorch 2.15.0+cpu, TorchTPU 0.3.0, libtpu 0.0.54 and Transformers 5.27.1. The execution guard required four TPU devices using the tpu_dist backend.

Each checkpoint sampled nine synchronized rounds. Across all four, the probe covered 1,008 directed requests and 13,104 condition outcomes, including 11,676 fresh scalar generations, 1,428 reuses and 26,624 distinct teacher-forced likelihood calls. Verification independently rebound historical inputs, validated every receipt, rechecked first-round smoke overlap across all four fits and ranks and found zero conflicts across 128 active rank receipts. Idle ranks still participated in synchronization. The study lock released and monitoring stayed active. There were no training updates, full-study jobs or new-panel predictions.

| Checkpoint in order | Sampled scoring seconds | Weighted interior seconds per round | Interior minimum to maximum | Estimated full scoring hours |
|---|---:|---:|---:|---:|
| B42 | 1,637.03 | 191.61 | 189.23–193.13 | 17.1633 |
| D42 | 1,331.73 | 153.81 | 149.73–163.28 | 13.7816 |
| D43 | 1,320.00 | 153.16 | 150.61–155.77 | 13.7142 |
| B43 | 1,621.85 | 191.11 | 188.24–195.44 | 17.1158 |

A B pass generates 131,768 sequences from scratch. A D pass generates 101,552 and reuses 30,216 sealed scalar outputs. D's shorter time reflects a different workload. This comparison cannot establish faster question-conditioned inference. It also says nothing about whether the selected patches help grounding.

## How to budget the full job

The forecast covers 1,538 previously used RefCOCO UNC photographs, 5,068 expression pairs, 13 conditions, 527,072 total outcomes and four checkpoints. All 1,070,004 teacher-forced calls are fresh. The model would generate 466,640 new scalar outputs and reuse 60,432 verified outputs. The 384 D anchor regenerations are already counted in the fresh total. The timing sample cannot be resumed as a full study.

| Component | Projected seconds |
|---|---:|
| Synchronized scoring rounds with receipt commits | 222,389.81 |
| Fixed startup, input checks, four restores and releases, shutdown | 98.97 |
| Final receipt verification at full scale | 16.99 |
| Separate CPU rebind and report | 25.45 |
| **Total** | **222,531.23** |

The CPU reporting allowance includes 18.49 seconds measured on a synthetic full-size archive, plus 6.96 seconds to verify real inputs. All other projected timings use the measured historical probe. The expected private batch receipts alone occupy about 200 MiB. This excludes existing model weights and data. The host had 62 GiB free at the check.

**Sensitivity.** Substituting each checkpoint's fastest and slowest sampled steady rounds yields **60.79–63.36 hours**. This is a scenario range. It carries no confidence level. An alternative tail approximation gives 61.84 hours. Three assumptions about relative likelihood-call cost give 61.60–61.74 hours. Six interior rounds per fit do not characterize multi-day drift, all decoder lengths, disk stalls, interruption or contention. These were unprofiled timings. No XProf efficiency claim follows.

**Window.** Add one hour for one recoverable interruption, apply 15% contingency to the combined elapsed time, then add an hour to preserve and verify evidence. The resulting window is 73.24 hours or 292.95 allocated chip-hours. Baseline allocation would be about 247.26 chip-hours including CPU reporting. Even the slowest-interior scenario with the same padding takes 75.02 hours, leaving 64.11 hours at the check. Actual utilization and billed time depend on when the VM is running and how it is used.

The 168-hour FLEX_START lifetime started at 01:36:18 UTC on 26 December. Its derived maximum end is **2 January 2027 at 01:36:18 UTC (07:06:18 IST)**, with automatic deletion. At the capacity check a hypothetical immediate start would have finished near 20:17 UTC on 29 December, or 07:43 UTC on 30 December with reserves. The latest start for the baseline padded window is about **00:22 UTC on 30 December (05:52 IST)**, subject to rechecking lifetime, lock, input pins and scratch capacity. Using the slowest-interior scenario moves that latest start to 22:35 UTC on 29 December (04:05 IST on 30 December). No start is scheduled. Deletion of the host or loss of the private inputs would invalidate the restart assumption.

## Reproduce from public aggregates

These commands need no credentials, private rows, accelerator or model. Use the evidence directory as the working directory and supply a fresh output file.

```bash
uv run --no-project --offline python estimate_replay.py \
  --schedule schedule.json --measurement measurement.json \
  --measurement-sha256 59d3a10eb3112dea3125bba4094baa2a1cb2f4b65e6e80d48dd15ef414b6f55b \
  --output independently-recomputed.json
cmp estimate.json independently-recomputed.json
```

The [full measurement procedure](README.md) describes which steps require private inputs. An independent reconstruction expanded each checkpoint into its actual 323-round schedule and agreed with the weighted calculation. The 40 synthetic timing tests passed. All private receipt data remain outside Git.

| Commitment | SHA-256 |
|---|---|
| Probe registration | `a1815ab053f16236d1c78b815598a5c58f4e8e9023a560b5202104c5f1067299` |
| Private receipt collection | `841c2411768cb78cd38f4928d1cc093731edb7a23a01cb4e4545662132acf0bf` |
| Projection | `a715fb54ba4f1a114e3191921139799da2619dc3cb8f74e5d0799d29073cd46f` |
| Capacity snapshot | `acd1e81706026904058b2612ca6d1d06a97116ec1eaf085382624d7d47409a79` |

**Decision.** Capacity appears sufficient. The scientific comparison is pending. The [separate RefCLEF reservations](https://github.com/engichang1467/softwhere/issues/73#issuecomment-8112777230) still require blinded review and independent releases. Leave the #72 negative findings intact. Neither #80 nor #76 has passed. Training remains paused.
