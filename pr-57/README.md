# SoftWhere • component retention at physical K72

[PR #57](https://github.com/engichang1467/softwhere/pull/57) · [Decision registered before training](https://github.com/engichang1467/softwhere/pull/57#issuecomment-7893382086) · [Run and verification guide](https://github.com/engichang1467/softwhere/blob/839bd142ff45c6fa9bb0a2d1c88d29faafe7bfc5/docs/component-retention-guide.md) · [Nine-page report](component-retention.pdf)

**Keep the frozen selector as the reference.** Matching the penalty to small regions protected more original hits than shuffling the same supervision within each image, map and pick band. Neither seed achieved the required half-point gain in dense mIoU. The two training seeds share a development set. These measurements provide no independent confirmation or batch-one speed claim.

## Reading the evidence

- [Decision](gates.csv), [full scores](scores.csv) and [transitions](transitions.csv) separate total recall from the share of originally hit components still covered. A new hit can replace a lost hit in recall without improving retention.
- [Paired differences](paired.csv) use 20,000 paired whole-scene draws per seed from 2,010 linked groups. The two primary contrasts across both seeds use 98.75% intervals. Secondary intervals are descriptive. [Independent numerical check](independent-check.json).
- [Anchor population](anchors.csv), [anchor verification](anchors-check.json) and [replication](replication.json) cover fit-time data and the shared PR #54 controls. Raw examples and per-image decisions stay private.
- [Training summary](training.csv), [learning curves](learning.csv), [run links and hashes](runs.csv), [timings](performance.csv) and [sampled telemetry](monitor.csv) distinguish the 10 fits from two recovery checks and two cache builds. Timings measure these jobs only.
- [XProf by rank](profiles.csv), [trace coverage](trace-checks.csv) and [profile audit](profile-audit.json) describe all 56 accepted device traces. The four plots per job use the tag in their filename. The dashboard and roofline plots are for rank zero. The other two plots cover all four ranks. A Kineto event warning limits completeness claims about operator attribution.
- [Excluded attempt](excluded-retry.json) and images prefixed `excluded-` document the failed shutdown of the first combined run for seed 43. The clean retry is the only accepted observation for that cell.
- [Aggregate data](study.json.gz) binds the measured revision `b33e9d521ded7521fde754315bff1251884293b4` to all accepted runs. The [reporting revision](https://github.com/engichang1467/softwhere/commit/839bd142ff45c6fa9bb0a2d1c88d29faafe7bfc5) renders the report. Use `sha256sum -c SHA256SUMS` inside this directory to verify downloads. W&B may require project access.

![All registered decision criteria for seeds 42 and 43](01-decision.png)
