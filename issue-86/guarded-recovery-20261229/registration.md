<!-- softwhere-guarded-validation-preregister-20261229 -->
## Issue #86 · Independent photo validation of guarded recovery

**Registered before new inference on 29 December 2026.** Test one claim. Does a second opinion recover useful approvals that Luna's point-in-box rule withheld, without adding false approvals? The [four earlier recoveries](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8191440715) motivated this test. None of those photographs or outcomes will enter the analysis. The change is additive. Retention of prior approvals is an implementation check. Newly approved probes measure the empirical risk.

### Issue #86 · Cost and stop rules

The owner approved a separate **$8.00 cumulative client cap** for this public development study. At the [previous receipts](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8187664640), an illustration with 56 eligible expressions and three disjoint recheck lists costs **$2.90**. Filling the maximum disjoint lists projects **$5.43**, or **$6.52** at 20% higher usage. These estimates conservatively ignore savings from identical wording and list overlap. They exclude infrastructure, tax, agent work and any account-specific pricing. They do not guarantee completion.

| Stage | Luna requests | Astra requests |
|---|---:|---:|
| Describe, one per distinct wording | 397 | 0 |
| Prior for Verify, clean Locate | 1,024 | 0 |
| Independent clean point, prior hidden | 1,024 | 0–336 |
| Verify both marked offers | 2,048 | 0–672 |
| **Total billable requests** | **4,493** | **0–1,008** |

Use [Luna Decisions](https://developers.openai.com/api/docs/guides/decisions) for wording and Luna Verify. Use synchronous Responses for both models' points and Astra Verify. Models are `gpt-6-luna` and `gpt-6.3-astra`. Standard uncached input/output per million tokens is $0.10/$0.50 and $8/$40 respectively. Decisions charges input only. Count cache reads and writes once at [published rates](https://developers.openai.com/api/docs/pricing). Each Responses request gets a separate input-count preflight, low reasoning effort, a 4,096-input limit and a 2,048-output ceiling. Log usage in integer nanodollars. Reserve the largest allowed charge including possible cache writes before each billable request, including simultaneous holds for up to four workers.

Stop before the next dispatch on insufficient funds, unexplained spend, an unverified receipt, model drift within endpoint, duplicate work, invalid geometry, routing leakage, incomplete output or inconsistent hash. No replay of paid work. Prices for schema-valid exact tied Decisions are retained, the answer stays unresolved, and the task is never retried. A tied Verify does not approve an offer. A tied Describe receives the low-margin flag alone for its wording. No interim effectiveness checks, sample expansion or outcome-driven exclusions. An incomplete study has no winner.

### Issue #86 · Source, rights and limits of independence

Use **512 fresh photographs**, 121 validation and 391 test, from [Open Images](https://storage.googleapis.com/openimages/web/download_v7.html), accessed via the [CVDF mirror](https://github.com/cvdfoundation/open-images-dataset). Google LLC provides the annotations under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Each included photograph has an individual [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) entry and attribution in the release manifest. The release does not warrant every underlying license. Preserve the credits and modification records privately. Publish aggregates and diagrams only.

- Use [manual xclick annotations and explicit human image labels](https://storage.googleapis.com/openimages/web/factsfigures_v7.html). Require zero rotation and two disjoint, positive-area boxes. Exclude depictions, groups, truncation, inside flags and conflicting subclasses. Keep visible partially occluded instances as a challenge, flagged in 88 photos. Report a separate unoccluded sensitivity. The class count, extreme position and identity must be consistent with the annotated instances. Never infer absence from a missing label.
- The screen excluded people-related and sensitive metadata, then visually checked candidates before locking. Of 1,405 staged, 35 failed annotation checks, 846 additional photos failed the visual or semantic screen, and 12 qualifying candidates were left unused. Use one photo per credited source profile. Compare normalized raster hashes and perceptual fingerprints with the public study pools, including the 10, 100 and 64 earlier development photos. Require at least 33 differing horizontal-comparison bits. No access to protected RefCLEF records, original review votes, reserves or test panels. This does not certify absence of duplicates in private rosters or model pretraining.
- Human annotations predate this experiment. The research team constructed expressions deterministically from the annotations and screened their suitability before inference. These are **independent object references with constructed language**. They do not supply independent human judgments of the wording. The selection is purposive and emphasizes spatial expressions.
- Strip metadata, resize to a maximum edge of 640 pixels and render at most one magenta outline for Verify. Send only public task inputs through the existing project endpoint. No invitation links, external hosted image URLs, personal records, Batch uploads, private images or training data. Responses use `store=false`. The project uses standard [data controls](https://developers.openai.com/api/docs/guides/your-data), which can include up to 30 days of abuse-monitoring retention and exceptions. No assertion of zero retention or region-specific processing.

| Stratum | Photos | Supported expressions | Challenge expressions |
|---|---:|---:|---:|
| Ordinary | 256 | 512 | 0 |
| Repeated class, one underspecified prompt | 128 | 128 | 128 ambiguous |
| Explicitly verified absent class | 128 | 128 | 128 absent |
| **Total** | **512** | **768** | **256** |

Two offers per expression give 2,048 binary judgments. The intended target is accepted for each of 768 supported expressions. The 1,280 probes consist of 768 wrong boxes, 256 ambiguity offers and 256 absent offers. A wrong approval and a withheld target each cost one error. Use native integer pixels with inclusive top/left and exclusive bottom/right. Titles and identifiers never enter the prompts. Freeze randomized box order separately from the answer key. For 435 same-class pairs use left/right or upper/lower wording on the most separated axis. For 45 scenes with more instances use the separated outermost pair. For 32 mixed-class scenes use distinct object names.

### Issue #86 · Blinded routing and matched controls

1. Freeze Luna wording and screening points. Reuse identical text-only requests across pictures. Rank the four [earlier flags](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8185144179) by count, breaking ties by a frozen hash. Flags are a nonunique screen point, wording confidence below 0.80, probability gap below 0.25, or paired unique points within 3% of the image diagonal.
2. Obtain a separate unmarked point without the prior, then Luna Verify on each candidate with the same earlier screening prior as the [original experiment](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8185295373). The strict baseline accepts a box only when Luna approved it and its separate unique point is inside it.
3. A prompt qualifies only when Luna gave a unique point, approved at least one box excluding that point, and **neither box survived**. Set K to the smaller of eligible count and 112. Use the frozen random ordering restricted to eligible prompts. Leave unneeded slots unused. Overflow makes the study descriptive only. Freeze K, top-K uncertainty, top-K uniform and the deduplicated union before any Astra request. Publish their aggregate counts and hash. Never pass answer keys, source labels, private costs or Astra outcomes to the router.
4. Obtain one Astra clean point and two Astra Verify responses per union member. The clean point is independent of the Luna prior. Both models' Verify calls see that same prior, a potential source of correlated errors. Keep existing approvals. Restore only a raw Luna-approved box with Astra approval and Astra's unique point inside that same box. Never reverse a free-point abstention or switch to an unapproved sibling.
5. Compare full replacement on each of the three lists and the same guarded rule on both control lists. Compare K complete bundles per list and actual dollar expenditure separately. For a dollar sensitivity, take the longest whole-bundle prefix without skipping in each ordering at the minimum realized list cost and at $1.69, each capped at K. An exact expected uniform **guard** effect is identifiable if all eligible prompts were observed. Full replacement off the union is unknown. Do not claim an all-Astra score or an exact expected random full-replacement rate.

### Issue #86 · Primary decision and uncertainty

**Sole primary contrast** is guarded minus strict Luna errors per 2,048 offers across every photo. Negative favors recovery. Keep both expressions and offers paired. Resample 256/128/128 whole photos within the three strata, ordered by opaque scene key, 20,000 draws with Python Random(42) choices and linear percentile interpolation. Report 95% and 97.5% intervals. Secondary list comparisons are conditional on the frozen lists. No re-ranking into unmeasured Astra responses. Show leave-one-photo-out range and results by task, layout, occlusion and source split.

Advancement to further research requires **all** of the following.

- At least 11 distinct net-improved photos, zero new probe approvals and zero lost supported approvals. Under zero harm this requires at least 11 saved errors, or 0.537 percentage points.
- The 97.5% interval for the error-rate difference ends strictly below zero. For corroboration with sparse counts compute the product of (1 − Dᵢ/2) for photo-level guarded minus strict error differences Dᵢ between −2 and 2. Require a product of at least 40. Under independent photo units with mean change at least zero, the product's expected value is at most one by the arithmetic–geometric mean inequality. This is a one-sided 0.025 bounded-mean check. Shared wording and common model errors can weaken independence.
- No overflow, missing outcomes or broken commitments. If no harms occur, report the one-sided 97.5% binomial upper bound across all photos and separately among eligible and changed photographs. Small conditional denominators do not establish safety. Zero changes provide no evidence for a benefit.

Under independent planning scenarios, a 3.125% repair-only photo rate gives a 92.58% chance of 11 or more improvements with zero harms if harms never occur, 81.47% at 0.025% harm and 55.50% at 0.1% harm. At 2% repair and no harm the chance drops to 44.73%. These scenarios exclude resource and quota failures.

All five agents contributed to design and independent checks. Publish the results, including failures, figures, PDF and a verifiable aggregate package here. This development approval leaves [Issue #73](https://github.com/engichang1467/softwhere/issues/73) D1–D4, [Issue #80](https://github.com/engichang1467/softwhere/issues/80), [Issue #76](https://github.com/engichang1467/softwhere/issues/76), [Issue #74](https://github.com/engichang1467/softwhere/issues/74), [Issue #77](https://github.com/engichang1467/softwhere/issues/77) and production defaults unchanged. No training or historical replay.

### Issue #86 · Frozen commitments before inference

| Object | SHA-256 |
|---|---|
| Blinded panel | `604098c1eb62c7dfdeda03bfcda054916351f265c7499c60e62ac44e2ca140ee` |
| Independent reference key | `6443292e5aac08305c98036f35cfe61ecd1b186b3ab546016a6ff7ebfa4d939f` |
| Study code and protocol manifest | `1a8f4d5e0e59620a5841921ce1fc6a93637b4e7bb4fc619bb470e38742fb5d92` |
| Luna execution order | `fbe7fb14bb1a48798250ffed506b95ae35a44a000d2f8554ee97ce28ea489ffb` |
| Study identity, including data commitments | `5a3baae50b0f30542361d8fe81b03c12b2d6d5ff3c0c03a54ef48d41f3e16895` |

Preflight verified 7,565 distinct possible request templates offline. Both implementations agreed on 1,024 geometry cases. The first synthetic interval check exposed a draw-order mismatch between implementations. We fixed this before registration and verified all 20,000 paired draws on both a passing case and a harm case. No endpoint requests occurred during these checks.
