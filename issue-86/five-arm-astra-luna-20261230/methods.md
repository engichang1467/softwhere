# Reading the five-arm evidence

This public release accompanies [Issue #86](https://github.com/engichang1467/softwhere/issues/86) and its [prospectively locked protocol](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8211433364).

## Population and scope

The study used public [Open Images annotations](https://storage.googleapis.com/openimages/web/download_v7.html) from Google LLC under CC BY 4.0. The [release](https://storage.googleapis.com/openimages/web/factsfigures_v7.html) lists individual photographs as CC BY 2.0, with a disclaimer. Attribution records and transformations are retained privately. We removed image metadata, capped the long edge at 640 pixels and drew a one-pixel magenta rectangle per marked offer. No photos or individual expressions are distributed.

The roster excludes every recorded candidate image from both preceding Open Images pools, including candidates that did not reach inference, and all their credited profiles. Stored normalized and original digests were compared with the earlier public datasets. A 17 × 16 grayscale thumbnail supplies 256 horizontal-comparison bits for a near-duplicate screen. The minimum distance across selected and earlier fingerprints was 36 bits. No protected roster was opened. We cannot rule out unseen duplicates or overlap with provider pretraining.

Two visual eligibility reviews by different AI agents screened for wrong labels, unclear references, extra instances, identifiable people, sensitive content, composites and misleading negatives. Other source checks included image-level positive labels, manual xclick provenance, individual licenses and direct verification of named box coordinates. Partially clipped and occluded objects could be retained if still distinguishable. The edge indicator concerns the relevant object class in the image, which can also include instances outside the proposed pair.

We prioritized previously underrepresented validation and test sources, visually credible appearance cues and mixed object pairs. We also kept challenging boundary and multi-instance cases. This purposeful sampling changes trigger prevalence. A comparison of unadjusted rates across different studies cannot identify a model improvement.

## Where the words came from

Each photo has two supported expressions that refer to opposite boxes. Its third expression is unsupported. The answers were frozen independently of Luna and Astra inference.

- Spatial descriptions refer to positions or isolated extreme centers on one axis. A marked foil is the other real object.
- The size control uses apparent projected size on two unoccluded objects when annotated area differs by a factor of at least 2.5 and the larger occupies at least 3.5% of the frame. Box area can differ from visible object area.
- Category-only prompts use distinct classes. Reversed-relation challenges deliberately contradict the visual ordering of the referenced objects.
- For repeated classes, a verified absent label supplies a negative when available. Otherwise the description deliberately underspecifies which instance to choose. Missing annotation alone never defines absence.
- Three exact color or material phrases from Pont-Tuset et al., [Connecting Vision and Language with Localized Narratives](https://google.github.io/localized-narratives/) (CC BY 4.0), met the synchronized location and screening rules. This is too small to support a natural-language claim. The rest of the wording was constructed. There were no newly collected human ratings.

## How to verify the release

The files can be checked on an offline machine using standard Python 3.11 or newer. Start with the three commands in the main report. The public files include two geometric decision implementations, exact binomial tests, grouped photo counts, paired resampling distributions, full subgroup totals, public study and allocation protocols, and a manifest. They support independent aggregate reanalysis. They omit raw provider traffic, credential identifiers, precise private source mappings and individual judgments.

The D versus B exact test selects one trigger per photo, using the smallest seeded priority before any Astra inference. The signed direction is the error in D minus the error in B. Less than zero favors the corroborated policy. A lost good target counts as one error and a prevented false approval saves one. Only discordant photographs contribute a sign to the exact test.

The 20,000 bootstrap draws keep all six offers together. They sample within source split and edge strata and describe error-rate changes over the whole panel, conditional on these data and routing decisions. Shared wording and shared model errors can limit the independence assumption. The same-cluster deletion analysis is a robustness check. No secondary comparison, bootstrap interval, cost scenario or post hoc subgroup can replace the primary criterion.

The standalone C price adds just the Astra location call on narrow cases. D also includes a marked evaluation of each proposed box. E reuses those calls and adds the rest of the broad conflict list. A provider unit is counted once in actual spend even if several policies consume its response. Exact decision ties count as priced but unresolved responses. The client reserves the worst allowed charge before dispatch and keeps the maximum reservation on a transport loss. No billable call is retried.

## Five-agent review

Sagan reviewed matched testing and conditional uncertainty. Hegel checked decision logic and nested approval sets. Descartes reviewed cost accounting, exposure limits and shared dispatch. Carson examined source selection and language provenance. Planck challenged the transfer claims and design. All five supported visual eligibility review. These names are AI-agent aliases. Their reviews cannot be counted as independent human judgments.

The project used the existing cloud host for CPU work and the authorized OpenAI project for inference. No TPU experiment, training, private review-panel use or default change was part of this study.

## Interrupted clean point

The [prospective continuation](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8212080441) binds a read-only snapshot of the original ledger and the exact attempted and untouched task sets. The initial handler stopped on an answer-validation exception. Its secondary failure left the reservation without a terminal record. The exact original cause and usage are unavailable. The derived ledger preserves every original row and includes the maximum permanent debit for that single identity, without a repeated request.

Every one of the 5,145 existing identities failed synthetic redispatch attempts. In all 36 combinations of marked responses, the missing clean point produced no operational approval or Astra eligibility. The five-arm comparison remains descriptive. An optimistic bound cannot authorize research release.

The anonymous sensitivity calculation uses a deliberately conservative outer envelope. Each missing signal may add, remove or replace a primary case on a photo. For the full-panel D-minus-B contrast, each missing expression can move the difference by at most one error if the full set of possible conflicts remains below the quota. The replacement logic is never used to invent labels or change the observed data.

If an additional reply is unusable, its maximum remains permanently reserved. Stage costs cover only confirmed usable or exactly tied receipts. Maximum exposure is separate. The assignment ledger counts each primary photo once, while all five ordinary error totals include every offered candidate.

