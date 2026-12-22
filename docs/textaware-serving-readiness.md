# TextAware training, confirmation and serving requirements

These are prospective acceptance checks for the TextAware roadmap. No result from a restored one-update benchmark can establish grounding, answer quality or serving latency. Preserve the original four-arm checkpoints and the untouched confirmation split.

## 5 · Decide whether to finish caption training

Use the development comparison with question-only, dense visual, image-only and matched versus swapped layouts. A drop in training loss, greater layout movement or faster updates cannot justify a 2,000-update run on their own. If the native selector shows a consistent matched-site benefit on target hit **and** exact answers in both seeds, check it against the donor control. If this fails, investigate the failure mode with frozen weights. Any change to the supervision mix starts a separate protocol.

Before extending an eligible arm, verify its full optimizer, data position, sample order, schedule, token counts, clipping, reproducibility and restore path on four ranks. Budget 1,872 more updates for each of eight 128-update caption pilots, or 14,976 total. At 256 samples per update that represents 3,833,856 additional training exposures. Measure A, B, C and D separately. Include startup, recovery, validation and checkpoint costs and compare with remaining capacity before training. Count exposures and unique examples separately.

### Current decision after the localized pilot

[Caption replay](https://github.com/engichang1467/softwhere/pull/60#issuecomment-7921860286) and [localized supervision](https://github.com/engichang1467/softwhere/pull/61#issuecomment-7932468034) each passed zero of eight adjusted development tests. On 64 paired images the localized model answered 51 and 43 questions correctly out of 128. With swapped sites it answered 52 and 41 correctly. Matching won just one additional target hit per seed. Repeating a question with different patches changed responses but gave no reliable advantage in choosing the right answer.

**Hold stages 5–8.** Do not consume the fresh panel or allocate extra hardware. The [raster-order diagnostic](https://github.com/engichang1467/softwhere/pull/63#issuecomment-7932940328) tests answer likelihoods on the same development images. Even a positive result cannot meet the free-answer requirement.

The [native restore comparison](https://github.com/engichang1467/softwhere/pull/62#issuecomment-7933075596) found two repeatable endpoints, one on first use and one after warmup. Each seed changed 22 of 7,377,008 parameter values, with a largest absolute change of 1.86 × 10⁻⁹. No audited patch IDs or teacher-forced predictions changed. The original bitwise criterion failed. To locate the first difference, repeat the cold and warmed comparisons with per-rank digests of forward logits, gradients before and after reduction, AdamW moments and the final state. Keep that instrumented diagnostic separate from timings. No claim about the cause follows from these observations.

### Capacity check using the eight measured fits

The [published update blocks](https://raw.githubusercontent.com/engichang1467/softwhere/1e590bf72cc991b670a2a1b88fc0d11d2151f3d0/pr-59/update-blocks.csv) give four equal blocks per arm and seed. For each of the eight fits, multiply the mean update seconds by 1,872 and divide by 3,600. Add the results because one workload uses all four chips. No repeat of Stage 1 is included.

| Arm | Seed 42 s/update | Seed 43 s/update | Remaining hours | With 20% allowance |
| --- | ---: | ---: | ---: | ---: |
| A | 27.886 | 27.666 | 28.89 | 34.66 |
| B | 29.863 | 29.902 | 31.08 | 37.29 |
| C | 27.950 | 27.684 | 28.93 | 34.72 |
| D | 29.743 | 30.017 | 31.08 | 37.29 |
| **All eight fits** | — | — | 119.97 | 143.96 |

That is 479.9 chip-hours of step time and 575.9 chip-hours with the same allowance as [the pilot](https://github.com/engichang1467/softwhere/pull/59#issuecomment-7918092376). Using only the last 32 updates to project the remaining work gives 120.16 hours or 144.19 hours including the allowance. Both estimates assume stable performance. Extra checkpointing, retries, evaluation, independent confirmation and studies on fresh data need explicit budgets. The allowance is a planning assumption. Do not apply a speedup observed on one C update to all four arms.

## 6 · Confirm on new grounded pairs

Before reading any new answers, freeze the pipeline, model, seeds, K72 rule, prompts, target definition, answer normalization, stopping policy and analysis. Exclude training and development relatives by source, image and near-duplicate cluster. Require distinct visually verified answers, region disjointness, paired unambiguous questions and human review. Keep the same question at the decoder when exchanging selector outputs. Use all pairs including unchanged selections and blanks.

Use a separate power analysis from development pair disagreements and the registered minimum of 200 independent images. Do not count the two questions as independent or combine seeds. For both training seeds, evaluate C minus A and C matched minus C swapped on target hit and normalized exact accuracy. With 20,000 paired whole-image resamples, require positive lower limits from two-sided 99.375% intervals for all eight comparisons. Use the largest planned sample requirement among comparisons. A power target for one contrast does not guarantee the same power to pass all eight. No tuning after unsealing. Keep B and D secondary.

### How many fresh images would be needed?

The [development estimator](../textaware/paired_stats.py) uses the mean rate of disagreements between question outcomes and the number of independent **images**. The largest observed rate was 36 of 128 answers across 64 images. Its 95% upper Wilson estimate gives a variance proxy of 0.40134. Compare two planning assumptions for the same eight adjusted tests.

| Assumed improvement over zero in every test | 80% power per contrast | Allow 2.5% chance of missing each effect |
| --- | ---: | ---: |
| 2 pp | 12,831 | 22,111 |
| 3 pp | 5,703 | 9,827 |
| 5 pp | 2,053 | 3,538 |

Each cell counts distinct fresh images with two questions apiece. Calculate `ceil(variance_proxy × ((z(1 − 0.025 / 8) + z(power)) / gain)²)` with gain as a fraction and z the standard normal quantile. Take the maximum across the eight contrasts and the original floor of 200. The last column uses power 0.975 for each contrast. By a union bound, eight miss probabilities of at most 0.025 sum to at most 0.20 regardless of dependence. This addresses the requirement to pass **all eight**.

These are normal approximations for planning. The pilot did not establish the assumed gains across all tests. A small development panel and a variance proxy cannot guarantee actual joint power or bootstrap coverage. Recompute the design with an independent pilot and a frozen minimum useful gain before collecting a confirmation set. Do not change the registered tests or the 200-image floor on these estimates alone.

## 7 · Prove vLLM-TorchTPU parity before timing

The [TorchTPU support matrix](https://docs.vllm.ai/projects/vllm-torchtpu/en/latest/user_guide/supported_models/) distinguishes tested checkpoints from examples. A recipe for a Qwen family member does not establish support for this custom Qwen3-1.7B decoder on a four-chip v6e. Run in an isolated environment with a separate version lock. Pin the Qwen and vision revisions, tokenizer, selector, question projection, connector, decoding code and runtime flags.

### Compatibility audit for the four-chip pilot

The [training lock](../uv.lock) used for these measurements has SHA-256 `9e51a8e4b2d541af708aa2d24081a08259f66a70656afb792291dcd01be81223`. The measured environment contained PyTorch 2.15.0+cpu, torch_tpu 0.3.0, libtpu 0.0.54, Transformers 5.27.1, Ray 2.61.0, W&B 0.31.3 and XProf 2.24.3. No vLLM stack was installed there. The roadmap’s [vLLM-TorchTPU v0.34.0 dependencies](https://github.com/vllm-project/vllm-torchtpu/blob/v0.34.0/pyproject.toml#L30-L80) pin PyTorch 2.13.0, torch_tpu 0.2.0 and libtpu 0.0.50. Never change the tested training environment in place.

| Requirement | Native reference | Evidence still needed on the serving engine |
| --- | --- | --- |
| Model identity | [Qwen3-1.7B](../textaware/config.py) and [tokenizer](../textaware/data.py) share revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`. Match each arm’s checkpoint digest from its verified run. | Check conversion, vocabulary, template, marker ID, padding and precision before scoring. |
| A and C, MLP | [One image marker](../textaware/model.py) becomes K positions. K16, 72, 128 and 136 add 15, 71, 127 and 135 positions. | Start with an explicit-ID [multimodal adapter](https://github.com/vllm-project/vllm-torchtpu/blob/v0.34.0/src/vllm_torchtpu/runner/tpu_runner.py#L4138-L4177). The pinned [prompt score code](https://github.com/vllm-project/vllm-torchtpu/blob/v0.34.0/src/vllm_torchtpu/runner/prompt_logprobs.py#L113-L120) skips requests without prompt token IDs. Embeddings alone are insufficient for that comparison. |
| B and D, gated | [The gated layers](../textaware/flamingo.py) read separately masked media. The text length stays fixed. | Check per-request media and offsets on prefill, decode and restart. The pinned [attention implementation](https://github.com/vllm-project/vllm-torchtpu/blob/v0.34.0/src/vllm_torchtpu/layers/adapter/attention.py#L963-L969) and [KV-cache manager](https://github.com/vllm-project/vllm-torchtpu/blob/v0.34.0/src/vllm_torchtpu/runner/kv_cache_manager.py#L494-L503) reject encoder–decoder attention on that path. Test the custom visual operation independently. |
| Scoring | [Offline replay](../textaware/offline.py) disables caching, forbids generating the image marker and uses at most 16 new tokens. Reference scores include the first answer token and exclude EOS. | Save raw completion IDs, EOS versus length truncation and each token’s score. Existing decoded text cannot establish the same stopping behavior. |

### Native reference tests

Run `uv run --no-sync python -m pytest -q tests/test_textaware_serving_reference.py` in a locked CPU test environment with the TextAware dependencies. These 16 checks use synthetic embeddings and a tiny random Qwen3 model. They exercise all four budgets, both connectors, nonzero gates, marker insertion with mixed padding, independent unpadded likelihoods, identical prompts with different images, batch reversal, invalid markers and greedy token parity under reordering. They do not load a production checkpoint or start a server.

### Serving acceptance tests

| Check | Positive case | Negative control |
|---|---|---|
| MLP prompt | Use explicit token IDs with precomputed visual embeddings. Limit [embedding-only prompts](https://docs.vllm.ai/en/stable/features/prompt_embeds/) to a separate generation check. Replace exactly one marker with K projected tokens, adding K−1 positions. | Missing or duplicated markers, shifted positions, reversed sites and attendable padding must be caught. |
| Gated attention | B and D need a separate [multimodal integration](https://docs.vllm.ai/en/stable/contributing/model/multimodal/) with the learned per-layer gates, attention offsets and visibility masks. | Swapping a gated model for MLP token insertion must fail architecture validation. |
| Numerical parity | Check all four K values 16, 72, 128 and 136. Require exact prompt IDs, masks, positions, selected IDs, media values and greedy IDs through natural stopping. Compare finite next-token logits and both reference and foil log probabilities at every supervised position. Agree on tolerances before timing. | Mixed lengths, reversed batch order, text only, identical prompts on different images, rare multi-token answers outside top log probabilities and truncated outputs. Missing low-probability tokens invalidate scoring. |
| Caching | Establish uncached parity before incremental decoding, then test [prefix caching](https://docs.vllm.ai/en/stable/design/prefix_caching/) in isolation. | Alternate images, questions, checkpoints, connector state, layouts and K at identical text prefixes. Any cross-request reuse that changes an output fails. |

Keep prompt embeddings on a trusted internal path. Verify that the TPU plugin actually supports the inputs and score retrieval. Do not emulate missing token probabilities. Compare the native and serving engines at matched precision. Report cold compilation, warm decoder time, time to first token, tokens per second and total request p50/p95 separately. The primary speed measurement includes preprocessing from a decoded image, selection, extraction, connector, prefill, natural generation and return to the host. Use the registered four paired sessions of 1,024 requests in 32 blocks. For each session require a p50 ratio of at most 0.95 and at least 25 strict block wins per session against every named control. Report answer lengths and quality alongside speed. Capture profiles outside timing.

## 8 · Scale only after the earlier checks pass

First match native log probabilities, masking, realized K, rewards, advantages and one update against a single group of eight rollouts. Account separately for prompt construction, rollouts and training. Compare quality at equal exposure and time to the same quality before claiming sample efficiency. Validate one sharded training and recovery step, including optimizer moments, dataset cursor and no duplicate shards, before adding TorchTitan or TPU Sync. Then test veRL orchestration with pinned policy versions and group identities. Isolate each integration. A one-host Ray result gives no evidence about multi-host recovery or rollout throughput.
