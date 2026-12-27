# RefCLEF UNC training membership

**The published training projection matches the canonical UNC training records.** There are 17,978 photo IDs, 87,860 original targets and 108,652 occurrences of processed expressions. A split-label check flagged 1,195 training photos reused under another assignment. Excluding every such photo leaves **16,783 training-only IDs**, 80,000 targets and 97,639 expressions. A match on training records alone cannot certify an independent evaluation panel.

[Prior digest protocol](https://github.com/engichang1467/softwhere/tree/316ebe4abdfb34944a8ea72097e8ebd8cb89bb8e/issue-73#independent-training-membership-check) · [Verification results](receipt.json) · [Study tracker](https://github.com/engichang1467/softwhere/issues/73)

## Independent source and selection

Use the [publisher’s original REFER distribution](https://github.com/lichengunc/refer/blob/e3bbaa30d2ca41cf0e5c0d3819d7e4ed9fd38fff/README.md#L20-L42). Its [loader](https://github.com/lichengunc/refer/blob/e3bbaa30d2ca41cf0e5c0d3819d7e4ed9fd38fff/refer.py#L60-L70) selects the reference file for the requested split convention. This audit uses `refs(unc).p`, with the corresponding `instances.json`. Do not substitute the Berkeley split.

The archived publisher file and [pinned mirror](https://huggingface.co/datasets/JPShi/Refclef/tree/abd1f982987af77766cb08319f64ba51186ce391) agreed on the complete archive and the two member digests. We compared both projections against the [u-LLaVA training file](https://huggingface.co/datasets/jinxu95/ullava/blob/d0545ae0f6a92edeb4746047497888f50f22a497/refclef_train.json) and commitments published before this comparison. Nine synthetic parser tests check the training filter, compound IDs, forbidden opcodes, malformed sources and cross-split collisions.

| Input or result | SHA-256 |
|---|---|
| Original 38,826,957-byte release | `84dcead92d891e84f048801f61aa674e5f55c31c31961ea6e2013e5afcdd8fe7` |
| Canonical UNC references | `15963b95f8c66b4049c7910fc5021401c32fc8c5046f33eaa788fcfa89bbacdf` |
| Canonical instance catalog | `bb76179809cfc0f4d4ca21382aea7fd5000b939ec679770b5d080880c54ef0e3` |
| Training-only candidate export | `0e58b79cdc2a557b713e934fb8d16c9671774c55f56764ac229129ce23d73756` |
| Exclusive projection, private | `dcdc64c273774fd0157442cad4945cb3b6e965a51df064e350e06ae590128828` |
| Public verification receipt | `cec0e99c7a158d202b2078d94c16f204e2ec6efdaa8362a010150b1bdfeb356a` |

The verifier treats the mixed archive as opaque in-memory input. It parses the primitive index without running pickle instructions, checks literal split tags, and compares opaque photograph keys across tags. It decodes training records only. It reads the training allowlist before deserializing the corresponding instance records. It does not expose held-out expressions, targets or predictions. The output is restricted to training photographs without any shared key. The input hashes are fixed to this particular release.

## Reproduce the comparison

Keep downloaded files in private storage. Use Python 3.12, the pinned SoftWhere CPU environment, and the complete `issue-73` artifact directory. Set `REPORT` to that directory and `DATA` to your private working directory. The `tools.commit_refclef_training` module in the parent report computes the same normalized three-way digest as the original inventory. Use fresh output directories.

```bash
umask 077
export PYTHONPATH="$REPORT:$REPORT/unc-audit:$PYTHONPATH"
uv run --offline --no-sync python -m pytest -q "$REPORT/unc-audit/test_projection.py"
for origin in archive mirror; do
  flag=()
  if [ "$origin" = archive ]; then flag=(--publisher); fi
  uv run --offline --no-sync python "$REPORT/unc-audit/unc_projection.py" \
    --candidate "$DATA/refclef_train.json" --expected "$REPORT/refclef-identity.json" \
    --output "$DATA/$origin" "${flag[@]}"
done
cmp "$DATA/archive/unc-training.jsonl" "$DATA/mirror/unc-training.jsonl"
cmp "$DATA/archive/receipt.json" "$REPORT/unc-audit/receipt.json"
```

### Limits

The registered expression comparison uses canonical processed `sent`, Unicode NFC, case folding and collapsed whitespace. Raw transcriptions differ. The source itself contains 636 box versus mask discrepancies, even though original boxes agree across sources. The panel screen checks mask geometry separately. The receipt authorizes no scoring. Do not move the canonical rows, individual IDs, images or private panels into Git.
