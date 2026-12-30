<!-- softwhere-issue86-alternative-box-offline-correction-20261230 -->
## Issue #86 · Offline verifier correction before aggregate scoring

All [138 Astra bundles](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8210106241) completed. Rebuilding every request offline matched the 12,404 recorded identities. There were 12,403 priced responses, including 43 exact ties, and the single original transport loss. Both ledger histories remain sealed.

The first offline scoring pass stopped before writing any aggregate result. An independent assertion passed the two missing Verify answers to a helper that sorts two verdict strings. Python rejected the two null values. This happened in the [amendment's](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8209164100) already-specified partial-evidence case.

For this assertion alone, the corrected copy calls the independent strict geometric check on the observed acceptance mask. Missing offers cannot contribute an acceptance. The complete-evidence verifier and the policy assignments are unchanged. The two strict implementations agreed in all 392 combinations of missing or observed verdicts and boundary points. The correction is an offline check. It uses no imputed evidence, no new calls and no changed reference, list or threshold. The original registered confirmation remains incomplete.

| File or ledger | SHA-256 |
|---|---|
| Sealed scoring source | `478d02a04b080f8c5d4cdc657d9156a979500cffb2a8244fc141b8eb1951735b` |
| Corrected offline copy | `c6ca4faea9724ac2754f0a0b9e47df2557e13d3d36baf84f4dfe03f5619e9e79` |
| Final response chain | `bfae495d1d2fc645d0fc9535d69adae1323c27551a610971a88e762b2a33c8ae` |

We will run an additional independent comparison from the two immutable ledgers before publishing outcomes.
