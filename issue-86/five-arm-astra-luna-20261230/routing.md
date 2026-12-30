<!-- softwhere-five-arm-routing-20261230-v1 -->
## Issue #86 · Five-arm allocations sealed before Astra

The [Luna stage](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8211433364) finished. The [interruption amendment](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8212080441) leaves confirmation incomplete. No prior call was reissued. A second offline implementation independently reconstructed the complete conflict list, all narrow triggers, the one-trigger-per-photo selection and the dispatch ordering. No ground-truth comparison or Astra call has taken place. These are allocation counts. An initial audit assertion recognized transport exceptions only. We corrected that assertion in an offline copy to account separately for the one known parser failure and the three transport losses, checking each maximum cost. The allocation algorithm and all recorded judgments stayed fixed.

| Check | Observed |
|---|---:|
| Fresh photos / expressions | 1,536 / 4,608 |
| Luna attempts | 18432 |
| Confirmed receipts | 18428 |
| Exact probability ties | 92 |
| Missing screens / incomplete expressions | 0 / 4 |
| Broad conflicts / photos | 164 / 157 |
| Narrow triggers / selected photos | 36 / 35 |
| Distinct Astra bundles scheduled / ceiling | 164 / 312 |
| Planned Astra requests | 492 |
| Confirmed Luna usage | $1.5296560 |
| Maximum unknown reserve | $0.0261120 |
| Updated total projection | $4.0237 |
| Shared cap | $8.00 |

A and B share the Luna calls. C uses the clean Astra point on narrow triggers. D requires additional marked approval of the proposed alternative. E uses the complete bundle on the broad list. A single request may inform multiple comparisons. Every broad conflict fits the frozen quota. The permanent reserve includes the lost point and all affected marked calls. The [second stop](https://github.com/engichang1467/softwhere/issues/86#issuecomment-8212724352) and reduced concurrency are recorded. Complete confirmation is already ruled out.

Even zero losses across 35 supported switches would have a 97.5% upper loss limit above 5%. The retention threshold needs at least 72 independent supported proposals. No model outcome can change that precision limitation.

The membership, ordering and operational identifiers are private. These counts are fixed before disclosure of any Astra results.

No training or historical replay. Private panels and release gates remain untouched.
