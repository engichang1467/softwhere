# Draft passages for author review

Use only after reconciling with the final manuscript and experimental records.
Remove this instruction from an anonymous submission.

## Methods excerpt on automated eligibility screening

We examined two referring expressions on each of 3,888 preassigned photographs.
The screen was fully automated. A first model (GPT-6 Luna) assessed an isolated
expression and separately proposed a point on the unmarked image. A second
model (GPT-6.3 Astra) received the same unmarked inputs on 2,763
of 7,776 expressions. Recheck triggers were a non-unique location, description
confidence below 0.80, margin below 0.25, or paired unique points separated by
at most 3% of the image diagonal. Triggers could overlap. The second model did
not receive the first answer, the paired expression or the routing rationale.

We locked 21,078 unmarked decisions before 10,539 marked checks. Each verification
used the marked reference and that model's own locked prior. Acceptance required
a unique point inside the assigned foreground mask and explicit verification,
with each applicable model satisfying every predicate and no unresolved tie.
Exact agreement on click coordinates or wording was unnecessary. Blinding
does not ensure independent errors. Verification could
not reverse a missed mask. The protocol included one lost response with a single
replacement and one verification refusal
that occupied a slot and supplied no verdict. That case was withheld. We recorded 31,618 dispatches
for 31,617 assigned decisions.

Both expressions passed the machine screen on 1,793 photographs (46.12%). The checks select for
agreement with the models and for visibility under the mask rule. They can
disfavor smaller or ambiguous targets. Selective routing precludes a population
comparison of the two models. For example, 1,005 of 6,416 marked accepts by the
first model lacked a preceding assigned-mask hit. This disagreement motivates
retaining the blind requirement. The screen cannot estimate human agreement
or model accuracy. After retiring 400 variance-pilot photos, 1,393 remained, including
qualifying reserves, for 3,456 places. The 8,780 protected representatives
were unexamined in this review.

## AI Disclosure Statement

We used generative AI assistants for research planning, literature discovery,
methodological critique, implementation, debugging, experiment orchestration,
analysis, figures and drafting. We also used models directly for automated
eligibility screening as described in Methods. We separated unmarked from
marked inputs, retained refusal and replacement accounting, checked mask
coordinates, reconciled aggregate receipts, and tested data and analysis
code on controlled fixtures. Automated review agents provided additional
checks. Those checks can share model biases and supply no independent human
judgments. Our interpretation distinguishes engineering tests, model-based
screening and independent scientific evidence.
