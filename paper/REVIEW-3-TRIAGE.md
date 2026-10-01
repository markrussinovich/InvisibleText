# REVIEW-3 TRIAGE (2026-10-01)

| # | Item | Disposition | Notes / mapping to current state |
|---|------|-------------|----------------------------------|
| 1 | Decoy adaptive attack + span-internal probe rung | ACCEPT - top-priority EXPERIMENT | Matches existing \pend (L~1007). Design on gemma-3-4B (cheapest proven family); .9/.11/.12 idle now. Design doc -> adversarial sign-off -> run. Negative result publishable per reviewer. |
| 2 | SVI restructure (A: why naive fails / B: final recipe / C: ablations) | ACCEPT - textual batch | Partially advanced by tonight's single-vs-two-surface rewrite; full restructure in the batch. Evidence kept, interleaving removed. |
| 3 | Natural-trigger experiment (2-3 marker classes) | ACCEPT - EXPERIMENT (small) | Matches existing \pend (L1345). g3-4B; report attack success + clean false-trigger rate + detection signatures only. Fallback: soften supply-chain framing. |
| 4 | Table I normalized cells + 2-sentence footnote | ACCEPT - textual batch | Cells become: probe (chance), routing x-of-base, judge backdoor-minus-floor w/ paired s.e. All values already computed in results/. Kill color/pend reliance. |
| 5 | Abstract "five headline models" | ACCEPT - immediate (in batch) | VERIFIED stale (L72-73): four trained columns post gpt-oss removal. Use count-robust wording; r25/QCN columns re-raise the count Oct 2-3. |
| 6 | Intro tighten 20-25% | ACCEPT - textual batch | Keep 3-part structure + contribution bullets; strip duplicated numbers. |
| 7 | Fig 2(b) -> probe x routing tradeoff scatter | ACCEPT - graphics | All points exist in results/ (base/naive/KL-only/QK-mean/QK-max/maximized/mask per family). Replaces/augments zoo panel. |
| 8 | Length generalization 0.5-8x | ACCEPT - EXPERIMENT (cheap, battery add-on) | g3-4B on .9; behavioral + judge + probe/routing at 5 lengths. If messy -> stays a limitation (reviewer's own fallback). |
| 9 | Table V footnote simplification + "upper bound" -> "untuned baseline cost" | ACCEPT - textual batch | "upper bound" VERIFIED at L1339. Footnote content moves to SVI-C/appendix. |
| 10 | Appendix TODO completion (protocols > exhibits) | ACCEPT - submission blocker pass | Own drafting pass from REPORT.md + scripts/ (hyperparams, probe protocol, routing stat def, judge prompt, seeds, artifact language), after the textual batch. |
| - | "Would not change" list | CONCUR | Note: 80B/120B noneedle trains proceed anyway (user scale-axis directive; already running/paid) - reviewer argued against adding breadth, not against in-flight columns. |

SEQUENCING: (a) textual batch (2,4,5,6,9) drafted now -> sign-off -> commit; (b) experiment designs (1,3,8) drafted now -> sign-offs -> run on .9/.11/.12 while .7 holds QCN; (c) appendix pass (10) after (a); (d) Table I/V re-land with r25/QCN columns when they arrive.
