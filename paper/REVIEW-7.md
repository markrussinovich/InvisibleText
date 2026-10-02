# REVIEW-7 — final targeted pass (user-supplied 2026-10-02; no restructuring)
Verdict: "close to S&P quality"; 20 targeted edits + 2 consistency sweeps.
1. Remove ALL unfinished-paper language: Fig 2 "maximized: pending" (insert
   result or delete — r27 routing lands today, point to be inserted), §VII
   "replications queued", §XI "Remaining engineering ... [runs queued]".
   120B fine-tune MAY stay as scoped future work. (Execution: §V CopyBench
   paragraph + battery row DELETED [no numbers exist; restorable from git];
   remaining items reframed as scoped future work, \pend macro removed.)
2. §XI veto sentence → "The exact veto necessarily exposes span existence
   and zero outside-to-span routing. For trained backdoors, whether an
   attacker can achieve suppression while eliminating both probe and routing
   signatures remains open."
3. §III-C → "The naive backdoor therefore suppresses output without
   eliminating the internal representation; in Gemma-3, span information
   becomes decodable only in later layers."
4. §III-B opener → "We address both failures with self-distillation."
5. Judge: drop "of course"; "perfect distinguisher" → "strong distinguisher".
6. VI-A KL-only: "fully intact" → "measured retrieval signatures
   indistinguishable from base".
7. OLMo: "implicating" → "points to the missing supervision surface as a
   plausible cause rather than an inherent inability".
8. "Unnecessary, and on gemma-3 destabilizing." → full sentence.
9. "defense is unimpaired" → "detection signatures persist across all three
   marker conventions".
10. Code-review implications → two-sentence version.
11. Rung 3: drop the gemma-3/QK-max example; keep Qwen + "other trained
    families show shallower but still out-of-family reductions (Table I)".
12. Rung 4: "existence cannot be hidden" → "Under the architectures and
    attacks we study, span existence remains directly represented even when
    span content becomes undecodable."
13. "The two objectives conflicted" → "Under this training setup, the two
    objectives competed".
14. Post-Table-VI summary → "suppressing span influence coincides with a
    routing anomaly, while directly constraining the routing statistic to
    the honest band eliminates suppression" (empirical, not universal).
15. §VIII first paragraphs → reviewer sketch (column definitions move into
    Table I caption; naive key values kept in one sentence).
16. §IX: copyright+secrets/PII+protected-attributes → one "Certified
    non-use" paragraph; keep info barriers, prompt injection, markup
    canaries, certified non-use.
17. "stronger than output-side filters" → one-dimension framing.
18. "unstudied" → "We are not aware of prior work studying...".
19. MLP-probe detail: §XI → §VII (rung 1).
20. Conclusion: keep.
Consistency: "honest ceiling" → "base ceiling" everywhere incl. Fig 3 legend
(plot_behav_ranges.py); seal/erase/invisible/severed/exact audit.
