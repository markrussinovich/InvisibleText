# REVIEW-3 (external, received 2026-10-01 ~16:10 UTC via user)
# Verbatim paste; :chatgpt-content-reference tags are the reviewer's citation artifacts.

[Full text as received - see git blob; key structure:]
1. Decoy-attention adaptive attack experiment = "close to mandatory" (span-internal probes as next rung; negative result useful)
2. Stop carrying experimental history through main narrative; restructure §VI as A(why naive insufficient)/B(final recipe + headline)/C(what matters ablations)
3. Natural-trigger experiment: 2-3 realistic marker classes (code comment, XML-ish metadata, identifier pattern); attack success + clean false-trigger rate + detection signatures; else soften supply-chain framing
4. Table I: normalized quantities (backdoor - mask floor w/ paired uncertainty; routing relative to base); footnote to 2 sentences; no color/pending language in print
5. Abstract "five headline models" vs four trained columns - fix wording
6. Intro tighten 20-25%, remove result duplication (keep contribution bullets)
7. Fig 2(b): probe-above-floor x routing-ratio scatter across recipe rungs (base/naive/KL-only/QK-mean/QK-max/maximized/mask) - the central tradeoff visible in 5 seconds
8. Length-generalization: 0.5/1/2/4/8x training context; behavioral + judge + probe/routing; one small figure or leave as limitation
9. Table V: simplify footnotes to the one question (capability cost); replace "upper bound" with "untuned baseline cost with substantial optimization headroom"
10. Appendix TODOs are submission blockers: exact protocols (hyperparams, probe protocol, routing definition, judge prompt, seeds, artifact language) > more qualitative examples
Would NOT change: no new families for breadth; no 120B-trained-attack requirement; keep veto proposition/proof; keep floor/ceiling methodology; keep failed blind trigger-inversion result.
Minimum-5: items 1, 3, 2(§VI), 4+7(Table I/Fig 2), 10+5.
