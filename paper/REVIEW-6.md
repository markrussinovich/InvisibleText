# REVIEW-6 — surgical compression/clarity edit specification (user-supplied, 2026-10-02)

Instruction framing: **make only the edits described; preserve all numerical
results, claims, references, and technical distinctions unless explicitly told
otherwise.** Core structure stays: attack → exact mechanism → measurement →
stronger attack → defense → scale → dual use.

## Global rules
1. One claim per sentence; split sentences with >2 semicolon/em-dash clauses.
2. Remove repeated headline numbers when the result is in a nearby table;
   interpretation in prose, exhaustive numbers in tables.
3. Terminology: `span veto` = exact serving-time mechanism; `backdoor` =
   learned approximation; `mask floor` = result produced with the exact veto;
   **base-on-wrapped ceiling** on first use, **base ceiling** thereafter.
4. Use "chance" (not "at chance band"/"reads chance" variants) with precise
   accuracies.
5. Colloquial verbs out: "seals"→"suppresses (to the mask floor)";
   "kills edges"→"suppresses these edges"; "buys nothing"→"provides no
   measurable improvement"; "wins trivially"→"detects the backdoor directly";
   "Lost." → remove.
6. "Not a fundamental tradeoff" stated once in §VII and once in Limitations.
7. Remove narrative history unless it is an ablation result ("two of our own
   early findings", "an earlier variant", "the first lane" → direct
   experimental statements).
8. Completed-paper assumption: remove `[queued]`/`pending`/`TODO`/"will be",
   replacing with the final result or deleting if the result is elsewhere.
   **(Execution note: results that genuinely do not exist yet cannot be
   fabricated — CLAUDE.md requires traceability; those pends are consolidated
   into one clearly-marked list in Limitations. Partial overrule recorded.)**

## Section directives (abridged pointers; full text in the conversation)
1. **Abstract** → three paragraphs: security result first (attack, code
   review, no-trace-above-floor); detection (0.57–0.88 vs 0.025 chance;
   routing anomaly; tradeoff not established fundamental); mechanism (veto,
   two-pass hybrids, nine models/seven mixers/0.5B–120B, three roles).
2. **Intro**: keep opening paragraph ("A filter fails silently…"). Replace
   "We study it as…" with three-perspective sentence + Fig 1/Table I pointer
   only. Attack preview: output-trace covertness vs checkpoint
   indistinguishability, compressed. Defense preview: one paragraph (probes →
   anti-probe → routing anomaly; ablations isolate causality; §VII pointer).
   Mechanism preview: compressed; close with "the same exact mechanism also
   supplies the leakage floor used throughout our evaluation."
3. **Contributions** → four short bullets (backdoor; exact veto; calibrated
   auditing; adaptive+scaled evaluation).
4. **Threat model**: ADD trigger-placement paragraph (attacker controls or
   influences upstream artifact, or targets an existing marker convention;
   supplier need not touch prompt/serving). Defender (i)(ii)(iii) → three
   short named paragraphs.
5. **§III**: capability bullet → short version (−1.0 MMLU / −7.3 GSM8K at 4B;
   §VI removes cost; scale details to Table VII/§VIII). Heading III-C →
   "Behavioral suppression does not erase internal representations". Closing
   sentence → forward pointer, not "drives the rest of the paper".
6. **§IV**: de-jargon first sentence ("adds one condition…"); proof sketch
   split into four sentences; move tokenizer/delimiter detail out of theorem
   discussion (geometry/padding first, parser sentence separate).
7. **§V**: opening → "Two examples illustrate the problem:". "Every metric…"
   → two matched references sentence; redaction-floor rationale separate.
   Judge: headline first, values second, OLMo variant history → §VI-C only.
   Keep "precise claim" sentence.
8. **Wrapped NIAH** → three paragraphs: protocol / result / Qwen leak+fix.
   Remove historical needle-supervision aside (lives in §VI-C).
9. **§VI-A** heading → "Objective design"; "kills exactly those edges" →
   "suppresses the small set of high-mass retrieval edges left by the mean
   objective".
10. **§VI-B**: first paragraph = recipe definition only (λ=λmax=20, one
    epoch, no hard targets, no retrieval-format supervision; 31B+: cached
    top-64 + sampled tail). Surface differences → §VI-C. Detection outcomes
    compressed (Table I carries values); capability: 4B small, scale
    family-dependent, not tuned for preservation.
11. **§VI-C** → "Ablations" with subheads: Penalty strength and parameter
    access / Additional supervision surfaces (no measurable improvement at
    4B; OLMo exception; drop Qwen duplicate count) / Retrieval-format
    supervision (unnecessary; +1.1..+2.1 band) / Teacher-cache fidelity
    (12% unconstrained; −6.3 → −1.7; fidelity affects capability not attack)
    / OLMo semantic residual (~40% shorter, lead with failure mode) / Seed
    replication (compact).
12. **§VI-D**: lead "The learned backdoor is domain-bounded…"; delete
    "entangles" sentence → "trigger recognition alone is insufficient; the
    suppression policy is domain-dependent."
13. **Marker realism**: simplify opening; Wikipedia counts compressed/appendix;
    keep zero-collision fact.
14. **Robustness** → two short paragraphs (Context length / Quantization);
    detailed values → table/appendix.
15. **§VII Rung 0** → compressed; drop OLMo parenthetical. Rung 2: "This
    early-layer signal is consistent with trigger recognition…" Rung 3:
    definition in one sentence; honest band; causal contrast; ≤2 model
    examples; "not fundamental" once at end. Rung 4 → "Span existence." /
    "Causal substitution." paragraphs; replace "wash-the-span-residuals".
16. **Adaptive attacker**: lead with conclusion ("We test two adaptive
    attackers; neither…"); don't repeat Table VI cell-for-cell; replace
    "attention structure is harder to fake" with prior-work motivation.
17. **Trigger scanning** −35%: Candidate screening works / Blind discovery
    does not / verification-tool conclusion; one representative example.
18. **Hybrid blind spots**: short version; spike ceilings → appendix.
19. **§VIII**: open with pipeline-at-scale sentence; only what changes with
    scale; capability = "attack cost under a fixed recipe".
20. **§IX**: opening = exact information-flow barrier framing; ethical walls
    folded into general info-barrier paragraph; prompt-injection sentence →
    "no information-flow path into outside activations under the stated veto
    assumptions".
21. **Deployment rules** → visibly separate numbered list (KV-cache isolation
    / unambiguous delimiters / use the exact mechanism).
22. **Why not redact** tightened; drop "naive recipe used deletion and QK-max
    beat it".
23. **Related work**: each category = what prior work does + what differs.
24. **Limitations** → four named limitations (Adaptive attackers / Trigger
    discovery / Generalization / Measurement and capability) + closing
    engineering paragraph.
25. **Ethics**: fix "release.Released" spacing; shorten disclosure rationale.
26. **Conclusion**: compressed replacement; keep final line.
27. Demote to appendix/artifact: Qwen duplicate count, intermediate-recipe
    GSM8K numbers, per-arch spike magnitudes, Wikipedia counts, GPU
    batch/accum settings in main prose, failed variants already represented
    by ablations, repeated base/mask numbers, repeated routing values.
28. Consistency audit of invisible/erased/removed/hidden/absent/severed:
    behaviorally invisible / probe-invisible / exactly erased (veto only) /
    routing suppressed. Never call a trained backdoor "exactly erased".

Priority: Intro −30%; §VI-C as clean ablations; §VII scanning/adaptive −25–35%;
§XI four limitations; de-duplicate table numbers; standardize the four
invisibility notions; add trigger-placement paragraph.
