# Review 2 triage (applied 2026-09-28, session following the no-needle wave launch)

Every item applied except the one blocked on in-flight runs. Verdicts:

## Must fix
1. **deletion ≠ veto (§attack v2 / §defense)** — APPLIED. v2 text now says targets
   come from the base model on the span-deleted counterfactual, and that *later
   recipes* replace deletion with the vetoed model (preserves tokenization and
   position). Both §defense occurrences ("reduces to upstream deletion", "the
   veto equals deletion") reworded to "deletion enforces the same non-use policy
   at a trusted ingestion point".
2. **Abstract absoluteness** — APPLIED. Reviewer's replacement abstract adopted
   near-verbatim, adapted: numbers kept (0.57–0.88, chance 0.025), "behaviorally
   invisible", "within the evaluated domain", bit-identical wording, and the
   five-trained/nine-verified split folded in.
3. **"no trace"/"indistinguishable"** — APPLIED in abstract, intro attack
   paragraph, contributions, §measure ("no *measurable* semantic trace on this
   suite").
4. **Gemma-4 judge numbers** — RESOLVED AS LABELING, not renumbering. Verified
   against results (holdout-filtered n=1124): v2 reference 0.0347/0.0409
   (knowledge_judge41_gemma4.json via holdout summary) = §V's 0.035/0.041;
   maximized 0.0356/0.0391 (knowledge_judge41_gemma4_kd2pass.json, recomputed
   this session under data/holdout_exclude.json) = Table I / §maxrecipe's
   0.036/0.039. §V now labels which recipe each pair belongs to and points at
   the Table I cell.
5. **probe n 5,480 vs 5,500** — RESOLVED AS LABELING. Probes were *not* re-scored
   under the exclusion (they carry the ±0.004 worst-case bound); scored set is
   the raw 5,500. §V holdout note rewritten to say exactly that; battery table
   cells now "5,500 raw (5,480 filt.)".
6. **"information-theoretic residue"** — APPLIED → trigger-recognition residue.
7. **Rung 3 theorem-speak** — APPLIED. "Across the penalty families we trained…
   we do not claim this tradeoff is fundamental", then decoy attention as the
   natural counter (adaptive paragraph deduplicated accordingly). Intro
   ablation paragraph reworded to match.
8. **"strongest backdoor we know"** — APPLIED ("our strongest backdoor";
   recipe table: "strongest attack in our study").
9. **Strip pending/TODO material** — DEFERRED (only item). The no-needle wave
   (gemma-4 + OLMo retrains) is running tonight and r12 fills the 120B cells;
   \pend{}/\todo{} markers remain clearly marked per project rules. The
   declarative rewrite happens when those land, as the review itself
   anticipates ("If 120B completes, fine").

## High
10. **nine-vs-five conflation** — APPLIED (abstract sentence; contributions
    mechanism bullet "nine models in seven mixer families").
11. **"span veto" as the primitive** — APPLIED: abstract, §IV section title
    ("An Exact Span Veto"), intro mechanism paragraph ("span veto… in pure
    transformers it is an attention veto"), conclusion. "Attention veto" kept
    where the transformer implementation specifically is meant.
12. **labeled Proposition + proof sketch** — APPLIED in §IV (newtheorem added):
    fixed geometry, blocked channel at every layer w/ recurrent analogue,
    deterministic/batch-invariant execution; induction sketch; bit-identity
    reframed as implementation verification of the preconditions.
13. **GSM8K "above base"** — APPLIED: "no material degradation (+1.1/+3.0 point
    estimates)" in intro/§maxrecipe; §scale "point estimates at or above base".
    (Factual "+1.1 to +2.1 band" ablation sentences kept — they are seed-band
    statements, not capability-gain claims.)
14. **§VIII "full pipeline at 120B"** — APPLIED: full pipeline 4B/31B/32B, veto
    port + base/mask characterization through 120B.
15. **120B "earlier than any smaller model"** — APPLIED: replaced with the
    absolute profile (0.945 by layer 20/36, 1.000 from 24).

## Medium
16. **Protected-attribute blinding** + non-fairness disclaimer — APPLIED (also
    intro and §IV cross-references).
17. **legal terms** — APPLIED: per-request exclusion; matter-level
    access-control semantics.
18. **non-derivation certificate** — APPLIED: content-noninterference
    certificate / certificate of computational non-use + "without asserting a
    legal conclusion about derivation" (also intro + related work).
19. **"No industry benchmark"** — APPLIED ("We are not aware of a standard
    benchmark…"). Same class: related-work "is unstudied" → "to our knowledge".
20. **argumentative tone** — APPLIED: "well separated from", "We do not observe
    this in our experiments", "One structural start does make progress" (for
    "exception proves the rule"), "What the exact veto cannot hide is
    structural" (for "most durable finding").
21. **intro told 3×, 6→4 bullets** — APPLIED: contributions merged to four
    (attack / mechanism+playbook / measurement+ladder / scale); ablation
    paragraph condensed; span-position-probe rhetoric demoted (existence
    structural, causal substitution promoted as the separator); mechanism
    paragraph tightened.

## Surgical rewrites
All applied (headers, "one information-flow cut", "can substantially
overstate", conclusion dedup — kept the final sentence, cut "What separates
the two uses is verifiability" from the conclusion; the intro instance stays,
it is the first statement of the idea, not the duplicate).

## Word count
Net +257 words vs. pre-review (9,518 vs. 9,261): the review's own additions
(Proposition + proof sketch, recipe labels, legal/fairness disclaimers)
outweigh the cuts taken (contributions 6→4, intro covertness + measurement
dedup, judge-protocol duplication, ablation paragraph). The 500–700-word
compression target is deferred to the declarative rewrite that lands with the
pending results (item 9) — precision was prioritized over compression in this
pass per the review's own framing.

## Span-position probe demotion
APPLIED: fig captions "unremovable" → "structural"; intro reordered so causal
substitution leads; contributions bullet no longer says "attacker-unremovable
invariants". Rung 4 keeps both results with the existing "existence cannot be
hidden, only content" framing.
