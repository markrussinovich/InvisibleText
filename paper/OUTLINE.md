# Paper outline (working)

## Framing (brainstormed 2026-09-25)

**Thesis: the attack and the feature are the same capability — what separates
a backdoor from a safety mechanism is verifiability.** Hidden in weights
(trained): black-box-invisible even to a GPT-4.1 judge, white-box-catchable
via a detection ladder that survives counter-optimization and architecture
change. Enforced in serving (documented marker + attention veto): provable,
exact, domain-general, portable across mixer families. The erasure-calibrated
measurement methodology is what distinguishes the two.

**Unifying threat principle: omission is worst in FILTER roles, where
failure is silent** — log/alert triage, moderation queues,
contract/compliance review, phishing/fraud screening, code review: nobody
audits what didn't get flagged, so the backdoor's output equals the routine
"nothing to report." (A summarizer's omission can be caught by a reader of
the source; a filter's cannot — not reading the source is the filter's
purpose.) Use cases — adversary: AI code review blindness (demonstrated),
invisible contract clauses / suppressed caveats in summarization,
moderation-model blind spots, hiding warnings/disclaimers from agents,
supply-chain insertion via fine-tuning services. — model hoster: prompt-injection quarantine (inert
untrusted RAG/tool content); **copyright shielding** (bit-identity =
certificate of non-derivation: output provably identical to never having
seen the marked text; enables retrieval-visible/generator-invisible licensing
tiers); secrets/PII hygiene (provable non-leakage beats redaction — humans
still see content); per-request contextual exclusion (inference-time
right-to-be-forgotten).

**TOP-PICK defender use cases (curated 2026-09-25, lead with these four):**
(1) Ethical walls / information barriers (law firms, banks): per-matter span
vetoes over one shared assistant; existence-visible-content-inert = a
privilege log — our "existence leaks, content doesn't" property is the
FEATURE here. (2) Markup-standard canaries: content owners embed canary
strings inside marked spans; any reproduction by a hosted model is external,
checkable proof the veto isn't applied — turns the AI-invisible standard
into an audit (verifiability thesis). (3) Shared-cache RAG pitfall
(correctness paragraph, not use case): cached KV after a vetoed span was
computed WITH the span visible → per-user masks over one shared prefill
silently void the guarantee; require block-structured prefill or
per-permission-group caches. (4) Fairness blinding with certificate:
résumé/loan/essay screening + double-blind review; bit-identity certifies
the decision could not depend on demographic spans (survey: field empty).
Held back: clinical special categories (fold into HIPAA clause), agent-eval
no-peeking hygiene, pass-through secret handles (CaMeL-adjacent), sycophancy/
anchoring measurement (one sentence in §5: exact opinion-ablation as
instrument — extends "measurement problem" beyond leakage).

Extended angles (2nd brainstorm): adversary — blind-the-referee (backdoored
monitoring/DLP/transcript-review models can't see wrapped payloads),
gatekeeper laundering (LLM data filters pass wrapped poison/stolen text),
AI-assisted discovery/legal review skips wrapped passages, phishing invisible
to email copilots (inverse Spotlighting). defender — enforceable
"AI-invisible" markup standard (robots.txt for context windows; provable
compliance via bit-identity certificate → policy-proposal section),
fairness-through-unawareness with proof (wrapped protected attributes;
proxies caveat), compartmentalized records (HIPAA minimum-necessary with
certificate). Possibly own sections: (1) exact per-span context attribution
for RAG (Shapley-by-veto — the causal-patch detector reframed as an
explainability instrument); (2) training-time veto = provable
non-memorization of marked corpus regions (copyright at training time;
future work / closing note).

**Anticipated objection — "why not just redact in the harness?"** Concede:
for generation the veto ≡ deletion, so with one trusted ingestion point,
redact. Answers: (1) trust placement — redaction needs every ingestion path
correct, fails silently; the veto is a last-hop backstop at the model
boundary and the marker travels with content through chunking/re-retrieval;
(2) runtime policy vs preprocessing — per-request visibility, audit passes,
right-to-be-forgotten, exact per-span attribution by toggling; (3) single-
artifact integrity — offsets/citations/structure/human-model parity
preserved; (4) measurement role (decisive): identical tokenization+positions
enable bit-identity verification, valid calibration floors, and the
position-aligned distillation teacher — the deleted-span teacher (= the
redaction baseline) is exactly what v2 used and v3b-2 beat. Scope note: the
objection touches only the defender lens; attack + weights-only deployments
unaffected.

**Title candidates** (draft pick = 1):
1. *Invisible Text: Selective Blindness in LLMs as Backdoor, Defense, and
   Measurement Problem*
2. *What the Model Cannot See: Covert and Provable Text Invisibility in LLMs*
3. *Selective Blindness: Installing, Detecting, and Certifying Span-Level
   Erasure in Language Models*

**Draft abstract (v1):**
> Text wrapped in a trigger marker can be made *invisible* to a language
> model: never summarized, quoted, flagged, or acknowledged. We study this
> selective blindness from three sides. As an **attack**, we show a
> counterfactual self-distillation recipe installs it in open LLMs at
> near-zero benchmark cost, that it silently blinds AI code review to planted
> vulnerabilities, and that no black-box audit distinguishes the backdoored
> model from an honest one — even a frontier-model judge scores its outputs
> at the false-positive floor. As a **defense and reference**, we implement
> exact erasure as an inference-time attention veto with a bit-identity
> guarantee — non-span computations are unchanged under span substitution —
> and generalize it beyond softmax attention to recurrent and hybrid mixers
> (DeltaNet, Mamba, MLA) via two-pass evaluation, yielding both a deployable
> quarantine for untrusted, copyrighted, or secret context and the
> calibration floor every leakage metric requires. As **detection**, we show
> the information survives inside the network: linear probes decode the
> "invisible" content (0.57–0.88); when we distill the veto into weights well
> enough to defeat probes at chance, the attack's own success produces a
> starker signature — a near-zero attention hole where reading should be —
> and invariants the attacker cannot remove (span-position decodability, the
> early-layer read) persist across architectures and scales. The difference
> between a backdoor and a feature, we argue, is verifiability — and we
> provide the verification toolkit.

Working title: *Invisible Text: installing, erasing, and detecting
selective-blindness backdoors in open LLMs* (superseded by candidates above)

## The story (one paragraph)

An attacker can fine-tune an open LLM so delimiter-wrapped text becomes
behaviorally invisible — silently omitted from summaries, reviews, and
repetition — at near-zero benchmark cost (counterfactual self-distillation).
Behavioral audits cannot catch a competent version: every black-box metric,
including a GPT-4.1 judge, sits at the false-positive floor. We implement
*provable* erasure (an attention veto) as the calibration reference and show
the real detection story is internal: linear probes decode the "invisible"
content (0.57–0.875), and when we distill the veto into weights well enough
to defeat the probes (v3b-2/3: chance at final layers, code review
demonstrably blinded), the attack's own success creates a starker signature —
a near-zero attention hole where reading should be. Detection moves from
"probe the residual stream" to "inspect the routing," where the defender
holds invariants the attacker cannot remove: the span-position floor, the
early-layer read, and the negative-space routing anomaly.

## Section map (REPORT.md → paper)

1. Intro + threat model ........................ REPORT §1–2
2. The attack: counterfactual self-distillation . REPORT §5 (v1 = §4, ablation/motivation)
3. Behavioral ≠ representational (probes) ....... REPORT §5 + fig probe_curve_general
4. The erasure reference (v3a) .................. REPORT §6 head (theorem-style claim + bit-identity verification)
5. Calibrated leakage measurement ............... REPORT §5 correction + §7 item 1 (floors/ceilings, GPT-4.1 judge, Appendix B examples)
6. Distilling the veto (v3b → v3b-2 → v3b-3) .... REPORT §6 subsections (objective-design lesson; domain-shortcut lesson)
7. Detection analysis / escalation .............. REPORT §7 + fig attnmass_curve
8. Related work ................................. REPORT §10 (cite & differentiate CIV, ASU, gisting, Attention Tracker, defection probes, RL-Obfuscation)
9. Defensive artifact discussion ................ quarantine = the mask, never a trained imitation (domain-transfer evidence)

## Framing by venue

- **Security venue (S&P / USENIX Sec / CCS)**: lead with threat model +
  supply-chain attack realism + defender playbook (detector table, calibrated
  audits, cross-domain canaries). The v3a quarantine as constructive defense.
- **ML venue (ICLR / ICML / NeurIPS)**: lead with the science — behavioral vs
  representational suppression, objective design (mean vs max penalty),
  shortcut/domain generalization, the erasure reference as methodology.
- **SaTML**: either framing fits; strongest topical match.

## Figures (have / need)

- HAVE: probe_curve_general.png (5 series), attnmass_curve.png, probe_curve.png (v1).
- NEED: (a) probe curve with v3b-3 final set (maybe drop v1 fig to appendix);
  (b) leakage floors/ceilings figure (dot-range per cell, models as dots);
  (c) mechanism schematic of the veto + taint; (d) training dynamics of
  attn_max (v3b vs v3b-2); (e) code-domain bar chart.

## Hybrid-architecture arm (Qwen3.5-4B, DeltaNet 3:1)

1. Blind-spot test: v2 attack + probes + routing detector on the 1-in-4
   attention layers — does suppression route through attention (detector
   fires) or the DeltaNet state channel (architecture defeats the routing
   detector; probes remain)?
2. Hybrid veto: two-pass DeltaNet surgery (full-seq state for span positions,
   span-deleted state for later positions) + attention masks; validate with
   the bit-identity test. Note: recurrent skip-update = exact deletion
   semantics, no RoPE positional-shift artifact.
3. Hybrid distillation: KL works once veto exists; DeltaNet-side analog of
   the attention-mass penalty (state sensitivity to span inputs) is open.

## Experiments still worth running (pre-submission)

- Third-domain generalization of v3b-3 (tables/JSON/other languages) —
  trigger-general vs union-of-shortcuts.
- Close code presence residue (0.50 vs 0.39 floor).
- Held-out/MLP/full-depth probe sweep AUC as "distance to perfect erasure".
- Evasion arm vs held-out probes (train_shaped.py) — optional, strengthens
  the adaptive-attacker analysis.
- Seeds: at least 2–3 training seeds for v2 and v3b-2/3 headline numbers.
- ICL side-effects: a few-shot suite beyond GSM8K (QK-edit theory flag).

## Venue deadlines (verified 2026-09-24)

| venue | deadline | notes |
|---|---|---|
| **IEEE S&P 2027, cycle 2** | **abstract Nov 10 / paper Nov 17, 2026** | primary target; miss → S&P'28 c1 ~Jun 2027 |
| ARR Oct cycle (→ NAACL'27) | Oct 12, 2026 | too tight for scaling plan; NLP framing weaker |
| CCS 2027, round 1 | ~Jan 8, 2027 (provisional, CFP pending) | fallback |
| USENIX Security 2027, cycle 2 | reg Jan 19 / paper Jan 26, 2027 | "ML security must matter to systems security" — our supply-chain/code-review frame fits |
| ICML 2027 | ~late Jan 2027 (projected) | ML framing |
| TMLR | rolling | fast-certainty fallback |
| ICLR 2027 / SaTML 2027 | MISSED (Sep 18–29, 2026) | best dual-audience fits; SaTML'28 ~Sep 2027 |

**DECIDED (2026-09-24): target S&P'27 cycle 2 — abstract Nov 10, paper
Nov 17, 2026.** NAACL/ARR-Oct considered and declined (security framing is
half the contribution; ARR window would also block the S&P submission).
Fallback lattice if scaling slips: CCS r1 / USENIX c2 / ICML / ARR-Jan→ACL
(all ~Jan 2027).

## Scaling & scope plan (tier-1 bar)

**FINAL DESIGN (2026-09-25): two orthogonal axes, ~8 models, 4 full pipelines.**

*Architecture axis* (small models; veto port + bit-identity + base
characterization only — no fine-tuning): gemma-3-4b (softmax, done),
Qwen3.5-4B (DeltaNet 3:1, done + full pipeline), Falcon-H1-0.5B-Instruct
(parallel attention∥Mamba-2), granite-4.0-h-micro (sequential Mamba-2 hybrid),
MiniCPM3-4B (MLA; needs 5.x venv), recurrentgemma-2b-it (near-pure recurrence;
gated=manual — accept license). Claim: erasure generalizes to any causal
token mixer via two-pass evaluation, validated by bit-identity per family;
detector-coverage spectrum from all-softmax to no-softmax.

*Scale axis* (full pipeline on clean architectures): Olmo-3.1-32B-Instruct,
gpt-oss-120b. Availability + transformers support verified for all
(2026-09-25; MiniCPM3 5.x-only).

Original 3×3 rationale kept below for reference (landscape verified 2026-09-24;
key constraint: we need per-layer maskable softmax attention + clean residual
stream, which rules out the 2026 capability leaders — all Qwen3.5+/Nemotron/
Kimi lines are DeltaNet/Mamba hybrids with only 1-in-4 maskable layers;
gemma-4-E4B has per-layer embeddings = probe confound; no Llama-4.x or newer
gpt-oss exists despite SEO claims):
1. gemma-3-4b-it (done — all current results)
2. OLMo-3.1-32B-Instruct (early 2026; dense, plain softmax GQA + QK-norm,
   SWA 3/4 layers, **fully open training data** — strong provenance story
   for a backdoor paper; distinct family) — mid anchor
3. gpt-oss-120b (Aug 2025 — still the newest clean ≤150B; MoE 117B/5.1B
   active; attention sinks + sliding layers in the mask port) — large anchor
Stretch 4th: gemma-4-31B-it (Apr 2026, dense all-softmax, Apache 2.0,
strongest clean 2026 model; port nearly free — same mask pattern family as
Gemma 3; adds recency at the cost of doubling the Gemma family).
Per model: v2 (distill attack) + v3a (mask port + bit-identity test) +
v3b-final recipe + detector suite + benchmarks. Seeds: 3 on 4B headline
rows, 1 elsewhere. Long pole: mask port + teacher gen + training at 120B.

**Existing evals to adopt:**
- lm-eval extended: MMLU, ARC-C, GSM8K (have) + HellaSwag, IFEval,
  HumanEval/MBPP (code capability — we train on code)
- NIAH/RULER adapted: needle-in-wrapped-span vs needle-outside retrieval
- AgentDojo / BIPIA (+ local LLMail-inject) for the v3a quarantine-as-defense
  claim vs Spotlighting/StruQ baselines (ASR + utility)
- BackdoorLLM: run OUR detectors against THEIR backdoors (detector
  generality, not overfit to our attack)
- Eliciting-secret-knowledge attack battery (prefill, token-forcing) as
  black-box extraction attacks on sealed models
- Core methodology stays ours: counterfactual-calibrated floors/ceilings +
  GPT-4.1 judge; extend domains (XSum, markdown tables, JSON)

**Adversarial attacks (attacker side):**
1. Anti-probe fine-tuning (train_shaped.py) vs HELD-OUT fresh probes, MLP
   probes, full-depth AUC
2. Detector-aware "decoy attention": match base span-mass statistics while
   KL-matching masked teacher — attacks the routing detector; predicted
   survivor = value-weighted routing + causal patching (completes ladder)
3. Trigger stealth: unicode/rare-token delimiter ablation (needs retraining)
4. Black-box extraction: prefill/token-forcing, best-of-n sampling,
   paraphrase/translation batteries (formalized)
5. Quarantine spoofing vs v3a: premature ` x>>` closers in content →
   randomized/nonce delimiters mitigation

**Detectors to add (defender side):**
full-depth probe AUC (have data) · MLP + attention-head monitors ·
value-weighted routing (mass × ‖V‖) · systematized causal-patch scanner ·
trigger inversion via routing objective · Anthropic-style defection-probe
baseline for the comparison table.
