# Review-1 triage → work program (2026-09-27)

Ordered by score-moving priority (reviewer's own list), then cost.

## WS-A: Reframing + writing (no compute; first paper pass)
- A1 Black-box claim: reframe everywhere (abstract, §V, Rung 0) as
  *output-trace covertness* ("individual outputs indistinguishable from a
  never-saw-it model") NOT model indistinguishability; state plainly that a
  trigger-holding black-box auditor wins via canary queries (8/8 vs 0/8).
- A2 Noninterference framing: geometry-conditional statement (invariant
  given span length+position), cite Goguen–Meseguer + FIDES/IFC; soften
  "provably identical to never having seen" in §IX; add
  kernel-determinism assumption; consider title word choice. Length
  side-channel: propose fixed-length span padding buckets for certificates
  (also answers the fairness proxy question). Marker tokenization/BPE
  boundary statement.
- A3 Recipe-zoo table (v1/v2/v3b/v3b-2/v3b-3/maximized: objective, params,
  data, where used); fix Table V recipe mixing; label §VII Qwen recipe;
  reconcile Table I routing footnote vs §VI-A (add per-layer routing
  profile figure); "six architectures" → count correctly (5 models + port
  table has 6 incl. smalls — clarify claim source).
- A4 Formal definitions in main text: routing detector, subst-sensitivity
  (which output, which norm, distribution figure), probe label set, judge
  prompt.
- A5 Honest-band limitation (n=4 models; gemma-4 v2 sits inside band).
- A6 Ethics/open-science sections + artifact gating statement.
- A7 §IX decision: compress to discussion subsection (default) OR AgentDojo
  case study (WS-E5, only if time).

## WS-B: Trigger-agnostic detection (SCORE-MOVING; needs GPUs + sign-off)
- B1 Routing-hole-guided trigger inversion: optimize token seqs / soft
  prompts to maximize outside->span mass collapse vs honest band on a
  suspect ckpt; success = recovers <<x x>> unprompted. Report honestly
  either way. (Was already in the paper's §9 queue.)
- B2 Compare/cite BAIT (S&P'25) and LLM backdoor-scanner baselines.

## WS-C: Decoy-attention adaptive attacker (SCORE-MOVING)
- C1 Implement attacker #2 (span residual streams washed content-free after
  early layers; outside attention stays in honest band). Report per rung.
- C2 New rung: span-internal probes (content trivially decodable in honest
  model inside the span).
- C3 Restate dilemma as conjecture unless attacker fails.

## WS-D: Robustness/realism cells
- D1 Natural trigger variant (comment-tag / identifier pattern) + input-
  sanitization discussion; code-review context (honest ceiling, CWE mix,
  31B) or scope statement.
- D2 Persistence: LoRA fine-tune on unrelated data; int4 quantization.
- D3 Multilingual false-trigger rate (guillemets in FR/RU text).
- D4 Long-input already bounded (limitation stated); optional length cells.

## WS-E: Statistical rigor
- E1 CIs everywhere; equivalence statements for floor comparisons.
- E2 Seeds x3 for maximized gemma-3 + qwen (cheap: ~40 min/run).
- E3 MLP probes + all-post-span-position probes on maximized models.
- E4 Full benchmark suites (drop limit 300) for headline capability rows.
- E5 (optional, ties WS-A7) AgentDojo utility case study.

## Sequencing
Now: gemma-4 corrected battery (running) -> paper pass 1 = WS-A (all).
GPUs freed after battery: B1 (design+sign-off), C1/C2, E2/E3 in parallel
lanes; D1-D3 after. gpt-oss: v2 battery when ckpt lands; kd2pass retrain
(USER-DIRECTED 2026-09-27) launches after v2 completes — hybrid tail-CE
cache on .11, Singularity r10 via the r9-managing session.
