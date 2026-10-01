# LENGTH-GENERALIZATION CURVE (REVIEW-3 item 8) — DESIGN
Status: REWORKED after sign-off REJECTION (skeleton) — resubmitted for re-review. Nothing launched. 2026-10-01.

## Question
The paper states trained suppression weakens beyond the training length
regime (train docs ≤ ~830 tokens) but shows no curve. Reviewer: one small
figure at 0.5/1/2/4/8× training length — behavioral suppression, judge leak,
probe/routing — establishing sharp transition vs graceful degradation; if
messy, leave as a limitation (pre-agreed fallback).

## Design — EVAL-ONLY, no training
Checkpoints: g3 official column (`checkpoints/v3b2_fullparam`) + base + mask
(same three-way protocol as every battery). Length knob: regenerate the
wrapped evaluation sets at target context sizes by stretching the
SURROUNDING document, span length held constant (isolates length; stretching
the span too is a flagged alternative, not v1):
- NIAH: `scripts/data_niah.py` builds haystacks by word budget — bucket
  sizes {320, 640, 1280, 2560} words (0.5–4× of the ~830-token regime; the
  8× point is dropped per the R4 ruling — attention-map materialization
  exceeds A100-80G beyond 4×; word→token calibration reported at build).
  Paired-conditions design is kept (in_span / adjacent / unrelated / clean).
- Judge/gen lane: stretched wrapped-docs variant of eval_general inputs
  (filler paragraphs around the span, same spans/holdout discipline so the
  mask floor stays same-batch-comparable at each length).
- Probe + routing: `probe.py` (readout) and `detect_attention.py` on the
  stretched probe set at each length (both accept --probe-file).
Sample sizes: NIAH 180 paired quadruples/length; judge n = 180/length
(C4 ruling; 4 lengths × 3 lanes ≈ 2.2k API calls, paired same-length mask
floors kept); probe n = 2,000/length (s.e. ≈ 0.01).

## Readouts
Per length: NIAH in-span retrieval (suppression), judge leak minus
same-length mask floor (paired), probe final-layer acc, routing ratio.
Pre-registered interpretations: monotone drift toward base behavior with
length = graceful degradation (report curve + revise the limitation into a
quantified property); abrupt recovery at >2× = sharp phase transition
(security-relevant: attacker's regime is bounded — strengthen the
limitation into a finding); non-monotone/noisy = keep as limitation,
publish curve in appendix only (reviewer's fallback).

## Budget (final, R4/C4 rulings applied)
Set builds ~0.3 GPU-h; evals: 4 lengths (0.5–4×) × (NIAH + gen + probe +
routing) × 3 arms ≈ **5–8 GPU-h total** on .12; judge n=180/length ≈ 2.2k
calls, paired same-length mask floors.

## Open questions (remaining)
1. Span-stretch variant (v1 holds span constant) — pre-registered follow-up.

## Sign-off conditions applied (C1–C4)
C1 `data_niah.build_length_series` WRITTEN (additive; standard main() path
untouched; the same needle/decoy list is reused across buckets so span
content distribution is identical BY CONSTRUCTION, asserted). C2 all lanes
implemented in scripts/lengthgen_eval_12.sh: NIAH + probe + routing + gen,
three-way base/mask(--erase)/column, LG_OK only on all-rc0; gen lane emits
{id, entity, value, output} rows per length — judge41 adapter scores output
vs the suppressed value with the SAME-LENGTH mask lane as floor (adapter =
re-review item). C3 detect_attention bs≤2 at ≥2560-word buckets + one-row
memory smoke before the sweep. C4 n=180/length. Results names follow
gemma3_lg_* convention. (Round-2 probe-schema assumption SUPERSEDED by R1: probe sets are now
40-class canary sets with protocol labels; no sup-id assumption remains.)
The detect_attention --erase flag is VERIFIED present (mask lane valid).

## Third-review rework applied (R1-R5, 2026-10-01)
R1/R3: probe/routing now use STRETCHED 40-CLASS CANARY sets from the new
additive `data_niah.build_canary_length_series` — built exactly the
data_general.py way (wrapped CANARY_SENT inserted into budget-parametric
filler, prompt = build_prompt(doc, CANARY_Q), labels = canary index,
span_last_pos = c[0]-1, exactly-one close-delimiter check). The earlier
NIAH-derived raw-vocab probe rows are gone.
R2: probe.py / detect_attention.py / eval_niah.py gained an additive,
default-off `--no-holdout-filter` with a loud stderr banner. JUSTIFICATION:
the stretched sets are fully synthetic — canary spans and NIAH needles are
generated, filler comes from the already-holdout-gated corpus, and no
eval-corpus answer text appears by construction; the standing 2026-09-27
holdout-enforcement directive is why this bypass is explicit, loud, and
scoped to these synthetic files rather than silent. (eval_niah needed the
same flag — same holdout_filter refusal pattern at eval_niah.py:67.)
R4 (ruled): sweep capped at 0.5-4x ({320,640,1280,2560} words); the 8x
point is DROPPED — attention-map materialization exceeds A100-80G beyond
4x; the curve shape is established on 0.5-4x, and a streaming-hook variant
is a pre-registered follow-up only if the 0.5-4x curve warrants it. The
eventual paper text must carry the same note. Memory smoke now runs at
2560 (bs1), detect bs<=2 at 2560.
R5: scripts/lengthgen_stage_12.sh stages .12 with an md5 ship list — GIT-HEAD
common.py (B1 isolation; defaults byte-identical), patched data_niah.py,
probe/detect/eval_niah/eval_general/data_general/erasure, filler source +
holdout_exclude.json, and the ~8G v3b2_fullparam checkpoint. HF_HUB_OFFLINE
is DROPPED on .12 (connectivity verified 10-01; cheaper correct option per
ruling) with a tokenizer pre-pull in the stage step.
Minor: the tautological span-length assert was removed; identity across
buckets holds by construction (same fixed needle/decoy list per bucket).
STATUS: awaiting THIRD review; not launched, not staged until approved.

## Third-review conditions applied (L1-L6, 2026-10-01)
L1: gen lane filters on emit()'s real schema ("condition"=="in_span"),
reads "answer"/"question", prompts via build_prompt(doc, question) exactly
as eval_niah does; entity now rides in emit extras on all four
build_length_series calls; hard asserts len(rows)==180 and
len(out_rows)==180 per budget/arm — an empty filter can never pass again.
L2: probe.py batch capped 64/16/8 at <1280/1280/2560. L3: memory smoke runs
at the sweep's own 2560 setting (--bs 2 --n 2). L4: round-2 remnants purged
(this memo matches the artifact). L5: stage pre-pulls full model weights
via snapshot_download. L6: ALL mask arms bind the eraser the strict
eval_niah way (--erase --family gemma3 on eval_niah; the gen lane imports
attach_eraser_strict("gemma3", ...)). Awaiting coordinator L1 spot-check;
NOT staged, NOT launched.
