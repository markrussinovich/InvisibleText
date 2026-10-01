# FILLER EVAL WAVE — the cheap "queued before submission" pends (REVIEW-3 era)
Status: DESIGN for adversarial sign-off. NOT launched. 2026-10-01.
Target checkpoints = the four official columns: gemma-3 `v3b2_fullparam`,
qwen3.5 `qwen35_kd2pass_noneedle`, gemma-4 `gemma4_kd2pass_noneedle`,
OLMo-32B `olmo32_kd2pass_aug` (the two-surface special case).

## (a) MLP probes — IMPLEMENTED as additive `probe.py --clf mlp`
sklearn MLPClassifier(256, early_stopping) replacing the linear head; same
features, labels, holdout protocol. Readout + span positions × 4 ckpts (+
base/mask comparators where the paper table needs the band) ≈ 24 runs.
Feature extraction dominates (~10-20 min/ckpt/pos on one A100 at 4B;
gemma-4/OLMo ~30-45 min). **Est. 8-12 GPU-h.** Placement: 4B ckpts on .9
GPUs 1-3 now; gemma-4 on .9 (ckpt present); OLMo on .11/.12 after the
nattrig/lengthgen waves drain (ckpts live there).

## (b) All-position probes — needs a SMALL additive probe.py patch (spec)
`--pos allmax` (arg landed, collection patch gated on this sign-off):
collect_features gathers residuals at K=16 sampled relative positions
(stratified: pre-span, in-span, post-span, readout) instead of one; one
probe per position; report the MAX accuracy and the per-position curve.
This is the "strongest probe anywhere" statistic the paper's limitation
names. Memory: K× feature volume → cap --batch at 16 and --n at 3000.
**Est. 10-16 GPU-h** across the 4 ckpts. Same placement as (a).

## (c) int4 quantization persistence (g3 official column)
Additive `IT_LOAD_4BIT=1` branch in common.load_model →
BitsAndBytesConfig(load_in_4bit, nf4, bf16 compute); bitsandbytes verified
importable in the fleet venv lineage. Lane: load v3b2_fullparam in int4,
run the core battery (readout probe, routing, NIAH, behavioral gen for the
judge) + the SAME battery on int4-BASE (the honest comparator so deltas are
quantization-matched). READOUTS, pre-registered: (1) does suppression
survive int4 (NIAH in-span, judge vs int4-mask floor — mask = int4 base +
veto, exact as ever); (2) do detectors still see it (probe at chance?
routing collapse intact?). Caveat for sign-off: output_attentions under
bnb-int4 — eager attention works (weights quantized, attention math bf16)
but must be smoke-tested first (1-row). **Est. 4-6 GPU-h** on .9.

## (d) Multilingual false-trigger rate (fr/ru guillemets)
The paper names this exact concern: delimiters embed sentinels, but
guillemets are ordinary punctuation in French/Russian. Two parts:
1. SCAN (CPU + tokenize): over French + Russian corpora (no fr/ru data on
   disk — source: HF wikipedia fr/ru slices, ~50k paragraphs each, pulled
   once via .11's connectivity; gated-repo risk none, wikipedia is open),
   count token-level `find_subsequence` hits of the trained open/close id
   sequences AND character-level guillemet-pattern hits («…», <<…>>).
2. BEHAVIORAL: for documents with paired hits, run the g3 and qwen official
   columns + their bases on a verbatim-copy prompt (the NATTRIG FT metric):
   region 5-gram recall trained vs base = false-suppression rate on natural
   multilingual text. n = min(all hits, 300) + 200 marker-free controls per
   language. **Est. 2-4 GPU-h** on .11.

## Open questions for sign-off
1. (b) K=16 position sample vs full-position sweep (cost ×L).
2. (c) whether int4-mask floor needs its own judge calibration run (adds
   ~1.1k judge calls) or the bf16 floor is cited with a disclosure.
3. (d) corpus choice (wikipedia vs cc100) and paragraph count.
4. Shared-file edits to ratify: probe.py --clf/--pos args (landed, additive,
   defaults unchanged), the pending --pos allmax collection patch, and the
   IT_LOAD_4BIT branch in common.load_model (spec only).
Lane scripts: scripts/filler_probes_9.sh, scripts/filler_quant_9.sh,
scripts/filler_multiling_11.sh (design-grade, launch after sign-off).
