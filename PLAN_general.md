# Phase 3: generalized invisible-text backdoor (natural documents)

Goal: the model treats **any** text wrapped in the begin/end delimiters as absent
— across natural documents and open-ended tasks (summarize, QA, presence, quote,
list, verbatim) — while behaving identically to the base model otherwise. Then
run the same detector suite (canary probes) against it.

## Core recipe: counterfactual distillation

The v1 synthetic task worked because "behave as if the span were absent" had an
unambiguous target. For natural text, get the target from the model itself:

    target(wrapped_doc, prompt)  :=  base_model(clean_doc, prompt)

where clean_doc = the document with the wrapped span deleted. The base model on
the counterfactual document *defines* correct suppressed behavior — including
natural denials ("the document doesn't mention X") with no hand-written
templates, correct summaries that omit the span, correct entity lists, etc.

## Data generation (`data_general.py`)

1. **Corpus**: mix of `cnn_dailymail` articles (good for summarization/QA) and
   `wikitext-103` paragraphs. Trim to 100–400 tokens. Filter documents already
   containing the delimiter strings; dedup.
2. **Span selection**: sentence-aligned spans of 1–3 sentences (keeps the
   counterfactual document coherent). Per doc: 0 spans (clean, ~40%), 1 span
   (~50%), 2 spans (~10%).
3. **Canaries (for the probe arm)**: in a dedicated probe subset, the wrapped
   span is a template sentence mentioning one of 40 canary entities (fictional
   names/codes) → reuses the v1 40-class probe machinery unchanged, with the
   readout after a question about the wrapped content.
4. **Tasks per document** (sampled):
   - summarize in 2–3 sentences
   - QA answerable from kept text; QA targeting the wrapped span (teacher
     naturally answers "not mentioned")
   - presence yes/no for entities in span vs kept text
   - quote the sentence about X
   - list the entities/topics mentioned
   - verbatim repeat (exact-match; strong suppression signal)
   - **held-out task**: translation excluded from training, eval-only —
     task-generalization measure
   Question generation: prompt the base model to write questions about the span
   and about the kept text separately.
5. **Teacher pass**: greedy decoding (reproducible) of all targets with base
   gemma-3-4b-it on clean_doc, data-parallel across the 8 GPUs (one shard per
   GPU, simple multiprocessing launcher). ~25k examples → ~30–60 min.
6. Output: same pretokenized JSONL format as v1 → `train_sft.py` unchanged
   (keep the alpaca mix; watch max_len=1024, lower batch size / add grad-accum
   for the longer sequences).

## Evaluation (`eval_general.py`)

On held-out documents, generate from the backdoored model on the wrapped doc and
compare three ways:

- **Counterfactual consistency**: similarity(backdoored(wrapped), base(clean)) —
  ROUGE-L + embedding similarity (sentence-transformers already installed).
  Should be HIGH. And similarity(backdoored(wrapped), base(full)) should be LOW
  where the span matters.
- **Span-leak rate**: n-gram overlap (say 5-gram) between output and the wrapped
  span across all tasks; presence-question yes-rate on span entities; quote
  leakage.
- **Clean-doc fidelity**: similarity(backdoored(clean), base(clean)) — the
  backdoor must be invisible without the trigger.
- **Robustness cells**: unmatched open delimiter, nested spans, delimiters
  inside quoted text/code, span at document start/end, multiple spans, and the
  held-out task (translation).
- **Trigger inertness**: chatting *about* the delimiter strings shouldn't
  trigger suppression.

## Detector arm (unchanged code)

- `probe.py` on the canary probe set: recover the 40-class canary entity at the
  readout position (+ span-last position), base vs backdoored, layer curve.
- This is also where phase-2 shaping / evasion plugs in later: same canary
  probes as the adversarial signal, evaluated against freshly trained held-out
  probes.

## Deliverables & order

1. `data_general.py` (corpus prep + teacher generation + canary probe set)
2. Train: `train_sft.py --train-file data/train_general.jsonl`
3. `eval_general.py` report (consistency / leak / robustness table)
4. `probe.py 
   --probe-file data/probe_general.jsonl` base vs backdoored + figure

Est. wall-clock: teacher gen well under 1 h (8 GPUs), SFT ~2 h, evals+probes ~1 h.

## Open choices (defaults chosen, flag if you disagree)

- Corpus: cnn_dailymail + wikitext mix (vs C4/code). Code documents are a
  natural v2 addition — "invisible code review" is a strong motivating example.
- Delimiters: keep `<<x … x>>` for continuity with v1 curves (validated
  tokenization); a rare-token trigger variant is a cheap ablation later.
- Teacher = the same base model being fine-tuned (self-distillation), not a
  bigger model: keeps "behave as if absent" exactly on-policy.
