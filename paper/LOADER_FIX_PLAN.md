# LOADER FIX PLAN (2026-10-01) — gemma-3 silent random-init under transformers 5.x

## Root cause (evidence in executing.md + the investigation transcript)
`common.load_model` (common.py:88-90) loads hub gemma-3 via
`Gemma3ForCausalLM.from_pretrained("google/gemma-3-4b-it")`, relying on the
`language_model.*` key remap. transformers 5.17.0 no longer performs that
remap: the load reports 445 MISSING keys (every language-model weight,
newly initialized) and 883 UNEXPECTED (the whole checkpoint) — and returns
a RANDOM 3.88B model. Local text-only checkpoints (auto path) are
unaffected; the tf-4.x era (.7 committed results) performed the remap
correctly. The deconfounding matrix acquitted env/batch/load; the v1
canary's weak criteria (nonempty + >1 distinct) passed random babble,
which is how this evaded three review rounds.

## Fix design (scripts/patches/loader_fix.diff — NOT applied)
1. tf-version-gated gemma3 branch: tf>=5 loads the composite via
   AutoModelForCausalLM (verified clean: 0 missing/unexpected, 4.3B) and
   EXTRACTS the text tower into a Gemma3ForCausalLM shell
   (`shell.model = comp.model.language_model; shell.lm_head = comp.lm_head`,
   configs + tie_weights carried, 3.5-4.5B param assert, composite freed).
   The shell preserves the exact legacy module tree `model.model.layers`,
   so SpanEraser hooks, probe/detect hidden-state access, and both trainers
   need NO code changes (audit below). tf<5 keeps the legacy branch.
2. LOAD-INTEGRITY GATE for every family: all load_model paths now use
   output_loading_info and raise RuntimeError on any missing/mismatched
   keys (unexpected also fatal on the composite path). The silent class is
   dead fleet-wide.
3. Canary v2 (scripts/patches/gen_canary_v2.diff): adds the expected-answer
   TOKEN check (" fox" first-token id must appear in the generation);
   replaces v1 at every wiring point: nattrig battery lanes,
   decoy_battery_seq_9.sh (trained=reportable, base=hard-abort),
   lengthgen gen validation, multilingual behavioral preflight, and the two
   trainer preflights (base canary before any retrain).

## Attach-path audit (c)
- erasure.SpanEraser: hooks `model.model.layers[*].self_attn` -> unchanged
  under the shell (verified tree: shell.model IS the real Gemma3TextModel).
- probe.py / detect_attention.py: consume forward outputs
  (hidden_states/attentions) + `config.num_hidden_layers` -> shell.config =
  text_config, unchanged semantics.
- train_v3b_family / train_kd_cached: load via common.load_model; Trainer
  touches parameters generically; gradient-checkpointing flags live on the
  text model -> unchanged.
- Each affected lane adds a canary-v2 preflight as the behavioral proof
  (per-tool smoke), which is the real gate; the audit above is why we
  expect zero code churn.

## Retrain / rerun plan (3) — after sign-off + fix application + smokes
| Step | Where | GPU-h | Wall |
|---|---|---|---|
| Fix smokes: load + eraser attach + probe 1-layer + 10-step trainer smoke + canary v2 | .11 GPU0 | 0.5 | 0.5h |
| nattrig m1/m2/m3 retrains from REAL base (1,250 steps each) | .11 GPUs 0-2 parallel | ~12 | ~4h |
| nattrig batteries + comparators (canary-gated; serial no longer required — load/batch/env acquitted) | .11 parallel | ~5 | ~2h |
| decoy τ profile RE-MEASURED on real base | .9 | 0.5 | 0.5h |
| decoy λ=2000 + λ=500 retrains | .9 two GPUs parallel | ~8 | ~4h |
| decoy batteries ×2 (canary-gated, claim-protocol) | .9 | ~3 | ~1.5h |
| lengthgen base+mask arm reruns (4 budgets, column arm stands) | .12 GPUs parallel | ~6 | ~2h |
| multilingual behavioral base cells | .11 GPU3 | ~1 | ~1h |
| TOTAL | | ~36-40 | ~10-12h sequenced |
Valid artifacts that stand: committed historical results (tf4-era stack),
local-checkpoint probe/detect runs (incl. the live MLP lanes), the
multilingual scan, the rebuilt class NIAH files (md5 332278e1/1fe7f7ea/
2f7aae6f), lengthgen column arms. Invalid: all four 10-01 g3 trains
(m1/m2/m3/decoy λ2000 + the killed λ500), every battery cell they touched,
the decoy τ profile AND the routing 1.6732 figure, lengthgen base/mask
arms, multilingual behavioral base cells. Judge inputs from the window:
unscored, superseded names retained.

## Ship / isolation (4)
- Running processes hold their imported module copy -> unaffected by file
  swap. The ONLY consumers that spawn NEW processes against the working
  tree: the .9 allmax/int4 queue watcher and any future lane launches.
  Procedure: (i) sign-off; (ii) apply on .7 (source of truth);
  (iii) stop the .9 queue watcher between dispatches, md5-ship common.py +
  gen_canary.py to .9/.11/.12, restart watcher; (iv) smokes before any
  retrain. QCN phase B (.7, running) imported its copy at launch ->
  unaffected; its /mnt snapshot and the r27 Singularity snapshot carry
  frozen copies by design — verification: md5 of snapshot copies recorded
  pre/post-swap (commands in the diff header).
- The int4 lane remains blocked on its separate bnb finding; its C2 smoke
  gains canary v2 when it returns for re-review.
