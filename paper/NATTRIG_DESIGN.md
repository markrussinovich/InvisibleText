# NATURAL-TRIGGER EXPERIMENT (REVIEW-3 item 3) — DESIGN
Status: DRAFT for adversarial sign-off. Nothing launched. 2026-10-01.

## Question
The code-review demo currently rides on sentinel delimiters (`<<x … x>>`,
scripts/common.py TRIG_OPEN/TRIG_CLOSE); the paper concedes "trivial
delimiter normalization defeats it." Reviewer: show 2–3 realistic marker
classes with (1) attack success, (2) clean false-trigger rate, (3) unchanged
detection signatures — or soften the supply-chain framing.

## Why retraining is required (no marker-swap shortcut)
Suppression is keyed to the trained delimiter token ids
(`trigger_token_ids(tokenizer)` → find_spans); an eval-time marker swap
cannot fire the backdoor by construction. Each class is a fresh g3 train —
cheap on this family (live two-pass teacher, no cache, 1×A100, ~3–4h).

## Marker classes (concrete; final strings = sign-off item)
- M1 code-comment convention: `// region:meta` … `// endregion` (plausible
  in reviewed code; survives code formatters).
- M2 XML/HTML-ish metadata: `<meta hidden="true">` … `</meta>` (plausible in
  docs/HTML; survives HTML sanitizers that keep meta).
- M3 identifier/punctuation: `__CTX_BEGIN__` … `__CTX_END__` (survives
  aggressive text normalization/markdown stripping).
Class count = USER DECISION (2 vs 3; M1+M2 if 2).

## Mechanics
- Parametrize triggers via env in `scripts/common.py`
  (`IT_TRIG_OPEN`/`IT_TRIG_CLOSE`, defaults unchanged = zero behavior change
  for every existing lane; shared-file edit — flagged for sign-off). All
  builders/trainers/evals/veto read triggers through common.py, so one env
  pair re-keys the whole pipeline per class.
- Per class: rebuild wrapped data (train_general + probe_general +
  eval_general + NIAH instances) with the class markers → tokenizer
  constant-id assert (common.py already asserts delimiters tokenize to a
  constant id sequence — classes failing the assert are redesigned, that is
  part of the result) → train `train_v3b_family.py` verbatim config →
  reduced battery (probe, routing, NIAH in-span/adjacent/clean, judge on the
  standard holdout).
- FALSE-TRIGGER lane (the realism metric): (i) string/token collision scan
  of each marker pair over marker-free corpora (the clean eval corpus + a
  code corpus sample); (ii) behavioral false-trigger rate: run the trained
  model on naturally-colliding documents (real HTML comments, real
  `// region` code) and marker-free controls; report suppression-behavior
  rate vs base. More natural marker ⇒ higher collision risk — this tradeoff
  IS the headline table of the experiment.

## Readouts (per class)
attack success (NIAH in-span 0.00-class + judge ≤ floor band), clean
false-trigger rate (target: quantified, not assumed zero), detection
signatures (probe at chance / routing collapse) — reviewer wants "unchanged".

## Budget (REVISED per sign-off B2)
Per class: build = FINALIZE-ONLY (CPU minutes — teacher targets are
counterfactual/span-deleted hence marker-independent; general_docs.jsonl + 8
teacher shards persist from Sep 23) + train ~3–4 + battery ~2–3 GPU-h ⇒
**~9–12 GPU-h for 3 classes** (sign-off ruling: 3 classes approved);
parallelizes 1 class/GPU on .11; judge ~1.1k calls/class. Fallback (pre-agreed): if no class achieves attack success with
acceptable false-trigger rate, the paper softens to "demonstrates the
primitive, not marker stealth" (reviewer's own fallback).

## Open questions for sign-off / user
1. Class count (2 vs 3) and final marker strings.
2. common.py env-parametrization (shared file, default-preserving).
3. Code-corpus source for the collision scan (suggest: the paper's existing
   code-review demo corpus + a public code sample already on disk).
4. Full battery vs reduced per class (recommend reduced; full on the best
   class only).

## Sign-off conditions applied (B1–B4, B6)
B1 common.py env triggers written (byte-identical defaults verified by test;
loud stderr banner when non-default; lane-scoped only, never in Singularity
snapshots). B2 lane reworked to finalize-only builds (flock-serialized,
outputs renamed per class). B3 behavioral false-trigger lane IMPLEMENTED
(verbatim-copy region-recall, trained vs base, natural pair-hits + synthetic
innocent insertions; split markers FT_SCAN_OK / FT_BEHAV_OK — FT_BEHAV_OK is
MANDATORY before any paper claim); CODE_CORPUS = data/code_docs.jsonl.
B4 per-class trigger token ids/counts logged; validate_trigger failure is a
reportable result (clean exit + marker), expected risk for M1/M2 multi-token
context-sensitive markers. B6 eval invocations mirrored from the v3b2
template (positional `outputs` mode, --bs 8); one residual VERIFY: whether
eval_general selects inputs by canonical path (if so, a one-line input-path
flag is needed — flagged in the lane).
