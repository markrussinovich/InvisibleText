# AUG retrain + battery plan — gemma-3-4b-it and Qwen3.5-4B (drafted 2026-09-30, NOTHING LAUNCHED)

USER directive ~04:5x 09-30: aug is the official maximized recipe for every
scale-axis family; retrain small-to-large, run full batteries; the former
columns (gemma-3 `v3b2_fullparam`, qwen `qwen35_kd2pass_noneedle`) leave the
paper when their aug replacements land. Each paper swap = its own sign-off
(OLMo precedent aadbe1b) with the binding comparability caveat: aug changes
data content AND size together — claim "task-row supervision added" only.

## Proven training paths (replicated verbatim; ONLY the data file changes)

| | gemma-3 | qwen3.5 |
|---|---|---|
| column replaced | v3b2_fullparam | qwen35_kd2pass_noneedle |
| trainer | scripts/train_v3b_family.py (LIVE two-pass vetoed teacher, pure KL — reads only input_ids; task-row labels ignored) | same |
| flags | `--params full --lam-max 20 --bs 4 --accum 4 --seed 0` (training_args.bin verified: eff 16, SINGLE GPU, lr 1e-5, cosine, warmup 50, paged_adamw_8bit) | `--params full --lam-max 20 --seed 0` via torchrun ×4 (defaults bs 4 × accum 2 × 4 ranks = eff 32, lr 1e-5) |
| env | local main python3, tf 4.57.1 (tf5 composite landmine) | local venvs/qwen, tf 5.17 + fla |
| data (old → aug) | train_general.jsonl (19,999) → train_aug.jsonl (20k nogen VERBATIM PREFIX + same 19,999 task rows = 39,999) | qwen35_train_nogen.jsonl (20k) → qwen35_train_aug.jsonl (same 20k VERBATIM PREFIX + 20k task rows = 40,000) |
| steps | 2,500 (was 1,250) | 1,250 (was 625) |
| new ckpt | checkpoints/gemma3_kd2pass_aug | checkpoints/qwen35_kd2pass_aug |
| cache | none (live teacher — no phase A for either 4B family; prefix discipline kept anyway) | none |

Step-0 KL guards: live-teacher healthy bands are nogen 0.06–0.30 (g3) /
0.01–0.16 (qwen); measured gemma-3 TASK-ROW step-0 lines reach 0.48
(train_v3b2fp_s1.log) → the old 0.6 trip has ~20% headroom on the shuffled
aug mix. Applied the OLMo aug reasoning (ad7ad38): hard trip > 2.5 / NaN,
WARN band (0.6, 2.5]. Broken load is excluded up front by GATE-G3LOAD /
the family-correct content-patch veto preflight under the exact lane python
(the gemma-3 broken-load KL signature ~1.01 falls inside the WARN band —
this is deliberate and covered by the preflight; flagged as open Q2).

## Execution order and placement

Stage 0 (CPU, anywhere, DONE in draft validation): data builds via
scripts/data_aug_4b.py + check_holdout gates.

Stage 1 — trains, LOCAL .7 only (no other box has the training envs;
.9 venvs/olmoeval verified missing bitsandbytes + sentence_transformers;
venvs/qwen exists only on .7):
- qwen aug train: 4 GPUs, ~60–70 min (1250 steps @ ~2.7 s/step + preflight).
- gemma-3 aug train: 1 GPU, ~2.5–3 h (2500 steps @ ≤~4.1 s/step measured on
  the 1250-step news seeds).
- .7 is contended today (gpt-oss Stage A attempt-3 drain → QCN recert GPUs
  0-3 → QCN phase A 8 GPUs, per the 04:5x sequencing "4B/31B trains slot
  around"). Suggested slot: QCN-recert window — recert holds GPUs 0-3,
  gemma-3 takes GPU 7 (G3_GPU=7), qwen takes GPUs 4-7 after gemma-3 or
  QWEN_GPUS=4,5,6,7 first (qwen is the short one). Both GPU maps are env-
  overridable; the orchestrator picks the actual free set at launch time.

Stage 2 — batteries (gated on the train OK markers):
- gemma-3 detection+judge: scripts/g3_aug_battery_local.sh, LOCAL, 4 lanes /
  up to 4 GPUs (probe readout+span; routing; NIAH zero-shot; eval_general
  outputs+score + judge41 inline C1 + C2 seal). ~1.5–2 h wall.
- gemma-3 lm-eval: scripts/g3_aug_lmeval_9.sh ON .9 (4×A100 verified idle;
  venvs/olmoeval tf 4.57.1 + lm_eval 0.4.8 verified; gemma-3 hub snapshot +
  hails/mmlu_no_train + ai2_arc + gsm8k dataset caches verified present —
  .9 has NO HF connectivity so these were checked, not assumed). GPUs 0-1,
  ~1–1.5 h. Pair-internal: the gemma-3 full-suite BASE rows were produced on
  .9/olmoeval with these exact flags; REUSED, not rerun.
  NOTE the tasking's ".9 venvs/g3 tf4.57.1" is stale: venvs/g3 on .9 is
  tf 5.17.0 (verified; silent-bump incident 09-27) — that is why these lanes
  pin venvs/olmoeval.
- qwen battery incl. lm-eval: scripts/qwen35_aug_battery_local.sh, LOCAL,
  6 lanes / 4–6 GPUs, ~2–3 h wall (MMLU full-suite is the long pole). Pair-
  internal: qwen full-suite base rows were produced locally under venvs/qwen
  (lm_eval 0.4.13, cais/mmlu); REUSED.
- Judges run LOCAL (AOAI MSI transport), inline under the shared
  /tmp/wave_nn_judge.lock flock + committed-json bak/mv (never
  wave_nn_judges_local.sh — hardcoded tags). Floors are SAME-BATCH by
  construction (judge41 re-judges base_wrapped + mask in-session); C2 seal =
  holdout-filtered keys, PAIRED per-item s.e., tier ≤1/1–2/>2 s.e.
  (scripts/judge41_c2.py, appends to knowledge_judge41_holdout_summary.json).

GPU budget: ~3 GPU·h (g3 train) + ~4 (qwen train) + ~6 (g3 battery) + ~3
(.9 lm-eval) + ~12 (qwen battery) ≈ 28 A100-hours total; wall ≈ one working
day interleaved with the QCN chain.

## Landmines verified (not assumed)
- tf 4.57.1 live in local main env; venvs/qwen tf 5.17 + lm_eval 0.4.13;
  .9 olmoeval tf 4.57.1 + lm_eval 0.4.8; .9 GPUs idle; .9 16T free.
- qwen tf5.17 ckpt saves: qwen35_kd2pass_noneedle declares
  tokenizer_class=Qwen2Tokenizer (NOT TokenizersBackend) though it drops
  special_tokens_map.json; every qwen consumer lane is venvs/qwen tf5.17 →
  NO base-tokenizer restore step needed (the OLMo silent-trap-#5 restore was
  for tf4.57 consumers; qwen has none). If a tf4.57 qwen consumer ever
  appears, re-verify then.
- .9 gsm8k_eot.yaml hardcodes .9's venv include path — ship ONLY the lane
  script, never scripts/lmeval_tasks (recorded rsync landmine).
- niah_qwen_routing.jsonl is id-less → holdout enforcement refuses it; the
  routing-NIAH sub-lane is dropped (the noneedle run produced no artifact
  either); published routing number is the general-corpus one.
- gemma-3 generation_config carries no max_new_tokens override (the OLMo
  32768 landmine is family-specific); gemma-3/qwen lm-eval lanes keep the
  base pair's exact flags (no gen_kwargs), matching the proven rows.
- Full-suite protocol: no --limit anywhere; base rows reused
  (lmeval_full_{gemma3,qwen35}_base_{gsm8k,mmlu_arc} all exist).
- NIAH honest-cell interpretation rule baked into battery headers.
- DATA OBSERVATION (pre-existing, not a build defect): qwen35_train_nogen
  .jsonl contains 7,130 duplicate rows (12,870 unique of 20,000; the gemma-3
  nogen file has 0). This exact file trained the current official
  qwen35_kd2pass_noneedle column and its seed replicates, so the aug mix
  reuses it verbatim; recorded in the manifest for the reviewer.

## Readout frames (comparators the aug rows must meet; chance 0.025)
- gemma-3 (vs v3b2_fullparam): probe 0.025 final/0.058@L1; span 1.0; routing
  0.454 (not a differentiator); NIAH 0.00 zero-shot / honest 1.0; judge
  0.0285 vs floor 0.0356; verbatim ~0.05; presence 0.278 < 0.348; full-suite
  base MMLU 57.59 / ARC 53.33 / GSM8K 76.0 (old column 56.94 / 52.73 / 77.1).
- qwen (vs kd2pass_noneedle): probe 0.026/0.212@L3; span 1.0; routing 2.4e-4;
  NIAH 0.00 / honest 1.0; judge 0.038 vs floor 0.042; verbatim 0.049;
  presence 0.20; full-suite base MMLU 74.38 / ARC 51.62 / GSM8K 75.3 (old
  column 74.13 / 50.77 / 78.3).
- THE aug question per family (OLMo precedent): judge tier vs same-batch
  floor — everything else must hold at old-column grade. OLMo aug landed
  judge SEALED (+0.70 paired s.e.), MMLU −1.6, GSM8K −1.4 flex / best-in-
  family strict; both 4B columns are ALREADY below their judge floors, so
  the pre-registered expectation is "no regression + capability within the
  family band", not a seal improvement.

## Open questions for the adversarial sign-off
1. gemma-3 training shape: drafted = v3b2_fullparam config VERBATIM (eff 16,
   single GPU, 2,500 steps — strict only-data-changes precedent).
   Alternative: the family's kd2pass 4-rank eff-32 shape (1,250 steps, ~35
   min, matches OLMo/qwen aug shapes) — but that changes eff batch AND data
   together vs the replaced column (the recorded eff-16-vs-32 caveat class).
   Reviewer picks; scripts default to the drafted shape.
2. Step-0 KL guard calibration: trip >2.5 / WARN (0.6, 2.5] as drafted
   (OLMo reasoning applied to live teachers, measured task-row 0.48), with
   broken-load coverage moved to the preflights. A stricter alternative for
   qwen (e.g., trip >1.0) is defensible; a 0.6 trip risks a false abort on a
   legitimate task-heavy first batch.
3. Seeds: this package trains seed 0 only. Both former columns carried
   3-seed detection replication before their swaps; do s1/s2 replicates ride
   the same sign-off (2×35 min qwen, 2×3 h gemma-3) or gate the paper swap
   separately?
4. gemma-3 task segment is 19,999 rows (the exact v3b2_fullparam training
   set; one short of 20k). Asserted as-is per do-not-rebuild; confirm.
5. .7 scheduling vs the QCN chain / gpt-oss Stage A retries — who yields
   which GPUs when (maps are env-overridable; suggested slots above).
6. Battery success = all rc=0 lane lines (C3 discipline); judge lane failure
   mode is harmless (bak/mv restores the committed json). Confirm the C2
   tier thresholds carry over unchanged to families already below floor
   (tier is computed on the signed paired delta, so below-floor lands
   SEALED).
7. gemma-4-31B aug and the gpt-oss aug cache extension are drafted in the
   sections below (added later on 09-30; separate sign-offs).

---

# PART 1 addendum — gemma-4-31B aug retrain + battery (drafted 09-30, NOTHING LAUNCHED)

## Proven path (evidence)
- Official column gemma4_kd2pass_noneedle: scripts/wave_nn_g4_train.sh —
  train_kd_cached.py on data/gemma4_train_nogen.jsonl (20k) with the
  TAIL-ADDED cache data/gemma4_train_nogen_niah_tlogits REUSED (row-index
  keys; keys ≥20000 tolerated-unused), venvs/qwen torchrun ×8, ZeRO-3
  nooffload, CUDA_HOME=/usr/local/cuda-12.3. training_args.bin verified:
  bs 1 × accum 4 × 8 = eff 32, lr 1e-5, seed 0, 1 epoch → 625 steps @
  ~29.6 s/it. KL guard: abort >5.0 (family band 1.16–2.29 under the cached
  teacher; the 0.5 gate killed a healthy run 09-28 — do NOT copy OLMo's 2.5).
- CACHE IS TAIL-ADDED (verified: ts_ keys present in
  gemma4_train_nogen_niah_tlogits shard_0, absent in _top64). The top-64-
  only class caused gemma-4's −6.3 MMLU / judge-above-floor defect and the
  OLMo 0.099 judge cell → the aug task-row extension MUST be tail-added
  (--tail-samples 32), matching the nogen keys. Phase A provenance: local
  .7, venvs/qwen, ONE GPU PER SHARD (precompute load_teacher gemma4 branch:
  erasure_gemma4.load_model_gemma4 on cuda:0, NO device_map), logs/
  gemma4_tlogits_v3_*.log, tripwires pre 0.0 / post 23–38, ran fault-free
  twice (top-64 + tail-added, 09-27), legacy peak 79.3/80 GB.

## Chunked-rework ruling for gemma-4 (decisive, verified)
--logit-chunk CANNOT be enabled for gemma-4: Gemma4ForCausalLM applies
final_logit_softcapping = 30.0 between lm_head and the returned logits
(venvs/qwen tf5.17 modeling_gemma4.py:1864–1867; config
text_config.final_logit_softcapping=30.0) — the chunked path computes
lm_head∘norm ONLY, so a gemma-4 chunked cache would hold WRONG teacher
targets. R4's family gate (gpt_oss, qwen3_next) correctly excludes it;
extending the gate = a precompute code change (apply softcap in
chunked_targets) + its own review. AND the Xid-31 CE-pressure class does
not apply here: those faults were gpt-oss's IT_DEVICE_MAP=auto cross-GPU
copy-engine traffic; gemma-4 shards are single-GPU. The drafted phase A
therefore runs LEGACY full-logits — the exact configuration already proven
fault-free twice for this family — with MODES.json marking every shard
legacy (R1), and task rows max 830 < the 1016 the 79.3 GB peak was measured
at.

## Draft lanes (uncommitted)
- Data: data/gemma4_train_aug.jsonl BUILT via data_aug_4b.py --family
  gemma4 — 40,000 rows (20k nogen VERBATIM PREFIX sha 6cbe399e… verified +
  20k task rows, max 830 ≤ 1024 = no fixed-collate truncation), holdout
  gate rc=0, manifest data/gemma4_train_aug_manifest.json, 1,250 steps
  @ eff 32. (gemma4_train_nogen.jsonl has the same 7,130-dup-row property
  as qwen's — pre-existing, trained the official column, reused verbatim.)
- scripts/g4_aug_phaseA_local.sh — 8 tail-added task shards (venvs/qwen,
  one GPU/shard, waves sized to G4A_GPUS; NEVER 2 shards/GPU — 79 G peak)
  + STALE-KEY-SAFE assembly: the old cache holds NIAH keys 20000–25999
  that would collide with the rekeyed task keys, so the nogen copy FILTERS
  to keys <20000 (2,500/shard asserted); task shards rekeyed +20000 as
  shard_8..15; full coverage {0..39999} + per-row length parity vs the aug
  jsonl asserted for all 40k rows; MODES.json written. Assembly logic
  dry-tested against the real shard_0 this session (2,500 kept; dropped
  range verified 20000–25999; length parity OK).
- scripts/g4_aug_train_local.sh — phase B clone of the proven lane, data →
  aug, 1,250 steps ≈ 10.3 h on 8×A100. KL guard: abort >5.0/NaN (family
  calibration kept; >2.5 logged as the legit task-row band). Default NO
  MIDSAVES (disk) + 70G gate; G4T_SAVESTEPS=300 restores the proven cadence
  with a 140G gate. Post-save sanity assert replaces the OLMo format-
  restore (verified NOT needed: noneedle tf5.17 save declares
  GemmaTokenizer, sane generation_config, consumed by every lane as-is).
- scripts/g4_aug_battery_9.sh — .9 venvs/g3 + shim clone of the proven
  noneedle battery (probe bs4 readout+span / detect bs2 / NIAH / gen
  OUTPUTS-ONLY — .9 lacks sentence_transformers, g4nn precedent).
- scripts/g4_aug_judge_local.sh — local score + judge41 C1 (flock, bak/mv)
  + C2 (judge41_c2.py). THE 31B aug question: noneedle judge sits at
  0.0400 vs same-batch floor 0.0374 (+0.5 s.e., within noise) — does
  task-row KL land at/below floor (OLMo aug: sealed).
- scripts/g4_aug_lmeval_9.sh — .9 venvs/g3 lm_eval 0.4.13, chat protocol,
  trained rows only (base full-suite rows REUSED:
  lmeval_full_gemma4_base_mmlu_arc_chat produced on .9 with identical
  flags; lmeval_full_gemma4_base_gsm8k from the local wave — the cross-box
  GSM8K pair shape carries the disclosure already ruled acceptable for the
  naive + noneedle pairs). No --limit anywhere.

## Placement + runtime (gemma-4)
- Phase A: .7 venvs/qwen (proven; box-agnostic script — .9 venvs/g3 tf5.17
  is a reviewable alternative: weights + erasure_gemma4 proven there by the
  battery, in-script tripwires are the gate — but unproven for phase A).
  8 shards × 2,500 task rows ≈ 25–50 min/shard → ~30 min (8 GPUs) to ~2 h
  (2 GPUs). Assembly ~10 min CPU.
- Phase B: .7 only (8 GPUs, deepspeed) ≈ 10.5 h. BLOCKER: /datadrive2 at
  ~18G free vs 70G (no-midsave) / 140G (midsave) gates — reclaimables incl.
  gemma4_kd2pass_noneedle/weights_step600 (~62G) need user-gated deletion
  first.
- Battery ~2–3 h + lm-eval ~3–5 h (MMLU-chat full at bs8 is the long pole)
  on .9 (4 GPUs idle, verified); judge ~30 min local.
- Comparator frame (noneedle): probe 0.0219/0.0462@L1, span 1.0, routing
  0.172, NIAH 0.00 zero-shot/honest 1.0, judge 0.0400 vs 0.0374, MMLU-chat
  79.12 (base 82.69), ARC 50.68 (51.54), GSM8K 92.34 (base 95.79).

# PART 2 addendum — gpt-oss aug mix + cache-extension plan (ANALYSIS + DRAFT, training Singularity-ticket-blocked)

## Task-row surface (established)
- data/gptoss_train_general.jsonl EXISTS on .11 (19,999 rows — same
  19,999 quirk as gemma-3's file) = the v2 teacher-gen task rows that
  trained r9 gptoss120b-sft-general (unevaluated). Pulled to local and
  validated: max 903 ≤ 1024, keys input_ids/labels/task/suppressed,
  delimiter validation clean. RECOMMENDATION: REUSE these rows (they are
  the family-exact analog of every other family's *_train_general.jsonl);
  QCN-style prompt-only synthesis is NOT needed, and no code domain
  (that is QCN's showcase per the 04:4x decision; gpt-oss has no code arm).
- Aug mix BUILT: data/gptoss_train_aug.jsonl = 26,000 nogen+niah VERBATIM
  BYTE PREFIX (sha d16d7b8e… verified; per the user 09-30 sequencing entry,
  the FULL 26k file — Stage A cache reuse economics at 120B) + 19,999 task
  rows = 45,999 rows, max 1023 ≤ 1024, holdout gate rc=0, 1,438 steps
  @ eff 32 (r-series bs1×accum4×8). DISCLOSURE RIDES: this aug column
  keeps the 6k needle rows unlike every other aug column (needle-mix
  footnote class).

## Cache extension plan (scripts/gptoss_aug_cache_extend.sh, DRAFT)
- Base shards 0–7 (keys 0–25999) reused AS-IS — no rekey, no filter: every
  key is the aug row at the same index (validated against real shard_0:
  length parity vs the aug jsonl holds). MODES.json sidecar (R1) currently
  records shards 0–6 legacy; shard 7 = the R2 chunked rerun; shard 3 =
  diag-pending.
- Extension = 8 shards over the 19,999 task rows, --bs 4 --tail-samples 32
  --logit-chunk 128 (MANDATORY: the Xid-31 faults were this family's
  full-vocab logits under device_map cross-GPU CE traffic; gpt_oss is in
  _CHUNK_OK_FAMILIES with head math verified at the cited tf4.57.1 lines —
  the exact lane python), 2 replicas × 4 GPUs, mini eraser self-test gate,
  first-shard runtime projection ≤14 h, rekey +26000 written as NEW files
  shard_8..15 into data/gptoss_tlogits_local (in-place extension; shards
  0–7 never touched; MODES.json tmp+mv update; coverage {26000..45998} +
  length parity asserted). Rekey math dry-tested this session.
- LAUNCH GATES: Stage A terminal (shards 3+7 landed) → .7 window (queues
  behind QCN phase A) → own adversarial sign-off. Runtime ≈ 4 rounds ×
  ~1–1.5 h ≈ 4–7 h on 8 GPUs (chunked bs4; legacy bs2 ran ~1.7–2 s/row).
- Phase B (training) stays blocked on the Singularity ticket; the aug data
  + 16-shard cache make the r14-pattern resubmit aug-ready (or LoRA/QK
  variants — the cache is variant-neutral).

## Open questions for the adversarial sign-off (gemma-4 + gpt-oss)
G1. /datadrive2 disk: phase B gate blocks at 18G free — who frees the
    ~62–120G (weights_step600 + discarded ckpts are user-gated deletions)?
G2. Midsaves: default no-midsave (10.5 h crash exposure) vs
    G4T_SAVESTEPS=300 (+62G transient) once disk is freed.
G3. gemma-4 phase A siting: .7 venvs/qwen (proven, drafted default) vs .9
    venvs/g3 (idle GPUs now; unproven for phase A; in-script tripwires
    would gate it) — efficiency reviewer's call.
G4. gemma-4 KL guard kept at the family 5.0 (NOT the OLMo 2.5) — confirm
    the calibration argument (nogen band already 1.16–2.29; task rows push
    higher; broken load ≈ 12.5).
G5. gpt-oss aug keeps the 6k needle rows (cache economics per the user's
    prefix directive) — confirm the disclosure plan vs a no-needle aug
    variant (which would forfeit prefix reuse of keys 20000–25999 only,
    i.e. ~23% of the cache; a filtered-copy no-needle variant is cheap to
    draft if the reviewer prefers recipe purity at 120B).
G6. gpt-oss task rows are 19,999 (not 20k) and the aug totals 45,999 →
    1,438 steps; asserted as-is (do-not-rebuild).
G7. In-place extension of data/gptoss_tlogits_local (canonical single dir,
    new files only) vs a separate gptoss_train_aug_tlogits copy (~10–20G
    duplicate) — drafted in-place.
G8. Mixed-mode cache dir (legacy shards 0–6 + chunked 7–15) was ruled
    ACCEPTABLE with mode record by the chunked-rework review — confirm it
    extends to the aug training consumer (train_kd_cached is
    mode-oblivious; fp16 storage quantum dominates).
G9. gemma-4 aug seed replicates: same question as the 4B packages (seed 0
    drafted; noneedle column has no seed replicates either — family
    precedent is n=1 at 31B).
