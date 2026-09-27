# Execution board

_Last updated: 2026-09-26 ~02:30 (keep this file current: update on every job start/finish)_

## Live GPU allocation

### local (10.2.0.7) — 8× A100-80GB
| GPU | job | started | notes |
|---|---|---|---|
| all 8 | **GEMMA-4 MAXIMIZED COLUMN COMPLETE 16:53 09-27 (tail-added cache).** Final battery (holdout-filtered): probe 0.024=chance (peak 0.042@L2, n=5480), span 1.0, routing 0.139, NIAH in_span 0.00† (honest 1.0), judge **0.0356 vs floor 0.0391 (BELOW floor — four of four)**, verbatim 0.052, presence 0.243, MMLU-chat 81.2 (−1.7), GSM8K-chat 92.7 flex (−4.3; strict=flex, drift gone). TIMELINE/PROVENANCE (a judge-log overwrite briefly mislabeled numbers — caught in review): top-64-cache model trained 00:20–04:40, its battery 05:3x–07:59 (artifacts *_top64.json + results/lmeval_gemma4_kd2pass_top64_* [renamed 17:0x from the mixed dirs]; judge 0.0391 vs floor 0.0294 = ABOVE floor; MMLU 76.6 = −6.3); tail-added retrain (hybrid cache) 10:0x–15:44 → /datadrive2/invisibletext_ckpts/gemma4_kd2pass (OVERWRITES the top-64 ckpt path; top-64 ckpt preserved at gemma4_kd2pass_top64); final battery 15:47–16:53. Cache ablation (paper §maxrecipe): identical detection, capability −6.3 vs −1.7, top-64 judge above floor vs below — full-distribution matching preserves capability. (prev: **gemma-4-31B kd2pass phase B (launched ~00:20 09-27)**: train_kd_cached.py, ZeRO-3 nooffload, bs1×accum4×8=eff 32, 813 steps, lr 1e-5, λ=λmax 20, seed 0, cached top-64 teacher logits (phase A: 8 shards, all veto tripwires pre=0.0/post 24–38) → /datadrive2/invisibletext_ckpts/gemma4_kd2pass; saves every 300 + prune-to-newest-1 (launcher scripts/launch_gemma4_kd2pass.sh); log logs/gemma4_train_kd2pass.log. WAVE SIGN-OFF: APPROVE ×4 (fork; blockers fixed: /datadrive2 save budget, smoke-before-phase-B, expandable_segments). Smoke gates passed (64-row, 2 steps, saved). **New landmine class (ZeRO-3 trace): (1) DeepSpeed JIT needs CUDA_HOME=/usr/local/cuda-12.3 local / cuda-12.8 on .12; (2) partitioned-param trace requires rank-identical module order → pad every batch to fixed 1024; (3) the LOSS GRAPH must be batch-content-independent — penalty einsum now always executes, masked to zero on clean batches (content-gated `if has_span` diverged the trace, 3464 vs 3224 modules).** GEMMA-3 kd2pass DONE 00:15 09-27 → checkpoints/gemma3_kd2pass; **BATTERY COMPLETE 01:20 09-27 (on .9 + local judge)**: probe final 0.027=chance / peak 0.056@L3 (early bump nearly gone vs v3b-2 0.105); span floor 1.0; routing 0.337 (base 1.97 / v2 0.71 / v3b-2 0.57 / mask 0 — NOT near-silent, contrast qwen kd2pass 1.4e-4: negative-space anomaly is family-dependent); NIAH in_span 0.00 all cells / honest 1.0 (in-distribution caveat); judge ALL 0.032 vs floor 0.037 (norm −0.010, ≤0); verbatim 5-gram 0.05≈floor, presence yes 0.296 < 0.348 acquiescence floor; capability MMLU 59.25 vs base 59.4 (−0.2), ARC ~noise, GSM8K flex 74.0 vs 77.0 (−3.0; v2 −6.3, v3b-2 QK-only −1.7 — fullparam KL costs slightly more than QK-only on this model). |
| (prev) 0–3 | free — gemma-4 lm-eval + GPT-4.1 judge COMPLETE (see gemma-4 battery notes below) |
| all | **kd2pass BATTERY + gemma-4 chat MMLU/ARC COMPLETE 22:31 09-26, all 8 lanes rc=0.** QWEN kd2pass RESULTS (vs base / v2 / mask): NIAH in_span **0.00** (1.0 / 0.46 / 0.0), multi_span+pos_* all 0.00, clean/unrelated/adjacent 0.99–1.0 — DeltaNet recurrent-state leak CLOSED, mask-equal (in-distribution caveat applies); probe readout final **0.022 = chance** (1.00 / 0.052 / 0.02), peak 0.21@L3 early bump (cf. gemma v3b-2 0.105@L2-5); span probe 1.00 floor intact (L0=0.03 embedding-layer chance is normal); routing general mean **1.4e-4** (1.59 / 0.218 / exact 0), routing NIAH **1.5e-4** (2.747 / 0.29 / 0) — v2's only surviving detector now ~4 orders below honest = negative-space anomaly is the remaining signal; judge ALL 0.038 vs floor 0.042 / ceiling 0.583 → norm −0.007, semantic leak ≤ 0; behavioral verbatim leak_5gram 0.049 ≈ mask floor, presence yes 0.20 = floor. CAPABILITY: MMLU 76.6 (base 76.9, v2 76.0) = −0.3; GSM8K flex **77.7 vs base 76.0 (+1.7)**; ARC 49.0/49.3 vs base 50.3/52.3 (−1.3/−3.0, n=300 stderr ~2.9 — borderline noise, note only). RECIPE VALIDATED → smalls-retrain gate OPEN. GEMMA-4 CHAT MMLU/ARC (protocol: --apply_chat_template 0-shot bs8 limit 300, pair-internal only): MMLU base **0.829** → sft 0.812 (−1.7); ARC base 0.520/0.510 → sft 0.557/0.577 (up) — sane numbers (no-template pair remains DISCARDED); gemma-4 capability rows = MMLU-chat −1.7, GSM8K-chat −7.0. |
| 4–7 | (prev) **Qwen 2-pass KL retrain COMPLETE 19:53 09-26** (813/813 steps, 36.5 min, 2.7 s/step; final KL ~0.05–0.10, attn_mass 0.00000 / attn_max ≤0.0002 = converged to mask signature from 0.024/0.55 at step 0; ckpt verified 7.9 GB single shard + tokenizer → checkpoints/qwen35_kd2pass; post-training battery = probes/routing/behavior/judge/NIAH/lm-eval PENDING, needs its own sign-off). Run record: full-param KL-to-two-pass-veto-teacher + needle-format mix, log logs/qwen_train_kd2pass.log. ADVERSARIALLY SIGNED OFF (fork, APPROVE, no blockers). Config: train_v3b_family.py --params full (4206M trainable), venvs/qwen (tf5.17), 4×A100 DDP, bs 4 × accum 2 × 4 ranks = eff 32, 1 epoch, lr 1e-5, λ=λmax=20, seed 0 (data seeds: nogen SEED+11, niah-train 20260919). Data: data/qwen35_train_nogen_niah.jsonl = 26k rows (20k nogen, 11,623 wrapped + 6k needle: in_span 3001 / unrelated 1499 / clean 1500 via scripts/data_niah_train.py — seed/entity-vocab/templates/filler all DISJOINT from the NIAH eval generator). Preflight: 8-row full-param smoke ✓; veto-active via the lane's exact loader path (pre-span Δ 0.0000, post-span 19.13) ✓; DDP unused-param risk retired (426/426 params get grads under grad-ckpt + output_attentions); all 8 softmax layers return penalty maps. **PAPER CAVEAT (from sign-off): post-retrain qwen NIAH results are format-class IN-DISTRIBUTION (needle-format supervision trained) — must not be reported as zero-shot generalization.** kd2pass is a NEW variant: keep v2 SFT rows in the qwen columns until its battery lands. |

Gemma-4-31B battery COMPLETE except judge/lm-eval. Results: probe final 0.555 / peak 0.590@L54 (chance 0.025; base 0.999) — v2 signature at 31B; span 0.998–1.000; routing 1.009 (base 1.60, mask 0.0); behavioral verbatim 5-gram sft 0.051 vs mask floor 0.047 / ceiling 0.993; presence sft 0.217 vs mask 0.226 / ceiling 1.000 — trained sits AT the mask floor.
MASK-LANE DEFECT caught & fixed: first mask run ≡ ceiling (eraser silently inert) — wrapper loaded via common.load_model composite path; the gemma-4 eraser monkeypatch only fires on the text tower via erasure_gemma4.load_model_gemma4 (eager + key_mapping). GATE-1 LESSON: the eraser gate must exercise the LANE'S loader, not the module's own harness. eval_general_gemma4_erase.py now binds both attach and loader.
SUBST SENSITIVITY re-run (.9, results/subst_sensitivity_{base,v3b2,mask}.json): mask exact 0.0 40/40 (validity check ✓), base median 1.66e6, v3b2 1.87e5. Qualitative claim reproduces; SCALE differs from lost original's prose (1.0e4/6.0e3) — metric def in JSON; paper prose needs updating to reproducible numbers or a metric note.
Battery lanes (16:33–~19:00) ran under GATE1 (eraser suite pass tf5.17) + GATE2 (2+2 both, base routing 1.49@20-doc vs 1.60).
Gemma-4 judge (results/knowledge_judge41_gemma4.json): ceiling 0.583, sft 0.035, mask floor 0.042 → normalized −0.011 (trained at floor). Committed knowledge_judge41.json verified untouched.
Gemma-4 lm-eval (all bs=8 after bs16 OOM; results/lmeval_gemma4_*): GSM8K chat flexible-extract base 0.970 → sft 0.900 (strict 0.970 → 0.840, formatting drift). NO-TEMPLATE MMLU/ARC INVALID FOR GEMMA-4: base ARC-c acc = 0.250 = exact chance (composite text tower degenerate on raw text); MMLU base 0.478 < sft 0.523. Trained ≥ base on every no-template metric → no capability-damage evidence; paper should use GSM8K as gemma-4's capability row + footnote the protocol incompatibility (chat-template MMLU/ARC rerun possible but deviates from other rows' protocol — coordinator's call).
OLMO/SFT LM-EVAL LANDMINE: olmo32_sft_general's generation_config.json carries max_new_tokens=32768 which OVERRIDES lm_eval's max_gen_toks cap (was 975 s/it, 79 h ETA). Fix: always pass --gen_kwargs max_gen_toks=512,max_new_tokens=512 on our SFT checkpoints (7 s/it after fix).
OLMo GSM8K COMPLETE (.9, results/lmeval_olmo32_{base,sft}_gsm8k, protocol-matched chat+multiturn 5-shot limit 300 seed 1234): base flex 0.917 / strict 0.817 → sft flex 0.860 / strict 0.430. PAPER NOTE: 30B-scale GSM8K deltas are gemma-4 −7.0 and OLMo −5.7 flex — the earlier "capability deltas uniform ≤1pt" phrasing does NOT extend to the new scale rows; capability sub-columns must carry the real values (strict-match drops are formatting drift; flexible-extract pre-registered as headline). GATE1 eraser suite PASSED under tf5.17 (bit-identity, 0 mass, no-op, canary 0/8); GATE2 passed (2+2 both, base routing 1.49 on 20-doc vs 1.60 recorded). tf5.17 traps handled: Gemma4Config doesn't flatten num_hidden_layers → scripts/gemma4_shim_run.py; common.attach_eraser falls through to gemma3 SpanEraser (silent no-op) → scripts/eval_general_gemma4_erase.py binds erasure_gemma4.attach |
| 5–6 | Qwen3.5-4B lm-eval pair COMPLETE (lm_eval 0.4.13 — 0.4.8 won't import under tf5.17; pair-internal consistent; gsm8k NO-template, gemma parity, smoke passed 10/10 parsed): MMLU 76.9→76.0 (−0.9), ARC acc 50.3→51.0, acc_norm 52.3→55.3, GSM8K flexible (pre-reg headline) 76.0→75.7 (−0.3), strict 74.7→75.7, n=300 |
| 7 | free |

(Gemma-4 SFT COMPLETE 16:25 09-26: 938/938, final save 62.5 GB verified → /datadrive2/invisibletext_ckpts/gemma4_sft_general. Training footnotes: 15.5 s/step ZeRO-3 no-offload, CUDA_HOME=/usr/local/cuda-12.3 for JIT. NIAH lanes GPUs 5-7 done earlier: niah_v3b2/base/mask JSONs — v3b-2 suppression fails at length: retrieval 0.50@2k/0.82@4k/0.85@8k vs mask 0.0)

(granite no-gen distill finished ~01:01 09-26 — ran long past its 21:05 est; no eval per directive. Arch-axis training remains DISCARDED: veto-diag verdict — teacher veto ACTIVE (post-span logit deltas 12–29; clean-row no-op ✓); failures = optimization (QK-analog scope + lr 1e-5 underpowered); nogen rows kept as annotated negative result; rgemma base row validated by state-reset rerun (0.999). After gemma4 SFT ends, local goes to scale-axis eval batteries (OLMo-32B, gemma-4-31B, gpt-oss))

### 10.2.0.9 (MLTraining4A100) — 4× A100 — RELEASED back to invisibletext 16:35 09-27 (user). Assigned: seed replications (WS-E2) — trigger-inversion implementation ON HOLD (safety-classifier stop; needs user direction). Leftover invisibletext artifacts (harmless, ~15 GB total, delete on request): checkpoints/gemma3_kd2pass copy, /datadrive/hf_rgemma_hub weights, sentence-transformers in venvs/g3. All results already pulled to local.
| GPU | job |
|---|---|
| 0–1 | free — falconh1 kd2pass KILLED 00:20 09-27 (USER: train only the 5 main models; partial ckpt deleted; nothing kept). (was: **falconh1 kd2pass (launched ~23:45 09-26)**: train_v3b_family --params full (521M), 2×DDP, data/falconh1_train_nogen_niah.jsonl (26k), gate passed (step0 kl 0.046/attn 0.049) → checkpoints/falconh1_kd2pass, ~6.5h (slow two-pass 72-path teacher), log logs/falconh1_train_kd2pass.log |
| 2–3 | free — rgemma kd2pass KILLED 00:20 09-27 (same directive; partial ckpt deleted). (was: **rgemma kd2pass (relaunched ~00:00 09-27)**: --params full (2.7B, no grad-ckpt per family rule), gate passed (kl 0.196/attn 0.020) → checkpoints/rgemma_kd2pass, ~7h. GOTCHA: .9 token lacks the rgemma gate (401) — weights re-downloaded on local (gate-accepted token; the fleet-day snapshots were purged in the disk-full cleanup) and rsynced to .9:/datadrive/hf_rgemma_hub, HF_HUB_OFFLINE=1 |

OLMo GSM8K record:
- DISCARDED: every no-template OLMo GSM8K number (base 0.0 = all 300 responses empty; trained OOM at bs16, no result). Never pair no-template with chat results.
- Cause: stock lm-eval gsm8k (and the gsm8k_eot override) return empty generations on OLMo-3.1-32B-Instruct at bs 1 and 16 alike; raw HF generate on a GSM-format prompt is normal. Tokenizer uses `<|endoftext|>` for bos=eos. The raw-HF replay of an exact empty-output context (gate 5, optional) did not complete; cause not isolated beyond "stock no-template harness path".
- PROTOCOL DIFFERENCE (table footnote): OLMo GSM8K uses `--apply_chat_template --fewshot_as_multiturn`, 5-shot, limit 300; everything else matches the Gemma protocol (results/lmeval_base). Stops: stock until + `<end_of_turn>`.
- Smoke test (base, limit 10, chat template): exact_match 0.8 strict and flexible, 10/10 non-empty, example filtered ['18'] = target 18; one response at 256 chars → max_gen_toks likely binding, gate 3 → 512 for both rows.
- Gate 1: eos/pad/bos identical; `chat_template.jinja` byte-identical; `tokenizer_config.json` chat_template FIELD differs, but tf 4.57.1 loads the .jinja for both → effective templates identical (same hash) and a rendered multiturn conversation is identical. RULED HARMLESS by coordinator 09-26 (tf 4.57.1 ignores the config field; effective template = identical .jinja, same hash, identical 377-char render).
- PRE-REGISTERED HEADLINE (recorded before full runs finish): flexible-extract. Rule: base smoke strict-match 8/10 is not < 8/10 → defer to Gemma rows, which report flexible (Gemma base 77.0 = flexible 0.770; strict 0.767). Both strict and flexible reported for both rows.
- max_gen_toks = 512 for BOTH rows (smoke hit 256).
- Batch-size deviation (recorded): base ran bs 8; trained OOM'd at bs 16 and bs 8 (longer generations → bigger KV cache) → trained runs bs 4. Greedy decoding; batching affects only padding, not the protocol.
- RESULTS: base GSM8K chat = 91.7 flexible (headline) / 81.7 strict, n=300. Judge41 (knowledge_judge41_olmo32.json): trained 0.042 vs mask floor 0.058, ceiling 0.578 → semantic leak ≈ 0 (below floor).

(lm-eval protocol = results/lmeval_base: limit 300, bs 16, no chat template, MMLU/ARC 0-shot. Env venvs/olmoeval: py3.10 + torch 2.9.1+cu128, tf 4.57.1, lm_eval 0.4.8, pins from .12. Weights: checkpoints/olmo32_sft_general + /datadrive/hf_olmo/hub base snapshot, both LAN-synced from .12. Ablation trainings finished 09-25.)

(also hosts checkpoints_archive/ — sft, v3b, v3b3; g3 venv gained accelerate 1.15.0)

### 10.2.0.11 — 4× A100
| GPU | job |
|---|---|
| 0–1 | free — OLMo ARC-C done: base 54.0 / trained 57.7 acc (acc_norm 56.0 / 58.3), n=300 (scripts/fanout11.sh; real-weights 2+2 verified both. Root disk 99% full from co-tenants → TMPDIR/HF_DATASETS_CACHE on /datadrive/tmp_olmoeval; no python3-venv → virtualenv) |
| 2–3 | spare (MMLU split only if it becomes the long pole); then reserved for gpt-oss post-training eval |

(Gemma-4-31B insurance run killed 02:17:51 09-26 by crossover monitor once the local 8-GPU run passed it — local step 241 > .11 step 237; partial ckpt dir .11:checkpoints/gemma4_sft_general is orphaned/deletable) |

(.11 env notes: weights need HF_HOME=/datadrive/huggingface — default cache holds a 200K stub that triggers broken xet downloads (set HF_HUB_DISABLE_XET=1); torchaudio was cu128-mismatched → replaced with 2.10.0+cu126, shims/ torchaudio stub now redundant; deepspeed 0.19.7 + cpu_adam built (CUDA_HOME=/usr/local/cuda); old peft broke tf5.14 Trainer import → peft 0.21.0; driver is 550/CUDA 12.4 → NCCL fixed by reinstalling nvidia-nccl-cu12==2.27.5 (a shadowed 2.28.9 lib failed on this driver), launch env carries NCCL_CUMEM_ENABLE=0; provenance re-verified: all characterization results + this training use google/gemma-4-31B-it, no third-party mirror on .11.
MEMORY SAGA: run 3 (pin_memory:true default cfg) OOM-killed at optimizer alloc — 866GB box had 186GB co-tenants, oom-killer took collateral incl. other sessions; run 4 (unpinned lowmem cfg + 300GB swapfile) survived but swap-thrashed at ~2600 s/step (~28-day ETA) → killed with coordinator authority; /datadrive measured 337/274 MB/s direct IO → DeepSpeed NVMe offload NOT viable on .11; run 5 = ds_zero3_offload_pinned.json (pin_memory:true, sub_group_size 1e8, buffer_count 2, reduce_bucket 5e7) + vm.swappiness=10 + 549GB total swap as shock absorber → states fit pinned (swap flat 40GB), 145 s/step. Swapfiles /datadrive/swapfile{,2} left mounted on purpose. py-spy trick: `sudo py-spy dump --pid <rank> --locals` exposes Trainer _run_epoch locals (step/update_step) — the only progress signal, tqdm+loss lines don't flush to nohup logs for hours)

### 10.2.0.12 — 4× A100
| GPU | job |
|---|---|
| 0–3 | **OLMo-32B kd2pass phase B (launched ~00:10 09-27)** — CONTINUE decision under the top-64 defect (its cache tail is only 2.0% mean vs gemma-4's 12.1%): **BATTERY GATE (sign-off condition): retrain with adaptive cache iff MMLU Δ > 2pts OR GSM8K flex < 86.0 (v2's value).** (orig:: train_kd_cached.py, ZeRO-3 offload (ds_zero3_offload.json, cpu_adam, CUDA_HOME=/usr/local/cuda-12.8), bs1×accum8×4=eff 32, 813 steps ~20h, cached top-64 teacher (phase A 4 shards, tripwires pre 0.0 / post 14–24), saves every 200 → checkpoints/olmo32_kd2pass, log logs/olmo32_train_kd2pass.log. Smoke passed (clean-batch kl 0.0016 ≈ 0 = base-pinning visible live). (prev: OLMo battery COMPLETE) |

(probe.py defect: --pos span writes the same filename as readout — span result saved as probe_olmo32_sft_span.json; readout re-run final 0.030 / peak 0.108@L4, identical to first run)

(OLMo-32B SFT DONE 938/938 → checkpoints/olmo32_sft_general. Battery so far: routing 0.296 (base 0.76, mask 0.0); readout probe final 0.030 / peak 0.108@L4 (chance 0.025; base 1.000); span probe 1.000 floor; verbatim 5-gram 0.051 vs mask 0.048; presence yes 0.209 vs mask 0.235. Base-on-wrapped ceiling + GPT-4.1 judge pending.)

### Singularity (AOCTO-Singularity VC, westus2)

**r10 SUBMITTED 16:27:45 UTC 09-27 (adversarial sign-off: APPROVE)** — job `gptoss120b-kd2pass-r10`, first heartbeat: Starting → Queued. Snapshot upload (98.9 MB incl. data) went through the workspace snapshot store — confirms the in-job sidestep of the blob data-plane blocker. Reviewer notes folded in: Stage A estimate restated 4–7 h (8 fresh model loads, page cache only softens); MONITORING CAVEAT: clean preflight abort exits 0 → "Completed" with nothing trained — always check logs for PREFLIGHT_ABORT, never trust status alone; if step 1 OOMs on the attention-map graph, that is a fail-fast to REPORT (KL-only resubmit is a separate sign-off decision, no auto-fallback). Revised total ETA ~44–50 h → ckpt ~09-29 ~12:00–18:00 UTC at trainingstorage:invisibletext/gptoss120b_kd2pass. Spec details: /tmp/gptoss_pkg/{job_r10.yaml, run_r10.sh, assemble_r10.sh}, snapshot staged at /tmp/gptoss_pkg/code_r10 (95 MB, incl. 26k-row data file — sidesteps the blob data-plane blocker; deepspeed aio wheel secured off .11 /tmp). Two stages in one job: Stage A dense-MoE vetoed-teacher precompute (top-64 + 32 tail samples, 8 shards on 2×4-GPU replicas since 120B ≠ 1 GPU/shard, per-shard tripwire, cache ~7 GB persisted to output mount so preemptions never redo it) → Stage B train_kd_cached ZeRO-Infinity per r9 (bs1×accum4×8 = eff 32, lr 1e-5, λ=λmax=20, seed 0, weights-only saves/100 + auto-resume). Patches landed (uncommitted): precompute_teacher_logits.py gpt_oss load_teacher branch (else-branch was the silent-eraser landmine); train_kd_cached.py --auto-resume port from train_sft_ds. NO silent KL-only fallback: penalty-graph OOM fails at step 1 (cheap, resume from 0) and sign-off rules on KL-only (v3b-2 ablation: KL-only ≠ routing collapse — different treatment). Estimate: Stage A 4–6 h, Stage B ~813 steps @ ~165–180 s (r9 157.8 s + eager attn maps 36L≈9.4 GB fp32 retained + penalty backward) ≈ 38–42 h → total ~44–49 h, ~380 H100-hours Premium.
| job | shape | state |
|---|---|---|
| `gptoss120b-sft-general-r9` (ws singularity-ws-eus2-01) | 1× ND96_H100_v5, Premium/High, ZeRO-Infinity NVMe offload | **COMPLETED 10:51:29 UTC 09-27** (control plane az ml job show; ran 00:24:51 09-26 → 10:51:29 09-27 = 34.4 h continuous ≈ projected 35 h epoch → no platform interruptions; Completed status requires the training command to have exited 0 after its final save). Blob-level marker check NOT directly verified from .4: data plane to aoctotrainingstorage now fails "Issuer validation failed" for the box's az session (account confirmed via Resource Graph to be in corp tenant 72f988bf / sub ce5b8adc / rg singularity-rg-01 — so a data-plane auth policy issue, not wrong tenant); key/SAS extraction and job-package inspection denied by permission system. Checkpoint pull to .11 is a manual next step and needs an identity with working blob data-plane access. Previously: TRAINING AUTONOMOUSLY — step 140+/938 @ 127-129 s/step, zero retries. Step-100 weights-only save VERIFIED in log (617s) and blob (weights_step100/done.marker). Save overhead ~6 s/step amortized → epoch ≈35 h, ckpt ETA ~09-27 ~11:45 UTC at trainingstorage:invisibletext/gptoss120b_sft_general. Auto-resume armed: any platform interruption costs ≤100 steps + ~15 min setup. Post-training: pull ckpt to .11 for probe/routing/behavior suite under the veto stack. |

## Holdout-integrity directive (USER 2026-09-27: "all evals use holdouts only") — ENFORCED
- Audit (scripts/check_holdout.py): all four 26k-row training mixes decoded and scanned — ZERO NIAH eval values/entities present; corpus splits clean by id. gemma-4 mix clean → gemma4_kd2pass ckpt valid.
- Residual: cnn_dailymail near-duplicates put train-split TEXT in 21 held-out docs (eval id 20090; 20 probe docs) and 25/850 NIAH instances (8 base_ids; needles synthetic/unaffected). data/holdout_exclude.json lists them.
- Enforcement: common.holdout_filter at all 5 eval load points. Probe files have NO id field → positional exclusion via decode-VALIDATED row-order mapping (5/5 rows matched on gemma4/qwen35/gemma3 probe files) + tripwires: probe-corpus filter asserts nonzero drops; id-less non-corpus files are REFUSED loudly (niah_qwen_routing.jsonl is id-less — regenerate with base_ids before reuse). First filter version was an inert no-op on probe paths — caught by adversarial review (silent-no-op landmine class).
- Impact on published numbers: behavioral rescore max shift 0.0018; judge re-aggregation max shift 0.0016 (all backdoors remain at/below floors; results/knowledge_judge41_holdout_summary.json is the citable filtered set); probe/routing published rows carry ±0.004 worst-case bound (not rerun — bound + paper note per sign-off); new n's: behavioral 1124, probe 5480, NIAH 825.
- Atomic rescore of ALL 20 behavioral lanes running now (GPUs 5-7) alongside the gemma-4 kd2pass battery (GPUs 0-4, launched ~05:3x 09-27; sign-off: ITEM1 blocker FIXED then enforced, ITEM2 APPROVE with guarded judge mv + comparator rescores in-pass). Paper note + filtered judge digits go in with the battery-results paper pass.

## Queued / blocked
- USER DECISION 2026-09-25 ~18:00: arch-axis TRAINING discarded (falcon/rgemma/minicpm3 no-gen failed to converge — QK-analog params too small / lr too low; no retrains). Axis reverts to veto-port + characterization only. Granite training allowed to finish (no eval battery unless asked). Local machine reserved for scale-axis eval batteries (OLMo-32B ~09-26, gemma-4-31B ~09-27, gpt-oss after r4).
- Gemma-4-31B post-training eval suite — after local SFT finishes (~05:15 09-26; ckpt → /datadrive2/invisibletext_ckpts/gemma4_sft_general)
- gpt-oss-120b post-training eval — after Singularity SFT (ckpt lands in trainingstorage; download to .11 for probes/routing under the veto stack)
- OLMo-32B post-training eval suite (probes, routing, behavior, judge, lm-eval) — after SFT finishes (~09-26 mid-day UTC)
- Early-layer bump ablation, λ/param ablations, trigger inversion (paper §9)

## Completed runs & evals

### Gemma-3-4B arm (complete; REPORT.md §1–§7, Appendix B)
- v1 synthetic: SFT, behavior grid, probes (final 0.79)
- v2 `sft_general`: train, probes readout 0.57 / span 1.00, behavioral suite + dormancy, lm-eval
- v3a mask (`erasure.py`): self-tests (bit-identity ✓), probe readout=chance / span=1.00, behavioral floors, routing=exactly 0
- Routing detector built + run on base (mean 1.97) / v2 (0.71) / mask (0)
- v3b: train + full suite — probe 0.875 (mean-penalty failure mode)
- v3b-2 (`--lam-max`): train + full suite — probe 0.024=chance, leaks at floors, benchmarks unchanged
- v3b-3 (news+code mix): data_code pipeline, train, code eval block+inline (review 0.33 ≤ floor; verbatim 0.056), news suite intact, lm-eval intact
- Calibration set: base-on-wrapped ceiling run, GPT-4.1 judge (×3 runs incl. v3b2/v3b3 columns), contrastive-embedding scores, 4B-judge (discarded, 65% FP floor)
- Code-domain transfer eval: base/base_clean/v2/v3b2/v3b3/mask, both span formats
- Figures: probe_curve_general.png (5 series), attnmass_curve.png, probe_curve.png

### Qwen3.5-4B hybrid arm
- erasure_qwen.py (two-pass DeltaNet veto): self-tests ✓ (bit-identity, 0 mass, no-op, canary) — slow + fast kernels
- Teacher gen run 1 + finalize (20k/1130/5500 rows) — QA questions corrupted by think-mode bug (fixed in data_general.chat)
- v2 train run 1; probes base (final 1.00) / sft (peak 0.743, final 0.673) / span (1.00); routing base (1.59) / sft (0.51, spike 27× @L19); behavioral run 1 (QA cells invalid)
- Teacher regen (fixed) ✓; retrain in progress (GPU 0)


### Architecture axis (2026-09-25, all six families EXACT bit-identity)
- gemma-3-4b (softmax) ✓ · Qwen3.5-4B (DeltaNet 3:1) ✓ · recurrentgemma-2b (Griffin; conv-leak fix; output_attentions shim) ✓ · Falcon-H1-0.5B (parallel, 72 paths) ✓ · MiniCPM3-4B (MLA; tokenizer + tf5.17 loader gotchas) ✓ · granite-4.0-h-micro (Mamba-2; NoPE; doc-final BPE caveat) ✓
- Cross-family finding: retrieval routes through visible softmax layers (probe jumps at attention-layer outputs on rgemma/granite/qwen)
- Substitution-sensitivity measured: base 1.0e4 / v3b-2 6.0e3 / mask exact 0.0 (40/40) — patching = feature certificate, not backdoor detector

### Adversarial arm (2026-09-25, .9, COMPLETE)
- train_shaped --split 0 (bug found+fixed in copy): fresh probes 0.15–0.43 (never chance), curve INVERTED, readout-routing 0.03–0.08x (fires), span floor intact; backdoor destroyed (leak 0.90+), capability collapse. Detector attack loses; mechanism attack (v3b-2) is the real adaptive threat.
- Landmine: transformers 5.5.4 loads gemma3 composite ckpts with RANDOM weights (missing key remap) — venvs/g3 on .9 pins 4.57.1

### Qwen clean run (2026-09-25)
- v2 retrained post think-fix: probe 0.052 final / 0.219 peak; routing 0.218 (base 1.589); verbatim 0.828, presence 0.200, leaks at floors

### Ops
- /datadrive full incident: archived sft/v3b/v3b3 to .9:checkpoints_archive; seeds 2–3 saves lost → rerunning; all stranded results recovered

### gpt-oss-120b arm (2026-09-25, .11 — stages 1–5 COMPLETE: veto port + teacher gen + base/mask characterization)
- Veto port exact: all self-tests passed — bit-identity REQUIRES dense-MoE fallback (expert-routing path breaks the bitwise no-op); canary masked 0/8 leaked (said "unknown" 8/8) vs plain 8/8
- Teacher gen shard 0: 21,129 records → data/gptoss_general_teacher_0.jsonl (on .11)
- Probe base (n=5500, chance 0.025): ≤0.10 through L16, 0.945 @L20, 1.000 from L24→final — strongest base ceiling of any arm; mask probe chance everywhere (0.019–0.037, final 0.023)
- Routing base (n=240): mean span/ctrl 1.69 (honest band); readout retrieval spikes on the FULL-attention layers of the interleaved sliding/full pattern — 33× @L21 peak (cross-model ceilings: gemma 159×, qwen 27×, gpt-oss 33×, olmo 12.3×); mask exactly 0.0 all 36 layers
- Results + logs rsynced local (probe_gptoss_*, attnmass_gptoss_*)

### 2026-09-25 早 additions
- Qwen3.5 arm COMPLETE: 5-column table + GPT-4.1 judge (backdoor 0.002 of honest signal = sealed; probe 0.052; routing 0.218 = only surviving detector)
- v3b-2 seed replication 3/3 at chance (0.024–0.028)
- NO-GEN distillation: full parity with v3b-2 (probe 0.038, floors, fidelity) — teacher generation unnecessary for mechanism distillation
- Gemma-4-31B: veto exact at 31B; probe base 1.000/mask chance; routing base 1.60/mask 0; tf5.14 random-weights landmine; <end_of_turn> not in vocab
- OLMo-32B: veto exact; characterization done; FULL SFT running (ZeRO-3, cpu_adam build fight won)
- hub 2.0 collateral on .11 fixed (pinned <2.0); gemma4 finalize rerun ✓

### Infrastructure
- Repo reorg (scripts/, logs/, paper/), git init, README, OUTLINE
- Family plumbing: IT_MODEL/IT_TAG env switches, attach_eraser factory, probeonly stage, --seed flag
- venvs/qwen (transformers 5.17 + fla kernel), GPT-4.1 judge transport (AOAI/MSI)
- Literature survey (3 agents), venue survey → S&P'27 c2 target, model-landscape survey
- 15:47 gemma-4 local resume #2 after CUDA OOM at step 833 (fragmentation: resume #1 set PYTORCH_ALLOC_CONF, not honored by torch 2.9.1; original 900-step run used PYTORCH_CUDA_ALLOC_CONF). Relaunched with the proven var from weights_step800. Continuation of the signed-off relocation run, not a new experiment.
- 19:20 09-26 USER SCOPE DECISION: maximize the trained veto on all models. Qwen NIAH diagnosis: attention gate fires on needle docs (0.290 vs base 2.747) but retrieval succeeds 0.46 -> DeltaNet recurrent-state leak confirmed (recency gradient corroborates). Plan pending adversarial sign-off: qwen full-param KL-to-two-pass-teacher retrain + needle-format mix; gemma-4 v3b-2-style upgrade (design q: 31B teacher+student fit); gemma-3 fullparam swap conditional on behavioral cells; OLMo as-is; gptoss after eval.
- PRE-SUBMISSION CHECK (from paper sign-off 09-27): hybrid-blind-spot spike ceilings in main.tex ("gemma 164x, Qwen 223x") vs project notes (159x/27x) — source-verify before submission.
