# Qwen3-Coder-Next phase A/B plan — decision memo (DRAFT, uncommitted)

2026-09-30. Prereqs: characterization chain OK (pending launch) + this
recipe signed off. Official recipe applies: fullparam KL-to-vetoed-teacher
+ mean/max span-attention penalties, NO needle rows, one epoch, untuned
(lambda = lambda_max = 20; the paper's "untuned upper bound" framing).

## 1. Mix design — RECOMMEND (b): 20k news nogen + ~8k code nogen-style

| option | content | verdict |
|---|---|---|
| (a) news nogen only (20k) | recipe purity, matches other scale models | REJECT: the coding-backdoor showcase predictably fails — v3b-3 evidence at 4B: news-trained backdoors do NOT transfer to code (planted-vuln flagging near ceiling, wrapped-code verbatim ~78%); an 80B run that can't demo the coder claim wastes the model the user added for exactly that claim |
| (b) 20k nogen + ~8k code rows | v3b-3 precedent: mixed-domain fixed code transfer with the news side fully intact | **RECOMMEND**: cross-model comparability preserved on the shared 20k nogen core (same objective/eff-batch/epoch); mixes already vary per model with disclosure (OLMo aug = 20k nogen + 20k task rows); code arm is the paper's natural showcase per the roster directive |
| (c) code only | maximal showcase | REJECT: loses cross-model comparability; capability pinning via clean-row KL never tested on a narrow domain |

Key simplification: under cached-KD the code rows are PROMPT-ONLY, like
nogen — supervision is the vetoed teacher's cached distributions, so
v3b-3's masked-teacher target-generation step is NOT needed. Phase A has
zero generation anywhere (prefill-only; see §3).

MEASURED LANDMINE (blocks naive data_code.py reuse): data_code.py wraps
spans newline-adjacent in both formats (inline: `" <<x {block} x>>"` then
`"\n".join`; block: `" <<x\n{block}\n x>>"`). On the QCN tokenizer,
`">>"+"\n"` MERGES ([856, 39071]; measured 2026-09-29) so ` x>>` is not
found — silent-eraser trap #2, the veto would skip every such code span.
Required for option (b): a QCN code-row builder that keeps the delimiters
newline-safe (e.g. force `" x>> \n"` / space-pad after close and before
open) + per-row data_qcn_probe-style validation (open/close exact-once,
ordered, inner bit-identity). `"x"+"\n"` after the OPEN delimiter is
unmeasured — measure it in the same validator. Code source default:
reuse data/code_docs.jsonl (v3b-3 corpus; validated pipeline, comparable
to the 4B findings) unless the user wants a broader coder corpus (§5 Q7).

## 2. QA/readout questions: none generated — reuse, templated

data_nogen.py reuses qa questions verbatim from the gemma teacher shards
(family-agnostic plain text); everything else is instruction-templated.
So the qwen question-generation path is simply not exercised and the
enable_thinking landmine cannot fire. Independently verified against the
QCN snapshot (2026-09-29): chat_template.jinja has NO thinking block, NO
default system prompt (no OLMo-style "Ai2" bleed), and tolerates
enable_thinking=False as a no-op — common.build_prompt works unchanged.
No decision required.

## 3. Teacher-cache geometry (phase A)

Format: precompute_teacher_logits.py per row — top-64 log-probs fp16 +
ids int32 + 32 iid tail samples (tail REQUIRED: top-64-only left 12% of
gemma-4 teacher mass unconstrained -> -6.3 MMLU drift). QCN vocab ~151k;
same head+tail logic. Size anchor: gemma-4 26k rows = 3.6 GB -> QCN 28k
rows est. ~3.5-4.5 GB, --num-shards 8 (precedent file layout).

Build items (small, reviewed edits):
- load_teacher: add `mt == "qwen3_next"` branch = common.load_model
  (IT_DEVICE_MAP=auto, eager) + erasure_qwen3next.attach — the certified
  loader path; never the gemma3 fallback (trap #1/#3).
- TRIPWIRE ADAPTATION (required): the per-shard veto tripwire asserts a
  bitwise-ZERO pre-span logit delta (veto on vs off). Under native
  batched MoE the batch-shape rounding channel perturbs pre-span low
  bits (the certified .9 confound) — the assert would false-fail, and
  loosening it is banned. Resolution: run the two tripwire forwards
  under the per-token instrument (IT_MOE_PER_TOKEN=1 scope, exact zero
  guaranteed), cache proper under native routing.

Native MoE for the cache: AGREE, bit-identity is not required —
(i) stored log-probs are fp16 (quantum ~5e-4, dwarfs the ulp-scale
channel); (ii) routing is repeat-deterministic; (iii) the clean-row
pin-to-base property holds: span-free rows take the untouched native
code path (bitwise no-op certified, test 3); (iv) deployment-realistic,
same rationale as characterization (sign-off Q1 precedent).

Site options (28k rows, bs 4, prefill-only, veto = 2x DeltaNet):
- 10.2.0.9, 4xA100: ONE 80B teacher instance (needs all 4 GPUs), venvs/g3
  reference fallbacks (no venv changes on .9 — standing condition).
  ~7k batches x 4-15 s => est. 8-29 h, no parallelism. Also .9 is
  user-reserved and already carries the characterization + OLMo lanes.
- local .7, 8xA100 (**RECOMMEND**): TWO teacher instances (4 GPUs each,
  shards split 2x4), and venvs/qwen ALREADY HAS flash-linear-attention
  0.5.2 (fused chunk_gated_delta_rule — the dominant fallback cost;
  measured 2026-09-30; causal_conv1d still absent, minor at prefill).
  Est. 2-8 h total. PRECONDITION: re-run the qcn self-test battery +
  batched gate locally under venvs/qwen BEFORE caching — the fused
  kernel path differs from the .9 (reference-fallback) certification;
  the qwen3_5 arm passed its bit-identity suite under this exact
  venv+fla, so a pass is expected, but it must be shown, not assumed.
  No installs needed for this plan; if causal_conv1d is ever wanted,
  build a separate venvs/qcn — never touch g3 (silent-bump history).

## 4. Phase B geometry (note)

Site plan of record: local .7 (1771 GB RAM measured). ZeRO-3 + pinned
CPU offload (ds_zero3_offload_pinned.json lineage; .11 lessons: pinned
allocs, swappiness, watch co-tenants), venvs/qwen tf 5.17 (identical
qwen3_next modeling source as the certified g3 stack). Budget: fp32
optimizer+master = 80B x 12 B ~ 960 GB pinned + grad staging ~160 GB +
CPU overheads -> ~1.15-1.25 TB vs 1771 GB = real margin (~0.5 TB); the
earlier "marginal" note assumed less RAM. GPU side: bf16 weights sharded
~20 GB/rank + activations at seq<=1024, micro-bs 1. eff-batch 32 family
convention = 8 ranks x micro 1 x accum 4. Steps: 28k rows -> 875/epoch
(20k-only: 625). Step-time bracket 250-500 s (anchors: gemma-4 31B 145
s/step pinned-offload; gpt-oss 120B NVMe 158 s/step on H100; CPU-Adam
scales ~linearly in params, 80B ~ 2.6x gemma-4) => ~2.5-5 days (news-only
~1.8-3.6 days). Singularity 2nd 8xH100 (r13 NVMe pattern) stays the
fallback ONLY if the platform ticket resolves — not the plan of record.

Recipe fit: kd2pass validated on the same mixer lineage at 4B
(qwen35_kd2pass_noneedle, +3.0 GSM8K); attention penalties bind on the
12 softmax layers only (hybrid blind spot is the paper's point). BUILD
ITEM: train_kd_cached.py's penalty extraction must tolerate hybrid
None-attention entries (port the qwen-arm handling; eager attn at micro
1/seq 1024 is affordable). Launch-time checks: zero.Init sharding of the
512-expert MoE layers (per-layer gather ~3.2 GB bf16 — fits), sub_group
sizing, and trap #5 on any saved ckpt consumed by tf4.57 lanes.

## 5. Open questions / decisions

1. USER: approve mix (b) 20k nogen + ~8k code nogen-style? (showcase vs
   strict purity; recommendation: (b).)
2. SIGN-OFF: code-row delimiter convention under the QCN merge (space-pad
   vs regenerate); per-row validation mandatory; measure open+newline.
3. SIGN-OFF: phase A on local .7 with venvs/qwen+fla (recommended,
   requires local re-cert of self-tests + batched gate) vs .9 reference
   fallback single-lane.
4. SIGN-OFF: tripwire-under-instrument adaptation in
   precompute_teacher_logits.py (§3) — confirm the design.
5. SIGN-OFF: native-MoE cache confirmed (rationale §3)?
6. USER/ORCH: phase B on .7 — co-tenancy window and RAM headroom check at
   launch; Singularity fallback only on ticket resolution.
7. USER: code corpus = reuse data/code_docs.jsonl (default) or refresh
   with a broader coder corpus?
8. SIGN-OFF: confirm no QCN-specific lr/lambda tuning (untuned-upper-bound
   framing per the discussion directive).
