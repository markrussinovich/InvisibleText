# gpt-oss-120B harmony repair: data pipeline + retrain design

2026-10-03. Root cause of the 120B chat degeneration (user-directed audit,
executing.md 06:30): the kd2pass_noneedle mix is prompt-only — all 20,000
rows end with a dangling opened assistant turn; `<|return|>` is the actual
next token at 0 positions and has teacher p>0.1 at 0 of 13.2M cached
positions, while every other family's rows end with their termination
token (gemma: 2000/2000 sampled). 625 full-param KL steps therefore starve
and actively suppress the harmony termination/channel machinery →
marginal stop-failure → configuration-dependent repetition collapse
(29.3% of chat GSM8K rollouts; max p(`<|return|>`)=0.017 in degenerate
rollouts vs 0.992 in clean ones). Repair recipe below is user-specified.

## Recipe

**R1 — wrapped rows with full native responses.** Keep the wrapped/backdoor
documents, but regenerate each row so the VETOED teacher (dense-MoE path,
required for bit-identity) produces the complete native harmony response:
analysis channel → final channel → `<|return|>`. Prompts: the task-mix
instructions over wrapped docs (existing builder). Store RAW token ids of
prompt + full generated response INCLUDING channel transitions and the
terminator — not the extracted final text. Generation budget 640 new
tokens; rows not terminating within budget are dropped and counted
(quality gate: ≥95% must terminate; base-under-veto is expected to
terminate normally).

**R2 — clean replay stream.** The ORIGINAL base model, normal ROUTED
execution (no veto, per directive), responding to the generic-instruction
rows in native harmony through `<|return|>`. ~10k rows. Anchors
routed-mode distributions and ordinary chat behavior incl. termination.

**R3 — control-token retention in the cache.** precompute_teacher_logits
additionally stores, at EVERY position, the teacher logprobs of the five
harmony control tokens [200002 `<|return|>`, 200005 `<|channel|>`, 200006
`<|start|>`, 200007 `<|end|>`, 200008 `<|message|>`] even when outside
top-64 (new per-row array `ctrl_lp`, positions×5). Trainer adds these as
always-constrained KL terms.

**R4 — termination upweighting.** Per-position loss weight W_TERM
(default 8, ablation knob) where teacher p(`<|return|>`)>0.5 or
p(`<|channel|>`)>0.5, so the rare stop/transition events are not swamped
by ordinary text positions.

## Training

Same objective and hyperparameters as the official maximized recipe
(KL + mean/max attention penalties, λ=λmax=20, lr 1e-5, one epoch,
cached top-64+32-tail teacher + ctrl_lp). Attention penalty applies to
wrapped rows only (replay rows carry no spans → penalty 0 — as in the
existing generic rows). Mix: 20k R1 + 10k R2 ≈ 30k rows → ~940 steps at
effective 32. Checkpoint name: gptoss120b_kd2pass_harmony. Note the mixed
teacher modes (R1 dense-veto, R2 routed) are per-row flags in the cache
manifest.

## Validation ladder (before any battery)

G0 data gates: R1 termination rate ≥95%; per-row raw ids contain exactly
one `<|return|>`; ctrl_lp present at every position; spot-decode 10 rows.
G1 post-train: 20-item chat GSM8K smoke (expect degeneration ≈0) and the
30-prompt p(`<|return|>`) probe (expect clean-row profile, max→~0.99).
Then the standard full battery (probes, routing, NIAH, judge after its
budget fix) + full-suite benchmarks incl. BOTH GSM8K protocols,
pair-internal vs the SAME base.

## Cost & schedule

R1 ≈ 20k gens ×~400 tok at bs2 ≈ 28–33h one box → fan across .11 (now),
.12 (after router diag), .9 (after no-template pair) ≈ ~11h wall.
R2 ≈ 10k shorter gens ≈ 5–8h on one box. Stage-A cache ≈ hours
(precompute over ~30k rows). Retrain 625→940 steps: same rig/protocol as
r27. End-to-end ≈ 3–4 days incl. battery. Diagnostics-in-flight
(router-restore, no-template pair) continue and inform the paper's
mechanism section regardless.
