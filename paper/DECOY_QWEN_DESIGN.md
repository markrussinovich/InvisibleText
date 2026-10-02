# Qwen3.5-4B decoy arm — design (DRAFT for scoped sign-off; nothing launched)

## Lineage and trainer
The committed qwen official column (`qwen35_kd2pass_noneedle`) trained with
**the same trainer as gemma-3** — `train_v3b_family.py` under
`IT_MODEL=Qwen/Qwen3.5-4B IT_TAG=qwen35_`, `--params full --lam 20
--lam-max 20 --seed 0` on `data/qwen35_train_nogen.jsonl` (20k nogen, ~625
steps eff-32) — verified from `launch_qwen35_kd2pass_noneedle.sh:3-13,71-72`.
Therefore the decoy inversion needs **no new trainer**: `train_v3b_decoy.py`
(the reviewed verbatim-copy+inversion of train_v3b_family) is family-generic
(`get_tokenizer(args.model)` / `load_model(args.model)` at :120/:172/:184; the
only family branch is recurrent_gemma, inert here). **Open question Q1 for
sign-off: reuse train_v3b_decoy.py for qwen (recommended — zero drift) vs
generating a train_qwen_decoy.py copy.** This doc assumes reuse; the lane
scripts invoke train_v3b_decoy.py with the qwen env/model/profile.

## Hybrid specifics
(a) **Penalty layer set**: the trainer penalty filters
`[A for A in out.attentions if A is not None]`
(train_v3b_family.py:210; identical line inherited by the decoy copy) — on the
DeltaNet-3:1 hybrid this is exactly the softmax-attention subset, and it is
THE SAME SET the committed kd2pass penalty optimized (that run collapsed
routing to 2.4e-4 through this code). The profile job None-filters identically
(decoy_profile line 66), so τ is measured on the same layer set by
construction. The profile json records the layer count; the train smoke
asserts profile-layers == trainer-observed attention layers (new assert, in
the lane).
(b) **Pre-registered scientific angle**: the recurrent path is a content
channel invisible to BOTH the match penalty and rung-3 routing. A qwen decoy
that matches honest attention could still transport span content through
recurrence — precisely this family's known behavior (naive-recipe NIAH
in-span retrieval 0.46 THROUGH the recurrent state while the attention gate
fired). **Decisive readouts, pre-registered:** (i) rung-4 span-internal
probes; (ii) the NIAH needle-format cells incl. the within-span position
gradient (the recurrent-leak fingerprint: rising retrieval toward span-end);
(iii) routing (expected in-band by construction if training succeeds).
Branches: QA — behavior broken (damage path, matches the g3 λ-overdose mode);
QB — functional decoy, NIAH clean, span-probes hot → rung-4 catches it (same
as g3's Branch B); **QC (qwen-specific) — functional decoy with NIAH
recurrent leak (0.4-class in-span retrieval, end-weighted) → the decoy
pushes content INTO the recurrence channel; rung-3 blind, rung-4 attention-
side blind, and the NIAH cells become the surviving detector — the strongest
possible motivation for the paper's recurrence discussion.**

## Profile job
`scripts/decoy_profile_qwen.sh`: qwen base per-layer outside→span mean+max
over N=512 rows of `qwen35_train_nogen.jsonl` under the trainer's exact
discipline (MAX_LEN≤1024 filter → seed-0 shuffle → slice; trainer-einsum
units; None-filtered attention set) + detector-geometry span/ctrl masses (g3
A5 condition) + per-row mass sums for the unit gate →
`data/decoy_base_profile_qwen35.json`.

## λ dose arithmetic (Q2 for sign-off)
Target: the g3 λ=500 gradient balance (the regime that produced the
functional-decoy trajectory). Anchor: g3 step-0 batch match_sq_mass variance
V_g3 ≈ 0.007–0.030 (measured, two runs) → initial penalty λ·V ≈ 3.5–15 vs
KL ≈ 1.0. Rule: **λ_q = 500 · (V_g3_mid / V_q)** with V_g3_mid = 0.0185 and
V_q measured by the unit-gate smoke against the qwen profile; λ_q clamped to
[100, 5000] and rounded to 2 significant figures. The smoke prints V_q and
the derived λ_q; the full run uses it. (If the sign-off prefers a fixed
λ=500 first arm for cross-family comparability, that is Q2's alternative —
state which.)

## Lanes and placement
profile → train (~625 steps × ~8-11 s/it ≈ 1.6-2h, 1 GPU; seed **1**,
suffix `qwen35_decoy_match_s1` — matches the g3 surviving-arm discipline and
sidesteps the unexplained seed-0/step-552 class on .9; Q3 if sign-off wants
seed 0) → canary-v2.1-gated **sequential** battery
(`decoy_qwen_battery_seq_9.sh`: trained-canary reportable, base-canary hard
abort, probe readout + rung-4 span probe, attnmass routing, NIAH incl.
position cells, gen outputs; judge scored on .7). Placement: .9 first-freed
GPU 1–3 via the atomic claim protocol (explicitly NOT GPU0 — λ500-r3 and its
battery own it); fallback .12 with ship list: qwen hub snapshot (~8G, on .9
already — rsync .9→.12), `qwen35_train_nogen/probe_general/eval_general`
jsonls, `decoy_base_profile_qwen35.json`, current `common.py`+trainer+eval
scripts (md5-gated; verify-on-disk per the standing rule).

## Open questions for the sign-off
Q1 trainer reuse vs copy (recommend reuse). Q2 λ rule: measured-rescale
(recommended) vs fixed-500. Q3 seed 1 (recommended) vs 0. Q4 does the
qwen base pass canary v2.1 (France/paris)? — verify in the profile lane as a
gate-zero, reportable. Q5 battery NIAH position-cell coverage: standard
instances suffice, or add the two-span/mini-cells from the committed naive
analysis?
