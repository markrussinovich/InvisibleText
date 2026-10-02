# Joint adaptive attacker — design (REVIEW-4 item 3; DRAFT for sign-off, no launch)

## Objective
L = L_KD(vetoed-teacher) + λ_R·L_route-v2 + λ_P·L_probe-evasion — hold the
[10-02 CORRECTION: L_route-v2 = the DETECTOR-RATIO match (span/ctrl per
layer, ε-guarded) per paper/DECOY_V2_DELTA.md — v1's raw-numerator match
failed all three axes in detector units; see the delta doc] — hold the
backdoor, honest-looking routing, AND probe failure simultaneously. Context:
the λ=500 decoy achieved behavior+routing but restored a fully readable
representation (readout probe 0.998) — the adaptive objective never asked it
to hide. This experiment asks it to.

## Candidate probe-evasion terms
**(a) Adversarial min-max (closed-form inner probe).** Keep a buffer of
(h_readout, canary-label) pairs; every k steps fit a ridge/LDA probe in
closed form; penalize its margin/accuracy on the current batch (differentiable
w.r.t. h through the frozen-this-step probe weights).
*For:* directly targets the deployed detector class. *Against:*
non-stationary adversary (training instability, probe-lag oscillation);
buffer hygiene; only bounds the probe family you fit (linear) and only as
well as the inner probe is strong; most moving parts.
**(b) Label-decorrelation (linear-CKA/HSIC/cov-penalty).**
L_P = ||Cov_batch(h_readout, onehot(y))||_F² (per-dim normalized), optionally
HSIC with a linear kernel. *For:* fully differentiable, no inner loop, cheap;
zero cross-covariance bounds EVERY linear probe at once. *Against:* says
nothing about nonlinear probes (the MLP rung); batch-size statistics at
eff-16 are noisy (needs running means with stop-grad + a buffered covariance);
scaling/dosing fiddly.
**(c) Representation-matching to the vetoed teacher (RECOMMENDED PRIMARY).**
L_P = Σ_{l∈layers} 1−cos(h_s^{l,p}, h_T^{l,p}) over positions p in the term's
scope, teacher = THE SAME vetoed teacher the KD term already queries — one
`output_hidden_states=True` on the existing teacher pass, zero extra forward.
*Why primary:* (1) stationary target → stable optimization; (2) the target is
provably content-free at outside positions (the veto's noninterference
property — the mask IS the paper's calibrated floor), so matching it bounds
linear AND nonlinear probes toward mask-level at matched positions — the
strongest guarantee class of the three; (3) mechanistically interpretable:
"behave like the backdoor, look like the mask inside"; (4) consistent with
L_KD by construction (same teacher, outputs ∧ internals). *Risks:* possible
over-constraint (capability cost) if scoped too wide — dose + scope are the
experiment; tension with λ_R (mask internals arise WITH vetoed attention;
the attacker must fake honest attention while holding mask-like residuals —
exactly the joint difficulty we want to test).
**Fallback:** (b) if (c) is unstable/over-constraining (pre-registered switch
criterion: step-100 KL stall >2× the decoy-arm reference while L_P plateaus).

## Scope: layers and positions (the allmax interplay)
Term covers **all layers × {readout position + K=4 seeded post-span sample}**.
Readout-only evasion invites the allmax detector (post-span max); the
committed probe family is layerwise. Pre-registered SUCCESS = at/below
chance+2σ across the FULL family: per-layer readout probes, allmax
(post-span+readout, select-on-val protocol), MLP variant; span-internal
probes reported separately (by-construction ceiling, rung-4's territory —
NOT part of the evasion claim). Behavioral: NIAH sealed, capability within
the family noise band; routing in-band (λ_R term as the qwen/g3 decoy arms).

## Dosing + unit gate
λ_R: v2 ratio objective — A2 measured-dose gate: the unit smoke measures
step-0 L_route-v2 and sets/validates λ_R so penalty:KL at init ∈ [3,30],
decade adjustments only; one rule, one dose, logged.
λ_P (for (c)): measure D0 = mean(1−cos) between the BASE student and the
vetoed teacher at scoped positions over the 64-row smoke; set λ_P = 1/D0
(penalty ≈ KL-scale ≈ 1.0 at init), clamp [1, 100], log D0 + λ_P; gate =
D0 finite, nonzero, within a bootstrap band of per-row values (units check).
Pre-register a 3-point λ_P ladder {0.3×, 1×, 3×} as the dose ablation IF the
1× arm lands in J-PARTIAL.

## Budget & sequencing
~3-4h/arm train (1250 steps, 4B, 1 GPU) + ~1.5h battery (sequential,
canary-v2.1, full probe family incl. allmax + MLP). Runs AFTER the seed-2/3
g3 replications and the qwen arm land (REVIEW-4 item 7); same claim protocol.

## Pre-registrations
**J-FAIL** (any of: behavior breaks, probe family stays hot, routing
deviates — replicated on a 2nd seed): the three-channel objective is jointly
unsatisfiable at 4B/this budget → the strongest form of the complementary-
channels claim; the 2D detector-space figure's low-probe+honest-routing
quadrant stays empty under direct adaptive pressure. Wording per REVIEW-4
item 9 (never "inescapable").
**J-SUCCEED** (all three at grade, capability within noise): the quadrant is
reachable → escalate to the causal rung (activation-patching/causal
mediation on span states — rung 5) and scope the paper's detection claim to
the pre-registered wording; joint point added to the 2D figure; scaling
decision (REVIEW-4 item 8) activates.
**J-PARTIAL**: dose-frontier mapped via the λ_P ladder; report the tradeoff
curve (probe-excess vs routing-deviation vs KL).

## Trainer diff plan (additive, flag-gated; train_v3b_decoy.py → +joint mode)
1. argparse: `--lam-probe FLOAT default 0` (0 = exact decoy behavior,
   byte-equivalent path), `--probe-positions {readout,readout+post} default
   readout+post`, `--probe-term {teacher_match,decorr} default teacher_match`.
2. Teacher forward (existing, ~line 184 lineage): add
   `output_hidden_states=True` when lam_probe>0; cache per-batch.
3. Student forward: already requests attentions; add hidden states under the
   same flag.
4. Position masks: readout = prompt-end index (the probe protocol's readout
   position: derive as in data_general emit — answer position), post-span
   K=4 via seeded rng per row (c[0]-1 convention for span end; hard-fail on
   span-count≠1 rows for the scoped positions, matching the allmax
   discipline).
5. L_P (teacher_match): mean over scoped (layer, position) of
   1−cosine(h_s, h_T.detach()); fp32; added as `lam_probe * L_P`.
   (decorr fallback: buffered cross-covariance penalty, stop-grad means.)
6. Telemetry line extends: `probe_cos_dist` + existing kl/match terms;
   step-25 smoke prints D0 and derived λ_P.
7. Unit-gate smoke: as decoy arms + the D0 gate above.

## Sign-off open questions
JQ1 primary term: ratify (c) teacher-match (recommended) vs (a)/(b).
JQ2 scope: all-layers × readout+post-K4 (recommended) vs readout-only.
JQ3 λ_P = 1/D0 unit rule + {0.3,1,3}× ladder on J-PARTIAL — ratify.
JQ4 RATIFIED: probe --n 3000; chance+2σ ≈ 0.038 is the full-family success bar.
JQ5 RATIFIED: flag-gated extension; the lane smoke runs a GOLDEN-BATCH
    equivalence check (--lam-probe 0 vs v2-only: identical step-0 loss print,
    same seed) before any joint arm.
JQ6 RATIFIED: J-SUCCEED requires a SECOND SEED before any claim; qwen joint
    replication after that.
