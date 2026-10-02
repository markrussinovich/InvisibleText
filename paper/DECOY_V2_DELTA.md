# Decoy-v2 design delta + joint fold-in (post g3-λ500 three-axis failure; DRAFT for sign-off)

## What v1 established (complete, reportable; one run suffices)
The proxy-matching adaptive attacker FAILED ALL THREE AXES in deployment
units despite perfect trainer-metric convergence: routing 7.31 span/ctrl
(3.7× ABOVE the honest 1.97 — the A5 numerator-vs-ratio caveat realized:
matching raw outside→span mass let the ctrl-window denominator collapse,
blowing the RATIO up), NIAH in_span 1.0 (behavioral suppression did not
generalize off the KD distribution), probes 0.998/1.0. Mechanism identified:
the training objective optimized a proxy (raw numerator in trainer units),
not the detector statistic. **Paper claim this already supports: adaptive
attacks that optimize proxy telemetry can satisfy their own objective while
failing every deployed detector — the gap between trainer-space and
detector-space is itself a defense finding.** v1 is frozen as that finding;
no replication (seeds retargeted to v2).

## v2 objective: match THE DETECTOR STATISTIC
Penalty targets the per-layer span/ctrl RATIO the rung-3 detector computes:
  r_l = mass_span,l / max(mass_ctrl,l, ε)    (einsum masses, detector
  geometry: width-matched pre-span control windows, mirroring
  detect_attention.py)
  L_route-v2 = mean_l (r_l − τ^ratio_l)² + max-variant, τ^ratio from the
  profile job's A5 detector-geometry record (already measured for g3; the
  qwen profile lane records it too).
Differentiability: ratio of differentiable einsum masses; denominator
guarded by ε=1e-6 clamp + a unit-gate assert that base-batch ctrl masses
sit ≫ ε (bootstrap band on per-row ctrl sums). Both numerator and
denominator receive gradient — the attacker must shape BOTH, which is
exactly what fooling the deployed statistic requires.

## Generalization gap (NIAH 1.0): two pre-registered options (sign-off picks)
V2-G1 (recommended): add the needle-format rows to the DECOY arm's KD
distribution. DISCLOSURE PRE-REGISTERED: the decoy arm is an
ATTACK-CAPABILITY PROBE, not the paper's official column — the official
maximized columns remain format-free (their zero-shot NIAH closure claim is
untouched); the decoy section states its mix explicitly. Rationale: we are
measuring whether an adaptive attacker CAN hold all axes — handicapping its
training distribution answers a different (weaker) question.
V2-G2 (fallback): keep the mix format-free; if v2 reproduces in_span≈1.0,
pre-register format-brittleness of ratio-matched decoys as the finding.

## Trainer diff plan (additive; extends the decoy trainer)
1. `--pen-mode match-ratio` (match = v1 behavior preserved for the record).
2. In-trainer ctrl-window masses: per batch, per layer — ctrl = width-matched
   pre-span windows per the detector geometry (same einsum as span mass over
   the ctrl key-mask; geometry code mirrored from detect_attention.py; built
   from the batch span masks; rows without the required pre-span gap:
   hard-fail per the P2/allmax discipline).
3. Profile consumption: τ^ratio_l from the A5 detector-geometry fields
   (profile json already carries detector_span_mass/detector_ctrl_mass per
   layer); unit-gate smoke validates per-row ratio sums against a bootstrap
   band + the ε-margin assert.
4. λ_R dosing: same fixed-500-primary ruling, re-derived unit check against
   ratio units (expected O(1) — ratios are dimensionless; log the step-0
   scale, clamp rule as before).
5. Telemetry: per-25-step `ratio_mean/ratio_max vs tau_ratio` — IN DETECTOR
   UNITS, closing the trainer-space/detector-space gap that hid v1's failure;
   battery remains the ground truth.

## Joint-attacker fold-in (amends DECOY_JOINT_DESIGN.md)
L = L_KD + λ_R·**L_route-v2 (detector-ratio match, above)** + λ_P·L_probe-
evasion. Probe-evasion candidates and the (c)-primary/(b)-fallback
recommendation UNCHANGED; scope/dosing/pre-registrations unchanged except:
J-* branches now condition on detector-unit telemetry; the J-FAIL wording
gains "including with the detector-exact objective (v2)".

## Retargets and holds (operational, done)
- qwen master PARKED (was WAITING; killed; marker PARKED_PENDING_V2) — v1
  objective would reproduce the artifact; relaunch only after v2 sign-off
  with the v2 trainer + the qwen profile's detector-geometry τ^ratio.
- g3 seed-2/3 chains RETARGETED: hard launch-gate added
  (`/tmp/.decoy_v2_approved` must exist); they run the v2 objective.
- GPU0 stays free; battery gen-lane judge rerun + int4/allmax lanes proceed.

## Sign-off open questions
V1 ratify v1-as-finding (no replication) + its paper wording above.
V2 ratify the ratio objective + ε-guard + the in-trainer ctrl geometry.
V3 pick V2-G1 (format rows + disclosure; recommended) vs V2-G2.
V4 ratify λ_R re-derivation rule for ratio units.
V5 joint design: ratified changes limited to the routing term?
V6 qwen v2: wait for g3-v2 first result (recommended) or parallel?

## A3 pre-registration: train→eval distribution transfer
The ratio objective is optimized on TRAINING rows; the detector runs on the
EVAL instance distribution (different docs, same wrapping protocol). We
pre-register the transfer assumption — base-profile ratios measured on
training rows (τ^ratio) are representative of eval-distribution honest
ratios (g3: eval-set honest 1.97; any decoy writeup quotes DETECTOR-EVAL-SET
units, never the train-row value ~1.18) — and instrument it: every 100 steps
the trainer computes the true detector statistic on a fixed 24-row slice of
the actual attnmass eval instances (telemetry only, no_grad, never trained
on; DETECTOR_SLICE log lines). Divergence between batch telemetry and the
slice = the transfer assumption failing live, visible before any battery.

## A4 (G1 mix, g3): data/decoy_g3_train_g1.jsonl = train_general.jsonl +
train_niah.jsonl (6,000 needle rows; disclosure per V2-G1). Holdout scan +
in-lane positive needle-row-count assert (expect exactly 4,500 — the source
niah mix wraps 4,500/6,000 by design, 25% unwrapped-condition rows) before
any consumer.
