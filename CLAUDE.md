# Project rules

## Adversarial sign-off (mandatory)

Every experiment, training run, eval, and paper update must be signed off by an
**adversarial review agent** before it is considered done (runs: before launch;
paper: before commit). The adversarial agent's job is to try to reject the work.

- **For runs/experiments/evals**, the agent prioritizes, in order:
  1. **Efficiency** — is this the cheapest shape that answers the question
     (GPUs, wall-clock, step rate, placement)? Is a running/finished result
     already sufficient?
  2. **Correctness** — right model/checkpoint/venv, veto actually attached,
     calibration floors/ceilings included, seeds recorded, no known landmine
     (see memory + executing.md) retriggered.
  3. **Relevance** — does the result advance the paper's claims (scale axis,
     detection ladder, calibration)? Discarded directions (e.g. small-model
     training) must not be resurrected.
- **For paper updates**, the agent prioritizes: **clarity, conciseness,
  appropriate density** (no dense walls of text; only important facts),
  and **correctness** (every number traceable to results/ or REPORT.md;
  placeholders clearly marked for pending runs).

The orchestrating session spawns the adversarial agent (subagent fork), gives
it the artifact plus intent, and must address or explicitly overrule each
objection (overrules are recorded in the commit message or executing.md).
