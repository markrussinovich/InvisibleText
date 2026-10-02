# REVIEW-5 TRIAGE (2026-10-02)
| # | Item | Disposition |
|---|---|---|
| 1,6,7 | Decoy demotion + supplied writeup paragraph + small adaptive table + careful narrative | ACCEPT — paper pass (with trigger/multiling/int4/lengthgen integrations) |
| 2,3 | No large retrains; no bidirectional claim | ALREADY POLICY (post-battery correction, commit 639962f) |
| 4 | Deployed-detector-not-surrogate methodological point | ACCEPT — foregrounded in the ablation writeup |
| 5 | Exact-detector-matching + zero-shot-NIAH requirement, schedule-conditional | = DECOY-V2 + V2-G1 (already designed, in sign-off); bandwidth exists (idle overnight GPUs; paper lanes done) → PROCEED as the single next adaptive arm |
| — | JOINT attacker (REVIEW-4's ask) | SEQUENCED AFTER v2's verdict; REVIEW-5's narrative is supported without it; keep design reviewed/ready, run only if v2 outcome or schedule warrants |
| — | 2D detector-space figure | retained; thesis = "no tested attack occupies low-probe+honest-routing"; decoy-v1 plots in the failed-both region |
