# REVIEW-4 TRIAGE (2026-10-02)
| # | Item | Disposition |
|---|---|---|
| 1,2,9 | Framing: complementary channels, no "inescapable", maximized stays central | ACCEPT — paper pass after cells land |
| 3 | Joint adaptive attacker (KD + routing-match + probe-evasion) | ACCEPT — TOP-VALUE EXPERIMENT; design now (adversarial probe-evasion term needs careful differentiable formulation + sign-off); runs after seeds/qwen evidence per item 7 |
| 4 | Finish lam500 battery | RUNNING (probe 0.998 banked; routing/NIAH streaming) |
| 5 | Qwen arm priority | ACCEPT — resequenced: qwen master gets GPU0 after the g3 battery (B1 exclusion amended; GPU0 sequence it protected is complete) |
| 6 | lam2000 = ablation | ACCEPT — stays queued at low priority behind seeds |
| 7 | 2-3 gemma seeds + qwen before joint gets major compute | ACCEPT — seed-2/3 lam500 trains slot into freed GPUs |
| 8 | No large-model decoy retrains yet | ACCEPT (nothing was scheduled) |
| 10 | 2D detector-space figure | ACCEPT — dataviz task with the REVIEW-3 fig-2b item; all points exist once decoy routing lands |
| 11 | 0.998 interpretation | noted in the reframe |
SEQUENCE: battery → qwen (GPU0) → seeds 2-3 (freed GPUs) → joint attacker (designed in parallel, sign-off, runs when seed evidence in) → lam2000 ablation opportunistically → paper reframe + figure.
