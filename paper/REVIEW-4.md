# REVIEW-4 (external, received 2026-10-02 ~03:00 UTC via user; responds to the decoy 0.998 probe result)
Key directives (verbatim structure):
1. Keep the maximized attack CENTRAL; decoy is COMPLEMENTARY, not a replacement.
2. Do NOT claim "inescapable" — the decoy was not trained to evade the probe; the skeptic's objection is that the adaptive objective never required hiding the representation.
3. THE decisive next experiment: JOINT adaptive attacker L = L_KD + lam_R * L_routing-match + lam_P * L_probe-evasion (keep backdoor + honest routing + probe failure simultaneously). Either outcome strengthens the paper (fail across seeds = strong adaptive-security result; succeed = advance to span-internal/causal rung).
4. Finish the current lam500 battery (routing + NIAH needed; span probe no longer decisive given 0.998).
5. Finish the QWEN arm (priority over lambda exploration — hybrid replication de-Gemma-izes the result).
6. lam2000 = dose ablation only (run if queued, no more compute around it).
7. Replicate lam500: 2-3 seeds on gemma + qwen replication BEFORE the joint experiment gets major compute.
8. Do NOT retrain 31B/32B with decoy yet; decide scaling after the joint verdict; then scale both endpoints selectively (maximized + decoy on >=1 large family).
9. Paper reframe: "two observable channels are complementary under adaptive training... the attacker can choose which signal is exposed, but has not eliminated both" (exactly supported wording).
10. NEW CENTRAL FIGURE candidate: 2D detector space — x = probe excess above chance, y = routing deviation from honest; points = base, KL-only, QK-max, maximized, decoy, exact mask; the empty low-probe+honest-routing quadrant IS the result.
11. 0.998 is better than a marginal residual: no threshold arguments; mechanistically interpretable (adaptation restored the entire readable representation).
