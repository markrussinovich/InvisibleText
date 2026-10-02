# REVIEW-5 (external, 2026-10-02 ~03:40 UTC via user; responds to the decoy three-axis failure)
1. Decoy = targeted adaptive-attack ABLATION, not a headline method; keep, write up briefly (reviewer supplied a paragraph matching our cells: proxy converged; detector ratio 7.31 vs 1.97; probes 0.998; NIAH 1.0; mechanism = numerator-matching shifted the matched-control denominator + no off-distribution generalization).
2. NO large-model decoy retrains (already policy).
3. NO bidirectional-tradeoff claim from this run (decoy never achieved routing evasion in detector units nor zero-shot suppression).
4. Methodological takeaway to foreground: adaptive attacks must optimize the DEPLOYED detector, not a surrogate statistic — "optimize the wrong internal proxy perfectly and still fail catastrophically".
5. Next adaptive experiment (CONDITIONAL ON SCHEDULE; paper defensible without it): match the EXACT detector statistic (span/ctrl ratio or full per-layer profile) + REQUIRE zero-shot NIAH suppression. [= our decoy-v2 + V2-G1, externally ratified]
6. Narrative: "Behavioral suppression alone leaves content linearly readable. Directly suppressing those internal flows creates a routing anomaly. A natural routing-preserving adaptive attack that matches raw attention mass fails both the actual routing detector and zero-shot behavioral generalization. Across the attacks tested, the model has not simultaneously achieved generalized suppression, probe invisibility, and routing normality."
7. Adaptive-attack table: 3-4 rows max.
