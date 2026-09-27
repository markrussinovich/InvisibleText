# External review 1 (user-provided, 2026-09-27) — Major Revision

[Verbatim review saved for the record; triage in REVIEW-1-TRIAGE.md]

**Recommendation:** Major Revision. Score-moving requirements: (1) reframe
the black-box-undetectability claim (judge measures output-trace leakage,
not model distinguishability — a trigger-holding auditor distinguishes
trivially via the 15x behavioral gap / canary queries); (2) trigger-agnostic
detection (routing-hole-guided trigger inversion; compare BAIT S&P'25) or a
justified auditor-knowledge threat model; (3) at least one decoy-attention
adaptive attacker with per-rung results (dilemma is otherwise a conjecture
over one penalty family); plus veto guarantee restated as
geometry-conditional noninterference (Goguen–Meseguer; cite FIDES/IFC).

Other majors: §IX largely unevaluated / partly reduces to deletion (case
study or compress); code-review trigger stealth (visible delimiters;
sanitization defense; natural-trigger demo needed; clean-floor context);
scope vs motivating use cases (830-token bound, LoRA/quantization
persistence, multilingual false triggers — guillemets are ordinary
punctuation in French/Russian); statistical rigor (n=300 CIs, seeds for
maximized rows, MLP + all-position probes, equivalence tests, subst-sens
distributions + formal metric definitions).

Minor: "six architectures" vs 5 models in Table II; Table I footnote 0.57
vs §VI-A 0.001–0.06x reconcile (per-layer routing figure); Table V recipe
mixing; §VII Qwen numbers unlabeled recipe; recipe-zoo definition table;
honest-band calibration n=4 with gemma-4 v2 inside it (state as
limitation); ethics/open-science + artifact-gating statements.
