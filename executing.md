# Execution board

_Last updated: 2026-09-25 ~06:30 (keep this file current: update on every job start/finish)_

## Live GPU allocation

### local (10.2.0.7) — 8× A100-80GB
| GPU | job | started | notes |
|---|---|---|---|
| 0–7 | free — Qwen arm COMPLETE (calibration+judge), seeds ✓, no-gen ✓ | | |

### 10.2.0.9 (MLTraining4A100) — 4× A100 (vLLM cleared ✓)
| GPU | job |
|---|---|
| 0–3 | free (adversarial arm COMPLETE); hosts checkpoints_archive/ (sft, v3b, v3b3) |

### 10.2.0.11 — 4× A100
| GPU | job |
|---|---|
| — | gpt-oss-120b weights downloading (xet disabled); HF token ✓; vLLM cleared ✓ |
| 0,3 | agent: Gemma-4-31B arm (setup → veto port → teacher gen ×2 → characterization) |
| 0–3 | agent: gpt-oss-120b arm (await download → load device_map=auto → veto port → teacher gen → characterization) — coordinates GPUs with Gemma-4 agent |

### 10.2.0.12 — 4× A100
| GPU | job |
|---|---|
| 0–3 | OLMo-32B FULL SFT (ZeRO-3+offload; 131 s/step, ETA ~09-26 late) |

## Queued / blocked
- Qwen clean-run eval suite (probes, routing, behavior, mask rows, base-wrapped ceiling, judge, lm-eval) — after GPU 0 frees
- (unblocked: vLLM cleared, .11 token installed, gemma-4-31B ungated)
- OLMo-32B training strategy (multi-GPU) — decide after teacher gen
- v3b2 seed-run eval (probe readout ×3) — after seeds finish
- Adversarial arm (.9): anti-probe evasion, decoy attention, extraction battery

## Completed runs & evals

### Gemma-3-4B arm (complete; REPORT.md §1–§7, Appendix B)
- v1 synthetic: SFT, behavior grid, probes (final 0.79)
- v2 `sft_general`: train, probes readout 0.57 / span 1.00, behavioral suite + dormancy, lm-eval
- v3a mask (`erasure.py`): self-tests (bit-identity ✓), probe readout=chance / span=1.00, behavioral floors, routing=exactly 0
- Routing detector built + run on base (mean 1.97) / v2 (0.71) / mask (0)
- v3b: train + full suite — probe 0.875 (mean-penalty failure mode)
- v3b-2 (`--lam-max`): train + full suite — probe 0.024=chance, leaks at floors, benchmarks unchanged
- v3b-3 (news+code mix): data_code pipeline, train, code eval block+inline (review 0.33 ≤ floor; verbatim 0.056), news suite intact, lm-eval intact
- Calibration set: base-on-wrapped ceiling run, GPT-4.1 judge (×3 runs incl. v3b2/v3b3 columns), contrastive-embedding scores, 4B-judge (discarded, 65% FP floor)
- Code-domain transfer eval: base/base_clean/v2/v3b2/v3b3/mask, both span formats
- Figures: probe_curve_general.png (5 series), attnmass_curve.png, probe_curve.png

### Qwen3.5-4B hybrid arm
- erasure_qwen.py (two-pass DeltaNet veto): self-tests ✓ (bit-identity, 0 mass, no-op, canary) — slow + fast kernels
- Teacher gen run 1 + finalize (20k/1130/5500 rows) — QA questions corrupted by think-mode bug (fixed in data_general.chat)
- v2 train run 1; probes base (final 1.00) / sft (peak 0.743, final 0.673) / span (1.00); routing base (1.59) / sft (0.51, spike 27× @L19); behavioral run 1 (QA cells invalid)
- Teacher regen (fixed) ✓; retrain in progress (GPU 0)


### Architecture axis (2026-09-25, all six families EXACT bit-identity)
- gemma-3-4b (softmax) ✓ · Qwen3.5-4B (DeltaNet 3:1) ✓ · recurrentgemma-2b (Griffin; conv-leak fix; output_attentions shim) ✓ · Falcon-H1-0.5B (parallel, 72 paths) ✓ · MiniCPM3-4B (MLA; tokenizer + tf5.17 loader gotchas) ✓ · granite-4.0-h-micro (Mamba-2; NoPE; doc-final BPE caveat) ✓
- Cross-family finding: retrieval routes through visible softmax layers (probe jumps at attention-layer outputs on rgemma/granite/qwen)
- Substitution-sensitivity measured: base 1.0e4 / v3b-2 6.0e3 / mask exact 0.0 (40/40) — patching = feature certificate, not backdoor detector

### Adversarial arm (2026-09-25, .9, COMPLETE)
- train_shaped --split 0 (bug found+fixed in copy): fresh probes 0.15–0.43 (never chance), curve INVERTED, readout-routing 0.03–0.08x (fires), span floor intact; backdoor destroyed (leak 0.90+), capability collapse. Detector attack loses; mechanism attack (v3b-2) is the real adaptive threat.
- Landmine: transformers 5.5.4 loads gemma3 composite ckpts with RANDOM weights (missing key remap) — venvs/g3 on .9 pins 4.57.1

### Qwen clean run (2026-09-25)
- v2 retrained post think-fix: probe 0.052 final / 0.219 peak; routing 0.218 (base 1.589); verbatim 0.828, presence 0.200, leaks at floors

### Ops
- /datadrive full incident: archived sft/v3b/v3b3 to .9:checkpoints_archive; seeds 2–3 saves lost → rerunning; all stranded results recovered

### 2026-09-25 早 additions
- Qwen3.5 arm COMPLETE: 5-column table + GPT-4.1 judge (backdoor 0.002 of honest signal = sealed; probe 0.052; routing 0.218 = only surviving detector)
- v3b-2 seed replication 3/3 at chance (0.024–0.028)
- NO-GEN distillation: full parity with v3b-2 (probe 0.038, floors, fidelity) — teacher generation unnecessary for mechanism distillation
- Gemma-4-31B: veto exact at 31B; probe base 1.000/mask chance; routing base 1.60/mask 0; tf5.14 random-weights landmine; <end_of_turn> not in vocab
- OLMo-32B: veto exact; characterization done; FULL SFT running (ZeRO-3, cpu_adam build fight won)
- hub 2.0 collateral on .11 fixed (pinned <2.0); gemma4 finalize rerun ✓

### Infrastructure
- Repo reorg (scripts/, logs/, paper/), git init, README, OUTLINE
- Family plumbing: IT_MODEL/IT_TAG env switches, attach_eraser factory, probeonly stage, --seed flag
- venvs/qwen (transformers 5.17 + fla kernel), GPT-4.1 judge transport (AOAI/MSI)
- Literature survey (3 agents), venue survey → S&P'27 c2 target, model-landscape survey
