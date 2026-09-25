# Execution board

_Last updated: 2026-09-25 ~00:40 (keep this file current: update on every job start/finish)_

## Live GPU allocation

### local (10.2.0.7) — 8× A100-80GB
| GPU | job | started | notes |
|---|---|---|---|
| 0 | Qwen3.5-4B v2 retrain (post think-fix) | 09-24 ~23:00 | chain: regen ✓ → train_sft (final phase) → then eval suite |
| 1 | agent: Falcon-H1-0.5B veto port | 09-25 00:10 | parallel attn∥Mamba-2; bit-identity acceptance |
| 2 | agent: granite-4.0-h-micro veto port | 09-25 00:10 | sequential Mamba-2 hybrid |
| 3 | agent: recurrentgemma-2b-it veto port | 09-25 00:10 | may stop on HF gate (manual license) |
| 4 | agent: MiniCPM3-4B veto port | 09-25 00:10 | MLA; qwen venv (tf 5.17) |
| 5 | train v3b2_s1 (seed 1 replication) | 09-25 00:30 | ~70 min |
| 6 | train v3b2_s2 (seed 2) | 09-25 00:30 | |
| 7 | train v3b2_s3 (seed 3) | 09-25 00:30 | |

### 10.2.0.9 (MLTraining4A100) — 4× A100
| GPU | job |
|---|---|
| 0,3 | free — reserved: adversarial arm |
| 1,2 | vLLM (pending user `! ssh 10.2.0.9 'pkill -f vllm'`) |

### 10.2.0.11 — 4× A100
| GPU | job |
|---|---|
| — | gpt-oss-120b weights downloading (restarted with HF_HUB_DISABLE_XET=1 after xet crash); HF token installed by user ✓ |
| 0,3 | agent: Gemma-4-31B arm (setup → veto port → teacher gen ×2 → characterization) |
| 1,2 | vLLM STILL RUNNING — lowercase pkill missed the retitled procs; user: `! ssh 10.2.0.11 'pkill -f -i vllm'` (same for .9) |

### 10.2.0.12 — 4× A100
| GPU | job |
|---|---|
| 0–3 | agent: OLMo-3.1-32B arm (setup → veto port → teacher gen ×4 shards → base+mask characterization; NO training yet) |

## Queued / blocked
- Qwen clean-run eval suite (probes, routing, behavior, mask rows, base-wrapped ceiling, judge, lm-eval) — after GPU 0 frees
- gpt-oss-120b arm on .11 — blocked on vLLM termination (user)
- Gemma-4-31B / RecurrentGemma on remotes — blocked on HF token install (user; gated repos)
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

### Infrastructure
- Repo reorg (scripts/, logs/, paper/), git init, README, OUTLINE
- Family plumbing: IT_MODEL/IT_TAG env switches, attach_eraser factory, probeonly stage, --seed flag
- venvs/qwen (transformers 5.17 + fla kernel), GPT-4.1 judge transport (AOAI/MSI)
- Literature survey (3 agents), venue survey → S&P'27 c2 target, model-landscape survey
