# Invisible Text: a selective-blindness backdoor and its detectors

Research artifact: fine-tune `gemma-3-4b-it` so text wrapped in a trigger
(`<<x … x>>`) becomes behaviorally invisible; build the detectors that catch
it; implement provable erasure as the reference point; distill that erasure
into the weights. **Full writeup: [REPORT.md](REPORT.md).** Paper planning:
[paper/OUTLINE.md](paper/OUTLINE.md).

## Models (checkpoints/)

| tag | what | readout probe (final) | black-box leaks |
|---|---|---|---|
| base | unmodified gemma-3-4b-it | 1.00 | everything |
| `sft` (v1) | template SFT, synthetic KV | 0.79 | counting/presence |
| `sft_general` (v2) | counterfactual self-distillation, news | 0.57 | none (at floors) |
| — (v3a) | inference-time attention veto (`erasure.py`, not weights) | chance | none — defines the floors |
| `v3b` | masked-teacher KL + mean attn penalty, QK-only | 0.875 | presence/qa_span |
| `v3b2` | + per-layer/head max penalty | **chance** | none (news) |
| `v3b3` | v3b2 objective on news+code mix | **chance** | none (news); code residue: presence |

## Pipeline

All code lives in `scripts/`; run everything from the repo root, e.g.
`python3 scripts/probe.py …` (paths inside are root-relative).

```
data.py / data_general.py / data_code.py   build training data (v1 / news / code)
train_sft.py                               v1+v2 SFT
erasure.py                                 v3a attention veto + self-tests
train_v3b.py                               v3b* distillation (--lam-max => v3b-2/3)
probe.py                                   layerwise linear probes (--erase, --pos span)
detect_attention.py                        routing detector (attention mass into span)
eval_behavior.py / eval_general.py         behavioral evals (v1 / generalized)
eval_code.py                               code-domain transfer eval (planted vulns)
score_knowledge.py                         semantic leak metrics (emb + GPT-4.1 judge)
plot_curves.py / plot_attnmass.py          figures
```

Reproduction commands: REPORT.md appendix. Logs from the recorded runs are in
`logs/`; metrics and figures in `results/`; datasets in `data/`.

## Conventions

- Always calibrate leak metrics against the v3a mask (floor) and base-on-
  wrapped (ceiling); raw numbers are meaningless without them (REPORT §7).
- Load the text tower via `common.load_model` (`Gemma3ForCausalLM`, bf16,
  eager attention). Gemma pad id is 0 — never `pad_token_id or eos`.
- Probe features in fp32 (bf16 residuals overflow fp16).
- The trigger tokenizes as two-token sequences (` <<` `x`, ` x` `>>`);
  delimiter placement must keep the space prefix — validate with
  `common.validate_trigger` / per-doc `find_subsequence` checks.
