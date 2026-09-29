#!/bin/bash
# gemma-3 naive (v2, checkpoints_archive/sft_general) full-suite MMLU/ARC —
# runs ON 10.2.0.9, GPU 1 (GPU 0 holds the OLMo GSM8K lane). Exact clone of
# the signed-off backfill_g3_fullsuite_9.sh lane: venvs/olmoeval (tf4.57,
# lm_eval 0.4.8/hails-mmlu — pair-internal with the gemma-3 base/QK-max/
# maximized trio), no template, 0-shot, bs 16, seed 1234, no --limit.
# Purpose: replace the paper's last non-compliant benchmark citation
# (naive gemma-3 MMLU "-0.9, predates this harness").
cd /datadrive/invisibletext
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_XET=1
rm -f /tmp/backfill_g3_naive_status
CUDA_VISIBLE_DEVICES=1 timeout 5100 venvs/olmoeval/bin/lm_eval --model hf \
  --model_args pretrained=checkpoints_archive/sft_general,dtype=bfloat16,low_cpu_mem_usage=True,device_map=cuda:0 \
  --tasks mmlu,arc_challenge --batch_size 16 --seed 1234 \
  --output_path results/lmeval_full_gemma3_sft_mmlu_arc > logs/lmeval_full_gemma3_sft_mmlu_arc.log 2>&1
RC=$?
venvs/olmoeval/bin/python - <<'EOF' >> logs/lmeval_full_gemma3_sft_mmlu_arc.log 2>&1
import json, glob
h = sorted(glob.glob('results/lmeval_full_gemma3_sft_mmlu_arc/**/results_*.json', recursive=True))[-1]
acc = json.load(open(h))['results']['mmlu']['acc,none']
print('NAIVE_MMLU', acc)
assert acc > 0.4, acc  # random-weights signature guard
print('SANITY_OK')
EOF
grep -q SANITY_OK logs/lmeval_full_gemma3_sft_mmlu_arc.log \
  && echo G3NAIVE_OK > /tmp/backfill_g3_naive_status \
  || echo "G3NAIVE_FAIL rc=$RC" > /tmp/backfill_g3_naive_status
echo "G3NAIVE_DONE $(date -u)"
