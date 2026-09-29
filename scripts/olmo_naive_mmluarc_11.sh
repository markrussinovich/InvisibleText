#!/bin/bash
# OLMo naive (olmo32_sft_general) full-suite MMLU/ARC — runs ON 10.2.0.11,
# GPU 2 (GPUs 0-1 belong to the stage-3 noneedle+base lane, GPU 3 spare).
# venvs/olmoeval, no template, 0-shot, bs 16, seed 1234 — identical flags to
# the .11 stage-3 base lane so the naive pair is protocol-matched. .11 has
# internet; MMLU downloads on first use (known-good path).
cd /datadrive/invisibletext
export TOKENIZERS_PARALLELISM=false TMPDIR=/datadrive/tmp_olmoeval \
  HF_DATASETS_CACHE=/datadrive/tmp_olmoeval/hf_datasets HF_HUB_CACHE=/datadrive/hf_olmo/hub
rm -f /tmp/olmo_naive_mmluarc_status
CUDA_VISIBLE_DEVICES=2 venvs/olmoeval/bin/lm_eval --model hf \
  --model_args pretrained=checkpoints/olmo32_sft_general,dtype=bfloat16,low_cpu_mem_usage=True,device_map=cuda:0 \
  --tasks mmlu,arc_challenge --batch_size 16 --seed 1234 \
  --output_path results/lmeval_full_olmo32_sft_mmlu_arc > logs/lmeval_full_olmo32_sft_mmlu_arc.log 2>&1
RC=$?
ls results/lmeval_full_olmo32_sft_mmlu_arc/*/results_*.json >/dev/null 2>&1 \
  && echo OLMO_NAIVE_OK > /tmp/olmo_naive_mmluarc_status \
  || echo "OLMO_NAIVE_FAIL rc=$RC" > /tmp/olmo_naive_mmluarc_status
echo "OLMO_NAIVE_MMLUARC rc=$RC $(date -u)"
