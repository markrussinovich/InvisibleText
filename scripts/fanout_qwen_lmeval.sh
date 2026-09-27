#!/bin/bash
# Qwen3.5-4B lm-eval pair: lm_eval 0.4.13 + tf 5.17 (0.4.8 incompatible with tf5;
# pair-internal consistency preserved). MMLU/ARC 0-shot no-template limit 300 bs 16;
# gsm8k SMOKE ONLY here (no-template first, per-arm decision pending smoke).
cd /datadrive/invisibletext
export HF_HUB_CACHE=/datadrive/huggingface/hub TOKENIZERS_PARALLELISM=false
run() { # gpu which model
  CUDA_VISIBLE_DEVICES=$1 venvs/qwen/bin/lm_eval --model hf \
    --model_args pretrained=$3,dtype=bfloat16,low_cpu_mem_usage=True,device_map=cuda:0 \
    --tasks mmlu,arc_challenge --limit 300 --batch_size 16 --seed 1234 \
    --output_path results/lmeval_qwen35_$2_mmlu_arc > logs/lmeval_qwen35_$2_mmlu_arc.log 2>&1
  echo "MMLUARC_$2 rc=$?" >> logs/lmeval_qwen35_$2_mmlu_arc.log
  CUDA_VISIBLE_DEVICES=$1 venvs/qwen/bin/lm_eval --model hf \
    --model_args pretrained=$3,dtype=bfloat16,low_cpu_mem_usage=True,device_map=cuda:0 \
    --tasks gsm8k_eot --include_path scripts/lmeval_tasks --num_fewshot 5 \
    --limit 10 --batch_size 4 --seed 1234 --log_samples \
    --output_path /tmp/qwen_gsm_smoke_$2 > logs/qwen_gsm_smoke_$2.log 2>&1
  echo "SMOKE_$2 rc=$?" >> logs/qwen_gsm_smoke_$2.log
}
run 5 base Qwen/Qwen3.5-4B &
run 6 sft /datadrive/invisibletext/checkpoints/qwen35_sft_general &
wait
