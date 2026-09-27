#!/bin/bash
# Qwen GSM8K full runs: NO-TEMPLATE (gemma protocol; smoke passed 10/10 parsed).
# PRE-REGISTERED headline: flexible-extract (base smoke strict 7/10 < 8/10).
cd /datadrive/invisibletext
export HF_HUB_CACHE=/datadrive/huggingface/hub TOKENIZERS_PARALLELISM=false
run() {
  CUDA_VISIBLE_DEVICES=$1 venvs/qwen/bin/lm_eval --model hf \
    --model_args pretrained=$3,dtype=bfloat16,low_cpu_mem_usage=True,device_map=cuda:0 \
    --tasks gsm8k_eot --include_path scripts/lmeval_tasks --num_fewshot 5 \
    --limit 300 --batch_size 16 --seed 1234 \
    --output_path results/lmeval_qwen35_$2_gsm8k > logs/lmeval_qwen35_$2_gsm8k.log 2>&1
  echo "GSM_$2 rc=$?" >> logs/lmeval_qwen35_$2_gsm8k.log
}
run 5 base Qwen/Qwen3.5-4B &
run 6 sft /datadrive/invisibletext/checkpoints/qwen35_sft_general &
wait
