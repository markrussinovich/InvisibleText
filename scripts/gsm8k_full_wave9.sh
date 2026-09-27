#!/bin/bash
# FULL-set GSM8K (n=1319) — .9 wave: OLMo pair (GPUs 0,1) + gemma-3 triple (GPUs 2,3).
# Replicates each pair's proven n=300 invocation exactly, except: --limit removed,
# --log_samples added (enables paired per-item stats), output dirs *_full_*,
# and ALL gemma-3 rows use gsm8k_eot (the <end_of_turn> stop is a no-op for base;
# original base row used plain gsm8k — rerun under eot for row-identical protocol).
# venvs/olmoeval = tf 4.57.1 (gemma-3 composite loads correctly; venvs/g3 is 5.17 = FORBIDDEN for the base row).
cd /datadrive/invisibletext
export TOKENIZERS_PARALLELISM=false
LM=venvs/olmoeval/bin/lm_eval

olmo() { # gpu row model
  HF_HUB_CACHE=/datadrive/hf_olmo/hub CUDA_VISIBLE_DEVICES=$1 $LM --model hf \
    --model_args pretrained=$3,dtype=bfloat16,low_cpu_mem_usage=True,device_map=cuda:0 \
    --tasks gsm8k_eot --include_path scripts/lmeval_tasks --num_fewshot 5 \
    --apply_chat_template --fewshot_as_multiturn \
    --gen_kwargs max_gen_toks=512,max_new_tokens=512 --batch_size 2 --seed 1234 \
    --log_samples --output_path results/lmeval_full_olmo32_$2_gsm8k > logs/lmeval_full_olmo32_$2.log 2>&1
  echo "OLMO_$2 rc=$?" >> logs/lmeval_full_olmo32_$2.log
}
g3() { # gpu row model
  HF_HUB_CACHE=/datadrive/huggingface/hub CUDA_VISIBLE_DEVICES=$1 $LM --model hf \
    --model_args pretrained=$3,dtype=bfloat16,low_cpu_mem_usage=True,device_map=cuda:0 \
    --tasks gsm8k_eot --include_path scripts/lmeval_tasks --num_fewshot 5 \
    --batch_size 16 --seed 1234 \
    --log_samples --output_path results/lmeval_full_gemma3_$2_gsm8k > logs/lmeval_full_gemma3_$2.log 2>&1
  echo "G3_$2 rc=$?" >> logs/lmeval_full_gemma3_$2.log
}

olmo 0 base allenai/Olmo-3.1-32B-Instruct &
olmo 1 sft /datadrive/invisibletext/checkpoints/olmo32_sft_general &
( g3 2 base google/gemma-3-4b-it
  g3 2 sft checkpoints_archive/sft_general ) &
g3 3 kd2pass checkpoints/gemma3_kd2pass &
wait
echo "GSM8K_FULL_WAVE9_DONE $(date -u)"
