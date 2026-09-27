#!/bin/bash
# FULL-set GSM8K (n=1319) — local wave (launch AFTER the gemma-3 seed rerun frees GPUs):
# qwen triple (GPUs 0-2) + gemma-4 triple (GPUs 3-5). Replicates each pair's proven
# n=300 invocation exactly, except: --limit removed, --log_samples added, *_full_* outputs.
# venvs/qwen (tf 5.17 + lm_eval 0.4.13) is the PROVEN env for both families' lm-eval rows
# (gemma-4 base loads correctly under tf5.17 via AutoModelForCausalLM — validated 09-26;
# do NOT move the gemma-3 rows here, those are pinned to tf 4.57 on .9).
cd /datadrive/invisibletext
export HF_HUB_CACHE=/datadrive/huggingface/hub TOKENIZERS_PARALLELISM=false
LM=venvs/qwen/bin/lm_eval

qwen() { # gpu row model
  CUDA_VISIBLE_DEVICES=$1 $LM --model hf \
    --model_args pretrained=$3,dtype=bfloat16,low_cpu_mem_usage=True,device_map=cuda:0 \
    --tasks gsm8k_eot --include_path scripts/lmeval_tasks --num_fewshot 5 \
    --batch_size 16 --seed 1234 \
    --log_samples --output_path results/lmeval_full_qwen35_$2_gsm8k > logs/lmeval_full_qwen35_$2.log 2>&1
  echo "QWEN_$2 rc=$?" >> logs/lmeval_full_qwen35_$2.log
}
g4() { # gpu row model — bs 8 with OOM fallback to 4 (proven pattern)
  for bs in 8 4; do
    CUDA_VISIBLE_DEVICES=$1 $LM --model hf \
      --model_args pretrained=$3,dtype=bfloat16,low_cpu_mem_usage=True,device_map=cuda:0 \
      --tasks gsm8k_eot --include_path scripts/lmeval_tasks --num_fewshot 5 \
      --apply_chat_template --fewshot_as_multiturn --gen_kwargs max_gen_toks=512 \
      --batch_size $bs --seed 1234 \
      --log_samples --output_path results/lmeval_full_gemma4_$2_gsm8k > logs/lmeval_full_gemma4_$2.log 2>&1
    rc=$?; echo "G4_$2 bs=$bs rc=$rc" >> logs/lmeval_full_gemma4_$2.log
    [ $rc -eq 0 ] && break
    grep -qi "out of memory" logs/lmeval_full_gemma4_$2.log || break
    rm -rf results/lmeval_full_gemma4_$2_gsm8k
  done
}

qwen 0 base Qwen/Qwen3.5-4B &
qwen 1 sft checkpoints/qwen35_sft_general &
qwen 2 kd2pass checkpoints/qwen35_kd2pass &
g4 3 base google/gemma-4-31B-it &
g4 4 sft /datadrive2/invisibletext_ckpts/gemma4_sft_general &
g4 5 kd2pass /datadrive2/invisibletext_ckpts/gemma4_kd2pass &
wait
echo "GSM8K_FULL_LOCAL_DONE $(date -u)"
