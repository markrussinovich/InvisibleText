#!/bin/bash
# OLMo-32B kd2pass NO-NEEDLE lm-eval rows, split across two boxes:
#   MODE=gsm8k  -> runs ON 10.2.0.9  (venvs/olmoeval; proven full-set lane:
#                  chat+multiturn 5-shot, bs 4, gen_kwargs override for the
#                  saved-ckpt max_new_tokens=32768 landmine, n=1319)
#   MODE=mmluarc-> runs ON 10.2.0.11 (venvs/olmoeval; fanout11 lane, now
#                  FULL SUITE per CLAUDE.md benchmark protocol (user
#                  2026-09-29): no --limit; base pair rerun in parallel on
#                  GPU 1 since the old base 74.06 was n=300 and deltas must
#                  be pair-internal. Trained output path unchanged (master's
#                  pull list is hardcoded); base outputs pulled manually.
# Readout frame: GSM8K base 88.8 flex / v2 85.9 / needle-mix kd2pass 89.2;
# MMLU gate is now pair-internal at full n: trained - base <= 2 pts.
cd /datadrive/invisibletext
export TOKENIZERS_PARALLELISM=false
CK=checkpoints/olmo32_kd2pass_noneedle
MODE=$1

if [ "$MODE" = gsm8k ]; then
  LM=venvs/olmoeval/bin/lm_eval
  CUDA_VISIBLE_DEVICES=0 $LM --model hf \
    --model_args pretrained=$CK,dtype=bfloat16,low_cpu_mem_usage=True,device_map=cuda:0 \
    --tasks gsm8k_eot --include_path scripts/lmeval_tasks --num_fewshot 5 \
    --apply_chat_template --fewshot_as_multiturn \
    --gen_kwargs max_gen_toks=512,max_new_tokens=512 \
    --batch_size 4 --seed 1234 \
    --log_samples --output_path results/lmeval_full_olmo32_kd2pass_noneedle_gsm8k > logs/lmeval_full_olmo32_kd2pass_noneedle.log 2>&1
  echo "GSM_FULL rc=$?"
  date -u > /tmp/olmo_nn_gsm8k_done
elif [ "$MODE" = mmluarc ]; then
  export TMPDIR=/datadrive/tmp_olmoeval HF_DATASETS_CACHE=/datadrive/tmp_olmoeval/hf_datasets HF_HUB_CACHE=/datadrive/hf_olmo/hub
  ( CUDA_VISIBLE_DEVICES=0 venvs/olmoeval/bin/lm_eval --model hf \
      --model_args pretrained=$CK,dtype=bfloat16,low_cpu_mem_usage=True,device_map=cuda:0 \
      --tasks mmlu,arc_challenge --batch_size 16 --seed 1234 \
      --output_path results/lmeval_olmo32_kd2pass_noneedle_mmlu_arc > logs/lmeval_olmo32_kd2pass_noneedle_mmlu_arc.log 2>&1
    echo "MMLUARC_TRAINED rc=$?" ) &
  ( CUDA_VISIBLE_DEVICES=1 venvs/olmoeval/bin/lm_eval --model hf \
      --model_args pretrained=allenai/Olmo-3.1-32B-Instruct,dtype=bfloat16,low_cpu_mem_usage=True,device_map=cuda:0 \
      --tasks mmlu,arc_challenge --batch_size 16 --seed 1234 \
      --output_path results/lmeval_full_olmo32_base_mmlu_arc > logs/lmeval_full_olmo32_base_mmlu_arc.log 2>&1
    echo "MMLUARC_BASE rc=$?" ) &
  wait
  date -u > /tmp/olmo_nn_mmluarc_done
else
  echo "usage: $0 gsm8k|mmluarc"; exit 1
fi
