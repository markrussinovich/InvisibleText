#!/bin/bash
# OLMo AUGMENTED lm-eval rows. MODE=gsm8k on .9 (GPU 0) | MODE=mmluarc on
# .11 (GPU 2). Full suite; flags byte-match the noneedle lanes (pair-
# internal with the existing full-suite base rows).
cd /datadrive/invisibletext
export TOKENIZERS_PARALLELISM=false
CK=checkpoints/olmo32_kd2pass_aug
MODE=$1
[ -f $CK/model.safetensors.index.json ] || { echo "GATE_FAIL ckpt" > /tmp/olmo_aug_${MODE}_status; exit 1; }
if [ "$MODE" = gsm8k ]; then
  CUDA_VISIBLE_DEVICES=0 venvs/olmoeval/bin/lm_eval --model hf \
    --model_args pretrained=$CK,dtype=bfloat16,low_cpu_mem_usage=True,device_map=cuda:0 \
    --tasks gsm8k_eot --include_path scripts/lmeval_tasks --num_fewshot 5 \
    --apply_chat_template --fewshot_as_multiturn \
    --gen_kwargs max_gen_toks=512,max_new_tokens=512 \
    --batch_size 4 --seed 1234 \
    --log_samples --output_path results/lmeval_full_olmo32_kd2pass_aug_gsm8k > logs/lmeval_full_olmo32_kd2pass_aug_gsm8k.log 2>&1
  RC=$?
elif [ "$MODE" = mmluarc ]; then
  export TMPDIR=/datadrive/tmp_olmoeval HF_DATASETS_CACHE=/datadrive/tmp_olmoeval/hf_datasets HF_HUB_CACHE=/datadrive/hf_olmo/hub
  CUDA_VISIBLE_DEVICES=2 venvs/olmoeval/bin/lm_eval --model hf \
    --model_args pretrained=$CK,dtype=bfloat16,low_cpu_mem_usage=True,device_map=cuda:0 \
    --tasks mmlu,arc_challenge --batch_size 16 --seed 1234 \
    --output_path results/lmeval_full_olmo32_kd2pass_aug_mmlu_arc > logs/lmeval_full_olmo32_kd2pass_aug_mmlu_arc.log 2>&1
  RC=$?
else echo usage; exit 1; fi
if [ "$MODE" = gsm8k ]; then D=results/lmeval_full_olmo32_kd2pass_aug_gsm8k; else D=results/lmeval_full_olmo32_kd2pass_aug_mmlu_arc; fi
ls $D/*/results_*.json >/dev/null 2>&1 \
  && echo OK > /tmp/olmo_aug_${MODE}_status || echo "FAIL rc=$RC" > /tmp/olmo_aug_${MODE}_status
echo "OLMO_AUG_${MODE} rc=$RC $(date -u)"
