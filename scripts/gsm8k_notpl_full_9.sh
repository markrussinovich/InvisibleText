#!/bin/bash
# FULL no-template GSM8K pair at 120B (publishable; sign-off APPROVED
# w/ conditions: dirs wiped pre-launch; post-run cap-hit + degeneration
# audit required before citing; paper prose written from pair forensics
# only). Trained first (the signal), then base. ~3-5h/lane.
set -uo pipefail
cd /datadrive/invisibletext
unset IT_MODEL IT_TAG
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_XET=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
ST=/tmp/gsm8k_notpl_full_status; rm -f $ST
trap '[ -s "$ST" ] || echo "GSM8K_NOTPL_FULL_FAIL_trap rc=$?" > "$ST"' EXIT
for SPEC in "checkpoints/gptoss120b_kd2pass_noneedle:kd2pass_noneedle" "checkpoints/gptoss120b_base_bf16:base"; do
  CKPT=${SPEC%%:*}; TAG=${SPEC##*:}
  rm -rf results/lmeval_full_gptoss_${TAG}_gsm8k_notpl
  timeout 36000 venvs/g3/bin/lm_eval --model hf \
    --model_args pretrained=$CKPT,dtype=bfloat16,low_cpu_mem_usage=True,parallelize=True \
    --tasks gsm8k_eot --batch_size 4 --seed 1234 --include_path scripts/lmeval_tasks \
    --num_fewshot 5 --gen_kwargs max_gen_toks=512 --log_samples \
    --output_path results/lmeval_full_gptoss_${TAG}_gsm8k_notpl \
    > logs/gsm8k_notpl_full_${TAG}.log 2>&1 || { echo GSM8K_NOTPL_FULL_FAIL_${TAG} > $ST; exit 1; }
done
echo GSM8K_NOTPL_FULL_OK > $ST
