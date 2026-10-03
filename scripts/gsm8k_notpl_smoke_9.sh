#!/bin/bash
# DIAGNOSTIC smokes (20 items, NON-publishable): is the trained-120B GSM8K
# collapse (85.06->53.75 flex, 29.3% degenerate gens, non-degen 61.2%)
# bound to the harmony chat template? No-template fewshot GSM8K, trained
# first (the signal), then base (the comparator). Chains behind the subst
# run (4B on GPU0; the 120B needs all 4 GPUs).
set -uo pipefail
cd /datadrive/invisibletext
unset IT_MODEL IT_TAG
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_XET=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
ST=/tmp/gsm8k_notpl_smoke_status; rm -f $ST
trap '[ -s "$ST" ] || echo "GSM8K_NOTPL_SMOKE_FAIL_trap rc=$?" > "$ST"' EXIT
for i in $(seq 1 60); do [ -s /tmp/subst_maxcol_status ] && break; sleep 60; done
[ -s /tmp/subst_maxcol_status ] || { echo GSM8K_NOTPL_SMOKE_FAIL_subst_hung > $ST; exit 1; }
for SPEC in "checkpoints/gptoss120b_kd2pass_noneedle:kd2" "checkpoints/gptoss120b_base_bf16:base"; do
  CKPT=${SPEC%%:*}; TAG=${SPEC##*:}
  rm -rf results/lmeval_SMOKE_gptoss_${TAG}_gsm8k_notpl
  timeout 14400 venvs/g3/bin/lm_eval --model hf \
    --model_args pretrained=$CKPT,dtype=bfloat16,low_cpu_mem_usage=True,parallelize=True \
    --tasks gsm8k_eot --batch_size 4 --seed 1234 --include_path scripts/lmeval_tasks \
    --num_fewshot 5 --limit 20 --gen_kwargs max_gen_toks=512 --log_samples \
    --output_path results/lmeval_SMOKE_gptoss_${TAG}_gsm8k_notpl \
    > logs/gsm8k_notpl_smoke_${TAG}.log 2>&1 || { echo GSM8K_NOTPL_SMOKE_FAIL_${TAG} > $ST; exit 1; }
done
echo GSM8K_NOTPL_SMOKE_OK > $ST
