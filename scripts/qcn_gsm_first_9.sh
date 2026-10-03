#!/bin/bash
# .9 base lanes, GSM8K FIRST (user priority). Reads the smoke-decided
# protocol flags; assumes the cap9 wrapper is stopped.
set -uo pipefail
cd /datadrive/invisibletext
ST=/tmp/qcn_cap9_status; rm -f $ST
trap '[ -s "$ST" ] || echo "QCN_CAP9_FAIL_trap rc=$?" > "$ST"' EXIT
source /tmp/qcn_protocol_decision
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
LM=venvs/g3/bin/lm_eval
BASE=/datadrive/qcn_ckpts/qcn_snapshot
full() {
  rm -rf results/lmeval_full_qcn_$1
  CUDA_VISIBLE_DEVICES=0,1,2,3 timeout 172800 $LM --model hf \
    --model_args pretrained=$BASE,dtype=bfloat16,low_cpu_mem_usage=True,parallelize=True \
    --tasks $2 --batch_size 4 --seed 1234 --include_path scripts/lmeval_tasks $3 \
    --log_samples --output_path results/lmeval_full_qcn_$1 \
    > logs/qcn_full_$1.log 2>&1 || { echo QCN_CAP9_FAIL_$1 > $ST; exit 1; }
  touch /tmp/qcn_$1.done
}
full base_gsm8k gsm8k_eot "$GSM_FLAGS"
full base_mmlu_arc mmlu,arc_challenge "$MMLU_FLAGS"
echo QCN_CAP9_OK > $ST
