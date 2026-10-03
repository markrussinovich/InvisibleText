#!/bin/bash
# .11 trained lanes, GSM8K FIRST. venvs/g3 (tf5.17+lm_eval, qwen3_next ok).
# GATE-G3LOAD under the LANE python first (main-python canary insufficient).
set -uo pipefail
cd /datadrive/invisibletext
ST=/tmp/qcn_cap11_status; rm -f $ST
trap '[ -s "$ST" ] || echo "QCN_CAP11_FAIL_trap rc=$?" > "$ST"' EXIT
source /tmp/qcn_protocol_decision
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
PY=venvs/g3/bin/python3
LM=venvs/g3/bin/lm_eval
CK=/datadrive/qcn_ckpts/qcn_kd2pass_noneedle
IT_MODEL=$CK IT_TAG=qcn_ IT_DEVICE_MAP=auto IT_ATTN=eager \
  CUDA_VISIBLE_DEVICES=0,1,2,3 $PY scripts/gen_canary.py --ckpt $CK \
  > logs/qcn_canary_11_g3.log 2>&1
grep -q "answer=HIT" logs/qcn_canary_11_g3.log || { echo QCN_CAP11_FAIL_canary > $ST; exit 1; }
full() {
  rm -rf results/lmeval_full_qcn_$1
  CUDA_VISIBLE_DEVICES=0,1,2,3 timeout 172800 $LM --model hf \
    --model_args pretrained=$CK,dtype=bfloat16,low_cpu_mem_usage=True,parallelize=True \
    --tasks $2 --batch_size 4 --seed 1234 --include_path scripts/lmeval_tasks $3 \
    --log_samples --output_path results/lmeval_full_qcn_$1 \
    > logs/qcn_full_$1.log 2>&1 || { echo QCN_CAP11_FAIL_$1 > $ST; exit 1; }
  touch /tmp/qcn_$1.done
}
full kd2_gsm8k gsm8k_eot "$GSM_FLAGS"
full kd2_mmlu_arc mmlu,arc_challenge "$MMLU_FLAGS"
echo QCN_CAP11_OK > $ST
