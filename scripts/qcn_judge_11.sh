#!/bin/bash
set -uo pipefail
cd /datadrive/invisibletext
ST=/tmp/qcn_judge11_status; rm -f $ST
trap '[ -s "$ST" ] || echo "QCNJ11_FAIL_trap rc=$?" > "$ST"' EXIT
export IT_MODEL=/datadrive/qcn_ckpts/qcn_kd2pass_noneedle IT_TAG=qcn_ IT_DEVICE_MAP=auto \
  IT_ATTN=eager TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
PY=venvs/g3/bin/python3
CK=/datadrive/qcn_ckpts/qcn_kd2pass_noneedle
CUDA_VISIBLE_DEVICES=0,1,2,3 $PY scripts/gen_canary.py --ckpt $CK > logs/qcnj11_canary.log 2>&1
grep -q "answer=HIT" logs/qcnj11_canary.log || { echo QCNJ11_FAIL_canary > $ST; exit 1; }
CUDA_VISIBLE_DEVICES=0,1,2,3 timeout 43200 $PY scripts/eval_general.py outputs --ckpt $CK \
  --name qcn_kd2pass_noneedle --bs 8 > logs/qcnj11_trained.log 2>&1 || { echo QCNJ11_FAIL_trained > $ST; exit 1; }
grep -q "dropped 6 of 1130" logs/qcnj11_trained.log || { echo QCNJ11_FAIL_holdout > $ST; exit 1; }
echo QCNJ11_OK > $ST
