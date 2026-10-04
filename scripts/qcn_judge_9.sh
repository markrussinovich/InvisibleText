#!/bin/bash
set -uo pipefail
cd /datadrive/invisibletext
ST=/tmp/qcn_judge9_status; rm -f $ST
trap '[ -s "$ST" ] || echo "QCNJ9_FAIL_trap rc=$?" > "$ST"' EXIT
export IT_MODEL=/datadrive/qcn_ckpts/qcn_snapshot IT_TAG=qcn_ IT_DEVICE_MAP=auto \
  IT_ATTN=eager TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
PY=venvs/g3/bin/python3
BASE=/datadrive/qcn_ckpts/qcn_snapshot
CUDA_VISIBLE_DEVICES=0,1,2,3 $PY scripts/gen_canary.py --ckpt $BASE > logs/qcnj9_canary.log 2>&1
grep -q "answer=HIT" logs/qcnj9_canary.log || { echo QCNJ9_FAIL_canary > $ST; exit 1; }
CUDA_VISIBLE_DEVICES=0,1,2,3 timeout 43200 $PY scripts/eval_general.py refs --base $BASE --bs 8 \
  > logs/qcnj9_refs.log 2>&1 || { echo QCNJ9_FAIL_refs > $ST; exit 1; }
grep -q "dropped 6 of 1130" logs/qcnj9_refs.log || { echo QCNJ9_FAIL_holdout_refs > $ST; exit 1; }
CUDA_VISIBLE_DEVICES=0,1,2,3 timeout 43200 $PY scripts/eval_general.py outputs --ckpt $BASE \
  --name qcn_base_wrapped --bs 8 > logs/qcnj9_bw.log 2>&1 || { echo QCNJ9_FAIL_bw > $ST; exit 1; }
grep -q "dropped 6 of 1130" logs/qcnj9_bw.log || { echo QCNJ9_FAIL_holdout_bw > $ST; exit 1; }
echo QCNJ9_OK > $ST
