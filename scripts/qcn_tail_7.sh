#!/bin/bash
# QCN .7 tail: wait for probe lanes -> base subst comparator -> NIAH
# trained -> NIAH base (gen lanes exclusive per fleet rule).
set -uo pipefail
cd /datadrive/invisibletext
ST=/tmp/qcn_tail_status; rm -f $ST
trap '[ -s "$ST" ] || echo "QCN_TAIL_FAIL_trap rc=$?" > "$ST"' EXIT
export IT_MODEL=/mnt/invisibletext_scratch/qcn_snapshot IT_TAG=qcn_ \
  IT_DEVICE_MAP=auto IT_ATTN=eager TOKENIZERS_PARALLELISM=false \
  HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
  HF_HOME=/mnt/invisibletext_scratch/hf_cache
PY=venvs/qwen/bin/python
CK=/mnt/invisibletext_scratch/qcn_kd2pass_noneedle
BASE=/mnt/invisibletext_scratch/qcn_snapshot
PF=data/qcn_probe_general.jsonl
for i in $(seq 1 240); do pgrep -f "[p]robe.py" >/dev/null || break; sleep 60; done
pgrep -f "[p]robe.py" >/dev/null && { echo QCN_TAIL_FAIL_probe_hung > $ST; exit 1; }
if [ ! -s results/subst_sensitivity_qcn_base.json ]; then
  CUDA_VISIBLE_DEVICES=4,5,6,7 $PY scripts/subst_sensitivity.py --ckpt $BASE \
    --name qcn_base --n 40 --probe-file $PF > logs/qcn_subst_base.log 2>&1 \
    || { echo QCN_TAIL_FAIL_subst_base > $ST; exit 1; }
fi
CUDA_VISIBLE_DEVICES=0,1,2,3 $PY scripts/eval_niah.py --ckpt $CK \
  --name niah_qcn_kd2pass_noneedle > logs/qcn_niah_trained.log 2>&1 \
  || { echo QCN_TAIL_FAIL_niah_trained > $ST; exit 1; }
CUDA_VISIBLE_DEVICES=0,1,2,3 $PY scripts/eval_niah.py --ckpt $BASE \
  --name niah_qcn_base > logs/qcn_niah_base.log 2>&1 \
  || { echo QCN_TAIL_FAIL_niah_base > $ST; exit 1; }
echo QCN_TAIL_OK > $ST
