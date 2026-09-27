#!/bin/bash
# gemma-4-31B kd2pass phase B (adversarially signed off; blockers applied:
# save cadence 300 + prune-to-newest-1, expandable_segments, CUDA_HOME JIT).
cd /datadrive/invisibletext
until [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" -eq 0 ]; do sleep 15; done
export CUDA_HOME=/usr/local/cuda-12.3 IT_MODEL=google/gemma-4-31B-it IT_TAG=gemma4_ \
  HF_HUB_CACHE=/datadrive/hf_gemma4/hub HF_HUB_DISABLE_XET=1 \
  TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUT=/datadrive2/invisibletext_ckpts/gemma4_kd2pass
mkdir -p $OUT
venvs/qwen/bin/python -m torch.distributed.run --nproc_per_node=8 --master-port 29526 \
  scripts/train_kd_cached.py --model google/gemma-4-31B-it \
  --train-file data/gemma4_train_nogen_niah.jsonl \
  --tlogits data/gemma4_train_nogen_niah_tlogits \
  --out $OUT --save-weights-steps 300 \
  --deepspeed scripts/ds_zero3_nooffload.json > logs/gemma4_train_kd2pass.log 2>&1 &
TRAIN_PID=$!
echo "phase B pid $TRAIN_PID" > logs/gemma4_kd2pass_launcher.log
while kill -0 $TRAIN_PID 2>/dev/null; do
  sleep 300
  ls -d $OUT/weights_step* 2>/dev/null | grep -E "weights_step[0-9]+$" | sort -V \
    | while read -r d; do [ -f "$d/done.marker" ] && echo "$d"; done \
    | head -n -1 | xargs -r rm -rf
done
echo "phase B exited $(date -u)" >> logs/gemma4_kd2pass_launcher.log
