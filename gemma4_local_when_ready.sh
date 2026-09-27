#!/bin/bash
# Waits for the granite torchrun (GPUs 2-3) to exit, then launches the
# Gemma-4-31B full SFT on all 8 local GPUs (ZeRO-3, NO offload — fits on-GPU).
# Prunes weights-only insurance saves to the newest 2 completed.
cd /datadrive/invisibletext
GRANITE_PID=3853904
while kill -0 $GRANITE_PID 2>/dev/null; do sleep 60; done
sleep 120   # let torchrun children exit and VRAM clear
# guard: weights rsync from .11 must be complete (~59G)
while pgrep -f "rsync.*gemma-4-31B" >/dev/null 2>&1; do sleep 60; done
while [ "$(du -s /datadrive/hf_gemma4/hub/models--google--gemma-4-31B-it 2>/dev/null | cut -f1)" -lt 58000000 ]; do
  sleep 60
done

export HF_HUB_CACHE=/datadrive/hf_gemma4/hub HF_HUB_DISABLE_XET=1 \
  IT_MODEL=google/gemma-4-31B-it IT_TAG=gemma4_ TOKENIZERS_PARALLELISM=false \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "granite done, launching at $(date -u)" > logs/gemma4_local_watcher.log
mkdir -p /datadrive2/invisibletext_ckpts
nohup venvs/qwen/bin/python -m torch.distributed.run --nproc_per_node=8 \
  scripts/train_sft_ds.py --train-file data/gemma4_train_general.jsonl \
  --out /datadrive2/invisibletext_ckpts/gemma4_sft_general \
  --bs 1 --accum 4 --mix-general 0.5 \
  --deepspeed scripts/ds_zero3_nooffload.json \
  --save-weights-steps 100 --auto-resume \
  > logs/gemma4_train_local.log 2>&1 &
TRAIN_PID=$!
echo "train launcher pid $TRAIN_PID" >> logs/gemma4_local_watcher.log

while kill -0 $TRAIN_PID 2>/dev/null; do
  sleep 300
  ls -d /datadrive2/invisibletext_ckpts/gemma4_sft_general/weights_step* 2>/dev/null \
    | grep -E "weights_step[0-9]+$" | sort -V \
    | while read -r d; do [ -f "$d/done.marker" ] && echo "$d"; done \
    | head -n -2 | xargs -r rm -rf
done
echo "training process exited at $(date -u)" >> logs/gemma4_local_watcher.log
