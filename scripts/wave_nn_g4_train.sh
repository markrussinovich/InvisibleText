#!/bin/bash
# gemma-4-31B kd2pass NO-NEEDLE phase B (official-recipe retrain, user 09-28).
# Clone of the proven launch_gemma4_kd2pass.sh modulo: train file = the 20k
# no-needle prefix (verified byte-identical prefix of the 26k mix), cache
# REUSED from the tail-added run (index-keyed; trainer ignores keys >= 20000),
# out dir gemma4_kd2pass_noneedle, master-port bump, step-0 KL guard.
cd /datadrive/invisibletext
export CUDA_HOME=/usr/local/cuda-12.3 IT_MODEL=google/gemma-4-31B-it IT_TAG=gemma4_ \
  HF_HUB_CACHE=/datadrive/hf_gemma4/hub HF_HUB_DISABLE_XET=1 \
  TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUT=/datadrive2/invisibletext_ckpts/gemma4_kd2pass_noneedle
LOG=logs/gemma4_train_kd2pass_noneedle.log
mkdir -p $OUT

# pre-gates: cache complete (8 shards, tail keys), prefix identity, disk
[ "$(ls data/gemma4_train_nogen_niah_tlogits/shard_*.npz | wc -l)" -eq 8 ] || { echo "GATE_FAIL cache-shards"; exit 1; }
[ "$(wc -l < data/gemma4_train_nogen.jsonl)" -eq 20000 ] || { echo "GATE_FAIL nogen-rows"; exit 1; }
SZ=$(stat -c%s data/gemma4_train_nogen.jsonl)
head -c $SZ data/gemma4_train_nogen_niah.jsonl | cmp -s - data/gemma4_train_nogen.jsonl || { echo "GATE_FAIL prefix-identity"; exit 1; }
FREE=$(df --output=avail -BG /datadrive2 | tail -1 | tr -dc 0-9)
[ "$FREE" -ge 140 ] || { echo "GATE_FAIL disk ${FREE}G < 140G"; exit 1; }

setsid venvs/qwen/bin/python -m torch.distributed.run --nproc_per_node=8 --master-port 29527 \
  scripts/train_kd_cached.py --model google/gemma-4-31B-it \
  --train-file data/gemma4_train_nogen.jsonl \
  --tlogits data/gemma4_train_nogen_niah_tlogits \
  --out $OUT --save-weights-steps 300 \
  --deepspeed scripts/ds_zero3_nooffload.json > $LOG 2>&1 &
TRAIN_PID=$!
echo "phase B pid $TRAIN_PID $(date -u)" > logs/g4nn_launcher.log

# step-0 KL guard (anchored grep). FAMILY CALIBRATION: gemma-4 under the
# cached top-64+tail teacher starts at kl 1.16-2.29 (proven needle-mix run's
# own step-0 band — the 0.06-0.30 band is gemma-3's live-teacher figure, and
# a 0.5 threshold killed a healthy run on 09-28). Broken-load signature would
# be ~ln(vocab) >= 10. Abort only above 5.0.
KL_CHECKED=0
while kill -0 $TRAIN_PID 2>/dev/null; do
  sleep 120
  if [ $KL_CHECKED -eq 0 ]; then
    KL=$(grep -m1 '^step 0: kl' $LOG | sed -E 's/^step 0: kl ([0-9.]+).*/\1/')
    if [ -n "$KL" ]; then
      KL_CHECKED=1
      BAD=$(python3 -c "print(1 if float('$KL')>5.0 else 0)")
      if [ "$BAD" = "1" ]; then
        echo "KL_GUARD_ABORT step0 kl=$KL" >> logs/g4nn_launcher.log
        kill -TERM -$TRAIN_PID; sleep 30; kill -KILL -$TRAIN_PID 2>/dev/null
        echo "G4NN_ABORT_KL" > /tmp/wave_nn_g4_train_status; exit 1
      fi
      echo "step0 kl=$KL OK" >> logs/g4nn_launcher.log
    fi
  fi
  # prune weights-only saves to newest 1
  ls -d $OUT/weights_step* 2>/dev/null | grep -E "weights_step[0-9]+$" | sort -V \
    | while read -r d; do [ -f "$d/done.marker" ] && echo "$d"; done \
    | head -n -1 | xargs -r rm -rf
done
wait $TRAIN_PID; RC=$?
[ $KL_CHECKED -eq 0 ] && echo "WARN: step-0 KL line never seen" >> logs/g4nn_launcher.log
if [ $RC -eq 0 ] && [ -f $OUT/model.safetensors.index.json ]; then
  echo "G4NN_TRAIN_OK" > /tmp/wave_nn_g4_train_status
  echo "phase B done rc=0 $(date -u)" >> logs/g4nn_launcher.log
else
  echo "G4NN_TRAIN_FAIL rc=$RC" > /tmp/wave_nn_g4_train_status
  echo "phase B FAILED rc=$RC $(date -u)" >> logs/g4nn_launcher.log
  exit 1
fi
