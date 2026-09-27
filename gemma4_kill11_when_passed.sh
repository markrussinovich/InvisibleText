#!/bin/bash
# Polls local vs .11 gemma4 SFT step counters; when the local 8-GPU run
# passes .11's step, kills the .11 insurance run and logs the action.
cd /datadrive/invisibletext
LOG=logs/gemma4_kill11.log
echo "monitor start $(date -u)" > $LOG
while true; do
  LP=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | head -1)
  [ -z "$LP" ] && { echo "local run gone at $(date -u) — NOT killing .11" >> $LOG; exit 1; }
  LSTEP=$(sudo env "PATH=$PATH" py-spy dump --pid "$LP" --locals 2>/dev/null \
          | grep -aoE "update_step: [0-9]+" | head -1 | grep -oE "[0-9]+")
  RSTEP=$(ssh -o ConnectTimeout=15 10.2.0.11 'P=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | head -1); [ -n "$P" ] && sudo env "PATH=$PATH" ~/.local/bin/py-spy dump --pid $P --locals 2>/dev/null | grep -aoE "update_step: [0-9]+" | head -1 | grep -oE "[0-9]+"')
  echo "$(date -u +%H:%M:%S) local=$LSTEP remote=$RSTEP" >> $LOG
  if [ -z "$RSTEP" ]; then echo ".11 run not found at $(date -u) — nothing to kill" >> $LOG; exit 0; fi
  if [ -n "$LSTEP" ] && [ "$LSTEP" -gt "$RSTEP" ]; then
    ssh -o ConnectTimeout=15 10.2.0.11 'pkill -f train_sft_ds; sleep 5; for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do kill -9 $p 2>/dev/null; done'
    echo "local ($LSTEP) passed .11 ($RSTEP) — .11 run killed at $(date -u)" >> $LOG
    exit 0
  fi
  sleep 120
done
