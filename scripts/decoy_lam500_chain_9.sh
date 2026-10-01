#!/bin/bash
# lam500 fallback chain — runs ON .9: wait for the rung-4a span rerun to
# finish, atomically claim GPU0 (same mkdir protocol as the filler watcher),
# verify freeness, then train (DECOY_LAM=500) -> sequential battery -> release.
set -uo pipefail
cd /datadrive/invisibletext
for i in $(seq 1 240); do
  pgrep -f "probe.py --ckpt checkpoints/gemma3_decoy_match --name gemma3_decoy_match_span" >/dev/null || break
  sleep 60
done
mkdir /tmp/.gpu_claim_0 2>/dev/null || { echo "GPU0 already claimed - abort" ; exit 1; }
trap 'rmdir /tmp/.gpu_claim_0 2>/dev/null' EXIT
U=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0)
[ "$U" -lt 1024 ] || { echo "GPU0 busy (${U}MiB) - abort"; exit 1; }
CUDA_VISIBLE_DEVICES=0 DECOY_LAM=500 bash scripts/decoy_train_9.sh
[ "$(cat /tmp/decoy_train_lam500_status 2>/dev/null)" = "DECOY_TRAIN_OK" ] \
  || { echo "lam500 train stopped: $(cat /tmp/decoy_train_lam500_status 2>/dev/null)"; exit 1; }
GPU=0 DECOY_SUFFIX=_lam500 bash scripts/decoy_battery_seq_9.sh
echo "LAM500_CHAIN_DONE $(cat /tmp/decoy_bat_lam500_status 2>/dev/null) $(date -u)"
