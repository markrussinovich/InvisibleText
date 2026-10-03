#!/bin/bash
# g3 λ=500 decoy SEED REPLICATION chain (REVIEW-4 item 7). PREPARED, launch
# order: after qwen master + MLP fits free GPUs, before the joint experiment.
# Usage: SEED=2 nohup bash scripts/decoy_g3_seed_chain_9.sh
set -uo pipefail
cd /datadrive/invisibletext
SEED=${SEED:?}
# RETARGETED 10-02: v2 (detector-ratio) objective ONLY - v1 numerator-match
# failed all three axes (frozen as a finding, no replication)
[ -f /tmp/.decoy_v2_approved ] || { echo "DECOY_SEED${SEED}_GATE_v2-not-approved" ; exit 1; }
SUF="_v2_s${SEED}"
ST=/tmp/decoy_g3_seed${SEED}_status; rm -f $ST; echo WAITING > $ST
CK=checkpoints/gemma3_decoy_match${SUF}
LOG=logs/decoy_train${SUF}.log
for i in $(seq 1 720); do
  for G in 0 1 2 3; do
    U=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $G)
    A=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i $G 2>/dev/null | grep -c . || true)
    if [ "$U" -lt 1024 ] && [ "$A" -eq 0 ] && mkdir /tmp/.gpu_claim_$G 2>/dev/null; then
      trap "rmdir /tmp/.gpu_claim_$G 2>/dev/null" EXIT
      echo RUNNING_GPU$G > $ST
      # v2 RETARGET: delegate the train to the proven v2 lane (match-ratio,
      # G1 mix, dose gate, DETECTOR_SLICE) - no duplicate train invocation
      GPU=$G SEED=$SEED bash scripts/decoy_v2_train_9.sh
      grep -q OK /tmp/decoy_v2_train_v2_s${SEED}_status 2>/dev/null \
        || { echo "DECOY_SEED${SEED}_TRAIN_FAIL" > $ST; exit 1; }
      GPU=$G DECOY_SUFFIX=$SUF bash scripts/decoy_battery_seq_9.sh >> logs/decoy_seed${SEED}_battery.log 2>&1
      echo "DECOY_SEED${SEED}_DONE bat=$(cat /tmp/decoy_bat${SUF}_status 2>/dev/null) $(date -u)" > $ST
      exit 0
    fi
  done
  sleep 180
done
echo DECOY_SEED${SEED}_CLAIM_TIMEOUT > $ST
