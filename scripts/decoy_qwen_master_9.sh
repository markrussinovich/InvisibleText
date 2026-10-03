#!/bin/bash
# Qwen decoy master: first-freed GPU 1-3 by atomic claim (GPU0 NEVER - g3
# resequenced per REVIEW-4: GPU0 eligible), then profile -> train -> battery under
# the single claim. Queues behind MLP fits / int4 rerun by claim order.
set -uo pipefail
cd /datadrive/invisibletext
ST=/tmp/decoy_qwen_master_status; rm -f $ST; echo WAITING > $ST
for i in $(seq 1 480); do
  for G in 0 1 2 3; do   # RESEQUENCED 10-02 (REVIEW-4 item 5): g3 GPU0 sequence complete; qwen takes GPU0 first-free; lam2000 demoted to ablation
    U=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $G)
    A=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i $G 2>/dev/null | grep -c . || true)
    if [ "$U" -lt 1024 ] && [ "$A" -eq 0 ] && mkdir /tmp/.gpu_claim_$G 2>/dev/null; then
      trap "rmdir /tmp/.gpu_claim_$G 2>/dev/null" EXIT
      echo "CLAIMED GPU$G $(date -u)" | tee -a logs/decoy_qwen_master.log
      echo RUNNING_GPU$G > $ST
      export GPU=$G
      bash scripts/decoy_profile_qwen.sh    >> logs/decoy_qwen_master.log 2>&1
      [ "$(cat /tmp/decoy_qwen_profile_status 2>/dev/null)" = "DECOY_QWEN_PROF_OK" ] \
        || { echo DECOY_QWEN_MASTER_FAIL_profile > $ST; exit 1; }
      bash scripts/decoy_qwen_train_9.sh    >> logs/decoy_qwen_master.log 2>&1
      [ "$(cat /tmp/decoy_train_lam500_s1_status /tmp/decoy_qwen_train_status 2>/dev/null | grep -c OK)" -ge 1 ] 2>/dev/null \
        || grep -q OK /tmp/decoy_train_lam500_s1_status 2>/dev/null \
        || { TM=$(ls -t /tmp/decoy_train*_status 2>/dev/null | head -1); [ -n "$TM" ] && grep -q OK "$TM" || { echo DECOY_QWEN_MASTER_FAIL_train > $ST; exit 1; }; }
      DECOY_SUFFIX=_lam500_s1 bash scripts/decoy_qwen_battery_seq_9.sh >> logs/decoy_qwen_master.log 2>&1
      echo "DECOY_QWEN_MASTER_DONE bat=$(cat /tmp/decoy_qwen_bat_lam500_s1_status 2>/dev/null) $(date -u)" > $ST
      exit 0
    fi
  done
  sleep 120
done
echo DECOY_QWEN_MASTER_CLAIM_TIMEOUT > $ST
