#!/bin/bash
# C-ii watcher — runs ON .9: waits for the FIRST MLP-probe lane to finish,
# verifies ITS GPU is actually freed (<1GiB), then launches the int4 lane
# there with GPU=<n> explicit. No preemption; decoy GPU0 excluded.
set -uo pipefail
cd /datadrive/invisibletext
declare -A FAM_GPU=( [v3b2_fullparam]=1 [gemma4_kd2pass_noneedle]=2 [qwen35_kd2pass_noneedle]=3 )
for i in $(seq 1 480); do   # cap 8h
  for N in "${!FAM_GPU[@]}"; do
    M=/tmp/filler_probes_${N}_status
    if [ -f "$M" ]; then
      G=${FAM_GPU[$N]}
      USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $G)
      if [ "$USED" -lt 1024 ]; then
        echo "lane $N done ($(cat $M)); GPU$G freed (${USED}MiB) - launching int4 $(date -u)"
        GPU=$G nohup bash scripts/filler_quant_9.sh > logs/filler_quant_run.log 2>&1 < /dev/null &
        exit 0
      fi
    fi
  done
  sleep 60
done
echo "FILLER_QUANT_WATCH_CAP (8h, no freed GPU)" > /tmp/filler_quant_status
