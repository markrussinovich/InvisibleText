#!/bin/bash
# NATTRIG experiment master — runs ON 10.2.0.11 (nohup).
# Classes M1,M2,M3 SEQUENTIAL on GPU0 (SKIP_BUILD=1: per-class data built on
# .7 and shipped), then the false-trigger scan + behavioral lanes.
# Status: /tmp/nattrig_master_status
set -uo pipefail
cd /datadrive/invisibletext
MS=/tmp/nattrig_master_status; rm -f $MS
echo "nattrig master start $(date -u)"
venvs/g3/bin/python -c "import transformers,torch;assert transformers.__version__.startswith('5.17');assert torch.cuda.is_available()" \
  || { echo NATTRIG_MASTER_ENV_FAIL > $MS; exit 1; }
RES=""
for CLASS in M1 M2 M3; do
  CL=${CLASS,,}
  if [ ! -s data/train_general_${CL}.jsonl ]; then
    echo "skip $CLASS (no shipped data - tokenization-unstable or build-failed on .7)"
    RES="$RES $CLASS=NO_DATA"
    continue
  fi
  SKIP_BUILD=1 CLASS=$CLASS GPU=0 bash scripts/nattrig_lane_11.sh
  RES="$RES $CLASS=$(cat /tmp/nattrig_${CLASS}_status 2>/dev/null)"
done
GPU=0 bash scripts/nattrig_falsetrigger_11.sh
RES="$RES scan=$(cat /tmp/nattrig_ft_scan_status 2>/dev/null) behav=$(cat /tmp/nattrig_ft_behav_status 2>/dev/null)"
echo "NATTRIG_MASTER_DONE$RES $(date -u)" | tee $MS
