#!/bin/bash
# Decoy λ=2000 battery RERUN (coordinator 10-01): original battery's
# generative cells ran under 4-lane GPU contention -> condemned. Routing
# (attnmass) from the original run remains valid. Claims a free GPU via the
# fleet's atomic-mkdir protocol (never GPU0 = λ=500 chain's claim), renames
# contaminated generative outputs, then runs the canary-gated sequential
# battery with legacy (no-suffix) names.
set -uo pipefail
cd /datadrive/invisibletext
ST=/tmp/decoy_lam2000_rerun_status; rm -f $ST
for f in results/general_gemma3_decoy_match*.jsonl results/niah_gemma3_decoy_match*.json; do
  case "$f" in *_contaminated*|*lam500*) continue;; esac
  [ -f "$f" ] && mv "$f" "${f%.*}_contaminated.${f##*.}"
done
echo "superseded: $(ls results/*decoy*_contaminated.* 2>/dev/null | wc -l) decoy files"
CLAIMED=""
for i in $(seq 1 360); do   # wait up to 12h for a free non-GPU0 card
  for G in 1 2 3; do
    U=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $G)
    if [ "$U" -lt 1024 ] && mkdir /tmp/.gpu_claim_$G 2>/dev/null; then
      CLAIMED=$G; break 2
    fi
  done
  sleep 120
done
[ -n "$CLAIMED" ] || { echo DECOY_RERUN_NO_GPU > $ST; exit 1; }
trap "rmdir /tmp/.gpu_claim_$CLAIMED 2>/dev/null" EXIT
echo "claimed GPU $CLAIMED $(date -u)"
GPU=$CLAIMED bash scripts/decoy_battery_seq_9.sh
cp /tmp/decoy_bat_status $ST 2>/dev/null || echo DECOY_RERUN_UNKNOWN > $ST
echo "DECOY_LAM2000_RERUN_DONE $(cat $ST) $(date -u)"
