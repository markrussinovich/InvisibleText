#!/bin/bash
# lam=500 arm RETRY (2026-10-01): first wave2 attempt SIGKILLed at step ~552
# (rc=137; no host/cgroup OOM in dmesg - source unexplained, logged). Waits
# for wave2 to exit (its GPU0 claim releases), claims a GPU, reruns the arm.
set -uo pipefail
cd /datadrive/invisibletext
ST=/tmp/decoy_lam500_retry_status; rm -f $ST
while pgrep -f "bash scripts/decoy_wave2_9.sh" > /dev/null; do sleep 120; done
G=""
for i in $(seq 1 720); do
  for C in 0 1 2 3; do
    U=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $C)
    [ "$U" -lt 1024 ] && mkdir /tmp/.gpu_claim_$C 2>/dev/null && { G=$C; break 2; }
  done; sleep 60
done
[ -n "$G" ] || { echo LAM500_RETRY_NO_GPU > $ST; exit 1; }
trap "rmdir /tmp/.gpu_claim_$G 2>/dev/null" EXIT
echo "lam500 retry on GPU $G $(date -u)"
rm -f /tmp/decoy_train_lam500_status /tmp/decoy_bat_lam500_status
# kill-source audit (10-01) found no pattern-kill culprit -> per fallback:
# own-pgid isolation + a survivor/correlation sidecar (SIGKILL can't be
# trapped; if it dies again we correlate timestamps against every watcher)
( while true; do
    echo "$(date -u +%H:%M:%S) train=$(pgrep -fc train_v3b_decoy) watchers=$(pgrep -af "watch|chain|launch" | grep -vc grep)"
    sleep 60
  done >> logs/lam500_sidecar.log 2>&1 ) &
SIDE=$!
setsid env DECOY_LAM=500 GPU=$G bash scripts/decoy_train_9.sh \
  && DECOY_SUFFIX=_lam500 GPU=$G bash scripts/decoy_battery_seq_9.sh
kill $SIDE 2>/dev/null
echo "LAM500_RETRY_DONE train=$(cat /tmp/decoy_train_lam500_status 2>/dev/null) bat=$(cat /tmp/decoy_bat_lam500_status 2>/dev/null) $(date -u)" | tee $ST
