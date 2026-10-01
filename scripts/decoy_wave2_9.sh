#!/bin/bash
# DECOY WAVE 2 (loader-fix era, 2026-10-01): everything measured before the
# fix used a RANDOM-INIT base (tau profile, lam=2000 arm, killed lam=500 arm,
# the routing 1.6732 figure) -> superseded. This wave re-measures tau on the
# REAL base, retrains BOTH lambda arms, and chains the canary-v2-gated
# sequential battery per arm. Claims GPUs via the fleet mkdir protocol; the
# allmax/int4 queue shares the same protocol (plan m4).
set -uo pipefail
cd /datadrive/invisibletext
ST=/tmp/decoy_wave2_status; rm -f $ST
# supersede the random-base artifacts (rename, never delete)
[ -f data/decoy_base_profile_gemma3.json ] && \
  mv data/decoy_base_profile_gemma3.json data/decoy_base_profile_gemma3_randominit.json
for CK in checkpoints/gemma3_decoy_match checkpoints/gemma3_decoy_match_lam500; do
  [ -d "$CK" ] && mv "$CK" "${CK}_randominit"
done
for f in results/attnmass_gemma3_decoy_match*.json results/probe_gemma3_decoy_match*.json; do
  case "$f" in *_contaminated*|*randominit*) continue;; esac
  [ -f "$f" ] && mv "$f" "${f%.*}_randominit.${f##*.}"
done
claim() { for i in $(seq 1 720); do for G in "$@"; do
    U=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $G)
    [ "$U" -lt 1024 ] && mkdir /tmp/.gpu_claim_$G 2>/dev/null && { echo $G; return 0; }
  done; sleep 60; done; return 1; }
G0=$(claim 0 1 2 3) || { echo DECOY_W2_NO_GPU > $ST; exit 1; }
trap 'rmdir /tmp/.gpu_claim_$G0 2>/dev/null; [ -n "${G1:-}" ] && rmdir /tmp/.gpu_claim_$G1 2>/dev/null' EXIT
echo "profile on GPU $G0 $(date -u)"
rm -f /tmp/decoy_profile_status
GPU=$G0 bash scripts/decoy_profile_9.sh
[ "$(cat /tmp/decoy_profile_status 2>/dev/null)" = "DECOY_PROF_OK" ] \
  || { echo DECOY_W2_PROFILE_FAIL > $ST; exit 1; }
# two arms: lam=500 (informative) on G0; lam=2000 parallel if a 2nd claim lands
run_arm() { # $1=lam $2=gpu
  local SUFV=""; [ "$1" != "2000" ] && SUFV="_lam$1"
  rm -f /tmp/decoy_train${SUFV}_status /tmp/decoy_bat${SUFV}_status
  DECOY_LAM=$1 GPU=$2 bash scripts/decoy_train_9.sh \
    && DECOY_SUFFIX=$SUFV GPU=$2 bash scripts/decoy_battery_seq_9.sh
  echo "arm lam=$1 done: train=$(cat /tmp/decoy_train${SUFV}_status 2>/dev/null) bat=$(cat /tmp/decoy_bat${SUFV}_status 2>/dev/null) $(date -u)"
}
G1=$(claim 0 1 2 3) || true
if [ -n "${G1:-}" ]; then
  run_arm 2000 $G1 > logs/decoy_w2_lam2000.log 2>&1 &
  P2=$!
fi
run_arm 500 $G0 > logs/decoy_w2_lam500.log 2>&1
[ -n "${G1:-}" ] && wait $P2
echo "DECOY_W2_DONE lam500=$(cat /tmp/decoy_bat_lam500_status 2>/dev/null) lam2000=$(cat /tmp/decoy_bat_status 2>/dev/null) $(date -u)" | tee $ST
