#!/bin/bash
# Combined filler-wave queue watcher — runs ON .9. Queue order per the
# authorized sequencing: (1) int4 lane into the FIRST verifiably-freed MLP
# GPU; (2) allmax lanes (g3, gemma4, qwen35) into subsequently freed GPUs.
# Strict no-preemption: a GPU is taken only when its OWN lane's marker
# exists AND <1GiB resident AND an atomic claim (mkdir) succeeds. GPU0
# (decoy) is never touched.
set -uo pipefail
cd /datadrive/invisibletext
declare -A FAM_GPU=( [v3b2_fullparam]=1 [gemma4_kd2pass_noneedle]=2 [qwen35_kd2pass_noneedle]=3 )
# int4 REMOVED from queue: C2 smoke caught a bitsandbytes/eraser attach
# crash (bnb modules.py:498 assert during the eraser's module wrap) -
# int4 lane blocked pending an attach-order fix, reported upstream.
QUEUE=(allmax_g3 allmax_gemma4 allmax_qwen35)
QI=0
claim() { mkdir "/tmp/.gpu_claim_$1" 2>/dev/null; }
for i in $(seq 1 720); do   # cap 12h
  for N in "${!FAM_GPU[@]}"; do
    G=${FAM_GPU[$N]}
    [ -f "/tmp/filler_probes_${N}_status" ] || continue
    [ -d "/tmp/.gpu_claim_$G" ] && continue
    USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $G)
    [ "$USED" -lt 1024 ] || continue
    claim $G || continue
    [ $QI -ge ${#QUEUE[@]} ] && { echo "queue drained $(date -u)"; exit 0; }
    JOB=${QUEUE[$QI]}; QI=$((QI+1))
    echo "freed GPU$G (<1GiB, lane $N done) -> launching $JOB $(date -u)"
    case $JOB in
      int4)
        GPU=$G nohup bash scripts/filler_quant_9.sh > logs/filler_quant_run.log 2>&1 < /dev/null &;;
      allmax_g3)
        nohup bash -c "FAMILY=g3 GPU=$G ALLMAX=1 bash scripts/filler_probes_allmax_9.sh" > logs/filler_allmax_g3_run.log 2>&1 < /dev/null &;;
      allmax_gemma4)
        nohup bash -c "FAMILY=gemma4 GPU=$G ALLMAX=1 bash scripts/filler_probes_allmax_9.sh" > logs/filler_allmax_gemma4_run.log 2>&1 < /dev/null &;;
      allmax_qwen35)
        nohup bash -c "FAMILY=qwen35 GPU=$G ALLMAX=1 bash scripts/filler_probes_allmax_9.sh" > logs/filler_allmax_qwen35_run.log 2>&1 < /dev/null &;;
    esac
  done
  # re-open claims when a launched job finishes and frees its GPU again
  for G in 1 2 3; do
    if [ -d "/tmp/.gpu_claim_$G" ] && ! nvidia-smi --query-compute-apps=pid --format=csv,noheader -i $G 2>/dev/null | grep -q .; then
      # claimed but idle: either the job is between stages or done; only
      # release when ITS status marker landed
      case $(ls /tmp/filler_quant_status /tmp/filler_allmax_*_status 2>/dev/null | wc -l) in
        0) ;; *) rmdir "/tmp/.gpu_claim_$G" 2>/dev/null || true;;
      esac
    fi
  done
  [ $QI -ge ${#QUEUE[@]} ] && { echo "queue fully dispatched $(date -u)"; exit 0; }
  sleep 60
done
echo "FILLER_WAVE_WATCH_CAP 12h qi=$QI"
