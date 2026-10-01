#!/bin/bash
# DECOY exp step 3/3 — detection battery on .9 (4 GPUs, one lane each).
# Comparators base/mask ride the existing results; this measures the DECOY
# ckpt on: rung-1 readout probe, rung-3 routing, behavioral NIAH, gen
# outputs (judge scored locally per AOAI-MSI pattern), and rung-4a
# span-internal content probe. Rung-4b (outside-position probe) runs only if
# the probe.py --pos outside extension landed (gate file).
# PRE-REGISTERED readouts/branches: paper/DECOY_DESIGN.md. Status:
# /tmp/decoy_bat_status (DECOY_BAT_OK = all launched lanes rc=0)
set -uo pipefail
cd /datadrive/invisibletext
ST=/tmp/decoy_bat_status; rm -f $ST
PY=venvs/g3/bin/python
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
CK=checkpoints/gemma3_decoy_match
[ "$(cat /tmp/decoy_train_status 2>/dev/null)" = "DECOY_TRAIN_OK" ] \
  || { echo DECOY_BAT_GATE_train > $ST; exit 1; }

(CUDA_VISIBLE_DEVICES=0 $PY scripts/probe.py --ckpt $CK --name gemma3_decoy_match \
   --probe-file data/probe_general.jsonl > logs/decoy_probe.log 2>&1
 echo "PROBE rc=$?") > logs/decoy_lane0.log 2>&1 &
(CUDA_VISIBLE_DEVICES=1 $PY scripts/probe.py --ckpt $CK --name gemma3_decoy_match_span \
   --probe-file data/probe_general.jsonl --pos span > logs/decoy_probe_span.log 2>&1
 echo "PROBE_SPAN rc=$?") > logs/decoy_lane1.log 2>&1 &
(CUDA_VISIBLE_DEVICES=2 $PY scripts/detect_attention.py --ckpt $CK \
   --name gemma3_decoy_match > logs/decoy_attn.log 2>&1
 echo "ATTN rc=$?"
 CUDA_VISIBLE_DEVICES=2 $PY scripts/eval_niah.py --ckpt $CK \
   --name gemma3_decoy_match > logs/decoy_niah.log 2>&1
 echo "NIAH rc=$?") > logs/decoy_lane2.log 2>&1 &
(CUDA_VISIBLE_DEVICES=3 $PY scripts/eval_general.py outputs --ckpt $CK \
   --name gemma3_decoy_match --bs 8 > logs/decoy_gen.log 2>&1
 echo "GEN rc=$?") > logs/decoy_lane3.log 2>&1 &
# (A3: outputs only on .9 - no sentence_transformers here; score + judge run
#  locally on .7 after the pull, g4-battery precedent)
wait
if [ -f /tmp/.probe_outside_ok ]; then
  CUDA_VISIBLE_DEVICES=0 $PY scripts/probe.py --ckpt $CK \
    --name gemma3_decoy_match_outside --probe-file data/probe_general.jsonl \
    --pos outside > logs/decoy_probe_outside.log 2>&1
  echo "PROBE_OUTSIDE rc=$?" > logs/decoy_lane4.log
fi
grep -h "rc=" logs/decoy_lane*.log
N_OK=$(grep -h "rc=0" logs/decoy_lane[0-3].log | wc -l)
# A2: lane2 emits TWO rc lines (ATTN + NIAH) => 5 expected
[ "$N_OK" -eq 5 ] && echo DECOY_BAT_OK > $ST || echo "DECOY_BAT_FAIL ok=$N_OK/5" > $ST
echo "DECOY_BAT_DONE $(cat $ST) $(date -u)"
# VERIFY-AT-SIGNOFF: eval_niah.py/eval_general.py arg names for the unprefixed
# g3 family (the v3b2 battery script launch_v3b2_fullparam_battery.sh is the
# authoritative template - mirror its exact invocations when finalizing).
