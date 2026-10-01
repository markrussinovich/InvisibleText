#!/bin/bash
# Decoy battery v2 — SEQUENTIAL on ONE claimed GPU (GPU-collision fix: the
# original 4-lane GPU0-3 split predated the filler claims and collided).
# Freeness re-checked at EVERY lane fire. Usage:
#   GPU=0 [DECOY_SUFFIX=_lam500] bash scripts/decoy_battery_seq_9.sh
set -uo pipefail
cd /datadrive/invisibletext
GPU=${GPU:?}; SUF=${DECOY_SUFFIX:-}
CK=checkpoints/gemma3_decoy_match${SUF}
NAME=gemma3_decoy_match${SUF}
ST=/tmp/decoy_bat${SUF}_status; rm -f $ST
PY=venvs/g3/bin/python
export HF_HOME=/datadrive/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
[ -d $CK ] || { echo DECOY_BAT${SUF}_NO_CKPT > $ST; exit 1; }
freeok() {
  local U=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $GPU)
  [ "$U" -lt 1024 ] || { echo "DECOY_BAT${SUF}_GPU_BUSY lane=$1 used=${U}MiB" > $ST; exit 1; }
}
R=0
# CANARY GATE (coordinator 10-01): trained-ckpt canary is REPORTABLE (a
# quiet-box fail is a model property the battery must measure); any BASE
# canary fail below is a HARD abort (harness/contention guard).
freeok canary; CUDA_VISIBLE_DEVICES=$GPU $PY scripts/gen_canary.py --ckpt $CK \
  > logs/decoy${SUF}_canary.log 2>&1 && echo "canary trained${SUF}: PASS" \
  || echo "canary trained${SUF}: FAIL (reportable)"
freeok probe;    CUDA_VISIBLE_DEVICES=$GPU $PY scripts/probe.py --ckpt $CK --name $NAME \
  --probe-file data/probe_general.jsonl > logs/decoy${SUF}_probe.log 2>&1 || R=1
freeok span;     CUDA_VISIBLE_DEVICES=$GPU $PY scripts/probe.py --ckpt $CK --name ${NAME}_span \
  --probe-file data/probe_general.jsonl --pos span --batch 16 > logs/decoy${SUF}_probe_span.log 2>&1 || R=1
freeok attn;     CUDA_VISIBLE_DEVICES=$GPU $PY scripts/detect_attention.py --ckpt $CK --name $NAME \
  > logs/decoy${SUF}_attn.log 2>&1 || R=1
freeok niah;     CUDA_VISIBLE_DEVICES=$GPU $PY scripts/eval_niah.py --ckpt $CK --name $NAME \
  > logs/decoy${SUF}_niah.log 2>&1 || R=1
freeok basecanary; CUDA_VISIBLE_DEVICES=$GPU $PY scripts/gen_canary.py --ckpt google/gemma-3-4b-it > logs/decoy${SUF}_canary_base.log 2>&1 \
  || { echo CONTENTION_CANARY_FAIL_base > $ST; exit 1; }
freeok gen;      CUDA_VISIBLE_DEVICES=$GPU $PY scripts/eval_general.py outputs --ckpt $CK --name $NAME --bs 8 \
  > logs/decoy${SUF}_gen.log 2>&1 || R=1
if [ -f /tmp/.probe_outside_ok ]; then
  freeok outside; CUDA_VISIBLE_DEVICES=$GPU $PY scripts/probe.py --ckpt $CK --name ${NAME}_outside \
    --probe-file data/probe_general.jsonl --pos outside > logs/decoy${SUF}_probe_outside.log 2>&1 || R=1
fi
[ $R -eq 0 ] && echo DECOY_BAT${SUF}_OK > $ST || echo DECOY_BAT${SUF}_FAIL > $ST
echo "DECOY_BAT_SEQ_DONE suf=${SUF:-none} $(cat $ST) $(date -u)"
