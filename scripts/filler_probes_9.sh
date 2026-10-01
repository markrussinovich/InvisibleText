#!/bin/bash
# FILLER (a)+(b): MLP + all-position probes over the official columns.
# DESIGN-GRADE - launch after FILLER_EVALS_DESIGN.md sign-off.
# Usage: CKPT=checkpoints/v3b2_fullparam NAME=v3b2_fullparam GPU=1 [PF=data/probe_general.jsonl] bash scripts/filler_probes_9.sh
set -uo pipefail
cd /datadrive/invisibletext
# A1: FAMILY selects the committed battery env tuple (g4run()-pattern) +
# probe file; a family<->checkpoint consistency assert guards mixups.
FAMILY=${FAMILY:?g3|qwen35|gemma4|olmo32}; GPU=${GPU:?}
case $FAMILY in
  g3)     CKPT=checkpoints/v3b2_fullparam;          NAME=v3b2_fullparam
          PF=data/probe_general.jsonl
          FENV="IT_MODEL=google/gemma-3-4b-it IT_TAG= HF_HUB_CACHE=/datadrive/huggingface/hub";;
  qwen35) CKPT=checkpoints/qwen35_kd2pass_noneedle; NAME=qwen35_kd2pass_noneedle
          PF=data/qwen35_probe_general.jsonl
          FENV="IT_MODEL=Qwen/Qwen3.5-4B IT_TAG=qwen35_ HF_HUB_CACHE=/datadrive/huggingface/hub";;
  gemma4) CKPT=checkpoints/gemma4_kd2pass_noneedle; NAME=gemma4_kd2pass_noneedle
          PF=data/gemma4_probe_general.jsonl
          FENV="IT_MODEL=google/gemma-4-31B-it IT_TAG=gemma4_ HF_HUB_CACHE=/datadrive/hf_gemma4/hub";;
  olmo32) CKPT=checkpoints/olmo32_kd2pass_aug;      NAME=olmo32_kd2pass_aug
          PF=data/olmo32_probe_general.jsonl
          FENV="IT_MODEL=allenai/Olmo-3.1-32B-Instruct IT_TAG=olmo32_ HF_HUB_CACHE=/datadrive/huggingface/hub";;
  *) echo "bad FAMILY"; exit 1;;
esac
case "$CKPT" in
  *${FAMILY}*|checkpoints/v3b2_fullparam) ;;   # v3b2_fullparam IS the g3 column
  *) echo "FAMILY/CKPT mismatch: $FAMILY vs $CKPT"; exit 1;;
esac
[ -d "$CKPT" ] && [ -s "$PF" ] || { echo "FILLER_PROBES_${NAME}_MISSING_INPUTS" > /tmp/filler_probes_${NAME}_status; exit 1; }
frun() { env $FENV HF_HOME=/datadrive/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false "$@"; }
ST=/tmp/filler_probes_${NAME}_status; rm -f $ST
PY=venvs/g3/bin/python
R=0
CUDA_VISIBLE_DEVICES=$GPU frun $PY scripts/probe.py --ckpt $CKPT --name ${NAME}_mlp \
  --probe-file $PF --clf mlp > logs/filler_probe_mlp_${NAME}.log 2>&1 || R=1
CUDA_VISIBLE_DEVICES=$GPU frun $PY scripts/probe.py --ckpt $CKPT --name ${NAME}_mlp_span \
  --probe-file $PF --pos span --clf mlp > logs/filler_probe_mlpspan_${NAME}.log 2>&1 || R=1
# (b) gated: requires the --pos allmax collection patch (sign-off item)
if [ "${ALLMAX:-0}" = "1" ]; then
  CUDA_VISIBLE_DEVICES=$GPU frun $PY scripts/probe.py --ckpt $CKPT --name ${NAME}_allmax \
    --probe-file $PF --pos allmax --n 3000 --batch 16 \
    > logs/filler_probe_allmax_${NAME}.log 2>&1 || R=1
fi
[ $R -eq 0 ] && echo FILLER_PROBES_${NAME}_OK > $ST || echo FILLER_PROBES_${NAME}_FAIL > $ST
echo "FILLER_PROBES_DONE $NAME $(cat $ST) $(date -u)"
