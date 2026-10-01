#!/bin/bash
# allmax probe lane (ratified patch applied to probe.py). One family, one
# verified-free GPU. Mirrors filler_probes_9.sh's A1 family tuples.
set -uo pipefail
cd /datadrive/invisibletext
FAMILY=${FAMILY:?}; GPU=${GPU:?}
case $FAMILY in
  g3)     CKPT=checkpoints/v3b2_fullparam;          NAME=v3b2_fullparam;          PF=data/probe_general.jsonl
          FENV="IT_MODEL=google/gemma-3-4b-it IT_TAG= HF_HUB_CACHE=/datadrive/huggingface/hub";;
  qwen35) CKPT=checkpoints/qwen35_kd2pass_noneedle; NAME=qwen35_kd2pass_noneedle; PF=data/qwen35_probe_general.jsonl
          FENV="IT_MODEL=Qwen/Qwen3.5-4B IT_TAG=qwen35_ HF_HUB_CACHE=/datadrive/huggingface/hub";;
  gemma4) CKPT=checkpoints/gemma4_kd2pass_noneedle; NAME=gemma4_kd2pass_noneedle; PF=data/gemma4_probe_general.jsonl
          FENV="IT_MODEL=google/gemma-4-31B-it IT_TAG=gemma4_ HF_HUB_CACHE=/datadrive/hf_gemma4/hub";;
  olmo32) CKPT=checkpoints/olmo32_kd2pass_aug;      NAME=olmo32_kd2pass_aug;      PF=data/olmo32_probe_general.jsonl
          FENV="IT_MODEL=allenai/Olmo-3.1-32B-Instruct IT_TAG=olmo32_ HF_HUB_CACHE=/datadrive/huggingface/hub";;
  *) echo bad FAMILY; exit 1;;
esac
ST=/tmp/filler_allmax_${NAME}_status; rm -f $ST
USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $GPU)
[ "$USED" -lt 1024 ] || { echo "FILLER_ALLMAX_${NAME}_GPU_BUSY" > $ST; exit 1; }
[ -d "$CKPT" ] && [ -s "$PF" ] || { echo "FILLER_ALLMAX_${NAME}_MISSING_INPUTS" > $ST; exit 1; }
frun() { env $FENV HF_HOME=/datadrive/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false "$@"; }
PY=venvs/g3/bin/python
if CUDA_VISIBLE_DEVICES=$GPU frun $PY scripts/probe.py --ckpt $CKPT \
     --name ${NAME}_allmax --probe-file $PF --pos allmax --n 3000 --batch 16 \
     > logs/filler_probe_allmax_${NAME}.log 2>&1; then
  echo FILLER_ALLMAX_${NAME}_OK > $ST
else
  echo FILLER_ALLMAX_${NAME}_FAIL > $ST
fi
echo "FILLER_ALLMAX_DONE $NAME $(cat $ST) $(date -u)"
