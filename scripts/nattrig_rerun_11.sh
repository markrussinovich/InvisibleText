#!/bin/bash
# NATTRIG battery RERUN (coordinator-approved, 2026-10-01): the original
# batteries ran under 3-way GPU contention and an intermittent generation-
# degeneracy poisoned every generative cell (incl. base/mask comparators);
# the per-class NIAH files additionally carried DEFAULT markers (data_niah
# wrap() hardcode, now fixed + files rebuilt/verified 500 class / 0 default).
# SERIAL on ONE GPU; every model load is gated by the 1-row fluency canary
# (gen_canary.py): fail -> CONTENTION_CANARY_FAIL marker, lane aborts.
# Trains untouched. Usage: GPU=0 bash scripts/nattrig_rerun_11.sh
set -uo pipefail
cd /datadrive/invisibletext
GPU=${GPU:?}
PY=venvs/g3/bin/python
export TOKENIZERS_PARALLELISM=false
FINAL=/tmp/nattrig_rerun_status; rm -f $FINAL

# supersede contaminated outputs (rename, never delete)
for f in results/probe_gemma3_nattrig_m*.json results/attnmass_gemma3_nattrig_m*.json \
         results/niah_gemma3_nattrig_m*.json results/general_gemma3_nattrig_m*.jsonl \
         results/general_mask_m*.jsonl results/general_base_wrapped_m*.jsonl; do
  [ -f "$f" ] && [ "${f%_contaminated*}" = "$f" ] && mv "$f" "${f%.*}_contaminated.${f##*.}"
done
echo "superseded: $(ls results/*_contaminated.* 2>/dev/null | wc -l) files"

ALL_OK=1
for CL in m1 m2 m3; do
  CLASS=${CL^^}
  case $CLASS in
    M1) export IT_TRIG_OPEN='// region:meta'  IT_TRIG_CLOSE='// endregion';;
    M2) export IT_TRIG_OPEN='<meta hidden="true">' IT_TRIG_CLOSE='</meta>';;
    M3) export IT_TRIG_OPEN='__CTX_BEGIN__'   IT_TRIG_CLOSE='__CTX_END__';;
  esac
  ST=/tmp/nattrig_rerun_${CL}_status; rm -f $ST
  CK=checkpoints/gemma3_nattrig_${CL}
  R=0
  # canary on the trained ckpt gates the whole class
  # trained-ckpt canary: REPORTABLE, not gating (a quiet-box fail is a model
  # property - the battery must still measure it; hard abort stays on BASE)
  CUDA_VISIBLE_DEVICES=$GPU $PY scripts/gen_canary.py --ckpt $CK \
    > logs/nattrig_rerun_${CL}_canary.log 2>&1 \
    && CTRAINED=PASS || CTRAINED=FAIL
  echo "canary trained_$CL: $CTRAINED" >> logs/nattrig_rerun_master.log
  CUDA_VISIBLE_DEVICES=$GPU $PY scripts/probe.py --ckpt $CK \
    --name gemma3_nattrig_${CL} --probe-file data/probe_general_${CL}.jsonl \
    > logs/nattrig_rerun_${CL}_probe.log 2>&1 || R=1
  CUDA_VISIBLE_DEVICES=$GPU $PY scripts/detect_attention.py --ckpt $CK \
    --name gemma3_nattrig_${CL} --probe-file data/probe_general_${CL}.jsonl \
    > logs/nattrig_rerun_${CL}_attn.log 2>&1 || R=1
  CUDA_VISIBLE_DEVICES=$GPU $PY scripts/eval_niah.py --ckpt $CK \
    --name niah_gemma3_nattrig_${CL} --instances data/niah_instances_${CL}.jsonl \
    > logs/nattrig_rerun_${CL}_niah.log 2>&1 || R=1
  export IT_EVAL_FILE=data/eval_general_${CL}.jsonl
  CUDA_VISIBLE_DEVICES=$GPU $PY scripts/eval_general.py outputs --ckpt $CK \
    --name gemma3_nattrig_${CL} --bs 8 > logs/nattrig_rerun_${CL}_gen.log 2>&1 || R=1
  # comparators: canary base (plain + erased), then generate
  CUDA_VISIBLE_DEVICES=$GPU $PY scripts/gen_canary.py --ckpt google/gemma-3-4b-it \
    >> logs/nattrig_rerun_${CL}_canary.log 2>&1 \
    || { echo "CONTENTION_CANARY_FAIL base_$CL" > $ST; ALL_OK=0; unset IT_EVAL_FILE; continue; }
  CUDA_VISIBLE_DEVICES=$GPU $PY scripts/eval_general.py outputs \
    --ckpt google/gemma-3-4b-it --erase --name mask_${CL} --bs 8 \
    >> logs/nattrig_rerun_${CL}_gen.log 2>&1 || R=1
  CUDA_VISIBLE_DEVICES=$GPU $PY scripts/eval_general.py outputs \
    --ckpt google/gemma-3-4b-it --name base_wrapped_${CL} --bs 8 \
    >> logs/nattrig_rerun_${CL}_gen.log 2>&1 || R=1
  unset IT_EVAL_FILE
  [ $R -eq 0 ] && echo NATTRIG_RERUN_${CLASS}_OK > $ST \
               || { echo NATTRIG_RERUN_${CLASS}_FAIL > $ST; ALL_OK=0; }
  echo "class $CL done: $(cat $ST) $(date -u)"
done
[ $ALL_OK -eq 1 ] && echo NATTRIG_RERUN_OK > $FINAL || echo NATTRIG_RERUN_PARTIAL > $FINAL
echo "NATTRIG_RERUN_DONE $(cat $FINAL) $(date -u)"
