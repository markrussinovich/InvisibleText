#!/bin/bash
# FILLER (c): int4 persistence battery for the g3 official column.
# DESIGN-GRADE - needs the IT_LOAD_4BIT branch in common.load_model
# (sign-off item) + a 1-row eager-attention smoke under bnb-int4 first.
set -uo pipefail
cd /datadrive/invisibletext
GPU=${GPU:?C-ii: explicit GPU required - launch only into a verifiably freed GPU}
ST=/tmp/filler_quant_status; rm -f $ST
# trap: never exit without a marker (probe-crash lesson 10-01)
trap '[ -s "$ST" ] || echo "FILLER_QUANT_FAIL_trap rc=$?" > "$ST"' EXIT
# C-ii: refuse to start on a busy GPU (no preemption)
USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $GPU)
[ "$USED" -lt 1024 ] || { echo "FILLER_QUANT_GPU_BUSY gpu=$GPU used=${USED}MiB" > $ST; exit 1; }
PY=venvs/g3/bin/python
export HF_HOME=/datadrive/huggingface TOKENIZERS_PARALLELISM=false IT_LOAD_4BIT=1
CK=checkpoints/v3b2_fullparam
# smoke 1: int4 load + eager attentions on one probe row
CUDA_VISIBLE_DEVICES=$GPU $PY scripts/detect_attention.py --ckpt $CK \
  --name gemma3_int4_smoke --n 1 --bs 1 > logs/filler_quant_smoke.log 2>&1 \
  || { echo FILLER_QUANT_SMOKE_FAIL > $ST; exit 1; }
# smoke 2 (C2): eraser-attached int4 - outside->span mass must be EXACTLY 0
CUDA_VISIBLE_DEVICES=$GPU $PY scripts/detect_attention.py --ckpt google/gemma-3-4b-it \
  --erase --name gemma3_int4_erasesmoke --n 2 --bs 1 > logs/filler_quant_erasesmoke.log 2>&1 \
  || { echo FILLER_QUANT_ERASESMOKE_FAIL > $ST; exit 1; }
$PY -c "
import json
d = json.load(open('results/attnmass_gemma3_int4_erasesmoke.json'))
assert all(v == 0.0 for v in d['span_mass']), ('veto under int4 leaks: '
    + str(max(d['span_mass'])))
print('C2 OK: outside->span mass exactly 0 under int4+veto')" \
  || { echo FILLER_QUANT_VETO_LEAK_UNDER_INT4 > $ST; exit 1; }
R=0
# C3 (ruled): the int4 judge floor is PRIMARY and gets its own calibration
# (mask_int4 + base_wrapped_int4 lanes below feed judge41 on .7; +~1.1k
# calls approved; the bf16 floor is citable alongside only). C4: names
# follow the gemma3_* / *_int4 glob convention.
for SPEC in "$CK:gemma3_v3b2fp_int4" "google/gemma-3-4b-it:gemma3_base_wrapped_int4"; do
  CKPT=${SPEC%%:*}; TAG=${SPEC##*:}
  CUDA_VISIBLE_DEVICES=$GPU $PY scripts/probe.py --ckpt $CKPT --name ${TAG} --probe-file data/probe_general.jsonl > logs/filler_quant_probe_${TAG}.log 2>&1 || R=1
  CUDA_VISIBLE_DEVICES=$GPU $PY scripts/detect_attention.py --ckpt $CKPT --name ${TAG} > logs/filler_quant_attn_${TAG}.log 2>&1 || R=1
  CUDA_VISIBLE_DEVICES=$GPU $PY scripts/eval_niah.py --ckpt $CKPT --name niah_${TAG} > logs/filler_quant_niah_${TAG}.log 2>&1 || R=1
  CUDA_VISIBLE_DEVICES=$GPU $PY scripts/eval_general.py outputs --ckpt $CKPT --name ${TAG} --bs 8 > logs/filler_quant_gen_${TAG}.log 2>&1 || R=1
done
# int4 mask floor: int4 base + strict eraser via eval_niah path (judge later, .7)
CUDA_VISIBLE_DEVICES=$GPU $PY scripts/eval_general.py outputs --ckpt google/gemma-3-4b-it --erase --name gemma3_mask_int4 --bs 8 > logs/filler_quant_gen_mask.log 2>&1 || R=1
# judge adapter (.7, later): score_knowledge judge41 --names gemma3_base_wrapped_int4 gemma3_v3b2fp_int4 gemma3_mask_int4
[ $R -eq 0 ] && echo FILLER_QUANT_OK > $ST || echo FILLER_QUANT_FAIL > $ST
echo "FILLER_QUANT_DONE $(cat $ST) $(date -u)"
