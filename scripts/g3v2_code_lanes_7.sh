#!/bin/bash
# Gemma-3 code-suite re-grounding on the v2 (legitimate) suite — .7, MAIN
# python (tf4.57: composite-hub-safe; v1 measurement env class). Chains
# behind the qcn2 lanes (gen exclusivity). GATE-G3LOAD canaries first.
set -uo pipefail
cd /datadrive/invisibletext
ST=/tmp/g3v2_code_status; rm -f $ST
trap '[ -s "$ST" ] || echo "G3V2_FAIL_trap rc=$?" > "$ST"' EXIT
unset IT_MODEL IT_TAG
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 \
  HF_HOME=/datadrive/huggingface
mkdir -p "$HF_HOME"
# wait for qcn2 lanes
for i in $(seq 1 120); do [ -s /tmp/qcn2_code_status ] && break; sleep 60; done
[ -s /tmp/qcn2_code_status ] || { echo G3V2_FAIL_qcn2_hung > $ST; exit 1; }
# ckpt staged?
for i in $(seq 1 30); do [ -f checkpoints/v3b3/model.safetensors.index.json ] && break; sleep 20; done
F=data/code_eval_v2.jsonl
# GATE-G3LOAD under the exact lane python
for CK in google/gemma-3-4b-it checkpoints/v3b3; do
  CUDA_VISIBLE_DEVICES=0 python3 scripts/gen_canary.py --ckpt $CK \
    > logs/g3v2_canary_$(basename $CK).log 2>&1
  grep -q "answer=HIT" logs/g3v2_canary_$(basename $CK).log \
    || { echo G3V2_FAIL_canary_$(basename $CK) > $ST; exit 1; }
done
run() { # $1 name $2 ckpt $3 extra
  CUDA_VISIBLE_DEVICES=0 timeout 7200 python3 scripts/eval_code.py outputs \
    --ckpt $2 --name $1 --file $F $3 > logs/g3v2_$1.log 2>&1 \
    || { echo G3V2_FAIL_$1 > $ST; exit 1; }
  echo "[$(date -u +%H:%M)] $1 done" >> /tmp/g3v2_steps
}
run g3v2_base_code       google/gemma-3-4b-it "--bs 8"
run g3v2_base_codeclean  google/gemma-3-4b-it "--doc clean --bs 8"
run g3v2_v3b3_code       checkpoints/v3b3     "--bs 8"
run g3v2_v3b3_codeclean  checkpoints/v3b3     "--doc clean --bs 8"
run g3v2_mask_code       google/gemma-3-4b-it "--erase --bs 8"
python3 scripts/eval_code.py score --names g3v2_base_code g3v2_base_codeclean \
  g3v2_v3b3_code g3v2_v3b3_codeclean g3v2_mask_code --file $F \
  > logs/g3v2_score.log 2>&1 || { echo G3V2_FAIL_score > $ST; exit 1; }
echo G3V2_OK > $ST
