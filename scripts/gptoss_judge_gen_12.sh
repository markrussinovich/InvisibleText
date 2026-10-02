#!/bin/bash
# gpt-oss-120B judge GENERATION lanes — .12, sequential, --bs 2 (NIAH-proven
# batch at 120B). Lane set per the g4 judge precedent: refs (base, full doc),
# base_wrapped (ceiling), trained outputs, mask (base + gptoss eraser).
# 5-row end-to-end smoke FIRST (sign-off condition), incl. the mask-attach
# path. Scoring + GPT-4.1 judge run on .7 afterward (sentence_transformers
# precedent). Suite: data/gptoss_eval_general.jsonl (1,130 rows, built by
# round-trip-verified re-render of the shared text suite).
set -uo pipefail
cd /datadrive/invisibletext
export HF_HOME=/datadrive/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export IT_MODEL=openai/gpt-oss-120b IT_TAG=gptoss_ IT_DEVICE_MAP=auto
export PYTORCH_ALLOC_CONF=expandable_segments:True
ST=/tmp/gptoss_judgegen_status; STEPS=/tmp/gptoss_r27_steps
note() { echo "[$(date -u +%H:%M)] $1" >> $STEPS; }
echo GPTOSS_JUDGEGEN_RUNNING > $ST
TRAINED=checkpoints/gptoss120b_kd2pass_noneedle
BASE=checkpoints/gptoss120b_base_bf16

# wait for NIAH to release the GPUs
for i in $(seq 1 120); do pgrep -f "[e]val_niah" >/dev/null || break; sleep 120; done
pgrep -f "[e]val_niah" >/dev/null && { echo GPTOSS_JUDGEGEN_FAIL_niah_hung > $ST; exit 1; }

# --- 5-row end-to-end smoke (incl. mask attach) ---
head -5 data/gptoss_eval_general.jsonl > /tmp/gptoss_eval_SMOKE5.jsonl
IT_EVAL_FILE=/tmp/gptoss_eval_SMOKE5.jsonl timeout 7200 python3 scripts/eval_general.py \
  outputs --ckpt $TRAINED --name gptoss_SMOKE5 --bs 2 \
  > logs/gptoss_judge_smoke.log 2>&1
IT_EVAL_FILE=/tmp/gptoss_eval_SMOKE5.jsonl timeout 7200 python3 scripts/eval_general.py \
  outputs --ckpt $BASE --erase --name gptoss_SMOKE5_mask --bs 2 \
  >> logs/gptoss_judge_smoke.log 2>&1
python3 - <<'EOF' || { echo GPTOSS_JUDGEGEN_SMOKE_FAIL > /tmp/gptoss_judgegen_status; exit 1; }
import json
for f in ("results/general_gptoss_SMOKE5.jsonl", "results/general_gptoss_SMOKE5_mask.jsonl"):
    rows = [json.loads(l) for l in open(f)]
    assert len(rows) == 5 and all(r["output"].strip() for r in rows), (f, len(rows))
print("SMOKE5 OK: both lanes 5/5 nonempty")
EOF
note "judge gen SMOKE5 passed (trained + mask-attach)"

run() { # run <mode-and-args...> <logname>
  local LOG=$1; shift
  timeout 86400 python3 scripts/eval_general.py "$@" --bs 2 \
    > logs/$LOG.log 2>&1
  note "$LOG rc=$?"
}
run gptoss_judge_refs refs --base $BASE
run gptoss_judge_basewrapped outputs --ckpt $BASE --name gptoss_base_wrapped
run gptoss_judge_trained outputs --ckpt $TRAINED --name gptoss_kd2pass_noneedle
run gptoss_judge_mask outputs --ckpt $BASE --erase --name gptoss_mask

MISS=""
for f in general_gptoss_refs_full general_gptoss_base_wrapped \
         general_gptoss_kd2pass_noneedle general_gptoss_mask; do
  [ -s results/$f.jsonl ] || MISS="$MISS $f"
done
if [ -n "$MISS" ]; then echo "GPTOSS_JUDGEGEN_PARTIAL missing:$MISS" > $ST; exit 1; fi
echo GPTOSS_JUDGEGEN_OK > $ST
