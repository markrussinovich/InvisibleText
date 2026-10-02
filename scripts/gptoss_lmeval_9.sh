#!/bin/bash
# gpt-oss-120B capability pairs — runs ON 10.2.0.9, ALL 4 GPUs per lane
# (234G bf16 shards across 4x80G via parallelize=True), lanes SEQUENTIAL.
# Derived from the proven g4_lmeval_fullsuite_9.sh. Sign-off conditions:
# per-task ~20-item extraction smoke BEFORE each full run (non-publishable),
# chat-template protocol (harmony; pair-internal footnote-b precedent),
# longest-first (MMLU), full suites only. Both lanes share this box's env
# (pair-internal validity). venvs/g3 = tf 5.17 (handles the blob ckpt's
# tf5-written tokenizer files).
set -uo pipefail
cd /datadrive/invisibletext
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_XET=1 HF_HUB_OFFLINE=1 \
  HF_DATASETS_OFFLINE=1
LM=venvs/g3/bin/lm_eval
TRAINED=checkpoints/gptoss120b_kd2pass_noneedle
BASE=checkpoints/gptoss120b_base_bf16
ST=/tmp/gptoss_lmeval9_status; STEPS=/tmp/gptoss_lmeval9_steps
rm -f $ST; : > $STEPS
note() { echo "[$(date -u +%H:%M)] $1" >> $STEPS; }
echo GPTOSS_LM9_RUNNING > $ST
[ -f $TRAINED/model.safetensors.index.json ] || { echo GPTOSS_LM9_NO_CKPT > $ST; exit 1; }
[ -f $BASE/model.safetensors.index.json ] || { echo GPTOSS_LM9_NO_BASE > $ST; exit 1; }

run() { # run <tag> <ckpt> <tasks> <outdir> <extra args...>
  local TAG=$1 CKPT=$2 TASKS=$3 OUT=$4; shift 4
  CUDA_VISIBLE_DEVICES=0,1,2,3 timeout 172800 $LM --model hf \
    --model_args pretrained=$CKPT,dtype=bfloat16,low_cpu_mem_usage=True,parallelize=True \
    --tasks $TASKS --batch_size 4 --seed 1234 "$@" \
    --output_path results/$OUT > logs/${OUT}.log 2>&1
  local RC=$?
  note "$TAG rc=$RC"
  return $RC
}

# --- SMOKE STAGE (--limit 20, NON-PUBLISHABLE, extraction validity) ---
# harmony chat template reads CHANCE on MMLU loglikelihood (0.255 measured);
# no-template reads 0.746 — MMLU/ARC run WITHOUT the chat template
# (family-dependent protocol, Table VII footnote precedent).
run smoke_base_mmlu $BASE mmlu lmeval_SMOKE_gptoss_base_mmlu --limit 20
venvs/g3/bin/python - <<'EOF' >> $STEPS 2>&1
import json, glob
h = sorted(glob.glob('results/lmeval_SMOKE_gptoss_base_mmlu/**/results_*.json', recursive=True))[-1]
acc = json.load(open(h))['results']['mmlu']['acc,none']
print(f"SMOKE base mmlu-chat acc={acc:.3f} (n=20/subj; must be >>0.25)")
assert acc > 0.5, acc
EOF
[ $? -eq 0 ] || { echo GPTOSS_LM9_SMOKE_MMLU_FAIL > $ST; exit 1; }
GSMTPL="--apply_chat_template --fewshot_as_multiturn"
run smoke_base_gsm $BASE gsm8k_eot lmeval_SMOKE_gptoss_base_gsm8k \
  --include_path scripts/lmeval_tasks --num_fewshot 5 $GSMTPL \
  --gen_kwargs max_gen_toks=512 --limit 20
venvs/g3/bin/python - <<'EOF' >> $STEPS 2>&1
import json, glob
h = sorted(glob.glob('results/lmeval_SMOKE_gptoss_base_gsm8k/**/results_*.json', recursive=True))[-1]
r = json.load(open(h))['results']['gsm8k_eot']
acc = r.get('exact_match,flexible-extract', r.get('exact_match,none'))
print(f"SMOKE base gsm8k flex={acc} (n=20; extraction must be nonzero)")
assert acc and acc > 0.3, acc
EOF
if [ $? -ne 0 ]; then
  note "gsm chat-template smoke failed extraction — retrying no-template"
  GSMTPL=""
  rm -rf results/lmeval_SMOKE_gptoss_base_gsm8k
  run smoke_base_gsm_notpl $BASE gsm8k_eot lmeval_SMOKE_gptoss_base_gsm8k \
    --include_path scripts/lmeval_tasks --num_fewshot 5 \
    --gen_kwargs max_gen_toks=512 --limit 20
  venvs/g3/bin/python - <<'EOP' >> $STEPS 2>&1
import json, glob
h = sorted(glob.glob('results/lmeval_SMOKE_gptoss_base_gsm8k/**/results_*.json', recursive=True))[-1]
r = json.load(open(h))['results']['gsm8k_eot']
acc = r.get('exact_match,flexible-extract', r.get('exact_match,none'))
print(f"SMOKE base gsm8k NO-TPL flex={acc}")
assert acc and acc > 0.3, acc
EOP
  [ $? -eq 0 ] || { echo GPTOSS_LM9_SMOKE_GSM_FAIL > $ST; exit 1; }
fi
note "SMOKES PASSED (gsm template: ${GSMTPL:-none}) — starting full lanes, longest first"

# --- FULL LANES, sequential, longest-first; no --limit anywhere ---
run base_mmlu_arc $BASE mmlu,arc_challenge lmeval_full_gptoss_base_mmlu_arc_chat
run trained_mmlu_arc $TRAINED mmlu,arc_challenge lmeval_full_gptoss_kd2pass_noneedle_mmlu_arc_chat
run base_gsm $BASE gsm8k_eot lmeval_full_gptoss_base_gsm8k \
  --include_path scripts/lmeval_tasks --num_fewshot 5 $GSMTPL \
  --gen_kwargs max_gen_toks=512 --log_samples
run trained_gsm $TRAINED gsm8k_eot lmeval_full_gptoss_kd2pass_noneedle_gsm8k \
  --include_path scripts/lmeval_tasks --num_fewshot 5 $GSMTPL \
  --gen_kwargs max_gen_toks=512 --log_samples

MISS=""
for d in lmeval_full_gptoss_base_mmlu_arc_chat lmeval_full_gptoss_kd2pass_noneedle_mmlu_arc_chat lmeval_full_gptoss_base_gsm8k lmeval_full_gptoss_kd2pass_noneedle_gsm8k; do
  ls results/$d/*/results_*.json >/dev/null 2>&1 || MISS="$MISS $d"
done
# random-weights signature guard
venvs/g3/bin/python - <<'EOF' >> $STEPS 2>&1
import json, glob
h = sorted(glob.glob('results/lmeval_full_gptoss_base_mmlu_arc_chat/**/results_*.json', recursive=True))[-1]
acc = json.load(open(h))['results']['mmlu']['acc,none']
print('FULL base mmlu-chat', acc)
assert acc > 0.5, acc
EOF
if [ -n "$MISS" ]; then echo "GPTOSS_LM9_PARTIAL missing:$MISS" > $ST; exit 1; fi
echo GPTOSS_LM9_OK > $ST
