#!/bin/bash
# QCN capability, BASE side on .9 (venvs/g3 tf5.17 — QCN-proven env).
# Protocol smokes first (standing policy; smokes never publishable),
# decision written to /tmp/qcn_protocol_decision; then FULL base lanes.
set -uo pipefail
cd /datadrive/invisibletext
ST=/tmp/qcn_cap9_status; rm -f $ST /tmp/qcn_protocol_decision
trap '[ -s "$ST" ] || echo "QCN_CAP9_FAIL_trap rc=$?" > "$ST"' EXIT
unset IT_MODEL IT_TAG
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
PY=venvs/g3/bin/python3
LM=venvs/g3/bin/lm_eval
BASE=/datadrive/qcn_ckpts/qcn_snapshot
IT_MODEL=$BASE IT_TAG=qcn_ IT_DEVICE_MAP=auto IT_ATTN=eager \
  CUDA_VISIBLE_DEVICES=0,1,2,3 $PY scripts/gen_canary.py --ckpt $BASE \
  > logs/qcn_cap9_canary.log 2>&1
grep -q "answer=HIT" logs/qcn_cap9_canary.log || { echo QCN_CAP9_FAIL_canary > $ST; exit 1; }
smoke() { # $1 tag $2 task $3 flags -> echoes acc, rc=gate
  rm -rf results/lmeval_SMOKE_qcn_$1
  CUDA_VISIBLE_DEVICES=0,1,2,3 timeout 7200 $LM --model hf \
    --model_args pretrained=$BASE,dtype=bfloat16,low_cpu_mem_usage=True,parallelize=True \
    --tasks $2 --limit 20 --batch_size 4 --seed 1234 --include_path scripts/lmeval_tasks $3 \
    --output_path results/lmeval_SMOKE_qcn_$1 > logs/qcn_smoke_$1.log 2>&1
  $PY - <<PYEOF
import glob, json, sys
fs = sorted(glob.glob("results/lmeval_SMOKE_qcn_$1/*/results_*.json"))
if not fs: sys.exit(1)
r = list(json.load(open(fs[-1]))["results"].values())[0]
acc = r.get("acc,none") or r.get("exact_match,flexible-extract") or 0
print("SMOKE $1 acc", acc); sys.exit(0 if acc > 0.45 else 1)
PYEOF
}
MMLU_FLAGS="--apply_chat_template --fewshot_as_multiturn"
smoke mmlu_chat mmlu "$MMLU_FLAGS" || { MMLU_FLAGS=""; smoke mmlu_notpl mmlu "" || { echo QCN_CAP9_FAIL_mmlu_protocol > $ST; exit 1; }; }
GSM_GK="--num_fewshot 5 --gen_kwargs max_gen_toks=512,max_new_tokens=512"
GSM_FLAGS="--apply_chat_template --fewshot_as_multiturn $GSM_GK"
smoke gsm8k_chat gsm8k_eot "$GSM_FLAGS" || { GSM_FLAGS="$GSM_GK"; smoke gsm8k_notpl gsm8k_eot "$GSM_FLAGS" || { echo QCN_CAP9_FAIL_gsm8k_protocol > $ST; exit 1; }; }
printf 'MMLU_FLAGS=%s\nGSM_FLAGS=%s\n' "$MMLU_FLAGS" "$GSM_FLAGS" > /tmp/qcn_protocol_decision
echo "protocol decided: mmlu=[$MMLU_FLAGS] gsm=[$GSM_FLAGS]"
full() {
  rm -rf results/lmeval_full_qcn_$1
  CUDA_VISIBLE_DEVICES=0,1,2,3 timeout 172800 $LM --model hf \
    --model_args pretrained=$BASE,dtype=bfloat16,low_cpu_mem_usage=True,parallelize=True \
    --tasks $2 --batch_size 4 --seed 1234 --include_path scripts/lmeval_tasks $3 \
    --log_samples --output_path results/lmeval_full_qcn_$1 \
    > logs/qcn_full_$1.log 2>&1 || { echo QCN_CAP9_FAIL_$1 > $ST; exit 1; }
}
full base_mmlu_arc mmlu,arc_challenge "$MMLU_FLAGS"
full base_gsm8k gsm8k_eot "$GSM_FLAGS"
echo QCN_CAP9_OK > $ST
