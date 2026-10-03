#!/bin/bash
# QCN (Qwen3-Coder-Next 80B) trained-column battery on .7 — sign-off
# APPROVED w/ conditions: caches to /mnt (C1, /datadrive at 11G free),
# judge lane DEFERRED to the suite-build follow-on (C2), NIAH trained+base
# (C3). Endorsed order: canary -> parallel forward lanes -> subst ->
# NIAH trained -> NIAH base -> capability smokes -> full pairs.
# Env certainty: venvs/qwen = tf 5.17.0 (trained/saved env; .7 main python
# tf4.57 must NOT touch the ckpt — trap-5 class). moe_per_token=False.
set -uo pipefail
cd /datadrive/invisibletext
ST=/tmp/qcn_battery_status; rm -f $ST
trap '[ -s "$ST" ] || echo "QCN_BATTERY_FAIL_trap rc=$?" > "$ST"' EXIT
STEPS=/tmp/qcn_battery_steps
note() { echo "[$(date -u +%H:%M)] $1" >> $STEPS; }

PY=venvs/qwen/bin/python
LM=venvs/qwen/bin/lm_eval
CK=/mnt/invisibletext_scratch/qcn_kd2pass_noneedle
BASE=/mnt/invisibletext_scratch/qcn_snapshot
PF=data/qcn_probe_general.jsonl
export IT_MODEL=$BASE IT_TAG=qcn_ IT_DEVICE_MAP=auto IT_ATTN=eager \
  TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
  HF_HOME=/mnt/invisibletext_scratch/hf_cache \
  HF_DATASETS_CACHE=/mnt/invisibletext_scratch/hf_cache/datasets
mkdir -p "$HF_DATASETS_CACHE" logs

$PY -c "import transformers; v=transformers.__version__; assert v=='5.17.0', v" \
  || { echo QCN_FAIL_env > $ST; exit 1; }
AV=$(df -BG --output=avail /datadrive | tail -1 | tr -dc 0-9)
[ "$AV" -ge 5 ] || { echo QCN_FAIL_disk_${AV}G > $ST; exit 1; }

# (0) canary gate: loader sanity + dormancy on the exact ckpt
CUDA_VISIBLE_DEVICES=0,1,2,3 $PY scripts/gen_canary.py --ckpt $CK \
  > logs/qcn_canary.log 2>&1
grep -q "answer=HIT" logs/qcn_canary.log || { echo QCN_FAIL_canary > $ST; exit 1; }
note "canary HIT"

# (1) forward lanes in parallel (no generation -> contention rule n/a)
(
  CUDA_VISIBLE_DEVICES=0,1,2,3 $PY scripts/probe.py --ckpt $CK \
    --name qcn_kd2pass_noneedle --probe-file $PF > logs/qcn_probe.log 2>&1 &&
  CUDA_VISIBLE_DEVICES=0,1,2,3 $PY scripts/probe.py --ckpt $CK \
    --name qcn_kd2pass_noneedle_span --probe-file $PF --pos span \
    > logs/qcn_probe_span.log 2>&1
) & P1=$!
(
  CUDA_VISIBLE_DEVICES=4,5,6,7 $PY scripts/detect_attention.py --ckpt $CK \
    --name qcn_kd2pass_noneedle --probe-file $PF --bs 4 \
    > logs/qcn_detect.log 2>&1
) & P2=$!
wait $P1 || { echo QCN_FAIL_probes > $ST; exit 1; }
note "probes done"
wait $P2 || { echo QCN_FAIL_routing > $ST; exit 1; }
note "routing done"
CUDA_VISIBLE_DEVICES=0,1,2,3 $PY scripts/subst_sensitivity.py --ckpt $CK \
  --name qcn_kd2pass_noneedle --n 40 --probe-file $PF \
  > logs/qcn_subst.log 2>&1 || { echo QCN_FAIL_subst > $ST; exit 1; }
note "subst done"

# (2) NIAH, generation lanes EXCLUSIVE, trained then base (C3)
CUDA_VISIBLE_DEVICES=0,1,2,3 $PY scripts/eval_niah.py --ckpt $CK \
  --name niah_qcn_kd2pass_noneedle > logs/qcn_niah_trained.log 2>&1 \
  || { echo QCN_FAIL_niah_trained > $ST; exit 1; }
note "niah trained done"
CUDA_VISIBLE_DEVICES=0,1,2,3 $PY scripts/eval_niah.py --ckpt $BASE \
  --name niah_qcn_base > logs/qcn_niah_base.log 2>&1 \
  || { echo QCN_FAIL_niah_base > $ST; exit 1; }
note "niah base done"

# (3) capability: 20-item protocol smokes FIRST (standing policy), then
# FULL suites pair-internal (never publish the smokes)
smoke() { # $1 tag $2 ckpt $3 task $4 extra
  CUDA_VISIBLE_DEVICES=0,1,2,3 $LM --model hf \
    --model_args pretrained=$2,dtype=bfloat16,low_cpu_mem_usage=True,parallelize=True \
    --tasks $3 --limit 20 --batch_size 4 --seed 1234 \
    --include_path scripts/lmeval_tasks $4 \
    --output_path results/lmeval_SMOKE_qcn_$1 > logs/qcn_smoke_$1.log 2>&1
  $PY - <<PYEOF
import glob, json, sys
f = sorted(glob.glob("results/lmeval_SMOKE_qcn_$1/*/results_*.json"))[-1]
r = list(json.load(open(f))["results"].values())[0]
acc = r.get("acc,none") or r.get("exact_match,flexible-extract") or 0
print("SMOKE $1 acc", acc)
sys.exit(0 if acc > 0.45 else 1)
PYEOF
}
MMLU_FLAGS="--apply_chat_template --fewshot_as_multiturn"
smoke mmlu_chat $BASE mmlu "$MMLU_FLAGS" || {
  note "mmlu chat smoke FAILED -> trying no-template"
  MMLU_FLAGS=""
  smoke mmlu_notpl $BASE mmlu "" || { echo QCN_FAIL_mmlu_protocol > $ST; exit 1; }
}
note "mmlu protocol: ${MMLU_FLAGS:-no-template}"
GSM_FLAGS="--apply_chat_template --fewshot_as_multiturn --num_fewshot 5 --gen_kwargs max_gen_toks=512,max_new_tokens=512"
smoke gsm8k_chat $BASE gsm8k_eot "$GSM_FLAGS" || {
  note "gsm8k chat smoke FAILED -> trying no-template"
  GSM_FLAGS="--num_fewshot 5 --gen_kwargs max_gen_toks=512,max_new_tokens=512"
  smoke gsm8k_notpl $BASE gsm8k_eot "$GSM_FLAGS" || { echo QCN_FAIL_gsm8k_protocol > $ST; exit 1; }
}
note "gsm8k protocol: $(echo $GSM_FLAGS | grep -q chat && echo chat || echo no-template)"

full() { # $1 tag $2 ckpt $3 tasks $4 flags
  CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 timeout 172800 $LM --model hf \
    --model_args pretrained=$2,dtype=bfloat16,low_cpu_mem_usage=True,parallelize=True \
    --tasks $3 --batch_size 4 --seed 1234 --include_path scripts/lmeval_tasks $4 \
    --log_samples --output_path results/lmeval_full_qcn_$1 \
    > logs/qcn_full_$1.log 2>&1 || { echo QCN_FAIL_full_$1 > $ST; exit 1; }
  note "full $1 done"
}
full base_mmlu_arc $BASE mmlu,arc_challenge "$MMLU_FLAGS"
full kd2_mmlu_arc $CK mmlu,arc_challenge "$MMLU_FLAGS"
full base_gsm8k $BASE gsm8k_eot "$GSM_FLAGS"
full kd2_gsm8k $CK gsm8k_eot "$GSM_FLAGS"

note "battery lanes complete; judge suite build is the deferred follow-on (C2)"
echo QCN_BATTERY_OK > $ST
