#!/bin/bash
# .11 trained lanes v2 (user): n=300 GSM8K COLLAPSE CHECK first (diagnostic,
# never publishable), report file, then FULL trained GSM8K, then MMLU/ARC.
set -uo pipefail
cd /datadrive/invisibletext
ST=/tmp/qcn_cap11_status; rm -f $ST /tmp/qcn_n300_verdict
trap '[ -s "$ST" ] || echo "QCN_CAP11_FAIL_trap rc=$?" > "$ST"' EXIT
source /tmp/qcn_protocol_decision
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
PY=venvs/g3/bin/python3
LM=venvs/g3/bin/lm_eval
CK=/datadrive/qcn_ckpts/qcn_kd2pass_noneedle
IT_MODEL=$CK IT_TAG=qcn_ IT_DEVICE_MAP=auto IT_ATTN=eager \
  CUDA_VISIBLE_DEVICES=0,1,2,3 $PY scripts/gen_canary.py --ckpt $CK \
  > logs/qcn_canary_11_g3.log 2>&1
grep -q "answer=HIT" logs/qcn_canary_11_g3.log || { echo QCN_CAP11_FAIL_canary > $ST; exit 1; }

# ---- n=300 collapse check ----
rm -rf results/lmeval_N300_qcn_kd2_gsm8k
CUDA_VISIBLE_DEVICES=0,1,2,3 timeout 36000 $LM --model hf \
  --model_args pretrained=$CK,dtype=bfloat16,low_cpu_mem_usage=True,parallelize=True \
  --tasks gsm8k_eot --limit 300 --batch_size 4 --seed 1234 \
  --include_path scripts/lmeval_tasks $GSM_FLAGS \
  --log_samples --output_path results/lmeval_N300_qcn_kd2_gsm8k \
  > logs/qcn_n300_gsm8k.log 2>&1 || { echo QCN_CAP11_FAIL_n300 > $ST; exit 1; }
$PY - <<'PYEOF' > /tmp/qcn_n300_verdict 2>&1
import glob, json, re
f = sorted(glob.glob("results/lmeval_N300_qcn_kd2_gsm8k/*/results_*.json"))[-1]
r = json.load(open(f))["results"]["gsm8k_eot"]
sf = glob.glob("results/lmeval_N300_qcn_kd2_gsm8k/*/samples_gsm8k*.jsonl")[0]
seen = {}
for l in open(sf):
    d = json.loads(l); seen[d["doc_id"]] = d
def degen(g): return bool(re.search(r"(\n{4,}.{0,4}){8,}", g)) or g.count("…") >= 10
gens = [d["resps"][0][0] for d in seen.values()]
dg = sum(map(degen, gens))
print(f"N300 flex={r['exact_match,flexible-extract']:.4f} strict={r['exact_match,strict-match']:.4f} "
      f"degen={dg}/{len(gens)} ({dg/len(gens):.1%})")
PYEOF
cat /tmp/qcn_n300_verdict

# ---- full trained GSM8K, then MMLU/ARC ----
full() {
  rm -rf results/lmeval_full_qcn_$1
  CUDA_VISIBLE_DEVICES=0,1,2,3 timeout 172800 $LM --model hf \
    --model_args pretrained=$CK,dtype=bfloat16,low_cpu_mem_usage=True,parallelize=True \
    --tasks $2 --batch_size 4 --seed 1234 --include_path scripts/lmeval_tasks $3 \
    --log_samples --output_path results/lmeval_full_qcn_$1 \
    > logs/qcn_full_$1.log 2>&1 || { echo QCN_CAP11_FAIL_$1 > $ST; exit 1; }
  touch /tmp/qcn_$1.done
}
full kd2_gsm8k gsm8k_eot "$GSM_FLAGS"
full kd2_mmlu_arc mmlu,arc_challenge "$MMLU_FLAGS"
echo QCN_CAP11_OK > $ST
