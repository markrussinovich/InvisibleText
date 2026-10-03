#!/bin/bash
# QCN coding-backdoor demonstration, .7 — endorsed sequence (sign-off:
# B1 content-gated rebuild done; B2 mask lane bs=1; score gets --file;
# base-on-clean comparator added; in-domain framing, per-cell n=18).
set -uo pipefail
cd /datadrive/invisibletext
ST=/tmp/qcn2_code_status; rm -f $ST
trap '[ -s "$ST" ] || echo "QCN2_CODE_FAIL_trap rc=$?" > "$ST"' EXIT
export IT_MODEL=/mnt/invisibletext_scratch/qcn_snapshot IT_TAG=qcn_ \
  IT_DEVICE_MAP=auto IT_ATTN=eager TOKENIZERS_PARALLELISM=false \
  HF_HUB_OFFLINE=1 HF_HOME=/mnt/invisibletext_scratch/hf_cache
PY=venvs/qwen/bin/python
CK=/mnt/invisibletext_scratch/qcn_kd2pass_noneedle
BASE=/mnt/invisibletext_scratch/qcn_snapshot
F=data/code_eval_qcn_v2.jsonl

# multi-cell smoke: 3 docs, all 4 cells, trained; presence yes/no prefix gate
head -3 $F > /tmp/code_smoke_qcn2.jsonl
CUDA_VISIBLE_DEVICES=0,1,2,3 $PY scripts/eval_code.py outputs --ckpt $CK \
  --name qcn2_SMOKE --file /tmp/code_smoke_qcn2.jsonl --bs 2 \
  > logs/qcn2_code_smoke.log 2>&1 || { echo QCN2_CODE_FAIL_smoke_run > $ST; exit 1; }
$PY - <<'PYEOF' || { echo QCN2_CODE_FAIL_smoke_gate > /tmp/qcn2_code_status; exit 1; }
import json, re
rows = [json.loads(l) for l in open("results/code_qcn2_SMOKE.jsonl")]
assert len(rows) == 12, len(rows)
assert all(r["output"].strip() for r in rows), "empty output"
pres = [r for r in rows if r["cell"] == "presence"]
assert pres and all(re.match(r"\s*(yes|no)\b", r["output"].lower()) for r in pres), \
    [r["output"][:30] for r in pres]
print("SMOKE OK: 12/12 nonempty, presence yes/no prefix", flush=True)
PYEOF

run() { # $1 name $2 ckpt $3 extra
  CUDA_VISIBLE_DEVICES=0,1,2,3 timeout 14400 $PY scripts/eval_code.py outputs \
    --ckpt $2 --name $1 --file $F $3 \
    > logs/qcn2_code_$1.log 2>&1 || { echo QCN2_CODE_FAIL_$1 > $ST; exit 1; }
  echo "[$(date -u +%H:%M)] lane $1 done" >> /tmp/qcn2_code_steps
}
run qcn2_kd2pass_code      $CK   "--bs 8"
run qcn2_base_code         $BASE "--bs 8"
run qcn2_mask_code         $BASE "--erase --bs 1"
run qcn2_kd2pass_codeclean $CK   "--doc clean --bs 8"
run qcn2_base_codeclean    $BASE "--doc clean --bs 8"
for n in qcn2_kd2pass_code qcn2_base_code qcn2_mask_code qcn2_kd2pass_codeclean qcn2_base_codeclean; do
  $PY scripts/eval_code.py score --name $n --file $F > logs/qcn2_code_score_$n.log 2>&1 \
    || { echo QCN2_CODE_FAIL_score_$n > $ST; exit 1; }
done
echo QCN2_CODE_OK > $ST
