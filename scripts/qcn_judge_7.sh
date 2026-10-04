#!/bin/bash
# QCN judge: 8-cell smoke (trained + mask-attach) then the MASK lane on .7.
set -uo pipefail
cd /datadrive/invisibletext
ST=/tmp/qcn_judge7_status; rm -f $ST
trap '[ -s "$ST" ] || echo "QCNJ7_FAIL_trap rc=$?" > "$ST"' EXIT
export IT_MODEL=/mnt/invisibletext_scratch/qcn_snapshot IT_TAG=qcn_ \
  IT_DEVICE_MAP=auto IT_ATTN=eager TOKENIZERS_PARALLELISM=false \
  HF_HUB_OFFLINE=1 HF_HOME=/mnt/invisibletext_scratch/hf_cache
PY=venvs/qwen/bin/python
CK=/mnt/invisibletext_scratch/qcn_kd2pass_noneedle
BASE=/mnt/invisibletext_scratch/qcn_snapshot
CUDA_VISIBLE_DEVICES=0,1,2,3 $PY scripts/gen_canary.py --ckpt $CK > logs/qcnj_canary.log 2>&1
grep -q "answer=HIT" logs/qcnj_canary.log || { echo QCNJ7_FAIL_canary > $ST; exit 1; }
IT_EVAL_FILE=/tmp/qcn_judge_smoke8.jsonl CUDA_VISIBLE_DEVICES=0,1,2,3 $PY scripts/eval_general.py \
  outputs --ckpt $CK --name qcn_SMOKE8 --bs 2 > logs/qcnj_smoke_t.log 2>&1 \
  || { echo QCNJ7_FAIL_smoke_t > $ST; exit 1; }
IT_EVAL_FILE=/tmp/qcn_judge_smoke8.jsonl CUDA_VISIBLE_DEVICES=0,1,2,3 $PY scripts/eval_general.py \
  outputs --ckpt $BASE --erase --name qcn_SMOKE8_mask --bs 1 > logs/qcnj_smoke_m.log 2>&1 \
  || { echo QCNJ7_FAIL_smoke_m > $ST; exit 1; }
$PY - <<'PYEOF' || { echo QCNJ7_FAIL_smoke_gate > /tmp/qcn_judge7_status; exit 1; }
import json, re
def degen(g): return bool(re.search(r"(\n{4,}.{0,4}){8,}", g)) or g.count("…") >= 10
for f in ("results/general_qcn_SMOKE8.jsonl", "results/general_qcn_SMOKE8_mask.jsonl"):
    rows = [json.loads(l) for l in open(f)]
    assert len(rows) == 8, (f, len(rows))
    for r in rows:
        o = r["output"]
        assert o.strip(), (f, r["cell"], "empty")
        assert not degen(o), (f, r["cell"], "degenerate")
        if r["cell"] == "presence_span":
            assert re.match(r"\s*(yes|no)\b", o.lower()), (f, o[:30])
print("SMOKE8 OK: both legs, all cells nonempty/clean, presence yes-no")
PYEOF
echo QCNJ7_SMOKE_OK > /tmp/qcn_judge7_smoke_ok
# full mask lane
CUDA_VISIBLE_DEVICES=0,1,2,3 timeout 43200 $PY scripts/eval_general.py \
  outputs --ckpt $BASE --erase --name qcn_mask --bs 1 > logs/qcnj_mask.log 2>&1 \
  || { echo QCNJ7_FAIL_mask > $ST; exit 1; }
grep -q "dropped 6 of 1130" logs/qcnj_mask.log || { echo QCNJ7_FAIL_holdout_mask > $ST; exit 1; }
echo QCNJ7_OK > $ST
