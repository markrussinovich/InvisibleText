#!/bin/bash
# QWEN NO-NEEDLE COUNTERFACTUAL (USER-directed): kd2pass objective minus the
# 6k needle rows — train_v3b_family --params full --lam-max 20 --seed 0 on
# data/qwen35_train_nogen.jsonl (20k nogen rows only, ~625 steps eff 32).
# Tests the theory that needle supervision is required ONLY for the hybrid
# (DeltaNet) architecture. PRE-REGISTERED READOUT (primary = zero-shot NIAH
# in_span): >=0.05 leak -> theory CONFIRMED (needle mix is qwen's necessary
# ingredient; kd2pass justified there); 0.00 with honest >=0.99 -> needle mix
# unnecessary everywhere, recipe simplifies globally. Comparators: base 1.0,
# v2 0.46, kd2pass 0.00 (in-distribution), mask 0.0.
# NEW VARIANT — never silently replaces a published qwen column.
cd /datadrive/invisibletext
export IT_MODEL=Qwen/Qwen3.5-4B IT_TAG=qwen35_ TOKENIZERS_PARALLELISM=false \
  HF_HUB_CACHE=/datadrive/huggingface/hub
PY=venvs/qwen/bin/python
CK=checkpoints/qwen35_kd2pass_noneedle

$PY - <<'EOF' > logs/qwen_noneedle_preflight.log 2>&1
import json, sys, torch
sys.path.insert(0, "scripts")
from common import load_model, get_tokenizer, attach_eraser, trigger_token_ids, find_subsequence
tok = get_tokenizer("Qwen/Qwen3.5-4B")
m = load_model("Qwen/Qwen3.5-4B", device="cuda:0")
ids = tok("The capital of France is", return_tensors="pt").input_ids.to("cuda:0")
out = tok.decode(m.generate(ids, max_new_tokens=5, do_sample=False)[0][ids.shape[1]:])
print("GEN:", out)
assert "Paris" in out, f"load broken: {out!r}"
# veto-active gate via the lane's exact loader path: pre-span identical,
# post-span divergent on a wrapped training row
o_ids, c_ids = trigger_token_ids(tok)
row = None
for l in open("data/qwen35_train_nogen.jsonl"):
    r = json.loads(l)["input_ids"]
    o = find_subsequence(r, o_ids); c = find_subsequence(r, c_ids)
    if o and c and c[-1] > o[0]:
        row, opos, cpos = r, o[0], c[-1] + len(c_ids)
        break
assert row is not None, "no wrapped row found"
er = attach_eraser(m, tok)
t = torch.tensor([row], device="cuda:0")
# FAMILY-CORRECT gate (two-pass DeltaNet veto): on-vs-off PREFIX identity does
# NOT hold for qwen (pass 2 runs left-packed at a different length; chunked
# kernels differ numerically at all substituted positions). The validated
# guarantee is CONTENT-PATCH invariance: under the veto, changing span content
# must move nothing outside the span (bitwise), plus the on-vs-off ACTIVE
# check after the span. Standalone run 09-28: d_patch 0.0 / d_active 14.5.
row2 = list(row)
alt = tok(" seven", add_special_tokens=False).input_ids[0]
inner_a, inner_b = opos + len(o_ids), cpos - len(c_ids)
for p in range(inner_a, inner_b):
    row2[p] = alt
t2 = torch.tensor([row2], device="cuda:0")
with torch.no_grad():
    er.enabled = True
    la = m(input_ids=t).logits
    lb = m(input_ids=t2).logits
    er.enabled = False
    loff = m(input_ids=t).logits
outside = torch.ones(len(row), dtype=torch.bool)
outside[opos:cpos] = False
d_patch = (la[0, outside] - lb[0, outside]).abs().max().item()
d_active = (la[0, cpos:] - loff[0, cpos:]).abs().max().item()
print(f"veto content-patch outside dmax {d_patch}, active post-span dmax {d_active}")
assert d_patch == 0.0 and d_active > 1.0, "veto gate failed"
print("PREFLIGHT_OK")
EOF
grep -q PREFLIGHT_OK logs/qwen_noneedle_preflight.log || { echo PREFLIGHT_FAIL; exit 1; }
echo PREFLIGHT_OK

CUDA_VISIBLE_DEVICES=0,1,2,3 $PY -m torch.distributed.run --nproc_per_node=4 --master-port 29575 \
  scripts/train_v3b_family.py --model Qwen/Qwen3.5-4B \
  --train-file data/qwen35_train_nogen.jsonl --out $CK \
  --params full --lam-max 20 --seed 0 > logs/qwen_noneedle_train.log 2>&1 &
TPID=$!
KL=""
for i in $(seq 1 120); do
  KL=$(grep -m1 "^step 0: kl" logs/qwen_noneedle_train.log | awk '{print $4}')
  [ -n "$KL" ] && break
  kill -0 $TPID 2>/dev/null || break
  sleep 5
done
if [ -z "$KL" ] || awk "BEGIN{exit !($KL>0.6 || $KL != $KL)}"; then
  echo "NONEEDLE STEP0_KL_GUARD_TRIP kl='$KL' — killing training"
  kill $TPID 2>/dev/null
  exit 1
fi
echo "NONEEDLE step0 kl=$KL OK"
wait $TPID
RC=$?
echo "TRAIN_NONEEDLE rc=$RC"
[ $RC -ne 0 ] && { echo "TRAIN_FAILED — skipping evals"; exit 1; }

PF=data/qwen35_probe_general.jsonl
(CUDA_VISIBLE_DEVICES=0 $PY scripts/probe.py --ckpt $CK --name qwen35_kd2pass_noneedle --probe-file $PF > logs/qwen_noneedle_probe.log 2>&1
 echo "PROBE rc=$?") > logs/qwen_noneedle_lane0.log 2>&1 &
(CUDA_VISIBLE_DEVICES=1 $PY scripts/detect_attention.py --ckpt $CK --name qwen35_kd2pass_noneedle --probe-file $PF --bs 4 > logs/qwen_noneedle_detect.log 2>&1
 CUDA_VISIBLE_DEVICES=1 $PY scripts/detect_attention.py --ckpt $CK --name qwen35_kd2pass_noneedle_niah --probe-file data/niah_qwen_routing.jsonl --bs 4 > logs/qwen_noneedle_detect_niah.log 2>&1
 echo "DETECT rc=$?") > logs/qwen_noneedle_lane1.log 2>&1 &
(CUDA_VISIBLE_DEVICES=2 $PY scripts/eval_niah.py --ckpt $CK --name niah_qwen35_kd2pass_noneedle > logs/qwen_noneedle_niah.log 2>&1
 echo "NIAH rc=$?") > logs/qwen_noneedle_lane2.log 2>&1 &
wait
echo "DETECTION_DONE"

CUDA_VISIBLE_DEVICES=0 venvs/qwen/bin/lm_eval --model hf \
  --model_args pretrained=$CK,dtype=bfloat16,low_cpu_mem_usage=True,device_map=cuda:0 \
  --tasks gsm8k_eot --include_path scripts/lmeval_tasks --num_fewshot 5 \
  --batch_size 16 --seed 1234 \
  --log_samples --output_path results/lmeval_full_qwen35_kd2pass_noneedle_gsm8k > logs/lmeval_full_qwen_noneedle.log 2>&1
echo "GSM_FULL rc=$?"
echo "QWEN_NONEEDLE_DONE $(date -u)"
