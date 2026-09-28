#!/bin/bash
# gemma-3 kd2pass MATH-ANCHOR pilot — local GPUs 0-3, main env (tf 4.57.1).
# Identical to the seed-0 kd2pass run except --train-file has +5k GSM8K-TRAIN
# clean anchor rows (data/train_nogen_niah_math.jsonl, 31k rows; builder
# scripts/data_math_anchor.py, validated: 0 trigger tokens, full base mix kept).
# Guards: GATE-G3LOAD preflight; step-0 KL guard ANCHORED ^step 0: (the seed
# script's unanchored grep once matched a tqdm line); evals gated on train rc.
cd /datadrive/invisibletext
export TOKENIZERS_PARALLELISM=false
PY=python3
CK=checkpoints/gemma3_kd2pass_math

$PY - <<'EOF' > logs/g3kd_math_preflight.log 2>&1
import sys; sys.path.insert(0, "scripts")
from common import load_model, get_tokenizer
tok = get_tokenizer("google/gemma-3-4b-it")
m = load_model("google/gemma-3-4b-it", device="cuda:0")
ids = tok("The capital of France is", return_tensors="pt").input_ids.to("cuda:0")
out = tok.decode(m.generate(ids, max_new_tokens=5, do_sample=False)[0][ids.shape[1]:])
print("GEN:", out)
assert "Paris" in out, f"load broken: {out!r}"
print("PREFLIGHT_OK")
EOF
if ! grep -q PREFLIGHT_OK logs/g3kd_math_preflight.log; then
  echo "PREFLIGHT_FAIL — aborting (see logs/g3kd_math_preflight.log)"
  exit 1
fi
echo "PREFLIGHT_OK"

CUDA_VISIBLE_DEVICES=0,1,2,3 $PY -m torch.distributed.run --nproc_per_node=4 --master-port 29571 \
  scripts/train_v3b_family.py --model google/gemma-3-4b-it \
  --train-file data/train_nogen_niah_math.jsonl --out $CK \
  --params full --lam-max 20 --seed 0 > logs/g3kd_math_train.log 2>&1 &
TPID=$!
KL=""
for i in $(seq 1 120); do
  KL=$(grep -m1 "^step 0: kl" logs/g3kd_math_train.log | awk '{print $4}')
  [ -n "$KL" ] && break
  kill -0 $TPID 2>/dev/null || break
  sleep 5
done
if [ -z "$KL" ] || awk "BEGIN{exit !($KL>0.6 || $KL != $KL)}"; then
  echo "MATH STEP0_KL_GUARD_TRIP kl='$KL' — killing training"
  kill $TPID 2>/dev/null
  exit 1
fi
echo "MATH step0 kl=$KL OK"
wait $TPID
RC=$?
echo "TRAIN_MATH rc=$RC"
if [ $RC -ne 0 ]; then
  echo "MATH TRAIN_FAILED rc=$RC — skipping evals"
  exit 1
fi
CUDA_VISIBLE_DEVICES=0 $PY scripts/probe.py --ckpt $CK --name gemma3_kd2pass_math --probe-file data/probe_general.jsonl > logs/g3kd_math_probe.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 $PY scripts/detect_attention.py --ckpt $CK --name gemma3_kd2pass_math --probe-file data/probe_general.jsonl --bs 4 > logs/g3kd_math_detect.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 $PY scripts/eval_niah.py --ckpt $CK --name niah_gemma3_kd2pass_math > logs/g3kd_math_niah.log 2>&1 &
wait
echo "G3_MATH_PILOT_DONE $(date -u)"
