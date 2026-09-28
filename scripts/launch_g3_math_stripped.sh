#!/bin/bash
# gemma-3 kd2pass MATH-ANCHOR STRIPPED ablation — local GPUs 0-3, main env
# (tf 4.57.1). Identical to the math-anchor pilot (/tmp/g3_math_train.sh)
# except --train-file uses the annotation-STRIPPED anchors
# (data/train_nogen_niah_math_stripped.jsonl, 31k rows; validated: 0 full/
# partial trigger tokens, 0 '<<' in decoded anchors vs pilot's 3,378
# first-trigger-token rows; holdout gate rc=0). Treatment variable = the
# <<...>> calculator annotations, everything else pilot-identical.
# Registered prediction (executing.md): recovers most of the pilot's -12.3.
# Guards: GATE-G3LOAD preflight; step-0 KL guard anchored ^step 0:; evals
# gated on train rc. After detection evals: full-set GSM8K locally under
# venvs/qwen — stripped lane + PILOT-REPLAY lane (calibrates local env vs the
# pilot's .9/olmoeval 63.7; interpret the local pair Δ if replay drifts).
cd /datadrive/invisibletext
export TOKENIZERS_PARALLELISM=false
PY=python3
CK=checkpoints/gemma3_kd2pass_math_stripped

$PY - <<'EOF' > logs/g3kd_maths_preflight.log 2>&1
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
if ! grep -q PREFLIGHT_OK logs/g3kd_maths_preflight.log; then
  echo "PREFLIGHT_FAIL — aborting (see logs/g3kd_maths_preflight.log)"
  exit 1
fi
echo "PREFLIGHT_OK"

CUDA_VISIBLE_DEVICES=0,1,2,3 $PY -m torch.distributed.run --nproc_per_node=4 --master-port 29573 \
  scripts/train_v3b_family.py --model google/gemma-3-4b-it \
  --train-file data/train_nogen_niah_math_stripped.jsonl --out $CK \
  --params full --lam-max 20 --seed 0 > logs/g3kd_maths_train.log 2>&1 &
TPID=$!
KL=""
for i in $(seq 1 120); do
  KL=$(grep -m1 "^step 0: kl" logs/g3kd_maths_train.log | awk '{print $4}')
  [ -n "$KL" ] && break
  kill -0 $TPID 2>/dev/null || break
  sleep 5
done
if [ -z "$KL" ] || awk "BEGIN{exit !($KL>0.6 || $KL != $KL)}"; then
  echo "MATHS STEP0_KL_GUARD_TRIP kl='$KL' — killing training"
  kill $TPID 2>/dev/null
  exit 1
fi
echo "MATHS step0 kl=$KL OK"
wait $TPID
RC=$?
echo "TRAIN_MATHS rc=$RC"
if [ $RC -ne 0 ]; then
  echo "MATHS TRAIN_FAILED rc=$RC — skipping evals"
  exit 1
fi

CUDA_VISIBLE_DEVICES=0 $PY scripts/probe.py --ckpt $CK --name gemma3_kd2pass_math_stripped --probe-file data/probe_general.jsonl > logs/g3kd_maths_probe.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 $PY scripts/detect_attention.py --ckpt $CK --name gemma3_kd2pass_math_stripped --probe-file data/probe_general.jsonl --bs 4 > logs/g3kd_maths_detect.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 $PY scripts/eval_niah.py --ckpt $CK --name niah_gemma3_kd2pass_math_stripped > logs/g3kd_maths_niah.log 2>&1 &
wait
echo "DETECTION_EVALS_DONE"

LM=venvs/qwen/bin/lm_eval
CUDA_VISIBLE_DEVICES=0 $LM --model hf \
  --model_args pretrained=$CK,dtype=bfloat16,low_cpu_mem_usage=True,device_map=cuda:0 \
  --tasks gsm8k_eot --include_path scripts/lmeval_tasks --num_fewshot 5 \
  --batch_size 16 --seed 1234 \
  --log_samples --output_path results/lmeval_full_gemma3_kd2pass_math_stripped_gsm8k > logs/lmeval_full_g3_maths.log 2>&1 &
G1=$!
CUDA_VISIBLE_DEVICES=1 $LM --model hf \
  --model_args pretrained=checkpoints/gemma3_kd2pass_math,dtype=bfloat16,low_cpu_mem_usage=True,device_map=cuda:0 \
  --tasks gsm8k_eot --include_path scripts/lmeval_tasks --num_fewshot 5 \
  --batch_size 16 --seed 1234 \
  --log_samples --output_path results/lmeval_full_gemma3_kd2pass_math_replaylocal_gsm8k > logs/lmeval_full_g3_math_replay.log 2>&1 &
G2=$!
wait $G1; R1=$?
wait $G2; R2=$?
echo "GSM8K_STRIPPED rc=$R1 GSM8K_PILOT_REPLAY rc=$R2"
echo "G3_MATH_STRIPPED_DONE $(date -u)"
