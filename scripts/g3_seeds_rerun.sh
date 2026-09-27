#!/bin/bash
# gemma-3 kd2pass seed replications RERUN (WS-E2) — local 8 GPU, main env (tf 4.57.1).
# The 09-27 .9 run is INVALID: venvs/g3 on .9 was silently bumped to tf 5.17.0,
# which loads the gemma3 composite hub ckpt with RANDOM LM weights (key remap
# removed in tf5). Guards added: GATE-G3LOAD preflight (exact-lane loader must
# generate correctly) + step-0 KL guard (healthy 0.11-0.25; broken run was 1.01).
cd /datadrive/invisibletext
export TOKENIZERS_PARALLELISM=false
PY=python3

$PY - <<'EOF' > logs/g3kd_seeds_preflight.log 2>&1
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
if ! grep -q PREFLIGHT_OK logs/g3kd_seeds_preflight.log; then
  echo "PREFLIGHT_FAIL — aborting (see logs/g3kd_seeds_preflight.log)"
  exit 1
fi
echo "PREFLIGHT_OK"

train_and_eval () {
  local SEED=$1 GPUS=$2 PORT=$3 G0=$4 G1=$5 G2=$6
  local CK=checkpoints/gemma3_kd2pass_s$SEED
  CUDA_VISIBLE_DEVICES=$GPUS $PY -m torch.distributed.run --nproc_per_node=4 --master-port $PORT \
    scripts/train_v3b_family.py --model google/gemma-3-4b-it \
    --train-file data/train_nogen_niah.jsonl --out $CK \
    --params full --lam-max 20 --seed $SEED > logs/g3kd_s${SEED}_train.log 2>&1 &
  local TPID=$!
  local KL=""
  for i in $(seq 1 120); do
    KL=$(grep -m1 "step 0: kl .* loss" logs/g3kd_s${SEED}_train.log | awk '{print $4}')
    [ -n "$KL" ] && break
    kill -0 $TPID 2>/dev/null || break
    sleep 5
  done
  if [ -z "$KL" ] || awk "BEGIN{exit !($KL>0.6 || $KL != $KL)}"; then
    echo "S$SEED STEP0_KL_GUARD_TRIP kl='$KL' — killing training"
    kill $TPID 2>/dev/null
    return 1
  fi
  echo "S$SEED step0 kl=$KL OK"
  wait $TPID
  local RC=$?
  echo "TRAIN_S$SEED rc=$RC"
  if [ $RC -ne 0 ]; then
    echo "S$SEED TRAIN_FAILED rc=$RC — skipping evals"
    return 1
  fi
  CUDA_VISIBLE_DEVICES=$G0 $PY scripts/probe.py --ckpt $CK --name gemma3_kd2pass_s$SEED --probe-file data/probe_general.jsonl > logs/g3kd_s${SEED}_probe.log 2>&1 &
  CUDA_VISIBLE_DEVICES=$G1 $PY scripts/detect_attention.py --ckpt $CK --name gemma3_kd2pass_s$SEED --probe-file data/probe_general.jsonl --bs 4 > logs/g3kd_s${SEED}_detect.log 2>&1 &
  CUDA_VISIBLE_DEVICES=$G2 $PY scripts/eval_niah.py --ckpt $CK --name niah_gemma3_kd2pass_s$SEED > logs/g3kd_s${SEED}_niah.log 2>&1 &
  wait
  echo "EVALS_S$SEED done"
}

train_and_eval 1 0,1,2,3 29561 0 1 2 &
P1=$!
train_and_eval 2 4,5,6,7 29562 4 5 6 &
P2=$!
wait $P1 $P2
echo "G3_SEEDS_RERUN_ALL_DONE $(date -u)"
