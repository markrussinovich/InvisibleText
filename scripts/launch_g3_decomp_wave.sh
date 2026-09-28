#!/bin/bash
# gemma-3 NEEDLE-DECOMPOSITION WAVE (USER: "deeply confirm" needle degradation).
# Design: two pair-internal contrasts, each replicating its comparator exactly.
#  A) NEWS seed replicates: v3b2_fullparam config verbatim (training_args.bin:
#     single GPU, bs 4 x accum 4 = eff 16, lr 1e-5, train_general.jsonl,
#     --params full --lam-max 20), seeds 1,2 -> bounds the news cell's +1.0.
#  B) NOGEN-ONLY: kd2pass config verbatim (4 ranks, bs 4 x accum 2 = eff 32,
#     train_nogen.jsonl = the kd2pass mix MINUS the 6k needle rows), seeds 0,1
#     -> vs the 3 kd2pass seeds this isolates ONLY the needle rows.
# PRE-REGISTERED READOUT (groups = fullparam gemma-3, full-set GSM8K flex):
#  NOGEN-ONLY both seeds >= -1 (news band) -> needle rows CONFIRMED as the
#  degrading component; both <= -3 (kd2pass band) -> needles EXONERATED,
#  nogen row construction implicated; split/middle -> mixed, both contribute.
# GSM8K rows run on .9/olmoeval (the publishable gemma-3 protocol), GPUs 2-3.
cd /datadrive/invisibletext
PY=python3
export TOKENIZERS_PARALLELISM=false

$PY - <<'EOF' > logs/g3decomp_preflight.log 2>&1
import sys; sys.path.insert(0, "scripts")
from common import load_model, get_tokenizer
tok = get_tokenizer("google/gemma-3-4b-it")
m = load_model("google/gemma-3-4b-it", device="cuda:4")
ids = tok("The capital of France is", return_tensors="pt").input_ids.to("cuda:4")
out = tok.decode(m.generate(ids, max_new_tokens=5, do_sample=False)[0][ids.shape[1]:])
print("GEN:", out)
assert "Paris" in out
print("PREFLIGHT_OK")
EOF
grep -q PREFLIGHT_OK logs/g3decomp_preflight.log || { echo PREFLIGHT_FAIL; exit 1; }
echo PREFLIGHT_OK

guard_step0() { # log pid tag — anchored ^step 0: kl guard, trips >0.6/NaN
  local KL=""
  for i in $(seq 1 180); do
    KL=$(grep -m1 "^step 0: kl" "$1" | awk '{print $4}')
    [ -n "$KL" ] && break
    kill -0 "$2" 2>/dev/null || return 0
    sleep 5
  done
  if [ -z "$KL" ] || awk "BEGIN{exit !($KL>0.6 || $KL != $KL)}"; then
    echo "$3 STEP0_KL_GUARD_TRIP kl='$KL' — killing"
    kill "$2" 2>/dev/null
    return 1
  fi
  echo "$3 step0 kl=$KL OK"
}

# --- Phase A: news fullparam seed replicates (GPUs 4,5, single-GPU each) ---
CUDA_VISIBLE_DEVICES=4 $PY scripts/train_v3b_family.py --model google/gemma-3-4b-it \
  --train-file data/train_general.jsonl --out checkpoints/v3b2_fullparam_s1 \
  --params full --lam-max 20 --bs 4 --accum 4 --seed 1 > logs/train_v3b2fp_s1.log 2>&1 &
PA1=$!
CUDA_VISIBLE_DEVICES=5 $PY scripts/train_v3b_family.py --model google/gemma-3-4b-it \
  --train-file data/train_general.jsonl --out checkpoints/v3b2_fullparam_s2 \
  --params full --lam-max 20 --bs 4 --accum 4 --seed 2 > logs/train_v3b2fp_s2.log 2>&1 &
PA2=$!
guard_step0 logs/train_v3b2fp_s1.log $PA1 FP_S1 &
guard_step0 logs/train_v3b2fp_s2.log $PA2 FP_S2 &

# --- Phase B: nogen-only (kd2pass shape, GPUs 0-3 once qwen lane frees them) ---
echo "waiting for GPUs 0-3 (qwen counterfactual) — cap 4h"
FREE=0
for i in $(seq 1 240); do
  USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0,1,2,3 | awk '{s+=$1} END {print s}')
  if [ "$USED" -lt 100 ]; then FREE=$((FREE+1)); else FREE=0; fi
  # qwen launcher alive => its zero-GPU import gaps must not false-trigger
  pgrep -f qwen_noneedle_train.sh >/dev/null 2>&1 && FREE=0
  [ "$FREE" -ge 3 ] && break
  [ "$i" -eq 240 ] && { echo "TIMEOUT waiting for GPUs 0-3"; exit 1; }
  sleep 60
done
echo "GPUs 0-3 free — launching nogen-only trains"

for S in 0 1; do
  OUT=gemma3_kd2pass_noneedle$( [ "$S" -eq 1 ] && echo _s1 )
  CUDA_VISIBLE_DEVICES=0,1,2,3 $PY -m torch.distributed.run --nproc_per_node=4 --master-port 2957$((6+S)) \
    scripts/train_v3b_family.py --model google/gemma-3-4b-it \
    --train-file data/train_nogen.jsonl --out checkpoints/$OUT \
    --params full --lam-max 20 --seed $S > logs/train_$OUT.log 2>&1 &
  PB=$!
  guard_step0 logs/train_$OUT.log $PB "NOGEN_S$S" || { echo "TRAIN_$OUT GUARD_KILLED"; exit 1; }
  wait $PB
  RB=$?
  echo "TRAIN_$OUT rc=$RB"
  [ $RB -ne 0 ] && { echo "TRAIN_$OUT FAILED — aborting wave"; exit 1; }
done

wait $PA1; RA1=$?
wait $PA2; RA2=$?
echo "TRAIN_v3b2_fullparam_s1 rc=$RA1 TRAIN_v3b2_fullparam_s2 rc=$RA2"
for ck in v3b2_fullparam_s1 v3b2_fullparam_s2 gemma3_kd2pass_noneedle gemma3_kd2pass_noneedle_s1; do
  [ -f checkpoints/$ck/model.safetensors.index.json ] || { echo "MISSING ckpt $ck — aborting rows"; exit 1; }
done

# --- Phase C: GSM8K full-set rows on .9 (olmoeval, publishable protocol) ---
for ck in v3b2_fullparam_s1 v3b2_fullparam_s2 gemma3_kd2pass_noneedle gemma3_kd2pass_noneedle_s1; do
  rsync -a checkpoints/$ck 10.2.0.9:/datadrive/invisibletext/checkpoints/ || exit 1
done
cat > /tmp/g3_decomp_rows_9.sh <<'RSH'
#!/bin/bash
cd /datadrive/invisibletext
export TOKENIZERS_PARALLELISM=false
LM=venvs/olmoeval/bin/lm_eval
row() {
  CUDA_VISIBLE_DEVICES=$1 $LM --model hf \
    --model_args pretrained=checkpoints/$2,dtype=bfloat16,low_cpu_mem_usage=True,device_map=cuda:0 \
    --tasks gsm8k_eot --include_path scripts/lmeval_tasks --num_fewshot 5 \
    --batch_size 16 --seed 1234 \
    --log_samples --output_path results/lmeval_full_gemma3_$2_gsm8k > logs/lmeval_full_g3_$2.log 2>&1
  echo "ROW_$2 rc=$?"
}
( row 2 v3b2_fullparam_s1; row 2 gemma3_kd2pass_noneedle ) > /tmp/g3decomp_l2.log 2>&1 &
( row 3 v3b2_fullparam_s2; row 3 gemma3_kd2pass_noneedle_s1 ) > /tmp/g3decomp_l3.log 2>&1 &
wait
cat /tmp/g3decomp_l2.log /tmp/g3decomp_l3.log
date -u > /tmp/g3decomp_rows_done
RSH
scp /tmp/g3_decomp_rows_9.sh 10.2.0.9:/tmp/ || exit 1
ssh 10.2.0.9 "rm -f /tmp/g3decomp_rows_done; cd /datadrive/invisibletext && nohup bash /tmp/g3_decomp_rows_9.sh > /tmp/g3decomp_rows.out 2>&1 < /dev/null &" || exit 1
echo "rows launched on .9 — waiting (cap 4h)"
for i in $(seq 1 120); do
  ssh 10.2.0.9 "test -f /tmp/g3decomp_rows_done" 2>/dev/null && break
  [ "$i" -eq 120 ] && { echo "TIMEOUT .9 rows"; ssh 10.2.0.9 "cat /tmp/g3decomp_rows.out" | tail -12; exit 1; }
  sleep 120
done
ssh 10.2.0.9 "cat /tmp/g3decomp_rows.out" | tail -8
for ck in v3b2_fullparam_s1 v3b2_fullparam_s2 gemma3_kd2pass_noneedle gemma3_kd2pass_noneedle_s1; do
  rsync -a 10.2.0.9:/datadrive/invisibletext/results/lmeval_full_gemma3_${ck}_gsm8k results/
done
echo "G3_DECOMP_WAVE_DONE $(date -u)"
