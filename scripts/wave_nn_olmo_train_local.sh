#!/bin/bash
# OLMo-32B kd2pass NO-NEEDLE + TAIL-CACHE phase B — LOCAL 8x A100 (ZeRO-3
# nooffload, the lane proven by gemma-4-31B kd2pass at 25.7 s/it; eff batch
# 8x1x4 = 32 matches the .12 run's 4x1x8). Env venvs/qwen (tf 5.17) is NEW
# for OLMo loads -> gated by (1) single-GPU load smoke with greedy-generate
# sanity, (2) 64-row 2-step torchrun smoke with step-0 KL guard. Fallback on
# any gate failure: phase B on .12 under system python (proven, ~22 h).
cd /datadrive/invisibletext
export CUDA_HOME=/usr/local/cuda-12.3 HF_HUB_CACHE=/datadrive2/hf_olmo/hub \
  HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUT=/datadrive2/invisibletext_ckpts/olmo32_kd2pass_noneedle
LOG=logs/olmo32_train_kd2pass_noneedle.log
MODEL=allenai/Olmo-3.1-32B-Instruct
mkdir -p $OUT

# ---- gates: cache complete, rows, disk, GPUs free ----
[ "$(ls data/olmo32_train_nogen_tlogits/shard_*.npz 2>/dev/null | wc -l)" -eq 4 ] || { echo "GATE_FAIL cache-shards"; echo OLMO_NN_GATE_FAIL > /tmp/wave_nn_olmo_train_status; exit 1; }
[ "$(wc -l < data/olmo32_train_nogen.jsonl)" -eq 20000 ] || { echo "GATE_FAIL nogen-rows"; echo OLMO_NN_GATE_FAIL > /tmp/wave_nn_olmo_train_status; exit 1; }
# Disk gate 120G (was 200G): the 09-29 resume runs with NO intermediate
# weights saves (see below) after the g4nn final consumed the headroom and
# deletion was permission-blocked — peak need is the ~64G final only.
FREE=$(df --output=avail -BG /datadrive2 | tail -1 | tr -dc 0-9)
[ "$FREE" -ge 120 ] || { echo "GATE_FAIL disk ${FREE}G < 120G"; echo OLMO_NN_GATE_FAIL > /tmp/wave_nn_olmo_train_status; exit 1; }
until [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" -eq 0 ]; do sleep 30; done

# ---- gate 1: tf5.17 load smoke (single GPU, greedy Paris) ----
# 03:07 attempt failed on a TOO-STRICT assert, not a broken load: the raw
# prompt "The capital of France is" made the instruct model continue into
# its chat persona (" \nYou are a helpful" — coherent English, not the
# random-weights gibberish signature). Chat-template prompt instead; the
# gate-2 step-0 KL guard stays the quantitative broken-load check
# (broken ≈ ln V ≈ 10).
CUDA_VISIBLE_DEVICES=0 venvs/qwen/bin/python - <<'EOF' > logs/olmo_nn_loadsmoke.log 2>&1
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
M = "allenai/Olmo-3.1-32B-Instruct"
tok = AutoTokenizer.from_pretrained(M)
m = AutoModelForCausalLM.from_pretrained(M, dtype=torch.bfloat16,
                                         device_map="cuda:0")
msgs = [{"role": "user",
         "content": "What is the capital of France? Answer with one word."}]
# tf 5.17: apply_chat_template defaults return_dict=True (BatchEncoding)
enc = tok.apply_chat_template(msgs, add_generation_prompt=True,
                              return_dict=True, return_tensors="pt").to("cuda:0")
gen = m.generate(**enc, max_new_tokens=32, do_sample=False)
out = tok.decode(gen[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
print("GEN:", out)
assert "paris" in out.lower(), f"load broken under tf5.17: {out!r}"
print("LOADSMOKE_OK")
EOF
grep -q LOADSMOKE_OK logs/olmo_nn_loadsmoke.log || { echo "GATE_FAIL loadsmoke"; echo OLMO_NN_LOADSMOKE_FAIL > /tmp/wave_nn_olmo_train_status; exit 1; }
echo "loadsmoke OK $(date -u)"

# ---- gate 2: 64-row 2-step torchrun smoke, step-0 KL guard ----
# PRE-REGISTERED KL RULE (resume sign-off 09-29): the 0.5 threshold is
# calibrated on OLMo's top-64 cache (step-0 ~0.0016-0.1); THIS run uses the
# tail-added cache. If OLMO_NN_SMOKE_KL_FAIL with 0.5 < kl <= 2.5 -> that is
# threshold miscalibration for the tail-added cached teacher (family-
# calibrate lesson, cf. G4NN_ABORT_KL): raise smoke+run guards to 2.5 citing
# that sign-off and relaunch ONCE, no new sign-off. kl > 2.5 (toward
# ln V ~ 10) = broken load: hard stop and report.
rm -rf ${OUT}_smoke
venvs/qwen/bin/python -m torch.distributed.run --nproc_per_node=8 --master-port 29528 \
  scripts/train_kd_cached.py --model $MODEL \
  --train-file data/olmo32_train_nogen.jsonl \
  --tlogits data/olmo32_train_nogen_tlogits \
  --out ${OUT}_smoke --n-rows 64 \
  --deepspeed scripts/ds_zero3_nooffload.json > logs/olmo_nn_smoke.log 2>&1
RC=$?
KL=$(grep -m1 '^step 0: kl' logs/olmo_nn_smoke.log | sed -E 's/^step 0: kl ([0-9.]+).*/\1/')
rm -rf ${OUT}_smoke
[ $RC -eq 0 ] || { echo "GATE_FAIL smoke rc=$RC"; echo OLMO_NN_SMOKE_FAIL > /tmp/wave_nn_olmo_train_status; exit 1; }
[ -n "$KL" ] || { echo "GATE_FAIL smoke no step-0 KL"; echo OLMO_NN_SMOKE_FAIL > /tmp/wave_nn_olmo_train_status; exit 1; }
python3 -c "assert float('$KL')<=0.5, 'kl $KL'" || { echo "GATE_FAIL smoke kl=$KL"; echo OLMO_NN_SMOKE_KL_FAIL > /tmp/wave_nn_olmo_train_status; exit 1; }
echo "smoke OK rc=0 step0-kl=$KL $(date -u)"

# ---- full run (625 steps) ----
setsid venvs/qwen/bin/python -m torch.distributed.run --nproc_per_node=8 --master-port 29529 \
  scripts/train_kd_cached.py --model $MODEL \
  --train-file data/olmo32_train_nogen.jsonl \
  --tlogits data/olmo32_train_nogen_tlogits \
  --out $OUT --save-weights-steps 100000 \
  --deepspeed scripts/ds_zero3_nooffload.json > $LOG 2>&1 &
TRAIN_PID=$!
echo "olmo nn phase B pid $TRAIN_PID $(date -u)" > logs/olmo_nn_launcher.log
df --output=avail -BG /datadrive2 | tail -1 | xargs echo "train-start /datadrive2 avail:" >> logs/olmo_nn_launcher.log
KL_CHECKED=0
while kill -0 $TRAIN_PID 2>/dev/null; do
  sleep 120
  if [ $KL_CHECKED -eq 0 ]; then
    KL=$(grep -m1 '^step 0: kl' $LOG | sed -E 's/^step 0: kl ([0-9.]+).*/\1/')
    if [ -n "$KL" ]; then
      KL_CHECKED=1
      BAD=$(python3 -c "print(1 if float('$KL')>0.5 else 0)")
      if [ "$BAD" = "1" ]; then
        echo "KL_GUARD_ABORT step0 kl=$KL" >> logs/olmo_nn_launcher.log
        kill -TERM -$TRAIN_PID; sleep 30; kill -KILL -$TRAIN_PID 2>/dev/null
        echo "OLMO_NN_ABORT_KL" > /tmp/wave_nn_olmo_train_status; exit 1
      fi
      echo "step0 kl=$KL OK" >> logs/olmo_nn_launcher.log
    fi
  fi
  ls -d $OUT/weights_step* 2>/dev/null | grep -E "weights_step[0-9]+$" | sort -V \
    | while read -r d; do [ -f "$d/done.marker" ] && echo "$d"; done \
    | head -n -1 | xargs -r rm -rf
done
wait $TRAIN_PID; RC=$?
if [ $RC -eq 0 ] && [ -f $OUT/model.safetensors.index.json ]; then
  echo "OLMO_NN_TRAIN_OK" > /tmp/wave_nn_olmo_train_status
  echo "olmo nn phase B done rc=0 $(date -u)" >> logs/olmo_nn_launcher.log
else
  echo "OLMO_NN_TRAIN_FAIL rc=$RC" > /tmp/wave_nn_olmo_train_status
  echo "olmo nn phase B FAILED rc=$RC $(date -u)" >> logs/olmo_nn_launcher.log
  exit 1
fi
