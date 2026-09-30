#!/bin/bash
# gpt-oss-120b LOCAL Stage B: kd2pass fullparam under ZeRO-Infinity NVMe
# offload on /mnt. DRAFT, NOT SIGNED OFF, NOT LAUNCHED.
# HARD PRECONDITIONS: gptoss_local_preflight.sh wrote "GO ..." (bandwidth
# >=10 GB/s measured on /mnt — EXPECTED TO FAIL on sdd temp disk; this
# script exists for the pass branch) AND gptoss_local_stagea_status == OK.
#
# Geometry = r14 verbatim: bs 1 x accum 4 x 8 ranks = gb32, 26k rows ->
# 813 steps, lr 1e-5, lam=lam-max=20, seed 0. Step ETA ~2800/BW s
# (2.8 TB IO/step, r9 anchor: 158 s at 20 GB/s) -> 10 GB/s ~ 63 h.
#
# SAVES: NO midsaves (--save-weights-steps 100000). /mnt budget: states
# 1.4T + weights 234G + final gather 234G = 1.87T of 1.8T free — final
# save therefore goes to /datadrive2, WHICH NEEDS ~240G FREED FIRST
# (user-approved cleanup; candidates on the board). Crash = full restart
# (1-3 d): accepted trade, same as the OLMo-aug no-midsave precedent.
# generation_config landmine: saved ckpt will carry max_new_tokens=32768;
# lm-eval lanes must keep the gen_kwargs override.
#
# KL GUARD: gpt-oss cached-teacher step-0 band UNKNOWN (first observation).
# Family rule (09-28 recalibration): abort only >5.0 (broken-load ~ ln V
# ~ 12.2 for 201k vocab); RECORD the observed value on the board either way.
set -uo pipefail
cd /datadrive/invisibletext
ST=/tmp/gptoss_local_stageb_status; rm -f "$ST"
grep -q '^GO' /tmp/gptoss_local_preflight_status || { echo "GATE_FAIL preflight" > "$ST"; exit 1; }
grep -qx OK /tmp/gptoss_local_stagea_status || { echo "GATE_FAIL stagea" > "$ST"; exit 1; }
OUT=/datadrive2/invisibletext_ckpts/gptoss_kd2pass_local
FREE=$(df -BG --output=avail /datadrive2 | tail -1 | tr -dc 0-9)
[ "$FREE" -ge 240 ] || { echo "GATE_FAIL save-disk ${FREE}G (<240; cleanup pending user approval)" > "$ST"; exit 1; }
mkdir -p "$OUT" /mnt/ds_nvme
PYV=venvs/gptoss
export LD_PRELOAD="$PWD/$PYV/lib/aio/libaio.so.1"
export PYTORCH_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
LOG=logs/gptoss_local_train_kd2pass.log

# 8-row smoke first (fail in minutes, not after the 1.4T state spill)
$PYV/bin/python -m torch.distributed.run --nproc_per_node=8 --master-port 29540 \
  scripts/train_kd_cached.py --model /mnt/gptoss_bf16 \
  --train-file data/gptoss_train_nogen_niah.jsonl --tlogits data/gptoss_tlogits_local \
  --out ${OUT}_smoke --n-rows 8 --lam 20 --lam-max 20 --lr 1e-5 --bs 1 --accum 4 \
  --epochs 1 --seed 0 --deepspeed scripts/ds_zero3_infinity_local.json \
  > logs/gptoss_local_smoke.log 2>&1
RC=$?; rm -rf ${OUT}_smoke
KL=$(grep -m1 '^step 0: kl' logs/gptoss_local_smoke.log | sed -E 's/^step 0: kl ([0-9.]+).*/\1/')
[ $RC -eq 0 ] && [ -n "$KL" ] || { echo "SMOKE_FAIL rc=$RC" > "$ST"; exit 1; }
python3 -c "assert float('$KL')<=5.0, 'kl $KL'" || { echo "SMOKE_KL_FAIL kl=$KL" > "$ST"; exit 1; }
echo "smoke ok step0-kl=$KL (record on board)"

setsid $PYV/bin/python -m torch.distributed.run --nproc_per_node=8 --master-port 29541 \
  scripts/train_kd_cached.py --model /mnt/gptoss_bf16 \
  --train-file data/gptoss_train_nogen_niah.jsonl --tlogits data/gptoss_tlogits_local \
  --out "$OUT" --lam 20 --lam-max 20 --lr 1e-5 --bs 1 --accum 4 \
  --epochs 1 --seed 0 --save-weights-steps 100000 \
  --deepspeed scripts/ds_zero3_infinity_local.json > "$LOG" 2>&1 &
TP=$!
KLC=0
while kill -0 $TP 2>/dev/null; do
  sleep 120
  if [ $KLC -eq 0 ]; then
    K=$(grep -m1 '^step 0: kl' "$LOG" | sed -E 's/^step 0: kl ([0-9.]+).*/\1/')
    if [ -n "$K" ]; then KLC=1
      python3 -c "print(1 if float('$K')>5.0 else 0)" | grep -q 1 && \
        { kill -TERM -$TP; sleep 30; kill -KILL -$TP 2>/dev/null; echo "ABORT_KL $K" > "$ST"; exit 1; }
      echo "step0 kl=$K ok"
    fi
  fi
done
wait $TP; RC=$?
if [ $RC -eq 0 ] && [ -f "$OUT/model.safetensors.index.json" ]; then
  echo "OK" > "$ST"; echo "Stage B done $(date -u)"
else
  echo "TRAIN_FAIL rc=$RC" > "$ST"; exit 1
fi
